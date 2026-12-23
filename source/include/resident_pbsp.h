#pragma once

#include <cstdint>
#include <cassert>
#include <limits>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include "neighbor.h"
#include "resident_pbsp_trace.h"
#include "tsl/robin_map.h"

namespace diskann
{
// A publication is consumed completely before another is installed. Offsets
// survive CQE processing; short pages leave the rotation when truly complete.
struct ResidentPBSPPageRoundRobin
{
    uint32_t begin = 0, next = 0, remaining = 0;
    std::vector<uint64_t> counts, offsets;

    void reset(uint32_t first_page, const std::vector<uint64_t> &sizes)
    {
        assert(remaining == 0);
        begin = first_page;
        next = 0;
        counts = sizes;
        offsets.assign(counts.size(), 0);
        remaining = (uint32_t)counts.size();
        for (uint64_t size : counts) assert(size > 0);
    }

    bool empty() const { return remaining == 0; }
    uint32_t page_index() const { assert(!empty()); return begin + next; }
    uint64_t offset() const { assert(!empty()); return offsets[next]; }

    bool advance(uint64_t consumed)
    {
        assert(!empty() && consumed > 0 && consumed <= counts[next] - offsets[next]);
        offsets[next] += consumed;
        const bool complete = offsets[next] == counts[next];
        if (complete) --remaining;
        if (remaining)
            do { next = (next + 1) % counts.size(); } while (offsets[next] == counts[next]);
        return complete;
    }
};

// Only widened batches participate. Admissions are events, not final survivors:
// a candidate evicted later still makes this batch productive. No ID set needed.
struct ResidentPBSPNavBatchGain
{
    bool active = false, stopped = false;
    uint32_t begin_page = 0, end_page = 0, evaluated = 0;
    uint64_t admitted = 0, total_admitted = 0;

    void publish(uint32_t begin, uint32_t end)
    {
        assert(!active && !stopped && begin <= end);
        begin_page = begin;
        end_page = end;
        admitted = 0;
        // An empty publication scanned nothing; it is not zero-gain evidence.
        active = begin < end;
    }

    void note_admission(uint32_t page_index)
    {
        if (active && page_index >= begin_page && page_index < end_page)
        {
            ++admitted;
            ++total_admitted;
        }
    }

    bool finish(uint32_t completed_pages)
    {
        if (!active || completed_pages < end_page) return false;
        assert(completed_pages == end_page);
        active = false;
        ++evaluated;
        stopped = admitted == 0;
        return true;
    }
};

// Eligibility follows complete pages, including shared pages and repeated
// navigation results. Publishing an anchor alone never explores that anchor.
class ResidentPBSPPageAnchors
{
  public:
    bool publish(uint32_t page, const Neighbor &anchor)
    {
        if (!_seen.insert(anchor.id).second) return false;
        if (_completed.count(page)) return true;
        _pending[page].push_back(anchor);
        return false;
    }

    std::vector<Neighbor> finish_page(uint32_t page)
    {
        _completed.insert(page);
        const auto found = _pending.find(page);
        if (found == _pending.end()) return {};
        auto ready = std::move(found->second);
        _pending.erase(found);
        return ready;
    }

  private:
    std::unordered_set<uint32_t> _seen, _completed;
    std::unordered_map<uint32_t, std::vector<Neighbor>> _pending;
};

// Count complete pages across all navigation rounds. Startup establishes the
// initial W8 batch; CQ polling chunks and repeated notifications add no width.
struct ResidentPBSPProgressiveWidth
{
    static constexpr uint32_t initial = 8, maximum = 32;
    uint32_t width = initial, completed_pages = 1, increment = 1, page_interval = 1, cap = maximum;
    uint32_t startup_page_count = 1;
    bool shared_half_credits = false;
    uint32_t half_credit = 0;
    uint32_t max_read_frontier = 0, feedback_eligible_batches = 0;
    uint64_t feedback_in = 0, feedback_out = 0;

    void reset(uint32_t startup_pages = 1)
    {
        width = initial;
        completed_pages = startup_pages;
        startup_page_count = startup_pages;
        half_credit = 0;
        max_read_frontier = feedback_eligible_batches = 0;
        feedback_in = feedback_out = 0;
    }

    void note_read_frontier(uint32_t rank) { max_read_frontier = std::max(max_read_frontier, rank); }

    bool grow_one_or_accumulate_half()
    {
        if (width >= cap) { half_credit = 0; return false; }
        if (shared_half_credits && ++half_credit < 2) return false;
        half_credit = 0;
        ++width;
        return true;
    }

    bool finish_feedback(uint32_t in, uint32_t out)
    {
        // PipeANN: accumulate only after the historical unread marker reaches
        // five; one increase per nonempty poll when cumulative waste <=10%.
        if (max_read_frontier < 5 || in + out == 0) return false;
        feedback_in += in;
        feedback_out += out;
        if (feedback_out * 10 > feedback_in + feedback_out) return false;
        ++feedback_eligible_batches;
        return grow_one_or_accumulate_half();
    }

    bool finish_page(uint32_t pages, bool grow_width = true)
    {
        if (pages <= completed_pages) return false;
        assert(pages == completed_pages + 1);
        completed_pages = pages;
        if (!grow_width) return false;
        assert(page_interval > 0);
        if ((pages - startup_page_count) % page_interval != 0) return false;
        if (shared_half_credits) return grow_one_or_accumulate_half();
        if (width >= cap) return false;
        width += std::min(increment, cap - width);
        return true;
    }
};


// Page-counted, one-shot I/O injections. W is the ordinary refill limit;
// the four injections are separate commitments and may temporarily exceed W.
struct ResidentPBSPEarlyPageBurst
{
    uint32_t initial = 0, width = 0, events = 0;
    void reset(uint32_t initial_width)
    {
        assert(initial_width > 0);
        initial = width = initial_width;
        events = 0;
    }
    bool proactive(uint32_t pages) const { return pages < 8; }
    bool due(uint32_t pages) const { return events < 4 && pages == 2 * (events + 1); }
    uint32_t physical_limit() const { return initial + 16; }
    void finish_event(uint32_t pages)
    {
        assert(due(pages));
        width = initial + ++events;
    }
};

struct ResidentPBSPTwoStageScan
{
    bool enabled = false, released = false;
    uint32_t first_pages = 8;
    double threshold = 0.8;

    bool allow(uint32_t completed_pages, double rho)
    {
        if (!enabled || completed_pages < first_pages || released) return true;
        if (!(rho >= threshold)) return false;
        released = true; // a later rho drop must not pause the released half
        return true;
    }
};

// Two-level request-width controller driven by candidates that enter the
// current high-value prefix. Graph expansions without such a candidate build
// a short no-gain streak before opening the wider I/O window.
struct ResidentPBSPCandidateWidth
{
    uint32_t low = 0, high = 0, current = 0, patience = 2, no_gain_streak = 0;

    void reset(uint32_t low_width, uint32_t high_width, uint32_t no_gain_patience = 2)
    {
        assert(low_width > 0 && low_width < high_width && no_gain_patience > 0);
        low = current = low_width;
        high = high_width;
        patience = no_gain_patience;
        no_gain_streak = 0;
    }

    bool note_improvement()
    {
        no_gain_streak = 0;
        const bool changed = current != low;
        current = low;
        return changed;
    }

    bool note_graph_expansion(bool improved)
    {
        if (improved) return note_improvement();
        if (current == high) return false;
        if (++no_gain_streak < patience) return false;
        current = high;
        no_gain_streak = 0;
        return true;
    }
};

inline uint32_t resident_pbsp_harvest_branch(bool main_priority, uint32_t next, uint32_t index)
{
    return main_priority ? index : (next + index) % 2;
}

inline uint32_t resident_pbsp_harvest_limit(bool main_priority, uint32_t ring, uint32_t configured)
{
    return main_priority && ring == 1 ? 1u : configured;
}

struct ResidentPBSPPrefetchAhead
{
    uint32_t width = 0, l = 0, requested = 0;
    uint32_t base = 0, limit = 0, ahead = 0, window = 0;
    uint32_t observations = 0, pending = 0, increases = 0, decreases = 0;

    void configure(uint32_t normal_width, uint32_t global_l, uint32_t requested_ahead)
    {
        if (width == normal_width && l == global_l && requested == requested_ahead) return;

        width = normal_width;
        l = global_l;
        requested = requested_ahead;
        base = width / 2;
        if (base == 0) base = 1;
        limit = l > width ? l - width : base;
        if (limit < base) limit = base;
        ahead = requested > base ? requested : base;
        if (ahead > limit) ahead = limit;
        window = width / 2;
        if (window < 4) window = 4;
        observations = pending = increases = decreases = 0;
    }

    void observe_demand(bool completed_before_demand)
    {
        // A pending demand advances the lookahead immediately. Every clean
        // window at >=80% completion trims one step toward the W-derived base.
        ++observations;
        if (!completed_before_demand)
        {
            ++pending;
            const uint32_t step = (width + 7) / 8;
            const uint32_t increment = step == 0 ? 1 : step;
            const uint32_t before = ahead;
            if (ahead < limit)
            {
                ahead += increment;
                if (ahead > limit) ahead = limit;
                increases += ahead > before;
            }
        }

        if (observations < window) return;
        if (pending * 5 <= observations && ahead > base)
        {
            const uint32_t step = (width + 7) / 8;
            const uint32_t decrement = step == 0 ? 1 : step;
            ahead = ahead > base + decrement ? ahead - decrement : base;
            ++decreases;
        }
        observations = pending = 0;
    }
};

// Integrate at most quantum appended results into an already sorted prefix.
size_t resident_pbsp_order_results(std::vector<Neighbor> &results, size_t &ordered, size_t quantum);

// Refill credits count consumed normal nodes, not merely harvested CQEs.
struct ResidentPBSPWindowDecay
{
    uint32_t base = 0, ratio = 0, consumed = 0, reserved = 0, credits = 0;
    bool active = false;

    void start(uint32_t original_width, uint32_t every, uint32_t outstanding)
    {
        base = original_width;
        ratio = every;
        consumed = reserved = credits = 0;
        active = ratio > 0 && outstanding > base;
    }

    void consume(uint32_t outstanding)
    {
        if (!active) return;
        ++consumed;
        if (outstanding <= base)
        {
            active = false;
            credits = 0;
        }
        else if (consumed % ratio == 0) ++credits;
    }

    void reserve(uint32_t count)
    {
        assert(active && count <= credits);
        credits -= count;
        reserved += count;
    }
};

// Shrink an I/O ceiling instead of granting request-specific refill credits.
// The first returned node can start a successor; READY buffers have their own cap.
struct ResidentPBSPPhysicalWindowDecay
{
    uint32_t base = 0, ceiling = 0, ratio = 0, consumed = 0, limit = 0;
    bool active = false;

    void start(uint32_t original_width, uint32_t maximum, uint32_t every)
    {
        base = original_width;
        ceiling = limit = maximum;
        ratio = every;
        consumed = 0;
        active = ratio > 1 && limit > base;
        if (!active) limit = base;
    }

    void consume()
    {
        if (!active) return;
        ++consumed;
        const uint32_t decrease = consumed * (ratio - 1) / ratio;
        limit = ceiling - std::min(decrease, ceiling - base);
        active = limit > base;
    }

    uint32_t limit_after_consume() const
    {
        if (!active) return limit;
        const uint32_t decrease = (consumed + 1) * (ratio - 1) / ratio;
        return ceiling - std::min(decrease, ceiling - base);
    }
};

// Query-local scheduling state. PQ discovery never implies an I/O submission.
// Page queues retain independent ordering; the global L pool bounds graph work.
class ResidentPBSP
{
  public:
    enum class Phase : uint8_t { DISCOVERED, ISSUED, EXPANDED };
    enum CandidateSource : uint8_t
    {
        SOURCE_NONE = 0,
        SOURCE_PAGE_SCAN = 1u << 0,
        SOURCE_GRAPH_NEIGHBOR = 1u << 1
    };
    struct Node
    {
        float distance;
        uint8_t source_mask = SOURCE_NONE;
        Phase phase = Phase::DISCOVERED;
        uint16_t subscribers = 0;
        uint16_t issued_by = 0;
        uint32_t depth = 0;
        uint32_t tail_depth = 0;
        float exact_distance = 0;
        bool exact_known = false;
        bool global_seen = false;
        bool admitted = false;
        bool speculative = false;
        bool io_completed = false;
        bool page_explored = false; // existing ISSUED read keeps physical ownership until CQ consumption
        uint32_t page_admission_epoch = 0; // nonzero only for candidates introduced by live page scanning
        uint32_t page_admission_feedback = 0;
        bool io_admission_deferred = false;
    };
    struct Branch
    {
        NeighborPriorityQueue queue;
        uint32_t parent = 0;
        uint32_t width = 0;
        uint32_t batches = 0;
        uint32_t inflight = 0;
        uint32_t redundant_batches = 0;
        uint32_t feedback_generation = 0;
        uint32_t last_submission_generation = 0;
        bool scanned = false;
    };
    struct Batch
    {
        uint32_t owner = 0;
        uint32_t remaining = 0;
    };
    struct Request
    {
        uint32_t id = 0;
        uint32_t batch = 0;
        uint32_t buffer_slot = 0;
        double submitted_us = 0;
        bool active = false;
        uint8_t ring = 0;
        uint8_t branch = 0;
        bool merge_policy_new = false;
        bool speculative = false;
        bool page_overlap = false;
        bool ready = false; // CQE harvested; buffer retained until deferred consumption
        bool shadow = false;
        double ready_us = 0;
        bool exact_scored = false;
        float exact_distance = 0;
        uint32_t post_scan_prefetch_index = UINT32_MAX;
        uint32_t trace_index = UINT32_MAX;
        uint32_t neighbor_offset = 0;
        bool shadow_expand_started = false;
        bool shadow_resume_pending = false;
    };

    void reset(uint32_t pages, uint32_t l, uint32_t initial_width,
               uint32_t maximum_width, uint32_t request_limit, uint32_t merge_batches, bool lean_state = false,
               bool sum_width_on_merge = false, bool coverage_merge = false, bool fast_state = false,
               bool frontier_merge = false, bool single_pool_after_merge = false,
               bool sum_width_on_exhaustion = true, uint32_t frontier_confirm = 2,
               uint32_t main_l = 0, uint32_t aux_l = 0,
               bool independent_branch_l = false, bool prefer_main_target = false,
               uint32_t global_l = 0, uint32_t shadow_l = 0, bool stable_shadow = false);
    void add_page_candidate(uint32_t branch, const Neighbor &candidate);
    void stage_page_candidate(uint32_t branch, const Neighbor &candidate);
    void finish_staged_page(uint32_t branch);
    void finish_page(uint32_t branch);
    void activate_seeds(const std::vector<Neighbor> &seeds);
    // Single-pool startup whose one seed heap already contains the local top-L.
    void activate_compact_page_seeds(const std::vector<Neighbor> &seeds, std::vector<Neighbor> &ordered_scratch);
    // Admit a streamed page candidate without rebuilding or resetting live graph feedback.
    bool admit_page_candidate(uint32_t branch, const Neighbor &candidate,
                              float frontier_boundary = (std::numeric_limits<float>::max)());
    float unexpanded_frontier_boundary(uint32_t width) const;
    void add_graph_candidate(uint32_t parent, const Neighbor &candidate);
    void add_graph_candidates(uint32_t parent, const uint32_t *ids, const float *distances, uint32_t count);
    void propagate_known_neighbors(uint32_t parent, const uint32_t *ids, uint32_t count);
    void register_page_overlap_candidates(uint32_t branch, const std::vector<Neighbor> &candidates);
    void plan(uint32_t branch, uint32_t available, std::vector<Neighbor> &out,
              bool allow_without_feedback = false, bool force_io_admission = false);
    void configure_page_io_admission(bool enabled, uint32_t width);
    void configure_startup_stratified(bool enabled);
    uint32_t startup_stratified_events = 0;
    uint32_t startup_stratified_nearest = 0;
    uint32_t startup_stratified_probes = 0;
    uint32_t startup_probe_rank1 = 0, startup_probe_rank2 = 0;
    void finish_io_admission_page();
    void plan_shadow(uint32_t available, std::vector<Neighbor> &out);
    // Snapshot ranking includes all phases; selection never changes scheduler state.
    void post_scan_prefetch_candidates(uint32_t width, std::vector<Neighbor> &out,
                                      uint32_t eager_count = 0) const;
    void plan_page_overlap(uint32_t branch, const std::vector<Neighbor> &candidates, uint32_t available,
                           std::vector<Neighbor> &out);
    uint32_t start_batch(uint32_t branch, uint32_t count);
    void complete_request(uint32_t id, uint32_t batch);
    void retire_evicted_request(uint32_t id, uint32_t batch);
    void complete_shadow_request(uint32_t id, bool consumed = true);
    void complete_stall_prefetch(uint32_t id);
    void note_shadow_feedback();
    void set_shadow_enabled(bool enabled);
    bool shadow_enabled() const { return _shadow_enabled; }
    void begin_steady_tail();
    void note_io_submission(uint32_t id);
    void record_exact_distance(uint32_t id, float distance);
    // Return true if the anchor needs adding to the exact result list.
    bool explore_page_anchor(const Neighbor &pq_anchor, float exact_distance);
    std::pair<bool, float> known_l_exact_boundary() const;
    std::pair<bool, float> l_admission_boundary() const;
    uint32_t l_unsubmitted_count() const;
    // Release physical in-flight occupancy at CQ harvest; return true when
    // the out-of-pool node should retain its buffer for deferred consumption.
    bool defer_evicted_completion(uint32_t slot);
    void defer_normal_completion(uint32_t slot);
    void defer_shadow_completion(uint32_t slot);
    size_t best_ready_shadow(const std::vector<std::pair<uint32_t, int>> &ready, bool exact_order) const;
    size_t best_ready_normal(const std::vector<std::pair<uint32_t, int>> &ready,
                             bool fast = false) const;
    uint32_t candidate_inflight() const { return _candidate_inflight; }
    void observe_shadow_candidate(const Neighbor &candidate);
    void note_shadow_phase(uint32_t id, uint8_t phase);
    uint8_t shadow_phase(uint32_t id) const;
    bool is_shadow_candidate(uint32_t id) const;
    bool is_shadow_promoted_candidate(uint32_t id) const;
    uint32_t consume_shadow_candidate(uint32_t id);
    void clear_shadow_promotion(uint32_t id);
    void mark_speculative(uint32_t id);
    void promote_completed_candidate(uint32_t id);
    void settle();
    void merge(uint32_t source, uint32_t target, bool covered = false);
    void set_width(uint32_t branch, uint32_t width);
    uint32_t promote_local_candidates_to_global();
    // Diagnostic interventions use a cloned scheduler, never the live rings.
    uint64_t state_hash() const;
    void take_single_pool(uint32_t width);
    uint32_t width(uint32_t branch) const { return _branches[branch].width; }
    uint32_t resolve(uint32_t branch) const;
    bool frontier_exhausted() const;
    bool active(uint32_t branch) const
    {
        return _lean_state ? (_active_mask & (1u << branch)) != 0 : resolve(branch) == branch;
    }
    bool seeds_active() const { return _seeds_active; }
    bool single_pool_active() const { return _single_pool_active; }
    bool finished() const;
    const Node *find(uint32_t id) const;
    const Node &node(uint32_t id) const { return _nodes.at(id); }
    uint8_t candidate_source(uint32_t id) const { return _nodes.at(id).source_mask; }
    void enable_global_l_eviction_trace(bool enabled) { _global_l_eviction_trace_enabled = enabled; }
    void set_global_l_eviction_context(double elapsed_us, bool page_scan_active, uint32_t page_index,
                                       uint8_t trigger_source, uint32_t parent_id)
    {
        _eviction_context_elapsed_us = elapsed_us;
        _eviction_context_page_scan_active = page_scan_active;
        _eviction_context_page_index = page_index;
        _eviction_context_trigger_source = trigger_source;
        _eviction_context_parent_id = parent_id;
    }
    const std::vector<ResidentPBSPGlobalLEvictionEvent> &global_l_eviction_trace() const
    {
        return _global_l_eviction_trace;
    }
    NeighborPriorityQueue &global_queue() { return _global; }
    const NeighborPriorityQueue &shadow_queue() const { return _shadow; }
    const std::vector<Branch> &branches() const { return _branches; }
    std::vector<Request> requests;
    uint32_t duplicate_skips = 0;
    uint32_t merges = 0;
    uint32_t budget_merges = 0;
    uint32_t width_increases = 0;
    uint32_t sum_width_merges = 0;
    uint32_t coverage_merges = 0;
    uint32_t completed_batches = 0;
    uint32_t critical_depth = 0;
    uint32_t steady_tail_critical_hops = 0;
    uint32_t queue_inserts = 0;
    uint32_t rejected_new_nodes = 0;
    uint32_t coverage_checks = 0;
    uint32_t known_neighbor_lookups = 0;
    uint32_t frontier_checks = 0;
    uint32_t frontier_covered_observations = 0;
    uint32_t frontier_merges = 0;
    uint32_t exhaustion_merges = 0;
    uint32_t redundancy_merges = 0;
    uint32_t single_pool_transitions = 0;
    uint32_t single_pool_plans = 0;
    uint32_t local_queue_bypasses = 0;
    uint32_t speculative_skips = 0;
    uint32_t issued_evictions = 0;
    uint32_t io_admission_deferred = 0;
    uint32_t io_admission_released = 0;
    uint32_t io_admission_evicted = 0;
    uint32_t io_admission_forced = 0;

  private:
    void insert_global(uint32_t id);
    void insert_global(uint32_t id, Node &value);
    void apply_graph_candidate(const Node &parent, const Neighbor &candidate, Node &value, bool inserted);
    void refresh_root_masks();
    bool globally_admitted(uint32_t id) const;
    bool branch_covered_by(uint32_t source, uint32_t target) const;
    bool effective_frontier_covered_by(uint32_t source, uint32_t target) const;
    bool confirm_frontier_coverage(uint32_t source, uint32_t target);
    tsl::robin_map<uint32_t, Node> _nodes;
    tsl::robin_map<uint32_t, uint8_t> _shadow_phase_masks;
    NeighborPriorityQueue _global;
    NeighborPriorityQueue _shadow;
    tsl::robin_map<uint32_t, uint8_t> _shadow_promoted;
    uint32_t _shadow_l = 0;
    uint32_t _global_l = 0;
    bool _stable_shadow = false;
    bool _shadow_enabled = true;
    bool _steady_tail_started = false;
    bool _page_io_admission = false;
    bool _startup_stratified = false;
    uint32_t _io_admission_width = 0;
    uint32_t _io_admission_page = 0;
    bool _global_l_eviction_trace_enabled = false;
    bool _eviction_context_page_scan_active = false;
    uint32_t _eviction_context_page_index = UINT32_MAX;
    uint8_t _eviction_context_trigger_source = 0;
    uint32_t _eviction_context_parent_id = UINT32_MAX;
    double _eviction_context_elapsed_us = 0;
    uint64_t _global_l_eviction_sequence = 0;
    std::vector<ResidentPBSPGlobalLEvictionEvent> _global_l_eviction_trace;
    std::vector<Branch> _branches;
    std::vector<Batch> _batches;
    uint32_t _maximum_width = 0;
    uint32_t _merge_batches = 0;
    bool _seeds_active = false;
    bool _lean_state = false;
    bool _sum_width_on_merge = false;
    bool _coverage_merge = false;
    bool _fast_state = false;
    bool _coverage_dirty = true;
    uint32_t _pending_requests = 0;
    uint32_t _candidate_inflight = 0; // admitted ISSUED nodes whose physical I/O is not complete
    bool _frontier_merge = false;
    bool _single_pool_after_merge = false;
    bool _single_pool_active = false;
    bool _sum_width_on_exhaustion = true;
    bool _independent_branch_l = false;
    bool _prefer_main_target = false;
    uint32_t _single_root = 0;
    uint32_t _frontier_confirm = 2;
    uint32_t _frontier_streak = 0;
    uint32_t _frontier_generation = UINT32_MAX;
    uint16_t _active_mask = 0;
    std::vector<uint32_t> _roots;
    std::vector<uint16_t> _root_masks;
};

} // namespace diskann
