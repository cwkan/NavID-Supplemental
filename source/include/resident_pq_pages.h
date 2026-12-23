#pragma once

#include <cstdint>
#include <array>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "pq.h"

namespace diskann
{
class VamanaGraphView;

// These are DRAM ID pages, not disk sectors. The global search-PQ array stays
// unchanged; selected pages can be copied into query-local packed scratch.
struct ResidentPQSearchParams
{
    std::string path;
    std::string adjacency_cache_path; // shared adjacency-only CSR, alternative to ID-page payload
    std::string hybrid_cache_path; // optional page-referencing complete adjacency rows beside ID pages
    std::string adjacency_cache_mode = "demand"; // demand | stall
    std::string bitmap_path;
    std::string local_bitmap_path;
    std::string representative_path;
    std::string packed_representative_path;
    std::string mode = "seed"; // seed | pbsp | single_async | single_async_double_pages | single_async_far10_pages | single_union_pages | double_async | double_async_far10
    uint32_t fanout = 1;
    uint32_t page_budget = 0; // 0 means all pages returned by fanout
    uint32_t candidates = 10;
    uint32_t representatives = 16;
    uint32_t nav_candidates = 0; // page-routing entries; 0 preserves nav_L capped at disk L
    uint32_t routing_top = 4; // closest representatives averaged for page ranking
    bool no_page_rerank = false; // keep the first page_budget navigation pages; skip representative routing
    bool pq_mmap = false; // map the global search-PQ code file read-only instead of copying it to heap
    uint32_t warmup_queries = 0; // native queries executed before timed search; 0 disables explicit warmup
    uint32_t page_prefetch = 0; // each scanned page submits its closest N nodes before scanning the next page
    bool page_prefetch_first_only = false; // submit only after the first selected page
    uint32_t prepacked_pages = 0; // bounded resident packed-page cache; 0 disables it
    std::string prepacked_policy = "lru"; // lru | fifo | sieve
    bool prepacked_eager = false; // fill prepacked_pages at startup using prepacked_selection
    bool prepacked_readonly = false; // freeze eager pages; lock-free hits and direct ADC on misses
    bool prepacked_warmup_only = false; // eager-build then release the pool before timed search
    bool prepacked_disable_hits = false; // retain the immutable pool but force all pages through miss/direct-gather path
    std::string prepacked_selection = "nav_locality"; // random | nav_locality
    uint32_t prepacked_batch_pages = 0; // stream eager warmup in bounded batches; 0 packs all selected pages at once
    bool prepacked_cpu_prefetch = false; // software-prefetch selected packed page IDs/codes before ADC
    bool representative_routing = false;
    bool packed_page_scan = false;
    bool direct_gather = false;
    bool numa_interleave = false;
    bool numa_startup_interleave = false; // set inherited memory policy before loading any query/index arrays
    bool representatives_only = false;
    uint32_t branch_rounds = 4;
    uint32_t initial_width = 6;
    uint32_t pbsp_max_inflight = 12; // requests/query, independent of page count and per-branch W
    bool pbsp_startup_overlap = true;
    bool pbsp_page_scan_pipeline = true; // submit first-page startup I/O before scanning later PQ pages
    uint32_t pbsp_page_scan_pipeline_width = 4; // startup I/O width for page-scan overlap
    uint32_t pbsp_page_scan_startup_pages = 1; // pages scanned before the first normal I/O batch
    bool pbsp_progressive_nav = false; // initial mem_L=nav_L, startup=1; exhausted pages trigger widening in stalls
    uint32_t pbsp_nav_step = 6; // independent of initial nav_L; preserve the original +6 default
    bool pbsp_nav_compute_fast = false; // exact batch grow + direct local-ID/page publication
    bool pbsp_nav_cq_probe = false; // diagnostic observer, never a performance setting
    bool pbsp_nav_gain_stop = false; // stop future widening after a complete new-page batch has zero global-L admissions
    bool pbsp_page_scan_round_robin = false; // rotate one chunk per page within each published navigation batch
    bool pbsp_progressive_width = false; // progressive nav: W8, page-driven growth and immediate IO, capped at W32
    uint32_t pbsp_progressive_width_step = 1; // additional slots per complete post-startup page
    uint32_t pbsp_progressive_width_cap = 32; // logical W cap; physical beam capacity remains W32
    uint32_t pbsp_progressive_width_page_interval = 1; // completed post-startup pages per width increase
    bool pbsp_progressive_width_pipeann = false; // add PipeANN frontier/waste-gated feedback growth
    bool pbsp_progressive_width_shared_half = false; // page and eligible feedback each contribute half a slot
    bool pbsp_progressive_width_pages = true; // false: keep page scanning but grow W only from PipeANN feedback
    bool pbsp_page_anchor_results = false; // completed page explores its navigation anchor, reusing exact nav distance
    bool pbsp_early_page_burst = false; // startup1/W12; total pages 2/4/6/8 issue four, then W+=1
    bool pbsp_startup_stratified = false; // first batch: W-2 nearest plus ranks ceil(L/2), ceil(3L/4)
    bool pbsp_io_priority_page_scan = false; // start single-pool search after page 1; scan later pages in I/O idle gaps
    bool pbsp_candidate_pool_width = false; // W counts only pool-resident reads; evicted CQEs are consumed in idle gaps
    bool pbsp_dynamic_width = false; // start narrow, double after page scan, restore at the rho threshold
    uint32_t pbsp_dynamic_width_initial = 0; // 0 derives half of beamwidth; otherwise use this initial W
    double pbsp_dynamic_width_rho_threshold = 0.8; // restore the initial W once rho reaches this value
    bool pbsp_dynamic_width_candidate_feedback = false; // alternate initial/max W based on top-initial-W candidate improvements
    uint32_t pbsp_page_scan_chunk = 512; // PQ IDs scanned between nonblocking completion polls
    bool pbsp_page_scan_fast_loop = false; // bypass scheduling while the normal I/O budget is full
    uint32_t pbsp_page_scan_adc_batch = 0; // 0: legacy gather; otherwise 4, 8 or 16 independent ADC lanes
    uint32_t pbsp_page_scan_prefetch = 16; // lookahead in IDs for the experimental page-only ADC kernel
    bool pbsp_progressive_page_filter = false; // exact PQ32 early reject of later-page IDs above global-L boundary
    bool pbsp_progressive_graph_filter = false; // also skip PQ suffixes for new graph IDs guaranteed outside global-L
    bool pbsp_page_scan_dedup = false; // remove IDs duplicated across selected PQ-ID pages before ADC
    bool pbsp_page_scan_no_dedup_fast = true; // compact single-pool startup; never removes scanned ID slots
    bool pbsp_page_scan_frontier_gate = false; // later-page IDs must beat the current unexpanded W-frontier
    bool pbsp_page_scan_per_page = false; // issue the startup width after every scanned page using extra slots
    bool pbsp_page_scan_dynamic = false; // allocate per-page overlap from marginal PQ admission
    bool pbsp_page_gain_stop = false; // stop after consecutive low-benefit live pages
    bool pbsp_page_gain_trace = false; // observe full scans without changing decisions
    uint32_t pbsp_page_gain_patience = 2;
    uint32_t pbsp_page_gain_max_new = 1; // new IDs surviving in global-L at page end
    double pbsp_page_gain_max_relative = 0.001; // sum of page-only relative L-boundary improvements
    bool pbsp_page_io_credits = false; // add one normal in-flight request per page contributing a new L candidate
    bool pbsp_page_io_credit_inflight_gate = false; // require a page candidate to beat a currently outstanding normal read
    bool pbsp_page_io_admission = false; // let new page tail candidates survive a later page or graph feedback before I/O
    bool pbsp_two_stage_scan = false; // scan the first half, then release the second half at candidate rho
    double pbsp_two_stage_scan_rho = 0.8;
    uint32_t pbsp_page_scan_overlap_budget = 0; // total page-overlap I/O cap; 0 means width * page count
    bool async_prefetch = false; // one candidate lookahead read per async-search read; independent of PICP
    bool pbsp_post_scan_prefetch = false; // snapshot L ranks [2W, 2W+L/2); consume only on normal demand
    bool pbsp_post_scan_lookahead_prefetch = false; // early rolling prefetch; consume only on normal demand
    uint32_t pbsp_post_scan_prefetch_ahead = 0; // adaptive; 0 starts from W/2, nonzero is a lower bound
    bool pbsp_post_scan_stall_prefetch = false; // one top-L prefetch pool of L/2 IDs; normal CQ harvest, stall work
    bool pbsp_post_scan_stall_consume = true; // consume undemanded READY pool entries during no-progress stalls
    bool pbsp_post_scan_stall_score_only = false; // score READY pool entries in stalls without expanding adjacency
    bool pbsp_post_scan_burst = false; // normal W -> max(W,global_L/2) once after scan
    uint32_t pbsp_post_scan_burst_decay = 2; // consume N normal nodes per refill while above W; 0 drops immediately
    bool pbsp_io_trace = false; // diagnostic normal request timeline; never used by scheduling
    uint32_t pbsp_io_trace_queries = 512; // first N queries; 0 traces all
    bool pbsp_ready_pq_order = false; // after scan archive CQEs, consume one READY by current L PQ order
    bool pbsp_ready_pq_fast = false; // bounded READY quantum, one schedule turn, batched nonurgent successors
    bool pbsp_physical_io_budget = false; // READY retains buffer but frees physical W; ceiling decay replaces credits
    bool pbsp_burst_demand_only = false; // burst extra reads stay optional until normal W scheduling demands them
    std::string pbsp_ready_submit_order = "legacy"; // legacy | consume_immediate | refill_first
    uint32_t pbsp_ready_feedback_reserve = 0; // slots left after the upcoming consumption's ceiling shrink
    bool pbsp_neighbor_first = false; // submit adjacency feedback before exact-result scoring
    bool pbsp_tail_retirement_pool = false; // normal requests use persistent owned buffers/context
    bool pbsp_tail_detach_evicted = false; // stop waiting when only out-of-L normal requests remain
    uint32_t pbsp_post_scan_prefetch_width = 0; // 0: bulk snapshot; >0: independent in-flight prefetch cap
    bool pbsp_post_scan_prefetch_trace = false; // record snapshot, prefetched and consumed IDs for validation
    std::string picp_history_path;
    std::string picp_mode = "off"; // off | lookup | prefetch; pure prefetch never adds seeds
    uint32_t picp_min_overlap = 3;
    uint32_t picp_max_records = 4;
    bool picp_capture = false;
    bool picp_capture_reads = false; // offline normal-admission trace; never used by search decisions
    std::string picp_match = "page_ids"; // page_ids | content_minhash
    std::string picp_content_signatures;
    float picp_min_similarity = 0.125f;
    bool picp_normal_io_first = false;
    std::string picp_adc_gate = "first_page"; // first_page | progressive
    uint32_t pbsp_cq_batch = 4; // harvest at most this many already-ready completions
    bool pbsp_coalesce_submissions = true;
    bool pbsp_lean_state = true;
    std::string pbsp_graph_io_order = "consume_first"; // consume_first | issue_first | hybrid_l2
    bool pbsp_wait_any = false; // wait for either branch ring, without spinning
    bool pbsp_feedback_pipeline = false; // branch-complete startup and immediate CQ feedback refill
    bool pbsp_fast_state = false; // prune permanent rejects and compact feedback/state bookkeeping
    uint32_t pbsp_submit_min = 1; // same-ring staging only; force submission before any blocking wait
    bool pbsp_frontier_merge = false;
    uint32_t pbsp_frontier_confirm = 2; // distinct main submission generations, not settle() calls
    bool pbsp_main_priority = false; // main CQ feedback first; aux quantum is one ready CQE
    bool pbsp_single_pool_after_merge = false;
    bool pbsp_sum_width_on_exhaustion = true; // legacy reference; new frontier policy sets false
    bool pbsp_split_l = false; // keep independent main/aux local candidate capacities
    uint32_t pbsp_main_l = 64;
    uint32_t pbsp_aux_l = 32;
    uint32_t pbsp_global_l = 0; // 0: use search L
    uint32_t pbsp_shadow_l = 0; // diagnostic frontier shadow capacity after global L
    uint32_t pbsp_shadow_io_budget = 0; // bounded extra shadow frontier reads per query
    uint32_t pbsp_shadow_io_normal_reserve = 1; // normal I/O slots protected from shadow reads
    bool pbsp_shadow_io_stall_only = false; // defer completed shadow reads until a real no-progress stall
    bool pbsp_shadow_io_steady_only = false; // submit shadow reads only after frontier exhaustion with pending I/O
    bool pbsp_shadow_io_full_precision_gate = false; // compare completed exact distance with the selected L boundary
    std::string pbsp_shadow_io_gate_boundary = "pq_l"; // pq_l: normal L admission threshold; known_exact: old reference
    bool pbsp_shadow_io_strict_stall = false; // score/expand shadow only in stall; stop all shadow processing at L convergence
    bool pbsp_stall_ready_quantum = false; // score one ready shadow, then recheck normal feedback
    bool pbsp_shadow_prefetch_in_stall = false; // submit independent shadow reads only at a no-progress gap
    uint32_t pbsp_stall_neighbor_chunk = 0; // 0: whole node; >0: resumable adjacency quantum
    bool pbsp_stall_result_order = false; // order appended exact results in bounded no-progress gaps
    uint32_t pbsp_shadow_io_width = 0; // 0: shared W; >0: independent shadow physical slots including retired reads
    double pbsp_shadow_io_occupancy_threshold = 0.9; // trigger from current L's ISSUED+EXPANDED fraction
    double pbsp_shadow_io_enable_threshold = 0.9; // deferred shadow-L enable threshold
    bool pbsp_shadow_io_deferred_enable = false; // enable shadow-L only after occupancy reaches the threshold
    bool pbsp_shadow_io_slack_guard = true; // skip reads predicted to finish after the normal drain window
    bool pbsp_shadow_io_two_stage = true; // score CQEs once, expand exact-ranked ready nodes only in stall
    uint32_t pbsp_shadow_expand_budget = 2; // independent per-query adjacency expansion cap; 0 is score-only
    bool pbsp_transfer_width_on_exit = false; // transfer auxiliary W to main on aux exit/merge
    bool pbsp_merge_counterfactual = false; // diagnostic clones; not a hardware performance measurement
    std::string pbsp_merge_policy = "legacy"; // legacy | early | protect6 | frozen

    uint32_t navigation_candidate_count(uint32_t nav_L, uint64_t disk_L) const;
};

uint64_t resident_pq_code_hash(const uint8_t *codes, uint64_t bytes);

void resident_pq_numa_interleave(void *address, uint64_t bytes);
void resident_pq_numa_startup_interleave();

struct ResidentPQPageScore
{
    uint32_t page = 0;
    float score = 0;
};

struct ResidentPQPages
{
    uint64_t num_points = 0;
    uint64_t dim = 0;
    uint64_t chunks = 0;
    uint64_t code_hash = 0;
    uint64_t stored_ids = 0; // 0: legacy disjoint permutation; >0: overlapping navigation-centred pages
    uint32_t ids_per_page = 1024;
    uint32_t max_fanout = 1;
    std::vector<uint32_t> ids;       // disjoint permutation (v1) or overlapping page rows (v2)
    std::vector<uint32_t> nav_ids;   // sorted global navigation tags
    std::vector<uint32_t> nav_pages; // nav_ids.size() * max_fanout; home page first

    uint64_t num_pages() const;
    uint64_t mem_bytes() const;
    uint64_t page_size(uint32_t page) const;
    // Earliest selected startup page containing id, or UINT32_MAX. No ID hash table.
    uint32_t startup_page_owner(uint32_t id, const std::vector<uint32_t> &selected, uint32_t startup) const;
    void validate() const;
    void save(const std::string &path) const;
    static ResidentPQPages load(const std::string &path);
    std::vector<uint32_t> select_pages(const uint32_t *seeds, size_t count, uint32_t fanout) const;
    void select_pages(const uint32_t *seeds, size_t count, uint32_t fanout, std::vector<uint32_t> &result) const;
};

// Logical anchor-specific pages backed by shared, non-overlapping physical
// PQ pages. Each logical page is represented by a list of physical page IDs
// and one 1024-bit slot mask per physical page. The physical page permutation
// is stored once; logical pages never duplicate node IDs.
struct ResidentPQBitmapPages
{
    static constexpr uint32_t MASK_WORDS = 16;

    uint64_t num_points = 0;
    uint64_t dim = 0;
    uint64_t chunks = 0;
    uint64_t code_hash = 0;
    uint32_t logical_ids_per_page = 1024;
    uint32_t physical_ids_per_page = 1024;
    uint32_t max_fanout = 1;
    std::vector<uint32_t> physical_ids;       // one globally unique ID per physical slot
    std::vector<uint32_t> nav_ids;            // sorted navigation IDs
    std::vector<uint32_t> nav_pages;          // nav_ids.size() * max_fanout logical pages
    std::vector<uint64_t> logical_offsets;    // logical page -> descriptor range
    std::vector<uint32_t> physical_page_ids;  // one physical page ID per descriptor
    std::vector<uint64_t> slot_masks;         // [descriptor][MASK_WORDS]

    uint64_t num_logical_pages() const;
    uint64_t num_physical_pages() const;
    uint64_t mem_bytes() const;
    uint64_t logical_page_size(uint32_t page) const;
    void validate() const;
    void save(const std::string &path) const;
    static ResidentPQBitmapPages load(const std::string &path);
    std::vector<uint32_t> select_pages(const uint32_t *seeds, size_t count, uint32_t fanout) const;
    void page_ids(uint32_t page, std::vector<uint32_t> &out) const;
    void representative_ids(uint32_t page, uint32_t count, std::vector<uint32_t> &out) const;
};

// Anchor-specific logical pages encoded with topology-group-local dictionaries.
// Each group stores its union of global node IDs once; every logical page in
// that group stores an exact bitmap over the union. The representation is
// lossless at the per-page ID-set level and does not depend on a fixed global
// ID width such as 27 bits.
struct ResidentPQLocalBitmapPages
{
    uint64_t num_points = 0;
    uint64_t dim = 0;
    uint64_t chunks = 0;
    uint64_t code_hash = 0;
    uint32_t logical_ids_per_page = 1024;
    uint32_t group_page_target = 64;
    uint32_t max_group_ids = 16384;
    uint32_t max_fanout = 1;
    uint32_t routing_representatives = 64;
    std::vector<uint32_t> nav_ids;
    std::vector<uint32_t> nav_pages;
    std::vector<uint64_t> group_offsets;       // group -> dictionary ID range
    std::vector<uint32_t> page_groups;         // logical page -> group
    std::vector<uint16_t> page_counts;         // exact number of IDs in page
    std::vector<uint64_t> page_bitmap_offsets; // logical page -> uint64 bitmap offset
    std::vector<uint32_t> page_bitmap_words;   // number of uint64 words per page
    std::vector<uint32_t> dictionary_ids;      // concatenated group-local dictionaries
    std::vector<uint64_t> bitmaps;             // concatenated exact page bitmaps
    std::vector<uint32_t> page_representatives; // original logical-page order for page routing

    uint64_t num_logical_pages() const;
    uint64_t num_groups() const;
    uint64_t mem_bytes() const;
    uint64_t logical_page_size(uint32_t page) const;
    void validate() const;
    void save(const std::string &path) const;
    static ResidentPQLocalBitmapPages load(const std::string &path);
    std::vector<uint32_t> select_pages(const uint32_t *seeds, size_t count, uint32_t fanout) const;
    void page_ids(uint32_t page, std::vector<uint32_t> &out) const;
    void representative_ids(uint32_t page, uint32_t count, std::vector<uint32_t> &out) const;
};

// Query-local packed working set for the selected resident pages. IDs are
// packed in page order and PQ codes are transposed as [chunk][packed node].
// This avoids duplicating the full global PQ array while making a small page
// selection contiguous for the ADC scan.
struct PackedResidentPQPages
{
    uint32_t chunks = 0;
    std::vector<uint32_t> page_offsets;

    uint64_t num_pages() const;
    uint64_t num_nodes() const;
    uint64_t mem_bytes() const;
    uint64_t payload_bytes() const;
    const uint32_t *ids() const;
    const uint8_t *codes() const;
    void pack(const ResidentPQPages &pages, const uint8_t *all_codes,
              const std::vector<uint32_t> &selected_pages, uint8_t *row_scratch);
    void validate() const;

  private:
    std::unique_ptr<uint8_t, void (*)(void *)> _storage{nullptr, diskann::aligned_free};
    uint64_t _capacity_bytes = 0;
    uint64_t _code_offset = 0;
    uint64_t _num_nodes = 0;
};

// One immutable, query-independent packed resident page. IDs are stored once
// and PQ codes are transposed as [chunk][node] so the page can be scanned
// without rebuilding its layout for every query.
struct ResidentPQPackedPage
{
    uint32_t page = 0;
    uint32_t chunks = 0;
    std::vector<uint32_t> ids;
    std::vector<uint8_t> codes;

    uint64_t payload_bytes() const;
};

// Non-owning ID row plus an immutable slice of one aligned code pool. The
// source ResidentPQPages must outlive the cache and must not resize its IDs.
struct ResidentPQPackedPageView
{
    uint32_t page = 0;
    uint32_t chunks = 0;
    uint32_t count = 0;
    const uint32_t *ids = nullptr;
    const uint8_t *codes = nullptr; // [chunk][node], each page starts on a 64B boundary
};

// Bounded process-wide cache for packed resident pages. The cache key is the
// resident page ID, not a navigation-entry reference. Entries are immutable
// after insertion and returned through shared_ptr in mutable LRU mode, so an
// eviction cannot invalidate a concurrent scan. Readonly eager mode builds one
// aligned code pool directly, borrows original ID rows, and uses compact slots.
class ResidentPQPackedPageCache
{
  public:
    struct Lookup
    {
        std::shared_ptr<const ResidentPQPackedPage> page;
        bool hit = false;
    };

    ResidentPQPackedPageCache(const ResidentPQPages *pages, const uint8_t *all_codes, uint32_t capacity_pages,
                             bool readonly = false, const std::string &policy = "lru");

    Lookup get_or_pack(uint32_t page, uint8_t *row_scratch);
    uint32_t prepack_random_navigation_pages(uint32_t target_pages, uint64_t seed, uint8_t *row_scratch);
    uint32_t prepack_random_navigation_pages_streaming(uint32_t target_pages, uint32_t batch_pages,
                                                       uint64_t seed, uint8_t *row_scratch);
    uint32_t prepack_navigation_locality_pages(uint32_t target_pages, uint8_t *row_scratch);
    void freeze();
    const ResidentPQPackedPageView *find_frozen(uint32_t page) const;
    uint64_t frozen_code_bytes() const;
    uint64_t mem_bytes() const;
    uint64_t size() const;
    uint32_t capacity_pages() const;

  private:
    struct CacheEntry
    {
        std::shared_ptr<ResidentPQPackedPage> page;
        std::list<uint32_t>::iterator lru_position;
    };

    const ResidentPQPages *_pages = nullptr;
    const uint8_t *_all_codes = nullptr;
    uint32_t _capacity_pages = 0;
    uint64_t _payload_bytes = 0;
    std::list<uint32_t> _lru;
    std::unordered_map<uint32_t, CacheEntry> _entries;
    std::unordered_map<uint32_t, bool> _sieve_visited;
    mutable std::mutex _mutex;
    bool _readonly = false;
    enum class Policy
    {
        LRU,
        FIFO,
        SIEVE
    };
    Policy _policy = Policy::LRU;
    std::list<uint32_t>::iterator _sieve_hand;
    std::vector<uint32_t> _frozen_slots; // 0: absent, otherwise one-based view index
    std::vector<ResidentPQPackedPageView> _frozen_views;
    std::unique_ptr<uint8_t, void (*)(void *)> _frozen_codes{nullptr, diskann::aligned_free};
    uint64_t _frozen_code_bytes = 0;

    uint32_t prepack_selected_pages(const std::vector<uint32_t> &pages);
    void initialize_frozen_storage(const std::vector<uint32_t> &pages);
};

// Query-independent page representatives. The representative file is kept
// separate from the page permutation so an existing page artifact remains a
// valid control arm.
struct ResidentPQRepresentatives
{
    uint64_t num_points = 0;
    uint64_t code_hash = 0;
    uint64_t stored_pages = 0; // v2 explicit count for overlapping pages; 0 retains legacy v1 inference
    uint32_t ids_per_page = 0;
    uint32_t representatives_per_page = 0;
    std::vector<uint32_t> ids; // fixed representatives_per_page IDs per page

    uint64_t num_pages() const;
    uint64_t mem_bytes() const;
    const uint32_t *page_ids(uint32_t page) const;
    void validate() const;
    void save(const std::string &path) const;
    static ResidentPQRepresentatives load(const std::string &path);
};

// Representative IDs and their PQ codes packed per page. Codes are stored as
// [page][chunk][representative] to match pq_dist_lookup_packed().
struct ResidentPQPackedRepresentatives
{
    uint64_t num_points = 0;
    uint64_t code_hash = 0;
    uint64_t stored_pages = 0;
    uint32_t ids_per_page = 0;
    uint32_t representatives_per_page = 0;
    uint32_t chunks = 0;
    std::vector<uint32_t> ids;
    std::vector<uint8_t> codes;

    uint64_t num_pages() const;
    uint64_t mem_bytes() const;
    const uint32_t *page_ids(uint32_t page) const;
    const uint8_t *page_codes(uint32_t page) const;
    void validate() const;
    void save(const std::string &path) const;
    static ResidentPQPackedRepresentatives load(const std::string &path);
};

ResidentPQPackedRepresentatives build_packed_representatives(const ResidentPQRepresentatives &representatives,
                                                             const uint8_t *codes, uint32_t chunks,
                                                             uint32_t threads);

// Select IDs nearest to each page's primary anchor in the existing search-PQ
// reconstruction space. This is query-independent and does not read GT/traces.
ResidentPQRepresentatives build_anchor_pq_representatives(FixedChunkPQTable &table, const uint8_t *codes,
                                                           const ResidentPQPages &pages,
                                                           uint32_t representatives_per_page,
                                                           uint32_t threads);

// Seed each page with multiple navigation anchors, then fill by PQ-space
// farthest-point sampling over a bounded page-local candidate set.
ResidentPQRepresentatives build_branch_diverse_pq_representatives(FixedChunkPQTable &table, const uint8_t *codes,
                                                                   const ResidentPQPages &pages,
                                                                   uint32_t representatives_per_page,
                                                                   uint32_t threads);

// Balanced recursive bisection in the *centred, rotated* PQ reconstruction
// space. Translation/OPQ are not applied again to reconstructed codes.
ResidentPQPages build_resident_pq_pages(FixedChunkPQTable &table, const uint8_t *codes,
                                       uint64_t num_points, uint32_t dim, uint32_t chunks,
                                       std::vector<uint32_t> nav_ids, uint32_t ids_per_page,
                                       uint32_t max_fanout, uint32_t iterations, uint32_t threads);

// Capacity-bounded directed Vamana BFS packing. Unlike PQ-space bisection,
// neither packing nor nav-to-page routing uses vector/PQ similarity.
ResidentPQPages build_topology_resident_pq_pages(const VamanaGraphView &graph, const uint8_t *codes,
                                                uint64_t num_points, uint32_t dim, uint32_t chunks,
                                                std::vector<uint32_t> nav_ids, uint32_t ids_per_page,
                                                uint32_t max_fanout, uint32_t page_probe_nodes,
                                                uint32_t threads);

// Pack IDs by deterministic random walks of length 1..3 from sampled navigation
// anchors. This is a DRAM ID-page layout; PQ codes remain in the global array.
ResidentPQPages build_nav3hop_random_resident_pq_pages(const VamanaGraphView &graph, const uint8_t *codes,
                                                       uint64_t num_points, uint32_t dim, uint32_t chunks,
                                                       std::vector<uint32_t> nav_ids, uint32_t ids_per_page,
                                                       uint32_t max_fanout, uint32_t random_seed,
                                                       uint32_t threads);
ResidentPQPages build_anchor_neighborhood_resident_pq_pages(
    const VamanaGraphView &graph, FixedChunkPQTable &table, const uint8_t *codes,
    uint32_t dim, uint32_t chunks, std::vector<uint32_t> nav_ids,
    uint32_t ids_per_page, uint32_t third_hop_branches, uint32_t threads);

struct ResidentPQRepairParams
{
    uint32_t nearest_keep = 448;
    uint32_t representatives = 64;
    uint32_t neighbors = 8;
    uint32_t third_hop_branches = 16;
    uint32_t rounds = 2;
    float distance_ratio = 1.25f; // squared PQ distance relative to original page radius
};

struct ResidentPQRepairResult
{
    ResidentPQPages pages;
    uint64_t initial_unique = 0;
    uint64_t final_unique = 0;
    std::vector<uint64_t> round_swaps;
    std::vector<uint32_t> page_swaps;
    std::vector<uint64_t> initial_multiplicity;
    std::vector<uint64_t> multiplicity;
};

// Preserve the original nearest prefix and uniform routing positions. Replace
// locally duplicated tail members with uncovered, bounded-neighborhood IDs.
// Parallel proposals and a deterministic serial commit avoid losing the last
// copy of an old ID or assigning one uncovered ID to several pages.
ResidentPQRepairResult repair_resident_pq_page_coverage(
    const VamanaGraphView &graph, const VamanaGraphView &navigation_graph,
    FixedChunkPQTable &table, const uint8_t *codes, const ResidentPQPages &original,
    const std::vector<uint32_t> &navigation_tags, const ResidentPQRepairParams &params,
    uint32_t threads);

struct ResidentPQTopologyMixParams
{
    uint32_t nearest_keep = 448;
    uint32_t representatives = 64;
    uint32_t topology_slots = 32;
    uint32_t third_hop_branches = 16;
    uint32_t candidate_limit = 256;
    uint32_t signature_limit = 16;
    float max_pq_ratio = 1.25f;
    uint32_t min_topology_gain = 4;
};

struct ResidentPQTopologyMixResult
{
    ResidentPQPages pages;
    uint64_t changed_positions = 0;
    uint64_t pages_with_insufficient_candidates = 0;
    uint64_t pq_rejected_candidates = 0;
    uint64_t gain_rejected_candidates = 0;
    std::vector<uint64_t> selected_depth;
    std::vector<uint64_t> selected_core_hop;
    std::vector<uint64_t> selected_branch;
    std::vector<uint64_t> candidate_count_histogram;
};

// Keep the nearest-neighbor body and routing positions fixed. Fill a small
// tail with graph-distant representatives from the anchor's bounded local
// 1--3-hop branches. Selection greedily maximizes novel one-hop topology
// signatures outside the original page while favoring larger estimated
// forward distance from the protected body.
ResidentPQTopologyMixResult build_resident_pq_topology_mix(
    const VamanaGraphView &graph, FixedChunkPQTable &table, const uint8_t *codes,
    const ResidentPQPages &original, const ResidentPQTopologyMixParams &params,
    uint32_t threads);

struct ResidentPQOneHopClosureParams
{
    uint32_t nearest_keep = 448;
    uint32_t representatives = 64;
    uint32_t closure_slots = 32;
    uint32_t proxy_count = 8;
    uint32_t root_candidates = 64;
    uint32_t rank_limit = 40;
    uint32_t proxy_support = 2;
    float max_pq_ratio = 1.10f;
};

struct ResidentPQOneHopClosureResult
{
    ResidentPQPages pages;
    uint64_t changed_positions = 0;
    uint64_t pages_with_insufficient_candidates = 0;
    uint64_t candidate_count = 0;
    uint64_t pq_gate_rejected = 0;
    uint64_t closure_gate_rejected = 0;
    std::vector<uint64_t> selected_proxy_support;
};

// Preserve the nearest-neighbor body and routing positions. Replace a small
// tail only with directed one-hop successors that are likely to enter the
// first beam expansion under multiple anchor-local PQ proxies. This emulates
// the serving ADC ranking and the W=8 first expansion without query traces or
// GT.
ResidentPQOneHopClosureResult build_resident_pq_one_hop_closure(
    const VamanaGraphView &graph, FixedChunkPQTable &table, const uint8_t *codes,
    const ResidentPQPages &original, const ResidentPQOneHopClosureParams &params,
    uint32_t threads);

struct ResidentPQCoverageBuildParams
{
    uint32_t ids_per_page = 512;
    uint32_t groups = 8;
    uint32_t third_hop_branches = 16;
    uint32_t competitors = 4;
    uint32_t representatives = 64;
    uint32_t nearest_keep = 0; // conservative layout: total nearest-ID slots; 0 => 7/8 of page
    uint32_t preferred_forward_hops = 3; // soft preference; deeper fallback remains eligible
    uint32_t nav_limit = 0; // construction timing only; 0 builds all navigation pages
    bool directional_third_hop = false;
    bool conservative = false;
};

struct ResidentPQCoveragePageStats
{
    uint32_t candidates = 0;
    uint32_t second_hop = 0;
    uint32_t groups = 0;
    uint32_t core = 0;
    uint32_t body = 0;
    uint32_t portals = 0;
    uint32_t core_overlap = 0;
    uint32_t nearest_overlap = 0;
    uint32_t competitor_count = 0;
};

struct ResidentPQCoverageBuildResult
{
    ResidentPQPages pages;
    ResidentPQPages nearest_pages; // exact nearest-ID control from the SAME candidate pool
    ResidentPQRepresentatives representatives;
    std::vector<ResidentPQCoveragePageStats> stats;
};

// Query-independent, overlapping navigation pages. The local core is preserved;
// other slots cover angular groups/radial bands and outgoing topology portals.
// Navigation-graph neighbors give a SOFT local responsibility estimate, not an
// exact Voronoi assignment. Representatives are embedded at the default uniform
// routing positions so serving needs no additional resident representative file.
ResidentPQCoverageBuildResult build_navigation_coverage_resident_pq_pages(
    const VamanaGraphView &graph, const VamanaGraphView &navigation_graph,
    FixedChunkPQTable &table, const uint8_t *codes, uint32_t dim, uint32_t chunks,
    const std::vector<uint32_t> &navigation_tags, const ResidentPQCoverageBuildParams &params,
    uint32_t threads);

ResidentPQBitmapPages build_resident_pq_bitmap_pages(const ResidentPQPages &logical_pages,
                                                     const ResidentPQPages &physical_pages, uint32_t threads);

ResidentPQLocalBitmapPages build_resident_pq_local_bitmap_pages(
    const VamanaGraphView &graph, const ResidentPQPages &logical_pages,
    uint32_t group_page_target, uint32_t max_group_ids, uint32_t routing_representatives,
    uint32_t page_probe_nodes, uint32_t threads);

ResidentPQPages build_logical_order_physical_pq_pages(const ResidentPQPages &logical_pages,
                                                      const std::vector<uint32_t> &page_order,
                                                      uint32_t page_group_size);

struct ResidentPQPageLocality
{
    uint64_t edges = 0;
    uint64_t intra_page_edges = 0;
    uint64_t source_nodes = 0;
};

ResidentPQPageLocality measure_resident_pq_page_locality(const VamanaGraphView &graph,
                                                         const ResidentPQPages &pages, uint32_t samples);
} // namespace diskann
