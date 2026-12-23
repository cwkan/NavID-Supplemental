// Included inside cached_beam_search's resident-page arm. All buffers and
// scheduler containers are query scratch. Shadow reads use a persistent buffer
// pool so unfinished speculative reads can retire outside query latency.
#if defined(DISKANN_IO_USE_IO_URING) && !defined(_WINDOWS)
{
    assert(!use_reorder_data && _nhood_cache.empty());
    const bool candidate_union_single = _resident_pq_params.mode == "single_union_pages";
    const bool single_protected_branch =
        _resident_pq_params.mode == "single_protected_far10_pages";
    const bool single_pool_async = candidate_union_single ||
                                   _resident_pq_params.mode == "single_async" ||
                                   _resident_pq_params.mode == "single_async_double_pages" ||
                                   _resident_pq_params.mode == "single_async_nearest4_pages" ||
                                   _resident_pq_params.mode == "single_async_nearest5_pages" ||
                                   _resident_pq_params.mode == "single_async_far10_pages";
    const bool page_scan_pipeline =
        single_pool_async && _resident_pq_params.pbsp_page_scan_pipeline;
    const bool io_priority_page_scan =
        page_scan_pipeline && _resident_pq_params.pbsp_io_priority_page_scan;
    const bool progressive_navigation = _resident_pq_params.pbsp_progressive_nav;
    const bool adjacency_mode = _resident_adjacency_cache != nullptr;
    const bool adjacency_proactive = adjacency_mode && _resident_pq_params.adjacency_cache_mode == "stall";
    const bool hybrid_mode = _resident_hybrid_cache != nullptr;
    ResidentHybridCursor hybrid_cursor(_resident_hybrid_cache.get());
    bool hybrid_cache_credit = false; // one row, <=128 IDs, per live near-page quantum
    std::vector<uint32_t> hybrid_neighbors;
    std::vector<uint32_t> hybrid_center_pages, hybrid_centers;
    size_t hybrid_center_page_head = 0;
    ResidentAdjacencyCursor adjacency_cursor(_resident_adjacency_cache.get());
    std::unordered_set<uint32_t> adjacency_demand_done;
    std::vector<uint32_t> adjacency_checked(MAX_IO_DEPTH, UINT32_MAX), adjacency_scan_ids, adjacency_opened;
    uint32_t adjacency_demand_published = 0;
    const bool nav_compute_fast = _resident_pq_params.pbsp_nav_compute_fast;
    const bool nav_gain_stop = _resident_pq_params.pbsp_nav_gain_stop;
    const bool round_robin_scan = _resident_pq_params.pbsp_page_scan_round_robin;
    ResidentPBSPPageRoundRobin page_rotation;
    ResidentPBSPNavBatchGain nav_batch_gain;
    const bool progressive_width = _resident_pq_params.pbsp_progressive_width;
    const bool pipeann_feedback_width = _resident_pq_params.pbsp_progressive_width_pipeann;
    ResidentPBSPProgressiveWidth page_width;
    page_width.increment = _resident_pq_params.pbsp_progressive_width_step;
    page_width.cap = _resident_pq_params.pbsp_progressive_width_cap;
    page_width.page_interval = _resident_pq_params.pbsp_progressive_width_page_interval;
    page_width.shared_half_credits = _resident_pq_params.pbsp_progressive_width_shared_half;
    if (progressive_width && beam_width != ResidentPBSPProgressiveWidth::maximum)
        throw std::invalid_argument("Progressive W uses -W32 as its upper bound; the first batch starts at W8");
    std::unordered_set<uint32_t> progressive_selected_pages;
    std::unordered_map<uint32_t, uint32_t> progressive_published_pages;
    if (progressive_navigation)
    {
        if (nav_compute_fast)
            for (uint32_t page : selected_pages) progressive_published_pages.emplace(page, _nav_L);
        else progressive_selected_pages.insert(selected_pages.begin(), selected_pages.end());
    }
    bool progressive_nav_exhausted = false;
    const bool page_anchor_results = _resident_pq_params.pbsp_page_anchor_results;
    ResidentPBSPPageAnchors page_anchors;
    const bool early_page_burst = _resident_pq_params.pbsp_early_page_burst;
    ResidentPBSPEarlyPageBurst early_burst;
    early_burst.reset((uint32_t)beam_width);
    const bool page_gain_enabled = _resident_pq_params.pbsp_page_gain_stop;
    const bool page_gain_trace = _resident_pq_params.pbsp_page_gain_trace;
    const bool measure_page_gain = page_gain_enabled || page_gain_trace;
    const bool page_io_credits = _resident_pq_params.pbsp_page_io_credits;
    const bool page_io_credit_inflight_gate = _resident_pq_params.pbsp_page_io_credit_inflight_gate;
    ResidentPBSPTwoStageScan staged_page_scan;
    staged_page_scan.enabled = _resident_pq_params.pbsp_two_stage_scan;
    staged_page_scan.first_pages = (uint32_t)selected_pages.size() / 2;
    staged_page_scan.threshold = _resident_pq_params.pbsp_two_stage_scan_rho;
    if (staged_page_scan.enabled &&
        (selected_pages.size() < 2 || selected_pages.size() % 2 != 0 ||
         _resident_pq_params.pbsp_page_scan_startup_pages > staged_page_scan.first_pages))
        throw std::invalid_argument("Two-stage page scanning needs an even selected page count and startup no larger than its first half");
    const uint32_t startup_page_count_for_measurement =
        page_scan_pipeline
            ? (io_priority_page_scan
                   ? std::min<uint32_t>(_resident_pq_params.pbsp_page_scan_startup_pages,
                                       (uint32_t)selected_pages.size())
                   : 1u)
            : 0u;
    const bool candidate_pool_width = _resident_pq_params.pbsp_candidate_pool_width;
    assert(!candidate_pool_width || io_priority_page_scan);
    const bool double_branch_async = _resident_pq_params.mode == "double_async" ||
                                     _resident_pq_params.mode == "double_async_far10";
    const bool branch_mode = double_branch_async || single_protected_branch;
    const bool feedback_pipeline = branch_mode && _resident_pq_params.pbsp_feedback_pipeline;
    const bool main_priority = branch_mode && _resident_pq_params.pbsp_main_priority;
    const bool split_branch_l = branch_mode && _resident_pq_params.pbsp_split_l;
    const bool local_union_l = split_branch_l || candidate_union_single;
    const bool transfer_width_on_exit =
        split_branch_l && _resident_pq_params.pbsp_transfer_width_on_exit;
    const bool compact_startup = io_priority_page_scan || feedback_pipeline || candidate_union_single ||
        (single_pool_async && _resident_pq_params.pbsp_single_pool_after_merge);
    const bool fast_state = _resident_pq_params.pbsp_fast_state;
    const uint32_t submit_min = _resident_pq_params.pbsp_submit_min;
    assert(submit_min > 0);
    const bool direct_staging = fast_state || submit_min > 1;
    const bool wait_any = double_branch_async && (_resident_pq_params.pbsp_wait_any || feedback_pipeline);
    const uint32_t branch_count = candidate_union_single || single_protected_branch ? 2u :
                                  (single_pool_async ? 1u :
                                   (double_branch_async ? 2u : (uint32_t)selected_pages.size()));
    auto &scheduler = query_scratch->resident_pbsp;
    const uint32_t request_limit = io_priority_page_scan
                                      ? std::min<uint32_t>(_resident_pq_params.pbsp_max_inflight, beam_width)
                                      : _resident_pq_params.pbsp_max_inflight;
    const bool dynamic_width = _resident_pq_params.pbsp_dynamic_width;
    const bool candidate_feedback_width =
        dynamic_width && _resident_pq_params.pbsp_dynamic_width_candidate_feedback;
    const uint32_t dynamic_initial_width =
        _resident_pq_params.pbsp_dynamic_width_initial == 0
            ? request_limit / 2
            : _resident_pq_params.pbsp_dynamic_width_initial;
    const uint32_t global_l = _resident_pq_params.pbsp_global_l == 0
                                  ? (uint32_t)l_search
                                  : _resident_pq_params.pbsp_global_l;
    const bool burst_demand_only = _resident_pq_params.pbsp_burst_demand_only;
    const bool post_scan_stall_prefetch = _resident_pq_params.pbsp_post_scan_stall_prefetch;
    const bool lookahead_prefetch = _resident_pq_params.pbsp_post_scan_lookahead_prefetch;
    const uint32_t stall_prefetch_pool_capacity = global_l / 2;
    const bool post_scan_stall_consume = _resident_pq_params.pbsp_post_scan_stall_consume;
    const bool post_scan_stall_score_only = _resident_pq_params.pbsp_post_scan_stall_score_only;
    const bool post_scan_burst = _resident_pq_params.pbsp_post_scan_burst && !burst_demand_only;
    assert(!dynamic_width || (io_priority_page_scan && !candidate_pool_width && !post_scan_burst &&
                              request_limit == beam_width && dynamic_initial_width > 0 &&
                              dynamic_initial_width < request_limit));
    const bool ready_pq_order = _resident_pq_params.pbsp_ready_pq_order;
    const bool ready_pq_fast = _resident_pq_params.pbsp_ready_pq_fast;
    const bool physical_io_budget = _resident_pq_params.pbsp_physical_io_budget;
    const auto &ready_submit_order = _resident_pq_params.pbsp_ready_submit_order;
    const bool explicit_ready_order = ready_submit_order != "legacy";
    const bool neighbor_first = _resident_pq_params.pbsp_neighbor_first;
    const bool tail_pool_enabled = _resident_pq_params.pbsp_tail_retirement_pool;
    const bool tail_detach = _resident_pq_params.pbsp_tail_detach_evicted;
    assert(!tail_detach || tail_pool_enabled);
    const bool refill_before_consume = ready_submit_order == "refill_first";
    const uint32_t ready_feedback_reserve = _resident_pq_params.pbsp_ready_feedback_reserve;
    const bool io_trace = stats != nullptr && stats->pbsp_io_trace_enabled;
    std::unique_ptr<ResidentNavCQProbe> nav_cq_probe;
    if (io_trace && _resident_pq_params.pbsp_nav_cq_probe)
    {
        const auto cq = static_cast<LinuxAlignedFileReader *>(reader.get())->diagnostic_cq_view(ctx);
        nav_cq_probe = std::make_unique<ResidentNavCQProbe>(cq.head, cq.tail);
        stats->pbsp_nav_quantum_trace.reserve(128);
    }
    assert(!io_trace || (single_pool_async && !candidate_pool_width &&
                        !_resident_pq_params.pbsp_post_scan_prefetch &&
                        !_resident_pq_params.async_prefetch &&
                        !_resident_pq_params.pbsp_page_scan_per_page &&
                        _resident_pq_params.picp_mode == "off" &&
                        _resident_pq_params.pbsp_shadow_io_budget == 0));
    const uint32_t burst_request_limit = _resident_pq_params.pbsp_post_scan_burst
                                            ? std::max(request_limit, global_l / 2) : request_limit;
    const uint32_t page_io_credit_limit = page_io_credits
        ? std::min<uint32_t>(_resident_pq_params.pbsp_max_inflight,
                             request_limit + (uint32_t)selected_pages.size() -
                                 (page_io_credit_inflight_gate ? startup_page_count_for_measurement : 0u))
        : burst_request_limit;
    const uint32_t burst_decay_ratio = _resident_pq_params.pbsp_post_scan_burst_decay;
    assert(burst_request_limit <= MAX_IO_DEPTH);
    assert(page_io_credit_limit <= MAX_IO_DEPTH);
    const bool async_prefetch = single_pool_async && _resident_pq_params.async_prefetch;
    const bool post_scan_prefetch = _resident_pq_params.pbsp_post_scan_prefetch ||
                                   lookahead_prefetch ||
                                   (post_scan_stall_prefetch && stall_prefetch_pool_capacity > 0) ||
                                   (burst_demand_only && burst_request_limit > request_limit);
    const uint32_t post_scan_width = (post_scan_stall_prefetch || lookahead_prefetch)
                                        ? (_resident_pq_params.pbsp_post_scan_prefetch_width == 0
                                               ? stall_prefetch_pool_capacity
                                               : std::min(stall_prefetch_pool_capacity,
                                                          _resident_pq_params.pbsp_post_scan_prefetch_width))
                                        : burst_demand_only ? burst_request_limit - request_limit
                                                            : _resident_pq_params.pbsp_post_scan_prefetch_width;
    const bool post_scan_prefetch_trace = stats != nullptr && _resident_pq_params.pbsp_post_scan_prefetch_trace;
    const uint32_t prefetch_slots = async_prefetch ? request_limit : 0;
    const std::string &graph_io_order = _resident_pq_params.pbsp_graph_io_order;
    const bool graph_io_order_enabled =
        single_pool_async && !candidate_pool_width && graph_io_order != "consume_first";
    const uint32_t deferred_normal_slots = graph_io_order_enabled ? request_limit : 0;
    const bool page_scan_per_page = page_scan_pipeline && _resident_pq_params.pbsp_page_scan_per_page;
    const bool dynamic_page_overlap = page_scan_per_page && _resident_pq_params.pbsp_page_scan_dynamic;
    const uint32_t page_scan_overlap_capacity =
        _resident_pq_params.pbsp_page_scan_pipeline_width * (uint32_t)selected_pages.size();
    const uint32_t page_scan_overlap_slots =
        page_scan_per_page
            ? (_resident_pq_params.pbsp_page_scan_overlap_budget > 0
                   ? std::min(_resident_pq_params.pbsp_page_scan_overlap_budget, page_scan_overlap_capacity)
                   : page_scan_overlap_capacity)
            : 0;
    assert(!page_scan_per_page || !async_prefetch);
    // W is a logical candidate-pool budget in this mode. Retain separate
    // buffers for evicted reads until they are harvested and consumed.
    const uint32_t shadow_slots = _resident_pq_params.pbsp_shadow_io_budget;
    const uint32_t shadow_width = _resident_pq_params.pbsp_shadow_io_width;
    const bool independent_shadow = shadow_width > 0;
    if (page_io_credits &&
        (!io_priority_page_scan || _resident_pq_params.mode != "single_async" || dynamic_width ||
         candidate_pool_width || post_scan_burst || physical_io_budget || async_prefetch ||
         post_scan_prefetch || page_scan_per_page || independent_shadow || ready_pq_order ||
         _resident_pq_params.pbsp_max_inflight <= request_limit))
        throw std::invalid_argument("Page IO credits require fixed-W single_async IO-priority scan and max_inflight greater than W");
    if (page_io_credit_inflight_gate && !page_io_credits)
        throw std::invalid_argument("The in-flight page IO credit gate requires page IO credits");
    const bool stall_prefetch = _resident_pq_params.pbsp_shadow_prefetch_in_stall;
    const uint32_t stall_neighbor_chunk = _resident_pq_params.pbsp_stall_neighbor_chunk;
    const double shadow_rho_threshold = _resident_pq_params.pbsp_shadow_io_occupancy_threshold;
    const double shadow_enable_threshold = _resident_pq_params.pbsp_shadow_io_enable_threshold;
    const bool shadow_deferred_enable = _resident_pq_params.pbsp_shadow_io_deferred_enable;
    const bool shadow_two_stage = _resident_pq_params.pbsp_shadow_io_two_stage &&
                                  _resident_pq_params.pbsp_shadow_io_stall_only;
    const bool shadow_strict_stall = _resident_pq_params.pbsp_shadow_io_strict_stall;
    assert(!shadow_strict_stall || _resident_pq_params.pbsp_shadow_io_stall_only);
    assert(!shadow_deferred_enable || (independent_shadow && _resident_pq_params.pbsp_shadow_l > 0));
    assert(shadow_enable_threshold >= 0 && shadow_enable_threshold <= 1);
    assert(!(stall_prefetch || stall_neighbor_chunk > 0) || post_scan_stall_prefetch ||
           (independent_shadow && shadow_strict_stall && shadow_two_stage &&
            fast_state && _resident_pq_params.pbsp_lean_state &&
            !_resident_pq_params.pbsp_shadow_io_full_precision_gate));
    assert(!post_scan_stall_score_only ||
           (post_scan_stall_prefetch && post_scan_stall_consume));
    assert(!post_scan_stall_consume || !post_scan_stall_prefetch ||
           post_scan_stall_score_only || stall_neighbor_chunk > 0);
    const bool pq_l_gate = _resident_pq_params.pbsp_shadow_io_gate_boundary == "pq_l";
    assert(pq_l_gate || _resident_pq_params.pbsp_shadow_io_gate_boundary == "known_exact");
    const uint32_t shadow_expand_budget = _resident_pq_params.pbsp_shadow_expand_budget;
    if (early_page_burst &&
        (!io_priority_page_scan || _resident_pq_params.mode != "single_async" ||
         beam_width != 12 || startup_page_count_for_measurement != 1 ||
         selected_pages.size() != 16 || _resident_pq_params.pbsp_page_scan_chunk != 512 ||
         _resident_pq_params.pbsp_max_inflight < early_burst.physical_limit() ||
         dynamic_width || page_io_credits || candidate_pool_width || post_scan_burst ||
         physical_io_budget || async_prefetch || post_scan_prefetch || page_scan_per_page ||
         shadow_slots != 0 || ready_pq_order || tail_pool_enabled || graph_io_order_enabled ||
         staged_page_scan.enabled || page_gain_enabled || _resident_pq_params.pbsp_page_io_admission ||
         _resident_pq_params.picp_mode != "off"))
        throw std::invalid_argument("Early-page bursts require startup1/W12, 16x512 pages, >=28 physical slots and an otherwise ordinary single-async pipeline");
    const uint32_t max_normal_request_limit = early_page_burst ? early_burst.physical_limit() :
        page_io_credits ? page_io_credit_limit : burst_request_limit;
    const uint32_t scheduler_request_slots = candidate_pool_width
        ? MAX_IO_DEPTH
        : std::max(std::min<uint32_t>(MAX_IO_DEPTH, max_normal_request_limit +
                       (physical_io_budget ? request_limit : 0)) +
                       prefetch_slots + shadow_slots + deferred_normal_slots,
                   page_scan_overlap_slots);
    assert(scheduler_request_slots <= MAX_IO_DEPTH);
    const bool picp_enabled = _picp_history != nullptr && _resident_pq_params.picp_mode != "off";
    assert(!(neighbor_first || tail_pool_enabled) ||
           (single_pool_async && !candidate_pool_width && fast_state && !post_scan_prefetch &&
            !post_scan_burst && !ready_pq_order && !async_prefetch && !page_scan_per_page &&
            !picp_enabled && shadow_slots == 0 && !graph_io_order_enabled &&
            !_resident_pq_params.pbsp_shadow_io_full_precision_gate));
    assert(!independent_shadow ||
           (single_pool_async && !candidate_pool_width && !async_prefetch &&
            !page_scan_per_page && !picp_enabled && shadow_strict_stall && shadow_two_stage));
    assert(shadow_rho_threshold >= 0 && shadow_rho_threshold <= 1);
    const bool picp_prefetch = picp_enabled && _resident_pq_params.picp_mode == "prefetch";
    assert(!async_prefetch || !picp_enabled);
    assert(!page_scan_per_page || !picp_enabled);
    auto &picp_reads = query_scratch->picp_reads;
    auto &picp_ready = query_scratch->picp_ready_demands;
    auto &picp_ranked = query_scratch->picp_ranked;
    auto &picp_qualified_flags = query_scratch->picp_qualified_flags;
    auto &page_overlap_reads = query_scratch->page_overlap_reads;
    auto &page_overlap_ready = query_scratch->page_overlap_ready_demands;
    picp_qualified_flags.clear();
    const uint32_t prediction_slots = picp_prefetch ? _resident_pq_params.picp_max_records * 32 : 0;
    picp_reads.assign(prediction_slots, PICPRead{});
    picp_ready.clear();
    picp_ranked.clear();
    page_overlap_reads.assign(page_scan_overlap_slots, PICPRead{});
    page_overlap_ready.clear();
    uint32_t picp_count = 0, normal_active = 0, prefetch_active = 0;
    uint32_t async_prefetch_submitted = 0;
    const uint32_t keep = _resident_pq_params.candidates == 0
                              ? (uint32_t)l_search
                              : (uint32_t)std::min<uint64_t>(_resident_pq_params.candidates, l_search);
    const bool compact_no_dedup_startup = _resident_pq_params.pbsp_page_scan_no_dedup_fast &&
        !_resident_pq_params.pbsp_page_scan_dedup && io_priority_page_scan &&
        _resident_pq_params.mode == "single_async" && branch_count == 1 &&
        keep == (uint32_t)l_search && global_l == keep &&
        _resident_pq_params.pbsp_shadow_l == 0 && !page_scan_per_page && !picp_enabled;
    const uint64_t stride = num_sectors_per_node * defaults::SECTOR_LEN;
    const uint32_t initial_width = (single_pool_async && !candidate_union_single)
                                       ? (progressive_width ? ResidentPBSPProgressiveWidth::initial : dynamic_width
                                              ? dynamic_initial_width
                                              : std::min<uint32_t>(request_limit, (uint32_t)beam_width))
                                       : (candidate_union_single ? (uint32_t)beam_width
                                                                  : _resident_pq_params.initial_width);
    const uint32_t maximum_width = early_page_burst ? early_burst.initial + 4 :
        page_io_credits ? page_io_credit_limit : post_scan_burst ? burst_request_limit : (branch_mode
                                       ? (uint32_t)beam_width + _resident_pq_params.initial_width
                                       : (uint32_t)beam_width);
    const uint32_t graph_io_order_limit =
        graph_io_order == "hybrid_l2"
            ? global_l / 2
            : (graph_io_order == "issue_first"
                   ? (std::numeric_limits<uint32_t>::max)()
                   : 0);
    scheduler.reset(branch_count, (uint32_t)l_search, initial_width, maximum_width,
                    scheduler_request_slots, _resident_pq_params.branch_rounds, _resident_pq_params.pbsp_lean_state,
                    branch_mode && (!split_branch_l || transfer_width_on_exit),
                    branch_mode, fast_state,
                    branch_mode && _resident_pq_params.pbsp_frontier_merge,
                    io_priority_page_scan || candidate_union_single || _resident_pq_params.pbsp_single_pool_after_merge,
                    branch_mode && _resident_pq_params.pbsp_sum_width_on_exhaustion,
                    _resident_pq_params.pbsp_frontier_confirm,
                    local_union_l ? _resident_pq_params.pbsp_main_l : 0,
                    local_union_l ? _resident_pq_params.pbsp_aux_l : 0,
                    local_union_l, branch_mode && split_branch_l,
                    global_l, _resident_pq_params.pbsp_shadow_l,
                    shadow_slots > 0 || _resident_pq_params.pbsp_shadow_io_steady_only);
    scheduler.configure_page_io_admission(_resident_pq_params.pbsp_page_io_admission, request_limit);
    if (_resident_pq_params.pbsp_startup_stratified &&
        (early_page_burst || !io_priority_page_scan || candidate_pool_width || dynamic_width || branch_mode ||
         _resident_pq_params.pbsp_page_io_credits || _resident_pq_params.pbsp_page_scan_per_page ||
         _resident_pq_params.async_prefetch || _resident_pq_params.pbsp_post_scan_prefetch ||
         _resident_pq_params.pbsp_shadow_io_budget != 0))
        throw std::invalid_argument("Stratified startup supports ordinary fixed-W single-async page scanning only");
    scheduler.configure_startup_stratified(_resident_pq_params.pbsp_startup_stratified);
    scheduler.enable_global_l_eviction_trace(io_trace);
    if (shadow_deferred_enable) scheduler.set_shadow_enabled(false);
    if (branch_mode)
    {
        scheduler.set_width(0, (uint32_t)beam_width);
        scheduler.set_width(1, _resident_pq_params.initial_width);
    }
    if (candidate_union_single)
    {
        scheduler.set_width(0, (uint32_t)beam_width);
        scheduler.set_width(1, _resident_pq_params.initial_width);
    }
    const uint32_t prediction_tag_base = scheduler_request_slots;
    const uint32_t page_overlap_tag_base = prediction_tag_base + prediction_slots;
    query_scratch->reserve_pbsp_io(
        (page_overlap_tag_base + page_scan_overlap_slots) * stride);
    auto &reads = query_scratch->pbsp_reads;
    auto &tags = query_scratch->pbsp_tags;
    auto &batch_candidates = query_scratch->pbsp_batch_candidates;
    auto &prefetch_candidates = query_scratch->pbsp_prefetch_candidates;
    reads.reserve(scheduler_request_slots);
    tags.reserve(scheduler_request_slots);
    batch_candidates.reserve(scheduler_request_slots);
    prefetch_candidates.reserve(scheduler_request_slots);
    auto &best = query_scratch->resident_best;
    best.clear();
    best.reserve(keep);
    auto &seed_seen = query_scratch->resident_seed_seen;
    seed_seen.clear();
    auto &page_scan_seen = query_scratch->resident_page_scan_seen;
    page_scan_seen.clear();
    query_scratch->resident_startup_page_owner.clear();
    auto &evicted_ready = query_scratch->pbsp_ready_evicted;
    evicted_ready.clear();
    std::vector<AlignedRead> shadow_reads;
    std::vector<uint64_t> shadow_tags;
    shadow_reads.reserve(shadow_slots);
    shadow_tags.reserve(shadow_slots);
    std::vector<std::pair<uint32_t, int>> shadow_ready;
    shadow_ready.reserve(_resident_pq_params.pbsp_shadow_io_budget);
    std::vector<std::pair<uint32_t, int>> normal_ready;
    normal_ready.reserve(deferred_normal_slots);
    std::vector<std::pair<uint32_t, int>> priority_ready;
    if (ready_pq_order) priority_ready.reserve(scheduler_request_slots);
    if (_resident_pq_params.pbsp_page_scan_dedup)
    {
        const uint32_t reserve_scan_ids =
            (uint32_t)selected_pages.size() * pages.ids_per_page;
        if (page_scan_seen.bucket_count() * page_scan_seen.max_load_factor() < reserve_scan_ids)
            page_scan_seen.reserve(reserve_scan_ids);
    }
    const uint32_t reserve_seeds = fast_state ? keep * 4 : (uint32_t)selected_pages.size() * pages.ids_per_page;
    if (!fast_state || seed_seen.bucket_count() * seed_seen.max_load_factor() < reserve_seeds)
        seed_seen.reserve(reserve_seeds);
    auto *async_reader = static_cast<LinuxAlignedFileReader *>(reader.get());
    uint32_t pending = 0, shadow_pending = 0, shadow_active = 0;
    uint32_t next_branch = 0, scanned = 0;
    uint32_t raw_page_ids_scanned = 0;
    PQProgressiveADCCounts progressive_page_counts, progressive_graph_counts;
    uint32_t completed_scan_pages = 0, page_gain_low_streak = 0;
    std::vector<uint32_t> page_gain_new_ids;
    if (measure_page_gain) page_gain_new_ids.reserve(pages.ids_per_page);
    double current_page_relative_gain = 0;
    bool page_gain_full_at_start = false;
    uint32_t page_io_credit_values = 0;
    uint32_t raw_page_ids_at_first_batch = 0;
    uint32_t completed_page_id_slots = 0, completed_pages_at_first_batch = 0;
    uint32_t completed_slots_at_first_batch = 0;
    uint32_t unique_page_ids_at_first_batch = 0;
    bool first_page_batch_baseline_set = false;
    uint32_t normal_graph_ios_issued = 0;
    uint32_t normal_request_budget = progressive_width ? page_width.width :
        dynamic_width ? dynamic_initial_width : request_limit;
    if (progressive_width && stats != nullptr)
        stats->pbsp_progressive_width_initial = page_width.width;
    if (early_page_burst && stats != nullptr)
    {
        stats->pbsp_early_burst_initial_width = early_burst.initial;
        stats->pbsp_early_burst_physical_limit = scheduler_request_slots;
    }
    if (page_io_credits && stats != nullptr)
        stats->pbsp_page_io_credit_peak_limit = normal_request_budget;
    auto effective_request_limit = [&]() {
        return (progressive_width || dynamic_width || page_io_credits || early_page_burst)
                   ? normal_request_budget : request_limit;
    };
    auto grant_page_io_credit = [&]() {
        if (!page_io_credits || normal_request_budget >= page_io_credit_limit) return false;
        ++normal_request_budget;
        if (scheduler.single_pool_active()) scheduler.set_width(0, normal_request_budget);
        if (stats != nullptr)
        {
            ++stats->pbsp_page_io_credit_pages;
            stats->pbsp_page_io_credit_peak_limit = normal_request_budget;
        }
        return true;
    };
    bool burst_active = false, burst_restored = false;
    uint32_t burst_restore_reason = 0;
    ResidentPBSPWindowDecay burst_decay;
    ResidentPBSPPhysicalWindowDecay physical_decay;
    bool ready_schedule_done = false;
    uint32_t ready_order_stage = 0, ready_order_turn = 0, ready_order_trigger = UINT32_MAX;
    struct PostScanRead
    {
        PICPRead read;
        uint32_t buffer_slot = UINT32_MAX;
        int bytes = 0;
        bool exact_scored = false;
        float exact_distance = 0;
        uint32_t neighbor_offset = 0;
        bool resume_pending = false;
        bool ready_before_demand_check = false;
        uint32_t submit_normal_consumed = 0;
        uint32_t ordinal = 0;
        uint32_t trace_index = UINT32_MAX;
        uint64_t submit_cpu_ns = 0;
        double harvest_us = -1, demand_us = -1;
    };
    std::vector<PostScanRead> post_scan_reads;
    std::vector<std::pair<uint32_t, int>> post_scan_ready;
    uint32_t post_scan_submitted = 0, post_scan_pending = 0, post_scan_demand_pending = 0;
    uint32_t post_scan_demands = 0;
    uint32_t post_scan_next = 0;
    uint32_t normal_nodes_consumed = 0, lookahead_refill_generation = UINT32_MAX;
    auto &prefetch_ahead = query_scratch->pbsp_prefetch_ahead;
    uint32_t lookahead_ahead_max = 0;
    uint32_t lookahead_increases_at_start = 0, lookahead_decreases_at_start = 0;
    if (lookahead_prefetch)
    {
        prefetch_ahead.configure(request_limit, global_l,
                                 _resident_pq_params.pbsp_post_scan_prefetch_ahead);
        lookahead_ahead_max = prefetch_ahead.ahead;
        lookahead_increases_at_start = prefetch_ahead.increases;
        lookahead_decreases_at_start = prefetch_ahead.decreases;
        if (stats != nullptr)
            stats->pbsp_post_scan_prefetch_ahead_initial = prefetch_ahead.ahead;
    }
    auto normal_pending = [&]() { return pending + post_scan_demand_pending; };
    uint32_t refill_eviction_checkpoint = 0;
    bool startup_ids_captured = false;
    uint32_t page_overlap_active = 0, page_overlap_submitted = 0;
    bool page_scan_active = false;
    uint32_t eviction_trace_page_index = UINT32_MAX;
    std::array<uint32_t, 2> ring_pending = {0, 0};
    double wait_us = 0, scan_us = 0, adc_us = 0, prepack_us = 0, inflight_area = 0;
    double page_scan_dedup_us = 0, page_scan_live_dedup_us = 0;
    std::array<LinuxAlignedFileReader::Completion, MAX_IO_DEPTH> completed;
    std::array<uint32_t, defaults::MAX_GRAPH_DEGREE> known_ids;
    int last_completion_ring = -1;
    const bool separate_rings = double_branch_async;
    IOContext branch_contexts[2] = {ctx, ctx};
    IOContext shadow_context = data->pbsp_shadow_context;
    assert(shadow_context != nullptr);
    const auto shadow_pool = data->pbsp_shadow_pool;
    std::unique_lock<std::mutex> shadow_ownership(shadow_pool->mutex);
    if (shadow_slots > 0 || post_scan_prefetch || tail_pool_enabled) shadow_pool->configure(stride);
    IOContext normal_context = tail_pool_enabled ? shadow_context : ctx;
    if (tail_pool_enabled)
    {
        branch_contexts[0] = normal_context;
        if (stats != nullptr)
        {
            stats->pbsp_tail_retired_at_start = shadow_pool->retired_pending;
            stats->pbsp_tail_opportunity_ids.reserve(request_limit);
            stats->pbsp_tail_detached_ids.reserve(request_limit);
        }
    }
    std::vector<uint64_t> tail_submit_tags;
    if (tail_pool_enabled) tail_submit_tags.reserve(scheduler_request_slots);
    const uint64_t retired_reaped_at_start = shadow_pool->retired_reaped;
    const uint64_t retired_errors_at_start = shadow_pool->retired_errors;
    if (stats != nullptr) stats->pbsp_shadow_retired_at_start = shadow_pool->retired_pending;
    if (separate_rings)
    {
        branch_contexts[0] = data->pbsp_contexts[0];
        branch_contexts[1] = data->pbsp_contexts[1];
        assert(branch_contexts[0] != nullptr && branch_contexts[1] != nullptr);
    }
    auto &read_branches = query_scratch->pbsp_read_branches;
    read_branches.clear();
    read_branches.reserve(scheduler_request_slots);
    auto &ring_reads = query_scratch->pbsp_ring_reads;
    auto &ring_tags = query_scratch->pbsp_ring_tags;
    for (uint32_t branch = 0; branch < 2; ++branch)
    {
        ring_reads[branch].clear();
        ring_tags[branch].clear();
        ring_reads[branch].reserve(scheduler_request_slots);
        ring_tags[branch].reserve(scheduler_request_slots);
    }
    uint32_t next_wait_branch = 0;
    int first_io_error = 0;
    const bool merge_probe = _resident_pq_params.pbsp_merge_counterfactual;
    const auto &merge_policy = _resident_pq_params.pbsp_merge_policy;
    const bool policy_merge = merge_policy != "legacy";
    assert(!policy_merge || (branch_mode && split_branch_l && !merge_probe));
    assert(merge_policy == "legacy" || merge_policy == "early" ||
           merge_policy == "protect2" || merge_policy == "protect4" ||
           merge_policy == "protect6" || merge_policy == "frozen");
    bool merge_policy_decided = false;
    uint32_t merge_policy_budget = 0, merge_policy_submitted = 0, merge_policy_completed = 0;
    assert(!merge_probe || (double_branch_async && split_branch_l && stats != nullptr &&
                           _resident_pq_params.pbsp_lean_state));
    std::vector<PBSPMergeSnapshot> merge_snapshots;
    uint32_t live_aux_completed = 0, next_probe_checkpoint = 6;
    uint32_t shadow_io_submitted = 0;
    uint32_t shadow_expanded = 0;
    bool normal_search_finished = false;
    std::vector<uint32_t> shadow_io_ids;
    shadow_io_ids.reserve(_resident_pq_params.pbsp_shadow_io_budget);
    auto capture_merge_snapshot = [&]() {
        if (!merge_probe || !scheduler.active(1) || live_aux_completed < next_probe_checkpoint ||
            next_probe_checkpoint > 24) return;
        PBSPMergeSnapshot snapshot;
        snapshot.scheduler = scheduler;
        for (const auto id : visited) snapshot.seen.insert((uint32_t)id);
        snapshot.results = full_retset;
        snapshot.checkpoint = next_probe_checkpoint;
        snapshot.completed_before = stats->pbsp_completed_ios;
        snapshot.aux_completed_before = live_aux_completed;
        merge_snapshots.push_back(std::move(snapshot));
        next_probe_checkpoint *= 2;
    };
    Timer execution_timer;
    auto set_eviction_trace_context = [&](uint8_t trigger_source, uint32_t parent_id) {
        if (!io_trace) return;
        scheduler.set_global_l_eviction_context(execution_timer.elapsed(), page_scan_active,
                                                eviction_trace_page_index, trigger_source, parent_id);
    };
    struct TraceAdmission { uint32_t parent; double us; };
    tsl::robin_map<uint32_t, TraceAdmission> trace_admissions;
    tsl::robin_map<uint32_t, uint32_t> trace_snapshot_ranks;
    uint32_t trace_harvest_batch = 0, trace_consume_order = 0, trace_submit_batch = 0;
    if (io_trace) stats->pbsp_io_trace.reserve(global_l * 2);
    auto trace_rank = [&](uint32_t id) {
        const auto &queue = scheduler.global_queue();
        for (uint32_t i = 0; i < queue.size(); ++i)
            if (queue[i].id == id) return i;
        return UINT32_MAX;
    };
    auto trace_admission = [&](uint32_t id, uint32_t parent, double now) {
        const auto *node = scheduler.find(id);
        if (node != nullptr && node->admitted)
            trace_admissions.emplace(id, TraceAdmission{parent, now});
    };
    auto trace_seed_admissions = [&]() {
        if (!io_trace) return;
        const double now = execution_timer.elapsed();
        for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
            trace_admission(scheduler.global_queue()[i].id, UINT32_MAX, now);
    };
    auto trace_ready = [&](IOContext &context) {
        if (!io_trace) return 0u;
        uint64_t ready_tags[MAX_IO_DEPTH];
        const uint32_t count = async_reader->peek_read_tags(context, ready_tags, MAX_IO_DEPTH);
        const double now = execution_timer.elapsed();
        for (uint32_t i = 0; i < count; ++i)
        {
            const uint32_t slot = tail_pool_enabled
                                      ? shadow_pool->request((uint32_t)ready_tags[i])
                                      : (uint32_t)ready_tags[i];
            if (slot == UINT32_MAX) continue;
            const auto &request = scheduler.requests[slot];
            assert(request.active && request.trace_index != UINT32_MAX);
            auto &entry = stats->pbsp_io_trace[request.trace_index];
            if (entry.ready_seen_us < 0) entry.ready_seen_us = now;
        }
        return count;
    };
    auto trace_submission = [&](const std::vector<uint64_t> &submitted_tags, double returned_us) {
        if (!io_trace) return;
        // Sample after this physical batch is submitted, so its own requests count as in-flight.
        const uint32_t candidate_count = (uint32_t)scheduler.global_queue().size();
        const uint32_t unsubmitted_frontier = scheduler.l_unsubmitted_count();
        const double rho = candidate_count == 0 ? 0.0 :
            1.0 - (double)unsubmitted_frontier / (double)candidate_count;
        const uint32_t submit_batch_id = trace_submit_batch++;
        for (const auto slot : submitted_tags)
        {
            const auto &request = scheduler.requests[slot];
            auto &entry = stats->pbsp_io_trace[request.trace_index];
            entry.submit_us = request.submitted_us;
            entry.submit_return_us = returned_us;
            entry.submit_batch_id = submit_batch_id;
            entry.page_scan_active_at_submit = page_scan_active;
            entry.candidate_count_at_submit = candidate_count;
            entry.unsubmitted_frontier_at_submit = unsubmitted_frontier;
            entry.rho_at_submit = rho;
        }
    };
    auto restore_post_scan_burst = [&](uint32_t reason) {
        if (burst_restored || (!burst_active && !burst_decay.active && burst_restore_reason == 0)) return;
        burst_active = false;
        burst_decay.active = false;
        physical_decay.active = false;
        burst_restored = true;
        normal_request_budget = request_limit;
        scheduler.set_width(0, request_limit);
        if (stats != nullptr)
        {
            stats->pbsp_post_scan_burst_pending_at_restore = pending;
            stats->pbsp_post_scan_burst_frontier_at_restore = scheduler.l_unsubmitted_count();
            stats->pbsp_post_scan_burst_restore_reason = reason;
            stats->pbsp_post_scan_burst_restore_us = (float)execution_timer.elapsed();
        }
    };
    auto check_post_scan_burst = [&]() {
        if (!burst_active) return;
        const uint32_t reason = pending >= burst_request_limit ? 1 :
                                scheduler.frontier_exhausted() ? 2 : 0;
        if (reason == 0) return;
        burst_restore_reason = reason;
        if (physical_io_budget)
        {
            physical_decay.start(request_limit, std::max(request_limit, pending), burst_decay_ratio);
            normal_request_budget = physical_decay.limit;
        }
        else burst_decay.start(request_limit, burst_decay_ratio, normal_active);
        if (!burst_decay.active && !physical_decay.active)
        {
            restore_post_scan_burst(reason);
            return;
        }
        burst_active = false;
        if (stats != nullptr)
        {
            stats->pbsp_post_scan_burst_decay_pending_at_start = pending;
            stats->pbsp_post_scan_burst_decay_start_us = (float)execution_timer.elapsed();
        }
    };
    auto record_burst_submission = [&](uint32_t count) {
        if (!post_scan_burst || count == 0) return;
        if (stats != nullptr && burst_active) stats->pbsp_post_scan_burst_submitted += count;
        if (stats != nullptr && (burst_decay.active || physical_decay.active))
        {
            stats->pbsp_post_scan_burst_decay_submitted += count;
            ++stats->pbsp_post_scan_burst_decay_refill_events;
            stats->pbsp_post_scan_burst_decay_refill_peak =
                std::max(stats->pbsp_post_scan_burst_decay_refill_peak, pending);
            stats->pbsp_post_scan_burst_decay_max_batch =
                std::max(stats->pbsp_post_scan_burst_decay_max_batch, count);
            assert(physical_io_budget || burst_decay.reserved <= burst_decay.consumed / burst_decay.ratio);
        }
        if (burst_restored)
        {
            assert(pending <= request_limit);
            if (stats != nullptr)
                stats->pbsp_post_scan_burst_refill_peak =
                    std::max(stats->pbsp_post_scan_burst_refill_peak, pending);
        }
    };
    double w_inflight_below_w_wall_us = 0;
    double w_inflight_below_w_after_full_wall_us = 0;
    double frontier_exhausted_wall_us = 0;
    double frontier_exhausted_below_w_wall_us = 0;
    double io_occupancy_last_us = execution_timer.elapsed();
    bool io_was_full = false;
    bool pending_was_full = false;
    bool shadow_stall_episode_seen = false;
    auto w_inflight_count = [&]() {
        return physical_io_budget ? normal_pending() :
               candidate_pool_width ? scheduler.candidate_inflight()
                                    : (independent_shadow || post_scan_prefetch ? normal_active
                                                          : normal_active + shadow_active + shadow_pool->retired_pending);
    };
    bool io_below_w = w_inflight_count() < effective_request_limit();
    bool pending_below_w = normal_pending() < effective_request_limit();
    bool frontier_exhausted_with_io =
        scheduler.frontier_exhausted() && normal_pending() > 0 && !page_scan_active;
    bool frontier_exhausted_below_w =
        frontier_exhausted_with_io && io_below_w;
    bool frontier_pending_below_w =
        frontier_exhausted_with_io && pending_below_w;
    double pending_below_w_wall_us = 0;
    double pending_below_w_after_full_wall_us = 0;
    double frontier_pending_below_w_wall_us = 0;
    auto update_io_occupancy_time = [&]() {
        if (io_was_full && normal_active < effective_request_limit() &&
            scheduler.frontier_exhausted() && normal_pending() > 0 && !page_scan_active)
            scheduler.begin_steady_tail();
        if (stats == nullptr) return;
        stats->pbsp_normal_inflight_peak = std::max(stats->pbsp_normal_inflight_peak, normal_active);
        stats->pbsp_physical_pending_peak =
            std::max(stats->pbsp_physical_pending_peak, normal_pending());
        stats->pbsp_retained_request_peak =
            std::max(stats->pbsp_retained_request_peak, normal_active);
        stats->pbsp_shadow_inflight_peak = std::max(
            stats->pbsp_shadow_inflight_peak, shadow_active + shadow_pool->retired_pending);
        assert(!independent_shadow || normal_active <= request_limit);
        assert(!independent_shadow || shadow_active + shadow_pool->retired_pending <= shadow_width);
        const bool was_frontier_exhausted_below_w = frontier_exhausted_below_w;
        const double now = execution_timer.elapsed();
        const double elapsed = now - io_occupancy_last_us;
        if (io_below_w)
        {
            w_inflight_below_w_wall_us += elapsed;
            if (io_was_full) w_inflight_below_w_after_full_wall_us += elapsed;
        }
        if (pending_below_w)
        {
            pending_below_w_wall_us += elapsed;
            if (pending_was_full) pending_below_w_after_full_wall_us += elapsed;
        }
        if (frontier_exhausted_with_io) frontier_exhausted_wall_us += elapsed;
        if (frontier_exhausted_below_w) frontier_exhausted_below_w_wall_us += elapsed;
        if (frontier_pending_below_w) frontier_pending_below_w_wall_us += elapsed;
        io_occupancy_last_us = now;
        io_below_w = w_inflight_count() < effective_request_limit();
        pending_below_w = normal_pending() < effective_request_limit();
        frontier_exhausted_with_io =
            scheduler.frontier_exhausted() && normal_pending() > 0 && !page_scan_active;
        if (!frontier_exhausted_with_io) shadow_stall_episode_seen = false;
        frontier_exhausted_below_w = frontier_exhausted_with_io && io_below_w;
        frontier_pending_below_w = frontier_exhausted_with_io && pending_below_w;
        if (!was_frontier_exhausted_below_w && frontier_exhausted_below_w)
        {
            ++stats->pbsp_steady_tail_entries;
            stats->pbsp_steady_tail_pending_at_entry = normal_pending();
            stats->pbsp_steady_tail_issued_at_entry =
                normal_pending() + (unsigned)shadow_ready.size();
            stats->pbsp_steady_tail_critical_depth_at_entry = scheduler.critical_depth;
        }
        io_was_full = io_was_full || w_inflight_count() >= effective_request_limit();
        pending_was_full = pending_was_full || normal_pending() >= effective_request_limit();
    };
    bool dynamic_width_expanded = false;
    bool dynamic_width_restored = false;
    ResidentPBSPCandidateWidth candidate_width_controller;
    if (candidate_feedback_width)
        candidate_width_controller.reset(dynamic_initial_width, request_limit, 2);
    auto candidate_rho = [&]() {
        const uint32_t candidates = (uint32_t)scheduler.global_queue().size();
        const uint32_t unsubmitted = scheduler.l_unsubmitted_count();
        return candidates == 0 ? 0.0 : 1.0 - (double)unsubmitted / candidates;
    };
    bool force_tail_page_scan = false;
    double first_half_end_us = 0;
    auto page_scan_allowed = [&]() {
        if (!staged_page_scan.enabled) return true;
        const bool previously_released = staged_page_scan.released;
        const double rho = candidate_rho();
        const bool allowed = staged_page_scan.allow(completed_scan_pages, rho);
        if (!previously_released && staged_page_scan.released)
        {
            force_tail_page_scan = true;
            if (stats != nullptr)
            {
                ++stats->pbsp_two_stage_release_events;
                stats->pbsp_two_stage_release_pages = completed_scan_pages;
                stats->pbsp_two_stage_release_graph_ios = normal_graph_ios_issued;
                stats->pbsp_two_stage_release_us = execution_timer.elapsed();
                stats->pbsp_two_stage_release_rho = (float)rho;
                stats->pbsp_two_stage_pause_us = (float)(execution_timer.elapsed() - first_half_end_us);
            }
        }
        return allowed;
    };
    auto change_dynamic_width = [&](uint32_t value) {
        update_io_occupancy_time();
        normal_request_budget = value;
        scheduler.set_width(0, value);
        update_io_occupancy_time();
    };
    auto candidate_in_top_initial_width = [&](uint32_t id) {
        const auto &queue = scheduler.global_queue();
        const size_t end = std::min<size_t>(queue.size(), dynamic_initial_width);
        for (size_t rank = 0; rank < end; ++rank)
            if (queue[rank].id == id) return true;
        return false;
    };
    auto note_candidate_width_improvement = [&](bool page_source) {
        if (!candidate_feedback_width) return;
        const bool changed = candidate_width_controller.note_improvement();
        if (stats != nullptr)
        {
            if (page_source) ++stats->pbsp_candidate_width_page_improvements;
            else ++stats->pbsp_candidate_width_graph_improvements;
            if (changed) ++stats->pbsp_candidate_width_narrow_events;
        }
        if (changed) change_dynamic_width(dynamic_initial_width);
    };
    auto note_candidate_width_graph_expansion = [&](bool improved) {
        if (!candidate_feedback_width) return;
        if (stats != nullptr)
        {
            if (improved) ++stats->pbsp_candidate_width_graph_improvements;
            else ++stats->pbsp_candidate_width_no_gain_expansions;
        }
        if (!candidate_width_controller.note_graph_expansion(improved)) return;
        change_dynamic_width(candidate_width_controller.current);
        if (stats != nullptr)
        {
            if (candidate_width_controller.current == request_limit)
                ++stats->pbsp_candidate_width_expand_events;
            else
                ++stats->pbsp_candidate_width_narrow_events;
        }
    };
    auto check_dynamic_width_rho = [&]() {
        if (!dynamic_width || candidate_feedback_width || !dynamic_width_expanded ||
            dynamic_width_restored || page_scan_active)
            return;
        const uint32_t candidates = (uint32_t)scheduler.global_queue().size();
        if (candidates == 0) return;
        const double rho = candidate_rho();
        if (rho < _resident_pq_params.pbsp_dynamic_width_rho_threshold) return;
        change_dynamic_width(dynamic_initial_width);
        dynamic_width_restored = true;
        if (stats != nullptr)
        {
            ++stats->pbsp_dynamic_width_restore_events;
            stats->pbsp_dynamic_width_restore_us = execution_timer.elapsed();
            stats->pbsp_dynamic_width_restore_rho = rho;
        }
    };
    auto lookup_predictions = [&]() {
        Timer lookup_timer;
        auto &lookup = query_scratch->picp_lookup;
        if (_resident_pq_params.picp_match == "content_minhash")
            _picp_history->lookup_content(selected_pages, _resident_pq_params.picp_min_similarity,
                                          _resident_pq_params.picp_max_records, lookup);
        else
            _picp_history->lookup(selected_pages, _resident_pq_params.picp_min_overlap,
                                  _resident_pq_params.picp_max_records, lookup);
        if (stats != nullptr)
        {
            stats->picp_lookup_us = (float)lookup_timer.elapsed();
            stats->picp_postings = (unsigned)lookup.postings.size();
            stats->picp_records = (unsigned)lookup.matches.size();
            stats->picp_overlap = lookup.matches.empty() ? 0 : lookup.matches.front().overlap;
            stats->picp_candidates = (unsigned)lookup.ids.size();
        }
        Timer adc_timer;
        for (size_t offset = 0; offset < lookup.ids.size(); offset += defaults::MAX_GRAPH_DEGREE)
        {
            const auto count = std::min<size_t>(defaults::MAX_GRAPH_DEGREE, lookup.ids.size() - offset);
            compute_dists(lookup.ids.data() + offset, count, dist_scratch);
            for (size_t i = 0; i < count; ++i)
                picp_ranked.emplace_back(lookup.ids[offset + i], dist_scratch[i]);
        }
        std::sort(picp_ranked.begin(), picp_ranked.end());
        picp_qualified_flags.assign(picp_ranked.size(), 0);
        if (stats != nullptr)
        {
            stats->picp_adc_us = (float)adc_timer.elapsed();
            stats->n_pq_dists += (unsigned)lookup.ids.size();
            stats->n_cmps += (unsigned)lookup.ids.size();
        }
    };
    if (picp_enabled && !_resident_pq_params.picp_normal_io_first) lookup_predictions();
    double last_area_us = 0;
    double first_merge_us = -1, single_pool_enter_us = -1;
    auto capture_transition = [&]() {
        if (first_merge_us < 0 && scheduler.merges) first_merge_us = execution_timer.elapsed();
        if (single_pool_enter_us < 0 && scheduler.single_pool_active())
            single_pool_enter_us = execution_timer.elapsed();
    };
    auto settle = [&]() {
        if (policy_merge && scheduler.seeds_active() && scheduler.active(1) && live_aux_completed >= 6)
        {
            if (!merge_policy_decided)
            {
                const auto &aux = scheduler.branches()[1].queue;
                uint32_t unique = 0;
                for (size_t i = aux.first_unexpanded_rank(); i < aux.size(); ++i)
                {
                    const auto &node = scheduler.node(aux[i].id);
                    if (!aux[i].expanded && node.phase == ResidentPBSP::Phase::DISCOVERED &&
                        !(node.subscribers & 1u)) ++unique;
                }
                const auto &global = scheduler.global_queue();
                const float kth = global[std::min<size_t>(k_search, global.size()) - 1].distance;
                // Frozen on development queries in the diagnostic campaign:
                // aux_unique >= 2 and aux_best / global_PQ_kth <= 1.1.
                const uint32_t requested_budget =
                    merge_policy == "protect2" ? 2u :
                    merge_policy == "protect4" ? 4u :
                    merge_policy == "protect6" ? 6u : 0u;
                const bool protect = requested_budget != 0 ||
                    (merge_policy == "frozen" && unique >= 2 && aux.size() &&
                     aux[0].distance <= 1.1f * kth);
                merge_policy_budget = protect ? (requested_budget != 0 ? requested_budget : 6u) : 0;
                merge_policy_decided = true;
                if (stats != nullptr)
                {
                    stats->pbsp_merge_policy_decision = 1;
                    stats->pbsp_merge_policy_protected = protect;
                }
            }
            if (merge_policy_completed >= merge_policy_budget)
            {
                scheduler.take_single_pool(maximum_width);
                if (stats != nullptr) stats->pbsp_merge_policy_aux_completed = live_aux_completed;
            }
        }
        update_io_occupancy_time();
        scheduler.settle();
        update_io_occupancy_time();
        capture_transition();
    };
    auto account_inflight = [&]() {
        const double now = execution_timer.elapsed();
        inflight_area += (pending + shadow_pending + post_scan_pending + shadow_pool->retired_pending) *
                         (now - last_area_us);
        if (async_prefetch && normal_active > 0 && prefetch_active > 0 && stats != nullptr)
            stats->pbsp_lookahead_overlap_us += (float)(now - last_area_us);
        if (stats != nullptr && separate_rings)
        {
            if (ring_pending[0] && ring_pending[1])
                stats->pbsp_both_pending_us += (float)(now - last_area_us);
            if (!ring_pending[0] && ring_pending[1] && scheduler.seeds_active() &&
                !scheduler.global_queue().has_unexpanded_node())
                stats->pbsp_aux_only_tail_us += (float)(now - last_area_us);
        }
        last_area_us = now;
    };
    auto retain_seed = [&](const Neighbor &candidate) {
        if (best.size() == keep && !(candidate < best.front())) return false;
        if (!seed_seen.insert(candidate.id).second) return false;
        if (best.size() < keep)
        {
            best.push_back(candidate);
            std::push_heap(best.begin(), best.end());
        }
        else
        {
            std::pop_heap(best.begin(), best.end());
            best.back() = candidate;
            std::push_heap(best.begin(), best.end());
        }
        return true;
    };
    auto reserved_count = [&]() -> uint32_t {
        return direct_staging ? (uint32_t)(ring_reads[0].size() + ring_reads[1].size())
                              : (uint32_t)reads.size();
    };
    auto record_pool_occupancy = [&]() {
        if (!candidate_pool_width) return;
        const uint32_t pool = scheduler.candidate_inflight();
        assert(pool <= request_limit);
        if (stats != nullptr)
        {
            stats->pbsp_pool_inflight_peak = std::max(stats->pbsp_pool_inflight_peak, pool);
            // Called after submission/consumption, with no staged reads.
            assert(pending >= pool);
            stats->pbsp_evicted_inflight_peak =
                std::max(stats->pbsp_evicted_inflight_peak, pending - pool);
        }
    };
    auto record_submitted_source = [&](const Neighbor &candidate, bool below_w) {
        if (stats == nullptr) return;
        const uint8_t source = scheduler.candidate_source(candidate.id);
        if (source == ResidentPBSP::SOURCE_PAGE_SCAN)
        {
            ++stats->pbsp_page_scan_submitted_nodes;
            if (below_w) ++stats->pbsp_below_w_page_scan_nodes;
        }
        else if (source == ResidentPBSP::SOURCE_GRAPH_NEIGHBOR)
        {
            ++stats->pbsp_graph_neighbor_submitted_nodes;
            if (below_w) ++stats->pbsp_below_w_graph_neighbor_nodes;
        }
        else if ((source & (ResidentPBSP::SOURCE_PAGE_SCAN | ResidentPBSP::SOURCE_GRAPH_NEIGHBOR)) ==
                 (ResidentPBSP::SOURCE_PAGE_SCAN | ResidentPBSP::SOURCE_GRAPH_NEIGHBOR))
        {
            ++stats->pbsp_mixed_source_submitted_nodes;
            if (below_w) ++stats->pbsp_below_w_mixed_source_nodes;
        }
        else
        {
            ++stats->pbsp_unknown_source_submitted_nodes;
            if (below_w) ++stats->pbsp_below_w_unknown_source_nodes;
        }
    };
    auto find_page_overlap = [&](uint32_t id) -> PICPRead * {
        for (auto &prefetch : page_overlap_reads)
            if (prefetch.state != PICPRead::State::EMPTY && prefetch.state != PICPRead::State::PROCESSED &&
                prefetch.id == id && prefetch.demand_slot == UINT32_MAX)
                return &prefetch;
        return nullptr;
    };
    auto find_post_scan_read = [&](uint32_t id) -> PostScanRead * {
        for (auto &entry : post_scan_reads)
            if (entry.buffer_slot != UINT32_MAX && !entry.read.used && entry.read.id == id) return &entry;
        return nullptr;
    };
    auto attach_post_scan_ready = [&](PostScanRead &entry) {
        assert(entry.read.ready && entry.read.used);
        const auto slot = entry.read.demand_slot;
        if (entry.bytes == (int)stride)
            memcpy(query_scratch->pbsp_io_buffer + slot * stride,
                   shadow_pool->buffer(entry.buffer_slot), stride);
        shadow_pool->release(entry.buffer_slot);
        entry.buffer_slot = UINT32_MAX;
        post_scan_ready.emplace_back(slot, entry.bytes);
    };
    auto harvest_post_scan_prefetch = [&](bool block = false, bool demand_check = false) {
        if (!post_scan_prefetch || shadow_pool->pending == 0) return;
        // submit() may run within normal CQ processing. Keep its CQ batch intact.
        std::array<LinuxAlignedFileReader::Completion, MAX_IO_DEPTH> prefetch_completed;
        if (lookahead_prefetch && post_scan_prefetch_trace)
        {
            uint64_t ready_tags[MAX_IO_DEPTH];
            const uint32_t ready = async_reader->peek_read_tags(shadow_context, ready_tags, MAX_IO_DEPTH);
            const double now = execution_timer.elapsed();
            for (uint32_t i = 0; i < ready; ++i)
            {
                const uint32_t index = shadow_pool->request((uint32_t)ready_tags[i]);
                if (index == UINT32_MAX) continue; // retired request belongs to an earlier query
                auto &trace = stats->pbsp_prefetch_trace[post_scan_reads[index].trace_index];
                if (trace.cqe_seen_us < 0) trace.cqe_seen_us = now;
            }
        }
        const uint32_t count = async_reader->poll_reads(
            shadow_context, prefetch_completed.data(),
            demand_check ? MAX_IO_DEPTH : _resident_pq_params.pbsp_cq_batch, block);
        for (uint32_t i = 0; i < count; ++i)
        {
            const auto completion = prefetch_completed[i];
            account_inflight();
            const uint32_t index = shadow_pool->completed((uint32_t)completion.tag, completion.bytes);
            if (index == UINT32_MAX) continue;
            auto &entry = post_scan_reads[index];
            assert(entry.buffer_slot == completion.tag);
            entry.bytes = completion.bytes;
            entry.read.mark_prefetched();
            entry.harvest_us = execution_timer.elapsed();
            --post_scan_pending;
            if (completion.bytes != (int)stride)
                first_io_error = first_io_error ? first_io_error :
                    (completion.bytes < 0 ? -completion.bytes : EIO);
            if (stats != nullptr)
            {
                ++stats->pbsp_post_scan_prefetch_completed;
                ++stats->pbsp_completed_ios;
                ++stats->pbsp_completion_events;
                stats->pbsp_observed_io_us += (float)(entry.harvest_us - entry.read.submitted_us);
                if (lookahead_prefetch)
                {
                    stats->pbsp_post_scan_prefetch_ready_lead_normal_nodes +=
                        normal_nodes_consumed - entry.submit_normal_consumed;
                    if (entry.read.used)
                        stats->pbsp_post_scan_prefetch_remaining_wait_us +=
                            (float)(entry.harvest_us - entry.demand_us);
                    if (post_scan_prefetch_trace)
                    {
                        auto &trace = stats->pbsp_prefetch_trace[entry.trace_index];
                        trace.harvest_us = entry.harvest_us;
                        trace.harvest_normal_consumed = normal_nodes_consumed;
                        if (trace.cqe_seen_us < 0) trace.cqe_seen_us = entry.harvest_us;
                    }
                }
            }
            if (entry.read.used)
            {
                --post_scan_demand_pending;
                attach_post_scan_ready(entry);
            }
        }
        // Archival frees physical prefetch slots; it never expands a node.
    };
    auto submit = [&](uint32_t branch, uint32_t width_cap = 0, bool page_overlap = false,
                      const std::vector<Neighbor> *page_candidates = nullptr, bool shadow_only = false,
                      bool allow_page_credit = false, bool early_extra = false) {
        const uint32_t reserved = reserved_count();
        const uint32_t normal_ios =
            num_ios - picp_count - async_prefetch_submitted - post_scan_submitted + post_scan_demands;
        const uint32_t total_active = physical_io_budget ? normal_pending() + reserved :
            independent_shadow || post_scan_prefetch
                ? normal_active : normal_active + shadow_active + shadow_pool->retired_pending;
        const uint32_t active_requests =
            normal_active + shadow_active + prefetch_active + page_overlap_active + (uint32_t)shadow_ready.size() +
            (uint32_t)normal_ready.size();
        const uint32_t free_slots = scheduler_request_slots - active_requests;
        if (first_io_error || normal_ios + reserved >= io_limit ||
            (candidate_pool_width || physical_io_budget ? free_slots == 0 : free_slots <= reserved)) return false;
        // Prediction reads are extra I/O; only normal scheduler requests use W.
        uint32_t available = 0;
        uint32_t trigger_frontier = 0;
        double trigger_rho = 0;
        if (early_extra)
        {
            assert(early_page_burst && branch == 0 && width_cap == 4 && !page_overlap && !shadow_only);
            // These are ordinary global-L reads, but their four explicit
            // injection slots are not truncated by the current refill W.
            available = std::min<uint32_t>(4, free_slots - reserved);
        }
        else if (shadow_only)
        {
            assert(independent_shadow);
            if (!scheduler.single_pool_active() || page_scan_active || pending == 0 ||
                shadow_io_submitted >= shadow_slots) return false;
            const uint32_t occupied = shadow_active + shadow_pool->retired_pending;
            if (occupied >= shadow_width) return false;
            trigger_frontier = scheduler.l_unsubmitted_count();
            trigger_rho = 1.0 - (double)trigger_frontier / scheduler.global_queue().size();
            if (trigger_rho < shadow_rho_threshold) return false;
            available = std::min({shadow_width - occupied, shadow_slots - shadow_io_submitted,
                                  shadow_pool->available(), free_slots - reserved});
        }
        else if (page_overlap)
        {
            assert(page_scan_per_page && page_candidates != nullptr);
            if (page_overlap_submitted + reserved >= page_scan_overlap_slots) return false;
            available = std::min<uint32_t>(page_scan_overlap_slots - page_overlap_submitted - reserved,
                                            free_slots - reserved);
        }
        else if (candidate_pool_width)
        {
            assert(scheduler.single_pool_active());
            const uint32_t pool = scheduler.candidate_inflight();
            assert(pool <= request_limit);
            available = std::min(request_limit - pool, free_slots);
        }
        else
        {
            if (page_scan_per_page && total_active >= normal_request_budget) return false;
            if (total_active >= normal_request_budget) return false;
            available = page_scan_per_page
                            ? std::min<uint32_t>(normal_request_budget - total_active, free_slots - reserved)
                            : std::min<uint32_t>(normal_request_budget - total_active,
                                                physical_io_budget ? free_slots : free_slots - reserved);
        }
        available = std::min<uint32_t>(available, io_limit - normal_ios - reserved);
        if (burst_decay.active) available = std::min(available, burst_decay.credits);
        if (width_cap > 0) available = std::min(available, width_cap);
        if (policy_merge && branch == 1 && merge_policy_decided)
            available = std::min(available, merge_policy_budget - merge_policy_submitted);
        bool shadow_batch = false;
        if (shadow_only)
        {
            scheduler.plan_shadow(available, batch_candidates);
            shadow_batch = !batch_candidates.empty();
            if (shadow_batch && stats != nullptr)
            {
                ++stats->pbsp_shadow_trigger_events;
                stats->pbsp_shadow_trigger_rho_sum += trigger_rho;
                stats->pbsp_shadow_trigger_frontier_sum += trigger_frontier;
                stats->pbsp_shadow_issued_before_exhaustion +=
                    trigger_frontier > 0 ? (unsigned)batch_candidates.size() : 0;
            }
        }
        else if (page_overlap)
            scheduler.plan_page_overlap(branch, *page_candidates, available, batch_candidates);
        else
            scheduler.plan(branch, available, batch_candidates,
                           burst_active || (explicit_ready_order && !page_scan_active) || allow_page_credit || early_extra,
                           !page_scan_active && total_active == 0);
        if (burst_decay.active && !batch_candidates.empty())
            burst_decay.reserve((uint32_t)batch_candidates.size());
        if (!independent_shadow && batch_candidates.empty() && !page_overlap && !candidate_pool_width &&
            scheduler.single_pool_active() && !page_scan_active && io_was_full &&
            (!_resident_pq_params.pbsp_shadow_io_steady_only ||
             (pending > 0 && normal_active >=
                                _resident_pq_params.pbsp_shadow_io_normal_reserve &&
              scheduler.frontier_exhausted())) &&
            (!_resident_pq_params.pbsp_shadow_io_steady_only ||
             total_active + _resident_pq_params.pbsp_shadow_io_normal_reserve <
                 effective_request_limit()) &&
            !scheduler.global_queue().has_unexpanded_node() &&
            shadow_io_submitted < _resident_pq_params.pbsp_shadow_io_budget)
        {
            const uint32_t reserve = _resident_pq_params.pbsp_shadow_io_steady_only
                                         ? _resident_pq_params.pbsp_shadow_io_normal_reserve
                                         : 0;
            const uint32_t remaining_budget =
                _resident_pq_params.pbsp_shadow_io_budget - shadow_io_submitted;
            const uint32_t shadow_available =
                std::min({remaining_budget, shadow_pool->available(),
                          available > reserve ? available - reserve : 0});
            if (shadow_available == 0) return false;
            const auto latency = shadow_pool->normal_latency_quantiles();
            double remaining_window = 0;
            if (_resident_pq_params.pbsp_shadow_io_slack_guard && latency.first > 0)
            {
                const double now = execution_timer.elapsed();
                for (const auto &request : scheduler.requests)
                    if (request.active && !request.shadow && !request.ready && !request.speculative)
                        remaining_window = std::max(
                            remaining_window, latency.second - (now - request.submitted_us));
                const double slack = remaining_window - latency.first - shadow_pool->consume_ewma_us;
                if (slack <= 0)
                {
                    if (stats != nullptr) ++stats->pbsp_shadow_late_skip_events;
                    return false;
                }
                if (stats != nullptr)
                    stats->pbsp_shadow_min_slack_us = shadow_io_submitted == 0
                        ? slack : std::min(stats->pbsp_shadow_min_slack_us, slack);
            }
            scheduler.plan_shadow(shadow_available, batch_candidates);
            shadow_batch = !batch_candidates.empty();
        }
        update_io_occupancy_time();
        if (batch_candidates.empty()) return false;
        double prefetch_demand_us = 0;
        if (lookahead_prefetch)
        {
            prefetch_demand_us = execution_timer.elapsed();
            bool needs_check = false;
            for (auto &entry : post_scan_reads) entry.ready_before_demand_check = entry.read.ready;
            for (const auto &candidate : batch_candidates)
            {
                auto *entry = find_post_scan_read(candidate.id);
                needs_check |= entry != nullptr && !entry->read.ready;
            }
            if (needs_check)
            {
                if (stats != nullptr) ++stats->pbsp_post_scan_prefetch_demand_checks;
                harvest_post_scan_prefetch(false, true);
            }
        }
        prefetch_candidates.clear();
        if (async_prefetch)
        {
            const uint32_t prefetch_available = std::min<uint32_t>(
                (uint32_t)batch_candidates.size(), prefetch_slots - prefetch_active);
            if (prefetch_available > 0)
                scheduler.plan(branch, prefetch_available, prefetch_candidates);
        }
        const uint32_t normal_count = (uint32_t)batch_candidates.size();
        const uint32_t prefetch_count = (uint32_t)prefetch_candidates.size();
        if (page_io_credits && stats != nullptr)
        {
            const uint32_t base_slots = total_active < request_limit ? request_limit - total_active : 0;
            if (normal_count > base_slots)
                stats->pbsp_page_io_credit_submitted += normal_count - base_slots;
        }
        const bool below_w_frontier = !page_overlap && !candidate_pool_width &&
                                      total_active < effective_request_limit();
        for (const auto &candidate : batch_candidates)
            record_submitted_source(candidate, below_w_frontier);
        if (stats != nullptr)
        {
            for (const auto &candidate : batch_candidates)
                if (scheduler.is_shadow_promoted_candidate(candidate.id))
                {
                    ++stats->pbsp_shadow_to_l_issued;
                    if (!page_overlap && !candidate_pool_width &&
                        total_active < effective_request_limit())
                        ++stats->pbsp_below_w_shadow_promoted_nodes;
                }
            if (shadow_batch)
            {
                stats->pbsp_shadow_io_submitted += normal_count;
                for (const auto &candidate : batch_candidates)
                    shadow_io_ids.push_back(candidate.id);
            }
        }
        if (shadow_batch)
        {
            shadow_io_submitted += normal_count;
        }
        if (below_w_frontier && stats != nullptr)
        {
            ++stats->pbsp_below_w_frontier_ios;
            for (const auto &candidate : batch_candidates)
            {
                ++stats->pbsp_below_w_frontier_nodes;
            }
        }
        if (candidate_pool_width)
        {
            const uint32_t evictions = scheduler.issued_evictions - refill_eviction_checkpoint;
            if (stats != nullptr)
                stats->pbsp_eviction_refill_ios += std::min(evictions, normal_count);
            refill_eviction_checkpoint += std::min(evictions, normal_count);
        }
        if (page_scan_pipeline && !page_overlap && !startup_ids_captured && stats != nullptr)
        {
            stats->pbsp_startup_ids.clear();
            stats->pbsp_startup_ids.reserve(normal_count);
            for (const auto &candidate : batch_candidates)
                stats->pbsp_startup_ids.push_back(candidate.id);
            stats->pbsp_startup_initial_io_nodes = normal_count;
            stats->pbsp_startup_scanned_ids =
                _resident_pq_params.pbsp_page_scan_dedup
                    ? (unsigned)query_scratch->resident_page_scan_seen.size()
                    : 0;
            if (!_resident_pq_params.pbsp_page_scan_dedup)
                for (uint32_t page_index = 0; page_index < startup_page_count_for_measurement; ++page_index)
                    stats->pbsp_startup_scanned_ids += pages.page_size(selected_pages[page_index]);
            stats->pbsp_startup_page_io_counts.assign(startup_page_count_for_measurement, 0);
            Timer origin_timer;
            for (const auto &candidate : batch_candidates)
            {
                if (compact_no_dedup_startup)
                {
                    const uint32_t owner = adjacency_mode ? 0 : pages.startup_page_owner(
                        candidate.id, selected_pages, startup_page_count_for_measurement);
                    ++stats->pbsp_startup_origin_lookups;
                    if (owner == UINT32_MAX) ++stats->pbsp_startup_unknown_page_nodes;
                    else ++stats->pbsp_startup_page_io_counts[owner];
                    continue;
                }
                const auto owner = query_scratch->resident_startup_page_owner.find(candidate.id);
                if (owner == query_scratch->resident_startup_page_owner.end())
                {
                    ++stats->pbsp_startup_unknown_page_nodes;
                    continue;
                }
                ++stats->pbsp_startup_page_io_counts[owner->second];
            }
            stats->pbsp_startup_origin_us += (float)origin_timer.elapsed();
            startup_ids_captured = true;
        }
        const uint32_t batch = shadow_batch
                                   ? UINT32_MAX
                                   : scheduler.start_batch(branch, normal_count + prefetch_count);
        update_io_occupancy_time();
        if (page_overlap) page_overlap_active += normal_count;
        else if (shadow_batch) shadow_active += normal_count;
        else normal_active += normal_count;
        update_io_occupancy_time();
        prefetch_active += prefetch_count;
        if (stats != nullptr && !page_overlap)
            stats->picp_normal_active_peak = std::max(stats->picp_normal_active_peak, normal_active);
        uint32_t new_reads = 0;
        uint32_t new_prefetch_reads = 0;
        for (const auto &candidate : batch_candidates)
        {
            if (stats != nullptr && _resident_pq_params.picp_capture_reads)
            {
                stats->picp_demand_ids.push_back(candidate.id);
                stats->picp_demand_us.push_back((float)execution_timer.elapsed());
            }
            const uint32_t slot_begin = 0;
            const uint32_t slot_end = scheduler_request_slots - prefetch_slots;
            uint32_t slot = slot_begin;
            while (slot < slot_end && scheduler.requests[slot].active) ++slot;
            assert(slot < slot_end);
            scheduler.requests[slot] = {
                candidate.id, batch, 0, 0, true, (uint8_t)(separate_rings ? branch : 0),
                (uint8_t)branch, false, false
            };
            scheduler.requests[slot].page_overlap = page_overlap;
            scheduler.requests[slot].shadow = shadow_batch;
            if (io_trace)
            {
                PBSPIOTrace entry;
                entry.id = candidate.id;
                entry.plan_stage = ready_order_stage;
                entry.schedule_turn = ready_order_turn;
                entry.trigger_id = ready_order_trigger;
                entry.kind = burst_active ? 1 : burst_decay.active ? 2 : 0;
                entry.source = scheduler.candidate_source(candidate.id);
                entry.pq_distance = candidate.distance;
                entry.plan_rank = trace_rank(candidate.id);
                const auto snapshot = trace_snapshot_ranks.find(candidate.id);
                if (snapshot != trace_snapshot_ranks.end()) entry.snapshot_rank = snapshot->second;
                entry.plan_us = execution_timer.elapsed();
                entry.normal_demand_us = entry.kind == 1 ? -1 : entry.plan_us;
                const auto admission = trace_admissions.find(candidate.id);
                assert(admission != trace_admissions.end());
                entry.parent = admission->second.parent;
                entry.admitted_us = admission->second.us;
                scheduler.requests[slot].trace_index = (uint32_t)stats->pbsp_io_trace.size();
                stats->pbsp_io_trace.push_back(entry);
            }
            scheduler.note_io_submission(candidate.id);
            uint32_t buffer_slot = slot;
            if (shadow_batch || tail_pool_enabled)
            {
                buffer_slot = shadow_pool->acquire(slot);
            }
            scheduler.requests[slot].buffer_slot = buffer_slot;
            if (post_scan_prefetch)
            {
                auto *entry = find_post_scan_read(candidate.id);
                if (entry != nullptr)
                {
                    if (lookahead_prefetch)
                    {
                        prefetch_ahead.observe_demand(entry->read.ready);
                        lookahead_ahead_max = std::max(lookahead_ahead_max, prefetch_ahead.ahead);
                        entry->demand_us = prefetch_demand_us;
                        if (stats != nullptr)
                        {
                            stats->pbsp_post_scan_prefetch_lead_normal_nodes +=
                                normal_nodes_consumed - entry->submit_normal_consumed;
                            stats->pbsp_post_scan_prefetch_lead_cpu_us +=
                                (float)((thread_cpu_time_ns() - entry->submit_cpu_ns) / 1000.0);
                            if (entry->read.ready)
                            {
                                if (entry->ready_before_demand_check)
                                    ++stats->pbsp_post_scan_prefetch_app_ready_hits;
                                else ++stats->pbsp_post_scan_prefetch_demand_cqe_hits;
                            }
                            if (post_scan_prefetch_trace)
                            {
                                auto &trace = stats->pbsp_prefetch_trace[entry->trace_index];
                                trace.demand_us = entry->demand_us;
                                trace.demand_normal_consumed = normal_nodes_consumed;
                                trace.demand_state = entry->read.ready
                                    ? (entry->ready_before_demand_check ? 1 : 2) : 3;
                            }
                        }
                    }
                    scheduler.requests[slot].exact_scored = entry->exact_scored;
                    scheduler.requests[slot].exact_distance = entry->exact_distance;
                    scheduler.requests[slot].neighbor_offset = entry->neighbor_offset;
                    if (stats != nullptr && entry->neighbor_offset > 0)
                        ++stats->pbsp_post_scan_stall_promoted_partial;
                    entry->read.attach(slot);
                    scheduler.requests[slot].post_scan_prefetch_index =
                        (uint32_t)(entry - post_scan_reads.data());
                    scheduler.requests[slot].submitted_us = entry->read.submitted_us;
                    ++post_scan_demands;
                    ++normal_graph_ios_issued;
                    if (stats != nullptr)
                    {
                        ++stats->pbsp_post_scan_prefetch_used;
                        stats->pbsp_post_scan_prefetch_lead_us +=
                            (float)(execution_timer.elapsed() - entry->read.submitted_us);
                        if (entry->read.ready) ++stats->pbsp_post_scan_prefetch_ready_hits;
                        else ++stats->pbsp_post_scan_prefetch_pending_hits;
                    }
                    if (entry->read.ready) attach_post_scan_ready(*entry);
                    else ++post_scan_demand_pending;
                    visited.insert(candidate.id);
                    record_seed_lineage(candidate.id);
                    continue;
                }
            }
            PICPRead *page_prediction = nullptr;
            if (!page_overlap && page_scan_per_page) page_prediction = find_page_overlap(candidate.id);
            if (page_prediction != nullptr)
            {
                page_prediction->attach(slot);
                scheduler.requests[slot].submitted_us = page_prediction->submitted_us;
                if (stats != nullptr)
                {
                    ++stats->pbsp_page_overlap_used;
                    if (page_prediction->ready) ++stats->pbsp_page_overlap_ready_hits;
                    else ++stats->pbsp_page_overlap_pending_hits;
                }
                if (page_prediction->ready)
                {
                    const size_t index = page_prediction - page_overlap_reads.data();
                    memcpy(query_scratch->pbsp_io_buffer + slot * stride,
                           query_scratch->pbsp_io_buffer + (page_overlap_tag_base + index) * stride, stride);
                    page_overlap_ready.push_back(slot);
                }
                visited.insert(candidate.id);
                record_seed_lineage(candidate.id);
                continue;
            }
            PICPRead *prediction = nullptr;
            for (uint32_t i = 0; i < picp_count; ++i)
                if (!picp_reads[i].used && picp_reads[i].id == candidate.id) prediction = &picp_reads[i];
            if (prediction != nullptr)
            {
                prediction->attach(slot);
                scheduler.requests[slot].submitted_us = prediction->submitted_us;
                if (stats != nullptr)
                {
                    ++stats->picp_used;
                    stats->picp_lead_us += (float)(execution_timer.elapsed() - prediction->submitted_us);
                    if (prediction->ready) ++stats->picp_ready_hits;
                    else ++stats->picp_pending_hits;
                }
                if (prediction->ready)
                {
                    const size_t index = prediction - picp_reads.data();
                    memcpy(query_scratch->pbsp_io_buffer + slot * stride,
                           query_scratch->pbsp_io_buffer + (prediction_tag_base + index) * stride, stride);
                    picp_ready.push_back(slot);
                }
                visited.insert(candidate.id);
                record_seed_lineage(candidate.id);
                continue;
            }
            ++new_reads;
            if (policy_merge && branch == 1 && merge_policy_decided)
            {
                scheduler.requests[slot].merge_policy_new = true;
                ++merge_policy_submitted;
            }
            if (shadow_batch)
            {
                shadow_reads.emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN,
                                          stride,
                                          shadow_pool->buffer(buffer_slot));
                shadow_tags.push_back(buffer_slot);
            }
            else if (direct_staging)
            {
                const uint32_t ring = separate_rings ? branch : 0;
                ring_reads[ring].emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN, stride,
                                              tail_pool_enabled ? shadow_pool->buffer(buffer_slot)
                                                                : query_scratch->pbsp_io_buffer + slot * stride);
                ring_tags[ring].push_back(slot);
            }
            else
            {
                reads.emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN, stride,
                                   query_scratch->pbsp_io_buffer + slot * stride);
                tags.push_back(slot);
                read_branches.push_back((uint8_t)branch);
            }
            visited.insert(candidate.id);
            record_seed_lineage(candidate.id);
        }
        for (const auto &candidate : prefetch_candidates)
        {
            uint32_t slot = request_limit;
            while (slot < prediction_tag_base && scheduler.requests[slot].active) ++slot;
            assert(slot < prediction_tag_base);
            scheduler.requests[slot] = {
                candidate.id, batch, 0, 0, true, 0, (uint8_t)branch, false, true
            };
            scheduler.mark_speculative(candidate.id);
            if (direct_staging)
            {
                ring_reads[0].emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN, stride,
                                           query_scratch->pbsp_io_buffer + slot * stride);
                ring_tags[0].push_back(slot);
            }
            else
            {
                reads.emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN, stride,
                                   query_scratch->pbsp_io_buffer + slot * stride);
                tags.push_back(slot);
                read_branches.push_back(0);
            }
            visited.insert(candidate.id);
            ++new_prefetch_reads;
        }
        if (stats != nullptr)
        {
            stats->pbsp_lookahead_prefetch_skips += prefetch_count;
        }
        if (stats != nullptr)
        {
            stats->pbsp_batches++;
            uint32_t batches = 0;
            for (const auto &value : scheduler.branches()) batches += value.inflight;
            stats->pbsp_max_inflight = std::max(stats->pbsp_max_inflight, batches);
            if (!scheduler.seeds_active()) stats->pbsp_startup_ios += new_reads;
        }
        (void)new_prefetch_reads;
        return true;
    };
    auto flush_submissions = [&](bool force = true) {
        if (direct_staging)
        {
            for (uint32_t ring = 0; ring < (separate_rings ? 2u : 1u); ++ring)
            {
                const uint32_t count = (uint32_t)ring_reads[ring].size();
                if (count == 0) continue;
                if (!force && count < submit_min && ring_pending[ring] > 0 &&
                    normal_pending() + shadow_pending +
                        (post_scan_prefetch ? 0 : shadow_pool->retired_pending) +
                        reserved_count() < effective_request_limit())
                {
                    if (stats != nullptr) ++stats->pbsp_deferred_submits;
                    continue;
                }
                account_inflight();
                const double submitted_us = execution_timer.elapsed();
                for (const auto slot : ring_tags[ring]) scheduler.requests[slot].submitted_us = submitted_us;
                uint32_t page_overlap_count = 0;
                for (const auto slot : ring_tags[ring])
                    page_overlap_count += scheduler.requests[slot].page_overlap;
                uint32_t lookahead_count = 0;
                for (const auto slot : ring_tags[ring])
                    lookahead_count += async_prefetch && slot >= request_limit &&
                                       slot < prediction_tag_base;
                assert(count >= page_overlap_count + lookahead_count);
                const uint32_t normal_count = count - page_overlap_count - lookahead_count;
                if (tail_pool_enabled)
                {
                    tail_submit_tags.clear();
                    for (const auto slot : ring_tags[ring])
                        tail_submit_tags.push_back(scheduler.requests[slot].buffer_slot);
                    async_reader->submit_tagged_reads(ring_reads[ring], tail_submit_tags, branch_contexts[ring]);
                    for (const auto buffer : tail_submit_tags) shadow_pool->submitted((uint32_t)buffer);
                }
                else async_reader->submit_tagged_reads(ring_reads[ring], ring_tags[ring], branch_contexts[ring]);
                if (io_trace) trace_submission(ring_tags[ring], execution_timer.elapsed());
                update_io_occupancy_time();
                pending += count;
                record_burst_submission(normal_count);
                update_io_occupancy_time();
                ring_pending[ring] += count;
                num_ios += count;
                normal_graph_ios_issued += normal_count;
                page_overlap_submitted += page_overlap_count;
                async_prefetch_submitted += lookahead_count;
                if (stats != nullptr)
                {
                    stats->n_ios += count;
                    stats->n_graph_ios += count;
                    stats->n_4k += count;
                    stats->read_size += (unsigned)(count * stride);
                    stats->graph_read_size += (unsigned)(count * stride);
                    stats->pbsp_normal_graph_ios_issued += normal_count;
                    if (dynamic_width)
                    {
                        if (candidate_feedback_width)
                        {
                            if (candidate_width_controller.current == dynamic_initial_width)
                                stats->pbsp_candidate_width_low_ios += normal_count;
                            else
                                stats->pbsp_candidate_width_high_ios += normal_count;
                        }
                        else if (!dynamic_width_expanded)
                            stats->pbsp_dynamic_width_initial_ios += normal_count;
                        else if (!dynamic_width_restored)
                            stats->pbsp_dynamic_width_expanded_ios += normal_count;
                        else
                            stats->pbsp_dynamic_width_restored_ios += normal_count;
                    }
                    stats->pbsp_max_inflight_requests =
                        std::max(stats->pbsp_max_inflight_requests,
                                 pending + shadow_pending + post_scan_pending + shadow_pool->retired_pending);
                    stats->pbsp_main_pending_peak = std::max(stats->pbsp_main_pending_peak, ring_pending[0]);
                    stats->pbsp_aux_pending_peak = std::max(stats->pbsp_aux_pending_peak, ring_pending[1]);
                    stats->pbsp_forced_submits += force && count < submit_min;
                    stats->pbsp_lookahead_prefetch_ios += lookahead_count;
                    stats->pbsp_lookahead_prefetch_batches += lookahead_count > 0;
                    stats->pbsp_lookahead_prefetch_max_inflight =
                        std::max(stats->pbsp_lookahead_prefetch_max_inflight, prefetch_active);
                    if (separate_rings)
                    {
                        if (ring == 0)
                        {
                            if (!stats->pbsp_main_submits) stats->pbsp_first_main_submit_us = (float)submitted_us;
                            ++stats->pbsp_main_submits;
                            stats->pbsp_main_ios += count;
                        }
                        else
                        {
                            if (!stats->pbsp_aux_submits) stats->pbsp_first_aux_submit_us = (float)submitted_us;
                            ++stats->pbsp_aux_submits;
                            stats->pbsp_aux_ios += count;
                        }
                    }
                }
                ring_reads[ring].clear();
                ring_tags[ring].clear();
                record_pool_occupancy();
            }
            return;
        }
        if (reads.empty()) return;
        account_inflight();
        const double submitted_us = execution_timer.elapsed();
        for (const auto slot : tags) scheduler.requests[slot].submitted_us = submitted_us;
        uint32_t page_overlap_count = 0;
        for (const auto slot : tags)
            page_overlap_count += scheduler.requests[slot].page_overlap;
        uint32_t lookahead_count = 0;
        for (const auto slot : tags)
            lookahead_count += async_prefetch && slot >= request_limit &&
                               slot < prediction_tag_base;
        assert(reads.size() >= page_overlap_count + lookahead_count);
        const uint32_t normal_count = (uint32_t)reads.size() - page_overlap_count - lookahead_count;
        if (separate_rings)
        {
            for (size_t i = 0; i < reads.size(); ++i)
            {
                const uint32_t branch = read_branches[i];
                ring_reads[branch].push_back(reads[i]);
                ring_tags[branch].push_back(tags[i]);
            }
            for (uint32_t branch = 0; branch < 2; ++branch)
                if (!ring_reads[branch].empty())
                {
                    async_reader->submit_tagged_reads(ring_reads[branch], ring_tags[branch],
                                                      branch_contexts[branch]);
                    if (stats != nullptr)
                    {
                        if (branch == 0)
                        {
                            if (!stats->pbsp_main_submits) stats->pbsp_first_main_submit_us = (float)submitted_us;
                            ++stats->pbsp_main_submits;
                            stats->pbsp_main_ios += (unsigned)ring_reads[branch].size();
                        }
                        else
                        {
                            if (!stats->pbsp_aux_submits) stats->pbsp_first_aux_submit_us = (float)submitted_us;
                            ++stats->pbsp_aux_submits;
                            stats->pbsp_aux_ios += (unsigned)ring_reads[branch].size();
                        }
                    }
                    ring_reads[branch].clear();
                    ring_tags[branch].clear();
                }
        }
        else
            async_reader->submit_tagged_reads(reads, tags, ctx);
        if (io_trace) trace_submission(tags, execution_timer.elapsed());
        update_io_occupancy_time();
        pending += (uint32_t)reads.size();
        record_burst_submission(normal_count);
        update_io_occupancy_time();
        normal_graph_ios_issued += normal_count;
        if (separate_rings)
            for (const auto branch : read_branches) ++ring_pending[branch];
        else
            ring_pending[0] += (uint32_t)reads.size();
        num_ios += (uint32_t)reads.size();
        page_overlap_submitted += page_overlap_count;
        async_prefetch_submitted += lookahead_count;
        if (stats != nullptr)
        {
            stats->n_ios += (unsigned)reads.size();
            stats->n_graph_ios += (unsigned)reads.size();
            stats->n_4k += (unsigned)reads.size();
            stats->read_size += (unsigned)(reads.size() * stride);
            stats->graph_read_size += (unsigned)(reads.size() * stride);
            stats->pbsp_normal_graph_ios_issued += normal_count;
            if (dynamic_width)
            {
                if (candidate_feedback_width)
                {
                    if (candidate_width_controller.current == dynamic_initial_width)
                        stats->pbsp_candidate_width_low_ios += normal_count;
                    else
                        stats->pbsp_candidate_width_high_ios += normal_count;
                }
                else if (!dynamic_width_expanded)
                    stats->pbsp_dynamic_width_initial_ios += normal_count;
                else if (!dynamic_width_restored)
                    stats->pbsp_dynamic_width_expanded_ios += normal_count;
                else
                    stats->pbsp_dynamic_width_restored_ios += normal_count;
            }
            stats->pbsp_max_inflight_requests =
                std::max(stats->pbsp_max_inflight_requests,
                         pending + shadow_pending + post_scan_pending + shadow_pool->retired_pending);
            stats->pbsp_main_pending_peak = std::max(stats->pbsp_main_pending_peak, ring_pending[0]);
            stats->pbsp_aux_pending_peak = std::max(stats->pbsp_aux_pending_peak, ring_pending[1]);
            stats->pbsp_lookahead_prefetch_ios += lookahead_count;
            stats->pbsp_lookahead_prefetch_batches += lookahead_count > 0;
            stats->pbsp_lookahead_prefetch_max_inflight =
                std::max(stats->pbsp_lookahead_prefetch_max_inflight, prefetch_active);
        }
        reads.clear();
        tags.clear();
        read_branches.clear();
        record_pool_occupancy();
    };
    auto apply_progressive_width = [&](bool feedback_source) {
        if (reserved_count() > 0) flush_submissions(true);
        const uint32_t before_width = normal_request_budget;
        const uint32_t before_pending = normal_pending();
        const uint32_t before_ios = normal_graph_ios_issued;
        update_io_occupancy_time();
        normal_request_budget = page_width.width;
        scheduler.set_width(0, normal_request_budget);
        update_io_occupancy_time();
        const uint32_t added_slots = normal_request_budget - before_width;
        if (submit(0, added_slots, false, nullptr, false, true)) flush_submissions(true);
        const uint32_t issued = normal_graph_ios_issued - before_ios;
        assert(issued <= added_slots);
        uint32_t shortfall = 0;
        if (issued < added_slots)
        {
            if (first_io_error || num_ios >= io_limit) shortfall = 2;
            else if (normal_active >= scheduler_request_slots) shortfall = 3;
            else shortfall = 1;
        }
        if (stats != nullptr)
        {
            auto &events = feedback_source ? stats->pbsp_pipeann_width_events : stats->pbsp_progressive_width_events;
            auto &submitted = feedback_source ? stats->pbsp_pipeann_width_submitted : stats->pbsp_progressive_width_submitted;
            auto &candidates = feedback_source ? stats->pbsp_pipeann_width_candidate_shortfall : stats->pbsp_progressive_width_candidate_shortfall;
            auto &limits = feedback_source ? stats->pbsp_pipeann_width_io_limit_shortfall : stats->pbsp_progressive_width_io_limit_shortfall;
            auto &capacity = feedback_source ? stats->pbsp_pipeann_width_capacity_shortfall : stats->pbsp_progressive_width_capacity_shortfall;
            ++events;
            submitted += issued;
            candidates += shortfall == 1 ? added_slots - issued : 0;
            limits += shortfall == 2 ? added_slots - issued : 0;
            capacity += shortfall == 3 ? added_slots - issued : 0;
            if (io_trace)
                stats->pbsp_progressive_width_trace.push_back({completed_scan_pages,
                    before_width, normal_request_budget, before_pending, normal_pending(),
                    issued, shortfall, (double)execution_timer.elapsed(), feedback_source ? 1u : 0u,
                    page_width.max_read_frontier, page_width.feedback_in, page_width.feedback_out});
        }
    };
    auto flush_shadow_submissions = [&]() {
        if (shadow_reads.empty()) return;
        const uint32_t count = (uint32_t)shadow_reads.size();
        const double submitted_us = execution_timer.elapsed();
        if (stats != nullptr && stats->pbsp_shadow_first_submit_us == 0)
            stats->pbsp_shadow_first_submit_us = submitted_us;
        for (const auto buffer_slot : shadow_tags)
        {
            // The scheduler slot is query-local; the physical tag names the
            // persistent buffer, which remains valid across query retirement.
            scheduler.requests[shadow_pool->request((uint32_t)buffer_slot)].submitted_us = submitted_us;
            shadow_pool->submitted((uint32_t)buffer_slot);
        }
        async_reader->submit_tagged_reads(shadow_reads, shadow_tags, shadow_context);
        update_io_occupancy_time();
        shadow_pending += count;
        num_ios += count;
        if (stats != nullptr)
        {
            stats->n_ios += count;
            stats->n_graph_ios += count;
            stats->n_4k += count;
            stats->read_size += (unsigned)(count * stride);
            stats->graph_read_size += (unsigned)(count * stride);
            stats->pbsp_max_inflight_requests =
                std::max(stats->pbsp_max_inflight_requests,
                         pending + shadow_pending + shadow_pool->retired_pending);
        }
        shadow_reads.clear();
        shadow_tags.clear();
    };
    auto submit_page_overlap_prefetch = [&](const std::vector<Neighbor> &candidates) {
        if (!page_scan_per_page) return false;
        assert(reserved_count() == 0);
        const uint32_t width = _resident_pq_params.pbsp_page_scan_pipeline_width;
        std::vector<Neighbor> selected;
        selected.reserve(width);
        for (const auto &candidate : candidates)
        {
            if (selected.size() >= width || page_overlap_submitted + selected.size() >= page_scan_overlap_slots)
                break;
            bool already_submitted = false;
            for (const auto &prefetch : page_overlap_reads)
                if (prefetch.state != PICPRead::State::EMPTY && prefetch.state != PICPRead::State::PROCESSED &&
                    prefetch.id == candidate.id)
                {
                    already_submitted = true;
                    break;
                }
            if (!already_submitted) selected.push_back(candidate);
        }
        if (selected.empty()) return false;
        scheduler.register_page_overlap_candidates(0, selected);
        for (size_t i = 0; i < selected.size(); ++i)
        {
            const uint32_t slot = page_overlap_submitted + (uint32_t)i;
            auto &prefetch = page_overlap_reads[slot];
            prefetch.begin(selected[i].id);
            reads.emplace_back(get_node_sector(selected[i].id) * defaults::SECTOR_LEN, stride,
                               query_scratch->pbsp_io_buffer + (page_overlap_tag_base + slot) * stride);
            tags.push_back(page_overlap_tag_base + slot);
        }
        account_inflight();
        const double submitted_us = execution_timer.elapsed();
        for (size_t i = 0; i < selected.size(); ++i)
            page_overlap_reads[page_overlap_submitted + (uint32_t)i].submitted_us = submitted_us;
        async_reader->submit_tagged_reads(reads, tags, ctx);
        update_io_occupancy_time();
        pending += (uint32_t)selected.size();
        update_io_occupancy_time();
        ring_pending[0] += (uint32_t)selected.size();
        num_ios += (uint32_t)selected.size();
        page_overlap_active += (uint32_t)selected.size();
        page_overlap_submitted += (uint32_t)selected.size();
        if (stats != nullptr)
        {
            stats->pbsp_startup_ios += (unsigned)selected.size();
            stats->n_ios += (unsigned)selected.size();
            stats->n_graph_ios += (unsigned)selected.size();
            stats->n_4k += (unsigned)selected.size();
            stats->read_size += (unsigned)(selected.size() * stride);
            stats->graph_read_size += (unsigned)(selected.size() * stride);
            stats->pbsp_max_inflight_requests = std::max(stats->pbsp_max_inflight_requests, pending);
        }
        reads.clear();
        tags.clear();
        return true;
    };
    reads.clear();
    tags.clear();
    const bool prepacked_available = _resident_pq_prepacked_pages != nullptr &&
                                     !_resident_pq_params.prepacked_disable_hits;
    const bool pack_selected = _resident_pq_params.packed_page_scan && !prepacked_available;
    auto &packed_pages = query_scratch->packed_resident_pages;
    if (pack_selected)
    {
        Timer pack_timer;
        packed_pages.pack(pages, this->data, selected_pages, pq_coord_scratch);
        const float elapsed = (float)pack_timer.elapsed();
        scan_us += elapsed;
        if (stats != nullptr)
        {
            stats->resident_pq_pack_us += elapsed;
            stats->resident_pq_packed_bytes = packed_pages.payload_bytes();
        }
    }
    // Use exactly the seed-mode routing and frozen packed-page ADC kernels.
    auto submit_predictions = [&](float threshold) {
        const uint32_t first = picp_count;
        for (size_t index = 0; index < picp_ranked.size(); ++index)
        {
            const auto &candidate = picp_ranked[index];
            if (candidate.distance > threshold) break;
            if (picp_qualified_flags[index] || visited.find(candidate.id) != visited.end()) continue;
            picp_qualified_flags[index] = 1;
            if (stats != nullptr) ++stats->picp_qualified;
            if (!picp_prefetch) continue;
            auto &prediction = picp_reads[picp_count];
            prediction.begin(candidate.id);
            reads.emplace_back(get_node_sector(candidate.id) * defaults::SECTOR_LEN, stride,
                               query_scratch->pbsp_io_buffer + (prediction_tag_base + picp_count) * stride);
            tags.push_back(prediction_tag_base + picp_count);
            ++picp_count;
        }
        const uint32_t count = picp_count - first;
        if (count == 0) return;
        account_inflight();
        const double now = execution_timer.elapsed();
        for (uint32_t index = first; index < picp_count; ++index) picp_reads[index].submitted_us = now;
        async_reader->submit_tagged_reads(reads, tags, ctx);
        update_io_occupancy_time();
        pending += count;
        update_io_occupancy_time();
        ring_pending[0] += count;
        num_ios += count;
        if (stats != nullptr)
        {
            if (!stats->picp_prefetch_batches) stats->picp_first_prefetch_us = (float)now;
            ++stats->picp_prefetch_batches;
            stats->picp_ios = picp_count;
            stats->pbsp_startup_ios += count;
            stats->n_ios += count;
            stats->n_graph_ios += count;
            stats->n_4k += count;
            stats->read_size += (unsigned)(count * stride);
            stats->graph_read_size += (unsigned)(count * stride);
            stats->pbsp_max_inflight_requests = std::max(stats->pbsp_max_inflight_requests, pending);
        }
        reads.clear();
        tags.clear();
    };
    auto prediction_threshold = [&](uint32_t scanned_pages) {
        if (_resident_pq_params.picp_adc_gate == "first_page") return best.front().distance;
        const uint32_t rank = std::min<uint32_t>(
            (uint32_t)best.size(), picp_progress_rank(keep, scanned_pages, (uint32_t)selected_pages.size()));
        auto &gate_best = query_scratch->resident_page_best;
        gate_best.assign(best.begin(), best.end());
        std::nth_element(gate_best.begin(), gate_best.begin() + rank - 1, gate_best.end());
        return gate_best[rank - 1].distance;
    };
    auto note_physical_cqe = [&]() {
        if (stats == nullptr) return;
        const float now = (float)execution_timer.elapsed();
        if (stats->pbsp_first_cqe_us == 0)
        {
            stats->pbsp_first_cqe_us = now;
            if (io_priority_page_scan && first_page_batch_baseline_set)
            {
                const uint32_t unique_ids_after_batch =
                    scanned >= unique_page_ids_at_first_batch
                        ? scanned - unique_page_ids_at_first_batch
                        : 0;
                const uint32_t raw_ids_after_batch =
                    raw_page_ids_scanned >= raw_page_ids_at_first_batch
                        ? raw_page_ids_scanned - raw_page_ids_at_first_batch
                        : 0;
                stats->pbsp_page_scan_unique_ids_after_first_batch_before_first_cqe =
                    unique_ids_after_batch;
                stats->pbsp_page_scan_raw_ids_after_first_batch_before_first_cqe =
                    raw_ids_after_batch;
                stats->pbsp_page_scan_full_pages_after_first_batch_before_first_cqe =
                    completed_scan_pages - completed_pages_at_first_batch;
                stats->pbsp_page_scan_partial_ids_after_first_batch_before_first_cqe =
                    raw_ids_after_batch - (completed_page_id_slots - completed_slots_at_first_batch);
            }
        }
        if (page_scan_active && stats->pbsp_first_page_scan_cqe_us == 0)
        {
            stats->pbsp_first_page_scan_cqe_us = now;
            stats->pbsp_page_scan_ids_before_first_cqe = scanned;
        }
    };
    auto note_shadow_phase = [&](uint32_t id) {
        if (!io_was_full) return;
        scheduler.note_shadow_phase(
            id, normal_active >= effective_request_limit() ? (uint8_t)1 : (uint8_t)2);
    };
    auto update_io_stall_phase = [&]() {
        if (scheduler.frontier_exhausted() && normal_pending() > 0 && !page_scan_active)
            diskann::set_io_stall_phase(diskann::IOStallPhase::TAIL_DRAIN);
        else if (page_scan_active)
            diskann::set_io_stall_phase(diskann::IOStallPhase::PAGE_SCAN_OVERLAP);
        else if (diskann::io_stall_phase() != diskann::IOStallPhase::STARTUP)
            diskann::set_io_stall_phase(diskann::IOStallPhase::STEADY_SEARCH);
    };
    auto retire_post_scan_prefetch = [&]() {
        if (stats != nullptr)
            stats->pbsp_post_scan_prefetch_not_issued =
                (unsigned)post_scan_reads.size() - post_scan_submitted;
        for (auto &entry : post_scan_reads)
        {
            if (entry.buffer_slot == UINT32_MAX) continue;
            assert(!entry.read.used);
            if (stats != nullptr && entry.neighbor_offset > 0)
            {
                ++stats->pbsp_post_scan_stall_partial_dropped;
                ++stats->pbsp_stall_neighbor_partial_dropped;
            }
            if (entry.read.ready)
            {
                shadow_pool->release(entry.buffer_slot);
                if (stats != nullptr) ++stats->pbsp_post_scan_prefetch_unused_ready;
            }
            else
            {
                shadow_pool->retire(entry.buffer_slot);
                --post_scan_pending;
                if (stats != nullptr) ++stats->pbsp_post_scan_prefetch_retired;
            }
            entry.buffer_slot = UINT32_MAX;
        }
        if (shadow_pool->retired_pending > 0) async_reader->retire_shadow_pool(shadow_pool);
    };
    auto score_graph_request = [&](uint32_t slot) {
        auto &request = scheduler.requests[slot];
        assert(request.active && !request.exact_scored);
        if (page_anchor_results && scheduler.node(request.id).page_explored)
        {
            request.exact_scored = true;
            request.exact_distance = scheduler.node(request.id).exact_distance;
            return request.exact_distance; // already appended at page completion
        }
        const uint64_t score_start_ns =
            request.shadow && stats != nullptr ? diskann::monotonic_time_ns() : 0;
        Timer score_timer;
        char *node_disk_buf = offset_to_node(
            request.shadow || tail_pool_enabled ? shadow_pool->buffer(request.buffer_slot)
                           : query_scratch->pbsp_io_buffer + request.buffer_slot * stride,
            request.id);
        memcpy(data_buf, offset_to_node_coords(node_disk_buf), _disk_bytes_per_point);
        const float exact = _dist_cmp->compare(aligned_query_T, data_buf, (uint32_t)_aligned_dim);
        request.exact_distance = exact;
        request.exact_scored = true;
        scheduler.record_exact_distance(request.id, exact);
        full_retset.push_back(Neighbor(request.id, exact));
        if (stats != nullptr)
        {
            const float elapsed = (float)score_timer.elapsed();
            stats->sector_decode_us += elapsed;
            if (request.shadow)
            {
                ++stats->pbsp_shadow_scored;
                stats->pbsp_shadow_scored_at_finish += normal_search_finished;
                stats->pbsp_shadow_score_us +=
                    (diskann::monotonic_time_ns() - score_start_ns) / 1000.0;
                stats->pbsp_shadow_scored_ids.push_back(request.id);
            }
        }
        return exact;
    };
    auto drop_shadow_completion = [&](uint32_t slot, bool budget_limited) {
        auto &request = scheduler.requests[slot];
        assert(request.active && request.shadow && request.ready);
        assert(!shadow_two_stage || shadow_strict_stall || request.exact_scored);
        request.ready = false;
        if (stats != nullptr && request.shadow_expand_started && request.neighbor_offset > 0)
            ++stats->pbsp_stall_neighbor_partial_dropped;
        scheduler.complete_shadow_request(request.id, false);
        scheduler.clear_shadow_promotion(request.id);
        request.active = false;
        shadow_pool->release(request.buffer_slot);
        if (stats != nullptr)
        {
            ++stats->pbsp_shadow_cleanup_ios;
            stats->pbsp_shadow_unscored_dropped += !request.exact_scored;
            if (shadow_two_stage)
            {
                stats->pbsp_shadow_budget_final_only += budget_limited;
                stats->pbsp_shadow_finish_final_only += !budget_limited;
            }
        }
    };
    auto process_completion = [&](LinuxAlignedFileReader::Completion completion, bool physical = true,
                                  char *override_buffer = nullptr) {
        PICPRead *prediction = nullptr;
        PICPRead *page_prediction = nullptr;
        if (page_scan_per_page && completion.tag >= page_overlap_tag_base &&
            completion.tag < page_overlap_tag_base + page_scan_overlap_slots)
        {
            page_prediction = &page_overlap_reads[completion.tag - page_overlap_tag_base];
            page_prediction->mark_prefetched();
            account_inflight();
            assert(pending > 0);
            --pending;
            update_io_occupancy_time();
            assert(ring_pending[0] > 0);
            --ring_pending[0];
            assert(page_overlap_active > 0);
            --page_overlap_active;
            if (completion.bytes < 0 || (uint64_t)completion.bytes != stride)
                first_io_error = first_io_error ? first_io_error : (completion.bytes < 0 ? -completion.bytes : EIO);
            if (stats != nullptr)
            {
                note_physical_cqe();
                ++stats->pbsp_completed_ios;
                ++stats->pbsp_completion_events;
                stats->pbsp_observed_io_us +=
                    (float)(execution_timer.elapsed() - page_prediction->submitted_us);
                if (!stats->pbsp_first_completion_ring) stats->pbsp_first_completion_ring = 1;
            }
            if (page_prediction->demand_slot == UINT32_MAX) return;
            memcpy(query_scratch->pbsp_io_buffer + page_prediction->demand_slot * stride,
                   query_scratch->pbsp_io_buffer + completion.tag * stride, stride);
            page_overlap_ready.push_back(page_prediction->demand_slot);
            return;
        }
        if (picp_enabled && completion.tag >= prediction_tag_base)
        {
            prediction = &picp_reads[completion.tag - prediction_tag_base];
            prediction->mark_prefetched();
            account_inflight();
            --pending;
            update_io_occupancy_time();
            --ring_pending[0];
            if (completion.bytes < 0 || (uint64_t)completion.bytes != stride)
                first_io_error = first_io_error ? first_io_error : (completion.bytes < 0 ? -completion.bytes : EIO);
            if (stats != nullptr)
            {
                note_physical_cqe();
                ++stats->pbsp_completed_ios;
                ++stats->pbsp_completion_events;
                stats->pbsp_observed_io_us +=
                    (float)(execution_timer.elapsed() - prediction->submitted_us);
                if (!stats->pbsp_first_completion_ring) stats->pbsp_first_completion_ring = 1;
            }
            // Keep the prefetched node unprocessed until normal search demand.
            // If demand was already attached, defer expansion to the next
            // harvest cycle instead of processing inside this prefetch CQE.
            if (prediction->demand_slot == UINT32_MAX) return;
            memcpy(query_scratch->pbsp_io_buffer + prediction->demand_slot * stride,
                   query_scratch->pbsp_io_buffer + completion.tag * stride, stride);
            picp_ready.push_back(prediction->demand_slot);
            return;
        }
        if (physical && async_prefetch && completion.tag >= request_limit &&
            completion.tag < prediction_tag_base)
        {
            auto &request = scheduler.requests[completion.tag];
            assert(request.active && request.speculative);
            account_inflight();
            assert(pending > 0);
            --pending;
            update_io_occupancy_time();
            assert(ring_pending[request.ring] > 0);
            --ring_pending[request.ring];
            if (completion.bytes < 0 || (uint64_t)completion.bytes != stride)
                first_io_error = first_io_error ? first_io_error : (completion.bytes < 0 ? -completion.bytes : EIO);
            if (stats != nullptr)
            {
                note_physical_cqe();
                ++stats->pbsp_completed_ios;
                ++stats->pbsp_lookahead_prefetch_completed;
                if (stats->pbsp_completion_events == 0)
                    stats->pbsp_first_completion_ring = request.ring + 1;
                if (last_completion_ring >= 0 && last_completion_ring != request.ring)
                    ++stats->pbsp_completion_ring_switches;
                last_completion_ring = request.ring;
                ++stats->pbsp_completion_events;
                stats->pbsp_observed_io_us +=
                    (float)(execution_timer.elapsed() - request.submitted_us);
            }
            query_scratch->pbsp_ready_prefetch.emplace_back(completion.tag, completion.bytes);
            return;
        }
        if (!physical)
        {
            if (page_scan_per_page)
                for (auto &prefetch : page_overlap_reads)
                    if (prefetch.demand_slot == completion.tag &&
                        prefetch.state == PICPRead::State::READY_TO_PROCESS)
                    {
                        page_prediction = &prefetch;
                        break;
                    }
            if (page_prediction == nullptr)
                for (uint32_t i = 0; i < picp_count; ++i)
                    if (picp_reads[i].demand_slot == completion.tag &&
                        picp_reads[i].state == PICPRead::State::READY_TO_PROCESS)
                    {
                        prediction = &picp_reads[i];
                        break;
                    }
        }
        assert(completion.tag < scheduler.requests.size());
        auto &request = scheduler.requests[completion.tag];
        assert(request.active);
        const uint32_t consumed_id = request.id;
        const uint32_t consumed_trace_index = request.trace_index;
        const bool defer_exact = neighbor_first && !page_scan_active && scheduler.single_pool_active();
        const bool speculative = request.speculative;
        bool graph_expanded = false;
        bool partial_shadow = false;
        const bool deferred_normal =
            graph_io_order_enabled && request.ready && !physical && !request.shadow;
        if (physical)
        {
            account_inflight();
            if (request.shadow)
            {
                assert(shadow_pending > 0);
                --shadow_pending;
                assert(shadow_active > 0);
                --shadow_active;
            }
            else
            {
                assert(pending > 0);
                --pending;
            }
            update_io_occupancy_time();
            if (!request.shadow)
            {
                assert(ring_pending[request.ring] > 0);
                --ring_pending[request.ring];
                if (shadow_slots > 0 && completion.bytes == (int)stride && !request.speculative)
                    shadow_pool->sample_normal_latency(execution_timer.elapsed() - request.submitted_us);
            }
        }
        if ((merge_probe || policy_merge) && request.branch == 1) ++live_aux_completed;
        if (policy_merge && request.merge_policy_new) ++merge_policy_completed;
        if (completion.bytes < 0 || (uint64_t)completion.bytes != stride)
            first_io_error = first_io_error ? first_io_error : (completion.bytes < 0 ? -completion.bytes : EIO);
        if (stats != nullptr && physical)
        {
            note_physical_cqe();
            stats->pbsp_completed_ios++;
            if (stats->pbsp_completion_events == 0)
                stats->pbsp_first_completion_ring = request.ring + 1;
            if (last_completion_ring >= 0 && last_completion_ring != request.ring)
                ++stats->pbsp_completion_ring_switches;
            last_completion_ring = request.ring;
            ++stats->pbsp_completion_events;
            stats->pbsp_observed_io_us += (float)(execution_timer.elapsed() - request.submitted_us);
            if (separate_rings)
            {
                if (request.ring == 0) ++stats->pbsp_main_completed;
                else ++stats->pbsp_aux_completed;
            }
        }
        if (candidate_pool_width && physical && first_io_error == 0 &&
            scheduler.defer_evicted_completion((uint32_t)completion.tag))
        {
            evicted_ready.emplace_back(completion.tag, completion.bytes);
            if (stats != nullptr)
            {
                ++stats->pbsp_evicted_deferred;
                stats->pbsp_evicted_ready_peak =
                    std::max(stats->pbsp_evicted_ready_peak, (unsigned)evicted_ready.size());
            }
            // The request remains ISSUED/active and owns its buffer. Its CQE
            // has been harvested exactly once; graph feedback waits for stall.
            record_pool_occupancy();
            return;
        }
        if (_resident_pq_params.pbsp_shadow_io_stall_only && request.shadow &&
            physical && first_io_error == 0)
        {
            request.ready_us = execution_timer.elapsed();
            scheduler.defer_shadow_completion((uint32_t)completion.tag);
            if (shadow_two_stage && !shadow_strict_stall)
            {
                score_graph_request((uint32_t)completion.tag);
                if (shadow_expanded >= shadow_expand_budget)
                {
                    drop_shadow_completion((uint32_t)completion.tag, true);
                    update_io_occupancy_time();
                    return;
                }
            }
            shadow_ready.emplace_back(completion.tag, completion.bytes);
            if (stats != nullptr)
            {
                ++stats->pbsp_shadow_io_deferred;
                stats->pbsp_shadow_io_ready_peak =
                    std::max(stats->pbsp_shadow_io_ready_peak, (unsigned)shadow_ready.size());
            }
            update_io_occupancy_time();
            return;
        }
        if (ready_pq_order && !page_scan_active && !request.ready &&
            (physical || request.post_scan_prefetch_index != UINT32_MAX) && first_io_error == 0)
        {
            scheduler.defer_normal_completion((uint32_t)completion.tag);
            request.ready_us = execution_timer.elapsed();
            priority_ready.emplace_back((uint32_t)completion.tag, completion.bytes);
            if (stats != nullptr)
            {
                ++stats->pbsp_ready_pq_archived;
                stats->pbsp_ready_pq_peak =
                    std::max(stats->pbsp_ready_pq_peak, (unsigned)priority_ready.size());
            }
            // READY retains the request and buffer, independently of physical W.
            return;
        }
        if (graph_io_order_enabled && !request.page_overlap && !request.speculative &&
            !request.shadow && !request.ready &&
            (physical || request.post_scan_prefetch_index != UINT32_MAX) && first_io_error == 0 &&
            normal_graph_ios_issued < graph_io_order_limit)
        {
            scheduler.defer_normal_completion((uint32_t)completion.tag);
            normal_ready.emplace_back(completion.tag, completion.bytes);
            assert(normal_active > 0);
            --normal_active;
            if (stats != nullptr)
            {
                ++stats->pbsp_normal_io_deferred;
                stats->pbsp_normal_io_ready_peak =
                    std::max(stats->pbsp_normal_io_ready_peak, (unsigned)normal_ready.size());
            }
            update_io_occupancy_time();
            return;
        }
        if (first_io_error == 0)
        {
            if (lookahead_prefetch && request.post_scan_prefetch_index != UINT32_MAX && stats != nullptr)
            {
                auto &entry = post_scan_reads[request.post_scan_prefetch_index];
                const double now = execution_timer.elapsed();
                stats->pbsp_post_scan_prefetch_demand_to_consume_us += (float)(now - entry.demand_us);
                if (post_scan_prefetch_trace)
                    stats->pbsp_prefetch_trace[entry.trace_index].consume_start_us = now;
            }
            if (io_trace)
            {
                trace_ready(normal_context);
                auto &entry = stats->pbsp_io_trace[request.trace_index];
                entry.consume_start_us = execution_timer.elapsed();
                entry.consume_order = ++trace_consume_order;
                entry.consume_rank = trace_rank(request.id);
                entry.admitted_at_consume = scheduler.node(request.id).admitted;
                for (const auto &other : stats->pbsp_io_trace)
                    if (other.id != request.id && other.ready_seen_us >= 0 &&
                        other.ready_seen_us <= entry.consume_start_us && other.consume_end_us < 0 &&
                        other.pq_distance < entry.pq_distance && scheduler.node(other.id).admitted)
                        ++entry.better_ready;
            }
            Timer decode_timer;
            const bool other_pending = separate_rings && ring_pending[1 - request.ring] > 0;
            char *node_disk_buf = offset_to_node(
                request.shadow || tail_pool_enabled ? shadow_pool->buffer(request.buffer_slot)
                               : query_scratch->pbsp_io_buffer + request.buffer_slot * stride,
                request.id);
            const uint32_t *nhood = offset_to_node_nhood(node_disk_buf);
            const uint32_t full_degree = *nhood;
            const bool chunked_shadow = request.shadow && stall_neighbor_chunk > 0;
            const uint64_t chunk_start_ns = chunked_shadow && stats != nullptr &&
                _resident_pq_params.picp_capture_reads ? monotonic_time_ns() : 0;
            const uint32_t chunk_begin = request.neighbor_offset;
            const uint32_t degree = ((adjacency_mode && adjacency_demand_done.count(request.id)) ||
                                    (hybrid_mode && hybrid_cursor.done(request.id))) ? 0 : chunked_shadow
                ? std::min(stall_neighbor_chunk, full_degree - request.neighbor_offset)
                : full_degree - request.neighbor_offset;
            const uint32_t *neighbors = nhood + 1 + request.neighbor_offset;
            const bool full_precision_gate =
                _resident_pq_params.pbsp_shadow_io_full_precision_gate && !request.speculative;
            const auto exact_gate = full_precision_gate
                                        ? (pq_l_gate ? scheduler.l_admission_boundary()
                                                     : scheduler.known_l_exact_boundary())
                                        : std::pair<bool, float>(false, (std::numeric_limits<float>::max)());
            // Snapshot the normal admission threshold before this node is
            // scored. The old known-exact reference must also exclude itself.
            if (defer_exact)
                memcpy(data_buf, offset_to_node_coords(node_disk_buf), _disk_bytes_per_point);
            const float exact = defer_exact ? 0 : request.exact_scored
                                    ? request.exact_distance
                                    : score_graph_request((uint32_t)completion.tag);
            const bool full_precision_final_only =
                full_precision_gate && exact_gate.first && exact >= exact_gate.second;
            if (stats != nullptr && full_precision_gate)
            {
                stats->pbsp_full_precision_gate_boundary_known += exact_gate.first;
                if (request.shadow) stats->pbsp_shadow_io_gate_boundary_known += exact_gate.first;
            }
            const bool page_already_explored = page_anchor_results && scheduler.node(request.id).page_explored;
            if (full_precision_final_only || page_already_explored)
            {
                if (page_already_explored && stats != nullptr) ++stats->pbsp_page_anchor_drained_ios;
                if (full_precision_final_only && stats != nullptr)
                {
                    ++stats->pbsp_full_precision_gate_rejected;
                    if (request.shadow) ++stats->pbsp_shadow_io_final_only;
                    else ++stats->pbsp_normal_io_final_only;
                }
            }
            else
            {
            graph_expanded = true;
            if (request.shadow && !request.shadow_expand_started)
            {
                ++shadow_expanded;
                request.shadow_expand_started = true;
            }
            auto &new_ids = query_scratch->graph_unvisited_ids;
            uint32_t known_count = 0;
            Timer graph_timer;
            if (fast_state)
            {
                assert(degree <= known_ids.size());
                new_ids.clear();
                for (uint32_t i = 0; i < degree; ++i)
                    if (visited.insert(neighbors[i]).second) new_ids.push_back(neighbors[i]);
                    else known_ids[known_count++] = neighbors[i];
            }
            else
                collect_unvisited_neighbors(neighbors, degree, visited, new_ids);
            if (stats != nullptr)
            {
                stats->graph_neighbor_ids += degree;
                stats->graph_visited_skips += degree - (unsigned)new_ids.size();
                stats->graph_pq_saved += degree - (unsigned)new_ids.size();
                stats->n_edges_pruned += degree - (unsigned)new_ids.size();
            }
            Timer adc_timer;
            const uint32_t graph_candidates = (uint32_t)new_ids.size();
            const auto &graph_pool = scheduler.global_queue();
            bool candidate_width_graph_improved = false;
            if (!new_ids.empty() && _resident_pq_params.pbsp_progressive_graph_filter && fast_state &&
                pages.chunks == 32 && graph_pool.size() == global_l)
            {
                diskann::aggregate_coords(new_ids.data(), new_ids.size(), this->data, pages.chunks,
                                          pq_coord_scratch);
                struct ProgressiveGraphContext
                {
                    const ResidentPBSP *scheduler;
                    bool preserve_shadow_candidates;
                } prune_context{&scheduler,
                    _resident_pq_params.pbsp_shadow_l > 0 || shadow_slots > 0 || shadow_width > 0};
                const auto discard_unknown = +[](const void *context, uint32_t id) {
                    const auto *state = static_cast<const ProgressiveGraphContext *>(context);
                    return state->scheduler->find(id) == nullptr &&
                           !(state->preserve_shadow_candidates && state->scheduler->is_shadow_candidate(id));
                };
                const float boundary = scheduler.l_admission_boundary().second;
                const size_t kept = diskann::pq_dist_lookup_progressive(
                    new_ids.data(), new_ids.size(), pq_coord_scratch, pages.chunks, false,
                    pq_dists, boundary, dist_scratch, progressive_graph_counts,
                    discard_unknown, &prune_context);
                new_ids.resize(kept);
            }
            else if (!new_ids.empty()) compute_dists(new_ids.data(), new_ids.size(), dist_scratch);
            if (hybrid_mode)
                for (size_t i=0; i<new_ids.size(); ++i) hybrid_cursor.offer(new_ids[i], dist_scratch[i]);
            const float graph_adc_us = (float)adc_timer.elapsed();
            if (stats != nullptr && request.shadow)
            {
                stats->pbsp_shadow_io_new_neighbors += (unsigned)new_ids.size();
            }
            if (_resident_pq_params.pbsp_lean_state && _dummy_pts.empty())
            {
                set_eviction_trace_context(ResidentPBSP::SOURCE_GRAPH_NEIGHBOR, request.id);
                scheduler.add_graph_candidates(request.id, new_ids.data(), dist_scratch, (uint32_t)new_ids.size());
                for (const auto id : new_ids) note_shadow_phase(id);
                if (lineage_enabled)
                    for (const auto id : new_ids) record_child_lineage(request.id, id);
            }
            else for (size_t i = 0; i < new_ids.size(); ++i)
            {
                if (_dummy_pts.find(new_ids[i]) != _dummy_pts.end()) continue;
                set_eviction_trace_context(ResidentPBSP::SOURCE_GRAPH_NEIGHBOR, request.id);
                scheduler.add_graph_candidate(request.id, Neighbor(new_ids[i], dist_scratch[i]));
                note_shadow_phase(new_ids[i]);
                record_child_lineage(request.id, new_ids[i]);
            }
            if (io_trace)
            {
                const double now = execution_timer.elapsed();
                for (const auto id : new_ids) trace_admission(id, request.id, now);
            }
            if (stats != nullptr && request.shadow)
                for (const auto id : new_ids)
                {
                    const auto *node = scheduler.find(id);
                    stats->pbsp_shadow_admitted_neighbors += node != nullptr && node->admitted;
                }
            // A shared completion also transfers already-scored neighbors to
            // subscribing page queues. It does not repeat ADC or graph I/O.
            if (_resident_pq_params.pbsp_lean_state)
            {
                set_eviction_trace_context(ResidentPBSP::SOURCE_GRAPH_NEIGHBOR, request.id);
                scheduler.propagate_known_neighbors(request.id, fast_state ? known_ids.data() : neighbors,
                                                     fast_state ? known_count : degree);
                const uint32_t known_total = fast_state ? known_count : degree;
                const uint32_t *known_ptr = fast_state ? known_ids.data() : neighbors;
                for (uint32_t i = 0; i < known_total; ++i) note_shadow_phase(known_ptr[i]);
                if (io_trace)
                {
                    const double now = execution_timer.elapsed();
                    for (uint32_t i = 0; i < known_total; ++i)
                        trace_admission(known_ptr[i], request.id, now);
                }
            }
            else
            {
                const uint16_t subscribers = scheduler.node(request.id).subscribers;
                for (uint32_t i = 0; i < degree; ++i)
                {
                    const auto *known = scheduler.find(neighbors[i]);
                    if (known != nullptr && (!known->global_seen ||
                        (known->subscribers & subscribers) != subscribers))
                    {
                        scheduler.add_graph_candidate(request.id, Neighbor(neighbors[i], known->distance));
                        note_shadow_phase(neighbors[i]);
                    }
                }
            }
            if (candidate_feedback_width)
                for (const auto id : new_ids)
                    candidate_width_graph_improved =
                        candidate_width_graph_improved || candidate_in_top_initial_width(id);
            if (stats != nullptr)
            {
                stats->n_cmps += (unsigned)new_ids.size();
                stats->n_pq_dists += (unsigned)new_ids.size();
                stats->graph_pq_dists += (unsigned)new_ids.size();
                stats->n_edges_evaluated += graph_candidates;
                stats->pq_lookup_us += graph_adc_us;
                stats->distance_compute_us += graph_adc_us;
                stats->graph_traversal_us += (float)graph_timer.elapsed();
                stats->queue_update_us += (float)graph_timer.elapsed() - graph_adc_us;
                if (!chunked_shadow || request.neighbor_offset + degree == full_degree)
                    stats->n_nodes_expanded++;
                if (other_pending)
                {
                    const float work_us = (float)decode_timer.elapsed();
                    if (request.ring == 0) stats->pbsp_main_work_with_aux_pending_us += work_us;
                    else stats->pbsp_aux_work_with_main_pending_us += work_us;
                }
            }
            if (candidate_feedback_width && !request.shadow &&
                (!chunked_shadow || request.neighbor_offset + degree == full_degree))
                note_candidate_width_graph_expansion(candidate_width_graph_improved);
            if (chunked_shadow)
            {
                if (stats != nullptr)
                {
                    ++stats->pbsp_stall_neighbor_quanta;
                    stats->pbsp_stall_neighbor_ids += degree;
                    stats->pbsp_stall_neighbor_resumes += request.neighbor_offset > 0;
                }
                request.neighbor_offset += degree;
                partial_shadow = request.neighbor_offset < full_degree;
                request.shadow_resume_pending = partial_shadow;
                if (chunk_start_ns)
                {
                    const uint64_t end_ns = monotonic_time_ns();
                    uint64_t ready_tag;
                    const bool normal_ready_now = async_reader->peek_read_tags(ctx, &ready_tag, 1) > 0;
                    stats->pbsp_stall_neighbor_trace.push_back(
                        {request.id, chunk_begin, request.neighbor_offset, full_degree,
                         chunk_start_ns - execution_profile.io.query_start_ns,
                         end_ns - execution_profile.io.query_start_ns, normal_ready_now});
                }
                // A partial parent stays ISSUED and retains its buffer. Its
                // committed neighbors can already unlock normal submission.
                if (partial_shadow) scheduler.note_shadow_feedback();
            }
            if (request.shadow && !partial_shadow && stats != nullptr)
            {
                ++stats->pbsp_shadow_io_completed;
                stats->pbsp_shadow_expanded_ids.push_back(request.id);
                if (chunked_shadow) ++stats->pbsp_stall_neighbor_completed;
            }
            }
        }
        if (partial_shadow) return;
        if (!request.shadow && !speculative && !request.page_overlap && first_io_error == 0)
        {
            ++normal_nodes_consumed;
            if (stats != nullptr) ++stats->pbsp_normal_nodes_consumed;
        }
        if (speculative) scheduler.promote_completed_candidate(request.id);
        if (request.shadow) scheduler.complete_shadow_request(request.id, graph_expanded);
        else scheduler.complete_request(request.id, request.batch);
        if (request.page_overlap) --page_overlap_active;
        else if (speculative) --prefetch_active;
        else if (!request.shadow && (!deferred_normal || ready_pq_order))
        {
            --normal_active;
        }
        if (burst_decay.active && !request.shadow && !speculative)
        {
            if (stats != nullptr) ++stats->pbsp_post_scan_burst_decay_consumed;
            burst_decay.consume(normal_active);
            if (!burst_decay.active) restore_post_scan_burst(burst_restore_reason);
        }
        if (physical_decay.active && !request.shadow && !speculative)
        {
            if (stats != nullptr) ++stats->pbsp_post_scan_burst_decay_consumed;
            physical_decay.consume();
            normal_request_budget = physical_decay.limit;
        }
        // Previously planned reads already own slots and must still be flushed.
        // Restore only after both those commitments and physical pending fit W.
        if (physical_io_budget && post_scan_burst && burst_restore_reason != 0 &&
            !physical_decay.active && !burst_restored &&
            pending + reserved_count() <= request_limit)
            restore_post_scan_burst(burst_restore_reason);
        if (!request.page_overlap && !speculative)
        {
            const uint32_t promoted = scheduler.consume_shadow_candidate(request.id);
            if (promoted != UINT32_MAX && stats != nullptr)
                ++stats->pbsp_shadow_to_l_pending;
            scheduler.clear_shadow_promotion(request.id);
        }
        request.active = false;
        request.ready = false;
        if (request.shadow || tail_pool_enabled)
        {
            shadow_pool->release(request.buffer_slot);
        }
        if (prediction != nullptr) prediction->mark_processed();
        if (page_prediction != nullptr) page_prediction->mark_processed();
        if (request.post_scan_prefetch_index != UINT32_MAX)
        {
            auto &entry = post_scan_reads[request.post_scan_prefetch_index];
            assert(entry.read.used && entry.read.ready);
            entry.read.mark_processed();
            if (first_io_error == 0 && stats != nullptr)
            {
                ++stats->pbsp_post_scan_prefetch_consumed;
                if (post_scan_prefetch_trace)
                {
                    stats->pbsp_post_scan_prefetch_consumed_ids.push_back(request.id);
                    if (lookahead_prefetch)
                        stats->pbsp_prefetch_trace[entry.trace_index].consume_end_us = execution_timer.elapsed();
                }
            }
        }
        record_pool_occupancy();
        update_io_occupancy_time();
        if (io_trace)
            stats->pbsp_io_trace[consumed_trace_index].feedback_end_us = execution_timer.elapsed();
        if (defer_exact)
        {
            Timer submit_timer;
            const uint32_t before = num_ios;
            settle();
            ready_order_stage = 3;
            ready_order_trigger = consumed_id;
            ++ready_order_turn;
            if (stats != nullptr)
            {
                ++stats->pbsp_neighbor_first_nodes;
                stats->pbsp_neighbor_first_budget_blocked +=
                    normal_pending() >= effective_request_limit() && !scheduler.frontier_exhausted();
            }
            submit(0);
            flush_submissions();
            ready_order_stage = 0;
            ready_order_trigger = UINT32_MAX;
            ready_schedule_done = true;
            if (stats != nullptr)
            {
                stats->pbsp_neighbor_first_ios += num_ios - before;
                stats->pbsp_neighbor_first_empty += num_ios == before;
                stats->pbsp_neighbor_first_submit_us += submit_timer.elapsed();
            }
            // data_buf owns a copy of this parent's coordinates. Its request
            // slot/buffer may already belong to a new child after the flush.
            Timer score_timer;
            const float exact = _dist_cmp->compare(aligned_query_T, data_buf, (uint32_t)_aligned_dim);
            scheduler.record_exact_distance(consumed_id, exact);
            full_retset.push_back(Neighbor(consumed_id, exact));
            if (stats != nullptr) stats->sector_decode_us += (float)score_timer.elapsed();
        }
        if (io_trace)
        {
            auto &entry = stats->pbsp_io_trace[consumed_trace_index];
            entry.exact_end_us = execution_timer.elapsed();
            entry.consume_end_us = entry.exact_end_us;
        }
        if (stats != nullptr && _search_control.io_consumption_trace && first_io_error == 0)
            execution_profile.io.consumed.push_back(
                {monotonic_time_ns() - execution_profile.io.query_start_ns, consumed_id});
    };
    // Cache hits expose graph feedback before the node's vector I/O completes.
    // Vector I/O is retained for exactly the same exact-result policy as PQ-ID.
    // A miss is checked once per request, not once per event-loop iteration.
    auto expand_hybrid_row = [&](uint32_t owner, bool demand) {
        Timer timer;
        const double begin = io_trace ? execution_timer.elapsed() : 0;
        if (demand && !hybrid_cursor.take(owner, hybrid_neighbors, true)) return false;
        std::vector<uint32_t> fresh;
        fresh.reserve(hybrid_neighbors.size());
        for (uint32_t id : hybrid_neighbors) if (visited.insert(id).second) fresh.push_back(id);
        if (!fresh.empty()) compute_dists(fresh.data(), fresh.size(), dist_scratch);
        for (size_t i=0; i<fresh.size(); ++i) hybrid_cursor.offer(fresh[i], dist_scratch[i]);
        if (demand)
        {
            set_eviction_trace_context(ResidentPBSP::SOURCE_GRAPH_NEIGHBOR, owner);
            scheduler.add_graph_candidates(owner, fresh.data(), dist_scratch, (uint32_t)fresh.size());
            scheduler.propagate_known_neighbors(owner, hybrid_neighbors.data(), (uint32_t)hybrid_neighbors.size());
        }
        else
        {
            // A cache owner need not exist in global-L. Its endpoints enter as
            // auxiliary candidates, not as children of a fictitious graph read.
            set_eviction_trace_context(ResidentPBSP::SOURCE_PAGE_SCAN, owner);
            for (size_t i=0; i<fresh.size(); ++i)
                if (scheduler.admit_page_candidate(0, Neighbor(fresh[i],dist_scratch[i])))
                    if (stats) ++stats->hybrid_cache_admitted;
        }
        if (io_trace)
        {
            for (uint32_t id : fresh) trace_admission(id, owner, execution_timer.elapsed());
            stats->adjacency_events.push_back({owner,(uint32_t)hybrid_neighbors.size(),demand?1u:3u,begin,(double)execution_timer.elapsed()});
        }
        if (stats)
        {
            const float elapsed=(float)timer.elapsed();
            stats->n_pq_dists += fresh.size(); stats->n_cmps += fresh.size(); stats->cpu_us += elapsed;
            if (demand)
            {
                ++stats->adjacency_demand_hits; stats->adjacency_demand_ids += hybrid_neighbors.size();
                stats->adjacency_demand_us += elapsed; stats->queue_update_us += elapsed;
                stats->graph_neighbor_ids += hybrid_neighbors.size(); stats->graph_pq_dists += fresh.size();
                stats->graph_visited_skips += hybrid_neighbors.size()-fresh.size();
            }
            else
            {
                stats->hybrid_cache_ids += hybrid_neighbors.size(); stats->hybrid_cache_pq += fresh.size();
                stats->hybrid_cache_us += elapsed;
            }
        }
        return true;
    };
    auto expand_demand_cache = [&]() {
        if (!adjacency_mode && !hybrid_mode) return false;
        bool changed = false;
        for (uint32_t slot = 0; slot < scheduler.requests.size(); ++slot)
        {
            const auto &request = scheduler.requests[slot];
            if (!request.active || request.shadow || adjacency_checked[slot] == request.id) continue;
            adjacency_checked[slot] = request.id;
            if (hybrid_mode)
            {
                if (expand_hybrid_row(request.id, true)) return true;
                continue;
            }
            const uint32_t row = _resident_adjacency_cache->find(request.id);
            if (row == UINT32_MAX || !adjacency_demand_done.insert(request.id).second) continue;
            Timer timer;
            const double begin_us = io_trace ? execution_timer.elapsed() : 0;
            const uint32_t count = _resident_adjacency_cache->degree(row);
            const uint32_t *neighbors = _resident_adjacency_cache->neighbors(row);
            std::vector<uint32_t> fresh;
            fresh.reserve(count);
            for (uint32_t i = 0; i < count; ++i)
                if (visited.insert(neighbors[i]).second) fresh.push_back(neighbors[i]);
            if (!fresh.empty()) compute_dists(fresh.data(), fresh.size(), dist_scratch);
            set_eviction_trace_context(ResidentPBSP::SOURCE_GRAPH_NEIGHBOR, request.id);
            scheduler.add_graph_candidates(request.id, fresh.data(), dist_scratch, (uint32_t)fresh.size());
            scheduler.propagate_known_neighbors(request.id, neighbors, count);
            if (io_trace)
                for (uint32_t id : fresh) trace_admission(id, request.id, execution_timer.elapsed());
            if (adjacency_proactive)
                for (size_t i = 0; i < fresh.size(); ++i) adjacency_cursor.offer(fresh[i], dist_scratch[i]);
            adjacency_cursor.complete_demand(request.id);
            if (stats != nullptr)
            {
                ++stats->adjacency_demand_hits;
                stats->adjacency_demand_ids += count;
                stats->graph_neighbor_ids += count;
                stats->graph_visited_skips += count - fresh.size();
                stats->graph_pq_saved += count - fresh.size();
                stats->n_pq_dists += fresh.size();
                stats->n_cmps += fresh.size();
                stats->graph_pq_dists += fresh.size();
                const float elapsed = (float)timer.elapsed();
                stats->adjacency_demand_us += elapsed;
                stats->queue_update_us += elapsed;
                stats->cpu_us += elapsed;
                if (io_trace) stats->adjacency_events.push_back({request.id, count, 1, begin_us, (double)execution_timer.elapsed()});
            }
            // One original adjacency (R<=64 here) per scheduling turn. Ready
            // completions are checked before processing another cached owner.
            return true;
        }
        return changed;
    };
    auto harvest_shadow = [&](bool block) {
        if (post_scan_prefetch || tail_pool_enabled) return false;
        if (shadow_pool->pending == 0) return false;
        const uint32_t limit = std::min<uint32_t>(
            _resident_pq_params.pbsp_cq_batch, shadow_pool->pending);
        const uint32_t count = async_reader->poll_reads(
            shadow_context, completed.data(), std::max<uint32_t>(1, limit), block);
        if (count == 0) return false;
        bool search_progress = false;
        for (uint32_t i = 0; i < count; ++i)
        {
            auto completion = completed[i];
            account_inflight();
            const uint32_t request_slot = shadow_pool->completed((uint32_t)completion.tag, completion.bytes);
            if (request_slot == UINT32_MAX)
            {
                update_io_occupancy_time();
                continue;
            }
            completion.tag = request_slot;
            assert(completion.tag < scheduler.requests.size());
            auto &request = scheduler.requests[completion.tag];
            assert(request.active && request.shadow);
            process_completion(completion, true);
            if (!_resident_pq_params.pbsp_shadow_io_stall_only)
                search_progress = true;
        }
        return search_progress;
    };
    auto retire_unconsumed_shadow = [&]() {
        while (!shadow_ready.empty())
        {
            const auto ready = shadow_ready.back();
            shadow_ready.pop_back();
            drop_shadow_completion(ready.first, false);
        }
        for (auto &request : scheduler.requests)
            if (request.active && request.shadow)
            {
                assert(!request.ready);
                shadow_pool->retire(request.buffer_slot);
                scheduler.complete_shadow_request(request.id, false);
                scheduler.clear_shadow_promotion(request.id);
                request.active = false;
                --shadow_pending;
                --shadow_active;
                if (stats != nullptr)
                {
                    ++stats->pbsp_shadow_detached_ios;
                    ++stats->pbsp_shadow_cleanup_ios;
                }
            }
        if (shadow_pool->retired_pending > 0) async_reader->retire_shadow_pool(shadow_pool);
    };
    auto explore_page_anchor = [&](uint32_t page, const Neighbor &anchor) {
        Timer anchor_timer;
        const auto *previous = scheduler.find(anchor.id);
        const uint32_t phase_before = previous == nullptr ? 3u : (uint32_t)previous->phase;
        compute_dists(&anchor.id, 1, dist_scratch);
        const float pq_distance = dist_scratch[0];
        const bool added = scheduler.explore_page_anchor(Neighbor(anchor.id, pq_distance), anchor.distance);
        visited.insert(anchor.id);
        if (added) full_retset.emplace_back(anchor.id, anchor.distance);
        if (stats != nullptr)
        {
            ++stats->pbsp_page_anchor_explored;
            stats->pbsp_page_anchor_results_added += added;
            stats->pbsp_page_anchor_results_existing += !added;
            stats->pbsp_page_anchor_inflight += phase_before == (uint32_t)ResidentPBSP::Phase::ISSUED;
            ++stats->n_pq_dists;
            ++stats->n_cmps;
            stats->pbsp_page_anchor_us += (float)anchor_timer.elapsed();
            if (io_trace)
                stats->pbsp_page_anchor_trace.push_back({page, anchor.id, completed_scan_pages,
                    phase_before, added, pq_distance, scheduler.node(anchor.id).exact_distance,
                    (double)execution_timer.elapsed()});
        }
    };
    auto publish_page_anchors = [&](const std::vector<uint32_t> &tags, const std::vector<float> &distances) {
        if (!page_anchor_results) return;
        if (tags.size() != distances.size()) throw std::logic_error("Navigation anchor distances missing");
        for (size_t i = 0; i < tags.size(); ++i)
        {
            const auto found = std::lower_bound(pages.nav_ids.begin(), pages.nav_ids.end(), tags[i]);
            if (found == pages.nav_ids.end() || *found != tags[i])
                throw std::logic_error("Navigation anchor has no PQ-ID page");
            const uint32_t page = pages.nav_pages[(size_t)(found - pages.nav_ids.begin()) * pages.max_fanout];
            const Neighbor anchor(tags[i], distances[i]);
            if (page_anchors.publish(page, anchor)) explore_page_anchor(page, anchor);
        }
    };
    auto complete_page_anchors = [&](uint32_t page) {
        if (page_anchor_results)
            for (const auto &anchor : page_anchors.finish_page(page)) explore_page_anchor(page, anchor);
    };
    // Register the original mem_L result; later rounds retain this registry.
    publish_page_anchors(query_scratch->nav_tags, query_scratch->nav_distances);
    // One resumable scanner is shared by startup and the live search loop.
    // The owner keeps packed codes alive across CQE processing and refills.
    struct PageScanCursor
    {
        uint32_t page_index = 0;
        uint64_t offset = 0, count = 0;
        const uint32_t *ids = nullptr;
        const uint8_t *codes = nullptr;
        std::shared_ptr<const ResidentPQPackedPage> owner;
    } page_scan;
    std::vector<PageScanCursor> rotation_cursors;
    std::vector<uint32_t> rotation_completed_page_ids;
    auto begin_page_scan = [&](uint32_t page_index, bool live = false) {
        Timer setup_timer;
        if (page_io_credits) page_io_credit_values = 0;
        if (live && measure_page_gain)
        {
            page_gain_new_ids.clear();
            current_page_relative_gain = 0;
            page_gain_full_at_start = scheduler.global_queue().size() == global_l;
        }
        page_scan.page_index = page_index;
        eviction_trace_page_index = page_index;
        page_scan.offset = 0;
        const uint32_t page = selected_pages[page_index];
        // Routed centers need not occur in the protected384. Defer their
        // discovery/scoring to a real I/O gap, never add work before startup IO.
        if (hybrid_mode && _resident_hybrid_cache->boundary_centers())
            hybrid_center_pages.push_back(page);
        page_scan.ids = adjacency_mode ? nullptr : pages.ids.data() + (uint64_t)page * pages.ids_per_page;
        page_scan.count = pages.page_size(page);
        if (adjacency_mode)
        {
            if (adjacency_proactive)
            {
                const uint32_t anchor = pages.nav_ids[page];
                compute_dists(&anchor, 1, dist_scratch);
                adjacency_cursor.offer(anchor, dist_scratch[0]);
                if (stats != nullptr) { ++stats->n_pq_dists; ++stats->n_cmps; }
            }
            else
            {
                adjacency_scan_ids.clear();
                for (; adjacency_demand_published < selected_pages.size(); ++adjacency_demand_published)
                    adjacency_scan_ids.push_back(pages.nav_ids[selected_pages[adjacency_demand_published]]);
                page_scan.count = adjacency_scan_ids.size();
                page_scan.ids = adjacency_scan_ids.data();
            }
        }
        page_scan.codes = nullptr;
        page_scan.owner.reset();
        if (prepacked_available)
        {
            Timer lookup_timer;
            bool hit = false;
            if (_resident_pq_params.prepacked_readonly)
            {
                const auto *view = _resident_pq_prepacked_pages->find_frozen(page);
                if (view != nullptr)
                {
                    page_scan.ids = view->ids;
                    page_scan.codes = view->codes;
                    hit = true;
                }
            }
            else
            {
                const auto lookup = _resident_pq_prepacked_pages->get_or_pack(page, pq_coord_scratch);
                page_scan.owner = lookup.page;
                page_scan.ids = page_scan.owner->ids.data();
                page_scan.codes = page_scan.owner->codes.data();
                hit = lookup.hit;
            }
            prepack_us += lookup_timer.elapsed();
            if (stats != nullptr)
            {
                stats->resident_pq_prepack_hits += hit;
                stats->resident_pq_prepack_misses += !hit;
            }
        }
        if (page_scan.codes != nullptr && _resident_pq_params.prepacked_cpu_prefetch)
            prefetch_resident_pq_page(page_scan.ids, page_scan.count, page_scan.codes, pages.chunks);
        const float elapsed = (float)setup_timer.elapsed();
        scan_us += elapsed;
        if (stats != nullptr && !live) stats->pbsp_startup_page_scan_us += elapsed;
        if (stats != nullptr && pending > 0) stats->pbsp_page_scan_while_io_us += elapsed;
        if (stats != nullptr && live)
        {
            stats->pbsp_page_scan_after_first_io_us += elapsed;
            if (pending > 0) stats->pbsp_page_scan_after_first_io_stall_us += elapsed;
        }
    };
    auto scan_page_chunk = [&](uint32_t branch, uint64_t chunk, bool live,
                               std::vector<Neighbor> *overlap_candidates = nullptr) {
        Timer chunk_timer;
        const double trace_begin = io_trace ? execution_timer.elapsed() : 0;
        const uint32_t admitted_before = io_trace ? stats->pbsp_page_scan_admitted : 0;
        const uint64_t offset = page_scan.offset;
        uint64_t size = std::min<uint64_t>(chunk, page_scan.count - offset);
        if (adjacency_proactive)
        {
            adjacency_opened.clear();
            size = adjacency_cursor.next((uint32_t)std::min<uint64_t>(size, _resident_pq_params.pbsp_page_scan_chunk), adjacency_scan_ids,
                                         io_trace ? &adjacency_opened : nullptr);
            if (io_trace)
                for (uint32_t owner : adjacency_opened)
                    stats->adjacency_events.push_back({owner, _resident_adjacency_cache->degree(_resident_adjacency_cache->find(owner)),
                        2, trace_begin, (double)execution_timer.elapsed()});
            if (!size) { page_scan.count = page_scan.offset; return; }
        }
        if (!size) return;
        if (stats != nullptr && offset == 0 && size > 0) ++stats->pbsp_page_scan_touched_pages;
        raw_page_ids_scanned += (uint32_t)size;
        std::vector<uint32_t> unique_ids;
        double dedup_elapsed = 0;
        if (_resident_pq_params.pbsp_page_scan_dedup)
        {
            Timer dedup_timer;
            unique_ids.reserve(size);
            auto &scan_seen = query_scratch->resident_page_scan_seen;
            for (uint64_t i = 0; i < size; ++i)
                if (scan_seen.insert(page_scan.ids[offset + i]).second)
                    unique_ids.push_back(page_scan.ids[offset + i]);
            dedup_elapsed = dedup_timer.elapsed();
            page_scan_dedup_us += dedup_elapsed;
            if (live) page_scan_live_dedup_us += dedup_elapsed;
            if (stats != nullptr)
            {
                const unsigned duplicates = (unsigned)(size - unique_ids.size());
                stats->pbsp_page_scan_duplicates += duplicates;
                if (live) stats->pbsp_page_scan_after_first_io_duplicates += duplicates;
                else stats->pbsp_page_scan_startup_duplicates += duplicates;
            }
        }
        const uint32_t *scan_ids = _resident_pq_params.pbsp_page_scan_dedup
                                       ? unique_ids.data()
                                       : adjacency_proactive ? adjacency_scan_ids.data() : page_scan.ids + offset;
        uint64_t scan_count = _resident_pq_params.pbsp_page_scan_dedup ? unique_ids.size() : size;
        if (!live && !compact_no_dedup_startup && page_scan.page_index < startup_page_count_for_measurement)
        {
            Timer origin_timer;
            for (uint64_t i = 0; i < scan_count; ++i)
                query_scratch->resident_startup_page_owner.emplace(scan_ids[i], page_scan.page_index);
            if (stats != nullptr)
            {
                stats->pbsp_startup_origin_us += (float)origin_timer.elapsed();
                stats->pbsp_startup_origin_entries += (unsigned)scan_count;
            }
        }
        if (scan_count == 0)
        {
            page_scan.offset += size;
            return;
        }
        const float frontier_boundary =
            live && _resident_pq_params.pbsp_page_scan_frontier_gate
                ? scheduler.unexpanded_frontier_boundary(effective_request_limit())
                : (std::numeric_limits<float>::max)();
        float page_inflight_pq_threshold = -(std::numeric_limits<float>::max)();
        if (live && page_io_credits && page_io_credit_inflight_gate)
            for (const auto &request : scheduler.requests)
                if (request.active && !request.ready && !request.shadow &&
                    !request.speculative && !request.page_overlap)
                {
                    const auto *node = scheduler.find(request.id);
                    if (node != nullptr)
                        page_inflight_pq_threshold = std::max(page_inflight_pq_threshold, node->distance);
                }
        Timer adc_timer;
        const auto &live_pool = scheduler.global_queue();
        const bool progressive_page = live && _resident_pq_params.pbsp_progressive_page_filter &&
                                      !_resident_pq_params.pbsp_page_scan_dedup && pages.chunks == 32 &&
                                      live_pool.size() == global_l;
        if (progressive_page)
        {
            auto &kept_ids = query_scratch->progressive_page_ids;
            kept_ids.assign(scan_ids, scan_ids + scan_count);
            float boundary = scheduler.l_admission_boundary().second;
            boundary = std::min(boundary, frontier_boundary);
            size_t kept = 0;
            if (pack_selected)
                kept = diskann::pq_dist_lookup_packed_range_progressive(
                    kept_ids.data(), scan_count, packed_pages.codes(), packed_pages.num_nodes(),
                    packed_pages.page_offsets[page_scan.page_index] + offset, pages.chunks,
                    pq_dists, boundary, dist_scratch, progressive_page_counts);
            else if (page_scan.codes != nullptr)
                kept = diskann::pq_dist_lookup_packed_range_progressive(
                    kept_ids.data(), scan_count, page_scan.codes, page_scan.count, offset,
                    pages.chunks, pq_dists, boundary, dist_scratch, progressive_page_counts);
            else
                kept = diskann::pq_dist_lookup_progressive(
                    kept_ids.data(), scan_count, this->data, pages.chunks, true, pq_dists,
                    boundary, dist_scratch, progressive_page_counts);
            scan_ids = kept_ids.data();
            scan_count = kept;
        }
        else if (_resident_pq_params.pbsp_page_scan_adc_batch > 0 && !pack_selected && page_scan.codes == nullptr)
            diskann::pq_dist_lookup_gather_tuned(
                scan_ids, scan_count, this->data, pages.chunks, pq_dists, dist_scratch,
                _resident_pq_params.pbsp_page_scan_prefetch, _resident_pq_params.pbsp_page_scan_adc_batch);
        else if (_resident_pq_params.pbsp_page_scan_dedup)
            diskann::pq_dist_lookup_gather(
                scan_ids, scan_count, this->data, pages.chunks, pq_dists, dist_scratch);
        else if (pack_selected)
            diskann::pq_dist_lookup_packed_range(
                packed_pages.codes(), packed_pages.num_nodes(),
                packed_pages.page_offsets[page_scan.page_index] + offset,
                size, pages.chunks, pq_dists, dist_scratch);
        else if (page_scan.codes != nullptr)
            diskann::pq_dist_lookup_packed_range(
                page_scan.codes, page_scan.count, offset, size, pages.chunks, pq_dists, dist_scratch);
        else
            diskann::pq_dist_lookup_gather(
                scan_ids, size, this->data, pages.chunks, pq_dists, dist_scratch);
        const float page_adc_us = (float)adc_timer.elapsed();
        adc_us += page_adc_us;
        if (live && stats != nullptr) stats->pbsp_page_scan_live_adc_us += page_adc_us;
        Timer select_timer;
        for (uint64_t i = 0; i < scan_count; ++i)
        {
            const Neighbor candidate(scan_ids[i], dist_scratch[i]);
            if (adjacency_proactive) adjacency_cursor.offer(candidate.id, candidate.distance);
            if (hybrid_mode) hybrid_cursor.offer(candidate.id, candidate.distance);
            scheduler.observe_shadow_candidate(candidate);
            note_shadow_phase(candidate.id);
            if (live)
            {
                // Snapshot immediately before this page insertion, so graph
                // feedback between scan chunks is never credited to the page.
                const bool gain_full = measure_page_gain && scheduler.global_queue().size() == global_l;
                const float gain_boundary = gain_full ? scheduler.l_admission_boundary().second : 0;
                const bool frontier_rejected =
                    _resident_pq_params.pbsp_page_scan_frontier_gate &&
                    candidate.distance >= frontier_boundary;
                if (frontier_rejected && stats != nullptr)
                    ++stats->pbsp_page_scan_frontier_rejected;
                set_eviction_trace_context(ResidentPBSP::SOURCE_PAGE_SCAN, UINT32_MAX);
                if (scheduler.admit_page_candidate(0, candidate, frontier_boundary))
                {
                    if (nav_gain_stop) nav_batch_gain.note_admission(page_scan.page_index);
                    if (candidate_feedback_width &&
                        candidate_in_top_initial_width(candidate.id))
                        note_candidate_width_improvement(true);
                    if (page_io_credits &&
                        (!page_io_credit_inflight_gate ||
                         candidate.distance < page_inflight_pq_threshold))
                        page_io_credit_values = 1;
                    if (measure_page_gain)
                    {
                        page_gain_new_ids.push_back(candidate.id);
                        if (gain_full)
                        {
                            const double after = scheduler.l_admission_boundary().second;
                            current_page_relative_gain += std::max(0.0, (double)gain_boundary - after) /
                                std::max(1e-12, std::abs((double)gain_boundary));
                        }
                    }
                    if (io_trace) trace_admission(candidate.id, UINT32_MAX, execution_timer.elapsed());
                    visited.insert(candidate.id);
                    record_seed_lineage(candidate.id);
                    if (stats != nullptr) ++stats->pbsp_page_scan_admitted;
                    if (stats != nullptr && _resident_pq_params.pbsp_page_scan_frontier_gate)
                        ++stats->pbsp_page_scan_frontier_admitted;
                }
            }
            else if (!compact_no_dedup_startup)
            {
                if (compact_startup) scheduler.stage_page_candidate(branch, candidate);
                else scheduler.add_page_candidate(branch, candidate);
            }
            const bool retained_seed = retain_seed(candidate);
            if (page_io_credits && !page_io_credit_inflight_gate && !live && retained_seed)
                page_io_credit_values = 1;
            if (overlap_candidates != nullptr) overlap_candidates->push_back(candidate);
        }
        if (!live && stats != nullptr) stats->pbsp_startup_select_us += (float)select_timer.elapsed();
        scanned += (uint32_t)scan_count;
        page_scan.offset += size;
        if (live) record_pool_occupancy();
        const float elapsed = (float)chunk_timer.elapsed();
        scan_us += elapsed;
        if (stats != nullptr && !live) stats->pbsp_startup_page_scan_us += elapsed;
        if (stats != nullptr && pending > 0) stats->pbsp_page_scan_while_io_us += elapsed;
        if (stats != nullptr && live)
        {
            stats->pbsp_page_scan_after_first_io_us += elapsed;
            if (pending > 0) stats->pbsp_page_scan_after_first_io_stall_us += elapsed;
        }
        if (live && stats != nullptr)
        {
            ++stats->pbsp_page_scan_chunks;
            stats->pbsp_page_scan_idle_chunks += pending == 0;
        }
        if (io_trace)
            stats->pbsp_page_chunk_trace.push_back({page_scan.page_index,
                selected_pages[page_scan.page_index], offset, size,
                stats->pbsp_page_scan_admitted - admitted_before, live,
                trace_begin, (double)execution_timer.elapsed()});
    };
    const uint32_t startup_pages = io_priority_page_scan
                                       ? std::min<uint32_t>(
                                             _resident_pq_params.pbsp_page_scan_startup_pages,
                                             (uint32_t)selected_pages.size())
                                       : (uint32_t)selected_pages.size();
    for (uint32_t page_index = 0; page_index < startup_pages; ++page_index)
    {
        Timer page_timer;
        const float prior_page_kth =
            best.size() == keep ? best.front().distance : (std::numeric_limits<float>::max)();
        const uint32_t branch = candidate_union_single || single_protected_branch
                                    ? (page_index < 4 ? 0u : 1u)
                                    : (single_pool_async ? 0u
                                                          : (double_branch_async ? (page_index < 4 ? 0u : 1u)
                                                                                 : page_index));
        begin_page_scan(page_index, false);
        std::vector<Neighbor> page_overlap_best;
        if (page_scan_per_page) page_overlap_best.reserve(page_scan.count);
        while (page_scan.offset < page_scan.count)
            scan_page_chunk(branch, defaults::MAX_GRAPH_DEGREE, false,
                            page_scan_per_page ? &page_overlap_best : nullptr);
        ++completed_scan_pages;
        completed_page_id_slots += (uint32_t)page_scan.count;
        if (stats != nullptr && _resident_pq_params.picp_capture_reads)
            stats->picp_page_thresholds.push_back(best.front().distance);
        const bool branch_scan_done = !branch_mode || page_index == 3 ||
                                      page_index + 1 == selected_pages.size();
        if (page_io_credit_values > 0) grant_page_io_credit();
        if (!single_pool_async && (!feedback_pipeline || branch_scan_done))
        {
            if (feedback_pipeline) scheduler.finish_staged_page(branch);
            else scheduler.finish_page(branch);
        }
        if (page_scan_per_page)
        {
            scheduler.finish_staged_page(0);
            std::sort(page_overlap_best.begin(), page_overlap_best.end());
            if (dynamic_page_overlap)
            {
                std::vector<Neighbor> admitted;
                admitted.reserve(page_overlap_best.size());
                for (const auto &candidate : page_overlap_best)
                {
                    if (candidate.distance <= prior_page_kth)
                        admitted.push_back(candidate);
                    else if (prior_page_kth != (std::numeric_limits<float>::max)())
                        break;
                }
                if (stats != nullptr)
                {
                    stats->pbsp_page_overlap_admitted += (unsigned)admitted.size();
                    stats->pbsp_page_overlap_dynamic_pages += !admitted.empty();
                }
                submit_page_overlap_prefetch(admitted);
            }
            else
                submit_page_overlap_prefetch(page_overlap_best);
        }
        else if (page_scan_pipeline &&
                 ((io_priority_page_scan && page_index + 1 == startup_pages) ||
                  (!io_priority_page_scan && page_index == 0)))
        {
            Timer finalize_timer;
            if (!compact_no_dedup_startup) scheduler.finish_staged_page(0);
            if (stats != nullptr)
                stats->pbsp_page_scan_startup_pages = io_priority_page_scan ? startup_pages : 1;
            if (io_priority_page_scan)
            {
                // Start the real single pool now, not after the remaining page
                // scans. The heap tracks page-only top-keep for diagnostics;
                // subsequent chunks update the live global L incrementally.
                if (compact_no_dedup_startup)
                {
                    scheduler.activate_compact_page_seeds(best, query_scratch->resident_page_best);
                    if (stats != nullptr) stats->pbsp_no_dedup_compact_startup = 1;
                }
                else scheduler.activate_seeds(best);
                complete_page_anchors(selected_pages[page_index]);
                if (page_io_credits) scheduler.set_width(0, normal_request_budget);
                trace_seed_admissions();
                capture_transition();
                for (const auto &seed : best)
                {
                    visited.insert(seed.id);
                    record_seed_lineage(seed.id);
                    if (progressive_navigation) pbsp_initial_ids.push_back(seed.id);
                }
                raw_page_ids_at_first_batch = raw_page_ids_scanned;
                completed_pages_at_first_batch = completed_scan_pages;
                completed_slots_at_first_batch = completed_page_id_slots;
                unique_page_ids_at_first_batch = scanned;
                first_page_batch_baseline_set = true;
                const uint32_t before = num_ios;
                if (stats != nullptr) stats->pbsp_startup_finalize_us += (float)finalize_timer.elapsed();
                Timer plan_timer;
                submit(0);
                if (stats != nullptr)
                {
                    stats->pbsp_startup_plan_us += (float)plan_timer.elapsed();
                    stats->pbsp_first_submit_enter_us = (float)execution_timer.elapsed();
                    stats->pbsp_first_submit_query_us = (float)query_timer.elapsed();
                }
                flush_submissions(true);
                if (stats != nullptr) stats->pbsp_first_submit_return_us = (float)execution_timer.elapsed();
                if (stats != nullptr) stats->pbsp_page_scan_startup_ios = num_ios - before;
                update_io_occupancy_time();
                page_scan_active = selected_pages.size() > startup_pages;
                update_io_occupancy_time();
            }
            else
            {
                // Legacy pipeline: a small startup batch, then all resident pages.
                if (picp_enabled && _resident_pq_params.picp_normal_io_first)
                {
                    submit(0, _resident_pq_params.pbsp_page_scan_pipeline_width);
                    flush_submissions(true);
                    lookup_predictions();
                }
                if (picp_enabled) submit_predictions(prediction_threshold(1));
                if (!picp_enabled || !_resident_pq_params.picp_normal_io_first)
                {
                    submit(0, _resident_pq_params.pbsp_page_scan_pipeline_width);
                    flush_submissions(true);
                }
            }
        }
        else if (page_scan_pipeline && picp_enabled && _resident_pq_params.picp_adc_gate == "progressive")
            submit_predictions(prediction_threshold(page_index + 1));
        const double page_us = page_timer.elapsed();
        if (stats != nullptr && separate_rings && ring_pending[1 - branch] > 0)
        {
            if (branch == 0) stats->pbsp_main_work_with_aux_pending_us += (float)page_us;
            else stats->pbsp_aux_work_with_main_pending_us += (float)page_us;
        }
        // No wait on a full request budget: finish scanning the other pages.
        if (_resident_pq_params.pbsp_startup_overlap && !single_pool_async &&
            (!feedback_pipeline || branch_scan_done))
        {
            submit(branch);
            flush_submissions(); // one full-page startup batch, not representative I/O
        }
    }
    if (staged_page_scan.enabled && completed_scan_pages == staged_page_scan.first_pages)
    {
        first_half_end_us = execution_timer.elapsed();
        if (stats != nullptr)
        {
            stats->pbsp_two_stage_half_end_us = (float)first_half_end_us;
            stats->pbsp_two_stage_half_rho = (float)candidate_rho();
        }
    }
    uint32_t next_scan_page = startup_pages;
    auto install_page_rotation = [&](uint32_t begin) {
        if (!round_robin_scan) return;
        std::vector<uint64_t> sizes;
        sizes.reserve(selected_pages.size() - begin);
        for (size_t i = begin; i < selected_pages.size(); ++i)
            sizes.push_back(pages.page_size(selected_pages[i]));
        page_rotation.reset(begin, sizes);
        rotation_cursors.clear();
        rotation_cursors.resize(sizes.size());
        next_scan_page = page_rotation.empty() ? (uint32_t)selected_pages.size() : page_rotation.page_index();
    };
    if (round_robin_scan)
    {
        rotation_completed_page_ids.assign(selected_pages.begin(), selected_pages.begin() + startup_pages);
        install_page_rotation(startup_pages);
    }
    auto submit_post_scan_prefetch_batch = [&]() {
        if (lookahead_prefetch)
        {
            if (first_io_error || page_scan_active || scheduler.finished() ||
                lookahead_refill_generation == normal_nodes_consumed ||
                post_scan_reads.size() == stall_prefetch_pool_capacity) return;
            const uint32_t occupied = post_scan_pending + shadow_pool->retired_pending;
            if (occupied >= post_scan_width) return;
            const uint32_t available = std::min(shadow_pool->available(), post_scan_width - occupied);
            uint32_t ordinal = 0, added = 0;
            const auto &pool = scheduler.global_queue();
            for (size_t rank = 0; rank < pool.size(); ++rank)
            {
                const auto &candidate = pool[rank];
                const auto *node = scheduler.find(candidate.id);
                if (node->phase != ResidentPBSP::Phase::DISCOVERED) continue;
                if (ordinal++ < prefetch_ahead.ahead) continue;
                bool already_prefetched = false;
                for (const auto &entry : post_scan_reads)
                    already_prefetched |= entry.read.id == candidate.id;
                if (already_prefetched) continue;
                PostScanRead entry;
                entry.read.id = candidate.id;
                entry.ordinal = ordinal - 1;
                post_scan_reads.push_back(entry);
                ++added;
                if (added == available || post_scan_reads.size() == stall_prefetch_pool_capacity) break;
            }
            if (stats != nullptr) stats->pbsp_post_scan_prefetch_eligible += added;
        }
        if (first_io_error || post_scan_next == post_scan_reads.size()) return;
        const uint32_t occupied = post_scan_pending + shadow_pool->retired_pending;
        if (post_scan_width > 0 && occupied >= post_scan_width) return;
        uint32_t available = post_scan_width > 0
            ? std::min(shadow_pool->available(), post_scan_width - occupied)
            : shadow_pool->available();
        if (burst_demand_only)
            available = std::min(available, io_limit > num_ios ? io_limit - num_ios : 0u);
        std::vector<AlignedRead> prefetch_reads;
        std::vector<uint64_t> prefetch_tags;
        prefetch_reads.reserve(std::min<uint32_t>(
            available, (uint32_t)post_scan_reads.size() - post_scan_next));
        prefetch_tags.reserve(prefetch_reads.capacity());
        while (post_scan_next < post_scan_reads.size() && prefetch_reads.size() < available)
        {
            const uint32_t i = post_scan_next++;
            auto &entry = post_scan_reads[i];
            const uint32_t id = entry.read.id;
            const auto *node = scheduler.find(id);
            if (node == nullptr || node->phase != ResidentPBSP::Phase::DISCOVERED || !node->admitted)
            {
                if (stats != nullptr) ++stats->pbsp_post_scan_prefetch_queued_skips;
                continue;
            }
            entry.read.begin(id);
            entry.buffer_slot = shadow_pool->acquire(i);
            prefetch_reads.emplace_back(get_node_sector(id) * defaults::SECTOR_LEN,
                                       stride, shadow_pool->buffer(entry.buffer_slot));
            prefetch_tags.push_back(entry.buffer_slot);
            if (stats != nullptr && post_scan_prefetch_trace)
                stats->pbsp_post_scan_prefetch_ids.push_back(id);
        }
        const uint32_t count = (uint32_t)prefetch_reads.size();
        if (count == 0) return;
        account_inflight();
        const double now = execution_timer.elapsed();
        const uint64_t cpu_ns = lookahead_prefetch ? thread_cpu_time_ns() : 0;
        async_reader->submit_tagged_reads(prefetch_reads, prefetch_tags, shadow_context);
        for (const auto slot : prefetch_tags)
        {
            auto &entry = post_scan_reads[shadow_pool->request((uint32_t)slot)];
            entry.read.submitted_us = now;
            entry.submit_cpu_ns = cpu_ns;
            entry.submit_normal_consumed = normal_nodes_consumed;
            if (lookahead_prefetch && post_scan_prefetch_trace)
            {
                entry.trace_index = (uint32_t)stats->pbsp_prefetch_trace.size();
                PBSPPrefetchTrace trace;
                trace.id = entry.read.id;
                trace.ordinal = entry.ordinal;
                trace.submit_us = now;
                trace.submit_normal_consumed = normal_nodes_consumed;
                stats->pbsp_prefetch_trace.push_back(trace);
            }
            shadow_pool->submitted(entry.buffer_slot);
        }
        if (lookahead_prefetch) lookahead_refill_generation = normal_nodes_consumed;
        post_scan_submitted += count;
        post_scan_pending += count;
        num_ios += count;
        if (stats != nullptr)
        {
            stats->pbsp_post_scan_prefetch_ios += count;
            ++stats->pbsp_post_scan_prefetch_batches;
            if (stats->pbsp_post_scan_prefetch_submit_us == 0)
                stats->pbsp_post_scan_prefetch_submit_us = (float)now;
            stats->pbsp_post_scan_prefetch_inflight_peak =
                std::max(stats->pbsp_post_scan_prefetch_inflight_peak, shadow_pool->pending);
            stats->n_ios += count;
            stats->n_graph_ios += count;
            stats->n_4k += count;
            stats->read_size += (unsigned)(count * stride);
            stats->graph_read_size += (unsigned)(count * stride);
            stats->pbsp_max_inflight_requests =
                std::max(stats->pbsp_max_inflight_requests, pending + shadow_pool->pending);
        }
    };
    auto submit_post_scan_prefetch = [&]() {
        if (!post_scan_prefetch || first_io_error) return;
        flush_submissions();
        if (lookahead_prefetch)
        {
            post_scan_reads.reserve(stall_prefetch_pool_capacity);
            post_scan_ready.reserve(stall_prefetch_pool_capacity);
            if (post_scan_prefetch_trace)
                for (size_t rank = 0; rank < scheduler.global_queue().size(); ++rank)
                    stats->pbsp_post_scan_prefetch_snapshot_ids.push_back(scheduler.global_queue()[rank].id);
            if (stats != nullptr)
                stats->pbsp_post_scan_prefetch_window = scheduler.l_unsubmitted_count();
            // Fill current normal demand first; the remaining frontier supplies
            // future reads. No speculative ID is marked ISSUED in the scheduler.
            submit(0);
            flush_submissions();
            submit_post_scan_prefetch_batch();
            return;
        }
        std::vector<Neighbor> candidates;
        scheduler.post_scan_prefetch_candidates(
            request_limit, candidates, post_scan_stall_prefetch ? stall_prefetch_pool_capacity :
                                       burst_demand_only ? burst_request_limit - request_limit : 0);
        const auto &pool = scheduler.global_queue();
        const bool top_l_prefetch = burst_demand_only || post_scan_stall_prefetch;
        const size_t begin = top_l_prefetch ? 0 : std::min<size_t>(pool.size(), size_t(2) * request_limit);
        const size_t end = top_l_prefetch ? candidates.size() :
                          std::min<size_t>(pool.size(), size_t(2) * request_limit + global_l / 2);
        const uint32_t count = std::min<uint32_t>(
            (uint32_t)candidates.size(), shadow_pool->available());
        if (stats != nullptr)
        {
            stats->pbsp_post_scan_prefetch_window = (unsigned)(end - begin);
            stats->pbsp_post_scan_prefetch_eligible = (unsigned)candidates.size();
            stats->pbsp_post_scan_prefetch_capacity_skips = (unsigned)candidates.size() - count;
            if (post_scan_prefetch_trace)
                for (size_t i = 0; i < pool.size(); ++i)
                    stats->pbsp_post_scan_prefetch_snapshot_ids.push_back(pool[i].id);
        }
        post_scan_reads.resize(count);
        post_scan_ready.reserve(count);
        for (uint32_t i = 0; i < count; ++i) post_scan_reads[i].read.id = candidates[i].id;
        if (!post_scan_stall_prefetch) submit_post_scan_prefetch_batch();
    };
    auto finish_page_scan = [&]() {
        update_io_occupancy_time();
        page_scan_active = false;
        update_io_occupancy_time();
        if (io_priority_page_scan && stats != nullptr)
        {
            stats->pbsp_page_scan_completion_ids.clear();
            stats->pbsp_page_scan_completion_ids.reserve(scheduler.global_queue().size());
            for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
                stats->pbsp_page_scan_completion_ids.push_back(scheduler.global_queue()[i].id);
        }
        if (io_priority_page_scan && stats != nullptr)
        {
            stats->pbsp_page_scan_end_us = (float)execution_timer.elapsed();
            stats->pbsp_first_cqe_before_page_scan_end =
                stats->pbsp_first_page_scan_cqe_us > 0 &&
                stats->pbsp_first_page_scan_cqe_us <= stats->pbsp_page_scan_end_us;
        }
        if (dynamic_width && !candidate_feedback_width && !dynamic_width_expanded)
        {
            const double rho = candidate_rho();
            change_dynamic_width(request_limit);
            dynamic_width_expanded = true;
            if (stats != nullptr)
            {
                ++stats->pbsp_dynamic_width_expand_events;
                stats->pbsp_dynamic_width_expand_us = execution_timer.elapsed();
                stats->pbsp_dynamic_width_expand_rho = rho;
            }
            check_dynamic_width_rho();
        }
        // A progressive batch completion is not the end of all possible scans.
        // Keep the page-only top-L as a heap for later retain_seed() calls.
        if (progressive_navigation) return;
        std::sort(best.begin(), best.end());
        for (const auto &seed : best)
        {
            visited.insert(seed.id);
            record_seed_lineage(seed.id);
            pbsp_initial_ids.push_back(seed.id);
        }
        submit_post_scan_prefetch();
        if (io_trace)
        {
            for (uint32_t i = 0; i < scheduler.global_queue().size(); ++i)
                trace_snapshot_ranks.emplace(scheduler.global_queue()[i].id, i);
            for (auto &entry : stats->pbsp_io_trace) entry.snapshot_rank = trace_rank(entry.id);
        }
        if (post_scan_burst && burst_request_limit > request_limit)
        {
            flush_submissions();
            burst_active = true;
            normal_request_budget = burst_request_limit;
            scheduler.set_width(0, burst_request_limit);
            if (stats != nullptr)
            {
                stats->pbsp_post_scan_burst_activated = 1;
                stats->pbsp_post_scan_burst_limit = burst_request_limit;
                stats->pbsp_post_scan_burst_decay_ratio = burst_decay_ratio;
                stats->pbsp_post_scan_burst_pending_at_start = pending;
                stats->pbsp_post_scan_burst_start_us = (float)execution_timer.elapsed();
            }
            check_post_scan_burst();
            if (burst_active)
            {
                submit(0);
                flush_submissions();
                check_post_scan_burst();
            }
        }
    };
    if (!io_priority_page_scan && candidate_union_single)
    {
        scheduler.finish_staged_page(0);
        scheduler.finish_staged_page(1);
    }
    else if (!io_priority_page_scan && single_pool_async)
    {
        if (compact_startup) scheduler.finish_staged_page(0);
        else scheduler.finish_page(0);
    }
    if (!io_priority_page_scan)
    {
        std::sort(best.begin(), best.end());
        scheduler.activate_seeds(best);
        trace_seed_admissions();
        capture_transition();
    }
    if (!io_priority_page_scan || !page_scan_active) finish_page_scan();
    if (candidate_union_single)
    {
        scheduler.promote_local_candidates_to_global();
        if (stats != nullptr)
            stats->pbsp_candidate_union_nodes = (unsigned)scheduler.global_queue().size();
        scheduler.take_single_pool(maximum_width);
        capture_transition();
    }
    auto process_ready_prefetch = [&]() {
        if (query_scratch->pbsp_ready_prefetch.empty()) return false;
        const bool search_io_pending = normal_active > 0;
        Timer process_timer;
        while (!query_scratch->pbsp_ready_prefetch.empty())
        {
            const auto ready = query_scratch->pbsp_ready_prefetch.back();
            query_scratch->pbsp_ready_prefetch.pop_back();
            process_completion({ready.first, ready.second}, false);
        }
        if (stats != nullptr)
        {
            const float elapsed = (float)process_timer.elapsed();
            stats->pbsp_lookahead_process_us += elapsed;
            if (search_io_pending)
                stats->pbsp_lookahead_process_with_io_pending_us += elapsed;
        }
        return true;
    };
    auto consume_evicted_in_stall = [&]() {
        if (evicted_ready.empty()) return false;
        // One node per idle quantum; poll normal CQEs again before the next.
        // No cancellation, re-submission, or early buffer reuse.
        const auto ready = evicted_ready.back();
        evicted_ready.pop_back();
        assert(scheduler.requests[ready.first].ready);
        const bool pool_pending = scheduler.candidate_inflight() > 0;
        Timer consume_timer;
        process_completion({ready.first, ready.second}, false);
        if (stats != nullptr)
        {
            const float elapsed = (float)consume_timer.elapsed();
            ++stats->pbsp_evicted_consumed;
            stats->pbsp_evicted_consume_us += elapsed;
            stats->pbsp_evicted_consumed_with_pool_io += pool_pending;
            if (pool_pending) stats->pbsp_evicted_consume_with_pool_io_us += elapsed;
        }
        return true;
    };
    auto consume_shadow_in_stall = [&]() {
        if (shadow_ready.empty()) return false;
        Timer consume_timer;
        if (shadow_strict_stall && shadow_two_stage)
        {
            if (_resident_pq_params.pbsp_stall_ready_quantum)
                for (const auto &ready : shadow_ready)
                    if (!scheduler.requests[ready.first].exact_scored)
                    {
                        score_graph_request(ready.first);
                        if (stats != nullptr) ++stats->pbsp_stall_ready_score_quanta;
                        return true;
                    }
            for (const auto &ready : shadow_ready)
                if (!scheduler.requests[ready.first].exact_scored)
                    score_graph_request(ready.first);
        }
        const auto best_ready = shadow_ready.begin() + scheduler.best_ready_shadow(shadow_ready, shadow_two_stage);
        const auto ready = *best_ready;
        assert(scheduler.requests[ready.first].active);
        assert(scheduler.requests[ready.first].ready);
        if (shadow_two_stage && shadow_expanded >= shadow_expand_budget &&
            !scheduler.requests[ready.first].shadow_expand_started)
        {
            shadow_ready.erase(best_ready);
            drop_shadow_completion(ready.first, true);
            update_io_occupancy_time();
            return true;
        }
        if (stats != nullptr)
            stats->pbsp_shadow_ready_wait_us +=
                execution_timer.elapsed() - scheduler.requests[ready.first].ready_us;
        process_completion({ready.first, ready.second}, false);
        const bool finished = !scheduler.requests[ready.first].active;
        if (finished) shadow_ready.erase(best_ready);
        const double elapsed = consume_timer.elapsed();
        shadow_pool->consume_ewma_us = shadow_pool->consume_ewma_us == 0
            ? elapsed : 0.875 * shadow_pool->consume_ewma_us + 0.125 * elapsed;
        if (stats != nullptr)
        {
            stats->pbsp_shadow_consumed_in_stall += finished;
            stats->pbsp_shadow_consume_us += elapsed;
            if (stall_neighbor_chunk > 0)
            {
                stats->pbsp_stall_neighbor_us += elapsed;
                stats->pbsp_stall_neighbor_max_us = std::max(stats->pbsp_stall_neighbor_max_us, elapsed);
            }
        }
        return true;
    };
    auto consume_post_scan_in_stall = [&]() {
        PostScanRead *entry = nullptr;
        // Normal scheduling still owns DISCOVERED candidates. Optional work
        // retains that state until fully expanded, or until normal demand.
        // Fixed PQ distances preserve snapshot order among these candidates;
        // a single bounded scan gives their current L priority.
        for (auto &candidate : post_scan_reads)
        {
            if (candidate.buffer_slot == UINT32_MAX || candidate.read.used || !candidate.read.ready) continue;
            if (post_scan_stall_score_only && candidate.exact_scored) continue;
            const auto &node = scheduler.node(candidate.read.id);
            if (node.admitted && node.phase == ResidentPBSP::Phase::DISCOVERED)
            {
                entry = &candidate;
                break;
            }
        }
        if (entry == nullptr) return false;
        const uint32_t id = entry->read.id;
        char *node_disk_buf = offset_to_node(shadow_pool->buffer(entry->buffer_slot), id);
        if (!entry->exact_scored)
        {
            Timer score_timer;
            memcpy(data_buf, offset_to_node_coords(node_disk_buf), _disk_bytes_per_point);
            entry->exact_distance = _dist_cmp->compare(aligned_query_T, data_buf, (uint32_t)_aligned_dim);
            entry->exact_scored = true;
            scheduler.record_exact_distance(id, entry->exact_distance);
            full_retset.push_back(Neighbor(id, entry->exact_distance));
            if (stats != nullptr)
            {
                stats->sector_decode_us += (float)score_timer.elapsed();
                ++stats->pbsp_stall_ready_score_quanta;
                ++stats->pbsp_post_scan_stall_scored;
                stats->pbsp_post_scan_stall_score_only += post_scan_stall_score_only;
            }
            return true;
        }
        Timer graph_timer;
        const uint64_t chunk_start_ns = stats != nullptr && _resident_pq_params.picp_capture_reads
                                           ? monotonic_time_ns() : 0;
        const uint32_t *nhood = offset_to_node_nhood(node_disk_buf);
        const uint32_t full_degree = *nhood;
        const uint32_t begin = entry->neighbor_offset;
        const uint32_t degree = std::min(stall_neighbor_chunk, full_degree - begin);
        const uint32_t *neighbors = nhood + 1 + begin;
        auto &new_ids = query_scratch->graph_unvisited_ids;
        new_ids.clear();
        uint32_t known_count = 0;
        for (uint32_t i = 0; i < degree; ++i)
            if (visited.insert(neighbors[i]).second) new_ids.push_back(neighbors[i]);
            else known_ids[known_count++] = neighbors[i];
        Timer adc_timer;
        if (!new_ids.empty()) compute_dists(new_ids.data(), new_ids.size(), dist_scratch);
        const float graph_adc_us = (float)adc_timer.elapsed();
        scheduler.add_graph_candidates(id, new_ids.data(), dist_scratch, (uint32_t)new_ids.size());
        scheduler.propagate_known_neighbors(id, known_ids.data(), known_count);
        if (lineage_enabled)
            for (const auto child : new_ids) record_child_lineage(id, child);
        entry->neighbor_offset += degree;
        // One feedback generation per committed quantum lets newly admitted
        // normal candidates submit before the next optional quantum.
        scheduler.note_shadow_feedback();
        const bool finished = entry->neighbor_offset == full_degree;
        entry->resume_pending = !finished;
        const double elapsed = graph_timer.elapsed();
        if (stats != nullptr)
        {
            stats->graph_neighbor_ids += degree;
            stats->graph_visited_skips += degree - (unsigned)new_ids.size();
            stats->graph_pq_saved += degree - (unsigned)new_ids.size();
            stats->graph_pq_dists += (unsigned)new_ids.size();
            stats->n_edges_pruned += degree - (unsigned)new_ids.size();
            stats->distance_compute_us += graph_adc_us;
            stats->graph_traversal_us += (float)elapsed;
            stats->queue_update_us += (float)elapsed - graph_adc_us;
            stats->n_nodes_expanded += finished;
            ++stats->pbsp_stall_neighbor_quanta;
            stats->pbsp_stall_neighbor_ids += degree;
            stats->pbsp_stall_neighbor_resumes += begin > 0;
            stats->pbsp_stall_neighbor_completed += finished;
            stats->pbsp_stall_neighbor_us += elapsed;
            stats->pbsp_stall_neighbor_max_us = std::max(stats->pbsp_stall_neighbor_max_us, elapsed);
            if (chunk_start_ns)
            {
                uint64_t ready_tag;
                const bool normal_ready_now = async_reader->peek_read_tags(ctx, &ready_tag, 1) > 0;
                stats->pbsp_stall_neighbor_trace.push_back(
                    {id, begin, entry->neighbor_offset, full_degree,
                     chunk_start_ns - execution_profile.io.query_start_ns,
                     monotonic_time_ns() - execution_profile.io.query_start_ns, normal_ready_now});
            }
        }
        if (finished)
        {
            scheduler.complete_stall_prefetch(id);
            entry->read.mark_processed();
            shadow_pool->release(entry->buffer_slot);
            entry->buffer_slot = UINT32_MAX;
            if (stats != nullptr)
            {
                ++stats->pbsp_post_scan_stall_completed;
                ++stats->pbsp_post_scan_prefetch_consumed;
                if (post_scan_prefetch_trace)
                    stats->pbsp_post_scan_prefetch_consumed_ids.push_back(id);
            }
        }
        return true;
    };
    auto consume_normal_after_issue = [&]() {
        if (normal_ready.empty()) return false;
        while (!normal_ready.empty())
        {
            const auto ready = normal_ready.back();
            normal_ready.pop_back();
            assert(scheduler.requests[ready.first].active);
            assert(scheduler.requests[ready.first].ready);
            process_completion({ready.first, ready.second}, false);
            if (stats != nullptr) ++stats->pbsp_normal_io_deferred_consumed;
        }
        return true;
    };
    auto consume_priority_ready_one = [&]() {
        const size_t best = scheduler.best_ready_normal(priority_ready, ready_pq_fast);
        const auto ready = priority_ready[best];
        if (ready_pq_fast)
        {
            priority_ready[best] = priority_ready.back();
            priority_ready.pop_back();
        }
        else priority_ready.erase(priority_ready.begin() + best);
        const float parent_distance = scheduler.node(scheduler.requests[ready.first].id).distance;
        if (explicit_ready_order) ready_order_trigger = scheduler.requests[ready.first].id;
        if (stats != nullptr)
        {
            ++stats->pbsp_ready_pq_consumed;
            stats->pbsp_ready_pq_evicted_consumed += !scheduler.node(scheduler.requests[ready.first].id).admitted;
            stats->pbsp_ready_pq_wait_us +=
                (float)(execution_timer.elapsed() - scheduler.requests[ready.first].ready_us);
        }
        process_completion({ready.first,ready.second},false);
        return parent_distance;
    };
    auto consume_priority_ready = [&]() {
        if (priority_ready.empty()) return false;
        const uint32_t quantum = ready_pq_fast ? _resident_pq_params.pbsp_cq_batch : 1;
        uint32_t consumed = 0;
        while (!priority_ready.empty() && consumed < quantum)
        {
            const float parent_distance = consume_priority_ready_one();
            // Plan feedback once; batch nonurgent submissions within this quantum.
            settle();
            if (submit(0))
            {
                const bool urgent = !batch_candidates.empty() && batch_candidates.front().distance < parent_distance;
                if (!ready_pq_fast || urgent) flush_submissions();
                if (ready_pq_fast && urgent && stats != nullptr) ++stats->pbsp_ready_fast_urgent_flushes;
                if (stats != nullptr) ++stats->pbsp_ready_pq_refill_events;
            }
            check_post_scan_burst();
            ++consumed;
        }
        if (ready_pq_fast)
        {
            flush_submissions();
            check_post_scan_burst();
            ready_schedule_done = true;
            if (stats != nullptr) ++stats->pbsp_ready_fast_schedule_turns;
        }
        return true;
    };
    auto explicit_ready_turn = [&]() {
        if (priority_ready.empty()) return false;
        ++ready_order_turn;
        if (stats != nullptr)
        {
            ++stats->pbsp_ready_order_turns;
            stats->pbsp_ready_order_frontier_empty += scheduler.frontier_exhausted();
        }
        if (io_trace)
            ready_order_trigger = scheduler.requests[
                priority_ready[scheduler.best_ready_normal(priority_ready, true)].first].id;
        if (refill_before_consume)
        {
            ready_order_stage = 1;
            // Reserve a feedback slot in the budget that will exist after
            // consumption, including the gradual window's impending shrink.
            const uint32_t limit = ready_feedback_reserve && physical_decay.active
                                       ? physical_decay.limit_after_consume() : normal_request_budget;
            const uint32_t occupied = normal_pending() + reserved_count();
            const uint32_t room = limit > occupied ? limit - occupied : 0;
            const uint32_t allowance = room > ready_feedback_reserve ? room - ready_feedback_reserve : 0;
            const auto &branch = scheduler.branches()[0];
            const bool gated = branch.batches > 0 &&
                               branch.feedback_generation == branch.last_submission_generation;
            const uint32_t before = num_ios;
            if (allowance && submit(0, allowance) && stats != nullptr)
            {
                stats->pbsp_ready_order_prefill_nodes += (unsigned)batch_candidates.size();
                stats->pbsp_ready_order_gate_bypass_nodes += gated ? (unsigned)batch_candidates.size() : 0;
            }
            if (stats != nullptr && room && !allowance && !scheduler.frontier_exhausted())
                ++stats->pbsp_ready_order_reserve_blocks;
            flush_submissions();
            check_post_scan_burst();
            if (stats != nullptr) stats->pbsp_ready_order_prefill_ios += num_ios - before;
        }
        consume_priority_ready_one();
        settle();
        ready_order_stage = 2;
        if (stats != nullptr && !scheduler.frontier_exhausted() &&
            normal_pending() + reserved_count() >= normal_request_budget)
            ++stats->pbsp_ready_order_feedback_blocked;
        const uint32_t before = num_ios;
        if (submit(0) && stats != nullptr)
        {
            stats->pbsp_ready_order_feedback_nodes += (unsigned)batch_candidates.size();
            ++stats->pbsp_ready_pq_refill_events;
        }
        // Current-L priority decides admission; no parent-distance flush gate.
        flush_submissions();
        check_post_scan_burst();
        if (stats != nullptr)
        {
            stats->pbsp_ready_order_feedback_ios += num_ios - before;
            ++stats->pbsp_ready_fast_schedule_turns;
        }
        ready_order_stage = 0;
        ready_order_trigger = UINT32_MAX;
        ready_schedule_done = true;
        return true;
    };
    auto harvest = [&](bool block) {
        Timer wait_timer;
        uint32_t total = 0;
        while (!page_overlap_ready.empty())
        {
            LinuxAlignedFileReader::Completion ready;
            ready.tag = page_overlap_ready.back();
            ready.bytes = stride;
            page_overlap_ready.pop_back();
            process_completion(ready, false);
            ++total;
        }
        while (!picp_ready.empty())
        {
            LinuxAlignedFileReader::Completion ready;
            ready.tag = picp_ready.back();
            ready.bytes = stride;
            picp_ready.pop_back();
            process_completion(ready, false);
            ++total;
        }
        auto harvest_context = [&](IOContext context, bool wait, uint32_t ring) {
            update_io_stall_phase();
            const uint32_t observed_ready = io_trace ? trace_ready(context) : 0;
            const bool prioritize = main_priority && scheduler.active(0) && scheduler.active(1);
            const uint32_t limit = ready_pq_order && !page_scan_active
                                       ? scheduler_request_slots
                                       : diskann::resident_pbsp_harvest_limit(
                                             prioritize, ring, _resident_pq_params.pbsp_cq_batch);
            uint32_t count = limit == 1
                                       ? (async_reader->poll_read(context, completed[0], wait) ? 1u : 0u)
                                       : async_reader->poll_reads(context, completed.data(),
                                                                   limit, wait);
            if (tail_pool_enabled)
            {
                uint32_t live = 0;
                for (uint32_t i = 0; i < count; ++i)
                {
                    const uint32_t slot = shadow_pool->completed(
                        (uint32_t)completed[i].tag, completed[i].bytes);
                    if (slot == UINT32_MAX) continue;
                    completed[live++] = {slot, completed[i].bytes};
                }
                count = live;
            }
            if (io_trace && count > 0)
            {
                const double now = execution_timer.elapsed();
                ++trace_harvest_batch;
                for (uint32_t i = 0; i < count; ++i)
                {
                    auto &entry = stats->pbsp_io_trace[scheduler.requests[completed[i].tag].trace_index];
                    entry.harvest_us = now;
                    if (entry.ready_seen_us < 0) entry.ready_seen_us = now;
                    entry.harvest_batch = trace_harvest_batch;
                    entry.ready_at_harvest = std::max(observed_ready, count);
                }
            }
            if (stats != nullptr && io_priority_page_scan && page_scan_active && count > 0)
            {
                ++stats->pbsp_page_scan_preemptions;
                stats->pbsp_ready_cqes_during_page_scan += count;
            }
            const double feedback_us = count && stats != nullptr ? execution_timer.elapsed() : 0;
            if (stats != nullptr && prioritize)
            {
                if (ring == 0) stats->pbsp_main_priority_ready_cqes += count;
                else stats->pbsp_aux_priority_ready_cqes += count;
            }
            if (pipeann_feedback_width && count > 0 && !first_io_error)
            {
                uint32_t in = 0, out = 0;
                const auto boundary = scheduler.l_admission_boundary();
                for (uint32_t i = 0; i < count; ++i)
                {
                    const auto &request = scheduler.requests[completed[i].tag];
                    if (!request.shadow && !request.speculative && !request.page_overlap &&
                        completed[i].bytes == (int)stride)
                    {
                        if (scheduler.node(request.id).distance <= boundary.second) ++in;
                        else ++out;
                    }
                }
                // Classify the complete returned batch against the pre-feedback
                // boundary, as PipeANN does before expanding its landed nodes.
                if (page_width.finish_feedback(in, out)) apply_progressive_width(true);
            }
            for (uint32_t i = 0; i < count; ++i) process_completion(completed[i]);
            if (ready_pq_order && !page_scan_active && count && stats != nullptr)
            {
                ++stats->pbsp_ready_pq_archive_batches;
                stats->pbsp_ready_pq_archive_max_batch =
                    std::max(stats->pbsp_ready_pq_archive_max_batch, count);
            }
            if (count > 0) capture_merge_snapshot();
            if (stats != nullptr && count > 0) ++stats->pbsp_completion_harvest_batches;
            // Submit this branch's fresh feedback before computing the other
            // branch. Harvest only ready CQEs; never wait to fill a CQ batch.
            if (feedback_pipeline && count > 0 && !first_io_error)
            {
                settle();
                const uint32_t root = scheduler.resolve(ring);
                const bool submitted = submit(root);
                flush_submissions(false);
                if (stats != nullptr && submitted && root == 0)
                {
                    const float gap = (float)(execution_timer.elapsed() - feedback_us);
                    ++stats->pbsp_main_feedback_submits;
                    stats->pbsp_main_feedback_to_submit_us += gap;
                    stats->pbsp_main_feedback_to_submit_max_us =
                        std::max(stats->pbsp_main_feedback_to_submit_max_us, gap);
                }
            }
            return count;
        };
        if (separate_rings)
        {
            const bool prioritize_turn = main_priority && scheduler.active(0) && scheduler.active(1);
            for (uint32_t i = 0; i < 2; ++i)
            {
                const uint32_t branch = feedback_pipeline
                    ? diskann::resident_pbsp_harvest_branch(prioritize_turn, next_branch, i) : i;
                if (ring_pending[branch])
                    total += harvest_context(branch_contexts[branch], false, branch);
            }
            // Recheck main once after the one-CQE aux quantum, not a busy loop.
            if (main_priority && scheduler.active(0) && scheduler.active(1) && ring_pending[0])
                total += harvest_context(branch_contexts[0], false, 0);
            if (total == 0 && block)
            {
                if (wait_any)
                {
                    update_io_stall_phase();
                    if (stats != nullptr) ++stats->pbsp_wait_any_calls;
                    async_reader->wait_any_reads(branch_contexts, ring_pending.data(), 2);
                    const bool prioritize_wakeup = main_priority && scheduler.active(0) && scheduler.active(1);
                    for (uint32_t i = 0; i < 2; ++i)
                    {
                        const uint32_t branch =
                            diskann::resident_pbsp_harvest_branch(prioritize_wakeup, next_branch, i);
                        if (ring_pending[branch])
                            total += harvest_context(branch_contexts[branch], false, branch);
                    }
                }
                else
                {
                    for (uint32_t attempt = 0; attempt < 2 && total == 0; ++attempt)
                    {
                        const uint32_t branch = (next_wait_branch + attempt) % 2;
                        if (ring_pending[branch] == 0) continue;
                        total += harvest_context(branch_contexts[branch], true, branch);
                        next_wait_branch = (branch + 1) % 2;
                    }
                }
            }
        }
        else
        {
            if (pending || (tail_pool_enabled && shadow_pool->pending > 0))
                total += harvest_context(
                    normal_context, block && total == 0 && priority_ready.empty() && post_scan_demand_pending == 0 &&
                             post_scan_ready.empty(), 0);
            if (post_scan_prefetch)
            {
                harvest_post_scan_prefetch();
                auto consume_demanded_prefetch = [&]() {
                    uint32_t consumed = 0;
                    while (!post_scan_ready.empty() && consumed < _resident_pq_params.pbsp_cq_batch)
                    {
                        const auto ready = post_scan_ready.front();
                        post_scan_ready.erase(post_scan_ready.begin());
                        LinuxAlignedFileReader::Completion completion;
                        completion.tag = ready.first;
                        completion.bytes = ready.second;
                        process_completion(completion, false);
                        ++consumed;
                        ++total;
                    }
                };
                consume_demanded_prefetch();
                if (block && total == 0 && post_scan_demand_pending > 0 && first_io_error == 0)
                {
                    update_io_stall_phase();
                    if (pending > 0)
                    {
                        IOContext contexts[2] = {ctx, shadow_context};
                        const uint32_t wait_pending[2] = {pending, shadow_pool->pending};
                        async_reader->wait_any_reads(contexts, wait_pending, 2);
                        total += harvest_context(ctx, false, 0);
                        harvest_post_scan_prefetch();
                    }
                    else harvest_post_scan_prefetch(true);
                    consume_demanded_prefetch();
                }
            }
        }
        if (ready_pq_order && (!explicit_ready_order || first_io_error) && consume_priority_ready()) ++total;
        if (block) wait_us += wait_timer.elapsed();
        return total > 0;
    };
    auto scan_live_page = [&](bool poll_first, bool fast_turn) {
        const bool early_proactive = early_page_burst && early_burst.proactive(completed_scan_pages);
        const bool resume_now = force_tail_page_scan;
        if (!early_proactive && !resume_now && poll_first && pending > 0 && harvest(false)) return;
        if (page_scan.page_index != next_scan_page)
        {
            if (round_robin_scan)
            {
                auto &saved = rotation_cursors[next_scan_page - page_rotation.begin];
                if (saved.count == 0)
                {
                    begin_page_scan(next_scan_page, true);
                    saved = page_scan;
                }
                else page_scan = saved;
                eviction_trace_page_index = next_scan_page;
            }
            else begin_page_scan(next_scan_page, true);
            // Keep the existing completion check after potentially expensive setup.
            if (!early_proactive && !resume_now && pending > 0 && harvest(false)) return;
        }
        if (resume_now)
        {
            assert(completed_scan_pages == staged_page_scan.first_pages);
            force_tail_page_scan = false;
            if (stats != nullptr)
            {
                stats->pbsp_two_stage_tail_start_us = execution_timer.elapsed();
                stats->pbsp_two_stage_tail_start_rho = (float)candidate_rho();
            }
        }
        if (fast_turn && stats != nullptr) ++stats->pbsp_page_scan_fast_turns;
        const uint64_t before_offset = page_scan.offset;
        scan_page_chunk(0, _resident_pq_params.pbsp_page_scan_chunk, true);
        if (hybrid_mode && page_scan.offset > before_offset) hybrid_cache_credit = true;
        if (page_scan.offset == page_scan.count)
        {
            ++completed_scan_pages;
            completed_page_id_slots += (uint32_t)page_scan.count;
            if (round_robin_scan) rotation_completed_page_ids.push_back(selected_pages[page_scan.page_index]);
            complete_page_anchors(selected_pages[page_scan.page_index]);
            if (progressive_width && page_width.finish_page(completed_scan_pages,
                    _resident_pq_params.pbsp_progressive_width_pages))
            {
                apply_progressive_width(false);
            }
            if (early_page_burst)
            {
                if (stats != nullptr)
                {
                    if (early_proactive) ++stats->pbsp_early_burst_proactive_pages;
                    else ++stats->pbsp_early_burst_tail_pages;
                }
                if (early_burst.due(completed_scan_pages))
                {
                    if (reserved_count() > 0) flush_submissions(true);
                    const uint32_t step = early_burst.events;
                    const uint32_t before_pending = normal_pending();
                    const uint32_t before_ios = normal_graph_ios_issued;
                    if (normal_active + 4 > scheduler_request_slots)
                    {
                        if (stats != nullptr) ++stats->pbsp_early_burst_capacity_shortfall;
                        throw std::logic_error("Early-page burst physical storage unexpectedly limited a four-IO injection");
                    }
                    if (submit(0, 4, false, nullptr, false, false, true))
                        flush_submissions(true);
                    const uint32_t issued = normal_graph_ios_issued - before_ios;
                    assert(issued <= 4);
                    if (stats != nullptr)
                    {
                        ++stats->pbsp_early_burst_events;
                        stats->pbsp_early_burst_requested += 4;
                        stats->pbsp_early_burst_submitted += issued;
                        stats->pbsp_early_burst_candidate_shortfall += 4 - issued;
                        stats->pbsp_early_burst_step_pages[step] = completed_scan_pages;
                        stats->pbsp_early_burst_step_ios[step] = issued;
                        stats->pbsp_early_burst_step_w_before[step] = normal_request_budget;
                        stats->pbsp_early_burst_step_pending_before[step] = before_pending;
                        stats->pbsp_early_burst_step_pending_after[step] = normal_pending();
                    }
                    // Raise W only AFTER this injection has physically flushed.
                    update_io_occupancy_time();
                    early_burst.finish_event(completed_scan_pages);
                    normal_request_budget = early_burst.width;
                    scheduler.set_width(0, normal_request_budget);
                    update_io_occupancy_time();
                    if (stats != nullptr)
                        stats->pbsp_early_burst_step_w_after[step] = normal_request_budget;
                }
            }
            if (staged_page_scan.enabled && completed_scan_pages == staged_page_scan.first_pages)
            {
                first_half_end_us = execution_timer.elapsed();
                if (stats != nullptr)
                {
                    stats->pbsp_two_stage_half_end_us = (float)first_half_end_us;
                    stats->pbsp_two_stage_half_rho = (float)candidate_rho();
                }
            }
            scheduler.finish_io_admission_page();
            if (page_io_credit_values > 0 && grant_page_io_credit())
            {
                const bool queued = submit(0, 1, false, nullptr, false, true);
                if (queued) flush_submissions(true);
            }
            bool stop_for_gain = false;
            if (measure_page_gain)
            {
                Timer decision_timer;
                uint32_t survivors = 0;
                for (const auto id : page_gain_new_ids)
                {
                    const auto *node = scheduler.find(id);
                    survivors += node != nullptr && node->admitted;
                }
                const bool full = page_gain_full_at_start && scheduler.global_queue().size() == global_l;
                const bool low = full && survivors <= _resident_pq_params.pbsp_page_gain_max_new &&
                                 current_page_relative_gain <= _resident_pq_params.pbsp_page_gain_max_relative;
                page_gain_low_streak = low ? page_gain_low_streak + 1 : 0;
                const bool would_stop = page_gain_low_streak >= _resident_pq_params.pbsp_page_gain_patience;
                stop_for_gain = page_gain_enabled && would_stop &&
                                completed_scan_pages < selected_pages.size();
                if (stats != nullptr)
                {
                    ++stats->pbsp_page_gain_evaluated;
                    stats->pbsp_page_gain_stopped = stop_for_gain;
                    if (page_gain_trace)
                    {
                        PBSPPageGainTrace row;
                        row.page_ordinal = completed_scan_pages;
                        row.page_id = selected_pages[page_scan.page_index];
                        row.admitted = (uint32_t)page_gain_new_ids.size();
                        row.survivors = survivors;
                        row.relative_gain = current_page_relative_gain;
                        row.pool_full = full;
                        row.low_streak = page_gain_low_streak;
                        row.would_stop = would_stop;
                        stats->pbsp_page_gain_trace.push_back(row);
                    }
                    stats->pbsp_page_gain_decision_us += (float)decision_timer.elapsed();
                }
            }
            if (stats != nullptr && _resident_pq_params.picp_capture_reads)
                stats->picp_page_thresholds.push_back(best.front().distance);
            if (!round_robin_scan) ++next_scan_page;
            if (nav_gain_stop && nav_batch_gain.finish(next_scan_page))
            {
                // Wait for ALL newly published pages, including their final
                // chunk. Graph admissions between chunks cannot credit a page.
                // A zero-gain stop only disables future nav/scanning; requests
                // and normal graph convergence remain owned by the scheduler.
                if (stats != nullptr)
                {
                    stats->pbsp_nav_gain_batches = nav_batch_gain.evaluated;
                    stats->pbsp_nav_gain_last_pages = nav_batch_gain.end_page - nav_batch_gain.begin_page;
                    stats->pbsp_nav_gain_last_admitted = nav_batch_gain.admitted;
                    stats->pbsp_nav_gain_stopped = nav_batch_gain.stopped;
                    if (nav_batch_gain.stopped)
                    {
                        stats->pbsp_nav_gain_stop_target = progressive_nav->search().width();
                        stats->pbsp_nav_gain_stop_pages = next_scan_page;
                    }
                    if (io_trace)
                        stats->pbsp_nav_gain_trace.push_back({progressive_nav->search().width(),
                            nav_batch_gain.begin_page, nav_batch_gain.end_page, nav_batch_gain.admitted,
                            nav_batch_gain.stopped, (double)execution_timer.elapsed()});
                }
            }
            if (!round_robin_scan && (stop_for_gain || next_scan_page == selected_pages.size())) finish_page_scan();
        }
        if (round_robin_scan)
        {
            rotation_cursors[page_scan.page_index - page_rotation.begin] = page_scan;
            const bool completed = page_rotation.advance(page_scan.offset - before_offset);
            assert(completed == (page_scan.offset == page_scan.count));
            if (page_rotation.empty())
            {
                next_scan_page = (uint32_t)selected_pages.size();
                finish_page_scan();
            }
            else
            {
                next_scan_page = page_rotation.page_index();
                if (stats != nullptr && next_scan_page != page_scan.page_index)
                    ++stats->pbsp_page_scan_round_robin_switches;
            }
        }
    };
    const bool fast_page_loop = _resident_pq_params.pbsp_page_scan_fast_loop &&
        io_priority_page_scan && branch_count == 1 && !candidate_pool_width && !dynamic_width &&
        !post_scan_prefetch && !post_scan_burst && !async_prefetch && !page_scan_per_page &&
        !picp_enabled && shadow_slots == 0 && !tail_pool_enabled && !graph_io_order_enabled;
    double picp_tail_start = -1;
    while (page_scan_active || !scheduler.finished() || pending > 0 ||
           !evicted_ready.empty() || !normal_ready.empty() || !priority_ready.empty())
    {
        ready_schedule_done = false;
        const bool cache_feedback = (adjacency_mode || hybrid_mode) && expand_demand_cache();
        if (picp_count && scheduler.finished() && pending && picp_tail_start < 0)
            picp_tail_start = execution_timer.elapsed();
        const bool feedback_ready =
            (normal_pending() > 0 || (tail_pool_enabled && shadow_pool->pending > 0) ||
             !picp_ready.empty() || !page_overlap_ready.empty() ||
             !post_scan_ready.empty() || post_scan_pending > 0 || !priority_ready.empty()) && harvest(false);
        if (pipeann_feedback_width)
            page_width.note_read_frontier((uint32_t)scheduler.global_queue().first_unexpanded_rank());
        // Stop background scanning/navigation at normal graph convergence.
        // Neither an unfinished nav round nor queued pages prolongs the query.
        if (progressive_navigation && scheduler.finished() && pending == 0 &&
            normal_ready.empty() && priority_ready.empty() && evicted_ready.empty())
            break;
        const bool scanning_allowed = page_scan_active && page_scan_allowed();
        if (early_page_burst && early_burst.proactive(completed_scan_pages) &&
            scanning_allowed && !first_io_error)
        {
            // The top-of-turn harvest consumes ready graph feedback normally.
            // Before page eight, every such turn then earns one entire scan
            // page even when feedback was ready; this is not a scan-until-stall gate.
            settle();
            submit(0);
            flush_submissions(true);
            scan_live_page(false, false);
            continue;
        }
        // A scan only injects candidates; with the physical budget already full,
        // no scheduling turn can submit anything until a completion is consumed.
        // The next iteration starts by polling, keeping one-page CQE quanta.
        if (fast_page_loop && scanning_allowed && !feedback_ready && !first_io_error &&
            normal_active >= effective_request_limit() && reserved_count() == 0 &&
            normal_ready.empty() && priority_ready.empty() && evicted_ready.empty())
        {
            scan_live_page(false, true);
            continue;
        }
        check_dynamic_width_rho();
        if (post_scan_stall_prefetch && feedback_ready)
            for (auto &entry : post_scan_reads)
                if (entry.resume_pending)
                {
                    if (stats != nullptr) ++stats->pbsp_stall_normal_preemptions;
                    entry.resume_pending = false;
                }
        if (shadow_deferred_enable && !scheduler.shadow_enabled() && !page_scan_active &&
            scheduler.single_pool_active() && normal_pending() > 0)
        {
            const size_t queue_size = scheduler.global_queue().size();
            const uint32_t frontier = scheduler.l_unsubmitted_count();
            const double rho = queue_size == 0 ? 0.0 :
                1.0 - (double)frontier / (double)queue_size;
            if (rho >= shadow_enable_threshold)
            {
                scheduler.set_shadow_enabled(true);
                if (stats != nullptr)
                {
                    ++stats->pbsp_shadow_l_enable_events;
                    stats->pbsp_shadow_l_enable_rho = rho;
                    stats->pbsp_shadow_l_enable_us = execution_timer.elapsed();
                }
            }
        }
        if (stall_neighbor_chunk > 0)
            for (const auto &ready : shadow_ready)
            {
                auto &request = scheduler.requests[ready.first];
                if (request.neighbor_offset > 0 && request.shadow_resume_pending &&
                    (feedback_ready || !scheduler.frontier_exhausted()))
                {
                    if (stats != nullptr)
                    {
                        stats->pbsp_stall_normal_preemptions += feedback_ready;
                        stats->pbsp_stall_frontier_yields += !scheduler.frontier_exhausted();
                    }
                    request.shadow_resume_pending = false;
                }
            }
        // A last normal completion can converge L inside this harvest. Do
        // not score even an already-arrived shadow CQE after that cutoff.
        if (shadow_strict_stall && !page_scan_active && pending == 0 &&
            evicted_ready.empty() && normal_ready.empty() && scheduler.finished())
            break;
        const bool shadow_feedback_ready = harvest_shadow(false);
        bool progress = feedback_ready || shadow_feedback_ready || cache_feedback;
        if (first_io_error)
        {
            while (normal_pending() > 0 || !post_scan_ready.empty() || !priority_ready.empty()) harvest(true);
            retire_post_scan_prefetch();
            retire_unconsumed_shadow();
            throw std::system_error(first_io_error, std::generic_category(), "PBSP read completion");
        }
        if (explicit_ready_order && !page_scan_active)
            progress = explicit_ready_turn() || progress;
        if (ready_schedule_done && stats != nullptr) ++stats->pbsp_ready_fast_duplicate_turns_avoided;
        if (!ready_schedule_done)
        {
            settle();
            const bool prioritize_submission = main_priority && scheduler.active(0) && scheduler.active(1);
            for (uint32_t i = 0; i < branch_count; ++i)
            {
                const uint32_t branch = prioritize_submission ? i : (next_branch + i) % branch_count;
                if (independent_shadow && !stall_prefetch && scheduler.active(branch))
                {
                    progress = submit(branch, 0, false, nullptr, true) || progress;
                    flush_shadow_submissions();
                }
                if (scheduler.active(branch)) progress = submit(branch) || progress;
                if (feedback_pipeline || !_resident_pq_params.pbsp_coalesce_submissions) flush_submissions(false);
                flush_shadow_submissions();
            }
            flush_submissions(false);
            flush_shadow_submissions();
            // No waiting to fill a submission batch: staged work goes to its own
            // ring before blocking, even if the threshold has not been reached.
            if ((!progress || normal_pending() == 0) && reserved_count() > 0) flush_submissions(true);
            flush_shadow_submissions();
            check_post_scan_burst();
        }
        if (graph_io_order_enabled && !normal_ready.empty())
            progress = consume_normal_after_issue() || progress;
        if (lookahead_prefetch && !page_scan_active) submit_post_scan_prefetch_batch();
        if (post_scan_stall_prefetch && !post_scan_ready.empty())
        {
            // A READY prefetch just demanded by normal planning is normal
            // work now. Consume it in this turn, with normal CQEs first.
            harvest(false);
            continue;
        }
        if (!query_scratch->pbsp_ready_prefetch.empty())
            progress = process_ready_prefetch() || progress;
        next_branch = (next_branch + 1) % branch_count;
        if (candidate_pool_width && !evicted_ready.empty())
        {
            // Normal feedback/refill has priority. Consume evicted data only
            // when nonblocking CQ harvest finds no more completed normal work.
            if (feedback_ready) continue;
            if (pending > 0 && harvest(false)) continue;
            if (consume_evicted_in_stall()) continue;
        }
        if (hybrid_mode && hybrid_center_page_head < hybrid_center_pages.size() &&
            !feedback_ready && normal_pending() > 0 && !scheduler.finished())
        {
            if (harvest(false)) continue;
            Timer center_timer;
            const double begin = io_trace ? execution_timer.elapsed() : 0;
            hybrid_cursor.page_centers(hybrid_center_pages[hybrid_center_page_head++], hybrid_centers);
            if (!hybrid_centers.empty()) compute_dists(hybrid_centers.data(), hybrid_centers.size(), dist_scratch);
            for (size_t i = 0; i < hybrid_centers.size(); ++i)
            {
                hybrid_cursor.offer(hybrid_centers[i], dist_scratch[i]);
                if (io_trace)
                    stats->adjacency_events.push_back({hybrid_centers[i], 0, 4, begin, (double)execution_timer.elapsed()});
            }
            if (stats != nullptr)
            {
                ++stats->hybrid_center_pages;
                stats->hybrid_center_pq += hybrid_centers.size();
                stats->n_pq_dists += hybrid_centers.size(); stats->n_cmps += hybrid_centers.size();
                const float elapsed = (float)center_timer.elapsed();
                stats->hybrid_center_us += elapsed; stats->cpu_us += elapsed;
            }
            continue;
        }
        if (hybrid_mode && hybrid_cache_credit && !feedback_ready && normal_pending()>0 && !scheduler.finished())
        {
            if (harvest(false)) continue;
            uint32_t owner=UINT32_MAX;
            hybrid_cache_credit=false;
            if (hybrid_cursor.next(owner,hybrid_neighbors))
            { expand_hybrid_row(owner,false); continue; }
        }
        if (page_scan_active && page_scan_allowed())
        {
            // Drain ready feedback and immediately refill normal requests first.
            // Only a no-ready-CQE gap runs one bounded page-scan quantum.
            if (feedback_ready && !force_tail_page_scan) continue;
            scan_live_page(true, false);
            // A chunk only injects candidates. The next normal CQE-driven
            // search turn chooses which candidates deserve disk reads.
            continue;
        }
        const bool shadow_stall =
            _resident_pq_params.pbsp_shadow_io_stall_only &&
            !page_scan_active && scheduler.single_pool_active() &&
            pending > 0 && scheduler.frontier_exhausted() && !progress;
        if (shadow_stall)
        {
            if (harvest(false)) continue;
            if (stall_prefetch)
            {
                const uint32_t before = shadow_io_submitted;
                submit(0, 0, false, nullptr, true);
                flush_shadow_submissions();
                if (stats != nullptr && shadow_io_submitted > before)
                {
                    ++stats->pbsp_stall_prefetch_batches;
                    stats->pbsp_stall_prefetch_ios += shadow_io_submitted - before;
                }
                if (harvest(false)) continue;
                harvest_shadow(false);
            }
            if (!shadow_stall_episode_seen)
            {
                shadow_stall_episode_seen = true;
                if (stats != nullptr)
                {
                    ++stats->pbsp_shadow_stall_episodes;
                    stats->pbsp_shadow_ready_episodes += !shadow_ready.empty();
                    stats->pbsp_shadow_ready_nodes_at_entry += (unsigned)shadow_ready.size();
                    if (stats->pbsp_shadow_first_stall_us == 0)
                        stats->pbsp_shadow_first_stall_us = execution_timer.elapsed();
                }
            }
            if (!shadow_ready.empty())
            {
                progress = consume_shadow_in_stall();
                if (stall_neighbor_chunk > 0)
                {
                    const uint32_t before = num_ios;
                    if (!scheduler.frontier_exhausted())
                    {
                        submit(0);
                        flush_submissions();
                    }
                    if (stats != nullptr) stats->pbsp_stall_feedback_ios += num_ios - before;
                    // Recheck normal CQEs even when this quantum submitted a
                    // successor. A background CQE is never normal progress.
                    continue;
                }
            }
        }
        if (num_ios - picp_count - async_prefetch_submitted - post_scan_submitted +
                post_scan_demands >= io_limit && normal_pending() == 0 &&
            post_scan_ready.empty() && normal_ready.empty() && priority_ready.empty()) break;
        if (!progress && (normal_pending() > 0 ||
                         (tail_pool_enabled && shadow_pool->retired_pending > 0)))
        {
            if (_resident_pq_params.pbsp_stall_result_order &&
                result_ordered_prefix < full_retset.size())
            {
                // Exact results have priority over growing mem_L. Each bounded
                // quantum yields to CQ harvest before more sorting/navigation.
                if (harvest(false)) continue;
                Timer order_timer;
                const size_t count = resident_pbsp_order_results(full_retset, result_ordered_prefix, 16);
                if (stats != nullptr)
                {
                    const double elapsed = order_timer.elapsed();
                    ++stats->pbsp_stall_result_order_calls;
                    stats->pbsp_stall_result_order_nodes += (unsigned)count;
                    stats->pbsp_stall_result_order_us += elapsed;
                    stats->result_sorting_us += (float)elapsed;
                    if (progressive_navigation && !page_scan_active)
                    {
                        ++stats->pbsp_pre_nav_order_calls;
                        stats->pbsp_pre_nav_order_nodes += (unsigned)count;
                    }
                }
                continue;
            }
            if (progressive_navigation && !page_scan_active && !progressive_nav_exhausted &&
                !nav_batch_gain.stopped &&
                !scheduler.finished() && normal_pending() > 0)
            {
                // Verify the stall immediately before spending CPU on navigation.
                // Only one graph expansion is allowed before returning to CQ harvest.
                if (harvest(false)) continue;
                if (page_scan_active || next_scan_page != selected_pages.size())
                    throw std::logic_error("Progressive navigation started before consuming current pages");
                const int64_t probe_before = nav_cq_probe ? resident_nav_probe_ns() : 0;
                if (nav_cq_probe) nav_cq_probe->begin();
                const auto resume_begin = std::chrono::steady_clock::now();
                const int64_t resume_begin_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    resume_begin.time_since_epoch()).count();
                ResidentPBSPNavQuantumEvent quantum;
                if (nav_cq_probe)
                {
                    quantum.begin_us = execution_timer.elapsed();
                    quantum.target_before = progressive_nav->search().width();
                    quantum.pending = normal_pending();
                }
                auto nav_stamp = [&]() {
                    return quantum.begin_us + (resident_nav_probe_ns() - resume_begin_ns) / 1000.;
                };
                auto &nav_search = progressive_nav->search();
                auto trace_nav = [&](uint32_t stage, uint32_t queued_before, uint32_t added) {
                    if (io_trace)
                        stats->pbsp_nav_round_trace.push_back({stage, nav_search.width(), normal_pending(),
                            completed_scan_pages, queued_before, added, nav_search.scored(),
                            nav_search.expanded(), (double)execution_timer.elapsed(),
                            (uint32_t)full_retset.size(), (uint32_t)result_ordered_prefix});
                };
                if (nav_search.settled())
                {
                    if (nav_search.width() >= _nav_graph->num_points)
                        progressive_nav_exhausted = true;
                    else
                    {
                        if (_resident_pq_params.pbsp_stall_result_order && result_ordered_prefix != full_retset.size())
                            throw std::logic_error("mem_L expanded before pending exact results were ordered");
                        const auto grow_begin = std::chrono::steady_clock::now();
                        if (nav_cq_probe) quantum.grow_begin_us = nav_stamp();
                        nav_search.grow((uint32_t)std::min<uint64_t>(
                            _nav_graph->num_points, (uint64_t)nav_search.width() + _resident_pq_params.pbsp_nav_step));
                        if (nav_cq_probe) quantum.grow_end_us = nav_stamp();
                        if (stats != nullptr)
                            stats->pbsp_nav_grow_us += (float)std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - grow_begin).count();
                        trace_nav(0, (uint32_t)selected_pages.size(), 0);
                        if (stats != nullptr)
                        {
                            ++stats->pbsp_nav_rounds;
                            stats->pbsp_nav_target = nav_search.width();
                        }
                    }
                }
                if (!progressive_nav_exhausted)
                {
                    const auto expand_begin = std::chrono::steady_clock::now();
                    if (nav_cq_probe) quantum.expand_begin_us = nav_stamp();
                    const bool expanded = nav_search.step();
                    const auto expand_end = std::chrono::steady_clock::now();
                    if (nav_cq_probe) quantum.expand_end_us = nav_stamp();
                    if (stats != nullptr)
                        stats->pbsp_nav_expand_us += (float)std::chrono::duration<double, std::micro>(
                            expand_end - expand_begin).count();
                    if (stats != nullptr) stats->pbsp_nav_quanta += expanded;
                    if (nav_search.settled())
                    {
                        if (nav_cq_probe) quantum.publish_begin_us = nav_stamp();
                        const size_t before = selected_pages.size();
                        if (nav_compute_fast)
                        {
                            const uint32_t duplicates = nav_search.append_unpublished_pages(
                                _resident_pq_nav_local_pages, progressive_published_pages, selected_pages);
                            if (stats != nullptr) stats->pbsp_nav_duplicate_pages += duplicates;
                        }
                        else
                        {
                            std::vector<uint32_t> tags, new_pages;
                            std::vector<float> distances;
                            progressive_nav->results(tags, distances);
                            publish_page_anchors(tags, distances);
                            if (!tags.empty()) pages.select_pages(tags.data(), tags.size(), 1, new_pages);
                            for (const auto page : new_pages)
                            {
                                if (progressive_selected_pages.insert(page).second)
                                    selected_pages.push_back(page);
                                else if (stats != nullptr) ++stats->pbsp_nav_duplicate_pages;
                            }
                        }
                        trace_nav(1, (uint32_t)before, (uint32_t)(selected_pages.size() - before));
                        if (nav_gain_stop)
                            nav_batch_gain.publish((uint32_t)before, (uint32_t)selected_pages.size());
                        if (stats != nullptr)
                        {
                            stats->pbsp_nav_published_target = nav_search.width();
                            stats->pbsp_nav_added_pages += (uint32_t)(selected_pages.size() - before);
                            stats->resident_pq_candidate_pages = (unsigned)selected_pages.size();
                        }
                        if (selected_pages.size() > before)
                        {
                            install_page_rotation((uint32_t)before);
                            update_io_occupancy_time();
                            page_scan_active = true;
                            update_io_occupancy_time();
                        }
                        if (nav_search.width() >= _nav_graph->num_points)
                            progressive_nav_exhausted = true;
                        if (stats != nullptr)
                            stats->pbsp_nav_publish_us += (float)std::chrono::duration<double, std::micro>(
                                std::chrono::steady_clock::now() - expand_end).count();
                        if (nav_cq_probe) quantum.publish_end_us = nav_stamp();
                    }
                }
                const auto resume_end = std::chrono::steady_clock::now();
                if (stats != nullptr)
                {
                    const double elapsed = std::chrono::duration<double, std::micro>(
                        resume_end - resume_begin).count();
                    stats->pbsp_nav_resume_us += (float)elapsed;
                    stats->pbsp_nav_quantum_max_us = std::max(stats->pbsp_nav_quantum_max_us, (float)elapsed);
                    stats->nav_seeding_us += (float)elapsed;
                }
                if (nav_cq_probe)
                {
                    const int64_t resume_end_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        resume_end.time_since_epoch()).count();
                    const auto observation = nav_cq_probe->finish();
                    const auto exposure = resident_nav_exposure_ns(resume_begin_ns, resume_end_ns, observation);
                    quantum.end_us = quantum.begin_us + (resume_end_ns - resume_begin_ns) / 1000.;
                    quantum.target_after = nav_search.width();
                    quantum.ready_entry = observation.ready_entry;
                    quantum.ready_exit = observation.ready_exit;
                    quantum.samples = observation.samples;
                    quantum.observer_cpu = nav_cq_probe->observer_cpu();
                    if (observation.ready_exit)
                    {
                        quantum.cq_ready_lower_us = observation.ready_entry ? quantum.begin_us :
                            quantum.begin_us + (observation.last_empty_ns - resume_begin_ns) / 1000.;
                        quantum.cq_ready_upper_us = observation.ready_entry ? quantum.begin_us :
                            quantum.begin_us + (observation.first_ready_ns - resume_begin_ns) / 1000.;
                        const uint64_t tag = async_reader->diagnostic_cq_head_tag(ctx);
                        if (tag < scheduler.requests.size()) quantum.first_ready_id = scheduler.requests[tag].id;
                    }
                    quantum.exposed_lower_us = exposure.first / 1000.;
                    quantum.exposed_upper_us = exposure.second / 1000.;
                    quantum.probe_overhead_us = (resume_begin_ns - probe_before +
                        resident_nav_probe_ns() - resume_end_ns) / 1000.;
                    stats->pbsp_nav_quantum_trace.push_back(quantum);
                }
                // Newly published pages are scanned on the NEXT turn, after CQ
                // harvest. No recursively scanning an entire newly grown batch.
                continue;
            }
            if (tail_pool_enabled && !page_scan_active && normal_pending() > 0 &&
                scheduler.frontier_exhausted() && scheduler.candidate_inflight() == 0)
            {
                if (stats != nullptr && stats->pbsp_tail_opportunities == 0)
                {
                    stats->pbsp_tail_opportunities = 1;
                    stats->pbsp_tail_opportunity_us = execution_timer.elapsed();
                    for (const auto &request : scheduler.requests)
                        if (request.active)
                        {
                            assert(!scheduler.node(request.id).admitted && !request.ready);
                            stats->pbsp_tail_opportunity_ids.push_back(request.id);
                        }
                    stats->pbsp_tail_opportunity_nodes =
                        (unsigned)stats->pbsp_tail_opportunity_ids.size();
                }
                if (tail_detach)
                {
                    Timer retire_timer;
                    account_inflight();
                    for (auto &request : scheduler.requests)
                        if (request.active)
                        {
                            assert(!scheduler.node(request.id).admitted && !request.ready &&
                                   !request.shadow && !request.speculative);
                            shadow_pool->retire(request.buffer_slot);
                            scheduler.retire_evicted_request(request.id, request.batch);
                            if (stats != nullptr)
                            {
                                ++stats->pbsp_tail_detached;
                                stats->pbsp_tail_detached_ids.push_back(request.id);
                                if (io_trace)
                                    stats->pbsp_io_trace[request.trace_index].retired_us = execution_timer.elapsed();
                            }
                            request.active = false;
                            --pending;
                            --normal_active;
                            --ring_pending[0];
                        }
                    update_io_occupancy_time();
                    if (stats != nullptr) stats->pbsp_tail_retire_us += retire_timer.elapsed();
                    assert(pending == 0 && scheduler.finished());
                    break;
                }
            }
            if (stats != nullptr && tail_pool_enabled && normal_pending() == 0)
                ++stats->pbsp_tail_buffer_blocks;
            // Background refill is never search progress. Normal planning and
            // ready feedback have priority; queued prefetch stops at convergence.
            if (post_scan_width > 0 && !burst_demand_only)
            {
                if (post_scan_stall_prefetch)
                {
                    if (harvest(false)) continue;
                    const uint32_t before = post_scan_submitted;
                    submit_post_scan_prefetch_batch();
                    if (stats != nullptr && post_scan_submitted > before)
                    {
                        ++stats->pbsp_stall_prefetch_batches;
                        stats->pbsp_stall_prefetch_ios += post_scan_submitted - before;
                    }
                    // Normal harvest owns both rings: archive optional CQEs,
                    // consume demanded READY, then recheck before stall work.
                    if (harvest(false)) continue;
                    if (post_scan_stall_consume && consume_post_scan_in_stall())
                    {
                        const uint32_t before_normal = normal_graph_ios_issued;
                        submit(0);
                        flush_submissions();
                        if (stats != nullptr)
                            stats->pbsp_stall_feedback_ios += normal_graph_ios_issued - before_normal;
                        continue;
                    }
                }
                else submit_post_scan_prefetch_batch();
            }
            if ((_resident_pq_params.pbsp_shadow_io_stall_only || post_scan_stall_prefetch || lookahead_prefetch) &&
                shadow_pool->pending > 0 &&
                !separate_rings)
            {
                IOContext contexts[2] = {ctx, shadow_context};
                const uint32_t wait_pending[2] = {pending, shadow_pool->pending};
                update_io_stall_phase();
                if (stats != nullptr) ++stats->pbsp_shadow_wait_any_calls;
                Timer wait_timer;
                async_reader->wait_any_reads(contexts, wait_pending, 2);
                wait_us += wait_timer.elapsed();
                const bool normal_ready_now = harvest(false);
                const uint32_t old_shadow_pending = shadow_pending;
                if (!shadow_strict_stall || pending > 0 || !scheduler.finished())
                    harvest_shadow(false);
                if (stats != nullptr && !normal_ready_now && shadow_pending < old_shadow_pending)
                    ++stats->pbsp_shadow_only_wakeups;
            }
            else harvest(true);
        }
        // Planning may just have consumed stale, globally pruned local entries.
        // Rescue admitted pending work now, rather than terminating the query.
        if (!progress && normal_pending() == 0) settle();
    }
    const double global_l_finish_us = execution_timer.elapsed();
    if (page_anchor_results && io_trace)
    {
        std::unordered_set<uint32_t> exact_ids;
        for (const auto &candidate : full_retset)
            if (!exact_ids.insert(candidate.id).second)
                throw std::logic_error("Page-anchor result duplicated a graph result");
        if (!std::is_sorted(full_retset.begin(), full_retset.begin() + result_ordered_prefix))
            throw std::logic_error("Stall result sorting lost its ordered prefix");
    }
    if (progressive_navigation && stats != nullptr)
    {
        stats->pbsp_nav_scored = progressive_nav->search().scored();
        stats->pbsp_nav_expanded = progressive_nav->search().expanded();
        stats->pbsp_nav_exhausted = progressive_nav_exhausted;
        stats->pbsp_nav_gain_admitted = nav_batch_gain.total_admitted;
    }
    if (io_trace)
    {
        stats->pbsp_global_l_evictions = scheduler.global_l_eviction_trace();
        for (auto &entry : stats->pbsp_io_trace)
            entry.final_pool = scheduler.node(entry.id).admitted;
    }
    restore_post_scan_burst(3);
    const unsigned shadow_pending_at_global_finish = shadow_pending;
    normal_search_finished = true;
    if (hybrid_mode && stats)
    {
        stats->adjacency_proactive_owners=hybrid_cursor.expanded;
        stats->adjacency_proactive_peak_owners=hybrid_cursor.peak;
        stats->hybrid_cache_lookups=hybrid_cursor.lookups;
        stats->hybrid_cache_duplicate_offers=hybrid_cursor.duplicate_offers;
        stats->hybrid_cache_demand_skips=hybrid_cursor.demand_skips;
    }
    if (adjacency_mode && stats != nullptr)
    {
        stats->adjacency_proactive_owners = adjacency_cursor.expanded;
        stats->adjacency_proactive_peak_owners = adjacency_cursor.peak_owners;
        stats->pbsp_startup_scanned_ids = (unsigned)(adjacency_proactive ?
            completed_slots_at_first_batch : std::min<uint64_t>(_nav_L, completed_slots_at_first_batch));
    }
    if (shadow_two_stage && !shadow_strict_stall)
    {
        // One bounded nonblocking drain: preserve scores of CQEs already ready
        // at normal convergence, without waiting for unfinished shadow reads.
        while (shadow_pool->pending > 0)
        {
            const uint32_t before = shadow_pool->pending;
            harvest_shadow(false);
            if (shadow_pool->pending == before) break;
        }
    }
    const double shadow_cleanup_start_us = global_l_finish_us;
    retire_post_scan_prefetch();
    retire_unconsumed_shadow();
    if (first_io_error)
        throw std::system_error(first_io_error, std::generic_category(), "PBSP shadow completion");
    const double shadow_cleanup_us = execution_timer.elapsed() - shadow_cleanup_start_us;
    if (stats != nullptr && tail_pool_enabled)
    {
        stats->pbsp_tail_reaped = (unsigned)(shadow_pool->retired_reaped - retired_reaped_at_start);
        stats->pbsp_tail_retired_errors = (unsigned)(shadow_pool->retired_errors - retired_errors_at_start);
    }
    update_io_occupancy_time();
    assert(pending == 0);
    assert(post_scan_pending == 0);
    assert(post_scan_demand_pending == 0);
    assert(post_scan_ready.empty());
    assert(shadow_pending == 0);
    assert(shadow_active == 0);
    assert(normal_ready.empty());
    assert(priority_ready.empty());
    assert(shadow_reads.empty());
    assert(shadow_tags.empty());
    assert(normal_active == 0);
    assert(prefetch_active == 0);
    assert(page_overlap_active == 0);
    assert(page_overlap_ready.empty());
    assert(query_scratch->pbsp_ready_prefetch.empty());
    assert(evicted_ready.empty());
    assert(shadow_ready.empty());
    assert(!candidate_pool_width || scheduler.candidate_inflight() == 0);
    assert(reserved_count() == 0);
    if (stats != nullptr)
    {
        if (lookahead_prefetch)
        {
            stats->pbsp_post_scan_prefetch_ahead_final = prefetch_ahead.ahead;
            stats->pbsp_post_scan_prefetch_ahead_max = lookahead_ahead_max;
            stats->pbsp_post_scan_prefetch_ahead_increases =
                prefetch_ahead.increases - lookahead_increases_at_start;
            stats->pbsp_post_scan_prefetch_ahead_decreases =
                prefetch_ahead.decreases - lookahead_decreases_at_start;
        }
        stats->pbsp_global_l_finish_us = global_l_finish_us;
        stats->pbsp_shadow_pending_at_global_finish = shadow_pending_at_global_finish;
        stats->pbsp_shadow_cleanup_us = shadow_cleanup_us;
        stats->pbsp_shadow_retired_reaped = shadow_pool->retired_reaped - retired_reaped_at_start;
        stats->pbsp_shadow_retired_errors = shadow_pool->retired_errors - retired_errors_at_start;
        stats->pbsp_tail_pipeline_hops = scheduler.steady_tail_critical_hops;
        stats->pbsp_w_inflight_below_w_wall_us = w_inflight_below_w_wall_us;
        stats->pbsp_w_inflight_below_w_after_full_wall_us = w_inflight_below_w_after_full_wall_us;
        stats->pbsp_pending_below_w_wall_us = pending_below_w_wall_us;
        stats->pbsp_pending_below_w_after_full_wall_us = pending_below_w_after_full_wall_us;
        stats->pbsp_frontier_exhausted_wall_us = frontier_exhausted_wall_us;
        stats->pbsp_frontier_exhausted_below_w_wall_us = frontier_exhausted_below_w_wall_us;
        stats->pbsp_steady_tail_critical_depth = scheduler.critical_depth;
        stats->pbsp_steady_tail_critical_hops =
            stats->pbsp_steady_tail_entries &&
                    stats->pbsp_steady_tail_critical_depth >=
                        stats->pbsp_steady_tail_critical_depth_at_entry
                ? stats->pbsp_steady_tail_critical_depth -
                      stats->pbsp_steady_tail_critical_depth_at_entry
                : 0;
        stats->pbsp_frontier_pending_below_w_wall_us = frontier_pending_below_w_wall_us;
        if (candidate_pool_width) stats->pbsp_issued_evictions = scheduler.issued_evictions;
        stats->picp_unused = stats->picp_ios - stats->picp_used;
        if (page_scan_per_page)
            stats->pbsp_page_overlap_unused =
                page_overlap_submitted - stats->pbsp_page_overlap_used;
        if (picp_tail_start >= 0) stats->picp_tail_us = (float)(execution_timer.elapsed() - picp_tail_start);
    }
    if (first_io_error)
        throw std::system_error(first_io_error, std::generic_category(), "PBSP read completion");
    account_inflight();
    if (stats != nullptr && startup_ids_captured)
    {
        stats->pbsp_startup_retained = 0;
        for (const auto startup_id : stats->pbsp_startup_ids)
            for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
                if (scheduler.global_queue()[i].id == startup_id)
                {
                    ++stats->pbsp_startup_retained;
                    break;
                }
    }
    retset.clear();
    for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
    {
        const auto candidate = scheduler.global_queue()[i];
        retset.insert(candidate);
        if (scheduler.node(candidate.id).phase != ResidentPBSP::Phase::DISCOVERED)
            retset.mark_expanded(candidate.id);
    }
    if (stats != nullptr)
    {
        const double elapsed_us = execution_timer.elapsed();
        stats->resident_pq_scan_us += (float)scan_us;
        stats->pbsp_io_admission_deferred = scheduler.io_admission_deferred;
        stats->pbsp_io_admission_released = scheduler.io_admission_released;
        stats->pbsp_io_admission_evicted = scheduler.io_admission_evicted;
        stats->pbsp_io_admission_forced = scheduler.io_admission_forced;
        stats->resident_pq_full_scan_us += (float)(scan_us - prepack_us);
        stats->resident_pq_prepack_us += (float)prepack_us;
        stats->resident_pq_adc_us += (float)adc_us;
        stats->pbsp_page_scan_dedup_us += (float)page_scan_dedup_us;
        stats->pbsp_page_scan_live_dedup_us += (float)page_scan_live_dedup_us;
        stats->pbsp_page_scan_selected_pages = (unsigned)selected_pages.size();
        stats->resident_pq_pages = completed_scan_pages;
        stats->pbsp_page_scan_partial_pages = stats->pbsp_page_scan_touched_pages - completed_scan_pages;
        stats->resident_pq_nodes = scanned;
        stats->pbsp_page_scan_id_slots = raw_page_ids_scanned;
        stats->pbsp_progressive_page_candidates = progressive_page_counts.candidates;
        stats->pbsp_progressive_page_chunks = progressive_page_counts.chunks_evaluated;
        stats->pbsp_progressive_page_pruned16 = progressive_page_counts.pruned_after_16;
        stats->pbsp_progressive_page_pruned24 = progressive_page_counts.pruned_after_24;
        stats->pbsp_progressive_page_scored = progressive_page_counts.fully_scored;
        stats->pbsp_progressive_graph_candidates = progressive_graph_counts.candidates;
        stats->pbsp_progressive_graph_chunks = progressive_graph_counts.chunks_evaluated;
        stats->pbsp_progressive_graph_pruned16 = progressive_graph_counts.pruned_after_16;
        stats->pbsp_progressive_graph_pruned24 = progressive_graph_counts.pruned_after_24;
        stats->pbsp_progressive_graph_scored = progressive_graph_counts.fully_scored;
        stats->resident_pq_seed_count = (unsigned)best.size();
        if (round_robin_scan) stats->resident_pq_page_ids = rotation_completed_page_ids;
        else stats->resident_pq_page_ids.assign(selected_pages.begin(), selected_pages.begin() + completed_scan_pages);
        stats->n_cmps += scanned;
        stats->n_pq_dists += scanned;
        stats->pbsp_io_wait_us += (float)wait_us;
        stats->io_us += (float)wait_us;
        stats->graph_io_us += (float)wait_us;
        stats->pbsp_compute_us += (float)(elapsed_us - wait_us);
        stats->cpu_us += (float)(elapsed_us - wait_us);
        stats->pbsp_mean_inflight_requests = elapsed_us > 0 ? (float)(inflight_area / elapsed_us) : 0;
        stats->pbsp_branches = branch_count;
        stats->pbsp_branch_terminations = scheduler.merges;
        stats->pbsp_budget_merges = scheduler.budget_merges;
        stats->pbsp_duplicate_skips = scheduler.duplicate_skips;
        stats->pbsp_width_increases = scheduler.width_increases;
        stats->pbsp_sum_width_merges = scheduler.sum_width_merges;
        stats->pbsp_coverage_merges = scheduler.coverage_merges;
        stats->pbsp_critical_depth = scheduler.critical_depth;
        stats->pbsp_state_queue_inserts = scheduler.queue_inserts;
        stats->pbsp_startup_stratified_events = scheduler.startup_stratified_events;
        stats->pbsp_startup_stratified_nearest = scheduler.startup_stratified_nearest;
        stats->pbsp_startup_stratified_probes = scheduler.startup_stratified_probes;
        stats->pbsp_startup_probe_rank1 = scheduler.startup_probe_rank1;
        stats->pbsp_startup_probe_rank2 = scheduler.startup_probe_rank2;
        if (scheduler.startup_stratified_probes == 2 && stats->pbsp_startup_ids.size() >= 2)
            for (size_t p = stats->pbsp_startup_ids.size() - 2; p < stats->pbsp_startup_ids.size(); ++p)
                for (size_t rank = 0; rank < scheduler.global_queue().size(); ++rank)
                    stats->pbsp_startup_probe_final +=
                        scheduler.global_queue()[rank].id == stats->pbsp_startup_ids[p];
        stats->pbsp_rejected_new_nodes = scheduler.rejected_new_nodes;
        stats->pbsp_coverage_checks = scheduler.coverage_checks;
        stats->pbsp_known_neighbor_lookups = scheduler.known_neighbor_lookups;
        stats->pbsp_frontier_checks = scheduler.frontier_checks;
        stats->pbsp_frontier_covered_observations = scheduler.frontier_covered_observations;
        stats->pbsp_frontier_merges = scheduler.frontier_merges;
        stats->pbsp_exhaustion_merges = scheduler.exhaustion_merges;
        stats->pbsp_redundancy_merges = scheduler.redundancy_merges;
        stats->pbsp_single_pool_transitions = scheduler.single_pool_transitions;
        stats->pbsp_single_pool_plans = scheduler.single_pool_plans;
        stats->pbsp_local_queue_bypasses = scheduler.local_queue_bypasses;
        stats->pbsp_final_width = scheduler.width(scheduler.resolve(0));
        if (early_page_burst) stats->pbsp_early_burst_final_width = normal_request_budget;
        if (progressive_width) stats->pbsp_progressive_width_final = normal_request_budget;
        if (pipeann_feedback_width)
        {
            stats->pbsp_pipeann_width_eligible_batches = page_width.feedback_eligible_batches;
            stats->pbsp_pipeann_width_max_read_frontier = page_width.max_read_frontier;
            stats->pbsp_pipeann_width_feedback_in = page_width.feedback_in;
            stats->pbsp_pipeann_width_feedback_out = page_width.feedback_out;
        }
        stats->pbsp_merge_policy_aux_new_reads = merge_policy_submitted;
        stats->pbsp_first_merge_us = first_merge_us < 0 ? 0 : (float)first_merge_us;
        stats->pbsp_single_pool_enter_us = single_pool_enter_us < 0 ? 0 : (float)single_pool_enter_us;
        stats->pbsp_single_pool_active_us =
            single_pool_enter_us < 0 ? 0 : (float)(elapsed_us - single_pool_enter_us);
        if (stats->pbsp_main_feedback_submits)
            stats->pbsp_main_feedback_to_submit_us /= stats->pbsp_main_feedback_submits;
        // Submitted batches are scheduling events, not synchronous beam hops.
        stats->n_hops += stats->pbsp_batches;
        stats->pbsp_shadow_ids.clear();
        stats->pbsp_shadow_pq_dists.clear();
        stats->pbsp_shadow_phase_masks.clear();
        stats->pbsp_global_ids.clear();
        stats->pbsp_global_pq_dists.clear();
        const size_t global_capacity = scheduler.global_queue().capacity();
        for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
        {
            const auto candidate = scheduler.global_queue()[i];
            stats->pbsp_global_ids.push_back(candidate.id);
            stats->pbsp_global_pq_dists.push_back(candidate.distance);
        }
        stats->pbsp_shadow_io_final_global = 0;
        for (const auto id : shadow_io_ids)
            for (size_t i = 0; i < scheduler.global_queue().size(); ++i)
                if (scheduler.global_queue()[i].id == id)
                {
                    ++stats->pbsp_shadow_io_final_global;
                    break;
                }
        for (size_t i = global_capacity; i < scheduler.shadow_queue().size() &&
                                       i < global_capacity + _resident_pq_params.pbsp_shadow_l; ++i)
        {
            const auto candidate = scheduler.shadow_queue()[i];
            const auto *node = scheduler.find(candidate.id);
            if (node == nullptr || node->phase != ResidentPBSP::Phase::DISCOVERED) continue;
            stats->pbsp_shadow_ids.push_back(candidate.id);
            stats->pbsp_shadow_pq_dists.push_back(candidate.distance);
            stats->pbsp_shadow_phase_masks.push_back(scheduler.shadow_phase(candidate.id));
        }
    }
    num_nav_seeds = (uint32_t)seed_ids.size();
    initial_seed_inserted = !best.empty();
    if (merge_probe)
    {
        // All live requests have drained. Diagnostic reads use the original
        // otherwise-idle context, not either branch's physical ring.
        std::unordered_map<uint32_t, BranchProbeNode> fetched;
        auto fetch = [&](const std::vector<uint32_t> &batch, double &io_us) {
            assert(batch.size() == 1);
            const uint32_t id = batch[0];
            auto cached = fetched.find(id);
            if (cached == fetched.end())
            {
                std::vector<AlignedRead> probe_reads;
                probe_reads.emplace_back(get_node_sector(id) * defaults::SECTOR_LEN, stride, sector_scratch);
                Timer probe_timer;
                reader->read(probe_reads, ctx);
                io_us = probe_timer.elapsed();
                char *buf = offset_to_node(sector_scratch, id);
                const auto *adj = offset_to_node_nhood(buf);
                const uint32_t degree = adj[0];
                memcpy(data_buf, offset_to_node_coords(buf), _disk_bytes_per_point);
                BranchProbeNode node;
                node.id = id;
                node.exact_distance = _dist_cmp->compare(aligned_query_T, data_buf, (uint32_t)_aligned_dim);
                compute_dists(adj + 1, degree, dist_scratch);
                for (uint32_t j = 0; j < degree; ++j)
                    node.neighbors.emplace_back(adj[j + 1], dist_scratch[j]);
                cached = fetched.emplace(id, std::move(node)).first;
            }
            else io_us = 0;
            return std::vector<BranchProbeNode>{cached->second};
        };
        for (const auto &snapshot : merge_snapshots)
            for (const uint32_t budget : {6u, 12u, 24u})
                for (const uint32_t protection : {0u, budget})
                    stats->pbsp_merge_probes.push_back(
                        run_pbsp_merge_probe(snapshot, protection, budget * 3,
                                             maximum_width, request_limit, (uint32_t)k_search, fetch));
    }
}
#else
throw std::invalid_argument("PBSP requires io_uring");
#endif
