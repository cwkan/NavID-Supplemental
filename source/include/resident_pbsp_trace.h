// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.

#pragma once

#include <cstdint>
#include <limits>

namespace diskann
{

struct ResidentPBSPPageChunkEvent
{
    uint32_t page_index = 0, page_id = 0;
    uint64_t offset = 0, count = 0;
    uint32_t admitted = 0;
    bool live = false;
    double begin_us = 0, end_us = 0;
};

struct ResidentPBSPNavRoundEvent
{
    uint32_t stage = 0; // 0: start wider navigation, 1: publish settled results
    uint32_t target = 0, pending = 0, scanned_pages = 0, queued_pages_before = 0, new_pages = 0;
    uint64_t scored = 0, expanded = 0;
    double elapsed_us = 0;
    uint32_t result_count = 0, ordered_results = 0;
};

struct ResidentPBSPNavGainEvent
{
    uint32_t target = 0, begin_page = 0, end_page = 0;
    uint64_t admitted = 0;
    bool stopped = false;
    double elapsed_us = 0;
};

struct ResidentPBSPNavQuantumEvent
{
    uint32_t target_before = 0, target_after = 0, pending = 0;
    uint32_t ready_entry = 0, ready_exit = 0, samples = 0;
    uint32_t first_ready_id = UINT32_MAX;
    int observer_cpu = -1;
    double begin_us = 0, end_us = 0;
    double grow_begin_us = -1, grow_end_us = -1;
    double expand_begin_us = -1, expand_end_us = -1;
    double publish_begin_us = -1, publish_end_us = -1;
    double cq_ready_lower_us = -1, cq_ready_upper_us = -1;
    double exposed_lower_us = 0, exposed_upper_us = 0, probe_overhead_us = 0;
};

struct ResidentPBSPPageAnchorEvent
{
    uint32_t page = 0, id = 0, scanned_pages = 0;
    uint32_t phase_before = 0; // 0/1/2: discovered/issued/expanded; 3: previously unknown
    bool result_added = false;
    float pq_distance = 0, exact_distance = 0;
    double elapsed_us = 0;
};

struct ResidentPBSPWidthEvent
{
    uint32_t scanned_pages = 0, width_before = 0, width_after = 0;
    uint32_t pending_before = 0, pending_after = 0, issued = 0;
    uint32_t shortfall_reason = 0; // 0: issued, 1: frontier empty, 2: IO limit/error, 3: physical capacity
    double elapsed_us = 0;
    uint32_t source = 0; // 0: completed page; 1: PipeANN feedback batch
    uint32_t max_read_frontier = 0;
    uint64_t feedback_in = 0, feedback_out = 0;
};

struct ResidentPBSPGlobalLEvictionEvent
{
    uint64_t sequence = 0;
    uint32_t evicted_id = 0;
    uint32_t admitted_id = 0;
    uint32_t parent_id = (std::numeric_limits<uint32_t>::max)();
    uint32_t page_index = (std::numeric_limits<uint32_t>::max)();
    uint8_t trigger_source = 0;
    uint8_t evicted_source_mask = 0;
    uint8_t admitted_source_mask = 0;
    uint8_t evicted_phase = 0;
    uint8_t admitted_phase = 0;
    bool page_scan_active = false;
    double elapsed_us = 0;
    float evicted_pq_distance = 0;
    float admitted_pq_distance = 0;
};

struct ResidentAdjacencyEvent
{
    uint32_t owner = 0, degree = 0, kind = 0; // 1: demanded feedback; 2: proactive row start
    double begin_us = 0, end_us = 0;
};

} // namespace diskann
