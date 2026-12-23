// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT license.
//
// In-memory navigation graph for the disk-resident index (port of PipeANN's
// "_mem.index" mechanism).
//
// PipeANN keeps a small in-memory Vamana graph built over a random sample of
// the base data (default 1% of the points, R=32, Lbuild=64, alpha=1.2) and uses
// it to produce Lmem approximate nearest neighbours that become the *entry
// points* of the SSD-resident beam search, replacing the single medoid seed.
// The sampled rows keep their original global ids as tags, so the ids returned
// by the navigation search can be fed straight into the disk index id2loc
// mapping.
//
// Two node representations are supported:
//   * FULL_PRECISION (PipeANN's choice): the sampled vectors are kept at full
//     precision in DRAM (dim * sizeof(T) bytes/point) and the navigation
//     search uses exact L2.
//   * PQ (this file, params.pq_encode): the sampled vectors are PQ-encoded into
//     `pq_chunks` bytes/point (pq_chunks == 0 => one chunk per dimension, i.e.
//     8 bits per coordinate) and the navigation search uses ADC/PQ distances
//     built from the same codebooks. Only codes + graph + tags stay resident;
//     the full-precision vectors are never loaded.
//
// Reference (local PipeANN snapshot):
//   include/dynamic_index.h:49,71,255-281  (kMemIndexP=0.01, build_mem, save)
//   include/ssd_index.h:40                 (mem_index_ navigation graph)
//   src/search/beam_search.cpp:80-87       (seeding, mem_L==0 -> medoid)
//   src/search/pipe_search_common.h:186-193
// PipeANN OSDI'25: 1% sample, R=32, Lmem=10, 2.4GB for SIFT1B.

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "index.h"
#include "neighbor.h"
#include "parameters.h"
#include "pq.h"
#include "progressive_nav_search.h"

namespace diskann
{

/**
 * Parameters for building the in-memory navigation graph.
 * Defaults follow PipeANN's navigation index (R=32, Lbuild=64, C=750,
 * alpha=1.2, saturate_graph=true, 1% Bernoulli sample).
 * sampling_rate == 0 means "do not build".
 */
struct NavGraphBuildParams
{
    double sampling_rate = 0.01;       // fraction of base points kept (PipeANN: 0.01)
    uint64_t max_nav_points = 0;       // optional hard cap on the number of nav points (0 = no cap)
    uint32_t R = 32;                   // max degree of the navigation graph (PipeANN: 32)
    uint32_t build_L = 64;             // build list size (PipeANN: 64)
    uint32_t max_occlusion_size = 750; // C (PipeANN: 750)
    float alpha = 1.2f;                // (PipeANN: 1.2)
    bool saturate_graph = true;        // (PipeANN: true)
    uint32_t num_threads = 0;          // 0 -> omp_get_num_procs()
    uint32_t nav_search_L = 10;        // Lmem: search list used to produce entry points (PipeANN: 10)
    // Store the navigation nodes as PQ codes instead of full-precision vectors.
    bool pq_encode = false;
    uint32_t pq_chunks = 0; // 0 => one chunk per dimension (dim bytes/point)
};

inline bool nav_graph_enabled(const NavGraphBuildParams &params)
{
    return params.sampling_rate > 0.0;
}

/**
 * Navigation graph whose resident node representation is PQ codes: `num_chunks`
 * bytes per sampled point (num_chunks == dim => 8 bits per coordinate) plus the
 * Vamana adjacency (CSR) and the global-id tags. Query-time navigation uses
 * ADC distances from the codebooks in `pq_table`.
 */
template <typename T> class PQNavGraph
{
  public:
    PQNavGraph() = default;

    uint64_t num_points = 0;
    uint64_t dim = 0;
    uint64_t num_chunks = 0;
    uint32_t max_degree = 0;
    uint32_t start = 0;
    uint64_t mem_bytes = 0;            // codes + CSR graph + tags + codebooks
    uint64_t per_thread_scratch_bytes = 0; // one ADC lookup table (256 * num_chunks floats) per search thread

    std::vector<uint32_t> tags;          // global point ids of the sampled rows
    std::vector<uint8_t> codes;          // num_points * num_chunks
    std::vector<uint32_t> nhood_offsets; // num_points + 1
    std::vector<uint32_t> nhoods;        // CSR edge array
    // The table's query helpers are logically const but not marked const upstream.
    mutable diskann::FixedChunkPQTable pq_table;

    /** Greedy in-memory search over the PQ codes; returns the number of tags written (<= K). */
    size_t search(const T *query, uint32_t K, uint32_t L, uint32_t *out_tags, float *out_dists) const;
};

/** A loaded navigation graph: either a full-precision Index or a PQ-encoded graph. */
template <typename T> struct NavGraph
{
    enum class Mode
    {
        FULL_PRECISION,
        PQ
    };

    Mode mode = Mode::FULL_PRECISION;
    std::shared_ptr<diskann::Index<T, uint32_t>> index; // Mode::FULL_PRECISION
    std::shared_ptr<PQNavGraph<T>> pq;                  // Mode::PQ
    uint64_t num_points = 0;                            // number of sampled points
    uint64_t dim = 0;                                   // dimensionality (pre-processed space)
    uint64_t mem_bytes = 0;                             // resident DRAM (incl. per-thread scratch)
};

// The navigation graph is immutable for the lifetime of a serving query. The
// supplied query is already L2-preprocessed and aligned by PQFlashIndex.
template <typename T> class NavGraphCursor
{
  public:
    NavGraphCursor(const NavGraph<T> &nav, const T *query, uint32_t width,
                   bool batch_grow = false, std::vector<Neighbor> *grow_scratch = nullptr) : _nav(nav)
    {
        if (nav.mode != NavGraph<T>::Mode::FULL_PRECISION || !nav.index ||
            nav.index->_dist_metric != diskann::Metric::L2)
            throw std::invalid_argument("Progressive navigation currently requires full-precision L2 navigation");
        auto *index = nav.index.get();
        _search = std::make_unique<ProgressiveNavSearch>(width, index->get_init_ids(),
            [index](uint32_t id) -> const std::vector<uint32_t> & {
                return index->_graph_store->get_neighbours(id);
            },
            [index, query](uint32_t id) { return index->_data_store->get_distance(query, id); },
            batch_grow, grow_scratch);
    }
    ProgressiveNavSearch &search() { return *_search; }
    // Build once at load time, using the same tag-presence rules as results().
    static std::vector<uint32_t> make_page_map(const NavGraph<T> &nav,
        const std::vector<uint32_t> &nav_ids, const std::vector<uint32_t> &nav_pages, uint32_t max_fanout)
    {
        if (nav.mode != NavGraph<T>::Mode::FULL_PRECISION || !nav.index || !max_fanout ||
            nav_pages.size() != nav_ids.size() * (size_t)max_fanout)
            throw std::invalid_argument("Invalid navigation page map inputs");
        std::vector<uint32_t> map(nav.num_points, UINT32_MAX);
        const auto &tags = nav.index->_location_to_tag;
        for (auto pos = tags.find_first(); pos.is_valid(); pos = tags.find_next(pos))
        {
            const uint32_t tag = tags.get(pos);
            const auto found = std::lower_bound(nav_ids.begin(), nav_ids.end(), tag);
            if (found == nav_ids.end() || *found != tag)
                throw std::invalid_argument("Navigation node has no PQ-ID page mapping");
            if (map.size() <= pos._key) map.resize(pos._key + 1, UINT32_MAX);
            map[pos._key] = nav_pages[(size_t)(found - nav_ids.begin()) * max_fanout];
        }
        return map;
    }
    size_t results(std::vector<uint32_t> &tags, std::vector<float> &distances) const
    {
        tags.clear(); distances.clear();
        const auto &pool = _search->pool();
        for (size_t i = 0; i < pool.size(); ++i)
        {
            uint32_t tag;
            if (_nav.index->_location_to_tag.try_get(pool[i].id, tag))
            {
                tags.push_back(tag);
                distances.push_back(pool[i].distance);
            }
        }
        return tags.size();
    }
  private:
    const NavGraph<T> &_nav;
    std::unique_ptr<ProgressiveNavSearch> _search;
};

/** Resident DRAM (bytes) of a full-precision nav graph: vectors + graph + tag maps. */
DISKANN_DLLEXPORT uint64_t estimate_nav_graph_mem(uint64_t num_points, uint64_t dim, uint64_t data_type_size,
                                                  uint32_t R);

/** Resident DRAM (bytes) of a PQ nav graph: codes + graph + tags + codebooks. */
DISKANN_DLLEXPORT uint64_t estimate_pq_nav_graph_mem(uint64_t num_points, uint64_t num_chunks, uint32_t R);

/**
 * Builds a navigation graph over a Bernoulli sample of `base_file` (which must
 * be the *pre-processed* base data, i.e. the file the disk index was built
 * from) and writes it as standard DiskANN memory-index artifacts:
 *
 *   <nav_prefix>        graph (Vamana format: size, max_degree, start, frozen)
 *   <nav_prefix>.data   sampled vectors (bin, full precision)
 *   <nav_prefix>.tags   global row ids of the sampled vectors (bin, uint32)
 *   <nav_prefix>.del    empty delete list
 *
 * With params.pq_encode == true it additionally writes
 *   <nav_prefix>.pq_pivots.bin       PQ codebooks (256 centres per chunk)
 *   <nav_prefix>.pq_compressed.bin   PQ codes (num_points * pq_chunks bytes)
 * so the same graph can be searched either at full precision (load_nav_graph,
 * reads .data) or from the codes (load_pq_nav_graph, never reads .data).
 *
 * @return number of navigation points (0 when disabled).
 */
template <typename T>
DISKANN_DLLEXPORT uint64_t build_nav_graph(const std::string &base_file, const std::string &nav_prefix,
                                           const NavGraphBuildParams &params);

/**
 * Builds a navigation graph from an explicit sampled-data file and its
 * original-row-id file. The sampled data must use the same pre-processed
 * vector space as the disk index, and the ids file must contain one uint32
 * global row id per sampled vector.
 */
template <typename T>
DISKANN_DLLEXPORT uint64_t build_nav_graph_from_sample(const std::string &sample_data_file,
                                                       const std::string &sample_id_file,
                                                       const std::string &nav_prefix,
                                                       const NavGraphBuildParams &params);

/**
 * Loads the full-precision artifacts produced by build_nav_graph() into DRAM.
 * `search_L` sizes the per-thread search scratch (>= nav L used at query time).
 */
template <typename T>
DISKANN_DLLEXPORT NavGraph<T> load_nav_graph(const std::string &nav_prefix, uint32_t num_threads, uint32_t search_L);

/**
 * Loads the PQ-encoded navigation graph (<nav_prefix> graph + .tags +
 * .pq_compressed.bin + .pq_pivots.bin) into DRAM. `num_threads` is used to size
 * the per-thread ADC lookup tables.
 */
template <typename T>
DISKANN_DLLEXPORT NavGraph<T> load_pq_nav_graph(const std::string &nav_prefix, uint32_t num_threads);

/** True if the PQ artifacts of `nav_prefix` exist. */
DISKANN_DLLEXPORT bool pq_nav_graph_available(const std::string &nav_prefix);

/** Uniform search entry point for both navigation-graph modes. Returns #results written (<= K). */
template <typename T>
DISKANN_DLLEXPORT size_t nav_graph_search(const NavGraph<T> &nav, const T *query, uint32_t K, uint32_t L,
                                          uint32_t *out_tags, float *out_dists);

} // namespace diskann
