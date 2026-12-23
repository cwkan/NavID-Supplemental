#include <boost/program_options.hpp>
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <filesystem>
#include <memory>
#include <set>
#include <stdexcept>
#include <vector>

#include "resident_pq_pages.h"
#include "timer.h"
#include "utils.h"
#include "vamana_graph_view.h"
#include "tsl/robin_set.h"
#include "fullprecision_fbin_view.h"
#include "bounded_pqid_input.h"

#include <algorithm>
#include <atomic>
#include <numeric>
#include <omp.h>
#include <sys/resource.h>

namespace {
uint64_t process_read_bytes()
{
    std::ifstream in("/proc/self/io");
    std::string field;
    uint64_t value;
    while (in >> field >> value) if (field == "read_bytes:") return value;
    return 0;
}
long process_major_faults()
{
    struct rusage usage{};
    return getrusage(RUSAGE_SELF, &usage) == 0 ? usage.ru_majflt : 0;
}
}

namespace
{
constexpr uint64_t resident_pq_pages_magic = 0x3150474451495052ULL; // RPQIDGP1
constexpr uint64_t resident_pq_pages_version = 2;
}

int main(int argc, char **argv)
{
    try
    {
    namespace po = boost::program_options;
    std::string index_prefix, nav_prefix, graph_path, output;
    uint32_t ids_per_page = 1024;
    uint32_t third_hop_branches = 16;
    uint32_t threads = 24;
    uint32_t chunk_pages = 4096;
    bool resume = false;
    bool full_precision = false;
    std::string base_file, stats_output, candidate_dump, data_type;
    std::string mmap_access;
    bool sort_full_precision_candidates = true;
    uint32_t nav_limit = 0;
    std::string input_mode, pq_hash_receipt;
    uint32_t input_cache_mb = 256, input_workspace_mb = 256, input_batch_pages = 64;
    bool input_resident_pq = false;
    uint32_t input_memory_mb = 0;
    uint32_t input_read_stripes = 64;

    po::options_description options(
        "Build anchor-neighborhood resident PQ-ID pages with bounded output buffering");
    options.add_options()
        ("help,h", "Show options")
        ("index_prefix", po::value<std::string>(&index_prefix)->required(), "Existing search-PQ prefix")
        ("nav_prefix", po::value<std::string>(&nav_prefix)->required(), "Navigation graph prefix (.tags used)")
        ("graph_path", po::value<std::string>(&graph_path), "Raw Vamana adjacency file (legacy input mode)")
        ("output", po::value<std::string>(&output)->required(), "Final resident ID-page artifact")
        ("ids_per_page", po::value<uint32_t>(&ids_per_page)->default_value(1024), "IDs per page")
        ("third_hop_branches", po::value<uint32_t>(&third_hop_branches)->default_value(16),
         "PQ-nearest second-hop nodes expanded in anchor-neighborhood construction")
        ("threads,T", po::value<uint32_t>(&threads)->default_value(24), "Build threads")
        ("chunk_pages", po::value<uint32_t>(&chunk_pages)->default_value(4096),
         "Maximum completed pages per output flush; bounded input can use a wider gather window")
        ("resume", po::bool_switch(&resume), "Resume an existing page-aligned .partial output")
        ("full_precision_selection", po::bool_switch(&full_precision),
         "Keep the original PQ-guided candidate pool; select IDs with original-vector L2")
        ("base_file", po::value<std::string>(&base_file), "Original-vector bin, full-precision selection only")
        ("data_type", po::value<std::string>(&data_type)->default_value("float"),
         "Original-vector type: float, uint8 or int8; default preserves float32 selection")
        ("stats_output", po::value<std::string>(&stats_output), "Construction JSON for either metric; required in full-precision mode")
        ("nav_limit", po::value<uint32_t>(&nav_limit)->default_value(0),
         "0: all anchors; otherwise evenly spaced diagnostic anchors only (not a production asset)")
        ("candidate_dump", po::value<std::string>(&candidate_dump),
         "Diagnostic candidate-pool binary; requires 1<=nav_limit<=8192")
        ("mmap_access", po::value<std::string>(&mmap_access)->default_value("random"),
         "random: sequential graph-offset scan then random graph/vector reads; default: legacy kernel advice")
        ("sort_full_precision_candidates", po::value<bool>(&sort_full_precision_candidates)->default_value(true),
         "Read original-vector candidates in ID order; keep the original candidate pool and final L2 ordering")
        ("input_mode", po::value<std::string>(&input_mode)->default_value("legacy"),
         "legacy: resident PQ and raw-graph offsets; bounded: fixed-record disk graph and batched pread inputs")
        ("input_cache_mb", po::value<uint32_t>(&input_cache_mb)->default_value(256), "Total bounded PQ/graph/vector cache MiB")
        ("input_workspace_mb", po::value<uint32_t>(&input_workspace_mb)->default_value(256), "Bounded input wave workspace MiB")
        ("input_batch_pages", po::value<uint32_t>(&input_batch_pages)->default_value(64), "Input gather wave size; independent of output chunk_pages")
        ("input_resident_pq", po::bool_switch(&input_resident_pq), "Load PQ codes once within an explicit memory budget; graph/vector inputs stay bounded")
        ("input_memory_mb", po::value<uint32_t>(&input_memory_mb)->default_value(0), "Planned PQ/cache/workspace budget including 512 MiB runtime reserve (0: unspecified)")
        ("input_read_stripes", po::value<uint32_t>(&input_read_stripes)->default_value(64), "Independent cache lock stripes (1..4096); affects input concurrency only")
        ("pq_code_hash_receipt", po::value<std::string>(&pq_hash_receipt),
         "Optional validated PQ fingerprint with exact file identity, avoiding a repeated full PQ hash scan");

    po::variables_map args;
    po::store(po::parse_command_line(argc, argv, options), args);
    if (args.count("help"))
    {
        std::cout << options << '\n';
        return 0;
    }
    po::notify(args);
    if (!threads || !chunk_pages || ids_per_page < 2)
        throw std::invalid_argument("Positive threads/chunk_pages and ids_per_page>=2 are required");
    if (data_type != "float" && data_type != "uint8" && data_type != "int8")
        throw std::invalid_argument("data_type must be float, uint8 or int8");
    if (mmap_access != "random" && mmap_access != "default")
        throw std::invalid_argument("mmap_access must be random or default");
    const bool bounded = input_mode == "bounded";
    if ((input_mode != "legacy" && !bounded) ||
        (!bounded && graph_path.empty()) || (!bounded && !pq_hash_receipt.empty()))
        throw std::invalid_argument("Invalid input_mode; legacy input requires graph_path and no PQ receipt");
    if (bounded && (input_cache_mb < 4 || input_cache_mb > 65536 || input_workspace_mb < 4 ||
                    input_workspace_mb > 65536 || !input_batch_pages || input_batch_pages > 8192))
        throw std::invalid_argument("Invalid bounded cache/workspace/batch budget");
    if ((!bounded && (input_resident_pq || input_memory_mb)) || (input_resident_pq && !input_memory_mb))
        throw std::invalid_argument("Resident PQ requires bounded input and an explicit input_memory_mb budget");
    if (!input_read_stripes || input_read_stripes > 4096)
        throw std::invalid_argument("input_read_stripes must be in 1..4096");
    if (full_precision && (base_file.empty() || stats_output.empty()))
        throw std::invalid_argument("Full-precision mode needs base_file/stats_output");
    if (full_precision && resume && (!bounded || !candidate_dump.empty()))
        throw std::invalid_argument("Full-precision resume requires bounded input and no candidate dump");
    if (resume && !candidate_dump.empty())
        throw std::invalid_argument("Candidate dumps require a fresh build, for either selection metric");
    if (!full_precision && !base_file.empty())
        throw std::invalid_argument("base_file requires full_precision_selection");
    if (!candidate_dump.empty() && (!nav_limit || nav_limit > 8192))
        throw std::invalid_argument("Candidate dump is limited to explicit <=8192-anchor diagnostics");
    std::set<std::string> destinations;
    for (const auto &path : {output, output + ".partial", stats_output, candidate_dump})
        if (!path.empty() && !destinations.insert(std::filesystem::weakly_canonical(path).string()).second)
            throw std::invalid_argument("Output paths collide");
    for (const auto &path : {stats_output, candidate_dump})
        if (!path.empty() && file_exists(path)) throw std::runtime_error("Refusing output collision: " + path);

    if (file_exists(output))
        throw std::runtime_error("Refusing to replace existing resident PQ output: " + output);
    const std::string partial = output + ".partial";
    if (file_exists(partial) && !resume)
        throw std::runtime_error("Refusing to replace existing partial resident PQ output: " + partial);
    if (full_precision && resume && !file_exists(partial))
        throw std::runtime_error("Full-precision resume requires an existing partial output");

    diskann::Timer startup_timer;
    const uint64_t startup_reads = process_read_bytes();
    std::unique_ptr<uint8_t[]> codes;
    std::unique_ptr<uint32_t[]> tags;
    size_t n, chunks, anchors, tag_dim;
    if (bounded) diskann::get_bin_metadata(index_prefix + "_pq_compressed.bin", n, chunks);
    else diskann::load_bin<uint8_t>(index_prefix + "_pq_compressed.bin", codes, n, chunks);
    diskann::load_bin<uint32_t>(nav_prefix + ".tags", tags, anchors, tag_dim);
    diskann::cout << "[anchor-pq-pages-stream] PQ/tags loaded startup_sec="
                  << startup_timer.elapsed()/1e6 << std::endl;
    assert(tag_dim == 1);

    size_t pq_rows, dim;
    diskann::get_bin_metadata(index_prefix + "_pq_pivots.bin", pq_rows, dim, METADATA_SIZE);
    assert(pq_rows == 256);
    std::unique_ptr<diskann::FullPrecisionFbinView> base;
    if (full_precision && !bounded)
    {
        base = std::make_unique<diskann::FullPrecisionFbinView>(base_file, data_type, mmap_access == "random");
        if (base->n != n || base->dim != dim)
            throw std::runtime_error("Original vectors do not match search-PQ dimensions");
    }

    diskann::FixedChunkPQTable table;
    table.load_pq_centroid_bin((index_prefix + "_pq_pivots.bin").c_str(), chunks);
    std::unique_ptr<diskann::VamanaGraphView> raw_graph;
    std::unique_ptr<diskann::BoundedPQIDInput> bounded_input;
    if (bounded) {
        if (!n || n > UINT32_MAX || !chunks || chunks > UINT32_MAX || !dim || dim > UINT32_MAX)
            throw std::runtime_error("Unsupported bounded input dimensions");
        bounded_input = std::make_unique<diskann::BoundedPQIDInput>(index_prefix, base_file, data_type,
            n, dim, chunks, input_cache_mb, input_workspace_mb, input_resident_pq, input_memory_mb, input_read_stripes);
    } else raw_graph = std::make_unique<diskann::VamanaGraphView>(graph_path, static_cast<uint32_t>(n), mmap_access == "random");
    diskann::cout << "[anchor-pq-pages-stream] graph offsets loaded startup_sec="
                  << startup_timer.elapsed()/1e6 << " input_mode=" << input_mode << " mmap_access=" << mmap_access << std::endl;

    std::vector<uint32_t> nav_ids(tags.get(), tags.get() + anchors);
    std::sort(nav_ids.begin(), nav_ids.end());
    if (nav_ids.empty() || nav_ids.back() >= n ||
        std::adjacent_find(nav_ids.begin(), nav_ids.end()) != nav_ids.end())
        throw std::runtime_error("Navigation tags are empty, duplicated, or outside the dataset");
    const uint64_t source_anchors = anchors;
    if (nav_limit && nav_limit < anchors)
    {
        std::vector<uint32_t> selected;
        for (uint64_t i = 0; i < nav_limit; ++i) selected.push_back(nav_ids[i * anchors / nav_limit]);
        nav_ids.swap(selected);
        anchors = nav_ids.size();
    }
    const uint64_t stored_ids = static_cast<uint64_t>(anchors) * ids_per_page;
    const uint64_t code_hash = bounded ? bounded_input->code_hash(pq_hash_receipt) :
        diskann::resident_pq_code_hash(codes.get(), static_cast<uint64_t>(n) * chunks);
    const double startup_seconds = startup_timer.elapsed()/1e6;
    const uint64_t startup_read_bytes = process_read_bytes()-startup_reads;
    diskann::cout << "[anchor-pq-pages-stream] startup complete sec=" << startup_seconds
                  << " read_GiB=" << startup_read_bytes/double(1ULL<<30) << std::endl;
    const std::array<uint64_t, 9> header{resident_pq_pages_magic,
                                         resident_pq_pages_version,
                                         n,
                                         dim,
                                         chunks,
                                         ids_per_page,
                                         1,
                                         code_hash,
                                         anchors};
    const uint64_t total_pages = anchors;
    const uint64_t compute_window_pages = bounded ? std::max(chunk_pages, input_batch_pages) : chunk_pages;
    const uint64_t header_bytes = sizeof(header) + sizeof(stored_ids);
    const uint64_t page_bytes = static_cast<uint64_t>(ids_per_page) * sizeof(uint32_t);
    const uint64_t page_payload_bytes = total_pages * page_bytes;
    const uint64_t tail_bytes = static_cast<uint64_t>(anchors) * sizeof(uint32_t) * 2;
    uint64_t start_page = 0;
    bool tail_written = false;
    uint64_t full_precision_candidates = 0;
    uint64_t build_read_bytes = 0;
    long build_major_faults = 0;
    double build_seconds = 0;
    std::ofstream diagnostic;
    if (!candidate_dump.empty())
    {
        diagnostic.open(candidate_dump, std::ios::binary);
        const std::array<uint64_t, 4> meta{0x31444e414350464cULL, n, dim, anchors};
        diagnostic.write((const char *)meta.data(), sizeof(meta));
        if (!diagnostic) throw std::runtime_error("Cannot write diagnostic candidate header");
    }

    if (file_exists(partial))
    {
        if (!resume) throw std::runtime_error("Partial page file requires --resume");
        std::ifstream existing(partial, std::ios::binary);
        if (!existing) throw std::runtime_error("Cannot open partial page file");
        existing.seekg(0, std::ios::end);
        const uint64_t existing_bytes = static_cast<uint64_t>(existing.tellg());
        if (existing_bytes < header_bytes) throw std::runtime_error("Partial page header is truncated");
        existing.seekg(0);
        std::array<uint64_t, 9> existing_header{};
        uint64_t existing_stored_ids = 0;
        existing.read(reinterpret_cast<char *>(existing_header.data()), sizeof(existing_header));
        existing.read(reinterpret_cast<char *>(&existing_stored_ids), sizeof(existing_stored_ids));
        if (!existing || existing_header != header || existing_stored_ids != stored_ids)
            throw std::runtime_error("Partial page header does not match current inputs");
        const uint64_t payload_bytes = existing_bytes - header_bytes;
        if (!(payload_bytes == page_payload_bytes ||
              (payload_bytes < page_payload_bytes && payload_bytes % page_bytes == 0) ||
              payload_bytes == page_payload_bytes + tail_bytes))
            throw std::runtime_error("Partial page payload is not page aligned or has an invalid length");
        if (payload_bytes == page_payload_bytes + tail_bytes)
        {
            start_page = total_pages;
            tail_written = true;
        }
        else
            start_page = payload_bytes / page_bytes;
        diskann::cout << "[anchor-pq-pages-stream] resuming at page " << start_page << "/"
                      << total_pages << " partial_bytes=" << existing_bytes << std::endl;
    }
    else
    {
        std::ofstream out(partial, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot create page output header");
        out.write(reinterpret_cast<const char *>(header.data()), sizeof(header));
        out.write(reinterpret_cast<const char *>(&stored_ids), sizeof(stored_ids));
        assert(out.good());
    }

    if (!tail_written)
    {
        std::ofstream out(partial, std::ios::binary | std::ios::app);
        assert(out.good());
        diskann::Timer timer;
        const uint64_t initial_reads = process_read_bytes();
        const long initial_faults = process_major_faults();
        std::atomic<uint64_t> total_candidates{0};
        for (uint64_t begin = start_page; begin < total_pages; begin += compute_window_pages)
        {
            const uint64_t end = std::min<uint64_t>(begin + compute_window_pages, total_pages);
            const uint64_t pages_in_chunk = end - begin;
            std::vector<uint32_t> chunk_ids(pages_in_chunk * ids_per_page);
            std::vector<std::vector<uint32_t>> diagnostic_ids(candidate_dump.empty() ? 0 : pages_in_chunk);
            std::atomic<bool> failed{false};
            std::string error;

            if (bounded) {
                total_candidates.fetch_add(bounded_input->build_pages(nav_ids, begin, end, ids_per_page,
                    third_hop_branches, threads, input_batch_pages, table, chunk_ids, diagnostic_ids, full_precision));
            } else {
            const auto &graph = *raw_graph;
#pragma omp parallel num_threads(threads)
            {
                std::vector<float> centre(dim), lut(256 * chunks);
                tsl::robin_set<uint32_t> seen;
                std::vector<std::pair<float, uint32_t>> candidates, second_hop;
                std::vector<std::pair<double, uint32_t>> full_distances;
                std::vector<uint32_t> first_hop;
                std::vector<uint32_t> full_ids;
                seen.reserve(8192);
                candidates.reserve(8192);
                second_hop.reserve(8192);
                first_hop.reserve(graph.max_degree);

#pragma omp for schedule(dynamic, 64)
                for (int64_t page = static_cast<int64_t>(begin); page < static_cast<int64_t>(end); ++page)
                {
                    if (failed.load()) continue;
                    try
                    {
                    const uint32_t anchor = nav_ids[page];
                    seen.clear();
                    seen.insert(anchor);
                    candidates.clear();
                    second_hop.clear();
                    first_hop.clear();
                    table.inflate_vector_in_pq_space(codes.get() + static_cast<uint64_t>(anchor) * chunks, centre.data());
                    table.populate_chunk_distances(centre.data(), lut.data());

                    auto append = [&](uint32_t id, bool second) {
                        if (id >= n) throw std::runtime_error("Graph endpoint outside dataset");
                        if (!seen.insert(id).second)
                            return;
                        const uint8_t *code = codes.get() + static_cast<uint64_t>(id) * chunks;
                        float distance = 0;
                        for (uint32_t chunk = 0; chunk < chunks; ++chunk)
                            distance += lut[256 * chunk + code[chunk]];
                        candidates.emplace_back(distance, id);
                        if (second)
                            second_hop.emplace_back(distance, id);
                    };

                    graph.for_each_neighbor(anchor, [&](uint32_t id) {
                        first_hop.push_back(id);
                        append(id, false);
                    });
                    for (uint32_t id : first_hop)
                        graph.for_each_neighbor(id, [&](uint32_t next) { append(next, true); });

                    const size_t branches = std::min<size_t>(third_hop_branches, second_hop.size());
                    std::partial_sort(second_hop.begin(), second_hop.begin() + branches, second_hop.end());
                    for (size_t i = 0; i < branches; ++i)
                        graph.for_each_neighbor(second_hop[i].second, [&](uint32_t id) { append(id, false); });

                    for (size_t head = 0; candidates.size() + 1 < ids_per_page && head < candidates.size(); ++head)
                    {
                        const uint32_t id = candidates[head].second;
                        graph.for_each_neighbor(id, [&](uint32_t next) { append(next, false); });
                    }
                    if (candidates.size() + 1 < ids_per_page)
                        throw std::runtime_error("Reachable candidate pool cannot fill page");
                    total_candidates.fetch_add(candidates.size(), std::memory_order_relaxed);
                    uint32_t *ids = chunk_ids.data() + (page - begin) * ids_per_page;
                    ids[0] = anchor;
                    if (!candidate_dump.empty())
                        for (const auto &candidate : candidates)
                            diagnostic_ids[page - begin].push_back(candidate.second);
                    if (full_precision)
                    {
                        full_distances.clear();
                        full_distances.reserve(candidates.size());
                        full_ids.clear();
                        for (const auto &candidate : candidates) full_ids.push_back(candidate.second);
                        if (sort_full_precision_candidates) std::sort(full_ids.begin(), full_ids.end());
                        for (auto id : full_ids)
                            full_distances.emplace_back(base->distance(anchor, id), id);
                        std::partial_sort(full_distances.begin(), full_distances.begin() + ids_per_page - 1,
                                          full_distances.end());
                        for (uint32_t i = 1; i < ids_per_page; ++i) ids[i] = full_distances[i - 1].second;
                    }
                    else
                    {
                        std::partial_sort(candidates.begin(), candidates.begin() + ids_per_page - 1, candidates.end());
                        for (uint32_t i = 1; i < ids_per_page; ++i) ids[i] = candidates[i - 1].second;
                    }
                    }
                    catch (const std::exception &e)
                    {
#pragma omp critical(full_precision_page_error)
                        { if (!failed.exchange(true)) error = e.what(); }
                    }
                }
            }
            }
            if (failed) throw std::runtime_error(error);
            if (!candidate_dump.empty())
                for (uint64_t p = begin; p < end; ++p)
                {
                    const auto &pool = diagnostic_ids[p - begin];
                    const std::array<uint32_t, 3> meta{(uint32_t)p, nav_ids[p], (uint32_t)pool.size()};
                    diagnostic.write((const char *)meta.data(), sizeof(meta));
                    diagnostic.write((const char *)pool.data(), pool.size() * 4);
                }

            // Input locality is independent of the on-disk flush/checkpoint
            // size. A larger input window only needs a small ID output buffer.
            for (uint64_t flush_begin = begin; flush_begin < end; flush_begin += chunk_pages) {
            const auto flush_end = std::min<uint64_t>(flush_begin+chunk_pages, end);
            out.write(reinterpret_cast<const char *>(chunk_ids.data()+(flush_begin-begin)*ids_per_page),
                      static_cast<std::streamsize>((flush_end-flush_begin)*ids_per_page*sizeof(uint32_t)));
            out.flush();
            if (!out || (!candidate_dump.empty() && !diagnostic))
                throw std::runtime_error("Cannot write page chunk/candidate diagnostic");
            diskann::cout << "[anchor-pq-pages-stream] wrote " << flush_end << "/" << total_pages << " pages"
                          << " elapsed_sec=" << timer.elapsed() / 1e6
                          << " read_GiB=" << (process_read_bytes()-initial_reads)/double(1ULL<<30)
                          << " major_faults=" << process_major_faults()-initial_faults << std::endl;
            }
        }
        out.write(reinterpret_cast<const char *>(nav_ids.data()),
                  static_cast<std::streamsize>(nav_ids.size() * sizeof(uint32_t)));
        std::vector<uint32_t> nav_pages(anchors);
        std::iota(nav_pages.begin(), nav_pages.end(), 0);
        out.write(reinterpret_cast<const char *>(nav_pages.data()),
                  static_cast<std::streamsize>(nav_pages.size() * sizeof(uint32_t)));
        out.close();
        if (!out) throw std::runtime_error("Cannot finish page routing tail");
        full_precision_candidates = total_candidates.load();
        build_seconds = timer.elapsed()/1e6;
        build_read_bytes = process_read_bytes()-initial_reads;
        build_major_faults = process_major_faults()-initial_faults;
    }

    if (full_precision || bounded || !stats_output.empty())
    {
        if (std::filesystem::file_size(partial) != header_bytes + page_payload_bytes + tail_bytes)
            throw std::runtime_error("Incomplete page artifact before publication");
        if (link(partial.c_str(), output.c_str()) != 0)
            throw std::runtime_error("Cannot publish complete artifact without replacing an existing path");
        if (unlink(partial.c_str()) != 0) throw std::runtime_error("Published artifact but could not remove partial link");
        if (!stats_output.empty()) {
        std::ofstream stats(stats_output);
        const std::string metric = full_precision ? "original_"+(data_type == "float" ? std::string("float32") : data_type)+
            "_squared_L2_float64_accumulation" : "anchor_reconstructed_PQ_ADC_float32_accumulation";
        stats << "{\n  \"selection_metric\": \"" << metric << "\","
              << "\n  \"base_data_type\": \"" << (full_precision ? data_type : "not_used") << "\","
              << "\n  \"disk_vector_data_type\": \"" << data_type << "\","
              << "\n  \"candidate_generation\": \"unchanged_PQ_guided_1hop_2hop_nearest16_3hop_sparse_BFS\","
              << "\n  \"global_exact_knn\": false,\n  \"query_or_gt_used\": false,"
              << "\n  \"source_anchors\": " << source_anchors << ",\n  \"pages\": " << anchors
              << ",\n  \"diagnostic_subset\": " << (anchors < source_anchors ? "true" : "false")
              << ",\n  \"ids_per_page\": " << ids_per_page
              << ",\n  \"third_hop_branches\": " << third_hop_branches
              << ",\n  \"mmap_access\": \"" << mmap_access << "\""
              << ",\n  \"input_mode\": \"" << input_mode << "\""
              << ",\n  \"input_cache_bytes\": " << (bounded ? bounded_input->cache_bytes() : 0)
              << ",\n  \"input_pq_resident_bytes\": " << (bounded ? bounded_input->pq_resident_bytes() : 0)
              << ",\n  \"input_memory_mb\": " << input_memory_mb
              << ",\n  \"input_read_stripes\": " << input_read_stripes
              << ",\n  \"input_workspace_mb\": " << (bounded ? input_workspace_mb : 0)
              << ",\n  \"input_batch_pages\": " << (bounded ? input_batch_pages : 0)
              << ",\n  \"output_chunk_pages\": " << chunk_pages
              << ",\n  \"compute_window_pages\": " << compute_window_pages
              << ",\n  \"input_waves\": " << (bounded ? bounded_input->wave_count.load() : 0)
              << ",\n  \"input_cache_hits\": " << (bounded ? bounded_input->cache_hits() : 0)
              << ",\n  \"input_cache_misses\": " << (bounded ? bounded_input->cache_misses() : 0)
              << ",\n  \"input_pread_requested_bytes\": " << (bounded ? bounded_input->read_requests_bytes() : 0)
              << ",\n  \"input_pq_pread_bytes\": " << (bounded ? bounded_input->pq_requested_bytes() : 0)
              << ",\n  \"input_graph_pread_bytes\": " << (bounded ? bounded_input->graph_requested_bytes() : 0)
              << ",\n  \"input_base_pread_bytes\": " << (bounded ? bounded_input->base_requested_bytes() : 0)
              << ",\n  \"graph_gather_seconds\": " << (bounded ? bounded_input->graph_gather_seconds : 0)
              << ",\n  \"pq_gather_seconds\": " << (bounded ? bounded_input->pq_gather_seconds : 0)
              << ",\n  \"vector_gather_seconds\": " << (bounded ? bounded_input->vector_gather_seconds : 0)
              << ",\n  \"candidate_compute_seconds\": " << (bounded ? bounded_input->candidate_compute_seconds : 0)
              << ",\n  \"l2_select_seconds\": " << (bounded ? bounded_input->l2_select_seconds : 0)
              << ",\n  \"pq_select_seconds\": " << (bounded ? bounded_input->pq_select_seconds : 0)
              << ",\n  \"pq_hash_receipt_reused\": " << (!pq_hash_receipt.empty() ? "true" : "false")
              << ",\n  \"sort_full_precision_candidates\": " << (sort_full_precision_candidates ? "true" : "false")
              << ",\n  \"startup_seconds\": " << startup_seconds
              << ",\n  \"startup_read_bytes\": " << startup_read_bytes
              << ",\n  \"build_seconds\": " << build_seconds
              << ",\n  \"build_read_bytes\": " << build_read_bytes
              << ",\n  \"build_major_faults\": " << build_major_faults
              << ",\n  \"resumed_pages\": " << start_page
              << ",\n  \"candidate_count\": ";
        if (start_page) stats << "null"; else stats << full_precision_candidates;
        stats << ",\n  \"candidate_count_after_resume\": " << full_precision_candidates
              << ",\n  \"full_precision_candidates\": ";
        if (start_page || !full_precision) stats << "null"; else stats << full_precision_candidates;
        stats << ",\n  \"full_precision_candidates_after_resume\": " << (full_precision ? full_precision_candidates : 0) << "\n}\n";
        stats.flush();
        if (!candidate_dump.empty()) diagnostic.flush();
        if (!stats || (!candidate_dump.empty() && !diagnostic))
            throw std::runtime_error("Cannot write full-precision construction/diagnostic receipt");
        }
    }
    else if (std::rename(partial.c_str(), output.c_str()) != 0)
        throw std::runtime_error("Cannot publish completed PQ pages");
    diskann::cout << "[anchor-pq-pages-stream] completed pages=" << total_pages << " anchors=" << anchors
                  << " ids_per_page=" << ids_per_page << " output=" << output << std::endl;
    }
    catch (const std::exception &e)
    {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
