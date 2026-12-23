// NavID single-pool search benchmark.
#include "common_includes.h"
#include "pq_flash_index.h"
#include "linux_aligned_file_reader.h"
#include "utils.h"
#include <boost/program_options.hpp>
#include <chrono>
#include <fstream>
#include <numeric>

namespace po = boost::program_options;
using Clock = std::chrono::steady_clock;

struct Options
{
    std::string type, index, nav, pages, queries, gt, output;
    uint32_t threads, k, mem_l, step, limit, warmup_l, scan_chunk;
    bool shared_half;
    std::vector<uint32_t> levels;
};

static diskann::ResidentPQSearchParams page_config(const Options &o)
{
    diskann::ResidentPQSearchParams p;
    p.path = o.pages;
    p.mode = "single_async";
    p.nav_candidates = p.page_budget = o.mem_l;
    p.candidates = p.branch_rounds = 0;
    p.direct_gather = p.no_page_rerank = true;
    p.pbsp_max_inflight = 32;
    p.pbsp_page_scan_pipeline_width = 8;
    p.pbsp_page_scan_startup_pages = 1;
    p.pbsp_page_scan_chunk = o.scan_chunk;
    p.pbsp_page_scan_pipeline = p.pbsp_io_priority_page_scan = p.pbsp_fast_state = true;
    p.pbsp_progressive_nav = true;
    p.pbsp_nav_step = o.step;
    p.pbsp_progressive_width = p.pbsp_progressive_width_pages = true;
    p.pbsp_progressive_width_pipeann = true;
    p.pbsp_progressive_width_shared_half = o.shared_half;
    return p;
}

template <typename T> void run(const Options &o)
{
    omp_set_dynamic(0);
    omp_set_num_threads(o.threads);
    T *q = nullptr;
    size_t n, dim, stride, gt_n, gt_k;
    diskann::load_aligned_bin<T>(o.queries, q, n, dim, stride);
    std::unique_ptr<T, decltype(&diskann::aligned_free)> queries(q, diskann::aligned_free);
    uint32_t *truth = nullptr;
    float *dist = nullptr;
    diskann::load_truthset(o.gt, truth, dist, gt_n, gt_k);
    std::unique_ptr<uint32_t[]> truth_owner(truth);
    std::unique_ptr<float[]> dist_owner(dist);
    if (!n || n != gt_n || o.k > gt_k || o.limit > n)
        throw std::invalid_argument("Query count, query limit, K or ground truth mismatch");
    if (o.limit) n = o.limit;

    std::shared_ptr<AlignedFileReader> reader = std::make_shared<LinuxAlignedFileReader>();
    diskann::PQFlashIndex<T> index(reader, diskann::Metric::L2);
    if (index.load(o.threads, o.index.c_str()) != 0 || index.get_data_dim() != dim)
        throw std::runtime_error("Disk index load failed or query dimension mismatch");
    index.load_nav_index(o.nav, o.mem_l, o.threads, "full");
    index.load_resident_pq_pages(page_config(o));

    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(o.output + "_aggregate.csv");
    out << "threads,L,query_count,K,recall_at_k,qps,mean_latency_us,p99_latency_us,graph_io_per_query\n";
    std::vector<uint64_t> ids(n * o.k);
    std::vector<float> distances(n * o.k);
    std::vector<uint32_t> result(n * o.k);
    std::vector<double> latency(n);
    auto search = [&](size_t i, uint32_t l) {
        return index.navid_search(q + i * stride, o.k, l, ids.data() + i * o.k, distances.data() + i * o.k);
    };
    std::cout << "NavID " << (o.shared_half ? "half_shared" : "synchronous_shared")
              << " W=8..32 mem_L=" << o.mem_l << " step=" << o.step
              << " scan_chunk=" << o.scan_chunk << " T=" << o.threads << " queries=" << n
              << " warmup_L=" << o.warmup_l << std::endl;
    if (o.warmup_l)
    {
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < n; ++i) search(i, o.warmup_l);
    }
    for (const auto l : o.levels)
    {
        uint64_t ios = 0;
        const auto start = Clock::now();
#pragma omp parallel for schedule(dynamic, 1) reduction(+:ios)
        for (size_t i = 0; i < n; ++i)
        {
            const auto begin = Clock::now();
            ios += search(i, l);
            latency[i] = std::chrono::duration<double, std::micro>(Clock::now() - begin).count();
        }
        const double seconds = std::chrono::duration<double>(Clock::now() - start).count();
        const double mean = std::accumulate(latency.begin(), latency.end(), 0.) / n;
        const auto p99 = latency.begin() + (n - 1) * 99 / 100;
        std::nth_element(latency.begin(), p99, latency.end());
        std::copy(ids.begin(), ids.end(), result.begin());
        const double recall = diskann::calculate_recall(n, truth, dist, gt_k, result.data(), o.k, o.k);
        out << std::setprecision(12) << o.threads << ',' << l << ',' << n << ',' << o.k << ',' << recall
            << ',' << n / seconds << ',' << mean << ',' << *p99 << ',' << double(ios) / n << std::endl;
        std::cout << "L=" << l << " Recall@" << o.k << "=" << recall << "% QPS=" << n / seconds
                  << " mean_us=" << mean << " p99_us=" << *p99 << " IO/query=" << double(ios) / n << std::endl;
    }
}

int main(int argc, char **argv)
try
{
    Options o{};
    po::options_description args("NavID L2 / io_uring / shared half credits (W=8..32)");
    args.add_options()
        ("help,h", "Show options")
        ("data_type", po::value(&o.type)->required(), "float, uint8 or int8")
        ("index_path_prefix", po::value(&o.index)->required(), "SSD graph and PQ prefix")
        ("nav_index_prefix", po::value(&o.nav)->required(), "Full-precision navigation graph")
        ("resident_pq_pages", po::value(&o.pages)->required(), "ID pages for this navigation graph")
        ("query_file", po::value(&o.queries)->required(), "Query vectors")
        ("gt_file", po::value(&o.gt)->required(), "Ground truth")
        ("result_path", po::value(&o.output)->required(), "Prefix for _aggregate.csv")
        ("num_threads,T", po::value(&o.threads)->default_value(1), "Search threads")
        ("recall_at,K", po::value(&o.k)->default_value(10), "K")
        ("search_list,L", po::value(&o.levels)->multitoken()->required(), "One or more L values")
        ("nav_L", po::value(&o.mem_l)->default_value(10), "Initial mem_L")
        ("nav_step", po::value(&o.step)->default_value(6), "Navigation increment")
        ("scan_chunk", po::value(&o.scan_chunk)->default_value(64), "IDs per post-startup scan between I/O polls (64 or 128)")
        ("shared_half", po::value(&o.shared_half)->default_value(true), "Use half credit per page/feedback event")
        ("query_limit", po::value(&o.limit)->default_value(0), "0 for all queries")
        ("warmup_L", po::value(&o.warmup_l)->default_value(50), "One untimed pass, 0 to disable");
    po::variables_map vm;
    po::store(po::parse_command_line(argc, argv, args), vm);
    if (vm.count("help"))
    {
        std::cout << args << std::endl;
        return 0;
    }
    po::notify(vm);
    if (o.scan_chunk != 64 && o.scan_chunk != 128)
        throw std::invalid_argument("scan_chunk must be 64 or 128");
    if (!o.threads || !o.k || !o.mem_l || !o.step || o.pages.empty() || o.nav.empty() ||
        (o.warmup_l && o.warmup_l < o.k) || *std::min_element(o.levels.begin(), o.levels.end()) < o.k)
        throw std::invalid_argument("Require positive T, K, nav_L, nav_step, valid pages and L >= K");
    if (o.type == "float") run<float>(o);
    else if (o.type == "uint8") run<uint8_t>(o);
    else if (o.type == "int8") run<int8_t>(o);
    else throw std::invalid_argument("Expected float, uint8 or int8");
    return 0;
}
catch (const std::exception &e)
{
    std::cerr << "NavID search failed: " << e.what() << std::endl;
    return 1;
}
