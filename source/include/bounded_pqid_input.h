#pragma once

// Offline page construction: bounded pread caches, fixed-record graph access,
// and batch-local deduplicated inputs. No N-element graph offsets/PQ array.
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <filesystem>
#include <boost/property_tree/json_parser.hpp>
#include <boost/property_tree/ptree.hpp>
#include "fullprecision_fbin_view.h"
#include "tsl/robin_set.h"

namespace diskann {

class BoundedInputFile {
    int fd_ = -1;
    uint64_t slots_;
    std::unique_ptr<uint8_t[]> cache_;
    std::unique_ptr<uint8_t[]> resident_;
    std::vector<uint64_t> tags_;
    struct alignas(64) CacheStripe { std::mutex mutex; };
    std::unique_ptr<CacheStripe[]> locks_;
    uint32_t stripes_;
    std::atomic<uint64_t> hits_{0}, misses_{0}, pread_bytes_{0};
  public:
    struct stat identity{};
    explicit BoundedInputFile(const std::string &path, uint64_t cache_bytes, uint32_t stripes = 64)
      : locks_(stripes ? new CacheStripe[stripes] : nullptr), stripes_(stripes) {
        if (!stripes || stripes > 4096) throw std::runtime_error("Invalid input cache stripe count");
        fd_ = open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("Cannot open bounded input: "+path);
        try {
            if (fstat(fd_, &identity) || identity.st_size < 8)
                throw std::runtime_error("Invalid bounded input size: "+path);
            if (posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM))
                throw std::runtime_error("Cannot set bounded input random advice");
            slots_ = std::max<uint64_t>(64, cache_bytes/4096/64*64);
            cache_.reset(new uint8_t[slots_*4096]);
            tags_.assign(slots_, UINT64_MAX);
        } catch (...) { close(fd_); fd_ = -1; throw; }
    }
    ~BoundedInputFile() { if (fd_ >= 0) close(fd_); }
    BoundedInputFile(const BoundedInputFile &) = delete;
    uint64_t size() const { return identity.st_size; }
    uint64_t cache_bytes() const { return slots_*4096; }
    uint64_t hits() const { return hits_; }
    uint64_t misses() const { return misses_; }
    uint64_t requested_bytes() const { return pread_bytes_; }
    uint64_t resident_bytes() const { return resident_ ? size() : 0; }
    const uint8_t *resident_data() const { return resident_.get(); }
    void make_resident() {
        // Read once in large sequential requests. This is an explicit owned
        // allocation, rather than an unbounded mmap working set.
        std::unique_ptr<uint8_t[]> data(new uint8_t[size()]);
        for (uint64_t offset = 0; offset < size(); offset += 8*1024*1024)
            direct_read(offset, data.get()+offset, std::min<uint64_t>(8*1024*1024, size()-offset));
        resident_ = std::move(data);
        cache_.reset(); tags_.clear(); tags_.shrink_to_fit(); slots_ = 0;
    }
    void direct_read(uint64_t offset, void *destination, size_t bytes) {
        if (offset > size() || bytes > size()-offset) throw std::runtime_error("Bounded read outside input");
        auto *dst = static_cast<uint8_t *>(destination);
        size_t done = 0;
        while (done < bytes) {
            const auto got = pread(fd_, dst+done, bytes-done, offset+done);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) throw std::runtime_error("Truncated bounded input/pread error");
            done += size_t(got);
        }
        pread_bytes_.fetch_add(bytes, std::memory_order_relaxed);
    }
    void read(uint64_t offset, void *destination, size_t bytes) {
        if (offset > size() || bytes > size()-offset) throw std::runtime_error("Bounded row outside input");
        if (resident_) {
            std::memcpy(destination, resident_.get()+offset, bytes);
            hits_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        auto *dst = static_cast<uint8_t *>(destination);
        while (bytes) {
            const auto page = offset/4096, within = offset%4096;
            const auto slot = page%slots_, amount = std::min<uint64_t>(bytes, 4096-within);
            std::lock_guard<std::mutex> lock(locks_[slot%stripes_].mutex);
            if (tags_[slot] != page) {
                direct_read(page*4096, cache_.get()+slot*4096, std::min<uint64_t>(4096, size()-page*4096));
                tags_[slot] = page;
                misses_.fetch_add(1, std::memory_order_relaxed);
            } else hits_.fetch_add(1, std::memory_order_relaxed);
            std::memcpy(dst, cache_.get()+slot*4096+within, amount);
            offset += amount; dst += amount; bytes -= amount;
        }
    }
};

struct PackedInputRows {
    std::vector<uint32_t> ids;
    std::vector<uint8_t> data;
    uint64_t width = 0;
    const uint8_t *dense = nullptr;
    uint64_t dense_count = 0;
    const uint8_t *row(uint32_t id) const {
        if (dense) {
            if (id >= dense_count) throw std::runtime_error("Resident PQ ID outside dataset");
            return dense+uint64_t(id)*width;
        }
        auto it = std::lower_bound(ids.begin(), ids.end(), id);
        if (it == ids.end() || *it != id) throw std::runtime_error("Missing batch input row");
        return data.data()+uint64_t(it-ids.begin())*width;
    }
};

class BoundedPQIDInput {
    BoundedInputFile pq_, graph_;
    std::unique_ptr<BoundedInputFile> base_;
    std::string pq_path_, type_;
    uint32_t n_, dim_, chunks_;
    uint64_t record_, capacity_, vector_bytes_, workspace_bytes_;

    static uint32_t u32(const void *p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
    uint64_t graph_offset(uint32_t id) const {
        return (uint64_t(id)/capacity_+1)*4096+(id%capacity_)*record_+vector_bytes_;
    }
    static void unique_ids(std::vector<uint32_t> &ids) {
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    }
    template<class Function>
    static void parallel_pages(size_t count, uint32_t threads, Function work) {
        std::atomic<bool> failed{false};
        std::string error;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
            if (failed.load(std::memory_order_relaxed)) continue;
            try { work(static_cast<size_t>(i)); }
            catch (const std::exception &e) {
#pragma omp critical(bounded_page_error)
                { if (!failed.exchange(true)) error = e.what(); }
            }
        }
        if (failed) throw std::runtime_error(error);
    }
    template<class Offset>
    PackedInputRows gather(BoundedInputFile &file, std::vector<uint32_t> ids,
                           uint64_t width, uint32_t threads, Offset offset) {
        unique_ids(ids);
        PackedInputRows result{std::move(ids), {}, width};
        if (result.ids.size() > workspace_bytes_/width)
            throw std::runtime_error("Input batch exceeds workspace budget; reduce input_batch_pages, not output chunk_pages");
        result.data.resize(result.ids.size()*width);
        std::atomic<bool> failed{false};
        std::string error;
#pragma omp parallel for num_threads(threads) schedule(static)
        for (int64_t i = 0; i < int64_t(result.ids.size()); ++i) {
            try {
                auto id = result.ids[i];
                if (id >= n_) throw std::runtime_error("Batch endpoint outside dataset");
                file.read(offset(id), result.data.data()+uint64_t(i)*width, width);
            } catch (const std::exception &e) {
#pragma omp critical(bounded_input_error)
                { if (!failed.exchange(true)) error = e.what(); }
            }
        }
        if (failed) throw std::runtime_error(error);
        return result;
    }
    PackedInputRows gather_graph(std::vector<uint32_t> ids, uint32_t threads) {
        return gather(graph_, std::move(ids), 4+uint64_t(max_degree)*4, threads,
                      [&](uint32_t id) { return graph_offset(id); });
    }
    PackedInputRows gather_pq(std::vector<uint32_t> ids, uint32_t threads) {
        if (pq_.resident_data()) return {{}, {}, chunks_, pq_.resident_data()+8, n_};
        return gather(pq_, std::move(ids), chunks_, threads,
                      [&](uint32_t id) { return 8+uint64_t(id)*chunks_; });
    }
    template<class Function> void neighbors(const uint8_t *row, Function fn) const {
        const auto degree = u32(row);
        if (degree > max_degree) throw std::runtime_error("Invalid fixed-record degree");
        for (uint32_t k = 0; k < degree; ++k) {
            auto id = u32(row+4+uint64_t(k)*4);
            if (id >= n_) throw std::runtime_error("Invalid fixed-record neighbor");
            fn(id);
        }
    }
    struct PageState {
        uint32_t anchor;
        tsl::robin_set<uint32_t> seen;
        std::vector<uint32_t> first, candidates, second, third;
        std::vector<float> lut;
        std::vector<std::pair<float, uint32_t>> pq_scored;
        void append(uint32_t id, bool is_second) {
            if (seen.insert(id).second) {
                candidates.push_back(id);
                if (is_second) second.push_back(id);
            }
        }
    };
  public:
    uint32_t max_degree = 0;
    std::atomic<uint64_t> wave_count{0};
    double graph_gather_seconds = 0, pq_gather_seconds = 0, vector_gather_seconds = 0;
    double candidate_compute_seconds = 0, l2_select_seconds = 0, pq_select_seconds = 0;
    BoundedPQIDInput(const std::string &prefix, const std::string &base_path,
                     const std::string &type, uint32_t n, uint32_t dim, uint32_t chunks,
                     uint32_t cache_mb, uint32_t workspace_mb,
                     bool resident_pq = false, uint32_t memory_budget_mb = 0, uint32_t read_stripes = 64)
      : pq_(prefix+"_pq_compressed.bin", resident_pq ? 0 : uint64_t(cache_mb)*1024*1024*(base_path.empty() ? 3 : 1)/4, read_stripes),
        graph_(prefix+"_disk.index", base_path.empty() && resident_pq ? uint64_t(cache_mb)*1024*1024 :
               uint64_t(cache_mb)*1024*1024/(resident_pq ? 3 : 4), read_stripes),
        base_(base_path.empty() ? nullptr : std::make_unique<BoundedInputFile>(base_path,
            uint64_t(cache_mb)*1024*1024*(resident_pq ? 2 : 1)/(resident_pq ? 3 : 2), read_stripes)),
        pq_path_(prefix+"_pq_compressed.bin"), type_(type), n_(n), dim_(dim), chunks_(chunks),
        workspace_bytes_(uint64_t(workspace_mb)*1024*1024) {
        uint8_t header[8];
        pq_.direct_read(0, header, 8);
        if (u32(header) != n || u32(header+4) != chunks || pq_.size() != 8+uint64_t(n)*chunks)
            throw std::runtime_error("PQ input shape mismatch");
        vector_bytes_ = uint64_t(dim)*(type == "float" ? 4 : 1);
        if (base_) {
            base_->direct_read(0, header, 8);
            if (u32(header) != n || u32(header+4) != dim || base_->size() != 8+uint64_t(n)*vector_bytes_)
                throw std::runtime_error("Original-vector input shape mismatch");
        }
        std::array<uint8_t, 4096> disk;
        graph_.direct_read(0, disk.data(), disk.size());
        const auto rows = u32(disk.data());
        if ((rows != 9 && rows != 12) || u32(disk.data()+4) != 1)
            throw std::runtime_error("Bounded input requires modern disk metadata");
        std::vector<uint64_t> meta(rows);
        std::memcpy(meta.data(), disk.data()+8, rows*8);
        record_ = meta[3]; capacity_ = meta[4];
        if (meta[0] != n || meta[1] != dim || !record_ || record_ > 4096 ||
            capacity_ != 4096/record_ || record_ < vector_bytes_+4 || meta[7] != 0 ||
            meta.back() != graph_.size() || graph_.size() != 4096*(1+(uint64_t(n)+capacity_-1)/capacity_))
            throw std::runtime_error("Unsupported disk record geometry (requires full vectors, no reorder)");
        max_degree = (record_-vector_bytes_-4)/4;
        if (!max_degree || max_degree > 512) throw std::runtime_error("Invalid disk maximum degree");
        if (memory_budget_mb) {
            // Workspace already reserves temporary rows and page state. Leave
            // a further 512 MiB for navigation tags, allocator and runtime.
            const uint64_t planned = (resident_pq ? pq_.size() : 0)+cache_bytes()+workspace_bytes_+512ULL*1024*1024;
            if (planned > uint64_t(memory_budget_mb)*1024*1024)
                throw std::runtime_error("PQ/cache/workspace plus runtime reserve exceeds input_memory_mb");
        }
        if (resident_pq) {
            if (!memory_budget_mb) throw std::runtime_error("Resident PQ requires an explicit input_memory_mb budget");
            pq_.make_resident();
        }
    }
    uint64_t cache_bytes() const { return pq_.cache_bytes()+graph_.cache_bytes()+(base_ ? base_->cache_bytes() : 0); }
    uint64_t read_requests_bytes() const { return pq_.requested_bytes()+graph_.requested_bytes()+base_requested_bytes(); }
    uint64_t cache_hits() const { return pq_.hits()+graph_.hits()+(base_ ? base_->hits() : 0); }
    uint64_t cache_misses() const { return pq_.misses()+graph_.misses()+(base_ ? base_->misses() : 0); }
    uint64_t pq_resident_bytes() const { return pq_.resident_bytes(); }
    uint64_t pq_requested_bytes() const { return pq_.requested_bytes(); }
    uint64_t graph_requested_bytes() const { return graph_.requested_bytes(); }
    uint64_t base_requested_bytes() const { return base_ ? base_->requested_bytes() : 0; }
    uint64_t code_hash(const std::string &receipt) {
        if (!receipt.empty()) {
            boost::property_tree::ptree value;
            boost::property_tree::read_json(receipt, value);
            const auto &s = pq_.identity;
            if (value.get<std::string>("schema") != "PQID_PQ_CODE_HASH_V1" ||
                value.get<std::string>("resolved_path") != std::filesystem::canonical(pq_path_).string() ||
                value.get<uint64_t>("bytes") != pq_.size() || value.get<uint64_t>("inode") != uint64_t(s.st_ino) ||
                value.get<uint64_t>("device") != uint64_t(s.st_dev) ||
                value.get<uint64_t>("mtime_ns") != uint64_t(s.st_mtim.tv_sec)*1000000000+s.st_mtim.tv_nsec ||
                value.get<uint32_t>("points") != n_ || value.get<uint32_t>("chunks") != chunks_)
                throw std::runtime_error("Stale/mismatched PQ fingerprint receipt");
            return value.get<uint64_t>("code_hash");
        }
        // Without a verified receipt, preserve the exact full-file FNV hash,
        // but stream it through an 8 MiB buffer, not a 32 GiB allocation.
        std::vector<uint8_t> buffer(8*1024*1024);
        uint64_t hash = 14695981039346656037ULL;
        for (uint64_t offset = 8; offset < pq_.size();) {
            const auto count = std::min<uint64_t>(buffer.size(), pq_.size()-offset);
            pq_.direct_read(offset, buffer.data(), count);
            for (uint64_t i = 0; i < count; ++i) { hash ^= buffer[i]; hash *= 1099511628211ULL; }
            offset += count;
        }
        return hash;
    }

    uint64_t build_pages(const std::vector<uint32_t> &nav, uint64_t begin, uint64_t end,
                         uint32_t width, uint32_t branches, uint32_t threads, uint32_t batch_pages,
                         FixedChunkPQTable &table, std::vector<uint32_t> &output,
                         std::vector<std::vector<uint32_t>> &diagnostic,
                         bool full_precision = true) {
        if (full_precision && !base_) throw std::runtime_error("Full precision needs original-vector input");
        const uint64_t pool_bound = std::max<uint64_t>(uint64_t(max_degree)*(max_degree+branches+1),
                                                      uint64_t(width)+max_degree);
        const uint64_t per_page_bound = pool_bound*(64+(full_precision ? 2*vector_bytes_+chunks_ : 2*chunks_))+
            uint64_t(chunks_)*256*8+65536;
        if (per_page_bound > workspace_bytes_) throw std::runtime_error("One page exceeds input workspace budget");
        const auto wave_pages = std::max<uint64_t>(1, std::min<uint64_t>(batch_pages, workspace_bytes_/per_page_bound));
        uint64_t total = 0;
        using Clock = std::chrono::steady_clock;
        auto mark = Clock::now();
        auto account = [&](double &seconds) {
            const auto now = Clock::now();
            seconds += std::chrono::duration<double>(now-mark).count(); mark = now;
        };
        for (uint64_t start = begin; start < end; start += wave_pages) {
            const auto stop = std::min(start+wave_pages, end);
            std::vector<PageState> states(stop-start);
            std::vector<uint32_t> requested(nav.begin()+start, nav.begin()+stop);
            auto anchor_rows = gather_graph(std::move(requested), threads);
            account(graph_gather_seconds);
            requested.clear();
            parallel_pages(states.size(), threads, [&](size_t k) {
                auto &s = states[k]; s.anchor = nav[start+k]; s.seen.insert(s.anchor);
                neighbors(anchor_rows.row(s.anchor), [&](uint32_t id) {
                    s.first.push_back(id); s.append(id, false);
                });
            });
            for (const auto &s : states) requested.insert(requested.end(), s.first.begin(), s.first.end());
            account(candidate_compute_seconds);
            auto first_rows = gather_graph(std::move(requested), threads);
            account(graph_gather_seconds);
            requested.clear();
            parallel_pages(states.size(), threads, [&](size_t k) {
                auto &s = states[k];
                for (auto id : s.first) neighbors(first_rows.row(id), [&](uint32_t next) { s.append(next, true); });
            });
            for (const auto &s : states) {
                requested.push_back(s.anchor);
                const auto &ids = full_precision ? s.second : s.candidates;
                requested.insert(requested.end(), ids.begin(), ids.end());
            }
            account(candidate_compute_seconds);
            auto pq_rows = gather_pq(std::move(requested), threads);
            account(pq_gather_seconds);
            requested.clear();
            parallel_pages(states.size(), threads, [&](size_t k) {
                auto &s = states[k];
                std::vector<float> centre(dim_);
                s.lut.resize(uint64_t(chunks_)*256);
                auto &lut = s.lut;
                table.inflate_vector_in_pq_space(pq_rows.row(s.anchor), centre.data());
                table.populate_chunk_distances(centre.data(), lut.data());
                std::vector<std::pair<float, uint32_t>> second;
                second.reserve(s.second.size());
                const auto &ids = full_precision ? s.second : s.candidates;
                for (auto id : ids) {
                    const auto *code = pq_rows.row(id);
                    float distance = 0;
                    for (uint32_t c = 0; c < chunks_; ++c) distance += lut[256*c+code[c]];
                    if (full_precision) second.emplace_back(distance, id);
                    else s.pq_scored.emplace_back(distance, id);
                }
                if (!full_precision)
                    second.assign(s.pq_scored.end()-s.second.size(), s.pq_scored.end());
                auto count = std::min<size_t>(branches, second.size());
                std::partial_sort(second.begin(), second.begin()+count, second.end());
                for (size_t i = 0; i < count; ++i) s.third.push_back(second[i].second);
            });
            for (const auto &s : states) requested.insert(requested.end(), s.third.begin(), s.third.end());
            account(candidate_compute_seconds);
            auto third_rows = gather_graph(std::move(requested), threads);
            account(graph_gather_seconds);
            requested.clear();
            parallel_pages(states.size(), threads, [&](size_t k) {
                auto &s = states[k];
                std::vector<uint8_t> fallback(4+uint64_t(max_degree)*4);
                for (auto id : s.third) neighbors(third_rows.row(id), [&](uint32_t next) { s.append(next, false); });
                for (size_t head = 0; s.candidates.size()+1 < width && head < s.candidates.size(); ++head) {
                    graph_.read(graph_offset(s.candidates[head]), fallback.data(), fallback.size());
                    neighbors(fallback.data(), [&](uint32_t next) { s.append(next, false); });
                }
                if (s.candidates.size()+1 < width) throw std::runtime_error("Reachable candidate pool cannot fill page");
            });
            for (const auto &s : states) {
                total += s.candidates.size();
                if (full_precision) requested.push_back(s.anchor);
                requested.insert(requested.end(), s.candidates.begin()+(full_precision ? 0 : s.pq_scored.size()), s.candidates.end());
            }
            account(candidate_compute_seconds);
            if (full_precision) {
            auto vectors = gather(*base_, std::move(requested), vector_bytes_, threads,
                                  [&](uint32_t id) { return 8+uint64_t(id)*vector_bytes_; });
            account(vector_gather_seconds);
            // Bound the live working set to this wave, not the output chunk.
            parallel_pages(states.size(), threads, [&](size_t k) {
                auto &s = states[k];
                std::vector<std::pair<double, uint32_t>> distances;
                distances.reserve(s.candidates.size());
                const auto *anchor = vectors.row(s.anchor);
                for (auto id : s.candidates) distances.emplace_back(
                    FullPrecisionFbinView::distance_rows(anchor, vectors.row(id), dim_, type_ == "uint8", type_ == "int8"), id);
                std::partial_sort(distances.begin(), distances.begin()+width-1, distances.end());
                auto *dst = output.data()+(start+k-begin)*width;
                dst[0] = s.anchor;
                for (uint32_t i = 1; i < width; ++i) dst[i] = distances[i-1].second;
                if (!diagnostic.empty()) diagnostic[start+k-begin] = std::move(s.candidates);
            });
            } else {
                auto extra_codes = gather_pq(std::move(requested), threads);
                account(pq_gather_seconds);
                parallel_pages(states.size(), threads, [&](size_t k) {
                    auto &s = states[k];
                    for (size_t i = s.pq_scored.size(); i < s.candidates.size(); ++i) {
                        const auto id = s.candidates[i];
                        const auto *code = extra_codes.row(id);
                        float distance = 0;
                        for (uint32_t c = 0; c < chunks_; ++c) distance += s.lut[256*c+code[c]];
                        s.pq_scored.emplace_back(distance, id);
                    }
                    std::partial_sort(s.pq_scored.begin(), s.pq_scored.begin()+width-1, s.pq_scored.end());
                    auto *dst = output.data()+(start+k-begin)*width;
                    dst[0] = s.anchor;
                    for (uint32_t i = 1; i < width; ++i) dst[i] = s.pq_scored[i-1].second;
                    if (!diagnostic.empty()) diagnostic[start+k-begin] = std::move(s.candidates);
                });
            }
            account(full_precision ? l2_select_seconds : pq_select_seconds);
            ++wave_count;
        }
        return total;
    }
};
} // namespace diskann
