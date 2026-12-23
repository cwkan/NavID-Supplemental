#pragma once

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace diskann
{
// mmap the existing raw Vamana adjacency file; do not modify the disk index.
class VamanaGraphView
{
  public:
    VamanaGraphView(const std::string &path, uint32_t expected_n, bool random_access = false)
        : n(expected_n)
    {
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open Vamana graph: " + path);
        struct stat info{};
        if (fstat(fd, &info) != 0)
        {
            release_resources();
            throw std::runtime_error("cannot stat Vamana graph: " + path);
        }
        if (info.st_size < 24)
        {
            release_resources();
            throw std::runtime_error("Vamana graph is shorter than its header: " + path);
        }
        bytes = (size_t)info.st_size;
        mapped = (const uint8_t *)mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (mapped == MAP_FAILED)
        {
            mapped = nullptr;
            release_resources();
            throw std::runtime_error("cannot map Vamana graph: " + path);
        }
        // Offset discovery is sequential; multi-hop traversal afterwards is
        // random. Do not disable readahead until after the discovery scan.
        if (random_access && madvise((void *)mapped, bytes, MADV_SEQUENTIAL) != 0)
        {
            release_resources();
            throw std::runtime_error("cannot set graph offset-scan advice: " + path);
        }
        if (u64(mapped) != bytes || u64(mapped + 16) != 0)
        {
            release_resources();
            throw std::runtime_error("invalid Vamana graph header: " + path);
        }
        max_degree = u32(mapped + 8);
        if (max_degree == 0 || max_degree > 512 || n == 0 || u32(mapped + 12) >= n)
        {
            release_resources();
            throw std::runtime_error("invalid Vamana graph dimensions: " + path);
        }
        offsets.resize((uint64_t)n + 1);
        uint64_t pos = 24;
        for (uint32_t id = 0; id < n; ++id)
        {
            if (pos + 4 > bytes)
            {
                release_resources();
                throw std::runtime_error("truncated Vamana graph degree: " + path);
            }
            offsets[id] = pos;
            const uint32_t degree = u32(mapped + pos);
            if (degree > max_degree)
            {
                release_resources();
                throw std::runtime_error("Vamana graph degree exceeds header maximum: " + path);
            }
            pos += 4 + (uint64_t)degree * 4;
            if (pos > bytes)
            {
                release_resources();
                throw std::runtime_error("truncated Vamana graph neighbors: " + path);
            }
        }
        offsets[n] = pos;
        if (pos != bytes)
        {
            release_resources();
            throw std::runtime_error("Vamana graph size does not match its rows: " + path);
        }
        if (random_access && madvise((void *)mapped, bytes, MADV_RANDOM) != 0)
        {
            release_resources();
            throw std::runtime_error("cannot set graph traversal advice: " + path);
        }
    }

    VamanaGraphView(const VamanaGraphView &) = delete;
    VamanaGraphView &operator=(const VamanaGraphView &) = delete;

    ~VamanaGraphView()
    {
        release_resources();
    }

    template <typename Function> void for_each_neighbor(uint32_t id, Function &&fn) const
    {
        assert(id < n);
        const auto *ptr = mapped + offsets[id];
        const uint32_t degree = u32(ptr);
        for (uint32_t i = 0; i < degree; ++i)
        {
            const uint32_t dst = u32(ptr + 4 + (uint64_t)i * 4);
            assert(dst < n);
            fn(dst);
        }
    }

    uint32_t degree(uint32_t id) const
    {
        assert(id < n);
        return u32(mapped + offsets[id]);
    }

    uint32_t neighbor(uint32_t id, uint32_t position) const
    {
        assert(id < n);
        const auto *ptr = mapped + offsets[id];
        const uint32_t degree_value = u32(ptr);
        assert(position < degree_value);
        return u32(ptr + 4 + static_cast<uint64_t>(position) * 4);
    }

    static uint32_t u32(const uint8_t *ptr)
    {
        uint32_t v;
        std::memcpy(&v, ptr, 4);
        return v;
    }

    static uint64_t u64(const uint8_t *ptr)
    {
        uint64_t v;
        std::memcpy(&v, ptr, 8);
        return v;
    }

    const uint32_t n;
    uint32_t max_degree = 0;

  private:
    void release_resources() noexcept
    {
        if (mapped != nullptr && mapped != MAP_FAILED)
        {
            munmap((void *)mapped, bytes);
            mapped = nullptr;
        }
        if (fd >= 0)
        {
            close(fd);
            fd = -1;
        }
    }

    int fd = -1;
    size_t bytes = 0;
    const uint8_t *mapped = nullptr;
    std::vector<uint64_t> offsets;
};
} // namespace diskann
