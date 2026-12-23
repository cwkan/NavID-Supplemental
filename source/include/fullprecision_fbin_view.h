#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace diskann
{
// Read-only original float32, uint8 or int8 vectors. No reconstructed PQ vectors are used by
// distance(). Keep that arithmetic strict even in the legacy -Ofast builder.
class FullPrecisionFbinView
{
    int fd = -1;
    const uint8_t *mapped = nullptr;
    uint64_t bytes = 0;
    bool uint8_data = false;
    bool int8_data = false;
    void release() noexcept
    {
        if (mapped) munmap((void *)mapped, bytes);
        if (fd >= 0) close(fd);
        mapped = nullptr;
        fd = -1;
    }
  public:
    uint32_t n = 0, dim = 0;
    explicit FullPrecisionFbinView(const std::string &path, const std::string &data_type = "float",
                                  bool random_access = false)
    {
        if (data_type != "float" && data_type != "uint8" && data_type != "int8")
            throw std::invalid_argument("Original-vector type must be float, uint8 or int8");
        uint8_data = data_type == "uint8";
        int8_data = data_type == "int8";
        const uint64_t element_bytes = (uint8_data || int8_data) ? 1 : sizeof(float);
        fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open original-vector bin: " + path);
        struct stat info{};
        if (fstat(fd, &info) || info.st_size < 8)
        { release(); throw std::runtime_error("Invalid original-vector bin size"); }
        bytes = (uint64_t)info.st_size;
        void *ptr = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED)
        { release(); throw std::runtime_error("Cannot map original-vector bin"); }
        mapped = (const uint8_t *)ptr;
        std::memcpy(&n, mapped, 4);
        std::memcpy(&dim, mapped + 4, 4);
        if (!n || !dim || (uint64_t)n * dim > (std::numeric_limits<uint64_t>::max() - 8) / element_bytes ||
            bytes != 8 + (uint64_t)n * dim * element_bytes)
        { release(); throw std::runtime_error("Truncated/oversized original-vector bin for " + data_type); }
        // Random original-vector rows can be much smaller than a kernel
        // readahead window. At 1B scale the complete mapping does not fit RAM;
        // speculative reads then thrash both graph and vector page caches.
        if (random_access && madvise((void *)mapped, bytes, MADV_RANDOM) != 0)
        { release(); throw std::runtime_error("Cannot set random vector mmap advice"); }
    }
    FullPrecisionFbinView(const FullPrecisionFbinView &) = delete;
    FullPrecisionFbinView &operator=(const FullPrecisionFbinView &) = delete;
    ~FullPrecisionFbinView() { release(); }

#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("no-fast-math")))
#endif
    double distance(uint32_t a, uint32_t b) const
    {
        if (a >= n || b >= n) throw std::out_of_range("Original vector ID outside fbin");
        const uint64_t stride = uint64_t(dim)*((uint8_data || int8_data) ? 1 : 4);
        return distance_rows(mapped+8+uint64_t(a)*stride, mapped+8+uint64_t(b)*stride,
                             dim, uint8_data, int8_data);
    }

#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("no-fast-math")))
#endif
    static double distance_rows(const uint8_t *a, const uint8_t *b, uint32_t dim,
                                bool uint8_data, bool int8_data)
    {
        if (uint8_data)
        {
            const uint8_t *x = a, *y = b;
            double sum = 0;
#pragma omp simd reduction(+:sum)
            for (uint32_t j = 0; j < dim; ++j)
            {
                const double delta = (double)x[j] - (double)y[j];
                sum += delta * delta;
            }
            return sum;
        }
        if (int8_data)
        {
            const int8_t *x = reinterpret_cast<const int8_t *>(a), *y = reinterpret_cast<const int8_t *>(b);
            double sum = 0;
#pragma omp simd reduction(+:sum)
            for (uint32_t j = 0; j < dim; ++j)
            {
                const double delta = (double)x[j] - (double)y[j];
                sum += delta * delta;
            }
            return sum;
        }
        const float *x = reinterpret_cast<const float *>(a), *y = reinterpret_cast<const float *>(b);
        double sum = 0;
#pragma omp simd reduction(+:sum)
        for (uint32_t j = 0; j < dim; ++j)
        {
            const double delta = (double)x[j] - (double)y[j];
            sum += delta * delta;
        }
        // isfinite() from a header compiled under -Ofast can already have been
        // folded before this function's strict option takes effect. Check the
        // IEEE exponent bits instead; this stays valid in the legacy TU.
        uint64_t bits;
        std::memcpy(&bits, &sum, sizeof(bits));
        if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
            throw std::runtime_error("Non-finite original-vector L2 distance");
        return sum;
    }
};
} // namespace diskann
