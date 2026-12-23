// Diagnostic only: observe CQ publication without consuming CQEs or submitting IO.
#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>
#include <pthread.h>
#include <sched.h>

namespace diskann
{
inline int64_t resident_nav_probe_ns()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct ResidentNavCQObservation
{
    int64_t last_empty_ns = -1, first_ready_ns = -1;
    uint32_t ready_entry = 0, ready_exit = 0, samples = 0;
};
// Bounds on CQ-ready occupancy of [begin,end], NOT causal latency savings.
inline std::pair<double, double> resident_nav_exposure_ns(
    int64_t begin, int64_t end, const ResidentNavCQObservation &sample)
{
    if (!sample.ready_exit) return {0., 0.};
    if (sample.ready_entry) return {(double)(end - begin), (double)(end - begin)};
    const auto bounded = [&](int64_t stamp) {
        return (double)std::max<int64_t>(0, end - std::max(begin, stamp));
    };
    return {bounded(sample.first_ready_ns), bounded(sample.last_empty_ns)};
}
class ResidentNavCQProbe
{
    struct Channel
    {
        std::mutex mutex;
        const unsigned *head, *tail;
        bool active = false;
        unsigned fixed_head = 0;
        ResidentNavCQObservation observation;
        Channel(const unsigned *h, const unsigned *t) : head(h), tail(t) {}
        void sample()
        {
            const auto before = resident_nav_probe_ns();
            const unsigned tail_now = __atomic_load_n(tail, __ATOMIC_ACQUIRE);
            const auto after = resident_nav_probe_ns();
            ++observation.samples;
            if (tail_now != fixed_head)
            {
                if (observation.first_ready_ns < 0) observation.first_ready_ns = after;
            }
            else observation.last_empty_ns = before;
            observation.ready_exit = tail_now - fixed_head;
        }
    };
    class Observer
    {
        std::mutex mutex;
        std::vector<std::weak_ptr<Channel>> channels;
        std::atomic<bool> stop{false}, started{false};
      public:
        int cpu = -1, affinity_error = 0;
      private:
        std::thread worker;
      public:
        Observer() : worker([this]() {
            if (const char *setting = std::getenv("DISKANN_NAV_CQ_OBSERVER_CPU"))
            {
                cpu = std::atoi(setting);
                if (cpu < 0 || cpu >= CPU_SETSIZE) affinity_error = EINVAL;
                else
                {
                    cpu_set_t mask;
                    CPU_ZERO(&mask); CPU_SET(cpu, &mask);
                    affinity_error = pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask);
                }
            }
            started.store(true, std::memory_order_release);
            while (!stop.load(std::memory_order_relaxed))
            {
                // Only acquire-load CQ tail; never write CQ head/SQ or issue syscalls.
                std::lock_guard<std::mutex> registry(mutex);
                for (auto it = channels.begin(); it != channels.end();)
                {
                    auto channel = it->lock();
                    if (!channel) { it = channels.erase(it); continue; }
                    ++it;
                    std::unique_lock<std::mutex> lock(channel->mutex, std::try_to_lock);
                    if (lock.owns_lock() && channel->active) channel->sample();
                }
#if defined(__x86_64__) || defined(__i386__)
                __builtin_ia32_pause();
#endif
            }
        })
        {
            while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
            if (affinity_error)
            {
                stop.store(true); worker.join();
                throw std::runtime_error("Cannot pin diagnostic CQ observer");
            }
        }
        ~Observer() { stop.store(true); worker.join(); }
        void add(const std::shared_ptr<Channel> &channel)
        {
            std::lock_guard<std::mutex> lock(mutex);
            channels.emplace_back(channel);
        }
    };
    static Observer &observer() { static Observer instance; return instance; }
    std::shared_ptr<Channel> channel;
  public:
    ResidentNavCQProbe(const unsigned *head, const unsigned *tail)
        : channel(std::make_shared<Channel>(head, tail)) { observer().add(channel); }
    ResidentNavCQProbe(const ResidentNavCQProbe &) = delete;
    ResidentNavCQProbe &operator=(const ResidentNavCQProbe &) = delete;
    ~ResidentNavCQProbe()
    {
        std::lock_guard<std::mutex> lock(channel->mutex);
        channel->active = false;
    }
    int observer_cpu() const { return observer().cpu; }
    void begin()
    {
        std::lock_guard<std::mutex> lock(channel->mutex);
        if (channel->active) throw std::logic_error("Nested navigation CQ probe");
        channel->fixed_head = __atomic_load_n(channel->head, __ATOMIC_ACQUIRE);
        channel->observation = {};
        channel->sample();
        channel->observation.ready_entry = channel->observation.ready_exit;
        channel->active = true;
    }
    ResidentNavCQObservation finish()
    {
        std::lock_guard<std::mutex> lock(channel->mutex);
        if (!channel->active) throw std::logic_error("Inactive navigation CQ probe");
        channel->sample();
        channel->active = false;
        if (__atomic_load_n(channel->head, __ATOMIC_ACQUIRE) != channel->fixed_head)
            throw std::logic_error("CQ ownership changed during navigation observation");
        return channel->observation;
    }
};
} // namespace diskann
