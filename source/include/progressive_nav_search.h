#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "neighbor.h"

namespace diskann
{
// Query-local continuation. Retain rejected scored nodes too: increasing L must
// recover the old boundary's overflow, not restart from the medoid or re-score.
// A quantum expands at most one node; the caller polls CQEs between quanta.
class ProgressiveNavSearch
{
  public:
    using Neighbors = std::function<const std::vector<uint32_t> &(uint32_t)>;
    using Distance = std::function<float(uint32_t)>;
    ProgressiveNavSearch(uint32_t width, const std::vector<uint32_t> &starts,
                         Neighbors neighbors, Distance distance, bool batch_grow = false,
                         std::vector<Neighbor> *grow_scratch = nullptr)
        : _pool(width), _neighbors(std::move(neighbors)), _distance(std::move(distance)),
          _batch_grow(batch_grow), _grow_scratch(grow_scratch ? grow_scratch : &_owned_grow_scratch)
    {
        if (!width) throw std::invalid_argument("Navigation width must be positive");
        for (auto id : starts) discover(id);
    }

    void grow(uint32_t width)
    {
        if (width <= _pool.capacity()) throw std::invalid_argument("Navigation width must grow");
        if (_batch_grow)
        {
            auto &items = *_grow_scratch;
            items.clear();
            items.reserve(_scores.size());
            for (const auto &item : _scores) items.emplace_back(item.first, item.second);
            const size_t keep = std::min<size_t>(width, items.size());
            if (keep < items.size()) std::nth_element(items.begin(), items.begin() + keep, items.end());
            std::sort(items.begin(), items.begin() + keep);
            for (size_t i = 0; i < keep; ++i) items[i].expanded = _expanded.count(items[i].id) != 0;
            _pool.assign_sorted(items.data(), keep, width);
            return;
        }
        _pool.clear();
        _pool.reserve(width);
        for (const auto &item : _scores) _pool.insert(Neighbor(item.first, item.second));
        // NeighborPriorityQueue::insert clears expanded, so restore it AFTER
        // rebuilding. Expanded nodes never expand a second time on continuation.
        for (size_t i = 0; i < _pool.size(); ++i)
            if (_expanded.count(_pool[i].id)) _pool.mark_expanded(_pool[i]);
    }

    bool step()
    {
        if (!_pool.has_unexpanded_node()) return false;
        const auto node = _pool.closest_unexpanded();
        if (!_expanded.insert(node.id).second) throw std::logic_error("Navigation replay");
        for (auto id : _neighbors(node.id)) discover(id);
        return true;
    }
    bool settled() const { return !_pool.has_unexpanded_node(); }
    uint32_t width() const { return (uint32_t)_pool.capacity(); }
    uint64_t scored() const { return _scores.size(); }
    uint64_t expanded() const { return _expanded.size(); }
    // Settling the current L is NOT exhaustion. Even when all discovered nodes
    // were expanded, widening can still expose previously unreturned tags.
    bool exhausted() const
    {
        return settled() && _scores.size() == _expanded.size() && _pool.capacity() >= _scores.size();
    }
    const NeighborPriorityQueue &pool() const { return _pool; }

    // map[local ID] is immutable and shared; UINT32_MAX means an untagged node.
    // Values in published record the last publication width that checked each
    // page, so aliased pages are counted only once per batch, like select_pages.
    // Keep the original frontier order even when continuation changes its prefix.
    uint32_t append_unpublished_pages(const std::vector<uint32_t> &map,
                                     std::unordered_map<uint32_t, uint32_t> &published,
                                     std::vector<uint32_t> &selected) const
    {
        uint32_t duplicates = 0;
        for (size_t i = 0; i < _pool.size(); ++i)
        {
            const uint32_t id = _pool[i].id;
            if (id >= map.size() || map[id] == UINT32_MAX) continue;
            const uint32_t page = map[id];
            auto entry = published.try_emplace(page, width());
            if (entry.second) selected.push_back(page);
            else if (entry.first->second != width())
            {
                ++duplicates;
                entry.first->second = width();
            }
        }
        return duplicates;
    }

  private:
    void discover(uint32_t id)
    {
        if (_scores.find(id) != _scores.end()) return;
        const float distance = _distance(id);
        _scores.emplace(id, distance);
        _pool.insert(Neighbor(id, distance));
    }
    NeighborPriorityQueue _pool;
    Neighbors _neighbors;
    Distance _distance;
    std::unordered_map<uint32_t, float> _scores;
    std::unordered_set<uint32_t> _expanded;
    bool _batch_grow;
    std::vector<Neighbor> _owned_grow_scratch;
    std::vector<Neighbor> *_grow_scratch;
};
} // namespace diskann
