#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>
#include <vector>

#include "gdk_title_memory.h"

// GTA6RT_METAL_TITLE_WRITE_HOOKS=1: the GDK shims report the title memory they write (DirectStorage completions, pages
// written by physical page number) through rt::gdk's title-memory hooks, and the title texture refresh marks the
// textures over those ranges stale and rechecks the ones that wait for readable memory. Reports only append to a
// coalesced list under a short lock; the refresh pass takes the list.
namespace rt::d3d12_metal::title_hooks {

enum Source : int { kTitle = 0, kDirectStorage = 1, kOther = 2, kSources = 3 };

using Ranges = std::vector<std::pair<std::uintptr_t, std::uintptr_t>>;

struct Taken {
    Ranges ranges[kSources];
    std::uint64_t reported[kSources]{}, bytes[kSources]{};
    bool any() const {
        return !ranges[kTitle].empty() || !ranges[kDirectStorage].empty() || !ranges[kOther].empty();
    }
};

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_TITLE_WRITE_HOOKS");
        return v && *v && std::strcmp(v, "0") != 0;
    }();
    return on;
}

struct Log {
    std::mutex mutex;
    Ranges ranges[kSources];
    std::uint64_t reported[kSources]{}, bytes[kSources]{};
    std::atomic<bool> pending{false};
};

inline Log& log() {
    static Log l;
    return l;
}

inline void merge(Ranges& ranges, std::uintptr_t gap = 0) {
    std::sort(ranges.begin(), ranges.end());
    std::size_t count = 0;
    for (const auto& [begin, end] : ranges) {
        if (begin >= end) continue;
        if (count && begin <= ranges[count - 1].second + gap)
            ranges[count - 1].second = std::max(ranges[count - 1].second, end);
        else
            ranges[count++] = {begin, end};
    }
    ranges.resize(count);
}

constexpr std::size_t kCompactAt = 8192;

inline void compact(Ranges& ranges) {
    merge(ranges);
    for (std::uintptr_t gap = 64u << 10; ranges.size() > kCompactAt / 2; gap <<= 2) merge(ranges, gap);
}

inline void note(const void* begin, std::size_t bytes, int source) {
    if (!begin || !bytes) return;
    const int s = source == kDirectStorage ? kDirectStorage : kOther;
    const auto at = reinterpret_cast<std::uintptr_t>(begin);
    Log& l = log();
    {
        std::lock_guard lock(l.mutex);
        ++l.reported[s];
        l.bytes[s] += bytes;
        Ranges& r = l.ranges[s];
        if (!r.empty() && at <= r.back().second && at + bytes >= r.back().first) {
            r.back().first = std::min(r.back().first, at);
            r.back().second = std::max(r.back().second, at + bytes);
        } else {
            r.emplace_back(at, at + bytes);
            if (r.size() >= kCompactAt) compact(r);
        }
    }
    l.pending.store(true, std::memory_order_release);
}

inline void take(Taken& out) {
    Log& l = log();
    if (!l.pending.load(std::memory_order_acquire)) return;
    std::lock_guard lock(l.mutex);
    l.pending.store(false, std::memory_order_relaxed);
    for (int s = kDirectStorage; s < kSources; ++s) {
        out.ranges[s].swap(l.ranges[s]);
        l.ranges[s].clear();
        out.reported[s] = std::exchange(l.reported[s], 0);
        out.bytes[s] = std::exchange(l.bytes[s], 0);
    }
}

inline bool install() {
    static const bool installed = [] {
        if (!enabled()) return false;
        rt::gdk::TitleMemoryHooks hooks;
        hooks.texel_write_from = [](const void* begin, std::size_t bytes, int source) { note(begin, bytes, source); };
        rt::gdk::set_title_memory_hooks(hooks);
        return true;
    }();
    return installed;
}

}  // namespace rt::d3d12_metal::title_hooks
