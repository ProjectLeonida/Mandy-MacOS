#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "record_locate.h"

// GTA6RT_METAL_TSHARP_SCAN=1: finds the T#s that material pixel shaders read from tables the layer never sees by reading the
// title's memory, so the miss feed needs no shader rows. Two threads of their own (never the present thread):
// - discovery, at world entry and then every GTA6RT_METAL_TSHARP_SCAN_EVERY_S (10) seconds, walks the title ranges (alias
//   windows left out) at 32-byte steps for runs of at least 8 consecutive T#s that decode, taking at most
//   GTA6RT_METAL_TSHARP_SCAN_MB (1024) bytes and GTA6RT_METAL_TSHARP_SCAN_S (2) seconds a pass and going on where the last
//   pass stopped; the runs are kept as regions (neighbours merged, GTA6RT_METAL_TSHARP_SCAN_REGION_MB (64) in all);
// - maintenance, every GTA6RT_METAL_TSHARP_SCAN_MAINT_MS (500) ms, reads the regions only and hands every T# whose exact
//   words the layer holds no image entry for to the feed.
namespace tsharp_scan {

using Words = std::array<std::uint32_t, 8>;
using Range = std::pair<std::uint64_t, std::uint64_t>;
using clock = std::chrono::steady_clock;

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_TSHARP_SCAN");  // on; =0 off
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

struct WordsHash {
    std::size_t operator()(const Words& w) const {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const std::uint32_t x : w) h = (h ^ x) * 0x100000001b3ull;
        return std::size_t(h ^ (h >> 29));
    }
};

struct Hooks {
    std::function<void(std::vector<Range>&)> ranges;
    std::function<std::uint64_t(std::uint64_t)> pool_run;
    std::function<bool(const Words&)> valid;
    std::function<bool(const Words&)> feedable;
    std::function<void(const Words*, std::size_t, std::uint8_t*)> bound;
    std::function<bool(const Words&)> feed;
};

struct Snapshot {
    std::size_t regions = 0;
    std::uint64_t region_bytes = 0, regions_refused = 0;
    std::uint64_t disc_bytes = 0, disc_passes = 0, cycles = 0, disc_faults = 0;
    double disc_max_ms = 0;
    std::uint64_t maint_bytes = 0, maint_passes = 0, maint_faults = 0;
    double maint_max_ms = 0;
    std::uint64_t valid = 0, tracked = 0, tracked_bound = 0;
    std::uint64_t fed_new = 0, refed = 0, feed_refused = 0, seen_full = 0, regions_dropped = 0;
};

class Scanner {
public:
    ~Scanner() { stop(); }

    void start(Hooks hooks) {
        if (started_) return;
        started_ = true;
        hooks_ = std::move(hooks);
        const auto env = record_locate::env_u64;
        disc_bytes_cap_ = env("GTA6RT_METAL_TSHARP_SCAN_MB", 1024) << 20;
        disc_seconds_cap_ = double(env("GTA6RT_METAL_TSHARP_SCAN_S", 2));
        disc_every_ = std::chrono::milliseconds(env("GTA6RT_METAL_TSHARP_SCAN_EVERY_S", 10) * 1000);
        maint_every_ = std::chrono::milliseconds(std::max<std::uint64_t>(50, env("GTA6RT_METAL_TSHARP_SCAN_MAINT_MS", 500)));
        region_cap_ = env("GTA6RT_METAL_TSHARP_SCAN_REGION_MB", 64) << 20;
        discovery_ = std::thread([this] { discovery_loop(); });
        maintenance_ = std::thread([this] { maintenance_loop(); });
    }

    void stop() {
        {
            std::lock_guard lock(wake_mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        if (discovery_.joinable()) discovery_.join();
        if (maintenance_.joinable()) maintenance_.join();
    }

    bool started() const { return started_; }

    void world_entered() {
        {
            std::lock_guard lock(wake_mutex_);
            world_ = true;
        }
        wake_.notify_all();
    }

    Snapshot take() {
        Snapshot s;
        {
            std::lock_guard lock(regions_mutex_);
            s.regions = regions_.size();
            for (const Range& r : regions_) s.region_bytes += r.second - r.first;
        }
        s.regions_refused = regions_refused_.load(std::memory_order_relaxed);
        s.disc_bytes = disc_bytes_.exchange(0, std::memory_order_relaxed);
        s.disc_passes = disc_passes_.exchange(0, std::memory_order_relaxed);
        s.cycles = cycles_.load(std::memory_order_relaxed);
        s.disc_faults = disc_faults_.exchange(0, std::memory_order_relaxed);
        s.disc_max_ms = double(disc_max_us_.exchange(0, std::memory_order_relaxed)) / 1000.0;
        s.maint_bytes = maint_bytes_.exchange(0, std::memory_order_relaxed);
        s.maint_passes = maint_passes_.exchange(0, std::memory_order_relaxed);
        s.maint_faults = maint_faults_.exchange(0, std::memory_order_relaxed);
        s.maint_max_ms = double(maint_max_us_.exchange(0, std::memory_order_relaxed)) / 1000.0;
        s.valid = valid_.load(std::memory_order_relaxed);
        s.tracked = tracked_.load(std::memory_order_relaxed);
        s.tracked_bound = tracked_bound_.load(std::memory_order_relaxed);
        s.fed_new = fed_new_.exchange(0, std::memory_order_relaxed);
        s.refed = refed_.exchange(0, std::memory_order_relaxed);
        s.feed_refused = feed_refused_.exchange(0, std::memory_order_relaxed);
        s.seen_full = seen_full_.exchange(0, std::memory_order_relaxed);
        s.regions_dropped = regions_dropped_.exchange(0, std::memory_order_relaxed);
        return s;
    }

private:
    static constexpr std::size_t kChunk = 1u << 20, kPage = 4096, kRecord = 32, kMinRun = 8, kBatch = 256;
    static constexpr std::uint64_t kMergeGap = 4096, kMaxFaults = 4096;
    static constexpr std::size_t kSeenCap = 131072;

    bool wait(clock::duration d) {
        std::unique_lock lock(wake_mutex_);
        wake_.wait_for(lock, d, [this] { return stop_; });
        return !stop_;
    }
    bool stopping() {
        std::lock_guard lock(wake_mutex_);
        return stop_;
    }
    bool world() {
        std::lock_guard lock(wake_mutex_);
        return world_;
    }
    static std::uint64_t micros(clock::time_point from) {
        return std::uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(clock::now() - from).count());
    }
    static void raise(std::atomic<std::uint64_t>& to, std::uint64_t v) {
        std::uint64_t cur = to.load(std::memory_order_relaxed);
        while (v > cur && !to.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
        }
    }

    bool quick(const std::uint8_t* p) const {
        std::uint32_t w0, w1, w3;
        std::memcpy(&w0, p, 4);
        std::memcpy(&w1, p + 4, 4);
        std::memcpy(&w3, p + 12, 4);
        return (w0 | w1) && (w3 >> 28) >= 8;
    }

    void add_region(std::uint64_t lo, std::uint64_t hi) {
        std::lock_guard lock(regions_mutex_);
        std::vector<Range> next = regions_;
        next.emplace_back(lo, hi);
        std::sort(next.begin(), next.end());
        std::vector<Range> merged;
        for (const Range& r : next) {
            if (!merged.empty() && r.first <= merged.back().second + kMergeGap)
                merged.back().second = std::max(merged.back().second, r.second);
            else
                merged.push_back(r);
        }
        std::uint64_t total = 0;
        for (const Range& r : merged) total += r.second - r.first;
        if (total > region_cap_) {
            regions_refused_.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        regions_ = std::move(merged);
    }

    void discovery_pass() {
        const auto began = clock::now();
        std::vector<Range> ranges;
        hooks_.ranges(ranges);
        std::uint64_t scanned = 0, faults = 0;
        std::uint64_t run_start = 0, run_end = 0, run_len = 0;
        const auto flush = [&] {
            if (run_len >= kMinRun) add_region(run_start, run_end);
            run_len = 0;
        };
        std::vector<std::uint8_t> buffer(kChunk);
        bool cut = false;
        std::uint64_t reached = cursor_;
        for (const Range& range : ranges) {
            if (cut) break;
            if (range.second <= cursor_) continue;
            std::uint64_t at = (std::max(range.first, cursor_) + kRecord - 1) & ~std::uint64_t(kRecord - 1);
            const std::uint64_t hi = range.second;
            while (at < hi && !cut) {
                if (stopping() || scanned >= disc_bytes_cap_ || faults >= kMaxFaults ||
                    std::chrono::duration<double>(clock::now() - began).count() > disc_seconds_cap_) {
                    cut = true;
                    break;
                }
                std::uint64_t end = 0;
                const std::uint64_t pool = hooks_.pool_run ? hooks_.pool_run(at) : 0;
                if (pool) {
                    end = std::min<std::uint64_t>(hi, at + pool);
                } else {
                    if (record_locate::detail::unreadable_region(at, end)) {
                        flush();
                        at = std::min(end, hi);
                        reached = at;
                        continue;
                    }
                    end = std::min(end, hi);
                }
                while (at < end && !cut) {
                    const std::size_t n = std::size_t(std::min<std::uint64_t>(kChunk, end - at)) & ~std::size_t(kRecord - 1);
                    if (!n) {
                        at = end;
                        break;
                    }
                    const auto scan_piece = [&](std::uint64_t base, std::size_t bytes) {
                        if (run_len && run_end != base) flush();
                        for (std::size_t j = 0; j + kRecord <= bytes; j += kRecord) {
                            const std::uint8_t* p = buffer.data() + j;
                            Words w;
                            bool ok = false;
                            if (quick(p)) {
                                std::memcpy(w.data(), p, kRecord);
                                ok = hooks_.valid(w);
                            }
                            if (ok) {
                                if (!run_len) run_start = base + j;
                                ++run_len;
                                run_end = base + j + kRecord;
                            } else {
                                flush();
                            }
                        }
                        scanned += bytes;
                    };
                    if (record_locate::detail::read_guarded(at, buffer.data(), n)) {
                        scan_piece(at, n);
                    } else {
                        for (std::size_t off = 0; off < n; off += kPage) {
                            const std::size_t m = std::min<std::size_t>(kPage, n - off);
                            if (record_locate::detail::read_guarded(at + off, buffer.data(), m)) {
                                scan_piece(at + off, m);
                            } else {
                                ++faults;
                                flush();
                            }
                        }
                    }
                    at += n;
                    reached = at;
                    if (scanned >= disc_bytes_cap_ ||
                        std::chrono::duration<double>(clock::now() - began).count() > disc_seconds_cap_)
                        cut = true;
                }
            }
        }
        flush();
        if (cut) {
            cursor_ = reached;
        } else {
            cursor_ = 0;
            cycles_.fetch_add(1, std::memory_order_relaxed);
        }
        disc_bytes_.fetch_add(scanned, std::memory_order_relaxed);
        disc_faults_.fetch_add(faults, std::memory_order_relaxed);
        disc_passes_.fetch_add(1, std::memory_order_relaxed);
        raise(disc_max_us_, micros(began));
    }

    void discovery_loop() {
        while (!stopping() && !world()) wait(std::chrono::milliseconds(100));
        while (!stopping()) {
            const auto began = clock::now();
            discovery_pass();
            bool any;
            {
                std::lock_guard lock(regions_mutex_);
                any = !regions_.empty();
            }
            const auto every = any ? disc_every_ : std::min<clock::duration>(disc_every_, std::chrono::seconds(1));
            const auto spent = clock::now() - began;
            if (!wait(spent < every ? every - spent : std::chrono::milliseconds(0))) break;
        }
    }

    struct Known {
        std::uint32_t last_pass = 0;
        std::uint32_t fed_s = 0;
        bool bound = false;
    };

    static std::uint32_t now_s() {
        return std::uint32_t(std::chrono::duration_cast<std::chrono::seconds>(clock::now().time_since_epoch()).count());
    }

    void maintenance_pass() {
        const auto began = clock::now();
        std::vector<Range> regions;
        {
            std::lock_guard lock(regions_mutex_);
            regions = regions_;
        }
        ++pass_;
        const std::uint32_t now = now_s();
        std::uint64_t bytes = 0, faults = 0;
        std::vector<Words> found;
        std::vector<Range> dead;
        for (const Range& region : regions) {
            const std::size_t before = found.size();
            std::uint64_t faulted = 0, read = 0;
            for (std::uint64_t at = region.first; at < region.second;) {
                const std::size_t n = std::size_t(std::min<std::uint64_t>(kChunk, region.second - at)) & ~std::size_t(kRecord - 1);
                if (!n) break;
                const auto take = [&](std::size_t bytes_in) {
                    read += bytes_in;
                    for (std::size_t j = 0; j + kRecord <= bytes_in; j += kRecord) {
                        const std::uint8_t* p = buffer_.data() + j;
                        if (!quick(p)) continue;
                        Words w;
                        std::memcpy(w.data(), p, kRecord);
                        if (hooks_.valid(w) && hooks_.feedable(w)) found.push_back(w);
                    }
                };
                if (record_locate::detail::read_guarded(at, buffer_.data(), n)) {
                    take(n);
                } else {
                    for (std::size_t off = 0; off < n; off += kPage) {
                        const std::size_t m = std::min<std::size_t>(kPage, n - off);
                        if (record_locate::detail::read_guarded(at + off, buffer_.data(), m)) take(m);
                        else ++faulted;
                    }
                }
                at += n;
            }
            bytes += read;
            faults += faulted;
            const bool empty = found.size() == before;
            std::uint32_t& misses = empty_[region.first];
            misses = empty ? misses + 1 : 0;
            if (read == 0 || (empty && misses >= 6)) dead.push_back(region);
        }
        std::erase_if(empty_, [&](const auto& e) {
            return std::none_of(regions.begin(), regions.end(), [&](const Range& r) { return r.first == e.first; });
        });
        if (!dead.empty()) {
            std::lock_guard lock(regions_mutex_);
            for (const Range& d : dead) {
                empty_.erase(d.first);
                const auto it = std::find(regions_.begin(), regions_.end(), d);
                if (it != regions_.end()) {
                    regions_.erase(it);
                    regions_dropped_.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }

        std::vector<std::uint8_t> bound(kBatch);
        std::uint64_t fed_new = 0, refed = 0, refused = 0, full = 0;
        for (std::size_t i = 0; i < found.size() && !stopping(); i += kBatch) {
            const std::size_t n = std::min(kBatch, found.size() - i);
            hooks_.bound(found.data() + i, n, bound.data());
            for (std::size_t k = 0; k < n; ++k) {
                const Words& w = found[i + k];
                auto it = known_.find(w);
                if (bound[k]) {
                    if (it == known_.end()) {
                        if (known_.size() >= kSeenCap) {
                            ++full;
                            continue;
                        }
                        it = known_.emplace(w, Known{}).first;
                    }
                    it->second.bound = true;
                    it->second.last_pass = pass_;
                    continue;
                }
                bool feed = false, again = false;
                if (it == known_.end()) {
                    if (known_.size() >= kSeenCap) {
                        ++full;
                        continue;
                    }
                    feed = true;
                } else {
                    it->second.last_pass = pass_;
                    if (it->second.bound) {
                        feed = again = true;
                    } else if (now - it->second.fed_s > 90) {
                        feed = again = true;
                    }
                }
                if (!feed) continue;
                if (!hooks_.feed(w)) {
                    ++refused;
                    continue;
                }
                Known& state = known_[w];
                state.bound = false;
                state.fed_s = now;
                state.last_pass = pass_;
                (again ? refed : fed_new) += 1;
            }
        }
        if (pass_ % 120 == 0)
            for (auto it = known_.begin(); it != known_.end();)
                it = pass_ - it->second.last_pass > 120 ? known_.erase(it) : std::next(it);
        std::uint64_t tracked_bound = 0;
        for (const auto& [w, k] : known_) tracked_bound += k.bound;
        valid_.store(found.size(), std::memory_order_relaxed);
        tracked_.store(known_.size(), std::memory_order_relaxed);
        tracked_bound_.store(tracked_bound, std::memory_order_relaxed);
        fed_new_.fetch_add(fed_new, std::memory_order_relaxed);
        refed_.fetch_add(refed, std::memory_order_relaxed);
        feed_refused_.fetch_add(refused, std::memory_order_relaxed);
        seen_full_.fetch_add(full, std::memory_order_relaxed);
        maint_bytes_.fetch_add(bytes, std::memory_order_relaxed);
        maint_faults_.fetch_add(faults, std::memory_order_relaxed);
        maint_passes_.fetch_add(1, std::memory_order_relaxed);
        raise(maint_max_us_, micros(began));
    }

    void maintenance_loop() {
        buffer_.resize(kChunk);
        while (!stopping() && !world()) wait(std::chrono::milliseconds(100));
        while (!stopping()) {
            const auto began = clock::now();
            maintenance_pass();
            const auto spent = clock::now() - began;
            if (!wait(spent < maint_every_ ? maint_every_ - spent : std::chrono::milliseconds(1))) break;
        }
    }

    bool started_ = false;
    Hooks hooks_;
    std::uint64_t disc_bytes_cap_ = 0, region_cap_ = 0;
    double disc_seconds_cap_ = 0;
    clock::duration disc_every_{}, maint_every_{};
    std::thread discovery_, maintenance_;
    std::mutex wake_mutex_;
    std::condition_variable wake_;
    bool stop_ = false, world_ = false;
    std::mutex regions_mutex_;
    std::vector<Range> regions_;
    std::uint64_t cursor_ = 0;
    std::vector<std::uint8_t> buffer_;
    std::unordered_map<Words, Known, WordsHash> known_;
    std::unordered_map<std::uint64_t, std::uint32_t> empty_;
    std::uint32_t pass_ = 0;
    std::atomic<std::uint64_t> regions_refused_{0}, disc_bytes_{0}, disc_passes_{0}, cycles_{0}, disc_faults_{0}, disc_max_us_{0},
        maint_bytes_{0}, maint_passes_{0}, maint_faults_{0}, maint_max_us_{0}, valid_{0}, tracked_{0}, tracked_bound_{0},
        fed_new_{0}, refed_{0}, feed_refused_{0}, seen_full_{0}, regions_dropped_{0};
};

}  // namespace tsharp_scan
