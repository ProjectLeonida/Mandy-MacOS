#include "internal.h"

#include <malloc/malloc.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace {

constexpr uint32_t kShards = 64;
constexpr size_t kInitialSlots = 4096;
constexpr uint32_t kBuckets = 1u << 16;
constexpr size_t kBucketMap = 1u << 17;
constexpr size_t kSmall = 1024;
constexpr uint32_t kApis = 16;
constexpr int kScanWords = 64;

struct Entry {
    uintptr_t ptr;
    uint64_t meta;
};

constexpr uint64_t kSizeMask = (1ull << 40) - 1;
uint64_t pack(uint64_t size, uint32_t bucket, uint32_t wshift) {
    return (size & kSizeMask) | (uint64_t(bucket) << 40) | (uint64_t(wshift) << 56);
}

void* map_zeroed(size_t bytes) {
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return p == MAP_FAILED ? nullptr : p;
}

struct Spin {
    std::atomic<uint32_t> v{0};
    void lock() {
        while (v.exchange(1, std::memory_order_acquire)) sched_yield();
    }
    void unlock() { v.store(0, std::memory_order_release); }
};

uint64_t hash_ptr(uintptr_t p) { return (uint64_t(p) >> 4) * 0x9E3779B97F4A7C15ull; }

struct alignas(64) Shard {
    Spin lock;
    Entry* tab = nullptr;
    size_t cap = 0;
    size_t n = 0;

    static size_t home(uint64_t h, size_t cap) { return (h >> 8) & (cap - 1); }

    bool grow() {
        const size_t ncap = cap ? cap * 2 : kInitialSlots;
        auto* nt = static_cast<Entry*>(map_zeroed(ncap * sizeof(Entry)));
        if (!nt) return false;
        for (size_t i = 0; i < cap; i++) {
            if (!tab[i].ptr) continue;
            size_t j = home(hash_ptr(tab[i].ptr), ncap);
            while (nt[j].ptr) j = (j + 1) & (ncap - 1);
            nt[j] = tab[i];
        }
        if (tab) munmap(tab, cap * sizeof(Entry));
        tab = nt;
        cap = ncap;
        return true;
    }

    // Returns the previous meta when ptr was already present (0 otherwise); false when the table could not grow.
    bool insert(uintptr_t ptr, uint64_t meta, uint64_t* prev) {
        *prev = 0;
        if ((n + 1) * 5 > cap * 3 && !grow() && !cap) return false;
        const size_t m = cap - 1;
        size_t i = home(hash_ptr(ptr), cap);
        while (tab[i].ptr) {
            if (tab[i].ptr == ptr) {
                *prev = tab[i].meta;
                tab[i].meta = meta;
                return true;
            }
            i = (i + 1) & m;
        }
        if (n * 10 >= cap * 9) return false;
        tab[i] = {ptr, meta};
        n++;
        return true;
    }

    bool remove(uintptr_t ptr, uint64_t* meta) {
        if (!cap) return false;
        const size_t m = cap - 1;
        size_t i = home(hash_ptr(ptr), cap);
        while (tab[i].ptr != ptr) {
            if (!tab[i].ptr) return false;
            i = (i + 1) & m;
        }
        *meta = tab[i].meta;
        size_t j = i;
        for (;;) {
            j = (j + 1) & m;
            if (!tab[j].ptr) break;
            const size_t k = home(hash_ptr(tab[j].ptr), cap);
            if (((j - k) & m) >= ((j - i) & m)) {
                tab[i] = tab[j];
                i = j;
            }
        }
        tab[i].ptr = 0;
        n--;
        return true;
    }
};

struct Key {
    uint64_t a, b;
    uint32_t cls_api;
    bool operator==(const Key& o) const { return a == o.a && b == o.b && cls_api == o.cls_api; }
};

uint64_t hash_key(const Key& k) {
    uint64_t h = k.a * 0x9E3779B97F4A7C15ull;
    h ^= (k.b + 0x7F4A7C15ull) * 0xC2B2AE3D27D4EB4Full;
    h ^= uint64_t(k.cls_api) * 0x165667B19E3779F9ull;
    return h ^ (h >> 29);
}

struct Bucket {
    std::atomic<int64_t> live;
    std::atomic<int64_t> count;
    std::atomic<uint64_t> allocs;
    Key key;
};

struct Cache {
    Key key;
    uint32_t idx;
};

struct ImgRange {
    uintptr_t lo, hi;
};

struct State {
    bool on = false;
    uint32_t depth = 2;
    uint32_t sample_mask = 7;
    uint32_t sample_shift = 3;
    unsigned period = 10;
    uint64_t t0 = 0;
    Shard shards[kShards];
    Bucket* buckets = nullptr;
    uint32_t* map = nullptr;
    Spin map_lock;
    uint32_t nbuckets = 1;
    std::atomic<uint64_t> api_allocs[kApis]{};
    std::atomic<uint64_t> api_bytes[kApis]{};
    std::atomic<uint64_t> frees{0};
    std::atomic<uint64_t> untracked_frees{0};
    std::atomic<uint64_t> stale{0};
    std::atomic<uint64_t> table_full{0};
    std::atomic<uint64_t> bucket_overflow{0};
    ImgRange img[8];
    std::atomic<uint32_t> nimg{0};
};

State g;

thread_local Cache t_cache[256];
thread_local uint32_t t_sample_n;
thread_local uintptr_t t_stack_lo, t_stack_hi;
thread_local bool t_stack_known;

uint32_t bucket_for(const Key& k) {
    const uint64_t h = hash_key(k);
    Cache& c = t_cache[h & 255];
    if (c.idx && c.key == k) return c.idx;
    g.map_lock.lock();
    size_t i = (h >> 8) & (kBucketMap - 1);
    uint32_t idx = 0;
    for (;;) {
        const uint32_t s = g.map[i];
        if (!s) {
            if (g.nbuckets < kBuckets) {
                idx = g.nbuckets++;
                g.buckets[idx].key = k;
                g.map[i] = idx;
            }
            break;
        }
        if (g.buckets[s].key == k) {
            idx = s;
            break;
        }
        i = (i + 1) & (kBucketMap - 1);
    }
    g.map_lock.unlock();
    if (!idx) {
        g.bucket_overflow.fetch_add(1, std::memory_order_relaxed);
        return 0;
    }
    c.key = k;
    c.idx = idx;
    return idx;
}

bool looks_like_return(uintptr_t v) {
    const auto* c = reinterpret_cast<const uint8_t*>(v);
    if (c[-5] == 0xE8) return true;
    if (c[-2] == 0xFF && (c[-1] & 0x38) == 0x10) return true;
    if (c[-3] == 0xFF && (c[-2] & 0x38) == 0x10) return true;
    if (c[-6] == 0xFF && (c[-5] & 0x38) == 0x10) return true;
    return false;
}

bool in_image(uintptr_t v, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        if (v >= g.img[i].lo + 8 && v < g.img[i].hi) return true;
    return false;
}

__attribute__((noinline)) uintptr_t outer_caller(uintptr_t ret0) {
    const uint32_t n = g.nimg.load(std::memory_order_acquire);
    if (!n) return 0;
    if (!t_stack_known) {
        pthread_t self = pthread_self();
        t_stack_hi = reinterpret_cast<uintptr_t>(pthread_get_stackaddr_np(self));
        t_stack_lo = t_stack_hi - pthread_get_stacksize_np(self);
        t_stack_known = true;
    }
    auto* fp = static_cast<uintptr_t*>(__builtin_frame_address(0));
    const auto end = reinterpret_cast<const uintptr_t*>(t_stack_hi);
    for (int hop = 0; hop < 8; hop++) {
        if (reinterpret_cast<uintptr_t>(fp) < t_stack_lo || fp + 2 >= end || (reinterpret_cast<uintptr_t>(fp) & 7)) return 0;
        if (fp[1] == ret0) {
            const uintptr_t* w = fp + 2;
            for (int i = 0; i < kScanWords && w + i < end; i++) {
                const uintptr_t v = w[i];
                if (v != ret0 && in_image(v, n) && looks_like_return(v)) return v;
            }
            return 0;
        }
        auto* next = reinterpret_cast<uintptr_t*>(fp[0]);
        if (next <= fp) return 0;
        fp = next;
    }
    return 0;
}

void refresh_images() {
    uint32_t n = 0;
    ImgRange r[8];
    for (size_t i = 0; n < 8; i++) {
        gta6rt_module* m = gta6rt_module_at(i);
        if (!m) break;
        const gta6rt_module_desc* d = gta6rt_module_info(m);
        if (d->kind == GTA6RT_MODULE_GUEST_IMAGE && d->size) r[n++] = {uintptr_t(d->base), uintptr_t(d->base + d->size)};
    }
    if (!n) return;
    for (uint32_t i = 0; i < n; i++) g.img[i] = r[i];
    g.nimg.store(n, std::memory_order_release);
}

std::string describe(uint64_t addr) {
    char buf[160];
    if (!addr) return "-";
    if (gta6rt_module* m = gta6rt_module_find_by_address(addr)) {
        const gta6rt_module_desc* d = gta6rt_module_info(m);
        snprintf(buf, sizeof buf, "%s+0x%llx", d->name ? d->name : "?", (unsigned long long)(addr - d->base));
    } else {
        snprintf(buf, sizeof buf, "0x%llx", (unsigned long long)addr);
    }
    return buf;
}

const char* api_name(uint32_t api) {
    static const char* names[] = {"?", "HeapAlloc", "HeapReAlloc", "LocalAlloc", "GlobalAlloc", "malloc", "calloc", "realloc", "XMemAlloc"};
    return api < sizeof names / sizeof *names ? names[api] : "?";
}

std::string size_label(uint32_t cls) {
    char buf[32];
    const uint64_t b = 1ull << cls;
    if (b >= (1ull << 20)) snprintf(buf, sizeof buf, "<=%llu MiB", (unsigned long long)(b >> 20));
    else if (b >= 1024) snprintf(buf, sizeof buf, "<=%llu KiB", (unsigned long long)(b >> 10));
    else snprintf(buf, sizeof buf, "<=%llu B", (unsigned long long)b);
    return buf;
}

double mib(int64_t b) { return double(b) / (1024.0 * 1024.0); }

struct Row {
    uint32_t idx;
    int64_t live, count, growth;
};

void log_row(unsigned rank, const Row& r) {
    const Key& k = g.buckets[r.idx].key;
    const int64_t avg = r.count > 0 ? r.live / r.count : 0;
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "  #%u live %.1f MiB (%+.1f) n=%lld avg %lld B %s %s %s <- %s", rank, mib(r.live),
               mib(r.growth), (long long)r.count, (long long)avg, size_label(k.cls_api >> 8).c_str(), api_name(k.cls_api & 255),
               describe(k.a).c_str(), describe(k.b).c_str());
}

std::vector<int64_t> g_last_live;

void report() {
    refresh_images();
    const uint32_t nb = g.nbuckets;
    if (g_last_live.size() < nb) g_last_live.resize(nb, 0);
    std::vector<Row> rows;
    rows.reserve(nb);
    int64_t total_live = 0, total_count = 0;
    int64_t api_live[kApis] = {};
    std::unordered_map<uint64_t, std::pair<int64_t, int64_t>> by_caller;
    for (uint32_t i = 0; i < nb; i++) {
        const int64_t live = g.buckets[i].live.load(std::memory_order_relaxed);
        const int64_t cnt = g.buckets[i].count.load(std::memory_order_relaxed);
        total_live += live;
        total_count += cnt;
        if (i) {
            api_live[g.buckets[i].key.cls_api & 15] += live;
            auto& c = by_caller[g.buckets[i].key.a];
            c.first += live;
            c.second += cnt;
        }
        if (live > 0 || cnt > 0) rows.push_back({i, live, cnt, live - g_last_live[i]});
    }
    size_t entries = 0;
    for (auto& s : g.shards) entries += s.n;
    uint64_t allocs = 0, bytes = 0;
    for (uint32_t a = 0; a < kApis; a++) {
        allocs += g.api_allocs[a].load(std::memory_order_relaxed);
        bytes += g.api_bytes[a].load(std::memory_order_relaxed);
    }
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus",
               "t+%llus live ~%.1f MiB in ~%lld blocks; allocs %llu (%.1f GiB requested), frees %llu, untracked frees %llu, stale %llu, "
               "tracked entries %zu, buckets %u, sample 1/%u below 1 KiB, depth %u, table-full %llu, bucket-overflow %llu",
               (unsigned long long)((gta6rt_os::monotonic_ns() - g.t0) / 1000000000ull), mib(total_live), (long long)total_count,
               (unsigned long long)allocs, double(bytes) / (1024.0 * 1024.0 * 1024.0), (unsigned long long)g.frees.load(),
               (unsigned long long)g.untracked_frees.load(), (unsigned long long)g.stale.load(), entries, nb, g.sample_mask + 1,
               g.depth, (unsigned long long)g.table_full.load(), (unsigned long long)g.bucket_overflow.load());
    std::string apis;
    for (uint32_t a = 1; a < kApis; a++) {
        const uint64_t n = g.api_allocs[a].load(std::memory_order_relaxed);
        if (!n) continue;
        char buf[160];
        snprintf(buf, sizeof buf, " %s live %.1f MiB (allocs %llu, %.1f MiB requested);", api_name(a), mib(api_live[a]),
                 (unsigned long long)n, mib(int64_t(g.api_bytes[a].load(std::memory_order_relaxed))));
        apis += buf;
    }
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "by api:%s", apis.c_str());

    malloc_zone_t** zones = nullptr;
    unsigned nz = 0;
    if (!malloc_get_all_zones(0, nullptr, reinterpret_cast<vm_address_t**>(&zones), &nz)) {
        uint64_t in_use = 0;
        std::string zs;
        for (unsigned i = 0; i < nz; i++) {
            malloc_statistics_t st = {};
            malloc_zone_statistics(zones[i], &st);
            in_use += st.size_in_use;
            if (!st.size_in_use && !st.size_allocated) continue;
            const char* nm = malloc_get_zone_name(zones[i]);
            char buf[200];
            snprintf(buf, sizeof buf, " [%s: in use %.1f MiB, %zu blocks, allocated %.1f MiB]", nm ? nm : "?", mib(int64_t(st.size_in_use)),
                     size_t(st.blocks_in_use), mib(int64_t(st.size_allocated)));
            zs += buf;
        }
        gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "malloc zones: in use %.1f MiB total, census ~%.1f MiB, not attributed ~%.1f MiB;%s",
                   mib(int64_t(in_use)), mib(total_live), mib(int64_t(in_use) - total_live), zs.c_str());
    }

    const size_t top = std::min<size_t>(15, rows.size());
    std::partial_sort(rows.begin(), rows.begin() + top, rows.end(), [](const Row& a, const Row& b) { return a.live > b.live; });
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "top %zu buckets by live bytes:", top);
    for (size_t i = 0; i < top; i++) log_row(unsigned(i + 1), rows[i]);

    std::vector<Row> grow(rows);
    const size_t gtop = std::min<size_t>(15, grow.size());
    std::partial_sort(grow.begin(), grow.begin() + gtop, grow.end(), [](const Row& a, const Row& b) { return a.growth > b.growth; });
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "top %zu buckets by growth since the last report:", gtop);
    for (size_t i = 0; i < gtop; i++)
        if (grow[i].growth > 0) log_row(unsigned(i + 1), grow[i]);

    std::vector<std::pair<uint64_t, std::pair<int64_t, int64_t>>> callers(by_caller.begin(), by_caller.end());
    std::erase_if(callers, [](const auto& c) { return c.second.first <= 0; });
    const size_t ctop = std::min<size_t>(8, callers.size());
    std::partial_sort(callers.begin(), callers.begin() + ctop, callers.end(),
                      [](const auto& a, const auto& b) { return a.second.first > b.second.first; });
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "top %zu callers (all size classes) by live bytes:", ctop);
    for (size_t i = 0; i < ctop; i++)
        gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "  #%zu live %.1f MiB n=%lld %s", i + 1, mib(callers[i].second.first),
                   (long long)callers[i].second.second, describe(callers[i].first).c_str());

    for (uint32_t i = 0; i < nb; i++) g_last_live[i] = g.buckets[i].live.load(std::memory_order_relaxed);
}

void* reporter(void*) {
    for (;;) {
        sleep(g.period);
        report();
    }
    return nullptr;
}

bool init() {
    const char* e = getenv("GTA6RT_OS_HEAP_CENSUS");
    if (!e || !*e || !strcmp(e, "0")) return false;
    g.buckets = static_cast<Bucket*>(map_zeroed(sizeof(Bucket) * kBuckets));
    g.map = static_cast<uint32_t*>(map_zeroed(sizeof(uint32_t) * kBucketMap));
    if (!g.buckets || !g.map) return false;
    if (const char* d = getenv("GTA6RT_OS_HEAP_CENSUS_DEPTH")) g.depth = strtoul(d, nullptr, 10) >= 2 ? 2 : 1;
    if (const char* s = getenv("GTA6RT_OS_HEAP_CENSUS_SAMPLE")) {
        unsigned long n = strtoul(s, nullptr, 10);
        if (n < 1) n = 1;
        if (n > 4096) n = 4096;
        g.sample_shift = 0;
        while ((2ul << g.sample_shift) <= n) g.sample_shift++;
        g.sample_mask = (1u << g.sample_shift) - 1;
    } else {
        g.sample_mask = 7;
        g.sample_shift = 3;
    }
    if (const char* p = getenv("GTA6RT_OS_HEAP_CENSUS_S")) {
        const unsigned long n = strtoul(p, nullptr, 10);
        if (n >= 1 && n <= 3600) g.period = unsigned(n);
    }
    g.t0 = gta6rt_os::monotonic_ns();
    refresh_images();
    pthread_t t;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    pthread_create(&t, &at, reporter, nullptr);
    pthread_attr_destroy(&at);
    gta6rt_log(GTA6RT_LOG_INFO, "heapcensus", "on: every %us, depth %u, sample 1/%u below 1 KiB", g.period, g.depth, g.sample_mask + 1);
    return true;
}

bool enabled() {
    static const bool on = init();
    return on;
}

}  // namespace

extern "C" void gta6rt_os_heap_census_alloc(void* p, size_t size, uint32_t api, const void* caller) {
    if (!p || !enabled()) return;
    g.api_allocs[api & (kApis - 1)].fetch_add(1, std::memory_order_relaxed);
    g.api_bytes[api & (kApis - 1)].fetch_add(size, std::memory_order_relaxed);
    uint32_t wshift = 0;
    if (size < kSmall && g.sample_mask) {
        if ((++t_sample_n & g.sample_mask) != 0) return;
        wshift = g.sample_shift;
    }
    const uintptr_t ret0 = reinterpret_cast<uintptr_t>(caller);
    const uintptr_t ret1 = g.depth >= 2 && ret0 ? outer_caller(ret0) : 0;
    const uint32_t cls = size <= 1 ? 0 : 64 - __builtin_clzll(size - 1);
    const uint32_t b = bucket_for({ret0, ret1, (cls << 8) | (api & 15)});
    const auto up = reinterpret_cast<uintptr_t>(p);
    Shard& s = g.shards[hash_ptr(up) >> 58];
    uint64_t prev = 0;
    s.lock.lock();
    const bool ok = s.insert(up, pack(size, b, wshift), &prev);
    s.lock.unlock();
    if (!ok) {
        g.table_full.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    Bucket& bk = g.buckets[b];
    bk.allocs.fetch_add(1, std::memory_order_relaxed);
    bk.live.fetch_add(int64_t(size) << wshift, std::memory_order_relaxed);
    bk.count.fetch_add(int64_t(1) << wshift, std::memory_order_relaxed);
    if (prev) {
        const uint32_t ow = uint32_t(prev >> 56) & 15;
        Bucket& ob = g.buckets[(prev >> 40) & 0xFFFF];
        ob.live.fetch_sub(int64_t(prev & kSizeMask) << ow, std::memory_order_relaxed);
        ob.count.fetch_sub(int64_t(1) << ow, std::memory_order_relaxed);
        g.stale.fetch_add(1, std::memory_order_relaxed);
    }
}

extern "C" void gta6rt_os_heap_census_free(void* p) {
    if (!p || !enabled()) return;
    g.frees.fetch_add(1, std::memory_order_relaxed);
    const auto up = reinterpret_cast<uintptr_t>(p);
    Shard& s = g.shards[hash_ptr(up) >> 58];
    uint64_t meta = 0;
    s.lock.lock();
    const bool found = s.remove(up, &meta);
    s.lock.unlock();
    if (!found) {
        g.untracked_frees.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint32_t w = uint32_t(meta >> 56) & 15;
    Bucket& bk = g.buckets[(meta >> 40) & 0xFFFF];
    bk.live.fetch_sub(int64_t(meta & kSizeMask) << w, std::memory_order_relaxed);
    bk.count.fetch_sub(int64_t(1) << w, std::memory_order_relaxed);
}

namespace gta6rt_os {
bool heap_census_snapshot(int64_t* live, int64_t* count, uint64_t* untracked_frees, size_t* entries, uint32_t* buckets) {
    if (!enabled()) return false;
    int64_t l = 0, c = 0;
    for (uint32_t i = 0; i < g.nbuckets; i++) {
        l += g.buckets[i].live.load(std::memory_order_relaxed);
        c += g.buckets[i].count.load(std::memory_order_relaxed);
    }
    size_t n = 0;
    for (auto& s : g.shards) n += s.n;
    *live = l;
    *count = c;
    *untracked_frees = g.untracked_frees.load(std::memory_order_relaxed);
    *entries = n;
    *buckets = g.nbuckets;
    return true;
}
}  // namespace gta6rt_os
