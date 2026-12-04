#include "t.h"

#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <pthread.h>
#include <stdlib.h>
#include <unistd.h>
#include <vector>

namespace gta6rt_os {
bool heap_census_snapshot(int64_t* live, int64_t* count, uint64_t* untracked_frees, size_t* entries, uint32_t* buckets);
}

struct Snap {
    int64_t live = 0, count = 0;
    uint64_t untracked = 0;
    size_t entries = 0;
    uint32_t buckets = 0;
    bool ok = false;
};

static Snap snap() {
    Snap s;
    s.ok = gta6rt_os::heap_census_snapshot(&s.live, &s.count, &s.untracked, &s.entries, &s.buckets);
    return s;
}

static void test_exact_tracking() {
    SECTION("live bytes follow HeapAlloc/HeapFree/HeapReAlloc/LocalAlloc exactly with sample 1");
    HANDLE h = GetProcessHeap();
    Snap a = snap();
    CHECK(a.ok);
    std::vector<void*> v;
    for (int i = 0; i < 1000; i++) v.push_back(HeapAlloc(h, 0, 4096));
    Snap b = snap();
    CHECK_EQ(b.live - a.live, 1000 * 4096);
    CHECK_EQ(b.count - a.count, 1000);
    for (int i = 0; i < 500; i++) HeapFree(h, 0, v[i]);
    Snap c = snap();
    CHECK_EQ(c.live - a.live, 500 * 4096);
    void* r = HeapReAlloc(h, HEAP_ZERO_MEMORY, v[500], 10000);
    CHECK(r != nullptr);
    Snap d = snap();
    CHECK_EQ(d.live - a.live, 500 * 4096 - 4096 + 10000);
    CHECK_EQ(d.count - a.count, 500);
    v[500] = r;
    void* l = LocalAlloc(LMEM_ZEROINIT, 300);
    CHECK_EQ(snap().live - d.live, 300);
    LocalFree(l);
    CHECK_EQ(snap().live - d.live, 0);
    for (size_t i = 500; i < v.size(); i++) HeapFree(h, 0, v[i]);
    Snap e = snap();
    CHECK_EQ(e.live - a.live, 0);
    CHECK_EQ(e.count - a.count, 0);
    CHECK_EQ(e.entries, a.entries);
}

static void test_untracked_free() {
    SECTION("a block the census never saw is counted, not subtracted");
    Snap a = snap();
    void* p = malloc(64);
    HeapFree(GetProcessHeap(), 0, p);
    Snap b = snap();
    CHECK_EQ(b.untracked - a.untracked, 1);
    CHECK_EQ(b.live - a.live, 0);
}

static void test_table_growth() {
    SECTION("the side table grows and shrinks back through 300k small blocks");
    HANDLE h = GetProcessHeap();
    Snap a = snap();
    std::vector<void*> v;
    for (int i = 0; i < 300000; i++) v.push_back(HeapAlloc(h, 0, 24 + (i & 63)));
    Snap b = snap();
    CHECK_EQ(b.count - a.count, 300000);
    CHECK(b.entries - a.entries == 300000);
    for (size_t i = 0; i < v.size(); i += 2) HeapFree(h, 0, v[i]);
    for (size_t i = 1; i < v.size(); i += 2) HeapFree(h, 0, v[i]);
    Snap c = snap();
    CHECK_EQ(c.live - a.live, 0);
    CHECK_EQ(c.entries, a.entries);
}

static volatile int g_sink;

__attribute__((noinline)) static void* via_wrapper() {
    void* p = HeapAlloc(GetProcessHeap(), 0, 5000);
    g_sink = 1;
    return p;
}
__attribute__((noinline)) static void* caller_a() {
    void* p = via_wrapper();
    g_sink = 2;
    return p;
}
__attribute__((noinline)) static void* caller_b() {
    void* p = via_wrapper();
    g_sink = 3;
    return p;
}

static void test_outer_caller() {
    SECTION("the caller of a shared wrapper splits its allocations into buckets (x86_64 code only)");
#if defined(__x86_64__)
    unsigned long size = 0;
    auto* text = getsegmentdata((const struct mach_header_64*)_dyld_get_image_header(0), "__TEXT", &size);
    CHECK(text != nullptr);
    gta6rt_module_desc d = {};
    d.name = "census_test.exe";
    d.kind = GTA6RT_MODULE_GUEST_IMAGE;
    d.base = (gta6rt_gva)(uintptr_t)text;
    d.size = size;
    gta6rt_module* m = nullptr;
    CHECK_EQ(gta6rt_module_register(&d, &m), GTA6RT_OK);
    sleep(2);
    Snap a = snap();
    void* p1 = caller_a();
    Snap b = snap();
    void* p2 = caller_b();
    Snap c = snap();
    void* p3 = caller_a();
    Snap e = snap();
    CHECK_EQ(b.buckets - a.buckets, 1);
    CHECK_EQ(c.buckets - b.buckets, 1);
    CHECK_EQ(e.buckets - c.buckets, 0);
    HeapFree(GetProcessHeap(), 0, p1);
    HeapFree(GetProcessHeap(), 0, p2);
    HeapFree(GetProcessHeap(), 0, p3);
    gta6rt_module_unregister(m);
#endif
}

static void* worker(void* arg) {
    HANDLE h = GetProcessHeap();
    std::vector<void*> mine;
    uint32_t x = (uint32_t)(uintptr_t)arg * 2654435761u + 1;
    for (int i = 0; i < 200000; i++) {
        x = x * 1664525u + 1013904223u;
        if ((x >> 16) % 3 != 0 || mine.empty()) {
            mine.push_back(HeapAlloc(h, 0, 1 + ((x >> 8) & 2047)));
        } else {
            size_t k = (x >> 4) % mine.size();
            HeapFree(h, 0, mine[k]);
            mine[k] = mine.back();
            mine.pop_back();
        }
    }
    for (void* p : mine) HeapFree(h, 0, p);
    return nullptr;
}

static void test_threads() {
    SECTION("8 threads allocating and freeing leave nothing live");
    Snap a = snap();
    pthread_t t[8];
    for (uintptr_t i = 0; i < 8; i++) pthread_create(&t[i], nullptr, worker, (void*)(i + 1));
    for (auto& th : t) pthread_join(th, nullptr);
    Snap b = snap();
    CHECK_EQ(b.live - a.live, 0);
    CHECK_EQ(b.count - a.count, 0);
    CHECK_EQ(b.entries, a.entries);
}

int main() {
    setenv("GTA6RT_OS_HEAP_CENSUS", "1", 1);
    setenv("GTA6RT_OS_HEAP_CENSUS_SAMPLE", "1", 1);
    setenv("GTA6RT_OS_HEAP_CENSUS_S", "1", 1);
    test_exact_tracking();
    test_untracked_free();
    test_table_growth();
    test_threads();
    test_outer_caller();
    sleep(2);
    return t_finish("os_test_heapcensus");
}
