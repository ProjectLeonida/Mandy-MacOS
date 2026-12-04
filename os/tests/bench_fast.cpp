#include <gta6rt/os.h>

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sched.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <windows.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

double g_scale = 1.0;
std::atomic<uint64_t> g_sink{0};
std::string g_tmp;

uint64_t now_ns() {
    static mach_timebase_info_data_t tb = [] {
        mach_timebase_info_data_t t;
        mach_timebase_info(&t);
        return t;
    }();
    const uint64_t t = mach_absolute_time();
    if (tb.numer == tb.denom) return t;
    return t / tb.denom * tb.numer + t % tb.denom * tb.numer / tb.denom;
}

uint64_t process_cpu_ns() {
    task_thread_times_info_data_t live;
    mach_msg_type_number_t cnt = TASK_THREAD_TIMES_INFO_COUNT;
    uint64_t ns = 0;
    if (task_info(mach_task_self(), TASK_THREAD_TIMES_INFO, (task_info_t)&live, &cnt) == KERN_SUCCESS)
        ns += ((uint64_t)live.user_time.seconds + (uint64_t)live.system_time.seconds) * 1000000000ull +
              ((uint64_t)live.user_time.microseconds + (uint64_t)live.system_time.microseconds) * 1000ull;
    task_basic_info_64_data_t dead;
    cnt = TASK_BASIC_INFO_64_COUNT;
    if (task_info(mach_task_self(), TASK_BASIC_INFO_64, (task_info_t)&dead, &cnt) == KERN_SUCCESS)
        ns += ((uint64_t)dead.user_time.seconds + (uint64_t)dead.system_time.seconds) * 1000000000ull +
              ((uint64_t)dead.user_time.microseconds + (uint64_t)dead.system_time.microseconds) * 1000ull;
    return ns;
}

inline uint64_t churn(uint64_t x, int n) {
    for (int i = 0; i < n; i++) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
    }
    return x;
}

int ncpu() {
    int n = 0;
    size_t len = sizeof n;
    sysctlbyname("hw.ncpu", &n, &len, nullptr, 0);
    return n > 0 ? n : 4;
}

uint64_t scaled(uint64_t n) { return std::max<uint64_t>(16, (uint64_t)((double)n * g_scale)); }

void out(const std::string& name, double v, const char* unit) {
    printf("%-46s %14.1f %s\n", name.c_str(), v, unit);
    fflush(stdout);
}

struct Dist {
    std::vector<uint64_t> v;
    void add(uint64_t x) { v.push_back(x); }
    void report(const std::string& name, const char* unit, double div) {
        if (v.empty()) return;
        std::sort(v.begin(), v.end());
        out(name + ".p50", (double)v[v.size() / 2] / div, unit);
        out(name + ".p99", (double)v[std::min(v.size() - 1, v.size() * 99 / 100)] / div, unit);
        out(name + ".max", (double)v.back() / div, unit);
    }
};

template <class F> void micro(const std::string& name, uint64_t iters, F&& fn) {
    iters = scaled(iters);
    double r[5];
    for (double& x : r) {
        const uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < iters; i++) fn();
        x = (double)(now_ns() - t0) / (double)iters;
    }
    std::sort(r, r + 5);
    printf("%-46s %14.1f ns  med %.1f\n", name.c_str(), r[0], r[2]);
    fflush(stdout);
}

struct Job {
    std::function<void(int)> fn;
    int idx;
};

DWORD WINAPI job_main(LPVOID p) {
    Job* j = (Job*)p;
    j->fn(j->idx);
    delete j;
    return 0;
}

std::vector<HANDLE> launch(int n, std::function<void(int)> fn) {
    std::vector<HANDLE> hs;
    for (int i = 0; i < n; i++) hs.push_back(CreateThread(nullptr, 0, job_main, new Job{fn, i}, 0, nullptr));
    return hs;
}

void join(std::vector<HANDLE>& hs) {
    for (HANDLE h : hs) {
        WaitForSingleObject(h, INFINITE);
        CloseHandle(h);
    }
    hs.clear();
}

std::atomic<uint64_t> g_ran{0};
HANDLE g_pong;

void WINAPI count_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_WORK) { g_ran.fetch_add(1, std::memory_order_relaxed); }

void WINAPI job_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_WORK) {
    g_sink.fetch_add(churn(88172645463325252ull, 2500), std::memory_order_relaxed);
}

void WINAPI pong_cb(PTP_CALLBACK_INSTANCE, PVOID) { SetEvent(g_pong); }

void bench_pool() {
    PTP_WORK w = CreateThreadpoolWork(count_cb, nullptr, nullptr);
    for (int i = 0; i < 2000; i++) SubmitThreadpoolWork(w);
    WaitForThreadpoolWorkCallbacks(w, FALSE);

    const uint64_t burst = scaled(20000);
    double best = 1e18, submit = 1e18;
    for (int round = 0; round < 5; round++) {
        const uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < burst; i++) SubmitThreadpoolWork(w);
        const uint64_t t1 = now_ns();
        WaitForThreadpoolWorkCallbacks(w, FALSE);
        const uint64_t t2 = now_ns();
        submit = std::min(submit, (double)(t1 - t0) / (double)burst);
        best = std::min(best, (double)(t2 - t0) / (double)burst);
    }
    out("pool.burst.submit", submit, "ns/item");
    out("pool.burst.submit+run", best, "ns/item");

    best = 1e18;
    for (int round = 0; round < 3; round++) {
        const uint64_t t0 = now_ns();
        auto hs = launch(4, [&](int) {
            for (uint64_t i = 0; i < burst; i++) SubmitThreadpoolWork(w);
        });
        join(hs);
        WaitForThreadpoolWorkCallbacks(w, FALSE);
        best = std::min(best, (double)(now_ns() - t0) / (double)(burst * 4));
    }
    out("pool.burst.4submitters", best, "ns/item");
    CloseThreadpoolWork(w);

    g_pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    Dist trip;
    const uint64_t trips = scaled(4000);
    for (uint64_t i = 0; i < trips; i++) {
        if ((i & 3) == 0) usleep(150);
        const uint64_t t0 = now_ns();
        TrySubmitThreadpoolCallback(pong_cb, nullptr, nullptr);
        WaitForSingleObject(g_pong, INFINITE);
        trip.add(now_ns() - t0);
    }
    trip.report("pool.roundtrip", "us", 1000.0);
    CloseHandle(g_pong);

    PTP_WORK job = CreateThreadpoolWork(job_cb, nullptr, nullptr);
    Dist frame;
    const uint64_t frames = scaled(300);
    const uint64_t c0 = process_cpu_ns();
    for (uint64_t f = 0; f < frames; f++) {
        const uint64_t t0 = now_ns();
        for (int i = 0; i < 64; i++) SubmitThreadpoolWork(job);
        WaitForThreadpoolWorkCallbacks(job, FALSE);
        frame.add(now_ns() - t0);
        usleep(2000);
    }
    frame.report("pool.frame64", "us", 1000.0);
    out("pool.frame64.cpu", (double)(process_cpu_ns() - c0) / (double)frames / 1000.0, "us/frame");
    CloseThreadpoolWork(job);
}

void bench_file() {
    const size_t kSize = 32u << 20;
    const std::string host = g_tmp + "/root/c/bench.bin";
    {
        std::vector<unsigned char> buf(1 << 20);
        for (size_t i = 0; i < buf.size(); i++) buf[i] = (unsigned char)(i * 131 >> 3);
        FILE* f = fopen(host.c_str(), "wb");
        if (!f) {
            printf("file: cannot create %s\n", host.c_str());
            return;
        }
        for (size_t done = 0; done < kSize; done += buf.size()) fwrite(buf.data(), 1, buf.size(), f);
        fclose(f);
    }
    HANDLE h = CreateFileW(u"C:\\bench.bin", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    std::vector<unsigned char> buf(1 << 16);
    for (size_t chunk : {64u, 512u, 4096u, 16384u}) {
        double best = 1e18;
        for (int round = 0; round < 3; round++) {
            LARGE_INTEGER zero = {};
            SetFilePointerEx(h, zero, nullptr, FILE_BEGIN);
            const size_t span = std::min<size_t>(kSize, chunk * (size_t)scaled(200000));
            uint64_t calls = 0, sum = 0;
            const uint64_t t0 = now_ns();
            for (size_t done = 0; done < span; done += chunk) {
                DWORD got = 0;
                ReadFile(h, buf.data(), (DWORD)chunk, &got, nullptr);
                sum += buf[0];
                calls++;
            }
            best = std::min(best, (double)(now_ns() - t0) / (double)calls);
            g_sink += sum;
        }
        char name[64];
        snprintf(name, sizeof name, "file.seq.read%zu", chunk);
        out(name, best, "ns/call");
    }
    uint64_t x = 88172645463325252ull;
    micro("file.seek+read256.random", 100000, [&] {
        x = churn(x, 1);
        LARGE_INTEGER to;
        to.QuadPart = (LONGLONG)(x % (kSize - 4096));
        SetFilePointerEx(h, to, nullptr, FILE_BEGIN);
        DWORD got = 0;
        ReadFile(h, buf.data(), 256, &got, nullptr);
    });
    micro("file.seek+read256.hot1m", 200000, [&] {
        x = churn(x, 1);
        LARGE_INTEGER to;
        to.QuadPart = (LONGLONG)(x % ((1u << 20) - 4096));
        SetFilePointerEx(h, to, nullptr, FILE_BEGIN);
        DWORD got = 0;
        ReadFile(h, buf.data(), 256, &got, nullptr);
    });
    micro("file.GetFileSizeEx", 300000, [&] {
        LARGE_INTEGER s;
        GetFileSizeEx(h, &s);
        g_sink.fetch_add((uint64_t)s.QuadPart, std::memory_order_relaxed);
    });
    micro("file.SetFilePointerEx.end", 300000, [&] {
        LARGE_INTEGER to = {}, at;
        SetFilePointerEx(h, to, &at, FILE_END);
    });
    CloseHandle(h);

    HANDLE o = CreateFileW(u"C:\\bench.bin", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OVERLAPPED,
                           nullptr);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    uint64_t pos = 0;
    micro("file.overlapped.seq.read512", 50000, [&] {
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)pos;
        ov.hEvent = ev;
        DWORD got = 0;
        if (!ReadFile(o, buf.data(), 512, nullptr, &ov)) GetOverlappedResult(o, &ov, &got, TRUE);
        pos = (pos + 512) % (kSize - 512);
    });
    CloseHandle(ev);
    CloseHandle(o);
    unlink(host.c_str());
}

void bench_vm() {
    const size_t kRegion = 16u << 20;
    char* base = (char*)VirtualAlloc(nullptr, kRegion, MEM_RESERVE, PAGE_NOACCESS);
    for (size_t len : {(size_t)16 << 10, (size_t)64 << 10, (size_t)256 << 10}) {
        uint64_t slot = 0;
        char name[64];
        snprintf(name, sizeof name, "vm.commit+touch+decommit.%zuk", len >> 10);
        micro(name, 4000, [&] {
            char* p = base + (slot++ % 8) * (1u << 20);
            VirtualAlloc(p, len, MEM_COMMIT, PAGE_READWRITE);
            for (size_t i = 0; i < len; i += 4096) p[i] = 1;
            VirtualFree(p, len, MEM_DECOMMIT);
        });
    }
    char* held = (char*)VirtualAlloc(base, 64u << 10, MEM_COMMIT, PAGE_READWRITE);
    micro("vm.commit.already-committed.64k", 100000, [&] { VirtualAlloc(held, 64u << 10, MEM_COMMIT, PAGE_READWRITE); });
    micro("vm.protect.unchanged.64k", 100000, [&] {
        DWORD old;
        VirtualProtect(held, 64u << 10, PAGE_READWRITE, &old);
    });
    micro("vm.protect.toggle.64k", 20000, [&] {
        DWORD old;
        VirtualProtect(held, 64u << 10, PAGE_READONLY, &old);
        VirtualProtect(held, 64u << 10, PAGE_READWRITE, &old);
    });
    std::atomic<bool> go{false};
    const uint64_t cycles = scaled(3000);
    auto hs = launch(4, [&](int idx) {
        char* mine = (char*)VirtualAlloc(nullptr, 4u << 20, MEM_RESERVE, PAGE_NOACCESS);
        while (!go.load()) usleep(200);
        for (uint64_t i = 0; i < cycles; i++) {
            char* p = mine + ((i + (uint64_t)idx) % 8) * (256u << 10);
            VirtualAlloc(p, 64u << 10, MEM_COMMIT, PAGE_READWRITE);
            for (size_t k = 0; k < (64u << 10); k += 4096) p[k] = 1;
            VirtualFree(p, 64u << 10, MEM_DECOMMIT);
        }
        VirtualFree(mine, 0, MEM_RELEASE);
    });
    usleep(20000);
    const uint64_t t0 = now_ns();
    go = true;
    join(hs);
    out("vm.commit+touch+decommit.64k.4threads", (double)(now_ns() - t0) / (double)cycles, "ns/cycle");
    VirtualFree(base, 0, MEM_RELEASE);
}

void bench_heap() {
    HANDLE heap = GetProcessHeap();
    for (size_t n : {(size_t)24, (size_t)200, (size_t)1000, (size_t)4000}) {
        char name[64];
        snprintf(name, sizeof name, "heap.alloc+free.%zu", n);
        micro(name, 2000000, [&] {
            void* p = HeapAlloc(heap, 0, n);
            *(volatile char*)p = 1;
            HeapFree(heap, 0, p);
        });
    }
    micro("heap.zero-alloc+free.200", 2000000, [&] {
        void* p = HeapAlloc(heap, HEAP_ZERO_MEMORY, 200);
        *(volatile char*)p = 1;
        HeapFree(heap, 0, p);
    });
    void* batch[16];
    micro("heap.batch16.alloc+free.64", 200000, [&] {
        for (void*& p : batch) p = HeapAlloc(heap, 0, 64);
        for (void* p : batch) HeapFree(heap, 0, p);
    });
    std::atomic<bool> go{false}, stop{false};
    std::atomic<uint64_t> total{0};
    auto hs = launch(6, [&](int) {
        while (!go.load()) usleep(200);
        uint64_t n = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            void* p = HeapAlloc(heap, 0, 48 + (n & 255));
            *(volatile char*)p = 1;
            HeapFree(heap, 0, p);
            n++;
        }
        total += n;
    });
    usleep(20000);
    const uint64_t t0 = now_ns();
    go = true;
    usleep((useconds_t)(300000 * g_scale));
    stop = true;
    const uint64_t t1 = now_ns();
    join(hs);
    out("heap.alloc+free.6threads", (double)(t1 - t0) * 6.0 / (double)std::max<uint64_t>(1, total.load()), "ns/op per thread");
}

void bench_module() {
    gta6rt_module* mods[24];
    char names[24][24];
    for (int i = 0; i < 24; i++) {
        snprintf(names[i], sizeof names[i], "bench_mod_%d.dll", i);
        gta6rt_module_desc d = {names[i], nullptr, GTA6RT_MODULE_HOST_SHIM, 0x60000000ull + (uint64_t)i * 0x100000, 0x80000,
                                nullptr, nullptr};
        gta6rt_module_register(&d, &mods[i]);
    }
    uint64_t x = 88172645463325252ull;
    micro("module.find_by_address", 2000000, [&] {
        x = churn(x, 1);
        g_sink.fetch_add((uintptr_t)gta6rt_module_find_by_address(0x60000000ull + (x % 24) * 0x100000 + 0x40),
                         std::memory_order_relaxed);
    });
    std::atomic<bool> go{false}, stop{false};
    std::atomic<uint64_t> total{0};
    auto hs = launch(6, [&](int idx) {
        while (!go.load()) usleep(200);
        uint64_t n = 0, y = 88172645463325252ull + (uint64_t)idx;
        uintptr_t acc = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            y = churn(y, 1);
            acc += (uintptr_t)gta6rt_module_find_by_address(0x60000000ull + (y % 24) * 0x100000 + 0x40);
            n++;
        }
        total += n;
        g_sink += acc;
    });
    usleep(20000);
    const uint64_t t0 = now_ns();
    go = true;
    usleep((useconds_t)(300000 * g_scale));
    stop = true;
    const uint64_t t1 = now_ns();
    join(hs);
    out("module.find_by_address.6threads", (double)(t1 - t0) * 6.0 / (double)std::max<uint64_t>(1, total.load()),
        "ns/op per thread");
    for (gta6rt_module* m : mods) gta6rt_module_unregister(m);
}

void bench_qos() {
    std::atomic<bool> stop{false};
    const int hogs = ncpu() + 2;
    auto hs = launch(hogs, [&](int) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
        Sleep(1);
        uint64_t x = 88172645463325252ull;
        while (!stop.load(std::memory_order_relaxed)) x = churn(x, 64);
        g_sink += x;
    });
    usleep(50000);
    HANDLE ping = CreateEventW(nullptr, FALSE, FALSE, nullptr), pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    std::atomic<bool> done{false};
    std::atomic<uint64_t> sent{0};
    auto echo = launch(1, [&](int) {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
        for (;;) {
            WaitForSingleObject(ping, INFINITE);
            if (done.load()) break;
            SetEvent(pong);
        }
    });
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_TIME_CRITICAL);
    Dist late, trip;
    const uint64_t samples = scaled(300);
    for (uint64_t i = 0; i < samples; i++) {
        const uint64_t t0 = now_ns();
        Sleep(1);
        const uint64_t t1 = now_ns();
        late.add(t1 - t0 > 1000000 ? t1 - t0 - 1000000 : 0);
        SetEvent(ping);
        WaitForSingleObject(pong, INFINITE);
        trip.add(now_ns() - t1);
    }
    SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_NORMAL);
    done = true;
    SetEvent(ping);
    join(echo);
    stop = true;
    join(hs);
    char name[64];
    snprintf(name, sizeof name, "qos.sleep1ms.late.%dhogs", hogs);
    late.report(name, "us", 1000.0);
    snprintf(name, sizeof name, "qos.event.roundtrip.%dhogs", hogs);
    trip.report(name, "us", 1000.0);
    CloseHandle(ping);
    CloseHandle(pong);
}

struct Handoff {
    HANDLE ping = nullptr, pong = nullptr;
    HANDLE sem = nullptr;
    std::atomic<bool> done{false};
};

void bench_handoff() {
    for (int work_us : {0, 5, 50}) {
        Handoff h;
        h.ping = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        h.pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        const int spins = work_us * 60;
        auto echo = launch(1, [&](int) {
            uint64_t x = 88172645463325252ull;
            for (;;) {
                WaitForSingleObject(h.ping, INFINITE);
                if (h.done.load()) break;
                x = churn(x, spins);
                SetEvent(h.pong);
            }
            g_sink += x;
        });
        const uint64_t rounds = scaled(20000);
        const uint64_t c0 = process_cpu_ns(), t0 = now_ns();
        for (uint64_t i = 0; i < rounds; i++) {
            SetEvent(h.ping);
            WaitForSingleObject(h.pong, INFINITE);
        }
        const uint64_t t1 = now_ns(), c1 = process_cpu_ns();
        h.done = true;
        SetEvent(h.ping);
        join(echo);
        char name[64];
        snprintf(name, sizeof name, "handoff.event.work%dus", work_us);
        out(std::string(name) + ".wall", (double)(t1 - t0) / (double)rounds, "ns/round");
        out(std::string(name) + ".cpu", (double)(c1 - c0) / (double)rounds, "ns/round");
        CloseHandle(h.ping);
        CloseHandle(h.pong);
    }
    Handoff s;
    s.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    std::atomic<uint64_t> taken{0};
    const uint64_t tokens = scaled(40000);
    auto workers = launch(4, [&](int) {
        for (;;) {
            WaitForSingleObject(s.sem, INFINITE);
            if (s.done.load()) break;
            g_sink.fetch_add(churn(88172645463325252ull, 200), std::memory_order_relaxed);
            taken++;
        }
    });
    const uint64_t c0 = process_cpu_ns(), t0 = now_ns();
    for (uint64_t i = 0; i < tokens; i++) {
        ReleaseSemaphore(s.sem, 1, nullptr);
        churn(i, 300);
    }
    while (taken.load() < tokens) sched_yield();
    const uint64_t t1 = now_ns(), c1 = process_cpu_ns();
    s.done = true;
    ReleaseSemaphore(s.sem, 4, nullptr);
    join(workers);
    out("handoff.sem.4workers.wall", (double)(t1 - t0) / (double)tokens, "ns/token");
    out("handoff.sem.4workers.cpu", (double)(c1 - c0) / (double)tokens, "ns/token");
    CloseHandle(s.sem);
}

struct Group {
    const char* name;
    void (*fn)();
};

const Group kGroups[] = {{"pool", bench_pool},     {"file", bench_file}, {"vm", bench_vm},           {"heap", bench_heap},
                         {"module", bench_module}, {"qos", bench_qos},   {"handoff", bench_handoff}};

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> pick;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--scale=", 8)) g_scale = atof(argv[i] + 8);
        else pick.push_back(argv[i]);
    }
    if (g_scale <= 0) g_scale = 1.0;
    char tmpl[1024];
    const char* td = getenv("TMPDIR");
    snprintf(tmpl, sizeof tmpl, "%s/gta6rt_os_bench_XXXXXX", td && *td ? td : "/tmp");
    if (!mkdtemp(tmpl)) {
        perror("mkdtemp");
        return 1;
    }
    char real[1024];
    g_tmp = realpath(tmpl, real) ? real : tmpl;
    mkdir((g_tmp + "/root").c_str(), 0755);
    mkdir((g_tmp + "/root/c").c_str(), 0755);
    gta6rt_path_set_root((g_tmp + "/root/").c_str());
#if defined(__x86_64__)
    const char* arch = "x86_64";
#else
    const char* arch = "arm64";
#endif
    printf("# os_bench_fast arch=%s ncpu=%d scale=%.2f\n", arch, ncpu(), g_scale);
    for (const Group& g : kGroups) {
        bool run = pick.empty();
        for (const char* p : pick) run = run || !strcmp(p, g.name);
        if (!run) continue;
        printf("# %s\n", g.name);
        g.fn();
    }
    const std::string cmd = "rm -rf '" + g_tmp + "'";
    if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup of %s failed\n", g_tmp.c_str());
    return 0;
}
