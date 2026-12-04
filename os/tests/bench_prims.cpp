#include <gta6rt/os.h>

#include <mach/mach.h>
#include <mach/mach_time.h>
#include <pthread.h>
#include <sched.h>
#include <sys/sysctl.h>
#include <time.h>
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

uint64_t thread_cpu_ns() {
    thread_basic_info_data_t info;
    mach_msg_type_number_t cnt = THREAD_BASIC_INFO_COUNT;
    if (thread_info(pthread_mach_thread_np(pthread_self()), THREAD_BASIC_INFO, (thread_info_t)&info, &cnt) != KERN_SUCCESS) return 0;
    return ((uint64_t)info.user_time.seconds + (uint64_t)info.system_time.seconds) * 1000000000ull +
           ((uint64_t)info.user_time.microseconds + (uint64_t)info.system_time.microseconds) * 1000ull;
}

inline void relax() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#else
    __asm__ volatile("yield");
#endif
}

void spin_us(uint64_t us) {
    const uint64_t e = now_ns() + us * 1000;
    while (now_ns() < e) relax();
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
    double r[7];
    for (double& x : r) {
        const uint64_t t0 = now_ns();
        for (uint64_t i = 0; i < iters; i++) fn();
        x = (double)(now_ns() - t0) / (double)iters;
    }
    std::sort(r, r + 7);
    printf("%-46s %14.1f ns  med %.1f\n", name.c_str(), r[0], r[3]);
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

template <class L, class U> void contended(const std::string& name, int threads, L lock, U unlock) {
    std::atomic<bool> go{false}, stop{false};
    std::atomic<uint64_t> total{0}, cpu{0};
    uint64_t shared = 0;
    auto hs = launch(threads, [&](int) {
        while (!go.load()) usleep(200);
        const uint64_t c0 = thread_cpu_ns();
        uint64_t n = 0, x = 88172645463325252ull;
        while (!stop.load(std::memory_order_relaxed)) {
            lock();
            shared++;
            x = churn(x, 4);
            unlock();
            x = churn(x, 40);
            n++;
        }
        cpu += thread_cpu_ns() - c0;
        total += n;
        g_sink += x;
    });
    usleep(20000);
    const uint64_t t0 = now_ns();
    go = true;
    usleep((useconds_t)(300000 * g_scale));
    stop = true;
    const uint64_t t1 = now_ns();
    join(hs);
    const double n = (double)std::max<uint64_t>(1, total.load());
    if (shared != total.load()) printf("%s: lost updates (%llu of %llu)\n", name.c_str(), (unsigned long long)shared, (unsigned long long)total.load());
    out(name + ".wall", (double)(t1 - t0) / n, "ns/op");
    out(name + ".cpu", (double)cpu.load() / n, "ns/op");
}

template <class L, class U> void readers(const std::string& name, int threads, L lock, U unlock) {
    std::atomic<bool> go{false}, stop{false};
    std::atomic<uint64_t> total{0}, cpu{0};
    auto hs = launch(threads, [&](int) {
        while (!go.load()) usleep(200);
        const uint64_t c0 = thread_cpu_ns();
        uint64_t n = 0, x = 88172645463325252ull;
        while (!stop.load(std::memory_order_relaxed)) {
            lock();
            x = churn(x, 4);
            unlock();
            x = churn(x, 40);
            n++;
        }
        cpu += thread_cpu_ns() - c0;
        total += n;
        g_sink += x;
    });
    usleep(20000);
    const uint64_t t0 = now_ns();
    go = true;
    usleep((useconds_t)(300000 * g_scale));
    stop = true;
    const uint64_t t1 = now_ns();
    join(hs);
    const double n = (double)std::max<uint64_t>(1, total.load());
    out(name + ".wall", (double)(t1 - t0) / n, "ns/op");
    out(name + ".cpu", (double)cpu.load() / n, "ns/op");
}

struct Wl {
    std::function<void()> prepare, wait, done, signal;
};

void wake_latency(const std::string& name, const Wl& w, int samples = 1500) {
    samples = (int)scaled((uint64_t)samples);
    std::atomic<uint64_t> t_sig{0};
    std::atomic<int> armed{0}, acks{0};
    std::atomic<bool> stop{false};
    Dist lat, cost;
    auto hs = launch(1, [&](int) {
        for (int i = 0;; i++) {
            while (armed.load() <= i) relax();
            w.wait();
            const uint64_t t = now_ns();
            if (w.done) w.done();
            if (stop.load()) break;
            lat.add(t - t_sig.load());
            acks++;
        }
    });
    for (int i = 0; i < samples; i++) {
        if (w.prepare) w.prepare();
        armed++;
        spin_us(200);
        const uint64_t t0 = now_ns();
        t_sig.store(t0);
        w.signal();
        cost.add(now_ns() - t0);
        while (acks.load() <= i) relax();
    }
    stop = true;
    if (w.prepare) w.prepare();
    armed++;
    spin_us(200);
    w.signal();
    join(hs);
    lat.report(name, "us", 1000.0);
    std::sort(cost.v.begin(), cost.v.end());
    out(name + ".signal_call.p50", (double)cost.v[cost.v.size() / 2] / 1000.0, "us");
}

double pingpong(int rounds, const std::function<void()>& a_signal, const std::function<void()>& a_wait,
                const std::function<void()>& b_wait, const std::function<void()>& b_signal) {
    rounds = (int)scaled((uint64_t)rounds);
    double best = 1e30;
    for (int rep = 0; rep < 3; rep++) {
        auto hs = launch(1, [&](int) {
            for (int i = 0; i < rounds; i++) {
                b_wait();
                b_signal();
            }
        });
        const uint64_t t0 = now_ns();
        for (int i = 0; i < rounds; i++) {
            a_signal();
            a_wait();
        }
        best = std::min(best, (double)(now_ns() - t0) / rounds);
        join(hs);
    }
    return best;
}

void herd(const std::string& name, int waiters, HANDLE h, const std::function<void()>& signal) {
    const int rounds = (int)scaled(1000);
    std::atomic<int> consumed{0}, exited{0};
    std::atomic<uint64_t> cpu{0};
    std::atomic<bool> stop{false};
    auto hs = launch(waiters, [&](int) {
        for (;;) {
            WaitForSingleObject(h, INFINITE);
            if (stop.load()) break;
            consumed++;
        }
        cpu += thread_cpu_ns();
        exited++;
    });
    usleep(20000);
    Dist lat, cost;
    for (int r = 0; r < rounds; r++) {
        spin_us(150);
        const uint64_t t0 = now_ns();
        signal();
        cost.add(now_ns() - t0);
        while (consumed.load() <= r) relax();
        lat.add(now_ns() - t0);
    }
    stop = true;
    while (exited.load() < waiters) {
        signal();
        usleep(100);
    }
    join(hs);
    lat.report(name, "us", 1000.0);
    std::sort(cost.v.begin(), cost.v.end());
    out(name + ".signal_call.p50", (double)cost.v[cost.v.size() / 2] / 1000.0, "us");
    out(name + ".waiter_cpu", (double)cpu.load() / rounds / 1000.0, "us/handoff");
}

void timed(const std::string& name, DWORD ms, const std::function<void(DWORD)>& fn) {
    const int samples = (int)scaled(std::max<uint64_t>(20, 300 / ms));
    Dist d;
    int64_t early = 0;
    for (int i = 0; i < samples; i++) {
        const uint64_t t0 = now_ns();
        fn(ms);
        const int64_t over = (int64_t)(now_ns() - t0) - (int64_t)ms * 1000000;
        if (over < 0) early++;
        d.add(over < 0 ? 0 : (uint64_t)over);
    }
    d.report(name + "." + std::to_string(ms) + "ms.late", "us", 1000.0);
    if (early) out(name + "." + std::to_string(ms) + "ms.early_count", (double)early, "samples");
}

void g_cs() {
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    micro("cs.enter_leave", 5000000, [&] {
        EnterCriticalSection(&cs);
        LeaveCriticalSection(&cs);
    });
    EnterCriticalSection(&cs);
    micro("cs.recursive", 5000000, [&] {
        EnterCriticalSection(&cs);
        LeaveCriticalSection(&cs);
    });
    LeaveCriticalSection(&cs);
    micro("cs.try_leave", 5000000, [&] {
        TryEnterCriticalSection(&cs);
        LeaveCriticalSection(&cs);
    });
    DeleteCriticalSection(&cs);
    for (int spin : {0, 4000})
        for (int n : {2, 8, 15}) {
            CRITICAL_SECTION c;
            InitializeCriticalSectionAndSpinCount(&c, (DWORD)spin);
            contended("cs.contended.spin" + std::to_string(spin) + ".t" + std::to_string(n), n,
                      [&] { EnterCriticalSection(&c); }, [&] { LeaveCriticalSection(&c); });
            DeleteCriticalSection(&c);
        }
}

void g_srw() {
    SRWLOCK l = SRWLOCK_INIT;
    micro("srw.excl", 5000000, [&] {
        AcquireSRWLockExclusive(&l);
        ReleaseSRWLockExclusive(&l);
    });
    micro("srw.shared", 5000000, [&] {
        AcquireSRWLockShared(&l);
        ReleaseSRWLockShared(&l);
    });
    micro("srw.try_excl", 5000000, [&] {
        TryAcquireSRWLockExclusive(&l);
        ReleaseSRWLockExclusive(&l);
    });
    for (int n : {2, 8, 15}) {
        SRWLOCK c = SRWLOCK_INIT;
        contended("srw.excl.contended.t" + std::to_string(n), n, [&] { AcquireSRWLockExclusive(&c); },
                  [&] { ReleaseSRWLockExclusive(&c); });
    }
    for (int n : {2, 8, 15}) {
        SRWLOCK c = SRWLOCK_INIT;
        readers("srw.shared.readers.t" + std::to_string(n), n, [&] { AcquireSRWLockShared(&c); },
                [&] { ReleaseSRWLockShared(&c); });
    }
    for (int n : {8, 15}) {
        SRWLOCK c = SRWLOCK_INIT;
        std::atomic<bool> go{false}, stop{false};
        std::atomic<uint64_t> total{0}, cpu{0};
        uint64_t shared = 0, writes = 0;
        auto hs = launch(n, [&](int) {
            while (!go.load()) usleep(200);
            const uint64_t c0 = thread_cpu_ns();
            uint64_t k = 0, x = 88172645463325252ull, w = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                if ((k & 15) == 0) {
                    AcquireSRWLockExclusive(&c);
                    shared++;
                    ReleaseSRWLockExclusive(&c);
                    w++;
                } else {
                    AcquireSRWLockShared(&c);
                    x += shared;
                    ReleaseSRWLockShared(&c);
                }
                x = churn(x, 40);
                k++;
            }
            cpu += thread_cpu_ns() - c0;
            total += k;
            AcquireSRWLockExclusive(&c);
            writes += w;
            ReleaseSRWLockExclusive(&c);
            g_sink += x;
        });
        usleep(20000);
        const uint64_t t0 = now_ns();
        go = true;
        usleep((useconds_t)(300000 * g_scale));
        stop = true;
        const uint64_t t1 = now_ns();
        join(hs);
        const std::string name = "srw.mixed_1w15r.t" + std::to_string(n);
        if (shared != writes) printf("%s: lost updates\n", name.c_str());
        const double k = (double)std::max<uint64_t>(1, total.load());
        out(name + ".wall", (double)(t1 - t0) / k, "ns/op");
        out(name + ".cpu", (double)cpu.load() / k, "ns/op");
    }
}

void g_event() {
    HANDLE m = CreateEventW(nullptr, TRUE, TRUE, nullptr);
    HANDLE a = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    micro("event.set.already_set", 5000000, [&] { SetEvent(m); });
    micro("event.set_reset", 3000000, [&] {
        SetEvent(m);
        ResetEvent(m);
    });
    micro("event.set_wait0.auto", 3000000, [&] {
        SetEvent(a);
        WaitForSingleObject(a, 0);
    });
    HANDLE ping = CreateEventW(nullptr, FALSE, FALSE, nullptr), pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    out("event.pingpong.roundtrip",
        pingpong(
            20000, [&] { SetEvent(ping); }, [&] { WaitForSingleObject(pong, INFINITE); },
            [&] { WaitForSingleObject(ping, INFINITE); }, [&] { SetEvent(pong); }),
        "ns");
    for (HANDLE h : {m, a, ping, pong}) CloseHandle(h);
}

void g_sem() {
    HANDLE s = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    micro("sem.release_wait0", 3000000, [&] {
        ReleaseSemaphore(s, 1, nullptr);
        WaitForSingleObject(s, 0);
    });
    HANDLE ping = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr), pong = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    out("sem.pingpong.roundtrip",
        pingpong(
            20000, [&] { ReleaseSemaphore(ping, 1, nullptr); }, [&] { WaitForSingleObject(pong, INFINITE); },
            [&] { WaitForSingleObject(ping, INFINITE); }, [&] { ReleaseSemaphore(pong, 1, nullptr); }),
        "ns");
    for (int nc : {1, 4, 12}) {
        const int total = (int)scaled(200000);
        std::atomic<int> consumed{0};
        std::atomic<uint64_t> cpu{0};
        std::atomic<bool> stop{false};
        auto hs = launch(nc, [&](int) {
            for (;;) {
                WaitForSingleObject(s, INFINITE);
                if (stop.load()) break;
                consumed++;
            }
            cpu += thread_cpu_ns();
        });
        usleep(20000);
        const uint64_t c0 = thread_cpu_ns(), t0 = now_ns();
        for (int i = 0; i < total; i++) ReleaseSemaphore(s, 1, nullptr);
        while (consumed.load() < total) relax();
        const uint64_t t1 = now_ns(), c1 = thread_cpu_ns();
        stop = true;
        ReleaseSemaphore(s, nc, nullptr);
        join(hs);
        const std::string name = "sem.flood.consumers" + std::to_string(nc);
        out(name + ".wall", (double)(t1 - t0) / total, "ns/token");
        out(name + ".cpu", (double)(cpu.load() + c1 - c0) / total, "ns/token");
    }
    for (HANDLE h : {s, ping, pong}) CloseHandle(h);
}

void g_wait() {
    HANDLE set = CreateEventW(nullptr, TRUE, TRUE, nullptr), unset = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE mx = CreateMutexW(nullptr, FALSE, nullptr);
    micro("wfso.signaled.0", 5000000, [&] { WaitForSingleObject(set, 0); });
    micro("wfso.signaled.infinite", 5000000, [&] { WaitForSingleObject(set, INFINITE); });
    micro("wfso.unsignaled.0", 5000000, [&] { WaitForSingleObject(unset, 0); });
    micro("wfso.mutex.acquire_release", 3000000, [&] {
        WaitForSingleObject(mx, INFINITE);
        ReleaseMutex(mx);
    });
    std::atomic<bool> stop{false};
    auto hs = launch(1, [&](int) {
        while (!stop.load()) usleep(1000);
    });
    micro("wfso.thread.running.0", 3000000, [&] { WaitForSingleObject(hs[0], 0); });
    stop = true;
    join(hs);
    for (HANDLE h : {set, unset, mx}) CloseHandle(h);
}

void g_wfmo() {
    for (int n : {2, 4, 8, 16}) {
        std::vector<HANDLE> hs;
        for (int i = 0; i < n; i++) hs.push_back(CreateEventW(nullptr, TRUE, FALSE, nullptr));
        const std::string sn = std::to_string(n);
        micro("wfmo.any.none.0.n" + sn, 2000000, [&] { WaitForMultipleObjects((DWORD)n, hs.data(), FALSE, 0); });
        SetEvent(hs[n - 1]);
        micro("wfmo.any.last_set.n" + sn, 2000000, [&] { WaitForMultipleObjects((DWORD)n, hs.data(), FALSE, INFINITE); });
        for (HANDLE h : hs) SetEvent(h);
        micro("wfmo.all.set.n" + sn, 2000000, [&] { WaitForMultipleObjects((DWORD)n, hs.data(), TRUE, INFINITE); });
        ResetEvent(hs[n - 1]);
        micro("wfmo.all.one_unset.0.n" + sn, 2000000, [&] { WaitForMultipleObjects((DWORD)n, hs.data(), TRUE, 0); });
        HANDLE ping = CreateEventW(nullptr, FALSE, FALSE, nullptr), pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        for (HANDLE h : hs) ResetEvent(h);
        std::vector<HANDLE> any = hs;
        any[n - 1] = ping;
        out("wfmo.any.block.roundtrip.n" + sn,
            pingpong(
                10000, [&] { SetEvent(ping); }, [&] { WaitForSingleObject(pong, INFINITE); },
                [&] { WaitForMultipleObjects((DWORD)n, any.data(), FALSE, INFINITE); }, [&] { SetEvent(pong); }),
            "ns");
        for (int i = 0; i + 1 < n; i++) SetEvent(hs[i]);
        out("wfmo.all.block.roundtrip.n" + sn,
            pingpong(
                10000, [&] { SetEvent(ping); }, [&] { WaitForSingleObject(pong, INFINITE); },
                [&] { WaitForMultipleObjects((DWORD)n, any.data(), TRUE, INFINITE); }, [&] { SetEvent(pong); }),
            "ns");
        for (HANDLE h : hs) CloseHandle(h);
        CloseHandle(ping);
        CloseHandle(pong);
    }
}

double compute_rate(int threads, int ms) {
    std::atomic<bool> go{false}, stop{false};
    std::atomic<uint64_t> total{0};
    auto hs = launch(threads, [&](int) {
        while (!go.load()) usleep(200);
        uint64_t n = 0, x = 88172645463325252ull;
        while (!stop.load(std::memory_order_relaxed)) {
            x = churn(x, 256);
            n++;
        }
        total += n;
        g_sink += x;
    });
    usleep(10000);
    go = true;
    usleep((useconds_t)ms * 1000);
    stop = true;
    join(hs);
    return (double)total.load();
}

void storm(const std::string& name, void (*yield_fn)()) {
    const int nc = std::min(ncpu(), 7), ms = (int)(300 * g_scale) + 20;
    const double alone = compute_rate(nc, ms);
    std::atomic<bool> stop{false};
    std::atomic<uint64_t> calls{0}, cpu{0};
    const uint64_t t0 = now_ns();
    auto ys = launch(8, [&](int) {
        uint64_t n = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            yield_fn();
            n++;
        }
        calls += n;
        cpu += thread_cpu_ns();
    });
    const double with = compute_rate(nc, ms);
    stop = true;
    join(ys);
    const double wall = (double)(now_ns() - t0);
    out(name + ".storm8.vs_compute.calls_per_s", (double)calls.load() / (wall / 1e9), "calls/s");
    out(name + ".storm8.vs_compute.yielder_cores", (double)cpu.load() / wall, "cores");
    out(name + ".storm8.vs_compute.compute_kept", 100.0 * with / alone, "%");
    stop = false;
    calls = 0;
    cpu = 0;
    const uint64_t t1 = now_ns();
    ys = launch(8, [&](int) {
        uint64_t n = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            yield_fn();
            n++;
        }
        calls += n;
        cpu += thread_cpu_ns();
    });
    usleep((useconds_t)ms * 1000);
    stop = true;
    join(ys);
    const double wall2 = (double)(now_ns() - t1);
    out(name + ".storm8.idle.calls_per_s", (double)calls.load() / (wall2 / 1e9), "calls/s");
    out(name + ".storm8.idle.yielder_cores", (double)cpu.load() / wall2, "cores");
}

void yield_loaded(const std::string& name, void (*yield_fn)()) {
    const int nc = std::min(ncpu(), 15);
    std::atomic<bool> stop{false};
    auto hs = launch(nc, [&](int) {
        uint64_t x = 88172645463325252ull;
        while (!stop.load(std::memory_order_relaxed)) x = churn(x, 256);
        g_sink += x;
    });
    usleep(20000);
    Dist d;
    const uint64_t end = now_ns() + (uint64_t)(500000000 * g_scale);
    while (now_ns() < end && d.v.size() < 5000) {
        const uint64_t t0 = now_ns();
        yield_fn();
        d.add(now_ns() - t0);
    }
    stop = true;
    join(hs);
    d.report(name + ".all_cores_busy", "us", 1000.0);
}

void g_sleep() {
    micro("sleep0", 1000000, [] { Sleep(0); });
    micro("switchtothread", 1000000, [] { SwitchToThread(); });
    micro("thread_yield", 1000000, [] { gta6rt_thread_yield(); });
    micro("sleepex0", 1000000, [] { SleepEx(0, FALSE); });
    yield_loaded("sleep0", [] { Sleep(0); });
    yield_loaded("switchtothread", [] { SwitchToThread(); });
    storm("sleep0", [] { Sleep(0); });
    storm("switchtothread", [] { SwitchToThread(); });
}

void g_timeout() {
    HANDLE unset = CreateEventW(nullptr, TRUE, FALSE, nullptr), unset2 = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE two[2] = {unset, unset2};
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
    SRWLOCK srw = SRWLOCK_INIT;
    static volatile uint32_t word;
    for (DWORD ms : {1u, 2u, 5u, 10u, 16u}) timed("timeout.sleep", ms, [](DWORD t) { Sleep(t); });
    for (DWORD ms : {1u, 2u, 5u, 10u, 16u}) timed("timeout.sleep_ns", ms, [](DWORD t) { gta6rt_sleep_ns((uint64_t)t * 1000000); });
    for (DWORD ms : {1u, 2u, 5u, 10u, 16u}) timed("timeout.wfso", ms, [&](DWORD t) { WaitForSingleObject(unset, t); });
    for (DWORD ms : {1u, 5u, 16u}) timed("timeout.wfmo2", ms, [&](DWORD t) { WaitForMultipleObjects(2, two, FALSE, t); });
    for (DWORD ms : {1u, 5u, 16u}) timed("timeout.sleepex_alertable", ms, [](DWORD t) { SleepEx(t, TRUE); });
    for (DWORD ms : {1u, 5u, 16u})
        timed("timeout.cv_cs", ms, [&](DWORD t) {
            EnterCriticalSection(&cs);
            SleepConditionVariableCS(&cv, &cs, t);
            LeaveCriticalSection(&cs);
        });
    for (DWORD ms : {1u, 5u, 16u})
        timed("timeout.cv_srw", ms, [&](DWORD t) {
            AcquireSRWLockExclusive(&srw);
            SleepConditionVariableSRW(&cv, &srw, t, 0);
            ReleaseSRWLockExclusive(&srw);
        });
    for (DWORD ms : {1u, 5u, 16u})
        timed("timeout.waitonaddress", ms, [&](DWORD t) {
            uint32_t z = 0;
            WaitOnAddress(&word, &z, 4, t);
        });
    CloseHandle(unset);
    CloseHandle(unset2);
    DeleteCriticalSection(&cs);
}

void g_clock() {
    LARGE_INTEGER li;
    FILETIME ft;
    SYSTEMTIME st;
    ULONGLONG u;
    micro("clock.QueryPerformanceCounter", 5000000, [&] { QueryPerformanceCounter(&li); });
    micro("clock.QueryPerformanceFrequency", 5000000, [&] { QueryPerformanceFrequency(&li); });
    micro("clock.gta6rt_time_qpc", 5000000, [] { g_sink.store(gta6rt_time_qpc(), std::memory_order_relaxed); });
    micro("clock.gta6rt_time_monotonic_ns", 5000000, [] { g_sink.store(gta6rt_time_monotonic_ns(), std::memory_order_relaxed); });
    micro("clock.GetTickCount", 5000000, [] { g_sink.store(GetTickCount(), std::memory_order_relaxed); });
    micro("clock.GetTickCount64", 5000000, [] { g_sink.store(GetTickCount64(), std::memory_order_relaxed); });
    micro("clock.QueryUnbiasedInterruptTime", 5000000, [&] { QueryUnbiasedInterruptTime(&u); });
    micro("clock.GetSystemTimeAsFileTime", 5000000, [&] { GetSystemTimeAsFileTime(&ft); });
    micro("clock.GetSystemTimePreciseAsFileTime", 5000000, [&] { GetSystemTimePreciseAsFileTime(&ft); });
    micro("clock.gta6rt_time_filetime_utc", 5000000, [] { g_sink.store(gta6rt_time_filetime_utc(), std::memory_order_relaxed); });
    micro("clock.GetSystemTime", 2000000, [&] { GetSystemTime(&st); });
    micro("clock.GetLocalTime", 300000, [&] { GetLocalTime(&st); });
}

void g_tls() {
    const DWORD t = TlsAlloc(), f = FlsAlloc(nullptr);
    micro("tls.TlsGetValue", 10000000, [&] { g_sink.store((uint64_t)(uintptr_t)TlsGetValue(t), std::memory_order_relaxed); });
    micro("tls.TlsSetValue", 10000000, [&] { TlsSetValue(t, (void*)8); });
    micro("tls.FlsGetValue", 10000000, [&] { g_sink.store((uint64_t)(uintptr_t)FlsGetValue(f), std::memory_order_relaxed); });
    micro("tls.FlsSetValue", 10000000, [&] { FlsSetValue(f, (void*)8); });
    micro("tls.GetCurrentThreadId", 10000000, [] { g_sink.store(GetCurrentThreadId(), std::memory_order_relaxed); });
    micro("tls.GetLastError", 10000000, [] { g_sink.store(GetLastError(), std::memory_order_relaxed); });
    micro("tls.SetLastError", 10000000, [] { SetLastError(5); });
    micro("tls.gta6rt_thread_current", 10000000, [] { g_sink.store((uint64_t)(uintptr_t)gta6rt_thread_current(), std::memory_order_relaxed); });
    TlsFree(t);
    FlsFree(f);
}

void g_handle() {
    std::vector<HANDLE> fill;
    for (int i = 0; i < 5000; i++) fill.push_back(CreateEventW(nullptr, TRUE, TRUE, nullptr));
    HANDLE h = fill[2500];
    DWORD flags;
    micro("handle.gta6rt_handle_lookup", 5000000, [&] {
        g_sink.store((uint64_t)(uintptr_t)gta6rt_handle_lookup((uint64_t)(uintptr_t)h, GTA6RT_HANDLE_WAITABLE), std::memory_order_relaxed);
    });
    micro("handle.GetHandleInformation", 5000000, [&] { GetHandleInformation(h, &flags); });
    micro("handle.lookup.invalid", 5000000, [&] {
        g_sink.store((uint64_t)(uintptr_t)gta6rt_handle_lookup(0x7777770, GTA6RT_HANDLE_WAITABLE), std::memory_order_relaxed);
    });
    micro("handle.create_close.event", 300000, [&] { CloseHandle(CreateEventW(nullptr, FALSE, FALSE, nullptr)); });
    micro("handle.duplicate_close", 300000, [&] {
        HANDLE d = nullptr;
        DuplicateHandle(GetCurrentProcess(), h, GetCurrentProcess(), &d, 0, FALSE, DUPLICATE_SAME_ACCESS);
        CloseHandle(d);
    });
    for (int same : {1, 0})
        for (int n : {8}) {
            std::atomic<bool> go{false}, stop{false};
            std::atomic<uint64_t> total{0}, cpu{0};
            auto hs = launch(n, [&](int idx) {
                HANDLE mine = same ? h : fill[(size_t)(100 + idx * 16)];
                while (!go.load()) usleep(200);
                const uint64_t c0 = thread_cpu_ns();
                uint64_t k = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    WaitForSingleObject(mine, 0);
                    k++;
                }
                cpu += thread_cpu_ns() - c0;
                total += k;
            });
            usleep(20000);
            go = true;
            usleep((useconds_t)(200000 * g_scale));
            stop = true;
            join(hs);
            out(std::string("handle.wfso0.par") + std::to_string(n) + (same ? ".same" : ".distinct") + ".cpu",
                (double)cpu.load() / (double)std::max<uint64_t>(1, total.load()), "ns/op");
        }
    for (HANDLE e : fill) CloseHandle(e);
}

void g_cv() {
    CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
    static volatile uint32_t word;
    micro("cv.wake.no_waiters", 5000000, [&] { WakeConditionVariable(&cv); });
    micro("cv.wake_all.no_waiters", 5000000, [&] { WakeAllConditionVariable(&cv); });
    micro("wakebyaddress.single.no_waiters", 5000000, [&] { WakeByAddressSingle((PVOID)&word); });
    micro("waitonaddress.changed", 5000000, [&] {
        uint32_t one = 1;
        WaitOnAddress(&word, &one, 4, INFINITE);
    });
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    CONDITION_VARIABLE ca = CONDITION_VARIABLE_INIT, cb = CONDITION_VARIABLE_INIT;
    int turn = 0;
    out("cv.cs.pingpong.roundtrip",
        pingpong(
            20000,
            [&] {
                EnterCriticalSection(&cs);
                turn = 1;
                LeaveCriticalSection(&cs);
                WakeConditionVariable(&cb);
            },
            [&] {
                EnterCriticalSection(&cs);
                while (turn != 0) SleepConditionVariableCS(&ca, &cs, INFINITE);
                LeaveCriticalSection(&cs);
            },
            [&] {
                EnterCriticalSection(&cs);
                while (turn != 1) SleepConditionVariableCS(&cb, &cs, INFINITE);
                LeaveCriticalSection(&cs);
            },
            [&] {
                EnterCriticalSection(&cs);
                turn = 0;
                LeaveCriticalSection(&cs);
                WakeConditionVariable(&ca);
            }),
        "ns");
    for (int nw : {4, 12}) {
        const int total = (int)scaled(100000);
        int items = 0, consumed = 0;
        bool quit = false;
        std::atomic<uint64_t> cpu{0};
        CONDITION_VARIABLE q = CONDITION_VARIABLE_INIT;
        auto hs = launch(nw, [&](int) {
            for (;;) {
                EnterCriticalSection(&cs);
                while (items == 0 && !quit) SleepConditionVariableCS(&q, &cs, INFINITE);
                if (items == 0) {
                    LeaveCriticalSection(&cs);
                    break;
                }
                items--;
                consumed++;
                LeaveCriticalSection(&cs);
            }
            cpu += thread_cpu_ns();
        });
        usleep(20000);
        const uint64_t c0 = thread_cpu_ns(), t0 = now_ns();
        for (int i = 0; i < total; i++) {
            EnterCriticalSection(&cs);
            items++;
            LeaveCriticalSection(&cs);
            WakeConditionVariable(&q);
        }
        for (;;) {
            EnterCriticalSection(&cs);
            const bool done = consumed == total;
            LeaveCriticalSection(&cs);
            if (done) break;
            relax();
        }
        const uint64_t t1 = now_ns(), c1 = thread_cpu_ns();
        EnterCriticalSection(&cs);
        quit = true;
        LeaveCriticalSection(&cs);
        WakeAllConditionVariable(&q);
        join(hs);
        const std::string name = "cv.cs.queue.consumers" + std::to_string(nw);
        out(name + ".wall", (double)(t1 - t0) / total, "ns/item");
        out(name + ".cpu", (double)(cpu.load() + c1 - c0) / total, "ns/item");
    }
    DeleteCriticalSection(&cs);
}

void g_wake() {
    HANDLE a = CreateEventW(nullptr, FALSE, FALSE, nullptr), m = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    HANDLE s = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr), mx = CreateMutexW(nullptr, FALSE, nullptr);
    wake_latency("wake.event.auto", {nullptr, [&] { WaitForSingleObject(a, INFINITE); }, nullptr, [&] { SetEvent(a); }});
    wake_latency("wake.event.auto.timed", {nullptr, [&] { WaitForSingleObject(a, 5000); }, nullptr, [&] { SetEvent(a); }});
    wake_latency("wake.event.manual",
                 {nullptr, [&] { WaitForSingleObject(m, INFINITE); }, [&] { ResetEvent(m); }, [&] { SetEvent(m); }});
    wake_latency("wake.semaphore",
                 {nullptr, [&] { WaitForSingleObject(s, INFINITE); }, nullptr, [&] { ReleaseSemaphore(s, 1, nullptr); }});
    wake_latency("wake.mutex", {[&] { WaitForSingleObject(mx, INFINITE); }, [&] { WaitForSingleObject(mx, INFINITE); },
                                [&] { ReleaseMutex(mx); }, [&] { ReleaseMutex(mx); }});
    std::vector<HANDLE> many;
    for (int i = 0; i < 15; i++) many.push_back(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    many.push_back(a);
    wake_latency("wake.wfmo16.any",
                 {nullptr, [&] { WaitForMultipleObjects(16, many.data(), FALSE, INFINITE); }, nullptr, [&] { SetEvent(a); }});
    CRITICAL_SECTION cs;
    InitializeCriticalSection(&cs);
    wake_latency("wake.cs", {[&] { EnterCriticalSection(&cs); }, [&] { EnterCriticalSection(&cs); },
                             [&] { LeaveCriticalSection(&cs); }, [&] { LeaveCriticalSection(&cs); }});
    SRWLOCK l = SRWLOCK_INIT;
    wake_latency("wake.srw.excl", {[&] { AcquireSRWLockExclusive(&l); }, [&] { AcquireSRWLockExclusive(&l); },
                                   [&] { ReleaseSRWLockExclusive(&l); }, [&] { ReleaseSRWLockExclusive(&l); }});
    CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
    bool flag = false;
    wake_latency("wake.cv.cs", {nullptr,
                                [&] {
                                    EnterCriticalSection(&cs);
                                    while (!flag) SleepConditionVariableCS(&cv, &cs, INFINITE);
                                    flag = false;
                                    LeaveCriticalSection(&cs);
                                },
                                nullptr,
                                [&] {
                                    EnterCriticalSection(&cs);
                                    flag = true;
                                    LeaveCriticalSection(&cs);
                                    WakeConditionVariable(&cv);
                                }});
    wake_latency("wake.cv.srw", {nullptr,
                                 [&] {
                                     AcquireSRWLockExclusive(&l);
                                     while (!flag) SleepConditionVariableSRW(&cv, &l, INFINITE, 0);
                                     flag = false;
                                     ReleaseSRWLockExclusive(&l);
                                 },
                                 nullptr,
                                 [&] {
                                     AcquireSRWLockExclusive(&l);
                                     flag = true;
                                     ReleaseSRWLockExclusive(&l);
                                     WakeConditionVariable(&cv);
                                 }});
    static volatile uint32_t word;
    wake_latency("wake.waitonaddress", {nullptr,
                                        [&] {
                                            uint32_t z = 0;
                                            while (word == 0) WaitOnAddress(&word, &z, 4, INFINITE);
                                        },
                                        [&] { word = 0; },
                                        [&] {
                                            word = 1;
                                            WakeByAddressSingle((PVOID)&word);
                                        }});
    for (HANDLE h : many) CloseHandle(h);
    for (HANDLE h : {m, s, mx}) CloseHandle(h);
    DeleteCriticalSection(&cs);
}

void g_herd() {
    for (int n : {1, 4, 15}) {
        HANDLE a = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        herd("herd.event.auto.waiters" + std::to_string(n), n, a, [&] { SetEvent(a); });
        CloseHandle(a);
    }
    for (int n : {4, 15}) {
        HANDLE s = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
        herd("herd.semaphore.waiters" + std::to_string(n), n, s, [&] { ReleaseSemaphore(s, 1, nullptr); });
        CloseHandle(s);
    }
}

struct Group {
    const char* name;
    void (*fn)();
};

const Group kGroups[] = {{"cs", g_cs},       {"srw", g_srw},       {"event", g_event}, {"sem", g_sem},
                         {"wait", g_wait},   {"wfmo", g_wfmo},     {"sleep", g_sleep}, {"timeout", g_timeout},
                         {"clock", g_clock}, {"tls", g_tls},       {"handle", g_handle}, {"cv", g_cv},
                         {"wake", g_wake},   {"herd", g_herd}};

} // namespace

int main(int argc, char** argv) {
    std::vector<const char*> pick;
    for (int i = 1; i < argc; i++) {
        if (!strncmp(argv[i], "--scale=", 8)) g_scale = atof(argv[i] + 8);
        else pick.push_back(argv[i]);
    }
    if (g_scale <= 0) g_scale = 1.0;
#if defined(__x86_64__)
    const char* arch = "x86_64";
#else
    const char* arch = "arm64";
#endif
    printf("# os_bench_prims arch=%s ncpu=%d scale=%.2f\n", arch, ncpu(), g_scale);
    for (const Group& g : kGroups) {
        bool run = pick.empty();
        for (const char* p : pick) run = run || !strcmp(p, g.name);
        if (!run) continue;
        printf("# %s\n", g.name);
        g.fn();
    }
    return 0;
}
