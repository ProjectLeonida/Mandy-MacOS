#include "t.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <os/os_sync_wait_on_address.h>
#include <sched.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

static const char* g_mode = "env";
static int g_scale = 1;

static HANDLE spawn(LPTHREAD_START_ROUTINE fn, void* arg) { return CreateThread(nullptr, 0, fn, arg, 0, nullptr); }

template <typename F> static void settle(F ok, const char* what) {
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    for (uint32_t i = 0; !ok(); i++) {
        if (i < 400) sched_yield();
        else usleep(40);
        if ((i & 255) == 255 && gta6rt_time_monotonic_ns() - t0 > 20000000000ull) {
            fprintf(stderr, "FAIL stuck (%s): %s\n", g_mode, what);
            g_failed++;
            t_finish("os_test_wake");
            _exit(1);
        }
    }
}

static void join(HANDLE h) {
    settle([&] { return WaitForSingleObject(h, 0) == WAIT_OBJECT_0; }, "thread exit");
    CloseHandle(h);
}

static void spin_ns(uint64_t ns) {
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    while (gta6rt_time_monotonic_ns() - t0 < ns) {
    }
}

struct Rng {
    uint64_t s;
    uint32_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (uint32_t)(s >> 11);
    }
    uint32_t below(uint32_t n) { return next() % n; }
};

struct Ctx {
    HANDLE ev = nullptr;
    HANDLE sem = nullptr;
    HANDLE mx = nullptr;
    HANDLE own[16] = {};
    std::atomic<bool> stop{false};
    std::atomic<int64_t> ev_taken{0};
    std::atomic<int64_t> sem_taken{0};
    std::atomic<int64_t> all_taken{0};
    std::atomic<int64_t> exited{0};
    std::atomic<int64_t> bad{0};
    std::atomic<uint32_t> round{0};
    std::atomic<int64_t> flaky_done{0};
    std::atomic<uint32_t> tmo_ms{1};
    std::atomic<int> inside{0};
    int64_t counter = 0;
    int iters = 0;
};

struct Arg {
    Ctx* c;
    int i;
};

static DWORD WINAPI event_waiter(LPVOID p) {
    auto* c = (Ctx*)p;
    for (;;) {
        if (WaitForSingleObject(c->ev, INFINITE) != WAIT_OBJECT_0) c->bad++;
        if (c->stop.load()) break;
        c->ev_taken++;
    }
    c->exited++;
    return 0;
}

static void test_event_handoff(int waiters, int rounds) {
    SECTION("auto-reset event, one waiter per set");
    Ctx c;
    c.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE th[16];
    for (int i = 0; i < waiters; i++) th[i] = spawn(event_waiter, &c);
    for (int r = 0; r < rounds; r++) {
        SetEvent(c.ev);
        settle([&] { return c.ev_taken.load() == r + 1; }, "event handoff");
    }
    c.stop.store(true);
    for (int i = 0; i < waiters; i++) {
        SetEvent(c.ev);
        settle([&] { return c.exited.load() == i + 1; }, "event waiter exit");
    }
    for (int i = 0; i < waiters; i++) join(th[i]);
    CHECK_EQ(c.ev_taken.load(), rounds);
    CHECK_EQ(c.bad.load(), 0);
    CHECK_EQ(WaitForSingleObject(c.ev, 0), WAIT_TIMEOUT);
    CloseHandle(c.ev);
}

static DWORD WINAPI sem_consumer(LPVOID p) {
    auto* c = (Ctx*)p;
    for (;;) {
        if (WaitForSingleObject(c->sem, INFINITE) != WAIT_OBJECT_0) c->bad++;
        if (c->stop.load()) break;
        c->sem_taken++;
    }
    c->exited++;
    return 0;
}

static void stop_consumers(Ctx& c, HANDLE* th, int n) {
    c.stop.store(true);
    ReleaseSemaphore(c.sem, n, nullptr);
    settle([&] { return c.exited.load() == n; }, "consumer exit");
    for (int i = 0; i < n; i++) join(th[i]);
    CHECK_EQ(WaitForSingleObject(c.sem, 0), WAIT_TIMEOUT);
}

static void test_semaphore_rounds(int consumers, int rounds) {
    SECTION("semaphore, every token taken each round");
    Ctx c;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    HANDLE th[16];
    for (int i = 0; i < consumers; i++) th[i] = spawn(sem_consumer, &c);
    Rng g{0x9e3779b97f4a7c15ull};
    int64_t released = 0;
    for (int r = 0; r < rounds; r++) {
        int k = 1 + (int)g.below((uint32_t)consumers + 3);
        released += k;
        if (g.below(2)) {
            ReleaseSemaphore(c.sem, k, nullptr);
        } else {
            while (k > 0) {
                const int part = 1 + (int)g.below((uint32_t)k);
                ReleaseSemaphore(c.sem, part, nullptr);
                k -= part;
            }
        }
        settle([&] { return c.sem_taken.load() == released; }, "semaphore round");
    }
    stop_consumers(c, th, consumers);
    CHECK_EQ(c.sem_taken.load(), released);
    CHECK_EQ(c.bad.load(), 0);
    CloseHandle(c.sem);
}

static DWORD WINAPI sem_producer(LPVOID p) {
    auto* a = (Arg*)p;
    Rng g{0x1234567ull * (uint64_t)(a->i + 3)};
    int64_t sent = 0;
    for (int i = 0; i < a->c->iters; i++) {
        const int k = 1 + (int)g.below(3);
        ReleaseSemaphore(a->c->sem, k, nullptr);
        sent += k;
        if (g.below(64) == 0) sched_yield();
    }
    return (DWORD)sent;
}

static void test_semaphore_flood(int consumers, int producers, int iters) {
    SECTION("semaphore, concurrent producers");
    Ctx c;
    c.iters = iters;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    HANDLE th[16];
    HANDLE pr[8];
    Arg args[8];
    for (int i = 0; i < consumers; i++) th[i] = spawn(sem_consumer, &c);
    for (int i = 0; i < producers; i++) {
        args[i] = {&c, i};
        pr[i] = spawn(sem_producer, &args[i]);
    }
    int64_t released = 0;
    for (int i = 0; i < producers; i++) {
        settle([&] { return WaitForSingleObject(pr[i], 0) == WAIT_OBJECT_0; }, "producer exit");
        DWORD sent = 0;
        GetExitCodeThread(pr[i], &sent);
        released += sent;
        CloseHandle(pr[i]);
    }
    settle([&] { return c.sem_taken.load() == released; }, "semaphore flood drain");
    stop_consumers(c, th, consumers);
    CHECK_EQ(c.sem_taken.load(), released);
    CHECK_EQ(c.bad.load(), 0);
    CloseHandle(c.sem);
}

static DWORD WINAPI mutex_worker(LPVOID p) {
    auto* c = (Ctx*)p;
    for (int i = 0; i < c->iters; i++) {
        const DWORD r = WaitForSingleObject(c->mx, INFINITE);
        if (r != WAIT_OBJECT_0) c->bad++;
        if (c->inside.fetch_add(1) != 0) c->bad++;
        c->counter++;
        c->inside.fetch_sub(1);
        if (!ReleaseMutex(c->mx)) c->bad++;
    }
    c->exited++;
    return 0;
}

static void test_mutex(int threads, int iters) {
    SECTION("mutex handoff");
    Ctx c;
    c.iters = iters;
    c.mx = CreateMutexW(nullptr, FALSE, nullptr);
    HANDLE th[16];
    for (int i = 0; i < threads; i++) th[i] = spawn(mutex_worker, &c);
    settle([&] { return c.exited.load() == threads; }, "mutex workers");
    for (int i = 0; i < threads; i++) join(th[i]);
    CHECK_EQ(c.counter, (int64_t)threads * iters);
    CHECK_EQ(c.bad.load(), 0);
    CHECK_EQ(WaitForSingleObject(c.mx, 0), WAIT_OBJECT_0);
    ReleaseMutex(c.mx);
    CloseHandle(c.mx);
}

static DWORD WINAPI mixed_worker(LPVOID p) {
    auto* a = (Arg*)p;
    Ctx* c = a->c;
    const int e = a->i & 1;
    HANDLE hs[2];
    hs[e] = c->own[a->i];
    hs[1 - e] = c->sem;
    for (;;) {
        const DWORD r = WaitForMultipleObjects(2, hs, FALSE, INFINITE);
        if (r == WAIT_OBJECT_0 + (DWORD)e) {
            if (c->stop.load()) break;
            c->ev_taken++;
        } else if (r == WAIT_OBJECT_0 + (DWORD)(1 - e)) {
            c->sem_taken++;
        } else {
            c->bad++;
        }
    }
    c->exited++;
    return 0;
}

static void test_mixed_any(int workers, int rounds) {
    SECTION("wait-any on an own event and a shared semaphore");
    Ctx c;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    HANDLE th[16];
    Arg args[16];
    for (int i = 0; i < workers; i++) {
        c.own[i] = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        args[i] = {&c, i};
        th[i] = spawn(mixed_worker, &args[i]);
    }
    Rng g{0xabcdef1234567ull};
    int64_t released = 0, sets = 0;
    for (int r = 0; r < rounds; r++) {
        const uint32_t pick = g.below(1u << workers);
        const int k = (int)g.below((uint32_t)workers + 2);
        const int at = (int)g.below((uint32_t)workers + 1);
        for (int i = 0; i <= workers; i++) {
            if (i == at && k > 0) {
                ReleaseSemaphore(c.sem, k, nullptr);
                released += k;
            }
            if (i < workers && (pick >> i & 1)) {
                SetEvent(c.own[i]);
                sets++;
            }
        }
        settle([&] { return c.sem_taken.load() == released && c.ev_taken.load() == sets; }, "mixed wait-any round");
    }
    c.stop.store(true);
    for (int i = 0; i < workers; i++) SetEvent(c.own[i]);
    settle([&] { return c.exited.load() == workers; }, "mixed worker exit");
    for (int i = 0; i < workers; i++) {
        join(th[i]);
        CloseHandle(c.own[i]);
    }
    CHECK_EQ(c.sem_taken.load(), released);
    CHECK_EQ(c.ev_taken.load(), sets);
    CHECK_EQ(c.bad.load(), 0);
    CHECK_EQ(WaitForSingleObject(c.sem, 0), WAIT_TIMEOUT);
    CloseHandle(c.sem);
}

static void WINAPI noop_apc(ULONG_PTR) {}

static DWORD WINAPI flaky_worker(LPVOID p) {
    auto* a = (Arg*)p;
    Ctx* c = a->c;
    uint32_t seen = 0;
    for (;;) {
        uint32_t r;
        for (uint32_t i = 0; (r = c->round.load()) == seen; i++) {
            if (c->stop.load()) return 0;
            if (i < 2000) sched_yield();
            else usleep(30);
        }
        seen = r;
        DWORD w;
        if ((a->i + r) & 1) w = WaitForSingleObject(c->sem, c->tmo_ms.load());
        else w = WaitForSingleObjectEx(c->sem, 3, TRUE);
        if (w == WAIT_OBJECT_0) c->sem_taken++;
        else if (w != WAIT_TIMEOUT && w != WAIT_IO_COMPLETION) c->bad++;
        c->flaky_done++;
    }
}

static void test_flaky_exits(int consumers, int flaky, int rounds) {
    SECTION("timeouts and APCs racing a release");
    Ctx c;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    HANDLE th[16];
    HANDLE fl[8];
    Arg args[8];
    for (int i = 0; i < consumers; i++) th[i] = spawn(sem_consumer, &c);
    for (int i = 0; i < flaky; i++) {
        args[i] = {&c, i};
        fl[i] = spawn(flaky_worker, &args[i]);
    }
    Rng g{0x5151515151ull};
    int64_t released = 0;
    for (int r = 0; r < rounds; r++) {
        c.tmo_ms.store(1);
        c.round.fetch_add(1);
        spin_ns(700000 + g.below(700000));
        const int k = 1 + (int)g.below(2);
        const bool apc_first = g.below(2) != 0;
        if (apc_first)
            for (int i = 0; i < flaky; i++) QueueUserAPC(noop_apc, fl[i], 0);
        ReleaseSemaphore(c.sem, k, nullptr);
        released += k;
        if (!apc_first)
            for (int i = 0; i < flaky; i++) QueueUserAPC(noop_apc, fl[i], 0);
        settle([&] { return c.flaky_done.load() == (int64_t)flaky * (r + 1); }, "flaky waiters return");
        settle([&] { return c.sem_taken.load() == released; }, "token taken after a flaky exit");
    }
    int64_t flaky_taken = c.sem_taken.load();
    c.stop.store(true);
    ReleaseSemaphore(c.sem, consumers, nullptr);
    settle([&] { return c.exited.load() == consumers; }, "consumer exit");
    for (int i = 0; i < consumers; i++) join(th[i]);
    for (int i = 0; i < flaky; i++) join(fl[i]);
    CHECK_EQ(flaky_taken, released);
    CHECK_EQ(c.bad.load(), 0);
    CHECK_EQ(WaitForSingleObject(c.sem, 0), WAIT_TIMEOUT);
    CloseHandle(c.sem);
}

static DWORD WINAPI all_worker(LPVOID p) {
    auto* c = (Ctx*)p;
    HANDLE hs[2] = {c->sem, c->ev};
    for (;;) {
        if (WaitForMultipleObjects(2, hs, TRUE, INFINITE) != WAIT_OBJECT_0) c->bad++;
        if (c->stop.load()) break;
        c->all_taken++;
    }
    return 0;
}

static void test_wait_all_mix(int consumers, int rounds) {
    SECTION("wait-all beside single waiters");
    Ctx c;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    c.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE th[16];
    for (int i = 0; i < consumers; i++) th[i] = spawn(sem_consumer, &c);
    HANDLE all = spawn(all_worker, &c);
    Rng g{0x777777777ull};
    int64_t released = 0;
    for (int r = 0; r < rounds; r++) {
        const int k = 1 + (int)g.below((uint32_t)consumers + 1);
        if (g.below(2)) SetEvent(c.ev);
        ReleaseSemaphore(c.sem, k, nullptr);
        released += k;
        if (g.below(4) == 0) SetEvent(c.ev);
        settle([&] { return c.sem_taken.load() + c.all_taken.load() == released; }, "wait-all mix round");
    }
    c.stop.store(true);
    SetEvent(c.ev);
    ReleaseSemaphore(c.sem, consumers + 1, nullptr);
    settle([&] { return c.exited.load() == consumers; }, "consumer exit");
    for (int i = 0; i < consumers; i++) join(th[i]);
    join(all);
    CHECK_EQ(c.sem_taken.load() + c.all_taken.load(), released);
    CHECK_EQ(c.bad.load(), 0);
    CHECK_EQ(WaitForSingleObject(c.sem, 0), WAIT_TIMEOUT);
    CloseHandle(c.sem);
    CloseHandle(c.ev);
}

static DWORD WINAPI timed_event_waiter(LPVOID p) {
    auto* a = (Arg*)p;
    Ctx* c = a->c;
    Rng g{0x3141592653ull * (uint64_t)(a->i + 1)};
    while (!c->stop.load()) {
        const DWORD w = WaitForSingleObject(c->ev, 1 + g.below(2));
        if (w == WAIT_OBJECT_0) c->ev_taken++;
        else if (w != WAIT_TIMEOUT) c->bad++;
    }
    c->exited++;
    return 0;
}

static void test_timed_event(int timed, int rounds) {
    SECTION("auto-reset event with timed and untimed waiters");
    Ctx c;
    c.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE th[16];
    Arg args[16];
    for (int i = 0; i < timed; i++) {
        args[i] = {&c, i};
        th[i] = spawn(timed_event_waiter, &args[i]);
    }
    Rng g{0x2718281828ull};
    for (int r = 0; r < rounds; r++) {
        spin_ns(g.below(60000));
        SetEvent(c.ev);
        settle([&] { return c.ev_taken.load() == r + 1; }, "timed event handoff");
    }
    c.stop.store(true);
    settle([&] { return c.exited.load() == timed; }, "timed waiter exit");
    for (int i = 0; i < timed; i++) join(th[i]);
    CHECK_EQ(c.ev_taken.load(), rounds);
    CHECK_EQ(c.bad.load(), 0);
    CloseHandle(c.ev);
}

enum { K_LOYAL, K_DEFECT, K_TIMED, K_ALERT, K_ALL };

struct Shot {
    Ctx* c = nullptr;
    int kind = 0;
    HANDLE th = nullptr;
    HANDLE ev = nullptr;
    std::atomic<uint32_t> gate{0};
    std::atomic<uint32_t> done{0};
};

static DWORD WINAPI shot_worker(LPVOID p) {
    auto* s = (Shot*)p;
    Ctx* c = s->c;
    uint32_t seen = 0;
    for (;;) {
        uint32_t g;
        while ((g = s->gate.load()) == seen)
            os_sync_wait_on_address(&s->gate, seen, sizeof(uint32_t), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        seen = g;
        if (c->stop.load()) break;
        bool sem = false;
        DWORD w;
        switch (s->kind) {
        case K_LOYAL:
            w = WaitForSingleObject(c->sem, INFINITE);
            sem = w == WAIT_OBJECT_0;
            if (!sem) c->bad++;
            break;
        case K_DEFECT: {
            HANDLE hs[2] = {s->ev, c->sem};
            w = WaitForMultipleObjects(2, hs, FALSE, INFINITE);
            if (w == WAIT_OBJECT_0) c->ev_taken++;
            else if (w == WAIT_OBJECT_0 + 1) sem = true;
            else c->bad++;
            break;
        }
        case K_TIMED:
            w = WaitForSingleObject(c->sem, 1);
            sem = w == WAIT_OBJECT_0;
            if (!sem && w != WAIT_TIMEOUT) c->bad++;
            break;
        case K_ALERT:
            w = WaitForSingleObjectEx(c->sem, INFINITE, TRUE);
            sem = w == WAIT_OBJECT_0;
            if (!sem && w != WAIT_IO_COMPLETION) c->bad++;
            break;
        default: {
            HANDLE hs[2] = {c->sem, c->ev};
            w = WaitForMultipleObjects(2, hs, TRUE, INFINITE);
            sem = w == WAIT_OBJECT_0;
            if (!sem) c->bad++;
            else c->all_taken++;
            break;
        }
        }
        if (sem) c->sem_taken++;
        s->done.store(seen);
    }
    return 0;
}

static void test_one_shot(int loyal, int defect, int timed, int alert, int all, int rounds, uint32_t lead_ns) {
    SECTION("one wait per thread per round");
    Ctx c;
    c.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    c.ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    static Shot sh[24];
    int n = 0;
    const int counts[5] = {loyal, defect, timed, alert, all};
    for (int kind = 0; kind < 5; kind++)
        for (int j = 0; j < counts[kind]; j++) {
            sh[n].c = &c;
            sh[n].kind = kind;
            sh[n].gate.store(0);
            sh[n].done.store(0);
            sh[n].ev = kind == K_DEFECT ? CreateEventW(nullptr, FALSE, FALSE, nullptr) : nullptr;
            sh[n].th = spawn(shot_worker, &sh[n]);
            n++;
        }
    auto idle = [&](int i) { return sh[i].done.load() == sh[i].gate.load(); };
    auto arm = [&](int i) {
        sh[i].gate.fetch_add(1);
        os_sync_wake_by_address_any(&sh[i].gate, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    };
    Rng g{0xfeedfacecafeull + (uint64_t)rounds};
    int64_t released = 0;
    int order[24];
    for (int i = 0; i < n; i++) order[i] = i;
    for (int r = 0; r < rounds; r++) {
        for (int i = n - 1; i > 0; i--) {
            const int j = (int)g.below((uint32_t)i + 1);
            const int t = order[i];
            order[i] = order[j];
            order[j] = t;
        }
        for (int j = 0; j < n; j++)
            if (idle(order[j])) arm(order[j]);
        spin_ns(g.below(lead_ns));
        int left = 1 + (int)g.below((uint32_t)n);
        const uint32_t bits = g.next();
        for (int j = 0; j < n; j++) {
            const int i = order[n - 1 - j];
            if (left > 0 && g.below(3) == 0) {
                const int part = 1 + (int)g.below((uint32_t)left);
                ReleaseSemaphore(c.sem, part, nullptr);
                released += part;
                left -= part;
                if (g.below(2)) spin_ns(g.below(30000));
            }
            if (!(bits >> j & 1)) continue;
            if (sh[i].kind == K_DEFECT) SetEvent(sh[i].ev);
            else if (sh[i].kind == K_ALERT) QueueUserAPC(noop_apc, sh[i].th, 0);
            else if (sh[i].kind == K_ALL) SetEvent(c.ev);
        }
        if (left > 0) {
            ReleaseSemaphore(c.sem, left, nullptr);
            released += left;
        }
        settle(
            [&] {
                for (int i = 0; i < n; i++)
                    if (sh[i].kind == K_TIMED && !idle(i)) return false;
                if (c.sem_taken.load() == released) return true;
                for (int i = 0; i < n; i++)
                    if (sh[i].kind != K_TIMED && sh[i].kind != K_ALL && !idle(i)) return false;
                return true;
            },
            "token left with a waiter blocked");
    }
    ReleaseSemaphore(c.sem, n, nullptr);
    released += n;
    SetEvent(c.ev);
    settle(
        [&] {
            for (int i = 0; i < n; i++)
                if (!idle(i)) return false;
            return true;
        },
        "one-shot waiters return");
    c.stop.store(true);
    for (int i = 0; i < n; i++) arm(i);
    for (int i = 0; i < n; i++) {
        join(sh[i].th);
        if (sh[i].ev) CloseHandle(sh[i].ev);
    }
    int64_t drained = 0;
    while (WaitForSingleObject(c.sem, 0) == WAIT_OBJECT_0) drained++;
    CHECK_EQ(c.sem_taken.load() + drained, released);
    CHECK_EQ(c.bad.load(), 0);
    CloseHandle(c.sem);
    CloseHandle(c.ev);
}

template <typename F> static void late_by(const char* what, DWORD ms, double limit_us, F fn) {
    double late[9];
    for (double& l : late) {
        const uint64_t t0 = gta6rt_time_monotonic_ns();
        fn(ms);
        const int64_t over = (int64_t)(gta6rt_time_monotonic_ns() - t0) - (int64_t)ms * 1000000;
        CHECK(over >= 0);
        l = (double)over / 1000.0;
    }
    std::sort(late, late + 9);
    fprintf(stderr, "   %s %u ms: late by %.0f us median, %.0f us worst\n", what, (unsigned)ms, late[4], late[8]);
    CHECK(late[4] < limit_us);
}

static void test_timeouts() {
    SECTION("timeouts end on time");
    HANDLE never = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv;
    InitializeCriticalSection(&cs);
    InitializeConditionVariable(&cv);
    for (DWORD ms : {2u, 8u, 16u}) {
        const double limit = ms * 60.0;
        late_by("Sleep", ms, limit, [](DWORD t) { Sleep(t); });
        late_by("WaitForSingleObject", ms, limit, [&](DWORD t) { CHECK_EQ(WaitForSingleObject(never, t), WAIT_TIMEOUT); });
        late_by("SleepEx alertable", ms, limit, [](DWORD t) { SleepEx(t, TRUE); });
        late_by("SleepConditionVariableCS", ms, limit, [&](DWORD t) {
            EnterCriticalSection(&cs);
            SleepConditionVariableCS(&cv, &cs, t);
            LeaveCriticalSection(&cs);
        });
    }
    DeleteCriticalSection(&cs);
    CloseHandle(never);
}

static int run_mode(const char* self, const char* mode) {
    char* argv[] = {(char*)self, (char*)mode, nullptr};
    pid_t pid;
    if (posix_spawn(&pid, self, nullptr, nullptr, argv, environ) != 0) return 1;
    int st = 0;
    while (waitpid(pid, &st, 0) < 0) {
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}

int main(int argc, char** argv) {
    if (const char* e = getenv("GTA6RT_TEST_SCALE")) g_scale = atoi(e) > 0 ? atoi(e) : 1;
    if (argc < 2) {
        const int a = run_mode(argv[0], "all");
        const int b = run_mode(argv[0], "one");
        const int c = run_mode(argv[0], "trim");
        printf("os_test_wake: %s (all rc=%d, one rc=%d, trim rc=%d)\n", a || b || c ? "FAIL" : "PASS", a, b, c);
        return a || b || c ? 1 : 0;
    }
    g_mode = argv[1];
    setenv("GTA6RT_OS_WAKE_ONE", strcmp(g_mode, "one") == 0 ? "1" : "0", 1);
    fprintf(stderr, "== mode %s\n", g_mode);
    if (strcmp(g_mode, "trim") == 0) {
        setenv("GTA6RT_OS_TIMER_TRIM", "1", 1);
        test_timeouts();
        return t_finish("os_test_wake trim");
    }
    const int s = g_scale;
    test_event_handoff(8, 6000 * s);
    test_event_handoff(1, 3000 * s);
    test_semaphore_rounds(8, 6000 * s);
    test_semaphore_rounds(2, 3000 * s);
    test_semaphore_flood(8, 3, 40000 * s);
    test_semaphore_flood(3, 4, 40000 * s);
    test_mutex(8, 20000 * s);
    test_mixed_any(8, 6000 * s);
    test_mixed_any(3, 3000 * s);
    test_flaky_exits(3, 4, 400 * s);
    test_wait_all_mix(4, 4000 * s);
    test_timed_event(6, 1500 * s);
    test_one_shot(3, 4, 0, 2, 0, 12000 * s, 40000);
    test_one_shot(2, 6, 0, 0, 0, 12000 * s, 20000);
    test_one_shot(3, 2, 3, 2, 1, 700 * s, 1400000);
    char name[40];
    snprintf(name, sizeof name, "os_test_wake %s", g_mode);
    return t_finish(name);
}
