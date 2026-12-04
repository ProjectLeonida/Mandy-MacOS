#include "t.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <pthread/qos.h>
#include <sched.h>
#include <spawn.h>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

static const char* g_mode = "off";
static int g_scale = 1;
static int g_qos = 0;
static bool g_adapt = false;
static FILE* g_digest;
static std::string g_tmp;

static void note(const char* tag, uint64_t v) {
    if (g_digest) fprintf(g_digest, "%s %llu\n", tag, (unsigned long long)v);
}

static HANDLE spawn(LPTHREAD_START_ROUTINE fn, void* arg) { return CreateThread(nullptr, 0, fn, arg, 0, nullptr); }

static void join(HANDLE h) {
    CHECK_EQ(WaitForSingleObject(h, 120000), WAIT_OBJECT_0);
    CloseHandle(h);
}

static void join_all(std::vector<HANDLE>& hs) {
    for (HANDLE h : hs) join(h);
    hs.clear();
}

template <typename F> static bool settle(F ok, double ms) {
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    while (!ok()) {
        if (t_ms_since(t0) > ms) return false;
        usleep(200);
    }
    return true;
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

static uint64_t fnv(uint64_t h, const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static bool all_zero(const void* p, size_t n) {
    const unsigned char* b = (const unsigned char*)p;
    for (size_t i = 0; i < n; i++)
        if (b[i]) return false;
    return true;
}

static unsigned char pat(uint64_t off) { return (unsigned char)((off * 2654435761ull) >> 13); }

static void fill_pat(void* p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n; i++) ((unsigned char*)p)[i] = pat(off + i);
}

static bool is_pat(const void* p, uint64_t off, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (((const unsigned char*)p)[i] != pat(off + i)) return false;
    return true;
}

struct Locks {
    CRITICAL_SECTION cs;
    SRWLOCK srw = SRWLOCK_INIT;
    uint64_t counter = 0;
    uint64_t a = 0, b = 0;
    std::atomic<uint64_t> torn{0};
    int iters = 0;
    int prio = 0;
};

static const int kPrios[] = {THREAD_PRIORITY_IDLE,         THREAD_PRIORITY_LOWEST,  THREAD_PRIORITY_BELOW_NORMAL,
                             THREAD_PRIORITY_NORMAL,       THREAD_PRIORITY_ABOVE_NORMAL, THREAD_PRIORITY_HIGHEST,
                             THREAD_PRIORITY_TIME_CRITICAL};

static DWORD WINAPI cs_thread(LPVOID p) {
    Locks* c = (Locks*)p;
    if (c->prio) SetThreadPriority(GetCurrentThread(), kPrios[GetCurrentThreadId() % 7]);
    for (int i = 0; i < c->iters; i++) {
        if ((i & 7) == 7) {
            while (!TryEnterCriticalSection(&c->cs)) sched_yield();
        } else {
            EnterCriticalSection(&c->cs);
        }
        if ((i & 31) == 0) {
            EnterCriticalSection(&c->cs);
            c->counter++;
            LeaveCriticalSection(&c->cs);
            c->counter--;
        }
        const uint64_t v = c->counter;
        if ((i & 127) == 0) sched_yield();
        c->counter = v + 1;
        LeaveCriticalSection(&c->cs);
    }
    return 0;
}

static DWORD WINAPI srw_writer(LPVOID p) {
    Locks* c = (Locks*)p;
    for (int i = 0; i < c->iters; i++) {
        if ((i & 15) == 15) {
            while (!TryAcquireSRWLockExclusive(&c->srw)) sched_yield();
        } else {
            AcquireSRWLockExclusive(&c->srw);
        }
        c->a++;
        if ((i & 63) == 0) sched_yield();
        c->b++;
        ReleaseSRWLockExclusive(&c->srw);
    }
    return 0;
}

static DWORD WINAPI srw_reader(LPVOID p) {
    Locks* c = (Locks*)p;
    for (int i = 0; i < c->iters; i++) {
        if ((i & 15) == 15) {
            if (!TryAcquireSRWLockShared(&c->srw)) continue;
        } else {
            AcquireSRWLockShared(&c->srw);
        }
        if (c->a != c->b) c->torn++;
        if ((i & 255) == 0) sched_yield();
        ReleaseSRWLockShared(&c->srw);
    }
    return 0;
}

struct Queue {
    bool use_srw = false;
    CRITICAL_SECTION cs;
    SRWLOCK srw = SRWLOCK_INIT;
    CONDITION_VARIABLE not_empty = CONDITION_VARIABLE_INIT, not_full = CONDITION_VARIABLE_INIT;
    int buf[8];
    int head = 0, count = 0;
    int producers = 0;
    int items = 0;
    uint64_t sum = 0, taken = 0;

    void lock() {
        if (use_srw) AcquireSRWLockExclusive(&srw);
        else EnterCriticalSection(&cs);
    }
    void unlock() {
        if (use_srw) ReleaseSRWLockExclusive(&srw);
        else LeaveCriticalSection(&cs);
    }
    BOOL wait(CONDITION_VARIABLE* cv, DWORD ms) {
        return use_srw ? SleepConditionVariableSRW(cv, &srw, ms, 0) : SleepConditionVariableCS(cv, &cs, ms);
    }
};

static DWORD WINAPI producer(LPVOID p) {
    Queue* q = (Queue*)p;
    for (int i = 1; i <= q->items; i++) {
        q->lock();
        while (q->count == 8) q->wait(&q->not_full, INFINITE);
        q->buf[(q->head + q->count) & 7] = i;
        q->count++;
        q->unlock();
        WakeConditionVariable(&q->not_empty);
    }
    q->lock();
    q->producers--;
    q->unlock();
    WakeAllConditionVariable(&q->not_empty);
    return 0;
}

static DWORD WINAPI consumer(LPVOID p) {
    Queue* q = (Queue*)p;
    uint64_t sum = 0, taken = 0;
    for (;;) {
        q->lock();
        while (q->count == 0 && q->producers > 0) q->wait(&q->not_empty, INFINITE);
        if (q->count == 0) {
            q->sum += sum;
            q->taken += taken;
            q->unlock();
            return 0;
        }
        sum += (uint64_t)q->buf[q->head];
        q->head = (q->head + 1) & 7;
        q->count--;
        taken++;
        q->unlock();
        WakeConditionVariable(&q->not_full);
    }
}

static void run_queue(bool use_srw, int threads, int items) {
    Queue q;
    q.use_srw = use_srw;
    InitializeCriticalSection(&q.cs);
    q.producers = threads;
    q.items = items;
    std::vector<HANDLE> hs;
    for (int i = 0; i < threads; i++) hs.push_back(spawn(consumer, &q));
    for (int i = 0; i < threads; i++) hs.push_back(spawn(producer, &q));
    join_all(hs);
    CHECK_EQ(q.taken, (uint64_t)threads * items);
    CHECK_EQ(q.sum, (uint64_t)threads * ((uint64_t)items * (items + 1) / 2));
    note(use_srw ? "cv.srw.sum" : "cv.cs.sum", q.sum);
    q.lock();
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    SetLastError(0);
    CHECK(!q.wait(&q.not_empty, 30));
    CHECK_EQ(GetLastError(), ERROR_TIMEOUT);
    CHECK(t_ms_since(t0) >= 25);
    q.unlock();
    DeleteCriticalSection(&q.cs);
}

struct Baton {
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
    HANDLE ack = nullptr;
    int tokens = 0;
    bool done = false;
    uint64_t taken = 0;
};

static DWORD WINAPI baton_waiter(LPVOID p) {
    Baton* b = (Baton*)p;
    for (;;) {
        EnterCriticalSection(&b->cs);
        while (b->tokens == 0 && !b->done) SleepConditionVariableCS(&b->cv, &b->cs, 20000);
        if (b->tokens == 0) {
            LeaveCriticalSection(&b->cs);
            return 0;
        }
        b->tokens--;
        b->taken++;
        LeaveCriticalSection(&b->cs);
        SetEvent(b->ack);
    }
}

static void run_baton(int rounds) {
    Baton b;
    InitializeCriticalSection(&b.cs);
    b.ack = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE w0 = spawn(baton_waiter, &b), w1 = spawn(baton_waiter, &b);
    int lost = 0;
    for (int i = 0; i < rounds && !lost; i++) {
        EnterCriticalSection(&b.cs);
        b.tokens++;
        LeaveCriticalSection(&b.cs);
        WakeConditionVariable(&b.cv);
        if (WaitForSingleObject(b.ack, 5000) != WAIT_OBJECT_0) lost++;
    }
    EnterCriticalSection(&b.cs);
    b.done = true;
    LeaveCriticalSection(&b.cs);
    WakeAllConditionVariable(&b.cv);
    join(w0);
    join(w1);
    CHECK_EQ(lost, 0);
    CHECK_EQ(b.taken, (uint64_t)rounds);
    note("cv.baton", b.taken);
    CloseHandle(b.ack);
    DeleteCriticalSection(&b.cs);
}

static std::atomic<int> g_once_calls;

static BOOL WINAPI once_fn(PINIT_ONCE, PVOID param, PVOID* ctx) {
    g_once_calls++;
    Sleep(3);
    *ctx = param;
    return TRUE;
}

static DWORD WINAPI once_thread(LPVOID p) {
    void* ctx = nullptr;
    InitOnceExecuteOnce((PINIT_ONCE)p, once_fn, (PVOID)0x1230, &ctx);
    return ctx == (void*)0x1230 ? 1 : 0;
}

template <typename T> struct Turn {
    volatile T turn = 0;
    uint64_t count = 0;
    int rounds = 0;
    int me = 0;
    Turn* shared = nullptr;
};

template <typename T> static DWORD WINAPI turn_thread(LPVOID p) {
    Turn<T>* t = (Turn<T>*)p;
    Turn<T>* s = t->shared;
    const T mine = (T)t->me, other = (T)(1 - t->me);
    for (int i = 0; i < s->rounds; i++) {
        T cmp = other;
        while (s->turn != mine) WaitOnAddress(&s->turn, &cmp, sizeof(T), INFINITE);
        s->count++;
        s->turn = other;
        if (i & 1) WakeByAddressSingle((PVOID)&s->turn);
        else WakeByAddressAll((PVOID)&s->turn);
    }
    return 0;
}

template <typename T> static void run_turns(const char* tag, int rounds) {
    Turn<T> shared, a, b;
    shared.rounds = rounds;
    a.shared = b.shared = &shared;
    a.me = 0;
    b.me = 1;
    HANDLE ha = spawn(turn_thread<T>, &a), hb = spawn(turn_thread<T>, &b);
    join(ha);
    join(hb);
    CHECK_EQ(shared.count, (uint64_t)rounds * 2);
    note(tag, shared.count);
}

struct Gate {
    volatile LONG open = 0;
    std::atomic<int> through{0};
};

static DWORD WINAPI gate_thread(LPVOID p) {
    Gate* g = (Gate*)p;
    LONG zero = 0;
    while (g->open == 0) WaitOnAddress(&g->open, &zero, 4, INFINITE);
    g->through++;
    return 0;
}

static void test_sync(int s) {
    SECTION("critical sections, SRW locks, condition variables, InitOnce, WaitOnAddress");
    const int threads = 8;
    Locks l;
    InitializeCriticalSectionAndSpinCount(&l.cs, 4000);
    l.iters = 20000 * s;
    std::vector<HANDLE> hs;
    for (int i = 0; i < threads; i++) hs.push_back(spawn(cs_thread, &l));
    join_all(hs);
    CHECK_EQ(l.counter, (uint64_t)threads * l.iters);
    note("cs.counter", l.counter);

    l.iters = 20000 * s;
    for (int i = 0; i < 3; i++) hs.push_back(spawn(srw_writer, &l));
    for (int i = 0; i < 6; i++) hs.push_back(spawn(srw_reader, &l));
    join_all(hs);
    CHECK_EQ(l.a, 3ull * l.iters);
    CHECK_EQ(l.b, 3ull * l.iters);
    CHECK_EQ(l.torn.load(), 0);
    CHECK(l.srw.Ptr == nullptr);
    CHECK(TryAcquireSRWLockExclusive(&l.srw));
    CHECK(!TryAcquireSRWLockShared(&l.srw));
    ReleaseSRWLockExclusive(&l.srw);
    CHECK(TryAcquireSRWLockShared(&l.srw));
    CHECK(TryAcquireSRWLockShared(&l.srw));
    CHECK(!TryAcquireSRWLockExclusive(&l.srw));
    ReleaseSRWLockShared(&l.srw);
    ReleaseSRWLockShared(&l.srw);
    note("srw.a", l.a);
    DeleteCriticalSection(&l.cs);

    run_queue(false, 4, 6000 * s);
    run_queue(true, 4, 6000 * s);
    run_baton(3000 * s);

    for (int round = 0; round < 20; round++) {
        INIT_ONCE once = INIT_ONCE_STATIC_INIT;
        g_once_calls = 0;
        for (int i = 0; i < threads; i++) hs.push_back(spawn(once_thread, &once));
        int good = 0;
        for (HANDLE h : hs) {
            WaitForSingleObject(h, 60000);
            DWORD code = 0;
            GetExitCodeThread(h, &code);
            good += (int)code;
            CloseHandle(h);
        }
        hs.clear();
        CHECK_EQ(good, threads);
        CHECK_EQ(g_once_calls.load(), 1);
    }

    run_turns<LONG>("woa.4", 4000 * s);
    run_turns<LONGLONG>("woa.8", 4000 * s);
    run_turns<char>("woa.1", 2000 * s);

    Gate g;
    for (int i = 0; i < threads; i++) hs.push_back(spawn(gate_thread, &g));
    Sleep(20);
    CHECK_EQ(g.through.load(), 0);
    g.open = 1;
    WakeByAddressAll((PVOID)&g.open);
    join_all(hs);
    CHECK_EQ(g.through.load(), threads);

    volatile LONG word = 5;
    LONG cmp = 5;
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    SetLastError(0);
    CHECK(!WaitOnAddress(&word, &cmp, 4, 30));
    CHECK_EQ(GetLastError(), ERROR_TIMEOUT);
    CHECK(t_ms_since(t0) >= 25);
    cmp = 6;
    CHECK(WaitOnAddress(&word, &cmp, 4, 1000));
}

template <typename F> static double late_median(DWORD ms, F fn) {
    double late[5];
    bool early = false;
    for (int i = 0; i < 8; i++) {
        const uint64_t t0 = gta6rt_time_monotonic_ns();
        fn(ms);
        const int64_t over = (int64_t)(gta6rt_time_monotonic_ns() - t0) - (int64_t)ms * 1000000;
        if (over < 0) early = true;
        if (i >= 3) late[i - 3] = (double)over / 1000.0;
    }
    CHECK(!early);
    std::sort(late, late + 5);
    return late[2];
}

static void test_timeouts() {
    SECTION("timeouts never end early, and end on time with the adaptive trim");
    HANDLE never = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    CRITICAL_SECTION cs;
    CONDITION_VARIABLE cv = CONDITION_VARIABLE_INIT;
    InitializeCriticalSection(&cs);
    volatile LONG word = 1;
    for (DWORD ms : {2u, 8u, 16u}) {
        const double a = late_median(ms, [](DWORD t) { Sleep(t); });
        const double b = late_median(ms, [&](DWORD t) { CHECK_EQ(WaitForSingleObject(never, t), WAIT_TIMEOUT); });
        const double c = late_median(ms, [&](DWORD t) {
            EnterCriticalSection(&cs);
            CHECK(!SleepConditionVariableCS(&cv, &cs, t));
            LeaveCriticalSection(&cs);
        });
        const double d = late_median(ms, [&](DWORD t) {
            LONG same = 1;
            CHECK(!WaitOnAddress(&word, &same, 4, t));
        });
        fprintf(stderr, "   %u ms late by: Sleep %.0f us, WaitForSingleObject %.0f us, SleepConditionVariableCS %.0f us, WaitOnAddress %.0f us\n",
                (unsigned)ms, a, b, c, d);
        if (g_adapt) {
            const double limit = ms * 60.0;
            CHECK(a < limit);
            CHECK(b < limit);
            CHECK(c < limit);
            CHECK(d < limit);
        }
    }
    DeleteCriticalSection(&cs);
    CloseHandle(never);
}

struct Pair {
    HANDLE ping = nullptr, pong = nullptr;
    int rounds = 0;
    uint64_t count = 0;
};

static DWORD WINAPI ping_thread(LPVOID p) {
    Pair* c = (Pair*)p;
    for (int i = 0; i < c->rounds; i++) {
        SetEvent(c->ping);
        if (WaitForSingleObject(c->pong, 60000) != WAIT_OBJECT_0) return 1;
    }
    return 0;
}

static DWORD WINAPI pong_thread(LPVOID p) {
    Pair* c = (Pair*)p;
    for (int i = 0; i < c->rounds; i++) {
        if (WaitForSingleObject(c->ping, 60000) != WAIT_OBJECT_0) return 1;
        c->count++;
        SetEvent(c->pong);
    }
    return 0;
}

struct Tokens {
    HANDLE sem = nullptr, mx = nullptr;
    std::atomic<int64_t> slots{0};
    int64_t total = 0;
    int rounds = 0;
    uint64_t counter = 0;
};

static DWORD WINAPI token_producer(LPVOID p) {
    Tokens* t = (Tokens*)p;
    for (int i = 0; i < t->rounds; i++) {
        if ((i & 7) == 0) ReleaseSemaphore(t->sem, 3, nullptr);
        else ReleaseSemaphore(t->sem, 1, nullptr);
        if ((i & 63) == 0) sched_yield();
    }
    return 0;
}

static DWORD WINAPI token_consumer(LPVOID p) {
    Tokens* t = (Tokens*)p;
    DWORD bad = 0;
    while (t->slots.fetch_add(1) < t->total)
        if (WaitForSingleObject(t->sem, 60000) != WAIT_OBJECT_0) bad++;
    return bad;
}

static DWORD WINAPI mutex_thread(LPVOID p) {
    Tokens* t = (Tokens*)p;
    for (int i = 0; i < t->rounds; i++) {
        if (WaitForSingleObject(t->mx, 60000) != WAIT_OBJECT_0) return 1;
        const uint64_t v = t->counter;
        if ((i & 255) == 0) sched_yield();
        t->counter = v + 1;
        ReleaseMutex(t->mx);
    }
    return 0;
}

struct Any {
    HANDLE ev[3] = {};
    HANDLE ack = nullptr;
    int rounds = 0;
    uint64_t seed = 0;
    std::atomic<int> wrong{0};
};

static DWORD WINAPI any_signaller(LPVOID p) {
    Any* a = (Any*)p;
    Rng r{a->seed};
    for (int i = 0; i < a->rounds; i++) {
        SetEvent(a->ev[r.below(3)]);
        if (WaitForSingleObject(a->ack, 60000) != WAIT_OBJECT_0) return 1;
    }
    return 0;
}

static DWORD WINAPI any_waiter(LPVOID p) {
    Any* a = (Any*)p;
    Rng r{a->seed};
    for (int i = 0; i < a->rounds; i++) {
        const DWORD want = r.below(3);
        const DWORD got = WaitForMultipleObjects(3, a->ev, FALSE, 60000);
        if (got != WAIT_OBJECT_0 + want) a->wrong++;
        SetEvent(a->ack);
    }
    return 0;
}

static DWORD WINAPI manual_waiter(LPVOID p) { return WaitForSingleObject((HANDLE)p, 60000) == WAIT_OBJECT_0 ? 1 : 0; }

static void test_waits(int s) {
    SECTION("events, semaphores, mutexes, wait-any");
    std::vector<HANDLE> hs;
    Pair pairs[4];
    for (Pair& p : pairs) {
        p.ping = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        p.pong = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        p.rounds = 5000 * s;
        hs.push_back(spawn(ping_thread, &p));
        hs.push_back(spawn(pong_thread, &p));
    }
    join_all(hs);
    uint64_t pings = 0;
    for (Pair& p : pairs) {
        pings += p.count;
        CHECK_EQ(WaitForSingleObject(p.ping, 0), WAIT_TIMEOUT);
        CHECK_EQ(WaitForSingleObject(p.pong, 0), WAIT_TIMEOUT);
        CloseHandle(p.ping);
        CloseHandle(p.pong);
    }
    CHECK_EQ(pings, 4ull * 5000 * s);
    note("event.pings", pings);

    Tokens t;
    t.rounds = 8000 * s;
    t.sem = CreateSemaphoreW(nullptr, 0, 0x7fffffff, nullptr);
    t.mx = CreateMutexW(nullptr, FALSE, nullptr);
    for (int i = 0; i < t.rounds; i++) t.total += (i & 7) == 0 ? 3 : 1;
    t.total *= 4;
    for (int i = 0; i < 4; i++) hs.push_back(spawn(token_consumer, &t));
    for (int i = 0; i < 4; i++) hs.push_back(spawn(token_producer, &t));
    DWORD bad = 0;
    for (HANDLE h : hs) {
        WaitForSingleObject(h, 120000);
        DWORD code = 0;
        GetExitCodeThread(h, &code);
        bad += code;
        CloseHandle(h);
    }
    hs.clear();
    CHECK_EQ(bad, 0);
    CHECK_EQ(WaitForSingleObject(t.sem, 0), WAIT_TIMEOUT);
    note("sem.total", (uint64_t)t.total);

    t.rounds = 10000 * s;
    for (int i = 0; i < 8; i++) hs.push_back(spawn(mutex_thread, &t));
    join_all(hs);
    CHECK_EQ(t.counter, 8ull * t.rounds);
    note("mutex.counter", t.counter);
    CloseHandle(t.sem);
    CloseHandle(t.mx);

    Any a;
    for (HANDLE& e : a.ev) e = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    a.ack = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    a.rounds = 4000 * s;
    a.seed = 0x1234567;
    hs.push_back(spawn(any_waiter, &a));
    hs.push_back(spawn(any_signaller, &a));
    join_all(hs);
    CHECK_EQ(a.wrong.load(), 0);
    for (HANDLE e : a.ev) CloseHandle(e);

    const uint64_t t0 = gta6rt_time_monotonic_ns();
    CHECK_EQ(WaitForSingleObject(a.ack, 30), WAIT_TIMEOUT);
    CHECK(t_ms_since(t0) >= 25);
    CloseHandle(a.ack);

    HANDLE manual = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    for (int i = 0; i < 8; i++) hs.push_back(spawn(manual_waiter, manual));
    Sleep(10);
    SetEvent(manual);
    DWORD woke = 0;
    for (HANDLE h : hs) {
        WaitForSingleObject(h, 60000);
        DWORD code = 0;
        GetExitCodeThread(h, &code);
        woke += code;
        CloseHandle(h);
    }
    hs.clear();
    CHECK_EQ(woke, 8);
    CloseHandle(manual);
}

struct Prio {
    int seen[7] = {};
    int cls[7] = {};
    int start_cls = 0;
    HANDLE go = nullptr, ready = nullptr;
    int late_cls = 0;
};

static DWORD WINAPI prio_self(LPVOID p) {
    Prio* c = (Prio*)p;
    c->start_cls = (int)qos_class_self();
    for (int i = 0; i < 7; i++) {
        if (!SetThreadPriority(GetCurrentThread(), kPrios[i])) return 1;
        c->seen[i] = GetThreadPriority(GetCurrentThread());
        c->cls[i] = (int)qos_class_self();
    }
    return 0;
}

static DWORD WINAPI prio_other(LPVOID p) {
    Prio* c = (Prio*)p;
    SetEvent(c->ready);
    WaitForSingleObject(c->go, 60000);
    Sleep(1);
    c->late_cls = (int)qos_class_self();
    return 0;
}

static void test_priority(int s) {
    SECTION("thread priorities and QoS classes");
    Prio c;
    join(spawn(prio_self, &c));
    uint64_t seen = 0;
    for (int i = 0; i < 7; i++) {
        CHECK_EQ(c.seen[i], kPrios[i]);
        seen = seen * 31 + (uint64_t)(c.seen[i] + 100);
    }
    note("prio.seen", seen);
    if (g_qos) {
        CHECK_EQ(c.cls[0], QOS_CLASS_UTILITY);
        CHECK_EQ(c.cls[1], QOS_CLASS_UTILITY);
        CHECK_EQ(c.cls[2], QOS_CLASS_DEFAULT);
        CHECK_EQ(c.cls[3], g_qos >= 2 ? QOS_CLASS_USER_INITIATED : QOS_CLASS_DEFAULT);
        CHECK_EQ(c.cls[4], QOS_CLASS_USER_INITIATED);
        CHECK_EQ(c.cls[5], QOS_CLASS_USER_INTERACTIVE);
        CHECK_EQ(c.cls[6], QOS_CLASS_USER_INTERACTIVE);
    } else {
        for (int i = 0; i < 7; i++) CHECK_EQ(c.cls[i], c.start_cls);
    }

    c.go = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    c.ready = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    HANDLE h = spawn(prio_other, &c);
    CHECK_EQ(WaitForSingleObject(c.ready, 60000), WAIT_OBJECT_0);
    CHECK(SetThreadPriority(h, THREAD_PRIORITY_HIGHEST));
    CHECK_EQ(GetThreadPriority(h), THREAD_PRIORITY_HIGHEST);
    CHECK(SetThreadPriority(h, THREAD_PRIORITY_LOWEST));
    CHECK_EQ(GetThreadPriority(h), THREAD_PRIORITY_LOWEST);
    SetEvent(c.go);
    join(h);
    if (g_qos) CHECK_EQ(c.late_cls, QOS_CLASS_UTILITY);
    CloseHandle(c.go);
    CloseHandle(c.ready);

    Locks l;
    InitializeCriticalSection(&l.cs);
    l.iters = 10000 * s;
    l.prio = 1;
    std::vector<HANDLE> hs;
    for (int i = 0; i < 8; i++) hs.push_back(spawn(cs_thread, &l));
    join_all(hs);
    CHECK_EQ(l.counter, 8ull * l.iters);
    note("prio.cs.counter", l.counter);
    DeleteCriticalSection(&l.cs);
}

static std::atomic<uint64_t> g_simple, g_work, g_slow, g_tree, g_timer, g_wait_obj, g_wait_timeout, g_blocked;
static HANDLE g_release, g_returned, g_hold;

static void WINAPI simple_cb(PTP_CALLBACK_INSTANCE, PVOID ctx) { g_simple += (uint64_t)(uintptr_t)ctx; }

static void WINAPI work_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_WORK) { g_work++; }

static void WINAPI slow_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_WORK) {
    usleep(300);
    g_slow++;
}

static void WINAPI tree_cb(PTP_CALLBACK_INSTANCE, PVOID ctx) {
    const uintptr_t depth = (uintptr_t)ctx;
    g_tree++;
    if (depth == 0) return;
    for (int i = 0; i < 3; i++) TrySubmitThreadpoolCallback(tree_cb, (PVOID)(depth - 1), nullptr);
}

static void WINAPI timer_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_TIMER) { g_timer++; }

static void WINAPI wait_cb(PTP_CALLBACK_INSTANCE, PVOID, PTP_WAIT, TP_WAIT_RESULT r) {
    if (r == WAIT_OBJECT_0) g_wait_obj++;
    else if (r == WAIT_TIMEOUT) g_wait_timeout++;
}

static void WINAPI blocked_cb(PTP_CALLBACK_INSTANCE, PVOID) {
    if (WaitForSingleObject(g_release, 60000) == WAIT_OBJECT_0) g_blocked++;
}

static void WINAPI release_cb(PTP_CALLBACK_INSTANCE inst, PVOID) {
    SetEventWhenCallbackReturns(inst, g_returned);
    SetEvent(g_release);
}

static void WINAPI detach_cb(PTP_CALLBACK_INSTANCE inst, PVOID, PTP_WORK) {
    DisassociateCurrentThreadFromCallback(inst);
    WaitForSingleObject(g_hold, 60000);
    g_work += 1000;
}

static DWORD WINAPI submit_thread(LPVOID p) {
    const int n = (int)(uintptr_t)p;
    for (int i = 0; i < n; i++) {
        TrySubmitThreadpoolCallback(simple_cb, (PVOID)1, nullptr);
        if ((i & 255) == 0) sched_yield();
    }
    return 0;
}

static DWORD WINAPI work_submit_thread(LPVOID p) {
    for (int i = 0; i < 500; i++) SubmitThreadpoolWork((PTP_WORK)p);
    return 0;
}

static FILETIME rel_ms(int ms) {
    LARGE_INTEGER due;
    due.QuadPart = -(LONGLONG)ms * 10000;
    return FILETIME{(DWORD)due.QuadPart, (DWORD)(due.QuadPart >> 32)};
}

static void test_pool(int s) {
    SECTION("thread pool: bursts, work objects, cancel, nesting, timers, waits, blocking callbacks");
    std::vector<HANDLE> hs;
    const int per = 5000 * s;
    for (int i = 0; i < 4; i++) hs.push_back(spawn(submit_thread, (LPVOID)(uintptr_t)per));
    join_all(hs);
    CHECK(settle([&] { return g_simple.load() == 4ull * per; }, 60000));
    CHECK_EQ(g_simple.load(), 4ull * per);
    note("pool.simple", g_simple.load());

    PTP_WORK w = CreateThreadpoolWork(work_cb, nullptr, nullptr);
    for (int round = 0; round < 20; round++) {
        for (int i = 0; i < 4; i++) hs.push_back(spawn(work_submit_thread, w));
        join_all(hs);
        WaitForThreadpoolWorkCallbacks(w, FALSE);
        CHECK_EQ(g_work.load(), 2000ull * (round + 1));
    }
    WaitForThreadpoolWorkCallbacks(w, FALSE);
    WaitForThreadpoolWorkCallbacks(w, TRUE);
    CloseThreadpoolWork(w);
    note("pool.work", g_work.load());

    PTP_WORK slow = CreateThreadpoolWork(slow_cb, nullptr, nullptr);
    for (int i = 0; i < 4000; i++) SubmitThreadpoolWork(slow);
    WaitForThreadpoolWorkCallbacks(slow, TRUE);
    const uint64_t ran = g_slow.load();
    CHECK(ran <= 4000);
    Sleep(30);
    CHECK_EQ(g_slow.load(), ran);
    for (int i = 0; i < 64; i++) SubmitThreadpoolWork(slow);
    WaitForThreadpoolWorkCallbacks(slow, FALSE);
    CHECK_EQ(g_slow.load(), ran + 64);
    CloseThreadpoolWork(slow);

    TrySubmitThreadpoolCallback(tree_cb, (PVOID)7, nullptr);
    CHECK(settle([&] { return g_tree.load() == 3280; }, 60000));
    Sleep(5);
    CHECK_EQ(g_tree.load(), 3280);
    note("pool.tree", g_tree.load());

    PTP_TIMER t = CreateThreadpoolTimer(timer_cb, nullptr, nullptr);
    FILETIME ft = rel_ms(10);
    SetThreadpoolTimer(t, &ft, 0, 0);
    CHECK(IsThreadpoolTimerSet(t));
    CHECK(settle([&] { return g_timer.load() == 1; }, 5000));
    Sleep(40);
    CHECK_EQ(g_timer.load(), 1);
    ft = rel_ms(5);
    SetThreadpoolTimer(t, &ft, 5, 0);
    Sleep(150);
    SetThreadpoolTimer(t, nullptr, 0, 0);
    WaitForThreadpoolTimerCallbacks(t, TRUE);
    const uint64_t fired = g_timer.load();
    CHECK(fired >= 8);
    CHECK(!IsThreadpoolTimerSet(t));
    Sleep(40);
    CHECK_EQ(g_timer.load(), fired);
    CloseThreadpoolTimer(t);

    HANDLE ev = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    PTP_WAIT pw = CreateThreadpoolWait(wait_cb, nullptr, nullptr);
    for (int i = 1; i <= 20; i++) {
        SetThreadpoolWait(pw, ev, nullptr);
        SetEvent(ev);
        CHECK(settle([&] { return g_wait_obj.load() == (uint64_t)i; }, 5000));
    }
    ft = rel_ms(30);
    SetThreadpoolWait(pw, ev, &ft);
    const uint64_t t0 = gta6rt_time_monotonic_ns();
    CHECK(settle([&] { return g_wait_timeout.load() == 1; }, 5000));
    CHECK(t_ms_since(t0) >= 20);
    WaitForThreadpoolWaitCallbacks(pw, FALSE);
    CHECK_EQ(g_wait_obj.load(), 20);
    CloseThreadpoolWait(pw);
    CloseHandle(ev);

    g_release = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    g_returned = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    for (int i = 0; i < 12; i++) TrySubmitThreadpoolCallback(blocked_cb, nullptr, nullptr);
    Sleep(20);
    CHECK_EQ(g_blocked.load(), 0);
    TrySubmitThreadpoolCallback(release_cb, nullptr, nullptr);
    CHECK_EQ(WaitForSingleObject(g_returned, 60000), WAIT_OBJECT_0);
    CHECK(settle([&] { return g_blocked.load() == 12; }, 60000));
    CloseHandle(g_release);
    CloseHandle(g_returned);

    g_hold = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    const uint64_t before = g_work.load();
    PTP_WORK d = CreateThreadpoolWork(detach_cb, nullptr, nullptr);
    SubmitThreadpoolWork(d);
    WaitForThreadpoolWorkCallbacks(d, FALSE);
    CHECK_EQ(g_work.load(), before);
    SetEvent(g_hold);
    CHECK(settle([&] { return g_work.load() == before + 1000; }, 60000));
    CloseThreadpoolWork(d);
    CloseHandle(g_hold);
}

static const size_t kFileSize = (3u << 20) + 12345;

static void write_pattern(const char* name, uint64_t salt, size_t size) {
    std::vector<unsigned char> buf(size);
    fill_pat(buf.data(), salt, size);
    FILE* f = fopen((g_tmp + "/root/c/" + name).c_str(), "wb");
    CHECK(f != nullptr);
    if (!f) return;
    CHECK_EQ(fwrite(buf.data(), 1, size, f), size);
    fclose(f);
}

struct Reads {
    HANDLE h = nullptr;
    uint64_t seed = 0;
    int rounds = 0;
    bool overlapped = false;
    std::atomic<int> bad{0};
};

static DWORD WINAPI positioned_reads(LPVOID p) {
    Reads* c = (Reads*)p;
    Rng r{c->seed};
    std::vector<unsigned char> buf(70000);
    HANDLE ev = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    for (int i = 0; i < c->rounds; i++) {
        const uint32_t kind = r.below(10);
        const size_t n = kind == 0 ? 40000 + r.below(30000) : 1 + r.below(kind < 6 ? 200 : 6000);
        const uint64_t off = kind < 4 ? r.below((uint32_t)kFileSize) : (uint64_t)r.below(64) * 4096 + r.below(4096);
        const size_t want = off >= kFileSize ? 0 : std::min<uint64_t>(n, kFileSize - off);
        OVERLAPPED ov = {};
        ov.Offset = (DWORD)off;
        ov.hEvent = c->overlapped ? ev : nullptr;
        DWORD got = 0;
        BOOL ok = ReadFile(c->h, buf.data(), (DWORD)n, c->overlapped ? nullptr : &got, &ov);
        if (c->overlapped) {
            if (ok || GetLastError() != ERROR_IO_PENDING) c->bad++;
            ok = GetOverlappedResult(c->h, &ov, &got, TRUE);
        }
        if (want == 0) {
            if (ok || GetLastError() != ERROR_HANDLE_EOF || got != 0) c->bad++;
        } else if (!ok || got != want || !is_pat(buf.data(), off, want)) {
            c->bad++;
        }
    }
    CloseHandle(ev);
    return 0;
}

static std::atomic<int> g_apc_runs;
static std::atomic<uint64_t> g_apc_bytes;

static void WINAPI io_routine(DWORD err, DWORD bytes, LPOVERLAPPED) {
    if (err == 0) g_apc_runs++;
    g_apc_bytes += bytes;
}

static void test_files(int s) {
    SECTION("file reads: sequential, positioned, overlapped, EOF, invalidation");
    write_pattern("fast.bin", 0, kFileSize);
    HANDLE h = CreateFileW(u"C:\\fast.bin", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                           nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    LARGE_INTEGER size = {};
    CHECK(GetFileSizeEx(h, &size));
    CHECK_EQ(size.QuadPart, kFileSize);
    CHECK_EQ(GetFileSize(h, nullptr), kFileSize);
    CHECK_EQ(GetFileType(h), FILE_TYPE_DISK);

    std::vector<unsigned char> buf(1 << 20);
    Rng r{0xfeedbeef};
    uint64_t pos = 0, digest = 14695981039346656037ull, calls = 0;
    for (;;) {
        const size_t n = 1 + r.below(r.below(8) == 0 ? 50000 : 3000);
        DWORD got = 0;
        CHECK(ReadFile(h, buf.data(), (DWORD)n, &got, nullptr));
        calls++;
        if (got == 0) break;
        if (!is_pat(buf.data(), pos, got)) {
            CHECK(false);
            break;
        }
        CHECK_EQ(got, std::min<uint64_t>(n, kFileSize - pos));
        digest = fnv(digest, buf.data(), got);
        pos += got;
    }
    CHECK_EQ(pos, kFileSize);
    note("file.seq.digest", digest);
    note("file.seq.calls", calls);
    DWORD got = 7;
    CHECK(ReadFile(h, buf.data(), 100, &got, nullptr));
    CHECK_EQ(got, 0);

    LARGE_INTEGER to = {}, at = {};
    to.QuadPart = -100;
    CHECK(SetFilePointerEx(h, to, &at, FILE_END));
    CHECK_EQ(at.QuadPart, kFileSize - 100);
    CHECK(ReadFile(h, buf.data(), 500, &got, nullptr));
    CHECK_EQ(got, 100);
    CHECK(is_pat(buf.data(), kFileSize - 100, 100));
    to.QuadPart = 0;
    CHECK(SetFilePointerEx(h, to, &at, FILE_CURRENT));
    CHECK_EQ(at.QuadPart, kFileSize);

    digest = 14695981039346656037ull;
    for (int i = 0; i < 4000 * s; i++) {
        const uint64_t off = r.below((uint32_t)kFileSize + 5000);
        const size_t n = 1 + r.below(5000);
        to.QuadPart = (LONGLONG)off;
        CHECK(SetFilePointerEx(h, to, nullptr, FILE_BEGIN));
        got = 0;
        const BOOL ok = ReadFile(h, buf.data(), (DWORD)n, &got, nullptr);
        const size_t want = off >= kFileSize ? 0 : std::min<uint64_t>(n, kFileSize - off);
        if (!ok || got != want || !is_pat(buf.data(), off, want)) {
            CHECK(false);
            break;
        }
        digest = fnv(digest, buf.data(), got);
        digest = fnv(digest, &got, sizeof got);
    }
    note("file.random.digest", digest);

    std::vector<HANDLE> hs;
    Reads sync_reads;
    sync_reads.h = h;
    sync_reads.rounds = 3000 * s;
    sync_reads.seed = 77;
    for (int i = 0; i < 8; i++) hs.push_back(spawn(positioned_reads, &sync_reads));
    join_all(hs);
    CHECK_EQ(sync_reads.bad.load(), 0);

    HANDLE o = CreateFileW(u"C:\\fast.bin", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OVERLAPPED, nullptr);
    CHECK(o != INVALID_HANDLE_VALUE);
    Reads async_reads;
    async_reads.h = o;
    async_reads.rounds = 2000 * s;
    async_reads.seed = 99;
    async_reads.overlapped = true;
    for (int i = 0; i < 8; i++) hs.push_back(spawn(positioned_reads, &async_reads));
    join_all(hs);
    CHECK_EQ(async_reads.bad.load(), 0);

    for (int i = 0; i < 40; i++) {
        OVERLAPPED ro = {};
        ro.Offset = (DWORD)(i * 300);
        CHECK(ReadFileEx(o, buf.data() + i * 512, 256, &ro, io_routine));
        CHECK(settle([&] { return SleepEx(0, TRUE) == WAIT_IO_COMPLETION || g_apc_runs.load() == i + 1; }, 5000));
        CHECK(settle([&] { return g_apc_runs.load() == i + 1; }, 5000));
        CHECK(is_pat(buf.data() + i * 512, (uint64_t)i * 300, 256));
    }
    CHECK_EQ(g_apc_bytes.load(), 40 * 256);
    note("file.apc.bytes", g_apc_bytes.load());

    HANDLE port = CreateIoCompletionPort(o, nullptr, 0xC0DE, 0);
    CHECK(port != nullptr);
    OVERLAPPED po[32];
    for (int i = 0; i < 32; i++) {
        memset(&po[i], 0, sizeof po[i]);
        po[i].Offset = (DWORD)(i * 1000);
        CHECK(!ReadFile(o, buf.data() + i * 2048, 1500, nullptr, &po[i]));
        CHECK_EQ(GetLastError(), ERROR_IO_PENDING);
    }
    uint64_t packets = 0, packet_bytes = 0;
    for (int i = 0; i < 32; i++) {
        DWORD bytes = 0;
        ULONG_PTR key = 0;
        LPOVERLAPPED done = nullptr;
        if (!GetQueuedCompletionStatus(port, &bytes, &key, &done, 10000)) break;
        CHECK_EQ(key, 0xC0DE);
        CHECK(done >= &po[0] && done <= &po[31]);
        packets++;
        packet_bytes += bytes;
    }
    CHECK_EQ(packets, 32);
    CHECK_EQ(packet_bytes, 32 * 1500);
    for (int i = 0; i < 32; i++) CHECK(is_pat(buf.data() + i * 2048, (uint64_t)i * 1000, 1500));
    DWORD bytes = 0;
    ULONG_PTR key = 0;
    LPOVERLAPPED none = nullptr;
    CHECK(!GetQueuedCompletionStatus(port, &bytes, &key, &none, 20));
    CloseHandle(port);
    CloseHandle(o);

    to.QuadPart = 8192;
    CHECK(SetFilePointerEx(h, to, nullptr, FILE_BEGIN));
    CHECK(ReadFile(h, buf.data(), 1000, &got, nullptr));
    CHECK(is_pat(buf.data(), 8192, 1000));
    HANDLE w = CreateFileW(u"C:\\fast.bin", GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_EXISTING, 0, nullptr);
    CHECK(w != INVALID_HANDLE_VALUE);
    std::vector<unsigned char> fresh(4096, 0xA5);
    to.QuadPart = 8192;
    CHECK(SetFilePointerEx(w, to, nullptr, FILE_BEGIN));
    CHECK(WriteFile(w, fresh.data(), 4096, &got, nullptr));
    CHECK(SetFilePointerEx(h, to, nullptr, FILE_BEGIN));
    CHECK(ReadFile(h, buf.data(), 1000, &got, nullptr));
    CHECK_EQ(got, 1000);
    CHECK(buf[0] == 0xA5 && buf[999] == 0xA5);
    to.QuadPart = 100000;
    CHECK(SetFilePointerEx(w, to, nullptr, FILE_BEGIN));
    CHECK(SetEndOfFile(w));
    CloseHandle(w);
    CHECK(GetFileSizeEx(h, &size));
    CHECK_EQ(size.QuadPart, 100000);
    to.QuadPart = 0;
    CHECK(SetFilePointerEx(h, to, &at, FILE_END));
    CHECK_EQ(at.QuadPart, 100000);
    to.QuadPart = 99990;
    CHECK(SetFilePointerEx(h, to, nullptr, FILE_BEGIN));
    CHECK(ReadFile(h, buf.data(), 100, &got, nullptr));
    CHECK_EQ(got, 10);
    CHECK(ReadFile(h, buf.data(), 100, &got, nullptr));
    CHECK_EQ(got, 0);
    CloseHandle(h);

    write_pattern("copy_src.bin", 5000, 200000);
    write_pattern("copy_dst.bin", 0, 200000);
    h = CreateFileW(u"C:\\copy_dst.bin", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING, 0,
                    nullptr);
    CHECK(h != INVALID_HANDLE_VALUE);
    CHECK(ReadFile(h, buf.data(), 2000, &got, nullptr));
    CHECK(is_pat(buf.data(), 0, 2000));
    CHECK(CopyFileW(u"C:\\copy_src.bin", u"C:\\copy_dst.bin", FALSE));
    to.QuadPart = 0;
    CHECK(SetFilePointerEx(h, to, nullptr, FILE_BEGIN));
    CHECK(ReadFile(h, buf.data(), 2000, &got, nullptr));
    note("file.copy.got", got);
    note("file.copy.digest", fnv(14695981039346656037ull, buf.data(), got));
    CHECK(GetFileSizeEx(h, &size));
    note("file.copy.size", (uint64_t)size.QuadPart);
    HANDLE again = CreateFileW(u"C:\\copy_dst.bin", GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr);
    CHECK(again != INVALID_HANDLE_VALUE);
    CHECK(ReadFile(again, buf.data(), 3000, &got, nullptr));
    CHECK_EQ(got, 3000);
    CHECK(is_pat(buf.data(), 5000, 3000));
    CloseHandle(again);
    CloseHandle(h);
}

struct VmWork {
    uint64_t seed = 0;
    int rounds = 0;
    std::atomic<int> bad{0};
};

static DWORD WINAPI vm_thread(LPVOID p) {
    VmWork* c = (VmWork*)p;
    Rng r{c->seed};
    const size_t kRegion = 2u << 20;
    char* base = (char*)VirtualAlloc(nullptr, kRegion, MEM_RESERVE, PAGE_NOACCESS);
    if (!base) {
        c->bad++;
        return 0;
    }
    for (int i = 0; i < c->rounds; i++) {
        const size_t off = (size_t)r.below(400) * 4096;
        const size_t len = (size_t)(1 + r.below(40)) * 4096;
        char* p0 = (char*)VirtualAlloc(base + off, len, MEM_COMMIT, (i & 7) == 7 ? PAGE_READONLY : PAGE_READWRITE);
        if (p0 != base + off || !all_zero(p0, len)) {
            c->bad++;
            break;
        }
        if ((i & 7) == 7) {
            DWORD old = 0;
            if (!VirtualProtect(p0, len, PAGE_READWRITE, &old) || old != PAGE_READONLY) c->bad++;
        }
        fill_pat(p0, off + (uint64_t)i, len);
        if ((i & 3) == 0) {
            if (VirtualAlloc(p0, len, MEM_COMMIT, PAGE_READWRITE) != p0) c->bad++;
        }
        if (!is_pat(p0, off + (uint64_t)i, len)) c->bad++;
        if (!VirtualFree(p0, len, MEM_DECOMMIT)) c->bad++;
    }
    if (!VirtualFree(base, 0, MEM_RELEASE)) c->bad++;
    return 0;
}

static uint64_t query_digest(uint64_t h, char* base, size_t size) {
    size_t off = 0;
    while (off < size) {
        MEMORY_BASIC_INFORMATION mbi = {};
        if (!VirtualQuery(base + off, &mbi, sizeof mbi)) break;
        const uint64_t row[4] = {(uint64_t)((char*)mbi.BaseAddress - base), (uint64_t)mbi.RegionSize, mbi.State,
                                 mbi.State == MEM_COMMIT ? mbi.Protect : 0};
        h = fnv(h, row, sizeof row);
        off += mbi.RegionSize;
    }
    return h;
}

static void test_vm(int s) {
    SECTION("virtual memory: redundant commits, recommit zeroing, protection, queries");
    const size_t kRegion = 4u << 20;
    char* base = (char*)VirtualAlloc(nullptr, kRegion, MEM_RESERVE, PAGE_NOACCESS);
    CHECK(base != nullptr);
    uint64_t digest = 14695981039346656037ull;
    char* p = (char*)VirtualAlloc(base + 0x10000, 0x40000, MEM_COMMIT, PAGE_READWRITE);
    CHECK(p == base + 0x10000);
    CHECK(all_zero(p, 0x40000));
    fill_pat(p, 1, 0x40000);
    CHECK(VirtualAlloc(p, 0x40000, MEM_COMMIT, PAGE_READWRITE) == p);
    CHECK(is_pat(p, 1, 0x40000));
    CHECK(VirtualAlloc(p + 0x20000, 0x40000, MEM_COMMIT, PAGE_READWRITE) == p + 0x20000);
    CHECK(is_pat(p, 1, 0x40000));
    CHECK(all_zero(p + 0x40000, 0x20000));
    digest = query_digest(digest, base, kRegion);

    DWORD old = 0;
    CHECK(VirtualProtect(p, 0x1000, PAGE_READWRITE, &old));
    CHECK_EQ(old, PAGE_READWRITE);
    CHECK(VirtualProtect(p, 0x2000, PAGE_READONLY, &old));
    CHECK_EQ(old, PAGE_READWRITE);
    CHECK(is_pat(p, 1, 0x2000));
    digest = query_digest(digest, base, kRegion);
    CHECK(VirtualProtect(p, 0x2000, PAGE_READONLY, &old));
    CHECK_EQ(old, PAGE_READONLY);
    CHECK(VirtualProtect(p, 0x2000, PAGE_READWRITE, &old));
    CHECK_EQ(old, PAGE_READONLY);
    p[0] = pat(1);
    CHECK(is_pat(p, 1, 0x40000));

    CHECK(VirtualFree(p + 0x8000, 0x10000, MEM_DECOMMIT));
    MEMORY_BASIC_INFORMATION mbi = {};
    CHECK(VirtualQuery(p + 0x8000, &mbi, sizeof mbi));
    CHECK_EQ(mbi.State, MEM_RESERVE);
    CHECK_EQ(mbi.RegionSize, 0x10000);
    digest = query_digest(digest, base, kRegion);
    CHECK(VirtualAlloc(p + 0x8000, 0x10000, MEM_COMMIT, PAGE_READWRITE) == p + 0x8000);
    CHECK(all_zero(p + 0x8000, 0x10000));
    CHECK(is_pat(p, 1, 0x8000));
    CHECK(is_pat(p + 0x18000, 1 + 0x18000, 0x28000));

    fill_pat(p + 0x8000, 9, 0x10000);
    CHECK(VirtualFree(p + 0x8000, 0x10000, MEM_DECOMMIT));
    CHECK(VirtualAlloc(p + 0x8000, 0x10000, MEM_COMMIT, PAGE_READONLY) == p + 0x8000);
    CHECK(all_zero(p + 0x8000, 0x10000));
    CHECK(VirtualFree(p + 0x8000, 0x10000, MEM_DECOMMIT));
    CHECK(VirtualAlloc(p + 0x4000, 0x8000, MEM_COMMIT, PAGE_READWRITE) == p + 0x4000);
    CHECK(is_pat(p, 1, 0x8000));
    CHECK(all_zero(p + 0x8000, 0x4000));
    digest = query_digest(digest, base, kRegion);
    CHECK(VirtualFree(base, kRegion, MEM_DECOMMIT));
    digest = query_digest(digest, base, kRegion);

    int bad = 0;
    Rng r{0xabcdef};
    for (int i = 0; i < 400 * s; i++) {
        const size_t off = (size_t)r.below(900) * 4096;
        const size_t len = (size_t)(1 + r.below(32)) * 4096;
        char* q = (char*)VirtualAlloc(base + off, len, MEM_COMMIT, PAGE_READWRITE);
        if (q != base + off || !all_zero(q, len)) bad++;
        memset(q, 0x5A, len);
        if (!VirtualFree(q, len, MEM_DECOMMIT)) bad++;
    }
    CHECK_EQ(bad, 0);

    const size_t kBig = 3u << 20;
    char* big = (char*)VirtualAlloc(base, kBig, MEM_COMMIT, PAGE_READWRITE);
    CHECK(big == base);
    CHECK(all_zero(big, kBig));
    memset(big, 0x77, kBig);
    CHECK(VirtualFree(big, kBig, MEM_DECOMMIT));
    CHECK(VirtualAlloc(base, kBig, MEM_COMMIT, PAGE_READWRITE) == base);
    CHECK(all_zero(big, kBig));
    memset(big, 0x33, 0x20000);
    CHECK(VirtualFree(big, 0x20000, MEM_DECOMMIT));
    digest = query_digest(digest, base, kRegion);
    CHECK(VirtualFree(base, 0, MEM_RELEASE));
    note("vm.query.digest", digest);

    char* again = (char*)VirtualAlloc(nullptr, kRegion, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    CHECK(again != nullptr);
    CHECK(all_zero(again, kRegion));
    CHECK(VirtualFree(again, 0, MEM_RELEASE));

    VmWork work[6];
    std::vector<HANDLE> hs;
    for (int i = 0; i < 6; i++) {
        work[i].seed = 1000 + (uint64_t)i;
        work[i].rounds = 500 * s;
        hs.push_back(spawn(vm_thread, &work[i]));
    }
    join_all(hs);
    for (VmWork& w : work) CHECK_EQ(w.bad.load(), 0);
}

struct HeapWork {
    uint64_t seed = 0;
    int rounds = 0;
    std::atomic<int> bad{0};
    void* handoff[256] = {};
    HANDLE filled = nullptr;
};

static bool heap_block_ok(void* p, size_t n, bool zeroed) {
    if (!p) return false;
    const size_t usable = HeapSize(GetProcessHeap(), 0, p);
    if (usable < n || usable == (SIZE_T)-1) return false;
    if (zeroed && !all_zero(p, n)) return false;
    return all_zero((char*)p + n, usable - n);
}

static DWORD WINAPI heap_thread(LPVOID p) {
    HeapWork* c = (HeapWork*)p;
    Rng r{c->seed};
    HANDLE heap = GetProcessHeap();
    void* live[64] = {};
    size_t size[64] = {};
    for (int i = 0; i < c->rounds; i++) {
        const uint32_t k = r.below(64);
        if (live[k]) {
            if (!is_pat(live[k], c->seed + k, size[k])) c->bad++;
            if (!HeapFree(heap, 0, live[k])) c->bad++;
            live[k] = nullptr;
            continue;
        }
        const size_t n = r.below(8) == 0 ? r.below(5000) : r.below(1100);
        const bool zeroed = (r.next() & 1) != 0;
        void* b = HeapAlloc(heap, zeroed ? HEAP_ZERO_MEMORY : 0, n);
        if (!heap_block_ok(b, n, zeroed)) {
            c->bad++;
            continue;
        }
        fill_pat(b, c->seed + k, n);
        live[k] = b;
        size[k] = n;
    }
    for (int k = 0; k < 64; k++)
        if (live[k]) HeapFree(heap, 0, live[k]);
    return 0;
}

static DWORD WINAPI heap_giver(LPVOID p) {
    HeapWork* c = (HeapWork*)p;
    for (int i = 0; i < 256; i++) {
        c->handoff[i] = HeapAlloc(GetProcessHeap(), 0, 24 + (size_t)i * 3);
        memset(c->handoff[i], 0xEE, 24 + (size_t)i * 3);
    }
    SetEvent(c->filled);
    return 0;
}

static void test_heap(int s) {
    SECTION("heap: zeroing, slack, cross-thread frees, churn");
    HANDLE heap = GetProcessHeap();
    int bad = 0;
    for (int round = 0; round < 3; round++)
        for (size_t n = 0; n <= 1100; n += 1 + n / 37) {
            void* a = HeapAlloc(heap, 0, n);
            if (!heap_block_ok(a, n, false)) bad++;
            memset(a, 0xCC, HeapSize(heap, 0, a));
            HeapFree(heap, 0, a);
            void* z = HeapAlloc(heap, HEAP_ZERO_MEMORY, n);
            if (!heap_block_ok(z, n, true)) bad++;
            memset(z, 0xDD, n);
            void* g = HeapReAlloc(heap, HEAP_ZERO_MEMORY, z, n + 300);
            if (!g || !all_zero((char*)g + n, 300)) bad++;
            HeapFree(heap, 0, g);
        }
    CHECK_EQ(bad, 0);
    CHECK(HeapFree(heap, 0, nullptr));
    void* host = malloc(48);
    CHECK(HeapFree(heap, 0, host));
    void* mine = HeapAlloc(heap, 0, 48);
    CHECK(mine != nullptr);
    free(mine);

    HeapWork give;
    give.filled = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    join(spawn(heap_giver, &give));
    CHECK_EQ(WaitForSingleObject(give.filled, 0), WAIT_OBJECT_0);
    for (int i = 0; i < 256; i++) {
        CHECK(((unsigned char*)give.handoff[i])[0] == 0xEE);
        HeapFree(heap, 0, give.handoff[i]);
    }
    CloseHandle(give.filled);

    HeapWork work[8];
    std::vector<HANDLE> hs;
    for (int i = 0; i < 8; i++) {
        work[i].seed = 500 + (uint64_t)i;
        work[i].rounds = 40000 * s;
        hs.push_back(spawn(heap_thread, &work[i]));
    }
    join_all(hs);
    for (HeapWork& w : work) CHECK_EQ(w.bad.load(), 0);
    note("heap.rounds", 8ull * 40000 * s);
}

struct ModWork {
    std::atomic<bool> stop{false};
    std::atomic<int> bad{0};
    std::atomic<uint64_t> lookups{0};
    gta6rt_module* a = nullptr;
    gta6rt_module* b = nullptr;
};

static DWORD WINAPI mod_thread(LPVOID p) {
    ModWork* c = (ModWork*)p;
    uint64_t n = 0;
    while (!c->stop.load()) {
        if (gta6rt_module_find_by_address(0x51000000ull + 0x123) != c->a) c->bad++;
        if (gta6rt_module_find_by_address(0x52000000ull + 0xFFFF) != c->b) c->bad++;
        if (gta6rt_module_find_by_address(0x52000000ull + 0x10000) != nullptr) c->bad++;
        if (gta6rt_module_find_by_base(0x52000000ull) != c->b) c->bad++;
        if (gta6rt_module_find_by_address(0x50FFFFFFull) != nullptr) c->bad++;
        gta6rt_module_find_by_address(0x53000000ull + 5);
        n++;
    }
    c->lookups += n;
    return 0;
}

static void test_modules(int s) {
    SECTION("module table lookups during registration");
    ModWork c;
    gta6rt_module_desc da = {"fast_a.dll", nullptr, GTA6RT_MODULE_HOST_SHIM, 0x51000000ull, 0x1000, nullptr, nullptr};
    gta6rt_module_desc db = {"fast_b.dll", nullptr, GTA6RT_MODULE_HOST_SHIM, 0x52000000ull, 0x10000, nullptr, nullptr};
    gta6rt_module_desc dt = {"fast_t.dll", nullptr, GTA6RT_MODULE_HOST_SHIM, 0x53000000ull, 0x1000, nullptr, nullptr};
    CHECK_EQ(gta6rt_module_register(&da, &c.a), GTA6RT_OK);
    CHECK_EQ(gta6rt_module_register(&db, &c.b), GTA6RT_OK);
    CHECK(gta6rt_module_find_by_address(0x51000000ull) == c.a);
    CHECK(gta6rt_module_find_by_address(0x51000FFFull) == c.a);
    CHECK(gta6rt_module_find_by_address(0x51001000ull) == nullptr);
    CHECK(gta6rt_module_find_by_base(0x51000000ull) == c.a);
    CHECK(gta6rt_module_find_by_base(0x51000001ull) == nullptr);
    std::vector<HANDLE> hs;
    for (int i = 0; i < 6; i++) hs.push_back(spawn(mod_thread, &c));
    int churn_bad = 0;
    for (int i = 0; i < 2000 * s; i++) {
        gta6rt_module* t = nullptr;
        if (gta6rt_module_register(&dt, &t) != GTA6RT_OK) churn_bad++;
        if (gta6rt_module_find_by_address(0x53000000ull) != t) churn_bad++;
        if (gta6rt_module_unregister(t) != GTA6RT_OK) churn_bad++;
        if (gta6rt_module_find_by_address(0x53000000ull) != nullptr) churn_bad++;
    }
    c.stop = true;
    join_all(hs);
    CHECK_EQ(churn_bad, 0);
    CHECK_EQ(c.bad.load(), 0);
    CHECK(c.lookups.load() > 0);
    CHECK_EQ(gta6rt_module_unregister(c.a), GTA6RT_OK);
    CHECK(gta6rt_module_find_by_address(0x51000000ull) == nullptr);
    CHECK(gta6rt_module_find_by_address(0x52000000ull) == c.b);
    CHECK_EQ(gta6rt_module_unregister(c.b), GTA6RT_OK);
    CHECK(gta6rt_module_find_by_base(0x52000000ull) == nullptr);
    note("mod.churn", 2000ull * s);
}

struct Mode {
    const char* name;
    const char* env[10];
};

static const Mode kModes[] = {
    {"off", {}},
    {"sync", {"GTA6RT_OS_SYNC_DIRECT"}},
    {"spin", {"GTA6RT_OS_SPIN_ADAPTIVE"}},
    {"sync+spin", {"GTA6RT_OS_SYNC_DIRECT", "GTA6RT_OS_SPIN_ADAPTIVE"}},
    {"waitspin", {"GTA6RT_OS_WAIT_SPIN"}},
    {"qos1", {"GTA6RT_OS_THREAD_QOS"}},
    {"qos2", {"GTA6RT_OS_THREAD_QOS=2"}},
    {"steal", {"GTA6RT_OS_TP_STEAL"}},
    {"fcache", {"GTA6RT_OS_FILE_CACHE", "GTA6RT_OS_FILE_RDADVISE"}},
    {"vm", {"GTA6RT_OS_VM_FAST"}},
    {"heap", {"GTA6RT_OS_HEAP_CACHE"}},
    {"modsnap", {"GTA6RT_OS_MODULE_SNAPSHOT"}},
    {"trim", {"GTA6RT_OS_TIMER_TRIM"}},
    {"tadapt", {"GTA6RT_OS_TIMER_TRIM", "GTA6RT_OS_TIMER_ADAPT"}},
    {"all",
     {"GTA6RT_OS_SYNC_DIRECT", "GTA6RT_OS_SPIN_ADAPTIVE", "GTA6RT_OS_WAIT_SPIN", "GTA6RT_OS_THREAD_QOS=2",
      "GTA6RT_OS_TP_STEAL", "GTA6RT_OS_FILE_CACHE"}},
    {"all2", {"GTA6RT_OS_VM_FAST", "GTA6RT_OS_HEAP_CACHE", "GTA6RT_OS_WAKE_ONE", "GTA6RT_OS_MODULE_SNAPSHOT",
              "GTA6RT_OS_SYNC_DIRECT", "GTA6RT_OS_TP_STEAL", "GTA6RT_OS_TIMER_TRIM", "GTA6RT_OS_TIMER_ADAPT",
              "GTA6RT_OS_THREAD_QOS"}},
};

static const char* const kSwitches[] = {"GTA6RT_OS_SYNC_DIRECT", "GTA6RT_OS_SPIN_ADAPTIVE", "GTA6RT_OS_WAIT_SPIN",
                                        "GTA6RT_OS_THREAD_QOS",  "GTA6RT_OS_TP_STEAL",      "GTA6RT_OS_FILE_CACHE",
                                        "GTA6RT_OS_FILE_RDADVISE", "GTA6RT_OS_VM_FAST",     "GTA6RT_OS_HEAP_CACHE",
                                        "GTA6RT_OS_MODULE_SNAPSHOT", "GTA6RT_OS_WAKE_ONE",  "GTA6RT_OS_TIMER_ADAPT",
                                        "GTA6RT_OS_TIMER_TRIM"};

static void apply_mode(const Mode& m) {
    for (const char* name : kSwitches) unsetenv(name);
    for (const char* e : m.env) {
        if (!e) break;
        std::string name(e), value("1");
        const size_t eq = name.find('=');
        if (eq != std::string::npos) {
            value = name.substr(eq + 1);
            name.resize(eq);
        }
        setenv(name.c_str(), value.c_str(), 1);
    }
}

static int run_mode(const char* self, const char* mode, const std::string& digest) {
    char* argv[] = {(char*)self, (char*)mode, (char*)digest.c_str(), (char*)g_tmp.c_str(), nullptr};
    pid_t pid;
    if (posix_spawn(&pid, self, nullptr, nullptr, argv, environ) != 0) return 1;
    int st = 0;
    while (waitpid(pid, &st, 0) < 0) {
    }
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}

static std::string slurp(const std::string& path) {
    std::string out;
    if (FILE* f = fopen(path.c_str(), "r")) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) out.append(buf, n);
        fclose(f);
    }
    return out;
}

int main(int argc, char** argv) {
    if (const char* e = getenv("GTA6RT_TEST_SCALE")) g_scale = atoi(e) > 0 ? atoi(e) : 1;
    if (argc < 4) {
        char tmpl[1024];
        const char* td = getenv("TMPDIR");
        snprintf(tmpl, sizeof tmpl, "%s/gta6rt_os_fast_XXXXXX", td && *td ? td : "/tmp");
        if (!mkdtemp(tmpl)) {
            perror("mkdtemp");
            return 1;
        }
        char real[1024];
        g_tmp = realpath(tmpl, real) ? real : tmpl;
        int failed = 0;
        std::string base;
        for (const Mode& m : kModes) {
            if (argc == 2 && strcmp(argv[1], m.name) != 0 && strcmp(m.name, "off") != 0) continue;
            const std::string digest = g_tmp + "/digest." + m.name;
            const int rc = run_mode(argv[0], m.name, digest);
            const std::string text = slurp(digest);
            if (!strcmp(m.name, "off")) base = text;
            const bool same = !text.empty() && text == base;
            printf("os_test_fast %-10s rc=%d digest %s\n", m.name, rc, same ? "same" : "DIFFERENT");
            if (rc || !same) failed++;
        }
        std::string cmd = "rm -rf '" + g_tmp + "'";
        if (system(cmd.c_str()) != 0) fprintf(stderr, "cleanup of %s failed\n", g_tmp.c_str());
        printf("os_test_fast: %s (%d modes failed)\n", failed ? "FAIL" : "PASS", failed);
        return failed ? 1 : 0;
    }
    g_mode = argv[1];
    for (const Mode& m : kModes)
        if (!strcmp(m.name, g_mode)) apply_mode(m);
    if (const char* e = getenv("GTA6RT_OS_THREAD_QOS")) g_qos = atoi(e);
    if (const char* e = getenv("GTA6RT_OS_TIMER_ADAPT")) g_adapt = atoi(e) != 0;
    g_digest = fopen(argv[2], "w");
    g_tmp = std::string(argv[3]) + "/" + g_mode;
    mkdir(g_tmp.c_str(), 0755);
    mkdir((g_tmp + "/root").c_str(), 0755);
    mkdir((g_tmp + "/root/c").c_str(), 0755);
    gta6rt_path_set_root((g_tmp + "/root/").c_str());
    fprintf(stderr, "== mode %s\n", g_mode);
    const int s = g_scale;
    test_timeouts();
    test_sync(s);
    test_waits(s);
    test_priority(s);
    test_pool(s);
    test_files(s);
    test_vm(s);
    test_heap(s);
    test_modules(s);
    if (g_digest) fclose(g_digest);
    char name[48];
    snprintf(name, sizeof name, "os_test_fast %s", g_mode);
    return t_finish(name);
}
