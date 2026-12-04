#include "internal.h"

#include <os/lock.h>
#include <os/os_sync_wait_on_address.h>

#include <deque>
#include <map>
#include <vector>

using namespace gta6rt_os;

namespace {
enum class TpKind { Work, Timer, Wait, Simple };
}

struct TpObj {
    TpKind kind;
    gta6rt_gva cb = 0;
    void* ctx = nullptr;
    std::atomic<int> refs{1};
    int pending = 0;
    int running = 0;
    bool closed = false;
    std::atomic<uint64_t> busy{0};
    std::atomic<uint32_t> done_seq{0};
    std::atomic<uint32_t> done_waiters{0};
};

struct _TP_WORK : TpObj {};
struct _TP_TIMER : TpObj {
    uint64_t due = 0;
    uint64_t period_ns = 0;
    bool armed = false;
};
struct _TP_WAIT : TpObj {
    gta6rt_waitable* w = nullptr;
    uint64_t deadline = UINT64_MAX;
    bool armed = false;
};
struct _TP_POOL {
    int dummy;
};

struct _TP_CALLBACK_INSTANCE {
    TpObj* obj;
    bool disassociated;
    HANDLE set_event;
    HANDLE release_sem;
    LONG sem_count;
    HANDLE release_mutex;
    PCRITICAL_SECTION leave_cs;
};

namespace {

struct Item {
    TpObj* obj;
    gta6rt_gva simple_cb;
    void* simple_ctx;
    DWORD wait_result;
};

pthread_mutex_t g_tp_mx = PTHREAD_MUTEX_INITIALIZER;
pthread_cond_t g_tp_cv = PTHREAD_COND_INITIALIZER;
pthread_cond_t g_tp_done_cv = PTHREAD_COND_INITIALIZER;
pthread_cond_t g_tp_timer_cv = PTHREAD_COND_INITIALIZER;
std::deque<Item>* g_q;
int g_workers, g_idle;
bool g_timer_started, g_wait_started;
std::multimap<uint64_t, _TP_TIMER*>* g_tp_timers;
std::vector<_TP_WAIT*>* g_waits;
gta6rt_waitable* g_wait_ctl;

void unref_locked(TpObj* o) {
    if (--o->refs == 0) {
        if (o->kind == TpKind::Wait && ((_TP_WAIT*)o)->w) gta6rt_waitable_release(((_TP_WAIT*)o)->w);
        switch (o->kind) {
        case TpKind::Work: delete (_TP_WORK*)o; break;
        case TpKind::Timer: delete (_TP_TIMER*)o; break;
        case TpKind::Wait: delete (_TP_WAIT*)o; break;
        default: delete o;
        }
    }
}

bool steal() {
    static const bool on = env_flag("GTA6RT_OS_TP_STEAL");
    return on;
}

constexpr int kMaxWorkers = 64;
constexpr uint64_t kRunning = 1ull << 32;

struct alignas(128) Worker {
    os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
    std::deque<Item> q;
    std::atomic<uint32_t> depth{0};
    std::atomic<uint32_t> wake{0};
    int index = 0;
    uint32_t rng = 0x9E3779B9u;
};

Worker g_w0;
Worker* g_w[kMaxWorkers] = {&g_w0};
std::atomic<int> g_nw{0};
std::atomic<uint64_t> g_idle_mask{0};
std::atomic<int> g_searching{0};
std::atomic<uint32_t> g_rr{0};
os_unfair_lock g_spawn_lock = OS_UNFAIR_LOCK_INIT;
thread_local Worker* t_worker;

void st_worker(void* arg);

int st_max() {
    static const int max = [] {
        int m = (int)num_cpus() * 2;
        if (m < 16) m = 16;
        if (m > kMaxWorkers) m = kMaxWorkers;
        return m;
    }();
    return max;
}

uint32_t st_linger() {
    static const uint32_t units = [] {
        uint64_t us = env_num("GTA6RT_OS_TP_SPIN_US", 20);
        if (us > 1000) us = 1000;
        return perf_cpus() < 2 ? 0u : (uint32_t)(us * relax_per_us());
    }();
    return units;
}

int st_queues() {
    const int n = g_nw.load(std::memory_order_acquire);
    return n ? n : 1;
}

uint32_t st_work(uint32_t limit) {
    uint32_t total = 0;
    const int n = st_queues();
    for (int i = 0; i < n && total < limit; i++) total += g_w[i]->depth.load();
    return total < limit ? total : limit;
}

bool st_spawn() {
    bool ok = true;
    os_unfair_lock_lock(&g_spawn_lock);
    const int n = g_nw.load();
    if (n < st_max()) {
        Worker* w = n ? new Worker() : &g_w0;
        w->index = n;
        w->rng += (uint32_t)n * 0x85EBCA6Bu;
        g_w[n] = w;
        gta6rt_thread_desc d = {};
        d.fn = st_worker;
        d.arg = w;
        d.name = "gta6rt-tp";
        d.guest = 1;
        d.stack_size = 1u << 20;
        g_searching.fetch_add(1);
        if (gta6rt_thread_create(&d, nullptr) == GTA6RT_OK) {
            g_nw.store(n + 1, std::memory_order_release);
        } else {
            g_searching.fetch_sub(1);
            ok = false;
            if (n) {
                g_w[n] = nullptr;
                delete w;
            }
        }
    }
    os_unfair_lock_unlock(&g_spawn_lock);
    return ok;
}

bool st_wake_one() {
    uint64_t m = g_idle_mask.load();
    while (m) {
        const int i = __builtin_ctzll(m);
        if (g_idle_mask.compare_exchange_weak(m, m & ~(1ull << i))) {
            g_searching.fetch_add(1);
            Worker* w = g_w[i];
            w->wake.fetch_add(1);
            os_sync_wake_by_address_any(&w->wake, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
            return true;
        }
    }
    return false;
}

void st_wake_or_spawn() {
    if (st_wake_one() || g_nw.load() >= st_max()) return;
    if (!st_spawn()) st_wake_one();
}

void st_notify() {
    if (g_searching.load() > 0) return;
    st_wake_or_spawn();
}

void st_enqueue(const Item& it) {
    if (it.obj) {
        it.obj->busy.fetch_add(1);
        it.obj->refs++;
    }
    Worker* w = t_worker;
    if (!w) {
        const uint64_t m = g_idle_mask.load(std::memory_order_relaxed);
        w = m ? g_w[__builtin_ctzll(m)] : g_w[g_rr.fetch_add(1, std::memory_order_relaxed) % (uint32_t)st_queues()];
    }
    os_unfair_lock_lock(&w->lock);
    w->q.push_back(it);
    w->depth.store((uint32_t)w->q.size());
    os_unfair_lock_unlock(&w->lock);
    st_notify();
}

bool st_take(Worker* from, Item* out) {
    os_unfair_lock_lock(&from->lock);
    if (from->q.empty()) {
        os_unfair_lock_unlock(&from->lock);
        return false;
    }
    *out = from->q.front();
    from->q.pop_front();
    from->depth.store((uint32_t)from->q.size());
    os_unfair_lock_unlock(&from->lock);
    if (out->obj) out->obj->busy.fetch_add(kRunning - 1);
    return true;
}

bool st_scan(Worker* w, Item* out) {
    const uint32_t linger = thread_may_spin() ? st_linger() : 0;
    uint32_t used = 0, step = 1;
    for (;;) {
        const int n = st_queues();
        w->rng ^= w->rng << 13;
        w->rng ^= w->rng >> 17;
        w->rng ^= w->rng << 5;
        const uint32_t start = w->rng % (uint32_t)n;
        for (int k = 0; k < n; k++) {
            Worker* v = g_w[(start + (uint32_t)k) % (uint32_t)n];
            if (v->depth.load(std::memory_order_relaxed) && st_take(v, out)) return true;
        }
        if (used >= linger || g_searching.load(std::memory_order_relaxed) > 1) return false;
        for (uint32_t k = 0; k < step; k++) cpu_relax();
        used += step;
        if (step < 64) step <<= 1;
    }
}

void st_settle(TpObj* o) {
    if (o->done_waiters.load() != 0) {
        o->done_seq.fetch_add(1);
        os_sync_wake_by_address_all(&o->done_seq, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_NONE);
    }
}

void st_done(TpObj* o) {
    o->busy.fetch_sub(kRunning);
    st_settle(o);
}

void st_cancel(TpObj* o) {
    const int n = st_queues();
    for (int i = 0; i < n; i++) {
        Worker* w = g_w[i];
        int hit = 0;
        os_unfair_lock_lock(&w->lock);
        for (auto it = w->q.begin(); it != w->q.end();) {
            if (it->obj == o) {
                it = w->q.erase(it);
                hit++;
            } else {
                ++it;
            }
        }
        w->depth.store((uint32_t)w->q.size());
        os_unfair_lock_unlock(&w->lock);
        for (; hit > 0; hit--) {
            o->busy.fetch_sub(1);
            unref_locked(o);
        }
    }
    st_settle(o);
}

void st_wait(TpObj* o, bool cancel) {
    if (cancel) st_cancel(o);
    o->done_waiters.fetch_add(1);
    for (;;) {
        const uint32_t seen = o->done_seq.load();
        if (o->busy.load() == 0) break;
        sleep_on_word(&o->done_seq, seen, UINT64_MAX);
    }
    o->done_waiters.fetch_sub(1);
}

void run_item(const Item& it, _TP_CALLBACK_INSTANCE* inst) {
    inst->obj = it.obj;
    uint64_t ip = (uint64_t)(uintptr_t)inst;
    if (!it.obj) {
        uint64_t a[2] = {ip, (uint64_t)(uintptr_t)it.simple_ctx};
        gta6rt_os_invoke(it.simple_cb, a, 2);
    } else {
        uint64_t a[4] = {ip, (uint64_t)(uintptr_t)it.obj->ctx, (uint64_t)(uintptr_t)it.obj, it.wait_result};
        gta6rt_os_invoke(it.obj->cb, a, it.obj->kind == TpKind::Wait ? 4 : 3);
    }
    if (inst->leave_cs) LeaveCriticalSection(inst->leave_cs);
    if (inst->release_mutex) ReleaseMutex(inst->release_mutex);
    if (inst->release_sem) ReleaseSemaphore(inst->release_sem, inst->sem_count, nullptr);
    if (inst->set_event) SetEvent(inst->set_event);
}

void st_worker(void* arg) {
    Worker* w = (Worker*)arg;
    os_unfair_lock_lock(&g_spawn_lock);
    os_unfair_lock_unlock(&g_spawn_lock);
    t_worker = w;
    gta6rt_thread_set_name(gta6rt_thread_current(), "gta6rt-tp");
    const uint64_t bit = 1ull << w->index;
    bool searching = true;
    for (;;) {
        Item it;
        bool got = st_take(w, &it);
        if (!got) {
            if (!searching) {
                g_searching.fetch_add(1);
                searching = true;
            }
            got = st_scan(w, &it);
        }
        if (searching) {
            searching = false;
            g_searching.fetch_sub(1);
            if (got)
                for (uint32_t more = st_work(2); more > 0; more--) st_wake_or_spawn();
        }
        if (got) {
            _TP_CALLBACK_INSTANCE inst = {};
            run_item(it, &inst);
            if (it.obj) {
                if (!inst.disassociated) st_done(it.obj);
                unref_locked(it.obj);
            }
            continue;
        }
        g_idle_mask.fetch_or(bit);
        if (st_work(1)) {
            if (!(g_idle_mask.fetch_and(~bit) & bit)) searching = true;
            continue;
        }
        for (;;) {
            const uint32_t seen = w->wake.load();
            if (!(g_idle_mask.load() & bit)) break;
            sleep_on_word(&w->wake, seen, UINT64_MAX);
        }
        searching = true;
    }
}

void worker(void*) {
    gta6rt_thread_set_name(gta6rt_thread_current(), "gta6rt-tp");
    for (;;) {
        pthread_mutex_lock(&g_tp_mx);
        while (g_q->empty()) {
            g_idle++;
            pthread_cond_wait(&g_tp_cv, &g_tp_mx);
            g_idle--;
        }
        Item it = g_q->front();
        g_q->pop_front();
        if (it.obj) {
            it.obj->pending--;
            it.obj->running++;
        }
        pthread_mutex_unlock(&g_tp_mx);
        _TP_CALLBACK_INSTANCE inst = {};
        run_item(it, &inst);
        pthread_mutex_lock(&g_tp_mx);
        if (it.obj) {
            if (!inst.disassociated) it.obj->running--;
            unref_locked(it.obj);
        }
        pthread_cond_broadcast(&g_tp_done_cv);
        pthread_mutex_unlock(&g_tp_mx);
    }
}

void enqueue_locked(const Item& it) {
    if (steal()) {
        st_enqueue(it);
        return;
    }
    if (!g_q) g_q = new std::deque<Item>();
    if (it.obj) {
        it.obj->pending++;
        it.obj->refs++;
    }
    g_q->push_back(it);
    int max = (int)num_cpus() * 2;
    if (max < 16) max = 16;
    if (g_idle == 0 && g_workers < max) {
        gta6rt_thread_desc d = {};
        d.fn = worker;
        d.name = "gta6rt-tp";
        d.guest = 1;
        d.stack_size = 1u << 20;
        if (gta6rt_thread_create(&d, nullptr) == GTA6RT_OK) g_workers++;
    }
    pthread_cond_signal(&g_tp_cv);
}

void cancel_queued_locked(TpObj* o) {
    if (!g_q) return;
    for (auto it = g_q->begin(); it != g_q->end();) {
        if (it->obj == o) {
            o->pending--;
            unref_locked(o);
            it = g_q->erase(it);
        } else {
            ++it;
        }
    }
}

void wait_callbacks_locked(TpObj* o, bool cancel) {
    if (cancel) cancel_queued_locked(o);
    while (o->pending + o->running > 0) pthread_cond_wait(&g_tp_done_cv, &g_tp_mx);
}

uint64_t due_from_filetime(const FILETIME* ft) {
    int64_t v = (int64_t)(((uint64_t)ft->dwHighDateTime << 32) | ft->dwLowDateTime);
    uint64_t now = monotonic_ns();
    if (v < 0) return now + (uint64_t)(-v) * 100;
    if (v == 0) return now;
    int64_t delta = v - (int64_t)filetime_now();
    return delta > 0 ? now + (uint64_t)delta * 100 : now;
}

void timer_disarm_locked(_TP_TIMER* t) {
    if (!t->armed) return;
    for (auto it = g_tp_timers->begin(); it != g_tp_timers->end(); ++it)
        if (it->second == t) {
            g_tp_timers->erase(it);
            break;
        }
    t->armed = false;
    unref_locked(t);
}

void* timer_main(void*) {
    pthread_setname_np("gta6rt-tp-timer");
    thread_service_qos(Service::Timer);
    pthread_mutex_lock(&g_tp_mx);
    for (;;) {
        uint64_t now = monotonic_ns();
        while (!g_tp_timers->empty() && g_tp_timers->begin()->first <= now) {
            _TP_TIMER* t = g_tp_timers->begin()->second;
            g_tp_timers->erase(g_tp_timers->begin());
            t->armed = false;
            if (!t->closed) enqueue_locked(Item{t, 0, nullptr, 0});
            if (t->period_ns && !t->closed) {
                t->due = now + t->period_ns;
                t->armed = true;
                g_tp_timers->emplace(t->due, t);
            } else {
                unref_locked(t);
            }
        }
        if (g_tp_timers->empty()) {
            pthread_cond_wait(&g_tp_timer_cv, &g_tp_mx);
        } else {
            cond_wait_ns(&g_tp_timer_cv, &g_tp_mx, g_tp_timers->begin()->first - now);
        }
    }
    return nullptr;
}

void* wait_main(void*) {
    pthread_setname_np("gta6rt-tp-wait");
    thread_service_qos(Service::Timer);
    for (;;) {
        std::vector<_TP_WAIT*> set;
        std::vector<gta6rt_waitable*> objs;
        uint64_t deadline = UINT64_MAX;
        pthread_mutex_lock(&g_tp_mx);
        objs.push_back(g_wait_ctl);
        for (_TP_WAIT* w : *g_waits) {
            if (objs.size() >= MAXIMUM_WAIT_OBJECTS) break;
            w->refs++;
            set.push_back(w);
            objs.push_back(w->w);
            if (w->deadline < deadline) deadline = w->deadline;
        }
        pthread_mutex_unlock(&g_tp_mx);
        uint64_t now = monotonic_ns();
        uint64_t timeout = deadline == UINT64_MAX ? GTA6RT_WAIT_INFINITE : (deadline > now ? deadline - now : 0);
        uint32_t idx = 0;
        gta6rt_status st = gta6rt_wait_any(objs.data(), (uint32_t)objs.size(), timeout, &idx);
        pthread_mutex_lock(&g_tp_mx);
        now = monotonic_ns();
        for (size_t i = 0; i < set.size(); i++) {
            _TP_WAIT* w = set[i];
            bool fired = (st >= 0 || st == GTA6RT_E_ABANDONED) && idx == i + 1;
            bool timed = !fired && w->deadline <= now;
            if (w->armed && (fired || timed)) {
                w->armed = false;
                for (auto it = g_waits->begin(); it != g_waits->end(); ++it)
                    if (*it == w) {
                        g_waits->erase(it);
                        break;
                    }
                if (!w->closed) enqueue_locked(Item{w, 0, nullptr, fired ? (DWORD)WAIT_OBJECT_0 : (DWORD)WAIT_TIMEOUT});
                unref_locked(w);
            }
            unref_locked(w);
        }
        pthread_mutex_unlock(&g_tp_mx);
    }
    return nullptr;
}

void start_service(bool* started, void* (*fn)(void*)) {
    if (*started) return;
    *started = true;
    pthread_t th;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    pthread_create(&th, &at, fn, nullptr);
    pthread_attr_destroy(&at);
}

void wait_disarm_locked(_TP_WAIT* w) {
    if (!w->armed) return;
    w->armed = false;
    for (auto it = g_waits->begin(); it != g_waits->end(); ++it)
        if (*it == w) {
            g_waits->erase(it);
            break;
        }
    unref_locked(w);
    gta6rt_event_set(g_wait_ctl);
}

} // namespace

extern "C" {

PTP_WORK WINAPI CreateThreadpoolWork(PTP_WORK_CALLBACK pfnwk, PVOID pv, PTP_CALLBACK_ENVIRON) {
    _TP_WORK* w = new _TP_WORK();
    w->kind = TpKind::Work;
    w->cb = (gta6rt_gva)(uintptr_t)pfnwk;
    w->ctx = pv;
    return w;
}

void WINAPI SubmitThreadpoolWork(PTP_WORK pwk) {
    if (steal()) {
        st_enqueue(Item{pwk, 0, nullptr, 0});
        return;
    }
    pthread_mutex_lock(&g_tp_mx);
    enqueue_locked(Item{pwk, 0, nullptr, 0});
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI WaitForThreadpoolWorkCallbacks(PTP_WORK pwk, BOOL fCancelPendingCallbacks) {
    if (steal()) {
        st_wait(pwk, fCancelPendingCallbacks != 0);
        return;
    }
    pthread_mutex_lock(&g_tp_mx);
    wait_callbacks_locked(pwk, fCancelPendingCallbacks != 0);
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI CloseThreadpoolWork(PTP_WORK pwk) {
    pthread_mutex_lock(&g_tp_mx);
    pwk->closed = true;
    unref_locked(pwk);
    pthread_mutex_unlock(&g_tp_mx);
}

BOOL WINAPI TrySubmitThreadpoolCallback(PTP_SIMPLE_CALLBACK pfns, PVOID pv, PTP_CALLBACK_ENVIRON) {
    if (steal()) {
        st_enqueue(Item{nullptr, (gta6rt_gva)(uintptr_t)pfns, pv, 0});
        return TRUE;
    }
    pthread_mutex_lock(&g_tp_mx);
    enqueue_locked(Item{nullptr, (gta6rt_gva)(uintptr_t)pfns, pv, 0});
    pthread_mutex_unlock(&g_tp_mx);
    return TRUE;
}

PTP_TIMER WINAPI CreateThreadpoolTimer(PTP_TIMER_CALLBACK pfnti, PVOID pv, PTP_CALLBACK_ENVIRON) {
    _TP_TIMER* t = new _TP_TIMER();
    t->kind = TpKind::Timer;
    t->cb = (gta6rt_gva)(uintptr_t)pfnti;
    t->ctx = pv;
    return t;
}

void WINAPI SetThreadpoolTimer(PTP_TIMER pti, PFILETIME pftDueTime, DWORD msPeriod, DWORD) {
    pthread_mutex_lock(&g_tp_mx);
    if (!g_tp_timers) g_tp_timers = new std::multimap<uint64_t, _TP_TIMER*>();
    timer_disarm_locked(pti);
    if (pftDueTime) {
        pti->due = due_from_filetime(pftDueTime);
        pti->period_ns = (uint64_t)msPeriod * 1000000ull;
        pti->armed = true;
        pti->refs++;
        g_tp_timers->emplace(pti->due, pti);
        start_service(&g_timer_started, timer_main);
        pthread_cond_signal(&g_tp_timer_cv);
    }
    pthread_mutex_unlock(&g_tp_mx);
}

BOOL WINAPI IsThreadpoolTimerSet(PTP_TIMER pti) {
    pthread_mutex_lock(&g_tp_mx);
    bool r = pti->armed;
    pthread_mutex_unlock(&g_tp_mx);
    return r;
}

void WINAPI WaitForThreadpoolTimerCallbacks(PTP_TIMER pti, BOOL fCancelPendingCallbacks) {
    pthread_mutex_lock(&g_tp_mx);
    if (fCancelPendingCallbacks && g_tp_timers) timer_disarm_locked(pti);
    if (steal()) {
        pthread_mutex_unlock(&g_tp_mx);
        st_wait(pti, fCancelPendingCallbacks != 0);
        return;
    }
    wait_callbacks_locked(pti, fCancelPendingCallbacks != 0);
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI CloseThreadpoolTimer(PTP_TIMER pti) {
    pthread_mutex_lock(&g_tp_mx);
    pti->closed = true;
    if (g_tp_timers) timer_disarm_locked(pti);
    unref_locked(pti);
    pthread_mutex_unlock(&g_tp_mx);
}

PTP_WAIT WINAPI CreateThreadpoolWait(PTP_WAIT_CALLBACK pfnwa, PVOID pv, PTP_CALLBACK_ENVIRON) {
    _TP_WAIT* w = new _TP_WAIT();
    w->kind = TpKind::Wait;
    w->cb = (gta6rt_gva)(uintptr_t)pfnwa;
    w->ctx = pv;
    return w;
}

void WINAPI SetThreadpoolWait(PTP_WAIT pwa, HANDLE h, PFILETIME pftTimeout) {
    gta6rt_waitable* obj = h ? handle_to_waitable(h) : nullptr;
    pthread_mutex_lock(&g_tp_mx);
    if (!g_waits) {
        g_waits = new std::vector<_TP_WAIT*>();
        g_wait_ctl = waitable_new_event(false, false);
    }
    wait_disarm_locked(pwa);
    if (pwa->w) gta6rt_waitable_release(pwa->w);
    pwa->w = obj;
    if (obj) {
        pwa->deadline = pftTimeout ? due_from_filetime(pftTimeout) : UINT64_MAX;
        pwa->armed = true;
        pwa->refs++;
        g_waits->push_back(pwa);
        start_service(&g_wait_started, wait_main);
        gta6rt_event_set(g_wait_ctl);
    }
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI WaitForThreadpoolWaitCallbacks(PTP_WAIT pwa, BOOL fCancelPendingCallbacks) {
    pthread_mutex_lock(&g_tp_mx);
    if (fCancelPendingCallbacks && g_waits) wait_disarm_locked(pwa);
    if (steal()) {
        pthread_mutex_unlock(&g_tp_mx);
        st_wait(pwa, fCancelPendingCallbacks != 0);
        return;
    }
    wait_callbacks_locked(pwa, fCancelPendingCallbacks != 0);
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI CloseThreadpoolWait(PTP_WAIT pwa) {
    pthread_mutex_lock(&g_tp_mx);
    pwa->closed = true;
    if (g_waits) wait_disarm_locked(pwa);
    unref_locked(pwa);
    pthread_mutex_unlock(&g_tp_mx);
}

PTP_POOL WINAPI CreateThreadpool(PVOID) { return new _TP_POOL(); }
void WINAPI CloseThreadpool(PTP_POOL p) { delete p; }
BOOL WINAPI SetThreadpoolThreadMinimum(PTP_POOL, DWORD) { return TRUE; }
void WINAPI SetThreadpoolThreadMaximum(PTP_POOL, DWORD) {}

void WINAPI DisassociateCurrentThreadFromCallback(PTP_CALLBACK_INSTANCE pci) {
    if (!pci || pci->disassociated) return;
    if (steal()) {
        pci->disassociated = true;
        if (pci->obj) st_done(pci->obj);
        return;
    }
    pthread_mutex_lock(&g_tp_mx);
    pci->disassociated = true;
    if (pci->obj) pci->obj->running--;
    pthread_cond_broadcast(&g_tp_done_cv);
    pthread_mutex_unlock(&g_tp_mx);
}

void WINAPI FreeLibraryWhenCallbackReturns(PTP_CALLBACK_INSTANCE, HMODULE) {}
void WINAPI SetEventWhenCallbackReturns(PTP_CALLBACK_INSTANCE pci, HANDLE evt) { pci->set_event = evt; }
void WINAPI ReleaseSemaphoreWhenCallbackReturns(PTP_CALLBACK_INSTANCE pci, HANDLE sem, DWORD crel) {
    pci->release_sem = sem;
    pci->sem_count = (LONG)crel;
}
void WINAPI ReleaseMutexWhenCallbackReturns(PTP_CALLBACK_INSTANCE pci, HANDLE mut) { pci->release_mutex = mut; }
void WINAPI LeaveCriticalSectionWhenCallbackReturns(PTP_CALLBACK_INSTANCE pci, PCRITICAL_SECTION pcs) {
    pci->leave_cs = pcs;
}

} // extern "C"
