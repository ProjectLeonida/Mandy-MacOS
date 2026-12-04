#include "internal.h"

#include <os/os_sync_wait_on_address.h>

#include <cerrno>
#include <sched.h>

using namespace gta6rt_os;

namespace {

struct ThreadCond {
    pthread_cond_t cv;
    ThreadCond() { pthread_cond_init(&cv, nullptr); }
    ~ThreadCond() { pthread_cond_destroy(&cv); }
};
thread_local ThreadCond t_cond;

struct Parker {
    const void* addr;
    pthread_cond_t* cv;
    bool woken;
    Parker* next;
};

struct alignas(64) Bucket {
    pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    Parker* head = nullptr;
    Parker* tail = nullptr;
    std::atomic<uint32_t> lot{0};
    std::atomic<uint32_t> k4{0};
    std::atomic<uint32_t> k8{0};
};

constexpr size_t kBuckets = 1024;
Bucket g_buckets[kBuckets];

Bucket& bucket_for(const void* a) {
    uintptr_t x = (uintptr_t)a;
    x ^= x >> 17;
    x *= 0x9E3779B97F4A7C15ull;
    return g_buckets[(x >> 40) & (kBuckets - 1)];
}

bool direct() {
    static const bool on = env_flag("GTA6RT_OS_SYNC_DIRECT");
    return on;
}

uint32_t spin_cap() {
    static const uint32_t cap = [] {
        if (!env_flag("GTA6RT_OS_SPIN_ADAPTIVE") || perf_cpus() < 2) return 0u;
        uint64_t us = env_num("GTA6RT_OS_SPIN_US", 5);
        if (us > 200) us = 200;
        return (uint32_t)(us * relax_per_us());
    }();
    return cap;
}

inline void relax_plain() {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#else
    __asm__ volatile("yield");
#endif
}

template <class W, class Busy> void spin_while(W* w, uint32_t cap, Busy busy) {
    uint32_t used = 0, step = 1;
    while (used < cap && busy(w->load(std::memory_order_relaxed))) {
        for (uint32_t k = 0; k < step; k++) cpu_relax();
        used += step;
        if (step < 32) step <<= 1;
    }
}

int kwait(void* addr, uint64_t value, size_t size, uint64_t timeout_ns) {
    int r;
    if (timeout_ns == UINT64_MAX) {
        r = os_sync_wait_on_address(addr, value, size, OS_SYNC_WAIT_ON_ADDRESS_NONE);
    } else {
        uint64_t t0;
        const uint64_t ask = timed_ask(0, timeout_ns, &t0);
        r = os_sync_wait_on_address_with_timeout(addr, value, size, OS_SYNC_WAIT_ON_ADDRESS_NONE,
                                                 OS_CLOCK_MACH_ABSOLUTE_TIME, ask ? ask : 1);
        const int e = r < 0 ? errno : 0;
        timed_done(0, timeout_ns, ask, t0, e == ETIMEDOUT);
        return e;
    }
    return r < 0 ? errno : 0;
}

void kwait_lock(void* addr, uint64_t value, size_t size) {
    const int e = kwait(addr, value, size, UINT64_MAX);
    if (e && e != EINTR && e != EFAULT) sched_yield();
}

int kwake(void* addr, size_t size, bool all) {
    return all ? os_sync_wake_by_address_all(addr, size, OS_SYNC_WAKE_BY_ADDRESS_NONE)
               : os_sync_wake_by_address_any(addr, size, OS_SYNC_WAKE_BY_ADDRESS_NONE);
}

void remove_parker(Bucket& b, Parker* p) {
    Parker* prev = nullptr;
    for (Parker* c = b.head; c; prev = c, c = c->next)
        if (c == p) {
            if (prev) prev->next = c->next;
            else b.head = c->next;
            if (b.tail == c) b.tail = prev;
            return;
        }
}

// Blocks while validate() holds, until woken or the deadline passes. Returns false on timeout.
template <class V> bool park(const void* addr, V validate, uint64_t deadline) {
    Bucket& b = bucket_for(addr);
    const bool counted = direct();
    pthread_mutex_lock(&b.m);
    if (counted) {
        b.lot.fetch_add(1);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    }
    if (!validate()) {
        if (counted) b.lot.fetch_sub(1);
        pthread_mutex_unlock(&b.m);
        return true;
    }
    Parker p{addr, &t_cond.cv, false, nullptr};
    if (b.tail) b.tail->next = &p;
    else b.head = &p;
    b.tail = &p;
    bool ok = true;
    while (!p.woken) {
        if (deadline == UINT64_MAX) {
            pthread_cond_wait(p.cv, &b.m);
            continue;
        }
        uint64_t now = monotonic_ns();
        if (now >= deadline) {
            remove_parker(b, &p);
            ok = false;
            break;
        }
        cond_wait_ns(p.cv, &b.m, deadline - now);
    }
    if (counted) b.lot.fetch_sub(1);
    pthread_mutex_unlock(&b.m);
    return ok;
}

int unpark(const void* addr, int count) {
    Bucket& b = bucket_for(addr);
    int n = 0;
    pthread_mutex_lock(&b.m);
    Parker* prev = nullptr;
    Parker* c = b.head;
    while (c && (count < 0 || n < count)) {
        Parker* next = c->next;
        if (c->addr == addr) {
            if (prev) prev->next = next;
            else b.head = next;
            if (b.tail == c) b.tail = prev;
            c->woken = true;
            pthread_cond_signal(c->cv);
            n++;
        } else {
            prev = c;
        }
        c = next;
    }
    pthread_mutex_unlock(&b.m);
    return n;
}

// ---- SRW lock: bit0 writer, bit1 waiters, readers counted in steps of 4 ----
constexpr uint64_t kWriter = 1, kWait = 2, kReader = 4;

std::atomic<uint64_t>* srw_word(PSRWLOCK l) { return reinterpret_cast<std::atomic<uint64_t>*>(&l->Ptr); }

void srw_lock_excl_lot(PSRWLOCK l) {
    auto* w = srw_word(l);
    if (const uint32_t cap = spin_cap()) {
        uint64_t s = 0;
        if (w->compare_exchange_strong(s, kWriter, std::memory_order_acquire)) return;
        if (!(s & kWait) && thread_may_spin())
            spin_while(w, cap / 2, [](uint64_t v) { return v != 0 && !(v & kWait); });
    } else {
        for (int spin = 0; spin < 100; spin++) {
            uint64_t s = w->load(std::memory_order_relaxed);
            if (s == 0 && w->compare_exchange_weak(s, kWriter, std::memory_order_acquire)) return;
            relax_plain();
        }
    }
    for (;;) {
        uint64_t s = w->load(std::memory_order_relaxed);
        if ((s & ~kWait) == 0) {
            if (w->compare_exchange_weak(s, s | kWriter, std::memory_order_acquire)) return;
            continue;
        }
        if (!(s & kWait) && !w->compare_exchange_weak(s, s | kWait, std::memory_order_relaxed)) continue;
        uint64_t expect = s | kWait;
        park(w, [&] { return w->load(std::memory_order_relaxed) == expect; }, UINT64_MAX);
    }
}

void srw_unlock_excl_lot(PSRWLOCK l) {
    auto* w = srw_word(l);
    uint64_t old = w->exchange(0, std::memory_order_release);
    if (old & kWait) unpark(w, -1);
}

void srw_lock_shared_lot(PSRWLOCK l) {
    auto* w = srw_word(l);
    bool spun = spin_cap() == 0;
    for (;;) {
        uint64_t s = w->load(std::memory_order_relaxed);
        if (!(s & (kWriter | kWait))) {
            if (w->compare_exchange_weak(s, s + kReader, std::memory_order_acquire)) return;
            continue;
        }
        if (!spun) {
            spun = true;
            if (!(s & kWait) && thread_may_spin()) {
                spin_while(w, spin_cap() / 2, [](uint64_t v) { return (v & kWriter) && !(v & kWait); });
                continue;
            }
        }
        if (!(s & kWait) && !w->compare_exchange_weak(s, s | kWait, std::memory_order_relaxed)) continue;
        uint64_t expect = s | kWait;
        park(w, [&] { return w->load(std::memory_order_relaxed) == expect; }, UINT64_MAX);
    }
}

void srw_unlock_shared_lot(PSRWLOCK l) {
    auto* w = srw_word(l);
    for (;;) {
        uint64_t s = w->load(std::memory_order_relaxed);
        uint64_t ns = s - kReader;
        bool wake = false;
        if ((ns >> 2) == 0 && (ns & kWait)) {
            ns &= ~kWait;
            wake = true;
        }
        if (w->compare_exchange_weak(s, ns, std::memory_order_release)) {
            if (wake) unpark(w, -1);
            return;
        }
    }
}

constexpr uint32_t kW = 1, kWW = 2, kRW = 4, kR = 8;

std::atomic<uint32_t>* srw_state(PSRWLOCK l) { return reinterpret_cast<std::atomic<uint32_t>*>(&l->Ptr); }

void srw_lock_excl_direct(PSRWLOCK l) {
    auto* st = srw_state(l);
    uint32_t s = 0;
    if (st->compare_exchange_strong(s, kW, std::memory_order_acquire)) return;
    if (const uint32_t cap = spin_cap()) {
        if (!(s & (kWW | kRW)) && thread_may_spin())
            spin_while(st, cap / 2, [](uint32_t v) { return v != 0 && !(v & (kWW | kRW)); });
    } else {
        for (int spin = 0; spin < 100; spin++) {
            s = st->load(std::memory_order_relaxed);
            if (s == 0 && st->compare_exchange_weak(s, kW, std::memory_order_acquire)) return;
            relax_plain();
        }
    }
    auto* sleepers = st + 1;
    sleepers->fetch_add(1);
    for (;;) {
        s = st->load(std::memory_order_relaxed);
        if ((s & ~(kWW | kRW)) == 0) {
            const uint32_t mark = sleepers->load() > 1 ? kWW : 0;
            if (st->compare_exchange_weak(s, s | kW | mark, std::memory_order_acquire)) break;
            continue;
        }
        if (!(s & kWW)) {
            if (!st->compare_exchange_weak(s, s | kWW)) continue;
            s |= kWW;
        }
        kwait_lock(st, s, sizeof(uint32_t));
    }
    sleepers->fetch_sub(1);
}

void srw_wake_direct(PSRWLOCK l, uint32_t old) {
    if (old & kRW) kwake(srw_state(l), sizeof(uint32_t), true);
    else if (old & kWW) kwake(srw_state(l), sizeof(uint32_t), false);
}

void srw_unlock_excl_direct(PSRWLOCK l) {
    const uint32_t old = srw_state(l)->exchange(0, std::memory_order_release);
    if (old & (kWW | kRW)) srw_wake_direct(l, old);
}

void srw_lock_shared_direct(PSRWLOCK l) {
    auto* st = srw_state(l);
    bool spun = spin_cap() == 0;
    for (;;) {
        uint32_t s = st->load(std::memory_order_relaxed);
        if (!(s & (kW | kWW))) {
            if (st->compare_exchange_weak(s, s + kR, std::memory_order_acquire)) return;
            continue;
        }
        if (!spun) {
            spun = true;
            if (!(s & (kWW | kRW)) && thread_may_spin()) {
                spin_while(st, spin_cap() / 2, [](uint32_t v) { return (v & kW) && !(v & (kWW | kRW)); });
                continue;
            }
        }
        if (!(s & kRW)) {
            if (!st->compare_exchange_weak(s, s | kRW)) continue;
            s |= kRW;
        }
        kwait_lock(st, s, sizeof(uint32_t));
    }
}

void srw_unlock_shared_direct(PSRWLOCK l) {
    auto* st = srw_state(l);
    uint32_t s = st->load(std::memory_order_relaxed);
    for (;;) {
        uint32_t ns = s - kR;
        const bool wake = ns < kR && (ns & (kWW | kRW));
        if (wake) ns = 0;
        if (st->compare_exchange_weak(s, ns, std::memory_order_release)) {
            if (wake) srw_wake_direct(l, s);
            return;
        }
    }
}

void srw_lock_excl(PSRWLOCK l) {
    if (direct()) srw_lock_excl_direct(l);
    else srw_lock_excl_lot(l);
}

void srw_unlock_excl(PSRWLOCK l) {
    if (direct()) srw_unlock_excl_direct(l);
    else srw_unlock_excl_lot(l);
}

void srw_lock_shared(PSRWLOCK l) {
    if (direct()) srw_lock_shared_direct(l);
    else srw_lock_shared_lot(l);
}

void srw_unlock_shared(PSRWLOCK l) {
    if (direct()) srw_unlock_shared_direct(l);
    else srw_unlock_shared_lot(l);
}

// ---- critical section: futex word in LockSemaphore (0 free, 1 held, 2 contended) ----
std::atomic<uint32_t>* cs_word(LPCRITICAL_SECTION cs) {
    return reinterpret_cast<std::atomic<uint32_t>*>(&cs->LockSemaphore);
}
std::atomic<uint64_t>* cs_owner(LPCRITICAL_SECTION cs) {
    return reinterpret_cast<std::atomic<uint64_t>*>(&cs->OwningThread);
}
uint16_t* cs_estimate(LPCRITICAL_SECTION cs) { return reinterpret_cast<uint16_t*>(&cs->LockSemaphore) + 2; }
uint16_t* cs_sleepers(LPCRITICAL_SECTION cs) { return reinterpret_cast<uint16_t*>(&cs->LockSemaphore) + 3; }

bool cs_spin(LPCRITICAL_SECTION cs, std::atomic<uint32_t>* w, uint32_t cap) {
    uint16_t* ep = cs_estimate(cs);
    const uint32_t est = __atomic_load_n(ep, __ATOMIC_RELAXED);
    uint32_t limit = est * 2 + 32;
    if (limit > cap) limit = cap;
    uint32_t used = 0, step = 1;
    int end = 0;
    while (used < limit) {
        for (uint32_t k = 0; k < step; k++) cpu_relax();
        used += step;
        if (step < 32) step <<= 1;
        uint32_t c = w->load(std::memory_order_relaxed);
        if (c == 0 && w->compare_exchange_weak(c, 1, std::memory_order_acquire)) {
            end = 1;
            break;
        }
        if (c == 2) {
            end = 2;
            break;
        }
    }
    uint32_t ne = est;
    if (end == 1) ne = used > est ? est + (used - est + 3) / 4 : est - (est - used) / 4;
    else if (end == 0) ne = est - (est + 3) / 4;
    if (ne > 0xFFFF) ne = 0xFFFF;
    if (ne != est) __atomic_store_n(ep, (uint16_t)ne, __ATOMIC_RELAXED);
    return end == 1;
}

void cs_enter(LPCRITICAL_SECTION cs, uint32_t tid) {
    auto* w = cs_word(cs);
    bool got = false;
    if (const uint32_t cap = spin_cap()) {
        uint32_t z = 0;
        got = w->compare_exchange_strong(z, 1, std::memory_order_acquire) ||
              (z == 1 && thread_may_spin() && cs_spin(cs, w, cap));
    } else {
        uint32_t spins = (uint32_t)(cs->SpinCount & 0xFFFFFF);
        if (spins > 4000) spins = 4000;
        for (uint32_t i = 0;; i++) {
            uint32_t z = 0;
            if (w->compare_exchange_weak(z, 1, std::memory_order_acquire)) {
                got = true;
                break;
            }
            if (i >= spins) break;
            relax_plain();
        }
    }
    if (!got && direct()) {
        uint16_t* n = cs_sleepers(cs);
        __atomic_fetch_add(n, 1, __ATOMIC_SEQ_CST);
        for (;;) {
            uint32_t c = w->load(std::memory_order_relaxed);
            if (c == 0) {
                const uint32_t held = __atomic_load_n(n, __ATOMIC_SEQ_CST) > 1 ? 2 : 1;
                if (w->compare_exchange_weak(c, held, std::memory_order_acquire)) break;
                continue;
            }
            if (c == 1 && !w->compare_exchange_weak(c, 2)) continue;
            kwait_lock(w, 2, sizeof(uint32_t));
        }
        __atomic_fetch_sub(n, 1, __ATOMIC_SEQ_CST);
    } else if (!got) {
        uint32_t c = w->exchange(2, std::memory_order_acquire);
        while (c != 0) {
            park(w, [&] { return w->load(std::memory_order_relaxed) == 2; }, UINT64_MAX);
            c = w->exchange(2, std::memory_order_acquire);
        }
    }
    cs_owner(cs)->store(tid, std::memory_order_relaxed);
    cs->RecursionCount = 1;
    cs->LockCount = -2;
}

void cs_leave(LPCRITICAL_SECTION cs) {
    if (--cs->RecursionCount > 0) return;
    cs->RecursionCount = 0;
    cs->LockCount = -1;
    cs_owner(cs)->store(0, std::memory_order_relaxed);
    auto* w = cs_word(cs);
    if (w->fetch_sub(1, std::memory_order_release) != 1) {
        w->store(0, std::memory_order_release);
        if (direct()) kwake(w, sizeof(uint32_t), false);
        else unpark(w, 1);
    }
}

std::atomic<uint32_t>* cv_word(PCONDITION_VARIABLE cv) { return reinterpret_cast<std::atomic<uint32_t>*>(&cv->Ptr); }

template <class Unlock> bool cv_wait(PCONDITION_VARIABLE cv, DWORD ms, Unlock unlock) {
    auto* w = cv_word(cv);
    const uint32_t seq = w->load(std::memory_order_relaxed);
    unlock();
    return park(w, [&] { return w->load(std::memory_order_relaxed) == seq; }, deadline_from_timeout(ms_to_ns(ms)));
}

void cv_wake(PCONDITION_VARIABLE cv, bool all) {
    auto* w = cv_word(cv);
    w->fetch_add(1, std::memory_order_release);
    unpark(w, all ? -1 : 1);
}

std::atomic<uintptr_t>* once_word(PINIT_ONCE io) { return reinterpret_cast<std::atomic<uintptr_t>*>(&io->Ptr); }

bool addr_equal(const volatile void* a, const void* b, size_t n) {
    switch (n) {
    case 1: return __atomic_load_n((const volatile uint8_t*)a, __ATOMIC_ACQUIRE) == *(const uint8_t*)b;
    case 2: return __atomic_load_n((const volatile uint16_t*)a, __ATOMIC_ACQUIRE) == *(const uint16_t*)b;
    case 4: return __atomic_load_n((const volatile uint32_t*)a, __ATOMIC_ACQUIRE) == *(const uint32_t*)b;
    case 8: return __atomic_load_n((const volatile uint64_t*)a, __ATOMIC_ACQUIRE) == *(const uint64_t*)b;
    default: return false;
    }
}

int wait_address_direct(const volatile void* addr, const void* compare, size_t size, uint64_t timeout_ns) {
    Bucket& b = bucket_for((const void*)addr);
    std::atomic<uint32_t>& sleepers = size == 4 ? b.k4 : b.k8;
    const uint64_t value = size == 4 ? *(const uint32_t*)compare : *(const uint64_t*)compare;
    const uint64_t deadline = deadline_from_timeout(timeout_ns);
    sleepers.fetch_add(1);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    int rc = 0;
    while (addr_equal(addr, compare, size)) {
        uint64_t left = UINT64_MAX;
        if (deadline != UINT64_MAX) {
            const uint64_t now = monotonic_ns();
            if (now >= deadline) {
                rc = 1;
                break;
            }
            left = deadline - now;
        }
        const int e = kwait((void*)addr, value, size, left);
        if (e == 0) break;
        if (e != ETIMEDOUT && e != EINTR && e != EFAULT) {
            rc = -1;
            break;
        }
    }
    sleepers.fetch_sub(1);
    return rc;
}

void wake_address(const void* addr, bool all) {
    if (direct()) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        Bucket& b = bucket_for(addr);
        void* a = const_cast<void*>(addr);
        if (b.k4.load() != 0 && kwake(a, 4, all) == 0 && !all) return;
        if (b.k8.load() != 0 && kwake(a, 8, all) == 0 && !all) return;
        if (b.lot.load() == 0) return;
    }
    unpark(addr, all ? -1 : 1);
}

typedef unsigned __int128 u128;

u128 slist_load(PSLIST_HEADER h) {
    u128 v = 0;
    __atomic_compare_exchange_n((u128*)h, &v, v, false, __ATOMIC_ACQUIRE, __ATOMIC_ACQUIRE);
    return v;
}

} // namespace

extern "C" {

gta6rt_status gta6rt_wait_on_address(const volatile void* addr, const void* compare, size_t size, uint64_t timeout_ns) {
    if (!addr || !compare || (size != 1 && size != 2 && size != 4 && size != 8)) return GTA6RT_E_INVALID_ARG;
    if (direct() && size >= 4 && ((uintptr_t)addr & (size - 1)) == 0) {
        const int r = wait_address_direct(addr, compare, size, timeout_ns);
        if (r >= 0) return r ? GTA6RT_E_TIMEOUT : GTA6RT_OK;
    }
    bool ok = park((const void*)addr, [&] { return addr_equal(addr, compare, size); }, deadline_from_timeout(timeout_ns));
    return ok ? GTA6RT_OK : GTA6RT_E_TIMEOUT;
}

void gta6rt_wake_address(const void* addr, int all) { wake_address(addr, all != 0); }

BOOL WINAPI WaitOnAddress(volatile void* Address, PVOID CompareAddress, SIZE_T AddressSize, DWORD dwMilliseconds) {
    gta6rt_status st = gta6rt_wait_on_address(Address, CompareAddress, AddressSize, ms_to_ns(dwMilliseconds));
    if (st == GTA6RT_OK) return TRUE;
    set_error(st == GTA6RT_E_TIMEOUT ? ERROR_TIMEOUT : ERROR_INVALID_PARAMETER);
    return FALSE;
}

void WINAPI WakeByAddressSingle(PVOID Address) { wake_address(Address, false); }
void WINAPI WakeByAddressAll(PVOID Address) { wake_address(Address, true); }

void WINAPI InitializeSRWLock(PSRWLOCK SRWLock) { SRWLock->Ptr = nullptr; }
void WINAPI AcquireSRWLockExclusive(PSRWLOCK SRWLock) { srw_lock_excl(SRWLock); }
void WINAPI AcquireSRWLockShared(PSRWLOCK SRWLock) { srw_lock_shared(SRWLock); }
void WINAPI ReleaseSRWLockExclusive(PSRWLOCK SRWLock) { srw_unlock_excl(SRWLock); }
void WINAPI ReleaseSRWLockShared(PSRWLOCK SRWLock) { srw_unlock_shared(SRWLock); }

BOOLEAN WINAPI TryAcquireSRWLockExclusive(PSRWLOCK SRWLock) {
    if (direct()) {
        auto* st = srw_state(SRWLock);
        uint32_t s = st->load(std::memory_order_relaxed);
        while ((s & ~(kWW | kRW)) == 0)
            if (st->compare_exchange_weak(s, s | kW, std::memory_order_acquire)) return 1;
        return 0;
    }
    auto* w = srw_word(SRWLock);
    uint64_t s = 0;
    return w->compare_exchange_strong(s, kWriter, std::memory_order_acquire) ? 1 : 0;
}

BOOLEAN WINAPI TryAcquireSRWLockShared(PSRWLOCK SRWLock) {
    if (direct()) {
        auto* st = srw_state(SRWLock);
        uint32_t s = st->load(std::memory_order_relaxed);
        while (!(s & (kW | kWW)))
            if (st->compare_exchange_weak(s, s + kR, std::memory_order_acquire)) return 1;
        return 0;
    }
    auto* w = srw_word(SRWLock);
    uint64_t s = w->load(std::memory_order_relaxed);
    while (!(s & (kWriter | kWait)))
        if (w->compare_exchange_weak(s, s + kReader, std::memory_order_acquire)) return 1;
    return 0;
}

BOOL WINAPI InitializeCriticalSectionEx(LPCRITICAL_SECTION cs, DWORD dwSpinCount, DWORD) {
    cs->DebugInfo = (PRTL_CRITICAL_SECTION_DEBUG)(intptr_t)-1;
    cs->LockCount = -1;
    cs->RecursionCount = 0;
    cs->OwningThread = nullptr;
    cs->LockSemaphore = nullptr;
    cs->SpinCount = dwSpinCount & 0x00FFFFFF;
    return TRUE;
}

void WINAPI InitializeCriticalSection(LPCRITICAL_SECTION cs) { InitializeCriticalSectionEx(cs, 0, 0); }

BOOL WINAPI InitializeCriticalSectionAndSpinCount(LPCRITICAL_SECTION cs, DWORD dwSpinCount) {
    return InitializeCriticalSectionEx(cs, dwSpinCount, 0);
}

void WINAPI EnterCriticalSection(LPCRITICAL_SECTION cs) {
    uint32_t tid = current_tid();
    if (cs_owner(cs)->load(std::memory_order_relaxed) == tid) {
        cs->RecursionCount++;
        return;
    }
    cs_enter(cs, tid);
}

BOOL WINAPI TryEnterCriticalSection(LPCRITICAL_SECTION cs) {
    uint32_t tid = current_tid();
    if (cs_owner(cs)->load(std::memory_order_relaxed) == tid) {
        cs->RecursionCount++;
        return TRUE;
    }
    uint32_t z = 0;
    if (!cs_word(cs)->compare_exchange_strong(z, 1, std::memory_order_acquire)) return FALSE;
    cs_owner(cs)->store(tid, std::memory_order_relaxed);
    cs->RecursionCount = 1;
    cs->LockCount = -2;
    return TRUE;
}

void WINAPI LeaveCriticalSection(LPCRITICAL_SECTION cs) { cs_leave(cs); }

void WINAPI DeleteCriticalSection(LPCRITICAL_SECTION cs) {
    cs->LockCount = -1;
    cs->RecursionCount = 0;
    cs->OwningThread = nullptr;
    cs->LockSemaphore = nullptr;
}

void WINAPI InitializeConditionVariable(PCONDITION_VARIABLE cv) { cv->Ptr = nullptr; }

BOOL WINAPI SleepConditionVariableCS(PCONDITION_VARIABLE cv, PCRITICAL_SECTION cs, DWORD dwMilliseconds) {
    LONG rec = cs->RecursionCount;
    uint32_t tid = current_tid();
    bool ok = cv_wait(cv, dwMilliseconds, [&] {
        cs->RecursionCount = 1;
        cs_leave(cs);
    });
    if (cs_owner(cs)->load(std::memory_order_relaxed) == tid) cs->RecursionCount++;
    else cs_enter(cs, tid);
    cs->RecursionCount = rec;
    if (!ok) {
        set_error(ERROR_TIMEOUT);
        return FALSE;
    }
    return TRUE;
}

BOOL WINAPI SleepConditionVariableSRW(PCONDITION_VARIABLE cv, PSRWLOCK l, DWORD dwMilliseconds, ULONG Flags) {
    bool shared = (Flags & CONDITION_VARIABLE_LOCKMODE_SHARED) != 0;
    bool ok = cv_wait(cv, dwMilliseconds, [&] {
        if (shared) srw_unlock_shared(l);
        else srw_unlock_excl(l);
    });
    if (shared) srw_lock_shared(l);
    else srw_lock_excl(l);
    if (!ok) {
        set_error(ERROR_TIMEOUT);
        return FALSE;
    }
    return TRUE;
}

void WINAPI WakeConditionVariable(PCONDITION_VARIABLE cv) { cv_wake(cv, false); }

void WINAPI WakeAllConditionVariable(PCONDITION_VARIABLE cv) { cv_wake(cv, true); }

void WINAPI InitOnceInitialize(PINIT_ONCE InitOnce) { InitOnce->Ptr = nullptr; }

BOOL WINAPI InitOnceBeginInitialize(LPINIT_ONCE io, DWORD dwFlags, PBOOL fPending, LPVOID* lpContext) {
    auto* w = once_word(io);
    for (;;) {
        uintptr_t s = w->load(std::memory_order_acquire);
        if ((s & 3) == 2) {
            if (fPending) *fPending = FALSE;
            if (lpContext) *lpContext = (void*)(s & ~(uintptr_t)3);
            return TRUE;
        }
        if (dwFlags & INIT_ONCE_CHECK_ONLY) {
            if (fPending) *fPending = TRUE;
            set_error(ERROR_GEN_FAILURE);
            return FALSE;
        }
        if (s == 0) {
            if (w->compare_exchange_weak(s, 1, std::memory_order_acquire)) {
                if (fPending) *fPending = TRUE;
                return TRUE;
            }
            continue;
        }
        if (direct()) kwait_lock(w, s, sizeof(uintptr_t));
        else park(w, [&] { return w->load(std::memory_order_relaxed) == s; }, UINT64_MAX);
    }
}

BOOL WINAPI InitOnceComplete(LPINIT_ONCE io, DWORD dwFlags, LPVOID lpContext) {
    auto* w = once_word(io);
    if (dwFlags & INIT_ONCE_INIT_FAILED) w->store(0, std::memory_order_release);
    else w->store(((uintptr_t)lpContext & ~(uintptr_t)3) | 2, std::memory_order_release);
    if (direct()) kwake(w, sizeof(uintptr_t), true);
    else unpark(w, -1);
    return TRUE;
}

BOOL WINAPI InitOnceExecuteOnce(PINIT_ONCE io, PINIT_ONCE_FN InitFn, PVOID Parameter, LPVOID* Context) {
    BOOL pending = FALSE;
    void* ctx = nullptr;
    if (!InitOnceBeginInitialize(io, 0, &pending, &ctx)) return FALSE;
    if (!pending) {
        if (Context) *Context = ctx;
        return TRUE;
    }
    uint64_t a[3] = {(uint64_t)(uintptr_t)io, (uint64_t)(uintptr_t)Parameter, (uint64_t)(uintptr_t)&ctx};
    BOOL ok = (BOOL)gta6rt_os_invoke((gta6rt_gva)(uintptr_t)InitFn, a, 3);
    InitOnceComplete(io, ok ? 0 : INIT_ONCE_INIT_FAILED, ctx);
    if (ok && Context) *Context = ctx;
    return ok;
}

void WINAPI InitializeSListHead(PSLIST_HEADER ListHead) {
    ListHead->Alignment = 0;
    ListHead->Region = 0;
}

PSLIST_ENTRY WINAPI InterlockedPushEntrySList(PSLIST_HEADER h, PSLIST_ENTRY e) {
    u128 old = slist_load(h);
    for (;;) {
        uint64_t lo = (uint64_t)old, hi = (uint64_t)(old >> 64);
        e->Next = (PSLIST_ENTRY)(uintptr_t)(hi & ~0xFull);
        uint64_t depth = (lo & 0xFFFF) + 1, seq = ((lo >> 16) + 1) & 0xFFFFFFFFFFFFull;
        u128 nv = ((u128)(uint64_t)(uintptr_t)e << 64) | (u128)((depth & 0xFFFF) | (seq << 16));
        if (__atomic_compare_exchange_n((u128*)h, &old, nv, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return (PSLIST_ENTRY)(uintptr_t)(hi & ~0xFull);
    }
}

PSLIST_ENTRY WINAPI InterlockedPopEntrySList(PSLIST_HEADER h) {
    u128 old = slist_load(h);
    for (;;) {
        uint64_t lo = (uint64_t)old, hi = (uint64_t)(old >> 64);
        PSLIST_ENTRY first = (PSLIST_ENTRY)(uintptr_t)(hi & ~0xFull);
        if (!first) return nullptr;
        PSLIST_ENTRY next = first->Next;
        uint64_t depth = (lo & 0xFFFF) - 1, seq = ((lo >> 16) + 1) & 0xFFFFFFFFFFFFull;
        u128 nv = ((u128)(uint64_t)(uintptr_t)next << 64) | (u128)((depth & 0xFFFF) | (seq << 16));
        if (__atomic_compare_exchange_n((u128*)h, &old, nv, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return first;
    }
}

PSLIST_ENTRY WINAPI InterlockedFlushSList(PSLIST_HEADER h) {
    u128 old = slist_load(h);
    for (;;) {
        uint64_t lo = (uint64_t)old, hi = (uint64_t)(old >> 64);
        if (!(hi & ~0xFull)) return nullptr;
        uint64_t seq = ((lo >> 16) + 1) & 0xFFFFFFFFFFFFull;
        u128 nv = (u128)(seq << 16);
        if (__atomic_compare_exchange_n((u128*)h, &old, nv, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE))
            return (PSLIST_ENTRY)(uintptr_t)(hi & ~0xFull);
    }
}

USHORT WINAPI QueryDepthSList(PSLIST_HEADER h) { return (USHORT)(slist_load(h) & 0xFFFF); }

} // extern "C"
