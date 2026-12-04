#include <windows.h>
#include <XAsync.h>
#include <XAsyncProvider.h>
#include <XTaskQueue.h>

#undef __reserved
#include <mach/mach.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

int g_failures = 0;
int g_checks = 0;

void check(bool ok, const char* what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what);
    } else {
        std::printf("PASS %s\n", what);
    }
}

const char* switches() {
    static char text[512];
    const char* names[] = {"GTA6RT_GDK_TQ_TIMER_HEAP", "GTA6RT_GDK_TQ_POOL_FAST", "GTA6RT_GDK_TQ_SIGNAL_ELIDE",
                           "GTA6RT_GDK_TQ_BATCH", "GTA6RT_GDK_ASYNC_FAST_STATUS", "GTA6RT_GDK_TQ_TIMER_OFFLOAD"};
    text[0] = 0;
    for (const char* n : names) {
        const char* v = std::getenv(n);
        std::strncat(text, n + 11, sizeof(text) - std::strlen(text) - 1);
        std::strncat(text, v && *v == '1' ? "=1 " : "=0 ", sizeof(text) - std::strlen(text) - 1);
    }
    return text;
}

unsigned thread_count() {
    thread_act_array_t list = nullptr;
    mach_msg_type_number_t n = 0;
    if (task_threads(mach_task_self(), &list, &n) != KERN_SUCCESS) return 0;
    for (mach_msg_type_number_t i = 0; i < n; ++i) mach_port_deallocate(mach_task_self(), list[i]);
    vm_deallocate(mach_task_self(), reinterpret_cast<vm_address_t>(list), n * sizeof(thread_act_t));
    return n;
}

double ns_since(Clock::time_point start, uint64_t ops) {
    return std::chrono::duration<double, std::nano>(Clock::now() - start).count() / static_cast<double>(ops ? ops : 1);
}

struct Delayed {
    Clock::time_point due;
    std::atomic<int>* fired;
    std::atomic<int>* early;
    std::atomic<int>* canceled;
};

void CALLBACK delayed_cb(void* context, bool canceled) {
    auto* d = static_cast<Delayed*>(context);
    if (canceled) d->canceled->fetch_add(1);
    else if (Clock::now() + std::chrono::microseconds(500) < d->due) d->early->fetch_add(1);
    d->fired->fetch_add(1);
}

void test_delayed() {
    constexpr int kQueues = 8;
    constexpr int kPerQueue = 40;
    std::vector<XTaskQueueHandle> queues(kQueues);
    for (auto& q : queues) XTaskQueueCreate(XTaskQueueDispatchMode::ThreadPool, XTaskQueueDispatchMode::ThreadPool, &q);
    std::atomic<int> fired{0}, early{0}, canceled{0};
    std::vector<Delayed> items(kQueues * kPerQueue);
    std::vector<std::thread> submitters;
    for (int t = 0; t < kQueues; ++t) {
        submitters.emplace_back([&, t] {
            for (int i = 0; i < kPerQueue; ++i) {
                const uint32_t ms = 1 + static_cast<uint32_t>((i * 7 + t * 3) % 30);
                Delayed& d = items[t * kPerQueue + i];
                d = {Clock::now() + std::chrono::milliseconds(ms), &fired, &early, &canceled};
                XTaskQueueSubmitDelayedCallback(queues[t], XTaskQueuePort::Work, ms, &d, delayed_cb);
            }
        });
    }
    for (auto& s : submitters) s.join();
    const auto deadline = Clock::now() + std::chrono::seconds(10);
    while (fired.load() < kQueues * kPerQueue && Clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    check(fired.load() == kQueues * kPerQueue, "every delayed callback on 8 queues fires");
    check(early.load() == 0, "no delayed callback fires before its due time");
    check(canceled.load() == 0, "no delayed callback is canceled while its queue lives");

    std::atomic<int> late_fired{0}, late_early{0}, late_canceled{0};
    std::vector<Delayed> late(kQueues * 4);
    for (int t = 0; t < kQueues; ++t)
        for (int i = 0; i < 4; ++i) {
            Delayed& d = late[t * 4 + i];
            d = {Clock::now() + std::chrono::seconds(30), &late_fired, &late_early, &late_canceled};
            XTaskQueueSubmitDelayedCallback(queues[t], XTaskQueuePort::Work, 30000, &d, delayed_cb);
        }
    for (auto& q : queues) {
        XTaskQueueTerminate(q, true, nullptr, nullptr);
        XTaskQueueCloseHandle(q);
    }
    check(late_fired.load() == kQueues * 4 && late_canceled.load() == kQueues * 4,
          "terminating queues cancels their far delayed callbacks");
}

struct SlowState {
    Clock::time_point fired;
};

void CALLBACK slow_cb(void*, bool canceled) {
    if (!canceled) std::this_thread::sleep_for(std::chrono::milliseconds(300));
}

void CALLBACK stamp_cb(void* context, bool) {
    static_cast<SlowState*>(context)->fired = Clock::now();
}

void test_slow_immediate() {
    XTaskQueueHandle slow = nullptr, quick = nullptr;
    XTaskQueueCreate(XTaskQueueDispatchMode::Immediate, XTaskQueueDispatchMode::Immediate, &slow);
    XTaskQueueCreate(XTaskQueueDispatchMode::Immediate, XTaskQueueDispatchMode::Immediate, &quick);
    SlowState state{};
    XTaskQueueSubmitDelayedCallback(slow, XTaskQueuePort::Work, 10, nullptr, slow_cb);
    const auto due = Clock::now() + std::chrono::milliseconds(40);
    XTaskQueueSubmitDelayedCallback(quick, XTaskQueuePort::Work, 40, &state, stamp_cb);
    std::this_thread::sleep_for(std::chrono::milliseconds(400));
    const auto late = std::chrono::duration_cast<std::chrono::milliseconds>(state.fired - due).count();
    std::printf("slow immediate callback: the other queue's delayed callback ran %lld ms late\n",
                static_cast<long long>(late));
    const char* heap = std::getenv("GTA6RT_GDK_TQ_TIMER_HEAP");
    const char* offload = std::getenv("GTA6RT_GDK_TQ_TIMER_OFFLOAD");
    if (!(heap && *heap == '1') || (offload && *offload == '1'))
        check(state.fired != Clock::time_point{} && late < 150, "a blocking Immediate callback does not hold up another queue's timer");
    XTaskQueueTerminate(slow, true, nullptr, nullptr);
    XTaskQueueTerminate(quick, true, nullptr, nullptr);
    XTaskQueueCloseHandle(slow);
    XTaskQueueCloseHandle(quick);
}

struct Counter {
    std::atomic<uint64_t> count{0};
    std::atomic<int> inflight{0};
    std::atomic<int> overlap{0};
    std::vector<std::atomic<int>> last;
    std::atomic<int> disorder{0};
    explicit Counter(int producers) : last(producers) {
        for (auto& l : last) l.store(-1);
    }
};

struct Item {
    Counter* counter;
    int producer;
    int seq;
};

void CALLBACK counting_cb(void* context, bool) {
    auto* item = static_cast<Item*>(context);
    Counter* c = item->counter;
    if (c->inflight.fetch_add(1) != 0) c->overlap.fetch_add(1);
    const int previous = c->last[item->producer].exchange(item->seq);
    if (previous >= item->seq) c->disorder.fetch_add(1);
    c->inflight.fetch_sub(1);
    c->count.fetch_add(1);
}

uint64_t run_pool(XTaskQueueDispatchMode mode, int producers, int per, Counter& counter) {
    XTaskQueueHandle q = nullptr;
    XTaskQueueCreate(mode, mode, &q);
    std::vector<Item> items(static_cast<size_t>(producers) * per);
    std::vector<std::thread> threads;
    for (int p = 0; p < producers; ++p) {
        threads.emplace_back([&, p] {
            for (int i = 0; i < per; ++i) {
                Item& it = items[static_cast<size_t>(p) * per + i];
                it = {&counter, p, i};
                XTaskQueueSubmitCallback(q, XTaskQueuePort::Work, &it, counting_cb);
            }
        });
    }
    for (auto& t : threads) t.join();
    const auto deadline = Clock::now() + std::chrono::seconds(30);
    while (counter.count.load() < items.size() && Clock::now() < deadline) std::this_thread::yield();
    XTaskQueueTerminate(q, true, nullptr, nullptr);
    XTaskQueueCloseHandle(q);
    return counter.count.load();
}

void test_pools() {
    Counter pool(8);
    check(run_pool(XTaskQueueDispatchMode::ThreadPool, 8, 5000, pool) == 40000, "thread pool runs 40000 callbacks from 8 threads");
    Counter serial(8);
    check(run_pool(XTaskQueueDispatchMode::SerializedThreadPool, 8, 5000, serial) == 40000,
          "serialized pool runs 40000 callbacks from 8 threads");
    check(serial.overlap.load() == 0, "serialized pool never runs two callbacks at once");
    check(serial.disorder.load() == 0, "serialized pool keeps each producer's order");
}

void test_manual() {
    XTaskQueueHandle q = nullptr;
    XTaskQueueCreate(XTaskQueueDispatchMode::Manual, XTaskQueueDispatchMode::Manual, &q);
    constexpr int kProducers = 4;
    constexpr int kPer = 5000;
    Counter counter(kProducers);
    std::vector<Item> items(kProducers * kPer);
    std::atomic<bool> done{false};
    std::vector<std::thread> consumers;
    for (int c = 0; c < 3; ++c) {
        consumers.emplace_back([&, c] {
            while (!done.load()) XTaskQueueDispatch(q, XTaskQueuePort::Work, c == 0 ? 0 : 20);
        });
    }
    std::vector<std::thread> producers;
    for (int p = 0; p < kProducers; ++p) {
        producers.emplace_back([&, p] {
            for (int i = 0; i < kPer; ++i) {
                Item& it = items[p * kPer + i];
                it = {&counter, p, i};
                XTaskQueueSubmitCallback(q, XTaskQueuePort::Work, &it, counting_cb);
            }
        });
    }
    for (auto& t : producers) t.join();
    const auto deadline = Clock::now() + std::chrono::seconds(20);
    while (counter.count.load() < kProducers * kPer && Clock::now() < deadline) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    check(counter.count.load() == kProducers * kPer, "manual port: 3 dispatchers (one polling with 0 ms) drain 20000 items");

    std::atomic<int> wakes{0};
    std::thread waiter([&] {
        if (XTaskQueueDispatch(q, XTaskQueuePort::Completion, 5000)) wakes.fetch_add(1);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    Counter late(1);
    Item one{&late, 0, 0};
    const auto submitted = Clock::now();
    XTaskQueueSubmitCallback(q, XTaskQueuePort::Completion, &one, counting_cb);
    waiter.join();
    check(wakes.load() == 1 && late.count.load() == 1, "a blocked dispatcher wakes for a newly submitted item");
    check(Clock::now() - submitted < std::chrono::seconds(2), "the blocked dispatcher wakes promptly");
    done.store(true);
    for (auto& t : consumers) t.join();
    check(!XTaskQueueDispatch(q, XTaskQueuePort::Work, 0), "an empty manual port reports nothing to dispatch");
    XTaskQueueTerminate(q, false, nullptr, nullptr);
    XTaskQueueCloseHandle(q);
}

struct PendingOp {
    std::atomic<bool> began{false};
};

HRESULT CALLBACK pending_provider(XAsyncOp op, const XAsyncProviderData* data) {
    switch (op) {
        case XAsyncOp::DoWork:
            return E_PENDING;
        case XAsyncOp::GetResult:
            *static_cast<uint32_t*>(data->buffer) = 0x600D;
            return S_OK;
        default:
            return S_OK;
    }
}

void test_async() {
    XTaskQueueHandle q = nullptr;
    XTaskQueueCreate(XTaskQueueDispatchMode::ThreadPool, XTaskQueueDispatchMode::ThreadPool, &q);
    constexpr int kThreads = 8;
    constexpr int kOps = 200;
    std::atomic<int> bad{0}, done{0};
    std::vector<std::thread> threads;
    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&] {
            for (int i = 0; i < kOps; ++i) {
                XAsyncBlock block{};
                block.queue = q;
                static const int kIdentity = 0;
                if (FAILED(XAsyncBegin(&block, nullptr, &kIdentity, "xtq_opt_test", pending_provider))) {
                    bad.fetch_add(1);
                    continue;
                }
                if (XAsyncGetStatus(&block, false) != E_PENDING) bad.fetch_add(1);
                std::thread completer([&block] { XAsyncComplete(&block, S_OK, sizeof(uint32_t)); });
                HRESULT hr;
                while ((hr = XAsyncGetStatus(&block, false)) == E_PENDING) std::this_thread::yield();
                completer.join();
                uint32_t value = 0;
                size_t used = 0;
                if (hr != S_OK || XAsyncGetResult(&block, &kIdentity, sizeof(value), &value, &used) != S_OK ||
                    value != 0x600D)
                    bad.fetch_add(1);
                if (XAsyncGetStatus(&block, false) != S_OK) bad.fetch_add(1);
                done.fetch_add(1);
            }
        });
    }
    for (auto& t : threads) t.join();
    check(done.load() == kThreads * kOps && bad.load() == 0,
          "1600 provider calls on 8 threads: polled status is E_PENDING until completion, then S_OK with the result");

    XAsyncBlock failed{};
    failed.queue = q;
    static const int kIdentity = 0;
    XAsyncBegin(&failed, nullptr, &kIdentity, "xtq_opt_test", pending_provider);
    XAsyncComplete(&failed, E_ABORT, 0);
    check(XAsyncGetStatus(&failed, false) == E_ABORT && XAsyncGetStatus(&failed, true) == E_ABORT,
          "a failed call reports its failure to polling and waiting");
    XTaskQueueTerminate(q, true, nullptr, nullptr);
    XTaskQueueCloseHandle(q);
}

void CALLBACK noop_cb(void* context, bool) {
    static_cast<std::atomic<uint64_t>*>(context)->fetch_add(1, std::memory_order_relaxed);
}

void bench() {
    std::printf("bench switches: %s\n", switches());
    {
        const unsigned before = thread_count();
        constexpr int kQueues = 32;
        std::vector<XTaskQueueHandle> queues(kQueues);
        std::atomic<uint64_t> fired{0};
        for (auto& q : queues) {
            XTaskQueueCreate(XTaskQueueDispatchMode::Manual, XTaskQueueDispatchMode::Manual, &q);
            XTaskQueueSubmitDelayedCallback(q, XTaskQueuePort::Work, 200, &fired, noop_cb);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const unsigned armed = thread_count();
        for (auto& q : queues) {
            XTaskQueueTerminate(q, false, nullptr, nullptr);
            XTaskQueueCloseHandle(q);
        }
        std::printf("bench delayed_timer_threads queues=%d extra_threads=%u\n", kQueues, armed - before);
    }
    for (XTaskQueueDispatchMode mode : {XTaskQueueDispatchMode::ThreadPool, XTaskQueueDispatchMode::SerializedThreadPool}) {
        XTaskQueueHandle q = nullptr;
        XTaskQueueCreate(mode, mode, &q);
        std::atomic<uint64_t> count{0};
        constexpr uint64_t kItems = 200000;
        const auto start = Clock::now();
        std::vector<std::thread> producers;
        for (int p = 0; p < 4; ++p)
            producers.emplace_back([&] {
                for (uint64_t i = 0; i < kItems / 4; ++i) XTaskQueueSubmitCallback(q, XTaskQueuePort::Work, &count, noop_cb);
            });
        for (auto& t : producers) t.join();
        while (count.load() < kItems) std::this_thread::yield();
        std::printf("bench %s submit_to_run ns_per_item=%.1f\n",
                    mode == XTaskQueueDispatchMode::ThreadPool ? "threadpool" : "serialized", ns_since(start, kItems));
        XTaskQueueTerminate(q, true, nullptr, nullptr);
        XTaskQueueCloseHandle(q);
    }
    {
        XTaskQueueHandle q = nullptr;
        XTaskQueueCreate(XTaskQueueDispatchMode::Manual, XTaskQueueDispatchMode::Manual, &q);
        constexpr uint64_t kPolls = 200000;
        const auto start = Clock::now();
        for (uint64_t i = 0; i < kPolls; ++i) XTaskQueueDispatch(q, XTaskQueuePort::Completion, 0);
        std::printf("bench manual_empty_dispatch ns_per_call=%.1f\n", ns_since(start, kPolls));
        std::atomic<uint64_t> count{0};
        constexpr uint64_t kItems = 200000;
        const auto start2 = Clock::now();
        for (uint64_t i = 0; i < kItems; ++i) {
            XTaskQueueSubmitCallback(q, XTaskQueuePort::Completion, &count, noop_cb);
            XTaskQueueDispatch(q, XTaskQueuePort::Completion, 0);
        }
        std::printf("bench manual_submit_dispatch ns_per_item=%.1f\n", ns_since(start2, kItems));
        XTaskQueueTerminate(q, false, nullptr, nullptr);
        XTaskQueueCloseHandle(q);
    }
    {
        XTaskQueueHandle q = nullptr;
        XTaskQueueCreate(XTaskQueueDispatchMode::Manual, XTaskQueueDispatchMode::Manual, &q);
        XAsyncBlock block{};
        block.queue = q;
        static const int kIdentity = 0;
        XAsyncBegin(&block, nullptr, &kIdentity, "bench", pending_provider);
        constexpr uint64_t kPolls = 2000000;
        const auto start = Clock::now();
        uint64_t pending = 0;
        for (uint64_t i = 0; i < kPolls; ++i) pending += XAsyncGetStatus(&block, false) == E_PENDING;
        std::printf("bench async_status_pending ns_per_call=%.1f (%llu pending)\n", ns_since(start, kPolls),
                    static_cast<unsigned long long>(pending));
        std::atomic<bool> stop{false};
        std::vector<std::thread> pollers;
        std::atomic<uint64_t> polls{0};
        const auto start2 = Clock::now();
        for (int t = 0; t < 4; ++t)
            pollers.emplace_back([&] {
                uint64_t n = 0;
                while (!stop.load(std::memory_order_relaxed)) {
                    XAsyncGetStatus(&block, false);
                    ++n;
                }
                polls.fetch_add(n);
            });
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
        stop.store(true);
        for (auto& t : pollers) t.join();
        std::printf("bench async_status_pending_4threads ns_per_call=%.1f\n",
                    ns_since(start2, polls.load()) * 4);
        XAsyncComplete(&block, S_OK, sizeof(uint32_t));
        uint32_t value = 0;
        XAsyncGetResult(&block, &kIdentity, sizeof(value), &value, nullptr);
        XTaskQueueTerminate(q, false, nullptr, nullptr);
        XTaskQueueCloseHandle(q);
    }
}

}  // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc > 1 && std::strcmp(argv[1], "bench") == 0) {
        bench();
        return 0;
    }
    std::printf("xtq_opt_test (%s)\n", switches());
    test_delayed();
    test_slow_immediate();
    test_pools();
    test_manual();
    test_async();
    if (g_failures) {
        std::printf("xtq_opt_test: %d of %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("xtq_opt_test: OK (%d checks)\n", g_checks);
    return 0;
}
