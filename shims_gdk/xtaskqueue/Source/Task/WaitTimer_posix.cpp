#include "pch.h"
#include "WaitTimer.h"

#include "gdk_env.h"
#include "gdk_thread.h"

#include <algorithm>

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;
using TimerDuration = std::chrono::nanoseconds;

namespace
{
    Deadline DeadlineFromDueTime(uint64_t dueTime) noexcept
    {
        return Deadline(std::chrono::duration_cast<Clock::duration>(TimerDuration(dueTime)));
    }

    uint64_t DueTimeFromDeadline(Deadline deadline) noexcept
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<TimerDuration>(deadline.time_since_epoch()).count());
    }

    thread_local void* t_callbackTimer = nullptr;
}

namespace OS
{
    class WaitTimerImpl;

    class TimerHeap
    {
    public:
        static TimerHeap& Get()
        {
            static TimerHeap* heap = new TimerHeap;
            return *heap;
        }

        TimerHeap()
            : m_offload(rt::gdk::env_switch("GTA6RT_GDK_TQ_TIMER_OFFLOAD"))
        {
        }

        std::mutex m_mutex;
        std::condition_variable m_idle;

        bool Push(WaitTimerImpl* timer, Deadline due, uint64_t generation);
        void Compact();

    private:
        struct Entry
        {
            Deadline due;
            uint64_t order;
            uint64_t generation;
            WaitTimerImpl* timer;
        };

        static bool Later(const Entry& a, const Entry& b)
        {
            return a.due != b.due ? a.due > b.due : a.order > b.order;
        }

        void Run() noexcept;
        void Supervise() noexcept;
        bool SpawnRunner();
        bool LiveEntryPending() const;

        std::condition_variable m_wake;
        std::condition_variable m_supervisorWake;
        std::vector<Entry> m_entries;
        std::vector<Deadline> m_callbackStarts;
        uint64_t m_order = 0;
        size_t m_compactAt = 64;
        uint32_t m_runners = 0;
        uint32_t m_idleRunners = 0;
        bool m_threadStarted = false;
        bool m_supervisorStarted = false;
        const bool m_offload;
    };

    class WaitTimerImpl
    {
        friend class TimerHeap;

    public:
        void AddRef()
        {
            ++m_refs;
        }

        void Release()
        {
            if (--m_refs == 0)
            {
                delete this;
            }
        }

        HRESULT Initialize(_In_opt_ void* context, _In_ WaitTimerCallback* callback)
        {
            m_context = context;
            m_callback = callback;
            m_heap = rt::gdk::env_switch("GTA6RT_GDK_TQ_TIMER_HEAP");
            return S_OK;
        }

        // A callback that tears down its own timer does not wait for itself; the callback must not touch the owner
        // after Terminate returns.
        void Terminate()
        {
            if (m_heap)
            {
                TimerHeap& heap = TimerHeap::Get();
                std::unique_lock<std::mutex> lock(heap.m_mutex);
                m_terminated = true;
                m_armed = false;
                ++m_generation;
                if (t_callbackTimer != this)
                {
                    heap.m_idle.wait(lock, [this] { return !m_running; });
                }
                return;
            }
            std::unique_lock<std::mutex> lock(m_mutex);
            m_terminated = true;
            m_armed = false;
            m_wake.notify_all();
            if (t_callbackTimer != this)
            {
                m_idle.wait(lock, [this] { return !m_running; });
            }
        }

        void Start(_In_ uint64_t dueTime)
        {
            if (m_heap)
            {
                TimerHeap& heap = TimerHeap::Get();
                std::lock_guard<std::mutex> lock(heap.m_mutex);
                if (m_terminated)
                {
                    return;
                }
                m_due = DeadlineFromDueTime(dueTime);
                m_armed = heap.Push(this, m_due, ++m_generation);
                return;
            }
            bool spawn = false;
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                if (m_terminated)
                {
                    return;
                }
                m_due = DeadlineFromDueTime(dueTime);
                m_armed = true;
                ++m_generation;
                if (!m_threadStarted)
                {
                    m_threadStarted = true;
                    spawn = true;
                    AddRef();
                }
            }
            if (spawn && !rt::gdk::spawn_detached([this] { Run(); }, "xtaskqueue timer"))
            {
                std::lock_guard<std::mutex> lock(m_mutex);
                m_threadStarted = false;
                Release();
                return;
            }
            m_wake.notify_all();
        }

        void Cancel()
        {
            if (m_heap)
            {
                std::lock_guard<std::mutex> lock(TimerHeap::Get().m_mutex);
                m_armed = false;
                ++m_generation;
                return;
            }
            std::lock_guard<std::mutex> lock(m_mutex);
            m_armed = false;
            ++m_generation;
            m_wake.notify_all();
        }

    private:
        void Run() noexcept
        {
            std::unique_lock<std::mutex> lock(m_mutex);
            while (!m_terminated)
            {
                if (!m_armed)
                {
                    m_wake.wait(lock);
                    continue;
                }
                const uint64_t generation = m_generation;
                const Deadline due = m_due;
                if (Clock::now() < due)
                {
                    m_wake.wait_until(lock, due, [&] { return m_terminated || m_generation != generation; });
                    continue;
                }
                m_armed = false;
                m_running = true;
                lock.unlock();
                t_callbackTimer = this;
                m_callback(m_context);
                t_callbackTimer = nullptr;
                lock.lock();
                m_running = false;
                m_idle.notify_all();
            }
            lock.unlock();
            Release();
        }

        std::atomic<uint32_t> m_refs{ 1 };
        std::mutex m_mutex;
        std::condition_variable m_wake;
        std::condition_variable m_idle;
        void* m_context = nullptr;
        WaitTimerCallback* m_callback = nullptr;
        Deadline m_due{};
        uint64_t m_generation = 0;
        bool m_armed = false;
        bool m_running = false;
        bool m_terminated = false;
        bool m_threadStarted = false;
        bool m_heap = false;
        bool m_refire = false;
    };

    bool TimerHeap::SpawnRunner()
    {
        ++m_runners;
        if (!rt::gdk::spawn_detached([this] { Run(); }, "xtaskqueue timers"))
        {
            --m_runners;
            return false;
        }
        return true;
    }

    bool TimerHeap::LiveEntryPending() const
    {
        for (const Entry& e : m_entries)
        {
            if (e.timer->m_armed && !e.timer->m_terminated && e.timer->m_generation == e.generation && !e.timer->m_running)
            {
                return true;
            }
        }
        return false;
    }

    void TimerHeap::Supervise() noexcept
    {
        constexpr auto kBudget = std::chrono::milliseconds(2);
        std::unique_lock<std::mutex> lock(m_mutex);
        for (;;)
        {
            if (m_callbackStarts.empty() || m_idleRunners != 0)
            {
                m_supervisorWake.wait(lock);
                continue;
            }
            const Deadline oldest = *std::min_element(m_callbackStarts.begin(), m_callbackStarts.end());
            if (Clock::now() < oldest + kBudget)
            {
                m_supervisorWake.wait_until(lock, oldest + kBudget);
                continue;
            }
            if (m_idleRunners == 0 && m_runners <= m_callbackStarts.size() && LiveEntryPending())
            {
                ++m_idleRunners;
                if (!SpawnRunner())
                {
                    --m_idleRunners;
                }
            }
            m_supervisorWake.wait_for(lock, kBudget);
        }
    }

    bool TimerHeap::Push(WaitTimerImpl* timer, Deadline due, uint64_t generation)
    {
        if (!m_threadStarted)
        {
            if (m_offload)
            {
                ++m_idleRunners;
                if (!SpawnRunner())
                {
                    --m_idleRunners;
                    return false;
                }
                if (rt::gdk::spawn_detached([this] { Supervise(); }, "xtaskqueue timer watch"))
                {
                    m_supervisorStarted = true;
                }
            }
            else if (!rt::gdk::spawn_detached([this] { Run(); }, "xtaskqueue timers"))
            {
                return false;
            }
            m_threadStarted = true;
        }
        if (m_entries.size() >= m_compactAt)
        {
            Compact();
            m_compactAt = (std::max)(size_t{ 64 }, 2 * m_entries.size());
        }
        timer->AddRef();
        m_entries.push_back({ due, ++m_order, generation, timer });
        std::push_heap(m_entries.begin(), m_entries.end(), Later);
        if (m_entries.front().timer == timer && m_entries.front().generation == generation)
        {
            m_wake.notify_one();
        }
        if (m_offload && m_idleRunners == 0)
        {
            m_supervisorWake.notify_one();
        }
        return true;
    }

    void TimerHeap::Compact()
    {
        std::vector<WaitTimerImpl*> dropped;
        auto keep = std::partition(m_entries.begin(), m_entries.end(), [](const Entry& e)
        {
            return e.timer->m_armed && !e.timer->m_terminated && e.timer->m_generation == e.generation;
        });
        for (auto it = keep; it != m_entries.end(); ++it)
        {
            dropped.push_back(it->timer);
        }
        m_entries.erase(keep, m_entries.end());
        std::make_heap(m_entries.begin(), m_entries.end(), Later);
        for (WaitTimerImpl* timer : dropped)
        {
            timer->Release();
        }
    }

    void TimerHeap::Run() noexcept
    {
        constexpr auto kSpareExit = std::chrono::seconds(2);
        std::unique_lock<std::mutex> lock(m_mutex);
        if (!m_offload)
        {
            ++m_idleRunners;
        }
        for (;;)
        {
            if (m_entries.empty())
            {
                if (m_offload && m_runners > 1)
                {
                    if (m_wake.wait_for(lock, kSpareExit) == std::cv_status::timeout && m_entries.empty() && m_runners > 1)
                    {
                        --m_runners;
                        --m_idleRunners;
                        return;
                    }
                    continue;
                }
                m_wake.wait(lock);
                continue;
            }
            const Entry top = m_entries.front();
            WaitTimerImpl* timer = top.timer;
            if (!timer->m_armed || timer->m_terminated || timer->m_generation != top.generation)
            {
                std::pop_heap(m_entries.begin(), m_entries.end(), Later);
                m_entries.pop_back();
                timer->Release();
                continue;
            }
            if (Clock::now() < top.due)
            {
                m_wake.wait_until(lock, top.due);
                continue;
            }
            std::pop_heap(m_entries.begin(), m_entries.end(), Later);
            m_entries.pop_back();
            if (timer->m_running)
            {
                timer->m_refire = true;
                timer->Release();
                continue;
            }
            timer->m_armed = false;
            timer->m_running = true;
            const Deadline started = Clock::now();
            if (m_offload)
            {
                --m_idleRunners;
                m_callbackStarts.push_back(started);
                if (m_idleRunners == 0 && !m_entries.empty())
                {
                    m_supervisorWake.notify_one();
                }
            }
            lock.unlock();
            t_callbackTimer = timer;
            timer->m_callback(timer->m_context);
            t_callbackTimer = nullptr;
            lock.lock();
            if (m_offload)
            {
                ++m_idleRunners;
                m_callbackStarts.erase(std::find(m_callbackStarts.begin(), m_callbackStarts.end(), started));
            }
            timer->m_running = false;
            if (timer->m_refire)
            {
                timer->m_refire = false;
                if (timer->m_armed && !timer->m_terminated)
                {
                    timer->AddRef();
                    m_entries.push_back({ timer->m_due, ++m_order, timer->m_generation, timer });
                    std::push_heap(m_entries.begin(), m_entries.end(), Later);
                    m_wake.notify_one();
                }
            }
            m_idle.notify_all();
            lock.unlock();
            timer->Release();
            lock.lock();
        }
    }

    WaitTimer::WaitTimer() noexcept
        : m_impl(nullptr)
    {}

    WaitTimer::~WaitTimer() noexcept
    {
        Terminate();
    }

    HRESULT WaitTimer::Initialize(_In_opt_ void* context, _In_ WaitTimerCallback* callback) noexcept
    {
        std::lock_guard<DefaultUnnamedMutex> lock{ m_mutex };
        if (m_impl.load() != nullptr || callback == nullptr)
        {
            ASSERT(FALSE);
            return E_UNEXPECTED;
        }

        std::unique_ptr<WaitTimerImpl> timer(new (std::nothrow) WaitTimerImpl);
        RETURN_IF_NULL_ALLOC(timer.get());
        RETURN_IF_FAILED(timer->Initialize(context, callback));

        m_impl = timer.release();

        return S_OK;
    }

    void WaitTimer::Terminate() noexcept
    {
        WaitTimerImpl* timer;
        {
            std::lock_guard<DefaultUnnamedMutex> lock{ m_mutex };
            timer = m_impl.exchange(nullptr);
        }
        if (timer != nullptr)
        {
            timer->Terminate();
            timer->Release();
        }
    }

    void WaitTimer::Start(_In_ uint64_t dueTime) noexcept
    {
        std::lock_guard<DefaultUnnamedMutex> lock{ m_mutex };
        if (WaitTimerImpl* timer = m_impl.load())
        {
            timer->Start(dueTime);
        }
    }

    void WaitTimer::Cancel() noexcept
    {
        std::lock_guard<DefaultUnnamedMutex> lock{ m_mutex };
        if (WaitTimerImpl* timer = m_impl.load())
        {
            timer->Cancel();
        }
    }

    uint64_t WaitTimer::GetCurrentTime() noexcept
    {
        return DueTimeFromDeadline(Clock::now());
    }

    uint64_t WaitTimer::GetDueTime(_In_ uint32_t msFromNow) noexcept
    {
        Deadline deadline = Clock::now() + std::chrono::milliseconds(msFromNow);
        return DueTimeFromDeadline(deadline);
    }

    void WaitTimerSetTestHooks(_In_opt_ WaitTimerTestHooks*) noexcept
    {
    }
}
