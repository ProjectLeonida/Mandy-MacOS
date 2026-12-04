#pragma once
// Console command-list memory writes and waits (docs/d3d12_xs_console_abi.md §5.5): the runtime half of list slots
// 71-74 (newer layout; 69-72 in the older one). Included by d3d12_xs_device.cpp only; the list and queue proxies
// there record and submit, this header keeps what has to outlive a call: the writes and waits in flight and the
// threads that settle them.
//
// What the console does. `WriteValueBottomOfPipeX`-style writes store 32 or 64 bits into title memory once the GPU
// work recorded before them has finished; a wait stops the queue's command processor until the 32 or 64 bits at an
// address compare true against a reference. The title chains jobs across its queues this way: a compute list waits
// at its start for a value a direct list writes as its first calls, and a direct list waits for values compute lists
// write near their end (measured on the retail title at the story load: `wait64(address, >=, tag)` on addresses
// other lists `write64(address, tag)`).
//
// What this runtime does. Neither has a D3D12 or Vulkan command. The proxy records them per list part (a list is
// cut at a wait recorded after work, d3d12_xs_device.cpp "list cut"), and the queue proxy submits part by part
// (writes recorded before a part's first wait land before it):
// - A part's writes land after the part has run: the queue proxy signals the queue's `written` fence behind the
//   lists of a group and the pump, a thread of its own, stores the values with the CPU once that fence is reached
//   (kernel_writes::store: one locked access for an aligned value, as any host write into title memory, so the
//   slot-133 shadows see it; an arena offset and a page xmem keeps PAGE_NOACCESS land through src/value_write_sink.h,
//   see land()). Later than the console, never earlier: a write in the middle of a part lands when the
//   whole part is done. Writes land in the order they were submitted, across queues too: the fences are read newest
//   first, so a write whose work waited for an older one (a relay, a title fence) is never seen done before it.
//   A timestamp write (write64 flags 1 and 2) lands the GPU's timestamp for its place in the list (Timestamps).
// - A wait that is met when its part is submitted costs nothing. One that a write still in flight will meet is
//   turned into a GPU wait on that write's fence (relay: the queue waits on the writer's `written` value, so the
//   GPU orders the two queues without a CPU round trip). Any other wait makes the queue wait on its `gate` fence,
//   which is signalled from the CPU once the memory compares true or the wait has timed out. The Vulkan layer
//   holds a queue's later work, Signals included, behind an unsatisfied fence wait without blocking the caller
//   (src/queue_holds.h), so the submitting thread never waits here.
// - The thread that signals a gate runs the work the layer held behind it (QueueHolds: the held lists' submission,
//   the shadow refresh, a deferred Present). That is the releaser, a second thread: the pump only decides, so
//   writes keep landing and other gates keep timing out while held work runs.
// Bounded: a gate is signalled after LEONIDA_VALUE_WAIT_TIMEOUT_MS (default 200 ms) whatever memory holds, counted
// from when the gates before it on its queue opened, and logged once per address. Short timeouts (4 ms) go to an
// address that timed out three times in a row, and, once four gates in a row timed out (the title waits for values
// no modelled write stores, a new address each frame), to every wait whose address was never met: a frame then pays
// a few milliseconds, not the full timeout, per such wait. A wait cut short is watched for the rest of the full
// timeout: met in that time, its address keeps the full timeout from then on. A gate cut short that is met within
// its short timeout gives every wait the full timeout again.
// LEONIDA_LIST_VALUES=0 drops both methods (the behaviour before this file).
//
// Metal copy of d3d12_vulkan/shims/d3d12_xs_list_values.h (sha256/16 52b8e56f905f73a8), compiled instead of it where
// the module's clang overlay names it. Differences, all in Pump:
// - GTA6RT_METAL_WAIT_WRITER (unset or 1: on with a 3,000 ms cap; 0: off, the upstream behaviour; N: a cap of N ms):
//   a gate whose time is up stays shut while one of its unmet waits has a known writer (a list write in flight that
//   meets it, or a list write landed at its address before) and opens when memory compares true, as the console's
//   queue would. A gate held that long past its timeout opens at the cap with a loud line, and its addresses lose the
//   known writer until a list write lands there again (for good after two caps).
// - Every gate that opens with its waits unmet is classified (writer in flight, writer known but not submitted, no
//   writer) by queue kind, the producer's write landing after such a release is timed, and the counts go to the 10 s
//   summary and to leonida::value_wait_tally (the present check prints them per world frame).
// - GTA6RT_METAL_WAIT_LOG=N: the first N gate outcomes, one line each, with a steady-clock time.
// - GTA6RT_METAL_WAIT_STRICT=1 (implies WAIT_WRITER and WAIT_RELAY): the console's rule, a wait never times out,
//   whoever writes its value (a list write, the CPU, a writer this layer drops). A gate opens when memory compares
//   true or a GPU relay takes it over; no demotion. A gate shut 2 s is logged, and again every 2 s; at
//   GTA6RT_METAL_WAIT_STRICT_CAP_MS (default 10000) it opens with a STRICT CAP line (a bug to chase, not a mode), and
//   an address capped twice gets the upstream timeout from then on. The relay is also tried on the thread that adds
//   a matching write, so the consumer is replayed while the producer runs.
// - Census, log only, always: per 10 s window, the gates opened by outcome and by how long they stood, and the work
//   each queue holds (operations, lists, IR bytes, pins).

#include <windows.h>
#include <d3d12.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../../d3d12_vulkan/shims/d3d12_xs_device.h"    // console_value_met, ListValueStats
#include "../../d3d12_vulkan/src/title_page_watch.h"     // leonida::kernel_writes::store
#include "../../d3d12_vulkan/src/value_write_sink.h"     // leonida::value_sink: the arena and xmem's PAGE_NOACCESS pages
#include "../../d3d12_metal/shims/value_wait_tally.h"    // leonida::value_wait_tally: per world frame

namespace rt::d3d12::metal_gates {
// d3d12_metal/shims/d3d12_com.cpp (GTA6RT_METAL_WAIT_RELAY): the work `queue` holds behind its wait on `gate` at
// `value` also waits on each writer fence; false while that is not possible yet.
bool relay(ID3D12CommandQueue* queue, ID3D12Fence* gate, std::uint64_t value, ID3D12Fence* const* fences,
           const std::uint64_t* values, std::size_t count);
// The work `queue`'s Metal layer holds now: out[0] operations, [1] lists, [2] IR bytes of those lists, [3] pins they
// keep, [4] pins kept until submitted work completes. False when the queue is busy (not waited for) or unknown.
bool held_work(ID3D12CommandQueue* queue, std::uint64_t* out, std::size_t count);
}  // namespace rt::d3d12::metal_gates

namespace rt::d3d12_xs::list_values {

struct Wait {
    std::uint64_t address;
    std::uint64_t reference;
    std::uint32_t comparison;
    bool wide;  // 64 bits; else the low 32 bits of memory and reference are compared
};

enum class WriteKind : std::uint8_t { value, gpu_timestamp, system_timestamp };

// The GPU timestamps of write64 flags 1 and 2: one timestamp query heap and one readback buffer per device, used as
// a ring of slots. A timestamp write takes a slot where the title records it: EndQuery(TIMESTAMP) on the real list
// (the Vulkan layer writes it at the bottom of the pipe, after the work recorded before it) and a ResolveQueryData of
// that one slot into the readback right after. The pump reads the slot once the part's fence has passed. The ticks
// are those of the queue's GetTimestampFrequency, which is what the queue proxy answers the title's frequency query
// with (newer layout slot 18).
class Timestamps {
public:
    static constexpr std::uint32_t kSlots = 4096;  // a few per frame: a slot comes back after hundreds of frames

    Timestamps(const Timestamps&) = delete;
    Timestamps& operator=(const Timestamps&) = delete;
    ~Timestamps() {
        if (readback_) {
            if (values_) readback_->Unmap(0, nullptr);
            readback_->Release();
        }
        if (heap_) heap_->Release();
    }

    // Null when the device cannot make the heap or the buffer: timestamps then come from the CPU clock at landing.
    static std::shared_ptr<Timestamps> create(ID3D12Device* device) {
        if (!device) return nullptr;
        auto stamps = std::shared_ptr<Timestamps>(new (std::nothrow) Timestamps);
        if (!stamps) return nullptr;
        D3D12_QUERY_HEAP_DESC heap{};
        heap.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        heap.Count = kSlots;
        if (FAILED(device->CreateQueryHeap(&heap, __uuidof(ID3D12QueryHeap),
                                           reinterpret_cast<void**>(&stamps->heap_))) ||
            !stamps->heap_)
            return nullptr;
        D3D12_HEAP_PROPERTIES readback{};
        readback.Type = D3D12_HEAP_TYPE_READBACK;
        D3D12_RESOURCE_DESC buffer{};
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        buffer.Width = kSlots * sizeof(std::uint64_t);
        buffer.Height = 1;
        buffer.DepthOrArraySize = 1;
        buffer.MipLevels = 1;
        buffer.SampleDesc.Count = 1;
        buffer.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        void* mapped = nullptr;
        if (FAILED(device->CreateCommittedResource(&readback, D3D12_HEAP_FLAG_NONE, &buffer,
                                                   D3D12_RESOURCE_STATE_COPY_DEST, nullptr, __uuidof(ID3D12Resource),
                                                   reinterpret_cast<void**>(&stamps->readback_))) ||
            !stamps->readback_ || FAILED(stamps->readback_->Map(0, nullptr, &mapped)) || !mapped)
            return nullptr;
        stamps->values_ = static_cast<volatile std::uint64_t*>(mapped);
        return stamps;
    }

    // A slot for a timestamp recorded now, its readback value cleared (a slot the GPU has not written reads 0).
    std::uint32_t take() {
        const std::uint32_t slot = next_.fetch_add(1, std::memory_order_relaxed) % kSlots;
        values_[slot] = 0;
        return slot;
    }

    ID3D12QueryHeap* heap() const { return heap_; }
    ID3D12Resource* readback() const { return readback_; }
    std::uint64_t read(std::uint32_t slot) const { return slot < kSlots ? values_[slot] : 0; }

private:
    Timestamps() = default;
    ID3D12QueryHeap* heap_ = nullptr;
    ID3D12Resource* readback_ = nullptr;
    volatile std::uint64_t* values_ = nullptr;
    std::atomic<std::uint32_t> next_{0};
};

struct Write {
    std::uint64_t address;
    std::uint64_t value;
    std::uint8_t bytes;  // 4 or 8
    WriteKind kind;
    // A timestamp the GPU takes at the write's place in its list (null: the CPU clock at landing; a write that lands
    // before its part has run drops it, see ValueSubmission::part).
    std::shared_ptr<const Timestamps> stamps = nullptr;
    std::uint32_t slot = 0;
};

struct Counters {
    std::atomic<std::uint64_t> writes_recorded{0}, writes_landed{0}, writes_failed{0};
    std::atomic<std::uint64_t> waits_recorded{0}, waits_met_at_submit{0}, waits_relayed{0};
    std::atomic<std::uint64_t> gates_held{0}, gates_met{0}, gates_timed_out{0};
    std::atomic<std::uint64_t> cuts{0}, cuts_deferred{0}, cut_failures{0};
    // Gates given the short timeout, times every wait was demoted to it, short waits met in the rest of the full
    // timeout (late), writes and waits on bundles (not modelled: a bundle is never cut).
    std::atomic<std::uint64_t> gates_short{0}, demotions{0}, late_met{0}, bundle_ops{0};
    // The releaser's gate signals and the time they took (the held work they ran), the pump's longest pass.
    std::atomic<std::uint64_t> releases{0}, release_us{0}, release_us_max{0}, pass_us_max{0}, release_stalls{0};
    // Queue slot 31 (CopyPageMappingsBatchX): applied at the call, deferred behind held work, deferred ones that
    // failed, and the longest the call waited for the queue's earlier work.
    std::atomic<std::uint64_t> remaps_now{0}, remaps_deferred{0}, remaps_failed{0}, remap_wait_us_max{0};
    // Timestamp writes (write64 flags 1 and 2) landed with the GPU's timestamp, and with the CPU clock at landing.
    std::atomic<std::uint64_t> stamps_gpu{0}, stamps_cpu{0};
    // List slot 71/72 writes handed to the GPU-label path (LEONIDA_GPU_LABELS) of a list these values do not track.
    std::atomic<std::uint64_t> labels_handed{0};
    // Writes landed through the fallbacks (src/value_write_sink.h): in the GPU address arena (an arena offset is never
    // stored to as a host address), and through xmem's own mapping of a page the title's view keeps PAGE_NOACCESS.
    // Both are also counted in writes_landed.
    std::atomic<std::uint64_t> writes_arena{0}, writes_title_pages{0};
};

inline Counters& counters() {
    static Counters* c = new Counters;  // immortal: the threads may still count during teardown
    return *c;
}

inline void bump(std::atomic<std::uint64_t>& counter, std::uint64_t by = 1) {
    counter.fetch_add(by, std::memory_order_relaxed);
}

inline void raise_to(std::atomic<std::uint64_t>& counter, std::uint64_t value) {
    std::uint64_t seen = counter.load(std::memory_order_relaxed);
    while (seen < value && !counter.compare_exchange_weak(seen, value, std::memory_order_relaxed)) {
    }
}

// LEONIDA_LIST_VALUES=0 turns both methods back into the no-ops they were. Read once; a test can set it (lists made
// afterwards follow it).
inline std::atomic<int>& enabled_state() {
    static std::atomic<int> state{-1};
    return state;
}
inline bool enabled() {
    int state = enabled_state().load(std::memory_order_relaxed);
    if (state < 0) {
        char value[8] = {};
        std::size_t length = 0;
        state = getenv_s(&length, value, sizeof(value), "LEONIDA_LIST_VALUES") != 0 || std::strcmp(value, "0") != 0;
        enabled_state().store(state, std::memory_order_relaxed);
    }
    return state != 0;
}
inline void set_enabled(bool on) { enabled_state().store(on ? 1 : 0, std::memory_order_relaxed); }

// The value a wait looks at, read through the kernel: memory that is not there is reported instead of faulting (a
// fault would run every vectored handler of the process, the D3D12 layer's write-fault handler among them, from a
// thread that may hold the pump's lock). The kernel's copy is not one access, so a value read while another thread
// stores it could mix the two: it is read until two reads agree.
inline bool read_value(std::uint64_t address, bool wide, std::uint64_t& value) {
    value = 0;
    if (!address) return false;
    const SIZE_T bytes = wide ? 8 : 4;
    const auto* at = reinterpret_cast<const void*>(static_cast<std::uintptr_t>(address));
    std::uint64_t last = 0;
    for (int attempt = 0; attempt < 4; ++attempt) {
        std::uint64_t now = 0;
        SIZE_T got = 0;
        if (!ReadProcessMemory(GetCurrentProcess(), at, &now, bytes, &got) || got != bytes) return false;
        if (attempt && now == last) break;
        last = now;
    }
    value = last;
    return true;
}

// Memory that cannot be read meets the wait: nothing could ever change it for the GPU either.
inline bool met_now(const Wait& wait) {
    std::uint64_t value = 0;
    if (!read_value(wait.address, wait.wide, value)) return true;
    return console_value_met(wait.comparison, value, wait.reference, wait.wide);
}

// One per queue proxy, made at its first submission of a list part with writes or an unmet wait. The fences are the
// real device's; their values only rise. `gate_value` and `written_value` are advanced by the submitting thread
// under the queue proxy's order lock; the threads only read the values they were handed.
struct QueueValues {
    ID3D12Fence* gate = nullptr;     // the queue waits on it at an unmet wait; the releaser signals it
    ID3D12Fence* written = nullptr;  // the queue signals it behind a group of parts that write
    std::uint64_t gate_value = 0;
    std::uint64_t written_value = 0;
    std::uint64_t last_gpu_stamp = 0;  // the pump's only: the last GPU timestamp landed for this queue
    int kind = 0;                      // 0 direct, 1 compute, 2 copy (the gate diagnostics)
    ID3D12CommandQueue* owner = nullptr;  // the real queue (one reference), for GTA6RT_METAL_WAIT_RELAY

    QueueValues() = default;
    QueueValues(const QueueValues&) = delete;
    QueueValues& operator=(const QueueValues&) = delete;
    ~QueueValues() {
        if (gate) gate->Release();
        if (written) written->Release();
        if (queue_) queue_->Release();
        if (owner) owner->Release();
    }

    // Null when a fence cannot be made: the caller then submits as before (waits run on, writes are dropped).
    static std::shared_ptr<QueueValues> create(ID3D12Device* device, ID3D12CommandQueue* queue) {
        if (!device) return nullptr;
        auto values = std::shared_ptr<QueueValues>(new (std::nothrow) QueueValues);
        if (!values) return nullptr;
        if (FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                       reinterpret_cast<void**>(&values->gate))) ||
            !values->gate ||
            FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, __uuidof(ID3D12Fence),
                                       reinterpret_cast<void**>(&values->written))) ||
            !values->written)
            return nullptr;
        if (queue) {
            const D3D12_COMMAND_LIST_TYPE type = queue->GetDesc().Type;
            values->kind = type == D3D12_COMMAND_LIST_TYPE_COMPUTE ? 1 : type == D3D12_COMMAND_LIST_TYPE_COPY ? 2 : 0;
            queue->AddRef();
            values->owner = queue;
        }
        LARGE_INTEGER frequency{};
        QueryPerformanceFrequency(&frequency);
        values->qpc_frequency_ = static_cast<std::uint64_t>(frequency.QuadPart);
        UINT64 gpu_frequency = 0;
        if (queue && SUCCEEDED(queue->GetTimestampFrequency(&gpu_frequency)) && gpu_frequency) {
            values->gpu_frequency_ = gpu_frequency;
            queue->AddRef();
            values->queue_ = queue;
            const auto started = std::chrono::steady_clock::now();
            values->calibrate();
            // A queue without calibrated timestamps answers by stalling itself (the layer's fallback): such a queue
            // is calibrated once, here, and not again from the pump.
            values->recalibrate_ = std::chrono::steady_clock::now() - started < std::chrono::milliseconds(2);
        }
        return values;
    }

    // The GPU's timestamp (in the queue's GetTimestampFrequency ticks) for a QueryPerformanceCounter value, from the
    // queue's clock calibration: gpu0 + (qpc - cpu0) * gpu_frequency / qpc_frequency. Without one, the QPC value.
    std::uint64_t gpu_ticks_at(std::uint64_t qpc) {
        const Calibration c = calibration();
        if (!c.cpu0 || !gpu_frequency_ || !qpc_frequency_) return qpc;
        return qpc >= c.cpu0 ? c.gpu0 + scale(qpc - c.cpu0, gpu_frequency_, qpc_frequency_)
                             : c.gpu0 - (std::min)(c.gpu0, scale(c.cpu0 - qpc, gpu_frequency_, qpc_frequency_));
    }

    // The QueryPerformanceCounter value at which the GPU's clock read `ticks`, the other way round. 0 without a
    // calibration.
    std::uint64_t qpc_at(std::uint64_t ticks) {
        const Calibration c = calibration();
        if (!c.cpu0 || !gpu_frequency_ || !qpc_frequency_) return 0;
        return ticks >= c.gpu0 ? c.cpu0 + scale(ticks - c.gpu0, qpc_frequency_, gpu_frequency_)
                               : c.cpu0 - (std::min)(c.cpu0, scale(c.gpu0 - ticks, qpc_frequency_, gpu_frequency_));
    }

    std::uint64_t gpu_frequency() const { return gpu_frequency_; }

private:
    struct Calibration {
        std::uint64_t gpu0 = 0, cpu0 = 0;
    };

    // value * to / from without overflowing 64 bits for any uptime.
    static std::uint64_t scale(std::uint64_t value, std::uint64_t to, std::uint64_t from) {
        const std::uint64_t whole = value / from, part = value % from;
        return whole * to + part * to / from;
    }

    void calibrate() {
        UINT64 gpu = 0, cpu = 0;
        if (!queue_ || FAILED(queue_->GetClockCalibration(&gpu, &cpu)) || !cpu) return;
        std::lock_guard lock(clock_mutex_);
        calibration_ = {gpu, cpu};
        calibrated_at_ = std::chrono::steady_clock::now();
    }

    // The two clocks drift apart by some parts per million: the pump calibrates again once a second.
    Calibration calibration() {
        if (recalibrate_ && std::chrono::steady_clock::now() - calibrated_at_.load() > std::chrono::seconds(1))
            calibrate();
        std::lock_guard lock(clock_mutex_);
        return calibration_;
    }

    ID3D12CommandQueue* queue_ = nullptr;  // the real queue (one reference), for GetClockCalibration
    std::uint64_t gpu_frequency_ = 0, qpc_frequency_ = 0;
    bool recalibrate_ = false;
    std::mutex clock_mutex_;
    Calibration calibration_;
    std::atomic<std::chrono::steady_clock::time_point> calibrated_at_{};
};

// The two threads that land writes and open gates. One pair per process, made on first use; stop() ends them before
// the process exits, so neither is cut off inside the layer (holding QueueHolds' pump lock, say).
// - The pump lands writes whose fence was reached and decides which gates open (met, timed out, or an action's
//   turn). It never signals a gate: it hands them, in each queue's order, to
// - the releaser, which signals them (after running the action of an action gate). The Signal runs the work the
//   layer held behind the gate, which can take a while; the pump goes on meanwhile.
class Pump {
public:
    static Pump& get() {
        static Pump* pump = new Pump;  // immortal: a late submission may still reach it during teardown
        return *pump;
    }

    // Writes that land once `queue->written` reaches `value`. The caller signalled that value on the queue and
    // asked the fence to set wake() on it (SetEventOnCompletion), so the pump needs no polling for writes.
    void add_writes(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::vector<Write> writes) {
        if (writes.empty() || exiting_.load(std::memory_order_relaxed)) return;  // stop(): see there
        {
            std::lock_guard lock(mutex_);
            note_queue(queue);
            writes_.push_back({std::move(queue), value, std::move(writes)});
        }
        start_or_settle();
        if (strict_ && relay_on_ && releaser_ && !stop_.load(std::memory_order_relaxed)) relay_now();
    }

    // The queue waits on `queue->gate` for `value`: signalled once every wait is met, or the gate timed out. Its
    // time starts when the gates before it on its queue have opened (start_gate).
    void add_gate(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::vector<Wait> waits) {
        if (exiting_.load(std::memory_order_relaxed)) return;  // stop(): never signalled, see there
        {
            std::lock_guard lock(mutex_);
            note_queue(queue);
            if (strict_) for (const Wait& wait : waits) strict_check(wait);
            Gate gate;
            gate.queue = std::move(queue);
            gate.value = value;
            gate.waits = std::move(waits);
            gates_.push_back(std::move(gate));
        }
        start_or_settle();
    }

    // The queue waits on `queue->gate` for `value`, which the releaser signals after running `action`, once
    // `queue->written` reaches `after` (the caller signalled it on the queue and set wake() on it): something the
    // CPU does at a point of the queue's timeline, after the work before it and before the work after it. No
    // timeout. False when the threads do not run (the caller then does it the synchronous way).
    bool add_action(std::shared_ptr<QueueValues> queue, std::uint64_t value, std::uint64_t after,
                    std::function<void()> action) {
        if (!start()) return false;
        {
            std::lock_guard lock(mutex_);
            Gate gate;
            gate.queue = std::move(queue);
            gate.value = value;
            gate.started = true;
            gate.since = Clock::now();
            gate.deadline = Clock::time_point::max();
            gate.after = after;
            gate.action = std::move(action);
            gates_.push_back(std::move(gate));
        }
        SetEvent(wake_);
        return true;
    }

    // A write still in flight that will meet `wait` when it lands: the fence and value whose completion lands it
    // (the earliest such write). False when there is none.
    bool relay(const Wait& wait, ID3D12Fence*& fence, std::uint64_t& value) {
        std::lock_guard lock(mutex_);
        const std::uint8_t need = wait.wide ? 8 : 4;
        for (const WriteGroup& group : writes_)
            for (const Write& write : group.writes)
                if (write.kind == WriteKind::value && write.address == wait.address && write.bytes >= need &&
                    console_value_met(wait.comparison, write.value, wait.reference, wait.wide)) {
                    fence = group.queue->written;
                    value = group.value;
                    return true;
                }
        return false;
    }

    HANDLE wake() const { return wake_; }

    // stop() ran: nothing new is landed or opened (the process is ending).
    bool stopped() const { return exiting_.load(std::memory_order_relaxed); }

    // Starts the threads if they are not running yet; true while they run.
    bool start() {
        std::call_once(start_, [this] {
            if (wake_) {
                thread_ = CreateThread(nullptr, 0, &Pump::pump_main, this, 0, nullptr);
                if (thread_) releaser_ = CreateThread(nullptr, 0, &Pump::releaser_main, this, 0, nullptr);
                if (thread_ && !releaser_) {  // the pump alone would wait for a releaser forever
                    stop_.store(true, std::memory_order_relaxed);
                    SetEvent(wake_);
                    WaitForSingleObject(thread_, INFINITE);
                    CloseHandle(thread_);
                    thread_ = nullptr;
                }
            }
            if (!releaser_)
                std::fprintf(stderr, "[rt] d3d12_xs: no threads for list memory writes and waits (error %lu): "
                                     "writes land at submission and waits run on\n", GetLastError());
            else
                std::fprintf(stderr, "[rt] d3d12_xs: list memory writes land after their part ran, waits hold their "
                                     "queue (timeout %u ms)\n", timeout_ms_.load(std::memory_order_relaxed));
        });
        return releaser_ && !stop_.load(std::memory_order_relaxed);
    }

    void set_timeout_ms(unsigned ms) { timeout_ms_.store(ms ? ms : 1, std::memory_order_relaxed); }

    // Test helper: true once nothing is in flight, polling for up to `ms`.
    bool idle(unsigned ms) {
        const auto until = Clock::now() + std::chrono::milliseconds(ms);
        for (;;) {
            {
                std::lock_guard lock(mutex_);
                std::lock_guard release(release_mutex_);
                if (writes_.empty() && gates_.empty() && !busy_ && releases_.empty() && !releasing_) return true;
            }
            if (Clock::now() >= until) return false;
            if (wake_) SetEvent(wake_);
            Sleep(1);
        }
    }

    // Before the process exits: both threads finish what they are doing (a held submission the releaser is running,
    // say) and end, waiting up to `ms` for them. Gates not signalled yet stay shut and their actions do not run, and
    // writes and gates added afterwards are dropped: signalling any of them from another thread could open a gate
    // whose remap was skipped, or signal a gate value above one still to come. The queues' held work is not run at
    // exit.
    void stop(unsigned ms) {
        if (exiting_.exchange(true, std::memory_order_relaxed)) return;
        stop_.store(true, std::memory_order_relaxed);
        if (wake_) SetEvent(wake_);
        {
            std::lock_guard release(release_mutex_);
        }
        release_ready_.notify_all();
        HANDLE threads[2];
        DWORD count = 0;
        if (thread_) threads[count++] = thread_;
        if (releaser_) threads[count++] = releaser_;
        if (count && WaitForMultipleObjects(count, threads, TRUE, ms) == WAIT_TIMEOUT)
            std::fprintf(stderr, "[rt] d3d12_xs: list value threads still busy after %u ms at exit\n", ms);
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr unsigned kDemoteAfter = 3;        // timeouts in a row before an address gets the short timeout
    static constexpr unsigned kDemoteAllAfter = 4;     // gates timed out in a row before every wait gets it
    static constexpr unsigned kDemotedTimeoutMs = 4;
    static constexpr unsigned kPollMs = 1;             // while a gate waits for memory nobody tells us about
    static constexpr std::size_t kMaxStreaks = 256;    // addresses whose timeouts are counted (least recently used go)
    static constexpr std::size_t kMaxLate = 64;        // waits cut short watched for the rest of the full timeout
    static constexpr std::uint64_t kStallMs = 1000;    // a gate Signal this long is reported (watch_releaser)

    struct WriteGroup {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value;
        std::vector<Write> writes;
    };
    struct Gate {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value = 0;
        std::vector<Wait> waits;
        Clock::time_point deadline;    // set by start_gate
        Clock::time_point since;
        bool started = false;          // the gates before it on its queue have opened: its time runs
        bool cut_short = false;        // given the short timeout
        bool held = false;             // kept shut past its time for a known writer (GTA6RT_METAL_WAIT_WRITER)
        unsigned watched = 0;          // GTA6RT_METAL_WAIT_STRICT: watchdog lines said for it
        std::uint64_t after = 0;      // action gates: the queue's `written` value the action runs behind
        std::function<void()> action;  // null: a memory wait
    };
    struct Release {
        std::shared_ptr<QueueValues> queue;
        std::uint64_t value;
        std::function<void()> action;
    };
    struct Streak {
        std::uint64_t address;
        unsigned timeouts;   // in a row
        bool logged;
        bool met;            // a wait for it was met once (in time or late): it keeps the full timeout when every
                             // wait is demoted
        std::uint64_t used;  // use_clock_ at its last use
    };
    struct Late {
        Wait wait;
        Clock::time_point until;
    };

    // Metal copy: a wait whose gate opened unmet, until a list write that meets it lands (or kMaxReleased newer ones).
    struct Released {
        Wait wait;
        Clock::time_point at;
    };
    static constexpr std::size_t kMaxReleased = 256;
    static constexpr std::size_t kMaxWritten = 16384;  // addresses a list write landed at (the known writers)
    static constexpr unsigned kWriterCapMs = 3000;
    static constexpr unsigned kCapsPerAddress = 2;
    enum class Writer : std::uint8_t { none, known, in_flight };
    struct WriterCounters {
        std::atomic<std::uint64_t> held{0}, held_met{0}, held_capped{0}, held_ms_max{0}, relayed{0};
        std::atomic<std::uint64_t> open[3]{}, open_kind[3]{}, late{0}, late_ms_sum{0}, late_ms_max{0};
    };
    static constexpr unsigned kStrictCapMs = 10000;
    static constexpr unsigned kStrictWatchMs = 2000;
    static constexpr std::size_t kMaxQueues = 16;     // queues the census asks for their held work
    static constexpr std::size_t kBuckets = 9;        // how long a gate stood: <1, <4, <16, <64, <200, <1000, <2000,
                                                      // <10000 ms, longer
    // Since the last 10 s line (the census) and over the run (strict mode).
    struct WindowCounters {
        std::atomic<std::uint64_t> opened{0}, met{0}, relayed{0}, relayed_at_write{0}, unmet{0}, capped{0};
        std::atomic<std::uint64_t> stood[kBuckets]{};
    };
    struct StrictCounters {
        std::atomic<std::uint64_t> watched{0}, capped{0}, fallback{0}, relayed_at_write{0}, misaligned{0},
            unreadable{0};
    };

    Pump() {
        wake_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        timer_ = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
        unsigned timeout = 200;
        char text[16] = {};
        std::size_t length = 0;
        if (getenv_s(&length, text, sizeof(text), "LEONIDA_VALUE_WAIT_TIMEOUT_MS") == 0 && text[0]) {
            const unsigned long parsed = std::strtoul(text, nullptr, 10);
            if (parsed > 0 && parsed < 600000) timeout = static_cast<unsigned>(parsed);
        }
        timeout_ms_.store(timeout, std::memory_order_relaxed);
        text[0] = 0;
        writer_cap_ms_ = kWriterCapMs;
        if (getenv_s(&length, text, sizeof(text), "GTA6RT_METAL_WAIT_WRITER") == 0 && text[0]) {
            const unsigned long parsed = std::strtoul(text, nullptr, 10);
            writer_cap_ms_ = parsed == 1 ? kWriterCapMs : parsed >= 100 && parsed <= 60000 ? unsigned(parsed) : 0;
            if (parsed && !writer_cap_ms_)
                std::fprintf(stderr, "[rt] d3d12_xs: GTA6RT_METAL_WAIT_WRITER=%s is not 0, 1 or 100..60000 ms; off\n",
                             text);
        }
        text[0] = 0;
        relay_on_ = writer_cap_ms_ != 0;
        if (getenv_s(&length, text, sizeof(text), "GTA6RT_METAL_WAIT_RELAY") == 0 && std::strcmp(text, "0") == 0)
            relay_on_ = false;
        text[0] = 0;
        if (getenv_s(&length, text, sizeof(text), "GTA6RT_METAL_WAIT_STRICT") == 0 && text[0]) {
            if (std::strcmp(text, "1") == 0) {
                strict_ = true;
                text[0] = 0;
                if (getenv_s(&length, text, sizeof(text), "GTA6RT_METAL_WAIT_STRICT_CAP_MS") == 0 && text[0]) {
                    const unsigned long parsed = std::strtoul(text, nullptr, 10);
                    if (parsed >= 100 && parsed <= 600000)
                        strict_cap_ms_ = static_cast<unsigned>(parsed);
                    else
                        std::fprintf(stderr, "[rt] d3d12_xs: GTA6RT_METAL_WAIT_STRICT_CAP_MS=%s is not 100..600000 ms; "
                                             "%u\n", text, strict_cap_ms_);
                }
                writer_cap_ms_ = strict_cap_ms_;
                relay_on_ = true;
            } else {
                std::fprintf(stderr, "[rt] d3d12_xs: GTA6RT_METAL_WAIT_STRICT=%s is not 0 or 1; off\n", text);
            }
        }
        text[0] = 0;
        if (getenv_s(&length, text, sizeof(text), "GTA6RT_METAL_WAIT_LOG") == 0 && text[0])
            log_left_ = static_cast<unsigned>(std::strtoul(text, nullptr, 10));
        leonida::value_wait_tally::tally().active.store(true, std::memory_order_relaxed);
        if (strict_)
            std::fprintf(stderr, "[rt] d3d12_xs (Metal copy): GTA6RT_METAL_WAIT_STRICT: a wait never times out (no "
                                 "demotion); watchdog line every %u ms, STRICT CAP at %u ms (an address capped %u "
                                 "times gets the upstream %u ms); writers submitted to Metal take over the wait on the "
                                 "GPU, tried when the write is added\n",
                         kStrictWatchMs, strict_cap_ms_, kCapsPerAddress, timeout);
        else
            std::fprintf(stderr, "[rt] d3d12_xs (Metal copy): a gate past its timeout with a known writer %s\n",
                         writer_cap_ms_ ? "stays shut until met (GTA6RT_METAL_WAIT_WRITER)" : "opens as upstream");
        if (writer_cap_ms_ && !strict_)
            std::fprintf(stderr, "[rt] d3d12_xs (Metal copy): hard cap %u ms a gate; writers submitted to Metal %s\n",
                         writer_cap_ms_, relay_on_ ? "take over the wait on the GPU (GTA6RT_METAL_WAIT_RELAY)"
                                                   : "are waited for on the CPU");
    }

    // Without the threads (none could be made, or stop() ran) nothing could land later: what is queued is settled
    // right here, writes at once and gates opened, which is the order before this file, not a hang.
    void start_or_settle() {
        if (start()) {
            SetEvent(wake_);
            return;
        }
        if (exiting_.load(std::memory_order_relaxed)) return;
        // One thread at a time, so that the gates are signalled in order.
        std::lock_guard settle(settle_mutex_);
        pass(true);
    }

    static DWORD WINAPI pump_main(LPVOID self) {
        static_cast<Pump*>(self)->run();
        return 0;
    }
    static DWORD WINAPI releaser_main(LPVOID self) {
        static_cast<Pump*>(self)->release_loop();
        return 0;
    }

    void run() {
        while (!stop_.load(std::memory_order_relaxed)) {
            bool polling = false, writes = false;
            {
                std::lock_guard lock(mutex_);
                polling = !gates_.empty() || !late_.empty();
                writes = !writes_.empty();
            }
            if (polling && timer_) {
                LARGE_INTEGER due{};
                due.QuadPart = -static_cast<LONGLONG>(kPollMs) * 10000;  // relative, 100 ns units
                SetWaitableTimer(timer_, &due, 0, nullptr, nullptr, FALSE);
                const HANDLE handles[2] = {wake_, timer_};
                WaitForMultipleObjects(2, handles, FALSE, INFINITE);
            } else {
                // Writes wake us through SetEventOnCompletion; the timeout is only a safety net (and, while the
                // releaser is inside a Signal, how often watch_releaser looks at it).
                const bool releasing = signal_since_ms_.load(std::memory_order_relaxed) != 0;
                WaitForSingleObject(wake_, polling ? kPollMs : writes ? 50 : releasing ? 500 : INFINITE);
            }
            if (stop_.load(std::memory_order_relaxed)) break;
            pass(false);
            watch_releaser();
            summarize();
        }
    }

    // A gate Signal that does not return holds every later gate of every queue (the releaser signals them in turn):
    // said once per stall, with the thread, for a debugger.
    void watch_releaser() {
        const std::uint64_t since = signal_since_ms_.load(std::memory_order_relaxed);
        if (!since) {
            stall_logged_ = false;
            return;
        }
        const std::uint64_t ms = GetTickCount64() - since;
        if (ms < kStallMs || stall_logged_) return;
        stall_logged_ = true;
        bump(counters().release_stalls);
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12_xs: the releaser (thread %lu) has been inside one gate Signal (value "
                                 "%llu) for %llu ms: the work the layer held behind the gate has not run\n",
                         releaser_tid_.load(std::memory_order_relaxed),
                         static_cast<unsigned long long>(signal_value_.load(std::memory_order_relaxed)),
                         static_cast<unsigned long long>(ms));
    }

    // Signals the gates the pump opened, in the order it opened them (each queue's gate values rise in that order).
    void release_loop() {
        releaser_tid_.store(GetCurrentThreadId(), std::memory_order_relaxed);
        for (;;) {
            std::deque<Release> batch;
            {
                std::unique_lock lock(release_mutex_);
                release_ready_.wait(lock, [this] {
                    return !releases_.empty() || stop_.load(std::memory_order_relaxed);
                });
                if (stop_.load(std::memory_order_relaxed)) return;
                batch.swap(releases_);
                releasing_ = true;
            }
            SetEvent(wake_);  // the pump may be in an untimed wait: it watches the Signals from here on
            for (Release& release : batch) {
                if (stop_.load(std::memory_order_relaxed)) break;
                signal_value_.store(release.value, std::memory_order_relaxed);
                signal_since_ms_.store(GetTickCount64() | 1, std::memory_order_relaxed);  // never 0 while inside
                signal(release);
                signal_since_ms_.store(0, std::memory_order_relaxed);
            }
            std::lock_guard lock(release_mutex_);
            releasing_ = false;
        }
    }

    // The action (if any), then the gate's Signal, which runs whatever the layer held behind it.
    static void signal(const Release& release) {
        const auto started = Clock::now();
        if (release.action) release.action();
        release.queue->gate->Signal(release.value);
        const auto us = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count());
        Counters& c = counters();
        bump(c.releases);
        bump(c.release_us, us);
        raise_to(c.release_us_max, us);
    }

    Streak* find_streak(std::uint64_t address) {
        for (Streak& streak : streaks_)
            if (streak.address == address) {
                streak.used = ++use_clock_;
                return &streak;
            }
        return nullptr;
    }

    Streak* add_streak(std::uint64_t address) {
        if (streaks_.size() < kMaxStreaks) {
            streaks_.push_back({address, 0, false, false, ++use_clock_});
            return &streaks_.back();
        }
        Streak* oldest = &*std::min_element(streaks_.begin(), streaks_.end(),
                                            [](const Streak& a, const Streak& b) { return a.used < b.used; });
        *oldest = {address, 0, false, false, ++use_clock_};
        return oldest;
    }

    // Write groups whose fence was reached, taken off the list in submission order (per queue, up to the first one
    // not reached). The fences are read newest group first, a fence again for an older group its last reading does
    // not cover: if a group's work waited for an older group's (on another queue), the older group's reading comes
    // later than the newer one's, so it cannot read as not done while the newer one reads as done. Called with
    // mutex_ held.
    void take_landed(bool force, std::vector<WriteGroup>& landing) {
        const std::size_t count = writes_.size();
        if (!count) return;
        std::vector<char> reached(count, force ? 1 : 0);
        if (!force) {
            struct Reading {
                const QueueValues* queue;
                std::uint64_t completed;
            };
            std::vector<Reading> readings;
            for (std::size_t i = count; i-- > 0;) {
                const WriteGroup& group = writes_[i];
                auto it = std::find_if(readings.begin(), readings.end(),
                                       [&](const Reading& r) { return r.queue == group.queue.get(); });
                if (it == readings.end()) {
                    readings.push_back({group.queue.get(), group.queue->written->GetCompletedValue()});
                    it = readings.end() - 1;
                } else if (it->completed < group.value) {
                    it->completed = group.queue->written->GetCompletedValue();
                }
                reached[i] = it->completed >= group.value;
            }
        }
        std::deque<WriteGroup> rest;
        std::vector<const QueueValues*> blocked;
        for (std::size_t i = 0; i < count; ++i) {
            WriteGroup& group = writes_[i];
            const QueueValues* queue = group.queue.get();
            const bool queue_blocked = std::find(blocked.begin(), blocked.end(), queue) != blocked.end();
            if (reached[i] && !queue_blocked) {
                landing.push_back(std::move(group));
            } else {
                if (!queue_blocked) blocked.push_back(queue);
                rest.push_back(std::move(group));
            }
        }
        writes_.swap(rest);
        if (!landing.empty()) note_landing(landing);
    }

    static WriterCounters& writer_counters() {
        static WriterCounters* c = new WriterCounters;  // immortal, as counters()
        return *c;
    }

    // The addresses list writes landed at (known writers), and the waits released unmet whose write lands now: how
    // long after the consumer's release the producer's value arrived. Called with mutex_ held.
    void note_landing(const std::vector<WriteGroup>& landing) {
        const auto now = Clock::now();
        auto& t = leonida::value_wait_tally::tally();
        WriterCounters& c = writer_counters();
        for (const WriteGroup& group : landing)
            for (const Write& write : group.writes) {
                if (write.kind != WriteKind::value) continue;
                if (written_.size() >= kMaxWritten && !written_.count(write.address)) written_.clear();
                written_[write.address] = write.value;
                for (auto it = released_.begin(); it != released_.end();) {
                    const std::uint8_t need = it->wait.wide ? 8 : 4;
                    if (it->wait.address != write.address || write.bytes < need ||
                        !console_value_met(it->wait.comparison, write.value, it->wait.reference, it->wait.wide)) {
                        ++it;
                        continue;
                    }
                    const auto ms = static_cast<std::uint64_t>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(now - it->at).count());
                    bump(c.late);
                    bump(c.late_ms_sum, ms);
                    raise_to(c.late_ms_max, ms);
                    bump(t.late);
                    raise_to(t.late_ms_max, ms);
                    it = released_.erase(it);
                }
            }
    }

    // Who will store a value that meets `wait`: a list write in flight, a list write that landed at its address
    // before (not submitted yet for this value), or nobody this file knows of. Called with mutex_ held.
    Writer writer_of(const Wait& wait) const {
        ID3D12Fence* fence = nullptr;
        std::uint64_t value = 0;
        if (in_flight_writer(wait, fence, value)) return Writer::in_flight;
        return written_.count(wait.address) ? Writer::known : Writer::none;
    }

    // An address whose waits hit the cap kCapsPerAddress times gets the upstream timeouts for good: a wait its writer
    // never meets (an equality the title skips past, say) must not cost a cap every frame. Called with mutex_ held.
    bool never_hold(std::uint64_t address) const {
        const auto it = caps_.find(address);
        return it != caps_.end() && it->second >= kCapsPerAddress;
    }

    // GTA6RT_METAL_WAIT_WRITER, for a gate whose time is up: true (keep it shut) while one of its unmet waits has a
    // known writer and the gate has stood less than the cap; `capped` when the cap is what opens it. Called with
    // mutex_ held.
    bool keep_for_writer(Gate& gate, Clock::time_point now, bool& capped) {
        bool writer = false;
        for (const Wait& wait : gate.waits)
            if (!met_now(wait) && writer_of(wait) != Writer::none && !never_hold(wait.address)) {
                writer = true;
                break;
            }
        if (!writer) return false;
        if (now - gate.since < std::chrono::milliseconds(writer_cap_ms_)) {
            if (!gate.held) {
                gate.held = true;
                bump(writer_counters().held);
            }
            return true;
        }
        capped = true;
        return false;
    }

    // GTA6RT_METAL_WAIT_RELAY: every unmet wait of the gate has a list write in flight that meets it, and the queue's
    // Metal layer makes the work behind the gate wait for those writes' fences (only once their Signals are submitted
    // there): the gate can open now, as stand_at's relay would have done had the writes been in flight at submission.
    // Called with mutex_ held (the Metal call takes the queue's state lock, which never calls back into the pump).
    bool relay_late(const Gate& gate) {
        if (!gate.queue || !gate.queue->owner || !gate.queue->gate) return false;
        ID3D12Fence* fences[8];
        std::uint64_t values[8];
        std::size_t count = 0;
        for (const Wait& wait : gate.waits) {
            if (met_now(wait)) continue;
            ID3D12Fence* fence = nullptr;
            std::uint64_t value = 0;
            if (!in_flight_writer(wait, fence, value) || count == 8) return false;
            fences[count] = fence;
            values[count++] = value;
        }
        if (!count) return false;
        if (!rt::d3d12::metal_gates::relay(gate.queue->owner, gate.queue->gate, gate.value, fences, values, count))
            return false;
        bump(writer_counters().relayed);
        return true;
    }

    // GTA6RT_METAL_WAIT_STRICT, on the thread that just added a write group: the first shut gate of each queue that
    // the writes in flight now meet is relayed and handed to the releaser at once, without waiting for the pump's
    // next pass. Skipped while a pass runs (it hands its gates over after this point; the wake makes it pass again).
    void relay_now() {
        bool any = false;
        {
            std::lock_guard lock(mutex_);
            if (busy_ || gates_.empty()) return;
            const auto now = Clock::now();
            std::vector<const QueueValues*> seen;
            for (auto it = gates_.begin(); it != gates_.end();) {
                const QueueValues* queue = it->queue.get();
                if (std::find(seen.begin(), seen.end(), queue) != seen.end()) {
                    ++it;
                    continue;
                }
                seen.push_back(queue);
                if (it->action) {
                    ++it;
                    continue;
                }
                bool met = true;
                for (const Wait& wait : it->waits) met = met && met_now(wait);
                if (!it->started) start_gate(*it, now);
                if (met || !relay_late(*it)) {
                    ++it;
                    continue;
                }
                bump(strict_counters().relayed_at_write);
                bump(window_counters().relayed_at_write);
                note_outcome(*it, true);
                note_writer(*it, false, false, true, now);
                {
                    std::lock_guard release(release_mutex_);
                    releases_.push_back({std::move(it->queue), it->value, std::move(it->action)});
                }
                it = gates_.erase(it);
                any = true;
            }
        }
        if (any) release_ready_.notify_one();
    }

    // GTA6RT_METAL_WAIT_STRICT, for a gate not met and not relayed: true when it opens anyway, at the cap (`capped`),
    // or at the upstream timeout when every unmet wait is on an address capped kCapsPerAddress times. Says the
    // watchdog lines. Called with mutex_ held.
    bool strict_timed_out(Gate& gate, Clock::time_point now, bool& capped) {
        const Wait* shown = nullptr;
        bool unmet = false;
        for (const Wait& wait : gate.waits) {
            if (met_now(wait)) continue;
            unmet = true;
            if (!never_hold(wait.address)) {
                shown = &wait;
                break;
            }
        }
        if (!unmet) return false;  // met since take_open looked: its next pass opens it as met
        if (!shown) {
            if (now < gate.deadline) return false;
            bump(strict_counters().fallback);
            return true;
        }
        const auto stood = now - gate.since;
        if (!gate.held && stood >= std::chrono::milliseconds(timeout_ms_.load(std::memory_order_relaxed))) {
            gate.held = true;
            bump(writer_counters().held);
        }
        if (stood >= std::chrono::milliseconds(strict_cap_ms_)) {
            capped = true;
            return true;
        }
        if (stood >= std::chrono::milliseconds(std::uint64_t{kStrictWatchMs} * (gate.watched + 1))) {
            ++gate.watched;
            static const char* const kinds[] = {"direct", "compute", "copy"};
            static const char* const writers[] = {"none", "known, not submitted", "in flight"};
            const int kind = gate.queue && gate.queue->kind >= 0 && gate.queue->kind < 3 ? gate.queue->kind : 0;
            std::uint64_t memory = 0;
            const bool readable = read_value(shown->address, shown->wide, memory);
            const std::uint64_t n = strict_counters().watched.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 256 || n % 256 == 0)
                std::fprintf(stderr,
                             "[rt] d3d12_xs: STRICT WAIT: a %s queue's gate (value %llu) has stood %llu ms at a wait for "
                             "0x%llx (%u-bit, comparison %u, reference 0x%llx, memory 0x%llx%s, writer %s), %zu wait(s); "
                             "cap at %u ms (%llu such lines)\n",
                             kinds[kind], static_cast<unsigned long long>(gate.value),
                             static_cast<unsigned long long>(
                                 std::chrono::duration_cast<std::chrono::milliseconds>(stood).count()),
                             static_cast<unsigned long long>(shown->address), shown->wide ? 64u : 32u,
                             shown->comparison, static_cast<unsigned long long>(shown->reference),
                             static_cast<unsigned long long>(memory), readable ? "" : " unreadable",
                             writers[int(writer_of(*shown))], gate.waits.size(), strict_cap_ms_,
                             static_cast<unsigned long long>(n));
        }
        return false;
    }

    // GTA6RT_METAL_WAIT_STRICT, at add_gate: what the console would fault on or refuse, said once each (the wait
    // still holds; memory that cannot be read meets it, met_now). Called with mutex_ held.
    void strict_check(const Wait& wait) {
        StrictCounters& c = strict_counters();
        if (wait.address & (wait.wide ? 7u : 3u)) {
            if (c.misaligned.fetch_add(1, std::memory_order_relaxed) == 0)
                std::fprintf(stderr, "[rt] d3d12_xs: STRICT WAIT: a %u-bit wait at 0x%llx is not %u-byte aligned (the "
                                     "console requires it); compared as given\n",
                             wait.wide ? 64u : 32u, static_cast<unsigned long long>(wait.address), wait.wide ? 8u : 4u);
        }
        std::uint64_t memory = 0;
        if (!read_value(wait.address, wait.wide, memory) &&
            c.unreadable.fetch_add(1, std::memory_order_relaxed) == 0)
            std::fprintf(stderr, "[rt] d3d12_xs: STRICT WAIT: a wait at 0x%llx reads memory that is not there; taken as "
                                 "met (the console's GPU would fault)\n",
                         static_cast<unsigned long long>(wait.address));
    }

    static StrictCounters& strict_counters() {
        static StrictCounters* c = new StrictCounters;  // immortal, as counters()
        return *c;
    }
    static WindowCounters& window_counters() {
        static WindowCounters* c = new WindowCounters;  // immortal, as counters()
        return *c;
    }

    // The census's queues: the first kMaxQueues with list values. Called with mutex_ held.
    void note_queue(const std::shared_ptr<QueueValues>& queue) {
        if (!queue) return;
        std::weak_ptr<QueueValues>* free = nullptr;
        for (auto& known : queues_) {
            const std::shared_ptr<QueueValues> alive = known.lock();
            if (alive.get() == queue.get()) return;
            if (!alive && !free) free = &known;
        }
        if (free) *free = queue;
        else if (queues_.size() < kMaxQueues) queues_.push_back(queue);
    }

    // The earliest list write in flight that meets `wait`: its group's fence and value (relay()'s answer, with
    // mutex_ already held).
    bool in_flight_writer(const Wait& wait, ID3D12Fence*& fence, std::uint64_t& value) const {
        const std::uint8_t need = wait.wide ? 8 : 4;
        for (const WriteGroup& group : writes_)
            for (const Write& write : group.writes)
                if (write.kind == WriteKind::value && write.address == wait.address && write.bytes >= need &&
                    console_value_met(wait.comparison, write.value, wait.reference, wait.wide)) {
                    fence = group.queue->written;
                    value = group.value;
                    return true;
                }
        return false;
    }

    // After note_outcome: the gate's class for the diagnostics, the waits released unmet (timed when their write
    // lands), the cap's line, GTA6RT_METAL_WAIT_LOG. Called with mutex_ held.
    void note_writer(const Gate& gate, bool met, bool capped, bool relayed, Clock::time_point now) {
        static const char* const kinds[] = {"direct", "compute", "copy"};
        static const char* const writers[] = {"none", "known, not submitted", "in flight"};
        WriterCounters& c = writer_counters();
        auto& t = leonida::value_wait_tally::tally();
        const int kind = gate.queue && gate.queue->kind >= 0 && gate.queue->kind < 3 ? gate.queue->kind : 0;
        const auto ms = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(now - gate.since).count());
        const Wait* shown = gate.waits.empty() ? nullptr : &gate.waits.front();
        Writer writer = Writer::none;
        {
            WindowCounters& w = window_counters();
            static constexpr std::uint64_t kBounds[kBuckets - 1] = {1000, 4000, 16000, 64000, 200000, 1000000,
                                                                    2000000, 10000000};
            const auto us = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(now - gate.since).count());
            std::size_t bucket = 0;
            while (bucket < kBuckets - 1 && us >= kBounds[bucket]) ++bucket;
            bump(w.stood[bucket]);
            bump(w.opened);
            bump(relayed ? w.relayed : met ? w.met : w.unmet);
            if (capped) bump(w.capped);
        }
        if (relayed) {
            bump(t.relayed);
            if (gate.held) bump(t.held);
        } else if (met) {
            bump(t.met);
            if (gate.held) {
                bump(c.held_met);
                raise_to(c.held_ms_max, ms);
                bump(t.held);
                raise_to(t.held_ms_max, ms);
            }
        } else {
            bool first = true;
            for (const Wait& wait : gate.waits) {
                if (met_now(wait)) continue;
                const Writer w = writer_of(wait);
                if (first) shown = &wait;
                first = false;
                if (w > writer) writer = w;
                if (released_.size() >= kMaxReleased) released_.pop_front();
                released_.push_back({wait, now});
            }
            bump(c.open[int(writer)]);
            bump(c.open_kind[kind]);
            bump(t.open[int(writer)]);
            bump(t.open_kind[kind]);
            if (capped && strict_) {
                bump(t.capped);
                bump(c.held_capped);
                const std::uint64_t n = strict_counters().capped.fetch_add(1, std::memory_order_relaxed) + 1;
                std::uint64_t memory = 0;
                if (shown) read_value(shown->address, shown->wide, memory);
                if (n <= 64 || n % 64 == 0)
                    std::fprintf(stderr,
                                 "[rt] d3d12_xs: STRICT CAP: a %s queue's gate (value %llu) stood %llu ms (wait for 0x%llx "
                                 "%u-bit, comparison %u, reference 0x%llx, memory 0x%llx, writer %s) and opens unmet: "
                                 "a wait nothing met, a bug to chase (%llu caps so far)\n",
                                 kinds[kind], static_cast<unsigned long long>(gate.value),
                                 static_cast<unsigned long long>(ms),
                                 static_cast<unsigned long long>(shown ? shown->address : 0), shown && shown->wide ? 64u : 32u,
                                 shown ? shown->comparison : 0u,
                                 static_cast<unsigned long long>(shown ? shown->reference : 0),
                                 static_cast<unsigned long long>(memory), writers[int(writer)],
                                 static_cast<unsigned long long>(n));
                for (const Wait& wait : gate.waits)
                    if (!met_now(wait) && ++caps_[wait.address] == kCapsPerAddress)
                        std::fprintf(stderr, "[rt] d3d12_xs: STRICT CAP: the wait for 0x%llx hit the cap %u times; it "
                                             "gets the upstream %u ms timeout from now on\n",
                                     static_cast<unsigned long long>(wait.address), kCapsPerAddress,
                                     timeout_ms_.load(std::memory_order_relaxed));
            } else if (capped) {
                bump(t.capped);
                const std::uint64_t n = c.held_capped.fetch_add(1, std::memory_order_relaxed) + 1;
                std::uint64_t memory = 0;
                if (shown) read_value(shown->address, shown->wide, memory);
                if (n <= 32 || n % 64 == 0)
                    std::fprintf(stderr,
                                 "[rt] d3d12_xs: WAIT CAP: a %s queue's gate (value %llu) stood %llu ms for its writer "
                                 "(wait for 0x%llx >= 0x%llx, memory 0x%llx, writer %s) and opens unmet; its addresses "
                                 "get the upstream timeouts until a list write lands there (%llu caps so far)\n",
                                 kinds[kind], static_cast<unsigned long long>(gate.value),
                                 static_cast<unsigned long long>(ms),
                                 static_cast<unsigned long long>(shown ? shown->address : 0),
                                 static_cast<unsigned long long>(shown ? shown->reference : 0),
                                 static_cast<unsigned long long>(memory), writers[int(writer)],
                                 static_cast<unsigned long long>(n));
                for (const Wait& wait : gate.waits) {
                    written_.erase(wait.address);
                    if (++caps_[wait.address] == kCapsPerAddress)
                        std::fprintf(stderr, "[rt] d3d12_xs: WAIT CAP: the wait for 0x%llx hit the cap %u times; it is "
                                             "never held for its writer again\n",
                                     static_cast<unsigned long long>(wait.address), kCapsPerAddress);
                }
            }
        }
        if (!log_left_) return;
        --log_left_;
        std::uint64_t memory = 0;
        if (shown) read_value(shown->address, shown->wide, memory);
        const double at = std::chrono::duration<double>(now.time_since_epoch()).count();
        std::fprintf(stderr,
                     "[rt] d3d12_xs gate t=%.3f %s value %llu: %s after %llu ms%s; %zu wait(s), 0x%llx cmp %u ref 0x%llx "
                     "memory 0x%llx; writer %s\n",
                     at, kinds[kind], static_cast<unsigned long long>(gate.value),
                     relayed ? (gate.held ? "relayed (held)" : "relayed")
                     : met   ? (gate.held ? "met (held)" : "met")
                     : capped ? "opened at the cap"
                              : "opened unmet",
                     static_cast<unsigned long long>(ms), gate.cut_short ? " (short timeout)" : "", gate.waits.size(),
                     static_cast<unsigned long long>(shown ? shown->address : 0), shown ? shown->comparison : 0u,
                     static_cast<unsigned long long>(shown ? shown->reference : 0),
                     static_cast<unsigned long long>(memory), met || relayed ? "-" : writers[int(writer)]);
    }

    // The gates whose waits are met, whose time is up or whose action's turn has come, taken off the list in each
    // queue's order (a queue's gate values rise in submission order, so a later one must not be signalled first: it
    // would open the earlier one too). `force` (no threads): every gate, now. Called with mutex_ held.
    void take_open(bool force, std::vector<Release>& opening) {
        std::vector<const QueueValues*> blocked;
        const auto now = Clock::now();
        for (auto it = gates_.begin(); it != gates_.end();) {
            const QueueValues* queue = it->queue.get();
            if (std::find(blocked.begin(), blocked.end(), queue) != blocked.end()) {
                ++it;
                continue;
            }
            bool open = force;
            if (it->action) {
                open = open || queue->written->GetCompletedValue() >= it->after;
            } else {
                if (!it->started) start_gate(*it, now);
                bool met = true;
                for (const Wait& wait : it->waits) met = met && met_now(wait);
                bool timed_out = !met && now >= it->deadline, capped = false;
                const bool relayed = !met && !force && relay_on_ && relay_late(*it);
                if (strict_ && !met && !force && !relayed)
                    timed_out = strict_timed_out(*it, now, capped);
                else if (timed_out && !force && !relayed && writer_cap_ms_)
                    timed_out = !keep_for_writer(*it, now, capped);
                open = open || met || timed_out || relayed;
                if (open) {
                    note_outcome(*it, met || force || relayed);
                    note_writer(*it, met || force, capped, relayed, now);
                }
            }
            if (open) {
                opening.push_back({std::move(it->queue), it->value, std::move(it->action)});
                it = gates_.erase(it);
            } else {
                blocked.push_back(queue);
                ++it;
            }
        }
    }

    // Writes landed, then gates opened: the pump's one step. `force` runs on the caller's thread when the threads do
    // not, and signals there too.
    void pass(bool force) {
        const auto started = Clock::now();
        std::vector<WriteGroup> landing;
        {
            std::lock_guard lock(mutex_);
            busy_ = true;
            take_landed(force, landing);
        }
        for (const WriteGroup& group : landing) land(group);
        std::vector<Release> opening;
        {
            std::lock_guard lock(mutex_);
            watch_late();
            take_open(force, opening);
        }
        if (!opening.empty()) {
            if (force) {
                for (const Release& release : opening) signal(release);
            } else {
                {
                    std::lock_guard release(release_mutex_);
                    for (Release& r : opening) releases_.push_back(std::move(r));
                }
                release_ready_.notify_one();
            }
        }
        if (!force)
            raise_to(counters().pass_us_max,
                     static_cast<std::uint64_t>(
                         std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started).count()));
        std::lock_guard lock(mutex_);
        busy_ = false;
    }

    // One line every 10 s while there is traffic, for boot logs.
    void summarize() {
        const auto now = Clock::now();
        if (now < next_summary_) return;
        next_summary_ = now + std::chrono::seconds(10);
        const Counters& c = counters();
        const auto get = [](const std::atomic<std::uint64_t>& v) {
            return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
        };
        std::fprintf(stderr,
                     "[rt] d3d12_xs: list values so far: %llu writes recorded, %llu landed, %llu failed; %llu waits "
                     "recorded, %llu met at submission, %llu relayed; %llu gates held, %llu met, %llu timed out "
                     "(%llu short, %llu demotions, %llu met late); %llu cuts (%llu deferred to a query's end, %llu "
                     "failed), %llu on bundles; releaser %llu signals, %.1f ms, longest %.2f ms, %llu stalls; longest pump pass "
                     "%.2f ms; %llu page remaps at the call (longest wait %.2f ms), %llu deferred (%llu failed); "
                     "timestamps %llu from the GPU, %llu from the CPU clock\n",
                     get(c.writes_recorded), get(c.writes_landed), get(c.writes_failed), get(c.waits_recorded),
                     get(c.waits_met_at_submit), get(c.waits_relayed), get(c.gates_held), get(c.gates_met),
                     get(c.gates_timed_out), get(c.gates_short), get(c.demotions), get(c.late_met), get(c.cuts),
                     get(c.cuts_deferred), get(c.cut_failures), get(c.bundle_ops), get(c.releases),
                     get(c.release_us) / 1000.0, get(c.release_us_max) / 1000.0, get(c.release_stalls),
                     get(c.pass_us_max) / 1000.0,
                     get(c.remaps_now), get(c.remap_wait_us_max) / 1000.0, get(c.remaps_deferred),
                     get(c.remaps_failed), get(c.stamps_gpu), get(c.stamps_cpu));
        const WriterCounters& w = writer_counters();
        const unsigned long long late = get(w.late);
        std::fprintf(stderr,
                     "[rt] d3d12_xs (Metal copy): gates opened unmet so far: writer in flight %llu, writer known but not "
                     "submitted %llu, no writer %llu (direct %llu, compute %llu, copy %llu); their value landed after "
                     "the release %llu times (mean %.1f ms, longest %llu ms); held past the timeout for a writer %llu "
                     "(met %llu, capped %llu, longest held %llu ms; GTA6RT_METAL_WAIT_WRITER %s); handed to the GPU "
                     "%llu (GTA6RT_METAL_WAIT_RELAY %s)\n",
                     get(w.open[2]), get(w.open[1]), get(w.open[0]), get(w.open_kind[0]), get(w.open_kind[1]),
                     get(w.open_kind[2]), late, late ? double(get(w.late_ms_sum)) / double(late) : 0.0,
                     get(w.late_ms_max), get(w.held), get(w.held_met), get(w.held_capped), get(w.held_ms_max),
                     writer_cap_ms_ ? "on" : "off", get(w.relayed), relay_on_ ? "on" : "off");
        census();
    }

    // The 10 s census line (log only): this window's gates by outcome and by how long they stood, the strict mode's
    // totals, and the work each queue's Metal layer holds right now.
    void census() {
        WindowCounters& w = window_counters();
        const auto take = [](std::atomic<std::uint64_t>& v) {
            return static_cast<unsigned long long>(v.exchange(0, std::memory_order_relaxed));
        };
        unsigned long long stood[kBuckets];
        for (std::size_t i = 0; i < kBuckets; ++i) stood[i] = take(w.stood[i]);
        const unsigned long long opened = take(w.opened), met = take(w.met), relayed = take(w.relayed),
                                 at_write = take(w.relayed_at_write), unmet = take(w.unmet), capped = take(w.capped);
        std::vector<std::shared_ptr<QueueValues>> queues;
        {
            std::lock_guard lock(mutex_);
            for (const auto& known : queues_)
                if (auto alive = known.lock()) queues.push_back(std::move(alive));
        }
        static const char* const kinds[] = {"direct", "compute", "copy"};
        char held[640];
        std::size_t used = 0;
        held[0] = 0;
        std::uint64_t total[5] = {};
        for (const auto& queue : queues) {
            std::uint64_t out[5] = {};
            const bool known = queue->owner && rt::d3d12::metal_gates::held_work(queue->owner, out, 5);
            if (known)
                for (int i = 0; i < 5; ++i) total[i] += out[i];
            if (used + 96 >= sizeof(held)) continue;
            const int kind = queue->kind >= 0 && queue->kind < 3 ? queue->kind : 0;
            const int n = known ? std::snprintf(held + used, sizeof(held) - used, "%s%s %llu/%llu/%.1f/%llu/%llu",
                                                used ? ", " : "", kinds[kind], static_cast<unsigned long long>(out[0]),
                                                static_cast<unsigned long long>(out[1]), double(out[2]) / 1048576.0,
                                                static_cast<unsigned long long>(out[3]),
                                                static_cast<unsigned long long>(out[4]))
                                : std::snprintf(held + used, sizeof(held) - used, "%s%s busy", used ? ", " : "",
                                                kinds[kind]);
            if (n > 0) used = (std::min)(sizeof(held) - 1, used + static_cast<std::size_t>(n));
        }
        const StrictCounters& s = strict_counters();
        const auto get = [](const std::atomic<std::uint64_t>& v) {
            return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
        };
        std::fprintf(stderr,
                     "[rt] d3d12_xs (Metal copy) census, last 10 s: %llu gates opened (%llu met, %llu relayed, %llu of "
                     "them when the write was added, %llu unmet, %llu at a cap); stood <1 ms %llu, 1-4 %llu, 4-16 %llu, "
                     "16-64 %llu, 64-200 %llu, 0.2-1 s %llu, 1-2 s %llu, 2-10 s %llu, longer %llu; held now "
                     "(ops/lists/IR MiB/pins/pins until done) %llu/%llu/%.1f/%llu/%llu [%s]; strict %s (watchdog lines "
                     "%llu, caps %llu, upstream timeouts after two caps %llu, misaligned %llu, unreadable %llu)\n",
                     opened, met, relayed, at_write, unmet, capped, stood[0], stood[1], stood[2], stood[3], stood[4],
                     stood[5], stood[6], stood[7], stood[8], static_cast<unsigned long long>(total[0]),
                     static_cast<unsigned long long>(total[1]), double(total[2]) / 1048576.0,
                     static_cast<unsigned long long>(total[3]), static_cast<unsigned long long>(total[4]), held,
                     strict_ ? "on" : "off", get(s.watched), get(s.capped), get(s.fallback), get(s.misaligned),
                     get(s.unreadable));
    }

    // A timestamp write's value: the GPU's timestamp for the write's place in its list when the GPU wrote one, else
    // the CPU's clock now. Flag 1 is in the queue's GetTimestampFrequency ticks; flag 2 (the system timestamp) is a
    // QueryPerformanceCounter value, the GPU's timestamp turned into one through the queue's clock calibration (never
    // later than now: the GPU got there before its fence was seen passed).
    static std::uint64_t stamp(QueueValues& queue, const Write& write) {
        LARGE_INTEGER now{};
        QueryPerformanceCounter(&now);
        const auto qpc = static_cast<std::uint64_t>(now.QuadPart);
        const std::uint64_t ticks = write.stamps ? write.stamps->read(write.slot) : 0;
        Counters& c = counters();
        if (write.kind == WriteKind::gpu_timestamp) {
            if (ticks) {
                bump(c.stamps_gpu);
                return ticks;
            }
            bump(c.stamps_cpu);
            return queue.gpu_ticks_at(qpc);
        }
        if (ticks) {
            if (const std::uint64_t at = queue.qpc_at(ticks)) {
                bump(c.stamps_gpu);
                return (std::min)(at, qpc);
            }
        }
        bump(c.stamps_cpu);
        return qpc;
    }

    // The first few groups with two GPU timestamps or more, and then one in 1000: how far apart the GPU took them, to
    // show in a boot log that the title's begin and end timestamps are its GPU work's, not one landing time.
    static void note_stamps(QueueValues& queue, const WriteGroup& group) {
        std::uint64_t first = 0, last = 0;
        unsigned count = 0;
        for (const Write& write : group.writes) {
            if (write.kind != WriteKind::gpu_timestamp || !write.stamps) continue;
            const std::uint64_t ticks = write.stamps->read(write.slot);
            if (!ticks) continue;
            if (!count++) first = ticks;
            last = ticks;
        }
        if (!count) return;
        const std::uint64_t previous = queue.last_gpu_stamp;
        queue.last_gpu_stamp = last;
        static std::atomic<std::uint64_t> groups{0};
        const std::uint64_t n = groups.fetch_add(1, std::memory_order_relaxed);
        if (count < 2 || (n >= 6 && n % 1000 != 0)) return;
        const double ms_per_tick = queue.gpu_frequency() ? 1000.0 / static_cast<double>(queue.gpu_frequency()) : 0.0;
        std::fprintf(stderr, "[rt] d3d12_xs: %u GPU timestamps landed together span %.3f ms (the first %.3f ms after "
                             "the queue's previous one)\n",
                     count, static_cast<double>(last - first) * ms_per_tick,
                     previous && first >= previous ? static_cast<double>(first - previous) * ms_per_tick : 0.0);
    }

    // A write's target, in this order (src/value_write_sink.h):
    // - an offset in the GPU address arena (a default-heap buffer): the device writes its own mapping. Asked before
    //   any host store, since a host store at an arena offset would write whatever host memory is at that number.
    //   One the arena refuses (its reserved start, a sparse buffer) is dropped.
    // - the title's memory: kernel_writes::store, as before.
    // - a page of xmem's that the title's view keeps PAGE_NOACCESS, where that store faults: xmem writes its own
    //   mapping of the physical page.
    void land(const WriteGroup& group) {
        note_stamps(*group.queue, group);
        for (const Write& write : group.writes) {
            const std::uint64_t value = write.kind == WriteKind::value ? write.value : stamp(*group.queue, write);
            void* const target = reinterpret_cast<void*>(static_cast<std::uintptr_t>(write.address));
            const leonida::value_sink::Landing arena = leonida::value_sink::arena(write.address, &value, write.bytes);
            bool landed = arena == leonida::value_sink::Landing::landed;
            if (landed) bump(counters().writes_arena);
            if (arena == leonida::value_sink::Landing::elsewhere) {
                landed = leonida::kernel_writes::store(target, value, write.bytes);
                if (!landed && leonida::value_sink::title_pages(target, &value, write.bytes)) {
                    landed = true;
                    bump(counters().writes_title_pages);
                }
            }
            if (landed) {
                bump(counters().writes_landed);
                continue;
            }
            bump(counters().writes_failed);
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 4)
                std::fprintf(stderr, "[rt] d3d12_xs: a list's %u-byte write to 0x%llx faulted; it is dropped\n",
                             unsigned(write.bytes), static_cast<unsigned long long>(write.address));
        }
    }

    // The gates before it on its queue have opened: its time starts now. The short timeout goes to a gate with an
    // address that timed out three times in a row, and, while every wait is demoted, to one with an address no wait
    // was ever met for (an address the title waits on and some write does meet keeps its full timeout). Called with
    // mutex_ held.
    void start_gate(Gate& gate, Clock::time_point now) {
        const unsigned full = timeout_ms_.load(std::memory_order_relaxed);
        bool cut_short = false, unknown = false;
        for (const Wait& wait : gate.waits) {
            const Streak* streak = find_streak(wait.address);
            if (streak && streak->timeouts >= kDemoteAfter) cut_short = true;
            if (!streak || !streak->met) unknown = true;
        }
        cut_short = !strict_ && (cut_short || (demoted_ && unknown)) && kDemotedTimeoutMs < full;
        if (cut_short) bump(counters().gates_short);
        gate.started = true;
        gate.cut_short = cut_short;
        gate.since = now;
        gate.deadline = now + std::chrono::milliseconds(cut_short ? kDemotedTimeoutMs : full);
    }

    // A wait for `address` was met (in time, or late): the address has met history and its timeouts in a row end.
    // Called with mutex_ held.
    void note_met(std::uint64_t address) {
        Streak* streak = find_streak(address);
        if (!streak) streak = add_streak(address);
        streak->met = true;
        streak->timeouts = 0;
    }

    // A gate cut short by the demotion of every wait was met within its short timeout: waits are met again, every
    // wait gets the full timeout. (Not a gate with the full timeout, nor a late meet: those leave the waits that
    // nothing meets cut short.) Called with mutex_ held.
    void lift_demotion(std::uint64_t address) {
        if (!demoted_) return;
        demoted_ = false;
        static std::atomic<unsigned> logged{0};
        if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
            std::fprintf(stderr, "[rt] d3d12_xs: a wait for 0x%llx cut short was met: waits get %u ms again\n",
                         static_cast<unsigned long long>(address), timeout_ms_.load(std::memory_order_relaxed));
    }

    // The waits cut short, watched until their full timeout would have run out. Called with mutex_ held.
    void watch_late() {
        if (late_.empty()) return;
        const auto now = Clock::now();
        for (auto it = late_.begin(); it != late_.end();) {
            if (met_now(it->wait)) {
                bump(counters().late_met);
                note_met(it->wait.address);
                it = late_.erase(it);
            } else if (now >= it->until) {
                it = late_.erase(it);
            } else {
                ++it;
            }
        }
    }

    // Called with mutex_ held.
    void note_outcome(const Gate& gate, bool met) {
        if (met) {
            bump(counters().gates_met);
            timeouts_in_a_row_ = 0;
            for (const Wait& wait : gate.waits) note_met(wait.address);
            if (gate.cut_short && !gate.waits.empty()) lift_demotion(gate.waits.front().address);
            if (logged_met_ < 4) {  // the first few, to show the model at work in a boot log
                ++logged_met_;
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - gate.since).count();
                std::fprintf(stderr, "[rt] d3d12_xs: a queue's wait for 0x%llx was met after %.2f ms\n",
                             static_cast<unsigned long long>(gate.waits.front().address), ms);
            }
            return;
        }
        bump(counters().gates_timed_out);
        const unsigned full = timeout_ms_.load(std::memory_order_relaxed);
        if (++timeouts_in_a_row_ >= kDemoteAllAfter && !demoted_ && !strict_ && kDemotedTimeoutMs < full) {
            demoted_ = true;
            bump(counters().demotions);
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1, std::memory_order_relaxed) < 8)
                std::fprintf(stderr, "[rt] d3d12_xs: %u waits in a row timed out: every wait gets %u ms until one "
                                     "cut short is met (addresses met before keep %u ms)\n", timeouts_in_a_row_,
                             kDemotedTimeoutMs, full);
        }
        bool watched = false;
        for (const Wait& wait : gate.waits) {
            if (met_now(wait)) continue;
            if (gate.cut_short && !watched && late_.size() < kMaxLate) {
                late_.push_back({wait, gate.since + std::chrono::milliseconds(full)});
                watched = true;
            }
            Streak* streak = find_streak(wait.address);
            if (!streak) streak = add_streak(wait.address);
            ++streak->timeouts;
            std::uint64_t now = 0;
            read_value(wait.address, wait.wide, now);
            if (!streak->logged) {
                streak->logged = true;
                static std::atomic<unsigned> addresses{0};
                if (addresses.fetch_add(1, std::memory_order_relaxed) < 16)
                    std::fprintf(stderr,
                                 "[rt] d3d12_xs: a queue stood %u ms at a wait for 0x%llx (%u-bit, comparison %u, "
                                 "reference 0x%llx, memory 0x%llx); it runs on (logged once per address)\n",
                                 gate.cut_short ? kDemotedTimeoutMs : full,
                                 static_cast<unsigned long long>(wait.address), wait.wide ? 64u : 32u,
                                 wait.comparison, static_cast<unsigned long long>(wait.reference),
                                 static_cast<unsigned long long>(now));
            }
            if (streak->timeouts == kDemoteAfter && !strict_) {
                static std::atomic<unsigned> demoted{0};
                if (demoted.fetch_add(1, std::memory_order_relaxed) < 16)
                    std::fprintf(stderr, "[rt] d3d12_xs: the wait for 0x%llx timed out %u times in a row; it gets "
                                         "%u ms until it is met again\n",
                                 static_cast<unsigned long long>(wait.address), kDemoteAfter, kDemotedTimeoutMs);
            }
        }
    }

    std::mutex mutex_;  // the lists below; never held while a fence is signalled or a write lands
    std::once_flag start_;
    HANDLE wake_ = nullptr;
    HANDLE timer_ = nullptr;
    HANDLE thread_ = nullptr;
    HANDLE releaser_ = nullptr;
    std::atomic<unsigned> timeout_ms_{200};
    std::deque<WriteGroup> writes_;
    std::deque<Gate> gates_;
    std::vector<Streak> streaks_;
    std::vector<Late> late_;
    std::uint64_t use_clock_ = 0;
    unsigned timeouts_in_a_row_ = 0;  // gates that timed out since one was met
    bool demoted_ = false;            // every wait gets the short timeout until one is met
    bool busy_ = false;               // a pass is landing or handing over what it took off the lists
    unsigned logged_met_ = 0;
    Clock::time_point next_summary_ = Clock::now() + std::chrono::seconds(10);  // the pump thread's only
    std::mutex release_mutex_;        // releases_ and releasing_
    std::condition_variable release_ready_;
    std::deque<Release> releases_;
    bool releasing_ = false;
    std::atomic<std::uint64_t> signal_since_ms_{0};  // GetTickCount64 when the releaser's current Signal began, or 0
    std::atomic<std::uint64_t> signal_value_{0};
    std::atomic<DWORD> releaser_tid_{0};
    bool stall_logged_ = false;  // the pump thread's only
    std::mutex settle_mutex_;          // the caller's-thread settling without threads (start_or_settle)
    std::atomic<bool> exiting_{false};  // stop() ran
    std::atomic<bool> stop_{false};    // the threads end
    // Metal copy. The cap is set before the threads start; the rest is under mutex_.
    unsigned writer_cap_ms_ = 0;       // GTA6RT_METAL_WAIT_WRITER: 0 off
    bool relay_on_ = false;            // GTA6RT_METAL_WAIT_RELAY (with GTA6RT_METAL_WAIT_WRITER)
    unsigned log_left_ = 0;            // GTA6RT_METAL_WAIT_LOG
    bool strict_ = false;              // GTA6RT_METAL_WAIT_STRICT
    unsigned strict_cap_ms_ = kStrictCapMs;
    std::vector<std::weak_ptr<QueueValues>> queues_;  // the census's
    std::unordered_map<std::uint64_t, std::uint64_t> written_;  // address -> the last list write landed there
    std::deque<Released> released_;
    std::unordered_map<std::uint64_t, unsigned> caps_;  // address -> caps hit (never_hold)
};

// What a console list set since its last Reset, so the next part of a list cut at a wait starts with it: a D3D12
// list starts from defaults, and a draw after the wait would otherwise run without the pipeline, root arguments,
// targets or viewports the title set before the wait. Every value is what the real list received (already translated
// by the proxy: real heaps, device addresses, layer descriptor handles). A bundle's state is kept too: what it sets
// stays set in the list that executes it (inherit).
// shortcut: render targets are set again from their descriptor handles, so a descriptor the title rewrote since it
// set the targets names the new view, not the one set.
class ListState {
public:
    enum RootKind : std::uint8_t { kNone, kTable, kCbv, kSrv, kUav };

    ListState() = default;
    ListState(const ListState&) = delete;
    ListState& operator=(const ListState&) = delete;

    void clear() {
        set_ = 0;
        viewport_count_ = scissor_count_ = heap_count_ = 0;
        vb_mask_ = so_mask_ = 0;
        for (Side& side : sides_) side.clear();
    }

    void pipeline(std::uint64_t pso) {
        pso_ = pso;
        set_ |= kPipeline;
    }
    void topology(std::uint64_t topology) {
        topology_ = topology;
        set_ |= kTopology;
    }
    void stencil_ref(std::uint64_t ref) {
        stencil_ = ref;
        set_ |= kStencil;
    }
    void blend_factor(const FLOAT* factor) {
        set_ |= kBlend;
        blend_null_ = !factor;
        if (factor) std::memcpy(blend_, factor, sizeof(blend_));
    }
    void viewports(UINT count, const D3D12_VIEWPORT* viewports) {
        viewport_count_ = viewports ? (std::min)(count, UINT(kMaxViewports)) : 0;
        if (viewport_count_) std::memcpy(viewports_, viewports, viewport_count_ * sizeof(D3D12_VIEWPORT));
    }
    void scissors(UINT count, const D3D12_RECT* rects) {
        scissor_count_ = rects ? (std::min)(count, UINT(kMaxViewports)) : 0;
        if (scissor_count_) std::memcpy(scissors_, rects, scissor_count_ * sizeof(D3D12_RECT));
    }
    void heaps(UINT count, const std::uint64_t* real_heaps) {
        heap_count_ = real_heaps ? (std::min)(count, 2u) : 0;
        for (UINT i = 0; i < heap_count_; ++i) heaps_[i] = reinterpret_cast<ID3D12DescriptorHeap*>(real_heaps[i]);
    }
    // A different root signature leaves the side's arguments undefined (D3D12): they are forgotten.
    void root_signature(bool graphics, std::uint64_t signature) {
        Side& side = sides_[graphics];
        if (!side.signature_set || side.signature != signature) side.clear();
        side.signature_set = true;
        side.signature = signature;
    }
    void root_arg(bool graphics, UINT index, RootKind kind, std::uint64_t value) {
        if (index >= kMaxRootArgs) return;
        Side& side = sides_[graphics];
        side.kinds[index] = kind;
        side.values[index] = value;
        side.arg_mask |= std::uint64_t{1} << index;
    }
    // A root signature holds at most 64 DWORDs, so no constant sits at an offset of 64 or more.
    void root_constants(bool graphics, UINT index, UINT count, const std::uint32_t* values, UINT offset) {
        if (!values || index >= kMaxRootArgs || offset >= kMaxConstants) return;
        count = (std::min)(count, kMaxConstants - offset);
        if (!count) return;
        Side& side = sides_[graphics];
        std::unique_ptr<std::uint32_t[]>& row = side.constants[index];
        if (!row) row.reset(new (std::nothrow) std::uint32_t[kMaxConstants]);
        if (!row) return;
        std::memcpy(row.get() + offset, values, count * sizeof(std::uint32_t));
        side.constant_mask[index] |= (count == 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << count) - 1)) << offset;
        side.constant_params |= std::uint64_t{1} << index;
    }
    void index_buffer(const D3D12_INDEX_BUFFER_VIEW* view) {
        set_ |= kIndexBuffer;
        ib_null_ = !view;
        if (view) ib_ = *view;
    }
    void vertex_buffers(UINT start, UINT count, const D3D12_VERTEX_BUFFER_VIEW* views) {
        for (UINT i = 0; i < count && start + i < kMaxVertexBuffers; ++i) {
            vbs_[start + i] = views ? views[i] : D3D12_VERTEX_BUFFER_VIEW{};
            vb_mask_ |= 1u << (start + i);
        }
    }
    void so_targets(UINT start, UINT count, const D3D12_STREAM_OUTPUT_BUFFER_VIEW* views) {
        for (UINT i = 0; i < count && start + i < kMaxSoTargets; ++i) {
            so_[start + i] = views ? views[i] : D3D12_STREAM_OUTPUT_BUFFER_VIEW{};
            so_mask_ |= 1u << (start + i);
        }
    }
    void render_targets(UINT count, const D3D12_CPU_DESCRIPTOR_HANDLE* rtvs, BOOL single,
                        const D3D12_CPU_DESCRIPTOR_HANDLE* dsv) {
        set_ |= kTargets;
        rt_single_ = single;
        rt_count_ = rtvs ? (std::min)(count, UINT(D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT)) : 0;
        const UINT handles = rt_single_ ? (rt_count_ ? 1u : 0u) : rt_count_;
        for (UINT i = 0; i < handles; ++i) rtvs_[i] = rtvs[i];
        rt_has_dsv_ = dsv != nullptr;
        if (dsv) dsv_ = *dsv;
    }
    void predication(std::uint64_t resource, std::uint64_t offset, std::uint64_t operation) {
        set_ |= kPredication;
        predication_[0] = resource;
        predication_[1] = offset;
        predication_[2] = operation;
    }

    // ExecuteBundle: what the bundle set stays set in this list afterwards (its pipeline, topology, blend factor,
    // stencil reference, input buffers, root signatures and root arguments; a bundle starts with this list's
    // descriptor heaps and cannot set targets, viewports, stream output or predication). A bundle that sets no root
    // signature works on this list's, whose arguments it changes.
    void inherit(const ListState& bundle) {
        if (bundle.set_ & kPipeline) pipeline(bundle.pso_);
        if (bundle.set_ & kTopology) topology(bundle.topology_);
        if (bundle.set_ & kStencil) stencil_ref(bundle.stencil_);
        if (bundle.set_ & kBlend) blend_factor(bundle.blend_null_ ? nullptr : bundle.blend_);
        if (bundle.set_ & kIndexBuffer) index_buffer(bundle.ib_null_ ? nullptr : &bundle.ib_);
        for (UINT i = 0; i < kMaxVertexBuffers; ++i)
            if (bundle.vb_mask_ >> i & 1) vertex_buffers(i, 1, &bundle.vbs_[i]);
        for (int graphics = 0; graphics < 2; ++graphics) {
            const Side& from = bundle.sides_[graphics];
            if (from.signature_set) root_signature(graphics, from.signature);
            for (UINT index = 0; index < kMaxRootArgs; ++index)
                if (from.arg_mask >> index & 1)
                    root_arg(graphics, index, static_cast<RootKind>(from.kinds[index]), from.values[index]);
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                const std::uint64_t mask = from.constant_mask[index];
                if (!(from.constant_params >> index & 1) || !mask) continue;
                for (UINT offset = 0; offset < kMaxConstants; ++offset)
                    if (mask >> offset & 1) root_constants(graphics, index, 1, &from.constants[index][offset], offset);
            }
        }
    }

    // Sets everything recorded on `list`, a list fresh from Reset: heaps and root signatures before the arguments
    // that depend on them.
    void replay(ID3D12GraphicsCommandList* list) const {
        if (heap_count_) list->SetDescriptorHeaps(heap_count_, heaps_);
        for (int graphics = 0; graphics < 2; ++graphics) {
            const Side& side = sides_[graphics];
            if (side.signature_set) {
                auto* signature = reinterpret_cast<ID3D12RootSignature*>(side.signature);
                graphics ? list->SetGraphicsRootSignature(signature) : list->SetComputeRootSignature(signature);
            }
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                if (!(side.arg_mask >> index & 1)) continue;
                const std::uint64_t value = side.values[index];
                switch (side.kinds[index]) {
                case kTable:
                    graphics ? list->SetGraphicsRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{value})
                             : list->SetComputeRootDescriptorTable(index, D3D12_GPU_DESCRIPTOR_HANDLE{value});
                    break;
                case kCbv:
                    graphics ? list->SetGraphicsRootConstantBufferView(index, value)
                             : list->SetComputeRootConstantBufferView(index, value);
                    break;
                case kSrv:
                    graphics ? list->SetGraphicsRootShaderResourceView(index, value)
                             : list->SetComputeRootShaderResourceView(index, value);
                    break;
                case kUav:
                    graphics ? list->SetGraphicsRootUnorderedAccessView(index, value)
                             : list->SetComputeRootUnorderedAccessView(index, value);
                    break;
                default:
                    break;
                }
            }
            // Each run of constants set in one call (one constant: the single setter).
            for (UINT index = 0; index < kMaxRootArgs; ++index) {
                const std::uint64_t mask = side.constant_mask[index];
                if (!(side.constant_params >> index & 1) || !mask) continue;
                const std::uint32_t* row = side.constants[index].get();
                for (UINT offset = 0; offset < kMaxConstants;) {
                    if (!(mask >> offset & 1)) {
                        ++offset;
                        continue;
                    }
                    UINT end = offset + 1;
                    while (end < kMaxConstants && (mask >> end & 1)) ++end;
                    if (end - offset == 1) {
                        graphics ? list->SetGraphicsRoot32BitConstant(index, row[offset], offset)
                                 : list->SetComputeRoot32BitConstant(index, row[offset], offset);
                    } else {
                        graphics ? list->SetGraphicsRoot32BitConstants(index, end - offset, row + offset, offset)
                                 : list->SetComputeRoot32BitConstants(index, end - offset, row + offset, offset);
                    }
                    offset = end;
                }
            }
        }
        if (set_ & kPipeline) list->SetPipelineState(reinterpret_cast<ID3D12PipelineState*>(pso_));
        if (set_ & kTopology) list->IASetPrimitiveTopology(static_cast<D3D12_PRIMITIVE_TOPOLOGY>(topology_));
        if (viewport_count_) list->RSSetViewports(viewport_count_, viewports_);
        if (scissor_count_) list->RSSetScissorRects(scissor_count_, scissors_);
        if (set_ & kBlend) list->OMSetBlendFactor(blend_null_ ? nullptr : blend_);
        if (set_ & kStencil) list->OMSetStencilRef(static_cast<UINT>(stencil_));
        if (set_ & kIndexBuffer) list->IASetIndexBuffer(ib_null_ ? nullptr : &ib_);
        for (UINT i = 0; i < kMaxVertexBuffers; ++i)
            if (vb_mask_ >> i & 1) list->IASetVertexBuffers(i, 1, &vbs_[i]);
        for (UINT i = 0; i < kMaxSoTargets; ++i)
            if (so_mask_ >> i & 1) list->SOSetTargets(i, 1, &so_[i]);
        if (set_ & kTargets)
            list->OMSetRenderTargets(rt_count_, rt_count_ ? rtvs_ : nullptr, rt_single_,
                                     rt_has_dsv_ ? &dsv_ : nullptr);
        if (set_ & kPredication)
            list->SetPredication(reinterpret_cast<ID3D12Resource*>(predication_[0]), predication_[1],
                                 static_cast<D3D12_PREDICATION_OP>(predication_[2]));
    }

private:
    static constexpr UINT kMaxViewports = D3D12_VIEWPORT_AND_SCISSORRECT_OBJECT_COUNT_PER_PIPELINE;
    static constexpr UINT kMaxRootArgs = 64;
    static constexpr UINT kMaxConstants = 64;  // DWORDs of one root parameter
    static constexpr UINT kMaxVertexBuffers = 32;
    static constexpr UINT kMaxSoTargets = 4;
    enum : std::uint32_t {
        kPipeline = 1, kTopology = 2, kStencil = 4, kBlend = 8, kIndexBuffer = 16, kTargets = 32, kPredication = 64,
    };
    struct Side {
        bool signature_set = false;
        std::uint64_t signature = 0;
        std::uint64_t arg_mask = 0;
        std::uint64_t values[kMaxRootArgs];
        std::uint8_t kinds[kMaxRootArgs];
        // Root constants by parameter and offset: a row of 64 DWORDs per parameter, made at its first constant and
        // kept across Resets; `constant_mask` says which DWORDs of it are set.
        std::uint64_t constant_params = 0;
        std::uint64_t constant_mask[kMaxRootArgs] = {};
        std::unique_ptr<std::uint32_t[]> constants[kMaxRootArgs];
        void clear() {
            signature_set = false;
            arg_mask = 0;
            for (UINT index = 0; index < kMaxRootArgs; ++index)
                if (constant_params >> index & 1) constant_mask[index] = 0;
            constant_params = 0;
        }
    };

    std::uint32_t set_ = 0;
    std::uint64_t pso_ = 0, topology_ = 0, stencil_ = 0;
    FLOAT blend_[4] = {};
    bool blend_null_ = false, ib_null_ = false, rt_has_dsv_ = false;
    BOOL rt_single_ = FALSE;
    UINT viewport_count_ = 0, scissor_count_ = 0, heap_count_ = 0, rt_count_ = 0;
    D3D12_VIEWPORT viewports_[kMaxViewports];
    D3D12_RECT scissors_[kMaxViewports];
    ID3D12DescriptorHeap* heaps_[2] = {};
    Side sides_[2];
    D3D12_INDEX_BUFFER_VIEW ib_{};
    std::uint32_t vb_mask_ = 0, so_mask_ = 0;
    D3D12_VERTEX_BUFFER_VIEW vbs_[kMaxVertexBuffers];
    D3D12_STREAM_OUTPUT_BUFFER_VIEW so_[kMaxSoTargets];
    D3D12_CPU_DESCRIPTOR_HANDLE rtvs_[D3D12_SIMULTANEOUS_RENDER_TARGET_COUNT] = {};
    D3D12_CPU_DESCRIPTOR_HANDLE dsv_{};
    std::uint64_t predication_[3] = {};
};

}  // namespace rt::d3d12_xs::list_values
