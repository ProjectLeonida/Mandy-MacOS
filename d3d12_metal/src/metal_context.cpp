#include "metal_context.h"
#include "metal_capture.h"
#include "present_dump.h"
#include "vulkan_gpu_labels.h"
#include "gfx10_descriptors.h"
#include "title_texture_memory.h"
#include "title_va_alias.h"

#include <gta6rt_metal/metal_backend.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>

namespace leonida {

MetalContext::MetalContext(gpu::Device& device) : device_(device) {
    scene_ = SceneProbe::create(*this);
    gpu_debug_ = GpuDebug::create(*this);
}

MetalContext::~MetalContext() = default;

void MetalContext::add_resource(ResourceId id, const MetalBinding& binding) {
    std::unique_lock lock(resource_mutex_);
    const auto old = resources_.find(id);
    if (old != resources_.end() && old->second.buffer && old->second.va) {
        auto [lo, hi] = vas_.equal_range(old->second.va);
        for (auto it = lo; it != hi; ++it)
            if (it->second.id == id) {
                vas_.erase(it);
                break;
            }
    }
    resources_[id] = binding;
    if (binding.buffer && binding.va && binding.size) {
        vas_.emplace(binding.va, VaRange{binding.va + binding.size, binding.buffer, binding.buffer_offset, id});
        max_range_ = std::max(max_range_, binding.size);
    }
}

void MetalContext::remove_resource(ResourceId id) {
    std::unique_lock lock(resource_mutex_);
    const auto it = resources_.find(id);
    if (it == resources_.end()) return;
    if (it->second.buffer && it->second.va) {
        auto [lo, hi] = vas_.equal_range(it->second.va);
        for (auto v = lo; v != hi; ++v)
            if (v->second.id == id) {
                vas_.erase(v);
                break;
            }
    }
    resources_.erase(it);
}

bool MetalContext::binding(ResourceId id, MetalBinding& out) const {
    std::shared_lock lock(resource_mutex_);
    const auto it = resources_.find(id);
    if (it == resources_.end()) return false;
    out = it->second;
    return true;
}

bool MetalContext::has_resource(ResourceId id) const {
    std::shared_lock lock(resource_mutex_);
    return resources_.count(id) != 0;
}

bool MetalContext::buffer_at(std::uint64_t va, std::uint64_t& bytes, gpu::Buffer*& buffer,
                             std::uint64_t& offset) const {
    std::shared_lock lock(resource_mutex_);
    auto it = vas_.upper_bound(va);
    const VaRange* best = nullptr;
    std::uint64_t best_start = 0;
    while (it != vas_.begin()) {
        --it;
        if (va - it->first > max_range_) break;
        if (va < it->second.end) {
            const bool holds_all = bytes <= it->second.end - va;
            const bool best_holds = best && bytes <= best->end - va;
            if (!best || (holds_all && !best_holds)) {
                best = &it->second;
                best_start = it->first;
                if (holds_all) break;
            }
        }
    }
    if (!best) {
        if (arena_buffer_ && va < arena_size_) {
            buffer = arena_buffer_;
            offset = va;
            bytes = std::min(bytes, arena_size_ - va);
            return true;
        }
        return false;
    }
    buffer = best->buffer;
    offset = best->offset + (va - best_start);
    bytes = std::min(bytes, best->end - va);
    return true;
}

bool MetalContext::host_at(std::uint64_t va, std::uint64_t bytes, const std::uint8_t*& host) const {
    std::shared_lock lock(resource_mutex_);
    auto it = vas_.upper_bound(va);
    while (it != vas_.begin()) {
        --it;
        if (va - it->first > max_range_) break;
        if (va < it->second.end && bytes <= it->second.end - va && it->second.id) {
            const auto r = resources_.find(it->second.id);
            if (r == resources_.end() || !r->second.host) return false;
            host = r->second.host + (va - it->first);
            return true;
        }
    }
    return false;
}

bool MetalContext::knows_buffer_va(std::uint64_t va, std::uint64_t bytes) const {
    std::shared_lock lock(resource_mutex_);
    auto it = vas_.upper_bound(va);
    while (it != vas_.begin()) {
        --it;
        if (va - it->first > max_range_) break;
        if (va < it->second.end && bytes <= it->second.end - va) return true;
    }
    return false;
}

bool MetalContext::buffer_resource_at(std::uint64_t va, std::uint64_t bytes, ResourceId& id, std::uint64_t& start,
                                      std::uint64_t& size, const std::function<bool(ResourceId)>& accept) const {
    std::shared_lock lock(resource_mutex_);
    auto it = vas_.upper_bound(va);
    while (it != vas_.begin()) {
        --it;
        if (va - it->first > max_range_) break;
        if (!it->second.id || va >= it->second.end || bytes > it->second.end - va) continue;
        if (accept && !accept(it->second.id)) continue;
        id = it->second.id;
        start = it->first;
        size = it->second.end - it->first;
        return true;
    }
    return false;
}

void MetalContext::add_va_range(std::uint64_t va, std::uint64_t bytes, gpu::Buffer* buffer, std::uint64_t offset) {
    if (!va || !bytes || !buffer) return;
    std::unique_lock lock(resource_mutex_);
    vas_.emplace(va, VaRange{va + bytes, buffer, offset, 0});
    max_range_ = std::max(max_range_, bytes);
}

void MetalContext::remove_va_range(std::uint64_t va, gpu::Buffer* buffer) {
    std::unique_lock lock(resource_mutex_);
    auto [lo, hi] = vas_.equal_range(va);
    for (auto it = lo; it != hi; ++it)
        if (it->second.buffer == buffer && !it->second.id) {
            vas_.erase(it);
            return;
        }
}

bool MetalContext::resolve_write(std::uint64_t va, gpu::Buffer*& buffer, std::uint64_t& offset) const {
    std::uint64_t bytes = 4;
    if (buffer_at(va, bytes, buffer, offset)) return true;
    return write_resolver_ && write_resolver_(va, buffer, offset);
}

void MetalContext::add_pipeline(std::uintptr_t id, const MetalComputePipeline& pipeline) {
    std::unique_lock lock(pipeline_mutex_);
    compute_[id] = pipeline;
}

void MetalContext::add_graphics_pipeline(std::uintptr_t id, const MetalGraphicsPipeline& pipeline) {
    std::unique_lock lock(pipeline_mutex_);
    graphics_[id] = pipeline;
}

void MetalContext::remove_pipeline(std::uintptr_t id) {
    std::unique_lock lock(pipeline_mutex_);
    compute_.erase(id);
    graphics_.erase(id);
}

bool MetalContext::compute_pipeline(std::uintptr_t id, MetalComputePipeline& out) const {
    std::shared_lock lock(pipeline_mutex_);
    const auto it = compute_.find(id);
    if (it == compute_.end()) return false;
    out = it->second;
    return true;
}

bool MetalContext::graphics_pipeline(std::uintptr_t id, MetalGraphicsPipeline& out) const {
    std::shared_lock lock(pipeline_mutex_);
    const auto it = graphics_.find(id);
    if (it == graphics_.end()) return false;
    out = it->second;
    return true;
}

void MetalContext::add_query_heap(QueryHeapId id, const QueryHeapEntry& entry) {
    std::unique_lock lock(pipeline_mutex_);
    queries_[id] = entry;
}

void MetalContext::remove_query_heap(QueryHeapId id) {
    std::unique_lock lock(pipeline_mutex_);
    queries_.erase(id);
}

bool MetalContext::query_heap(QueryHeapId id, QueryHeapEntry& out) const {
    std::shared_lock lock(pipeline_mutex_);
    const auto it = queries_.find(id);
    if (it == queries_.end()) return false;
    out = it->second;
    return true;
}

std::uint32_t MetalContext::query_heap_type(QueryHeapId id) const {
    QueryHeapEntry e;
    return query_heap(id, e) ? e.d3d12_type : UINT32_MAX;
}

void MetalContext::mark_device_lost(const char* where) {
    if (device_lost_.exchange(true)) return;
    std::fprintf(stderr, "[rt] d3d12-metal: device lost (%s)\n", where ? where : "?");
    if (on_lost_) on_lost_(where);
}

void MetalContext::note_unsupported(const char* what) {
    stats_.unsupported.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lock(unsupported_mutex_);
    const std::uint64_t n = ++unsupported_[what];
    if (n == 1 || n == 10 || n == 1000 || n == 100000)
        std::fprintf(stderr, "[rt] d3d12-metal: not implemented on Metal yet: %s (%llu)\n", what,
                     static_cast<unsigned long long>(n));
}

bool MetalContext::census_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_DRAW_CENSUS");
        return v && *v && *v != '0';
    }();
    return on;
}

void MetalContext::note_census(const char* pipeline, const char* what) {
    std::lock_guard lock(census_mutex_);
    ++census_[{pipeline ? pipeline : "?", what}];
}

std::string MetalContext::take_census() {
    std::map<std::pair<std::string, std::string>, std::uint64_t> taken;
    {
        std::lock_guard lock(census_mutex_);
        taken.swap(census_);
    }
    std::vector<std::pair<std::uint64_t, std::string>> rows;
    for (const auto& [k, n] : taken) rows.emplace_back(n, k.second + " " + k.first);
    std::sort(rows.rbegin(), rows.rend());
    std::string out;
    for (std::size_t i = 0; i < rows.size() && i < 24; ++i)
        out += (out.empty() ? "" : "; ") + rows[i].second + " x" + std::to_string(rows[i].first);
    return out;
}

const char* MetalContext::work_name(Work w) {
    static const char* names[] = {"draw", "draw indexed", "draw rect-list", "mesh", "mesh split64", "indirect draw",
                                  "indirect draw indexed", "indirect rect-list", "indirect mesh",
                                  "indirect mesh split64", "dispatch", "indirect dispatch",
                                  "ExecuteIndirect draw (no captured state)"};
    static_assert(sizeof(names) / sizeof(*names) == std::size_t(Work::count));
    return names[std::size_t(w)];
}

const char* MetalContext::fate_name(Fate f) {
    static const char* names[] = {"recorded", "PSO refused", "PSO unknown", "library pending", "pipeline compiling",
                                  "Metal refused the pipeline", "render target unknown", "vertex buffer unknown",
                                  "index buffer unknown", "arguments unknown", "not implemented",
                                  "a compute pass before it not ready"};
    static_assert(sizeof(names) / sizeof(*names) == std::size_t(Fate::count));
    return names[std::size_t(f)];
}

static std::int64_t guard_ns() {
    static const std::int64_t ns = [] {
        const char* v = std::getenv("GTA6RT_METAL_INDIRECT_GUARD_MS");
        return std::int64_t(v && *v ? std::strtoll(v, nullptr, 10) : 2000) * 1000000;
    }();
    return ns;
}

static std::int64_t steady_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

MetalContext::GuardMode MetalContext::guard_mode() {
    static const GuardMode mode = [] {
        const char* v = std::getenv("GTA6RT_METAL_INDIRECT_GUARD");
        if (!v || !*v || !std::strcmp(v, "producers")) return GuardMode::producers;
        if (!std::strcmp(v, "window")) return GuardMode::window;
        if (!std::strcmp(v, "off")) return GuardMode::off;
        std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_INDIRECT_GUARD=%s is not producers, window or off: "
                             "producers\n", v);
        return GuardMode::producers;
    }();
    return mode;
}

void MetalContext::note_compute_not_ready() { last_compute_skip_ns_.store(steady_ns(), std::memory_order_relaxed); }

bool MetalContext::producers_settling() const {
    if (guard_mode() != GuardMode::window) return false;
    const std::int64_t g = guard_ns();
    const std::int64_t last = last_compute_skip_ns_.load(std::memory_order_relaxed);
    return g > 0 && last && steady_ns() - last < g;
}

void MetalContext::note_unproduced(std::uint64_t lo, std::uint64_t hi, const char* pipeline, bool pointer) {
    if (hi <= lo) return;
    const std::uint64_t present = stats_.presents.load(std::memory_order_relaxed);
    std::lock_guard lock(unproduced_mutex_);
    if (unproduced_.size() > 4096)
        std::erase_if(unproduced_, [&](const auto& e) { return e.second.present + 1 < present; });
    auto& e = unproduced_[lo];
    e.hi = std::max(e.present + 1 >= present ? e.hi : 0, hi);
    e.present = present;
    e.pipeline = pipeline;
    e.pointer = pointer;
    unproduced_widest_ = std::max(unproduced_widest_, hi - lo);
}

void MetalContext::note_guard_pass(std::uint32_t tables, std::uint32_t pointers) {
    guard_passes_.fetch_add(1, std::memory_order_relaxed);
    guard_tables_.fetch_add(tables, std::memory_order_relaxed);
    guard_pointers_.fetch_add(pointers, std::memory_order_relaxed);
    if (!tables && !pointers) guard_blind_.fetch_add(1, std::memory_order_relaxed);
}

const char* MetalContext::unproduced(std::uint64_t lo, std::uint64_t hi, bool* pointer) const {
    const std::uint64_t present = stats_.presents.load(std::memory_order_relaxed);
    std::lock_guard lock(unproduced_mutex_);
    if (unproduced_.empty()) return nullptr;
    auto it = unproduced_.lower_bound(lo > unproduced_widest_ ? lo - unproduced_widest_ : 0);
    for (; it != unproduced_.end() && it->first < hi; ++it) {
        if (it->second.hi <= lo || it->second.present + 1 < present) continue;
        if (pointer) *pointer = it->second.pointer;
        return it->second.pipeline;
    }
    return nullptr;
}

void MetalContext::note_work(Work w, Fate f, const char* why) {
    work_[std::size_t(w) * std::size_t(Fate::count) + std::size_t(f)].fetch_add(1, std::memory_order_relaxed);
    if (f == Fate::recorded) return;
    std::lock_guard lock(work_mutex_);
    std::string key = std::string(work_name(w)) + ": " + fate_name(f);
    if (why && *why) key += std::string(" (") + std::string(why).substr(0, 140) + ")";
    ++work_why_[key];
}

static bool skip_report_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_SKIP_REPORT");
        return !v || *v != '0';
    }();
    return on;
}

void MetalContext::note_compute_skip(const char* pipeline, bool indirect, Fate f, const char* state) {
    if (!skip_report_on()) return;
    std::string key = std::string(pipeline ? pipeline : "?") + (indirect ? " indirect " : " direct ") + fate_name(f);
    if (state && *state) key += std::string(" [") + state + "]";
    std::lock_guard lock(skip_mutex_);
    ++skips_[key];
    ++skipped_ever_[pipeline ? pipeline : "?"];
}

std::string MetalContext::take_work_report(std::uint64_t presents) {
    const double frames = presents ? double(presents) : 1.0;
    std::string out;
    char text[256];
    if (skip_report_on()) {
        std::map<std::string, std::uint64_t> skips;
        std::size_t ever = 0;
        {
            std::lock_guard lock(skip_mutex_);
            skips.swap(skips_);
            ever = skipped_ever_.size();
        }
        if (!skips.empty()) {
            std::vector<std::pair<std::uint64_t, std::string>> rows;
            std::uint64_t total = 0;
            for (const auto& [k, n] : skips) rows.emplace_back(n, k), total += n;
            std::sort(rows.rbegin(), rows.rend());
            std::string line;
            for (const auto& [n, k] : rows) {
                std::snprintf(text, sizeof text, "%s%s %.1f", line.empty() ? "" : "; ", k.c_str(), double(n) / frames);
                line += text;
            }
            std::fprintf(stderr,
                         "[rt] d3d12-metal compute skipped by pipeline (since the last report, per frame; %zu "
                         "pipelines, %.1f passes a frame; %zu pipelines skipped since the start): %s\n",
                         rows.size(), double(total) / frames, ever, line.c_str());
        }
    }
    for (std::size_t w = 0; w < std::size_t(Work::count); ++w) {
        std::string row;
        std::uint64_t total = 0;
        for (std::size_t f = 0; f < std::size_t(Fate::count); ++f) {
            const std::size_t i = w * std::size_t(Fate::count) + f;
            const std::uint64_t now = work_[i].load(std::memory_order_relaxed);
            const std::uint64_t n = now - work_seen_[i];
            work_seen_[i] = now;
            if (!n) continue;
            total += n;
            std::snprintf(text, sizeof text, "%s%s %.1f", row.empty() ? "" : ", ", fate_name(Fate(f)), double(n) / frames);
            row += text;
        }
        if (!total) continue;
        std::snprintf(text, sizeof text, "%s%s %.1f (", out.empty() ? "" : "; ", work_name(Work(w)), double(total) / frames);
        out += text + row + ")";
    }
    const std::array<std::uint64_t, 4> guard{guard_passes_.load(), guard_tables_.load(), guard_pointers_.load(),
                                              guard_blind_.load()};
    if (guard[0] != guard_seen_[0]) {
        std::snprintf(text, sizeof text,
                      "%sguard: %.1f compute passes skipped, ranges marked from tables %.1f and root pointers %.1f, "
                      "passes naming none %.1f",
                      out.empty() ? "" : "; ", double(guard[0] - guard_seen_[0]) / frames,
                      double(guard[1] - guard_seen_[1]) / frames, double(guard[2] - guard_seen_[2]) / frames,
                      double(guard[3] - guard_seen_[3]) / frames);
        out += text;
    }
    guard_seen_ = guard;
    std::map<std::string, std::uint64_t> why;
    {
        std::lock_guard lock(work_mutex_);
        why.swap(work_why_);
    }
    std::vector<std::pair<std::uint64_t, std::string>> rows;
    for (const auto& [k, n] : why) rows.emplace_back(n, k);
    std::sort(rows.rbegin(), rows.rend());
    for (std::size_t i = 0; i < rows.size() && i < 12; ++i) {
        std::snprintf(text, sizeof text, "%s%.1f/frame ", i ? "; " : " || skipped: ", double(rows[i].first) / frames);
        out += text + rows[i].second;
    }
    return out;
}

void MetalContext::note_submitted(gpu::Fence* progress, std::uint64_t value) { marks_.note_submitted(progress, value); }

void MetalContext::forget_queue(gpu::Fence* progress) { marks_.forget(progress); }

std::vector<std::pair<gpu::Fence*, std::uint64_t>> MetalContext::submitted() const { return marks_.submitted(); }

std::vector<std::pair<gpu::Fence*, std::uint64_t>> MetalContext::submitted_only() const {
    return marks_.submitted_only();
}

void MetalContext::begin_in_flight(gpu::Fence* progress, std::uint64_t value) {
    marks_.begin_in_flight(progress, value);
}

void MetalContext::end_in_flight(gpu::Fence* progress) { marks_.end_in_flight(progress); }

bool MetalContext::reached(const std::vector<std::pair<gpu::Fence*, std::uint64_t>>& marks) const {
    return marks_.reached(marks);
}

// ---- MetalQueue ----

namespace {

// GTA6RT_METAL_RELEASE_WORKER (default on): held work that a Signal releases is replayed and submitted by a worker
// thread of its queue, so the thread whose Signal released it (the list-values releaser, a CPU Signal) returns at
// once. 0: released work runs inside that Signal, as before.
bool release_worker_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_RELEASE_WORKER");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// GTA6RT_METAL_SUBMIT_AHEAD=1 (off by default): a batch that would run inline refreshes the console heaps on the
// calling thread and goes to the queue's worker for the rest (shadows, title textures, replay, commit).
bool submit_ahead_on() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_SUBMIT_AHEAD");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

thread_local bool t_heaps_ahead = false;

// GTA6RT_METAL_SUBMIT_THREADS=1 (diagnostic, off): every 5 s, the wall time each thread spent in MetalQueue::execute
// (callers) and in released work (workers).
class SubmitThreads {
public:
    static bool on() {
        static const bool v = [] {
            const char* e = std::getenv("GTA6RT_METAL_SUBMIT_THREADS");
            return e && std::strcmp(e, "1") == 0;
        }();
        return v;
    }
    static void add(bool worker, std::int64_t ns) {
        static SubmitThreads s;
        s.note(worker, ns);
    }

private:
    struct Row {
        std::string name;
        std::uint64_t calls = 0, ns = 0;
        bool worker = false;
    };
    std::mutex mutex_;
    std::map<std::uint64_t, Row> rows_;
    std::int64_t since_ = 0;

    static std::int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }
    void note(bool worker, std::int64_t ns) {
        std::uint64_t tid = 0;
        pthread_threadid_np(nullptr, &tid);
        const std::int64_t t = now();
        std::lock_guard lock(mutex_);
        if (!since_) since_ = t;
        Row& r = rows_[tid];
        if (r.name.empty()) {
            char name[64] = {};
            pthread_getname_np(pthread_self(), name, sizeof name);
            r.name = name[0] ? name : "unnamed";
        }
        r.worker = worker;
        ++r.calls;
        r.ns += std::uint64_t(ns);
        if (t - since_ < 5'000'000'000) return;
        const double wall = double(t - since_);
        std::string line;
        for (const auto& [id, row] : rows_) {
            if (!row.calls) continue;
            char part[192];
            std::snprintf(part, sizeof part, "%s%s %llu (%s): %llu, %.1f ms (%.1f%%)", line.empty() ? "" : "; ",
                          row.name.c_str(), static_cast<unsigned long long>(id), row.worker ? "worker" : "caller",
                          static_cast<unsigned long long>(row.calls), double(row.ns) * 1e-6, double(row.ns) / wall * 100);
            line += part;
        }
        std::fprintf(stderr, "[rt] d3d12-metal submit threads last %.1f s (calls, wall in submission work): %s\n",
                     wall * 1e-9, line.c_str());
        for (auto& [id, row] : rows_) row.calls = row.ns = 0;
        since_ = t;
    }
};

static_assert(sizeof(pthread_t) <= sizeof(void*));

pthread_t thread_of(void* handle) {
    pthread_t t{};
    std::memcpy(&t, &handle, sizeof t);
    return t;
}

constexpr std::size_t kWorkerStack = 8u << 20;

// The worker's stack, above 4 GiB: the image has no 4 GiB page zero, so an anywhere allocation lands in the low 4 GiB
// and can split the hole the title's 185 MiB 32-bit reservation needs (fr10-c/-d stopped at boot there). Null if
// none could be placed above 4 GiB.
void* high_stack() {
    for (std::uintptr_t hint = 0x300000000000ull; hint < 0x700000000000ull; hint += 0x80000000000ull) {
        void* p = mmap(reinterpret_cast<void*>(hint), kWorkerStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) continue;
        if (reinterpret_cast<std::uintptr_t>(p) >= (std::uintptr_t(1) << 32)) {
            mprotect(p, 16384, PROT_NONE);
            return p;
        }
        munmap(p, kWorkerStack);
    }
    return nullptr;
}

}  // namespace

MetalQueue::MetalQueue(MetalContext& context, gpu::QueueType type, const char* label)
    : context_(context), type_(type) {
    queue_ = context.gpu().create_queue(type, label);
    progress_ = context.gpu().create_fence(0);
    if (!queue_ || !progress_) {
        queue_.reset();
        return;
    }
    if (release_worker_on() && (worker_stack_ = high_stack())) {
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstack(&attr, worker_stack_, kWorkerStack);
        pthread_t thread{};
        const int rc = pthread_create(
            &thread, &attr,
            [](void* self) -> void* {
                static_cast<MetalQueue*>(self)->worker_main();
                return nullptr;
            },
            this);
        pthread_attr_destroy(&attr);
        if (rc == 0) {
            std::memcpy(&worker_, &thread, sizeof thread);
            use_worker_ = true;
        } else {
            munmap(worker_stack_, kWorkerStack);
            worker_stack_ = nullptr;
            std::fprintf(stderr, "[rt] d3d12-metal: queue %s: no release worker (error %d); released work runs on the "
                                 "releasing thread\n", label ? label : "?", rc);
        }
    } else if (release_worker_on()) {
        std::fprintf(stderr, "[rt] d3d12-metal: queue %s: no stack above 4 GiB for a release worker; released work "
                             "runs on the releasing thread\n", label ? label : "?");
    }
    context_.holds().attach(this);
}

MetalQueue::~MetalQueue() {
    if (!queue_) return;
    context_.holds().detach(this);
    if (use_worker_) {
        {
            std::lock_guard state(state_mutex_);
            stop_worker_ = true;
        }
        work_cv_.notify_all();
        pthread_join(thread_of(worker_), nullptr);
        munmap(worker_stack_, kWorkerStack);
    }
    context_.forget_queue(progress_.get());
    {
        std::lock_guard state(state_mutex_);
        if (!held_.empty()) {
            std::fprintf(stderr, "[rt] d3d12-metal: queue destroyed with %zu held operation(s) never submitted\n",
                         held_.size());
            context_.holds().held_changed(-static_cast<std::int64_t>(held_.size()));
            held_.clear();
        }
    }
    context_.holds().pump_ready();
    queue_->wait_idle(5'000'000'000ull);
}

std::uint64_t MetalQueue::completed() const { return progress_ ? progress_->completed_value() : 0; }

bool MetalQueue::idle(std::uint64_t timeout_ns) {
    if (use_worker_ && !pthread_equal(pthread_self(), thread_of(worker_))) {
        std::unique_lock state(state_mutex_);
        if (!done_cv_.wait_for(state, std::chrono::nanoseconds(timeout_ns),
                               [this] { return ready_.empty() && !running_; }))
            return false;
    }
    const gpu::Status s = queue_->wait_idle(timeout_ns);
    if (s == gpu::Status::device_lost) context_.mark_device_lost("wait_idle");
    return s == gpu::Status::ok;
}

bool MetalQueue::waits_pending(const std::vector<gpu::Fence*>& fences, const std::vector<std::uint64_t>& values) const {
    for (std::size_t i = 0; i < fences.size(); ++i)
        if (context_.holds().pending(fences[i], values[i])) return true;
    return false;
}

bool MetalQueue::must_hold() const {
    return !held_.empty() || !ready_.empty() || running_ || waits_pending(waits_, wait_values_);
}

void MetalQueue::retire_pins(std::vector<std::shared_ptr<void>>& pins, std::uint64_t ticket) {
    for (auto& pin : pins) {
        if (ticket) pin_queue_.push_back({ticket, std::move(pin)});
        else retired_pins_.push_back(std::move(pin));
    }
    pins.clear();
}

void MetalQueue::drain_pins(std::vector<std::shared_ptr<void>>& out) {
    out.swap(retired_pins_);
    if (pin_queue_.empty()) return;
    const std::uint64_t done = completed();
    while (!pin_queue_.empty() && pin_queue_.front().ticket <= done) {
        out.push_back(std::move(pin_queue_.front().pin));
        pin_queue_.pop_front();
    }
}

void MetalQueue::hold(Deferred&& op) {
    op.seq = context_.holds().next_seq();
    if (op.kind != Deferred::Kind::marker) {
        op.waits = std::move(waits_);
        op.wait_values = std::move(wait_values_);
        op.wait_pins = std::move(wait_pins_);
        waits_.clear();
        wait_values_.clear();
        wait_pins_.clear();
    }
    held_.push_back(std::move(op));
    context_.holds().held_changed(1);
    context_.stats().holds.fetch_add(1, std::memory_order_relaxed);
}

MetalQueue::Waits MetalQueue::take_waits() {
    Waits w{std::move(waits_), std::move(wait_values_), std::move(wait_pins_)};
    waits_.clear();
    wait_values_.clear();
    wait_pins_.clear();
    return w;
}

// Waits an operation did not reach the queue with (it failed before its submission) go to the next one, ahead of
// any recorded since; the pins of consumed waits are kept until the submission that carried them is done.
void MetalQueue::settle_waits(Waits& waits, std::uint64_t ticket) {
    if (!waits.fences.empty()) {
        waits_.insert(waits_.begin(), waits.fences.begin(), waits.fences.end());
        wait_values_.insert(wait_values_.begin(), waits.values.begin(), waits.values.end());
        wait_pins_.insert(wait_pins_.begin(), std::make_move_iterator(waits.pins.begin()),
                          std::make_move_iterator(waits.pins.end()));
        waits = {};
        return;
    }
    retire_pins(waits.pins, ticket);
}

void MetalQueue::consume_waits(Waits& waits) {
    for (std::size_t i = 0; i < waits.fences.size(); ++i) queue_->wait(waits.fences[i], waits.values[i]);
    waits.fences.clear();
    waits.values.clear();
}

std::uint64_t MetalQueue::mark_progress() {
    ++submitted_;
    if (queue_->signal(progress_.get(), submitted_) != gpu::Status::ok)
        context_.mark_device_lost("progress signal");
    context_.note_submitted(progress_.get(), submitted_);
    return submitted_;
}

bool MetalQueue::submit_signal(gpu::Fence* fence, std::uint64_t value, Waits& waits, std::uint64_t* ticket) {
    if (!context_.holds().would_signal(fence, value)) return true;
    consume_waits(waits);
    *ticket = submitted_ + 1;
    const gpu::Status s = queue_->signal(fence, value);
    if (s != gpu::Status::ok) return false;
    *ticket = mark_progress();
    context_.holds().signaled(fence, value);
    return true;
}

gpu::CommandList* MetalQueue::list_slot(std::size_t index) {
    while (lists_.size() <= index) lists_.push_back(context_.gpu().create_command_list(type_));
    gpu::CommandList* list = lists_[index].get();
    if (list) list->reset();
    return list;
}

ReplayResult MetalQueue::execute_now(std::span<const CommandList* const> lists, Waits& waits, std::uint64_t* ticket) {
    using clock = std::chrono::steady_clock;
    // From before anything the submission reads is picked until its progress value exists; a submission that failed
    // still signals that value, so marks taken meanwhile are reached.
    struct InFlight {
        MetalQueue& q;
        const std::uint64_t value;
        InFlight(MetalQueue& queue) : q(queue), value(queue.submitted_ + 1) {
            q.context_.begin_in_flight(q.progress_.get(), value);
        }
        ~InFlight() {
            if (q.submitted_ < value && !q.context_.is_device_lost()) q.mark_progress();
            q.context_.end_in_flight(q.progress_.get());
        }
    } in_flight(*this);
    auto& st = context_.stats();
    const auto t0 = clock::now();
    context_.run_before_execute();
    const auto t1 = clock::now();
    struct Replayed {
        std::int64_t start = submit_phases::now_ns();
        ~Replayed() {
            submit_phases::add(submit_phases::replay, std::uint64_t(submit_phases::now_ns() - start));
            submit_phases::submitted();
        }
    } replayed;
    if (!context_.bindless_prepare()) return ReplayResult::unsupported;
    std::vector<gpu::CommandList*> recorded;
    recorded.reserve(lists.size());
    std::vector<label::Write> labels;
    std::vector<std::unique_ptr<gpu::Buffer>> temps;
    capture::drop_completions();
    for (std::size_t i = 0; i < lists.size(); ++i) {
        gpu::CommandList* out = list_slot(i);
        if (!out) return ReplayResult::unsupported;
        const ReplayResult r = metal_replay(*lists[i], *out, context_, type_, &labels, &temps);
        if (r != ReplayResult::success) return r;
        if (const gpu::Status s = out->close(); s != gpu::Status::ok) {
            std::fprintf(stderr, "[rt] d3d12-metal: a recorded list did not close: %s\n", gpu::status_name(s));
            return ReplayResult::unsupported;
        }
        recorded.push_back(out);
    }
    const auto t2 = clock::now();
    consume_waits(waits);
    *ticket = submitted_ + 1;
    const gpu::Status s = queue_->execute(recorded);
    if (s == gpu::Status::device_lost) context_.mark_device_lost("execute");
    if (s != gpu::Status::ok) {
        static std::atomic<std::uint64_t> failed{0};
        const std::uint64_t n = ++failed;
        if (n <= 4 || !(n & (n - 1)))
            std::fprintf(stderr, "[rt] d3d12-metal: execute: %s (%llu so far; the backend's [metal] line says why)\n",
                         gpu::status_name(s), static_cast<unsigned long long>(n));
        return ReplayResult::unsupported;
    }
    *ticket = mark_progress();
    for (capture::Completion& f : capture::take_completions())
        progress_->on_completion(*ticket, [f = std::move(f)] { f(true); });
    if (!labels.empty()) {
        const gpu::ClockCalibration cal = queue_->clock_calibration();
        progress_->on_completion(*ticket, [labels = std::move(labels), cal] {
            for (const label::Write& w : labels) {
                std::uint64_t value = w.value;
                if (w.clock == 1) {
                    const auto now = std::uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                                       std::chrono::steady_clock::now().time_since_epoch())
                                                       .count());
                    value = cal.gpu_ticks + (now > cal.cpu_ns ? now - cal.cpu_ns : 0);
                }
                label::store_value(w.target, value);
            }
        });
    }
    const auto t3 = clock::now();
    const auto us = [](auto a, auto b) {
        return std::uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(b - a).count());
    };
    st.executes.fetch_add(1, std::memory_order_relaxed);
    st.lists.fetch_add(lists.size(), std::memory_order_relaxed);
    st.before_us.fetch_add(us(t0, t1), std::memory_order_relaxed);
    st.replay_us.fetch_add(us(t1, t2), std::memory_order_relaxed);
    st.execute_us.fetch_add(us(t2, t3), std::memory_order_relaxed);
    return ReplayResult::success;
}

bool MetalContext::heaps_refreshed_ahead() { return t_heaps_ahead; }

ReplayResult MetalQueue::execute(std::span<const CommandList* const> lists, const PinFn& pin) {
    const bool timed = SubmitThreads::on();
    const std::int64_t start = timed ? submit_phases::now_ns() : 0;
    struct Timed {
        bool on;
        std::int64_t start;
        ~Timed() {
            if (on) SubmitThreads::add(false, submit_phases::now_ns() - start);
        }
    } timed_call{timed, start};
    ReplayResult result = ReplayResult::success;
    bool held = false;
    bool ahead = false;
    std::vector<std::shared_ptr<void>> retired;
    std::unique_lock state(state_mutex_);
    if (submit_ahead_on() && use_worker_ && context_.has_heaps_ahead() && !context_.is_device_lost() && !must_hold()) {
        state.unlock();
        context_.run_heaps_ahead();
        state.lock();
        ahead = true;
    }
    if (context_.is_device_lost()) {
        result = ReplayResult::unsupported;
    } else if (ahead) {
        Deferred op;
        op.kind = Deferred::Kind::batch;
        op.heaps_ahead = true;
        op.lists.reserve(lists.size());
        for (const CommandList* list : lists) op.lists.push_back(*list);
        if (pin) op.pins.push_back(pin());
        hold(std::move(op));
        held = true;
    } else if (!must_hold()) {
        Waits waits = take_waits();
        ++running_;
        state.unlock();
        std::uint64_t ticket = 0, after = 0;
        {
            std::lock_guard exec(exec_mutex_);
            result = execute_now(lists, waits, &ticket);
            after = submitted_;
        }
        state.lock();
        settle_waits(waits, ticket);
        if (result == ReplayResult::success && pin) {
            std::vector<std::shared_ptr<void>> pins{pin()};
            retire_pins(pins, after);
        }
        --running_;
        held = !held_.empty();
        done_cv_.notify_all();
    } else {
        Deferred op;
        op.kind = Deferred::Kind::batch;
        op.lists.reserve(lists.size());
        for (const CommandList* list : lists) op.lists.push_back(*list);
        if (pin) op.pins.push_back(pin());
        hold(std::move(op));
        held = true;
    }
    drain_pins(retired);
    state.unlock();
    retired.clear();
    if (held) context_.holds().pump_ready();
    return result;
}

bool MetalQueue::signal(gpu::Fence* fence, std::uint64_t value, const PinFn& pin) {
    bool ok = true;
    std::vector<std::shared_ptr<void>> retired;
    std::unique_lock state(state_mutex_);
    if (must_hold()) {
        Deferred op;
        op.kind = Deferred::Kind::signal;
        op.fence = fence;
        op.value = value;
        if (pin) op.pins.push_back(pin());
        hold(std::move(op));
    } else {
        Waits waits = take_waits();
        ++running_;
        state.unlock();
        std::uint64_t ticket = 0;
        {
            std::lock_guard exec(exec_mutex_);
            ok = submit_signal(fence, value, waits, &ticket);
        }
        state.lock();
        settle_waits(waits, ticket);
        --running_;
        done_cv_.notify_all();
    }
    drain_pins(retired);
    state.unlock();
    retired.clear();
    context_.holds().pump_ready();
    return ok;
}

void MetalQueue::wait(gpu::Fence* fence, std::uint64_t value, const PinFn& pin) {
    std::vector<std::shared_ptr<void>> retired;
    std::lock_guard state(state_mutex_);
    waits_.push_back(fence);
    wait_values_.push_back(value);
    if (pin) wait_pins_.push_back(pin());
    drain_pins(retired);
}

// Only writers whose Signal is already submitted: submitted work waits only on submitted Signals, so the consumer
// cannot be held forever by what it now waits for, while a gate the pump keeps shut still has its cap.
bool MetalQueue::relay_gate(gpu::Fence* gate, std::uint64_t value, const std::vector<ExtraWait>& writers) {
    if (!gate || writers.empty()) return false;
    for (const ExtraWait& w : writers)
        if (!w.fence || context_.holds().pending(w.fence, w.value)) return false;
    std::lock_guard state(state_mutex_);
    const auto attach = [&](std::vector<gpu::Fence*>& fences, std::vector<std::uint64_t>& values,
                            std::vector<std::shared_ptr<void>>& pins) {
        for (std::size_t i = 0; i < fences.size(); ++i)
            if (fences[i] == gate && values[i] == value) {
                for (const ExtraWait& w : writers) {
                    fences.push_back(w.fence);
                    values.push_back(w.value);
                    if (w.pin) pins.push_back(w.pin());
                }
                return true;
            }
        return false;
    };
    for (Deferred& op : held_)
        if (op.kind != Deferred::Kind::marker && attach(op.waits, op.wait_values, op.wait_pins)) return true;
    return attach(waits_, wait_values_, wait_pins_);
}

bool MetalQueue::hold_census(std::uint64_t (&out)[5]) {
    std::unique_lock state(state_mutex_, std::try_to_lock);
    if (!state) return false;
    std::uint64_t ops = 0, lists = 0, bytes = 0, pins = 0;
    const auto count = [&](const std::deque<Deferred>& queue) {
        for (const Deferred& op : queue) {
            ++ops;
            lists += op.lists.size();
            for (const CommandList& list : op.lists) bytes += list.commands().size_bytes();
            pins += op.pins.size() + op.wait_pins.size();
        }
    };
    count(held_);
    count(ready_);
    out[0] = ops;
    out[1] = lists;
    out[2] = bytes;
    out[3] = pins;
    out[4] = pin_queue_.size() + retired_pins_.size();
    return true;
}

void MetalQueue::marker(DebugMarker::Kind kind, const char*) {
    (void)kind;
}

// With exec_mutex_ held. Returns the queue's last submission after the operation (its pins are kept until then).
std::uint64_t MetalQueue::run(Deferred& op, Waits& waits) {
    std::uint64_t ticket = 0;
    switch (op.kind) {
    case Deferred::Kind::batch: {
        std::vector<const CommandList*> lists;
        for (const CommandList& list : op.lists) lists.push_back(&list);
        t_heaps_ahead = op.heaps_ahead;
        const ReplayResult result = execute_now(lists, waits, &ticket);
        t_heaps_ahead = false;
        if (result != ReplayResult::success) {
            int none = static_cast<int>(ReplayResult::success);
            held_failure_.compare_exchange_strong(none, static_cast<int>(result));
            std::fprintf(stderr, "[rt] d3d12-metal: a held ExecuteCommandLists failed when released (%d)\n",
                         static_cast<int>(result));
        }
        break;
    }
    case Deferred::Kind::signal:
        if (!submit_signal(op.fence, op.value, waits, &ticket))
            std::fprintf(stderr, "[rt] d3d12-metal: a held Signal failed when it was released\n");
        break;
    case Deferred::Kind::marker:
        break;
    }
    return std::max(ticket, submitted_);
}

// Runs what release_ready handed over, in order. An operation counts as held (QueueHolds' count, oldest_held_seq for
// after_held) until it has run; then the worker pumps, since a Signal it submitted may release other queues' work.
void MetalQueue::worker_main() {
    pthread_setname_np("gta6rt metal release");
    for (;;) {
        Deferred op;
        {
            std::unique_lock state(state_mutex_);
            work_cv_.wait(state, [this] { return stop_worker_ || !ready_.empty(); });
            if (ready_.empty()) return;
            op = std::move(ready_.front());
            ready_.pop_front();
            ++running_;
            running_seq_ = op.seq;
        }
        Waits waits{std::move(op.waits), std::move(op.wait_values), std::move(op.wait_pins)};
        std::uint64_t after = 0;
        bool ran = false;
        {
            const std::int64_t start = SubmitThreads::on() ? submit_phases::now_ns() : 0;
            std::lock_guard exec(exec_mutex_);
            if (!context_.is_device_lost()) {
                after = run(op, waits);
                ran = true;
            }
            if (start) SubmitThreads::add(true, submit_phases::now_ns() - start);
        }
        std::vector<std::shared_ptr<void>> retired;
        {
            std::lock_guard state(state_mutex_);
            if (ran) settle_waits(waits, after);
            else retire_pins(waits.pins, 0);
            retire_pins(op.pins, after);
            --running_;
            running_seq_ = 0;
            context_.holds().held_changed(-1);
            drain_pins(retired);
        }
        done_cv_.notify_all();
        retired.clear();
        op = Deferred{};
        context_.holds().pump_ready();
    }
}

bool MetalQueue::release_ready() {
    std::vector<std::shared_ptr<void>> retired;
    bool released = false;
    {
        std::lock_guard state(state_mutex_);
        while (!held_.empty() &&
               (context_.is_device_lost() || !waits_pending(held_.front().waits, held_.front().wait_values))) {
            Deferred op = std::move(held_.front());
            held_.pop_front();
            released = true;
            if (use_worker_) {
                ready_.push_back(std::move(op));
                continue;
            }
            context_.holds().held_changed(-1);
            if (context_.is_device_lost()) continue;
            Waits waits{std::move(op.waits), std::move(op.wait_values), std::move(op.wait_pins)};
            std::uint64_t after = 0;
            {
                std::lock_guard exec(exec_mutex_);
                after = run(op, waits);
            }
            settle_waits(waits, after);
            retire_pins(op.pins, after);
        }
        drain_pins(retired);
    }
    if (released && use_worker_) work_cv_.notify_one();
    return released;
}

void MetalQueue::discard_waiting_on(gpu::Fence* fence) {
    std::vector<Deferred> dropped;
    std::lock_guard state(state_mutex_);
    for (auto it = held_.begin(); it != held_.end();) {
        if (std::find(it->waits.begin(), it->waits.end(), fence) == it->waits.end() &&
            !(it->kind == Deferred::Kind::signal && it->fence == fence)) {
            ++it;
            continue;
        }
        std::fprintf(stderr, "[rt] d3d12-metal: a fence was released while a queue held work naming it; dropped\n");
        dropped.push_back(std::move(*it));
        it = held_.erase(it);
        context_.holds().held_changed(-1);
    }
}

std::uint64_t MetalQueue::oldest_held_seq() {
    std::lock_guard state(state_mutex_);
    if (running_seq_) return running_seq_;
    if (!ready_.empty()) return ready_.front().seq;
    return held_.empty() ? 0 : held_.front().seq;
}


// ---- SceneProbe ----

namespace {

float half_float(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float s = (h & 0x8000) ? -1.0f : 1.0f;
    if (!e) return s * std::ldexp(float(m), -24);
    if (e == 31) return m ? NAN : s * INFINITY;
    return s * std::ldexp(float(1024 + m), e - 25);
}

float small_float(std::uint32_t bits, int mantissa) {
    const std::uint32_t m = bits & ((1u << mantissa) - 1), e = bits >> mantissa;
    if (!e) return std::ldexp(float(m), -14 - mantissa);
    if (e == 31) return m ? NAN : INFINITY;
    return std::ldexp(float((1u << mantissa) + m), int(e) - 15 - mantissa);
}

// DXGI texel to up to 4 floats (snorm as -1..1); the channel count, 0 for a format not decoded here.
int decode_texel(std::uint32_t f, const std::uint8_t* p, float v[4]) {
    std::uint32_t w;
    std::memcpy(&w, p, 4);
    switch (f) {
    case 2: case 6: std::memcpy(v, p, f == 2 ? 16 : 12); return f == 2 ? 4 : 3;
    case 10: case 34: case 54: {
        const int n = f == 10 ? 4 : f == 34 ? 2 : 1;
        for (int c = 0; c < n; ++c) {
            std::uint16_t h;
            std::memcpy(&h, p + 2 * c, 2);
            v[c] = half_float(h);
        }
        return n;
    }
    case 11: case 35: case 56: {
        const int n = f == 11 ? 4 : f == 35 ? 2 : 1;
        for (int c = 0; c < n; ++c) {
            std::uint16_t h;
            std::memcpy(&h, p + 2 * c, 2);
            v[c] = float(h) / 65535.0f;
        }
        return n;
    }
    case 13: case 37: {
        const int n = f == 13 ? 4 : 2;
        for (int c = 0; c < n; ++c) {
            std::int16_t h;
            std::memcpy(&h, p + 2 * c, 2);
            v[c] = std::max(-1.0f, float(h) / 32767.0f);
        }
        return n;
    }
    case 16: std::memcpy(v, p, 8); return 2;
    case 20: case 39: case 40: case 41: case 45: std::memcpy(v, p, 4); return 1;
    case 55: v[0] = float(w & 0xffff) / 65535.0f; return 1;
    case 24: v[0] = float(w & 1023) / 1023.0f, v[1] = float((w >> 10) & 1023) / 1023.0f;
        v[2] = float((w >> 20) & 1023) / 1023.0f, v[3] = float(w >> 30) / 3.0f; return 4;
    case 26: v[0] = small_float(w & 2047, 6), v[1] = small_float((w >> 11) & 2047, 6), v[2] = small_float(w >> 22, 5);
        return 3;
    case 28: case 29: case 30: case 87: case 91: case 88:
        for (int c = 0; c < 4; ++c) v[c] = float(p[c]) / 255.0f;
        if (f == 87 || f == 91 || f == 88) std::swap(v[0], v[2]);
        return 4;
    case 31: for (int c = 0; c < 4; ++c) v[c] = std::max(-1.0f, float(std::int8_t(p[c])) / 127.0f); return 4;
    case 49: v[0] = float(p[0]) / 255.0f, v[1] = float(p[1]) / 255.0f; return 2;
    case 51: v[0] = std::max(-1.0f, float(std::int8_t(p[0])) / 127.0f), v[1] = std::max(-1.0f, float(std::int8_t(p[1])) / 127.0f);
        return 2;
    case 61: case 62: case 65: v[0] = float(p[0]) / 255.0f; return 1;
    case 67: {
        const float scale = std::ldexp(1.0f, int(w >> 27) - 24);
        v[0] = float(w & 511) * scale, v[1] = float((w >> 9) & 511) * scale, v[2] = float((w >> 18) & 511) * scale;
        return 3;
    }
    case 42: case 57: v[0] = float(f == 42 ? w : (w & 0xffff)); return 1;
    default: return 0;
    }
}

std::string short_name(const std::string& s) { return s.size() > 90 ? s.substr(0, 90) + "..." : s; }

std::string target_text(const SceneProbe::Target& t) {
    char b[64];
    std::snprintf(b, sizeof b, "f%u %ux%u #%llx", t.format, t.width, t.height, static_cast<unsigned long long>(t.id));
    return b;
}

}  // namespace

std::unique_ptr<SceneProbe> SceneProbe::create(MetalContext& context) {
    const char* p = std::getenv("GTA6RT_METAL_PRESENT_SCENE");
    const char* d = std::getenv("GTA6RT_METAL_SCENE_DUMP");
    const char* l = std::getenv("GTA6RT_METAL_SCENE_LOG");
    const char* a = std::getenv("GTA6RT_METAL_SCENE_ALBEDO");
    if (!(p && *p && *p != '0') && !(d && *d) && !(l && *l == '1') && !(a && *a && *a != '0'))
        return check_seconds() > 0 ? std::make_unique<SceneProbe>(context, true) : nullptr;
    return std::make_unique<SceneProbe>(context);
}

double SceneProbe::check_seconds() {
    static const double s = [] {
        const char* v = std::getenv("GTA6RT_METAL_GBUFFER_CHECK");
        return v && *v ? std::max(0.0, std::strtod(v, nullptr)) : 10.0;
    }();
    return s;
}

SceneProbe::SceneProbe(MetalContext& context, bool check_only)
    : context_(context), check_only_(check_only), check_after_s_(check_seconds()) {
    if (check_only_) {
        std::fprintf(stderr, "[rt] d3d12-metal G-buffer check: at world+%.0f s (GTA6RT_METAL_GBUFFER_CHECK=0: off)\n",
                     check_after_s_);
        return;
    }
    if (const char* s = std::getenv("GTA6RT_METAL_SCENE_SIZE"); s && *s) {
        unsigned w = 0, h = 0;
        if (std::sscanf(s, "%ux%u", &w, &h) == 2 && w && h) width_ = w, height_ = h;
    }
    if (const char* p = std::getenv("GTA6RT_METAL_PRESENT_SCENE"); p && *p) present_mode_ = std::clamp(std::atoi(p), 0, 2);
    if (const char* e = std::getenv("GTA6RT_METAL_SCENE_EXPOSURE"); e && *e) fixed_exposure_ = std::strtof(e, nullptr);
    if (const char* d = std::getenv("GTA6RT_METAL_SCENE_DUMP"); d && *d) {
        std::string v = d;
        const std::size_t c = v.find(',');
        dump_dir_ = v.substr(0, c);
        if (c != std::string::npos) {
            unsigned long long a = 0, b = 0, n = 0;
            const int got = std::sscanf(v.c_str() + c + 1, "%llu,%llu,%llu", &a, &b, &n);
            if (got >= 1 && a) dump_first_ = a;
            if (got >= 2 && b) dump_every_ = b;
            if (got >= 3) dump_count_ = n;
        }
        ::mkdir(dump_dir_.c_str(), 0755);
    }
    if (const char* l = std::getenv("GTA6RT_METAL_SCENE_LOG"); l && *l == '1') log_only_ = dump_dir_.empty();
    if (const char* n = std::getenv("GTA6RT_METAL_SCENE_PASSES"); n && *n)
        max_passes_ = std::max<std::size_t>(1, std::strtoull(n, nullptr, 10));
    if (const char* n = std::getenv("GTA6RT_METAL_SCENE_STAGES"); n && *n)
        stages_max_ = std::uint32_t(std::min<unsigned long>(64, std::strtoul(n, nullptr, 10)));
    for (std::string t = std::getenv("GTA6RT_METAL_SCENE_AFTER") ? std::getenv("GTA6RT_METAL_SCENE_AFTER") : ""; !t.empty();) {
        const auto comma = t.find(',');
        if (comma) after_.push_back(t.substr(0, comma));
        t = comma == std::string::npos ? "" : t.substr(comma + 1);
    }
    if (const char* r = std::getenv("GTA6RT_METAL_SCENE_RAW"); r && *r == '1') raw_ = true;
    if (const char* r = std::getenv("GTA6RT_METAL_SCENE_SENTINEL"); r && *r == '1') sentinel_ = true;
    if (const char* a = std::getenv("GTA6RT_METAL_SCENE_ALBEDO"); a && *a) albedo_every_ = std::strtoull(a, nullptr, 10);
    if (const char* a = std::getenv("GTA6RT_METAL_SCENE_ALBEDO_PNG"); a && *a) {
        albedo_dir_ = a;
        ::mkdir(albedo_dir_.c_str(), 0755);
    }
    for (const char* p = std::getenv("GTA6RT_METAL_SCENE_PIXELS"); p && *p && pixels_.size() < 4;) {
        unsigned x = 0, y = 0;
        if (std::sscanf(p, "%u,%u", &x, &y) == 2 && x < width_ && y < height_) pixels_.push_back({x, y});
        p = std::strchr(p, ';');
        if (p) ++p;
    }
    if (const char* c = std::getenv("GTA6RT_METAL_GBUFFER_CHECK_DUMP"); c && *c == '1') check_dump_ = true;
    if (const char* c = std::getenv("GTA6RT_METAL_SCENE_PIXELS_DRAWS"); c && *c == '1') pixel_draws_ = true;
    if (const char* c = std::getenv("GTA6RT_METAL_SCENE_PIXELS_TSHARPS"); c && *c == '1') pixel_tsharps_ = true;
    std::fprintf(stderr,
                 "[rt] d3d12-metal scene probe: render size %ux%u, present %s, %s%s (frame %llu, then every %llu, %llu "
                 "times)\n",
                 width_, height_, present_mode_ == 1 ? "scene under the UI plane" : present_mode_ == 2 ? "scene alone" : "off",
                 dump_dir_.empty() ? (log_only_ ? "pass log" : "no dumps") : "dumps to ", dump_dir_.c_str(),
                 static_cast<unsigned long long>(dump_first_), static_cast<unsigned long long>(dump_every_),
                 static_cast<unsigned long long>(dump_count_));
}

SceneProbe::~SceneProbe() = default;

bool SceneProbe::hdr_format(std::uint32_t f) { return f == 2 || f == 10 || f == 26 || f == 67; }

bool SceneProbe::pass_boundary(const Target* rts, std::uint32_t count, const std::string& next, gpu::CommandList& out,
                               const Resolve& resolve) {
    const auto holds = [](const Target* set, std::uint32_t n, ResourceId id) {
        for (std::uint32_t i = 0; i < n; ++i)
            if (set[i].id == id) return true;
        return false;
    };
    bool copied = false;
    const bool prev_wrote = stage_target_.id && holds(cur_.rts.data(), cur_.count, stage_target_.id);
    const bool next_writes = stage_target_.id && holds(rts, count, stage_target_.id);
    if (!latched_ && stages_done_ < stages_max_ && (prev_wrote || (next_writes && !stage_written_))) {
        if (gpu::Texture* t = resolve(stage_target_.id)) {
            char label[32];
            std::snprintf(label, sizeof label, "stage%02u", stages_done_);
            std::fprintf(stderr,
                         "[rt] d3d12-metal scene %s (draw pass %u, upscaled frame %llu): after %s%s%s (%llu draws, %llu "
                         "recorded); before %s\n",
                         label, draw_passes_, static_cast<unsigned long long>(upscaled_frames_ + 1),
                         short_name(cur_.first).c_str(), cur_.last != cur_.first ? " .. " : "",
                         cur_.last != cur_.first ? short_name(cur_.last).c_str() : "",
                         static_cast<unsigned long long>(cur_.calls), static_cast<unsigned long long>(cur_.recorded),
                         short_name(next).c_str());
            copied |= queue_readback(out, t, stage_target_, label, false);
            ++stages_done_;
            if (sentinel_ && next_writes && !stage_written_) {
                gpu::TargetView v;
                v.texture = t;
                v.mip = stage_target_.mip;
                v.layer = stage_target_.layer;
                out.clear_render_target(v, {4096.0f, 0.0f, 4096.0f, 1.0f});
                std::fprintf(stderr, "[rt] d3d12-metal scene %s: colour target cleared to the sentinel (4096, 0, 4096)\n", label);
            }
        }
    }
    if (next_writes) stage_written_ = true;
    for (const std::string& part : after_) {
        if (cur_.first.find(part) == std::string::npos && cur_.last.find(part) == std::string::npos) continue;
        for (std::uint32_t i = 0; i < cur_.count && afters_done_ < 96; ++i) {
            gpu::Texture* t = cur_.rts[i].id ? resolve(cur_.rts[i].id) : nullptr;
            if (!t) continue;
            char label[96];
            std::snprintf(label, sizeof label, "after%02u_%s_rt%u", afters_done_, part.substr(0, 40).c_str(), i);
            std::fprintf(stderr, "[rt] d3d12-metal scene %s (draw pass %u): %s (%llu draws), target %u %s\n", label,
                         draw_passes_, short_name(cur_.first).c_str(), static_cast<unsigned long long>(cur_.calls), i,
                         target_text(cur_.rts[i]).c_str());
            copied |= queue_readback(out, t, cur_.rts[i], label, false);
            ++afters_done_;
        }
        break;
    }
    return copied;
}

bool SceneProbe::draw(const Target* rts, std::uint32_t count, const Target& depth, const char* pipeline,
                      const char* kind, bool recorded, gpu::CommandList& out, const Resolve& resolve) {
    if (check_only_ && !check_armed_.load(std::memory_order_acquire)) return false;
    std::lock_guard lock(mutex_);
    const char* name = pipeline ? pipeline : "";
    bool copied = false;
    {
        bool same = cur_.count == std::min<std::uint32_t>(count, 8) && cur_.depth.id == depth.id && !cur_.first.empty();
        for (std::uint32_t i = 0; same && i < cur_.count; ++i) same = cur_.rts[i].id == rts[i].id;
        if (!same) {
            if (check_armed_.load(std::memory_order_relaxed) && !cur_.first.empty()) check_boundary(out, resolve, copied);
            if (logging_ && (stages_max_ || !after_.empty()) && !cur_.first.empty())
                copied = pass_boundary(rts, std::min<std::uint32_t>(count, 8), name, out, resolve);
            if (albedo_every_ && !latched_ && cur_.count >= 3 && cur_.rts[0].id && cur_.rts[1].id &&
                cur_.rts[0].format == 29 && render_size(cur_.rts[0]) && frame_ % albedo_every_ == 0) {
                albedo_copy(out, resolve);
                copied = true;
            }
            cur_ = Pass{};
            cur_.count = std::min<std::uint32_t>(count, 8);
            for (std::uint32_t i = 0; i < cur_.count; ++i) cur_.rts[i] = rts[i];
            cur_.depth = depth;
            cur_.first = name;
            ++draw_passes_;
            if ((!pixels_.empty() || check_dump_) && cur_.count >= 4 && cur_.rts[0].format == 29 &&
                render_size(cur_.rts[0])) {
                pixel_gbuffer_ = cur_.rts;
                pixel_gbuffer_count_ = cur_.count;
            }
        }
        bool pipeline_change = false;
        if (pixel_draws_ && same && cur_.last != name && pixel_frame_ != ~std::uint64_t(0))
            for (std::uint32_t i = 0; i < cur_.count && !pipeline_change; ++i)
                for (const Target& t : pixel_targets_) pipeline_change |= t.id == cur_.rts[i].id;
        if (!pixels_.empty() && logging_ && !pixel_done_ && (!same || pixel_after_dispatch_ || pipeline_change)) {
            std::string label = (same ? "draws in pass " : "draw pass ") + std::to_string(draw_passes_) + " [";
            for (std::uint32_t i = 0; i < cur_.count; ++i) label += (i ? " " : "") + target_text(cur_.rts[i]);
            pixel_snapshot(out, resolve, label + "] " + short_name(name));
            pixel_after_dispatch_ = false;
            copied = true;
        }
        cur_.last = name;
        ++cur_.calls;
        if (recorded) ++cur_.recorded;
    }
    if (logging_ && passes_.size() < max_passes_) {
        Pass* last = passes_.empty() ? nullptr : &passes_.back();
        const auto same = [&](const Pass& p) {
            if (p.dispatch || p.count != count || p.depth.id != depth.id) return false;
            for (std::uint32_t i = 0; i < count; ++i)
                if (p.rts[i].id != rts[i].id) return false;
            return true;
        };
        if (!last || !same(*last)) {
            Pass p;
            p.count = std::min<std::uint32_t>(count, 8);
            for (std::uint32_t i = 0; i < p.count; ++i) p.rts[i] = rts[i];
            p.depth = depth;
            p.first = name;
            p.kind = kind ? kind : "";
            passes_.push_back(std::move(p));
            last = &passes_.back();
        }
        last->last = name;
        ++last->calls;
        if (recorded) ++last->recorded;
        if (kind && last->kind.find(kind) == std::string::npos && last->kind.size() < 60)
            last->kind += std::string(last->kind.empty() ? "" : "+") + kind;
    }
    if (count == 1 && rts[0].id && rts[0].width == 1 && rts[0].height == 1 && std::strstr(name, "Exposure"))
        exposure_target_ = rts[0];
    if (latched_) return copied;
    std::uint32_t at_size = 0;
    for (std::uint32_t i = 0; i < count; ++i)
        if (rts[i].id && render_size(rts[i])) ++at_size;
    static const std::uint32_t gbuffer_format = [] {
        const char* v = std::getenv("GTA6RT_METAL_SCENE_GBUFFER_FORMAT");
        return v && *v ? std::uint32_t(std::strtoul(v, nullptr, 10)) : 0u;
    }();
    if (count >= 3 && at_size >= 3) {
        if (gbuffer_format && rts[0].format != gbuffer_format) return copied;
        // The G-buffer is the render-size target set with the most draws this frame (a clear or a full-screen pass
        // over the same or another set draws once).
        Mrt* m = nullptr;
        for (Mrt& c : mrts_)
            if (c.first == rts[0].id && c.count == count) m = &c;
        if (!m && mrts_.size() < 16) {
            mrts_.push_back({rts[0].id, count, 0});
            m = &mrts_.back();
        }
        if (m && ++m->calls > gbuffer_calls_) {
            gbuffer_calls_ = m->calls;
            gbuffer_count_ = std::min<std::uint32_t>(count, 8);
            for (std::uint32_t i = 0; i < gbuffer_count_; ++i) gbuffer_[i] = rts[i];
            if (gbuffer_by_ != name) gbuffer_by_ = name;
            if (depth.id && render_size(depth)) gbuffer_depth_ = depth;
        }
        return copied;
    }
    for (std::uint32_t i = 0; i < count; ++i)
        if (rts[i].id && render_size(rts[i]) && hdr_format(rts[i].format)) {
            hdr_ = rts[i];
            if (hdr_by_ != name) hdr_by_ = name;
        }
    if (!gbuffer_depth_.id && depth.id && render_size(depth)) gbuffer_depth_ = depth;
    return copied;
}

bool SceneProbe::queue_readback(gpu::CommandList& out, gpu::Texture* texture, const Target& t, const std::string& name,
                                bool exposure_only) {
    gpu::FormatInfo info;
    if (!texture || (!t.depth && (!context_.gpu().describe_format(t.format, info) || !info.block_bytes ||
                                  info.block_dim != 1))) {
        std::fprintf(stderr, "[rt] d3d12-metal scene: %s (%s) not read back: format not described\n", name.c_str(),
                     target_text(t).c_str());
        return false;
    }
    Readback r;
    r.name = name;
    r.target = t;
    r.texel = t.depth ? (t.format == 55 ? 2 : 4) : info.block_bytes;
    r.pitch = t.width * r.texel;
    r.frame = frame_;
    r.exposure_only = exposure_only;
    gpu::BufferDesc d;
    d.size = std::uint64_t(r.pitch) * t.height;
    d.memory = gpu::MemoryKind::shared;
    d.usage = gpu::usage::copy;
    d.label = "scene readback";
    r.buffer = context_.gpu().create_buffer(d);
    if (!r.buffer || !r.buffer->cpu_pointer()) return false;
    gpu::BufferTextureCopy k;
    k.buffer = r.buffer.get();
    k.row_pitch = r.pitch;
    k.texture = texture;
    k.mip = t.mip;
    k.layer = t.layer;
    k.width = t.width;
    k.height = t.height;
    k.depth_plane = t.depth;
    // Probe copies carry no title barrier: order them against the work around them (untracked placement heaps).
    gpu::Barrier fence;
    fence.type = gpu::BarrierType::uav;
    out.barrier({&fence, 1});
    out.copy_texture_to_buffer(k);
    out.barrier({&fence, 1});
    if (!exposure_only && !dump_dir_.empty()) {
        char file[96];
        std::snprintf(file, sizeof file, "/scene_%05llu_%s.png", static_cast<unsigned long long>(upscaled_frames_), name.c_str());
        r.path = dump_dir_ + file;
    }
    readbacks_.push_back(std::move(r));
    return true;
}

bool SceneProbe::dispatch(const char* pipeline, bool recorded, gpu::CommandList& out, const Resolve& resolve) {
    if (check_only_) {
        const char* n = pipeline ? pipeline : "";
        if (std::strncmp(n, "fspx/", 5) && std::strncmp(n, "gta6rt-upscale", 14)) return false;
        std::lock_guard lock(mutex_);
        if (latched_) return false;
        latched_ = true;
        if (++upscaled_frames_ == 1) first_latch_ = std::chrono::steady_clock::now();
        return false;
    }
    std::lock_guard lock(mutex_);
    const std::string name = pipeline ? pipeline : "";
    bool pixel_copied = false;
    if (!pixels_.empty() && logging_ && !pixel_done_) {
        pixel_snapshot(out, resolve, "dispatch " + short_name(name) + (recorded ? "" : " (skipped)"));
        pixel_after_dispatch_ = pixel_copied = true;
    }
    if (logging_ && passes_.size() < max_passes_) {
        if (passes_.empty() || !passes_.back().dispatch || passes_.back().first != name) {
            Pass p;
            p.dispatch = true;
            p.first = p.last = name;
            p.kind = "dispatch";
            passes_.push_back(std::move(p));
        }
        ++passes_.back().calls;
        if (recorded) ++passes_.back().recorded;
    }
    const bool upscaler = name.compare(0, 5, "fspx/") == 0 || name.find("GTA6RT_METAL_REFUSE_CS") != std::string::npos ||
                          name.compare(0, 14, "gta6rt-upscale") == 0;
    if (!upscaler || latched_) return pixel_copied;
    latched_ = true;
    if (++upscaled_frames_ == 1) first_latch_ = std::chrono::steady_clock::now();
    if (hdr_.id) stage_target_ = hdr_;
    if (upscaled_frames_ == 1 || upscaled_frames_ == 10 || upscaled_frames_ % 100 == 0)
        std::fprintf(stderr, "[rt] d3d12-metal scene latch %llu (frame %llu, at %s): colour %s by %s; G-buffer %u by %s\n",
                     static_cast<unsigned long long>(upscaled_frames_), static_cast<unsigned long long>(frame_),
                     short_name(name).c_str(), hdr_.id ? target_text(hdr_).c_str() : "none", short_name(hdr_by_).c_str(),
                     gbuffer_count_, short_name(gbuffer_by_).c_str());
    bool copied = false;
    static const bool ev_every = [] {
        const char* v = std::getenv("GTA6RT_METAL_SCENE_EXPOSURE_EVERY");
        return v && *v == '1';
    }();
    if (ev_every && exposure_target_.id)
        if (gpu::Texture* t = resolve(exposure_target_.id)) {
            char name[48];
            std::snprintf(name, sizeof name, "ev_at_latch_%llu", static_cast<unsigned long long>(upscaled_frames_));
            if (queue_readback(out, t, exposure_target_, name, false)) {
                readbacks_.back().path.clear();
                copied = true;
            }
        }
    gpu::Texture* colour = hdr_.id ? resolve(hdr_.id) : nullptr;
    if (present_mode_ && colour) {
        if (!copy_ || copy_->desc().format != hdr_.format || copy_->desc().width != hdr_.width ||
            copy_->desc().height != hdr_.height) {
            gpu::TextureDesc d;
            d.format = hdr_.format;
            d.width = hdr_.width;
            d.height = hdr_.height;
            d.usage = gpu::usage::shader_read | gpu::usage::copy;
            d.label = "scene colour (diagnostic present)";
            auto fresh = context_.gpu().create_texture(d);
            if (fresh) {
                static std::vector<std::unique_ptr<gpu::Texture>> kept;
                if (copy_) kept.push_back(std::move(copy_));
                copy_ = std::move(fresh);
            }
        }
        if (copy_) {
            gpu::TextureCopy k;
            k.src = colour;
            k.src_mip = hdr_.mip;
            k.src_layer = hdr_.layer;
            k.dst = copy_.get();
            k.width = hdr_.width;
            k.height = hdr_.height;
            out.copy_texture(k);
            copy_valid_ = true;
            copy_frame_ = frame_;
            copied = true;
        }
        const bool exposure_due = fixed_exposure_ <= 0 && (upscaled_frames_ % 30) == 1 &&
                                  std::none_of(readbacks_.begin(), readbacks_.end(), [](const Readback& r) { return r.exposure_only; });
        if (exposure_due && queue_readback(out, colour, hdr_, "exposure", true)) copied = true;
    }
    const std::uint64_t due = dump_first_ + dumps_done_ * dump_every_;
    if ((!dump_dir_.empty() || log_only_) && dumps_done_ < dump_count_ && upscaled_frames_ >= due) {
        ++dumps_done_;
        std::fprintf(stderr,
                     "[rt] d3d12-metal scene frame %llu (upscaled frame %llu): colour %s by %s; G-buffer %u targets by %s; "
                     "depth %s\n",
                     static_cast<unsigned long long>(frame_), static_cast<unsigned long long>(upscaled_frames_),
                     hdr_.id ? target_text(hdr_).c_str() : "none", short_name(hdr_by_).c_str(), gbuffer_count_,
                     short_name(gbuffer_by_).c_str(), gbuffer_depth_.id ? target_text(gbuffer_depth_).c_str() : "none");
        if (!dump_dir_.empty()) {
            if (colour) copied |= queue_readback(out, colour, hdr_, "colour", false);
            const bool main_set = check_dump_ && pixel_gbuffer_count_;
            const Target* set = main_set ? pixel_gbuffer_.data() : gbuffer_;
            for (std::uint32_t i = 0; i < (main_set ? pixel_gbuffer_count_ : gbuffer_count_); ++i)
                if (gpu::Texture* t = set[i].id ? resolve(set[i].id) : nullptr)
                    copied |= queue_readback(out, t, set[i], "gbuffer" + std::to_string(i), false);
            if (gpu::Texture* t = gbuffer_depth_.id ? resolve(gbuffer_depth_.id) : nullptr)
                copied |= queue_readback(out, t, gbuffer_depth_, "depth", false);
            if (gpu::Texture* t = exposure_target_.id ? resolve(exposure_target_.id) : nullptr)
                copied |= queue_readback(out, t, exposure_target_, "exposure1x1", false);
        }
    }
    return copied || pixel_copied;
}

void SceneProbe::write_readback(Readback& r) {
    const Target& t = r.target;
    const auto* src = static_cast<const std::uint8_t*>(r.buffer->cpu_pointer());
    const std::size_t n = std::size_t(t.width) * t.height;
    std::vector<float> px(n * 4, 0.0f);
    int channels = 0;
    std::uint64_t bad = 0;
    for (std::uint32_t y = 0; y < t.height; ++y)
        for (std::uint32_t x = 0; x < t.width; ++x) {
            float v[4] = {0, 0, 0, 0};
            const int c = decode_texel(t.format, src + std::size_t(y) * r.pitch + std::size_t(x) * r.texel, v);
            channels = std::max(channels, c);
            for (int i = 0; i < 4; ++i) {
                if (!std::isfinite(v[i])) ++bad, v[i] = 0;
                px[(std::size_t(y) * t.width + x) * 4 + i] = v[i];
            }
        }
    if (!channels) {
        std::fprintf(stderr, "[rt] d3d12-metal scene: %s (%s): format %u not decoded\n", r.name.c_str(),
                     target_text(t).c_str(), t.format);
        return;
    }
    double lum_log = 0, lum_sum = 0, lum_max = 0;
    std::uint64_t zero = 0, lit = 0;
    std::array<double, 4> lo{1e30, 1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30, -1e30}, sum{};
    for (std::size_t i = 0; i < n; ++i) {
        const float* v = &px[i * 4];
        for (int c = 0; c < channels; ++c) lo[c] = std::min(lo[c], double(v[c])), hi[c] = std::max(hi[c], double(v[c])), sum[c] += v[c];
        const double l = channels >= 3 ? 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2] : v[0];
        if (l <= 0 && (channels < 2 || (v[1] <= 0 && (channels < 3 || v[2] <= 0)))) ++zero;
        else ++lit;
        lum_sum += std::max(0.0, l);
        lum_max = std::max(lum_max, l);
        lum_log += std::log(1e-4 + std::max(0.0, l));
    }
    const double log_avg = std::exp(lum_log / double(n));
    if (r.exposure_only) {
        if (lit) exposure_ = float(std::clamp(0.43 / std::max(log_avg, 1e-6), 1e-4, 1e4));
        static std::atomic<int> told{0};
        if (told.fetch_add(1) < 6)
            std::fprintf(stderr, "[rt] d3d12-metal scene exposure: log-average luminance %.4g, %.1f%% of texels lit -> %.4g\n",
                         log_avg, 100.0 * double(lit) / double(n), exposure_);
        return;
    }
    std::string stats;
    char b[160];
    for (int c = 0; c < channels; ++c) {
        std::snprintf(b, sizeof b, "%s%c %.4g..%.4g mean %.4g", c ? ", " : "", "rgba"[c], lo[c], hi[c], sum[c] / double(n));
        stats += b;
    }
    std::vector<std::uint8_t> rgba(n * 4);
    const bool hdr = hdr_format(t.format);
    const double exposure = hdr ? std::clamp(0.43 / std::max(log_avg, 1e-6), 1e-4, 1e4) : 1.0;
    const double depth_max = t.depth || channels == 1 ? std::max(hi[0], 1e-30) : 1.0;
    for (std::size_t i = 0; i < n; ++i) {
        const float* v = &px[i * 4];
        std::uint8_t* d = &rgba[i * 4];
        d[3] = 255;
        if (t.depth) {
            const double g = v[0] > 0 ? std::clamp(1.0 + std::log10(double(v[0]) / depth_max) / 4.0, 0.0, 1.0) : 0.0;
            d[0] = d[1] = d[2] = std::uint8_t(g * 255 + 0.5);
            continue;
        }
        for (int c = 0; c < 3; ++c) {
            double x = c < channels ? v[c] : (channels == 1 ? v[0] : 0.0);
            if (hdr) {
                x = 1.0 - std::exp(-std::max(0.0, x) * exposure);
                x = x <= 0.0031308 ? x * 12.92 : 1.055 * std::pow(x, 1.0 / 2.4) - 0.055;
            } else if (lo[c < channels ? c : 0] < 0) {
                x = x * 0.5 + 0.5;
            }
            d[c] = std::uint8_t(std::clamp(x, 0.0, 1.0) * 255 + 0.5);
        }
    }
    if (hdr && n > 16) {
        std::vector<float> lum(n);
        std::uint64_t over1 = 0, over64 = 0, near_max = 0, block_zero = 0, block_n = 0;
        double block_sum = 0, rest_sum = 0;
        const std::uint32_t bx = t.width * 2 / 5, by0 = t.height * 7 / 30, by1 = t.height * 14 / 30;
        for (std::size_t i = 0; i < n; ++i) {
            const float* v = &px[i * 4];
            const double l = std::max(0.0, 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]);
            lum[i] = float(l);
            over1 += l > 1.0, over64 += l > 64.0, near_max += std::max({v[0], v[1], v[2]}) >= 60000.0f;
            const std::uint32_t x = std::uint32_t(i % t.width), y = std::uint32_t(i / t.width);
            if (x < bx && y >= by0 && y < by1) {
                ++block_n, block_sum += l;
                block_zero += l <= 0;
            } else {
                rest_sum += l;
            }
        }
        const auto pct = [&](double q) {
            const std::size_t k = std::min(n - 1, std::size_t(q * double(n)));
            std::nth_element(lum.begin(), lum.begin() + std::ptrdiff_t(k), lum.end());
            return double(lum[k]);
        };
        const double p50 = pct(0.5), p90 = pct(0.9), p99 = pct(0.99);
        std::fprintf(stderr,
                     "[rt] d3d12-metal scene %s luminance: p50 %.4g p90 %.4g p99 %.4g; > 1: %.1f%%, > 64: %.1f%%, a "
                     "channel >= 60000: %.2f%%; top-left block [0,%u)x[%u,%u) mean %.4g (%.1f%% zero), elsewhere mean %.4g\n",
                     r.name.c_str(), p50, p90, p99, 100.0 * double(over1) / double(n), 100.0 * double(over64) / double(n),
                     100.0 * double(near_max) / double(n), bx, by0, by1, block_n ? block_sum / double(block_n) : 0.0,
                     block_n ? 100.0 * double(block_zero) / double(block_n) : 0.0,
                     n > block_n ? rest_sum / double(n - block_n) : 0.0);
    } else if (n <= 16) {
        std::string texels;
        for (std::size_t i = 0; i < n; ++i) {
            std::snprintf(b, sizeof b, "%s(", i ? " " : "");
            texels += b;
            for (int c = 0; c < channels; ++c) {
                std::snprintf(b, sizeof b, "%s%.6g", c ? ", " : "", px[i * 4 + c]);
                texels += b;
            }
            texels += ")";
        }
        std::fprintf(stderr, "[rt] d3d12-metal scene %s texels: %s\n", r.name.c_str(), texels.c_str());
    }
    if (raw_ && r.path.size() > 4) {
        const std::string raw = r.path.substr(0, r.path.size() - 4) + ".raw";
        if (std::FILE* f = std::fopen(raw.c_str(), "wb")) {
            std::fwrite(src, 1, std::size_t(r.pitch) * t.height, f);
            std::fclose(f);
            std::fprintf(stderr, "[rt] d3d12-metal scene %s raw: DXGI %u %ux%u, %u bytes a texel, pitch %u -> %s\n",
                         r.name.c_str(), t.format, t.width, t.height, r.texel, r.pitch, raw.c_str());
        }
    }
    if (r.path.empty() && r.name.compare(0, 3, "ev_") == 0) return;
    bool written = false;
    if (std::FILE* f = std::fopen(r.path.c_str(), "wb")) {
        written = present_dump::write_png(f, VkExtent2D{t.width, t.height}, VK_FORMAT_R8G8B8A8_UNORM, false, rgba.data());
        std::fclose(f);
    }
    std::fprintf(stderr,
                 "[rt] d3d12-metal scene %s (%s): %.1f%% of texels non-zero, %llu not finite; %s%s%s; %s %s\n",
                 r.name.c_str(), target_text(t).c_str(), 100.0 * double(lit) / double(n),
                 static_cast<unsigned long long>(bad), stats.c_str(),
                 hdr ? "; luminance log-average " : "", hdr ? (std::to_string(log_avg) + ", max " + std::to_string(lum_max)).c_str() : "",
                 written ? "written to" : "NOT written to", r.path.c_str());
}

void SceneProbe::albedo_copy(gpu::CommandList& out, const Resolve& resolve) {
    if (albedo_frame_ != frame_) {
        if (albedo_frame_ != ~std::uint64_t(0)) return;  // the last sample is not read yet
        albedo_frame_ = frame_;
        albedo_upscaled_ = upscaled_frames_ + 1;
        albedo_passes_ = 0;
    }
    for (int i = 0; i < 2; ++i) {
        const Target& t = cur_.rts[i];
        gpu::Texture* texture = resolve(t.id);
        gpu::FormatInfo info;
        if (!texture || !context_.gpu().describe_format(t.format, info) || info.block_bytes != 4 || info.block_dim != 1)
            return;
        const std::uint64_t bytes = std::uint64_t(t.width) * t.height * 4;
        if (!albedo_buf_[i] || albedo_buf_[i]->size() < bytes) {
            gpu::BufferDesc d;
            d.size = bytes;
            d.memory = gpu::MemoryKind::shared;
            d.usage = gpu::usage::copy;
            d.label = "scene albedo readback";
            albedo_buf_[i] = context_.gpu().create_buffer(d);
            if (!albedo_buf_[i] || !albedo_buf_[i]->cpu_pointer()) return;
        }
        gpu::BufferTextureCopy k;
        k.buffer = albedo_buf_[i].get();
        k.row_pitch = t.width * 4;
        k.texture = texture;
        k.mip = t.mip;
        k.layer = t.layer;
        k.width = t.width;
        k.height = t.height;
        gpu::Barrier fence;
        fence.type = gpu::BarrierType::uav;
        out.barrier({&fence, 1});
        out.copy_texture_to_buffer(k);
        out.barrier({&fence, 1});
        albedo_target_[i] = t;
    }
    ++albedo_passes_;
}

void SceneProbe::albedo_report() {
    const Target& a = albedo_target_[0];
    const auto* alb = static_cast<const std::uint8_t*>(albedo_buf_[0]->cpu_pointer());
    const auto* nrm = static_cast<const std::uint8_t*>(albedo_buf_[1]->cpu_pointer());
    const std::size_t n = std::size_t(a.width) * a.height;
    std::uint64_t albedo = 0, geometry = 0, black = 0;
    const bool png = !albedo_dir_.empty() && albedo_reports_ % 6 == 0;
    std::vector<std::uint8_t> rgba(png ? n * 4 : 0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint8_t* p = alb + i * 4;
        const std::uint8_t* q = nrm + i * 4;
        const bool lit = p[0] | p[1] | p[2];
        const bool geo = q[0] | q[1] | q[2] | q[3];
        albedo += lit;
        geometry += geo;
        black += geo && !lit;
        if (png) {
            std::uint8_t* d = &rgba[i * 4];
            const bool hole = geo && !lit;
            d[0] = hole ? 255 : p[0], d[1] = hole ? 0 : p[1], d[2] = hole ? 255 : p[2], d[3] = 255;
        }
    }
    ++albedo_reports_;
    if (png) {
        char file[64];
        std::snprintf(file, sizeof file, "/albedo_%05llu.png", static_cast<unsigned long long>(albedo_upscaled_));
        if (std::FILE* f = std::fopen((albedo_dir_ + file).c_str(), "wb")) {
            present_dump::write_png(f, VkExtent2D{a.width, a.height}, VK_FORMAT_R8G8B8A8_UNORM, false, rgba.data());
            std::fclose(f);
        }
    }
    std::fprintf(stderr,
                 "[rt] d3d12-metal scene albedo: upscaled frame %llu (+%.1f s, %llu G-buffer passes): albedo non-zero "
                 "%.1f%%, geometry %.1f%%, geometry with black albedo %.1f%% of the frame (%.1f%% of geometry)\n",
                 static_cast<unsigned long long>(albedo_upscaled_),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - created_).count(),
                 static_cast<unsigned long long>(albedo_passes_), 100.0 * double(albedo) / double(n),
                 100.0 * double(geometry) / double(n), 100.0 * double(black) / double(n),
                 geometry ? 100.0 * double(black) / double(geometry) : 0.0);
}

namespace {
constexpr std::size_t kPixelEvents = 16384, kPixelSlot = 16;
}

void SceneProbe::pixel_snapshot(gpu::CommandList& out, const Resolve& resolve, const std::string& next) {
    if (pixel_frame_ == ~std::uint64_t(0)) {
        pixel_events_.clear();
        pixel_targets_.clear();
        if (pixel_tsharps_) {
            pixel_tsharp_draws_.clear();
            pixel_tsharp_count_ = pixel_tsharp_ordinal_ = 0;
        }
        if (stage_target_.id) pixel_targets_.push_back(stage_target_);
        for (std::uint32_t i = 0; i < pixel_gbuffer_count_; ++i)
            if (pixel_gbuffer_[i].id) pixel_targets_.push_back(pixel_gbuffer_[i]);
        if (pixel_targets_.empty()) return;
        const std::uint64_t bytes = kPixelEvents * pixel_targets_.size() * pixels_.size() * kPixelSlot;
        if (!pixel_buf_ || pixel_buf_->size() < bytes) {
            gpu::BufferDesc d;
            d.size = bytes;
            d.memory = gpu::MemoryKind::shared;
            d.usage = gpu::usage::copy;
            d.label = "scene pixel trace";
            pixel_buf_ = context_.gpu().create_buffer(d);
            if (!pixel_buf_ || !pixel_buf_->cpu_pointer()) {
                pixel_buf_.reset();
                pixel_done_ = true;
                return;
            }
        }
        std::memset(pixel_buf_->cpu_pointer(), 0xff, std::size_t(bytes));
        pixel_frame_ = frame_;
    }
    if (pixel_events_.size() >= kPixelEvents) return;
    const std::size_t e = pixel_events_.size();
    pixel_last_frame_ = frame_;
    pixel_events_.push_back("#" + std::to_string(e) + " f" + std::to_string(frame_) + " " + next +
                            (latched_ ? " (after the latch)" : ""));
    gpu::Barrier fence;
    fence.type = gpu::BarrierType::uav;
    out.barrier({&fence, 1});
    for (std::size_t t = 0; t < pixel_targets_.size(); ++t) {
        const Target& tg = pixel_targets_[t];
        gpu::Texture* texture = resolve(tg.id);
        gpu::FormatInfo info;
        if (!texture || !context_.gpu().describe_format(tg.format, info) || info.block_dim != 1 || !info.block_bytes ||
            info.block_bytes > kPixelSlot)
            continue;
        for (std::size_t p = 0; p < pixels_.size(); ++p) {
            gpu::BufferTextureCopy k;
            k.buffer = pixel_buf_.get();
            k.offset = ((e * pixel_targets_.size() + t) * pixels_.size() + p) * kPixelSlot;
            k.row_pitch = info.block_bytes;
            k.texture = texture;
            k.mip = tg.mip;
            k.layer = tg.layer;
            k.x = pixels_[p][0] >> tg.mip;
            k.y = pixels_[p][1] >> tg.mip;
            k.width = k.height = 1;
            out.copy_texture_to_buffer(k);
        }
    }
    out.barrier({&fence, 1});
}

bool SceneProbe::tsharps_wanted(const Target* rts, std::uint32_t count, std::int32_t left, std::int32_t top,
                                std::int32_t right, std::int32_t bottom, std::uint32_t& pixels) {
    if (!pixel_tsharps_ || pixels_.empty()) return false;
    std::lock_guard lock(mutex_);
    if (pixel_done_ || pixel_frame_ == ~std::uint64_t(0) || pixel_events_.empty() || !count || !rts[0].id ||
        rts[0].id != pixel_gbuffer_[0].id || pixel_tsharp_count_ >= 20000)
        return false;
    pixels = 0;
    for (std::size_t p = 0; p < pixels_.size(); ++p)
        if (std::int32_t(pixels_[p][0]) >= left && std::int32_t(pixels_[p][0]) < right &&
            std::int32_t(pixels_[p][1]) >= top && std::int32_t(pixels_[p][1]) < bottom)
            pixels |= 1u << p;
    return pixels != 0;
}

void SceneProbe::note_tsharp_draw(TsharpDraw&& draw) {
    std::lock_guard lock(mutex_);
    if (pixel_events_.empty()) return;
    const std::size_t e = pixel_events_.size() - 1;
    if (pixel_tsharp_draws_.size() <= e) pixel_tsharp_draws_.resize(e + 1);
    draw.ordinal = ++pixel_tsharp_ordinal_;
    ++pixel_tsharp_count_;
    pixel_tsharp_draws_[e].push_back(std::move(draw));
}

void SceneProbe::pixel_tsharp_report(std::size_t p, const std::map<std::size_t, std::string>& writers) {
    static const char* const stages[5] = {"vs", "ps", "cs", "as", "ms"};
    const auto& describe = context_.tsharp_describer();
    const unsigned x = pixels_[p][0], y = pixels_[p][1];
    const auto world = first_latch_;
    struct Group {
        const TsharpDraw* first = nullptr;
        std::size_t event = 0, count = 0;
        std::string what;
    };
    std::vector<Group> groups;
    std::map<std::string, std::size_t> seen;
    std::size_t draws = 0;
    const auto add = [&](std::size_t e, const std::string& what) {
        if (e >= pixel_tsharp_draws_.size()) return;
        for (const TsharpDraw& d : pixel_tsharp_draws_[e]) {
            if (!(d.pixels & (1u << p))) continue;
            ++draws;
            std::string sig = d.pipeline;
            for (const TsharpSlot& s : d.slots) {
                char b[96];
                std::snprintf(b, sizeof b, "|%u.%u:%d", s.stage, s.slot, int(s.have));
                sig += b;
                if (!s.have && s.va >= 0) {
                    std::snprintf(b, sizeof b, "@%lld", static_cast<long long>(s.va));
                    sig += b;
                }
                for (std::uint32_t w : s.words) {
                    std::snprintf(b, sizeof b, " %x", w);
                    sig += b;
                }
            }
            const auto it = seen.find(sig);
            if (it != seen.end()) {
                ++groups[it->second].count;
                continue;
            }
            seen.emplace(sig, groups.size());
            groups.push_back({&d, e, 1, what});
        }
    };
    std::string note;
    if (!writers.empty()) {
        for (const auto& [e, what] : writers) add(e, what);
        note = "draws after the event before each change of the pixel";
    } else {
        std::vector<std::pair<std::size_t, std::string>> tail;
        for (std::size_t e = pixel_tsharp_draws_.size(); e-- > 0 && tail.size() < 4;)
            if (!pixel_tsharp_draws_[e].empty()) tail.push_back({e, "no change seen"});
        for (auto it = tail.rbegin(); it != tail.rend(); ++it) add(it->first, it->second);
        note = "no traced target changed at the pixel: the last draws covering it";
    }
    std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u draw tsharps: %zu draws into the albedo target cover the pixel in the "
                         "traced frame (%zu distinct), %s; first upscaled frame is the world time\n",
                 x, y, draws, groups.size(), note.c_str());
    std::map<std::string, std::pair<std::string, std::string>> cache;
    for (std::size_t gi = 0; gi < groups.size() && gi < 24; ++gi) {
        const Group& g = groups[gi];
        const TsharpDraw& d = *g.first;
        std::size_t listed = 0;
        for (const TsharpSlot& s : d.slots) listed += s.have;
        std::fprintf(stderr,
                     "[rt] d3d12-metal scene pixel %u,%u draw %s: draw #%llu in event #%zu (%s)%s, %zu T#s (%zu resolved), %s, "
                     "%zu such draw(s)\n",
                     x, y, d.pipeline.c_str(), static_cast<unsigned long long>(d.ordinal), g.event, g.what.c_str(),
                     d.recorded ? "" : " not recorded", d.slots.size(), listed,
                     d.from_table ? "whole bound table by user data (which entries the shader uses is not known)"
                                  : "the shader's own lookup sites (draw-index layout)",
                     g.count);
        std::size_t lines = 0;
        for (const TsharpSlot& s : d.slots) {
            if (lines++ >= 64) break;
            std::string heap = "-", state, from, tail;
            char head[160], words[96] = "unreadable";
            SceneProbe::TsharpSlot again;
            const SceneProbe::TsharpSlot* use = &s;
            if (!s.have && s.reread) {
                const SceneProbe::TsharpReread r = s.reread();
                char f[200];
                tail = " (read at report)";
                if (s.va >= 0) std::snprintf(f, sizeof f, " reads 0x%llx (address known at encode)", static_cast<unsigned long long>(s.va));
                else if (r.address)
                    std::snprintf(f, sizeof f, " reads 0x%llx (cb base lo %08x hi %08x + off %x + imm %llx, evaluated at report)",
                                  static_cast<unsigned long long>(r.at), r.lo, r.hi, r.off, static_cast<unsigned long long>(r.imm));
                else
                    std::snprintf(f, sizeof f, " address not evaluable at report (%s)",
                                  r.failed == 1 ? "lo program" : r.failed == 2 ? "hi program" : r.failed == 3 ? "off program" : "negative address");
                from = f;
                if (r.have) {
                    again = s;
                    again.have = true;
                    again.words = r.words;
                    again.va = r.at;
                    use = &again;
                    from += r.written ? ", a GPU command of the layer wrote the range" : ", no layer GPU write seen there";
                } else if (r.address) {
                    from += !r.mapped ? ", no layer buffer maps the address (not readable)"
                            : !r.cpu  ? ", the buffer is not CPU-visible"
                                      : ", read failed";
                }
            }
            if (use->have) {
                std::snprintf(words, sizeof words, "%08x %08x %08x %08x %08x %08x %08x %08x", use->words[0], use->words[1],
                              use->words[2], use->words[3], use->words[4], use->words[5], use->words[6], use->words[7]);
                char ck[128];
                std::snprintf(ck, sizeof ck, "%s %lld", words, static_cast<long long>(use->va));
                auto it = cache.find(ck);
                if (it == cache.end())
                    it = cache.emplace(ck, describe ? describe(use->words.data(), use->va, world)
                                                    : std::pair<std::string, std::string>("-", "no describer")).first;
                heap = it->second.first;
                state = it->second.second;
            } else if (!tail.empty()) {
                state = "T# words not readable at report";
            } else {
                state = s.cb_data ? "not read at encode: its address goes through constant-buffer data, or the bytes were "
                                    "written by a GPU command"
                                  : "not readable at encode";
            }
            if (s.table != ~0u)
                std::snprintf(head, sizeof head, "t%u user[%u] %s", s.slot, s.table, heap.c_str());
            else
                std::snprintf(head, sizeof head, "t%u %s slot %u%s %s", s.slot, stages[s.stage < 5 ? s.stage : 0], s.slot,
                              s.cb_data ? " (cb data)" : "", heap.c_str());
            std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u draw %s: %s%s T# %s -> %s%s\n", x, y, d.pipeline.c_str(),
                         head, from.c_str(), words, state.c_str(), tail.c_str());
        }
        if (d.slots.size() > 64)
            std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u draw %s: %zu more T#s not listed\n", x, y,
                         d.pipeline.c_str(), d.slots.size() - 64);
    }
    if (groups.size() > 24)
        std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u draw tsharps: %zu more distinct draws not listed\n", x, y,
                     groups.size() - 24);
}

void SceneProbe::pixel_report() {
    const auto* base = static_cast<const std::uint8_t*>(pixel_buf_->cpu_pointer());
    const std::size_t nt = pixel_targets_.size(), np = pixels_.size(), ne = pixel_events_.size();
    std::string targets;
    for (std::size_t t = 0; t < nt; ++t)
        targets += (t ? ", " : "") + std::string(t == 0 && pixel_targets_[0].id == stage_target_.id ? "colour " : "g") +
                   std::to_string(t) + " " + target_text(pixel_targets_[t]);
    std::fprintf(stderr, "[rt] d3d12-metal scene pixels: %zu events (dispatches and draw passes) in frame %llu; targets %s\n",
                 ne, static_cast<unsigned long long>(pixel_frame_), targets.c_str());
    const auto slot = [&](std::size_t e, std::size_t t, std::size_t p) {
        return base + ((e * nt + t) * np + p) * kPixelSlot;
    };
    const auto copied = [](const std::uint8_t* s) {
        for (std::size_t i = 0; i < kPixelSlot; ++i)
            if (s[i] != 0xff) return true;
        return false;
    };
    const auto text = [&](std::size_t t, const std::uint8_t* s) {
        float v[4] = {0, 0, 0, 0};
        const int c = decode_texel(pixel_targets_[t].format, s, v);
        std::string out = "(";
        char b[32];
        for (int i = 0; i < c; ++i) {
            std::snprintf(b, sizeof b, "%s%.4g", i ? ", " : "", v[i]);
            out += b;
        }
        if (!c) {
            std::snprintf(b, sizeof b, "0x%02x%02x%02x%02x", s[3], s[2], s[1], s[0]);
            out += b;
        }
        return out + ")";
    };
    std::size_t lines = 0;
    for (std::size_t p = 0; p < np; ++p)
        for (std::size_t t = 0; t < nt; ++t) {
            const std::uint8_t* last = nullptr;
            std::size_t changes = 0, last_e = 0;
            for (std::size_t e = 0; e < ne; ++e) {
                const std::uint8_t* s = slot(e, t, p);
                if (!copied(s)) continue;
                if (!last) {
                    std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u t%zu: %s before %s\n", pixels_[p][0],
                                 pixels_[p][1], t, text(t, s).c_str(), pixel_events_[e].c_str());
                } else if (std::memcmp(last, s, kPixelSlot) && lines < 4000) {
                    ++lines, ++changes;
                    std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u t%zu: %s -> %s by %s\n", pixels_[p][0],
                                 pixels_[p][1], t, text(t, last).c_str(), text(t, s).c_str(),
                                 (pixel_events_[last_e] + (e - 1 > last_e ? " .. " + pixel_events_[e - 1] : "")).c_str());
                }
                last = s;
                last_e = e;
            }
            if (last)
                std::fprintf(stderr, "[rt] d3d12-metal scene pixel %u,%u t%zu: %zu changes, last %s\n", pixels_[p][0],
                             pixels_[p][1], t, changes, text(t, last).c_str());
        }
    if (!pixel_tsharps_) return;
    for (std::size_t p = 0; p < np; ++p) {
        std::map<std::size_t, std::string> writers;
        for (std::size_t t = 0; t < nt; ++t) {
            if (t == 0 && pixel_targets_[0].id == stage_target_.id) continue;
            const std::uint8_t* last = nullptr;
            std::size_t last_e = 0;
            for (std::size_t e = 0; e < ne; ++e) {
                const std::uint8_t* s = slot(e, t, p);
                if (!copied(s)) continue;
                if (last && std::memcmp(last, s, kPixelSlot)) {
                    std::string& w = writers[last_e];
                    w += (w.empty() ? "" : ", ") + std::string(pixel_targets_[t].id == pixel_gbuffer_[0].id ? "albedo g" : "g") +
                         std::to_string(t) + " " + text(t, last) + " -> " + text(t, s);
                }
                last = s;
                last_e = e;
            }
        }
        pixel_tsharp_report(p, writers);
    }
}

void SceneProbe::finish_readbacks(bool all) {
    for (auto it = readbacks_.begin(); it != readbacks_.end();) {
        if (!all && frame_ < it->frame + 2) {
            ++it;
            continue;
        }
        write_readback(*it);
        it = readbacks_.erase(it);
    }
}

void SceneProbe::check_boundary(gpu::CommandList& out, const Resolve& resolve, bool& copied) {
    if (cur_.count < 4 || !cur_.rts[0].id || !render_size(cur_.rts[0])) return;
    ++check_passes_;
    CheckSet* set = nullptr;
    for (CheckSet& s : check_sets_)
        if (s.rt0 == cur_.rts[0].id) set = &s;
    if (!set) {
        if (check_sets_.size() >= 4) return;
        check_sets_.push_back({});
        set = &check_sets_.back();
        set->rt0 = cur_.rts[0].id;
        set->first = cur_.first;
    }
    set->calls += cur_.calls;
    ++set->passes;
    set->biggest = std::max(set->biggest, cur_.calls);
    set->last = cur_.last;
    check_best_calls_ = std::max(check_best_calls_, set->calls);
    if (set->reads.empty()) {
        for (std::uint32_t i = 0; i < cur_.count; ++i) {
            gpu::Texture* t = cur_.rts[i].id && render_size(cur_.rts[i]) ? resolve(cur_.rts[i].id) : nullptr;
            if (!t || !queue_readback(out, t, cur_.rts[i], "rt" + std::to_string(i), false)) continue;
            set->reads.push_back(std::move(readbacks_.back()));
            readbacks_.pop_back();
        }
        copied |= !set->reads.empty();
        return;
    }
    gpu::Barrier fence;
    fence.type = gpu::BarrierType::uav;
    out.barrier({&fence, 1});
    for (const Readback& r : set->reads) {
        const std::uint32_t i = std::uint32_t(std::strtoul(r.name.c_str() + 2, nullptr, 10));
        gpu::Texture* t = i < cur_.count && cur_.rts[i].id == r.target.id ? resolve(r.target.id) : nullptr;
        if (!t) continue;
        gpu::BufferTextureCopy k;
        k.buffer = r.buffer.get();
        k.row_pitch = r.pitch;
        k.texture = t;
        k.mip = r.target.mip;
        k.layer = r.target.layer;
        k.width = r.target.width;
        k.height = r.target.height;
        out.copy_texture_to_buffer(k);
        copied = true;
    }
    out.barrier({&fence, 1});
}

// A replay on a queue's worker may hold a raw pointer to a check buffer (CheckCopy::dst, a recorded readback copy) until
// its submission is encoded; end_frame runs on the present thread, so a released buffer waits for the queues' marks.
void SceneProbe::retire(std::unique_ptr<gpu::Buffer> buffer) {
    if (!buffer) return;
    graveyard_.emplace_back(context_.submitted(), std::move(buffer));
    collect_graveyard();
}

void SceneProbe::collect_graveyard() {
    std::erase_if(graveyard_, [&](auto& e) { return context_.reached(e.first); });
}

void SceneProbe::retire_check_sets() {
    for (CheckSet& s : check_sets_)
        for (Readback& r : s.reads) retire(std::move(r.buffer));
    check_sets_.clear();
}

bool SceneProbe::check_args_slot(const char* pipeline, bool mesh, bool has_count, std::uint32_t max_count,
                                 gpu::Buffer*& buffer, std::uint64_t& offset) {
    constexpr std::size_t kSlots = 8192;
    std::lock_guard lock(mutex_);
    if (!check_armed_.load(std::memory_order_relaxed) || check_arg_notes_.size() >= kSlots) return false;
    if (!check_args_) {
        gpu::BufferDesc d;
        d.size = kSlots * 32;
        d.memory = gpu::MemoryKind::shared;
        d.usage = gpu::usage::copy;
        d.label = "G-buffer check indirect arguments";
        check_args_ = context_.gpu().create_buffer(d);
        if (!check_args_ || !check_args_->cpu_pointer()) {
            check_args_.reset();
            return false;
        }
        std::memset(check_args_->cpu_pointer(), 0xff, kSlots * 32);
    }
    buffer = check_args_.get();
    offset = std::uint64_t(check_arg_notes_.size()) * 32;
    const ResourceId gset = cur_.count >= 4 && render_size(cur_.rts[0]) ? cur_.rts[0].id : 0;
    check_arg_notes_.push_back({pipeline ? pipeline : "?", mesh, has_count, max_count, gset});
    return true;
}

// Per pipeline family (the name up to its first '~' or ','): indirect draws of the check frame, how many had nothing
// to draw (count word 0, or a first record of 0 groups / 0 vertices / 0 instances) and the groups their first records
// name; the families with most draws first.
void SceneProbe::check_args_report(ResourceId gbuffer) {
    if (!check_args_ || check_arg_notes_.empty()) {
        std::fprintf(stderr, "[rt] d3d12-metal G-buffer check: no indirect draw in the check frame\n");
        return;
    }
    struct Family {
        std::uint64_t draws = 0, empty = 0, uncopied = 0, groups = 0;
    };
    std::map<std::string, Family> families;
    Family all, mesh, gmesh;
    const auto* w = static_cast<const std::uint32_t*>(check_args_->cpu_pointer());
    for (std::size_t i = 0; i < check_arg_notes_.size(); ++i) {
        const ArgNote& n = check_arg_notes_[i];
        const std::uint32_t* r = w + i * 8;
        std::string fam = n.name.substr(0, n.name.find_first_of("~,"));
        Family& f = families[fam];
        const bool uncopied = r[0] == 0xffffffffu && r[1] == 0xffffffffu;
        const std::uint32_t count = n.count ? std::min(r[4], std::max(n.max_count, 1u)) : 1u;
        const std::uint64_t work = n.mesh ? std::uint64_t(r[0]) * r[1] * r[2] : std::uint64_t(r[0]) * r[1];
        const bool empty = !uncopied && (count == 0 || work == 0);
        for (Family* x : {&f, &all, n.mesh ? &mesh : nullptr, n.mesh && gbuffer && n.gset == gbuffer ? &gmesh : nullptr}) {
            if (!x) continue;
            ++x->draws;
            x->uncopied += uncopied;
            x->empty += empty;
            if (!uncopied && count && n.mesh) x->groups += std::min<std::uint64_t>(work, 1u << 24);
        }
    }
    std::vector<std::pair<std::string, Family>> rows(families.begin(), families.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.draws > b.second.draws; });
    std::string text;
    char b[256];
    for (std::size_t i = 0; i < rows.size() && i < 8; ++i) {
        std::snprintf(b, sizeof b, "%s%s %llu draws, %llu empty, %llu groups", i ? "; " : "", short_name(rows[i].first).c_str(),
                      static_cast<unsigned long long>(rows[i].second.draws),
                      static_cast<unsigned long long>(rows[i].second.empty),
                      static_cast<unsigned long long>(rows[i].second.groups));
        text += b;
    }
    std::fprintf(stderr,
                 "[rt] d3d12-metal G-buffer check: indirect draws of the check frame %llu (%llu empty, %llu not copied); "
                 "mesh %llu (%llu empty, %llu groups in their first records); G-buffer mesh draws %llu (%llu empty, %llu "
                 "groups) || %s\n",
                 static_cast<unsigned long long>(all.draws), static_cast<unsigned long long>(all.empty),
                 static_cast<unsigned long long>(all.uncopied), static_cast<unsigned long long>(mesh.draws),
                 static_cast<unsigned long long>(mesh.empty), static_cast<unsigned long long>(mesh.groups),
                 static_cast<unsigned long long>(gmesh.draws), static_cast<unsigned long long>(gmesh.empty),
                 static_cast<unsigned long long>(gmesh.groups), text.c_str());
}

void SceneProbe::check_report() {
    const double world_s = check_after_s_;
    const CheckSet* best = nullptr;
    for (const CheckSet& s : check_sets_)
        if (!s.reads.empty() && (!best || s.calls > best->calls)) best = &s;
    check_args_report(best ? best->rt0 : 0);
    retire(std::move(check_args_));
    check_arg_notes_.clear();
    if (!best) {
        std::fprintf(stderr, "[rt] d3d12-metal G-buffer check (world+%.0f s, upscaled frame %llu): no render-size pass of "
                             "4+ targets in %llu frames: UNKNOWN\n",
                     world_s, static_cast<unsigned long long>(check_upscaled_),
                     static_cast<unsigned long long>(check_skipped_ + 1));
        retire_check_sets();
        return;
    }
    static const double min_pct = [] {
        const char* v = std::getenv("GTA6RT_METAL_GBUFFER_CHECK_MIN");
        return v && *v ? std::strtod(v, nullptr) : 50.0;
    }();
    std::string text;
    double rt0 = 0, material5 = 0;
    for (const Readback& r : best->reads) {
        const Target& t = r.target;
        const auto* src = static_cast<const std::uint8_t*>(r.buffer->cpu_pointer());
        std::uint64_t any = 0, m5 = 0, n = 0;
        for (std::uint32_t y = 0; y < t.height; ++y)
            for (std::uint32_t x = 0; x < t.width; ++x, ++n) {
                const std::uint8_t* p = src + std::size_t(y) * r.pitch + std::size_t(x) * r.texel;
                float v[4] = {0, 0, 0, 0};
                const int c = decode_texel(t.format, p, v);
                any += (c > 0 && v[0] != 0) || (c > 1 && v[1] != 0) || (c > 2 && v[2] != 0) || (c > 3 && v[3] != 0);
                m5 += r.texel == 4 && p[3] == 5;
            }
        const double pct = n ? 100.0 * double(any) / double(n) : 0;
        if (r.name == "rt0") rt0 = pct, material5 = n ? 100.0 * double(m5) / double(n) : 0;
        char b[96];
        std::snprintf(b, sizeof b, "%s%s f%u %.1f%%", text.empty() ? "" : ", ", r.name.c_str(), t.format, pct);
        text += b;
    }
    std::fprintf(stderr,
                 "[rt] d3d12-metal G-buffer check (world+%.0f s, upscaled frame %llu): G-buffer %s%s%s (%llu draws in "
                 "%llu passes, biggest %llu; %zu target sets, %llu passes of 4+ render-size targets): texels written "
                 "after its last pass %s; RT0 alpha 5/255 (material 5) %.1f%%: %s\n",
                 world_s, static_cast<unsigned long long>(check_upscaled_), short_name(best->first).c_str(),
                 best->last != best->first ? " .. " : "", best->last != best->first ? short_name(best->last).c_str() : "",
                 static_cast<unsigned long long>(best->calls), static_cast<unsigned long long>(best->passes),
                 static_cast<unsigned long long>(best->biggest), check_sets_.size(),
                 static_cast<unsigned long long>(check_passes_), text.c_str(), material5,
                 best->calls < 500 ? "NO MAIN PASS" : rt0 < min_pct ? "BROKEN" : "ok");
    if (check_dump_ && !dump_dir_.empty())
        for (CheckSet& s : check_sets_) {
            if (&s != best) continue;
            for (Readback& r : s.reads) {
                char file[64];
                std::snprintf(file, sizeof file, "/check_%05llu_%s.png", static_cast<unsigned long long>(check_upscaled_),
                              r.name.c_str());
                r.path = dump_dir_ + file;
                r.name = "check_" + r.name;
                write_readback(r);
            }
        }
    retire_check_sets();
}

void SceneProbe::end_frame() {
    std::lock_guard lock(mutex_);
    collect_graveyard();
    if (check_armed_.load(std::memory_order_relaxed) && !check_best_calls_ && check_skipped_ < 30) {
        ++check_skipped_;
        ++check_upscaled_;
        check_passes_ = 0;
        retire_check_sets();
        retire(std::move(check_args_));
        check_arg_notes_.clear();
    } else if (check_armed_.load(std::memory_order_relaxed)) {
        check_armed_.store(false, std::memory_order_release);
        check_started_ = true;
        check_frame_ = frame_;
        if (check_dump_ && !dumps_done_) dump_first_ = upscaled_frames_ + 1;
    } else if (check_started_ && !check_done_ && frame_ >= check_frame_ + 3) {
        check_done_ = true;
        check_report();
    } else if (!check_started_ && check_after_s_ > 0 && upscaled_frames_ &&
               std::chrono::steady_clock::now() - first_latch_ >= std::chrono::duration<double>(check_after_s_)) {
        check_upscaled_ = upscaled_frames_ + 1;
        check_armed_.store(true, std::memory_order_release);
    }
    if (logging_ && latched_ && !passes_.empty()) {
        std::fprintf(stderr, "[rt] d3d12-metal scene frame %llu (upscaled frame %llu): %zu passes\n",
                     static_cast<unsigned long long>(frame_), static_cast<unsigned long long>(upscaled_frames_),
                     passes_.size());
        for (std::size_t i = 0; i < passes_.size(); ++i) {
            const Pass& p = passes_[i];
            std::string targets;
            for (std::uint32_t k = 0; k < p.count; ++k)
                targets += (k ? " | " : "") + (p.rts[k].id ? target_text(p.rts[k]) : std::string("-"));
            if (p.depth.id) targets += (targets.empty() ? "D " : " ; D ") + target_text(p.depth);
            std::fprintf(stderr, "[rt] d3d12-metal scene pass %zu: %s x%llu (recorded %llu) [%s]: %s%s%s\n", i,
                         p.kind.c_str(), static_cast<unsigned long long>(p.calls),
                         static_cast<unsigned long long>(p.recorded), targets.c_str(), short_name(p.first).c_str(),
                         p.last != p.first ? " .. " : "", p.last != p.first ? short_name(p.last).c_str() : "");
        }
    }
    passes_.clear();
    ++frame_;
    finish_readbacks(false);
    if (albedo_frame_ != ~std::uint64_t(0) && frame_ >= albedo_frame_ + 3) {
        if (albedo_passes_) albedo_report();
        albedo_frame_ = ~std::uint64_t(0);
    }
    if (!pixel_done_ && pixel_frame_ != ~std::uint64_t(0) && !logging_ && frame_ >= pixel_last_frame_ + 3) {
        pixel_report();
        pixel_done_ = true;
    }
    const std::uint64_t due = dump_first_ + dumps_done_ * dump_every_;
    logging_ = (!dump_dir_.empty() || log_only_) && dumps_done_ < dump_count_ && upscaled_frames_ + 1 >= due;
    latched_ = false;
    stages_done_ = afters_done_ = draw_passes_ = 0;
    stage_written_ = false;
    cur_ = Pass{};
    hdr_ = {};
    hdr_by_.clear();
    gbuffer_count_ = 0;
    gbuffer_calls_ = 0;
    mrts_.clear();
    gbuffer_by_.clear();
    gbuffer_depth_ = {};
}

gpu::Texture* SceneProbe::present_source(float& exposure) {
    std::lock_guard lock(mutex_);
    if (!present_mode_ || !copy_valid_ || !copy_ || frame_ > copy_frame_ + 30) return nullptr;
    exposure = fixed_exposure_ > 0 ? fixed_exposure_ : exposure_;
    return copy_.get();
}


std::unique_ptr<GpuDebug> GpuDebug::create(MetalContext& context) {
    const char* v = std::getenv("GTA6RT_METAL_GPU_DEBUG");
    if (!v || !*v || *v == '0') return nullptr;
    gpu::Device& device = context.gpu();
    auto out = std::make_unique<GpuDebug>();
    out->context_ = &context;
    gpu::BufferDesc d;
    d.size = 64 * 1024;
    d.memory = gpu::MemoryKind::shared;
    d.usage = gpu::usage::unordered_access | gpu::usage::shader_read;
    d.label = "gta6rt gpu debug counters";
    out->buffer_ = device.create_buffer(d);
    if (!out->buffer_ || !out->buffer_->cpu_pointer()) {
        std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_GPU_DEBUG: the counter buffer could not be made\n");
        return nullptr;
    }
    std::memset(out->buffer_->cpu_pointer(), 0, d.size);
    if (!gta6rt::metal::set_debug_buffer(&device, out->buffer_.get())) {
        std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_GPU_DEBUG: not a Metal device\n");
        return nullptr;
    }
    std::fprintf(stderr, "[rt] d3d12-metal: GPU debug counters at Metal buffer index 30 (indirect pre-pass, debug "
                         "shader variants)\n");
    return out;
}

std::string GpuDebug::take_report() {
    auto* w = static_cast<volatile std::uint32_t*>(buffer_->cpu_pointer());
    static std::uint32_t c[2048];
    for (int i = 0; i < 2048; ++i) c[i] = w[i];
    for (int i = 0; i < 2048; ++i) w[i] = 0;
    std::string out;
    char t[256];
    for (int k = 0; k < 2; ++k) {
        const std::uint32_t* b = c + k * 16;
        if (!b[5]) continue;
        std::snprintf(t, sizeof t,
                      "%sindirect %s: calls %u (with a count %u: counts summed %u, zero %u), records %u (within the "
                      "count %u, with groups %u, past the limits %u), groups %u",
                      out.empty() ? "" : "; ", k ? "dispatch" : "mesh", b[5], b[6], b[7], b[8], b[0], b[1], b[2], b[3],
                      b[4]);
        out += t;
        const std::uint32_t* s = c + 32 + k * 32;
        for (std::uint32_t i = 0; i < std::min<std::uint32_t>(b[9], 8); ++i) {
            std::snprintf(t, sizeof t, "%s%ux%ux%u@%u", i ? " " : " [records ", s[i * 4], s[i * 4 + 1], s[i * 4 + 2],
                          s[i * 4 + 3]);
            out += t;
        }
        if (b[9]) out += "]";
        const std::uint32_t* n = c + 96 + k * 8;
        for (std::uint32_t i = 0; i < std::min<std::uint32_t>(b[10], 8); ++i) {
            std::snprintf(t, sizeof t, "%s%u", i ? " " : " [counts ", n[i]);
            out += t;
        }
        if (b[10]) out += "]";
    }
    if (c[128] || c[133]) {
        std::snprintf(t, sizeof t,
                      "%smesh (debug variants): groups %u, with primitives %u, primitives %u (culled by the shader %u), "
                      "vertices %u",
                      out.empty() ? "" : "; ", c[128], c[129], c[130], c[132], c[131]);
        out += t;
        for (std::uint32_t i = 0; i < std::min<std::uint32_t>(c[133], 16); ++i) {
            const std::uint32_t* s = c + 256 + i * 16;
            std::snprintf(t, sizeof t, "%sgroup %u (%u v, %u p) prim %u:", i ? " | " : " [", s[0], s[1], s[2], s[3]);
            out += t;
            for (int v = 0; v < 3; ++v) {
                float f[4];
                std::memcpy(f, s + 4 + v * 4, sizeof f);
                std::snprintf(t, sizeof t, " (%.4g %.4g %.4g %.4g -> %.3f %.3f %.4f)", f[0], f[1], f[2], f[3],
                              f[3] ? f[0] / f[3] : 0.f, f[3] ? f[1] / f[3] : 0.f, f[3] ? f[2] / f[3] : 0.f);
                out += t;
            }
        }
        if (c[133]) out += "]";
    }
    if (c[160]) {
        std::snprintf(t, sizeof t, "%spixel (debug variants): invocations %u, discards %u, returns %u",
                      out.empty() ? "" : "; ", c[160], c[161], c[162]);
        out += t;
    }
    {
        std::lock_guard lock(mutex_);
        const auto* a = slot_kinds_[0];
        const auto* w = slot_kinds_[1];
        if (a[0] + a[1] + a[2] + a[3]) {
            std::snprintf(t, sizeof t,
                          "%sheader V# slots (user data 9 + 0x80) at record time: arena %llu valid, %llu null V#, %llu "
                          "zero, %llu unread; title heap %llu / %llu / %llu / %llu",
                          out.empty() ? "" : "; ", (unsigned long long)a[0], (unsigned long long)a[1],
                          (unsigned long long)a[2], (unsigned long long)a[3], (unsigned long long)w[0],
                          (unsigned long long)w[1], (unsigned long long)w[2], (unsigned long long)w[3]);
            out += t;
        }
        std::memset(slot_kinds_, 0, sizeof slot_kinds_);
    }
    for (std::uint32_t slot = 0; slot < std::min<std::uint32_t>(c[134], 4); ++slot) {
        const std::uint32_t* r = c + 1024 + slot * 256;
        std::snprintf(t, sizeof t, "\n    registers at the output-count message, group %u of %u, m0 0x%x (%u vertices, %u "
                                   "primitives); heap base 0x%llx; user data", r[192], r[193], r[194], r[194] & 4095,
                      (r[194] >> 12) & 4095, static_cast<unsigned long long>((std::uint64_t(r[229]) << 32) | r[228]));
        out += t;
        for (int k = 0; k < 32; ++k) {
            std::snprintf(t, sizeof t, " %x", r[196 + k]);
            out += t;
        }
        out += "\n    s:";
        for (int k = 0; k < 128; ++k)
            if (r[k]) {
                std::snprintf(t, sizeof t, " s%d=%x", k, r[k]);
                out += t;
            }
        out += "\n    v (lane 0):";
        for (int k = 0; k < 64; ++k)
            if (r[128 + k]) {
                std::snprintf(t, sizeof t, " v%d=%x", k, r[128 + k]);
                out += t;
            }
        for (int k = 0; k < 32; ++k)
            if (r[196 + k] >= 0x10000) {
                std::snprintf(t, sizeof t, "\n    user data %d = 0x%x: ", k, r[196 + k]);
                out += t + describe_va(r[196 + k]);
            }
        static const int at[4] = {32, 36, 44, 48};
        for (int q = 0; q < 4; ++q) {
            const std::uint64_t base = (std::uint64_t(r[at[q] + 1] & 0xffff) << 32) | r[at[q]];
            if (!base || !r[at[q] + 2]) continue;
            std::snprintf(t, sizeof t, "\n    the GPU reads at the base of s[%d:%d] (0x%llx):", at[q], at[q] + 3,
                          static_cast<unsigned long long>(base));
            out += t;
            for (int k = 0; k < 4; ++k) {
                std::snprintf(t, sizeof t, " %08x", r[232 + q * 4 + k]);
                out += t;
            }
        }
        if (r[196 + 8] >= 0x10000) {
            const std::uint64_t slot = std::uint64_t(r[196 + 8] & ~3u) + 0x600;
            std::snprintf(t, sizeof t, "\n    user data 8 + 0x600 (the V# of s[36:39]): ");
            out += t + describe_va(slot);
            std::uint64_t title = 0;
            if (context_->console_source(slot, title) && texture_memory_readable(std::uintptr_t(title), 16)) {
                std::uint32_t w[4];
                std::memcpy(w, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(title)), sizeof w);
                std::snprintf(t, sizeof t, "\n      the title wrote it at 0x%llx: %08x %08x %08x %08x",
                              static_cast<unsigned long long>(title), w[0], w[1], w[2], w[3]);
                out += t;
            }
        }
        if (r[196 + 9] >= 0x10000) {
            const std::uint64_t slot = std::uint64_t(r[196 + 9] & ~3u) + 128;
            std::snprintf(t, sizeof t, "\n    user data 9 + 0x80 (the V# of s[32:35], the draw header): ");
            out += t + describe_va(slot);
            {
                std::lock_guard lock(mutex_);
                const auto it = snapshots_.find(slot);
                if (it != snapshots_.end()) {
                    const Snapshot& s = it->second;
                    const double ago = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s.at).count();
                    std::snprintf(t, sizeof t, "\n      when replay recorded the draw (%.0f ms ago): arena %08x %08x %08x %08x, title ",
                                  ago, s.arena[0], s.arena[1], s.arena[2], s.arena[3]);
                    out += t;
                    if (s.title_read) {
                        std::snprintf(t, sizeof t, "%08x %08x %08x %08x", s.title[0], s.title[1], s.title[2], s.title[3]);
                        out += t;
                    } else {
                        out += "unread";
                    }
                } else {
                    out += "\n      no record-time copy of this slot";
                }
            }
            std::uint64_t title = 0;
            if (context_->console_source(slot, title) && texture_memory_readable(std::uintptr_t(title), 16)) {
                std::uint32_t w[4];
                std::memcpy(w, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(title)), sizeof w);
                gfx10::BufferWords bw{w[0], w[1], w[2], w[3]};
                gfx10::Buffer b{};
                const bool v = gfx10::decode(bw, b);
                const std::uint64_t base = std::uint64_t(std::int64_t(b.address << 16) >> 16);
                std::snprintf(t, sizeof t, "\n      the title wrote it at 0x%llx: %08x %08x %08x %08x%s base 0x%llx stride %u records %u: ",
                              static_cast<unsigned long long>(title), w[0], w[1], w[2], w[3], v ? " (a V#)" : " (not a V#)",
                              static_cast<unsigned long long>(base), b.stride, b.num_records);
                out += t + describe_va(base);
                std::uint64_t target = 0, bytes = 0;
                if (context_->view_source(title, target, bytes)) {
                    std::snprintf(t, sizeof t, "\n      Create*View wrote it with no records for title 0x%llx (%llu bytes): ",
                                  static_cast<unsigned long long>(target), static_cast<unsigned long long>(bytes));
                    out += t + describe_va(target);
                } else if (v && base && !b.num_records && context_->view_source(b.address, target, bytes)) {
                    std::snprintf(t, sizeof t, "\n      a copy of a view Create*View wrote with no records (tagged) for title 0x%llx (%llu bytes)",
                                  static_cast<unsigned long long>(target), static_cast<unsigned long long>(bytes));
                    out += t;
                }
            }
        }
        for (int k = 0; k + 3 < 128; k += 4) {
            gfx10::BufferWords bw{r[k], r[k + 1], r[k + 2], r[k + 3]};
            gfx10::Buffer b{};
            if (!gfx10::decode(bw, b) || !b.address || !b.num_records) continue;
            const std::uint64_t base = std::uint64_t(std::int64_t(b.address << 16) >> 16);
            std::snprintf(t, sizeof t, "\n    V# s[%d:%d]: base 0x%llx stride %u records %u: ", k, k + 3,
                          static_cast<unsigned long long>(base), b.stride, b.num_records);
            out += t + describe_va(base);
        }
    }
    out += pixel_dumps(w);
    return out;
}

// Pixel register dumps of the exposure worker's debug variants (build/expo-x86_64/tools/pix_dump.py): word 3000 + k
// counts dumps of shader k, its slots at 4096 + 1024 k + 512 s.
std::string GpuDebug::pixel_dumps(volatile std::uint32_t* w) {
    std::string out;
    char t[256];
    const auto f = [](std::uint32_t u) {
        float x;
        std::memcpy(&x, &u, 4);
        return x;
    };
    for (std::uint32_t k = 0; k < 8; ++k) {
        const std::uint32_t taken = w[3000 + k];
        if (!taken) continue;
        for (std::uint32_t s = 0; s < std::min<std::uint32_t>(taken, 2); ++s) {
            std::uint32_t r[512];
            for (int i = 0; i < 512; ++i) r[i] = w[4096 + 1024 * k + 512 * s + i];
            if (r[300] != (0xE0000000u | k)) continue;
            std::snprintf(t, sizeof t, "\n    pixel dump shader %u slot %u (%u taken): frag (%.1f, %.1f) colour0 (%g %g %g %g) colour1 "
                                       "(%g %g %g %g / 0x%x)\n      s:", k, s, taken, f(r[290]), f(r[291]), f(r[292]), f(r[293]),
                          f(r[294]), f(r[295]), f(r[296]), f(r[297]), f(r[298]), f(r[299]), r[297]);
            out += t;
            for (int i = 0; i < 128; ++i)
                if (r[i]) {
                    std::snprintf(t, sizeof t, " s%d=%x(%g)", i, r[i], f(r[i]));
                    out += t;
                }
            out += "\n      v:";
            for (int i = 0; i < 128; ++i)
                if (r[128 + i]) {
                    std::snprintf(t, sizeof t, " v%d=%g", i, f(r[128 + i]));
                    out += t;
                }
            out += "\n      user:";
            for (int i = 0; i < 32; ++i)
                if (r[256 + i]) {
                    std::snprintf(t, sizeof t, " %d=%x", i, r[256 + i]);
                    out += t;
                }
            for (int p = 0; p < 16; ++p) {
                const std::uint32_t* q = r + 304 + 12 * p;
                if (304 + 12 * p + 12 > 512) break;
                bool any = false;
                for (int i = 0; i < 12; ++i) any |= q[i] != 0;
                if (!any) continue;
                std::snprintf(t, sizeof t, "\n      probe %d: %08x %08x %08x %08x |", p, q[0], q[1], q[2], q[3]);
                out += t;
                for (int i = 4; i < 12; ++i) {
                    std::snprintf(t, sizeof t, " %g(%x)", f(q[i]), q[i]);
                    out += t;
                }
            }
        }
        w[3000 + k] = 0;
        for (int i = 0; i < 1024; ++i) w[4096 + 1024 * k + i] = 0;
    }
    return out;
}

void GpuDebug::note_table_slot(std::uint32_t table, std::uint32_t offset) {
    const std::uint64_t slot = std::uint64_t(table & ~3u) + offset;
    if (slot < 0x10000) return;
    Snapshot s;
    s.at = std::chrono::steady_clock::now();
    std::uint64_t n = 16, off = 0;
    gpu::Buffer* b = nullptr;
    const bool arena_read = context_->buffer_at(slot, n, b, off) && b && b->cpu_pointer() && n >= 16;
    if (arena_read) std::memcpy(s.arena, static_cast<const std::uint8_t*>(b->cpu_pointer()) + off, 16);
    std::uint64_t title = 0;
    s.title_read = context_->console_source(slot, title) && texture_memory_readable(std::uintptr_t(title), 16);
    if (s.title_read) std::memcpy(s.title, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(title)), 16);
    const auto kind = [](const std::uint32_t* w, bool read) {
        if (!read) return 3;
        if (!w[0] && !w[1] && !w[2] && !w[3]) return 2;
        return (w[0] || (w[1] & 0xffff)) && w[2] ? 0 : 1;
    };
    static std::atomic<int> printed{0};
    if (s.title_read && printed.load(std::memory_order_relaxed) < 48) {
        const std::uint64_t base = s.title[0] | (std::uint64_t(s.title[1] & 0xffff) << 32);
        const bool valid = (s.title[0] || (s.title[1] & 0xffff)) && s.title[2];
        static std::mutex seen_mutex;
        static std::uint64_t seen[64];
        static int seen_count = 0;
        bool fresh = true;
        {
            std::lock_guard seen_lock(seen_mutex);
            for (int i = 0; i < seen_count; ++i) fresh = fresh && seen[i] != base;
            if (fresh && seen_count < 64) seen[seen_count++] = base;
        }
        if (fresh && printed.fetch_add(1, std::memory_order_relaxed) < 48) {
            std::fprintf(stderr,
                         "[rt] d3d12-metal gpu-debug: header slot 0x%llx at record time: title 0x%llx holds %08x %08x %08x "
                         "%08x (%s), arena %08x %08x %08x %08x\n",
                         static_cast<unsigned long long>(slot), static_cast<unsigned long long>(title), s.title[0], s.title[1],
                         s.title[2], s.title[3], valid ? "records" : base ? "no records, tagged base" : "null",
                         s.arena[0], s.arena[1], s.arena[2], s.arena[3]);
            std::uint64_t target = 0, bytes = 0;
            if (base && !s.title[2]) context_->view_source(base, target, bytes);
            if (valid) std::fprintf(stderr, "    base: %s\n", describe_va(base).c_str());
        }
    }
    std::lock_guard lock(mutex_);
    ++slot_kinds_[0][kind(s.arena, arena_read)];
    ++slot_kinds_[1][kind(s.title, s.title_read)];
    if (snapshots_.size() >= 65536) snapshots_.clear();
    snapshots_[slot] = s;
}

std::string GpuDebug::describe_va(std::uint64_t va) const {
    std::string out;
    char t[192];
    std::uint64_t n = 32;
    gpu::Buffer* b = nullptr;
    std::uint64_t off = 0;
    const auto words = [&](const std::uint8_t* p) {
        std::uint32_t w[8];
        std::memcpy(w, p, sizeof w);
        for (int i = 0; i < 8; ++i) {
            std::snprintf(t, sizeof t, " %08x", w[i]);
            out += t;
        }
    };
    if (context_->buffer_at(va, n, b, off) && b) {
        std::snprintf(t, sizeof t, "replay finds %s (+0x%llx, %llu bytes on)", b == context_->arena_buffer() ? "the arena" : "a buffer",
                      static_cast<unsigned long long>(off), static_cast<unsigned long long>(n));
        out += t;
        if (b->cpu_pointer() && n >= 32) {
            out += ", CPU view:";
            words(static_cast<const std::uint8_t*>(b->cpu_pointer()) + off);
        }
    } else {
        out += "replay finds nothing";
    }
    std::uint64_t lo = 0, hi = 0, shader = 0, room = 0;
    if (title_va_aliases().title_memory(va, lo, hi)) {
        std::snprintf(t, sizeof t, "; title memory [0x%llx, 0x%llx)", static_cast<unsigned long long>(lo),
                      static_cast<unsigned long long>(hi));
        out += t;
        if (hi - va >= 32 && texture_memory_readable(std::uintptr_t(va), 32)) {
            out += ", title bytes:";
            words(reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(va)));
        }
    }
    if (title_va_aliases().range_of(va, shader, room)) {
        std::snprintf(t, sizeof t, "; alias -> shader VA 0x%llx (%llu bytes)", static_cast<unsigned long long>(shader),
                      static_cast<unsigned long long>(room));
        out += t;
    }
    std::uint64_t source = 0, source_room = 0;
    if (title_va_aliases().source_of_vsharp(va, source, source_room)) {
        std::snprintf(t, sizeof t, "; as a shader VA it is title 0x%llx (%llu bytes on)", static_cast<unsigned long long>(source),
                      static_cast<unsigned long long>(source_room));
        out += t;
        if (source_room >= 32 && texture_memory_readable(std::uintptr_t(source), 32)) {
            out += ", bytes there:";
            words(reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(source)));
        }
    }
    return out;
}

}  // namespace leonida
