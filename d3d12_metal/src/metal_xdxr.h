// XDXR BVH4 acceleration-structure builds on Metal, behind GTA6RT_METAL_RAYTRACING=1 (off: every build, copy and
// postbuild is dropped as before). The builder is d3d12_vulkan's (src/xdxr_build.h, xdxr_build.comp): the same
// SPIR-V through the port's spirv-cross recipe (tools/xdxr_msl.py -> src/xdxr_build_msl.inc), the same steps, push
// constants and barriers, recorded on a gta6rt::gpu command list. Every address it gets is a GPU address (heap_base +
// the VA shaders reach the memory by), so the records are the console node format exactly where the translated
// image_bvh_intersect_ray finds them. metal_xdxr_replay.h feeds it the recorded D3D12 commands.
#pragma once

#include <gta6rt_metal/gpu.h>

#include "xdxr_build.h"
#include "../../shims_core/src/xbox_bvh_hooks.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace leonida {

inline constexpr char kXdxrBuildMsl[] =
#include "xdxr_build_msl.inc"
    ;

namespace metal_xdxr {

inline bool enabled() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_RAYTRACING");
        return v && v[0] == '1' && !v[1];
    }();
    return on;
}

// Where a BLAS destination's room comes from (DeviceState::xdxr_fit).
enum FitSource : unsigned { fit_rehydrate, fit_header, fit_prefix, fit_prebuild, fit_larger, fit_unknown, kFitSources };
inline constexpr const char* kFitSourceNames[kFitSources] = {"rehydrate header", "dehydrated header", "stream prefix",
                                                             "prebuild answer", "larger prebuild answer", "unknown"};

// GTA6RT_METAL_RT_FIT: 0 = the r23 checks only; unset/1 = a BLAS in the title's memory is built only when its room is
// known and holds the layout, or a prebuild answer of its kind sized it; lenient = also an unknown room; census = 1 and
// a line per build (first 64, then refusals at powers of two).
// GTA6RT_METAL_RT_REHYDRATE (on with the fit unless 0): a rehydrate element whose dehydrated stream is readable is
// rehydrated on the CPU at record time, in the console's layout and size (src/xdxr_rehydrate.h), instead of a GPU
// build of the layer's larger layout.
inline bool cpu_rehydrate() {
    static const bool on = [] {
        const char* v = std::getenv("GTA6RT_METAL_RT_REHYDRATE");
        return !(v && v[0] == '0');
    }();
    return on;
}

inline int fit_mode() {
    static const int mode = [] {
        const char* v = std::getenv("GTA6RT_METAL_RT_FIT");
        if (!v || !*v || !std::strcmp(v, "1")) return 1;
        if (!std::strcmp(v, "0")) return 0;
        if (!std::strcmp(v, "lenient")) return 2;
        if (!std::strcmp(v, "census")) return 3;
        return 1;
    }();
    return mode;
}

struct Stats {
    std::atomic<std::uint64_t> blas{0}, tlas{0}, updates{0}, elements{0}, result_bytes{0}, scratch_bytes{0};
    std::atomic<std::uint64_t> copies{0}, copy_bytes{0}, postbuilds{0}, dispatches{0}, tables{0};
    std::atomic<std::uint64_t> resolved{0}, refused_resolve{0}, refused_replay{0};
    std::atomic<std::uint64_t> rehydrates{0}, rehydrates_refused{0}, rehydrate_layout_bytes{0}, rehydrate_title_bytes{0};
    std::atomic<std::uint64_t> prebuild_answers{0}, sized_by_prebuild{0}, not_sized_by_prebuild{0};
    std::atomic<std::uint64_t> unsized_refused{0}, unsized_refused_bytes{0};
    // GTA6RT_METAL_RT_FIT (on unless 0): BLAS builds into the title's memory by where their room is known from.
    std::atomic<std::uint64_t> fit_built[kFitSources]{}, fit_refused[kFitSources]{}, fit_refused_bytes{0};
    std::atomic<std::uint64_t> fit_room_bytes{0}, fit_layout_bytes{0}, fit_hole_updates{0}, fit_hole_copies{0};
    std::atomic<std::uint64_t> origin[3]{};
    std::atomic<std::uint64_t> cpu_rehydrated{0}, cpu_rehydrated_bytes{0}, cpu_rehydrate_failed{0}, cpu_rehydrate_ns{0};
    std::atomic<const char*> cpu_rehydrate_why{nullptr};
    std::atomic<std::uint64_t> cpu_rehydrate_decode[5]{};  // as given, 16-bit snorm, half, sint16; none fit
    std::atomic<const char*> last_refusal{nullptr};
    std::atomic<std::int64_t> next_ns{0};
};

inline Stats& stats() {
    static Stats s;
    return s;
}

inline void refused_replay(const char* why) {
    stats().refused_replay.fetch_add(1, std::memory_order_relaxed);
    stats().last_refusal.store(why, std::memory_order_relaxed);
}

inline std::size_t built_blas_count();

// One line at the first event and then at most every 10 s while there are events.
inline void summary() {
    Stats& s = stats();
    const std::int64_t now =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    std::int64_t due = s.next_ns.load(std::memory_order_relaxed);
    if (now < due || !s.next_ns.compare_exchange_strong(due, now + 10'000'000'000ll)) return;
    const auto n = [](const std::atomic<std::uint64_t>& v) {
        return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
    };
    const char* why = s.last_refusal.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[rt] d3d12-metal: raytracing: builds %llu BLAS + %llu TLAS (%llu updates), %llu elements, %.1f MiB "
                 "results, %.1f MiB scratch; copies %llu (%.1f MiB room), postbuilds %llu, %llu dispatches, %llu "
                 "title tables; resolved %llu; refused %llu at record (no GPU copy), %llu at replay%s%s%s; "
                 "rehydrates %llu, %llu refused as larger than the title's destination (%.1f MiB layout vs %.1f MiB "
                 "given); prebuild answers %llu, builds of an answered size %llu, of a smaller one %llu, larger than any "
                 "answer %llu (%.1f MiB, not built)\n",
                 n(s.blas), n(s.tlas), n(s.updates), n(s.elements), double(n(s.result_bytes)) / 1048576.0,
                 double(n(s.scratch_bytes)) / 1048576.0, n(s.copies), double(n(s.copy_bytes)) / 1048576.0,
                 n(s.postbuilds), n(s.dispatches), n(s.tables), n(s.resolved), n(s.refused_resolve),
                 n(s.refused_replay), why ? " (last: " : "", why ? why : "", why ? ")" : "", n(s.rehydrates),
                 n(s.rehydrates_refused), double(n(s.rehydrate_layout_bytes)) / 1048576.0,
                 double(n(s.rehydrate_title_bytes)) / 1048576.0, n(s.prebuild_answers), n(s.sized_by_prebuild),
                 n(s.not_sized_by_prebuild), n(s.unsized_refused), double(n(s.unsized_refused_bytes)) / 1048576.0);
    if (!fit_mode()) return;
    char by[640];
    int at = 0;
    for (unsigned f = 0; f < kFitSources && at < int(sizeof by) - 96; ++f)
        if (n(s.fit_built[f]) || n(s.fit_refused[f]))
            at += std::snprintf(by + at, sizeof by - std::size_t(at), "%s%s %llu built / %llu refused", at ? ", " : "",
                                kFitSourceNames[f], n(s.fit_built[f]), n(s.fit_refused[f]));
    const char* rwhy = s.cpu_rehydrate_why.load(std::memory_order_relaxed);
    std::fprintf(stderr,
                 "[rt] d3d12-metal: raytracing fit: CPU rehydrates %llu (%.1f MiB, %.1f ms), %llu not done%s%s%s; "
                 "vertices decoded as given %llu, as snorm16 %llu, half %llu, sint16 %llu, none matched %llu\n",
                 n(s.cpu_rehydrated), double(n(s.cpu_rehydrated_bytes)) / 1048576.0,
                 double(n(s.cpu_rehydrate_ns)) / 1e6, n(s.cpu_rehydrate_failed), rwhy ? " (last: " : "",
                 rwhy ? rwhy : "", rwhy ? ")" : "", n(s.cpu_rehydrate_decode[0]), n(s.cpu_rehydrate_decode[1]),
                 n(s.cpu_rehydrate_decode[2]), n(s.cpu_rehydrate_decode[3]), n(s.cpu_rehydrate_decode[4]));
    const auto& c = rt::xbox_bvh::census();
    std::fprintf(stderr,
                 "[rt] d3d12-metal: raytracing fit: title-memory BLAS by room source: %s; refused %.1f MiB of layout "
                 "(rooms %.1f MiB of %.1f MiB layout where known); updates refused on an unbuilt structure %llu, "
                 "copies from one %llu; origin list %llu, batched %llu, rehydrate %llu; shim batched %llu calls %llu "
                 "elements, rehydrate %llu calls %llu elements (%llu with geometry, %llu source-only, %llu in place, "
                 "%llu without scratch); TLAS-reachable title BLASes %zu\n",
                 at ? by : "none", double(n(s.fit_refused_bytes)) / 1048576.0, double(n(s.fit_room_bytes)) / 1048576.0,
                 double(n(s.fit_layout_bytes)) / 1048576.0, n(s.fit_hole_updates), n(s.fit_hole_copies),
                 n(s.origin[0]), n(s.origin[1]), n(s.origin[2]), n(c.batched_calls), n(c.batched_elements),
                 n(c.rehydrate_calls), n(c.rehydrate_elements), n(c.rehydrate_geometry), n(c.rehydrate_source_only),
                 n(c.rehydrate_in_place), n(c.rehydrate_skipped), built_blas_count());
}

// Title ranges a TLAS instance must not reach: rehydrate destinations left unbuilt (dehydrated or stale bytes).
class UnbuiltRanges {
public:
    void add(std::uint64_t start, std::uint64_t bytes) {
        if (!bytes || start > UINT64_MAX - bytes) return;
        std::lock_guard lock(mutex_);
        if (ranges_.size() >= (1u << 16)) return;
        ranges_[start] = start + bytes;
        count_.store(ranges_.size(), std::memory_order_release);
    }
    bool contains(std::uint64_t va) const {
        if (!count_.load(std::memory_order_acquire)) return false;
        std::lock_guard lock(mutex_);
        auto it = ranges_.upper_bound(va);
        if (it == ranges_.begin()) return false;
        --it;
        return va < it->second;
    }
    void built(std::uint64_t start) {
        if (!count_.load(std::memory_order_acquire)) return;
        std::lock_guard lock(mutex_);
        ranges_.erase(start);
        count_.store(ranges_.size(), std::memory_order_release);
    }
    // `in`, sorted and disjoint {title VA, end, shader VA}, with every unbuilt range cut out.
    template <class Mapping>
    void subtract(std::vector<Mapping>& in) const {
        if (!count_.load(std::memory_order_acquire) || in.empty()) return;
        std::vector<std::pair<std::uint64_t, std::uint64_t>> holes;
        {
            std::lock_guard lock(mutex_);
            holes.reserve(ranges_.size());
            std::uint64_t at = 0;
            for (const auto& [lo, hi] : ranges_) {
                if (!holes.empty() && lo < holes.back().second) {
                    holes.back().second = std::max(holes.back().second, hi);
                    continue;
                }
                holes.emplace_back(std::max(lo, at), hi);
                at = hi;
            }
        }
        std::vector<Mapping> out;
        out.reserve(in.size() + holes.size());
        auto h = holes.begin();
        for (const Mapping& m : in) {
            std::uint64_t at = m.title_va;
            while (h != holes.end() && h->second <= at) ++h;
            for (auto k = h; k != holes.end() && k->first < m.end; ++k) {
                if (k->first > at) out.push_back({at, k->first, m.shader_va + (at - m.title_va)});
                at = std::max(at, k->second);
                if (at >= m.end) break;
            }
            if (at < m.end) out.push_back({at, m.end, m.shader_va + (at - m.title_va)});
        }
        in.swap(out);
    }

private:
    mutable std::mutex mutex_;
    std::map<std::uint64_t, std::uint64_t> ranges_;
    std::atomic<std::size_t> count_{0};
};

inline UnbuiltRanges& unbuilt() {
    static UnbuiltRanges u;
    return u;
}

// GTA6RT_METAL_RT_FIT: the BLASes in the title's memory this layer wrote (built, rehydrated or copied), by title VA,
// with the VA shaders reach each by. A TLAS translates through these alone, so an instance naming anything else there
// (a refused build, a dehydrated stream, stale bytes) gets no BLAS.
class BuiltBlases {
public:
    void add(std::uint64_t title, std::uint64_t shader) {
        std::lock_guard lock(mutex_);
        if (map_.size() < (1u << 20)) map_[title] = shader;
    }
    void remove(std::uint64_t title) {
        std::lock_guard lock(mutex_);
        map_.erase(title);
    }
    bool contains(std::uint64_t title) const {
        std::lock_guard lock(mutex_);
        return map_.count(title) != 0;
    }
    template <class Mapping>
    void mappings(std::vector<Mapping>& out) const {
        std::lock_guard lock(mutex_);
        out.clear();
        out.reserve(map_.size());
        std::uint64_t at = 0;
        for (const auto& [title, shader] : map_) {
            if (title < at) continue;
            out.push_back({title, title + 64, shader});
            at = title + 64;
        }
    }
    std::size_t size() const {
        std::lock_guard lock(mutex_);
        return map_.size();
    }

private:
    mutable std::mutex mutex_;
    std::map<std::uint64_t, std::uint64_t> map_;
};

inline BuiltBlases& built_blases() {
    static BuiltBlases b;
    return b;
}
inline std::size_t built_blas_count() { return built_blases().size(); }

// Result sizes the prebuild answers gave (either entry point), by kind: a build whose layout size the title was
// never told sized its destination some other way.
class PrebuildLedger {
public:
    static std::uint64_t key(std::uint32_t size, bool tlas, bool box16) {
        return std::uint64_t(size) | (std::uint64_t(tlas) << 32) | (std::uint64_t(box16) << 33);
    }
    void answered(std::uint32_t size, bool tlas, bool box16) {
        std::lock_guard lock(mutex_);
        if (sizes_.size() < (1u << 20)) sizes_[key(size, tlas, box16)]++;
    }
    // 0 when this exact size was answered for the kind, else the smallest larger answer of the kind (UINT64_MAX: none).
    std::uint64_t check(std::uint32_t size, bool tlas, bool box16) const {
        std::lock_guard lock(mutex_);
        const auto it = sizes_.lower_bound(key(size, tlas, box16));
        if (it != sizes_.end() && it->first == key(size, tlas, box16)) return 0;
        if (it != sizes_.end() && (it->first >> 32) == (key(size, tlas, box16) >> 32)) return it->first & 0xffffffffu;
        return UINT64_MAX;
    }

private:
    mutable std::mutex mutex_;
    std::map<std::uint64_t, std::uint64_t> sizes_;
};

inline PrebuildLedger& prebuilds() {
    static PrebuildLedger p;
    return p;
}

}  // namespace metal_xdxr

// XdxrBuilder (xdxr_build.h) on gta6rt::gpu. `root` is the translated-shader contract (a 144-byte push block); the
// kernel's push constants are its first 104 bytes, user data s0..s25. A dispatch rebinds this pipeline and user data,
// so the caller rebinds its own before its next dispatch.
class MetalXdxrBuilder {
public:
    MetalXdxrBuilder(gta6rt::gpu::Device& device, const gta6rt::gpu::RootLayout* root) {
        namespace gpu = gta6rt::gpu;
        const auto t0 = std::chrono::steady_clock::now();
        gpu::MslOptions options;
        options.language_major = 3;
        options.language_minor = 1;
        options.label = "xdxr_build";
        library_ = device.create_library_msl(kXdxrBuildMsl, options, &error_);
        if (!library_) return;
        gpu::ComputePipelineDesc desc;
        desc.cs = {library_.get(), "main0"};
        desc.root = root;
        desc.mode = gpu::CompileMode::eager;
        desc.label = "xdxr_build";
        pipeline_ = device.create_compute_pipeline(desc);
        if (!pipeline_ || pipeline_->wait() != gpu::Status::ok || pipeline_->status() != gpu::Status::ok) {
            error_ = pipeline_ ? pipeline_->error() : "no pipeline";
            pipeline_.reset();
            return;
        }
        if (pipeline_->threads()[0] != 64 || !pipeline_->reflection().mismatches.empty()) {
            error_ = pipeline_->reflection().mismatches.empty() ? "threadgroup size is not 64"
                                                                : pipeline_->reflection().mismatches.front();
            pipeline_.reset();
            return;
        }
        seconds_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        loaded_ = true;
    }
    MetalXdxrBuilder(const MetalXdxrBuilder&) = delete;
    MetalXdxrBuilder& operator=(const MetalXdxrBuilder&) = delete;

    bool loaded() const { return loaded_; }
    const std::string& error() const { return error_; }
    double seconds() const { return seconds_; }
    std::uint64_t dispatches() const { return dispatches_; }

    bool record_blas(gta6rt::gpu::CommandList& cb, const XdxrLayout& layout,
                     const std::vector<XdxrTriangles>& geometries, std::uint64_t dst, std::uint64_t scratch,
                     std::uint64_t update_from = 0, bool pair = false) {
        if (!loaded_ || layout.tlas || !layout.size || !dst || !scratch) return false;
        std::uint64_t total = 0;
        for (const auto& geo : geometries) {
            total += geo.triangle_count;
            if (total > layout.elements) return false;
        }
        if (total != layout.elements) return false;
        Push p = base(layout, dst, scratch);
        if (pair && !update_from) p.flags |= flag_pair;
        if (update_from) refit_begin(cb, layout, p, update_from); else begin(cb, layout, p);
        std::uint32_t first = 0;
        for (std::size_t g = 0; g < geometries.size(); ++g) {
            const auto& geo = geometries[g];
            if (!geo.triangle_count) continue;
            Push t = p;
            t.mode = mode_triangles;
            t.count = geo.triangle_count;
            t.first = first;
            t.src0 = split(geo.vertices);
            t.src1 = split(geo.indices);
            t.src2 = split(geo.transform);
            t.arg0 = geo.vertex_stride;
            t.arg1 = geo.xy_only ? 1u : 0u;
            t.arg2 = geo.index_type;
            t.geometry = std::uint32_t(g) << 8 | (geo.flags & 0xffu);
            dispatch(cb, t, t.count);
            first += geo.triangle_count;
        }
        if (update_from) refit_finish(cb, layout, p); else finish(cb, layout, p);
        return true;
    }

    bool record_tlas(gta6rt::gpu::CommandList& cb, const XdxrLayout& layout, std::uint64_t instances,
                     std::uint64_t dst, std::uint64_t scratch, std::uint64_t bias = 0, std::uint64_t update_from = 0,
                     const XdxrBlasTable* blases = nullptr) {
        if (!loaded_ || !layout.tlas || !layout.size || !dst || !scratch || (layout.elements && !instances))
            return false;
        Push p = base(layout, dst, scratch);
        p.bias = split(bias);
        if (update_from) refit_begin(cb, layout, p, update_from); else begin(cb, layout, p);
        if (layout.elements) {
            Push t = p;
            t.mode = mode_instances;
            t.count = layout.elements;
            t.src0 = split(instances);
            if (blases && blases->translate) {
                t.flags |= flag_translate;
                t.src1 = split(blases->count ? blases->address : 0);
                t.arg1 = blases->address ? blases->count : 0;
                t.src2 = split(blases->bound);
            }
            dispatch(cb, t, t.count);
        }
        if (update_from) refit_finish(cb, layout, p); else finish(cb, layout, p);
        return true;
    }

    bool record_copy(gta6rt::gpu::CommandList& cb, std::uint64_t src, std::uint64_t dst, std::uint64_t max_bytes) {
        if (!loaded_ || !src || !dst || max_bytes < XdxrLayout::header_size) return false;
        if (src == dst) return true;
        cb.set_compute_pipeline(pipeline_.get());
        Push p{};
        p.mode = mode_copy_as;
        p.src0 = split(src);
        p.dst = split(dst);
        p.count = std::uint32_t(std::min<std::uint64_t>(max_bytes, 0xffffffffull) / 4);
        dispatch(cb, p, p.count, false);
        return true;
    }

    bool record_postbuild(gta6rt::gpu::CommandList& cb, std::uint64_t src, std::uint64_t dst) {
        if (!loaded_ || !src || !dst) return false;
        uav(cb);
        cb.set_compute_pipeline(pipeline_.get());
        Push p{};
        p.mode = mode_postbuild;
        p.src0 = split(src);
        p.dst = split(dst);
        p.count = 1;
        dispatch(cb, p, 1, false);
        return true;
    }

private:
    enum : std::uint32_t {
        mode_init = 0, mode_triangles = 1, mode_instances = 2, mode_morton = 3, mode_karras = 4, mode_nodes = 5,
        mode_header = 6, mode_radix_count = 7, mode_radix_scan = 8, mode_radix_scatter = 9, mode_small_sort = 10,
        mode_copy_as = 12, mode_postbuild = 13, mode_kept = 14, mode_kept_scan = 15,
        mode_kept_index = 16, mode_propagate = 17, mode_clear = 18
    };
    struct Addr { std::uint32_t lo = 0, hi = 0; };
    struct Push {
        Addr dst, scratch, src0, src1, src2, bias;
        std::uint32_t mode = 0, count = 0, first = 0, arg0 = 0, arg1 = 0, arg2 = 0, geometry = 0, elements = 0,
                      sort_size = 0, elements_off = 0, nodes_off = 0, parents_off = 0, total_size = 0, flags = 0;
    };
    enum : std::uint32_t { flag_tlas = 1, flag_box16 = 2, flag_pair = 4, flag_translate = 8 };
    static_assert(sizeof(Push) == 104, "push constants must match xdxr_build.comp");
    static constexpr std::uint32_t push_words = sizeof(Push) / 4;

    static Addr split(std::uint64_t a) { return {std::uint32_t(a), std::uint32_t(a >> 32)}; }

    static Push base(const XdxrLayout& l, std::uint64_t dst, std::uint64_t scratch) {
        Push p{};
        p.dst = split(dst);
        p.scratch = split(scratch);
        p.elements = l.elements;
        p.sort_size = l.sort_size;
        p.elements_off = l.elements_off;
        p.nodes_off = l.nodes_off;
        p.parents_off = l.parents_off;
        p.total_size = l.size;
        p.flags = (l.tlas ? flag_tlas : 0u) | (l.box16 ? flag_box16 : 0u);
        p.arg0 = l.nodes;
        return p;
    }

    void begin(gta6rt::gpu::CommandList& cb, const XdxrLayout& l, const Push& p) {
        cb.set_compute_pipeline(pipeline_.get());
        Push init = p;
        init.mode = mode_init;
        init.count = l.parent_entries > 16 ? l.parent_entries : 16;
        dispatch(cb, init, init.count);
    }

    void refit_begin(gta6rt::gpu::CommandList& cb, const XdxrLayout& l, const Push& p, std::uint64_t source) {
        cb.set_compute_pipeline(pipeline_.get());
        const std::uint64_t dst = std::uint64_t(p.dst.hi) << 32 | p.dst.lo;
        if (source == dst) return;
        Push c = p;
        c.mode = mode_copy_as;
        c.count = l.size / 4;
        c.src0 = split(source);
        dispatch(cb, c, c.count);
    }

    void refit_finish(gta6rt::gpu::CommandList& cb, const XdxrLayout& l, const Push& p) {
        Push c = p;
        c.mode = mode_clear;
        c.count = l.nodes;
        dispatch(cb, c, c.count);
        propagate(cb, l, p, true);
        Push h = p;
        h.mode = mode_header;
        h.count = 1;
        h.arg2 = 1;
        dispatch(cb, h, 1, false);
    }

    void propagate(gta6rt::gpu::CommandList& cb, const XdxrLayout& l, const Push& p, bool update = false) {
        if (!l.elements) return;
        Push b = p;
        b.mode = mode_propagate;
        b.count = l.elements;
        b.arg2 = update ? 1u : 0u;
        dispatch(cb, b, b.count);
    }

    void finish(gta6rt::gpu::CommandList& cb, const XdxrLayout& l, const Push& p) {
        Push m = p;
        m.mode = mode_morton;
        m.count = l.sort_size;
        dispatch(cb, m, m.count);
        static_assert(XdxrLayout::radix_passes % 2 == 0, "the sorted keys must end in the first buffer");
        if (l.sort_size > 1 && l.sort_size <= XdxrLayout::small_sort_max) {
            Push s = p;
            s.mode = mode_small_sort;
            dispatch(cb, s, 64);
        } else if (l.sort_size > 1) {
            for (std::uint32_t pass = 0; pass < XdxrLayout::radix_passes; ++pass) {
                Push s = p;
                s.first = pass;
                s.mode = mode_radix_count;
                dispatch(cb, s, 64 * l.tiles());
                s.mode = mode_radix_scan;
                dispatch(cb, s, 64);
                s.mode = mode_radix_scatter;
                dispatch(cb, s, 64 * l.tiles());
            }
        }
        if (l.inner()) {
            Push t = p;
            t.mode = mode_karras;
            t.count = l.inner();
            dispatch(cb, t, t.count);
            t.mode = mode_kept;
            dispatch(cb, t, 64 * l.kept_tiles());
            t.mode = mode_kept_scan;
            dispatch(cb, t, 64);
            t.mode = mode_kept_index;
            dispatch(cb, t, 64 * l.kept_tiles());
        }
        Push n = p;
        n.mode = mode_nodes;
        n.count = l.inner() ? l.inner() : 1;
        dispatch(cb, n, n.count);
        propagate(cb, l, p);
        Push h = p;
        h.mode = mode_header;
        h.count = 1;
        dispatch(cb, h, 1, false);
    }

    static void uav(gta6rt::gpu::CommandList& cb) {
        gta6rt::gpu::Barrier b;
        b.type = gta6rt::gpu::BarrierType::uav;
        cb.barrier(std::span<const gta6rt::gpu::Barrier>(&b, 1));
    }

    // A Vulkan dispatch of zero groups does nothing; Metal is not given one.
    void dispatch(gta6rt::gpu::CommandList& cb, const Push& p, std::uint32_t threads, bool barrier = true) {
        std::uint32_t words[push_words];
        std::memcpy(words, &p, sizeof p);
        cb.set_user_data(0, std::span<const std::uint32_t>(words, push_words));
        const auto groups = std::uint32_t((std::uint64_t(threads) + 63u) / 64u);
        if (groups) {
            cb.dispatch(groups, 1, 1);
            ++dispatches_;
        }
        if (barrier) uav(cb);
    }

    std::unique_ptr<gta6rt::gpu::ShaderLibrary> library_;
    std::unique_ptr<gta6rt::gpu::ComputePipeline> pipeline_;
    std::string error_;
    double seconds_ = 0;
    std::uint64_t dispatches_ = 0;
    bool loaded_ = false;
};

}  // namespace leonida
