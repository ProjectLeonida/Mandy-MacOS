// One recorded D3D12 command list (command_list.h) onto a gpu::CommandList: the cut point of ADAPTER.md section 4,
// in place of vulkan_replay.h. Commands Metal has no path for yet are counted by name (MetalContext::note_unsupported)
// and dropped, never half-recorded: a gpu::CommandList that recorded an invalid command fails its close().

#include "metal_formats.h"
#include "metal_context.h"
#include "metal_capture.h"
#include "metal_rt_alias.h"
#include "metal_xdxr_replay.h"
#include "metal_bindless.h"
#include "metal_draw_index.h"
#include "pcache.h"
#include "present_dump.h"
#include "gfx10_descriptors.h"
#include "rect_list_geometry.h"
#include "title_texture_memory.h"
#include "title_va_alias.h"
#include "vulkan_gpu_labels.h"
#include "upscale.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <bit>
#include <cstdio>
#include <cstring>
#include <memory>
#include <set>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace rt::xmem {  // shims_core/src/xmem.h: the title pool
bool title_pool_view(std::uint64_t va, void** host, std::uint64_t* run_bytes);
}

namespace leonida {

// shims/d3d12_metal_device.cpp: the UAV planes of a depth-stencil texture (0: none asked, 1: asked but not made,
// 2: planes; kinds are gpu::PlaneCopyKind) and the census of their transitions.
int depth_uav_lookup(ResourceId depth, ResourceId planes[2], std::uint32_t kinds[2]);
void depth_uav_note(unsigned event, std::uint64_t n);
// One barrier of such a texture against its per-layer plane state (steps: Replay::DepthUavStep, the same numbers as
// depth_uav::Step there). Bits 0-1: plane p is copied over layers [lo[p], hi[p]); bits 2-3: plane p exists.
unsigned depth_uav_step(ResourceId depth, unsigned step, std::uint32_t first, std::uint32_t count, unsigned planes,
                        std::uint64_t work, ResourceId ids[2], std::uint32_t kinds[2], std::uint32_t lo[2], std::uint32_t hi[2]);

namespace {

struct Resolved {
    gpu::Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t bytes = 0;
};

// GTA6RT_METAL_WAIT_WARN_MS (4000; 0: off): a wait for one pipeline on the submission thread that passes this is
// logged while it lasts, by a watchdog thread (the waiting thread may be inside the build itself), at every multiple
// of the bound, and once more with its outcome when it ends. Log lines only; the wait itself is unchanged.
class PipelineWaitWatch {
public:
    static PipelineWaitWatch& get() {
        static auto* w = new PipelineWaitWatch;
        return *w;
    }
    static std::uint32_t warn_ms() {
        static const std::uint32_t ms = [] {
            const char* v = std::getenv("GTA6RT_METAL_WAIT_WARN_MS");
            return v && *v ? std::uint32_t(std::strtoul(v, nullptr, 10)) : 4000u;
        }();
        return ms;
    }
    int begin(const char* kind, const char* name, const gpu::Pipeline* pl) {
        if (!warn_ms() || !pl) return -1;
        const gpu::PipelineState s = pl->state();
        std::lock_guard lock(m_);
        if (!thread_started_) {
            thread_started_ = true;
            std::thread([this] { run(); }).detach();
        }
        for (int i = 0; i < kSlots; ++i) {
            if (slots_[i].used) continue;
            slots_[i] = Slot{true, kind, name ? name : "?",
                             s == gpu::PipelineState::compiling ? "being built on a compile thread"
                                                                : "built on this thread",
                             std::chrono::steady_clock::now(), 0};
            return i;
        }
        return -1;
    }
    void end(int slot, const gpu::Pipeline* pl, double ms) {
        if (slot < 0) return;
        Slot done;
        {
            std::lock_guard lock(m_);
            done = slots_[slot];
            slots_[slot].used = false;
        }
        if (ms < warn_ms()) return;
        const bool ok = pl->state() == gpu::PipelineState::ready;
        std::fprintf(stderr, "[rt] d3d12-metal: PIPELINE WAIT ENDED after %.0f ms (over %u ms): %s for %s (%s): %s%s\n",
                     ms, warn_ms(), done.kind, done.name.c_str(), done.how,
                     ok ? (pl->from_archive() ? "ready, from the archive" : "ready, compiled") : "failed: ",
                     ok ? "" : pl->error().substr(0, 200).c_str());
    }

private:
    static constexpr int kSlots = 8;
    struct Slot {
        bool used = false;
        const char* kind = "";
        std::string name;
        const char* how = "";
        std::chrono::steady_clock::time_point t0;
        std::uint32_t warned = 0;
    };
    void run() {
        pthread_setname_np("gta6rt pipeline wait watch");
        std::unique_lock lock(m_);
        while (true) {
            lock.unlock();
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            lock.lock();
            const auto now = std::chrono::steady_clock::now();
            for (Slot& s : slots_) {
                if (!s.used) continue;
                const double ms = std::chrono::duration<double, std::milli>(now - s.t0).count();
                if (ms < double(warn_ms()) * (s.warned + 1)) continue;
                ++s.warned;
                std::fprintf(stderr, "[rt] d3d12-metal: PIPELINE WAIT OVER %u ms: a %s waits for %s (%s), %.1f s so "
                                     "far; the submission thread, and every queue behind it, is held\n",
                             warn_ms(), s.kind, s.name.c_str(), s.how, ms / 1e3);
            }
        }
    }
    std::mutex m_;
    bool thread_started_ = false;
    Slot slots_[kSlots];
};

class Replay {
public:
    Replay(const CommandList& list, gpu::CommandList& out, MetalContext& context, gpu::QueueType queue,
           std::vector<label::Write>* labels, std::vector<std::unique_ptr<gpu::Buffer>>* temps)
        : list_(list), out_(out), context_(context), queue_(queue), labels_(labels), temps_(temps) {}

    ReplayResult run() {
        out_.set_root_layout(context_.root_layout());
        out_.set_heap_base(context_.heap_base());
        for (std::uint32_t b = 0; b < bindless::binding_count; ++b)
            if (gpu::DescriptorHeap* t = context_.table(b)) out_.set_descriptor_table(b, t);
        auto& st = context_.stats();
        const bool alias_watch = metal_rt_alias::watching();
        if (mesh_nowait()) mesh_prestart();
        for (const Command& command : list_.commands()) {
            st.commands.fetch_add(1, std::memory_order_relaxed);
            if (alias_watch) note_alias_uses(command);
            if (context_.scene())
                if (const auto* m = std::get_if<DebugMarker>(&command);
                    m && m->kind == DebugMarker::Kind::set && gta6rt::upscale::is_marker(m->label))
                    scene_dispatch("gta6rt-upscale (host upscaler stage)", true);
            std::visit([this](const auto& c) { record(c); }, command);
        }
        if (event_depth_) {
            for (; event_depth_; --event_depth_) out_.end_event();
        }
        flush_check_copies();
        return ReplayResult::success;
    }

private:
    // `use`: the list writes or reads the resource itself (not a barrier): a deferred title texture gets its Metal
    // texture here.
    const MetalBinding* binding(ResourceId id, bool use = true) {
        if (!id) return nullptr;
        auto it = bindings_.find(id);
        if (it == bindings_.end()) {
            Cached c;
            c.ok = context_.binding(id, c.b);
            it = bindings_.emplace(id, c).first;
        }
        Cached& c = it->second;
        if (use && c.ok && !c.b.texture && !c.b.buffer && c.b.ensure) {
            if (c.b.ensure(c.b.owner)) {
                c.ok = context_.binding(id, c.b) && c.b.texture;
                context_.stats().deferred_backed.fetch_add(1, std::memory_order_relaxed);
            } else {
                c.ok = false;
            }
        }
        return c.ok ? &c.b : nullptr;
    }
    gpu::Resource* resource(ResourceId id) {
        const MetalBinding* b = binding(id, false);
        if (!b) return nullptr;
        if (b->texture) return b->texture;
        return b->buffer;
    }
    bool buffer_of(ResourceId id, std::uint64_t offset, std::uint64_t bytes, Resolved& r) {
        const MetalBinding* b = binding(id);
        if (!b || !b->buffer) return false;
        if (b->size && (offset > b->size || bytes > b->size - offset)) return false;
        r.buffer = b->buffer;
        r.offset = b->buffer_offset + offset;
        r.bytes = bytes;
        return true;
    }
    // A console VA: a buffer resource or VA range, an arena offset, or a title address with a window. r.bytes is how
    // much of [address, address + bytes) the buffer found holds (a view may name more than its buffer has).
    bool va(std::uint64_t address, std::uint64_t bytes, Resolved& r, TitleVaAliases::Kind kind) {
        if (!address) return false;
        std::uint64_t n = bytes ? bytes : 1;
        if (context_.buffer_at(address, n, r.buffer, r.offset) && n) {
            r.bytes = n;
            return true;
        }
        // The title's own memory (a per-frame ring): the device's resolver makes a window of those pages, mirrored
        // before every submission, as for a V# in a bound table.
        const std::uint64_t alias = title_va_aliases().resolve(address, bytes ? bytes : 1, kind);
        if (alias != address) {
            n = bytes ? bytes : 1;
            if (context_.buffer_at(alias, n, r.buffer, r.offset) && n) {
                r.bytes = n;
                return true;
            }
        }
        return false;
    }
    void unsupported(const char* what) { context_.note_unsupported(what); }

    // How the command uses render targets that may share a placement heap (metal_rt_alias.h), before it is recorded;
    // a target whose bytes are not its own is poisoned first when GTA6RT_METAL_RT_ALIAS_POISON=1.
    void note_alias_uses(const Command& command) {
        namespace s = d3d12_state;
        namespace l = d3d12_layout;
        namespace a = metal_rt_alias;
        const auto note = [&](ResourceId id, int use, bool direct) {
            if (!id) return;
            const MetalBinding* b = binding(id, direct);
            if (!b || !b->alias_watch) return;
            if (const int act = a::note_use(b->alias_watch, use); act != a::act_none && b->texture)
                clear_alias_target(*b, act == a::act_poison);
        };
        constexpr std::uint32_t read_states = s::non_pixel_shader_resource | s::pixel_shader_resource | s::copy_source |
                                              s::resolve_source | s::depth_read;
        const auto layout_use = [](std::uint32_t layout) {
            switch (layout) {
            case l::unordered_access: case l::direct_queue_unordered_access: case l::compute_queue_unordered_access:
                return int(a::use_write);
            case l::generic_read: case l::depth_stencil_read: case l::shader_resource: case l::copy_source:
            case l::resolve_source: case l::direct_queue_generic_read: case l::direct_queue_shader_resource:
            case l::direct_queue_copy_source: case l::compute_queue_generic_read: case l::compute_queue_shader_resource:
            case l::compute_queue_copy_source:
                return int(a::use_read);
            default:
                return int(a::use_common);
            }
        };
        constexpr std::uint32_t write_states =
            s::render_target | s::unordered_access | s::depth_write | s::copy_dest | s::resolve_dest;
        const auto wrote_in = [](std::uint32_t layout) {
            switch (layout) {
            case l::render_target: case l::unordered_access: case l::depth_stencil_write: case l::copy_dest:
            case l::resolve_dest: case l::direct_queue_unordered_access: case l::direct_queue_copy_dest:
            case l::compute_queue_unordered_access: case l::compute_queue_copy_dest:
                return true;
            default:
                return false;
            }
        };
        if (const auto* t = std::get_if<TransitionBarrier>(&command)) {
            if (t->before & write_states) note(t->resource, a::use_wrote, false);
            note(t->resource, t->after & s::unordered_access ? a::use_write : t->after & read_states ? a::use_read : a::use_common,
                 false);
        } else if (const auto* t = std::get_if<TextureBarrier>(&command)) {
            if ((t->flags & texture_barrier_discard) || t->layout_before == l::undefined) note(t->resource, a::use_fresh, false);
            else if (wrote_in(t->layout_before)) note(t->resource, a::use_wrote, false);
            note(t->resource, layout_use(t->layout_after), false);
        } else if (const auto* x = std::get_if<AliasingBarrier>(&command)) {
            note(x->after, a::use_fresh, false);
        } else if (const auto* d = std::get_if<DiscardResource>(&command)) {
            if (!d->partial) note(d->resource, a::use_fresh, false);
        } else if (const auto* c = std::get_if<ClearRenderTarget>(&command)) {
            note(c->target.resource, c->rects.empty() ? a::use_fresh : a::use_write, true);
        } else if (const auto* c = std::get_if<ClearDepthStencil>(&command)) {
            const MetalBinding* b = binding(c->target.resource, true);
            const bool all = c->rects.empty() && (c->flags & clear_depth) && (!(b && b->stencil) || (c->flags & clear_stencil));
            note(c->target.resource, all ? a::use_fresh : a::use_write, true);
        } else if (const auto* c = std::get_if<ClearUnorderedAccess>(&command)) {
            if (!c->view.buffer) note(c->view.resource, a::use_write, true);
        } else if (const auto* c = std::get_if<CopyTexture>(&command)) {
            note(c->src.resource, a::use_read, true);
            note(c->dst.resource, a::use_write, true);
        } else if (const auto* c = std::get_if<CopyResource>(&command)) {
            note(c->src, a::use_read, true);
            note(c->dst, a::use_fresh, true);
        } else if (const auto* c = std::get_if<ResolveSubresource>(&command)) {
            note(c->src, a::use_read, true);
            note(c->dst, a::use_write, true);
        } else if (const auto draw = draw_command(command); draw.state) {
            if (draw.state->views)
                for (std::uint32_t i = 0; i < draw.state->views->render_target_count && i < 8; ++i)
                    note(draw.state->views->render_targets[i].resource, a::use_write, true);
            note(draw.state->depth.resource, a::use_write, true);
        }
    }
    void clear_alias_target(const MetalBinding& b, bool poison) {
        const std::uint32_t layers = b.volume ? 1 : std::max(1u, b.array_layers);
        for (std::uint32_t mip = 0; mip < std::max(1u, b.mip_levels); ++mip)
            for (std::uint32_t layer = 0; layer < layers; ++layer) {
                gpu::TargetView t;
                t.texture = b.texture;
                t.mip = mip;
                t.layer = layer;
                if (b.depth_stencil) out_.clear_depth_stencil(t, true, poison ? 0.5f : 0.0f, b.stencil, poison ? 0x5a : 0);
                else if (poison) out_.clear_render_target(t, {1.0f, 0.0f, 1.0f, 1.0f});
                else out_.clear_render_target(t, {0.0f, 0.0f, 0.0f, 0.0f});
            }
        rt_dirty_ = true;
    }

    gpu::TargetView target(const TargetView& v, const MetalBinding& b, std::uint32_t layer) {
        gpu::TargetView t;
        t.texture = b.texture;
        t.format = v.format == ColorViewFormat::resource ? 0 : metal_format(static_cast<VkFormat>(v.format));
        t.mip = v.mip;
        t.layer = layer;
        return t;
    }

    void barrier_all(std::uint32_t before, std::uint32_t after, gpu::Resource* r = nullptr) {
        gpu::Barrier b;
        b.type = gpu::BarrierType::transition;
        b.resource = r;
        b.before = before;
        b.after = after;
        out_.barrier({&b, 1});
        context_.stats().barriers.fetch_add(1, std::memory_order_relaxed);
    }
    static bool writes(std::uint32_t access) {
        constexpr std::uint32_t w = d3d12_access::render_target | d3d12_access::unordered_access |
                                    d3d12_access::depth_stencil_write | d3d12_access::stream_output |
                                    d3d12_access::copy_dest | d3d12_access::resolve_dest |
                                    d3d12_access::raytracing_acceleration_structure_write;
        return access == d3d12_access::common || (access & w);
    }
    void enhanced(std::uint32_t access_before, std::uint32_t access_after, ResourceId id) {
        if (access_before == d3d12_access::no_access && access_after == d3d12_access::no_access) return;
        if (!writes(access_before) && !writes(access_after)) return;
        barrier_all(d3d12_state::unordered_access, d3d12_state::unordered_access, id ? resource(id) : nullptr);
    }

    enum DepthUavEvent : unsigned {
        uav_in_legacy, uav_out_legacy, uav_in_enhanced, uav_out_enhanced, uav_copied_in, uav_copied_out, uav_copied_bytes,
        uav_no_plane, uav_no_depth, uav_undefined_in, uav_common_access, uav_off_in, uav_off_out, uav_no_span
    };
    struct DepthSpan {
        std::uint32_t first = 0, count = 0;
        unsigned planes = 0;
    };
    // A subresource index (all_subresources: every one) of a depth-stencil texture: its mip-0 layers and planes.
    DepthSpan depth_span(ResourceId id, std::uint32_t index) {
        if (index == all_subresources) return {0, ~0u, 3u};
        const MetalBinding* b = binding(id, false);
        const std::uint32_t mips = b ? std::max(1u, b->mip_levels) : 1u, layers = b ? std::max(1u, b->array_layers) : 1u;
        if (index % mips) return {};
        return {(index / mips) % layers, 1u, 1u << std::min(1u, index / (mips * layers))};
    }
    DepthSpan depth_span(ResourceId id, const BarrierSubresourceRange& r) {
        if (!r.mip_count) return depth_span(id, r.index_or_first_mip);
        if (r.index_or_first_mip) return {};
        DepthSpan s{r.first_layer, r.layer_count, 0u};
        for (std::uint32_t p = r.first_plane; p < 2 && p < r.first_plane + r.plane_count; ++p) s.planes |= 1u << p;
        return s;
    }
    // A depth-stencil texture's UAV planes hold its depth / stencil while it is in UNORDERED_ACCESS. An entry copies
    // the texture in unless nothing wrote it since the two were last the same; an exit copies the plane out unless no
    // draw, dispatch or clear was recorded since the entry. Every other barrier that leaves a writable state only marks
    // the texture changed.
    enum DepthUavStep : unsigned { step_enter, step_enter_undefined, step_leave, step_leave_discard, step_written, step_changed = 8 };
    void depth_uav_transition(ResourceId id, const DepthSpan& span, unsigned step, bool legacy) {
        const unsigned kind = step & ~unsigned(step_changed);
        const bool in = kind == step_enter || kind == step_enter_undefined, out = kind == step_leave || kind == step_leave_discard;
        if (!in && !out && !(step & step_changed)) return;
        const MetalBinding* d = binding(id, false);
        if (!d || !d->depth_stencil) return;
        ResourceId planes[2] = {0, 0};
        std::uint32_t kinds[2] = {0, 0};
        if (in || out) {
            const int found = depth_uav_lookup(id, planes, kinds);
            if (!found) return;
            if (!span.planes || !span.count) return depth_uav_note(uav_no_span, 1);
            depth_uav_note(in ? (legacy ? uav_in_legacy : uav_in_enhanced) : (legacy ? uav_out_legacy : uav_out_enhanced), 1);
            if (found == 1) return depth_uav_note(in ? uav_off_in : uav_off_out, 1);
            if (kind == step_enter_undefined) depth_uav_note(uav_undefined_in, 1);
        } else if (!span.planes || !span.count) {
            return;
        }
        const auto& st = context_.stats();
        const std::uint64_t work = st.dispatches.load(std::memory_order_relaxed) +
                                   st.draws.load(std::memory_order_relaxed) + st.clears.load(std::memory_order_relaxed);
        std::uint32_t lo[2] = {0, 0}, hi[2] = {0, 0};
        const unsigned r = depth_uav_step(id, step, span.first, span.count, span.planes, work, planes, kinds, lo, hi);
        if (r & 3) d = binding(id, !in);
        for (unsigned p = 0; p < 2; ++p) {
            if (!(r & (4u << p))) continue;
            const MetalBinding* plane = binding(planes[p], in);
            if (!(r & (1u << p))) continue;
            if (!plane || !plane->texture) {
                depth_uav_note(uav_no_plane, 1);
                continue;
            }
            if (!d || !d->texture) {
                depth_uav_note(uav_no_depth, 1);
                continue;
            }
            gpu::PlaneCopy k;
            k.depth = d->texture;
            k.colour = plane->texture;
            k.first_layer = lo[p];
            k.layer_count = hi[p] - lo[p];
            k.kind = gpu::PlaneCopyKind(kinds[p]);
            k.to_colour = in;
            out_.copy_plane(k);
            depth_uav_note(in ? uav_copied_in : uav_copied_out, k.layer_count);
            depth_uav_note(uav_copied_bytes,
                           std::uint64_t(plane->width) * plane->height * std::max(1u, plane->block_bytes) * k.layer_count);
        }
    }
    static bool uav_layout(std::uint32_t layout) {
        namespace l = d3d12_layout;
        return layout == l::unordered_access || layout == l::direct_queue_unordered_access ||
               layout == l::compute_queue_unordered_access;
    }
    static bool common_uav_layout(std::uint32_t layout, std::uint32_t access) {
        namespace l = d3d12_layout;
        return layout == l::direct_queue_common || layout == l::compute_queue_common ||
               (layout == l::common && (access & d3d12_access::unordered_access));
    }
    static bool read_only_layout(std::uint32_t layout) {
        namespace l = d3d12_layout;
        switch (layout) {
        case l::generic_read: case l::depth_stencil_read: case l::shader_resource: case l::copy_source:
        case l::resolve_source: case l::shading_rate_source: case l::direct_queue_generic_read:
        case l::direct_queue_shader_resource: case l::direct_queue_copy_source: case l::compute_queue_generic_read:
        case l::compute_queue_shader_resource: case l::compute_queue_copy_source:
            return true;
        default:
            return false;
        }
    }
    static bool read_only_state(std::uint32_t state) {
        namespace s = d3d12_state;
        constexpr std::uint32_t reads = s::vertex_and_constant_buffer | s::index_buffer | s::depth_read |
                                        s::non_pixel_shader_resource | s::pixel_shader_resource | s::indirect_argument |
                                        s::copy_source | s::resolve_source | s::shading_rate_source;
        return state != s::common && !(state & ~reads);
    }

    void record(const TransitionBarrier& c) {
        namespace s = d3d12_state;
        {
            TextureBarrier t{};
            t.resource = c.resource;
            t.access_before = c.before;
            t.access_after = c.after;
            t.layout_before = t.layout_after = 0xfffffffe;
            t.range.index_or_first_mip = c.subresource;
            trace_depth_uav(t);
        }
        const bool was = c.before & s::unordered_access, now = c.after & s::unordered_access;
        const unsigned changed = read_only_state(c.before) ? 0u : unsigned(step_changed);
        if (now && !was) depth_uav_transition(c.resource, depth_span(c.resource, c.subresource), step_enter | changed, true);
        else if (!now && !was && changed)
            depth_uav_transition(c.resource, depth_span(c.resource, c.subresource), step_written | changed, true);
        gpu::Barrier b;
        b.type = gpu::BarrierType::transition;
        b.resource = resource(c.resource);
        b.before = c.before;
        b.after = c.after;
        out_.barrier({&b, 1});
        context_.stats().barriers.fetch_add(1, std::memory_order_relaxed);
        if (was && !now) depth_uav_transition(c.resource, depth_span(c.resource, c.subresource), step_leave, true);
    }
    void record(const UavBarrier& c) {
        gpu::Barrier b;
        b.type = gpu::BarrierType::uav;
        b.resource = c.resource ? resource(c.resource) : nullptr;
        out_.barrier({&b, 1});
        context_.stats().barriers.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const AliasingBarrier&) {
        gpu::Barrier b;
        b.type = gpu::BarrierType::aliasing;
        out_.barrier({&b, 1});
        context_.stats().barriers.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const GlobalBarrier& c) { enhanced(c.access_before, c.access_after, 0); }
    void record(const BufferBarrier& c) { enhanced(c.access_before, c.access_after, c.resource); }
    // GTA6RT_METAL_DEPTH_UAV_TRACE=N: the first N texture barriers of depth-stencil textures with UAVs, in full.
    void trace_depth_uav(const TextureBarrier& c) {
        static const long limit = [] {
            const char* v = std::getenv("GTA6RT_METAL_DEPTH_UAV_TRACE");
            return v ? std::strtol(v, nullptr, 10) : 0L;
        }();
        static std::atomic<long> seen{0};
        if (limit <= 0 || seen.load(std::memory_order_relaxed) >= limit) return;
        ResourceId planes[2];
        std::uint32_t kinds[2];
        const int found = depth_uav_lookup(c.resource, planes, kinds);
        if (!found || (found == 1 && !uav_layout(c.layout_after) && !(c.access_after & d3d12_access::unordered_access)))
            return;
        const long n = seen.fetch_add(1, std::memory_order_relaxed);
        if (n >= limit) return;
        const MetalBinding* b = binding(c.resource, false);
        std::fprintf(stderr, "[rt] d3d12-metal: depth UAV barrier #%ld queue %u res 0x%llx %ux%ux%u: sync 0x%x->0x%x access "
                             "0x%x->0x%x layout %u->%u range %u+%u layers %u+%u planes %u+%u flags 0x%x\n",
                     n, unsigned(queue_), static_cast<unsigned long long>(c.resource), b ? b->width : 0, b ? b->height : 0,
                     b ? b->array_layers : 0, c.sync_before, c.sync_after, c.access_before, c.access_after, c.layout_before,
                     c.layout_after, c.range.index_or_first_mip, c.range.mip_count, c.range.first_layer, c.range.layer_count,
                     c.range.first_plane, c.range.plane_count, c.flags);
    }
    void record(const TextureBarrier& c) {
        namespace l = d3d12_layout;
        trace_depth_uav(c);
        // Queue-common layouts can hold UAV writes too, so their access mask takes part in the plane ownership. A
        // discard or an UNDEFINED layout on either side means no contents to keep.
        const bool discard = c.flags & texture_barrier_discard;
        const bool defined = !discard && c.layout_before != l::undefined;
        const bool was = uav_layout(c.layout_before) || common_uav_layout(c.layout_before, c.access_before);
        const bool now = uav_layout(c.layout_after) || common_uav_layout(c.layout_after, c.access_after);
        if ((common_uav_layout(c.layout_before, c.access_before) || common_uav_layout(c.layout_after, c.access_after)) &&
            c.resource) {
            ResourceId planes[2];
            std::uint32_t kinds[2];
            if (depth_uav_lookup(c.resource, planes, kinds)) depth_uav_note(uav_common_access, 1);
        }
        const unsigned changed = defined && read_only_layout(c.layout_before) ? 0u : unsigned(step_changed);
        const DepthSpan span = depth_span(c.resource, c.range);
        if (now && (!was || !defined))
            depth_uav_transition(c.resource, span, (defined ? step_enter : step_enter_undefined) | changed, false);
        else if (!now && !was && changed)
            depth_uav_transition(c.resource, span, step_written | changed, false);
        if (discard)
            if (const MetalBinding* b = binding(c.resource, false); b && b->texture)
                discard_texture(*b, discard_covers_all(*b, c.range), true);
        enhanced(c.access_before, c.access_after, c.resource);
        if (was && !now)
            depth_uav_transition(c.resource, span,
                                 defined && c.layout_after != l::undefined ? step_leave : step_leave_discard, false);
    }

    void record(const ClearRenderTarget& c) {
        const MetalBinding* b = binding(c.target.resource);
        if (!b || !b->texture) return unsupported("ClearRenderTargetView of an unknown texture");
        if (!c.rects.empty()) return unsupported("ClearRenderTargetView with rectangles");
        const std::uint32_t layers = std::max(1u, c.target.layer_count);
        trace_clear(c, *b);
        for (std::uint32_t l = 0; l < layers; ++l)
            out_.clear_render_target(target(c.target, *b, c.target.first_layer + l), c.color);
        rt_dirty_ = true;
        context_.stats().clears.fetch_add(1, std::memory_order_relaxed);
    }
    // GTA6RT_METAL_CLEAR_TRACE=1: each distinct (colour, texture format, view format, size) of ClearRenderTargetView,
    // once, 64 at most.
    void trace_clear(const ClearRenderTarget& c, const MetalBinding& b) {
        static const bool on = [] {
            const char* v = std::getenv("GTA6RT_METAL_CLEAR_TRACE");
            return v && *v == '1';
        }();
        if (!on || !b.texture) return;
        static std::mutex mutex;
        static std::set<std::string> seen;
        const gpu::TextureDesc& td = b.texture->desc();
        char line[200];
        std::snprintf(line, sizeof line, "colour %g %g %g %g texture DXGI %u %ux%u view format %u", c.color[0], c.color[1],
                      c.color[2], c.color[3], td.format, td.width, td.height, unsigned(c.target.format));
        std::lock_guard lock(mutex);
        if (seen.size() >= 64 || !seen.insert(line).second) return;
        std::fprintf(stderr, "[rt] d3d12-metal: clear trace: %s\n", line);
    }
    void record(const ClearDepthStencil& c) {
        const MetalBinding* b = binding(c.target.resource);
        if (!b || !b->texture) return unsupported("ClearDepthStencilView of an unknown texture");
        if (!c.rects.empty()) return unsupported("ClearDepthStencilView with rectangles");
        const std::uint32_t layers = std::max(1u, c.target.layer_count);
        for (std::uint32_t l = 0; l < layers; ++l)
            out_.clear_depth_stencil(target(c.target, *b, c.target.first_layer + l), c.flags & clear_depth, c.depth,
                                     (c.flags & clear_stencil) && b->stencil, c.stencil);
        rt_dirty_ = true;
        context_.stats().clears.fetch_add(1, std::memory_order_relaxed);
    }

    void record(const CopyBuffer& c) {
        if (c.tiled_resource) return unsupported("CopyTiles on a tiled buffer");
        Resolved d, s;
        if (!buffer_of(c.dst, c.dst_offset, c.size, d) || !buffer_of(c.src, c.src_offset, c.size, s))
            return unsupported("CopyBufferRegion outside a known buffer");
        out_.copy_buffer(d.buffer, d.offset, s.buffer, s.offset, c.size);
        draw_index_wrote(d.buffer, d.offset, c.size);
        context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
    }

    struct Sub {
        std::uint32_t mip = 0, layer = 0, plane = 0;
    };
    static Sub subresource(const MetalBinding& b, std::uint32_t index) {
        const std::uint32_t mips = std::max(1u, b.mip_levels);
        const std::uint32_t layers = std::max(1u, b.array_layers);
        return {index % mips, (index / mips) % layers, index / (mips * layers)};
    }
    void record(const CopyTexture& c) {
        if (c.tile_footprint) return unsupported("CopyTiles footprint of a tiled texture");
        const bool to_texture = c.src.footprint;
        const CopyLocation& tex = to_texture ? c.dst : c.src;
        const CopyLocation& foot = to_texture ? c.src : c.dst;
        if (!c.src.footprint && !c.dst.footprint) return copy_between_textures(c);
        const MetalBinding* t = binding(tex.resource);
        const MetalBinding* f = binding(foot.resource);
        if (!t || !t->texture || !f || !f->buffer) return unsupported("CopyTextureRegion of an unknown resource");
        const Sub sub = subresource(*t, tex.subresource);
        if (t->stencil && sub.plane == 1) return unsupported("CopyTextureRegion of a stencil plane");
        if (t->depth24 && t->depth_stencil) return unsupported("CopyTextureRegion of a D24 texture (footprint repack)");
        std::uint32_t x = 0, y = 0, z = 0, w = foot.width, h = foot.height, d = foot.depth;
        if (to_texture) {
            x = c.x, y = c.y, z = c.z;
            if (c.has_box) {
                w = c.box.right - c.box.left, h = c.box.bottom - c.box.top, d = c.box.back - c.box.front;
                if (c.box.left || c.box.top || c.box.front) return unsupported("CopyTextureRegion from a footprint box");
            }
        } else if (c.has_box) {
            x = c.box.left, y = c.box.top, z = c.box.front;
            w = c.box.right - c.box.left, h = c.box.bottom - c.box.top, d = c.box.back - c.box.front;
            if (c.x || c.y || c.z) return unsupported("CopyTextureRegion into a footprint at an offset");
        }
        if (!t->volume && (z || d > 1)) return unsupported("CopyTextureRegion of a 2D texture with a depth range");
        const std::uint32_t block = std::max(1u, t->block_dim);
        const std::uint64_t slice_bytes = std::uint64_t(foot.row_pitch) * ((foot.height + block - 1) / block);
        for (std::uint32_t i = 0; i < std::max(1u, d); ++i) {
            gpu::BufferTextureCopy k;
            k.buffer = f->buffer;
            k.offset = f->buffer_offset + foot.offset + i * slice_bytes;
            k.row_pitch = foot.row_pitch;
            k.texture = t->texture;
            k.mip = sub.mip;
            k.layer = t->volume ? z + i : sub.layer;
            k.x = x, k.y = y, k.width = w, k.height = h;
            k.depth_plane = t->depth_stencil;
            if (to_texture) out_.copy_buffer_to_texture(k);
            else out_.copy_texture_to_buffer(k);
        }
        if (!to_texture) draw_index_wrote(f->buffer, f->buffer_offset + foot.offset, slice_bytes * std::max(1u, d));
        context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
    }
    // Texture to texture: one subresource region, between textures of the same DXGI format (Metal copies texels
    // as they are; a copy between two formats of one family is not one Metal blit and is counted instead).
    bool texture_copy(const MetalBinding& d, std::uint32_t dst_sub, std::uint32_t dx, std::uint32_t dy, std::uint32_t dz,
                      const MetalBinding& s, std::uint32_t src_sub, const CopyBox* box) {
        const Sub ds = subresource(d, dst_sub), ss = subresource(s, src_sub);
        if (ds.plane || ss.plane) return unsupported("CopyTextureRegion of a stencil plane"), false;
        if (d.samples > 1 || s.samples > 1) return unsupported("CopyTextureRegion of a multisampled texture"), false;
        const std::uint32_t sw = std::max(1u, s.width >> ss.mip), sh = std::max(1u, s.height >> ss.mip);
        const std::uint32_t sd = s.volume ? std::max(1u, s.depth >> ss.mip) : 1;
        CopyBox b{0, 0, 0, sw, sh, sd};
        if (box) b = *box;
        if (b.right > sw || b.bottom > sh || b.back > sd || b.left >= b.right || b.top >= b.bottom || b.front >= b.back)
            return true;
        if (d.format != s.format) return copy_through_buffer(d, ds, dx, dy, dz, s, ss, b);
        gpu::TextureCopy k;
        k.src = s.texture;
        k.src_mip = ss.mip;
        k.src_layer = s.volume ? b.front : ss.layer;
        k.src_x = b.left;
        k.src_y = b.top;
        k.dst = d.texture;
        k.dst_mip = ds.mip;
        k.dst_layer = d.volume ? dz : ds.layer;
        k.dst_x = dx;
        k.dst_y = dy;
        k.width = b.right - b.left;
        k.height = b.bottom - b.top;
        k.depth = s.volume ? b.back - b.front : 1;
        out_.copy_texture(k);
        return true;
    }
    // Two formats of one block size (D3D12 allows a copy between formats of a family and, on the console, BC blocks
    // to and from 64/128-bit texels): the bytes go through a buffer of this submission, block for block.
    bool copy_through_buffer(const MetalBinding& d, const Sub& ds, std::uint32_t dx, std::uint32_t dy, std::uint32_t dz,
                             const MetalBinding& s, const Sub& ss, const CopyBox& b) {
        const std::uint32_t sk = std::max(1u, s.block_dim), dk = std::max(1u, d.block_dim);
        if (!temps_ || !s.block_bytes || s.block_bytes != d.block_bytes || s.depth_stencil || d.depth_stencil) {
            static std::atomic<unsigned> logged{0};
            if (logged.fetch_add(1) < 8)
                std::fprintf(stderr, "[rt] d3d12-metal: CopyTextureRegion DXGI %u -> %u (block %u B x%u -> %u B x%u) "
                                     "not copied\n", s.format, d.format, s.block_bytes, sk, d.block_bytes, dk);
            return unsupported("CopyTextureRegion between textures of two formats of different block sizes"), false;
        }
        const std::uint32_t bw = (b.right - b.left + sk - 1) / sk, bh = (b.bottom - b.top + sk - 1) / sk;
        const std::uint32_t slices = b.back - b.front;
        const std::uint32_t pitch = (bw * s.block_bytes + 255) & ~255u;
        const std::uint64_t slice_bytes = std::uint64_t(pitch) * bh;
        gpu::BufferDesc bd;
        bd.size = slice_bytes * slices;
        bd.memory = gpu::MemoryKind::device_local;
        bd.usage = gpu::usage::copy;
        bd.label = "texture format copy";
        auto buffer = context_.gpu().create_buffer(bd);
        if (!buffer) return unsupported("CopyTextureRegion between two formats: no staging buffer"), false;
        const std::uint32_t dw = std::max(1u, d.width >> ds.mip), dh = std::max(1u, d.height >> ds.mip);
        for (std::uint32_t z = 0; z < slices; ++z) {
            gpu::BufferTextureCopy k;
            k.buffer = buffer.get();
            k.offset = z * slice_bytes;
            k.row_pitch = pitch;
            k.texture = s.texture;
            k.mip = ss.mip;
            k.layer = s.volume ? b.front + z : ss.layer;
            k.x = b.left, k.y = b.top, k.width = b.right - b.left, k.height = b.bottom - b.top;
            out_.copy_texture_to_buffer(k);
        }
        barrier_all(d3d12_state::copy_dest, d3d12_state::copy_source, buffer.get());
        for (std::uint32_t z = 0; z < slices; ++z) {
            gpu::BufferTextureCopy k;
            k.buffer = buffer.get();
            k.offset = z * slice_bytes;
            k.row_pitch = pitch;
            k.texture = d.texture;
            k.mip = ds.mip;
            k.layer = d.volume ? dz + z : ds.layer;
            k.x = dx, k.y = dy;
            k.width = std::min(bw * dk, dw > dx ? dw - dx : 0u);
            k.height = std::min(bh * dk, dh > dy ? dh - dy : 0u);
            if (k.width && k.height) out_.copy_buffer_to_texture(k);
        }
        temps_->push_back(std::move(buffer));
        context_.stats().format_copies.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    void copy_between_textures(const CopyTexture& c) {
        const MetalBinding* d = binding(c.dst.resource);
        const MetalBinding* s = binding(c.src.resource);
        if (!d || !d->texture || !s || !s->texture) return unsupported("CopyTextureRegion of an unknown texture");
        if (texture_copy(*d, c.dst.subresource, c.x, c.y, c.z, *s, c.src.subresource, c.has_box ? &c.box : nullptr))
            context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const CopyResource& c) {
        const MetalBinding* d = binding(c.dst);
        const MetalBinding* s = binding(c.src);
        if (!d || !s) return unsupported("CopyResource of an unknown resource");
        if (d->buffer && s->buffer && !d->texture && !s->texture) {
            out_.copy_buffer(d->buffer, d->buffer_offset, s->buffer, s->buffer_offset, std::min(d->size, s->size));
            context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        if (!d->texture || !s->texture) return unsupported("CopyResource between a buffer and a texture");
        const std::uint32_t mips = std::max(1u, s->mip_levels), layers = s->volume ? 1 : std::max(1u, s->array_layers);
        for (std::uint32_t layer = 0; layer < layers; ++layer)
            for (std::uint32_t mip = 0; mip < mips; ++mip)
                if (!texture_copy(*d, mip + layer * mips, 0, 0, 0, *s, mip + layer * mips, nullptr)) return;
        context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const ResolveSubresource&) { unsupported("ResolveSubresource"); }
    void record(const Predication& c) {
        if (c.buffer) unsupported("SetPredication (predicated work runs unconditionally)");
    }
    // A buffer view: every 32-bit word of the view (or of its element rects) gets values[0], which is what D3D12 does
    // for raw and structured views and for R32 typed ones (VK_FORMAT_R32_UINT/SINT/SFLOAT); other typed buffer views
    // and texture views are counted.
    void record(const ClearUnorderedAccess& c) {
        const MetalBinding* b = binding(c.view.resource);
        if (!b) return unsupported("ClearUnorderedAccessView of an unknown resource");
        if (!c.view.buffer) return clear_texture_uav(c, *b);
        if (!b->buffer) return unsupported("ClearUnorderedAccessView of a buffer view with no buffer");
        if (c.view.format && c.view.format != 98 && c.view.format != 99 && c.view.format != 100)
            return unsupported("ClearUnorderedAccessView of a typed buffer view other than R32");
        const std::uint32_t element = std::max(4u, c.view.element_size ? c.view.element_size : 4u);
        const auto fill = [&](std::uint64_t first, std::uint64_t bytes) {
            first &= ~std::uint64_t(3);
            bytes &= ~std::uint64_t(3);
            if (!bytes) return;
            if (b->size && (first > b->size || bytes > b->size - first)) bytes = first < b->size ? (b->size - first) & ~3ull : 0;
            if (bytes) out_.fill_buffer_u32(b->buffer, b->buffer_offset + first, bytes, c.values[0]);
            if (bytes) draw_index_wrote(b->buffer, b->buffer_offset + first, bytes);
        };
        if (c.rects.empty()) {
            fill(c.view.offset, c.view.size);
        } else {
            for (const Rect& r : c.rects)
                if (r.right > r.left && r.left >= 0)
                    fill(c.view.offset + std::uint64_t(r.left) * element,
                         std::uint64_t(std::int64_t(r.right) - r.left) * element);
        }
        context_.stats().clears.fetch_add(1, std::memory_order_relaxed);
    }
    // A texture view of a texture that can be a render target (2D or 2D array, created with render-target usage):
    // cleared as one, the four values as the clear colour (float bits for ClearUnorderedAccessViewFloat).
    void clear_texture_uav(const ClearUnorderedAccess& c, const MetalBinding& b) {
        if (!b.texture || b.volume || b.samples > 1 || b.depth_stencil || !c.rects.empty() ||
            !(b.texture->desc().usage & gpu::usage::render_target))
            return unsupported("ClearUnorderedAccessView of a texture (not a 2D render-target-capable texture)");
        std::array<float, 4> color;
        for (int i = 0; i < 4; ++i) color[i] = c.is_float ? std::bit_cast<float>(c.values[i]) : float(c.values[i]);
        const std::uint32_t layers = c.view.layer_count ? c.view.layer_count : 1;
        for (std::uint32_t l = 0; l < layers; ++l) {
            gpu::TargetView t;
            t.texture = b.texture;
            t.mip = c.view.mip;
            t.layer = c.view.first_layer + l;
            out_.clear_render_target(t, color);
        }
        rt_dirty_ = true;
        context_.stats().clears.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const DiscardResource& c) {
        if (const MetalBinding* b = binding(c.resource, false); b && b->texture) {
            const bool all = c.whole || (!c.partial && c.first_subresource == 0 &&
                                         (c.count == all_subresources || c.count >= discard_subresources(*b)));
            discard_texture(*b, all, false);
            rt_dirty_ = true;
        }
    }
    // GTA6RT_METAL_DISCARD_EXACT=1: a discard that names only some subresources (or part of one) leaves the texture
    // unmarked, so the pass after it loads every layer, mip and plane instead of DontCare. Unset: every discard marks
    // the whole texture (the old behaviour). Per-subresource marks would need a ranged discard in gpu.h.
    static bool discard_exact() {
        static const bool on = [] {
            const char* v = std::getenv("GTA6RT_METAL_DISCARD_EXACT");
            const bool set = v && *v && *v != '0';
            if (set) std::fprintf(stderr, "[rt] d3d12-metal: GTA6RT_METAL_DISCARD_EXACT: only discards of every subresource mark a texture\n");
            return set;
        }();
        return on;
    }
    static std::uint32_t discard_subresources(const MetalBinding& b) {
        return std::max(1u, b.mip_levels) * std::max(1u, b.array_layers) * (b.stencil ? 2u : 1u);
    }
    static bool discard_covers_all(const MetalBinding& b, const BarrierSubresourceRange& r) {
        if (!r.mip_count)
            return r.index_or_first_mip == all_subresources || (r.index_or_first_mip == 0 && discard_subresources(b) == 1);
        return r.index_or_first_mip == 0 && r.mip_count >= std::max(1u, b.mip_levels) && r.first_layer == 0 &&
               r.layer_count >= std::max(1u, b.array_layers) && r.first_plane == 0 &&
               r.plane_count >= (b.stencil ? 2u : 1u);
    }
    void discard_texture(const MetalBinding& b, bool all, bool barrier) {
        const bool exact = discard_exact();
        discard_census(barrier, all, exact);
        if (!all && exact) return;
        out_.discard(b.texture);
    }
    // Log only, always on: one cumulative line at most every 10 s, from a thread that records a discard.
    static void discard_census(bool barrier, bool all, bool exact) {
        static std::atomic<std::uint64_t> barriers{0}, barriers_ranged{0}, calls{0}, calls_ranged{0};
        static std::atomic<std::int64_t> next_ns{0};
        (barrier ? barriers : calls).fetch_add(1, std::memory_order_relaxed);
        if (!all) (barrier ? barriers_ranged : calls_ranged).fetch_add(1, std::memory_order_relaxed);
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch()).count();
        std::int64_t due = next_ns.load(std::memory_order_relaxed);
        if (now < due || !next_ns.compare_exchange_strong(due, now + 10'000'000'000ll)) return;
        std::fprintf(stderr, "[rt] d3d12-metal: discard census: DISCARD barriers %llu (ranged %llu), DiscardResource %llu "
                             "(ranged %llu); ranged ones %s\n",
                     static_cast<unsigned long long>(barriers.load()), static_cast<unsigned long long>(barriers_ranged.load()),
                     static_cast<unsigned long long>(calls.load()), static_cast<unsigned long long>(calls_ranged.load()),
                     exact ? "leave the texture unmarked (exact)" : "mark the whole texture");
    }
    void record(const WriteImmediate& c) {
        gpu::Buffer* buffer = nullptr;
        std::uint64_t offset = 0;
        if (!context_.resolve_write(c.address, buffer, offset)) return unsupported("WriteBufferImmediate to an unknown VA");
        if (c.mode == write_immediate_mode::marker_out) barrier_all(d3d12_state::unordered_access, d3d12_state::copy_dest);
        out_.write_value(buffer, offset, c.value, 4);
        draw_index_wrote(buffer, offset, 4);
    }
    void record(const label::Write& c) {
        if (c.clock == 2) return unsupported("GPU label with the system clock");
        if (labels_) labels_->push_back(c);
    }
    void record(const AtomicCopyBuffer& c) {
        Resolved d, s;
        if (!buffer_of(c.dst, c.dst_offset, c.bytes, d) || !buffer_of(c.src, c.src_offset, c.bytes, s))
            return unsupported("AtomicCopyBufferUINT outside a known buffer");
        barrier_all(d3d12_state::unordered_access, d3d12_state::copy_source);
        out_.copy_buffer(d.buffer, d.offset, s.buffer, s.offset, c.bytes);
        draw_index_wrote(d.buffer, d.offset, c.bytes);
    }
    void record(const BeginQuery& c) {
        QueryHeapEntry e;
        if (!context_.query_heap(c.heap, e) || !e.heap) return unsupported("BeginQuery on an unknown heap");
        out_.begin_query(e.heap, c.index);
    }
    void record(const EndQuery& c) {
        QueryHeapEntry e;
        if (!context_.query_heap(c.heap, e) || !e.heap) return unsupported("EndQuery on an unknown heap");
        out_.end_query(e.heap, c.index);
    }
    void record(const ResolveQueries& c) {
        QueryHeapEntry e;
        if (!context_.query_heap(c.heap, e) || !e.heap) return unsupported("ResolveQueryData on an unknown heap");
        Resolved d;
        const std::uint64_t bytes = std::uint64_t(c.count) * std::max(8u, query_result_size(c.type));
        if (!buffer_of(c.dst, c.offset, bytes, d)) return unsupported("ResolveQueryData into an unknown buffer");
        out_.resolve_queries(e.heap, c.first, c.count, d.buffer, d.offset);
        draw_index_wrote(d.buffer, d.offset, bytes);
    }
    void record(const DebugMarker& c) {
        switch (c.kind) {
        case DebugMarker::Kind::set:
            if (gta6rt::upscale::is_marker(c.label)) {
                upscale_stage(c.label);
                break;
            }
            out_.begin_event(c.label.c_str());
            out_.end_event();
            break;
        case DebugMarker::Kind::begin:
            out_.begin_event(c.label.c_str());
            ++event_depth_;
            break;
        case DebugMarker::Kind::end:
            if (event_depth_) {
                out_.end_event();
                --event_depth_;
            }
            break;
        }
    }
    void upscale_stage(const std::string& label) {
        const bool ok = gta6rt::upscale::record_metal(label, out_, [this](std::uintptr_t id) -> gpu::Texture* {
            const MetalBinding* b = binding(ResourceId(id));
            return b ? b->texture : nullptr;
        });
        if (!ok) unsupported("upscale stage (marker without a usable frame)");
    }
    void record(const BuildAccelerationStructure& c) { xdxr(c, "BuildRaytracingAccelerationStructure"); }
    void record(const CopyAccelerationStructure& c) { xdxr(c, "CopyRaytracingAccelerationStructure"); }
    void record(const AccelerationStructurePostbuild& c) { xdxr(c, "EmitRaytracingAccelerationStructurePostbuildInfo"); }
    // GTA6RT_METAL_RAYTRACING=1: XDXR records (metal_xdxr_replay.h). The builder binds its own pipeline.
    template <class C>
    void xdxr(const C& c, const char* name) {
        if (!metal_xdxr::enabled()) return unsupported(name);
        const char* why = metal_xdxr::record(context_, out_, temps_, c);
        bound_compute_ = nullptr;
        if (why) {
            metal_xdxr::refused_replay(why);
            unsupported(why);
        }
        metal_xdxr::summary();
    }
    // CopyMemoryToMemoryX by address (console list slot 62, GTA6RT_XS_SLOT_62=1): each end resolved as a view's address
    // is (Replay::va: a layer buffer, else the window or pool chunk the alias table gives the title's memory), then
    // checked to be that address's own memory: a buffer resource there, or title memory the GPU reaches in place (an
    // in-place window, a title pool chunk). A source may also be a mirrored window (refreshed from the title's pages
    // before each submission); a destination may not (the write would never reach the title). Else refused, loudly.
    const char* copy_end_kind(std::uint64_t address, std::uint64_t bytes, const Resolved& r, bool write) {
        ResourceId id = 0;
        std::uint64_t start = 0, size = 0;
        if (context_.buffer_resource_at(address, bytes, id, start, size, {})) {
            std::uint64_t n = bytes, off = 0;
            gpu::Buffer* b = nullptr;
            return context_.buffer_at(address, n, b, off) && b == r.buffer && off == r.offset ? "a buffer resource" : nullptr;
        }
        if (const auto* cpu = static_cast<const std::uint8_t*>(r.buffer->cpu_pointer())) {
            const std::uint64_t host = std::uint64_t(reinterpret_cast<std::uintptr_t>(cpu)) + r.offset;
            if (host == address) return "title memory in place";
            void* pool = nullptr;
            std::uint64_t run = 0;
            if (::rt::xmem::title_pool_view(address, &pool, &run) && run >= bytes &&
                std::uint64_t(reinterpret_cast<std::uintptr_t>(pool)) == host)
                return "a title pool chunk";
        }
        std::uint64_t shader = 0, avail = 0;
        if (!write && title_va_aliases().range_of(address, shader, avail) && avail >= bytes) {
            std::uint64_t n = bytes, off = 0;
            gpu::Buffer* b = nullptr;
            if (context_.buffer_at(shader, n, b, off) && b == r.buffer && off == r.offset && n >= bytes)
                return "a mirrored window of title memory";
        }
        return nullptr;
    }
    void record(const CopyMemoryByAddress& c) {
        static std::atomic<std::uint64_t> copied{0}, refused{0};
        const auto refuse = [&](const char* why) {
            const std::uint64_t n = refused.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 8 || !(n & (n - 1)))
                std::fprintf(stderr, "[rt] d3d12-metal: CopyMemoryToMemoryX 0x%llx <- 0x%llx (%llu bytes) not replayed: %s "
                                     "(%llu refused, %llu copied so far)\n",
                             static_cast<unsigned long long>(c.dst_va), static_cast<unsigned long long>(c.src_va),
                             static_cast<unsigned long long>(c.bytes), why, static_cast<unsigned long long>(n),
                             static_cast<unsigned long long>(copied.load(std::memory_order_relaxed)));
            unsupported("CopyMemoryToMemoryX by address");
        };
        if (!c.bytes || c.dst_va > UINT64_MAX - c.bytes || c.src_va > UINT64_MAX - c.bytes) return refuse("an empty or wrapping range");
        Resolved s, d;
        if (!va(c.src_va, c.bytes, s, TitleVaAliases::root_view) || s.bytes < c.bytes || !s.buffer)
            return refuse("no GPU memory holds the whole source");
        if (!va(c.dst_va, c.bytes, d, TitleVaAliases::root_view) || d.bytes < c.bytes || !d.buffer)
            return refuse("no GPU memory holds the whole destination");
        const char* from = copy_end_kind(c.src_va, c.bytes, s, false);
        if (!from) return refuse("the memory found for the source is not the source address's own");
        const char* to = copy_end_kind(c.dst_va, c.bytes, d, true);
        if (!to) return refuse("the destination resolves to no memory the title reads back (not a resource, not title "
                               "memory in place or a pool chunk)");
        if (d.buffer == s.buffer && d.offset < s.offset + c.bytes && s.offset < d.offset + c.bytes)
            return refuse("source and destination overlap in one buffer");
        out_.copy_buffer(d.buffer, d.offset, s.buffer, s.offset, c.bytes);
        context_.stats().copies.fetch_add(1, std::memory_order_relaxed);
        const std::uint64_t n = copied.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 4 || !(n & (n - 1)))
            std::fprintf(stderr, "[rt] d3d12-metal: CopyMemoryToMemoryX 0x%llx <- 0x%llx (%llu bytes) replayed: destination "
                                 "%s, source %s (%llu copied so far)\n",
                         static_cast<unsigned long long>(c.dst_va), static_cast<unsigned long long>(c.src_va),
                         static_cast<unsigned long long>(c.bytes), to, from, static_cast<unsigned long long>(n));
    }

    using Work = MetalContext::Work;
    using Fate = MetalContext::Fate;
    void scene_dispatch(const char* name, bool recorded) {
        SceneProbe* s = context_.scene();
        if (!s) return;
        if (s->dispatch(name, recorded, out_, [this](ResourceId id) -> gpu::Texture* {
                const MetalBinding* b = binding(id, false);
                return b ? b->texture : nullptr;
            })) {
            rt_dirty_ = true;
            bound_compute_ = nullptr;
        }
    }
    void scene_draw(const Draw& draw, const char* name, Work work, bool recorded, const MetalGraphicsPipeline& p) {
        SceneProbe* s = context_.scene();
        if (!s) return;
        const auto of = [this](const TargetView& v, bool depth) {
            SceneProbe::Target t;
            const MetalBinding* b = v.resource ? binding(v.resource, false) : nullptr;
            if (!b || !b->texture) return t;
            const gpu::TextureDesc& d = b->texture->desc();
            const std::uint32_t view = v.format == ColorViewFormat::resource ? 0 : metal_format(static_cast<VkFormat>(v.format));
            t.id = v.resource;
            t.format = !depth && view ? view : d.format;
            t.width = std::max(1u, d.width >> v.mip);
            t.height = std::max(1u, d.height >> v.mip);
            t.mip = v.mip;
            t.layer = v.first_layer;
            t.depth = depth;
            return t;
        };
        SceneProbe::Target rts[8];
        std::uint32_t n = 0;
        if (draw.views) {
            n = std::min<std::uint32_t>(draw.views->render_target_count, 8);
            for (std::uint32_t i = 0; i < n; ++i) rts[i] = of(draw.views->render_targets[i], false);
        }
        const SceneProbe::Target depth = draw.depth.resource ? of(draw.depth, true) : SceneProbe::Target{};
        if (s->draw(rts, n, depth, name, MetalContext::work_name(work), recorded, out_, [this](ResourceId id) -> gpu::Texture* {
                const MetalBinding* b = binding(id, false);
                return b ? b->texture : nullptr;
            })) {
            rt_dirty_ = true;
            bound_compute_ = nullptr;
        }
        if (n) scene_tsharps(*s, rts, n, draw, p, recorded);
    }
    // GTA6RT_METAL_SCENE_PIXELS_TSHARPS=1: the T#s this draw's shaders can sample, noted for the probe. The sites are
    // the draw-index layouts' lookup sites (metal_draw_index.h) evaluated against the draw's user data and memory the
    // way the encode does (here also the constant-buffer-data ones); without a layout, every user-data word that
    // points at memory decoding as T#s gives the table the draw was bound with (at most 64 entries).
    void scene_tsharps(SceneProbe& s, const SceneProbe::Target* rts, std::uint32_t n, const Draw& draw,
                       const MetalGraphicsPipeline& p, bool recorded) {
        const Viewport& v = draw.viewport;
        const std::int32_t left = std::max<std::int32_t>(std::int32_t(std::floor(v.x)), std::int32_t(draw.scissor.left));
        const std::int32_t top = std::max<std::int32_t>(std::int32_t(std::floor(v.y)), std::int32_t(draw.scissor.top));
        const std::int32_t right = std::min<std::int32_t>(std::int32_t(std::ceil(v.x + v.width)), std::int32_t(draw.scissor.right));
        const std::int32_t bottom = std::min<std::int32_t>(std::int32_t(std::ceil(v.y + v.height)), std::int32_t(draw.scissor.bottom));
        SceneProbe::TsharpDraw d;
        if (!s.tsharps_wanted(rts, n, left, top, right, bottom, d.pixels)) return;
        d.pipeline = p.name ? p.name : "?";
        d.recorded = recorded;
        const std::uint32_t* user = draw.user_data.data();
        auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t words) { return draw_index_read(va, to, words); };
        draw_index::Table& table = draw_index::Table::get();
        if (table.on() && p.name) {
            std::vector<std::string> parts = draw_index::split(p.name, ',');
            for (std::string& part : parts)
                if (const std::size_t sp = part.find(" ("); sp != std::string::npos) part.resize(sp);
            const draw_index::Layout* by_stage[5] = {};
            if (!parts.empty()) by_stage[p.mesh ? 4 : 0] = table.find(parts[0]);
            if (parts.size() > 1) by_stage[1] = table.find(parts[1]);
            for (std::uint32_t stage = 0; stage < 5; ++stage) {
                const draw_index::Layout* l = by_stage[stage];
                if (!l) continue;
                for (std::size_t k = 0; k < l->slots.size() && d.slots.size() < 256; ++k) {
                    const draw_index::Slot& slot = l->slots[k];
                    if (slot.n != 8) continue;
                    SceneProbe::TsharpSlot t;
                    t.stage = stage;
                    t.slot = std::uint32_t(k);
                    t.cb_data = slot.buffer_data;
                    std::uint32_t key[8];
                    std::int64_t at = -1;
                    t.have = draw_index::slot_key_at(slot, user, p.code_base, read, key, at);
                    t.va = at;
                    if (t.have) std::copy(key, key + 8, t.words.begin());
                    else if (slot.block) t.reread = tsharp_reread(slot, user, p.code_base);
                    d.slots.push_back(t);
                }
            }
        }
        if (d.slots.empty()) {
            d.from_table = true;
            for (std::uint32_t i = 0; i < 32 && d.slots.size() < 64; ++i) {
                const std::uint64_t base = user[i] & ~3ull;
                if (base < 0x10000) continue;
                for (std::uint32_t e = 0; e < 64 && d.slots.size() < 64; ++e) {
                    gfx10::ImageWords w{};
                    gfx10::Image image;
                    if (!draw_index_read(base + 32ull * e, w.data(), 8) || !gfx10::decode(w, image) || !image.format ||
                        !image.address)
                        break;
                    SceneProbe::TsharpSlot t;
                    t.slot = std::uint32_t(d.slots.size());
                    t.table = i;
                    t.have = true;
                    t.words = w;
                    t.va = std::int64_t(base + 32ull * e);
                    d.slots.push_back(t);
                }
            }
        }
        s.note_tsharp_draw(std::move(d));
    }
    std::function<SceneProbe::TsharpReread()> tsharp_reread(const draw_index::Slot& slot, const std::uint32_t* user,
                                                            std::uint64_t code_base) {
        std::array<std::uint32_t, 32> ud;
        std::copy(user, user + 32, ud.begin());
        MetalContext* context = &context_;
        return [slot, ud, code_base, context]() {
            SceneProbe::TsharpReread r;
            auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t words) {
                const std::uint64_t bytes = 4ull * words;
                std::uint64_t got = bytes, off = 0;
                gpu::Buffer* b = nullptr;
                if (!context->buffer_at(va, got, b, off) || !b || got < bytes || !b->cpu_pointer()) return false;
                std::memcpy(to, static_cast<const std::uint8_t*>(b->cpu_pointer()) + off, std::size_t(bytes));
                return true;
            };
            if (!draw_index::run(slot.progs[0], ud.data(), code_base, read, r.lo)) r.failed = 1;
            else if (!draw_index::run(slot.progs[1], ud.data(), code_base, read, r.hi)) r.failed = 2;
            else if (!draw_index::run(slot.progs[2], ud.data(), code_base, read, r.off)) r.failed = 3;
            if (r.failed) return r;
            r.imm = slot.imm;
            r.at = draw_index::address(r.lo, r.hi, r.off, slot.imm);
            r.address = r.at >= 0;
            if (!r.address) return r;
            std::uint64_t got = 4ull * slot.n, off = 0;
            gpu::Buffer* b = nullptr;
            r.mapped = context->buffer_at(std::uint64_t(r.at), got, b, off) && b && got >= 4ull * slot.n;
            if (!r.mapped) return r;
            r.written = draw_index::Written::get().overlaps(b, off, 4ull * slot.n);
            r.cpu = b->cpu_pointer() != nullptr;
            if (!r.cpu) return r;
            r.have = read(std::uint64_t(r.at), r.words.data(), slot.n);
            for (std::uint32_t i = slot.n; i < 8; ++i) r.words[i] = draw_index::kNone;
            return r;
        };
    }
    static Fate pipeline_fate(const gpu::Pipeline* pl, const char*& why) {
        if (!pl) return Fate::library_pending;
        switch (pl->state()) {
        case gpu::PipelineState::failed: why = pl->error().c_str(); return Fate::metal_refused;
        case gpu::PipelineState::compiling:
        case gpu::PipelineState::queued: return Fate::compiling;
        default: return Fate::recorded;
        }
    }
    // GTA6RT_METAL_FORCE_SKIP=name,name (debug, off by default): these compute pipelines are treated as still
    // compiling, so a warm run reproduces a cold run's skip of exactly them (producer guard included).
    static bool forced_skip(const char* name) {
        static const std::vector<std::string> names = [] {
            std::vector<std::string> v;
            const char* e = std::getenv("GTA6RT_METAL_FORCE_SKIP");
            for (std::string t = e ? e : ""; !t.empty();) {
                const auto comma = t.find(',');
                v.push_back(t.substr(0, comma));
                t = comma == std::string::npos ? "" : t.substr(comma + 1);
            }
            return v;
        }();
        if (names.empty() || !name) return false;
        const std::string_view n(name);
        for (const auto& k : names)
            if (!k.empty() && n.size() >= k.size() && n.substr(n.size() - k.size()) == k) return true;
        return false;
    }
    Fate compute(std::uintptr_t id, MetalComputePipeline& p, const char*& why) {
        if (!context_.compute_pipeline(id, p)) {
            unsupported("Dispatch with an unknown compute pipeline");
            return Fate::pso_unknown;
        }
        if (forced_skip(p.name)) return Fate::compiling;
        if (p.refused) {
            why = p.name;
            return Fate::pso_refused;
        }
        if (!p.pipeline && p.ensure && p.ensure(p.owner)) context_.compute_pipeline(id, p);
        if (p.refused) {
            why = p.name;
            return Fate::pso_refused;
        }
        Fate f = pipeline_fate(p.pipeline, why);
        if (f == Fate::compiling && compute_waits()) {
            const auto t0 = std::chrono::steady_clock::now();
            const int watch = PipelineWaitWatch::get().begin("compute pass", p.name, p.pipeline);
            p.pipeline->wait();
            const auto d = std::chrono::steady_clock::now() - t0;
            PipelineWaitWatch::get().end(watch, p.pipeline, std::chrono::duration<double, std::milli>(d).count());
            note_pipeline_wait("compute", p.name, d);
            f = pipeline_fate(p.pipeline, why);
        }
        return f;
    }
    // GTA6RT_METAL_COMPUTE_WAIT (default on, 0: off): a compute pass whose pipeline is still compiling waits for it
    // instead of being skipped; a skipped pass can leave state the title writes once (world entry) wrong for the run.
    static bool compute_waits() {
        static const bool on = [] {
            const char* v = std::getenv("GTA6RT_METAL_COMPUTE_WAIT");
            return !v || std::strcmp(v, "0") != 0;
        }();
        return on;
    }
    static void note_pipeline_wait(const char* kind, const char* name, std::chrono::steady_clock::duration d) {
        static std::mutex m;
        static std::uint64_t waits[2] = {}, reported = 0;
        static double total_ms[2] = {}, longest_ms = 0;
        static std::string longest;
        static auto last = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(d).count();
        const int k = kind[0] == 'd';
        std::lock_guard lock(m);
        ++waits[k];
        total_ms[k] += ms;
        if (ms > longest_ms) longest_ms = ms, longest = name ? name : "?";
        const auto now = std::chrono::steady_clock::now();
        if (now - last < std::chrono::seconds(5) && reported) return;
        last = now;
        reported = waits[0] + waits[1];
        std::fprintf(stderr, "[rt] d3d12-metal: work that waited for its pipeline instead of being skipped "
                             "(GTA6RT_METAL_COMPUTE_WAIT / _DRAW_WAIT): compute %llu (%.0f ms), draws %llu (%.0f ms), "
                             "longest %.0f ms (%s)\n",
                     static_cast<unsigned long long>(waits[0]), total_ms[0], static_cast<unsigned long long>(waits[1]),
                     total_ms[1], longest_ms, longest.c_str());
    }
    // A compute pass skipped: into the per-pipeline report; one whose pipeline waits in the compile queue (a prebuild
    // queues at background priority) is moved up to demand, as the backend's own NotReady path does for draws.
    void compute_skipped(const MetalComputePipeline& p, bool indirect, Fate f) {
        const char* state = nullptr;
        if (f == Fate::compiling || f == Fate::library_pending) {
            if (!p.pipeline) {
                state = "no pipeline object yet";
            } else {
                const gpu::PipelineState s = p.pipeline->state();
                state = s == gpu::PipelineState::queued ? "queued" : s == gpu::PipelineState::compiling ? "compiling" : "other";
                if (s == gpu::PipelineState::queued) {
                    gpu::Pipeline* pl = p.pipeline;
                    context_.gpu().precompile(std::span<gpu::Pipeline* const>(&pl, 1), gpu::Priority::demand);
                }
            }
        }
        context_.note_compute_skip(p.name, indirect, f, state);
    }
    void set_compute(const MetalComputePipeline& p, const std::array<std::uint32_t, 32>& user_data) {
        if (p.pipeline != bound_compute_) {
            out_.set_compute_pipeline(p.pipeline);
            bound_compute_ = p.pipeline;
        }
        out_.set_user_data(0, user_data);
        out_.set_code_base(p.code_base);
        draw_index_words(p.name, true, false, false, user_data, p.code_base);
    }
    // GTA6RT_METAL_DRAW_INDEX=1 (metal_draw_index.h): the bound pipeline's draw-index words from its user data.
    void draw_index_words(const char* name, bool compute, bool mesh, bool split,
                          const std::array<std::uint32_t, 32>& user, std::uint64_t code_base) {
        if (!draw_index::Table::get().on()) return;
        draw_index_.encode(
            out_, name, compute, mesh, split, user.data(), code_base,
            [&](std::uint64_t va, std::uint32_t* to, std::uint32_t n) { return draw_index_read(va, to, n); },
            [](const DescriptorKey* keys, std::size_t n, std::uint32_t* out) { MetalBindless::lookup_current(keys, n, out); });
    }
    // What a shader reads at heap_base + va: a layer buffer the CPU maps (no title alias, pool view or title mapping,
    // which the GPU does not read there), and no bytes a GPU command of the layer wrote.
    bool draw_index_read(std::uint64_t va, std::uint32_t* to, std::uint32_t n) {
        const std::uint64_t bytes = 4ull * n;
        std::uint64_t got = bytes, off = 0;
        gpu::Buffer* b = nullptr;
        if (!context_.buffer_at(va, got, b, off) || !b || got < bytes || !b->cpu_pointer()) return false;
        if (draw_index::Written::get().overlaps(b, off, bytes)) {
            draw_index::Table::get().written_reads.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        std::memcpy(to, static_cast<const std::uint8_t*>(b->cpu_pointer()) + off, std::size_t(bytes));
        return true;
    }
    void draw_index_wrote(gpu::Buffer* b, std::uint64_t offset, std::uint64_t bytes) {
        if (!b || !draw_index::Table::get().on()) return;
        draw_index::Written::get().note(b, offset, bytes);
        draw_index_.written();
    }
    draw_index::Encoder draw_index_;
    // The producer guard (MetalContext::guard_mode): a compute pass not recorded marks the buffer ranges its
    // descriptor tables (any user-data word as a 32-bit table address, its first 1 KiB decoded as V#s) and
    // root pointers (a word pair resolving to a known buffer: from there to the buffer's end) name; when none, the
    // indirect work after it in this list is skipped instead.
    void producer_skipped(const char* name, Fate fate, const std::array<std::uint32_t, 32>& user_data) {
        if (fate == Fate::compiling || fate == Fate::library_pending) context_.note_compute_not_ready();
        if (MetalContext::guard_mode() != MetalContext::GuardMode::producers) return;
        std::uint32_t tables = 0, pointers = 0;
        for (std::uint32_t i = 0; i < 32; ++i) {
            const std::uint64_t t = user_data[i] & ~3ull;
            if (t < 0x10000) continue;
            std::uint32_t words[256] = {};
            if (read_va(t, words, sizeof words) || read_va(t, words, 64 * 4))
                for (int k = 0; k < 256; k += 4) {
                    gfx10::BufferWords bw{words[k], words[k + 1], words[k + 2], words[k + 3]};
                    gfx10::Buffer v{};
                    if (!gfx10::decode(bw, v) || !v.num_records) continue;
                    const std::uint64_t base = std::uint64_t(std::int64_t(v.address << 16) >> 16);
                    const std::uint64_t bytes = v.stride ? std::uint64_t(v.stride) * v.num_records : v.num_records;
                    if (base < 0x10000 || !bytes || bytes > (1ull << 32)) continue;
                    context_.note_unproduced(base, base + bytes, name, false);
                    ++tables;
                }
            const std::uint64_t a = user_data[i] | (i + 1 < 32 ? std::uint64_t(user_data[i + 1]) << 32 : 0);
            ResourceId id = 0;
            std::uint64_t start = 0, size = 0;
            if (context_.buffer_resource_at(a, 4, id, start, size, {})) {
                context_.note_unproduced(a, start + size, name, true);
                ++pointers;
            }
        }
        context_.note_guard_pass(tables, pointers);
        if (!tables && !pointers) list_unknown_producer_ = name ? name : "?";
        static std::atomic<int> shown{0};
        if (context_.gpu_debug() && shown.fetch_add(1) < 6) {
            std::string text;
            char t[96];
            for (std::uint32_t i = 0; i < 32; ++i) {
                std::uint64_t n = 4;
                gpu::Buffer* b = nullptr;
                std::uint64_t off = 0;
                const bool known = (user_data[i] & ~3u) >= 0x10000 && context_.buffer_at(user_data[i] & ~3u, n, b, off) && b;
                std::snprintf(t, sizeof t, " %x%s", user_data[i], known ? (b->cpu_pointer() ? "(cpu)" : "(gpu)") : "");
                text += t;
            }
            std::fprintf(stderr, "[rt] d3d12-metal: guard: %s skipped (%s), %u table and %u pointer ranges; user data%s\n",
                         name ? name : "?", MetalContext::fate_name(fate), tables, pointers, text.c_str());
        }
    }
    Fate guard(ResourceId args, std::uint64_t args_offset, std::uint64_t args_bytes, ResourceId count,
               std::uint64_t count_offset, const char*& why) {
        switch (MetalContext::guard_mode()) {
        case MetalContext::GuardMode::off: return Fate::recorded;
        case MetalContext::GuardMode::window:
            return context_.producers_settling() ? Fate::producer_not_ready : Fate::recorded;
        case MetalContext::GuardMode::producers: break;
        }
        const auto unproduced = [&](ResourceId id, std::uint64_t offset, std::uint64_t bytes, bool& pointer) -> const char* {
            const MetalBinding* b = id ? binding(id, false) : nullptr;
            if (!b || !b->va) return nullptr;
            return context_.unproduced(b->va + offset, b->va + offset + std::max<std::uint64_t>(bytes, 4), &pointer);
        };
        bool pointer = false;
        const char* by = unproduced(args, args_offset, args_bytes, pointer);
        if (!by && count) by = unproduced(count, count_offset, 4, pointer);
        if (by) {
            guard_why_ = std::string(pointer ? "a root pointer of " : "a table of ") + by;
            why = guard_why_.c_str();
            return Fate::producer_not_ready;
        }
        if (list_unknown_producer_) {
            guard_why_ = std::string("earlier in the list, tables unknown: ") + list_unknown_producer_;
            why = guard_why_.c_str();
            return Fate::producer_not_ready;
        }
        return Fate::recorded;
    }
    // What a capture may read, in this order: a layer buffer (the arena included), a title range the alias table maps
    // to a layer buffer, title-pool memory (xmem's pool view), a title range the layer registered. capture_mapped says
    // how many bytes from va on one of them proves (0: none, never read); capture_read reads only through the same.
    struct CaptureTitles {
        std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
        bool loaded = false;
    };
    static std::uint64_t capture_pool(std::uint64_t va, std::uint64_t want, std::uint8_t* to) {
        std::uint64_t got = 0;
        for (int k = 0; got < want && k < 4096; ++k) {
            void* host = nullptr;
            std::uint64_t run = 0;
            if (!::rt::xmem::title_pool_view(va + got, &host, &run) || !host || !run) break;
            run = std::min(run, want - got);
            if (to) std::memcpy(to + got, host, std::size_t(run));
            got += run;
        }
        return got;
    }
    std::uint64_t capture_mapped(std::uint64_t va, std::uint64_t want, CaptureTitles& t) {
        if (!va || !want || va >= (1ull << 47) || want > (1ull << 40)) return 0;
        std::uint64_t n = want, off = 0;
        gpu::Buffer* b = nullptr;
        if (context_.buffer_at(va, n, b, off) && b && n) return n;
        std::uint64_t shader = 0, avail = 0;
        if (title_va_aliases().range_of(va, shader, avail) && shader != va) {
            n = std::min(want, avail);
            if (context_.buffer_at(shader, n, b, off) && b && n) return n;
        }
        if (const std::uint64_t pool = capture_pool(va, want, nullptr)) return pool;
        if (!t.loaded) t.ranges = title_va_aliases().title_memory_ranges(), t.loaded = true;
        auto it = std::upper_bound(t.ranges.begin(), t.ranges.end(), std::pair<std::uint64_t, std::uint64_t>(va, ~0ull));
        if (it == t.ranges.begin()) return 0;
        --it;
        return va >= it->first && va < it->second ? std::min(want, it->second - va) : 0;
    }
    bool capture_read(std::uint64_t va, std::uint8_t* to, std::uint64_t bytes, CaptureTitles& t) {
        const auto from_buffer = [&](std::uint64_t at, bool& found) {
            std::uint64_t n = bytes, off = 0;
            gpu::Buffer* b = nullptr;
            found = context_.buffer_at(at, n, b, off) && b && n;
            if (!found || n < bytes || !b->cpu_pointer()) return false;
            std::memcpy(to, static_cast<const std::uint8_t*>(b->cpu_pointer()) + off, std::size_t(bytes));
            return true;
        };
        bool found = false;
        const bool ok = from_buffer(va, found);
        if (found) return ok;
        std::uint64_t shader = 0, avail = 0;
        if (title_va_aliases().range_of(va, shader, avail) && shader != va && avail >= bytes) {
            if (from_buffer(shader, found)) return true;
            if (found) return false;
        }
        if (capture_pool(va, bytes, nullptr) >= bytes) return capture_pool(va, bytes, to) >= bytes;
        if (capture_mapped(va, bytes, t) < bytes) return false;
        mach_vm_size_t got = 0;
        return mach_vm_read_overwrite(mach_task_self(), va, bytes, mach_vm_address_t(to), &got) == KERN_SUCCESS &&
               got == bytes;
    }
    // GTA6RT_METAL_MS_CAPTURE: the textures a mesh draw's tables name are taken only when the reflection of its object
    // or mesh stage binds something besides the push block (a lookup table): known only once the pipeline has a plan.
    static bool capture_textures_reached(const MetalGraphicsPipeline& p) {
        if (!p.mesh) return true;
        const gpu::PipelineReflection& r = p.mesh->reflection();
        bool any = false;
        for (const gpu::BindingPlanEntry& e : r.plan) {
            if (e.stage != 3 && e.stage != 4) continue;
            any = true;
            if (e.what != gpu::BindingPlanEntry::What::push_block) return true;
        }
        return !any;
    }
    // GTA6RT_METAL_CS_CAPTURE=<dir>:<label substring>[,<substring>...] (off by default): the first
    // GTA6RT_METAL_CS_CAPTURE_MAX (4) recorded dispatches of each matching compute pipeline, 3 s apart and from
    // GTA6RT_METAL_CS_CAPTURE_AFTER_S after the first matching dispatch, are written to <dir> as the
    // CPU sees title memory at encode (the layer's buffers, else the title's own mapping of the VA): user data, group
    // counts (an indirect dispatch's first record), every user-data word read as a table (up to 64 KiB) and the ranges
    // of the buffer V#s in those tables (up to 16 MiB each, 256 MiB a capture). Input of
    // port/shaderc_msl/tools/cspeed_ab.mm (offline A/B and timing on real inputs).
    // GTA6RT_METAL_CS_CAPTURE_GPU=1: the layer buffers among those ranges (and an indirect dispatch's record) are
    // copied on the GPU right before the dispatch and written ~3 s later, so GPU-produced inputs are what it read.
    void cs_capture(const char* name, const std::array<std::uint32_t, 32>& user_data, std::uint32_t x, std::uint32_t y,
                    std::uint32_t z, bool indirect, gpu::Buffer* args = nullptr, std::uint64_t args_offset = 0) {
        struct Config {
            std::string dir;
            std::vector<std::string> names;
            int max = 4;
        };
        static const Config cfg = [] {
            Config c;
            const char* v = std::getenv("GTA6RT_METAL_CS_CAPTURE");
            if (!v || !*v) return c;
            std::string s = v;
            const auto colon = s.find(':');
            if (colon == std::string::npos) return c;
            c.dir = s.substr(0, colon);
            for (std::string t = s.substr(colon + 1); !t.empty();) {
                const auto comma = t.find(',');
                if (comma) c.names.push_back(t.substr(0, comma));
                t = comma == std::string::npos ? "" : t.substr(comma + 1);
            }
            if (const char* m = std::getenv("GTA6RT_METAL_CS_CAPTURE_MAX")) c.max = std::max(1, std::atoi(m));
            return c;
        }();
        if (cfg.names.empty() || !name) return;
        const std::string label(name);
        const auto hit = std::find_if(cfg.names.begin(), cfg.names.end(),
                                      [&](const std::string& k) { return label.find(k) != std::string::npos; });
        if (hit == cfg.names.end()) return;
        static std::mutex mutex;
        static std::unordered_map<std::string, std::pair<int, double>> taken;
        static const double after_s = [] {
            const char* a = std::getenv("GTA6RT_METAL_CS_CAPTURE_AFTER_S");
            return a ? std::atof(a) : 0.0;
        }();
        static const auto t0 = std::chrono::steady_clock::now();
        const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (now < after_s) return;
        if (!capture::frames_flowing(context_.stats().presents.load(std::memory_order_relaxed))) return;
        int index = 0;
        {
            std::lock_guard lock(mutex);
            auto& [n, last] = taken[*hit];
            if (n >= cfg.max || (n && now - last < 3.0)) return;
            index = n++;
            last = now;
        }
        std::string kernel = label.substr(0, label.find(' '));
        kernel = kernel.substr(kernel.rfind('/') + 1);
        bool reach_known = false;
        auto c = std::make_shared<capture::MeshCapture>();
        c->label = label;
        c->user_data = user_data;
        c->grid = {x, y, z};
        c->indirect = indirect;
        c->words = capture::reach_words(kernel, reach_known);
        c->flags = (reach_known ? capture::kFlagReachFile : 0) | (capture::range_prefix() ? capture::kFlagRangePrefix : 0) |
                   (capture::dedup_on() ? capture::kFlagDedup : 0);
        static const bool on_gpu = [] {
            const char* g = std::getenv("GTA6RT_METAL_CS_CAPTURE_GPU");
            return g && *g && *g != '0';
        }();
        CaptureTitles titles;
        c->tables = capture::collect_regions(
            user_data, c->words, c->regions, capture::range_cap_bytes(), capture::range_prefix(),
            capture::capture_cap_bytes(), c->stats,
            [&](std::uint64_t va, std::uint64_t n) { return capture_mapped(va, n, titles); },
            [&](std::uint64_t va, std::uint64_t n) {
                std::uint64_t m = n, off = 0;
                gpu::Buffer* b = nullptr;
                return on_gpu && context_.buffer_at(va, m, b, off) && b && m >= n;
            },
            [&](std::uint64_t va, std::uint8_t* to, std::uint64_t n) { return capture_read(va, to, n, titles); });
        std::uint64_t total = 0, at = 0;
        for (capture::Region& r : c->regions) {
            total += r.size;
            if (r.staged >= 0) r.staged = std::int64_t(at), at += (r.size + 255) & ~255ull;
        }
        std::string file = label.substr(0, label.find(' '));
        std::replace(file.begin(), file.end(), '/', '_');
        file = cfg.dir + "/" + file + "_" + std::to_string(index) + ".cap";
        if (!capture::reserve(total)) {
            std::fprintf(stderr, "[rt] d3d12-metal: cs capture %s not made: GTA6RT_METAL_CAPTURE_TOTAL_MB reached\n",
                         file.c_str());
            return;
        }
        if (capture::cs_textures_on()) {
            std::vector<capture::Span> spans;
            for (std::uint32_t r = 0; r < c->tables; ++r) spans.push_back({c->regions[r].bytes.data(), c->regions[r].bytes.size()});
            capture_textures(spans, file.substr(0, file.size() - 4) + ".tex");
        }
        const std::int64_t args_at = on_gpu && args ? std::int64_t(at) : -1;
        if (args_at >= 0) at += 256;
        if (at) {
            gpu::BufferDesc bd;
            bd.size = at;
            bd.memory = gpu::MemoryKind::readback;
            bd.usage = gpu::usage::copy;
            bd.label = "cs capture";
            std::unique_ptr<gpu::Buffer> rb = context_.gpu().create_buffer(bd);
            if (!rb || !rb->cpu_pointer()) {
                capture::unreserve(total);
                std::fprintf(stderr, "[rt] d3d12-metal: cs capture %s not made: no readback buffer\n", file.c_str());
                return;
            }
            c->readback = std::move(rb);
            barrier_all(d3d12_state::unordered_access, d3d12_state::copy_source);
            for (const capture::Region& r : c->regions) {
                if (r.staged < 0) continue;
                std::uint64_t n = r.size, off = 0;
                gpu::Buffer* b = nullptr;
                if (context_.buffer_at(r.va, n, b, off) && b) out_.copy_buffer(c->readback.get(), std::uint64_t(r.staged), b, off, r.size);
            }
            if (args_at >= 0) out_.copy_buffer(c->readback.get(), std::uint64_t(args_at), args, args_offset, 12);
            barrier_all(d3d12_state::copy_source, d3d12_state::unordered_access);
        }
        c->reserved = total;
        auto write = [c, file, args_at](bool gpu_done) {
            const auto* rb = c->readback ? static_cast<const std::uint8_t*>(c->readback->cpu_pointer()) : nullptr;
            if (c->readback && !gpu_done) {
                capture::unreserve(c->reserved);
                std::fprintf(stderr, "[rt] d3d12-metal: cs capture %s not written: its submission failed\n", file.c_str());
                return;
            }
            std::size_t staged = 0;
            for (capture::Region& r : c->regions)
                if (r.staged >= 0 && rb) r.bytes.assign(rb + r.staged, rb + r.staged + r.size), ++staged;
            if (rb && args_at >= 0) std::memcpy(c->grid.data(), rb + args_at, 12);
            std::uint64_t reused = 0;
            const bool ok = capture::write_cs(file, *c, &reused);
            capture::unreserve(reused);
            c->readback.reset();
            std::fprintf(stderr, "[rt] d3d12-metal: cs capture %s%s: %ux%ux%u%s, %u tables (%u through a 48-bit word pair), "
                                 "%zu buffers (%zu read on the GPU before the dispatch, %u in part), %u candidates not "
                                 "proven memory (not read), %.1f MiB (new on disk %.1f MiB)\n",
                         file.c_str(), ok ? "" : " WRITE FAILED", c->grid[0], c->grid[1], c->grid[2],
                         c->indirect ? " (indirect, first record)" : "", c->tables, c->stats.pairs,
                         c->regions.size() - c->tables, staged, c->stats.partial, c->stats.unproven,
                         double(c->reserved) / 1048576.0, double(c->reserved - std::min(reused, c->reserved)) / 1048576.0);
            capture::budget().finished.fetch_add(1);
        };
        if (c->readback) {
            std::shared_ptr<capture::Flight> flight = capture::track("cs " + file, 0);
            capture::after_gpu(
                [write, flight](bool done) {
                    capture::settle(flight, done);
                    std::thread([write, done] { write(done); }).detach();
                },
                flight);
        } else {
            std::thread([write] { write(true); }).detach();
        }
    }

    // capture::plan_textures over `tables`, copied on the GPU here (before the dispatch or draw), written to `path`.
    void capture_textures(const std::vector<capture::Span>& tables, const std::string& path) {
        std::shared_ptr<capture::TexJob> job = capture::plan_textures(context_.gpu(), tables);
        if (job->readback) {
            barrier_all(d3d12_state::unordered_access, d3d12_state::copy_source);
            capture::record_texture_copies(out_, *job);
            barrier_all(d3d12_state::copy_source, d3d12_state::unordered_access);
        }
        job->flight = capture::track("textures " + path, job->staged);
        std::fprintf(stderr, "[rt] d3d12-metal: capture textures %s: encoded: %s\n", path.c_str(),
                     capture::tex_summary(*job).c_str());
        capture::after_gpu([job, path](bool done) { capture::finish_textures(job, path, done); }, job->flight);
    }

    // GTA6RT_METAL_MS_CAPTURE (metal_capture.h): one draw of a listed mesh pipeline, everything it reads copied on the
    // GPU right before it. `a`: its indirect arguments (the first records and the count word are copied too).
    void ms_capture(const Draw& draw, const MetalGraphicsPipeline& p, const IndirectDrawArgs* a) {
        const capture::Taken taken = capture::mesh_take(p.name, context_.stats().presents.load(std::memory_order_relaxed));
        if (taken.index < 0) return;
        const auto encode_start = std::chrono::steady_clock::now();
        auto c = std::make_shared<capture::MeshCapture>();
        c->label = p.name;
        c->path = capture::file_stem(capture::mesh_config().dir, taken.name, taken.index);
        c->user_data = draw.user_data;
        c->grid = {draw.count, draw.instances, draw.first};
        c->indirect = a != nullptr;
        c->split = p.split;
        c->code_base = p.code_base;
        bool reach_known = false;
        c->words = capture::reach_words(taken.name, reach_known);
        const bool textures_reached = capture_textures_reached(p);
        c->flags = (reach_known ? capture::kFlagReachFile : 0) | (textures_reached ? 0 : capture::kFlagNoTextureReach) |
                   (capture::range_prefix() ? capture::kFlagRangePrefix : 0) | (capture::dedup_on() ? capture::kFlagDedup : 0);
        CaptureTitles titles;
        c->tables = capture::collect_regions(
            draw.user_data, c->words, c->regions, capture::range_cap_bytes(), capture::range_prefix(),
            capture::capture_cap_bytes(), c->stats,
            [&](std::uint64_t va, std::uint64_t n) { return capture_mapped(va, n, titles); },
            [&](std::uint64_t va, std::uint64_t bytes) {
                std::uint64_t n = bytes, off = 0;
                gpu::Buffer* b = nullptr;
                return context_.buffer_at(va, n, b, off) && b && n >= bytes;
            },
            [&](std::uint64_t va, std::uint8_t* to, std::uint64_t bytes) { return capture_read(va, to, bytes, titles); });
        std::uint64_t at = 0;
        for (capture::Region& r : c->regions)
            if (r.staged >= 0) r.staged = std::int64_t(at), at += (r.size + 255) & ~255ull;
        Resolved args, count;
        if (a) {
            c->stride = a->stride, c->max_count = a->max_count, c->has_count = a->count_buffer != 0;
            c->args_bytes = std::uint32_t(std::min<std::uint64_t>(std::uint64_t(a->stride) * std::min(a->max_count, 16u), 4096));
            if (c->args_bytes && buffer_of(a->argument_buffer, a->argument_offset, c->args_bytes, args))
                c->args_staged = std::int64_t(at), at += (c->args_bytes + 255) & ~255ull;
            if (a->count_buffer && buffer_of(a->count_buffer, a->count_offset, 4, count))
                c->count_staged = std::int64_t(at), at += 256;
        }
        std::uint64_t bytes = 0;
        for (const capture::Region& r : c->regions) bytes += r.size;
        bytes += c->args_bytes;
        if (bytes > capture::inflight_cap())
            return capture::mesh_give_back(taken, "larger than GTA6RT_METAL_CAPTURE_INFLIGHT_MB", false);
        if (!capture::reserve(bytes)) return capture::mesh_give_back(taken, "GTA6RT_METAL_CAPTURE_TOTAL_MB reached", false);
        if (!capture::enter_flight(bytes)) {
            capture::unreserve(bytes);
            return capture::mesh_give_back(taken, "GTA6RT_METAL_CAPTURE_INFLIGHT_MB held by captures not yet written", true);
        }
        c->reserved = bytes;
        if (at) {
            gpu::BufferDesc bd;
            bd.size = at;
            bd.memory = gpu::MemoryKind::readback;
            bd.usage = gpu::usage::copy;
            bd.label = "mesh capture";
            std::unique_ptr<gpu::Buffer> rb = context_.gpu().create_buffer(bd);
            if (!rb || !rb->cpu_pointer()) {
                capture::unreserve(bytes);
                capture::leave_flight(bytes);
                return capture::mesh_give_back(taken, "no readback buffer", false);
            }
            c->readback = std::move(rb);
        }
        if (capture::mesh_config().textures && textures_reached) {
            std::vector<capture::Span> spans;
            for (std::uint32_t r = 0; r < c->tables; ++r) spans.push_back({c->regions[r].bytes.data(), c->regions[r].bytes.size()});
            c->tex = capture::plan_textures(context_.gpu(), spans);
        } else {
            std::lock_guard lock(capture::hooks().mutex);
            if (capture::hooks().info) c->info = capture::hooks().info();
        }
        if (c->tex) c->info = c->tex->info;
        barrier_all(d3d12_state::unordered_access, d3d12_state::copy_source);
        for (const capture::Region& r : c->regions) {
            if (r.staged < 0) continue;
            std::uint64_t n = r.size, off = 0;
            gpu::Buffer* b = nullptr;
            if (context_.buffer_at(r.va, n, b, off) && b) out_.copy_buffer(c->readback.get(), std::uint64_t(r.staged), b, off, r.size);
        }
        if (c->args_staged >= 0) out_.copy_buffer(c->readback.get(), std::uint64_t(c->args_staged), args.buffer, args.offset, c->args_bytes);
        if (c->count_staged >= 0) out_.copy_buffer(c->readback.get(), std::uint64_t(c->count_staged), count.buffer, count.offset, 4);
        if (c->tex) capture::record_texture_copies(out_, *c->tex);
        barrier_all(d3d12_state::copy_source, d3d12_state::unordered_access);
        const std::uint64_t tex_bytes = c->tex ? c->tex->staged : 0;
        c->flight = capture::track(c->path, c->reserved + tex_bytes);
        std::size_t staged = 0;
        for (const capture::Region& r : c->regions) staged += r.staged >= 0;
        std::fprintf(stderr, "[rt] d3d12-metal: mesh capture %s: encoded in %.1f ms (%u tables, %u through a 48-bit word "
                             "pair, %zu ranges, %zu on the GPU, %.1f MiB; user-data words %08x%s; %u candidates not "
                             "proven memory); textures: %s; written when its command buffer completes\n",
                     c->path.c_str(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - encode_start).count(),
                     c->tables, c->stats.pairs, c->regions.size() - c->tables, staged, double(c->reserved) / 1048576.0,
                     c->words, reach_known ? " (reach file)" : "", c->stats.unproven,
                     c->tex ? capture::tex_summary(*c->tex).c_str()
                            : textures_reached ? "off" : "none reachable (no table binding in the mesh stage's reflection)");
        capture::after_gpu([c](bool done) { capture::finish_mesh(c, done); }, c->flight);
    }

    // GTA6RT_METAL_STALE_PROBE=<part of a pipeline name>[,...] (diagnostic): the T#s in the first 256 bytes of each
    // table a matching dispatch names, asked of the device's title-texture registry: is the copy the GPU samples older
    // than the title's bytes at encode? The first 600 dispatches in full, and a tally every 5 s.
    void stale_probe(const char* name, const std::array<std::uint32_t, 32>& user_data) {
        static const std::vector<std::string> parts = [] {
            std::vector<std::string> out;
            const char* v = std::getenv("GTA6RT_METAL_STALE_PROBE");
            for (std::string s = v ? v : ""; !s.empty();) {
                const auto comma = s.find(',');
                if (comma) out.push_back(s.substr(0, comma));
                s = comma == std::string::npos ? "" : s.substr(comma + 1);
            }
            return out;
        }();
        if (parts.empty() || !name) return;
        if (std::none_of(parts.begin(), parts.end(), [&](const std::string& p) { return std::strstr(name, p.c_str()); }))
            return;
        using C = MetalContext::TitleCopy;
        static const char* const kinds[] = {"none", "fresh", "stale", "busy", "in place", "gpu-written"};
        std::uint64_t counts[6] = {};
        std::string detail;
        for (std::uint32_t i = 0; i < 32; ++i) {
            const std::uint64_t table = user_data[i] & ~3ull;
            if (table < 0x10000) continue;
            std::uint32_t words[64] = {};
            if (!read_va(table, words, sizeof words)) continue;
            for (std::uint32_t k = 0; k + 8 <= 64; k += 4) {
                gfx10::ImageWords iw{words[k], words[k + 1], words[k + 2], words[k + 3],
                                     words[k + 4], words[k + 5], words[k + 6], words[k + 7]};
                gfx10::Image img{};
                if (!gfx10::is_image(iw) || !gfx10::decode(iw, img) || !img.address) continue;
                std::uint64_t fills = 0, age_us = 0;
                const C c = context_.title_copy(img.address, fills, age_us);
                ++counts[int(c)];
                if (c == C::none || detail.size() > 600) continue;
                char t[160];
                std::snprintf(t, sizeof t, " s%u+0x%x 0x%llx %ux%u fmt %u: %s (%llu fills, last %.1f ms ago);", i,
                              k * 4, static_cast<unsigned long long>(img.address), img.width, img.height, img.format,
                              kinds[int(c)], static_cast<unsigned long long>(fills), double(age_us) / 1000.0);
                detail += t;
            }
        }
        static std::mutex m;
        static std::uint64_t dispatches = 0, total[6] = {}, shown = 0, since[6] = {}, since_dispatches = 0;
        static auto last = std::chrono::steady_clock::now();
        std::lock_guard lock(m);
        ++dispatches, ++since_dispatches;
        for (int j = 0; j < 6; ++j) total[j] += counts[j], since[j] += counts[j];
        const auto now = std::chrono::steady_clock::now();
        if (shown < 600) {
            ++shown;
            const char* q = queue_ == gpu::QueueType::compute ? "compute" : queue_ == gpu::QueueType::copy ? "copy" : "direct";
            std::fprintf(stderr, "[rt] d3d12-metal: stale probe %s (%s queue, encoded t=%.3f):%s\n", name, q,
                         std::chrono::duration<double>(now.time_since_epoch()).count(),
                         detail.empty() ? " no title copy" : detail.c_str());
        }
        if (now - last < std::chrono::seconds(5)) return;
        last = now;
        std::fprintf(stderr, "[rt] d3d12-metal: stale probe tally (%s): last 5 s %llu dispatches: fresh %llu, stale %llu, "
                             "busy %llu, in place %llu; all %llu dispatches: fresh %llu, stale %llu, busy %llu\n",
                     parts.front().c_str(), static_cast<unsigned long long>(since_dispatches),
                     static_cast<unsigned long long>(since[1]), static_cast<unsigned long long>(since[2]),
                     static_cast<unsigned long long>(since[3]), static_cast<unsigned long long>(since[4]),
                     static_cast<unsigned long long>(dispatches), static_cast<unsigned long long>(total[1]),
                     static_cast<unsigned long long>(total[2]), static_cast<unsigned long long>(total[3]));
        since_dispatches = 0;
        for (auto& s : since) s = 0;
    }

    // GTA6RT_METAL_CS_XBUF=<pipeline>[,<pipeline>...] (off): compute pipelines whose library is an x_buf_push row
    // (shaderc_msl/tools/tgm_cs.py: the wave64 exchange buffer moved out of threadgroup memory) get, for each direct
    // dispatch, a scratch buffer of (2 L + 6 ceil(L / 64) + 7) words a workgroup for L threads, living as long as the
    // submission: its GPU address in user data dwords 30-31, the group count in 28, a check word in 29. Indirect
    // dispatches of such a pipeline are skipped and counted (the group count is not known when they are encoded).
    static const std::vector<std::string>& xbuf_names() {
        static const std::vector<std::string> names = [] {
            std::vector<std::string> v;
            const char* e = std::getenv("GTA6RT_METAL_CS_XBUF");
            for (std::string t = e ? e : ""; !t.empty();) {
                const auto comma = t.find(',');
                if (comma) v.push_back(t.substr(0, comma));
                t = comma == std::string::npos ? "" : t.substr(comma + 1);
            }
            return v;
        }();
        return names;
    }
    static bool xbuf_listed(const char* name) {
        const auto& names = xbuf_names();
        return !names.empty() && name && std::find(names.begin(), names.end(), std::string_view(name)) != names.end();
    }
    const char* xbuf_scratch(const MetalComputePipeline& p, std::uint32_t x, std::uint32_t y, std::uint32_t z,
                             std::array<std::uint32_t, 32>& user_data) {
        if (!xbuf_listed(p.name)) return nullptr;
        if (!temps_ || !p.pipeline) return "x_buf scratch: no submission buffers";
        const auto t = p.pipeline->threads();
        const std::uint64_t lanes = std::uint64_t(t[0]) * t[1] * t[2];
        const std::uint64_t words = 2 * lanes + 6 * ((lanes + 63) / 64) + 7;
        const std::uint64_t groups = std::uint64_t(x) * y * z;
        if (!lanes || !groups || groups > 0xffffffffull || words * 4 * groups > (256ull << 20))
            return "x_buf scratch: no threads or over 256 MiB";
        gpu::BufferDesc bd;
        bd.size = words * 4 * groups;
        bd.memory = gpu::MemoryKind::device_local;
        bd.usage = gpu::usage::unordered_access;
        bd.label = "cs x_buf scratch";
        auto buffer = context_.gpu().create_buffer(bd);
        const std::uint64_t a = buffer ? buffer->host_gpu_address() : 0;
        if (!a) return "x_buf scratch: no buffer";
        user_data[28] = std::uint32_t(groups);
        user_data[30] = std::uint32_t(a);
        user_data[31] = std::uint32_t(a >> 32);
        user_data[29] = 0x7467A11Fu ^ user_data[30] ^ user_data[31] ^ std::uint32_t(words);
        temps_->push_back(std::move(buffer));
        static std::atomic<std::uint64_t> uses{0};
        const std::uint64_t n = ++uses;
        if (n <= 8 || !(n & (n - 1)))
            std::fprintf(stderr, "[rt] d3d12-metal: x_buf scratch for %s: %llu groups x %llu words (%llu dispatches so far)\n",
                         p.name, static_cast<unsigned long long>(groups), static_cast<unsigned long long>(words),
                         static_cast<unsigned long long>(n));
        return nullptr;
    }

    void record(const Dispatch& c) {
        auto& st = context_.stats();
        MetalComputePipeline p;
        const char* why = nullptr;
        const Fate fate = compute(c.pipeline, p, why);
        scene_dispatch(p.name, fate == Fate::recorded);
        if (const Fate f = fate; f != Fate::recorded) {
            st.dispatches_skipped.fetch_add(1, std::memory_order_relaxed);
            producer_skipped(p.name, f, c.user_data);
            compute_skipped(p, false, f);
            context_.note_work(Work::dispatch, f, why);
            if (MetalContext::census_on()) context_.note_census(p.name, "dispatch-skipped");
            return;
        }
        std::array<std::uint32_t, 32> user_data = c.user_data;
        if (const char* no = xbuf_scratch(p, c.x, c.y, c.z, user_data)) {
            st.dispatches_skipped.fetch_add(1, std::memory_order_relaxed);
            context_.note_work(Work::dispatch, Fate::not_implemented, no);
            return;
        }
        context_.note_work(Work::dispatch, Fate::recorded);
        if (MetalContext::census_on()) context_.note_census(p.name, "dispatch");
        stale_probe(p.name, c.user_data);
        cs_capture(p.name, c.user_data, c.x, c.y, c.z, false);
        set_compute(p, user_data);
        out_.dispatch(c.x, c.y, c.z);
        st.dispatches.fetch_add(1, std::memory_order_relaxed);
    }

    void record(const ExecuteIndirect& c) {
        auto& st = context_.stats();
        if (c.kind != IndirectKind::dispatch) {
            context_.note_work(Work::indirect_uncaptured, Fate::not_implemented);
            return unsupported("ExecuteIndirect draw without captured draw state");
        }
        MetalComputePipeline p;
        const char* why = nullptr;
        Fate f = c.pipeline ? compute(c.pipeline, p, why) : Fate::pso_unknown;
        scene_dispatch(p.name, f == Fate::recorded);
        if (f != Fate::recorded) producer_skipped(p.name, f, c.user_data);
        else f = guard(c.argument_buffer, c.argument_offset, std::uint64_t(c.stride) * c.max_count, c.count_buffer,
                       c.count_offset, why);
        if (f != Fate::recorded) {
            st.dispatches_skipped.fetch_add(1, std::memory_order_relaxed);
            compute_skipped(p, true, f);
            context_.note_work(Work::indirect_dispatch, f, why);
            return;
        }
        if (xbuf_listed(p.name)) {
            st.dispatches_skipped.fetch_add(1, std::memory_order_relaxed);
            context_.note_work(Work::indirect_dispatch, Fate::not_implemented,
                               "x_buf scratch: an indirect dispatch (group count not known at encode)");
            return;
        }
        gpu::IndirectDesc d;
        if (!indirect(gpu::IndirectKind::dispatch, c.stride, c.max_count, c.argument_buffer, c.argument_offset,
                      c.count_buffer, c.count_offset, d)) {
            context_.note_work(Work::indirect_dispatch, Fate::arguments_unknown);
            return unsupported("ExecuteIndirect with an unknown argument or count buffer");
        }
        context_.note_work(Work::indirect_dispatch, Fate::recorded);
        stale_probe(p.name, c.user_data);
        static const bool capture_on = std::getenv("GTA6RT_METAL_CS_CAPTURE") != nullptr;
        if (const MetalBinding* ab = capture_on ? binding(c.argument_buffer, false) : nullptr; ab && ab->va) {
            std::uint32_t g[3] = {};
            if (read_va(ab->va + c.argument_offset, g, sizeof g))
                cs_capture(p.name, c.user_data, g[0], g[1], g[2], true, d.arguments, d.argument_offset);
        }
        set_compute(p, c.user_data);
        out_.execute_indirect(d);
        st.dispatches.fetch_add(1, std::memory_order_relaxed);
    }
    bool indirect(gpu::IndirectKind kind, std::uint32_t stride, std::uint32_t max_count, ResourceId args,
                  std::uint64_t args_offset, ResourceId count, std::uint64_t count_offset, gpu::IndirectDesc& d) {
        Resolved a;
        if (!buffer_of(args, args_offset, 4, a)) return false;
        d.kind = kind;
        d.stride = stride;
        d.max_count = max_count;
        d.arguments = a.buffer;
        d.argument_offset = a.offset;
        if (count) {
            Resolved n;
            if (!buffer_of(count, count_offset, 4, n)) return false;
            d.count_buffer = n.buffer;
            d.count_offset = n.offset;
        }
        return true;
    }

    Fate graphics(const Draw& draw, MetalGraphicsPipeline& p, const char*& why, bool may_wait = true) {
        if (!context_.graphics_pipeline(draw.pipeline, p)) {
            unsupported("draw with an unknown graphics pipeline");
            return Fate::pso_unknown;
        }
        if (p.refused) {
            why = p.name;
            return Fate::pso_refused;
        }
        if (!p.render && !p.mesh && p.ensure) {
            if (const char* known = gta6rt::pcache::refused_reason(p.name)) {
                why = known;
                return Fate::metal_refused;
            }
            if (p.ensure(p.owner)) context_.graphics_pipeline(draw.pipeline, p);
        }
        if (p.refused) {
            why = p.name;
            return Fate::pso_refused;
        }
        gpu::Pipeline* pl = p.mesh ? static_cast<gpu::Pipeline*>(p.mesh) : static_cast<gpu::Pipeline*>(p.render);
        const Fate f = draw_fate(pl, p.name, why, may_wait);
        if (f == Fate::metal_refused && why) gta6rt::pcache::note_refused(p.name, why);
        return f;
    }
    // GTA6RT_METAL_MESH_NOWAIT (on by default, =0 off): direct mesh draws (DispatchMesh, as GTA6RT_XS_SLOT_129 forwards
    // them) never hold the submission thread for a compile. Before a list replays, every pipeline its direct mesh
    // draws name that has no Metal pipeline yet gets its compile started (in parallel on the backend's compile
    // threads instead of one at a time behind each draw's wait); such a draw whose pipeline is still compiling is
    // skipped (fate "pipeline compiling") instead of waited for.
    static bool mesh_nowait() {
        static const bool on = [] {
            const char* v = std::getenv("GTA6RT_METAL_MESH_NOWAIT");
            return !(v && *v == '0');
        }();
        return on;
    }
    void mesh_prestart() {
        static std::atomic<std::uint64_t> started{0}, lists{0};
        std::uintptr_t seen[32];
        std::size_t n = 0;
        std::uint64_t now = 0;
        for (const Command& command : list_.commands()) {
            const auto* d = std::get_if<Draw>(&command);
            if (!d || !d->mesh || !d->pipeline) continue;
            if (std::find(seen, seen + n, d->pipeline) != seen + n) continue;
            if (n < std::size(seen)) seen[n++] = d->pipeline;
            MetalGraphicsPipeline p;
            if (!context_.graphics_pipeline(d->pipeline, p) || p.refused || p.render || p.mesh || !p.ensure) continue;
            if (gta6rt::pcache::refused_reason(p.name)) continue;
            if (p.ensure(p.owner)) ++now;
        }
        if (!now) return;
        const std::uint64_t total = started.fetch_add(now) + now;
        const std::uint64_t k = lists.fetch_add(1) + 1;
        if (k <= 8 || !(k & (k - 1)))
            std::fprintf(stderr, "[rt] d3d12-metal: mesh nowait: %llu direct mesh pipelines started before their list "
                                 "replays (%llu in %llu lists so far)\n",
                         static_cast<unsigned long long>(now), static_cast<unsigned long long>(total),
                         static_cast<unsigned long long>(k));
    }
    // GTA6RT_METAL_MESH_LOG=N (off by default): the first N direct mesh draws, one line each.
    static bool mesh_log_take() {
        static const std::int64_t limit = [] {
            const char* v = std::getenv("GTA6RT_METAL_MESH_LOG");
            return v && *v ? std::int64_t(std::strtoll(v, nullptr, 10)) : std::int64_t(0);
        }();
        static std::atomic<std::int64_t> n{0};
        return limit > 0 && n.load(std::memory_order_relaxed) < limit && n.fetch_add(1) < limit;
    }
    const char* mesh_state(std::uintptr_t id) const {
        MetalGraphicsPipeline q;
        if (!context_.graphics_pipeline(id, q)) return "unknown";
        if (q.refused) return "refused";
        const gpu::Pipeline* pl = q.mesh ? static_cast<const gpu::Pipeline*>(q.mesh) : q.render;
        if (!pl) return "not built";
        switch (pl->state()) {
        case gpu::PipelineState::ready: return "ready";
        case gpu::PipelineState::compiling: return "compiling";
        case gpu::PipelineState::queued: return "queued";
        case gpu::PipelineState::failed: return "failed";
        default: return "deferred";
        }
    }
    void mesh_log(const Draw& draw, const MetalGraphicsPipeline& p, const char* before, Fate f, const char* why,
                  double ms) const {
        std::fprintf(stderr, "[rt] d3d12-metal: mesh draw %s groups %u x%u x%u: pipeline %s before, %s after %.1f ms "
                             "(%s%s%s); viewport %.0fx%.0f, %u targets, depth %s\n",
                     p.name && *p.name ? p.name : "?", draw.count, draw.instances, draw.first, before,
                     mesh_state(draw.pipeline), ms, MetalContext::fate_name(f), why ? ": " : "",
                     why ? std::string(why).substr(0, 160).c_str() : "", draw.viewport.width, draw.viewport.height,
                     draw.views ? draw.views->render_target_count : 0u, draw.depth.resource ? "yes" : "no");
    }
    // GTA6RT_METAL_DRAW_WAIT (default on, 0: off): a draw whose pipeline is still compiling waits for it instead of
    // being skipped (as GTA6RT_METAL_COMPUTE_WAIT for compute passes).
    static Fate draw_fate(gpu::Pipeline* pl, const char* name, const char*& why, bool may_wait = true) {
        static const bool on = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_WAIT");
            return !v || std::strcmp(v, "0") != 0;
        }();
        Fate f = pipeline_fate(pl, why);
        if (f == Fate::compiling && on && may_wait) {
            if (const char* known = name ? gta6rt::pcache::refused_reason(name) : nullptr) {
                why = known;
                return Fate::metal_refused;
            }
            const auto t0 = std::chrono::steady_clock::now();
            const int watch = PipelineWaitWatch::get().begin("draw", name, pl);
            pl->wait();
            const auto d = std::chrono::steady_clock::now() - t0;
            PipelineWaitWatch::get().end(watch, pl, std::chrono::duration<double, std::milli>(d).count());
            note_pipeline_wait("draw", name, d);
            f = pipeline_fate(pl, why);
        }
        return f;
    }
    static Work work_of(const Draw& draw, const MetalGraphicsPipeline& p, bool indirect) {
        if (draw.mesh || p.mesh)
            return indirect ? (p.split ? Work::indirect_mesh_split : Work::indirect_mesh)
                            : (p.split ? Work::mesh_split : Work::mesh);
        if (draw.topology == gpu::topology::rect_list) return indirect ? Work::indirect_rect : Work::draw_rect;
        if (draw.indexed) return indirect ? Work::indirect_draw_indexed : Work::draw_indexed;
        return indirect ? Work::indirect_draw : Work::draw;
    }
    bool bind_targets(const Draw& draw) {
        std::array<gpu::TargetView, 8> rts{};
        std::uint32_t count = 0;
        if (draw.views) {
            count = std::min<std::uint32_t>(draw.views->render_target_count, 8);
            for (std::uint32_t i = 0; i < count; ++i) {
                const TargetView& v = draw.views->render_targets[i];
                if (!v.resource) continue;
                const MetalBinding* b = binding(v.resource);
                if (!b || !b->texture) return false;
                rts[i] = target(v, *b, v.first_layer);
            }
        }
        gpu::TargetView depth;
        const gpu::TargetView* dp = nullptr;
        if (draw.depth.resource) {
            const MetalBinding* b = binding(draw.depth.resource);
            if (!b || !b->texture) return false;
            depth = target(draw.depth, *b, draw.depth.first_layer);
            depth.format = 0;
            dp = &depth;
        }
        const bool same = !rt_dirty_ && count == bound_rt_count_ && (dp != nullptr) == has_depth_ &&
                          (!dp || (depth.texture == bound_depth_.texture && depth.mip == bound_depth_.mip &&
                                   depth.layer == bound_depth_.layer)) &&
                          std::equal(rts.begin(), rts.begin() + count, bound_rts_.begin(), [](const auto& a, const auto& b) {
                              return a.texture == b.texture && a.format == b.format && a.mip == b.mip && a.layer == b.layer;
                          });
        if (same) return true;
        out_.set_render_targets({rts.data(), count}, dp);
        bound_rts_ = rts;
        bound_rt_count_ = count;
        bound_depth_ = depth;
        has_depth_ = dp != nullptr;
        rt_dirty_ = false;
        return true;
    }
    // A buffer the backend gave no console VA (its VA space ran out) cannot be named by the encoder: that draw is
    // skipped alone instead of failing the encoder and with it the whole held submission.
    static void no_console_va(const char* what, std::uint32_t slot, std::uint64_t title_va) {
        static std::atomic<std::uint64_t> n{0};
        const std::uint64_t k = n.fetch_add(1) + 1;
        if (k <= 8 || !(k & (k - 1)))
            std::fprintf(stderr, "[rt] d3d12-metal: draw skipped: %s buffer slot %u (title VA 0x%llx) is a backend buffer "
                                 "with no console VA (%llu so far)\n",
                         what, slot, static_cast<unsigned long long>(title_va), static_cast<unsigned long long>(k));
    }
    Fate bind_draw_state(const Draw& draw, const MetalGraphicsPipeline& p, const char*& why, bool indirect = false) {
        if (!bind_targets(draw)) {
            unsupported("draw with an unknown render target or depth texture");
            return Fate::target_unknown;
        }
        if (p.mesh) {
            out_.set_mesh_pipeline(p.mesh);
        } else {
            gpu::RenderPipeline* pipeline = p.render;
            if (draw.topology == gpu::topology::rect_list && p.topology_type != topology_type_rect_list) {
                pipeline = p.rect;
                if (!pipeline && p.ensure_rect && p.ensure_rect(p.owner)) {
                    MetalGraphicsPipeline again;
                    if (context_.graphics_pipeline(draw.pipeline, again)) pipeline = again.rect;
                }
                if (!pipeline) {
                    unsupported("rect-list draw whose rectangle pipeline variant is not built");
                    return Fate::library_pending;
                }
                if (const Fate f = draw_fate(pipeline, p.name, why); f != Fate::recorded) return f;
            }
            out_.set_pipeline(pipeline);
            // A rect-list draw the backend expands on the CPU reads slot 0's vertices (and the indices) through their
            // CPU pointers; without one the backend fails the encoder, and with it the whole held submission
            // (fcpu-a: 405 ExecuteCommandLists dropped, ~1 a frame). Such a draw is skipped alone instead
            // (GTA6RT_METAL_RECT_SKIP_ALONE=0: the old behaviour). Indirect rect lists never take the CPU path.
            static const bool rect_alone = [] {
                const char* e = std::getenv("GTA6RT_METAL_RECT_SKIP_ALONE");
                return !e || *e != '0';
            }();
            const bool cpu_rect = rect_alone && !indirect && draw.topology == gpu::topology::rect_list && pipeline &&
                                  pipeline->rect_mode() == gpu::RectMode::cpu_rewrite;
            if (cpu_rect) {
                const VertexBufferView* v0 = draw.views ? &draw.views->vertex_buffers[0] : nullptr;
                Resolved r;
                const bool vb_ok = v0 && v0->va && va(v0->va, v0->size, r, TitleVaAliases::vertex_view) &&
                                   r.buffer->cpu_pointer();
                Resolved ri;
                const bool ib_ok = !draw.indexed || (draw.index.va && va(draw.index.va, draw.index.size, ri,
                                                                       TitleVaAliases::index_view) &&
                                                     ri.buffer->cpu_pointer());
                if (!vb_ok || !ib_ok) {
                    why = !vb_ok ? "rect list expanded on the CPU: vertex buffer not CPU visible"
                                 : "rect list expanded on the CPU: index buffer not CPU visible";
                    return Fate::vertex_unknown;
                }
            }
            if (draw.views) {
                std::array<gpu::VertexBufferView, 8> vbs{};
                std::uint32_t used = 0;
                for (std::uint32_t slot = 0; slot < 32; ++slot) {
                    const VertexBufferView& v = draw.views->vertex_buffers[slot];
                    if (!v.va) continue;
                    if (slot >= 8) {
                        unsupported("vertex buffer slots 8-31");
                        continue;
                    }
                    Resolved r;
                    if (!va(v.va, v.size, r, TitleVaAliases::vertex_view)) {
                        unsupported("vertex buffer at an unknown VA");
                        static std::atomic<unsigned> logged{0};
                        if (logged.fetch_add(1) < 8)
                            std::fprintf(stderr, "[rt] d3d12-metal: vertex buffer slot %u va 0x%llx size %u stride %u "
                                                 "names no buffer\n",
                                         slot, static_cast<unsigned long long>(v.va), v.size, v.stride);
                        return Fate::vertex_unknown;
                    }
                    if (!r.buffer->gpu_va()) {
                        why = "vertex buffer with no backend console VA";
                        no_console_va("vertex", slot, v.va);
                        return Fate::vertex_unknown;
                    }
                    vbs[slot] = {r.buffer->gpu_va() + r.offset, std::uint32_t(std::min<std::uint64_t>(v.size, r.bytes)),
                                 v.stride};
                    used = slot + 1;
                }
                if (used) out_.set_vertex_buffers(0, {vbs.data(), used});
            }
            if (draw.indexed) {
                gpu::IndexBufferView ib;
                if (draw.index.va) {
                    Resolved r;
                    if (!va(draw.index.va, draw.index.size, r, TitleVaAliases::index_view)) {
                        unsupported("index buffer at an unknown VA");
                        return Fate::index_unknown;
                    }
                    if (!r.buffer->gpu_va()) {
                        why = "index buffer with no backend console VA";
                        no_console_va("index", 0, draw.index.va);
                        return Fate::index_unknown;
                    }
                    ib.va = r.buffer->gpu_va() + r.offset;
                    ib.size = std::uint32_t(std::min<std::uint64_t>(draw.index.size, r.bytes));
                    ib.format = draw.index.format == 42 ? gpu::format::r32_uint : gpu::format::r16_uint;
                    out_.set_index_buffer(ib);
                } else {
                    unsupported("indexed draw without an index buffer");
                    return Fate::index_unknown;
                }
            }
            out_.set_topology(draw.topology);
        }
        out_.set_user_data(0, draw.user_data);
        out_.set_code_base(p.code_base);
        draw_index_words(p.name, false, p.mesh != nullptr, p.split, draw.user_data, p.code_base);
        const Viewport& v = draw.viewport;
        out_.set_viewport({v.x, v.y, v.width, v.height, v.min_depth, v.max_depth});
        out_.set_scissor({draw.scissor.left, draw.scissor.top, draw.scissor.right, draw.scissor.bottom});
        out_.set_blend_factor(draw.blend_factor);
        out_.set_stencil_refs(draw.stencil_front, draw.stencil_back);
        if (draw.viewports) unsupported("more than one viewport or scissor (the first is used)");
        return Fate::recorded;
    }
    // GTA6RT_METAL_SKIP_DRAWS=<part of a pipeline name>[,...]: such draws are skipped (diagnostic bisection).
    static bool skipped_by_name(const char* name) {
        static const std::vector<std::string> parts = [] {
            std::vector<std::string> out;
            const char* v = std::getenv("GTA6RT_METAL_SKIP_DRAWS");
            for (std::string s = v ? v : ""; !s.empty();) {
                const auto comma = s.find(',');
                if (comma) out.push_back(s.substr(0, comma));
                s = comma == std::string::npos ? "" : s.substr(comma + 1);
            }
            return out;
        }();
        if (parts.empty() || !name) return false;
        for (const std::string& part : parts)
            if (std::strstr(name, part.c_str())) return true;
        return false;
    }
    void record(const Draw& draw) {
        auto& st = context_.stats();
        MetalGraphicsPipeline p;
        const char* why = nullptr;
        const bool logged = draw.mesh && mesh_log_take();
        const char* before = logged ? mesh_state(draw.pipeline) : nullptr;
        const auto t0 = logged ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        Fate f = graphics(draw, p, why, !(draw.mesh && mesh_nowait()));
        if (f == Fate::recorded && skipped_by_name(p.name)) f = Fate::not_implemented, why = "GTA6RT_METAL_SKIP_DRAWS";
        if (f == Fate::recorded) f = bind_draw_state(draw, p, why);
        if (logged)
            mesh_log(draw, p, before, f, why,
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        context_.note_work(work_of(draw, p, false), f, why);
        scene_draw(draw, p.name, work_of(draw, p, false), f == Fate::recorded, p);
        if (f != Fate::recorded) {
            st.draws_skipped.fetch_add(1, std::memory_order_relaxed);
            if (MetalContext::census_on()) context_.note_census(p.name, "draw-skipped");
            return;
        }
        if (MetalContext::census_on())
            context_.note_census(p.name, draw.topology == gpu::topology::rect_list ? "draw-rect" : "draw");
        const bool traced = trace_draw(draw, p);
        static const bool dump_before = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_DUMP_RT_BEFORE");
            return v && *v == '1';
        }();
        if (traced && dump_before) dump_target(draw, p);
        static const bool ms_capture_on = capture::mesh_on();
        if (ms_capture_on && p.mesh) ms_capture(draw, p, nullptr);
        if (p.mesh) out_.draw_mesh(draw.count, draw.instances, draw.first);
        else if (draw.indexed) out_.draw_indexed(draw.count, draw.instances, draw.first, draw.base_vertex, draw.first_instance);
        else out_.draw(draw.count, draw.instances, draw.first, draw.first_instance);
        if (traced && !dump_before) dump_target(draw, p);
        st.draws.fetch_add(1, std::memory_order_relaxed);
    }
    void record(const IndirectRasterDraw& payload) {
        auto& st = context_.stats();
        if (!payload) return;
        const Draw& draw = payload->state;
        const IndirectDrawArgs& a = payload->arguments;
        MetalGraphicsPipeline p;
        const char* why = nullptr;
        Fate f = graphics(draw, p, why);
        if (f == Fate::recorded && skipped_by_name(p.name)) f = Fate::not_implemented, why = "GTA6RT_METAL_SKIP_DRAWS";
        const Work work = work_of(draw, p, true);
        if (f == Fate::recorded)
            f = guard(a.argument_buffer, a.argument_offset, std::uint64_t(a.stride) * a.max_count, a.count_buffer,
                      a.count_offset, why);
        if (f == Fate::recorded && !p.mesh && work != Work::indirect_rect &&
            (draw.topology == gpu::topology::quad_list || draw.topology > gpu::topology::triangle_strip)) {
            unsupported("indirect quad-list or adjacency draw");
            f = Fate::not_implemented;
        }
        if (f == Fate::recorded) f = bind_draw_state(draw, p, why, true);
        gpu::IndirectDesc d;
        const gpu::IndirectKind kind = p.mesh         ? gpu::IndirectKind::dispatch_mesh
                                       : draw.indexed ? gpu::IndirectKind::draw_indexed
                                                      : gpu::IndirectKind::draw;
        if (f == Fate::recorded && !indirect(kind, a.stride, a.max_count, a.argument_buffer, a.argument_offset,
                                             a.count_buffer, a.count_offset, d)) {
            unsupported("indirect draw with an unknown argument or count buffer");
            f = Fate::arguments_unknown;
        }
        context_.note_work(work, f, why);
        scene_draw(draw, p.name, work, f == Fate::recorded, p);
        if (f != Fate::recorded) {
            st.draws_skipped.fetch_add(1, std::memory_order_relaxed);
            if (MetalContext::census_on()) context_.note_census(p.name, "indirect-draw-skipped");
            return;
        }
        if (MetalContext::census_on()) context_.note_census(p.name, "indirect-draw");
        trace_draw(draw, p);
        dump_indirect_args(a, p);
        if (p.mesh && context_.gpu_debug() && p.name && std::strstr(p.name, "MS_VS_TransformD_c5fd36bb"))
            context_.gpu_debug()->note_table_slot(draw.user_data[9], 0x80);
        static const bool ms_capture_on = capture::mesh_on();
        if (ms_capture_on && p.mesh) ms_capture(draw, p, &a);
        out_.execute_indirect(d);
        st.draws.fetch_add(1, std::memory_order_relaxed);
        if (SceneProbe* s = context_.scene(); s && s->check_armed()) note_check_args(*s, a, p);
    }
    // The G-buffer check's frame: each indirect draw's count word and first argument record, copied at the end of
    // the list (the values the draws used, unless the list rewrites them later).
    struct CheckCopy {
        gpu::Buffer* dst = nullptr;
        std::uint64_t offset = 0;
        Resolved args, count;
        std::uint32_t bytes = 0;
    };
    std::vector<CheckCopy> check_copies_;
    void note_check_args(SceneProbe& s, const IndirectDrawArgs& a, const MetalGraphicsPipeline& p) {
        CheckCopy c;
        c.bytes = std::min<std::uint32_t>(std::max<std::uint32_t>(a.stride, 12), 16);
        if (!buffer_of(a.argument_buffer, a.argument_offset, c.bytes, c.args)) return;
        const bool count = a.count_buffer && buffer_of(a.count_buffer, a.count_offset, 4, c.count);
        if (!s.check_args_slot(p.name, p.mesh, count, a.max_count, c.dst, c.offset)) return;
        if (!count) c.count = {};
        check_copies_.push_back(c);
    }
    void flush_check_copies() {
        if (check_copies_.empty()) return;
        gpu::Barrier fence;
        fence.type = gpu::BarrierType::uav;
        out_.barrier({&fence, 1});
        for (const CheckCopy& c : check_copies_) {
            out_.copy_buffer(c.dst, c.offset, c.args.buffer, c.args.offset, c.bytes);
            if (c.count.buffer) out_.copy_buffer(c.dst, c.offset + 16, c.count.buffer, c.count.offset, 4);
        }
        out_.barrier({&fence, 1});
        check_copies_.clear();
    }

    // GTA6RT_METAL_INDIRECT_ARGS_DUMP=<part of a pipeline name>[,...]: the first 24 indirect draws of such pipelines
    // (after GTA6RT_METAL_DRAW_TRACE_AFTER_S) copy their first 4 argument records and the count word at GPU time;
    // each is printed by a later matching draw at least 3 s after it was recorded.
    void dump_indirect_args(const IndirectDrawArgs& a, const MetalGraphicsPipeline& p) {
        static const std::vector<std::string> wants = [] {
            std::vector<std::string> out;
            const char* v = std::getenv("GTA6RT_METAL_INDIRECT_ARGS_DUMP");
            for (std::string s = v ? v : ""; !s.empty();) {
                const auto comma = s.find(',');
                if (comma) out.push_back(s.substr(0, comma));
                s = comma == std::string::npos ? "" : s.substr(comma + 1);
            }
            return out;
        }();
        if (wants.empty() || !p.name) return;
        if (std::none_of(wants.begin(), wants.end(), [&](const std::string& w) { return std::strstr(p.name, w.c_str()); }))
            return;
        struct Pending {
            std::unique_ptr<gpu::Buffer> buffer;
            std::string name;
            std::uint32_t stride = 0, records = 0, max_count = 0;
            bool count = false;
            std::chrono::steady_clock::time_point at;
        };
        static std::mutex mutex;
        static std::vector<Pending> pending;
        static unsigned made = 0;
        static const auto start = std::chrono::steady_clock::now();
        static const double after_s = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_TRACE_AFTER_S");
            return v ? std::strtod(v, nullptr) : 0.0;
        }();
        const auto now = std::chrono::steady_clock::now();
        std::lock_guard lock(mutex);
        for (auto it = pending.begin(); it != pending.end();) {
            if (now - it->at < std::chrono::seconds(3)) {
                ++it;
                continue;
            }
            const auto* w = static_cast<const std::uint32_t*>(it->buffer->cpu_pointer());
            std::string text;
            char b[64];
            const std::uint32_t words = it->stride / 4 * it->records;
            for (std::uint32_t i = 0; i < words && i < 64; ++i) {
                std::snprintf(b, sizeof b, "%s%u", i ? (i % (it->stride / 4) ? " " : " | ") : "", w[i]);
                text += b;
            }
            std::fprintf(stderr, "[rt] d3d12-metal: indirect args of %s: max count %u, stride %u%s%u; records: %s\n",
                         it->name.c_str(), it->max_count, it->stride, it->count ? ", count word " : ", no count buffer ",
                         it->count ? w[64] : 0u, text.c_str());
            it = pending.erase(it);
        }
        if (made >= 24 || std::chrono::duration<double>(now - start).count() < after_s) return;
        Resolved ra, rc;
        const std::uint32_t records = std::min<std::uint32_t>(std::max(a.max_count, 1u), 4u);
        const std::uint32_t stride = std::max<std::uint32_t>(a.stride, 16);
        if (!buffer_of(a.argument_buffer, a.argument_offset, std::uint64_t(stride) * records, ra)) return;
        const bool count = a.count_buffer && buffer_of(a.count_buffer, a.count_offset, 4, rc);
        gpu::BufferDesc d;
        d.size = 65 * 4;
        d.memory = gpu::MemoryKind::shared;
        d.usage = gpu::usage::copy;
        d.label = "indirect args dump";
        Pending e;
        e.buffer = context_.gpu().create_buffer(d);
        if (!e.buffer || !e.buffer->cpu_pointer()) return;
        std::memset(e.buffer->cpu_pointer(), 0xff, 65 * 4);
        gpu::Barrier fence;
        fence.type = gpu::BarrierType::uav;
        out_.barrier({&fence, 1});
        out_.copy_buffer(e.buffer.get(), 0, ra.buffer, ra.offset, std::min<std::uint64_t>(std::uint64_t(stride) * records, 256));
        if (count) out_.copy_buffer(e.buffer.get(), 256, rc.buffer, rc.offset, 4);
        out_.barrier({&fence, 1});
        e.name = p.name;
        e.stride = stride;
        e.records = records;
        e.max_count = a.max_count;
        e.count = count;
        e.at = now;
        pending.push_back(std::move(e));
        ++made;
    }

    // GTA6RT_METAL_DRAW_TRACE=<part of a pipeline name>: the first 8 draws of such pipelines, with their vertex
    // buffers and the first two vertices' first 32 bytes as floats (read at the buffer's CPU address).
    // GTA6RT_METAL_DRAW_TRACE_AFTER_S=S: only from S seconds after the first draw replayed.
    // GTA6RT_METAL_DRAW_TRACE_EVERY=N: then every Nth such draw too, 64 lines at most. GTA6RT_METAL_DRAW_TRACE_TABLE=
    // <hex offsets>: the descriptor table at s8 (as the shader reads it, heap_base + s8) and, for each listed offset
    // holding a V#, the V# and the first 32 words of the memory it names.
    bool trace_draw(const Draw& draw, const MetalGraphicsPipeline& p) {
        static const std::vector<std::string> wants = [] {
            std::vector<std::string> out;
            const char* v = std::getenv("GTA6RT_METAL_DRAW_TRACE");
            for (std::string s = v ? v : ""; !s.empty();) {
                const auto comma = s.find(',');
                out.push_back(s.substr(0, comma));
                s = comma == std::string::npos ? "" : s.substr(comma + 1);
            }
            return out;
        }();
        static const unsigned every = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_TRACE_EVERY");
            return v ? unsigned(std::strtoul(v, nullptr, 10)) : 0u;
        }();
        static std::atomic<unsigned> seen[4]{}, printed{0};
        if (wants.empty() || !p.name) return false;
        static const auto start = std::chrono::steady_clock::now();
        static const double after_s = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_TRACE_AFTER_S");
            return v ? std::strtod(v, nullptr) : 0.0;
        }();
        if (after_s > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < after_s)
            return false;
        std::size_t which = 0;
        while (which < wants.size() && (wants[which].empty() || !std::strstr(p.name, wants[which].c_str()))) ++which;
        if (which == wants.size()) return false;
        static const unsigned most = [] {
            const char* v = std::getenv("GTA6RT_METAL_DRAW_TRACE_MAX");
            return v ? unsigned(std::strtoul(v, nullptr, 10)) : 96u;
        }();
        const unsigned n = seen[std::min<std::size_t>(which, 3)].fetch_add(1);
        if (n >= 8 && (!every || n % every)) return false;
        if (printed.fetch_add(1) >= most) return true;
        std::string text;
        char line[256];
        std::snprintf(line, sizeof line, "%s: count %u instances %u first %u indexed %d topology %u viewport %.0f,%.0f %.0fx%.0f",
                      p.name, draw.count, draw.instances, draw.first, int(draw.indexed), unsigned(draw.topology),
                      draw.viewport.x, draw.viewport.y, draw.viewport.width, draw.viewport.height);
        text = line;
        for (std::uint32_t slot = 0; draw.views && slot < 8; ++slot) {
            const VertexBufferView& v = draw.views->vertex_buffers[slot];
            if (!v.va) continue;
            float f[16] = {};
            Resolved r;
            bool read = false;
            if (va(v.va, std::min<std::uint64_t>(v.size, 64), r, TitleVaAliases::vertex_view) && r.buffer &&
                r.buffer->cpu_pointer() && r.bytes) {
                std::memcpy(f, static_cast<const std::uint8_t*>(r.buffer->cpu_pointer()) + r.offset,
                            std::size_t(std::min<std::uint64_t>(r.bytes, sizeof f)));
                read = true;
            }
            std::snprintf(line, sizeof line, "; vb%u va 0x%llx size %u stride %u%s:", slot,
                          static_cast<unsigned long long>(v.va), v.size, v.stride, read ? "" : " (not read)");
            text += line;
            for (int i = 0; read && i < 16; ++i) {
                std::snprintf(line, sizeof line, " %g", f[i]);
                text += line;
            }
        }
        std::fprintf(stderr, "[rt] d3d12-metal: draw trace %u %s\n", n, text.c_str());
        trace_table(draw);
        return true;
    }
    // GTA6RT_METAL_DRAW_DUMP_RT=<dir>: after a traced draw (before it with GTA6RT_METAL_DRAW_DUMP_RT_BEFORE=1), its first render target (4-byte texels) is copied to a
    // shared buffer; the next traced draw at least 0.5 s later (the copy has run by then) writes it, halved, as <dir>/rt_<n>_<pipeline>.png.
    void dump_target(const Draw& draw, const MetalGraphicsPipeline& p) {
        static const char* dir = std::getenv("GTA6RT_METAL_DRAW_DUMP_RT");
        if (!dir || !*dir) return;
        const MetalBinding* b = draw.views && draw.views->render_target_count
                                    ? binding(draw.views->render_targets[0].resource) : nullptr;
        if (!b || !b->texture) {
            static std::atomic<int> told{0};
            if (told.fetch_add(1) < 4)
                std::fprintf(stderr, "[rt] d3d12-metal: draw trace target of %s not dumped: %u render targets, rt0 %s\n",
                             p.name ? p.name : "?", draw.views ? draw.views->render_target_count : 0u,
                             b ? "has no texture" : "unknown");
            return;
        }
        const gpu::TextureDesc& td = b->texture->desc();
        const bool bgra = td.format >= 87 && td.format <= 93;
        const bool half4 = td.format == 10, rgb10a2 = td.format == 24;
        const std::uint32_t texel = half4 ? 8 : 4;
        if (!((td.format >= 27 && td.format <= 32) || bgra || half4 || rgb10a2) || td.samples > 1) {
            static std::atomic<int> told{0};
            if (told.fetch_add(1) < 4)
                std::fprintf(stderr, "[rt] d3d12-metal: draw trace target of %s not dumped: DXGI %u %ux%u samples %u\n",
                             p.name ? p.name : "?", td.format, td.width, td.height, td.samples);
            return;
        }
        static std::mutex mutex;
        static std::unique_ptr<gpu::Buffer> buffer;
        static std::uint32_t pending_w = 0, pending_h = 0, dumps = 0, pending_format = 0;
        static bool pending_bgra = false;
        static std::string pending_name;
        static std::chrono::steady_clock::time_point copied_at{};
        std::lock_guard lock(mutex);
        if (pending_w && std::chrono::steady_clock::now() - copied_at < std::chrono::milliseconds(500)) return;
        if (pending_w && buffer && buffer->cpu_pointer()) {
            const auto* src = static_cast<const std::uint8_t*>(buffer->cpu_pointer());
            const std::uint32_t w = pending_w / 2, h = pending_h / 2;
            std::vector<std::uint8_t> half(std::size_t(w) * h * 4);
            for (std::uint32_t y = 0; y < h; ++y)
                for (std::uint32_t x = 0; x < w; ++x) {
                    std::uint8_t* d = half.data() + (std::size_t(y) * w + x) * 4;
                    const std::size_t at = std::size_t(y) * 2 * pending_w + x * 2;
                    if (pending_format == 10) {
                        std::uint16_t h[4];
                        std::memcpy(h, src + at * 8, 8);
                        for (int c = 0; c < 4; ++c) d[c] = present_dump::half_unorm8(h[c]);
                    } else if (pending_format == 24) {
                        std::uint32_t v;
                        std::memcpy(&v, src + at * 4, 4);
                        d[0] = std::uint8_t((v & 1023) >> 2), d[1] = std::uint8_t(((v >> 10) & 1023) >> 2);
                        d[2] = std::uint8_t(((v >> 20) & 1023) >> 2), d[3] = std::uint8_t((v >> 30) * 85);
                    } else {
                        const std::uint8_t* s = src + at * 4;
                        d[0] = s[pending_bgra ? 2 : 0], d[1] = s[1], d[2] = s[pending_bgra ? 0 : 2], d[3] = s[3];
                    }
                }
            const std::string path = std::string(dir) + "/" + pending_name + ".png";
            if (std::FILE* f = std::fopen(path.c_str(), "wb")) {
                present_dump::write_png(f, VkExtent2D{w, h}, VK_FORMAT_R8G8B8A8_UNORM, false, half.data());
                std::fclose(f);
                std::fprintf(stderr, "[rt] d3d12-metal: draw trace target dumped to %s\n", path.c_str());
            }
            pending_w = 0;
        }
        if (dumps >= 24) return;
        const std::uint64_t bytes = std::uint64_t(td.width) * td.height * texel;
        if (!buffer || buffer->size() < bytes) {
            gpu::BufferDesc d;
            d.size = bytes;
            d.memory = gpu::MemoryKind::shared;
            d.usage = gpu::usage::copy;
            d.label = "draw trace target dump";
            buffer = context_.gpu().create_buffer(d);
            if (!buffer) return;
        }
        gpu::BufferTextureCopy k;
        k.buffer = buffer.get();
        k.row_pitch = td.width * texel;
        k.texture = b->texture;
        k.mip = draw.views->render_targets[0].mip;
        k.layer = draw.views->render_targets[0].first_layer;
        k.width = std::max(1u, td.width >> k.mip);
        k.height = std::max(1u, td.height >> k.mip);
        out_.copy_texture_to_buffer(k);
        rt_dirty_ = true;
        pending_w = k.width, pending_h = k.height, pending_bgra = bgra, pending_format = td.format;
        copied_at = std::chrono::steady_clock::now();
        std::string name = p.name ? p.name : "draw";
        name = name.substr(0, name.find(','));
        pending_name = "rt_" + std::to_string(dumps++) + "_" + name;
    }
    bool read_va(std::uint64_t address, void* to, std::uint64_t bytes) {
        std::uint64_t n = bytes;
        gpu::Buffer* b = nullptr;
        std::uint64_t off = 0;
        if (!context_.buffer_at(address, n, b, off) || !b || !b->cpu_pointer() || n < bytes) return false;
        std::memcpy(to, static_cast<const std::uint8_t*>(b->cpu_pointer()) + off, std::size_t(bytes));
        return true;
    }
    // GTA6RT_METAL_DRAW_TRACE_TABLE entries (comma separated, hex): [sN:]OFFSET[@START-END]: the descriptor at OFFSET of
    // the table user-data register N names (default s8); a T# is decoded, a V#'s memory is printed from byte START to
    // END (default 0-80, at most 0x800 bytes) as the GPU reads it.
    void trace_table(const Draw& draw) {
        static const char* spec = std::getenv("GTA6RT_METAL_DRAW_TRACE_TABLE");
        if (!spec) return;
        struct Entry {
            unsigned reg = 8;
            unsigned long offset = 0, start = 0, end = 0x80;
        };
        static const std::vector<Entry> entries = [] {
            std::vector<Entry> out;
            for (std::string s = spec; !s.empty();) {
                const auto comma = s.find(',');
                std::string t = s.substr(0, comma);
                s = comma == std::string::npos ? "" : s.substr(comma + 1);
                Entry e;
                if (t.size() > 2 && t[0] == 's' && t.find(':') != std::string::npos) {
                    e.reg = unsigned(std::strtoul(t.c_str() + 1, nullptr, 10)) & 31u;
                    t = t.substr(t.find(':') + 1);
                }
                char* end = nullptr;
                e.offset = std::strtoul(t.c_str(), &end, 16);
                if (end == t.c_str()) continue;
                if (*end == '@') {
                    e.start = std::strtoul(end + 1, &end, 16);
                    e.end = *end == '-' ? std::strtoul(end + 1, nullptr, 16) : e.start + 0x80;
                }
                e.start &= ~3ul;
                e.end = std::clamp(e.end, e.start + 4, e.start + 0x800);
                out.push_back(e);
            }
            return out;
        }();
        std::string text;
        char line[160];
        std::snprintf(line, sizeof line, "user s0..s15:");
        text = line;
        for (int i = 0; i < 16; ++i) {
            std::snprintf(line, sizeof line, " %08x", draw.user_data[i]);
            text += line;
        }
        std::fprintf(stderr, "[rt] d3d12-metal: draw trace table %s\n", text.c_str());
        const auto floats = [&](const std::uint32_t* words, int count, int first = 0) {
            std::string s;
            for (int i = 0; i < count; ++i) {
                float f;
                std::memcpy(&f, &words[i], 4);
                if ((i + first) % 4 == 0) {
                    std::snprintf(line, sizeof line, " | +%x:", unsigned((i + first) * 4));
                    s += line;
                }
                std::snprintf(line, sizeof line, " %g", f);
                s += line;
                if (words[i] && (std::fabs(f) < 1e-20f || std::fabs(f) > 1e20f || !std::isfinite(f))) {
                    std::snprintf(line, sizeof line, "(0x%x)", words[i]);
                    s += line;
                }
            }
            return s;
        };
        for (const Entry& e : entries) {
            const std::uint64_t table = draw.user_data[e.reg] & ~3u;
            std::uint32_t words[8] = {};
            if (!read_va(table + e.offset, words, sizeof words)) {
                std::fprintf(stderr, "[rt] d3d12-metal: draw trace table s%u 0x%llx +0x%lx: not read\n", e.reg,
                             static_cast<unsigned long long>(table), e.offset);
                continue;
            }
            const unsigned long o = e.offset;
            gfx10::ImageWords iw{words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7]};
            gfx10::Image img{};
            if (gfx10::is_image(iw) && gfx10::decode(iw, img)) {
                std::string bytes;
                if (texture_memory_readable(std::uintptr_t(img.address), 16)) {
                    std::uint32_t t[4];
                    std::memcpy(t, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(img.address)), sizeof t);
                    std::snprintf(line, sizeof line, "; title bytes at its base %08x %08x %08x %08x", t[0], t[1], t[2], t[3]);
                    bytes = line;
                }
                std::fprintf(stderr,
                             "[rt] d3d12-metal: draw trace table s%u +0x%lx: T# %08x %08x %08x %08x %08x %08x %08x %08x: "
                             "address 0x%llx format %u type %u %ux%ux%u layers %u+%u mips %u+%u of %u swizzle %u%u%u%u min "
                             "lod %.2f%s\n",
                             e.reg, o, words[0], words[1], words[2], words[3], words[4], words[5], words[6], words[7],
                             static_cast<unsigned long long>(img.address), img.format, unsigned(img.type), img.width,
                             img.height, img.depth, img.first_layer, img.layer_count, img.first_mip, img.mip_count,
                             img.resource_mips, img.swizzle[0], img.swizzle[1], img.swizzle[2], img.swizzle[3],
                             img.min_lod, bytes.c_str());
                continue;
            }
            gfx10::BufferWords w{words[0], words[1], words[2], words[3]};
            gfx10::Buffer v{};
            if (!gfx10::decode(w, v)) {
                std::fprintf(stderr, "[rt] d3d12-metal: draw trace table s%u +0x%lx: not a V# (%08x %08x %08x %08x)\n",
                             e.reg, o, words[0], words[1], words[2], words[3]);
                continue;
            }
            const std::uint64_t base = std::uint64_t(std::int64_t(v.address << 16) >> 16);
            std::uint32_t cb[512] = {};
            const std::uint64_t want = e.end - e.start;
            std::uint64_t n = want;
            gpu::Buffer* holder = nullptr;
            std::uint64_t holder_offset = 0;
            const bool found = v.num_records && context_.buffer_at(base + e.start, n, holder, holder_offset) && holder;
            const bool read = found && holder->cpu_pointer() && n >= 4;
            if (read)
                std::memcpy(cb, static_cast<const std::uint8_t*>(holder->cpu_pointer()) + holder_offset,
                            std::size_t(std::min<std::uint64_t>(n, want)));
            text = read ? floats(cb, int(std::min<std::uint64_t>(n, want) / 4), int(e.start / 4)) : "";
            std::uint64_t lo = 0, hi = 0, alias = 0, room = 0, source = 0, source_room = 0;
            auto& aliases = title_va_aliases();
            std::string from_title;
            if (aliases.source_of_vsharp(base, source, source_room) && source_room >= e.end &&
                texture_memory_readable(std::uintptr_t(source + e.start), want)) {
                std::uint32_t tw[512] = {};
                std::memcpy(tw, reinterpret_cast<const void*>(static_cast<std::uintptr_t>(source + e.start)),
                            std::size_t(want));
                char h[64];
                std::snprintf(h, sizeof h, "; title source 0x%llx%s:", static_cast<unsigned long long>(source),
                              read && std::memcmp(tw, cb, std::size_t(std::min<std::uint64_t>(n, want))) == 0
                                  ? " (same bytes)" : "");
                from_title = h;
                if (!read || std::memcmp(tw, cb, std::size_t(std::min<std::uint64_t>(n, want))) != 0)
                    from_title += floats(tw, int(want / 4), int(e.start / 4));
            }
            const bool title = aliases.title_memory(base, lo, hi);
            const bool mapped = aliases.range_of(base, alias, room);
            std::fprintf(stderr,
                         "[rt] d3d12-metal: draw trace table s%u +0x%lx: V# base 0x%llx stride %u records %u; replay finds "
                         "%s (%llu bytes at +0x%llx)%s; title memory %d [0x%llx, 0x%llx), alias %d -> 0x%llx (%llu)%s\n",
                         e.reg, o, static_cast<unsigned long long>(base), v.stride, v.num_records,
                         found ? (holder == context_.arena_buffer() ? "the arena" : "a buffer") : "nothing",
                         static_cast<unsigned long long>(found ? n : 0), static_cast<unsigned long long>(holder_offset),
                         text.c_str(), int(title), static_cast<unsigned long long>(lo), static_cast<unsigned long long>(hi),
                         int(mapped), static_cast<unsigned long long>(alias), static_cast<unsigned long long>(room),
                         from_title.c_str());
        }
    }

    struct Cached {
        MetalBinding b;
        bool ok = false;
    };
    const CommandList& list_;
    gpu::CommandList& out_;
    MetalContext& context_;
    gpu::QueueType queue_;
    std::vector<label::Write>* labels_;
    std::vector<std::unique_ptr<gpu::Buffer>>* temps_;
    std::unordered_map<ResourceId, Cached> bindings_;
    std::array<gpu::TargetView, 8> bound_rts_{};
    std::uint32_t bound_rt_count_ = ~0u;
    gpu::TargetView bound_depth_{};
    bool has_depth_ = false;
    bool rt_dirty_ = true;
    gpu::ComputePipeline* bound_compute_ = nullptr;
    std::uint32_t event_depth_ = 0;
    const char* list_unknown_producer_ = nullptr;
    std::string guard_why_;
};

}  // namespace

ReplayResult metal_replay(const CommandList& list, gpu::CommandList& out, MetalContext& context, gpu::QueueType queue,
                          std::vector<label::Write>* labels, std::vector<std::unique_ptr<gpu::Buffer>>* temps) {
    return Replay(list, out, context, queue, labels, temps).run();
}

}  // namespace leonida
