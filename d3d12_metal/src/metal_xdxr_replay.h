// The recorded acceleration-structure commands (command_list.h) onto MetalXdxrBuilder, as vulkan_backend.h's
// xdxr_check / xdxr_record / xdxr_copy / xdxr_postbuild and vulkan_replay.h's prepare step do on the Vulkan path.
// Every VA in a command is already the one shaders reach the memory by (DeviceState::resolve_xdxr_*); the GPU address
// is heap_base + VA. Each function returns null when it recorded the command, else why it did not.
#pragma once

#include "metal_context.h"
#include "metal_xdxr.h"
#include "title_va_alias.h"

#include <mutex>

namespace leonida::metal_xdxr {

// BOX16 inner nodes: bottom-level builds with MINIMIZE_MEMORY (vulkan_backend.h xdxr_box16).
inline bool box16(const BuildAccelerationStructure& b) {
    return !b.is_tlas && (b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_LOW_MEMORY_BIT_KHR) != 0;
}
// TRI1 pairing: bottom-level full builds that may never be updated (xdxr_pair).
inline bool pair(const BuildAccelerationStructure& b) {
    return !b.is_tlas && !b.update && (b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR) == 0;
}
inline std::uint32_t elements(const BuildAccelerationStructure& b) {
    if (b.is_tlas) return b.instance_count;
    std::uint64_t n = 0;
    for (const auto& t : b.triangles) n += (t.index_type ? t.index_count : t.vertex_count) / 3;
    return n > 0xffffffffu ? 0xffffffffu : std::uint32_t(n);
}
// The geometries as the builder reads them, `base` added to their VAs (xdxr_inputs).
inline bool inputs(const BuildAccelerationStructure& b, std::vector<XdxrTriangles>* out, std::uint64_t base) {
    if (b.is_tlas) return true;
    for (const auto& t : b.triangles) {
        if (t.vertex_format != VK_FORMAT_R32G32B32_SFLOAT && t.vertex_format != VK_FORMAT_R32G32_SFLOAT) return false;
        if (t.index_type > 2) return false;
        const std::uint32_t count = (t.index_type ? t.index_count : t.vertex_count) / 3;
        if (count && !t.vertex_va) return false;
        if (count && t.index_type && !t.index_va) return false;
        if (!out) continue;
        XdxrTriangles g;
        g.vertices = t.vertex_va ? base + t.vertex_va : 0;
        g.vertex_stride = t.vertex_stride;
        g.xy_only = t.vertex_format == VK_FORMAT_R32G32_SFLOAT;
        g.indices = t.index_type && t.index_va ? base + t.index_va : 0;
        g.index_type = t.index_type;
        g.triangle_count = count;
        g.transform = t.transform_va ? base + t.transform_va : 0;
        g.flags = t.flags | (t.opaque ? 1u : 0u);
        out->push_back(g);
    }
    return true;
}

// The builder of `context`'s device, made on first use (one pipeline, compiled here).
inline MetalXdxrBuilder* builder(MetalContext& context) {
    static std::mutex mutex;
    static MetalXdxrBuilder* made = nullptr;
    static gta6rt::gpu::Device* owner = nullptr;
    std::lock_guard lock(mutex);
    if (owner == &context.gpu()) return made && made->loaded() ? made : nullptr;
    owner = &context.gpu();
    made = new MetalXdxrBuilder(context.gpu(), context.root_layout());
    if (made->loaded())
        std::fprintf(stderr, "[rt] d3d12-metal: raytracing: XDXR builder pipeline ready in %.0f ms\n",
                     made->seconds() * 1e3);
    else
        std::fprintf(stderr, "[rt] d3d12-metal: raytracing: the XDXR builder pipeline failed (%s); every build is "
                             "dropped\n", made->error().c_str());
    return made->loaded() ? made : nullptr;
}

// The title-memory table a TLAS build translates its instances' BLAS addresses with (vulkan_backend.h
// stage_xdxr_table): {title VA, end, shader VA} per range, in a buffer this submission keeps. No range: count 0.
inline bool stage_table(MetalContext& context, std::vector<std::unique_ptr<gta6rt::gpu::Buffer>>* temps,
                        XdxrBlasTable& table) {
    std::vector<TitleVaAliases::Mapping> ranges;
    if (fit_mode()) {
        built_blases().mappings(ranges);
    } else {
        title_va_aliases().mappings(ranges);
        unbuilt().subtract(ranges);
    }
    if (ranges.empty()) return true;
    if (!temps || ranges.size() > 0xffffffffull / 24) return false;
    gta6rt::gpu::BufferDesc d;
    d.size = 24ull * ranges.size();
    d.memory = gta6rt::gpu::MemoryKind::shared;
    d.usage = gta6rt::gpu::usage::shader_read;
    d.label = "xdxr title table";
    auto buffer = context.gpu().create_buffer(d);
    if (!buffer || !buffer->cpu_pointer() || !buffer->host_gpu_address()) return false;
    auto* out = static_cast<std::uint8_t*>(buffer->cpu_pointer());
    for (const auto& r : ranges) {
        const std::uint64_t entry[3] = {r.title_va, r.end, r.shader_va};
        std::memcpy(out, entry, sizeof entry);
        out += sizeof entry;
    }
    table.address = buffer->host_gpu_address();
    table.count = std::uint32_t(ranges.size());
    temps->push_back(std::move(buffer));
    stats().tables.fetch_add(1, std::memory_order_relaxed);
    return true;
}

inline const char* record_build(MetalContext& context, gta6rt::gpu::CommandList& out,
                                std::vector<std::unique_ptr<gta6rt::gpu::Buffer>>* temps,
                                const BuildAccelerationStructure& b) {
    XdxrLayout layout;
    if (!inputs(b, nullptr, 0)) return "an acceleration-structure input the builder cannot read";
    if (!layout.compute(elements(b), b.is_tlas, box16(b))) return "an acceleration structure past the format's size";
    if (!b.dst_va || !b.scratch_va || (b.is_tlas && b.instance_count && !b.instances_va))
        return "an acceleration-structure build without its memory";
    // A structure built without ALLOW_UPDATE may have paired leaves, which a refit would rewrite as wrong geometry.
    if (b.update && !(b.build_flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR))
        return "an acceleration-structure update of a structure built without ALLOW_UPDATE";
    MetalXdxrBuilder* x = builder(context);
    if (!x) return "no XDXR builder pipeline";
    const std::uint64_t base = context.heap_base();
    const std::uint64_t from = b.update ? base + (b.src_va ? b.src_va : b.dst_va) : 0;
    const std::uint64_t before = x->dispatches();
    bool ok = false;
    if (b.is_tlas) {
        // BLAS addresses in the instance descs are the title's: in its own memory they are reached through the
        // copies the layer made, and past the arena through nothing.
        XdxrBlasTable blases;
        if (b.instance_count) {
            blases.translate = true;
            blases.bound = context.arena_buffer() ? context.arena_buffer()->size() : 0;
            if (!blases.bound) return "a top-level build without the arena";
            if (!stage_table(context, temps, blases)) {
                static std::atomic<bool> logged{false};
                if (!logged.exchange(true))
                    std::fprintf(stderr, "[rt] d3d12-metal: raytracing: could not stage the title-memory table of a "
                                         "TLAS build; its instances in the title's memory get no BLAS\n");
                blases.address = 0;
                blases.count = 0;
            }
        }
        ok = x->record_tlas(out, layout, b.instances_va ? base + b.instances_va : 0, base + b.dst_va,
                            base + b.scratch_va, base, from, &blases);
    } else {
        std::vector<XdxrTriangles> geometries;
        inputs(b, &geometries, base);
        ok = x->record_blas(out, layout, geometries, base + b.dst_va, base + b.scratch_va, from, pair(b));
    }
    if (!ok) return "the XDXR builder refused the build";
    Stats& s = stats();
    (b.is_tlas ? s.tlas : s.blas).fetch_add(1, std::memory_order_relaxed);
    if (b.update) s.updates.fetch_add(1, std::memory_order_relaxed);
    s.elements.fetch_add(layout.elements, std::memory_order_relaxed);
    s.result_bytes.fetch_add(layout.size, std::memory_order_relaxed);
    s.scratch_bytes.fetch_add(layout.scratch, std::memory_order_relaxed);
    s.dispatches.fetch_add(x->dispatches() - before, std::memory_order_relaxed);
    return nullptr;
}

// CLONE and COMPACT: the destination's room bounds the copy, as the size is only known to the GPU.
inline const char* record_copy(MetalContext& context, gta6rt::gpu::CommandList& out,
                               const CopyAccelerationStructure& c) {
    if (c.mode > 1) return "CopyRaytracingAccelerationStructure other than CLONE or COMPACT";
    gta6rt::gpu::Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    std::uint64_t room = c.dst_room ? c.dst_room : ~std::uint64_t(0);
    if (!c.dst_room && !context.buffer_at(c.dst_va, room, buffer, offset))
        return "an acceleration-structure copy to an unresolved address";
    std::uint64_t source = c.src_room ? c.src_room : ~std::uint64_t(0);
    if (!c.src_room && !context.buffer_at(c.src_va, source, buffer, offset))
        return "an acceleration-structure copy from an unresolved address";
    MetalXdxrBuilder* x = builder(context);
    if (!x) return "no XDXR builder pipeline";
    const std::uint64_t bytes = std::min(room, source), base = context.heap_base(), before = x->dispatches();
    if (!x->record_copy(out, base + c.src_va, base + c.dst_va, bytes)) return "the XDXR builder refused the copy";
    Stats& s = stats();
    s.copies.fetch_add(1, std::memory_order_relaxed);
    s.copy_bytes.fetch_add(std::min<std::uint64_t>(bytes, 0xffffffffull), std::memory_order_relaxed);
    s.dispatches.fetch_add(x->dispatches() - before, std::memory_order_relaxed);
    return nullptr;
}

// COMPACTED_SIZE and CURRENT_SIZE, 8 bytes a source.
inline const char* record_postbuild(MetalContext& context, gta6rt::gpu::CommandList& out,
                                    const AccelerationStructurePostbuild& info) {
    if (info.type != 0 && info.type != 3) return "a postbuild value other than COMPACTED_SIZE or CURRENT_SIZE";
    std::uint64_t room = info.dest_room ? info.dest_room : 8 * info.sources.size();
    gta6rt::gpu::Buffer* buffer = nullptr;
    std::uint64_t offset = 0;
    if (!info.dest_room && !context.buffer_at(info.dest_va, room, buffer, offset))
        return "a postbuild value to an unresolved address";
    if (room < 8 * info.sources.size()) return "a postbuild destination too small for its values";
    MetalXdxrBuilder* x = builder(context);
    if (!x) return "no XDXR builder pipeline";
    const std::uint64_t base = context.heap_base(), before = x->dispatches();
    for (std::size_t s = 0; s < info.sources.size(); ++s)
        if (!x->record_postbuild(out, base + info.sources[s], base + info.dest_va + 8 * s))
            return "the XDXR builder refused a postbuild value";
    stats().postbuilds.fetch_add(info.sources.size(), std::memory_order_relaxed);
    stats().dispatches.fetch_add(x->dispatches() - before, std::memory_order_relaxed);
    return nullptr;
}

using Temps = std::vector<std::unique_ptr<gta6rt::gpu::Buffer>>;
inline const char* record(MetalContext& c, gta6rt::gpu::CommandList& out, Temps* temps,
                          const BuildAccelerationStructure& b) {
    return record_build(c, out, temps, b);
}
inline const char* record(MetalContext& c, gta6rt::gpu::CommandList& out, Temps*, const CopyAccelerationStructure& x) {
    return record_copy(c, out, x);
}
inline const char* record(MetalContext& c, gta6rt::gpu::CommandList& out, Temps*,
                          const AccelerationStructurePostbuild& x) {
    return record_postbuild(c, out, x);
}

}  // namespace leonida::metal_xdxr
