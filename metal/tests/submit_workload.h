#pragma once

#include "mtl_internal.h"
#include "test_util.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace gta6rt::gpu;

namespace {

constexpr std::uint32_t kSize[3] = {64, 64, 48};
constexpr std::uint32_t kCopyDest = 0x400, kVertexBuffer = 0x1;
constexpr std::uint32_t kVariantBytes = 384, kUvAt = 208, kIndexAt = 312, kOutBytes = 4096;

std::uint32_t fbits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct Pipe {
    std::unique_ptr<RenderPipeline> p;
    bool rect = false;
};

struct Env {
    std::unique_ptr<Device> dev;
    std::unique_ptr<Queue> q;
    std::unique_ptr<ShaderLibrary> lib;
    std::unique_ptr<RootLayout> root;
    std::array<std::unique_ptr<Sampler>, 2> sampler;
    std::vector<std::unique_ptr<Texture>> textures;
    std::array<std::unique_ptr<DescriptorHeap>, 2> images, images2, samplers;
    std::unique_ptr<Buffer> vb, upload, gpu_data, compute_out;
    std::array<std::unique_ptr<Texture>, 3> colour;
    std::array<std::unique_ptr<Texture>, 2> depth, probe;
    std::array<std::vector<Pipe>, 3> pipes;
    std::vector<std::unique_ptr<MeshPipeline>> mesh;
    std::array<std::unique_ptr<RenderPipeline>, 2> depth_probe, stencil_probe;
    std::unique_ptr<ComputePipeline> kernel;
};

struct Counts {
    std::uint32_t draws = 0, rect_draws = 0, mesh_draws = 0, pipelines = 0, tables = 0, null_tables = 0, bad_vb = 0,
                  targets = 0, clears = 0, copies = 0, dispatches = 0, barriers = 0, passes = 0, lists = 0, fixed = 0;
};

std::unique_ptr<Texture> target(Env& e, std::uint32_t fmt, std::uint32_t size, std::uint32_t use, const char* label) {
    TextureDesc td;
    td.format = fmt;
    td.width = td.height = size;
    td.usage = use;
    td.label = label;
    return e.dev->create_texture(td);
}

std::vector<InputElement> inputs(bool two_slots) {
    if (two_slots) return {{0, format::r32g32_float, 0, 0}, {1, format::r32g32_float, 1, 0}};
    return {{0, format::r32g32_float, 0, 0}, {1, format::r32g32_float, 0, 8}};
}

std::uint32_t depth_format(std::uint32_t set) {
    return set == 0 ? format::d32_float_s8x24_uint : format::d24_unorm_s8_uint;
}

void add_pipes(Env& e, std::uint32_t set, std::uint32_t count, std::mt19937& rng) {
    static const char* vss[] = {"vs_plain", "vs_table", "vs_table0"};
    static const char* pss[] = {"ps_tint", "ps_tex", "ps_tex2", "ps_push1", "ps_two"};
    static const CullMode culls[] = {CullMode::none, CullMode::back, CullMode::front};
    static const CompareFunc funcs[] = {CompareFunc::less,    CompareFunc::less_equal, CompareFunc::always,
                                        CompareFunc::greater, CompareFunc::not_equal,  CompareFunc::equal};
    static const StencilOp ops[] = {StencilOp::keep,   StencilOp::replace, StencilOp::incr_sat,
                                    StencilOp::invert, StencilOp::incr,    StencilOp::zero};
    for (std::uint32_t i = 0; i < count; ++i) {
        RenderPipelineDesc pd;
        const char* vs = vss[i % 3];
        const char* ps = pss[(i / 3 + i) % 5];
        pd.vs = {e.lib.get(), vs};
        pd.ps = {e.lib.get(), ps};
        pd.inputs = inputs(rng() & 1);
        pd.rt_formats[0] = format::r8g8b8a8_unorm;
        pd.rt_count = 1;
        if (rng() % 3 == 0) {
            pd.blend[0].enable = true;
            pd.blend[0].src = Blend::blend_factor;
            pd.blend[0].dst = Blend::inv_blend_factor;
        }
        pd.raster.cull = culls[rng() % 3];
        pd.raster.front_ccw = rng() & 1;
        pd.raster.wireframe = rng() % 8 == 0;
        if (set != 2) {
            pd.depth_format = depth_format(set);
            DepthStencilDesc& ds = pd.depth_stencil;
            ds.depth_test = rng() % 4 != 0;
            ds.depth_write = rng() & 1;
            ds.depth_func = funcs[rng() % 6];
            if (rng() & 1) {
                ds.stencil = true;
                for (StencilFace* f : {&ds.front, &ds.back}) {
                    f->func = funcs[rng() % 6];
                    f->pass = ops[rng() % 6];
                    f->fail = ops[rng() % 6];
                    f->depth_fail = ops[rng() % 6];
                }
            }
            if (rng() % 3 == 0) {
                pd.raster.depth_bias = std::int32_t(rng() % 9) - 4;
                pd.raster.slope_scaled_depth_bias = rng() & 1 ? 0.5f : 0.0f;
            }
            if (rng() % 5 == 0) pd.raster.depth_clip = false;
            if (set == 1) pd.d24 = rng() % 3 ? D24Mode::fragment : D24Mode::rasterizer;
        }
        pd.root = e.root.get();
        auto p = e.dev->create_render_pipeline(pd);
        CHECK(p && p->status() == Status::ok, "set %u pipeline %s/%s: %s", set, vs, ps, p ? p->error().c_str() : "null");
        if (p && p->status() == Status::ok) e.pipes[set].push_back({std::move(p), false});
    }
}

void add_rect_pipes(Env& e) {
    static const char* pairs[2][2] = {{"vs_plain", "ps_tint"}, {"vs_table0", "ps_tex"}};
    for (const auto& pair : pairs) {
        RenderPipelineDesc pd;
        pd.vs = {e.lib.get(), pair[0]};
        pd.ps = {e.lib.get(), pair[1]};
        pd.inputs = inputs(false);
        pd.rt_formats[0] = format::r8g8b8a8_unorm;
        pd.rt_count = 1;
        pd.raster.cull = CullMode::none;
        pd.topology = TopologyType::rectangle;
        pd.rect = RectMode::vertex_expand;
        pd.root = e.root.get();
        auto p = e.dev->create_render_pipeline(pd);
        if (p && p->status() == Status::ok) {
            std::printf("rectangle pipeline %s/%s: mode %u\n", pair[0], pair[1], unsigned(p->rect_mode()));
            e.pipes[2].push_back({std::move(p), true});
        } else {
            std::printf("rectangle pipeline %s/%s not made (%s): rectangle draws left out\n", pair[0], pair[1],
                        p ? p->error().c_str() : "null");
        }
    }
}

std::unique_ptr<RenderPipeline> probe_pipe(Env& e, std::uint32_t set, bool stencil) {
    RenderPipelineDesc pd;
    pd.vs = {e.lib.get(), "vs_plain"};
    pd.ps = {e.lib.get(), "ps_tint"};
    pd.inputs = inputs(false);
    pd.rt_formats[0] = format::r8g8b8a8_unorm;
    pd.rt_count = 1;
    pd.blend[0].enable = true;
    pd.blend[0].src = pd.blend[0].dst = pd.blend[0].src_alpha = pd.blend[0].dst_alpha = Blend::one;
    pd.raster.cull = CullMode::none;
    pd.depth_format = depth_format(set);
    pd.d24 = D24Mode::rasterizer;
    if (stencil) {
        pd.depth_stencil.stencil = true;
        pd.depth_stencil.front.func = pd.depth_stencil.back.func = CompareFunc::equal;
    } else {
        pd.depth_stencil.depth_test = true;
        pd.depth_stencil.depth_func = CompareFunc::less;
    }
    pd.root = e.root.get();
    auto p = e.dev->create_render_pipeline(pd);
    CHECK(p && p->status() == Status::ok, "probe pipeline set %u: %s", set, p ? p->error().c_str() : "null");
    return p;
}

bool setup(Env& e) {
    e.dev = gta6rt::metal::create_device();
    if (!e.dev) return false;
    e.q = e.dev->create_queue(QueueType::direct, "state cache");
    RootLayoutDesc rd;
    rd.tables = {{0, DescriptorKind::texture}, {1, DescriptorKind::sampler}, {2, DescriptorKind::texture}};
    e.root = e.dev->create_root_layout(rd);
    std::string err;
    e.lib = e.dev->create_library_msl(test::read_file(test::shader_path("submit.metal")), MslOptions{}, &err);
    CHECK(e.lib != nullptr, "library: %s", err.c_str());
    if (!e.lib) return false;

    for (std::uint32_t i = 0; i < 2; ++i) {
        SamplerDesc smp;
        smp.min = smp.mag = smp.mip = i ? Filter::linear : Filter::point;
        smp.u = smp.v = smp.w = i ? AddressMode::wrap : AddressMode::clamp;
        e.sampler[i] = e.dev->create_sampler(smp);
    }
    for (std::uint32_t i = 0; i < 8; ++i) {
        TextureDesc td;
        td.format = format::r8g8b8a8_unorm;
        td.width = td.height = 4;
        td.memory = MemoryKind::shared;
        auto t = e.dev->create_texture(td);
        std::uint8_t px[64];
        for (std::uint32_t k = 0; k < 16; ++k) {
            px[k * 4 + 0] = std::uint8_t(255 - i * 25 - k * 3);
            px[k * 4 + 1] = std::uint8_t(40 + k * 12);
            px[k * 4 + 2] = std::uint8_t(90 + i * 20);
            px[k * 4 + 3] = std::uint8_t(255 - k * 8);
        }
        CHECK(t && t->write_region(0, 0, 0, 0, 4, 4, px, 16) == Status::ok, "texture %u", i);
        e.textures.push_back(std::move(t));
    }
    for (std::uint32_t h = 0; h < 2; ++h) {
        e.images[h] = e.dev->create_descriptor_heap({DescriptorKind::texture, 16, "cache images"});
        e.images2[h] = e.dev->create_descriptor_heap({DescriptorKind::texture, 16, "cache images 2"});
        e.samplers[h] = e.dev->create_descriptor_heap({DescriptorKind::sampler, 4, "cache samplers"});
        for (std::uint32_t s = 0; s < 16; ++s) {
            e.images[h]->write_texture(s, e.textures[(s + h * 3) % 8].get());
            e.images2[h]->write_texture(s, e.textures[(s * 3 + 1 + h * 5) % 8].get());
        }
        for (std::uint32_t s = 0; s < 4; ++s) e.samplers[h]->write_sampler(s, e.sampler[(s + h) & 1].get());
    }

    BufferDesc vd{2 * kVariantBytes, MemoryKind::shared, usage::vertex | usage::index, "cache vertices"};
    e.vb = e.dev->create_buffer(vd);
    CHECK(e.vb && e.vb->cpu_pointer(), "vertex buffer");
    if (!e.vb || !e.vb->cpu_pointer()) return false;
    for (std::uint32_t m = 0; m < 2; ++m) {
        const float corner[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
        const std::uint32_t order[13] = {0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3};
        const std::uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        auto* at = static_cast<std::uint8_t*>(e.vb->cpu_pointer()) + m * kVariantBytes;
        for (std::uint32_t v = 0; v < 13; ++v) {
            const float* c = corner[order[v]];
            const float pos[2] = {m ? 0.25f + c[0] * 0.5f : c[0], m ? 0.25f + c[1] * 0.5f : c[1]};
            const float uv[2] = {m ? 1.0f - c[0] : c[0], c[1]};
            std::memcpy(at + v * 16, pos, 8);
            std::memcpy(at + v * 16 + 8, uv, 8);
            std::memcpy(at + kUvAt + v * 8, uv, 8);
        }
        std::memcpy(at + kIndexAt, idx, sizeof idx);
    }

    BufferDesc up{4096, MemoryKind::upload, usage::copy, "cache upload"};
    e.upload = e.dev->create_buffer(up);
    BufferDesc gd{4096, MemoryKind::device_local, usage::copy | usage::vertex, "cache gpu data"};
    e.gpu_data = e.dev->create_buffer(gd);
    BufferDesc cd{kOutBytes, MemoryKind::shared, usage::unordered_access, "cache compute out"};
    e.compute_out = e.dev->create_buffer(cd);
    CHECK(e.upload && e.gpu_data && e.compute_out && e.compute_out->cpu_pointer(), "buffers");
    if (!e.upload || !e.gpu_data || !e.compute_out || !e.compute_out->cpu_pointer()) return false;
    for (std::uint32_t i = 0; i < 4096; ++i) static_cast<std::uint8_t*>(e.upload->cpu_pointer())[i] = std::uint8_t(i * 7);

    for (std::uint32_t s = 0; s < 3; ++s)
        e.colour[s] = target(e, format::r8g8b8a8_unorm, kSize[s], usage::render_target | usage::shader_read, "cache colour");
    for (std::uint32_t s = 0; s < 2; ++s) {
        e.depth[s] = target(e, depth_format(s), kSize[s], usage::depth_stencil, "cache depth");
        e.probe[s] = target(e, format::r8g8b8a8_unorm, kSize[s], usage::render_target | usage::shader_read, "cache probe");
    }
    CHECK(e.colour[0] && e.colour[1] && e.colour[2] && e.depth[0] && e.depth[1] && e.probe[0] && e.probe[1], "targets");
    if (test::failures) return false;

    ComputePipelineDesc kd;
    kd.cs = {e.lib.get(), "cs_tint"};
    kd.threads = {64, 1, 1};
    kd.root = e.root.get();
    e.kernel = e.dev->create_compute_pipeline(kd);
    CHECK(e.kernel && e.kernel->status() == Status::ok, "kernel: %s", e.kernel ? e.kernel->error().c_str() : "null");

    std::mt19937 rng(7);
    add_pipes(e, 0, 15, rng);
    add_pipes(e, 1, 10, rng);
    add_pipes(e, 2, 8, rng);
    add_rect_pipes(e);
    for (std::uint32_t s = 0; s < 2; ++s) {
        e.depth_probe[s] = probe_pipe(e, s, false);
        e.stencil_probe[s] = probe_pipe(e, s, true);
    }
    if (e.dev->caps().mesh_shaders) {
        for (const char* ps : {"ps_tex2", "ps_tint"}) {
            MeshPipelineDesc md;
            md.mesh = {e.lib.get(), "ms_table"};
            md.ps = {e.lib.get(), ps};
            md.mesh_threads = {4, 1, 1};
            md.rt_formats[0] = format::r8g8b8a8_unorm;
            md.rt_count = 1;
            md.depth_format = depth_format(0);
            md.depth_stencil.depth_test = true;
            md.depth_stencil.depth_write = true;
            md.depth_stencil.depth_func = CompareFunc::less_equal;
            md.raster.cull = CullMode::none;
            md.root = e.root.get();
            auto p = e.dev->create_mesh_pipeline(md);
            CHECK(p && p->status() == Status::ok, "mesh pipeline %s: %s", ps, p ? p->error().c_str() : "null");
            if (p && p->status() == Status::ok) e.mesh.push_back(std::move(p));
        }
    }
    return test::failures == 0;
}

struct Gen {
    Env& e;
    std::mt19937 rng;
    Counts& n;
    CommandList* l = nullptr;
    int set = -1, pipe = -1;
    bool in_pass = false, faults = true;
    std::uint32_t variant = 0, bad_left = 0, none_left = 0, none_binding = 0, front = 0;

    std::uint32_t pick(std::uint32_t m) { return rng() % m; }
    float unit() { return float(rng() % 1001) / 1000.0f; }

    void vertices(std::uint32_t which, bool bad) {
        variant = which;
        const std::uint64_t va = e.vb->gpu_va() + std::uint64_t(variant) * kVariantBytes;
        const VertexBufferView v[2] = {{bad ? 0x10ull : va, 208, 16}, {va + kUvAt, 104, 8}};
        l->set_vertex_buffers(0, v);
        l->set_index_buffer({va + kIndexAt, 12, format::r16_uint});
    }

    void begin_list() {
        l->set_root_layout(e.root.get());
        l->set_heap_base(e.compute_out->host_gpu_address());
        l->set_descriptor_table(0, e.images[pick(2)].get());
        l->set_descriptor_table(1, e.samplers[pick(2)].get());
        l->set_descriptor_table(2, e.images2[pick(2)].get());
        vertices(0, false);
        l->set_topology(topology::triangle_list);
        set = pipe = -1;
        in_pass = false;
        bad_left = none_left = front = 0;
        n.lists++;
    }

    DescriptorHeap* heap(std::uint32_t binding) {
        return binding == 0 ? e.images[pick(2)].get() : binding == 1 ? e.samplers[pick(2)].get() : e.images2[pick(2)].get();
    }

    void user() {
        std::array<std::uint32_t, 32> u{};
        float x0 = unit() * 2.4f - 1.2f, x1 = x0 + 0.2f + unit() * 1.2f, y0 = unit() * 2.4f - 1.2f, y1 = y0 + 0.2f + unit() * 1.2f;
        if (pick(2)) std::swap(x0, x1);
        if (pick(4) == 0) std::swap(y0, y1);
        u[0] = fbits(x0);
        u[1] = fbits(y0);
        u[2] = fbits(x1);
        u[3] = fbits(y1);
        u[4] = fbits(unit() * 1.3f - 0.15f);
        for (std::uint32_t k = 5; k < 9; ++k) u[k] = fbits(0.2f + unit() * 0.8f);
        u[9] = pick(16);
        u[10] = pick(4);
        u[11] = pick(16);
        for (std::uint32_t k = 12; k < 15; ++k) u[k] = fbits(0.3f + unit() * 0.7f);
        for (std::uint32_t k = 15; k < 32; ++k) u[k] = rng();
        l->set_user_data(0, u);
        l->set_code_base(0x1000 + pick(64));
    }

    void targets() {
        set = int(pick(3));
        pipe = -1;
        TargetView cv{e.colour[set].get(), 0, 0, 0};
        TargetView dv{set < 2 ? e.depth[set].get() : nullptr, 0, 0, 0};
        l->set_render_targets(std::span<const TargetView>(&cv, 1), set < 2 ? &dv : nullptr);
        n.targets++;
    }

    void pipeline() {
        if (set < 0) return;
        pipe = int(pick(std::uint32_t(e.pipes[set].size())));
        l->set_pipeline(e.pipes[set][pipe].p.get());
        n.pipelines++;
    }

    void draw() {
        if (set < 0) {
            targets();
            n.fixed++;
        }
        if (pipe < 0) pipeline();
        if (pick(100) < 85) user();
        if (e.pipes[set][pipe].rect && pick(2)) {
            l->set_topology(topology::rect_list);
            l->draw(3, 1, 10, 0);
            l->set_topology(topology::triangle_list);
            n.rect_draws++;
        } else if (pick(10) < 7) {
            l->draw_indexed(6, 1, 0, 0, 0);
        } else {
            l->draw(6, 1, 4, 0);
        }
        n.draws++;
        if (bad_left && !--bad_left) vertices(variant, false);
        if (none_left && !--none_left) l->set_descriptor_table(none_binding, heap(none_binding));
    }

    void mesh_draw() {
        if (set != 0 || e.mesh.empty()) return;
        user();
        l->set_mesh_pipeline(e.mesh[pick(std::uint32_t(e.mesh.size()))].get());
        l->draw_mesh(1, 1, 1);
        n.mesh_draws++;
    }

    void table() {
        const std::uint32_t b = pick(3);
        const bool none = faults && pick(100) < 12;
        DescriptorHeap* h = heap(b);
        l->set_descriptor_table(b, none ? nullptr : h);
        if (none) {
            none_binding = b;
            none_left = 1 + pick(3);
        }
        n.tables++;
        n.null_tables += none;
    }

    void viewport() {
        const float s = float(kSize[set < 0 ? 0 : set]);
        const Viewport v[5] = {{0, 0, s, s, 0, 1},
                               {0, 0, s / 2, s, 0, 1},
                               {s / 4, s / 4, s / 2, s / 2, 0, 1},
                               {0, 0, s, s, 0.25f, 0.75f},
                               {-s / 4, 0, s, s, 0, 1}};
        l->set_viewport(v[pick(5)]);
    }

    void scissor() {
        const std::int32_t s = std::int32_t(kSize[set < 0 ? 0 : set]);
        const gta6rt::gpu::Rect r[4] = {{0, 0, s, s}, {s / 4, 0, s, s / 2}, {0, s / 3, s / 2, s}, {-5, -5, s + 10, s + 10}};
        l->set_scissor(r[pick(4)]);
    }

    void blend() {
        const std::array<float, 4> f[3] = {{0.5f, 0.5f, 0.5f, 0.5f}, {1, 0.25f, 0, 0.75f}, {0, 1, 0.5f, 0.25f}};
        l->set_blend_factor(f[pick(3)]);
    }

    void stencil() {
        const std::uint32_t kind = pick(3);
        if (kind != 2) front = pick(4);
        if (kind == 0)
            l->set_stencil_ref(front);
        else
            l->set_stencil_refs(front, pick(4));
    }

    void clear() {
        const std::uint32_t s = pick(3);
        if (s < 2 && pick(2)) {
            l->clear_depth_stencil({e.depth[s].get(), 0, 0, 0}, pick(4) != 0, 0.3f + unit() * 0.7f, pick(2), std::uint8_t(pick(4)));
        } else {
            l->clear_render_target({e.colour[s].get(), 0, 0, 0}, {unit(), unit(), unit(), 1});
        }
        n.clears++;
    }

    void copy() {
        const std::uint32_t at = pick(15) * 256;
        l->copy_buffer(e.gpu_data.get(), at, e.upload.get(), at, 256);
        n.copies++;
    }

    void dispatch() {
        std::array<std::uint32_t, 32> u{};
        u[0] = rng();
        u[1] = pick(kOutBytes / 64 - 1) * 64;
        u[2] = 16;
        u[9] = pick(16);
        l->set_compute_pipeline(e.kernel.get());
        l->set_user_data(0, u);
        l->dispatch(1, 1, 1);
        if (pick(2)) {
            Barrier b;
            b.type = BarrierType::uav;
            l->barrier(std::span<const Barrier>(&b, 1));
        }
        n.dispatches++;
    }

    void barrier() {
        Barrier b;
        b.resource = e.gpu_data.get();
        b.before = kCopyDest;
        b.after = kVertexBuffer;
        l->barrier(std::span<const Barrier>(&b, 1));
        n.barriers++;
    }

    void begin_pass() {
        set = int(pick(3));
        pipe = -1;
        RenderPassDesc d;
        d.targets[0].view = {e.colour[set].get(), 0, 0, 0};
        if (pick(4) == 0) {
            d.targets[0].load = LoadOp::clear;
            d.targets[0].clear = {unit(), unit(), unit(), 1};
        }
        d.target_count = 1;
        if (set < 2) d.depth = {e.depth[set].get(), 0, 0, 0};
        l->begin_render_pass(d);
        in_pass = true;
        n.passes++;
    }

    void end_pass() {
        l->end_render_pass();
        in_pass = false;
        set = pipe = -1;
    }

    void step() {
        const std::uint32_t r = pick(100);
        if (r < 32) return draw();
        if (r < 45) return pipeline();
        if (r < 51) return table();
        if (r < 57) return viewport();
        if (r < 62) return scissor();
        if (r < 66) return blend();
        if (r < 73) return stencil();
        if (r < 77) {
            const bool bad = faults && pick(100) < 12;
            n.bad_vb += bad;
            if (bad) bad_left = 1 + pick(3);
            return vertices(pick(2), bad);
        }
        if (r < 80) return mesh_draw();
        if (in_pass) {
            if (r < 90) end_pass();
            return;
        }
        if (r < 84) return targets();
        if (r < 87) return clear();
        if (r < 89) return copy();
        if (r < 91) return dispatch();
        if (r < 92) return barrier();
        if (r < 95) return begin_pass();
        user();
    }
};

std::vector<std::unique_ptr<CommandList>> record_case(Env& e, std::uint32_t seed, std::uint32_t ops, Counts& n) {
    std::vector<std::unique_ptr<CommandList>> lists;
    Gen g{e, std::mt19937(seed), n};
    g.faults = seed % 5 < 3;
    const std::uint32_t parts = 1 + seed % 3;
    for (std::uint32_t part = 0; part < parts; ++part) {
        lists.push_back(e.dev->create_command_list(QueueType::direct));
        g.l = lists.back().get();
        g.begin_list();
        for (std::uint32_t i = 0; i < ops / parts; ++i) g.step();
        if (g.in_pass) g.end_pass();
        CHECK(g.l->close() == Status::ok, "seed %u: close", seed);
    }
    return lists;
}

std::uint32_t triples(const Env& e, std::uint32_t set) {
    const std::uint32_t pipes = std::uint32_t(e.pipes[set].size());
    return pipes * pipes * 4;
}

std::uint32_t cells(std::uint32_t set) { return (kSize[set] / 8) * (kSize[set] / 8); }

std::unique_ptr<CommandList> record_triples(Env& e, std::uint32_t set, std::uint32_t first, Counts& n) {
    auto l = e.dev->create_command_list(QueueType::direct);
    DescriptorHeap* heaps[3] = {e.images[0].get(), e.samplers[0].get(), e.images2[0].get()};
    l->set_root_layout(e.root.get());
    l->set_heap_base(e.compute_out->host_gpu_address());
    for (std::uint32_t b = 0; b < 3; ++b) l->set_descriptor_table(b, heaps[b]);
    const std::uint64_t va = e.vb->gpu_va();
    const VertexBufferView v[2] = {{va, 208, 16}, {va + kUvAt, 104, 8}};
    l->set_vertex_buffers(0, v);
    l->set_index_buffer({va + kIndexAt, 12, format::r16_uint});
    l->set_topology(topology::triangle_list);
    TargetView cv{e.colour[set].get(), 0, 0, 0};
    TargetView dv{set < 2 ? e.depth[set].get() : nullptr, 0, 0, 0};
    l->set_render_targets(std::span<const TargetView>(&cv, 1), set < 2 ? &dv : nullptr);
    const std::uint32_t pipes = std::uint32_t(e.pipes[set].size()), row = kSize[set] / 8;
    const std::uint32_t last = std::min(first + cells(set), triples(e, set));
    for (std::uint32_t t = first; t < last; ++t) {
        const std::uint32_t a = t / (pipes * 4), b = (t / 4) % pipes, none = t % 4, cell = t - first;
        const float x = -1.0f + 2.0f * float(cell % row) / float(row), y = -1.0f + 2.0f * float(cell / row) / float(row);
        const float w = 2.0f / float(row);
        for (std::uint32_t k = 0; k < 3; ++k) {
            std::array<std::uint32_t, 32> u{};
            const bool flip = (t + k) & 1;
            u[0] = fbits(flip ? x + w : x);
            u[1] = fbits(y);
            u[2] = fbits(flip ? x : x + w);
            u[3] = fbits(y + w);
            u[4] = fbits(0.6f - 0.1f * float(k));
            u[5] = fbits(k == 0 ? 1.0f : 0.4f);
            u[6] = fbits(k == 1 ? 1.0f : 0.5f);
            u[7] = fbits(k == 2 ? 1.0f : 0.6f);
            u[8] = fbits(1.0f);
            u[9] = (t + k * 5) % 16;
            u[10] = (t + k) % 4;
            u[11] = (t * 3 + k) % 16;
            u[12] = u[13] = u[14] = fbits(0.75f);
            l->set_user_data(0, u);
            if (k == 1 && none) l->set_descriptor_table(none - 1, nullptr);
            l->set_pipeline(e.pipes[set][k == 1 ? b : a].p.get());
            l->draw_indexed(6, 1, 0, 0, 0);
            if (k == 1 && none) l->set_descriptor_table(none - 1, heaps[none - 1]);
            n.draws++;
        }
    }
    CHECK(l->close() == Status::ok, "set %u triples from %u: close", set, first);
    n.lists++;
    return l;
}

struct Result {
    std::array<std::vector<std::uint8_t>, 5> px;
    std::vector<std::uint8_t> out;
    Status exec = Status::ok, idle = Status::ok;
    bool read = true;
};

bool submit(Env& e, CommandList& l, const char* what) {
    if (l.close() != Status::ok) {
        CHECK(false, "%s: close", what);
        return false;
    }
    CommandList* one[] = {&l};
    const Status s = e.q->execute(one);
    const Status w = e.q->wait_idle(20'000'000'000ull);
    CHECK(s == Status::ok && w == Status::ok, "%s: execute %s, idle %s", what, status_name(s), status_name(w));
    return s == Status::ok && w == Status::ok;
}

void full_rect(CommandList& l, float z, float r, float g) {
    std::array<std::uint32_t, 32> u{};
    u[0] = u[1] = fbits(-1.0f);
    u[2] = u[3] = fbits(1.0f);
    u[4] = fbits(z);
    u[5] = fbits(r);
    u[6] = fbits(g);
    l.set_user_data(0, u);
    l.draw_indexed(6, 1, 0, 0, 0);
}

Result run(Env& e, std::span<CommandList* const> lists, int mode) {
    Result r;
    gta6rt::metal::set_state_cache(0);
    {
        auto l = e.dev->create_command_list(QueueType::direct);
        for (std::uint32_t s = 0; s < 3; ++s) l->clear_render_target({e.colour[s].get(), 0, 0, 0}, {0.1f, 0.2f, 0.3f, 1});
        for (std::uint32_t s = 0; s < 2; ++s) {
            l->clear_render_target({e.probe[s].get(), 0, 0, 0}, {0, 0, 0, 0});
            l->clear_depth_stencil({e.depth[s].get(), 0, 0, 0}, true, 1.0f, true, 0);
        }
        submit(e, *l, "prepare");
    }
    std::memset(e.compute_out->cpu_pointer(), 0, kOutBytes);

    gta6rt::metal::set_state_cache(mode);
    r.exec = e.q->execute(lists);
    r.idle = e.q->wait_idle(20'000'000'000ull);
    gta6rt::metal::set_state_cache(0);

    {
        auto l = e.dev->create_command_list(QueueType::direct);
        l->set_root_layout(e.root.get());
        const std::uint64_t va = e.vb->gpu_va();
        const VertexBufferView v[2] = {{va, 208, 16}, {va + kUvAt, 104, 8}};
        l->set_vertex_buffers(0, v);
        l->set_index_buffer({va + kIndexAt, 12, format::r16_uint});
        l->set_topology(topology::triangle_list);
        for (std::uint32_t s = 0; s < 2; ++s) {
            TargetView cv{e.probe[s].get(), 0, 0, 0}, dv{e.depth[s].get(), 0, 0, 0};
            l->set_render_targets(std::span<const TargetView>(&cv, 1), &dv);
            l->set_pipeline(e.depth_probe[s].get());
            for (std::uint32_t k = 0; k < 15; ++k) full_rect(*l, (float(k) + 0.5f) / 15.0f, 17.0f / 255.0f, 0);
            l->set_pipeline(e.stencil_probe[s].get());
            const std::uint32_t refs[12] = {0, 1, 2, 3, 4, 5, 6, 255, 254, 253, 252, 251};
            for (std::uint32_t k = 0; k < 12; ++k) {
                l->set_stencil_ref(refs[k]);
                full_rect(*l, 0.5f, 0, float((k + 1) * 20) / 255.0f);
            }
        }
        r.read = submit(e, *l, "probe");
    }
    for (std::uint32_t i = 0; i < 5; ++i) {
        Texture* t = i < 3 ? e.colour[i].get() : e.probe[i - 3].get();
        r.read = test::read_texture(*e.dev, *e.q, *t, 4, r.px[i]) && r.read;
    }
    const auto* out = static_cast<const std::uint8_t*>(e.compute_out->cpu_pointer());
    r.out.assign(out, out + kOutBytes);
    return r;
}

std::uint32_t differences(const Result& a, const Result& b, const char* what, std::uint32_t seed, bool report) {
    static const char* names[5] = {"colour 0", "colour 1", "colour 2", "depth and stencil 0", "depth and stencil 1"};
    std::uint32_t found = 0;
    if (a.exec != b.exec || a.idle != b.idle) {
        ++found;
        if (report)
            std::printf("seed %u, %s: execute %s against %s, idle %s against %s\n", seed, what, status_name(a.exec),
                        status_name(b.exec), status_name(a.idle), status_name(b.idle));
    }
    for (std::uint32_t i = 0; i < 5; ++i) {
        const auto& x = a.px[i];
        const auto& y = b.px[i];
        std::size_t bad = x.size() != y.size() ? 1 : 0, first = 0;
        for (std::size_t k = 0; k + 3 < x.size() && x.size() == y.size(); k += 4)
            if (std::memcmp(&x[k], &y[k], 4)) {
                if (!bad) first = k / 4;
                ++bad;
            }
        if (!bad) continue;
        ++found;
        const std::uint32_t w = kSize[i < 3 ? i : i - 3];
        if (report && x.size() == y.size())
            std::printf("seed %u, %s: %s differs in %zu pixels, first at %zu,%zu: %02x%02x%02x%02x against %02x%02x%02x%02x\n",
                        seed, what, names[i], bad, first % w, first / w, x[first * 4], x[first * 4 + 1], x[first * 4 + 2],
                        x[first * 4 + 3], y[first * 4], y[first * 4 + 1], y[first * 4 + 2], y[first * 4 + 3]);
    }
    if (a.out != b.out) {
        ++found;
        if (report) std::printf("seed %u, %s: compute output differs\n", seed, what);
    }
    return found;
}

std::uint32_t drawn(const Result& r) {
    std::uint32_t n = 0;
    const std::uint8_t back[4] = {26, 51, 77, 255};
    for (std::uint32_t i = 0; i < 3; ++i)
        for (std::size_t k = 0; k + 3 < r.px[i].size(); k += 4) n += std::memcmp(&r.px[i][k], back, 4) != 0;
    return n;
}

}  // namespace
