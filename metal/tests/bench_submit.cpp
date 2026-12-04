#include "test_util.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <random>
#include <sys/resource.h>
#include <time.h>

using namespace gta6rt::gpu;

namespace {

constexpr std::uint32_t kRenderTarget = 0x4, kUav = 0x8, kDepthWrite = 0x10, kShaderResource = 0x40 | 0x80,
                        kCopyDest = 0x400, kCopySource = 0x800, kVertexBuffer = 0x1;
constexpr std::uint32_t kPlacedBytes = 16384, kMeshBytes = 256, kMeshes = 512;

struct Options {
    std::uint32_t draws = 3000, runs = 15, warm = 3, placed = 2000, lists = 6, small = 64, slots = 4096;
    std::uint32_t seed = 1;
    const char* label = "current";
};

double wall_us() {
    return double(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count()) / 1e3;
}

double thread_us() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return double(t.tv_sec) * 1e6 + double(t.tv_nsec) / 1e3;
}

double process_us() {
    rusage r{};
    getrusage(RUSAGE_SELF, &r);
    return double(r.ru_utime.tv_sec + r.ru_stime.tv_sec) * 1e6 + double(r.ru_utime.tv_usec + r.ru_stime.tv_usec);
}

struct Series {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    double at(double p) const {
        if (v.empty()) return 0;
        std::vector<double> s = v;
        std::sort(s.begin(), s.end());
        return s[std::min(s.size() - 1, std::size_t(p * double(s.size())))];
    }
    double median() const { return at(0.5); }
    double low() const { return at(0.0); }
};

std::uint32_t fbits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

struct Step {
    std::uint32_t pipeline = 0, mesh = 0, viewport = 0;
    std::array<std::uint32_t, 32> user{};
};

struct Pass {
    std::uint32_t kind = 0, first = 0, count = 0, list = 0;
};

struct Env {
    Options opt;
    std::unique_ptr<Device> dev;
    std::unique_ptr<Queue> q;
    std::unique_ptr<ShaderLibrary> lib;
    std::unique_ptr<RootLayout> root;
    std::unique_ptr<Sampler> sampler;
    std::vector<std::unique_ptr<Texture>> textures;
    std::unique_ptr<DescriptorHeap> images, samplers, images2, scratch_a, scratch_b;
    std::unique_ptr<Heap> arena;
    std::vector<std::unique_ptr<Buffer>> placed;
    std::unique_ptr<Buffer> upload, gpu_data, compute_out, readback, own_vb;
    std::unique_ptr<Texture> shadow, colour, depth, colour2, depth2, ui, copy_dst;
    std::unique_ptr<ComputePipeline> kernel;
    std::array<std::vector<std::unique_ptr<RenderPipeline>>, 3> pipelines;
    std::vector<Step> steps;
    std::vector<Pass> passes;
    std::vector<std::unique_ptr<CommandList>> lists;
    std::uint64_t mesh_va = 0;
};

std::unique_ptr<Texture> target(Env& e, std::uint32_t fmt, std::uint32_t size, std::uint32_t use, const char* label) {
    TextureDesc td;
    td.format = fmt;
    td.width = td.height = size;
    td.usage = use;
    td.label = label;
    return e.dev->create_texture(td);
}

void add_pipeline(Env& e, std::uint32_t kind, const char* vs, const char* ps, bool two_slots, CullMode cull, bool depth_write,
                  CompareFunc func, bool blend, std::int32_t bias) {
    RenderPipelineDesc pd;
    pd.vs = {e.lib.get(), vs};
    if (ps) pd.ps = {e.lib.get(), ps};
    if (two_slots)
        pd.inputs = {{0, format::r32g32_float, 0, 0}, {1, format::r32g32_float, 1, 0}};
    else
        pd.inputs = {{0, format::r32g32_float, 0, 0}, {1, format::r32g32_float, 0, 8}};
    if (kind != 0) {
        pd.rt_formats[0] = format::r8g8b8a8_unorm;
        pd.rt_count = 1;
        if (blend) {
            pd.blend[0].enable = true;
            pd.blend[0].src = Blend::blend_factor;
            pd.blend[0].dst = Blend::inv_blend_factor;
        }
    }
    if (kind != 2) {
        pd.depth_format = format::d32_float;
        pd.depth_stencil.depth_test = true;
        pd.depth_stencil.depth_write = depth_write;
        pd.depth_stencil.depth_func = func;
    }
    pd.raster.cull = cull;
    pd.raster.depth_bias = bias;
    pd.root = e.root.get();
    auto p = e.dev->create_render_pipeline(pd);
    CHECK(p && p->status() == Status::ok, "pipeline %s/%s: %s", vs, ps ? ps : "-", p ? p->error().c_str() : "null");
    if (p) e.pipelines[kind].push_back(std::move(p));
}

bool setup(Env& e) {
    e.dev = gta6rt::metal::create_device();
    if (!e.dev) return false;
    e.q = e.dev->create_queue(QueueType::direct, "bench");
    RootLayoutDesc rd;
    rd.tables = {{0, DescriptorKind::texture}, {1, DescriptorKind::sampler}, {2, DescriptorKind::texture}};
    e.root = e.dev->create_root_layout(rd);
    std::string err;
    e.lib = e.dev->create_library_msl(test::read_file(test::shader_path("submit.metal")), MslOptions{}, &err);
    CHECK(e.lib != nullptr, "library: %s", err.c_str());
    if (!e.lib) return false;

    SamplerDesc smp;
    smp.min = smp.mag = smp.mip = Filter::point;
    smp.u = smp.v = smp.w = AddressMode::clamp;
    e.sampler = e.dev->create_sampler(smp);
    e.images = e.dev->create_descriptor_heap({DescriptorKind::texture, 1024, "bench images"});
    e.images2 = e.dev->create_descriptor_heap({DescriptorKind::texture, 1024, "bench images 2"});
    e.samplers = e.dev->create_descriptor_heap({DescriptorKind::sampler, 16, "bench samplers"});
    e.scratch_a = e.dev->create_descriptor_heap({DescriptorKind::texture, 8192, "bench copy source"});
    e.scratch_b = e.dev->create_descriptor_heap({DescriptorKind::texture, 8192, "bench copy destination"});
    for (std::uint32_t i = 0; i < 8; ++i) {
        TextureDesc td;
        td.format = format::r8g8b8a8_unorm;
        td.width = td.height = 4;
        td.memory = MemoryKind::shared;
        auto t = e.dev->create_texture(td);
        std::uint8_t px[64];
        for (std::uint32_t k = 0; k < 16; ++k) {
            px[k * 4 + 0] = std::uint8_t(255 - i * 20);
            px[k * 4 + 1] = std::uint8_t(60 + k * 10);
            px[k * 4 + 2] = std::uint8_t(100 + i * 15);
            px[k * 4 + 3] = 255;
        }
        CHECK(t && t->write_region(0, 0, 0, 0, 4, 4, px, 16) == Status::ok, "texture %u", i);
        e.textures.push_back(std::move(t));
    }
    for (std::uint32_t s = 0; s < 1024; ++s) {
        e.images->write_texture(s, e.textures[s % 8].get());
        e.images2->write_texture(s, e.textures[(s + 3) % 8].get());
    }
    for (std::uint32_t s = 0; s < 8192; ++s) e.scratch_a->write_texture(s, e.textures[s % 8].get());
    for (std::uint32_t s = 0; s < 16; ++s) e.samplers->write_sampler(s, e.sampler.get());

    HeapDesc hd;
    hd.size = std::uint64_t(e.opt.placed) * kPlacedBytes + (1u << 20);
    hd.memory = MemoryKind::shared;
    hd.console_arena = true;
    hd.label = "bench arena";
    e.arena = e.dev->create_heap(hd);
    CHECK(e.arena && e.arena->arena() && e.arena->arena()->cpu_pointer(), "arena");
    if (!e.arena || !e.arena->arena()) return false;
    for (std::uint32_t i = 0; i < e.opt.placed; ++i) {
        BufferDesc bd{kPlacedBytes, MemoryKind::shared, usage::vertex, nullptr};
        e.placed.push_back(e.dev->create_placed_buffer(e.arena.get(), std::uint64_t(i) * kPlacedBytes, bd));
    }
    const std::uint64_t mesh_offset = std::uint64_t(e.opt.placed) * kPlacedBytes;
    e.mesh_va = e.arena->va_base() + mesh_offset;
    auto* mesh = static_cast<std::uint8_t*>(e.arena->arena()->cpu_pointer()) + mesh_offset;
    for (std::uint32_t m = 0; m < kMeshes; ++m) {
        const float inter[16] = {0, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1, 0, 1};
        const float pos[8] = {0, 0, 1, 0, 1, 1, 0, 1};
        const std::uint16_t idx[6] = {0, 1, 2, 0, 2, 3};
        std::uint8_t* at = mesh + std::uint64_t(m) * kMeshBytes;
        std::memcpy(at, inter, sizeof inter);
        std::memcpy(at + 64, pos, sizeof pos);
        std::memcpy(at + 96, pos, sizeof pos);
        std::memcpy(at + 128, idx, sizeof idx);
    }

    BufferDesc up{1 << 16, MemoryKind::upload, usage::copy, "bench upload"};
    e.upload = e.dev->create_buffer(up);
    BufferDesc gd{1 << 16, MemoryKind::device_local, usage::copy | usage::vertex, "bench gpu data"};
    e.gpu_data = e.dev->create_buffer(gd);
    BufferDesc cd{1 << 16, MemoryKind::shared, usage::unordered_access, "bench compute out"};
    e.compute_out = e.dev->create_buffer(cd);
    BufferDesc rb{64 * 64 * 4, MemoryKind::readback, usage::copy, "bench readback"};
    e.readback = e.dev->create_buffer(rb);
    CHECK(e.upload && e.gpu_data && e.compute_out && e.readback, "buffers");

    e.shadow = target(e, format::d32_float, 512, usage::depth_stencil | usage::shader_read, "bench shadow");
    e.colour = target(e, format::r8g8b8a8_unorm, 256, usage::render_target | usage::shader_read, "bench colour");
    e.depth = target(e, format::d32_float, 256, usage::depth_stencil, "bench depth");
    e.colour2 = target(e, format::r8g8b8a8_unorm, 128, usage::render_target | usage::shader_read, "bench colour 2");
    e.depth2 = target(e, format::d32_float, 128, usage::depth_stencil, "bench depth 2");
    e.ui = target(e, format::r8g8b8a8_unorm, 64, usage::render_target | usage::shader_read, "bench ui");
    e.copy_dst = target(e, format::r8g8b8a8_unorm, 128, usage::shader_read, "bench copy");
    CHECK(e.shadow && e.colour && e.depth && e.colour2 && e.depth2 && e.ui && e.copy_dst, "targets");

    ComputePipelineDesc kd;
    kd.cs = {e.lib.get(), "cs_tint"};
    kd.threads = {64, 1, 1};
    kd.root = e.root.get();
    e.kernel = e.dev->create_compute_pipeline(kd);
    CHECK(e.kernel && e.kernel->status() == Status::ok, "kernel: %s", e.kernel ? e.kernel->error().c_str() : "null");

    const char* vss[] = {"vs_plain", "vs_table", "vs_table0"};
    const char* pss[] = {"ps_tint", "ps_tex", "ps_tex2", "ps_push1", "ps_two"};
    const CullMode culls[] = {CullMode::none, CullMode::back, CullMode::front};
    for (std::uint32_t i = 0; i < 4; ++i)
        add_pipeline(e, 0, vss[i % 2], nullptr, i & 1, culls[i % 2], true, i < 2 ? CompareFunc::less : CompareFunc::less_equal,
                     false, i == 3 ? 4 : 0);
    for (std::uint32_t i = 0; i < 16; ++i)
        add_pipeline(e, 1, vss[i % 3], pss[i % 5], (i / 2) & 1, culls[i % 2], i % 4 != 3,
                     i % 3 ? CompareFunc::less_equal : CompareFunc::always, i % 8 == 7, i % 6 == 5 ? 2 : 0);
    for (std::uint32_t i = 0; i < 6; ++i)
        add_pipeline(e, 2, vss[i % 3], pss[(i + 1) % 5], i & 1, CullMode::none, false, CompareFunc::always, i % 2 == 1, 0);
    return test::failures == 0;
}

void build_script(Env& e) {
    std::mt19937 rng(e.opt.seed);
    const std::uint32_t n = e.opt.draws;
    const std::uint32_t share[6] = {20, 30, 20, 10, 15, 5};
    const std::uint32_t kinds[6] = {0, 1, 1, 1, 1, 2};
    std::uint32_t first = 0;
    for (std::uint32_t p = 0; p < 6; ++p) {
        const std::uint32_t count = p == 5 ? n - first : n * share[p] / 100;
        e.passes.push_back({kinds[p], first, count, p % e.opt.lists});
        first += count;
    }
    e.steps.resize(n);
    for (const Pass& pass : e.passes) {
        std::uint32_t pipeline = 0, mesh = 0, viewport = 0, pipeline_left = 0, mesh_left = 0;
        const std::uint32_t pipelines = std::uint32_t(e.pipelines[pass.kind].size());
        for (std::uint32_t i = 0; i < pass.count; ++i) {
            if (!pipeline_left) {
                pipeline = rng() % pipelines;
                pipeline_left = 2 + rng() % 5;
            }
            if (!mesh_left) {
                mesh = rng() % kMeshes;
                mesh_left = 1 + rng() % 4;
            }
            --pipeline_left;
            --mesh_left;
            if (rng() % 200 == 0) viewport = (viewport + 1) % 3;
            Step& s = e.steps[pass.first + i];
            s.pipeline = pipeline;
            s.mesh = mesh;
            s.viewport = viewport;
            const float x = float(i % 32) / 16.0f - 1.0f, y = float((i / 32) % 32) / 16.0f - 1.0f;
            s.user[0] = fbits(x);
            s.user[1] = fbits(y);
            s.user[2] = fbits(x + 0.05f);
            s.user[3] = fbits(y + 0.05f);
            s.user[4] = fbits(0.1f + float(i % 100) * 0.008f);
            s.user[5] = fbits(float(i % 7) / 7.0f);
            s.user[6] = fbits(float(i % 5) / 5.0f);
            s.user[7] = fbits(float(i % 3) / 3.0f);
            s.user[8] = fbits(1.0f);
            s.user[9] = rng() % 1024;
            s.user[10] = rng() % 16;
            s.user[11] = rng() % 1024;
            s.user[12] = s.user[13] = s.user[14] = fbits(0.5f);
            for (std::uint32_t k = 15; k < 32; ++k) s.user[k] = rng();
        }
    }
    for (std::uint32_t i = 0; i < e.opt.lists; ++i) e.lists.push_back(e.dev->create_command_list(QueueType::direct));
}

void barrier(CommandList& l, Resource* r, std::uint32_t before, std::uint32_t after) {
    Barrier b;
    b.resource = r;
    b.before = before;
    b.after = after;
    l.barrier(std::span<const Barrier>(&b, 1));
}

void begin_list(Env& e, CommandList& l) {
    l.set_root_layout(e.root.get());
    l.set_heap_base(e.compute_out->host_gpu_address());
    l.set_descriptor_table(0, e.images.get());
    l.set_descriptor_table(1, e.samplers.get());
    l.set_descriptor_table(2, e.images2.get());
}

void record_pass(Env& e, CommandList& l, const Pass& pass, std::uint32_t index) {
    Texture* colour = pass.kind == 0 ? nullptr : pass.kind == 2 ? e.ui.get() : index == 4 ? e.colour2.get() : e.colour.get();
    Texture* depth = pass.kind == 0 ? e.shadow.get() : pass.kind == 2 ? nullptr : index == 4 ? e.depth2.get() : e.depth.get();
    const float size = float(colour ? colour->desc().width : depth->desc().width);
    TargetView cv{colour, 0, 0, 0}, dv{depth, 0, 0, 0};
    l.set_render_targets(colour ? std::span<const TargetView>(&cv, 1) : std::span<const TargetView>(), depth ? &dv : nullptr);
    if (index != 2 && index != 3) {
        if (colour) l.clear_render_target(cv, {0, 0, 0, 1});
        if (depth) l.clear_depth_stencil(dv, true, 1.0f, false, 0);
    }
    const Viewport viewports[3] = {{0, 0, size, size, 0, 1}, {0, 0, size / 2, size, 0, 1}, {0, 0, size, size / 2, 0, 1}};
    const std::array<float, 4> blend{0.5f, 0.5f, 0.5f, 0.5f};
    const auto& pipelines = e.pipelines[pass.kind];
    for (std::uint32_t i = 0; i < pass.count; ++i) {
        const Step& s = e.steps[pass.first + i];
        const std::uint64_t va = e.mesh_va + std::uint64_t(s.mesh) * kMeshBytes;
        const VertexBufferView one[1] = {{va, 64, 16}};
        const VertexBufferView two[2] = {{va + 64, 32, 8}, {va + 96, 32, 8}};
        const bool two_slots = pass.kind == 0 ? s.pipeline & 1 : pass.kind == 1 ? (s.pipeline / 2) & 1 : s.pipeline & 1;
        const Viewport& vp = viewports[s.viewport];
        l.set_pipeline(pipelines[s.pipeline].get());
        if (two_slots)
            l.set_vertex_buffers(0, two);
        else
            l.set_vertex_buffers(0, one);
        l.set_index_buffer({va + 128, 12, format::r16_uint});
        l.set_topology(topology::triangle_list);
        l.set_user_data(0, s.user);
        l.set_code_base(0x1000 + s.pipeline);
        l.set_viewport(vp);
        l.set_scissor({0, 0, std::int32_t(vp.width), std::int32_t(vp.height)});
        l.set_blend_factor(blend);
        l.set_stencil_refs(1, 1);
        l.draw_indexed(6, 1, 0, 0, 0);
    }
}

void record_dispatches(Env& e, CommandList& l, std::uint32_t n) {
    l.set_compute_pipeline(e.kernel.get());
    for (std::uint32_t i = 0; i < n; ++i) {
        std::array<std::uint32_t, 32> user{};
        user[0] = i;
        user[1] = i * 1024;
        user[2] = 256;
        user[9] = i % 1024;
        l.set_user_data(0, user);
        l.set_code_base(0x2000 + i);
        l.dispatch(4, 1, 1);
        if (i & 1) {
            Barrier b;
            b.type = BarrierType::uav;
            l.barrier(std::span<const Barrier>(&b, 1));
        }
    }
}

void record_frame(Env& e) {
    for (auto& l : e.lists) {
        l->reset();
        begin_list(e, *l);
    }
    for (std::uint32_t p = 0; p < e.passes.size(); ++p) {
        const Pass& pass = e.passes[p];
        CommandList& l = *e.lists[pass.list];
        if (p == 0) {
            for (std::uint32_t i = 0; i < 8; ++i) l.copy_buffer(e.gpu_data.get(), i * 4096, e.upload.get(), i * 4096, 4096);
            barrier(l, e.gpu_data.get(), kCopyDest, kVertexBuffer);
        }
        if (p == 1) {
            barrier(l, e.shadow.get(), kDepthWrite, kShaderResource);
            record_dispatches(e, l, 4);
        }
        if (p == 3) barrier(l, e.compute_out.get(), kUav, kShaderResource);
        if (p == 4) {
            barrier(l, e.colour.get(), kRenderTarget, kCopySource);
            TextureCopy c;
            c.src = e.colour.get();
            c.dst = e.copy_dst.get();
            c.width = c.height = 128;
            l.copy_texture(c);
            c.src_x = c.src_y = 128;
            l.copy_texture(c);
            barrier(l, e.colour.get(), kCopySource, kRenderTarget);
            record_dispatches(e, l, 2);
        }
        record_pass(e, l, pass, p);
        if (p == 5) {
            barrier(l, e.ui.get(), kRenderTarget, kCopySource);
            BufferTextureCopy c;
            c.buffer = e.readback.get();
            c.texture = e.ui.get();
            c.row_pitch = 64 * 4;
            l.copy_texture_to_buffer(c);
            barrier(l, e.ui.get(), kCopySource, kRenderTarget);
            barrier(l, e.shadow.get(), kShaderResource, kDepthWrite);
        }
    }
    for (auto& l : e.lists) CHECK(l->close() == Status::ok, "close");
}

struct FrameTimes {
    Series record, record_cpu, execute, execute_cpu, wait, process;
};

void run_frames(Env& e, FrameTimes& t) {
    for (std::uint32_t run = 0; run < e.opt.warm + e.opt.runs; ++run) {
        const double p0 = process_us();
        const double r0 = wall_us(), rc0 = thread_us();
        record_frame(e);
        const double r1 = wall_us(), rc1 = thread_us();
        Status st = Status::ok;
        for (auto& l : e.lists) {
            CommandList* one[] = {l.get()};
            const Status s = e.q->execute(one);
            if (s != Status::ok) st = s;
        }
        const double x1 = wall_us(), xc1 = thread_us();
        const Status idle = e.q->wait_idle(20'000'000'000ull);
        const double w1 = wall_us();
        const double p1 = process_us();
        CHECK(st == Status::ok && idle == Status::ok, "frame %u: execute %d, idle %d", run, int(st), int(idle));
        if (run < e.opt.warm) continue;
        t.record.add(r1 - r0);
        t.record_cpu.add(rc1 - rc0);
        t.execute.add(x1 - r1);
        t.execute_cpu.add(xc1 - rc1);
        t.wait.add(w1 - x1);
        t.process.add(p1 - p0);
    }
}

void small_submissions(Env& e, Series& copy_us, Series& signal_us) {
    auto l = e.dev->create_command_list(QueueType::direct);
    l->copy_buffer(e.gpu_data.get(), 0, e.upload.get(), 0, 256);
    CHECK(l->close() == Status::ok, "close");
    CommandList* one[] = {l.get()};
    auto fence = e.dev->create_fence(0);
    std::uint64_t value = 0;
    for (std::uint32_t run = 0; run < e.opt.warm + e.opt.runs; ++run) {
        const double t0 = thread_us();
        for (std::uint32_t i = 0; i < e.opt.small; ++i) e.q->execute(one);
        const double t1 = thread_us();
        e.q->wait_idle(20'000'000'000ull);
        const double t2 = thread_us();
        for (std::uint32_t i = 0; i < e.opt.small; ++i) e.q->signal(fence.get(), ++value);
        const double t3 = thread_us();
        e.q->wait_idle(20'000'000'000ull);
        if (run < e.opt.warm) continue;
        copy_us.add((t1 - t0) / e.opt.small);
        signal_us.add((t3 - t2) / e.opt.small);
    }
}

void descriptor_copies(Env& e, Series& across_ns, Series& within_ns, Series& write_ns) {
    const std::uint32_t n = std::min<std::uint32_t>(e.opt.slots, 4096);
    for (std::uint32_t run = 0; run < e.opt.warm + e.opt.runs; ++run) {
        const double t0 = thread_us();
        for (std::uint32_t k = 0; k < 8; ++k) e.scratch_b->copy(k * 16, *e.scratch_a, k * 8, n);
        const double t1 = thread_us();
        for (std::uint32_t k = 0; k < 8; ++k) e.scratch_b->copy(4096, *e.scratch_b, k * 4, n);
        const double t2 = thread_us();
        for (std::uint32_t k = 0; k < 8; ++k)
            for (std::uint32_t s = 0; s < n; ++s) e.scratch_b->write_texture(s, e.textures[(s + k) % 8].get());
        const double t3 = thread_us();
        if (run < e.opt.warm) continue;
        across_ns.add((t1 - t0) * 1e3 / (8.0 * n));
        within_ns.add((t2 - t1) * 1e3 / (8.0 * n));
        write_ns.add((t3 - t2) * 1e3 / (8.0 * n));
    }
}

}  // namespace

int main(int argc, char** argv) {
    Env e;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto num = [&] { return i + 1 < argc ? std::uint32_t(std::strtoul(argv[++i], nullptr, 0)) : 0u; };
        if (a == "--draws") e.opt.draws = num();
        else if (a == "--runs") e.opt.runs = num();
        else if (a == "--warm") e.opt.warm = num();
        else if (a == "--placed") e.opt.placed = num();
        else if (a == "--lists") e.opt.lists = std::max(1u, num());
        else if (a == "--small") e.opt.small = num();
        else if (a == "--seed") e.opt.seed = num();
        else if (a == "--label" && i + 1 < argc) e.opt.label = argv[++i];
        else {
            std::printf("usage: %s [--draws n] [--runs n] [--warm n] [--placed n] [--lists n] [--small n] [--seed n] "
                        "[--label text]\n", argv[0]);
            return 2;
        }
    }
    if (!setup(e)) return test::finish("metal_bench_submit");
    build_script(e);
    const DeviceStats s0 = e.dev->stats();
    FrameTimes t;
    run_frames(e, t);
    const DeviceStats s1 = e.dev->stats();
    Series copy_us, signal_us, across_ns, within_ns, write_ns;
    small_submissions(e, copy_us, signal_us);
    descriptor_copies(e, across_ns, within_ns, write_ns);
    const double frames = double(e.opt.warm + e.opt.runs), n = double(e.opt.draws);
    const char* cache = std::getenv("GTA6RT_METAL_STATE_CACHE");
    std::printf("bench %s (state cache %s): %u draws, %zu passes, %u lists a frame, %u placed buffers under the vertex "
                "data, %u runs after %u\n",
                e.opt.label, cache && *cache && *cache != '0' ? "on" : "off", e.opt.draws, e.passes.size(), e.opt.lists,
                e.opt.placed, e.opt.runs, e.opt.warm);
    std::printf("  a frame: command buffers %.1f, render encoders %.1f, compute %.1f, blit %.1f, fence joins %.1f, "
                "dispatches %.1f, fenced barriers %.1f\n",
                double(s1.command_buffers - s0.command_buffers) / frames,
                double(s1.render_encoders - s0.render_encoders) / frames,
                double(s1.compute_encoders - s0.compute_encoders) / frames,
                double(s1.blit_encoders - s0.blit_encoders) / frames, double(s1.fence_joins - s0.fence_joins) / frames,
                double(s1.dispatches - s0.dispatches) / frames, double(s1.barriers_fenced - s0.barriers_fenced) / frames);
    std::printf("  record   us/draw: median %.3f  min %.3f  (thread cpu median %.3f)\n", t.record.median() / n,
                t.record.low() / n, t.record_cpu.median() / n);
    std::printf("  execute  us/draw: median %.3f  min %.3f  (thread cpu median %.3f)\n", t.execute.median() / n,
                t.execute.low() / n, t.execute_cpu.median() / n);
    std::printf("  frame: record %.2f ms, execute %.2f ms, wait for the GPU %.2f ms, process cpu %.2f ms\n",
                t.record.median() / 1e3, t.execute.median() / 1e3, t.wait.median() / 1e3, t.process.median() / 1e3);
    std::printf("  one-copy submission: %.2f us (min %.2f); queue signal: %.2f us (min %.2f)\n", copy_us.median(),
                copy_us.low(), signal_us.median(), signal_us.low());
    std::printf("  descriptor copy ns/slot: across heaps %.1f, within a heap %.1f; write_texture %.1f\n",
                across_ns.median(), within_ns.median(), write_ns.median());
    std::printf("BENCH\t%s\t%s\t%.4f\t%.4f\t%.4f\t%.4f\t%.3f\t%.3f\t%.2f\t%.2f\t%.1f\t%.1f\t%.1f\n", e.opt.label,
                cache && *cache && *cache != '0' ? "on" : "off", t.record.median() / n, t.record.low() / n,
                t.execute.median() / n, t.execute.low() / n, t.wait.median() / 1e3, t.process.median() / 1e3,
                copy_us.median(), signal_us.median(), across_ns.median(), within_ns.median(), write_ns.median());
    e.q->wait_idle(20'000'000'000ull);
    return test::finish("metal_bench_submit");
}
