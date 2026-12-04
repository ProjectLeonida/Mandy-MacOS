#pragma once

#include "submit_workload.h"

namespace {

using gta6rt::metal::SubmitOpt;

constexpr std::uint32_t kShaderRead = 0x80, kRenderTarget = 0x4, kUnordered = 0x8;
constexpr std::uint32_t kValueBytes = 256, kRecordBytes = 32, kSpareSlots = 24, kOpts = std::uint32_t(SubmitOpt::count);
constexpr const char* kOptNames[kOpts] = {"pass_keep", "bind_cache", "table_fast", "pool", "submit_fast"};

struct Extra {
    std::unique_ptr<Buffer> args, count, value, quad_indices, table_data;
    std::array<std::unique_ptr<DescriptorHeap>, 2> spare;
    std::unique_ptr<DescriptorHeap> spare_samplers, spare_buffers;
    std::unique_ptr<Fence> fence;
    std::uint64_t signalled = 0;
};

struct Marks {
    std::uint32_t barriers = 0, attached = 0, refused = 0, events = 0, values = 0, quads = 0, indirect = 0, repeats = 0,
                  table_ops = 0;
};

struct Setting {
    int cache = 0;
    std::array<int, kOpts> opt{};
};

void apply(const Setting& s) {
    for (std::uint32_t i = 0; i < kOpts; ++i) gta6rt::metal::set_submit_opt(SubmitOpt(i), s.opt[i]);
}

bool setup_extra(Env& e, Extra& x) {
    struct Rec {
        std::uint32_t count, instances, first, base_instance, pad[4];
    };
    static_assert(sizeof(Rec) == kRecordBytes);
    x.args = e.dev->create_buffer({4 * sizeof(Rec), MemoryKind::shared, usage::indirect, "opts indirect"});
    x.count = e.dev->create_buffer({256, MemoryKind::shared, usage::indirect, "opts count"});
    x.value = e.dev->create_buffer({kValueBytes, MemoryKind::shared, usage::copy, "opts values"});
    x.quad_indices = e.dev->create_buffer({64, MemoryKind::shared, usage::index, "opts quad indices"});
    x.table_data = e.dev->create_buffer({4096, MemoryKind::shared, usage::constant, "opts table data"});
    for (Buffer* b : {x.args.get(), x.count.get(), x.value.get(), x.quad_indices.get(), x.table_data.get()}) {
        CHECK(b && b->cpu_pointer(), "extra buffer");
        if (!b || !b->cpu_pointer()) return false;
    }
    Rec recs[4];
    for (Rec& r : recs) r = {6, 1, 4, 0, {}};
    std::memcpy(x.args->cpu_pointer(), recs, sizeof recs);
    std::memset(x.count->cpu_pointer(), 0, 256);
    const std::uint32_t two = 2;
    std::memcpy(static_cast<std::uint8_t*>(x.count->cpu_pointer()) + 16, &two, 4);
    const std::uint16_t quad[8] = {0, 1, 2, 3, 3, 2, 1, 0};
    std::memcpy(x.quad_indices->cpu_pointer(), quad, sizeof quad);
    for (auto& h : x.spare) h = e.dev->create_descriptor_heap({DescriptorKind::texture, kSpareSlots, "opts spare images"});
    x.spare_samplers = e.dev->create_descriptor_heap({DescriptorKind::sampler, 8, "opts spare samplers"});
    x.spare_buffers = e.dev->create_descriptor_heap({DescriptorKind::buffer, 8, "opts spare buffers"});
    x.fence = e.dev->create_fence(0);
    RenderPipelineDesc pd;
    pd.vs = {e.lib.get(), "vs_plain"};
    pd.ps = {e.lib.get(), "ps_tint"};
    pd.inputs = inputs(false);
    pd.rt_formats[0] = format::r8g8b8a8_unorm;
    pd.rt_count = 1;
    pd.raster.cull = CullMode::none;
    pd.topology = TopologyType::rectangle;
    pd.rect = RectMode::cpu_rewrite;
    pd.root = e.root.get();
    auto rect = e.dev->create_render_pipeline(pd);
    CHECK(rect && rect->status() == Status::ok && rect->rect_mode() == RectMode::cpu_rewrite, "rectangle pipeline on the CPU path");
    if (rect && rect->status() == Status::ok) e.pipes[2].push_back({std::move(rect), true});
    CHECK(x.spare[0] && x.spare[1] && x.spare_samplers && x.spare_buffers && x.fence, "extra heaps and fence");
    return test::failures == 0;
}

struct OptGen {
    Gen& g;
    Env& e;
    Extra& x;
    Marks& m;
    std::uint32_t open_events = 0;

    bool ready() {
        if (g.set < 0) g.targets();
        if (g.pipe < 0) g.pipeline();
        return !e.pipes[g.set][g.pipe].rect;
    }

    void transition() {
        Barrier b;
        const std::uint32_t kind = g.pick(10);
        if (kind < 6) {
            b.resource = e.textures[g.pick(8)].get();
            b.before = kCopyDest;
            b.after = kShaderRead;
            m.barriers++;
        } else if (kind < 8) {
            b.resource = e.colour[g.pick(3)].get();
            b.before = kRenderTarget;
            b.after = kShaderRead;
            m.attached++;
        } else if (kind == 8) {
            b.resource = e.gpu_data.get();
            b.before = kUnordered;
            b.after = kVertexBuffer;
            m.refused++;
        } else {
            b.resource = e.textures[g.pick(8)].get();
            b.after = kShaderRead;
            m.refused++;
        }
        g.l->barrier(std::span<const Barrier>(&b, 1));
    }

    void event() {
        if (open_events && g.pick(2)) {
            g.l->end_event();
            --open_events;
        } else if (open_events < 3) {
            g.l->begin_event("opts");
            ++open_events;
        }
        m.events++;
    }

    void value() {
        if (g.in_pass) return;
        const std::uint32_t at = g.pick(kValueBytes / 8) * 8;
        const std::uint64_t high = g.rng();
        const std::uint64_t v = (high << 32) | g.rng();
        g.l->write_value(x.value.get(), at, v, g.pick(2) ? 8 : 4);
        m.values++;
    }

    void quads() {
        if (!ready()) return;
        g.user();
        g.l->set_topology(topology::quad_list);
        if (g.pick(2)) {
            g.l->set_index_buffer({x.quad_indices->gpu_va() + g.pick(2) * 8, 8, format::r16_uint});
            g.l->draw_indexed(4, 1, 0, 0, 0);
            g.vertices(g.variant, false);
        } else {
            g.l->draw(4, 1, 0, 0);
        }
        g.l->set_topology(topology::triangle_list);
        m.quads++;
    }

    void indirect() {
        if (!ready()) return;
        g.user();
        IndirectDesc d;
        d.kind = IndirectKind::draw;
        d.stride = kRecordBytes;
        d.max_count = 1 + g.pick(3);
        d.arguments = x.args.get();
        if (g.pick(3)) {
            d.count_buffer = x.count.get();
            d.count_offset = 16;
        }
        g.l->execute_indirect(d);
        m.indirect++;
    }

    void repeat() {
        if (!ready()) return;
        g.user();
        const std::uint32_t times = 2 + g.pick(3);
        for (std::uint32_t i = 0; i < times; ++i) g.l->draw_indexed(6, 1, 0, 0, 0);
        m.repeats++;
    }

    void step() {
        const std::uint32_t r = g.pick(100);
        if (r < 68) return g.step();
        if (r < 79) return transition();
        if (r < 86) return event();
        if (r < 89) return value();
        if (r < 93) return quads();
        if (r < 96) return indirect();
        repeat();
    }
};

void record_opts(Env& e, Extra& x, std::uint32_t seed, std::uint32_t ops, Counts& n, Marks& m,
                 std::vector<std::unique_ptr<CommandList>>& lists) {
    Gen g{e, std::mt19937(seed), n};
    g.faults = seed % 5 < 3;
    const std::uint32_t parts = 1 + seed % 3;
    for (std::uint32_t part = 0; part < parts; ++part) {
        if (lists.size() <= part)
            lists.push_back(e.dev->create_command_list(QueueType::direct));
        else
            lists[part]->reset();
        g.l = lists[part].get();
        g.begin_list();
        OptGen o{g, e, x, m};
        for (std::uint32_t i = 0; i < ops / parts; ++i) o.step();
        if (g.in_pass) g.end_pass();
        for (; o.open_events; --o.open_events) g.l->end_event();
        CHECK(g.l->close() == Status::ok, "seed %u: close", seed);
    }
}

void table_history(Env& e, Extra& x, std::uint32_t seed, Marks& m, std::vector<std::uint64_t>& raw) {
    std::mt19937 rng(seed * 2654435761u + 17);
    const auto pick = [&](std::uint32_t n) { return std::uint32_t(rng() % n); };
    for (std::uint32_t h = 0; h < 2; ++h) {
        for (std::uint32_t s = 0; s < 16; ++s) {
            e.images[h]->write_texture(s, e.textures[(s + h * 3) % 8].get());
            e.images2[h]->write_texture(s, e.textures[(s * 3 + 1 + h * 5) % 8].get());
        }
        for (std::uint32_t s = 0; s < 4; ++s) e.samplers[h]->write_sampler(s, e.sampler[(s + h) & 1].get());
        for (std::uint32_t s = 0; s < kSpareSlots; ++s) x.spare[h]->clear(s);
    }
    for (std::uint32_t s = 0; s < 8; ++s) {
        x.spare_samplers->clear(s);
        x.spare_buffers->clear(s);
    }
    std::uint64_t gone_raw[2] = {};
    for (std::uint32_t h = 0; h < 2; ++h) {
        TextureDesc td;
        td.format = format::r8g8b8a8_unorm;
        td.width = td.height = 4;
        auto gone = e.dev->create_texture(td);
        CHECK(gone != nullptr, "short-lived texture");
        if (gone) x.spare[h]->write_texture(kSpareSlots - 1 - h, gone.get());
        gone_raw[h] = x.spare[h]->read_raw(kSpareSlots - 1 - h);
    }
    DescriptorHeap* drawn[4] = {e.images[0].get(), e.images[1].get(), e.images2[0].get(), e.images2[1].get()};
    for (std::uint32_t op = 0; op < 160; ++op) {
        const std::uint32_t k = pick(10);
        if (k < 3) {
            DescriptorHeap* h = drawn[pick(4)];
            const std::uint32_t slot = pick(16);
            h->write_texture(slot, e.textures[pick(8)].get());
        } else if (k < 5) {
            DescriptorHeap* dst = drawn[pick(4)];
            DescriptorHeap* src = drawn[pick(4)];
            const std::uint32_t count = 1 + pick(8), to = pick(17 - count), from = pick(17 - count);
            CHECK(dst->copy(to, *src, from, count) == Status::ok, "table copy");
        } else if (k < 6) {
            DescriptorHeap* h = e.samplers[pick(2)].get();
            const std::uint32_t slot = pick(4);
            h->write_sampler(slot, e.sampler[pick(2)].get());
        } else if (k < 7) {
            const std::uint32_t count = 1 + pick(4), to = pick(9 - count), from = pick(5 - count);
            CHECK(x.spare_samplers->copy(to, *e.samplers[pick(2)], from, count) == Status::ok, "sampler copy");
        } else if (k < 8) {
            DescriptorHeap* h = x.spare[pick(2)].get();
            const std::uint32_t slot = pick(kSpareSlots);
            if (pick(3))
                h->write_texture(slot, e.textures[pick(8)].get());
            else
                h->clear(slot);
        } else if (k < 9) {
            DescriptorHeap* dst = x.spare[pick(2)].get();
            const bool from_spare = pick(2);
            DescriptorHeap* src = from_spare ? x.spare[pick(2)].get() : drawn[pick(4)];
            const std::uint32_t limit = from_spare ? kSpareSlots : 16;
            const std::uint32_t count = 1 + pick(8), to = pick(kSpareSlots + 1 - count), from = pick(limit + 1 - count);
            CHECK(dst->copy(to, *src, from, count) == Status::ok, "spare copy");
        } else {
            const std::uint32_t slot = pick(8);
            if (pick(2)) {
                x.spare_buffers->write_buffer(slot, x.table_data.get(), pick(16) * 64);
            } else {
                const std::uint32_t count = 1 + pick(4), to = pick(9 - count), from = pick(9 - count);
                x.spare_buffers->copy(to, *x.spare_buffers, from, count);
            }
        }
        m.table_ops++;
    }
    for (DescriptorHeap* h : {drawn[0], drawn[1], drawn[2], drawn[3], e.samplers[0].get(), e.samplers[1].get(),
                              x.spare[0].get(), x.spare[1].get(), x.spare_samplers.get(), x.spare_buffers.get()})
        for (std::uint32_t s = 0; s < h->count(); ++s) {
            const std::uint64_t v = h->read_raw(s);
            raw.push_back(v && v == gone_raw[0] ? 1 : v && v == gone_raw[1] ? 2 : v);
        }
}

struct OptResult {
    Result r;
    std::vector<std::uint8_t> values;
    std::vector<std::uint64_t> raw;
    DeviceStats before, after;
    double seconds = 0;
};

OptResult run_opts(Env& e, Extra& x, std::span<CommandList* const> lists, const Setting& s, std::uint32_t seed, Marks& m) {
    OptResult o;
    apply(s);
    table_history(e, x, seed, m, o.raw);
    std::memset(x.value->cpu_pointer(), 0, kValueBytes);
    if (x.signalled) e.q->wait(x.fence.get(), x.signalled);
    o.before = e.dev->stats();
    o.r = run(e, lists, s.cache);
    o.after = e.dev->stats();
    e.q->signal(x.fence.get(), ++x.signalled);
    CHECK(x.fence->wait_cpu(x.signalled, 20'000'000'000ull) == Status::ok, "fence value %llu",
          (unsigned long long)x.signalled);
    e.q->wait_idle(20'000'000'000ull);
    const auto* v = static_cast<const std::uint8_t*>(x.value->cpu_pointer());
    o.values.assign(v, v + kValueBytes);
    apply(Setting{});
    return o;
}

std::uint32_t opt_differences(const OptResult& a, const OptResult& b, const char* what, std::uint32_t seed) {
    std::uint32_t found = differences(a.r, b.r, what, seed, true);
    if (a.values != b.values) {
        ++found;
        std::printf("seed %u, %s: written values differ\n", seed, what);
    }
    if (a.raw != b.raw) {
        ++found;
        std::size_t at = 0;
        while (at < a.raw.size() && at < b.raw.size() && a.raw[at] == b.raw[at]) ++at;
        std::printf("seed %u, %s: descriptor tables differ, first at entry %zu\n", seed, what, at);
    }
    return found;
}

std::uint64_t engaged() {
    const gta6rt::metal::OptStats& o = gta6rt::metal::opt_stats();
    std::uint64_t n = 0;
    for (const std::atomic<std::uint64_t>* c :
         {&o.passes_kept,    &o.pops_deferred,     &o.binds_issued,    &o.binds_skipped,  &o.binds_offset,
          &o.bytes_issued,   &o.bytes_skipped,     &o.pipelines_skipped, &o.draws_repeated, &o.va_front_hits,
          &o.va_front_misses, &o.slots_unchanged,  &o.slots_written,   &o.copies_fast,    &o.retires_batched,
          &o.pool_reused,    &o.pool_created,      &o.pool_returned,   &o.pool_dropped,   &o.rect_buffers_pooled,
          &o.states_recycled, &o.handlers_merged,  &o.gate_skipped,    &o.keeps_deduped,  &o.descriptors_reused,
          &o.named_lists_reused})
        n += c->load();
    return n;
}

void print_opt_stats() {
    const gta6rt::metal::OptStats& o = gta6rt::metal::opt_stats();
    const auto v = [](const std::atomic<std::uint64_t>& c) { return (unsigned long long)c.load(); };
    std::printf("pass keep: %llu barriers left the pass open, %llu debug group ends deferred\n", v(o.passes_kept),
                v(o.pops_deferred));
    std::printf("bind cache: buffers %llu bound, %llu skipped, %llu moved by offset; bytes %llu set, %llu skipped; %llu "
                "compute pipelines skipped, %llu draws with the state of the draw before; VA front %llu hits, %llu misses\n",
                v(o.binds_issued), v(o.binds_skipped), v(o.binds_offset), v(o.bytes_issued), v(o.bytes_skipped),
                v(o.pipelines_skipped), v(o.draws_repeated), v(o.va_front_hits), v(o.va_front_misses));
    std::printf("table fast: %llu slots unchanged, %llu written, %llu copies, %llu releases batched\n",
                v(o.slots_unchanged), v(o.slots_written), v(o.copies_fast), v(o.retires_batched));
    std::printf("pool: %llu buffers reused, %llu created, %llu returned, %llu dropped, %llu rectangle draws from "
                "scratch, %llu draw states recycled\n",
                v(o.pool_reused), v(o.pool_created), v(o.pool_returned), v(o.pool_dropped), v(o.rect_buffers_pooled),
                v(o.states_recycled));
    std::printf("submit fast: %llu command buffers with merged handlers, %llu commit gate checks skipped, %llu kept "
                "objects deduplicated, %llu descriptors reused, %llu named lists reused\n",
                v(o.handlers_merged), v(o.gate_skipped), v(o.keeps_deduped), v(o.descriptors_reused),
                v(o.named_lists_reused));
}

}  // namespace
