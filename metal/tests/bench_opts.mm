#include "submit_opts.h"

#include <ctime>

namespace {

double thread_cpu() {
    timespec t;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return double(t.tv_sec) + double(t.tv_nsec) * 1e-9;
}

struct Bench {
    Env& e;
    Extra& x;
    std::uint32_t runs = 5, rounds = 200;

    Setting only(SubmitOpt opt, int cache = 0) {
        Setting s;
        s.cache = cache;
        s.opt[std::uint32_t(opt)] = 1;
        return s;
    }

    void use(const Setting& s) {
        apply(s);
        gta6rt::metal::set_state_cache(s.cache);
    }

    template <class F> double best(const Setting& s, F&& body) {
        use(s);
        body();
        double least = 1e30;
        for (std::uint32_t r = 0; r < runs; ++r) {
            e.q->wait_idle(20'000'000'000ull);
            const double t0 = thread_cpu();
            body();
            least = std::min(least, thread_cpu() - t0);
        }
        e.q->wait_idle(20'000'000'000ull);
        use(Setting{});
        return least;
    }

    template <class F> void row(const char* feature, const char* metric, const Setting& on, double per, const char* unit,
                                F&& body, int cache = 0) {
        Setting off;
        off.cache = cache;
        const double a = best(off, body), b = best(on, body), a2 = best(off, body), b2 = best(on, body);
        const double lo = std::min(a, a2), hi = std::min(b, b2);
        std::printf("BENCH\topts\t%s\t%s\t%.2f\t%.2f\t%s\t%+.1f%%\n", feature, metric, lo * per, hi * per, unit,
                    lo > 0 ? (hi - lo) / lo * 100.0 : 0.0);
    }

    void start(CommandList& l, std::uint32_t set, std::uint32_t pipe) {
        l.set_root_layout(e.root.get());
        l.set_heap_base(e.compute_out->host_gpu_address());
        l.set_descriptor_table(0, e.images[0].get());
        l.set_descriptor_table(1, e.samplers[0].get());
        l.set_descriptor_table(2, e.images2[0].get());
        vertices(l, 0);
        l.set_topology(topology::triangle_list);
        TargetView cv{e.colour[set].get(), 0, 0, 0};
        TargetView dv{set < 2 ? e.depth[set].get() : nullptr, 0, 0, 0};
        l.set_render_targets(std::span<const TargetView>(&cv, 1), set < 2 ? &dv : nullptr);
        l.set_pipeline(e.pipes[set][pipe].p.get());
    }

    void vertices(CommandList& l, std::uint32_t variant) {
        const std::uint64_t va = e.vb->gpu_va() + std::uint64_t(variant) * kVariantBytes;
        const VertexBufferView v[2] = {{va, 208, 16}, {va + kUvAt, 104, 8}};
        l.set_vertex_buffers(0, v);
        l.set_index_buffer({va + kIndexAt, 12, format::r16_uint});
    }

    void user(CommandList& l, std::uint32_t i) {
        std::array<std::uint32_t, 32> u{};
        u[0] = fbits(-0.5f);
        u[1] = fbits(-0.5f);
        u[2] = fbits(0.5f);
        u[3] = fbits(0.5f);
        u[4] = fbits(0.5f);
        for (std::uint32_t k = 5; k < 9; ++k) u[k] = fbits(0.5f);
        u[9] = i % 16;
        u[10] = i % 4;
        u[11] = (i * 3) % 16;
        u[15] = i;
        l.set_user_data(0, u);
    }

    void execute(CommandList& l, std::uint32_t times) {
        CommandList* one[] = {&l};
        for (std::uint32_t i = 0; i < times; ++i) {
            e.q->execute(one);
            if (i % 16 == 15) e.q->wait_idle(20'000'000'000ull);
        }
    }

    void pass_keep() {
        constexpr std::uint32_t kGroups = 32, kDraws = 8;
        auto l = e.dev->create_command_list(QueueType::direct);
        start(*l, 0, 0);
        for (std::uint32_t g = 0; g < kGroups; ++g) {
            Barrier b;
            b.resource = e.textures[g % 8].get();
            b.before = kCopyDest;
            b.after = kShaderRead;
            l->barrier(std::span<const Barrier>(&b, 1));
            l->begin_event("group");
            for (std::uint32_t d = 0; d < kDraws; ++d) {
                user(*l, g * kDraws + d);
                l->draw_indexed(6, 1, 0, 0, 0);
            }
            l->end_event();
        }
        l->close();
        const Setting on = only(SubmitOpt::pass_keep);
        for (const Setting& s : {Setting{}, on}) {
            use(s);
            const DeviceStats before = e.dev->stats();
            execute(*l, 1);
            e.q->wait_idle(20'000'000'000ull);
            std::printf("BENCH\topts\tpass_keep\trender encoders per submission, switch %s\t%llu\n",
                        s.opt[0] ? "on" : "off",
                        (unsigned long long)(e.dev->stats().render_encoders - before.render_encoders));
        }
        row("pass_keep", "execute, 32 groups of barrier + event + 8 draws", on, 1e6 / rounds, "us/submission",
            [&] { execute(*l, rounds); });
    }

    void bind_cache() {
        constexpr std::uint32_t kDraws = 2000;
        auto varied = e.dev->create_command_list(QueueType::direct);
        start(*varied, 0, 0);
        for (std::uint32_t d = 0; d < kDraws; ++d) {
            user(*varied, d);
            if (d % 2 == 0) vertices(*varied, (d / 2) & 1);
            varied->draw_indexed(6, 1, 0, 0, 0);
        }
        varied->close();
        auto same = e.dev->create_command_list(QueueType::direct);
        start(*same, 0, 0);
        user(*same, 1);
        for (std::uint32_t d = 0; d < kDraws; ++d) same->draw_indexed(6, 1, 0, 0, 0);
        same->close();
        const std::uint32_t times = std::max(1u, rounds / 20);
        const double per = 1e9 / (double(times) * kDraws);
        for (int cache = 0; cache < 2; ++cache) {
            row("bind_cache", cache ? "execute, user data and vertex offsets change, state cache on"
                                    : "execute, user data and vertex offsets change, state cache off",
                only(SubmitOpt::bind_cache, cache), per, "ns/draw", [&] { execute(*varied, times); }, cache);
            row("bind_cache", cache ? "execute, draws with unchanged state, state cache on"
                                    : "execute, draws with unchanged state, state cache off",
                only(SubmitOpt::bind_cache, cache), per, "ns/draw", [&] { execute(*same, times); }, cache);
        }
    }

    void table_fast() {
        constexpr std::uint32_t kSlots = 1024;
        std::array<std::unique_ptr<DescriptorHeap>, 3> h;
        for (auto& heap : h) heap = e.dev->create_descriptor_heap({DescriptorKind::texture, kSlots, "bench tables"});
        for (std::uint32_t s = 0; s < kSlots; ++s) {
            h[0]->write_texture(s, e.textures[s % 8].get());
            h[1]->write_texture(s, e.textures[(s + 3) % 8].get());
        }
        const Setting on = only(SubmitOpt::table_fast);
        const double per = 1e9 / (double(rounds) * kSlots);
        h[2]->copy(0, *h[0], 0, kSlots);
        row("table_fast", "copy across heaps, contents unchanged", on, per, "ns/slot", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i) h[2]->copy(0, *h[0], 0, kSlots);
        });
        row("table_fast", "copy across heaps, every slot changes", on, per, "ns/slot", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i) h[2]->copy(0, *h[i & 1], 0, kSlots);
        });
        row("table_fast", "copy within a heap, contents unchanged", on, per * 2, "ns/slot", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i) h[0]->copy(kSlots / 2, *h[0], kSlots / 2, kSlots / 2);
        });
        row("table_fast", "write_texture, same texture", on, per, "ns/slot", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i)
                for (std::uint32_t s = 0; s < kSlots; ++s) h[1]->write_texture(s, e.textures[(s + 3) % 8].get());
        });
        row("table_fast", "write_texture, another texture", on, per, "ns/slot", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i)
                for (std::uint32_t s = 0; s < kSlots; ++s) h[1]->write_texture(s, e.textures[(s + i) % 8].get());
        });
        for (std::uint32_t s = 0; s < kSlots; ++s) h[1]->write_texture(s, e.textures[(s + 3) % 8].get());
        e.q->wait_idle(20'000'000'000ull);
    }

    void pool() {
        auto l = e.dev->create_command_list(QueueType::direct);
        l->write_value(x.value.get(), 0, 7, 4);
        start(*l, 0, 0);
        user(*l, 3);
        IndirectDesc d;
        d.kind = IndirectKind::draw;
        d.stride = kRecordBytes;
        d.max_count = 3;
        d.arguments = x.args.get();
        d.count_buffer = x.count.get();
        d.count_offset = 16;
        l->execute_indirect(d);
        l->close();
        const Setting on = only(SubmitOpt::pool);
        row("pool", "execute, one counted indirect draw and one written value", on, 1e6 / rounds, "us/submission",
            [&] { execute(*l, rounds); });
        constexpr std::uint32_t kDraws = 2000;
        auto r = e.dev->create_command_list(QueueType::direct);
        const std::uint32_t times = std::max(1u, rounds / 20);
        row("pool", "record, user data changes every draw", on, 1e9 / (double(times) * kDraws), "ns/draw", [&] {
            for (std::uint32_t i = 0; i < times; ++i) {
                r->reset();
                start(*r, 0, 0);
                for (std::uint32_t k = 0; k < kDraws; ++k) {
                    user(*r, k);
                    r->draw_indexed(6, 1, 0, 0, 0);
                }
                r->close();
            }
        });
    }

    void submit_fast() {
        auto small = e.dev->create_command_list(QueueType::direct);
        small->copy_buffer(e.gpu_data.get(), 0, e.upload.get(), 0, 256);
        small->close();
        const Setting on = only(SubmitOpt::submit_fast);
        row("submit_fast", "execute, one buffer copy", on, 1e6 / rounds, "us/submission", [&] { execute(*small, rounds); });
        row("submit_fast", "queue signal", on, 1e6 / rounds, "us/signal", [&] {
            for (std::uint32_t i = 0; i < rounds; ++i) {
                e.q->signal(x.fence.get(), ++x.signalled);
                if (i % 16 == 15) e.q->wait_idle(20'000'000'000ull);
            }
        });
        constexpr std::uint32_t kPasses = 24;
        auto many = e.dev->create_command_list(QueueType::direct);
        start(*many, 0, 0);
        for (std::uint32_t p = 0; p < kPasses; ++p) {
            const std::uint32_t set = p % 2;
            TargetView cv{e.colour[set].get(), 0, 0, 0}, dv{e.depth[set].get(), 0, 0, 0};
            many->set_render_targets(std::span<const TargetView>(&cv, 1), &dv);
            many->set_pipeline(e.pipes[set][0].p.get());
            for (std::uint32_t d = 0; d < 4; ++d) {
                many->set_descriptor_table(0, e.images[d & 1].get());
                user(*many, p * 4 + d);
                many->draw_indexed(6, 1, 0, 0, 0);
            }
        }
        many->close();
        row("submit_fast", "execute, 24 passes of 4 draws on two target sets", on, 1e6 / rounds, "us/submission",
            [&] { execute(*many, rounds); });
    }
};

}  // namespace

int main(int argc, char** argv) {
    Env e;
    Extra x;
    apply(Setting{});
    if (!setup(e) || !setup_extra(e, x)) return test::finish("metal_bench_opts");
    Bench b{e, x};
    std::string only = "all";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto num = [&] { return i + 1 < argc ? std::uint32_t(std::strtoul(argv[++i], nullptr, 0)) : 0u; };
        if (a == "--runs") b.runs = std::max(1u, num());
        else if (a == "--rounds") b.rounds = std::max(20u, num());
        else if (a == "--opt" && i + 1 < argc) only = argv[++i];
        else {
            std::printf("usage: %s [--opt name] [--runs n] [--rounds n]\n", argv[0]);
            return 2;
        }
    }
    std::printf("BENCH\topts\tfeature\tmetric\toff\ton\tunit\tchange (least thread CPU time of %u runs, twice)\n", b.runs * 2);
    if (only == "all" || only == "pass_keep") b.pass_keep();
    if (only == "all" || only == "bind_cache") b.bind_cache();
    if (only == "all" || only == "table_fast") b.table_fast();
    if (only == "all" || only == "pool") b.pool();
    if (only == "all" || only == "submit_fast") b.submit_fast();
    print_opt_stats();
    for (std::uint32_t i = 0; i < kOpts; ++i) gta6rt::metal::set_submit_opt(SubmitOpt(i), -1);
    gta6rt::metal::set_state_cache(-1);
    return test::finish("metal_bench_opts");
}
