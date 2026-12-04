#include "submit_opts.h"

int main(int argc, char** argv) {
    std::uint32_t cases = 40, ops = 220, seed = 1;
    std::string opt = "all";
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto num = [&] { return i + 1 < argc ? std::uint32_t(std::strtoul(argv[++i], nullptr, 0)) : 0u; };
        if (a == "--cases") cases = num();
        else if (a == "--ops") ops = num();
        else if (a == "--seed") seed = num();
        else if (a == "--opt" && i + 1 < argc) opt = argv[++i];
        else if (a == "--verbose") verbose = true;
        else {
            std::printf("usage: %s [--opt pass_keep|bind_cache|table_fast|pool|submit_fast|all] [--cases n] [--ops n] "
                        "[--seed n] [--verbose]\n",
                        argv[0]);
            return 2;
        }
    }
    Setting on;
    bool known = opt == "all";
    for (std::uint32_t i = 0; i < kOpts; ++i) {
        on.opt[i] = opt == "all" || opt == kOptNames[i];
        known |= opt == kOptNames[i];
    }
    on.cache = opt == "all";
    if (!known) {
        std::printf("unknown switch %s\n", opt.c_str());
        return 2;
    }
    const std::string name = "metal_test_submit_opts " + opt;
    apply(Setting{});
    Env e;
    Extra x;
    if (!setup(e) || !setup_extra(e, x)) return test::finish(name.c_str());
    const bool pooled = on.opt[std::uint32_t(SubmitOpt::pool)];
    Counts n;
    Marks m;
    std::uint32_t differing = 0, unstable = 0, failed_runs = 0, distinct = 0;
    std::uint64_t pixels = 0, passes_off = 0, passes_on = 0, buffers_off = 0, buffers_on = 0, strayed = 0;
    OptResult last;
    for (std::uint32_t c = 0; c < cases; ++c) {
        const std::uint32_t s = seed + c;
        std::vector<std::unique_ptr<CommandList>> lists, lists_on;
        record_opts(e, x, s, ops, n, m, lists);
        if (pooled) {
            Counts spare_counts;
            Marks spare_marks;
            apply(on);
            record_opts(e, x, s, ops, spare_counts, spare_marks, lists_on);
            record_opts(e, x, s, ops, spare_counts, spare_marks, lists_on);
            apply(Setting{});
        }
        std::vector<CommandList*> raw, raw_on;
        for (auto& l : lists) raw.push_back(l.get());
        for (auto& l : pooled ? lists_on : lists) raw_on.push_back(l.get());
        Marks history;
        std::uint64_t quiet = engaged();
        const OptResult off = run_opts(e, x, raw, Setting{}, s, m);
        strayed += engaged() - quiet;
        const OptResult with = run_opts(e, x, raw_on, on, s, history);
        quiet = engaged();
        const OptResult again = run_opts(e, x, raw, Setting{}, s, history);
        strayed += engaged() - quiet;
        CHECK(off.r.read && with.r.read && again.r.read, "seed %u: read back", s);
        const std::uint32_t base = opt_differences(off, again, "switch off twice", s);
        const std::uint32_t diff = opt_differences(off, with, "switch off against on", s);
        unstable += base != 0;
        differing += diff != 0;
        failed_runs += off.r.exec != Status::ok;
        pixels += drawn(off.r);
        passes_off += off.after.render_encoders - off.before.render_encoders;
        passes_on += with.after.render_encoders - with.before.render_encoders;
        buffers_off += off.after.command_buffers - off.before.command_buffers;
        buffers_on += with.after.command_buffers - with.before.command_buffers;
        if (c && differences(off.r, last.r, "", s, false)) ++distinct;
        if (verbose)
            std::printf("seed %u: %zu lists, execute %s, %u pixels drawn, %u differences\n", s, raw.size(),
                        status_name(off.r.exec), drawn(off.r), diff);
        last = off;
    }
    std::printf("%u cases of %u steps: %u draws (%u rectangle), %u mesh draws, %u pipeline changes, %u table changes, "
                "%u target changes, %u clears, %u copies, %u dispatches, %u explicit passes, %u lists\n",
                cases, ops, n.draws, n.rect_draws, n.mesh_draws, n.pipelines, n.tables, n.targets, n.clears, n.copies,
                n.dispatches, n.passes, n.lists);
    std::printf("added steps: %u transitions of a sampled texture, %u of a render target, %u with a state that ends the "
                "pass, %u debug events, %u written values, %u quad draws, %u indirect draws, %u repeated draws, %u table "
                "writes and copies\n",
                m.barriers, m.attached, m.refused, m.events, m.values, m.quads, m.indirect, m.repeats, m.table_ops);
    std::printf("%u cases ended with a failed draw status, %llu pixels drawn over the cleared colour, %u of %u cases "
                "differ from the case before\n",
                failed_runs, (unsigned long long)pixels, distinct, cases ? cases - 1 : 0);
    std::printf("render encoders: %llu with the switch off, %llu with it on; command buffers: %llu and %llu\n",
                (unsigned long long)passes_off, (unsigned long long)passes_on, (unsigned long long)buffers_off,
                (unsigned long long)buffers_on);
    print_opt_stats();
    std::printf("%s off against on: %u of %u cases differ; off twice: %u differ; %llu fast-path events with every switch "
                "off\n",
                opt.c_str(), differing, cases, unstable, (unsigned long long)strayed);
    CHECK(unstable == 0, "the same lists gave different results twice with the switch off");
    CHECK(differing == 0, "%s changed what was drawn or written", opt.c_str());
    CHECK(strayed == 0, "a fast path ran with every switch off");
    if (cases >= 8) {
        const gta6rt::metal::OptStats& o = gta6rt::metal::opt_stats();
        CHECK(pixels > std::uint64_t(cases) * 2000, "too little was drawn for the comparison to mean anything");
        CHECK(distinct >= (cases - 1) * 9 / 10, "the cases do not differ from each other");
        CHECK(n.draws > cases * 30, "too few draws");
        if (on.opt[std::uint32_t(SubmitOpt::pass_keep)])
            CHECK(o.passes_kept > 0 && o.pops_deferred > 0 && passes_on < passes_off, "pass keep never left a pass open");
        if (on.opt[std::uint32_t(SubmitOpt::bind_cache)])
            CHECK(o.binds_skipped > 0 && o.binds_offset > 0 && o.bytes_skipped > 0 && o.va_front_hits > 0 &&
                      o.draws_repeated > 0,
                  "the bind cache never skipped a call");
        if (on.opt[std::uint32_t(SubmitOpt::table_fast)])
            CHECK(o.slots_unchanged > 0 && o.slots_written > 0 && o.copies_fast > 0 && o.retires_batched > 0,
                  "the fast table path was not taken");
        if (pooled) CHECK(o.pool_reused > 0 && o.states_recycled > 0, "nothing came from the pools");
        if (on.opt[std::uint32_t(SubmitOpt::submit_fast)])
            CHECK(o.handlers_merged > 0 && o.gate_skipped > 0 && o.descriptors_reused > 0 && o.keeps_deduped > 0,
                  "the fast submit path was not taken");
    }
    for (std::uint32_t i = 0; i < kOpts; ++i) gta6rt::metal::set_submit_opt(SubmitOpt(i), -1);
    gta6rt::metal::set_state_cache(-1);
    return test::finish(name.c_str());
}
