#include "submit_workload.h"

int main(int argc, char** argv) {
    std::uint32_t cases = 160, ops = 240, seed = 1;
    bool verbose = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto num = [&] { return i + 1 < argc ? std::uint32_t(std::strtoul(argv[++i], nullptr, 0)) : 0u; };
        if (a == "--cases") cases = num();
        else if (a == "--ops") ops = num();
        else if (a == "--seed") seed = num();
        else if (a == "--verbose") verbose = true;
        else {
            std::printf("usage: %s [--cases n] [--ops n] [--seed n] [--verbose]\n", argv[0]);
            return 2;
        }
    }
    Env e;
    if (!setup(e)) return test::finish("metal_test_state_cache");
    std::printf("pipelines: %zu + %zu + %zu, mesh %zu\n", e.pipes[0].size(), e.pipes[1].size(), e.pipes[2].size(),
                e.mesh.size());
    Counts n;
    std::uint32_t differing = 0, unstable = 0, failed_runs = 0, distinct = 0, ordered = 0, ordered_differing = 0;
    std::uint64_t pixels = 0;
    Result last;
    for (std::uint32_t set = 0; set < 3 && cases; ++set) {
        for (std::uint32_t first = 0; first < triples(e, set); first += cells(set)) {
            auto l = record_triples(e, set, first, n);
            CommandList* raw[] = {l.get()};
            const Result off = run(e, raw, 0);
            const Result on = run(e, raw, 1);
            const Result again = run(e, raw, 0);
            CHECK(off.read && on.read && again.read, "set %u triples from %u: read back", set, first);
            const std::uint32_t tag = set * 100000 + first;
            unstable += differences(off, again, "triples, cache off twice", tag, true) != 0;
            ordered_differing += differences(off, on, "triples, cache off against on", tag, true) != 0;
            ++ordered;
            e.q->wait_idle(20'000'000'000ull);
        }
    }
    for (std::uint32_t c = 0; c < cases; ++c) {
        const std::uint32_t s = seed + c;
        auto lists = record_case(e, s, ops, n);
        std::vector<CommandList*> raw;
        for (auto& l : lists) raw.push_back(l.get());
        const Result off = run(e, raw, 0);
        const Result on = run(e, raw, 1);
        const Result again = run(e, raw, 0);
        CHECK(off.read && on.read && again.read, "seed %u: read back", s);
        const std::uint32_t base = differences(off, again, "cache off twice", s, true);
        const std::uint32_t diff = differences(off, on, "cache off against on", s, true);
        unstable += base != 0;
        differing += diff != 0;
        failed_runs += off.exec != Status::ok;
        pixels += drawn(off);
        if (c && differences(off, last, "", s, false)) ++distinct;
        if (verbose)
            std::printf("seed %u: %zu lists, execute %s, %u pixels drawn, %u differences\n", s, raw.size(),
                        status_name(off.exec), drawn(off), diff);
        last = off;
        e.q->wait_idle(20'000'000'000ull);
    }
    std::printf("%u cases of %u steps: %u draws (%u rectangle), %u mesh draws, %u pipeline changes, %u table changes "
                "(%u to none), %u unresolved vertex buffers, %u target changes, %u clears, %u copies, %u dispatches, "
                "%u barriers, %u explicit passes, %u lists\n",
                cases, ops, n.draws, n.rect_draws, n.mesh_draws, n.pipelines, n.tables, n.null_tables, n.bad_vb,
                n.targets, n.clears, n.copies, n.dispatches, n.barriers, n.passes, n.lists);
    std::printf("%u cases ended with a failed draw status, %llu pixels drawn over the cleared colour, %u of %u cases "
                "differ from the case before\n",
                failed_runs, (unsigned long long)pixels, distinct, cases ? cases - 1 : 0);
    std::printf("state cache off against on: %u of %u cases differ, %u of %u lists of pipeline triples differ; cache off "
                "twice: %u differ\n",
                differing, cases, ordered_differing, ordered, unstable);
    CHECK(unstable == 0, "the same lists gave different targets twice with the cache off");
    CHECK(differing == 0 && ordered_differing == 0, "the state cache changed what was drawn");
    if (cases >= 8) {
        CHECK(pixels > std::uint64_t(cases) * 2000, "too little was drawn for the comparison to mean anything");
        CHECK(distinct >= (cases - 1) * 9 / 10, "the cases do not differ from each other");
        CHECK(n.draws > cases * 40, "too few draws");
    }
    gta6rt::metal::set_state_cache(-1);
    return test::finish("metal_test_state_cache");
}
