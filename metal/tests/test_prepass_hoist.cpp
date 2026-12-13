#include "test_util.h"

#include <unistd.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

using namespace gta6rt::gpu;

namespace {

constexpr std::uint32_t kUav = 0x8, kIndirect = 0x200, kSrv = 0x40;
constexpr std::uint32_t kArgs = 0x100000, kArgsB = 0x101000, kOut = 0x200000, kRange = 4096 * 4, kCap = 2048;
constexpr std::uint32_t kRunaway = 3'000'000;
constexpr std::uint32_t kNone = 0xffffffffu;

struct Env {
    Device* dev = nullptr;
    Queue* q = nullptr;
    std::unique_ptr<ShaderLibrary> lib;
    std::unique_ptr<RootLayout> root;
    std::unique_ptr<Heap> arena;
    std::uint8_t* cpu = nullptr;
    std::uint64_t base = 0;
    std::unique_ptr<ComputePipeline> args, out;
    std::unique_ptr<Buffer> scratch;
};

std::unique_ptr<ComputePipeline> make(Env& e, const char* entry) {
    ComputePipelineDesc d;
    d.cs = {e.lib.get(), entry};
    d.threads = {64, 1, 1};
    d.root = e.root.get();
    d.mode = CompileMode::eager;
    return e.dev->create_compute_pipeline(d);
}

void user(CommandList& l, std::initializer_list<std::uint32_t> v) {
    std::vector<std::uint32_t> u(v);
    l.set_user_data(0, u);
}

void barrier(Env& e, CommandList& l, std::uint32_t before, std::uint32_t after, bool uav) {
    Barrier b;
    b.type = uav ? BarrierType::uav : BarrierType::transition;
    b.resource = e.arena->arena();
    b.before = before;
    b.after = after;
    l.barrier(std::span<const Barrier>(&b, 1));
}

std::uint32_t groups_of(std::uint32_t i, std::uint32_t bias, std::uint32_t runaway_at) {
    return i == runaway_at ? kRunaway : 1u + ((i + bias) * 5u) % 11u;
}

void write_args(Env& e, CommandList& l, std::uint32_t offset, std::uint32_t n, std::uint32_t runaway_at,
                std::uint32_t bias) {
    l.set_compute_pipeline(e.args.get());
    user(l, {offset, n, runaway_at, kRunaway, bias});
    l.dispatch(1, 1, 1);
}

void indirect_out(Env& e, CommandList& l, std::uint32_t args_at, std::uint32_t i, std::uint32_t range,
                  std::uint32_t tag) {
    l.set_compute_pipeline(e.out.get());
    user(l, {kOut + range * kRange, tag, kCap});
    IndirectDesc d;
    d.kind = IndirectKind::dispatch;
    d.stride = 16;
    d.max_count = 1;
    d.arguments = e.arena->arena();
    d.argument_offset = args_at + i * 16;
    l.execute_indirect(d);
}

void plain_out(Env& e, CommandList& l, std::uint32_t range, std::uint32_t tag, std::uint32_t groups) {
    l.set_compute_pipeline(e.out.get());
    user(l, {kOut + range * kRange, tag, kCap});
    l.dispatch(groups, 1, 1);
}

struct Expect {
    std::uint32_t range, tag, groups;
};

std::uint64_t fnv(const std::uint8_t* p, std::size_t n, std::uint64_t h = 1469598103934665603ull) {
    for (std::size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}

std::string results;
bool hoist_on = false;

void scenario(Env& e, const char* name, CommandList& l, const std::vector<Expect>& want, std::uint32_t ranges,
              std::uint64_t want_stretches, std::uint64_t want_saved, std::uint64_t want_clamps) {
    std::memset(e.cpu + kOut, 0, std::size_t(ranges) * kRange);
    CHECK(l.close() == Status::ok, "%s: close", name);
    const DeviceStats before = e.dev->stats();
    CommandList* ls[] = {&l};
    CHECK(e.q->execute(ls) == Status::ok && e.q->wait_idle(30'000'000'000ull) == Status::ok, "%s: run", name);
    const DeviceStats after = e.dev->stats();
    int bad = 0;
    for (std::uint32_t r = 0; r < ranges; ++r) {
        const auto* w = reinterpret_cast<const std::uint32_t*>(e.cpu + kOut + r * kRange);
        std::uint32_t tag = 0, groups = 0;
        for (const Expect& x : want)
            if (x.range == r) tag = x.tag, groups = x.groups;
        const std::uint32_t n = std::min(groups * 64u, kCap);
        for (std::uint32_t i = 0; i < 4096; ++i) {
            const std::uint32_t expect = i < n ? tag * 100003u + i : 0u;
            bad += w[i] != expect;
        }
    }
    const std::uint64_t stretches = after.prepass_hoist_stretches - before.prepass_hoist_stretches;
    const std::uint64_t saved = after.prepass_hoist_barriers_saved - before.prepass_hoist_barriers_saved;
    const std::uint64_t clamps = after.indirect_prepasses - before.indirect_prepasses;
    std::printf("%s: %d words wrong; clamps %llu, hoisted stretches %llu, barriers saved %llu (hoist %s)\n", name, bad,
                (unsigned long long)clamps, (unsigned long long)stretches, (unsigned long long)saved,
                hoist_on ? "on" : "off");
    CHECK(bad == 0, "%s: every dispatch wrote its own range and only its own", name);
    CHECK(clamps == want_clamps, "%s: one clamp per indirect dispatch (%llu)", name, (unsigned long long)clamps);
    CHECK(stretches == (hoist_on ? want_stretches : 0), "%s: hoisted stretches", name);
    CHECK(saved == (hoist_on ? want_saved : 0), "%s: barriers saved", name);
    char line[160];
    std::snprintf(line, sizeof line, "%s hash %016llx clamps %llu\n", name,
                  (unsigned long long)fnv(e.cpu + kOut, std::size_t(ranges) * kRange), (unsigned long long)clamps);
    results += line;
}

std::unique_ptr<CommandList> start(Env& e) {
    auto l = e.dev->create_command_list(QueueType::compute);
    l->set_root_layout(e.root.get());
    l->set_heap_base(e.base);
    return l;
}

void run_all(Env& e) {
    const std::uint32_t n = 8;
    {
        auto l = start(e);
        write_args(e, *l, kArgs, n, kNone, 0);
        barrier(e, *l, kUav, kIndirect, false);
        std::vector<Expect> want;
        for (std::uint32_t i = 0; i < n; ++i) {
            indirect_out(e, *l, kArgs, i, i, 10 + i);
            want.push_back({i, 10 + i, groups_of(i, 0, kNone)});
        }
        scenario(e, "eight_indirect", *l, want, n, 1, n - 1, n);
    }
    {
        auto l = start(e);
        write_args(e, *l, kArgs, 4, kNone, 2);
        barrier(e, *l, kUav, kIndirect, false);
        std::vector<Expect> want;
        plain_out(e, *l, 0, 20, 3);
        want.push_back({0, 20, 3});
        l->begin_event("stretch");
        indirect_out(e, *l, kArgs, 0, 1, 21);
        want.push_back({1, 21, groups_of(0, 2, kNone)});
        l->end_event();
        barrier(e, *l, kIndirect, kSrv, false);
        indirect_out(e, *l, kArgs, 1, 2, 22);
        want.push_back({2, 22, groups_of(1, 2, kNone)});
        plain_out(e, *l, 3, 23, 5);
        want.push_back({3, 23, 5});
        indirect_out(e, *l, kArgs, 2, 4, 24);
        want.push_back({4, 24, groups_of(2, 2, kNone)});
        scenario(e, "mixed_stretch", *l, want, 5, 1, 2, 3);
    }
    {
        auto l = start(e);
        write_args(e, *l, kArgs, 6, 3, 0);
        barrier(e, *l, kUav, kIndirect, false);
        std::vector<Expect> want;
        for (std::uint32_t i = 0; i < 6; ++i) {
            indirect_out(e, *l, kArgs, i, i, 30 + i);
            want.push_back({i, 30 + i, i == 3 ? 0u : groups_of(i, 0, kNone)});
        }
        scenario(e, "runaway_clamped", *l, want, 6, 1, 5, 6);
    }
    {
        auto l = start(e);
        write_args(e, *l, kArgs, 4, kNone, 1);
        write_args(e, *l, kArgsB, 3, kNone, 4);
        barrier(e, *l, kUav, kIndirect, false);
        std::vector<Expect> want;
        for (std::uint32_t i = 0; i < 4; ++i) {
            indirect_out(e, *l, kArgs, i, i, 40 + i);
            want.push_back({i, 40 + i, groups_of(i, 1, kNone)});
        }
        l->fill_buffer_u32(e.scratch.get(), 0, 4096, 0x01010101u);
        for (std::uint32_t i = 0; i < 3; ++i) {
            indirect_out(e, *l, kArgsB, i, 4 + i, 50 + i);
            want.push_back({4 + i, 50 + i, groups_of(i, 4, kNone)});
        }
        scenario(e, "fill_splits_stretch", *l, want, 7, 2, 5, 7);
    }
    {
        auto l = start(e);
        write_args(e, *l, kArgs, 4, kNone, 3);
        write_args(e, *l, kArgsB, 3, 1, 5);
        barrier(e, *l, kUav, kIndirect, false);
        std::vector<Expect> want;
        for (std::uint32_t i = 0; i < 4; ++i) {
            indirect_out(e, *l, kArgs, i, i, 60 + i);
            want.push_back({i, 60 + i, groups_of(i, 3, kNone)});
        }
        barrier(e, *l, kUav, kUav, true);
        for (std::uint32_t i = 0; i < 3; ++i) {
            indirect_out(e, *l, kArgsB, i, 4 + i, 70 + i);
            want.push_back({4 + i, 70 + i, i == 1 ? 0u : groups_of(i, 5, kNone)});
        }
        scenario(e, "barrier_splits_stretch", *l, want, 7, 2, 5, 7);
    }
}

int child(const char* out_path) {
    const char* h = std::getenv("GTA6RT_METAL_PREPASS_HOIST");
    hoist_on = h && *h && *h != '0';
    auto dev = gta6rt::metal::create_device();
    if (!dev) return 1;
    auto queue = dev->create_queue(QueueType::compute, "compute");
    Env e;
    e.dev = dev.get();
    e.q = queue.get();
    std::string err;
    e.lib = dev->create_library_msl(test::read_file(test::shader_path("prepass_hoist.metal")), MslOptions{}, &err);
    CHECK(e.lib != nullptr, "library: %s", err.c_str());
    if (!e.lib) return test::finish("metal_test_prepass_hoist child");
    e.root = dev->create_root_layout(RootLayoutDesc{});
    HeapDesc hd;
    hd.size = 64ull << 20;
    hd.memory = MemoryKind::shared;
    hd.console_arena = true;
    hd.label = "prepass hoist arena";
    e.arena = dev->create_heap(hd);
    CHECK(e.arena && e.arena->arena(), "arena");
    if (!e.arena) return test::finish("metal_test_prepass_hoist child");
    e.cpu = static_cast<std::uint8_t*>(e.arena->arena()->cpu_pointer());
    e.base = e.arena->host_gpu_address();
    e.scratch = dev->create_buffer({4096, MemoryKind::shared, usage::copy | usage::unordered_access, "fill"});
    e.args = make(e, "cs_ph_args");
    e.out = make(e, "cs_ph_out");
    CHECK(e.args->status() == Status::ok && e.out->status() == Status::ok && e.scratch, "pipelines: %s %s",
          e.args->error().c_str(), e.out->error().c_str());
    if (test::failures) return test::finish("metal_test_prepass_hoist child");
    const char* loop = std::getenv("GTA6RT_TEST_PREPASS_HOIST_SECONDS");
    const auto stop = std::chrono::steady_clock::now() + std::chrono::seconds(loop ? std::atoi(loop) : 0);
    do {
        results.clear();
        run_all(e);
    } while (std::chrono::steady_clock::now() < stop);
    std::ofstream(out_path) << results;
    return test::finish("metal_test_prepass_hoist child");
}

std::string run_child(const char* self, const char* hoist, const std::filesystem::path& out) {
    const std::string cmd = std::string("GTA6RT_METAL_PREPASS_HOIST=") + hoist + " \"" + self + "\" --child \"" +
                            out.string() + "\"";
    const int rc = std::system(cmd.c_str());
    CHECK(rc == 0, "child with GTA6RT_METAL_PREPASS_HOIST=%s exited %d", hoist, rc);
    return test::read_file(out.string());
}

}  // namespace

int main(int argc, char** argv) {
    if (argc > 2 && std::strcmp(argv[1], "--child") == 0) return child(argv[2]);
    const auto dir = std::filesystem::temp_directory_path() / ("gta6rt-prepass-hoist-" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    const std::string off = run_child(argv[0], "0", dir / "off.txt");
    const std::string on = run_child(argv[0], "1", dir / "on.txt");
    std::filesystem::remove_all(dir);
    std::printf("outputs with the switch off:\n%s", off.c_str());
    std::printf("outputs with the switch on:\n%s", on.c_str());
    CHECK(!off.empty() && off == on, "output hashes and clamp counts are identical with the switch on and off");
    return test::finish("metal_test_prepass_hoist");
}
