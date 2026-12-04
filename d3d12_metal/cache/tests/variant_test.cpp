// Split64 and dual-source pipelines in the pipeline cache (GTA6RT_METAL_PCACHE_DIRECT=1) and the refused-key memo.
//   variant_test DIR codec    texts, keys, memo file (no device)
//   variant_test DIR archive  three processes over one archive directory: DIRECT=1 records, prebuilds and archives a
//                             split64 pipeline (first split64 row of the store) and a dual-source one, and learns a
//                             refusal (a synthetic kernel over the threadgroup memory limit, compiled, never run);
//                             DIRECT=1 again finds both in the archive and compiles nothing refused (also one folded
//                             from a round-20 label memo); DIRECT unset loads the same directory as before the change
//                             and keeps the variant entries in the manifest.

#include "pcache.h"

#include <gta6rt_metal/metal_backend.h>
#include <gta6rt_shaderc_msl/catalog.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <spawn.h>
#include <sstream>
#include <sys/wait.h>
#include <thread>

extern char** environ;

namespace gpu = gta6rt::gpu;
namespace pc = gta6rt::pcache;
namespace sc = gta6rt::shaderc_msl;
namespace fs = std::filesystem;

static int failures = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            ++failures;                                                       \
        }                                                                     \
    } while (0)

namespace {

std::string slurp(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int codec(const fs::path& dir) {
    fs::remove_all(dir);
    fs::create_directories(dir);
    const pc::ContentKeyFn ck = [](const std::string& n) { return "abc" + n; };
    {
        gpu::ComputePipelineDesc c;
        c.threads = {8, 8, 1};
        CHECK(pc::encode(pc::spec_of(c, "x", ck)) == "C cs=x@abcx th=8.8.1");
    }
    const std::string split = pc::split_content(3, 67, 128, std::string("cas/aa/") + std::string(64, 'a') + ".metallib",
                                                std::string("cas/bb/") + std::string(64, 'b') + ".metallib");
    CHECK(split == "3.67.128.aaaaaaaaaaaaaaaa.bbbbbbbbbbbbbbbb");
    gpu::MeshPipelineDesc m;
    m.object_threads = {1, 1, 1};
    m.mesh_threads = {128, 1, 1};
    m.payload_bytes = 24;
    const pc::Spec plain = pc::spec_of(m, "MS_a", "PS_b", ck);
    pc::Spec s = plain, d = plain, sd = plain, back;
    s.split = split;
    d.dual = true;
    sd.split = split;
    sd.dual = true;
    const std::string tp = pc::encode(plain), ts = pc::encode(s), td = pc::encode(d), tsd = pc::encode(sd);
    CHECK(tp.find(" sp=") == std::string::npos && tp.find(" dv=") == std::string::npos);
    CHECK(ts == tp + " sp=" + split && td == tp + " dv=1" && tsd == ts + " dv=1");
    for (const auto* t : {&tp, &ts, &td, &tsd}) {
        std::string why;
        CHECK(pc::decode(*t, back, &why));
        CHECK(pc::encode(back) == *t);
    }
    CHECK(pc::decode(tsd, back) && back.split == split && back.dual);
    CHECK(pc::key_of(tp) != pc::key_of(ts) && pc::key_of(tp) != pc::key_of(td) && pc::key_of(ts) != pc::key_of(tsd));
    gpu::RenderPipelineDesc r;
    pc::Spec rd = pc::spec_of(r, "VS_a", "PS_b", ck);
    rd.dual = true;
    CHECK(pc::decode(pc::encode(rd), back) && back.dual && back.kind == pc::Kind::render);
    CHECK(!pc::decode(pc::encode(pc::spec_of(r, "VS_a", "PS_b", ck)) + " sp=1.2.3.a.b", back));
    CHECK(!pc::decode("C cs=a@- th=1.1.1 dv=1", back));
    CHECK(!pc::decode(tp + " dv=0", back));
    CHECK(!pc::decode(ts + " sp=" + split, back));
    CHECK(!pc::decode(tp + " sp=", back));

    gpu::PipelineLimit limit;
    limit.kind = gpu::PipelineLimit::Kind::threadgroup_memory;
    CHECK(pc::function_refusal(gpu::Status::limit_exceeded, limit, "Threadgroup memory size (65536) exceeds"));
    limit.estimated = true;
    CHECK(!pc::function_refusal(gpu::Status::limit_exceeded, limit, "mesh size 99 B > 98 B"));
    CHECK(pc::function_refusal(gpu::Status::pipeline_failed, {}, "Threadgroup memory size and mesh size (29888 + 31968)"));
    CHECK(!pc::function_refusal(gpu::Status::pipeline_failed, {}, "XPC_ERROR_CONNECTION_INTERRUPTED"));

    const std::string memo = (dir / pc::kRefusedKeysFile).string();
    pc::Spec stale = plain;
    stale.names[0] = "stale";
    const auto refused = [](const pc::Spec& x, const char* why) {
        return pc::Refused{pc::key_of(pc::encode(x)), pc::encode(x), why};
    };
    CHECK(pc::append_refused(memo, "version 1\nsecond line", refused(s, "Threadgroup memory size (36336)\texceeds")));
    CHECK(pc::append_refused(memo, "ignored", refused(d, "why\nnot")));
    CHECK(pc::append_refused(memo, "ignored", refused(stale, "x")));
    CHECK(!pc::append_refused(memo, "ignored", {"k", "a\tb", "x"}));
    { std::ofstream(memo, std::ios::app) << "0000000000000000\t" << ts << "\tkey of another text\n"; }
    const auto current = [](const pc::Spec& x) { return x.names[0] != "stale"; };
    std::size_t dropped = 0;
    const std::string before = slurp(memo);
    CHECK(pc::load_refused(memo, "version 2", current, false, &dropped).empty() && dropped == 4);
    CHECK(slurp(memo) == before);
    auto kept = pc::load_refused(memo, "version 1 second line", current, true, &dropped);
    CHECK(kept.size() == 2 && dropped == 2);
    CHECK(kept.size() == 2 && kept[0].key == pc::key_of(ts) && kept[0].reason.find('\t') == std::string::npos);
    CHECK(kept.size() == 2 && kept[1].text == td && kept[1].reason == "why not");
    kept = pc::load_refused(memo, "version 1 second line", current, true, &dropped);
    CHECK(kept.size() == 2 && dropped == 0);
    CHECK(pc::load_refused((dir / "none.txt").string(), "v", current, true, &dropped).empty() && dropped == 0);
    CHECK(!fs::exists(dir / "none.txt"));

    pc::Manifest man;
    for (const auto* t : {&tp, &ts, &tsd}) {
        pc::Entry e;
        e.text = *t;
        e.key = pc::key_of(*t);
        e.t = double(man.size());
        man.note(e);
    }
    const std::string mp = (dir / "m.txt").string();
    CHECK(man.save(mp));
    pc::Manifest again;
    std::string why;
    CHECK(again.load(mp, &why) && again.size() == 3 && again.find(pc::key_of(tsd)));
    fs::remove_all(dir);
    std::printf("%s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}

constexpr const char* kTgOver = R"(#include <metal_stdlib>
using namespace metal;
kernel void main0(device uint* out [[buffer(0)]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint big[16384];
    big[tid] = tid;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[tid] = big[(tid * 7u) & 16383u];
}
)";

struct World {
    std::string catalog_path, split_ms;
    sc::Catalog catalog;
    std::unique_ptr<gpu::Device> device;
    std::unique_ptr<gpu::RootLayout> root;
    std::map<std::string, std::unique_ptr<gpu::ShaderLibrary>> libs;
    std::atomic<int> dual_asks{0}, split_asks{0};
    pc::ContentKeyFn content;
    pc::LibraryFn library;
    std::function<std::string(const std::string&)> split_of;
};

// The first split64 row of the store whose two libraries are on disk.
std::string first_split(const World& w) {
    std::ifstream in(w.catalog_path);
    for (std::string line; std::getline(in, line);) {
        if (line.empty() || line[0] == '#') continue;
        const std::string name = line.substr(0, line.find('\t'));
        const sc::ShaderEntry* e = w.catalog.find(name);
        if (e && e->mesh_route == "split64" && e->split.present && fs::exists(w.catalog.path(e->split.mesh_metallib)) &&
            fs::exists(w.catalog.path(e->split.object_metallib)))
            return name;
    }
    return {};
}

gpu::ShaderLibrary* load(World& w, const std::string& key, const std::string& path, std::string* error) {
    auto& l = w.libs[key];
    if (!l) {
        const std::string bytes = slurp(path);
        if (bytes.empty()) {
            if (error) *error = "no file " + path;
            return nullptr;
        }
        l = w.device->create_library_metallib(
            std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()), error);
    }
    return l.get();
}

void setup(World& w, const fs::path& dir) {
    w.device = gta6rt::metal::create_device({});
    std::string log;
    CHECK(pc::open_archive(*w.device, dir.string(), "pcache variant test", true, &log) == gpu::Status::ok);
    gpu::RootLayoutDesc rd;
    rd.push_bytes = 144;
    rd.user_dwords = 32;
    rd.split_sets = true;
    for (std::uint32_t b = 0; b < 29; ++b)
        rd.tables.push_back({b, b == 1 ? gpu::DescriptorKind::sampler : b == 2 ? gpu::DescriptorKind::buffer
                                                                                : gpu::DescriptorKind::texture});
    w.root = w.device->create_root_layout(rd);
    w.content = [&w](const std::string& n) {
        const auto* e = w.catalog.find(n);
        return e ? e->key : std::string("-");
    };
    w.split_of = [&w](const std::string& n) {
        const auto* e = w.catalog.find(n);
        return e && e->mesh_route == "split64" && e->split.present
                   ? pc::split_content(e->split.chunks, e->split.vmax, e->split.pmax, e->split.mesh_metallib,
                                       e->split.object_metallib)
                   : std::string();
    };
    w.library = [&w](const std::string& name, const char* stage, std::function<void()>) {
        pc::Library out;
        const std::string tag = stage;
        if (name.rfind("test/tg_over", 0) == 0) {
            auto& l = w.libs[name];
            if (!l) l = w.device->create_library_msl(kTgOver, {}, &out.error);
            out.library = l.get();
            out.entry = "main0";
            return out;
        }
        const auto* e = w.catalog.find(name);
        if (!e) {
            out.error = "not in the store";
            return out;
        }
        if (tag == "ms+split" || tag == "os+split") {
            ++w.split_asks;
            const std::string& rel = tag[0] == 'm' ? e->split.mesh_metallib : e->split.object_metallib;
            out.library = load(w, rel, w.catalog.path(rel), &out.error);
        } else {
            if (tag == "ps+dual") ++w.dual_asks;
            out.library = load(w, name, w.catalog.library_path(*e), &out.error);
        }
        const auto names = out.library ? out.library->function_names() : std::vector<std::string>{};
        out.entry = names.empty() ? "main0" : names.front();
        for (const auto& f : names)
            if (f == "main0") out.entry = f;
        return out;
    };
}

struct Pipelines {
    gpu::MeshPipelineDesc split;
    gpu::RenderPipelineDesc dual;
    gpu::ComputePipelineDesc over;
    pc::Variant split_v, dual_v;
};

Pipelines pipelines(World& w) {
    Pipelines p;
    p.split.object_threads = {1, 1, 1};
    p.split.mesh_threads = {128, 1, 1};
    p.split.payload_bytes = 24;
    p.split_v.split = w.split_of(w.split_ms);
    p.dual.rt_count = 1;
    p.dual.rt_formats[0] = 28;
    p.dual.inputs = {{0, 6, 0, 0, false, 1}, {1, 2, 0, 12, false, 1}, {2, 16, 0, 28, false, 1}};
    p.dual_v.dual = true;
    p.over.threads = {64, 1, 1};
    return p;
}

const char* kVs = "VS_Blit_6e5520d1_Wrapped";
const char* kPs = "PS_BlitColour_6e5520d1_Wrapped";

pc::Entry entry(const pc::Spec& spec, double t) {
    pc::Entry e;
    e.text = pc::encode(spec);
    e.key = pc::key_of(e.text);
    e.phase = pc::Phase::boot;
    e.t = t;
    return e;
}

bool wait_for(const std::function<bool()>& pred, double seconds) {
    const auto t0 = std::chrono::steady_clock::now();
    while (!pred()) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::duration<double>(seconds)) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return true;
}

// First uses with the libraries a device shim would bind.
std::unique_ptr<gpu::MeshPipeline> use_split(World& w, const Pipelines& p, std::string* why) {
    gpu::MeshPipelineDesc d = p.split;
    const pc::Library ms = w.library(w.split_ms, "ms+split", {}), os = w.library(w.split_ms, "os+split", {});
    d.mesh = {ms.library, ms.entry};
    d.object = {os.library, os.entry};
    d.root = w.root.get();
    d.mode = gpu::CompileMode::async;
    d.not_ready = gpu::NotReady::skip;
    return pc::make_mesh(*w.device, d, &w, w.split_ms, "", p.split_v, why);
}

std::unique_ptr<gpu::RenderPipeline> use_dual(World& w, const Pipelines& p, std::string* why) {
    gpu::RenderPipelineDesc d = p.dual;
    const pc::Library vs = w.library(kVs, "vs", {}), ps = w.library(kPs, "ps+dual", {});
    d.vs = {vs.library, vs.entry};
    d.ps = {ps.library, ps.entry};
    d.root = w.root.get();
    d.mode = gpu::CompileMode::async;
    d.not_ready = gpu::NotReady::skip;
    return pc::make_render(*w.device, d, &w, kVs, kPs, p.dual_v, why);
}

std::unique_ptr<gpu::ComputePipeline> use_over(World& w, const Pipelines& p, const char* name, std::string* why) {
    gpu::ComputePipelineDesc d = p.over;
    const pc::Library cs = w.library(name, "cs", {});
    d.cs = {cs.library, cs.entry};
    d.root = w.root.get();
    d.mode = gpu::CompileMode::async;
    d.not_ready = gpu::NotReady::skip;
    return pc::make_compute(*w.device, d, &w, name, why);
}

int child(const fs::path& dir, const std::string& step, const std::string& port) {
    World w;
    w.catalog_path = port + "/build/shaderc_msl/runs/main/manifest.tsv";
    if (!w.catalog.load(w.catalog_path)) return 77;
    w.split_ms = first_split(w);
    setup(w, dir);
    const Pipelines p = pipelines(w);
    pc::Spec split = pc::spec_of(p.split, w.split_ms, "", w.content);
    split.split = p.split_v.split;
    pc::Spec dual = pc::spec_of(p.dual, kVs, kPs, w.content);
    dual.dual = true;
    const pc::Spec over = pc::spec_of(p.over, "test/tg_over", w.content);
    const pc::Spec over2 = pc::spec_of(p.over, "test/tg_over2", w.content);
    const std::string manifest = (dir / "pcache-manifest.txt").string();
    const std::string memo = (dir / pc::kRefusedKeysFile).string();
    pc::StartConfig cfg;
    cfg.device = w.device.get();
    cfg.root = w.root.get();
    cfg.libraries = w.library;
    cfg.content_key = w.content;
    cfg.split_content = w.split_of;
    cfg.directory = dir.string();
    std::string why;

    if (step == "run1") {
        pc::Manifest m;
        m.note(entry(split, 1));
        m.note(entry(dual, 2));
        m.note(entry(over, 3));
        CHECK(m.save(manifest));
        pc::start(cfg);
        CHECK(wait_for([] { return pc::counters().prebuilt + pc::counters().prebuild_failed >= 3; }, 240));
        const auto c = pc::counters();
        std::printf("run1: %s\n", pc::report().c_str());
        CHECK(c.prebuilt == 2 && c.prebuild_failed == 1 && c.prebuilt_from_archive == 0);
        CHECK(c.refused_learned == 1 && c.refused_known == 1);
        CHECK(w.split_asks >= 2 && w.dual_asks >= 1);
        CHECK(slurp(memo).find(pc::key_of(pc::encode(over))) != std::string::npos);
        auto s = use_split(w, p, &why);
        CHECK(s && s->state() == gpu::PipelineState::ready);
        auto d = use_dual(w, p, &why);
        CHECK(d && d->state() == gpu::PipelineState::ready);
        CHECK(pc::counters().adopted_ready == 2);
        why.clear();
        CHECK(!use_over(w, p, "test/tg_over", &why) && why.find("Threadgroup memory") != std::string::npos);
        CHECK(pc::counters().created == 0 && pc::counters().refused_first_uses == 1);
    } else if (step == "run2") {
        pc::Manifest m;
        CHECK(m.load(manifest, &why));
        m.note(entry(over2, 4));
        CHECK(m.save(manifest));
        std::ofstream(dir / "pcache-refused.txt")
            << "# gta6rt pcache refused 1\n# version " << pc::opened_archive_key()
            << "\ntest/tg_over2\t-\tThreadgroup memory size (65536) exceeds the maximum threadgroup memory allowed\n";
        pc::start(cfg);
        CHECK(wait_for([] { return pc::counters().prebuilt >= 2; }, 240));
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto c = pc::counters();
        std::printf("run2: %s\n", pc::report().c_str());
        CHECK(c.prebuilt == 2 && c.prebuilt_from_archive == 2 && c.prebuild_failed == 0);
        CHECK(c.refused_known == 2 && c.refused_learned == 0);
        auto s = use_split(w, p, &why);
        CHECK(s && s->state() == gpu::PipelineState::ready && s->from_archive());
        CHECK(!use_over(w, p, "test/tg_over", &why) && !use_over(w, p, "test/tg_over2", &why));
        CHECK(pc::counters().created == 0 && pc::counters().refused_first_uses == 2);
        CHECK(pc::load_refused(memo, pc::opened_archive_key(), {}, false).size() == 2);
    } else if (step == "run3") {
        const std::string memo_before = slurp(memo);
        pc::Manifest before;
        CHECK(before.load(manifest, &why));
        pc::start(cfg);
        CHECK(wait_for([] { return pc::counters().prebuild_failed >= 2; }, 240));
        std::this_thread::sleep_for(std::chrono::seconds(1));
        const auto c = pc::counters();
        std::printf("run3: %s\n", pc::report().c_str());
        CHECK(c.prebuilt == 0 && c.prebuild_failed == 2 && c.refused_known == 0);
        auto s = use_split(w, p, &why);
        CHECK(s != nullptr);
        CHECK(pc::counters().first_uses == 0 && pc::counters().created == 0);
        CHECK(s && s->wait() == gpu::Status::ok && s->from_archive());
        pc::flush("test");
        pc::Manifest after;
        CHECK(after.load(manifest, &why) && after.size() == before.size());
        CHECK(after.find(pc::key_of(pc::encode(split))) && after.find(pc::key_of(pc::encode(dual))));
        CHECK(slurp(memo) == memo_before);
    } else {
        std::fprintf(stderr, "unknown step %s\n", step.c_str());
        return 2;
    }
    pc::flush("test");
    pc::forget(&w);
    pc::stop();
    CHECK(w.device->flush_pipeline_cache(nullptr) == gpu::Status::ok);
    std::printf("%s: %s (%d failures)\n", step.c_str(), failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}

int spawn(const char* self, const fs::path& dir, const char* step, bool direct) {
    if (direct) ::setenv("GTA6RT_METAL_PCACHE_DIRECT", "1", 1);
    else ::unsetenv("GTA6RT_METAL_PCACHE_DIRECT");
    std::string d = dir.string(), s = step, w = "child";
    char* argv[] = {const_cast<char*>(self), d.data(), w.data(), s.data(), nullptr};
    pid_t pid = 0;
    if (posix_spawn(&pid, self, nullptr, nullptr, argv, environ) != 0) return -1;
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0) {
    }
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

}  // namespace

int main(int argc, char** argv) {
    const std::string port = GTA6RT_PORT_ROOT;
    const fs::path dir = argc > 1 ? argv[1] : "pcache-variant-tmp";
    const std::string mode = argc > 2 ? argv[2] : "codec";
    if (mode == "codec") return codec(dir);
    if (mode == "child") return child(dir, argc > 3 ? argv[3] : "", port);
    if (mode != "archive") {
        std::fprintf(stderr, "usage: variant_test DIR codec|archive\n");
        return 2;
    }
    World probe;
    probe.catalog_path = port + "/build/shaderc_msl/runs/main/manifest.tsv";
    if (!probe.catalog.load(probe.catalog_path) || !probe.catalog.find(kVs) || !probe.catalog.find(kPs) ||
        first_split(probe).empty()) {
        std::printf("SKIP: no shader store with the blit shaders and a split64 row\n");
        return 77;
    }
    fs::remove_all(dir);
    fs::create_directories(dir);
    ::setenv("GTA6RT_METAL_ARCHIVE_TIERS", "off", 1);
    ::setenv("GTA6RT_METAL_PCACHE_PREBUILD", "all", 1);
    ::unsetenv("GTA6RT_METAL_PCACHE_REFUSED");
    int rc = 0;
    const std::pair<const char*, bool> steps[] = {{"run1", true}, {"run2", true}, {"run3", false}};
    for (const auto& [step, direct] : steps) {
        const int r = spawn(argv[0], dir, step, direct);
        std::printf("%s (GTA6RT_METAL_PCACHE_DIRECT %s): exit %d\n", step, direct ? "1" : "unset", r);
        if (r != 0) rc = 1;
        if (r != 0) break;
    }
    if (!rc) fs::remove_all(dir);
    std::printf("%s\n", rc ? "FAIL" : "PASS");
    return rc;
}
