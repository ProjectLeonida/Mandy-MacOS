import os
import re
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.normpath(os.path.join(here, ".."))
replay = os.path.join(src, "metal_replay.cpp")

usage = "usage: replay_state_test.py [--bench]"

harness = r"""
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <shared_mutex>
#include <span>
#include <vector>
#include "metal_va_index.h"
#include "replay_lookup_cache.h"
#include "replay_state_shadow.h"

struct Viewport { float x = 0, y = 0, width = 0, height = 0, min_depth = 0, max_depth = 1; };
struct Rect { std::int32_t left = 0, top = 0, right = 0, bottom = 0; };
struct VertexBufferView { std::uint64_t va = 0; std::uint32_t size = 0, stride = 0; };
struct IndexBufferView { std::uint64_t va = 0; std::uint32_t size = 0, format = 0; };
struct RenderPipeline { int id; };
struct MeshPipeline { int id; };

struct DrawState {
    RenderPipeline* pipeline = nullptr;
    const void* root = nullptr;
    std::array<std::uint32_t, 32> user_data{};
    std::uint64_t heap_base = 0, code_base = 0;
    std::array<void*, 32> tables{};
    std::array<VertexBufferView, 8> vertex_buffers{};
    IndexBufferView index{};
    std::uint32_t topology = 4;
    Viewport viewport{};
    bool viewport_set = false;
    Rect scissor{};
    bool scissor_set = false;
    std::array<float, 4> blend_factor{1, 1, 1, 1};
    std::uint32_t stencil_ref = 0, stencil_back_ref = 0;
    bool separate_stencil_refs = false;
    void* compute = nullptr;
    MeshPipeline* mesh = nullptr;
};

struct List {
    std::shared_ptr<DrawState> state_ = std::make_shared<DrawState>();
    bool shared_ = false;
    std::uint64_t copies = 0;
    std::vector<std::shared_ptr<const DrawState>> draws;
    DrawState& edit() {
        if (shared_) {
            state_ = std::make_shared<DrawState>(*state_);
            shared_ = false;
            ++copies;
        }
        return *state_;
    }
    void set_pipeline(RenderPipeline* p) { edit().pipeline = p; }
    void set_mesh_pipeline(MeshPipeline* p) { edit().mesh = p; }
    void set_user_data(std::uint32_t first, std::span<const std::uint32_t> d) {
        auto& s = edit();
        for (std::size_t i = 0; i < d.size() && first + i < 32; ++i) s.user_data[first + i] = d[i];
    }
    void set_code_base(std::uint64_t v) { edit().code_base = v; }
    void set_vertex_buffers(std::uint32_t first, std::span<const VertexBufferView> v) {
        auto& s = edit();
        for (std::size_t i = 0; i < v.size() && first + i < 8; ++i) s.vertex_buffers[first + i] = v[i];
    }
    void set_index_buffer(const IndexBufferView& v) { edit().index = v; }
    void set_topology(std::uint32_t t) { edit().topology = t; }
    void set_viewport(const Viewport& v) {
        auto& s = edit();
        s.viewport = v;
        s.viewport_set = true;
    }
    void set_scissor(const Rect& r) {
        auto& s = edit();
        s.scissor = r;
        s.scissor_set = true;
    }
    void set_blend_factor(const std::array<float, 4>& f) { edit().blend_factor = f; }
    void set_stencil_refs(std::uint32_t f, std::uint32_t b) {
        auto& s = edit();
        s.stencil_ref = f;
        s.stencil_back_ref = b;
        s.separate_stencil_refs = true;
    }
    void draw(bool keep) {
        shared_ = true;
        if (keep) draws.push_back(state_);
    }
};

using Shadow = leonida::StateShadow<List, VertexBufferView, IndexBufferView, Viewport, Rect>;

struct Scene {
    std::mt19937_64 rng;
    RenderPipeline pipes[6]{{0}, {1}, {2}, {3}, {4}, {5}};
    MeshPipeline meshes[2]{{0}, {1}};
    std::array<std::uint32_t, 32> user{};
    std::vector<VertexBufferView> vbs;
    explicit Scene(std::uint64_t seed) : rng(seed), vbs(8) {}
    std::uint64_t pick(std::uint64_t n) { return rng() % n; }
    template <class Apply>
    void draw(Apply&& a, bool compute) {
        if (pick(4) == 0) user[pick(32)] = std::uint32_t(pick(5));
        if (compute) {
            a.user_data(user);
            a.code_base(0x1000 * pick(3));
            return;
        }
        if (pick(10) == 0) a.mesh_pipeline(&meshes[pick(2)]);
        else a.pipeline(&pipes[pick(3) ? pick(2) : pick(6)]);
        if (pick(5) == 0) vbs[pick(8)] = {0x1000 * pick(4), std::uint32_t(64 * pick(3)), std::uint32_t(4 * pick(3))};
        const std::size_t used = 1 + pick(8);
        a.vertex_buffers({vbs.data(), used});
        if (pick(2)) a.index_buffer({0x9000 * pick(2), 600, std::uint32_t(pick(2))});
        a.topology(std::uint32_t(pick(6) ? 4 : pick(6)));
        a.user_data(user);
        a.code_base(0x1000 * pick(3));
        a.viewport({0, 0, float(1280 >> pick(2)), 720, 0, pick(9) ? 1.0f : -0.0f});
        a.scissor({0, 0, std::int32_t(1280 >> pick(2)), 720});
        a.blend_factor({1, 1, pick(7) ? 1.0f : 0.5f, 1});
        a.stencil_refs(std::uint32_t(pick(5) ? 0 : pick(3)), 0);
    }
};

struct Direct {
    List& out;
    template <class P> void pipeline(P* p) { out.set_pipeline(p); }
    template <class P> void mesh_pipeline(P* p) { out.set_mesh_pipeline(p); }
    void user_data(const std::array<std::uint32_t, 32>& d) { out.set_user_data(0, d); }
    void code_base(std::uint64_t v) { out.set_code_base(v); }
    void vertex_buffers(std::span<const VertexBufferView> v) { out.set_vertex_buffers(0, v); }
    void index_buffer(const IndexBufferView& v) { out.set_index_buffer(v); }
    void topology(std::uint32_t t) { out.set_topology(t); }
    void viewport(const Viewport& v) { out.set_viewport(v); }
    void scissor(const Rect& r) { out.set_scissor(r); }
    void blend_factor(const std::array<float, 4>& f) { out.set_blend_factor(f); }
    void stencil_refs(std::uint32_t f, std::uint32_t b) { out.set_stencil_refs(f, b); }
};

static bool same(const DrawState& a, const DrawState& b) {
    const auto id = [](const auto* p) { return p ? p->id : -1; };
    if (id(a.pipeline) != id(b.pipeline) || id(a.mesh) != id(b.mesh) || a.user_data != b.user_data || a.code_base != b.code_base ||
        a.topology != b.topology || a.viewport_set != b.viewport_set || a.scissor_set != b.scissor_set ||
        std::memcmp(&a.viewport, &b.viewport, sizeof a.viewport) || std::memcmp(&a.scissor, &b.scissor, sizeof a.scissor) ||
        std::memcmp(&a.index, &b.index, sizeof a.index) || a.blend_factor != b.blend_factor ||
        a.stencil_ref != b.stencil_ref || a.stencil_back_ref != b.stencil_back_ref ||
        a.separate_stencil_refs != b.separate_stencil_refs)
        return false;
    for (int i = 0; i < 8; ++i)
        if (std::memcmp(&a.vertex_buffers[i], &b.vertex_buffers[i], sizeof(VertexBufferView))) return false;
    return true;
}

struct Buffer { int id; };
struct VaRange { std::uint64_t end; Buffer* buffer; std::uint64_t offset; };

struct Registry {
    leonida::VaIndex<VaRange> vas;
    std::uint64_t gen = 0;
    std::vector<std::uint64_t> pipes = std::vector<std::uint64_t>(64, 0);
    std::uint64_t pipe_gen = 0;
    bool buffer_at(std::uint64_t va, std::uint64_t& bytes, Buffer*& buffer, std::uint64_t& offset) const {
        const auto* best = vas.best(va, bytes);
        if (!best) return false;
        buffer = best->value.buffer;
        offset = best->value.offset + (va - best->start);
        bytes = std::min(bytes, best->end - va);
        return true;
    }
    bool pipeline(std::uint64_t id, std::uint64_t& out) const {
        if (id >= pipes.size() || !pipes[id]) return false;
        out = pipes[id];
        return true;
    }
};

static std::uint64_t lookup_history(std::uint64_t seed, bool cached, std::uint64_t& hits) {
    std::mt19937_64 rng(seed);
    Registry r;
    Buffer buffers[16];
    for (int i = 0; i < 16; ++i) buffers[i].id = i;
    std::vector<std::uint64_t> starts;
    leonida::BufferAtCache<Buffer, 256> vc;
    leonida::GenCache<std::uint64_t, 64> pc;
    std::uint64_t digest = 1469598103934665603ull;
    const auto mix = [&](std::uint64_t v) { digest = (digest ^ v) * 1099511628211ull; };
    for (int s = 0; s < 4000; ++s) {
        const auto e = rng() % 100;
        if (e < 4) {
            const std::uint64_t start = 0x100000 + (rng() % 64) * 0x1000, bytes = 0x1000 * (1 + rng() % 8);
            r.vas.add(start, bytes, VaRange{start + bytes, &buffers[rng() % 16], rng() % 4096});
            starts.push_back(start);
            ++r.gen;
        } else if (e < 6 && !starts.empty()) {
            const std::uint64_t start = starts[rng() % starts.size()];
            r.vas.erase_first(start, [](const VaRange&) { return true; });
            ++r.gen;
        } else if (e < 8) {
            r.pipes[rng() % 64] = rng() % 3 ? rng() : 0;
            ++r.pipe_gen;
        } else if (e < 55) {
            const std::uint64_t va = 0x100000 + (rng() % 0x48) * 0x1000 + (rng() % 8) * 0x100;
            std::uint64_t bytes = rng() % 3 ? 0x400 : 0x10000;
            Buffer* b = nullptr;
            std::uint64_t off = 0;
            const bool ok = cached ? vc.get(va, bytes, b, off, [&] { return r.gen; },
                                            [&](std::uint64_t a, std::uint64_t& n, Buffer*& bb, std::uint64_t& o) {
                                                return r.buffer_at(a, n, bb, o);
                                            })
                                   : r.buffer_at(va, bytes, b, off);
            mix(ok);
            if (ok) {
                mix(b->id);
                mix(off);
                mix(bytes);
            }
        } else {
            const std::uint64_t id = rng() % 70;
            std::uint64_t v = 0;
            const bool ok = cached ? pc.get(id, v, [&] { return r.pipe_gen; },
                                            [&](std::uint64_t k, std::uint64_t& out) { return r.pipeline(k, out); })
                                   : r.pipeline(id, v);
            mix(ok);
            mix(ok ? v : 0);
        }
    }
    hits += vc.hits() + pc.hits();
    return digest;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (const bool on : {false, true}) {
            Scene scene(9);
            List out;
            Shadow shadow(out, on);
            const int n = 400000;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                Scene& s = scene;
                if (s.pick(8)) {
                    shadow.user_data(s.user);
                    shadow.code_base(0);
                    shadow.viewport({0, 0, 1280, 720, 0, 1});
                    shadow.scissor({0, 0, 1280, 720});
                    shadow.blend_factor({1, 1, 1, 1});
                    shadow.stencil_refs(0, 0);
                    shadow.topology(4);
                    shadow.pipeline(&s.pipes[s.pick(64) ? 0 : 1]);
                    shadow.vertex_buffers({s.vbs.data(), 2});
                } else {
                    s.draw(shadow, false);
                }
                out.draw(false);
            }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
            std::printf("draw state per draw (7 of 8 draws repeat the state): %s %.1f ns, %llu state copies\n",
                        on ? "GTA6RT_METAL_STATE_DEDUP=1" : "upstream", ns, static_cast<unsigned long long>(out.copies));
        }
        Registry r;
        std::shared_mutex mutex;
        std::atomic<std::uint64_t> gen{0};
        Buffer buffers[64];
        for (int i = 0; i < 4000; ++i)
            r.vas.add(0x100000 + std::uint64_t(i) * 0x10000, 0x10000, VaRange{0x100000 + std::uint64_t(i + 1) * 0x10000,
                                                                             &buffers[i & 63], 0});
        std::vector<std::uint64_t> asked;
        std::mt19937_64 rng(3);
        for (int i = 0; i < 60; ++i) asked.push_back(0x100000 + (rng() % 4000) * 0x10000 + 0x40);
        for (const bool on : {false, true}) {
            leonida::BufferAtCache<Buffer, 256> cache;
            const auto direct = [&](std::uint64_t a, std::uint64_t& n, Buffer*& b, std::uint64_t& o) {
                std::shared_lock lock(mutex);
                return r.buffer_at(a, n, b, o);
            };
            const int n = 2000000;
            std::uint64_t sink = 0;
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < n; ++i) {
                std::uint64_t bytes = 0x400, off = 0;
                Buffer* b = nullptr;
                const std::uint64_t va = asked[std::size_t(i) % asked.size()];
                const bool ok = on ? cache.get(va, bytes, b, off, [&] { return gen.load(std::memory_order_acquire); }, direct)
                                   : direct(va, bytes, b, off);
                sink += ok ? off : 0;
            }
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
            std::printf("buffer_at per vertex/index view (4000 ranges, 60 distinct views): %s %.1f ns%s\n",
                        on ? "GTA6RT_METAL_REPLAY_LOOKUP_CACHE=1" : "upstream", ns, sink == 7 ? "!" : "");
        }
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 300;
    unsigned bad = 0;
    std::uint64_t draws = 0, saved = 0, hits = 0;
    for (unsigned h = 0; h < histories; ++h) {
        Scene a(h * 31 + 7), b(h * 31 + 7);
        List la, lb;
        Direct direct{la};
        Shadow shadow(lb, true);
        bool ok = true;
        for (int i = 0; i < 600; ++i) {
            const bool compute = a.pick(10) == 0;
            b.pick(10);
            a.draw(direct, compute);
            b.draw(shadow, compute);
            if (i % 97 == 0) shadow.forget();
            la.draw(true);
            lb.draw(true);
        }
        for (std::size_t i = 0; i < la.draws.size() && ok; ++i) ok = same(*la.draws[i], *lb.draws[i]);
        draws += la.draws.size();
        saved += la.copies - lb.copies;
        std::uint64_t ignored = 0;
        const bool lookups = lookup_history(h + 5, false, ignored) == lookup_history(h + 5, true, hits);
        if (!ok || !lookups) ++bad;
        std::printf("history %u state %s lookups %s\n", h, ok ? "same" : "DIFFERENT", lookups ? "same" : "DIFFERENT");
    }
    std::printf("draws compared %llu, state copies saved %llu, cached lookups answered %llu\n",
                static_cast<unsigned long long>(draws), static_cast<unsigned long long>(saved),
                static_cast<unsigned long long>(hits));
    return bad ? 1 : 0;
}
"""


def sites():
    s = open(replay).read()
    bad = []
    for name in ("set_user_data", "set_code_base", "set_pipeline", "set_mesh_pipeline", "set_vertex_buffers",
                 "set_index_buffer", "set_topology", "set_viewport", "set_scissor", "set_blend_factor",
                 "set_stencil_refs", "set_stencil_ref"):
        for m in re.finditer(r"out_\." + name + r"\(", s):
            bad.append("%d: out_.%s" % (s.count("\n", 0, m.start()) + 1, name))
    for name in ("graphics_pipeline", "compute_pipeline"):
        for m in re.finditer(r"context_\." + name + r"\(", s):
            line = s[s.rfind("\n", 0, m.start()):s.find("\n", m.start())]
            if "return" not in line and "lookup" not in line and "v)" not in line:
                bad.append("%d: context_.%s" % (s.count("\n", 0, m.start()) + 1, name))
    return bad


def main():
    if len(sys.argv) > 1 and sys.argv[1] not in ("--bench",):
        raise SystemExit(usage)
    bad = sites()
    for b in bad:
        print("replay sets backend state around the shadow:", b)
    with tempfile.TemporaryDirectory() as work:
        cpp = os.path.join(work, "replay_state.cpp")
        open(cpp, "w").write(harness)
        exe = os.path.join(work, "replay_state")
        r = subprocess.run(["nice", "-n", "20", "c++", "-arch", "x86_64", "-std=c++20", "-O2", "-w", "-I", src, cpp,
                            "-o", exe], capture_output=True, text=True)
        if r.returncode:
            sys.stderr.write(r.stderr[-6000:])
            raise SystemExit("build failed")
        if "--bench" in sys.argv:
            print(subprocess.run([exe, "--bench"], capture_output=True, text=True).stdout.strip())
            return 0
        r = subprocess.run([exe, "300"], capture_output=True, text=True)
        lines = [x for x in r.stdout.split("\n") if x.startswith("history")]
        differ = sum("DIFFERENT" in x for x in lines)
        print("%d histories, %d differing" % (len(lines), differ))
        print([x for x in r.stdout.split("\n") if x.startswith("draws")][0])
        ok = r.returncode == 0 and differ == 0 and len(lines) == 300 and not bad
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
