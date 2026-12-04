import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
source = os.path.normpath(os.path.join(here, "..", "..", "shims", "d3d12_com.cpp"))

usage = "usage: list_views_test.py <upstream d3d12_metal/shims/d3d12_com.cpp> [--bench]"


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def member(text, start):
    i = text.index(start)
    j = text.index("\n    }\n", i)
    return text[i:j + 7]


def pieces(new_path, old_path):
    n = open(new_path).read()
    o = open(old_path).read()
    views = "    const std::shared_ptr<const leonida::DrawViews>& draw_views() {"
    prep_old = "        for (const auto* list : graphics) {\n            for (const auto& command : list->commands().commands()) {"
    return {
        "@NEW_VIEWS@": member(n, views) + between(n, "    static_assert(sizeof(leonida::TargetView)", "    bool any_nonempty_viewport() const {"),
        "@OLD_VIEWS@": member(o, views),
        "@NEW_PREP@": between(n, "        std::unordered_set<leonida::ResourceId> prepared;", "        last_result_ = queue_.execute("),
        "@OLD_PREP@": between(o, prep_old, "        last_result_ = queue_.execute("),
    }


harness = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

static std::atomic<std::uint64_t> g_allocs{0};
void* operator new(std::size_t n) {
    g_allocs.fetch_add(1, std::memory_order_relaxed);
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

using UINT = unsigned;
static bool env(const char* name) {
    const char* v = std::getenv(name);
    return v && *v == '1';
}
static bool view_blocks_on() { static const bool on = env("GTA6RT_METAL_VIEW_BLOCKS"); return on; }
static bool table_dedup_on() { static const bool on = env("GTA6RT_METAL_TABLE_DEDUP"); return on; }

namespace leonida {
using ResourceId = std::uint64_t;
enum class ColorViewFormat : std::uint32_t { resource };
struct TargetView {
    ResourceId resource;
    std::uint32_t mip;
    std::uint32_t first_layer;
    std::uint32_t layer_count;
    ColorViewFormat format = ColorViewFormat::resource;
};
struct VertexBufferView {
    std::uint64_t va;
    std::uint32_t size;
    std::uint32_t stride;
};
struct DrawViews {
    std::array<TargetView, 8> render_targets{};
    std::array<VertexBufferView, 32> vertex_buffers{};
    std::uint32_t render_target_count = 8;
};
struct Draw {};
struct TransitionBarrier {
    ResourceId resource;
    std::uint32_t after;
};
struct TextureBarrier {
    ResourceId resource;
    std::uint32_t access_after;
};
using Command = std::variant<Draw, TransitionBarrier, TextureBarrier>;
enum class ReplayResult { success, unresolved_resource };
}
namespace d3d12_trace {
inline void record(const char*, const char*) {}
}
constexpr std::uint32_t D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE = 0x80;
constexpr std::uint32_t D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE = 0x40;
constexpr std::uint32_t D3D12_BARRIER_ACCESS_SHADER_RESOURCE = 0x8;

struct ViewState {
    std::array<leonida::TargetView, 8> render_targets_{};
    std::array<leonida::VertexBufferView, 32> vertex_buffers_{};
    UINT render_target_count_ = 0;
    std::shared_ptr<const leonida::DrawViews> draw_views_;
    bool draw_views_stale_ = true;
};
struct OldViews : ViewState {
@OLD_VIEWS@
};
struct NewViews : ViewState {
    struct ViewBlock {
        std::shared_ptr<leonida::DrawViews> block;
        std::uint64_t hash;
    };
    static constexpr std::size_t kViewPool = 256;
    std::vector<ViewBlock> view_pool_;
    std::unordered_map<std::uint64_t, std::uint32_t> view_index_;
    std::size_t view_cursor_ = 0;
@NEW_VIEWS@
};

struct CL {
    std::vector<leonida::Command> c;
    const std::vector<leonida::Command>& commands() const { return c; }
};
struct GL {
    CL list;
    bool all = false;
    const CL& commands() const { return list; }
    bool needs_all_sampled_views() const { return all; }
};
struct Context {
    std::function<bool(std::uint64_t)> fails;
    std::vector<std::uint64_t> calls;
    bool prepare_sample_table(std::uint64_t address, std::uint32_t) {
        calls.push_back(address);
        return !fails(address);
    }
};
struct Prep {
    Context context_;
    leonida::ReplayResult last_result_ = leonida::ReplayResult::success;
    void old_run(const std::vector<const GL*>& graphics) {
        const char* method = "x";
@OLD_PREP@
    }
    void new_run(const std::vector<const GL*>& graphics) {
        const char* method = "x";
@NEW_PREP@
    }
};

static bool same_views(const leonida::DrawViews& a, const leonida::DrawViews& b) {
    if (a.render_target_count != b.render_target_count) return false;
    for (int i = 0; i < 8; ++i) {
        const auto &x = a.render_targets[i], &y = b.render_targets[i];
        if (x.resource != y.resource || x.mip != y.mip || x.first_layer != y.first_layer || x.layer_count != y.layer_count)
            return false;
    }
    for (int i = 0; i < 32; ++i) {
        const auto &x = a.vertex_buffers[i], &y = b.vertex_buffers[i];
        if (x.va != y.va || x.size != y.size || x.stride != y.stride) return false;
    }
    return true;
}

template <class V>
static void change(V& v, std::mt19937_64& rng, std::uint64_t e) {
    if (e % 3 == 0) {
        v.render_target_count_ = UINT(1 + e % 3);
        v.render_targets_.fill({});
        for (UINT i = 0; i < v.render_target_count_; ++i) v.render_targets_[i] = {0x1000 + (e >> 8) % 5, 0, 0, 1};
    } else {
        const std::size_t slot = (e >> 4) % 4;
        v.vertex_buffers_[slot] = {0x40000 * ((e >> 12) % 9), std::uint32_t(256 << ((e >> 20) % 3)), 16};
    }
    v.draw_views_stale_ = true;
    (void)rng;
}

static bool views_history(std::uint64_t seed, std::uint64_t& allocs_old, std::uint64_t& allocs_new) {
    std::mt19937_64 rng(seed);
    OldViews o;
    NewViews n;
    std::vector<std::shared_ptr<const leonida::DrawViews>> ro, rn;
    for (int step = 0; step < 3000; ++step) {
        const auto k = rng() % 100;
        if (k < 30) {
            const std::uint64_t e = rng();
            change(o, rng, e);
            change(n, rng, e);
        } else if (k < 97) {
            const auto before = g_allocs.load();
            ro.push_back(o.draw_views());
            const auto mid = g_allocs.load();
            rn.push_back(n.draw_views());
            allocs_old += mid - before;
            allocs_new += g_allocs.load() - mid;
            if (!same_views(*ro.back(), *rn.back())) return false;
        } else {
            for (std::size_t i = 0; i < ro.size(); ++i)
                if (!same_views(*ro[i], *rn[i])) return false;
            ro.clear();
            rn.clear();
            o.draw_views_stale_ = n.draw_views_stale_ = true;
        }
    }
    for (std::size_t i = 0; i < ro.size(); ++i)
        if (!same_views(*ro[i], *rn[i])) return false;
    return true;
}

static bool prep_history(std::uint64_t seed, std::uint64_t& calls_old, std::uint64_t& calls_new) {
    std::mt19937_64 rng(seed);
    std::vector<GL> lists(1 + rng() % 4);
    for (auto& l : lists) {
        l.all = rng() % 3 == 0;
        for (int i = 0; i < 200; ++i) {
            const auto k = rng() % 10;
            const std::uint64_t r = 1 + rng() % 30;
            if (k < 4) l.list.c.push_back(leonida::TransitionBarrier{r, std::uint32_t(rng() % 2 ? 0x80 : 0x4)});
            else if (k < 7) l.list.c.push_back(leonida::TextureBarrier{r, std::uint32_t(rng() % 2 ? 0x8 : 0x2)});
            else l.list.c.push_back(leonida::Draw{});
        }
    }
    std::vector<const GL*> graphics;
    for (const auto& l : lists) graphics.push_back(&l);
    const std::uint64_t bad = rng() % 3 ? 0 : 1 + rng() % 30;
    const bool bad_all = rng() % 9 == 0;
    const auto fails = [bad, bad_all](std::uint64_t a) { return (bad && a == bad) || (bad_all && a == 0); };
    Prep o, n;
    o.context_.fails = n.context_.fails = fails;
    o.old_run(graphics);
    n.new_run(graphics);
    calls_old += o.context_.calls.size();
    calls_new += n.context_.calls.size();
    std::vector<std::uint64_t> first;
    std::unordered_set<std::uint64_t> seen;
    for (const auto a : o.context_.calls)
        if (seen.insert(a).second) first.push_back(a);
    return o.last_result_ == n.last_result_ && (table_dedup_on() ? first : o.context_.calls) == n.context_.calls;
}

static double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class V>
static double bench_views(std::uint64_t& allocs) {
    V v;
    std::mt19937_64 rng(4);
    std::vector<std::uint64_t> events;
    for (int i = 0; i < 4000; ++i) events.push_back(rng());
    std::vector<std::shared_ptr<const leonida::DrawViews>> recorded;
    recorded.reserve(4000);
    double best = 1e30;
    for (int frame = 0; frame < 20; ++frame) {
        const auto a0 = g_allocs.load();
        const double t0 = now_ns();
        for (int i = 0; i < 4000; ++i) {
            const std::uint64_t e = events[std::size_t(i)];
            v.vertex_buffers_[0] = {0x40000 * (e % 60), 4096, 16};
            v.draw_views_stale_ = true;
            recorded.push_back(v.draw_views());
        }
        recorded.clear();
        best = std::min(best, now_ns() - t0);
        if (frame == 19) allocs = g_allocs.load() - a0;
    }
    return best / 4000.0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::uint64_t ao = 0, an = 0;
        const double vo = bench_views<OldViews>(ao), vn = bench_views<NewViews>(an);
        std::printf("draw_views after a vertex-buffer change (60 distinct sets, 4000 draws a frame): upstream %.1f ns and "
                    "%llu allocations a frame, this build %.1f ns and %llu\n", vo, static_cast<unsigned long long>(ao), vn,
                    static_cast<unsigned long long>(an));
        std::vector<GL> lists(4);
        std::mt19937_64 rng(2);
        for (auto& l : lists)
            for (int i = 0; i < 3000; ++i)
                l.list.c.push_back(rng() % 2 ? leonida::Command(leonida::TransitionBarrier{1 + rng() % 200, 0x80})
                                             : leonida::Command(leonida::Draw{}));
        std::vector<const GL*> graphics;
        for (const auto& l : lists) graphics.push_back(&l);
        Prep o, n;
        o.context_.fails = n.context_.fails = [](std::uint64_t) { return false; };
        o.old_run(graphics);
        n.new_run(graphics);
        std::printf("sampled-resource prepares for 4 lists of 3000 commands: upstream %zu calls, this build %zu\n",
                    o.context_.calls.size(), n.context_.calls.size());
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 300;
    unsigned bad = 0;
    std::uint64_t ao = 0, an = 0, co = 0, cn = 0;
    for (unsigned h = 0; h < histories; ++h) {
        const bool v = views_history(h * 13 + 1, ao, an);
        const bool q = prep_history(h * 19 + 5, co, cn);
        if (!v || !q) ++bad;
        std::printf("history %u views %s prepares %s\n", h, v ? "same" : "DIFFERENT", q ? "same" : "DIFFERENT");
    }
    std::printf("totals: view allocations %llu -> %llu, prepares %llu -> %llu\n",
                static_cast<unsigned long long>(ao), static_cast<unsigned long long>(an),
                static_cast<unsigned long long>(co), static_cast<unsigned long long>(cn));
    return bad ? 1 : 0;
}
"""


def build(work):
    text = harness
    for k, v in pieces(source, sys.argv[1]).items():
        text = text.replace(k, v)
    cpp = os.path.join(work, "list_views.cpp")
    open(cpp, "w").write(text)
    exe = os.path.join(work, "list_views")
    cmd = ["nice", "-n", "10", "c++", "-arch", "x86_64", "-std=c++20", "-O2", "-w", cpp, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-6000:])
        raise SystemExit("build failed")
    return exe


def run(exe, args, on):
    e = dict(os.environ)
    for k in ("GTA6RT_METAL_VIEW_BLOCKS", "GTA6RT_METAL_TABLE_DEDUP"):
        e.pop(k, None)
        if on:
            e[k] = "1"
    r = subprocess.run([exe] + args, capture_output=True, text=True, env=e)
    return r.returncode, r.stdout


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        raise SystemExit(usage)
    with tempfile.TemporaryDirectory() as work:
        exe = build(work)
        if "--bench" in sys.argv:
            print(run(exe, ["--bench"], True)[1].strip())
            return 0
        ok = True
        for name, on in (("switches off", False), ("switches on", True)):
            code, out = run(exe, ["300"], on)
            lines = [x for x in out.split("\n") if x.startswith("history")]
            differ = sum("DIFFERENT" in x for x in lines)
            totals = [x for x in out.split("\n") if x.startswith("totals")]
            print("%s: %d histories, %d differing from upstream; %s" % (name, len(lines), differ,
                                                                         totals[0] if totals else "no totals"))
            ok = ok and code == 0 and differ == 0 and len(lines) == 300
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
