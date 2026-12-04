import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
source = os.path.normpath(os.path.join(here, "..", "..", "shims", "d3d12_com.cpp"))

usage = "usage: list_record_test.py <upstream d3d12_metal/shims/d3d12_com.cpp> [--bench]"


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def member(text, start):
    i = text.index(start)
    j = text.index("\n    }\n", i)
    return text[i:j + 7]


def function(text, start):
    i = text.index(start)
    j = text.index("\n}\n", i)
    return text[i:j + 3]


def pieces(new_path, old_path):
    n = open(new_path).read()
    o = open(old_path).read()
    return {
        "@NEW_SEEN@": between(n, "class SeenLiterals {", "}  // namespace\n\nvoid stub"),
        "@NEW_NOTE@": function(n, "void note_once(const char* what) {"),
        "@OLD_NOTE@": function(o, "void note_once(const char* what) {"),
        "@NEW_REMEMBER@": between(n, "    void remember_table(uint64_t base, uint32_t slots) {",
                                  "    void note_direct_heap_indexing("),
        "@OLD_REMEMBER@": member(o, "    void remember_table(uint64_t base, uint32_t slots) {"),
        "@NEW_HOLD@": between(n, "    void hold(IUnknown* object) {", "    void set_pipeline("),
        "@OLD_HOLD@": between(o, "    void hold(IUnknown* object) {", "    void set_pipeline("),
        "@NEW_MERGE@": between(n, "    static std::vector<std::pair<std::uint64_t, std::uint32_t>> submission_tables(",
                               "    static leonida::MetalQueue::PinFn fence_pin("),
        "@OLD_MERGE@": between(o, "            std::map<std::uint64_t, std::uint32_t> tables;\n",
                               "            if (!tables.empty()) {"),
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
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#undef stderr
#define stderr stdout

static bool env(const char* name) {
    const char* v = std::getenv(name);
    return v && *v == '1';
}
static bool note_fast_on() { static const bool on = env("GTA6RT_METAL_NOTE_FAST"); return on; }
static bool table_dedup_on() { static const bool on = env("GTA6RT_METAL_TABLE_DEDUP"); return on; }
static bool hold_index_on() { static const bool on = env("GTA6RT_METAL_HOLD_INDEX"); return on; }

struct IUnknown {
    long refs = 1;
    unsigned long AddRef() { return ++refs; }
    unsigned long Release() { return --refs; }
};

namespace fresh {
@NEW_SEEN@
@NEW_NOTE@
}

namespace upstream {
@OLD_NOTE@
}

struct OldList {
    std::vector<IUnknown*> held_;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> tables_;
    const std::vector<std::pair<std::uint64_t, std::uint32_t>>& tables() const { return tables_; }
    void reset() {
        tables_.clear();
        release_held();
    }
@OLD_REMEMBER@
@OLD_HOLD@
};

struct NewList {
    std::vector<IUnknown*> held_;
    std::unordered_set<IUnknown*> held_index_;
    std::vector<std::pair<std::uint64_t, std::uint32_t>> tables_;
    std::unordered_map<std::uint64_t, std::uint32_t> table_index_;
    const std::vector<std::pair<std::uint64_t, std::uint32_t>>& tables() const { return tables_; }
    void reset() {
        tables_.clear();
        table_index_.clear();
        release_held();
    }
@NEW_REMEMBER@
@NEW_HOLD@
};

using GraphicsCommandList = NewList;
struct Queue {
@NEW_MERGE@
};

static std::vector<std::pair<std::uint64_t, std::uint32_t>> old_merge(const std::vector<const OldList*>& graphics) {
    using GraphicsCommandList = OldList;
@OLD_MERGE@
    return {tables.begin(), tables.end()};
}

static const char* const kNotes[] = {
    "draw/dispatch uses CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED with no CBV/SRV/UAV heap bound",
    "CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED heap base tracked on list",
    "SAMPLER_HEAP_DIRECTLY_INDEXED heap base tracked on list",
    "graphics direct heaps: not supplied, the explicit arguments fill s8..s31",
    "mesh direct heaps: no SGPR left in the mesh window (s16..s31) for the resource heap",
};

struct World {
    std::mt19937_64 rng;
    std::vector<IUnknown> old_objects, new_objects;
    OldList old_lists[3];
    NewList new_lists[3];
    std::vector<std::uint64_t> vas;
    std::uint64_t digest = 1469598103934665603ull;
    explicit World(std::uint64_t seed) : rng(seed), old_objects(400), new_objects(400) {
        for (int i = 0; i < 96; ++i) vas.push_back(0x10000000ull + (rng() % 4096) * 32);
    }
    std::uint64_t pick(std::uint64_t n) { return rng() % n; }
    void mix(std::uint64_t v) {
        digest ^= v;
        digest *= 1099511628211ull;
    }
    bool step() {
        const auto e = pick(100);
        const unsigned l = unsigned(pick(3));
        if (e < 45) {
            const std::uint64_t va = pick(4) ? vas[pick(12)] : vas[pick(vas.size())];
            const std::uint32_t slots = std::uint32_t(1 + pick(64));
            old_lists[l].remember_table(va, slots);
            new_lists[l].remember_table(va, slots);
        } else if (e < 80) {
            const std::size_t o = pick(5) ? pick(24) : pick(old_objects.size());
            old_lists[l].hold(&old_objects[o]);
            new_lists[l].hold(&new_objects[o]);
            if (!pick(9)) {
                old_lists[l].hold(nullptr);
                new_lists[l].hold(nullptr);
            }
        } else if (e < 83) {
            old_lists[l].reset();
            new_lists[l].reset();
        } else {
            std::vector<const OldList*> o;
            std::vector<const NewList*> n;
            for (unsigned i = 0; i < 3; ++i)
                if (pick(3)) {
                    o.push_back(&old_lists[i]);
                    n.push_back(&new_lists[i]);
                }
            const auto a = old_merge(o);
            const auto b = Queue::submission_tables(n);
            if (a != b) return false;
            for (const auto& [va, slots] : a) {
                mix(va);
                mix(slots);
            }
            for (unsigned i = 0; i < 3; ++i) {
                if (old_lists[i].held_.size() != new_lists[i].held_.size()) return false;
                for (std::size_t k = 0; k < old_lists[i].held_.size(); ++k)
                    if (old_lists[i].held_[k] - old_objects.data() != new_lists[i].held_[k] - new_objects.data())
                        return false;
            }
            for (std::size_t k = 0; k < old_objects.size(); ++k)
                if (old_objects[k].refs != new_objects[k].refs) return false;
            mix(a.size());
        }
        return true;
    }
};

static double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <class List, class Merge>
static double bench_frame(Merge&& merge, std::vector<IUnknown>& objects) {
    std::mt19937_64 rng(5);
    std::vector<std::uint64_t> vas;
    for (int i = 0; i < 300; ++i) vas.push_back(0x10000000ull + std::uint64_t(i) * 4096);
    std::vector<std::pair<std::uint64_t, std::uint32_t>> binds;
    std::vector<std::size_t> holds;
    for (int i = 0; i < 6000; ++i) binds.push_back({vas[rng() % vas.size()], std::uint32_t(1 + rng() % 32)});
    for (int i = 0; i < 2500; ++i) holds.push_back(rng() % 450);
    double best = 1e30;
    for (int rep = 0; rep < 7; ++rep) {
        List lists[2];
        const double t0 = now_ns();
        for (std::size_t i = 0; i < binds.size(); ++i) lists[i & 1].remember_table(binds[i].first, binds[i].second);
        for (std::size_t i = 0; i < holds.size(); ++i) lists[i & 1].hold(&objects[holds[i]]);
        std::vector<const List*> v{&lists[0], &lists[1]};
        volatile std::size_t sink = merge(v).size();
        (void)sink;
        best = std::min(best, now_ns() - t0);
        lists[0].reset();
        lists[1].reset();
    }
    return best / 1000.0;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::vector<IUnknown> objects(450);
        const double old_us = bench_frame<OldList>([](const std::vector<const OldList*>& v) { return old_merge(v); }, objects);
        const double new_us = bench_frame<NewList>([](const std::vector<const NewList*>& v) { return Queue::submission_tables(v); },
                                                   objects);
        std::printf("frame of 6000 table binds over 300 tables + 2500 holds over 450 objects + merge: upstream %.1f us, "
                    "this build %.1f us\n", old_us, new_us);
        const int n = 2000000;
        double t0 = now_ns();
        for (int i = 0; i < n; ++i) upstream::note_once(kNotes[i & 3]);
        const double old_ns = (now_ns() - t0) / n;
        t0 = now_ns();
        for (int i = 0; i < n; ++i) fresh::note_once(kNotes[i & 3]);
        const double new_ns = (now_ns() - t0) / n;
        std::printf("note_once on a repeated literal: upstream %.1f ns, this build %.1f ns\n", old_ns, new_ns);
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--notes") == 0) {
        const bool fast = argc > 2 && std::strcmp(argv[2], "new") == 0;
        std::mt19937_64 rng(11);
        std::vector<std::string> copies;
        for (int i = 0; i < 5; ++i) copies.push_back(kNotes[i]);
        for (int i = 0; i < 20000; ++i) {
            const auto k = rng() % 10;
            const char* what = k < 5 ? kNotes[k] : copies[k - 5].c_str();
            if (fast) fresh::note_once(what);
            else upstream::note_once(what);
            static char reused[64];
            std::snprintf(reused, sizeof reused, "dynamic text %d", int(rng() % 7));
            if (fast) fresh::note_once(reused);
            else upstream::note_once(reused);
            if (rng() % 997 == 0) std::printf("mark %d\n", i);
        }
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 400;
    unsigned bad = 0;
    for (unsigned h = 0; h < histories; ++h) {
        World w(h * 7919 + 3);
        bool ok = true;
        for (int s = 0; s < 1500 && ok; ++s) ok = w.step();
        if (!ok) ++bad;
        std::printf("history %u %s %016llx\n", h, ok ? "same" : "DIFFERENT", static_cast<unsigned long long>(w.digest));
    }
    return bad ? 1 : 0;
}
"""


def build(work):
    text = harness
    for k, v in pieces(source, sys.argv[1]).items():
        text = text.replace(k, v)
    cpp = os.path.join(work, "list_record.cpp")
    open(cpp, "w").write(text)
    exe = os.path.join(work, "list_record")
    cmd = ["nice", "-n", "20", "c++", "-arch", "x86_64", "-std=c++20", "-O2", "-w", cpp, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-6000:])
        raise SystemExit("build failed")
    return exe


def run(exe, args, **switches):
    e = dict(os.environ)
    for k in ("GTA6RT_METAL_NOTE_FAST", "GTA6RT_METAL_TABLE_DEDUP", "GTA6RT_METAL_HOLD_INDEX"):
        e.pop(k, None)
    e.update(switches)
    r = subprocess.run([exe] + args, capture_output=True, text=True, env=e)
    return r.returncode, r.stdout


def main():
    if len(sys.argv) < 2 or sys.argv[1].startswith("-"):
        raise SystemExit(usage)
    with tempfile.TemporaryDirectory() as work:
        exe = build(work)
        on = {"GTA6RT_METAL_NOTE_FAST": "1", "GTA6RT_METAL_TABLE_DEDUP": "1", "GTA6RT_METAL_HOLD_INDEX": "1"}
        if "--bench" in sys.argv:
            print(run(exe, ["--bench"], **on)[1].strip())
            return 0
        ok = True
        for name, switches in (("switches off", {}), ("switches on", on)):
            code, out = run(exe, ["400"], **switches)
            lines = [x for x in out.split("\n") if x.startswith("history")]
            differ = sum("DIFFERENT" in x for x in lines)
            print("%s: %d histories, %d differing from upstream" % (name, len(lines), differ))
            ok = ok and code == 0 and differ == 0 and len(lines) == 400
        old = run(exe, ["--notes", "old"])[1]
        new = run(exe, ["--notes", "new"], GTA6RT_METAL_NOTE_FAST="1")[1]
        print("note_once output: upstream %d lines, this build %d lines, %s" %
              (old.count("\n"), new.count("\n"), "same" if old == new else "DIFFERENT"))
        ok = ok and old == new and old.count("[rt] d3d12:") == 12
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
