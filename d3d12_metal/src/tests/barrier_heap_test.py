import os
import re
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
src = os.path.normpath(os.path.join(here, ".."))
device = os.path.normpath(os.path.join(here, "..", "..", "shims", "d3d12_metal_device.cpp"))
replay = os.path.join(src, "metal_replay.cpp")

usage = "usage: barrier_heap_test.py <upstream d3d12_metal/shims/d3d12_metal_device.cpp> [--bench]"


def member(text, start):
    i = text.index(start)
    j = text.index("\n    }\n", i)
    return text[i:j + 7]


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def pieces(new_path, old_path):
    n = open(new_path).read()
    o = open(old_path).read()
    known = "    bool known_view_heap(std::uintptr_t addr) {"
    scan_start = "        VkDeviceSize end = 0;\n        bool sampler = false;\n        {"
    scan_end = "        auto& aliases = leonida::title_va_aliases();"
    return {
        "@NEW_SWITCH@": between(n, "    struct VisibleHeapSnapshot {", "    bool known_view_heap("),
        "@NEW_KNOWN@": member(n, known) + member(n, "    bool known_view_heap_in("),
        "@OLD_KNOWN@": member(o, known),
        "@NEW_SCAN@": between(n, scan_start, scan_end),
        "@OLD_SCAN@": between(o, scan_start, scan_end),
    }


def replay_sites():
    text = open(replay).read()
    bad = []
    body_of = {}
    current = None
    for line in text.split("\n"):
        m = re.match(r"    (?:static )?[\w:<>]+[\s&*]+(\w+)\(.*\)( const)? \{$", line)
        if m:
            current = m.group(1)
        if "out_.barrier(" in line:
            body_of.setdefault(current, 0)
            body_of[current] += 1
    allowed = {"note_check_args", "flush_check_copies", "dump_indirect_args"}
    for name in body_of:
        if name not in allowed:
            bad.append(name)
    order = text.index("if (alias_watch || !barrier_command(command)) barriers_batch_.flush();")
    visit = text.index("std::visit([this](const auto& c) { record(c); }, command);", order)
    final = text.index("barriers_batch_.flush();", visit)
    end_event = text.index("out_.end_event();", visit)
    if not final < end_event:
        bad.append("final flush after end_event")
    for name in ("out_.copy_plane(k);", "discard_texture(*b, discard_covers_all(*b, c.range), true);"):
        at = text.index(name)
        if text.rfind("barriers_batch_.flush();", 0, at) < text.rfind("\n    void ", 0, at):
            bad.append(name)
    return body_of, bad


harness = r"""
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <span>
#include <thread>
#include <vector>
#include "barrier_batch.h"

using UINT = unsigned;
using VkDeviceSize = std::uint64_t;
enum D3D12_DESCRIPTOR_HEAP_TYPE { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                                  D3D12_DESCRIPTOR_HEAP_TYPE_RTV };
constexpr UINT kDescriptorSize = 32;
constexpr std::uint32_t kViewScanLimit = 1024;
struct Arena {
    std::uint8_t* mapped = nullptr;
    VkDeviceSize size = 0;
};
struct ShaderVisibleHeap {
    VkDeviceSize end;
    D3D12_DESCRIPTOR_HEAP_TYPE type;
};
struct Lookup {
    bool found;
    VkDeviceSize end;
    bool sampler;
    bool operator==(const Lookup&) const = default;
};

struct OldState {
    Arena arena;
    std::mutex visible_heap_mutex;
    std::map<VkDeviceSize, ShaderVisibleHeap> visible_heaps;
    std::map<std::uintptr_t, std::uintptr_t> cpu_view_heaps;
@OLD_KNOWN@
    Lookup scan(std::uint64_t table_va, std::uint32_t descriptors) {
        Lookup r{false, 0, false};
        [&] {
@OLD_SCAN@
            r = {true, end, sampler};
        }();
        return r;
    }
};
struct NewState;
using DeviceState = NewState;
struct NewState {
    Arena arena;
    std::mutex visible_heap_mutex;
    std::map<VkDeviceSize, ShaderVisibleHeap> visible_heaps;
    std::map<std::uintptr_t, std::uintptr_t> cpu_view_heaps;
@NEW_SWITCH@
@NEW_KNOWN@
    Lookup scan(std::uint64_t table_va, std::uint32_t descriptors) {
        Lookup r{false, 0, false};
        [&] {
@NEW_SCAN@
            r = {true, end, sampler};
        }();
        return r;
    }
};
struct Fill {
    std::vector<std::uint8_t> arena = std::vector<std::uint8_t>(1 << 20);
    std::vector<std::uint8_t> host = std::vector<std::uint8_t>(1 << 18);
};

static void changed(OldState&) {}
static void changed(NewState& s) { s.visible_heaps_changed(); }

template <class S>
static void mutate(S& s, std::uint64_t r, Fill& f) {
    std::lock_guard lock(s.visible_heap_mutex);
    if (r % 2 && !s.visible_heaps.empty()) {
        auto it = s.visible_heaps.begin();
        std::advance(it, (r >> 8) % s.visible_heaps.size());
        s.visible_heaps.erase(it);
    } else if (r % 4 == 0 && !s.cpu_view_heaps.empty()) {
        auto it = s.cpu_view_heaps.begin();
        std::advance(it, (r >> 8) % s.cpu_view_heaps.size());
        s.cpu_view_heaps.erase(it);
    } else {
        const VkDeviceSize at = ((r >> 16) % (f.arena.size() / kDescriptorSize - 64)) * kDescriptorSize;
        s.visible_heaps[at] = {at + kDescriptorSize * (1 + (r >> 40) % 60), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV};
    }
    changed(s);
}

template <class S>
static void setup(S& s, Fill& f, std::mt19937_64& rng) {
    s.arena.mapped = f.arena.data();
    s.arena.size = f.arena.size();
    VkDeviceSize at = 0;
    while (at + 4096 < f.arena.size()) {
        at += (rng() % 8) * kDescriptorSize;
        const VkDeviceSize bytes = (1 + rng() % 200) * kDescriptorSize;
        if (at + bytes > f.arena.size()) break;
        if (rng() % 4) s.visible_heaps[at] = {at + bytes, rng() % 3 ? D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
                                                                    : D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER};
        at += bytes;
    }
    std::uintptr_t h = reinterpret_cast<std::uintptr_t>(f.host.data());
    const std::uintptr_t stop = h + f.host.size();
    while (h + 2048 < stop) {
        const std::uintptr_t bytes = (1 + rng() % 40) * kDescriptorSize;
        if (rng() % 3) s.cpu_view_heaps[h] = h + bytes;
        h += bytes + (rng() % 4) * 16;
    }
}

static std::atomic<std::uint64_t> g_sink{0};

static std::uintptr_t probe(Fill& f, std::mt19937_64& rng) {
    const auto k = rng() % 10;
    if (k < 5) return reinterpret_cast<std::uintptr_t>(f.arena.data()) + (rng() % (f.arena.size() / 16)) * 16;
    if (k < 9) return reinterpret_cast<std::uintptr_t>(f.host.data()) + (rng() % (f.host.size() / 16)) * 16;
    return rng();
}

static bool heap_history(std::uint64_t seed, std::uint64_t& known_hits) {
    std::mt19937_64 a(seed), b(seed), q(seed ^ 0x55);
    Fill f;
    OldState o;
    NewState n;
    setup(o, f, a);
    setup(n, f, b);
    for (int i = 0; i < 4000; ++i) {
        if (i % 97 == 0) {
            const std::uint64_t r = q();
            mutate(o, r, f);
            mutate(n, r, f);
        }
        const std::uintptr_t addr = probe(f, q);
        const bool ko = o.known_view_heap(addr), kn = n.known_view_heap(addr);
        if (ko != kn) return false;
        known_hits += ko;
        const std::uint64_t va = (q() % (f.arena.size() / 16)) * 16;
        const std::uint32_t count = std::uint32_t(1 + q() % 3000);
        if (!(o.scan(va, count) == n.scan(va, count))) return false;
    }
    return true;
}

struct Barrier {
    int id;
    bool fenced;
};
struct MockList {
    std::vector<std::vector<Barrier>> calls;
    std::vector<int> log;
    bool open = true;
    std::uint64_t encoder_ends = 0;
    void barrier(std::span<const Barrier> bs) {
        calls.emplace_back(bs.begin(), bs.end());
        bool fenced = false;
        for (const auto& b : bs) {
            log.push_back(b.id);
            fenced = fenced || b.fenced;
        }
        if (fenced && open) {
            ++encoder_ends;
            open = false;
        }
        log.push_back(-1);
    }
    void work(int id) {
        log.push_back(-1000 - id);
        open = true;
    }
};
static std::vector<int> normalized(const std::vector<int>& log) {
    std::vector<int> out;
    for (const int v : log)
        if (v != -1) out.push_back(v);
    return out;
}

static bool batch_history(std::uint64_t seed, std::uint64_t& calls_direct, std::uint64_t& calls_batched) {
    std::mt19937_64 rng(seed);
    MockList direct, batched;
    leonida::BarrierBatch<MockList, Barrier> d(direct, false), bb(batched, true);
    int next = 0;
    for (int i = 0; i < 3000; ++i) {
        if (rng() % 10 < 6) {
            const Barrier b{next++, rng() % 4 == 0};
            d.add(b);
            bb.add(b);
        } else {
            d.flush();
            bb.flush();
            const int w = int(rng() % 1000);
            direct.work(w);
            batched.work(w);
        }
    }
    d.flush();
    bb.flush();
    calls_direct += d.calls();
    calls_batched += bb.calls();
    return normalized(direct.log) == normalized(batched.log) && direct.encoder_ends == batched.encoder_ends &&
           bb.calls() + bb.merged() == d.calls();
}

static double now_ns() {
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct CmdList {
    std::vector<std::vector<Barrier>> commands;
    void barrier(std::span<const Barrier> bs) { commands.emplace_back(bs.begin(), bs.end()); }
};
static double bench_batch(bool on, std::uint64_t& calls) {
    double best = 1e30;
    for (int rep = 0; rep < 20; ++rep) {
        CmdList out;
        out.commands.reserve(4096);
        leonida::BarrierBatch<CmdList, Barrier> b(out, on);
        const double t0 = now_ns();
        for (int run = 0; run < 1000; ++run) {
            for (int i = 0; i < 6; ++i) b.add(Barrier{i, i == 0});
            b.flush();
        }
        best = std::min(best, (now_ns() - t0) / 6000.0);
        calls = b.calls();
    }
    return best;
}

template <class S>
static double bench_threads(int readers, std::uint64_t& reads) {
    Fill f;
    S s;
    std::mt19937_64 rng(11);
    setup(s, f, rng);
    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> total{0};
    std::vector<std::thread> threads;
    const double t0 = now_ns();
    for (int r = 0; r < readers; ++r)
        threads.emplace_back([&, r] {
            std::mt19937_64 q(100 + r);
            std::uint64_t local = 0, hits = 0;
            while (!stop.load(std::memory_order_relaxed)) {
                for (int i = 0; i < 256; ++i) hits += s.known_view_heap(probe(f, q));
                local += 256;
            }
            total.fetch_add(local);
            g_sink.fetch_add(hits);
        });
    threads.emplace_back([&] {
        std::uint64_t k = 0;
        while (!stop.load(std::memory_order_relaxed)) {
            {
                std::unique_lock lock(s.visible_heap_mutex);
                const VkDeviceSize at = (f.arena.size() - 64) & ~VkDeviceSize(31);
                if (k++ & 1) s.visible_heaps.erase(at);
                else s.visible_heaps[at] = {at + 32, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV};
                changed(s);
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(600));
    stop = true;
    for (auto& t : threads) t.join();
    const double secs = (now_ns() - t0) / 1e9;
    reads = total.load();
    return double(reads) / secs / 1e6;
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::uint64_t cd = 0, cb = 0;
        const double d = bench_batch(false, cd), b = bench_batch(true, cb);
        std::printf("barriers recorded into a command list (6 per run, one vector per call): direct %.1f ns a barrier "
                    "and %llu calls, batched %.1f ns and %llu calls\n", d, static_cast<unsigned long long>(cd), b,
                    static_cast<unsigned long long>(cb));
        for (const int readers : {1, 4}) {
            std::uint64_t ro = 0, rn = 0;
            const double o = bench_threads<OldState>(readers, ro);
            const double n = bench_threads<NewState>(readers, rn);
            std::printf("known_view_heap, %d reader thread%s and a writer every 200 us: upstream %.1f M lookups/s, this "
                        "build %.1f M lookups/s\n", readers, readers == 1 ? "" : "s", o, n);
        }
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 200;
    unsigned bad = 0;
    std::uint64_t hits = 0, cd = 0, cb = 0;
    for (unsigned h = 0; h < histories; ++h) {
        const bool heap = heap_history(h * 7 + 1, hits);
        const bool batch = batch_history(h * 11 + 2, cd, cb);
        if (!heap || !batch) ++bad;
        std::printf("history %u heap lookups %s barriers %s\n", h, heap ? "same" : "DIFFERENT", batch ? "same" : "DIFFERENT");
    }
    std::printf("totals: known heap hits %llu, backend barrier calls %llu -> %llu\n", static_cast<unsigned long long>(hits),
                static_cast<unsigned long long>(cd), static_cast<unsigned long long>(cb));
    return bad ? 1 : 0;
}
"""


def build(work):
    text = harness
    for k, v in pieces(device, sys.argv[1]).items():
        text = text.replace(k, v)
    cpp = os.path.join(work, "barrier_heap.cpp")
    open(cpp, "w").write(text)
    exe = os.path.join(work, "barrier_heap")
    cmd = ["nice", "-n", "10", "c++", "-arch", "x86_64", "-std=c++20", "-O2", "-w", "-I", src, cpp, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-6000:])
        raise SystemExit("build failed")
    return exe


def run(exe, args, on):
    e = dict(os.environ)
    for k in ("GTA6RT_METAL_HEAP_SNAPSHOT", "GTA6RT_METAL_BARRIER_BATCH"):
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
            code, out = run(exe, ["200"], on)
            lines = [x for x in out.split("\n") if x.startswith("history")]
            differ = sum("DIFFERENT" in x for x in lines)
            totals = [x for x in out.split("\n") if x.startswith("totals")]
            print("%s: %d histories, %d differing from upstream; %s" % (name, len(lines), differ,
                                                                         totals[0] if totals else "no totals"))
            ok = ok and code == 0 and differ == 0 and len(lines) == 200
        sites, bad = replay_sites()
        print("direct out_.barrier sites in metal_replay.cpp: %s; flush-order problems: %s" % (
            ", ".join("%s x%d" % (k, v) for k, v in sorted(sites.items())), ", ".join(bad) or "none"))
        ok = ok and not bad
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
