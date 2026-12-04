import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
source = os.path.normpath(os.path.join(here, "..", "..", "shims", "d3d12_metal_device.cpp"))

usage = "usage: descriptor_path_test.py <upstream d3d12_metal/shims/d3d12_metal_device.cpp> [--bench]"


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
    copy = "    void STDMETHODCALLTYPE CopyDescriptors("
    return {
        "@NEW_RANGES@": between(n, "class ConsoleHeapRanges {", "ConsoleHeapRanges& console_heap_ranges() {"),
        "@OLD_RANGES@": between(o, "class ConsoleHeapRanges {", "ConsoleHeapRanges& console_heap_ranges() {"),
        "@NEW_COPY@": member(n, copy).replace(") override {", ") {") +
        between(n, "    static bool descriptor_copy_fast() {", "    void STDMETHODCALLTYPE CopyDescriptorsSimple("),
        "@OLD_COPY@": member(o, copy).replace(") override {", ") {"),
    }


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
#include <thread>
#include <unordered_map>
#include <vector>

#define STDMETHODCALLTYPE
using UINT = unsigned;
using SIZE_T = std::uintptr_t;
struct D3D12_CPU_DESCRIPTOR_HANDLE {
    SIZE_T ptr;
};
enum D3D12_DESCRIPTOR_HEAP_TYPE { D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV };
constexpr std::size_t kDescriptorSize = 32;

namespace fresh {
@NEW_RANGES@
}
namespace upstream {
@OLD_RANGES@
}

struct State {
    bool gpu_debug = true;
    std::unordered_map<std::uint64_t, std::pair<std::uint64_t, std::uint64_t>> unbacked_slots;
    struct Probe {
        SIZE_T console_va;
        std::size_t slots;
        std::vector<std::uint64_t> api;
        std::uint64_t api_writes = 0;
    };
    std::vector<Probe> probes;
    std::uint64_t probe_calls = 0;
    bool probes_live() const { return !probes.empty(); }
    void note_copied_slots(std::uint64_t destination, std::uint64_t source, std::uint64_t count) {
        if (!gpu_debug) return;
        for (std::uint64_t i = 0; i < count; ++i) {
            const auto it = unbacked_slots.find(source + i * kDescriptorSize);
            if (it != unbacked_slots.end()) {
                const auto value = it->second;
                unbacked_slots[destination + i * kDescriptorSize] = value;
            } else {
                unbacked_slots.erase(destination + i * kDescriptorSize);
            }
        }
    }
    static std::uint64_t hash(const std::uint8_t* p) {
        std::uint64_t h = 1469598103934665603ull;
        for (unsigned i = 0; i < kDescriptorSize; ++i) h = (h ^ p[i]) * 1099511628211ull;
        return h ? h : 1;
    }
    void probe_api(SIZE_T ptr, UINT count, const char* = "CopyDescriptors") {
        if (!ptr || !count) return;
        ++probe_calls;
        for (auto& p : probes) {
            if (ptr < p.console_va || ptr >= p.console_va + p.slots * kDescriptorSize) continue;
            const std::size_t first = std::size_t((ptr - p.console_va) / kDescriptorSize);
            for (std::size_t i = first; i < first + count && i < p.slots; ++i) {
                p.api[i] = hash(reinterpret_cast<const std::uint8_t*>(p.console_va + i * kDescriptorSize));
                ++p.api_writes;
            }
        }
    }
};

struct OldDevice {
    State state_;
@OLD_COPY@
};
struct NewDevice {
    State state_;
@NEW_COPY@
};

constexpr std::size_t kSlots = 2048;

struct World {
    std::mt19937_64 rng;
    std::vector<std::uint8_t> old_mem, new_mem;
    OldDevice old_dev;
    NewDevice new_dev;
    explicit World(std::uint64_t seed, bool probes) : rng(seed), old_mem(kSlots * 32), new_mem(kSlots * 32) {
        for (std::size_t i = 0; i < old_mem.size(); ++i) old_mem[i] = new_mem[i] = std::uint8_t(rng());
        for (int i = 0; i < 300; ++i) {
            const std::uint64_t slot = rng() % kSlots, target = rng();
            old_dev.state_.unbacked_slots[SIZE_T(old_mem.data()) + slot * 32] = {target, slot};
            new_dev.state_.unbacked_slots[SIZE_T(new_mem.data()) + slot * 32] = {target, slot};
        }
        if (probes)
            for (int k = 0; k < 3; ++k) {
                const std::size_t first = rng() % (kSlots - 300), n = 32 + rng() % 256;
                State::Probe p{0, n, std::vector<std::uint64_t>(n, 0), 0};
                old_dev.state_.probes.push_back(p);
                new_dev.state_.probes.push_back(p);
                old_dev.state_.probes.back().console_va = SIZE_T(old_mem.data()) + first * 32;
                new_dev.state_.probes.back().console_va = SIZE_T(new_mem.data()) + first * 32;
            }
    }
    std::uint64_t pick(std::uint64_t n) { return rng() % n; }
    bool step() {
        const UINT dn = UINT(1 + pick(6)), sn = UINT(1 + pick(6));
        const bool dsizes = pick(4), ssizes = pick(4);
        std::vector<std::size_t> dslot(dn), sslot(sn);
        std::vector<UINT> dsz(dn), ssz(sn);
        std::vector<bool> dnull(dn), snull(sn);
        std::size_t base = pick(kSlots - 128);
        for (UINT i = 0; i < dn; ++i) {
            dsz[i] = UINT(pick(9));
            dslot[i] = pick(3) ? base + pick(64) : pick(kSlots - 16);
            dnull[i] = !pick(12);
        }
        for (UINT i = 0; i < sn; ++i) {
            ssz[i] = UINT(pick(9));
            sslot[i] = pick(2) ? base + pick(64) : pick(kSlots - 16);
            snull[i] = !pick(12);
        }
        const auto run = [&](auto& dev, std::vector<std::uint8_t>& mem) {
            std::vector<D3D12_CPU_DESCRIPTOR_HANDLE> d(dn), s(sn);
            for (UINT i = 0; i < dn; ++i) d[i].ptr = dnull[i] ? 0 : SIZE_T(mem.data()) + dslot[i] * 32;
            for (UINT i = 0; i < sn; ++i) s[i].ptr = snull[i] ? 0 : SIZE_T(mem.data()) + sslot[i] * 32;
            dev.CopyDescriptors(dn, d.data(), dsizes ? dsz.data() : nullptr, sn, s.data(), ssizes ? ssz.data() : nullptr,
                                D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        };
        run(old_dev, old_mem);
        run(new_dev, new_mem);
        if (old_mem != new_mem) return false;
        if (old_dev.state_.unbacked_slots.size() != new_dev.state_.unbacked_slots.size()) return false;
        for (const auto& [k, v] : old_dev.state_.unbacked_slots) {
            const auto it = new_dev.state_.unbacked_slots.find(k - SIZE_T(old_mem.data()) + SIZE_T(new_mem.data()));
            if (it == new_dev.state_.unbacked_slots.end() || it->second != v) return false;
        }
        for (std::size_t p = 0; p < old_dev.state_.probes.size(); ++p)
            if (old_dev.state_.probes[p].api != new_dev.state_.probes[p].api ||
                old_dev.state_.probes[p].api_writes != new_dev.state_.probes[p].api_writes)
                return false;
        return true;
    }
};

template <class Ranges>
static std::uint64_t range_history(std::uint64_t seed, std::vector<std::uint64_t>& out) {
    std::mt19937_64 rng(seed);
    Ranges r;
    std::vector<std::uint64_t> bases;
    for (int i = 0; i < 6; ++i) bases.push_back(0x20000000ull + std::uint64_t(rng() % 64) * 0x100000);
    for (int s = 0; s < 3000; ++s) {
        const auto e = rng() % 100;
        if (e < 6) {
            r.add(bases[rng() % bases.size()], 0x1000 * (1 + rng() % 512), 0x10000000ull + (rng() % 4096) * 0x1000);
        } else if (e < 9) {
            r.remove(bases[rng() % bases.size()]);
        } else {
            const std::uint64_t va = bases[rng() % bases.size()] + (rng() % 0x300000) - 0x1000;
            out.push_back(r.shader_va(va));
        }
    }
    return out.size();
}

template <class Ranges>
static double bench_ranges() {
    Ranges r;
    r.add(0x20000000ull, 0x8000000, 0x10000000ull);
    r.add(0x40000000ull, 0x100000, 0x30000000ull);
    r.add(0x50000000ull, 0x400000, 0x31000000ull);
    const int n = 3000000;
    std::uint64_t sink = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n; ++i) sink += r.shader_va(0x20000000ull + std::uint64_t(i & 0xffff) * 32);
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / n;
    if (sink == 42) std::printf("!");
    return ns;
}

template <class Device>
static double bench_copy() {
    std::vector<std::uint8_t> mem(kSlots * 32, 1);
    Device dev;
    dev.state_.gpu_debug = false;
    D3D12_CPU_DESCRIPTOR_HANDLE d[4], s[4];
    UINT sizes[4] = {64, 128, 32, 256};
    for (int i = 0; i < 4; ++i) {
        d[i].ptr = SIZE_T(mem.data()) + std::size_t(i) * 300 * 32;
        s[i].ptr = SIZE_T(mem.data()) + (1200 + std::size_t(i) * 200) * 32;
    }
    const int reps = 20000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) dev.CopyDescriptors(4, d, sizes, 4, s, sizes, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / (reps * 480.0);
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        std::printf("shader_va per call: upstream %.1f ns, this build %.1f ns\n", bench_ranges<upstream::ConsoleHeapRanges>(),
                    bench_ranges<fresh::ConsoleHeapRanges>());
        std::printf("CopyDescriptors per descriptor (runs of 32-256, no probes, the probe lock counted as zero): upstream "
                    "%.2f ns, this build %.2f ns\n", bench_copy<OldDevice>(), bench_copy<NewDevice>());
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 300;
    unsigned bad = 0, compared = 0;
    for (unsigned h = 0; h < histories; ++h) {
        World w(h * 104729 + 1, h & 1);
        bool ok = true;
        for (int s = 0; s < 400 && ok; ++s) ok = w.step();
        std::vector<std::uint64_t> a, b;
        range_history<upstream::ConsoleHeapRanges>(h + 17, a);
        range_history<fresh::ConsoleHeapRanges>(h + 17, b);
        compared += unsigned(a.size());
        const bool same_ranges = a == b;
        if (!ok || !same_ranges) ++bad;
        std::printf("history %u copies %s ranges %s\n", h, ok ? "same" : "DIFFERENT", same_ranges ? "same" : "DIFFERENT");
    }
    {
        fresh::ConsoleHeapRanges r;
        r.add(0x20000000ull, 0x100000, 0x10000000ull);
        std::atomic<bool> stop{false};
        std::atomic<std::uint64_t> wrong{0};
        std::thread writer([&] {
            for (int i = 0; i < 2000; ++i) {
                r.add(0x40000000ull, 0x1000, 0x30000000ull + std::uint64_t(i) * 0x1000);
                r.remove(0x40000000ull);
            }
            stop = true;
        });
        std::vector<std::thread> readers;
        for (int t = 0; t < 3; ++t)
            readers.emplace_back([&] {
                while (!stop) {
                    if (r.shader_va(0x20000010ull) != 0x10000010ull) ++wrong;
                    const std::uint64_t v = r.shader_va(0x40000010ull);
                    if (v != 0x40000010ull && (v < 0x30000000ull || v >= 0x30000000ull + 2000ull * 0x1000)) ++wrong;
                }
            });
        writer.join();
        for (auto& t : readers) t.join();
        if (wrong) ++bad;
        std::printf("threads: %llu wrong answers\n", static_cast<unsigned long long>(wrong.load()));
    }
    std::printf("range queries compared %u\n", compared);
    return bad ? 1 : 0;
}
"""


def build(work):
    text = harness
    for k, v in pieces(source, sys.argv[1]).items():
        text = text.replace(k, v)
    cpp = os.path.join(work, "descriptor_path.cpp")
    open(cpp, "w").write(text)
    exe = os.path.join(work, "descriptor_path")
    cmd = ["nice", "-n", "20", "c++", "-arch", "x86_64", "-std=c++20", "-O2", "-w", cpp, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-6000:])
        raise SystemExit("build failed")
    return exe


def run(exe, args, on):
    e = dict(os.environ)
    for k in ("GTA6RT_METAL_HEAP_RANGE_CACHE", "GTA6RT_METAL_DESCRIPTOR_COPY_FAST"):
        e.pop(k, None)
        if on:
            e[k] = "1"
    r = subprocess.run(exe if isinstance(exe, list) else [exe] + args, capture_output=True, text=True, env=e)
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
            extra = [x for x in out.split("\n") if x.startswith(("threads", "range queries"))]
            print("%s: %d histories, %d differing from upstream; %s" % (name, len(lines), differ, "; ".join(extra)))
            ok = ok and code == 0 and differ == 0 and len(lines) == 300
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
