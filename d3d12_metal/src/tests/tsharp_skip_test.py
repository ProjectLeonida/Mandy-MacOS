import json
import os
import re
import shlex
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
root = os.path.normpath(os.path.join(here, "..", "..", ".."))
source = os.path.join(root, "d3d12_metal", "shims", "d3d12_metal_device.cpp")


def between(text, start, end):
    i = text.index(start)
    j = text.index(end, i)
    return text[i:j]


def function(text, start):
    i = text.index(start)
    j = text.index("\n}\n", i)
    return text[i:j + 3]


def pieces(path):
    s = open(path).read()
    notes = between(s, "bool texture_census_on() {", "void install_capture_hooks(DeviceState& device) {")
    bind = function(s, "TitleImage bind_title_image(DeviceState& device, const leonida::gfx10::ImageWords& words, "
                       "const char** why) {")
    tracker = between(s, "struct UnboundTsharpTracker {", "UnboundTsharpTracker& unbound_tsharp_tracker() {")
    fix = between(s, "    bool fix_console_slot(ConsoleHeap& heap, std::size_t slot) {", "\n    }\n")
    block = between(fix, "            leonida::gfx10::ImageWords words;\n", "        if (empty) {")
    return notes, bind, tracker, block


harness = r"""
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>
#include "gfx10_descriptors.h"
#include "title_page_watch.h"
#include "title_gpu_placements.h"
#include "tsharp_wait.h"
#include "tsharp_rules.h"

using rt::d3d12::TitleGpuPlacements;
namespace tsharp_rules = rt::d3d12::tsharp_rules;
namespace leonida {
using ResourceId = std::uintptr_t;
}
enum class TitleImage { known, bound, unknown, refused, not_tsharp };
struct UnboundTsharpReasonStats {
    std::size_t distinct_slots = 0;
    std::uint64_t total_refusals = 0;
};
struct UnboundTsharpStats {
    std::map<std::string, UnboundTsharpReasonStats> by_reason;
    std::size_t total_distinct_slots = 0;
    std::uint64_t total_refusals = 0;
};
@TRACKER@
UnboundTsharpTracker& unbound_tsharp_tracker() {
    static UnboundTsharpTracker t;
    return t;
}

struct Resource {
    struct PendingView {
        leonida::gfx10::ImageWords words{};
        leonida::gfx10::Image image{};
        bool simple = false;
        VkFormat view_format{};
        VkImageAspectFlags aspects{};
        bool storage = false, allow_cast = false;
        VkFormat uint_backed{};
    };
    D3D12_RESOURCE_DESC d{};
    std::uint64_t address = 0;
    bool image = true, viewable = true, deferrable = false;
    mutable std::uint64_t notes = 0;
    const D3D12_RESOURCE_DESC& desc() const { return d; }
    std::uint64_t image_address() const { return address; }
    void note_tsharp_base(std::uint32_t) const { ++notes; }
    const void* descriptor_image() const { return image ? this : nullptr; }
    bool deferrable_sample() const { return deferrable; }
    bool defer_view(const PendingView&) const { return deferrable; }
    void note_shader_view() const { ++notes; }
    const void* title_address() const { return reinterpret_cast<const void*>(std::uintptr_t(address)); }
    VkFormat format() const { return VK_FORMAT_R8G8B8A8_UNORM; }
    VkImageAspectFlags aspects() const { return VK_IMAGE_ASPECT_COLOR_BIT; }
    bool has_view_format_list() const { return false; }
    VkFormat uint_backed() const { return VK_FORMAT_UNDEFINED; }
    std::uint32_t mip_base() const { return 0; }
    bool sparse_image() const { return false; }
    std::uintptr_t id() const { return std::uintptr_t(this); }
    bool lists_castable_format(DXGI_FORMAT) const { return false; }
};

struct DeviceState;
TitleImage bind_title_image(DeviceState& device, const leonida::gfx10::ImageWords& words, const char** why = nullptr);
#ifdef NEW_CODE
bool decode_title_tsharp(const leonida::gfx10::ImageWords& words, leonida::gfx10::Image& image, bool count = true);
#else
bool decode_title_tsharp(const leonida::gfx10::ImageWords& words, leonida::gfx10::Image& image);
#endif
bool tsharp_miss_settled(std::uint64_t address, const leonida::gfx10::ImageWords& words);
bool tsharp_skip_on();

struct ConsoleHeap {
    std::uint64_t console_va = 0x10000;
    std::uint64_t images[5] = {};
    std::map<std::string, std::uint64_t> refused_reasons;
    leonida::TsharpWait tsharp_wait;
    std::uint64_t tsharp_skips = 0;
};

struct DeviceState {
    static constexpr std::size_t kDescriptorSize = 32;
    std::mutex descriptor_mutex;
    int bindless_set = 1;
    int* bindless = &bindless_set;
    std::map<leonida::gfx10::ImageWords, int> image_entries;
    std::map<std::uint64_t, const void*> images_by_address;
    TitleGpuPlacements<Resource> gpu_placements;
    std::multimap<std::uint64_t, Resource*> twin_images;
    leonida::TsharpGens tsharp_gens;
    std::uint64_t fixes = 0;

    template <class T>
    bool bind_image_locked(const leonida::gfx10::ImageWords& words, const leonida::gfx10::Image&, T texture, VkFormat,
                           VkImageAspectFlags, bool, bool = false, VkFormat = VK_FORMAT_UNDEFINED) {
        const Resource* r = static_cast<const Resource*>(texture);
        if (!r->viewable) return false;
        if (image_entries.emplace(words, 1).second) tsharp_gens.bump_words(words.data());
        return true;
    }
    void note_refused_tsharp(ConsoleHeap& heap, std::size_t offset, const leonida::gfx10::ImageWords& words,
                             const char* why) {
        unbound_tsharp_tracker().note(heap.console_va, offset, words, why);
    }
    void note_retired_miss(std::uint64_t) {}
    bool fix(ConsoleHeap& heap, std::size_t slot, std::uint32_t* w) {
        ++fixes;
        bool settled = true;
        {
@BLOCK@
        return settled;
    }
};

@NOTES@
@BIND@
#ifndef NEW_CODE
bool tsharp_miss_settled(std::uint64_t, const leonida::gfx10::ImageWords&) { return false; }
bool tsharp_skip_on() { return false; }
#endif

namespace g = leonida::gfx10;

struct World {
    std::mt19937_64 rng;
    DeviceState dev;
    ConsoleHeap heap;
    std::vector<std::unique_ptr<Resource>> owned;
    std::vector<std::uint64_t> addresses;
    std::vector<g::ImageWords> tsharps;
    std::vector<std::array<std::uint32_t, 8>> slots;
    std::uint64_t digest = 1469598103934665603ull;
    unsigned views = 0;

    explicit World(std::uint64_t seed) : rng(seed) {}
    void mix(std::uint64_t v) {
        digest ^= v;
        digest *= 1099511628211ull;
    }
    std::uint64_t pick(std::uint64_t n) { return rng() % n; }

    Resource* make(std::uint64_t address, const g::Image& im) {
        auto r = std::make_unique<Resource>();
        r->address = address;
        r->d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        r->d.Width = pick(4) ? im.width : im.width * 2;
        r->d.Height = im.height;
        r->d.DepthOrArraySize = 1;
        r->d.MipLevels = std::uint16_t(1 + pick(3));
        r->d.SampleDesc.Count = 1;
        r->d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        r->viewable = pick(5) != 0;
        r->image = pick(8) != 0;
        r->deferrable = pick(2) != 0;
        owned.push_back(std::move(r));
        return owned.back().get();
    }
    g::Image image_at(std::uint64_t address) {
        g::Image im{};
        im.address = address;
        im.type = g::ImageType::image_2d;
        im.format = 10;
        im.width = 64u << pick(2);
        im.height = 64u << pick(2);
        im.mip_count = 1;
        im.resource_mips = 1;
        return im;
    }
    void setup(unsigned n_slots) {
        for (unsigned i = 0; i < 24; ++i) {
            const std::uint64_t base = i % 3 ? 0x7000000000ull : 0x200000000ull;
            addresses.push_back(base + (std::uint64_t(i) << 16));
        }
        for (unsigned i = 0; i < 24; ++i) addresses.push_back(0x7800000000ull + (std::uint64_t(i) << 16));
        for (unsigned i = 0; i < 96; ++i) {
            g::Image im = image_at(addresses[pick(addresses.size())]);
            auto words = g::encode(im);
            if (!pick(6)) words[2] ^= 0x00004000u;
            if (!pick(12)) words[3] = (words[3] & 0x0fffffffu) | (std::uint32_t(g::ImageType::image_3d) << 28);
            tsharps.push_back(words);
        }
        slots.resize(n_slots);
        for (auto& s : slots) write(s);
    }
    void write(std::array<std::uint32_t, 8>& s) {
        if (!pick(10)) {
            for (auto& x : s) x = std::uint32_t(rng());
            s[3] &= 0x3fffffffu;
            return;
        }
        if (!pick(12)) {
            for (auto& x : s) x = std::uint32_t(rng());
            s[3] |= 0x80000000u;
            return;
        }
        const auto& t = tsharps[pick(tsharps.size())];
        std::memcpy(s.data(), t.data(), 32);
    }
    void sweep() {
        for (std::size_t i = 0; i < slots.size(); ++i) {
            std::uint32_t w[8];
            std::memcpy(w, slots[i].data(), 32);
            if (!(w[3] >> 30)) continue;
            const bool settled = dev.fix(heap, i, w);
            mix(i);
            mix(settled);
            for (auto x : w) mix(x);
        }
        for (int k = 0; k < 5; ++k) mix(heap.images[k]);
    }
    void step() {
        const auto e = pick(100);
        if (e < 25) {
            write(slots[pick(slots.size())]);
        } else if (e < 37) {
            const std::uint64_t a = addresses[pick(addresses.size())];
            std::lock_guard lock(dev.descriptor_mutex);
            dev.images_by_address[a] = make(a, image_at(a));
            dev.tsharp_gens.bump(a);
        } else if (e < 45) {
            const std::uint64_t a = addresses[pick(addresses.size())];
            std::lock_guard lock(dev.descriptor_mutex);
            dev.images_by_address.erase(a);
            dev.tsharp_gens.bump(a);
            std::erase_if(dev.image_entries, [&](const auto& kv) {
                g::Image im{};
                return g::decode(kv.first, im) && im.address == a;
            });
        } else if (e < 55) {
            const std::uint64_t a = addresses[pick(addresses.size())];
            std::lock_guard lock(dev.descriptor_mutex);
            dev.gpu_placements.add(a, make(a + 0x100000000ull, image_at(a)));
            dev.tsharp_gens.bump(a);
        } else if (e < 60) {
            if (owned.empty()) return;
            Resource* r = owned[pick(owned.size())].get();
            const std::uint64_t a = addresses[pick(addresses.size())];
            std::lock_guard lock(dev.descriptor_mutex);
            dev.gpu_placements.remove(a, r);
            dev.tsharp_gens.bump(a);
        } else if (e < 66) {
            std::vector<g::ImageWords> orphans;
            {
                TsharpNotes& n = tsharp_notes();
                std::lock_guard lock(n.mutex);
                orphans.swap(n.orphans);
            }
            mix(orphans.size());
            for (const auto& o : orphans) {
                g::Image im{};
                if (!g::decode(o, im)) continue;
                for (auto x : o) mix(x);
                if (pick(3)) continue;
                std::lock_guard lock(dev.descriptor_mutex);
                dev.images_by_address[im.address] = make(im.address, im);
                dev.tsharp_gens.bump(im.address);
            }
        } else if (e < 70) {
            TsharpNotes& n = tsharp_notes();
            std::lock_guard lock(n.mutex);
            n.orphan_addresses.clear();
            dev.tsharp_gens.bump_all();
        } else if (e < 71) {
            const auto& t = tsharps[pick(tsharps.size())];
            std::lock_guard lock(dev.descriptor_mutex);
            if (dev.image_entries.emplace(t, 2).second) dev.tsharp_gens.bump_words(t.data());
        } else if (e < 72) {
            if (views < 4) {
                leonida::title_gpu_views::note_reservation(0x7000000000ull + (std::uint64_t(views) << 18), 0x40000, false);
                leonida::title_gpu_views::note_reservation(0x7800000000ull + (std::uint64_t(views) << 18), 0x40000, true);
                ++views;
            }
        } else {
            sweep();
            std::printf("%016llx\n", static_cast<unsigned long long>(digest));
        }
    }
};

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        World world(7);
        world.setup(0);
        for (unsigned i = 0; i < 20000; ++i) {
            g::Image im = world.image_at(0x7400000000ull + (std::uint64_t(i) << 16));
            const auto t = g::encode(im);
            std::array<std::uint32_t, 8> s;
            std::memcpy(s.data(), t.data(), 32);
            world.slots.push_back(s);
        }
        world.sweep();
        double best = 1e30;
        for (int rep = 0; rep < 5; ++rep) {
            const std::uint64_t before = world.dev.fixes;
            const auto t0 = std::chrono::steady_clock::now();
            for (int k = 0; k < 10; ++k) world.sweep();
            const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() /
                              double(world.dev.fixes - before);
            best = std::min(best, ns);
        }
        std::printf("ns per T# retry naming no texture: %.1f (skips %llu)\n", best,
                    static_cast<unsigned long long>(world.heap.tsharp_skips));
        return 0;
    }
    const unsigned histories = argc > 1 ? unsigned(std::atoi(argv[1])) : 300;
    for (unsigned h = 0; h < histories; ++h) {
        {
            TsharpNotes& n = tsharp_notes();
            std::lock_guard lock(n.mutex);
            n.orphans.clear();
            n.orphan_addresses.clear();
        }
        leonida::title_gpu_views::state().views.clear();
        leonida::title_gpu_views::state().count.store(0);
        World world(h * 7919 + 1);
        world.setup(192);
        for (int s = 0; s < 400; ++s) world.step();
        world.sweep();
        std::printf("history %u %016llx skips %llu fixes %llu\n", h, static_cast<unsigned long long>(world.digest),
                    static_cast<unsigned long long>(world.heap.tsharp_skips),
                    static_cast<unsigned long long>(world.dev.fixes));
    }
    return 0;
}
"""


def flags():
    cc = os.path.join(root, "build", "metal-play-x86_64", "compile_commands.json")
    for e in json.load(open(cc)):
        if e["file"].endswith("shims/d3d12_metal_device.cpp"):
            a = e.get("arguments") or shlex.split(e["command"])
            out, i = [], 0
            while i < len(a):
                x = a[i]
                if x in ("-isystem", "-include"):
                    out += [x, a[i + 1]]
                    i += 2
                    continue
                if x.startswith(("-I", "-D")):
                    out.append(x)
                i += 1
            return out
    raise SystemExit("no compile command for the device shim")


def build(path, new, out, work):
    notes, bind, tracker, block = pieces(path)
    text = harness.replace("@TRACKER@", tracker).replace("@NOTES@", notes).replace("@BIND@", bind)
    text = text.replace("@BLOCK@", block)
    if new:
        text = "#define NEW_CODE 1\n" + text
    cpp = os.path.join(work, out + ".cpp")
    open(cpp, "w").write(text)
    exe = os.path.join(work, out)
    cmd = ["c++", "-std=c++20", "-O2", "-w"] + flags() + ["-I", os.path.join(root, "d3d12_metal", "src"),
                                                          "-I", os.path.join(root, "d3d12_metal", "shims"), cpp, "-o", exe]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.stderr.write(r.stderr[-6000:])
        raise SystemExit("build failed: " + out)
    return exe


def sites():
    s = open(source).read().split("\n")
    pattern = re.compile(r"images_by_address\[|images_by_address\.erase|gpu_placements\.(add|remove)\(|"
                         r"image_entries\.(emplace|insert|try_emplace)\(|orphan_addresses\.clear\(")
    bad = []
    for i, line in enumerate(s):
        if pattern.search(line) and not any("tsharp_gens.bump" in x for x in s[i + 1:i + 3]):
            bad.append("%d: %s" % (i + 1, line.strip()))
    return bad


def main():
    base = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else None
    bench = "--bench" in sys.argv
    bad = sites()
    for b in bad:
        print("registry change with no generation bump:", b)
    with tempfile.TemporaryDirectory() as work:
        new = build(source, True, "new", work)
        old = build(base, False, "old", work) if base else None
        if bench:
            env = dict(os.environ)
            env.pop("GTA6RT_METAL_TSHARP_SKIP", None)
            for name, exe, skip in (("old", old, None), ("new, skip off", new, None), ("new", new, "1")):
                if not exe:
                    continue
                e = dict(env)
                if skip:
                    e["GTA6RT_METAL_TSHARP_SKIP"] = skip
                r = subprocess.run([exe, "--bench"], capture_output=True, text=True, env=e)
                print(name + ":", r.stdout.strip())
            return 0
        runs = {}
        for name, exe, skip in (("new", new, "1"), ("new, skip off", new, None), ("new, skip 0", new, "0"),
                                ("old", old, None)):
            if not exe:
                continue
            e = dict(os.environ)
            e.pop("GTA6RT_METAL_TSHARP_SKIP", None)
            if skip:
                e["GTA6RT_METAL_TSHARP_SKIP"] = skip
            r = subprocess.run([exe, "1000"], capture_output=True, text=True, env=e)
            if r.returncode:
                raise SystemExit(name + " failed")
            runs[name] = r.stdout.split("\n")
        ref = runs.get("old", runs["new, skip off"])

        def digests(lines):
            return [re.sub(r" skips \d+ fixes \d+", "", x) for x in lines]

        def total(lines, what):
            return sum(int(m.group(1)) for m in (re.search(what + r" (\d+)", x) for x in lines) if m)

        differ = sum(a != b for a, b in zip(digests(runs["new"]), digests(ref)))
        histories = sum(x.startswith("history") for x in ref)
        print("lines compared %d (%d histories), differing %d" % (len(ref), histories, differ))
        print("fix calls: reference %d, new %d; skipped lookups %d" %
              (total(ref, "fixes"), total(runs["new"], "fixes"), total(runs["new"], "skips")))
        ok = not differ and not bad and len(runs["new"]) == len(ref) and total(runs["new"], "skips") > 0
        for name in ("new, skip off", "new, skip 0"):
            same = runs[name] == ref
            print("%s: skipped lookups %d, output %s the reference's" %
                  (name, total(runs[name], "skips"), "is" if same else "differs from"))
            ok = ok and same and total(runs[name], "skips") == 0
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
