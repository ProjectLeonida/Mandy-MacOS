import os
import subprocess
import sys
import tempfile


here = os.path.dirname(os.path.abspath(__file__))
source = os.path.join(here, "..", "..", "shims", "d3d12_metal_device.cpp")

harness = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using DWORD = unsigned long;
static DWORD GetEnvironmentVariableA(const char* name, char* text, DWORD size) {
    const char* v = std::getenv(name);
    if (!v) return 0;
    const std::size_t n = std::strlen(v);
    if (n >= size) return DWORD(n + 1);
    std::memcpy(text, v, n + 1);
    return DWORD(n);
}

struct ConsoleHeap {
    struct Bits {
        void erase(std::uint32_t) {}
        void clear(std::size_t) {}
    };
    std::uint64_t bytes = 0;
    bool resource_heap = true;
    std::uint8_t *copy = nullptr, *input = nullptr, *previous = nullptr;
    bool fix_over = false;
    std::uint32_t fix_count = 0;
    std::chrono::steady_clock::time_point fix_start{};
    Bits live_vsharps, empty_slots;
    std::uint64_t deferred_fixes = 0, retried = 0, wake_woken = 0;
    std::vector<std::uint8_t> retry;
    std::vector<std::uint32_t> retries;
    std::size_t retry_at = 0;
};

struct State {
    static constexpr std::size_t kDescriptorSize = 32;
    std::vector<std::uint8_t> world;
    std::vector<std::uint32_t> calls;
    std::uint64_t fixes = 0;
    bool fix_console_slot(ConsoleHeap& heap, std::size_t slot) {
        ++calls[slot];
        ++fixes;
        const std::uint8_t* p = heap.previous + slot * kDescriptorSize;
        for (std::size_t i = 0; i < kDescriptorSize; ++i) heap.copy[slot * kDescriptorSize + i] = p[i] ^ (world[slot] ? 0x5a : 0);
        return !(p[0] & 1) || world[slot];
    }
@FUNCS@
    template <class Heap>
@WAKE@
    void zero(ConsoleHeap& heap, std::size_t offset, std::size_t bytes) {
        std::memset(heap.copy + offset, 0, bytes);
        std::memset(heap.previous + offset, 0, bytes);
        const auto first = std::uint32_t(offset / kDescriptorSize);
        const auto end = std::uint32_t((offset + bytes) / kDescriptorSize);
@ZERO@
    }
};

int main(int argc, char** argv) {
    const int histories = argc > 1 ? std::atoi(argv[1]) : 1000;
    std::uint64_t all_fixes = 0, twice = 0;
    for (int h = 0; h < histories; ++h) {
        std::mt19937_64 rng(std::uint64_t(h) * 104729 + 3);
        const std::size_t slots = 64 + rng() % 512, bytes = slots * 32;
        std::vector<std::uint8_t> copy(bytes), input(bytes), previous(bytes);
        ConsoleHeap heap;
        heap.bytes = bytes;
        heap.copy = copy.data();
        heap.input = input.data();
        heap.previous = previous.data();
        heap.retry.assign(slots, 0);
        State s;
        s.world.assign(slots, 0);
        s.calls.assign(slots, 0);
        std::uint32_t most = 0;
        const auto sweep = [&] {
            std::fill(s.calls.begin(), s.calls.end(), 0);
            s.retry_console_slots(heap);
            for (const std::uint32_t c : s.calls) most = std::max(most, c);
        };
        const int ops = 50 + int(rng() % 400);
        for (int i = 0; i < ops; ++i) {
            const unsigned op = unsigned(rng() % 100);
            if (op < 40) {
                const std::size_t first = rng() % slots, n = 1 + rng() % std::min<std::size_t>(64, slots - first);
                for (std::size_t k = first; k < first + n; ++k)
                    if (rng() % 3 == 0) {
                        std::uint8_t* w = input.data() + k * 32;
                        w[rng() % 32] = std::uint8_t(rng());
                        w[0] = std::uint8_t((w[0] & ~1u) | (rng() % 2));
                    }
                s.fix_console_slots(heap, first * 32, n * 32);
            } else if (op < 50) {
                const std::size_t first = (rng() % slots) & ~std::size_t(7), n = std::min<std::size_t>(8, slots - first);
                s.zero(heap, first * 32, n * 32);
            } else if (op < 60) {
                s.world[rng() % slots] = 1;
            } else if (op < 70) {
                s.wake_queue(heap, std::uint32_t(rng() % slots));
            } else {
                sweep();
            }
        }
        for (int k = 0; k < 6; ++k) sweep();
        std::uint64_t digest = 1469598103934665603ull;
        for (const std::uint8_t b : copy) digest = (digest ^ b) * 1099511628211ull;
        for (std::size_t k = 0; k < slots; ++k) digest = (digest ^ std::uint64_t(heap.retry[k] == 1)) * 1099511628211ull;
        all_fixes += s.fixes;
        twice += most > 1;
        std::printf("%d %016llx %u\n", h, (unsigned long long)digest, most);
    }
    std::printf("fixes %llu, histories with a slot fixed twice in one sweep %llu\n", (unsigned long long)all_fixes,
                (unsigned long long)twice);
    return 0;
}
"""


def block(lines, start):
    end = start + 1
    while lines[end] != "    }":
        end += 1
    return "\n".join(lines[start:end + 1])


def extract(text):
    lines = text.split("\n")
    first = next(i for i, l in enumerate(lines) if l.startswith("    static bool retry_once(") or
                 l.startswith("    void fix_console_slots("))
    last = next(i for i in range(first, len(lines)) if lines[i].startswith(("    void sweep_retired_tsharps(",
                                                                            "    void note_refused_tsharp(")))
    funcs = "\n".join(lines[first:last])
    wake = block(lines, next(i for i, l in enumerate(lines) if l.startswith("    void wake_queue(Heap& heap")))
    zero = next(l for l in lines if "for (auto slot = first; slot < end; ++slot)" in l and "retry" in l)
    return funcs, wake, zero


def build(path, tmp, name):
    with open(path) as f:
        funcs, wake, zero = extract(f.read())
    code = harness.replace("@FUNCS@", funcs).replace("@WAKE@", wake).replace("@ZERO@", zero)
    cpp = os.path.join(tmp, name + ".cpp")
    exe = os.path.join(tmp, name)
    with open(cpp, "w") as f:
        f.write(code)
    built = subprocess.run(["c++", "-std=c++20", "-O1", "-o", exe, cpp], capture_output=True, text=True, timeout=300)
    if built.returncode:
        sys.stdout.write(built.stderr)
        return None
    return exe


def run(exe, histories, once):
    env = dict(os.environ, LEONIDA_CONSOLE_RETRY_US="0", LEONIDA_CONSOLE_FIX_US="0")
    env.pop("GTA6RT_METAL_RETRY_ONCE", None)
    if once:
        env["GTA6RT_METAL_RETRY_ONCE"] = once
    ran = subprocess.run([exe, str(histories)], capture_output=True, text=True, timeout=300, env=env)
    return ran.stdout.strip().split("\n")


def main():
    histories = 3000
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(source, tmp, "new")
        if exe is None:
            return 2
        new = run(exe, histories, "1")
        print("this tree, GTA6RT_METAL_RETRY_ONCE=1: " + new[-1])
        ok = all(l.split()[2] == "1" or l.split()[2] == "0" for l in new[:-1])
        if not ok:
            print("FAIL a slot was fixed twice in one sweep")
        off = run(exe, histories, None)
        print("this tree, switch not set:        " + off[-1])
        if len(sys.argv) > 1:
            old = build(sys.argv[1], tmp, "base")
            if old is None:
                return 2
            base = run(old, histories, None)
            print("base:                             " + base[-1])
            differ = [i for i, (a, b) in enumerate(zip(new[:-1], base[:-1])) if a.split()[1] != b.split()[1]]
            print("final heap copy and waiting slots differ from the base in %d of %d histories" % (len(differ), histories))
            ok = ok and not differ
            same = off == base
            print("with the switch not set every line %s the base's" % ("is" if same else "DIFFERS from"))
            ok = ok and same
        print("PASS" if ok else "FAILED")
        return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
