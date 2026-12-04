import os
import subprocess
import sys
import tempfile

here = os.path.dirname(os.path.abspath(__file__))
source = os.path.join(here, "..", "..", "shims", "d3d12_metal_device.cpp")

harness = r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unordered_map>
#include <vector>

struct Heap {
    bool resource_heap = true;
    std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> wake_buckets;
    std::size_t wake_entries = 0;
    std::uint64_t wake_filed = 0, wake_unfiled = 0;
};

struct State {
    static bool title_pool_on() { return true; }
    static bool pool_wake_on() { return true; }
@SPAN@
@WAKE@
};

static void half(std::uint32_t* v, std::uint64_t base, std::uint32_t records) {
    v[0] = std::uint32_t(base);
    v[1] = std::uint32_t(base >> 32) & 0xffff;
    v[2] = records;
    v[3] = 0;
}

static bool filed(const Heap& h, std::uint64_t va, std::uint32_t slot) {
    const auto it = h.wake_buckets.find(va >> State::kWakeShift);
    if (it == h.wake_buckets.end()) return false;
    for (const std::uint32_t s : it->second)
        if (s == slot) return true;
    return false;
}

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        if (!ok) {
            std::printf("FAIL %s\n", what);
            ++failures;
        }
    };
    State s;
    const bool by_half = State::pool_wake_half();
    {
        Heap h;
        std::uint32_t w[8];
        half(w, 0x20000000ull, 0x1000);
        half(w + 4, 0x100, 16);
        s.wake_note(h, 7, w, true, true);
        check(filed(h, 0x20000000ull, 7) == by_half, "main half filed when the counter half cannot be, by the switch");
        check(by_half ? h.wake_filed == 1 && h.wake_unfiled == 0 : h.wake_filed == 0 && h.wake_unfiled == 1 &&
                                                                    h.wake_buckets.empty(),
              "counted by the switch");
    }
    {
        Heap h;
        std::uint32_t w[8];
        half(w, 0x100, 16);
        half(w + 4, 0x30000000ull, 0x1000);
        s.wake_note(h, 9, w, true, true);
        check(filed(h, 0x30000000ull, 9) == by_half, "counter half filed when the main half cannot be, by the switch");
    }
    {
        Heap h;
        std::uint32_t w[8];
        half(w, 0x20000000ull, 0x1000);
        half(w + 4, 0x40000000ull, 0x1000);
        s.wake_note(h, 3, w, true, true);
        check(filed(h, 0x20000000ull, 3) && filed(h, 0x40000000ull, 3), "both halves filed");
        check(h.wake_entries == 2 && h.wake_filed == 1, "two entries, one slot");
    }
    {
        Heap h;
        std::uint32_t w[8];
        half(w, 0x100, 16);
        half(w + 4, 0x200, 16);
        s.wake_note(h, 4, w, true, true);
        check(h.wake_buckets.empty() && h.wake_unfiled == 1 && h.wake_filed == 0, "neither half can be filed");
    }
    {
        Heap h;
        std::uint32_t w[8];
        half(w, 0x20000000ull, 0x1000);
        half(w + 4, 0x40000000ull, 0x1000);
        s.wake_note(h, 5, w, false, true);
        check(!filed(h, 0x20000000ull, 5) && filed(h, 0x40000000ull, 5), "only the empty half is filed");
    }
    std::printf(failures ? "FAILED\n" : "PASS\n");
    return failures ? 1 : 0;
}
"""


def extract(text):
    lines = text.split("\n")
    span = next(l for l in lines if "static constexpr std::uint64_t kTitlePoolSpanBytes" in l)
    start = next(i for i, l in enumerate(lines) if "static constexpr unsigned kWakeShift" in l)
    end = next(i for i in range(start, len(lines)) if "void wake_queue(" in lines[i]) - 1
    return span, "\n".join(lines[start:end])


def main():
    with open(source) as f:
        span, wake = extract(f.read())
    code = harness.replace("@SPAN@", span).replace("@WAKE@", wake)
    with tempfile.TemporaryDirectory() as tmp:
        cpp = os.path.join(tmp, "wake_note.cpp")
        exe = os.path.join(tmp, "wake_note")
        with open(cpp, "w") as f:
            f.write(code)
        built = subprocess.run(["g++", "-std=c++20", "-O1", "-Wall", "-o", exe, cpp], capture_output=True, text=True,
                               timeout=120)
        if built.returncode:
            sys.stdout.write(built.stderr)
            return 2
        worst = 0
        for half in ("0", "1"):
            env = dict(os.environ, GTA6RT_METAL_POOL_WAKE_HALF=half)
            ran = subprocess.run([exe], capture_output=True, text=True, timeout=60, env=env)
            sys.stdout.write("GTA6RT_METAL_POOL_WAKE_HALF=%s: %s" % (half, ran.stdout))
            worst = worst or ran.returncode
        return worst


if __name__ == "__main__":
    sys.exit(main())
