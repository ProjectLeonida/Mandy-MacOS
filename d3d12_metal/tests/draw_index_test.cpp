// metal_draw_index.h offline: the evaluator against hand-built programs, then (with files) the words of every shader of
// a draw-index table on one input, as the layer computes them, and the CPU cost per draw.
//   draw_index_test                                   self test
//   draw_index_test TABLE.tsv NAME PUSH.txt HEAP.bin VA0 HASH.bin [--segments HEAP_BYTES] [--world-keys N] [--iters N]
// PUSH.txt: the 32 user-data words (decimal, whitespace); HEAP.bin flat from VA0, or a segment image (u64 offset,
// u32 bytes, data); HASH.bin: the FNV-1a table words as the GPU reads them (mask, then 10-word slots). Prints the words
// (layout hash, then one index a slot) and ns a draw: cold (a new list each draw: no key cache) and warm.
#include "../src/metal_draw_index.h"
#include "../../portable/src/descriptor_table.h"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <unistd.h>

using namespace leonida;

namespace {

struct Out {
    std::vector<std::vector<std::uint32_t>> words = std::vector<std::vector<std::uint32_t>>(5);
    void set_draw_index(std::uint32_t stage, std::span<const std::uint32_t> w) { words[stage].assign(w.begin(), w.end()); }
};

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

void self_test() {
    using namespace draw_index;
    const std::uint32_t user[32] = {0, 0, 0, 0, 0x100, 0x2000, 7, 0xFFFFFFFF};
    std::vector<std::uint32_t> mem(0x1000, 0);
    for (std::uint32_t i = 0; i < mem.size(); ++i) mem[i] = 0xA0000000u + i;
    auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t n) {
        if (va % 4 || va / 4 + n > mem.size()) return false;
        for (std::uint32_t i = 0; i < n; ++i) to[i] = mem[va / 4 + i];
        return true;
    };
    std::uint32_t r = 0;
    check(run({c, 5, c, 7, add}, user, 0, read, r) && r == 12, "add");
    check(run({ud, 6, c, 3, shl}, user, 0, read, r) && r == 56, "shl");
    check(run({ud, 7, c, 1, carry}, user, 0, read, r) && r == 1, "carry");
    check(run({c, 0x12345678, c, (4 << 16) | 8, bfe}, user, 0, read, r) && r == 0x6, "bfe");
    check(run({c, 3, c, 4, bfm}, user, 0, read, r) && r == 0x70, "bfm");
    check(run({c, 0x80000000u, c, 4, ashr}, user, 0, read, r) && r == 0xF8000000u, "ashr");
    check(run({ud, 4, c, 0, c, 0, ld, 8, 0}, user, 0, read, r) && r == mem[(0x100 + 8) / 4], "ld");
    check(!run({ud, 5, c, 0, c, 0, ld, 0x4000, 0}, user, 0, read, r), "ld outside memory");
    check(run({ud, 4, c, 0, c, 16, c, 8, bld, 8, 0}, user, 0, read, r) && r == 0, "bld out of range");
    check(run({ud, 4, c, 0, c, 64, c, 4, bld, 8, 0}, user, 0, read, r) && r == mem[(0x100 + 12) / 4], "bld in range");
    check(run({c, 1, c, (1u << 16), c, 2, c, 0, bld, 0, 0}, user, 0, read, r) && r == 0, "bld stride bound");
    check(run({cb, 0x10, 1}, user, 0xFFFFFFF8ull, read, r) && r == 1, "code base carry");
    Slot s;
    check(parse_slot("8 B 16 0|2 4|1 0|1 0", s) && s.block && s.n == 8 && s.imm == 16, "parse block");
    std::uint32_t key[8];
    check(slot_key(s, user, 0, read, key) && key[0] == mem[(0x100 + 16) / 4] && key[7] == mem[(0x100 + 44) / 4], "block key");
    Slot w;
    check(parse_slot("4 W 1 146|1 12582912|1 340787200|1 0", w) && !w.block && w.n == 4, "parse words");
    check(slot_key(w, user, 0, read, key) && key[0] == 146 && key[3] == 0 && key[4] == kNone && key[7] == kNone, "words key");
    Written& wr = Written::get();
    int buf_a = 0, buf_b = 0;
    check(!wr.overlaps(&buf_a, 0, 4), "nothing written");
    wr.note(&buf_a, 0x5010, 8);
    check(wr.overlaps(&buf_a, 0x5000, 4) && wr.overlaps(&buf_a, 0x5ffc, 4), "written page");
    check(!wr.overlaps(&buf_a, 0x4ffc, 4) && !wr.overlaps(&buf_a, 0x6000, 4) && !wr.overlaps(&buf_b, 0x5000, 4),
          "other pages and buffers");
    wr.note(&buf_a, 0x7000, 0x1000);
    wr.note(&buf_a, 0x6000, 0x10);
    check(wr.overlaps(&buf_a, 0x6800, 4) && wr.overlaps(&buf_a, 0x7ffc, 4) && !wr.overlaps(&buf_a, 0x8000, 4),
          "merged pages");
    check(wr.overlaps(&buf_a, 0x4000, 0x2000), "a read across a written page");
    std::printf("self test: %s\n", failures ? "FAIL" : "PASS");
}

// The encoder on a two-slot table: a plain table slot is resolved, a slot through constant-buffer data is hashed
// (GTA6RT_METAL_DRAW_INDEX_CB unset), and written() makes the next draw read memory again.
void encode_test() {
    using namespace draw_index;
    const std::string path =
        (std::filesystem::temp_directory_path() / ("draw_index_test_" + std::to_string(getpid()) + ".tsv")).string();
    {
        std::ofstream f(path);
        f << "T\t12345\t8 B 0 0|2 4|1 0|1 0;8 B 0 0|2 4|1 0|2 4 1 0 1 64 1 0 23 0 0 1 0 5\n";
    }
    setenv("GTA6RT_METAL_DRAW_INDEX", "1", 1);
    setenv("GTA6RT_METAL_DRAW_INDEX_TABLE", path.c_str(), 1);
    unsetenv("GTA6RT_METAL_DRAW_INDEX_CB");
    check(Table::get().on() && Table::get().find("T") && !Table::get().buffer_data_on(), "table, constant-buffer slots off");
    std::remove(path.c_str());
    std::uint32_t user[32] = {0, 0, 0, 0, 0x100};
    std::vector<std::uint32_t> mem(0x100, 0);
    mem[0x40] = 0x1234;
    auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t n) {
        if (va % 4 || va / 4 + n > mem.size()) return false;
        for (std::uint32_t i = 0; i < n; ++i) to[i] = mem[va / 4 + i];
        return true;
    };
    auto lookup = [](const DescriptorKey* keys, std::size_t n, std::uint32_t* out) {
        for (std::size_t i = 0; i < n; ++i) out[i] = keys[i][0] & 0xFFFF;
    };
    Out out;
    Encoder e;
    e.encode(out, "T", true, false, false, user, 0, read, lookup);
    check(out.words[2] == std::vector<std::uint32_t>({12345, 0x1234, kNone}), "table slot resolved, buffer-data slot hashed");
    mem[0x40] = 0x5678;
    e.encode(out, "T", true, false, false, user, 0, read, lookup);
    check(out.words[2][1] == 0x1234, "same user data in a list: the words read before");
    e.written();
    e.encode(out, "T", true, false, false, user, 0, read, lookup);
    check(out.words[2][1] == 0x5678, "after a GPU write: read again");
    std::printf("encode test: %s\n", failures ? "FAIL" : "PASS");
}

std::vector<char> slurp(const char* path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main(int argc, char** argv) {
    self_test();
    if (argc < 7) {
        encode_test();
        return failures ? 1 : 0;
    }
    std::uint64_t seg_bytes = 0;
    std::size_t world_keys = 0, iters = 20000;
    for (int i = 7; i + 1 < argc; i += 2) {
        if (std::string(argv[i]) == "--segments") seg_bytes = std::strtoull(argv[i + 1], nullptr, 0);
        if (std::string(argv[i]) == "--world-keys") world_keys = std::strtoull(argv[i + 1], nullptr, 0);
        if (std::string(argv[i]) == "--iters") iters = std::strtoull(argv[i + 1], nullptr, 0);
    }
    setenv("GTA6RT_METAL_DRAW_INDEX", "1", 1);
    setenv("GTA6RT_METAL_DRAW_INDEX_TABLE", argv[1], 1);
    const draw_index::Table& t = draw_index::Table::get();
    const draw_index::Layout* l = t.find(argv[2]);
    if (!l) {
        std::printf("no table entry for %s\n", argv[2]);
        return 1;
    }
    std::uint32_t user[32] = {};
    {
        std::ifstream in(argv[3]);
        for (std::uint32_t& u : user) in >> u;
    }
    const std::vector<char> heap = slurp(argv[4]);
    const std::uint64_t va0 = std::strtoull(argv[5], nullptr, 0);
    // The layer's memory read is a map lookup of the VA (MetalContext::buffer_at) and a copy: the same here.
    std::map<std::uint64_t, std::pair<const char*, std::uint64_t>> regions;
    if (seg_bytes) {
        for (std::size_t p = 0; p + 12 <= heap.size();) {
            std::uint64_t off;
            std::uint32_t n;
            std::memcpy(&off, heap.data() + p, 8);
            std::memcpy(&n, heap.data() + p + 8, 4);
            regions[off] = {heap.data() + p + 12, n};
            p += 12 + n;
        }
    } else {
        regions[va0] = {heap.data(), heap.size()};
    }
    auto read = [&](std::uint64_t va, std::uint32_t* to, std::uint32_t n) {
        auto it = regions.upper_bound(va);
        if (it == regions.begin()) {
            if (!seg_bytes) return false;
        } else {
            --it;
            if (va >= it->first && va + 4ull * n <= it->first + it->second.second) {
                std::memcpy(to, it->second.first + (va - it->first), 4ull * n);
                return true;
            }
        }
        if (!seg_bytes || va + 4ull * n > seg_bytes) return false;
        for (std::uint32_t i = 0; i < n; ++i) {
            to[i] = 0;
            for (std::uint32_t b = 0; b < 4; ++b) {
                const std::uint64_t a = va + 4 * i + b;
                auto r = regions.upper_bound(a);
                if (r == regions.begin()) continue;
                --r;
                if (a < r->first + r->second.second)
                    to[i] |= std::uint32_t(std::uint8_t(r->second.first[a - r->first])) << (8 * b);
            }
        }
        return true;
    };
    // The capture's table as a DescriptorTable (the CPU side the layer asks), with world-sized filler keys.
    const std::vector<char> hash = slurp(argv[6]);
    const auto* hw = reinterpret_cast<const std::uint32_t*>(hash.data());
    const std::size_t nslots = (hash.size() / 4 - 1) / 10;
    DescriptorTable table(1u << 22);
    std::size_t real = 0;
    for (std::size_t s = 0; s < nslots; ++s) {
        const std::uint32_t* e = hw + 1 + 10 * s;
        if (!e[8]) continue;
        DescriptorKey k;
        std::memcpy(k.data(), e, 32);
        bool zero = true;
        for (std::uint32_t w : k) zero &= w == 0;
        if (zero && !e[8]) continue;
        table.insert(k, e[8]);
        ++real;
    }
    std::mt19937 rng(17);
    for (std::size_t i = 0; i < world_keys; ++i) {
        DescriptorKey k;
        for (auto& w : k) w = rng();
        table.insert(k, std::uint32_t(1 + i % 30000));
    }
    auto lookup = [&](const DescriptorKey* keys, std::size_t n, std::uint32_t* o) {
        for (std::size_t i = 0; i < n; ++i) o[i] = table.lookup(keys[i]);
    };
    const bool compute = std::strncmp(argv[2], "library/", 8) == 0;
    const bool mesh = !compute && std::strstr(argv[2], "MS_") != nullptr;
    const std::string pipeline = compute || mesh ? std::string(argv[2]) : "-," + std::string(argv[2]);
    Out out;
    {
        draw_index::Encoder enc;
        enc.encode(out, pipeline.c_str(), compute, mesh, false, user, 0, read, lookup);
    }
    const std::uint32_t stage = compute ? 2 : mesh ? 4 : 1;
    std::printf("words");
    for (std::uint32_t w : out.words[stage]) std::printf(" %u", w);
    std::printf("\nslots %zu, table keys %zu + %zu filler\n", l->slots.size(), real, world_keys);
    const auto t0 = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < iters; ++i) {
        draw_index::Encoder enc;
        enc.encode(out, pipeline.c_str(), compute, mesh, false, user, 0, read, lookup);
    }
    const auto t1 = std::chrono::steady_clock::now();
    draw_index::Encoder warm;
    for (std::size_t i = 0; i < iters; ++i) warm.encode(out, pipeline.c_str(), compute, mesh, false, user, 0, read, lookup);
    const auto t2 = std::chrono::steady_clock::now();
    std::uint32_t other[32];
    std::memcpy(other, user, sizeof other);
    if (!l->uds.empty()) other[l->uds.back()] += 64;
    draw_index::Encoder alt;
    for (std::size_t i = 0; i < iters; ++i)
        alt.encode(out, pipeline.c_str(), compute, mesh, false, (i & 1) ? other : user, 0, read, lookup);
    const auto t3 = std::chrono::steady_clock::now();
    const double cold = std::chrono::duration<double, std::nano>(t1 - t0).count() / double(iters);
    const double hot = std::chrono::duration<double, std::nano>(t2 - t1).count() / double(iters);
    const double flip = std::chrono::duration<double, std::nano>(t3 - t2).count() / double(iters);
    std::printf("ns a draw: %.0f cold (new list: caches empty, stage names resolved), %.0f the same draw again (the "
                "layout's last words), %.0f two draws alternating (memory and keys from the list's caches; %.1f ns a "
                "slot)\n", cold, hot, flip, flip / double(l->slots.size()));
    return failures ? 1 : 0;
}
