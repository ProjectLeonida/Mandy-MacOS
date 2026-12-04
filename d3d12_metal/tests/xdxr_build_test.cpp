// MetalXdxrBuilder (src/metal_xdxr.h) on synthetic scenes, against a CPU re-implementation of xdxr_build.comp (the
// Vulkan layer's builder: same steps, same integer and float operations, run one invocation after another). Each
// structure the GPU built is compared byte for byte with the reference over its whole layout (both start from the same
// fill, so bytes neither writes compare too), then traced on the GPU with rays whose hits and misses a CPU brute force
// decides. --out DIR also writes <case>.json / <case>.bin for
// `python3 -I shaders_vk/translator/tools/xdxr_bvh.py check-build DIR` (validation, BOX16 bits, pairs, 300 rays).
// Run it through shaderc_msl/tools/tmem_slot.sh. Exit 0 pass, 1 fail, 77 no Metal device.
#include "metal_xdxr.h"

#include <gta6rt_metal/metal_backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

namespace gpu = gta6rt::gpu;
using leonida::MetalXdxrBuilder;
using leonida::XdxrBlasTable;
using leonida::XdxrLayout;
using leonida::XdxrTriangles;

int failures = 0;
#define EXPECT(cond, ...)                                       \
    do {                                                        \
        if (!(cond)) {                                          \
            ++failures;                                         \
            std::printf("FAIL line %d: %s: ", __LINE__, #cond); \
            std::printf(__VA_ARGS__);                           \
            std::printf("\n");                                  \
        }                                                       \
    } while (0)

constexpr std::uint32_t INVALID = 0xffffffffu, LEAF = 0x80000000u;
constexpr std::uint32_t TRI0 = 0, TRI1 = 1, BOX16 = 4, BOX32 = 5, INSTANCE = 6;
constexpr std::uint64_t kArena = 64ull << 20;
constexpr std::uint8_t kFill = 0xcd;

std::uint32_t bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float from_bits(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
const float kInf = std::numeric_limits<float>::infinity();

// ---- xdxr_build.comp helpers, as written there ----
std::uint32_t ordered(float f) {
    const std::uint32_t b = bits(f);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
float unordered(std::uint32_t u) { return from_bits((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
std::uint32_t half_directed(float x, bool up) {
    const std::uint32_t u = bits(x), sign = (u >> 16) & 0x8000u, a = u & 0x7fffffffu;
    const bool away = up != (sign != 0u);
    if (a > 0x7f800000u) return sign | 0x7e00u;
    if (a == 0u) return sign;
    const int e = int(a >> 23) - 127;
    if (e >= 16) return sign | (away ? 0x7c00u : 0x7bffu);
    if (e < -14) return away ? (sign | 0x0400u) : sign;
    const std::uint32_t m = a & 0x7fffffu;
    std::uint32_t h = std::uint32_t(e + 15) << 10 | (m >> 13);
    if (away && (m & 0x1fffu) != 0u) h += 1u;
    return sign | h;
}
std::uint32_t spread10(std::uint32_t x) {
    x &= 0x3ffu;
    x = (x | (x << 16)) & 0x030000ffu;
    x = (x | (x << 8)) & 0x0300f00fu;
    x = (x | (x << 4)) & 0x030c30c3u;
    x = (x | (x << 2)) & 0x09249249u;
    return x;
}
int find_msb(std::uint32_t v) { return v ? 31 - __builtin_clz(v) : -1; }

struct V3 {
    float x = 0, y = 0, z = 0;
    float& operator[](int i) { return i == 0 ? x : i == 1 ? y : z; }
    float operator[](int i) const { return i == 0 ? x : i == 1 ? y : z; }
};
struct Box {
    V3 lo{kInf, kInf, kInf}, hi{-kInf, -kInf, -kInf};
};
bool box_empty(const Box& b) { return !(b.lo.x <= b.hi.x && b.lo.y <= b.hi.y && b.lo.z <= b.hi.z); }

// The arena as the reference sees it: VA = offset.
struct Mem {
    std::vector<std::uint8_t> b;
    std::uint32_t u32(std::uint64_t va) const {
        std::uint32_t v;
        std::memcpy(&v, b.data() + va, 4);
        return v;
    }
    float f32(std::uint64_t va) const { return from_bits(u32(va)); }
    void put(std::uint64_t va, std::uint32_t v) { std::memcpy(b.data() + va, &v, 4); }
    void putf(std::uint64_t va, float f) { put(va, bits(f)); }
};

struct RefTable {
    bool translate = false;
    std::vector<std::array<std::uint64_t, 3>> entries;  // title VA, end, shader VA
    std::uint64_t bound = 0;
};

// One build of xdxr_build.comp, serially. Every address is a VA in `m`.
struct Ref {
    Mem& m;
    XdxrLayout L;
    std::uint64_t dst = 0;
    bool pair = false;
    std::uint32_t cmin[3] = {INVALID, INVALID, INVALID}, cmax[3] = {0, 0, 0};
    std::vector<Box> boxes;
    std::vector<std::uint32_t> keys, vals, left, right, bparent, kept, kmap, tptr;
    std::vector<std::array<std::uint32_t, 7>> accum;
    std::uint32_t node_count = 0;

    Ref(Mem& mem, const XdxrLayout& layout, std::uint64_t d) : m(mem), L(layout), dst(d) {
        boxes.assign(L.elements, Box{});
        accum.assign(L.nodes, {});
        tptr.assign(L.elements, INVALID);
    }
    std::uint32_t esize() const { return L.tlas ? 128u : 64u; }
    std::uint32_t nsize() const { return L.box16 ? 64u : 128u; }
    std::uint32_t element_ptr(std::uint32_t e) const {
        return ((L.elements_off + e * esize()) >> 6) << 3 | (L.tlas ? INSTANCE : TRI0);
    }
    std::uint32_t node_ptr(std::uint32_t n) const {
        return ((L.nodes_off + n * nsize()) >> 6) << 3 | (L.box16 ? BOX16 : BOX32);
    }
    std::uint32_t inner() const { return L.elements > 1 ? L.elements - 1 : 0; }
    std::uint32_t u32(std::uint32_t off) const { return m.u32(dst + off); }
    void put(std::uint32_t off, std::uint32_t v) { m.put(dst + off, v); }
    void putf(std::uint32_t off, float v) { m.putf(dst + off, v); }

    void init() {
        const std::uint32_t n = std::max(L.parent_entries, 16u);
        for (std::uint32_t i = 0; i < n; ++i) put(L.parents_off + 4 * i, INVALID);
    }
    void grow(const Box& b) {
        if (box_empty(b)) return;
        for (int k = 0; k < 3; ++k) {
            const float c = (b.lo[k] + b.hi[k]) * 0.5f;
            cmin[k] = std::min(cmin[k], ordered(c));
            cmax[k] = std::max(cmax[k], ordered(c));
        }
    }

    // MODE_TRIANGLES
    V3 vertex(const XdxrTriangles& g, std::uint32_t v) const {
        const std::uint64_t a = g.vertices + std::uint64_t(v) * g.vertex_stride;
        return {m.f32(a), m.f32(a + 4), g.xy_only ? 0.0f : m.f32(a + 8)};
    }
    std::uint32_t index_of(const XdxrTriangles& g, std::uint32_t i) const {
        if (g.index_type == 0) return i;
        if (g.index_type == 2) return m.u32(g.indices + 4ull * i);
        const std::uint32_t word = m.u32(g.indices + 4ull * (i >> 1));
        return (i & 1u) ? word >> 16 : word & 0xffffu;
    }
    V3 transformed(const XdxrTriangles& g, V3 p) const {
        if (!g.transform) return p;
        V3 r;
        for (int row = 0; row < 3; ++row) {
            const std::uint64_t o = g.transform + 16ull * row;
            r[row] = m.f32(o) * p.x + m.f32(o + 4) * p.y + m.f32(o + 8) * p.z + m.f32(o + 12);
        }
        return r;
    }
    void triangle(const XdxrTriangles& g, std::uint32_t gi, std::uint32_t first, std::uint32_t t) {
        V3 v[3];
        for (std::uint32_t k = 0; k < 3; ++k) v[k] = transformed(g, vertex(g, index_of(g, 3 * t + k)));
        const std::uint32_t e = first + t, o = L.elements_off + 64 * e;
        for (std::uint32_t k = 0; k < 3; ++k)
            for (int c = 0; c < 3; ++c) putf(o + 12 * k + 4 * c, v[k][c]);
        for (int c = 0; c < 3; ++c) putf(o + 36 + 4 * c, v[2][c]);
        put(o + 48, gi << 8 | (g.flags & 0xffu));
        put(o + 52, t);
        put(o + 56, INVALID);
        put(o + 60, 0x09u);
        bool nan = false;
        for (auto& p : v)
            for (int c = 0; c < 3; ++c) nan |= std::isnan(p[c]);
        Box b;
        if (!nan)
            for (int c = 0; c < 3; ++c) {
                b.lo[c] = std::min(std::min(v[0][c], v[1][c]), v[2][c]);
                b.hi[c] = std::max(std::max(v[0][c], v[1][c]), v[2][c]);
            }
        boxes[e] = b;
        grow(b);
    }

    // MODE_INSTANCES
    static bool blas_address(const RefTable& t, std::uint64_t va, std::uint64_t& out) {
        out = va;
        if (!t.translate) return true;
        std::size_t lo = 0, hi = t.entries.size();
        while (lo < hi) {
            const std::size_t mid = (lo + hi) / 2;
            if (va < t.entries[mid][0]) hi = mid; else lo = mid + 1;
        }
        const std::uint64_t last = va + 64;
        if (last < va) return false;
        bool found = false;
        if (lo > 0) {
            const auto& e = t.entries[lo - 1];
            if (va < e[1]) {
                if (e[1] < last) return false;
                out = e[2] + (va - e[0]);
                found = true;
            }
        }
        if (!found && t.bound && t.bound < last) return false;
        return (out & 255u) == 0 && (out >> 32) < 256;
    }
    void instance(std::uint64_t descs, std::uint32_t i, const RefTable& table) {
        const std::uint64_t d = descs + 64ull * i;
        float mm[12];
        for (int k = 0; k < 12; ++k) mm[k] = m.f32(d + 4 * k);
        const std::uint32_t id_mask = m.u32(d + 48), contrib = m.u32(d + 52);
        const std::uint64_t blas_va = std::uint64_t(m.u32(d + 60)) << 32 | m.u32(d + 56);
        const std::uint32_t o = L.elements_off + 128 * i;
        for (int k = 0; k < 12; ++k) putf(o + 4 * k, mm[k]);
        put(o + 48, id_mask);
        put(o + 52, contrib);
        Box b;
        std::uint32_t root = INVALID;
        std::uint64_t sva = blas_va;
        const bool reached = blas_va && blas_address(table, blas_va, sva);
        if (reached) {
            root = m.u32(sva + 48);
            Box bb;
            for (int c = 0; c < 3; ++c) bb.lo[c] = m.f32(sva + 16 + 4 * c), bb.hi[c] = m.f32(sva + 28 + 4 * c);
            if (!box_empty(bb) && (id_mask >> 24) != 0)
                for (std::uint32_t c = 0; c < 8; ++c) {
                    const V3 p{(c & 1) ? bb.hi.x : bb.lo.x, (c & 2) ? bb.hi.y : bb.lo.y, (c & 4) ? bb.hi.z : bb.lo.z};
                    for (int r = 0; r < 3; ++r) {
                        const float w = mm[4 * r] * p.x + mm[4 * r + 1] * p.y + mm[4 * r + 2] * p.z + mm[4 * r + 3];
                        b.lo[r] = std::min(b.lo[r], w);
                        b.hi[r] = std::max(b.hi[r], w);
                    }
                }
        }
        const bool identity = mm[0] == 1 && mm[1] == 0 && mm[2] == 0 && mm[4] == 0 && mm[5] == 1 && mm[6] == 0 &&
                              mm[8] == 0 && mm[9] == 0 && mm[10] == 1;
        put(o + 56, (root & ~0xc0000000u) | (identity ? 0x80000000u : 0u));
        if (!reached) sva = 0;
        put(o + 60, std::uint32_t(sva) >> 8 | std::uint32_t(sva >> 32) << 24);
        // world-to-object: a[column][row] as the shader's mat3, inverted as SPIRV-Cross's spvInverse3x3 does
        const float a[3][3] = {{mm[0], mm[4], mm[8]}, {mm[1], mm[5], mm[9]}, {mm[2], mm[6], mm[10]}};
        const auto det2 = [](float a1, float a2, float b1, float b2) { return a1 * b2 - b1 * a2; };
        const float det = a[0][0] * (a[1][1] * a[2][2] - a[2][1] * a[1][2]) -
                          a[1][0] * (a[0][1] * a[2][2] - a[2][1] * a[0][2]) +
                          a[2][0] * (a[0][1] * a[1][2] - a[1][1] * a[0][2]);
        float inv[3][3] = {};
        if (det != 0) {
            float adj[3][3];
            adj[0][0] = det2(a[1][1], a[1][2], a[2][1], a[2][2]);
            adj[0][1] = -det2(a[0][1], a[0][2], a[2][1], a[2][2]);
            adj[0][2] = det2(a[0][1], a[0][2], a[1][1], a[1][2]);
            adj[1][0] = -det2(a[1][0], a[1][2], a[2][0], a[2][2]);
            adj[1][1] = det2(a[0][0], a[0][2], a[2][0], a[2][2]);
            adj[1][2] = -det2(a[0][0], a[0][2], a[1][0], a[1][2]);
            adj[2][0] = det2(a[1][0], a[1][1], a[2][0], a[2][1]);
            adj[2][1] = -det2(a[0][0], a[0][1], a[2][0], a[2][1]);
            adj[2][2] = det2(a[0][0], a[0][1], a[1][0], a[1][1]);
            const float d = adj[0][0] * a[0][0] + adj[0][1] * a[1][0] + adj[0][2] * a[2][0];
            for (int c = 0; c < 3; ++c)
                for (int r = 0; r < 3; ++r) inv[c][r] = d != 0 ? adj[c][r] * (1.0f / d) : a[c][r];
        }
        const float t[3] = {mm[3], mm[7], mm[11]};
        for (int r = 0; r < 3; ++r) {
            const float it = -(inv[0][r] * t[0] + inv[1][r] * t[1] + inv[2][r] * t[2]);
            for (int c = 0; c < 3; ++c) putf(o + 64 + 16 * r + 4 * c, inv[c][r]);
            putf(o + 76 + 16 * r, it);
        }
        put(o + 112, i);
        put(o + 116, INVALID);
        put(o + 120, 0);
        put(o + 124, 0);
        if (det == 0) b = Box{};
        boxes[i] = b;
        grow(b);
    }

    // MODE_MORTON and the sort (both sorts order by key, then element index)
    void morton_sort() {
        keys.assign(L.elements, 0x3fffffffu);
        for (std::uint32_t i = 0; i < L.elements; ++i) {
            const Box& b = boxes[i];
            if (box_empty(b)) continue;
            std::uint32_t q[3];
            for (int c = 0; c < 3; ++c) {
                const float lo = unordered(cmin[c]), hi = unordered(cmax[c]);
                const float extent = std::max(hi - lo, 1e-30f);
                const float x = std::clamp(((b.lo[c] + b.hi[c]) * 0.5f - lo) / extent, 0.0f, 1.0f) * 1023.0f;
                q[c] = std::uint32_t(x);
            }
            keys[i] = spread10(q[0]) << 2 | spread10(q[1]) << 1 | spread10(q[2]);
        }
        vals.resize(L.elements);
        for (std::uint32_t i = 0; i < L.elements; ++i) vals[i] = i;
        std::stable_sort(vals.begin(), vals.end(), [&](std::uint32_t a, std::uint32_t b) { return keys[a] < keys[b]; });
        std::vector<std::uint32_t> sorted(L.elements);
        for (std::uint32_t i = 0; i < L.elements; ++i) sorted[i] = keys[vals[i]];
        keys = sorted;
    }

    // MODE_KARRAS
    int delta(int i, int j) const {
        if (j < 0 || j >= int(L.elements)) return -1;
        const std::uint32_t a = keys[i], b = keys[j];
        if (a == b) return 64 - find_msb(std::uint32_t(i ^ j));
        return 31 - find_msb(a ^ b);
    }
    void karras(int i) {
        const int d = delta(i, i + 1) - delta(i, i - 1) > 0 ? 1 : -1;
        const int dmin = delta(i, i - d);
        int lmax = 2;
        while (delta(i, i + lmax * d) > dmin) lmax <<= 1;
        int l = 0;
        for (int t = lmax >> 1; t >= 1; t >>= 1)
            if (delta(i, i + (l + t) * d) > dmin) l += t;
        const int j = i + l * d, dnode = delta(i, j);
        int s = 0, t = l;
        do {
            t = (t + 1) >> 1;
            if (delta(i, i + (s + t) * d) > dnode) s += t;
        } while (t > 1);
        const int split = i + s * d + std::min(d, 0);
        const std::uint32_t lc = std::min(i, j) == split ? (LEAF | std::uint32_t(split)) : std::uint32_t(split);
        const std::uint32_t rc = std::max(i, j) == split + 1 ? (LEAF | std::uint32_t(split + 1)) : std::uint32_t(split + 1);
        left[i] = lc;
        right[i] = rc;
        if (!(lc & LEAF)) bparent[lc] = std::uint32_t(i);
        if (!(rc & LEAF)) bparent[rc] = std::uint32_t(i);
        if (i == 0) bparent[0] = INVALID;
    }
    void tree() {
        const std::uint32_t n = inner();
        left.assign(n, 0);
        right.assign(n, 0);
        bparent.assign(n, 0);
        for (std::uint32_t i = 0; i < n; ++i) karras(int(i));
        kept.assign(n, 0);
        kmap.assign(n, 0);
        for (std::uint32_t i = 0; i < n; ++i) {
            std::uint32_t depth = 0, p = bparent[i];
            for (std::uint32_t guard = 0; p != INVALID && guard < 128; ++guard) {
                ++depth;
                p = bparent[p];
            }
            kept[i] = (depth & 1u) == 0;
        }
        for (std::uint32_t i = 0; i < n; ++i)
            if (kept[i]) kmap[i] = node_count++;
    }

    // MODE_NODES
    std::uint32_t leaf_off(std::uint32_t e) const { return L.elements_off + 64 * e; }
    std::array<std::uint32_t, 3> leaf_vertex(std::uint32_t e, std::uint32_t k) const {
        const std::uint32_t o = leaf_off(e) + 12 * k;
        return {u32(o), u32(o + 4), u32(o + 8)};
    }
    void store_vertex(std::uint32_t e, std::uint32_t slot, const std::array<std::uint32_t, 3>& v) {
        const std::uint32_t o = leaf_off(e) + 12 * slot;
        put(o, v[0]);
        put(o + 4, v[1]);
        put(o + 8, v[2]);
    }
    void pair_children(const std::uint32_t e[4], std::uint32_t kids[4]) {
        std::array<std::uint32_t, 3> v[4][3] = {};
        std::uint32_t geo[4] = {};
        bool live[4] = {}, used[4] = {};
        for (std::uint32_t c = 0; c < 4; ++c) {
            if (e[c] == INVALID) continue;
            geo[c] = u32(leaf_off(e[c]) + 48);
            for (std::uint32_t k = 0; k < 3; ++k) v[c][k] = leaf_vertex(e[c], k);
            live[c] = !box_empty(boxes[e[c]]);
        }
        for (std::uint32_t c = 0; c < 4; ++c) {
            if (used[c] || !live[c]) continue;
            used[c] = true;
            for (std::uint32_t d = c + 1; d < 4; ++d) {
                if (used[d] || !live[d] || geo[d] != geo[c]) continue;
                std::uint32_t k = 3, kd = 3;
                for (std::uint32_t a = 0; a < 3 && k == 3; ++a) {
                    const auto p = v[c][a], q = v[c][(a + 1) % 3];
                    if (p == q) continue;
                    for (std::uint32_t b = 0; b < 3; ++b)
                        if (v[d][b] == q && v[d][(b + 1) % 3] == p) {
                            k = a;
                            kd = b;
                            break;
                        }
                }
                if (k == 3) continue;
                used[d] = true;
                store_vertex(e[c], 0, v[c][(k + 2) % 3]);
                store_vertex(e[c], 1, v[c][k]);
                store_vertex(e[c], 2, v[c][(k + 1) % 3]);
                store_vertex(e[c], 3, v[d][(kd + 2) % 3]);
                put(leaf_off(e[c]) + 56, u32(leaf_off(e[d]) + 52));
                const std::uint32_t remap0 = (5 - k) % 3 | ((6 - k) % 3) << 2;
                const std::uint32_t remap1 = (6 - kd) % 3 | ((7 - kd) % 3) << 2;
                put(leaf_off(e[c]) + 60, remap0 | remap1 << 8);
                kids[d] = (kids[c] & ~7u) | TRI1;
                break;
            }
        }
    }
    void store_slot_box(std::uint32_t o, std::uint32_t c, bool box16, const Box& b) {
        if (box16) {
            const std::uint32_t w = o + 16 + 12 * c;
            put(w, half_directed(b.lo.x, false) | half_directed(b.lo.y, false) << 16);
            put(w + 4, half_directed(b.lo.z, false) | half_directed(b.hi.x, true) << 16);
            put(w + 8, half_directed(b.hi.y, true) | half_directed(b.hi.z, true) << 16);
            return;
        }
        const std::uint32_t w = o + 16 + 24 * c;
        for (int k = 0; k < 3; ++k) putf(w + 4 * k, b.lo[k]), putf(w + 12 + 4 * k, b.hi[k]);
    }
    void clear_accum(std::uint32_t node) { accum[node] = {0, INVALID, INVALID, INVALID, 0, 0, 0}; }
    std::uint32_t child_element(std::uint32_t c) const { return (c & LEAF) ? vals[c & ~LEAF] : INVALID; }
    std::uint32_t child_ptr(std::uint32_t c) const {
        return (c & LEAF) ? element_ptr(child_element(c)) : node_ptr(kmap[c]);
    }
    void node(std::uint32_t i) {
        std::uint32_t kids[4] = {INVALID, INVALID, INVALID, INVALID}, elems[4] = {INVALID, INVALID, INVALID, INVALID};
        std::uint32_t nd = 0;
        if (L.elements <= 1) {
            if (L.elements == 1) {
                elems[0] = vals[0];
                kids[0] = element_ptr(elems[0]);
            }
        } else {
            if (!kept[i]) return;
            nd = kmap[i];
            if (nd >= L.nodes) return;
            std::uint32_t n = 0;
            for (const std::uint32_t c : {left[i], right[i]}) {
                std::uint32_t grand[2] = {c, c}, cnt = 1;
                if (!(c & LEAF)) {
                    grand[0] = left[c];
                    grand[1] = right[c];
                    cnt = 2;
                }
                for (std::uint32_t g = 0; g < cnt; ++g) {
                    elems[n] = child_element(grand[g]);
                    kids[n++] = child_ptr(grand[g]);
                }
            }
            if (!L.tlas && pair) pair_children(elems, kids);
        }
        for (std::uint32_t c = 0; c < 4; ++c)
            if (elems[c] != INVALID) tptr[elems[c]] = kids[c];
        const std::uint32_t me = node_ptr(nd), o = L.nodes_off + nsize() * nd;
        for (std::uint32_t c = 0; c < 4; ++c) {
            put(o + 4 * c, kids[c]);
            if (kids[c] != INVALID) {
                put(L.parents_off + 4 * ((kids[c] >> 3) - L.elements_off / 64), me);
                continue;
            }
            store_slot_box(o, c, L.box16, Box{});
        }
        if (!L.box16)
            for (std::uint32_t k = 0; k < 4; ++k) put(o + 112 + 4 * k, 0);
        clear_accum(nd);
    }

    // MODE_PROPAGATE, one element after another (a valid order of the GPU's; the result does not depend on it)
    std::uint32_t parent_of(std::uint32_t p) const { return u32(L.parents_off + 4 * ((p >> 3) - L.elements_off / 64)); }
    std::uint32_t node_index(std::uint32_t p) const {
        return ((p >> 3) * 64 - L.nodes_off) / ((p & 7u) == BOX16 ? 64u : 128u);
    }
    Box accum_box(std::uint32_t node) const {
        const auto& a = accum[node];
        Box b;
        if (a[1] == INVALID) return b;
        for (int k = 0; k < 3; ++k) b.lo[k] = unordered(a[1 + k]), b.hi[k] = unordered(a[4 + k]);
        return b;
    }
    void propagate(std::uint32_t e, bool update) {
        std::uint32_t me = update ? element_ptr(e) : tptr[e];
        Box b = boxes[e];
        std::uint32_t parent = parent_of(me);
        if (L.tlas) put(L.elements_off + 128 * e + 116, parent);
        for (std::uint32_t guard = 0; parent != INVALID && guard < 128; ++guard) {
            const std::uint32_t o = (parent >> 3) * 64;
            std::uint32_t children = 0;
            for (std::uint32_t c = 0; c < 4; ++c) {
                const std::uint32_t k = u32(o + 4 * c);
                if (k == INVALID) continue;
                ++children;
                if (k == me) store_slot_box(o, c, (parent & 7u) == BOX16, b);
            }
            auto& a = accum[node_index(parent)];
            if (!box_empty(b))
                for (int k = 0; k < 3; ++k) {
                    a[1 + k] = std::min(a[1 + k], ordered(b.lo[k]));
                    a[4 + k] = std::max(a[4 + k], ordered(b.hi[k]));
                }
            const std::uint32_t arrived = a[0]++;
            if (arrived + 1 != children) return;
            b = accum_box(node_index(parent));
            me = parent;
            parent = parent_of(me);
        }
    }

    // MODE_HEADER
    void header(bool update) {
        const Box b = accum_box(0);
        for (int k = 0; k < 3; ++k) putf(16 + 4 * k, b.lo[k]), putf(28 + 4 * k, b.hi[k]);
        if (update) return;
        const std::uint32_t nodes = L.elements <= 1 ? 1 : node_count;
        std::uint32_t end = L.nodes_off + nsize() * nodes;
        if (L.box16) {
            for (std::uint32_t k = 0; k < 16; ++k) put(end + 4 * k, 0);
            end += 64;
        }
        put(0, (L.tlas ? 0u : 0x80000000u) | 6u);
        put(4, end / 64 - 1);
        put(8, 0);
        put(12, L.elements);
        put(40, L.nodes_off);
        put(44, 0);
        put(48, node_ptr(0));
        put(52, L.elements_off);
        put(56, L.parents_off);
        put(60, 0);
    }

    void finish() {
        morton_sort();
        if (inner()) tree();
        if (inner()) {
            for (std::uint32_t i = 0; i < inner(); ++i) node(i);
        } else {
            node(0);
        }
        for (std::uint32_t e = 0; e < L.elements; ++e) propagate(e, false);
        header(false);
    }
    void refit() {
        for (std::uint32_t n = 0; n < L.nodes; ++n) clear_accum(n);
        for (std::uint32_t e = 0; e < L.elements; ++e) propagate(e, true);
        header(true);
    }
};

// MODE_COPY_AS: as many bytes as the source's header gives, at most `max_bytes`.
void ref_copy(Mem& m, std::uint64_t src, std::uint64_t dst, std::uint64_t max_bytes) {
    if (src == dst) return;
    const std::uint64_t size = (std::uint64_t(m.u32(src + 4)) + 1) * 64;
    const std::uint64_t words = std::min<std::uint64_t>(max_bytes, 0xffffffffull) / 4;
    for (std::uint64_t i = 0; i < words && 4 * i < size; ++i) m.put(dst + 4 * i, m.u32(src + 4 * i));
}

// ---- the GPU side ----
struct Env {
    std::unique_ptr<gpu::Device> dev;
    std::unique_ptr<gpu::Queue> queue;
    std::unique_ptr<gpu::RootLayout> root;
    std::unique_ptr<gpu::Heap> arena;
    std::uint8_t* cpu = nullptr;
    std::uint64_t base = 0, next = 1 << 16;
    Mem ref;
    std::unique_ptr<MetalXdxrBuilder> builder;
    std::string out_dir;

    std::uint64_t alloc(std::uint64_t bytes, std::uint8_t fill = 0) {
        const std::uint64_t va = next;
        next = (next + std::max<std::uint64_t>(bytes, 1) + 255) & ~255ull;
        if (next > kArena) {
            std::printf("arena full\n");
            std::exit(1);
        }
        std::memset(cpu + va, fill, bytes);
        std::memset(ref.b.data() + va, fill, bytes);
        return va;
    }
    void write(std::uint64_t va, const void* data, std::size_t bytes) {
        std::memcpy(cpu + va, data, bytes);
        std::memcpy(ref.b.data() + va, data, bytes);
    }
    std::uint64_t upload(const void* data, std::size_t bytes) {
        const std::uint64_t va = alloc(bytes);
        write(va, data, bytes);
        return va;
    }
    std::unique_ptr<gpu::CommandList> list() {
        auto l = dev->create_command_list(gpu::QueueType::compute);
        l->set_root_layout(root.get());
        l->set_heap_base(base);
        return l;
    }
    bool run(gpu::CommandList& l) {
        if (l.close() != gpu::Status::ok) return false;
        gpu::CommandList* ls[] = {&l};
        return queue->execute(ls) == gpu::Status::ok && queue->wait_idle(30'000'000'000ull) == gpu::Status::ok;
    }
};

std::uint64_t header_size(const std::uint8_t* p) {
    std::uint32_t units;
    std::memcpy(&units, p + 4, 4);
    return (std::uint64_t(units) + 1) * 64;
}

bool same_bytes(Env& e, const char* name, std::uint64_t va, std::uint64_t bytes) {
    const std::uint8_t* g = e.cpu + va;
    const std::uint8_t* r = e.ref.b.data() + va;
    std::uint64_t diff = 0, first = bytes;
    for (std::uint64_t i = 0; i < bytes; ++i)
        if (g[i] != r[i]) {
            if (first == bytes) first = i;
            ++diff;
        }
    if (diff) {
        const std::uint64_t w = first & ~3ull;
        std::uint32_t gw, rw;
        std::memcpy(&gw, g + w, 4);
        std::memcpy(&rw, r + w, 4);
        std::printf("  %s: %llu of %llu bytes differ, first at +0x%llx (GPU %08x, reference %08x)\n", name,
                    (unsigned long long)diff, (unsigned long long)bytes, (unsigned long long)w, gw, rw);
    }
    EXPECT(diff == 0, "%s: the Metal build equals the reference byte for byte", name);
    return diff == 0;
}

struct Tri {
    V3 v[3];
    std::uint32_t geometry = 0, primitive = 0;
};

std::string num(float x) {
    if (std::isnan(x)) return "\"nan\"";
    char s[48];
    std::snprintf(s, sizeof s, "%.9g", double(x));
    return s;
}

void dump_case(Env& e, const std::string& name, std::uint64_t va, const std::string& json) {
    if (e.out_dir.empty()) return;
    const std::uint64_t bytes = header_size(e.cpu + va);
    std::ofstream(e.out_dir + "/" + name + ".bin", std::ios::binary)
        .write(reinterpret_cast<const char*>(e.cpu + va), std::streamsize(bytes));
    std::ofstream(e.out_dir + "/" + name + ".json") << json;
}

std::string blas_json(std::uint64_t va, const std::vector<Tri>& tris, const char* extra) {
    std::string s = "{\"kind\": \"blas\", \"address\": " + std::to_string(va) + extra + ", \"triangles\": [";
    for (std::size_t i = 0; i < tris.size(); ++i) {
        s += i ? ", [" : "[";
        for (int k = 0; k < 3; ++k)
            s += "[" + num(tris[i].v[k].x) + ", " + num(tris[i].v[k].y) + ", " + num(tris[i].v[k].z) + "], ";
        s += std::to_string(tris[i].geometry) + ", " + std::to_string(tris[i].primitive) + "]";
    }
    return s + "]}\n";
}

struct Built {
    std::string name;
    std::uint64_t va = 0;
    XdxrLayout layout;
    std::vector<Tri> tris;  // as stored (transformed), in element order
};

struct GeoIn {
    std::vector<V3> verts;            // before the transform
    std::vector<std::uint32_t> index;  // empty: none
    std::uint32_t index_type = 0;      // 1 u16, 2 u32
    std::uint32_t stride = 12;
    bool xy_only = false;
    bool transform = false;
    float m[12] = {};
};

// Uploads the geometries, builds on the GPU and in the reference, compares. `update`: refit `from` (a VA) instead.
Built build_blas(Env& e, const std::string& name, const std::vector<GeoIn>& geos, bool box16, bool pair,
                 std::uint64_t from = 0, std::uint64_t into = 0) {
    Built out;
    out.name = name;
    std::vector<XdxrTriangles> gpu_geo, ref_geo;
    std::uint32_t total = 0;
    for (std::size_t g = 0; g < geos.size(); ++g) {
        const GeoIn& in = geos[g];
        const std::uint32_t vcount = std::uint32_t(in.verts.size());
        std::vector<std::uint8_t> vb(std::size_t(std::max(vcount, 1u)) * in.stride, 0);
        for (std::uint32_t i = 0; i < vcount; ++i) {
            const float xyz[3] = {in.verts[i].x, in.verts[i].y, in.verts[i].z};
            std::memcpy(vb.data() + std::size_t(i) * in.stride, xyz, in.xy_only ? 8 : 12);
        }
        XdxrTriangles t;
        t.vertices = e.upload(vb.data(), vb.size());
        t.vertex_stride = in.stride;
        t.xy_only = in.xy_only;
        t.index_type = in.index_type;
        t.flags = 1;
        if (in.index_type == 1) {
            std::vector<std::uint16_t> ib(in.index.begin(), in.index.end());
            ib.resize((ib.size() + 1) & ~std::size_t(1));
            t.indices = e.upload(ib.data(), ib.size() * 2);
        } else if (in.index_type == 2) {
            t.indices = e.upload(in.index.data(), in.index.size() * 4);
        }
        if (in.transform) t.transform = e.upload(in.m, 48);
        t.triangle_count = std::uint32_t((in.index_type ? in.index.size() : vcount) / 3);
        for (std::uint32_t k = 0; k < t.triangle_count; ++k) {
            Tri tri;
            for (int c = 0; c < 3; ++c) {
                V3 p = in.verts[in.index_type ? in.index[3 * k + c] : 3 * k + c];
                if (in.xy_only) p.z = 0;
                if (in.transform) {
                    V3 r;
                    for (int row = 0; row < 3; ++row)
                        r[row] = in.m[4 * row] * p.x + in.m[4 * row + 1] * p.y + in.m[4 * row + 2] * p.z + in.m[4 * row + 3];
                    p = r;
                }
                tri.v[c] = p;
            }
            tri.geometry = std::uint32_t(g);
            tri.primitive = k;
            out.tris.push_back(tri);
        }
        total += t.triangle_count;
        ref_geo.push_back(t);
        XdxrTriangles gt = t;
        gt.vertices += e.base;
        if (gt.indices) gt.indices += e.base;
        if (gt.transform) gt.transform += e.base;
        gpu_geo.push_back(gt);
    }
    EXPECT(out.layout.compute(total, false, box16), "%s: layout", name.c_str());
    out.va = into ? into : e.alloc(out.layout.size, kFill);
    const std::uint64_t scratch = e.alloc(out.layout.scratch, 0xab);
    auto l = e.list();
    const bool recorded = e.builder->record_blas(*l, out.layout, gpu_geo, e.base + out.va, e.base + scratch,
                                                 from ? e.base + from : 0, pair);
    EXPECT(recorded, "%s: recorded", name.c_str());
    EXPECT(e.run(*l), "%s: the GPU ran the build", name.c_str());
    Ref r(e.ref, out.layout, out.va);
    r.pair = pair && !from;
    if (from) ref_copy(e.ref, from, out.va, out.layout.size); else r.init();
    std::uint32_t first = 0;
    for (std::size_t g = 0; g < ref_geo.size(); ++g) {
        for (std::uint32_t t = 0; t < ref_geo[g].triangle_count; ++t) r.triangle(ref_geo[g], std::uint32_t(g), first, t);
        first += ref_geo[g].triangle_count;
    }
    if (from) r.refit(); else r.finish();
    same_bytes(e, name.c_str(), out.va, out.layout.size);
    std::printf("%s: %u triangles%s%s%s, %u bytes (layout %u), %llu dispatches so far\n", name.c_str(), total,
                box16 ? ", BOX16" : "", pair ? ", pairs" : "", from ? ", refit" : "",
                std::uint32_t(header_size(e.cpu + out.va)), out.layout.size,
                (unsigned long long)e.builder->dispatches());
    return out;
}

GeoIn grid(int n, float size, std::uint32_t index_type, std::uint32_t stride, float lift = 0.25f) {
    GeoIn g;
    g.index_type = index_type;
    g.stride = stride;
    for (int y = 0; y <= n; ++y)
        for (int x = 0; x <= n; ++x) {
            const float fx = -size + 2 * size * float(x) / float(n), fy = -size + 2 * size * float(y) / float(n);
            g.verts.push_back({fx, fy, lift * float((x * 7 + y * 3) % 5) / 4.0f});
        }
    for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
            const std::uint32_t a = std::uint32_t(y * (n + 1) + x), b = a + 1, c = a + std::uint32_t(n + 1), d = c + 1;
            for (const std::uint32_t i : {a, b, d, a, d, c}) g.index.push_back(i);
        }
    return g;
}

GeoIn random_tris(std::mt19937& rng, int n, float spread) {
    std::uniform_real_distribution<float> u(-spread, spread), s(-0.6f, 0.6f);
    GeoIn g;
    for (int i = 0; i < n; ++i) {
        const V3 c{u(rng), u(rng), u(rng)};
        for (int k = 0; k < 3; ++k) g.verts.push_back({c.x + s(rng), c.y + s(rng), c.z + s(rng)});
    }
    return g;
}

// ---- traversal on the GPU: closest hit through BOX16/BOX32, TRI0/TRI1 and INSTANCE records, as xdxr_bvh.py trace
// walks them (Moller-Trumbore for the triangle step, which agrees with the watertight test away from edges) ----
const char* kTraceMsl = R"msl(
#include <metal_stdlib>
using namespace metal;
struct Push { uint u[32]; ulong heap_base; ulong code_base; };
static float3 ld3(ulong a) { device const float* f = (device const float*)a; return float3(f[0], f[1], f[2]); }
static float4 ld4(ulong a) { device const float* f = (device const float*)a; return float4(f[0], f[1], f[2], f[3]); }
static float hf(uint h) { return float(as_type<half>(ushort(h & 0xffffu))); }
static bool box_hit(float3 lo, float3 hi, float3 o, float3 inv, float tmax) {
    if (!(lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z)) return false;
    float3 t1 = (lo - o) * inv, t2 = (hi - o) * inv;
    float3 a = min(t1, t2), b = max(t1, t2);
    float tn = max(max(a.x, a.y), max(a.z, 0.0f));
    float tf = min(min(b.x, b.y), min(b.z, tmax));
    return tn <= tf;
}
static bool tri_hit(float3 a, float3 b, float3 c, float3 o, float3 d, thread float& t) {
    float3 e1 = b - a, e2 = c - a, p = cross(d, e2);
    float det = dot(e1, p);
    if (det == 0.0f) return false;
    float inv = 1.0f / det;
    float3 s = o - a;
    float u = dot(s, p) * inv;
    if (u < 0.0f || u > 1.0f) return false;
    float3 q = cross(s, e1);
    float v = dot(d, q) * inv;
    if (v < 0.0f || u + v > 1.0f) return false;
    t = dot(e2, q) * inv;
    return t > 0.0f;
}
static void push_children(ulong n, uint type, float3 o, float3 inv, float best, thread uint* stack, thread int& sp) {
    device const uint* w = (device const uint*)n;
    for (uint i = 0; i < 4; ++i) {
        uint k = w[i];
        if (k == 0xffffffffu) continue;
        float3 lo, hi;
        if (type == 5u) { lo = ld3(n + 16 + 24 * i); hi = ld3(n + 28 + 24 * i); }
        else {
            uint a0 = w[4 + 3 * i], a1 = w[5 + 3 * i], a2 = w[6 + 3 * i];
            lo = float3(hf(a0), hf(a0 >> 16), hf(a1));
            hi = float3(hf(a1 >> 16), hf(a2), hf(a2 >> 16));
        }
        if (box_hit(lo, hi, o, inv, best) && sp < 64) stack[sp++] = k;
    }
}
static void trace_blas(ulong bvh, float3 o, float3 d, thread float& best, thread uint4& hit, uint inst) {
    float3 inv = 1.0f / d;
    uint stack[64];
    int sp = 0;
    stack[sp++] = ((device const uint*)bvh)[12];
    while (sp > 0) {
        uint p = stack[--sp];
        if (p == 0xffffffffu) continue;
        ulong n = bvh + ulong(p >> 3) * 64;
        uint type = p & 7u;
        if (type <= 1u) {
            float3 v0 = type == 0u ? ld3(n) : ld3(n + 12), v1 = type == 0u ? ld3(n + 12) : ld3(n + 36), v2 = ld3(n + 24);
            float t;
            if (tri_hit(v0, v1, v2, o, d, t) && t < best) {
                device const uint* w = (device const uint*)n;
                best = t;
                hit = uint4(inst, w[12] >> 8, type == 1u ? w[14] : w[13], 1u);
            }
        } else if (type == 4u || type == 5u) {
            push_children(n, type, o, inv, best, stack, sp);
        }
    }
}
kernel void trace(constant Push& pc [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    if (id >= pc.u[4]) return;
    ulong base = pc.heap_base;
    ulong bvh = base + (ulong(pc.u[1]) << 32 | ulong(pc.u[0]));
    device const float* r = (device const float*)(base + pc.u[2]) + 8 * id;
    float3 o = float3(r[0], r[1], r[2]), d = float3(r[4], r[5], r[6]);
    float best = INFINITY;
    uint4 hit = uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0u);
    if (((device const uint*)bvh)[0] & 0x80000000u) {
        trace_blas(bvh, o, d, best, hit, 0xffffffffu);
    } else {
        float3 inv = 1.0f / d;
        uint stack[64];
        int sp = 0;
        stack[sp++] = ((device const uint*)bvh)[12];
        while (sp > 0) {
            uint p = stack[--sp];
            if (p == 0xffffffffu) continue;
            ulong n = bvh + ulong(p >> 3) * 64;
            uint type = p & 7u;
            if (type == 6u) {
                device const uint* w = (device const uint*)n;
                if ((w[12] >> 24) == 0u || w[15] == 0u) continue;
                float4 m0 = ld4(n + 64), m1 = ld4(n + 80), m2 = ld4(n + 96);
                float3 lo = float3(dot(m0.xyz, o) + m0.w, dot(m1.xyz, o) + m1.w, dot(m2.xyz, o) + m2.w);
                float3 ld = float3(dot(m0.xyz, d), dot(m1.xyz, d), dot(m2.xyz, d));
                trace_blas(base + (ulong(w[15]) << 8), lo, ld, best, hit, w[28]);
            } else if (type == 4u || type == 5u) {
                push_children(n, type, o, inv, best, stack, sp);
            }
        }
    }
    device uint* h = (device uint*)(base + pc.u[3]) + 4 * id;
    h[0] = hit.x; h[1] = hit.y; h[2] = hit.z; h[3] = as_type<uint>(best);
}
)msl";

struct Ray {
    V3 o, d;
};
struct Expect {
    bool hit = false, ambiguous = false;
    std::uint32_t instance = INVALID, geometry = 0, primitive = 0;
    double t = 0;
};

// Moller-Trumbore in double; `margin`: a barycentric this close to an edge makes the ray ambiguous.
bool cpu_tri(const V3 v[3], const double o[3], const double d[3], double& t, bool& edge) {
    double e1[3], e2[3], p[3], s[3], q[3];
    for (int k = 0; k < 3; ++k) e1[k] = double(v[1][k]) - v[0][k], e2[k] = double(v[2][k]) - v[0][k], s[k] = o[k] - v[0][k];
    p[0] = d[1] * e2[2] - d[2] * e2[1], p[1] = d[2] * e2[0] - d[0] * e2[2], p[2] = d[0] * e2[1] - d[1] * e2[0];
    const double det = e1[0] * p[0] + e1[1] * p[1] + e1[2] * p[2];
    if (std::fabs(det) < 1e-12) return false;
    const double u = (s[0] * p[0] + s[1] * p[1] + s[2] * p[2]) / det;
    q[0] = s[1] * e1[2] - s[2] * e1[1], q[1] = s[2] * e1[0] - s[0] * e1[2], q[2] = s[0] * e1[1] - s[1] * e1[0];
    const double v2 = (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]) / det;
    t = (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]) / det;
    const double w = 1 - u - v2, margin = 1e-4;
    const bool inside = u >= 0 && v2 >= 0 && w >= 0 && t > 0;
    if (t > 0 && std::min({std::fabs(u), std::fabs(v2), std::fabs(w)}) < margin && u > -margin && v2 > -margin &&
        w > -margin)
        edge = true;
    return inside;
}

struct Inst {
    float m[12];
    int blas = -1;  // index into the scene's BLAS list, -1 none or unreachable
    std::uint32_t mask = 0xff;
};

Expect brute(const Ray& r, const std::vector<const Built*>& blases, const std::vector<Inst>* insts) {
    Expect best;
    const auto test = [&](const Built& b, const double o[3], const double d[3], std::uint32_t inst) {
        for (const Tri& t : b.tris) {
            bool nan = false;
            for (auto& p : t.v) nan |= std::isnan(p.x) || std::isnan(p.y) || std::isnan(p.z);
            if (nan) continue;
            double tt = 0;
            bool edge = false;
            const bool hit = cpu_tri(t.v, o, d, tt, edge);
            if (edge) best.ambiguous = true;
            if (hit && (!best.hit || tt < best.t)) {
                if (best.hit && std::fabs(tt - best.t) < 1e-4 * std::max(1.0, tt)) best.ambiguous = true;
                best.hit = true;
                best.t = tt;
                best.instance = inst;
                best.geometry = t.geometry;
                best.primitive = t.primitive;
            } else if (hit && std::fabs(tt - best.t) < 1e-4 * std::max(1.0, tt)) {
                best.ambiguous = true;
            }
        }
    };
    const double o[3] = {r.o.x, r.o.y, r.o.z}, d[3] = {r.d.x, r.d.y, r.d.z};
    if (!insts) {
        test(*blases[0], o, d, INVALID);
        return best;
    }
    for (std::size_t i = 0; i < insts->size(); ++i) {
        const Inst& in = (*insts)[i];
        if (in.blas < 0 || !(in.mask & 0xff)) continue;
        // world-to-object: the inverse of the affine transform (the test's matrices are exact)
        const float* m = in.m;
        const double a[3][3] = {{m[0], m[1], m[2]}, {m[4], m[5], m[6]}, {m[8], m[9], m[10]}};
        const double det = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) -
                           a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                           a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        double inv[3][3];
        for (int rr = 0; rr < 3; ++rr)
            for (int c = 0; c < 3; ++c) {
                const int r1 = (c + 1) % 3, r2 = (c + 2) % 3, c1 = (rr + 1) % 3, c2 = (rr + 2) % 3;
                inv[rr][c] = (a[r1][c1] * a[r2][c2] - a[r1][c2] * a[r2][c1]) / det;
            }
        double lo[3], ld[3];
        for (int rr = 0; rr < 3; ++rr) {
            lo[rr] = ld[rr] = 0;
            for (int c = 0; c < 3; ++c) {
                lo[rr] += inv[rr][c] * (o[c] - m[4 * c + 3]);
                ld[rr] += inv[rr][c] * d[c];
            }
        }
        test(*blases[std::size_t(in.blas)], lo, ld, std::uint32_t(i));
    }
    return best;
}

// Traces `rays` on the GPU through the structure at `va` and checks every unambiguous ray against brute force.
void gpu_trace(Env& e, gpu::ComputePipeline* trace, const char* name, std::uint64_t va, const std::vector<Ray>& rays,
               const std::vector<const Built*>& blases, const std::vector<Inst>* insts) {
    std::vector<float> rb;
    for (const Ray& r : rays) {
        const float v[8] = {r.o.x, r.o.y, r.o.z, 0, r.d.x, r.d.y, r.d.z, 0};
        rb.insert(rb.end(), v, v + 8);
    }
    const std::uint64_t rv = e.upload(rb.data(), rb.size() * 4), hv = e.alloc(rays.size() * 16, 0xee);
    auto l = e.list();
    l->set_compute_pipeline(trace);
    const std::uint32_t u[5] = {std::uint32_t(va), std::uint32_t(va >> 32), std::uint32_t(rv), std::uint32_t(hv),
                                std::uint32_t(rays.size())};
    l->set_user_data(0, std::span<const std::uint32_t>(u, 5));
    l->dispatch(std::uint32_t((rays.size() + 63) / 64), 1, 1);
    EXPECT(e.run(*l), "%s: traversal ran", name);
    std::uint32_t hits = 0, misses = 0, skipped = 0, wrong = 0, expected_hits = 0;
    for (std::size_t i = 0; i < rays.size(); ++i) {
        const Expect want = brute(rays[i], blases, insts);
        if (want.ambiguous) {
            ++skipped;
            continue;
        }
        std::uint32_t h[4];
        std::memcpy(h, e.cpu + hv + 16 * i, 16);
        const bool got = h[3] != bits(kInf);
        expected_hits += want.hit;
        bool ok = got == want.hit;
        if (ok && got) {
            const double t = from_bits(h[3]);
            ok = h[0] == want.instance && h[1] == want.geometry && h[2] == want.primitive &&
                 std::fabs(t - want.t) <= 1e-3 * std::max(1.0, want.t);
        }
        (got ? hits : misses) += 1;
        if (!ok) {
            if (wrong < 5)
                std::printf("  %s ray %zu: GPU %s (instance %d geometry %u primitive %u t %g), brute force %s "
                            "(instance %d geometry %u primitive %u t %g)\n",
                            name, i, got ? "hit" : "miss", int(h[0]), h[1], h[2], double(from_bits(h[3])),
                            want.hit ? "hit" : "miss", int(want.instance), want.geometry, want.primitive, want.t);
            ++wrong;
        }
    }
    std::printf("%s: %zu rays on the GPU: %u hits, %u misses, %u ambiguous (skipped), %u differ from brute force "
                "(%u hits expected)\n",
                name, rays.size(), hits, misses, skipped, wrong, expected_hits);
    EXPECT(wrong == 0, "%s: every unambiguous ray hits or misses as brute force says", name);
    EXPECT(hits > 0 && misses > 0, "%s: both hits and misses were exercised", name);
}

// Rays aimed at each triangle's centroid from `from` (an offset), and rays that leave the scene.
std::vector<Ray> rays_for(const std::vector<Tri>& world, V3 offset, std::size_t max_hits, std::mt19937& rng) {
    std::vector<Ray> rays;
    const std::size_t step = std::max<std::size_t>(1, world.size() / max_hits);
    for (std::size_t i = 0; i < world.size(); i += step) {
        const Tri& t = world[i];
        V3 c{(t.v[0].x + t.v[1].x + t.v[2].x) / 3, (t.v[0].y + t.v[1].y + t.v[2].y) / 3,
             (t.v[0].z + t.v[1].z + t.v[2].z) / 3};
        if (std::isnan(c.x) || std::isnan(c.y) || std::isnan(c.z)) continue;
        const V3 o{c.x + offset.x, c.y + offset.y, c.z + offset.z};
        rays.push_back({o, {c.x - o.x, c.y - o.y, c.z - o.z}});
    }
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int i = 0; i < 64; ++i) {
        const V3 o{u(rng) * 4, u(rng) * 4, 30.0f + u(rng)};
        rays.push_back({o, {u(rng) * 0.3f + 0.01f, u(rng) * 0.3f + 0.01f, 1.0f}});      // up and away
        rays.push_back({{40.0f + u(rng), u(rng) * 4, u(rng) * 4}, {0.013f, u(rng) * 0.2f + 0.01f, -1.0f}});  // beside
    }
    return rays;
}

std::vector<Tri> world_tris(const std::vector<const Built*>& blases, const std::vector<Inst>& insts) {
    std::vector<Tri> out;
    for (const Inst& in : insts) {
        if (in.blas < 0 || !in.mask) continue;
        for (const Tri& t : blases[std::size_t(in.blas)]->tris) {
            Tri w = t;
            for (int k = 0; k < 3; ++k)
                for (int r = 0; r < 3; ++r)
                    w.v[k][r] = in.m[4 * r] * t.v[k].x + in.m[4 * r + 1] * t.v[k].y + in.m[4 * r + 2] * t.v[k].z +
                                in.m[4 * r + 3];
            out.push_back(w);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    Env e;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--out") && i + 1 < argc) e.out_dir = argv[++i];
    e.dev = gta6rt::metal::create_device();
    if (!e.dev) {
        std::printf("no Metal device\n");
        return 77;
    }
    std::printf("device: %s (%s)\n", e.dev->caps().name.c_str(), e.dev->caps().process_arch.c_str());
    e.queue = e.dev->create_queue(gpu::QueueType::compute, "xdxr test");
    e.root = e.dev->create_root_layout(gpu::RootLayoutDesc{});
    gpu::HeapDesc hd;
    hd.size = kArena;
    hd.memory = gpu::MemoryKind::shared;
    hd.console_arena = true;
    hd.label = "xdxr test arena";
    e.arena = e.dev->create_heap(hd);
    if (!e.queue || !e.root || !e.arena || !e.arena->arena()) {
        std::printf("no queue, root layout or arena\n");
        return 1;
    }
    e.cpu = static_cast<std::uint8_t*>(e.arena->arena()->cpu_pointer());
    e.base = e.arena->host_gpu_address();
    e.ref.b.assign(kArena, 0);
    std::memset(e.cpu, 0, kArena);

    e.builder = std::make_unique<MetalXdxrBuilder>(*e.dev, e.root.get());
    EXPECT(e.builder->loaded(), "the XDXR builder pipeline: %s", e.builder->error().c_str());
    if (!e.builder->loaded()) return 1;
    std::printf("builder pipeline ready in %.0f ms\n", e.builder->seconds() * 1e3);

    std::string err;
    auto trace_lib = e.dev->create_library_msl(kTraceMsl, gpu::MslOptions{}, &err);
    EXPECT(trace_lib != nullptr, "trace library: %s", err.c_str());
    if (!trace_lib) return 1;
    gpu::ComputePipelineDesc td;
    td.cs = {trace_lib.get(), "trace"};
    td.threads = {64, 1, 1};
    td.root = e.root.get();
    td.mode = gpu::CompileMode::eager;
    auto trace = e.dev->create_compute_pipeline(td);
    EXPECT(trace && trace->status() == gpu::Status::ok && trace->reflection().mismatches.empty(), "trace pipeline");

    std::mt19937 rng(7);
    std::vector<Built> keep;
    keep.reserve(32);
    const auto json_of = [](const Built& b, const char* extra = "") { return blas_json(b.va, b.tris, extra); };

    // one triangle, five triangles
    GeoIn one;
    one.verts = {{-1, -1, 0.5f}, {1, -1, 0.5f}, {0, 1.5f, -0.25f}};
    keep.push_back(build_blas(e, "blas_one", {one}, false, true));
    GeoIn five = random_tris(rng, 5, 4.0f);
    keep.push_back(build_blas(e, "blas_five", {five}, false, true));
    // an indexed R16 grid with a 16-byte stride: TRI1 pairs; then BOX16
    const GeoIn g12 = grid(12, 4.0f, 1, 16);
    keep.push_back(build_blas(e, "blas_grid_paired", {g12}, false, true));
    keep.push_back(build_blas(e, "blas_grid_box16", {g12}, true, true));
    // random triangles: Morton keys from arbitrary floats; 5000 takes the radix sort
    keep.push_back(build_blas(e, "blas_random_1000", {random_tris(rng, 1000, 5.0f)}, false, true));
    keep.push_back(build_blas(e, "blas_random_5000", {random_tris(rng, 5000, 5.0f)}, false, false));
    keep.push_back(build_blas(e, "blas_random_5000_box16", {random_tris(rng, 5000, 5.0f)}, true, true));
    // two geometries: a transform and an inactive (NaN) triangle; R32 indices over R32G32 vertices
    GeoIn ga = random_tris(rng, 40, 3.0f);
    ga.transform = true;
    const float m[12] = {2, 0, 0, 1, 0, 2, 0, -2, 0, 0, 2, 0.5f};
    std::memcpy(ga.m, m, sizeof m);
    ga.verts[7].x = std::numeric_limits<float>::quiet_NaN();
    GeoIn gb = grid(5, 3.0f, 2, 8);
    gb.xy_only = true;
    keep.push_back(build_blas(e, "blas_two_geometries", {ga, gb}, false, true));
    keep.push_back(build_blas(e, "blas_empty", {GeoIn{}}, false, true));
    // updates: built without pairs (ALLOW_UPDATE), then refitted in place and into another buffer
    GeoIn moving = grid(7, 3.0f, 2, 12);
    const Built before = build_blas(e, "blas_refit_a", {moving}, false, false);
    const std::string before_json = json_of(before);
    const std::vector<std::uint8_t> before_bytes(e.cpu + before.va, e.cpu + before.va + header_size(e.cpu + before.va));
    for (V3& v : moving.verts) v.z += 0.5f * v.x - 0.25f;
    const std::uint64_t other = e.alloc(before.layout.size, kFill);
    const Built into = build_blas(e, "blas_refit_into", {moving}, false, false, before.va, other);
    keep.push_back(build_blas(e, "blas_refit_b", {moving}, false, false, before.va, before.va));
    keep.push_back(into);
    if (!e.out_dir.empty()) {
        std::ofstream(e.out_dir + "/blas_refit_a.bin", std::ios::binary)
            .write(reinterpret_cast<const char*>(before_bytes.data()), std::streamsize(before_bytes.size()));
        std::ofstream(e.out_dir + "/blas_refit_a.json") << before_json;
    }

    // a copy (CLONE) and its postbuild size
    {
        const Built& src = keep[2];
        const std::uint64_t bytes = header_size(e.cpu + src.va);
        const std::uint64_t dst = e.alloc(src.layout.size, kFill), post = e.alloc(16, kFill);
        auto l = e.list();
        EXPECT(e.builder->record_copy(*l, e.base + src.va, e.base + dst, src.layout.size), "copy recorded");
        EXPECT(e.builder->record_postbuild(*l, e.base + dst, e.base + post), "postbuild recorded");
        EXPECT(e.run(*l), "copy ran");
        ref_copy(e.ref, src.va, dst, src.layout.size);
        e.ref.put(post, std::uint32_t(bytes));
        e.ref.put(post + 4, 0);
        same_bytes(e, "copy", dst, src.layout.size);
        same_bytes(e, "postbuild", post, 16);
        Built c = src;
        c.name = "blas_grid_copy";
        c.va = dst;
        keep.push_back(c);
        std::printf("copy: %llu bytes cloned, postbuild size %u\n", (unsigned long long)bytes,
                    *reinterpret_cast<std::uint32_t*>(e.cpu + post));
    }

    for (const Built& b : keep) {
        const bool box16 = b.layout.box16;
        const bool paired = b.name == "blas_grid_paired" || b.name == "blas_grid_box16" || b.name == "blas_grid_copy";
        std::string extra = std::string(", \"box16\": ") + (box16 ? "true" : "false");
        if (b.name.find("random_5000") != std::string::npos) extra += ", \"rays\": 40";
        if (paired) extra += ", \"pairs\": true";
        dump_case(e, b.name, b.va, json_of(b, extra.c_str()));
    }

    // a TLAS: translated, rotated and scaled instances; mask 0; no BLAS; a BLAS named by a title VA through the
    // table; one outside every range and past the bound (unreachable)
    const Built* grid_b = &keep[2];
    const Built* five_b = &keep[1];
    const Built* rnd_b = &keep[4];
    const Built* box16_b = &keep[3];
    std::vector<const Built*> blases = {grid_b, five_b, rnd_b, box16_b};
    std::vector<Inst> insts(7);
    const float ms[7][12] = {
        {1, 0, 0, -6, 0, 1, 0, 0, 0, 0, 1, 0},
        {0, -1, 0, 3, 1, 0, 0, 2, 0, 0, 1, 1},
        {0.5f, 0, 0, 0, 0, 0.5f, 0, 4, 0, 0, 0.5f, 0},
        {1, 0, 0, 0, 0, 1, 0, -5, 0, 0, 1, 0},
        {1, 0, 0, 5, 0, 0, -1, -4, 0, 1, 0, 0},
        {2, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, -3},
        {0, 0, 2, -2, 2, 0, 0, 5, 0, 2, 0, 3},
    };
    const int which[7] = {0, 1, 2, -1, 3, -1, 2};
    const std::uint32_t masks[7] = {0xff, 0x01, 0x00, 0xff, 0xff, 0xff, 0x80};
    const std::uint64_t title_va = 0x7f0012340000ull;
    struct Desc {
        float m[12];
        std::uint32_t id_mask, contrib;
        std::uint64_t blas;
    };
    static_assert(sizeof(Desc) == 64);
    std::vector<Desc> descs(7);
    for (int i = 0; i < 7; ++i) {
        std::memcpy(insts[i].m, ms[i], 48);
        insts[i].blas = which[i];
        insts[i].mask = masks[i];
        std::memcpy(descs[i].m, ms[i], 48);
        descs[i].id_mask = masks[i] << 24 | std::uint32_t(100 + i);
        descs[i].contrib = std::uint32_t(i);
        descs[i].blas = which[i] >= 0 ? blases[std::size_t(which[i])]->va : 0;
    }
    descs[4].blas = title_va + 0x100;                // through the table to blas_grid_box16
    descs[5].blas = 0x7e0000000000ull;               // outside every range, past the bound: no BLAS
    RefTable table;
    table.translate = true;
    table.bound = kArena;
    table.entries.push_back({title_va, title_va + 0x100 + box16_b->layout.size, box16_b->va - 0x100});
    const std::uint64_t table_va = e.upload(table.entries.data(), 24 * table.entries.size());
    const std::uint64_t descs_va = e.upload(descs.data(), descs.size() * 64);
    XdxrLayout tl;
    EXPECT(tl.compute(7, true, false), "tlas layout");
    const std::uint64_t tlas = e.alloc(tl.size, kFill), tscratch = e.alloc(tl.scratch, 0xab);
    XdxrBlasTable gt;
    gt.translate = true;
    gt.address = e.base + table_va;
    gt.count = 1;
    gt.bound = kArena;
    {
        auto l = e.list();
        EXPECT(e.builder->record_tlas(*l, tl, e.base + descs_va, e.base + tlas, e.base + tscratch, e.base, 0, &gt),
               "tlas recorded");
        EXPECT(e.run(*l), "tlas ran");
        Ref r(e.ref, tl, tlas);
        r.init();
        for (std::uint32_t i = 0; i < 7; ++i) r.instance(descs_va, i, table);
        r.finish();
        same_bytes(e, "tlas", tlas, tl.size);
        std::uint32_t rec4 = 0, rec5 = 0;
        std::memcpy(&rec4, e.cpu + tlas + tl.elements_off + 128 * 4 + 60, 4);
        std::memcpy(&rec5, e.cpu + tlas + tl.elements_off + 128 * 5 + 60, 4);
        EXPECT(std::uint64_t(rec4) << 8 == box16_b->va, "the table translated instance 4's BLAS address");
        EXPECT(rec5 == 0, "instance 5's BLAS is unreachable");
        std::printf("tlas: 7 instances, %u bytes (layout %u)\n", std::uint32_t(header_size(e.cpu + tlas)), tl.size);
    }
    {
        insts[5].blas = -1;
        std::string s = "{\"kind\": \"tlas\", \"address\": " + std::to_string(tlas) +
                        ", \"bias\": 0, \"rays\": 100, \"blas\": [";
        for (std::size_t i = 0; i < blases.size(); ++i) s += (i ? ", \"" : "\"") + blases[i]->name + "\"";
        s += "], \"instances\": [";
        for (int i = 0; i < 7; ++i) {
            s += i ? ", {\"transform\": [" : "{\"transform\": [";
            for (int k = 0; k < 12; ++k) s += (k ? ", " : "") + num(insts[i].m[k]);
            s += "], \"blas\": " + std::to_string(insts[i].blas) + ", \"mask\": " + std::to_string(insts[i].mask) + "}";
        }
        dump_case(e, "tlas_seven", tlas, s + "]}\n");
    }

    // traversal on the GPU
    if (trace && trace->status() == gpu::Status::ok) {
        gpu_trace(e, trace.get(), "trace blas_grid_paired", grid_b->va, rays_for(grid_b->tris, {0.31f, 0.17f, 6.0f}, 200, rng),
                  {grid_b}, nullptr);
        gpu_trace(e, trace.get(), "trace blas_grid_box16", box16_b->va, rays_for(box16_b->tris, {-0.23f, 0.29f, 5.0f}, 200, rng),
                  {box16_b}, nullptr);
        gpu_trace(e, trace.get(), "trace blas_random_1000", rnd_b->va, rays_for(rnd_b->tris, {0.4f, -0.3f, 9.0f}, 300, rng),
                  {rnd_b}, nullptr);
        gpu_trace(e, trace.get(), "trace blas_two_geometries", keep[7].va,
                  rays_for(keep[7].tris, {0.2f, 0.35f, 7.0f}, 200, rng), {&keep[7]}, nullptr);
        std::vector<Inst> reach = insts;
        reach[5].blas = -1;
        gpu_trace(e, trace.get(), "trace tlas_seven", tlas, rays_for(world_tris(blases, reach), {0.27f, 0.41f, 12.0f}, 400, rng),
                  blases, &reach);
    }

    std::printf("%s: %d failures, %llu builder dispatches\n", failures ? "FAIL" : "PASS", failures,
                (unsigned long long)e.builder->dispatches());
    return failures ? 1 : 0;
}
