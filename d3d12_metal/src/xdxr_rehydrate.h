// CPU rehydration of a dehydrated XDXR BVH4 bottom-level structure (the console's offline-built streams), as
// shaders_vk/translator/tools/bvh_rehydrate.py does it (the model leonida/docs/bvh.md 4a matched byte for byte with
// XboxBvhBuilder.dll). The output has the console's layout and size, (totalSizeIn64BNodes + 1) * 64 bytes, so it fits
// where the console rehydrates in place. Float steps follow the model: each operation in double, rounded to float.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

namespace leonida::xdxr_rehydrate {

enum class VertexFormat { r32g32b32_float, r32g32_float, r16g16b16a16_float, r16g16_float, r16g16b16a16_snorm,
                          r16g16_snorm, r16g16b16a16_sint };

struct Geometry {
    const std::uint8_t* vertices = nullptr;
    std::size_t vertex_bytes = 0;
    std::uint32_t stride = 12;
    VertexFormat format = VertexFormat::r32g32b32_float;
    const std::uint8_t* indices = nullptr;
    std::size_t index_bytes = 0;
    int index_type = 0;  // 0 none, 1 uint16, 2 uint32
    bool has_transform = false;
    float transform[12] = {};
};

namespace detail {

constexpr std::uint32_t kDehydrated = 0x01000000u, kUpdatable = 0x00040000u, kNoTransform = 0x007F7F7Fu;
constexpr std::uint32_t kInvalid = 0xFFFFFFFFu, kNan32 = 0x7FC00000u;
constexpr unsigned kTri0 = 0, kTri1 = 1, kBox16 = 4, kBox32 = 5;
constexpr double kHalfMinNormal = 6.103515625e-05;

inline float f32(double x) { return static_cast<float>(x); }
inline std::uint32_t bits32(double x) {
    const float f = static_cast<float>(x);
    std::uint32_t b;
    std::memcpy(&b, &f, 4);
    return b;
}
inline double from_bits32(std::uint64_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b);
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline double min_num(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return a <= b ? a : b;
}
inline double max_num(double a, double b) {
    if (a != a) return b;
    if (b != b) return a;
    return a >= b ? a : b;
}
inline double half_to_float(std::uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const double sign = (h & 0x8000) ? -1.0 : 1.0;
    if (e == 0) return sign * std::ldexp(double(m), -24);
    if (e == 31) return m ? std::nan("") : sign * INFINITY;
    return sign * std::ldexp(double(m | 1024), e - 25);
}
// Round half to even, overflow to infinity (struct.pack('<e') with the model's OverflowError fallback).
inline std::uint16_t float_to_half(double x) {
    if (x != x) return 0x7E00;
    const std::uint16_t sign = std::signbit(x) ? 0x8000 : 0;
    double a = std::fabs(x);
    if (std::isinf(a)) return sign | 0x7C00;
    if (a == 0.0) return sign;
    int e;
    std::frexp(a, &e);  // a = f * 2^e, f in [0.5, 1)
    int exp = e - 1;    // a = g * 2^exp, g in [1, 2)
    if (exp < -14) exp = -14;
    const double scaled = std::ldexp(a, 10 - exp);
    double r = std::nearbyint(scaled);
    std::uint32_t mant = static_cast<std::uint32_t>(r);
    if (mant >= 2048) {
        mant >>= 1;
        ++exp;
    }
    if (mant < 1024) return sign | static_cast<std::uint16_t>(mant);
    if (exp > 15) return sign | 0x7C00;
    return sign | static_cast<std::uint16_t>(((exp + 15) << 10) | (mant & 1023));
}
inline std::uint16_t half_down(double x) {
    if (x != x) return float_to_half(x);
    const std::uint64_t b = bits32(x);
    double y;
    if (x < 0.0) {
        y = min_num(from_bits32((b + 0x1FFF) & ~std::uint64_t(0x1FFF)), -kHalfMinNormal);
    } else {
        y = from_bits32(b & ~std::uint64_t(0x1FFF));
        if (y < kHalfMinNormal) y = 0.0;
    }
    return float_to_half(y);
}
inline std::uint16_t half_up(double x) {
    if (x != x) return float_to_half(x);
    const std::uint64_t b = bits32(x);
    double y;
    if (x > 0.0) {
        y = max_num(from_bits32((b + 0x1FFF) & ~std::uint64_t(0x1FFF)), kHalfMinNormal);
    } else {
        y = from_bits32(b & ~std::uint64_t(0x1FFF));
        if (y > -kHalfMinNormal) y = 0.0;
    }
    return float_to_half(y);
}

struct Header {
    std::uint32_t flags, size_units, crc32, num_elements;
    float bounds[6];
    std::uint32_t offset_to_nodes, prim_remap_word, root, offset_to_elements, offset_to_parents, compression;
    std::uint64_t total_bytes() const { return (std::uint64_t(size_units) + 1) * 64; }
    std::uint64_t kept_header_bytes() const {
        std::uint64_t n;
        if (prim_remap_word) {
            n = offset_to_parents;
        } else {
            const std::uint64_t k = (flags >> 20) & 15;
            n = 16 * (9 * k * k + 4);
        }
        return (n + 15) & ~std::uint64_t(15);
    }
    std::uint32_t parent_entry(std::uint32_t node_offset) const {
        const std::uint32_t unit = (node_offset - offset_to_elements) >> 6;
        return offset_to_parents + 4 * unit;
    }
    bool stored_parent_entry(std::uint32_t node_offset, std::uint64_t size, std::uint32_t& entry) const {
        entry = parent_entry(node_offset);
        return entry >= 64 && std::uint64_t(entry) + 4 <= std::min<std::uint64_t>(offset_to_elements, size);
    }
};

struct Frame {
    bool on = false;
    double r[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    double t[3] = {0, 0, 0}, s[3] = {1, 1, 1};

    explicit Frame(const Header& h) {
        const std::uint32_t word = h.compression;
        on = word != kNoTransform;
        rotation((word >> 24) & 0x3F);
        if ((word >> 30) & 1)
            for (int a = 0; a < 3; ++a) {
                const double lo = h.bounds[a], hi = h.bounds[a + 3];
                if (lo > 0.0 || hi < 0.0) t[a] = f32(double(f32(lo + hi)) * 0.5);
            }
        if ((word >> 31) & 1)
            for (int a = 0; a < 3; ++a) s[a] = from_bits32(std::uint64_t((word >> (8 * a)) & 0xFF) << 23);
    }
    void rotation(unsigned index) {
        const double pi = 3.14159265358979323846;
        const double c[5] = {1.0, std::cos(pi / 8), std::cos(pi / 4), std::cos(3 * pi / 8), 0.0};
        const unsigned ix = index & 3, iy = (index >> 2) & 3, iz = (index >> 4) & 3;
        const double cx = f32(c[ix]), sx = f32(c[4 - ix]), cy = f32(c[iy]), sy = f32(c[4 - iy]), cz = f32(c[iz]),
                     sz = f32(c[4 - iz]);
        const double rx[3][3] = {{1.0, 0.0, 0.0}, {0.0, cx, sx}, {0.0, -sx, cx}};
        const double ry[3][3] = {{cy, 0.0, -sy}, {0.0, 1.0, 0.0}, {sy, 0.0, cy}};
        const double rz[3][3] = {{cz, sz, 0.0}, {-sz, cz, 0.0}, {0.0, 0.0, 1.0}};
        double tmp[3][3];
        mul(ry, rx, tmp);
        mul(rz, tmp, r);
    }
    static void mul(const double a[3][3], const double b[3][3], double out[3][3]) {
        for (int row = 0; row < 3; ++row)
            for (int col = 0; col < 3; ++col) {
                double acc = 0.0;
                for (int m = 0; m < 3; ++m) acc = f32(acc + double(f32(a[row][m] * b[m][col])));
                out[row][col] = acc;
            }
    }
    void apply(double v[3]) const {
        if (!on) return;
        double out[3];
        for (int row = 0; row < 3; ++row) {
            double acc = f32(r[row][0] * v[0]);
            acc = f32(r[row][1] * v[1] + acc);
            acc = f32(r[row][2] * v[2] + acc);
            out[row] = f32(double(f32(acc - t[row])) * s[row]);
        }
        v[0] = out[0];
        v[1] = out[1];
        v[2] = out[2];
    }
};

class Rehydrator {
public:
    Rehydrator(std::span<const std::uint8_t> src, std::span<std::uint8_t> dst, std::span<const Geometry> geos,
               bool object_space)
        : src_(src), dst_(dst), geos_(geos), object_space_(object_space) {}
    const char* run();

private:
    std::span<const std::uint8_t> src_;
    std::span<std::uint8_t> dst_;
    std::span<const Geometry> geos_;
    bool object_space_ = false;
    Header h_{};
    double lo_[3] = {INFINITY, INFINITY, INFINITY}, hi_[3] = {-INFINITY, -INFINITY, -INFINITY};
    void grow(const double v[3]) {
        for (int a = 0; a < 3; ++a) {
            lo_[a] = std::min(lo_[a], v[a]);
            hi_[a] = std::max(hi_[a], v[a]);
        }
    }

    template <class T>
    bool rd(std::span<const std::uint8_t> s, std::uint64_t at, T& out) const {
        if (at > s.size() || s.size() - at < sizeof(T)) return false;
        std::memcpy(&out, s.data() + at, sizeof(T));
        return true;
    }
    template <class T>
    bool wr(std::uint64_t at, const T& v) {
        if (at > dst_.size() || dst_.size() - at < sizeof(T)) return false;
        std::memcpy(dst_.data() + at, &v, sizeof(T));
        return true;
    }
    bool u24(std::uint64_t at, std::uint32_t& out) const {
        if (at > src_.size() || src_.size() - at < 3) return false;
        out = src_[at] | (std::uint32_t(src_[at + 1]) << 8) | (std::uint32_t(src_[at + 2]) << 16);
        return true;
    }
    bool triangle(const Geometry& g, std::uint32_t prim, std::uint32_t idx[3]) const {
        if (g.index_type == 0) {
            const std::uint64_t first = 3ull * prim;
            if (first + 2 > 0xffffffffull) return false;
            for (int k = 0; k < 3; ++k) idx[k] = std::uint32_t(first + k);
            return true;
        }
        const std::uint64_t size = g.index_type == 1 ? 2 : 4, at = 3ull * size * prim;
        if (at + 3 * size > g.index_bytes) return false;
        for (int k = 0; k < 3; ++k) {
            if (size == 2) {
                std::uint16_t v;
                std::memcpy(&v, g.indices + at + 2 * k, 2);
                idx[k] = v;
            } else {
                std::memcpy(&idx[k], g.indices + at + 4 * k, 4);
            }
        }
        return true;
    }
    static double snorm(std::int16_t v) { return v == -32768 ? -1.0 : double(v) / 32767.0; }
    bool vertex(const Geometry& g, std::uint32_t i, double out[3]) const {
        const std::uint64_t at = std::uint64_t(i) * g.stride;
        std::size_t need = 12;
        switch (g.format) {
        case VertexFormat::r32g32_float: case VertexFormat::r16g16b16a16_float:
        case VertexFormat::r16g16b16a16_snorm: case VertexFormat::r16g16b16a16_sint: need = 8; break;
        case VertexFormat::r16g16_float: case VertexFormat::r16g16_snorm: need = 4; break;
        default: break;
        }
        if (at > g.vertex_bytes || g.vertex_bytes - at < need) return false;
        const std::uint8_t* p = g.vertices + at;
        float f[3] = {0, 0, 0};
        std::int16_t s[4] = {0, 0, 0, 0};
        std::uint16_t hv[4] = {0, 0, 0, 0};
        switch (g.format) {
        case VertexFormat::r32g32b32_float: std::memcpy(f, p, 12); for (int k = 0; k < 3; ++k) out[k] = f[k]; break;
        case VertexFormat::r32g32_float: std::memcpy(f, p, 8); out[0] = f[0]; out[1] = f[1]; out[2] = 0.0; break;
        case VertexFormat::r16g16b16a16_float:
            std::memcpy(hv, p, 8);
            for (int k = 0; k < 3; ++k) out[k] = half_to_float(hv[k]);
            break;
        case VertexFormat::r16g16_float:
            std::memcpy(hv, p, 4);
            out[0] = half_to_float(hv[0]); out[1] = half_to_float(hv[1]); out[2] = 0.0;
            break;
        case VertexFormat::r16g16b16a16_snorm:
            std::memcpy(s, p, 8);
            for (int k = 0; k < 3; ++k) out[k] = f32(snorm(s[k]));
            break;
        case VertexFormat::r16g16_snorm:
            std::memcpy(s, p, 4);
            out[0] = f32(snorm(s[0])); out[1] = f32(snorm(s[1])); out[2] = 0.0;
            break;
        case VertexFormat::r16g16b16a16_sint:
            std::memcpy(s, p, 8);
            for (int k = 0; k < 3; ++k) out[k] = s[k];
            break;
        }
        if (g.has_transform) {
            const float* m = g.transform;
            double r[3];
            for (int row = 0; row < 3; ++row) {
                double acc = f32(double(m[4 * row]) * out[0]);
                acc = f32(double(m[4 * row + 1]) * out[1] + acc);
                acc = f32(double(m[4 * row + 2]) * out[2] + acc);
                r[row] = f32(acc + double(m[4 * row + 3]));
            }
            for (int k = 0; k < 3; ++k) out[k] = r[k];
        }
        return true;
    }
    const char* write_leaves(const Frame& frame);
    bool node_bounds(std::uint32_t ptr, double out[6]) const;
    const char* write_box_groups(std::uint32_t start, std::uint32_t count, bool wide);
};

inline const char* Rehydrator::write_leaves(const Frame& frame) {
    static constexpr int kSlotOfOrder[3] = {2, 0, 1};
    std::uint32_t remaining = h_.num_elements, chunk = 0;
    while (remaining > 0) {
        const std::uint32_t c = std::min<std::uint32_t>(2048, remaining);
        const std::uint64_t base = std::uint64_t(h_.offset_to_elements) + std::uint64_t(chunk) * (1u << 17);
        if (base + 11ull * c > src_.size()) return "a leaf chunk runs past the structure";
        for (std::uint32_t i = 0; i < c; ++i) {
            std::uint32_t gi = 0, prim0 = 0, prim1 = 0;
            u24(base + 3ull * i, gi);
            const std::uint8_t flags = src_[base + 3ull * c + i];
            u24(base + 4ull * c + 3ull * i, prim0);
            u24(base + 7ull * c + 3ull * i, prim1);
            const std::uint8_t order = src_[base + 10ull * c + i];
            if (gi >= geos_.size()) return "a leaf names a geometry the description does not have";
            const Geometry& g = geos_[gi];
            std::uint32_t idx[3];
            if (!triangle(g, prim0, idx)) return "a leaf's triangle is past its index buffer";
            double tri[3][3];
            for (int k = 0; k < 3; ++k) {
                if (!vertex(g, idx[k], tri[k])) return "a leaf's vertex is past its vertex buffer";
                if (!object_space_) frame.apply(tri[k]);
                grow(tri[k]);
            }
            const bool second = prim1 != 0xFFFFFF;
            double fourth[3];
            if (second) {
                std::uint32_t j[3];
                if (!triangle(g, prim1, j)) return "a leaf's second triangle is past its index buffer";
                const std::uint32_t pick = (order & 0x20) ? j[0] : (order & 0x80) ? j[1] : j[2];
                if (!vertex(g, pick, fourth)) return "a leaf's fourth vertex is past its vertex buffer";
                if (!object_space_) frame.apply(fourth);
                grow(fourth);
            }
            const int a = order & 3, b = (order >> 2) & 3, which[3] = {a, b, (a ^ 3) - b};
            std::uint32_t slots[12];
            bool set[3] = {false, false, false};
            for (int k = 0; k < 3; ++k) {
                if (which[k] < 0 || which[k] > 2) return "a leaf's vertex order is not a permutation";
                const int slot = kSlotOfOrder[which[k]];
                for (int x = 0; x < 3; ++x) slots[3 * slot + x] = bits32(tri[k][x]);
                set[slot] = true;
            }
            if (!set[0] || !set[1] || !set[2]) return "a leaf's vertex order is not a permutation";
            for (int x = 0; x < 3; ++x) slots[9 + x] = second ? bits32(fourth[x]) : kNan32;
            const std::uint64_t out = base + 64ull * i;
            const std::uint32_t meta[4] = {(gi << 8) | flags, prim0, second ? prim1 : kInvalid,
                                           std::uint32_t(order & 0xF) | ((std::uint32_t(order) << 4) & 0xF00)};
            if (!wr(out, slots) || !wr(out + 48, meta)) return "a leaf lands past the structure";
        }
        remaining -= c;
        ++chunk;
    }
    return nullptr;
}

inline bool Rehydrator::node_bounds(std::uint32_t ptr, double out[6]) const {
    const unsigned kind = ptr & 7;
    const std::uint64_t at = std::uint64_t(ptr >> 3) << 6;
    std::span<const std::uint8_t> d(dst_.data(), dst_.size());
    double pts[4][3];
    int n = 0;
    if (kind == kTri0) {
        float v[12];
        std::uint32_t meta = 0;
        if (!rd(d, at, v) || !rd(d, at + 48, meta)) return false;
        n = (meta & 0x80) ? 4 : 3;
        for (int p = 0; p < n; ++p)
            for (int x = 0; x < 3; ++x) pts[p][x] = v[3 * p + x];
    } else if (kind == kTri1) {
        float v[9];
        if (!rd(d, at + 12, v)) return false;
        n = 3;
        for (int p = 0; p < 3; ++p)
            for (int x = 0; x < 3; ++x) pts[p][x] = v[3 * p + x];
    } else if (kind == kBox32) {
        float f[24];
        if (!rd(d, at + 16, f)) return false;
        for (int a = 0; a < 3; ++a) {
            out[a] = f[a];
            out[3 + a] = f[3 + a];
        }
        for (int s = 1; s < 4; ++s)
            for (int a = 0; a < 3; ++a) {
                out[a] = min_num(out[a], f[6 * s + a]);
                out[3 + a] = max_num(out[3 + a], f[6 * s + 3 + a]);
            }
        return true;
    } else if (kind == kBox16) {
        std::uint16_t h[24];
        if (!rd(d, at + 16, h)) return false;
        for (int c = 0; c < 6; ++c) {
            std::uint16_t best = h[c];
            for (int s = 1; s < 4; ++s) {
                const std::uint16_t cand = h[6 * s + c];
                const double x = half_to_float(best), y = half_to_float(cand);
                if (x != x || (y == y && (c < 3 ? y < x : y > x))) best = cand;
            }
            out[c] = half_to_float(best);
        }
        return true;
    } else {
        const double fmax = 3.4028234663852886e38;
        for (int a = 0; a < 3; ++a) {
            out[a] = fmax;
            out[3 + a] = -fmax;
        }
        return true;
    }
    for (int a = 0; a < 3; ++a) out[a] = out[3 + a] = pts[0][a];
    for (int p = 1; p < n; ++p)
        for (int a = 0; a < 3; ++a) {
            out[a] = min_num(out[a], pts[p][a]);
            out[3 + a] = max_num(out[3 + a], pts[p][a]);
        }
    return true;
}

inline const char* Rehydrator::write_box_groups(std::uint32_t start, std::uint32_t count, bool wide) {
    const std::uint64_t node_size = wide ? 128 : 64, group_bytes = wide ? (1u << 13) : (1u << 12);
    for (std::uint32_t g = 0; g * 64ull < count; ++g) {
        const std::uint32_t n = std::min<std::uint32_t>(64, count - g * 64);
        const std::uint64_t base = std::uint64_t(h_.offset_to_nodes) + start + g * group_bytes;
        std::uint32_t words[64];
        std::uint64_t total_children = 0;
        for (std::uint32_t t = 0; t < n; ++t) {
            if (!rd(src_, base + 4ull * t, words[t])) return "a box group runs past the structure";
            total_children += words[t] >> 24;
        }
        std::uint64_t child_at = base + 4ull * n, value_at = base + 4ull * (n + total_children);
        for (std::uint32_t t = 0; t < n; ++t) {
            const std::uint32_t kids = words[t] >> 24, mask = words[t] & 0xFFFFFF;
            if (kids > 4) return "a box node with more than four children";
            std::uint32_t children[4] = {kInvalid, kInvalid, kInvalid, kInvalid};
            for (std::uint32_t k = 0; k < kids; ++k)
                if (!rd(src_, child_at + 4ull * k, children[k])) return "a box group runs past the structure";
            child_at += 4ull * kids;
            double comps32[24];
            std::uint16_t comps16[24];
            for (std::uint32_t slot = 0; slot < 4; ++slot) {
                if (slot < kids) {
                    double b[6];
                    if (!node_bounds(children[slot], b)) return "a box child lies past the structure";
                    for (int c = 0; c < 6; ++c) {
                        comps32[6 * slot + c] = b[c];
                        comps16[6 * slot + c] = c < 3 ? half_down(b[c]) : half_up(b[c]);
                    }
                } else {
                    for (int c = 0; c < 6; ++c) {
                        comps32[6 * slot + c] = c < 3 ? 3.4028234663852886e38 : -3.4028234663852886e38;
                        comps16[6 * slot + c] = c < 3 ? 0x7C00 : 0xFC00;
                    }
                }
            }
            for (int bit = 0; bit < 24 && !object_space_; ++bit) {
                if (!((mask >> bit) & 1)) continue;
                if (wide) {
                    float v;
                    if (!rd(src_, value_at, v)) return "a box override runs past the structure";
                    comps32[bit] = v;
                    value_at += 4;
                } else {
                    std::uint16_t v;
                    if (!rd(src_, value_at, v)) return "a box override runs past the structure";
                    comps16[bit] = v;
                    value_at += 2;
                }
            }
            const std::uint64_t at = base + t * node_size;
            if (!wr(at, children)) return "a box node lands past the structure";
            if (wide) {
                std::uint32_t body[28] = {};
                for (int c = 0; c < 24; ++c) body[c] = bits32(comps32[c]);
                if (!wr(at + 16, body)) return "a box node lands past the structure";
            } else if (!wr(at + 16, comps16)) {
                return "a box node lands past the structure";
            }
            const std::uint32_t me = std::uint32_t((at >> 6) << 3) | (wide ? kBox32 : kBox16);
            for (std::uint32_t child : children) {
                if ((child & 6) == 4 || ((child & 7) == kTri0 && (h_.flags & kUpdatable))) {
                    std::uint32_t entry = 0;
                    if (h_.stored_parent_entry(std::uint32_t((child >> 3) << 6), dst_.size(), entry)) wr(entry, me);
                }
            }
        }
    }
    return nullptr;
}

inline const char* Rehydrator::run() {
    if (!rd(src_, 0, h_)) return "no header";
    if (!(h_.flags & kDehydrated)) return "the dehydrated flag is not set";
    const std::uint64_t total = h_.total_bytes();
    if (src_.size() < total || dst_.size() < total) return "the structure is shorter than its header declares";
    src_ = src_.first(total);
    dst_ = dst_.first(total);
    std::memset(dst_.data(), 0, total);
    const std::uint64_t kept = h_.kept_header_bytes();
    if (kept > total) return "the kept header bytes run past the structure";
    std::memcpy(dst_.data(), src_.data(), kept);
    wr(0, std::uint32_t(h_.flags & ~kDehydrated));
    if (object_space_) wr(60, std::uint32_t(0));
    std::uint32_t entry = 0;
    if (h_.stored_parent_entry(std::uint32_t((h_.root >> 3) << 6), total, entry)) wr(entry, kInvalid);
    if (const char* why = write_leaves(Frame(h_))) return why;
    if (object_space_) {
        // The header's sceneBounds are the geometry's box in this space (bvh.md 4a check 1): the right decode meets
        // them within ~2e-7 of the extent, a wrong one is off by 5.7e-4 or more.
        double extent = 0.0;
        for (int a = 0; a < 3; ++a) {
            if (!(h_.bounds[a] <= h_.bounds[a + 3])) return "unordered header bounds";
            extent = std::max(extent, double(h_.bounds[a + 3]) - h_.bounds[a]);
        }
        const double tol = 1e-4 * extent + 1e-6;
        for (int a = 0; a < 3; ++a)
            if (!(std::fabs(lo_[a] - h_.bounds[a]) <= tol && std::fabs(hi_[a] - h_.bounds[a + 3]) <= tol))
                return "leaves that do not match the header's bounds";
    }
    const unsigned root_kind = h_.root & 7;
    if (root_kind == kBox16 || root_kind == kBox32) {
        std::uint32_t count = 0;
        if (!rd(src_, total - 4, count)) return "no level table";
        const std::uint64_t table_bytes = 4 + 8ull * count;
        if (table_bytes > total || total - table_bytes < 64) return "the level table does not fit";
        const std::uint64_t table = total - table_bytes;
        std::uint32_t prev = 0;
        for (std::uint32_t lv = 0; lv < count; ++lv) {
            std::uint32_t b32 = 0, b16 = 0;
            rd(src_, table + 8ull * lv, b32);
            rd(src_, table + 8ull * lv + 4, b16);
            if (b32 < prev || b16 < b32 || (b32 - prev) % 128 || (b16 - b32) % 64)
                return "the level table is out of order";
            if (const char* why = write_box_groups(prev, (b32 - prev) / 128, true)) return why;
            if (const char* why = write_box_groups(b32, (b16 - b32) / 64, false)) return why;
            prev = b16;
        }
    }
    return nullptr;
}

}  // namespace detail

// Rehydrates `src` (the dehydrated structure from its header on) into `dst` (at least as large). Null on success,
// else why not; `dst` is then not a structure. `object_space`: the leaves stay in the geometry's space (no
// compressionParams frame, which the layer's TLAS instances do not fold in; the header says none) and the stored box
// overrides, which are in the frame and only ever tighten a slot, are left out: same layout and size, boxes exact.
inline const char* rehydrate(std::span<const std::uint8_t> src, std::span<std::uint8_t> dst,
                             std::span<const Geometry> geometries, bool object_space = false) {
    return detail::Rehydrator(src, dst, geometries, object_space).run();
}

}  // namespace leonida::xdxr_rehydrate
