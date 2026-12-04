#include "check.h"
#include "downmix.h"
#include "kernels.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

using namespace gta6rt::audio_out;
namespace dsp = gta6rt::dsp;

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 16);
    }
    uint32_t below(uint32_t n) { return n ? next() % n : 0; }
    bool chance(uint32_t pct) { return below(100) < pct; }
    float unit() { return static_cast<float>(next() & 0xFFFFFF) / 8388608.0f - 1.0f; }
    float sample(bool wild) {
        if (wild && chance(2)) {
            const float odd[] = {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN(), -0.0f, 1e-42f, 3.0e38f, -3.0e38f, 2.5e30f};
            return odd[below(8)];
        }
        return chance(5) ? 0.0f : unit();
    }
    float gain() {
        const float plain[] = {0.0f, 1.0f, 1.0f, 0.5f, 0.25f, 0.70710678f};
        return chance(50) ? plain[below(6)] : (unit() + 1.0f) * 0.5f;
    }
};

uint64_t g_compared = 0;

bool same(const float* a, const float* b, size_t n) {
    g_compared += n;
    for (size_t i = 0; i < n; ++i) {
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        if (std::memcmp(a + i, b + i, 4) != 0) return false;
    }
    return true;
}

void fill(Rng& r, std::vector<float>& v, bool wild) {
    for (float& x : v) x = r.sample(wild);
}

void test_mix_add() {
    Rng r(11);
    for (uint32_t ic = 1; ic <= 8; ++ic) {
        for (uint32_t oc = 1; oc <= 8; ++oc) {
            const Matrix mx = build_matrix(layout_from_mask(0, ic), layout_from_mask(0, oc));
            for (int round = 0; round < 24; ++round) {
                const uint32_t frames = 1 + r.below(700);
                std::vector<float> in(static_cast<size_t>(frames) * ic), a(static_cast<size_t>(frames) * oc), b;
                fill(r, in, round % 3 == 2);
                fill(r, a, false);
                b = a;
                float gains[kMaxChannels];
                for (float& g : gains) g = r.gain();
                mix_add(mx, in.data(), gains, a.data(), frames, false);
                mix_add(mx, in.data(), gains, b.data(), frames, true);
                CHECK(same(a.data(), b.data(), a.size()), "mix_add %u->%u identity %d frames %u", ic, oc, mx.identity,
                      frames);
            }
        }
    }
}

void test_mix_ring() {
    Rng r(12);
    for (int round = 0; round < 600; ++round) {
        const uint32_t ic = 1 + r.below(8), oc = r.chance(50) ? ic : 1 + r.below(8);
        const Matrix mx = build_matrix(layout_from_mask(0, ic), layout_from_mask(0, oc));
        const uint32_t capacity = 480 + r.below(2000);
        const uint32_t frames = 1 + r.below(512);
        const uint32_t take = r.chance(30) ? r.below(frames + 1) : frames;
        const uint32_t at = r.below(capacity);
        std::vector<float> ring(static_cast<size_t>(capacity) * ic), scratch(static_cast<size_t>(frames) * ic);
        fill(r, ring, round % 4 == 3);
        std::vector<float> a(static_cast<size_t>(frames) * oc, 0.0f), b;
        if (r.chance(50))
            for (float& x : a) x = r.chance(50) ? 0.0f : r.unit();
        b = a;
        float gains[kMaxChannels];
        for (float& g : gains) g = r.gain();
        if (r.chance(5)) gains[r.below(ic)] = std::numeric_limits<float>::quiet_NaN();
        mix_ring(mx, ring.data(), capacity, at, take, frames, gains, a.data(), scratch.data(), false);
        mix_ring(mx, ring.data(), capacity, at, take, frames, gains, b.data(), scratch.data(), true);
        CHECK(same(a.data(), b.data(), a.size()), "mix_ring %u->%u frames %u take %u", ic, oc, frames, take);
    }
}

void test_limiter() {
    Rng r(13);
    for (int round = 0; round < 300; ++round) {
        const uint32_t ch = 1 + r.below(8), frames = 1 + r.below(2000);
        std::vector<float> a(static_cast<size_t>(frames) * ch), b;
        const float level = r.chance(40) ? 0.5f : 1.5f;
        for (float& x : a) x = r.unit() * level;
        if (r.chance(30)) a[r.below(static_cast<uint32_t>(a.size()))] = 4.0f;
        if (r.chance(10)) a[r.below(static_cast<uint32_t>(a.size()))] = std::numeric_limits<float>::quiet_NaN();
        if (r.chance(10)) a[r.below(static_cast<uint32_t>(a.size()))] = std::numeric_limits<float>::infinity();
        b = a;
        Limiter la, lb;
        la.configure(0.98f, 48000);
        lb.configure(0.98f, 48000);
        uint32_t na = 0, nb = 0;
        for (uint32_t done = 0; done < frames;) {
            const uint32_t n = std::min<uint32_t>(frames - done, 1 + r.below(512));
            na += la.process(a.data() + static_cast<size_t>(done) * ch, n, ch, false);
            nb += lb.process(b.data() + static_cast<size_t>(done) * ch, n, ch, true);
            done += n;
        }
        const float ga = la.gain(), gb = lb.gain();
        CHECK(na == nb && std::memcmp(&ga, &gb, 4) == 0 && same(a.data(), b.data(), a.size()),
              "limiter ch %u frames %u limited %u/%u", ch, frames, na, nb);
    }
}

void test_tap_copy() {
    Rng r(14);
    for (int round = 0; round < 200; ++round) {
        const uint32_t ch = 1 + r.below(8), tc = r.chance(70) ? ch : 1 + r.below(8);
        const uint32_t capacity = 100 + r.below(1000), frames = 1 + r.below(capacity);
        std::vector<float> in(static_cast<size_t>(frames) * ch), a(static_cast<size_t>(capacity) * tc, 7.0f), b;
        fill(r, in, false);
        b = a;
        const uint64_t at = r.next();
        tap_copy(a.data(), capacity, tc, at, in.data(), frames, ch, false);
        tap_copy(b.data(), capacity, tc, at, in.data(), frames, ch, true);
        CHECK(same(a.data(), b.data(), a.size()), "tap_copy ch %u tap %u", ch, tc);
    }
}

void test_kernels() {
    Rng r(15);
    for (int round = 0; round < 400; ++round) {
        const size_t n = 1 + r.below(600);
        const bool wild = round % 3 == 0;
        std::vector<float> x(n + 1), y(n), a(n), b(n);
        fill(r, x, wild);
        fill(r, y, false);
        const float g = r.chance(20) ? 1.0f : r.unit() * 2.0f;

        a = y;
        b = y;
        dsp::acc1(a.data(), x.data(), g, n, false);
        dsp::acc1(b.data(), x.data(), g, n, true);
        CHECK(same(a.data(), b.data(), n), "acc1");
        dsp::fma_acc(a.data(), x.data(), g, n, false);
        dsp::fma_acc(b.data(), x.data(), g, n, true);
        CHECK(same(a.data(), b.data(), n), "fma_acc");
        dsp::mul_to(a.data(), x.data(), g, n, false);
        dsp::mul_to(b.data(), x.data(), g, n, true);
        CHECK(same(a.data(), b.data(), n), "mul_to");
        dsp::add_to(a.data(), y.data(), n, false);
        dsp::add_to(b.data(), y.data(), n, true);
        CHECK(same(a.data(), b.data(), n), "add_to");
        dsp::scale(a.data(), g, n, false);
        dsp::scale(b.data(), g, n, true);
        CHECK(same(a.data(), b.data(), n), "scale");
        const bool fa = dsp::scale_check(a.data(), g, n, false), fb = dsp::scale_check(b.data(), g, n, true);
        CHECK(fa == fb && same(a.data(), b.data(), n), "scale_check");
        CHECK(dsp::all_finite(x.data(), n, false) == dsp::all_finite(x.data(), n, true), "all_finite");
        CHECK(dsp::block_quiet(x.data(), n, 0.98f, false) == dsp::block_quiet(x.data(), n, 0.98f, true), "block_quiet");
        const float t = (r.unit() + 1.0f) * 0.5f;
        dsp::lerp_seq(a.data(), x.data(), t, n, false);
        dsp::lerp_seq(b.data(), x.data(), t, n, true);
        CHECK(same(a.data(), b.data(), n), "lerp_seq");
        std::vector<uint32_t> k(n);
        std::vector<float> tt(n);
        for (size_t i = 0; i < n; ++i) {
            k[i] = r.below(static_cast<uint32_t>(n));
            tt[i] = (r.unit() + 1.0f) * 0.5f;
        }
        dsp::lerp_gather(a.data(), x.data(), k.data(), tt.data(), n, false);
        dsp::lerp_gather(b.data(), x.data(), k.data(), tt.data(), n, true);
        CHECK(same(a.data(), b.data(), n), "lerp_gather");

        const uint32_t ch = 1 + r.below(8);
        std::vector<float> inter(n * ch), pa(n * ch), pb(n * ch), oa(n * ch), ob(n * ch);
        fill(r, inter, wild);
        float* planes_a[8];
        float* planes_b[8];
        for (uint32_t c = 0; c < ch; ++c) {
            planes_a[c] = pa.data() + n * c;
            planes_b[c] = pb.data() + n * c;
        }
        dsp::deinterleave(inter.data(), ch, planes_a, n, false);
        dsp::deinterleave(inter.data(), ch, planes_b, n, true);
        CHECK(same(pa.data(), pb.data(), n * ch), "deinterleave ch %u", ch);
        float cv[8];
        for (float& v : cv) v = r.gain();
        dsp::interleave_scaled(oa.data(), planes_a, ch, g, cv, n, false);
        dsp::interleave_scaled(ob.data(), planes_b, ch, g, cv, n, true);
        CHECK(same(oa.data(), ob.data(), n * ch), "interleave_scaled ch %u", ch);

        const dsp::Pcm formats[] = {dsp::Pcm::U8, dsp::Pcm::S16, dsp::Pcm::S24, dsp::Pcm::S32, dsp::Pcm::F32};
        for (dsp::Pcm f : formats) {
            std::vector<uint8_t> raw(n * ch * dsp::pcm_bytes(f));
            for (uint8_t& v : raw) v = static_cast<uint8_t>(r.next());
            if (f == dsp::Pcm::F32) std::memcpy(raw.data(), inter.data(), raw.size());
            dsp::pcm_to_planar(raw.data(), f, ch, planes_a, n, false);
            dsp::pcm_to_planar(raw.data(), f, ch, planes_b, n, true);
            CHECK(same(pa.data(), pb.data(), n * ch), "pcm_to_planar format %d ch %u", static_cast<int>(f), ch);
        }
    }
}

}  // namespace

int main() {
    test_mix_add();
    test_mix_ring();
    test_limiter();
    test_tap_copy();
    test_kernels();
    std::printf("kernels (%s): %llu samples compared between the scalar and the kernel paths\n", dsp::simd_name(),
                static_cast<unsigned long long>(g_compared));
    return finish("audio_out_kernels_test");
}
