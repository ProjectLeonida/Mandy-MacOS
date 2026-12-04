#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__SSE2__)
#include <emmintrin.h>
#if defined(__FMA__)
#include <immintrin.h>
#endif
#define GTA6RT_DSP_SSE2 1
#define GTA6RT_DSP_SIMD 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define GTA6RT_DSP_NEON 1
#define GTA6RT_DSP_SIMD 1
#else
#define GTA6RT_DSP_SIMD 0
#endif

namespace gta6rt::dsp {

inline bool env_switch(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] == '1' && v[1] == '\0';
}

inline const char* simd_name() {
#if defined(GTA6RT_DSP_SSE2)
    return "sse2";
#elif defined(GTA6RT_DSP_NEON)
    return "neon";
#else
    return "scalar";
#endif
}

inline float madd(float acc, float a, float b) {
#if defined(GTA6RT_DSP_NEON) || defined(__FMA__)
    return __builtin_fmaf(a, b, acc);
#else
    return acc + a * b;
#endif
}

#if defined(GTA6RT_DSP_SSE2)

using vf = __m128;
using vm = __m128;
inline vf vload(const float* p) { return _mm_loadu_ps(p); }
inline void vstore(float* p, vf v) { _mm_storeu_ps(p, v); }
inline vf vsplat(float x) { return _mm_set1_ps(x); }
inline vf vset4(float a, float b, float c, float d) { return _mm_setr_ps(a, b, c, d); }
inline vf vadd(vf a, vf b) { return _mm_add_ps(a, b); }
inline vf vsub(vf a, vf b) { return _mm_sub_ps(a, b); }
inline vf vmul(vf a, vf b) { return _mm_mul_ps(a, b); }
inline vf vmadd(vf acc, vf a, vf b) {
#if defined(__FMA__)
    return _mm_fmadd_ps(a, b, acc);
#else
    return _mm_add_ps(acc, _mm_mul_ps(a, b));
#endif
}
inline vf vzip_lo(vf a, vf b) { return _mm_unpacklo_ps(a, b); }
inline vf vzip_hi(vf a, vf b) { return _mm_unpackhi_ps(a, b); }
inline vf vuzp_even(vf a, vf b) { return _mm_shuffle_ps(a, b, _MM_SHUFFLE(2, 0, 2, 0)); }
inline vf vuzp_odd(vf a, vf b) { return _mm_shuffle_ps(a, b, _MM_SHUFFLE(3, 1, 3, 1)); }
inline vm vm_none() { return _mm_setzero_ps(); }
inline vm vm_nonfinite(vm acc, vf y) {
    const vf d = _mm_sub_ps(y, y);
    return _mm_or_ps(acc, _mm_cmpunord_ps(d, d));
}
inline vm vm_above(vm acc, vf y, vf limit) {
    const vf a = _mm_andnot_ps(_mm_set1_ps(-0.0f), y);
    return _mm_or_ps(acc, _mm_cmpnle_ps(a, limit));
}
inline bool vm_any(vm m) { return _mm_movemask_ps(m) != 0; }

inline void s16_run(const uint8_t* src, float* dst, size_t n) {
    const __m128 k = _mm_set1_ps(1.0f / 32768.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 2));
        const __m128i lo = _mm_srai_epi32(_mm_unpacklo_epi16(v, v), 16);
        const __m128i hi = _mm_srai_epi32(_mm_unpackhi_epi16(v, v), 16);
        _mm_storeu_ps(dst + i, _mm_mul_ps(_mm_cvtepi32_ps(lo), k));
        _mm_storeu_ps(dst + i + 4, _mm_mul_ps(_mm_cvtepi32_ps(hi), k));
    }
    for (; i < n; ++i) {
        int16_t x;
        std::memcpy(&x, src + i * 2, 2);
        dst[i] = static_cast<float>(x) * (1.0f / 32768.0f);
    }
}

inline void s16_pair(const uint8_t* src, float* l, float* r, size_t n) {
    const __m128 k = _mm_set1_ps(1.0f / 32768.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 4));
        const __m128i a = _mm_srai_epi32(_mm_slli_epi32(v, 16), 16);
        const __m128i b = _mm_srai_epi32(v, 16);
        _mm_storeu_ps(l + i, _mm_mul_ps(_mm_cvtepi32_ps(a), k));
        _mm_storeu_ps(r + i, _mm_mul_ps(_mm_cvtepi32_ps(b), k));
    }
    for (; i < n; ++i) {
        int16_t x[2];
        std::memcpy(x, src + i * 4, 4);
        l[i] = static_cast<float>(x[0]) * (1.0f / 32768.0f);
        r[i] = static_cast<float>(x[1]) * (1.0f / 32768.0f);
    }
}

inline void s32_run(const uint8_t* src, float* dst, size_t n) {
    const __m128 k = _mm_set1_ps(1.0f / 2147483648.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 4));
        _mm_storeu_ps(dst + i, _mm_mul_ps(_mm_cvtepi32_ps(v), k));
    }
    for (; i < n; ++i) {
        int32_t x;
        std::memcpy(&x, src + i * 4, 4);
        dst[i] = static_cast<float>(x) * (1.0f / 2147483648.0f);
    }
}

inline void u8_run(const uint8_t* src, float* dst, size_t n) {
    const __m128 k = _mm_set1_ps(1.0f / 128.0f);
    const __m128 bias = _mm_set1_ps(128.0f);
    const __m128i z = _mm_setzero_si128();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m128i v = _mm_unpacklo_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i)), z);
        const __m128i lo = _mm_unpacklo_epi16(v, z);
        const __m128i hi = _mm_unpackhi_epi16(v, z);
        _mm_storeu_ps(dst + i, _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(lo), bias), k));
        _mm_storeu_ps(dst + i + 4, _mm_mul_ps(_mm_sub_ps(_mm_cvtepi32_ps(hi), bias), k));
    }
    for (; i < n; ++i) dst[i] = (static_cast<float>(src[i]) - 128.0f) * (1.0f / 128.0f);
}

inline vf vload_bytes(const uint8_t* p) { return _mm_loadu_ps(reinterpret_cast<const float*>(p)); }

#elif defined(GTA6RT_DSP_NEON)

using vf = float32x4_t;
using vm = uint32x4_t;
inline vf vload(const float* p) { return vld1q_f32(p); }
inline void vstore(float* p, vf v) { vst1q_f32(p, v); }
inline vf vsplat(float x) { return vdupq_n_f32(x); }
inline vf vset4(float a, float b, float c, float d) {
    vf v = vdupq_n_f32(a);
    v = vsetq_lane_f32(b, v, 1);
    v = vsetq_lane_f32(c, v, 2);
    return vsetq_lane_f32(d, v, 3);
}
inline vf vadd(vf a, vf b) { return vaddq_f32(a, b); }
inline vf vsub(vf a, vf b) { return vsubq_f32(a, b); }
inline vf vmul(vf a, vf b) { return vmulq_f32(a, b); }
inline vf vmadd(vf acc, vf a, vf b) { return vfmaq_f32(acc, a, b); }
inline vf vzip_lo(vf a, vf b) { return vzip1q_f32(a, b); }
inline vf vzip_hi(vf a, vf b) { return vzip2q_f32(a, b); }
inline vf vuzp_even(vf a, vf b) { return vuzp1q_f32(a, b); }
inline vf vuzp_odd(vf a, vf b) { return vuzp2q_f32(a, b); }
inline vm vm_none() { return vdupq_n_u32(0); }
inline vm vm_nonfinite(vm acc, vf y) {
    const vf d = vsubq_f32(y, y);
    return vorrq_u32(acc, vmvnq_u32(vceqq_f32(d, d)));
}
inline vm vm_above(vm acc, vf y, vf limit) { return vorrq_u32(acc, vmvnq_u32(vcleq_f32(vabsq_f32(y), limit))); }
inline bool vm_any(vm m) { return vmaxvq_u32(m) != 0; }

inline void s16_run(const uint8_t* src, float* dst, size_t n) {
    const float32x4_t k = vdupq_n_f32(1.0f / 32768.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const int16x8_t v = vreinterpretq_s16_u8(vld1q_u8(src + i * 2));
        vst1q_f32(dst + i, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))), k));
        vst1q_f32(dst + i + 4, vmulq_f32(vcvtq_f32_s32(vmovl_high_s16(v)), k));
    }
    for (; i < n; ++i) {
        int16_t x;
        std::memcpy(&x, src + i * 2, 2);
        dst[i] = static_cast<float>(x) * (1.0f / 32768.0f);
    }
}

inline void s16_pair(const uint8_t* src, float* l, float* r, size_t n) {
    const float32x4_t k = vdupq_n_f32(1.0f / 32768.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const int32x4_t v = vreinterpretq_s32_u8(vld1q_u8(src + i * 4));
        const int32x4_t a = vshrq_n_s32(vshlq_n_s32(v, 16), 16);
        const int32x4_t b = vshrq_n_s32(v, 16);
        vst1q_f32(l + i, vmulq_f32(vcvtq_f32_s32(a), k));
        vst1q_f32(r + i, vmulq_f32(vcvtq_f32_s32(b), k));
    }
    for (; i < n; ++i) {
        int16_t x[2];
        std::memcpy(x, src + i * 4, 4);
        l[i] = static_cast<float>(x[0]) * (1.0f / 32768.0f);
        r[i] = static_cast<float>(x[1]) * (1.0f / 32768.0f);
    }
}

inline void s32_run(const uint8_t* src, float* dst, size_t n) {
    const float32x4_t k = vdupq_n_f32(1.0f / 2147483648.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const int32x4_t v = vreinterpretq_s32_u8(vld1q_u8(src + i * 4));
        vst1q_f32(dst + i, vmulq_f32(vcvtq_f32_s32(v), k));
    }
    for (; i < n; ++i) {
        int32_t x;
        std::memcpy(&x, src + i * 4, 4);
        dst[i] = static_cast<float>(x) * (1.0f / 2147483648.0f);
    }
}

inline void u8_run(const uint8_t* src, float* dst, size_t n) {
    const float32x4_t k = vdupq_n_f32(1.0f / 128.0f);
    const float32x4_t bias = vdupq_n_f32(128.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const uint16x8_t v = vmovl_u8(vld1_u8(src + i));
        const float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(v)));
        const float32x4_t hi = vcvtq_f32_u32(vmovl_high_u16(v));
        vst1q_f32(dst + i, vmulq_f32(vsubq_f32(lo, bias), k));
        vst1q_f32(dst + i + 4, vmulq_f32(vsubq_f32(hi, bias), k));
    }
    for (; i < n; ++i) dst[i] = (static_cast<float>(src[i]) - 128.0f) * (1.0f / 128.0f);
}

inline vf vload_bytes(const uint8_t* p) { return vreinterpretq_f32_u8(vld1q_u8(p)); }

#endif

enum class Pcm : uint8_t { U8, S16, S24, S32, F32 };

inline uint32_t pcm_bytes(Pcm f) {
    switch (f) {
    case Pcm::U8: return 1;
    case Pcm::S16: return 2;
    case Pcm::S24: return 3;
    default: return 4;
    }
}

inline void pcm_strided(const uint8_t* src, Pcm f, size_t stride, float* dst, size_t n) {
    switch (f) {
    case Pcm::U8:
        for (size_t i = 0; i < n; ++i) dst[i] = (static_cast<float>(src[i * stride]) - 128.0f) * (1.0f / 128.0f);
        break;
    case Pcm::S16:
        for (size_t i = 0; i < n; ++i) {
            int16_t x;
            std::memcpy(&x, src + i * stride, 2);
            dst[i] = static_cast<float>(x) * (1.0f / 32768.0f);
        }
        break;
    case Pcm::S24:
        for (size_t i = 0; i < n; ++i) {
            const uint8_t* q = src + i * stride;
            const int32_t x = static_cast<int32_t>((static_cast<uint32_t>(q[0]) << 8) |
                                                   (static_cast<uint32_t>(q[1]) << 16) |
                                                   (static_cast<uint32_t>(q[2]) << 24)) >>
                              8;
            dst[i] = static_cast<float>(x) * (1.0f / 8388608.0f);
        }
        break;
    case Pcm::S32:
        for (size_t i = 0; i < n; ++i) {
            int32_t x;
            std::memcpy(&x, src + i * stride, 4);
            dst[i] = static_cast<float>(x) * (1.0f / 2147483648.0f);
        }
        break;
    case Pcm::F32:
        for (size_t i = 0; i < n; ++i) std::memcpy(dst + i, src + i * stride, 4);
        break;
    }
}

inline void pcm_to_planar(const uint8_t* src, Pcm f, uint32_t ch, float* const* dst, size_t n, bool simd) {
#if GTA6RT_DSP_SIMD
    if (simd && ch == 1) {
        switch (f) {
        case Pcm::S16: s16_run(src, dst[0], n); return;
        case Pcm::S32: s32_run(src, dst[0], n); return;
        case Pcm::U8: u8_run(src, dst[0], n); return;
        case Pcm::F32: std::memcpy(dst[0], src, n * 4); return;
        default: break;
        }
    }
    if (simd && ch == 2 && f == Pcm::S16) {
        s16_pair(src, dst[0], dst[1], n);
        return;
    }
    if (simd && ch == 2 && f == Pcm::F32) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const vf a = vload_bytes(src + i * 8), b = vload_bytes(src + i * 8 + 16);
            vstore(dst[0] + i, vuzp_even(a, b));
            vstore(dst[1] + i, vuzp_odd(a, b));
        }
        for (; i < n; ++i) {
            std::memcpy(dst[0] + i, src + i * 8, 4);
            std::memcpy(dst[1] + i, src + i * 8 + 4, 4);
        }
        return;
    }
#else
    (void)simd;
#endif
    const size_t bytes = pcm_bytes(f);
    for (uint32_t c = 0; c < ch; ++c) pcm_strided(src + c * bytes, f, bytes * ch, dst[c], n);
}

inline void lerp_gather(float* out, const float* in, const uint32_t* k, const float* t, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        for (; i + 4 <= n; i += 4) {
            const float* p0 = in + k[i];
            const float* p1 = in + k[i + 1];
            const float* p2 = in + k[i + 2];
            const float* p3 = in + k[i + 3];
            const vf a = vset4(p0[0], p1[0], p2[0], p3[0]);
            const vf b = vset4(p0[1], p1[1], p2[1], p3[1]);
            vstore(out + i, vmadd(a, vsub(b, a), vload(t + i)));
        }
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) {
        const float a = in[k[i]];
        out[i] = madd(a, in[k[i] + 1] - a, t[i]);
    }
}

inline void lerp_seq(float* out, const float* in, float t, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vt = vsplat(t);
        for (; i + 4 <= n; i += 4) {
            const vf a = vload(in + i);
            vstore(out + i, vmadd(a, vsub(vload(in + i + 1), a), vt));
        }
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) out[i] = madd(in[i], in[i + 1] - in[i], t);
}

inline bool all_finite(const float* x, size_t n, bool simd) {
    size_t i = 0;
    bool fin = true;
#if GTA6RT_DSP_SIMD
    if (simd) {
        vm bad = vm_none();
        for (; i + 4 <= n; i += 4) bad = vm_nonfinite(bad, vload(x + i));
        fin = !vm_any(bad);
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) fin = fin && std::isfinite(x[i]);
    return fin;
}

inline bool scale_check(float* x, float g, size_t n, bool simd) {
    size_t i = 0;
    bool fin = true;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vg = vsplat(g);
        vm bad = vm_none();
        for (; i + 4 <= n; i += 4) {
            const vf y = vmul(vload(x + i), vg);
            vstore(x + i, y);
            bad = vm_nonfinite(bad, y);
        }
        fin = !vm_any(bad);
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) {
        x[i] *= g;
        fin = fin && std::isfinite(x[i]);
    }
    return fin;
}

inline void scale(float* x, float g, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vg = vsplat(g);
        for (; i + 4 <= n; i += 4) vstore(x + i, vmul(vload(x + i), vg));
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) x[i] *= g;
}

inline void acc1(float* o, const float* x, float m, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vg = vsplat(m);
        for (; i + 4 <= n; i += 4) vstore(o + i, vadd(vload(o + i), vmul(vload(x + i), vg)));
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) {
        const float p = x[i] * m;
        o[i] += p;
    }
}

inline void mul_to(float* t, const float* x, float m, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vg = vsplat(m);
        for (; i + 4 <= n; i += 4) vstore(t + i, vmul(vload(x + i), vg));
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) t[i] = x[i] * m;
}

inline void fma_acc(float* t, const float* x, float m, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vg = vsplat(m);
        for (; i + 4 <= n; i += 4) vstore(t + i, vmadd(vload(t + i), vload(x + i), vg));
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) t[i] = madd(t[i], x[i], m);
}

inline void add_to(float* o, const float* t, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        for (; i + 4 <= n; i += 4) vstore(o + i, vadd(vload(o + i), vload(t + i)));
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) o[i] += t[i];
}

inline void interleave_scaled(float* out, const float* const* p, uint32_t ch, float vol, const float* cv, size_t n,
                              bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd && ch == 1) {
        const vf vv = vsplat(vol), c0 = vsplat(cv[0]);
        for (; i + 4 <= n; i += 4) vstore(out + i, vmul(vmul(vload(p[0] + i), vv), c0));
    } else if (simd && ch == 2) {
        const vf vv = vsplat(vol), c0 = vsplat(cv[0]), c1 = vsplat(cv[1]);
        for (; i + 4 <= n; i += 4) {
            const vf l = vmul(vmul(vload(p[0] + i), vv), c0);
            const vf r = vmul(vmul(vload(p[1] + i), vv), c1);
            vstore(out + i * 2, vzip_lo(l, r));
            vstore(out + i * 2 + 4, vzip_hi(l, r));
        }
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i)
        for (uint32_t c = 0; c < ch; ++c) out[i * ch + c] = p[c][i] * vol * cv[c];
}

inline void deinterleave(const float* in, uint32_t ch, float* const* p, size_t n, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd && ch == 2) {
        for (; i + 4 <= n; i += 4) {
            const vf a = vload(in + i * 2), b = vload(in + i * 2 + 4);
            vstore(p[0] + i, vuzp_even(a, b));
            vstore(p[1] + i, vuzp_odd(a, b));
        }
    }
#else
    (void)simd;
#endif
    if (ch == 1) {
        std::memcpy(p[0], in, n * sizeof(float));
        return;
    }
    for (; i < n; ++i)
        for (uint32_t c = 0; c < ch; ++c) p[c][i] = in[i * ch + c];
}

inline void mix_gain(float* out, const float* in, const float* gains, uint32_t ch, size_t frames, bool simd) {
    const size_t n = frames * ch;
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd && ch <= 8) {
        float pat[32];
        for (uint32_t k = 0; k < 4 * ch; ++k) pat[k] = gains[k % ch];
        uint32_t ph = 0;
        for (; i + 4 <= n; i += 4) {
            vstore(out + i, vmadd(vload(out + i), vload(in + i), vload(pat + 4 * ph)));
            if (++ph == ch) ph = 0;
        }
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i) out[i] = madd(out[i], in[i], gains[i % ch]);
}

inline void mix_matrix(float* out, uint32_t oc, const float* in, uint32_t ic, const float* g, size_t stride,
                       size_t frames, bool simd) {
    size_t f = 0;
    const uint32_t fused_from = ic & ~3u;
#if GTA6RT_DSP_SIMD
    if (simd && ic <= 8 && oc <= 8) {
        for (; f + 4 <= frames; f += 4) {
            const float* s = in + f * ic;
            vf x[8];
            if (ic == 1) {
                x[0] = vload(s);
            } else if (ic == 2) {
                const vf a = vload(s), b = vload(s + 4);
                x[0] = vuzp_even(a, b);
                x[1] = vuzp_odd(a, b);
            } else {
                for (uint32_t c = 0; c < ic; ++c) x[c] = vset4(s[c], s[ic + c], s[2 * ic + c], s[3 * ic + c]);
            }
            vf acc[8];
            for (uint32_t o = 0; o < oc; ++o) {
                const float* row = g + o * stride;
                vf a = vmul(x[0], vsplat(row[0]));
                for (uint32_t c = 1; c < ic; ++c)
                    a = c >= fused_from ? vmadd(a, x[c], vsplat(row[c])) : vadd(a, vmul(x[c], vsplat(row[c])));
                acc[o] = a;
            }
            float* d = out + f * oc;
            if (oc == 1) {
                vstore(d, vadd(vload(d), acc[0]));
            } else if (oc == 2) {
                vstore(d, vadd(vload(d), vzip_lo(acc[0], acc[1])));
                vstore(d + 4, vadd(vload(d + 4), vzip_hi(acc[0], acc[1])));
            } else {
                float t[8][4];
                for (uint32_t o = 0; o < oc; ++o) vstore(t[o], acc[o]);
                for (uint32_t k = 0; k < 4; ++k)
                    for (uint32_t o = 0; o < oc; ++o) d[k * oc + o] += t[o][k];
            }
        }
    }
#else
    (void)simd;
#endif
    for (; f < frames; ++f) {
        const float* src = in + f * ic;
        float* dst = out + f * oc;
        for (uint32_t o = 0; o < oc; ++o) {
            const float* row = g + o * stride;
            float acc = 0.0f;
            for (uint32_t i = 0; i < ic; ++i) {
                if (i >= fused_from) {
                    acc = madd(acc, row[i], src[i]);
                } else {
                    const float p = row[i] * src[i];
                    acc += p;
                }
            }
            dst[o] += acc;
        }
    }
}

inline bool block_quiet(const float* x, size_t n, float limit, bool simd) {
    size_t i = 0;
#if GTA6RT_DSP_SIMD
    if (simd) {
        const vf vl = vsplat(limit);
        vm bad = vm_none();
        for (; i + 4 <= n; i += 4) bad = vm_above(bad, vload(x + i), vl);
        if (vm_any(bad)) return false;
    }
#else
    (void)simd;
#endif
    for (; i < n; ++i)
        if (!(std::fabs(x[i]) <= limit)) return false;
    return true;
}

}  // namespace gta6rt::dsp
