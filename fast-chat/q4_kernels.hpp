#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <new>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif

namespace sqw {

// ============================================================================
// 64-byte Aligned Buffer
// ============================================================================
template <typename T>
class AlignedBuffer {
public:
    AlignedBuffer() = default;
    ~AlignedBuffer() { reset(); }

    AlignedBuffer(const AlignedBuffer&) = delete;
    AlignedBuffer& operator=(const AlignedBuffer&) = delete;

    AlignedBuffer(AlignedBuffer&& o) noexcept : data_(o.data_), size_(o.size_) {
        o.data_ = nullptr;
        o.size_ = 0;
    }

    AlignedBuffer& operator=(AlignedBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            data_ = o.data_;
            size_ = o.size_;
            o.data_ = nullptr;
            o.size_ = 0;
        }
        return *this;
    }

    void allocate(size_t count) {
        reset();
        if (count == 0) return;
        size_t bytes = count * sizeof(T);
        size_t padded = (bytes + 63u) & ~static_cast<size_t>(63u);
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 64, padded) != 0 || !ptr) {
            throw std::bad_alloc();
        }
        data_ = static_cast<T*>(ptr);
        size_ = count;
    }

    void allocate_zero(size_t count) {
        allocate(count);
        if (data_ && count > 0) {
            std::memset(data_, 0, count * sizeof(T));
        }
    }

    void reset() {
        if (data_) {
            std::free(data_);
            data_ = nullptr;
            size_ = 0;
        }
    }

    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }
    size_t bytes() const { return size_ * sizeof(T); }

    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }

private:
    T* data_ = nullptr;
    size_t size_ = 0;
};

// ============================================================================
// Portable IEEE-754 FP16 -> FP32 Conversion
// ============================================================================
inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f16;
    std::memcpy(&f16, &h, sizeof(uint16_t));
    return static_cast<float>(f16);
#elif defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(float));
    return f;
#endif
}

inline void fp16_row_to_fp32(const uint16_t* src, float* dst, int n) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    for (; i + 8 <= n; i += 8) {
        float16x8_t h = vld1q_f16(reinterpret_cast<const __fp16*>(src + i));
        vst1q_f32(dst + i,     vcvt_f32_f16(vget_low_f16(h)));
        vst1q_f32(dst + i + 4, vcvt_f32_f16(vget_high_f16(h)));
    }
#elif defined(__AVX2__) && defined(__F16C__)
    for (; i + 8 <= n; i += 8) {
        __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(h));
    }
#endif
    for (; i < n; ++i) dst[i] = fp16_to_fp32(src[i]);
}

inline float dot_f16_f32(const uint16_t* wf16, const float* x, int n) {
    int i = 0;
#if defined(__aarch64__) && defined(__ARM_FP16_FORMAT_IEEE)
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
    float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        float16x8_t h0 = vld1q_f16(reinterpret_cast<const __fp16*>(wf16 + i));
        float16x8_t h1 = vld1q_f16(reinterpret_cast<const __fp16*>(wf16 + i + 8));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(x + i));
        a1 = vfmaq_f32(a1, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(x + i + 4));
        a2 = vfmaq_f32(a2, vcvt_f32_f16(vget_low_f16(h1)),  vld1q_f32(x + i + 8));
        a3 = vfmaq_f32(a3, vcvt_f32_f16(vget_high_f16(h1)), vld1q_f32(x + i + 12));
    }
    a0 = vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3));
    for (; i + 8 <= n; i += 8) {
        float16x8_t h0 = vld1q_f16(reinterpret_cast<const __fp16*>(wf16 + i));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_low_f16(h0)),  vld1q_f32(x + i));
        a0 = vfmaq_f32(a0, vcvt_f32_f16(vget_high_f16(h0)), vld1q_f32(x + i + 4));
    }
    float s = vaddvq_f32(a0);
#elif defined(__AVX2__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wf16 + i))),     _mm256_loadu_ps(x + i),     a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wf16 + i + 8))), _mm256_loadu_ps(x + i + 8), a1);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(a0), _mm256_extractf128_ps(a0, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    float s = _mm_cvtss_f32(s128);
#else
    float s = 0.0f;
#endif
    for (; i < n; ++i) s += fp16_to_fp32(wf16[i]) * x[i];
    return s;
}

// ============================================================================
// Fast Math & Vector Helpers (NEON / AVX2 / Scalar)
// ============================================================================
inline float fast_expf(float x) {
    if (x < -87.0f) return 0.0f;
    if (x > 88.0f) x = 88.0f;
    constexpr float INV_LN2 = 1.4426950408889634f;
    constexpr float LN2_HI  = 0.693359375f;
    constexpr float LN2_LO  = -2.12194440e-4f;
    float kf = std::nearbyintf(x * INV_LN2);
    int32_t k = static_cast<int32_t>(kf);
    float r = (x - kf * LN2_HI) - kf * LN2_LO;
    float p = 1.0f + r * (1.0f + r * (0.5f + r * (0.16666667f + r * (0.04166667f + r * (0.00833333f + r * 0.00138889f)))));
    uint32_t bits = static_cast<uint32_t>(k + 127) << 23;
    float pow2k;
    std::memcpy(&pow2k, &bits, sizeof(float));
    return p * pow2k;
}

#if defined(__aarch64__)
inline float32x4_t fast_expf_x4(float32x4_t x) {
    x = vmaxq_f32(vminq_f32(x, vdupq_n_f32(88.0f)), vdupq_n_f32(-87.0f));
    float32x4_t kf = vrndnq_f32(vmulq_n_f32(x, 1.4426950408889634f));
    int32x4_t k = vcvtq_s32_f32(kf);
    float32x4_t r = vfmsq_n_f32(vfmsq_n_f32(x, kf, 0.693359375f), kf, -2.12194440e-4f);
    float32x4_t p = vdupq_n_f32(0.00138889f);
    p = vfmaq_f32(vdupq_n_f32(0.00833333f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.04166667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.16666667f), p, r);
    p = vfmaq_f32(vdupq_n_f32(0.5f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t bits = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(bits));
}

inline float32x4_t fast_sigmoidf_x4(float32x4_t x) {
    return vdivq_f32(vdupq_n_f32(1.0f), vaddq_f32(vdupq_n_f32(1.0f), fast_expf_x4(vnegq_f32(x))));
}

inline float32x4_t fast_siluf_x4(float32x4_t x) {
    return vmulq_f32(x, fast_sigmoidf_x4(x));
}
#endif

inline float dot_f32(const float* a, const float* b, int n) {
    int i = 0;
#if defined(__aarch64__)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    float32x4_t acc2 = vdupq_n_f32(0.0f);
    float32x4_t acc3 = vdupq_n_f32(0.0f);
    for (; i + 16 <= n; i += 16) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),      vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4),  vld1q_f32(b + i + 4));
        acc2 = vfmaq_f32(acc2, vld1q_f32(a + i + 8),  vld1q_f32(b + i + 8));
        acc3 = vfmaq_f32(acc3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    acc0 = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float s = vaddvq_f32(acc0);
#elif defined(__AVX2__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s128 = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s128 = _mm_add_ps(s128, _mm_movehl_ps(s128, s128));
    s128 = _mm_add_ss(s128, _mm_shuffle_ps(s128, s128, 1));
    float s = _mm_cvtss_f32(s128);
#else
    float s = 0.0f;
#endif
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

inline void rms_norm_mul(const float* x, const float* w_eff, float* out, int n, float eps = 1e-6f) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    int i = 0;
#if defined(__aarch64__)
    float32x4_t vinv = vdupq_n_f32(inv);
    for (; i + 8 <= n; i += 8) {
        vst1q_f32(out + i,     vmulq_f32(vmulq_f32(vld1q_f32(x + i),     vinv), vld1q_f32(w_eff + i)));
        vst1q_f32(out + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(x + i + 4), vinv), vld1q_f32(w_eff + i + 4)));
    }
#elif defined(__AVX2__)
    __m256 vinv = _mm256_set1_ps(inv);
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vinv), _mm256_loadu_ps(w_eff + i)));
    }
#endif
    for (; i < n; ++i) out[i] = x[i] * inv * w_eff[i];
}

// ============================================================================
// Q4_G64 (4.5 bpw affine group-64 weights + Q15 activation)
// ============================================================================
struct BlockQ4G64 {
    uint8_t  qs[32];
    uint16_t scale_f16;
    uint16_t min_f16;
};
static_assert(sizeof(BlockQ4G64) == 36, "BlockQ4G64 must be exactly 36 bytes");

struct alignas(64) BlockQ8G64 {
#if defined(__aarch64__)
    int8_t hi_even[32];
    int8_t hi_odd[32];
    int8_t lo_even[32];
    int8_t lo_odd[32];
#else
    int16_t q_even[32];
    int16_t q_odd[32];
#endif
    float scale;        // max(|x|) / 32511.0f
    float xsum;         // exact FP32 sum(x[0..63])
    float pad[14];
};
static_assert(sizeof(BlockQ8G64) == 192, "BlockQ8G64 must be 192 bytes");

inline void quantize_x_q8_g64(const float* x, BlockQ8G64* out, int cols) {
    constexpr float Q15_MAX = 32511.0f;
    const int ng = cols >> 6;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 6);
        BlockQ8G64& dst = out[g];
#if defined(__aarch64__)
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 8) {
            float32x4_t a = vld1q_f32(xg + i);
            float32x4_t b = vld1q_f32(xg + i + 4);
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(a));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(b));
            vsum0 = vaddq_f32(vsum0, a);
            vsum1 = vaddq_f32(vsum1, b);
        }
        float max_abs = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        float xsum    = vaddvq_f32(vaddq_f32(vsum0, vsum1));
        float sc      = max_abs * (1.0f / Q15_MAX);
        float inv_sc  = (max_abs > 1e-12f) ? (Q15_MAX / max_abs) : 0.0f;
        dst.scale = sc;
        dst.xsum  = xsum;

        const float32x4_t vinv = vdupq_n_f32(inv_sc);
        const int32x4_t vmin = vdupq_n_s32(-32512);
        const int32x4_t vmax = vdupq_n_s32(32511);
        const int16x8_t v128 = vdupq_n_s16(128);

        int8x16_t hi_v[4], lo_v[4];
        for (int k = 0; k < 4; ++k) {
            const float* p = xg + k * 16;
            int32x4_t q0 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 0),  vinv)), vmin), vmax);
            int32x4_t q1 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 4),  vinv)), vmin), vmax);
            int32x4_t q2 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 8),  vinv)), vmin), vmax);
            int32x4_t q3 = vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vld1q_f32(p + 12), vinv)), vmin), vmax);
            int16x8_t v0 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
            int16x8_t v1 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
            int16x8_t h0 = vshrq_n_s16(vaddq_s16(v0, v128), 8);
            int16x8_t h1 = vshrq_n_s16(vaddq_s16(v1, v128), 8);
            int16x8_t l0 = vsubq_s16(v0, vshlq_n_s16(h0, 8));
            int16x8_t l1 = vsubq_s16(v1, vshlq_n_s16(h1, 8));
            hi_v[k] = vcombine_s8(vmovn_s16(h0), vmovn_s16(h1));
            lo_v[k] = vcombine_s8(vmovn_s16(l0), vmovn_s16(l1));
        }
        vst1q_s8(dst.hi_even + 0,  vuzp1q_s8(hi_v[0], hi_v[1]));
        vst1q_s8(dst.hi_odd  + 0,  vuzp2q_s8(hi_v[0], hi_v[1]));
        vst1q_s8(dst.hi_even + 16, vuzp1q_s8(hi_v[2], hi_v[3]));
        vst1q_s8(dst.hi_odd  + 16, vuzp2q_s8(hi_v[2], hi_v[3]));
        vst1q_s8(dst.lo_even + 0,  vuzp1q_s8(lo_v[0], lo_v[1]));
        vst1q_s8(dst.lo_odd  + 0,  vuzp2q_s8(lo_v[0], lo_v[1]));
        vst1q_s8(dst.lo_even + 16, vuzp1q_s8(lo_v[2], lo_v[3]));
        vst1q_s8(dst.lo_odd  + 16, vuzp2q_s8(lo_v[2], lo_v[3]));
#elif defined(__AVX2__)
        __m256 vmax = _mm256_setzero_ps(), vsum = _mm256_setzero_ps();
        const __m256 sign_mask = _mm256_set1_ps(-0.0f);
        for (int i = 0; i < 64; i += 8) {
            __m256 v = _mm256_loadu_ps(xg + i);
            vmax = _mm256_max_ps(vmax, _mm256_andnot_ps(sign_mask, v));
            vsum = _mm256_add_ps(vsum, v);
        }
        __m128 vm128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        vm128 = _mm_max_ps(vm128, _mm_movehl_ps(vm128, vm128));
        vm128 = _mm_max_ss(vm128, _mm_shuffle_ps(vm128, vm128, 1));
        float max_abs = _mm_cvtss_f32(vm128);

        __m128 vs128 = _mm_add_ps(_mm256_castps256_ps128(vsum), _mm256_extractf128_ps(vsum, 1));
        vs128 = _mm_add_ps(vs128, _mm_movehl_ps(vs128, vs128));
        vs128 = _mm_add_ss(vs128, _mm_shuffle_ps(vs128, vs128, 1));
        float xsum = _mm_cvtss_f32(vs128);

        float sc     = max_abs * (1.0f / Q15_MAX);
        float inv_sc = (max_abs > 1e-12f) ? (Q15_MAX / max_abs) : 0.0f;
        dst.scale = sc;
        dst.xsum  = xsum;
        for (int i = 0; i < 32; ++i) {
            dst.q_even[i] = static_cast<int16_t>(std::max(-32512.0f, std::min(Q15_MAX, std::nearbyintf(xg[2 * i]     * inv_sc))));
            dst.q_odd[i]  = static_cast<int16_t>(std::max(-32512.0f, std::min(Q15_MAX, std::nearbyintf(xg[2 * i + 1] * inv_sc))));
        }
#else
        float max_abs = 0.0f, xsum = 0.0f;
        for (int i = 0; i < 64; ++i) { max_abs = std::max(max_abs, std::fabs(xg[i])); xsum += xg[i]; }
        float sc = max_abs * (1.0f / Q15_MAX);
        float inv_sc = (max_abs > 1e-12f) ? (Q15_MAX / max_abs) : 0.0f;
        dst.scale = sc; dst.xsum = xsum;
        for (int i = 0; i < 32; ++i) {
            dst.q_even[i] = static_cast<int16_t>(std::max(-32512.0f, std::min(Q15_MAX, std::nearbyintf(xg[2 * i]     * inv_sc))));
            dst.q_odd[i]  = static_cast<int16_t>(std::max(-32512.0f, std::min(Q15_MAX, std::nearbyintf(xg[2 * i + 1] * inv_sc))));
        }
#endif
    }
}

inline float q4_g64_row_dot(const BlockQ4G64* row, const BlockQ8G64* xq, int ng) {
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const BlockQ4G64& b = row[g];
        const BlockQ8G64& x = xq[g];
        uint8x16_t b0 = vld1q_u8(b.qs), b1 = vld1q_u8(b.qs + 16);
        int8x16_t q0e = vreinterpretq_s8_u8(vandq_u8(b0, mask0f));
        int8x16_t q0o = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
        int8x16_t q1e = vreinterpretq_s8_u8(vandq_u8(b1, mask0f));
        int8x16_t q1o = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));

        int32x4_t shi = vdotq_s32(vdupq_n_s32(0), q0e, vld1q_s8(x.hi_even));
        shi = vdotq_s32(shi, q0o, vld1q_s8(x.hi_odd));
        shi = vdotq_s32(shi, q1e, vld1q_s8(x.hi_even + 16));
        shi = vdotq_s32(shi, q1o, vld1q_s8(x.hi_odd + 16));
        int32x4_t slo = vdotq_s32(vdupq_n_s32(0), q0e, vld1q_s8(x.lo_even));
        slo = vdotq_s32(slo, q0o, vld1q_s8(x.lo_odd));
        slo = vdotq_s32(slo, q1e, vld1q_s8(x.lo_even + 16));
        slo = vdotq_s32(slo, q1o, vld1q_s8(x.lo_odd + 16));

        int32_t idot = vaddvq_s32(vaddq_s32(vshlq_n_s32(shi, 8), slo));
        acc += static_cast<float>(idot) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
    }
    return acc;
#elif defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const BlockQ4G64& b = row[g];
        const BlockQ8G64& x = xq[g];
        __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs));
        __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs + 16));
        __m256i s = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(b0, mask0f)),
                                      _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_even)));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f)),
                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_odd))));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(b1, mask0f)),
                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_even + 16))));
        s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f)),
                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_odd + 16))));
        __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 8));
        s128 = _mm_add_epi32(s128, _mm_srli_si128(s128, 4));
        acc += static_cast<float>(_mm_cvtsi128_si32(s128)) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
    }
    return acc;
#else
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const BlockQ4G64& b = row[g];
        const BlockQ8G64& x = xq[g];
        int32_t idot = 0;
        for (int i = 0; i < 32; ++i) idot += (b.qs[i] & 0x0F) * x.q_even[i] + (b.qs[i] >> 4) * x.q_odd[i];
        acc += static_cast<float>(idot) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
    }
    return acc;
#endif
}

template <bool ADD_TO_OUT = false>
inline void q4_g64_matvec_range(
    const BlockQ4G64* W, const BlockQ8G64* xq, float* out, int r_begin, int r_end, int ng) {
    int r = r_begin;
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; r + 4 <= r_end; r += 4) {
        const BlockQ4G64* row0 = W + static_cast<size_t>(r + 0) * ng;
        const BlockQ4G64* row1 = W + static_cast<size_t>(r + 1) * ng;
        const BlockQ4G64* row2 = W + static_cast<size_t>(r + 2) * ng;
        const BlockQ4G64* row3 = W + static_cast<size_t>(r + 3) * ng;
        float32x4_t acc = ADD_TO_OUT ? vld1q_f32(out + r) : vdupq_n_f32(0.0f);

        for (int g = 0; g < ng; ++g) {
            const BlockQ8G64& x = xq[g];
            int8x16_t he0 = vld1q_s8(x.hi_even),      ho0 = vld1q_s8(x.hi_odd);
            int8x16_t he1 = vld1q_s8(x.hi_even + 16), ho1 = vld1q_s8(x.hi_odd + 16);
            int8x16_t le0 = vld1q_s8(x.lo_even),      lo0 = vld1q_s8(x.lo_odd);
            int8x16_t le1 = vld1q_s8(x.lo_even + 16), lo1 = vld1q_s8(x.lo_odd + 16);

            auto dot_row = [&](const BlockQ4G64& b) -> int32x4_t {
                uint8x16_t b0 = vld1q_u8(b.qs), b1 = vld1q_u8(b.qs + 16);
                int8x16_t q0e = vreinterpretq_s8_u8(vandq_u8(b0, mask0f));
                int8x16_t q0o = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
                int8x16_t q1e = vreinterpretq_s8_u8(vandq_u8(b1, mask0f));
                int8x16_t q1o = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
                int32x4_t shi = vdotq_s32(vdupq_n_s32(0), q0e, he0);
                shi = vdotq_s32(shi, q0o, ho0); shi = vdotq_s32(shi, q1e, he1); shi = vdotq_s32(shi, q1o, ho1);
                int32x4_t slo = vdotq_s32(vdupq_n_s32(0), q0e, le0);
                slo = vdotq_s32(slo, q0o, lo0); slo = vdotq_s32(slo, q1e, le1); slo = vdotq_s32(slo, q1o, lo1);
                return vaddq_s32(vshlq_n_s32(shi, 8), slo);
            };
            int32x4_t sum4 = vpaddq_s32(vpaddq_s32(dot_row(row0[g]), dot_row(row1[g])),
                                        vpaddq_s32(dot_row(row2[g]), dot_row(row3[g])));
            alignas(16) uint16_t sm_h[8] = {
                row0[g].scale_f16, row1[g].scale_f16, row2[g].scale_f16, row3[g].scale_f16,
                row0[g].min_f16,   row1[g].min_f16,   row2[g].min_f16,   row3[g].min_f16
            };
            float16x8_t vh = vld1q_f16(reinterpret_cast<const __fp16*>(sm_h));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(sum4), vmulq_n_f32(vcvt_f32_f16(vget_low_f16(vh)), x.scale));
            acc = vfmaq_f32(acc, vcvt_f32_f16(vget_high_f16(vh)), vdupq_n_f32(x.xsum));
        }
        vst1q_f32(out + r, acc);
    }
#elif defined(__AVX2__)
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    auto hsum256 = [](__m256i v) -> int32_t {
        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
        return _mm_cvtsi128_si32(s);
    };
    for (; r + 4 <= r_end; r += 4) {
        const BlockQ4G64* row0 = W + static_cast<size_t>(r + 0) * ng;
        const BlockQ4G64* row1 = W + static_cast<size_t>(r + 1) * ng;
        const BlockQ4G64* row2 = W + static_cast<size_t>(r + 2) * ng;
        const BlockQ4G64* row3 = W + static_cast<size_t>(r + 3) * ng;
        float acc0 = ADD_TO_OUT ? out[r + 0] : 0.0f, acc1 = ADD_TO_OUT ? out[r + 1] : 0.0f;
        float acc2 = ADD_TO_OUT ? out[r + 2] : 0.0f, acc3 = ADD_TO_OUT ? out[r + 3] : 0.0f;
        for (int g = 0; g < ng; ++g) {
            const BlockQ8G64& x = xq[g];
            __m256i xe0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_even));
            __m256i xo0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_odd));
            __m256i xe1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_even + 16));
            __m256i xo1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(x.q_odd + 16));
            auto dot1 = [&](const BlockQ4G64& b) -> float {
                __m128i b0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs));
                __m128i b1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(b.qs + 16));
                __m256i s = _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(b0, mask0f)), xe0);
                s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b0, 4), mask0f)), xo0));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(b1, mask0f)), xe1));
                s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_cvtepu8_epi16(_mm_and_si128(_mm_srli_epi16(b1, 4), mask0f)), xo1));
                return static_cast<float>(hsum256(s)) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
            };
            acc0 += dot1(row0[g]); acc1 += dot1(row1[g]); acc2 += dot1(row2[g]); acc3 += dot1(row3[g]);
        }
        out[r + 0] = acc0; out[r + 1] = acc1; out[r + 2] = acc2; out[r + 3] = acc3;
    }
#endif
    for (; r < r_end; ++r) {
        float v = q4_g64_row_dot(W + static_cast<size_t>(r) * ng, xq, ng);
        if constexpr (ADD_TO_OUT) out[r] += v;
        else out[r] = v;
    }
}

} // namespace sqw
