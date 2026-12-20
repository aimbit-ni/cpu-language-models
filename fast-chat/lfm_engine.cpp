// Standalone C++20 ARM NEON pure-CPU inference engine for LiquidAI LFM2.5 hybrid conv + GQA models.

#include "q4_kernels.hpp"
#include "thread_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace lfm {

using sqw::AlignedBuffer;
using sqw::BlockQ4G64;
using sqw::BlockQ8G64;
using sqw::dot_f16_f32;
using sqw::dot_f32;
using sqw::fast_expf;
using sqw::fast_siluf_x4;
using sqw::fp16_row_to_fp32;
using sqw::fp16_to_fp32;
using sqw::q4_g64_matvec_range;
using sqw::q4_g64_row_dot;
using sqw::quantize_x_q8_g64;
using sqw::rms_norm_mul;
#if defined(__aarch64__)
using sqw::fast_expf_x4;
#endif

// Fast single-width Q8 (int8, 64-elem group) for 2.5x faster 4x4 register-tiled Batch Prefill & Cascade Catch-Up!
struct alignas(16) FastQ8G64 {
    int8_t q_even[32];
    int8_t q_odd[32];
    float  scale;
    float  xsum;
    float  pad_[2];
};

inline void quantize_x_fast_q8_g64(const float* x, FastQ8G64* out, int cols) {
    const int ng = cols >> 6;
    for (int g = 0; g < ng; ++g) {
        const float* xg = x + (g << 6);
        FastQ8G64& dst = out[g];
#if defined(__aarch64__)
        float32x4_t vmax0 = vdupq_n_f32(0.0f), vmax1 = vdupq_n_f32(0.0f);
        float32x4_t vsum0 = vdupq_n_f32(0.0f), vsum1 = vdupq_n_f32(0.0f);
        for (int i = 0; i < 64; i += 8) {
            float32x4_t a = vld1q_f32(xg + i), b = vld1q_f32(xg + i + 4);
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(a)); vmax1 = vmaxq_f32(vmax1, vabsq_f32(b));
            vsum0 = vaddq_f32(vsum0, a); vsum1 = vaddq_f32(vsum1, b);
        }
        float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        dst.xsum = vaddvq_f32(vaddq_f32(vsum0, vsum1));
        dst.scale = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        float32x4_t vinv = vdupq_n_f32(inv);
        for (int i = 0; i < 32; i += 8) {
            float32x4x2_t p0 = vld2q_f32(xg + 2 * i), p1 = vld2q_f32(xg + 2 * i + 8);
            int32x4_t e0 = vcvtnq_s32_f32(vmulq_f32(p0.val[0], vinv)), o0 = vcvtnq_s32_f32(vmulq_f32(p0.val[1], vinv));
            int32x4_t e1 = vcvtnq_s32_f32(vmulq_f32(p1.val[0], vinv)), o1 = vcvtnq_s32_f32(vmulq_f32(p1.val[1], vinv));
            vst1_s8(dst.q_even + i, vqmovn_s16(vcombine_s16(vqmovn_s32(e0), vqmovn_s32(e1))));
            vst1_s8(dst.q_odd  + i, vqmovn_s16(vcombine_s16(vqmovn_s32(o0), vqmovn_s32(o1))));
        }
#else
        float amax = 0.0f, xsum = 0.0f;
        for (int i = 0; i < 64; ++i) { xsum += xg[i]; amax = std::max(amax, std::fabs(xg[i])); }
        dst.xsum = xsum; dst.scale = amax * (1.0f / 127.0f);
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            dst.q_even[i] = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(xg[2 * i] * inv)))));
            dst.q_odd[i]  = static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::lrintf(xg[2 * i + 1] * inv)))));
        }
#endif
    }
}

inline float q4_fast_row_dot(const BlockQ4G64* row, const FastQ8G64* xq, int ng) {
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const BlockQ4G64& b = row[g]; const FastQ8G64& x = xq[g];
        uint8x16_t b0 = vld1q_u8(b.qs), b1 = vld1q_u8(b.qs + 16);
        int32x4_t s = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), vld1q_s8(x.q_even));
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), vld1q_s8(x.q_odd));
        s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), vld1q_s8(x.q_even + 16));
        s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), vld1q_s8(x.q_odd + 16));
        acc += static_cast<float>(vaddvq_s32(s)) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
    }
    return acc;
#else
    float acc = 0.0f;
    for (int g = 0; g < ng; ++g) {
        const BlockQ4G64& b = row[g]; const FastQ8G64& x = xq[g];
        int32_t idot = 0;
        for (int i = 0; i < 32; ++i) idot += (b.qs[i] & 0x0F) * x.q_even[i] + (b.qs[i] >> 4) * x.q_odd[i];
        acc += static_cast<float>(idot) * (fp16_to_fp32(b.scale_f16) * x.scale) + fp16_to_fp32(b.min_f16) * x.xsum;
    }
    return acc;
#endif
}

template <bool ADD_TO_OUT = false>
inline void q4_fast_matvec_range(const BlockQ4G64* W, const FastQ8G64* xq, float* out, int r_begin, int r_end, int ng) {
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
            const FastQ8G64& x = xq[g];
            int8x16_t xe0 = vld1q_s8(x.q_even), xo0 = vld1q_s8(x.q_odd);
            int8x16_t xe1 = vld1q_s8(x.q_even + 16), xo1 = vld1q_s8(x.q_odd + 16);
            auto dot_row = [&](const BlockQ4G64& b) -> int32x4_t {
                uint8x16_t b0 = vld1q_u8(b.qs), b1 = vld1q_u8(b.qs + 16);
                int32x4_t s = vdotq_s32(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(b0, mask0f)), xe0);
                s = vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(b0, 4)), xo0);
                s = vdotq_s32(s, vreinterpretq_s8_u8(vandq_u8(b1, mask0f)), xe1);
                return vdotq_s32(s, vreinterpretq_s8_u8(vshrq_n_u8(b1, 4)), xo1);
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
#endif
    for (; r < r_end; ++r) {
        float v = q4_fast_row_dot(W + static_cast<size_t>(r) * ng, xq, ng);
        if constexpr (ADD_TO_OUT) out[r] += v; else out[r] = v;
    }
}

template <bool ADD_TO_OUT = false>
inline void q4_fast_matmul_batch_range(
    const BlockQ4G64* W, const FastQ8G64* Xq, float* Out,
    int T, int out_stride, int r_begin, int r_end, int ng) {
    int t = 0;
#if defined(__aarch64__)
    const uint8x16_t mask0f = vdupq_n_u8(0x0Fu);
    for (; t + 4 <= T; t += 4) {
        const FastQ8G64* x0 = Xq + static_cast<size_t>(t + 0) * ng;
        const FastQ8G64* x1 = Xq + static_cast<size_t>(t + 1) * ng;
        const FastQ8G64* x2 = Xq + static_cast<size_t>(t + 2) * ng;
        const FastQ8G64* x3 = Xq + static_cast<size_t>(t + 3) * ng;
        float* o0 = Out + static_cast<size_t>(t + 0) * out_stride;
        float* o1 = Out + static_cast<size_t>(t + 1) * out_stride;
        float* o2 = Out + static_cast<size_t>(t + 2) * out_stride;
        float* o3 = Out + static_cast<size_t>(t + 3) * out_stride;
        int r = r_begin;
        for (; r + 4 <= r_end; r += 4) {
            const BlockQ4G64* wrows[4] = {
                W + static_cast<size_t>(r + 0) * ng, W + static_cast<size_t>(r + 1) * ng,
                W + static_cast<size_t>(r + 2) * ng, W + static_cast<size_t>(r + 3) * ng,
            };
            float32x4_t acc[4];
            if constexpr (ADD_TO_OUT) {
                for (int ri = 0; ri < 4; ++ri) {
                    float32x4_t v = vdupq_n_f32(0.0f);
                    v = vsetq_lane_f32(o0[r + ri], v, 0); v = vsetq_lane_f32(o1[r + ri], v, 1);
                    v = vsetq_lane_f32(o2[r + ri], v, 2); v = vsetq_lane_f32(o3[r + ri], v, 3);
                    acc[ri] = v;
                }
            } else {
                for (int ri = 0; ri < 4; ++ri) acc[ri] = vdupq_n_f32(0.0f);
            }
            for (int g = 0; g < ng; ++g) {
                int8x16_t x0e0 = vld1q_s8(x0[g].q_even), x0o0 = vld1q_s8(x0[g].q_odd), x0e1 = vld1q_s8(x0[g].q_even + 16), x0o1 = vld1q_s8(x0[g].q_odd + 16);
                int8x16_t x1e0 = vld1q_s8(x1[g].q_even), x1o0 = vld1q_s8(x1[g].q_odd), x1e1 = vld1q_s8(x1[g].q_even + 16), x1o1 = vld1q_s8(x1[g].q_odd + 16);
                int8x16_t x2e0 = vld1q_s8(x2[g].q_even), x2o0 = vld1q_s8(x2[g].q_odd), x2e1 = vld1q_s8(x2[g].q_even + 16), x2o1 = vld1q_s8(x2[g].q_odd + 16);
                int8x16_t x3e0 = vld1q_s8(x3[g].q_even), x3o0 = vld1q_s8(x3[g].q_odd), x3e1 = vld1q_s8(x3[g].q_even + 16), x3o1 = vld1q_s8(x3[g].q_odd + 16);
                alignas(16) float sc_arr[4] = { x0[g].scale, x1[g].scale, x2[g].scale, x3[g].scale };
                alignas(16) float xsum_arr[4] = { x0[g].xsum, x1[g].xsum, x2[g].xsum, x3[g].xsum };
                float32x4_t vxs = vld1q_f32(sc_arr), vxsum = vld1q_f32(xsum_arr);
                for (int ri = 0; ri < 4; ++ri) {
                    const BlockQ4G64& b = wrows[ri][g];
                    uint8x16_t raw0 = vld1q_u8(b.qs), raw1 = vld1q_u8(b.qs + 16);
                    int8x16_t q0e = vreinterpretq_s8_u8(vandq_u8(raw0, mask0f)), q0o = vreinterpretq_s8_u8(vshrq_n_u8(raw0, 4));
                    int8x16_t q1e = vreinterpretq_s8_u8(vandq_u8(raw1, mask0f)), q1o = vreinterpretq_s8_u8(vshrq_n_u8(raw1, 4));
                    int32x4_t s0 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0e, x0e0), q0o, x0o0), q1e, x0e1), q1o, x0o1);
                    int32x4_t s1 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0e, x1e0), q0o, x1o0), q1e, x1e1), q1o, x1o1);
                    int32x4_t s2 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0e, x2e0), q0o, x2o0), q1e, x2e1), q1o, x2o1);
                    int32x4_t s3 = vdotq_s32(vdotq_s32(vdotq_s32(vdotq_s32(vdupq_n_s32(0), q0e, x3e0), q0o, x3o0), q1e, x3e1), q1o, x3o1);
                    int32x4_t sum4 = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                    acc[ri] = vfmaq_f32(acc[ri], vcvtq_f32_s32(sum4), vmulq_n_f32(vxs, fp16_to_fp32(b.scale_f16)));
                    acc[ri] = vfmaq_f32(acc[ri], vxsum, vdupq_n_f32(fp16_to_fp32(b.min_f16)));
                }
            }
            for (int ri = 0; ri < 4; ++ri) {
                o0[r + ri] = vgetq_lane_f32(acc[ri], 0); o1[r + ri] = vgetq_lane_f32(acc[ri], 1);
                o2[r + ri] = vgetq_lane_f32(acc[ri], 2); o3[r + ri] = vgetq_lane_f32(acc[ri], 3);
            }
        }
        for (; r < r_end; ++r) {
            const BlockQ4G64* wr = W + static_cast<size_t>(r) * ng;
            float v0 = q4_fast_row_dot(wr, x0, ng), v1 = q4_fast_row_dot(wr, x1, ng), v2 = q4_fast_row_dot(wr, x2, ng), v3 = q4_fast_row_dot(wr, x3, ng);
            if constexpr (ADD_TO_OUT) { o0[r] += v0; o1[r] += v1; o2[r] += v2; o3[r] += v3; }
            else                      { o0[r]  = v0; o1[r]  = v1; o2[r]  = v2; o3[r]  = v3; }
        }
    }
#endif
    for (; t < T; ++t)
        q4_fast_matvec_range<ADD_TO_OUT>(W, Xq + static_cast<size_t>(t) * ng, Out + static_cast<size_t>(t) * out_stride, r_begin, r_end, ng);
}

template <bool ADD_TO_OUT = false>
inline void q4_fast_matmul_l1tiled_range(const BlockQ4G64* W, const FastQ8G64* Xq, float* Out, int T, int out_stride, int r0, int r1, int ng) {
    constexpr int R_TILE = 32;
    for (int rb = r0; rb < r1; rb += R_TILE)
        q4_fast_matmul_batch_range<ADD_TO_OUT>(W, Xq, Out, T, out_stride, rb, std::min(rb + R_TILE, r1), ng);
}

inline void neon_attn_head_2pass(
    const float* qh, const float* kc, const float* vc,
    float* oh, float* scores_buf, int seq_len, int kv_dim, int kvh, int HD, float scale) {
    const float* kc_h = kc + kvh * HD;
    const float* vc_h = vc + kvh * HD;
    float m_max = -std::numeric_limits<float>::infinity();
    for (int t = 0; t < seq_len; ++t) {
        float sc = dot_f32(qh, kc_h + static_cast<size_t>(t) * kv_dim, HD) * scale;
        scores_buf[t] = sc;
        if (sc > m_max) m_max = sc;
    }
    float l_sum = 0.0f;
    int t = 0;
#if defined(__aarch64__)
    float32x4_t vm = vdupq_n_f32(m_max), vsum = vdupq_n_f32(0.0f);
    for (; t + 4 <= seq_len; t += 4) {
        float32x4_t w = fast_expf_x4(vsubq_f32(vld1q_f32(scores_buf + t), vm));
        vst1q_f32(scores_buf + t, w); vsum = vaddq_f32(vsum, w);
    }
    l_sum = vaddvq_f32(vsum);
#endif
    for (; t < seq_len; ++t) { float w = fast_expf(scores_buf[t] - m_max); scores_buf[t] = w; l_sum += w; }
    const float inv_l = 1.0f / std::max(l_sum, 1e-12f);
#if defined(__aarch64__)
    if (HD == 64) {
        float32x4_t o0 = vdupq_n_f32(0), o1 = vdupq_n_f32(0), o2 = vdupq_n_f32(0), o3 = vdupq_n_f32(0);
        float32x4_t o4 = vdupq_n_f32(0), o5 = vdupq_n_f32(0), o6 = vdupq_n_f32(0), o7 = vdupq_n_f32(0);
        float32x4_t o8 = vdupq_n_f32(0), o9 = vdupq_n_f32(0), o10 = vdupq_n_f32(0), o11 = vdupq_n_f32(0);
        float32x4_t o12 = vdupq_n_f32(0), o13 = vdupq_n_f32(0), o14 = vdupq_n_f32(0), o15 = vdupq_n_f32(0);
        for (int tj = 0; tj < seq_len; ++tj) {
            float p = scores_buf[tj] * inv_l;
            if (p < 1e-9f) continue;
            const float* vt = vc_h + static_cast<size_t>(tj) * kv_dim;
            o0 = vfmaq_n_f32(o0, vld1q_f32(vt + 0), p); o1 = vfmaq_n_f32(o1, vld1q_f32(vt + 4), p);
            o2 = vfmaq_n_f32(o2, vld1q_f32(vt + 8), p); o3 = vfmaq_n_f32(o3, vld1q_f32(vt + 12), p);
            o4 = vfmaq_n_f32(o4, vld1q_f32(vt + 16), p); o5 = vfmaq_n_f32(o5, vld1q_f32(vt + 20), p);
            o6 = vfmaq_n_f32(o6, vld1q_f32(vt + 24), p); o7 = vfmaq_n_f32(o7, vld1q_f32(vt + 28), p);
            o8 = vfmaq_n_f32(o8, vld1q_f32(vt + 32), p); o9 = vfmaq_n_f32(o9, vld1q_f32(vt + 36), p);
            o10 = vfmaq_n_f32(o10, vld1q_f32(vt + 40), p); o11 = vfmaq_n_f32(o11, vld1q_f32(vt + 44), p);
            o12 = vfmaq_n_f32(o12, vld1q_f32(vt + 48), p); o13 = vfmaq_n_f32(o13, vld1q_f32(vt + 52), p);
            o14 = vfmaq_n_f32(o14, vld1q_f32(vt + 56), p); o15 = vfmaq_n_f32(o15, vld1q_f32(vt + 60), p);
        }
        vst1q_f32(oh + 0, o0); vst1q_f32(oh + 4, o1); vst1q_f32(oh + 8, o2); vst1q_f32(oh + 12, o3);
        vst1q_f32(oh + 16, o4); vst1q_f32(oh + 20, o5); vst1q_f32(oh + 24, o6); vst1q_f32(oh + 28, o7);
        vst1q_f32(oh + 32, o8); vst1q_f32(oh + 36, o9); vst1q_f32(oh + 40, o10); vst1q_f32(oh + 44, o11);
        vst1q_f32(oh + 48, o12); vst1q_f32(oh + 52, o13); vst1q_f32(oh + 56, o14); vst1q_f32(oh + 60, o15);
        return;
    }
#endif
    std::memset(oh, 0, static_cast<size_t>(HD) * sizeof(float));
    for (int tj = 0; tj < seq_len; ++tj) {
        float p = scores_buf[tj] * inv_l;
        const float* vt = vc_h + static_cast<size_t>(tj) * kv_dim;
        for (int d = 0; d < HD; ++d) oh[d] += vt[d] * p;
    }
}

struct LfmHeader {
    char     magic[4];
    uint32_t version;
    uint32_t D;
    uint32_t L;
    uint32_t H;
    uint32_t KV;
    uint32_t HD;
    uint32_t inter;
    uint32_t V;
    uint32_t conv_k;
    uint32_t n_clusters;
    uint32_t n_hot;
    float    rope_theta;
    float    rms_eps;
};

struct LayerView {
    int is_attn = 0;
    const float* op_norm = nullptr;
    const float* ffn_norm = nullptr;
    const float* conv_w = nullptr;
    const BlockQ4G64* in_proj = nullptr;
    const BlockQ4G64* conv_out = nullptr;
    const float* q_norm = nullptr;
    const float* k_norm = nullptr;
    const BlockQ4G64* qkv_proj = nullptr;
    const BlockQ4G64* attn_out = nullptr;
    const BlockQ4G64* w1 = nullptr;
    const BlockQ4G64* w3 = nullptr;
    const BlockQ4G64* w2 = nullptr;
};

struct LfmStats {
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int    prompt_tokens = 0;
    int    generated_tokens = 0;
    int    decode_steps = 0;     // number of backbone passes
    int    draft_proposed = 0;
    int    draft_accepted = 0;
};

class LfmEngine {
public:
    LfmEngine(const char* path, int threads, int max_ctx)
        : pool_(threads), max_ctx_(max_ctx) {
        load_mmap(path);
        allocate_state();
        precompute_rope();
    }

    ~LfmEngine() {
        if (mmap_ptr_ && mmap_ptr_ != MAP_FAILED) munmap(mmap_ptr_, mmap_size_);
        if (fd_ >= 0) close(fd_);
    }

    int vocab_size() const { return static_cast<int>(hdr_.V); }
    int hidden_size() const { return static_cast<int>(hdr_.D); }

    void set_params(int nprobe, int suffix_k) {
        nprobe_ = nprobe;
        suffix_k_ = std::max(0, std::min(suffix_k, 16));
    }

    void reset() {
        pos_ = 0;
        for (auto& cs : conv_states_) std::memset(cs.data(), 0, cs.bytes());
        history_.clear();
    }

    void eval_tokens(const int32_t* tokens, int T, float* out_h_last) {
        if (T <= 0) return;
        pool_.enter_busy();
        int done = 0;
        while (done < T) {
            int chunk = std::min(T - done, MAX_BATCH);
            if (chunk == 1) {
                step_one_hidden(tokens[done], cur_h_.data());
            } else {
                step_batch_hidden(tokens + done, chunk, batch_h_.data());
                std::memcpy(cur_h_.data(), batch_h_.data() + static_cast<size_t>(chunk - 1) * hdr_.D,
                            static_cast<size_t>(hdr_.D) * sizeof(float));
            }
            for (int i = 0; i < chunk; ++i) history_.push_back(tokens[done + i]);
            done += chunk;
        }
        pool_.leave_busy();
        if (out_h_last) std::memcpy(out_h_last, cur_h_.data(), static_cast<size_t>(hdr_.D) * sizeof(float));
    }

    void compute_full_logits(const float* h, float* out_logits) {
        const int D = static_cast<int>(hdr_.D), V = static_cast<int>(hdr_.V), ng_d = D >> 6;
        quantize_x_q8_g64(h, xq_d_.data(), D);
        pool_.enter_busy();
        pool_.parallel_for(V, [&](int r0, int r1, int) {
            for (int r = r0; r < r1; ++r)
                out_logits[order_[r]] = q4_g64_row_dot(lm_head_q4_ + static_cast<size_t>(r) * ng_d, xq_d_.data(), ng_d);
        }, 256);
        pool_.leave_busy();
    }

    // Zero-heap-alloc Spherical-MIP-256 + Hot-Anchor argmax
    int32_t argmax_lm_head(const float* h) {
        const int D = static_cast<int>(hdr_.D), V = static_cast<int>(hdr_.V), ng_d = D >> 6;
        quantize_x_q8_g64(h, xq_d_.data(), D);

        int nt = pool_.num_threads();
        for (int t = 0; t < nt; ++t) { best_v_[t] = -std::numeric_limits<float>::infinity(); best_i_[t] = 0; }

        if (nprobe_ <= 0 || nprobe_ >= static_cast<int>(hdr_.n_clusters)) {
            pool_.parallel_for(V, [&](int r0, int r1, int tid) {
                float bv = -std::numeric_limits<float>::infinity();
                int32_t bi = 0;
                int r = r0;
                alignas(16) float tmp4[4];
                for (; r + 4 <= r1; r += 4) {
                    q4_g64_matvec_range<false>(lm_head_q4_ + static_cast<size_t>(r) * ng_d, xq_d_.data(), tmp4, 0, 4, ng_d);
                    for (int k = 0; k < 4; ++k) if (tmp4[k] > bv) { bv = tmp4[k]; bi = order_[r + k]; }
                }
                for (; r < r1; ++r) {
                    float s = q4_g64_row_dot(lm_head_q4_ + static_cast<size_t>(r) * ng_d, xq_d_.data(), ng_d);
                    if (s > bv) { bv = s; bi = order_[r]; }
                }
                best_v_[tid] = bv; best_i_[tid] = bi;
            }, 256);
            float bv = -std::numeric_limits<float>::infinity();
            int32_t bi = 0;
            for (int t = 0; t < nt; ++t) if (best_v_[t] > bv) { bv = best_v_[t]; bi = best_i_[t]; }
            return bi;
        }

        // Parallel centroid scoring (256 FP16 dots = ~2 us)
        const int C = static_cast<int>(hdr_.n_clusters);
        pool_.parallel_for(C, [&](int c0, int c1, int) {
            for (int c = c0; c < c1; ++c) {
                c_scores_[c] = dot_f16_f32(centroids_f16_ + static_cast<size_t>(c) * D, h, D);
                c_idx_[c] = c;
            }
        }, 32);
        int np = std::min(nprobe_, C);
        std::nth_element(c_idx_.begin(), c_idx_.begin() + np, c_idx_.end(),
                         [&](int a, int b) { return c_scores_[a] > c_scores_[b]; });

        const int n_hot = static_cast<int>(hdr_.n_hot);
        const int hot_parts = std::min(4, std::max(1, n_hot / 256));
        const int total_tasks = hot_parts + np;
        quantize_x_fast_q8_g64(h, fq8_d_.data(), D);

        pool_.parallel_for(total_tasks, [&](int k0, int k1, int tid) {
            float bv = -std::numeric_limits<float>::infinity();
            int32_t bi = 0;
            alignas(16) float tmp4[4];
            for (int k = k0; k < k1; ++k) {
                if (k < hot_parts) {
                    int hr0 = (k * n_hot) / hot_parts, hr1 = ((k + 1) * n_hot) / hot_parts;
                    int r = hr0;
                    for (; r + 4 <= hr1; r += 4) {
                        q4_fast_matvec_range<false>(hot_q4_ + static_cast<size_t>(r) * ng_d, fq8_d_.data(), tmp4, 0, 4, ng_d);
                        for (int j = 0; j < 4; ++j) if (tmp4[j] > bv) { bv = tmp4[j]; bi = hot_ids_[r + j]; }
                    }
                    for (; r < hr1; ++r) {
                        float s = q4_fast_row_dot(hot_q4_ + static_cast<size_t>(r) * ng_d, fq8_d_.data(), ng_d);
                        if (s > bv) { bv = s; bi = hot_ids_[r]; }
                    }
                } else {
                    int c = c_idx_[k - hot_parts];
                    int r0 = offsets_[c], r1 = offsets_[c + 1];
                    int r = r0;
                    for (; r + 4 <= r1; r += 4) {
                        q4_fast_matvec_range<false>(lm_head_q4_ + static_cast<size_t>(r) * ng_d, fq8_d_.data(), tmp4, 0, 4, ng_d);
                        for (int j = 0; j < 4; ++j) if (tmp4[j] > bv) { bv = tmp4[j]; bi = order_[r + j]; }
                    }
                    for (; r < r1; ++r) {
                        float s = q4_fast_row_dot(lm_head_q4_ + static_cast<size_t>(r) * ng_d, fq8_d_.data(), ng_d);
                        if (s > bv) { bv = s; bi = order_[r]; }
                    }
                }
            }
            best_v_[tid] = bv; best_i_[tid] = bi;
        }, 1);

        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = 0;
        for (int t = 0; t < nt; ++t) if (best_v_[t] > bv) { bv = best_v_[t]; bi = best_i_[t]; }
        return bi;
    }

    int generate_greedy(const int32_t* new_tokens, int n_new, int max_gen,
                        const int32_t* stop_ids, int n_stop,
                        int32_t* out_tokens, LfmStats* stats) {
        using clk = std::chrono::steady_clock;
        LfmStats st{};
        st.prompt_tokens = n_new;
        if (n_new <= 0 || max_gen <= 0) { if (stats) *stats = st; return 0; }
        auto is_stop = [&](int32_t tok) -> bool {
            for (int i = 0; i < n_stop; ++i) if (stop_ids[i] == tok) return true;
            return false;
        };

        pool_.enter_busy();

        // 1. Batched prefill
        auto t0 = clk::now();
        const size_t D = hdr_.D;
        int done = 0;
        while (done < n_new) {
            int chunk = std::min(n_new - done, MAX_BATCH);
            if (chunk == 1) {
                step_one_hidden(new_tokens[done], cur_h_.data());
            } else {
                step_batch_hidden(new_tokens + done, chunk, batch_h_.data());
                std::memcpy(cur_h_.data(), batch_h_.data() + static_cast<size_t>(chunk - 1) * D, D * sizeof(float));
            }
            for (int i = 0; i < chunk; ++i) history_.push_back(new_tokens[done + i]);
            done += chunk;
        }
        int32_t next_tok = argmax_lm_head(cur_h_.data());
        auto t1 = clk::now();
        st.prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Greedy decode (+ optional lossless suffix draft)
        int gen = 0;
        auto td0 = clk::now();
        while (gen < max_gen) {
            if (is_stop(next_tok)) break;
            out_tokens[gen++] = next_tok;
            history_.push_back(next_tok);
            if (gen >= max_gen || pos_ + 1 >= max_ctx_) break;

            int draft_n = 0;
            int32_t draft_buf[18];
            if (suffix_k_ > 0 && static_cast<int>(history_.size()) >= 4) {
                draft_n = propose_suffix_draft(draft_buf + 1, std::min(suffix_k_, max_gen - gen));
            }

            if (draft_n >= 2 && pos_ + 1 + draft_n < max_ctx_) {
                save_state_snapshot();
                draft_buf[0] = next_tok;
                int B = 1 + draft_n;
                st.draft_proposed += draft_n;
                st.decode_steps += 1;
                step_batch_hidden(draft_buf, B, batch_h_.data());

                int accepted = 0;
                int32_t bonus_tok = -1;
                for (int i = 0; i < B; ++i) {
                    int32_t pred = argmax_lm_head(batch_h_.data() + static_cast<size_t>(i) * D);
                    if (i < draft_n) {
                        if (pred == draft_buf[i + 1]) accepted++;
                        else { bonus_tok = pred; break; }
                    } else {
                        bonus_tok = pred;
                    }
                }
                st.draft_accepted += accepted;
                if (accepted < draft_n) restore_and_advance_conv(1 + accepted);

                bool hit_stop = false;
                for (int i = 0; i < accepted && gen < max_gen; ++i) {
                    int32_t t_acc = draft_buf[i + 1];
                    if (is_stop(t_acc)) { hit_stop = true; break; }
                    out_tokens[gen++] = t_acc;
                    history_.push_back(t_acc);
                }
                if (hit_stop) break;
                next_tok = bonus_tok;
            } else {
                st.decode_steps += 1;
                step_one_hidden(next_tok, cur_h_.data());
                next_tok = argmax_lm_head(cur_h_.data());
            }
        }
        auto td1 = clk::now();
        pool_.leave_busy();

        st.decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
        st.generated_tokens = gen;
        if (stats) *stats = st;
        return gen;
    }

private:
    static constexpr int MAX_BATCH = 64;

    void load_mmap(const char* path) {
        fd_ = open(path, O_RDONLY);
        if (fd_ < 0) { std::fprintf(stderr, "LfmEngine: failed to open %s\n", path); std::abort(); }
        struct stat st{}; fstat(fd_, &st);
        mmap_size_ = static_cast<size_t>(st.st_size);
        mmap_ptr_ = mmap(nullptr, mmap_size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (mmap_ptr_ == MAP_FAILED) { std::fprintf(stderr, "LfmEngine: mmap failed\n"); std::abort(); }
        madvise(mmap_ptr_, mmap_size_, MADV_WILLNEED);

        const uint8_t* p = static_cast<const uint8_t*>(mmap_ptr_);
        std::memcpy(&hdr_, p, sizeof(LfmHeader));
        if (std::memcmp(hdr_.magic, "LFMF", 4) != 0 || hdr_.version != 3) {
            std::fprintf(stderr, "LfmEngine: invalid LFMF v3 header\n"); std::abort();
        }
        p += sizeof(LfmHeader);
        layer_types_.resize(hdr_.L);
        for (uint32_t l = 0; l < hdr_.L; ++l) layer_types_[l] = p[l];
        p += hdr_.L;
        size_t off = static_cast<size_t>(p - static_cast<const uint8_t*>(mmap_ptr_));
        if (off % 64 != 0) off += (64 - (off % 64));
        p = static_cast<const uint8_t*>(mmap_ptr_) + off;

        const size_t D = hdr_.D, V = hdr_.V, C = hdr_.n_clusters, NH = hdr_.n_hot;
        const size_t ng_d = D >> 6, ng_i = hdr_.inter >> 6;

        embed_f16_     = reinterpret_cast<const uint16_t*>(p);   p += V * D * sizeof(uint16_t);
        emb_norm_      = reinterpret_cast<const float*>(p);      p += D * sizeof(float);
        emb_mean_      = reinterpret_cast<const float*>(p);      p += D * sizeof(float);
        centroids_f16_ = reinterpret_cast<const uint16_t*>(p);   p += C * D * sizeof(uint16_t);
        offsets_       = reinterpret_cast<const int32_t*>(p);    p += (C + 1) * sizeof(int32_t);
        order_         = reinterpret_cast<const int32_t*>(p);    p += V * sizeof(int32_t);
        hot_ids_       = reinterpret_cast<const int32_t*>(p);    p += NH * sizeof(int32_t);
        hot_q4_        = reinterpret_cast<const BlockQ4G64*>(p); p += NH * ng_d * sizeof(BlockQ4G64);
        lm_head_q4_    = reinterpret_cast<const BlockQ4G64*>(p); p += V * ng_d * sizeof(BlockQ4G64);

        layers_.resize(hdr_.L);
        conv_layer_idx_.assign(hdr_.L, -1);
        attn_layer_idx_.assign(hdr_.L, -1);
        int n_conv = 0, n_attn = 0;
        for (uint32_t l = 0; l < hdr_.L; ++l) {
            LayerView& lv = layers_[l];
            lv.is_attn = layer_types_[l];
            lv.op_norm = reinterpret_cast<const float*>(p);  p += D * sizeof(float);
            lv.ffn_norm = reinterpret_cast<const float*>(p); p += D * sizeof(float);
            if (!lv.is_attn) {
                conv_layer_idx_[l] = n_conv++;
                lv.conv_w   = reinterpret_cast<const float*>(p);      p += D * hdr_.conv_k * sizeof(float);
                lv.in_proj  = reinterpret_cast<const BlockQ4G64*>(p); p += (3 * D) * ng_d * sizeof(BlockQ4G64);
                lv.conv_out = reinterpret_cast<const BlockQ4G64*>(p); p += D * ng_d * sizeof(BlockQ4G64);
            } else {
                attn_layer_idx_[l] = n_attn++;
                const size_t qkv_rows = D + 2 * hdr_.KV * hdr_.HD;
                lv.q_norm   = reinterpret_cast<const float*>(p);      p += hdr_.HD * sizeof(float);
                lv.k_norm   = reinterpret_cast<const float*>(p);      p += hdr_.HD * sizeof(float);
                lv.qkv_proj = reinterpret_cast<const BlockQ4G64*>(p); p += qkv_rows * ng_d * sizeof(BlockQ4G64);
                lv.attn_out = reinterpret_cast<const BlockQ4G64*>(p); p += D * ng_d * sizeof(BlockQ4G64);
            }
            lv.w1 = reinterpret_cast<const BlockQ4G64*>(p); p += hdr_.inter * ng_d * sizeof(BlockQ4G64);
            lv.w3 = reinterpret_cast<const BlockQ4G64*>(p); p += hdr_.inter * ng_d * sizeof(BlockQ4G64);
            lv.w2 = reinterpret_cast<const BlockQ4G64*>(p); p += D * ng_i * sizeof(BlockQ4G64);
        }
        n_conv_ = n_conv; n_attn_ = n_attn;
    }

    void allocate_state() {
        const size_t D = hdr_.D, inter = hdr_.inter, ng_d = D >> 6, ng_i = inter >> 6, kv_dim = hdr_.KV * hdr_.HD;
        conv_states_.resize(n_conv_); conv_snap_.resize(n_conv_); conv_bx_log_.resize(n_conv_);
        for (int i = 0; i < n_conv_; ++i) {
            conv_states_[i].allocate_zero(static_cast<size_t>(hdr_.conv_k) * D);
            conv_snap_[i].allocate_zero(static_cast<size_t>(hdr_.conv_k) * D);
            conv_bx_log_[i].allocate_zero(static_cast<size_t>(MAX_BATCH) * D);
        }
        k_cache_.resize(n_attn_); v_cache_.resize(n_attn_);
        for (int i = 0; i < n_attn_; ++i) {
            k_cache_[i].allocate_zero(static_cast<size_t>(max_ctx_) * kv_dim);
            v_cache_[i].allocate_zero(static_cast<size_t>(max_ctx_) * kv_dim);
        }
        x_.allocate(D); h_.allocate(D); cur_h_.allocate(D);
        bcx_.allocate(3 * D); qkv_.allocate(D + 2 * kv_dim); attn_out_.allocate(D);
        ffn_g_.allocate(inter); ffn_u_.allocate(inter);
        xq_d_.allocate(ng_d);
        fq8_d_.allocate(ng_d);
        attn_scores_.allocate(static_cast<size_t>(pool_.num_threads()) * max_ctx_);
        c_scores_.resize(hdr_.n_clusters); c_idx_.resize(hdr_.n_clusters);

        batch_x_.allocate(static_cast<size_t>(MAX_BATCH) * D);
        batch_h_.allocate(static_cast<size_t>(MAX_BATCH) * D);
        batch_bcx_.allocate(static_cast<size_t>(MAX_BATCH) * 3 * D);
        batch_qkv_.allocate(static_cast<size_t>(MAX_BATCH) * (D + 2 * kv_dim));
        batch_attn_.allocate(static_cast<size_t>(MAX_BATCH) * D);
        batch_g_.allocate(static_cast<size_t>(MAX_BATCH) * inter);
        batch_u_.allocate(static_cast<size_t>(MAX_BATCH) * inter);
        batch_fq8_d_.allocate(static_cast<size_t>(MAX_BATCH) * ng_d);
        batch_fq8_i_.allocate(static_cast<size_t>(MAX_BATCH) * ng_i);
    }

    void precompute_rope() {
        const int half = static_cast<int>(hdr_.HD) / 2;
        rope_cos_.allocate(static_cast<size_t>(max_ctx_) * half);
        rope_sin_.allocate(static_cast<size_t>(max_ctx_) * half);
        std::vector<double> inv_freq(half);
        for (int i = 0; i < half; ++i)
            inv_freq[i] = 1.0 / std::pow(static_cast<double>(hdr_.rope_theta), static_cast<double>(2 * i) / static_cast<double>(hdr_.HD));
        for (int p = 0; p < max_ctx_; ++p) {
            float* c = rope_cos_.data() + static_cast<size_t>(p) * half;
            float* s = rope_sin_.data() + static_cast<size_t>(p) * half;
            for (int i = 0; i < half; ++i) {
                double ang = static_cast<double>(p) * inv_freq[i];
                c[i] = static_cast<float>(std::cos(ang));
                s[i] = static_cast<float>(std::sin(ang));
            }
        }
    }

    inline void apply_rope_head(float* v, int pos) const {
        const int half = static_cast<int>(hdr_.HD) / 2;
        const float* c = rope_cos_.data() + static_cast<size_t>(pos) * half;
        const float* s = rope_sin_.data() + static_cast<size_t>(pos) * half;
        for (int i = 0; i < half; ++i) {
            float x0 = v[i], x1 = v[i + half];
            v[i] = x0 * c[i] - x1 * s[i];
            v[i + half] = x1 * c[i] + x0 * s[i];
        }
    }

    void save_state_snapshot() {
        pos_snap_ = pos_;
        for (int i = 0; i < n_conv_; ++i)
            std::memcpy(conv_snap_[i].data(), conv_states_[i].data(), conv_states_[i].bytes());
    }

    void restore_and_advance_conv(int keep_n) {
        const size_t D = hdr_.D;
        pos_ = pos_snap_ + keep_n;
        for (int i = 0; i < n_conv_; ++i) {
            float* st = conv_states_[i].data();
            std::memcpy(st, conv_snap_[i].data(), conv_states_[i].bytes());
            const float* log = conv_bx_log_[i].data();
            for (int t = 0; t < keep_n; ++t) {
                std::memmove(st, st + D, (hdr_.conv_k - 1) * D * sizeof(float));
                std::memcpy(st + (hdr_.conv_k - 1) * D, log + static_cast<size_t>(t) * D, D * sizeof(float));
            }
        }
    }

    int propose_suffix_draft(int32_t* dst, int max_k) const {
        const int n = static_cast<int>(history_.size());
        if (n < 4 || max_k <= 0) return 0;
        const int32_t last = history_[n - 1], prev = history_[n - 2];
        int best_len = 0, best_pos = -1;
        int search_start = std::max(2, n - 4096);
        for (int i = n - 2; i >= search_start; --i) {
            if (history_[i] == last && history_[i - 1] == prev) {
                int m = 2;
                while (m < 8 && i - m >= 0 && history_[i - m] == history_[n - 1 - m]) ++m;
                if (m > best_len && i + 1 < n) { best_len = m; best_pos = i + 1; if (m >= 6) break; }
            }
        }
        if (best_pos < 0) return 0;
        int avail = std::min(max_k, n - best_pos);
        if (avail < 2) return 0;
        for (int k = 0; k < avail; ++k) dst[k] = history_[best_pos + k];
        return avail;
    }

    void step_one_hidden(int32_t token_id, float* out_h) {
        const int D = static_cast<int>(hdr_.D), H = static_cast<int>(hdr_.H);
        const int KV = static_cast<int>(hdr_.KV), HD = static_cast<int>(hdr_.HD);
        const int inter = static_cast<int>(hdr_.inter), ng_d = D >> 6, ng_i = inter >> 6;
        const int kv_dim = KV * HD, kv_group = H / KV, cur_pos = pos_;

        fp16_row_to_fp32(embed_f16_ + static_cast<size_t>(token_id) * D, x_.data(), D);

        for (uint32_t l = 0; l < hdr_.L; ++l) {
            const LayerView& lv = layers_[l];
            rms_norm_mul(x_.data(), lv.op_norm, h_.data(), D, hdr_.rms_eps);
            quantize_x_fast_q8_g64(h_.data(), fq8_d_.data(), D);

            if (!lv.is_attn) {
                pool_.parallel_for(3 * D, [&](int r0, int r1, int) {
                    q4_fast_matvec_range<false>(lv.in_proj, fq8_d_.data(), bcx_.data(), r0, r1, ng_d);
                }, 32);

                const float* Bv = bcx_.data(), *Cv = bcx_.data() + D, *uv = bcx_.data() + 2 * D;
                float* st = conv_states_[conv_layer_idx_[l]].data();
                float *s0 = st, *s1 = st + D, *s2 = st + 2 * D;
                const float* cw = lv.conv_w;
                for (int j = 0; j < D; ++j) {
                    float bx = Bv[j] * uv[j];
                    float v0 = s1[j], v1 = s2[j];
                    s0[j] = v0; s1[j] = v1; s2[j] = bx;
                    h_[j] = Cv[j] * (cw[j * 3 + 0] * v0 + cw[j * 3 + 1] * v1 + cw[j * 3 + 2] * bx);
                }

                quantize_x_fast_q8_g64(h_.data(), fq8_d_.data(), D);
                pool_.parallel_for(D, [&](int r0, int r1, int) {
                    q4_fast_matvec_range<true>(lv.conv_out, fq8_d_.data(), x_.data(), r0, r1, ng_d);
                }, 32);
            } else {
                const int qkv_rows = D + 2 * kv_dim;
                pool_.parallel_for(qkv_rows, [&](int r0, int r1, int) {
                    q4_fast_matvec_range<false>(lv.qkv_proj, fq8_d_.data(), qkv_.data(), r0, r1, ng_d);
                }, 32);

                float* q = qkv_.data(), *k = qkv_.data() + D, *v = qkv_.data() + D + kv_dim;
                for (int h = 0; h < H; ++h) { rms_norm_mul(q + h * HD, lv.q_norm, q + h * HD, HD, hdr_.rms_eps); apply_rope_head(q + h * HD, cur_pos); }
                const int ai = attn_layer_idx_[l];
                for (int h = 0; h < KV; ++h) { rms_norm_mul(k + h * HD, lv.k_norm, k + h * HD, HD, hdr_.rms_eps); apply_rope_head(k + h * HD, cur_pos); }
                std::memcpy(k_cache_[ai].data() + static_cast<size_t>(cur_pos) * kv_dim, k, static_cast<size_t>(kv_dim) * sizeof(float));
                std::memcpy(v_cache_[ai].data() + static_cast<size_t>(cur_pos) * kv_dim, v, static_cast<size_t>(kv_dim) * sizeof(float));

                const int seq_len = cur_pos + 1;
                const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
                const float* kc = k_cache_[ai].data(), *vc = v_cache_[ai].data();
                pool_.parallel_for(H, [&](int h0, int h1, int tid) {
                    float* sbuf = attn_scores_.data() + static_cast<size_t>(tid) * max_ctx_;
                    for (int h = h0; h < h1; ++h)
                        neon_attn_head_2pass(q + h * HD, kc, vc, attn_out_.data() + h * HD, sbuf, seq_len, kv_dim, h / kv_group, HD, scale);
                }, 1);

                quantize_x_fast_q8_g64(attn_out_.data(), fq8_d_.data(), D);
                pool_.parallel_for(D, [&](int r0, int r1, int) {
                    q4_fast_matvec_range<true>(lv.attn_out, fq8_d_.data(), x_.data(), r0, r1, ng_d);
                }, 32);
            }

            // Fused W1 + W3 + SiLU + parallel FastQ8 quantize of ffn_g_ into batch_fq8_i_!
            rms_norm_mul(x_.data(), lv.ffn_norm, h_.data(), D, hdr_.rms_eps);
            quantize_x_fast_q8_g64(h_.data(), fq8_d_.data(), D);
            pool_.parallel_for(ng_i, [&](int g0, int g1, int) {
                int r0 = g0 << 6, r1 = g1 << 6;
                q4_fast_matvec_range<false>(lv.w1, fq8_d_.data(), ffn_g_.data(), r0, r1, ng_d);
                q4_fast_matvec_range<false>(lv.w3, fq8_d_.data(), ffn_u_.data(), r0, r1, ng_d);
                int i = r0;
#if defined(__aarch64__)
                for (; i + 4 <= r1; i += 4)
                    vst1q_f32(ffn_g_.data() + i, vmulq_f32(fast_siluf_x4(vld1q_f32(ffn_g_.data() + i)), vld1q_f32(ffn_u_.data() + i)));
#endif
                for (; i < r1; ++i) { float g = ffn_g_[i]; ffn_g_[i] = (g / (1.0f + std::exp(-g))) * ffn_u_[i]; }
                quantize_x_fast_q8_g64(ffn_g_.data() + r0, batch_fq8_i_.data() + g0, r1 - r0);
            }, 1);

            pool_.parallel_for(D, [&](int r0, int r1, int) {
                q4_fast_matvec_range<true>(lv.w2, batch_fq8_i_.data(), x_.data(), r0, r1, ng_i);
            }, 32);
        }

        pos_ = cur_pos + 1;
        rms_norm_mul(x_.data(), emb_norm_, out_h, D, hdr_.rms_eps);
    }

    void step_batch_hidden(const int32_t* tokens, int T, float* out_h) {
        const int D = static_cast<int>(hdr_.D), H = static_cast<int>(hdr_.H);
        const int KV = static_cast<int>(hdr_.KV), HD = static_cast<int>(hdr_.HD);
        const int inter = static_cast<int>(hdr_.inter), ng_d = D >> 6, ng_i = inter >> 6;
        const int kv_dim = KV * HD, kv_group = H / KV, start_pos = pos_;

        for (int t = 0; t < T; ++t)
            fp16_row_to_fp32(embed_f16_ + static_cast<size_t>(tokens[t]) * D, batch_x_.data() + static_cast<size_t>(t) * D, D);

        for (uint32_t l = 0; l < hdr_.L; ++l) {
            const LayerView& lv = layers_[l];
            for (int t = 0; t < T; ++t) {
                rms_norm_mul(batch_x_.data() + static_cast<size_t>(t) * D, lv.op_norm, batch_h_.data() + static_cast<size_t>(t) * D, D, hdr_.rms_eps);
                quantize_x_fast_q8_g64(batch_h_.data() + static_cast<size_t>(t) * D, batch_fq8_d_.data() + static_cast<size_t>(t) * ng_d, D);
            }

            if (!lv.is_attn) {
                pool_.parallel_for(3 * D, [&](int r0, int r1, int) {
                    q4_fast_matmul_l1tiled_range<false>(lv.in_proj, batch_fq8_d_.data(), batch_bcx_.data(), T, 3 * D, r0, r1, ng_d);
                }, 32);
                const int ci = conv_layer_idx_[l];
                float* st = conv_states_[ci].data(), *s0 = st, *s1 = st + D, *s2 = st + 2 * D;
                const float* cw = lv.conv_w;
                float* bx_log = conv_bx_log_[ci].data();
                for (int t = 0; t < T; ++t) {
                    const float* Bv = batch_bcx_.data() + static_cast<size_t>(t) * 3 * D, *Cv = Bv + D, *uv = Bv + 2 * D;
                    float* dst_h = batch_h_.data() + static_cast<size_t>(t) * D;
                    float* dst_log = bx_log + static_cast<size_t>(t) * D;
                    for (int j = 0; j < D; ++j) {
                        float bx = Bv[j] * uv[j]; dst_log[j] = bx;
                        float v0 = s1[j], v1 = s2[j]; s0[j] = v0; s1[j] = v1; s2[j] = bx;
                        dst_h[j] = Cv[j] * (cw[j * 3 + 0] * v0 + cw[j * 3 + 1] * v1 + cw[j * 3 + 2] * bx);
                    }
                    quantize_x_fast_q8_g64(dst_h, batch_fq8_d_.data() + static_cast<size_t>(t) * ng_d, D);
                }
                pool_.parallel_for(D, [&](int r0, int r1, int) {
                    q4_fast_matmul_l1tiled_range<true>(lv.conv_out, batch_fq8_d_.data(), batch_x_.data(), T, D, r0, r1, ng_d);
                }, 32);
            } else {
                const int qkv_rows = D + 2 * kv_dim;
                pool_.parallel_for(qkv_rows, [&](int r0, int r1, int) {
                    q4_fast_matmul_l1tiled_range<false>(lv.qkv_proj, batch_fq8_d_.data(), batch_qkv_.data(), T, qkv_rows, r0, r1, ng_d);
                }, 32);
                const int ai = attn_layer_idx_[l];
                for (int t = 0; t < T; ++t) {
                    float* row = batch_qkv_.data() + static_cast<size_t>(t) * qkv_rows;
                    float* q = row, *k = row + D, *v = row + D + kv_dim;
                    int p = start_pos + t;
                    for (int h = 0; h < H; ++h) { rms_norm_mul(q + h * HD, lv.q_norm, q + h * HD, HD, hdr_.rms_eps); apply_rope_head(q + h * HD, p); }
                    for (int h = 0; h < KV; ++h) { rms_norm_mul(k + h * HD, lv.k_norm, k + h * HD, HD, hdr_.rms_eps); apply_rope_head(k + h * HD, p); }
                    std::memcpy(k_cache_[ai].data() + static_cast<size_t>(p) * kv_dim, k, static_cast<size_t>(kv_dim) * sizeof(float));
                    std::memcpy(v_cache_[ai].data() + static_cast<size_t>(p) * kv_dim, v, static_cast<size_t>(kv_dim) * sizeof(float));
                }
                const float scale = 1.0f / std::sqrt(static_cast<float>(HD));
                const float* kc = k_cache_[ai].data(), *vc = v_cache_[ai].data();
                pool_.parallel_for(H, [&](int h0, int h1, int tid) {
                    float* sbuf = attn_scores_.data() + static_cast<size_t>(tid) * max_ctx_;
                    for (int h = h0; h < h1; ++h) {
                        const int kvh = h / kv_group;
                        for (int ti = 0; ti < T; ++ti) {
                            neon_attn_head_2pass(
                                batch_qkv_.data() + static_cast<size_t>(ti) * qkv_rows + h * HD,
                                kc, vc, batch_attn_.data() + static_cast<size_t>(ti) * D + h * HD,
                                sbuf, start_pos + ti + 1, kv_dim, kvh, HD, scale);
                        }
                    }
                }, 1);
                for (int t = 0; t < T; ++t)
                    quantize_x_fast_q8_g64(batch_attn_.data() + static_cast<size_t>(t) * D, batch_fq8_d_.data() + static_cast<size_t>(t) * ng_d, D);
                pool_.parallel_for(D, [&](int r0, int r1, int) {
                    q4_fast_matmul_l1tiled_range<true>(lv.attn_out, batch_fq8_d_.data(), batch_x_.data(), T, D, r0, r1, ng_d);
                }, 32);
            }

            for (int t = 0; t < T; ++t) {
                rms_norm_mul(batch_x_.data() + static_cast<size_t>(t) * D, lv.ffn_norm, batch_h_.data() + static_cast<size_t>(t) * D, D, hdr_.rms_eps);
                quantize_x_fast_q8_g64(batch_h_.data() + static_cast<size_t>(t) * D, batch_fq8_d_.data() + static_cast<size_t>(t) * ng_d, D);
            }
            pool_.parallel_for(ng_i, [&](int g0, int g1, int) {
                int r0 = g0 << 6, r1 = g1 << 6;
                q4_fast_matmul_l1tiled_range<false>(lv.w1, batch_fq8_d_.data(), batch_g_.data(), T, inter, r0, r1, ng_d);
                q4_fast_matmul_l1tiled_range<false>(lv.w3, batch_fq8_d_.data(), batch_u_.data(), T, inter, r0, r1, ng_d);
                for (int t = 0; t < T; ++t) {
                    float* gp = batch_g_.data() + static_cast<size_t>(t) * inter;
                    const float* up = batch_u_.data() + static_cast<size_t>(t) * inter;
                    int i = r0;
#if defined(__aarch64__)
                    for (; i + 4 <= r1; i += 4)
                        vst1q_f32(gp + i, vmulq_f32(fast_siluf_x4(vld1q_f32(gp + i)), vld1q_f32(up + i)));
#endif
                    for (; i < r1; ++i) { float g = gp[i]; gp[i] = (g / (1.0f + std::exp(-g))) * up[i]; }
                    quantize_x_fast_q8_g64(gp + r0, batch_fq8_i_.data() + static_cast<size_t>(t) * ng_i + g0, r1 - r0);
                }
            }, 1);
            pool_.parallel_for(D, [&](int r0, int r1, int) {
                q4_fast_matmul_l1tiled_range<true>(lv.w2, batch_fq8_i_.data(), batch_x_.data(), T, D, r0, r1, ng_i);
            }, 32);
        }

        pos_ = start_pos + T;
        for (int t = 0; t < T; ++t)
            rms_norm_mul(batch_x_.data() + static_cast<size_t>(t) * D, emb_norm_, out_h + static_cast<size_t>(t) * D, D, hdr_.rms_eps);
    }

    sqw4::ThreadPool pool_;
    int fd_ = -1;
    void* mmap_ptr_ = nullptr;
    size_t mmap_size_ = 0;
    LfmHeader hdr_{};
    std::vector<int> layer_types_;
    std::vector<LayerView> layers_;
    std::vector<int> conv_layer_idx_, attn_layer_idx_;
    int n_conv_ = 0, n_attn_ = 0;

    const uint16_t*   embed_f16_ = nullptr;
    const float*      emb_norm_ = nullptr;
    const float*      emb_mean_ = nullptr;
    const uint16_t*   centroids_f16_ = nullptr;
    const int32_t*    offsets_ = nullptr;
    const int32_t*    order_ = nullptr;
    const int32_t*    hot_ids_ = nullptr;
    const BlockQ4G64* hot_q4_ = nullptr;
    const BlockQ4G64* lm_head_q4_ = nullptr;

    int max_ctx_ = 8192, pos_ = 0, pos_snap_ = 0;
    int nprobe_ = 16, suffix_k_ = 6;

    std::vector<AlignedBuffer<float>> conv_states_, conv_snap_, conv_bx_log_, k_cache_, v_cache_;
    AlignedBuffer<float> rope_cos_, rope_sin_, attn_scores_;
    AlignedBuffer<float> x_, h_, cur_h_, bcx_, qkv_, attn_out_, ffn_g_, ffn_u_;
    AlignedBuffer<BlockQ8G64> xq_d_;
    AlignedBuffer<FastQ8G64> fq8_d_;
    std::vector<float> c_scores_;
    std::vector<int> c_idx_;
    float best_v_[64]{};
    int32_t best_i_[64]{};

    AlignedBuffer<float> batch_x_, batch_h_, batch_bcx_, batch_qkv_, batch_attn_, batch_g_, batch_u_;
    AlignedBuffer<FastQ8G64> batch_fq8_d_, batch_fq8_i_;
    std::vector<int32_t> history_;
};

} // namespace lfm

extern "C" {
void* lfm_create(const char* path, int threads, int max_ctx) { return new lfm::LfmEngine(path, threads, max_ctx); }
void  lfm_destroy(void* ptr) { delete static_cast<lfm::LfmEngine*>(ptr); }
void  lfm_reset(void* ptr) { static_cast<lfm::LfmEngine*>(ptr)->reset(); }
void  lfm_set_params(void* ptr, int nprobe, int suffix_k) { static_cast<lfm::LfmEngine*>(ptr)->set_params(nprobe, suffix_k); }
int   lfm_vocab_size(void* ptr) { return static_cast<lfm::LfmEngine*>(ptr)->vocab_size(); }
int   lfm_hidden_size(void* ptr) { return static_cast<lfm::LfmEngine*>(ptr)->hidden_size(); }
void  lfm_eval_tokens(void* ptr, const int32_t* tokens, int T, float* out_h_last) { static_cast<lfm::LfmEngine*>(ptr)->eval_tokens(tokens, T, out_h_last); }
void  lfm_compute_full_logits(void* ptr, const float* h, float* out_logits) { static_cast<lfm::LfmEngine*>(ptr)->compute_full_logits(h, out_logits); }
int   lfm_generate_greedy(void* ptr, const int32_t* new_tokens, int n_new, int max_gen,
                          const int32_t* stop_ids, int n_stop, int32_t* out_tokens, lfm::LfmStats* stats) {
    return static_cast<lfm::LfmEngine*>(ptr)->generate_greedy(new_tokens, n_new, max_gen, stop_ids, n_stop, out_tokens, stats);
}
}
