#pragma once
// Exact geometric cone bound + INT8 residual-norm upper bound for the output matrix (LM head).
//
// Given a hidden vector y in R^D and V vocabulary rows w_i in R^D:
//   1. Let c = mean_i(w_i) and u = final_layernorm_bias / ||final_layernorm_bias||.
//   2. Decompose each centered row (w_i - c) = p_i * u + w_{i,perp}, with r_i = ||w_{i,perp}||.
//   3. Group rows into projection bins [p_low, p_high] and sort each bin by decreasing r_i.
//   4. For query y, let c_y = c . y, d = u . y, and h = sqrt(||y||^2 - d^2).
//      By Cauchy-Schwarz, every row in the bin starting at tile t satisfies:
//          w_i . y <= c_y + max(p_low * d, p_high * d) + r_max(t) * h.
//      As soon as that upper bound falls below the current K-th best score, the rest of the bin
//      is skipped without touching its memory.
//   5. Surviving 16-row tiles are scored with ARM NEON INT8 dot products (vdotq_laneq_s32) plus
//      rigorous quantization-error bounds; only rows whose INT8 upper bound can still enter the
//      top-K receive a full FP32 dot product, with deterministic tie-breaking by token ID.

#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

template <int K_MAX = 12>
struct TopKChoice {
    static constexpr int K = K_MAX;
    int ids[K];
    float values[K];

    void clear() {
        std::fill_n(values, K, -1e30f);
        std::fill_n(ids, K, -1);
    }

    inline void insert(int id, float v) {
        int j = K - 1;
        auto wins = [&](int k) {
            return v > values[k] || (v == values[k] && id < ids[k]);
        };
        if (!wins(j)) return;
        while (j > 0 && wins(j - 1)) {
            values[j] = values[j - 1];
            ids[j] = ids[j - 1];
            --j;
        }
        ids[j] = id;
        values[j] = v;
    }
};

inline float neon_dot_f32(const float *w, const float *x, int n) {
    float32x4_t a = {}, b = {}, c = {}, d = {};
    for (int j = 0; j < n; j += 16) {
        a = vfmaq_f32(a, vld1q_f32(x + j), vld1q_f32(w + j));
        b = vfmaq_f32(b, vld1q_f32(x + j + 4), vld1q_f32(w + j + 4));
        c = vfmaq_f32(c, vld1q_f32(x + j + 8), vld1q_f32(w + j + 8));
        d = vfmaq_f32(d, vld1q_f32(x + j + 12), vld1q_f32(w + j + 12));
    }
    return vaddvq_f32((a + b) + (c + d));
}

template <int D>
inline float neon_quant_i8(const float *x, int8_t *q) {
    float32x4_t m = vdupq_n_f32(1e-12f);
    for (int j = 0; j < D; j += 4)
        m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + j)));
    float scale = vmaxvq_f32(m) * (1.f / 127.f);
    float inv = 1.f / scale;
    for (int j = 0; j < D; j += 16) {
        auto l = vmovn_s32(vcvtnq_s32_f32(vld1q_f32(x + j) * inv));
        auto h = vmovn_high_s32(l, vcvtnq_s32_f32(vld1q_f32(x + j + 4) * inv));
        auto u = vmovn_s32(vcvtnq_s32_f32(vld1q_f32(x + j + 8) * inv));
        auto v = vmovn_high_s32(u, vcvtnq_s32_f32(vld1q_f32(x + j + 12) * inv));
        vst1q_s8(q + j, vmovn_high_s16(vmovn_s16(h), v));
    }
    return scale;
}

template <int V, int D>
struct ConeBoundedHead {
    static_assert(D % 16 == 0, "D must be a multiple of 16");
    static constexpr int BINS = 32;
    static constexpr int MAX_SLOTS = ((V + 15) / 16 + BINS) * 16;

    struct alignas(64) Tile {
        int8_t w[16 * D];
        float scale[16], error[16], weight[16];
    };

    struct Range {
        int begin, end;
        float low, high;
    };

    const float *emb_base = nullptr;
    std::vector<Tile> tile;
    std::vector<int> ids;
    std::vector<float> rad;
    float center[D]{}, axis[D]{};
    std::vector<Range> groups;

    uint64_t steps = 0;
    uint64_t compact_tested = 0;
    uint64_t full_checked = 0;

    static std::pair<float, float> lengths(const float *x, const int8_t *q, float scale) {
        double sum = 0.0, diff = 0.0;
        for (int j = 0; j < D; ++j) {
            double a = x[j];
            double d = a - double(scale) * q[j];
            sum += a * a;
            diff += d * d;
        }
        return {float(std::sqrt(sum)), float(std::sqrt(diff))};
    }

    ConeBoundedHead(const float *emb, const float *ln_bias)
        : emb_base(emb), tile(MAX_SLOTS / 16), ids(MAX_SLOTS, -1), rad(MAX_SLOTS / 16, 0.f) {
        double mag = 0.0;
        for (int j = 0; j < D; ++j) mag += double(ln_bias[j]) * ln_bias[j];
        double inv_mag = mag > 0.0 ? 1.0 / std::sqrt(mag) : 0.0;

        for (int j = 0; j < D; ++j) {
            double total = 0.0;
            for (int i = 0; i < V; ++i) total += emb[size_t(i) * D + j];
            center[j] = float(total / V);
            axis[j] = float(ln_bias[j] * inv_mag);
        }

        std::vector<float> proj(V), radius(V);
        std::vector<int> bucket[BINS];
        for (int i = 0; i < V; ++i) {
            double s = 0.0, h = 0.0;
            const float *row = emb + size_t(i) * D;
            for (int j = 0; j < D; ++j) {
                double x = double(row[j]) - center[j];
                s += x * axis[j];
                h += x * x;
            }
            proj[i] = float(s);
            radius[i] = float(std::sqrt(std::max(0.0, h - s * s)));
            int b = std::clamp(int(std::floor(s * 16.0)) + 10, 0, BINS - 1);
            bucket[b].push_back(i);
        }

        int t = 0;
        for (int b = BINS - 1; b >= 0; --b) {
            auto &list = bucket[b];
            if (list.empty()) continue;
            std::sort(list.begin(), list.end(), [&](int a, int c) {
                return radius[a] > radius[c];
            });
            Range g{t, t, 1e30f, -1e30f};
            for (int i = 0; i < int(list.size()); i += 16, ++t) {
                rad[t] = radius[list[i]];
                auto &z = tile[t];
                std::memset(&z, 0, sizeof(Tile));
                for (int j = 0; j < 16; ++j) {
                    int id = (i + j < int(list.size())) ? list[i + j] : -1;
                    ids[t * 16 + j] = id;
                    if (id < 0) continue;
                    g.low = std::min(g.low, proj[id]);
                    g.high = std::max(g.high, proj[id]);
                    const float *w = emb + size_t(id) * D;
                    alignas(64) int8_t q[D];
                    z.scale[j] = neon_quant_i8<D>(w, q);
                    for (int k = 0; k < D; k += 4)
                        std::memcpy(z.w + 16 * k + j * 4, q + k, 4);
                    auto [n, e] = lengths(w, q, z.scale[j]);
                    z.error[j] = e;
                    z.weight[j] = n + e;
                }
            }
            g.end = t;
            groups.push_back(g);
        }
    }

    void reset_counters() {
        steps = compact_tested = full_checked = 0;
    }

    template <int K>
    void choose(const float *y, TopKChoice<K> &a, float radius_factor = 1.0f) {
        alignas(64) int8_t q[D];
        float sy = neon_quant_i8<D>(y, q);
        auto [norm, loss] = lengths(y, q, sy);
        float u = 1.0001f * norm;
        float v = 1.0001f * loss + 1e-4f * norm;
        float c = neon_dot_f32(center, y, D);
        float d = neon_dot_f32(axis, y, D);
        float r = radius_factor * std::sqrt(std::max(0.f, norm * norm - d * d) + 1e-5f * norm * norm);
        ++steps;

        for (const auto &g : groups) {
            float z0 = c + std::max(g.low * d, g.high * d) + 1e-3f * norm + 1e-5f;
            if (z0 + rad[g.begin] * r < a.values[K - 1]) continue;
            for (int t = g.begin; t < g.end; ++t) {
                if (z0 + rad[t] * r < a.values[K - 1]) break;
                compact_tested += 16;
                const auto &z = tile[t];
                int32x4_t acc[4] = {};
                #pragma clang loop unroll_count(2)
                for (int k = 0; k < D / 16; ++k) {
                    auto h = vld1q_s8(q + k * 16);
                    #define CONE_SLICE(j) \
                        for (int l = 0; l < 4; ++l) \
                            acc[l] = vdotq_laneq_s32(acc[l], vld1q_s8(z.w + k * 256 + (j) * 64 + l * 16), h, j);
                    CONE_SLICE(0)
                    CONE_SLICE(1)
                    CONE_SLICE(2)
                    CONE_SLICE(3)
                    #undef CONE_SLICE
                }
                float upper[16];
                auto mx = vdupq_n_f32(-1e30f);
                for (int k = 0; k < 4; ++k) {
                    auto val = vcvtq_f32_s32(acc[k]) * (sy * vld1q_f32(z.scale + 4 * k));
                    val = vfmaq_n_f32(val, vld1q_f32(z.error + 4 * k), u);
                    val = vfmaq_n_f32(val, vld1q_f32(z.weight + 4 * k), v);
                    mx = vmaxq_f32(mx, val);
                    vst1q_f32(upper + 4 * k, val);
                }
                if (vmaxvq_f32(mx) + 1e-5f < a.values[K - 1]) continue;
                for (int k = 0; k < 16; ++k) {
                    if (upper[k] + 1e-5f < a.values[K - 1]) continue;
                    int id = ids[t * 16 + k];
                    if (id >= 0) {
                        a.insert(id, neon_dot_f32(emb_base + size_t(id) * D, y, D));
                        ++full_checked;
                    }
                }
            }
        }
    }
};
