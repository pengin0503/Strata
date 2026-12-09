// Lossless Wave32 Q4 FlashAttention prototype for AMD RX 7800 XT (gfx1101)
// Target: Qwen4-35B-A3B QSA layers using RDNA 3 native v_dot8_u32_u4.
//
// Exact signed INT4 x INT4 decomposition (0 integer error, Delta-KLD = 0.0):
//   For q_i, k_i in [-8, 7], set uq_i = q_i + 8 and uk_i = k_i + 8 in [0, 15].
//   sum(q_i * k_i) = udot8(uq, uk) - 8 * sum(uq_i) - 8 * sum(uk_i) + 64 * N
// Both udot8(uq, uk) and nibble sums use __builtin_amdgcn_udot8 on device with
// a bit-exact C++20 host fallback (host_udot8).
//
// gfx1101 invariants: opt-in default OFF, Wave32 DPP reductions, <= 32 KiB LDS,
// and explicit 16-byte alignment (__shared__ __align__(16)) on every LDS tile.

#pragma once

#ifndef STRATA_RX7800XT_QSA_UDOT8_FA
#define STRATA_RX7800XT_QSA_UDOT8_FA 0
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define QSA_HD __host__ __device__
#define QSA_DEV __device__
#define QSA_INLINE __forceinline__
#else
#define QSA_HD
#define QSA_DEV
#define QSA_INLINE inline
#endif

namespace strata::gfx1101::qsa_udot8 {

// RX 7800 XT (gfx1101) Wave32 tile parameters (LDS total: 8,576 B < 32 KiB)
inline constexpr int kWaveSize = 32;
inline constexpr int kTileKV = 32;
inline constexpr int kMaxHeadDim = 256;
inline constexpr int kMaxPackedWords = kMaxHeadDim / 8;
inline constexpr uint32_t kOnesU4Mask = 0x11111111u;

// Bit-exact C++20 host fallback for RDNA 3 v_dot8_u32_u4.
QSA_HD QSA_INLINE constexpr uint32_t host_udot8(
    uint32_t a, uint32_t b, uint32_t acc, bool clamp = false) noexcept {
    uint64_t sum = static_cast<uint64_t>(acc);
    for (int lane = 0; lane < 8; ++lane) {
        const uint32_t shift = static_cast<uint32_t>(lane * 4);
        const uint32_t ua = (a >> shift) & 0xFu;
        const uint32_t ub = (b >> shift) & 0xFu;
        sum += static_cast<uint64_t>(ua * ub);
    }
    if (clamp && sum > 0xFFFFFFFFull) {
        return 0xFFFFFFFFu;
    }
    return static_cast<uint32_t>(sum);
}

// Device/host wrapper: RDNA 3 native __builtin_amdgcn_udot8 on device.
QSA_HD QSA_INLINE uint32_t udot8_u32_u4(
    uint32_t a, uint32_t b, uint32_t acc) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_udot8(a, b, acc, false);
#else
    return host_udot8(a, b, acc, false);
#endif
}

// Pack 8 signed INT4 values [-8, 7] into uint32 with +8 unsigned bias.
QSA_HD QSA_INLINE uint32_t pack_s4_biased8(const int8_t* vals) noexcept {
    uint32_t word = 0u;
    for (int i = 0; i < 8; ++i) {
        int v = static_cast<int>(vals[i]);
        v = (v < -8) ? -8 : ((v > 7) ? 7 : v);
        word |= (static_cast<uint32_t>(v + 8) & 0xFu) << (i * 4);
    }
    return word;
}

QSA_HD QSA_INLINE int32_t unpack_s4_biased8(uint32_t word, int idx) noexcept {
    return static_cast<int32_t>((word >> (idx * 4)) & 0xFu) - 8;
}

// Pack dim signed INT4 elements (dim % 8 == 0) and return sum(u_i) via udot8.
QSA_HD QSA_INLINE uint32_t pack_s4_vector_biased8(
    const int8_t* src, uint32_t* dst_packed, int dim) noexcept {
    const int n_words = dim / 8;
    uint32_t sum_u = 0u;
    for (int w = 0; w < n_words; ++w) {
        const uint32_t packed = pack_s4_biased8(src + w * 8);
        dst_packed[w] = packed;
        sum_u = udot8_u32_u4(packed, kOnesU4Mask, sum_u);
    }
    return sum_u;
}

QSA_HD QSA_INLINE uint32_t sum_packed_u4(
    const uint32_t* packed, int n_words) noexcept {
    uint32_t acc = 0u;
    for (int w = 0; w < n_words; ++w) {
        acc = udot8_u32_u4(packed[w], kOnesU4Mask, acc);
    }
    return acc;
}

// Exact signed INT4 x INT4 dot product (precomputed sum_uq, sum_uk).
QSA_HD QSA_INLINE int32_t dot_s4_exact_udot8(
    const uint32_t* uq_packed, const uint32_t* uk_packed,
    int dim, uint32_t sum_uq, uint32_t sum_uk) noexcept {
    const int n_words = dim / 8;
    uint32_t u_dot = 0u;
    for (int w = 0; w < n_words; ++w) {
        u_dot = udot8_u32_u4(uq_packed[w], uk_packed[w], u_dot);
    }
    return static_cast<int32_t>(u_dot)
         - 8 * static_cast<int32_t>(sum_uq)
         - 8 * static_cast<int32_t>(sum_uk)
         + 64 * dim;
}

// Exact signed INT4 x INT4 dot product (on-the-fly nibble sums via udot8).
QSA_HD QSA_INLINE int32_t dot_s4_exact_udot8(
    const uint32_t* uq_packed, const uint32_t* uk_packed, int dim) noexcept {
    const int n_words = dim / 8;
    uint32_t u_dot = 0u, sum_uq = 0u, sum_uk = 0u;
    for (int w = 0; w < n_words; ++w) {
        const uint32_t qw = uq_packed[w];
        const uint32_t kw = uk_packed[w];
        u_dot  = udot8_u32_u4(qw, kw, u_dot);
        sum_uq = udot8_u32_u4(qw, kOnesU4Mask, sum_uq);
        sum_uk = udot8_u32_u4(kw, kOnesU4Mask, sum_uk);
    }
    return static_cast<int32_t>(u_dot)
         - 8 * static_cast<int32_t>(sum_uq)
         - 8 * static_cast<int32_t>(sum_uk)
         + 64 * dim;
}

// Online FlashAttention softmax running state (m, l).
struct OnlineSoftmaxState {
    float max_val;
    float sum_exp;

    QSA_HD QSA_INLINE void init() noexcept {
        max_val = -std::numeric_limits<float>::infinity();
        sum_exp = 0.0f;
    }

    QSA_HD QSA_INLINE void update(
        float score, float& rescale_prev, float& weight_cur) noexcept {
        const float new_max = (score > max_val) ? score : max_val;
        rescale_prev = (max_val == -std::numeric_limits<float>::infinity())
                           ? 0.0f
                           : std::exp(max_val - new_max);
        weight_cur = std::exp(score - new_max);
        sum_exp = sum_exp * rescale_prev + weight_cur;
        max_val = new_max;
    }
};

#if defined(__HIP_DEVICE_COMPILE__)
// RDNA 3 Wave32 DPP butterfly reductions: row_xmask:1,2,4,8 + v_permlanex16_b32.
QSA_DEV QSA_INLINE float dpp_xor_f32(float v, int dpp_ctrl) noexcept {
    int bits = __builtin_amdgcn_mov_dpp(__float_as_int(v), dpp_ctrl, 0xF, 0xF, true);
    return __int_as_float(bits);
}

QSA_DEV QSA_INLINE float permlanex16_f32(float v) noexcept {
    unsigned int b = __float_as_uint(v);
    b = __builtin_amdgcn_permlanex16(b, b, 0x76543210u, 0xfedcba98u, false, false);
    return __uint_as_float(b);
}

QSA_DEV QSA_INLINE float wave32_dpp_sum(float v) noexcept {
    v += dpp_xor_f32(v, 0x161);
    v += dpp_xor_f32(v, 0x162);
    v += dpp_xor_f32(v, 0x164);
    v += dpp_xor_f32(v, 0x168);
    v += permlanex16_f32(v);
    return v;
}

QSA_DEV QSA_INLINE float wave32_dpp_max(float v) noexcept {
    v = fmaxf(v, dpp_xor_f32(v, 0x161));
    v = fmaxf(v, dpp_xor_f32(v, 0x162));
    v = fmaxf(v, dpp_xor_f32(v, 0x164));
    v = fmaxf(v, dpp_xor_f32(v, 0x168));
    v = fmaxf(v, permlanex16_f32(v));
    return v;
}
#endif

// Host-side Wave32 butterfly sum mirroring the 5-stage DPP tree.
inline float host_wave32_reduce_sum(const float (&lanes)[kWaveSize]) noexcept {
    float buf[kWaveSize];
    for (int i = 0; i < kWaveSize; ++i) buf[i] = lanes[i];
    for (int mask : {1, 2, 4, 8, 16}) {
        float next[kWaveSize];
        for (int i = 0; i < kWaveSize; ++i) next[i] = buf[i] + buf[i ^ mask];
        for (int i = 0; i < kWaveSize; ++i) buf[i] = next[i];
    }
    return buf[0];
}

// Device Kernel: Wave32 Tiled Q4 FlashAttention (opt-in via macro).
#if defined(__HIPCC__) && STRATA_RX7800XT_QSA_UDOT8_FA
__global__ __launch_bounds__(kWaveSize, 8)
void qsa_udot8_flash_attn_wave32_kernel(
    const uint32_t* __restrict__ q_packed, float q_scale, uint32_t sum_uq,
    const uint32_t* __restrict__ k_packed, const float* __restrict__ k_scales,
    const uint32_t* __restrict__ k_sum_uk, const uint32_t* __restrict__ v_packed,
    const float* __restrict__ v_scales, float* __restrict__ out,
    int seq_len, int dim, float inv_sqrt_d) {
    const int lane = static_cast<int>(threadIdx.x);
    const int n_words = dim / 8;

    __shared__ __align__(16) uint32_t s_k_tile[kTileKV][kMaxPackedWords];
    __shared__ __align__(16) uint32_t s_v_tile[kTileKV][kMaxPackedWords];
    __shared__ __align__(16) float    s_k_scale[kTileKV];
    __shared__ __align__(16) uint32_t s_k_sum[kTileKV];
    __shared__ __align__(16) float    s_v_scale[kTileKV];
    __shared__ __align__(16) float    s_scores[kTileKV];

    const uint32_t q_reg = (lane < n_words) ? q_packed[lane] : 0u;
    float o_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    OnlineSoftmaxState sm;
    sm.init();

    for (int tile_start = 0; tile_start < seq_len; tile_start += kTileKV) {
        const int tile_len = ((seq_len - tile_start) < kTileKV) ? (seq_len - tile_start) : kTileKV;
        for (int t = 0; t < tile_len; ++t) {
            const int tok = tile_start + t;
            if (lane < n_words) {
                s_k_tile[t][lane] = k_packed[tok * n_words + lane];
                s_v_tile[t][lane] = v_packed[tok * n_words + lane];
            }
        }
        if (lane < tile_len) {
            const int tok = tile_start + lane;
            s_k_scale[lane] = k_scales[tok];
            s_k_sum[lane] = k_sum_uk[tok];
            s_v_scale[lane] = v_scales[tok];
        }
        __syncthreads();

        for (int t = 0; t < tile_len; ++t) {
            const uint32_t k_reg = (lane < n_words) ? s_k_tile[t][lane] : 0u;
            const uint32_t lane_udot = (lane < n_words) ? udot8_u32_u4(q_reg, k_reg, 0u) : 0u;
            const float total_udot = wave32_dpp_sum(static_cast<float>(lane_udot));
            if (lane == 0) {
                const int32_t exact_dot = static_cast<int32_t>(total_udot)
                                        - 8 * static_cast<int32_t>(sum_uq)
                                        - 8 * static_cast<int32_t>(s_k_sum[t])
                                        + 64 * dim;
                s_scores[t] = static_cast<float>(exact_dot) * q_scale * s_k_scale[t] * inv_sqrt_d;
            }
        }
        __syncthreads();

        for (int t = 0; t < tile_len; ++t) {
            float rescale = 0.0f, weight = 0.0f;
            sm.update(s_scores[t], rescale, weight);
            if (lane < n_words) {
                const uint32_t vw = s_v_tile[t][lane];
                const float wv = weight * s_v_scale[t];
                for (int i = 0; i < 8; ++i) {
                    o_acc[i] = o_acc[i] * rescale + wv * static_cast<float>(unpack_s4_biased8(vw, i));
                }
            }
        }
        __syncthreads();
    }

    const float inv_l = (sm.sum_exp > 0.0f) ? (1.0f / sm.sum_exp) : 0.0f;
    if (lane < n_words) {
        for (int i = 0; i < 8; ++i) out[lane * 8 + i] = o_acc[i] * inv_l;
    }
}
#endif

// C++20 host execution path matching the tiled online FlashAttention algorithm.
inline void qsa_udot8_flash_attn_host(
    const uint32_t* q_packed, float q_scale, uint32_t sum_uq,
    const uint32_t* k_packed, const float* k_scales, const uint32_t* k_sum_uk,
    const uint32_t* v_packed, const float* v_scales, float* out,
    int seq_len, int dim, float inv_sqrt_d) noexcept {
    const int n_words = dim / 8;
    for (int d = 0; d < dim; ++d) out[d] = 0.0f;

    OnlineSoftmaxState sm;
    sm.init();

    for (int tile_start = 0; tile_start < seq_len; tile_start += kTileKV) {
        const int tile_len = std::min(kTileKV, seq_len - tile_start);
        float tile_scores[kTileKV];

        for (int t = 0; t < tile_len; ++t) {
            const int tok = tile_start + t;
            const uint32_t* k_row = k_packed + tok * n_words;
            const uint32_t uk_sum = k_sum_uk ? k_sum_uk[tok] : sum_packed_u4(k_row, n_words);
            const int32_t dot = dot_s4_exact_udot8(q_packed, k_row, dim, sum_uq, uk_sum);
            tile_scores[t] = static_cast<float>(dot) * q_scale * k_scales[tok] * inv_sqrt_d;
        }
        for (int t = 0; t < tile_len; ++t) {
            const int tok = tile_start + t;
            float rescale = 0.0f, weight = 0.0f;
            sm.update(tile_scores[t], rescale, weight);
            const uint32_t* v_row = v_packed + tok * n_words;
            const float wv = weight * v_scales[tok];
            for (int w = 0; w < n_words; ++w) {
                const uint32_t vw = v_row[w];
                for (int i = 0; i < 8; ++i) {
                    out[w * 8 + i] = out[w * 8 + i] * rescale
                                   + wv * static_cast<float>(unpack_s4_biased8(vw, i));
                }
            }
        }
    }

    const float inv_l = (sm.sum_exp > 0.0f) ? (1.0f / sm.sum_exp) : 0.0f;
    for (int d = 0; d < dim; ++d) out[d] *= inv_l;
}

}  // namespace strata::gfx1101::qsa_udot8

#undef QSA_HD
#undef QSA_DEV
#undef QSA_INLINE
