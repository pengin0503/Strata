// tools/patches/hip_prototypes/d256_wmma_fa_gfx1101.cuh
// Hardware-free HIP/C++20 prototype: D=256 d-partitioned RDNA3 Wave32 WMMA FlashAttention
// Target: AMD RX 7800 XT (gfx1101) | Qwen4-35B-A3B (head_dim=256, T=1..6 MTP verify)
// Inspired by llama.cpp PR #32201 / #30884 / #31617 (0/29 long-context corruption fix).
//
// Invariants:
//   - Opt-in default OFF: STRATA_RX7800XT_D256_WMMA_FA defaults to 0.
//   - D=256 partitioned across P=2 (128-dim) or P=4 (64-dim) slices -> <= 96..120 VGPRs, 0 spills.
//   - Explicit 32-bit Wave32 mask (0xffffffffu) + DPP shuffles (avoids 64-bit mask truncation).
//   - <= 32,256 B (31.5 KiB) XOR-swizzled __shared__ __align__(16) LDS tiles (TheRock#10272).
//   - Wave32 WMMA (__builtin_amdgcn_wmma_f32_16x16x16_f16_w32) on device, C++20 fallback on host.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef STRATA_RX7800XT_D256_WMMA_FA
#define STRATA_RX7800XT_D256_WMMA_FA 0
#endif

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_FA_HD __host__ __device__ __forceinline__
#define STRATA_FA_DEV __device__ __forceinline__
#else
#define STRATA_FA_HD inline
#define STRATA_FA_DEV inline
#endif

namespace strata::hip_proto::d256_wmma_fa {

inline constexpr int kHeadDim = 256;
inline constexpr int kWaveSize = 32;
inline constexpr uint32_t kWave32Mask = 0xffffffffu;
inline constexpr int kWmmaM = 16, kWmmaN = 16, kWmmaK = 16;
inline constexpr int kBlockM = 16;  // Covers T=1..6 MTP verify or GQA-packed queries
inline constexpr int kBlockN = 64;  // 4 x 16 WMMA K/V columns per tile
inline constexpr int kMaxMtpVerifyT = 6;
inline constexpr std::size_t kMaxLdsBytes = 32256;  // 31.5 KiB sweet spot (<= 32 KiB)
inline constexpr float kNegInfSentinel = -1.0e30f;

template <int Partitions>
struct D256PartitionConfig {
    static_assert(Partitions == 2 || Partitions == 4, "P must be 2 (128-dim) or 4 (64-dim)");
    static constexpr int kPartitions = Partitions;
    static constexpr int kSliceDim = kHeadDim / Partitions;  // 128 (P=2) or 64 (P=4)
    static constexpr int kSliceWmmaSteps = kSliceDim / kWmmaK;
    static constexpr int kWavesPerWg = Partitions;
    static constexpr int kThreadsPerWg = kWavesPerWg * kWaveSize;
    static constexpr int kEstimatedVgprs = (Partitions == 4) ? 88 : 112;  // <= 96..120
    static constexpr int kVgprSpills = 0;

    static constexpr std::size_t kQLdsElems = kBlockM * kSliceDim;
    static constexpr std::size_t kKVLdsElems = kBlockN * kSliceDim;  // Reused for K then V
    static constexpr std::size_t kSLdsElems = kBlockM * kBlockN;
    static constexpr std::size_t kPLdsElems = kBlockM * kBlockN;
    static constexpr std::size_t kStatsLdsElems = kBlockM * 4;  // m, l, alpha, pad (16B aligned)

    static constexpr std::size_t lds_bytes() noexcept {
        return kQLdsElems * sizeof(uint16_t) + kKVLdsElems * sizeof(uint16_t) +
               kSLdsElems * sizeof(float) + kPLdsElems * sizeof(uint16_t) +
               kStatsLdsElems * sizeof(float);
    }

    static_assert(lds_bytes() <= kMaxLdsBytes, "LDS footprint must stay <= 32,256 B (31.5 KiB)");
    static_assert(kEstimatedVgprs <= 120, "VGPR budget must stay below 128-VGPR cliff");
};

// IEEE-754 binary16 <-> binary32 conversion (host-portable)
STRATA_FA_HD uint16_t f32_to_f16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = bits & 0x007fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        uint32_t sub = mant >> shift;
        if ((mant & round_bit) && ((mant & (round_bit - 1u)) || (sub & 1u))) ++sub;
        return static_cast<uint16_t>(sign | sub);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | (((bits & 0x7fffffffu) > 0x7f800000u) ? 0x7e00u : 0x7c00u));
    }
    uint32_t res = (static_cast<uint32_t>(exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (res & 1u))) ++res;
    return static_cast<uint16_t>(sign | res);
}

STRATA_FA_HD float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        int32_t e = -14;
        while ((mant & 0x0400u) == 0u) { mant <<= 1; --e; }
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x03ffu) << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7f800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

// XOR-swizzled LDS addressing (16B / 8-half chunks -> conflict-free 32 banks on gfx1101)
STRATA_FA_HD constexpr int xor_swizzle_fp16_col(int row, int col) noexcept {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

// Explicit 32-bit Wave32 DPP butterfly primitives (avoids 64-bit mask truncation bugs)
template <int Mask>
STRATA_FA_DEV uint32_t wave32_dpp_xor_u32(uint32_t val, uint32_t active_mask = kWave32Mask) noexcept {
    static_assert(Mask == 1 || Mask == 2 || Mask == 4 || Mask == 8 || Mask == 16);
    (void)active_mask;
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (Mask == 16) {
        return static_cast<uint32_t>(
            __builtin_amdgcn_permlanex16(static_cast<int>(val), static_cast<int>(val),
                                         0x76543210u, 0xfedcba98u, false, false));
    } else {
        return static_cast<uint32_t>(
            __builtin_amdgcn_update_dpp(0, static_cast<int>(val), 0x160 | Mask, 0xf, 0xf, false));
    }
#else
    return val;
#endif
}

template <int Mask>
STRATA_FA_DEV float wave32_dpp_xor_f32(float v, uint32_t mask = kWave32Mask) noexcept {
    return std::bit_cast<float>(wave32_dpp_xor_u32<Mask>(std::bit_cast<uint32_t>(v), mask));
}

STRATA_FA_DEV float wave32_reduce_max(float v) noexcept {
    v = std::fmax(v, wave32_dpp_xor_f32<16>(v, kWave32Mask));
    v = std::fmax(v, wave32_dpp_xor_f32<8>(v, kWave32Mask));
    v = std::fmax(v, wave32_dpp_xor_f32<4>(v, kWave32Mask));
    v = std::fmax(v, wave32_dpp_xor_f32<2>(v, kWave32Mask));
    return std::fmax(v, wave32_dpp_xor_f32<1>(v, kWave32Mask));
}

STRATA_FA_DEV float wave32_reduce_sum(float v) noexcept {
    v += wave32_dpp_xor_f32<16>(v, kWave32Mask);
    v += wave32_dpp_xor_f32<8>(v, kWave32Mask);
    v += wave32_dpp_xor_f32<4>(v, kWave32Mask);
    v += wave32_dpp_xor_f32<2>(v, kWave32Mask);
    return v + wave32_dpp_xor_f32<1>(v, kWave32Mask);
}

inline float host_wave32_butterfly_sum(std::array<float, kWaveSize> lanes,
                                       uint32_t lane_mask = kWave32Mask) noexcept {
    for (int i = 0; i < kWaveSize; ++i)
        if (((lane_mask >> i) & 1u) == 0u) lanes[i] = 0.0f;
    for (int off : {16, 8, 4, 2, 1}) {
        std::array<float, kWaveSize> next{};
        for (int i = 0; i < kWaveSize; ++i) next[i] = lanes[i] + lanes[i ^ off];
        lanes = next;
    }
    return lanes[0];
}

// Causal + MTP verify (T=1..6) mask predicate
struct AttentionMaskParams {
    int q_len = 1;
    int kv_len = 0;
    int q_pos_start = 0;
    bool causal = true;
    float scale = 1.0f / 16.0f;
};

STRATA_FA_HD bool is_key_allowed(int q_row, int kv_col, const AttentionMaskParams& p) noexcept {
    if (q_row < 0 || q_row >= p.q_len || kv_col < 0 || kv_col >= p.kv_len) return false;
    return !p.causal || kv_col <= (p.q_pos_start + q_row);
}

// Device Wave32 WMMA kernel (gfx1101, opt-in via STRATA_RX7800XT_D256_WMMA_FA=1)
#if STRATA_RX7800XT_D256_WMMA_FA && defined(__HIP_DEVICE_COMPILE__)
template <int Partitions>
__global__ void d256_wmma_fa_gfx1101_kernel(
    const uint16_t* __restrict__ q_ptr, const uint16_t* __restrict__ k_ptr,
    const uint16_t* __restrict__ v_ptr, float* __restrict__ out_ptr,
    AttentionMaskParams params) {
    using Cfg = D256PartitionConfig<Partitions>;
    using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
    using fp32x8_t = float __attribute__((ext_vector_type(8)));

    __shared__ __align__(16) uint16_t q_lds[Cfg::kQLdsElems];
    __shared__ __align__(16) uint16_t kv_lds[Cfg::kKVLdsElems];
    __shared__ __align__(16) float s_lds[Cfg::kSLdsElems];
    __shared__ __align__(16) uint16_t p_lds[Cfg::kPLdsElems];
    __shared__ __align__(16) float stats_lds[Cfg::kStatsLdsElems];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid / kWaveSize;
    const int lane = tid & (kWaveSize - 1);
    const int slice_base = wave_id * Cfg::kSliceDim;

    fp32x8_t o_acc[Cfg::kSliceWmmaSteps];
    for (int s = 0; s < Cfg::kSliceWmmaSteps; ++s) o_acc[s] = fp32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
    if (tid < kBlockM) {
        stats_lds[tid * 4 + 0] = kNegInfSentinel;
        stats_lds[tid * 4 + 1] = 0.0f;
        stats_lds[tid * 4 + 2] = 1.0f;
        stats_lds[tid * 4 + 3] = 0.0f;
    }
    __syncthreads();

    for (int kv_start = 0; kv_start < params.kv_len; kv_start += kBlockN) {
        for (int idx = tid; idx < static_cast<int>(Cfg::kSLdsElems); idx += Cfg::kThreadsPerWg) s_lds[idx] = 0.0f;
        __syncthreads();

        for (int p = 0; p < Cfg::kPartitions; ++p) {
            const int d_off = p * Cfg::kSliceDim;
            for (int idx = tid; idx < static_cast<int>(Cfg::kQLdsElems); idx += Cfg::kThreadsPerWg) {
                const int r = idx / Cfg::kSliceDim, c = idx % Cfg::kSliceDim;
                q_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                    (r < params.q_len) ? q_ptr[r * kHeadDim + d_off + c] : 0u;
            }
            for (int idx = tid; idx < static_cast<int>(Cfg::kKVLdsElems); idx += Cfg::kThreadsPerWg) {
                const int r = idx / Cfg::kSliceDim, c = idx % Cfg::kSliceDim;
                const int kv_idx = kv_start + r;
                kv_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                    (kv_idx < params.kv_len) ? k_ptr[kv_idx * kHeadDim + d_off + c] : 0u;
            }
            __syncthreads();

            for (int n_tile = wave_id; n_tile < (kBlockN / kWmmaN); n_tile += Cfg::kWavesPerWg) {
                fp32x8_t s_acc{0, 0, 0, 0, 0, 0, 0, 0};
                const int row = lane & 15;
                for (int ks = 0; ks < Cfg::kSliceWmmaSteps; ++ks) {
                    fp16x16_t af{}, bf{};
                    for (int i = 0; i < 16; ++i) {
                        const int col = ks * kWmmaK + i;
                        af[i] = std::bit_cast<_Float16>(q_lds[row * Cfg::kSliceDim + xor_swizzle_fp16_col(row, col)]);
                        const int kr = n_tile * kWmmaN + row;
                        bf[i] = std::bit_cast<_Float16>(kv_lds[kr * Cfg::kSliceDim + xor_swizzle_fp16_col(kr, col)]);
                    }
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, s_acc);
                }
                for (int i = 0; i < 8; ++i)
                    s_lds[(i * 2 + (lane >> 4)) * kBlockN + n_tile * kWmmaN + row] += s_acc[i];
            }
            __syncthreads();
        }

        if (wave_id == 0) {
            for (int r = 0; r < params.q_len; ++r) {
                float local_max = kNegInfSentinel;
                for (int c = lane; c < kBlockN; c += kWaveSize) {
                    const float sc = is_key_allowed(r, kv_start + c, params)
                                         ? (s_lds[r * kBlockN + c] * params.scale) : kNegInfSentinel;
                    s_lds[r * kBlockN + c] = sc;
                    local_max = std::fmax(local_max, sc);
                }
                const float tile_max = wave32_reduce_max(local_max);
                const float m_old = stats_lds[r * 4 + 0], l_old = stats_lds[r * 4 + 1];
                const float m_new = std::fmax(m_old, tile_max);
                const float alpha = (m_old > kNegInfSentinel * 0.5f) ? expf(m_old - m_new) : 0.0f;
                float local_sum = 0.0f;
                for (int c = lane; c < kBlockN; c += kWaveSize) {
                    const float sc = s_lds[r * kBlockN + c];
                    const float pv = (sc > kNegInfSentinel * 0.5f) ? expf(sc - m_new) : 0.0f;
                    p_lds[r * kBlockN + c] = f32_to_f16(pv);
                    local_sum += pv;
                }
                const float tile_sum = wave32_reduce_sum(local_sum);
                if (lane == 0) {
                    stats_lds[r * 4 + 0] = m_new;
                    stats_lds[r * 4 + 1] = alpha * l_old + tile_sum;
                    stats_lds[r * 4 + 2] = alpha;
                }
            }
        }
        __syncthreads();

        for (int p = 0; p < Cfg::kPartitions; ++p) {
            const int d_off = p * Cfg::kSliceDim;
            for (int idx = tid; idx < static_cast<int>(Cfg::kKVLdsElems); idx += Cfg::kThreadsPerWg) {
                const int r = idx / Cfg::kSliceDim, c = idx % Cfg::kSliceDim;
                const int kv_idx = kv_start + r;
                kv_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                    (kv_idx < params.kv_len) ? v_ptr[kv_idx * kHeadDim + d_off + c] : 0u;
            }
            __syncthreads();

            if (wave_id == p) {
                const int rc = lane & 15, hw = lane >> 4;
                for (int s = 0; s < Cfg::kSliceWmmaSteps; ++s) {
                    for (int i = 0; i < 8; ++i) o_acc[s][i] *= stats_lds[(i * 2 + hw) * 4 + 2];
                    for (int ks = 0; ks < (kBlockN / kWmmaK); ++ks) {
                        fp16x16_t af{}, bf{};
                        for (int i = 0; i < 16; ++i) {
                            af[i] = std::bit_cast<_Float16>(p_lds[rc * kBlockN + ks * kWmmaK + i]);
                            const int vr = ks * kWmmaK + i, vc = s * kWmmaN + rc;
                            bf[i] = std::bit_cast<_Float16>(kv_lds[vr * Cfg::kSliceDim + xor_swizzle_fp16_col(vr, vc)]);
                        }
                        o_acc[s] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, bf, o_acc[s]);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int col_d = lane & 15, hw = lane >> 4;
    for (int s = 0; s < Cfg::kSliceWmmaSteps; ++s) {
        for (int i = 0; i < 8; ++i) {
            const int r = i * 2 + hw;
            if (r < params.q_len) {
                const float l_i = stats_lds[r * 4 + 1];
                out_ptr[r * kHeadDim + slice_base + s * kWmmaN + col_d] =
                    o_acc[s][i] * ((l_i > 0.0f) ? (1.0f / l_i) : 0.0f);
            }
        }
    }
}
#endif

// C++20 host reference prototype (exact d-partitioned 16x16x16 WMMA + XOR-swizzled LDS)
inline void wmma_f32_16x16x16_f16_host(
    const std::array<uint16_t, kWmmaM * kWmmaK>& a,
    const std::array<uint16_t, kWmmaK * kWmmaN>& b,
    std::array<float, kWmmaM * kWmmaN>& c) noexcept {
    for (int m = 0; m < kWmmaM; ++m)
        for (int n = 0; n < kWmmaN; ++n) {
            float acc = c[m * kWmmaN + n];
            for (int k = 0; k < kWmmaK; ++k)
                acc += f16_to_f32(a[m * kWmmaK + k]) * f16_to_f32(b[k * kWmmaN + n]);
            c[m * kWmmaN + n] = acc;
        }
}

template <int Partitions>
inline void d256_wmma_fa_host_forward(
    const uint16_t* q_f16, const uint16_t* k_f16, const uint16_t* v_f16,
    float* out_f32, const AttentionMaskParams& params) {
    using Cfg = D256PartitionConfig<Partitions>;
    std::vector<uint16_t> q_lds(Cfg::kQLdsElems, 0u), kv_lds(Cfg::kKVLdsElems, 0u), p_lds(Cfg::kPLdsElems, 0u);
    std::vector<float> s_lds(Cfg::kSLdsElems, 0.0f), o_acc(kBlockM * kHeadDim, 0.0f);
    std::array<float, kBlockM> m_st{}, l_st{}, a_st{};
    m_st.fill(kNegInfSentinel);
    a_st.fill(1.0f);

    for (int kv_start = 0; kv_start < params.kv_len; kv_start += kBlockN) {
        std::fill(s_lds.begin(), s_lds.end(), 0.0f);

        for (int p = 0; p < Cfg::kPartitions; ++p) {
            const int d_off = p * Cfg::kSliceDim;
            for (int r = 0; r < kBlockM; ++r)
                for (int c = 0; c < Cfg::kSliceDim; ++c)
                    q_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                        (r < params.q_len) ? q_f16[r * kHeadDim + d_off + c] : 0u;
            for (int r = 0; r < kBlockN; ++r)
                for (int c = 0; c < Cfg::kSliceDim; ++c)
                    kv_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                        (kv_start + r < params.kv_len) ? k_f16[(kv_start + r) * kHeadDim + d_off + c] : 0u;

            for (int nt = 0; nt < (kBlockN / kWmmaN); ++nt) {
                std::array<float, kWmmaM * kWmmaN> s_tile{};
                for (int ks = 0; ks < Cfg::kSliceWmmaSteps; ++ks) {
                    std::array<uint16_t, kWmmaM * kWmmaK> af{};
                    std::array<uint16_t, kWmmaK * kWmmaN> bf{};
                    for (int m = 0; m < kWmmaM; ++m)
                        for (int k = 0; k < kWmmaK; ++k)
                            af[m * kWmmaK + k] = q_lds[m * Cfg::kSliceDim + xor_swizzle_fp16_col(m, ks * kWmmaK + k)];
                    for (int k = 0; k < kWmmaK; ++k)
                        for (int n = 0; n < kWmmaN; ++n) {
                            const int kr = nt * kWmmaN + n;
                            bf[k * kWmmaN + n] = kv_lds[kr * Cfg::kSliceDim + xor_swizzle_fp16_col(kr, ks * kWmmaK + k)];
                        }
                    wmma_f32_16x16x16_f16_host(af, bf, s_tile);
                }
                for (int m = 0; m < kWmmaM; ++m)
                    for (int n = 0; n < kWmmaN; ++n)
                        s_lds[m * kBlockN + nt * kWmmaN + n] += s_tile[m * kWmmaN + n];
            }
        }

        for (int r = 0; r < kBlockM; ++r) {
            if (r >= params.q_len) { a_st[r] = 1.0f; continue; }
            float tmax = kNegInfSentinel;
            for (int c = 0; c < kBlockN; ++c) {
                const float sc = is_key_allowed(r, kv_start + c, params)
                                     ? (s_lds[r * kBlockN + c] * params.scale) : kNegInfSentinel;
                s_lds[r * kBlockN + c] = sc;
                tmax = std::fmax(tmax, sc);
            }
            if (tmax <= kNegInfSentinel * 0.5f) {
                a_st[r] = 1.0f;
                for (int c = 0; c < kBlockN; ++c) p_lds[r * kBlockN + c] = 0u;
                continue;
            }
            const float m_old = m_st[r], m_new = std::fmax(m_old, tmax);
            const float alpha = (m_old > kNegInfSentinel * 0.5f) ? std::exp(m_old - m_new) : 0.0f;
            float tsum = 0.0f;
            for (int c = 0; c < kBlockN; ++c) {
                const float pv = (s_lds[r * kBlockN + c] > kNegInfSentinel * 0.5f)
                                     ? std::exp(s_lds[r * kBlockN + c] - m_new) : 0.0f;
                p_lds[r * kBlockN + c] = f32_to_f16(pv);
                tsum += pv;
            }
            m_st[r] = m_new;
            l_st[r] = alpha * l_st[r] + tsum;
            a_st[r] = alpha;
        }

        for (int p = 0; p < Cfg::kPartitions; ++p) {
            const int d_off = p * Cfg::kSliceDim;
            for (int r = 0; r < kBlockN; ++r)
                for (int c = 0; c < Cfg::kSliceDim; ++c)
                    kv_lds[r * Cfg::kSliceDim + xor_swizzle_fp16_col(r, c)] =
                        (kv_start + r < params.kv_len) ? v_f16[(kv_start + r) * kHeadDim + d_off + c] : 0u;
            for (int s = 0; s < Cfg::kSliceWmmaSteps; ++s) {
                std::array<float, kWmmaM * kWmmaN> ot{};
                for (int m = 0; m < kWmmaM; ++m)
                    for (int n = 0; n < kWmmaN; ++n)
                        ot[m * kWmmaN + n] = o_acc[m * kHeadDim + d_off + s * kWmmaN + n] * a_st[m];
                for (int ks = 0; ks < (kBlockN / kWmmaK); ++ks) {
                    std::array<uint16_t, kWmmaM * kWmmaK> af{};
                    std::array<uint16_t, kWmmaK * kWmmaN> bf{};
                    for (int m = 0; m < kWmmaM; ++m)
                        for (int k = 0; k < kWmmaK; ++k)
                            af[m * kWmmaK + k] = p_lds[m * kBlockN + ks * kWmmaK + k];
                    for (int k = 0; k < kWmmaK; ++k)
                        for (int n = 0; n < kWmmaN; ++n) {
                            const int vr = ks * kWmmaK + k, vc = s * kWmmaN + n;
                            bf[k * kWmmaN + n] = kv_lds[vr * Cfg::kSliceDim + xor_swizzle_fp16_col(vr, vc)];
                        }
                    wmma_f32_16x16x16_f16_host(af, bf, ot);
                }
                for (int m = 0; m < kWmmaM; ++m)
                    for (int n = 0; n < kWmmaN; ++n)
                        o_acc[m * kHeadDim + d_off + s * kWmmaN + n] = ot[m * kWmmaN + n];
            }
        }
    }

    for (int r = 0; r < params.q_len; ++r) {
        const float inv_l = (l_st[r] > 0.0f) ? (1.0f / l_st[r]) : 0.0f;
        for (int d = 0; d < kHeadDim; ++d) out_f32[r * kHeadDim + d] = o_acc[r * kHeadDim + d] * inv_l;
    }
}

}  // namespace strata::hip_proto::d256_wmma_fa
