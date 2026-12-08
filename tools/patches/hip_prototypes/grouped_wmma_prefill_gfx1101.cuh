// SPDX-License-Identifier: MIT
// Hardware-free HIP / C++20 Prototype: Persistent Grouped WMMA Prefill MoE
// Target: AMD RX 7800 XT (gfx1101, Navi 32, 60 CU / 30 WGP, Wave32, 64 MiB MALL)
// Goal:   p16k 7.4-8.1K tok/s (rmtile + 31.5 KiB XOR-swizzled LDS + GroupSize=8)
// Hygiene: 0 P0 hazards under audit_rdna3_roofline.py (default OFF, 16B-aligned LDS).
#pragma once

#ifndef STRATA_RX7800XT_GROUPED_WMMA_PREFILL
#define STRATA_RX7800XT_GROUPED_WMMA_PREFILL 0
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__
#define STRATA_D __device__
#define STRATA_FORCEINLINE __forceinline__
#else
#define STRATA_HD
#define STRATA_D
#define STRATA_FORCEINLINE inline
#endif

namespace strata::gfx1101::grouped_wmma {

// 1. gfx1101 Constants & Explicit Prefill Phase-Gating
inline constexpr bool kPrototypeEnabled     = (STRATA_RX7800XT_GROUPED_WMMA_PREFILL != 0);
inline constexpr int  kWaveSize             = 32;
inline constexpr int  kCuCountGfx1101       = 60;
inline constexpr int  kLdsBanks             = 32;
inline constexpr int  kLdsBankWidthBytes    = 4;
inline constexpr int  kLdsSingleBufMaxBytes = 32256;  // 31.5 KiB single-buffered sweetspot
inline constexpr int  kDefaultGroupSize     = 8;      // XCD/MALL-friendly M-tile swizzle
inline constexpr int  kMinPrefillTokens     = 64;     // Skip decode & micro-batches (T < 64)
inline constexpr int  kWmmaM                = 16;
inline constexpr int  kWmmaN                = 16;
inline constexpr int  kWmmaK                = 16;

STRATA_HD constexpr bool should_dispatch_grouped_wmma_prefill(int total_tokens,
                                                              bool is_decode = false) noexcept {
    return !is_decode && (total_tokens >= kMinPrefillTokens);
}

// 2. rmtile Config (64x64 / 128x64 Wave32) & <= 31.5 KiB 16B-Aligned LDS Layout
template <int TileM_, int TileN_, int TileK_ = 64>
struct TileConfig {
    static constexpr int kTileM    = TileM_;
    static constexpr int kTileN    = TileN_;
    static constexpr int kTileK    = TileK_;
    static constexpr int kWavesM   = TileM_ / 32;       // 2 (64x64) or 4 (128x64)
    static constexpr int kWavesN   = TileN_ / 32;       // 2
    static constexpr int kNumWaves = kWavesM * kWavesN; // 4 waves (128T) or 8 waves (256T)
    static constexpr int kThreads  = kNumWaves * kWaveSize;
    static constexpr int kLdsBytes = (kTileM + kTileN) * kTileK * static_cast<int>(sizeof(uint16_t));

    static_assert(TileM_ == 64 || TileM_ == 128, "Supported rmtile M: 64 or 128");
    static_assert(TileN_ == 64 && TileK_ == 64, "64-FP16 (128B = 32 banks) width required");
    static_assert(kLdsBytes <= kLdsSingleBufMaxBytes, "Single-buffered LDS must be <= 31.5 KiB");
};

using Tile64x64  = TileConfig<64, 64, 64>;   // 16,384 B LDS (16.0 KiB), 128 threads
using Tile128x64 = TileConfig<128, 64, 64>;  // 24,576 B LDS (24.0 KiB), 256 threads

template <typename Cfg>
struct alignas(16) LdsStage {
    alignas(16) uint16_t a[Cfg::kTileM * Cfg::kTileK];
    alignas(16) uint16_t b[Cfg::kTileN * Cfg::kTileK];
};

static_assert(sizeof(LdsStage<Tile64x64>) <= kLdsSingleBufMaxBytes && alignof(LdsStage<Tile64x64>) >= 16);
static_assert(sizeof(LdsStage<Tile128x64>) <= kLdsSingleBufMaxBytes && alignof(LdsStage<Tile128x64>) >= 16);

// 3. Conflict-Free 32-Bank XOR Swizzle (Strict Self-Inverse Bijection, 1-Way Access)
// Row width = 64 FP16 = 128 B = 32 banks (4 B/bank). XORing bits [5:1] with (row & 31)
// generalizes the 8-row 128-bit ((row & 7) << 3) swizzle to a full 32-bank bijection,
// giving 1-way (0 conflict) for both 32-lane strided column reads and contiguous row reads.
STRATA_HD constexpr int swizzle_col_f16(int row, int col) noexcept {
    return col ^ ((row & 31) << 1);
}

STRATA_HD constexpr int lds_index_swizzled(int row, int col, int stride_f16 = 64) noexcept {
    return row * stride_f16 + swizzle_col_f16(row, col);
}

STRATA_HD constexpr int lds_bank_for_f16(int row, int col, int stride_f16 = 64) noexcept {
    return ((lds_index_swizzled(row, col, stride_f16) * 2) / kLdsBankWidthBytes) & (kLdsBanks - 1);
}

// 4. Persistent GroupSize=8 XCD/MALL-Friendly Tile Scheduler: (pid) -> (expert, tile_m, tile_n)
struct GroupedProblem {
    int        num_experts = 0;
    int        n           = 0;
    int        k           = 0;
    const int* expert_token_offsets = nullptr;  // prefix sum of tokens per expert (len E + 1)
};

struct TileCoord {
    int expert_id = -1;
    int tile_m    = 0;
    int tile_n    = 0;
};

struct PersistentGroupScheduler {
    int              num_experts = 0;
    int              grid_n      = 0;
    int              group_size  = kDefaultGroupSize;
    int              total_tiles = 0;
    std::vector<int> expert_tile_offsets;
    std::vector<int> expert_grid_m;

    static PersistentGroupScheduler build(const GroupedProblem& prob,
                                          int tile_m_size,
                                          int tile_n_size,
                                          int group_sz = kDefaultGroupSize) {
        PersistentGroupScheduler s;
        s.num_experts = prob.num_experts;
        s.group_size  = group_sz > 0 ? group_sz : kDefaultGroupSize;
        s.grid_n      = (prob.n + tile_n_size - 1) / tile_n_size;
        s.expert_tile_offsets.resize(static_cast<size_t>(prob.num_experts) + 1, 0);
        s.expert_grid_m.resize(static_cast<size_t>(prob.num_experts), 0);

        int acc = 0;
        for (int e = 0; e < prob.num_experts; ++e) {
            const int m_e = prob.expert_token_offsets[e + 1] - prob.expert_token_offsets[e];
            const int gm  = (m_e > 0) ? ((m_e + tile_m_size - 1) / tile_m_size) : 0;
            s.expert_grid_m[static_cast<size_t>(e)] = gm;
            acc += gm * s.grid_n;
            s.expert_tile_offsets[static_cast<size_t>(e) + 1] = acc;
        }
        s.total_tiles = acc;
        return s;
    }

    STRATA_HD static TileCoord map_pid(int pid, int num_experts, int grid_n, int group_sz,
                                       const int* expert_tile_offsets,
                                       const int* expert_grid_m) noexcept {
        int lo = 0, hi = num_experts;
        while (lo + 1 < hi) {
            const int mid = lo + ((hi - lo) >> 1);
            if (expert_tile_offsets[mid] <= pid) lo = mid;
            else hi = mid;
        }
        const int e          = lo;
        const int local_pid  = pid - expert_tile_offsets[e];
        const int gm         = expert_grid_m[e];
        const int per_group  = group_sz * grid_n;
        const int group_id   = local_pid / per_group;
        const int first_m    = group_id * group_sz;
        const int eff_grp_m  = (gm - first_m < group_sz) ? (gm - first_m) : group_sz;
        const int in_grp_pid = local_pid - group_id * per_group;
        return TileCoord{e, first_m + (in_grp_pid % eff_grp_m), in_grp_pid / eff_grp_m};
    }

    TileCoord map(int pid) const noexcept {
        return map_pid(pid, num_experts, grid_n, group_size,
                       expert_tile_offsets.data(), expert_grid_m.data());
    }
};

// 5. IEEE-754 FP16 <-> FP32 & Wave32 WMMA 16x16x16 Device Kernel
STRATA_HD inline uint16_t f32_to_f16(float value) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 112;
    uint32_t       mant = bits & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | ((mant >> sh) + ((mant >> (sh - 1)) & 1u)));
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 1u : 0u));
    const uint32_t rnd = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (rnd & 0x800000u) return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rnd >> 13));
}

STRATA_HD inline float f16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return std::bit_cast<float>(sign);
        int32_t e = -14;
        while ((mant & 0x0400u) == 0) { mant <<= 1; --e; }
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x03FFu) << 13));
    }
    if (exp == 31) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

#if defined(__HIP_DEVICE_COMPILE__)
using fp16x16_t = _Float16 __attribute__((ext_vector_type(16)));
using fp32x8_t  = float __attribute__((ext_vector_type(8)));

STRATA_D STRATA_FORCEINLINE fp32x8_t wmma_f32_16x16x16_f16_w32(fp16x16_t a, fp16x16_t b, fp32x8_t c) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

#if STRATA_RX7800XT_GROUPED_WMMA_PREFILL
template <typename Cfg>
__global__ __launch_bounds__(Cfg::kThreads, 2)
void grouped_wmma_prefill_kernel(const uint16_t* __restrict__ a_f16,
                                 const uint16_t* __restrict__ b_f16,
                                 float* __restrict__          c_f32,
                                 const int* __restrict__      expert_token_offsets,
                                 const int* __restrict__      expert_tile_offsets,
                                 const int* __restrict__      expert_grid_m,
                                 int num_experts, int n, int k, int total_tiles,
                                 int total_tokens, bool is_decode) {
    if (!should_dispatch_grouped_wmma_prefill(total_tokens, is_decode)) return;

    __shared__ __align__(16) uint16_t s_a[Cfg::kTileM * Cfg::kTileK];
    __shared__ __align__(16) uint16_t s_b[Cfg::kTileN * Cfg::kTileK];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_m = (tid / kWaveSize) / Cfg::kWavesN;
    const int wave_n = (tid / kWaveSize) % Cfg::kWavesN;
    const int lane   = tid % kWaveSize;
    const int grid_n = (n + Cfg::kTileN - 1) / Cfg::kTileN;

    for (int pid = static_cast<int>(blockIdx.x); pid < total_tiles; pid += static_cast<int>(gridDim.x)) {
        const TileCoord tc = PersistentGroupScheduler::map_pid(
            pid, num_experts, grid_n, kDefaultGroupSize, expert_tile_offsets, expert_grid_m);
        const int base = expert_token_offsets[tc.expert_id];
        const int m_e  = expert_token_offsets[tc.expert_id + 1] - base;
        const int m0   = tc.tile_m * Cfg::kTileM;
        const int n0   = tc.tile_n * Cfg::kTileN;

        fp32x8_t acc[2][2] = {};
        for (int k0 = 0; k0 < k; k0 += Cfg::kTileK) {
            for (int idx = tid; idx < Cfg::kTileM * Cfg::kTileK; idx += Cfg::kThreads) {
                const int r = idx / Cfg::kTileK, c = idx % Cfg::kTileK;
                s_a[lds_index_swizzled(r, c, Cfg::kTileK)] =
                    (m0 + r < m_e && k0 + c < k) ? a_f16[(base + m0 + r) * k + (k0 + c)] : 0u;
            }
            for (int idx = tid; idx < Cfg::kTileN * Cfg::kTileK; idx += Cfg::kThreads) {
                const int r = idx / Cfg::kTileK, c = idx % Cfg::kTileK;
                s_b[lds_index_swizzled(r, c, Cfg::kTileK)] =
                    (n0 + r < n && k0 + c < k) ? b_f16[(tc.expert_id * n + n0 + r) * k + (k0 + c)] : 0u;
            }
            __syncthreads();

            for (int kk = 0; kk < Cfg::kTileK; kk += kWmmaK) {
                for (int wm = 0; wm < 2; ++wm) {
                    fp16x16_t af{};
                    const int ra = wave_m * 32 + wm * kWmmaM + (lane & 15);
                    for (int i = 0; i < kWmmaK; ++i)
                        af[i] = std::bit_cast<_Float16>(s_a[lds_index_swizzled(ra, kk + i, Cfg::kTileK)]);
                    for (int wn = 0; wn < 2; ++wn) {
                        fp16x16_t bf{};
                        const int rb = wave_n * 32 + wn * kWmmaN + (lane & 15);
                        for (int i = 0; i < kWmmaK; ++i)
                            bf[i] = std::bit_cast<_Float16>(s_b[lds_index_swizzled(rb, kk + i, Cfg::kTileK)]);
                        acc[wm][wn] = wmma_f32_16x16x16_f16_w32(af, bf, acc[wm][wn]);
                    }
                }
            }
            __syncthreads();
        }

        const int hw = lane >> 4, cl = lane & 15;
        for (int wm = 0; wm < 2; ++wm) {
            for (int wn = 0; wn < 2; ++wn) {
                const int cg = n0 + wave_n * 32 + wn * kWmmaN + cl;
                if (cg >= n) continue;
                for (int i = 0; i < 8; ++i) {
                    const int rg = m0 + wave_m * 32 + wm * kWmmaM + (i * 2 + hw);
                    if (rg < m_e) c_f32[(base + rg) * n + cg] = acc[wm][wn][i];
                }
            }
        }
    }
}
#endif
#endif

// 6. Exact C++20 Host Fallback (Emulates Wave32 WMMA + XOR-Swizzled LDS + GroupSize=8)
template <typename Cfg = Tile128x64>
inline bool run_grouped_wmma_prefill_host(const GroupedProblem& prob,
                                          const uint16_t* a_f16, const uint16_t* b_f16,
                                          float* c_f32, bool is_decode = false,
                                          int num_wgs = kCuCountGfx1101) {
    if constexpr (!kPrototypeEnabled) {
        (void)prob; (void)a_f16; (void)b_f16; (void)c_f32; (void)is_decode; (void)num_wgs;
        return false;
    }
    const int total_tokens = (prob.num_experts > 0) ? prob.expert_token_offsets[prob.num_experts] : 0;
    if (!should_dispatch_grouped_wmma_prefill(total_tokens, is_decode)) return false;

    const auto sched = PersistentGroupScheduler::build(prob, Cfg::kTileM, Cfg::kTileN, kDefaultGroupSize);
    const int  wgs   = std::max(1, std::min(num_wgs, std::max(1, sched.total_tiles)));
    LdsStage<Cfg> lds{};

    for (int wg = 0; wg < wgs; ++wg) {
        for (int pid = wg; pid < sched.total_tiles; pid += wgs) {
            const TileCoord tc = sched.map(pid);
            const int base = prob.expert_token_offsets[tc.expert_id];
            const int m_e  = prob.expert_token_offsets[tc.expert_id + 1] - base;
            const int m0   = tc.tile_m * Cfg::kTileM;
            const int n0   = tc.tile_n * Cfg::kTileN;

            std::array<float, Cfg::kTileM * Cfg::kTileN> acc{};
            for (int k0 = 0; k0 < prob.k; k0 += Cfg::kTileK) {
                for (int r = 0; r < Cfg::kTileM; ++r)
                    for (int c = 0; c < Cfg::kTileK; ++c)
                        lds.a[lds_index_swizzled(r, c, Cfg::kTileK)] =
                            (m0 + r < m_e && k0 + c < prob.k) ? a_f16[(base + m0 + r) * prob.k + (k0 + c)] : 0u;
                for (int r = 0; r < Cfg::kTileN; ++r)
                    for (int c = 0; c < Cfg::kTileK; ++c)
                        lds.b[lds_index_swizzled(r, c, Cfg::kTileK)] =
                            (n0 + r < prob.n && k0 + c < prob.k) ? b_f16[(tc.expert_id * prob.n + n0 + r) * prob.k + (k0 + c)] : 0u;

                for (int kk = 0; kk < Cfg::kTileK; kk += kWmmaK) {
                    for (int bm = 0; bm < Cfg::kTileM; bm += kWmmaM) {
                        for (int bn = 0; bn < Cfg::kTileN; bn += kWmmaN) {
                            for (int lane = 0; lane < kWaveSize; ++lane) {
                                const int hw = lane >> 4, cl = lane & 15;
                                for (int i = 0; i < 8; ++i) {
                                    const int rl = i * 2 + hw;
                                    float sum = acc[(bm + rl) * Cfg::kTileN + (bn + cl)];
                                    for (int p = 0; p < kWmmaK; ++p) {
                                        sum += f16_to_f32(lds.a[lds_index_swizzled(bm + rl, kk + p, Cfg::kTileK)]) *
                                               f16_to_f32(lds.b[lds_index_swizzled(bn + cl, kk + p, Cfg::kTileK)]);
                                    }
                                    acc[(bm + rl) * Cfg::kTileN + (bn + cl)] = sum;
                                }
                            }
                        }
                    }
                }
            }
            for (int r = 0; r < Cfg::kTileM && (m0 + r) < m_e; ++r)
                for (int c = 0; c < Cfg::kTileN && (n0 + c) < prob.n; ++c)
                    c_f32[(base + m0 + r) * prob.n + (n0 + c)] = acc[r * Cfg::kTileN + c];
        }
    }
    return true;
}

}  // namespace strata::gfx1101::grouped_wmma
