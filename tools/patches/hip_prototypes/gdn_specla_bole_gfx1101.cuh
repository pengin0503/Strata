// SPDX-License-Identifier: MIT
// Hardware-free HIP / C++20 prototype: SpecLA/Bole zero-copy speculative
// rollback + Wave32 DPP for Qwen4-35B-A3B Gated DeltaNet (GDN) on gfx1101.
//
// Target: AMD Radeon RX 7800 XT (RDNA 3, gfx1101, Wave32, 60 CUs, 64 MiB MALL)
// Replaces 118 MiB full-state snapshot with <= 4.0 MiB compact rank-1 factor
// buffer across all 30 GDN layers (k_max = 5 MTP draft steps).

#pragma once

#ifndef STRATA_RX7800XT_GDN_SPECLA_BOLE
#define STRATA_RX7800XT_GDN_SPECLA_BOLE 0
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__ __forceinline__
#define STRATA_DEV __device__ __forceinline__
#define STRATA_GLOBAL __global__
#else
#define STRATA_HD inline
#define STRATA_DEV inline
#define STRATA_GLOBAL inline
#endif

namespace strata::gdn_specla {

// ---------------------------------------------------------------------------
// 1. Qwen4-35B-A3B GDN Geometry & SpecLA/Bole VRAM Footprint Constants
// ---------------------------------------------------------------------------

struct GdnConfig {
    static constexpr uint32_t kNumGdnLayers        = 30;
    static constexpr uint32_t kNumKeyHeads         = 16;   // GQA-style shared keys
    static constexpr uint32_t kNumValueHeads       = 32;   // 2 value heads per key head
    static constexpr uint32_t kHeadsPerKeyGroup    = kNumValueHeads / kNumKeyHeads;
    static constexpr uint32_t kHeadDimK            = 128;
    static constexpr uint32_t kHeadDimV            = 128;
    static constexpr uint32_t kMaxSpecSteps        = 5;    // k_max = 5 MTP draft tokens
    static constexpr uint32_t kWaveSize            = 32;   // gfx1101 native Wave32
    static constexpr float    kAlphaMinSafe        = 1e-3f;
    static constexpr float    kAlphaMaxSafe        = 1.0f;
    static constexpr double   kBaselineSnapshotMiB = 118.0;
    static constexpr double   kTargetMaxBufferMiB  = 4.0;
    static constexpr double   kMinVramFreedMiB     = 114.0;
};

struct alignas(16) StepScalarMeta {
    float    alpha_eff;      // Sanitized decay gate used in forward + inverse
    float    beta;           // Delta-rule step size
    float    inv_alpha_eff;  // Precomputed 1.0f / alpha_eff (0.0f if unsafe)
    uint32_t flags;          // Bitmask of FactorFlags
};

enum FactorFlags : uint32_t {
    kFactorFlagNone         = 0u,
    kFactorFlagAlphaClamped = 1u << 0,
    kFactorFlagUnsafeAlpha  = 1u << 1,
};

enum class RollbackStatus : uint32_t {
    kOk               = 0u,
    kFallbackRequired = 1u,
    kInvalidArgs      = 2u,
};

// Per-layer compact factor slice for one speculative step t in [1..k_max].
// Stores shared keys k_t [16 x 128], delta_v_t [32 x 128], and scalar meta [32].
struct alignas(16) LayerStepFactors {
    float          k[GdnConfig::kNumKeyHeads][GdnConfig::kHeadDimK];
    float          delta_v[GdnConfig::kNumValueHeads][GdnConfig::kHeadDimV];
    StepScalarMeta meta[GdnConfig::kNumValueHeads];
};

struct VramFootprintReport {
    size_t bytes_per_layer_step;
    size_t bytes_per_layer_all_steps;
    size_t total_compact_bytes;
    double total_compact_mib;
    double baseline_snapshot_mib;
    double vram_freed_mib;
    bool   meets_budget;
};

STRATA_HD constexpr VramFootprintReport compute_vram_footprint(
    uint32_t num_layers = GdnConfig::kNumGdnLayers,
    uint32_t k_max      = GdnConfig::kMaxSpecSteps) noexcept {
    constexpr double kMiB = 1024.0 * 1024.0;
    const size_t per_layer_step = sizeof(LayerStepFactors);
    const size_t per_layer_all  = per_layer_step * static_cast<size_t>(k_max);
    const size_t total_bytes    = per_layer_all * static_cast<size_t>(num_layers);
    const double compact_mib    = static_cast<double>(total_bytes) / kMiB;
    const double freed_mib      = GdnConfig::kBaselineSnapshotMiB - compact_mib;
    return VramFootprintReport{
        per_layer_step, per_layer_all, total_bytes,
        compact_mib, GdnConfig::kBaselineSnapshotMiB, freed_mib,
        (compact_mib <= GdnConfig::kTargetMaxBufferMiB) &&
            (freed_mib >= GdnConfig::kMinVramFreedMiB),
    };
}

static_assert(sizeof(StepScalarMeta) == 16, "StepScalarMeta must be 16B aligned");
static_assert(compute_vram_footprint().total_compact_mib <= GdnConfig::kTargetMaxBufferMiB,
              "30-layer compact factor buffer must fit within <= 4.0 MiB");
static_assert(compute_vram_footprint().vram_freed_mib >= GdnConfig::kMinVramFreedMiB,
              "Compact rollback must free >= 114.0 MiB vs 118.0 MiB snapshot");

#if STRATA_RX7800XT_GDN_SPECLA_BOLE

// ---------------------------------------------------------------------------
// 2. Wave32 DPP Dot-Product Helper (gfx1101 ISA + C++20 Host Fallback)
// ---------------------------------------------------------------------------

STRATA_DEV float wave32_dpp_sum_f32(float val) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    // RDNA 3 (gfx1101) Wave32 5-stage register reduction (zero LDS, zero barriers):
    // Stage 1: cross-half-wave swap (lanes 0..15 <-> 16..31) via v_permlanex16_b32
    int bits = __float_as_int(val);
    int peer = __builtin_amdgcn_permlanex16(
        bits, bits, 0x76543210u, 0xFEDCBA98u, false, false);
    val += __int_as_float(peer);

    // Stages 2-5: intra-16-lane XOR butterfly via row_xmask:8,4,2,1
    auto dpp_xmask = [](float x, int dpp_ctrl) -> float {
        int xi = __float_as_int(x);
        int yi = __builtin_amdgcn_update_dpp(xi, xi, dpp_ctrl, 0xF, 0xF, true);
        return __int_as_float(yi);
    };
    val += dpp_xmask(val, 0x168);  // row_xmask:8
    val += dpp_xmask(val, 0x164);  // row_xmask:4
    val += dpp_xmask(val, 0x162);  // row_xmask:2
    val += dpp_xmask(val, 0x161);  // row_xmask:1
    return val;
#else
    return val;
#endif
}

STRATA_HD float wave32_reduce_host_f32(
    const std::array<float, GdnConfig::kWaveSize>& lanes) noexcept {
    std::array<float, GdnConfig::kWaveSize> cur = lanes;
    std::array<float, GdnConfig::kWaveSize> nxt{};
    for (uint32_t mask : {16u, 8u, 4u, 2u, 1u}) {
        for (uint32_t i = 0; i < GdnConfig::kWaveSize; ++i) {
            nxt[i] = cur[i] + cur[i ^ mask];
        }
        cur = nxt;
    }
    return cur[0];
}

STRATA_HD float wave32_dot_f32(
    const float* row, const float* k, uint32_t dim, uint32_t lane_id = 0u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    float acc = 0.0f;
    for (uint32_t c = lane_id; c < dim; c += GdnConfig::kWaveSize) {
        acc = fmaf(row[c], k[c], acc);
    }
    return wave32_dpp_sum_f32(acc);
#else
    (void)lane_id;
    std::array<float, GdnConfig::kWaveSize> lane_acc{};
    for (uint32_t l = 0; l < GdnConfig::kWaveSize; ++l) {
        float acc = 0.0f;
        for (uint32_t c = l; c < dim; c += GdnConfig::kWaveSize) {
            acc = std::fmaf(row[c], k[c], acc);
        }
        lane_acc[l] = acc;
    }
    return wave32_reduce_host_f32(lane_acc);
#endif
}

// ---------------------------------------------------------------------------
// 3. Numerical Stability Guard & Exact In-Place Forward / Rollback Operators
// ---------------------------------------------------------------------------
// Forward:  delta_v_t = v_t - S_{t-1} k_t
//           S_t       = alpha_t * S_{t-1} + beta_t * (delta_v_t * k_t^T)
// Rollback: S_{t-1}   = (S_t - beta_t * (delta_v_t * k_t^T)) / alpha_t

STRATA_HD StepScalarMeta make_step_meta(
    float alpha_raw,
    float beta,
    bool  clamp_small_alpha = true,
    float alpha_min_safe    = GdnConfig::kAlphaMinSafe) noexcept {
    StepScalarMeta m{0.0f, beta, 0.0f, kFactorFlagNone};
    if (!std::isfinite(alpha_raw) || alpha_raw < alpha_min_safe) {
        if (clamp_small_alpha) {
            m.alpha_eff     = alpha_min_safe;
            m.inv_alpha_eff = 1.0f / alpha_min_safe;
            m.flags         = kFactorFlagAlphaClamped;
        } else {
            m.alpha_eff     = alpha_raw;
            m.flags         = kFactorFlagUnsafeAlpha;
        }
    } else {
        m.alpha_eff     = (alpha_raw > GdnConfig::kAlphaMaxSafe) ? GdnConfig::kAlphaMaxSafe : alpha_raw;
        m.inv_alpha_eff = 1.0f / m.alpha_eff;
    }
    return m;
}

STRATA_HD StepScalarMeta gdn_forward_step_inplace(
    float*       state_s,
    const float* k_t,
    const float* v_t,
    float        alpha_raw,
    float        beta_t,
    float*       out_k_slot,
    float*       out_dv_slot,
    uint32_t     d_v               = GdnConfig::kHeadDimV,
    uint32_t     d_k               = GdnConfig::kHeadDimK,
    bool         clamp_small_alpha = true,
    float        alpha_min_safe    = GdnConfig::kAlphaMinSafe) noexcept {
    const StepScalarMeta meta =
        make_step_meta(alpha_raw, beta_t, clamp_small_alpha, alpha_min_safe);
    if (out_k_slot != nullptr) {
        for (uint32_t c = 0; c < d_k; ++c) out_k_slot[c] = k_t[c];
    }
    for (uint32_t r = 0; r < d_v; ++r) {
        float* row      = state_s + static_cast<size_t>(r) * d_k;
        const float dv  = v_t[r] - wave32_dot_f32(row, k_t, d_k);
        out_dv_slot[r]  = dv;
        const float bdv = meta.beta * dv;
        for (uint32_t c = 0; c < d_k; ++c) {
            row[c] = std::fmaf(meta.alpha_eff, row[c], bdv * k_t[c]);
        }
    }
    return meta;
}

STRATA_HD RollbackStatus gdn_rollback_step_inplace(
    float*                state_s,
    const float*          k_t,
    const float*          delta_v_t,
    const StepScalarMeta& meta,
    uint32_t              d_v            = GdnConfig::kHeadDimV,
    uint32_t              d_k            = GdnConfig::kHeadDimK,
    float                 alpha_min_safe = GdnConfig::kAlphaMinSafe) noexcept {
    if (state_s == nullptr || k_t == nullptr || delta_v_t == nullptr) {
        return RollbackStatus::kInvalidArgs;
    }
    if ((meta.flags & kFactorFlagUnsafeAlpha) != 0u ||
        !std::isfinite(meta.alpha_eff) || meta.alpha_eff < alpha_min_safe ||
        !std::isfinite(meta.inv_alpha_eff) || meta.inv_alpha_eff <= 0.0f) {
        return RollbackStatus::kFallbackRequired;
    }
    const float inv_alpha = meta.inv_alpha_eff;
    for (uint32_t r = 0; r < d_v; ++r) {
        float* row          = state_s + static_cast<size_t>(r) * d_k;
        const float neg_bdv = -(meta.beta * delta_v_t[r]);
        for (uint32_t c = 0; c < d_k; ++c) {
            row[c] = std::fmaf(neg_bdv, k_t[c], row[c]) * inv_alpha;
        }
    }
    return RollbackStatus::kOk;
}

STRATA_HD RollbackStatus gdn_rollback_speculative_head(
    float*                  state_s,
    const LayerStepFactors* step_ring,
    uint32_t                v_head,
    uint32_t                k_drafted,
    uint32_t                accepted,
    uint32_t                d_v            = GdnConfig::kHeadDimV,
    uint32_t                d_k            = GdnConfig::kHeadDimK,
    float                   alpha_min_safe = GdnConfig::kAlphaMinSafe) noexcept {
    if (accepted > k_drafted || k_drafted > GdnConfig::kMaxSpecSteps ||
        v_head >= GdnConfig::kNumValueHeads) {
        return RollbackStatus::kInvalidArgs;
    }
    const uint32_t k_head = v_head / GdnConfig::kHeadsPerKeyGroup;
    for (uint32_t step = k_drafted; step > accepted; --step) {
        const LayerStepFactors& f = step_ring[step - 1u];
        const RollbackStatus st   = gdn_rollback_step_inplace(
            state_s, f.k[k_head], f.delta_v[v_head], f.meta[v_head], d_v, d_k, alpha_min_safe);
        if (st != RollbackStatus::kOk) return st;
    }
    return RollbackStatus::kOk;
}

// ---------------------------------------------------------------------------
// 4. HIP Device Kernel Prototype (gfx1101 Wave32, 16B-Aligned LDS)
// ---------------------------------------------------------------------------

#if defined(__HIPCC__)
STRATA_GLOBAL void __launch_bounds__(256, 4)
gdn_specla_rollback_wave32_kernel(
    float*                  __restrict__ state_s,
    const LayerStepFactors* __restrict__ step_ring,
    uint32_t*               __restrict__ status_out,
    uint32_t k_drafted,
    uint32_t accepted) {
    __shared__ __align__(16) float smem_k[GdnConfig::kHeadDimK];

    const uint32_t v_head  = blockIdx.x;
    const uint32_t k_head  = v_head / GdnConfig::kHeadsPerKeyGroup;
    const uint32_t tid     = threadIdx.x;
    const uint32_t lane    = tid & (GdnConfig::kWaveSize - 1u);
    const uint32_t wave_id = tid / GdnConfig::kWaveSize;
    const uint32_t n_waves = blockDim.x / GdnConfig::kWaveSize;
    float* head_s = state_s +
        static_cast<size_t>(v_head) * GdnConfig::kHeadDimV * GdnConfig::kHeadDimK;

    for (uint32_t step = k_drafted; step > accepted; --step) {
        const LayerStepFactors& f = step_ring[step - 1u];
        const StepScalarMeta meta = f.meta[v_head];
        if ((meta.flags & kFactorFlagUnsafeAlpha) != 0u ||
            meta.alpha_eff < GdnConfig::kAlphaMinSafe || meta.inv_alpha_eff <= 0.0f) {
            if (tid == 0u) {
                status_out[v_head] = static_cast<uint32_t>(RollbackStatus::kFallbackRequired);
            }
            return;
        }
        if (tid < GdnConfig::kHeadDimK) smem_k[tid] = f.k[k_head][tid];
        __syncthreads();
        const float inv_alpha = meta.inv_alpha_eff;
        for (uint32_t r = wave_id; r < GdnConfig::kHeadDimV; r += n_waves) {
            float* row          = head_s + static_cast<size_t>(r) * GdnConfig::kHeadDimK;
            const float neg_bdv = -(meta.beta * f.delta_v[v_head][r]);
            for (uint32_t c = lane; c < GdnConfig::kHeadDimK; c += GdnConfig::kWaveSize) {
                row[c] = fmaf(neg_bdv, smem_k[c], row[c]) * inv_alpha;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) status_out[v_head] = static_cast<uint32_t>(RollbackStatus::kOk);
}
#endif  // defined(__HIPCC__)

#endif  // STRATA_RX7800XT_GDN_SPECLA_BOLE

}  // namespace strata::gdn_specla
