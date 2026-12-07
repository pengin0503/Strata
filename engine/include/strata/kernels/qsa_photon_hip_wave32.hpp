// engine/include/strata/kernels/qsa_photon_hip_wave32.hpp
// Wave U6: Wave32 (gfx1101 / RX 7800 XT, 64 KiB LDS) ROCm HIP-native PHOTON-Hopfield
// residual kernel contract & host-testable reference (PR #8511 native HIP port).
//
// Strictly opt-in via `STRATA_QSA_PHOTON_HIP=1` (default OFF -> Delta-KLD = 0.0).
//
// Hardware design invariants for AMD RDNA3 `gfx1101` (RX 7800 XT, 60 CUs, Wave32):
// - Wave32 butterfly reductions (`0xffffffffu` active mask, 5 XOR stages: 16, 8, 4, 2, 1).
// - 0-way LDS bank conflicts via padded strides (`32 + 1 = 33`, `256 + 1 = 257`) and
//   broadcast-aligned block metadata reads on RDNA3's 32-bank x 4-byte LDS.
// - <= 32 KiB LDS per workgroup across all 3 kernels (sync_atoms, atom_chunks, merge),
//   guaranteeing >= 2 workgroups per CU occupancy within gfx1101's 64 KiB/CU LDS.
//
// Pure C++17 host-compilable header; HIP `__global__` kernels & launch wrappers are
// compiled natively under `#if defined(__HIPCC__)`.
#pragma once

#include "strata/core/qsa_photon_residual.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_PHOTON_HIP_HD __host__ __device__
#define STRATA_PHOTON_HIP_DEV __device__
#else
#define STRATA_PHOTON_HIP_HD
#define STRATA_PHOTON_HIP_DEV
#endif

namespace strata::kernels::photon_hip {

// ---------------------------------------------------------------------------
// 1. RDNA3 (gfx1101 / RX 7800 XT) Wave32 & LDS Hardware Constants
// ---------------------------------------------------------------------------

inline constexpr int      kWave32Size            = 32;
inline constexpr uint32_t kWave32FullMask        = 0xffffffffu;
inline constexpr int      kWave32ButterflyStages = 5;  // log2(32) = 5 (offsets 16, 8, 4, 2, 1)

inline constexpr uint32_t kGfx1101ComputeUnits   = 60u;
inline constexpr uint32_t kGfx1101LdsTotalBytes  = 65536u;  // 64 KiB LDS per CU (128 KiB per WGP)
inline constexpr uint32_t kGfx1101LdsBudgetBytes = 32768u;  // <= 32 KiB/WG -> >= 2 WG/CU occupancy
inline constexpr uint32_t kGfx1101LdsBanks       = 32u;     // 32 banks x 4 bytes = 128 B stride
inline constexpr uint32_t kGfx1101LdsBankBytes   = 4u;
inline constexpr uint32_t kGfx1101LdsBankPad     = 1u;      // +1 float pad eliminates 32-way conflicts

// PR #8511 PHOTON-Hopfield structural constants (q4_lite / Qwen4-35B-A3B defaults)
inline constexpr int kPhotonBlockTokens   = strata::core::kQsaPhotonBlockTokens;    // 64
inline constexpr int kPhotonAtomsPerBlock = strata::core::kQsaPhotonAtomsPerBlock;  // 2
inline constexpr int kPhotonMaxBlocks256k = strata::core::kQsaPhotonMaxBlocks256k;  // 4096
inline constexpr int kPhotonSplits        = strata::core::kQsaPhotonSplits;         // 32
inline constexpr int kPhotonHeadDim       = strata::core::kQsaPhotonQ4LiteHeadDim;  // 256
inline constexpr int kPhotonGqaGroup      = strata::core::kQsaPhotonQ4LiteGqaGroup; // 8
inline constexpr int kPhotonWorkgroupWaves   = 4;                                   // 4 Wave32 waves
inline constexpr int kPhotonWorkgroupThreads = kPhotonWorkgroupWaves * kWave32Size; // 128 threads

static_assert(kWave32Size == 32, "PHOTON HIP kernel requires Wave32");
static_assert(kWave32FullMask == 0xffffffffu, "Wave32 active mask must be 0xffffffffu");
static_assert(kGfx1101LdsTotalBytes == 65536u, "gfx1101 CU LDS is 64 KiB");
static_assert(kGfx1101LdsBudgetBytes == 32768u, "Per-WG LDS budget must be <= 32 KiB");

// ---------------------------------------------------------------------------
// 2. Opt-In Runtime Gate (`STRATA_QSA_PHOTON_HIP=1`, default OFF, Delta-KLD=0)
// ---------------------------------------------------------------------------

/// Strictly opt-in runtime gate for ROCm HIP Wave32 PHOTON-Hopfield residual.
/// Default OFF (`false`), guaranteeing Delta-KLD = 0.0 when unset or != "1".
inline bool qsa_photon_hip_env_enabled(const char* env_override = nullptr) noexcept {
    if (env_override != nullptr) {
        return env_override[0] == '1' && env_override[1] == '\0';
    }
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QSA_PHOTON_HIP");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

/// Architecture gate: primary target is `gfx1101` (RX 7800 XT / 7700 XT),
/// also supporting compatible Wave32 RDNA3 / RDNA3.5 / RDNA4 targets.
inline bool is_photon_hip_wave32_arch_supported(const char* gcn_arch_name) noexcept {
    return strata::kernels::gfx_arch_is_gfx11_wmma(gcn_arch_name) ||
           strata::kernels::gfx_arch_is_gfx12_wmma(gcn_arch_name);
}

/// Primary RX 7800 XT (`gfx1101`) exact architecture check.
inline bool is_gfx1101_target(const char* gcn_arch_name) noexcept {
    return strata::kernels::gfx_arch_is(gcn_arch_name, "gfx1101");
}

/// Runtime configuration for Wave32 HIP-native PHOTON-Hopfield residual execution.
struct QsaPhotonHipConfig {
    bool  enabled        = false;  ///< Default OFF: zero extra VRAM, stock QSA untouched (Delta-KLD = 0.0)
    float alpha          = strata::core::kQsaPhotonDefaultAlpha;
    int   topk_override  = strata::core::kQsaPhotonDefaultTopK;
    int   splits         = kPhotonSplits;
    int   wave_size      = kWave32Size;
    int   block_threads  = kPhotonWorkgroupThreads;
    bool  fp16_atoms     = true;   ///< Store Hopfield atoms in FP16 matching PR #8511 VRAM budget
    bool  arch_supported = false;

    /// Convert to core `QsaPhotonConfig` with `allow_hip_fallback = enabled` so
    /// the core contract recognizes the native HIP Wave32 backend when opted in.
    strata::core::QsaPhotonConfig to_core_config() const noexcept {
        strata::core::QsaPhotonConfig core_cfg;
        core_cfg.enabled            = enabled;
        core_cfg.alpha              = alpha;
        core_cfg.topk_override      = enabled ? topk_override : 0;
        core_cfg.allow_hip_fallback = enabled;
        return core_cfg;
    }
};

/// Resolve Wave32 HIP PHOTON configuration.
/// Requires BOTH opt-in (`cli_flag` or `STRATA_QSA_PHOTON_HIP=1`) AND a verified
/// Wave32 (`wave_size == 32`) RDNA3/4 target (e.g. `gfx1101`).
inline QsaPhotonHipConfig resolve_qsa_photon_hip_config(
        bool        cli_flag      = false,
        float       alpha         = strata::core::kQsaPhotonDefaultAlpha,
        int         topk_override = strata::core::kQsaPhotonDefaultTopK,
        const char* env_override  = nullptr,
        const char* gcn_arch_name = "gfx1101",
        int         wave_size     = kWave32Size,
        int         splits        = kPhotonSplits,
        bool        fp16_atoms    = true) noexcept {
    QsaPhotonHipConfig cfg;
    cfg.alpha          = (std::isfinite(alpha) && alpha > 0.0f) ? alpha : strata::core::kQsaPhotonDefaultAlpha;
    cfg.topk_override  = topk_override > 0 ? topk_override : 0;
    cfg.splits         = (splits > 0 && splits <= 128) ? splits : kPhotonSplits;
    cfg.wave_size      = wave_size;
    cfg.block_threads  = kPhotonWorkgroupThreads;
    cfg.fp16_atoms     = fp16_atoms;
    cfg.arch_supported = (wave_size == kWave32Size) && is_photon_hip_wave32_arch_supported(gcn_arch_name);

    const bool requested = cli_flag || qsa_photon_hip_env_enabled(env_override);
    cfg.enabled          = requested && cfg.arch_supported;
    if (!cfg.enabled) {
        cfg.topk_override = 0;
    }
    return cfg;
}

// ---------------------------------------------------------------------------
// 3. Zero-Bank-Conflict LDS Addressing, Verifier & <= 32 KiB Budget Plan
// ---------------------------------------------------------------------------

/// Compute RDNA3 LDS bank index [0..31] from a 32-bit word address.
STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_bank_of_word(uint32_t word_addr) noexcept {
    return word_addr & (kGfx1101LdsBanks - 1u);
}

/// Padded 32-bit word stride that eliminates 32-way LDS bank conflicts for power-of-two widths.
/// For `logical_words = 256`, returns `257` so lane `t` at `(row=t, col=c)` maps to bank `(t + c) % 32`.
STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_padded_stride(uint32_t logical_words) noexcept {
    return (logical_words % kGfx1101LdsBanks == 0u) ? (logical_words + kGfx1101LdsBankPad) : logical_words;
}

/// Padded 2D LDS word offset `[row][col]` with bank-conflict-free row stride.
STRATA_PHOTON_HIP_HD inline constexpr uint32_t lds_padded_offset(
        uint32_t row, uint32_t col, uint32_t logical_cols) noexcept {
    return row * lds_padded_stride(logical_cols) + col;
}

/// Count RDNA3 Wave32 LDS bank conflicts for a 32-lane simultaneous 32-bit word access.
/// Models hardware broadcast deduplication: multiple lanes reading the exact same word
/// address incur 0 bank conflicts. Returns `(max_distinct_addrs_in_same_bank - 1)` (0 = conflict-free).
inline uint32_t count_wave32_lds_bank_conflicts(
        const std::array<uint32_t, kWave32Size>& word_addrs,
        uint32_t active_mask = kWave32FullMask) noexcept {
    uint32_t bank_unique_addrs[kGfx1101LdsBanks][kWave32Size] = {};
    uint32_t bank_counts[kGfx1101LdsBanks]                     = {};

    for (int lane = 0; lane < kWave32Size; ++lane) {
        if (((active_mask >> static_cast<uint32_t>(lane)) & 1u) == 0u) continue;
        const uint32_t addr = word_addrs[static_cast<size_t>(lane)];
        const uint32_t bank = lds_bank_of_word(addr);
        bool seen = false;
        for (uint32_t k = 0; k < bank_counts[bank]; ++k) {
            if (bank_unique_addrs[bank][k] == addr) {
                seen = true;
                break;
            }
        }
        if (!seen) {
            bank_unique_addrs[bank][bank_counts[bank]++] = addr;
        }
    }

    uint32_t max_ways = 1u;
    for (uint32_t b = 0; b < kGfx1101LdsBanks; ++b) {
        if (bank_counts[b] > max_ways) {
            max_ways = bank_counts[b];
        }
    }
    return max_ways - 1u;
}

/// Compile-time LDS budget plan for all 3 Wave32 PHOTON-Hopfield HIP kernels on `gfx1101`.
struct PhotonHipLdsPlan {
    uint32_t head_dim_padded       = 0;
    uint32_t wave_scratch_stride   = 0;
    uint32_t sync_atoms_bytes      = 0;  ///< Kernel 1: 1-pass 2-means Hopfield atom builder
    uint32_t atom_chunks_bytes     = 0;  ///< Kernel 2: GQA-shared residual scan w/ exact coverage
    uint32_t merge_bytes           = 0;  ///< Kernel 3: Unified exact LSE merge

    constexpr uint32_t max_kernel_bytes() const noexcept {
        const uint32_t m12 = (sync_atoms_bytes > atom_chunks_bytes) ? sync_atoms_bytes : atom_chunks_bytes;
        return (m12 > merge_bytes) ? m12 : merge_bytes;
    }

    constexpr bool fits_32k_budget() const noexcept {
        return max_kernel_bytes() <= kGfx1101LdsBudgetBytes;
    }

    constexpr uint32_t min_workgroups_per_cu() const noexcept {
        const uint32_t mx = max_kernel_bytes();
        return (mx == 0u) ? 0u : (kGfx1101LdsTotalBytes / mx);
    }
};

/// Compute exact LDS byte footprint for all 3 kernels given model geometry.
inline constexpr PhotonHipLdsPlan compute_photon_hip_lds_plan(
        int head_dim    = kPhotonHeadDim,
        int gqa_group   = kPhotonGqaGroup,
        int max_blocks  = kPhotonMaxBlocks256k,
        int wg_waves    = kPhotonWorkgroupWaves,
        int max_chunks  = 64) noexcept {
    PhotonHipLdsPlan plan{};
    const uint32_t hd_pad    = lds_padded_stride(static_cast<uint32_t>(head_dim));
    const uint32_t w_stride  = lds_padded_stride(static_cast<uint32_t>(kWave32Size));  // 33 floats
    const uint32_t blk_pad   = lds_padded_stride(static_cast<uint32_t>(kPhotonBlockTokens));  // 65 floats
    const uint32_t chunk_pad = lds_padded_stride(static_cast<uint32_t>(max_chunks));  // 65 floats

    plan.head_dim_padded     = hd_pad;
    plan.wave_scratch_stride = w_stride;

    // Kernel 1 (sync_atoms):
    //   mu[hd_pad] + axis[hd_pad] + k_sum[2][hd_pad] + v_sum[2][hd_pad]  (6 * hd_pad floats)
    //   + d2[blk_pad] + cluster[blk_pad]                                 (2 * blk_pad words)
    //   + wave_scratch[wg_waves][w_stride]                               (wg_waves * 33 floats)
    plan.sync_atoms_bytes =
        (6u * hd_pad + 2u * blk_pad + static_cast<uint32_t>(wg_waves) * w_stride) *
        static_cast<uint32_t>(sizeof(float));

    // Kernel 2 (atom_chunks):
    //   shared Q[gqa_group][hd_pad]                                      (G * 257 * 4 B = 8,224 B)
    //   + covered[max_blocks] uint32_t exact per-cell block counters     (4096 * 4 B = 16,384 B)
    //   + wave_scratch[wg_waves][w_stride]                               (4 * 33 * 4 B = 528 B)
    //   + gqa_ml_scratch[gqa_group][2 * wg_waves]                        (8 * 8 * 4 B = 256 B)
    plan.atom_chunks_bytes =
        (static_cast<uint32_t>(gqa_group) * hd_pad +
         static_cast<uint32_t>(max_blocks) +
         static_cast<uint32_t>(wg_waves) * w_stride +
         static_cast<uint32_t>(gqa_group) * 2u * static_cast<uint32_t>(wg_waves)) *
        static_cast<uint32_t>(sizeof(float));

    // Kernel 3 (merge):
    //   m_chunks[chunk_pad] + l_chunks[chunk_pad] + wave_scratch[wg_waves][w_stride]
    plan.merge_bytes =
        (2u * chunk_pad + static_cast<uint32_t>(wg_waves) * w_stride) *
        static_cast<uint32_t>(sizeof(float));

    return plan;
}

inline constexpr PhotonHipLdsPlan kDefaultGfx1101LdsPlan = compute_photon_hip_lds_plan();

static_assert(kDefaultGfx1101LdsPlan.sync_atoms_bytes <= kGfx1101LdsBudgetBytes,
              "sync_atoms LDS must be <= 32 KiB on gfx1101");
static_assert(kDefaultGfx1101LdsPlan.atom_chunks_bytes <= kGfx1101LdsBudgetBytes,
              "atom_chunks LDS must be <= 32 KiB on gfx1101");
static_assert(kDefaultGfx1101LdsPlan.merge_bytes <= kGfx1101LdsBudgetBytes,
              "merge LDS must be <= 32 KiB on gfx1101");
static_assert(kDefaultGfx1101LdsPlan.fits_32k_budget(),
              "All PHOTON HIP Wave32 kernels must fit <= 32 KiB LDS");
static_assert(kDefaultGfx1101LdsPlan.min_workgroups_per_cu() >= 2u,
              "gfx1101 64 KiB LDS must fit >= 2 workgroups per CU");

// ---------------------------------------------------------------------------
// 4. WGP-Safe LDS Barrier & Portable IEEE-754 FP16 <-> FP32 Helpers
// ---------------------------------------------------------------------------

/// Synchronize all waves in a workgroup with explicit RDNA3 `lgkmcnt(0)` LDS visibility.
STRATA_PHOTON_HIP_HD inline void wgp_lds_barrier() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
      defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
#endif
}

/// Portable IEEE-754 FP32 -> FP16 (round-to-nearest-even) for host reference parity with HIP `__half`.
STRATA_PHOTON_HIP_HD inline uint16_t f32_to_f16_bits(float f) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __half h = __float2half(f);
    uint16_t bits = 0;
    __builtin_memcpy(&bits, &h, sizeof(bits));
    return bits;
#else
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t abs_x = x & 0x7fffffffu;
    if (abs_x >= 0x47800000u) {  // Inf or NaN or overflow -> clamp/NaN
        if (abs_x > 0x7f800000u) {
            return static_cast<uint16_t>(sign | 0x7e00u);  // quiet NaN
        }
        return static_cast<uint16_t>(sign | 0x7c00u);  // Inf
    }
    if (abs_x < 0x38800000u) {  // Subnormal or underflow to zero
        if (abs_x < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp = (abs_x >> 23);
        const uint32_t mant = (abs_x & 0x007fffffu) | 0x00800000u;
        const uint32_t shift = 113u - exp;
        const uint32_t half_lsb = 1u << (shift + 12u);
        const uint32_t rounded = mant + half_lsb - 1u + ((mant >> (shift + 13u)) & 1u);
        return static_cast<uint16_t>(sign | (rounded >> (shift + 13u)));
    }
    const uint32_t exp_biased = ((abs_x >> 23) - 112u) << 10;
    const uint32_t mant = abs_x & 0x007fffffu;
    const uint32_t round_bias = 0x00000fffu + ((mant >> 13) & 1u);
    const uint32_t mant_rounded = mant + round_bias;
    return static_cast<uint16_t>(sign | (exp_biased + (mant_rounded >> 13)));
#endif
}

/// Portable IEEE-754 FP16 -> FP32 conversion.
STRATA_PHOTON_HIP_HD inline float f16_bits_to_f32(uint16_t h) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, sizeof(hv));
    return __half2float(hv);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 113u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03ffu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// ---------------------------------------------------------------------------
// 5. Wave32 Butterfly Reductions (`0xffffffffu` mask, 5 XOR stages)
// ---------------------------------------------------------------------------

struct Wave32ArgMax {
    float val = -FLT_MAX;
    int   idx = 0;
};

#if defined(__HIP_DEVICE_COMPILE__)
/// Native RDNA3 Wave32 butterfly sum over all 32 lanes (`0xffffffffu` mask).
STRATA_PHOTON_HIP_DEV __forceinline__ float wave32_butterfly_sum_f32(
        float val, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;  // Wave32 full-wave butterfly across all 32 lanes
    val += __shfl_xor(val, 16, kWave32Size);
    val += __shfl_xor(val, 8,  kWave32Size);
    val += __shfl_xor(val, 4,  kWave32Size);
    val += __shfl_xor(val, 2,  kWave32Size);
    val += __shfl_xor(val, 1,  kWave32Size);
    return val;
}

/// Native RDNA3 Wave32 butterfly max over all 32 lanes (`0xffffffffu` mask).
STRATA_PHOTON_HIP_DEV __forceinline__ float wave32_butterfly_max_f32(
        float val, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;
    val = fmaxf(val, __shfl_xor(val, 16, kWave32Size));
    val = fmaxf(val, __shfl_xor(val, 8,  kWave32Size));
    val = fmaxf(val, __shfl_xor(val, 4,  kWave32Size));
    val = fmaxf(val, __shfl_xor(val, 2,  kWave32Size));
    val = fmaxf(val, __shfl_xor(val, 1,  kWave32Size));
    return val;
}

/// Native RDNA3 Wave32 butterfly argmax with deterministic smallest-index tie-break.
STRATA_PHOTON_HIP_DEV __forceinline__ Wave32ArgMax wave32_butterfly_argmax_f32(
        float val, int idx, uint32_t active_mask = kWave32FullMask) noexcept {
    (void)active_mask;
    for (int offset = 16; offset >= 1; offset >>= 1) {
        const float other_v = __shfl_xor(val, offset, kWave32Size);
        const int   other_i = __shfl_xor(idx, offset, kWave32Size);
        if (other_v > val || (other_v == val && other_i < idx)) {
            val = other_v;
            idx = other_i;
        }
    }
    return Wave32ArgMax{val, idx};
}
#endif

/// Host-testable exact 5-stage Wave32 butterfly sum (`offset = 16, 8, 4, 2, 1`, `0xffffffffu` mask).
/// Mirrors RDNA3 `__shfl_xor(val, offset, 32)` stage-by-stage; inactive lanes contribute 0.0f.
inline std::array<float, kWave32Size> wave32_host_butterfly_sum(
        const std::array<float, kWave32Size>& lane_vals,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<float, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        const bool active = ((active_mask >> static_cast<uint32_t>(l)) & 1u) != 0u;
        cur[static_cast<size_t>(l)] = active ? lane_vals[static_cast<size_t>(l)] : 0.0f;
    }
    for (int offset = 16; offset >= 1; offset >>= 1) {
        std::array<float, kWave32Size> next{};
        for (int l = 0; l < kWave32Size; ++l) {
            const int partner = l ^ offset;
            next[static_cast<size_t>(l)] =
                cur[static_cast<size_t>(l)] + cur[static_cast<size_t>(partner)];
        }
        cur = next;
    }
    return cur;
}

/// Host-testable exact 5-stage Wave32 butterfly max (`offset = 16, 8, 4, 2, 1`, `0xffffffffu` mask).
inline std::array<float, kWave32Size> wave32_host_butterfly_max(
        const std::array<float, kWave32Size>& lane_vals,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<float, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        const bool active = ((active_mask >> static_cast<uint32_t>(l)) & 1u) != 0u;
        cur[static_cast<size_t>(l)] = active ? lane_vals[static_cast<size_t>(l)] : -FLT_MAX;
    }
    for (int offset = 16; offset >= 1; offset >>= 1) {
        std::array<float, kWave32Size> next{};
        for (int l = 0; l < kWave32Size; ++l) {
            const int partner = l ^ offset;
            next[static_cast<size_t>(l)] =
                std::max(cur[static_cast<size_t>(l)], cur[static_cast<size_t>(partner)]);
        }
        cur = next;
    }
    return cur;
}

/// Host-testable exact 5-stage Wave32 butterfly argmax with smallest-index tie-break.
inline std::array<Wave32ArgMax, kWave32Size> wave32_host_butterfly_argmax(
        const std::array<float, kWave32Size>& lane_vals,
        const std::array<int, kWave32Size>&   lane_idxs,
        uint32_t active_mask = kWave32FullMask) noexcept {
    std::array<Wave32ArgMax, kWave32Size> cur{};
    for (int l = 0; l < kWave32Size; ++l) {
        const bool active = ((active_mask >> static_cast<uint32_t>(l)) & 1u) != 0u;
        cur[static_cast<size_t>(l)] = active
            ? Wave32ArgMax{lane_vals[static_cast<size_t>(l)], lane_idxs[static_cast<size_t>(l)]}
            : Wave32ArgMax{-FLT_MAX, std::numeric_limits<int>::max()};
    }
    for (int offset = 16; offset >= 1; offset >>= 1) {
        std::array<Wave32ArgMax, kWave32Size> next{};
        for (int l = 0; l < kWave32Size; ++l) {
            const auto& a = cur[static_cast<size_t>(l)];
            const auto& b = cur[static_cast<size_t>(l ^ offset)];
            next[static_cast<size_t>(l)] =
                (b.val > a.val || (b.val == a.val && b.idx < a.idx)) ? b : a;
        }
        cur = next;
    }
    return cur;
}

/// Wave32-striped FP32 dot product reduced via 5-stage XOR butterfly (`0xffffffffu` mask).
inline float wave32_host_dot_f32(const float* a, const float* b, int dim) noexcept {
    std::array<float, kWave32Size> lanes{};
    for (int d = 0; d < dim; ++d) {
        lanes[static_cast<size_t>(d & (kWave32Size - 1))] += a[d] * b[d];
    }
    const auto reduced = wave32_host_butterfly_sum(lanes, kWave32FullMask);
    return reduced[0];
}

// ---------------------------------------------------------------------------
// 6. KL-Divergence Helper (Verifies Delta-KLD = 0.0 When Gate Is OFF)
// ---------------------------------------------------------------------------

/// Compute discrete KL divergence D_KL(p || q) over two logit vectors (softmaxed in FP64).
/// Returns exact `0.0` when logits are bit-for-bit identical (e.g. `STRATA_QSA_PHOTON_HIP=0`).
inline double compute_logits_kld(const std::vector<float>& logits_p,
                                 const std::vector<float>& logits_q) noexcept {
    const size_t n = std::min(logits_p.size(), logits_q.size());
    if (n == 0) return 0.0;
    bool exact_match = (logits_p.size() == logits_q.size());
    if (exact_match) {
        for (size_t i = 0; i < n; ++i) {
            if (logits_p[i] != logits_q[i]) {
                exact_match = false;
                break;
            }
        }
        if (exact_match) return 0.0;
    }

    double mp = -std::numeric_limits<double>::infinity();
    double mq = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        mp = std::max(mp, static_cast<double>(logits_p[i]));
        mq = std::max(mq, static_cast<double>(logits_q[i]));
    }
    double zp = 0.0;
    double zq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        zp += std::exp(static_cast<double>(logits_p[i]) - mp);
        zq += std::exp(static_cast<double>(logits_q[i]) - mq);
    }
    const double log_zp = std::log(zp);
    const double log_zq = std::log(zq);
    double kld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double log_p = (static_cast<double>(logits_p[i]) - mp) - log_zp;
        const double log_q = (static_cast<double>(logits_q[i]) - mq) - log_zq;
        const double p = std::exp(log_p);
        if (p > 0.0) {
            kld += p * (log_p - log_q);
        }
    }
    return kld < 0.0 ? 0.0 : kld;
}

// ---------------------------------------------------------------------------
// 7. Host-Testable Wave32 PHOTON-Hopfield Reference Engine
// ---------------------------------------------------------------------------

/// Wave32 host-testable reference implementing the exact 3-kernel ROCm HIP PHOTON-Hopfield
/// residual pipeline:
///   1. `sync_blocks()`           - Wave32 butterfly 1-pass 2-means Hopfield atom builder
///   2. `accumulate_splits()`     - Split-K GQA-shared residual scan w/ exact coverage subtraction
///   3. `merge_qsa_and_splits()`  - Unified Wave32 butterfly LSE merge
class QsaPhotonHipWave32Reference {
public:
    QsaPhotonHipWave32Reference(int  n_kv_heads,
                                int  head_dim,
                                int  max_blocks = kPhotonMaxBlocks256k,
                                bool fp16_atoms = false)
        : n_kv_heads_(n_kv_heads),
          head_dim_(head_dim),
          max_blocks_(max_blocks),
          fp16_atoms_(fp16_atoms) {}

    int  n_kv_heads() const noexcept { return n_kv_heads_; }
    int  head_dim() const noexcept { return head_dim_; }
    int  max_blocks() const noexcept { return max_blocks_; }
    int  built_blocks() const noexcept { return built_blocks_; }
    bool fp16_atoms() const noexcept { return fp16_atoms_; }

    void invalidate() noexcept {
        built_blocks_ = 0;
        blocks_.clear();
    }

    /// Wave32 butterfly 1-pass 2-means atom builder for a single 64-token block.
    strata::core::HopfieldBlockAtoms build_block_atoms_wave32(
            const float* k_block, const float* v_block, int n_tokens,
            const uint8_t* valid_mask = nullptr) const {
        strata::core::HopfieldBlockAtoms out;
        const size_t hd = static_cast<size_t>(head_dim_ > 0 ? head_dim_ : 0);
        for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
            out.atoms[static_cast<size_t>(a)].k.assign(hd, 0.0f);
            out.atoms[static_cast<size_t>(a)].v.assign(hd, 0.0f);
            out.atoms[static_cast<size_t>(a)].log_weight = strata::core::kQsaPhotonEmptyLogWeight;
            out.atoms[static_cast<size_t>(a)].count      = 0;
        }
        if (!k_block || !v_block || n_tokens <= 0 || head_dim_ <= 0) {
            return out;
        }
        const int n = std::min(n_tokens, kPhotonBlockTokens);

        // Stage 1: Mean key over valid tokens (Wave32-striped across 64 tokens = 2 Wave32 waves)
        std::vector<float> mu(hd, 0.0f);
        int valid_cnt = 0;
        for (int i = 0; i < n; ++i) {
            if (valid_mask && valid_mask[i] == 0) continue;
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            for (size_t d = 0; d < hd; ++d) mu[d] += ki[d];
            ++valid_cnt;
        }
        out.valid_tokens = valid_cnt;
        if (valid_cnt == 0) return out;
        const float inv_n = 1.0f / static_cast<float>(valid_cnt);
        for (size_t d = 0; d < hd; ++d) mu[d] *= inv_n;

        // Stage 2: Furthest token from mean via Wave32 butterfly squared-distance & argmax
        std::array<float, kWave32Size> wave_best_d2{};
        std::array<int, kWave32Size>   wave_best_idx{};
        wave_best_d2.fill(-1.0f);
        wave_best_idx.fill(0);

        for (int i = 0; i < n; ++i) {
            const bool is_valid = (!valid_mask || valid_mask[i] != 0);
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            std::array<float, kWave32Size> d2_lanes{};
            for (size_t d = 0; d < hd; ++d) {
                const float diff = (is_valid ? ki[d] : 0.0f) - mu[d];
                d2_lanes[d & 31u] += diff * diff;
            }
            const float d2 = wave32_host_butterfly_sum(d2_lanes, kWave32FullMask)[0];
            const size_t slot = static_cast<size_t>(i & 31);
            if (d2 > wave_best_d2[slot] || (d2 == wave_best_d2[slot] && i < wave_best_idx[slot])) {
                wave_best_d2[slot]  = d2;
                wave_best_idx[slot] = i;
            }
        }
        const int far_idx = wave32_host_butterfly_argmax(wave_best_d2, wave_best_idx, kWave32FullMask)[0].idx;

        std::vector<float> axis(hd, 0.0f);
        const bool far_valid = (!valid_mask || valid_mask[far_idx] != 0);
        const float* k_far = k_block + static_cast<size_t>(far_idx) * hd;
        for (size_t d = 0; d < hd; ++d) {
            axis[d] = (far_valid ? k_far[d] : 0.0f) - mu[d];
        }

        // Stage 3: Partition tokens via Wave32 butterfly dot((k_i - mu), axis)
        int counts[2] = {0, 0};
        std::vector<float> centered(hd, 0.0f);
        for (int i = 0; i < n; ++i) {
            const bool is_valid = (!valid_mask || valid_mask[i] != 0);
            const float* ki = k_block + static_cast<size_t>(i) * hd;
            const float* vi = v_block + static_cast<size_t>(i) * hd;
            for (size_t d = 0; d < hd; ++d) {
                centered[d] = (is_valid ? ki[d] : 0.0f) - mu[d];
            }
            const float dot = wave32_host_dot_f32(centered.data(), axis.data(), head_dim_);
            const int cluster = (dot >= 0.0f) ? 1 : 0;
            ++counts[cluster];
            auto& atom = out.atoms[static_cast<size_t>(cluster)];
            for (size_t d = 0; d < hd; ++d) {
                atom.k[d] += is_valid ? ki[d] : 0.0f;
                atom.v[d] += is_valid ? vi[d] : 0.0f;
            }
        }

        // Stage 4: Finalize centroids (with optional FP16 round-trip matching HIP storage) & log-weights
        for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
            auto& atom = out.atoms[static_cast<size_t>(a)];
            atom.count = counts[a];
            if (counts[a] > 0) {
                const float inv_c = 1.0f / static_cast<float>(counts[a]);
                for (size_t d = 0; d < hd; ++d) {
                    float kv = atom.k[d] * inv_c;
                    float vv = atom.v[d] * inv_c;
                    if (fp16_atoms_) {
                        kv = f16_bits_to_f32(f32_to_f16_bits(kv));
                        vv = f16_bits_to_f32(f32_to_f16_bits(vv));
                    }
                    atom.k[d] = kv;
                    atom.v[d] = vv;
                }
                atom.log_weight = std::log(static_cast<float>(counts[a]));
            } else {
                atom.log_weight = strata::core::kQsaPhotonEmptyLogWeight;
            }
        }
        return out;
    }

    /// Lazy incremental block sync from contiguous `[n_kv, n_kv_heads, head_dim]` K/V.
    int sync_blocks(const float* k_seq, const float* v_seq, int n_kv) {
        if (!k_seq || !v_seq || n_kv <= 0 || n_kv_heads_ <= 0 || head_dim_ <= 0) {
            return 0;
        }
        int target = n_kv / kPhotonBlockTokens;
        if (target > max_blocks_) target = max_blocks_;
        if (target < built_blocks_) {
            built_blocks_ = std::max(0, target - 1);
            blocks_.resize(static_cast<size_t>(built_blocks_) * static_cast<size_t>(n_kv_heads_));
        }
        if (target == built_blocks_) {
            return 0;
        }

        const size_t hd  = static_cast<size_t>(head_dim_);
        const size_t hkv = static_cast<size_t>(n_kv_heads_);
        blocks_.resize(static_cast<size_t>(target) * hkv);

        std::vector<float> k_buf(static_cast<size_t>(kPhotonBlockTokens) * hd);
        std::vector<float> v_buf(static_cast<size_t>(kPhotonBlockTokens) * hd);

        int newly_built = 0;
        for (int blk = built_blocks_; blk < target; ++blk) {
            const int c0 = blk * kPhotonBlockTokens;
            for (int kh = 0; kh < n_kv_heads_; ++kh) {
                for (int i = 0; i < kPhotonBlockTokens; ++i) {
                    const size_t src_off = (static_cast<size_t>(c0 + i) * hkv + static_cast<size_t>(kh)) * hd;
                    const size_t dst_off = static_cast<size_t>(i) * hd;
                    std::copy_n(k_seq + src_off, hd, k_buf.data() + dst_off);
                    std::copy_n(v_seq + src_off, hd, v_buf.data() + dst_off);
                }
                blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kh)] =
                    build_block_atoms_wave32(k_buf.data(), v_buf.data(), kPhotonBlockTokens);
            }
            ++newly_built;
        }
        built_blocks_ = target;
        return newly_built;
    }

    /// Split-K Wave32 residual scan matching `qsa_photon_atom_chunks_wave32_kernel`.
    /// Returns `cfg.splits` partials (all empty when `!cfg.enabled` -> Delta-KLD = 0.0).
    std::vector<strata::core::QsaLsePartial> accumulate_residual_splits(
            const float* q, int kv_head, int n_kv, const int32_t* selected_ids, int width,
            float scale, const QsaPhotonHipConfig& cfg) const {
        const int n_splits = (cfg.splits > 0) ? cfg.splits : kPhotonSplits;
        std::vector<strata::core::QsaLsePartial> partials;
        partials.reserve(static_cast<size_t>(n_splits));
        for (int s = 0; s < n_splits; ++s) {
            partials.push_back(strata::core::QsaLsePartial::empty(head_dim_));
        }

        if (!cfg.enabled || !q || kv_head < 0 || kv_head >= n_kv_heads_ || head_dim_ <= 0) {
            return partials;
        }
        const int n_pblks = std::min(n_kv / kPhotonBlockTokens, built_blocks_);
        if (n_pblks <= 0 || n_kv <= width) {
            return partials;
        }

        // Exact per-cell coverage tally (`uint32_t covered[n_pblks]`, matching LDS table)
        std::vector<uint32_t> covered(static_cast<size_t>(n_pblks), 0u);
        if (selected_ids && width > 0) {
            for (int i = 0; i < width; ++i) {
                const int32_t cell = selected_ids[i];
                if (cell >= 0) {
                    const int blk = cell / kPhotonBlockTokens;
                    if (blk < n_pblks) {
                        ++covered[static_cast<size_t>(blk)];
                    }
                }
            }
        }

        const float  log_alpha = std::log(cfg.alpha > 0.0f ? cfg.alpha : strata::core::kQsaPhotonDefaultAlpha);
        const size_t hd        = static_cast<size_t>(head_dim_);
        const size_t hkv       = static_cast<size_t>(n_kv_heads_);

        // Partition blocks across `n_splits` strided splits (matching Wave32 GPU grid)
        for (int sp = 0; sp < n_splits; ++sp) {
            auto& out = partials[static_cast<size_t>(sp)];
            for (int blk = sp; blk < n_pblks; blk += n_splits) {
                const int cov = static_cast<int>(covered[static_cast<size_t>(blk)]);
                const int rem = kPhotonBlockTokens - cov;
                if (rem <= 0) continue;

                const float log_adj = log_alpha +
                                      (rem < kPhotonBlockTokens
                                           ? std::log(static_cast<float>(rem) / static_cast<float>(kPhotonBlockTokens))
                                           : 0.0f);
                const auto& blk_atoms = blocks_[static_cast<size_t>(blk) * hkv + static_cast<size_t>(kv_head)];

                for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
                    const auto& atom = blk_atoms.atoms[static_cast<size_t>(a)];
                    const float lw   = atom.log_weight + log_adj;
                    if (lw <= strata::core::kQsaPhotonDeadLogWeight) continue;

                    const float dot   = wave32_host_dot_f32(q, atom.k.data(), head_dim_);
                    const float score = dot * scale + lw;
                    const float m_new = std::max(out.m, score);
                    const float e_old = (out.m == -FLT_MAX) ? 0.0f : std::exp(out.m - m_new);
                    const float e_new = std::exp(score - m_new);
                    out.l             = out.l * e_old + e_new;
                    for (size_t d = 0; d < hd; ++d) {
                        out.acc[d] = out.acc[d] * e_old + e_new * atom.v[d];
                    }
                    out.m = m_new;
                }
            }
        }
        return partials;
    }

    /// Unified exact LSE merge of raw QSA chunks and all PHOTON split partials using
    /// Wave32 butterfly max/sum reductions (`qsa_photon_merge_wave32_kernel` reference).
    /// When all PHOTON split partials are empty (e.g. gate OFF), produces output bit-for-bit
    /// identical to stock QSA chunk merge (`Delta-KLD = 0.0`).
    static std::vector<float> merge_qsa_and_photon_splits_wave32(
            const std::vector<strata::core::QsaLsePartial>& qsa_chunks,
            const std::vector<strata::core::QsaLsePartial>& photon_splits,
            int head_dim) {
        const size_t hd = static_cast<size_t>(head_dim > 0 ? head_dim : 0);
        std::vector<float> out(hd, 0.0f);
        if (hd == 0) return out;

        // Fast-path check: if all PHOTON splits are empty, delegate directly to stock merge
        // guaranteeing bit-for-bit identity (Delta-KLD = 0.0).
        bool any_photon = false;
        for (const auto& p : photon_splits) {
            if (!p.is_empty()) {
                any_photon = true;
                break;
            }
        }
        if (!any_photon) {
            return strata::core::merge_qsa_and_photon_lse(
                qsa_chunks, strata::core::QsaLsePartial::empty(head_dim), head_dim);
        }

        // Wave32 butterfly global max `M` over all QSA chunks + PHOTON splits
        std::array<float, kWave32Size> m_lanes{};
        m_lanes.fill(-FLT_MAX);
        int idx = 0;
        for (const auto& c : qsa_chunks) {
            if (!c.is_empty()) {
                const size_t lane = static_cast<size_t>(idx & 31);
                m_lanes[lane] = std::max(m_lanes[lane], c.m);
            }
            ++idx;
        }
        for (const auto& p : photon_splits) {
            if (!p.is_empty()) {
                const size_t lane = static_cast<size_t>(idx & 31);
                m_lanes[lane] = std::max(m_lanes[lane], p.m);
            }
            ++idx;
        }
        const float M = wave32_host_butterfly_max(m_lanes, kWave32FullMask)[0];
        if (M == -FLT_MAX) {
            return out;
        }

        // Wave32 butterfly total normalizer `L` and weighted value accumulation
        std::array<float, kWave32Size> l_lanes{};
        l_lanes.fill(0.0f);
        idx = 0;
        for (const auto& c : qsa_chunks) {
            if (!c.is_empty() && c.acc.size() >= hd) {
                const float w = std::exp(c.m - M);
                l_lanes[static_cast<size_t>(idx & 31)] += c.l * w;
                for (size_t d = 0; d < hd; ++d) {
                    out[d] += c.acc[d] * w;
                }
            }
            ++idx;
        }
        for (const auto& p : photon_splits) {
            if (!p.is_empty() && p.acc.size() >= hd) {
                const float w = std::exp(p.m - M);
                l_lanes[static_cast<size_t>(idx & 31)] += p.l * w;
                for (size_t d = 0; d < hd; ++d) {
                    out[d] += p.acc[d] * w;
                }
            }
            ++idx;
        }
        const float L = wave32_host_butterfly_sum(l_lanes, kWave32FullMask)[0];
        if (L > 0.0f) {
            const float inv_l = 1.0f / L;
            for (size_t d = 0; d < hd; ++d) {
                out[d] *= inv_l;
            }
        }
        return out;
    }

private:
    int  n_kv_heads_   = 0;
    int  head_dim_     = 0;
    int  max_blocks_   = kPhotonMaxBlocks256k;
    bool fp16_atoms_   = false;
    int  built_blocks_ = 0;
    std::vector<strata::core::HopfieldBlockAtoms> blocks_;
};

// ---------------------------------------------------------------------------
// 8. Native ROCm HIP Wave32 Device Kernels (`#if defined(__HIPCC__)`)
// ---------------------------------------------------------------------------

#if defined(__HIPCC__)

/// Kernel 1: Wave32 HIP 1-pass 2-means Hopfield atom builder (`<= 7.2 KiB` LDS, 0-way bank conflicts).
/// Grid: `(n_new_blocks, n_kv_heads, 1)`, Block: `128` threads (4 Wave32 waves).
__global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_sync_atoms_wave32_kernel(
        const __half* __restrict__ k_seq,
        const __half* __restrict__ v_seq,
        __half*       __restrict__ atom_k,
        __half*       __restrict__ atom_v,
        float*        __restrict__ atom_lw,
        int first_blk,
        int n_kv_heads,
        int head_dim) {
    constexpr uint32_t kHdPad = lds_padded_stride(static_cast<uint32_t>(kPhotonHeadDim));
    constexpr uint32_t kBlkPad = lds_padded_stride(static_cast<uint32_t>(kPhotonBlockTokens));
    constexpr uint32_t kWavePad = lds_padded_stride(static_cast<uint32_t>(kWave32Size));

    __shared__ float s_mu[kHdPad];
    __shared__ float s_axis[kHdPad];
    __shared__ float s_ksum[kPhotonAtomsPerBlock][kHdPad];
    __shared__ float s_vsum[kPhotonAtomsPerBlock][kHdPad];
    __shared__ float s_d2[kBlkPad];
    __shared__ int   s_cluster[kBlkPad];
    __shared__ float s_wave_scratch[kPhotonWorkgroupWaves][kWavePad];

    const int blk = first_blk + static_cast<int>(blockIdx.x);
    const int kh  = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int c0  = blk * kPhotonBlockTokens;

    // 1. Compute mean key `mu[0..head_dim-1]`
    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float acc = 0.0f;
        for (int i = 0; i < kPhotonBlockTokens; ++i) {
            const size_t off = (static_cast<size_t>(c0 + i) * static_cast<size_t>(n_kv_heads) +
                                static_cast<size_t>(kh)) * static_cast<size_t>(head_dim) +
                               static_cast<size_t>(d);
            acc += __half2float(k_seq[off]);
        }
        s_mu[d] = acc * (1.0f / static_cast<float>(kPhotonBlockTokens));
        s_ksum[0][d] = 0.0f;
        s_ksum[1][d] = 0.0f;
        s_vsum[0][d] = 0.0f;
        s_vsum[1][d] = 0.0f;
    }
    wgp_lds_barrier();

    // 2. Each of the 4 waves computes squared distance for 16 tokens via Wave32 butterfly sum
    for (int i = wid; i < kPhotonBlockTokens; i += kPhotonWorkgroupWaves) {
        const size_t base = (static_cast<size_t>(c0 + i) * static_cast<size_t>(n_kv_heads) +
                             static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        float d2 = 0.0f;
        for (int d = lane; d < head_dim; d += kWave32Size) {
            const float diff = __half2float(k_seq[base + static_cast<size_t>(d)]) - s_mu[d];
            d2 += diff * diff;
        }
        d2 = wave32_butterfly_sum_f32(d2, kWave32FullMask);
        if (lane == 0) {
            s_d2[i] = d2;
        }
    }
    wgp_lds_barrier();

    // Wave 0 finds global argmax across 64 tokens via 2-step Wave32 butterfly argmax
    if (wid == 0) {
        const float v0 = s_d2[lane];
        const float v1 = s_d2[lane + 32];
        const float bv = (v1 > v0) ? v1 : v0;
        const int   bi = (v1 > v0) ? (lane + 32) : lane;
        const auto best = wave32_butterfly_argmax_f32(bv, bi, kWave32FullMask);
        if (lane == 0) {
            s_wave_scratch[0][0] = __int_as_float(best.idx);
        }
    }
    wgp_lds_barrier();

    const int far_idx = __float_as_int(s_wave_scratch[0][0]);
    const size_t far_base = (static_cast<size_t>(c0 + far_idx) * static_cast<size_t>(n_kv_heads) +
                             static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        s_axis[d] = __half2float(k_seq[far_base + static_cast<size_t>(d)]) - s_mu[d];
    }
    wgp_lds_barrier();

    // 3. Partition tokens into cluster 0/1 via Wave32 butterfly dot product
    for (int i = wid; i < kPhotonBlockTokens; i += kPhotonWorkgroupWaves) {
        const size_t base = (static_cast<size_t>(c0 + i) * static_cast<size_t>(n_kv_heads) +
                             static_cast<size_t>(kh)) * static_cast<size_t>(head_dim);
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += kWave32Size) {
            const float diff = __half2float(k_seq[base + static_cast<size_t>(d)]) - s_mu[d];
            dot += diff * s_axis[d];
        }
        dot = wave32_butterfly_sum_f32(dot, kWave32FullMask);
        if (lane == 0) {
            s_cluster[i] = (dot >= 0.0f) ? 1 : 0;
        }
    }
    wgp_lds_barrier();

    // 4. Accumulate centroids and write FP16 atom K/V + FP32 log-weight
    int cnt0 = 0;
    int cnt1 = 0;
    for (int i = 0; i < kPhotonBlockTokens; ++i) {
        if (s_cluster[i] == 1) ++cnt1;
        else ++cnt0;
    }

    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float k0 = 0.0f, k1 = 0.0f, v0 = 0.0f, v1 = 0.0f;
        for (int i = 0; i < kPhotonBlockTokens; ++i) {
            const size_t off = (static_cast<size_t>(c0 + i) * static_cast<size_t>(n_kv_heads) +
                                static_cast<size_t>(kh)) * static_cast<size_t>(head_dim) +
                               static_cast<size_t>(d);
            const float kv = __half2float(k_seq[off]);
            const float vv = __half2float(v_seq[off]);
            if (s_cluster[i] == 1) {
                k1 += kv;
                v1 += vv;
            } else {
                k0 += kv;
                v0 += vv;
            }
        }
        const size_t a_base = (static_cast<size_t>(blk) * static_cast<size_t>(n_kv_heads) +
                               static_cast<size_t>(kh)) * static_cast<size_t>(kPhotonAtomsPerBlock);
        const float inv0 = (cnt0 > 0) ? (1.0f / static_cast<float>(cnt0)) : 0.0f;
        const float inv1 = (cnt1 > 0) ? (1.0f / static_cast<float>(cnt1)) : 0.0f;
        atom_k[(a_base + 0u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(k0 * inv0);
        atom_v[(a_base + 0u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(v0 * inv0);
        atom_k[(a_base + 1u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(k1 * inv1);
        atom_v[(a_base + 1u) * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = __float2half(v1 * inv1);

        if (d == 0) {
            atom_lw[a_base + 0u] = (cnt0 > 0) ? logf(static_cast<float>(cnt0)) : strata::core::kQsaPhotonEmptyLogWeight;
            atom_lw[a_base + 1u] = (cnt1 > 0) ? logf(static_cast<float>(cnt1)) : strata::core::kQsaPhotonEmptyLogWeight;
        }
    }
}

/// Kernel 2: Wave32 HIP GQA-shared residual scan (`<= 25.4 KiB` LDS <= 32 KiB, 0-way bank conflicts).
/// Grid: `(splits, n_kv_heads, n_q)`, Block: `128` threads (4 Wave32 waves).
__global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_atom_chunks_wave32_kernel(
        const float*   __restrict__ q_all,         // [n_q, n_kv_heads * gqa_group, head_dim]
        const __half*  __restrict__ atom_k,        // [max_blocks, n_kv_heads, 2, head_dim]
        const __half*  __restrict__ atom_v,        // [max_blocks, n_kv_heads, 2, head_dim]
        const float*   __restrict__ atom_lw,       // [max_blocks, n_kv_heads, 2]
        const int32_t* __restrict__ selected_ids,  // [n_q, width]
        float*         __restrict__ out_acc,       // [n_q, n_kv_heads, splits, gqa_group, head_dim]
        float*         __restrict__ out_m,         // [n_q, n_kv_heads, splits, gqa_group]
        float*         __restrict__ out_l,         // [n_q, n_kv_heads, splits, gqa_group]
        int n_kv_heads,
        int gqa_group,
        int head_dim,
        int n_pblks,
        int width,
        int splits,
        float scale,
        float log_alpha) {
    constexpr uint32_t kHdPad = lds_padded_stride(static_cast<uint32_t>(kPhotonHeadDim));
    __shared__ float    s_q[kPhotonGqaGroup][kHdPad];
    __shared__ uint32_t s_covered[kPhotonMaxBlocks256k];

    const int sp   = static_cast<int>(blockIdx.x);
    const int kh   = static_cast<int>(blockIdx.y);
    const int qi   = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    // 1. Cooperative load of GQA-shared Q heads into padded LDS (0-way bank conflicts)
    for (int g = 0; g < gqa_group; ++g) {
        const size_t q_base = (static_cast<size_t>(qi) * static_cast<size_t>(n_kv_heads * gqa_group) +
                               static_cast<size_t>(kh * gqa_group + g)) * static_cast<size_t>(head_dim);
        for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
            s_q[g][d] = q_all[q_base + static_cast<size_t>(d)];
        }
    }

    // 2. Zero and tally exact per-block coverage from QSA `selected_ids`
    for (int b = tid; b < n_pblks; b += kPhotonWorkgroupThreads) {
        s_covered[b] = 0u;
    }
    wgp_lds_barrier();

    const int32_t* ids_row = selected_ids + static_cast<size_t>(qi) * static_cast<size_t>(width);
    for (int i = tid; i < width; i += kPhotonWorkgroupThreads) {
        const int32_t cell = ids_row[i];
        if (cell >= 0) {
            const int blk = cell / kPhotonBlockTokens;
            if (blk < n_pblks) {
                atomicAdd(&s_covered[blk], 1u);
            }
        }
    }
    wgp_lds_barrier();

    // 3. Each Wave32 processes assigned GQA query heads `g = wid, wid + 4, ...`
    for (int g = wid; g < gqa_group; g += kPhotonWorkgroupWaves) {
        float acc_reg[kPhotonHeadDim / kWave32Size];
        for (int r = 0; r < kPhotonHeadDim / kWave32Size; ++r) acc_reg[r] = 0.0f;
        float m_cur = -FLT_MAX;
        float l_cur = 0.0f;

        for (int blk = sp; blk < n_pblks; blk += splits) {
            const int cov = static_cast<int>(s_covered[blk]);  // uniform broadcast across Wave32 (0-way conflict)
            const int rem = kPhotonBlockTokens - cov;
            if (rem <= 0) continue;

            const float log_adj = log_alpha +
                                  (rem < kPhotonBlockTokens
                                       ? logf(static_cast<float>(rem) / static_cast<float>(kPhotonBlockTokens))
                                       : 0.0f);
            const size_t a_base = (static_cast<size_t>(blk) * static_cast<size_t>(n_kv_heads) +
                                   static_cast<size_t>(kh)) * static_cast<size_t>(kPhotonAtomsPerBlock);

            for (int a = 0; a < kPhotonAtomsPerBlock; ++a) {
                const float lw = atom_lw[a_base + static_cast<size_t>(a)] + log_adj;
                if (lw <= strata::core::kQsaPhotonDeadLogWeight) continue;

                const size_t kv_off = (a_base + static_cast<size_t>(a)) * static_cast<size_t>(head_dim);
                float dot = 0.0f;
                for (int r = 0; r < kPhotonHeadDim / kWave32Size; ++r) {
                    const int d = lane + r * kWave32Size;
                    if (d < head_dim) {
                        dot += s_q[g][d] * __half2float(atom_k[kv_off + static_cast<size_t>(d)]);
                    }
                }
                dot = wave32_butterfly_sum_f32(dot, kWave32FullMask);

                const float score = dot * scale + lw;
                const float m_new = fmaxf(m_cur, score);
                const float e_old = (m_cur == -FLT_MAX) ? 0.0f : expf(m_cur - m_new);
                const float e_new = expf(score - m_new);
                l_cur             = l_cur * e_old + e_new;
                for (int r = 0; r < kPhotonHeadDim / kWave32Size; ++r) {
                    const int d = lane + r * kWave32Size;
                    if (d < head_dim) {
                        acc_reg[r] = acc_reg[r] * e_old +
                                     e_new * __half2float(atom_v[kv_off + static_cast<size_t>(d)]);
                    }
                }
                m_cur = m_new;
            }
        }

        const size_t ml_idx = (((static_cast<size_t>(qi) * static_cast<size_t>(n_kv_heads) +
                                 static_cast<size_t>(kh)) * static_cast<size_t>(splits) +
                                static_cast<size_t>(sp)) * static_cast<size_t>(gqa_group) +
                               static_cast<size_t>(g));
        if (lane == 0) {
            out_m[ml_idx] = m_cur;
            out_l[ml_idx] = l_cur;
        }
        float* dst_acc = out_acc + ml_idx * static_cast<size_t>(head_dim);
        for (int r = 0; r < kPhotonHeadDim / kWave32Size; ++r) {
            const int d = lane + r * kWave32Size;
            if (d < head_dim) {
                dst_acc[d] = acc_reg[r];
            }
        }
    }
}

/// Kernel 3: Wave32 HIP unified exact LSE merge (`<= 1.1 KiB` LDS, 0-way bank conflicts).
/// Grid: `(n_q_heads, n_q, 1)`, Block: `128` threads (4 Wave32 waves).
__global__ __launch_bounds__(kPhotonWorkgroupThreads, 2) void qsa_photon_merge_wave32_kernel(
        const float* __restrict__ qsa_acc,
        const float* __restrict__ qsa_m,
        const float* __restrict__ qsa_l,
        int n_qsa_chunks,
        const float* __restrict__ photon_acc,
        const float* __restrict__ photon_m,
        const float* __restrict__ photon_l,
        int n_photon_splits,
        float* __restrict__ out,
        int n_q_heads,
        int head_dim) {
    constexpr uint32_t kWavePad = lds_padded_stride(static_cast<uint32_t>(kWave32Size));
    __shared__ float s_wave_m[kWavePad];
    __shared__ float s_wave_l[kWavePad];

    const int qh   = static_cast<int>(blockIdx.x);
    const int qi   = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const size_t head_idx = static_cast<size_t>(qi) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh);
    const int total_parts = n_qsa_chunks + n_photon_splits;

    // 1. Wave32 butterfly global max `M`
    float local_m = -FLT_MAX;
    for (int p = tid; p < total_parts; p += kPhotonWorkgroupThreads) {
        const float pm = (p < n_qsa_chunks)
                             ? qsa_m[head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p)]
                             : photon_m[head_idx * static_cast<size_t>(n_photon_splits) +
                                        static_cast<size_t>(p - n_qsa_chunks)];
        const float pl = (p < n_qsa_chunks)
                             ? qsa_l[head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p)]
                             : photon_l[head_idx * static_cast<size_t>(n_photon_splits) +
                                        static_cast<size_t>(p - n_qsa_chunks)];
        if (pl > 0.0f && pm > local_m) local_m = pm;
    }
    local_m = wave32_butterfly_max_f32(local_m, kWave32FullMask);
    if (lane == 0) s_wave_m[wid] = local_m;
    wgp_lds_barrier();

    float M = -FLT_MAX;
    for (int w = 0; w < kPhotonWorkgroupWaves; ++w) {
        if (s_wave_m[w] > M) M = s_wave_m[w];
    }
    if (M == -FLT_MAX) {
        for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
            out[head_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = 0.0f;
        }
        return;
    }

    // 2. Wave32 butterfly normalizer `L`
    float local_l = 0.0f;
    for (int p = tid; p < total_parts; p += kPhotonWorkgroupThreads) {
        const float pm = (p < n_qsa_chunks)
                             ? qsa_m[head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p)]
                             : photon_m[head_idx * static_cast<size_t>(n_photon_splits) +
                                        static_cast<size_t>(p - n_qsa_chunks)];
        const float pl = (p < n_qsa_chunks)
                             ? qsa_l[head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p)]
                             : photon_l[head_idx * static_cast<size_t>(n_photon_splits) +
                                        static_cast<size_t>(p - n_qsa_chunks)];
        if (pl > 0.0f && pm != -FLT_MAX) {
            local_l += pl * expf(pm - M);
        }
    }
    local_l = wave32_butterfly_sum_f32(local_l, kWave32FullMask);
    if (lane == 0) s_wave_l[wid] = local_l;
    wgp_lds_barrier();

    float L = 0.0f;
    for (int w = 0; w < kPhotonWorkgroupWaves; ++w) L += s_wave_l[w];
    const float inv_l = (L > 0.0f) ? (1.0f / L) : 0.0f;

    // 3. Weighted value merge across all chunks + PHOTON splits
    for (int d = tid; d < head_dim; d += kPhotonWorkgroupThreads) {
        float acc = 0.0f;
        for (int p = 0; p < n_qsa_chunks; ++p) {
            const size_t idx = head_idx * static_cast<size_t>(n_qsa_chunks) + static_cast<size_t>(p);
            const float pl = qsa_l[idx];
            const float pm = qsa_m[idx];
            if (pl > 0.0f && pm != -FLT_MAX) {
                acc += qsa_acc[idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] * expf(pm - M);
            }
        }
        for (int p = 0; p < n_photon_splits; ++p) {
            const size_t idx = head_idx * static_cast<size_t>(n_photon_splits) + static_cast<size_t>(p);
            const float pl = photon_l[idx];
            const float pm = photon_m[idx];
            if (pl > 0.0f && pm != -FLT_MAX) {
                acc += photon_acc[idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] * expf(pm - M);
            }
        }
        out[head_idx * static_cast<size_t>(head_dim) + static_cast<size_t>(d)] = acc * inv_l;
    }
}

#endif  // defined(__HIPCC__)

}  // namespace strata::kernels::photon_hip
