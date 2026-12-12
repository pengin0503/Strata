#pragma once
// engine/include/strata/core/rdna3_wmma_tile_planner.hpp
//
// Pack 21 Lane 3 (Track B1: RDNA 3 Specialized Import #1):
//   MLxcel 0.8 (Nov 2026) / llama.cpp ROCm RDNA3 MMQ/WMMA / ROCm AITER
//   Wave32 WMMA Tile & Bank-Conflict-Free LDS XOR Swizzle Planner.
//
// Dual-vendor parity:
//   - AMD Radeon RX 7800 XT (gfx1101, RDNA 3, Wave32, 60 CUs, 64 KiB LDS/WGP,
//     32 LDS banks, WMMA 16x16x16, -2^-24 zero-cancellation quirk)
//   - NVIDIA GeForce RTX 3060 (sm_86, Ampere, Warp32, 28 SMs, 100 KiB SMEM/SM,
//     32 banks, mma.sync.m16n8k16)
//
// Hard invariants:
//   - FP8 is strictly rejected on all paths (STRATA_KV_FP8=0 / no FP8 WMMA on gfx11 or sm_86).
//   - Dynamic env toggle `rdna3_wmma_planner_enabled()` reads `STRATA_RDNA3_WMMA_PLANNER`
//     on every call (never static-cached; default OFF).
//
// Portable C++20 header-only (Linux GCC/Clang + Windows MSVC/Clang-CL).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// 1. Dynamic Environment Toggle (never static-cached; default OFF)
// ---------------------------------------------------------------------------

inline bool rdna3_wmma_planner_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv("STRATA_RDNA3_WMMA_PLANNER");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// ---------------------------------------------------------------------------
// 2. Architecture Profile & Data Type Definitions
// ---------------------------------------------------------------------------

enum class WmmaGpuVendor : std::uint8_t {
    AmdRdna3 = 0,
    NvidiaAmpere = 1,
};

enum class WmmaDType : std::uint8_t {
    FP16 = 0,
    BF16 = 1,
    INT8 = 2,
    FP8_E4M3 = 3,  // Explicitly rejected (hard invariant: no FP8)
    FP8_E5M2 = 4,  // Explicitly rejected (hard invariant: no FP8)
};

inline constexpr bool wmma_dtype_is_fp8(WmmaDType dtype) noexcept {
    return dtype == WmmaDType::FP8_E4M3 || dtype == WmmaDType::FP8_E5M2;
}

inline constexpr std::uint32_t wmma_dtype_elem_bytes(WmmaDType dtype) noexcept {
    switch (dtype) {
        case WmmaDType::FP16:
        case WmmaDType::BF16:
            return 2U;
        case WmmaDType::INT8:
        case WmmaDType::FP8_E4M3:
        case WmmaDType::FP8_E5M2:
            return 1U;
    }
    return 0U;
}

// Exact 2^-24 constant for gfx11 WMMA zero-cancellation quirk
// (a * b + (-a * b) can yield -2^-24 = -5.9604645e-8f instead of 0.0f).
inline constexpr float kGfx11WmmaZeroCancelUlpEps = 5.9604645e-8f;

struct WmmaArchProfile {
    WmmaGpuVendor vendor = WmmaGpuVendor::AmdRdna3;
    std::uint32_t wave_size = 32U;
    std::uint32_t wmma_m = 16U;
    std::uint32_t wmma_n = 16U;
    std::uint32_t wmma_k = 16U;
    std::uint32_t cus = 60U;
    std::uint32_t lds_bytes_per_wgp = 65536U;
    std::uint32_t lds_banks = 32U;
    std::uint32_t max_vgprs_for_4waves = 128U;
    std::uint32_t max_waves_per_simd = 16U;
    bool fp8_supported = false;
    float wmma_zero_cancel_ulp_eps = kGfx11WmmaZeroCancelUlpEps;

    static constexpr WmmaArchProfile rx7800xt_gfx1101() noexcept {
        WmmaArchProfile p{};
        p.vendor = WmmaGpuVendor::AmdRdna3;
        p.wave_size = 32U;
        p.wmma_m = 16U;
        p.wmma_n = 16U;
        p.wmma_k = 16U;
        p.cus = 60U;
        p.lds_bytes_per_wgp = 65536U;
        p.lds_banks = 32U;
        p.max_vgprs_for_4waves = 128U;
        p.max_waves_per_simd = 16U;
        p.fp8_supported = false;
        p.wmma_zero_cancel_ulp_eps = kGfx11WmmaZeroCancelUlpEps;
        return p;
    }

    static constexpr WmmaArchProfile rtx3060_sm86() noexcept {
        WmmaArchProfile p{};
        p.vendor = WmmaGpuVendor::NvidiaAmpere;
        p.wave_size = 32U;
        p.wmma_m = 16U;
        p.wmma_n = 8U;
        p.wmma_k = 16U;
        p.cus = 28U;
        p.lds_bytes_per_wgp = 102400U;
        p.lds_banks = 32U;
        p.max_vgprs_for_4waves = 128U;
        p.max_waves_per_simd = 12U;
        p.fp8_supported = false;
        p.wmma_zero_cancel_ulp_eps = 0.0f;
        return p;
    }
};

// Numerical helper accounting for gfx11 -2^-24 WMMA zero-cancellation quirk.
inline bool wmma_zero_cancel_equal(float actual,
                                   float expected,
                                   const WmmaArchProfile& arch,
                                   float extra_abs_tol = 0.0f) noexcept {
    if (!std::isfinite(actual) || !std::isfinite(expected) ||
        !std::isfinite(arch.wmma_zero_cancel_ulp_eps) || !std::isfinite(extra_abs_tol)) {
        return false;
    }
    const double tol = static_cast<double>(std::max(0.0f, arch.wmma_zero_cancel_ulp_eps)) +
                       static_cast<double>(std::max(0.0f, extra_abs_tol));
    return std::fabs(static_cast<double>(actual) - static_cast<double>(expected)) <= tol;
}

// ---------------------------------------------------------------------------
// 3. MLxcel-Inspired Row-Count Adaptive Dispatch Planner
// ---------------------------------------------------------------------------

enum class WmmaKernelPath : std::uint8_t {
    Invalid = 0,
    FusedGemvWave32 = 1,  // M < 16: decode / tiny MoE expert
    FusedWmmaWave32 = 2,  // 16 <= M < 128: speculative verify / medium MoE expert
    TiledBlasGemm = 3,    // M >= 128: prefill / large batch
};

enum class WmmaPlanStatus : std::uint8_t {
    Ok = 0,
    RejectedZeroDimension = 1,
    RejectedOverflow = 2,
    RejectedFp8Unsupported = 3,
    RejectedInvalidArch = 4,
    RejectedLdsExceeded = 5,
    RejectedVgprExceeded = 6,
};

struct WmmaDispatchPlan {
    WmmaPlanStatus status = WmmaPlanStatus::Ok;
    WmmaKernelPath path = WmmaKernelPath::Invalid;
    WmmaDType dtype = WmmaDType::FP16;
    std::uint32_t tile_m = 0U;
    std::uint32_t tile_n = 0U;
    std::uint32_t tile_k = 0U;
    std::uint32_t waves_per_wg = 0U;
    std::uint32_t threads_per_wg = 0U;
    std::uint32_t lds_bytes = 0U;
    std::uint32_t estimated_vgprs = 0U;
    std::uint32_t waves_per_simd_occupancy = 0U;
    std::uint32_t grid_x = 0U;
    std::uint32_t grid_y = 0U;
    bool use_lds_xor_swizzle = false;
    float zero_cancel_ulp_eps = 0.0f;

    [[nodiscard]] constexpr bool valid() const noexcept {
        return status == WmmaPlanStatus::Ok && path != WmmaKernelPath::Invalid;
    }
};

namespace wmma_detail {

inline constexpr std::uint64_t kDecodeRowThreshold = 16ULL;
inline constexpr std::uint64_t kVerifyRowThreshold = 128ULL;

inline bool mul_u64_overflow(std::uint64_t a, std::uint64_t b, std::uint64_t* out) noexcept {
    if (a == 0ULL || b == 0ULL) {
        *out = 0ULL;
        return false;
    }
    if (a > (std::numeric_limits<std::uint64_t>::max)() / b) {
        return true;
    }
    *out = a * b;
    return false;
}

inline std::uint64_t sat_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    std::uint64_t out = 0ULL;
    if (mul_u64_overflow(a, b, &out)) {
        return (std::numeric_limits<std::uint64_t>::max)();
    }
    return out;
}

inline std::uint64_t sat_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max_v = (std::numeric_limits<std::uint64_t>::max)();
    return (a > max_v - b) ? max_v : (a + b);
}

inline bool mul_u32_checked(std::uint32_t a, std::uint32_t b, std::uint32_t* out) noexcept {
    const std::uint64_t prod = static_cast<std::uint64_t>(a) * static_cast<std::uint64_t>(b);
    if (prod > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) {
        return false;
    }
    *out = static_cast<std::uint32_t>(prod);
    return true;
}

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) {
        return 0ULL;
    }
    return num / den + ((num % den) != 0ULL ? 1ULL : 0ULL);
}

inline bool ceil_div_u32(std::uint64_t num, std::uint32_t den, std::uint32_t* out) noexcept {
    if (den == 0U) {
        return false;
    }
    const std::uint64_t d = static_cast<std::uint64_t>(den);
    const std::uint64_t q = num / d + ((num % d) != 0ULL ? 1ULL : 0ULL);
    if (q == 0ULL || q > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) {
        return false;
    }
    *out = static_cast<std::uint32_t>(q);
    return true;
}

inline std::uint32_t estimate_wmma_vgprs(WmmaKernelPath path,
                                         std::uint32_t tile_m,
                                         std::uint32_t tile_n,
                                         std::uint32_t waves_per_wg,
                                         const WmmaArchProfile& arch) noexcept {
    if (path == WmmaKernelPath::FusedGemvWave32) {
        // Lightweight Wave32/Warp32 GEMV: 1-2 FP32 accumulators per row + pointer/addressing VGPRs.
        return 32U + 2U * std::min<std::uint32_t>(tile_m, 16U);
    }

    const std::uint64_t wmma_elems =
        static_cast<std::uint64_t>(arch.wmma_m) * static_cast<std::uint64_t>(arch.wmma_n);
    const std::uint64_t tile_elems =
        static_cast<std::uint64_t>(tile_m) * static_cast<std::uint64_t>(tile_n);
    const std::uint64_t elems_per_wave =
        ceil_div_u64(tile_elems, static_cast<std::uint64_t>(waves_per_wg));

    // FP32 accumulator registers per lane = ceil(elems_per_wave / wave_size).
    const std::uint64_t acc_vgprs =
        ceil_div_u64(elems_per_wave, static_cast<std::uint64_t>(arch.wave_size));

    // Fragment A/B staging registers + loop/LDS swizzle address overhead.
    const std::uint64_t wmma_tiles_per_wave =
        std::max<std::uint64_t>(1ULL, ceil_div_u64(elems_per_wave, wmma_elems));
    const std::uint64_t frag_vgprs = (path == WmmaKernelPath::TiledBlasGemm)
                                         ? (16U + std::min<std::uint64_t>(wmma_tiles_per_wave, 8ULL))
                                         : 16U;
    const std::uint64_t overhead_vgprs = 24U;
    const std::uint64_t total = sat_add_u64(sat_add_u64(acc_vgprs, frag_vgprs), overhead_vgprs);
    if (total > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) {
        return (std::numeric_limits<std::uint32_t>::max)();
    }
    return static_cast<std::uint32_t>(total);
}

inline std::uint64_t compute_lds_bytes(WmmaKernelPath path,
                                       std::uint32_t tile_m,
                                       std::uint32_t tile_n,
                                       std::uint32_t tile_k,
                                       std::uint32_t waves_per_wg,
                                       std::uint32_t elem_bytes) noexcept {
    if (path == WmmaKernelPath::FusedGemvWave32) {
        // Shared activation tile (tile_m x tile_k) + per-wave FP32 partial reduction buffer.
        const std::uint64_t act_bytes = sat_mul_u64(
            sat_mul_u64(static_cast<std::uint64_t>(tile_m), static_cast<std::uint64_t>(tile_k)),
            static_cast<std::uint64_t>(elem_bytes));
        const std::uint64_t red_bytes = sat_mul_u64(
            sat_mul_u64(static_cast<std::uint64_t>(waves_per_wg), static_cast<std::uint64_t>(tile_m)),
            4ULL);
        return sat_add_u64(act_bytes, red_bytes);
    }

    // Double-buffered LDS staging for A (tile_m x tile_k) and B (tile_k x tile_n).
    const std::uint64_t a_bytes = sat_mul_u64(
        sat_mul_u64(static_cast<std::uint64_t>(tile_m), static_cast<std::uint64_t>(tile_k)),
        static_cast<std::uint64_t>(elem_bytes));
    const std::uint64_t b_bytes = sat_mul_u64(
        sat_mul_u64(static_cast<std::uint64_t>(tile_k), static_cast<std::uint64_t>(tile_n)),
        static_cast<std::uint64_t>(elem_bytes));
    return sat_mul_u64(2ULL, sat_add_u64(a_bytes, b_bytes));
}

inline std::uint32_t compute_waves_per_simd_occupancy(std::uint32_t estimated_vgprs,
                                                      std::uint32_t lds_bytes,
                                                      std::uint32_t waves_per_wg,
                                                      const WmmaArchProfile& arch) noexcept {
    if (estimated_vgprs == 0U || waves_per_wg == 0U) {
        return 0U;
    }
    // Register budget per SIMD calibrated so max_vgprs_for_4waves yields >= 4 waves/SIMD.
    const std::uint64_t vgpr_budget_per_simd =
        static_cast<std::uint64_t>(arch.max_vgprs_for_4waves) * 4ULL;
    const std::uint32_t waves_by_vgpr = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(arch.max_waves_per_simd,
                                vgpr_budget_per_simd / static_cast<std::uint64_t>(estimated_vgprs)));

    // LDS residency: a WGP/SM hosts 4 SIMDs (RDNA3 WGP = 2 CUs * 2 SIMDs = 4 SIMDs;
    // Ampere SM = 4 warp schedulers).
    constexpr std::uint32_t kSimdsPerWgp = 4U;
    std::uint32_t waves_by_lds = arch.max_waves_per_simd;
    if (lds_bytes > 0U) {
        const std::uint32_t wgs_per_wgp = arch.lds_bytes_per_wgp / lds_bytes;
        const std::uint64_t total_waves_per_wgp =
            static_cast<std::uint64_t>(wgs_per_wgp) * static_cast<std::uint64_t>(waves_per_wg);
        waves_by_lds = static_cast<std::uint32_t>(
            std::min<std::uint64_t>(arch.max_waves_per_simd,
                                    (total_waves_per_wgp + kSimdsPerWgp - 1ULL) / kSimdsPerWgp));
    }

    return std::min(waves_by_vgpr, waves_by_lds);
}

}  // namespace wmma_detail

inline WmmaDispatchPlan plan_wmma_dispatch(std::uint64_t M,
                                           std::uint64_t N,
                                           std::uint64_t K,
                                           const WmmaArchProfile& arch,
                                           WmmaDType dtype) noexcept {
    WmmaDispatchPlan plan{};
    plan.dtype = dtype;
    plan.zero_cancel_ulp_eps = arch.wmma_zero_cancel_ulp_eps;

    // 1. Hard invariant: NEVER allow FP8 (even if caller tampers with arch.fp8_supported).
    if (wmma_dtype_is_fp8(dtype)) {
        plan.status = WmmaPlanStatus::RejectedFp8Unsupported;
        return plan;
    }

    // 2. Validate architecture profile.
    if (arch.wave_size == 0U || arch.wmma_m == 0U || arch.wmma_n == 0U || arch.wmma_k == 0U ||
        arch.cus == 0U || arch.lds_bytes_per_wgp == 0U || arch.lds_banks == 0U ||
        arch.max_vgprs_for_4waves == 0U || arch.max_waves_per_simd == 0U ||
        !std::isfinite(arch.wmma_zero_cancel_ulp_eps) || arch.wmma_zero_cancel_ulp_eps < 0.0f) {
        plan.status = WmmaPlanStatus::RejectedInvalidArch;
        return plan;
    }

    // 3. Validate problem dimensions (zero-dim & overflow safety).
    if (M == 0ULL || N == 0ULL || K == 0ULL) {
        plan.status = WmmaPlanStatus::RejectedZeroDimension;
        return plan;
    }

    std::uint64_t mn_check = 0ULL;
    std::uint64_t nk_check = 0ULL;
    std::uint64_t mk_check = 0ULL;
    if (wmma_detail::mul_u64_overflow(M, N, &mn_check) ||
        wmma_detail::mul_u64_overflow(N, K, &nk_check) ||
        wmma_detail::mul_u64_overflow(M, K, &mk_check)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    const std::uint32_t elem_bytes = wmma_dtype_elem_bytes(dtype);
    if (elem_bytes == 0U) {
        plan.status = WmmaPlanStatus::RejectedInvalidArch;
        return plan;
    }

    // 4. MLxcel-inspired row-count adaptive dispatch path & nominal macro-tile.
    WmmaKernelPath path = WmmaKernelPath::Invalid;
    std::uint32_t tile_m = 0U;
    std::uint32_t tile_n = 0U;
    std::uint32_t tile_k = 0U;
    std::uint32_t waves_per_wg = 4U;
    bool use_swizzle = false;
    bool tile_ok = true;

    if (M < wmma_detail::kDecodeRowThreshold) {
        path = WmmaKernelPath::FusedGemvWave32;
        tile_m = static_cast<std::uint32_t>(M);
        tile_ok = wmma_detail::mul_u32_checked(arch.wmma_n, 4U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
        waves_per_wg = 4U;
        use_swizzle = false;
    } else if (M < wmma_detail::kVerifyRowThreshold) {
        path = WmmaKernelPath::FusedWmmaWave32;
        if (M <= static_cast<std::uint64_t>(arch.wmma_m)) {
            tile_m = arch.wmma_m;
        } else if (M <= static_cast<std::uint64_t>(arch.wmma_m) * 2ULL) {
            tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 2U, &tile_m);
        } else {
            tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 4U, &tile_m);
        }
        tile_ok = tile_ok &&
                  wmma_detail::mul_u32_checked(arch.wmma_n, 4U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
        waves_per_wg = 4U;
        use_swizzle = true;
    } else {
        path = WmmaKernelPath::TiledBlasGemm;
        tile_ok = wmma_detail::mul_u32_checked(arch.wmma_m, 8U, &tile_m) &&
                  wmma_detail::mul_u32_checked(arch.wmma_n, 8U, &tile_n) &&
                  wmma_detail::mul_u32_checked(arch.wmma_k, 2U, &tile_k);
        waves_per_wg = 8U;
        use_swizzle = true;
    }

    std::uint32_t threads_per_wg = 0U;
    if (!tile_ok || tile_m == 0U || tile_n == 0U || tile_k == 0U ||
        !wmma_detail::mul_u32_checked(waves_per_wg, arch.wave_size, &threads_per_wg)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    // 5. VGPR occupancy guard & LDS budget enforcement (with safe tile step-down).
    auto fits_vgpr = [&](std::uint32_t tm, std::uint32_t tn, std::uint32_t w) noexcept {
        return wmma_detail::estimate_wmma_vgprs(path, tm, tn, w, arch) <= arch.max_vgprs_for_4waves;
    };
    auto fits_lds = [&](std::uint32_t tm, std::uint32_t tn, std::uint32_t tk, std::uint32_t w) noexcept {
        return wmma_detail::compute_lds_bytes(path, tm, tn, tk, w, elem_bytes) <=
               static_cast<std::uint64_t>(arch.lds_bytes_per_wgp);
    };

    if (path != WmmaKernelPath::FusedGemvWave32) {
        const std::uint64_t wmma_n_2 = static_cast<std::uint64_t>(arch.wmma_n) * 2ULL;
        const std::uint64_t wmma_m_2 = static_cast<std::uint64_t>(arch.wmma_m) * 2ULL;
        const std::uint64_t wmma_k_2 = static_cast<std::uint64_t>(arch.wmma_k) * 2ULL;
        while ((!fits_vgpr(tile_m, tile_n, waves_per_wg) ||
                !fits_lds(tile_m, tile_n, tile_k, waves_per_wg)) &&
               (tile_n > arch.wmma_n || tile_m > arch.wmma_m || tile_k > arch.wmma_k)) {
            if (tile_n > arch.wmma_n && (static_cast<std::uint64_t>(tile_n) % wmma_n_2 == 0ULL)) {
                tile_n /= 2U;
            } else if (tile_m > arch.wmma_m && (static_cast<std::uint64_t>(tile_m) % wmma_m_2 == 0ULL)) {
                tile_m /= 2U;
            } else if (tile_k > arch.wmma_k && (static_cast<std::uint64_t>(tile_k) % wmma_k_2 == 0ULL)) {
                tile_k /= 2U;
            } else {
                break;
            }
        }
    }

    const std::uint32_t est_vgprs =
        wmma_detail::estimate_wmma_vgprs(path, tile_m, tile_n, waves_per_wg, arch);
    if (est_vgprs > arch.max_vgprs_for_4waves) {
        plan.status = WmmaPlanStatus::RejectedVgprExceeded;
        plan.estimated_vgprs = est_vgprs;
        return plan;
    }

    const std::uint64_t lds_bytes_64 =
        wmma_detail::compute_lds_bytes(path, tile_m, tile_n, tile_k, waves_per_wg, elem_bytes);
    if (lds_bytes_64 > static_cast<std::uint64_t>(arch.lds_bytes_per_wgp)) {
        plan.status = WmmaPlanStatus::RejectedLdsExceeded;
        return plan;
    }
    const std::uint32_t lds_bytes = static_cast<std::uint32_t>(lds_bytes_64);

    // 6. Grid dimensions with 32-bit overflow check.
    std::uint32_t gx = 0U;
    std::uint32_t gy = 0U;
    if (!wmma_detail::ceil_div_u32(N, tile_n, &gx) || !wmma_detail::ceil_div_u32(M, tile_m, &gy)) {
        plan.status = WmmaPlanStatus::RejectedOverflow;
        return plan;
    }

    plan.status = WmmaPlanStatus::Ok;
    plan.path = path;
    plan.tile_m = tile_m;
    plan.tile_n = tile_n;
    plan.tile_k = tile_k;
    plan.waves_per_wg = waves_per_wg;
    plan.threads_per_wg = threads_per_wg;
    plan.lds_bytes = lds_bytes;
    plan.estimated_vgprs = est_vgprs;
    plan.waves_per_simd_occupancy =
        wmma_detail::compute_waves_per_simd_occupancy(est_vgprs, lds_bytes, waves_per_wg, arch);
    plan.grid_x = gx;
    plan.grid_y = gy;
    plan.use_lds_xor_swizzle = use_swizzle;
    return plan;
}

// ---------------------------------------------------------------------------
// 4. Bank-Conflict-Free LDS XOR Swizzle & Verifier
// ---------------------------------------------------------------------------
//
// Both RDNA 3 LDS and Ampere shared memory organize 32 banks of 4-byte words
// (128 bytes per bank cycle). For a 2D tile of shape [rows, stride_elems] with
// `elem_bytes` per element (e.g. 16x16 FP16 -> 32 B/row = 8 banks/row), linear
// indexing causes 4-way bank conflicts on column reads (rows 0, 4, 8, 12 all
// alias bank 0).
//
// XOR-swizzling the 4-byte bank column index within each row by `(group << 1)`
// (where `group = row / rows_per_bank_cycle`) preserves row-major bijectivity
// while mapping both 16-row single-column and 32-lane double-column accesses to
// strictly distinct banks (0 bank conflicts).

inline constexpr bool lds_is_power_of_two(std::uint32_t x) noexcept {
    return x != 0U && (x & (x - 1U)) == 0U;
}

inline std::uint32_t lds_swizzle_offset(std::uint32_t row,
                                        std::uint32_t col,
                                        std::uint32_t stride_elems,
                                        std::uint32_t elem_bytes,
                                        std::uint32_t lds_banks = 32U) noexcept {
    if (stride_elems == 0U || elem_bytes == 0U || lds_banks == 0U) {
        return 0U;
    }

    constexpr std::uint32_t kBankBytes = 4U;
    if (elem_bytes > kBankBytes || (kBankBytes % elem_bytes) != 0U) {
        return row * stride_elems + col;
    }
    const std::uint64_t row_bytes_64 =
        static_cast<std::uint64_t>(stride_elems) * static_cast<std::uint64_t>(elem_bytes);
    if (row_bytes_64 < kBankBytes || (row_bytes_64 % kBankBytes) != 0ULL) {
        return row * stride_elems + col;
    }
    const std::uint64_t banks_per_row_64 = row_bytes_64 / kBankBytes;
    if (banks_per_row_64 > static_cast<std::uint64_t>((std::numeric_limits<std::uint32_t>::max)())) {
        return row * stride_elems + col;
    }

    const std::uint32_t banks_per_row = static_cast<std::uint32_t>(banks_per_row_64);
    if (!lds_is_power_of_two(banks_per_row) || !lds_is_power_of_two(lds_banks)) {
        return row * stride_elems + col;
    }

    // Elements per 4-byte bank word (e.g. 2 for FP16, 4 for INT8, 1 for FP32).
    const std::uint32_t elems_per_bank = kBankBytes / elem_bytes;
    if (col >= stride_elems) {
        return row * stride_elems + col;
    }

    const std::uint32_t bank_col = col / elems_per_bank;
    const std::uint32_t sub_elem = col % elems_per_bank;
    const std::uint32_t rows_per_cycle =
        (banks_per_row < lds_banks) ? (lds_banks / banks_per_row) : 1U;
    const std::uint32_t cycle_group = row / rows_per_cycle;

    // Shift by 1 bit when banks_per_row >= 8 so adjacent bank-columns (e.g. 32-lane
    // double-column loads) remain disjoint across even/odd banks; otherwise XOR directly.
    const std::uint32_t swizzle_mask =
        (banks_per_row >= 8U) ? ((cycle_group << 1U) & (banks_per_row - 1U))
                              : (cycle_group & (banks_per_row - 1U));
    const std::uint32_t swizzled_bank_col = bank_col ^ swizzle_mask;
    const std::uint32_t swizzled_col = swizzled_bank_col * elems_per_bank + sub_elem;

    return row * stride_elems + swizzled_col;
}

// Zero-allocation hardware LDS/SMEM bank-conflict counter for simultaneous lane accesses.
// Multiple lanes reading the exact same 4-byte word broadcast with 0 conflicts;
// k distinct 4-byte words hitting the same bank produce (k - 1) conflict replays.
// Returns the maximum conflict degree across all banks (0 == conflict-free).
inline std::uint32_t count_lds_bank_conflicts(const std::uint32_t* elem_offsets,
                                              std::size_t lane_count,
                                              std::uint32_t elem_bytes,
                                              std::uint32_t lds_banks = 32U) noexcept {
    if (elem_offsets == nullptr || lane_count <= 1U || elem_bytes == 0U || lds_banks == 0U) {
        return 0U;
    }

    constexpr std::uint32_t kBankBytes = 4U;
    std::uint32_t max_conflicts = 0U;

    for (std::size_t i = 0; i < lane_count; ++i) {
        const std::uint64_t word_i =
            (static_cast<std::uint64_t>(elem_offsets[i]) * static_cast<std::uint64_t>(elem_bytes)) /
            kBankBytes;
        const std::uint32_t bank_i = static_cast<std::uint32_t>(word_i % lds_banks);

        // Skip if this exact bank was already counted from an earlier lane.
        bool bank_seen = false;
        for (std::size_t prev = 0; prev < i; ++prev) {
            const std::uint64_t word_p =
                (static_cast<std::uint64_t>(elem_offsets[prev]) *
                 static_cast<std::uint64_t>(elem_bytes)) /
                kBankBytes;
            if (static_cast<std::uint32_t>(word_p % lds_banks) == bank_i) {
                bank_seen = true;
                break;
            }
        }
        if (bank_seen) {
            continue;
        }

        // Count distinct 4-byte words hitting bank_i across lanes [i, lane_count).
        std::uint32_t distinct_words = 0U;
        for (std::size_t j = i; j < lane_count; ++j) {
            const std::uint64_t word_j =
                (static_cast<std::uint64_t>(elem_offsets[j]) *
                 static_cast<std::uint64_t>(elem_bytes)) /
                kBankBytes;
            if (static_cast<std::uint32_t>(word_j % lds_banks) != bank_i) {
                continue;
            }
            bool word_dup = false;
            for (std::size_t k = i; k < j; ++k) {
                const std::uint64_t word_k =
                    (static_cast<std::uint64_t>(elem_offsets[k]) *
                     static_cast<std::uint64_t>(elem_bytes)) /
                    kBankBytes;
                if (word_k == word_j) {
                    word_dup = true;
                    break;
                }
            }
            if (!word_dup) {
                ++distinct_words;
            }
        }

        if (distinct_words > 1U && (distinct_words - 1U) > max_conflicts) {
            max_conflicts = distinct_words - 1U;
        }
    }

    return max_conflicts;
}

inline std::uint32_t count_lds_bank_conflicts(const std::vector<std::uint32_t>& elem_offsets,
                                              std::uint32_t elem_bytes,
                                              std::uint32_t lds_banks = 32U) noexcept {
    return count_lds_bank_conflicts(elem_offsets.data(), elem_offsets.size(), elem_bytes, lds_banks);
}

}  // namespace strata::core
