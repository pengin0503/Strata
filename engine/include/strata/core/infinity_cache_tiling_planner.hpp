#pragma once
// engine/include/strata/core/infinity_cache_tiling_planner.hpp
//
// Pack 21 Lane 4 (Track B1: RDNA 3 Specialized Import #2):
// AMD 64 MiB Infinity Cache (MALL) Residency & Swizzled Workgroup Tiler.
//
// Cherry-picks AMD RDNA 3 (gfx1101 / RX 7800 XT) 64 MiB Infinity Cache (MALL)
// residency planning and persistent GEMM/GEMV 2D workgroup tile-swizzling
// (inspired by hipBLASLt, MLC-LLM, and AMD RDNA 3 ISA optimization guides),
// with a clean fallback profile for NVIDIA RTX 3060 (sm_86, 3 MiB L2).
//
// Design invariants:
//   - C++20 header-only in namespace strata::core (unique symbols, no ODR collisions).
//   - Dynamic env toggle STRATA_INFINITY_CACHE_TILER (default OFF; NEVER static-cached).
//   - Exact bijective 2D workgroup swizzling across arbitrary non-square grids
//     (Grouped-M raster, Grouped-M serpentine, dyadic rectangular Morton/Z-order, RowMajor).
//   - Overflow-safe, zero-dim-safe, NaN/Inf-safe residency & latency modeling.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvInfinityCacheTiler = "STRATA_INFINITY_CACHE_TILER";

// Dynamic env toggle: reads STRATA_INFINITY_CACHE_TILER on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool infinity_cache_tiler_enabled() noexcept {
    return env_flag_enabled(kEnvInfinityCacheTiler);
}

enum class MallGpuArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    Custom = 2,
};

inline constexpr const char* mall_gpu_arch_name(MallGpuArch arch) noexcept {
    switch (arch) {
        case MallGpuArch::Rx7800XtGfx1101:
            return "gfx1101";
        case MallGpuArch::Rtx3060Sm86:
            return "sm_86";
        case MallGpuArch::Custom:
            return "custom";
    }
    return "custom";
}

namespace mall_detail {

inline constexpr std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    if (a > max_v - b) {
        return max_v;
    }
    return a + b;
}

inline constexpr std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) {
        return 0ULL;
    }
    return 1ULL + ((num - 1ULL) / den);
}

inline constexpr std::uint32_t ceil_div_u32(std::uint32_t num, std::uint32_t den) noexcept {
    if (den == 0u || num == 0u) {
        return 0u;
    }
    return 1u + ((num - 1u) / den);
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t bytes, std::uint32_t alignment) noexcept {
    if (bytes == 0ULL || alignment <= 1u) {
        return bytes;
    }
    const std::uint64_t align = static_cast<std::uint64_t>(alignment);
    const std::uint64_t rem = bytes % align;
    if (rem == 0ULL) {
        return bytes;
    }
    const std::uint64_t add = align - rem;
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    if (bytes > max_v - add) {
        return max_v - (max_v % align);
    }
    return bytes + add;
}

inline constexpr std::uint32_t largest_pow2_lt_u32(std::uint32_t v) noexcept {
    // Returns largest power of 2 strictly less than v (for v >= 2).
    if (v <= 1u) {
        return 0u;
    }
    const unsigned bw = static_cast<unsigned>(std::bit_width(v - 1u));
    return 1u << (bw - 1u);
}

inline constexpr std::uint32_t isqrt_u32(std::uint32_t n) noexcept {
    if (n <= 1u) {
        return n;
    }
    const std::uint64_t n64 = static_cast<std::uint64_t>(n);
    std::uint64_t x = n64;
    std::uint64_t y = (x + 1ULL) >> 1u;
    while (y < x) {
        x = y;
        y = (x + n64 / x) >> 1u;
    }
    return static_cast<std::uint32_t>(x);
}

inline constexpr bool is_finite_double(double v) noexcept {
    const double inf = std::numeric_limits<double>::infinity();
    return v < inf && v > -inf;
}

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    if (!std::isfinite(v) || v < 0.0) {
        return fallback;
    }
    return v;
}

inline double clamp_unit(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, 1.0);
}

}  // namespace mall_detail

// Hardware cache & memory hierarchy profile for Infinity Cache (MALL) or L2 fallback.
struct MallCacheProfile {
    MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101;
    const char* arch_name = "gfx1101";
    std::uint64_t l2_capacity_bytes = 64ULL << 20;      // 64 MiB MALL
    std::uint64_t safe_pin_budget_bytes = 52ULL << 20;  // 52 MiB safe pin budget (~81.25%)
    std::uint32_t cache_line_bytes = 128u;
    std::uint32_t compute_units = 60u;
    std::uint32_t default_swizzle_group_m = 8u;
    double vram_bandwidth_gbps = 624.0;
    double mall_bandwidth_gbps = 2700.0;
    double vram_to_mall_latency_ratio = 1.6;
    double pcie_to_mall_latency_ratio = 7.3;
    double pcie_to_vram_latency_ratio = 4.6;

    // AMD Radeon RX 7800 XT (Navi 32 / gfx1101): 64 MiB Infinity Cache (MALL), 60 CUs.
    static constexpr MallCacheProfile rx7800xt_mall_64mb() noexcept {
        MallCacheProfile p{};
        p.arch = MallGpuArch::Rx7800XtGfx1101;
        p.arch_name = "gfx1101";
        p.l2_capacity_bytes = 64ULL << 20;      // 64 MiB (67,108,864 B)
        p.safe_pin_budget_bytes = 52ULL << 20;  // 52 MiB (54,525,952 B)
        p.cache_line_bytes = 128u;
        p.compute_units = 60u;
        p.default_swizzle_group_m = 8u;
        p.vram_bandwidth_gbps = 624.0;
        p.mall_bandwidth_gbps = 2700.0;
        p.vram_to_mall_latency_ratio = 1.6;
        p.pcie_to_mall_latency_ratio = 7.3;
        p.pcie_to_vram_latency_ratio = 4.6;
        return p;
    }

    // NVIDIA GeForce RTX 3060 (GA106 / sm_86): 3 MiB L2 cache, 28 SMs.
    static constexpr MallCacheProfile rtx3060_l2_3mb() noexcept {
        MallCacheProfile p{};
        p.arch = MallGpuArch::Rtx3060Sm86;
        p.arch_name = "sm_86";
        p.l2_capacity_bytes = 3ULL << 20;  // 3 MiB (3,145,728 B)
        // 2.4 MiB = 80% of 3 MiB (2,516,582 B)
        p.safe_pin_budget_bytes = ((3ULL << 20) * 4ULL) / 5ULL;
        p.cache_line_bytes = 128u;
        p.compute_units = 28u;
        p.default_swizzle_group_m = 4u;
        p.vram_bandwidth_gbps = 360.0;
        p.mall_bandwidth_gbps = 1400.0;
        p.vram_to_mall_latency_ratio = 1.8;
        p.pcie_to_mall_latency_ratio = 8.0;
        p.pcie_to_vram_latency_ratio = 4.4;
        return p;
    }

    static constexpr MallCacheProfile for_arch(MallGpuArch arch) noexcept {
        switch (arch) {
            case MallGpuArch::Rx7800XtGfx1101:
                return rx7800xt_mall_64mb();
            case MallGpuArch::Rtx3060Sm86:
                return rtx3060_l2_3mb();
            case MallGpuArch::Custom:
                return rx7800xt_mall_64mb();
        }
        return rx7800xt_mall_64mb();
    }

    constexpr bool is_valid() const noexcept {
        if (l2_capacity_bytes == 0ULL || safe_pin_budget_bytes == 0ULL) {
            return false;
        }
        if (safe_pin_budget_bytes > l2_capacity_bytes) {
            return false;
        }
        if (cache_line_bytes == 0u) {
            return false;
        }
        if (!mall_detail::is_finite_double(vram_bandwidth_gbps) || !(vram_bandwidth_gbps > 0.0) ||
            !mall_detail::is_finite_double(mall_bandwidth_gbps) || !(mall_bandwidth_gbps > 0.0)) {
            return false;
        }
        if (!mall_detail::is_finite_double(vram_to_mall_latency_ratio) ||
            !(vram_to_mall_latency_ratio >= 1.0) ||
            !mall_detail::is_finite_double(pcie_to_mall_latency_ratio) ||
            !(pcie_to_mall_latency_ratio >= 1.0) ||
            !mall_detail::is_finite_double(pcie_to_vram_latency_ratio) ||
            !(pcie_to_vram_latency_ratio >= 1.0)) {
            return false;
        }
        return true;
    }

    constexpr std::uint64_t align_to_cache_line(std::uint64_t bytes) const noexcept {
        return mall_detail::align_up_u64(bytes, cache_line_bytes);
    }
};

// 2D workgroup tile swizzling modes for persistent GEMM/GEMV scheduling.
enum class TileSwizzleMode : std::uint8_t {
    GroupedMRaster = 0,      // hipBLASLt / Triton grouped-M column sweep (default)
    GroupedMSerpentine = 1,  // Grouped-M with alternating N direction across groups
    MortonZOrder = 2,        // Bijective dyadic rectangular Morton / Z-order curve
    RowMajor = 3,            // Unswizzled baseline row-major raster
};

struct WorkgroupTileCoord {
    std::uint32_t tile_m = 0u;
    std::uint32_t tile_n = 0u;
    bool valid = false;

    constexpr bool operator==(const WorkgroupTileCoord&) const noexcept = default;
};

namespace mall_detail {

// Bijective dyadic rectangular Morton / Z-order decoder.
// Matches classical bit-interleaved Z-order on square power-of-two grids, and
// preserves 2D spatial locality with an exact O(log(max(grid_m, grid_n))) bijection
// on arbitrary non-square, non-power-of-two grids.
inline constexpr WorkgroupTileCoord decode_rectangular_morton(std::uint64_t linear_id,
                                                              std::uint32_t grid_m,
                                                              std::uint32_t grid_n) noexcept {
    std::uint32_t m0 = 0u;
    std::uint32_t n0 = 0u;
    std::uint32_t h = grid_m;
    std::uint32_t w = grid_n;
    std::uint64_t idx = linear_id;

    while (h > 1u || w > 1u) {
        const bool split_h = (h > 1u) && (w == 1u || (static_cast<std::uint64_t>(h) * 2ULL > w));
        const bool split_w = (w > 1u) && (h == 1u || (static_cast<std::uint64_t>(w) * 2ULL > h));

        const std::uint32_t h_top = split_h ? largest_pow2_lt_u32(h) : h;
        const std::uint32_t h_bot = h - h_top;
        const std::uint32_t w_left = split_w ? largest_pow2_lt_u32(w) : w;
        const std::uint32_t w_right = w - w_left;

        const std::uint64_t q0 = static_cast<std::uint64_t>(h_top) * static_cast<std::uint64_t>(w_left);
        const std::uint64_t q1 = static_cast<std::uint64_t>(h_top) * static_cast<std::uint64_t>(w_right);
        const std::uint64_t q2 = static_cast<std::uint64_t>(h_bot) * static_cast<std::uint64_t>(w_left);

        if (idx < q0) {
            h = h_top;
            w = w_left;
        } else if (idx < q0 + q1) {
            idx -= q0;
            n0 += w_left;
            h = h_top;
            w = w_right;
        } else if (idx < q0 + q1 + q2) {
            idx -= (q0 + q1);
            m0 += h_top;
            h = h_bot;
            w = w_left;
        } else {
            idx -= (q0 + q1 + q2);
            m0 += h_top;
            n0 += w_left;
            h = h_bot;
            w = w_right;
        }
    }

    return WorkgroupTileCoord{m0, n0, true};
}

}  // namespace mall_detail

// Maps a linear workgroup ID in [0, grid_m * grid_n) to an L2/MALL-locality-preserving
// 2D tile coordinate (tile_m, tile_n).
// Returns {0, 0, false} if grid_m == 0, grid_n == 0, or linear_wg_id >= grid_m * grid_n.
inline constexpr WorkgroupTileCoord swizzle_workgroup_tile(
    std::uint64_t linear_wg_id,
    std::uint32_t grid_m,
    std::uint32_t grid_n,
    std::uint32_t group_m,
    TileSwizzleMode mode = TileSwizzleMode::GroupedMRaster) noexcept {
    if (grid_m == 0u || grid_n == 0u) {
        return WorkgroupTileCoord{0u, 0u, false};
    }
    const std::uint64_t total_tiles =
        static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    if (linear_wg_id >= total_tiles) {
        return WorkgroupTileCoord{0u, 0u, false};
    }

    if (mode == TileSwizzleMode::RowMajor) {
        const std::uint32_t tm = static_cast<std::uint32_t>(linear_wg_id / grid_n);
        const std::uint32_t tn = static_cast<std::uint32_t>(linear_wg_id % grid_n);
        return WorkgroupTileCoord{tm, tn, true};
    }

    if (mode == TileSwizzleMode::MortonZOrder) {
        return mall_detail::decode_rectangular_morton(linear_wg_id, grid_m, grid_n);
    }

    // Grouped-M Raster or Grouped-M Serpentine (hipBLASLt / MLC-LLM style).
    const std::uint32_t eff_group = (group_m == 0u) ? 1u : std::min(group_m, grid_m);
    const std::uint64_t num_wg_in_group =
        static_cast<std::uint64_t>(eff_group) * static_cast<std::uint64_t>(grid_n);

    const std::uint64_t group_id = linear_wg_id / num_wg_in_group;
    const std::uint32_t first_m = static_cast<std::uint32_t>(group_id * eff_group);
    const std::uint32_t group_size_m = std::min<std::uint32_t>(grid_m - first_m, eff_group);
    const std::uint64_t in_group_id = linear_wg_id % num_wg_in_group;

    const std::uint32_t tile_m = first_m + static_cast<std::uint32_t>(in_group_id % group_size_m);
    std::uint32_t tile_n = static_cast<std::uint32_t>(in_group_id / group_size_m);

    if (mode == TileSwizzleMode::GroupedMSerpentine && (group_id & 1ULL) != 0ULL) {
        tile_n = (grid_n - 1u) - tile_n;
    }

    return WorkgroupTileCoord{tile_m, tile_n, true};
}

// L2 / MALL spatial locality telemetry for comparing swizzle orders over a grid.
struct TileLocalityMetrics {
    bool valid = false;
    std::uint64_t total_tiles = 0ULL;
    double mean_manhattan_step = 0.0;
    double mean_unique_m_in_window = 0.0;
    double mean_unique_n_in_window = 0.0;
    double mean_unique_ab_tiles_in_window = 0.0;  // unique_m + unique_n (lower = better L2 locality)
    double estimated_ab_reuse_factor = 1.0;       // (2 * window) / (unique_m + unique_n)
};

// Evaluates L2/MALL locality over all tiles in (grid_m, grid_n) for a sliding concurrency
// window (e.g., concurrent workgroups active on CUs/SMs).
inline TileLocalityMetrics measure_tile_locality(std::uint32_t grid_m,
                                                 std::uint32_t grid_n,
                                                 std::uint32_t group_m,
                                                 TileSwizzleMode mode,
                                                 std::uint32_t window_size = 16u) {
    TileLocalityMetrics m{};
    if (grid_m == 0u || grid_n == 0u) {
        return m;
    }
    const std::uint64_t total =
        static_cast<std::uint64_t>(grid_m) * static_cast<std::uint64_t>(grid_n);
    m.valid = true;
    m.total_tiles = total;

    const std::uint32_t eff_window =
        static_cast<std::uint32_t>(std::min<std::uint64_t>(std::max(1u, window_size), total));

    std::vector<WorkgroupTileCoord> coords;
    coords.reserve(static_cast<std::size_t>(total));
    for (std::uint64_t i = 0ULL; i < total; ++i) {
        coords.push_back(swizzle_workgroup_tile(i, grid_m, grid_n, group_m, mode));
    }

    if (total > 1ULL) {
        double step_sum = 0.0;
        for (std::uint64_t i = 1ULL; i < total; ++i) {
            const auto& prev = coords[static_cast<std::size_t>(i - 1ULL)];
            const auto& curr = coords[static_cast<std::size_t>(i)];
            const std::uint64_t dm = (curr.tile_m >= prev.tile_m)
                                         ? static_cast<std::uint64_t>(curr.tile_m - prev.tile_m)
                                         : static_cast<std::uint64_t>(prev.tile_m - curr.tile_m);
            const std::uint64_t dn = (curr.tile_n >= prev.tile_n)
                                         ? static_cast<std::uint64_t>(curr.tile_n - prev.tile_n)
                                         : static_cast<std::uint64_t>(prev.tile_n - curr.tile_n);
            step_sum += static_cast<double>(dm + dn);
        }
        m.mean_manhattan_step = step_sum / static_cast<double>(total - 1ULL);
    }

    std::vector<std::uint32_t> m_seen(grid_m, 0u);
    std::vector<std::uint32_t> n_seen(grid_n, 0u);
    std::uint32_t stamp = 0u;
    const std::uint64_t num_windows = total - eff_window + 1ULL;
    double sum_unique_m = 0.0;
    double sum_unique_n = 0.0;

    for (std::uint64_t start = 0ULL; start < num_windows; ++start) {
        ++stamp;
        if (stamp == 0u) {
            std::fill(m_seen.begin(), m_seen.end(), 0u);
            std::fill(n_seen.begin(), n_seen.end(), 0u);
            stamp = 1u;
        }
        std::uint32_t um = 0u;
        std::uint32_t un = 0u;
        for (std::uint32_t k = 0u; k < eff_window; ++k) {
            const auto& c = coords[static_cast<std::size_t>(start + k)];
            if (m_seen[c.tile_m] != stamp) {
                m_seen[c.tile_m] = stamp;
                ++um;
            }
            if (n_seen[c.tile_n] != stamp) {
                n_seen[c.tile_n] = stamp;
                ++un;
            }
        }
        sum_unique_m += static_cast<double>(um);
        sum_unique_n += static_cast<double>(un);
    }

    m.mean_unique_m_in_window = sum_unique_m / static_cast<double>(num_windows);
    m.mean_unique_n_in_window = sum_unique_n / static_cast<double>(num_windows);
    m.mean_unique_ab_tiles_in_window = m.mean_unique_m_in_window + m.mean_unique_n_in_window;
    if (m.mean_unique_ab_tiles_in_window > 0.0) {
        m.estimated_ab_reuse_factor =
            (2.0 * static_cast<double>(eff_window)) / m.mean_unique_ab_tiles_in_window;
    }
    return m;
}

// Memory hierarchy residency tier for a layer / MoE expert working set.
enum class MallResidencyTier : std::uint8_t {
    FullyMallResident = 0,    // Fits within safe_pin_budget_bytes (no slicing needed)
    SoftMallPressure = 1,     // Fits raw l2_capacity_bytes, exceeds safe_pin_budget -> sliced
    SlicedVramStreaming = 2,  // Exceeds l2_capacity_bytes -> sliced into MALL-fitting micro-tiles
    PcieSpillPenalty = 3,     // Includes PCIe-resident spill incurring 7.3x MALL latency penalty
    InvalidInput = 4,         // Zero working set or invalid profile
};

struct MallResidencyPlan {
    MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101;
    MallResidencyTier tier = MallResidencyTier::InvalidInput;
    bool fits_safe_pin_budget = false;
    bool fits_raw_l2_capacity = false;
    bool requires_slicing = false;

    std::uint64_t aligned_weight_bytes = 0ULL;
    std::uint64_t aligned_kv_slice_bytes = 0ULL;
    std::uint64_t aligned_activation_bytes = 0ULL;
    std::uint64_t total_working_set_bytes = 0ULL;
    std::uint64_t safe_pin_budget_bytes = 0ULL;
    std::uint64_t slice_working_set_bytes = 0ULL;
    std::uint64_t pcie_spill_bytes = 0ULL;

    std::uint32_t k_split = 1u;
    std::uint32_t n_chunk = 1u;
    std::uint32_t recommended_group_m = 1u;

    double mall_utilization_ratio = 0.0;
    double estimated_mall_hit_rate = 0.0;
    double estimated_bw_amplification = 1.0;
    double effective_latency_multiplier = 1.0;  // 1.0 = pure MALL hit, 1.6 = VRAM, 7.3 = PCIe
    double pcie_penalty_factor = 1.0;           // Relative slowdown introduced by PCIe spill
};

// Computes effective memory latency multiplier relative to a pure MALL/L2 hit (1.0x).
// NaN, Inf, and negative inputs are sanitized safely; weights are normalized to sum to 1.0.
inline double estimate_memory_latency_multiplier(double mall_hit_rate,
                                                 double vram_hit_rate,
                                                 double pcie_spill_rate,
                                                 const MallCacheProfile& profile) noexcept {
    if (!profile.is_valid()) {
        return 1.0;
    }
    const double pm = mall_detail::sanitize_nonneg(mall_hit_rate, 0.0);
    const double pv = mall_detail::sanitize_nonneg(vram_hit_rate, 0.0);
    const double pp = mall_detail::sanitize_nonneg(pcie_spill_rate, 0.0);
    const double sum = pm + pv + pp;
    if (!(sum > 0.0) || !std::isfinite(sum)) {
        return profile.vram_to_mall_latency_ratio;
    }
    const double wm = pm / sum;
    const double wv = pv / sum;
    const double wp = pp / sum;
    return (wm * 1.0) + (wv * profile.vram_to_mall_latency_ratio) +
           (wp * profile.pcie_to_mall_latency_ratio);
}

// Plans MALL/L2 residency, optimal k_split / n_chunk micro-tiling, effective bandwidth
// amplification, hit rate, and PCIe spill latency impact for a layer or expert working set.
inline MallResidencyPlan plan_mall_residency(std::uint64_t weight_bytes,
                                             std::uint64_t kv_slice_bytes,
                                             std::uint64_t activation_bytes,
                                             const MallCacheProfile& profile,
                                             std::uint64_t pcie_spill_bytes = 0ULL) noexcept {
    MallResidencyPlan plan{};
    plan.arch = profile.arch;
    plan.safe_pin_budget_bytes = profile.safe_pin_budget_bytes;

    if (!profile.is_valid()) {
        plan.tier = MallResidencyTier::InvalidInput;
        return plan;
    }

    plan.aligned_weight_bytes = profile.align_to_cache_line(weight_bytes);
    plan.aligned_kv_slice_bytes = profile.align_to_cache_line(kv_slice_bytes);
    plan.aligned_activation_bytes = profile.align_to_cache_line(activation_bytes);
    plan.total_working_set_bytes = mall_detail::saturating_add_u64(
        mall_detail::saturating_add_u64(plan.aligned_weight_bytes, plan.aligned_kv_slice_bytes),
        plan.aligned_activation_bytes);
    plan.pcie_spill_bytes = std::min(profile.align_to_cache_line(pcie_spill_bytes),
                                     plan.total_working_set_bytes);

    if (plan.total_working_set_bytes == 0ULL) {
        plan.tier = MallResidencyTier::InvalidInput;
        return plan;
    }

    plan.fits_safe_pin_budget = (plan.total_working_set_bytes <= profile.safe_pin_budget_bytes);
    plan.fits_raw_l2_capacity = (plan.total_working_set_bytes <= profile.l2_capacity_bytes);
    plan.requires_slicing = !plan.fits_safe_pin_budget;

    if (plan.fits_safe_pin_budget) {
        plan.k_split = 1u;
        plan.n_chunk = 1u;
        plan.slice_working_set_bytes = plan.total_working_set_bytes;
        plan.recommended_group_m = profile.default_swizzle_group_m;
    } else {
        const std::uint64_t raw_slices =
            mall_detail::ceil_div_u64(plan.total_working_set_bytes, profile.safe_pin_budget_bytes);
        const std::uint32_t clamped_slices = static_cast<std::uint32_t>(
            std::clamp<std::uint64_t>(raw_slices, 2ULL, 4096ULL));

        if (clamped_slices <= 4u) {
            // Prefer N-chunking first to avoid Split-K inter-workgroup reduction overhead.
            plan.n_chunk = clamped_slices;
            plan.k_split = 1u;
        } else if (plan.aligned_kv_slice_bytes >= plan.aligned_weight_bytes) {
            // KV-dominated working sets split cleanly along N/head chunks with minimal K-split.
            const std::uint32_t k = std::max(1u, mall_detail::isqrt_u32(clamped_slices) / 2u);
            plan.k_split = k;
            plan.n_chunk = mall_detail::ceil_div_u32(clamped_slices, k);
        } else {
            // Weight-dominated oversized working sets use balanced 2D (k_split x n_chunk) tiling.
            const std::uint32_t k = std::max(2u, mall_detail::isqrt_u32(clamped_slices));
            plan.k_split = k;
            plan.n_chunk = mall_detail::ceil_div_u32(clamped_slices, k);
        }

        const std::uint64_t total_slices =
            static_cast<std::uint64_t>(plan.k_split) * static_cast<std::uint64_t>(plan.n_chunk);
        plan.slice_working_set_bytes =
            mall_detail::ceil_div_u64(plan.total_working_set_bytes, total_slices);

        // Tighter swizzle group when sliced so active workgroups stay within the micro-tile footprint.
        plan.recommended_group_m =
            std::max(2u, profile.default_swizzle_group_m / ((plan.k_split > 1u) ? 2u : 1u));
    }

    plan.mall_utilization_ratio = static_cast<double>(plan.slice_working_set_bytes) /
                                  static_cast<double>(profile.safe_pin_budget_bytes);

    // Estimate MALL/L2 hit rate for the GPU-resident portion.
    const double pcie_fraction =
        mall_detail::clamp_unit(static_cast<double>(plan.pcie_spill_bytes) /
                                static_cast<double>(plan.total_working_set_bytes));
    const double gpu_fraction = 1.0 - pcie_fraction;

    double base_hit_rate = 0.0;
    if (plan.fits_safe_pin_budget) {
        // Comfortably pinned inside safe_pin_budget: high reuse with mild capacity pressure drop.
        const double util = mall_detail::clamp_unit(plan.mall_utilization_ratio);
        base_hit_rate = 0.96 - (0.11 * util);
    } else {
        // Sliced micro-tiles fit in MALL, with cold-fill + Split-K reduction overhead.
        const double total_slices =
            static_cast<double>(static_cast<std::uint64_t>(plan.k_split) *
                                static_cast<std::uint64_t>(plan.n_chunk));
        const double slice_penalty = 0.045 * std::log2(std::max(1.0, total_slices));
        const double small_cache_penalty =
            (profile.l2_capacity_bytes < (16ULL << 20)) ? 0.08 : 0.0;
        base_hit_rate = std::clamp(0.80 - slice_penalty - small_cache_penalty, 0.30, 0.80);
    }

    plan.estimated_mall_hit_rate = mall_detail::clamp_unit(base_hit_rate * gpu_fraction);
    const double vram_miss_fraction =
        mall_detail::clamp_unit(gpu_fraction - plan.estimated_mall_hit_rate);

    // Effective latency multiplier relative to pure MALL hit (1.0x).
    plan.effective_latency_multiplier = estimate_memory_latency_multiplier(
        plan.estimated_mall_hit_rate, vram_miss_fraction, pcie_fraction, profile);

    const double no_pcie_latency = estimate_memory_latency_multiplier(
        base_hit_rate, 1.0 - base_hit_rate, 0.0, profile);
    plan.pcie_penalty_factor =
        (no_pcie_latency > 0.0) ? (plan.effective_latency_multiplier / no_pcie_latency) : 1.0;

    // Effective bandwidth amplification relative to unswizzled VRAM streaming (1.0x).
    // Uses harmonic service-time model across MALL, VRAM, and PCIe tiers.
    const double bw_ratio = profile.mall_bandwidth_gbps / profile.vram_bandwidth_gbps;
    const double rel_service_time =
        (plan.estimated_mall_hit_rate / bw_ratio) + (vram_miss_fraction * 1.0) +
        (pcie_fraction * profile.pcie_to_vram_latency_ratio);
    plan.estimated_bw_amplification =
        (rel_service_time > 0.0 && std::isfinite(rel_service_time)) ? (1.0 / rel_service_time)
                                                                    : 1.0;

    if (plan.pcie_spill_bytes > 0ULL) {
        plan.tier = MallResidencyTier::PcieSpillPenalty;
    } else if (plan.fits_safe_pin_budget) {
        plan.tier = MallResidencyTier::FullyMallResident;
    } else if (plan.fits_raw_l2_capacity) {
        plan.tier = MallResidencyTier::SoftMallPressure;
    } else {
        plan.tier = MallResidencyTier::SlicedVramStreaming;
    }

    return plan;
}

inline MallResidencyPlan plan_mall_residency(std::uint64_t weight_bytes,
                                             std::uint64_t kv_slice_bytes,
                                             std::uint64_t activation_bytes,
                                             MallGpuArch arch = MallGpuArch::Rx7800XtGfx1101,
                                             std::uint64_t pcie_spill_bytes = 0ULL) noexcept {
    return plan_mall_residency(weight_bytes,
                               kv_slice_bytes,
                               activation_bytes,
                               MallCacheProfile::for_arch(arch),
                               pcie_spill_bytes);
}

// High-level planner wrapper tying together profile, env toggle, residency, and tile swizzle.
class InfinityCacheTilingPlanner {
public:
    explicit constexpr InfinityCacheTilingPlanner(
        MallCacheProfile profile = MallCacheProfile::rx7800xt_mall_64mb()) noexcept
        : profile_(profile) {}

    static constexpr InfinityCacheTilingPlanner for_arch(MallGpuArch arch) noexcept {
        return InfinityCacheTilingPlanner(MallCacheProfile::for_arch(arch));
    }

    constexpr const MallCacheProfile& profile() const noexcept { return profile_; }

    // Dispatches to swizzled order when STRATA_INFINITY_CACHE_TILER=1, or RowMajor fallback when OFF.
    WorkgroupTileCoord map_workgroup(std::uint64_t linear_wg_id,
                                     std::uint32_t grid_m,
                                     std::uint32_t grid_n,
                                     std::uint32_t group_m = 0u,
                                     TileSwizzleMode active_mode =
                                         TileSwizzleMode::GroupedMRaster) const noexcept {
        const std::uint32_t eff_group =
            (group_m == 0u) ? profile_.default_swizzle_group_m : group_m;
        const TileSwizzleMode mode =
            infinity_cache_tiler_enabled() ? active_mode : TileSwizzleMode::RowMajor;
        return swizzle_workgroup_tile(linear_wg_id, grid_m, grid_n, eff_group, mode);
    }

    MallResidencyPlan plan_residency(std::uint64_t weight_bytes,
                                     std::uint64_t kv_slice_bytes,
                                     std::uint64_t activation_bytes,
                                     std::uint64_t pcie_spill_bytes = 0ULL) const noexcept {
        return plan_mall_residency(
            weight_bytes, kv_slice_bytes, activation_bytes, profile_, pcie_spill_bytes);
    }

private:
    MallCacheProfile profile_;
};

}  // namespace strata::core
