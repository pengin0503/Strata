// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/hetero_zerobubble_balancer.hpp
//
// Pack 21 Lane 10 (Track B2 — Novel Original Technique #4):
// Hetero-ZeroBubble: Dual-Vendor RX 7800 XT + RTX 3060 + Zen 5 Asynchronous
// Overlap & Bandwidth Auto-Balancer.
//
// Synthesizes ideas from SGLang Overlap Scheduling, Flash-SplitKV wave-aware
// partitioning, and CacheBlend heterogeneous execution for dual-vendor local
// inference rigs:
//   - PrimaryAmdGpu     : AMD RX 7800 XT (gfx1101, 624 GB/s GDDR6, 16 GiB)
//   - SecondaryNvidiaGpu: Optional NVIDIA RTX 3060 (sm_86, 360 GB/s, 12 GiB)
//   - HostZen5Cpu       : Ryzen 7 9700X (Zen 5 AVX-512, ~75 GB/s DDR5)
//
// Key mechanisms:
//   1. Dynamic runtime env toggle `hetero_zerobubble_enabled()` reading
//      `STRATA_HETERO_ZEROBUBBLE` on every call (never static-cached; default OFF).
//   2. Closed-form straggler-free minimax work partitioning:
//      `plan_hetero_step(total_work_units, pcie_transfer_bytes_per_unit)` solves
//      over all valid active tier subsets for `(w_amd, w_nvidia, w_cpu)` that
//      minimizes `max(T_amd(w_amd), T_nvidia_with_pcie(w_nvidia), T_cpu(w_cpu))`,
//      hiding secondary GPU PCIe round-trip + compute inside RX 7800 XT's
//      execution window (`exposed_straggler_us -> 0`) while automatically
//      rejecting counterproductive tiny-batch offloads.
//   3. Live EMA bandwidth & thermal throttle feedback (`record_step_telemetry`):
//      updates effective GB/s per tier from measured step times and thermal
//      signals, smoothly shifting load away from throttled or congested devices.
//   4. Single-GPU graceful collapse: when SecondaryNvidiaGpu.present == false,
//      routes 0 units to NVIDIA and balances cleanly between RX 7800 XT and
//      Zen 5 (or 100% RX 7800 XT when CPU offload does not improve makespan).
//   5. Strict NaN/Inf/zero-work/zero-bw/thermal-throttle safety.
//
// Self-contained C++20 header-only in namespace strata::core.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::core {

inline constexpr double kHeteroDefaultComputeBytesPerUnit = 262144.0;  // 256 KiB per work unit
inline constexpr double kHeteroMinEffectiveBwGbs = 1.0;
inline constexpr double kHeteroDefaultEmaAlpha = 0.35;

namespace hetero_zerobubble_detail {

inline const char* hetero_zb_getenv(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* val = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return val;
}

inline bool hetero_zb_env_truthy(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    auto is_ws = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    const char* p = v;
    while (*p != '\0' && is_ws(static_cast<unsigned char>(*p))) {
        ++p;
    }
    char buf[8]{};
    std::size_t n = 0u;
    while (*p != '\0' && !is_ws(static_cast<unsigned char>(*p))) {
        if (n >= 7u) {
            return false;
        }
        const auto c = static_cast<unsigned char>(*p);
        buf[n++] = (c >= 'A' && c <= 'Z')
                       ? static_cast<char>(c - 'A' + 'a')
                       : static_cast<char>(c);
        ++p;
    }
    while (*p != '\0' && is_ws(static_cast<unsigned char>(*p))) {
        ++p;
    }
    if (*p != '\0') {
        return false;
    }
    buf[n] = '\0';
    return (n == 1u && buf[0] == '1') ||
           (n == 2u && buf[0] == 'o' && buf[1] == 'n') ||
           (n == 3u && buf[0] == 'y' && buf[1] == 'e' && buf[2] == 's') ||
           (n == 4u && buf[0] == 't' && buf[1] == 'r' && buf[2] == 'u' && buf[3] == 'e');
}

inline bool is_finite_positive(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

inline bool is_finite_nonneg(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return v < 0.0 ? 0.0 : v;
}

}  // namespace hetero_zerobubble_detail

/// Dynamic runtime env toggle for Hetero-ZeroBubble balancer.
/// Reads STRATA_HETERO_ZEROBUBBLE on every call (never static-cached; default OFF).
inline bool hetero_zerobubble_enabled() noexcept {
    return hetero_zerobubble_detail::hetero_zb_env_truthy(
        hetero_zerobubble_detail::hetero_zb_getenv("STRATA_HETERO_ZEROBUBBLE"));
}

/// Compute tier identifiers modeled by HeteroZeroBubbleBalancer.
enum class HeteroDeviceTier : std::uint8_t {
    PrimaryAmdGpu = 0,
    SecondaryNvidiaGpu = 1,
    HostZen5Cpu = 2,
};

inline constexpr std::size_t kHeteroNumTiers = 3u;

inline constexpr const char* hetero_device_tier_name(HeteroDeviceTier tier) noexcept {
    switch (tier) {
        case HeteroDeviceTier::PrimaryAmdGpu:
            return "PrimaryAmdGpu";
        case HeteroDeviceTier::SecondaryNvidiaGpu:
            return "SecondaryNvidiaGpu";
        case HeteroDeviceTier::HostZen5Cpu:
            return "HostZen5Cpu";
    }
    return "Unknown";
}

/// Static hardware capability specification for a single compute tier.
struct HeteroDeviceSpec {
    HeteroDeviceTier tier = HeteroDeviceTier::PrimaryAmdGpu;
    const char* name = "unknown";
    const char* arch = "generic";
    bool present = true;

    double peak_bw_gbs = 0.0;                 // Memory bandwidth (GB/s)
    double pcie_bw_gbs = 0.0;                 // PCIe link effective BW (GB/s); 0 if not PCIe-offloaded
    double launch_overhead_us = 0.0;          // Kernel/thread dispatch overhead (us)
    double pcie_roundtrip_latency_us = 0.0;   // Fixed H2D+D2H sync/DMA latency (us)
    double throttle_temp_c = 85.0;            // Temperature threshold for thermal derating (C)
    std::uint64_t vram_or_ram_bytes = 0u;     // Capacity reference (bytes)
    std::uint64_t max_work_units = std::numeric_limits<std::uint64_t>::max();

    static constexpr HeteroDeviceSpec rx7800xt_gfx1101() noexcept {
        return HeteroDeviceSpec{
            HeteroDeviceTier::PrimaryAmdGpu,
            "AMD Radeon RX 7800 XT",
            "gfx1101",
            true,
            624.0,                              // 624 GB/s GDDR6
            0.0,                                // Primary local execution (no offload PCIe)
            12.0,                               // ~12 us ROCm/HIP dispatch overhead
            0.0,
            85.0,                               // Hot-spot / edge derating threshold
            16ULL * 1024ULL * 1024ULL * 1024ULL,
            std::numeric_limits<std::uint64_t>::max(),
        };
    }

    static constexpr HeteroDeviceSpec rtx3060_sm86(bool is_present = true) noexcept {
        return HeteroDeviceSpec{
            HeteroDeviceTier::SecondaryNvidiaGpu,
            "NVIDIA GeForce RTX 3060",
            "sm_86",
            is_present,
            360.0,                              // 360 GB/s GDDR6
            16.0,                               // ~16 GB/s effective PCIe Gen4 H2D+D2H
            15.0,                               // ~15 us CUDA kernel launch overhead
            45.0,                               // ~45 us PCIe round-trip + cross-vendor sync
            83.0,                               // Ampere thermal throttle onset
            12ULL * 1024ULL * 1024ULL * 1024ULL,
            std::numeric_limits<std::uint64_t>::max(),
        };
    }

    static constexpr HeteroDeviceSpec ryzen9700x_zen5(bool is_present = true) noexcept {
        return HeteroDeviceSpec{
            HeteroDeviceTier::HostZen5Cpu,
            "AMD Ryzen 7 9700X",
            "zen5_avx512",
            is_present,
            75.0,                               // ~75 GB/s dual-channel DDR5
            0.0,                                // Host-resident memory (no PCIe transfer)
            25.0,                               // ~25 us host thread-pool wake + sync
            0.0,
            92.0,                               // Zen 5 TjMax proximity derating threshold
            64ULL * 1024ULL * 1024ULL * 1024ULL,
            std::numeric_limits<std::uint64_t>::max(),
        };
    }
};

/// Balancer configuration combining the 3 compute tiers and EMA parameters.
struct HeteroBalancerConfig {
    HeteroDeviceSpec amd = HeteroDeviceSpec::rx7800xt_gfx1101();
    HeteroDeviceSpec nvidia = HeteroDeviceSpec::rtx3060_sm86(true);
    HeteroDeviceSpec cpu = HeteroDeviceSpec::ryzen9700x_zen5(true);

    double compute_bytes_per_unit = kHeteroDefaultComputeBytesPerUnit;
    double ema_alpha = kHeteroDefaultEmaAlpha;
    double thermal_derate_factor = 0.80;      // Multiplicative derate per throttled step
    double thermal_recovery_step = 0.05;      // Additive recovery per cool step
    double min_thermal_scale = 0.20;          // Floor on thermal scale

    static constexpr HeteroBalancerConfig dual_gpu_zen5() noexcept {
        return HeteroBalancerConfig{};
    }

    static constexpr HeteroBalancerConfig single_gpu_rx7800xt_zen5() noexcept {
        HeteroBalancerConfig cfg{};
        cfg.nvidia = HeteroDeviceSpec::rtx3060_sm86(false);
        return cfg;
    }
};

/// Per-device runtime measurement reported after executing a step.
struct DeviceStepMeasurement {
    std::uint64_t work_units = 0u;
    double measured_time_us = 0.0;
    double pcie_transfer_bytes_per_unit = 0.0;
    double temperature_c = 0.0;
    bool thermal_throttled = false;
};

/// Aggregate telemetry for a completed heterogeneous step.
struct StepTelemetry {
    DeviceStepMeasurement amd{};
    DeviceStepMeasurement nvidia{};
    DeviceStepMeasurement cpu{};
};

/// Live per-tier runtime state maintained by the EMA feedback controller.
struct HeteroDeviceRuntimeState {
    double ema_bw_gbs = 0.0;
    double thermal_scale = 1.0;
    double last_temperature_c = 0.0;
    std::uint64_t observed_steps = 0u;
    std::uint64_t throttle_events = 0u;
    bool currently_throttled = false;

    double effective_bw_gbs() const noexcept {
        if (!hetero_zerobubble_detail::is_finite_positive(ema_bw_gbs) ||
            !hetero_zerobubble_detail::is_finite_positive(thermal_scale)) {
            return 0.0;
        }
        const double floor_bw = std::min(kHeteroMinEffectiveBwGbs, ema_bw_gbs);
        return std::max(floor_bw, ema_bw_gbs * thermal_scale);
    }
};

/// Output of `HeteroZeroBubbleBalancer::plan_hetero_step`.
struct HeteroStepPlan {
    std::uint64_t total_work_units = 0u;
    std::uint64_t amd_work_units = 0u;
    std::uint64_t nvidia_work_units = 0u;
    std::uint64_t cpu_work_units = 0u;

    double amd_est_us = 0.0;
    double nvidia_est_us = 0.0;
    double nvidia_pcie_est_us = 0.0;
    double cpu_est_us = 0.0;

    double amd_only_est_us = 0.0;
    double estimated_makespan_us = 0.0;
    double exposed_straggler_us = 0.0;
    double exposed_pcie_bubble_us = 0.0;
    double straggler_imbalance_ratio = 0.0;
    double speedup_vs_amd_only = 1.0;

    std::uint8_t active_tier_count = 0u;
    bool valid = false;
};

/// Closed-form straggler-free work partitioner and live EMA bandwidth/thermal
/// feedback controller for heterogeneous RX 7800 XT + RTX 3060 + Zen 5 rigs.
class HeteroZeroBubbleBalancer {
  public:
    explicit HeteroZeroBubbleBalancer(
        const HeteroBalancerConfig& config = HeteroBalancerConfig::dual_gpu_zen5()) noexcept
        : config_(config) {
        sanitize_config_();
        reset_telemetry();
    }

    void reset_telemetry() noexcept {
        const std::array<const HeteroDeviceSpec*, kHeteroNumTiers> specs = {
            &config_.amd, &config_.nvidia, &config_.cpu};
        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            state_[i] = HeteroDeviceRuntimeState{};
            state_[i].ema_bw_gbs =
                hetero_zerobubble_detail::is_finite_positive(specs[i]->peak_bw_gbs) ? specs[i]->peak_bw_gbs : 0.0;
            state_[i].thermal_scale = 1.0;
        }
    }

    void set_device_present(HeteroDeviceTier tier, bool present) noexcept {
        spec_mut_(tier).present = present;
    }

    void set_compute_bytes_per_unit(double bytes_per_unit) noexcept {
        if (hetero_zerobubble_detail::is_finite_positive(bytes_per_unit)) {
            config_.compute_bytes_per_unit = bytes_per_unit;
        }
    }

    const HeteroBalancerConfig& config() const noexcept { return config_; }

    const HeteroDeviceRuntimeState& device_state(HeteroDeviceTier tier) const noexcept {
        return state_[tier_index_(tier)];
    }

    double effective_bw_gbs(HeteroDeviceTier tier) const noexcept {
        const auto& spec = spec_ref_(tier);
        if (!spec.present || !hetero_zerobubble_detail::is_finite_positive(spec.peak_bw_gbs)) {
            return 0.0;
        }
        return state_[tier_index_(tier)].effective_bw_gbs();
    }

    /// Solves for `(w_amd, w_nvidia, w_cpu)` minimizing
    /// `max(T_amd(w_amd), T_nvidia_with_pcie(w_nvidia), T_cpu(w_cpu))`
    /// across all valid active device subsets in O(1) closed form.
    HeteroStepPlan plan_hetero_step(std::uint64_t total_work_units,
                                    double pcie_transfer_bytes_per_unit = 0.0) const noexcept {
        HeteroStepPlan plan{};
        plan.total_work_units = total_work_units;

        // Zero-work fast path.
        if (total_work_units == 0u) {
            plan.valid = true;
            plan.speedup_vs_amd_only = 1.0;
            return plan;
        }

        // Sanitize PCIe transfer bytes per unit.
        // NaN or +Inf means PCIe transfer cost is unknown/unbounded: safely forbid
        // secondary GPU PCIe offload for this step rather than propagating NaN.
        bool pcie_transfer_usable = true;
        double safe_pcie_bytes = 0.0;
        if (std::isnan(pcie_transfer_bytes_per_unit) ||
            (std::isinf(pcie_transfer_bytes_per_unit) && pcie_transfer_bytes_per_unit > 0.0)) {
            pcie_transfer_usable = false;
            safe_pcie_bytes = 0.0;
        } else if (pcie_transfer_bytes_per_unit < 0.0) {
            safe_pcie_bytes = 0.0;
        } else {
            safe_pcie_bytes = pcie_transfer_bytes_per_unit;
        }

        const double compute_bytes =
            hetero_zerobubble_detail::is_finite_positive(config_.compute_bytes_per_unit)
                ? config_.compute_bytes_per_unit
                : kHeteroDefaultComputeBytesPerUnit;

        // Build per-tier affine timing parameters: T_i(w) = L_i + c_i * w (for w > 0).
        std::array<bool, kHeteroNumTiers> eligible{false, false, false};
        std::array<double, kHeteroNumTiers> fixed_lat{0.0, 0.0, 0.0};
        std::array<double, kHeteroNumTiers> cost_per_unit{0.0, 0.0, 0.0};
        std::array<std::uint64_t, kHeteroNumTiers> cap{0u, 0u, 0u};

        const std::array<const HeteroDeviceSpec*, kHeteroNumTiers> specs = {
            &config_.amd, &config_.nvidia, &config_.cpu};

        double nvidia_pcie_cost_per_unit = 0.0;

        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            const HeteroDeviceSpec& sp = *specs[i];
            if (!sp.present || sp.max_work_units == 0u) {
                continue;
            }
            const double eff_bw = state_[i].effective_bw_gbs();
            if (!hetero_zerobubble_detail::is_finite_positive(sp.peak_bw_gbs) || !hetero_zerobubble_detail::is_finite_positive(eff_bw)) {
                continue;
            }
            if (!hetero_zerobubble_detail::is_finite_nonneg(sp.launch_overhead_us) ||
                !hetero_zerobubble_detail::is_finite_nonneg(sp.pcie_roundtrip_latency_us)) {
                continue;
            }

            double c_unit = compute_bytes / (eff_bw * 1000.0);  // us per unit
            double l_fixed = sp.launch_overhead_us;

            if (i == tier_index_(HeteroDeviceTier::SecondaryNvidiaGpu)) {
                if (!pcie_transfer_usable) {
                    continue;
                }
                l_fixed += sp.pcie_roundtrip_latency_us;
                if (safe_pcie_bytes > 0.0) {
                    if (!hetero_zerobubble_detail::is_finite_positive(sp.pcie_bw_gbs)) {
                        continue;
                    }
                    nvidia_pcie_cost_per_unit = safe_pcie_bytes / (sp.pcie_bw_gbs * 1000.0);
                    c_unit += nvidia_pcie_cost_per_unit;
                }
            }

            if (!hetero_zerobubble_detail::is_finite_positive(c_unit) || !hetero_zerobubble_detail::is_finite_nonneg(l_fixed)) {
                continue;
            }

            eligible[i] = true;
            fixed_lat[i] = l_fixed;
            cost_per_unit[i] = c_unit;
            cap[i] = sp.max_work_units;
        }

        // Verify total capacity across eligible tiers can cover total_work_units.
        std::uint64_t total_cap = 0u;
        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
            if (eligible[i]) {
                if (cap[i] >= total_work_units - total_cap) {
                    total_cap = total_work_units;
                    break;
                }
                total_cap += cap[i];
            }
        }
        if (total_cap < total_work_units) {
            plan.valid = false;
            return plan;
        }

        auto eval_tier_time = [&](std::size_t i, std::uint64_t w) noexcept -> double {
            if (w == 0u) {
                return 0.0;
            }
            return fixed_lat[i] + cost_per_unit[i] * static_cast<double>(w);
        };

        auto eval_makespan = [&](const std::array<std::uint64_t, kHeteroNumTiers>& w) noexcept
            -> double {
            double mx = 0.0;
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                const double t = eval_tier_time(i, w[i]);
                if (t > mx) {
                    mx = t;
                }
            }
            return mx;
        };

        // Evaluate all non-empty subsets of eligible tiers (at most 7 subsets).
        bool found_best = false;
        double best_makespan = std::numeric_limits<double>::infinity();
        std::uint8_t best_active_count = 255u;
        std::array<std::uint64_t, kHeteroNumTiers> best_w{0u, 0u, 0u};

        for (unsigned mask = 1u; mask < (1u << kHeteroNumTiers); ++mask) {
            // Check all tiers in mask are eligible and have sufficient combined capacity.
            bool subset_ok = true;
            std::uint64_t subset_cap = 0u;
            std::uint8_t subset_size = 0u;
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                if ((mask & (1u << i)) == 0u) {
                    continue;
                }
                if (!eligible[i]) {
                    subset_ok = false;
                    break;
                }
                ++subset_size;
                if (cap[i] >= total_work_units - subset_cap) {
                    subset_cap = total_work_units;
                } else {
                    subset_cap += cap[i];
                }
            }
            if (!subset_ok || subset_cap < total_work_units) {
                continue;
            }

            // Closed-form continuous minimax solution with capacity clamping:
            //   T*(S) = (W_rem + sum_{i in free} L_i / c_i) / (sum_{i in free} 1 / c_i)
            //   w_i*  = (T*(S) - L_i) / c_i
            std::array<std::uint64_t, kHeteroNumTiers> w{0u, 0u, 0u};
            std::array<bool, kHeteroNumTiers> locked{false, false, false};
            std::uint64_t remaining = total_work_units;

            for (int iter = 0; iter < 4; ++iter) {
                double sum_inv_c = 0.0;
                double sum_l_over_c = 0.0;
                int free_count = 0;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    if ((mask & (1u << i)) == 0u || locked[i]) {
                        continue;
                    }
                    const double inv_c = 1.0 / cost_per_unit[i];
                    sum_inv_c += inv_c;
                    sum_l_over_c += fixed_lat[i] * inv_c;
                    ++free_count;
                }
                if (free_count == 0 || !hetero_zerobubble_detail::is_finite_positive(sum_inv_c)) {
                    break;
                }

                // Single free tier: exact integer assignment (avoids float->uint64 UB on huge W).
                if (free_count == 1) {
                    for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                        if ((mask & (1u << i)) != 0u && !locked[i]) {
                            if (remaining > cap[i]) {
                                subset_ok = false;
                            } else {
                                w[i] = remaining;
                                remaining = 0u;
                                locked[i] = true;
                            }
                            break;
                        }
                    }
                    break;
                }

                const double t_star =
                    (static_cast<double>(remaining) + sum_l_over_c) / sum_inv_c;
                if (!std::isfinite(t_star)) {
                    subset_ok = false;
                    break;
                }

                bool any_clamped = false;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    if ((mask & (1u << i)) == 0u || locked[i]) {
                        continue;
                    }
                    const double w_cont = (t_star - fixed_lat[i]) / cost_per_unit[i];
                    if (w_cont <= 0.0) {
                        // This tier cannot profitably contribute in this subset;
                        // smaller subsets without it are evaluated directly.
                        subset_ok = false;
                        break;
                    }
                    if (w_cont >= static_cast<double>(cap[i])) {
                        const std::uint64_t take = std::min(cap[i], remaining);
                        w[i] = take;
                        remaining -= take;
                        locked[i] = true;
                        any_clamped = true;
                    }
                }
                if (!subset_ok) {
                    break;
                }
                if (!any_clamped) {
                    // Floor continuous allocations for free tiers (UB-safe for huge W),
                    // then assign any remaining units to minimize makespan.
                    constexpr double kTwoTo64 = 18446744073709551616.0;
                    std::uint64_t assigned_free = 0u;
                    for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                        if ((mask & (1u << i)) == 0u || locked[i]) {
                            continue;
                        }
                        const double w_cont = (t_star - fixed_lat[i]) / cost_per_unit[i];
                        std::uint64_t wi = 0u;
                        if (w_cont >= kTwoTo64) {
                            wi = std::min(cap[i], remaining - assigned_free);
                        } else if (w_cont > 0.0) {
                            wi = static_cast<std::uint64_t>(std::floor(w_cont));
                        }
                        if (wi > cap[i]) {
                            wi = cap[i];
                        }
                        if (wi > remaining - assigned_free) {
                            wi = remaining - assigned_free;
                        }
                        w[i] = wi;
                        assigned_free += wi;
                    }
                    std::uint64_t rem = remaining - assigned_free;
                    // For huge total_work_units (> 2^53), double ULP rounding can leave rem > 64;
                    // distribute bulk chunks in O(1) before exact 1-unit greedy polish.
                    for (int bulk = 0; bulk < 8 && rem > 64u; ++bulk) {
                        double free_inv_c = 0.0;
                        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                            if ((mask & (1u << i)) != 0u && !locked[i] && w[i] < cap[i]) {
                                free_inv_c += 1.0 / cost_per_unit[i];
                            }
                        }
                        if (!hetero_zerobubble_detail::is_finite_positive(free_inv_c)) {
                            break;
                        }
                        const std::uint64_t rem_before = rem;
                        for (std::size_t i = 0u; i < kHeteroNumTiers && rem > 0u; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) {
                                continue;
                            }
                            const double share =
                                std::floor(static_cast<double>(rem_before) *
                                           ((1.0 / cost_per_unit[i]) / free_inv_c));
                            std::uint64_t add = 0u;
                            if (share >= kTwoTo64) {
                                add = rem;
                            } else if (share > 0.0) {
                                add = static_cast<std::uint64_t>(share);
                            }
                            const std::uint64_t room = cap[i] - w[i];
                            add = std::min(add, std::min(room, rem));
                            w[i] += add;
                            rem -= add;
                        }
                        if (rem == rem_before) {
                            break;
                        }
                    }
                    // Fallback bulk assignment if still > 64u (e.g. extreme cost ratio).
                    if (rem > 64u) {
                        for (std::size_t i = 0u; i < kHeteroNumTiers && rem > 0u; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) {
                                continue;
                            }
                            const std::uint64_t add = std::min(cap[i] - w[i], rem);
                            w[i] += add;
                            rem -= add;
                        }
                    }
                    while (rem > 0u) {
                        std::size_t best_j = kHeteroNumTiers;
                        double best_t_next = std::numeric_limits<double>::infinity();
                        for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                            if ((mask & (1u << i)) == 0u || locked[i] || w[i] >= cap[i]) {
                                continue;
                            }
                            const double t_next = eval_tier_time(i, w[i] + 1u);
                            if (t_next < best_t_next) {
                                best_t_next = t_next;
                                best_j = i;
                            }
                        }
                        if (best_j == kHeteroNumTiers) {
                            subset_ok = false;
                            break;
                        }
                        ++w[best_j];
                        --rem;
                    }
                    break;
                }
            }

            if (!subset_ok) {
                continue;
            }

            // Local 1-unit polish: transfer a single unit from the bottleneck tier
            // if it strictly reduces discrete makespan.
            for (int polish = 0; polish < 4; ++polish) {
                std::size_t bottleneck = 0u;
                double max_t = -1.0;
                for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                    const double t = eval_tier_time(i, w[i]);
                    if (t > max_t) {
                        max_t = t;
                        bottleneck = i;
                    }
                }
                if (w[bottleneck] <= 1u) {
                    break;
                }
                bool improved = false;
                for (std::size_t j = 0u; j < kHeteroNumTiers; ++j) {
                    if (j == bottleneck || (mask & (1u << j)) == 0u || w[j] >= cap[j]) {
                        continue;
                    }
                    auto cand = w;
                    --cand[bottleneck];
                    ++cand[j];
                    const double cand_t = eval_makespan(cand);
                    if (cand_t + 1e-9 < max_t) {
                        w = cand;
                        improved = true;
                        break;
                    }
                }
                if (!improved) {
                    break;
                }
            }

            // Verify conservation of work units.
            if (w[0] + w[1] + w[2] != total_work_units) {
                continue;
            }

            // Count actually active tiers.
            std::uint8_t active_cnt = 0u;
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                if (w[i] > 0u) {
                    ++active_cnt;
                }
            }
            const double mk = eval_makespan(w);
            if (!std::isfinite(mk)) {
                continue;
            }

            // Select strictly lower makespan; on near-ties (within 1e-6 us), prefer fewer
            // active tiers (avoids pointless offload) and primary AMD GPU.
            const bool strictly_better = !found_best || (mk + 1e-6 < best_makespan);
            const bool tie_better =
                found_best && (std::fabs(mk - best_makespan) <= 1e-6) &&
                (active_cnt < best_active_count ||
                 (active_cnt == best_active_count && w[0] > best_w[0]));

            if (strictly_better || tie_better) {
                found_best = true;
                best_makespan = mk;
                best_active_count = active_cnt;
                best_w = w;
            }
        }

        if (!found_best) {
            plan.valid = false;
            return plan;
        }

        // Populate plan metrics.
        plan.amd_work_units = best_w[0];
        plan.nvidia_work_units = best_w[1];
        plan.cpu_work_units = best_w[2];

        plan.amd_est_us = eval_tier_time(0u, best_w[0]);
        plan.nvidia_est_us = eval_tier_time(1u, best_w[1]);
        plan.nvidia_pcie_est_us =
            (best_w[1] > 0u)
                ? (config_.nvidia.pcie_roundtrip_latency_us +
                   nvidia_pcie_cost_per_unit * static_cast<double>(best_w[1]))
                : 0.0;
        plan.cpu_est_us = eval_tier_time(2u, best_w[2]);

        plan.estimated_makespan_us = best_makespan;
        plan.active_tier_count = best_active_count;

        // Baseline AMD-only timing (if AMD is eligible).
        if (eligible[0]) {
            plan.amd_only_est_us = eval_tier_time(0u, total_work_units);
        } else {
            plan.amd_only_est_us = best_makespan;
        }

        // Compute exposed straggler imbalance across active tiers.
        if (best_active_count >= 2u) {
            double min_active = std::numeric_limits<double>::infinity();
            double max_active = 0.0;
            const std::array<double, kHeteroNumTiers> times = {
                plan.amd_est_us, plan.nvidia_est_us, plan.cpu_est_us};
            for (std::size_t i = 0u; i < kHeteroNumTiers; ++i) {
                if (best_w[i] > 0u) {
                    min_active = std::min(min_active, times[i]);
                    max_active = std::max(max_active, times[i]);
                }
            }
            plan.exposed_straggler_us = std::max(0.0, max_active - min_active);
            plan.straggler_imbalance_ratio =
                (best_makespan > 0.0) ? (plan.exposed_straggler_us / best_makespan) : 0.0;
        } else {
            plan.exposed_straggler_us = 0.0;
            plan.straggler_imbalance_ratio = 0.0;
        }

        // Exposed PCIe/secondary bubble beyond primary AMD execution window.
        if (best_w[0] > 0u && best_w[1] > 0u) {
            plan.exposed_pcie_bubble_us = std::max(0.0, plan.nvidia_est_us - plan.amd_est_us);
        } else {
            plan.exposed_pcie_bubble_us = 0.0;
        }

        plan.speedup_vs_amd_only =
            (best_makespan > 0.0 && hetero_zerobubble_detail::is_finite_positive(plan.amd_only_est_us))
                ? (plan.amd_only_est_us / best_makespan)
                : 1.0;

        plan.valid = true;
        return plan;
    }

    /// Records measured step telemetry and updates live EMA bandwidth and
    /// thermal throttle scaling per device. Non-finite or invalid measurements
    /// are safely ignored without corrupting state.
    void record_step_telemetry(const StepTelemetry& telemetry) noexcept {
        update_device_telemetry_(HeteroDeviceTier::PrimaryAmdGpu, telemetry.amd);
        update_device_telemetry_(HeteroDeviceTier::SecondaryNvidiaGpu, telemetry.nvidia);
        update_device_telemetry_(HeteroDeviceTier::HostZen5Cpu, telemetry.cpu);
    }

  private:
    static constexpr std::size_t tier_index_(HeteroDeviceTier tier) noexcept {
        const auto idx = static_cast<std::size_t>(tier);
        return (idx < kHeteroNumTiers) ? idx : 0u;
    }

    const HeteroDeviceSpec& spec_ref_(HeteroDeviceTier tier) const noexcept {
        switch (tier) {
            case HeteroDeviceTier::PrimaryAmdGpu:
                return config_.amd;
            case HeteroDeviceTier::SecondaryNvidiaGpu:
                return config_.nvidia;
            case HeteroDeviceTier::HostZen5Cpu:
                return config_.cpu;
        }
        return config_.amd;
    }

    HeteroDeviceSpec& spec_mut_(HeteroDeviceTier tier) noexcept {
        switch (tier) {
            case HeteroDeviceTier::PrimaryAmdGpu:
                return config_.amd;
            case HeteroDeviceTier::SecondaryNvidiaGpu:
                return config_.nvidia;
            case HeteroDeviceTier::HostZen5Cpu:
                return config_.cpu;
        }
        return config_.amd;
    }

    void sanitize_config_() noexcept {
        if (!hetero_zerobubble_detail::is_finite_positive(config_.compute_bytes_per_unit)) {
            config_.compute_bytes_per_unit = kHeteroDefaultComputeBytesPerUnit;
        }
        if (!hetero_zerobubble_detail::is_finite_positive(config_.ema_alpha) || config_.ema_alpha > 1.0) {
            config_.ema_alpha = kHeteroDefaultEmaAlpha;
        }
        if (!hetero_zerobubble_detail::is_finite_positive(config_.thermal_derate_factor) ||
            config_.thermal_derate_factor >= 1.0) {
            config_.thermal_derate_factor = 0.80;
        }
        if (!hetero_zerobubble_detail::is_finite_positive(config_.thermal_recovery_step) ||
            config_.thermal_recovery_step > 1.0) {
            config_.thermal_recovery_step = 0.05;
        }
        if (!hetero_zerobubble_detail::is_finite_positive(config_.min_thermal_scale) ||
            config_.min_thermal_scale > 1.0) {
            config_.min_thermal_scale = 0.20;
        }

        auto sanitize_spec = [](HeteroDeviceSpec& sp) noexcept {
            if (!hetero_zerobubble_detail::is_finite_positive(sp.peak_bw_gbs)) {
                sp.peak_bw_gbs = 0.0;
            }
            if (!hetero_zerobubble_detail::is_finite_positive(sp.pcie_bw_gbs)) {
                sp.pcie_bw_gbs = 0.0;
            }
            sp.launch_overhead_us = hetero_zerobubble_detail::sanitize_nonneg(sp.launch_overhead_us, 0.0);
            sp.pcie_roundtrip_latency_us =
                hetero_zerobubble_detail::sanitize_nonneg(sp.pcie_roundtrip_latency_us, 0.0);
            if (!hetero_zerobubble_detail::is_finite_positive(sp.throttle_temp_c)) {
                sp.throttle_temp_c = 85.0;
            }
        };

        sanitize_spec(config_.amd);
        sanitize_spec(config_.nvidia);
        sanitize_spec(config_.cpu);
    }

    void update_device_telemetry_(HeteroDeviceTier tier,
                                  const DeviceStepMeasurement& m) noexcept {
        const HeteroDeviceSpec& sp = spec_ref_(tier);
        HeteroDeviceRuntimeState& st = state_[tier_index_(tier)];

        if (!sp.present || !hetero_zerobubble_detail::is_finite_positive(sp.peak_bw_gbs)) {
            return;
        }

        // Handle thermal signal (independent of whether bandwidth sample is valid).
        bool is_throttled = m.thermal_throttled;
        if (hetero_zerobubble_detail::is_finite_positive(m.temperature_c)) {
            st.last_temperature_c = m.temperature_c;
            if (m.temperature_c >= sp.throttle_temp_c) {
                is_throttled = true;
            }
        }

        if (is_throttled) {
            st.currently_throttled = true;
            ++st.throttle_events;
            st.thermal_scale =
                std::max(config_.min_thermal_scale,
                         st.thermal_scale * config_.thermal_derate_factor);
        } else if (m.work_units > 0u && hetero_zerobubble_detail::is_finite_positive(m.measured_time_us)) {
            st.currently_throttled = false;
            st.thermal_scale = std::min(1.0, st.thermal_scale + config_.thermal_recovery_step);
        }

        // Update EMA effective bandwidth from valid measured step time.
        if (m.work_units == 0u || !hetero_zerobubble_detail::is_finite_positive(m.measured_time_us)) {
            return;
        }

        const double compute_bytes =
            static_cast<double>(m.work_units) * config_.compute_bytes_per_unit;
        if (!hetero_zerobubble_detail::is_finite_positive(compute_bytes)) {
            return;
        }

        double fixed_lat = sp.launch_overhead_us;
        double pcie_transfer_us = 0.0;
        if (tier == HeteroDeviceTier::SecondaryNvidiaGpu) {
            fixed_lat += sp.pcie_roundtrip_latency_us;
            if (hetero_zerobubble_detail::is_finite_positive(m.pcie_transfer_bytes_per_unit) &&
                hetero_zerobubble_detail::is_finite_positive(sp.pcie_bw_gbs)) {
                pcie_transfer_us =
                    (static_cast<double>(m.work_units) * m.pcie_transfer_bytes_per_unit) /
                    (sp.pcie_bw_gbs * 1000.0);
            }
        }

        // Net compute time after subtracting fixed dispatch/PCIe latency and nominal
        // PCIe transfer time, floored so noisy sub-nominal timings stay finite.
        const double raw_net = m.measured_time_us - fixed_lat - pcie_transfer_us;
        const double net_compute_us = std::max(m.measured_time_us * 0.10, raw_net);
        if (!hetero_zerobubble_detail::is_finite_positive(net_compute_us)) {
            return;
        }

        double observed_bw_gbs = compute_bytes / (net_compute_us * 1000.0);
        if (!hetero_zerobubble_detail::is_finite_positive(observed_bw_gbs)) {
            return;
        }

        // Clamp observed bandwidth to sane physical bounds [min_sane_bw, max_sane_bw].
        const double min_sane_bw = std::min(kHeteroMinEffectiveBwGbs, sp.peak_bw_gbs);
        const double max_sane_bw = std::max(min_sane_bw, sp.peak_bw_gbs * 1.5);
        observed_bw_gbs = std::clamp(observed_bw_gbs, min_sane_bw, max_sane_bw);

        // Update EMA (normalize out thermal_scale only when not already baked in, or
        // directly track raw measured BW in ema_bw_gbs so thermal_scale provides
        // immediate extra headroom during active throttling).
        const double alpha = config_.ema_alpha;
        const double next_ema = alpha * observed_bw_gbs + (1.0 - alpha) * st.ema_bw_gbs;
        if (hetero_zerobubble_detail::is_finite_positive(next_ema)) {
            st.ema_bw_gbs = std::clamp(next_ema, min_sane_bw, max_sane_bw);
            ++st.observed_steps;
        }
    }

    HeteroBalancerConfig config_{};
    std::array<HeteroDeviceRuntimeState, kHeteroNumTiers> state_{};
};

}  // namespace strata::core
