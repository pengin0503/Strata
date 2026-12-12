// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/thermal_sustain_governor.hpp
//
// Thermal-Acoustic-Sustain: RX 7800 XT + optional RTX 3060 + Ryzen 7 9700X
// Closed-Loop Power-Thermal-Throughput Governor.
//
// Prevents abrupt 30-40% hard-throttle clock-drop cliffs and loud fan spikes
// during sustained 10-minute agentic coding or 192K prefill workloads by:
//   1. Tracking per-device thermal, power, and fan telemetry
//      (edge_temp_c, hotspot_temp_c, vram_temp_c, power_w, fan_rpm_pct) with
//      4-state hysteresis bands:
//      Nominal -> WarmPreThrottle -> HotSustainedCap -> EmergencyProtect.
//   2. Proactively and smoothly scaling inference knobs before hard junction
//      limits (95-100 C) hit: prefill_chunk_tokens (2048 -> 1024 -> 512 -> 256),
//      spec_draft_depth (8 -> 4 -> 2 -> 1), and inter_step_pace_us.
//   3. Computing cross-device thermal offload bias to shift cold/offloadable
//      work toward a cooler RTX 3060 (when present) or Ryzen 7 9700X when the
//      RX 7800 XT hotspot rises, or vice-versa when the RTX 3060 runs hot.
//   4. Enforcing hysteresis recovery thresholds (must cool below recover_*_c
//      before stepping down a band) to eliminate rapid oscillation under sensor
//      jitter.
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in `namespace strata::core`.
//   - Dynamic env toggle STRATA_THERMAL_SUSTAIN_GOV (default OFF, never cached).
//   - Full NaN / Inf / missing-sensor / single-GPU / bounds safety.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::core {

// Dynamic runtime environment toggle: reads STRATA_THERMAL_SUSTAIN_GOV on
// every invocation (NEVER static-const cached). Defaults to OFF (false).
inline bool thermal_sustain_gov_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv("STRATA_THERMAL_SUSTAIN_GOV");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes");
}

enum class ThermalDeviceRole : uint8_t {
    PrimaryAmdGpu      = 0,  // RX 7800 XT (gfx1101, 263W TBP)
    SecondaryNvidiaGpu = 1,  // Optional RTX 3060 (sm_86, 170W TBP)
    HostZen5Cpu        = 2,  // Ryzen 7 9700X (Zen 5, 65-88W PPT)
};

enum class ThermalBand : uint8_t {
    Nominal          = 0,
    WarmPreThrottle  = 1,
    HotSustainedCap  = 2,
    EmergencyProtect = 3,
};

inline constexpr const char* thermal_band_name(ThermalBand band) noexcept {
    switch (band) {
        case ThermalBand::Nominal:          return "Nominal";
        case ThermalBand::WarmPreThrottle:  return "WarmPreThrottle";
        case ThermalBand::HotSustainedCap:  return "HotSustainedCap";
        case ThermalBand::EmergencyProtect: return "EmergencyProtect";
    }
    return "Nominal";
}

inline constexpr const char* thermal_device_role_name(ThermalDeviceRole role) noexcept {
    switch (role) {
        case ThermalDeviceRole::PrimaryAmdGpu:      return "RX_7800_XT";
        case ThermalDeviceRole::SecondaryNvidiaGpu: return "RTX_3060";
        case ThermalDeviceRole::HostZen5Cpu:        return "Ryzen_7_9700X";
    }
    return "RX_7800_XT";
}

// Per-device raw telemetry snapshot. Any field left as NaN (or non-finite /
// physically impossible) is treated as a missing sensor and safely ignored.
struct DeviceThermalTelemetry {
    double edge_temp_c    = std::numeric_limits<double>::quiet_NaN();
    double hotspot_temp_c = std::numeric_limits<double>::quiet_NaN();
    double vram_temp_c    = std::numeric_limits<double>::quiet_NaN();
    double power_w        = std::numeric_limits<double>::quiet_NaN();
    double fan_rpm_pct    = std::numeric_limits<double>::quiet_NaN();
};

// System-wide telemetry snapshot across the desktop heterogeneous rig.
struct SystemThermalTelemetry {
    DeviceThermalTelemetry amd_gpu{};     // RX 7800 XT
    DeviceThermalTelemetry nvidia_gpu{};  // Optional RTX 3060
    DeviceThermalTelemetry zen5_cpu{};    // Ryzen 7 9700X
};

// Per-device hysteresis thresholds and thermal envelope.
struct ThermalDeviceLimits {
    bool   present                     = true;
    double tdp_w                       = 263.0;

    // Hotspot / junction escalation thresholds (Celsius).
    double warm_hotspot_c              = 78.0;
    double hot_hotspot_c               = 86.0;
    double emergency_hotspot_c         = 93.0;
    double cliff_hotspot_c             = 100.0;

    // Hotspot hysteresis recovery thresholds (must cool below to step down).
    double recover_warm_hotspot_c      = 72.0;
    double recover_hot_hotspot_c       = 80.0;
    double recover_emergency_hotspot_c = 87.0;

    // Edge / package escalation & recovery thresholds (Celsius).
    double warm_edge_c                 = 68.0;
    double hot_edge_c                  = 76.0;
    double emergency_edge_c            = 84.0;
    double recover_warm_edge_c         = 62.0;
    double recover_hot_edge_c          = 70.0;
    double recover_emergency_edge_c    = 78.0;

    // VRAM junction escalation & recovery thresholds (Celsius; ignored if NaN).
    double warm_vram_c                 = 82.0;
    double hot_vram_c                  = 88.0;
    double emergency_vram_c            = 94.0;
    double recover_warm_vram_c         = 76.0;
    double recover_hot_vram_c          = 82.0;
    double recover_emergency_vram_c    = 88.0;

    // Acoustic fan guard thresholds (% of max fan RPM).
    double warm_fan_pct                = 68.0;
    double hot_fan_pct                 = 82.0;
    double emergency_fan_pct           = 93.0;
    double recover_warm_fan_pct        = 60.0;
    double recover_hot_fan_pct         = 74.0;
    double recover_emergency_fan_pct   = 85.0;

    // Sustained power saturation ratio (power_w / tdp_w) for acoustic/thermal
    // pre-throttling when running near TBP ceiling.
    double warm_power_ratio            = 0.96;
    double hot_power_ratio             = 1.03;
    double recover_warm_power_ratio    = 0.88;
    double recover_hot_power_ratio     = 0.95;

    // Estimated hotspot offset above edge_temp_c if hotspot sensor is absent.
    double edge_to_hotspot_offset_c    = 10.0;
};

// Baseline inference knobs before proactive thermal scaling.
struct ThermalKnobBaseline {
    uint32_t prefill_chunk_tokens     = 2048U;
    uint32_t min_prefill_chunk_tokens = 256U;
    uint32_t prefill_chunk_align      = 64U;

    uint32_t spec_draft_depth         = 8U;
    uint32_t min_spec_draft_depth     = 1U;

    uint32_t base_inter_step_pace_us  = 0U;
    uint32_t warm_inter_step_pace_us  = 1500U;
    uint32_t hot_inter_step_pace_us   = 6000U;
    uint32_t emergency_step_pace_us   = 15000U;
};

// Full governor configuration.
struct ThermalSustainConfig {
    ThermalDeviceLimits amd_gpu{};
    ThermalDeviceLimits nvidia_gpu{};
    ThermalDeviceLimits zen5_cpu{};
    ThermalKnobBaseline baseline{};

    // Minimum consecutive cool samples below recovery threshold before
    // stepping down one band. >= 1 prevents single-sample sensor glitches.
    uint32_t min_recovery_samples     = 1U;
    // Step down at most 1 thermal band per update to avoid sudden power spikes.
    bool     stepwise_recovery        = true;
    // Maximum cross-device cold offload bias fractions.
    double   max_nvidia_offload_bias  = 0.45;
    double   max_amd_offload_bias     = 0.45;
    double   max_cpu_offload_bias     = 0.25;
    // Minimum headroom advantage required before shifting cold offload bias.
    double   min_headroom_delta       = 0.08;
};

// Per-device evaluated thermal state.
struct DeviceThermalState {
    ThermalDeviceRole role               = ThermalDeviceRole::PrimaryAmdGpu;
    bool              present            = false;
    bool              sensor_valid       = false;
    ThermalBand       band               = ThermalBand::Nominal;
    double            effective_temp_c   = 0.0;
    double            thermal_headroom   = 1.0;  // [0.0, 1.0], 1.0 = coolest
    double            band_progress      = 0.0;  // [0.0, 1.0] within current band
    double            power_ratio        = 0.0;  // power_w / tdp_w (0 if missing)
    uint32_t          cool_streak        = 0U;
};

// Cross-device thermal offload recommendation.
struct ThermalOffloadBias {
    // Normalized compute shares across present devices (always sum to 1.0).
    // nvidia_share is strictly 0.0 when RTX 3060 is absent.
    double            amd_share               = 1.0;
    double            nvidia_share            = 0.0;
    double            cpu_share               = 0.0;

    // Directed thermal offload shifts [0.0, max_*_offload_bias].
    double            offload_to_nvidia_bias  = 0.0;  // RX 7800 XT hot -> RTX 3060
    double            offload_to_amd_bias     = 0.0;  // RTX 3060 hot -> RX 7800 XT
    double            offload_to_cpu_bias     = 0.0;  // GPU(s) hot -> Ryzen 7 9700X

    ThermalDeviceRole recommended_cold_target = ThermalDeviceRole::PrimaryAmdGpu;
};

// Output control action emitted by ThermalSustainGovernor::update().
struct ThermalSustainAction {
    bool               governor_active       = true;
    ThermalBand        system_band           = ThermalBand::Nominal;

    uint32_t           prefill_chunk_tokens  = 2048U;
    uint32_t           spec_draft_depth      = 8U;
    uint32_t           inter_step_pace_us    = 0U;
    double             throughput_scale      = 1.0;  // Smooth [0.45, 1.0]

    DeviceThermalState amd_state{};
    DeviceThermalState nvidia_state{};
    DeviceThermalState cpu_state{};
    ThermalOffloadBias offload{};
};

// Cumulative governor diagnostics.
struct ThermalSustainStats {
    uint64_t updates                  = 0ULL;
    uint64_t escalations              = 0ULL;
    uint64_t recoveries               = 0ULL;
    uint64_t hysteresis_holds         = 0ULL;
    uint64_t offload_shifts           = 0ULL;
    uint64_t invalid_sensor_fallbacks = 0ULL;
};

namespace detail_thermal_sustain {

inline bool is_valid_temp_c(double t) noexcept {
    return std::isfinite(t) && t >= -40.0 && t <= 160.0;
}

inline bool is_valid_power_w(double w) noexcept {
    return std::isfinite(w) && w >= 0.0 && w <= 2000.0;
}

inline bool is_valid_fan_pct(double f) noexcept {
    return std::isfinite(f) && f >= 0.0 && f <= 100.0;
}

inline double clamp_unit(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0;
    }
    return std::clamp(v, 0.0, 1.0);
}

inline double lerp(double a, double b, double t) noexcept {
    const double u = clamp_unit(t);
    return a + (b - a) * u;
}

inline constexpr uint32_t sat_add_u32(uint32_t a, uint32_t b) noexcept {
    constexpr uint32_t kMax = std::numeric_limits<uint32_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline void sanitize_triple(double& warm,
                            double& hot,
                            double& emerg,
                            double def_warm,
                            double def_hot,
                            double def_emerg) noexcept {
    if (!std::isfinite(warm)  || warm  < -40.0 || warm  > 200.0) warm  = def_warm;
    if (!std::isfinite(hot)   || hot   < -40.0 || hot   > 200.0) hot   = def_hot;
    if (!std::isfinite(emerg) || emerg < -40.0 || emerg > 200.0) emerg = def_emerg;
    if (hot <= warm + 1.0)     hot   = warm + 6.0;
    if (emerg <= hot + 1.0)    emerg = hot + 6.0;
}

inline void sanitize_recovery(double trigger, double& recover, double default_gap) noexcept {
    if (!std::isfinite(recover) || recover >= trigger - 0.5) {
        recover = trigger - default_gap;
    }
}

inline ThermalDeviceLimits sanitize_device_limits(ThermalDeviceLimits lim,
                                                  double default_tdp) noexcept {
    if (!std::isfinite(lim.tdp_w) || lim.tdp_w <= 1.0) {
        lim.tdp_w = default_tdp;
    }
    sanitize_triple(lim.warm_hotspot_c, lim.hot_hotspot_c, lim.emergency_hotspot_c,
                    78.0, 86.0, 93.0);
    if (!std::isfinite(lim.cliff_hotspot_c) ||
        lim.cliff_hotspot_c <= lim.emergency_hotspot_c + 1.0) {
        lim.cliff_hotspot_c = lim.emergency_hotspot_c + 7.0;
    }
    sanitize_recovery(lim.warm_hotspot_c, lim.recover_warm_hotspot_c, 6.0);
    sanitize_recovery(lim.hot_hotspot_c, lim.recover_hot_hotspot_c, 6.0);
    sanitize_recovery(lim.emergency_hotspot_c, lim.recover_emergency_hotspot_c, 6.0);

    sanitize_triple(lim.warm_edge_c, lim.hot_edge_c, lim.emergency_edge_c,
                    68.0, 76.0, 84.0);
    sanitize_recovery(lim.warm_edge_c, lim.recover_warm_edge_c, 6.0);
    sanitize_recovery(lim.hot_edge_c, lim.recover_hot_edge_c, 6.0);
    sanitize_recovery(lim.emergency_edge_c, lim.recover_emergency_edge_c, 6.0);

    sanitize_triple(lim.warm_vram_c, lim.hot_vram_c, lim.emergency_vram_c,
                    82.0, 88.0, 94.0);
    sanitize_recovery(lim.warm_vram_c, lim.recover_warm_vram_c, 6.0);
    sanitize_recovery(lim.hot_vram_c, lim.recover_hot_vram_c, 6.0);
    sanitize_recovery(lim.emergency_vram_c, lim.recover_emergency_vram_c, 6.0);

    sanitize_triple(lim.warm_fan_pct, lim.hot_fan_pct, lim.emergency_fan_pct,
                    68.0, 82.0, 93.0);
    sanitize_recovery(lim.warm_fan_pct, lim.recover_warm_fan_pct, 8.0);
    sanitize_recovery(lim.hot_fan_pct, lim.recover_hot_fan_pct, 8.0);
    sanitize_recovery(lim.emergency_fan_pct, lim.recover_emergency_fan_pct, 8.0);

    if (!std::isfinite(lim.warm_power_ratio) ||
        lim.warm_power_ratio <= 0.1 || lim.warm_power_ratio > 10.0) {
        lim.warm_power_ratio = 0.96;
    }
    if (!std::isfinite(lim.hot_power_ratio) ||
        lim.hot_power_ratio <= lim.warm_power_ratio + 0.02 ||
        lim.hot_power_ratio > 20.0) {
        lim.hot_power_ratio = lim.warm_power_ratio + 0.07;
    }
    if (!std::isfinite(lim.recover_warm_power_ratio) ||
        lim.recover_warm_power_ratio >= lim.warm_power_ratio - 0.02) {
        lim.recover_warm_power_ratio = std::clamp(
            lim.warm_power_ratio - 0.08, 0.02, lim.warm_power_ratio - 0.02);
    }
    if (!std::isfinite(lim.recover_hot_power_ratio) ||
        lim.recover_hot_power_ratio >= lim.hot_power_ratio - 0.02) {
        lim.recover_hot_power_ratio = std::clamp(
            lim.hot_power_ratio - 0.08, 0.02, lim.hot_power_ratio - 0.02);
    }
    if (!std::isfinite(lim.edge_to_hotspot_offset_c) ||
        lim.edge_to_hotspot_offset_c < 0.0 ||
        lim.edge_to_hotspot_offset_c > 30.0) {
        lim.edge_to_hotspot_offset_c = 10.0;
    }
    return lim;
}

inline ThermalKnobBaseline sanitize_baseline(ThermalKnobBaseline b) noexcept {
    if (b.prefill_chunk_tokens == 0U) {
        b.prefill_chunk_tokens = 2048U;
    }
    if (b.min_prefill_chunk_tokens == 0U) {
        b.min_prefill_chunk_tokens = 256U;
    }
    if (b.min_prefill_chunk_tokens > b.prefill_chunk_tokens) {
        b.min_prefill_chunk_tokens = b.prefill_chunk_tokens;
    }
    if (b.prefill_chunk_align == 0U) {
        b.prefill_chunk_align = 64U;
    }
    if (b.spec_draft_depth == 0U) {
        b.spec_draft_depth = 8U;
    }
    if (b.min_spec_draft_depth == 0U) {
        b.min_spec_draft_depth = 1U;
    }
    if (b.min_spec_draft_depth > b.spec_draft_depth) {
        b.min_spec_draft_depth = b.spec_draft_depth;
    }
    if (b.warm_inter_step_pace_us < b.base_inter_step_pace_us) {
        b.warm_inter_step_pace_us = sat_add_u32(b.base_inter_step_pace_us, 1500U);
    }
    if (b.hot_inter_step_pace_us < b.warm_inter_step_pace_us) {
        b.hot_inter_step_pace_us = sat_add_u32(b.warm_inter_step_pace_us, 4500U);
    }
    if (b.emergency_step_pace_us < b.hot_inter_step_pace_us) {
        b.emergency_step_pace_us = sat_add_u32(b.hot_inter_step_pace_us, 9000U);
    }
    return b;
}

inline uint32_t quantize_tokens(double raw,
                                uint32_t min_tok,
                                uint32_t max_tok,
                                uint32_t align) noexcept {
    if (!std::isfinite(raw)) {
        return max_tok;
    }
    const double clamped = std::clamp(raw,
                                      static_cast<double>(min_tok),
                                      static_cast<double>(max_tok));
    const uint64_t rounded = static_cast<uint64_t>(std::llround(clamped));
    if (align <= 1U) {
        return static_cast<uint32_t>(
            std::clamp<uint64_t>(rounded, min_tok, max_tok));
    }
    const uint64_t align64 = static_cast<uint64_t>(align);
    const uint64_t snapped = ((rounded + align64 / 2ULL) / align64) * align64;
    return static_cast<uint32_t>(
        std::clamp<uint64_t>(snapped, min_tok, max_tok));
}

}  // namespace detail_thermal_sustain

// Preset: RX 7800 XT (263W) + Ryzen 7 9700X (88W), single-GPU mode.
inline ThermalSustainConfig make_rx7800xt_single_gpu_config() noexcept {
    ThermalSustainConfig cfg{};

    // RX 7800 XT (Navi 32 / gfx1101, 263W TBP, hard hotspot throttle ~95-100 C)
    cfg.amd_gpu.present                     = true;
    cfg.amd_gpu.tdp_w                       = 263.0;
    cfg.amd_gpu.warm_hotspot_c              = 78.0;
    cfg.amd_gpu.hot_hotspot_c               = 86.0;
    cfg.amd_gpu.emergency_hotspot_c         = 93.0;
    cfg.amd_gpu.cliff_hotspot_c             = 100.0;
    cfg.amd_gpu.recover_warm_hotspot_c      = 72.0;
    cfg.amd_gpu.recover_hot_hotspot_c       = 80.0;
    cfg.amd_gpu.recover_emergency_hotspot_c = 87.0;
    cfg.amd_gpu.warm_edge_c                 = 68.0;
    cfg.amd_gpu.hot_edge_c                  = 76.0;
    cfg.amd_gpu.emergency_edge_c            = 84.0;
    cfg.amd_gpu.recover_warm_edge_c         = 62.0;
    cfg.amd_gpu.recover_hot_edge_c          = 70.0;
    cfg.amd_gpu.recover_emergency_edge_c    = 78.0;
    cfg.amd_gpu.warm_vram_c                 = 82.0;
    cfg.amd_gpu.hot_vram_c                  = 88.0;
    cfg.amd_gpu.emergency_vram_c            = 94.0;
    cfg.amd_gpu.recover_warm_vram_c         = 76.0;
    cfg.amd_gpu.recover_hot_vram_c          = 82.0;
    cfg.amd_gpu.recover_emergency_vram_c    = 88.0;
    cfg.amd_gpu.edge_to_hotspot_offset_c    = 12.0;

    // Optional RTX 3060 (absent in single-GPU preset)
    cfg.nvidia_gpu.present                     = false;
    cfg.nvidia_gpu.tdp_w                       = 170.0;
    cfg.nvidia_gpu.warm_hotspot_c              = 74.0;
    cfg.nvidia_gpu.hot_hotspot_c               = 82.0;
    cfg.nvidia_gpu.emergency_hotspot_c         = 89.0;
    cfg.nvidia_gpu.cliff_hotspot_c             = 95.0;
    cfg.nvidia_gpu.recover_warm_hotspot_c      = 68.0;
    cfg.nvidia_gpu.recover_hot_hotspot_c       = 76.0;
    cfg.nvidia_gpu.recover_emergency_hotspot_c = 83.0;
    cfg.nvidia_gpu.warm_edge_c                 = 66.0;
    cfg.nvidia_gpu.hot_edge_c                  = 74.0;
    cfg.nvidia_gpu.emergency_edge_c            = 81.0;
    cfg.nvidia_gpu.recover_warm_edge_c         = 60.0;
    cfg.nvidia_gpu.recover_hot_edge_c          = 68.0;
    cfg.nvidia_gpu.recover_emergency_edge_c    = 75.0;
    cfg.nvidia_gpu.warm_vram_c                 = 82.0;
    cfg.nvidia_gpu.hot_vram_c                  = 88.0;
    cfg.nvidia_gpu.emergency_vram_c            = 94.0;
    cfg.nvidia_gpu.recover_warm_vram_c         = 76.0;
    cfg.nvidia_gpu.recover_hot_vram_c          = 82.0;
    cfg.nvidia_gpu.recover_emergency_vram_c    = 88.0;
    cfg.nvidia_gpu.edge_to_hotspot_offset_c    = 10.0;

    // Ryzen 7 9700X (Zen 5, 65W TDP / 88W PPT, TJmax 95 C)
    cfg.zen5_cpu.present                     = true;
    cfg.zen5_cpu.tdp_w                       = 88.0;
    cfg.zen5_cpu.warm_hotspot_c              = 76.0;
    cfg.zen5_cpu.hot_hotspot_c               = 84.0;
    cfg.zen5_cpu.emergency_hotspot_c         = 91.0;
    cfg.zen5_cpu.cliff_hotspot_c             = 95.0;
    cfg.zen5_cpu.recover_warm_hotspot_c      = 70.0;
    cfg.zen5_cpu.recover_hot_hotspot_c       = 78.0;
    cfg.zen5_cpu.recover_emergency_hotspot_c = 85.0;
    cfg.zen5_cpu.warm_edge_c                 = 74.0;
    cfg.zen5_cpu.hot_edge_c                  = 82.0;
    cfg.zen5_cpu.emergency_edge_c            = 89.0;
    cfg.zen5_cpu.recover_warm_edge_c         = 68.0;
    cfg.zen5_cpu.recover_hot_edge_c          = 76.0;
    cfg.zen5_cpu.recover_emergency_edge_c    = 83.0;
    cfg.zen5_cpu.edge_to_hotspot_offset_c    = 0.0;

    return cfg;
}

// Preset: RX 7800 XT (263W) + RTX 3060 (170W) + Ryzen 7 9700X (88W), dual-GPU.
inline ThermalSustainConfig make_rx7800xt_rtx3060_dual_gpu_config() noexcept {
    ThermalSustainConfig cfg = make_rx7800xt_single_gpu_config();
    cfg.nvidia_gpu.present = true;
    return cfg;
}

class ThermalSustainGovernor {
public:
    explicit ThermalSustainGovernor(
        const ThermalSustainConfig& config = make_rx7800xt_single_gpu_config()) noexcept
        : cfg_(sanitize_config(config)) {
        reset();
    }

    const ThermalSustainConfig& config() const noexcept { return cfg_; }
    const ThermalSustainStats& stats() const noexcept { return stats_; }

    void reset() noexcept {
        amd_state_    = make_initial_state(ThermalDeviceRole::PrimaryAmdGpu,
                                           cfg_.amd_gpu.present);
        nvidia_state_ = make_initial_state(ThermalDeviceRole::SecondaryNvidiaGpu,
                                           cfg_.nvidia_gpu.present);
        cpu_state_    = make_initial_state(ThermalDeviceRole::HostZen5Cpu,
                                           cfg_.zen5_cpu.present);
        stats_        = ThermalSustainStats{};
    }

    // Main closed-loop update step. Always runs the governor logic regardless
    // of STRATA_THERMAL_SUSTAIN_GOV so callers and tests can drive it directly.
    ThermalSustainAction update(const SystemThermalTelemetry& telemetry) noexcept {
        ++stats_.updates;

        update_device(telemetry.amd_gpu, cfg_.amd_gpu, amd_state_);
        update_device(telemetry.nvidia_gpu, cfg_.nvidia_gpu, nvidia_state_);
        update_device(telemetry.zen5_cpu, cfg_.zen5_cpu, cpu_state_);

        ThermalSustainAction action{};
        action.governor_active = true;
        action.amd_state       = amd_state_;
        action.nvidia_state    = nvidia_state_;
        action.cpu_state       = cpu_state_;

        // System thermal band is driven primarily by the hottest active compute
        // device (primary GPU, secondary GPU if present, or CPU).
        ThermalBand worst_band = ThermalBand::Nominal;
        double worst_progress  = 0.0;
        auto consider_device = [&](const DeviceThermalState& st) noexcept {
            if (!st.present || !st.sensor_valid) {
                return;
            }
            if (static_cast<uint8_t>(st.band) > static_cast<uint8_t>(worst_band)) {
                worst_band     = st.band;
                worst_progress = st.band_progress;
            } else if (st.band == worst_band && st.band_progress > worst_progress) {
                worst_progress = st.band_progress;
            }
        };
        consider_device(amd_state_);
        consider_device(nvidia_state_);
        consider_device(cpu_state_);

        action.system_band = worst_band;
        compute_knobs(worst_band, worst_progress, action);
        action.offload = compute_offload_bias();

        if (action.offload.offload_to_nvidia_bias > 0.0 ||
            action.offload.offload_to_amd_bias > 0.0 ||
            action.offload.offload_to_cpu_bias > 0.0) {
            ++stats_.offload_shifts;
        }
        return action;
    }

    // Env-gated entry point: when STRATA_THERMAL_SUSTAIN_GOV is OFF, returns
    // an unthrottled Nominal pass-through action without mutating state.
    ThermalSustainAction evaluate_if_enabled(
        const SystemThermalTelemetry& telemetry) noexcept {
        if (!thermal_sustain_gov_enabled()) {
            return make_passthrough_action();
        }
        return update(telemetry);
    }

    ThermalSustainAction make_passthrough_action() const noexcept {
        ThermalSustainAction action{};
        action.governor_active      = false;
        action.system_band          = ThermalBand::Nominal;
        action.prefill_chunk_tokens = cfg_.baseline.prefill_chunk_tokens;
        action.spec_draft_depth     = cfg_.baseline.spec_draft_depth;
        action.inter_step_pace_us   = cfg_.baseline.base_inter_step_pace_us;
        action.throughput_scale     = 1.0;
        action.amd_state            = amd_state_;
        action.nvidia_state         = nvidia_state_;
        action.cpu_state            = cpu_state_;
        action.offload              = compute_nominal_shares();
        return action;
    }

private:
    static ThermalSustainConfig sanitize_config(ThermalSustainConfig cfg) noexcept {
        cfg.amd_gpu    = detail_thermal_sustain::sanitize_device_limits(cfg.amd_gpu, 263.0);
        cfg.nvidia_gpu = detail_thermal_sustain::sanitize_device_limits(cfg.nvidia_gpu, 170.0);
        cfg.zen5_cpu   = detail_thermal_sustain::sanitize_device_limits(cfg.zen5_cpu, 88.0);
        cfg.baseline   = detail_thermal_sustain::sanitize_baseline(cfg.baseline);
        if (cfg.min_recovery_samples == 0U) {
            cfg.min_recovery_samples = 1U;
        }
        cfg.max_nvidia_offload_bias =
            std::clamp(std::isfinite(cfg.max_nvidia_offload_bias)
                           ? cfg.max_nvidia_offload_bias
                           : 0.45,
                       0.0, 0.85);
        cfg.max_amd_offload_bias =
            std::clamp(std::isfinite(cfg.max_amd_offload_bias)
                           ? cfg.max_amd_offload_bias
                           : 0.45,
                       0.0, 0.85);
        cfg.max_cpu_offload_bias =
            std::clamp(std::isfinite(cfg.max_cpu_offload_bias)
                           ? cfg.max_cpu_offload_bias
                           : 0.25,
                       0.0, 0.50);
        cfg.min_headroom_delta =
            std::clamp(std::isfinite(cfg.min_headroom_delta)
                           ? cfg.min_headroom_delta
                           : 0.08,
                       0.0, 0.50);
        return cfg;
    }

    static DeviceThermalState make_initial_state(ThermalDeviceRole role,
                                                 bool present) noexcept {
        DeviceThermalState st{};
        st.role             = role;
        st.present          = present;
        st.sensor_valid     = false;
        st.band             = ThermalBand::Nominal;
        st.effective_temp_c = 0.0;
        st.thermal_headroom = present ? 1.0 : 0.0;
        st.band_progress    = 0.0;
        st.power_ratio      = 0.0;
        st.cool_streak      = 0U;
        return st;
    }

    // Evaluates instantaneous upper-trigger band from valid sensor channels.
    static ThermalBand trigger_band_for_device(const DeviceThermalTelemetry& tel,
                                               const ThermalDeviceLimits& lim,
                                               double& out_eff_temp_c,
                                               double& out_power_ratio,
                                               bool& out_any_valid,
                                               bool& out_has_temp) noexcept {
        using namespace detail_thermal_sustain;

        const bool has_hot  = is_valid_temp_c(tel.hotspot_temp_c);
        const bool has_edge = is_valid_temp_c(tel.edge_temp_c);
        const bool has_vram = is_valid_temp_c(tel.vram_temp_c);
        const bool has_pwr  = is_valid_power_w(tel.power_w);
        const bool has_fan  = is_valid_fan_pct(tel.fan_rpm_pct);

        out_has_temp    = has_hot || has_edge || has_vram;
        out_any_valid   = out_has_temp || has_pwr || has_fan;
        out_power_ratio = has_pwr ? (tel.power_w / lim.tdp_w) : 0.0;

        // Effective temperature for headroom and smooth intra-band interpolation.
        if (has_hot) {
            out_eff_temp_c = tel.hotspot_temp_c;
        } else if (has_edge) {
            out_eff_temp_c = tel.edge_temp_c + lim.edge_to_hotspot_offset_c;
        } else if (has_vram) {
            out_eff_temp_c = tel.vram_temp_c;
        } else {
            out_eff_temp_c = 0.0;
        }
        if (has_vram && tel.vram_temp_c > out_eff_temp_c) {
            // Map VRAM excess onto hotspot scale when VRAM is the hotter rail.
            const double vram_excess = tel.vram_temp_c - lim.warm_vram_c;
            const double mapped      = lim.warm_hotspot_c + vram_excess;
            if (mapped > out_eff_temp_c) {
                out_eff_temp_c = mapped;
            }
        }

        ThermalBand band = ThermalBand::Nominal;
        auto raise_to = [&](ThermalBand candidate) noexcept {
            if (static_cast<uint8_t>(candidate) > static_cast<uint8_t>(band)) {
                band = candidate;
            }
        };

        if (has_hot) {
            if (tel.hotspot_temp_c >= lim.emergency_hotspot_c) {
                raise_to(ThermalBand::EmergencyProtect);
            } else if (tel.hotspot_temp_c >= lim.hot_hotspot_c) {
                raise_to(ThermalBand::HotSustainedCap);
            } else if (tel.hotspot_temp_c >= lim.warm_hotspot_c) {
                raise_to(ThermalBand::WarmPreThrottle);
            }
        }
        if (has_edge) {
            if (tel.edge_temp_c >= lim.emergency_edge_c) {
                raise_to(ThermalBand::EmergencyProtect);
            } else if (tel.edge_temp_c >= lim.hot_edge_c) {
                raise_to(ThermalBand::HotSustainedCap);
            } else if (tel.edge_temp_c >= lim.warm_edge_c) {
                raise_to(ThermalBand::WarmPreThrottle);
            }
        }
        if (has_vram) {
            if (tel.vram_temp_c >= lim.emergency_vram_c) {
                raise_to(ThermalBand::EmergencyProtect);
            } else if (tel.vram_temp_c >= lim.hot_vram_c) {
                raise_to(ThermalBand::HotSustainedCap);
            } else if (tel.vram_temp_c >= lim.warm_vram_c) {
                raise_to(ThermalBand::WarmPreThrottle);
            }
        }
        if (has_fan) {
            if (tel.fan_rpm_pct >= lim.emergency_fan_pct) {
                raise_to(ThermalBand::EmergencyProtect);
            } else if (tel.fan_rpm_pct >= lim.hot_fan_pct) {
                raise_to(ThermalBand::HotSustainedCap);
            } else if (tel.fan_rpm_pct >= lim.warm_fan_pct) {
                raise_to(ThermalBand::WarmPreThrottle);
            }
        }
        if (has_pwr) {
            if (out_power_ratio >= lim.hot_power_ratio) {
                raise_to(ThermalBand::HotSustainedCap);
            } else if (out_power_ratio >= lim.warm_power_ratio) {
                raise_to(ThermalBand::WarmPreThrottle);
            }
        }
        return band;
    }

    // Returns true iff ALL valid sensor channels have cooled strictly below
    // the recovery threshold for stepping down from `current_band`.
    static bool can_recover_from(ThermalBand current_band,
                                 const DeviceThermalTelemetry& tel,
                                 const ThermalDeviceLimits& lim,
                                 double power_ratio) noexcept {
        using namespace detail_thermal_sustain;

        if (current_band == ThermalBand::Nominal) {
            return false;
        }
        const bool has_hot  = is_valid_temp_c(tel.hotspot_temp_c);
        const bool has_edge = is_valid_temp_c(tel.edge_temp_c);
        const bool has_vram = is_valid_temp_c(tel.vram_temp_c);
        const bool has_pwr  = is_valid_power_w(tel.power_w);
        const bool has_fan  = is_valid_fan_pct(tel.fan_rpm_pct);

        switch (current_band) {
            case ThermalBand::EmergencyProtect:
                if (has_hot  && tel.hotspot_temp_c > lim.recover_emergency_hotspot_c) return false;
                if (has_edge && tel.edge_temp_c    > lim.recover_emergency_edge_c)    return false;
                if (has_vram && tel.vram_temp_c    > lim.recover_emergency_vram_c)    return false;
                if (has_fan  && tel.fan_rpm_pct    > lim.recover_emergency_fan_pct)   return false;
                return true;

            case ThermalBand::HotSustainedCap:
                if (has_hot  && tel.hotspot_temp_c > lim.recover_hot_hotspot_c) return false;
                if (has_edge && tel.edge_temp_c    > lim.recover_hot_edge_c)    return false;
                if (has_vram && tel.vram_temp_c    > lim.recover_hot_vram_c)    return false;
                if (has_fan  && tel.fan_rpm_pct    > lim.recover_hot_fan_pct)   return false;
                if (has_pwr  && power_ratio        > lim.recover_hot_power_ratio) return false;
                return true;

            case ThermalBand::WarmPreThrottle:
                if (has_hot  && tel.hotspot_temp_c > lim.recover_warm_hotspot_c) return false;
                if (has_edge && tel.edge_temp_c    > lim.recover_warm_edge_c)    return false;
                if (has_vram && tel.vram_temp_c    > lim.recover_warm_vram_c)    return false;
                if (has_fan  && tel.fan_rpm_pct    > lim.recover_warm_fan_pct)   return false;
                if (has_pwr  && power_ratio        > lim.recover_warm_power_ratio) return false;
                return true;

            case ThermalBand::Nominal:
                return false;
        }
        return false;
    }

    static double compute_band_progress(ThermalBand band,
                                        double eff_temp_c,
                                        const ThermalDeviceLimits& lim,
                                        bool has_temp) noexcept {
        using namespace detail_thermal_sustain;
        if (!has_temp || !std::isfinite(eff_temp_c)) {
            return 0.0;
        }
        switch (band) {
            case ThermalBand::Nominal:
                return 0.0;
            case ThermalBand::WarmPreThrottle:
                return clamp_unit((eff_temp_c - lim.warm_hotspot_c) /
                                  std::max(1.0, lim.hot_hotspot_c - lim.warm_hotspot_c));
            case ThermalBand::HotSustainedCap:
                return clamp_unit((eff_temp_c - lim.hot_hotspot_c) /
                                  std::max(1.0, lim.emergency_hotspot_c - lim.hot_hotspot_c));
            case ThermalBand::EmergencyProtect:
                return clamp_unit((eff_temp_c - lim.emergency_hotspot_c) /
                                  std::max(1.0, lim.cliff_hotspot_c - lim.emergency_hotspot_c));
        }
        return 0.0;
    }

    static double compute_headroom(double eff_temp_c,
                                   const ThermalDeviceLimits& lim,
                                   bool sensor_valid,
                                   bool has_temp) noexcept {
        using namespace detail_thermal_sustain;
        if (!sensor_valid) {
            return 1.0;
        }
        if (!has_temp) {
            // Only power/fan sensors were provided; estimate moderate headroom.
            return 0.75;
        }
        constexpr double kAmbientFloorC = 45.0;
        const double span = std::max(10.0, lim.cliff_hotspot_c - kAmbientFloorC);
        return clamp_unit((lim.cliff_hotspot_c - eff_temp_c) / span);
    }

    void update_device(const DeviceThermalTelemetry& tel,
                       const ThermalDeviceLimits& lim,
                       DeviceThermalState& state) noexcept {
        state.present = lim.present;
        if (!lim.present) {
            state.sensor_valid     = false;
            state.band             = ThermalBand::Nominal;
            state.effective_temp_c = 0.0;
            state.thermal_headroom = 0.0;
            state.band_progress    = 0.0;
            state.power_ratio      = 0.0;
            state.cool_streak      = 0U;
            return;
        }

        double eff_temp_c  = 0.0;
        double power_ratio = 0.0;
        bool   any_valid   = false;
        bool   has_temp    = false;
        const ThermalBand instant_band =
            trigger_band_for_device(tel, lim, eff_temp_c, power_ratio, any_valid, has_temp);

        if (!any_valid) {
            // Missing or NaN/Inf telemetry: safe Nominal fallback.
            ++stats_.invalid_sensor_fallbacks;
            state.sensor_valid     = false;
            state.band             = ThermalBand::Nominal;
            state.effective_temp_c = 0.0;
            state.thermal_headroom = 1.0;
            state.band_progress    = 0.0;
            state.power_ratio      = 0.0;
            state.cool_streak      = 0U;
            return;
        }

        state.sensor_valid     = true;
        state.effective_temp_c = eff_temp_c;
        state.power_ratio      = power_ratio;

        const ThermalBand prev_band = state.band;
        if (static_cast<uint8_t>(instant_band) > static_cast<uint8_t>(prev_band)) {
            // Escalate proactively before hitting hard thermal limits.
            state.band        = instant_band;
            state.cool_streak = 0U;
            ++stats_.escalations;
        } else if (static_cast<uint8_t>(instant_band) < static_cast<uint8_t>(prev_band)) {
            // Require cooling below hysteresis recovery threshold to step down.
            if (can_recover_from(prev_band, tel, lim, power_ratio)) {
                ++state.cool_streak;
                if (state.cool_streak >= cfg_.min_recovery_samples) {
                    if (cfg_.stepwise_recovery) {
                        state.band = static_cast<ThermalBand>(
                            static_cast<uint8_t>(prev_band) - 1U);
                    } else {
                        ThermalBand next_band = static_cast<ThermalBand>(
                            static_cast<uint8_t>(prev_band) - 1U);
                        while (static_cast<uint8_t>(next_band) >
                                   static_cast<uint8_t>(instant_band) &&
                               can_recover_from(next_band, tel, lim, power_ratio)) {
                            next_band = static_cast<ThermalBand>(
                                static_cast<uint8_t>(next_band) - 1U);
                        }
                        state.band = next_band;
                    }
                    state.cool_streak = 0U;
                    ++stats_.recoveries;
                } else {
                    ++stats_.hysteresis_holds;
                }
            } else {
                // Still inside hysteresis deadband: hold current band cleanly.
                state.cool_streak = 0U;
                ++stats_.hysteresis_holds;
            }
        } else {
            state.cool_streak = 0U;
        }

        state.band_progress    = compute_band_progress(state.band, eff_temp_c, lim, has_temp);
        state.thermal_headroom = compute_headroom(eff_temp_c, lim, true, has_temp);
    }

    void compute_knobs(ThermalBand band,
                       double progress,
                       ThermalSustainAction& action) const noexcept {
        using namespace detail_thermal_sustain;
        const auto& b = cfg_.baseline;

        const double base_tok = static_cast<double>(b.prefill_chunk_tokens);
        const double min_tok  = static_cast<double>(b.min_prefill_chunk_tokens);
        const double warm_hi  = std::max(min_tok, base_tok * 0.75);  // 1536 for 2048
        const double warm_lo  = std::max(min_tok, base_tok * 0.50);  // 1024 for 2048
        const double hot_lo   = std::max(min_tok, base_tok * 0.25);  // 512 for 2048

        const double base_draft = static_cast<double>(b.spec_draft_depth);
        const double min_draft  = static_cast<double>(b.min_spec_draft_depth);
        const double warm_d_hi  = std::max(min_draft, base_draft * 0.75);  // 6 for 8
        const double warm_d_lo  = std::max(min_draft, base_draft * 0.50);  // 4 for 8
        const double hot_d_lo   = std::max(min_draft, base_draft * 0.25);  // 2 for 8

        const double base_pace  = static_cast<double>(b.base_inter_step_pace_us);
        const double warm_pace  = static_cast<double>(b.warm_inter_step_pace_us);
        const double hot_pace   = static_cast<double>(b.hot_inter_step_pace_us);
        const double emerg_pace = static_cast<double>(b.emergency_step_pace_us);

        double raw_tok   = base_tok;
        double raw_draft = base_draft;
        double raw_pace  = base_pace;
        double scale     = 1.0;

        switch (band) {
            case ThermalBand::Nominal:
                raw_tok   = base_tok;
                raw_draft = base_draft;
                raw_pace  = base_pace;
                scale     = 1.0;
                break;

            case ThermalBand::WarmPreThrottle:
                raw_tok   = lerp(warm_hi, warm_lo, progress);
                raw_draft = lerp(warm_d_hi, warm_d_lo, progress);
                raw_pace  = lerp(base_pace + (warm_pace - base_pace) * 0.20,
                                 warm_pace, progress);
                scale     = lerp(0.92, 0.80, progress);
                break;

            case ThermalBand::HotSustainedCap:
                raw_tok   = lerp(warm_lo, hot_lo, progress);
                raw_draft = lerp(warm_d_lo, hot_d_lo, progress);
                raw_pace  = lerp(warm_pace, hot_pace, progress);
                scale     = lerp(0.78, 0.62, progress);
                break;

            case ThermalBand::EmergencyProtect:
                raw_tok   = lerp(hot_lo, min_tok, progress);
                raw_draft = lerp(hot_d_lo, min_draft, progress);
                raw_pace  = lerp(hot_pace, emerg_pace, progress);
                scale     = lerp(0.58, 0.45, progress);
                break;
        }

        action.prefill_chunk_tokens = quantize_tokens(
            raw_tok, b.min_prefill_chunk_tokens, b.prefill_chunk_tokens,
            b.prefill_chunk_align);
        action.spec_draft_depth = static_cast<uint32_t>(std::clamp(
            static_cast<int64_t>(std::llround(raw_draft)),
            static_cast<int64_t>(b.min_spec_draft_depth),
            static_cast<int64_t>(b.spec_draft_depth)));
        action.inter_step_pace_us = static_cast<uint32_t>(std::clamp(
            static_cast<int64_t>(std::llround(raw_pace)),
            static_cast<int64_t>(b.base_inter_step_pace_us),
            static_cast<int64_t>(b.emergency_step_pace_us)));
        action.throughput_scale = std::clamp(scale, 0.40, 1.0);
    }

    ThermalOffloadBias compute_nominal_shares() const noexcept {
        ThermalOffloadBias out{};
        if (cfg_.amd_gpu.present && cfg_.nvidia_gpu.present) {
            out.amd_share               = 0.65;
            out.nvidia_share            = 0.30;
            out.cpu_share               = cfg_.zen5_cpu.present ? 0.05 : 0.0;
            if (!cfg_.zen5_cpu.present) {
                out.amd_share    = 0.68;
                out.nvidia_share = 0.32;
            }
            out.recommended_cold_target = ThermalDeviceRole::PrimaryAmdGpu;
        } else if (cfg_.amd_gpu.present) {
            out.amd_share               = cfg_.zen5_cpu.present ? 0.92 : 1.0;
            out.nvidia_share            = 0.0;
            out.cpu_share               = cfg_.zen5_cpu.present ? 0.08 : 0.0;
            out.recommended_cold_target = ThermalDeviceRole::PrimaryAmdGpu;
        } else if (cfg_.nvidia_gpu.present) {
            out.amd_share               = 0.0;
            out.nvidia_share            = cfg_.zen5_cpu.present ? 0.92 : 1.0;
            out.cpu_share               = cfg_.zen5_cpu.present ? 0.08 : 0.0;
            out.recommended_cold_target = ThermalDeviceRole::SecondaryNvidiaGpu;
        } else {
            out.amd_share               = 0.0;
            out.nvidia_share            = 0.0;
            out.cpu_share               = 1.0;
            out.recommended_cold_target = ThermalDeviceRole::HostZen5Cpu;
        }
        return out;
    }

    ThermalOffloadBias compute_offload_bias() const noexcept {
        using namespace detail_thermal_sustain;

        ThermalOffloadBias out = compute_nominal_shares();

        const bool has_amd = cfg_.amd_gpu.present;
        const bool has_nv  = cfg_.nvidia_gpu.present;
        const bool has_cpu = cfg_.zen5_cpu.present;

        const double amd_hr = has_amd ? amd_state_.thermal_headroom : 0.0;
        const double nv_hr  = has_nv  ? nvidia_state_.thermal_headroom : 0.0;
        const double cpu_hr = has_cpu ? cpu_state_.thermal_headroom : 0.0;

        // 1. Cross-GPU bidirectional thermal offload when both RX 7800 XT and
        //    RTX 3060 are present.
        if (has_amd && has_nv) {
            const double amd_hotter_delta = nv_hr - amd_hr;
            const double nv_hotter_delta  = amd_hr - nv_hr;

            if (amd_hotter_delta > cfg_.min_headroom_delta &&
                amd_state_.band != ThermalBand::Nominal) {
                const double intensity = clamp_unit(
                    (amd_hotter_delta - cfg_.min_headroom_delta) / 0.45);
                out.offload_to_nvidia_bias = cfg_.max_nvidia_offload_bias * intensity;
                const double shift = std::min(out.offload_to_nvidia_bias,
                                              out.amd_share * 0.65);
                out.amd_share    -= shift;
                out.nvidia_share += shift;
            } else if (nv_hotter_delta > cfg_.min_headroom_delta &&
                       nvidia_state_.band != ThermalBand::Nominal) {
                const double intensity = clamp_unit(
                    (nv_hotter_delta - cfg_.min_headroom_delta) / 0.45);
                out.offload_to_amd_bias = cfg_.max_amd_offload_bias * intensity;
                const double shift = std::min(out.offload_to_amd_bias,
                                              out.nvidia_share * 0.85);
                out.nvidia_share -= shift;
                out.amd_share    += shift;
            }
        }

        // 2. GPU -> Ryzen 7 9700X cold-work offload when GPU(s) are warm/hot
        //    and Zen 5 has meaningful thermal headroom.
        if (has_cpu && cpu_state_.band == ThermalBand::Nominal) {
            const bool amd_warm = has_amd && amd_state_.band != ThermalBand::Nominal;
            const bool nv_warm  = has_nv  && nvidia_state_.band != ThermalBand::Nominal;
            const bool gpus_pressured =
                (has_amd && has_nv) ? (amd_warm && nv_warm) : (amd_warm || nv_warm);
            const bool single_gpu_hot =
                (has_amd && !has_nv && amd_warm) || (!has_amd && has_nv && nv_warm);

            if (gpus_pressured || single_gpu_hot) {
                const double gpu_hr =
                    (has_amd && has_nv) ? std::min(amd_hr, nv_hr)
                                        : (has_amd ? amd_hr : nv_hr);
                const double cpu_adv = cpu_hr - gpu_hr;
                if (cpu_adv > cfg_.min_headroom_delta) {
                    const double intensity = clamp_unit(
                        (cpu_adv - cfg_.min_headroom_delta) / 0.45);
                    out.offload_to_cpu_bias = cfg_.max_cpu_offload_bias * intensity;
                    const double shift = out.offload_to_cpu_bias;
                    const double gpu_sum = out.amd_share + out.nvidia_share;
                    if (gpu_sum > 1e-9) {
                        const double actual_shift = std::min(shift, gpu_sum * 0.40);
                        out.amd_share    -= actual_shift * (out.amd_share / gpu_sum);
                        out.nvidia_share -= actual_shift * (out.nvidia_share / gpu_sum);
                        out.cpu_share    += actual_shift;
                    }
                }
            }
        }

        // Hard single-GPU safety invariant: absent RTX 3060 NEVER gets work.
        if (!has_nv) {
            out.nvidia_share           = 0.0;
            out.offload_to_nvidia_bias = 0.0;
        }
        if (!has_amd) {
            out.amd_share           = 0.0;
            out.offload_to_amd_bias = 0.0;
        }
        if (!has_cpu) {
            out.cpu_share           = 0.0;
            out.offload_to_cpu_bias = 0.0;
        }

        // Normalize shares cleanly to sum to 1.0.
        const double total = out.amd_share + out.nvidia_share + out.cpu_share;
        if (total > 1e-9) {
            out.amd_share    /= total;
            out.nvidia_share /= total;
            out.cpu_share    /= total;
        } else {
            out.amd_share    = has_amd ? 1.0 : 0.0;
            out.nvidia_share = (!has_amd && has_nv) ? 1.0 : 0.0;
            out.cpu_share    = (!has_amd && !has_nv) ? 1.0 : 0.0;
        }

        // Pick recommended cold-work offload target strictly among PRESENT devices.
        if (has_nv && out.offload_to_nvidia_bias > 0.0) {
            out.recommended_cold_target = ThermalDeviceRole::SecondaryNvidiaGpu;
        } else if (has_amd && out.offload_to_amd_bias > 0.0) {
            out.recommended_cold_target = ThermalDeviceRole::PrimaryAmdGpu;
        } else if (has_cpu && out.offload_to_cpu_bias > 0.0) {
            out.recommended_cold_target = ThermalDeviceRole::HostZen5Cpu;
        } else if (has_amd) {
            out.recommended_cold_target = ThermalDeviceRole::PrimaryAmdGpu;
        } else if (has_nv) {
            out.recommended_cold_target = ThermalDeviceRole::SecondaryNvidiaGpu;
        } else {
            out.recommended_cold_target = ThermalDeviceRole::HostZen5Cpu;
        }

        return out;
    }

    ThermalSustainConfig cfg_{};
    DeviceThermalState   amd_state_{};
    DeviceThermalState   nvidia_state_{};
    DeviceThermalState   cpu_state_{};
    ThermalSustainStats  stats_{};
};

}  // namespace strata::core
