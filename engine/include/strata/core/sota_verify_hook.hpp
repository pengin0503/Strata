#pragma once
#ifndef STRATA_CORE_SOTA_VERIFY_HOOK_HPP
#define STRATA_CORE_SOTA_VERIFY_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_verify_hook.hpp
//
// Pack 24 Lane 8:
// Safe, host-guarded, default-OFF SOTA execution-loop hook for
// `engine/src/core/verify.cpp` / `verify_runtime.inl`.
//
// Bridges three SOTA runtime control modules:
//   1. entropy_adaptive_spec_depth.hpp (STRATA_ENTROPY_SPEC_DEPTH)
//   2. spec_kv_cow_rollback.hpp        (STRATA_SPEC_KV_COW_ROLLBACK)
//   3. thermal_sustain_governor.hpp    (STRATA_THERMAL_SUSTAIN_GOV)
// plus master autopilot opt-in         (STRATA_SOTA_AUTOPILOT).
//
// Hard Invariants (fail-closed):
//   - Default OFF: `sota_verify_hook_active()` is strictly false when all
//     toggles are unset or "0" (0 heap allocations, 0 stderr output, no-op).
//   - Dynamic env reads on every call (never static-cached).
//   - 0-SSD PASS: zero SSD KV spill; zero-copy CoW pointer promotion only.
//   - FP8 rejected: STRATA_KV_FP8 != 0 or FP8 request forces fail-closed OFF.
//   - STRATA_HC_Q8 == 0 and GDN linear-only preserved.
//   - Host-only C++20 header-only: guarded against __CUDA_ARCH__ and
//     __HIP_DEVICE_COMPILE__ for both HIP gfx1101 and CUDA sm_86 builds.

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/entropy_adaptive_spec_depth.hpp"
#include "strata/core/spec_kv_cow_rollback.hpp"
#include "strata/core/thermal_sustain_governor.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace strata::core {

inline constexpr const char* kEnvSotaVerifyAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaVerifyCowRollback = "STRATA_SPEC_KV_COW_ROLLBACK";
inline constexpr const char* kEnvSotaVerifyThermalGov = "STRATA_THERMAL_SUSTAIN_GOV";
inline constexpr const char* kEnvSotaVerifyKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaVerifyHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaVerifyAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaVerifyGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

namespace sota_verify_hook_detail {

inline const char* read_env_cstr(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw;
}

inline bool is_exact_one(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool is_explicit_zero(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline bool is_zero_or_unset(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline double clamp_finite(double v, double lo, double hi, double fallback) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return std::clamp(v, lo, hi);
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

}  // namespace sota_verify_hook_detail

// ============================================================================
// Dynamic Effective Flags & Hard Invariant Guards
// ============================================================================

struct SotaVerifyEffectiveFlags {
    bool autopilot = false;
    bool entropy_spec_depth = false;
    bool spec_kv_cow_rollback = false;
    bool thermal_sustain_gov = false;

    [[nodiscard]] constexpr bool any_active() const noexcept {
        return entropy_spec_depth || spec_kv_cow_rollback || thermal_sustain_gov;
    }

    [[nodiscard]] constexpr std::uint32_t enabled_count() const noexcept {
        return static_cast<std::uint32_t>(entropy_spec_depth) +
               static_cast<std::uint32_t>(spec_kv_cow_rollback) +
               static_cast<std::uint32_t>(thermal_sustain_gov);
    }
};

static_assert(std::is_trivially_copyable_v<SotaVerifyEffectiveFlags>,
              "SotaVerifyEffectiveFlags must remain trivially copyable.");

// Dynamically reads STRATA_SOTA_AUTOPILOT and the three verify-loop STRATA_*
// toggles on every call (never static-cached). Strictly all-false by default.
[[nodiscard]] inline SotaVerifyEffectiveFlags sota_verify_read_effective_flags() noexcept {
    SotaVerifyEffectiveFlags flags{};
    flags.autopilot = sota_verify_hook_detail::is_exact_one(kEnvSotaVerifyAutopilot);
    flags.entropy_spec_depth =
        entropy_spec_depth_enabled() ||
        (flags.autopilot && !sota_verify_hook_detail::is_explicit_zero(kEnvEntropySpecDepth));
    flags.spec_kv_cow_rollback =
        spec_kv_cow_rollback_enabled() ||
        (flags.autopilot && !sota_verify_hook_detail::is_explicit_zero(kEnvSotaVerifyCowRollback));
    flags.thermal_sustain_gov =
        thermal_sustain_gov_enabled() ||
        (flags.autopilot && !sota_verify_hook_detail::is_explicit_zero(kEnvSotaVerifyThermalGov));
    return flags;
}

// Returns true ONLY when at least one of STRATA_ENTROPY_SPEC_DEPTH,
// STRATA_SPEC_KV_COW_ROLLBACK, STRATA_THERMAL_SUSTAIN_GOV, or
// STRATA_SOTA_AUTOPILOT is enabled. Strictly false by default.
[[nodiscard]] inline bool sota_verify_hook_active() noexcept {
    return sota_verify_read_effective_flags().any_active();
}

// Fail-closed invariant verification:
//   - Rejects FP8 KV cache (request_fp8_kv or STRATA_KV_FP8 != 0)
//   - Enforces 0-SSD PASS (request_ssd_spill or STRATA_ALLOW_SSD_KV_SPILL != 0)
//   - Rejects HC_Q8 and unsafe GDN quantization
[[nodiscard]] inline bool sota_verify_invariants_ok(
    bool request_fp8_kv = false,
    bool request_ssd_spill = false,
    bool request_gdn_quant = false) noexcept {
    if (request_fp8_kv || request_ssd_spill || request_gdn_quant) {
        return false;
    }
    if constexpr (!kSpecKvCowRollbackZeroSsdPass) {
        return false;
    }
    return sota_verify_hook_detail::is_zero_or_unset(kEnvSotaVerifyKvFp8) &&
           sota_verify_hook_detail::is_zero_or_unset(kEnvSotaVerifyHcQ8) &&
           sota_verify_hook_detail::is_zero_or_unset(kEnvSotaVerifyAllowSsdKvSpill) &&
           sota_verify_hook_detail::is_zero_or_unset(kEnvSotaVerifyGdnQuantUnsafe);
}

// ============================================================================
// Zero-Allocation POD Step Plan Input & Output
// ============================================================================

struct SotaVerifyStepInput {
    std::uint32_t window_t = 1u;
    std::int64_t pos0 = 0;
    std::uint32_t baseline_depth = 4u;
    std::uint32_t baseline_beam_width = 1u;
    std::uint32_t kv_free_slots = 0u;

    // Optional host-side draft logit row for Wave32 entropy estimation.
    const float* draft_logits = nullptr;
    std::size_t vocab_size = 0u;
    double temperature = 1.0;

    // Fallback scalar entropy/confidence metrics when draft_logits == nullptr.
    double token_entropy_nats = 1.0;
    double top1_prob = 0.70;
    double top1_top2_margin = 0.40;

    bool has_secondary_gpu = false;
    bool request_fp8_kv = false;
    bool request_ssd_spill = false;
    bool request_gdn_quant = false;

    SystemThermalTelemetry thermal_telemetry{};
};

struct SotaVerifyStepPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_enforced = true;
    bool fp8_rejected = true;

    bool entropy_adaptive_active = false;
    bool cow_rollback_active = false;
    bool thermal_governor_active = false;
    bool thermal_throttle_active = false;
    bool cow_depth_clamped_for_slots = false;

    std::uint32_t target_depth = 4u;
    std::uint32_t target_beam_width = 1u;
    std::uint32_t verify_node_budget = 4u;
    std::uint32_t cow_max_draft_nodes = 0u;
    std::uint64_t cow_kv_bytes_copied = 0ULL;  // Hard invariant: strictly 0
    std::uint32_t inter_step_pace_us = 0u;

    double throughput_scale = 1.0;
    double expected_accepted_tokens = 1.0;

    EntropySpecRegime entropy_regime = EntropySpecRegime::BalancedAdaptive;
    ThermalBand thermal_band = ThermalBand::Nominal;
};

static_assert(std::is_trivially_copyable_v<SotaVerifyStepPlan>,
              "SotaVerifyStepPlan must remain a trivially copyable POD struct.");

// Computes a host-only SOTA verification step plan bridging:
//   - EntropyAdaptiveSpecController
//   - SpecKvCowRollbackManager (0-SSD PASS, 0-byte copy CoW invariant)
//   - ThermalSustainGovernor
//
// Guarantees:
//   - Zero heap allocations on both OFF and ON paths.
//   - Default OFF returns immediate baseline passthrough in a single branch.
//   - Fail-closed if FP8, SSD spill, HC_Q8, or GDN quant invariants fail.
[[nodiscard]] inline SotaVerifyStepPlan sota_verify_compute_step_plan(
    const SotaVerifyStepInput& input,
    EntropyAdaptiveSpecController* entropy_ctrl = nullptr,
    const SpecKvCowRollbackManager* cow_mgr = nullptr,
    ThermalSustainGovernor* thermal_gov = nullptr) noexcept {
    SotaVerifyStepPlan plan{};
    const std::uint32_t safe_base_depth =
        std::clamp(input.baseline_depth, kEntropySpecMinDepth, kEntropySpecMaxDepth);
    const std::uint32_t safe_base_beam =
        std::clamp(input.baseline_beam_width, kEntropySpecMinBeamWidth, kEntropySpecMaxBeamWidth);

    plan.target_depth = safe_base_depth;
    plan.target_beam_width = safe_base_beam;
    plan.verify_node_budget = std::clamp(
        safe_base_depth * safe_base_beam, 1u, kEntropySpecMaxVerifyNodeBudget);
    plan.zero_ssd_pass_enforced = kSpecKvCowRollbackZeroSsdPass;
    plan.fp8_rejected = true;
    plan.cow_kv_bytes_copied = 0ULL;

    const bool inv_ok = sota_verify_invariants_ok(
        input.request_fp8_kv, input.request_ssd_spill, input.request_gdn_quant);
    plan.invariants_ok = inv_ok;

    const SotaVerifyEffectiveFlags flags = sota_verify_read_effective_flags();
    if (!flags.any_active() || !inv_ok) {
        plan.active = false;
        return plan;
    }

    plan.active = true;

    // 1) Entropy-adaptive speculative depth & beam planning.
    if (flags.entropy_spec_depth) {
        EntropyAdaptiveSpecController local_ctrl{};
        EntropyAdaptiveSpecController& ctrl =
            (entropy_ctrl != nullptr) ? *entropy_ctrl : local_ctrl;

        DraftLogitEntropyMetrics metrics{};
        if (input.draft_logits != nullptr && input.vocab_size > 0u) {
            metrics = EntropyAdaptiveSpecController::compute_logit_entropy_wave32(
                input.draft_logits, input.vocab_size, input.temperature);
        } else {
            constexpr std::size_t kNominalVocab = 32000u;
            const double max_h = std::log(static_cast<double>(kNominalVocab));
            const double h = sota_verify_hook_detail::clamp_finite(
                input.token_entropy_nats, 0.0, max_h, 1.0);
            const double p1 = sota_verify_hook_detail::clamp_finite(
                input.top1_prob, 0.0, 1.0, 0.70);
            const double margin = sota_verify_hook_detail::clamp_finite(
                input.top1_top2_margin, 0.0, p1, 0.40);
            metrics.shannon_entropy = h;
            metrics.normalized_entropy = (max_h > 0.0) ? std::clamp(h / max_h, 0.0, 1.0) : 0.0;
            metrics.top1_prob = p1;
            metrics.top2_prob = std::max(0.0, p1 - margin);
            metrics.top1_top2_margin = margin;
            metrics.max_logit = 0.0;
            metrics.top1_index = 0;
            metrics.top2_index = 1;
            metrics.vocab_size = kNominalVocab;
            metrics.finite_count = kNominalVocab;
            metrics.status = EntropySpecNumericStatus::Ok;
            metrics.valid = true;
        }

        const EntropyAdaptiveSpecPlan eplan = ctrl.plan_step(metrics);
        plan.entropy_adaptive_active = true;
        plan.target_depth = eplan.target_depth;
        plan.target_beam_width = eplan.target_beam_width;
        plan.verify_node_budget = eplan.verify_node_budget;
        plan.expected_accepted_tokens = sota_verify_hook_detail::clamp_finite(
            eplan.expected_accepted_tokens, 0.0, static_cast<double>(kEntropySpecMaxDepth), 1.0);
        plan.entropy_regime = eplan.regime;
    }

    // 2) Speculative KV Copy-on-Write rollback capacity & zero-copy guard.
    if (flags.spec_kv_cow_rollback) {
        plan.cow_rollback_active = true;
        plan.cow_kv_bytes_copied = 0ULL;

        const bool has_valid_mgr = (cow_mgr != nullptr && cow_mgr->valid());
        std::uint32_t avail_slots = input.kv_free_slots;
        if (has_valid_mgr) {
            avail_slots = cow_mgr->free_slot_count();
            plan.cow_kv_bytes_copied = cow_mgr->stats().kv_bytes_copied;
        }

        if (has_valid_mgr || avail_slots > 0u) {
            plan.cow_max_draft_nodes = std::min(plan.verify_node_budget, avail_slots);
            if (plan.target_depth > avail_slots) {
                plan.target_depth = std::max<std::uint32_t>(kEntropySpecMinDepth, avail_slots);
                plan.cow_depth_clamped_for_slots = true;
            }
            if (avail_slots == 0u) {
                plan.verify_node_budget = 0u;
            } else {
                plan.verify_node_budget = std::min(
                    plan.verify_node_budget,
                    std::min(avail_slots, plan.target_depth * plan.target_beam_width));
            }
        } else {
            plan.cow_max_draft_nodes = plan.verify_node_budget;
        }
    }

    // 3) Thermal sustain governor proactive depth & pacing cap.
    if (flags.thermal_sustain_gov) {
        ThermalSustainGovernor local_gov(
            input.has_secondary_gpu
                ? make_rx7800xt_rtx3060_dual_gpu_config()
                : make_rx7800xt_single_gpu_config());
        ThermalSustainGovernor& gov =
            (thermal_gov != nullptr) ? *thermal_gov : local_gov;

        const ThermalSustainAction taction = gov.update(input.thermal_telemetry);
        plan.thermal_governor_active = true;
        plan.thermal_band = taction.system_band;
        plan.inter_step_pace_us = taction.inter_step_pace_us;
        plan.throughput_scale =
            sota_verify_hook_detail::clamp_finite(taction.throughput_scale, 0.0, 1.0, 1.0);
        plan.thermal_throttle_active = (taction.system_band != ThermalBand::Nominal);

        if (taction.spec_draft_depth >= kEntropySpecMinDepth) {
            plan.target_depth = std::max<std::uint32_t>(
                kEntropySpecMinDepth,
                std::min(plan.target_depth, taction.spec_draft_depth));
            plan.verify_node_budget =
                std::min(plan.verify_node_budget, plan.target_depth * plan.target_beam_width);
        }
    }

    return plan;
}

// ============================================================================
// Process-Wide One-Shot Telemetry Helper (Zero Allocation, Zero Output When OFF)
// ============================================================================

inline bool sota_verify_emit_telemetry_once(
    const char* tag = "verify",
    const SotaVerifyStepPlan* plan_ptr = nullptr,
    std::FILE* out = stderr) noexcept {
    auto& emitted = sota_verify_hook_detail::telemetry_emitted_flag();
    if (emitted.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!sota_verify_hook_active()) {
        return false;
    }
    bool expected = false;
    if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }

    const SotaVerifyStepPlan fallback_plan =
        (plan_ptr != nullptr) ? *plan_ptr : sota_verify_compute_step_plan(SotaVerifyStepInput{});
    const SotaVerifyStepPlan& plan = (plan_ptr != nullptr) ? *plan_ptr : fallback_plan;
    const SotaVerifyEffectiveFlags flags = sota_verify_read_effective_flags();
    const char* safe_tag = (tag != nullptr && tag[0] != '\0') ? tag : "verify";

    if (out != nullptr) {
        std::fprintf(
            out,
            "[strata-sota-verify] tag=%s active=%d invariants_ok=%d autopilot=%d "
            "entropy=%d cow=%d thermal=%d depth=%u beam=%u nodes=%u "
            "thermal_band=%s pace_us=%u scale=%.2f cow_copied=%llu "
            "0-SSD-PASS=%d fp8=REJECTED\n",
            safe_tag,
            plan.active ? 1 : 0,
            plan.invariants_ok ? 1 : 0,
            flags.autopilot ? 1 : 0,
            plan.entropy_adaptive_active ? 1 : 0,
            plan.cow_rollback_active ? 1 : 0,
            plan.thermal_governor_active ? 1 : 0,
            plan.target_depth,
            plan.target_beam_width,
            plan.verify_node_budget,
            thermal_band_name(plan.thermal_band),
            plan.inter_step_pace_us,
            plan.throughput_scale,
            static_cast<unsigned long long>(plan.cow_kv_bytes_copied),
            plan.zero_ssd_pass_enforced ? 1 : 0);
    }
    return true;
}

inline void sota_verify_reset_telemetry_once_for_test() noexcept {
    sota_verify_hook_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#endif  // STRATA_CORE_SOTA_VERIFY_HOOK_HPP
