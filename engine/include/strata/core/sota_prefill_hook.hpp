#pragma once
#ifndef STRATA_CORE_SOTA_PREFILL_HOOK_HPP
#define STRATA_CORE_SOTA_PREFILL_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_prefill_hook.hpp
//
// Pack 25 Lane 10:
// Safe, host-guarded, default-OFF SOTA execution-loop hook for prefill
// chunking, shared-prefix cascade attention, and WMMA tile dispatch.
//
// Bridges three SOTA core modules in namespace strata::core:
//   1. cascade_shared_prefix_attention.hpp (`STRATA_CASCADE_PREFIX_ATTN`)
//   2. chunked_prefill_scheduler.hpp       (`STRATA_CHUNKED_PREFILL_SCHED`)
//   3. rdna3_wmma_tile_planner.hpp         (`STRATA_RDNA3_WMMA_PLANNER`)
// plus master autopilot opt-in             (`STRATA_SOTA_AUTOPILOT`).
//
// Hardware targets supported:
//   - AMD Radeon RX 7800 XT (gfx1101, RDNA 3, Wave32, 60 CUs, 64 KiB LDS,
//     64 MiB MALL / 52 MiB safe cap, 14848 MiB safe HIP VRAM cap, WMMA 16x16x16)
//   - NVIDIA GeForce RTX 3060 (sm_86, Ampere, Warp32, 28 SMs, 100 KiB SMEM,
//     3 MiB L2, 11264 MiB safe VRAM cap, mma.sync.m16n8k16)
//   - Dual-GPU 28 GiB (RX 7800 XT + RTX 3060)
//
// Hard Invariants (fail-closed):
//   - Default OFF: `sota_prefill_hook_active()` is strictly false when all
//     toggles are unset or "0" (0 heap allocations, 0 stderr output, no-op).
//   - Dynamic env reads on every call (never static-cached).
//   - 0-SSD PASS: zero SSD spill/swap on hot path (`ssd_spill_bytes == 0`).
//   - STRATA_KV_FP8=0: FP8 KV cache & FP8 WMMA dtypes explicitly rejected.
//   - STRATA_HC_Q8=0: HC Q8 quantization explicitly rejected.
//   - GDN Linear-Only bypass: GDN linear recurrence layers bypass Cascade
//     attention (Softmax attention only); unsafe GDN quantization rejected.
//   - Host-only C++20 header-only: guarded against __CUDA_ARCH__ and
//     __HIP_DEVICE_COMPILE__ for both HIP gfx1101 and CUDA sm_86 builds.

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/cascade_shared_prefix_attention.hpp"
#include "strata/core/chunked_prefill_scheduler.hpp"
#include "strata/core/rdna3_wmma_tile_planner.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvSotaPrefillAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaPrefillCascade = "STRATA_CASCADE_PREFIX_ATTN";
inline constexpr const char* kEnvSotaPrefillChunked = "STRATA_CHUNKED_PREFILL_SCHED";
inline constexpr const char* kEnvSotaPrefillWmma = "STRATA_RDNA3_WMMA_PLANNER";

inline constexpr const char* kEnvSotaPrefillKvFp8 = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaPrefillHcQ8 = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaPrefillAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaPrefillZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kEnvSotaPrefillGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";
inline constexpr const char* kEnvSotaPrefillGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

inline constexpr std::uint32_t kSotaPrefillRx7800XtSafeVramMiB = kChunkedPrefillRx7800XtSafeHipCapMiB;  // 14848 MiB
inline constexpr std::uint32_t kSotaPrefillRtx3060SafeVramMiB = 11264u;                                // 11 GiB
inline constexpr std::uint32_t kSotaPrefillDualGpuSafeVramMiB =
    kSotaPrefillRx7800XtSafeVramMiB + kSotaPrefillRtx3060SafeVramMiB;  // 26112 MiB

enum class SotaPrefillTargetArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,
    Rtx3060Sm86 = 1,
    DualGpu28G = 2,
};

inline constexpr const char* sota_prefill_arch_name(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101:
            return "gfx1101";
        case SotaPrefillTargetArch::Rtx3060Sm86:
            return "sm_86";
        case SotaPrefillTargetArch::DualGpu28G:
            return "gfx1101+sm_86";
    }
    return "gfx1101";
}

namespace sota_prefill_hook_detail {

inline bool is_explicit_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline bool is_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline bool is_one_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0');
}

inline CascadeHardwareTarget to_cascade_target(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101:
            return CascadeHardwareTarget::Rx7800Xt;
        case SotaPrefillTargetArch::Rtx3060Sm86:
            return CascadeHardwareTarget::Rtx3060;
        case SotaPrefillTargetArch::DualGpu28G:
            return CascadeHardwareTarget::DualGpu28G;
    }
    return CascadeHardwareTarget::Rx7800Xt;
}

inline constexpr WmmaArchProfile to_wmma_arch(SotaPrefillTargetArch arch) noexcept {
    if (arch == SotaPrefillTargetArch::Rtx3060Sm86) {
        return WmmaArchProfile::rtx3060_sm86();
    }
    return WmmaArchProfile::rx7800xt_gfx1101();
}

inline constexpr std::uint32_t default_safe_vram_cap_mib(SotaPrefillTargetArch arch) noexcept {
    switch (arch) {
        case SotaPrefillTargetArch::Rx7800XtGfx1101:
            return kSotaPrefillRx7800XtSafeVramMiB;
        case SotaPrefillTargetArch::Rtx3060Sm86:
            return kSotaPrefillRtx3060SafeVramMiB;
        case SotaPrefillTargetArch::DualGpu28G:
            return kSotaPrefillDualGpuSafeVramMiB;
    }
    return kSotaPrefillRx7800XtSafeVramMiB;
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

}  // namespace sota_prefill_hook_detail

// ============================================================================
// Dynamic Effective Flags & Hard Invariant Guards
// ============================================================================

struct SotaPrefillEffectiveFlags {
    bool autopilot = false;
    bool cascade_prefix_attn = false;
    bool chunked_prefill_sched = false;
    bool rdna3_wmma_planner = false;

    [[nodiscard]] constexpr bool any_active() const noexcept {
        return autopilot || cascade_prefix_attn || chunked_prefill_sched || rdna3_wmma_planner;
    }

    [[nodiscard]] constexpr std::uint32_t enabled_count() const noexcept {
        return static_cast<std::uint32_t>(cascade_prefix_attn) +
               static_cast<std::uint32_t>(chunked_prefill_sched) +
               static_cast<std::uint32_t>(rdna3_wmma_planner);
    }
};

static_assert(std::is_trivially_copyable_v<SotaPrefillEffectiveFlags>,
              "SotaPrefillEffectiveFlags must remain trivially copyable.");

// Dynamically reads STRATA_SOTA_AUTOPILOT and the three prefill-loop STRATA_*
// toggles on every call (never static-cached). Strictly all-false by default.
[[nodiscard]] inline SotaPrefillEffectiveFlags sota_prefill_read_effective_flags() noexcept {
    SotaPrefillEffectiveFlags flags{};
    flags.autopilot = env_flag_enabled(kEnvSotaPrefillAutopilot);
    flags.cascade_prefix_attn =
        cascade_prefix_attn_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillCascade));
    flags.chunked_prefill_sched =
        chunked_prefill_sched_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillChunked));
    flags.rdna3_wmma_planner =
        rdna3_wmma_planner_enabled() ||
        (flags.autopilot && !sota_prefill_hook_detail::is_explicit_zero(kEnvSotaPrefillWmma));
    return flags;
}

// Returns true ONLY when at least one of STRATA_CASCADE_PREFIX_ATTN,
// STRATA_CHUNKED_PREFILL_SCHED, STRATA_RDNA3_WMMA_PLANNER, or
// STRATA_SOTA_AUTOPILOT is enabled. Strictly false by default.
[[nodiscard]] inline bool sota_prefill_hook_active() noexcept {
    return sota_prefill_read_effective_flags().any_active();
}

// Fail-closed invariant verification:
//   - Rejects FP8 KV cache / FP8 WMMA (request or STRATA_KV_FP8 != 0)
//   - Rejects HC_Q8 (request or STRATA_HC_Q8 != 0)
//   - Enforces 0-SSD PASS (rejects SSD spill or STRATA_ALLOW_SSD_KV_SPILL != 0 or STRATA_ZERO_SSD_PASS != 1)
//   - Enforces GDN Linear-Only (rejects unsafe GDN quant or STRATA_GDN_QUANT_UNSAFE != 0 or STRATA_GDN_LINEAR_ONLY != 1)
[[nodiscard]] inline bool sota_prefill_invariants_ok(
    bool request_fp8_kv = false,
    bool request_hc_q8 = false,
    bool request_ssd_spill = false,
    std::uint64_t ssd_spill_bytes = 0u,
    bool request_gdn_quant = false,
    CascadeKvDtype kv_dtype = CascadeKvDtype::Fp16,
    WmmaDType wmma_dtype = WmmaDType::FP16) noexcept {
    if (request_fp8_kv || is_fp8_kv_dtype(kv_dtype) || wmma_dtype_is_fp8(wmma_dtype)) {
        return false;
    }
    if (request_hc_q8 || request_ssd_spill || ssd_spill_bytes > 0u || request_gdn_quant) {
        return false;
    }
    if constexpr (!kChunkedPrefillZeroSsdPass) {
        return false;
    }
    return sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillKvFp8) &&
           sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillHcQ8) &&
           sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillAllowSsdKvSpill) &&
           sota_prefill_hook_detail::is_one_or_unset(kEnvSotaPrefillZeroSsdPass) &&
           sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillGdnQuantUnsafe) &&
           sota_prefill_hook_detail::is_one_or_unset(kEnvSotaPrefillGdnLinearOnly);
}

// ============================================================================
// Zero-Allocation POD Chunk Plan Input & Output
// ============================================================================

struct SotaPrefillChunkInput {
    std::uint64_t request_id = 1u;
    std::uint32_t prompt_tokens = 0u;
    std::uint32_t prefill_done_tokens = 0u;
    std::uint32_t active_decode_tokens = 0u;
    std::uint32_t requested_token_budget = kChunkedPrefillDefaultBudget;

    std::uint32_t vram_used_mib = 0u;
    std::uint32_t vram_cap_mib = 0u;  // 0 -> auto safe cap from target_arch
    std::uint32_t vram_safety_floor_mib = 512u;
    double kv_mib_per_token = 0.0625;

    // GEMM / Attention geometry
    std::uint64_t gemm_n = 4096u;
    std::uint64_t gemm_k = 4096u;
    std::uint32_t num_q_heads = 16u;
    std::uint32_t num_kv_heads = 2u;
    std::uint32_t head_dim = 128u;
    std::uint32_t page_align_tokens = 1u;
    std::uint32_t min_shared_tokens = 1u;

    SotaPrefillTargetArch target_arch = SotaPrefillTargetArch::Rx7800XtGfx1101;
    CascadeLayerKind layer_kind = CascadeLayerKind::SoftmaxAttention;
    CascadeKvDtype kv_dtype = CascadeKvDtype::Fp16;
    WmmaDType wmma_dtype = WmmaDType::FP16;

    // Optional caller-owned batch for Cascade Shared-Prefix Attention (non-owning pointer)
    const std::vector<CascadeRequestTokens>* batch_requests = nullptr;
    std::uint64_t pinned_host_ram_budget_bytes = 0u;

    // Hard safety invariant request flags (must stay false / 0)
    bool request_fp8_kv = false;
    bool request_hc_q8 = false;
    bool request_ssd_spill = false;
    std::uint64_t ssd_spill_bytes = 0u;
    bool request_gdn_quant = false;
};

struct SotaPrefillChunkPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_enforced = true;
    bool fp8_rejected = false;
    bool hc_q8_rejected = false;
    bool ssd_spill_rejected = false;
    bool gdn_linear_bypassed = false;
    SotaPrefillTargetArch target_arch = SotaPrefillTargetArch::Rx7800XtGfx1101;

    // Chunked Prefill Scheduler outputs
    bool chunked_prefill_active = false;
    std::uint32_t effective_token_budget = 0u;
    std::uint32_t planned_chunk_tokens = 0u;
    std::uint32_t remaining_prompt_tokens = 0u;
    std::uint32_t vram_headroom_mib = 0u;
    bool vram_throttled = false;
    bool finishes_prefill = false;
    std::uint64_t ssd_spill_bytes = 0u;  // Hard invariant: ALWAYS 0 (0-SSD PASS)

    // Cascade Shared-Prefix Attention outputs
    bool cascade_attention_active = false;
    CascadePlanStatus cascade_status = CascadePlanStatus::DisabledByEnv;
    std::uint32_t cascade_active_levels = 0u;
    std::uint64_t cascade_bytes_saved = 0u;
    double cascade_savings_ratio = 0.0;
    std::uint32_t cascade_total_workgroups = 0u;
    bool cascade_requires_lse_merge = false;
    bool cascade_l0_fits_fast_cache = true;

    // RDNA 3 / Ampere WMMA Tile Planner outputs
    bool wmma_planner_active = false;
    WmmaPlanStatus wmma_status = WmmaPlanStatus::Ok;
    WmmaKernelPath wmma_path = WmmaKernelPath::Invalid;
    std::uint32_t wmma_tile_m = 0u;
    std::uint32_t wmma_tile_n = 0u;
    std::uint32_t wmma_tile_k = 0u;
    std::uint32_t wmma_threads_per_wg = 0u;
    std::uint32_t wmma_lds_bytes = 0u;
    std::uint32_t wmma_estimated_vgprs = 0u;
    std::uint32_t wmma_waves_per_simd = 0u;
    std::uint32_t wmma_grid_x = 0u;
    std::uint32_t wmma_grid_y = 0u;
    bool wmma_use_lds_xor_swizzle = false;
    float wmma_zero_cancel_ulp_eps = 0.0f;
};

static_assert(std::is_trivially_copyable_v<SotaPrefillChunkPlan>,
              "SotaPrefillChunkPlan must remain a trivially copyable POD struct.");

// Plans a single host-side prefill chunk by bridging:
//   1. ChunkedPrefillScheduler (Wave32/WMMA-aligned budget + VRAM headroom throttling, 0-SSD PASS)
//   2. Cascade Shared-Prefix Attention (L0/L1/L2 prefix tree, Softmax-only / GDN Linear-Only bypass)
//   3. RDNA 3 / Ampere WMMA Tile Planner (gfx1101 Wave32 & sm_86 Warp32, FP8 rejected)
//
// Guarantees:
//   - Zero heap allocations and immediate baseline passthrough when default OFF.
//   - Fail-closed if FP8, HC_Q8, SSD spill, or unsafe GDN quantization invariants fail.
[[nodiscard]] inline SotaPrefillChunkPlan sota_prefill_plan_chunk(
    const SotaPrefillChunkInput& input,
    ChunkedPrefillScheduler* custom_scheduler = nullptr) noexcept {
    SotaPrefillChunkPlan plan{};
    const std::uint32_t remaining = (input.prompt_tokens > input.prefill_done_tokens)
                                        ? (input.prompt_tokens - input.prefill_done_tokens)
                                        : 0u;
    plan.target_arch = input.target_arch;
    plan.remaining_prompt_tokens = remaining;
    plan.planned_chunk_tokens = remaining;
    plan.finishes_prefill = (remaining > 0u);
    plan.zero_ssd_pass_enforced = kChunkedPrefillZeroSsdPass;
    plan.ssd_spill_bytes = 0u;
    plan.gdn_linear_bypassed = (input.layer_kind == CascadeLayerKind::GdnLinearRecurrence);

    const bool fp8_viol =
        input.request_fp8_kv || is_fp8_kv_dtype(input.kv_dtype) || wmma_dtype_is_fp8(input.wmma_dtype) ||
        !sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillKvFp8);
    const bool hc_q8_viol =
        input.request_hc_q8 || !sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillHcQ8);
    const bool ssd_viol =
        input.request_ssd_spill || (input.ssd_spill_bytes > 0u) ||
        !sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillAllowSsdKvSpill) ||
        !sota_prefill_hook_detail::is_one_or_unset(kEnvSotaPrefillZeroSsdPass);
    const bool gdn_viol =
        input.request_gdn_quant ||
        !sota_prefill_hook_detail::is_zero_or_unset(kEnvSotaPrefillGdnQuantUnsafe) ||
        !sota_prefill_hook_detail::is_one_or_unset(kEnvSotaPrefillGdnLinearOnly);

    const bool inv_ok = !fp8_viol && !hc_q8_viol && !ssd_viol && !gdn_viol && kChunkedPrefillZeroSsdPass;
    plan.invariants_ok = inv_ok;
    plan.fp8_rejected = fp8_viol;
    plan.hc_q8_rejected = hc_q8_viol;
    plan.ssd_spill_rejected = ssd_viol;
    if (ssd_viol) {
        plan.zero_ssd_pass_enforced = false;
    }

    const SotaPrefillEffectiveFlags flags = sota_prefill_read_effective_flags();
    if (!flags.any_active() || !inv_ok) {
        plan.active = false;
        return plan;
    }

    plan.active = true;

    // 1. Chunked Prefill Scheduler (Wave32/WMMA-aligned budget, VRAM headroom throttle, 0-SSD PASS).
    if (flags.chunked_prefill_sched) {
        const std::uint32_t hw_safe_vram_cap =
            sota_prefill_hook_detail::default_safe_vram_cap_mib(input.target_arch);
        const std::uint32_t vram_cap =
            (input.vram_cap_mib > 0u)
                ? std::min(input.vram_cap_mib, hw_safe_vram_cap)
                : hw_safe_vram_cap;
        const std::uint32_t raw_budget =
            (input.requested_token_budget > 0u) ? input.requested_token_budget : kChunkedPrefillDefaultBudget;
        const std::uint32_t aligned_budget = align_token_budget_to_tile(raw_budget, kChunkedPrefillWmmaTile);

        plan.chunked_prefill_active = true;
        plan.effective_token_budget = aligned_budget;

        if (custom_scheduler != nullptr) {
            try {
                const StepPlan step = custom_scheduler->schedule_step(input.vram_used_mib);
                plan.effective_token_budget = step.token_budget;
                plan.vram_headroom_mib = step.vram_headroom_mib_before;
                plan.vram_throttled = step.vram_throttled;
                plan.ssd_spill_bytes = 0u;
                plan.zero_ssd_pass_enforced = (custom_scheduler->stats().total_ssd_spills == 0u);
                if (!plan.zero_ssd_pass_enforced) {
                    plan.invariants_ok = false;
                    plan.ssd_spill_rejected = true;
                    plan.active = false;
                    plan.chunked_prefill_active = false;
                    return plan;
                }

                std::uint32_t req_chunk = 0u;
                bool req_finished = false;
                bool matched_req = false;
                for (const ScheduledSlice& sl : step.prefill_slices) {
                    if (sl.request_id == input.request_id) {
                        const std::uint32_t max_u32 = (std::numeric_limits<std::uint32_t>::max)();
                        req_chunk = (sl.num_tokens > max_u32 - req_chunk) ? max_u32 : (req_chunk + sl.num_tokens);
                        req_finished = req_finished || sl.finishes_prefill;
                        matched_req = true;
                    }
                }
                if (matched_req) {
                    plan.planned_chunk_tokens = req_chunk;
                    plan.finishes_prefill = req_finished;
                } else {
                    plan.planned_chunk_tokens = step.prefill_tokens_scheduled;
                    plan.finishes_prefill =
                        (remaining > 0u) && (step.prefill_tokens_scheduled >= remaining);
                }
            } catch (...) {
                plan.chunked_prefill_active = false;
                plan.ssd_spill_bytes = 0u;
            }
        } else {
            const std::uint32_t headroom =
                (vram_cap > input.vram_used_mib) ? (vram_cap - input.vram_used_mib) : 0u;
            plan.vram_headroom_mib = headroom;

            const std::uint32_t floor_mib = input.vram_safety_floor_mib;
            const std::uint32_t soft_mib =
                (floor_mib > (std::numeric_limits<std::uint32_t>::max)() / 2u)
                    ? (std::numeric_limits<std::uint32_t>::max)()
                    : (floor_mib * 2u);

            const std::uint32_t avail_after_decode =
                (aligned_budget > input.active_decode_tokens)
                    ? (aligned_budget - input.active_decode_tokens)
                    : 0u;

            std::uint32_t vram_cap_tokens = avail_after_decode;
            if (headroom <= floor_mib) {
                plan.vram_throttled = true;
                vram_cap_tokens = 0u;
            } else {
                const double above_floor = static_cast<double>(headroom - floor_mib);
                if (headroom < soft_mib && soft_mib > floor_mib) {
                    plan.vram_throttled = true;
                    const double ratio = above_floor / static_cast<double>(soft_mib - floor_mib);
                    const auto scaled = static_cast<std::uint32_t>(
                        std::floor(static_cast<double>(avail_after_decode) * ratio));
                    const std::uint32_t min_quantum =
                        std::min<std::uint32_t>(kChunkedPrefillWmmaTile, avail_after_decode);
                    vram_cap_tokens = std::min(avail_after_decode, std::max(scaled, min_quantum));
                }
                if (!std::isfinite(input.kv_mib_per_token) || input.kv_mib_per_token < 0.0 ||
                    std::fpclassify(input.kv_mib_per_token) == FP_SUBNORMAL) {
                    plan.vram_throttled = true;
                    vram_cap_tokens = 0u;
                } else if (input.kv_mib_per_token > 0.0) {
                    const double allowed_d = std::floor(above_floor / input.kv_mib_per_token);
                    if (!std::isfinite(allowed_d) || allowed_d < 1.0) {
                        plan.vram_throttled = true;
                        vram_cap_tokens = 0u;
                    } else if (allowed_d < static_cast<double>(vram_cap_tokens)) {
                        plan.vram_throttled = true;
                        vram_cap_tokens = static_cast<std::uint32_t>(allowed_d);
                    }
                }
            }

            plan.planned_chunk_tokens = std::min(remaining, vram_cap_tokens);
            plan.finishes_prefill = (remaining > 0u) && (plan.planned_chunk_tokens >= remaining);
            plan.ssd_spill_bytes = 0u;
        }
    }

    // 2. Cascade Shared-Prefix Attention (Softmax attention only; GDN Linear-Only bypass).
    if (flags.cascade_prefix_attn) {
        if (input.layer_kind == CascadeLayerKind::GdnLinearRecurrence) {
            plan.gdn_linear_bypassed = true;
            plan.cascade_attention_active = false;
            plan.cascade_status = CascadePlanStatus::BypassedGdnLinearLayer;
        } else if (!is_cascade_eligible_layer(input.layer_kind)) {
            plan.cascade_attention_active = false;
            plan.cascade_status = CascadePlanStatus::BypassedUnsupportedLayer;
        } else if (input.batch_requests != nullptr && !input.batch_requests->empty()) {
            try {
                CascadeModelConfig ccfg{};
                ccfg.hardware = sota_prefill_hook_detail::to_cascade_target(input.target_arch);
                ccfg.layer_kind = input.layer_kind;
                ccfg.kv_dtype = input.kv_dtype;
                ccfg.num_q_heads = input.num_q_heads;
                ccfg.num_kv_heads = input.num_kv_heads;
                ccfg.head_dim = input.head_dim;
                ccfg.page_align_tokens = input.page_align_tokens;
                ccfg.min_shared_tokens = input.min_shared_tokens;
                ccfg.hc_q8_enabled = false;
                ccfg.allow_ssd_spill = false;
                ccfg.ssd_spill_bytes = 0u;
                ccfg.pinned_host_ram_budget_bytes = input.pinned_host_ram_budget_bytes;
                ccfg.check_runtime_env_guardrails = true;

                const CascadeAttentionPlan cplan = plan_cascade_shared_prefix_attention(
                    *input.batch_requests, ccfg, /*bypass_env_gate=*/true);

                plan.cascade_status = cplan.status;
                plan.cascade_attention_active = cplan.cascade_active;
                plan.gdn_linear_bypassed = cplan.gdn_linear_bypassed;
                plan.cascade_active_levels = cplan.prefix_tree.active_levels;
                plan.cascade_bytes_saved = cplan.bandwidth.bytes_saved;
                plan.cascade_savings_ratio = cplan.bandwidth.savings_ratio;
                plan.cascade_total_workgroups = cplan.dispatch.total_workgroups;
                plan.cascade_requires_lse_merge = cplan.dispatch.requires_lse_merge_pass;
                plan.cascade_l0_fits_fast_cache = cplan.bandwidth.l0_fits_fast_cache;

                if (cplan.status == CascadePlanStatus::RejectedZeroSsdViolation) {
                    plan.zero_ssd_pass_enforced = false;
                    plan.ssd_spill_rejected = true;
                    plan.invariants_ok = false;
                } else if (cplan.status == CascadePlanStatus::RejectedFp8Kv) {
                    plan.fp8_rejected = true;
                    plan.invariants_ok = false;
                } else if (cplan.status == CascadePlanStatus::RejectedHcQ8) {
                    plan.hc_q8_rejected = true;
                    plan.invariants_ok = false;
                }
                if (!plan.invariants_ok) {
                    plan.active = false;
                    plan.chunked_prefill_active = false;
                    plan.cascade_attention_active = false;
                    plan.wmma_planner_active = false;
                    return plan;
                }
            } catch (...) {
                plan.cascade_attention_active = false;
                plan.cascade_status = CascadePlanStatus::RejectedInvalidConfig;
            }
        } else {
            plan.cascade_attention_active = false;
            plan.cascade_status = CascadePlanStatus::FallbackNoSharedPrefix;
        }
    }

    // 3. RDNA 3 (gfx1101) / Ampere (sm_86) WMMA Tile Planner (zero-allocation, FP8 rejected).
    if (flags.rdna3_wmma_planner) {
        const WmmaArchProfile arch = sota_prefill_hook_detail::to_wmma_arch(input.target_arch);
        const std::uint64_t m_rows =
            (plan.planned_chunk_tokens > 0u)
                ? static_cast<std::uint64_t>(plan.planned_chunk_tokens)
                : static_cast<std::uint64_t>(std::max<std::uint32_t>(1u, input.active_decode_tokens));

        const WmmaDispatchPlan wplan =
            plan_wmma_dispatch(m_rows, input.gemm_n, input.gemm_k, arch, input.wmma_dtype);
        plan.wmma_status = wplan.status;
        plan.wmma_planner_active = wplan.valid();
        plan.wmma_path = wplan.path;
        plan.wmma_tile_m = wplan.tile_m;
        plan.wmma_tile_n = wplan.tile_n;
        plan.wmma_tile_k = wplan.tile_k;
        plan.wmma_threads_per_wg = wplan.threads_per_wg;
        plan.wmma_lds_bytes = wplan.lds_bytes;
        plan.wmma_estimated_vgprs = wplan.estimated_vgprs;
        plan.wmma_waves_per_simd = wplan.waves_per_simd_occupancy;
        plan.wmma_grid_x = wplan.grid_x;
        plan.wmma_grid_y = wplan.grid_y;
        plan.wmma_use_lds_xor_swizzle = wplan.use_lds_xor_swizzle;
        plan.wmma_zero_cancel_ulp_eps = wplan.zero_cancel_ulp_eps;
    }

    return plan;
}

// ============================================================================
// Process-Wide One-Shot Telemetry Helper (Zero Allocation, Zero Output When OFF)
// ============================================================================

inline bool sota_prefill_emit_telemetry_once(
    const char* tag = "prefill",
    const SotaPrefillChunkPlan* plan_ptr = nullptr,
    std::FILE* out = stderr) noexcept {
    auto& emitted = sota_prefill_hook_detail::telemetry_emitted_flag();
    if (emitted.load(std::memory_order_relaxed)) {
        return false;
    }
    if (!sota_prefill_hook_active()) {
        return false;
    }
    bool expected = false;
    if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }

    const SotaPrefillChunkPlan fallback_plan =
        (plan_ptr != nullptr) ? *plan_ptr : sota_prefill_plan_chunk(SotaPrefillChunkInput{});
    const SotaPrefillChunkPlan& plan = (plan_ptr != nullptr) ? *plan_ptr : fallback_plan;
    const SotaPrefillEffectiveFlags flags = sota_prefill_read_effective_flags();
    const char* safe_tag = (tag != nullptr && tag[0] != '\0') ? tag : "prefill";

    if (out != nullptr) {
        std::fprintf(
            out,
            "[strata-sota-prefill] tag=%s arch=%s active=%d invariants_ok=%d autopilot=%d "
            "chunked=%d cascade=%d(%s) wmma=%d(path=%u,tile=%ux%ux%u,swizzle=%d) "
            "chunk_toks=%u/%u gdn_bypass=%d 0-SSD-PASS=%d ssd_bytes=%llu fp8_rej=%d hc_q8_rej=%d\n",
            safe_tag,
            sota_prefill_arch_name(plan.target_arch),
            plan.active ? 1 : 0,
            plan.invariants_ok ? 1 : 0,
            flags.autopilot ? 1 : 0,
            plan.chunked_prefill_active ? 1 : 0,
            plan.cascade_attention_active ? 1 : 0,
            cascade_plan_status_name(plan.cascade_status),
            plan.wmma_planner_active ? 1 : 0,
            static_cast<unsigned>(plan.wmma_path),
            plan.wmma_tile_m,
            plan.wmma_tile_n,
            plan.wmma_tile_k,
            plan.wmma_use_lds_xor_swizzle ? 1 : 0,
            plan.planned_chunk_tokens,
            plan.remaining_prompt_tokens,
            plan.gdn_linear_bypassed ? 1 : 0,
            plan.zero_ssd_pass_enforced ? 1 : 0,
            static_cast<unsigned long long>(plan.ssd_spill_bytes),
            plan.fp8_rejected ? 1 : 0,
            plan.hc_q8_rejected ? 1 : 0);
        std::fflush(out);
    }
    return true;
}

inline void sota_prefill_reset_telemetry_once_for_test() noexcept {
    sota_prefill_hook_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#endif  // STRATA_CORE_SOTA_PREFILL_HOOK_HPP
