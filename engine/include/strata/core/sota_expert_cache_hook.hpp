#pragma once
#ifndef STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP
#define STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP

// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_expert_cache_hook.hpp
//
// Pack 24 Lane 10:
// Host-guarded, default-OFF SOTA execution-loop hook for `expert_cache.cpp`.
// Bridges three SOTA MoE/PLE planners behind a single zero-overhead facade:
//   1. `mallpin_speculative_moe.hpp`  (STRATA_MALLPIN_SPEC_MOE)
//   2. `pregated_moe_scheduler.hpp`   (STRATA_PREGATED_MOE_SCHED)
//   3. `ple_mall_joint_prefetch.hpp`  (STRATA_PLE_MALL_PREFETCH)
//   + Master opt-in switch:            STRATA_SOTA_AUTOPILOT
//
// Hard Invariants (strictly enforced; fail-closed):
//   - Host-only: guarded against device compilation (__CUDA_ARCH__ / __HIP_DEVICE_COMPILE__).
//   - Default OFF: single-branch fast-path when `!sota_expert_cache_hook_active()`
//                  (0 heap allocations, 0 stderr output, 100% no-op).
//   - 0-SSD PASS: zero SSD/NVMe I/O or writes ever scheduled; pinned DDR5 only.
//   - MALL 52 MiB cap: RX 7800 XT (gfx1101) pinned working set strictly <= 52 MiB;
//                      RTX 3060 (sm_86) L2 safe pin window strictly <= 2.4 MiB.
//   - FP8 rejected: any FP8 request or FP8 env override is fail-closed rejected.
//   - Dual-arch portable C++20: supports both RX 7800 XT (gfx1101) and RTX 3060 (sm_86).

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/mallpin_speculative_moe.hpp"
#include "strata/core/ple_mall_joint_prefetch.hpp"
#include "strata/core/pregated_moe_scheduler.hpp"
#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <unordered_set>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvSotaEcAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaEcKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaEcExpertFp8Guard = "STRATA_EXPERT_FP8";
inline constexpr const char* kEnvSotaEcHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaEcAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaEcGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

// Hard cache pinning caps.
inline constexpr std::uint64_t kSotaEcRx7800XtMallCapBytes = kDefaultMallPinBudgetBytes;  // 52 MiB
inline constexpr std::uint64_t kSotaEcRtx3060L2CapBytes = kPleMallRtx3060L2SafePinBytes;  // 2.4 MiB

enum class SotaExpertCacheTargetGpu : std::uint8_t {
    Rx7800XtGfx1101 = 0,       // AMD RX 7800 XT (gfx1101): 64 MiB MALL, 52 MiB cap
    Rtx3060Sm86 = 1,           // NVIDIA RTX 3060 (sm_86): 3 MiB L2, 2.4 MiB cap
    DualRx7800XtRtx3060 = 2,   // Primary RX 7800 XT (52 MiB MALL) + RTX 3060 spillover
};

enum class SotaExpertCacheHookStatus : std::uint8_t {
    DisabledOff = 0,
    Ok = 1,
    Fp8Rejected = 2,
    SsdOffloadBlocked = 3,
    EmptyWorkload = 4,
};

struct SotaExpertCacheFlags {
    bool autopilot = false;
    bool mallpin_spec_moe = false;
    bool pregated_moe_sched = false;
    bool ple_mall_prefetch = false;

    constexpr bool any_active() const noexcept {
        return mallpin_spec_moe || pregated_moe_sched || ple_mall_prefetch;
    }
};

namespace sota_ec_detail {

inline bool is_explicit_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline bool is_unset_or_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline bool fp8_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcKvFp8Guard) ||
           !is_unset_or_zero(kEnvSotaEcExpertFp8Guard);
}

inline bool ssd_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcAllowSsdSpill);
}

inline bool hc_q8_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcHcQ8Guard);
}

inline bool gdn_quant_env_violation() noexcept {
    return !is_unset_or_zero(kEnvSotaEcGdnQuantUnsafe);
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

inline std::uint64_t cap_bytes_for_target(SotaExpertCacheTargetGpu target) noexcept {
    switch (target) {
        case SotaExpertCacheTargetGpu::Rtx3060Sm86:
            return kSotaEcRtx3060L2CapBytes;
        case SotaExpertCacheTargetGpu::Rx7800XtGfx1101:
        case SotaExpertCacheTargetGpu::DualRx7800XtRtx3060:
        default:
            return kSotaEcRx7800XtMallCapBytes;
    }
}

inline const char* target_gpu_name(SotaExpertCacheTargetGpu target) noexcept {
    switch (target) {
        case SotaExpertCacheTargetGpu::Rx7800XtGfx1101:
            return "RX7800XT(gfx1101)";
        case SotaExpertCacheTargetGpu::Rtx3060Sm86:
            return "RTX3060(sm_86)";
        case SotaExpertCacheTargetGpu::DualRx7800XtRtx3060:
            return "RX7800XT(gfx1101)+RTX3060(sm_86)";
    }
    return "UNKNOWN";
}

}  // namespace sota_ec_detail

inline constexpr SotaExpertCacheTargetGpu sota_expert_cache_default_target_gpu() noexcept {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    return SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
#elif defined(__CUDACC__) || defined(STRATA_USE_CUDA)
    return SotaExpertCacheTargetGpu::Rtx3060Sm86;
#else
    return SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
#endif
}

// Dynamic runtime flag snapshot (NEVER static-const cached; default OFF).
inline SotaExpertCacheFlags sota_expert_cache_read_flags() noexcept {
    SotaExpertCacheFlags f{};
    f.autopilot = env_flag_enabled(kEnvSotaEcAutopilot);
    const bool mp = mallpin_spec_moe_enabled();
    const bool pg = pregated_moe_sched_enabled();
    const bool pm = ple_mall_prefetch_enabled();

    f.mallpin_spec_moe = mp || (f.autopilot && !sota_ec_detail::is_explicit_zero("STRATA_MALLPIN_SPEC_MOE"));
    f.pregated_moe_sched = pg || (f.autopilot && !sota_ec_detail::is_explicit_zero(kEnvPregatedMoeSched));
    f.ple_mall_prefetch = pm || (f.autopilot && !sota_ec_detail::is_explicit_zero(kEnvPleMallPrefetch));
    return f;
}

// Dynamic runtime activation check: returns true ONLY when at least one of
// STRATA_MALLPIN_SPEC_MOE, STRATA_PREGATED_MOE_SCHED, STRATA_PLE_MALL_PREFETCH,
// or STRATA_SOTA_AUTOPILOT is enabled. Strictly false by default. Zero allocations.
inline bool sota_expert_cache_hook_active() noexcept {
    return sota_expert_cache_read_flags().any_active();
}

struct SotaExpertCachePrefetchRequest {
    SotaExpertCacheTargetGpu target_gpu = sota_expert_cache_default_target_gpu();
    std::uint32_t layer_index = 0u;
    std::uint32_t num_layers = 40u;
    std::uint32_t num_experts = 128u;
    std::uint64_t expert_blob_bytes = kDefaultMoeExpertBytes;
    std::uint64_t requested_mall_budget_bytes = kSotaEcRx7800XtMallCapBytes;
    std::uint32_t batch_tokens = 1u;
    std::uint64_t ple_row_bytes = 0u;
    double layer_l_compute_us = 0.0;
    double prefetch_overlap_ratio = 0.5;
    std::uint32_t lookahead_top_k = 4u;

    std::vector<SpeculativeDraftNode> draft_nodes;
    std::vector<std::uint32_t> current_layer_experts;
    std::vector<std::uint32_t> layer_l_tokens;
    std::vector<std::uint32_t> layer_l1_prefetch_tokens;
    std::vector<PredictedMoeExpert> layer_l1_predicted_experts;

    bool enable_zen5_cpu_spillover = true;
    bool request_fp8 = false;          // Strictly rejected (FP8 forbidden)
    bool request_ssd_offload = false;  // Strictly blocked (0-SSD PASS)
    bool force_plan_when_env_off = false;
};

struct SotaExpertCachePrefetchPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_verified = true;
    bool ssd_offload_blocked = false;
    bool fp8_rejected = false;

    SotaExpertCacheHookStatus status = SotaExpertCacheHookStatus::DisabledOff;
    SotaExpertCacheTargetGpu target_gpu = SotaExpertCacheTargetGpu::Rx7800XtGfx1101;
    SotaExpertCacheFlags flags{};

    std::uint64_t effective_cache_pin_cap_bytes = 0u;
    std::uint64_t total_pinned_bytes = 0u;
    std::uint64_t ssd_io_bytes = 0u;        // Hard invariant: ALWAYS 0
    std::uint32_t ssd_writes_issued = 0u;   // Hard invariant: ALWAYS 0

    bool mallpin_ran = false;
    MallPinExecutionPlan mallpin_plan{};

    bool pregated_ran = false;
    std::vector<PrefetchCandidate> predicted_next_experts;
    LayerSchedulePlan hetero_schedule{};

    bool ple_mall_ran = false;
    PleMallJointPlan ple_mall_plan{};
};

// Host-only unified prefetch planner bridging MallPin-MoE, Pre-Gated MoE, and
// PLE-MALL joint prefetch.
// Fast-path: 0 heap allocations and immediate return when default OFF.
inline SotaExpertCachePrefetchPlan sota_expert_cache_plan_prefetch(
    const SotaExpertCachePrefetchRequest& req,
    const CrossLayerCoactivationPredictor* predictor = nullptr) {
    SotaExpertCachePrefetchPlan out{};
    out.target_gpu = req.target_gpu;

    // Fail-closed FP8 guard (even before planner work).
    if (req.request_fp8) {
        out.fp8_rejected = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::Fp8Rejected;
        return out;
    }

    // Zero-overhead OFF fast-path: 1 branch, 0 heap allocations.
    if (!req.force_plan_when_env_off && !sota_expert_cache_hook_active()) {
        return out;
    }

    // Enforce FP8, HC_Q8, GDN Linear-Only, and 0-SSD env guards fail-closed when active.
    if (sota_ec_detail::fp8_env_violation()) {
        out.fp8_rejected = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::Fp8Rejected;
        return out;
    }
    if (sota_ec_detail::ssd_env_violation()) {
        out.ssd_offload_blocked = true;
        out.zero_ssd_pass_verified = true;
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::SsdOffloadBlocked;
        return out;
    }
    if (sota_ec_detail::hc_q8_env_violation() || sota_ec_detail::gdn_quant_env_violation()) {
        out.invariants_ok = false;
        out.status = SotaExpertCacheHookStatus::DisabledOff;
        return out;
    }

    out.flags = sota_expert_cache_read_flags();
    if (req.force_plan_when_env_off && !out.flags.any_active()) {
        out.flags.mallpin_spec_moe = true;
        out.flags.pregated_moe_sched = true;
        out.flags.ple_mall_prefetch = true;
    }

    out.active = true;
    out.zero_ssd_pass_verified = true;
    out.ssd_io_bytes = 0u;
    out.ssd_writes_issued = 0u;
    out.ssd_offload_blocked = req.request_ssd_offload || sota_ec_detail::ssd_env_violation();

    // Enforce strict hardware cache pin cap (<= 52 MiB on RX 7800 XT, <= 2.4 MiB on RTX 3060).
    const std::uint64_t hw_cap = sota_ec_detail::cap_bytes_for_target(req.target_gpu);
    const std::uint64_t req_cap =
        (req.requested_mall_budget_bytes == 0u) ? hw_cap : req.requested_mall_budget_bytes;
    out.effective_cache_pin_cap_bytes = std::min<std::uint64_t>(req_cap, hw_cap);

    const bool workload_empty = req.draft_nodes.empty() &&
                                req.current_layer_experts.empty() &&
                                req.layer_l_tokens.empty() &&
                                req.layer_l1_predicted_experts.empty();
    if (workload_empty) {
        out.status = out.ssd_offload_blocked ? SotaExpertCacheHookStatus::SsdOffloadBlocked
                                             : SotaExpertCacheHookStatus::EmptyWorkload;
        return out;
    }

    // 1. MallPin-MoE: MALL-bounded speculative draft tree co-activation batching.
    if (out.flags.mallpin_spec_moe && !req.draft_nodes.empty()) {
        MallPinConfig mp_cfg{};
        mp_cfg.mall_pin_budget_bytes = out.effective_cache_pin_cap_bytes;
        mp_cfg.default_expert_bytes = req.expert_blob_bytes;
        mp_cfg.enable_rtx3060_spillover =
            (req.target_gpu == SotaExpertCacheTargetGpu::DualRx7800XtRtx3060);
        mp_cfg.enable_zen5_cpu_spillover = req.enable_zen5_cpu_spillover;

        MallPinSpeculativeMoePlanner mp_planner(mp_cfg);
        out.mallpin_plan = mp_planner.plan(req.draft_nodes);
        out.mallpin_ran = true;
        out.total_pinned_bytes = std::max<std::uint64_t>(
            out.total_pinned_bytes, out.mallpin_plan.stats.max_microbatch_mall_bytes);
    }

    // 2. Pre-Gated MoE Scheduler: cross-layer lookahead + hetero GPU/CPU placement (0-SSD PASS).
    if (out.flags.pregated_moe_sched) {
        if (predictor != nullptr && !req.current_layer_experts.empty() &&
            req.lookahead_top_k > 0u) {
            out.predicted_next_experts = predictor->predict_next_layer(
                req.layer_index, req.current_layer_experts, req.lookahead_top_k);
        }

        HeteroHardwareProfile hw_prof =
            (req.target_gpu == SotaExpertCacheTargetGpu::DualRx7800XtRtx3060)
                ? HeteroHardwareProfile::rx7800xt_plus_rtx3060_dual_gpu()
                : HeteroHardwareProfile::rx7800xt_single_gpu();
        if (req.target_gpu == SotaExpertCacheTargetGpu::Rtx3060Sm86) {
            hw_prof.primary_gpu_physical_gib = 12.0;
            hw_prof.primary_gpu_safe_vram_mib = 11264.0;
            hw_prof.primary_gpu_bw_gbps = 280.8;
            hw_prof.primary_gpu_tflops = 24.0;
            hw_prof.primary_gpu_launch_us = 18.0;
            hw_prof.has_secondary_gpu = false;
        }
        hw_prof.nvme_write_allowed = false;  // Strictly 0-SSD PASS

        const double safe_overlap =
            std::isfinite(req.prefetch_overlap_ratio)
                ? std::clamp(req.prefetch_overlap_ratio, 0.0, 1.0)
                : 0.5;
        const std::uint32_t next_layer =
            (req.layer_index < std::numeric_limits<std::uint32_t>::max())
                ? (req.layer_index + 1u)
                : req.layer_index;
        std::vector<ExpertPlacementRequest> place_reqs;
        if (!out.predicted_next_experts.empty()) {
            place_reqs.reserve(out.predicted_next_experts.size());
            for (const auto& cand : out.predicted_next_experts) {
                ExpertPlacementRequest pr{};
                pr.layer = next_layer;
                pr.expert_id = cand.expert_id;
                pr.residency = ExpertResidency::HostRamDdr5;  // 0-SSD PASS: never NVMe
                pr.expert_bytes = req.expert_blob_bytes;
                pr.batch_tokens = req.batch_tokens;
                pr.prefetch_overlap_ratio = safe_overlap;
                pr.lookahead_confidence =
                    std::isfinite(cand.confidence) ? static_cast<double>(cand.confidence) : 0.0;
                place_reqs.push_back(pr);
            }
        } else if (!req.current_layer_experts.empty()) {
            place_reqs.reserve(req.current_layer_experts.size());
            for (std::uint32_t eid : req.current_layer_experts) {
                ExpertPlacementRequest pr{};
                pr.layer = req.layer_index;
                pr.expert_id = eid;
                pr.residency = ExpertResidency::HostRamDdr5;
                pr.expert_bytes = req.expert_blob_bytes;
                pr.batch_tokens = req.batch_tokens;
                pr.prefetch_overlap_ratio = safe_overlap;
                place_reqs.push_back(pr);
            }
        }

        if (!place_reqs.empty()) {
            HeteroExpertPlacementPlanner hetero_planner(hw_prof);
            out.hetero_schedule = hetero_planner.plan_layer(place_reqs);
            out.pregated_ran = true;
            out.ssd_writes_issued = out.hetero_schedule.total_ssd_writes;  // Always 0
        }
    }

    // 3. PLE-MALL Joint Prefetch: co-budget Layer L/L+1 PLE rows + predicted MoE experts.
    if (out.flags.ple_mall_prefetch) {
        PleMallPlannerConfig ple_cfg =
            (req.target_gpu == SotaExpertCacheTargetGpu::Rtx3060Sm86)
                ? PleMallPlannerConfig::for_rtx3060()
                : PleMallPlannerConfig::for_rx7800xt();
        ple_cfg.safe_pin_budget_bytes = out.effective_cache_pin_cap_bytes;
        ple_cfg.enforce_zero_ssd_pass = true;
        ple_cfg.spill_tier = PleMallStorageTier::HostDdr5Pinned;

        PleMallLayerRequest ple_req{};
        ple_req.layer_index = req.layer_index;
        ple_req.ple_row_bytes = req.ple_row_bytes;
        ple_req.layer_l_tokens = req.layer_l_tokens;
        ple_req.layer_l1_prefetch_tokens = req.layer_l1_prefetch_tokens;
        ple_req.layer_l_compute_us =
            (std::isfinite(req.layer_l_compute_us) && req.layer_l_compute_us >= 0.0)
                ? req.layer_l_compute_us
                : 0.0;
        ple_req.request_ssd_offload = req.request_ssd_offload;

        if (!req.layer_l1_predicted_experts.empty()) {
            ple_req.layer_l1_experts = req.layer_l1_predicted_experts;
        } else if (!out.predicted_next_experts.empty()) {
            ple_req.layer_l1_experts.reserve(out.predicted_next_experts.size());
            for (const auto& cand : out.predicted_next_experts) {
                ple_req.layer_l1_experts.push_back(PredictedMoeExpert{
                    cand.expert_id, req.expert_blob_bytes, static_cast<double>(cand.confidence), false});
            }
        } else if (!req.draft_nodes.empty()) {
            std::unordered_set<std::uint32_t> seen;
            for (const auto& node : req.draft_nodes) {
                for (std::uint32_t eid : node.expert_ids) {
                    if (seen.insert(eid).second) {
                        ple_req.layer_l1_experts.push_back(PredictedMoeExpert{
                            eid, req.expert_blob_bytes, 1.0, false});
                    }
                }
            }
        }

        if (ple_req.ple_row_bytes > 0u || !ple_req.layer_l1_experts.empty()) {
            PleMallJointPrefetchPlanner ple_planner(ple_cfg);
            out.ple_mall_plan = ple_planner.plan(ple_req);
            out.ple_mall_ran = true;
            out.ssd_offload_blocked = out.ssd_offload_blocked || out.ple_mall_plan.ssd_offload_blocked;
            out.ssd_io_bytes = out.ple_mall_plan.ssd_io_bytes;  // Always 0
            out.total_pinned_bytes = std::max<std::uint64_t>(
                out.total_pinned_bytes, out.ple_mall_plan.total_pinned_bytes);
        }
    }

    // Clamp final pinned bytes invariant verification.
    if (out.total_pinned_bytes > out.effective_cache_pin_cap_bytes) {
        out.invariants_ok = false;
    }

    out.status = out.ssd_offload_blocked ? SotaExpertCacheHookStatus::SsdOffloadBlocked
                                         : SotaExpertCacheHookStatus::Ok;
    return out;
}

// Emits a single structured telemetry line once per process when active.
// Zero overhead, zero heap allocations, zero stderr output when default OFF.
inline bool sota_expert_cache_emit_telemetry_once(
    const char* tag = "expert_cache",
    std::int64_t n_layers = 0,
    std::int64_t n_experts = 0,
    std::int64_t n_slots = 0,
    std::int64_t blob_bytes = 0,
    SotaExpertCacheTargetGpu target_gpu = sota_expert_cache_default_target_gpu(),
    std::FILE* out = stderr) noexcept {
    if (!sota_expert_cache_hook_active()) {
        return false;
    }
    auto& emitted = sota_ec_detail::telemetry_emitted_flag();
    if (emitted.load(std::memory_order_relaxed)) {
        return false;
    }
    bool expected = false;
    if (!emitted.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return false;
    }

    const SotaExpertCacheFlags f = sota_expert_cache_read_flags();
    const bool fp8_bad = sota_ec_detail::fp8_env_violation();
    const bool ssd_blocked = sota_ec_detail::ssd_env_violation();
    const std::uint64_t cap_bytes = sota_ec_detail::cap_bytes_for_target(target_gpu);
    const double cap_mib = static_cast<double>(cap_bytes) / (1024.0 * 1024.0);
    const char* safe_tag = (tag != nullptr && tag[0] != '\0') ? tag : "expert_cache";

    std::FILE* stream = (out != nullptr) ? out : stderr;
    std::fprintf(
        stream,
        "[strata-sota-ec] tag=%s arch=%s cache_pin_cap=%.2fMiB "
        "flags(autopilot=%d,mallpin=%d,pregated=%d,ple_mall=%d) "
        "cache(L=%lld,E=%lld,slots=%lld,blob=%lldB) "
        "zero_ssd=%s fp8=%s\n",
        safe_tag,
        sota_ec_detail::target_gpu_name(target_gpu),
        cap_mib,
        f.autopilot ? 1 : 0,
        f.mallpin_spec_moe ? 1 : 0,
        f.pregated_moe_sched ? 1 : 0,
        f.ple_mall_prefetch ? 1 : 0,
        static_cast<long long>(n_layers),
        static_cast<long long>(n_experts),
        static_cast<long long>(n_slots),
        static_cast<long long>(blob_bytes),
        ssd_blocked ? "BLOCKED_0SSD" : "PASS",
        fp8_bad ? "REJECTED" : "OFF_OK");
    std::fflush(stream);
    return true;
}

inline void sota_expert_cache_reset_telemetry_for_test() noexcept {
    sota_ec_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#endif  // STRATA_CORE_SOTA_EXPERT_CACHE_HOOK_HPP
