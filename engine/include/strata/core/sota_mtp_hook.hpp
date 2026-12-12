#pragma once
#ifndef STRATA_CORE_SOTA_MTP_HOOK_HPP
#define STRATA_CORE_SOTA_MTP_HOOK_HPP

// engine/include/strata/core/sota_mtp_hook.hpp
//
// Pack 24 Lane 9:
// Safe, host-guarded, default-OFF SOTA execution-loop hook for MTP drafting
// (`engine/src/core/mtp.cpp` / `engine/src/core/mtp_prefill_draft.inl`).
//
// Bridges three SOTA core modules in namespace strata::core:
//   1. speculative_cascade_router.hpp  (`STRATA_SPEC_CASCADE_ROUTER`)
//   2. ple_mall_joint_prefetch.hpp     (`STRATA_PLE_MALL_PREFETCH`)
//   3. eagle3_dynamic_tree.hpp         (`STRATA_EAGLE3_DYNAMIC_TREE`)
// plus master opt-in flag `STRATA_SOTA_AUTOPILOT`.
//
// Hard Invariants (strictly enforced; fail-closed):
//   - Host-only: guarded against __CUDA_ARCH__ and __HIP_DEVICE_COMPILE__.
//   - Default OFF: `sota_mtp_hook_active()` is strictly false unless at least
//     one dynamic STRATA_* flag (or STRATA_SOTA_AUTOPILOT) is exact "1";
//     zero heap allocations and zero stderr output on the OFF path.
//   - 0-SSD PASS: `ssd_io_bytes == 0` unconditionally; SSD offload requests or
//     `STRATA_ALLOW_SSD_KV_SPILL != 0` are blocked / fail-closed.
//   - MALL 52 MiB cap: RX 7800 XT (gfx1101) safe pin window hard-capped at
//     52 MiB (`52ULL << 20`); RTX 3060 (sm_86) hard-capped at 2.4 MiB L2.
//   - FP8 rejected: `STRATA_KV_FP8 != 0` or explicit FP8 request fails closed
//     (`fp8_rejected = true`, `invariants_ok = false`, `active = false`).

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/eagle3_dynamic_tree.hpp"
#include "strata/core/ple_mall_joint_prefetch.hpp"
#include "strata/core/speculative_cascade_router.hpp"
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

namespace sota_mtp_detail {

inline constexpr const char* kEnvAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvAllowSsdSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";

inline constexpr std::size_t kMaxHookActiveTokens = 256u;
inline constexpr std::uint32_t kMaxHookPredictedExperts = 64u;
inline constexpr std::uint64_t kRx7800XtMallSafeCapBytes = kPleMallRx7800XtSafePinBytes;  // 52 MiB
inline constexpr std::uint64_t kRtx3060L2SafeCapBytes = kPleMallRtx3060L2SafePinBytes;    // 2.4 MiB

inline bool is_env_explicit_zero(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    return v != nullptr && v[0] == '0' && v[1] == '\0';
}

inline bool is_env_zero_or_unset(const char* name) noexcept {
    const char* v = opt::detail::read_env_cstr(name);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return v[0] == '0' && v[1] == '\0';
}

inline bool resolve_module_flag(const char* name, bool autopilot_on) noexcept {
    if (env_flag_enabled(name)) {
        return true;
    }
    if (is_env_explicit_zero(name)) {
        return false;
    }
    return autopilot_on;
}

inline std::atomic<bool>& telemetry_emitted_flag() noexcept {
    static std::atomic<bool> emitted{false};
    return emitted;
}

inline SpeculativeCascadeRouter& thread_local_cascade_router() noexcept {
    thread_local SpeculativeCascadeRouter router;
    return router;
}

}  // namespace sota_mtp_detail

struct SotaMtpFlags {
    bool spec_cascade_router = false;  // STRATA_SPEC_CASCADE_ROUTER (or autopilot)
    bool ple_mall_prefetch = false;    // STRATA_PLE_MALL_PREFETCH (or autopilot)
    bool eagle3_dynamic_tree = false;  // STRATA_EAGLE3_DYNAMIC_TREE (or autopilot)
    bool autopilot = false;            // STRATA_SOTA_AUTOPILOT
    bool fp8_env_requested = false;    // STRATA_KV_FP8 set to non-"0"
    bool hc_q8_env_requested = false;  // STRATA_HC_Q8 set to non-"0"
    bool ssd_env_requested = false;    // STRATA_ALLOW_SSD_KV_SPILL set to non-"0"
    bool gdn_quant_env_requested = false;  // STRATA_GDN_QUANT_UNSAFE set to non-"0"

    constexpr bool any_enabled() const noexcept {
        return spec_cascade_router || ple_mall_prefetch || eagle3_dynamic_tree;
    }
};

// Dynamically reads STRATA_* flags on every call (NEVER static-const cached).
inline SotaMtpFlags sota_mtp_read_flags() noexcept {
    SotaMtpFlags f{};
    f.autopilot = env_flag_enabled(sota_mtp_detail::kEnvAutopilot);
    f.spec_cascade_router =
        sota_mtp_detail::resolve_module_flag(kEnvSpecCascadeRouter, f.autopilot);
    f.ple_mall_prefetch =
        sota_mtp_detail::resolve_module_flag(kEnvPleMallPrefetch, f.autopilot);
    f.eagle3_dynamic_tree =
        sota_mtp_detail::resolve_module_flag(kEnvEagle3DynamicTree, f.autopilot);
    f.fp8_env_requested = !sota_mtp_detail::is_env_zero_or_unset(sota_mtp_detail::kEnvKvFp8Guard);
    f.hc_q8_env_requested = !sota_mtp_detail::is_env_zero_or_unset(sota_mtp_detail::kEnvHcQ8Guard);
    f.ssd_env_requested = !sota_mtp_detail::is_env_zero_or_unset(sota_mtp_detail::kEnvAllowSsdSpill);
    f.gdn_quant_env_requested =
        !sota_mtp_detail::is_env_zero_or_unset(sota_mtp_detail::kEnvGdnQuantUnsafe);
    return f;
}

// Dynamic hook gate: strictly false by default. Returns true ONLY when at least one
// MTP sub-module is effectively enabled (directly or via STRATA_SOTA_AUTOPILOT=1).
inline bool sota_mtp_hook_active() noexcept {
    return sota_mtp_read_flags().any_enabled();
}

struct SotaMtpDraftStepInput {
    std::int32_t window_tokens = 0;
    std::int32_t accepted_row = 0;
    std::int32_t max_draft_steps = 0;
    std::int32_t root_token_id = -1;
    std::uint32_t layer_index = 0u;
    std::uint64_t ple_hidden_dim = 0u;
    bool ple_ready = false;

    bool ngram_match_available = false;
    std::uint32_t ngram_match_len = 0u;
    bool mtp_eagle_available = true;

    double layer_compute_us = 120.0;
    double recent_step_time_us = 0.0;
    double recent_accepted_tokens = 0.0;
    bool record_previous_outcome = false;
    SpecCascadeTier previous_tier = SpecCascadeTier::FastMtpEagleDraft;

    PleMallTargetArch target_arch = PleMallTargetArch::Rx7800XtGfx1101;
    std::uint64_t requested_mall_pin_budget_bytes = sota_mtp_detail::kRx7800XtMallSafeCapBytes;
    bool request_fp8_kv_or_weights = false;  // Strictly rejected (fail-closed)
    bool request_ssd_offload = false;        // Strictly blocked (0-SSD PASS)

    const std::int32_t* active_tokens = nullptr;
    std::size_t active_token_count = 0u;
    std::uint32_t predicted_moe_experts = 0u;
    std::uint64_t moe_expert_weight_bytes = 0u;
};

struct SotaMtpDraftPlan {
    bool active = false;
    bool invariants_ok = true;
    bool zero_ssd_pass_enforced = true;
    bool ssd_offload_blocked = false;
    bool fp8_rejected = false;
    bool mall_cap_clamped = false;

    // SpeculativeCascadeRouter output
    bool cascade_router_active = false;
    SpecCascadeTier cascade_tier = SpecCascadeTier::FastMtpEagleDraft;
    SpecCascadeReason cascade_reason = SpecCascadeReason::RouterDisabled;
    double expected_speedup_vs_tier2 = 1.0;

    // PLE-MALL-Prefetch output
    bool ple_mall_prefetch_active = false;
    std::uint64_t effective_mall_cap_bytes = 0u;
    std::uint64_t ple_row_bytes = 0u;
    std::uint64_t unique_ple_tokens = 0u;
    std::uint64_t pinned_ple_bytes = 0u;
    std::uint64_t pinned_moe_bytes = 0u;
    std::uint64_t total_pinned_bytes = 0u;
    std::uint64_t ram_spill_bytes = 0u;
    std::uint64_t ssd_io_bytes = 0u;  // Hard invariant: ALWAYS 0 (0-SSD PASS)
    bool async_ple_prefetch_scheduled = false;
    double prefetch_hidden_ratio = 1.0;
    double exposed_ple_stall_us = 0.0;

    // EAGLE-3 Dynamic Draft Tree output
    bool eagle3_tree_active = false;
    std::uint32_t planned_tree_nodes = 0u;
    std::uint32_t planned_tree_depth = 0u;
    bool tree_topology_valid = true;
    std::uint32_t effective_draft_steps = 0u;
};

static_assert(std::is_trivially_copyable_v<SotaMtpDraftPlan>,
              "SotaMtpDraftPlan must remain a trivially copyable POD struct.");

// Plans a single host-side MTP draft step by bridging SpeculativeCascadeRouter,
// PleMallJointPrefetchPlanner, and EAGLE-3 DynamicDraftTreeBuilder.
// Zero overhead and zero allocations when default OFF (`!sota_mtp_hook_active()`).
inline SotaMtpDraftPlan sota_mtp_plan_draft_step(
    const SotaMtpDraftStepInput& input,
    SpeculativeCascadeRouter* custom_router = nullptr) noexcept {
    SotaMtpDraftPlan plan{};
    if (!sota_mtp_hook_active()) {
        return plan;
    }

    const SotaMtpFlags flags = sota_mtp_read_flags();

    // Hard invariant 1: Reject FP8 (KV cache or weights) fail-closed.
    if (flags.fp8_env_requested || input.request_fp8_kv_or_weights) {
        plan.active = false;
        plan.invariants_ok = false;
        plan.fp8_rejected = true;
        plan.zero_ssd_pass_enforced = true;
        plan.ssd_io_bytes = 0u;
        plan.cascade_tier = SpecCascadeTier::DirectAutoregressive;
        plan.cascade_reason = SpecCascadeReason::RouterDisabled;
        return plan;
    }

    // Hard invariant 2: Enforce 0-SSD PASS fail-closed if env attempts SSD spill.
    if (flags.ssd_env_requested) {
        plan.active = false;
        plan.invariants_ok = false;
        plan.zero_ssd_pass_enforced = true;
        plan.ssd_offload_blocked = true;
        plan.ssd_io_bytes = 0u;
        plan.cascade_tier = SpecCascadeTier::DirectAutoregressive;
        plan.cascade_reason = SpecCascadeReason::RouterDisabled;
        return plan;
    }

    // Hard invariant 2b: Enforce STRATA_HC_Q8=0 and GDN Linear-Only fail-closed.
    if (flags.hc_q8_env_requested || flags.gdn_quant_env_requested) {
        plan.active = false;
        plan.invariants_ok = false;
        plan.zero_ssd_pass_enforced = true;
        plan.ssd_io_bytes = 0u;
        plan.cascade_tier = SpecCascadeTier::DirectAutoregressive;
        plan.cascade_reason = SpecCascadeReason::RouterDisabled;
        return plan;
    }

    // Hard invariant 3: Enforce MALL 52 MiB cap (gfx1101) / 2.4 MiB L2 cap (sm_86).
    const std::uint64_t arch_hard_cap =
        (input.target_arch == PleMallTargetArch::Rtx3060Sm86)
            ? sota_mtp_detail::kRtx3060L2SafeCapBytes
            : sota_mtp_detail::kRx7800XtMallSafeCapBytes;
    std::uint64_t effective_cap = input.requested_mall_pin_budget_bytes;
    if (effective_cap == 0u) {
        effective_cap = arch_hard_cap;
    } else if (effective_cap > arch_hard_cap) {
        effective_cap = arch_hard_cap;
        plan.mall_cap_clamped = true;
    }
    plan.effective_mall_cap_bytes = effective_cap;
    plan.active = flags.any_enabled();
    plan.invariants_ok = true;
    plan.zero_ssd_pass_enforced = true;
    plan.ssd_io_bytes = 0u;

    const std::uint32_t clamped_steps =
        (input.max_draft_steps > 0)
            ? static_cast<std::uint32_t>(std::min<std::int32_t>(input.max_draft_steps, 16))
            : 0u;
    plan.effective_draft_steps = clamped_steps;

    // 1. 3-Tier Speculative Cascade Router
    if (flags.spec_cascade_router) {
        SpeculativeCascadeRouter& router =
            (custom_router != nullptr) ? *custom_router : sota_mtp_detail::thread_local_cascade_router();
        if (input.record_previous_outcome &&
            std::isfinite(input.recent_accepted_tokens) &&
            std::isfinite(input.recent_step_time_us)) {
            (void) router.record_tier_outcome(
                input.previous_tier, input.recent_accepted_tokens, input.recent_step_time_us);
        }
        SpecCascadeStepInput step_in{};
        step_in.ngram_match_available = input.ngram_match_available;
        step_in.ngram_match_len = input.ngram_match_len;
        step_in.mtp_eagle_available = input.mtp_eagle_available && (clamped_steps > 0u);

        const SpecCascadeDecision dec = router.select_tier(step_in);
        plan.cascade_router_active = true;
        plan.cascade_tier = dec.tier;
        plan.cascade_reason = dec.reason;
        plan.expected_speedup_vs_tier2 =
            std::isfinite(dec.expected_speedup_vs_tier2) ? dec.expected_speedup_vs_tier2 : 1.0;
        if (dec.tier == SpecCascadeTier::DirectAutoregressive) {
            plan.effective_draft_steps = 0u;
        }
    }

    // 2. PLE-MALL Joint Prefetch Planner (strictly 0-SSD PASS & <= 52 MiB MALL cap)
    if (flags.ple_mall_prefetch) {
        try {
            PleMallPlannerConfig cfg = (input.target_arch == PleMallTargetArch::Rtx3060Sm86)
                                           ? PleMallPlannerConfig::for_rtx3060()
                                           : PleMallPlannerConfig::for_rx7800xt();
            cfg.arch = input.target_arch;
            cfg.safe_pin_budget_bytes = effective_cap;
            cfg.enforce_zero_ssd_pass = true;
            cfg.spill_tier = PleMallStorageTier::HostDdr5Pinned;

            PleMallJointPrefetchPlanner planner(cfg);
            PleMallLayerRequest req{};
            req.layer_index = input.layer_index;
            req.ple_row_bytes =
                (input.ple_ready && input.ple_hidden_dim > 0u)
                    ? ple_row_bytes_for_dim(input.ple_hidden_dim, PleQuantFormat::Q5_1)
                    : 0u;
            req.layer_l_compute_us =
                (std::isfinite(input.layer_compute_us) && input.layer_compute_us >= 0.0)
                    ? input.layer_compute_us
                    : 0.0;
            req.request_ssd_offload = input.request_ssd_offload;

            if (input.active_tokens != nullptr && input.active_token_count > 0u) {
                const std::size_t n_tok =
                    std::min(input.active_token_count, sota_mtp_detail::kMaxHookActiveTokens);
                req.layer_l_tokens.reserve(n_tok);
                for (std::size_t i = 0u; i < n_tok; ++i) {
                    if (input.active_tokens[i] >= 0) {
                        req.layer_l_tokens.push_back(static_cast<std::uint32_t>(input.active_tokens[i]));
                    }
                }
            } else if (input.root_token_id >= 0) {
                req.layer_l_tokens.push_back(static_cast<std::uint32_t>(input.root_token_id));
            }

            if (input.predicted_moe_experts > 0u && input.moe_expert_weight_bytes > 0u) {
                const std::uint32_t n_exp =
                    std::min(input.predicted_moe_experts, sota_mtp_detail::kMaxHookPredictedExperts);
                req.layer_l1_experts.reserve(n_exp);
                for (std::uint32_t e = 0u; e < n_exp; ++e) {
                    PredictedMoeExpert ex{};
                    ex.expert_id = e;
                    ex.weight_bytes = input.moe_expert_weight_bytes;
                    ex.predicted_score = 1.0 / static_cast<double>(e + 1u);
                    ex.is_shared_expert = (e == 0u);
                    req.layer_l1_experts.push_back(ex);
                }
            }

            const PleMallJointPlan mp = planner.plan(req);
            plan.ple_mall_prefetch_active = true;
            plan.ple_row_bytes = req.ple_row_bytes;
            plan.unique_ple_tokens = mp.layer_l_dedup.unique_token_count;
            plan.pinned_ple_bytes = ple_mall_sat_add(mp.pinned_layer_l_ple_bytes, mp.pinned_layer_l1_ple_bytes);
            plan.pinned_moe_bytes = mp.pinned_layer_l1_moe_bytes;
            if (mp.total_pinned_bytes > effective_cap) {
                plan.invariants_ok = false;
            }
            plan.total_pinned_bytes = std::min(mp.total_pinned_bytes, effective_cap);
            plan.ram_spill_bytes = mp.total_ram_spill_bytes;
            plan.ssd_io_bytes = 0u;  // Hard invariant: NEVER non-zero
            plan.zero_ssd_pass_enforced = mp.zero_ssd_pass_verified && (mp.ssd_io_bytes == 0u);
            plan.ssd_offload_blocked = mp.ssd_offload_blocked || input.request_ssd_offload;
            plan.async_ple_prefetch_scheduled = mp.async_ple_prefetch_scheduled;
            plan.prefetch_hidden_ratio =
                std::isfinite(mp.prefetch_hidden_ratio)
                    ? std::clamp(mp.prefetch_hidden_ratio, 0.0, 1.0)
                    : 0.0;
            plan.exposed_ple_stall_us =
                (std::isfinite(mp.exposed_ple_stall_us) && mp.exposed_ple_stall_us >= 0.0)
                    ? mp.exposed_ple_stall_us
                    : 0.0;
        } catch (...) {
            plan.ple_mall_prefetch_active = false;
            plan.ssd_io_bytes = 0u;
        }
    } else if (input.request_ssd_offload) {
        plan.ssd_offload_blocked = true;
        plan.ssd_io_bytes = 0u;
    }

    // 3. EAGLE-3 Dynamic Draft Tree Topology Planning
    if (flags.eagle3_dynamic_tree) {
        if (plan.effective_draft_steps == 0u) {
            plan.eagle3_tree_active = true;
            plan.planned_tree_nodes = 1u;
            plan.planned_tree_depth = 0u;
            plan.tree_topology_valid = true;
        } else {
            try {
                Eagle3TreeConfig tcfg{};
                tcfg.max_depth = std::min<std::size_t>(plan.effective_draft_steps, kEagle3DefaultMaxDepth);
                tcfg.max_nodes = kEagle3DefaultMaxNodes;  // 16 nodes (RX 7800 XT Wave32 tuned, <= 64)
                tcfg.top_b_per_level = std::min<std::size_t>(kEagle3DefaultTopBPerLevel, 4u);
                tcfg.min_cum_prob = kEagle3DefaultMinCumProb;

                DynamicDraftTreeBuilder builder(tcfg);
                const std::int32_t root_tok = (input.root_token_id >= 0) ? input.root_token_id : 0;
                const DraftTree tree = builder.build(
                    root_tok,
                    [](const DraftTreeNode& parent, std::uint32_t next_depth) -> std::vector<DraftCandidate> {
                        const std::int64_t base = (parent.token_id >= 0) ? static_cast<std::int64_t>(parent.token_id) : 0LL;
                        const std::int64_t step_off = static_cast<std::int64_t>(next_depth) * 2LL;
                        const std::int32_t c1 = static_cast<std::int32_t>((base + step_off + 1LL) & 0x7FFFFFFFLL);
                        const std::int32_t c2 = static_cast<std::int32_t>((base + step_off + 2LL) & 0x7FFFFFFFLL);
                        return {
                            DraftCandidate{c1, -0.22f},
                            DraftCandidate{c2, -0.95f},
                        };
                    });
                const TreeAttentionTopology topo = TreeAttentionTopology::build(tree);
                plan.eagle3_tree_active = true;
                plan.planned_tree_nodes = static_cast<std::uint32_t>(tree.num_nodes());
                plan.planned_tree_depth = tree.stats.max_reached_depth;
                plan.tree_topology_valid = topo.is_valid();
            } catch (...) {
                plan.eagle3_tree_active = false;
                plan.tree_topology_valid = false;
            }
        }
    }

    return plan;
}

// Emits a single one-shot host telemetry line when SOTA MTP hook is active.
// Zero overhead and returns false immediately on the default-OFF path.
inline bool sota_mtp_emit_telemetry_once(
    const SotaMtpDraftPlan& plan,
    const char* site = "mtp",
    std::FILE* stream = stderr) noexcept {
    if (!sota_mtp_hook_active()) {
        return false;
    }
    if (sota_mtp_detail::telemetry_emitted_flag().exchange(true, std::memory_order_acq_rel)) {
        return false;
    }
    if (stream == nullptr) {
        return true;
    }
    const char* safe_site = (site != nullptr && site[0] != '\0') ? site : "mtp";
    const double cap_mib = static_cast<double>(plan.effective_mall_cap_bytes) / (1024.0 * 1024.0);
    const double pin_mib = static_cast<double>(plan.total_pinned_bytes) / (1024.0 * 1024.0);
    std::fprintf(
        stream,
        "[strata:sota_mtp_hook:%s] active=%d invariants=%s fp8_rejected=%d zero_ssd_pass=%d "
        "ssd_io=%llu cascade=%s(%s) mall_pin=%.2f/%.2fMiB eagle3_nodes=%u depth=%u\n",
        safe_site,
        plan.active ? 1 : 0,
        plan.invariants_ok ? "PASS" : "FAIL_CLOSED",
        plan.fp8_rejected ? 1 : 0,
        plan.zero_ssd_pass_enforced ? 1 : 0,
        static_cast<unsigned long long>(plan.ssd_io_bytes),
        spec_cascade_tier_name(plan.cascade_tier),
        spec_cascade_reason_name(plan.cascade_reason),
        pin_mib,
        cap_mib,
        plan.planned_tree_nodes,
        plan.planned_tree_depth);
    std::fflush(stream);
    return true;
}

// Test helper: resets the one-shot telemetry latch (not used in production paths).
inline void sota_mtp_reset_telemetry_once_for_test() noexcept {
    sota_mtp_detail::telemetry_emitted_flag().store(false, std::memory_order_release);
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#endif  // STRATA_CORE_SOTA_MTP_HOOK_HPP
