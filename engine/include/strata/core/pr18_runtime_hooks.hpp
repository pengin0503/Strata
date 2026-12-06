#pragma once
// engine/include/strata/core/pr18_runtime_hooks.hpp
//
// Wave N Package N2 + Wave P Package P1 (Wave O1/O2/O3 Unification) + PR #19 Lane 10 Hardening:
// Super-Simple Unified Runtime Switchboard & Minimal Engine Hook for PR #18 / PR #19
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Ryzen 7 9700X
//
// Unified Opt-In Switch: STRATA_PR18_PACK
//   - unset / "" / "off" (DEFAULT): ALL features OFF, Delta-KLD = 0.0, zero overhead fast path.
//   - "zero_kld" : Lossless M1 (RDNA3 MALL pin) + M2 (Online EWMA Hotset Tracker)
//                  + L1 (Elastic VRAM Rebalancer)
//                  + O1 (DFlash-2 Parallel Block-Diffusion Speculative Decoding)
//                  + O3 (Fused Gated DeltaNet gfx1101 Kernel Scheduler),
//                  strictly Delta-KLD = 0.0 (remoe_trustkl_router = false).
//   - "gold"     : zero_kld + K1 (Cold-Miss Dynamic Top-K) + K2/L2 Gold (IQ3_M)
//                  + O2 (ReMoE Trust-KL Router, TrustKlTier::GoldAutoAccept),
//                  strictly Delta-KLD <= 0.001 (GoldAutoAccept).
//   - "silver"   : zero_kld + K1 (Cold-Miss Dynamic Top-K) + K2/L2 Silver (IQ3_S)
//                  + O2 (ReMoE Trust-KL Router, TrustKlTier::SilverAcceptable),
//                  strictly Delta-KLD <= 0.005 (SilverAcceptable).
//
// Individual env vars ALWAYS override the pack preset ("1" / "0"):
//   STRATA_RDNA3_MALL_PIN=0/1
//   STRATA_ONLINE_HOTSET_TRACKER=0/1
//   STRATA_ELASTIC_VRAM_REBALANCE=0/1
//   STRATA_COLD_DYNAMIC_TOPK=0/1
//   STRATA_MIXED_COLD_QUANT=0/1
//   STRATA_QWEN4_27B_DENSE_PLANNER=0/1
//   STRATA_DFLASH2_BLOCK_DRAFT=0/1
//   STRATA_FUSED_GDN_GFX1101=0/1
//   STRATA_REMOE_TRUSTKL_ROUTER=0/1

#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/mixed_cold_quant_planner.hpp"
#include "strata/core/elastic_vram_rebalancer.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"
#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/online_router_hotset_tracker.hpp"
#include "strata/core/remoe_trustkl_router.hpp"
#include "strata/spec/dflash2_block_draft_planner.hpp"
#include "strata/kernels/fused_gdn_gfx1101_planner.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cinttypes>
#include <cstddef>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPr18Pack = "STRATA_PR18_PACK";
inline constexpr const char* kEnvColdDynamicTopK = "STRATA_COLD_DYNAMIC_TOPK";
inline constexpr const char* kEnvMixedColdQuant = "STRATA_MIXED_COLD_QUANT";
inline constexpr const char* kEnvElasticVramRebalance = "STRATA_ELASTIC_VRAM_REBALANCE";
inline constexpr const char* kEnvQwen427BDensePlanner = "STRATA_QWEN4_27B_DENSE_PLANNER";
inline constexpr const char* kEnvDFlash2BlockDraft = strata::spec::kDFlash2EnvVar;
inline constexpr const char* kEnvFusedGdnGfx1101 = strata::kernels::kFusedGdnEnvVar;
inline constexpr const char* kEnvRemoeTrustKlRouter = kRemoeTrustKlEnvVar;

enum class Pr18PackMode : std::uint8_t {
    Off = 0,
    ZeroKld = 1,
    Gold = 2,
    Silver = 3,
};

inline const char* pr18_pack_mode_name(Pr18PackMode mode) noexcept {
    switch (mode) {
        case Pr18PackMode::Off:
            return "off";
        case Pr18PackMode::ZeroKld:
            return "zero_kld";
        case Pr18PackMode::Gold:
            return "gold";
        case Pr18PackMode::Silver:
            return "silver";
    }
    return "off";
}

namespace detail {

inline bool ascii_iequals(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a);
        const unsigned char cb = static_cast<unsigned char>(*b);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline bool apply_env_flag_override(const char* env_name,
                                    bool base_value,
                                    bool& override_applied) noexcept {
    const char* raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0') {
        return base_value;
    }
    if (std::strcmp(raw, "1") == 0) {
        override_applied = true;
        return true;
    }
    if (std::strcmp(raw, "0") == 0) {
        override_applied = true;
        return false;
    }
    return base_value;
}

}  // namespace detail

inline Pr18PackMode parse_pr18_pack_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0' || detail::ascii_iequals(raw, "off")) {
        return Pr18PackMode::Off;
    }
    if (detail::ascii_iequals(raw, "zero_kld")) {
        return Pr18PackMode::ZeroKld;
    }
    if (detail::ascii_iequals(raw, "gold")) {
        return Pr18PackMode::Gold;
    }
    if (detail::ascii_iequals(raw, "silver")) {
        return Pr18PackMode::Silver;
    }
    return Pr18PackMode::Off;
}

struct Pr18SwitchboardFlags {
    Pr18PackMode pack_mode = Pr18PackMode::Off;

    // Lossless M1 / M2 / L1
    bool rdna3_mall_pin = false;
    bool online_hotset_tracker = false;
    bool elastic_vram_rebalance = false;

    // Fixed-Baseline KLD-gated K1 / K2 / L2
    bool cold_dynamic_topk = false;
    bool mixed_cold_quant = false;
    bool qwen4_27b_dense_planner = false;

    // Wave O: O1 (DFlash-2, Delta-KLD=0), O3 (Fused GDN, Delta-KLD=0), O2 (ReMoE Trust-KL)
    bool dflash2_block_draft = false;
    bool fused_gdn_gfx1101 = false;
    bool remoe_trustkl_router = false;
    TrustKlTier remoe_tier = TrustKlTier::Disabled;

    // Quantization & KLD budget derived from pack mode
    ExpertQuantFormat cold_quant_format = ExpertQuantFormat::Q4_K_Full;
    Qwen427BDenseMode dense_mode = Qwen427BDenseMode::ZeroKldAsyncPcieStream;
    double kld_budget = 0.0;

    bool any_env_override_applied = false;

    constexpr bool any_feature_enabled() const noexcept {
        return rdna3_mall_pin || online_hotset_tracker || elastic_vram_rebalance ||
               cold_dynamic_topk || mixed_cold_quant || qwen4_27b_dense_planner ||
               dflash2_block_draft || fused_gdn_gfx1101 || remoe_trustkl_router;
    }

    static Pr18SwitchboardFlags from_env() noexcept {
        Pr18SwitchboardFlags f{};
        f.pack_mode = parse_pr18_pack_mode(std::getenv(kEnvPr18Pack));

        switch (f.pack_mode) {
            case Pr18PackMode::Off:
                f.rdna3_mall_pin = false;
                f.online_hotset_tracker = false;
                f.elastic_vram_rebalance = false;
                f.cold_dynamic_topk = false;
                f.mixed_cold_quant = false;
                f.qwen4_27b_dense_planner = false;
                f.dflash2_block_draft = false;
                f.fused_gdn_gfx1101 = false;
                f.remoe_trustkl_router = false;
                f.remoe_tier = TrustKlTier::Disabled;
                f.cold_quant_format = ExpertQuantFormat::Q4_K_Full;
                f.dense_mode = Qwen427BDenseMode::ZeroKldAsyncPcieStream;
                f.kld_budget = 0.0;
                break;

            case Pr18PackMode::ZeroKld:
                f.rdna3_mall_pin = true;
                f.online_hotset_tracker = true;
                f.elastic_vram_rebalance = true;
                f.cold_dynamic_topk = false;
                f.mixed_cold_quant = false;
                f.qwen4_27b_dense_planner = false;
                f.dflash2_block_draft = true;
                f.fused_gdn_gfx1101 = true;
                f.remoe_trustkl_router = false;
                f.remoe_tier = TrustKlTier::Disabled;
                f.cold_quant_format = ExpertQuantFormat::Q4_K_Full;
                f.dense_mode = Qwen427BDenseMode::ZeroKldAsyncPcieStream;
                f.kld_budget = 0.0;
                break;

            case Pr18PackMode::Gold:
                f.rdna3_mall_pin = true;
                f.online_hotset_tracker = true;
                f.elastic_vram_rebalance = true;
                f.cold_dynamic_topk = true;
                f.mixed_cold_quant = true;
                f.qwen4_27b_dense_planner = true;
                f.dflash2_block_draft = true;
                f.fused_gdn_gfx1101 = true;
                f.remoe_trustkl_router = true;
                f.remoe_tier = TrustKlTier::GoldAutoAccept;
                f.cold_quant_format = ExpertQuantFormat::IQ3_M;
                f.dense_mode = Qwen427BDenseMode::GoldDynamicMixedVram;
                f.kld_budget = kFixedBaselineKldGoldCap;
                break;

            case Pr18PackMode::Silver:
                f.rdna3_mall_pin = true;
                f.online_hotset_tracker = true;
                f.elastic_vram_rebalance = true;
                f.cold_dynamic_topk = true;
                f.mixed_cold_quant = true;
                f.qwen4_27b_dense_planner = true;
                f.dflash2_block_draft = true;
                f.fused_gdn_gfx1101 = true;
                f.remoe_trustkl_router = true;
                f.remoe_tier = TrustKlTier::SilverAcceptable;
                f.cold_quant_format = ExpertQuantFormat::IQ3_S;
                f.dense_mode = Qwen427BDenseMode::SilverDynamicMixedVram;
                f.kld_budget = kFixedBaselineKldSilverCap;
                break;
        }

        // Individual env vars ALWAYS override the pack preset (all 9 flags).
        f.rdna3_mall_pin = detail::apply_env_flag_override(
            kEnvRdna3MallPin, f.rdna3_mall_pin, f.any_env_override_applied);
        f.online_hotset_tracker = detail::apply_env_flag_override(
            kEnvOnlineHotsetTracker, f.online_hotset_tracker, f.any_env_override_applied);
        f.elastic_vram_rebalance = detail::apply_env_flag_override(
            kEnvElasticVramRebalance, f.elastic_vram_rebalance, f.any_env_override_applied);
        f.cold_dynamic_topk = detail::apply_env_flag_override(
            kEnvColdDynamicTopK, f.cold_dynamic_topk, f.any_env_override_applied);
        f.mixed_cold_quant = detail::apply_env_flag_override(
            kEnvMixedColdQuant, f.mixed_cold_quant, f.any_env_override_applied);
        f.qwen4_27b_dense_planner = detail::apply_env_flag_override(
            kEnvQwen427BDensePlanner, f.qwen4_27b_dense_planner, f.any_env_override_applied);
        f.dflash2_block_draft = detail::apply_env_flag_override(
            kEnvDFlash2BlockDraft, f.dflash2_block_draft, f.any_env_override_applied);
        f.fused_gdn_gfx1101 = detail::apply_env_flag_override(
            kEnvFusedGdnGfx1101, f.fused_gdn_gfx1101, f.any_env_override_applied);
        f.remoe_trustkl_router = detail::apply_env_flag_override(
            kEnvRemoeTrustKlRouter, f.remoe_trustkl_router, f.any_env_override_applied);

        // If mixed cold quant, dense planner, or ReMoE router was manually enabled while
        // pack_mode was Off/ZeroKld, default safely to Gold-tier (never IQ2).
        if (f.mixed_cold_quant && f.cold_quant_format == ExpertQuantFormat::Q4_K_Full) {
            f.cold_quant_format = ExpertQuantFormat::IQ3_M;
            f.kld_budget = std::max(f.kld_budget, kFixedBaselineKldGoldCap);
        }
        if (f.qwen4_27b_dense_planner && f.pack_mode == Pr18PackMode::Off) {
            f.dense_mode = Qwen427BDenseMode::GoldDynamicMixedVram;
            f.kld_budget = std::max(f.kld_budget, kFixedBaselineKldGoldCap);
        }
        if (f.cold_dynamic_topk && f.kld_budget <= 0.0) {
            f.kld_budget = kFixedBaselineKldGoldCap;
        }
        if (!f.mixed_cold_quant) {
            f.cold_quant_format = ExpertQuantFormat::Q4_K_Full;
        }
        if (f.remoe_trustkl_router) {
            if (f.remoe_tier == TrustKlTier::Disabled) {
                f.remoe_tier = TrustKlTier::GoldAutoAccept;
            }
            f.kld_budget = std::max(f.kld_budget, kFixedBaselineKldGoldCap);
        } else {
            f.remoe_tier = TrustKlTier::Disabled;
        }

        return f;
    }
};

struct ModelLoadSummary {
    Pr18SwitchboardFlags flags{};
    double safe_vram_cap_mib = kRx7800XtSafeHipCapMiB;
    bool is_qwen4_27b_dense = false;
    std::uint32_t initial_ctx_tokens = 0;

    bool fully_vram_resident = false;
    double peak_vram_mib = 0.0;
    double estimated_delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;

    ElasticVramPlan elastic_plan{};
    MixedColdQuantPlan mixed_quant_plan{};
    Qwen427BDensePlan dense_plan{};
    MallPlanSummary mall_plan{};
    strata::spec::DFlash2Plan dflash2_plan{};
    strata::kernels::GdnSchedulePlan fused_gdn_plan{};
};

struct LayerRouteOutcome {
    std::uint32_t layer_id = 0;
    std::vector<RoutedExpertCandidate> kept_experts;
    std::vector<int> dropped_cold_expert_ids;

    int input_hot_count = 0;
    int kept_hot_count = 0;
    int input_cold_count = 0;
    int kept_cold_count = 0;
    int dropped_cold_count = 0;

    bool pruning_applied = false;
    bool hotset_recorded = false;
    std::uint32_t hotset_activations_recorded = 0;
    double routing_kld_estimate = 0.0;
};

struct Pr18TelemetrySnapshot {
    std::uint64_t route_hook_calls = 0;
    std::uint64_t route_logits_calls = 0;
    std::uint64_t mall_pin_hits = 0;
    std::uint64_t fallback_triggers = 0;
    std::uint64_t context_resize_calls = 0;
    std::uint64_t model_load_calls = 0;
};

class Pr18RuntimeHooks {
public:
    explicit Pr18RuntimeHooks(Pr18SwitchboardFlags flags = Pr18SwitchboardFlags::from_env())
        : flags_(flags),
          fast_path_off_(flags.pack_mode == Pr18PackMode::Off && !flags.any_feature_enabled()),
          rebalancer_(make_elastic_config(kRx7800XtSafeHipCapMiB, flags.elastic_vram_rebalance)),
          mall_planner_(make_mall_config(kRx7800XtSafeHipCapMiB)),
          hotset_tracker_(make_hotset_config(kRx7800XtSafeHipCapMiB), flags.online_hotset_tracker),
          remoe_router_(make_remoe_config(flags)) {
        cold_topk_cfg_.enabled = flags_.cold_dynamic_topk;
    }

    Pr18RuntimeHooks(const Pr18RuntimeHooks&) = delete;
    Pr18RuntimeHooks& operator=(const Pr18RuntimeHooks&) = delete;
    Pr18RuntimeHooks(Pr18RuntimeHooks&&) = delete;
    Pr18RuntimeHooks& operator=(Pr18RuntimeHooks&&) = delete;

    const Pr18SwitchboardFlags& flags() const noexcept { return flags_; }
    bool is_fast_path_off() const noexcept { return fast_path_off_; }
    bool model_loaded() const noexcept { return model_loaded_.load(std::memory_order_acquire); }
    const ModelLoadSummary& last_load_summary() const noexcept { return last_load_summary_; }
    const OnlineRouterHotsetTracker& hotset_tracker() const noexcept { return hotset_tracker_; }
    const RemoeTrustKlRouter& remoe_router() const noexcept { return remoe_router_; }

    // Thread-safe atomic telemetry accessors (relaxed ordering; zero-cost on Off fast path).
    std::uint64_t route_hook_calls() const noexcept {
        return route_hook_calls_.load(std::memory_order_relaxed);
    }
    std::uint64_t route_logits_calls() const noexcept {
        return route_logits_calls_.load(std::memory_order_relaxed);
    }
    std::uint64_t mall_pin_hits() const noexcept {
        return mall_pin_hits_.load(std::memory_order_relaxed);
    }
    std::uint64_t fallback_triggers() const noexcept {
        return fallback_triggers_.load(std::memory_order_relaxed);
    }
    std::uint64_t context_resize_calls() const noexcept {
        return context_resize_calls_.load(std::memory_order_relaxed);
    }
    std::uint64_t model_load_calls() const noexcept {
        return model_load_calls_.load(std::memory_order_relaxed);
    }

    Pr18TelemetrySnapshot telemetry_snapshot() const noexcept {
        Pr18TelemetrySnapshot snap{};
        snap.route_hook_calls = route_hook_calls_.load(std::memory_order_relaxed);
        snap.route_logits_calls = route_logits_calls_.load(std::memory_order_relaxed);
        snap.mall_pin_hits = mall_pin_hits_.load(std::memory_order_relaxed);
        snap.fallback_triggers = fallback_triggers_.load(std::memory_order_relaxed);
        snap.context_resize_calls = context_resize_calls_.load(std::memory_order_relaxed);
        snap.model_load_calls = model_load_calls_.load(std::memory_order_relaxed);
        return snap;
    }

    void reset_telemetry() noexcept {
        route_hook_calls_.store(0, std::memory_order_relaxed);
        route_logits_calls_.store(0, std::memory_order_relaxed);
        mall_pin_hits_.store(0, std::memory_order_relaxed);
        fallback_triggers_.store(0, std::memory_order_relaxed);
        context_resize_calls_.store(0, std::memory_order_relaxed);
        model_load_calls_.store(0, std::memory_order_relaxed);
    }

    void record_fallback_trigger(std::uint64_t count = 1) noexcept {
        if (count > 0) {
            fallback_triggers_.fetch_add(count, std::memory_order_relaxed);
        }
    }

    ModelLoadSummary on_model_load(double safe_vram_cap_mib,
                                   bool is_qwen4_27b_dense,
                                   std::uint32_t initial_ctx_tokens) {
        std::lock_guard<std::mutex> lock(state_mutex_);

        safe_vram_cap_mib_ = (safe_vram_cap_mib > 0.0) ? safe_vram_cap_mib : kRx7800XtSafeHipCapMiB;
        is_qwen4_27b_dense_ = is_qwen4_27b_dense;
        current_ctx_tokens_ = initial_ctx_tokens;

        cold_topk_cfg_ = ColdDynamicTopKConfig{};
        cold_topk_cfg_.enabled = flags_.cold_dynamic_topk;

        rebalancer_ = ElasticVramRebalancer(
            make_elastic_config(safe_vram_cap_mib_, flags_.elastic_vram_rebalance));
        mall_planner_ = Rdna3InfinityCacheExpertPinPlanner(make_mall_config(safe_vram_cap_mib_));
        hotset_tracker_ = OnlineRouterHotsetTracker(
            make_hotset_config(safe_vram_cap_mib_), flags_.online_hotset_tracker);
        remoe_router_ = RemoeTrustKlRouter(make_remoe_config(flags_));

        ModelLoadSummary summary{};
        summary.flags = flags_;
        summary.safe_vram_cap_mib = safe_vram_cap_mib_;
        summary.is_qwen4_27b_dense = is_qwen4_27b_dense_;
        summary.initial_ctx_tokens = initial_ctx_tokens;

        // Zero-overhead fast path when pack == Off and no individual override is enabled.
        if (fast_path_off_) {
            summary.mall_plan = mall_planner_.plan_with_gate(
                build_default_mall_descriptors(is_qwen4_27b_dense_), false);
            summary.elastic_plan = rebalancer_.plan_for_context(initial_ctx_tokens);
            summary.dflash2_plan.active = false;
            summary.dflash2_plan.delta_kld = 0.0;
            summary.fused_gdn_plan.active = false;
            summary.fused_gdn_plan.uses_hip_graphs = false;
            summary.fused_gdn_plan.delta_kld = 0.0;
            summary.peak_vram_mib = std::min(safe_vram_cap_mib_, summary.elastic_plan.peak_vram_mib);
            summary.estimated_delta_kld = 0.0;
            summary.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
            last_load_summary_ = summary;
            model_loaded_.store(true, std::memory_order_release);
            return summary;
        }

        model_load_calls_.fetch_add(1, std::memory_order_relaxed);

        // M1: Plan RDNA3 64 MiB Infinity Cache (MALL) pinning (lossless, Delta-KLD = 0.0).
        summary.mall_plan = mall_planner_.plan_with_gate(
            build_default_mall_descriptors(is_qwen4_27b_dense_), flags_.rdna3_mall_pin);
        if (summary.mall_plan.enabled && summary.mall_plan.pinned_tensor_count > 0) {
            mall_pin_hits_.fetch_add(
                static_cast<std::uint64_t>(summary.mall_plan.pinned_tensor_count),
                std::memory_order_relaxed);
        }

        // L1: Elastic VRAM Rebalancer initial context plan (lossless, Delta-KLD = 0.0).
        summary.elastic_plan = rebalancer_.plan_for_context(initial_ctx_tokens);

        // O1: DFlash-2 Parallel Block-Diffusion Speculative Decoding plan (exact rejection => Delta-KLD = 0.0).
        {
            strata::spec::DFlash2PlannerRequest dreq{};
            strata::spec::TargetModelFamily family = strata::spec::TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18;
            if (is_qwen4_27b_dense_) {
                family = (flags_.pack_mode == Pr18PackMode::Silver)
                             ? strata::spec::TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S
                             : strata::spec::TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M;
            } else {
                family = (flags_.pack_mode == Pr18PackMode::Silver)
                             ? strata::spec::TargetModelFamily::Qwen4_35B_A3B_MoE_Silver_PR18
                             : strata::spec::TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18;
            }
            dreq.target = strata::spec::make_target_profile(family);
            dreq.safe_hip_cap_mib = safe_vram_cap_mib_;
            summary.dflash2_plan = strata::spec::plan_dflash2_spec_decode(
                dreq, flags_.dflash2_block_draft ? "1" : "0");
        }

        // O3: Fused Gated DeltaNet (GDN) gfx1101 kernel schedule plan (algebraically exact => Delta-KLD = 0.0).
        {
            strata::kernels::GdnKernelConfig gdn_cfg{};
            summary.fused_gdn_plan = strata::kernels::plan_fused_gdn_gfx1101(
                gdn_cfg, flags_.fused_gdn_gfx1101 ? "1" : "0");
        }

        if (is_qwen4_27b_dense_) {
            // L2: Qwen4-27B Dense Day-0 Planner
            Qwen427BDenseConfig dense_cfg{};
            dense_cfg.enabled = flags_.qwen4_27b_dense_planner;
            dense_cfg.safe_hip_cap_mib = safe_vram_cap_mib_;
            Qwen427BDensePlanner dense_planner(dense_cfg);
            summary.dense_plan = dense_planner.plan(flags_.dense_mode, initial_ctx_tokens);

            summary.fully_vram_resident = summary.dense_plan.fully_vram_resident;
            summary.peak_vram_mib = summary.dense_plan.enabled
                                        ? summary.dense_plan.peak_vram_mib
                                        : std::min(safe_vram_cap_mib_, summary.elastic_plan.peak_vram_mib);
            summary.estimated_delta_kld = summary.dense_plan.delta_kld;
        } else {
            // MoE path (e.g. Qwen4-35B-A3B): K2 Mixed Cold Quant + K1 Cold Dynamic Top-K
            MixedColdQuantConfig k2_cfg{};
            k2_cfg.enabled = flags_.mixed_cold_quant;
            k2_cfg.safe_hip_cap_mib = safe_vram_cap_mib_;
            k2_cfg.cold_tail_format = flags_.cold_quant_format;
            k2_cfg.kld_budget = (flags_.kld_budget > 0.0)
                                    ? flags_.kld_budget
                                    : kFixedBaselineKldGoldCap;
            summary.mixed_quant_plan = plan_mixed_cold_quant(k2_cfg);

            const double k1_kld = flags_.cold_dynamic_topk ? kWaveLK1MeasuredDeltaKld : 0.0;
            const double k2_kld = flags_.mixed_cold_quant ? summary.mixed_quant_plan.estimated_delta_kld : 0.0;
            summary.estimated_delta_kld = k1_kld + k2_kld;

            summary.peak_vram_mib = flags_.mixed_cold_quant
                                        ? std::min(safe_vram_cap_mib_,
                                                   std::max(summary.elastic_plan.peak_vram_mib,
                                                            summary.mixed_quant_plan.total_vram_mib))
                                        : summary.elastic_plan.peak_vram_mib;
            summary.fully_vram_resident =
                (summary.mixed_quant_plan.planned_vram_experts >=
                 summary.mixed_quant_plan.total_model_experts);
        }

        summary.kld_tier = classify_fixed_baseline_kld(summary.estimated_delta_kld);
        if (summary.kld_tier == FixedBaselineKldTier::Reject ||
            summary.peak_vram_mib > safe_vram_cap_mib_ + 1e-6) {
            fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
        }

        last_load_summary_ = summary;
        model_loaded_.store(true, std::memory_order_release);
        return summary;
    }

    ElasticVramPlan on_context_resize(std::uint32_t new_ctx_tokens) {
        std::lock_guard<std::mutex> lock(state_mutex_);
        current_ctx_tokens_ = new_ctx_tokens;

        if (!fast_path_off_) {
            context_resize_calls_.fetch_add(1, std::memory_order_relaxed);
        }

        if (is_qwen4_27b_dense_) {
            Qwen427BDenseConfig dense_cfg{};
            dense_cfg.enabled = flags_.qwen4_27b_dense_planner;
            dense_cfg.safe_hip_cap_mib = safe_vram_cap_mib_;
            Qwen427BDensePlanner dense_planner(dense_cfg);
            const Qwen427BDensePlan dp = dense_planner.plan(flags_.dense_mode, new_ctx_tokens);

            ElasticVramPlan plan{};
            plan.enabled = flags_.elastic_vram_rebalance;
            plan.host_weight_reload_required = false;
            plan.context_tokens = new_ctx_tokens;
            plan.fixed_vram_mib = dp.weights_vram_mib + dp.hip_scratch_mib;
            plan.kv_cache_pool_mib = dp.kv_cache_allocated_mib;
            const double req_kv = (static_cast<double>(new_ctx_tokens) / 1024.0) *
                                  dense_cfg.int8_kv_mib_per_1k_tokens;
            plan.host_kv_spill_mib = std::max(0.0, req_kv - dp.kv_cache_allocated_mib);
            plan.expert_cache_pool_mib = 0.0;
            plan.peak_vram_mib = dp.enabled ? dp.peak_vram_mib
                                            : std::min(safe_vram_cap_mib_, plan.fixed_vram_mib);
            plan.headroom_mib = std::max(0.0, safe_vram_cap_mib_ - plan.peak_vram_mib);
            plan.resident_experts = dp.vram_pinned_layers;
            plan.total_experts = dp.total_layers;
            plan.vram_expert_coverage = (dp.total_layers > 0)
                                            ? static_cast<double>(dp.vram_pinned_layers) /
                                                  static_cast<double>(dp.total_layers)
                                            : 0.0;
            plan.delta_kld = 0.0;
            plan.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
            plan.valid = (plan.peak_vram_mib <= safe_vram_cap_mib_ + 1e-6);
            if (!fast_path_off_ && (!plan.valid || plan.host_kv_spill_mib > 0.0)) {
                fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
            }
            return plan;
        }

        ElasticVramPlan plan = rebalancer_.plan_for_context(new_ctx_tokens);
        if (!fast_path_off_ && (!plan.valid || plan.host_kv_spill_mib > 0.0)) {
            fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
        }
        return plan;
    }

    // O2: ReMoE Trust-KL in-place router logit temporal locality booster (zero-overhead no-op when disabled).
    RouterStepResult on_layer_route_logits(float* logits,
                                           std::size_t num_experts,
                                           const uint8_t* is_recent_or_vram_hot,
                                           std::size_t top_k = 8) {
        // Zero-overhead fast path when pack == Off or O2 router is disabled (no lock, no atomic RMW).
        if (fast_path_off_ || !flags_.remoe_trustkl_router) {
            RouterStepResult res{};
            res.delta_kld_vs_fixed_baseline = 0.0;
            res.applied_alpha = 0.0f;
            res.current_lambda_kl = remoe_router_.current_lambda_kl();
            res.observed_tier = TrustKlTier::Disabled;
            return res;
        }

        route_logits_calls_.fetch_add(1, std::memory_order_relaxed);

        // Defensive fallback on invalid input buffers.
        if (logits == nullptr || num_experts == 0 || is_recent_or_vram_hot == nullptr) {
            fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
            RouterStepResult res{};
            res.delta_kld_vs_fixed_baseline = 0.0;
            res.applied_alpha = 0.0f;
            res.current_lambda_kl = remoe_router_.current_lambda_kl();
            res.observed_tier = TrustKlTier::Disabled;
            return res;
        }

        std::lock_guard<std::mutex> lock(state_mutex_);
        const RouterStepResult res =
            remoe_router_.apply_in_place(logits, num_experts, is_recent_or_vram_hot, top_k);
        if (res.observed_tier == TrustKlTier::Reject) {
            fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
        }
        return res;
    }

    LayerRouteOutcome on_layer_route(std::uint32_t layer_id,
                                     const std::vector<RoutedExpertCandidate>& topk_candidates) {
        LayerRouteOutcome outcome{};
        outcome.layer_id = layer_id;

        // Zero-overhead fast path when pack == Off and no individual override is enabled.
        if (fast_path_off_) {
            outcome.kept_experts = topk_candidates;
            for (const auto& c : topk_candidates) {
                if (c.is_vram_hot) {
                    ++outcome.input_hot_count;
                    ++outcome.kept_hot_count;
                } else {
                    ++outcome.input_cold_count;
                    ++outcome.kept_cold_count;
                }
            }
            outcome.dropped_cold_count = 0;
            outcome.pruning_applied = false;
            outcome.hotset_recorded = false;
            outcome.hotset_activations_recorded = 0;
            outcome.routing_kld_estimate = 0.0;
            return outcome;
        }

        route_hook_calls_.fetch_add(1, std::memory_order_relaxed);

        // Fast path when both K1 and M2 are OFF (e.g. only MALL pin or O1/O3 enabled via env override).
        if (!flags_.cold_dynamic_topk && !flags_.online_hotset_tracker) {
            outcome.kept_experts = topk_candidates;
            for (const auto& c : topk_candidates) {
                if (c.is_vram_hot) {
                    ++outcome.input_hot_count;
                    ++outcome.kept_hot_count;
                } else {
                    ++outcome.input_cold_count;
                    ++outcome.kept_cold_count;
                }
            }
            if (flags_.rdna3_mall_pin && outcome.kept_hot_count > 0) {
                mall_pin_hits_.fetch_add(
                    static_cast<std::uint64_t>(outcome.kept_hot_count),
                    std::memory_order_relaxed);
            }
            outcome.dropped_cold_count = 0;
            outcome.pruning_applied = false;
            outcome.hotset_recorded = false;
            outcome.hotset_activations_recorded = 0;
            outcome.routing_kld_estimate = 0.0;
            return outcome;
        }

        // M2: Lossless O(1) EWMA hotset tracking (Delta-KLD = 0.0), synchronized for thread safety.
        if (flags_.online_hotset_tracker) {
            std::lock_guard<std::mutex> lock(state_mutex_);
            const auto& tcfg = hotset_tracker_.config();
            if (layer_id < tcfg.num_layers) {
                for (const auto& c : topk_candidates) {
                    if (c.expert_id >= 0 &&
                        static_cast<std::uint32_t>(c.expert_id) < tcfg.experts_per_layer) {
                        hotset_tracker_.record_activation(
                            layer_id, static_cast<std::uint32_t>(c.expert_id), c.weight);
                        ++outcome.hotset_activations_recorded;
                    }
                }
                outcome.hotset_recorded = (outcome.hotset_activations_recorded > 0);
            } else {
                fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
            }
        }

        // K1: Cold-Miss-Only Dynamic Top-K Pruning (100% preserves VRAM-resident hot experts).
        if (flags_.cold_dynamic_topk) {
            const ColdDynamicTopKResult res = prune_cold_tail_experts(topk_candidates, cold_topk_cfg_);
            outcome.kept_experts = res.kept_experts;
            outcome.dropped_cold_expert_ids = res.dropped_cold_expert_ids;
            outcome.input_hot_count = res.input_hot_count;
            outcome.kept_hot_count = res.kept_hot_count;
            outcome.input_cold_count = res.input_cold_count;
            outcome.kept_cold_count = res.kept_cold_count;
            outcome.dropped_cold_count = res.dropped_cold_count;
            outcome.pruning_applied = res.pruning_applied;
            outcome.routing_kld_estimate = res.routing_kld_estimate;
            if (flags_.kld_budget > 0.0 && outcome.routing_kld_estimate > flags_.kld_budget) {
                fallback_triggers_.fetch_add(1, std::memory_order_relaxed);
            }
        } else {
            outcome.kept_experts = topk_candidates;
            for (const auto& c : topk_candidates) {
                if (c.is_vram_hot) {
                    ++outcome.input_hot_count;
                    ++outcome.kept_hot_count;
                } else {
                    ++outcome.input_cold_count;
                    ++outcome.kept_cold_count;
                }
            }
            outcome.dropped_cold_count = 0;
            outcome.pruning_applied = false;
            outcome.routing_kld_estimate = 0.0;
        }

        if (flags_.rdna3_mall_pin && outcome.kept_hot_count > 0) {
            mall_pin_hits_.fetch_add(
                static_cast<std::uint64_t>(outcome.kept_hot_count),
                std::memory_order_relaxed);
        }

        return outcome;
    }

    std::string format_startup_banner() const {
        double est_kld = 0.0;
        FixedBaselineKldTier tier = FixedBaselineKldTier::GoldAutoAccept;
        double cap_mib = kRx7800XtSafeHipCapMiB;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            const bool loaded = model_loaded_.load(std::memory_order_acquire);
            est_kld = loaded ? last_load_summary_.estimated_delta_kld : 0.0;
            tier = loaded ? last_load_summary_.kld_tier : classify_fixed_baseline_kld(est_kld);
            cap_mib = safe_vram_cap_mib_;
        }

        const char* quant_label = flags_.mixed_cold_quant
                                      ? expert_quant_format_name(flags_.cold_quant_format)
                                      : "off";
        const char* remoe_label = flags_.remoe_trustkl_router
                                      ? trust_kl_tier_name(flags_.remoe_tier)
                                      : "off";
        char buf[512];
        std::snprintf(
            buf, sizeof(buf),
            "[STRATA PR18] pack=%s flags={mall=%d,hotset=%d,elastic=%d,k1_topk=%d,k2_quant=%s,"
            "l2_dense=%d,o1_dflash2=%d,o2_remoe=%s,o3_gdn=%d} "
            "kld_tier=%s(est_dKLD=%.6f) vram_cap=%.0fMiB",
            pr18_pack_mode_name(flags_.pack_mode),
            flags_.rdna3_mall_pin ? 1 : 0,
            flags_.online_hotset_tracker ? 1 : 0,
            flags_.elastic_vram_rebalance ? 1 : 0,
            flags_.cold_dynamic_topk ? 1 : 0,
            quant_label,
            flags_.qwen4_27b_dense_planner ? 1 : 0,
            flags_.dflash2_block_draft ? 1 : 0,
            remoe_label,
            flags_.fused_gdn_gfx1101 ? 1 : 0,
            fixed_baseline_kld_tier_name(tier),
            est_kld,
            cap_mib);
        return std::string(buf);
    }

    // Single-line JSON telemetry serializer for AGY (Neon) consumption.
    std::string format_json_telemetry() const {
        bool loaded = false;
        bool is_dense = false;
        double cap_mib = kRx7800XtSafeHipCapMiB;
        double peak_mib = 0.0;
        std::uint32_t ctx_tokens = 0;
        double est_kld = 0.0;
        FixedBaselineKldTier tier = FixedBaselineKldTier::GoldAutoAccept;
        {
            std::lock_guard<std::mutex> lock(state_mutex_);
            loaded = model_loaded_.load(std::memory_order_acquire);
            is_dense = is_qwen4_27b_dense_;
            cap_mib = safe_vram_cap_mib_;
            peak_mib = loaded ? last_load_summary_.peak_vram_mib : 0.0;
            ctx_tokens = current_ctx_tokens_;
            est_kld = loaded ? last_load_summary_.estimated_delta_kld : 0.0;
            tier = loaded ? last_load_summary_.kld_tier : classify_fixed_baseline_kld(est_kld);
        }

        const Pr18TelemetrySnapshot snap = telemetry_snapshot();
        const char* quant_label = flags_.mixed_cold_quant
                                      ? expert_quant_format_name(flags_.cold_quant_format)
                                      : "off";
        const char* remoe_label = flags_.remoe_trustkl_router
                                      ? trust_kl_tier_name(flags_.remoe_tier)
                                      : "off";

        char buf[1024];
        std::snprintf(
            buf, sizeof(buf),
            "{\"pack\":\"%s\",\"fast_path_off\":%s,\"model_loaded\":%s,\"is_dense\":%s,"
            "\"safe_vram_cap_mib\":%.1f,\"peak_vram_mib\":%.1f,\"ctx_tokens\":%" PRIu32 ","
            "\"estimated_delta_kld\":%.6f,\"kld_tier\":\"%s\","
            "\"flags\":{\"mall\":%d,\"hotset\":%d,\"elastic\":%d,\"k1_topk\":%d,"
            "\"k2_quant\":\"%s\",\"l2_dense\":%d,\"o1_dflash2\":%d,"
            "\"o2_remoe\":\"%s\",\"o3_gdn\":%d},"
            "\"telemetry\":{\"model_load_calls\":%" PRIu64 ",\"context_resize_calls\":%" PRIu64 ","
            "\"route_hook_calls\":%" PRIu64 ",\"route_logits_calls\":%" PRIu64 ","
            "\"mall_pin_hits\":%" PRIu64 ",\"fallback_triggers\":%" PRIu64 "}}",
            pr18_pack_mode_name(flags_.pack_mode),
            fast_path_off_ ? "true" : "false",
            loaded ? "true" : "false",
            is_dense ? "true" : "false",
            cap_mib,
            peak_mib,
            ctx_tokens,
            est_kld,
            fixed_baseline_kld_tier_name(tier),
            flags_.rdna3_mall_pin ? 1 : 0,
            flags_.online_hotset_tracker ? 1 : 0,
            flags_.elastic_vram_rebalance ? 1 : 0,
            flags_.cold_dynamic_topk ? 1 : 0,
            quant_label,
            flags_.qwen4_27b_dense_planner ? 1 : 0,
            flags_.dflash2_block_draft ? 1 : 0,
            remoe_label,
            flags_.fused_gdn_gfx1101 ? 1 : 0,
            snap.model_load_calls,
            snap.context_resize_calls,
            snap.route_hook_calls,
            snap.route_logits_calls,
            snap.mall_pin_hits,
            snap.fallback_triggers);
        return std::string(buf);
    }

private:
    static ElasticVramConfig make_elastic_config(double safe_vram_cap_mib, bool enabled) noexcept {
        ElasticVramConfig cfg{};
        cfg.enabled = enabled;
        cfg.safe_hip_cap_mib = safe_vram_cap_mib;
        return cfg;
    }

    static Rdna3MallConfig make_mall_config(double safe_vram_cap_mib) noexcept {
        Rdna3MallConfig cfg{};
        cfg.safe_hip_vram_cap_mib = static_cast<std::uint64_t>(std::max(0.0, safe_vram_cap_mib));
        return cfg;
    }

    static OnlineHotsetConfig make_hotset_config(double safe_vram_cap_mib) noexcept {
        OnlineHotsetConfig cfg{};
        cfg.safe_vram_cap_mib = safe_vram_cap_mib;
        return cfg;
    }

    static RemoeTrustKlConfig make_remoe_config(const Pr18SwitchboardFlags& flags) noexcept {
        if (!flags.remoe_trustkl_router || flags.remoe_tier == TrustKlTier::Disabled) {
            return RemoeTrustKlConfig::disabled();
        }
        if (flags.remoe_tier == TrustKlTier::SilverAcceptable) {
            return RemoeTrustKlConfig::silver_preset(true);
        }
        return RemoeTrustKlConfig::gold_preset(true);
    }

    static std::vector<MallTensorDescriptor> build_default_mall_descriptors(bool is_dense) {
        std::vector<MallTensorDescriptor> desc;
        if (is_dense) {
            desc.push_back(MallTensorDescriptor{1u, 0u, TensorRole::AttentionQkvO, 24ULL * kMiB, 1.0});
            desc.push_back(MallTensorDescriptor{2u, 1u, TensorRole::AttentionQkvO, 24ULL * kMiB, 1.0});
            desc.push_back(MallTensorDescriptor{3u, 2u, TensorRole::ColdInfrequentWeight, 256ULL * kMiB, 0.2});
        } else {
            desc.push_back(MallTensorDescriptor{1u, 0u, TensorRole::SharedExpert, 16ULL * kMiB, 1.0});
            desc.push_back(MallTensorDescriptor{2u, 0u, TensorRole::RouterWeights, 8ULL * kMiB, 1.0});
            desc.push_back(MallTensorDescriptor{3u, 0u, TensorRole::AttentionQkvO, 16ULL * kMiB, 1.0});
            desc.push_back(MallTensorDescriptor{4u, 0u, TensorRole::RoutedExpert, 8ULL * kMiB, 0.85});
            desc.push_back(MallTensorDescriptor{5u, 0u, TensorRole::ColdInfrequentWeight, 128ULL * kMiB, 0.05});
        }
        return desc;
    }

    Pr18SwitchboardFlags flags_{};
    bool fast_path_off_ = true;
    double safe_vram_cap_mib_ = kRx7800XtSafeHipCapMiB;
    bool is_qwen4_27b_dense_ = false;
    std::uint32_t current_ctx_tokens_ = 0;
    std::atomic<bool> model_loaded_{false};

    mutable std::mutex state_mutex_;
    ColdDynamicTopKConfig cold_topk_cfg_{};
    ElasticVramRebalancer rebalancer_;
    Rdna3InfinityCacheExpertPinPlanner mall_planner_;
    OnlineRouterHotsetTracker hotset_tracker_;
    RemoeTrustKlRouter remoe_router_;
    ModelLoadSummary last_load_summary_{};

    // Thread-safe atomic telemetry counters (PR #19 Lane 10)
    std::atomic<std::uint64_t> route_hook_calls_{0};
    std::atomic<std::uint64_t> route_logits_calls_{0};
    std::atomic<std::uint64_t> mall_pin_hits_{0};
    std::atomic<std::uint64_t> fallback_triggers_{0};
    std::atomic<std::uint64_t> context_resize_calls_{0};
    std::atomic<std::uint64_t> model_load_calls_{0};
};

}  // namespace strata::core
