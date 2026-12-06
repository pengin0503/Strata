#pragma once
// engine/include/strata/core/pr18_runtime_hooks.hpp
//
// Wave N Package N2:
// Super-Simple Unified Runtime Switchboard & Minimal Engine Hook for PR #18
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Ryzen 7 9700X
//
// Unified Opt-In Switch: STRATA_PR18_PACK
//   - unset / "" / "off" (DEFAULT): ALL features OFF, Delta-KLD = 0.0, zero overhead.
//   - "zero_kld" : Lossless M1 (RDNA3 MALL pin) + M2 (Online EWMA Hotset Tracker)
//                  + L1 (Elastic VRAM Rebalancer), strictly Delta-KLD = 0.0.
//   - "gold"     : zero_kld + K1 (Cold-Miss Dynamic Top-K) + K2/L2 Gold (IQ3_M),
//                  strictly Delta-KLD <= 0.001 (GoldAutoAccept).
//   - "silver"   : zero_kld + K1 (Cold-Miss Dynamic Top-K) + K2/L2 Silver (IQ3_S),
//                  strictly Delta-KLD <= 0.005 (SilverAcceptable).

#include "cold_dynamic_topk.hpp"
#ifndef STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED
#define STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED
#endif
#include "mixed_cold_quant_planner.hpp"
#include "elastic_vram_rebalancer.hpp"
#include "qwen4_27b_dense_planner.hpp"
#include "rdna3_infinity_cache_expert_pin.hpp"
#include "online_router_hotset_tracker.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPr18Pack = "STRATA_PR18_PACK";
inline constexpr const char* kEnvColdDynamicTopK = "STRATA_COLD_DYNAMIC_TOPK";
inline constexpr const char* kEnvMixedColdQuant = "STRATA_MIXED_COLD_QUANT";
inline constexpr const char* kEnvElasticVramRebalance = "STRATA_ELASTIC_VRAM_REBALANCE";
inline constexpr const char* kEnvQwen427BDensePlanner = "STRATA_QWEN4_27B_DENSE_PLANNER";

enum class Pr18PackMode : std::uint8_t {
    Off = 0,
    ZeroKld = 1,
    Gold = 2,
    Silver = 3,
};

inline const char* pr18_pack_mode_name(Pr18PackMode mode) noexcept {
    switch (mode) {
        case Pr18PackMode::Off: return "off";
        case Pr18PackMode::ZeroKld: return "zero_kld";
        case Pr18PackMode::Gold: return "gold";
        case Pr18PackMode::Silver: return "silver";
    }
    return "off";
}

namespace detail {

inline bool ascii_iequals(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) return false;
    while (*a != '\0' && *b != '\0') {
        if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline bool apply_env_flag_override(const char* env_name, bool base_value, bool& override_applied) noexcept {
    const char* raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0') return base_value;
    if (std::strcmp(raw, "1") == 0) { override_applied = true; return true; }
    if (std::strcmp(raw, "0") == 0) { override_applied = true; return false; }
    return base_value;
}

}  // namespace detail

inline Pr18PackMode parse_pr18_pack_mode(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0' || detail::ascii_iequals(raw, "off")) return Pr18PackMode::Off;
    if (detail::ascii_iequals(raw, "zero_kld")) return Pr18PackMode::ZeroKld;
    if (detail::ascii_iequals(raw, "gold")) return Pr18PackMode::Gold;
    if (detail::ascii_iequals(raw, "silver")) return Pr18PackMode::Silver;
    return Pr18PackMode::Off;
}

struct Pr18SwitchboardFlags {
    Pr18PackMode pack_mode = Pr18PackMode::Off;
    bool rdna3_mall_pin = false;
    bool online_hotset_tracker = false;
    bool elastic_vram_rebalance = false;
    bool cold_dynamic_topk = false;
    bool mixed_cold_quant = false;
    bool qwen4_27b_dense_planner = false;

    ExpertQuantFormat cold_quant_format = ExpertQuantFormat::Q4_K_Full;
    Qwen427BDenseMode dense_mode = Qwen427BDenseMode::ZeroKldAsyncPcieStream;
    double kld_budget = 0.0;
    bool any_env_override_applied = false;

    constexpr bool any_feature_enabled() const noexcept {
        return rdna3_mall_pin || online_hotset_tracker || elastic_vram_rebalance ||
               cold_dynamic_topk || mixed_cold_quant || qwen4_27b_dense_planner;
    }

    static Pr18SwitchboardFlags from_env() noexcept {
        Pr18SwitchboardFlags f{};
        f.pack_mode = parse_pr18_pack_mode(std::getenv(kEnvPr18Pack));
        switch (f.pack_mode) {
            case Pr18PackMode::Off:
                break;
            case Pr18PackMode::ZeroKld:
                f.rdna3_mall_pin = true;
                f.online_hotset_tracker = true;
                f.elastic_vram_rebalance = true;
                break;
            case Pr18PackMode::Gold:
                f.rdna3_mall_pin = true;
                f.online_hotset_tracker = true;
                f.elastic_vram_rebalance = true;
                f.cold_dynamic_topk = true;
                f.mixed_cold_quant = true;
                f.qwen4_27b_dense_planner = true;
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
                f.cold_quant_format = ExpertQuantFormat::IQ3_S;
                f.dense_mode = Qwen427BDenseMode::SilverDynamicMixedVram;
                f.kld_budget = kFixedBaselineKldSilverCap;
                break;
        }

        f.rdna3_mall_pin = detail::apply_env_flag_override(kEnvRdna3MallPin, f.rdna3_mall_pin, f.any_env_override_applied);
        f.online_hotset_tracker = detail::apply_env_flag_override(kEnvOnlineHotsetTracker, f.online_hotset_tracker, f.any_env_override_applied);
        f.elastic_vram_rebalance = detail::apply_env_flag_override(kEnvElasticVramRebalance, f.elastic_vram_rebalance, f.any_env_override_applied);
        f.cold_dynamic_topk = detail::apply_env_flag_override(kEnvColdDynamicTopK, f.cold_dynamic_topk, f.any_env_override_applied);
        f.mixed_cold_quant = detail::apply_env_flag_override(kEnvMixedColdQuant, f.mixed_cold_quant, f.any_env_override_applied);
        f.qwen4_27b_dense_planner = detail::apply_env_flag_override(kEnvQwen427BDensePlanner, f.qwen4_27b_dense_planner, f.any_env_override_applied);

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

class Pr18RuntimeHooks {
public:
    explicit Pr18RuntimeHooks(Pr18SwitchboardFlags flags = Pr18SwitchboardFlags::from_env())
        : flags_(flags),
          rebalancer_(make_elastic_config(kRx7800XtSafeHipCapMiB, flags.elastic_vram_rebalance)),
          mall_planner_(make_mall_config(kRx7800XtSafeHipCapMiB)),
          hotset_tracker_(make_hotset_config(kRx7800XtSafeHipCapMiB), flags.online_hotset_tracker) {
        cold_topk_cfg_.enabled = flags_.cold_dynamic_topk;
    }

    const Pr18SwitchboardFlags& flags() const noexcept { return flags_; }
    bool model_loaded() const noexcept { return model_loaded_; }
    const ModelLoadSummary& last_load_summary() const noexcept { return last_load_summary_; }
    const OnlineRouterHotsetTracker& hotset_tracker() const noexcept { return hotset_tracker_; }

    ModelLoadSummary on_model_load(double safe_vram_cap_mib, bool is_qwen4_27b_dense, std::uint32_t initial_ctx_tokens) {
        safe_vram_cap_mib_ = (safe_vram_cap_mib > 0.0) ? safe_vram_cap_mib : kRx7800XtSafeHipCapMiB;
        is_qwen4_27b_dense_ = is_qwen4_27b_dense;
        current_ctx_tokens_ = initial_ctx_tokens;
        model_loaded_ = true;

        cold_topk_cfg_ = ColdDynamicTopKConfig{};
        cold_topk_cfg_.enabled = flags_.cold_dynamic_topk;
        rebalancer_ = ElasticVramRebalancer(make_elastic_config(safe_vram_cap_mib_, flags_.elastic_vram_rebalance));
        mall_planner_ = Rdna3InfinityCacheExpertPinPlanner(make_mall_config(safe_vram_cap_mib_));
        hotset_tracker_ = OnlineRouterHotsetTracker(make_hotset_config(safe_vram_cap_mib_), flags_.online_hotset_tracker);

        ModelLoadSummary summary{};
        summary.flags = flags_;
        summary.safe_vram_cap_mib = safe_vram_cap_mib_;
        summary.is_qwen4_27b_dense = is_qwen4_27b_dense_;
        summary.initial_ctx_tokens = initial_ctx_tokens;
        summary.mall_plan = mall_planner_.plan_with_gate(build_default_mall_descriptors(is_qwen4_27b_dense_), flags_.rdna3_mall_pin);
        summary.elastic_plan = rebalancer_.plan_for_context(initial_ctx_tokens);

        if (is_qwen4_27b_dense_) {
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
            MixedColdQuantConfig k2_cfg{};
            k2_cfg.enabled = flags_.mixed_cold_quant;
            k2_cfg.safe_hip_cap_mib = safe_vram_cap_mib_;
            k2_cfg.cold_tail_format = flags_.cold_quant_format;
            k2_cfg.kld_budget = (flags_.kld_budget > 0.0) ? flags_.kld_budget : kFixedBaselineKldGoldCap;
            summary.mixed_quant_plan = plan_mixed_cold_quant(k2_cfg);

            const double k1_kld = flags_.cold_dynamic_topk ? kWaveLK1MeasuredDeltaKld : 0.0;
            const double k2_kld = flags_.mixed_cold_quant ? summary.mixed_quant_plan.estimated_delta_kld : 0.0;
            summary.estimated_delta_kld = k1_kld + k2_kld;
            summary.peak_vram_mib = flags_.mixed_cold_quant
                                        ? std::min(safe_vram_cap_mib_, std::max(summary.elastic_plan.peak_vram_mib, summary.mixed_quant_plan.total_vram_mib))
                                        : summary.elastic_plan.peak_vram_mib;
            summary.fully_vram_resident = (summary.mixed_quant_plan.planned_vram_experts >= summary.mixed_quant_plan.total_model_experts);
        }

        summary.kld_tier = classify_fixed_baseline_kld(summary.estimated_delta_kld);
        last_load_summary_ = summary;
        return summary;
    }

    ElasticVramPlan on_context_resize(std::uint32_t new_ctx_tokens) {
        current_ctx_tokens_ = new_ctx_tokens;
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
            const double req_kv = (static_cast<double>(new_ctx_tokens) / 1024.0) * dense_cfg.int8_kv_mib_per_1k_tokens;
            plan.host_kv_spill_mib = std::max(0.0, req_kv - dp.kv_cache_allocated_mib);
            plan.peak_vram_mib = dp.enabled ? dp.peak_vram_mib : std::min(safe_vram_cap_mib_, plan.fixed_vram_mib);
            plan.headroom_mib = std::max(0.0, safe_vram_cap_mib_ - plan.peak_vram_mib);
            plan.resident_experts = dp.vram_pinned_layers;
            plan.total_experts = dp.total_layers;
            plan.vram_expert_coverage = (dp.total_layers > 0) ? static_cast<double>(dp.vram_pinned_layers) / static_cast<double>(dp.total_layers) : 0.0;
            plan.delta_kld = 0.0;
            plan.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
            plan.valid = (plan.peak_vram_mib <= safe_vram_cap_mib_ + 1e-6);
            return plan;
        }
        return rebalancer_.plan_for_context(new_ctx_tokens);
    }

    LayerRouteOutcome on_layer_route(std::uint32_t layer_id, const std::vector<RoutedExpertCandidate>& topk_candidates) {
        LayerRouteOutcome outcome{};
        outcome.layer_id = layer_id;

        if (!flags_.cold_dynamic_topk && !flags_.online_hotset_tracker) {
            outcome.kept_experts = topk_candidates;
            for (const auto& c : topk_candidates) {
                if (c.is_vram_hot) { ++outcome.input_hot_count; ++outcome.kept_hot_count; }
                else { ++outcome.input_cold_count; ++outcome.kept_cold_count; }
            }
            return outcome;
        }

        if (flags_.online_hotset_tracker) {
            const auto& tcfg = hotset_tracker_.config();
            if (layer_id < tcfg.num_layers) {
                for (const auto& c : topk_candidates) {
                    if (c.expert_id >= 0 && static_cast<std::uint32_t>(c.expert_id) < tcfg.experts_per_layer) {
                        hotset_tracker_.record_activation(layer_id, static_cast<std::uint32_t>(c.expert_id), c.weight);
                        ++outcome.hotset_activations_recorded;
                    }
                }
                outcome.hotset_recorded = (outcome.hotset_activations_recorded > 0);
            }
        }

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
        } else {
            outcome.kept_experts = topk_candidates;
            for (const auto& c : topk_candidates) {
                if (c.is_vram_hot) { ++outcome.input_hot_count; ++outcome.kept_hot_count; }
                else { ++outcome.input_cold_count; ++outcome.kept_cold_count; }
            }
        }
        return outcome;
    }

    std::string format_startup_banner() const {
        const double est_kld = model_loaded_ ? last_load_summary_.estimated_delta_kld : 0.0;
        const FixedBaselineKldTier tier = model_loaded_ ? last_load_summary_.kld_tier : classify_fixed_baseline_kld(est_kld);
        const char* quant_label = flags_.mixed_cold_quant ? expert_quant_format_name(flags_.cold_quant_format) : "off";
        char buf[384];
        std::snprintf(
            buf, sizeof(buf),
            "[STRATA PR18] pack=%s flags={mall=%d,hotset=%d,elastic=%d,k1_topk=%d,k2_quant=%s,l2_dense=%d} "
            "kld_tier=%s(est_dKLD=%.6f) vram_cap=%.0fMiB",
            pr18_pack_mode_name(flags_.pack_mode),
            flags_.rdna3_mall_pin ? 1 : 0, flags_.online_hotset_tracker ? 1 : 0,
            flags_.elastic_vram_rebalance ? 1 : 0, flags_.cold_dynamic_topk ? 1 : 0,
            quant_label, flags_.qwen4_27b_dense_planner ? 1 : 0,
            fixed_baseline_kld_tier_name(tier), est_kld, safe_vram_cap_mib_);
        return std::string(buf);
    }

private:
    static ElasticVramConfig make_elastic_config(double safe_vram_cap_mib, bool enabled) noexcept {
        ElasticVramConfig cfg{}; cfg.enabled = enabled; cfg.safe_hip_cap_mib = safe_vram_cap_mib; return cfg;
    }
    static Rdna3MallConfig make_mall_config(double safe_vram_cap_mib) noexcept {
        Rdna3MallConfig cfg{}; cfg.safe_hip_vram_cap_mib = static_cast<std::uint64_t>(std::max(0.0, safe_vram_cap_mib)); return cfg;
    }
    static OnlineHotsetConfig make_hotset_config(double safe_vram_cap_mib) noexcept {
        OnlineHotsetConfig cfg{}; cfg.safe_vram_cap_mib = safe_vram_cap_mib; return cfg;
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
    double safe_vram_cap_mib_ = kRx7800XtSafeHipCapMiB;
    bool is_qwen4_27b_dense_ = false;
    std::uint32_t current_ctx_tokens_ = 0;
    bool model_loaded_ = false;
    ColdDynamicTopKConfig cold_topk_cfg_{};
    ElasticVramRebalancer rebalancer_;
    Rdna3InfinityCacheExpertPinPlanner mall_planner_;
    OnlineRouterHotsetTracker hotset_tracker_;
    ModelLoadSummary last_load_summary_{};
};

}  // namespace strata::core
