#pragma once
// engine/include/strata/core/mixed_cold_quant_planner.hpp
//
// PR #18 Package K2:
// Hot-Untouched + Cold-Tail Mixed-Precision Expert Allocation Planner
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Qwen4-35B-A3B
//
// Safety & Quality Contract:
//   - Strictly opt-in, default OFF via env var STRATA_MIXED_COLD_QUANT.
//     Only "1" enables; unset, "", "0", or any other value -> disabled (Delta-KLD = 0.0).
//   - Keeps Attention, Shared Expert, GDN, and top hot routed experts at full precision
//     (4.85 bpw Q4_K / Q8_0).
//   - Assigns mid/cold tail experts to IQ3_M (3.70 bpw) or IQ3_S (3.50 bpw) ONLY within
//     the fixed-baseline KLD budget (<= 0.001 Gold target or <= 0.005 Silver cap).
//   - NEVER permits IQ2 quantization.

#include "cold_dynamic_topk.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

constexpr double kRx7800XtSafeHipCapMiB = 14848.0;
constexpr double kFullPrecisionQ4KBpw = 4.85;
constexpr double kFullPrecisionQ80Bpw = 8.50;
constexpr double kColdQuantIq3MBpw = 3.70;
constexpr double kColdQuantIq3SBpw = 3.50;

enum class ExpertQuantFormat : std::uint8_t {
    Q4_K_Full = 0,     // 4.85 bpw (hot routed experts / full baseline)
    Q8_0_Full = 1,     // 8.50 bpw (sensitive attention / GDN / shared anchors)
    IQ3_M = 2,         // 3.70 bpw (Gold-safe cold-tail compression)
    IQ3_S = 3,         // 3.50 bpw (Silver-safe cold-tail compression)
    IQ2_Forbidden = 4, // Strictly prohibited (never allowed)
};

inline const char* expert_quant_format_name(ExpertQuantFormat fmt) noexcept {
    switch (fmt) {
        case ExpertQuantFormat::Q4_K_Full:
            return "Q4_K_Full(4.85bpw)";
        case ExpertQuantFormat::Q8_0_Full:
            return "Q8_0_Full(8.50bpw)";
        case ExpertQuantFormat::IQ3_M:
            return "IQ3_M(3.70bpw)";
        case ExpertQuantFormat::IQ3_S:
            return "IQ3_S(3.50bpw)";
        case ExpertQuantFormat::IQ2_Forbidden:
            return "IQ2_FORBIDDEN";
    }
    return "UNKNOWN";
}

constexpr double expert_quant_format_bpw(ExpertQuantFormat fmt) noexcept {
    switch (fmt) {
        case ExpertQuantFormat::Q4_K_Full:
            return kFullPrecisionQ4KBpw;
        case ExpertQuantFormat::Q8_0_Full:
            return kFullPrecisionQ80Bpw;
        case ExpertQuantFormat::IQ3_M:
            return kColdQuantIq3MBpw;
        case ExpertQuantFormat::IQ3_S:
            return kColdQuantIq3SBpw;
        case ExpertQuantFormat::IQ2_Forbidden:
            return 2.50;
    }
    return kFullPrecisionQ4KBpw;
}

constexpr bool is_cold_quant_format_allowed(ExpertQuantFormat fmt) noexcept {
    return fmt == ExpertQuantFormat::Q4_K_Full ||
           fmt == ExpertQuantFormat::IQ3_M ||
           fmt == ExpertQuantFormat::IQ3_S;
}

inline bool mixed_cold_quant_enabled() noexcept {
    const char* raw = std::getenv("STRATA_MIXED_COLD_QUANT");
    if (raw == nullptr) {
        return false;
    }
    return std::strcmp(raw, "1") == 0;
}

struct MixedColdQuantConfig {
    bool enabled = false;

    // Hardware budget: RX 7800 XT Safe HIP Cap (14848 MiB)
    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;

    // Fixed full-precision VRAM residents (Attention + Shared Expert + GDN + Embeddings + KV + HIP scratch)
    double attention_and_gdn_mib = 1480.0;
    double shared_expert_and_embed_mib = 920.0;
    double kv_cache_and_scratch_mib = 1448.0;

    // Qwen4-35B-A3B routed expert topology (40 layers x 128 routed experts = 5120 total)
    int num_layers = 40;
    int experts_per_layer = 128;
    double full_precision_expert_mib = 3.50;  // 6.05M params/expert @ 4.85 bpw

    // Hot-untouched preservation & cold-tail quantization target
    double hot_expert_preserve_fraction = 0.30;  // Fraction of baseline VRAM experts kept at 4.85 bpw
    ExpertQuantFormat cold_tail_format = ExpertQuantFormat::IQ3_M;
    double kld_budget = kFixedBaselineKldGoldCap;  // Default Gold (<= 0.001); Silver allows <= 0.005

    // Roofline anchors for MTP-off decode tok/s projection (RX 7800 XT + host DDR5)
    double gddr6_effective_gbps = 486.72;     // 624 GB/s * 0.78 efficiency
    double cpu_ddr5_effective_gbps = 53.75;   // Host DDR5 effective GEMV bandwidth
    double active_bytes_per_tok_gb = 1.81875; // 3.0B active params @ 4.85 bpw
    double dense_and_shared_fraction = 0.30;  // Always VRAM-resident dense/shared share
    double zipf_exponent = 0.72;              // Routed expert access skew

    static MixedColdQuantConfig from_env() noexcept {
        MixedColdQuantConfig cfg;
        cfg.enabled = mixed_cold_quant_enabled();
        return cfg;
    }
};

struct MixedColdQuantPlan {
    bool enabled = false;
    bool plan_valid = true;
    bool iq2_strictly_blocked = true;

    // Full-precision anchors (always untouched)
    bool attention_full_precision = true;
    bool shared_expert_full_precision = true;
    bool gdn_full_precision = true;

    ExpertQuantFormat applied_cold_format = ExpertQuantFormat::Q4_K_Full;

    int total_model_experts = 0;
    int baseline_vram_experts = 0;
    int hot_full_precision_experts = 0;
    int cold_compressed_vram_experts = 0;
    int planned_vram_experts = 0;
    int extra_vram_experts_gained = 0;
    double extra_vram_experts_pct = 0.0;

    double fixed_vram_mib = 0.0;
    double hot_experts_vram_mib = 0.0;
    double cold_experts_vram_mib = 0.0;
    double total_vram_mib = 0.0;
    double vram_headroom_mib = 0.0;

    double baseline_hit_rate = 0.0;
    double planned_hit_rate = 0.0;
    double hit_rate_uplift = 0.0;

    double estimated_delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;

    double baseline_mtp_off_tok_s = 0.0;
    double projected_mtp_off_tok_s = 0.0;
    double mtp_off_tok_s_uplift_pct = 0.0;
};

namespace detail {

// Computes cumulative Zipfian hit rate for placing the top `k` of `n` experts in VRAM.
inline double zipf_cumulative_hit_rate(int k, int n, double s) noexcept {
    if (n <= 0 || k <= 0) {
        return 0.0;
    }
    if (k >= n) {
        return 1.0;
    }
    double num = 0.0;
    double den = 0.0;
    for (int rank = 1; rank <= n; ++rank) {
        const double w = 1.0 / std::pow(static_cast<double>(rank), s);
        den += w;
        if (rank <= k) {
            num += w;
        }
    }
    return (den > 0.0) ? (num / den) : 0.0;
}

inline double project_mtp_off_tok_s(double hit_rate,
                                    double active_bytes_per_tok_gb,
                                    double dense_and_shared_fraction,
                                    double gddr6_effective_gbps,
                                    double cpu_ddr5_effective_gbps,
                                    double cold_vram_bpw_ratio) noexcept {
    const double clamped_hit = std::clamp(hit_rate, 0.0, 1.0);
    const double routed_fraction = 1.0 - dense_and_shared_fraction;
    const double dense_gb = active_bytes_per_tok_gb * dense_and_shared_fraction;
    // VRAM-resident routed experts benefit slightly from lower cold-tail bpw on GDDR6.
    const double routed_vram_gb =
        active_bytes_per_tok_gb * routed_fraction * clamped_hit * cold_vram_bpw_ratio;
    const double routed_cpu_gb =
        active_bytes_per_tok_gb * routed_fraction * (1.0 - clamped_hit);

    const double vram_time_s = (dense_gb + routed_vram_gb) / gddr6_effective_gbps;
    const double cpu_time_s = routed_cpu_gb / cpu_ddr5_effective_gbps;
    const double total_time_s = vram_time_s + cpu_time_s;
    return (total_time_s > 0.0) ? (1.0 / total_time_s) : 0.0;
}

}  // namespace detail

inline MixedColdQuantPlan plan_mixed_cold_quant(const MixedColdQuantConfig& cfg) noexcept {
    MixedColdQuantPlan plan;
    plan.enabled = cfg.enabled;
    plan.iq2_strictly_blocked = true;
    plan.attention_full_precision = true;
    plan.shared_expert_full_precision = true;
    plan.gdn_full_precision = true;

    plan.total_model_experts = std::max(1, cfg.num_layers * cfg.experts_per_layer);
    plan.fixed_vram_mib =
        cfg.attention_and_gdn_mib + cfg.shared_expert_and_embed_mib + cfg.kv_cache_and_scratch_mib;

    const double expert_budget_mib = std::max(0.0, cfg.safe_hip_cap_mib - plan.fixed_vram_mib);
    plan.baseline_vram_experts = std::min(
        plan.total_model_experts,
        static_cast<int>(std::floor(expert_budget_mib / cfg.full_precision_expert_mib)));

    plan.baseline_hit_rate = detail::zipf_cumulative_hit_rate(
        plan.baseline_vram_experts, plan.total_model_experts, cfg.zipf_exponent);
    plan.baseline_mtp_off_tok_s = detail::project_mtp_off_tok_s(
        plan.baseline_hit_rate,
        cfg.active_bytes_per_tok_gb,
        cfg.dense_and_shared_fraction,
        cfg.gddr6_effective_gbps,
        cfg.cpu_ddr5_effective_gbps,
        1.0);

    // Strictly opt-in OFF path: exact uniform 4.85 bpw baseline, Delta-KLD = 0.0.
    if (!cfg.enabled) {
        plan.applied_cold_format = ExpertQuantFormat::Q4_K_Full;
        plan.hot_full_precision_experts = plan.baseline_vram_experts;
        plan.cold_compressed_vram_experts = 0;
        plan.planned_vram_experts = plan.baseline_vram_experts;
        plan.extra_vram_experts_gained = 0;
        plan.extra_vram_experts_pct = 0.0;
        plan.hot_experts_vram_mib =
            static_cast<double>(plan.hot_full_precision_experts) * cfg.full_precision_expert_mib;
        plan.cold_experts_vram_mib = 0.0;
        plan.total_vram_mib = plan.fixed_vram_mib + plan.hot_experts_vram_mib;
        plan.vram_headroom_mib = cfg.safe_hip_cap_mib - plan.total_vram_mib;
        plan.planned_hit_rate = plan.baseline_hit_rate;
        plan.hit_rate_uplift = 0.0;
        plan.estimated_delta_kld = 0.0;
        plan.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
        plan.projected_mtp_off_tok_s = plan.baseline_mtp_off_tok_s;
        plan.mtp_off_tok_s_uplift_pct = 0.0;
        return plan;
    }

    // Hard guard: IQ2 is strictly prohibited regardless of requested budget.
    if (!is_cold_quant_format_allowed(cfg.cold_tail_format)) {
        plan.plan_valid = false;
        plan.applied_cold_format = cfg.cold_tail_format;
        plan.estimated_delta_kld = 0.025;  // Representative IQ2 degradation (> 0.005 Reject)
        plan.kld_tier = FixedBaselineKldTier::Reject;
        plan.total_vram_mib = plan.fixed_vram_mib;
        plan.vram_headroom_mib = cfg.safe_hip_cap_mib - plan.total_vram_mib;
        return plan;
    }

    const double cold_bpw = expert_quant_format_bpw(cfg.cold_tail_format);
    const double cold_expert_mib =
        cfg.full_precision_expert_mib * (cold_bpw / kFullPrecisionQ4KBpw);

    const double clamped_hot_frac = std::clamp(cfg.hot_expert_preserve_fraction, 0.10, 1.0);
    plan.hot_full_precision_experts = std::min(
        plan.baseline_vram_experts,
        static_cast<int>(std::round(static_cast<double>(plan.baseline_vram_experts) *
                                    clamped_hot_frac)));
    plan.hot_experts_vram_mib =
        static_cast<double>(plan.hot_full_precision_experts) * cfg.full_precision_expert_mib;

    const double remaining_vram_for_cold_mib =
        std::max(0.0, expert_budget_mib - plan.hot_experts_vram_mib);
    const int max_remaining_model_experts =
        std::max(0, plan.total_model_experts - plan.hot_full_precision_experts);
    plan.cold_compressed_vram_experts = std::min(
        max_remaining_model_experts,
        static_cast<int>(std::floor(remaining_vram_for_cold_mib / cold_expert_mib)));

    plan.cold_experts_vram_mib =
        static_cast<double>(plan.cold_compressed_vram_experts) * cold_expert_mib;
    plan.planned_vram_experts =
        plan.hot_full_precision_experts + plan.cold_compressed_vram_experts;
    plan.extra_vram_experts_gained =
        std::max(0, plan.planned_vram_experts - plan.baseline_vram_experts);
    if (plan.baseline_vram_experts > 0) {
        plan.extra_vram_experts_pct =
            100.0 * static_cast<double>(plan.extra_vram_experts_gained) /
            static_cast<double>(plan.baseline_vram_experts);
    }

    plan.total_vram_mib =
        plan.fixed_vram_mib + plan.hot_experts_vram_mib + plan.cold_experts_vram_mib;
    plan.vram_headroom_mib = cfg.safe_hip_cap_mib - plan.total_vram_mib;
    plan.applied_cold_format = cfg.cold_tail_format;

    // Zipfian hit-rate uplift from additional VRAM-resident experts.
    plan.planned_hit_rate = detail::zipf_cumulative_hit_rate(
        plan.planned_vram_experts, plan.total_model_experts, cfg.zipf_exponent);
    plan.hit_rate_uplift = plan.planned_hit_rate - plan.baseline_hit_rate;

    // Fixed-baseline Delta-KLD model:
    //   Attention, Shared Expert, GDN, and top hot routed experts are 100% untouched.
    //   Only the mid/cold VRAM tail mass (hit_rate(planned) - hit_rate(hot)) incurs
    //   quantization error relative to 4.85 bpw Q4_K.
    const double hot_mass = detail::zipf_cumulative_hit_rate(
        plan.hot_full_precision_experts, plan.total_model_experts, cfg.zipf_exponent);
    const double compressed_tail_mass = std::max(0.0, plan.planned_hit_rate - hot_mass);

    double format_base_kld_coeff = 0.0;
    if (cfg.cold_tail_format == ExpertQuantFormat::IQ3_M) {
        format_base_kld_coeff = 0.0020;  // Cold-tail IQ3_M sensitivity coefficient
    } else if (cfg.cold_tail_format == ExpertQuantFormat::IQ3_S) {
        format_base_kld_coeff = 0.0080;  // Cold-tail IQ3_S sensitivity coefficient
    }
    plan.estimated_delta_kld = format_base_kld_coeff * compressed_tail_mass;
    plan.kld_tier = classify_fixed_baseline_kld(plan.estimated_delta_kld);

    // Validate against both VRAM cap and caller's KLD budget (capped at Silver 0.005).
    const double effective_kld_cap = std::min(cfg.kld_budget, kFixedBaselineKldSilverCap);
    plan.plan_valid = (plan.total_vram_mib <= cfg.safe_hip_cap_mib + 1e-9) &&
                      (plan.estimated_delta_kld <= effective_kld_cap) &&
                      (plan.kld_tier != FixedBaselineKldTier::Reject);

    // Weighted average bpw ratio for VRAM-resident routed experts.
    const double hot_share_of_vram_mass =
        (plan.planned_hit_rate > 0.0) ? (hot_mass / plan.planned_hit_rate) : 1.0;
    const double cold_share_of_vram_mass = 1.0 - hot_share_of_vram_mass;
    const double avg_vram_bpw_ratio =
        hot_share_of_vram_mass * 1.0 +
        cold_share_of_vram_mass * (cold_bpw / kFullPrecisionQ4KBpw);

    plan.projected_mtp_off_tok_s = detail::project_mtp_off_tok_s(
        plan.planned_hit_rate,
        cfg.active_bytes_per_tok_gb,
        cfg.dense_and_shared_fraction,
        cfg.gddr6_effective_gbps,
        cfg.cpu_ddr5_effective_gbps,
        avg_vram_bpw_ratio);
    if (plan.baseline_mtp_off_tok_s > 0.0) {
        plan.mtp_off_tok_s_uplift_pct =
            100.0 * (plan.projected_mtp_off_tok_s - plan.baseline_mtp_off_tok_s) /
            plan.baseline_mtp_off_tok_s;
    }

    return plan;
}

}  // namespace strata::core
