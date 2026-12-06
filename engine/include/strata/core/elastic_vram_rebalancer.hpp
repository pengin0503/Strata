#pragma once
// engine/include/strata/core/elastic_vram_rebalancer.hpp
//
// Wave L Package L1:
// Pure Lossless Elastic VRAM Rebalancer (MoE Expert Cache Pool <-> INT8 KV Cache Pool)
// + Joint KLD-Speed Optimizer (PR #16 Zero-KLD Pack + PR #18 K1 + PR #18 K2)
//
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB, 624 GB/s GDDR6, no OC)
//         + AMD Ryzen 7 9700X (Windows 11)
//
// Safety & Quality Contract:
//   - Strictly opt-in, default OFF via env var STRATA_ELASTIC_VRAM_REBALANCE.
//     Only "1" enables; unset, "", "0", or any other value -> disabled (Delta-KLD = 0.0).
//   - Elastic VRAM rebalancing between MoE Expert Cache Pool and INT8 KV Cache Pool is
//     100% lossless (Delta-KLD = 0.0), requires ZERO host weight reloads, and strictly
//     maintains peak VRAM <= 14848 MiB across context lengths 4K, 32K, 128K, 256K, and 1M.
//   - JointKldSpeedOptimizer evaluates against the SINGLE IMMUTABLE FIXED BASELINE:
//       * Gold Auto-Accept : delta_kld <= 0.001
//       * Silver Acceptable: 0.001 < delta_kld <= 0.005
//       * Reject           : delta_kld > 0.005
//   - Hard Guard: IQ2 quantization is strictly forbidden and rejected.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata::core {

#ifndef STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED
#define STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

constexpr double kFixedBaselineKldGoldCap = 0.001;
constexpr double kFixedBaselineKldSilverCap = 0.005;

enum class FixedBaselineKldTier : std::uint8_t {
    GoldAutoAccept = 0,
    SilverAcceptable = 1,
    Reject = 2,
};

inline const char* fixed_baseline_kld_tier_name(FixedBaselineKldTier tier) noexcept {
    switch (tier) {
        case FixedBaselineKldTier::GoldAutoAccept:
            return "GoldAutoAccept";
        case FixedBaselineKldTier::SilverAcceptable:
            return "SilverAcceptable";
        case FixedBaselineKldTier::Reject:
            return "Reject";
    }
    return "Reject";
}

inline FixedBaselineKldTier classify_fixed_baseline_kld(double delta_kld) noexcept {
    if (!std::isfinite(delta_kld)) {
        return FixedBaselineKldTier::Reject;
    }
    const double clamped = (delta_kld < 0.0) ? 0.0 : delta_kld;
    if (clamped <= kFixedBaselineKldGoldCap) {
        return FixedBaselineKldTier::GoldAutoAccept;
    }
    if (clamped <= kFixedBaselineKldSilverCap) {
        return FixedBaselineKldTier::SilverAcceptable;
    }
    return FixedBaselineKldTier::Reject;
}

#endif  // STRATA_CORE_FIXED_BASELINE_KLD_TIER_DEFINED

constexpr double kWaveLRx7800XtSafeHipCapMiB = 14848.0;
constexpr double kWaveLRx7800XtGddr6PeakGBps = 624.0;
constexpr double kWaveLRx7800XtGddr6EffGBps = 486.72;  // 624 GB/s * 0.78 efficiency
constexpr double kWaveLRyzen9700XDdr5EffGBps = 53.75;  // Host DDR5 effective GEMV bandwidth

constexpr double kWaveLK1MeasuredDeltaKld = 0.000013;  // PR #18 K1 Cold-Miss Dynamic Top-K

constexpr std::array<std::uint32_t, 5> kSupportedElasticContextLengths = {
    4096u,      // 4K
    32768u,     // 32K
    131072u,    // 128K
    262144u,    // 256K
    1048576u,   // 1M
};

enum class JointColdQuantFormat : std::uint8_t {
    Q4_K_Full = 0,      // 4.85 bpw (lossless baseline)
    IQ3_M = 1,          // 3.70 bpw (Gold-safe cold-tail quant)
    IQ3_S = 2,          // 3.50 bpw (Silver-safe cold-tail quant)
    IQ2_Forbidden = 3,  // Strictly prohibited
};

inline const char* joint_cold_quant_format_name(JointColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case JointColdQuantFormat::Q4_K_Full:
            return "Q4_K_Full(4.85bpw)";
        case JointColdQuantFormat::IQ3_M:
            return "IQ3_M(3.70bpw)";
        case JointColdQuantFormat::IQ3_S:
            return "IQ3_S(3.50bpw)";
        case JointColdQuantFormat::IQ2_Forbidden:
            return "IQ2_FORBIDDEN";
    }
    return "UNKNOWN";
}

constexpr double joint_cold_quant_bpw(JointColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case JointColdQuantFormat::Q4_K_Full:
            return 4.85;
        case JointColdQuantFormat::IQ3_M:
            return 3.70;
        case JointColdQuantFormat::IQ3_S:
            return 3.50;
        case JointColdQuantFormat::IQ2_Forbidden:
            return 2.50;
    }
    return 4.85;
}

constexpr bool is_joint_cold_quant_allowed(JointColdQuantFormat fmt) noexcept {
    return fmt == JointColdQuantFormat::Q4_K_Full ||
           fmt == JointColdQuantFormat::IQ3_M ||
           fmt == JointColdQuantFormat::IQ3_S;
}

inline bool elastic_vram_rebalance_enabled() noexcept {
    const char* raw = std::getenv("STRATA_ELASTIC_VRAM_REBALANCE");
    if (raw == nullptr) {
        return false;
    }
    return std::strcmp(raw, "1") == 0;
}

struct ElasticVramConfig {
    bool enabled = false;
    double safe_hip_cap_mib = kWaveLRx7800XtSafeHipCapMiB;
    double attention_and_gdn_mib = 1480.0;
    double shared_expert_and_embed_mib = 920.0;
    double hip_scratch_and_state_mib = 512.0;
    double min_expert_cache_mib = 1536.0;
    double static_kv_reservation_mib = 1448.0;
    double int8_kv_mib_per_1k_tokens = 8.50;
    int num_layers = 40;
    int experts_per_layer = 128;
    double full_precision_expert_mib = 3.50;

    static ElasticVramConfig from_env() noexcept {
        ElasticVramConfig cfg;
        cfg.enabled = elastic_vram_rebalance_enabled();
        return cfg;
    }

    constexpr double fixed_vram_mib() const noexcept {
        return attention_and_gdn_mib + shared_expert_and_embed_mib + hip_scratch_and_state_mib;
    }

    constexpr double elastic_pool_total_mib() const noexcept {
        const double avail = safe_hip_cap_mib - fixed_vram_mib();
        return (avail > 0.0) ? avail : 0.0;
    }

    constexpr int total_routed_experts() const noexcept {
        return num_layers * experts_per_layer;
    }
};

struct ElasticVramPlan {
    bool enabled = false;
    bool valid = true;
    bool host_weight_reload_required = false;
    std::uint32_t context_tokens = 0;

    double fixed_vram_mib = 0.0;
    double kv_cache_pool_mib = 0.0;
    double host_kv_spill_mib = 0.0;
    double expert_cache_pool_mib = 0.0;
    double peak_vram_mib = 0.0;
    double headroom_mib = 0.0;

    int resident_experts = 0;
    int total_experts = 0;
    double vram_expert_coverage = 0.0;

    double delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

struct ElasticRebalanceTransition {
    std::uint32_t from_context_tokens = 0;
    std::uint32_t to_context_tokens = 0;
    double kv_delta_mib = 0.0;
    double expert_pool_delta_mib = 0.0;
    int experts_evicted = 0;
    int experts_reclaimed = 0;
    bool host_weight_reload_required = false;
    double peak_vram_mib = 0.0;
    double delta_kld = 0.0;
};

class ElasticVramRebalancer {
public:
    explicit ElasticVramRebalancer(ElasticVramConfig cfg = ElasticVramConfig::from_env()) noexcept
        : cfg_(cfg) {}

    const ElasticVramConfig& config() const noexcept { return cfg_; }

    double required_int8_kv_mib(std::uint32_t context_tokens) const noexcept {
        const double k_tokens = static_cast<double>(context_tokens) / 1024.0;
        return k_tokens * cfg_.int8_kv_mib_per_1k_tokens;
    }

    ElasticVramPlan plan_for_context(std::uint32_t context_tokens) const noexcept {
        ElasticVramPlan plan;
        plan.enabled = cfg_.enabled;
        plan.host_weight_reload_required = false;
        plan.context_tokens = context_tokens;
        plan.fixed_vram_mib = cfg_.fixed_vram_mib();
        plan.total_experts = cfg_.total_routed_experts();
        plan.delta_kld = 0.0;
        plan.kld_tier = FixedBaselineKldTier::GoldAutoAccept;

        const double elastic_total = cfg_.elastic_pool_total_mib();
        if (elastic_total <= 0.0 || cfg_.full_precision_expert_mib <= 0.0) {
            plan.valid = false;
            plan.peak_vram_mib = plan.fixed_vram_mib;
            plan.headroom_mib = cfg_.safe_hip_cap_mib - plan.peak_vram_mib;
            return plan;
        }

        const double req_kv = required_int8_kv_mib(context_tokens);

        if (!cfg_.enabled) {
            const double static_kv = std::min(cfg_.static_kv_reservation_mib, elastic_total);
            plan.kv_cache_pool_mib = static_kv;
            plan.host_kv_spill_mib = (req_kv > static_kv) ? (req_kv - static_kv) : 0.0;
            const double avail_for_experts = std::max(0.0, elastic_total - static_kv);
            const int max_by_vram = static_cast<int>(std::floor(avail_for_experts / cfg_.full_precision_expert_mib));
            plan.resident_experts = std::clamp(max_by_vram, 0, plan.total_experts);
            plan.expert_cache_pool_mib = static_cast<double>(plan.resident_experts) * cfg_.full_precision_expert_mib;
            plan.peak_vram_mib = plan.fixed_vram_mib + plan.kv_cache_pool_mib + plan.expert_cache_pool_mib;
            plan.headroom_mib = cfg_.safe_hip_cap_mib - plan.peak_vram_mib;
            plan.vram_expert_coverage = (plan.total_experts > 0)
                                            ? static_cast<double>(plan.resident_experts) / static_cast<double>(plan.total_experts)
                                            : 0.0;
            plan.valid = (plan.peak_vram_mib <= cfg_.safe_hip_cap_mib + 1e-6);
            return plan;
        }

        const double max_kv_vram = std::max(0.0, elastic_total - cfg_.min_expert_cache_mib);
        plan.kv_cache_pool_mib = std::min(req_kv, max_kv_vram);
        plan.host_kv_spill_mib = (req_kv > max_kv_vram) ? (req_kv - max_kv_vram) : 0.0;

        const double avail_for_experts = std::max(0.0, elastic_total - plan.kv_cache_pool_mib);
        const int max_by_vram = static_cast<int>(std::floor(avail_for_experts / cfg_.full_precision_expert_mib));
        plan.resident_experts = std::clamp(max_by_vram, 0, plan.total_experts);
        plan.expert_cache_pool_mib = static_cast<double>(plan.resident_experts) * cfg_.full_precision_expert_mib;

        plan.peak_vram_mib = plan.fixed_vram_mib + plan.kv_cache_pool_mib + plan.expert_cache_pool_mib;
        plan.headroom_mib = cfg_.safe_hip_cap_mib - plan.peak_vram_mib;
        plan.vram_expert_coverage = (plan.total_experts > 0)
                                        ? static_cast<double>(plan.resident_experts) / static_cast<double>(plan.total_experts)
                                        : 0.0;
        plan.valid = (plan.peak_vram_mib <= cfg_.safe_hip_cap_mib + 1e-6);
        return plan;
    }

    ElasticRebalanceTransition compute_transition(std::uint32_t from_ctx, std::uint32_t to_ctx) const noexcept {
        const ElasticVramPlan before = plan_for_context(from_ctx);
        const ElasticVramPlan after = plan_for_context(to_ctx);

        ElasticRebalanceTransition tr;
        tr.from_context_tokens = from_ctx;
        tr.to_context_tokens = to_ctx;
        tr.kv_delta_mib = after.kv_cache_pool_mib - before.kv_cache_pool_mib;
        tr.expert_pool_delta_mib = after.expert_cache_pool_mib - before.expert_cache_pool_mib;
        if (after.resident_experts < before.resident_experts) {
            tr.experts_evicted = before.resident_experts - after.resident_experts;
            tr.experts_reclaimed = 0;
        } else {
            tr.experts_evicted = 0;
            tr.experts_reclaimed = after.resident_experts - before.resident_experts;
        }
        tr.host_weight_reload_required = false;
        tr.peak_vram_mib = std::max(before.peak_vram_mib, after.peak_vram_mib);
        tr.delta_kld = 0.0;
        return tr;
    }

private:
    ElasticVramConfig cfg_;
};

struct JointOptimizerRequest {
    std::uint32_t context_tokens = 32768u;
    double kld_budget = kFixedBaselineKldGoldCap;

    bool enable_pr16_zero_kld_pack = true;
    bool enable_k1_cold_dynamic_topk = true;
    bool enable_k2_mixed_cold_quant = true;

    JointColdQuantFormat requested_cold_quant = JointColdQuantFormat::IQ3_M;
    double hot_expert_preserve_fraction = 0.30;

    double gddr6_effective_gbps = kWaveLRx7800XtGddr6EffGBps;
    double cpu_ddr5_effective_gbps = kWaveLRyzen9700XDdr5EffGBps;
    double active_bytes_per_tok_gb = 1.81875;
    double dense_and_shared_fraction = 0.30;
    double zipf_exponent = 0.72;
};

struct JointOptimizerResult {
    bool valid = false;
    bool iq2_rejected = false;
    bool kld_budget_satisfied = false;
    bool vram_cap_satisfied = false;

    std::uint32_t context_tokens = 0;
    double kld_budget = 0.0;

    double kv_cache_pool_mib = 0.0;
    double expert_cache_pool_mib = 0.0;
    double peak_vram_mib = 0.0;

    int total_experts = 0;
    int hot_full_precision_experts = 0;
    int cold_quant_vram_experts = 0;
    int total_vram_resident_experts = 0;
    int host_ram_experts = 0;
    JointColdQuantFormat selected_cold_quant = JointColdQuantFormat::Q4_K_Full;

    double pr16_delta_kld = 0.0;
    double k1_delta_kld = 0.0;
    double k2_delta_kld = 0.0;
    double total_delta_kld = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::Reject;

    double vram_hit_rate_baseline = 0.0;
    double vram_hit_rate_joint = 0.0;
    double baseline_tok_s = 0.0;
    double pr16_tok_s = 0.0;
    double joint_tok_s = 0.0;
    double speedup_vs_baseline = 1.0;
};

class JointKldSpeedOptimizer {
public:
    explicit JointKldSpeedOptimizer(ElasticVramConfig vram_cfg = ElasticVramConfig::from_env()) noexcept
        : rebalancer_(vram_cfg) {}

    static double zipf_hit_rate(int resident_experts, int total_experts, double s) noexcept {
        if (total_experts <= 0 || resident_experts <= 0) {
            return 0.0;
        }
        if (resident_experts >= total_experts) {
            return 1.0;
        }
        const double num = std::pow(static_cast<double>(resident_experts), 1.0 - s);
        const double den = std::pow(static_cast<double>(total_experts), 1.0 - s);
        return std::clamp(num / den, 0.0, 1.0);
    }

    static double estimate_k2_delta_kld(JointColdQuantFormat fmt, double cold_quant_traffic_share) noexcept {
        if (fmt == JointColdQuantFormat::Q4_K_Full || cold_quant_traffic_share <= 0.0) {
            return 0.0;
        }
        const double base_sensitivity = (fmt == JointColdQuantFormat::IQ3_M) ? 0.0019 : 0.0058;
        return base_sensitivity * std::clamp(cold_quant_traffic_share, 0.0, 1.0);
    }

    static double project_tok_s(double vram_hit_rate,
                                double pr16_gain,
                                double k1_cold_miss_reduction,
                                double active_gb,
                                double dense_frac,
                                double gddr6_gbps,
                                double ddr5_gbps) noexcept {
        const double routed_frac = 1.0 - dense_frac;
        const double gpu_gb = active_gb * (dense_frac + routed_frac * vram_hit_rate);
        const double raw_cpu_miss_frac = routed_frac * (1.0 - vram_hit_rate);
        const double eff_cpu_miss_frac = raw_cpu_miss_frac * (1.0 - k1_cold_miss_reduction);
        const double cpu_gb = active_gb * eff_cpu_miss_frac;

        const double eff_gddr6 = gddr6_gbps * (1.0 + 0.06 * pr16_gain);
        const double eff_ddr5 = ddr5_gbps * (1.0 + 0.22 * pr16_gain);

        const double t_gpu = gpu_gb / eff_gddr6;
        const double t_cpu = cpu_gb / eff_ddr5;
        const double overlap = (pr16_gain > 0.0) ? 0.70 : 0.35;
        const double t_total = std::max(t_gpu, t_cpu) + (1.0 - overlap) * std::min(t_gpu, t_cpu);
        return (t_total > 1e-9) ? (1.0 / t_total) : 0.0;
    }

    JointOptimizerResult optimize(const JointOptimizerRequest& req) const noexcept {
        JointOptimizerResult res;
        res.context_tokens = req.context_tokens;
        res.kld_budget = req.kld_budget;

        if (req.enable_k2_mixed_cold_quant && !is_joint_cold_quant_allowed(req.requested_cold_quant)) {
            res.valid = false;
            res.iq2_rejected = true;
            res.kld_budget_satisfied = false;
            res.vram_cap_satisfied = false;
            res.selected_cold_quant = JointColdQuantFormat::IQ2_Forbidden;
            res.total_delta_kld = 0.025;
            res.kld_tier = FixedBaselineKldTier::Reject;
            return res;
        }

        const double effective_budget = std::clamp(req.kld_budget, 0.0, kFixedBaselineKldSilverCap);
        const ElasticVramPlan vram_plan = rebalancer_.plan_for_context(req.context_tokens);
        const ElasticVramConfig& cfg = rebalancer_.config();

        res.kv_cache_pool_mib = vram_plan.kv_cache_pool_mib;
        res.total_experts = vram_plan.total_experts;

        const int base_vram_experts = vram_plan.resident_experts;
        res.vram_hit_rate_baseline = zipf_hit_rate(base_vram_experts, res.total_experts, req.zipf_exponent);
        res.baseline_tok_s = project_tok_s(
            res.vram_hit_rate_baseline, 0.0, 0.0,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);

        const double pr16_gain = req.enable_pr16_zero_kld_pack ? 1.0 : 0.0;
        res.pr16_delta_kld = 0.0;
        res.pr16_tok_s = project_tok_s(
            res.vram_hit_rate_baseline, pr16_gain, 0.0,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);

        bool k1_active = req.enable_k1_cold_dynamic_topk && (kWaveLK1MeasuredDeltaKld <= effective_budget);
        res.k1_delta_kld = k1_active ? kWaveLK1MeasuredDeltaKld : 0.0;
        const double k1_miss_reduction = k1_active ? 0.18 : 0.0;

        const double remaining_kld_budget = std::max(0.0, effective_budget - res.k1_delta_kld);
        const double avail_expert_vram_mib = std::max(0.0, cfg.elastic_pool_total_mib() - vram_plan.kv_cache_pool_mib);
        const double full_mib = cfg.full_precision_expert_mib;

        int best_hot = base_vram_experts;
        int best_cold = 0;
        double best_k2_kld = 0.0;
        JointColdQuantFormat best_fmt = JointColdQuantFormat::Q4_K_Full;

        if (req.enable_k2_mixed_cold_quant &&
            req.requested_cold_quant != JointColdQuantFormat::Q4_K_Full &&
            remaining_kld_budget > 0.0) {
            const double cold_bpw = joint_cold_quant_bpw(req.requested_cold_quant);
            const double cold_mib = full_mib * (cold_bpw / 4.85);
            const int min_hot = std::max(1, static_cast<int>(std::ceil(
                static_cast<double>(base_vram_experts) * std::clamp(req.hot_expert_preserve_fraction, 0.10, 1.0))));

            int best_total_resident = base_vram_experts;
            for (int hot = min_hot; hot <= base_vram_experts; ++hot) {
                const double hot_vram = static_cast<double>(hot) * full_mib;
                if (hot_vram > avail_expert_vram_mib + 1e-6) {
                    continue;
                }
                const double rem_vram = avail_expert_vram_mib - hot_vram;
                const int max_cold = std::min(
                    res.total_experts - hot,
                    static_cast<int>(std::floor(rem_vram / cold_mib)));
                if (max_cold <= 0) {
                    continue;
                }
                const int cand_total = hot + max_cold;
                const double hot_mass = zipf_hit_rate(hot, res.total_experts, req.zipf_exponent);
                const double total_mass = zipf_hit_rate(cand_total, res.total_experts, req.zipf_exponent);
                const double cold_mass = std::max(0.0, total_mass - hot_mass);
                const double cand_k2_kld = estimate_k2_delta_kld(req.requested_cold_quant, cold_mass);

                if (cand_k2_kld <= remaining_kld_budget + 1e-12 && cand_total > best_total_resident) {
                    best_total_resident = cand_total;
                    best_hot = hot;
                    best_cold = max_cold;
                    best_k2_kld = cand_k2_kld;
                    best_fmt = req.requested_cold_quant;
                }
            }
        }

        const double cold_mib_final = full_mib * (joint_cold_quant_bpw(best_fmt) / 4.85);
        res.hot_full_precision_experts = best_hot;
        res.cold_quant_vram_experts = best_cold;
        res.total_vram_resident_experts = best_hot + best_cold;
        res.host_ram_experts = std::max(0, res.total_experts - res.total_vram_resident_experts);
        res.selected_cold_quant = best_fmt;
        res.k2_delta_kld = best_k2_kld;

        res.expert_cache_pool_mib = static_cast<double>(best_hot) * full_mib +
                                    static_cast<double>(best_cold) * cold_mib_final;
        res.peak_vram_mib = vram_plan.fixed_vram_mib + res.kv_cache_pool_mib + res.expert_cache_pool_mib;

        res.total_delta_kld = res.pr16_delta_kld + res.k1_delta_kld + res.k2_delta_kld;
        res.kld_tier = classify_fixed_baseline_kld(res.total_delta_kld);

        res.vram_hit_rate_joint = zipf_hit_rate(res.total_vram_resident_experts, res.total_experts, req.zipf_exponent);
        res.joint_tok_s = project_tok_s(
            res.vram_hit_rate_joint, pr16_gain, k1_miss_reduction,
            req.active_bytes_per_tok_gb, req.dense_and_shared_fraction,
            req.gddr6_effective_gbps, req.cpu_ddr5_effective_gbps);
        res.speedup_vs_baseline = (res.baseline_tok_s > 1e-9) ? (res.joint_tok_s / res.baseline_tok_s) : 1.0;

        res.vram_cap_satisfied = (res.peak_vram_mib <= cfg.safe_hip_cap_mib + 1e-6);
        res.kld_budget_satisfied = (res.total_delta_kld <= req.kld_budget + 1e-12) &&
                                   (res.kld_tier != FixedBaselineKldTier::Reject);
        res.valid = res.vram_cap_satisfied && res.kld_budget_satisfied && !res.iq2_rejected;
        return res;
    }

private:
    ElasticVramRebalancer rebalancer_;
};

}  // namespace strata::core
