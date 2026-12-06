#pragma once
// engine/include/strata/core/cold_dynamic_topk.hpp
//
// PR #18 Package K1:
// Fixed-Baseline KLD-Gated Cold-Miss-Only Dynamic Top-K Pruning
// Target: AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Qwen4-35B-A3B
//
// Safety & Quality Contract:
//   - Strictly opt-in, default OFF via env var STRATA_COLD_DYNAMIC_TOPK.
//     Only "1" enables; unset, "", "0", or any other value -> disabled (Delta-KLD = 0.0).
//   - NEVER prunes VRAM-resident hot experts (100% preserved regardless of router weight).
//   - Prunes at most max_cold_drops (default 2) tail CPU-offloaded cold experts ONLY when
//     normalized router weight w_k < weight_threshold (default 0.025) AND remaining active
//     experts >= min_active_experts (default 6), then renormalizes remaining weights to 1.0.
//   - Fixed-Baseline KLD Tier Classifier against exact top-8 baseline:
//       <= 0.001 -> GoldAutoAccept
//       <= 0.005 -> SilverAcceptable
//       >  0.005 -> Reject

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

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

inline bool cold_dynamic_topk_enabled() noexcept {
    const char* raw = std::getenv("STRATA_COLD_DYNAMIC_TOPK");
    if (raw == nullptr) {
        return false;
    }
    return std::strcmp(raw, "1") == 0;
}

struct ColdDynamicTopKConfig {
    bool enabled = false;
    int base_top_k = 8;
    int max_cold_drops = 2;
    int min_active_experts = 6;
    double weight_threshold = 0.025;
    double delta_kld_when_disabled = 0.0;

    static ColdDynamicTopKConfig from_env() noexcept {
        ColdDynamicTopKConfig cfg;
        cfg.enabled = cold_dynamic_topk_enabled();
        cfg.delta_kld_when_disabled = 0.0;
        return cfg;
    }
};

struct RoutedExpertCandidate {
    int expert_id = 0;
    double weight = 0.0;
    bool is_vram_hot = false;
};

struct ColdDynamicTopKResult {
    std::vector<RoutedExpertCandidate> kept_experts;
    std::vector<int> dropped_cold_expert_ids;
    int input_hot_count = 0;
    int kept_hot_count = 0;
    int input_cold_count = 0;
    int kept_cold_count = 0;
    int dropped_cold_count = 0;
    double dropped_weight_mass = 0.0;
    double renormalized_weight_sum = 0.0;
    double routing_kld_estimate = 0.0;
    bool pruning_applied = false;
};

inline ColdDynamicTopKResult prune_cold_tail_experts(
    const std::vector<RoutedExpertCandidate>& candidates,
    const ColdDynamicTopKConfig& cfg) {
    ColdDynamicTopKResult res;
    if (candidates.empty()) {
        return res;
    }

    // Normalize input weights to form the exact top-K baseline distribution.
    std::vector<RoutedExpertCandidate> normalized = candidates;
    double total_weight = 0.0;
    for (const auto& c : normalized) {
        if (c.weight > 0.0) {
            total_weight += c.weight;
        }
    }
    if (total_weight > 0.0) {
        for (auto& c : normalized) {
            c.weight = (c.weight > 0.0) ? (c.weight / total_weight) : 0.0;
        }
    } else {
        const double uniform = 1.0 / static_cast<double>(normalized.size());
        for (auto& c : normalized) {
            c.weight = uniform;
        }
    }

    for (const auto& c : normalized) {
        if (c.is_vram_hot) {
            ++res.input_hot_count;
        } else {
            ++res.input_cold_count;
        }
    }

    // Opt-in OFF fast path: exact baseline, zero pruning, Delta-KLD = 0.0.
    if (!cfg.enabled) {
        res.kept_experts = normalized;
        res.kept_hot_count = res.input_hot_count;
        res.kept_cold_count = res.input_cold_count;
        res.dropped_cold_count = 0;
        res.dropped_weight_mass = 0.0;
        res.renormalized_weight_sum = 1.0;
        res.routing_kld_estimate = 0.0;
        res.pruning_applied = false;
        return res;
    }

    // Collect indices of eligible CPU-offloaded cold experts strictly below threshold.
    // VRAM-resident hot experts are NEVER added to eligible_cold_indices.
    std::vector<std::size_t> eligible_cold_indices;
    eligible_cold_indices.reserve(normalized.size());
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        if (!normalized[i].is_vram_hot && normalized[i].weight < cfg.weight_threshold) {
            eligible_cold_indices.push_back(i);
        }
    }

    // Sort tail-first (smallest router weight first; deterministic tie-break by expert_id).
    std::sort(eligible_cold_indices.begin(), eligible_cold_indices.end(),
              [&normalized](std::size_t a, std::size_t b) {
                  if (normalized[a].weight != normalized[b].weight) {
                      return normalized[a].weight < normalized[b].weight;
                  }
                  return normalized[a].expert_id < normalized[b].expert_id;
              });

    const int max_drops_by_floor =
        std::max(0, static_cast<int>(normalized.size()) - cfg.min_active_experts);
    const int allowed_drops = std::min(std::max(0, cfg.max_cold_drops), max_drops_by_floor);

    std::vector<bool> drop_mask(normalized.size(), false);
    int drops = 0;
    for (std::size_t idx : eligible_cold_indices) {
        if (drops >= allowed_drops) {
            break;
        }
        drop_mask[idx] = true;
        res.dropped_cold_expert_ids.push_back(normalized[idx].expert_id);
        res.dropped_weight_mass += normalized[idx].weight;
        ++drops;
    }

    double kept_weight_sum = 0.0;
    res.kept_experts.reserve(normalized.size() - static_cast<std::size_t>(drops));
    for (std::size_t i = 0; i < normalized.size(); ++i) {
        if (!drop_mask[i]) {
            res.kept_experts.push_back(normalized[i]);
            kept_weight_sum += normalized[i].weight;
            if (normalized[i].is_vram_hot) {
                ++res.kept_hot_count;
            } else {
                ++res.kept_cold_count;
            }
        }
    }

    // Renormalize remaining weights to sum to 1.0.
    if (kept_weight_sum > 0.0) {
        double verify_sum = 0.0;
        for (auto& c : res.kept_experts) {
            c.weight /= kept_weight_sum;
            verify_sum += c.weight;
        }
        res.renormalized_weight_sum = verify_sum;
    }

    res.dropped_cold_count = drops;
    res.pruning_applied = (drops > 0);

    // Per-layer routing perturbation estimate: quadratic in dropped tail mass.
    if (drops > 0 && kept_weight_sum > 0.0) {
        const double tail = res.dropped_weight_mass;
        res.routing_kld_estimate = 0.5 * tail * tail;
    } else {
        res.routing_kld_estimate = 0.0;
    }

    return res;
}

struct Qwen4ColdPruningSimConfig {
    int num_layers = 40;
    int num_tokens = 64;
    int top_k = 8;
    int vocab_channels = 64;
    // Per-cold-expert CPU DDR5 GEMV cost on RX 7800 XT host (3.50 MiB @ 53.75 GB/s ≈ 0.0683 ms).
    double ms_per_cold_expert_miss = 0.0683;
    ColdDynamicTopKConfig pruning_cfg{};
};

struct Qwen4ColdPruningSimReport {
    int layers_simulated = 0;
    int tokens_simulated = 0;
    int total_hot_experts_seen = 0;
    int total_hot_experts_preserved = 0;
    int baseline_cold_misses = 0;
    int pruned_cold_misses = 0;
    int cold_misses_eliminated = 0;
    double cold_miss_reduction_pct = 0.0;
    double estimated_ms_per_tok_saved = 0.0;
    double delta_kld_vs_fixed_baseline = 0.0;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

namespace detail {

inline std::uint64_t splitmix64_hash(std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double hash_unit_signed(std::uint64_t seed) noexcept {
    const std::uint64_t h = splitmix64_hash(seed);
    const double u = static_cast<double>(h & 0xFFFFFFFFULL) / 4294967295.0;
    return 2.0 * u - 1.0;  // [-1.0, +1.0]
}

inline double hash_unit_01(std::uint64_t seed) noexcept {
    const std::uint64_t h = splitmix64_hash(seed);
    return static_cast<double>(h & 0xFFFFFFFFULL) / 4294967295.0;  // [0.0, 1.0]
}

inline std::vector<double> softmax_stable(const std::vector<double>& logits) {
    std::vector<double> probs(logits.size(), 0.0);
    if (logits.empty()) {
        return probs;
    }
    const double max_v = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        probs[i] = std::exp(logits[i] - max_v);
        sum += probs[i];
    }
    if (sum > 0.0) {
        for (double& p : probs) {
            p /= sum;
        }
    }
    return probs;
}

inline double kl_divergence(const std::vector<double>& p_base,
                            const std::vector<double>& p_test) noexcept {
    if (p_base.size() != p_test.size()) {
        return 0.0;
    }
    double kl = 0.0;
    constexpr double kEps = 1e-15;
    for (std::size_t i = 0; i < p_base.size(); ++i) {
        const double p = p_base[i];
        if (p > kEps) {
            const double q = std::max(p_test[i], kEps);
            kl += p * std::log(p / q);
        }
    }
    return (kl < 0.0) ? 0.0 : kl;
}

}  // namespace detail

inline Qwen4ColdPruningSimReport simulate_qwen4_40layer_cold_pruning(
    const Qwen4ColdPruningSimConfig& sim_cfg) {
    Qwen4ColdPruningSimReport report;
    report.layers_simulated = sim_cfg.num_layers;
    report.tokens_simulated = sim_cfg.num_tokens;

    // Realistic Qwen4-35B-A3B top-8 router weight profile (strong head, sub-2.5% tail ranks 7-8).
    constexpr std::array<double, 8> kBaseTop8Profile = {
        0.310, 0.220, 0.165, 0.115, 0.085, 0.068, 0.021, 0.016};

    const int V = std::max(8, sim_cfg.vocab_channels);
    const double layer_residual_scale = 1.0 / std::sqrt(static_cast<double>(sim_cfg.num_layers));
    double total_token_kld = 0.0;

    for (int tok = 0; tok < sim_cfg.num_tokens; ++tok) {
        std::vector<double> base_logits(static_cast<std::size_t>(V), 0.0);
        std::vector<double> pruned_logits(static_cast<std::size_t>(V), 0.0);

        // Dense attention + shared expert logit anchor (identical for baseline and pruned).
        for (int v = 0; v < V; ++v) {
            const double dense_contrib =
                1.40 * detail::hash_unit_signed(static_cast<std::uint64_t>(tok) * 1009ULL +
                                                static_cast<std::uint64_t>(v) * 17ULL);
            base_logits[static_cast<std::size_t>(v)] = dense_contrib;
            pruned_logits[static_cast<std::size_t>(v)] = dense_contrib;
        }

        for (int layer = 0; layer < sim_cfg.num_layers; ++layer) {
            std::vector<RoutedExpertCandidate> layer_candidates;
            layer_candidates.reserve(static_cast<std::size_t>(sim_cfg.top_k));

            for (int r = 0; r < sim_cfg.top_k; ++r) {
                const std::uint64_t seed =
                    static_cast<std::uint64_t>(tok) * 131071ULL +
                    static_cast<std::uint64_t>(layer) * 1031ULL +
                    static_cast<std::uint64_t>(r) * 37ULL;
                const int expert_id = static_cast<int>(detail::splitmix64_hash(seed) % 128ULL);
                const double jitter = 0.85 + 0.30 * detail::hash_unit_01(seed + 7ULL);
                const double w =
                    kBaseTop8Profile[static_cast<std::size_t>(r % 8)] * jitter;
                // Higher-ranked experts are more likely to be VRAM-resident hot experts.
                const double hot_prob = (r < 4) ? 0.72 : ((r < 6) ? 0.45 : 0.28);
                const bool is_hot = (detail::hash_unit_01(seed + 13ULL) < hot_prob);

                layer_candidates.push_back(RoutedExpertCandidate{expert_id, w, is_hot});
            }

            // Fixed exact top-8 baseline (pruning disabled).
            ColdDynamicTopKConfig exact_cfg = sim_cfg.pruning_cfg;
            exact_cfg.enabled = false;
            const ColdDynamicTopKResult base_res =
                prune_cold_tail_experts(layer_candidates, exact_cfg);

            // Candidate cold-miss-only dynamic pruning.
            const ColdDynamicTopKResult pruned_res =
                prune_cold_tail_experts(layer_candidates, sim_cfg.pruning_cfg);

            report.total_hot_experts_seen += pruned_res.input_hot_count;
            report.total_hot_experts_preserved += pruned_res.kept_hot_count;
            report.baseline_cold_misses += base_res.input_cold_count;
            report.pruned_cold_misses += pruned_res.kept_cold_count;

            // Accumulate routed MoE contribution to fixed logit channels.
            auto accumulate_experts = [&](const std::vector<RoutedExpertCandidate>& experts,
                                          std::vector<double>& logits) {
                for (const auto& e : experts) {
                    const double scale = 0.35 * layer_residual_scale * e.weight;
                    for (int v = 0; v < V; ++v) {
                        const std::uint64_t eseed =
                            static_cast<std::uint64_t>(layer) * 65537ULL +
                            static_cast<std::uint64_t>(e.expert_id) * 257ULL +
                            static_cast<std::uint64_t>(v) * 13ULL;
                        logits[static_cast<std::size_t>(v)] +=
                            scale * detail::hash_unit_signed(eseed);
                    }
                }
            };

            accumulate_experts(base_res.kept_experts, base_logits);
            accumulate_experts(pruned_res.kept_experts, pruned_logits);
        }

        const std::vector<double> p_base = detail::softmax_stable(base_logits);
        const std::vector<double> p_pruned = detail::softmax_stable(pruned_logits);
        total_token_kld += detail::kl_divergence(p_base, p_pruned);
    }

    report.cold_misses_eliminated = report.baseline_cold_misses - report.pruned_cold_misses;
    if (report.baseline_cold_misses > 0) {
        report.cold_miss_reduction_pct =
            100.0 * static_cast<double>(report.cold_misses_eliminated) /
            static_cast<double>(report.baseline_cold_misses);
    }
    if (sim_cfg.num_tokens > 0) {
        const double misses_saved_per_tok =
            static_cast<double>(report.cold_misses_eliminated) /
            static_cast<double>(sim_cfg.num_tokens);
        report.estimated_ms_per_tok_saved =
            misses_saved_per_tok * sim_cfg.ms_per_cold_expert_miss;
        report.delta_kld_vs_fixed_baseline =
            total_token_kld / static_cast<double>(sim_cfg.num_tokens);
    }

    if (!sim_cfg.pruning_cfg.enabled) {
        report.delta_kld_vs_fixed_baseline = 0.0;
        report.estimated_ms_per_tok_saved = 0.0;
        report.cold_miss_reduction_pct = 0.0;
    }

    report.kld_tier = classify_fixed_baseline_kld(report.delta_kld_vs_fixed_baseline);
    return report;
}

}  // namespace strata::core
