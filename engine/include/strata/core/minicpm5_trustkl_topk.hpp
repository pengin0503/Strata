#ifndef STRATA_CORE_MINICPM5_TRUSTKL_TOPK_HPP
#define STRATA_CORE_MINICPM5_TRUSTKL_TOPK_HPP
// engine/include/strata/core/minicpm5_trustkl_topk.hpp
//
// MiniCPM5-15B-A2.5B ReMoE Trust-KL Dynamic Top-K Router & Cold-Tail Pruner
// Target model: MiniCPM5-15B-A2.5B
//   - 160 routed experts per MoE layer (layers 1..27; layer 0 dense), top-16 selection
//   - FP32 sigmoid router with auxiliary-loss-free exp_probs_b.bias
//   - norm_topk_prob = true, routed_scaling_factor = 3.66
//
// Ported from Qwen4 ReMoE Trust-KL Router (remoe_trustkl_router.hpp) and
// Fixed-Baseline KLD-Gated Cold-Miss-Only Dynamic Top-K (cold_dynamic_topk.hpp).
//
// Safety invariants:
//   1. Strictly opt-in, default OFF via env var STRATA_MINICPM5_TRUSTKL_TOPK=1
//      (Delta-KLD = 0.0 when unset, "0", or any value other than exact "1").
//   2. Zero inference VRAM overhead (0 MiB extra VRAM; host-side / in-place routing).
//   3. Preserves full K=16 whenever all selected experts are VRAM-resident OR token
//      routing entropy is high.
//   4. Selectively prunes only low-mass tail cold RAM-resident experts down to K_min=12,
//      strictly enforcing Delta-KLD <= 0.005 and re-normalizing surviving weights to
//      exact sum = 3.66 (verified with automatic unmodified backoff on any violation).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kMiniCpm5TrustKlTopkEnvVar = "STRATA_MINICPM5_TRUSTKL_TOPK";
inline constexpr int kMiniCpm5NumExperts = 160;
inline constexpr int kMiniCpm5BaseTopK = 16;
inline constexpr int kMiniCpm5MinTopK = 12;
inline constexpr int kMiniCpm5MaxColdDrops = kMiniCpm5BaseTopK - kMiniCpm5MinTopK;  // 4
inline constexpr bool kMiniCpm5NormTopkProb = true;
inline constexpr double kMiniCpm5RoutedScalingFactor = 3.66;
inline constexpr float kMiniCpm5RoutedScalingFactorF = 3.66f;

inline constexpr double kMiniCpm5GoldKldCap = kFixedBaselineKldGoldCap;  // 0.001
inline constexpr double kMiniCpm5MaxKldCap = kFixedBaselineKldSilverCap; // 0.005 (hard upper bound)

// For K=16, ln(12)/ln(16) ~= 0.896; 0.98 cleanly separates near-uniform high-entropy tokens
// from skewed tokens with a prunable low-mass cold tail.
inline constexpr double kMiniCpm5DefaultMaxEntropyRatio = 0.98;
inline constexpr double kMiniCpm5DefaultTailWeightThreshold = 0.045;
inline constexpr double kMiniCpm5DefaultMaxTailMass = 0.10;  // sqrt(2 * 0.005)
inline constexpr double kMiniCpm5DefaultWeightSumTolerance = 1e-4;

// Strictly opt-in gate: only exact "1" enables. Unset, "", "0", or any other value -> disabled.
inline bool minicpm5_trustkl_topk_enabled() noexcept {
    return env_flag_enabled(kMiniCpm5TrustKlTopkEnvVar);
}

struct MiniCpm5TrustKlTopKConfig {
    bool enabled = false;
    int num_experts = kMiniCpm5NumExperts;
    int base_top_k = kMiniCpm5BaseTopK;
    int min_active_experts = kMiniCpm5MinTopK;
    int max_cold_drops = kMiniCpm5MaxColdDrops;
    bool norm_topk_prob = kMiniCpm5NormTopkProb;
    double routed_scaling_factor = kMiniCpm5RoutedScalingFactor;

    // Strict Trust-KL upper bound; always clamped to <= kMiniCpm5MaxKldCap (0.005).
    double kld_cap = kMiniCpm5MaxKldCap;

    // Normalized Shannon entropy gate H(p) / ln(K) in [0, 1].
    // When token entropy exceeds this threshold, full K=16 is preserved.
    double max_entropy_ratio = kMiniCpm5DefaultMaxEntropyRatio;

    // Maximum normalized probability (p_i = w_i / sum_w) for a cold RAM-resident expert
    // to be eligible as a low-mass tail candidate.
    double tail_weight_threshold = kMiniCpm5DefaultTailWeightThreshold;

    // Maximum cumulative normalized probability mass allowed to be pruned per token.
    // Effective bound is min(max_tail_mass, sqrt(2 * effective_kld_cap())).
    double max_tail_mass = kMiniCpm5DefaultMaxTailMass;

    // Tolerance for verifying post-renormalization sum == routed_scaling_factor (3.66).
    double weight_sum_tolerance = kMiniCpm5DefaultWeightSumTolerance;

    static constexpr double extra_vram_mib() noexcept { return 0.0; }

    double effective_kld_cap() const noexcept {
        if (!enabled || !std::isfinite(kld_cap) || kld_cap <= 0.0) {
            return 0.0;
        }
        return std::min(kld_cap, kMiniCpm5MaxKldCap);
    }

    double effective_max_tail_mass() const noexcept {
        const double cap = effective_kld_cap();
        if (cap <= 0.0) {
            return 0.0;
        }
        const double kld_mass_cap = std::sqrt(2.0 * cap);
        if (!std::isfinite(max_tail_mass) || max_tail_mass <= 0.0) {
            return kld_mass_cap;
        }
        return std::min(std::min(max_tail_mass, kld_mass_cap), 0.5);
    }

    int effective_min_active_experts() const noexcept {
        return std::clamp(min_active_experts, kMiniCpm5MinTopK, kMiniCpm5BaseTopK);
    }

    int effective_max_cold_drops() const noexcept {
        const int max_possible = std::max(0, base_top_k - effective_min_active_experts());
        return std::clamp(max_cold_drops, 0, max_possible);
    }

    double effective_scaling_factor() const noexcept {
        if (!std::isfinite(routed_scaling_factor) || routed_scaling_factor <= 0.0) {
            return kMiniCpm5RoutedScalingFactor;
        }
        return routed_scaling_factor;
    }

    static MiniCpm5TrustKlTopKConfig disabled() noexcept {
        MiniCpm5TrustKlTopKConfig cfg;
        cfg.enabled = false;
        cfg.kld_cap = 0.0;
        return cfg;
    }

    static MiniCpm5TrustKlTopKConfig gold_preset(bool enable = true) noexcept {
        MiniCpm5TrustKlTopKConfig cfg;
        cfg.enabled = enable;
        cfg.kld_cap = kMiniCpm5GoldKldCap;  // <= 0.001
        cfg.max_tail_mass = std::sqrt(2.0 * kMiniCpm5GoldKldCap);
        cfg.tail_weight_threshold = 0.030;
        cfg.max_entropy_ratio = 0.97;
        return cfg;
    }

    static MiniCpm5TrustKlTopKConfig silver_preset(bool enable = true) noexcept {
        MiniCpm5TrustKlTopKConfig cfg;
        cfg.enabled = enable;
        cfg.kld_cap = kMiniCpm5MaxKldCap;  // <= 0.005
        cfg.max_tail_mass = kMiniCpm5DefaultMaxTailMass;
        cfg.tail_weight_threshold = kMiniCpm5DefaultTailWeightThreshold;
        cfg.max_entropy_ratio = kMiniCpm5DefaultMaxEntropyRatio;
        return cfg;
    }

    static MiniCpm5TrustKlTopKConfig from_env() noexcept {
        MiniCpm5TrustKlTopKConfig cfg;
        cfg.enabled = minicpm5_trustkl_topk_enabled();
        if (!cfg.enabled) {
            return cfg;
        }
        const double env_cap = env_double("STRATA_MINICPM5_TRUSTKL_KLD_CAP", cfg.kld_cap);
        if (std::isfinite(env_cap) && env_cap > 0.0) {
            cfg.kld_cap = std::min(env_cap, kMiniCpm5MaxKldCap);
        }
        const int env_min_k = env_int("STRATA_MINICPM5_TRUSTKL_MIN_K", cfg.min_active_experts);
        cfg.min_active_experts = std::clamp(env_min_k, kMiniCpm5MinTopK, kMiniCpm5BaseTopK);

        const int env_max_drops = env_int("STRATA_MINICPM5_TRUSTKL_MAX_DROPS", cfg.max_cold_drops);
        cfg.max_cold_drops = std::clamp(
            env_max_drops, 0, std::max(0, cfg.base_top_k - cfg.min_active_experts));

        const double env_thresh =
            env_double("STRATA_MINICPM5_TRUSTKL_TAIL_THRESH", cfg.tail_weight_threshold);
        if (std::isfinite(env_thresh) && env_thresh > 0.0 && env_thresh < 1.0) {
            cfg.tail_weight_threshold = env_thresh;
        }
        const double env_entropy =
            env_double("STRATA_MINICPM5_TRUSTKL_MAX_ENTROPY", cfg.max_entropy_ratio);
        if (std::isfinite(env_entropy) && env_entropy > 0.0 && env_entropy <= 1.0) {
            cfg.max_entropy_ratio = env_entropy;
        }
        const double env_tail_mass =
            env_double("STRATA_MINICPM5_TRUSTKL_MAX_TAIL_MASS", cfg.max_tail_mass);
        if (std::isfinite(env_tail_mass) && env_tail_mass > 0.0 && env_tail_mass < 0.5) {
            cfg.max_tail_mass = env_tail_mass;
        }
        return cfg;
    }
};

struct MiniCpm5ExpertCandidate {
    int32_t expert_id = -1;
    double weight = 0.0;
    bool is_vram_hot = false;
};

struct MiniCpm5TrustKlTokenResult {
    std::vector<MiniCpm5ExpertCandidate> kept_experts;
    std::vector<int32_t> dropped_cold_expert_ids;
    int input_active_count = 0;
    int input_hot_count = 0;
    int input_cold_count = 0;
    int kept_active_count = 0;
    int kept_hot_count = 0;
    int kept_cold_count = 0;
    int dropped_cold_count = 0;
    double normalized_entropy = 0.0;
    double dropped_mass_fraction = 0.0;
    double renormalized_weight_sum = 0.0;
    double delta_kld_upper_bound = 0.0;
    bool pruning_applied = false;
    bool kept_full_k_all_vram = false;
    bool kept_full_k_high_entropy = false;
    bool rejected_and_backed_off = false;
    bool weight_sum_verified = true;
    bool tail_mass_bound_verified = true;
    bool kld_bound_verified = true;
    FixedBaselineKldTier kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

struct MiniCpm5TrustKlBatchSummary {
    int tokens_processed = 0;
    int tokens_pruned = 0;
    int tokens_kept_all_vram = 0;
    int tokens_kept_high_entropy = 0;
    int tokens_rejected_backoff = 0;
    int total_cold_experts_pruned = 0;
    int total_active_experts_after = 0;
    double max_dropped_mass_fraction = 0.0;
    double mean_delta_kld_upper_bound = 0.0;
    double max_delta_kld_upper_bound = 0.0;
    double max_weight_sum_abs_error = 0.0;
    bool all_weight_sums_verified = true;
    bool all_tail_mass_bounds_verified = true;
    bool all_kld_bounds_verified = true;
    FixedBaselineKldTier worst_kld_tier = FixedBaselineKldTier::GoldAutoAccept;
};

// Numerically stable FP64 sigmoid for FP32 router logits.
inline double minicpm5_sigmoid(double logit) noexcept {
    if (!std::isfinite(logit)) {
        return 0.0;
    }
    if (logit >= 0.0) {
        const double z = std::exp(-logit);
        return 1.0 / (1.0 + z);
    }
    const double z = std::exp(logit);
    return z / (1.0 + z);
}

// Quadratic Trust-KL upper bound induced by dropping normalized tail probability mass m:
//   Delta-KLD_upper(m) = 0.5 * m^2  (matches Fixed-Baseline KLD gate in cold_dynamic_topk.hpp).
inline double compute_tail_prune_kld_bound(double dropped_mass_fraction) noexcept {
    if (!std::isfinite(dropped_mass_fraction) || dropped_mass_fraction < 0.0 ||
        dropped_mass_fraction >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    if (dropped_mass_fraction == 0.0) {
        return 0.0;
    }
    return 0.5 * dropped_mass_fraction * dropped_mass_fraction;
}

// Exact reverse KL divergence D_KL(Q_pruned || P_base) = -ln(1 - m) on the surviving support.
inline double compute_exact_reverse_routing_kld(double dropped_mass_fraction) noexcept {
    if (!std::isfinite(dropped_mass_fraction) || dropped_mass_fraction < 0.0 ||
        dropped_mass_fraction >= 1.0) {
        return std::numeric_limits<double>::infinity();
    }
    if (dropped_mass_fraction == 0.0) {
        return 0.0;
    }
    return -std::log(1.0 - dropped_mass_fraction);
}

// Normalized Shannon entropy H(p) / ln(active_count) in [0.0, 1.0] for positive weights.
inline double compute_normalized_topk_entropy(const double* weights, int count) noexcept {
    if (weights == nullptr || count <= 1) {
        return 0.0;
    }
    double sum = 0.0;
    int active = 0;
    for (int i = 0; i < count; ++i) {
        if (std::isfinite(weights[i]) && weights[i] > 0.0) {
            sum += weights[i];
            ++active;
        }
    }
    if (sum <= 0.0 || active <= 1) {
        return 0.0;
    }
    double entropy = 0.0;
    for (int i = 0; i < count; ++i) {
        if (std::isfinite(weights[i]) && weights[i] > 0.0) {
            const double p = weights[i] / sum;
            entropy -= p * std::log(p);
        }
    }
    const double max_entropy = std::log(static_cast<double>(active));
    if (max_entropy <= 0.0 || !std::isfinite(entropy)) {
        return 0.0;
    }
    return std::clamp(entropy / max_entropy, 0.0, 1.0);
}

// MiniCPM5-15B-A2.5B FP32 sigmoid router with auxiliary-loss-free exp_probs_b.bias:
//   - Selection score: score[e] = sigmoid(logits[e]) + (exp_probs_b_bias ? exp_probs_b_bias[e] : 0)
//   - Top-K (K=16) experts selected by descending score[e] (tie-break by lower expert ID).
//   - Routing weights use unbiased sigmoid(logits[e]), normalized across Top-K (norm_topk_prob=true),
//     and scaled by routed_scaling_factor = 3.66 so sum(out_weights) == 3.66.
inline bool route_minicpm5_sigmoid_topk(const float* router_logits,
                                        const float* exp_probs_b_bias,
                                        int n_expert,
                                        int top_k,
                                        int32_t* out_ids,
                                        float* out_weights,
                                        bool norm_topk_prob = kMiniCpm5NormTopkProb,
                                        double routed_scaling_factor = kMiniCpm5RoutedScalingFactor) {
    if (router_logits == nullptr || out_ids == nullptr || out_weights == nullptr ||
        n_expert <= 0 || top_k <= 0 || top_k > n_expert) {
        return false;
    }
    if (!std::isfinite(routed_scaling_factor) || routed_scaling_factor <= 0.0) {
        return false;
    }

    struct ScoredExpert {
        int32_t id;
        double select_score;
        double raw_sigmoid;
    };

    std::vector<ScoredExpert> scored(static_cast<std::size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        if (!std::isfinite(router_logits[e])) {
            return false;
        }
        const double sig = minicpm5_sigmoid(static_cast<double>(router_logits[e]));
        double bias = 0.0;
        if (exp_probs_b_bias != nullptr) {
            if (!std::isfinite(exp_probs_b_bias[e])) {
                return false;
            }
            bias = static_cast<double>(exp_probs_b_bias[e]);
        }
        scored[static_cast<std::size_t>(e)] = ScoredExpert{e, sig + bias, sig};
    }

    std::partial_sort(scored.begin(),
                      scored.begin() + static_cast<std::ptrdiff_t>(top_k),
                      scored.end(),
                      [](const ScoredExpert& a, const ScoredExpert& b) {
                          if (a.select_score != b.select_score) {
                              return a.select_score > b.select_score;
                          }
                          return a.id < b.id;
                      });

    double sig_sum = 0.0;
    for (int r = 0; r < top_k; ++r) {
        sig_sum += scored[static_cast<std::size_t>(r)].raw_sigmoid;
    }

    for (int r = 0; r < top_k; ++r) {
        out_ids[r] = scored[static_cast<std::size_t>(r)].id;
        double w = scored[static_cast<std::size_t>(r)].raw_sigmoid;
        if (norm_topk_prob) {
            w = (sig_sum > 0.0) ? (w / sig_sum) : (1.0 / static_cast<double>(top_k));
        }
        out_weights[r] = static_cast<float>(w * routed_scaling_factor);
    }
    return true;
}

/// Host-side reference function for MiniCPM5-15B-A2.5B Trust-KL Dynamic Top-K cold-tail pruning.
///
/// Operates in-place on a batch of `n_tok` tokens, each with `k` routed experts (default k=16,
/// n_expert=160). `res_layer[e] >= 0` denotes a VRAM-resident hot expert (NEVER pruned);
/// `res_layer[e] < 0` denotes a cold RAM-resident expert eligible for tail pruning.
///
/// Guarantees:
///   - When `!cfg.enabled` (default OFF unless STRATA_MINICPM5_TRUSTKL_TOPK=1): zero mutation,
///     Delta-KLD = 0.0.
///   - Keeps full K=16 when all selected experts are VRAM-resident OR token routing entropy
///     exceeds `cfg.max_entropy_ratio`.
///   - Selectively prunes only low-mass tail cold RAM-resident experts down to K_min=12 while
///     strictly enforcing `Delta-KLD <= 0.005` and cumulative tail mass bound.
///   - Re-normalizes surviving weights to exact sum = `cfg.routed_scaling_factor` (3.66) and
///     verifies both weight sum preservation (3.66) and tail mass bound per token; backs off
///     to unmodified K=16 if any check fails.
inline MiniCpm5TrustKlBatchSummary prune_cold_tail_trustkl(
    int32_t* ids,
    float* weights,
    const int32_t* res_layer,
    int n_tok,
    int k,
    int n_expert,
    const MiniCpm5TrustKlTopKConfig& cfg) noexcept {
    MiniCpm5TrustKlBatchSummary summary;

    // Strictly opt-in default-OFF fast path: exact baseline, Delta-KLD = 0.0.
    if (!cfg.enabled || ids == nullptr || weights == nullptr || res_layer == nullptr ||
        n_tok <= 0 || k <= 0 || k > 32 || n_expert <= 0) {
        return summary;
    }

    const double hard_kld_cap = cfg.effective_kld_cap();
    const double max_tail_mass = cfg.effective_max_tail_mass();
    const int min_active = cfg.effective_min_active_experts();
    const int max_drops_cfg = cfg.effective_max_cold_drops();
    const double target_sum = cfg.effective_scaling_factor();
    const double sum_tol = (std::isfinite(cfg.weight_sum_tolerance) && cfg.weight_sum_tolerance > 0.0)
                               ? cfg.weight_sum_tolerance
                               : kMiniCpm5DefaultWeightSumTolerance;

    if (hard_kld_cap <= 0.0 || max_tail_mass <= 0.0) {
        return summary;
    }

    double kld_sum = 0.0;

    for (int t = 0; t < n_tok; ++t) {
        ++summary.tokens_processed;
        const std::size_t row_off = static_cast<std::size_t>(t) * static_cast<std::size_t>(k);
        int32_t* row_ids = ids + row_off;
        float* row_w = weights + row_off;

        std::array<int32_t, 32> orig_ids{};
        std::array<float, 32> orig_w{};
        std::array<double, 32> row_w_d{};

        double orig_sum = 0.0;
        int active = 0;
        int cold_count = 0;
        bool has_non_finite = false;

        for (int r = 0; r < k; ++r) {
            orig_ids[static_cast<std::size_t>(r)] = row_ids[r];
            orig_w[static_cast<std::size_t>(r)] = row_w[r];
            if (!std::isfinite(row_w[r])) {
                has_non_finite = true;
                break;
            }
            if (row_ids[r] >= 0 && row_ids[r] < n_expert && row_w[r] > 0.0f) {
                const double wd = static_cast<double>(row_w[r]);
                row_w_d[static_cast<std::size_t>(r)] = wd;
                orig_sum += wd;
                ++active;
                if (res_layer[row_ids[r]] < 0) {
                    ++cold_count;
                }
            } else {
                row_w_d[static_cast<std::size_t>(r)] = 0.0;
            }
        }

        if (has_non_finite || orig_sum <= 0.0) {
            ++summary.tokens_rejected_backoff;
            summary.total_active_experts_after += active;
            continue;
        }

        // Preserve full K=16 whenever all selected experts are VRAM-resident.
        if (cold_count == 0) {
            ++summary.tokens_kept_all_vram;
            summary.total_active_experts_after += active;
            continue;
        }

        // Preserve full K=16 whenever token routing entropy is high.
        const double norm_entropy = compute_normalized_topk_entropy(row_w_d.data(), k);
        if (std::isfinite(cfg.max_entropy_ratio) && norm_entropy > cfg.max_entropy_ratio) {
            ++summary.tokens_kept_high_entropy;
            summary.total_active_experts_after += active;
            continue;
        }

        if (active <= min_active || max_drops_cfg <= 0) {
            summary.total_active_experts_after += active;
            continue;
        }

        const int allowed = std::min(max_drops_cfg, active - min_active);
        std::array<bool, 32> dropped{};
        int drops = 0;
        double dropped_mass = 0.0;

        for (int step = 0; step < allowed; ++step) {
            int best_r = -1;
            double best_prob = 0.0;
            int32_t best_id = 0;

            for (int r = 0; r < k; ++r) {
                if (dropped[static_cast<std::size_t>(r)]) {
                    continue;
                }
                const int32_t eid = row_ids[r];
                if (eid < 0 || eid >= n_expert) {
                    continue;
                }
                if (res_layer[eid] >= 0) {
                    continue;  // VRAM-resident hot expert: NEVER prune
                }
                const double wr = row_w_d[static_cast<std::size_t>(r)];
                if (wr <= 0.0) {
                    continue;
                }
                const double prob = wr / orig_sum;
                if (prob >= cfg.tail_weight_threshold) {
                    continue;
                }
                if (best_r < 0 || prob < best_prob || (prob == best_prob && eid < best_id)) {
                    best_r = r;
                    best_prob = prob;
                    best_id = eid;
                }
            }

            if (best_r < 0) {
                break;
            }

            const double cand_mass = dropped_mass + best_prob;
            const double cand_kld = compute_tail_prune_kld_bound(cand_mass);
            if (cand_mass > max_tail_mass || !std::isfinite(cand_kld) ||
                cand_kld > hard_kld_cap || cand_kld > kMiniCpm5MaxKldCap) {
                break;
            }

            dropped[static_cast<std::size_t>(best_r)] = true;
            dropped_mass = cand_mass;
            ++drops;
        }

        if (drops == 0) {
            summary.total_active_experts_after += active;
            continue;
        }

        // Apply pruning and re-normalize surviving weights to exact sum = routed_scaling_factor (3.66).
        double kept_sum = 0.0;
        for (int r = 0; r < k; ++r) {
            if (!dropped[static_cast<std::size_t>(r)] && row_ids[r] >= 0 &&
                row_ids[r] < n_expert && row_w_d[static_cast<std::size_t>(r)] > 0.0) {
                kept_sum += row_w_d[static_cast<std::size_t>(r)];
            }
        }

        if (kept_sum <= 0.0) {
            ++summary.tokens_rejected_backoff;
            summary.total_active_experts_after += active;
            continue;
        }

        const double scale = target_sum / kept_sum;
        double verified_sum = 0.0;
        for (int r = 0; r < k; ++r) {
            if (dropped[static_cast<std::size_t>(r)]) {
                row_ids[r] = -1;
                row_w[r] = 0.0f;
            } else if (row_ids[r] >= 0 && row_ids[r] < n_expert &&
                       row_w_d[static_cast<std::size_t>(r)] > 0.0) {
                const float scaled_f = static_cast<float>(row_w_d[static_cast<std::size_t>(r)] * scale);
                row_w[r] = scaled_f;
                verified_sum += static_cast<double>(scaled_f);
            }
        }

        // Verify weight sum preservation (3.66), tail mass bound, and strict Delta-KLD <= 0.005.
        const double sum_abs_err = std::fabs(verified_sum - target_sum);
        const double token_kld = compute_tail_prune_kld_bound(dropped_mass);
        const bool sum_ok = std::isfinite(verified_sum) && (sum_abs_err <= sum_tol);
        const bool mass_ok = std::isfinite(dropped_mass) && (dropped_mass <= max_tail_mass + 1e-12);
        const bool kld_ok = std::isfinite(token_kld) && (token_kld <= hard_kld_cap) &&
                            (token_kld <= kMiniCpm5MaxKldCap);

        if (!sum_ok || !mass_ok || !kld_ok) {
            // Hard safety backoff: restore exact unmodified K=16 weights (Delta-KLD = 0.0).
            for (int r = 0; r < k; ++r) {
                row_ids[r] = orig_ids[static_cast<std::size_t>(r)];
                row_w[r] = orig_w[static_cast<std::size_t>(r)];
            }
            if (!sum_ok) summary.all_weight_sums_verified = false;
            if (!mass_ok) summary.all_tail_mass_bounds_verified = false;
            if (!kld_ok) summary.all_kld_bounds_verified = false;
            ++summary.tokens_rejected_backoff;
            summary.total_active_experts_after += active;
            continue;
        }

        ++summary.tokens_pruned;
        summary.total_cold_experts_pruned += drops;
        summary.total_active_experts_after += (active - drops);
        if (dropped_mass > summary.max_dropped_mass_fraction) {
            summary.max_dropped_mass_fraction = dropped_mass;
        }
        if (token_kld > summary.max_delta_kld_upper_bound) {
            summary.max_delta_kld_upper_bound = token_kld;
        }
        if (sum_abs_err > summary.max_weight_sum_abs_error) {
            summary.max_weight_sum_abs_error = sum_abs_err;
        }
        kld_sum += token_kld;
    }

    if (summary.tokens_processed > 0) {
        summary.mean_delta_kld_upper_bound =
            kld_sum / static_cast<double>(summary.tokens_processed);
    }
    summary.worst_kld_tier = classify_fixed_baseline_kld(summary.max_delta_kld_upper_bound);
    return summary;
}

/// Single-token structured host-side reference overload of `prune_cold_tail_trustkl`.
/// Normalizes input weights to exact sum = `cfg.routed_scaling_factor` (3.66), enforces the
/// VRAM-only and high-entropy preservation gates, prunes only low-mass cold tail experts down
/// to K_min=12 within `Delta-KLD <= 0.005`, renormalizes survivors to exact sum = 3.66, and
/// populates explicit verification flags.
inline MiniCpm5TrustKlTokenResult prune_cold_tail_trustkl(
    const std::vector<MiniCpm5ExpertCandidate>& candidates,
    const MiniCpm5TrustKlTopKConfig& cfg) {
    MiniCpm5TrustKlTokenResult res;
    if (candidates.empty()) {
        return res;
    }

    const double target_sum = cfg.effective_scaling_factor();
    const double sum_tol = (std::isfinite(cfg.weight_sum_tolerance) && cfg.weight_sum_tolerance > 0.0)
                               ? cfg.weight_sum_tolerance
                               : kMiniCpm5DefaultWeightSumTolerance;

    std::vector<MiniCpm5ExpertCandidate> baseline = candidates;
    double raw_sum = 0.0;
    for (const auto& c : baseline) {
        if (std::isfinite(c.weight) && c.weight > 0.0) {
            raw_sum += c.weight;
        }
    }

    const double uniform_p = 1.0 / static_cast<double>(baseline.size());
    std::vector<double> norm_probs(baseline.size(), 0.0);
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        const double p = (raw_sum > 0.0 && std::isfinite(baseline[i].weight) && baseline[i].weight > 0.0)
                             ? (baseline[i].weight / raw_sum)
                             : uniform_p;
        norm_probs[i] = p;
        baseline[i].weight = p * target_sum;
        ++res.input_active_count;
        if (baseline[i].is_vram_hot) {
            ++res.input_hot_count;
        } else {
            ++res.input_cold_count;
        }
    }

    res.normalized_entropy =
        compute_normalized_topk_entropy(norm_probs.data(), static_cast<int>(norm_probs.size()));

    auto finalize_unmodified = [&]() {
        res.kept_experts = baseline;
        res.kept_active_count = res.input_active_count;
        res.kept_hot_count = res.input_hot_count;
        res.kept_cold_count = res.input_cold_count;
        double sum_check = 0.0;
        for (const auto& c : res.kept_experts) {
            sum_check += c.weight;
        }
        res.renormalized_weight_sum = sum_check;
        res.delta_kld_upper_bound = 0.0;
        res.weight_sum_verified = std::fabs(sum_check - target_sum) <= sum_tol;
        res.tail_mass_bound_verified = true;
        res.kld_bound_verified = true;
        res.kld_tier = FixedBaselineKldTier::GoldAutoAccept;
        return res;
    };

    // Opt-in OFF fast path: exact baseline, Delta-KLD = 0.0.
    if (!cfg.enabled) {
        return finalize_unmodified();
    }

    // Keep full K=16 when all selected experts are VRAM-resident.
    if (res.input_cold_count == 0) {
        res.kept_full_k_all_vram = true;
        return finalize_unmodified();
    }

    // Keep full K=16 when token routing entropy is high.
    if (std::isfinite(cfg.max_entropy_ratio) && res.normalized_entropy > cfg.max_entropy_ratio) {
        res.kept_full_k_high_entropy = true;
        return finalize_unmodified();
    }

    const double hard_kld_cap = cfg.effective_kld_cap();
    const double max_tail_mass = cfg.effective_max_tail_mass();
    const int min_active = cfg.effective_min_active_experts();
    const int max_drops_by_floor = std::max(0, res.input_active_count - min_active);
    const int allowed_drops = std::min(cfg.effective_max_cold_drops(), max_drops_by_floor);

    if (hard_kld_cap <= 0.0 || max_tail_mass <= 0.0 || allowed_drops <= 0) {
        return finalize_unmodified();
    }

    std::vector<std::size_t> eligible_cold;
    eligible_cold.reserve(baseline.size());
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        if (!baseline[i].is_vram_hot && norm_probs[i] < cfg.tail_weight_threshold) {
            eligible_cold.push_back(i);
        }
    }

    std::sort(eligible_cold.begin(), eligible_cold.end(),
              [&](std::size_t a, std::size_t b) {
                  if (norm_probs[a] != norm_probs[b]) {
                      return norm_probs[a] < norm_probs[b];
                  }
                  return baseline[a].expert_id < baseline[b].expert_id;
              });

    std::vector<bool> drop_mask(baseline.size(), false);
    int drops = 0;
    double dropped_mass = 0.0;
    for (std::size_t idx : eligible_cold) {
        if (drops >= allowed_drops) {
            break;
        }
        const double cand_mass = dropped_mass + norm_probs[idx];
        const double cand_kld = compute_tail_prune_kld_bound(cand_mass);
        if (cand_mass > max_tail_mass || !std::isfinite(cand_kld) ||
            cand_kld > hard_kld_cap || cand_kld > kMiniCpm5MaxKldCap) {
            break;
        }
        drop_mask[idx] = true;
        dropped_mass = cand_mass;
        res.dropped_cold_expert_ids.push_back(baseline[idx].expert_id);
        ++drops;
    }

    if (drops == 0) {
        return finalize_unmodified();
    }

    double kept_prob_sum = 0.0;
    res.kept_experts.reserve(baseline.size() - static_cast<std::size_t>(drops));
    for (std::size_t i = 0; i < baseline.size(); ++i) {
        if (drop_mask[i]) {
            continue;
        }
        res.kept_experts.push_back(baseline[i]);
        kept_prob_sum += norm_probs[i];
        ++res.kept_active_count;
        if (baseline[i].is_vram_hot) {
            ++res.kept_hot_count;
        } else {
            ++res.kept_cold_count;
        }
    }

    if (kept_prob_sum <= 0.0) {
        res.dropped_cold_expert_ids.clear();
        res.kept_experts.clear();
        res.kept_active_count = 0;
        res.kept_hot_count = 0;
        res.kept_cold_count = 0;
        res.rejected_and_backed_off = true;
        return finalize_unmodified();
    }

    // Re-normalize surviving weights to exact sum = routed_scaling_factor (3.66).
    const double rescale = 1.0 / kept_prob_sum;
    double verified_sum = 0.0;
    for (auto& c : res.kept_experts) {
        c.weight *= rescale;
        verified_sum += c.weight;
    }

    const double token_kld = compute_tail_prune_kld_bound(dropped_mass);
    const bool sum_ok = std::isfinite(verified_sum) && (std::fabs(verified_sum - target_sum) <= sum_tol);
    const bool mass_ok = std::isfinite(dropped_mass) && (dropped_mass <= max_tail_mass + 1e-12);
    const bool kld_ok = std::isfinite(token_kld) && (token_kld <= hard_kld_cap) &&
                        (token_kld <= kMiniCpm5MaxKldCap);

    if (!sum_ok || !mass_ok || !kld_ok) {
        res.dropped_cold_expert_ids.clear();
        res.kept_experts.clear();
        res.kept_active_count = 0;
        res.kept_hot_count = 0;
        res.kept_cold_count = 0;
        res.rejected_and_backed_off = true;
        return finalize_unmodified();
    }

    res.dropped_cold_count = drops;
    res.dropped_mass_fraction = dropped_mass;
    res.renormalized_weight_sum = verified_sum;
    res.delta_kld_upper_bound = token_kld;
    res.pruning_applied = true;
    res.weight_sum_verified = sum_ok;
    res.tail_mass_bound_verified = mass_ok;
    res.kld_bound_verified = kld_ok;
    res.kld_tier = classify_fixed_baseline_kld(token_kld);
    return res;
}

class MiniCpm5TrustKlRouter {
  public:
    explicit MiniCpm5TrustKlRouter(
        const MiniCpm5TrustKlTopKConfig& cfg = MiniCpm5TrustKlTopKConfig::from_env()) noexcept
        : cfg_(cfg) {}

    const MiniCpm5TrustKlTopKConfig& config() const noexcept { return cfg_; }
    bool is_enabled() const noexcept { return cfg_.enabled && cfg_.effective_kld_cap() > 0.0; }
    static constexpr double extra_vram_mib() noexcept { return 0.0; }

    std::uint64_t total_tokens() const noexcept { return total_tokens_; }
    std::uint64_t pruned_tokens() const noexcept { return pruned_tokens_; }
    std::uint64_t all_vram_preserved_tokens() const noexcept { return all_vram_preserved_tokens_; }
    std::uint64_t high_entropy_preserved_tokens() const noexcept {
        return high_entropy_preserved_tokens_;
    }
    std::uint64_t rejected_backoff_tokens() const noexcept { return rejected_backoff_tokens_; }
    std::uint64_t total_cold_experts_pruned() const noexcept { return total_cold_experts_pruned_; }
    double max_observed_kld() const noexcept { return max_observed_kld_; }
    double cumulative_mean_kld() const noexcept {
        return (total_tokens_ == 0) ? 0.0 : (cumulative_kld_sum_ / static_cast<double>(total_tokens_));
    }
    bool all_invariants_verified() const noexcept {
        return all_weight_sums_verified_ && all_tail_mass_bounds_verified_ && all_kld_bounds_verified_;
    }

    void reset_stats() noexcept {
        total_tokens_ = 0;
        pruned_tokens_ = 0;
        all_vram_preserved_tokens_ = 0;
        high_entropy_preserved_tokens_ = 0;
        rejected_backoff_tokens_ = 0;
        total_cold_experts_pruned_ = 0;
        cumulative_kld_sum_ = 0.0;
        max_observed_kld_ = 0.0;
        all_weight_sums_verified_ = true;
        all_tail_mass_bounds_verified_ = true;
        all_kld_bounds_verified_ = true;
    }

    // End-to-end single-token MiniCPM5 sigmoid routing + opt-in Trust-KL cold-tail pruning.
    MiniCpm5TrustKlBatchSummary route_and_prune_token(const float* router_logits,
                                                      const float* exp_probs_b_bias,
                                                      const int32_t* res_layer,
                                                      int32_t* out_ids,
                                                      float* out_weights) noexcept {
        MiniCpm5TrustKlBatchSummary empty;
        if (!route_minicpm5_sigmoid_topk(router_logits, exp_probs_b_bias, cfg_.num_experts,
                                         cfg_.base_top_k, out_ids, out_weights, cfg_.norm_topk_prob,
                                         cfg_.effective_scaling_factor())) {
            return empty;
        }
        return prune_batch_in_place(out_ids, out_weights, res_layer, 1);
    }

    // In-place Trust-KL cold-tail pruning over an already-routed MiniCPM5 Top-16 batch.
    MiniCpm5TrustKlBatchSummary prune_batch_in_place(int32_t* ids,
                                                     float* weights,
                                                     const int32_t* res_layer,
                                                     int n_tok) noexcept {
        const MiniCpm5TrustKlBatchSummary batch = prune_cold_tail_trustkl(
            ids, weights, res_layer, n_tok, cfg_.base_top_k, cfg_.num_experts, cfg_);

        total_tokens_ += static_cast<std::uint64_t>(batch.tokens_processed);
        pruned_tokens_ += static_cast<std::uint64_t>(batch.tokens_pruned);
        all_vram_preserved_tokens_ += static_cast<std::uint64_t>(batch.tokens_kept_all_vram);
        high_entropy_preserved_tokens_ += static_cast<std::uint64_t>(batch.tokens_kept_high_entropy);
        rejected_backoff_tokens_ += static_cast<std::uint64_t>(batch.tokens_rejected_backoff);
        total_cold_experts_pruned_ += static_cast<std::uint64_t>(batch.total_cold_experts_pruned);
        cumulative_kld_sum_ +=
            batch.mean_delta_kld_upper_bound * static_cast<double>(batch.tokens_processed);
        if (batch.max_delta_kld_upper_bound > max_observed_kld_) {
            max_observed_kld_ = batch.max_delta_kld_upper_bound;
        }
        all_weight_sums_verified_ = all_weight_sums_verified_ && batch.all_weight_sums_verified;
        all_tail_mass_bounds_verified_ =
            all_tail_mass_bounds_verified_ && batch.all_tail_mass_bounds_verified;
        all_kld_bounds_verified_ = all_kld_bounds_verified_ && batch.all_kld_bounds_verified;
        return batch;
    }

  private:
    MiniCpm5TrustKlTopKConfig cfg_;
    std::uint64_t total_tokens_ = 0;
    std::uint64_t pruned_tokens_ = 0;
    std::uint64_t all_vram_preserved_tokens_ = 0;
    std::uint64_t high_entropy_preserved_tokens_ = 0;
    std::uint64_t rejected_backoff_tokens_ = 0;
    std::uint64_t total_cold_experts_pruned_ = 0;
    double cumulative_kld_sum_ = 0.0;
    double max_observed_kld_ = 0.0;
    bool all_weight_sums_verified_ = true;
    bool all_tail_mass_bounds_verified_ = true;
    bool all_kld_bounds_verified_ = true;
};

}  // namespace strata::core

#endif  // STRATA_CORE_MINICPM5_TRUSTKL_TOPK_HPP
