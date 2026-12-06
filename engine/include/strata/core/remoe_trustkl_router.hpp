#pragma once

// Wave O Package O2: ReMoE Trust-KL Router Adaptation & Temporal Locality Booster
// Target repo path: engine/include/strata/core/remoe_trustkl_router.hpp
// Target workload:  Qwen4-35B-A3B (40 layers x 128 experts, Top-8)
// Target hardware:  AMD Radeon RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Ryzen 7 9700X
//
// Reference: ReMoE (ICML 2026, arXiv:2605.27081) - Boosting Expert Reuse through
// Router Fine-Tuning / Inference-Time Temporal Locality in Memory-Constrained MoE Inference.
//
// Safety invariants:
//   1. Strictly opt-in, default OFF via env var STRATA_REMOE_TRUSTKL_ROUTER (only "1" enables).
//   2. Zero inference VRAM overhead (0 MiB extra VRAM; in-place router logit perturbation).
//   3. Strict Fixed-Baseline Trust-KL Controller:
//        - Gold target : Delta-KLD <= 0.001 (GoldAutoAccept)
//        - Silver cap  : Delta-KLD <= 0.005 (SilverAcceptable)
//        - Hard reject : Delta-KLD >  0.005 (Reject -> automatic backoff to 0.0)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

namespace strata {
namespace core {

inline constexpr const char* kRemoeTrustKlEnvVar = "STRATA_REMOE_TRUSTKL_ROUTER";
inline constexpr double kRemoeGoldKldCap = 0.001;
inline constexpr double kRemoeSilverKldCap = 0.005;
inline constexpr double kRemoeHardRejectKld = 0.005;

enum class TrustKlTier : uint8_t {
  Disabled = 0,
  GoldAutoAccept = 1,
  SilverAcceptable = 2,
  Reject = 3
};

inline const char* trust_kl_tier_name(TrustKlTier tier) noexcept {
  switch (tier) {
    case TrustKlTier::Disabled:
      return "Disabled";
    case TrustKlTier::GoldAutoAccept:
      return "GoldAutoAccept";
    case TrustKlTier::SilverAcceptable:
      return "SilverAcceptable";
    case TrustKlTier::Reject:
      return "Reject";
  }
  return "Unknown";
}

inline TrustKlTier classify_kld_tier(double delta_kld) noexcept {
  if (!std::isfinite(delta_kld)) {
    return TrustKlTier::Reject;
  }
  if (delta_kld < 0.0) {
    return TrustKlTier::GoldAutoAccept;
  }
  if (delta_kld <= kRemoeGoldKldCap) {
    return TrustKlTier::GoldAutoAccept;
  }
  if (delta_kld <= kRemoeSilverKldCap) {
    return TrustKlTier::SilverAcceptable;
  }
  return TrustKlTier::Reject;
}

// Strictly opt-in gate: only exact "1" enables. Unset, "0", or any other value -> disabled.
inline bool is_remoe_trustkl_enabled_from_env() noexcept {
  const char* val = std::getenv(kRemoeTrustKlEnvVar);
  return (val != nullptr && std::strcmp(val, "1") == 0);
}

struct RemoeTrustKlConfig {
  bool enabled = false;
  TrustKlTier target_tier = TrustKlTier::GoldAutoAccept;

  // Raw temporal/VRAM-hotset bonus amplitude before Trust-KL damping.
  float raw_alpha_reuse = 0.18f;

  // Trust-KL damping coefficient (lambda_kl) used to scale down alpha_reuse.
  double lambda_kl = 1.0;

  // Dual-ascent learning rate for adaptive lambda_kl controller.
  double lambda_adapt_rate = 0.35;

  // Hard cap on delta_kld; clamped strictly to <= kRemoeHardRejectKld (0.005).
  double kld_cap = kRemoeGoldKldCap;

  // Safety margin below the tier cap to absorb floating-point rounding.
  double safety_margin = 0.98;

  // Enable automatic Trust-KL damping; when false, violations hit Hard Reject Backoff.
  bool allow_damping = true;

  // Maximum bisection steps when exact Trust-KL damping is needed.
  int max_bisect_iters = 24;

  // Zero extra VRAM invariant: operates strictly in-place on router logits.
  static constexpr double extra_vram_mib() noexcept { return 0.0; }

  double effective_kld_cap() const noexcept {
    double tier_cap = kRemoeGoldKldCap;
    if (target_tier == TrustKlTier::Disabled) {
      return 0.0;
    } else if (target_tier == TrustKlTier::GoldAutoAccept) {
      tier_cap = kRemoeGoldKldCap;
    } else if (target_tier == TrustKlTier::SilverAcceptable) {
      tier_cap = kRemoeSilverKldCap;
    } else {
      return 0.0;
    }
    if (!std::isfinite(kld_cap) || kld_cap <= 0.0) {
      return 0.0;
    }
    const double bounded = std::min(kld_cap, tier_cap);
    return std::max(0.0, std::min(bounded, kRemoeHardRejectKld));
  }

  static RemoeTrustKlConfig disabled() noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = false;
    cfg.target_tier = TrustKlTier::Disabled;
    cfg.raw_alpha_reuse = 0.0f;
    cfg.kld_cap = 0.0;
    return cfg;
  }

  static RemoeTrustKlConfig gold_preset(bool enable = true) noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = enable;
    cfg.target_tier = TrustKlTier::GoldAutoAccept;
    cfg.raw_alpha_reuse = 0.16f;
    cfg.lambda_kl = 1.0;
    cfg.kld_cap = kRemoeGoldKldCap;
    return cfg;
  }

  static RemoeTrustKlConfig silver_preset(bool enable = true) noexcept {
    RemoeTrustKlConfig cfg;
    cfg.enabled = enable;
    cfg.target_tier = TrustKlTier::SilverAcceptable;
    cfg.raw_alpha_reuse = 0.38f;
    cfg.lambda_kl = 1.0;
    cfg.kld_cap = kRemoeSilverKldCap;
    return cfg;
  }

  static RemoeTrustKlConfig from_env(TrustKlTier tier = TrustKlTier::GoldAutoAccept) noexcept {
    const bool env_on = is_remoe_trustkl_enabled_from_env();
    if (!env_on) {
      return disabled();
    }
    if (tier == TrustKlTier::SilverAcceptable) {
      return silver_preset(true);
    }
    return gold_preset(true);
  }
};

struct RouterStepResult {
  double delta_kld_vs_fixed_baseline = 0.0;
  float applied_alpha = 0.0f;
  double current_lambda_kl = 1.0;
  TrustKlTier observed_tier = TrustKlTier::Disabled;
  bool damped = false;
  bool rejected_and_backed_off = false;
  bool topk_changed = false;
};

inline bool has_non_finite_logits(const float* logits, std::size_t n) noexcept {
  if (logits == nullptr) {
    return n > 0;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(logits[i])) {
      return true;
    }
  }
  return false;
}

// Numerically stable softmax log-probabilities in double precision.
inline void compute_log_softmax(const float* logits, std::size_t n, std::vector<double>& log_probs) {
  log_probs.resize(n);
  if (n == 0 || logits == nullptr) {
    return;
  }
  double max_val = static_cast<double>(logits[0]);
  for (std::size_t i = 1; i < n; ++i) {
    const double v = static_cast<double>(logits[i]);
    if (v > max_val) {
      max_val = v;
    }
  }
  if (!std::isfinite(max_val)) {
    const double uniform_lp = -std::log(static_cast<double>(n));
    std::fill(log_probs.begin(), log_probs.end(), uniform_lp);
    return;
  }
  double sum_exp = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    sum_exp += std::exp(static_cast<double>(logits[i]) - max_val);
  }
  if (!(sum_exp > 0.0) || !std::isfinite(sum_exp)) {
    const double uniform_lp = -std::log(static_cast<double>(n));
    std::fill(log_probs.begin(), log_probs.end(), uniform_lp);
    return;
  }
  const double log_z = max_val + std::log(sum_exp);
  for (std::size_t i = 0; i < n; ++i) {
    log_probs[i] = static_cast<double>(logits[i]) - log_z;
  }
}

// Exact KL divergence D_KL(P_base || Q_mod) = sum_e p_e * (log p_e - log q_e).
inline double compute_exact_router_kld(const float* baseline_logits,
                                       const float* modified_logits,
                                       std::size_t num_experts) {
  if (num_experts == 0 || baseline_logits == nullptr || modified_logits == nullptr) {
    return 0.0;
  }
  if (has_non_finite_logits(baseline_logits, num_experts) ||
      has_non_finite_logits(modified_logits, num_experts)) {
    return std::numeric_limits<double>::infinity();
  }
  std::vector<double> log_p;
  std::vector<double> log_q;
  compute_log_softmax(baseline_logits, num_experts, log_p);
  compute_log_softmax(modified_logits, num_experts, log_q);

  double kld = 0.0;
  for (std::size_t i = 0; i < num_experts; ++i) {
    const double p = std::exp(log_p[i]);
    kld += p * (log_p[i] - log_q[i]);
  }
  if (!std::isfinite(kld)) {
    return std::numeric_limits<double>::infinity();
  }
  return (kld < 0.0) ? 0.0 : kld;
}

// Exact KL divergence for additive bonus z_mod[e] = z_base[e] + alpha * bonus_mask[e].
// Computed directly via log-probabilities p_base for O(E) evaluation during Trust-KL damping.
inline double compute_exact_kld_for_alpha(const std::vector<double>& base_probs,
                                          const uint8_t* is_recent_or_vram_hot,
                                          std::size_t num_experts,
                                          double alpha) noexcept {
  if (!std::isfinite(alpha)) {
    return std::numeric_limits<double>::infinity();
  }
  if (alpha <= 0.0 || num_experts == 0 || is_recent_or_vram_hot == nullptr ||
      base_probs.size() < num_experts) {
    return 0.0;
  }
  // D_KL(p || q(alpha)) = log(sum_e p_e * exp(alpha * m_e)) - alpha * sum_e p_e * m_e
  // Since m_e in {0, 1}: let p_hot = sum_{m_e==1} p_e.
  // Then sum_e p_e * exp(alpha * m_e) = (1 - p_hot) + p_hot * exp(alpha).
  double p_hot = 0.0;
  for (std::size_t e = 0; e < num_experts; ++e) {
    if (is_recent_or_vram_hot[e] != 0) {
      p_hot += base_probs[e];
    }
  }
  p_hot = std::max(0.0, std::min(1.0, p_hot));
  if (p_hot <= 0.0 || p_hot >= 1.0) {
    return 0.0;
  }
  // Numerically stable log((1 - p_hot) + p_hot * exp(alpha)) - alpha * p_hot
  const double log_term =
      alpha + std::log(p_hot + (1.0 - p_hot) * std::exp(-alpha));
  const double kld = log_term - alpha * p_hot;
  return (kld < 0.0) ? 0.0 : kld;
}

// Select top-k expert indices in descending logit order (deterministic tie-break by lower index).
inline void select_topk_experts(const float* logits,
                                std::size_t num_experts,
                                std::size_t top_k,
                                std::vector<uint16_t>& out_indices) {
  if (logits == nullptr || num_experts == 0 || top_k == 0) {
    out_indices.clear();
    return;
  }
  const std::size_t capped_n =
      std::min<std::size_t>(num_experts, std::numeric_limits<uint16_t>::max());
  out_indices.resize(capped_n);
  for (std::size_t i = 0; i < capped_n; ++i) {
    out_indices[i] = static_cast<uint16_t>(i);
  }
  const std::size_t k = std::min(top_k, capped_n);
  std::partial_sort(out_indices.begin(),
                    out_indices.begin() + static_cast<std::ptrdiff_t>(k),
                    out_indices.end(),
                    [logits](uint16_t a, uint16_t b) {
                      if (logits[a] != logits[b]) {
                        return logits[a] > logits[b];
                      }
                      return a < b;
                    });
  out_indices.resize(k);
}

class RemoeTrustKlRouter {
 public:
  explicit RemoeTrustKlRouter(const RemoeTrustKlConfig& config = RemoeTrustKlConfig::from_env())
      : config_(config),
        lambda_kl_((std::isfinite(config.lambda_kl) && config.lambda_kl >= 0.0) ? config.lambda_kl : 1.0) {}

  const RemoeTrustKlConfig& config() const noexcept { return config_; }
  bool is_enabled() const noexcept {
    return config_.enabled && config_.target_tier != TrustKlTier::Disabled &&
           config_.effective_kld_cap() > 0.0;
  }
  static constexpr double extra_vram_mib() noexcept { return 0.0; }

  double cumulative_mean_kld() const noexcept {
    return (total_steps_ == 0) ? 0.0 : (cumulative_kld_sum_ / static_cast<double>(total_steps_));
  }
  double max_observed_kld() const noexcept { return max_observed_kld_; }
  double current_lambda_kl() const noexcept { return lambda_kl_; }
  std::uint64_t total_steps() const noexcept { return total_steps_; }
  std::uint64_t damped_steps() const noexcept { return damped_steps_; }
  std::uint64_t rejected_backoff_steps() const noexcept { return rejected_backoff_steps_; }

  void reset_stats() noexcept {
    lambda_kl_ = std::max(0.0, config_.lambda_kl);
    cumulative_kld_sum_ = 0.0;
    max_observed_kld_ = 0.0;
    total_steps_ = 0;
    damped_steps_ = 0;
    rejected_backoff_steps_ = 0;
  }

  // Applies bounded temporal/VRAM-residency logit bonus IN-PLACE on `logits`:
  //   bonus_e = alpha_eff * is_recent_or_vram_hot[e]
  // Strictly enforces Fixed-Baseline Trust-KL tier caps and hard-reject backoff.
  RouterStepResult apply_in_place(float* logits,
                                  std::size_t num_experts,
                                  const uint8_t* is_recent_or_vram_hot,
                                  std::size_t top_k = 8) {
    RouterStepResult res;
    res.current_lambda_kl = lambda_kl_;

    if (!is_enabled() || logits == nullptr || is_recent_or_vram_hot == nullptr ||
        num_experts == 0 || !std::isfinite(config_.raw_alpha_reuse) ||
        config_.raw_alpha_reuse <= 0.0f) {
      res.delta_kld_vs_fixed_baseline = 0.0;
      res.applied_alpha = 0.0f;
      res.observed_tier = TrustKlTier::Disabled;
      ++total_steps_;
      return res;
    }

    // Never perturb non-finite logits: back off cleanly with Delta-KLD = 0.0.
    if (has_non_finite_logits(logits, num_experts)) {
      res.delta_kld_vs_fixed_baseline = 0.0;
      res.applied_alpha = 0.0f;
      res.damped = true;
      res.rejected_and_backed_off = true;
      res.observed_tier = TrustKlTier::GoldAutoAccept;
      ++damped_steps_;
      ++rejected_backoff_steps_;
      ++total_steps_;
      return res;
    }

    if (!std::isfinite(lambda_kl_) || lambda_kl_ < 0.0) {
      lambda_kl_ = 1.0;
    }

    // Snapshot unmodified fixed-baseline logits on host scratch (0 MiB VRAM).
    baseline_logits_.assign(logits, logits + num_experts);
    select_topk_experts(baseline_logits_.data(), num_experts, top_k, baseline_topk_);

    // Compute exact fixed-baseline router probabilities.
    compute_log_softmax(baseline_logits_.data(), num_experts, base_log_probs_);
    base_probs_.resize(num_experts);
    for (std::size_t e = 0; e < num_experts; ++e) {
      base_probs_[e] = std::exp(base_log_probs_[e]);
    }

    const double hard_cap = std::min(config_.effective_kld_cap(), kRemoeHardRejectKld);
    const double target_cap = hard_cap * std::max(0.5, std::min(1.0, config_.safety_margin));

    // Initial Trust-KL damped candidate alpha.
    double alpha = static_cast<double>(config_.raw_alpha_reuse);
    if (lambda_kl_ > 1.0) {
      alpha /= std::sqrt(lambda_kl_);
    }

    double est_kld = compute_exact_kld_for_alpha(
        base_probs_, is_recent_or_vram_hot, num_experts, alpha);

    const int bisect_iters = std::clamp(config_.max_bisect_iters, 1, 64);
    const double adapt_rate =
        (std::isfinite(config_.lambda_adapt_rate) && config_.lambda_adapt_rate >= 0.0)
            ? std::min(config_.lambda_adapt_rate, 10.0)
            : 0.35;

    // If raw or initial damped alpha exceeds target_cap, bisect strictly into trust region.
    if (config_.allow_damping && est_kld > target_cap) {
      res.damped = true;
      double lo = 0.0;
      double hi = alpha;
      for (int iter = 0; iter < bisect_iters; ++iter) {
        const double mid = 0.5 * (lo + hi);
        const double mid_kld = compute_exact_kld_for_alpha(
            base_probs_, is_recent_or_vram_hot, num_experts, mid);
        if (mid_kld <= target_cap) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      alpha = lo;
      // Adaptive dual ascent on lambda_kl to remember pressure across tokens.
      const double ratio = (target_cap > 0.0) ? std::min(10.0, est_kld / target_cap) : 10.0;
      lambda_kl_ = std::min(64.0, lambda_kl_ * (1.0 + adapt_rate * (ratio - 1.0)));
    } else if (lambda_kl_ > config_.lambda_kl) {
      // Gentle relaxation back toward nominal lambda_kl when safely inside trust region.
      lambda_kl_ = std::max(config_.lambda_kl, lambda_kl_ * 0.96);
    }

    // Apply in-place bonus to logits.
    const float applied_alpha_f = static_cast<float>(alpha);
    for (std::size_t e = 0; e < num_experts; ++e) {
      if (is_recent_or_vram_hot[e] != 0) {
        logits[e] = baseline_logits_[e] + applied_alpha_f;
      }
    }

    // Exact post-perturbation verification against unmodified fixed-baseline logits.
    double exact_kld = compute_exact_router_kld(
        baseline_logits_.data(), logits, num_experts);

    // Hard Reject Guard: NEVER breach hard_cap or kRemoeHardRejectKld (0.005), or accept NaN/Inf.
    if (!std::isfinite(exact_kld) || exact_kld > hard_cap || exact_kld > kRemoeHardRejectKld) {
      // Back off completely to unmodified baseline logits (Delta-KLD = 0.0).
      std::copy(baseline_logits_.begin(), baseline_logits_.end(), logits);
      exact_kld = 0.0;
      res.applied_alpha = 0.0f;
      res.rejected_and_backed_off = true;
      res.damped = true;
      ++rejected_backoff_steps_;
    } else {
      res.applied_alpha = applied_alpha_f;
    }

    if (res.damped) {
      ++damped_steps_;
    }

    // Check if Top-K selection changed.
    select_topk_experts(logits, num_experts, top_k, modified_topk_);
    std::sort(baseline_topk_.begin(), baseline_topk_.end());
    std::sort(modified_topk_.begin(), modified_topk_.end());
    res.topk_changed = (baseline_topk_ != modified_topk_);

    res.delta_kld_vs_fixed_baseline = exact_kld;
    res.current_lambda_kl = lambda_kl_;
    res.observed_tier = classify_kld_tier(exact_kld);

    cumulative_kld_sum_ += exact_kld;
    if (exact_kld > max_observed_kld_) {
      max_observed_kld_ = exact_kld;
    }
    ++total_steps_;
    return res;
  }

 private:
  RemoeTrustKlConfig config_;
  double lambda_kl_ = 1.0;
  double cumulative_kld_sum_ = 0.0;
  double max_observed_kld_ = 0.0;
  std::uint64_t total_steps_ = 0;
  std::uint64_t damped_steps_ = 0;
  std::uint64_t rejected_backoff_steps_ = 0;

  // Reusable host-only scratch buffers (0 MiB VRAM overhead).
  std::vector<float> baseline_logits_;
  std::vector<double> base_log_probs_;
  std::vector<double> base_probs_;
  std::vector<uint16_t> baseline_topk_;
  std::vector<uint16_t> modified_topk_;
};

// ============================================================================
// Realistic Qwen4-35B-A3B Simulation on RX 7800 XT (14848 MiB Cap) + 9700X
// ============================================================================

struct Qwen4SimParams {
  std::size_t num_layers = 40;
  std::size_t num_experts = 128;
  std::size_t top_k = 8;
  std::size_t num_tokens = 128;

  // RX 7800 XT (gfx1101) Safe HIP Cap = 14848 MiB.
  // Out of 128 experts/layer (~3.6 MiB/expert Q4_K_M), ~72 experts/layer fit
  // in the VRAM hotset LRU cache alongside attention, KV cache, and embeddings.
  double safe_hip_cap_mib = 14848.0;
  std::size_t vram_hotset_per_layer = 72;

  // MTP-off decode timing model (RX 7800 XT GDDR6 + PCIe 4.0 x16 DDR5 offload):
  // Base GPU compute + VRAM-resident expert bandwidth per token (ms).
  double base_gpu_compute_ms_per_token = 14.5;
  // Unhidden PCIe 4.0 H2D + DDR5 stall penalty per VRAM-miss expert (ms).
  double unhidden_miss_penalty_ms = 0.145;

  std::uint64_t seed = 20261206ULL;
};

struct Qwen4SimMetrics {
  std::string mode_name;
  TrustKlTier observed_tier = TrustKlTier::Disabled;
  double extra_vram_mib = 0.0;

  double step_expert_reuse_rate_pct = 0.0;   // Step-to-step overlap |E_t \cap E_{t-1}| / top_k
  double reuse_uplift_pp = 0.0;              // +pp vs baseline
  double reuse_uplift_rel_pct = 0.0;         // +% relative vs baseline

  double vram_hit_rate_pct = 0.0;            // % of active experts already in VRAM hotset
  double vram_hit_uplift_pp = 0.0;           // +pp vs baseline

  double mean_delta_kld = 0.0;               // Mean exact Delta-KLD vs fixed baseline
  double max_delta_kld = 0.0;                // Max per-token/layer Delta-KLD vs fixed baseline

  double projected_tpot_ms = 0.0;            // Projected ms/token (MTP-off)
  double projected_decode_tok_s = 0.0;       // Projected tok/s (MTP-off)
  double projected_speedup_x = 1.0;          // Speedup multiple vs unmodified baseline

  std::uint64_t total_router_calls = 0;
  std::uint64_t damped_calls = 0;
  std::uint64_t rejected_backoffs = 0;
};

namespace detail {

// Deterministic SplitMix64 PRNG for reproducible simulation across compilers/platforms.
class SplitMix64 {
 public:
  explicit SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

  std::uint64_t next_u64() noexcept {
    std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  double next_uniform01() noexcept {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  // Box-Muller standard normal N(0, 1).
  double next_normal() noexcept {
    const double u1 = std::max(1e-12, next_uniform01());
    const double u2 = next_uniform01();
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
  }

 private:
  std::uint64_t state_;
};

// Simple per-layer LRU cache modeling the VRAM hotset (capacity = vram_hotset_per_layer).
class LayerVramLruCache {
 public:
  LayerVramLruCache(std::size_t num_experts, std::size_t capacity)
      : num_experts_(num_experts),
        capacity_(std::min(capacity, num_experts)),
        resident_(num_experts, 0),
        last_used_(num_experts, 0) {
    // Warm-start cache with experts [0 .. capacity - 1] (most popular static warmset).
    for (std::size_t e = 0; e < capacity_; ++e) {
      resident_[e] = 1;
      last_used_[e] = static_cast<std::uint64_t>(capacity_ - e);
    }
    tick_ = static_cast<std::uint64_t>(capacity_ + 1);
  }

  bool is_resident(std::size_t expert_id) const noexcept {
    return expert_id < num_experts_ && resident_[expert_id] != 0;
  }

  // Touch an active expert; returns true if VRAM hit, false if miss (and inserts via LRU).
  bool access(std::size_t expert_id) noexcept {
    if (expert_id >= num_experts_ || capacity_ == 0) {
      return false;
    }
    ++tick_;
    if (resident_[expert_id] != 0) {
      last_used_[expert_id] = tick_;
      return true;
    }
    // Evict least-recently-used resident expert.
    std::size_t victim = num_experts_;
    std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t e = 0; e < num_experts_; ++e) {
      if (resident_[e] != 0 && last_used_[e] < oldest_tick) {
        oldest_tick = last_used_[e];
        victim = e;
      }
    }
    if (victim < num_experts_) {
      resident_[victim] = 0;
    }
    resident_[expert_id] = 1;
    last_used_[expert_id] = tick_;
    return false;
  }

 private:
  std::size_t num_experts_;
  std::size_t capacity_;
  std::vector<uint8_t> resident_;
  std::vector<std::uint64_t> last_used_;
  std::uint64_t tick_ = 0;
};

}  // namespace detail

// Runs a single mode (Baseline, Gold, or Silver) on identical deterministic Qwen4-35B-A3B
// 40-layer x 128-expert x 128-token router logit trajectories.
inline Qwen4SimMetrics run_qwen4_remoe_simulation_mode(const Qwen4SimParams& params,
                                                       const RemoeTrustKlConfig& config,
                                                       const std::string& mode_name,
                                                       const Qwen4SimMetrics* baseline_ref = nullptr) {
  detail::SplitMix64 rng(params.seed);

  // Per-layer static Zipfian popularity prior + AR(1) temporal topic state.
  std::vector<std::vector<float>> base_prior(
      params.num_layers, std::vector<float>(params.num_experts, 0.0f));
  std::vector<std::vector<float>> topic_state(
      params.num_layers, std::vector<float>(params.num_experts, 0.0f));

  for (std::size_t l = 0; l < params.num_layers; ++l) {
    for (std::size_t e = 0; e < params.num_experts; ++e) {
      // Mild power-law popularity skew typical of Qwen MoE routers.
      const double rank_bias = -0.35 * std::log(1.0 + static_cast<double>(e) / 16.0);
      base_prior[l][e] = static_cast<float>(rank_bias + 0.12 * rng.next_normal());
      topic_state[l][e] = static_cast<float>(0.45 * rng.next_normal());
    }
  }

  std::vector<detail::LayerVramLruCache> vram_caches;
  vram_caches.reserve(params.num_layers);
  for (std::size_t l = 0; l < params.num_layers; ++l) {
    vram_caches.emplace_back(params.num_experts, params.vram_hotset_per_layer);
  }

  // Previous-token active experts per layer (lag-1 temporal locality).
  std::vector<std::vector<uint8_t>> prev_active(
      params.num_layers, std::vector<uint8_t>(params.num_experts, 0));

  RemoeTrustKlRouter router(config);

  std::vector<float> logits(params.num_experts, 0.0f);
  std::vector<uint8_t> hot_mask(params.num_experts, 0);
  std::vector<uint16_t> selected;

  std::uint64_t total_expert_slots = 0;
  std::uint64_t total_vram_hits = 0;
  std::uint64_t total_reuse_slots = 0;
  std::uint64_t total_reused_experts = 0;

  constexpr float kArRho = 0.72f;
  constexpr float kInnovationStd = 0.42f;
  constexpr float kTokenNoiseStd = 0.34f;

  for (std::size_t t = 0; t < params.num_tokens; ++t) {
    for (std::size_t l = 0; l < params.num_layers; ++l) {
      // Advance correlated hidden-state topic vector and synthesize router logits.
      for (std::size_t e = 0; e < params.num_experts; ++e) {
        topic_state[l][e] =
            kArRho * topic_state[l][e] + kInnovationStd * static_cast<float>(rng.next_normal());
        logits[e] = base_prior[l][e] + topic_state[l][e] +
                    kTokenNoiseStd * static_cast<float>(rng.next_normal());

        // Indicator: 1 if expert was selected at t-1 OR is currently VRAM-resident.
        hot_mask[e] = (prev_active[l][e] != 0 || vram_caches[l].is_resident(e)) ? 1 : 0;
      }

      // Apply ReMoE Trust-KL router bias in-place (no-op when disabled).
      (void)router.apply_in_place(logits.data(), params.num_experts, hot_mask.data(), params.top_k);

      // Top-8 expert selection.
      select_topk_experts(logits.data(), params.num_experts, params.top_k, selected);

      // Measure step-to-step expert reuse (for t >= 1) and VRAM cache hits.
      if (t > 0) {
        total_reuse_slots += params.top_k;
        for (uint16_t eid : selected) {
          if (prev_active[l][eid] != 0) {
            ++total_reused_experts;
          }
        }
      }

      std::fill(prev_active[l].begin(), prev_active[l].end(), 0);
      for (uint16_t eid : selected) {
        prev_active[l][eid] = 1;
        ++total_expert_slots;
        if (vram_caches[l].access(eid)) {
          ++total_vram_hits;
        }
      }
    }
  }

  Qwen4SimMetrics m;
  m.mode_name = mode_name;
  m.extra_vram_mib = RemoeTrustKlRouter::extra_vram_mib();
  m.mean_delta_kld = router.cumulative_mean_kld();
  m.max_delta_kld = router.max_observed_kld();
  m.observed_tier = router.is_enabled() ? classify_kld_tier(m.max_delta_kld) : TrustKlTier::Disabled;
  m.total_router_calls = router.total_steps();
  m.damped_calls = router.damped_steps();
  m.rejected_backoffs = router.rejected_backoff_steps();

  m.step_expert_reuse_rate_pct =
      (total_reuse_slots > 0)
          ? (100.0 * static_cast<double>(total_reused_experts) /
             static_cast<double>(total_reuse_slots))
          : 0.0;
  m.vram_hit_rate_pct =
      (total_expert_slots > 0)
          ? (100.0 * static_cast<double>(total_vram_hits) /
             static_cast<double>(total_expert_slots))
          : 0.0;

  const double misses_per_token =
      (params.num_tokens > 0)
          ? (static_cast<double>(total_expert_slots - total_vram_hits) /
             static_cast<double>(params.num_tokens))
          : 0.0;
  m.projected_tpot_ms =
      params.base_gpu_compute_ms_per_token + misses_per_token * params.unhidden_miss_penalty_ms;
  m.projected_decode_tok_s = (m.projected_tpot_ms > 0.0) ? (1000.0 / m.projected_tpot_ms) : 0.0;

  if (baseline_ref != nullptr && baseline_ref->projected_decode_tok_s > 0.0) {
    m.reuse_uplift_pp = m.step_expert_reuse_rate_pct - baseline_ref->step_expert_reuse_rate_pct;
    m.reuse_uplift_rel_pct =
        (baseline_ref->step_expert_reuse_rate_pct > 0.0)
            ? (100.0 * m.reuse_uplift_pp / baseline_ref->step_expert_reuse_rate_pct)
            : 0.0;
    m.vram_hit_uplift_pp = m.vram_hit_rate_pct - baseline_ref->vram_hit_rate_pct;
    m.projected_speedup_x = m.projected_decode_tok_s / baseline_ref->projected_decode_tok_s;
  } else {
    m.reuse_uplift_pp = 0.0;
    m.reuse_uplift_rel_pct = 0.0;
    m.vram_hit_uplift_pp = 0.0;
    m.projected_speedup_x = 1.0;
  }

  return m;
}

struct Qwen4SimComparison {
  Qwen4SimMetrics baseline;
  Qwen4SimMetrics gold;
  Qwen4SimMetrics silver;
};

inline Qwen4SimComparison run_qwen4_remoe_comparison(
    const Qwen4SimParams& params = Qwen4SimParams{}) {
  Qwen4SimComparison cmp;
  cmp.baseline = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::disabled(), "Baseline (Unmodified)", nullptr);
  cmp.gold = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::gold_preset(true), "ReMoE Trust-KL Gold", &cmp.baseline);
  cmp.silver = run_qwen4_remoe_simulation_mode(
      params, RemoeTrustKlConfig::silver_preset(true), "ReMoE Trust-KL Silver", &cmp.baseline);
  return cmp;
}

}  // namespace core
}  // namespace strata
