#pragma once
// engine/include/strata/core/speculative_cascade_router.hpp
//
// Pack 23 Lane 4 (Track B: SOTA Import):
// 3-Tier Speculative Cascade Router: N-gram/Lookahead -> MTP/EAGLE-3 -> Target.
//
// References:
//   - Speculative Cascades / Multi-Tier Speculative Decoding (Narasimhan et al., 2024)
//   - Medusa / Hydra / EAGLE-3 Draft-Head Speculative Decoding
//   - Lookahead Decoding & Zero-Cost Prompt/N-gram Lookup Drafting (Fu et al., 2024)
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (unique helper namespace spec_cascade_detail,
//     zero ODR collisions, zero external dependencies beyond strata_opt_common.hpp).
//   - Dynamic env toggle STRATA_SPEC_CASCADE_ROUTER via spec_cascade_router_enabled()
//     (default OFF; NEVER static-const cached).
//   - Cost-ordered 3-tier decode routing:
//       Tier 0 (ZeroCostNgramLookahead): 0 ms GPU draft cost (CPU N-gram / Lookahead hit).
//       Tier 1 (FastMtpEagleDraft):      low GPU draft cost (Strata MTP-1207 / EAGLE-3 head).
//       Tier 2 (DirectAutoregressive):   zero draft overhead when speedup < breakeven.
//   - Exact rolling EMA expected throughput E[accepted_tokens] / E[step_time_us] and relative
//     speedup vs Tier 2 per tier, with hysteresis cooldown/margin to prevent tier-flapping.
//   - Automatic Tier 0 -> Tier 1 fallback on N-gram/Lookahead cache miss, automatic demotion
//     to Tier 2 when Tier 1 expected speedup < min_speedup_threshold, and periodic probe
//     recovery when the generation domain shifts back to structured/predictable text.
//   - Full NaN / Inf / zero-latency / overflow safety across all inputs, configs, and stats.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::core {

inline constexpr const char* kEnvSpecCascadeRouter = "STRATA_SPEC_CASCADE_ROUTER";

// Dynamic env toggle: reads STRATA_SPEC_CASCADE_ROUTER on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool spec_cascade_router_enabled() noexcept {
    return env_flag_enabled(kEnvSpecCascadeRouter);
}

// 3 cost-ordered speculative decode tiers.
enum class SpecCascadeTier : std::uint8_t {
    ZeroCostNgramLookahead = 0,  // Tier 0: 0 ms GPU draft cost (CPU/N-gram/Lookahead hit)
    FastMtpEagleDraft = 1,       // Tier 1: low GPU draft cost (Strata MTP-1207 / EAGLE-3)
    DirectAutoregressive = 2,    // Tier 2: zero draft overhead (direct target decode)
};

inline constexpr std::size_t kSpecCascadeTierCount = 3u;

inline constexpr const char* spec_cascade_tier_name(SpecCascadeTier tier) noexcept {
    switch (tier) {
        case SpecCascadeTier::ZeroCostNgramLookahead:
            return "ZeroCostNgramLookahead";
        case SpecCascadeTier::FastMtpEagleDraft:
            return "FastMtpEagleDraft";
        case SpecCascadeTier::DirectAutoregressive:
            return "DirectAutoregressive";
    }
    return "DirectAutoregressive";
}

// Routing decision explanation for telemetry and diagnostics.
enum class SpecCascadeReason : std::uint8_t {
    RouterDisabled = 0,
    ColdStartPrior = 1,
    HighestThroughput = 2,
    HysteresisHold = 3,
    NgramMissFallbackToTier1 = 4,
    NgramMissFallbackToTier2 = 5,
    DemotedBelowBreakeven = 6,
    PeriodicProbeRecovery = 7,
};

inline constexpr const char* spec_cascade_reason_name(SpecCascadeReason reason) noexcept {
    switch (reason) {
        case SpecCascadeReason::RouterDisabled:
            return "RouterDisabled";
        case SpecCascadeReason::ColdStartPrior:
            return "ColdStartPrior";
        case SpecCascadeReason::HighestThroughput:
            return "HighestThroughput";
        case SpecCascadeReason::HysteresisHold:
            return "HysteresisHold";
        case SpecCascadeReason::NgramMissFallbackToTier1:
            return "NgramMissFallbackToTier1";
        case SpecCascadeReason::NgramMissFallbackToTier2:
            return "NgramMissFallbackToTier2";
        case SpecCascadeReason::DemotedBelowBreakeven:
            return "DemotedBelowBreakeven";
        case SpecCascadeReason::PeriodicProbeRecovery:
            return "PeriodicProbeRecovery";
    }
    return "RouterDisabled";
}

namespace spec_cascade_detail {

inline constexpr double kMinStepTimeUs = 1.0;              // 1 us floor
inline constexpr double kMaxStepTimeUs = 60'000'000.0;     // 60 s ceiling
inline constexpr double kMinAcceptedTokens = 0.0;
inline constexpr double kMaxAcceptedTokens = 1024.0;
inline constexpr double kMaxTotalStepTimeUs = 1.0e15;      // Prevents double overflow
inline constexpr double kMinEmaAlpha = 1.0e-3;
inline constexpr double kMaxEmaAlpha = 1.0;
inline constexpr double kMinSpeedupThreshold = 1.0;
inline constexpr double kMaxSpeedupThreshold = 10.0;
inline constexpr double kMinHysteresisMargin = 0.0;
inline constexpr double kMaxHysteresisMargin = 2.0;

inline constexpr std::size_t tier_index(SpecCascadeTier tier) noexcept {
    const auto idx = static_cast<std::size_t>(tier);
    return idx < kSpecCascadeTierCount ? idx : (kSpecCascadeTierCount - 1u);
}

inline bool is_valid_tier(SpecCascadeTier tier) noexcept {
    return static_cast<std::size_t>(tier) < kSpecCascadeTierCount;
}

inline bool is_finite_positive(double v) noexcept {
    return std::isfinite(v) && v > 0.0;
}

inline bool is_finite_non_negative(double v) noexcept {
    return std::isfinite(v) && v >= 0.0;
}

inline double sanitize_range(double v, double lo, double hi, double fallback) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    return std::clamp(v, lo, hi);
}

inline double safe_div(double num, double den, double fallback) noexcept {
    if (!std::isfinite(num) || !std::isfinite(den) || den <= 0.0) {
        return fallback;
    }
    const double q = num / den;
    return std::isfinite(q) ? q : fallback;
}

inline double ema_blend(double current, double sample, double alpha, double lo, double hi) noexcept {
    const double a = sanitize_range(alpha, kMinEmaAlpha, kMaxEmaAlpha, 0.20);
    const double c = sanitize_range(current, lo, hi, lo);
    const double s = sanitize_range(sample, lo, hi, lo);
    const double next = (1.0 - a) * c + a * s;
    return sanitize_range(next, lo, hi, c);
}

inline std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    return (a > max_v - b) ? max_v : (a + b);
}

inline double saturating_add_time(double acc, double delta) noexcept {
    if (!is_finite_non_negative(acc)) {
        acc = 0.0;
    }
    if (!is_finite_non_negative(delta)) {
        return acc;
    }
    const double sum = acc + delta;
    if (!std::isfinite(sum) || sum > kMaxTotalStepTimeUs) {
        return kMaxTotalStepTimeUs;
    }
    return sum;
}

}  // namespace spec_cascade_detail

// Configuration for SpeculativeCascadeRouter.
struct SpecCascadeConfig {
    // Rolling EMA smoothing factor in [0.001, 1.0].
    double ema_alpha = 0.20;
    // Faster EMA blend applied to probe recovery outcomes in [ema_alpha, 1.0].
    double probe_recovery_alpha = 0.50;
    // Minimum expected speedup vs Tier 2 required to stay in speculative Tier 0 / Tier 1.
    double min_speedup_threshold = 1.05;
    // Relative throughput margin required to switch between two healthy eligible tiers.
    double hysteresis_margin = 0.05;
    // Cooldown steps after a non-forced tier switch to prevent flapping.
    std::uint32_t hysteresis_cooldown_steps = 4u;
    // Number of Tier 2 steps between periodic recovery probes when Tier 1 is demoted.
    std::uint32_t probe_interval_steps = 16u;
    // Minimum Tier 1 outcome observations before allowing demotion to Tier 2.
    std::uint32_t min_samples_before_demote = 3u;
    // Minimum N-gram/Lookahead match length required to consider Tier 0 eligible.
    std::uint32_t min_ngram_match_len = 1u;

    // Cold-start priors (accepted tokens per step and step latency in microseconds).
    double prior_tier0_accepted = 3.5;
    double prior_tier0_step_us = 10500.0;   // 0 ms GPU draft + target verify (~10.5 ms)
    double prior_tier1_accepted = 2.6;
    double prior_tier1_step_us = 12000.0;   // Low GPU MTP/EAGLE-3 draft + verify (~12.0 ms)
    double prior_tier2_accepted = 1.0;
    double prior_tier2_step_us = 10000.0;   // Direct target decode (~10.0 ms)
};

// Per-decode-step routing inputs.
struct SpecCascadeStepInput {
    bool ngram_match_available = false;     // True if CPU N-gram/Lookahead pool found a draft match
    std::uint32_t ngram_match_len = 0u;     // Matched token count (0 with available=true treated as 1 if min_len<=1)
    bool mtp_eagle_available = true;        // True if Tier 1 MTP-1207 / EAGLE-3 draft head is available
};

// Per-tier rolling EMA statistics.
struct SpecCascadeTierStats {
    double ema_accepted_tokens = 1.0;
    double ema_step_time_us = 10000.0;
    std::uint64_t sample_count = 0u;
    std::uint64_t total_accepted_tokens = 0u;
    double total_step_time_us = 0.0;

    // Exact expected throughput E[accepted_tokens] / E[step_time_us] (tokens / us).
    double expected_throughput_tok_per_us() const noexcept {
        if (!spec_cascade_detail::is_finite_non_negative(ema_accepted_tokens)) {
            return 0.0;
        }
        return spec_cascade_detail::safe_div(ema_accepted_tokens, ema_step_time_us, 0.0);
    }

    // Convenience throughput in tokens / second.
    double expected_tokens_per_sec() const noexcept {
        const double tpu = expected_throughput_tok_per_us();
        const double tps = tpu * 1.0e6;
        return std::isfinite(tps) ? tps : 0.0;
    }
};

// Output of a single routing decision.
struct SpecCascadeDecision {
    SpecCascadeTier tier = SpecCascadeTier::DirectAutoregressive;
    SpecCascadeReason reason = SpecCascadeReason::ColdStartPrior;
    bool is_probe = false;
    double expected_throughput_tok_per_us = 0.0;
    double expected_speedup_vs_tier2 = 1.0;
    double tier0_speedup = 0.0;
    double tier1_speedup = 0.0;
    double tier2_speedup = 1.0;
    std::uint32_t cooldown_remaining = 0u;
};

// Cumulative router telemetry.
struct SpecCascadeTelemetry {
    std::uint64_t total_decisions = 0u;
    std::array<std::uint64_t, kSpecCascadeTierCount> tier_selections{0u, 0u, 0u};
    std::uint64_t ngram_miss_fallbacks = 0u;
    std::uint64_t tier2_demotions = 0u;
    std::uint64_t probe_attempts = 0u;
    std::uint64_t probe_recoveries = 0u;
    std::uint64_t hysteresis_holds = 0u;
    std::uint64_t rejected_invalid_outcomes = 0u;
};

// 3-Tier Speculative Cascade Router:
//   Tier 0 (ZeroCostNgramLookahead) -> Tier 1 (FastMtpEagleDraft) -> Tier 2 (DirectAutoregressive)
class SpeculativeCascadeRouter {
public:
    explicit SpeculativeCascadeRouter(SpecCascadeConfig cfg = {}) noexcept
        : config_(sanitize_config(cfg)) {
        reset();
    }

    void reset() noexcept {
        stats_[0] = SpecCascadeTierStats{
            config_.prior_tier0_accepted, config_.prior_tier0_step_us, 0u, 0u, 0.0};
        stats_[1] = SpecCascadeTierStats{
            config_.prior_tier1_accepted, config_.prior_tier1_step_us, 0u, 0u, 0.0};
        stats_[2] = SpecCascadeTierStats{
            config_.prior_tier2_accepted, config_.prior_tier2_step_us, 0u, 0u, 0.0};

        telemetry_ = SpecCascadeTelemetry{};
        active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
        has_routed_once_ = false;
        tier1_demoted_ = false;
        probe_in_flight_ = false;
        last_decision_was_ngram_miss_ = false;
        cooldown_remaining_ = 0u;
        steps_in_tier2_since_probe_ = 0u;
    }

    const SpecCascadeConfig& config() const noexcept { return config_; }
    SpecCascadeTier active_tier() const noexcept { return active_tier_; }
    bool is_tier1_demoted() const noexcept { return tier1_demoted_; }
    bool is_probe_in_flight() const noexcept { return probe_in_flight_; }
    std::uint32_t cooldown_remaining() const noexcept { return cooldown_remaining_; }
    const SpecCascadeTelemetry& telemetry() const noexcept { return telemetry_; }

    const SpecCascadeTierStats& tier_stats(SpecCascadeTier tier) const noexcept {
        return stats_[spec_cascade_detail::tier_index(tier)];
    }

    // Exact expected throughput E[accepted_tokens] / E[step_time_us] for a tier.
    // Fails closed (0.0) on invalid enum values.
    double expected_throughput_tok_per_us(SpecCascadeTier tier) const noexcept {
        if (!spec_cascade_detail::is_valid_tier(tier)) {
            return 0.0;
        }
        return stats_[spec_cascade_detail::tier_index(tier)].expected_throughput_tok_per_us();
    }

    // Expected speedup ratio relative to Tier 2 (DirectAutoregressive):
    //   (E[accepted_tier] / E[step_time_tier]) / (E[accepted_tier2] / E[step_time_tier2]).
    // Fails closed (0.0) on invalid enum values.
    double expected_speedup(SpecCascadeTier tier) const noexcept {
        if (!spec_cascade_detail::is_valid_tier(tier)) {
            return 0.0;
        }
        if (tier == SpecCascadeTier::DirectAutoregressive) {
            return 1.0;
        }
        const double t_tier = expected_throughput_tok_per_us(tier);
        const double t_base = expected_throughput_tok_per_us(SpecCascadeTier::DirectAutoregressive);
        return spec_cascade_detail::safe_div(t_tier, t_base, 0.0);
    }

    // Records a measured decode step outcome for the given tier.
    // Returns false and leaves state untouched if tier is invalid or inputs are NaN/Inf/<=0.
    bool record_tier_outcome(SpecCascadeTier tier,
                             double accepted_tokens,
                             double step_time_us) noexcept {
        const bool tier2_zero_accepted =
            (tier == SpecCascadeTier::DirectAutoregressive) && !(accepted_tokens > 0.0);
        if (!spec_cascade_detail::is_valid_tier(tier) ||
            !spec_cascade_detail::is_finite_non_negative(accepted_tokens) ||
            tier2_zero_accepted ||
            !spec_cascade_detail::is_finite_positive(step_time_us)) {
            telemetry_.rejected_invalid_outcomes =
                spec_cascade_detail::saturating_add_u64(telemetry_.rejected_invalid_outcomes, 1u);
            return false;
        }

        const double min_acc = (tier == SpecCascadeTier::DirectAutoregressive)
                                   ? 1.0
                                   : spec_cascade_detail::kMinAcceptedTokens;
        const double clamped_acc = std::clamp(
            accepted_tokens,
            min_acc,
            spec_cascade_detail::kMaxAcceptedTokens);
        const double clamped_us = std::clamp(
            step_time_us,
            spec_cascade_detail::kMinStepTimeUs,
            spec_cascade_detail::kMaxStepTimeUs);

        const std::size_t idx = spec_cascade_detail::tier_index(tier);
        SpecCascadeTierStats& st = stats_[idx];

        const bool is_tier1_probe_outcome =
            probe_in_flight_ && (tier == SpecCascadeTier::FastMtpEagleDraft);
        if (is_tier1_probe_outcome) {
            probe_in_flight_ = false;
        }

        double alpha = config_.ema_alpha;
        if (is_tier1_probe_outcome) {
            alpha = std::max(config_.ema_alpha, config_.probe_recovery_alpha);
        }

        if (st.sample_count == 0u) {
            // Blend first measurement with prior using a responsive warm-start weight
            // (0.5 or alpha if larger) so real measurements quickly dominate priors
            // while avoiding single-sample jitter.
            const double first_alpha = std::max(alpha, 0.50);
            st.ema_accepted_tokens = spec_cascade_detail::ema_blend(
                st.ema_accepted_tokens, clamped_acc, first_alpha,
                min_acc,
                spec_cascade_detail::kMaxAcceptedTokens);
            st.ema_step_time_us = spec_cascade_detail::ema_blend(
                st.ema_step_time_us, clamped_us, first_alpha,
                spec_cascade_detail::kMinStepTimeUs,
                spec_cascade_detail::kMaxStepTimeUs);
        } else {
            st.ema_accepted_tokens = spec_cascade_detail::ema_blend(
                st.ema_accepted_tokens, clamped_acc, alpha,
                min_acc,
                spec_cascade_detail::kMaxAcceptedTokens);
            st.ema_step_time_us = spec_cascade_detail::ema_blend(
                st.ema_step_time_us, clamped_us, alpha,
                spec_cascade_detail::kMinStepTimeUs,
                spec_cascade_detail::kMaxStepTimeUs);
        }

        st.sample_count = spec_cascade_detail::saturating_add_u64(st.sample_count, 1u);
        const auto rounded_acc = static_cast<std::uint64_t>(std::llround(clamped_acc));
        st.total_accepted_tokens =
            spec_cascade_detail::saturating_add_u64(st.total_accepted_tokens, rounded_acc);
        st.total_step_time_us =
            spec_cascade_detail::saturating_add_time(st.total_step_time_us, clamped_us);

        // Update Tier 1 demotion / probe-recovery state after updating stats.
        if (tier == SpecCascadeTier::FastMtpEagleDraft ||
            tier == SpecCascadeTier::DirectAutoregressive) {
            const double t1_speedup = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
            const auto t1_samples = stats_[1].sample_count;

            if (tier1_demoted_) {
                if (t1_speedup >= config_.min_speedup_threshold) {
                    tier1_demoted_ = false;
                    steps_in_tier2_since_probe_ = 0u;
                    active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
                    cooldown_remaining_ = config_.hysteresis_cooldown_steps;
                    if (is_tier1_probe_outcome) {
                        telemetry_.probe_recoveries =
                            spec_cascade_detail::saturating_add_u64(telemetry_.probe_recoveries, 1u);
                    }
                }
            } else if (t1_samples >= config_.min_samples_before_demote &&
                       t1_speedup < config_.min_speedup_threshold) {
                tier1_demoted_ = true;
                steps_in_tier2_since_probe_ = 0u;
                cooldown_remaining_ = 0u;
                telemetry_.tier2_demotions =
                    spec_cascade_detail::saturating_add_u64(telemetry_.tier2_demotions, 1u);
            }
        }

        return true;
    }

    // Selects the optimal decode tier for the current step.
    SpecCascadeDecision select_tier(const SpecCascadeStepInput& input) noexcept {
        const double s0 = expected_speedup(SpecCascadeTier::ZeroCostNgramLookahead);
        const double s1 = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
        const double s2 = 1.0;

        const bool tier0_has_match =
            input.ngram_match_available &&
            (input.ngram_match_len == 0u
                 ? (config_.min_ngram_match_len <= 1u)
                 : (input.ngram_match_len >= config_.min_ngram_match_len));

        const bool tier0_healthy = tier0_has_match && (s0 >= config_.min_speedup_threshold);
        const bool tier1_in_warmup =
            input.mtp_eagle_available && !tier1_demoted_ &&
            stats_[1].sample_count > 0u &&
            stats_[1].sample_count < config_.min_samples_before_demote;
        const bool tier1_healthy =
            input.mtp_eagle_available && !tier1_demoted_ &&
            (s1 >= config_.min_speedup_threshold || tier1_in_warmup);

        // Determine whether Tier 0 would be preferred if a match were available.
        const bool tier0_was_preferred =
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead) ||
            (s0 >= config_.min_speedup_threshold && s0 > s1);

        SpecCascadeTier chosen = SpecCascadeTier::DirectAutoregressive;
        SpecCascadeReason reason = SpecCascadeReason::HighestThroughput;
        bool is_probe = false;
        bool is_ngram_miss = false;

        // 1. Find the highest-throughput eligible & healthy tier.
        SpecCascadeTier best_tier = SpecCascadeTier::DirectAutoregressive;
        double best_speedup = s2;

        if (tier1_healthy && (s1 > best_speedup || tier1_in_warmup)) {
            best_tier = SpecCascadeTier::FastMtpEagleDraft;
            best_speedup = s1;
        }
        if (tier0_healthy && s0 >= best_speedup) {
            best_tier = SpecCascadeTier::ZeroCostNgramLookahead;
            best_speedup = s0;
        }

        // 2. Check if we are in Tier 2 because Tier 1 is demoted (or below threshold)
        //    and due for a periodic probe.
        if (best_tier == SpecCascadeTier::DirectAutoregressive &&
            (tier1_demoted_ || s1 < config_.min_speedup_threshold) &&
            input.mtp_eagle_available) {
            ++steps_in_tier2_since_probe_;
            if (steps_in_tier2_since_probe_ >= config_.probe_interval_steps) {
                steps_in_tier2_since_probe_ = 0u;
                probe_in_flight_ = true;
                chosen = SpecCascadeTier::FastMtpEagleDraft;
                reason = SpecCascadeReason::PeriodicProbeRecovery;
                is_probe = true;
                telemetry_.probe_attempts =
                    spec_cascade_detail::saturating_add_u64(telemetry_.probe_attempts, 1u);
                return finalize_decision(chosen, reason, is_probe, s0, s1, s2, false);
            }
        }

        // 3. Handle demotion to Tier 2 when Tier 1 collapsed below breakeven.
        if (best_tier == SpecCascadeTier::DirectAutoregressive && tier1_demoted_) {
            if (!tier0_has_match && active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead) {
                telemetry_.ngram_miss_fallbacks =
                    spec_cascade_detail::saturating_add_u64(telemetry_.ngram_miss_fallbacks, 1u);
            }
            active_tier_ = SpecCascadeTier::DirectAutoregressive;
            cooldown_remaining_ = 0u;
            return finalize_decision(
                SpecCascadeTier::DirectAutoregressive,
                SpecCascadeReason::DemotedBelowBreakeven,
                false, s0, s1, s2, false);
        }

        // 4. Handle forced N-gram miss fallback (Tier 0 unavailable on this step).
        if (!tier0_has_match && tier0_was_preferred &&
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead || !has_routed_once_)) {
            is_ngram_miss = true;
            telemetry_.ngram_miss_fallbacks =
                spec_cascade_detail::saturating_add_u64(telemetry_.ngram_miss_fallbacks, 1u);
            if (tier1_healthy) {
                chosen = SpecCascadeTier::FastMtpEagleDraft;
                reason = SpecCascadeReason::NgramMissFallbackToTier1;
            } else {
                chosen = SpecCascadeTier::DirectAutoregressive;
                reason = SpecCascadeReason::NgramMissFallbackToTier2;
            }
            active_tier_ = chosen;
            return finalize_decision(chosen, reason, false, s0, s1, s2, is_ngram_miss);
        }

        // 5. Cold start: pick best_tier directly on the first routing call.
        if (!has_routed_once_) {
            active_tier_ = best_tier;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(
                best_tier, SpecCascadeReason::ColdStartPrior, false, s0, s1, s2, false);
        }

        // 6. Returning to Tier 0 immediately after a transient N-gram cache miss.
        if (last_decision_was_ngram_miss_ &&
            best_tier == SpecCascadeTier::ZeroCostNgramLookahead) {
            active_tier_ = SpecCascadeTier::ZeroCostNgramLookahead;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(
                SpecCascadeTier::ZeroCostNgramLookahead,
                SpecCascadeReason::HighestThroughput,
                false, s0, s1, s2, false);
        }

        // 7. Check whether the currently active tier is still eligible and healthy.
        const bool active_eligible =
            (active_tier_ == SpecCascadeTier::ZeroCostNgramLookahead && tier0_healthy) ||
            (active_tier_ == SpecCascadeTier::FastMtpEagleDraft && tier1_healthy) ||
            (active_tier_ == SpecCascadeTier::DirectAutoregressive);

        if (!active_eligible) {
            active_tier_ = best_tier;
            cooldown_remaining_ = config_.hysteresis_cooldown_steps;
            return finalize_decision(
                best_tier, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
        }

        // 8. Both active_tier_ and best_tier are eligible: apply hysteresis cooldown & margin.
        if (best_tier == active_tier_) {
            if (cooldown_remaining_ > 0u) {
                --cooldown_remaining_;
            }
            return finalize_decision(
                active_tier_, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
        }

        const double active_tp = expected_throughput_tok_per_us(active_tier_);
        const double best_tp = expected_throughput_tok_per_us(best_tier);

        if (cooldown_remaining_ > 0u) {
            --cooldown_remaining_;
            telemetry_.hysteresis_holds =
                spec_cascade_detail::saturating_add_u64(telemetry_.hysteresis_holds, 1u);
            return finalize_decision(
                active_tier_, SpecCascadeReason::HysteresisHold, false, s0, s1, s2, false);
        }

        if (best_tp < active_tp * (1.0 + config_.hysteresis_margin)) {
            telemetry_.hysteresis_holds =
                spec_cascade_detail::saturating_add_u64(telemetry_.hysteresis_holds, 1u);
            return finalize_decision(
                active_tier_, SpecCascadeReason::HysteresisHold, false, s0, s1, s2, false);
        }

        // Genuine throughput advantage past cooldown & hysteresis margin -> switch tier.
        active_tier_ = best_tier;
        cooldown_remaining_ = config_.hysteresis_cooldown_steps;
        return finalize_decision(
            best_tier, SpecCascadeReason::HighestThroughput, false, s0, s1, s2, false);
    }

    // Dynamic-env-gated wrapper: returns disabled_fallback without mutating state when
    // STRATA_SPEC_CASCADE_ROUTER != "1".
    SpecCascadeDecision select_tier_if_enabled(
        const SpecCascadeStepInput& input,
        SpecCascadeTier disabled_fallback = SpecCascadeTier::DirectAutoregressive) noexcept {
        if (!spec_cascade_router_enabled()) {
            const SpecCascadeTier safe_fb = spec_cascade_detail::is_valid_tier(disabled_fallback)
                                                ? disabled_fallback
                                                : SpecCascadeTier::DirectAutoregressive;
            SpecCascadeDecision d{};
            d.tier = safe_fb;
            d.reason = SpecCascadeReason::RouterDisabled;
            d.is_probe = false;
            d.expected_throughput_tok_per_us = expected_throughput_tok_per_us(safe_fb);
            d.expected_speedup_vs_tier2 = expected_speedup(safe_fb);
            d.tier0_speedup = expected_speedup(SpecCascadeTier::ZeroCostNgramLookahead);
            d.tier1_speedup = expected_speedup(SpecCascadeTier::FastMtpEagleDraft);
            d.tier2_speedup = 1.0;
            d.cooldown_remaining = cooldown_remaining_;
            return d;
        }
        return select_tier(input);
    }

private:
    static SpecCascadeConfig sanitize_config(SpecCascadeConfig cfg) noexcept {
        using namespace spec_cascade_detail;
        cfg.ema_alpha = sanitize_range(cfg.ema_alpha, kMinEmaAlpha, kMaxEmaAlpha, 0.20);
        cfg.probe_recovery_alpha = sanitize_range(
            cfg.probe_recovery_alpha, cfg.ema_alpha, kMaxEmaAlpha, std::max(cfg.ema_alpha, 0.50));
        cfg.min_speedup_threshold = sanitize_range(
            cfg.min_speedup_threshold, kMinSpeedupThreshold, kMaxSpeedupThreshold, 1.05);
        cfg.hysteresis_margin = sanitize_range(
            cfg.hysteresis_margin, kMinHysteresisMargin, kMaxHysteresisMargin, 0.05);
        if (cfg.probe_interval_steps == 0u) {
            cfg.probe_interval_steps = 1u;
        }
        if (cfg.min_samples_before_demote == 0u) {
            cfg.min_samples_before_demote = 1u;
        }
        cfg.prior_tier0_accepted = sanitize_range(
            cfg.prior_tier0_accepted, kMinAcceptedTokens, kMaxAcceptedTokens, 3.5);
        cfg.prior_tier0_step_us = sanitize_range(
            cfg.prior_tier0_step_us, kMinStepTimeUs, kMaxStepTimeUs, 10500.0);
        cfg.prior_tier1_accepted = sanitize_range(
            cfg.prior_tier1_accepted, kMinAcceptedTokens, kMaxAcceptedTokens, 2.6);
        cfg.prior_tier1_step_us = sanitize_range(
            cfg.prior_tier1_step_us, kMinStepTimeUs, kMaxStepTimeUs, 12000.0);
        cfg.prior_tier2_accepted = sanitize_range(
            cfg.prior_tier2_accepted, 1.0, kMaxAcceptedTokens, 1.0);
        cfg.prior_tier2_step_us = sanitize_range(
            cfg.prior_tier2_step_us, kMinStepTimeUs, kMaxStepTimeUs, 10000.0);
        return cfg;
    }

    SpecCascadeDecision finalize_decision(SpecCascadeTier chosen,
                                          SpecCascadeReason reason,
                                          bool is_probe,
                                          double s0,
                                          double s1,
                                          double s2,
                                          bool is_ngram_miss) noexcept {
        has_routed_once_ = true;
        last_decision_was_ngram_miss_ = is_ngram_miss;

        const std::size_t idx = spec_cascade_detail::tier_index(chosen);
        telemetry_.total_decisions =
            spec_cascade_detail::saturating_add_u64(telemetry_.total_decisions, 1u);
        telemetry_.tier_selections[idx] =
            spec_cascade_detail::saturating_add_u64(telemetry_.tier_selections[idx], 1u);

        SpecCascadeDecision d{};
        d.tier = chosen;
        d.reason = reason;
        d.is_probe = is_probe;
        d.expected_throughput_tok_per_us = expected_throughput_tok_per_us(chosen);
        d.expected_speedup_vs_tier2 = expected_speedup(chosen);
        d.tier0_speedup = s0;
        d.tier1_speedup = s1;
        d.tier2_speedup = s2;
        d.cooldown_remaining = cooldown_remaining_;
        return d;
    }

    SpecCascadeConfig config_{};
    std::array<SpecCascadeTierStats, kSpecCascadeTierCount> stats_{};
    SpecCascadeTelemetry telemetry_{};
    SpecCascadeTier active_tier_ = SpecCascadeTier::FastMtpEagleDraft;
    bool has_routed_once_ = false;
    bool tier1_demoted_ = false;
    bool probe_in_flight_ = false;
    bool last_decision_was_ngram_miss_ = false;
    std::uint32_t cooldown_remaining_ = 0u;
    std::uint32_t steps_in_tier2_since_probe_ = 0u;
};

}  // namespace strata::core
