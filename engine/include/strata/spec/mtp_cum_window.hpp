// include/strata/spec/mtp_cum_window.hpp - Lossless (Delta-KLD=0) cumulative survival-probability MTP window & chain rule.
//
// Inspired by sasasin/Strata#1 (STRATA_SASASIN_MTP_CUM), generalized as STRATA_MTP_CUM_P (default OFF = 0.0).
// Stops MTP drafting AND verify-window expansion once the prefix survival probability
//   prod_{j=0..t-1} dprob[j] < P
// eliminating wasted verify rows (~2 ms/row on RX 7800 XT) when prefix survival probability is already low.
// Because speculative rejection sampling is exact for any verify window width T >= 1, trimming the window
// is strictly lossless (Delta-KLD = 0).
//
// Header-only, standard C++17, no device types.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::spec {

/// Sanitize a probability or threshold into [0.0, 1.0] (non-finite or <= 0 maps to 0.0).
inline double sanitize_prob(double d) noexcept {
    return (std::isfinite(d) && d > 0.0) ? std::min(d, 1.0) : 0.0;
}

/// Sanitize a single draft probability into [0.0, 1.0].
inline double sanitize_draft_prob(float p) noexcept {
    return sanitize_prob(static_cast<double>(p));
}

/// Reads STRATA_MTP_CUM_P from the environment (default OFF = 0.0).
/// Values <= 0 or non-finite disable the rule (returns 0.0); values > 1.0 are clamped to 1.0.
inline double mtp_cum_p() noexcept {
    const char* env = std::getenv("STRATA_MTP_CUM_P");
    if (env == nullptr || env[0] == '\0') return 0.0;
    char* end = nullptr;
    const double val = std::strtod(env, &end);
    if (end == env) return 0.0;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0') return 0.0;
    const double clamped = sanitize_prob(val);
    return clamped >= 1.0 ? (1.0 - 1e-6) : clamped;
}

/// True when STRATA_MTP_CUM_P is enabled (> 0.0).
inline bool mtp_cum_enabled() noexcept {
    return mtp_cum_p() > 0.0;
}

/// Stateful helper for the MTP drafting chain loop.
/// Stops drafting immediately once the cumulative survival probability drops below `min_cum_p`,
/// avoiding both remaining MTP draft steps and wasted verify rows.
struct MtpCumChain {
    double min_cum_p = 0.0;
    double cum_p = 1.0;
    int kept_drafts = 0;
    bool stopped = false;

    explicit MtpCumChain(double threshold = mtp_cum_p()) noexcept
        : min_cum_p(sanitize_prob(threshold)) {}

    /// Advance the chain with the newly sampled draft's probability `draft_prob`.
    /// Returns true if this draft is kept (and drafting may continue); false if the cutoff tripped.
    bool step(float draft_prob) noexcept {
        if (stopped) return false;
        cum_p *= sanitize_draft_prob(draft_prob);
        if (min_cum_p > 0.0 && cum_p < min_cum_p) {
            stopped = true;
            return false;
        }
        ++kept_drafts;
        return true;
    }

    /// Total verify window width (1 base row + accepted draft rows).
    int verify_window() const noexcept {
        return 1 + kept_drafts;
    }
};

/// Expected accepted tokens for a verify window of `window` rows (1 base token + `window - 1` drafts).
/// E[accepted] = 1 + sum_{k=0}^{window-2} prod_{j=0}^{k} dprob[j].
inline double expected_accepted_tokens(const float* dprob, int window) noexcept {
    if (window <= 1 || dprob == nullptr) return 1.0;
    double expected = 1.0;
    double surv = 1.0;
    for (int j = 0; j < window - 1; ++j) {
        surv *= sanitize_draft_prob(dprob[j]);
        if (surv <= 0.0) break;
        expected += surv;
    }
    return expected;
}

/// Lossless cumulative survival-probability + optional cost-aware MTP verify window selector.
///
/// - `dprob`: array of at least `cap - 1` draft probabilities (dprob[j] for verify row j + 1).
/// - `cap`: maximum verify window width (>= 1; 1 base row + up to cap - 1 draft rows).
/// - `min_cum_p`: cumulative survival probability threshold P (<= 0 disables pure threshold cutoff).
/// - `row_cost_ms`: incremental verify cost per extra row in ms (<= 0 disables marginal-gain cutoff).
/// - `base_step_ms`: baseline single-row verify latency in ms (used only when row_cost_ms > 0).
///
/// Returns verify window width T in [1, cap].
inline int choose_cum_mtp_window(const float* dprob,
                                 int cap,
                                 double min_cum_p,
                                 double row_cost_ms = 0.0,
                                 double base_step_ms = 18.0) noexcept {
    if (cap <= 1) return 1;
    if (dprob == nullptr) return cap;

    const double thresh = sanitize_prob(min_cum_p);
    const bool use_cum = thresh > 0.0;
    const bool use_cost = std::isfinite(row_cost_ms) && row_cost_ms > 0.0 &&
                          std::isfinite(base_step_ms) && base_step_ms > 0.0;
    if (!use_cum && !use_cost) return cap;

    int window = 1;
    double surv = 1.0;
    double exp_tokens = 1.0;
    double total_ms = use_cost ? base_step_ms : 0.0;

    for (int j = 0; j < cap - 1; ++j) {
        surv *= sanitize_draft_prob(dprob[j]);
        if (use_cum && surv < thresh) break;
        if (use_cost) {
            // Marginal gain (surv / row_cost_ms) < current throughput (exp_tokens / total_ms)
            if (surv * total_ms < exp_tokens * row_cost_ms) break;
            exp_tokens += surv;
            total_ms += row_cost_ms;
        }
        ++window;
    }
    return window;
}

/// Convenience overload taking a std::vector<float> of draft probabilities.
/// `cap` defaults to dprob.size() + 1 (1 base row + all drafts) when <= 0.
inline int choose_cum_mtp_window(const std::vector<float>& dprob,
                                 int cap = 0,
                                 double min_cum_p = mtp_cum_p(),
                                 double row_cost_ms = 0.0,
                                 double base_step_ms = 18.0) noexcept {
    constexpr size_t kMaxInt = static_cast<size_t>(std::numeric_limits<int>::max());
    const int max_cap = (dprob.size() >= kMaxInt) ? std::numeric_limits<int>::max()
                                                  : static_cast<int>(dprob.size()) + 1;
    const int eff_cap = (cap > 0) ? std::min(cap, max_cap) : max_cap;
    return choose_cum_mtp_window(dprob.empty() ? nullptr : dprob.data(),
                                 eff_cap,
                                 min_cum_p,
                                 row_cost_ms,
                                 base_step_ms);
}

}  // namespace strata::spec
