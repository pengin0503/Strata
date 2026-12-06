// src/spec/controller.cpp - see include/strata/spec/controller.hpp.
#include "strata/spec/controller.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace strata::spec {
namespace {

// Opt-in (default OFF): STRATA_SPEC_EWMA_FAST_THROTTLE=1 applies 2x asymmetric EWMA decay on
// rejections so hard prompts throttle draft depth down faster without hurting steady-state recovery.
bool ewma_fast_throttle_enabled() {
    const char* e = std::getenv("STRATA_SPEC_EWMA_FAST_THROTTLE");
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

}  // namespace

double CostModel::step_ms(int k, bool mtp) const {
    const int k_eff = std::clamp(k, 0, K_MAX);
    const int n = std::clamp(k_eff + 1, 1, K_MAX + 1);
    const double dense = std::max(0.0, dense_ms) * std::max(0.0, dense_ratio[n - 1]);
    // CPU misses: distinct experts grow as U(n); each extra token routed to a missed expert adds a fraction of a
    // read. Tokens per distinct expert = n / U(n)-ratio (U measured in units of one token's 10 experts).
    const double u = std::max(1e-6, distinct_ratio[n - 1]);
    const double uses_per_expert = std::max(1.0, (double) n / u);
    const double hr = std::clamp(hit_rate, 0.0, 1.0);
    const double extra = std::max(0.0, extra_use_cost);
    const double cpu = (1.0 - hr) * std::max(0.0, cpu_all_miss_ms) * u * (1.0 + extra * (uses_per_expert - 1.0));
    const double draft = (double) k_eff * std::max(0.0, mtp ? mtp_draft_ms : lookup_draft_ms);
    const double total = dense + cpu + std::max(0.0, sync_ms) + draft;
    return (std::isfinite(total) && total > 1e-6) ? total : 1e-6;
}

Controller::Controller(CostModel cost, double min_gain, double ema)
    : cost_(cost),
      min_gain_((std::isfinite(min_gain) && min_gain >= 0.0) ? min_gain : 0.0),
      ema_((std::isfinite(ema) && ema > 0.0) ? std::clamp(ema, 1e-4, 1.0) : 0.05) {
    // Priors: MTP per-position acceptance from flyweight's measurement on this model (0.86 per draft); lookup by
    // match length from the offline replay (2026-09-23-suffix-lookup). Both are then learned per session.
    mtp_p_.fill(0.86);
    lookup_q_ = {0.35, 0.6, 0.8, 0.92};
}

double Controller::expected(const double* p, int k, bool same) {
    const int k_eff = std::clamp(k, 0, K_MAX);
    double e = 1.0, run = 1.0;                                // the verify pass always commits one token
    for (int i = 0; i < k_eff; ++i) {
        const double raw = same ? p[0] : p[i];
        const double pi = std::isfinite(raw) ? std::clamp(raw, 0.0, 1.0) : 0.0;
        run *= pi;
        e += run;
    }
    return e;
}

Choice Controller::choose(int lookup_available, int lookup_match, bool mtp_ready) const {
    Choice best;
    best.tokens_per_ms = 1.0 / cost_.step_ms(0, false);
    const double baseline = best.tokens_per_ms;
    auto consider = [&](Source s, int k, double e) {
        const double rate = e / cost_.step_ms(k, s == Source::Mtp);
        if (rate > best.tokens_per_ms) best = Choice{s, k, e, rate};
    };
    const int lk = std::clamp(lookup_available, 0, K_MAX);
    const double q = lookup_q_[bucket(lookup_match)];
    for (int k = 1; k <= lk; ++k) consider(Source::Lookup, k, expected(&q, k, true));
    if (mtp_ready)
        for (int k = 1; k <= K_MAX; ++k) consider(Source::Mtp, k, expected(mtp_p_.data(), k, false));
    if (best.source != Source::None && best.tokens_per_ms < baseline * (1.0 + min_gain_)) {
        Choice none;
        none.tokens_per_ms = baseline;
        return none;
    }
    return best;
}

void Controller::observe(const Choice& c, int accepted, int lookup_match) {
    if (c.source == Source::None || c.k <= 0) return;
    const int k_eff = std::min(c.k, K_MAX);
    accepted = std::clamp(accepted, 0, k_eff);
    const bool fast_throttle = ewma_fast_throttle_enabled();
    // Positions 0..accepted-1 were accepted given their prefix; position `accepted` (if drafted) was rejected.
    const int seen = std::min(k_eff, accepted + 1);
    for (int i = 0; i < seen; ++i) {
        const double hit = i < accepted ? 1.0 : 0.0;
        const double alpha = (fast_throttle && hit == 0.0) ? std::min(1.0, ema_ * 2.0) : ema_;
        if (c.source == Source::Mtp) {
            mtp_p_[i] = std::clamp(mtp_p_[i] + alpha * (hit - mtp_p_[i]), 0.0, 1.0);
        } else {
            const int b = bucket(lookup_match);
            lookup_q_[b] = std::clamp(lookup_q_[b] + alpha * (hit - lookup_q_[b]), 0.0, 1.0);
        }
    }
    // When a prefix rejects early on a hard prompt, deeper positions were never reached; gently pull any
    // stale over-optimistic deeper priors down toward the rejected position's updated rate to prevent
    // negative-speedup thrashing back to wide windows.
    if (c.source == Source::Mtp && accepted < k_eff) {
        const double anchor = mtp_p_[accepted];
        const double tail_alpha = fast_throttle ? std::min(1.0, ema_ * 1.5) : ema_;
        for (int i = accepted + 1; i < K_MAX; ++i) {
            if (mtp_p_[i] > anchor) {
                mtp_p_[i] = std::clamp(mtp_p_[i] + tail_alpha * (anchor - mtp_p_[i]), 0.0, 1.0);
            }
        }
    }
    // Everything drafted was accepted: the positions beyond the window were never tested, so without this they
    // keep their prior forever and the window can never grow. Pull them toward the deepest observed rate.
    if (c.source == Source::Mtp && accepted == k_eff && k_eff < K_MAX)
        for (int i = k_eff; i < K_MAX; ++i)
            mtp_p_[i] = std::clamp(mtp_p_[i] + ema_ * (mtp_p_[k_eff - 1] - mtp_p_[i]), 0.0, 1.0);
}

}  // namespace strata::spec
