#pragma once

// Wave 18 (Muse #8 SPEC_PROB): Probabilistic speculative rejection sampling adapter
// for strata-mix. Bridges STRATA_SPEC_PROB / STRATA_SPEC_MIN_TEMP / STRATA_SPEC_PROB_DT /
// STRATA_SPEC_PROB_GATE onto LosslessSampler's exact Leviathan/Chen rejection verifier.

#include "mix_lossless_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata {
namespace mix {

struct SpecProbConfig {
    bool enabled = false;        // STRATA_SPEC_PROB=1 (default OFF)
    float min_temp = 0.05f;      // STRATA_SPEC_MIN_TEMP (below -> greedy)
    float draft_temp = 0.0f;     // STRATA_SPEC_PROB_DT (<=0 -> match target temperature)
    float accept_gate = 0.0f;    // STRATA_SPEC_PROB_GATE (0 -> off; >0 -> auto-disable below rate)
    int gate_min_rounds = 8;     // minimum rounds before gate can trip

    static SpecProbConfig from_env() {
        SpecProbConfig c;
        if (const char* v = std::getenv("STRATA_SPEC_PROB")) {
            c.enabled = (std::atoi(v) != 0);
        }
        if (const char* v = std::getenv("STRATA_SPEC_MIN_TEMP")) {
            const float f = std::strtof(v, nullptr);
            if (std::isfinite(f) && f >= 0.0f) c.min_temp = f;
        }
        if (const char* v = std::getenv("STRATA_SPEC_PROB_DT")) {
            const float f = std::strtof(v, nullptr);
            if (std::isfinite(f) && f >= 0.0f) c.draft_temp = f;
        }
        if (const char* v = std::getenv("STRATA_SPEC_PROB_GATE")) {
            const float f = std::strtof(v, nullptr);
            if (std::isfinite(f) && f >= 0.0f && f <= 1.0f) c.accept_gate = f;
        }
        return c;
    }

    bool active_for(const SamplerConfig& sampler) const noexcept {
        return enabled && sampler.temperature >= min_temp && sampler.top_k != 1;
    }

    float effective_draft_temp(const SamplerConfig& sampler) const noexcept {
        return (draft_temp > 0.0f) ? draft_temp : sampler.temperature;
    }
};

struct SpecProbGate {
    long rounds = 0;
    long drafted = 0;
    long accepted = 0;
    bool tripped = false;

    void record(int k_drafted, int k_accepted, const SpecProbConfig& cfg) noexcept {
        ++rounds;
        drafted += std::max(0, k_drafted);
        accepted += std::max(0, k_accepted);
        if (!tripped && cfg.accept_gate > 0.0f && rounds >= cfg.gate_min_rounds && drafted > 0) {
            const float rate = static_cast<float>(accepted) / static_cast<float>(drafted);
            if (rate < cfg.accept_gate) tripped = true;
        }
    }

    float accept_rate() const noexcept {
        return drafted > 0 ? static_cast<float>(accepted) / static_cast<float>(drafted) : 0.0f;
    }
};

// Sample a draft token d ~ q_T from MTP logits (full vocab or FR-Spec subset)
// and populate full-vocab dense distribution out_q[full_vocab] for exact rejection sampling.
template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q) {
    out_q.assign(static_cast<size_t>(full_vocab), 0.0f);
    if (!draft_logits || draft_rows <= 0 || full_vocab <= 0) return 0;

    SamplerConfig dcfg;
    dcfg.temperature = std::max(draft_temp, 1e-4f);
    dcfg.top_k = std::min(draft_rows, 256);
    dcfg.top_p = 1.0f;
    dcfg.min_p = 0.0f;
    dcfg.repeat_penalty = 1.0f;
    dcfg.dry_multiplier = 0.0f;

    std::vector<float> logits_vec(draft_logits, draft_logits + draft_rows);
    static const std::vector<int32_t> kEmptyHist{};
    const auto cands = LosslessSampler::compute_candidates(logits_vec, kEmptyHist, dcfg);
    if (cands.empty()) return 0;

    for (const auto& c : cands) {
        const int32_t full_id = frspec_ids ? frspec_ids[c.id] : c.id;
        if (full_id >= 0 && full_id < full_vocab) {
            out_q[static_cast<size_t>(full_id)] = c.prob;
        }
    }
    const int32_t local_tok = LosslessSampler::sample_from_candidates(cands, rng);
    if (frspec_ids && local_tok >= 0 && local_tok < draft_rows) {
        return frspec_ids[local_tok];
    }
    return local_tok;
}

// Exact Leviathan/Chen probabilistic verification on flat target_logits[N * full_vocab]
// where N = K + 1 (K draft tokens + 1 bonus position).
template <typename Rng>
inline SpeculativeResult verify_spec_prob_round(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    const float* target_logits_flat,
    int full_vocab,
    const std::vector<int32_t>& base_history,
    const SamplerConfig& target_cfg,
    Rng& rng) {
    const int N = K + 1;
    std::vector<int32_t> drafts(draft_ids, draft_ids + K);
    std::vector<std::vector<float>> target_probs(static_cast<size_t>(N));
    std::vector<int32_t> running_history = base_history;
    running_history.reserve(base_history.size() + static_cast<size_t>(K));

    std::vector<float> row_buf(static_cast<size_t>(full_vocab));
    for (int i = 0; i < N; ++i) {
        const float* row = target_logits_flat + static_cast<size_t>(i) * static_cast<size_t>(full_vocab);
        std::copy(row, row + full_vocab, row_buf.begin());
        target_probs[static_cast<size_t>(i)] =
            LosslessSampler::compute_dense_probs(row_buf, running_history, target_cfg);
        if (i < K) running_history.push_back(draft_ids[i]);
    }

    return LosslessSampler::speculative_verify_probs(drafts, draft_q_rows, target_probs, rng);
}

}  // namespace mix
}  // namespace strata
