#pragma once

// Wave 18 (Muse #8 SPEC_PROB): Probabilistic speculative rejection sampling adapter
// for strata-mix. Bridges STRATA_SPEC_PROB / STRATA_SPEC_MIN_TEMP / STRATA_SPEC_PROB_DT /
// STRATA_SPEC_PROB_GATE onto LosslessSampler's exact Leviathan/Chen rejection verifier.
// Wave 19: Zero-allocation hot path using pointer-based compute_candidates, sparse-clear
// scratch buffers, and in-place history push/pop rollback.

#include "mix_lossless_sampler.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <stdexcept>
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

// Reusable scratch buffers for zero-allocation SPEC_PROB drafting & verification.
struct SpecProbScratch {
    std::vector<std::vector<float>> draft_q;
    std::vector<std::vector<int32_t>> draft_q_touched;
    std::vector<std::vector<float>> target_p;
    std::vector<std::vector<int32_t>> target_p_touched;
    int vocab = 0;

    void init(int full_vocab, int max_k = 4) {
        if (full_vocab <= 0 || max_k <= 0) return;
        vocab = full_vocab;
        draft_q.resize(static_cast<size_t>(max_k));
        draft_q_touched.resize(static_cast<size_t>(max_k));
        for (int i = 0; i < max_k; ++i) {
            draft_q[static_cast<size_t>(i)].assign(static_cast<size_t>(full_vocab), 0.0f);
            draft_q_touched[static_cast<size_t>(i)].clear();
            draft_q_touched[static_cast<size_t>(i)].reserve(256);
        }
        target_p.resize(static_cast<size_t>(max_k + 1));
        target_p_touched.resize(static_cast<size_t>(max_k + 1));
        for (int i = 0; i <= max_k; ++i) {
            target_p[static_cast<size_t>(i)].assign(static_cast<size_t>(full_vocab), 0.0f);
            target_p_touched[static_cast<size_t>(i)].clear();
            target_p_touched[static_cast<size_t>(i)].reserve(256);
        }
    }

    void ensure_target_rows(int n_rows, int full_vocab) {
        if (static_cast<int>(target_p.size()) < n_rows) {
            const size_t old_sz = target_p.size();
            target_p.resize(static_cast<size_t>(n_rows));
            target_p_touched.resize(static_cast<size_t>(n_rows));
            for (size_t i = old_sz; i < static_cast<size_t>(n_rows); ++i) {
                target_p[i].assign(static_cast<size_t>(full_vocab), 0.0f);
                target_p_touched[i].reserve(256);
            }
        }
        for (int i = 0; i < n_rows; ++i) {
            auto& row = target_p[static_cast<size_t>(i)];
            auto& touched = target_p_touched[static_cast<size_t>(i)];
            if (row.size() != static_cast<size_t>(full_vocab)) {
                row.assign(static_cast<size_t>(full_vocab), 0.0f);
                touched.clear();
            }
        }
        vocab = full_vocab;
    }
};

// Sample a draft token d ~ q_T from MTP logits (full vocab or FR-Spec subset)
// and populate full-vocab dense distribution out_q[full_vocab] for exact rejection sampling.
// Sparse-clears only previously touched indices when out_q is already sized to full_vocab.
template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q,
    std::vector<int32_t>& touched_ids) {
    if (full_vocab <= 0) {
        out_q.clear();
        touched_ids.clear();
        return 0;
    }
    if (out_q.size() != static_cast<size_t>(full_vocab)) {
        out_q.assign(static_cast<size_t>(full_vocab), 0.0f);
        touched_ids.clear();
    } else {
        for (int32_t id : touched_ids) {
            if (id >= 0 && id < full_vocab) {
                out_q[static_cast<size_t>(id)] = 0.0f;
            }
        }
        touched_ids.clear();
    }
    if (!draft_logits || draft_rows <= 0) return 0;

    SamplerConfig dcfg;
    dcfg.temperature = std::max(draft_temp, 1e-4f);
    dcfg.top_k = std::min(draft_rows, 256);
    dcfg.top_p = 1.0f;
    dcfg.min_p = 0.0f;
    dcfg.repeat_penalty = 1.0f;
    dcfg.dry_multiplier = 0.0f;

    static const std::vector<int32_t> kEmptyHist{};
    const auto cands = LosslessSampler::compute_candidates(
        draft_logits, static_cast<size_t>(draft_rows), kEmptyHist, dcfg);
    if (cands.empty()) return 0;

    for (const auto& c : cands) {
        const int32_t full_id = frspec_ids ? frspec_ids[c.id] : c.id;
        if (full_id >= 0 && full_id < full_vocab) {
            out_q[static_cast<size_t>(full_id)] = c.prob;
            touched_ids.push_back(full_id);
        }
    }
    const int32_t local_tok = LosslessSampler::sample_from_candidates(cands, rng);
    if (frspec_ids && local_tok >= 0 && local_tok < draft_rows) {
        return frspec_ids[local_tok];
    }
    return local_tok;
}

// Backward-compatible overload without explicit touched-index tracking.
template <typename Rng>
inline int32_t sample_spec_prob_draft(
    const float* draft_logits,
    int draft_rows,
    const int32_t* frspec_ids,
    int full_vocab,
    float draft_temp,
    Rng& rng,
    std::vector<float>& out_q) {
    out_q.assign(static_cast<size_t>(std::max(0, full_vocab)), 0.0f);
    if (!draft_logits || draft_rows <= 0 || full_vocab <= 0) return 0;

    SamplerConfig dcfg;
    dcfg.temperature = std::max(draft_temp, 1e-4f);
    dcfg.top_k = std::min(draft_rows, 256);
    dcfg.top_p = 1.0f;
    dcfg.min_p = 0.0f;
    dcfg.repeat_penalty = 1.0f;
    dcfg.dry_multiplier = 0.0f;

    static const std::vector<int32_t> kEmptyHist{};
    const auto cands = LosslessSampler::compute_candidates(
        draft_logits, static_cast<size_t>(draft_rows), kEmptyHist, dcfg);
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

namespace detail {

// Exact Leviathan/Chen rejection loop on pre-sized dense row tables (bit-for-bit identical
// to LosslessSampler::speculative_verify_probs without requiring draft_q.size() == K).
template <typename Rng>
inline SpeculativeResult verify_dense_rows_exact(
    const int32_t* draft_ids,
    int K,
    const std::vector<std::vector<float>>& draft_q_rows,
    const std::vector<std::vector<float>>& target_p_rows,
    Rng& rng) {
    const size_t ku = static_cast<size_t>(K);
    if (draft_q_rows.size() < ku) {
        throw std::invalid_argument("draft_probs.size() must be >= K");
    }
    if (target_p_rows.size() < ku + 1) {
        throw std::invalid_argument("target_probs.size() must be >= K + 1");
    }

    SpeculativeResult result;
    result.tokens.reserve(ku + 1);
    std::uniform_real_distribution<double> uni(0.0, 1.0);

    for (size_t i = 0; i < ku; ++i) {
        const int32_t x_i = draft_ids[i];
        const auto& q_i = draft_q_rows[i];
        const auto& p_i = target_p_rows[i];
        if (q_i.size() != p_i.size() || q_i.empty()) {
            throw std::invalid_argument("Mismatched or empty vocab size in speculative verification");
        }
        if (x_i < 0 || static_cast<size_t>(x_i) >= q_i.size()) {
            throw std::out_of_range("Draft token index out of range");
        }

        const float raw_px = p_i[static_cast<size_t>(x_i)];
        const float raw_qx = q_i[static_cast<size_t>(x_i)];
        const double px = (std::isfinite(raw_px) && raw_px > 0.0f) ? static_cast<double>(raw_px) : 0.0;
        const double qx = (std::isfinite(raw_qx) && raw_qx > 0.0f) ? static_cast<double>(raw_qx) : 0.0;

        double accept_prob = 0.0;
        if (qx <= 0.0) {
            accept_prob = (px > 0.0) ? 1.0 : 0.0;
        } else {
            accept_prob = std::min(1.0, px / qx);
        }

        const double u = uni(rng);
        if (u < accept_prob) {
            result.tokens.push_back(x_i);
            ++result.num_accepted;
        } else {
            const int32_t resampled = LosslessSampler::sample_residual(p_i, q_i, rng);
            result.tokens.push_back(resampled);
            result.all_accepted = false;
            result.rejected_index = static_cast<int>(i);
            return result;
        }
    }

    const int32_t bonus = LosslessSampler::sample_categorical(target_p_rows[ku], rng);
    result.tokens.push_back(bonus);
    result.all_accepted = true;
    result.rejected_index = -1;
    return result;
}

}  // namespace detail

// Zero-allocation exact Leviathan/Chen probabilistic verification using reusable SpecProbScratch
// and in-place push/pop rollback on mutable_history (no per-round history or dense-row allocs).
template <typename Rng>
inline SpeculativeResult verify_spec_prob_round(
    const int32_t* draft_ids,
    int K,
    SpecProbScratch& scratch,
    const float* target_logits_flat,
    int full_vocab,
    std::vector<int32_t>& mutable_history,
    const SamplerConfig& target_cfg,
    Rng& rng) {
    const int N = K + 1;
    scratch.ensure_target_rows(N, full_vocab);
    const size_t base_hist_len = mutable_history.size();
    mutable_history.reserve(base_hist_len + static_cast<size_t>(K));

    for (int i = 0; i < N; ++i) {
        auto& dense = scratch.target_p[static_cast<size_t>(i)];
        auto& touched = scratch.target_p_touched[static_cast<size_t>(i)];
        for (int32_t id : touched) {
            dense[static_cast<size_t>(id)] = 0.0f;
        }
        touched.clear();

        const float* row = target_logits_flat + static_cast<size_t>(i) * static_cast<size_t>(full_vocab);
        const auto cands = LosslessSampler::compute_candidates(
            row, static_cast<size_t>(full_vocab), mutable_history, target_cfg);
        for (const auto& c : cands) {
            dense[static_cast<size_t>(c.id)] = c.prob;
            touched.push_back(c.id);
        }
        if (i < K) mutable_history.push_back(draft_ids[i]);
    }
    mutable_history.resize(base_hist_len);

    return detail::verify_dense_rows_exact(draft_ids, K, scratch.draft_q, scratch.target_p, rng);
}

// Backward-compatible exact Leviathan/Chen probabilistic verification on flat target_logits[N * full_vocab]
// where N = K + 1 (K draft tokens + 1 bonus position). Uses thread_local scratch to avoid per-round allocs.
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
    thread_local SpecProbScratch tl_scratch;
    thread_local std::vector<int32_t> tl_history;
    tl_scratch.ensure_target_rows(N, full_vocab);
    tl_history.assign(base_history.begin(), base_history.end());
    tl_history.reserve(base_history.size() + static_cast<size_t>(K));

    for (int i = 0; i < N; ++i) {
        auto& dense = tl_scratch.target_p[static_cast<size_t>(i)];
        auto& touched = tl_scratch.target_p_touched[static_cast<size_t>(i)];
        for (int32_t id : touched) {
            dense[static_cast<size_t>(id)] = 0.0f;
        }
        touched.clear();

        const float* row = target_logits_flat + static_cast<size_t>(i) * static_cast<size_t>(full_vocab);
        const auto cands = LosslessSampler::compute_candidates(
            row, static_cast<size_t>(full_vocab), tl_history, target_cfg);
        for (const auto& c : cands) {
            dense[static_cast<size_t>(c.id)] = c.prob;
            touched.push_back(c.id);
        }
        if (i < K) tl_history.push_back(draft_ids[i]);
    }

    return detail::verify_dense_rows_exact(draft_ids, K, draft_q_rows, tl_scratch.target_p, rng);
}

}  // namespace mix
}  // namespace strata
