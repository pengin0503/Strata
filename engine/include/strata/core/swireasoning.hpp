// include/strata/core/swireasoning.hpp
// Training-free SwiReasoning Entropy-Triggered Latent-Thought Switcher (arXiv:2510.05069v3, v7.0 Axis 2 / Wave 11).
// Switches to probability-weighted soft embeddings when token entropy H_t exceeds adaptive threshold H_bar,
// and returns to explicit discrete tokens as soon as confidence recovers (LeetCode Hard +18.18 pp, 2.17x faster).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::core {

struct SwiReasoningState {
    bool enabled = false;
    bool in_latent_mode = false;
    float entropy_ema = 0.0f;
    float ema_decay = 0.90f;
    float enter_ratio = 1.25f;   // enter latent mode when H_t > enter_ratio * H_ema (or fixed threshold)
    float exit_ratio = 0.85f;    // return to explicit mode when H_t < exit_ratio * H_ema
    float fixed_threshold = 0.0f;
    int latent_steps = 0;
    int max_latent_steps = 16;   // safety cap to prevent unbounded latent drift
};

/// Compute exact Shannon entropy H = -sum p_i log(p_i) over a normalized probability slice (e.g. top-K).
inline float shannon_entropy_f32(const float* probs, size_t n) noexcept {
    float h = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float p = probs[i];
        if (p > 1e-12f) h -= p * std::log(p);
    }
    return h;
}

/// Update SwiReasoning state machine for step entropy `h_t`; returns true if this step uses soft embedding.
inline bool swireasoning_step(SwiReasoningState& st, float h_t) noexcept {
    if (!st.enabled) return false;
    if (st.entropy_ema <= 0.0f) st.entropy_ema = h_t;
    const float thresh_enter = (st.fixed_threshold > 0.0f) ? st.fixed_threshold : (st.entropy_ema * st.enter_ratio);
    const float thresh_exit = (st.fixed_threshold > 0.0f) ? (st.fixed_threshold * 0.75f) : (st.entropy_ema * st.exit_ratio);

    if (!st.in_latent_mode) {
        if (h_t > thresh_enter) {
            st.in_latent_mode = true;
            st.latent_steps = 1;
        }
    } else {
        if (h_t < thresh_exit || st.latent_steps >= st.max_latent_steps) {
            st.in_latent_mode = false;
            st.latent_steps = 0;
        } else {
            ++st.latent_steps;
        }
    }
    st.entropy_ema = st.ema_decay * st.entropy_ema + (1.0f - st.ema_decay) * h_t;
    return st.in_latent_mode;
}

/// Compute probability-weighted soft embedding e_tilde = sum_{i < k} probs[i] * emb_rows[i] (normalized).
inline void swireasoning_mix_embedding_f32(const float* const* emb_rows, const float* probs, size_t k,
                                           size_t dim, float* out_emb) noexcept {
    for (size_t d = 0; d < dim; ++d) out_emb[d] = 0.0f;
    float psum = 0.0f;
    for (size_t i = 0; i < k; ++i) psum += probs[i];
    if (psum <= 1e-12f) return;
    const float inv_p = 1.0f / psum;
    for (size_t i = 0; i < k; ++i) {
        const float w = probs[i] * inv_p;
        const float* row = emb_rows[i];
        for (size_t d = 0; d < dim; ++d) out_emb[d] += w * row[d];
    }
}

}  // namespace strata::core
