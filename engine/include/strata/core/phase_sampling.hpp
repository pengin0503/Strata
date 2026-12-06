#pragma once
// engine/include/strata/core/phase_sampling.hpp
//
// Phase F: Model-Format-Agnostic Phase-Aware Sampling (GGUF `strata.exe` + `.strata` `strata-q4-lite.exe`).
// Inspired by SmallTide's reasoning temperature schedule: raise temperature while inside `<think>...</think>`
// (e.g., 0.9) to prevent thinking loops and stagnation, then lower temperature after `</think>` (e.g., 0.6)
// for crisp, error-free final answers.
//
// Strictly opt-in (default OFF -> Delta-KLD = 0.0 when disabled).
// Header-only C++17, no device types, safe for both engines and CPU unit tests.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <vector>

namespace strata::core {

inline constexpr int32_t kQwen4ThinkStartId = 248068;  ///< `<think>` token ID in Qwen4-35B-A3B
inline constexpr int32_t kQwen4ThinkEndId   = 248069;  ///< `</think>` token ID in Qwen4-35B-A3B

namespace phase_sampling_detail {

inline bool parse_nonneg_float_strict(const char* s, float& out) noexcept {
    if (s == nullptr || s[0] == '\0') return false;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s) return false;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v) || v < 0.0) return false;
    out = static_cast<float>(v);
    return true;
}

inline bool env_is_enabled_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace phase_sampling_detail

/// Phase-aware sampling state machine shared by `strata.exe` and `strata-q4-lite.exe`.
struct PhaseSamplingState {
    bool enabled = false;                      ///< Strictly opt-in, default OFF (Delta-KLD = 0.0)
    bool in_think = false;                     ///< True while currently inside `<think>...</think>`
    int32_t think_start_id = kQwen4ThinkStartId;
    int32_t think_end_id   = kQwen4ThinkEndId;
    float think_temp  = -1.0f;                 ///< >= 0.0f when configured (e.g. 0.9f)
    float answer_temp = -1.0f;                 ///< >= 0.0f when configured (e.g. 0.6f)
    uint64_t transitions = 0;                  ///< Count of think <-> answer phase flips

    /// Read opt-in env defaults:
    ///   - STRATA_PHASE_AWARE_SAMPLING=1 enables with defaults (think=0.9, answer=0.6) unless overridden.
    ///   - Explicit STRATA_THINK_TEMP / STRATA_ANSWER_TEMP override temperatures (and enable only when
    ///     STRATA_PHASE_AWARE_SAMPLING=1 is also set, preventing accidental KLD drift on temp=0 runs).
    static PhaseSamplingState from_env() noexcept {
        PhaseSamplingState st;
        if (!phase_sampling_detail::env_is_enabled_one("STRATA_PHASE_AWARE_SAMPLING")) {
            return st;
        }
        st.enabled = true;
        st.think_temp = 0.9f;
        st.answer_temp = 0.6f;
        float parsed = -1.0f;
        if (phase_sampling_detail::parse_nonneg_float_strict(std::getenv("STRATA_THINK_TEMP"), parsed)) {
            st.think_temp = parsed;
        }
        if (phase_sampling_detail::parse_nonneg_float_strict(std::getenv("STRATA_ANSWER_TEMP"), parsed)) {
            st.answer_temp = parsed;
        }
        return st;
    }

    /// Construct from explicit CLI / per-request parameters (negative = unset).
    static PhaseSamplingState from_params(float req_think_temp,
                                          float req_answer_temp,
                                          float base_temp,
                                          int32_t start_id = kQwen4ThinkStartId,
                                          int32_t end_id = kQwen4ThinkEndId) noexcept {
        PhaseSamplingState st;
        st.think_start_id = start_id;
        st.think_end_id = end_id;
        const bool has_think = std::isfinite(req_think_temp) && req_think_temp >= 0.0f;
        const bool has_answer = std::isfinite(req_answer_temp) && req_answer_temp >= 0.0f;
        if (!has_think && !has_answer) return st;
        st.enabled = true;
        const float safe_base = (std::isfinite(base_temp) && base_temp >= 0.0f) ? base_temp : 0.0f;
        st.think_temp = has_think ? req_think_temp : safe_base;
        st.answer_temp = has_answer ? req_answer_temp : safe_base;
        return st;
    }

    /// Derive initial `in_think` from the LAST occurrence of `think_start_id` vs `think_end_id` in the prompt.
    /// Correctly handles multi-turn chat templates containing earlier `<think>...</think>` blocks and
    /// non-thinking prompts ending with `<think>\n\n</think>\n\n`.
    template <typename IntT>
    void init_from_prompt(const IntT* prompt_ids, std::size_t n) noexcept {
        in_think = false;
        transitions = 0;
        if (!prompt_ids || n == 0) return;
        for (std::size_t i = n; i-- > 0;) {
            const int64_t tok = static_cast<int64_t>(prompt_ids[i]);
            if (think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) {
                in_think = true;
                return;
            }
            if (think_end_id >= 0 && tok == static_cast<int64_t>(think_end_id)) {
                in_think = false;
                return;
            }
        }
    }

    template <typename IntT>
    void init_from_prompt(const std::vector<IntT>& prompt_ids) noexcept {
        init_from_prompt(prompt_ids.data(), prompt_ids.size());
    }

    /// Effective temperature for the current phase; returns `fallback_temp` unchanged when disabled.
    float effective_temp(float fallback_temp) const noexcept {
        if (!enabled) return fallback_temp;
        if (in_think) return think_temp >= 0.0f ? think_temp : fallback_temp;
        return answer_temp >= 0.0f ? answer_temp : fallback_temp;
    }

    /// True if either phase requires stochastic (non-greedy) sampling.
    bool may_sample_stochastic(float base_temp) const noexcept {
        if (base_temp > 0.0f) return true;
        if (!enabled) return false;
        return think_temp > 0.0f || answer_temp > 0.0f;
    }

    /// Advance phase state on a single emitted/accepted token; returns true iff phase flipped.
    bool observe_token(int64_t tok) noexcept {
        if (!enabled) return false;
        const bool prev = in_think;
        if (think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) {
            in_think = true;
        } else if (think_end_id >= 0 && tok == static_cast<int64_t>(think_end_id)) {
            in_think = false;
        }
        if (in_think != prev) {
            ++transitions;
            return true;
        }
        return false;
    }

    /// Exact speculative verify-window boundary: if a verify window emits a phase-flipping token at
    /// index `i < count`, clamp accepted count to `i + 1` so tokens after `</think>` are never sampled
    /// under the stale thinking temperature.
    template <typename IntT>
    int bound_accepted(int count, const IntT* outputs) const noexcept {
        if (!enabled || !outputs || count <= 0) return count;
        for (int i = 0; i < count; ++i) {
            const int64_t tok = static_cast<int64_t>(outputs[i]);
            if ((!in_think && think_start_id >= 0 && tok == static_cast<int64_t>(think_start_id)) ||
                ( in_think && think_end_id   >= 0 && tok == static_cast<int64_t>(think_end_id))) {
                return i + 1;
            }
        }
        return count;
    }
};

/// Lightweight sliding-window N-gram loop detector for reasoning/thinking trace telemetry.
struct ThinkingLoopDetector {
    std::size_t ngram_len = 12;
    std::size_t repeat_threshold = 4;
    std::size_t window_tokens = 512;
    std::deque<int32_t> recent;
    bool loop_detected = false;

    void reset() noexcept {
        recent.clear();
        loop_detected = false;
    }

    /// Push one generated token; returns true once an `ngram_len`-token cycle repeats >= `repeat_threshold` times
    /// within the last `window_tokens` tokens.
    bool push(int32_t tok) {
        recent.push_back(tok);
        if (recent.size() > window_tokens) recent.pop_front();
        if (loop_detected || ngram_len == 0 || recent.size() < ngram_len * repeat_threshold) {
            return loop_detected;
        }
        const std::size_t n = recent.size();
        const std::size_t tail = n - ngram_len;
        std::size_t hits = 1;
        for (std::size_t i = 0; i + ngram_len <= tail; ++i) {
            bool match = true;
            for (std::size_t k = 0; k < ngram_len; ++k) {
                if (recent[i + k] != recent[tail + k]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                ++hits;
                if (hits >= repeat_threshold) {
                    loop_detected = true;
                    return true;
                }
            }
        }
        return false;
    }
};

}  // namespace strata::core
