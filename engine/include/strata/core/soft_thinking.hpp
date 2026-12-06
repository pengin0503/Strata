// engine/include/strata/core/soft_thinking.hpp
// PR #15 Package G2: Soft Thinking — Continuous Concept Space Reasoning inside <think>
// Reference: Zhang et al., "Soft Thinking: Unlocking the Reasoning Potential of LLMs
// in Continuous Concept Space" (arXiv:2505.15778).
//
// Design invariants:
//  - Strictly opt-in via STRATA_SOFT_THINKING=1 (default OFF -> bit-exact ΔKLD=0).
//  - Zero per-token heap allocation (fixed/preallocated top-K scratch buffer).
//  - Tracks <think> / </think> boundaries by token ID and exposes
//    should_bypass_spec_decode() so SAM/MTP speculative decoding suspends ONLY
//    inside active soft-thinking steps and resumes immediately upon </think>.
//  - Cold-Stop entropy guard snaps to SoftStepMode::Discrete when distribution
//    entropy drops below STRATA_SOFT_THINKING_COLD_STOP_ENTROPY (default 0.15 nats)
//    or when p_top1 >= 1 - eps, preventing OOD concept drift.
//  - SIMD-friendly contiguous inner loops for FP32, FP16, and BF16 embedding tables.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata::core {

enum class SoftStepMode : uint8_t {
    Discrete = 0,
    Soft = 1,
};

enum class EmbedDType : uint8_t {
    FP32 = 0,
    FP16 = 1,
    BF16 = 2,
};

struct SoftThinkingConfig {
    bool enabled = false;                 // STRATA_SOFT_THINKING=1 (default OFF)
    size_t top_k = 8;                     // STRATA_SOFT_THINKING_TOPK (default 8)
    float min_p = 0.05f;                  // STRATA_SOFT_THINKING_MIN_P (default 0.05)
    float cold_stop_entropy = 0.15f;      // STRATA_SOFT_THINKING_COLD_STOP_ENTROPY (default 0.15 nats)
    size_t max_steps = 0;                 // STRATA_SOFT_THINKING_MAX_STEPS (default 0 = unlimited)
    float one_hot_eps = 1e-6f;            // Snap to discrete when p_top1 >= 1 - one_hot_eps
    int32_t think_start_token_id = -1;    // Token ID for <think>
    int32_t think_end_token_id = -1;      // Token ID for </think>
};

struct SoftStepResult {
    SoftStepMode mode = SoftStepMode::Discrete;
    int32_t token_id = -1;                // Exact discrete token ID (or top-1 token when Soft)
    float entropy = 0.0f;                 // Shannon entropy in nats (0 when bypassed)
    float top1_prob = 1.0f;               // Top-1 probability after normalization
    size_t active_k = 1;                  // Number of concept tokens mixed (1 when Discrete)
    bool cold_stop_triggered = false;     // True if snapped to Discrete by entropy/one-hot guard
};

struct SoftThinkingStats {
    uint64_t total_steps = 0;
    uint64_t soft_steps = 0;
    uint64_t discrete_steps = 0;
    uint64_t cold_stop_snaps = 0;
    uint64_t max_steps_snaps = 0;
};

namespace detail {

inline bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0) {
        return true;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return default_val;
}

inline size_t parse_env_size(const char* name, size_t default_val, size_t min_val, size_t max_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    unsigned long long parsed = std::strtoull(v, &end, 10);
    if (end == v || *end != '\0') return default_val;
    if (parsed < min_val) return min_val;
    if (parsed > max_val) return max_val;
    return static_cast<size_t>(parsed);
}

inline float parse_env_float(const char* name, float default_val, float min_val, float max_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    char* end = nullptr;
    float parsed = std::strtof(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(parsed)) return default_val;
    if (parsed < min_val) return min_val;
    if (parsed > max_val) return max_val;
    return parsed;
}

/// Exact IEEE-754 binary16 (FP16) to binary32 (FP32) conversion.
inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // Subnormal FP16 -> normalized FP32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        // Inf or NaN
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        // Normal FP16
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// Exact BFloat16 (BF16) to binary32 (FP32) conversion.
inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

/// Exact IEEE-754 FP32 to FP16 conversion (round-to-nearest-even), useful for tests/tools.
inline uint16_t f32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 128) {
        // Inf / NaN
        if (mant == 0) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7C00u | static_cast<uint16_t>(mant >> 13) | 1u);
    }
    if (exp > 15) {
        // Overflow -> Inf
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp >= -14) {
        // Normal half
        const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
        const uint32_t h_mant = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t res = h_exp | h_mant;
        if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    if (exp >= -24) {
        // Subnormal half
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
        const uint32_t h_mant = full_mant >> shift;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t rem = full_mant & ((1u << shift) - 1u);
        uint32_t res = h_mant;
        if (rem > half_bit || (rem == half_bit && (h_mant & 1u))) {
            ++res;
        }
        return static_cast<uint16_t>(sign | res);
    }
    return sign;  // Underflow to signed zero
}

/// Exact FP32 to BF16 conversion (round-to-nearest-even).
inline uint16_t f32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        // NaN: quieten
        return static_cast<uint16_t>((bits >> 16) | 0x0040u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

}  // namespace detail

/// Load SoftThinkingConfig strictly from environment variables.
/// STRATA_SOFT_THINKING defaults to OFF (false) for bit-exact ΔKLD=0 passthrough.
inline SoftThinkingConfig load_soft_thinking_config_from_env() noexcept {
    SoftThinkingConfig cfg;
    cfg.enabled = detail::parse_env_bool("STRATA_SOFT_THINKING", false);
    cfg.top_k = detail::parse_env_size("STRATA_SOFT_THINKING_TOPK", 8, 1, 256);
    cfg.min_p = detail::parse_env_float("STRATA_SOFT_THINKING_MIN_P", 0.05f, 0.0f, 1.0f);
    cfg.cold_stop_entropy = detail::parse_env_float("STRATA_SOFT_THINKING_COLD_STOP_ENTROPY", 0.15f, 0.0f, 20.0f);
    cfg.max_steps = detail::parse_env_size("STRATA_SOFT_THINKING_MAX_STEPS", 0, 0, 1000000);
    return cfg;
}

class SoftThinkingEngine {
public:
    struct Candidate {
        int32_t token_id = -1;
        float value = 0.0f;  // logit or probability
    };

    SoftThinkingEngine() {
        configure(load_soft_thinking_config_from_env());
    }

    explicit SoftThinkingEngine(const SoftThinkingConfig& cfg) {
        configure(cfg);
    }

    /// Reconfigure engine and preallocate top-K scratch buffer (only allocation point).
    void configure(const SoftThinkingConfig& cfg) {
        cfg_ = cfg;
        if (cfg_.top_k == 0) cfg_.top_k = 1;
        scratch_.resize(cfg_.top_k);
        reset_sequence();
    }

    void set_think_tokens(int32_t think_start_id, int32_t think_end_id) noexcept {
        cfg_.think_start_token_id = think_start_id;
        cfg_.think_end_token_id = think_end_id;
    }

    void reset_sequence() noexcept {
        in_think_ = false;
        soft_steps_in_block_ = 0;
        stats_ = SoftThinkingStats{};
    }

    const SoftThinkingConfig& config() const noexcept { return cfg_; }
    const SoftThinkingStats& stats() const noexcept { return stats_; }
    bool enabled() const noexcept { return cfg_.enabled; }
    bool in_think_block() const noexcept { return in_think_; }
    size_t soft_steps_in_block() const noexcept { return soft_steps_in_block_; }

    /// Update <think> / </think> boundary state upon observing an emitted or prompt token.
    void observe_token(int32_t token_id) noexcept {
        if (token_id < 0) return;
        if (cfg_.think_start_token_id >= 0 && token_id == cfg_.think_start_token_id) {
            in_think_ = true;
            soft_steps_in_block_ = 0;
        } else if (cfg_.think_end_token_id >= 0 && token_id == cfg_.think_end_token_id) {
            in_think_ = false;
        }
    }

    /// Returns true ONLY when Soft Thinking is enabled, currently inside <think>,
    /// and within max_steps. SAM/MTP speculative decoding uses this hook to cleanly
    /// suspend during continuous concept steps and resume immediately upon </think>.
    bool should_bypass_spec_decode() const noexcept {
        if (!cfg_.enabled || !in_think_) return false;
        if (cfg_.max_steps > 0 && soft_steps_in_block_ >= cfg_.max_steps) return false;
        return true;
    }

    /// Compute probability-weighted continuous concept embedding:
    ///   e_soft[d] = sum_{i=0}^{k-1} weights[i] * E[tokens[i], d]
    /// SIMD-friendly contiguous inner loop over n_embd for FP32, FP16, and BF16.
    static void mix_embeddings(const Candidate* cands, size_t k,
                               const void* emb_table, EmbedDType dtype,
                               size_t n_embd, float* out_emb) noexcept {
        if (k == 0 || n_embd == 0 || !emb_table || !out_emb) return;

        switch (dtype) {
            case EmbedDType::FP32: {
                const auto* table = static_cast<const float*>(emb_table);
                const float w0 = cands[0].value;
                const float* row0 = table + static_cast<size_t>(cands[0].token_id) * n_embd;
                for (size_t d = 0; d < n_embd; ++d) {
                    out_emb[d] = w0 * row0[d];
                }
                for (size_t i = 1; i < k; ++i) {
                    const float w = cands[i].value;
                    const float* row = table + static_cast<size_t>(cands[i].token_id) * n_embd;
                    for (size_t d = 0; d < n_embd; ++d) {
                        out_emb[d] += w * row[d];
                    }
                }
                break;
            }
            case EmbedDType::FP16: {
                const auto* table = static_cast<const uint16_t*>(emb_table);
                const float w0 = cands[0].value;
                const uint16_t* row0 = table + static_cast<size_t>(cands[0].token_id) * n_embd;
                for (size_t d = 0; d < n_embd; ++d) {
                    out_emb[d] = w0 * detail::fp16_to_f32(row0[d]);
                }
                for (size_t i = 1; i < k; ++i) {
                    const float w = cands[i].value;
                    const uint16_t* row = table + static_cast<size_t>(cands[i].token_id) * n_embd;
                    for (size_t d = 0; d < n_embd; ++d) {
                        out_emb[d] += w * detail::fp16_to_f32(row[d]);
                    }
                }
                break;
            }
            case EmbedDType::BF16: {
                const auto* table = static_cast<const uint16_t*>(emb_table);
                const float w0 = cands[0].value;
                const uint16_t* row0 = table + static_cast<size_t>(cands[0].token_id) * n_embd;
                for (size_t d = 0; d < n_embd; ++d) {
                    out_emb[d] = w0 * detail::bf16_to_f32(row0[d]);
                }
                for (size_t i = 1; i < k; ++i) {
                    const float w = cands[i].value;
                    const uint16_t* row = table + static_cast<size_t>(cands[i].token_id) * n_embd;
                    for (size_t d = 0; d < n_embd; ++d) {
                        out_emb[d] += w * detail::bf16_to_f32(row[d]);
                    }
                }
                break;
            }
        }
    }

    /// Execute one decoding step given pre-extracted top-K token IDs and probabilities.
    /// Zero heap allocations. When disabled, outside <think>, or gated by Cold Stop /
    /// one-hot / max_steps, returns SoftStepMode::Discrete with exact discrete token ID.
    SoftStepResult step_from_topk_probs(const int32_t* token_ids,
                                        const float* probs,
                                        size_t count,
                                        const void* emb_table,
                                        EmbedDType dtype,
                                        size_t n_embd,
                                        float* out_emb,
                                        int32_t sampled_token = -1) noexcept {
        ++stats_.total_steps;
        SoftStepResult res;

        // Fast-path passthrough: disabled or outside <think> -> zero overhead, ΔKLD=0.
        if (!cfg_.enabled || !in_think_) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token
                                                : ((count > 0 && token_ids) ? token_ids[0] : -1);
            return res;
        }

        if (cfg_.max_steps > 0 && soft_steps_in_block_ >= cfg_.max_steps) {
            ++stats_.discrete_steps;
            ++stats_.max_steps_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token
                                                : ((count > 0 && token_ids) ? token_ids[0] : -1);
            return res;
        }

        if (!token_ids || !probs || count == 0) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = sampled_token;
            return res;
        }

        // Fill preallocated scratch with up to cfg_.top_k highest-probability entries.
        const size_t cap = scratch_.size();
        size_t n = 0;
        if (count <= cap) {
            for (size_t i = 0; i < count; ++i) {
                if (probs[i] > 0.0f && token_ids[i] >= 0) {
                    scratch_[n++] = Candidate{token_ids[i], probs[i]};
                }
            }
        } else {
            // Maintain descending top-K in-place without heap allocation.
            for (size_t i = 0; i < count; ++i) {
                const float p = probs[i];
                const int32_t tid = token_ids[i];
                if (p <= 0.0f || tid < 0) continue;
                if (n < cap) {
                    size_t pos = n++;
                    while (pos > 0 && scratch_[pos - 1].value < p) {
                        scratch_[pos] = scratch_[pos - 1];
                        --pos;
                    }
                    scratch_[pos] = Candidate{tid, p};
                } else if (p > scratch_[cap - 1].value) {
                    size_t pos = cap - 1;
                    while (pos > 0 && scratch_[pos - 1].value < p) {
                        scratch_[pos] = scratch_[pos - 1];
                        --pos;
                    }
                    scratch_[pos] = Candidate{tid, p};
                }
            }
        }

        if (n == 0) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = sampled_token;
            return res;
        }

        // Insertion sort descending by probability (n <= top_k, typically 8).
        for (size_t i = 1; i < n; ++i) {
            const Candidate key = scratch_[i];
            size_t j = i;
            while (j > 0 && scratch_[j - 1].value < key.value) {
                scratch_[j] = scratch_[j - 1];
                --j;
            }
            scratch_[j] = key;
        }

        return finalize_from_sorted_probs(n, emb_table, dtype, n_embd, out_emb, sampled_token);
    }

    /// Execute one decoding step directly from full-vocabulary logits.
    /// Zero heap allocations. Returns SoftStepMode::Discrete immediately with O(1)
    /// overhead when disabled or outside <think> (provided sampled_token >= 0).
    SoftStepResult step_from_logits(const float* logits,
                                    size_t vocab_size,
                                    float temperature,
                                    const void* emb_table,
                                    EmbedDType dtype,
                                    size_t n_embd,
                                    float* out_emb,
                                    int32_t sampled_token = -1) noexcept {
        ++stats_.total_steps;
        SoftStepResult res;

        // Fast-path passthrough: disabled or outside <think>.
        if (!cfg_.enabled || !in_think_) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : argmax_logit(logits, vocab_size);
            return res;
        }

        if (cfg_.max_steps > 0 && soft_steps_in_block_ >= cfg_.max_steps) {
            ++stats_.discrete_steps;
            ++stats_.max_steps_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : argmax_logit(logits, vocab_size);
            return res;
        }

        if (!logits || vocab_size == 0) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = sampled_token;
            return res;
        }

        // Extract top-K logits into preallocated scratch_ in descending order.
        const size_t cap = scratch_.size();
        size_t n = 0;
        for (size_t i = 0; i < vocab_size; ++i) {
            const float l = logits[i];
            if (n < cap) {
                size_t pos = n++;
                while (pos > 0 && scratch_[pos - 1].value < l) {
                    scratch_[pos] = scratch_[pos - 1];
                    --pos;
                }
                scratch_[pos] = Candidate{static_cast<int32_t>(i), l};
            } else if (l > scratch_[cap - 1].value) {
                size_t pos = cap - 1;
                while (pos > 0 && scratch_[pos - 1].value < l) {
                    scratch_[pos] = scratch_[pos - 1];
                    --pos;
                }
                scratch_[pos] = Candidate{static_cast<int32_t>(i), l};
            }
        }

        const float inv_temp = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
        const float max_l = scratch_[0].value;
        float sum_exp = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            const float e = std::exp((scratch_[i].value - max_l) * inv_temp);
            scratch_[i].value = e;
            sum_exp += e;
        }
        if (sum_exp <= 0.0f || !std::isfinite(sum_exp)) {
            ++stats_.discrete_steps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : scratch_[0].token_id;
            return res;
        }
        const float inv_sum = 1.0f / sum_exp;
        for (size_t i = 0; i < n; ++i) {
            scratch_[i].value *= inv_sum;
        }

        return finalize_from_sorted_probs(n, emb_table, dtype, n_embd, out_emb, sampled_token);
    }

private:
    static int32_t argmax_logit(const float* logits, size_t vocab_size) noexcept {
        if (!logits || vocab_size == 0) return -1;
        size_t best = 0;
        float best_val = logits[0];
        for (size_t i = 1; i < vocab_size; ++i) {
            if (logits[i] > best_val) {
                best_val = logits[i];
                best = i;
            }
        }
        return static_cast<int32_t>(best);
    }

    SoftStepResult finalize_from_sorted_probs(size_t n,
                                              const void* emb_table,
                                              EmbedDType dtype,
                                              size_t n_embd,
                                              float* out_emb,
                                              int32_t sampled_token) noexcept {
        SoftStepResult res;
        const int32_t top1_id = scratch_[0].token_id;
        const float p_max = scratch_[0].value;

        // Apply min_p filter relative to top-1 probability: keep p_i >= min_p * p_max.
        const float p_thresh = cfg_.min_p * p_max;
        size_t kept = 1;
        float p_sum = p_max;
        for (size_t i = 1; i < n; ++i) {
            if (scratch_[i].value >= p_thresh) {
                p_sum += scratch_[i].value;
                ++kept;
            } else {
                break;  // sorted descending
            }
        }

        // Normalize kept probabilities and compute Shannon entropy H = -sum p_i * ln(p_i).
        const float inv_sum = (p_sum > 0.0f) ? (1.0f / p_sum) : 1.0f;
        float entropy = 0.0f;
        for (size_t i = 0; i < kept; ++i) {
            const float p = scratch_[i].value * inv_sum;
            scratch_[i].value = p;
            if (p > 1e-12f) {
                entropy -= p * std::log(p);
            }
        }

        const float p_top1 = scratch_[0].value;
        res.entropy = entropy;
        res.top1_prob = p_top1;

        // Cold-Stop entropy guard & one-hot guard -> snap cleanly to Discrete.
        if (kept <= 1 || p_top1 >= (1.0f - cfg_.one_hot_eps) || entropy < cfg_.cold_stop_entropy) {
            ++stats_.discrete_steps;
            ++stats_.cold_stop_snaps;
            res.mode = SoftStepMode::Discrete;
            res.token_id = (sampled_token >= 0) ? sampled_token : top1_id;
            res.active_k = 1;
            res.cold_stop_triggered = true;
            return res;
        }

        // Active Soft Thinking step: compute continuous concept embedding e_soft.
        mix_embeddings(scratch_.data(), kept, emb_table, dtype, n_embd, out_emb);

        ++soft_steps_in_block_;
        ++stats_.soft_steps;
        res.mode = SoftStepMode::Soft;
        res.token_id = top1_id;
        res.active_k = kept;
        res.cold_stop_triggered = false;
        return res;
    }

    SoftThinkingConfig cfg_{};
    std::vector<Candidate> scratch_{};
    bool in_think_ = false;
    size_t soft_steps_in_block_ = 0;
    SoftThinkingStats stats_{};
};

}  // namespace strata::core
