// engine/include/strata/core/frontier_sampler.hpp
// PR #15 Package G3: Frontier Zero-VRAM Sampler Pack (EES + EDT + CCD/EAACD)
// Header-only C++17, zero external dependencies, zero VRAM, low-allocation CPU host-side.
//
// Strictly opt-in (all default OFF -> bit-exact 0-op passthrough, delta-KLD = 0):
//   1. EES (Entropy Equilibrium Sampling, EMNLP 2026):
//        STRATA_SAMPLER_EES=1          (default: off)
//        STRATA_SAMPLER_EES_TOP_M=256  (default: 256; O(V) L1-resident min-heap partial selection)
//      Computes normalized prefix entropy H_bar_k = H_k / ln(k) vs cumulative probability mass P_k
//      on the sorted top-M prefix and finds the first-crossing cutoff k* where P_k > H_bar_k,
//      retaining the preceding prefix [0, k*) (minimum 1 token). Parameter-free across temperatures.
//
//   2. EDT (Entropy-Based Dynamic Temperature, arXiv:2403.14541):
//        STRATA_SAMPLER_EDT=1          (default: off)
//        STRATA_SAMPLER_EDT_T0=0.6     (default: 0.6)
//        STRATA_SAMPLER_EDT_N=0.8      (default: 0.8, 0 < N < 1)
//        STRATA_SAMPLER_EDT_THETA=1.0  (default: 1.0)
//        STRATA_SAMPLER_EDT_T_MIN=0.05 (default: 0.05)
//        STRATA_SAMPLER_EDT_T_MAX=2.0  (default: 2.0)
//      Dynamically scales temperature based on Shannon entropy H:
//        T_eff = clamp(T0 * pow(N, theta / max(H, 1e-4)), t_min, t_max)
//
//   3. CCD / EAACD (Confidence-Driven / MoE Expert-Aware Contrastive Decoding,
//                   arXiv:2602.18232 & arXiv:2607.20426):
//        STRATA_SAMPLER_CCD=1             (default: off)
//        STRATA_SAMPLER_CCD_ALPHA=0.3     (default: 0.3)
//        STRATA_SAMPLER_CCD_CONF_THRESH=0.70 (default: 0.70)
//        STRATA_SAMPLER_CCD_BETA=0.1      (default: 0.1, plausibility mask)
//      Checks top-1 softmax probability p_top1; if p_top1 >= conf_thresh, returns immediately with
//      zero contrastive work (bit-exact passthrough). Otherwise applies plausibility-masked
//      contrastive adjustment:
//        l'[i] = (1 + alpha) * l_upper[i] - alpha * l_lower[i]  if p_upper[i] >= beta * p_top1
//        l'[i] = -inf                                           otherwise
//
// Strictly no `ink_*` modifications.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

// -----------------------------------------------------------------------------
// Default constants
// -----------------------------------------------------------------------------
constexpr size_t kDefaultEesTopM = 256;
constexpr size_t kMaxEesTopM = 16384;

constexpr float kDefaultEdtT0 = 0.6f;
constexpr float kDefaultEdtN = 0.8f;
constexpr float kDefaultEdtTheta = 1.0f;
constexpr float kDefaultEdtTMin = 0.05f;
constexpr float kDefaultEdtTMax = 2.0f;
constexpr double kEdtEntropyFloor = 1e-4;

constexpr float kDefaultCcdAlpha = 0.3f;
constexpr float kDefaultCcdConfThresh = 0.70f;
constexpr float kDefaultCcdBeta = 0.1f;

// -----------------------------------------------------------------------------
// Configuration & env parsing (strictly opt-in, all default OFF)
// -----------------------------------------------------------------------------
struct FrontierSamplerConfig {
    // (1) EES
    bool ees_enabled = false;
    size_t ees_top_m = kDefaultEesTopM;

    // (2) EDT
    bool edt_enabled = false;
    float edt_t0 = kDefaultEdtT0;
    float edt_n = kDefaultEdtN;
    float edt_theta = kDefaultEdtTheta;
    float edt_t_min = kDefaultEdtTMin;
    float edt_t_max = kDefaultEdtTMax;

    // (3) CCD / EAACD
    bool ccd_enabled = false;
    float ccd_alpha = kDefaultCcdAlpha;
    float ccd_conf_thresh = kDefaultCcdConfThresh;
    float ccd_beta = kDefaultCcdBeta;

    bool any_enabled() const noexcept {
        return ees_enabled || edt_enabled || ccd_enabled;
    }
};

namespace detail {

inline bool parse_env_flag_1(const char* env_name, const char* override_val = nullptr) noexcept {
    const char* env = (override_val != nullptr) ? override_val : std::getenv(env_name);
    return env != nullptr && std::strcmp(env, "1") == 0;
}

inline float parse_env_float(const char* env_name,
                             float default_val,
                             float min_val,
                             float max_val,
                             const char* override_val = nullptr) noexcept {
    const char* env = (override_val != nullptr) ? override_val : std::getenv(env_name);
    if (env == nullptr || *env == '\0') {
        return default_val;
    }
    char* end = nullptr;
    const float parsed = std::strtof(env, &end);
    if (end == env || !std::isfinite(parsed) ||
        (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end)))) {
        return default_val;
    }
    if (parsed < min_val || parsed > max_val) {
        return default_val;
    }
    return parsed;
}

inline size_t parse_env_size(const char* env_name,
                             size_t default_val,
                             size_t min_val,
                             size_t max_val,
                             const char* override_val = nullptr) noexcept {
    const char* env = (override_val != nullptr) ? override_val : std::getenv(env_name);
    if (env == nullptr || *env == '\0') {
        return default_val;
    }
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(env, &end, 10);
    if (end == env || (*end != '\0' && !std::isspace(static_cast<unsigned char>(*end)))) {
        return default_val;
    }
    if (parsed < min_val || parsed > max_val) {
        return default_val;
    }
    return static_cast<size_t>(parsed);
}

struct CandidateLogit {
    float logit;
    uint32_t id;
};

inline bool heap_better_candidate(const CandidateLogit& a, const CandidateLogit& b) noexcept {
    // True if `a` is strictly higher priority (larger logit, or tie-break by smaller id).
    return (a.logit > b.logit) || (a.logit == b.logit && a.id < b.id);
}

inline void sift_down_min_heap(CandidateLogit* heap, size_t n, size_t pos) noexcept {
    while (true) {
        const size_t left = (pos << 1) + 1;
        if (left >= n) break;
        const size_t right = left + 1;
        size_t worst = left;
        if (right < n && heap_better_candidate(heap[left], heap[right])) {
            worst = right;
        }
        if (heap_better_candidate(heap[pos], heap[worst])) {
            const CandidateLogit tmp = heap[pos];
            heap[pos] = heap[worst];
            heap[worst] = tmp;
            pos = worst;
        } else {
            break;
        }
    }
}

// O(V) partial selection of top-M logits using an L1-resident min-heap,
// followed by descending sort of the M selected entries.
// Returns the number of finite selected candidates (0 <= active_m <= m).
inline size_t select_top_m_descending(const float* logits,
                                      size_t vocab_size,
                                      size_t top_m,
                                      std::vector<CandidateLogit>& out) {
    if (logits == nullptr || vocab_size == 0 || top_m == 0) {
        out.clear();
        return 0;
    }
    const size_t m = std::min(vocab_size, top_m);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    out.resize(m);
    CandidateLogit* heap = out.data();

    for (size_t i = 0; i < m; ++i) {
        const float v = logits[i];
        heap[i] = {std::isnan(v) ? neg_inf : v, static_cast<uint32_t>(i)};
    }

    // Build min-heap in O(M)
    for (size_t i = m / 2; i > 0; --i) {
        sift_down_min_heap(heap, m, i - 1);
    }

    // Single linear scan over [m, vocab_size) in O(V)
    float min_val = heap[0].logit;
    for (size_t i = m; i < vocab_size; ++i) {
        const float v = logits[i];
        if (v > min_val) {
            heap[0] = {v, static_cast<uint32_t>(i)};
            sift_down_min_heap(heap, m, 0);
            min_val = heap[0].logit;
        }
    }

    // Sort top-M descending (deterministic tie-break by smaller id)
    std::sort(out.begin(), out.end(), [](const CandidateLogit& a, const CandidateLogit& b) {
        return heap_better_candidate(a, b);
    });

    // Count finite entries (discard -inf / NaN tail)
    size_t active_m = 0;
    while (active_m < m && std::isfinite(out[active_m].logit)) {
        ++active_m;
    }
    return active_m;
}

// Compute softmax probabilities (in double precision) and Shannon entropy H (nats)
// over the sorted finite top-M candidates. Returns top-1 probability p_top1.
inline double compute_top_m_probs_and_entropy(const CandidateLogit* sorted_top_m,
                                              size_t active_m,
                                              std::vector<double>& probs_out,
                                              double& entropy_out) {
    probs_out.resize(active_m);
    if (active_m == 0) {
        entropy_out = 0.0;
        return 0.0;
    }
    const double max_l = static_cast<double>(sorted_top_m[0].logit);
    double sum_exp = 0.0;
    for (size_t i = 0; i < active_m; ++i) {
        const double e = std::exp(static_cast<double>(sorted_top_m[i].logit) - max_l);
        probs_out[i] = e;
        sum_exp += e;
    }
    if (sum_exp <= 0.0 || !std::isfinite(sum_exp)) {
        entropy_out = 0.0;
        return 0.0;
    }
    const double inv_sum = 1.0 / sum_exp;
    double h = 0.0;
    for (size_t i = 0; i < active_m; ++i) {
        const double p = probs_out[i] * inv_sum;
        probs_out[i] = p;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    entropy_out = (h > 0.0) ? h : 0.0;
    return probs_out[0];
}

// EES first-crossing cutoff on sorted descending probabilities probs[0..active_m-1].
// Finds first k in [2, active_m] where P_k > H_bar_k = H_k / ln(k), and returns
// preceding prefix size k* = k - 1 (minimum 1). If no crossing, returns active_m.
inline size_t compute_ees_cutoff_from_probs(const double* probs, size_t active_m) noexcept {
    if (active_m <= 1) {
        return active_m;
    }
    constexpr double kCrossingEps = 1e-7;
    double p_cum = probs[0];
    double s_cum = (probs[0] > 0.0) ? (-probs[0] * std::log(probs[0])) : 0.0;

    for (size_t k = 2; k <= active_m; ++k) {
        const double p_i = probs[k - 1];
        p_cum += p_i;
        if (p_i > 0.0) {
            s_cum -= p_i * std::log(p_i);
        }
        // Renormalized prefix entropy: H_k = S_k / P_k + ln(P_k)
        double h_k = 0.0;
        if (p_cum > 0.0) {
            h_k = s_cum / p_cum + std::log(p_cum);
            if (h_k < 0.0) h_k = 0.0;
        }
        const double h_bar_k = h_k / std::log(static_cast<double>(k));
        if (p_cum > h_bar_k + kCrossingEps) {
            return k - 1;  // Preceding prefix [0, k-1), minimum 1 token
        }
    }
    return active_m;
}

}  // namespace detail

inline FrontierSamplerConfig frontier_sampler_config_from_env() noexcept {
    FrontierSamplerConfig cfg;
    cfg.ees_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_EES");
    cfg.ees_top_m = detail::parse_env_size("STRATA_SAMPLER_EES_TOP_M", kDefaultEesTopM, 2, kMaxEesTopM);

    cfg.edt_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_EDT");
    cfg.edt_t0 = detail::parse_env_float("STRATA_SAMPLER_EDT_T0", kDefaultEdtT0, 1e-3f, 10.0f);
    cfg.edt_n = detail::parse_env_float("STRATA_SAMPLER_EDT_N", kDefaultEdtN, 1e-4f, 0.9999f);
    cfg.edt_theta = detail::parse_env_float("STRATA_SAMPLER_EDT_THETA", kDefaultEdtTheta, 0.0f, 20.0f);
    cfg.edt_t_min = detail::parse_env_float("STRATA_SAMPLER_EDT_T_MIN", kDefaultEdtTMin, 1e-3f, 5.0f);
    cfg.edt_t_max = detail::parse_env_float("STRATA_SAMPLER_EDT_T_MAX", kDefaultEdtTMax, cfg.edt_t_min, 10.0f);

    cfg.ccd_enabled = detail::parse_env_flag_1("STRATA_SAMPLER_CCD");
    cfg.ccd_alpha = detail::parse_env_float("STRATA_SAMPLER_CCD_ALPHA", kDefaultCcdAlpha, 0.0f, 5.0f);
    cfg.ccd_conf_thresh = detail::parse_env_float("STRATA_SAMPLER_CCD_CONF_THRESH", kDefaultCcdConfThresh, 0.0f, 1.0f);
    cfg.ccd_beta = detail::parse_env_float("STRATA_SAMPLER_CCD_BETA", kDefaultCcdBeta, 0.0f, 1.0f);
    return cfg;
}

// -----------------------------------------------------------------------------
// Reusable scratch buffer (zero per-token heap allocations after warm-up)
// -----------------------------------------------------------------------------
struct FrontierSamplerScratch {
    std::vector<detail::CandidateLogit> top_m;
    std::vector<double> probs;

    void reserve(size_t m = kDefaultEesTopM) {
        top_m.reserve(m);
        probs.reserve(m);
    }
};

// -----------------------------------------------------------------------------
// Diagnostics / telemetry result
// -----------------------------------------------------------------------------
struct FrontierSamplerResult {
    bool passthrough = true;

    // CCD diagnostics
    bool ccd_applied = false;
    float ccd_top1_prob = 0.0f;
    size_t ccd_plausible_count = 0;

    // EDT diagnostics
    bool edt_applied = false;
    float edt_entropy = 0.0f;
    float edt_t_eff = 1.0f;

    // EES diagnostics
    bool ees_applied = false;
    size_t ees_k_star = 0;
    size_t ees_top_m_used = 0;
};

// -----------------------------------------------------------------------------
// Primitive 1: EES (Entropy Equilibrium Sampling, EMNLP 2026)
// -----------------------------------------------------------------------------
inline size_t apply_ees(float* logits,
                        size_t vocab_size,
                        size_t top_m,
                        FrontierSamplerScratch& scratch) {
    if (logits == nullptr || vocab_size == 0) {
        return 0;
    }
    const size_t effective_m = std::min(vocab_size, std::max<size_t>(top_m, 1));
    const size_t active_m = detail::select_top_m_descending(logits, vocab_size, effective_m, scratch.top_m);
    if (active_m <= 1) {
        if (active_m == 1 && vocab_size > 1) {
            const detail::CandidateLogit kept = scratch.top_m[0];
            std::fill_n(logits, vocab_size, -std::numeric_limits<float>::infinity());
            logits[kept.id] = kept.logit;
        }
        return active_m;
    }

    double entropy = 0.0;
    detail::compute_top_m_probs_and_entropy(scratch.top_m.data(), active_m, scratch.probs, entropy);
    const size_t k_star = detail::compute_ees_cutoff_from_probs(scratch.probs.data(), active_m);

    // Mask all tokens outside the retained prefix [0, k_star)
    if (k_star < vocab_size) {
        std::fill_n(logits, vocab_size, -std::numeric_limits<float>::infinity());
        for (size_t i = 0; i < k_star; ++i) {
            logits[scratch.top_m[i].id] = scratch.top_m[i].logit;
        }
    }
    return k_star;
}

// -----------------------------------------------------------------------------
// Primitive 2: EDT (Entropy-Based Dynamic Temperature, arXiv:2403.14541)
// -----------------------------------------------------------------------------
inline float compute_edt_temperature(double entropy,
                                     float t0 = kDefaultEdtT0,
                                     float n_base = kDefaultEdtN,
                                     float theta = kDefaultEdtTheta,
                                     float t_min = kDefaultEdtTMin,
                                     float t_max = kDefaultEdtTMax) noexcept {
    const double h_safe = (std::isfinite(entropy) && entropy > kEdtEntropyFloor)
                              ? entropy
                              : kEdtEntropyFloor;
    const double n_safe = std::clamp(static_cast<double>(n_base), 1e-6, 1.0 - 1e-6);
    const double raw = static_cast<double>(t0) * std::pow(n_safe, static_cast<double>(theta) / h_safe);
    const float lo = std::min(t_min, t_max);
    const float hi = std::max(t_min, t_max);
    if (!std::isfinite(raw)) {
        return lo;
    }
    return std::clamp(static_cast<float>(raw), lo, hi);
}

inline float apply_edt(float* logits,
                       size_t vocab_size,
                       const FrontierSamplerConfig& cfg,
                       FrontierSamplerScratch& scratch,
                       float* entropy_out = nullptr) {
    if (logits == nullptr || vocab_size == 0) {
        if (entropy_out) *entropy_out = 0.0f;
        return 1.0f;
    }
    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    const size_t active_m = detail::select_top_m_descending(logits, vocab_size, top_m, scratch.top_m);
    double entropy = 0.0;
    detail::compute_top_m_probs_and_entropy(scratch.top_m.data(), active_m, scratch.probs, entropy);
    if (entropy_out) {
        *entropy_out = static_cast<float>(entropy);
    }

    const float t_eff = compute_edt_temperature(
        entropy, cfg.edt_t0, cfg.edt_n, cfg.edt_theta, cfg.edt_t_min, cfg.edt_t_max);
    const float inv_t = 1.0f / t_eff;
    for (size_t i = 0; i < vocab_size; ++i) {
        if (std::isfinite(logits[i])) {
            logits[i] *= inv_t;
        }
    }
    return t_eff;
}

// -----------------------------------------------------------------------------
// Primitive 3: CCD / EAACD (Confidence-Driven / Expert-Aware Contrastive Decoding)
// -----------------------------------------------------------------------------
inline bool apply_ccd(float* upper_logits,
                      const float* lower_logits,
                      size_t vocab_size,
                      const FrontierSamplerConfig& cfg,
                      FrontierSamplerScratch& scratch,
                      float* top1_prob_out = nullptr,
                      size_t* plausible_count_out = nullptr) {
    if (plausible_count_out) *plausible_count_out = 0;
    if (top1_prob_out) *top1_prob_out = 0.0f;
    if (upper_logits == nullptr || lower_logits == nullptr || vocab_size == 0) {
        return false;
    }

    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    const size_t active_m = detail::select_top_m_descending(upper_logits, vocab_size, top_m, scratch.top_m);
    if (active_m == 0) {
        return false;
    }

    double entropy = 0.0;
    const double p_top1 = detail::compute_top_m_probs_and_entropy(
        scratch.top_m.data(), active_m, scratch.probs, entropy);
    if (top1_prob_out) {
        *top1_prob_out = static_cast<float>(p_top1);
    }

    // Confidence gate: confident token skips contrastive pass completely (bit-exact)
    if (p_top1 >= static_cast<double>(cfg.ccd_conf_thresh)) {
        return false;
    }

    // Plausibility threshold in logit space:
    //   p_upper[i] >= beta * p_top1  <=>  l_upper[i] >= max_logit + ln(beta)
    const float max_logit = scratch.top_m[0].logit;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float plaus_logit_thresh =
        (cfg.ccd_beta > 0.0f) ? (max_logit + std::log(cfg.ccd_beta)) : neg_inf;
    const float alpha = cfg.ccd_alpha;
    const float one_plus_alpha = 1.0f + alpha;

    size_t plausible_count = 0;
    for (size_t i = 0; i < vocab_size; ++i) {
        const float lu = upper_logits[i];
        if (lu >= plaus_logit_thresh) {
            const float ll = lower_logits[i];
            upper_logits[i] = one_plus_alpha * lu - alpha * (std::isfinite(ll) ? ll : lu);
            ++plausible_count;
        } else {
            upper_logits[i] = neg_inf;
        }
    }
    if (plausible_count_out) {
        *plausible_count_out = plausible_count;
    }
    return true;
}

// -----------------------------------------------------------------------------
// Composed Zero-VRAM Frontier Sampler Pipeline: CCD -> EDT -> EES
// -----------------------------------------------------------------------------
// Guarantees:
//   - All default OFF (!cfg.any_enabled()): immediate return, 0-op bit-exact passthrough (dKLD=0).
//   - When EES is enabled with EDT, fuses the temperature scaling into the top-M buffer to avoid
//     an extra full-V read/write pass over 248K logits.
inline FrontierSamplerResult apply_frontier_sampler(float* logits,
                                                    size_t vocab_size,
                                                    const FrontierSamplerConfig& cfg,
                                                    FrontierSamplerScratch& scratch,
                                                    const float* lower_logits = nullptr) {
    FrontierSamplerResult res;
    if (!cfg.any_enabled() || logits == nullptr || vocab_size == 0) {
        res.passthrough = true;
        return res;
    }
    res.passthrough = false;

    const size_t top_m = std::max<size_t>(cfg.ees_top_m, 2);
    bool top_m_valid = false;
    size_t active_m = 0;
    double cached_entropy = 0.0;
    double cached_p_top1 = 0.0;

    auto ensure_top_m_and_stats = [&]() {
        if (!top_m_valid) {
            active_m = detail::select_top_m_descending(logits, vocab_size, top_m, scratch.top_m);
            cached_p_top1 = detail::compute_top_m_probs_and_entropy(
                scratch.top_m.data(), active_m, scratch.probs, cached_entropy);
            top_m_valid = true;
        }
    };

    // Stage 1: CCD / EAACD (optional, confidence-gated)
    if (cfg.ccd_enabled && lower_logits != nullptr) {
        ensure_top_m_and_stats();
        res.ccd_top1_prob = static_cast<float>(cached_p_top1);
        if (active_m > 0 && cached_p_top1 < static_cast<double>(cfg.ccd_conf_thresh)) {
            const float max_logit = scratch.top_m[0].logit;
            const float neg_inf = -std::numeric_limits<float>::infinity();
            const float plaus_logit_thresh =
                (cfg.ccd_beta > 0.0f) ? (max_logit + std::log(cfg.ccd_beta)) : neg_inf;
            const float alpha = cfg.ccd_alpha;
            const float one_plus_alpha = 1.0f + alpha;

            size_t plausible_count = 0;
            for (size_t i = 0; i < vocab_size; ++i) {
                const float lu = logits[i];
                if (lu >= plaus_logit_thresh) {
                    const float ll = lower_logits[i];
                    logits[i] = one_plus_alpha * lu - alpha * (std::isfinite(ll) ? ll : lu);
                    ++plausible_count;
                } else {
                    logits[i] = neg_inf;
                }
            }
            res.ccd_applied = true;
            res.ccd_plausible_count = plausible_count;
            top_m_valid = false;  // Logits changed; refresh top-M if EDT or EES follows
        }
    }

    // Stage 2: EDT (optional, entropy-based dynamic temperature)
    if (cfg.edt_enabled) {
        ensure_top_m_and_stats();
        res.edt_entropy = static_cast<float>(cached_entropy);
        const float t_eff = compute_edt_temperature(
            cached_entropy, cfg.edt_t0, cfg.edt_n, cfg.edt_theta, cfg.edt_t_min, cfg.edt_t_max);
        res.edt_t_eff = t_eff;
        res.edt_applied = true;

        const float inv_t = 1.0f / t_eff;
        if (cfg.ees_enabled) {
            // Fused path: positive inv_t preserves top-M order, and non-top-M tokens will be
            // masked to -inf by EES anyway, so scale only the active_m candidates in-place.
            for (size_t i = 0; i < active_m; ++i) {
                scratch.top_m[i].logit *= inv_t;
            }
            cached_p_top1 = detail::compute_top_m_probs_and_entropy(
                scratch.top_m.data(), active_m, scratch.probs, cached_entropy);
        } else {
            for (size_t i = 0; i < vocab_size; ++i) {
                if (std::isfinite(logits[i])) {
                    logits[i] *= inv_t;
                }
            }
        }
    }

    // Stage 3: EES (optional, parameter-free first-crossing prefix cutoff)
    if (cfg.ees_enabled) {
        ensure_top_m_and_stats();
        res.ees_applied = true;
        res.ees_top_m_used = active_m;

        const size_t k_star = detail::compute_ees_cutoff_from_probs(scratch.probs.data(), active_m);
        res.ees_k_star = k_star;

        if (active_m > 0) {
            std::fill_n(logits, vocab_size, -std::numeric_limits<float>::infinity());
            for (size_t i = 0; i < k_star; ++i) {
                logits[scratch.top_m[i].id] = scratch.top_m[i].logit;
            }
        }
    }

    return res;
}

}  // namespace strata::core
