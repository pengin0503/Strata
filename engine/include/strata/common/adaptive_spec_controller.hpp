// include/strata/common/adaptive_spec_controller.hpp
//
// Pure C++17 header-only unified speculative decoding controller across:
//   - Qwen4 MTP
//   - Gemma4 4L G-MTP
//   - MiniCPM5 5L DSpark
//
// Features:
//   1. Opt-in default-OFF environment guards:
//      - STRATA_RX7800XT_ADAPTIVE_SPEC (master switch)
//      - Aliases: STRATA_MINICPM5_DSPARK, STRATA_GEMMA4_MTP_OPT,
//                 STRATA_ADAPTIVE_DRAFT_WIDTH, STRATA_PHASE_AWARE_SAMPLING
//   2. AdaptiveDraftWidthController:
//      - Short-output guard (max_new_tokens <= 16 -> draft_n = 0, bypasses drafter)
//      - EMA acceptance tracker (al_ema = 0.85 * ema + 0.15 * accepted)
//      - Hybrid RAM-spill step-down (MiniCPM5 7 -> 5/4, Gemma4 26B 3 -> 2, Qwen4 3 -> 2)
//   3. PhaseAwareTempController:
//      - Shared <think>...</think> and <|channel>thought...<channel| state machine
//      - think_temp = 0.9, answer_temp = 0.6
//      - bound_accepted() clamping speculative verify windows on phase transitions
//   4. verify_speculative_lossless():
//      - Lossless greedy & stochastic rejection-sampling verifier (Delta-KLD = 0.0 invariant)
#ifndef STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP
#define STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace strata::common {

// -----------------------------------------------------------------------------
// 1. Opt-in default-OFF environment guards
// -----------------------------------------------------------------------------

namespace detail {

inline bool parse_truthy_cstr(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    // Fast-path single-character values.
    if (v[1] == '\0') {
        return v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' || v[0] == 'T';
    }
    auto lower_eq = [](const char* s, const char* target) noexcept -> bool {
        while (*s != '\0' && *target != '\0') {
            const unsigned char ch = static_cast<unsigned char>(*s);
            if (static_cast<char>(std::tolower(ch)) != *target) return false;
            ++s;
            ++target;
        }
        return *s == '\0' && *target == '\0';
    };
    return lower_eq(v, "on") || lower_eq(v, "true") || lower_eq(v, "yes");
}

inline bool parse_falsy_cstr(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return false;
    if (v[1] == '\0') {
        return v[0] == '0' || v[0] == 'n' || v[0] == 'N' || v[0] == 'f' || v[0] == 'F';
    }
    auto lower_eq = [](const char* s, const char* target) noexcept -> bool {
        while (*s != '\0' && *target != '\0') {
            const unsigned char ch = static_cast<unsigned char>(*s);
            if (static_cast<char>(std::tolower(ch)) != *target) return false;
            ++s;
            ++target;
        }
        return *s == '\0' && *target == '\0';
    };
    return lower_eq(v, "off") || lower_eq(v, "false") || lower_eq(v, "no");
}

inline bool env_is_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0';
}

inline bool env_is_truthy(const char* name) noexcept {
    return parse_truthy_cstr(std::getenv(name));
}

inline bool env_is_explicitly_disabled(const char* name) noexcept {
    return parse_falsy_cstr(std::getenv(name));
}

}  // namespace detail

inline constexpr const char* kEnvAdaptiveSpec = "STRATA_RX7800XT_ADAPTIVE_SPEC";
inline constexpr const char* kEnvMiniCpm5DSpark = "STRATA_MINICPM5_DSPARK";
inline constexpr const char* kEnvGemma4MtpOpt = "STRATA_GEMMA4_MTP_OPT";
inline constexpr const char* kEnvAdaptiveDraftWidth = "STRATA_ADAPTIVE_DRAFT_WIDTH";
inline constexpr const char* kEnvPhaseAwareSampling = "STRATA_PHASE_AWARE_SAMPLING";

struct AdaptiveSpecEnvConfig {
    bool master_enabled = false;
    bool minicpm5_dspark = false;
    bool gemma4_mtp_opt = false;
    bool adaptive_draft_width = false;
    bool phase_aware_sampling = false;

    bool any_enabled() const noexcept {
        return master_enabled || minicpm5_dspark || gemma4_mtp_opt ||
               adaptive_draft_width || phase_aware_sampling;
    }
};

/// Reads opt-in default-OFF environment guards.
inline AdaptiveSpecEnvConfig read_adaptive_spec_env() noexcept {
    AdaptiveSpecEnvConfig cfg;
    const bool master = detail::env_is_truthy(kEnvAdaptiveSpec);
    const bool dspark = detail::env_is_truthy(kEnvMiniCpm5DSpark);
    const bool gemma4 = detail::env_is_truthy(kEnvGemma4MtpOpt);

    cfg.master_enabled = master;
    cfg.minicpm5_dspark = dspark;
    cfg.gemma4_mtp_opt = gemma4;

    // Sub-feature guards default OFF; when unset they follow master/model aliases.
    if (detail::env_is_set(kEnvAdaptiveDraftWidth)) {
        cfg.adaptive_draft_width = detail::env_is_truthy(kEnvAdaptiveDraftWidth);
    } else {
        cfg.adaptive_draft_width = master || dspark || gemma4;
    }

    if (detail::env_is_set(kEnvPhaseAwareSampling)) {
        cfg.phase_aware_sampling = detail::env_is_truthy(kEnvPhaseAwareSampling);
    } else {
        cfg.phase_aware_sampling = master;
    }

    return cfg;
}

inline bool is_adaptive_spec_enabled() noexcept {
    return read_adaptive_spec_env().any_enabled();
}

inline bool is_adaptive_draft_width_enabled() noexcept {
    return read_adaptive_spec_env().adaptive_draft_width;
}

inline bool is_phase_aware_sampling_enabled() noexcept {
    return read_adaptive_spec_env().phase_aware_sampling;
}

// -----------------------------------------------------------------------------
// 2. AdaptiveDraftWidthController
// -----------------------------------------------------------------------------

enum class SpecModelFamily {
    Qwen4Mtp,
    Gemma4GMtp,
    MiniCpm5DSpark,
    Custom
};

struct AdaptiveDraftConfig {
    SpecModelFamily family = SpecModelFamily::Qwen4Mtp;
    int min_n = 1;
    int max_n = 3;
    int initial_n = 3;

    // Hybrid RAM-spill step-down caps.
    int spill_max_n = 2;
    int severe_spill_max_n = 2;

    // Short-output guard: max_new_tokens <= short_output_guard_tokens -> draft_n = 0.
    int short_output_guard_tokens = 16;

    // EMA acceptance tracker: al_ema = (1 - ema_alpha) * al_ema + ema_alpha * accepted.
    double ema_retain = 0.85;
    double ema_alpha = 0.15;

    // Step-up / step-down thresholds expressed as fraction of current draft width.
    double step_up_ratio = 0.80;
    double step_down_ratio = 0.45;

    // Hysteresis: consecutive observations required before widening/shrinking.
    int step_up_patience = 2;
    int step_down_patience = 1;

    static AdaptiveDraftConfig for_family(SpecModelFamily fam) noexcept {
        AdaptiveDraftConfig c;
        c.family = fam;
        switch (fam) {
            case SpecModelFamily::MiniCpm5DSpark:
                c.min_n = 1;
                c.max_n = 7;
                c.initial_n = 7;
                c.spill_max_n = 5;
                c.severe_spill_max_n = 4;
                break;
            case SpecModelFamily::Gemma4GMtp:
                c.min_n = 1;
                c.max_n = 3;
                c.initial_n = 3;
                c.spill_max_n = 2;
                c.severe_spill_max_n = 2;
                break;
            case SpecModelFamily::Qwen4Mtp:
            case SpecModelFamily::Custom:
            default:
                c.min_n = 1;
                c.max_n = 3;
                c.initial_n = 3;
                c.spill_max_n = 2;
                c.severe_spill_max_n = 2;
                break;
        }
        return c;
    }
};

class AdaptiveDraftWidthController {
public:
    explicit AdaptiveDraftWidthController(AdaptiveDraftConfig cfg = {}) noexcept
        : cfg_(sanitize(cfg)) {
        reset();
    }

    static AdaptiveDraftWidthController for_family(SpecModelFamily fam) noexcept {
        return AdaptiveDraftWidthController(AdaptiveDraftConfig::for_family(fam));
    }

    void reset() noexcept {
        current_n_ = std::clamp(cfg_.initial_n, cfg_.min_n, effective_max_n());
        al_ema_ = static_cast<double>(current_n_) * 0.65;
        up_streak_ = 0;
        down_streak_ = 0;
        observations_ = 0;
    }

    /// Enables or clears hybrid RAM-spill step-down (e.g. MiniCPM5 7->5/4, Gemma4/Qwen4 3->2).
    void set_ram_spill(bool active, bool severe = false) noexcept {
        ram_spill_active_ = active;
        ram_spill_severe_ = active && severe;
        current_n_ = std::clamp(current_n_, cfg_.min_n, effective_max_n());
    }

    bool ram_spill_active() const noexcept { return ram_spill_active_; }
    bool ram_spill_severe() const noexcept { return ram_spill_severe_; }

    int effective_max_n() const noexcept {
        if (!ram_spill_active_) return cfg_.max_n;
        const int cap = ram_spill_severe_ ? cfg_.severe_spill_max_n : cfg_.spill_max_n;
        return std::clamp(cap, cfg_.min_n, cfg_.max_n);
    }

    /// Selects draft width for the next step.
    /// Short-output guard: if max_new_tokens <= 16, returns 0 (bypasses drafter).
    int select_draft_width(int max_new_tokens, int remaining_tokens = -1) const noexcept {
        if (max_new_tokens <= cfg_.short_output_guard_tokens) {
            return 0;
        }
        int n = std::clamp(current_n_, cfg_.min_n, effective_max_n());
        if (remaining_tokens >= 0) {
            if (remaining_tokens <= 1) return 0;
            n = std::min(n, remaining_tokens - 1);
        }
        return n;
    }

    /// Updates EMA acceptance tracker:
    ///   al_ema = 0.85 * ema + 0.15 * accepted
    /// and adjusts draft width within [min_n, effective_max_n()].
    void observe(int accepted, int drafted = -1) noexcept {
        const int clamped_accepted = std::max(0, accepted);
        const int ref_drafted = (drafted > 0) ? drafted : std::max(1, current_n_);
        const int bounded_accepted = std::min(clamped_accepted, ref_drafted);

        al_ema_ = cfg_.ema_retain * al_ema_ + cfg_.ema_alpha * static_cast<double>(bounded_accepted);
        ++observations_;

        const int max_allowed = effective_max_n();
        const double up_thresh = static_cast<double>(current_n_) * cfg_.step_up_ratio;
        const double down_thresh = static_cast<double>(current_n_) * cfg_.step_down_ratio;

        if (al_ema_ >= up_thresh && current_n_ < max_allowed) {
            ++up_streak_;
            down_streak_ = 0;
            if (up_streak_ >= cfg_.step_up_patience) {
                current_n_ = std::min(max_allowed, current_n_ + 1);
                up_streak_ = 0;
            }
        } else if (al_ema_ < down_thresh && current_n_ > cfg_.min_n) {
            ++down_streak_;
            up_streak_ = 0;
            if (down_streak_ >= cfg_.step_down_patience) {
                current_n_ = std::max(cfg_.min_n, current_n_ - 1);
                down_streak_ = 0;
            }
        } else {
            up_streak_ = 0;
            down_streak_ = 0;
        }
    }

    int current_width() const noexcept { return current_n_; }
    double al_ema() const noexcept { return al_ema_; }
    uint64_t observations() const noexcept { return observations_; }
    const AdaptiveDraftConfig& config() const noexcept { return cfg_; }

private:
    static AdaptiveDraftConfig sanitize(AdaptiveDraftConfig cfg) noexcept {
        if (cfg.min_n < 0) cfg.min_n = 0;
        if (cfg.max_n < cfg.min_n) cfg.max_n = cfg.min_n;
        if (cfg.initial_n < cfg.min_n) cfg.initial_n = cfg.min_n;
        if (cfg.initial_n > cfg.max_n) cfg.initial_n = cfg.max_n;
        if (cfg.spill_max_n < cfg.min_n) cfg.spill_max_n = cfg.min_n;
        if (cfg.spill_max_n > cfg.max_n) cfg.spill_max_n = cfg.max_n;
        if (cfg.severe_spill_max_n < cfg.min_n) cfg.severe_spill_max_n = cfg.min_n;
        if (cfg.severe_spill_max_n > cfg.spill_max_n) cfg.severe_spill_max_n = cfg.spill_max_n;
        if (cfg.ema_alpha <= 0.0 || cfg.ema_alpha > 1.0) cfg.ema_alpha = 0.15;
        cfg.ema_retain = 1.0 - cfg.ema_alpha;
        if (cfg.step_up_patience < 1) cfg.step_up_patience = 1;
        if (cfg.step_down_patience < 1) cfg.step_down_patience = 1;
        return cfg;
    }

    AdaptiveDraftConfig cfg_;
    int current_n_ = 3;
    double al_ema_ = 0.0;
    int up_streak_ = 0;
    int down_streak_ = 0;
    uint64_t observations_ = 0;
    bool ram_spill_active_ = false;
    bool ram_spill_severe_ = false;
};

// -----------------------------------------------------------------------------
// 3. PhaseAwareTempController
// -----------------------------------------------------------------------------

enum class DecodePhase {
    Answer,
    Think
};

struct PhaseTempConfig {
    double think_temp = 0.9;
    double answer_temp = 0.6;
    bool start_in_think = false;
};

/// Shared <think>...</think> and <|channel>thought...<channel| state machine
/// with speculative verify window clamping across phase boundaries.
class PhaseAwareTempController {
public:
    static constexpr std::string_view kThinkOpenTag = "<think>";
    static constexpr std::string_view kThinkCloseTag = "</think>";
    static constexpr std::string_view kChannelOpenTag = "<|channel>thought";
    static constexpr std::string_view kChannelCloseTag = "<channel|";

    explicit PhaseAwareTempController(PhaseTempConfig cfg = {}) noexcept
        : cfg_(cfg), phase_(cfg.start_in_think ? DecodePhase::Think : DecodePhase::Answer) {}

    void reset(bool start_in_think = false) noexcept {
        phase_ = start_in_think ? DecodePhase::Think : DecodePhase::Answer;
        tail_buf_.clear();
        transition_count_ = 0;
    }

    void set_transition_token_ids(std::vector<int32_t> think_open_ids,
                                  std::vector<int32_t> think_close_ids) {
        think_open_ids_ = std::move(think_open_ids);
        think_close_ids_ = std::move(think_close_ids);
    }

    DecodePhase phase() const noexcept { return phase_; }

    double current_temp() const noexcept {
        return (phase_ == DecodePhase::Think) ? cfg_.think_temp : cfg_.answer_temp;
    }

    uint64_t transition_count() const noexcept { return transition_count_; }

    /// Advances the state machine by one committed token ID (when token IDs are registered).
    /// Returns true if a phase transition occurred.
    bool on_token_id(int32_t token_id) noexcept {
        if (phase_ == DecodePhase::Answer && contains_id(think_open_ids_, token_id)) {
            phase_ = DecodePhase::Think;
            tail_buf_.clear();
            ++transition_count_;
            return true;
        }
        if (phase_ == DecodePhase::Think && contains_id(think_close_ids_, token_id)) {
            phase_ = DecodePhase::Answer;
            tail_buf_.clear();
            ++transition_count_;
            return true;
        }
        return false;
    }

    /// Advances the state machine by a streamed text piece (handles tags split across tokens).
    /// Returns true if one or more phase transitions occurred within `piece`.
    bool on_text(std::string_view piece) {
        if (piece.empty()) return false;
        const DecodePhase start_phase = phase_;
        tail_buf_.append(piece.data(), piece.size());

        bool changed = false;
        std::size_t cursor = 0;
        while (cursor < tail_buf_.size()) {
            const std::string_view rem(tail_buf_.data() + cursor, tail_buf_.size() - cursor);
            if (phase_ == DecodePhase::Answer) {
                const std::size_t p1 = rem.find(kThinkOpenTag);
                const std::size_t p2 = rem.find(kChannelOpenTag);
                if (p1 == std::string_view::npos && p2 == std::string_view::npos) break;
                if (p2 == std::string_view::npos || (p1 != std::string_view::npos && p1 <= p2)) {
                    cursor += p1 + kThinkOpenTag.size();
                } else {
                    cursor += p2 + kChannelOpenTag.size();
                }
                phase_ = DecodePhase::Think;
                ++transition_count_;
                changed = true;
            } else {
                const std::size_t p1 = rem.find(kThinkCloseTag);
                const std::size_t p2 = rem.find(kChannelCloseTag);
                if (p1 == std::string_view::npos && p2 == std::string_view::npos) break;
                if (p2 == std::string_view::npos || (p1 != std::string_view::npos && p1 <= p2)) {
                    cursor += p1 + kThinkCloseTag.size();
                } else {
                    cursor += p2 + kChannelCloseTag.size();
                }
                phase_ = DecodePhase::Answer;
                ++transition_count_;
                changed = true;
            }
        }

        if (cursor > 0) {
            tail_buf_.erase(0, cursor);
        }

        // Keep only the longest possible partial tag prefix at the tail.
        constexpr std::size_t kMaxTagPrefix = kChannelOpenTag.size() - 1;
        if (tail_buf_.size() > kMaxTagPrefix) {
            tail_buf_.erase(0, tail_buf_.size() - kMaxTagPrefix);
        }

        return changed || (phase_ != start_phase);
    }

    /// Clamps speculative verify acceptance when a phase transition occurs inside the draft window.
    /// Allows acceptance up to and including the transition token (index + 1), rejecting any
    /// subsequent tokens that were drafted under the previous phase's temperature.
    int bound_accepted(int proposed_accepted, bool phase_transition_occurred,
                       int transition_index) const noexcept {
        const int clamped = std::max(0, proposed_accepted);
        if (!phase_transition_occurred || transition_index < 0) return clamped;
        return std::min(clamped, transition_index + 1);
    }

    /// Token-ID overload: inspects `draft_tokens[0 .. proposed_accepted - 1]` without mutating state
    /// and clamps accepted count at the first phase transition token (inclusive).
    int bound_accepted(int proposed_accepted, const std::vector<int32_t>& draft_tokens) const noexcept {
        const int limit = std::min(std::max(0, proposed_accepted),
                                   static_cast<int>(draft_tokens.size()));
        DecodePhase sim_phase = phase_;
        for (int i = 0; i < limit; ++i) {
            const int32_t tid = draft_tokens[static_cast<std::size_t>(i)];
            if (sim_phase == DecodePhase::Answer && contains_id(think_open_ids_, tid)) {
                return i + 1;
            }
            if (sim_phase == DecodePhase::Think && contains_id(think_close_ids_, tid)) {
                return i + 1;
            }
        }
        return limit;
    }

    /// Text-piece overload: simulates tag matching over `draft_pieces[0 .. proposed_accepted - 1]`
    /// without mutating state and clamps accepted count at the first phase transition (inclusive).
    int bound_accepted(int proposed_accepted,
                       const std::vector<std::string_view>& draft_pieces) const {
        const int limit = std::min(std::max(0, proposed_accepted),
                                   static_cast<int>(draft_pieces.size()));
        PhaseAwareTempController sim = *this;
        for (int i = 0; i < limit; ++i) {
            if (sim.on_text(draft_pieces[static_cast<std::size_t>(i)])) {
                return i + 1;
            }
        }
        return limit;
    }

private:
    static bool contains_id(const std::vector<int32_t>& ids, int32_t target) noexcept {
        return std::find(ids.begin(), ids.end(), target) != ids.end();
    }

    PhaseTempConfig cfg_;
    DecodePhase phase_ = DecodePhase::Answer;
    std::string tail_buf_;
    std::vector<int32_t> think_open_ids_;
    std::vector<int32_t> think_close_ids_;
    uint64_t transition_count_ = 0;
};

// -----------------------------------------------------------------------------
// 4. verify_speculative_lossless() — Delta-KLD = 0.0 invariant
// -----------------------------------------------------------------------------

struct SpecVerifyStep {
    int32_t draft_token = -1;
    /// Target probability distribution p(x) over vocab [0, vocab_size).
    std::vector<double> target_probs;
    /// Drafter probability distribution q(x) over vocab [0, vocab_size).
    /// If empty, treated as a point-mass delta distribution at `draft_token` (q(draft) = 1.0).
    std::vector<double> draft_probs;
};

struct SpecVerifyResult {
    int accepted_count = 0;          ///< Number of draft tokens accepted [0..k].
    bool all_accepted = false;       ///< True if all k drafts were accepted.
    int32_t correction_token = -1;   ///< Residual/target token on reject, or bonus token if all_accepted.
    bool has_bonus_token = false;    ///< True if bonus_probs was provided and all_accepted.
    std::vector<int32_t> emitted_tokens;  ///< Accepted drafts + correction/bonus token.
};

namespace detail {

inline int32_t argmax_prob(const std::vector<double>& probs) noexcept {
    if (probs.empty()) return -1;
    std::size_t best_idx = 0;
    double best_val = probs[0];
    for (std::size_t i = 1; i < probs.size(); ++i) {
        if (probs[i] > best_val) {
            best_val = probs[i];
            best_idx = i;
        }
    }
    return static_cast<int32_t>(best_idx);
}

inline int32_t sample_categorical(const std::vector<double>& probs, double u) noexcept {
    if (probs.empty()) return -1;
    double sum = 0.0;
    for (double p : probs) {
        if (p > 0.0) sum += p;
    }
    if (sum <= 0.0) return 0;

    const double target = std::clamp(u, 0.0, 1.0 - 1e-15) * sum;
    double cum = 0.0;
    int32_t last_positive = 0;
    for (std::size_t i = 0; i < probs.size(); ++i) {
        if (probs[i] > 0.0) {
            last_positive = static_cast<int32_t>(i);
            cum += probs[i];
            if (target < cum) return last_positive;
        }
    }
    return last_positive;
}

inline int32_t sample_residual(const std::vector<double>& p,
                               const std::vector<double>& q,
                               int32_t point_mass_token,
                               double u) noexcept {
    if (p.empty()) return -1;
    const bool q_is_point_mass = q.empty();
    double sum = 0.0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double q_i = q_is_point_mass
                               ? (static_cast<int32_t>(i) == point_mass_token ? 1.0 : 0.0)
                               : (i < q.size() ? q[i] : 0.0);
        const double diff = p[i] - q_i;
        if (diff > 0.0) sum += diff;
    }
    if (sum <= 0.0) {
        return sample_categorical(p, u);
    }

    const double target = std::clamp(u, 0.0, 1.0 - 1e-15) * sum;
    double cum = 0.0;
    int32_t last_positive = 0;
    for (std::size_t i = 0; i < p.size(); ++i) {
        const double q_i = q_is_point_mass
                               ? (static_cast<int32_t>(i) == point_mass_token ? 1.0 : 0.0)
                               : (i < q.size() ? q[i] : 0.0);
        const double diff = p[i] - q_i;
        if (diff > 0.0) {
            last_positive = static_cast<int32_t>(i);
            cum += diff;
            if (target < cum) return last_positive;
        }
    }
    return last_positive;
}

}  // namespace detail

/// Converts raw logits into normalized probabilities using temperature `temp` (> 0).
inline std::vector<double> logits_to_probs(const std::vector<float>& logits, double temp = 1.0) {
    std::vector<double> probs(logits.size(), 0.0);
    if (logits.empty()) return probs;
    const double inv_t = (temp > 0.0) ? (1.0 / temp) : 1.0;

    double max_val = -std::numeric_limits<double>::infinity();
    for (float x : logits) {
        const double v = static_cast<double>(x) * inv_t;
        if (v > max_val) max_val = v;
    }

    double sum = 0.0;
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const double e = std::exp(static_cast<double>(logits[i]) * inv_t - max_val);
        probs[i] = e;
        sum += e;
    }
    if (sum > 0.0) {
        const double inv_sum = 1.0 / sum;
        for (double& p : probs) p *= inv_sum;
    }
    return probs;
}

/// Lossless greedy & stochastic rejection-sampling verifier (Leviathan et al. / Chen et al.).
/// Guarantees Delta-KLD = 0.0 against the target distribution.
///
/// - When `greedy` is true (or `temperature <= 0.0`): exact-match against argmax(target_probs).
/// - When `greedy` is false: accepts draft d with probability min(1, p(d) / q(d)); on reject,
///   samples replacement from norm(max(0, p - q)). If all drafts are accepted and `bonus_probs`
///   is non-empty, samples the bonus token from `bonus_probs`.
/// - `uniform_draws`: optional deterministic U[0,1) draws (consumed in order: accept_0, [resid_0],
///   accept_1, ..., [bonus]). Any missing draws fall back to `rng`.
inline SpecVerifyResult verify_speculative_lossless(
    const std::vector<SpecVerifyStep>& steps,
    const std::vector<double>& bonus_probs,
    bool greedy,
    double temperature = 1.0,
    const std::vector<double>* uniform_draws = nullptr,
    std::mt19937_64* rng = nullptr) {
    SpecVerifyResult res;
    const bool use_greedy = greedy || (temperature <= 0.0);

    std::mt19937_64 fallback_rng(0x5EED57A7AULL);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    std::size_t draw_idx = 0;

    auto next_u = [&]() noexcept -> double {
        if (uniform_draws != nullptr && draw_idx < uniform_draws->size()) {
            return std::clamp((*uniform_draws)[draw_idx++], 0.0, 1.0 - 1e-15);
        }
        return dist(rng != nullptr ? *rng : fallback_rng);
    };

    for (std::size_t i = 0; i < steps.size(); ++i) {
        const SpecVerifyStep& step = steps[i];
        if (step.target_probs.empty() || step.draft_token < 0 ||
            static_cast<std::size_t>(step.draft_token) >= step.target_probs.size()) {
            break;
        }

        if (use_greedy) {
            const int32_t target_tok = detail::argmax_prob(step.target_probs);
            if (step.draft_token == target_tok) {
                ++res.accepted_count;
                res.emitted_tokens.push_back(step.draft_token);
            } else {
                res.correction_token = target_tok;
                res.emitted_tokens.push_back(target_tok);
                return res;
            }
        } else {
            const std::size_t d_idx = static_cast<std::size_t>(step.draft_token);
            const double p_d = std::max(0.0, step.target_probs[d_idx]);
            double q_d = 1.0;
            if (!step.draft_probs.empty()) {
                q_d = (d_idx < step.draft_probs.size()) ? std::max(0.0, step.draft_probs[d_idx]) : 0.0;
            }

            const double alpha = (q_d > 0.0) ? std::min(1.0, p_d / q_d) : (p_d > 0.0 ? 1.0 : 0.0);
            const double u_acc = next_u();
            if (u_acc < alpha) {
                ++res.accepted_count;
                res.emitted_tokens.push_back(step.draft_token);
            } else {
                const double u_res = next_u();
                const int32_t repl = detail::sample_residual(
                    step.target_probs, step.draft_probs, step.draft_token, u_res);
                res.correction_token = repl;
                res.emitted_tokens.push_back(repl);
                return res;
            }
        }
    }

    res.all_accepted = (static_cast<std::size_t>(res.accepted_count) == steps.size());
    if (res.all_accepted && !bonus_probs.empty()) {
        res.has_bonus_token = true;
        if (use_greedy) {
            res.correction_token = detail::argmax_prob(bonus_probs);
        } else {
            res.correction_token = detail::sample_categorical(bonus_probs, next_u());
        }
        res.emitted_tokens.push_back(res.correction_token);
    }

    return res;
}

}  // namespace strata::common

#endif  // STRATA_COMMON_ADAPTIVE_SPEC_CONTROLLER_HPP
