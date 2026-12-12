#pragma once
// engine/include/strata/core/xgrammar_bitmask_fsm.hpp
//
// Pack 20 Lane 6 (Track B: SOTA Harvest Wave 2):
// XGrammar Compressed Vocabulary Bitmask + SGLang Jump-Forward Constrained Decoder.
//
// References:
//   - XGrammar: Flexible and Efficient Structured Generation Engine for Large Language Models
//     (Dong et al., 2024; vLLM / SGLang structured-output backend)
//   - SGLang: Efficient Execution of Structured Language Model Programs — Compressed FSM
//     Jump-Forward Decoding (Zheng et al., 2024)
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic env toggle STRATA_XGRAMMAR_BITMASK (default OFF; NEVER static-cached).
//   - Compact uint32_t bitset over vocab_size (248,320 tokens = 7,760 words = 31,040 B ≈ 30.3 KiB).
//   - Word-level logit masking with all-zero safety fallback (never produces all -infinity).
//   - Adaptive FSM partitioning per state into precomputed context-independent bitmask +
//     small context-dependent adaptive token list validated dynamically.
//   - SGLang Jump-Forward deterministic chain extraction with cycle detection, max-step
//     capping, accepting-state boundary preservation, and full bounds safety.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvXgrammarBitmask = "STRATA_XGRAMMAR_BITMASK";

inline constexpr std::size_t kXgrammarQwen4VocabSize = 248320u;
inline constexpr std::size_t kXgrammarDefaultMaxJumpSteps = 32u;

using XgrammarStateId = std::uint32_t;
inline constexpr XgrammarStateId kXgrammarInvalidState =
    std::numeric_limits<XgrammarStateId>::max();

// Dynamic env toggle: reads STRATA_XGRAMMAR_BITMASK on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool xgrammar_bitmask_enabled() noexcept {
    return env_flag_enabled(kEnvXgrammarBitmask);
}

// Outcome telemetry for VocabBitmask::apply_to_logits.
struct BitmaskApplyResult {
    bool applied = false;             // True iff masking modified/validated logits without fallback
    bool fallback_all_zero = false;   // True iff mask had 0 allowed tokens in range -> left untouched
    std::size_t effective_vocab = 0;  // min(n, vocab_size)
    std::size_t allowed_count = 0;    // Number of allowed tokens in [0, effective_vocab)
    std::size_t masked_count = 0;     // Number of logits set to -infinity
};

// Compact uint32_t bitset over vocab_size tokens (XGrammar compressed token bitmask).
// For Qwen4 vocab_size = 248,320: 7,760 uint32_t words = 31,040 bytes (~30.3 KiB, fits in L1D).
class VocabBitmask {
public:
    VocabBitmask() noexcept = default;

    explicit VocabBitmask(std::size_t vocab_size, bool initial_value = false)
        : vocab_size_(vocab_size),
          words_(words_for_vocab(vocab_size), initial_value ? 0xFFFFFFFFu : 0u) {
        if (initial_value) {
            mask_trailing_bits();
        }
    }

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_words() const noexcept { return words_.size(); }
    std::size_t byte_size() const noexcept { return words_.size() * sizeof(std::uint32_t); }
    bool empty() const noexcept { return vocab_size_ == 0u; }

    const std::uint32_t* word_data() const noexcept { return words_.data(); }
    std::uint32_t* word_data() noexcept { return words_.data(); }
    const std::vector<std::uint32_t>& words() const noexcept { return words_; }

    // O(1) bit set with bounds check.
    void set(std::size_t token_id) noexcept {
        if (token_id >= vocab_size_) {
            return;
        }
        words_[token_id >> 5u] |= (std::uint32_t{1u} << (token_id & 31u));
    }

    // O(1) bit clear with bounds check.
    void clear(std::size_t token_id) noexcept {
        if (token_id >= vocab_size_) {
            return;
        }
        words_[token_id >> 5u] &= ~(std::uint32_t{1u} << (token_id & 31u));
    }

    // O(1) bit test with bounds check.
    bool test(std::size_t token_id) const noexcept {
        if (token_id >= vocab_size_) {
            return false;
        }
        return ((words_[token_id >> 5u] >> (token_id & 31u)) & 1u) != 0u;
    }

    void clear_all() noexcept {
        std::fill(words_.begin(), words_.end(), 0u);
    }

    void set_all() noexcept {
        std::fill(words_.begin(), words_.end(), 0xFFFFFFFFu);
        mask_trailing_bits();
    }

    void resize(std::size_t new_vocab_size, bool initial_value = false) {
        vocab_size_ = new_vocab_size;
        words_.assign(words_for_vocab(new_vocab_size), initial_value ? 0xFFFFFFFFu : 0u);
        if (initial_value) {
            mask_trailing_bits();
        }
    }

    // Word-level OR: this |= other (safe for mismatched sizes).
    void merge_or(const VocabBitmask& other) noexcept {
        const std::size_t common = std::min(words_.size(), other.words_.size());
        for (std::size_t i = 0; i < common; ++i) {
            words_[i] |= other.words_[i];
        }
        mask_trailing_bits();
    }

    // Word-level AND: this &= other (safe for mismatched sizes; extra words cleared).
    void intersect_and(const VocabBitmask& other) noexcept {
        const std::size_t common = std::min(words_.size(), other.words_.size());
        for (std::size_t i = 0; i < common; ++i) {
            words_[i] &= other.words_[i];
        }
        for (std::size_t i = common; i < words_.size(); ++i) {
            words_[i] = 0u;
        }
        mask_trailing_bits();
    }

    // Exact count of allowed tokens using hardware popcount.
    std::size_t count_allowed() const noexcept {
        std::size_t total = 0u;
        for (const std::uint32_t w : words_) {
            total += static_cast<std::size_t>(std::popcount(w));
        }
        return total;
    }

    // Returns true iff at least one bit is set.
    bool any() const noexcept {
        for (const std::uint32_t w : words_) {
            if (w != 0u) {
                return true;
            }
        }
        return false;
    }

    // If exactly 1 token is allowed, writes its token_id to out_token_id and returns true.
    // Returns false if 0 or >= 2 tokens are allowed.
    bool find_single_allowed(std::uint32_t& out_token_id) const noexcept {
        bool found = false;
        std::uint32_t candidate = 0u;
        for (std::size_t wi = 0; wi < words_.size(); ++wi) {
            const std::uint32_t w = words_[wi];
            if (w == 0u) {
                continue;
            }
            if (found || (w & (w - 1u)) != 0u) {
                // Either a second non-zero word or >= 2 bits in this word.
                return false;
            }
            const std::size_t pos =
                (wi << 5u) + static_cast<std::size_t>(std::countr_zero(w));
            if (pos > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                return false;
            }
            found = true;
            candidate = static_cast<std::uint32_t>(pos);
        }
        if (found) {
            out_token_id = candidate;
            return true;
        }
        return false;
    }

    // Fast word-level logit masking:
    //   - Disallowed logits are set to -infinity.
    //   - Allowed logits are left completely untouched.
    //   - Safety fallback: if the mask allows ZERO tokens within [0, min(n, vocab_size)),
    //     logits are left untouched (never produces all -infinity) and fallback_all_zero=true.
    //   - If logits == nullptr, n == 0, or vocab_size == 0, returns safely without touching memory.
    BitmaskApplyResult apply_to_logits(float* logits, std::size_t n) const noexcept {
        BitmaskApplyResult result{};
        if (logits == nullptr || n == 0u || vocab_size_ == 0u) {
            return result;
        }

        const std::size_t effective = std::min(n, vocab_size_);
        result.effective_vocab = effective;

        const std::size_t full_words = effective >> 5u;
        const std::size_t tail_bits = effective & 31u;
        const std::uint32_t tail_valid_mask =
            (tail_bits == 0u) ? 0u : ((std::uint32_t{1u} << tail_bits) - 1u);

        // Pre-scan allowed count over [0, effective) so we guarantee zero all-(-inf) outputs.
        std::size_t allowed = 0u;
        for (std::size_t wi = 0; wi < full_words; ++wi) {
            allowed += static_cast<std::size_t>(std::popcount(words_[wi]));
        }
        if (tail_bits > 0u) {
            allowed += static_cast<std::size_t>(std::popcount(words_[full_words] & tail_valid_mask));
        }

        if (allowed == 0u) {
            result.applied = false;
            result.fallback_all_zero = true;
            result.allowed_count = 0u;
            result.masked_count = 0u;
            return result;
        }

        const float neg_inf = -std::numeric_limits<float>::infinity();
        std::size_t masked = 0u;

        // Word-level fast path over full 32-token blocks.
        for (std::size_t wi = 0; wi < full_words; ++wi) {
            const std::uint32_t w = words_[wi];
            if (w == 0xFFFFFFFFu) {
                // All 32 tokens allowed: skip block in O(1).
                continue;
            }
            const std::size_t base = wi << 5u;
            if (w == 0u) {
                // All 32 tokens disallowed: tight vectorizable fill.
                for (std::size_t b = 0; b < 32u; ++b) {
                    logits[base + b] = neg_inf;
                }
                masked += 32u;
                continue;
            }
            // Mixed word: iterate only disallowed bit positions via countr_zero.
            std::uint32_t disallowed = ~w;
            while (disallowed != 0u) {
                const unsigned bit_idx = static_cast<unsigned>(std::countr_zero(disallowed));
                logits[base + bit_idx] = neg_inf;
                disallowed &= (disallowed - 1u);
                ++masked;
            }
        }

        // Handle remaining tail tokens (< 32).
        if (tail_bits > 0u) {
            const std::size_t base = full_words << 5u;
            std::uint32_t disallowed = (~words_[full_words]) & tail_valid_mask;
            while (disallowed != 0u) {
                const unsigned bit_idx = static_cast<unsigned>(std::countr_zero(disallowed));
                logits[base + bit_idx] = neg_inf;
                disallowed &= (disallowed - 1u);
                ++masked;
            }
        }

        // Mask any caller logits beyond vocab_size_ (since at least 1 token in [0, effective) is allowed).
        for (std::size_t i = effective; i < n; ++i) {
            logits[i] = neg_inf;
            ++masked;
        }

        result.applied = true;
        result.fallback_all_zero = false;
        result.allowed_count = allowed;
        result.masked_count = masked;
        return result;
    }

private:
    static std::size_t words_for_vocab(std::size_t vocab_size) noexcept {
        return vocab_size == 0u ? 0u : ((vocab_size - 1u) / 32u) + 1u;
    }

    void mask_trailing_bits() noexcept {
        if (words_.empty()) {
            return;
        }
        const std::size_t rem = vocab_size_ & 31u;
        if (rem != 0u) {
            words_.back() &= ((std::uint32_t{1u} << rem) - 1u);
        }
    }

    std::size_t vocab_size_ = 0u;
    std::vector<std::uint32_t> words_;
};

// Telemetry for adaptive effective mask computation at a given FSM state.
struct AdaptiveMaskStats {
    bool valid_state = false;
    std::size_t context_independent_count = 0u;
    std::size_t adaptive_candidates = 0u;
    std::size_t adaptive_accepted = 0u;
    std::size_t total_allowed = 0u;
};

// Result of SGLang Jump-Forward deterministic chain extraction.
struct JumpForwardResult {
    std::vector<std::uint32_t> forced_tokens;
    XgrammarStateId start_state = kXgrammarInvalidState;
    XgrammarStateId final_state = kXgrammarInvalidState;
    std::size_t steps_taken = 0u;
    bool stopped_by_cycle = false;
    bool stopped_by_max_steps = false;
    bool stopped_by_branching = false;
    bool stopped_by_accepting = false;
    bool stopped_by_context_dep = false;
    bool stopped_by_dead_end = false;
    bool stopped_by_invalid_state = false;
    bool stopped_by_missing_transition = false;

    bool empty() const noexcept { return forced_tokens.empty(); }
};

// Per-state representation in AdaptiveGrammarFsm.
struct AdaptiveFsmState {
    VocabBitmask context_independent_mask;
    std::vector<std::uint32_t> context_dependent_tokens;
    std::unordered_map<std::uint32_t, XgrammarStateId> transitions;
    bool is_accepting = false;

    explicit AdaptiveFsmState(std::size_t vocab_size = 0u)
        : context_independent_mask(vocab_size, false) {}
};

// XGrammar Adaptive Vocabulary-Partitioned FSM + SGLang Jump-Forward Constrained Decoder.
//
// Each state partitions the vocabulary into:
//   1. Precomputed context-independent bitmask (O(1) lookup / fast word-level copy).
//   2. Small context-dependent adaptive token list validated dynamically per decode step.
//
// Jump-forward decoding collapses deterministic single-outgoing-transition chains
// (e.g. `{"tool": "` or `", "args": {`) into forced tokens appended without GPU forward passes.
class AdaptiveGrammarFsm {
public:
    AdaptiveGrammarFsm() noexcept = default;

    explicit AdaptiveGrammarFsm(std::size_t vocab_size) : vocab_size_(vocab_size) {}

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_states() const noexcept { return states_.size(); }
    bool empty() const noexcept { return states_.empty(); }

    bool is_valid_state(XgrammarStateId state) const noexcept {
        return static_cast<std::size_t>(state) < states_.size();
    }

    // Adds a new state and returns its state ID.
    XgrammarStateId add_state(bool is_accepting = false) {
        if (states_.size() >= static_cast<std::size_t>(kXgrammarInvalidState)) {
            return kXgrammarInvalidState;
        }
        const auto id = static_cast<XgrammarStateId>(states_.size());
        states_.emplace_back(vocab_size_);
        states_.back().is_accepting = is_accepting;
        return id;
    }

    bool set_accepting(XgrammarStateId state, bool is_accepting) noexcept {
        if (!is_valid_state(state)) {
            return false;
        }
        states_[state].is_accepting = is_accepting;
        return true;
    }

    // Marks token_id as context-independent allowed in `state` and records its transition.
    bool add_context_independent_transition(XgrammarStateId state,
                                            std::uint32_t token_id,
                                            XgrammarStateId next_state) {
        if (!is_valid_state(state) || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return false;
        }
        auto& s = states_[state];
        s.context_independent_mask.set(token_id);
        s.transitions[token_id] = next_state;
        return true;
    }

    // Marks token_id as context-independent allowed without adding a transition (e.g. self/sink).
    bool allow_context_independent_token(XgrammarStateId state, std::uint32_t token_id) noexcept {
        if (!is_valid_state(state) || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return false;
        }
        states_[state].context_independent_mask.set(token_id);
        return true;
    }

    // Bulk-adds a context-independent token range [begin_token, end_token) transitioning to next_state.
    std::size_t add_context_independent_range(XgrammarStateId state,
                                              std::uint32_t begin_token,
                                              std::uint32_t end_token,
                                              XgrammarStateId next_state) {
        if (!is_valid_state(state) || vocab_size_ == 0u || begin_token >= end_token) {
            return 0u;
        }
        const std::size_t limit = std::min<std::size_t>(end_token, vocab_size_);
        auto& s = states_[state];
        std::size_t added = 0u;
        for (std::size_t t = begin_token; t < limit; ++t) {
            const auto tid = static_cast<std::uint32_t>(t);
            s.context_independent_mask.set(tid);
            s.transitions[tid] = next_state;
            ++added;
        }
        return added;
    }

    // Registers a context-dependent adaptive token candidate (validated dynamically at decode time).
    bool add_context_dependent_token(XgrammarStateId state,
                                     std::uint32_t token_id,
                                     XgrammarStateId next_state = kXgrammarInvalidState) {
        if (!is_valid_state(state) || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return false;
        }
        auto& s = states_[state];
        if (std::find(s.context_dependent_tokens.begin(),
                      s.context_dependent_tokens.end(),
                      token_id) == s.context_dependent_tokens.end()) {
            s.context_dependent_tokens.push_back(token_id);
        }
        if (next_state != kXgrammarInvalidState) {
            s.transitions[token_id] = next_state;
        }
        return true;
    }

    const AdaptiveFsmState* state_ptr(XgrammarStateId state) const noexcept {
        if (!is_valid_state(state)) {
            return nullptr;
        }
        return &states_[state];
    }

    // Advances FSM state on `token_id`; returns kXgrammarInvalidState if no transition exists.
    XgrammarStateId advance_state(XgrammarStateId state, std::uint32_t token_id) const noexcept {
        if (!is_valid_state(state) || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return kXgrammarInvalidState;
        }
        const auto& trans = states_[state].transitions;
        const auto it = trans.find(token_id);
        if (it == trans.end() || !is_valid_state(it->second)) {
            return kXgrammarInvalidState;
        }
        return it->second;
    }

    // Computes effective VocabBitmask for `state` = precomputed context-independent mask
    // UNION { t in context_dependent_tokens | validator(state, t) == true }.
    template <typename ValidatorFn>
    AdaptiveMaskStats compute_effective_mask(XgrammarStateId state,
                                             VocabBitmask& out_mask,
                                             ValidatorFn&& validator) const {
        AdaptiveMaskStats stats{};
        if (!is_valid_state(state) || vocab_size_ == 0u) {
            out_mask.resize(vocab_size_, false);
            return stats;
        }

        const auto& s = states_[state];
        out_mask = s.context_independent_mask;
        stats.valid_state = true;
        stats.context_independent_count = out_mask.count_allowed();
        stats.adaptive_candidates = s.context_dependent_tokens.size();

        for (const std::uint32_t tok : s.context_dependent_tokens) {
            if (static_cast<std::size_t>(tok) >= vocab_size_) {
                continue;
            }
            if (validator(state, tok)) {
                out_mask.set(tok);
                ++stats.adaptive_accepted;
            }
        }
        stats.total_allowed = out_mask.count_allowed();
        return stats;
    }

    // Convenience overload: uses only the precomputed context-independent bitmask.
    AdaptiveMaskStats compute_effective_mask(XgrammarStateId state,
                                             VocabBitmask& out_mask) const {
        return compute_effective_mask(
            state,
            out_mask,
            [](XgrammarStateId, std::uint32_t) noexcept { return false; });
    }

    // Computes effective mask for `state` and applies it to `logits[0..n-1]`.
    // Respects VocabBitmask's all-zero safety fallback.
    template <typename ValidatorFn>
    BitmaskApplyResult apply_state_mask(XgrammarStateId state,
                                        float* logits,
                                        std::size_t n,
                                        ValidatorFn&& validator) const {
        if (!is_valid_state(state) || logits == nullptr || n == 0u || vocab_size_ == 0u) {
            return BitmaskApplyResult{};
        }
        // Fast path: when there are no context-dependent tokens, apply precomputed mask directly
        // with zero allocations or copies!
        const auto& s = states_[state];
        if (s.context_dependent_tokens.empty()) {
            return s.context_independent_mask.apply_to_logits(logits, n);
        }

        VocabBitmask effective_mask;
        compute_effective_mask(state, effective_mask, std::forward<ValidatorFn>(validator));
        return effective_mask.apply_to_logits(logits, n);
    }

    BitmaskApplyResult apply_state_mask(XgrammarStateId state,
                                        float* logits,
                                        std::size_t n) const {
        return apply_state_mask(
            state,
            logits,
            n,
            [](XgrammarStateId, std::uint32_t) noexcept { return false; });
    }

    // Env-gated wrapper: applies state mask ONLY when STRATA_XGRAMMAR_BITMASK=1.
    template <typename ValidatorFn>
    BitmaskApplyResult apply_state_mask_if_enabled(XgrammarStateId state,
                                                   float* logits,
                                                   std::size_t n,
                                                   ValidatorFn&& validator) const {
        if (!xgrammar_bitmask_enabled()) {
            return BitmaskApplyResult{};
        }
        return apply_state_mask(state, logits, n, std::forward<ValidatorFn>(validator));
    }

    // SGLang Jump-Forward Decoding:
    // Follows deterministic single-outgoing-transition chains starting from `start_state`
    // up to `max_jump_steps`, returning forced tokens to append directly without GPU forward passes.
    //
    // Safety invariants:
    //   - Stops on invalid state or empty vocabulary.
    //   - Stops at accepting states (never forces past a valid generation stop boundary).
    //   - Stops when context-dependent adaptive tokens exist (non-deterministic without runtime context).
    //   - Stops on dead-end (0 allowed tokens) or branching (>= 2 allowed tokens).
    //   - Stops on missing/invalid transition target.
    //   - Cycle detection: tracks visited states; stops BEFORE taking any cyclic back-edge
    //     (including self-loops) so jump-forward always terminates with bounded unique states.
    JumpForwardResult extract_jump_forward_tokens(
        XgrammarStateId start_state,
        std::size_t max_jump_steps = kXgrammarDefaultMaxJumpSteps) const {
        JumpForwardResult result{};
        result.start_state = start_state;
        result.final_state = start_state;

        if (!is_valid_state(start_state)) {
            result.stopped_by_invalid_state = true;
            return result;
        }
        if (vocab_size_ == 0u) {
            if (states_[start_state].is_accepting) {
                result.stopped_by_accepting = true;
            } else {
                result.stopped_by_dead_end = true;
            }
            return result;
        }

        std::unordered_set<XgrammarStateId> visited;
        const std::size_t reserve_hint =
            (max_jump_steps >= states_.size()) ? states_.size() : (max_jump_steps + 1u);
        visited.reserve(reserve_hint);
        visited.insert(start_state);

        XgrammarStateId cur = start_state;
        while (true) {
            const auto& s = states_[cur];

            if (s.is_accepting) {
                result.stopped_by_accepting = true;
                break;
            }
            if (!s.context_dependent_tokens.empty()) {
                result.stopped_by_context_dep = true;
                break;
            }

            std::uint32_t single_tok = 0u;
            if (!s.context_independent_mask.find_single_allowed(single_tok)) {
                if (!s.context_independent_mask.any()) {
                    result.stopped_by_dead_end = true;
                } else {
                    result.stopped_by_branching = true;
                }
                break;
            }

            const auto trans_it = s.transitions.find(single_tok);
            if (trans_it == s.transitions.end() || !is_valid_state(trans_it->second)) {
                result.stopped_by_missing_transition = true;
                break;
            }

            const XgrammarStateId next = trans_it->second;

            // Cycle check BEFORE emitting the back-edge token (prevents self-loops & cycles).
            if (visited.find(next) != visited.end()) {
                result.stopped_by_cycle = true;
                break;
            }

            if (result.steps_taken >= max_jump_steps) {
                result.stopped_by_max_steps = true;
                break;
            }

            result.forced_tokens.push_back(single_tok);
            ++result.steps_taken;
            visited.insert(next);
            cur = next;
        }

        result.final_state = cur;
        return result;
    }

private:
    std::size_t vocab_size_ = 0u;
    std::vector<AdaptiveFsmState> states_;
};

}  // namespace strata::core
