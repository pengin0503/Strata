#pragma once
// engine/include/strata/core/grammar_guided_spec_tree.hpp
//
// Pack 21 Lane 9 (Track B2: Novel Original Technique #3):
// Grammar-Guided Speculative Tree Pruner (XGrammar x SGLang Jump-Forward x
// EAGLE-3 Dynamic Tree x Lookahead N-Gram Pool).
//
// Problem solved:
//   During structured JSON / tool-call / code generation, standard speculative
//   drafting wastes 40-70% of draft tree nodes on grammar-invalid tokens that
//   are guaranteed to be rejected at target verification.
//
// Novel synthesis:
//   1. Pre-Expansion Grammar Masking: applies a compact uint32_t XGrammar
//      vocabulary bitmask to draft logits *before* selecting top-B children,
//      ensuring 100% of draft tree budget goes strictly to grammar-legal tokens.
//   2. Zero-Cost Jump-Forward Macro-Edge Compression: whenever a draft node
//      enters a deterministic single-token grammar chain (e.g., `", "arguments": {`),
//      collapses up to `max_jump_len` forced tokens into a single macro-edge
//      without consuming extra draft depth, multiplying accepted tokens per
//      GPU verify step.
//   3. Grammar-Filtered Lookahead Injection: injects candidate N-gram
//      continuations from a Lookahead pool only if every token in the
//      continuation passes the grammar transition function, filling unused
//      tree node slots.
//   4. Provably Lossless Constrained Verification (`verify_constrained_tree_greedy`):
//      verifies against the grammar-masked target distribution, guaranteeing
//      bit-exact equivalence to constrained autoregressive greedy decoding
//      (Delta-KLD = 0.000).
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic env toggle STRATA_GRAMMAR_SPEC_TREE (default OFF; NEVER cached).
//   - Hard tree node cap <= 64 for single-uint64_t causal ancestor attention masks.
//   - Full edge-case safety: Jump-Forward cycle detection, empty/all-masked
//     grammar fallback, and NaN/Inf logits guard.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvGrammarSpecTree = "STRATA_GRAMMAR_SPEC_TREE";

inline constexpr std::size_t kGrammarSpecMaxTreeNodes = 64u;
inline constexpr std::size_t kGrammarSpecDefaultMaxNodes = 16u;
inline constexpr std::size_t kGrammarSpecDefaultMaxDepth = 5u;
inline constexpr std::size_t kGrammarSpecDefaultTopBPerLevel = 4u;
inline constexpr std::size_t kGrammarSpecDefaultMaxJumpLen = 16u;
inline constexpr float kGrammarSpecDefaultMinCumProb = 0.01f;

using GrammarStateId = std::uint32_t;
inline constexpr GrammarStateId kInvalidGrammarState =
    std::numeric_limits<GrammarStateId>::max();

// Dynamic env toggle: reads STRATA_GRAMMAR_SPEC_TREE on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool grammar_spec_tree_enabled() noexcept {
    return env_flag_enabled(kEnvGrammarSpecTree);
}

// Result of applying a compact vocabulary bitmask to a logits buffer.
struct GrammarMaskApplyResult {
    bool applied = false;
    bool fallback_all_zero = false;
    std::size_t effective_vocab = 0u;
    std::size_t allowed_count = 0u;
    std::size_t masked_count = 0u;
    std::size_t non_finite_sanitized = 0u;
};

// Compact uint32_t vocabulary bitmask (XGrammar-style word-level bitset).
class GrammarBitmask {
public:
    GrammarBitmask() noexcept = default;

    explicit GrammarBitmask(std::size_t vocab_size, bool initial_value = false)
        : vocab_size_(vocab_size),
          words_(words_for_vocab(vocab_size), initial_value ? 0xFFFFFFFFu : 0u) {
        if (initial_value) {
            mask_trailing_bits();
        }
    }

    static constexpr std::size_t words_for_vocab(std::size_t vocab_size) noexcept {
        return (vocab_size / 32u) + ((vocab_size % 32u) != 0u ? 1u : 0u);
    }

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_words() const noexcept { return words_.size(); }
    bool empty() const noexcept { return vocab_size_ == 0u; }
    const std::vector<std::uint32_t>& words() const noexcept { return words_; }

    void set(std::size_t token_id) noexcept {
        if (token_id >= vocab_size_) {
            return;
        }
        words_[token_id >> 5u] |= (std::uint32_t{1u} << (token_id & 31u));
    }

    void clear(std::size_t token_id) noexcept {
        if (token_id >= vocab_size_) {
            return;
        }
        words_[token_id >> 5u] &= ~(std::uint32_t{1u} << (token_id & 31u));
    }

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

    std::size_t popcount() const noexcept {
        std::size_t count = 0u;
        for (const std::uint32_t w : words_) {
            count += static_cast<std::size_t>(std::popcount(w));
        }
        return count;
    }

    std::size_t popcount_prefix(std::size_t limit) const noexcept {
        const std::size_t n = std::min(limit, vocab_size_);
        if (n == 0u) {
            return 0u;
        }
        const std::size_t full_words = n >> 5u;
        std::size_t count = 0u;
        for (std::size_t wi = 0u; wi < full_words; ++wi) {
            count += static_cast<std::size_t>(std::popcount(words_[wi]));
        }
        const std::size_t rem = n & 31u;
        if (rem != 0u) {
            const std::uint32_t mask = (std::uint32_t{1u} << rem) - 1u;
            count += static_cast<std::size_t>(std::popcount(words_[full_words] & mask));
        }
        return count;
    }

    bool any() const noexcept {
        for (const std::uint32_t w : words_) {
            if (w != 0u) {
                return true;
            }
        }
        return false;
    }

    // Returns the unique allowed token_id if popcount == 1, otherwise -1.
    std::int32_t single_allowed_token() const noexcept {
        std::int32_t found = -1;
        for (std::size_t wi = 0u; wi < words_.size(); ++wi) {
            const std::uint32_t w = words_[wi];
            if (w == 0u) {
                continue;
            }
            if (found != -1 || std::popcount(w) != 1) {
                return -1;
            }
            const std::size_t bit_idx = static_cast<std::size_t>(std::countr_zero(w));
            const std::size_t tok = (wi << 5u) | bit_idx;
            if (tok >= vocab_size_ ||
                tok > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                return -1;
            }
            found = static_cast<std::int32_t>(tok);
        }
        return found;
    }

    // Returns the smallest allowed token_id in [0, limit), or -1 if none.
    std::int32_t first_allowed_token(std::size_t limit) const noexcept {
        const std::size_t n = std::min(limit, vocab_size_);
        for (std::size_t wi = 0u; wi < words_.size(); ++wi) {
            const std::size_t base = wi << 5u;
            if (base >= n) {
                break;
            }
            std::uint32_t w = words_[wi];
            const std::size_t rem = n - base;
            if (rem < 32u) {
                w &= ((std::uint32_t{1u} << rem) - 1u);
            }
            if (w != 0u) {
                const std::size_t bit_idx = static_cast<std::size_t>(std::countr_zero(w));
                const std::size_t tok = base + bit_idx;
                if (tok > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                    return -1;
                }
                return static_cast<std::int32_t>(tok);
            }
        }
        return -1;
    }

    // Applies the bitmask in-place to logits[0..n).
    // Safety: if 0 tokens are allowed in [0, min(n, vocab_size)), leaves logits
    // untouched (except sanitizing NaN -> -inf if requested) and sets fallback_all_zero.
    GrammarMaskApplyResult apply_to_logits(float* logits, std::size_t n) const noexcept {
        GrammarMaskApplyResult res{};
        if (logits == nullptr || n == 0u || vocab_size_ == 0u) {
            res.fallback_all_zero = true;
            return res;
        }
        const std::size_t eff = std::min(n, vocab_size_);
        res.effective_vocab = eff;
        const std::size_t allowed = popcount_prefix(eff);
        res.allowed_count = allowed;

        if (allowed == 0u) {
            res.fallback_all_zero = true;
            return res;
        }

        const float neg_inf = -std::numeric_limits<float>::infinity();
        std::size_t masked = 0u;
        std::size_t sanitized = 0u;

        for (std::size_t wi = 0u; wi < words_.size(); ++wi) {
            const std::size_t base = wi << 5u;
            if (base >= eff) {
                break;
            }
            const std::size_t end = std::min(base + 32u, eff);
            const std::uint32_t w = words_[wi];

            if (w == 0u) {
                for (std::size_t i = base; i < end; ++i) {
                    logits[i] = neg_inf;
                }
                masked += (end - base);
                continue;
            }
            if (w == 0xFFFFFFFFu && (end - base) == 32u) {
                for (std::size_t i = base; i < end; ++i) {
                    if (std::isnan(logits[i])) {
                        logits[i] = neg_inf;
                        ++sanitized;
                    }
                }
                continue;
            }
            for (std::size_t i = base; i < end; ++i) {
                const bool allow = ((w >> (i - base)) & 1u) != 0u;
                if (!allow) {
                    logits[i] = neg_inf;
                    ++masked;
                } else if (std::isnan(logits[i])) {
                    logits[i] = neg_inf;
                    ++sanitized;
                }
            }
        }

        // Mask any trailing logits beyond vocab_size_.
        for (std::size_t i = eff; i < n; ++i) {
            logits[i] = neg_inf;
            ++masked;
        }

        res.applied = true;
        res.masked_count = masked;
        res.non_finite_sanitized = sanitized;
        return res;
    }

private:
    void mask_trailing_bits() noexcept {
        const std::size_t rem = vocab_size_ & 31u;
        if (rem != 0u && !words_.empty()) {
            words_.back() &= (std::uint32_t{1u} << rem) - 1u;
        }
    }

    std::size_t vocab_size_ = 0u;
    std::vector<std::uint32_t> words_;
};

// Result of SGLang-style Jump-Forward deterministic chain extraction.
struct JumpForwardChain {
    std::vector<std::int32_t> tokens;
    std::vector<GrammarStateId> states;  // State entered after each token
    GrammarStateId end_state = kInvalidGrammarState;
    bool hit_cycle = false;
    bool truncated_by_max_len = false;

    std::size_t length() const noexcept { return tokens.size(); }
    bool empty() const noexcept { return tokens.empty(); }
};

// Result of validating a candidate token sequence against the grammar FSM.
struct GrammarSequenceValidation {
    bool valid = false;
    GrammarStateId end_state = kInvalidGrammarState;
    std::size_t valid_prefix_len = 0u;
};

// Finite-state grammar machine with per-state XGrammar bitmasks and transitions.
class GrammarFSM {
public:
    GrammarFSM() noexcept = default;

    explicit GrammarFSM(std::size_t vocab_size) : vocab_size_(vocab_size) {}

    std::size_t vocab_size() const noexcept { return vocab_size_; }
    std::size_t num_states() const noexcept { return states_.size(); }

    GrammarStateId add_state(bool accepting = false) {
        const auto id = static_cast<GrammarStateId>(states_.size());
        State s{};
        s.bitmask = GrammarBitmask(vocab_size_, false);
        s.accepting = accepting;
        states_.push_back(std::move(s));
        return id;
    }

    void set_accepting(GrammarStateId state, bool accepting) {
        if (state < states_.size()) {
            states_[state].accepting = accepting;
        }
    }

    bool is_valid_state(GrammarStateId state) const noexcept {
        return state < states_.size();
    }

    bool is_accepting(GrammarStateId state) const noexcept {
        return state < states_.size() && states_[state].accepting;
    }

    bool add_transition(GrammarStateId from_state,
                        std::int32_t token_id,
                        GrammarStateId to_state) {
        if (from_state >= states_.size() || to_state >= states_.size()) {
            return false;
        }
        if (token_id < 0 || static_cast<std::size_t>(token_id) >= vocab_size_) {
            return false;
        }
        states_[from_state].bitmask.set(static_cast<std::size_t>(token_id));
        states_[from_state].transitions[token_id] = to_state;
        return true;
    }

    const GrammarBitmask* bitmask_for_state(GrammarStateId state) const noexcept {
        if (state >= states_.size()) {
            return nullptr;
        }
        return &states_[state].bitmask;
    }

    bool is_token_allowed(GrammarStateId state, std::int32_t token_id) const noexcept {
        if (state >= states_.size() || token_id < 0) {
            return false;
        }
        return states_[state].bitmask.test(static_cast<std::size_t>(token_id));
    }

    GrammarStateId transition(GrammarStateId state, std::int32_t token_id) const noexcept {
        if (state >= states_.size()) {
            return kInvalidGrammarState;
        }
        const auto& trans = states_[state].transitions;
        const auto it = trans.find(token_id);
        if (it == trans.end()) {
            return kInvalidGrammarState;
        }
        return it->second;
    }

    // If `state` has exactly one legal outgoing token transition (and is not
    // stopped by an accepting boundary), returns {token_id, next_state}.
    std::optional<std::pair<std::int32_t, GrammarStateId>>
    single_forced_transition(GrammarStateId state,
                             bool stop_at_accepting = true) const noexcept {
        if (state >= states_.size()) {
            return std::nullopt;
        }
        const State& st = states_[state];
        if (stop_at_accepting && st.accepting) {
            return std::nullopt;
        }
        const std::int32_t tok = st.bitmask.single_allowed_token();
        if (tok < 0) {
            return std::nullopt;
        }
        const auto it = st.transitions.find(tok);
        if (it == st.transitions.end()) {
            return std::nullopt;
        }
        return std::make_pair(tok, it->second);
    }

    // Extracts a deterministic single-token Jump-Forward chain starting from `start_state`,
    // capped at `max_jump_len`, with cycle detection and accepting-state boundary safety.
    JumpForwardChain extract_jump_forward_chain(GrammarStateId start_state,
                                                std::size_t max_jump_len,
                                                bool stop_at_accepting = true) const {
        JumpForwardChain chain{};
        chain.end_state = start_state;

        if (!is_valid_state(start_state) || max_jump_len == 0u) {
            return chain;
        }

        // Small flat visited list (fast for typical max_jump_len <= 32).
        std::vector<GrammarStateId> visited;
        visited.reserve(std::min<std::size_t>(max_jump_len + 1u, 64u));
        visited.push_back(start_state);

        GrammarStateId cur = start_state;
        while (chain.tokens.size() < max_jump_len) {
            const auto forced = single_forced_transition(cur, stop_at_accepting);
            if (!forced.has_value()) {
                break;
            }
            const std::int32_t tok = forced->first;
            const GrammarStateId next_state = forced->second;

            // Cycle detection: stop before repeating any visited state.
            if (std::find(visited.begin(), visited.end(), next_state) != visited.end()) {
                chain.hit_cycle = true;
                break;
            }

            chain.tokens.push_back(tok);
            chain.states.push_back(next_state);
            visited.push_back(next_state);
            cur = next_state;
            chain.end_state = cur;
        }

        if (chain.tokens.size() == max_jump_len && !chain.hit_cycle) {
            if (single_forced_transition(cur, stop_at_accepting).has_value()) {
                chain.truncated_by_max_len = true;
            }
        }
        return chain;
    }

    // Validates that every token in `tokens` is legal and transitions cleanly from `start_state`.
    GrammarSequenceValidation validate_sequence(GrammarStateId start_state,
                                                const std::vector<std::int32_t>& tokens) const noexcept {
        GrammarSequenceValidation out{};
        out.end_state = start_state;
        if (!is_valid_state(start_state)) {
            return out;
        }
        if (tokens.empty()) {
            out.valid = true;
            return out;
        }
        GrammarStateId cur = start_state;
        for (std::size_t i = 0u; i < tokens.size(); ++i) {
            const std::int32_t tok = tokens[i];
            if (!is_token_allowed(cur, tok)) {
                out.valid = false;
                out.valid_prefix_len = i;
                out.end_state = cur;
                return out;
            }
            const GrammarStateId next = transition(cur, tok);
            if (next == kInvalidGrammarState) {
                out.valid = false;
                out.valid_prefix_len = i;
                out.end_state = cur;
                return out;
            }
            cur = next;
        }
        out.valid = true;
        out.valid_prefix_len = tokens.size();
        out.end_state = cur;
        return out;
    }

private:
    struct State {
        GrammarBitmask bitmask;
        std::unordered_map<std::int32_t, GrammarStateId> transitions;
        bool accepting = false;
    };

    std::size_t vocab_size_ = 0u;
    std::vector<State> states_;
};

// Lightweight bounded Lookahead N-Gram continuation pool keyed by leading token.
class GrammarLookaheadPool {
public:
    explicit GrammarLookaheadPool(std::size_t max_ngrams_per_token = 8u,
                                  std::size_t max_keys = 1024u)
        : max_ngrams_per_token_(std::max<std::size_t>(1u, max_ngrams_per_token)),
          max_keys_(std::max<std::size_t>(1u, max_keys)) {}

    // Inserts an N-gram [lead_token, cont_0, cont_1, ...] into the pool (LRU per key).
    void insert_ngram(const std::vector<std::int32_t>& ngram) {
        if (ngram.size() < 2u) {
            return;
        }
        const std::int32_t lead = ngram[0];
        std::vector<std::int32_t> cont(ngram.begin() + 1, ngram.end());
        insert_continuation(lead, std::move(cont));
    }

    void insert_continuation(std::int32_t lead_token, std::vector<std::int32_t> continuation) {
        if (continuation.empty()) {
            return;
        }
        auto it = buckets_.find(lead_token);
        if (it == buckets_.end()) {
            if (buckets_.size() >= max_keys_ && !key_lru_.empty()) {
                const std::int32_t evict_key = key_lru_.back();
                key_lru_.pop_back();
                buckets_.erase(evict_key);
            }
            key_lru_.push_front(lead_token);
            Bucket b{};
            b.key_lru_it = key_lru_.begin();
            b.continuations.push_front(std::move(continuation));
            buckets_.emplace(lead_token, std::move(b));
            return;
        }

        // Promote key to MRU.
        key_lru_.splice(key_lru_.begin(), key_lru_, it->second.key_lru_it);
        auto& list = it->second.continuations;
        for (auto cit = list.begin(); cit != list.end(); ++cit) {
            if (*cit == continuation) {
                list.splice(list.begin(), list, cit);
                return;
            }
        }
        list.push_front(std::move(continuation));
        if (list.size() > max_ngrams_per_token_) {
            list.pop_back();
        }
    }

    std::vector<std::vector<std::int32_t>> query(std::int32_t lead_token,
                                                 std::size_t max_results) const {
        std::vector<std::vector<std::int32_t>> out;
        if (max_results == 0u) {
            return out;
        }
        const auto it = buckets_.find(lead_token);
        if (it == buckets_.end()) {
            return out;
        }
        for (const auto& cont : it->second.continuations) {
            out.push_back(cont);
            if (out.size() >= max_results) {
                break;
            }
        }
        return out;
    }

    std::size_t num_keys() const noexcept { return buckets_.size(); }
    void clear() noexcept {
        buckets_.clear();
        key_lru_.clear();
    }

private:
    struct Bucket {
        std::list<std::int32_t>::iterator key_lru_it;
        std::list<std::vector<std::int32_t>> continuations;
    };

    std::size_t max_ngrams_per_token_ = 8u;
    std::size_t max_keys_ = 1024u;
    std::list<std::int32_t> key_lru_;
    std::unordered_map<std::int32_t, Bucket> buckets_;
};

// Origin of a node inside the Grammar-Guided SpecTree.
enum class GrammarSpecNodeSource : std::uint8_t {
    Root = 0u,
    DraftBeam = 1u,
    LookaheadInjected = 2u,
};

struct GrammarSpecTreeConfig {
    std::size_t max_depth = kGrammarSpecDefaultMaxDepth;
    std::size_t max_nodes = kGrammarSpecDefaultMaxNodes;            // Hard-capped at <= 64
    std::size_t top_b_per_level = kGrammarSpecDefaultTopBPerLevel;  // Top-B legal children per level
    std::size_t max_jump_len = kGrammarSpecDefaultMaxJumpLen;       // Max Jump-Forward tokens per macro-edge
    float min_cum_prob = kGrammarSpecDefaultMinCumProb;             // Confidence pruning threshold
    bool enable_jump_forward = true;
    bool enable_lookahead_injection = true;
    bool stop_jump_at_accepting = true;
    std::size_t max_lookahead_candidates = 8u;
};

struct GrammarSpecTreeNode {
    std::int32_t token_id = -1;                  // Primary token (root = last accepted token)
    std::vector<std::int32_t> jump_tokens;       // Zero-cost Jump-Forward forced tokens on this macro-edge
    std::int32_t parent_idx = -1;                // -1 for root (index 0)
    std::uint32_t depth = 0u;                    // Tree depth (Jump-Forward does NOT add depth)
    std::int32_t start_token_offset = 0;         // Token offset of `token_id` from root
    GrammarStateId entry_grammar_state = kInvalidGrammarState;  // State right after `token_id`
    GrammarStateId grammar_state = kInvalidGrammarState;        // State after `token_id` + `jump_tokens`
    float token_log_prob = 0.0f;                 // Constrained log q(token_id | parent)
    float cum_log_prob = 0.0f;                   // Cumulative log-probability from root
    float cum_prob = 1.0f;                       // exp(cum_log_prob) in [0, 1]
    std::uint64_t ancestor_mask = 0ULL;          // Bit j set iff node j is an ancestor or self
    GrammarSpecNodeSource source = GrammarSpecNodeSource::Root;

    // Number of tokens contributed by this node (1 + jump_tokens.size() for non-root; 0 for root).
    std::size_t macro_token_count() const noexcept {
        return (parent_idx < 0) ? 0u : (1u + jump_tokens.size());
    }

    // Offset of the last token produced by this node (0 for root).
    std::int32_t end_token_offset() const noexcept {
        return (parent_idx < 0)
                   ? 0
                   : static_cast<std::int32_t>(start_token_offset +
                                               static_cast<std::int32_t>(jump_tokens.size()));
    }
};

struct GrammarSpecTreeStats {
    std::size_t draft_candidates_evaluated = 0u;
    std::size_t draft_candidates_masked_by_grammar = 0u;
    std::size_t pruned_low_confidence = 0u;
    std::size_t pruned_level_beam = 0u;
    std::size_t pruned_node_budget = 0u;
    std::size_t jump_forward_edges_created = 0u;
    std::size_t jump_forward_tokens_compressed = 0u;
    std::size_t jump_forward_cycles_detected = 0u;
    std::size_t lookahead_candidates_tested = 0u;
    std::size_t lookahead_candidates_rejected_grammar = 0u;
    std::size_t lookahead_candidates_injected = 0u;
    std::size_t lookahead_nodes_added = 0u;
    std::size_t all_masked_fallbacks = 0u;
    std::size_t non_finite_logits_sanitized = 0u;
    std::uint32_t max_reached_depth = 0u;
};

struct GrammarSpecTree {
    std::vector<GrammarSpecTreeNode> nodes;
    std::vector<std::vector<std::int32_t>> children;
    GrammarSpecTreeStats stats{};

    std::size_t num_nodes() const noexcept { return nodes.size(); }
    bool empty() const noexcept { return nodes.empty(); }

    bool can_attend(std::size_t query_node, std::size_t key_node) const noexcept {
        if (query_node >= nodes.size() || key_node >= nodes.size() ||
            key_node >= kGrammarSpecMaxTreeNodes) {
            return false;
        }
        return ((nodes[query_node].ancestor_mask >> key_node) & 1ULL) != 0ULL;
    }

    // Reconstructs the full token sequence from root (exclusive) through `node_idx` (inclusive),
    // including all Jump-Forward macro-edge tokens along the path.
    std::vector<std::int32_t> path_tokens(std::size_t node_idx) const {
        if (node_idx >= nodes.size()) {
            return {};
        }
        std::vector<std::size_t> chain;
        std::int32_t cur = static_cast<std::int32_t>(node_idx);
        while (cur > 0 && static_cast<std::size_t>(cur) < nodes.size() &&
               chain.size() < nodes.size()) {
            chain.push_back(static_cast<std::size_t>(cur));
            cur = nodes[static_cast<std::size_t>(cur)].parent_idx;
        }
        std::reverse(chain.begin(), chain.end());

        std::vector<std::int32_t> out;
        for (const std::size_t idx : chain) {
            const auto& nd = nodes[idx];
            out.push_back(nd.token_id);
            out.insert(out.end(), nd.jump_tokens.begin(), nd.jump_tokens.end());
        }
        return out;
    }

    // Row-major N x N causal tree attention mask (1 = attend, 0 = masked).
    std::vector<std::uint8_t> build_dense_mask() const {
        const std::size_t n = nodes.size();
        if (n == 0u || n > kGrammarSpecMaxTreeNodes) {
            return {};
        }
        std::vector<std::uint8_t> mask(n * n, 0u);
        for (std::size_t i = 0u; i < n; ++i) {
            const std::uint64_t bits = nodes[i].ancestor_mask;
            for (std::size_t j = 0u; j < n; ++j) {
                mask[i * n + j] = static_cast<std::uint8_t>((bits >> j) & 1ULL);
            }
        }
        return mask;
    }
};

// Deterministic, NaN/Inf-safe greedy argmax under a grammar bitmask.
// Falls back to unmasked finite argmax if bitmask is null or all-zero in range.
// Ties break toward the smallest token_id.
struct MaskedGreedyResult {
    std::int32_t token_id = -1;
    bool fallback_all_zero = false;
    std::size_t non_finite_sanitized = 0u;
};

inline MaskedGreedyResult masked_greedy_argmax(const std::vector<float>& logits,
                                               const GrammarBitmask* mask) noexcept {
    MaskedGreedyResult res{};
    const std::size_t n = logits.size();
    if (n == 0u) {
        res.fallback_all_zero = true;
        return res;
    }

    const bool use_mask = (mask != nullptr && !mask->empty() && mask->popcount_prefix(n) > 0u);
    if (mask != nullptr && !use_mask) {
        res.fallback_all_zero = true;
    }

    const std::size_t max_i32 =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    const std::size_t limit =
        std::min(use_mask ? std::min(n, mask->vocab_size()) : n, max_i32);
    std::int32_t best_tok = -1;
    float best_val = -std::numeric_limits<float>::infinity();
    bool have_best = false;

    for (std::size_t i = 0u; i < limit; ++i) {
        if (use_mask && !mask->test(i)) {
            continue;
        }
        const float v = logits[i];
        if (std::isnan(v)) {
            ++res.non_finite_sanitized;
            continue;
        }
        if (!have_best || v > best_val) {
            best_val = v;
            best_tok = static_cast<std::int32_t>(i);
            have_best = true;
        }
    }

    // If every allowed token had NaN logit, deterministically pick the smallest allowed token.
    if (!have_best) {
        if (use_mask) {
            best_tok = mask->first_allowed_token(limit);
        } else {
            best_tok = 0;
        }
    }

    res.token_id = best_tok;
    return res;
}

// Builder implementing:
//   - Pre-Expansion Grammar Masking (XGrammar bitmask before Top-B selection)
//   - Zero-Cost Jump-Forward Macro-Edge Compression (SGLang compressed FSM)
//   - EAGLE-3 Dynamic Confidence-Pruned Tree Expansion
//   - Grammar-Filtered Lookahead N-Gram Injection
class GrammarGuidedSpecTreeBuilder {
public:
    using DraftLogitsFn = std::function<std::vector<float>(const std::vector<std::int32_t>& prefix)>;

    explicit GrammarGuidedSpecTreeBuilder(GrammarSpecTreeConfig config = {})
        : config_(sanitize_config(config)) {}

    const GrammarSpecTreeConfig& config() const noexcept { return config_; }

    // Builds a grammar-guided speculative tree from `root_token` / `root_state`.
    // `draft_logits_fn(prefix)` returns raw draft model logits given the full prefix
    // (including `base_prefix` + path tokens from root).
    GrammarSpecTree build(std::int32_t root_token,
                          GrammarStateId root_state,
                          const GrammarFSM& fsm,
                          const std::vector<std::int32_t>& base_prefix,
                          const DraftLogitsFn& draft_logits_fn,
                          const GrammarLookaheadPool* lookahead_pool = nullptr) const {
        GrammarSpecTree tree{};
        if (!fsm.is_valid_state(root_state)) {
            return tree;
        }

        const std::size_t max_nodes = config_.max_nodes;  // Guaranteed in [1, 64]

        // Create root node (index 0).
        GrammarSpecTreeNode root{};
        root.token_id = root_token;
        root.parent_idx = -1;
        root.depth = 0u;
        root.start_token_offset = 0;
        root.entry_grammar_state = root_state;
        root.grammar_state = root_state;
        root.token_log_prob = 0.0f;
        root.cum_log_prob = 0.0f;
        root.cum_prob = 1.0f;
        root.ancestor_mask = 1ULL;  // Self bit 0
        root.source = GrammarSpecNodeSource::Root;

        tree.nodes.push_back(std::move(root));
        tree.children.emplace_back();

        if (max_nodes <= 1u || config_.max_depth == 0u) {
            return tree;
        }

        // Level-by-level EAGLE-3 dynamic beam expansion with pre-expansion grammar masking.
        std::vector<std::size_t> frontier = {0u};

        for (std::uint32_t depth = 1u;
             depth <= config_.max_depth && !frontier.empty() && tree.nodes.size() < max_nodes;
             ++depth) {
            struct PendingCandidate {
                std::size_t parent_idx = 0u;
                std::int32_t token_id = -1;
                GrammarStateId entry_state = kInvalidGrammarState;
                float token_log_prob = -std::numeric_limits<float>::infinity();
                float cum_log_prob = -std::numeric_limits<float>::infinity();
                float cum_prob = 0.0f;
            };

            std::vector<PendingCandidate> level_candidates;

            for (const std::size_t parent_idx : frontier) {
                const GrammarSpecTreeNode& parent = tree.nodes[parent_idx];
                const GrammarStateId p_state = parent.grammar_state;
                const GrammarBitmask* mask = fsm.bitmask_for_state(p_state);
                if (mask == nullptr) {
                    continue;
                }

                // Construct full prefix for draft model evaluation.
                std::vector<std::int32_t> full_prefix = base_prefix;
                const auto path = tree.path_tokens(parent_idx);
                full_prefix.insert(full_prefix.end(), path.begin(), path.end());

                std::vector<float> logits = draft_logits_fn ? draft_logits_fn(full_prefix)
                                                            : std::vector<float>{};
                if (logits.empty()) {
                    continue;
                }

                // Pre-Expansion Grammar Masking: apply compact bitmask BEFORE selecting top-B.
                const GrammarMaskApplyResult apply_res =
                    mask->apply_to_logits(logits.data(), logits.size());
                tree.stats.non_finite_logits_sanitized += apply_res.non_finite_sanitized;

                if (apply_res.fallback_all_zero) {
                    ++tree.stats.all_masked_fallbacks;
                    // Strict grammar safety: never insert grammar-invalid nodes into the tree.
                    continue;
                }

                tree.stats.draft_candidates_evaluated += apply_res.effective_vocab;
                tree.stats.draft_candidates_masked_by_grammar += apply_res.masked_count;

                // Collect all grammar-legal tokens and compute log-softmax over legal support.
                struct LegalLogit {
                    std::int32_t token_id = -1;
                    float logit = -std::numeric_limits<float>::infinity();
                    bool is_pos_inf = false;
                };
                std::vector<LegalLogit> legal;
                legal.reserve(apply_res.allowed_count);

                float max_finite = -std::numeric_limits<float>::infinity();
                std::size_t pos_inf_count = 0u;

                for (std::size_t tok = 0u; tok < apply_res.effective_vocab; ++tok) {
                    if (!mask->test(tok)) {
                        continue;
                    }
                    const GrammarStateId next_st =
                        fsm.transition(p_state, static_cast<std::int32_t>(tok));
                    if (next_st == kInvalidGrammarState) {
                        continue;
                    }
                    float v = logits[tok];
                    if (std::isnan(v)) {
                        ++tree.stats.non_finite_logits_sanitized;
                        v = -std::numeric_limits<float>::infinity();
                    }
                    if (std::isinf(v) && v > 0.0f) {
                        ++tree.stats.non_finite_logits_sanitized;
                        ++pos_inf_count;
                        legal.push_back({static_cast<std::int32_t>(tok), v, true});
                    } else {
                        if (std::isfinite(v) && v > max_finite) {
                            max_finite = v;
                        }
                        legal.push_back({static_cast<std::int32_t>(tok), v, false});
                    }
                }

                if (legal.empty()) {
                    continue;
                }

                // Compute numerically stable constrained log-probabilities.
                double sum_exp = 0.0;
                const bool have_finite = std::isfinite(max_finite);
                if (pos_inf_count == 0u && have_finite) {
                    for (const auto& item : legal) {
                        if (std::isfinite(item.logit)) {
                            sum_exp += std::exp(static_cast<double>(item.logit) -
                                                static_cast<double>(max_finite));
                        }
                    }
                }
                const double log_z =
                    (pos_inf_count == 0u && have_finite && sum_exp > 0.0)
                        ? (static_cast<double>(max_finite) + std::log(sum_exp))
                        : 0.0;

                // Sort legal tokens descending by logit (tie-break by smallest token_id).
                std::sort(legal.begin(), legal.end(),
                          [](const LegalLogit& a, const LegalLogit& b) {
                              if (a.is_pos_inf != b.is_pos_inf) {
                                  return a.is_pos_inf;
                              }
                              if (a.logit != b.logit) {
                                  return a.logit > b.logit;
                              }
                              return a.token_id < b.token_id;
                          });

                const std::size_t per_parent_keep =
                    std::min(legal.size(), config_.top_b_per_level);

                for (std::size_t k = 0u; k < per_parent_keep; ++k) {
                    const auto& item = legal[k];
                    float lp = 0.0f;
                    if (pos_inf_count > 0u) {
                        lp = item.is_pos_inf
                                 ? static_cast<float>(-std::log(static_cast<double>(pos_inf_count)))
                                 : -std::numeric_limits<float>::infinity();
                    } else if (have_finite) {
                        if (std::isfinite(item.logit)) {
                            lp = static_cast<float>(static_cast<double>(item.logit) - log_z);
                            if (lp > 0.0f) {
                                lp = 0.0f;
                            }
                        } else {
                            lp = -std::numeric_limits<float>::infinity();
                        }
                    } else {
                        // Uniform fallback only if ALL legal logits were -inf/NaN.
                        lp = static_cast<float>(-std::log(static_cast<double>(legal.size())));
                    }

                    const float cum_lp = parent.cum_log_prob + lp;
                    const float cum_p =
                        std::isfinite(cum_lp)
                            ? static_cast<float>(std::exp(static_cast<double>(cum_lp)))
                            : 0.0f;

                    // Keep the top-1 legal candidate even if below min_cum_prob when legal.size() == 1
                    // (forced grammar transition), otherwise apply confidence pruning.
                    if (cum_p < config_.min_cum_prob && legal.size() > 1u) {
                        ++tree.stats.pruned_low_confidence;
                        continue;
                    }

                    const GrammarStateId entry_st = fsm.transition(p_state, item.token_id);
                    level_candidates.push_back(PendingCandidate{
                        parent_idx, item.token_id, entry_st, lp, cum_lp, cum_p});
                }
            }

            if (level_candidates.empty()) {
                break;
            }

            // Global Top-B selection across the level by cumulative probability.
            std::sort(level_candidates.begin(), level_candidates.end(),
                      [](const PendingCandidate& a, const PendingCandidate& b) {
                          if (a.cum_log_prob != b.cum_log_prob) {
                              return a.cum_log_prob > b.cum_log_prob;
                          }
                          if (a.parent_idx != b.parent_idx) {
                              return a.parent_idx < b.parent_idx;
                          }
                          return a.token_id < b.token_id;
                      });

            const std::size_t beam_cap = std::min(level_candidates.size(), config_.top_b_per_level);
            if (level_candidates.size() > beam_cap) {
                tree.stats.pruned_level_beam += (level_candidates.size() - beam_cap);
            }

            std::vector<std::size_t> next_frontier;
            next_frontier.reserve(beam_cap);

            for (std::size_t i = 0u; i < beam_cap; ++i) {
                if (tree.nodes.size() >= max_nodes) {
                    tree.stats.pruned_node_budget += (beam_cap - i);
                    break;
                }
                const auto& cand = level_candidates[i];
                const std::size_t new_idx = append_node_with_jump_forward(
                    tree, fsm, cand.parent_idx, cand.token_id, cand.entry_state,
                    cand.token_log_prob, cand.cum_log_prob, cand.cum_prob,
                    GrammarSpecNodeSource::DraftBeam);
                next_frontier.push_back(new_idx);
            }

            frontier = std::move(next_frontier);
        }

        // Phase 2: Grammar-Filtered Lookahead Injection into any remaining tree slots.
        if (config_.enable_lookahead_injection && lookahead_pool != nullptr &&
            tree.nodes.size() < max_nodes) {
            inject_lookahead_candidates(tree, fsm, *lookahead_pool, max_nodes);
        }

        return tree;
    }

private:
    static GrammarSpecTreeConfig sanitize_config(GrammarSpecTreeConfig cfg) noexcept {
        cfg.max_nodes = std::clamp<std::size_t>(cfg.max_nodes, 1u, kGrammarSpecMaxTreeNodes);
        cfg.top_b_per_level = std::max<std::size_t>(1u, cfg.top_b_per_level);
        if (!std::isfinite(cfg.min_cum_prob) || cfg.min_cum_prob < 0.0f) {
            cfg.min_cum_prob = 0.0f;
        } else if (cfg.min_cum_prob > 1.0f) {
            cfg.min_cum_prob = 1.0f;
        }
        return cfg;
    }

    // Appends a grammar-legal child node and compresses any deterministic Jump-Forward
    // chain into a zero-cost macro-edge on that node (without increasing depth).
    std::size_t append_node_with_jump_forward(GrammarSpecTree& tree,
                                              const GrammarFSM& fsm,
                                              std::size_t parent_idx,
                                              std::int32_t token_id,
                                              GrammarStateId entry_state,
                                              float token_log_prob,
                                              float cum_log_prob,
                                              float cum_prob,
                                              GrammarSpecNodeSource source) const {
        const std::size_t new_idx = tree.nodes.size();
        const GrammarSpecTreeNode& parent = tree.nodes[parent_idx];

        GrammarSpecTreeNode node{};
        node.token_id = token_id;
        node.parent_idx = static_cast<std::int32_t>(parent_idx);
        node.depth = parent.depth + 1u;
        node.start_token_offset = parent.end_token_offset() + 1;
        node.entry_grammar_state = entry_state;
        node.grammar_state = entry_state;
        node.token_log_prob = token_log_prob;
        node.cum_log_prob = cum_log_prob;
        node.cum_prob = cum_prob;
        node.ancestor_mask = parent.ancestor_mask | (1ULL << new_idx);
        node.source = source;

        if (config_.enable_jump_forward && config_.max_jump_len > 0u) {
            const JumpForwardChain chain = fsm.extract_jump_forward_chain(
                entry_state, config_.max_jump_len, config_.stop_jump_at_accepting);
            if (chain.hit_cycle) {
                ++tree.stats.jump_forward_cycles_detected;
            }
            if (!chain.empty()) {
                node.jump_tokens = chain.tokens;
                node.grammar_state = chain.end_state;
                ++tree.stats.jump_forward_edges_created;
                tree.stats.jump_forward_tokens_compressed += chain.tokens.size();
            }
        }

        if (node.depth > tree.stats.max_reached_depth) {
            tree.stats.max_reached_depth = node.depth;
        }

        tree.nodes.push_back(std::move(node));
        tree.children.emplace_back();
        tree.children[parent_idx].push_back(static_cast<std::int32_t>(new_idx));
        return new_idx;
    }

    // Finds an existing direct child of `parent_idx` with `token_id`, or -1 if absent.
    static std::int32_t find_child(const GrammarSpecTree& tree,
                                   std::size_t parent_idx,
                                   std::int32_t token_id) noexcept {
        for (const std::int32_t c_idx : tree.children[parent_idx]) {
            if (tree.nodes[static_cast<std::size_t>(c_idx)].token_id == token_id) {
                return c_idx;
            }
        }
        return -1;
    }

    // Injects grammar-valid Lookahead N-gram continuations into unused tree slots.
    void inject_lookahead_candidates(GrammarSpecTree& tree,
                                     const GrammarFSM& fsm,
                                     const GrammarLookaheadPool& pool,
                                     std::size_t max_nodes) const {
        const std::int32_t root_token = tree.nodes[0].token_id;
        const GrammarStateId root_state = tree.nodes[0].grammar_state;
        const auto candidates = pool.query(root_token, config_.max_lookahead_candidates);

        for (const auto& cont : candidates) {
            if (tree.nodes.size() >= max_nodes) {
                break;
            }
            ++tree.stats.lookahead_candidates_tested;

            // Strict Grammar Filtering: EVERY token in the continuation must pass the FSM.
            const GrammarSequenceValidation val = fsm.validate_sequence(root_state, cont);
            if (!val.valid) {
                ++tree.stats.lookahead_candidates_rejected_grammar;
                continue;
            }

            // Walk the continuation from root, reusing existing matching nodes/macro-edges
            // and inserting new LookaheadInjected nodes into free slots.
            std::size_t cur_node = 0u;
            std::size_t pos = 0u;
            bool added_any = false;

            while (pos < cont.size() && tree.nodes.size() < max_nodes) {
                const std::int32_t tok = cont[pos];
                const GrammarStateId cur_state = tree.nodes[cur_node].grammar_state;
                if (!fsm.is_token_allowed(cur_state, tok)) {
                    break;
                }

                const std::int32_t existing = find_child(tree, cur_node, tok);
                if (existing >= 0) {
                    const auto& ex_node = tree.nodes[static_cast<std::size_t>(existing)];
                    ++pos;
                    // Verify continuation aligns with the existing node's jump_tokens.
                    bool aligned = true;
                    for (const std::int32_t jt : ex_node.jump_tokens) {
                        if (pos >= cont.size() || cont[pos] != jt) {
                            aligned = false;
                            break;
                        }
                        ++pos;
                    }
                    if (!aligned) {
                        break;
                    }
                    cur_node = static_cast<std::size_t>(existing);
                    continue;
                }

                // Respect max_depth for newly inserted nodes.
                if (tree.nodes[cur_node].depth >= config_.max_depth) {
                    break;
                }

                const GrammarStateId next_st = fsm.transition(cur_state, tok);
                if (next_st == kInvalidGrammarState) {
                    break;
                }

                const std::size_t new_idx = append_node_with_jump_forward(
                    tree, fsm, cur_node, tok, next_st,
                    /*token_log_prob=*/0.0f,
                    /*cum_log_prob=*/tree.nodes[cur_node].cum_log_prob,
                    /*cum_prob=*/tree.nodes[cur_node].cum_prob,
                    GrammarSpecNodeSource::LookaheadInjected);

                ++tree.stats.lookahead_nodes_added;
                added_any = true;
                ++pos;

                // Advance `pos` past any jump_tokens that were auto-compressed into `new_idx`.
                const auto& created = tree.nodes[new_idx];
                bool aligned = true;
                for (const std::int32_t jt : created.jump_tokens) {
                    if (pos >= cont.size() || cont[pos] != jt) {
                        aligned = false;
                        break;
                    }
                    ++pos;
                }
                if (!aligned) {
                    break;
                }
                cur_node = new_idx;
            }

            if (added_any) {
                ++tree.stats.lookahead_candidates_injected;
            }
        }
    }

    GrammarSpecTreeConfig config_;
};

// Result of provably lossless constrained greedy tree verification.
struct ConstrainedTreeVerifyResult {
    std::vector<std::int32_t> accepted_tokens;    // Matched draft + Jump-Forward + bonus token
    std::vector<std::size_t> accepted_node_path;  // Tree node indices accepted (starts with 0)
    GrammarStateId final_grammar_state = kInvalidGrammarState;
    std::size_t draft_tokens_accepted = 0u;       // Matched tree primary tokens
    std::size_t jump_forward_tokens_accepted = 0u;// Forced macro-edge tokens accepted
    bool has_bonus_token = false;
    std::size_t all_masked_fallbacks = 0u;
    std::size_t non_finite_logits_sanitized = 0u;
};

// Provably lossless constrained greedy verification against precomputed per-node target logits.
// `node_target_logits[i]` holds the target model's raw logits after consuming the prefix up to
// the end of node `i` (including `node[i].token_id` and `node[i].jump_tokens`).
//
// Mathematical guarantee:
//   Every accepted token equals the exact constrained autoregressive greedy token
//   argmax(mask(state) * target_logits(prefix)), achieving Delta-KLD = 0.000.
inline ConstrainedTreeVerifyResult verify_constrained_tree_greedy(
    const GrammarSpecTree& tree,
    const GrammarFSM& fsm,
    GrammarStateId root_state,
    const std::vector<std::vector<float>>& node_target_logits) {
    ConstrainedTreeVerifyResult result{};
    result.final_grammar_state = root_state;

    if (tree.empty() || !fsm.is_valid_state(root_state) ||
        tree.children.size() < tree.num_nodes() ||
        node_target_logits.size() < tree.num_nodes()) {
        return result;
    }

    std::size_t cur_node = 0u;
    std::size_t steps = 0u;
    GrammarStateId cur_state = root_state;
    result.accepted_node_path.push_back(0u);

    while (cur_node < tree.num_nodes() && steps < tree.num_nodes()) {
        ++steps;
        const GrammarBitmask* mask = fsm.bitmask_for_state(cur_state);
        const MaskedGreedyResult greedy =
            masked_greedy_argmax(node_target_logits[cur_node], mask);
        if (greedy.fallback_all_zero) {
            ++result.all_masked_fallbacks;
        }
        result.non_finite_logits_sanitized += greedy.non_finite_sanitized;

        if (greedy.token_id < 0) {
            break;
        }

        // Look for a child node whose primary token matches the exact constrained greedy token.
        std::int32_t matched_child = -1;
        for (const std::int32_t c_idx : tree.children[cur_node]) {
            if (c_idx < 0 || static_cast<std::size_t>(c_idx) >= tree.num_nodes()) {
                continue;
            }
            if (tree.nodes[static_cast<std::size_t>(c_idx)].token_id == greedy.token_id) {
                matched_child = c_idx;
                break;
            }
        }

        if (matched_child < 0) {
            // No matching child: emit exact constrained greedy bonus token and finish verify step.
            result.accepted_tokens.push_back(greedy.token_id);
            result.has_bonus_token = true;
            const GrammarStateId next_st = fsm.transition(cur_state, greedy.token_id);
            if (next_st != kInvalidGrammarState) {
                cur_state = next_st;
            }
            break;
        }

        const auto& child = tree.nodes[static_cast<std::size_t>(matched_child)];
        result.accepted_tokens.push_back(child.token_id);
        ++result.draft_tokens_accepted;
        result.accepted_node_path.push_back(static_cast<std::size_t>(matched_child));

        const GrammarStateId after_primary = fsm.transition(cur_state, child.token_id);
        if (after_primary == kInvalidGrammarState) {
            break;
        }
        cur_state = after_primary;

        // Accept every Jump-Forward forced token on this macro-edge (each has popcount == 1
        // in the grammar bitmask, so constrained greedy decoding is provably forced to emit it).
        bool jump_ok = true;
        for (const std::int32_t jt : child.jump_tokens) {
            const auto forced = fsm.single_forced_transition(cur_state, /*stop_at_accepting=*/false);
            if (!forced.has_value() || forced->first != jt) {
                jump_ok = false;
                break;
            }
            result.accepted_tokens.push_back(jt);
            ++result.jump_forward_tokens_accepted;
            cur_state = forced->second;
        }
        if (!jump_ok) {
            break;
        }

        cur_node = static_cast<std::size_t>(matched_child);
    }

    result.final_grammar_state = cur_state;
    return result;
}

// Callback-based overload of `verify_constrained_tree_greedy`: evaluates `target_logits_fn`
// on the exact prefix of each tree node and delegates to the batch verifier.
inline ConstrainedTreeVerifyResult verify_constrained_tree_greedy(
    const GrammarSpecTree& tree,
    const GrammarFSM& fsm,
    GrammarStateId root_state,
    const std::vector<std::int32_t>& base_prefix,
    const std::function<std::vector<float>(const std::vector<std::int32_t>&)>& target_logits_fn) {
    if (tree.empty() || !target_logits_fn) {
        ConstrainedTreeVerifyResult empty_res{};
        empty_res.final_grammar_state = root_state;
        return empty_res;
    }
    std::vector<std::vector<float>> node_logits;
    node_logits.reserve(tree.num_nodes());
    for (std::size_t i = 0u; i < tree.num_nodes(); ++i) {
        std::vector<std::int32_t> full_prefix = base_prefix;
        const auto path = tree.path_tokens(i);
        full_prefix.insert(full_prefix.end(), path.begin(), path.end());
        node_logits.push_back(target_logits_fn(full_prefix));
    }
    return verify_constrained_tree_greedy(tree, fsm, root_state, node_logits);
}

// Reference autoregressive constrained greedy decoder for verification & equivalence auditing.
inline std::vector<std::int32_t> autoregressive_constrained_greedy_decode(
    const GrammarFSM& fsm,
    GrammarStateId start_state,
    const std::vector<std::int32_t>& base_prefix,
    std::size_t num_steps,
    const std::function<std::vector<float>(const std::vector<std::int32_t>&)>& target_logits_fn) {
    std::vector<std::int32_t> generated;
    if (!fsm.is_valid_state(start_state) || !target_logits_fn || num_steps == 0u) {
        return generated;
    }
    std::vector<std::int32_t> prefix = base_prefix;
    GrammarStateId cur_state = start_state;

    for (std::size_t step = 0u; step < num_steps; ++step) {
        const std::vector<float> logits = target_logits_fn(prefix);
        const GrammarBitmask* mask = fsm.bitmask_for_state(cur_state);
        const MaskedGreedyResult greedy = masked_greedy_argmax(logits, mask);
        if (greedy.token_id < 0) {
            break;
        }
        generated.push_back(greedy.token_id);
        prefix.push_back(greedy.token_id);
        const GrammarStateId next_st = fsm.transition(cur_state, greedy.token_id);
        if (next_st == kInvalidGrammarState) {
            break;
        }
        cur_state = next_st;
    }
    return generated;
}

}  // namespace strata::core
