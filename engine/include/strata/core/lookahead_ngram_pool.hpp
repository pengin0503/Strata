#pragma once
// engine/include/strata/core/lookahead_ngram_pool.hpp
//
// Pack 20 Lane 10 (Track B: SOTA Harvest Wave 2):
// Lookahead Decoding Draft-Model-Free Parallel Jacobi N-Gram Pool & Lossless
// Greedy Multi-Branch Verification.
//
// References:
//   - Fu et al., "Break the Sequential Dependency of LLM Inference Using
//     Lookahead Decoding" (ICML 2024)
//   - Draft-model-free Jacobi n-gram pooling for standalone dense / --spec 0
//     decoding on RX 7800 XT (gfx1101) and RTX 3060 (sm_86) with Delta-KLD = 0.000.
//
// Design invariants:
//   - Self-contained header-only C++20 in namespace strata::core (zero external
//     dependencies beyond the C++20 standard library).
//   - Dynamic env toggle STRATA_LOOKAHEAD_DECODING (default OFF; NEVER cached).
//   - Strictly bounded pool memory: global leading-token LRU cap (max_keys) +
//     per-token continuation LRU cap (max_ngrams_per_token), with in-place
//     deduplication that promotes repeated n-grams to MRU.
//   - Exact lossless greedy verification: accepted tokens (longest matching
//     branch prefix + exact bonus token) are mathematically bit-identical to
//     standard autoregressive greedy decoding (Delta-KLD = 0.000).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvLookaheadDecoding = "STRATA_LOOKAHEAD_DECODING";

inline constexpr std::size_t kLookaheadMinNgramSize = 2u;
inline constexpr std::size_t kLookaheadMaxNgramSize = 32u;
inline constexpr std::size_t kLookaheadDefaultNgramSize = 5u;          // N=5 -> 4-token continuations
inline constexpr std::size_t kLookaheadDefaultWindowSize = 7u;         // W=7 Jacobi lookahead width
inline constexpr std::size_t kLookaheadDefaultMaxBranches = 4u;        // G=4 parallel verify branches
inline constexpr std::size_t kLookaheadDefaultMaxNgramsPerToken = 8u;  // Per-leading-token LRU cap
inline constexpr std::size_t kLookaheadDefaultMaxKeys = 4096u;         // Global leading-token LRU cap
inline constexpr std::size_t kLookaheadMaxWindowSize = 256u;
inline constexpr std::size_t kLookaheadMaxBranchesCap = 64u;

using LookaheadTokenId = std::int32_t;
using LookaheadBranch = std::vector<LookaheadTokenId>;

namespace detail {

inline bool lookahead_env_flag_enabled(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return false;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Overflow-safe size_t multiplication; returns false if a * b would overflow.
inline constexpr bool lookahead_checked_mul(std::size_t a,
                                            std::size_t b,
                                            std::size_t& out) noexcept {
    if (a == 0u || b == 0u) {
        out = 0u;
        return true;
    }
    if (a > (std::numeric_limits<std::size_t>::max() / b)) {
        return false;
    }
    out = a * b;
    return true;
}

}  // namespace detail

// Dynamic env toggle: reads STRATA_LOOKAHEAD_DECODING on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool lookahead_decoding_enabled() noexcept {
    return detail::lookahead_env_flag_enabled(kEnvLookaheadDecoding);
}

struct LookaheadPoolConfig {
    std::size_t ngram_size = kLookaheadDefaultNgramSize;                  // N (>= 2)
    std::size_t window_size = kLookaheadDefaultWindowSize;                // W (>= 1)
    std::size_t max_branches = kLookaheadDefaultMaxBranches;              // G (>= 1)
    std::size_t max_ngrams_per_token = kLookaheadDefaultMaxNgramsPerToken;
    std::size_t max_keys = kLookaheadDefaultMaxKeys;

    constexpr bool is_valid() const noexcept {
        if (ngram_size < kLookaheadMinNgramSize || ngram_size > kLookaheadMaxNgramSize) {
            return false;
        }
        if (window_size < 1u || window_size > kLookaheadMaxWindowSize) {
            return false;
        }
        if (max_branches < 1u || max_branches > kLookaheadMaxBranchesCap) {
            return false;
        }
        if (max_ngrams_per_token < 1u || max_keys < 1u) {
            return false;
        }
        std::size_t total_ngrams = 0u;
        if (!detail::lookahead_checked_mul(max_keys, max_ngrams_per_token, total_ngrams)) {
            return false;
        }
        std::size_t total_slots = 0u;
        if (!detail::lookahead_checked_mul(total_ngrams, ngram_size - 1u, total_slots)) {
            return false;
        }
        return true;
    }
};

struct LookaheadVerifyResult {
    std::int32_t matched_branch_index = -1;
    std::size_t matched_draft_tokens = 0u;
    bool has_bonus_token = false;
    LookaheadTokenId bonus_token = -1;
    std::vector<LookaheadTokenId> accepted_tokens;

    std::size_t total_accepted() const noexcept {
        return accepted_tokens.size();
    }
};

struct LookaheadPoolStats {
    std::size_t ngrams_inserted = 0u;
    std::size_t ngrams_dedup_promoted = 0u;
    std::size_t per_key_evictions = 0u;
    std::size_t key_evictions = 0u;
    std::size_t jacobi_windows_harvested = 0u;
    std::size_t sequences_harvested = 0u;
    std::size_t rejected_invalid_ops = 0u;
    std::size_t proposal_calls = 0u;
    std::size_t branches_proposed = 0u;
    std::size_t verify_steps = 0u;
    std::size_t total_accepted_tokens = 0u;
    std::size_t total_draft_hits = 0u;
    std::size_t total_bonus_tokens = 0u;

    double mean_tokens_per_step() const noexcept {
        if (verify_steps == 0u) {
            return 0.0;
        }
        return static_cast<double>(total_accepted_tokens) /
               static_cast<double>(verify_steps);
    }

    double mean_draft_hits_per_step() const noexcept {
        if (verify_steps == 0u) {
            return 0.0;
        }
        return static_cast<double>(total_draft_hits) /
               static_cast<double>(verify_steps);
    }
};

// Stateless lossless greedy multi-branch verifier.
//
// For each candidate branch b with continuation tokens branches[b] = [c_0, ..., c_{L-1}],
// target_argmax_per_branch[b] contains the target model's greedy argmax predictions
// [a_0, a_1, ..., a_L] where:
//   - a_0 = argmax P(. | prefix)
//   - a_k = argmax P(. | prefix, c_0, ..., c_{k-1})  for 1 <= k <= L
//
// Picks the branch with the longest exact leading match m (breaking ties by earliest
// branch index) and emits [c_0, ..., c_{m-1}, a_m] (the m matched draft tokens plus
// the exact greedy bonus token a_m). Every emitted token is guaranteed identical to
// standard autoregressive greedy decoding (Delta-KLD = 0.000).
inline LookaheadVerifyResult verify_lookahead_branches_greedy(
    const std::vector<LookaheadBranch>& branches,
    const std::vector<std::vector<LookaheadTokenId>>& target_argmax_per_branch) {
    LookaheadVerifyResult result{};
    const std::size_t num_pairs = std::min(branches.size(), target_argmax_per_branch.size());
    if (num_pairs == 0u) {
        return result;
    }

    bool found_valid_branch = false;
    std::size_t best_branch_idx = 0u;
    std::size_t best_match_len = 0u;
    bool best_has_bonus = false;

    for (std::size_t b = 0u; b < num_pairs; ++b) {
        const auto& branch = branches[b];
        const auto& argmax = target_argmax_per_branch[b];
        if (argmax.empty()) {
            continue;
        }

        const std::size_t cmp_len = std::min(branch.size(), argmax.size());
        std::size_t match_len = 0u;
        while (match_len < cmp_len && branch[match_len] == argmax[match_len]) {
            ++match_len;
        }
        const bool has_bonus = (match_len < argmax.size());
        const std::size_t total_len = match_len + (has_bonus ? 1u : 0u);
        const std::size_t best_total_len = best_match_len + (best_has_bonus ? 1u : 0u);

        if (!found_valid_branch ||
            match_len > best_match_len ||
            (match_len == best_match_len && total_len > best_total_len)) {
            found_valid_branch = true;
            best_branch_idx = b;
            best_match_len = match_len;
            best_has_bonus = has_bonus;
        }
    }

    if (!found_valid_branch) {
        return result;
    }

    const auto& winning_branch = branches[best_branch_idx];
    const auto& winning_argmax = target_argmax_per_branch[best_branch_idx];

    result.matched_branch_index = static_cast<std::int32_t>(best_branch_idx);
    result.matched_draft_tokens = best_match_len;
    result.has_bonus_token = best_has_bonus;
    result.accepted_tokens.reserve(best_match_len + (best_has_bonus ? 1u : 0u));

    for (std::size_t i = 0u; i < best_match_len; ++i) {
        result.accepted_tokens.push_back(winning_branch[i]);
    }
    if (best_has_bonus) {
        result.bonus_token = winning_argmax[best_match_len];
        result.accepted_tokens.push_back(result.bonus_token);
    }

    return result;
}

class LookaheadNgramPool {
public:
    explicit LookaheadNgramPool(LookaheadPoolConfig cfg = LookaheadPoolConfig{}) noexcept
        : config_(cfg), valid_(cfg.is_valid()) {}

    static constexpr bool is_valid_config(const LookaheadPoolConfig& cfg) noexcept {
        return cfg.is_valid();
    }

    bool is_valid() const noexcept { return valid_; }
    const LookaheadPoolConfig& config() const noexcept { return config_; }
    const LookaheadPoolStats& stats() const noexcept { return stats_; }

    void reset_stats() noexcept { stats_ = LookaheadPoolStats{}; }

    void clear() noexcept {
        entries_.clear();
        key_lru_.clear();
        total_ngrams_ = 0u;
    }

    std::size_t num_keys() const noexcept { return entries_.size(); }
    std::size_t total_ngrams() const noexcept { return total_ngrams_; }

    bool contains_key(LookaheadTokenId leading_token) const noexcept {
        return entries_.find(leading_token) != entries_.end();
    }

    std::size_t num_ngrams_for_token(LookaheadTokenId leading_token) const noexcept {
        const auto it = entries_.find(leading_token);
        if (it == entries_.end()) {
            return 0u;
        }
        return it->second.continuations.size();
    }

    std::size_t max_total_ngrams_bound() const noexcept {
        if (!valid_) {
            return 0u;
        }
        std::size_t bound = 0u;
        if (!detail::lookahead_checked_mul(config_.max_keys, config_.max_ngrams_per_token, bound)) {
            return 0u;
        }
        return bound;
    }

    std::size_t estimated_token_slots_bound() const noexcept {
        if (!valid_) {
            return 0u;
        }
        std::size_t ngrams = max_total_ngrams_bound();
        std::size_t slots = 0u;
        if (!detail::lookahead_checked_mul(ngrams, config_.ngram_size - 1u, slots)) {
            return 0u;
        }
        return slots;
    }

    // Insert a single N-gram [t_0, t_1, ..., t_{N-1}] into the pool.
    // Returns true if newly inserted, false if rejected or already present (promoted to MRU).
    bool insert_ngram(const std::vector<LookaheadTokenId>& ngram) {
        if (!valid_ || ngram.size() != config_.ngram_size) {
            ++stats_.rejected_invalid_ops;
            return false;
        }
        LookaheadBranch continuation(ngram.begin() + 1, ngram.end());
        return insert_continuation_internal(ngram[0], std::move(continuation));
    }

    // Harvest newly formed N-grams from parallel Jacobi lookahead window trajectories.
    //
    // window_rows stores consecutive Jacobi iterations (oldest -> newest), where each
    // column c across N consecutive rows [r .. r + N - 1] forms an N-gram:
    //   [window_rows[r][c], window_rows[r + 1][c], ..., window_rows[r + N - 1][c]].
    //
    // Handles ragged rows, insufficient rows (< N), and empty windows safely.
    // Returns the number of newly inserted unique N-grams.
    std::size_t harvest_jacobi_window(
        const std::vector<std::vector<LookaheadTokenId>>& window_rows) {
        if (!valid_) {
            ++stats_.rejected_invalid_ops;
            return 0u;
        }
        ++stats_.jacobi_windows_harvested;

        const std::size_t n = config_.ngram_size;
        if (window_rows.size() < n) {
            return 0u;
        }

        const std::size_t width_cap = std::min(config_.window_size, kLookaheadMaxWindowSize);
        const std::size_t max_start_row = window_rows.size() - n;
        std::size_t newly_inserted = 0u;

        for (std::size_t r = 0u; r <= max_start_row; ++r) {
            std::size_t cols = window_rows[r].size();
            for (std::size_t k = 1u; k < n; ++k) {
                cols = std::min(cols, window_rows[r + k].size());
            }
            cols = std::min(cols, width_cap);

            for (std::size_t c = 0u; c < cols; ++c) {
                const LookaheadTokenId leading = window_rows[r][c];
                LookaheadBranch continuation;
                continuation.reserve(n - 1u);
                for (std::size_t k = 1u; k < n; ++k) {
                    continuation.push_back(window_rows[r + k][c]);
                }
                if (insert_continuation_internal(leading, std::move(continuation))) {
                    ++newly_inserted;
                }
            }
        }

        return newly_inserted;
    }

    // Harvest contiguous N-grams from prompt or generated output token history.
    // Returns the number of newly inserted unique N-grams.
    std::size_t harvest_sequence(const std::vector<LookaheadTokenId>& tokens) {
        if (!valid_) {
            ++stats_.rejected_invalid_ops;
            return 0u;
        }
        ++stats_.sequences_harvested;

        const std::size_t n = config_.ngram_size;
        if (tokens.size() < n) {
            return 0u;
        }

        const std::size_t max_start = tokens.size() - n;
        std::size_t newly_inserted = 0u;

        for (std::size_t i = 0u; i <= max_start; ++i) {
            const LookaheadTokenId leading = tokens[i];
            LookaheadBranch continuation(tokens.begin() + static_cast<std::ptrdiff_t>(i + 1u),
                                         tokens.begin() + static_cast<std::ptrdiff_t>(i + n));
            if (insert_continuation_internal(leading, std::move(continuation))) {
                ++newly_inserted;
            }
        }

        return newly_inserted;
    }

    // Propose up to G (max_branches) candidate (N-1)-token continuation branches
    // for parallel GPU verification, ordered from most-recently-used to least-recently-used.
    std::vector<LookaheadBranch> propose_verification_branches(
        LookaheadTokenId last_token,
        std::size_t max_branches = 0u) {
        std::vector<LookaheadBranch> proposed;
        if (!valid_) {
            ++stats_.rejected_invalid_ops;
            return proposed;
        }
        ++stats_.proposal_calls;

        const std::size_t limit = (max_branches == 0u)
                                      ? config_.max_branches
                                      : std::min(max_branches, kLookaheadMaxBranchesCap);
        if (limit == 0u) {
            return proposed;
        }

        const auto it = entries_.find(last_token);
        if (it == entries_.end() || it->second.continuations.empty()) {
            return proposed;
        }

        touch_key_lru(it->second);

        const std::size_t take = std::min(limit, it->second.continuations.size());
        proposed.reserve(take);
        std::size_t count = 0u;
        for (const auto& cont : it->second.continuations) {
            if (count >= take) {
                break;
            }
            proposed.push_back(cont);
            ++count;
        }
        stats_.branches_proposed += proposed.size();
        return proposed;
    }

    // Lossless greedy verification across parallel branches; records telemetry in stats_.
    LookaheadVerifyResult verify_branches_greedy(
        const std::vector<LookaheadBranch>& branches,
        const std::vector<std::vector<LookaheadTokenId>>& target_argmax_per_branch) {
        LookaheadVerifyResult result =
            verify_lookahead_branches_greedy(branches, target_argmax_per_branch);
        record_verify_stats(result);
        return result;
    }

    // Overload with explicit fallback_root_argmax when no branches were proposed
    // (or all target_argmax rows were empty), guaranteeing 1 exact autoregressive token.
    LookaheadVerifyResult verify_branches_greedy(
        const std::vector<LookaheadBranch>& branches,
        const std::vector<std::vector<LookaheadTokenId>>& target_argmax_per_branch,
        LookaheadTokenId fallback_root_argmax) {
        LookaheadVerifyResult result =
            verify_lookahead_branches_greedy(branches, target_argmax_per_branch);
        if (result.accepted_tokens.empty()) {
            result.matched_branch_index = -1;
            result.matched_draft_tokens = 0u;
            result.has_bonus_token = true;
            result.bonus_token = fallback_root_argmax;
            result.accepted_tokens.push_back(fallback_root_argmax);
        }
        record_verify_stats(result);
        return result;
    }

private:
    struct KeyBucket {
        std::list<LookaheadTokenId>::iterator key_lru_it;
        std::list<LookaheadBranch> continuations;  // Front = MRU, Back = LRU
    };

    void touch_key_lru(KeyBucket& bucket) noexcept {
        if (bucket.key_lru_it != key_lru_.begin()) {
            key_lru_.splice(key_lru_.begin(), key_lru_, bucket.key_lru_it);
        }
    }

    void evict_lru_key_if_needed() {
        while (entries_.size() >= config_.max_keys && !key_lru_.empty()) {
            const LookaheadTokenId victim = key_lru_.back();
            key_lru_.pop_back();
            const auto it = entries_.find(victim);
            if (it != entries_.end()) {
                total_ngrams_ -= it->second.continuations.size();
                entries_.erase(it);
                ++stats_.key_evictions;
            }
        }
    }

    bool insert_continuation_internal(LookaheadTokenId leading_token,
                                      LookaheadBranch&& continuation) {
        auto it = entries_.find(leading_token);
        if (it == entries_.end()) {
            evict_lru_key_if_needed();
            key_lru_.push_front(leading_token);
            KeyBucket bucket;
            bucket.key_lru_it = key_lru_.begin();
            bucket.continuations.push_front(std::move(continuation));
            entries_.emplace(leading_token, std::move(bucket));
            ++total_ngrams_;
            ++stats_.ngrams_inserted;
            return true;
        }

        KeyBucket& bucket = it->second;
        touch_key_lru(bucket);

        // Deduplicate: if continuation already exists, promote to MRU without duplicating.
        for (auto cit = bucket.continuations.begin(); cit != bucket.continuations.end(); ++cit) {
            if (*cit == continuation) {
                if (cit != bucket.continuations.begin()) {
                    bucket.continuations.splice(bucket.continuations.begin(),
                                                bucket.continuations,
                                                cit);
                }
                ++stats_.ngrams_dedup_promoted;
                return false;
            }
        }

        bucket.continuations.push_front(std::move(continuation));
        ++total_ngrams_;
        ++stats_.ngrams_inserted;

        while (bucket.continuations.size() > config_.max_ngrams_per_token) {
            bucket.continuations.pop_back();
            --total_ngrams_;
            ++stats_.per_key_evictions;
        }

        return true;
    }

    void record_verify_stats(const LookaheadVerifyResult& result) noexcept {
        if (!result.accepted_tokens.empty()) {
            ++stats_.verify_steps;
            stats_.total_accepted_tokens += result.accepted_tokens.size();
            stats_.total_draft_hits += result.matched_draft_tokens;
            if (result.has_bonus_token) {
                ++stats_.total_bonus_tokens;
            }
        }
    }

    LookaheadPoolConfig config_{};
    bool valid_ = false;
    std::list<LookaheadTokenId> key_lru_;  // Front = MRU key, Back = LRU key
    std::unordered_map<LookaheadTokenId, KeyBucket> entries_;
    std::size_t total_ngrams_ = 0u;
    LookaheadPoolStats stats_{};
};

// Sliding Jacobi lookahead window helper: buffers the latest N Jacobi iteration rows
// of width <= W and harvests newly formed N-grams into a LookaheadNgramPool.
class LookaheadJacobiWindow {
public:
    explicit LookaheadJacobiWindow(std::size_t ngram_size = kLookaheadDefaultNgramSize,
                                   std::size_t window_size = kLookaheadDefaultWindowSize) noexcept
        : ngram_size_(ngram_size),
          window_size_(window_size),
          valid_(ngram_size >= kLookaheadMinNgramSize &&
                 ngram_size <= kLookaheadMaxNgramSize &&
                 window_size >= 1u &&
                 window_size <= kLookaheadMaxWindowSize) {}

    bool is_valid() const noexcept { return valid_; }
    std::size_t buffered_rows() const noexcept { return rows_.size(); }
    void clear() noexcept { rows_.clear(); }

    // Push a newly computed Jacobi iteration row (truncated to window_size_ if wider)
    // and harvest N-grams once N rows have accumulated.
    std::size_t push_row(const std::vector<LookaheadTokenId>& row,
                         LookaheadNgramPool& pool) {
        if (!valid_ || !pool.is_valid() || pool.config().ngram_size != ngram_size_) {
            return 0u;
        }
        const std::size_t keep = std::min(row.size(), window_size_);
        std::vector<LookaheadTokenId> clipped(row.begin(),
                                              row.begin() + static_cast<std::ptrdiff_t>(keep));
        if (rows_.size() >= ngram_size_) {
            rows_.erase(rows_.begin());
        }
        rows_.push_back(std::move(clipped));
        if (rows_.size() < ngram_size_) {
            return 0u;
        }
        return pool.harvest_jacobi_window(rows_);
    }

private:
    std::size_t ngram_size_ = kLookaheadDefaultNgramSize;
    std::size_t window_size_ = kLookaheadDefaultWindowSize;
    bool valid_ = false;
    std::vector<std::vector<LookaheadTokenId>> rows_;
};

}  // namespace strata::core
