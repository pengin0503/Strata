// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/causal_radix_cacheblend.hpp
//
// Pack 22 Lane 7 (Track B: NOVEL ORIGINAL TECHNIQUE #9):
// Causal-Radix-CacheBlend — Two-Stage Prefix-Tree + Non-Contiguous RAG
// Hybrid KV Index.
//
// Problem:
//   - SGLang RadixAttention only reuses *contiguous prefixes*.
//   - CacheBlend only reuses *reordered non-contiguous RAG chunks* (paying
//     selective HKVD recompute across all reused chunks).
//   - Real agentic coding/chat prompts combine BOTH: a long shared system
//     prompt + tool schemas (contiguous prefix), followed by dynamically
//     reordered repository files / RAG snippets, followed by a fresh user turn.
//
// Novel Two-Stage Solution:
//   - Stage 1 (Exact Contiguous Prefix Match): Compressed Radix prefix tree
//     matches the longest contiguous cached prefix span [0, P) with 0%
//     recompute and rope_pos_delta = 0.
//   - Stage 2 (Trailing Non-Contiguous RAG Chunk Fusion): Partitions the
//     remainder [P, N) into content-hashed chunks (FNV-1a 64-bit + SplitMix64),
//     assigns exact overflow-safe rope_pos_delta = new_start - cached_start to
//     cached chunks, budgets only hkvd_recompute_ratio (default 15%) + chunk
//     boundary tokens for selective cross-attention recompute, and marks
//     genuinely new user query tokens for 100% full prefill.
//   - Computes exact Unified TTFT Speedup (total_tokens / effective_compute)
//     vs full prefill AND vs prefix-only RadixAttention.
//
// Hard Invariants:
//   - C++20 header-only in `namespace strata::core`, unique symbol names.
//   - Dynamic env toggle `causal_radix_cacheblend_enabled()` reading
//     `STRATA_CAUSAL_RADIX_CACHEBLEND` on every call (NEVER static-const
//     cached; default OFF).
//   - Strictly 0-SSD PASS: in-memory KV metadata index only (zero disk I/O).
//   - Full empty / all-miss / all-prefix-hit / NaN / Inf / overflow safety.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Constants & Policy Invariants (0-SSD PASS)
// ---------------------------------------------------------------------------
inline constexpr const char* kEnvCausalRadixCacheBlend =
    "STRATA_CAUSAL_RADIX_CACHEBLEND";
inline constexpr bool kCausalRadixCacheBlendZeroSsdPass = true;
inline constexpr double kCausalRadixCacheBlendDefaultHkvdRatio = 0.15;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultBoundaryTokens = 2U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultChunkSize = 512U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultMaxPrefixes = 256U;
inline constexpr std::size_t kCausalRadixCacheBlendDefaultMaxRagChunks = 4096U;

// ---------------------------------------------------------------------------
// Dynamic Runtime Environment Toggle (NEVER static-const cached; default OFF)
// ---------------------------------------------------------------------------
inline bool causal_radix_cacheblend_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(kEnvCausalRadixCacheBlend);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes");
}

// ---------------------------------------------------------------------------
// Overflow-Safe Arithmetic, NaN Sanitization, and Content Hashing Helpers
// ---------------------------------------------------------------------------
inline constexpr std::size_t causal_radix_cacheblend_sat_add(
    std::size_t a, std::size_t b) noexcept {
    constexpr std::size_t kMax = std::numeric_limits<std::size_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

inline double causal_radix_cacheblend_sanitize_ratio(
    double ratio, double fallback = kCausalRadixCacheBlendDefaultHkvdRatio) noexcept {
    if (!std::isfinite(ratio)) {
        return fallback;
    }
    if (ratio < 0.0) {
        return 0.0;
    }
    if (ratio > 1.0) {
        return 1.0;
    }
    return ratio;
}

// Computes exact signed delta = new_start - cached_start with full overflow
// safety (clamped to [INT64_MIN, INT64_MAX], zero UB).
inline std::int64_t causal_radix_cacheblend_safe_pos_delta(
    std::size_t new_start, std::size_t cached_start) noexcept {
    constexpr std::uint64_t kMaxPos =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (new_start >= cached_start) {
        const std::uint64_t diff =
            static_cast<std::uint64_t>(new_start - cached_start);
        return (diff >= kMaxPos) ? std::numeric_limits<std::int64_t>::max()
                                 : static_cast<std::int64_t>(diff);
    }
    const std::uint64_t diff =
        static_cast<std::uint64_t>(cached_start - new_start);
    // INT64_MIN has magnitude kMaxPos + 1.
    if (diff > kMaxPos) {
        return std::numeric_limits<std::int64_t>::min();
    }
    return -static_cast<std::int64_t>(diff);
}

// SplitMix64 avalanche finalizer for uniform 64-bit content hashing.
inline constexpr std::uint64_t causal_radix_cacheblend_splitmix64(
    std::uint64_t x) noexcept {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Length-prefixed FNV-1a 64-bit + SplitMix64 content hash for a token span.
// Returns 0 for an empty span.
inline std::uint64_t causal_radix_cacheblend_hash_tokens(
    std::span<const std::int32_t> tokens) noexcept {
    if (tokens.empty()) {
        return 0ULL;
    }
    constexpr std::uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
    constexpr std::uint64_t kFnvPrime = 1099511628211ULL;

    std::uint64_t h = kFnvOffsetBasis;
    const std::uint64_t len = static_cast<std::uint64_t>(tokens.size());
    for (int shift = 0; shift < 64; shift += 8) {
        h ^= (len >> shift) & 0xffULL;
        h *= kFnvPrime;
    }
    for (const std::int32_t tok : tokens) {
        const std::uint32_t u = static_cast<std::uint32_t>(tok);
        h ^= (u & 0xffU);
        h *= kFnvPrime;
        h ^= ((u >> 8) & 0xffU);
        h *= kFnvPrime;
        h ^= ((u >> 16) & 0xffU);
        h *= kFnvPrime;
        h ^= ((u >> 24) & 0xffU);
        h *= kFnvPrime;
    }
    const std::uint64_t mixed = causal_radix_cacheblend_splitmix64(h);
    return (mixed == 0ULL) ? 1ULL : mixed;
}

// ---------------------------------------------------------------------------
// Configuration & Plan Data Structures
// ---------------------------------------------------------------------------
struct CausalRadixCacheBlendConfig {
    double hkvd_recompute_ratio = kCausalRadixCacheBlendDefaultHkvdRatio;
    std::size_t boundary_tokens_per_chunk =
        kCausalRadixCacheBlendDefaultBoundaryTokens;
    std::size_t default_chunk_size = kCausalRadixCacheBlendDefaultChunkSize;
    std::size_t max_prefix_entries = kCausalRadixCacheBlendDefaultMaxPrefixes;
    std::size_t max_rag_chunk_entries =
        kCausalRadixCacheBlendDefaultMaxRagChunks;
    bool allow_stage2_without_prefix = true;

    [[nodiscard]] CausalRadixCacheBlendConfig sanitized() const noexcept {
        CausalRadixCacheBlendConfig out = *this;
        out.hkvd_recompute_ratio =
            causal_radix_cacheblend_sanitize_ratio(hkvd_recompute_ratio);
        if (out.default_chunk_size == 0U) {
            out.default_chunk_size = 1U;
        }
        return out;
    }
};

enum class CausalRadixCacheBlendSpanKind : std::uint8_t {
    Stage1RadixPrefix = 0,  // Exact contiguous prefix: 0% recompute, delta = 0
    Stage2RagCached = 1,    // Non-contiguous cached RAG chunk: HKVD + boundary
    Stage2FullPrefill = 2,  // Genuinely new/uncached tokens: 100% recompute
};

struct CausalRadixCacheBlendSegmentInput {
    std::span<const std::int32_t> tokens;
    std::uint64_t user_tag = 0ULL;
};

struct CausalRadixCacheBlendSpan {
    CausalRadixCacheBlendSpanKind kind =
        CausalRadixCacheBlendSpanKind::Stage2FullPrefill;
    std::size_t prompt_start = 0U;
    std::size_t token_count = 0U;
    std::size_t cached_start = 0U;
    std::int64_t rope_pos_delta = 0;
    std::size_t hkvd_recompute_tokens = 0U;
    std::size_t boundary_recompute_tokens = 0U;
    std::size_t total_recompute_tokens = 0U;
    std::uint64_t content_hash = 0ULL;
    std::uint64_t kv_handle = 0ULL;
    std::uint64_t chunk_id = 0ULL;
    std::uint64_t user_tag = 0ULL;
};

struct CausalRadixCacheBlendPlan {
    std::vector<CausalRadixCacheBlendSpan> spans;

    // Token accounting
    std::size_t total_tokens = 0U;
    std::size_t stage1_prefix_tokens = 0U;
    std::size_t stage2_cached_rag_tokens = 0U;
    std::size_t stage2_rag_hkvd_tokens = 0U;
    std::size_t stage2_rag_boundary_tokens = 0U;
    std::size_t stage2_rag_recompute_tokens = 0U;
    std::size_t stage2_rag_reused_tokens = 0U;
    std::size_t stage2_full_prefill_tokens = 0U;

    // Effective compute budgets
    std::size_t effective_compute_tokens = 0U;
    std::size_t radix_only_compute_tokens = 0U;
    std::size_t cacheblend_only_compute_tokens = 0U;

    // Chunk hit/miss counts
    std::size_t stage2_hit_chunks = 0U;
    std::size_t stage2_miss_chunks = 0U;

    // Exact Unified TTFT Speedups (always finite, >= 1.0 for non-empty prompts)
    double ttft_speedup_vs_full = 1.0;
    double radix_only_ttft_speedup = 1.0;
    double cacheblend_only_ttft_speedup = 1.0;
    double speedup_vs_radix_only = 1.0;
    double speedup_vs_cacheblend_only = 1.0;

    // Edge-case status flags
    bool all_prefix_hit = false;
    bool all_miss = false;
};

struct CausalRadixCacheBlendStats {
    std::size_t plans_built = 0U;
    std::size_t stage1_prefix_hits = 0U;
    std::size_t stage2_chunk_hits = 0U;
    std::size_t stage2_chunk_misses = 0U;
    std::size_t active_prefix_nodes = 0U;
    std::size_t active_rag_chunks = 0U;
    std::uint64_t cumulative_tokens_saved = 0ULL;
};

// ---------------------------------------------------------------------------
// Selective HKVD + Boundary Token Index Selector (NaN-Safe)
// ---------------------------------------------------------------------------
// Given per-token L2 KV deviations for a Stage 2 cached RAG chunk of length N,
// selects sorted unique local token indices to recompute in layers 2..L:
//   - Up to `boundary_tokens` chunk boundary tokens (leading/trailing edges)
//   - Top `ceil(N * hkvd_ratio)` highest-deviation HKVD tokens (NaN/Inf safe)
inline std::vector<std::size_t> causal_radix_cacheblend_select_hkvd_indices(
    std::span<const float> kv_l2_deviations,
    double hkvd_recompute_ratio = kCausalRadixCacheBlendDefaultHkvdRatio,
    std::size_t boundary_tokens =
        kCausalRadixCacheBlendDefaultBoundaryTokens) {
    const std::size_t n = kv_l2_deviations.size();
    if (n == 0U) {
        return {};
    }

    const double ratio =
        causal_radix_cacheblend_sanitize_ratio(hkvd_recompute_ratio);
    const std::size_t clamped_boundary = std::min(n, boundary_tokens);
    const std::size_t hkvd_budget = std::min(
        n, static_cast<std::size_t>(std::ceil(static_cast<double>(n) * ratio)));

    std::vector<std::uint8_t> selected(n, 0U);
    std::vector<std::size_t> out;
    out.reserve(std::min(n, causal_radix_cacheblend_sat_add(clamped_boundary,
                                                            hkvd_budget)));

    // 1. Mark boundary tokens symmetrically from start and end of chunk.
    const std::size_t front_boundaries = (clamped_boundary / 2U) + (clamped_boundary & 1U);
    const std::size_t back_boundaries = clamped_boundary - front_boundaries;
    for (std::size_t i = 0U; i < front_boundaries; ++i) {
        if (!selected[i]) {
            selected[i] = 1U;
            out.push_back(i);
        }
    }
    for (std::size_t j = 0U; j < back_boundaries; ++j) {
        const std::size_t idx = n - 1U - j;
        if (!selected[idx]) {
            selected[idx] = 1U;
            out.push_back(idx);
        }
    }

    // 2. Rank non-boundary interior tokens by sanitized L2 deviation descending.
    if (hkvd_budget > 0U && out.size() < n) {
        struct ScoredIdx {
            std::size_t idx;
            float score;
        };
        std::vector<ScoredIdx> candidates;
        candidates.reserve(n - out.size());
        for (std::size_t i = 0U; i < n; ++i) {
            if (!selected[i]) {
                const float raw = kv_l2_deviations[i];
                const float clean =
                    (std::isfinite(raw) && raw > 0.0f) ? raw : 0.0f;
                candidates.push_back(ScoredIdx{i, clean});
            }
        }
        const std::size_t take = std::min(hkvd_budget, candidates.size());
        if (take > 0U) {
            auto cmp = [](const ScoredIdx& a, const ScoredIdx& b) noexcept {
                if (a.score != b.score) {
                    return a.score > b.score;
                }
                return a.idx < b.idx;
            };
            if (take < candidates.size()) {
                std::nth_element(candidates.begin(),
                                 candidates.begin() +
                                     static_cast<std::ptrdiff_t>(take),
                                 candidates.end(), cmp);
            }
            for (std::size_t k = 0U; k < take; ++k) {
                out.push_back(candidates[k].idx);
            }
        }
    }

    std::sort(out.begin(), out.end());
    return out;
}

// ---------------------------------------------------------------------------
// CausalRadixCacheBlendPlanner — Two-Stage Hybrid KV Index & Planner
// ---------------------------------------------------------------------------
class CausalRadixCacheBlendPlanner {
public:
    explicit CausalRadixCacheBlendPlanner(
        CausalRadixCacheBlendConfig config = {})
        : config_(config.sanitized()),
          prefix_root_(std::make_unique<RadixNode>()) {}

    [[nodiscard]] const CausalRadixCacheBlendConfig& config() const noexcept {
        return config_;
    }

    void set_config(CausalRadixCacheBlendConfig config) {
        config_ = config.sanitized();
        enforce_prefix_entry_cap();
        enforce_rag_lru_cap();
    }

    // -----------------------------------------------------------------------
    // Stage 1 Registration: Exact Contiguous Prefix Tree (System + Tools)
    // -----------------------------------------------------------------------
    // Registers a contiguous cached prefix sequence starting at position 0.
    // Returns true if inserted/updated, false if empty or prefix cap is 0.
    bool register_prefix(std::span<const std::int32_t> tokens,
                         std::uint64_t kv_handle = 0ULL) {
        if (tokens.empty() || config_.max_prefix_entries == 0U) {
            return false;
        }
        if (!has_registered_prefix_exact(tokens)) {
            while (prefix_entry_count_ >= config_.max_prefix_entries &&
                   prefix_node_count_ > 0U) {
                if (!evict_oldest_prefix_leaf()) {
                    break;
                }
            }
        }

        const std::uint64_t tick = ++clock_;
        RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;

        while (pos < tokens.size()) {
            const std::int32_t first_tok = tokens[pos];
            auto it = curr->children.find(first_tok);
            if (it == curr->children.end()) {
                auto leaf = std::make_unique<RadixNode>();
                leaf->edge_tokens.assign(
                    tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                    tokens.end());
                leaf->kv_handle = kv_handle;
                leaf->last_access_tick = tick;
                leaf->is_registered_end = true;
                curr->children.emplace(first_tok, std::move(leaf));
                ++prefix_node_count_;
                ++prefix_entry_count_;
                return true;
            }

            RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            const std::size_t rem = tokens.size() - pos;
            const std::size_t limit = std::min(edge_len, rem);
            std::size_t common = 0U;
            while (common < limit &&
                   child->edge_tokens[common] == tokens[pos + common]) {
                ++common;
            }

            if (common < edge_len) {
                // Split existing edge at `common`.
                auto split_node = std::make_unique<RadixNode>();
                split_node->edge_tokens.assign(
                    child->edge_tokens.begin(),
                    child->edge_tokens.begin() +
                        static_cast<std::ptrdiff_t>(common));
                split_node->kv_handle = kv_handle;
                split_node->last_access_tick = tick;

                // Move remainder of old child under split_node.
                std::unique_ptr<RadixNode> old_child = std::move(it->second);
                old_child->edge_tokens.erase(
                    old_child->edge_tokens.begin(),
                    old_child->edge_tokens.begin() +
                        static_cast<std::ptrdiff_t>(common));
                const std::int32_t old_next_tok = old_child->edge_tokens[0];
                split_node->children.emplace(old_next_tok,
                                             std::move(old_child));

                RadixNode* split_raw = split_node.get();
                it->second = std::move(split_node);
                ++prefix_node_count_;

                pos += common;
                if (pos == tokens.size()) {
                    if (!split_raw->is_registered_end) {
                        split_raw->is_registered_end = true;
                        ++prefix_entry_count_;
                    }
                    split_raw->kv_handle = kv_handle;
                    split_raw->last_access_tick = tick;
                    return true;
                }

                // Attach new suffix leaf under split_node.
                auto new_leaf = std::make_unique<RadixNode>();
                new_leaf->edge_tokens.assign(
                    tokens.begin() + static_cast<std::ptrdiff_t>(pos),
                    tokens.end());
                new_leaf->kv_handle = kv_handle;
                new_leaf->last_access_tick = tick;
                new_leaf->is_registered_end = true;
                const std::int32_t new_next_tok = new_leaf->edge_tokens[0];
                split_raw->children.emplace(new_next_tok, std::move(new_leaf));
                ++prefix_node_count_;
                ++prefix_entry_count_;
                return true;
            }

            // Full edge matched.
            child->last_access_tick = tick;
            pos += common;
            curr = child;
        }

        // Exact match on an existing node.
        if (!curr->is_registered_end) {
            curr->is_registered_end = true;
            ++prefix_entry_count_;
        }
        curr->kv_handle = kv_handle;
        curr->last_access_tick = tick;
        return true;
    }

    // -----------------------------------------------------------------------
    // Stage 2 Registration: Content-Hashed Non-Contiguous RAG Chunk Index
    // -----------------------------------------------------------------------
    // Registers a precomputed RAG chunk along with its original cached start
    // position (used to compute exact rope_pos_delta = new_start - cached_start).
    // Returns the 64-bit content hash (0 if empty or chunk cap is 0).
    std::uint64_t register_rag_chunk(std::span<const std::int32_t> tokens,
                                     std::size_t cached_start_pos,
                                     std::uint64_t kv_handle = 0ULL,
                                     std::uint64_t chunk_id = 0ULL) {
        if (tokens.empty() || config_.max_rag_chunk_entries == 0U) {
            return 0ULL;
        }
        const std::uint64_t hash = causal_radix_cacheblend_hash_tokens(tokens);
        auto it = rag_index_.find(hash);
        if (it != rag_index_.end()) {
            // Update entry and promote to MRU.
            it->second->token_count = tokens.size();
            it->second->cached_start_pos = cached_start_pos;
            it->second->kv_handle = kv_handle;
            it->second->chunk_id = chunk_id;
            rag_lru_.splice(rag_lru_.begin(), rag_lru_, it->second);
            return hash;
        }

        RagChunkEntry entry;
        entry.content_hash = hash;
        entry.token_count = tokens.size();
        entry.cached_start_pos = cached_start_pos;
        entry.kv_handle = kv_handle;
        entry.chunk_id = chunk_id;

        rag_lru_.push_front(entry);
        rag_index_.emplace(hash, rag_lru_.begin());
        enforce_rag_lru_cap();
        return hash;
    }

    // -----------------------------------------------------------------------
    // Stage 1 Exact Prefix Lookup
    // -----------------------------------------------------------------------
    struct PrefixMatchResult {
        std::size_t matched_tokens = 0U;
        std::uint64_t kv_handle = 0ULL;
    };

    [[nodiscard]] PrefixMatchResult match_stage1_prefix(
        std::span<const std::int32_t> prompt_tokens) {
        PrefixMatchResult result;
        if (prompt_tokens.empty() || prefix_root_ == nullptr) {
            return result;
        }

        const std::uint64_t tick = ++clock_;
        RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;

        while (pos < prompt_tokens.size()) {
            auto it = curr->children.find(prompt_tokens[pos]);
            if (it == curr->children.end()) {
                break;
            }
            RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            const std::size_t rem = prompt_tokens.size() - pos;
            const std::size_t limit = std::min(edge_len, rem);

            std::size_t common = 0U;
            while (common < limit &&
                   child->edge_tokens[common] == prompt_tokens[pos + common]) {
                ++common;
            }

            if (common > 0U) {
                child->last_access_tick = tick;
                result.kv_handle = child->kv_handle;
                pos += common;
            }
            if (common < edge_len) {
                // Partial match inside compressed edge: longest contiguous
                // cached prefix ends right here.
                break;
            }
            curr = child;
        }

        result.matched_tokens = pos;
        return result;
    }

    // -----------------------------------------------------------------------
    // Two-Stage Hybrid Plan: Segmented Prompt (Prefix + RAG Files + Query)
    // -----------------------------------------------------------------------
    [[nodiscard]] CausalRadixCacheBlendPlan plan_segments(
        std::span<const CausalRadixCacheBlendSegmentInput> segments) {
        // Compute total length safely and flatten for exact Stage 1 prefix walk.
        std::size_t total_len = 0U;
        for (const auto& seg : segments) {
            total_len =
                causal_radix_cacheblend_sat_add(total_len, seg.tokens.size());
        }
        if (total_len == 0U) {
            CausalRadixCacheBlendPlan empty_plan;
            ++stats_.plans_built;
            return empty_plan;
        }

        std::vector<std::int32_t> flat;
        flat.reserve(total_len);
        for (const auto& seg : segments) {
            flat.insert(flat.end(), seg.tokens.begin(), seg.tokens.end());
        }

        // Stage 1: Longest contiguous cached prefix starting at pos 0.
        const PrefixMatchResult prefix =
            match_stage1_prefix(std::span<const std::int32_t>(flat));

        CausalRadixCacheBlendPlan plan;
        plan.total_tokens = flat.size();
        plan.stage1_prefix_tokens = prefix.matched_tokens;

        if (prefix.matched_tokens > 0U) {
            ++stats_.stage1_prefix_hits;
            CausalRadixCacheBlendSpan pspan;
            pspan.kind = CausalRadixCacheBlendSpanKind::Stage1RadixPrefix;
            pspan.prompt_start = 0U;
            pspan.token_count = prefix.matched_tokens;
            pspan.cached_start = 0U;
            pspan.rope_pos_delta = 0;  // Exact causal prefix: zero RoPE shift.
            pspan.hkvd_recompute_tokens = 0U;
            pspan.boundary_recompute_tokens = 0U;
            pspan.total_recompute_tokens = 0U;  // 0% recompute!
            pspan.content_hash = causal_radix_cacheblend_hash_tokens(
                std::span<const std::int32_t>(flat.data(),
                                              prefix.matched_tokens));
            pspan.kv_handle = prefix.kv_handle;
            plan.spans.push_back(pspan);
        }

        // Stage 2: Trailing non-contiguous RAG chunk fusion on [prefix_end, N).
        const bool run_stage2 =
            (prefix.matched_tokens > 0U) || config_.allow_stage2_without_prefix;
        std::size_t cursor = 0U;
        for (const auto& seg : segments) {
            const std::size_t seg_len = seg.tokens.size();
            if (seg_len == 0U) {
                continue;
            }
            const std::size_t seg_end = cursor + seg_len;
            if (seg_end <= prefix.matched_tokens) {
                // Entire segment was covered by Stage 1 exact prefix.
                cursor = seg_end;
                continue;
            }

            const std::size_t local_offset =
                (cursor < prefix.matched_tokens)
                    ? (prefix.matched_tokens - cursor)
                    : 0U;
            const std::size_t chunk_start = cursor + local_offset;
            const std::span<const std::int32_t> chunk_tokens =
                seg.tokens.subspan(local_offset);

            append_stage2_chunk(plan, chunk_tokens, chunk_start, seg.user_tag,
                                run_stage2);
            cursor = seg_end;
        }

        finalize_plan_metrics(plan);
        return plan;
    }

    // -----------------------------------------------------------------------
    // Two-Stage Hybrid Plan: Flat Token Stream (Auto-Chunked Stage 2)
    // -----------------------------------------------------------------------
    [[nodiscard]] CausalRadixCacheBlendPlan plan_flat(
        std::span<const std::int32_t> prompt_tokens,
        std::size_t chunk_size_override = 0U) {
        if (prompt_tokens.empty()) {
            CausalRadixCacheBlendPlan empty_plan;
            ++stats_.plans_built;
            return empty_plan;
        }

        const std::size_t chunk_size =
            (chunk_size_override > 0U) ? chunk_size_override
                                       : config_.default_chunk_size;

        const PrefixMatchResult prefix = match_stage1_prefix(prompt_tokens);

        CausalRadixCacheBlendPlan plan;
        plan.total_tokens = prompt_tokens.size();
        plan.stage1_prefix_tokens = prefix.matched_tokens;

        if (prefix.matched_tokens > 0U) {
            ++stats_.stage1_prefix_hits;
            CausalRadixCacheBlendSpan pspan;
            pspan.kind = CausalRadixCacheBlendSpanKind::Stage1RadixPrefix;
            pspan.prompt_start = 0U;
            pspan.token_count = prefix.matched_tokens;
            pspan.cached_start = 0U;
            pspan.rope_pos_delta = 0;
            pspan.hkvd_recompute_tokens = 0U;
            pspan.boundary_recompute_tokens = 0U;
            pspan.total_recompute_tokens = 0U;
            pspan.content_hash = causal_radix_cacheblend_hash_tokens(
                prompt_tokens.subspan(0U, prefix.matched_tokens));
            pspan.kv_handle = prefix.kv_handle;
            plan.spans.push_back(pspan);
        }

        const bool run_stage2 =
            (prefix.matched_tokens > 0U) || config_.allow_stage2_without_prefix;
        std::size_t pos = prefix.matched_tokens;
        while (pos < prompt_tokens.size()) {
            const std::size_t len =
                std::min(chunk_size, prompt_tokens.size() - pos);
            append_stage2_chunk(plan, prompt_tokens.subspan(pos, len), pos,
                                0ULL, run_stage2);
            pos += len;
        }

        finalize_plan_metrics(plan);
        return plan;
    }

    // -----------------------------------------------------------------------
    // Maintenance & Telemetry
    // -----------------------------------------------------------------------
    void clear() {
        prefix_root_ = std::make_unique<RadixNode>();
        prefix_node_count_ = 0U;
        prefix_entry_count_ = 0U;
        rag_index_.clear();
        rag_lru_.clear();
    }

    [[nodiscard]] std::size_t prefix_node_count() const noexcept {
        return prefix_node_count_;
    }

    [[nodiscard]] std::size_t prefix_entry_count() const noexcept {
        return prefix_entry_count_;
    }

    [[nodiscard]] std::size_t rag_chunk_count() const noexcept {
        return rag_index_.size();
    }

    [[nodiscard]] CausalRadixCacheBlendStats stats() const noexcept {
        CausalRadixCacheBlendStats s = stats_;
        s.active_prefix_nodes = prefix_node_count_;
        s.active_rag_chunks = rag_index_.size();
        return s;
    }

private:
    struct RadixNode {
        std::vector<std::int32_t> edge_tokens;
        std::map<std::int32_t, std::unique_ptr<RadixNode>> children;
        std::uint64_t kv_handle = 0ULL;
        std::uint64_t last_access_tick = 0ULL;
        bool is_registered_end = false;
    };

    struct RagChunkEntry {
        std::uint64_t content_hash = 0ULL;
        std::size_t token_count = 0U;
        std::size_t cached_start_pos = 0U;
        std::uint64_t kv_handle = 0ULL;
        std::uint64_t chunk_id = 0ULL;
    };

    void append_stage2_chunk(CausalRadixCacheBlendPlan& plan,
                             std::span<const std::int32_t> chunk_tokens,
                             std::size_t new_start_pos,
                             std::uint64_t user_tag,
                             bool allow_rag_lookup) {
        if (chunk_tokens.empty()) {
            return;
        }
        const std::size_t len = chunk_tokens.size();
        const std::uint64_t hash =
            causal_radix_cacheblend_hash_tokens(chunk_tokens);

        if (allow_rag_lookup) {
            auto it = rag_index_.find(hash);
            if (it != rag_index_.end() && it->second->token_count == len) {
                // Promote to MRU.
                rag_lru_.splice(rag_lru_.begin(), rag_lru_, it->second);
                const RagChunkEntry& entry = *(it->second);

                const double ratio = config_.hkvd_recompute_ratio;
                const std::size_t boundary =
                    std::min(len, config_.boundary_tokens_per_chunk);
                const std::size_t raw_hkvd = static_cast<std::size_t>(
                    std::ceil(static_cast<double>(len) * ratio));
                const std::size_t total_recompute = std::min(
                    len, causal_radix_cacheblend_sat_add(raw_hkvd, boundary));
                const std::size_t effective_hkvd =
                    (total_recompute >= boundary) ? (total_recompute - boundary)
                                                  : 0U;

                CausalRadixCacheBlendSpan span;
                span.kind = CausalRadixCacheBlendSpanKind::Stage2RagCached;
                span.prompt_start = new_start_pos;
                span.token_count = len;
                span.cached_start = entry.cached_start_pos;
                span.rope_pos_delta = causal_radix_cacheblend_safe_pos_delta(
                    new_start_pos, entry.cached_start_pos);
                span.hkvd_recompute_tokens = effective_hkvd;
                span.boundary_recompute_tokens = boundary;
                span.total_recompute_tokens = total_recompute;
                span.content_hash = hash;
                span.kv_handle = entry.kv_handle;
                span.chunk_id = entry.chunk_id;
                span.user_tag = user_tag;

                plan.spans.push_back(span);
                plan.stage2_cached_rag_tokens = causal_radix_cacheblend_sat_add(
                    plan.stage2_cached_rag_tokens, len);
                plan.stage2_rag_hkvd_tokens = causal_radix_cacheblend_sat_add(
                    plan.stage2_rag_hkvd_tokens, effective_hkvd);
                plan.stage2_rag_boundary_tokens =
                    causal_radix_cacheblend_sat_add(
                        plan.stage2_rag_boundary_tokens, boundary);
                plan.stage2_rag_recompute_tokens =
                    causal_radix_cacheblend_sat_add(
                        plan.stage2_rag_recompute_tokens, total_recompute);
                plan.stage2_rag_reused_tokens = causal_radix_cacheblend_sat_add(
                    plan.stage2_rag_reused_tokens, len - total_recompute);
                ++plan.stage2_hit_chunks;
                ++stats_.stage2_chunk_hits;
                return;
            }
        }

        // Stage 2 miss -> genuinely new / uncached tokens (100% full prefill).
        CausalRadixCacheBlendSpan miss_span;
        miss_span.kind = CausalRadixCacheBlendSpanKind::Stage2FullPrefill;
        miss_span.prompt_start = new_start_pos;
        miss_span.token_count = len;
        miss_span.cached_start = 0U;
        miss_span.rope_pos_delta = 0;
        miss_span.hkvd_recompute_tokens = 0U;
        miss_span.boundary_recompute_tokens = 0U;
        miss_span.total_recompute_tokens = len;
        miss_span.content_hash = hash;
        miss_span.kv_handle = 0ULL;
        miss_span.chunk_id = 0ULL;
        miss_span.user_tag = user_tag;

        plan.spans.push_back(miss_span);
        plan.stage2_full_prefill_tokens = causal_radix_cacheblend_sat_add(
            plan.stage2_full_prefill_tokens, len);
        ++plan.stage2_miss_chunks;
        ++stats_.stage2_chunk_misses;
    }

    void finalize_plan_metrics(CausalRadixCacheBlendPlan& plan) noexcept {
        ++stats_.plans_built;

        if (plan.total_tokens == 0U) {
            return;
        }

        plan.effective_compute_tokens = causal_radix_cacheblend_sat_add(
            plan.stage2_rag_recompute_tokens, plan.stage2_full_prefill_tokens);
        plan.radix_only_compute_tokens =
            (plan.total_tokens >= plan.stage1_prefix_tokens)
                ? (plan.total_tokens - plan.stage1_prefix_tokens)
                : 0U;

        // Baseline: pure CacheBlend without Stage 1 exact prefix tree would
        // still pay HKVD + boundary recompute on the prefix span.
        std::size_t prefix_as_cacheblend_recompute = 0U;
        if (plan.stage1_prefix_tokens > 0U) {
            const std::size_t p_len = plan.stage1_prefix_tokens;
            const std::size_t p_bound =
                std::min(p_len, config_.boundary_tokens_per_chunk);
            const std::size_t p_hkvd = static_cast<std::size_t>(std::ceil(
                static_cast<double>(p_len) * config_.hkvd_recompute_ratio));
            prefix_as_cacheblend_recompute = std::min(
                p_len, causal_radix_cacheblend_sat_add(p_hkvd, p_bound));
        }
        plan.cacheblend_only_compute_tokens = causal_radix_cacheblend_sat_add(
            prefix_as_cacheblend_recompute, plan.effective_compute_tokens);

        plan.all_prefix_hit =
            (plan.stage1_prefix_tokens == plan.total_tokens) &&
            (plan.effective_compute_tokens == 0U);
        plan.all_miss = (plan.stage1_prefix_tokens == 0U) &&
                        (plan.stage2_cached_rag_tokens == 0U);

        // Compute finite, overflow/div-by-zero safe TTFT speedups.
        const double total_d = static_cast<double>(plan.total_tokens);
        const double eff_denom = static_cast<double>(
            std::max<std::size_t>(1U, plan.effective_compute_tokens));
        const double radix_denom = static_cast<double>(
            std::max<std::size_t>(1U, plan.radix_only_compute_tokens));
        const double cb_denom = static_cast<double>(
            std::max<std::size_t>(1U, plan.cacheblend_only_compute_tokens));

        plan.ttft_speedup_vs_full = total_d / eff_denom;
        plan.radix_only_ttft_speedup = total_d / radix_denom;
        plan.cacheblend_only_ttft_speedup = total_d / cb_denom;
        plan.speedup_vs_radix_only = radix_denom / eff_denom;
        plan.speedup_vs_cacheblend_only = cb_denom / eff_denom;

        if (plan.total_tokens > plan.effective_compute_tokens) {
            stats_.cumulative_tokens_saved += static_cast<std::uint64_t>(
                plan.total_tokens - plan.effective_compute_tokens);
        }
    }

    void enforce_rag_lru_cap() {
        while (rag_lru_.size() > config_.max_rag_chunk_entries) {
            const std::uint64_t victim_hash = rag_lru_.back().content_hash;
            rag_index_.erase(victim_hash);
            rag_lru_.pop_back();
        }
    }

    [[nodiscard]] bool has_registered_prefix_exact(
        std::span<const std::int32_t> tokens) const noexcept {
        if (tokens.empty() || prefix_root_ == nullptr) {
            return false;
        }
        const RadixNode* curr = prefix_root_.get();
        std::size_t pos = 0U;
        while (pos < tokens.size()) {
            auto it = curr->children.find(tokens[pos]);
            if (it == curr->children.end()) {
                return false;
            }
            const RadixNode* child = it->second.get();
            const std::size_t edge_len = child->edge_tokens.size();
            if (tokens.size() - pos < edge_len) {
                return false;
            }
            for (std::size_t i = 0U; i < edge_len; ++i) {
                if (child->edge_tokens[i] != tokens[pos + i]) {
                    return false;
                }
            }
            pos += edge_len;
            curr = child;
        }
        return curr->is_registered_end;
    }

    void find_oldest_leaf_dfs(RadixNode* node,
                              RadixNode*& best_parent,
                              std::int32_t& best_key,
                              std::uint64_t& oldest_tick) noexcept {
        for (auto& [key, child_ptr] : node->children) {
            if (child_ptr->children.empty()) {
                if (best_parent == nullptr ||
                    child_ptr->last_access_tick < oldest_tick) {
                    oldest_tick = child_ptr->last_access_tick;
                    best_parent = node;
                    best_key = key;
                }
            } else {
                find_oldest_leaf_dfs(child_ptr.get(), best_parent, best_key,
                                     oldest_tick);
            }
        }
    }

    // Prunes empty unregistered nodes and compresses single-child unregistered
    // internal nodes so no stale split nodes remain after eviction.
    void prune_and_compress_node(RadixNode* node) {
        for (auto it = node->children.begin(); it != node->children.end();) {
            RadixNode* child = it->second.get();
            prune_and_compress_node(child);
            if (!child->is_registered_end && child->children.empty()) {
                it = node->children.erase(it);
                if (prefix_node_count_ > 0U) {
                    --prefix_node_count_;
                }
                continue;
            }
            if (!child->is_registered_end && child->children.size() == 1U) {
                auto only_it = child->children.begin();
                std::unique_ptr<RadixNode> grand = std::move(only_it->second);
                grand->edge_tokens.insert(grand->edge_tokens.begin(),
                                          child->edge_tokens.begin(),
                                          child->edge_tokens.end());
                it->second = std::move(grand);
                if (prefix_node_count_ > 0U) {
                    --prefix_node_count_;
                }
            }
            ++it;
        }
    }

    bool evict_oldest_prefix_leaf() {
        if (prefix_root_ == nullptr || prefix_root_->children.empty()) {
            return false;
        }
        RadixNode* best_parent = nullptr;
        std::int32_t best_key = 0;
        std::uint64_t oldest_tick = std::numeric_limits<std::uint64_t>::max();
        find_oldest_leaf_dfs(prefix_root_.get(), best_parent, best_key,
                             oldest_tick);
        if (best_parent == nullptr) {
            return false;
        }
        auto it = best_parent->children.find(best_key);
        if (it == best_parent->children.end()) {
            return false;
        }
        if (it->second->is_registered_end && prefix_entry_count_ > 0U) {
            --prefix_entry_count_;
        }
        best_parent->children.erase(it);
        if (prefix_node_count_ > 0U) {
            --prefix_node_count_;
        }
        prune_and_compress_node(prefix_root_.get());
        return true;
    }

    void enforce_prefix_entry_cap() {
        if (config_.max_prefix_entries == 0U) {
            if (prefix_root_ != nullptr) {
                prefix_root_->children.clear();
            }
            prefix_node_count_ = 0U;
            prefix_entry_count_ = 0U;
            return;
        }
        while (prefix_entry_count_ > config_.max_prefix_entries &&
               prefix_node_count_ > 0U) {
            if (!evict_oldest_prefix_leaf()) {
                break;
            }
        }
    }

    CausalRadixCacheBlendConfig config_;
    std::unique_ptr<RadixNode> prefix_root_;
    std::size_t prefix_node_count_ = 0U;
    std::size_t prefix_entry_count_ = 0U;
    std::uint64_t clock_ = 0ULL;

    std::list<RagChunkEntry> rag_lru_;
    std::unordered_map<std::uint64_t, std::list<RagChunkEntry>::iterator>
        rag_index_;

    CausalRadixCacheBlendStats stats_;
};

}  // namespace strata::core
