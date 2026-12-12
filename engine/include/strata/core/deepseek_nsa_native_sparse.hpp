#pragma once
// engine/include/strata/core/deepseek_nsa_native_sparse.hpp
//
// Pack 21 Lane 6 (Track B1: SOTA Import #4):
// DeepSeek NSA (Native Sparse Attention, ACL 2025 Best Paper, arXiv:2502.11089)
// Hardware-Aligned 3-Branch Sparse Attention Router.
//
// Hardware alignment target:
//   - AMD RDNA 3 (RX 7800 XT / gfx1101) Wave32 tiles (l=32 = 1x Wave32,
//     l'=64 = 2x Wave32, w=512 = 16x Wave32) and 64 MiB Infinity Cache (MALL)
//     128-byte cache lines.
//
// Architecture (3 parallel attention branches + learned sigmoid gate fusion):
//   - Branch 1 (Compression): coarse blocks of length l=32, stride d=16.
//   - Branch 2 (Selection):   fine-grained blocks of length l'=64, selecting
//                             top n=16 blocks (always pinning 1 initial sink
//                             block + 2 local blocks) using importance scores
//                             projected directly from Branch 1 compressed
//                             attention weights (zero redundant QK^T).
//   - Branch 3 (Sliding Window): local recent window of w=512 tokens.
//   - Gated Fusion: O = g_cmp * O_cmp + g_slc * O_slc + g_win * O_win,
//                   with sigmoid gates g in [0, 1].
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (unique DeepSeekNsa* names).
//   - Dynamic env toggle STRATA_DEEPSEEK_NSA (default OFF; NEVER static-cached).
//   - Full NaN / Inf / short-sequence / bounds / overflow safety.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvDeepSeekNsa = "STRATA_DEEPSEEK_NSA";

// Paper-exact DeepSeek NSA hyperparameters (arXiv:2502.11089, Section 3 & 4).
inline constexpr std::size_t kDeepSeekNsaDefaultCompressLen = 32u;     // l
inline constexpr std::size_t kDeepSeekNsaDefaultCompressStride = 16u;  // d
inline constexpr std::size_t kDeepSeekNsaDefaultSelectLen = 64u;       // l'
inline constexpr std::size_t kDeepSeekNsaDefaultTopN = 16u;            // n
inline constexpr std::size_t kDeepSeekNsaDefaultWindow = 512u;         // w
inline constexpr std::size_t kDeepSeekNsaDefaultPinInitial = 1u;       // initial sink block(s)
inline constexpr std::size_t kDeepSeekNsaDefaultPinLocal = 2u;         // local recent block(s)

// RDNA 3 (gfx1101) hardware alignment constants.
inline constexpr std::size_t kDeepSeekNsaRdna3WaveSize = 32u;
inline constexpr std::size_t kDeepSeekNsaRdna3CacheLineBytes = 128u;
inline constexpr std::uint64_t kDeepSeekNsaRdna3MallBytes = kRdna3MallBytes;  // 64 MiB

// Dynamic env toggle: reads STRATA_DEEPSEEK_NSA on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool deepseek_nsa_enabled() noexcept {
    return env_flag_enabled(kEnvDeepSeekNsa);
}

// Configuration for DeepSeek NSA 3-branch router.
// Defaults match paper-exact geometry: l=32, d=16, l'=64, n=16, w=512, pin_initial=1, pin_local=2.
struct DeepSeekNsaConfig {
    std::size_t compress_block_len = kDeepSeekNsaDefaultCompressLen;     // l  = 32
    std::size_t compress_stride = kDeepSeekNsaDefaultCompressStride;     // d  = 16
    std::size_t select_block_len = kDeepSeekNsaDefaultSelectLen;         // l' = 64
    std::size_t top_n = kDeepSeekNsaDefaultTopN;                         // n  = 16
    std::size_t window = kDeepSeekNsaDefaultWindow;                      // w  = 512
    std::size_t pin_initial = kDeepSeekNsaDefaultPinInitial;             // 1 sink block
    std::size_t pin_local = kDeepSeekNsaDefaultPinLocal;                 // 2 local blocks

    bool is_valid() const noexcept {
        return compress_block_len > 0u &&
               compress_stride > 0u &&
               compress_stride <= compress_block_len &&
               select_block_len > 0u &&
               top_n > 0u;
    }

    // Verifies block dimensions align cleanly to RDNA 3 Wave32 tiles.
    bool is_rdna3_wave32_aligned() const noexcept {
        return is_valid() &&
               (compress_block_len % kDeepSeekNsaRdna3WaveSize == 0u) &&
               (select_block_len % kDeepSeekNsaRdna3WaveSize == 0u) &&
               (window % kDeepSeekNsaRdna3WaveSize == 0u);
    }

    // Returns a safe config with any invalid zero/out-of-range fields restored to defaults.
    DeepSeekNsaConfig sanitized() const noexcept {
        DeepSeekNsaConfig out = *this;
        if (out.compress_block_len == 0u) {
            out.compress_block_len = kDeepSeekNsaDefaultCompressLen;
        }
        if (out.compress_stride == 0u) {
            out.compress_stride = std::min(kDeepSeekNsaDefaultCompressStride, out.compress_block_len);
        } else if (out.compress_stride > out.compress_block_len) {
            out.compress_stride = out.compress_block_len;
        }
        if (out.select_block_len == 0u) {
            out.select_block_len = kDeepSeekNsaDefaultSelectLen;
        }
        if (out.top_n == 0u) {
            out.top_n = kDeepSeekNsaDefaultTopN;
        }
        return out;
    }
};

// Half-open token range [start_token, end_token) for a compressed or selection block.
struct DeepSeekNsaBlockRange {
    std::size_t block_id = 0u;
    std::size_t start_token = 0u;
    std::size_t end_token = 0u;

    std::size_t length() const noexcept {
        return (end_token > start_token) ? (end_token - start_token) : 0u;
    }
};

// Sigmoid gate triple (g_cmp, g_slc, g_win) in [0, 1].
struct DeepSeekNsaGateWeights {
    float g_cmp = 0.0f;
    float g_slc = 0.0f;
    float g_win = 0.0f;
};

// Memory-access reduction and decode bandwidth speedup telemetry vs full attention.
struct DeepSeekNsaSpeedupMetrics {
    std::size_t seq_len = 0u;
    std::size_t compressed_tokens = 0u;     // Branch 1 compressed KV entries accessed
    std::size_t selected_tokens = 0u;       // Branch 2 fine-grained selected KV tokens
    std::size_t window_tokens = 0u;         // Branch 3 sliding-window KV tokens
    std::size_t total_sparse_tokens = 0u;   // Sum of KV token accesses across all 3 branches
    double token_access_reduction = 1.0;    // seq_len / total_sparse_tokens
    double decode_bandwidth_speedup = 1.0;  // full_kv_bytes / sparse_kv_bytes
    std::uint64_t full_kv_bytes = 0u;
    std::uint64_t sparse_kv_bytes = 0u;
    bool fits_in_rdna3_mall = true;         // sparse_kv_bytes <= 64 MiB Infinity Cache
};

// Complete routing plan produced for a query step at context length seq_len.
struct DeepSeekNsaRoutePlan {
    std::size_t seq_len = 0u;
    std::size_t num_compressed_blocks = 0u;
    std::size_t num_selection_blocks = 0u;
    std::vector<std::size_t> selected_block_ids;  // Strictly sorted ascending, unique
    std::vector<float> selection_scores;          // Projected importance per selection block
    std::size_t window_start = 0u;
    std::size_t window_end = 0u;
    std::size_t pinned_initial_count = 0u;
    std::size_t pinned_local_count = 0u;
    bool used_sparse_routing = true;
    DeepSeekNsaSpeedupMetrics metrics{};
};

namespace nsa_detail {

inline float nsa_clamp_finite_float(double v) noexcept {
    if (!std::isfinite(v)) {
        return 0.0f;
    }
    const double max_f = static_cast<double>(std::numeric_limits<float>::max());
    if (v > max_f) {
        return std::numeric_limits<float>::max();
    }
    if (v < -max_f) {
        return -std::numeric_limits<float>::max();
    }
    return static_cast<float>(v);
}

inline std::uint64_t nsa_saturating_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

inline std::size_t nsa_saturating_add_size(std::size_t a, std::size_t b) noexcept {
    if (a > std::numeric_limits<std::size_t>::max() - b) {
        return std::numeric_limits<std::size_t>::max();
    }
    return a + b;
}

inline std::size_t nsa_ceil_div(std::size_t num, std::size_t den) noexcept {
    if (num == 0u || den == 0u) {
        return 0u;
    }
    return ((num - 1u) / den) + 1u;
}

inline float nsa_sanitize_gate(float g) noexcept {
    if (std::isnan(g)) {
        return 0.0f;
    }
    if (g <= 0.0f) {
        return 0.0f;
    }
    if (g >= 1.0f) {
        return 1.0f;
    }
    return g;
}

inline double nsa_sanitize_finite(float v) noexcept {
    return std::isfinite(v) ? static_cast<double>(v) : 0.0;
}

}  // namespace nsa_detail

// Hardware-aligned 3-branch DeepSeek NSA sparse attention router.
class DeepSeekNsaRouter {
public:
    explicit DeepSeekNsaRouter(DeepSeekNsaConfig cfg = {}) noexcept
        : config_(cfg.sanitized()) {}

    const DeepSeekNsaConfig& config() const noexcept { return config_; }

    // Branch 1: number of compressed blocks for sequence length seq_len.
    // For seq_len >= l: floor((seq_len - l) / d) + 1 (DeepSeek NSA Eq. 7).
    // For 0 < seq_len < l: 1 partial compressed block covering [0, seq_len).
    // For seq_len == 0: 0 blocks.
    std::size_t num_compressed_blocks(std::size_t seq_len) const noexcept {
        if (seq_len == 0u) {
            return 0u;
        }
        if (seq_len < config_.compress_block_len) {
            return 1u;
        }
        return ((seq_len - config_.compress_block_len) / config_.compress_stride) + 1u;
    }

    // Branch 2: number of fine-grained selection blocks of length l' for seq_len.
    std::size_t num_selection_blocks(std::size_t seq_len) const noexcept {
        return nsa_detail::nsa_ceil_div(seq_len, config_.select_block_len);
    }

    // Half-open token span [start, end) of compressed block block_id.
    DeepSeekNsaBlockRange compressed_block_range(std::size_t block_id,
                                                 std::size_t seq_len) const noexcept {
        const std::size_t n_cmp = num_compressed_blocks(seq_len);
        if (block_id >= n_cmp) {
            return {block_id, seq_len, seq_len};
        }
        if (seq_len < config_.compress_block_len) {
            return {0u, 0u, seq_len};
        }
        const std::size_t start = block_id * config_.compress_stride;
        const std::size_t end = std::min(nsa_detail::nsa_saturating_add_size(start, config_.compress_block_len),
                                         seq_len);
        return {block_id, start, end};
    }

    // Half-open token span [start, end) of selection block block_id.
    DeepSeekNsaBlockRange selection_block_range(std::size_t block_id,
                                                std::size_t seq_len) const noexcept {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (block_id >= n_slc) {
            return {block_id, seq_len, seq_len};
        }
        const std::size_t start = block_id * config_.select_block_len;
        const std::size_t end = std::min(nsa_detail::nsa_saturating_add_size(start, config_.select_block_len),
                                         seq_len);
        return {block_id, start, end};
    }

    // Branch 3: half-open sliding window [start, end) of the most recent w tokens.
    std::pair<std::size_t, std::size_t> sliding_window_range(std::size_t seq_len) const noexcept {
        if (seq_len == 0u || config_.window == 0u) {
            return {seq_len, seq_len};
        }
        const std::size_t start = (seq_len > config_.window) ? (seq_len - config_.window) : 0u;
        return {start, seq_len};
    }

    // Projects Branch 1 compressed-block attention scores directly onto Branch 2
    // selection-block importance scores via exact token-overlap weighting (zero redundant QK^T).
    //
    // Conservation property: for any non-negative finite cmp_scores,
    //   sum_j selection_scores[j] == sum_m cmp_scores[m]
    // because each compressed block m distributes its weight across overlapping
    // selection blocks j proportionally to overlap_tokens / cmp_block_len.
    // Non-finite (NaN / Inf) or negative compressed scores are sanitized to 0.0.
    std::vector<float> project_compressed_scores(std::size_t seq_len,
                                                 const float* cmp_scores,
                                                 std::size_t cmp_count) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) {
            return {};
        }
        std::vector<double> accum(n_slc, 0.0);
        if (cmp_scores == nullptr || cmp_count == 0u) {
            return std::vector<float>(n_slc, 0.0f);
        }

        const std::size_t n_cmp = std::min(cmp_count, num_compressed_blocks(seq_len));
        const std::size_t l_prime = config_.select_block_len;

        for (std::size_t m = 0u; m < n_cmp; ++m) {
            const float raw = cmp_scores[m];
            if (!std::isfinite(raw) || raw <= 0.0f) {
                continue;
            }
            const DeepSeekNsaBlockRange cmp_r = compressed_block_range(m, seq_len);
            const std::size_t cmp_len = cmp_r.length();
            if (cmp_len == 0u) {
                continue;
            }

            const std::size_t j_begin = cmp_r.start_token / l_prime;
            const std::size_t j_end = std::min((cmp_r.end_token - 1u) / l_prime, n_slc - 1u);
            const double score_d = static_cast<double>(raw);
            const double inv_cmp_len = 1.0 / static_cast<double>(cmp_len);

            for (std::size_t j = j_begin; j <= j_end; ++j) {
                const std::size_t sel_start = j * l_prime;
                const std::size_t sel_end = std::min(nsa_detail::nsa_saturating_add_size(sel_start, l_prime),
                                                     seq_len);
                const std::size_t ov_start = std::max(cmp_r.start_token, sel_start);
                const std::size_t ov_end = std::min(cmp_r.end_token, sel_end);
                if (ov_end > ov_start) {
                    const double weight = static_cast<double>(ov_end - ov_start) * inv_cmp_len;
                    accum[j] += score_d * weight;
                }
            }
        }

        std::vector<float> projected(n_slc, 0.0f);
        for (std::size_t j = 0u; j < n_slc; ++j) {
            projected[j] = nsa_detail::nsa_clamp_finite_float(accum[j]);
        }
        return projected;
    }

    std::vector<float> project_compressed_scores(std::size_t seq_len,
                                                 const std::vector<float>& cmp_scores) const {
        return project_compressed_scores(seq_len, cmp_scores.data(), cmp_scores.size());
    }

    // GQA-aware projection (DeepSeek NSA Eq. 10): sums projected selection-block
    // importance scores across all query heads sharing the same KV head group.
    std::vector<float> project_compressed_scores_gqa(
        std::size_t seq_len,
        const std::vector<std::vector<float>>& head_cmp_scores) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) {
            return {};
        }
        std::vector<double> total(n_slc, 0.0);
        for (const auto& h_scores : head_cmp_scores) {
            const std::vector<float> proj = project_compressed_scores(seq_len, h_scores);
            for (std::size_t j = 0u; j < n_slc; ++j) {
                if (std::isfinite(proj[j])) {
                    total[j] += static_cast<double>(proj[j]);
                }
            }
        }
        std::vector<float> out(n_slc, 0.0f);
        for (std::size_t j = 0u; j < n_slc; ++j) {
            out[j] = nsa_detail::nsa_clamp_finite_float(total[j]);
        }
        return out;
    }

    // Selects up to top_n sorted unique selection block IDs, always pinning:
    //   - first pin_initial sink blocks [0, pin_initial)
    //   - last pin_local local blocks [n_slc - pin_local, n_slc)
    // Remaining slots are filled by highest selection_scores (deterministic tie-break: lower ID).
    std::vector<std::size_t> select_top_blocks(std::size_t seq_len,
                                               const std::vector<float>& selection_scores) const {
        const std::size_t n_slc = num_selection_blocks(seq_len);
        if (n_slc == 0u) {
            return {};
        }
        const std::size_t target_n = std::min(config_.top_n, n_slc);
        if (target_n == n_slc) {
            std::vector<std::size_t> all(n_slc);
            std::iota(all.begin(), all.end(), std::size_t{0u});
            return all;
        }

        std::vector<std::uint8_t> is_pinned(n_slc, 0u);
        std::vector<std::size_t> selected;
        selected.reserve(target_n);

        // 1. Pin initial sink blocks [0, pin_initial).
        const std::size_t init_cnt = std::min(config_.pin_initial, target_n);
        for (std::size_t j = 0u; j < init_cnt; ++j) {
            is_pinned[j] = 1u;
            selected.push_back(j);
        }

        // 2. Pin local recent blocks from the tail, respecting remaining target_n budget.
        const std::size_t remaining_after_init = target_n - selected.size();
        const std::size_t local_cnt = std::min(config_.pin_local, remaining_after_init);
        for (std::size_t offset = 0u; offset < local_cnt; ++offset) {
            const std::size_t j = (n_slc - 1u) - offset;
            if (!is_pinned[j]) {
                is_pinned[j] = 1u;
                selected.push_back(j);
            }
        }

        // 3. Fill remaining slots by descending importance score (non-finite -> -inf).
        const std::size_t dynamic_slots = target_n - selected.size();
        if (dynamic_slots > 0u) {
            struct Candidate {
                std::size_t id;
                float score;
            };
            std::vector<Candidate> candidates;
            candidates.reserve(n_slc - selected.size());
            const float neg_inf = -std::numeric_limits<float>::infinity();

            for (std::size_t j = 0u; j < n_slc; ++j) {
                if (is_pinned[j]) {
                    continue;
                }
                float s = neg_inf;
                if (j < selection_scores.size() && std::isfinite(selection_scores[j])) {
                    s = selection_scores[j];
                }
                candidates.push_back({j, s});
            }

            auto cmp = [](const Candidate& a, const Candidate& b) noexcept {
                if (a.score != b.score) {
                    return a.score > b.score;
                }
                return a.id < b.id;
            };

            if (dynamic_slots < candidates.size()) {
                std::nth_element(candidates.begin(),
                                 candidates.begin() + static_cast<std::ptrdiff_t>(dynamic_slots),
                                 candidates.end(),
                                 cmp);
                candidates.resize(dynamic_slots);
            }
            for (const auto& c : candidates) {
                selected.push_back(c.id);
            }
        }

        std::sort(selected.begin(), selected.end());
        selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
        return selected;
    }

    // Computes exact token-access reduction and decode memory-bandwidth speedup vs full attention.
    DeepSeekNsaSpeedupMetrics estimate_speedup(std::size_t seq_len,
                                               std::size_t bytes_per_kv_token = 256u) const noexcept {
        DeepSeekNsaSpeedupMetrics m{};
        m.seq_len = seq_len;
        if (seq_len == 0u) {
            m.token_access_reduction = 1.0;
            m.decode_bandwidth_speedup = 1.0;
            m.fits_in_rdna3_mall = true;
            return m;
        }

        const std::size_t n_cmp = num_compressed_blocks(seq_len);
        const std::size_t n_slc = num_selection_blocks(seq_len);
        const std::size_t active_slc_blocks = std::min(config_.top_n, n_slc);

        std::size_t slc_tokens = 0u;
        if (active_slc_blocks >= n_slc) {
            slc_tokens = seq_len;
        } else if (active_slc_blocks > 0u) {
            const std::size_t last_block_len =
                seq_len - (n_slc - 1u) * config_.select_block_len;
            if (config_.pin_local >= 1u && config_.pin_initial < active_slc_blocks) {
                // Tail block is pinned and may be partial; remaining blocks are full l' tokens.
                slc_tokens = (active_slc_blocks - 1u) * config_.select_block_len + last_block_len;
            } else {
                slc_tokens = std::min(seq_len, active_slc_blocks * config_.select_block_len);
            }
        }

        const std::size_t win_tokens = std::min(seq_len, config_.window);
        const std::size_t total_sparse =
            nsa_detail::nsa_saturating_add_size(nsa_detail::nsa_saturating_add_size(n_cmp, slc_tokens),
                                            win_tokens);

        m.compressed_tokens = n_cmp;
        m.selected_tokens = slc_tokens;
        m.window_tokens = win_tokens;
        m.total_sparse_tokens = total_sparse;
        m.token_access_reduction = (total_sparse > 0u)
                                       ? (static_cast<double>(seq_len) /
                                          static_cast<double>(total_sparse))
                                       : 1.0;

        const std::uint64_t bpt = static_cast<std::uint64_t>(bytes_per_kv_token);
        m.full_kv_bytes = nsa_detail::nsa_saturating_mul_u64(static_cast<std::uint64_t>(seq_len), bpt);
        m.sparse_kv_bytes =
            nsa_detail::nsa_saturating_mul_u64(static_cast<std::uint64_t>(total_sparse), bpt);
        m.decode_bandwidth_speedup = (m.sparse_kv_bytes > 0u)
                                         ? (static_cast<double>(m.full_kv_bytes) /
                                            static_cast<double>(m.sparse_kv_bytes))
                                         : m.token_access_reduction;
        m.fits_in_rdna3_mall = (m.sparse_kv_bytes <= kDeepSeekNsaRdna3MallBytes);
        return m;
    }

    // End-to-end routing: projects compressed attention scores, selects top-n pinned blocks,
    // computes sliding window range, and populates exact memory-bandwidth speedup metrics.
    DeepSeekNsaRoutePlan route(std::size_t seq_len,
                               const std::vector<float>& cmp_scores,
                               std::size_t bytes_per_kv_token = 256u) const {
        DeepSeekNsaRoutePlan plan{};
        plan.seq_len = seq_len;
        plan.num_compressed_blocks = num_compressed_blocks(seq_len);
        plan.num_selection_blocks = num_selection_blocks(seq_len);
        const auto [win_s, win_e] = sliding_window_range(seq_len);
        plan.window_start = win_s;
        plan.window_end = win_e;
        plan.used_sparse_routing = true;

        if (seq_len == 0u) {
            plan.metrics = estimate_speedup(0u, bytes_per_kv_token);
            return plan;
        }

        plan.selection_scores = project_compressed_scores(seq_len, cmp_scores);
        plan.selected_block_ids = select_top_blocks(seq_len, plan.selection_scores);

        const std::size_t target_n = std::min(config_.top_n, plan.num_selection_blocks);
        plan.pinned_initial_count = std::min(config_.pin_initial, target_n);
        const std::size_t rem = target_n - plan.pinned_initial_count;
        plan.pinned_local_count = std::min(config_.pin_local, rem);

        plan.metrics = estimate_speedup(seq_len, bytes_per_kv_token);
        return plan;
    }

    // Dynamic env-gated routing: when STRATA_DEEPSEEK_NSA != "1", returns a dense fallback
    // plan covering all selection blocks with used_sparse_routing = false.
    DeepSeekNsaRoutePlan route_if_enabled(std::size_t seq_len,
                                          const std::vector<float>& cmp_scores,
                                          std::size_t bytes_per_kv_token = 256u) const {
        if (deepseek_nsa_enabled()) {
            return route(seq_len, cmp_scores, bytes_per_kv_token);
        }

        DeepSeekNsaRoutePlan dense{};
        dense.seq_len = seq_len;
        dense.num_compressed_blocks = num_compressed_blocks(seq_len);
        dense.num_selection_blocks = num_selection_blocks(seq_len);
        dense.selected_block_ids.resize(dense.num_selection_blocks);
        std::iota(dense.selected_block_ids.begin(), dense.selected_block_ids.end(), std::size_t{0u});
        dense.window_start = 0u;
        dense.window_end = seq_len;
        dense.used_sparse_routing = false;
        dense.metrics.seq_len = seq_len;
        dense.metrics.selected_tokens = seq_len;
        dense.metrics.total_sparse_tokens = seq_len;
        dense.metrics.token_access_reduction = 1.0;
        dense.metrics.decode_bandwidth_speedup = 1.0;
        const std::uint64_t bpt = static_cast<std::uint64_t>(bytes_per_kv_token);
        dense.metrics.full_kv_bytes =
            nsa_detail::nsa_saturating_mul_u64(static_cast<std::uint64_t>(seq_len), bpt);
        dense.metrics.sparse_kv_bytes = dense.metrics.full_kv_bytes;
        dense.metrics.fits_in_rdna3_mall = (dense.metrics.full_kv_bytes <= kDeepSeekNsaRdna3MallBytes);
        return dense;
    }

    // Numerically stable sigmoid(x) in [0, 1]; NaN -> 0.5f, +Inf -> 1.0f, -Inf -> 0.0f.
    static float stable_sigmoid(float x) noexcept {
        if (std::isnan(x)) {
            return 0.5f;
        }
        if (x >= 0.0f) {
            if (x > 80.0f) {
                return 1.0f;
            }
            const double e = std::exp(-static_cast<double>(x));
            return static_cast<float>(1.0 / (1.0 + e));
        }
        if (x < -80.0f) {
            return 0.0f;
        }
        const double e = std::exp(static_cast<double>(x));
        return static_cast<float>(e / (1.0 + e));
    }

    static DeepSeekNsaGateWeights sigmoid_gates(float logit_cmp,
                                                float logit_slc,
                                                float logit_win) noexcept {
        return {
            stable_sigmoid(logit_cmp),
            stable_sigmoid(logit_slc),
            stable_sigmoid(logit_win),
        };
    }

    // 3-branch gated fusion: O = g_cmp * O_cmp + g_slc * O_slc + g_win * O_win.
    // Gates are clamped to [0, 1] (NaN -> 0.0f). Non-finite elements in any branch
    // are sanitized to 0.0 before multiplication (preventing 0 * NaN / 0 * Inf).
    // Returns false only if dim > 0 and out == nullptr.
    static bool fuse_three_branch_outputs(const float* o_cmp,
                                          const float* o_slc,
                                          const float* o_win,
                                          std::size_t dim,
                                          float g_cmp,
                                          float g_slc,
                                          float g_win,
                                          float* out) noexcept {
        if (dim == 0u) {
            return true;
        }
        if (out == nullptr) {
            return false;
        }

        const double gc = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_cmp));
        const double gs = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_slc));
        const double gw = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_win));

        for (std::size_t i = 0u; i < dim; ++i) {
            const double vc = (o_cmp != nullptr) ? nsa_detail::nsa_sanitize_finite(o_cmp[i]) : 0.0;
            const double vs = (o_slc != nullptr) ? nsa_detail::nsa_sanitize_finite(o_slc[i]) : 0.0;
            const double vw = (o_win != nullptr) ? nsa_detail::nsa_sanitize_finite(o_win[i]) : 0.0;
            const double fused = gc * vc + gs * vs + gw * vw;
            out[i] = nsa_detail::nsa_clamp_finite_float(fused);
        }
        return true;
    }

    // Vector convenience overload for 3-branch gated fusion.
    // Handles mismatched vector lengths safely by treating out-of-range lanes as 0.0f
    // up to max(o_cmp.size(), o_slc.size(), o_win.size()).
    static std::vector<float> fuse_three_branch_outputs(const std::vector<float>& o_cmp,
                                                        const std::vector<float>& o_slc,
                                                        const std::vector<float>& o_win,
                                                        float g_cmp,
                                                        float g_slc,
                                                        float g_win) {
        const std::size_t dim = std::max({o_cmp.size(), o_slc.size(), o_win.size()});
        if (dim == 0u) {
            return {};
        }
        const double gc = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_cmp));
        const double gs = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_slc));
        const double gw = static_cast<double>(nsa_detail::nsa_sanitize_gate(g_win));

        std::vector<float> out(dim, 0.0f);
        for (std::size_t i = 0u; i < dim; ++i) {
            const double vc = (i < o_cmp.size()) ? nsa_detail::nsa_sanitize_finite(o_cmp[i]) : 0.0;
            const double vs = (i < o_slc.size()) ? nsa_detail::nsa_sanitize_finite(o_slc[i]) : 0.0;
            const double vw = (i < o_win.size()) ? nsa_detail::nsa_sanitize_finite(o_win[i]) : 0.0;
            const double fused = gc * vc + gs * vs + gw * vw;
            out[i] = nsa_detail::nsa_clamp_finite_float(fused);
        }
        return out;
    }

    // Fuses 3 branch outputs directly from raw gate logits via stable sigmoid.
    static std::vector<float> fuse_three_branch_outputs_from_logits(
        const std::vector<float>& o_cmp,
        const std::vector<float>& o_slc,
        const std::vector<float>& o_win,
        float logit_cmp,
        float logit_slc,
        float logit_win) {
        const DeepSeekNsaGateWeights g = sigmoid_gates(logit_cmp, logit_slc, logit_win);
        return fuse_three_branch_outputs(o_cmp, o_slc, o_win, g.g_cmp, g.g_slc, g.g_win);
    }

private:
    DeepSeekNsaConfig config_{};
};

}  // namespace strata::core
