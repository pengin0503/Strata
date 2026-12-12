// SPDX-License-Identifier: MIT
// engine/include/strata/core/shadowkv_quest_selector.hpp
//
// Pack 20 Lane 3 (Track B: SOTA Harvest Wave 2)
// ShadowKV (ICML 2025) + QUEST (Query-Aware Sparsity) Long-Context (128K-1M)
// Sparse KV Page Selector & Selective CPU-RAM -> GPU V-Page Gather Planner.
//
// Core Invariants:
//   1. Dynamic runtime toggle shadowkv_quest_enabled() reads STRATA_SHADOWKV_QUEST
//      on every invocation (NEVER static-const cached; default OFF).
//   2. QuestPageIndex maintains incremental per-page elementwise bounding boxes
//      k_min[head_dim] and k_max[head_dim] as tokens append.
//   3. Exact QUEST upper-bound query-page score:
//        score(q, page) = sum_d max(q[d] * k_min[d], q[d] * k_max[d])
//      Accumulated in IEEE-754 double for monotonic rounding, mathematically
//      guaranteeing score(q, page) >= max_{t in page} <q, k_t> for all finite q, k.
//   4. ShadowKvSparseSelector selects top-K highest upper-bound pages while ALWAYS
//      pinning sink_pages (initial attention sinks) and recent_pages (local window),
//      returning sorted unique page IDs, ShadowKV CPU-RAM -> GPU V-page gather
//      transfer byte budget (0-SSD PASS), and sparsity ratio.
//   5. Full NaN/Inf, empty-index, bounds, overflow, and zero-budget safety.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kShadowKvQuestEnvVar = "STRATA_SHADOWKV_QUEST";

namespace shadowkv_quest_detail {

inline bool parse_env_truthy(const char* raw) noexcept {
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  if (std::strcmp(raw, "1") == 0) {
    return true;
  }
  auto eq_icase = [](const char* a, const char* b) noexcept -> bool {
    while (*a != '\0' && *b != '\0') {
      char ca = *a;
      char cb = *b;
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
      if (ca != cb) return false;
      ++a;
      ++b;
    }
    return *a == '\0' && *b == '\0';
  };
  return eq_icase(raw, "true") || eq_icase(raw, "on") || eq_icase(raw, "yes");
}

inline bool is_finite_vec(const float* data, std::size_t n) noexcept {
  if (data == nullptr) {
    return false;
  }
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(data[i])) {
      return false;
    }
  }
  return true;
}

inline uint64_t saturating_mul_u64(uint64_t a, uint64_t b) noexcept {
  if (a == 0 || b == 0) {
    return 0;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return std::numeric_limits<uint64_t>::max();
  }
  return a * b;
}

}  // namespace shadowkv_quest_detail

/// Dynamic runtime toggle reading STRATA_SHADOWKV_QUEST on every invocation.
/// NEVER static-const cached. Default OFF when unset or falsy.
inline bool shadowkv_quest_enabled() noexcept {
  return shadowkv_quest_detail::parse_env_truthy(std::getenv(kShadowKvQuestEnvVar));
}

// ---------------------------------------------------------------------------
// QuestPageIndex: Incremental Per-Page Key Min/Max Bounding-Box Index
// ---------------------------------------------------------------------------

class QuestPageIndex {
 public:
  explicit QuestPageIndex(uint32_t head_dim = 128, uint32_t page_size = 16) noexcept
      : head_dim_(head_dim), page_size_(page_size) {}

  void reset() noexcept {
    k_min_.clear();
    k_max_.clear();
    page_token_counts_.clear();
    total_tokens_ = 0;
  }

  void reserve_pages(uint32_t expected_pages) {
    if (head_dim_ == 0 || expected_pages == 0) {
      return;
    }
    const std::size_t pages_sz = static_cast<std::size_t>(expected_pages);
    const std::size_t dim_sz = static_cast<std::size_t>(head_dim_);
    const std::size_t max_elems = std::min(k_min_.max_size(), k_max_.max_size());
    if (pages_sz > max_elems / dim_sz || pages_sz > page_token_counts_.max_size()) {
      return;
    }
    const std::size_t elems = pages_sz * dim_sz;
    k_min_.reserve(elems);
    k_max_.reserve(elems);
    page_token_counts_.reserve(pages_sz);
  }

  /// Incrementally appends a single token's Key vector into the active page,
  /// opening a new page whenever the current page reaches `page_size_`.
  /// Rejects null pointers, dimension mismatches, and any NaN/Inf coordinate.
  bool append_key(const float* key, std::size_t dim) {
    if (head_dim_ == 0 || page_size_ == 0 || key == nullptr ||
        dim != static_cast<std::size_t>(head_dim_)) {
      return false;
    }
    if (!shadowkv_quest_detail::is_finite_vec(key, dim)) {
      return false;
    }

    if (page_token_counts_.empty() || page_token_counts_.back() >= page_size_) {
      if (page_token_counts_.size() >=
          static_cast<std::size_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
      }
      const std::size_t offset = k_min_.size();
      const std::size_t max_elems = std::min(k_min_.max_size(), k_max_.max_size());
      if (dim > max_elems - offset) {
        return false;
      }
      const std::size_t new_elems = offset + dim;
      k_min_.reserve(new_elems);
      k_max_.reserve(new_elems);
      page_token_counts_.reserve(page_token_counts_.size() + 1);
      k_min_.resize(new_elems);
      k_max_.resize(new_elems);
      std::memcpy(k_min_.data() + offset, key, dim * sizeof(float));
      std::memcpy(k_max_.data() + offset, key, dim * sizeof(float));
      page_token_counts_.push_back(1);
    } else {
      const std::size_t page_idx = page_token_counts_.size() - 1;
      const std::size_t offset = page_idx * dim;
      float* pmin = k_min_.data() + offset;
      float* pmax = k_max_.data() + offset;
      for (std::size_t d = 0; d < dim; ++d) {
        const float v = key[d];
        if (v < pmin[d]) pmin[d] = v;
        if (v > pmax[d]) pmax[d] = v;
      }
      ++page_token_counts_.back();
    }

    ++total_tokens_;
    return true;
  }

  bool append_key(std::span<const float> key) {
    return append_key(key.data(), key.size());
  }

  /// Appends a contiguous batch of `num_tokens` key vectors of stride `dim`.
  /// Returns the number of valid tokens successfully appended.
  std::size_t append_keys_batch(const float* keys, std::size_t num_tokens, std::size_t dim) {
    if (keys == nullptr || dim != static_cast<std::size_t>(head_dim_) || head_dim_ == 0 ||
        page_size_ == 0) {
      return 0;
    }
    std::size_t appended = 0;
    for (std::size_t i = 0; i < num_tokens; ++i) {
      if (append_key(keys + i * dim, dim)) {
        ++appended;
      }
    }
    return appended;
  }

  /// Exact QUEST upper-bound query-page score:
  ///   score(q, page) = sum_{d=0}^{head_dim-1} max(q[d] * k_min[d], q[d] * k_max[d])
  /// Guaranteed >= max_{t in page} <q, k_t> for all finite inputs.
  /// Returns -infinity on invalid query (null/dim mismatch/NaN/Inf) or out-of-range page.
  float score_page(const float* query, std::size_t dim, uint32_t page_id) const noexcept {
    if (head_dim_ == 0 || query == nullptr || dim != static_cast<std::size_t>(head_dim_) ||
        page_id >= page_token_counts_.size() || page_token_counts_[page_id] == 0) {
      return -std::numeric_limits<float>::infinity();
    }
    if (!shadowkv_quest_detail::is_finite_vec(query, dim)) {
      return -std::numeric_limits<float>::infinity();
    }
    return score_page_unchecked_finite(query, page_id);
  }

  float score_page(std::span<const float> query, uint32_t page_id) const noexcept {
    return score_page(query.data(), query.size(), page_id);
  }

  /// Scores all pages in the index in a single pass.
  /// Returns false and clears `out_scores` if the query is invalid or the index is empty.
  bool score_all_pages(const float* query,
                       std::size_t dim,
                       std::vector<float>& out_scores) const {
    out_scores.clear();
    if (head_dim_ == 0 || page_token_counts_.empty() || query == nullptr ||
        dim != static_cast<std::size_t>(head_dim_)) {
      return false;
    }
    if (!shadowkv_quest_detail::is_finite_vec(query, dim)) {
      return false;
    }
    const uint32_t pages = num_pages();
    out_scores.resize(pages);
    for (uint32_t p = 0; p < pages; ++p) {
      out_scores[p] = score_page_unchecked_finite(query, p);
    }
    return true;
  }

  bool score_all_pages(std::span<const float> query, std::vector<float>& out_scores) const {
    return score_all_pages(query.data(), query.size(), out_scores);
  }

  uint32_t head_dim() const noexcept { return head_dim_; }
  uint32_t page_size() const noexcept { return page_size_; }
  uint32_t num_pages() const noexcept {
    return static_cast<uint32_t>(page_token_counts_.size());
  }
  uint64_t total_tokens() const noexcept { return total_tokens_; }
  bool empty() const noexcept { return page_token_counts_.empty(); }

  uint32_t page_token_count(uint32_t page_id) const noexcept {
    if (page_id >= page_token_counts_.size()) {
      return 0;
    }
    return page_token_counts_[page_id];
  }

  std::span<const float> page_k_min(uint32_t page_id) const noexcept {
    if (page_id >= page_token_counts_.size() || head_dim_ == 0) {
      return {};
    }
    const std::size_t offset =
        static_cast<std::size_t>(page_id) * static_cast<std::size_t>(head_dim_);
    return std::span<const float>(k_min_.data() + offset, head_dim_);
  }

  std::span<const float> page_k_max(uint32_t page_id) const noexcept {
    if (page_id >= page_token_counts_.size() || head_dim_ == 0) {
      return {};
    }
    const std::size_t offset =
        static_cast<std::size_t>(page_id) * static_cast<std::size_t>(head_dim_);
    return std::span<const float>(k_max_.data() + offset, head_dim_);
  }

 private:
  float score_page_unchecked_finite(const float* query, uint32_t page_id) const noexcept {
    const std::size_t dim = static_cast<std::size_t>(head_dim_);
    const std::size_t offset = static_cast<std::size_t>(page_id) * dim;
    const float* pmin = k_min_.data() + offset;
    const float* pmax = k_max_.data() + offset;

    double acc = 0.0;
    for (std::size_t d = 0; d < dim; ++d) {
      const double qd = static_cast<double>(query[d]);
      const double prod_min = qd * static_cast<double>(pmin[d]);
      const double prod_max = qd * static_cast<double>(pmax[d]);
      acc += (prod_min >= prod_max) ? prod_min : prod_max;
    }

    if (!std::isfinite(acc)) {
      return (acc > 0.0) ? std::numeric_limits<float>::max()
                         : -std::numeric_limits<float>::max();
    }
    if (acc > static_cast<double>(std::numeric_limits<float>::max())) {
      return std::numeric_limits<float>::max();
    }
    if (acc < static_cast<double>(-std::numeric_limits<float>::max())) {
      return -std::numeric_limits<float>::max();
    }
    return static_cast<float>(acc);
  }

  uint32_t head_dim_ = 0;
  uint32_t page_size_ = 0;
  uint64_t total_tokens_ = 0;
  std::vector<float> k_min_;
  std::vector<float> k_max_;
  std::vector<uint32_t> page_token_counts_;
};

// ---------------------------------------------------------------------------
// ShadowKvSparseSelector: Sink + Recent Pinned Top-K QUEST Page Selector
//                         with CPU-RAM -> GPU V-Page Gather Budget Accounting
// ---------------------------------------------------------------------------

struct ShadowKvSelectorConfig {
  uint32_t top_k_pages = 64;          // Total page budget K (including pinned sink + recent)
  uint32_t sink_pages = 2;            // Initial attention-sink pages always pinned
  uint32_t recent_pages = 4;          // Most recent local-window pages always pinned
  uint32_t num_kv_heads = 8;          // KV head count for V-page transfer byte accounting
  uint32_t v_head_dim = 0;            // 0 => infer from QuestPageIndex::head_dim()
  uint32_t v_element_bytes = 2;       // Bytes per V element (default 2 = FP16/BF16)
  uint64_t max_transfer_bytes = 0;    // Optional hard PCIe gather byte cap (0 = uncapped)
};

struct ShadowKvSelectionResult {
  std::vector<uint32_t> selected_page_ids;  // Sorted ascending, unique page IDs
  std::vector<float> selected_scores;       // Aligned QUEST upper-bound scores
  uint32_t total_pages = 0;
  uint32_t pinned_sink_pages = 0;
  uint32_t pinned_recent_pages = 0;
  uint32_t dynamic_selected_pages = 0;
  uint64_t bytes_per_v_page = 0;
  uint64_t v_transfer_bytes = 0;            // CPU-RAM -> GPU sparse V-page gather bytes
  uint64_t dense_v_bytes = 0;               // Unpruned dense V transfer bytes
  uint64_t saved_v_bytes = 0;               // dense_v_bytes - v_transfer_bytes
  double sparsity_ratio = 0.0;              // 1.0 - (selected / total_pages)
  bool query_valid = true;                  // False if query was null/dim-mismatch/NaN/Inf
  bool zero_ssd_pass = true;                // 0-SSD PASS invariant (CPU-RAM -> GPU only)
};

class ShadowKvSparseSelector {
 public:
  explicit ShadowKvSparseSelector(ShadowKvSelectorConfig cfg = {}) noexcept : cfg_(cfg) {}

  const ShadowKvSelectorConfig& config() const noexcept { return cfg_; }
  void set_config(ShadowKvSelectorConfig cfg) noexcept { cfg_ = cfg; }

  /// Computes the byte size of one Value (V) page transferred from CPU RAM to GPU VRAM.
  uint64_t compute_bytes_per_v_page(const QuestPageIndex& index) const noexcept {
    const uint64_t v_dim =
        (cfg_.v_head_dim > 0) ? static_cast<uint64_t>(cfg_.v_head_dim)
                              : static_cast<uint64_t>(index.head_dim());
    uint64_t bytes = shadowkv_quest_detail::saturating_mul_u64(
        static_cast<uint64_t>(index.page_size()),
        static_cast<uint64_t>(cfg_.num_kv_heads));
    bytes = shadowkv_quest_detail::saturating_mul_u64(bytes, v_dim);
    bytes = shadowkv_quest_detail::saturating_mul_u64(
        bytes, static_cast<uint64_t>(cfg_.v_element_bytes));
    return bytes;
  }

  /// Runs ShadowKV + QUEST sparse page selection:
  ///   1. Pins initial `sink_pages` and trailing `recent_pages`.
  ///   2. Scores middle candidate pages via exact QUEST upper bound and selects
  ///      the highest-scoring pages to fill the remaining `top_k_pages` budget
  ///      (further bounded by `max_transfer_bytes` if configured).
  ///   3. Returns sorted unique page IDs + CPU->GPU V-page gather transfer metrics.
  ShadowKvSelectionResult select_pages(const QuestPageIndex& index,
                                       const float* query,
                                       std::size_t dim) const {
    ShadowKvSelectionResult result;
    const uint32_t total_pages = index.num_pages();
    result.total_pages = total_pages;
    result.bytes_per_v_page = compute_bytes_per_v_page(index);
    result.dense_v_bytes = shadowkv_quest_detail::saturating_mul_u64(
        static_cast<uint64_t>(total_pages), result.bytes_per_v_page);
    result.zero_ssd_pass = true;

    const bool query_ok =
        (index.head_dim() > 0 && query != nullptr &&
         dim == static_cast<std::size_t>(index.head_dim()) &&
         shadowkv_quest_detail::is_finite_vec(query, dim));
    result.query_valid = query_ok;

    if (total_pages == 0) {
      result.sparsity_ratio = 0.0;
      return result;
    }

    // Determine effective page budget respecting both top_k_pages and max_transfer_bytes.
    uint32_t effective_budget = std::min(cfg_.top_k_pages, total_pages);
    if (cfg_.max_transfer_bytes > 0 && result.bytes_per_v_page > 0) {
      const uint64_t byte_capped_pages = cfg_.max_transfer_bytes / result.bytes_per_v_page;
      if (byte_capped_pages < static_cast<uint64_t>(effective_budget)) {
        effective_budget = static_cast<uint32_t>(byte_capped_pages);
      }
    }

    if (effective_budget == 0) {
      result.v_transfer_bytes = 0;
      result.saved_v_bytes = result.dense_v_bytes;
      result.sparsity_ratio = 1.0;
      return result;
    }

    // Pin sink pages [0, sink_end) and recent pages [recent_begin, total_pages).
    // When effective_budget >= unique pinned pages, ALL sink and recent pages are pinned.
    // When effective_budget is smaller than sink + recent, sink and recent are bounded
    // cleanly so the transfer budget is never exceeded.
    const uint32_t sink_end = std::min(cfg_.sink_pages, total_pages);
    const uint32_t recent_begin =
        (cfg_.recent_pages >= total_pages) ? 0u : (total_pages - cfg_.recent_pages);

    std::vector<uint8_t> is_pinned(total_pages, 0);
    std::vector<uint32_t> chosen_ids;
    chosen_ids.reserve(effective_budget);

    // Pin attention sinks first.
    for (uint32_t p = 0; p < sink_end && chosen_ids.size() < effective_budget; ++p) {
      is_pinned[p] = 1;
      chosen_ids.push_back(p);
      ++result.pinned_sink_pages;
    }

    // Pin most recent local-window pages (from most recent backward if tight budget).
    if (chosen_ids.size() < effective_budget && recent_begin < total_pages) {
      const uint32_t remaining =
          effective_budget - static_cast<uint32_t>(chosen_ids.size());
      uint32_t added_recent = 0;
      for (uint32_t p = total_pages; p > recent_begin && added_recent < remaining; --p) {
        const uint32_t pid = p - 1;
        if (!is_pinned[pid]) {
          is_pinned[pid] = 1;
          chosen_ids.push_back(pid);
          ++result.pinned_recent_pages;
          ++added_recent;
        }
      }
    }

    // Score all pages if the query is valid.
    std::vector<float> all_scores;
    if (query_ok) {
      index.score_all_pages(query, dim, all_scores);
    }

    // Select top-scoring middle pages to fill remaining budget.
    if (query_ok && chosen_ids.size() < effective_budget) {
      const uint32_t dynamic_slots =
          effective_budget - static_cast<uint32_t>(chosen_ids.size());

      struct ScoredPage {
        float score;
        uint32_t page_id;
      };

      std::vector<ScoredPage> candidates;
      candidates.reserve(total_pages - chosen_ids.size());
      for (uint32_t p = 0; p < total_pages; ++p) {
        if (!is_pinned[p]) {
          candidates.push_back(ScoredPage{all_scores[p], p});
        }
      }

      const std::size_t take =
          std::min<std::size_t>(static_cast<std::size_t>(dynamic_slots), candidates.size());
      if (take > 0) {
        auto cmp = [](const ScoredPage& a, const ScoredPage& b) noexcept {
          if (a.score != b.score) {
            return a.score > b.score;
          }
          return a.page_id < b.page_id;
        };
        if (take < candidates.size()) {
          std::nth_element(candidates.begin(),
                           candidates.begin() + static_cast<std::ptrdiff_t>(take),
                           candidates.end(),
                           cmp);
        }
        for (std::size_t i = 0; i < take; ++i) {
          chosen_ids.push_back(candidates[i].page_id);
        }
        result.dynamic_selected_pages = static_cast<uint32_t>(take);
      }
    }

    // Sort selected page IDs ascending for coalesced CPU-RAM -> GPU gather.
    std::sort(chosen_ids.begin(), chosen_ids.end());

    result.selected_page_ids = std::move(chosen_ids);
    result.selected_scores.resize(result.selected_page_ids.size());
    for (std::size_t i = 0; i < result.selected_page_ids.size(); ++i) {
      const uint32_t pid = result.selected_page_ids[i];
      result.selected_scores[i] =
          (query_ok && pid < all_scores.size()) ? all_scores[pid] : 0.0f;
    }

    finalize_budget_metrics(result);
    return result;
  }

  ShadowKvSelectionResult select_pages(const QuestPageIndex& index,
                                       std::span<const float> query) const {
    return select_pages(index, query.data(), query.size());
  }

  /// Dynamic env-gated wrapper: when STRATA_SHADOWKV_QUEST is ON, runs sparse
  /// ShadowKV + QUEST selection; when OFF (default), returns dense all-page baseline.
  ShadowKvSelectionResult select_pages_if_enabled(const QuestPageIndex& index,
                                                  const float* query,
                                                  std::size_t dim) const {
    if (shadowkv_quest_enabled()) {
      return select_pages(index, query, dim);
    }

    ShadowKvSelectionResult dense;
    const uint32_t total_pages = index.num_pages();
    dense.total_pages = total_pages;
    dense.bytes_per_v_page = compute_bytes_per_v_page(index);
    dense.dense_v_bytes = shadowkv_quest_detail::saturating_mul_u64(
        static_cast<uint64_t>(total_pages), dense.bytes_per_v_page);
    dense.zero_ssd_pass = true;

    const bool query_ok =
        (index.head_dim() > 0 && query != nullptr &&
         dim == static_cast<std::size_t>(index.head_dim()) &&
         shadowkv_quest_detail::is_finite_vec(query, dim));
    dense.query_valid = query_ok;

    dense.selected_page_ids.resize(total_pages);
    for (uint32_t p = 0; p < total_pages; ++p) {
      dense.selected_page_ids[p] = p;
    }
    if (query_ok && total_pages > 0) {
      index.score_all_pages(query, dim, dense.selected_scores);
    } else {
      dense.selected_scores.assign(total_pages, 0.0f);
    }
    finalize_budget_metrics(dense);
    return dense;
  }

  ShadowKvSelectionResult select_pages_if_enabled(const QuestPageIndex& index,
                                                  std::span<const float> query) const {
    return select_pages_if_enabled(index, query.data(), query.size());
  }

 private:
  static void finalize_budget_metrics(ShadowKvSelectionResult& result) noexcept {
    const uint64_t selected_count = static_cast<uint64_t>(result.selected_page_ids.size());
    result.v_transfer_bytes =
        shadowkv_quest_detail::saturating_mul_u64(selected_count, result.bytes_per_v_page);
    result.saved_v_bytes = (result.dense_v_bytes >= result.v_transfer_bytes)
                               ? (result.dense_v_bytes - result.v_transfer_bytes)
                               : 0ULL;
    if (result.total_pages > 0) {
      result.sparsity_ratio =
          1.0 - (static_cast<double>(selected_count) / static_cast<double>(result.total_pages));
    } else {
      result.sparsity_ratio = 0.0;
    }
  }

  ShadowKvSelectorConfig cfg_;
};

}  // namespace strata::core
