#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::mix {

// ============================================================================
// Zero-Allocation Decode Scratch & O(1) Rolling Repetition-Window Buffer
//
// Eliminates two real per-token host bottlenecks discovered in decode loops:
//   1. Repeated ~1 MB heap alloc/zero/free of h_logits(vocab_size) per token.
//   2. O(prompt_len + gen_len) full copy of prompt_ids + gen_ids per token
//      (at 256K context x 1000 tokens, that was ~1 GB of wasted RAM copies!).
//
// Maintains an O(1) rolling tail window of the last W tokens (default 256)
// and a single pre-allocated logits buffer reused across the entire turn.
// ============================================================================

class DecodeScratchRing {
 public:
  DecodeScratchRing(std::size_t vocab_size, std::size_t window_size = 256)
      : logits_buf_(vocab_size, 0.0f),
        window_cap_(std::max<std::size_t>(1, window_size)),
        ring_(window_cap_, 0) {
    linear_view_.reserve(window_cap_);
  }

  float* logits_data() noexcept { return logits_buf_.data(); }
  std::vector<float>& logits() noexcept { return logits_buf_; }
  std::size_t vocab_size() const noexcept { return logits_buf_.size(); }
  std::size_t window_capacity() const noexcept { return window_cap_; }
  std::size_t size() const noexcept { return count_; }
  std::size_t total_tokens_seen() const noexcept { return total_seen_; }

  void reset_with_prompt(const std::vector<int32_t>& prompt_ids) {
    head_ = 0;
    count_ = 0;
    total_seen_ = prompt_ids.size();
    const std::size_t start =
        (prompt_ids.size() > window_cap_) ? (prompt_ids.size() - window_cap_) : 0;
    for (std::size_t i = start; i < prompt_ids.size(); ++i) {
      ring_[count_++] = prompt_ids[i];
    }
    head_ = (count_ == window_cap_) ? 0 : count_;
  }

  // O(1) append — zero heap allocations, zero prompt copying.
  void push_token(int32_t tok) noexcept {
    ring_[head_] = tok;
    head_ = (head_ + 1) % window_cap_;
    if (count_ < window_cap_) {
      ++count_;
    }
    ++total_seen_;
  }

  // Materialize chronological tail window into a reused buffer (0 heap allocs).
  const std::vector<int32_t>& recent_window() {
    linear_view_.clear();
    if (count_ == 0) return linear_view_;
    const std::size_t oldest =
        (count_ == window_cap_) ? head_ : 0;
    for (std::size_t i = 0; i < count_; ++i) {
      linear_view_.push_back(ring_[(oldest + i) % window_cap_]);
    }
    return linear_view_;
  }

 private:
  std::vector<float> logits_buf_;
  std::size_t window_cap_;
  std::vector<int32_t> ring_;
  std::vector<int32_t> linear_view_;
  std::size_t head_ = 0;
  std::size_t count_ = 0;
  std::size_t total_seen_ = 0;
};

}  // namespace strata::mix
