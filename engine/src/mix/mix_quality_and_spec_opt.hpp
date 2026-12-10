#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace strata::mix {

// ============================================================================
// Wave 1 Quality & Speculative Decoding Optimizations (C++17 Header-Only)
//
// Zero external dependencies, opt-in (default OFF where applicable).
//
// Components:
//   D. AdaptiveSpecKController: Hysteresis-stabilized dynamic K=1..3 controller
//      for suffix-v3 + MTP composite drafter (prevents K oscillation).
//   E. ThinkCodeFenceSafeInjector: Markdown code-fence-aware </think> injector
//      & Japanese discourse-marker paraphrase loop detector.
//   F. MixedJaCodeLoraScorer: Refined --lora-auto-lang gate separating genuine
//      Japanese/mixed-JA-code prompts from pure English code with stray CJK.
// ============================================================================

// ----------------------------------------------------------------------------
// D. AdaptiveSpecKController (Dynamic K=1..3 with Deadband Hysteresis)
// ----------------------------------------------------------------------------

struct AdaptiveSpecKConfig {
  bool enabled = false;           // Opt-in (default OFF -> fixed K=1)
  int min_k = 1;
  int max_k = 3;
  double ema_alpha = 0.25;        // Smoothing factor for acceptance rate EMA
  double up_1_to_2 = 0.55;
  double down_2_to_1 = 0.42;      // Deadband [0.42, 0.55] prevents oscillation
  double up_2_to_3 = 0.78;
  double down_3_to_2 = 0.65;      // Deadband [0.65, 0.78] prevents oscillation
  int min_dwell_steps = 4;        // Minimum steps before changing K again
};

class AdaptiveSpecKController {
 public:
  explicit AdaptiveSpecKController(AdaptiveSpecKConfig cfg = {}) noexcept
      : cfg_(cfg),
        current_k_(std::max(1, std::min(cfg.min_k, cfg.max_k))) {}

  int current_k() const noexcept { return current_k_; }
  double ema_acceptance() const noexcept { return ema_acc_; }
  int transitions() const noexcept { return transitions_; }

  void reset() noexcept {
    current_k_ = std::max(1, std::min(cfg_.min_k, cfg_.max_k));
    ema_acc_ = 0.5;
    steps_since_change_ = 0;
    transitions_ = 0;
    initialized_ = false;
  }

  int observe_step(int proposed_k, int accepted_tokens) noexcept {
    if (!cfg_.enabled || proposed_k <= 0) {
      return current_k_;
    }
    const double clamped_acc =
        std::clamp(static_cast<double>(accepted_tokens) /
                       static_cast<double>(proposed_k),
                   0.0, 1.0);
    if (!initialized_) {
      ema_acc_ = clamped_acc;
      initialized_ = true;
    } else {
      ema_acc_ = (1.0 - cfg_.ema_alpha) * ema_acc_ + cfg_.ema_alpha * clamped_acc;
    }

    ++steps_since_change_;
    if (steps_since_change_ < cfg_.min_dwell_steps) {
      return current_k_;
    }

    int next_k = current_k_;
    if (current_k_ == 1 && ema_acc_ >= cfg_.up_1_to_2) {
      next_k = std::min(2, cfg_.max_k);
    } else if (current_k_ == 2) {
      if (ema_acc_ >= cfg_.up_2_to_3) {
        next_k = std::min(3, cfg_.max_k);
      } else if (ema_acc_ <= cfg_.down_2_to_1) {
        next_k = std::max(1, cfg_.min_k);
      }
    } else if (current_k_ == 3 && ema_acc_ <= cfg_.down_3_to_2) {
      next_k = std::max(2, cfg_.min_k);
    }

    if (next_k != current_k_) {
      current_k_ = next_k;
      steps_since_change_ = 0;
      ++transitions_;
    }
    return current_k_;
  }

 private:
  AdaptiveSpecKConfig cfg_{};
  int current_k_ = 1;
  double ema_acc_ = 0.5;
  int steps_since_change_ = 0;
  int transitions_ = 0;
  bool initialized_ = false;
};

// ----------------------------------------------------------------------------
// E. ThinkCodeFenceSafeInjector (Code-Fence Safe Close + JA Paraphrase Guard)
// ----------------------------------------------------------------------------

struct ThinkTextGuardResult {
  bool in_code_fence = false;
  bool ja_paraphrase_loop = false;
  std::size_t ja_marker_hits = 0;
  std::string safe_close_sequence{};
};

inline ThinkTextGuardResult analyze_think_text_for_safe_close(
    std::string_view think_text, std::size_t ja_loop_threshold = 4) {
  ThinkTextGuardResult res{};

  // Count triple-backtick fences (odd count => currently inside an open fence).
  std::size_t fence_count = 0;
  for (std::size_t pos = 0;
       (pos = think_text.find("```", pos)) != std::string_view::npos;
       pos += 3) {
    ++fence_count;
  }
  res.in_code_fence = (fence_count % 2u) == 1u;

  // Detect Japanese circular paraphrase discourse markers in the trailing window.
  constexpr std::size_t kTailBytes = 1536;
  const std::string_view tail =
      (think_text.size() > kTailBytes)
          ? think_text.substr(think_text.size() - kTailBytes)
          : think_text;

  static constexpr std::string_view kJaLoopMarkers[] = {
      "\xE3\x81\xA4\xE3\x81\xBE\xE3\x82\x8A",                     // つまり
      "\xE8\xA8\x80\xE3\x81\x84\xE6\x8F\x9B\xE3\x81\x88\xE3\x82\x8B\xE3\x81\xA8",  // 言い換えると
      "\xE8\xA6\x81\xE3\x81\x99\xE3\x82\x8B\xE3\x81\xAB",         // 要するに
      "\xE3\x82\x82\xE3\x81\x86\xE4\xB8\x80\xE5\xBA\xA6\xE6\x95\xB4\xE7\x90\x86",  // もう一度整理
      "\xE5\xBE\x85\xE3\x81\xA3\xE3\x81\xA6\xE3\x80\x81",         // 待って、
  };

  std::size_t hits = 0;
  for (std::string_view marker : kJaLoopMarkers) {
    std::size_t pos = 0;
    while ((pos = tail.find(marker, pos)) != std::string_view::npos) {
      ++hits;
      pos += marker.size();
    }
  }
  res.ja_marker_hits = hits;
  res.ja_paraphrase_loop = (hits >= ja_loop_threshold);
  res.safe_close_sequence =
      res.in_code_fence ? "\n```\n</think>\n" : "\n</think>\n";
  return res;
}

// ----------------------------------------------------------------------------
// F. MixedJaCodeLoraScorer (Mixed JA+Code vs Pure English+Stray CJK Comment)
// ----------------------------------------------------------------------------

struct MixedJaCodeLoraConfig {
  float ja_scale = 1.0f;
  float bypass_scale = 0.0f;
  std::size_t min_kana_chars = 2;       // Any >=2 Hiragana/Katakana => definite JA
  std::size_t min_cjk_only_chars = 4;   // Pure kanji without kana needs >=4 chars
};

struct MixedJaCodeDecision {
  bool activate_ja_lora = false;
  float scale = 0.0f;
  std::size_t kana_count = 0;
  std::size_t cjk_count = 0;
  std::size_t ascii_count = 0;
  std::string reason{};
};

inline std::uint32_t decode_utf8_cp(std::string_view s, std::size_t& i) noexcept {
  const unsigned char b0 = static_cast<unsigned char>(s[i]);
  if (b0 < 0x80u) {
    ++i;
    return b0;
  }
  if ((b0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
    const std::uint32_t cp =
        ((b0 & 0x1Fu) << 6) | (static_cast<unsigned char>(s[i + 1]) & 0x3Fu);
    i += 2;
    return cp;
  }
  if ((b0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
    const std::uint32_t cp =
        ((b0 & 0x0Fu) << 12) |
        ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 6) |
        (static_cast<unsigned char>(s[i + 2]) & 0x3Fu);
    i += 3;
    return cp;
  }
  if ((b0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
    const std::uint32_t cp =
        ((b0 & 0x07u) << 18) |
        ((static_cast<unsigned char>(s[i + 1]) & 0x3Fu) << 12) |
        ((static_cast<unsigned char>(s[i + 2]) & 0x3Fu) << 6) |
        (static_cast<unsigned char>(s[i + 3]) & 0x3Fu);
    i += 4;
    return cp;
  }
  ++i;
  return 0xFFFDu;
}

inline MixedJaCodeDecision score_mixed_ja_code_lora(
    std::string_view prompt, const MixedJaCodeLoraConfig& cfg = {}) {
  MixedJaCodeDecision dec{};
  std::size_t i = 0;
  while (i < prompt.size()) {
    const std::uint32_t cp = decode_utf8_cp(prompt, i);
    if ((cp >= 0x3040u && cp <= 0x309Fu) || (cp >= 0x30A0u && cp <= 0x30FFu)) {
      ++dec.kana_count;
    } else if (cp >= 0x4E00u && cp <= 0x9FFFu) {
      ++dec.cjk_count;
    } else if (cp < 0x80u) {
      ++dec.ascii_count;
    }
  }

  if (dec.kana_count >= cfg.min_kana_chars) {
    dec.activate_ja_lora = true;
    dec.scale = cfg.ja_scale;
    dec.reason = "japanese kana detected (activates even in mixed JA+code prompt)";
    return dec;
  }
  if (dec.kana_count == 0 && dec.cjk_count >= cfg.min_cjk_only_chars) {
    dec.activate_ja_lora = true;
    dec.scale = cfg.ja_scale;
    dec.reason = "substantial CJK text detected";
    return dec;
  }
  dec.activate_ja_lora = false;
  dec.scale = cfg.bypass_scale;
  dec.reason = "pure English/code or stray CJK comment (< threshold); bypass LoRA";
  return dec;
}

}  // namespace strata::mix
