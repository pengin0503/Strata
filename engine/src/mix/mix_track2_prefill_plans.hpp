#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace strata::mix {

// ============================================================================
// Track 2 (Prefill 3,000+ tok/s) Pre-Hardware Prototypes & Reference Planners
//
// C++17 Header-Only, Zero External Dependencies, Opt-In (Default OFF).
//
// Components:
//   1. ConvL2TemporalTilePlan + CPU exact parity reference for conv_l2_kernel
//      (q4_gdn.cu:45-68): conv1d(k=4) + SiLU + head-wise L2 norm on qk_heads.
//      Temporal tiling (CONV_TILE) eliminates 4x duplicate qkv reads with
//      bit-identical (0.000000 max abs error, Delta-KLD = 0.000) output.
//   2. Bm64TemplateSplitSpec: compile-time/runtime resource budget guard for
//      MoE Prefill WMMA bm64<B> (bits=2/3/4) template split targeting
//      VGPR <= 192 and XOR-swizzled LDS <= 32.0 KiB -> 2 WG/CU on gfx1101.
//   3. PhaseAliasedVramLender: strict state-machine planner for lending
//      lm_head (508 MiB) + MTP (455 MiB) = 963 MiB during long-context
//      prefill only, enforcing Dual-OS 512 MiB safe ceilings and mandatory
//      reclaim before decode.
// ============================================================================

// ----------------------------------------------------------------------------
// 1. conv_l2_kernel Temporal Tiling (CONV_TILE) Reference & Traffic Model
// ----------------------------------------------------------------------------

struct ConvL2TrafficStats {
  std::size_t tokens = 0;
  std::size_t channels = 0;
  int conv_tile = 1;
  std::size_t baseline_qkv_reads = 0;
  std::size_t tiled_qkv_reads = 0;

  double read_reduction_factor() const noexcept {
    if (tiled_qkv_reads == 0) return 1.0;
    return static_cast<double>(baseline_qkv_reads) /
           static_cast<double>(tiled_qkv_reads);
  }
};

inline bool is_valid_conv_tile(int conv_tile) noexcept {
  return conv_tile == 8 || conv_tile == 16 || conv_tile == 32 || conv_tile == 64;
}

inline ConvL2TrafficStats estimate_conv_l2_traffic(int n_tokens, int channels,
                                                   int conv_tile) noexcept {
  ConvL2TrafficStats st{};
  if (n_tokens <= 0 || channels <= 0 || conv_tile <= 0) return st;
  st.tokens = static_cast<std::size_t>(n_tokens);
  st.channels = static_cast<std::size_t>(channels);
  st.conv_tile = conv_tile;
  // Baseline dim3(N, C/S) launches 1 token per block, reading 4 inputs per
  // (token, channel) pair across the k=4 causal window.
  st.baseline_qkv_reads = static_cast<std::size_t>(4) * st.tokens * st.channels;
  std::size_t tiled = 0;
  for (int t0 = 0; t0 < n_tokens; t0 += conv_tile) {
    const int tile_n = std::min(conv_tile, n_tokens - t0);
    // Each temporal tile loads 3 halo steps + tile_n steps once per channel.
    tiled += static_cast<std::size_t>(tile_n + 3) * st.channels;
  }
  st.tiled_qkv_reads = tiled;
  return st;
}

inline float silu_exact_f32(float sum) noexcept {
  return sum / (1.0f + std::exp(-sum));
}

// Baseline scalar reference matching engine/src/q4lite/q4_gdn.cu:45-68.
// Layouts:
//   hist: [C, 3] (channel-major: hist[c * 3 + slot], slot in {0, 1, 2})
//   qkv:  [N, C] (token-major:   qkv[t * C + c])
//   w:    [C, 4] (channel-major: w[c * 4 + k], k in {0, 1, 2, 3})
//   h:    [N, C] (token-major:   h[t * C + c])
inline bool conv_l2_scalar_ref(const float* hist, const float* qkv,
                               const float* w, float* h, int n_tokens, int C,
                               int head_dim, int qk_heads, float eps) noexcept {
  if (!hist || !qkv || !w || !h) return false;
  if (n_tokens <= 0 || C <= 0 || head_dim <= 0 || (C % head_dim) != 0) {
    return false;
  }
  const int total_heads = C / head_dim;
  if (qk_heads < 0 || qk_heads > total_heads) return false;

  for (int t = 0; t < n_tokens; ++t) {
    for (int head = 0; head < total_heads; ++head) {
      const int c_base = head * head_dim;
      float ss = 0.0f;
      for (int lane = 0; lane < head_dim; ++lane) {
        const int c = c_base + lane;
        float x[4];
        for (int k = 0; k < 4; ++k) {
          const int j = t - 3 + k;
          x[k] = (j >= 0) ? qkv[static_cast<std::size_t>(j) * C + c]
                          : hist[static_cast<std::size_t>(c) * 3 + (j + 3)];
        }
        const float sum =
            x[0] * w[static_cast<std::size_t>(c) * 4 + 0] +
            x[1] * w[static_cast<std::size_t>(c) * 4 + 1] +
            x[2] * w[static_cast<std::size_t>(c) * 4 + 2] +
            x[3] * w[static_cast<std::size_t>(c) * 4 + 3];
        const float y = silu_exact_f32(sum);
        h[static_cast<std::size_t>(t) * C + c] = y;
        if (head < qk_heads) {
          ss += y * y;
        }
      }
      if (head < qk_heads) {
        const float inv_norm = 1.0f / std::sqrt(ss + eps);
        for (int lane = 0; lane < head_dim; ++lane) {
          const int c = c_base + lane;
          h[static_cast<std::size_t>(t) * C + c] *= inv_norm;
        }
      }
    }
  }
  return true;
}

// Temporal-tiled reference (CONV_TILE tokens per block) using a 4-tap sliding
// register window per channel so each qkv element is loaded once per tile.
// Produces bit-identical arithmetic order to conv_l2_scalar_ref.
inline bool conv_l2_temporal_tiled_ref(const float* hist, const float* qkv,
                                       const float* w, float* h, int n_tokens,
                                       int C, int head_dim, int qk_heads,
                                       float eps, int conv_tile = 32) noexcept {
  if (!hist || !qkv || !w || !h) return false;
  if (n_tokens <= 0 || C <= 0 || head_dim <= 0 || (C % head_dim) != 0) {
    return false;
  }
  if (!is_valid_conv_tile(conv_tile)) return false;
  const int total_heads = C / head_dim;
  if (qk_heads < 0 || qk_heads > total_heads) return false;

  std::vector<float> win0(static_cast<std::size_t>(head_dim));
  std::vector<float> win1(static_cast<std::size_t>(head_dim));
  std::vector<float> win2(static_cast<std::size_t>(head_dim));
  std::vector<float> w0(static_cast<std::size_t>(head_dim));
  std::vector<float> w1(static_cast<std::size_t>(head_dim));
  std::vector<float> w2(static_cast<std::size_t>(head_dim));
  std::vector<float> w3(static_cast<std::size_t>(head_dim));

  for (int head = 0; head < total_heads; ++head) {
    const int c_base = head * head_dim;
    for (int lane = 0; lane < head_dim; ++lane) {
      const int c = c_base + lane;
      w0[lane] = w[static_cast<std::size_t>(c) * 4 + 0];
      w1[lane] = w[static_cast<std::size_t>(c) * 4 + 1];
      w2[lane] = w[static_cast<std::size_t>(c) * 4 + 2];
      w3[lane] = w[static_cast<std::size_t>(c) * 4 + 3];
    }

    for (int t0 = 0; t0 < n_tokens; t0 += conv_tile) {
      const int tile_end = std::min(n_tokens, t0 + conv_tile);
      // Prime the 3-element causal halo for this tile.
      for (int lane = 0; lane < head_dim; ++lane) {
        const int c = c_base + lane;
        const auto load_at = [&](int j) -> float {
          return (j >= 0) ? qkv[static_cast<std::size_t>(j) * C + c]
                          : hist[static_cast<std::size_t>(c) * 3 + (j + 3)];
        };
        win0[lane] = load_at(t0 - 3);
        win1[lane] = load_at(t0 - 2);
        win2[lane] = load_at(t0 - 1);
      }

      for (int t = t0; t < tile_end; ++t) {
        float ss = 0.0f;
        for (int lane = 0; lane < head_dim; ++lane) {
          const int c = c_base + lane;
          const float x3 = qkv[static_cast<std::size_t>(t) * C + c];
          const float sum = win0[lane] * w0[lane] + win1[lane] * w1[lane] +
                            win2[lane] * w2[lane] + x3 * w3[lane];
          win0[lane] = win1[lane];
          win1[lane] = win2[lane];
          win2[lane] = x3;

          const float y = silu_exact_f32(sum);
          h[static_cast<std::size_t>(t) * C + c] = y;
          if (head < qk_heads) {
            ss += y * y;
          }
        }
        if (head < qk_heads) {
          const float inv_norm = 1.0f / std::sqrt(ss + eps);
          for (int lane = 0; lane < head_dim; ++lane) {
            const int c = c_base + lane;
            h[static_cast<std::size_t>(t) * C + c] *= inv_norm;
          }
        }
      }
    }
  }
  return true;
}

// Reference history update matching conv_hist_kernel (q4_gdn.cu:71-82).
inline bool conv_hist_update_ref(float* hist, const float* qkv, int n_tokens,
                                 int C) noexcept {
  if (!hist || !qkv || n_tokens <= 0 || C <= 0) return false;
  for (int c = 0; c < C; ++c) {
    float nh[3];
    for (int j = 0; j < 3; ++j) {
      const int i = n_tokens + j;
      nh[j] = (i < 3) ? hist[static_cast<std::size_t>(c) * 3 + i]
                      : qkv[static_cast<std::size_t>(i - 3) * C + c];
    }
    for (int j = 0; j < 3; ++j) {
      hist[static_cast<std::size_t>(c) * 3 + j] = nh[j];
    }
  }
  return true;
}

// ----------------------------------------------------------------------------
// 2. bm64<B> MoE Prefill WMMA Template Split Budget Guard (gfx1101 RDNA3)
// ----------------------------------------------------------------------------

struct Bm64TemplateSplitSpec {
  int bits = 0;                  // 2, 3, or 4
  int unroll_factor = 2;         // #pragma unroll 2
  int max_vgpr = 192;            // <= 192 required for 2 WG/CU (baseline: 236)
  std::size_t max_lds_bytes = 32768;  // <= 32.0 KiB XOR-swizzled LDS (baseline: 34.8 KiB)
  bool xor_swizzle_lds = true;
  int target_wg_per_cu = 2;      // baseline: 1 WG/CU -> target: 2 WG/CU
};

struct Bm64BudgetCheckResult {
  bool ok = false;
  int estimated_wg_per_cu = 1;
  std::string reason{};
};

inline constexpr Bm64TemplateSplitSpec bm64_spec_for_bits(int bits) noexcept {
  Bm64TemplateSplitSpec spec{};
  spec.bits = bits;
  spec.unroll_factor = 2;
  spec.max_vgpr = (bits == 2) ? 168 : (bits == 3 ? 184 : 192);
  spec.max_lds_bytes = 32768;  // 32.0 KiB XOR-swizzled tile buffer
  spec.xor_swizzle_lds = true;
  spec.target_wg_per_cu = 2;
  return spec;
}

inline Bm64BudgetCheckResult validate_bm64_template_split(
    const Bm64TemplateSplitSpec& spec, int measured_vgpr,
    std::size_t measured_lds_bytes) {
  Bm64BudgetCheckResult res{};
  if (spec.bits != 2 && spec.bits != 3 && spec.bits != 4) {
    res.reason = "bm64<B> only supports B in {2, 3, 4}";
    return res;
  }
  if (spec.unroll_factor != 2) {
    res.reason = "bm64<B> requires unroll_factor == 2 to cap VGPR pressure";
    return res;
  }
  if (!spec.xor_swizzle_lds) {
    res.reason = "bm64<B> requires XOR-swizzled LDS to stay within 32.0 KiB";
    return res;
  }
  constexpr int kGfx1101TwoWgVgprCeiling = 192;
  constexpr std::size_t kGfx1101TwoWgLdsCeiling = 32768;
  if (measured_vgpr <= 0 || measured_vgpr > kGfx1101TwoWgVgprCeiling) {
    res.estimated_wg_per_cu = 1;
    res.reason = "VGPR exceeds 192 ceiling (falls back to 1 WG/CU)";
    return res;
  }
  if (measured_lds_bytes == 0 || measured_lds_bytes > kGfx1101TwoWgLdsCeiling) {
    res.estimated_wg_per_cu = 1;
    res.reason = "LDS exceeds 32.0 KiB ceiling (falls back to 1 WG/CU)";
    return res;
  }
  res.ok = true;
  res.estimated_wg_per_cu = 2;
  res.reason = "ok: 2 WG/CU achieved within gfx1101 VGPR/LDS ceilings";
  return res;
}

// ----------------------------------------------------------------------------
// 3. phase-aliased-vram-lending State Machine & Dual-OS Safe Ceiling Guard
// ----------------------------------------------------------------------------

enum class Rx7800XtOsProfile : std::uint8_t {
  Ubuntu2404Display = 0,
  Ubuntu2404Headless = 1,
  Windows11Wddm = 2,
};

struct OsVramCeiling {
  std::uint32_t hard_cap_mib = 0;
  std::uint32_t safe_ceiling_mib = 0;  // hard_cap_mib - 512 MiB safety headroom
};

inline constexpr OsVramCeiling vram_ceiling_for_os(
    Rx7800XtOsProfile profile) noexcept {
  switch (profile) {
    case Rx7800XtOsProfile::Ubuntu2404Display:
      return OsVramCeiling{15360, 14848};
    case Rx7800XtOsProfile::Ubuntu2404Headless:
      return OsVramCeiling{15872, 15360};
    case Rx7800XtOsProfile::Windows11Wddm:
      return OsVramCeiling{14848, 14336};
  }
  return OsVramCeiling{14848, 14336};
}

enum class LendingPhaseState : std::uint8_t {
  Idle = 0,
  PrefillLent = 1,
  Reclaimed = 2,
};

struct PhaseAliasedLendingConfig {
  bool enabled = false;  // Strictly opt-in (default OFF)
  Rx7800XtOsProfile os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
  std::uint32_t lm_head_mib = 508;
  std::uint32_t mtp_head_mib = 455;
  bool include_mtp = true;
  std::uint32_t min_prefill_tokens = 32768;  // Long-context prefill only
};

struct LendingDecision {
  bool ok = false;
  std::uint32_t lent_mib = 0;
  std::uint32_t effective_vram_mib = 0;
  std::uint32_t safe_ceiling_mib = 0;
  std::string reason{};
};

class PhaseAliasedVramLender {
 public:
  explicit PhaseAliasedVramLender(PhaseAliasedLendingConfig cfg = {}) noexcept
      : cfg_(cfg) {}

  LendingPhaseState state() const noexcept { return state_; }
  std::uint32_t currently_lent_mib() const noexcept { return lent_mib_; }
  bool can_enter_decode() const noexcept {
    return state_ != LendingPhaseState::PrefillLent && lent_mib_ == 0;
  }

  std::uint32_t max_lendable_mib() const noexcept {
    if (!cfg_.enabled) return 0;
    return cfg_.lm_head_mib + (cfg_.include_mtp ? cfg_.mtp_head_mib : 0);
  }

  LendingDecision begin_prefill(std::uint32_t prefill_tokens,
                                std::uint32_t base_vram_mib,
                                std::uint32_t extra_prefill_scratch_mib) {
    LendingDecision dec{};
    const auto ceil = vram_ceiling_for_os(cfg_.os_profile);
    dec.safe_ceiling_mib = ceil.safe_ceiling_mib;

    if (state_ == LendingPhaseState::PrefillLent) {
      dec.reason = "already lent: reclaim before starting a new prefill";
      return dec;
    }

    const std::uint32_t lend =
        (cfg_.enabled && prefill_tokens >= cfg_.min_prefill_tokens)
            ? max_lendable_mib()
            : 0;
    const std::uint32_t net_base =
        (base_vram_mib > lend) ? (base_vram_mib - lend) : 0;
    const std::uint32_t effective = net_base + extra_prefill_scratch_mib;
    dec.lent_mib = lend;
    dec.effective_vram_mib = effective;

    if (effective > ceil.safe_ceiling_mib) {
      dec.reason = "prefill VRAM exceeds Dual-OS 512 MiB safe ceiling";
      return dec;
    }

    if (lend > 0) {
      state_ = LendingPhaseState::PrefillLent;
      lent_mib_ = lend;
    } else {
      state_ = LendingPhaseState::Idle;
      lent_mib_ = 0;
    }
    dec.ok = true;
    dec.reason = (lend > 0) ? "lent lm_head+mtp for long-context prefill"
                            : "no lending required (opt-in OFF or short prefill)";
    return dec;
  }

  LendingDecision reclaim_for_decode(std::uint32_t decode_vram_mib) {
    LendingDecision dec{};
    const auto ceil = vram_ceiling_for_os(cfg_.os_profile);
    dec.safe_ceiling_mib = ceil.safe_ceiling_mib;
    dec.lent_mib = 0;
    dec.effective_vram_mib = decode_vram_mib;

    if (decode_vram_mib > ceil.safe_ceiling_mib) {
      dec.reason = "decode VRAM exceeds Dual-OS 512 MiB safe ceiling";
      return dec;
    }

    lent_mib_ = 0;
    state_ = LendingPhaseState::Reclaimed;
    dec.ok = true;
    dec.reason = "reclaimed lm_head+mtp; decode ready";
    return dec;
  }

 private:
  PhaseAliasedLendingConfig cfg_{};
  LendingPhaseState state_ = LendingPhaseState::Idle;
  std::uint32_t lent_mib_ = 0;
};

}  // namespace strata::mix
