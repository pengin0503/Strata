#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::mix {

// ============================================================================
// Ubuntu RX 7800 XT (gfx1101) Red-Team P1 Guards & Occupancy/Precision Plans
//
// C++17 Header-Only, Zero External Dependencies, Opt-In (Default OFF).
//
// Covers:
//   1. Avalon Dynamic ubatch Planner with Red-Team P1 #8 OOM Fallback:
//      When headroom < ws(128), gracefully steps down 128 -> 64 -> 32 with
//      explicit warning rather than clamping upward to 128 and OOMing.
//   2. Decode moe_dedup_gate_up<4> / moe_dedup_down<4> <= 128 VGPR Guard
//      (Item #4: 10 -> 12 waves/SIMD on gfx1101 RDNA3).
//   3. Red-Team P1 #5 (p_h / p_gu BF16-only guard; FP16 >65504 NaN rejected)
//      and Red-Team P1 #9 (Prefill LoRA FP16 z vs Decode FP32 z parity check).
// ============================================================================

// ----------------------------------------------------------------------------
// 1. Avalon Dynamic ubatch Planner (Ubuntu Display / Headless + 64/32 Fallback)
// ----------------------------------------------------------------------------

struct AvalonUbatchConfig {
  bool enabled = false;  // Strictly opt-in (default OFF)
  bool headless_igpu_swap = false;  // false: 14,848 MiB, true: 15,360 MiB
  double vram_weights_mib = 12738.0;
  double vram_lora_mib = 0.0;
  double runtime_reserve_mib = 256.0;
  double kv_mib_per_1k_ctx = 7.68;  // k8v4 default
  double per_token_prefill_scratch_mib = 0.50;
  int max_ubatch = 4096;
};

struct AvalonUbatchDecision {
  bool ok = false;
  int ubatch_tokens = 128;
  bool fallback_used = false;  // true if stepped down to 64 or 32
  double safe_cap_mib = 14848.0;
  double avail_for_ubatch_mib = 0.0;
  double required_scratch_mib = 0.0;
  std::string warning{};
};

inline AvalonUbatchDecision plan_avalon_dynamic_ubatch(
    int ctx_tokens, const AvalonUbatchConfig& cfg = {}) {
  AvalonUbatchDecision dec{};
  dec.safe_cap_mib = cfg.headless_igpu_swap ? 15360.0 : 14848.0;

  if (ctx_tokens <= 0 || cfg.per_token_prefill_scratch_mib <= 0.0) {
    dec.warning = "invalid ctx_tokens or per_token_prefill_scratch_mib";
    return dec;
  }

  const double kv_mib =
      (static_cast<double>(ctx_tokens) / 1024.0) * cfg.kv_mib_per_1k_ctx;
  const double fixed_mib =
      cfg.vram_weights_mib + kv_mib + cfg.vram_lora_mib + cfg.runtime_reserve_mib;
  dec.avail_for_ubatch_mib = std::max(0.0, dec.safe_cap_mib - fixed_mib);

  if (!cfg.enabled) {
    // Baseline static ubatch=128 when dynamic ubatch is OFF, still checking OOM.
    const double req128 = 128.0 * cfg.per_token_prefill_scratch_mib;
    dec.ubatch_tokens = 128;
    dec.required_scratch_mib = req128;
    dec.ok = (req128 <= dec.avail_for_ubatch_mib);
    if (!dec.ok) {
      dec.warning = "static ubatch=128 exceeds safe VRAM ceiling";
    }
    return dec;
  }

  const int raw_tokens = static_cast<int>(
      std::floor(dec.avail_for_ubatch_mib / cfg.per_token_prefill_scratch_mib));

  if (raw_tokens >= 128) {
    // Snap down to clean multiple of 64 within [128, max_ubatch]
    int clamped = std::min(raw_tokens, cfg.max_ubatch);
    clamped = (clamped / 64) * 64;
    if (clamped < 128) clamped = 128;
    dec.ok = true;
    dec.ubatch_tokens = clamped;
    dec.required_scratch_mib =
        static_cast<double>(clamped) * cfg.per_token_prefill_scratch_mib;
    return dec;
  }

  // Red-Team P1 #8: headroom < ws(128) -> safe fallback 64 -> 32 with warning
  for (int fb : {64, 32}) {
    const double req = static_cast<double>(fb) * cfg.per_token_prefill_scratch_mib;
    if (req <= dec.avail_for_ubatch_mib) {
      dec.ok = true;
      dec.ubatch_tokens = fb;
      dec.fallback_used = true;
      dec.required_scratch_mib = req;
      dec.warning = "headroom < ws(128): fell back to ubatch=" +
                    std::to_string(fb) + " to stay within safe VRAM ceiling";
      return dec;
    }
  }

  dec.ok = false;
  dec.ubatch_tokens = 0;
  dec.fallback_used = true;
  dec.required_scratch_mib = 32.0 * cfg.per_token_prefill_scratch_mib;
  dec.warning =
      "insufficient VRAM headroom even for ubatch=32 fallback (recommend headless +512 MiB or shorter ctx)";
  return dec;
}

// ----------------------------------------------------------------------------
// 2. Decode moe_dedup_gate_up<4> / moe_dedup_down<4> <= 128 VGPR Guard
// ----------------------------------------------------------------------------

struct DecodeMoeOccupancyCheck {
  bool ok = false;
  int estimated_waves_per_simd = 10;
  std::string reason{};
};

inline DecodeMoeOccupancyCheck check_decode_moe_vgpr_budget(
    int measured_vgpr, int target_max_vgpr = 128) {
  DecodeMoeOccupancyCheck res{};
  if (measured_vgpr <= 0) {
    res.estimated_waves_per_simd = 0;
    res.reason = "invalid measured_vgpr";
    return res;
  }
  if (measured_vgpr <= target_max_vgpr) {
    res.ok = true;
    res.estimated_waves_per_simd = 12;
    res.reason = "ok: <= 128 VGPR achieves 12 waves/SIMD on gfx1101";
    return res;
  }
  res.ok = false;
  res.estimated_waves_per_simd = (measured_vgpr <= 160) ? 10 : 8;
  res.reason = "VGPR > 128 limits gfx1101 occupancy below 12 waves/SIMD";
  return res;
}

// ----------------------------------------------------------------------------
// 3. Red-Team P1 #5 (BF16-only Activation Guard) & #9 (LoRA FP16 vs FP32 z)
// ----------------------------------------------------------------------------

enum class ActivationDtype : std::uint8_t {
  FP32 = 0,
  BF16 = 1,
  FP16 = 2,
};

struct ActivationPrecisionDecision {
  bool allowed = false;
  std::string reason{};
};

inline ActivationPrecisionDecision validate_prefill_activation_dtype(
    ActivationDtype dtype, float observed_max_abs) {
  ActivationPrecisionDecision dec{};
  if (dtype == ActivationDtype::FP16) {
    dec.allowed = false;
    dec.reason =
        "FP16 is strictly forbidden for p_h/p_gu activations (outliers exceed 65504 -> NaN); use BF16 or FP32";
    return dec;
  }
  if (!std::isfinite(observed_max_abs)) {
    dec.allowed = false;
    dec.reason = "non-finite activation magnitude observed";
    return dec;
  }
  dec.allowed = true;
  dec.reason = (dtype == ActivationDtype::BF16)
                   ? "BF16 allowed (preserves FP32 exponent range without 65504 overflow)"
                   : "FP32 baseline allowed";
  return dec;
}

// IEEE-754 binary16 round-to-nearest-even emulation for Red-Team P1 #9 parity.
inline float round_to_fp16_f32(float x) noexcept {
  if (!std::isfinite(x)) return x;
  constexpr float kFp16Max = 65504.0f;
  if (std::fabs(x) > kFp16Max) {
    return std::copysign(std::numeric_limits<float>::infinity(), x);
  }
  if (x == 0.0f) return x;
  int exp = 0;
  const float mant = std::frexp(x, &exp);  // |mant| in [0.5, 1.0)
  // binary16 has 10 explicit mantissa bits (11 bits total precision)
  const float scaled = std::ldexp(mant, 11);
  const float rounded = std::nearbyint(scaled);
  return std::ldexp(rounded, exp - 11);
}

struct LoraZParityResult {
  bool ok = false;
  bool fp16_overflowed = false;
  double max_abs_err = 0.0;
  double rel_l2_err = 0.0;
  std::string reason{};
};

// Compares Decode FP32 z=(x@A) vs Prefill FP16-rounded z=(fp16(x@A)) followed by
// delta = (z @ B) * scale.
inline LoraZParityResult check_lora_prefill_fp16_vs_decode_fp32_z(
    const std::vector<float>& x,  // [in_dim]
    const std::vector<float>& A,  // [rank, in_dim]
    const std::vector<float>& B,  // [out_dim, rank]
    int in_dim, int rank, int out_dim, float scale,
    double max_rel_l2_tol = 1e-3) {
  LoraZParityResult res{};
  if (in_dim <= 0 || rank <= 0 || out_dim <= 0 ||
      x.size() != static_cast<std::size_t>(in_dim) ||
      A.size() != static_cast<std::size_t>(rank) * in_dim ||
      B.size() != static_cast<std::size_t>(out_dim) * rank) {
    res.reason = "invalid LoRA dimensions";
    return res;
  }

  std::vector<float> z_fp32(static_cast<std::size_t>(rank), 0.0f);
  std::vector<float> z_fp16(static_cast<std::size_t>(rank), 0.0f);
  for (int r = 0; r < rank; ++r) {
    float acc = 0.0f;
    for (int i = 0; i < in_dim; ++i) {
      acc += x[i] * A[static_cast<std::size_t>(r) * in_dim + i];
    }
    z_fp32[r] = acc;
    const float h = round_to_fp16_f32(acc);
    if (!std::isfinite(h)) {
      res.fp16_overflowed = true;
    }
    z_fp16[r] = h;
  }

  if (res.fp16_overflowed) {
    res.ok = false;
    res.reason = "FP16 z intermediate overflowed (>65504); use FP32/BF16 z";
    return res;
  }

  double diff_sq = 0.0;
  double ref_sq = 0.0;
  double max_abs = 0.0;
  for (int o = 0; o < out_dim; ++o) {
    float d32 = 0.0f;
    float d16 = 0.0f;
    for (int r = 0; r < rank; ++r) {
      const float b = B[static_cast<std::size_t>(o) * rank + r];
      d32 += z_fp32[r] * b;
      d16 += z_fp16[r] * b;
    }
    d32 *= scale;
    d16 *= scale;
    const double diff = std::fabs(static_cast<double>(d32) - static_cast<double>(d16));
    if (diff > max_abs) max_abs = diff;
    diff_sq += diff * diff;
    ref_sq += static_cast<double>(d32) * static_cast<double>(d32);
  }

  res.max_abs_err = max_abs;
  res.rel_l2_err = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : 0.0;
  res.ok = (res.rel_l2_err <= max_rel_l2_tol);
  res.reason = res.ok ? "ok: FP16 z matches FP32 z within tolerance"
                      : "FP16 z drift exceeds tolerance; keep FP32 z";
  return res;
}

}  // namespace strata::mix
