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
// Universal Hybrid SSM/GDN + Full-Attention + MoE/Dense VRAM/RAM Planner
//
// Designed for AMD Radeon RX 7800 XT (16 GiB VRAM) + 32 GiB DDR5 host RAM
// across both current models (Qwen4-35B-A3B-mix-s) and future architectures
// (Qwen4-Flash MoE, 27B Dense 3.2-3.5 bpw, future 64-layer GDN/Attn hybrids).
//
// Enforces all RX 7800 XT hard invariants:
//   - Ubuntu display (15360 / 14848 MiB) & headless (15872 / 15360 MiB) caps
//   - Strict 0-SSD invariant (no host RAM oversubscription beyond safe RAM cap)
//   - KV FP8 strictly forbidden (STRATA_KV_FP8=0); HC Q8 forbidden
//   - GDN Linear-Only guard (Tree-Verify strictly rejected when n_gdn_layers > 0)
//   - Automatic KV format ladder (fp16 -> int8 -> k8v4) & prefill chunk / Avalon
//     ubatch step-down to preserve >= 512 MiB peak VRAM headroom.
// ============================================================================

enum class UbuntuVramProfile {
  Display,   // 15360 MiB cap -> 14848 MiB safe ceiling
  Headless,  // 15872 MiB cap -> 15360 MiB safe ceiling
};

inline constexpr double ubuntu_safe_ceiling_mib(UbuntuVramProfile p) noexcept {
  return (p == UbuntuVramProfile::Headless) ? 15360.0 : 14848.0;
}

enum class KvPrecision {
  Fp16,
  Int8,
  K8V4,
  Fp8Forbidden,
};

inline constexpr double kv_compression_ratio(KvPrecision p) noexcept {
  switch (p) {
    case KvPrecision::Fp16: return 1.0;
    case KvPrecision::Int8: return 0.55;   // 11.0 / 20.0 MiB/1K measured
    case KvPrecision::K8V4: return 0.384;  // 7.68 / 20.0 MiB/1K measured
    case KvPrecision::Fp8Forbidden: return 0.50;
  }
  return 1.0;
}

struct HybridModelArchSpec {
  std::string name{};
  std::size_t n_layers = 40;
  std::size_t n_gdn_layers = 30;
  std::size_t n_attn_layers = 10;
  double base_weights_vram_mib = 12.437 * 1024.0;
  double runtime_fixed_vram_mib = 0.44 * 1024.0;
  double gdn_state_per_layer_mib = 2.048;   // 30 * 2.048 = 61.44 MiB
  double kv_fp16_mib_per_1k = 20.0;         // Full-attention KV rate in FP16
  double host_resident_ram_mib = 6144.0;    // PLE + MoE host tables / buffers
  double prefill_scratch_mib_per_tok = 0.45;
  bool is_moe = true;
};

inline HybridModelArchSpec preset_qwen4_35b_mix_s() {
  return HybridModelArchSpec{
      "Qwen4-35B-A3B-mix-s", 40, 30, 10,
      12.437 * 1024.0, 0.44 * 1024.0, 2.048, 20.0, 6144.0, 0.45, true};
}

inline HybridModelArchSpec preset_qwen4_flash_moe_ram_fit() {
  return HybridModelArchSpec{
      "Qwen4-Flash-MoE-RAM", 48, 36, 12,
      11.8 * 1024.0, 0.50 * 1024.0, 2.048, 24.0, 18432.0, 0.50, true};
}

inline HybridModelArchSpec preset_dense_27b_3p5bpw() {
  return HybridModelArchSpec{
      "27B-Dense-3.5bpw", 48, 0, 48,
      11.9 * 1024.0, 0.48 * 1024.0, 0.0, 32.0, 2048.0, 0.55, false};
}

struct HybridPlacementRequest {
  HybridModelArchSpec arch{};
  UbuntuVramProfile vram_profile = UbuntuVramProfile::Display;
  std::size_t target_ctx = 32768;
  bool allow_kv_compression = true;
  bool request_fp8_kv = false;
  bool request_tree_verify = false;
  double host_ram_ceiling_mib = 26624.0;  // Safe 0-SSD ceiling on 32 GiB DDR5
};

struct HybridPlacementPlan {
  bool accepted = false;
  std::string rejection_reason{};
  KvPrecision selected_kv = KvPrecision::Fp16;
  std::size_t prefill_chunk = 2048;
  std::size_t avalon_ubatch = 128;
  double vram_ceiling_mib = 14848.0;
  double gdn_state_total_mib = 0.0;
  double kv_vram_mib = 0.0;
  double resident_vram_mib = 0.0;
  double estimated_peak_vram_mib = 0.0;
  double host_ram_mib = 0.0;
  bool zero_ssd_safe = false;
  bool linear_only_gdn_enforced = false;
};

inline HybridPlacementPlan plan_hybrid_model_placement(
    const HybridPlacementRequest& req) {
  HybridPlacementPlan plan{};
  plan.vram_ceiling_mib = ubuntu_safe_ceiling_mib(req.vram_profile);
  plan.gdn_state_total_mib =
      static_cast<double>(req.arch.n_gdn_layers) * req.arch.gdn_state_per_layer_mib;
  plan.linear_only_gdn_enforced = (req.arch.n_gdn_layers > 0);
  plan.host_ram_mib = req.arch.host_resident_ram_mib;
  plan.zero_ssd_safe = (plan.host_ram_mib <= req.host_ram_ceiling_mib);

  if (req.request_fp8_kv) {
    plan.accepted = false;
    plan.rejection_reason = "KV FP8 is forbidden (STRATA_KV_FP8=0 invariant)";
    return plan;
  }
  if (req.request_tree_verify && req.arch.n_gdn_layers > 0) {
    plan.accepted = false;
    plan.rejection_reason =
        "Tree-Verify is rejected for GDN hybrid models (Linear-Only state guard)";
    return plan;
  }
  if (!plan.zero_ssd_safe) {
    plan.accepted = false;
    plan.rejection_reason =
        "Host RAM requirement exceeds 0-SSD safe ceiling on 32 GiB DDR5";
    return plan;
  }

  static constexpr KvPrecision kKvLadder[] = {
      KvPrecision::Fp16, KvPrecision::Int8, KvPrecision::K8V4};
  static constexpr std::size_t kChunkLadder[] = {2048, 1536, 1024, 512, 256};
  static constexpr std::size_t kAvalonLadder[] = {128, 64, 32};

  const std::size_t kv_count = req.allow_kv_compression ? 3u : 1u;
  const double ctx_k = static_cast<double>(req.target_ctx) / 1024.0;

  for (std::size_t ki = 0; ki < kv_count; ++ki) {
    const KvPrecision kv = kKvLadder[ki];
    const double kv_mib =
        ctx_k * req.arch.kv_fp16_mib_per_1k * kv_compression_ratio(kv);
    const double resident_mib = req.arch.base_weights_vram_mib +
                                req.arch.runtime_fixed_vram_mib +
                                plan.gdn_state_total_mib + kv_mib;

    for (std::size_t chunk : kChunkLadder) {
      const double scratch_mib =
          static_cast<double>(chunk) * req.arch.prefill_scratch_mib_per_tok;
      const double peak_mib = resident_mib + scratch_mib;
      if (peak_mib <= plan.vram_ceiling_mib) {
        plan.accepted = true;
        plan.selected_kv = kv;
        plan.prefill_chunk = chunk;
        // Scale Avalon ubatch proportionally with chunk headroom.
        plan.avalon_ubatch = (chunk >= 1024) ? kAvalonLadder[0]
                            : (chunk >= 512)  ? kAvalonLadder[1]
                                              : kAvalonLadder[2];
        plan.kv_vram_mib = kv_mib;
        plan.resident_vram_mib = resident_mib;
        plan.estimated_peak_vram_mib = peak_mib;
        return plan;
      }
    }
  }

  plan.accepted = false;
  plan.rejection_reason =
      "Model + KV + minimum prefill chunk exceeds RX 7800 XT safe VRAM ceiling";
  return plan;
}

}  // namespace strata::mix
