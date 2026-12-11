#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::mix {

// ============================================================================
// Prefill Static Router Weight FP16 Cache Planner (Current & Future MoE Models)
//
// Eliminates redundant FP32 -> FP16 casting of static MoE router weights
// (L.moe.gate) on every prefill chunk across all layers.
//
// Example (Qwen4-35B-A3B-mix-s: 40 layers, 256 experts, D=2048):
//   - Per-layer FP16 router weight size: 256 * 2048 * 2 B = 1.0 MiB
//   - All 40 layers cached in VRAM: 40.0 MiB total (only 0.27% of 14848 MiB)
//   - Saved VRAM traffic on 64K prefill (32 chunks x 2048):
//       32 * 40 * (2.0 MiB read + 1.0 MiB write) = 3,840 MiB (~3.75 GiB) saved!
// ============================================================================

struct PrefillRouterCacheConfig {
  std::size_t n_layers = 40;
  std::size_t n_experts = 256;
  std::size_t hidden_dim = 2048;
  double available_vram_headroom_mib = 512.0;
  double max_cache_budget_mib = 96.0;  // Hard cap so router cache never eats KV/scratch
};

struct PrefillRouterCachePlan {
  bool enable_static_fp16_cache = false;
  std::size_t per_layer_fp16_bytes = 0;
  std::size_t total_fp16_bytes = 0;
  double total_fp16_mib = 0.0;
  double saved_vram_traffic_mib_for_chunks(std::size_t n_chunks) const noexcept {
    if (!enable_static_fp16_cache || n_chunks <= 1) return 0.0;
    // Each skipped cast saves 1x FP32 read (4B) + 1x FP16 write (2B) = 6B per weight.
    const double per_chunk_mib =
        (static_cast<double>(total_fp16_bytes) * 3.0) / (1024.0 * 1024.0);
    return per_chunk_mib * static_cast<double>(n_chunks - 1);
  }
};

inline PrefillRouterCachePlan plan_prefill_router_fp16_cache(
    const PrefillRouterCacheConfig& cfg) noexcept {
  PrefillRouterCachePlan plan{};
  plan.per_layer_fp16_bytes = cfg.n_experts * cfg.hidden_dim * sizeof(uint16_t);
  plan.total_fp16_bytes = plan.per_layer_fp16_bytes * cfg.n_layers;
  plan.total_fp16_mib =
      static_cast<double>(plan.total_fp16_bytes) / (1024.0 * 1024.0);
  plan.enable_static_fp16_cache =
      (plan.total_fp16_bytes > 0) &&
      (plan.total_fp16_mib <= cfg.max_cache_budget_mib) &&
      (plan.total_fp16_mib <= cfg.available_vram_headroom_mib * 0.25);
  return plan;
}

}  // namespace strata::mix
