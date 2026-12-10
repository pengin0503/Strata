#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace strata::mix {

// ============================================================================
// Layer-Coalesced Slab Loader (Item #7: 20,480 hipMemcpy -> 40 Layer Slabs)
//
// C++17 Header-Only, Zero External Dependencies, Opt-In (Default OFF).
//
// Motivation (Ubuntu 24.04.5 LTS + ROCm 10.2 rocprofv3 capture):
//   Cold model load currently emits ~21,286 __amd_rocclr_copyBuffer calls
//   (~243.9 ms pure driver dispatch overhead; 1.70 s total cold start).
//   Coalescing per-layer tensors into one 256-byte aligned contiguous host
//   staging slab per layer cuts GPU transfer calls from ~20,480 to 40
//   (target cold start: ~0.5 s) with bit-exact (memcmp == 0) tensor data.
// ============================================================================

inline constexpr std::size_t kGpuSlabAlignment = 256;

inline constexpr std::size_t align_up_bytes(std::size_t n,
                                            std::size_t align = kGpuSlabAlignment) noexcept {
  return (align == 0) ? n : ((n + align - 1) / align) * align;
}

struct SlabLoaderConfig {
  bool enabled = false;  // Strictly opt-in (default OFF)
  std::size_t alignment_bytes = kGpuSlabAlignment;
  std::uint64_t vram_safe_ceiling_bytes =
      static_cast<std::uint64_t>(14848) * 1024ULL * 1024ULL;  // Ubuntu Display 14,848 MiB
};

struct TensorSliceDesc {
  std::uint32_t layer_index = 0;
  std::uint32_t tensor_id = 0;
  std::size_t byte_size = 0;
};

struct SlabPlacement {
  std::uint32_t layer_index = 0;
  std::uint32_t tensor_id = 0;
  std::size_t slab_offset = 0;
  std::size_t byte_size = 0;
};

struct LayerSlabPlan {
  std::uint32_t layer_index = 0;
  std::size_t total_slab_bytes = 0;
  std::size_t payload_bytes = 0;
  std::size_t padding_bytes = 0;
  std::vector<SlabPlacement> placements{};
};

struct CoalescedLoadPlan {
  bool ok = false;
  bool coalesced = false;
  std::size_t original_copy_calls = 0;
  std::size_t coalesced_copy_calls = 0;
  std::uint64_t total_slab_bytes = 0;
  std::uint64_t total_payload_bytes = 0;
  std::uint64_t total_padding_bytes = 0;
  std::vector<LayerSlabPlan> layers{};
  std::string reason{};

  double copy_call_reduction_factor() const noexcept {
    if (coalesced_copy_calls == 0) return 1.0;
    return static_cast<double>(original_copy_calls) /
           static_cast<double>(coalesced_copy_calls);
  }

  double padding_overhead_pct() const noexcept {
    if (total_payload_bytes == 0) return 0.0;
    return 100.0 * static_cast<double>(total_padding_bytes) /
           static_cast<double>(total_payload_bytes);
  }
};

inline CoalescedLoadPlan build_layer_slab_plan(
    const std::vector<TensorSliceDesc>& tensors,
    const SlabLoaderConfig& cfg = {}) {
  CoalescedLoadPlan plan{};
  plan.original_copy_calls = tensors.size();

  if (tensors.empty()) {
    plan.ok = true;
    plan.coalesced = cfg.enabled;
    plan.coalesced_copy_calls = 0;
    plan.reason = "empty tensor list";
    return plan;
  }

  if (cfg.alignment_bytes == 0 ||
      (cfg.alignment_bytes & (cfg.alignment_bytes - 1)) != 0) {
    plan.reason = "alignment_bytes must be a non-zero power of two";
    return plan;
  }

  // If opt-in is OFF, preserve 1:1 per-tensor transfer count.
  if (!cfg.enabled) {
    plan.ok = true;
    plan.coalesced = false;
    plan.coalesced_copy_calls = tensors.size();
    for (const auto& t : tensors) {
      plan.total_payload_bytes += t.byte_size;
      plan.total_slab_bytes += t.byte_size;
    }
    plan.reason = "slab coalescing disabled (opt-in OFF)";
    return plan;
  }

  // Group tensors by layer_index while preserving deterministic order.
  std::uint32_t max_layer = 0;
  for (const auto& t : tensors) {
    if (t.layer_index > max_layer) max_layer = t.layer_index;
  }

  std::vector<std::vector<TensorSliceDesc>> by_layer(
      static_cast<std::size_t>(max_layer) + 1);
  for (const auto& t : tensors) {
    by_layer[t.layer_index].push_back(t);
  }

  for (std::uint32_t l = 0; l <= max_layer; ++l) {
    if (by_layer[l].empty()) continue;
    LayerSlabPlan lp{};
    lp.layer_index = l;
    std::size_t cursor = 0;
    for (const auto& t : by_layer[l]) {
      const std::size_t aligned_off = align_up_bytes(cursor, cfg.alignment_bytes);
      lp.padding_bytes += (aligned_off - cursor);
      lp.placements.push_back(SlabPlacement{
          t.layer_index,
          t.tensor_id,
          aligned_off,
          t.byte_size,
      });
      lp.payload_bytes += t.byte_size;
      cursor = aligned_off + t.byte_size;
    }
    const std::size_t final_size = align_up_bytes(cursor, cfg.alignment_bytes);
    lp.padding_bytes += (final_size - cursor);
    lp.total_slab_bytes = final_size;

    plan.total_slab_bytes += lp.total_slab_bytes;
    plan.total_payload_bytes += lp.payload_bytes;
    plan.total_padding_bytes += lp.padding_bytes;
    plan.layers.push_back(std::move(lp));
  }

  plan.coalesced = true;
  plan.coalesced_copy_calls = plan.layers.size();

  if (plan.total_slab_bytes > cfg.vram_safe_ceiling_bytes) {
    plan.ok = false;
    plan.reason = "total slab bytes exceed RX 7800 XT VRAM safe ceiling";
    return plan;
  }

  plan.ok = true;
  plan.reason = "coalesced per-tensor copies into 256B-aligned layer slabs";
  return plan;
}

// Host-staging pack into contiguous slab buffer (zero-initialized padding).
inline bool pack_layer_slab(const LayerSlabPlan& layer_plan,
                            const std::vector<const std::uint8_t*>& src_ptrs,
                            std::vector<std::uint8_t>& out_slab) {
  if (src_ptrs.size() != layer_plan.placements.size()) return false;
  out_slab.assign(layer_plan.total_slab_bytes, 0u);
  for (std::size_t i = 0; i < layer_plan.placements.size(); ++i) {
    const auto& p = layer_plan.placements[i];
    if (p.byte_size == 0) continue;
    if (!src_ptrs[i]) return false;
    if (p.slab_offset + p.byte_size > out_slab.size()) return false;
    std::memcpy(out_slab.data() + p.slab_offset, src_ptrs[i], p.byte_size);
  }
  return true;
}

// Bit-exact verification that every tensor slice in the packed slab matches
// its original source buffer byte-for-byte.
inline bool verify_layer_slab_byte_exact(
    const LayerSlabPlan& layer_plan,
    const std::vector<const std::uint8_t*>& src_ptrs,
    const std::vector<std::uint8_t>& slab) {
  if (src_ptrs.size() != layer_plan.placements.size()) return false;
  if (slab.size() != layer_plan.total_slab_bytes) return false;
  for (std::size_t i = 0; i < layer_plan.placements.size(); ++i) {
    const auto& p = layer_plan.placements[i];
    if (p.byte_size == 0) continue;
    if (!src_ptrs[i]) return false;
    if (p.slab_offset + p.byte_size > slab.size()) return false;
    if (std::memcmp(slab.data() + p.slab_offset, src_ptrs[i], p.byte_size) != 0) {
      return false;
    }
  }
  return true;
}

}  // namespace strata::mix
