#pragma once
#ifndef STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP
#define STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP

// engine/include/strata/core/sota_runtime_orchestrator.hpp
//
// Pack 22 Lane 9 (Track C: Runtime Wiring Bridge #1) +
// Pack 25 Lane 9 (Wave 5 & Wave 6 Orchestrator Upgrade):
// Unified SOTA Runtime Orchestrator & Zero-Overhead Hook Facade.
//
// Purpose:
//   Provides a single, self-contained C++20 header-only Runtime Wiring Bridge
//   (`SotaRuntimeOrchestrator`) so Strata's main inference loops (`session.cpp`,
//   `verify.cpp`, `mtp.cpp`, `expert_cache.cpp`, `alesha_v3_loop.cpp`) can call
//   ONE facade with 1-line opt-in hooks without scattering 35+ `#include`s
//   across `.cpp` / `.cu` / `.hip` translation units.
//
//   Tracks and arbitrates all 36 runtime modules across Waves 1-6 (26 Wave 1-4
//   modules + 10 Wave 5-6 modules added in Packs 23-24), including:
//     - GDN Linear-Only bypass for SnapKV, Cascade Prefix Attention, and
//       Adaptive-Softcap-TurboKV
//     - RDNA 3 52 MiB MALL budget sharing across MallPin-MoE, PLE-MALL-Prefetch,
//       and Zen5-MALL-ShadowCache
//     - Strict FP8 rejection across Incoherence-Dequant and Adaptive-Softcap-KV
//     - 3-tier Speculative Cascade routing, Zero-Copy KV CoW Rollback, and
//       Wave32/Warp32 Parallel Tree Verification
//
// Hard Invariants (strictly enforced; fail-closed):
//   - STRATA_KV_FP8 == 0 (never FP8 KV cache or FP8 weight dequant)
//   - STRATA_HC_Q8  == 0 (never Q8 hidden/cache)
//   - 0-SSD PASS          (zero NVMe/SSD KV spill; pinned DDR5 only)
//   - GDN Linear-Only     (Gated DeltaNet recurrent state stays unquantized/unpruned)
//   - Default OFF         (bit-exact baseline when STRATA_SOTA_AUTOPILOT and
//                          individual STRATA_* module flags are unset/0)

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <sstream>
#include <string>

namespace strata::core {

// ============================================================================
// Environment Variable Names & Hardware Constants
// ============================================================================

inline constexpr const char* kEnvSotaAutopilot = "STRATA_SOTA_AUTOPILOT";
inline constexpr const char* kEnvSotaKvFp8Guard = "STRATA_KV_FP8";
inline constexpr const char* kEnvSotaHcQ8Guard = "STRATA_HC_Q8";
inline constexpr const char* kEnvSotaAllowSsdKvSpill = "STRATA_ALLOW_SSD_KV_SPILL";
inline constexpr const char* kEnvSotaGdnQuantUnsafe = "STRATA_GDN_QUANT_UNSAFE";
inline constexpr const char* kEnvSotaZeroSsdPass = "STRATA_ZERO_SSD_PASS";
inline constexpr const char* kEnvSotaGdnLinearOnly = "STRATA_GDN_LINEAR_ONLY";

// Hardware invariants matching RX 7800 XT (gfx1101), optional RTX 3060 (sm_86),
// and Ryzen 7 9700X (Zen 5) with 64 GiB DDR5 host RAM.
inline constexpr std::uint64_t kSotaOrchMiB = 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSotaOrchGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr std::uint64_t kSotaRx7800XtSafeVramBytes = 14848ULL * kSotaOrchMiB;
inline constexpr std::uint64_t kSotaRtx3060SafeVramBytes = 11468ULL * kSotaOrchMiB;
inline constexpr std::uint64_t kSotaSafeMallPinCapBytes = 52ULL * kSotaOrchMiB;
inline constexpr std::uint64_t kSotaDefaultPinnedDdr5Bytes = 20ULL * kSotaOrchGiB;
inline constexpr std::uint32_t kSotaRdna3WmmaRowThreshold = 16u;
inline constexpr std::uint32_t kSotaRx7800XtCuCount = 60u;
inline constexpr std::uint32_t kSotaRtx3060SmCount = 28u;
inline constexpr std::uint32_t kSotaZen5DefaultCores = 8u;
inline constexpr std::uint32_t kSotaParallelTreeVerifyMaxNodes = 64u;
inline constexpr std::uint32_t kSotaWave32LaneCount = 32u;

namespace sota_orch_detail {

enum class EnvTriState : std::uint8_t {
  Unset = 0,
  Disabled = 1,
  Enabled = 2,
  Other = 3,
};

inline EnvTriState read_env_tristate(const char* name) noexcept {
  const char* v = opt::detail::read_env_cstr(name);
  if (v == nullptr || v[0] == '\0') {
    return EnvTriState::Unset;
  }
  if (v[0] == '0' && v[1] == '\0') {
    return EnvTriState::Disabled;
  }
  if (v[0] == '1' && v[1] == '\0') {
    return EnvTriState::Enabled;
  }
  return EnvTriState::Other;
}

inline bool is_strictly_zero_or_unset(const char* name) noexcept {
  const EnvTriState state = read_env_tristate(name);
  return state == EnvTriState::Unset || state == EnvTriState::Disabled;
}

inline bool is_strictly_one_or_unset(const char* name) noexcept {
  const EnvTriState state = read_env_tristate(name);
  return state == EnvTriState::Unset || state == EnvTriState::Enabled;
}

inline bool resolve_module_flag(const char* name, bool autopilot_on) noexcept {
  const EnvTriState state = read_env_tristate(name);
  if (state == EnvTriState::Enabled) {
    return true;
  }
  if (state == EnvTriState::Disabled) {
    return false;
  }
  return autopilot_on;
}

inline constexpr std::uint64_t sat_add_u64(std::uint64_t a,
                                           std::uint64_t b) noexcept {
  return (UINT64_MAX - a < b) ? UINT64_MAX : (a + b);
}

inline constexpr std::uint64_t sat_mul_u64(std::uint64_t a,
                                           std::uint64_t b) noexcept {
  if (a == 0ULL || b == 0ULL) {
    return 0ULL;
  }
  return (UINT64_MAX / a < b) ? UINT64_MAX : (a * b);
}

inline double clamp_finite(double v, double lo, double hi,
                           double fallback) noexcept {
  if (!std::isfinite(v)) {
    return fallback;
  }
  if (std::fpclassify(v) == FP_SUBNORMAL) {
    v = 0.0;
  }
  if (v < lo) {
    return lo;
  }
  if (v > hi) {
    return hi;
  }
  return v;
}

inline double compute_thermal_scale(double temp_c, double limit_c) noexcept {
  if (!std::isfinite(temp_c) || !std::isfinite(limit_c) || limit_c <= 0.0) {
    return 1.0;
  }
  const double ramp_start = limit_c - 6.0;
  if (temp_c <= ramp_start) {
    return 1.0;
  }
  const double ramp_end = limit_c + 4.0;
  if (temp_c >= ramp_end) {
    return 0.5;
  }
  const double frac = (temp_c - ramp_start) / (ramp_end - ramp_start);
  return 1.0 - 0.5 * frac;
}

inline std::uint32_t compute_splitkv_partitions(std::uint32_t seq_len,
                                                std::uint32_t kv_heads,
                                                std::uint32_t compute_units) noexcept {
  if (seq_len < 1024u || compute_units == 0u) {
    return 1u;
  }
  const std::uint32_t safe_heads = (kv_heads == 0u) ? 1u : kv_heads;
  const std::uint32_t max_by_seq = std::max<std::uint32_t>(1u, seq_len / 256u);
  const std::uint32_t target_blocks = std::max<std::uint32_t>(1u, compute_units);
  const std::uint32_t desired =
      1u + (target_blocks - 1u) / safe_heads;
  return std::clamp<std::uint32_t>(desired, 1u, std::min<std::uint32_t>(max_by_seq, 32u));
}

// Overflow-safe proportional split of `budget` between two byte demands `a_want`
// and `b_want`, guaranteeing `a_out <= a_want`, `b_out <= b_want`, and
// `a_out + b_out <= budget`.
inline void split_two_way_budget(std::uint64_t budget,
                                 std::uint64_t a_want,
                                 std::uint64_t b_want,
                                 std::uint64_t& a_out,
                                 std::uint64_t& b_out) noexcept {
  a_out = 0ULL;
  b_out = 0ULL;
  if (budget == 0ULL || (a_want == 0ULL && b_want == 0ULL)) {
    return;
  }
  if (a_want == 0ULL) {
    b_out = std::min<std::uint64_t>(budget, b_want);
    return;
  }
  if (b_want == 0ULL) {
    a_out = std::min<std::uint64_t>(budget, a_want);
    return;
  }
  const std::uint64_t total_want = sat_add_u64(a_want, b_want);
  if (total_want <= budget) {
    a_out = a_want;
    b_out = b_want;
    return;
  }
  // Proportional split using double normalized ratios (overflow-safe up to UINT64_MAX).
  const double a_d = static_cast<double>(a_want);
  const double b_d = static_cast<double>(b_want);
  const double denom = a_d + b_d;
  const double frac_a = (denom > 0.0 && std::isfinite(denom))
                            ? std::clamp(a_d / denom, 0.0, 1.0)
                            : 0.5;
  const double raw_a = std::floor(static_cast<double>(budget) * frac_a);
  std::uint64_t alloc_a = (!std::isfinite(raw_a) || raw_a <= 0.0)
                              ? 0ULL
                              : ((raw_a >= static_cast<double>(budget))
                                     ? budget
                                     : static_cast<std::uint64_t>(raw_a));
  alloc_a = std::min<std::uint64_t>(alloc_a, std::min<std::uint64_t>(a_want, budget));
  std::uint64_t rem = budget - alloc_a;
  std::uint64_t alloc_b = std::min<std::uint64_t>(b_want, rem);
  // If b_want was smaller than its remainder, pass leftover back to a_want.
  rem -= alloc_b;
  if (rem > 0ULL && alloc_a < a_want) {
    const std::uint64_t extra_a = std::min<std::uint64_t>(rem, a_want - alloc_a);
    alloc_a += extra_a;
  }
  a_out = alloc_a;
  b_out = alloc_b;
}

struct MallBudgetAllocation {
  std::uint64_t effective_cap_bytes = 0ULL;
  std::uint64_t moe_budget_bytes = 0ULL;
  std::uint64_t ple_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_allocated_bytes = 0ULL;
  bool arbitrated = false;
};

// Arbitrates the RX 7800 XT 52 MiB MALL safe pin cap across up to 3 consumers:
//   1. MallPin-MoE / Infinity Cache Tiler (`moe_want`)
//   2. PLE-MALL-Prefetch (`ple_want`)
//   3. Zen5-MALL-ShadowCache (`shadow_want`)
// Guarantees `moe_budget_bytes + ple_allocated_bytes + zen5_shadow_allocated_bytes
// <= effective_cap_bytes <= kSotaSafeMallPinCapBytes`.
inline MallBudgetAllocation arbitrate_mall_budget(std::uint64_t effective_cap,
                                                  std::uint64_t moe_want,
                                                  std::uint64_t ple_want,
                                                  std::uint64_t shadow_want) noexcept {
  MallBudgetAllocation alloc;
  alloc.effective_cap_bytes = std::min<std::uint64_t>(effective_cap, kSotaSafeMallPinCapBytes);
  const std::uint64_t cap = alloc.effective_cap_bytes;
  if (cap == 0ULL) {
    return alloc;
  }

  const std::uint32_t active_consumers =
      static_cast<std::uint32_t>(moe_want > 0ULL) +
      static_cast<std::uint32_t>(ple_want > 0ULL) +
      static_cast<std::uint32_t>(shadow_want > 0ULL);
  if (active_consumers == 0u) {
    return alloc;
  }

  const std::uint64_t non_moe_want = sat_add_u64(ple_want, shadow_want);
  const std::uint64_t total_want = sat_add_u64(moe_want, non_moe_want);

  if (total_want <= cap) {
    alloc.moe_budget_bytes = moe_want;
    alloc.ple_allocated_bytes = ple_want;
    alloc.zen5_shadow_allocated_bytes = shadow_want;
    alloc.arbitrated = (active_consumers > 1u);
    return alloc;
  }

  // Contention: total demand exceeds the 52 MiB safe cap.
  alloc.arbitrated = (active_consumers > 1u);

  if (moe_want == 0ULL) {
    split_two_way_budget(cap, ple_want, shadow_want,
                         alloc.ple_allocated_bytes,
                         alloc.zen5_shadow_allocated_bytes);
    return alloc;
  }

  if (non_moe_want == 0ULL) {
    alloc.moe_budget_bytes = std::min<std::uint64_t>(cap, moe_want);
    return alloc;
  }

  // Both MoE and Wave 5-6 MALL consumers (PLE / Zen5 Shadow) are contending:
  // Reserve at least 50% of cap for MoE when MoE needs >= 50%, otherwise give
  // MoE its exact need and split the remainder across PLE + Zen5 Shadow.
  const std::uint64_t half_cap = cap / 2ULL;
  const std::uint64_t moe_floor = std::min<std::uint64_t>(moe_want, half_cap);
  const std::uint64_t non_moe_budget = cap - moe_floor;
  split_two_way_budget(non_moe_budget, ple_want, shadow_want,
                       alloc.ple_allocated_bytes,
                       alloc.zen5_shadow_allocated_bytes);
  const std::uint64_t used_non_moe =
      alloc.ple_allocated_bytes + alloc.zen5_shadow_allocated_bytes;
  alloc.moe_budget_bytes = std::min<std::uint64_t>(moe_want, cap - used_non_moe);
  return alloc;
}

}  // namespace sota_orch_detail

// ============================================================================
// Dynamic Master Autopilot Toggle (NEVER static-const cached; default OFF)
// ============================================================================

inline bool sota_autopilot_enabled() noexcept {
  return opt::env_flag_enabled(kEnvSotaAutopilot);
}

// ============================================================================
// Dynamic Per-Module Flag Snapshot (Waves 1-6: 36 Tracked Modules)
// ============================================================================

struct SotaOrchestratorFlags {
  bool autopilot = false;  // STRATA_SOTA_AUTOPILOT

  // Stage 1: Prefill & Prefix Reuse
  bool chunked_prefill_sched = false;  // STRATA_CHUNKED_PREFILL_SCHED
  bool radix_prefix_cache = false;     // STRATA_RADIX_PREFIX_CACHE
  bool cacheblend_rag = false;         // STRATA_CACHEBLEND_RAG

  // Stage 2: KV Residency & GDN Hybrid
  bool duo_turbo_quest = false;        // STRATA_DUO_TURBO_QUEST
  bool duo_attention = false;          // STRATA_DUO_ATTENTION
  bool turboquant_kv = false;          // STRATA_TURBOQUANT_KV
  bool shadowkv_quest = false;         // STRATA_SHADOWKV_QUEST
  bool paged_kv_manager = false;       // STRATA_PAGED_KV_MANAGER
  bool rope_aware_kv_quant = false;    // STRATA_ROPE_AWARE_KV_QUANT
  bool deepseek_nsa = false;           // STRATA_DEEPSEEK_NSA
  bool gdn_hybrid_cache = false;       // STRATA_GDN_HYBRID_CACHE

  // Stage 3: MoE Verify & RDNA3 MALL/WMMA
  bool mallpin_spec_moe = false;       // STRATA_MALLPIN_SPEC_MOE
  bool rdna3_wmma_planner = false;     // STRATA_RDNA3_WMMA_PLANNER
  bool infinity_cache_tiler = false;   // STRATA_INFINITY_CACHE_TILER
  bool pregated_moe_sched = false;     // STRATA_PREGATED_MOE_SCHED
  bool wave32_dpp_reduce = false;      // STRATA_WAVE32_DPP_REDUCE

  // Stage 4: Speculative Decoding
  bool grammar_spec_tree = false;      // STRATA_GRAMMAR_SPEC_TREE
  bool eagle3_dynamic_tree = false;    // STRATA_EAGLE3_DYNAMIC_TREE
  bool lookahead_decoding = false;     // STRATA_LOOKAHEAD_DECODING
  bool xgrammar_bitmask = false;       // STRATA_XGRAMMAR_BITMASK
  bool entropy_adaptive_spec = false;  // STRATA_ENTROPY_ADAPTIVE_SPEC

  // Stage 5: Heterogeneous Dispatch & Split-KV
  bool hetero_zerobubble = false;      // STRATA_HETERO_ZEROBUBBLE
  bool flash_splitkv_planner = false;  // STRATA_FLASH_SPLITKV_PLANNER
  bool overlap_scheduler = false;      // STRATA_OVERLAP_SCHEDULER
  bool thermal_sustain_gov = false;    // STRATA_THERMAL_SUSTAIN_GOV

  // Auxiliary Sampler Flag
  bool advanced_sampler = false;       // STRATA_ADV_SAMPLER

  // Wave 5 (Pack 23 — 5 Modules)
  bool sink_softcap_attn = false;      // STRATA_SINK_SOFTCAP_ATTN
  bool spec_cascade_router = false;    // STRATA_SPEC_CASCADE_ROUTER
  bool incoherence_dequant = false;    // STRATA_INCOHERENCE_DEQUANT
  bool ple_mall_prefetch = false;      // STRATA_PLE_MALL_PREFETCH
  bool spec_kv_cow_rollback = false;   // STRATA_SPEC_KV_COW_ROLLBACK

  // Wave 6 (Pack 24 — 5 Modules)
  bool cascade_prefix_attn = false;    // STRATA_CASCADE_PREFIX_ATTN
  bool snapkv_heavy_hitter = false;    // STRATA_SNAPKV_HEAVY_HITTER
  bool parallel_tree_verify = false;   // STRATA_PARALLEL_TREE_VERIFY
  bool zen5_mall_shadow_cache = false; // STRATA_ZEN5_MALL_SHADOW_CACHE
  bool adaptive_softcap_kv = false;    // STRATA_ADAPTIVE_SOFTCAP_KV

  static constexpr std::uint32_t kWave56TrackedModules = 10u;
  static constexpr std::uint32_t kTrackedModules = 36u;

  static SotaOrchestratorFlags from_env() noexcept {
    SotaOrchestratorFlags f;
    f.autopilot = sota_autopilot_enabled();
    const bool ap = f.autopilot;

    // Stage 1
    f.chunked_prefill_sched =
        sota_orch_detail::resolve_module_flag("STRATA_CHUNKED_PREFILL_SCHED", ap);
    f.radix_prefix_cache =
        sota_orch_detail::resolve_module_flag("STRATA_RADIX_PREFIX_CACHE", ap);
    f.cacheblend_rag =
        sota_orch_detail::resolve_module_flag("STRATA_CACHEBLEND_RAG", ap);

    // Stage 2
    f.duo_turbo_quest =
        sota_orch_detail::resolve_module_flag("STRATA_DUO_TURBO_QUEST", ap);
    f.duo_attention =
        sota_orch_detail::resolve_module_flag("STRATA_DUO_ATTENTION", ap);
    f.turboquant_kv =
        sota_orch_detail::resolve_module_flag("STRATA_TURBOQUANT_KV", ap);
    f.shadowkv_quest =
        sota_orch_detail::resolve_module_flag("STRATA_SHADOWKV_QUEST", ap);
    f.paged_kv_manager =
        sota_orch_detail::resolve_module_flag("STRATA_PAGED_KV_MANAGER", ap);
    f.rope_aware_kv_quant =
        sota_orch_detail::resolve_module_flag("STRATA_ROPE_AWARE_KV_QUANT", ap);
    f.deepseek_nsa =
        sota_orch_detail::resolve_module_flag("STRATA_DEEPSEEK_NSA", ap);
    f.gdn_hybrid_cache =
        sota_orch_detail::resolve_module_flag("STRATA_GDN_HYBRID_CACHE", ap);

    // Stage 3
    f.mallpin_spec_moe =
        sota_orch_detail::resolve_module_flag("STRATA_MALLPIN_SPEC_MOE", ap);
    f.rdna3_wmma_planner =
        sota_orch_detail::resolve_module_flag("STRATA_RDNA3_WMMA_PLANNER", ap);
    f.infinity_cache_tiler =
        sota_orch_detail::resolve_module_flag("STRATA_INFINITY_CACHE_TILER", ap);
    f.pregated_moe_sched =
        sota_orch_detail::resolve_module_flag("STRATA_PREGATED_MOE_SCHED", ap);
    f.wave32_dpp_reduce =
        sota_orch_detail::resolve_module_flag("STRATA_WAVE32_DPP_REDUCE", ap);

    // Stage 4
    f.grammar_spec_tree =
        sota_orch_detail::resolve_module_flag("STRATA_GRAMMAR_SPEC_TREE", ap);
    f.eagle3_dynamic_tree =
        sota_orch_detail::resolve_module_flag("STRATA_EAGLE3_DYNAMIC_TREE", ap);
    f.lookahead_decoding =
        sota_orch_detail::resolve_module_flag("STRATA_LOOKAHEAD_DECODING", ap);
    f.xgrammar_bitmask =
        sota_orch_detail::resolve_module_flag("STRATA_XGRAMMAR_BITMASK", ap);
    f.entropy_adaptive_spec =
        sota_orch_detail::resolve_module_flag("STRATA_ENTROPY_ADAPTIVE_SPEC", ap);

    // Stage 5
    f.hetero_zerobubble =
        sota_orch_detail::resolve_module_flag("STRATA_HETERO_ZEROBUBBLE", ap);
    f.flash_splitkv_planner =
        sota_orch_detail::resolve_module_flag("STRATA_FLASH_SPLITKV_PLANNER", ap);
    f.overlap_scheduler =
        sota_orch_detail::resolve_module_flag("STRATA_OVERLAP_SCHEDULER", ap);
    f.thermal_sustain_gov =
        sota_orch_detail::resolve_module_flag("STRATA_THERMAL_SUSTAIN_GOV", ap);

    // Aux
    f.advanced_sampler =
        sota_orch_detail::resolve_module_flag("STRATA_ADV_SAMPLER", ap);

    // Wave 5 (Pack 23)
    f.sink_softcap_attn =
        sota_orch_detail::resolve_module_flag("STRATA_SINK_SOFTCAP_ATTN", ap);
    f.spec_cascade_router =
        sota_orch_detail::resolve_module_flag("STRATA_SPEC_CASCADE_ROUTER", ap);
    f.incoherence_dequant =
        sota_orch_detail::resolve_module_flag("STRATA_INCOHERENCE_DEQUANT", ap);
    f.ple_mall_prefetch =
        sota_orch_detail::resolve_module_flag("STRATA_PLE_MALL_PREFETCH", ap);
    f.spec_kv_cow_rollback =
        sota_orch_detail::resolve_module_flag("STRATA_SPEC_KV_COW_ROLLBACK", ap);

    // Wave 6 (Pack 24)
    f.cascade_prefix_attn =
        sota_orch_detail::resolve_module_flag("STRATA_CASCADE_PREFIX_ATTN", ap);
    f.snapkv_heavy_hitter =
        sota_orch_detail::resolve_module_flag("STRATA_SNAPKV_HEAVY_HITTER", ap);
    f.parallel_tree_verify =
        sota_orch_detail::resolve_module_flag("STRATA_PARALLEL_TREE_VERIFY", ap);
    f.zen5_mall_shadow_cache =
        sota_orch_detail::resolve_module_flag("STRATA_ZEN5_MALL_SHADOW_CACHE", ap);
    f.adaptive_softcap_kv =
        sota_orch_detail::resolve_module_flag("STRATA_ADAPTIVE_SOFTCAP_KV", ap);

    return f;
  }

  std::uint32_t enabled_wave56_module_count() const noexcept {
    return static_cast<std::uint32_t>(sink_softcap_attn) +
           static_cast<std::uint32_t>(spec_cascade_router) +
           static_cast<std::uint32_t>(incoherence_dequant) +
           static_cast<std::uint32_t>(ple_mall_prefetch) +
           static_cast<std::uint32_t>(spec_kv_cow_rollback) +
           static_cast<std::uint32_t>(cascade_prefix_attn) +
           static_cast<std::uint32_t>(snapkv_heavy_hitter) +
           static_cast<std::uint32_t>(parallel_tree_verify) +
           static_cast<std::uint32_t>(zen5_mall_shadow_cache) +
           static_cast<std::uint32_t>(adaptive_softcap_kv);
  }

  std::uint32_t enabled_module_count() const noexcept {
    return static_cast<std::uint32_t>(chunked_prefill_sched) +
           static_cast<std::uint32_t>(radix_prefix_cache) +
           static_cast<std::uint32_t>(cacheblend_rag) +
           static_cast<std::uint32_t>(duo_turbo_quest) +
           static_cast<std::uint32_t>(duo_attention) +
           static_cast<std::uint32_t>(turboquant_kv) +
           static_cast<std::uint32_t>(shadowkv_quest) +
           static_cast<std::uint32_t>(paged_kv_manager) +
           static_cast<std::uint32_t>(rope_aware_kv_quant) +
           static_cast<std::uint32_t>(deepseek_nsa) +
           static_cast<std::uint32_t>(gdn_hybrid_cache) +
           static_cast<std::uint32_t>(mallpin_spec_moe) +
           static_cast<std::uint32_t>(rdna3_wmma_planner) +
           static_cast<std::uint32_t>(infinity_cache_tiler) +
           static_cast<std::uint32_t>(pregated_moe_sched) +
           static_cast<std::uint32_t>(wave32_dpp_reduce) +
           static_cast<std::uint32_t>(grammar_spec_tree) +
           static_cast<std::uint32_t>(eagle3_dynamic_tree) +
           static_cast<std::uint32_t>(lookahead_decoding) +
           static_cast<std::uint32_t>(xgrammar_bitmask) +
           static_cast<std::uint32_t>(entropy_adaptive_spec) +
           static_cast<std::uint32_t>(hetero_zerobubble) +
           static_cast<std::uint32_t>(flash_splitkv_planner) +
           static_cast<std::uint32_t>(overlap_scheduler) +
           static_cast<std::uint32_t>(thermal_sustain_gov) +
           static_cast<std::uint32_t>(advanced_sampler) +
           enabled_wave56_module_count();
  }

  bool any_prefill_active() const noexcept {
    return chunked_prefill_sched || radix_prefix_cache || cacheblend_rag ||
           cascade_prefix_attn;
  }

  bool any_kv_residency_active() const noexcept {
    return duo_turbo_quest || duo_attention || turboquant_kv ||
           shadowkv_quest || paged_kv_manager || rope_aware_kv_quant ||
           deepseek_nsa || gdn_hybrid_cache || sink_softcap_attn ||
           snapkv_heavy_hitter || adaptive_softcap_kv;
  }

  bool any_moe_verify_active() const noexcept {
    return mallpin_spec_moe || rdna3_wmma_planner || infinity_cache_tiler ||
           pregated_moe_sched || wave32_dpp_reduce || incoherence_dequant ||
           ple_mall_prefetch || zen5_mall_shadow_cache;
  }

  bool any_speculative_active() const noexcept {
    return grammar_spec_tree || eagle3_dynamic_tree || lookahead_decoding ||
           xgrammar_bitmask || entropy_adaptive_spec || spec_cascade_router ||
           spec_kv_cow_rollback || parallel_tree_verify;
  }

  bool any_hetero_dispatch_active() const noexcept {
    return hetero_zerobubble || flash_splitkv_planner || overlap_scheduler ||
           thermal_sustain_gov || zen5_mall_shadow_cache;
  }

  bool any_wave56_active() const noexcept {
    return enabled_wave56_module_count() > 0u;
  }

  bool any_active() const noexcept {
    return enabled_module_count() > 0u;
  }
};

// ============================================================================
// Hard Invariant Verification Diagnostics
// ============================================================================

enum class SotaInvariantBit : std::uint32_t {
  None = 0u,
  KvFp8Forbidden = 1u << 0,
  HcQ8Forbidden = 1u << 1,
  SsdSpillForbidden = 1u << 2,
  GdnLinearOnlyViolated = 1u << 3,
};

struct SotaHardInvariantReport {
  bool ok = true;
  bool kv_fp8_zero_ok = true;
  bool hc_q8_zero_ok = true;
  bool zero_ssd_pass_ok = true;
  bool gdn_linear_only_ok = true;
  std::uint32_t violation_mask = 0u;
  std::string diagnostic_summary;
};

// ============================================================================
// Hardware Topology Profile (Single-GPU RX 7800 XT or Dual-GPU + RTX 3060)
// ============================================================================

struct SotaHardwareProfile {
  bool has_rx7800xt = true;
  bool has_rtx3060 = false;
  std::uint64_t rx7800xt_safe_vram_bytes = kSotaRx7800XtSafeVramBytes;
  std::uint64_t rtx3060_safe_vram_bytes = 0ULL;
  std::uint64_t rx7800xt_mall_pin_cap_bytes = kSotaSafeMallPinCapBytes;
  std::uint64_t pinned_ddr5_bytes = kSotaDefaultPinnedDdr5Bytes;
  std::uint32_t rx7800xt_cu_count = kSotaRx7800XtCuCount;
  std::uint32_t rtx3060_sm_count = 0u;
  std::uint32_t zen5_physical_cores = kSotaZen5DefaultCores;

  static constexpr SotaHardwareProfile rx7800xt_single_gpu() noexcept {
    SotaHardwareProfile p;
    p.has_rx7800xt = true;
    p.has_rtx3060 = false;
    p.rx7800xt_safe_vram_bytes = kSotaRx7800XtSafeVramBytes;
    p.rtx3060_safe_vram_bytes = 0ULL;
    p.rx7800xt_mall_pin_cap_bytes = kSotaSafeMallPinCapBytes;
    p.pinned_ddr5_bytes = kSotaDefaultPinnedDdr5Bytes;
    p.rx7800xt_cu_count = kSotaRx7800XtCuCount;
    p.rtx3060_sm_count = 0u;
    p.zen5_physical_cores = kSotaZen5DefaultCores;
    return p;
  }

  static constexpr SotaHardwareProfile rx7800xt_rtx3060_dual_gpu() noexcept {
    SotaHardwareProfile p = rx7800xt_single_gpu();
    p.has_rtx3060 = true;
    p.rtx3060_safe_vram_bytes = kSotaRtx3060SafeVramBytes;
    p.rtx3060_sm_count = kSotaRtx3060SmCount;
    return p;
  }
};

// ============================================================================
// Stage 1: Prefill Stage (Chunked Prefill + Radix + CacheBlend + Cascade Prefix)
// ============================================================================

struct SotaPrefillStageRequest {
  std::uint32_t prompt_tokens = 0u;
  std::uint32_t radix_prefix_matched_tokens = 0u;
  std::uint32_t rag_chunk_count = 0u;
  std::uint32_t rag_reusable_tokens = 0u;
  std::uint32_t active_decode_requests = 0u;
  std::uint32_t max_chunk_budget_tokens = 512u;
  double rag_hkvd_recompute_ratio = 0.15;
  // Wave 6: Cascade Shared-Prefix Attention (L0/L1 cohort sharing + GDN bypass)
  std::uint32_t cascade_shared_prefix_tokens = 0u;
  std::uint32_t cascade_batch_cohort_size = 1u;
  bool is_gdn_linear_layer = false;
};

struct SotaPrefillStageDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool use_radix_prefix_reuse = false;
  bool use_cacheblend_rag_fusion = false;
  bool use_chunked_prefill = false;
  bool interleave_decode_slices = false;
  std::uint32_t reused_prefix_tokens = 0u;
  std::uint32_t rag_recomputed_tokens = 0u;
  std::uint32_t effective_prefill_tokens = 0u;
  std::uint32_t chunk_size_tokens = 0u;
  std::uint32_t scheduled_chunks = 0u;
  // Wave 6: Cascade Shared-Prefix Attention routing & GDN Linear-Only bypass
  bool use_cascade_prefix_attn = false;
  bool cascade_prefix_bypassed_gdn = false;
  std::uint32_t cascade_shared_prefix_tokens = 0u;
};

// ============================================================================
// Stage 2: KV Residency Stage (Duo-Turbo-Quest + GDN-Hybrid + Wave 5-6 KV/Attn)
// ============================================================================

struct SotaKvResidencyRequest {
  std::uint64_t context_tokens = 0ULL;
  std::uint32_t num_attention_layers = 24u;
  std::uint32_t num_gdn_linear_layers = 0u;
  std::uint32_t kv_heads = 8u;
  std::uint32_t head_dim = 128u;
  std::uint64_t rx7800xt_available_kv_bytes = 4ULL * kSotaOrchGiB;
  std::uint64_t rtx3060_available_kv_bytes = 6ULL * kSotaOrchGiB;
  std::uint64_t pinned_ddr5_available_bytes = 16ULL * kSotaOrchGiB;
  double retrieval_head_ratio = 0.25;
  bool request_ssd_spill = false;
  bool request_gdn_quant_or_evict = false;
  // Wave 5-6: Sink-Softcap, SnapKV Heavy-Hitter, Adaptive-Softcap-TurboKV
  bool is_gdn_linear_layer = false;
  bool request_fp8_kv = false;
  float attn_logit_softcap = 0.0f;
  bool use_virtual_attn_sink = false;
  std::uint64_t snapkv_target_budget_tokens = 0ULL;
};

struct SotaKvResidencyDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool zero_ssd_pass_enforced = true;
  bool gdn_linear_only_enforced = true;
  bool use_duo_turbo_quest = false;
  bool use_dual_gpu_kv_tier = false;
  bool use_pinned_ddr5_tier = false;
  bool fits_without_ssd = true;
  std::uint32_t active_tier_count = 1u;
  std::uint64_t gdn_recurrent_state_bytes = 0ULL;
  std::uint64_t rx7800xt_hot_kv_bytes = 0ULL;
  std::uint64_t rtx3060_warm_kv_bytes = 0ULL;
  std::uint64_t pinned_ddr5_cold_kv_bytes = 0ULL;
  std::uint64_t ssd_spill_bytes = 0ULL;
  // Wave 5-6 routing & conflict resolution
  bool use_sink_softcap_attn = false;
  bool use_snapkv_heavy_hitter = false;
  bool use_adaptive_softcap_kv = false;
  bool snapkv_bypassed_gdn = false;
  bool adaptive_softcap_kv_bypassed_gdn = false;
  bool fp8_kv_rejected = false;
  std::uint64_t snapkv_retained_tokens = 0ULL;
};

// ============================================================================
// Stage 3: MoE Verify Stage (MallPin 52 MiB + PLE + Zen5 Shadow + Incoherence)
// ============================================================================

enum class SotaWmmaDispatchMode : std::uint8_t {
  ScalarValu = 0,
  Rdna3WmmaWave32 = 1,
  AmpereMmaWarp32 = 2,
};

inline const char* sota_wmma_dispatch_mode_name(SotaWmmaDispatchMode m) noexcept {
  switch (m) {
    case SotaWmmaDispatchMode::ScalarValu:
      return "ScalarValu";
    case SotaWmmaDispatchMode::Rdna3WmmaWave32:
      return "Rdna3WmmaWave32";
    case SotaWmmaDispatchMode::AmpereMmaWarp32:
      return "AmpereMmaWarp32";
  }
  return "ScalarValu";
}

struct SotaMoeVerifyRequest {
  std::uint32_t verify_token_rows = 1u;
  std::uint32_t active_experts_per_token = 8u;
  std::uint32_t unique_experts_touched = 8u;
  std::uint64_t expert_weight_bytes = 6ULL * kSotaOrchMiB;
  std::uint64_t mall_pin_budget_bytes = kSotaSafeMallPinCapBytes;
  std::uint32_t cold_cpu_experts = 0u;
  std::uint64_t rtx3060_spill_budget_bytes = 256ULL * kSotaOrchMiB;
  bool fp16_or_bf16_weights = true;
  // Wave 5-6: MALL 52 MiB sharing (PLE-MALL + Zen5-MALL-Shadow) & Incoherence Dequant
  std::uint64_t ple_mall_requested_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_requested_bytes = 0ULL;
  bool request_fp8_dequant = false;
  std::uint32_t incoherence_weight_bits = 3u;
};

struct SotaMoeVerifyDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool use_mallpin_moe = false;
  bool use_rtx3060_cold_spill = false;
  SotaWmmaDispatchMode wmma_mode = SotaWmmaDispatchMode::ScalarValu;
  std::uint64_t mall_pinned_bytes = 0ULL;
  std::uint32_t mall_pinned_expert_count = 0u;
  std::uint32_t rtx3060_spilled_experts = 0u;
  std::uint32_t zen5_overlap_expert_cap = 0u;
  std::uint32_t zen5_threads_assigned = 0u;
  // Wave 5-6 routing & MALL 52 MiB budget arbitration
  bool use_ple_mall_prefetch = false;
  bool use_zen5_mall_shadow_cache = false;
  bool use_incoherence_dequant = false;
  bool fp8_dequant_rejected = false;
  bool mall_budget_arbitrated = false;
  std::uint64_t ple_mall_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_allocated_bytes = 0ULL;
  std::uint64_t total_mall_allocated_bytes = 0ULL;
};

// ============================================================================
// Stage 4: Speculative Stage (Entropy + Grammar/EAGLE-3/Lookahead + Wave 5-6)
// ============================================================================

enum class SotaSpecStrategy : std::uint8_t {
  BaselineNone = 0,
  GrammarGuidedSpecTree = 1,
  Eagle3DynamicTree = 2,
  LookaheadNgram = 3,
  EntropyAdaptiveLinear = 4,
};

inline const char* sota_spec_strategy_name(SotaSpecStrategy s) noexcept {
  switch (s) {
    case SotaSpecStrategy::BaselineNone:
      return "BaselineNone";
    case SotaSpecStrategy::GrammarGuidedSpecTree:
      return "GrammarGuidedSpecTree";
    case SotaSpecStrategy::Eagle3DynamicTree:
      return "Eagle3DynamicTree";
    case SotaSpecStrategy::LookaheadNgram:
      return "LookaheadNgram";
    case SotaSpecStrategy::EntropyAdaptiveLinear:
      return "EntropyAdaptiveLinear";
  }
  return "BaselineNone";
}

enum class SotaSpecCascadeTier : std::uint8_t {
  Disabled = 0,
  Tier0ZeroCostNgram = 1,
  Tier1FastMtpEagle = 2,
  Tier2DirectAutoregressive = 3,
};

inline const char* sota_spec_cascade_tier_name(SotaSpecCascadeTier t) noexcept {
  switch (t) {
    case SotaSpecCascadeTier::Disabled:
      return "Disabled";
    case SotaSpecCascadeTier::Tier0ZeroCostNgram:
      return "Tier0ZeroCostNgram";
    case SotaSpecCascadeTier::Tier1FastMtpEagle:
      return "Tier1FastMtpEagle";
    case SotaSpecCascadeTier::Tier2DirectAutoregressive:
      return "Tier2DirectAutoregressive";
  }
  return "Disabled";
}

struct SotaSpeculativeRequest {
  double token_entropy_nats = 1.0;
  double recent_acceptance_rate = 0.65;
  bool grammar_constrained = false;
  bool has_eagle3_draft_head = false;
  bool has_lookahead_ngram_hit = false;
  std::uint32_t max_draft_depth = 8u;
  std::uint32_t max_tree_width = 16u;
  // Wave 5-6: Speculative Cascade Router, CoW KV Rollback, Parallel Tree Verify
  double cascade_expected_speedup = 1.25;
  std::uint32_t verify_tree_nodes = 0u;
};

struct SotaSpeculativeDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  SotaSpecStrategy strategy = SotaSpecStrategy::BaselineNone;
  std::uint32_t target_draft_depth = 0u;
  std::uint32_t target_tree_width = 0u;
  bool enable_jump_forward = false;
  bool enable_bitmask_pruning = false;
  // Wave 5-6 speculative routing
  bool use_spec_cascade_router = false;
  SotaSpecCascadeTier cascade_tier = SotaSpecCascadeTier::Disabled;
  bool use_spec_kv_cow_rollback = false;
  bool use_parallel_tree_verify = false;
  std::uint32_t parallel_verify_wave_lanes = 0u;
};

// ============================================================================
// Stage 5: Heterogeneous Dispatch Stage (ZeroBubble + Thermal + Split-KV + Shadow)
// ============================================================================

struct SotaHeteroDispatchRequest {
  std::uint64_t total_work_units = 0ULL;
  std::uint32_t kv_seq_len = 0u;
  std::uint32_t num_kv_heads = 8u;
  double rx7800xt_temp_c = 65.0;
  double rtx3060_temp_c = 60.0;
  double rx7800xt_thermal_limit_c = 88.0;
  double rtx3060_thermal_limit_c = 83.0;
  double rx7800xt_bw_gbs = 624.0;
  double rtx3060_bw_gbs = 360.0;
  double zen5_bw_gbs = 75.0;
};

struct SotaHeteroDispatchDecision {
  bool hook_applied = false;
  bool invariants_ok = true;
  bool thermal_throttle_active = false;
  bool overlap_host_device_launch = false;
  double rx7800xt_thermal_scale = 1.0;
  double rtx3060_thermal_scale = 1.0;
  std::uint64_t rx7800xt_work_units = 0ULL;
  std::uint64_t rtx3060_work_units = 0ULL;
  std::uint64_t zen5_work_units = 0ULL;
  std::uint32_t split_kv_partitions_rx7800xt = 1u;
  std::uint32_t split_kv_partitions_rtx3060 = 0u;
  // Wave 6: Zen5-MALL-ShadowCache clean-mirror DDR5 offload
  bool use_zen5_mall_shadow_cache = false;
};

// ============================================================================
// Wave 5-6 Cross-Module Conflict Resolution & Arbitration Report
// ============================================================================

struct SotaWave56ArbitrationRequest {
  bool is_gdn_linear_layer = false;
  bool request_fp8_dequant = false;
  bool request_fp8_kv = false;
  bool request_ssd_spill = false;
  std::uint64_t mall_cap_override_bytes = kSotaSafeMallPinCapBytes;
  std::uint64_t moe_mall_requested_bytes = 0ULL;
  std::uint64_t ple_mall_requested_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_requested_bytes = 0ULL;
};

struct SotaWave56ConflictReport {
  bool invariants_ok = true;
  bool zero_ssd_pass_enforced = true;
  // GDN Linear-Only bypasses
  bool snapkv_bypassed_gdn = false;
  bool cascade_prefix_bypassed_gdn = false;
  bool adaptive_softcap_kv_bypassed_gdn = false;
  // Strict FP8 rejections
  bool fp8_rejected_incoherence_dequant = false;
  bool fp8_rejected_adaptive_softcap_kv = false;
  // RDNA 3 52 MiB MALL budget arbitration
  bool mall_budget_arbitrated = false;
  std::uint64_t effective_mall_cap_bytes = 0ULL;
  std::uint64_t moe_mall_allocated_bytes = 0ULL;
  std::uint64_t ple_mall_allocated_bytes = 0ULL;
  std::uint64_t zen5_shadow_mall_allocated_bytes = 0ULL;
  std::uint64_t total_mall_allocated_bytes = 0ULL;
};

// ============================================================================
// Unified SOTA Runtime Orchestrator & Zero-Overhead Hook Facade
// ============================================================================

class SotaRuntimeOrchestrator {
 public:
  explicit SotaRuntimeOrchestrator(
      const SotaHardwareProfile& hw = SotaHardwareProfile::rx7800xt_single_gpu()) noexcept
      : hw_(hw) {
    refresh_from_env();
  }

  // Re-reads STRATA_SOTA_AUTOPILOT and all module STRATA_* env flags dynamically.
  // Call at startup or between requests; hot-loop checks `any_hook_active()`.
  void refresh_from_env() noexcept {
    flags_ = SotaOrchestratorFlags::from_env();
    any_active_ = flags_.any_active();
  }

  // Zero-Overhead Fast-Path: single-branch check for engine hot loops.
  // When all flags are OFF (default), returns false with zero env syscalls.
  bool any_hook_active() const noexcept {
    return any_active_;
  }

  const SotaOrchestratorFlags& flags() const noexcept {
    return flags_;
  }

  const SotaHardwareProfile& hardware() const noexcept {
    return hw_;
  }

  void set_hardware(const SotaHardwareProfile& hw) noexcept {
    hw_ = hw;
  }

  // Strictly verifies hard runtime invariants dynamically against current env
  // and optional request flags.
  SotaHardInvariantReport verify_hard_invariants(
      bool request_ssd_spill = false,
      bool request_gdn_quant_or_evict = false) const {
    SotaHardInvariantReport rep;
    rep.kv_fp8_zero_ok =
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    rep.hc_q8_zero_ok =
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaHcQ8Guard);
    rep.zero_ssd_pass_ok =
        !request_ssd_spill &&
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaAllowSsdKvSpill) &&
        sota_orch_detail::is_strictly_one_or_unset(kEnvSotaZeroSsdPass);
    rep.gdn_linear_only_ok =
        !request_gdn_quant_or_evict &&
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaGdnQuantUnsafe) &&
        sota_orch_detail::is_strictly_one_or_unset(kEnvSotaGdnLinearOnly);

    if (!rep.kv_fp8_zero_ok) {
      rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::KvFp8Forbidden);
    }
    if (!rep.hc_q8_zero_ok) {
      rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::HcQ8Forbidden);
    }
    if (!rep.zero_ssd_pass_ok) {
      rep.violation_mask |= static_cast<std::uint32_t>(SotaInvariantBit::SsdSpillForbidden);
    }
    if (!rep.gdn_linear_only_ok) {
      rep.violation_mask |=
          static_cast<std::uint32_t>(SotaInvariantBit::GdnLinearOnlyViolated);
    }

    rep.ok = (rep.violation_mask == 0u);
    if (rep.ok) {
      rep.diagnostic_summary =
          "PASS(KV_FP8=0, HC_Q8=0, 0-SSD_PASS, GDN_LINEAR_ONLY)";
    } else {
      std::ostringstream oss;
      oss << "FAIL(";
      bool first = true;
      auto append = [&](const char* msg) {
        if (!first) {
          oss << ", ";
        }
        oss << msg;
        first = false;
      };
      if (!rep.kv_fp8_zero_ok) {
        append("STRATA_KV_FP8!=0");
      }
      if (!rep.hc_q8_zero_ok) {
        append("STRATA_HC_Q8!=0");
      }
      if (!rep.zero_ssd_pass_ok) {
        append("0-SSD_PASS_VIOLATED");
      }
      if (!rep.gdn_linear_only_ok) {
        append("GDN_LINEAR_ONLY_VIOLATED");
      }
      oss << ")";
      rep.diagnostic_summary = oss.str();
    }
    return rep;
  }

  // --------------------------------------------------------------------------
  // Wave 5-6 Unified Conflict Resolver (GDN Bypass + MALL 52 MiB + FP8 Reject)
  // --------------------------------------------------------------------------
  SotaWave56ConflictReport resolve_wave56_conflicts(
      const SotaWave56ArbitrationRequest& req) const noexcept {
    SotaWave56ConflictReport rep;
    const bool env_fp8_ok =
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    const bool env_inv_ok = fast_env_invariants_ok(req.request_ssd_spill, false);

    rep.zero_ssd_pass_enforced =
        !req.request_ssd_spill &&
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaAllowSsdKvSpill) &&
        sota_orch_detail::is_strictly_one_or_unset(kEnvSotaZeroSsdPass);

    // 1. Strict FP8 rejection across incoherence_dequant & adaptive_softcap_kv
    rep.fp8_rejected_incoherence_dequant =
        (req.request_fp8_dequant || !env_fp8_ok) &&
        (flags_.incoherence_dequant || req.request_fp8_dequant);
    rep.fp8_rejected_adaptive_softcap_kv =
        (req.request_fp8_kv || !env_fp8_ok) &&
        (flags_.adaptive_softcap_kv || req.request_fp8_kv);

    if (!env_inv_ok || req.request_fp8_dequant || req.request_fp8_kv) {
      rep.invariants_ok = false;
      return rep;
    }

    // 2. GDN Linear-Only bypass for snapkv_heavy_hitter, cascade_prefix_attn,
    //    and adaptive_softcap_kv
    if (req.is_gdn_linear_layer) {
      rep.snapkv_bypassed_gdn = flags_.snapkv_heavy_hitter;
      rep.cascade_prefix_bypassed_gdn = flags_.cascade_prefix_attn;
      rep.adaptive_softcap_kv_bypassed_gdn = flags_.adaptive_softcap_kv;
    }

    // 3. RDNA 3 52 MiB MALL budget sharing across MallPin-MoE, PLE-MALL-Prefetch,
    //    and Zen5-MALL-ShadowCache
    const std::uint64_t effective_cap = std::min<std::uint64_t>(
        req.mall_cap_override_bytes,
        std::min<std::uint64_t>(hw_.rx7800xt_mall_pin_cap_bytes,
                                kSotaSafeMallPinCapBytes));
    const std::uint64_t moe_want =
        (flags_.mallpin_spec_moe || flags_.infinity_cache_tiler)
            ? req.moe_mall_requested_bytes
            : 0ULL;
    const std::uint64_t ple_want =
        flags_.ple_mall_prefetch ? req.ple_mall_requested_bytes : 0ULL;
    const std::uint64_t shadow_want =
        flags_.zen5_mall_shadow_cache ? req.zen5_shadow_mall_requested_bytes : 0ULL;

    const auto alloc = sota_orch_detail::arbitrate_mall_budget(
        effective_cap, moe_want, ple_want, shadow_want);
    rep.effective_mall_cap_bytes = alloc.effective_cap_bytes;
    rep.moe_mall_allocated_bytes = alloc.moe_budget_bytes;
    rep.ple_mall_allocated_bytes = alloc.ple_allocated_bytes;
    rep.zen5_shadow_mall_allocated_bytes = alloc.zen5_shadow_allocated_bytes;
    rep.total_mall_allocated_bytes =
        alloc.moe_budget_bytes + alloc.ple_allocated_bytes +
        alloc.zen5_shadow_allocated_bytes;
    rep.mall_budget_arbitrated = alloc.arbitrated;
    return rep;
  }

  // --------------------------------------------------------------------------
  // Hook 1: Prefill Stage (Chunked Prefill + Radix + CacheBlend + Cascade Prefix)
  // --------------------------------------------------------------------------
  SotaPrefillStageDecision plan_prefill_stage(
      const SotaPrefillStageRequest& req) const noexcept {
    SotaPrefillStageDecision out;
    out.effective_prefill_tokens = req.prompt_tokens;
    out.chunk_size_tokens = req.prompt_tokens;
    out.scheduled_chunks = (req.prompt_tokens > 0u) ? 1u : 0u;

    if (!any_active_ || !flags_.any_prefill_active()) {
      return out;
    }
    if (!fast_env_invariants_ok(false, false)) {
      out.invariants_ok = false;
      return out;
    }

    std::uint32_t remaining = req.prompt_tokens;

    // 1. Radix Prefix Cache reuse
    if (flags_.radix_prefix_cache && req.radix_prefix_matched_tokens > 0u) {
      out.reused_prefix_tokens =
          std::min<std::uint32_t>(remaining, req.radix_prefix_matched_tokens);
      remaining -= out.reused_prefix_tokens;
      out.use_radix_prefix_reuse = (out.reused_prefix_tokens > 0u);
    }

    // 2. CacheBlend RAG selective HKVD recompute
    if (flags_.cacheblend_rag && req.rag_chunk_count > 1u &&
        req.rag_reusable_tokens > 0u && remaining > 0u) {
      const std::uint32_t rag_cover =
          std::min<std::uint32_t>(remaining, req.rag_reusable_tokens);
      const double ratio = sota_orch_detail::clamp_finite(
          req.rag_hkvd_recompute_ratio, 0.0, 1.0, 0.15);
      const std::uint32_t recompute = static_cast<std::uint32_t>(
          std::ceil(static_cast<double>(rag_cover) * ratio));
      const std::uint32_t saved =
          (rag_cover > recompute) ? (rag_cover - recompute) : 0u;
      remaining -= saved;
      out.rag_recomputed_tokens = recompute;
      out.use_cacheblend_rag_fusion = (saved > 0u);
    }

    // 3. Wave 6: Cascade Shared-Prefix Attention (strict GDN Linear-Only bypass)
    if (flags_.cascade_prefix_attn) {
      if (req.is_gdn_linear_layer) {
        out.cascade_prefix_bypassed_gdn = true;
        out.use_cascade_prefix_attn = false;
      } else if (req.cascade_shared_prefix_tokens > 0u &&
                 req.cascade_batch_cohort_size > 1u && remaining > 0u) {
        out.cascade_shared_prefix_tokens =
            std::min<std::uint32_t>(remaining, req.cascade_shared_prefix_tokens);
        out.use_cascade_prefix_attn = (out.cascade_shared_prefix_tokens > 0u);
      }
    }

    out.effective_prefill_tokens = remaining;

    // 4. Chunked Prefill + Sarathi-style decode interleaving
    const std::uint32_t budget =
        (req.max_chunk_budget_tokens == 0u) ? 512u : req.max_chunk_budget_tokens;
    if (flags_.chunked_prefill_sched && remaining > budget) {
      out.use_chunked_prefill = true;
      out.chunk_size_tokens = budget;
      out.scheduled_chunks = 1u + (remaining - 1u) / budget;
      out.interleave_decode_slices = (req.active_decode_requests > 0u);
    } else {
      out.chunk_size_tokens = remaining;
      out.scheduled_chunks = (remaining > 0u) ? 1u : 0u;
      out.interleave_decode_slices = false;
    }

    out.hook_applied = out.use_radix_prefix_reuse ||
                       out.use_cacheblend_rag_fusion ||
                       out.use_cascade_prefix_attn ||
                       out.use_chunked_prefill;
    return out;
  }

  // --------------------------------------------------------------------------
  // Hook 2: KV Residency Stage (Duo-Turbo-Quest + GDN-Hybrid + Wave 5-6 KV/Attn)
  // --------------------------------------------------------------------------
  SotaKvResidencyDecision plan_kv_residency_stage(
      const SotaKvResidencyRequest& req) const noexcept {
    SotaKvResidencyDecision out;
    out.zero_ssd_pass_enforced = true;
    out.gdn_linear_only_enforced = true;
    out.ssd_spill_bytes = 0ULL;

    const bool env_fp8_ok =
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    if (req.request_fp8_kv || !env_fp8_ok) {
      out.invariants_ok = false;
      out.fp8_kv_rejected = true;
      return out;
    }

    if (!fast_env_invariants_ok(req.request_ssd_spill,
                                req.request_gdn_quant_or_evict)) {
      out.invariants_ok = false;
      out.zero_ssd_pass_enforced =
          !req.request_ssd_spill &&
          sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaAllowSsdKvSpill) &&
          sota_orch_detail::is_strictly_one_or_unset(kEnvSotaZeroSsdPass);
      out.gdn_linear_only_enforced =
          !req.request_gdn_quant_or_evict &&
          sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaGdnQuantUnsafe) &&
          sota_orch_detail::is_strictly_one_or_unset(kEnvSotaGdnLinearOnly);
      return out;
    }

    if (!any_active_ || !flags_.any_kv_residency_active()) {
      return out;
    }

    // Wave 5-6 GDN Linear-Only bypass for SnapKV Heavy-Hitter & Adaptive-Softcap-KV
    const bool pure_gdn_layer =
        req.is_gdn_linear_layer ||
        (req.num_gdn_linear_layers > 0u && req.num_attention_layers == 0u);
    if (pure_gdn_layer || req.num_gdn_linear_layers > 0u) {
      out.snapkv_bypassed_gdn = flags_.snapkv_heavy_hitter;
      out.adaptive_softcap_kv_bypassed_gdn = flags_.adaptive_softcap_kv;
    }

    // Softmax-attention-only Wave 5-6 modules (never applied on pure GDN layers)
    if (!pure_gdn_layer && req.num_attention_layers > 0u) {
      if (flags_.sink_softcap_attn &&
          ((std::isfinite(req.attn_logit_softcap) && req.attn_logit_softcap > 0.0f &&
            std::fpclassify(req.attn_logit_softcap) != FP_SUBNORMAL) ||
           req.use_virtual_attn_sink)) {
        out.use_sink_softcap_attn = true;
      }
      if (flags_.adaptive_softcap_kv) {
        out.use_adaptive_softcap_kv = true;
      }
      if (flags_.snapkv_heavy_hitter && req.context_tokens > 0ULL) {
        out.use_snapkv_heavy_hitter = true;
        out.snapkv_retained_tokens =
            (req.snapkv_target_budget_tokens > 0ULL)
                ? std::min<std::uint64_t>(req.context_tokens,
                                          req.snapkv_target_budget_tokens)
                : req.context_tokens;
      }
    }

    // GDN Linear-Only recurrent state: O(1) w.r.t. context length, strictly FP32
    // unquantized and pinned in RX 7800 XT VRAM (never evicted or compressed).
    if (req.num_gdn_linear_layers > 0u) {
      const std::uint64_t state_per_head =
          sota_orch_detail::sat_mul_u64(
              sota_orch_detail::sat_mul_u64(req.head_dim, req.head_dim), 4ULL);
      const std::uint64_t state_per_layer =
          sota_orch_detail::sat_mul_u64(state_per_head, req.kv_heads);
      out.gdn_recurrent_state_bytes = sota_orch_detail::sat_mul_u64(
          state_per_layer, req.num_gdn_linear_layers);
    }

    const std::uint64_t primary_cap = std::min<std::uint64_t>(
        req.rx7800xt_available_kv_bytes, hw_.rx7800xt_safe_vram_bytes);
    const std::uint64_t primary_kv_room =
        (primary_cap > out.gdn_recurrent_state_bytes)
            ? (primary_cap - out.gdn_recurrent_state_bytes)
            : 0ULL;

    // Attention KV footprint estimate under Duo-Turbo-Quest (Q8_0 hot retrieval
    // heads + ~3.5-bit TurboQuant warm/cold streaming/long-range heads).
    const double ret_ratio = sota_orch_detail::clamp_finite(
        req.retrieval_head_ratio, 0.05, 1.0, 0.25);
    // K + V per token per head: ~2 * head_dim bytes at Q8_0 (1 B/elem) vs ~0.5 B/elem Turbo3.
    const std::uint64_t q8_bytes_per_tok_head =
        sota_orch_detail::sat_mul_u64(2ULL, req.head_dim);
    const std::uint64_t turbo3_bytes_per_tok_head =
        std::max<std::uint64_t>(16ULL, (q8_bytes_per_tok_head * 7ULL) / 16ULL);

    const std::uint64_t effective_kv_tokens =
        (out.use_snapkv_heavy_hitter && req.snapkv_target_budget_tokens > 0ULL)
            ? out.snapkv_retained_tokens
            : req.context_tokens;

    const std::uint64_t tok_heads_layers = sota_orch_detail::sat_mul_u64(
        sota_orch_detail::sat_mul_u64(effective_kv_tokens, req.kv_heads),
        pure_gdn_layer ? 0u : req.num_attention_layers);

    const double ret_units_d =
        std::ceil(static_cast<double>(tok_heads_layers) * ret_ratio);
    const std::uint64_t retrieval_units =
        (!std::isfinite(ret_units_d) ||
         ret_units_d >= static_cast<double>(tok_heads_layers))
            ? tok_heads_layers
            : static_cast<std::uint64_t>(std::max(0.0, ret_units_d));
    const std::uint64_t streaming_units =
        (tok_heads_layers > retrieval_units)
            ? (tok_heads_layers - retrieval_units)
            : 0ULL;

    const std::uint64_t hot_need =
        sota_orch_detail::sat_mul_u64(retrieval_units, q8_bytes_per_tok_head);
    const std::uint64_t warm_cold_need =
        sota_orch_detail::sat_mul_u64(streaming_units, turbo3_bytes_per_tok_head);
    const std::uint64_t total_kv_need =
        sota_orch_detail::sat_add_u64(hot_need, warm_cold_need);

    // Tier 0/1: RX 7800 XT primary VRAM
    out.rx7800xt_hot_kv_bytes = std::min<std::uint64_t>(total_kv_need, primary_kv_room);
    std::uint64_t overflow = total_kv_need - out.rx7800xt_hot_kv_bytes;

    // Tier 2: Optional RTX 3060 (sm_86) secondary VRAM when dual-GPU present
    if (overflow > 0ULL && hw_.has_rtx3060 && hw_.rtx3060_safe_vram_bytes > 0ULL) {
      const std::uint64_t secondary_cap = std::min<std::uint64_t>(
          req.rtx3060_available_kv_bytes, hw_.rtx3060_safe_vram_bytes);
      out.rtx3060_warm_kv_bytes = std::min<std::uint64_t>(overflow, secondary_cap);
      overflow -= out.rtx3060_warm_kv_bytes;
      out.use_dual_gpu_kv_tier = (out.rtx3060_warm_kv_bytes > 0ULL);
    }

    // Tier 3: Pinned DDR5 host RAM (0-SSD PASS: never spills to SSD)
    if (overflow > 0ULL) {
      const std::uint64_t ddr5_cap = std::min<std::uint64_t>(
          req.pinned_ddr5_available_bytes, hw_.pinned_ddr5_bytes);
      out.pinned_ddr5_cold_kv_bytes = std::min<std::uint64_t>(overflow, ddr5_cap);
      overflow -= out.pinned_ddr5_cold_kv_bytes;
      out.use_pinned_ddr5_tier = (out.pinned_ddr5_cold_kv_bytes > 0ULL);
    }

    out.ssd_spill_bytes = 0ULL;
    out.fits_without_ssd = (overflow == 0ULL);
    out.use_duo_turbo_quest =
        flags_.duo_turbo_quest || flags_.duo_attention || flags_.turboquant_kv ||
        flags_.shadowkv_quest;

    std::uint32_t tiers = 1u;
    if (out.use_dual_gpu_kv_tier) {
      ++tiers;
    }
    if (out.use_pinned_ddr5_tier) {
      ++tiers;
    }
    out.active_tier_count = tiers;
    out.hook_applied = true;
    return out;
  }

  // --------------------------------------------------------------------------
  // Hook 3: MoE Verify Stage (MallPin 52 MiB + PLE + Zen5 Shadow + Incoherence)
  // --------------------------------------------------------------------------
  SotaMoeVerifyDecision plan_moe_verify_stage(
      const SotaMoeVerifyRequest& req) const noexcept {
    SotaMoeVerifyDecision out;
    const bool env_fp8_ok =
        sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard);
    if (req.request_fp8_dequant || !env_fp8_ok) {
      out.invariants_ok = false;
      out.fp8_dequant_rejected = true;
      return out;
    }
    if (!any_active_ || !flags_.any_moe_verify_active()) {
      return out;
    }
    if (!fast_env_invariants_ok(false, false)) {
      out.invariants_ok = false;
      return out;
    }

    // 1. Unified RDNA 3 52 MiB MALL Budget Sharing across MallPin-MoE,
    //    PLE-MALL-Prefetch, and Zen5-MALL-ShadowCache
    const std::uint64_t mall_cap = std::min<std::uint64_t>(
        req.mall_pin_budget_bytes,
        std::min<std::uint64_t>(hw_.rx7800xt_mall_pin_cap_bytes,
                                kSotaSafeMallPinCapBytes));

    const bool moe_mall_on = flags_.mallpin_spec_moe || flags_.infinity_cache_tiler;
    const std::uint64_t moe_want =
        (moe_mall_on && req.expert_weight_bytes > 0ULL)
            ? sota_orch_detail::sat_mul_u64(req.unique_experts_touched,
                                            req.expert_weight_bytes)
            : 0ULL;
    const std::uint64_t ple_want =
        flags_.ple_mall_prefetch ? req.ple_mall_requested_bytes : 0ULL;
    const std::uint64_t shadow_want =
        flags_.zen5_mall_shadow_cache ? req.zen5_shadow_mall_requested_bytes : 0ULL;

    const auto mall_alloc = sota_orch_detail::arbitrate_mall_budget(
        mall_cap, moe_want, ple_want, shadow_want);

    out.ple_mall_allocated_bytes = mall_alloc.ple_allocated_bytes;
    out.use_ple_mall_prefetch = (out.ple_mall_allocated_bytes > 0ULL);
    out.zen5_shadow_mall_allocated_bytes = mall_alloc.zen5_shadow_allocated_bytes;
    out.use_zen5_mall_shadow_cache = (out.zen5_shadow_mall_allocated_bytes > 0ULL);
    out.mall_budget_arbitrated = mall_alloc.arbitrated;

    if (moe_mall_on && req.expert_weight_bytes > 0ULL &&
        mall_alloc.moe_budget_bytes >= req.expert_weight_bytes) {
      const std::uint64_t max_pin_experts =
          mall_alloc.moe_budget_bytes / req.expert_weight_bytes;
      const std::uint32_t pinned = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          max_pin_experts, static_cast<std::uint64_t>(req.unique_experts_touched)));
      out.mall_pinned_expert_count = pinned;
      out.mall_pinned_bytes =
          sota_orch_detail::sat_mul_u64(pinned, req.expert_weight_bytes);
      out.use_mallpin_moe = (pinned > 0u);
    }

    out.total_mall_allocated_bytes =
        out.mall_pinned_bytes + out.ple_mall_allocated_bytes +
        out.zen5_shadow_mall_allocated_bytes;

    // 2. Wave 5: Hadamard Incoherence 2/3/4-bit Block Dequantization (FP8 rejected above)
    if (flags_.incoherence_dequant &&
        req.incoherence_weight_bits >= 2u && req.incoherence_weight_bits <= 4u) {
      out.use_incoherence_dequant = true;
    }

    // 3. RDNA3 WMMA row-count dispatch (gfx1101 Wave32 WMMA when M >= 16)
    if (flags_.rdna3_wmma_planner && req.fp16_or_bf16_weights &&
        req.verify_token_rows >= kSotaRdna3WmmaRowThreshold) {
      out.wmma_mode = SotaWmmaDispatchMode::Rdna3WmmaWave32;
    } else {
      out.wmma_mode = SotaWmmaDispatchMode::ScalarValu;
    }

    // 4. Cold-expert spill (RTX 3060 first if present, then Zen5 overlap cap)
    std::uint32_t remaining_cold = req.cold_cpu_experts;
    if (remaining_cold > 0u && hw_.has_rtx3060 && req.expert_weight_bytes > 0ULL) {
      const std::uint64_t max_spill =
          req.rtx3060_spill_budget_bytes / req.expert_weight_bytes;
      out.rtx3060_spilled_experts = static_cast<std::uint32_t>(
          std::min<std::uint64_t>(max_spill, static_cast<std::uint64_t>(remaining_cold)));
      remaining_cold -= out.rtx3060_spilled_experts;
      out.use_rtx3060_cold_spill = (out.rtx3060_spilled_experts > 0u);
    }

    if (remaining_cold > 0u) {
      const std::uint32_t core_cap =
          (hw_.zen5_physical_cores == 0u) ? 1u : hw_.zen5_physical_cores;
      out.zen5_overlap_expert_cap = std::min<std::uint32_t>(remaining_cold, core_cap);
      out.zen5_threads_assigned = out.zen5_overlap_expert_cap;
    }

    out.hook_applied = true;
    return out;
  }

  // --------------------------------------------------------------------------
  // Hook 4: Speculative Stage (Entropy + Grammar/EAGLE-3/Lookahead + Wave 5-6)
  // --------------------------------------------------------------------------
  SotaSpeculativeDecision plan_speculative_stage(
      const SotaSpeculativeRequest& req) const noexcept {
    SotaSpeculativeDecision out;
    if (!any_active_ || !flags_.any_speculative_active()) {
      return out;
    }
    if (!fast_env_invariants_ok(false, false)) {
      out.invariants_ok = false;
      return out;
    }

    const double entropy =
        sota_orch_detail::clamp_finite(req.token_entropy_nats, 0.0, 12.0, 1.0);
    const double accept =
        sota_orch_detail::clamp_finite(req.recent_acceptance_rate, 0.0, 1.0, 0.5);
    const std::uint32_t max_depth = std::max<std::uint32_t>(1u, req.max_draft_depth);
    const std::uint32_t max_width = std::max<std::uint32_t>(1u, req.max_tree_width);

    // Entropy-adaptive depth calculation
    double depth_scale = 0.5;
    if (entropy <= 0.5 && accept >= 0.70) {
      depth_scale = 1.0;
    } else if (entropy > 2.5 || accept < 0.20) {
      depth_scale = 0.25;
    } else {
      const double ent_factor = std::clamp(1.0 - (entropy - 0.5) / 2.5, 0.25, 1.0);
      depth_scale = std::clamp(0.5 * ent_factor + 0.5 * accept, 0.25, 1.0);
    }
    const std::int64_t raw_depth =
        std::llround(static_cast<double>(max_depth) * depth_scale);
    const std::uint32_t depth = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
        raw_depth, 1LL, static_cast<std::int64_t>(max_depth)));

    // Strategy selection (Waves 1-4 priority preserved)
    if (req.grammar_constrained &&
        (flags_.grammar_spec_tree || flags_.xgrammar_bitmask)) {
      out.strategy = SotaSpecStrategy::GrammarGuidedSpecTree;
      out.target_draft_depth = depth;
      out.target_tree_width = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          static_cast<std::uint64_t>(max_width),
          static_cast<std::uint64_t>(depth) * 2ULL));
      out.enable_jump_forward = true;
      out.enable_bitmask_pruning = true;
      out.hook_applied = true;
    } else if (req.has_eagle3_draft_head && flags_.eagle3_dynamic_tree) {
      out.strategy = SotaSpecStrategy::Eagle3DynamicTree;
      out.target_draft_depth = depth;
      const std::uint32_t min_width = std::min<std::uint32_t>(2u, max_width);
      const std::int64_t raw_width =
          std::llround(static_cast<double>(max_width) * std::max(0.25, accept));
      const std::uint32_t width = static_cast<std::uint32_t>(std::clamp<std::int64_t>(
          raw_width, static_cast<std::int64_t>(min_width),
          static_cast<std::int64_t>(max_width)));
      out.target_tree_width = width;
      out.hook_applied = true;
    } else if (req.has_lookahead_ngram_hit && flags_.lookahead_decoding) {
      out.strategy = SotaSpecStrategy::LookaheadNgram;
      out.target_draft_depth = depth;
      out.target_tree_width = std::min<std::uint32_t>(max_width, 4u);
      out.hook_applied = true;
    } else if (flags_.entropy_adaptive_spec) {
      out.strategy = SotaSpecStrategy::EntropyAdaptiveLinear;
      out.target_draft_depth = depth;
      out.target_tree_width = 1u;
      out.hook_applied = true;
    }

    // Wave 5: 3-Tier Speculative Cascade Router (Tier 0 -> Tier 1 -> Tier 2)
    if (flags_.spec_cascade_router) {
      out.use_spec_cascade_router = true;
      const double speedup = sota_orch_detail::clamp_finite(
          req.cascade_expected_speedup, 0.0, 16.0, 1.25);
      if (req.has_lookahead_ngram_hit) {
        out.cascade_tier = SotaSpecCascadeTier::Tier0ZeroCostNgram;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = depth;
          out.target_tree_width = std::min<std::uint32_t>(max_width, 4u);
        }
      } else if (!req.grammar_constrained && speedup < 1.05) {
        out.cascade_tier = SotaSpecCascadeTier::Tier2DirectAutoregressive;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = 0u;
          out.target_tree_width = 1u;
        }
      } else if (req.has_eagle3_draft_head ||
                 out.strategy != SotaSpecStrategy::BaselineNone) {
        out.cascade_tier = SotaSpecCascadeTier::Tier1FastMtpEagle;
        if (out.strategy == SotaSpecStrategy::BaselineNone) {
          out.target_draft_depth = depth;
          out.target_tree_width = std::min<std::uint32_t>(max_width, 2u);
        }
      } else {
        out.cascade_tier = SotaSpecCascadeTier::Tier2DirectAutoregressive;
      }
      out.hook_applied = true;
    }

    // Wave 5: Zero-Copy CoW Speculative KV Rollback (0-SSD PASS)
    if (flags_.spec_kv_cow_rollback &&
        (out.target_draft_depth > 0u || req.verify_tree_nodes > 0u)) {
      out.use_spec_kv_cow_rollback = true;
      out.hook_applied = true;
    }

    // Wave 6: Wave32/Warp32 Bitmask Parallel Tree Verification (<= 64 nodes)
    if (flags_.parallel_tree_verify &&
        ((out.target_tree_width > 1u && req.verify_tree_nodes == 0u) ||
         (req.verify_tree_nodes > 1u &&
          req.verify_tree_nodes <= kSotaParallelTreeVerifyMaxNodes))) {
      out.use_parallel_tree_verify = true;
      out.parallel_verify_wave_lanes = kSotaWave32LaneCount;
      out.hook_applied = true;
    }

    return out;
  }

  // --------------------------------------------------------------------------
  // Hook 5: Hetero Dispatch Stage (ZeroBubble + Thermal-Sustain + Split-KV)
  // --------------------------------------------------------------------------
  SotaHeteroDispatchDecision plan_hetero_dispatch_stage(
      const SotaHeteroDispatchRequest& req) const noexcept {
    SotaHeteroDispatchDecision out;
    out.rx7800xt_work_units = req.total_work_units;
    out.split_kv_partitions_rx7800xt = 1u;
    out.split_kv_partitions_rtx3060 = 0u;

    if (!any_active_ || !flags_.any_hetero_dispatch_active()) {
      return out;
    }
    if (!fast_env_invariants_ok(false, false)) {
      out.invariants_ok = false;
      return out;
    }

    // 1. Thermal-Sustain governor
    if (flags_.thermal_sustain_gov) {
      out.rx7800xt_thermal_scale = sota_orch_detail::compute_thermal_scale(
          req.rx7800xt_temp_c, req.rx7800xt_thermal_limit_c);
      if (hw_.has_rtx3060) {
        out.rtx3060_thermal_scale = sota_orch_detail::compute_thermal_scale(
            req.rtx3060_temp_c, req.rtx3060_thermal_limit_c);
      }
      out.thermal_throttle_active =
          (out.rx7800xt_thermal_scale < 0.999) ||
          (hw_.has_rtx3060 && out.rtx3060_thermal_scale < 0.999);
    }

    // 2. Hetero-ZeroBubble minimax bandwidth-weighted partition
    if (flags_.hetero_zerobubble && req.total_work_units > 0ULL) {
      const double rx_bw =
          std::max(1.0, sota_orch_detail::clamp_finite(req.rx7800xt_bw_gbs, 1.0, 4096.0, 624.0)) *
          out.rx7800xt_thermal_scale;
      const double nv_bw =
          hw_.has_rtx3060
              ? (std::max(1.0, sota_orch_detail::clamp_finite(req.rtx3060_bw_gbs, 1.0, 4096.0, 360.0)) *
                 out.rtx3060_thermal_scale)
              : 0.0;
      // Only spill to Zen 5 when total work is large enough to amortize PCIe/host sync.
      const double cpu_bw =
          (req.total_work_units >= 16ULL)
              ? std::max(1.0, sota_orch_detail::clamp_finite(req.zen5_bw_gbs, 1.0, 512.0, 75.0))
              : 0.0;
      const double total_bw = rx_bw + nv_bw + cpu_bw;

      auto scale_work_u64 = [](std::uint64_t total, double frac) noexcept -> std::uint64_t {
        if (total == 0ULL || !std::isfinite(frac) || frac <= 0.0) {
          return 0ULL;
        }
        if (frac >= 1.0) {
          return total;
        }
        const double scaled = std::floor(static_cast<double>(total) * frac);
        if (!std::isfinite(scaled) || scaled <= 0.0) {
          return 0ULL;
        }
        if (scaled >= static_cast<double>(total)) {
          return total;
        }
        return static_cast<std::uint64_t>(scaled);
      };
      const std::uint64_t nv_units =
          (nv_bw > 0.0) ? scale_work_u64(req.total_work_units, nv_bw / total_bw) : 0ULL;
      const std::uint64_t rem_after_nv = req.total_work_units - nv_units;
      const std::uint64_t cpu_units =
          (cpu_bw > 0.0)
              ? std::min<std::uint64_t>(rem_after_nv,
                                        scale_work_u64(req.total_work_units, cpu_bw / total_bw))
              : 0ULL;
      out.rtx3060_work_units = nv_units;
      out.zen5_work_units = cpu_units;
      out.rx7800xt_work_units = rem_after_nv - cpu_units;
    }

    // 3. FlashDecoding / FlashInfer Split-KV partition decision
    if (flags_.flash_splitkv_planner) {
      out.split_kv_partitions_rx7800xt = sota_orch_detail::compute_splitkv_partitions(
          req.kv_seq_len, req.num_kv_heads, hw_.rx7800xt_cu_count);
      if (hw_.has_rtx3060) {
        out.split_kv_partitions_rtx3060 = sota_orch_detail::compute_splitkv_partitions(
            req.kv_seq_len, req.num_kv_heads, hw_.rtx3060_sm_count);
      }
    }

    out.overlap_host_device_launch = flags_.overlap_scheduler;
    out.use_zen5_mall_shadow_cache = flags_.zen5_mall_shadow_cache;
    out.hook_applied = true;
    return out;
  }

  // --------------------------------------------------------------------------
  // Hook 6: Concise Runtime Telemetry Summary for Startup / Runtime Logging
  // --------------------------------------------------------------------------
  std::string format_runtime_telemetry_summary() const {
    const SotaHardInvariantReport inv = verify_hard_invariants();
    std::ostringstream oss;
    oss << "[SOTA-Orch] autopilot=" << (flags_.autopilot ? "ON" : "OFF")
        << " active=" << (any_active_ ? "YES" : "NO")
        << " modules=" << flags_.enabled_module_count() << "/"
        << SotaOrchestratorFlags::kTrackedModules
        << " wave56=" << flags_.enabled_wave56_module_count() << "/"
        << SotaOrchestratorFlags::kWave56TrackedModules
        << " hw=" << (hw_.has_rtx3060 ? "RX7800XT(gfx1101)+RTX3060(sm_86)"
                                      : "RX7800XT(gfx1101)")
        << "+Zen5(" << hw_.zen5_physical_cores << "c,"
        << (hw_.pinned_ddr5_bytes / kSotaOrchGiB) << "GiB_DDR5)"
        << " mall_cap=" << (hw_.rx7800xt_mall_pin_cap_bytes / kSotaOrchMiB) << "MiB"
        << " stages=[prefill:" << (flags_.any_prefill_active() ? 1 : 0)
        << ",kv:" << (flags_.any_kv_residency_active() ? 1 : 0)
        << ",moe:" << (flags_.any_moe_verify_active() ? 1 : 0)
        << ",spec:" << (flags_.any_speculative_active() ? 1 : 0)
        << ",hetero:" << (flags_.any_hetero_dispatch_active() ? 1 : 0) << "]"
        << " invariants=" << inv.diagnostic_summary;
    return oss.str();
  }

 private:
  bool fast_env_invariants_ok(bool request_ssd_spill,
                              bool request_gdn_quant_or_evict) const noexcept {
    if (request_ssd_spill || request_gdn_quant_or_evict) {
      return false;
    }
    return sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaKvFp8Guard) &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaHcQ8Guard) &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaAllowSsdKvSpill) &&
           sota_orch_detail::is_strictly_one_or_unset(kEnvSotaZeroSsdPass) &&
           sota_orch_detail::is_strictly_zero_or_unset(kEnvSotaGdnQuantUnsafe) &&
           sota_orch_detail::is_strictly_one_or_unset(kEnvSotaGdnLinearOnly);
  }

  SotaHardwareProfile hw_;
  SotaOrchestratorFlags flags_;
  bool any_active_ = false;
};

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#endif  // STRATA_CORE_SOTA_RUNTIME_ORCHESTRATOR_HPP
