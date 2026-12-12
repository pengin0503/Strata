// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/duo_turbo_quest_cascade.hpp
//
// Pack 21 Lane 8 (Track B2: NOVEL ORIGINAL TECHNIQUE #2)
// Duo-Turbo-Quest: Tri-Hybrid 1M-Context Adaptive KV Cascade
//
// Synthesizes three orthogonal long-context KV optimizations into a single
// unified 4-tier precision & residency cascade targeting RX 7800 XT (16 GiB VRAM),
// optional Dual-GPU RX 7800 XT + RTX 3060 sm_86 (28 GiB VRAM), and 32 GiB DDR5
// pinned host memory (0-SSD PASS):
//   - Tier 0 (StreamingRingVram):  DuoAttention Streaming heads -> fixed
//                                  constant-memory (sink + recent) ring in RX 7800 XT VRAM.
//   - Tier 1 (HotQ8Vram):          Retrieval heads' Sink + Recent + highest-importance
//                                  pages -> RoPE-FP16 + Q8_0 in RX 7800 XT VRAM.
//   - Tier 2 (WarmTurbo3BitGpu):   Retrieval heads' Warm middle pages -> TurboQuant
//                                  3-bit V + Q8_0 K in RX 7800 XT VRAM (expanding into
//                                  RTX 3060 sm_86 secondary VRAM when dual-GPU enabled).
//   - Tier 3 (ColdQuestPinnedRam): Retrieval heads' Cold archival pages -> Pinned DDR5
//                                  RAM (0-SSD PASS), indexed by QUEST k_min/k_max upper
//                                  bounds and promoted sparsely when
//                                  quest_score >= adaptive_threshold.
//
// Hard Invariants:
//   1. 100% host-safe C++20 header-only in namespace strata::core.
//   2. Dynamic env toggle duo_turbo_quest_enabled() reads STRATA_DUO_TURBO_QUEST
//      on every call (NEVER static-const cached; default OFF).
//   3. Strict FP8 rejection: enforces STRATA_KV_FP8 == 0 on every call and
//      explicitly rejects any FP8 precision format.
//   4. Exact 1M-context budget solver solve_cascade_budget(...) with full
//      NaN/Inf, zero-budget, underflow, and uint64_t overflow safety.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kDuoTurboQuestEnvVar    = "STRATA_DUO_TURBO_QUEST";
inline constexpr const char* kDuoTurboQuestFp8EnvVar = "STRATA_KV_FP8";

inline constexpr uint64_t kDtqGiB                   = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDtqRx7800XtVramBytes     = 16ULL * kDtqGiB;
inline constexpr uint64_t kDtqRtx3060VramBytes      = 12ULL * kDtqGiB;
inline constexpr uint64_t kDtqDualGpuVramBytes      = 28ULL * kDtqGiB;
inline constexpr uint64_t kDtqDefaultPinnedRamBytes = 20ULL * kDtqGiB;
inline constexpr uint64_t kDtqMaxContextTokens      = 1048576ULL;
inline constexpr uint32_t kDtqMaxTotalHeads         = 1U << 20;  // 1,048,576 heads cap
inline constexpr uint32_t kDtqMaxHeadDim            = 4096U;

namespace duo_turbo_quest_detail {

inline bool ieq_trimmed(const char* raw, const char* target) noexcept {
    if (raw == nullptr || target == nullptr) {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    while (*raw != '\0' && *target != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*raw);
        const unsigned char cb = static_cast<unsigned char>(*target);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
        ++raw;
        ++target;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    return *raw == '\0' && *target == '\0';
}

inline bool is_blank_env(const char* raw) noexcept {
    if (raw == nullptr) {
        return true;
    }
    while (*raw != '\0') {
        if (!std::isspace(static_cast<unsigned char>(*raw))) {
            return false;
        }
        ++raw;
    }
    return true;
}

inline bool parse_env_truthy(const char* raw) noexcept {
    if (is_blank_env(raw)) {
        return false;
    }
    return ieq_trimmed(raw, "1") || ieq_trimmed(raw, "true") ||
           ieq_trimmed(raw, "on") || ieq_trimmed(raw, "yes");
}

inline bool parse_env_strict_zero_or_unset(const char* raw) noexcept {
    if (is_blank_env(raw)) {
        return true;
    }
    return ieq_trimmed(raw, "0") || ieq_trimmed(raw, "false") ||
           ieq_trimmed(raw, "off") || ieq_trimmed(raw, "no");
}

inline uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

inline uint64_t saturating_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

inline uint64_t ceil_div_u64(uint64_t num, uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) {
        return 0ULL;
    }
    const uint64_t q = num / den;
    const uint64_t r = num % den;
    return (r > 0ULL) ? saturating_add_u64(q, 1ULL) : q;
}

inline bool is_finite_span(std::span<const float> v) noexcept {
    for (float x : v) {
        if (!std::isfinite(x)) {
            return false;
        }
    }
    return true;
}

inline double clamp_unit_finite(double v, double fallback) noexcept {
    if (!std::isfinite(v)) {
        return fallback;
    }
    if (v < 0.0) {
        return 0.0;
    }
    if (v > 1.0) {
        return 1.0;
    }
    return v;
}

inline uint64_t scale_u64_floor(uint64_t val, double ratio) noexcept {
    if (val == 0ULL || !std::isfinite(ratio) || ratio <= 0.0) {
        return 0ULL;
    }
    if (ratio >= 1.0) {
        return val;
    }
    constexpr double kTwoTo64 = 18446744073709551616.0;
    const double scaled = std::floor(static_cast<double>(val) * ratio);
    if (!std::isfinite(scaled) || scaled <= 0.0) {
        return 0ULL;
    }
    if (scaled >= kTwoTo64) {
        return val;
    }
    const uint64_t out = static_cast<uint64_t>(scaled);
    return (out > val) ? val : out;
}

inline uint64_t scale_u64_ceil(uint64_t val, double ratio) noexcept {
    if (val == 0ULL || !std::isfinite(ratio) || ratio <= 0.0) {
        return 0ULL;
    }
    if (ratio >= 1.0) {
        return val;
    }
    constexpr double kTwoTo64 = 18446744073709551616.0;
    const double scaled = std::ceil(static_cast<double>(val) * ratio);
    if (!std::isfinite(scaled) || scaled <= 0.0) {
        return 0ULL;
    }
    if (scaled >= kTwoTo64) {
        return val;
    }
    const uint64_t out = static_cast<uint64_t>(scaled);
    return (out > val) ? val : out;
}

}  // namespace duo_turbo_quest_detail

// ---------------------------------------------------------------------------
// Precision, Tier, Device, and Role Enums
// ---------------------------------------------------------------------------

enum class CascadeTier : uint8_t {
    StreamingRingVram  = 0,  // Tier 0: DuoAttention Streaming head ring in RX 7800 XT VRAM
    HotQ8Vram          = 1,  // Tier 1: Retrieval Sink/Recent/Hot pages (RoPE-FP16 + Q8_0) in RX 7800 XT VRAM
    WarmTurbo3BitGpu   = 2,  // Tier 2: Retrieval Warm pages (TurboQuant 3-bit V + Q8 K) in RX 7800 XT / RTX 3060 VRAM
    ColdQuestPinnedRam = 3,  // Tier 3: Retrieval Cold archival pages in Pinned DDR5 RAM (0-SSD PASS)
};

enum class CascadeDeviceTarget : uint8_t {
    PrimaryVramRx7800Xt      = 0,
    SecondaryVramRtx3060Sm86 = 1,
    PinnedDdr5Ram            = 2,
    EvictedStreaming         = 3,
};

enum class CascadeHeadRole : uint8_t {
    Retrieval = 0,
    Streaming = 1,
};

enum class CascadeKvPrecision : uint8_t {
    RopeFp16Q8_0          = 0,    // Tier 1: RoPE channels FP16 + remaining K & all V in Q8_0
    Turbo3BitVQ8K         = 1,    // Tier 2: TurboQuant 3-bit packed V + Q8_0 K
    ArchivalTurbo3BitVQ8K = 2,    // Tier 3: Pinned DDR5 archival TurboQuant 3-bit V + Q8_0 K
    StreamingRingQ8       = 3,    // Tier 0: Streaming ring buffer RoPE-FP16 + Q8_0
    Fp8E4M3_Forbidden     = 254,  // Strictly rejected sentinel
    Fp8E5M2_Forbidden     = 255,  // Strictly rejected sentinel
};

// ---------------------------------------------------------------------------
// Dynamic Environment Toggles & Strict FP8 Rejection
// ---------------------------------------------------------------------------

/// Returns true iff STRATA_KV_FP8 is unset or explicitly 0/false/off/no.
/// Dynamically evaluated on every call (never static-const cached).
inline bool duo_turbo_quest_fp8_env_clean() noexcept {
    return duo_turbo_quest_detail::parse_env_strict_zero_or_unset(
        std::getenv(kDuoTurboQuestFp8EnvVar));
}

/// Returns true iff the precision enum represents a forbidden FP8 format.
inline constexpr bool is_forbidden_fp8_precision(CascadeKvPrecision precision) noexcept {
    return precision == CascadeKvPrecision::Fp8E4M3_Forbidden ||
           precision == CascadeKvPrecision::Fp8E5M2_Forbidden;
}

/// Strict FP8 gate: returns true only when precision is non-FP8 AND STRATA_KV_FP8 == 0.
inline bool duo_turbo_quest_validate_no_fp8(
    CascadeKvPrecision precision = CascadeKvPrecision::Turbo3BitVQ8K) noexcept {
    if (is_forbidden_fp8_precision(precision)) {
        return false;
    }
    return duo_turbo_quest_fp8_env_clean();
}

/// Dynamic runtime toggle reading STRATA_DUO_TURBO_QUEST on every call.
/// NEVER static-const cached. Default OFF. Strictly enforces STRATA_KV_FP8 == 0.
inline bool duo_turbo_quest_enabled() noexcept {
    if (!duo_turbo_quest_fp8_env_clean()) {
        return false;
    }
    return duo_turbo_quest_detail::parse_env_truthy(std::getenv(kDuoTurboQuestEnvVar));
}

// ---------------------------------------------------------------------------
// Exact Per-Token / Per-Page Byte Footprint Formulas
// ---------------------------------------------------------------------------

/// Baseline uncompressed FP16 K + V bytes per token per KV head.
inline constexpr uint64_t dtq_bytes_per_token_fp16(uint32_t head_dim) noexcept {
    return static_cast<uint64_t>(head_dim) * 4ULL;  // 2 (K+V) * 2 B (FP16)
}

/// Tier 0 / Tier 1: RoPE-FP16 (for rope_dim K channels) + Q8_0 (rest of K + V + scales).
inline constexpr uint64_t dtq_bytes_per_token_hot_q8(uint32_t head_dim,
                                                     uint32_t rope_dim) noexcept {
    if (head_dim == 0U) {
        return 0ULL;
    }
    const uint32_t eff_rope = (rope_dim > head_dim) ? head_dim : rope_dim;
    const uint32_t q8_k_dim = head_dim - eff_rope;
    // K: eff_rope * 2 B (FP16) + q8_k_dim * 1 B (int8) + 4 B scale (if q8_k_dim > 0)
    const uint64_t k_bytes =
        static_cast<uint64_t>(eff_rope) * 2ULL +
        static_cast<uint64_t>(q8_k_dim) +
        (q8_k_dim > 0U ? 4ULL : 0ULL);
    // V: head_dim * 1 B (int8) + 4 B scale
    const uint64_t v_bytes = static_cast<uint64_t>(head_dim) + 4ULL;
    return k_bytes + v_bytes;
}

/// Tier 2 / Tier 3: TurboQuant 3-bit bit-packed V + Q8_0 K.
inline constexpr uint64_t dtq_bytes_per_token_warm_turbo3(uint32_t head_dim) noexcept {
    if (head_dim == 0U) {
        return 0ULL;
    }
    // K: Q8_0 (head_dim bytes + 4 B FP32 scale)
    const uint64_t k_bytes = static_cast<uint64_t>(head_dim) + 4ULL;
    // V: 3-bit packed ceil(head_dim * 3 / 8) + 4 B per 64-element RMS scale group
    const uint64_t v_packed = (static_cast<uint64_t>(head_dim) * 3ULL + 7ULL) / 8ULL;
    const uint64_t v_groups = (static_cast<uint64_t>(head_dim) + 63ULL) / 64ULL;
    const uint64_t v_bytes  = v_packed + v_groups * 4ULL;
    return k_bytes + v_bytes;
}

/// QUEST per-page bounding-box metadata bytes (k_min[head_dim] + k_max[head_dim] in FP16).
inline constexpr uint64_t dtq_quest_meta_bytes_per_page(uint32_t head_dim) noexcept {
    return static_cast<uint64_t>(head_dim) * 4ULL;  // 2 vectors * head_dim * 2 B (FP16)
}

// ---------------------------------------------------------------------------
// 1M-Context Exact Budget Solver
// ---------------------------------------------------------------------------

struct CascadeModelGeometry {
    uint32_t num_layers                    = 32U;
    uint32_t num_kv_heads                  = 8U;
    uint32_t head_dim                      = 128U;
    uint32_t rope_dim                      = 32U;
    uint32_t page_size                     = 64U;
    double retrieval_head_ratio            = 0.25;
    uint32_t min_retrieval_heads_per_layer = 1U;
};

struct CascadeBudgetRequest {
    uint64_t context_len                   = kDtqMaxContextTokens;
    CascadeModelGeometry geometry{};
    uint64_t primary_vram_bytes            = kDtqRx7800XtVramBytes;
    uint64_t secondary_vram_bytes          = 0ULL;
    uint64_t pinned_ram_bytes              = kDtqDefaultPinnedRamBytes;
    uint64_t reserved_primary_vram_bytes   = 10ULL * kDtqGiB;
    uint64_t reserved_secondary_vram_bytes = 0ULL;
    uint32_t sink_pages                    = 2U;    // e.g. 2 * 64 = 128 sink tokens
    uint32_t recent_pages                  = 16U;   // e.g. 16 * 64 = 1024 recent tokens
    uint32_t hot_importance_pages          = 32U;   // top middle pages pinned in Tier 1 Hot VRAM
    double warm_gpu_fill_ratio             = 0.90;  // fraction of remaining GPU VRAM given to Tier 2
    double quest_active_warm_ratio         = 0.25;  // fraction of Tier 2 Warm pages read per decode step
    double quest_active_cold_ratio         = 0.04;  // fraction of Tier 3 Cold pages promoted per decode step
    CascadeKvPrecision requested_precision = CascadeKvPrecision::Turbo3BitVQ8K;
};

struct CascadeBudgetPlan {
    bool valid            = false;
    bool fp8_rejected     = false;
    bool fits_without_ssd = false;
    bool dual_gpu_active  = false;

    uint32_t total_heads     = 0U;
    uint32_t retrieval_heads = 0U;
    uint32_t streaming_heads = 0U;

    uint64_t total_pages_per_head = 0ULL;

    // Per-head page allocations
    uint64_t tier0_streaming_pages_per_head     = 0ULL;
    uint64_t tier1_hot_pages_per_head           = 0ULL;
    uint64_t tier2_warm_primary_pages_per_head  = 0ULL;
    uint64_t tier2_warm_secondary_pages_per_head = 0ULL;
    uint64_t tier2_warm_total_pages_per_head    = 0ULL;
    uint64_t tier3_cold_ram_pages_per_head      = 0ULL;
    uint64_t unplaced_overflow_pages_per_head   = 0ULL;

    // Aggregate page counts across all heads
    uint64_t tier0_total_pages           = 0ULL;
    uint64_t tier1_total_pages           = 0ULL;
    uint64_t tier2_primary_total_pages   = 0ULL;
    uint64_t tier2_secondary_total_pages = 0ULL;
    uint64_t tier3_total_pages           = 0ULL;

    // Memory footprints (bytes)
    uint64_t primary_vram_kv_bytes    = 0ULL;
    uint64_t primary_vram_total_bytes = 0ULL;
    uint64_t secondary_vram_kv_bytes  = 0ULL;
    uint64_t secondary_vram_total_bytes = 0ULL;
    uint64_t pinned_ram_kv_bytes      = 0ULL;
    uint64_t quest_index_bytes        = 0ULL;
    uint64_t total_kv_bytes           = 0ULL;
    uint64_t baseline_fp16_kv_bytes   = 0ULL;
    uint64_t ssd_spill_bytes          = 0ULL;

    // Per-token decode bandwidth metrics
    uint64_t baseline_fp16_decode_bytes    = 0ULL;
    uint64_t cascade_decode_bytes          = 0ULL;
    double decode_bandwidth_reduction_pct  = 0.0;
    double kv_memory_compression_ratio     = 0.0;
};

/// Computes exact per-tier page allocations, VRAM/RAM footprints, decode bandwidth
/// reduction %, and 0-SSD feasibility for contexts up to 1M+ tokens.
inline CascadeBudgetPlan solve_cascade_budget(const CascadeBudgetRequest& req) noexcept {
    using namespace duo_turbo_quest_detail;

    CascadeBudgetPlan plan{};

    // 1. Strict FP8 rejection gate.
    if (!duo_turbo_quest_validate_no_fp8(req.requested_precision)) {
        plan.fp8_rejected = true;
        return plan;
    }

    // 2. Validate model geometry and floating-point parameters.
    const auto& g = req.geometry;
    if (g.num_layers == 0U || g.num_kv_heads == 0U || g.head_dim == 0U ||
        g.head_dim > kDtqMaxHeadDim || g.page_size == 0U) {
        return plan;
    }
    if (!std::isfinite(g.retrieval_head_ratio) ||
        !std::isfinite(req.warm_gpu_fill_ratio) ||
        !std::isfinite(req.quest_active_warm_ratio) ||
        !std::isfinite(req.quest_active_cold_ratio)) {
        return plan;
    }
    const uint64_t total_heads_u64 =
        saturating_mul_u64(static_cast<uint64_t>(g.num_layers),
                           static_cast<uint64_t>(g.num_kv_heads));
    if (total_heads_u64 == 0ULL || total_heads_u64 > static_cast<uint64_t>(kDtqMaxTotalHeads)) {
        return plan;
    }

    plan.valid       = true;
    plan.total_heads = static_cast<uint32_t>(total_heads_u64);

    // 3. Determine Retrieval vs Streaming head split.
    const double clamped_ret_ratio = clamp_unit_finite(g.retrieval_head_ratio, 0.25);
    const uint32_t min_per_layer =
        std::min<uint32_t>(g.min_retrieval_heads_per_layer, g.num_kv_heads);
    const uint64_t min_ret_total =
        saturating_mul_u64(static_cast<uint64_t>(g.num_layers),
                           static_cast<uint64_t>(min_per_layer));
    uint64_t target_ret = static_cast<uint64_t>(
        std::ceil(static_cast<double>(plan.total_heads) * clamped_ret_ratio));
    if (target_ret < min_ret_total) {
        target_ret = min_ret_total;
    }
    if (target_ret > total_heads_u64) {
        target_ret = total_heads_u64;
    }
    plan.retrieval_heads = static_cast<uint32_t>(target_ret);
    plan.streaming_heads = plan.total_heads - plan.retrieval_heads;

    // 4. Empty context fast-path.
    if (req.context_len == 0ULL) {
        plan.fits_without_ssd =
            (req.reserved_primary_vram_bytes <= req.primary_vram_bytes) &&
            (req.reserved_secondary_vram_bytes <= req.secondary_vram_bytes);
        plan.primary_vram_total_bytes   = req.reserved_primary_vram_bytes;
        plan.secondary_vram_total_bytes = req.reserved_secondary_vram_bytes;
        plan.dual_gpu_active = (req.secondary_vram_bytes > req.reserved_secondary_vram_bytes);
        return plan;
    }

    // 5. Compute per-page byte sizes.
    const uint64_t total_pages = ceil_div_u64(req.context_len, static_cast<uint64_t>(g.page_size));
    plan.total_pages_per_head  = total_pages;

    const uint64_t bpt_fp16  = dtq_bytes_per_token_fp16(g.head_dim);
    const uint64_t bpt_hot   = dtq_bytes_per_token_hot_q8(g.head_dim, g.rope_dim);
    const uint64_t bpt_warm  = dtq_bytes_per_token_warm_turbo3(g.head_dim);
    const uint64_t page_fp16 = saturating_mul_u64(static_cast<uint64_t>(g.page_size), bpt_fp16);
    const uint64_t page_hot  = saturating_mul_u64(static_cast<uint64_t>(g.page_size), bpt_hot);
    const uint64_t page_warm = saturating_mul_u64(static_cast<uint64_t>(g.page_size), bpt_warm);
    const uint64_t page_meta = dtq_quest_meta_bytes_per_page(g.head_dim);
    const uint64_t page_cold = saturating_add_u64(page_warm, page_meta);

    plan.baseline_fp16_kv_bytes = saturating_mul_u64(
        saturating_mul_u64(static_cast<uint64_t>(plan.total_heads), total_pages), page_fp16);
    plan.baseline_fp16_decode_bytes = plan.baseline_fp16_kv_bytes;

    // 6. Compute available VRAM and Pinned RAM headroom (underflow-safe).
    const uint64_t avail_primary =
        (req.primary_vram_bytes > req.reserved_primary_vram_bytes)
            ? (req.primary_vram_bytes - req.reserved_primary_vram_bytes)
            : 0ULL;
    const uint64_t avail_secondary =
        (req.secondary_vram_bytes > req.reserved_secondary_vram_bytes)
            ? (req.secondary_vram_bytes - req.reserved_secondary_vram_bytes)
            : 0ULL;
    plan.dual_gpu_active = (avail_secondary > 0ULL);

    uint64_t rem_primary   = avail_primary;
    uint64_t rem_secondary = avail_secondary;
    uint64_t rem_ram       = req.pinned_ram_bytes;

    // 7. Tier 0: StreamingRingVram (fixed sink + recent ring for all streaming heads).
    const uint64_t stream_window_pages =
        std::min<uint64_t>(total_pages,
                           saturating_add_u64(req.sink_pages, req.recent_pages));
    uint64_t tier0_unplaced_bytes = 0ULL;
    if (plan.streaming_heads > 0U && stream_window_pages > 0ULL) {
        const uint64_t per_page_all_stream =
            saturating_mul_u64(static_cast<uint64_t>(plan.streaming_heads), page_hot);
        const uint64_t max_fit_stream_pages =
            (per_page_all_stream > 0ULL) ? (rem_primary / per_page_all_stream) : 0ULL;
        const uint64_t placed_stream_pages = std::min(stream_window_pages, max_fit_stream_pages);
        plan.tier0_streaming_pages_per_head = placed_stream_pages;
        plan.tier0_total_pages =
            saturating_mul_u64(static_cast<uint64_t>(plan.streaming_heads), placed_stream_pages);
        const uint64_t tier0_bytes =
            saturating_mul_u64(placed_stream_pages, per_page_all_stream);
        rem_primary -= tier0_bytes;
        plan.primary_vram_kv_bytes = saturating_add_u64(plan.primary_vram_kv_bytes, tier0_bytes);

        if (placed_stream_pages < stream_window_pages) {
            tier0_unplaced_bytes = saturating_mul_u64(
                stream_window_pages - placed_stream_pages, per_page_all_stream);
        }
    }

    // 8. Retrieval head page partitioning across Tier 1 -> Tier 2 (Primary + Secondary) -> Tier 3.
    if (plan.retrieval_heads > 0U) {
        const uint64_t ret_heads_u64 = static_cast<uint64_t>(plan.retrieval_heads);
        const uint64_t hot_target_pages = std::min<uint64_t>(
            total_pages,
            saturating_add_u64(saturating_add_u64(req.sink_pages, req.recent_pages),
                               req.hot_importance_pages));

        // Tier 1: HotQ8Vram in primary RX 7800 XT VRAM.
        const uint64_t hot_step_bytes = saturating_mul_u64(ret_heads_u64, page_hot);
        const uint64_t max_fit_hot =
            (hot_step_bytes > 0ULL) ? (rem_primary / hot_step_bytes) : 0ULL;
        const uint64_t placed_hot = std::min(hot_target_pages, max_fit_hot);
        plan.tier1_hot_pages_per_head = placed_hot;
        plan.tier1_total_pages        = saturating_mul_u64(ret_heads_u64, placed_hot);
        const uint64_t tier1_bytes    = saturating_mul_u64(placed_hot, hot_step_bytes);
        rem_primary -= tier1_bytes;
        plan.primary_vram_kv_bytes = saturating_add_u64(plan.primary_vram_kv_bytes, tier1_bytes);

        uint64_t remaining_ret_pages = total_pages - placed_hot;

        // Tier 2: WarmTurbo3BitGpu (Primary RX 7800 XT VRAM, then Secondary RTX 3060 sm_86 VRAM).
        const double warm_fill = clamp_unit_finite(req.warm_gpu_fill_ratio, 0.90);
        const uint64_t warm_step_bytes = saturating_mul_u64(ret_heads_u64, page_warm);

        if (remaining_ret_pages > 0ULL && warm_step_bytes > 0ULL) {
            // Primary VRAM slice for Warm Tier 2
            const uint64_t primary_warm_budget = scale_u64_floor(rem_primary, warm_fill);
            const uint64_t fit_warm_primary = primary_warm_budget / warm_step_bytes;
            const uint64_t placed_warm_primary = std::min(remaining_ret_pages, fit_warm_primary);

            plan.tier2_warm_primary_pages_per_head = placed_warm_primary;
            plan.tier2_primary_total_pages =
                saturating_mul_u64(ret_heads_u64, placed_warm_primary);
            const uint64_t warm_primary_bytes =
                saturating_mul_u64(placed_warm_primary, warm_step_bytes);
            rem_primary -= warm_primary_bytes;
            plan.primary_vram_kv_bytes =
                saturating_add_u64(plan.primary_vram_kv_bytes, warm_primary_bytes);
            remaining_ret_pages -= placed_warm_primary;
        }

        if (remaining_ret_pages > 0ULL && rem_secondary > 0ULL && warm_step_bytes > 0ULL) {
            // Secondary RTX 3060 (sm_86) VRAM slice for Warm Tier 2
            const uint64_t secondary_warm_budget = scale_u64_floor(rem_secondary, warm_fill);
            const uint64_t fit_warm_secondary = secondary_warm_budget / warm_step_bytes;
            const uint64_t placed_warm_secondary =
                std::min(remaining_ret_pages, fit_warm_secondary);

            plan.tier2_warm_secondary_pages_per_head = placed_warm_secondary;
            plan.tier2_secondary_total_pages =
                saturating_mul_u64(ret_heads_u64, placed_warm_secondary);
            const uint64_t warm_secondary_bytes =
                saturating_mul_u64(placed_warm_secondary, warm_step_bytes);
            rem_secondary -= warm_secondary_bytes;
            plan.secondary_vram_kv_bytes =
                saturating_add_u64(plan.secondary_vram_kv_bytes, warm_secondary_bytes);
            remaining_ret_pages -= placed_warm_secondary;
        }

        plan.tier2_warm_total_pages_per_head = saturating_add_u64(
            plan.tier2_warm_primary_pages_per_head, plan.tier2_warm_secondary_pages_per_head);

        // Tier 3: ColdQuestPinnedRam (Pinned DDR5 RAM, 0-SSD PASS)
        if (remaining_ret_pages > 0ULL && page_cold > 0ULL) {
            const uint64_t cold_step_bytes = saturating_mul_u64(ret_heads_u64, page_cold);
            const uint64_t fit_cold_ram =
                (cold_step_bytes > 0ULL) ? (rem_ram / cold_step_bytes) : 0ULL;
            const uint64_t placed_cold = std::min(remaining_ret_pages, fit_cold_ram);

            plan.tier3_cold_ram_pages_per_head = placed_cold;
            plan.tier3_total_pages = saturating_mul_u64(ret_heads_u64, placed_cold);
            const uint64_t cold_bytes = saturating_mul_u64(placed_cold, cold_step_bytes);
            rem_ram -= cold_bytes;
            plan.pinned_ram_kv_bytes = saturating_add_u64(plan.pinned_ram_kv_bytes, cold_bytes);
            plan.quest_index_bytes =
                saturating_mul_u64(plan.tier3_total_pages, page_meta);
            remaining_ret_pages -= placed_cold;
        }

        plan.unplaced_overflow_pages_per_head = remaining_ret_pages;
        if (remaining_ret_pages > 0ULL) {
            const uint64_t ret_spill = saturating_mul_u64(
                saturating_mul_u64(ret_heads_u64, remaining_ret_pages), page_cold);
            plan.ssd_spill_bytes = saturating_add_u64(plan.ssd_spill_bytes, ret_spill);
        }
    }

    if (tier0_unplaced_bytes > 0ULL) {
        plan.ssd_spill_bytes = saturating_add_u64(plan.ssd_spill_bytes, tier0_unplaced_bytes);
    }

    // 9. Aggregate memory footprints & 0-SSD feasibility.
    plan.primary_vram_total_bytes =
        saturating_add_u64(req.reserved_primary_vram_bytes, plan.primary_vram_kv_bytes);
    plan.secondary_vram_total_bytes =
        saturating_add_u64(req.reserved_secondary_vram_bytes, plan.secondary_vram_kv_bytes);
    plan.total_kv_bytes = saturating_add_u64(
        saturating_add_u64(plan.primary_vram_kv_bytes, plan.secondary_vram_kv_bytes),
        plan.pinned_ram_kv_bytes);

    plan.fits_without_ssd =
        (plan.ssd_spill_bytes == 0ULL) &&
        (plan.unplaced_overflow_pages_per_head == 0ULL) &&
        (plan.primary_vram_total_bytes <= req.primary_vram_bytes) &&
        (plan.secondary_vram_total_bytes <= req.secondary_vram_bytes) &&
        (plan.pinned_ram_kv_bytes <= req.pinned_ram_bytes);

    if (plan.total_kv_bytes > 0ULL && plan.baseline_fp16_kv_bytes > 0ULL) {
        plan.kv_memory_compression_ratio =
            static_cast<double>(plan.baseline_fp16_kv_bytes) /
            static_cast<double>(plan.total_kv_bytes);
    }

    // 10. Compute per-token decode KV-read bandwidth and reduction %.
    const double active_warm_ratio = clamp_unit_finite(req.quest_active_warm_ratio, 0.25);
    const double active_cold_ratio = clamp_unit_finite(req.quest_active_cold_ratio, 0.04);

    // Tier 0 reads: streaming heads read full constant ring.
    const uint64_t bw_tier0 = saturating_mul_u64(plan.tier0_total_pages, page_hot);
    // Tier 1 reads: retrieval heads read all Hot Q8 pages.
    const uint64_t bw_tier1 = saturating_mul_u64(plan.tier1_total_pages, page_hot);
    // Tier 2 reads: retrieval heads read QUEST-filtered active fraction of Warm Turbo 3-bit pages.
    const uint64_t tier2_all_pages =
        saturating_add_u64(plan.tier2_primary_total_pages, plan.tier2_secondary_total_pages);
    const uint64_t bw_tier2 = scale_u64_ceil(
        saturating_mul_u64(tier2_all_pages, page_warm), active_warm_ratio);
    // Tier 3 reads: scan QUEST k_min/k_max metadata + sparsely gather promoted Cold pages.
    const uint64_t bw_tier3_meta = plan.quest_index_bytes;
    const uint64_t bw_tier3_gather = scale_u64_ceil(
        saturating_mul_u64(plan.tier3_total_pages, page_warm), active_cold_ratio);

    plan.cascade_decode_bytes = saturating_add_u64(
        saturating_add_u64(bw_tier0, bw_tier1),
        saturating_add_u64(bw_tier2, saturating_add_u64(bw_tier3_meta, bw_tier3_gather)));

    if (plan.baseline_fp16_decode_bytes > 0ULL) {
        if (plan.cascade_decode_bytes >= plan.baseline_fp16_decode_bytes) {
            plan.decode_bandwidth_reduction_pct = 0.0;
        } else {
            const double saved = static_cast<double>(plan.baseline_fp16_decode_bytes -
                                                     plan.cascade_decode_bytes);
            plan.decode_bandwidth_reduction_pct =
                (saved / static_cast<double>(plan.baseline_fp16_decode_bytes)) * 100.0;
        }
    }

    return plan;
}

// ---------------------------------------------------------------------------
// DuoTurboQuestCascade: Per-(Layer, Head, Page) Classifier & QUEST Promoter
// ---------------------------------------------------------------------------

struct CascadePageDescriptor {
    uint32_t page_id            = 0U;
    CascadeTier tier            = CascadeTier::HotQ8Vram;
    CascadeDeviceTarget device  = CascadeDeviceTarget::PrimaryVramRx7800Xt;
    CascadeKvPrecision precision = CascadeKvPrecision::RopeFp16Q8_0;
    double importance_score     = 0.0;
    uint32_t token_count        = 0U;
    bool has_quest_bounds       = false;
};

struct QuestPromotedPage {
    uint32_t page_id       = 0U;
    double quest_score     = 0.0;
    uint64_t transfer_bytes = 0ULL;
};

struct QuestPromotionResult {
    bool valid                  = false;
    bool fp8_rejected           = false;
    double adaptive_threshold   = 0.0;
    uint32_t cold_pages_scanned = 0U;
    uint64_t total_gather_bytes = 0ULL;
    std::vector<QuestPromotedPage> promoted_pages;
};

class DuoTurboQuestCascade {
 public:
    explicit DuoTurboQuestCascade(const CascadeBudgetRequest& req = CascadeBudgetRequest{}) {
        configure(req);
    }

    bool configure(const CascadeBudgetRequest& req) {
        valid_        = false;
        fp8_rejected_ = false;
        heads_.clear();

        if (!duo_turbo_quest_validate_no_fp8(req.requested_precision)) {
            fp8_rejected_ = true;
            return false;
        }

        const CascadeBudgetPlan plan = solve_cascade_budget(req);
        if (!plan.valid) {
            fp8_rejected_ = plan.fp8_rejected;
            return false;
        }

        req_  = req;
        plan_ = plan;
        heads_.resize(plan_.total_heads);

        // Initialize default head roles so total Retrieval heads match plan_.retrieval_heads
        // exactly, distributed evenly across layers.
        const uint32_t base_per_layer_ret = plan_.retrieval_heads / req_.geometry.num_layers;
        const uint32_t extra_ret_layers   = plan_.retrieval_heads % req_.geometry.num_layers;

        for (uint32_t l = 0U; l < req_.geometry.num_layers; ++l) {
            const uint32_t layer_ret = base_per_layer_ret + ((l < extra_ret_layers) ? 1U : 0U);
            for (uint32_t h = 0U; h < req_.geometry.num_kv_heads; ++h) {
                auto& hs = heads_[head_index(l, h)];
                if (h < layer_ret) {
                    hs.role       = CascadeHeadRole::Retrieval;
                    hs.gate_score = 1.0;
                } else {
                    hs.role       = CascadeHeadRole::Streaming;
                    hs.gate_score = 0.0;
                }
            }
        }

        valid_ = true;
        return true;
    }

    bool valid() const noexcept { return valid_; }
    bool fp8_rejected() const noexcept { return fp8_rejected_; }
    const CascadeBudgetPlan& budget_plan() const noexcept { return plan_; }
    const CascadeBudgetRequest& request() const noexcept { return req_; }

    bool set_head_role(uint32_t layer, uint32_t head, CascadeHeadRole role,
                       double gate_score = 1.0) noexcept {
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(gate_score)) {
            return false;
        }
        auto& hs      = heads_[head_index(layer, head)];
        hs.role       = role;
        hs.gate_score = duo_turbo_quest_detail::clamp_unit_finite(gate_score, 0.0);
        return true;
    }

    CascadeHeadRole head_role(uint32_t layer, uint32_t head) const noexcept {
        if (!valid_ || !in_bounds_head(layer, head)) {
            return CascadeHeadRole::Streaming;
        }
        return heads_[head_index(layer, head)].role;
    }

    /// Registers or updates a page's importance score and optional QUEST k_min/k_max bounds.
    bool upsert_page(uint32_t layer, uint32_t head, uint32_t page_id, double importance_score,
                     uint32_t token_count = 0U) {
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(importance_score)) {
            return false;
        }
        auto& hs = heads_[head_index(layer, head)];
        auto& pg = find_or_create_page(hs, page_id);
        pg.desc.importance_score = importance_score;
        pg.desc.token_count =
            (token_count > 0U) ? std::min(token_count, req_.geometry.page_size)
                               : req_.geometry.page_size;
        return true;
    }

    /// Incrementally updates a page's QUEST elementwise k_min / k_max bounding box
    /// with a token's Key vector of length head_dim.
    bool append_key_to_page(uint32_t layer, uint32_t head, uint32_t page_id,
                            std::span<const float> key_vec) {
        if (!valid_ || !in_bounds_head(layer, head)) {
            return false;
        }
        const uint32_t d = req_.geometry.head_dim;
        if (key_vec.size() != static_cast<std::size_t>(d) ||
            !duo_turbo_quest_detail::is_finite_span(key_vec)) {
            return false;
        }
        auto& hs = heads_[head_index(layer, head)];
        auto& pg = find_or_create_page(hs, page_id);
        if (!pg.desc.has_quest_bounds) {
            pg.k_min.assign(key_vec.begin(), key_vec.end());
            pg.k_max.assign(key_vec.begin(), key_vec.end());
            pg.desc.has_quest_bounds = true;
            pg.desc.token_count      = 1U;
        } else {
            for (uint32_t i = 0U; i < d; ++i) {
                if (key_vec[i] < pg.k_min[i]) pg.k_min[i] = key_vec[i];
                if (key_vec[i] > pg.k_max[i]) pg.k_max[i] = key_vec[i];
            }
            if (pg.desc.token_count < req_.geometry.page_size) {
                ++pg.desc.token_count;
            }
        }
        return true;
    }

    /// Classifies all registered pages for (layer, head) across Tiers 0..3 using
    /// DuoAttention role, Sink/Recent pinning, importance ranking, and GPU/RAM budgets.
    bool classify_head_pages(uint32_t layer, uint32_t head) {
        if (!duo_turbo_quest_validate_no_fp8(req_.requested_precision)) {
            return false;
        }
        if (!valid_ || !in_bounds_head(layer, head)) {
            return false;
        }
        auto& hs = heads_[head_index(layer, head)];
        if (hs.pages.empty()) {
            return true;
        }

        // Determine max page_id for recent window anchoring (uint64_t prevents uint32 wraparound).
        uint32_t max_page_id = 0U;
        for (const auto& pg : hs.pages) {
            if (pg.desc.page_id > max_page_id) {
                max_page_id = pg.desc.page_id;
            }
        }
        const uint64_t sink_end_u64 = static_cast<uint64_t>(req_.sink_pages);
        const uint64_t max_pid_plus_1 = static_cast<uint64_t>(max_page_id) + 1ULL;
        const uint64_t recent_start_u64 =
            (max_pid_plus_1 > static_cast<uint64_t>(req_.recent_pages))
                ? (max_pid_plus_1 - static_cast<uint64_t>(req_.recent_pages))
                : 0ULL;

        if (hs.role == CascadeHeadRole::Streaming) {
            for (auto& pg : hs.pages) {
                const uint64_t pid = static_cast<uint64_t>(pg.desc.page_id);
                const bool in_ring = (pid < sink_end_u64) || (pid >= recent_start_u64);
                pg.desc.tier      = CascadeTier::StreamingRingVram;
                pg.desc.precision = CascadeKvPrecision::StreamingRingQ8;
                pg.desc.device    = in_ring ? CascadeDeviceTarget::PrimaryVramRx7800Xt
                                            : CascadeDeviceTarget::EvictedStreaming;
            }
            return true;
        }

        // Retrieval head: pin Sink + Recent in Tier 1 HotQ8Vram, rank middle pages.
        std::vector<std::size_t> middle_indices;
        middle_indices.reserve(hs.pages.size());
        uint64_t pinned_count = 0ULL;

        for (std::size_t idx = 0U; idx < hs.pages.size(); ++idx) {
            auto& pg = hs.pages[idx];
            const uint64_t pid = static_cast<uint64_t>(pg.desc.page_id);
            const bool is_pinned = (pid < sink_end_u64) || (pid >= recent_start_u64);
            if (is_pinned) {
                ++pinned_count;
                pg.desc.tier      = CascadeTier::HotQ8Vram;
                pg.desc.device    = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::RopeFp16Q8_0;
            } else {
                middle_indices.push_back(idx);
            }
        }

        // Sort middle pages by descending importance_score (tie-break: newer page_id first).
        std::sort(middle_indices.begin(), middle_indices.end(),
                  [&](std::size_t a, std::size_t b) {
                      const double sa = hs.pages[a].desc.importance_score;
                      const double sb = hs.pages[b].desc.importance_score;
                      if (sa != sb) {
                          return sa > sb;
                      }
                      return hs.pages[a].desc.page_id > hs.pages[b].desc.page_id;
                  });

        const uint64_t hot_mid_cap =
            (plan_.tier1_hot_pages_per_head > pinned_count)
                ? std::min<uint64_t>(req_.hot_importance_pages,
                                     plan_.tier1_hot_pages_per_head - pinned_count)
                : 0ULL;
        const uint64_t warm_pri_cap = plan_.tier2_warm_primary_pages_per_head;
        const uint64_t warm_sec_cap = plan_.tier2_warm_secondary_pages_per_head;

        for (std::size_t rank = 0U; rank < middle_indices.size(); ++rank) {
            auto& pg = hs.pages[middle_indices[rank]];
            const uint64_t r = static_cast<uint64_t>(rank);
            if (r < hot_mid_cap) {
                pg.desc.tier      = CascadeTier::HotQ8Vram;
                pg.desc.device    = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::RopeFp16Q8_0;
            } else if (r < duo_turbo_quest_detail::saturating_add_u64(hot_mid_cap, warm_pri_cap)) {
                pg.desc.tier      = CascadeTier::WarmTurbo3BitGpu;
                pg.desc.device    = CascadeDeviceTarget::PrimaryVramRx7800Xt;
                pg.desc.precision = CascadeKvPrecision::Turbo3BitVQ8K;
            } else if (r < duo_turbo_quest_detail::saturating_add_u64(
                               duo_turbo_quest_detail::saturating_add_u64(hot_mid_cap,
                                                                          warm_pri_cap),
                               warm_sec_cap)) {
                pg.desc.tier      = CascadeTier::WarmTurbo3BitGpu;
                pg.desc.device    = CascadeDeviceTarget::SecondaryVramRtx3060Sm86;
                pg.desc.precision = CascadeKvPrecision::Turbo3BitVQ8K;
            } else {
                pg.desc.tier      = CascadeTier::ColdQuestPinnedRam;
                pg.desc.device    = CascadeDeviceTarget::PinnedDdr5Ram;
                pg.desc.precision = CascadeKvPrecision::ArchivalTurbo3BitVQ8K;
            }
        }

        return true;
    }

    bool get_page_descriptor(uint32_t layer, uint32_t head, uint32_t page_id,
                             CascadePageDescriptor& out) const noexcept {
        if (!valid_ || !in_bounds_head(layer, head)) {
            return false;
        }
        const auto& hs = heads_[head_index(layer, head)];
        for (const auto& pg : hs.pages) {
            if (pg.desc.page_id == page_id) {
                out = pg.desc;
                return true;
            }
        }
        return false;
    }

    /// Computes exact IEEE-754 double QUEST upper-bound score:
    ///   score(q, page) = sum_d max(q[d] * k_min[d], q[d] * k_max[d])
    /// Mathematically guarantees score(q, page) >= max_{t in page} <q, k_t>.
    static double compute_quest_upper_bound(std::span<const float> query,
                                            std::span<const float> k_min,
                                            std::span<const float> k_max) noexcept {
        if (query.empty() || query.size() != k_min.size() || query.size() != k_max.size()) {
            return -std::numeric_limits<double>::infinity();
        }
        double acc = 0.0;
        for (std::size_t i = 0U; i < query.size(); ++i) {
            const float q  = query[i];
            const float lo = k_min[i];
            const float hi = k_max[i];
            if (!std::isfinite(q) || !std::isfinite(lo) || !std::isfinite(hi)) {
                return -std::numeric_limits<double>::infinity();
            }
            const double p_lo = static_cast<double>(q) * static_cast<double>(lo);
            const double p_hi = static_cast<double>(q) * static_cast<double>(hi);
            acc += (p_lo > p_hi) ? p_lo : p_hi;
        }
        return std::isfinite(acc) ? acc : -std::numeric_limits<double>::infinity();
    }

    /// Evaluates QUEST upper-bound scores on all Tier 3 (ColdQuestPinnedRam) pages
    /// of (layer, head) and promotes pages with quest_score >= adaptive_threshold
    /// into the active gather set (capped at max_promote_pages).
    QuestPromotionResult select_and_promote_cold_pages(
        uint32_t layer, uint32_t head, std::span<const float> query,
        double adaptive_threshold, uint32_t max_promote_pages = 32U) const {
        QuestPromotionResult res{};
        if (!duo_turbo_quest_validate_no_fp8(req_.requested_precision)) {
            res.fp8_rejected = true;
            return res;
        }
        if (!valid_ || !in_bounds_head(layer, head) || !std::isfinite(adaptive_threshold)) {
            return res;
        }
        if (query.size() != static_cast<std::size_t>(req_.geometry.head_dim) ||
            !duo_turbo_quest_detail::is_finite_span(query)) {
            return res;
        }

        res.valid              = true;
        res.adaptive_threshold = adaptive_threshold;

        const auto& hs = heads_[head_index(layer, head)];
        if (hs.role == CascadeHeadRole::Streaming || max_promote_pages == 0U) {
            return res;
        }

        const uint64_t bpt_warm = dtq_bytes_per_token_warm_turbo3(req_.geometry.head_dim);
        std::vector<QuestPromotedPage> candidates;

        for (const auto& pg : hs.pages) {
            if (pg.desc.tier != CascadeTier::ColdQuestPinnedRam || !pg.desc.has_quest_bounds) {
                continue;
            }
            ++res.cold_pages_scanned;
            const double score = compute_quest_upper_bound(query, pg.k_min, pg.k_max);
            if (std::isfinite(score) && score >= adaptive_threshold) {
                const uint64_t xfer = duo_turbo_quest_detail::saturating_mul_u64(
                    static_cast<uint64_t>(pg.desc.token_count), bpt_warm);
                candidates.push_back(QuestPromotedPage{pg.desc.page_id, score, xfer});
            }
        }

        std::sort(candidates.begin(), candidates.end(),
                  [](const QuestPromotedPage& a, const QuestPromotedPage& b) {
                      if (a.quest_score != b.quest_score) {
                          return a.quest_score > b.quest_score;
                      }
                      return a.page_id < b.page_id;
                  });

        if (candidates.size() > static_cast<std::size_t>(max_promote_pages)) {
            candidates.resize(static_cast<std::size_t>(max_promote_pages));
        }

        for (const auto& c : candidates) {
            res.total_gather_bytes =
                duo_turbo_quest_detail::saturating_add_u64(res.total_gather_bytes,
                                                           c.transfer_bytes);
        }
        res.promoted_pages = std::move(candidates);
        return res;
    }

 private:
    struct PageRecord {
        CascadePageDescriptor desc{};
        std::vector<float> k_min;
        std::vector<float> k_max;
    };

    struct HeadState {
        CascadeHeadRole role = CascadeHeadRole::Streaming;
        double gate_score    = 0.0;
        std::vector<PageRecord> pages;
    };

    bool in_bounds_head(uint32_t layer, uint32_t head) const noexcept {
        return layer < req_.geometry.num_layers && head < req_.geometry.num_kv_heads;
    }

    std::size_t head_index(uint32_t layer, uint32_t head) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(req_.geometry.num_kv_heads) +
               static_cast<std::size_t>(head);
    }

    static PageRecord& find_or_create_page(HeadState& hs, uint32_t page_id) {
        for (auto& pg : hs.pages) {
            if (pg.desc.page_id == page_id) {
                return pg;
            }
        }
        PageRecord rec{};
        rec.desc.page_id = page_id;
        hs.pages.push_back(std::move(rec));
        return hs.pages.back();
    }

    CascadeBudgetRequest req_{};
    CascadeBudgetPlan plan_{};
    std::vector<HeadState> heads_;
    bool valid_        = false;
    bool fp8_rejected_ = false;
};

}  // namespace strata::core
