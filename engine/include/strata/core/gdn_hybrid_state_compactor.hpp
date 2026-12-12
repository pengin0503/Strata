#pragma once
// engine/include/strata/core/gdn_hybrid_state_compactor.hpp
//
// Pack 22 Lane 6 (Track B: NOVEL ORIGINAL TECHNIQUE #8):
// GDN-Hybrid-State-Compactor: DeltaNet/GDN O(1) Linear-State + Softmax-KV
// Asymmetric VRAM Budget Optimizer.
//
// Problem:
//   Hybrid architectures such as Strata-Mix / Qwen3.5 combine a majority of
//   Gated DeltaNet (GDN) linear-recurrence layers (O(1) fixed recurrent state
//   regardless of sequence length) with a minority of Full Softmax Attention
//   layers (O(N) growing KV cache). Uniform per-layer VRAM budgets waste most
//   VRAM on GDN layers and starve Softmax layers at 192K-1M context.
//
// Novel Solution (GDN-Hybrid-State-Compactor):
//   - Classifies every layer as GdnLinearRecurrence vs FullSoftmaxAttention.
//   - Pins 100% of GDN O(1) recurrent states (d_k * d_v per head + conv state)
//     at full FP32/BF16 inside RX 7800 XT VRAM/MALL (GDN Linear-Only Guard).
//   - Donates 100% of remaining KV VRAM (primary RX 7800 XT gfx1101 + optional
//     secondary RTX 3060 sm_86 VRAM) exclusively to the minority Full Softmax
//     layers, yielding ~3.5x-4.0x longer VRAM-resident context on 3:1 hybrids.
//
// Hard Invariants:
//   1. GDN Linear-Only Guard: NEVER quantize GDN recurrent state below BF16/FP32
//      and NEVER apply Softmax KV eviction to GDN layers.
//   2. Strict FP8 ban: STRATA_KV_FP8 == 0 (compile-time & runtime guard).
//   3. 0-SSD PASS: verifies full VRAM residency with zero SSD spill.
//   4. Dynamic env toggle: STRATA_GDN_HYBRID_COMPACTOR read on every call
//      (NEVER static-const cached; default OFF).
//
// Header-only C++20 in namespace strata::core (zero external dependencies).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "STRATA_KV_FP8 must be 0: FP8 KV cache is strictly forbidden.");

namespace strata::core {

inline constexpr const char* kEnvGdnHybridCompactor = "STRATA_GDN_HYBRID_COMPACTOR";
inline constexpr const char* kEnvGdnHybridKvFp8 = "STRATA_KV_FP8";

// Hardware reference constants for RX 7800 XT (gfx1101) + optional RTX 3060 (sm_86).
inline constexpr std::uint64_t kGdnCompactorRx7800XtTotalVramBytes = 16ULL << 30;  // 16 GiB
inline constexpr std::uint64_t kGdnCompactorRx7800XtSafeCapBytes = 14848ULL << 20; // 14.5 GiB
inline constexpr std::uint64_t kGdnCompactorRtx3060TotalVramBytes = 12ULL << 30;   // 12 GiB
inline constexpr std::uint64_t kGdnCompactorRtx3060SafeCapBytes = 11264ULL << 20;  // 11.0 GiB

namespace gdn_compactor_detail {

inline bool ascii_iequals(const char* a, const char* b) noexcept {
    if (a == nullptr || b == nullptr) {
        return false;
    }
    while (*a != '\0' && *b != '\0') {
        const unsigned char ca = static_cast<unsigned char>(*a);
        const unsigned char cb = static_cast<unsigned char>(*b);
        if (std::tolower(ca) != std::tolower(cb)) {
            return false;
        }
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

inline bool checked_add_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a > std::numeric_limits<std::uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool checked_mul_u64(std::uint64_t a, std::uint64_t b, std::uint64_t& out) noexcept {
    if (a == 0 || b == 0) {
        out = 0;
        return true;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return false;
    }
    out = a * b;
    return true;
}

inline std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    if (den == 0 || num == 0) {
        return 0;
    }
    return 1ULL + ((num - 1ULL) / den);
}

}  // namespace gdn_compactor_detail

// Returns true iff STRATA_KV_FP8 is unset or explicitly disabled ("", "0", "false", "off", "no").
inline bool gdn_hybrid_fp8_invariant_ok() noexcept {
    const char* v = opt::detail::read_env_cstr(kEnvGdnHybridKvFp8);
    if (v == nullptr || v[0] == '\0') {
        return true;
    }
    return gdn_compactor_detail::ascii_iequals(v, "0") ||
           gdn_compactor_detail::ascii_iequals(v, "false") ||
           gdn_compactor_detail::ascii_iequals(v, "off") ||
           gdn_compactor_detail::ascii_iequals(v, "no");
}

// Dynamic env toggle: reads STRATA_GDN_HYBRID_COMPACTOR on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables, and strictly requires STRATA_KV_FP8 == 0.
inline bool gdn_hybrid_compactor_enabled() noexcept {
    if (!gdn_hybrid_fp8_invariant_ok()) {
        return false;
    }
    return env_flag_enabled(kEnvGdnHybridCompactor);
}

enum class LayerAttentionKind : std::uint8_t {
    GdnLinearRecurrence = 0,  // Gated DeltaNet O(1) linear recurrence layer
    FullSoftmaxAttention = 1  // Full Softmax Attention O(N) KV-cache layer
};

enum class GdnStatePrecision : std::uint8_t {
    FP32 = 0,           // 4 B/elem (preferred, MALL-pinned)
    BF16 = 1,           // 2 B/elem (minimum allowed by GDN Linear-Only Guard)
    FP16_Rejected = 2,  // Rejected: narrow exponent range destabilizes linear recurrence
    FP8_Rejected = 3,   // Rejected: violates STRATA_KV_FP8 == 0 & GDN Linear-Only Guard
    Q8_0_Rejected = 4,  // Rejected: low-bit quantization forbidden for GDN recurrent state
    Q4_Rejected = 5     // Rejected: low-bit quantization forbidden for GDN recurrent state
};

enum class SoftmaxKvPrecision : std::uint8_t {
    K8V4 = 0,           // Asymmetric K=Q8_0, V=4-bit with per-group FP16 scales
    Q8_0 = 1,           // Symmetric 8-bit K & V with per-group FP16 scales
    FP16 = 2,           // Full FP16 K & V (2 B/elem each)
    FP8_Forbidden = 3   // Strictly forbidden (STRATA_KV_FP8 == 0)
};

enum class GdnCompactorStatus : std::uint8_t {
    Ok = 0,
    InvalidConfig = 1,
    NonFiniteInput = 2,
    OverflowDetected = 3,
    Fp8Forbidden = 4,
    GdnLinearGuardViolation = 5,
    InsufficientVramForGdnStates = 6,
    InsufficientVramForTargetContext = 7
};

enum class GdnPlacementTier : std::uint8_t {
    Rx7800XtMallPinned = 0,  // Fits inside RX 7800 XT 64 MiB RDNA 3 MALL (Infinity Cache)
    Rx7800XtVramPinned = 1,  // Pinned inside RX 7800 XT primary GDDR6 VRAM
    DualGpuVramSplit = 2,    // Spans RX 7800 XT primary + RTX 3060 sm_86 secondary VRAM
    Unplaced = 3
};

inline constexpr bool gdn_state_precision_is_valid(GdnStatePrecision prec) noexcept {
    return prec == GdnStatePrecision::FP32 || prec == GdnStatePrecision::BF16;
}

inline constexpr bool gdn_state_precision_is_fp8(GdnStatePrecision prec) noexcept {
    return prec == GdnStatePrecision::FP8_Rejected;
}

inline constexpr std::uint64_t gdn_state_element_bytes(GdnStatePrecision prec) noexcept {
    switch (prec) {
        case GdnStatePrecision::FP32:
            return 4ULL;
        case GdnStatePrecision::BF16:
            return 2ULL;
        default:
            return 0ULL;
    }
}

inline constexpr bool softmax_kv_precision_is_valid(SoftmaxKvPrecision prec) noexcept {
    return prec == SoftmaxKvPrecision::K8V4 ||
           prec == SoftmaxKvPrecision::Q8_0 ||
           prec == SoftmaxKvPrecision::FP16;
}

inline constexpr bool softmax_kv_precision_is_fp8(SoftmaxKvPrecision prec) noexcept {
    return prec == SoftmaxKvPrecision::FP8_Forbidden;
}

struct GdnLayerDescriptor {
    std::uint32_t layer_index = 0;
    LayerAttentionKind kind = LayerAttentionKind::GdnLinearRecurrence;
    // Must remain false for GdnLinearRecurrence; setting true triggers GdnLinearGuardViolation.
    bool eviction_requested = false;
};

struct GdnHybridModelConfig {
    std::vector<GdnLayerDescriptor> layers{};

    // GDN O(1) recurrent state geometry per layer:
    //   Recurrent matrix: gdn_num_heads * gdn_head_dim_k * gdn_head_dim_v
    //   Short conv state: gdn_conv_channels * (gdn_conv_kernel - 1)
    std::uint32_t gdn_num_heads = 32;
    std::uint32_t gdn_head_dim_k = 128;
    std::uint32_t gdn_head_dim_v = 128;
    std::uint32_t gdn_conv_channels = 8192;
    std::uint32_t gdn_conv_kernel = 4;
    GdnStatePrecision gdn_state_precision = GdnStatePrecision::FP32;

    // Full Softmax Attention O(N) KV-cache geometry per layer:
    std::uint32_t softmax_num_kv_heads = 2;
    std::uint32_t softmax_head_dim = 256;
    SoftmaxKvPrecision softmax_kv_precision = SoftmaxKvPrecision::K8V4;
    std::uint32_t kv_quant_group_size = 32;

    // Sequence / batch & eviction policy:
    std::uint32_t batch_size = 1;
    std::uint64_t target_context_tokens = 196608ULL;  // 192K default
    bool allow_softmax_kv_eviction = false;
    // Hard invariant: must ALWAYS be false (never evict GDN recurrent state).
    bool allow_gdn_eviction = false;
};

struct GdnHardwareVramBudget {
    std::uint64_t primary_vram_total_bytes = kGdnCompactorRx7800XtSafeCapBytes;
    std::uint64_t primary_vram_reserved_bytes = 0ULL;
    std::uint64_t primary_mall_bytes = kRdna3MallBytes;  // 64 MiB Infinity Cache

    bool enable_secondary_gpu = false;
    std::uint64_t secondary_vram_total_bytes = 0ULL;     // Optional RTX 3060 sm_86
    std::uint64_t secondary_vram_reserved_bytes = 0ULL;

    // Optional fractional headroom reserve in [0.0, 0.5) applied to available KV VRAM.
    double safety_headroom_ratio = 0.0;
};

struct GdnLayerAllocation {
    std::uint32_t layer_index = 0;
    LayerAttentionKind kind = LayerAttentionKind::GdnLinearRecurrence;
    GdnPlacementTier placement = GdnPlacementTier::Unplaced;
    std::uint64_t pinned_state_bytes = 0ULL;
    std::uint64_t kv_budget_bytes = 0ULL;
    std::uint64_t primary_gpu_bytes = 0ULL;
    std::uint64_t secondary_gpu_bytes = 0ULL;
    bool eviction_allowed = false;
};

struct GdnCompactionPlan {
    GdnCompactorStatus status = GdnCompactorStatus::InvalidConfig;
    bool gdn_linear_guard_ok = false;
    bool fp8_invariant_ok = false;
    bool zero_ssd_pass = false;
    bool gdn_fits_in_mall = false;

    std::uint32_t total_layers = 0;
    std::uint32_t gdn_layer_count = 0;
    std::uint32_t softmax_layer_count = 0;

    std::uint64_t gdn_state_bytes_per_layer = 0ULL;
    std::uint64_t total_gdn_state_bytes = 0ULL;

    std::uint64_t primary_available_kv_vram_bytes = 0ULL;
    std::uint64_t secondary_available_kv_vram_bytes = 0ULL;
    std::uint64_t total_available_kv_vram_bytes = 0ULL;

    std::uint64_t donated_softmax_vram_bytes = 0ULL;
    std::uint64_t per_softmax_layer_vram_bytes = 0ULL;
    std::uint64_t uniform_per_layer_vram_bytes = 0ULL;

    std::uint64_t softmax_kv_bytes_per_token_per_layer = 0ULL;
    std::uint64_t softmax_kv_bytes_per_token_total = 0ULL;

    std::uint64_t uniform_max_context_tokens = 0ULL;
    std::uint64_t compacted_max_context_tokens = 0ULL;
    double context_capacity_multiplier = 0.0;

    std::uint64_t target_context_required_bytes = 0ULL;
    std::uint64_t ssd_spill_bytes = 0ULL;

    GdnPlacementTier gdn_placement = GdnPlacementTier::Unplaced;
    GdnPlacementTier softmax_placement = GdnPlacementTier::Unplaced;

    std::vector<GdnLayerAllocation> layer_allocations{};
};

class GdnHybridStateCompactor {
public:
    // Helper: builds a periodic hybrid layer schedule (e.g., 40 layers, period 4 ->
    // 30 GDN + 10 Full Softmax at indices 3, 7, 11, ..., 39, matching Strata-Mix / Qwen3.5).
    static std::vector<GdnLayerDescriptor> make_periodic_hybrid_layers(
        std::uint32_t total_layers,
        std::uint32_t softmax_period) {
        std::vector<GdnLayerDescriptor> out;
        out.reserve(total_layers);
        for (std::uint32_t i = 0; i < total_layers; ++i) {
            GdnLayerDescriptor desc;
            desc.layer_index = i;
            if (softmax_period > 0 && ((i + 1u) % softmax_period == 0u)) {
                desc.kind = LayerAttentionKind::FullSoftmaxAttention;
            } else {
                desc.kind = LayerAttentionKind::GdnLinearRecurrence;
            }
            desc.eviction_requested = false;
            out.push_back(desc);
        }
        return out;
    }

    static std::vector<GdnLayerDescriptor> make_all_gdn_layers(std::uint32_t total_layers) {
        return make_periodic_hybrid_layers(total_layers, 0u);
    }

    static std::vector<GdnLayerDescriptor> make_all_softmax_layers(std::uint32_t total_layers) {
        return make_periodic_hybrid_layers(total_layers, 1u);
    }

    // Computes exact O(1) recurrent + conv state size (bytes) for one GDN layer.
    // Returns false on invalid precision or 64-bit overflow.
    static bool compute_gdn_state_bytes_per_layer(
        const GdnHybridModelConfig& cfg,
        std::uint64_t& out_bytes) noexcept {
        out_bytes = 0ULL;
        if (!gdn_state_precision_is_valid(cfg.gdn_state_precision)) {
            return false;
        }
        if (cfg.batch_size == 0u || cfg.gdn_num_heads == 0u ||
            cfg.gdn_head_dim_k == 0u || cfg.gdn_head_dim_v == 0u) {
            return false;
        }

        const std::uint64_t elem_bytes = gdn_state_element_bytes(cfg.gdn_state_precision);
        std::uint64_t hk = 0ULL;
        std::uint64_t rec_elems = 0ULL;
        if (!gdn_compactor_detail::checked_mul_u64(cfg.gdn_num_heads, cfg.gdn_head_dim_k, hk) ||
            !gdn_compactor_detail::checked_mul_u64(hk, cfg.gdn_head_dim_v, rec_elems)) {
            return false;
        }

        std::uint64_t conv_elems = 0ULL;
        if (cfg.gdn_conv_channels > 0u && cfg.gdn_conv_kernel > 1u) {
            if (!gdn_compactor_detail::checked_mul_u64(
                    cfg.gdn_conv_channels,
                    static_cast<std::uint64_t>(cfg.gdn_conv_kernel - 1u),
                    conv_elems)) {
                return false;
            }
        }

        std::uint64_t total_elems = 0ULL;
        std::uint64_t per_seq_bytes = 0ULL;
        std::uint64_t batch_bytes = 0ULL;
        if (!gdn_compactor_detail::checked_add_u64(rec_elems, conv_elems, total_elems) ||
            !gdn_compactor_detail::checked_mul_u64(total_elems, elem_bytes, per_seq_bytes) ||
            !gdn_compactor_detail::checked_mul_u64(per_seq_bytes, cfg.batch_size, batch_bytes)) {
            return false;
        }

        out_bytes = batch_bytes;
        return true;
    }

    // Computes exact Softmax KV bytes per token for one Full Softmax layer across batch_size.
    // Returns false on invalid/FP8 precision, zero dims, or 64-bit overflow.
    static bool compute_softmax_kv_bytes_per_token_per_layer(
        const GdnHybridModelConfig& cfg,
        std::uint64_t& out_bytes) noexcept {
        out_bytes = 0ULL;
        if (!softmax_kv_precision_is_valid(cfg.softmax_kv_precision)) {
            return false;
        }
        if (cfg.batch_size == 0u || cfg.softmax_num_kv_heads == 0u ||
            cfg.softmax_head_dim == 0u) {
            return false;
        }

        std::uint64_t elems = 0ULL;
        if (!gdn_compactor_detail::checked_mul_u64(
                cfg.softmax_num_kv_heads, cfg.softmax_head_dim, elems)) {
            return false;
        }

        std::uint64_t per_seq_bytes = 0ULL;
        switch (cfg.softmax_kv_precision) {
            case SoftmaxKvPrecision::FP16: {
                // K (FP16, 2 B/elem) + V (FP16, 2 B/elem) = 4 B/elem
                if (!gdn_compactor_detail::checked_mul_u64(elems, 4ULL, per_seq_bytes)) {
                    return false;
                }
                break;
            }
            case SoftmaxKvPrecision::Q8_0: {
                if (cfg.kv_quant_group_size == 0u) {
                    return false;
                }
                const std::uint64_t groups =
                    gdn_compactor_detail::ceil_div_u64(elems, cfg.kv_quant_group_size);
                std::uint64_t scale_bytes = 0ULL;
                std::uint64_t one_tensor = 0ULL;
                if (!gdn_compactor_detail::checked_mul_u64(groups, 2ULL, scale_bytes) ||
                    !gdn_compactor_detail::checked_add_u64(elems, scale_bytes, one_tensor) ||
                    !gdn_compactor_detail::checked_mul_u64(one_tensor, 2ULL, per_seq_bytes)) {
                    return false;
                }
                break;
            }
            case SoftmaxKvPrecision::K8V4: {
                if (cfg.kv_quant_group_size == 0u) {
                    return false;
                }
                const std::uint64_t groups =
                    gdn_compactor_detail::ceil_div_u64(elems, cfg.kv_quant_group_size);
                const std::uint64_t v_packed = gdn_compactor_detail::ceil_div_u64(elems, 2ULL);
                std::uint64_t scale_bytes = 0ULL;
                std::uint64_t k_bytes = 0ULL;
                std::uint64_t v_bytes = 0ULL;
                if (!gdn_compactor_detail::checked_mul_u64(groups, 2ULL, scale_bytes) ||
                    !gdn_compactor_detail::checked_add_u64(elems, scale_bytes, k_bytes) ||
                    !gdn_compactor_detail::checked_add_u64(v_packed, scale_bytes, v_bytes) ||
                    !gdn_compactor_detail::checked_add_u64(k_bytes, v_bytes, per_seq_bytes)) {
                    return false;
                }
                break;
            }
            case SoftmaxKvPrecision::FP8_Forbidden:
            default:
                return false;
        }

        std::uint64_t batch_bytes = 0ULL;
        if (!gdn_compactor_detail::checked_mul_u64(per_seq_bytes, cfg.batch_size, batch_bytes)) {
            return false;
        }

        out_bytes = batch_bytes;
        return true;
    }

    // Core planner: classifies layers, enforces GDN Linear-Only Guard & STRATA_KV_FP8 == 0,
    // pins 100% of GDN states in RX 7800 XT VRAM/MALL, and donates 100% of remaining KV VRAM
    // exclusively to Full Softmax layers.
    static GdnCompactionPlan plan(
        const GdnHybridModelConfig& cfg,
        const GdnHardwareVramBudget& hw) {
        GdnCompactionPlan result{};
        result.fp8_invariant_ok = gdn_hybrid_fp8_invariant_ok() &&
                                  !softmax_kv_precision_is_fp8(cfg.softmax_kv_precision) &&
                                  !gdn_state_precision_is_fp8(cfg.gdn_state_precision);

        // 1. Strict FP8 rejection (STRATA_KV_FP8 == 0).
        if (!result.fp8_invariant_ok) {
            result.status = GdnCompactorStatus::Fp8Forbidden;
            result.gdn_linear_guard_ok = false;
            result.zero_ssd_pass = false;
            return result;
        }

        // 2. Validate finite floating-point inputs and headroom bounds.
        if (!std::isfinite(hw.safety_headroom_ratio)) {
            result.status = GdnCompactorStatus::NonFiniteInput;
            return result;
        }
        if (hw.safety_headroom_ratio < 0.0 || hw.safety_headroom_ratio >= 0.5) {
            result.status = GdnCompactorStatus::InvalidConfig;
            return result;
        }

        // 3. Validate layer schedule & batch size.
        if (cfg.layers.empty() || cfg.batch_size == 0u) {
            result.status = GdnCompactorStatus::InvalidConfig;
            return result;
        }

        std::uint32_t gdn_count = 0u;
        std::uint32_t softmax_count = 0u;
        bool gdn_eviction_requested = cfg.allow_gdn_eviction;

        for (const auto& layer : cfg.layers) {
            if (layer.kind == LayerAttentionKind::GdnLinearRecurrence) {
                ++gdn_count;
                if (layer.eviction_requested) {
                    gdn_eviction_requested = true;
                }
            } else if (layer.kind == LayerAttentionKind::FullSoftmaxAttention) {
                ++softmax_count;
            } else {
                result.status = GdnCompactorStatus::InvalidConfig;
                return result;
            }
        }

        result.total_layers = static_cast<std::uint32_t>(cfg.layers.size());
        result.gdn_layer_count = gdn_count;
        result.softmax_layer_count = softmax_count;

        // 4. Enforce GDN Linear-Only Guard:
        //    - Never quantize GDN recurrent state below BF16/FP32.
        //    - Never apply Softmax KV eviction to GDN layers.
        if (gdn_count > 0u) {
            if (!gdn_state_precision_is_valid(cfg.gdn_state_precision) || gdn_eviction_requested) {
                result.status = GdnCompactorStatus::GdnLinearGuardViolation;
                result.gdn_linear_guard_ok = false;
                result.zero_ssd_pass = false;
                return result;
            }
        } else if (gdn_eviction_requested) {
            result.status = GdnCompactorStatus::GdnLinearGuardViolation;
            result.gdn_linear_guard_ok = false;
            result.zero_ssd_pass = false;
            return result;
        }
        result.gdn_linear_guard_ok = true;

        // 5. Compute per-layer and total GDN O(1) recurrent state bytes.
        if (gdn_count > 0u) {
            std::uint64_t per_layer_gdn = 0ULL;
            if (!compute_gdn_state_bytes_per_layer(cfg, per_layer_gdn)) {
                result.status = (cfg.gdn_num_heads == 0u || cfg.gdn_head_dim_k == 0u ||
                                 cfg.gdn_head_dim_v == 0u)
                                    ? GdnCompactorStatus::InvalidConfig
                                    : GdnCompactorStatus::OverflowDetected;
                return result;
            }
            std::uint64_t total_gdn = 0ULL;
            if (!gdn_compactor_detail::checked_mul_u64(per_layer_gdn, gdn_count, total_gdn)) {
                result.status = GdnCompactorStatus::OverflowDetected;
                return result;
            }
            result.gdn_state_bytes_per_layer = per_layer_gdn;
            result.total_gdn_state_bytes = total_gdn;
        }

        // 6. Compute Softmax KV bytes per token (per layer & total).
        if (softmax_count > 0u) {
            if (!softmax_kv_precision_is_valid(cfg.softmax_kv_precision)) {
                result.status = GdnCompactorStatus::InvalidConfig;
                return result;
            }
            std::uint64_t per_tok_layer = 0ULL;
            if (!compute_softmax_kv_bytes_per_token_per_layer(cfg, per_tok_layer)) {
                result.status = (cfg.softmax_num_kv_heads == 0u || cfg.softmax_head_dim == 0u ||
                                 ((cfg.softmax_kv_precision == SoftmaxKvPrecision::K8V4 ||
                                   cfg.softmax_kv_precision == SoftmaxKvPrecision::Q8_0) &&
                                  cfg.kv_quant_group_size == 0u))
                                    ? GdnCompactorStatus::InvalidConfig
                                    : GdnCompactorStatus::OverflowDetected;
                return result;
            }
            std::uint64_t per_tok_total = 0ULL;
            if (!gdn_compactor_detail::checked_mul_u64(
                    per_tok_layer, softmax_count, per_tok_total)) {
                result.status = GdnCompactorStatus::OverflowDetected;
                return result;
            }
            result.softmax_kv_bytes_per_token_per_layer = per_tok_layer;
            result.softmax_kv_bytes_per_token_total = per_tok_total;
        }

        // 7. Compute available KV VRAM on primary (RX 7800 XT) & optional secondary (RTX 3060).
        auto apply_headroom = [ratio = hw.safety_headroom_ratio](std::uint64_t raw_bytes) noexcept -> std::uint64_t {
            if (raw_bytes == 0ULL || ratio <= 0.0) {
                return raw_bytes;
            }
            constexpr double kTwoPow64 = 18446744073709551616.0;
            const double keep = 1.0 - ratio;
            const double scaled = std::floor(static_cast<double>(raw_bytes) * keep);
            if (!std::isfinite(scaled) || scaled <= 0.0) {
                return 0ULL;
            }
            if (scaled >= kTwoPow64) {
                return raw_bytes;
            }
            const std::uint64_t kept = static_cast<std::uint64_t>(scaled);
            return std::min(kept, raw_bytes);
        };

        const std::uint64_t primary_raw =
            (hw.primary_vram_total_bytes > hw.primary_vram_reserved_bytes)
                ? (hw.primary_vram_total_bytes - hw.primary_vram_reserved_bytes)
                : 0ULL;
        const std::uint64_t secondary_raw =
            (hw.enable_secondary_gpu &&
             hw.secondary_vram_total_bytes > hw.secondary_vram_reserved_bytes)
                ? (hw.secondary_vram_total_bytes - hw.secondary_vram_reserved_bytes)
                : 0ULL;

        result.primary_available_kv_vram_bytes = apply_headroom(primary_raw);
        result.secondary_available_kv_vram_bytes = apply_headroom(secondary_raw);

        if (!gdn_compactor_detail::checked_add_u64(
                result.primary_available_kv_vram_bytes,
                result.secondary_available_kv_vram_bytes,
                result.total_available_kv_vram_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.uniform_per_layer_vram_bytes =
            result.total_available_kv_vram_bytes / result.total_layers;

        // 8. Pin 100% of GDN recurrent states on primary GPU (RX 7800 XT VRAM / MALL).
        if (result.total_gdn_state_bytes > result.primary_available_kv_vram_bytes) {
            result.status = GdnCompactorStatus::InsufficientVramForGdnStates;
            result.ssd_spill_bytes =
                result.total_gdn_state_bytes - result.primary_available_kv_vram_bytes;
            result.zero_ssd_pass = false;
            return result;
        }

        result.gdn_fits_in_mall = (result.total_gdn_state_bytes <= hw.primary_mall_bytes);
        if (gdn_count > 0u) {
            result.gdn_placement = result.gdn_fits_in_mall
                                       ? GdnPlacementTier::Rx7800XtMallPinned
                                       : GdnPlacementTier::Rx7800XtVramPinned;
        } else {
            result.gdn_placement = GdnPlacementTier::Unplaced;
        }

        const std::uint64_t primary_remaining_for_softmax =
            result.primary_available_kv_vram_bytes - result.total_gdn_state_bytes;

        // 9. Handle All-GDN edge case (0 Softmax layers -> O(1) memory for any context).
        if (softmax_count == 0u) {
            result.donated_softmax_vram_bytes = 0ULL;
            result.per_softmax_layer_vram_bytes = 0ULL;
            result.uniform_max_context_tokens = std::numeric_limits<std::uint64_t>::max();
            result.compacted_max_context_tokens = std::numeric_limits<std::uint64_t>::max();
            result.context_capacity_multiplier = 1.0;
            result.target_context_required_bytes = result.total_gdn_state_bytes;
            result.ssd_spill_bytes = 0ULL;
            result.zero_ssd_pass = true;
            result.softmax_placement = GdnPlacementTier::Unplaced;

            result.layer_allocations.reserve(cfg.layers.size());
            for (const auto& layer : cfg.layers) {
                GdnLayerAllocation alloc{};
                alloc.layer_index = layer.layer_index;
                alloc.kind = LayerAttentionKind::GdnLinearRecurrence;
                alloc.placement = result.gdn_placement;
                alloc.pinned_state_bytes = result.gdn_state_bytes_per_layer;
                alloc.kv_budget_bytes = 0ULL;
                alloc.primary_gpu_bytes = result.gdn_state_bytes_per_layer;
                alloc.secondary_gpu_bytes = 0ULL;
                alloc.eviction_allowed = false;
                result.layer_allocations.push_back(alloc);
            }

            result.status = GdnCompactorStatus::Ok;
            return result;
        }

        // 10. Donate 100% of remaining VRAM (primary + secondary) exclusively to Softmax layers.
        if (!gdn_compactor_detail::checked_add_u64(
                primary_remaining_for_softmax,
                result.secondary_available_kv_vram_bytes,
                result.donated_softmax_vram_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        result.per_softmax_layer_vram_bytes =
            result.donated_softmax_vram_bytes / softmax_count;

        result.uniform_max_context_tokens =
            result.uniform_per_layer_vram_bytes / result.softmax_kv_bytes_per_token_per_layer;
        result.compacted_max_context_tokens =
            result.per_softmax_layer_vram_bytes / result.softmax_kv_bytes_per_token_per_layer;

        if (result.uniform_max_context_tokens > 0ULL) {
            result.context_capacity_multiplier =
                static_cast<double>(result.compacted_max_context_tokens) /
                static_cast<double>(result.uniform_max_context_tokens);
        } else if (result.compacted_max_context_tokens > 0ULL) {
            result.context_capacity_multiplier =
                static_cast<double>(result.total_layers) /
                static_cast<double>(softmax_count);
        } else {
            result.context_capacity_multiplier = 1.0;
        }

        // 11. Compute target context requirement and verify 0-SSD PASS.
        std::uint64_t target_softmax_bytes = 0ULL;
        if (!gdn_compactor_detail::checked_mul_u64(
                cfg.target_context_tokens,
                result.softmax_kv_bytes_per_token_total,
                target_softmax_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }
        if (!gdn_compactor_detail::checked_add_u64(
                result.total_gdn_state_bytes,
                target_softmax_bytes,
                result.target_context_required_bytes)) {
            result.status = GdnCompactorStatus::OverflowDetected;
            return result;
        }

        const bool uses_secondary = (result.secondary_available_kv_vram_bytes > 0ULL);
        result.softmax_placement = uses_secondary
                                       ? GdnPlacementTier::DualGpuVramSplit
                                       : GdnPlacementTier::Rx7800XtVramPinned;

        // Per-layer Softmax split across primary & secondary GPUs.
        // When (primary_rem + secondary_rem) >= softmax_count, (A + B) / N equals
        // (A / N) + (B / N) + 1; distribute the extra byte from primary_rem first
        // and secondary_rem next so every Softmax layer satisfies
        // primary_gpu_bytes + secondary_gpu_bytes == kv_budget_bytes without
        // exceeding either GPU's available VRAM.
        const std::uint64_t primary_per_softmax = primary_remaining_for_softmax / softmax_count;
        const std::uint64_t primary_rem = primary_remaining_for_softmax % softmax_count;
        const std::uint64_t secondary_per_softmax =
            result.secondary_available_kv_vram_bytes / softmax_count;
        const bool need_carry_byte =
            (primary_per_softmax + secondary_per_softmax < result.per_softmax_layer_vram_bytes);

        result.layer_allocations.reserve(cfg.layers.size());
        std::uint32_t softmax_seen = 0u;
        for (const auto& layer : cfg.layers) {
            GdnLayerAllocation alloc{};
            alloc.layer_index = layer.layer_index;
            alloc.kind = layer.kind;
            if (layer.kind == LayerAttentionKind::GdnLinearRecurrence) {
                alloc.placement = result.gdn_placement;
                alloc.pinned_state_bytes = result.gdn_state_bytes_per_layer;
                alloc.kv_budget_bytes = 0ULL;
                alloc.primary_gpu_bytes = result.gdn_state_bytes_per_layer;
                alloc.secondary_gpu_bytes = 0ULL;
                alloc.eviction_allowed = false;  // Hard invariant: never evict GDN state.
            } else {
                alloc.placement = result.softmax_placement;
                alloc.pinned_state_bytes = 0ULL;
                alloc.kv_budget_bytes = result.per_softmax_layer_vram_bytes;
                std::uint64_t p_bytes = primary_per_softmax;
                std::uint64_t s_bytes = secondary_per_softmax;
                if (need_carry_byte) {
                    if (softmax_seen < primary_rem) {
                        ++p_bytes;
                    } else {
                        ++s_bytes;
                    }
                }
                alloc.primary_gpu_bytes = p_bytes;
                alloc.secondary_gpu_bytes = s_bytes;
                alloc.eviction_allowed = cfg.allow_softmax_kv_eviction;
                ++softmax_seen;
            }
            result.layer_allocations.push_back(alloc);
        }

        if (cfg.target_context_tokens <= result.compacted_max_context_tokens &&
            target_softmax_bytes <= result.donated_softmax_vram_bytes) {
            result.ssd_spill_bytes = 0ULL;
            result.zero_ssd_pass = true;
            result.status = GdnCompactorStatus::Ok;
        } else {
            result.ssd_spill_bytes =
                (target_softmax_bytes > result.donated_softmax_vram_bytes)
                    ? (target_softmax_bytes - result.donated_softmax_vram_bytes)
                    : 1ULL;
            result.zero_ssd_pass = false;
            result.status = GdnCompactorStatus::InsufficientVramForTargetContext;
        }

        return result;
    }
};

}  // namespace strata::core
