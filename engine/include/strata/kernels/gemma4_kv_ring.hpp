#ifndef STRATA_KERNELS_GEMMA4_KV_RING_HPP
#define STRATA_KERNELS_GEMMA4_KV_RING_HPP

// Opt-in Gemma 4 (26B-A4B MoE, 12B Unified, E4B, E2B) KV Ring, Compact Global K=V Cache,
// and E4B/E2B Cross-Layer KV Sharing.
// Activation: STRATA_GEMMA4_KV_RING=1 (default OFF; zero impact on existing models)
//
// Grounded in:
//   - google/gemma-4-26B-A4B-it config.json (30L: 25 SWA-1024 + 5 Global, k_eq_v=true)
//   - google/gemma-4-12B-it config.json (48L: 40 SWA-1024 + 8 Global, k_eq_v=true)
//   - google/gemma-4-E4B config.json (42L: 35 SWA-512 + 7 Global, 18 shared -> 20S+4G, PLE=256)
//   - google/gemma-4-E2B config.json (35L: 28 SWA-512 + 7 Global, 4:1, 20 shared -> 12S+3G, PLE=256)
//   - vLLM RFC #68778 / arXiv:2611.23035 (-37.5% compact 640-value K=V row)
//   - RDNA 3 (gfx1101, 64 KB LDS) chunked QK+PV head_dim=512 tile (KC=64, TILE=32)

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "strata/common/rx7800xt_kv_tiered_pager.hpp"
#include "strata/common/photon_r_kv_cleanroom.hpp"

namespace strata {
namespace kernels {
namespace gemma4 {

inline bool is_gemma4_kv_ring_enabled() noexcept {
    const char* env = std::getenv("STRATA_GEMMA4_KV_RING");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

struct Gemma4Geometry {
    uint32_t n_layer;
    uint32_t swa_period;          // Global layer every swa_period layers (1-indexed: 6 for 5:1, 5 for 4:1)
    uint32_t swa_window;          // 1024 (26B/12B), 512 (E4B/E2B)
    uint32_t n_embd;
    uint32_t n_ff_dense;
    uint32_t n_expert;            // 128 for 26B-A4B, 0 for dense variants
    uint32_t n_expert_used;       // 8 for 26B-A4B, 0 for dense variants
    uint32_t n_ff_exp;            // 704 for 26B-A4B, 0 for dense variants
    uint32_t n_head;
    uint32_t n_head_kv_swa;
    uint32_t n_head_kv_global;
    uint32_t head_dim_swa;        // 256
    uint32_t head_dim_global;     // 512
    uint32_t global_rot_dim;      // 128 (p=0.25 of 512)
    uint32_t global_unrot_dim;    // 384 (0.75 of 512)
    float rope_theta_swa;         // 10000.0f
    float rope_theta_global;      // 1000000.0f
    float kq_scale;               // 1.0f
    float final_logit_softcap;    // 30.0f
    bool k_eq_v_global;           // true for 26B-A4B & 12B Unified; false for E4B & E2B
    uint32_t n_kv_shared_layers = 0;  // 0 (26B/12B), 18 (E4B), 20 (E2B)
    uint32_t ple_dim = 0;             // 0 (26B/12B), 256 (E4B/E2B)
    bool use_double_wide_mlp = false; // true for E2B
};

constexpr Gemma4Geometry make_gemma4_26b_a4b_geometry() noexcept {
    return Gemma4Geometry{
        30, 6, 1024, 2816, 2112, 128, 8, 704,
        16, 8, 2, 256, 512, 128, 384,
        10000.0f, 1000000.0f, 1.0f, 30.0f, true, 0, 0, false
    };
}

constexpr Gemma4Geometry make_gemma4_12b_unified_geometry() noexcept {
    return Gemma4Geometry{
        48, 6, 1024, 3840, 15360, 0, 0, 0,
        16, 8, 1, 256, 512, 128, 384,
        10000.0f, 1000000.0f, 1.0f, 30.0f, true, 0, 0, false
    };
}

constexpr Gemma4Geometry make_gemma4_e4b_geometry() noexcept {
    return Gemma4Geometry{
        42, 6, 512, 2560, 10240, 0, 0, 0,
        8, 2, 2, 256, 512, 128, 384,
        10000.0f, 1000000.0f, 1.0f, 30.0f, false, 18, 256, false
    };
}

constexpr Gemma4Geometry make_gemma4_e2b_geometry() noexcept {
    return Gemma4Geometry{
        35, 5, 512, 1536, 6144, 0, 0, 0,
        8, 1, 1, 256, 512, 128, 384,
        10000.0f, 1000000.0f, 1.0f, 30.0f, false, 20, 256, true
    };
}

constexpr bool is_global_layer(const Gemma4Geometry& g, uint32_t layer_idx) noexcept {
    return ((layer_idx + 1u) % g.swa_period) == 0u;
}

// Cross-Layer KV Sharing (Gemma 4 E4B & E2B):
// Trailing n_kv_shared_layers reuse the KV cache of the last KV-owning layer (< L_own)
// of the same attention type (sliding->sliding, global->global).
//   - E4B (42L, 18 shared, L_own=24): layers 24..41 -> 22 (SWA) / 23 (Global), saves 42.86%
//   - E2B (35L, 20 shared, L_own=15): layers 15..34 -> 13 (SWA) / 14 (Global), saves 57.14%
struct CrossLayerKvShareMap {
    static constexpr uint32_t owned_layers(const Gemma4Geometry& g) noexcept {
        return (g.n_layer > g.n_kv_shared_layers) ? (g.n_layer - g.n_kv_shared_layers) : 0u;
    }

    static constexpr bool is_shared_layer(const Gemma4Geometry& g, uint32_t layer_idx) noexcept {
        return layer_idx >= owned_layers(g);
    }

    static constexpr uint32_t donor_layer(const Gemma4Geometry& g, uint32_t layer_idx) noexcept {
        const uint32_t l_own = owned_layers(g);
        if (layer_idx < l_own) return layer_idx;
        const bool target_global = is_global_layer(g, layer_idx);
        for (uint32_t j = l_own; j > 0u; --j) {
            if (is_global_layer(g, j - 1u) == target_global) {
                return j - 1u;
            }
        }
        return 0u;
    }

    static constexpr uint32_t owned_global_layers(const Gemma4Geometry& g) noexcept {
        uint32_t cnt = 0u;
        const uint32_t l_own = owned_layers(g);
        for (uint32_t i = 0u; i < l_own; ++i) {
            if (is_global_layer(g, i)) ++cnt;
        }
        return cnt;
    }

    static constexpr uint32_t owned_swa_layers(const Gemma4Geometry& g) noexcept {
        return owned_layers(g) - owned_global_layers(g);
    }

    static constexpr double kv_savings_ratio(const Gemma4Geometry& g) noexcept {
        return g.n_layer > 0u
                   ? static_cast<double>(g.n_kv_shared_layers) / static_cast<double>(g.n_layer)
                   : 0.0;
    }
};

// GGML_PAD(n_swa + n_ubatch, 256)
constexpr uint32_t swa_ring_capacity(uint32_t n_swa, uint32_t n_ubatch) noexcept {
    const uint32_t raw = n_swa + n_ubatch;
    return ((raw + 255u) / 256u) * 256u;
}

constexpr uint32_t swa_ring_slot(uint32_t pos, uint32_t ring_cap) noexcept {
    return pos % ring_cap;
}

// Gemma 4 NeoX partial RoPE frequency table for head_dim=512 (256 freq pairs):
// First 64 pairs = 1.0f (rotated 128 dims), remaining 192 pairs = 1e30f (unrotated 384 dims)
inline std::vector<float> build_global_prope_freqs(const Gemma4Geometry& g) {
    const uint32_t n_pairs = g.head_dim_global / 2u;
    const uint32_t rot_pairs = g.global_rot_dim / 2u;
    std::vector<float> freqs(n_pairs, 1.0e30f);
    for (uint32_t i = 0; i < rot_pairs && i < n_pairs; ++i) {
        freqs[i] = 1.0f;
    }
    return freqs;
}

inline float apply_final_logit_softcap(float x, float cap = 30.0f) noexcept {
    if (cap <= 0.0f) return x;
    return cap * std::tanh(x / cap);
}

// Compact Global K=V Row (vLLM RFC #68778 / arXiv:2611.23035):
// Standard separate K(512) + V(512) = 1024 values/head/token.
// Compact row = 640 values/head/token (-37.5% KV memory & bandwidth):
//   [0..127]   : K_rot   (rotated K slice, 128 dims)
//   [128..511] : V_unrot (shared unrotated slice, 384 dims; attn_k_norm folded into attn_q_norm)
//   [512..639] : V_rot   (unrotated V slice corresponding to K's rotated 128 dims)
// Overlapping strided views:
//   K view = row[0 .. 511]   (length 512)
//   V view = row[128 .. 639] (length 512; o_proj columns permuted [128..511, 0..127] at load time)
struct CompactGlobalKVRow {
    static constexpr uint32_t kRotDim = 128;
    static constexpr uint32_t kUnrotDim = 384;
    static constexpr uint32_t kHeadDim = 512;
    static constexpr uint32_t kCompactStride = 640;  // 128 + 384 + 128

    static constexpr float memory_reduction_ratio() noexcept {
        return 1.0f - (static_cast<float>(kCompactStride) / static_cast<float>(2u * kHeadDim));
    }

    // Load-time weight folding: fold attn_k_norm[128..511] into attn_q_norm[128..511]
    static void fold_knorm_into_qnorm(
        const float* q_norm_in,
        const float* k_norm_in,
        float* q_norm_out
    ) noexcept {
        for (uint32_t i = 0; i < kRotDim; ++i) {
            q_norm_out[i] = q_norm_in[i];
        }
        for (uint32_t i = kRotDim; i < kHeadDim; ++i) {
            q_norm_out[i] = q_norm_in[i] * k_norm_in[i];
        }
    }

    // Load-time o_proj column permutation for V view [V_unrot(384) | V_rot(128)]:
    // Boundaries 0, 64, 128, 256, 320 are multiples of 64 (preserves 64-elem quant blocks).
    static void permute_head_vec_for_v_view(const float* in_512, float* out_512) noexcept {
        std::memcpy(out_512, in_512 + kRotDim, kUnrotDim * sizeof(float));
        std::memcpy(out_512 + kUnrotDim, in_512, kRotDim * sizeof(float));
    }

    // Pack one token/head into the 640-value compact row from:
    //   k_rot_128   : RoPE(k_norm(base_0_127))
    //   v_base_512  : RMSNorm_no_weight(proj_k_eq_v) before RoPE
    static void pack_row(
        const float* k_rot_128,
        const float* v_base_512,
        float* compact_640
    ) noexcept {
        std::memcpy(compact_640, k_rot_128, kRotDim * sizeof(float));
        std::memcpy(compact_640 + kRotDim, v_base_512 + kRotDim, kUnrotDim * sizeof(float));
        std::memcpy(compact_640 + kRotDim + kUnrotDim, v_base_512, kRotDim * sizeof(float));
    }

    static const float* k_view(const float* compact_640) noexcept {
        return compact_640;
    }

    static const float* v_view(const float* compact_640) noexcept {
        return compact_640 + kRotDim;
    }
};

// RDNA 3 (gfx1101, 64 KB LDS) FlashAttention head_dim=512 tile configuration
// Both QK and PV are chunked by KC=64 (8 chunks) with TILE=32 to fit comfortably in 64 KB LDS
struct Rdna3Head512TileConfig {
    static constexpr uint32_t kHeadDim = 512;
    static constexpr uint32_t kChunkK = 64;
    static constexpr uint32_t kNumChunks = kHeadDim / kChunkK;  // 8
    static constexpr uint32_t kTileM = 32;
    static constexpr uint32_t kTileN = 32;
    static constexpr uint32_t kLdsLimitBytes = 65536;           // 64 KB on gfx1101

    static constexpr uint32_t estimated_lds_bytes() noexcept {
        const uint32_t q_tile = kTileM * kChunkK * 2u;          // 4,096 B
        const uint32_t kv_pingpong = 2u * kTileN * kChunkK * 2u;// 8,192 B
        const uint32_t p_tile = kTileM * kTileN * 4u;           // 4,096 B
        return q_tile + kv_pingpong + p_tile;                   // 16,384 B (25% of 64 KB LDS)
    }

    static constexpr bool prefer_f16_kv_on_gfx1101(uint64_t free_vram_mib, uint64_t f16_kv_mib) noexcept {
        return free_vram_mib >= (f16_kv_mib + 1280u);
    }
};

// ---------------------------------------------------------------------------
// RX 7800 XT 3-Tier KV Pager & PHOTON-R Cleanroom Wiring (Opt-in, Default OFF)
// ---------------------------------------------------------------------------
// Enforces ModelKvConstraintPolicy::for_gemma4_global_d512() (strictly
// disallowing Q4_0 and K8V4 on D=512 global layers) and gates tiered paging
// behind is_rx7800xt_kv_pager_enabled() so default-OFF paths have Delta-KLD = 0.0.

static_assert(
    !strata::common::ModelKvConstraintPolicy::for_gemma4_global_d512().is_precision_allowed(
        strata::common::KvPrecision::Q4_0),
    "Gemma 4 Global D=512 must strictly disallow Q4_0");
static_assert(
    !strata::common::ModelKvConstraintPolicy::for_gemma4_global_d512().is_precision_allowed(
        strata::common::KvPrecision::K8V4),
    "Gemma 4 Global D=512 must strictly disallow K8V4");

inline bool is_gemma4_tiered_pager_enabled() noexcept {
    return strata::common::is_rx7800xt_kv_pager_enabled();
}

constexpr strata::common::ModelKvConstraintPolicy make_gemma4_global_d512_kv_policy(
    const Gemma4Geometry& g) noexcept {
    const uint32_t owned_global = CrossLayerKvShareMap::owned_global_layers(g);
    const uint32_t compact_stride =
        g.k_eq_v_global ? CompactGlobalKVRow::kCompactStride : (2u * g.head_dim_global);
    return strata::common::ModelKvConstraintPolicy::for_gemma4_global_d512(
        owned_global, g.n_head_kv_global, compact_stride);
}

constexpr strata::common::ModelKvConstraintPolicy make_gemma4_swa_kv_policy(
    const Gemma4Geometry& g) noexcept {
    const uint32_t owned_swa = CrossLayerKvShareMap::owned_swa_layers(g);
    return strata::common::ModelKvConstraintPolicy::for_gemma4_swa(
        owned_swa, g.n_head_kv_swa, g.head_dim_swa, g.swa_window);
}

constexpr bool is_gemma4_global_d512_precision_allowed(
    strata::common::KvPrecision precision,
    const Gemma4Geometry& g = make_gemma4_26b_a4b_geometry()) noexcept {
    return make_gemma4_global_d512_kv_policy(g).is_precision_allowed(precision);
}

constexpr strata::common::KvPrecision sanitize_gemma4_global_d512_precision(
    strata::common::KvPrecision requested,
    const Gemma4Geometry& g = make_gemma4_26b_a4b_geometry()) noexcept {
    return make_gemma4_global_d512_kv_policy(g).sanitize_precision(requested);
}

struct Gemma4TieredKvRuntime {
    static bool is_pager_active() noexcept {
        return strata::common::is_rx7800xt_kv_pager_enabled();
    }

    static bool is_photon_active() noexcept {
        return strata::common::photon_kv_enabled();
    }

    static strata::common::PhotonKvGuardStatus check_cleanroom_guard(
        const strata::common::PhotonKvConfig& cfg = {}) noexcept {
        if (!is_pager_active() && !cfg.force_enable) {
            return strata::common::PhotonKvGuardStatus{false, 0.0, 0};
        }
        return strata::common::check_photon_kv_guard(cfg);
    }

    static constexpr strata::common::RopeDcParams make_global_prope_dc_params(
        const Gemma4Geometry& g) noexcept {
        strata::common::RopeDcParams params{};
        params.head_dim = g.head_dim_global;
        params.rope_dim = g.global_rot_dim;
        params.theta_base = static_cast<double>(g.rope_theta_global);
        params.yarn_scale = 1.0;
        params.yarn_mscale = 1.0;
        params.mode = strata::common::RopeMode::Partial;
        return params;
    }

    static strata::common::TieredKvPageTable make_global_d512_page_table(
        const Gemma4Geometry& g,
        uint64_t tier1_vram_bytes = 0ULL,
        strata::common::HostPlatform plat = strata::common::default_host_platform()) noexcept {
        return strata::common::TieredKvPageTable(
            make_gemma4_global_d512_kv_policy(g),
            strata::common::TieredKvBudget::for_platform(tier1_vram_bytes, plat));
    }

    static strata::common::TieredKvPageTable make_swa_page_table(
        const Gemma4Geometry& g,
        uint64_t tier1_vram_bytes = 0ULL,
        strata::common::HostPlatform plat = strata::common::default_host_platform()) noexcept {
        return strata::common::TieredKvPageTable(
            make_gemma4_swa_kv_policy(g),
            strata::common::TieredKvBudget::for_platform(tier1_vram_bytes, plat));
    }
};

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_GEMMA4_KV_RING_HPP
