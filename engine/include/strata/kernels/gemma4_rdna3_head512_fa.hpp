#ifndef STRATA_KERNELS_GEMMA4_RDNA3_HEAD512_FA_HPP
#define STRATA_KERNELS_GEMMA4_RDNA3_HEAD512_FA_HPP

// Opt-in RDNA3 (gfx1101, Wave32, 60 CUs, 64 KiB LDS) FlashAttention contract
// and host-verifiable reference for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B).
// Activation: STRATA_GEMMA4_RDNA3_FA=1 (default OFF; Delta-KLD = 0.0 when unset).

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/rx7800xt_env_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata {
namespace kernels {
namespace gemma4 {

inline bool is_gemma4_rdna3_fa_enabled() noexcept {
    return strata::common::is_exact_one(
        strata::common::default_env_lookup("STRATA_GEMMA4_RDNA3_FA"));
}

enum class Gemma4KvPrecision : uint8_t {
    kFp16 = 0,
    kQ8_0 = 1,
    kK8V4 = 2,
    kQ4_0 = 3,
    kFp8E4M3 = 4,
};

struct Rdna3Gemma4FaConfig {
    uint32_t head_dim = 512;
    uint32_t tile_n = 32;        // KV tokens per tile (TILE=32 optimal on gfx1101)
    uint32_t chunk_k = 64;       // Dual-chunked QK+PV slice for D=512 (KC=64)
    uint32_t lds_pad_f16 = 8;    // +16 B (+8 FP16) skew to eliminate 32-bank conflicts
    bool chunk_qk = true;
    bool chunk_pv = true;
    bool use_wmma = false;       // True only for D=256 SWA or q_len 2..8
    bool compact_kv = true;      // 640-value strided K=V row on global k_eq_v layers
    Gemma4KvPrecision kv_prec = Gemma4KvPrecision::kFp16;

    static constexpr uint32_t kGfx1101LdsMaxBytes =
        strata::common::Gfx1101HardwareSpec::kLdsBytesPerCu;
    static constexpr uint32_t kGfx1101WaveSize =
        strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t kGfx1101TargetLdsBytes =
        strata::common::FaTilePlan::kDualChunkMaxLdsBytes;

    constexpr uint32_t effective_stride_f16() const noexcept {
        return (chunk_qk && chunk_pv ? chunk_k : head_dim) + lds_pad_f16;
    }

    constexpr uint32_t lds_bytes() const noexcept {
        // Single-buffered staged K/V chunk tile + tile softmax scratch (4 waves/CTA)
        const uint32_t tile_bytes = tile_n * effective_stride_f16() * sizeof(uint16_t);
        const uint32_t score_bytes = tile_n * sizeof(float) * 4u;
        return tile_bytes + score_bytes;
    }

    constexpr uint32_t blocks_per_cu_by_lds() const noexcept {
        const uint32_t b = lds_bytes();
        return b == 0u ? 0u : strata::common::Gfx1101HardwareSpec::max_ctas_per_cu_by_lds(b);
    }

    // Reject verified dead ends on gfx1101
    constexpr bool is_valid_gfx1101_config() const noexcept {
        if (head_dim >= 512 && chunk_qk && !chunk_pv) return false;
        if (head_dim >= 512 && chunk_qk && tile_n >= 64) return false;
        if (head_dim >= 512 && use_wmma) return false;
        if (kv_prec == Gemma4KvPrecision::kFp8E4M3) return false;
        if (head_dim >= 512 &&
            (kv_prec == Gemma4KvPrecision::kQ4_0 || kv_prec == Gemma4KvPrecision::kK8V4)) {
            return false;
        }
        return strata::common::Gfx1101HardwareSpec::fits_lds_per_cu(lds_bytes());
    }
};

constexpr Rdna3Gemma4FaConfig make_gfx1101_global_d512_config(
    Gemma4KvPrecision kv_prec = Gemma4KvPrecision::kFp16,
    bool compact_kv = true) noexcept {
    return Rdna3Gemma4FaConfig{512u, 32u, 64u, 8u, true, true, false, compact_kv, kv_prec};
}

constexpr Rdna3Gemma4FaConfig make_gfx1101_swa_d256_config(
    Gemma4KvPrecision kv_prec = Gemma4KvPrecision::kFp16) noexcept {
    return Rdna3Gemma4FaConfig{256u, 32u, 256u, 8u, false, false, true, false, kv_prec};
}

// Mandatory Gemma 4 accuracy contracts (exact Delta-KLD = 0.0)
inline float gemma4_final_logit_softcap(float x, float cap = 30.0f) noexcept {
    return (cap <= 0.0f) ? x : (cap * std::tanh(x / cap));
}

inline void gemma4_scale_free_rmsnorm(
    const float* in, float* out, uint32_t dim, float eps = 1e-6f) noexcept {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; ++i) {
        ss += static_cast<double>(in[i]) * static_cast<double>(in[i]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(dim)) + eps);
    for (uint32_t i = 0; i < dim; ++i) {
        out[i] = in[i] * inv_rms;
    }
}

// Host-testable dual-chunked (KC=64, TILE=32) online-softmax FlashAttention reference.
// Always uses attn_scale = 1.0f per Gemma 4 contract.
inline void gemma4_dual_chunked_fa_ref(
    const float* q,
    const float* k_base,
    const float* v_base,
    uint32_t seq_len,
    uint32_t head_dim,
    uint32_t stride_k,
    uint32_t stride_v,
    uint32_t tile_n,
    uint32_t chunk_k,
    float* out) {
    std::vector<float> acc(head_dim, 0.0f);
    float m_running = -std::numeric_limits<float>::infinity();
    float l_running = 0.0f;
    std::vector<float> scores(tile_n, 0.0f);
    std::vector<float> probs(tile_n, 0.0f);

    for (uint32_t t0 = 0; t0 < seq_len; t0 += tile_n) {
        const uint32_t t_cnt = std::min<uint32_t>(tile_n, seq_len - t0);
        std::fill_n(scores.begin(), t_cnt, 0.0f);

        for (uint32_t d0 = 0; d0 < head_dim; d0 += chunk_k) {
            const uint32_t d_cnt = std::min<uint32_t>(chunk_k, head_dim - d0);
            for (uint32_t ti = 0; ti < t_cnt; ++ti) {
                const float* kt = k_base + static_cast<size_t>(t0 + ti) * stride_k + d0;
                float partial = 0.0f;
                for (uint32_t d = 0; d < d_cnt; ++d) {
                    partial += q[d0 + d] * kt[d];
                }
                scores[ti] += partial;
            }
        }

        float m_tile = -std::numeric_limits<float>::infinity();
        for (uint32_t ti = 0; ti < t_cnt; ++ti) {
            m_tile = std::max(m_tile, scores[ti]);
        }
        const float m_new = std::max(m_running, m_tile);
        const float alpha = std::isfinite(m_running) ? std::exp(m_running - m_new) : 0.0f;
        float l_tile = 0.0f;
        for (uint32_t ti = 0; ti < t_cnt; ++ti) {
            probs[ti] = std::exp(scores[ti] - m_new);
            l_tile += probs[ti];
        }
        for (uint32_t d = 0; d < head_dim; ++d) {
            acc[d] *= alpha;
        }
        l_running = l_running * alpha + l_tile;
        m_running = m_new;

        for (uint32_t d0 = 0; d0 < head_dim; d0 += chunk_k) {
            const uint32_t d_cnt = std::min<uint32_t>(chunk_k, head_dim - d0);
            for (uint32_t ti = 0; ti < t_cnt; ++ti) {
                const float* vt = v_base + static_cast<size_t>(t0 + ti) * stride_v + d0;
                const float p = probs[ti];
                for (uint32_t d = 0; d < d_cnt; ++d) {
                    acc[d0 + d] += p * vt[d];
                }
            }
        }
    }

    const float inv_l = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        out[d] = acc[d] * inv_l;
    }
}

bool launch_gemma4_rdna3_decode_d512(
    const float* q,
    const void* k_cache_f16,
    const void* v_cache_f16,
    float* out,
    int n_head_q,
    int n_head_kv,
    int seq_len,
    int stride_k,
    int stride_v,
    void* stream);

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_GEMMA4_RDNA3_HEAD512_FA_HPP
