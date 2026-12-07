#pragma once

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B RDNA3 (gfx1101 / RX 7800 XT) Kernels
// File: engine/include/strata/kernels/minicpm5_rdna3.hpp
// Standard: C++17 (MSVC / Clang / GCC warning-clean)
//
// Strictly opt-in default-OFF (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_RDNA3_FA=1       (head_dim=128 WMMA FA + fused Gated Attention)
//   - STRATA_MINICPM5_MOE_RDNA3=1      (160E top-16 sigmoid router + n_ff_exp=512 Wave32 SiLU-GLU)
//   - STRATA_MINICPM5_DUAL_STREAM=1    (Shared-Expert + 16 Routed-Experts dual-stream overlap)
//   - STRATA_MINICPM5_NT_MALL=1        (GFX11 64 MiB MALL bypass for 160E routed weights)
//   - STRATA_MINICPM5_PREFETCH_ROUTE=1 (LES 1.0 native prefetch-routing lookahead)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata {
namespace kernels {
namespace minicpm5_rdna3 {

struct Gfx1101Spec {
    static constexpr const char* kArchName       = "gfx1101";
    static constexpr uint32_t    kWaveSize       = 32u;
    static constexpr uint32_t    kComputeUnits   = 60u;
    static constexpr uint32_t    kLdsBytesPerCu  = 64u * 1024u;
    static constexpr uint64_t    kMallBytes      = 64ull * 1024ull * 1024ull;
    static constexpr uint32_t    kWmmaM          = 16u;
    static constexpr uint32_t    kWmmaN          = 16u;
    static constexpr uint32_t    kWmmaK          = 16u;
    static constexpr uint32_t    kMaxVgprsTarget = 64u;
};

struct MiniCpm5Spec {
    static constexpr uint32_t kNumLayers          = 28u;
    static constexpr uint32_t kHiddenSize         = 2048u;
    static constexpr uint32_t kVocabSize          = 130560u;
    static constexpr uint32_t kDenseLayerIndex    = 0u;
    static constexpr uint32_t kDenseIntermediate  = 8192u;
    static constexpr uint32_t kMoeFirstLayer      = 1u;
    static constexpr uint32_t kMoeLastLayer       = 27u;
    static constexpr uint32_t kNumMoeLayers       = 27u;
    static constexpr uint32_t kNumRoutedExperts   = 160u;
    static constexpr uint32_t kTopKExperts        = 16u;
    static constexpr uint32_t kNumSharedExperts   = 1u;
    static constexpr uint32_t kExpertIntermediate = 512u;
    static constexpr float    kRoutedScaleFactor  = 3.66f;
    static constexpr uint32_t kNumQHeads          = 32u;
    static constexpr uint32_t kNumKvHeads         = 2u;
    static constexpr uint32_t kGqaGroupSize       = kNumQHeads / kNumKvHeads;  // 16
    static constexpr uint32_t kHeadDim            = 128u;
    static constexpr uint32_t kMaxContextLen      = 524288u;
    static constexpr float    kRopeTheta          = 5000000.0f;
    static constexpr uint32_t kLesLookaheadLayers = 1u;

    static constexpr bool is_moe_layer(uint32_t layer_idx) noexcept {
        return layer_idx >= kMoeFirstLayer && layer_idx <= kMoeLastLayer;
    }
};

static_assert(MiniCpm5Spec::kGqaGroupSize == Gfx1101Spec::kWmmaM,
              "32Q/2KV GQA group (16) maps 1:1 to WMMA M=16 tile.");
static_assert(MiniCpm5Spec::kHeadDim % Gfx1101Spec::kWmmaK == 0u,
              "head_dim=128 must divide evenly by WMMA K=16.");
static_assert(MiniCpm5Spec::kExpertIntermediate % Gfx1101Spec::kWaveSize == 0u,
              "n_ff_exp=512 must be Wave32 tail-free.");
static_assert(MiniCpm5Spec::kNumRoutedExperts % Gfx1101Spec::kWaveSize == 0u,
              "160 experts must divide cleanly into 5 Wave32 passes.");

struct EnvVarNames {
    static constexpr const char* kRdna3Fa       = "STRATA_MINICPM5_RDNA3_FA";
    static constexpr const char* kMoeRdna3      = "STRATA_MINICPM5_MOE_RDNA3";
    static constexpr const char* kDualStream    = "STRATA_MINICPM5_DUAL_STREAM";
    static constexpr const char* kNtMall        = "STRATA_MINICPM5_NT_MALL";
    static constexpr const char* kPrefetchRoute = "STRATA_MINICPM5_PREFETCH_ROUTE";
};

namespace detail {

inline bool read_strict_opt_in_env(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') return false;
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return false;
    const bool on = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* val = std::getenv(name);
    return val != nullptr && val[0] == '1' && val[1] == '\0';
#endif
}

inline float sigmoid_f32(float x) noexcept {
    if (x >= 0.0f) {
        const float z = std::exp(-x);
        return 1.0f / (1.0f + z);
    }
    const float z = std::exp(x);
    return z / (1.0f + z);
}

inline float silu_f32(float x) noexcept {
    return x * sigmoid_f32(x);
}

}  // namespace detail

struct RuntimeGuards {
    bool rdna3_fa       = false;
    bool moe_rdna3      = false;
    bool dual_stream    = false;
    bool nt_mall        = false;
    bool prefetch_route = false;

    static constexpr RuntimeGuards all_disabled() noexcept { return RuntimeGuards{}; }

    static RuntimeGuards from_env() noexcept {
        RuntimeGuards g{};
        g.rdna3_fa       = detail::read_strict_opt_in_env(EnvVarNames::kRdna3Fa);
        g.moe_rdna3      = detail::read_strict_opt_in_env(EnvVarNames::kMoeRdna3);
        g.dual_stream    = detail::read_strict_opt_in_env(EnvVarNames::kDualStream);
        g.nt_mall        = detail::read_strict_opt_in_env(EnvVarNames::kNtMall);
        g.prefetch_route = detail::read_strict_opt_in_env(EnvVarNames::kPrefetchRoute);
        return g;
    }

    constexpr bool any_enabled() const noexcept {
        return rdna3_fa || moe_rdna3 || dual_stream || nt_mall || prefetch_route;
    }
};

enum class MallCacheHint : uint8_t {
    kDefaultHardware = 0,
    kPinHot          = 1,
    kNonTemporal     = 2,
};

struct MallWorkingSetInput {
    uint32_t active_seq_len           = 1u;
    uint32_t kv_bytes_per_elem        = 2u;
    uint32_t weight_bytes_per_2_elems = 2u;
    bool     layer_is_moe             = true;
};

struct MallPolicyDecision {
    MallCacheHint routed_expert_weights = MallCacheHint::kDefaultHardware;
    MallCacheHint shared_expert_weights = MallCacheHint::kDefaultHardware;
    MallCacheHint router_weights        = MallCacheHint::kDefaultHardware;
    MallCacheHint kv_cache_read         = MallCacheHint::kDefaultHardware;
    uint64_t      estimated_kv_bytes    = 0u;
    uint64_t      mall_hot_budget_bytes = 0u;
    bool          kv_fits_in_mall       = true;
};

inline MallPolicyDecision evaluate_gfx11_mall_policy(
    const MallWorkingSetInput& in,
    const RuntimeGuards& guards) noexcept {
    MallPolicyDecision out{};
    out.mall_hot_budget_bytes = (Gfx1101Spec::kMallBytes * 3ull) / 4ull;  // 48 MiB
    const uint64_t shared_elems = 3ull * MiniCpm5Spec::kHiddenSize * MiniCpm5Spec::kExpertIntermediate;
    const uint64_t shared_bytes = (shared_elems * in.weight_bytes_per_2_elems + 1ull) / 2ull;
    const uint64_t router_bytes = static_cast<uint64_t>(MiniCpm5Spec::kNumRoutedExperts) *
                                  MiniCpm5Spec::kHiddenSize * 2ull;
    const uint64_t kv_per_tok = static_cast<uint64_t>(MiniCpm5Spec::kNumLayers) * 2ull *
                                MiniCpm5Spec::kNumKvHeads * MiniCpm5Spec::kHeadDim * in.kv_bytes_per_elem;
    out.estimated_kv_bytes = kv_per_tok * in.active_seq_len;
    const uint64_t hot_weights = (shared_bytes + router_bytes) * 2ull;
    out.kv_fits_in_mall = (hot_weights + out.estimated_kv_bytes) <= out.mall_hot_budget_bytes;

    if (!guards.nt_mall) {
        return out;
    }
    out.shared_expert_weights = MallCacheHint::kPinHot;
    out.router_weights        = MallCacheHint::kPinHot;
    out.routed_expert_weights = in.layer_is_moe ? MallCacheHint::kNonTemporal : MallCacheHint::kDefaultHardware;
    out.kv_cache_read         = out.kv_fits_in_mall ? MallCacheHint::kPinHot : MallCacheHint::kNonTemporal;
    return out;
}

enum class AttentionGateMode : uint8_t {
    kNone        = 0,
    kElementwise = 1,
    kPerHead     = 2,
};

struct WmmaFaGatedContract {
    static constexpr uint32_t kHeadDim        = MiniCpm5Spec::kHeadDim;
    static constexpr uint32_t kGqaGroup       = MiniCpm5Spec::kGqaGroupSize;
    static constexpr uint32_t kTileM          = 16u;
    static constexpr uint32_t kTileN          = 64u;
    static constexpr uint32_t kTileK          = 16u;
    static constexpr uint32_t kWavesPerWg     = 4u;
    static constexpr uint32_t kThreadsPerWg   = kWavesPerWg * Gfx1101Spec::kWaveSize;
    static constexpr uint32_t kMaxVgprs       = Gfx1101Spec::kMaxVgprsTarget;
    static constexpr uint32_t kLdsQBytes      = kTileM * kHeadDim * 2u;
    static constexpr uint32_t kLdsKvBytes     = 2u * kTileN * kHeadDim * 2u;
    static constexpr uint32_t kLdsScoresBytes = kTileM * kTileN * 4u;
    static constexpr uint32_t kTotalLdsBytes  = kLdsQBytes + kLdsKvBytes + kLdsScoresBytes;

    static_assert(kTotalLdsBytes <= Gfx1101Spec::kLdsBytesPerCu,
                  "WMMA FA LDS must fit inside 64 KiB/CU on gfx1101.");

    uint32_t          seq_q         = 1u;
    uint32_t          seq_kv        = 1u;
    uint32_t          pos_offset    = 0u;
    float             softmax_scale = 0.08838834764831845f;
    bool              causal        = true;
    AttentionGateMode gate_mode     = AttentionGateMode::kElementwise;

    bool can_dispatch(const RuntimeGuards& guards) const noexcept {
        return guards.rdna3_fa && seq_q > 0u && seq_kv > 0u && seq_kv <= MiniCpm5Spec::kMaxContextLen;
    }
};

inline bool flash_attention_gated_ref(
    const float* q,
    const float* k,
    const float* v,
    const float* gate,
    float*       out,
    const WmmaFaGatedContract& cfg) noexcept {
    if (!q || !k || !v || !out) return false;
    if (cfg.gate_mode != AttentionGateMode::kNone && !gate) return false;

    constexpr uint32_t Hq  = MiniCpm5Spec::kNumQHeads;
    constexpr uint32_t Hkv = MiniCpm5Spec::kNumKvHeads;
    constexpr uint32_t G   = MiniCpm5Spec::kGqaGroupSize;
    constexpr uint32_t D   = MiniCpm5Spec::kHeadDim;

    std::array<float, D> acc{};
    for (uint32_t qi = 0u; qi < cfg.seq_q; ++qi) {
        const uint32_t max_kv = cfg.causal
            ? std::min<uint32_t>(cfg.seq_kv, cfg.pos_offset + qi + 1u)
            : cfg.seq_kv;
        for (uint32_t h = 0u; h < Hq; ++h) {
            const uint32_t kv_h = h / G;
            const float* q_vec = q + (static_cast<size_t>(qi) * Hq + h) * D;
            float*       o_vec = out + (static_cast<size_t>(qi) * Hq + h) * D;
            float row_max = -std::numeric_limits<float>::infinity();
            float row_sum = 0.0f;
            acc.fill(0.0f);

            for (uint32_t ki = 0u; ki < max_kv; ++ki) {
                const float* k_vec = k + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                const float* v_vec = v + (static_cast<size_t>(ki) * Hkv + kv_h) * D;
                float dot = 0.0f;
                for (uint32_t d = 0u; d < D; ++d) dot += q_vec[d] * k_vec[d];
                const float score = dot * cfg.softmax_scale;
                if (score > row_max) {
                    const float rescale = (row_sum > 0.0f) ? std::exp(row_max - score) : 0.0f;
                    for (uint32_t d = 0u; d < D; ++d) acc[d] = acc[d] * rescale + v_vec[d];
                    row_sum = row_sum * rescale + 1.0f;
                    row_max = score;
                } else {
                    const float w = std::exp(score - row_max);
                    for (uint32_t d = 0u; d < D; ++d) acc[d] += w * v_vec[d];
                    row_sum += w;
                }
            }
            const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
            if (cfg.gate_mode == AttentionGateMode::kElementwise) {
                const float* g_vec = gate + (static_cast<size_t>(qi) * Hq + h) * D;
                for (uint32_t d = 0u; d < D; ++d) {
                    o_vec[d] = (acc[d] * inv_sum) * detail::sigmoid_f32(g_vec[d]);
                }
            } else if (cfg.gate_mode == AttentionGateMode::kPerHead) {
                const float gv = detail::sigmoid_f32(gate[static_cast<size_t>(qi) * Hq + h]);
                for (uint32_t d = 0u; d < D; ++d) o_vec[d] = (acc[d] * inv_sum) * gv;
            } else {
                for (uint32_t d = 0u; d < D; ++d) o_vec[d] = acc[d] * inv_sum;
            }
        }
    }
    return true;
}

struct MoeWave32TileContract {
    static constexpr uint32_t kTileM           = 16u;
    static constexpr uint32_t kTileN           = 32u;
    static constexpr uint32_t kTileK           = 32u;
    static constexpr uint32_t kExpertDim       = MiniCpm5Spec::kExpertIntermediate;
    static constexpr uint32_t kHiddenDim       = MiniCpm5Spec::kHiddenSize;
    static constexpr uint32_t kNTilesPerExpert = kExpertDim / kTileN;  // 16 exact
    static constexpr uint32_t kKTilesPerHidden = kHiddenDim / kTileK;  // 64 exact
    static constexpr uint32_t kMaxVgprs        = Gfx1101Spec::kMaxVgprsTarget;
    static constexpr uint32_t kEstimatedVgprs  = 48u;
    static constexpr uint32_t kTotalLdsBytes   = 6144u;

    static_assert(kExpertDim % kTileN == 0u, "n_ff_exp=512 must divide evenly by N_tile=32.");
    static_assert(kEstimatedVgprs <= kMaxVgprs, "VGPRs must stay <= 64.");
    static_assert(kTotalLdsBytes <= Gfx1101Spec::kLdsBytesPerCu, "MoE LDS must fit in 64 KiB/CU.");
};

struct ExpertSelection {
    uint16_t expert_id = 0u;
    float    weight    = 0.0f;
};

struct RouterResult160E {
    std::array<ExpertSelection, MiniCpm5Spec::kTopKExperts> selected{};
};

enum class RouterNormMode : uint8_t {
    kSigmoidTopKRenorm = 0,  // MiniCPM5 default: sigmoid + exp_probs_b.bias -> top-16 renorm * 3.66
    kSoftmaxTopKRenorm = 1,
};

inline RouterResult160E route_top16_160e_ref(
    const float*   logits,
    const float*   routing_bias,
    RouterNormMode mode = RouterNormMode::kSigmoidTopKRenorm,
    float          routed_scaling_factor = MiniCpm5Spec::kRoutedScaleFactor) noexcept {
    RouterResult160E res{};
    if (!logits) return res;
    constexpr uint32_t E = MiniCpm5Spec::kNumRoutedExperts;
    constexpr uint32_t K = MiniCpm5Spec::kTopKExperts;

    std::array<float, E> probs{};
    std::array<float, E> scores{};
    if (mode == RouterNormMode::kSigmoidTopKRenorm) {
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e]  = detail::sigmoid_f32(logits[e]);
            scores[e] = probs[e] + (routing_bias ? routing_bias[e] : 0.0f);
        }
    } else {
        float max_l = logits[0];
        for (uint32_t e = 1u; e < E; ++e) max_l = std::max(max_l, logits[e]);
        float sum_e = 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e] = std::exp(logits[e] - max_l);
            sum_e += probs[e];
        }
        const float inv = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
        for (uint32_t e = 0u; e < E; ++e) {
            probs[e] *= inv;
            scores[e] = probs[e] + (routing_bias ? routing_bias[e] : 0.0f);
        }
    }

    std::array<uint16_t, E> indices{};
    for (uint32_t e = 0u; e < E; ++e) indices[e] = static_cast<uint16_t>(e);
    std::partial_sort(indices.begin(), indices.begin() + K, indices.end(),
                      [&scores](uint16_t a, uint16_t b) noexcept {
                          return (scores[a] != scores[b]) ? (scores[a] > scores[b]) : (a < b);
                      });

    float top_sum = 0.0f;
    for (uint32_t i = 0u; i < K; ++i) {
        res.selected[i].expert_id = indices[i];
        res.selected[i].weight    = probs[indices[i]];
        top_sum += probs[indices[i]];
    }
    const float scale = (top_sum > 0.0f) ? (routed_scaling_factor / top_sum) : routed_scaling_factor;
    for (uint32_t i = 0u; i < K; ++i) res.selected[i].weight *= scale;
    return res;
}

struct LesPrefetchPlan {
    bool     enabled               = false;
    uint32_t current_layer         = 0u;
    uint32_t target_prefetch_layer = 0u;
    uint32_t prefetch_count        = 0u;
    std::array<uint16_t, MiniCpm5Spec::kTopKExperts> predicted_experts{};
};

inline LesPrefetchPlan build_les_prefetch_plan(
    uint32_t current_layer,
    const float* next_layer_predicted_logits,
    const RuntimeGuards& guards) noexcept {
    LesPrefetchPlan plan{};
    plan.current_layer = current_layer;
    const uint32_t next_layer = current_layer + MiniCpm5Spec::kLesLookaheadLayers;
    if (!guards.prefetch_route || !next_layer_predicted_logits || !MiniCpm5Spec::is_moe_layer(next_layer)) {
        return plan;
    }
    const auto pred = route_top16_160e_ref(next_layer_predicted_logits, nullptr);
    plan.enabled               = true;
    plan.target_prefetch_layer = next_layer;
    plan.prefetch_count        = MiniCpm5Spec::kTopKExperts;
    for (uint32_t i = 0u; i < MiniCpm5Spec::kTopKExperts; ++i) {
        plan.predicted_experts[i] = pred.selected[i].expert_id;
    }
    return plan;
}

struct DualStreamMoePlan {
    bool               dual_stream_enabled = false;
    bool               hip_graph_safe      = true;
    uint32_t           layer_index         = 0u;
    uint32_t           shared_cu_budget    = 0u;
    uint32_t           routed_cu_budget    = Gfx1101Spec::kComputeUnits;
    MallPolicyDecision mall_policy{};
    LesPrefetchPlan    les_prefetch{};
};

inline DualStreamMoePlan build_dual_stream_moe_plan(
    uint32_t layer_index,
    bool cpu_moe_offload,
    const MallWorkingSetInput& mall_in,
    const float* next_layer_predicted_logits,
    const RuntimeGuards& guards) noexcept {
    DualStreamMoePlan plan{};
    plan.layer_index  = layer_index;
    plan.mall_policy  = evaluate_gfx11_mall_policy(mall_in, guards);
    plan.les_prefetch = build_les_prefetch_plan(layer_index, next_layer_predicted_logits, guards);
    if (guards.dual_stream && MiniCpm5Spec::is_moe_layer(layer_index)) {
        plan.dual_stream_enabled = true;
        plan.hip_graph_safe      = !cpu_moe_offload;
        plan.shared_cu_budget    = 8u;
        plan.routed_cu_budget    = Gfx1101Spec::kComputeUnits - 8u;
    }
    return plan;
}

}  // namespace minicpm5_rdna3
}  // namespace kernels
}  // namespace strata
