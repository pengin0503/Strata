#ifndef STRATA_KERNELS_GEMMA4_MOE_RDNA3_HPP
#define STRATA_KERNELS_GEMMA4_MOE_RDNA3_HPP

// Opt-in RDNA3 (RX 7800 XT, gfx1101, 60 CUs, 64 MiB MALL, 16 GB VRAM) MoE optimization
// contracts, planners, and host-verifiable references for Gemma 4 26B-A4B MoE.
//
// Activation flags (ALL default OFF; Delta-KLD = 0.0 when unset):
//   - STRATA_GEMMA4_MOE_RDNA3=1       : Fused top-8 Wave32 router + gate/up GeGLU (n_ff_exp=704)
//   - STRATA_GEMMA4_MOE_DUAL_STREAM=1 : Parallel Dense FFN (2112) + Routed MoE dual-stream overlap
//   - STRATA_GEMMA4_MOE_NT_MALL=1     : GFX11 slc=1 + dlc=1 nontemporal MoE loads (protects 64 MiB MALL)
//
// Grounded in Gemma 4 26B-A4B geometry:
//   30 layers, n_embd=2816 (88x32, 11x256), 128 experts top-8, n_ff_exp=704 (22x32),
//   parallel dense FFN n_ff_dense=2112, FP32 softmax router (1/sqrt(2816) scale), GeGLU.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>

#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"

namespace strata {
namespace kernels {
namespace gemma4 {

inline bool gemma4_moe_env_flag_is_one(const char* name) noexcept {
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) return false;
    const bool on = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* env = std::getenv(name);
    return env != nullptr && env[0] == '1' && env[1] == '\0';
#endif
}

inline bool is_gemma4_moe_rdna3_enabled() noexcept {
    return gemma4_moe_env_flag_is_one("STRATA_GEMMA4_MOE_RDNA3");
}

inline bool is_gemma4_moe_dual_stream_enabled() noexcept {
    return gemma4_moe_env_flag_is_one("STRATA_GEMMA4_MOE_DUAL_STREAM") ||
           strata::common::is_dual_stream_enabled();
}

inline bool is_gemma4_moe_nt_mall_enabled() noexcept {
    return strata::common::is_nt_mall_enabled(strata::common::Rdna3ModelFamily::Gemma4);
}

struct Gemma4Moe26BGeometry {
    static constexpr uint32_t kLayers = 30u;
    static constexpr uint32_t kEmbd = 2816u;         // 88 * 32 = 11 * 256 (exact Wave32 & K-quant)
    static constexpr uint32_t kExperts = 128u;
    static constexpr uint32_t kTopK = 8u;
    static constexpr uint32_t kFfExp = 704u;         // 22 * 32 (exact Wave32 multiple, zero tail)
    static constexpr uint32_t kFfDense = 2112u;      // 66 * 32 parallel dense FFN
    static constexpr uint32_t kGfx1101Cus = strata::common::Gfx1101HardwareSpec::kNumCus;
    static constexpr uint32_t kGfx1101WaveSize = strata::common::Gfx1101HardwareSpec::kWaveSize;
    static constexpr uint32_t kGfx1101MallMiB =
        static_cast<uint32_t>(strata::common::Gfx1101HardwareSpec::kMallBytes / (1024ULL * 1024ULL));
    static constexpr uint32_t kMaxVgprPerThread =
        strata::common::Gfx1101HardwareSpec::kMaxVgprsPerThreadGuardrail;  // Guardrail against #32229 80-VGPR cliff

    static constexpr bool is_wave32_tail_free() noexcept {
        return (kEmbd % kGfx1101WaveSize == 0u) &&
               (kFfExp % kGfx1101WaveSize == 0u) &&
               (kFfDense % kGfx1101WaveSize == 0u) &&
               (kEmbd % 256u == 0u);
    }

    static constexpr uint64_t router_fp32_total_bytes() noexcept {
        return static_cast<uint64_t>(kLayers) * kExperts * kEmbd * sizeof(float);  // ~41.25 MiB
    }
};

// 1. Dual-Stream Fork/Join Contract: parallel Dense FFN + Routed MoE overlap
struct DualStreamDenseMoePlan {
    bool use_dual_stream = false;
    bool hip_graph_safe = true;
    bool dense_on_aux_stream = true;
    bool keep_shared_norm_live_until_join = true;
    uint32_t dense_ffn_dim = Gemma4Moe26BGeometry::kFfDense;
    uint32_t routed_top_k = Gemma4Moe26BGeometry::kTopK;

    static constexpr DualStreamDenseMoePlan build(bool enable_dual_stream, bool cpu_moe_offload) noexcept {
        // When CPU MoE offload is active, disable HIP Graph capture to avoid #26738 page faults
        return DualStreamDenseMoePlan{
            enable_dual_stream,
            !cpu_moe_offload,
            true,
            true,
            Gemma4Moe26BGeometry::kFfDense,
            Gemma4Moe26BGeometry::kTopK
        };
    }
};

// 2. GFX11 64 MiB MALL Cache Partition Policy (slc=1 + dlc=1 nontemporal bypass)
enum class MallCacheRole : uint8_t {
    kRoutedExpertWeights = 0,  // Streamed once/tok -> slc=1, dlc=1 (bypass 64 MiB MALL)
    kRouterFp32Weights   = 1,  // 41.25 MiB total   -> temporal (keep in MALL)
    kParallelDenseFfn    = 2,  // Reused every tok  -> temporal (keep in MALL)
    kActivationsAndKv    = 3,  // Hot working set   -> temporal (keep in MALL)
};

struct MallLoadModifiers {
    bool slc = false;  // GL1/GL2 streaming
    bool dlc = false;  // GFX11 MALL noalloc bypass
};

constexpr MallLoadModifiers resolve_gfx1101_mall_policy(MallCacheRole role, bool nt_mall_enabled) noexcept {
    strata::common::MallTensorClass tensor_class = strata::common::MallTensorClass::KvCache;
    switch (role) {
        case MallCacheRole::kRoutedExpertWeights:
            tensor_class = strata::common::MallTensorClass::ColdRoutedMoeExpert;
            break;
        case MallCacheRole::kRouterFp32Weights:
            tensor_class = strata::common::MallTensorClass::RouterWeight;
            break;
        case MallCacheRole::kParallelDenseFfn:
            tensor_class = strata::common::MallTensorClass::DenseWeight;
            break;
        case MallCacheRole::kActivationsAndKv:
        default:
            tensor_class = strata::common::MallTensorClass::KvCache;
            break;
    }
    const strata::common::MallCachePolicy policy =
        strata::common::MallWorkingSetPlan::classify_tensor_policy(tensor_class, 0u, nt_mall_enabled);
    const strata::common::MallCacheHint hint = strata::common::cache_hint_for(policy);
    return MallLoadModifiers{hint.slc != 0u, hint.dlc != 0u};
}

inline constexpr strata::common::MallWorkingSetPlan build_gemma4_mall_working_set_plan(
    uint64_t dense_bytes,
    uint64_t cold_routed_expert_bytes,
    uint64_t kv_bytes,
    uint32_t seq_kv_len,
    bool nt_mall_enabled) noexcept {
    return strata::common::MallWorkingSetPlan::build(
        dense_bytes,
        0ULL,
        Gemma4Moe26BGeometry::router_fp32_total_bytes(),
        0ULL,
        cold_routed_expert_bytes,
        kv_bytes,
        seq_kv_len,
        nt_mall_enabled);
}

// 3. Fused Top-8 Wave32 Router + GeGLU Host Reference & Occupancy Plan
struct FusedGeGluWave32Plan {
    uint32_t rows_per_block = 4u;    // 4 Wave32s = 128 threads/CTA
    uint32_t threads_per_cta = 128u;
    uint32_t grid_x = 176u;          // 704 / 4 = 176
    uint32_t grid_y = 8u;            // top-8 experts
    uint32_t vgpr_cap = 64u;         // <= 64 VGPR -> >= 8 active waves/SIMD
    uint32_t lds_input_bytes = 5632u; // 2816 * FP16 staged once per CTA

    constexpr bool is_occupancy_safe() const noexcept {
        return vgpr_cap <= Gemma4Moe26BGeometry::kMaxVgprPerThread &&
               (Gemma4Moe26BGeometry::kFfExp % rows_per_block == 0u) &&
               lds_input_bytes <= 16384u;
    }
};

inline float gemma4_gelu_tanh(float x) noexcept {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    return 0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x)));
}

inline float gemma4_geglu(float gate, float up) noexcept {
    return gemma4_gelu_tanh(gate) * up;
}

struct TopKRouteResult {
    int32_t ids[Gemma4Moe26BGeometry::kTopK] = {};
    float weights[Gemma4Moe26BGeometry::kTopK] = {};
};

// Host-testable FP32 softmax router (1/sqrt(n_embd) pre-scale) + top-8 renormalized weights
inline TopKRouteResult gemma4_route_top8_fp32_ref(
    const float* logits,
    uint32_t n_experts = Gemma4Moe26BGeometry::kExperts,
    bool renormalize = true) {
    TopKRouteResult res{};
    std::vector<float> probs(n_experts, 0.0f);
    float max_v = logits[0];
    for (uint32_t i = 1; i < n_experts; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    double sum = 0.0;
    for (uint32_t i = 0; i < n_experts; ++i) {
        probs[i] = std::exp(logits[i] - max_v);
        sum += static_cast<double>(probs[i]);
    }
    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
    for (uint32_t i = 0; i < n_experts; ++i) probs[i] *= inv_sum;

    std::vector<uint32_t> order(n_experts);
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + Gemma4Moe26BGeometry::kTopK, order.end(),
                      [&](uint32_t a, uint32_t b) {
                          return (probs[a] > probs[b]) || (probs[a] == probs[b] && a < b);
                      });

    float wsum = 0.0f;
    for (uint32_t k = 0; k < Gemma4Moe26BGeometry::kTopK; ++k) {
        res.ids[k] = static_cast<int32_t>(order[k]);
        res.weights[k] = probs[order[k]];
        wsum += res.weights[k];
    }
    if (renormalize && wsum > 0.0f) {
        for (uint32_t k = 0; k < Gemma4Moe26BGeometry::kTopK; ++k) {
            res.weights[k] /= wsum;
        }
    }
    return res;
}

// 4. Decode-Only LRU Expert Cache & Linux 15.50 GiB Safe Cap Budget Planner (Strict 0-SSD)
struct Gemma4MoeCacheBudget {
    uint32_t vram_cap_mib = 15872u;       // 15.50 GiB bare-metal Linux ROCm 10.2.0
    uint32_t reserve_mib = 512u;
    uint32_t pinned_non_expert_mib = 0u;
    uint32_t kv_cache_mib = 0u;
    uint32_t scratch_mib = 870u;          // ~0.85 GiB HIP scratch
    uint32_t expert_cache_vram_mib = 0u;
    bool full_vram_resident = false;
    bool decode_only_lru = true;          // Bypass cache admission during prefill
    float recommended_cpu_miss_share = 0.90f;

    static constexpr Gemma4MoeCacheBudget plan(
        uint32_t total_expert_mib,
        uint32_t pinned_non_expert_mib,
        uint32_t kv_cache_mib,
        uint32_t scratch_mib = 870u,
        uint32_t vram_cap_mib = 15872u,
        uint32_t reserve_mib = 512u) noexcept {
        const uint32_t fixed = pinned_non_expert_mib + kv_cache_mib + scratch_mib + reserve_mib;
        const uint32_t avail = (vram_cap_mib > fixed) ? (vram_cap_mib - fixed) : 0u;
        const bool all_fit = avail >= total_expert_mib;
        const uint32_t cache_mib = all_fit ? total_expert_mib : avail;
        return Gemma4MoeCacheBudget{
            vram_cap_mib,
            reserve_mib,
            pinned_non_expert_mib,
            kv_cache_mib,
            scratch_mib,
            cache_mib,
            all_fit,
            true,
            all_fit ? 0.0f : 0.90f
        };
    }
};

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif // STRATA_KERNELS_GEMMA4_MOE_RDNA3_HPP
