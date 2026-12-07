#ifndef STRATA_KERNELS_GEMMA4_PLE_MTP_RDNA3_HPP
#define STRATA_KERNELS_GEMMA4_PLE_MTP_RDNA3_HPP

// Opt-in RDNA3 (gfx1101) Per-Layer Embeddings (PLE) Fusion & 4-Layer G-MTP Speculative
// Decoding Contracts for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B).
//
// Activation flags (ALL default OFF; Delta-KLD = 0.0 when unset):
//   - STRATA_GEMMA4_PLE_FUSE=1 : Single-launch per-layer PLE megakernel (E4B/E2B)
//   - STRATA_GEMMA4_MTP_OPT=1  : 4-layer G-MTP clustered vocab + adaptive draft length guard

#include "strata/common/adaptive_spec_controller.hpp"
#include "strata/common/rx7800xt_os_mem_guard.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata {
namespace kernels {
namespace gemma4 {

inline bool gemma4_env_flag_is_one(const char* name) noexcept {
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

inline bool is_gemma4_ple_fuse_enabled() noexcept {
    return gemma4_env_flag_is_one("STRATA_GEMMA4_PLE_FUSE");
}

inline bool is_gemma4_mtp_opt_enabled() noexcept {
    return gemma4_env_flag_is_one("STRATA_GEMMA4_MTP_OPT");
}

enum class GemmaNextSpecKind : uint8_t {
    kGemma4Mtp = 0,
    kGemmaNextEagle3 = 1,
    kGemmaNextMultiHeadMtp = 2,
};

enum class Gemma4Variant : uint8_t {
    k26BA4B = 0,
    k12BUnified = 1,
    kE4B = 2,
    kE2B = 3,
};

enum class PleQuantType : uint8_t {
    kQ2K = 0,
    kQ3K = 1,
    kQ4K = 2,
    kQ5K = 3,
    kQ6K = 4,
    kQ8_0 = 5,
    kBf16 = 6,
};

// 1. E4B / E2B Fused PLE Residual Block Contract
// g_i = x * W_gate_i (R^256)
// a_i = GELU_tanh(g_i) * p_i
// y_i = RMSNorm(a_i * W_proj_i)
// x_out = (x + y_i) * skip_scale
struct FusedPleMegakernelPlan {
    uint32_t n_layers = 42u;       // 42 for E4B, 35 for E2B
    uint32_t hidden_dim = 2560u;   // 2560 for E4B, 1536 for E2B
    uint32_t ple_dim = 256u;
    uint32_t unfused_launches_per_layer = 6u;
    uint32_t fused_launches_per_layer = 1u;

    static constexpr FusedPleMegakernelPlan for_e4b() noexcept {
        return FusedPleMegakernelPlan{42u, 2560u, 256u, 6u, 1u};
    }

    static constexpr FusedPleMegakernelPlan for_e2b() noexcept {
        return FusedPleMegakernelPlan{35u, 1536u, 256u, 6u, 1u};
    }

    // LDS required: p_i / g_i (256 * 4 B = 1 KiB) + x/y (hidden_dim * 4 B = 6..10 KiB)
    constexpr uint32_t lds_bytes() const noexcept {
        return (ple_dim + hidden_dim) * sizeof(float);
    }

    constexpr bool fits_gfx1101_lds() const noexcept {
        return lds_bytes() <= 16384u;  // <= 16 KiB -> >= 4 blocks/CU on 64 KiB LDS
    }

    constexpr uint32_t saved_launches_per_token() const noexcept {
        return n_layers * (unfused_launches_per_layer - fused_launches_per_layer);
    }
};

// Production PLE quantization quality floor (>= Q5_K recommended; Q4_K minimum)
constexpr bool is_ple_quant_recommended(PleQuantType q) noexcept {
    return static_cast<uint8_t>(q) >= static_cast<uint8_t>(PleQuantType::kQ5K);
}

// Residency selector: prefer 100% VRAM residency on 16 GB RX 7800 XT when headroom permits;
// fall back to Host RAM + 2 MiB THP only when VRAM is contested (avoids HIP Graph split).
enum class PleResidencyMode : uint8_t {
    kVramFullResident = 0,
    kHostRam2MiBThp = 1,
};

constexpr PleResidencyMode select_ple_residency(
    uint32_t total_vram_with_ple_mib,
    uint32_t safe_vram_cap_mib = 15872u) noexcept {
    return (total_vram_with_ple_mib <= safe_vram_cap_mib)
               ? PleResidencyMode::kVramFullResident
               : PleResidencyMode::kHostRam2MiBThp;
}

// Host-testable exact PLE residual block reference
inline void gemma4_ple_residual_ref(
    const float* x,            // [d]
    const float* p_i,          // [p]
    const float* w_gate,       // [p, d] row-major
    const float* w_proj,       // [d, p] row-major
    const float* rms_weight,   // [d] (nullable -> 1.0f)
    float skip_scale,
    uint32_t d,
    uint32_t p,
    float* x_out,              // [d]
    float eps = 1e-6f) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;

    std::vector<float> a(p, 0.0f);
    for (uint32_t j = 0; j < p; ++j) {
        float g = 0.0f;
        const float* row = w_gate + static_cast<size_t>(j) * d;
        for (uint32_t k = 0; k < d; ++k) g += row[k] * x[k];
        const float gelu = 0.5f * g * (1.0f + std::tanh(kSqrt2OverPi * (g + kCoeff * g * g * g)));
        a[j] = gelu * p_i[j];
    }

    std::vector<float> y(d, 0.0f);
    double ss = 0.0;
    for (uint32_t i = 0; i < d; ++i) {
        float acc = 0.0f;
        const float* row = w_proj + static_cast<size_t>(i) * p;
        for (uint32_t j = 0; j < p; ++j) acc += row[j] * a[j];
        y[i] = acc;
        ss += static_cast<double>(acc) * static_cast<double>(acc);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(d)) + eps);
    for (uint32_t i = 0; i < d; ++i) {
        const float w = rms_weight ? rms_weight[i] : 1.0f;
        const float y_norm = y[i] * inv_rms * w;
        x_out[i] = (x[i] + y_norm) * skip_scale;
    }
}

// 2. 4-Layer G-MTP Speculative Decoding Contract (Zero Drafter KV Copy)
struct ClusteredVocabHeadSpec {
    static constexpr uint32_t kVocabSize = 262144u;
    static constexpr uint32_t kNumClusters = 2048u;
    static constexpr uint32_t kTokensPerCluster = 128u;
    static constexpr uint32_t kTopClusters = 32u;

    static constexpr uint32_t effective_proj_rows() noexcept {
        return kNumClusters + kTopClusters * kTokensPerCluster;  // 2048 + 4096 = 6144
    }

    static constexpr double mac_reduction_factor() noexcept {
        return static_cast<double>(kVocabSize) / static_cast<double>(effective_proj_rows());  // ~42.67x
    }
};

struct Gemma4MtpPolicy {
    Gemma4Variant variant = Gemma4Variant::k26BA4B;
    uint32_t drafter_layers = 4u;        // 3 local + 1 global
    uint32_t drafter_dim = 1024u;        // 1024 for 26B/12B, 256 for E4B/E2B
    bool zero_drafter_kv = true;         // Cross-attends directly to target KV cache
    bool clustered_vocab_head = false;   // True on E4B/E2B (top-32 x 128 clusters)
    uint32_t recommended_draft_n = 2u;   // Optimal --spec-draft-n-max
    bool hip_graph_safe = true;          // False if rocWMMA FA (#24961) or CPU MoE (#26738)

    static constexpr Gemma4MtpPolicy resolve(
        Gemma4Variant variant,
        bool cpu_moe_offload,
        bool rocwmma_fa_enabled,
        uint32_t max_output_tokens = 512u) noexcept {
        const bool is_edge = (variant == Gemma4Variant::kE4B || variant == Gemma4Variant::kE2B);
        const uint32_t d_draft = is_edge ? 256u : 1024u;
        // Short-output guard: disable MTP on tiny answers (<=16 tokens) where drafter overhead hurts 26B-A4B (-19%)
        uint32_t n_draft = 3u;
        if (max_output_tokens <= 16u) {
            n_draft = 0u;
        } else if (variant == Gemma4Variant::k26BA4B) {
            n_draft = cpu_moe_offload ? 2u : 3u;
        } else {
            n_draft = 3u;  // 12B Unified, E4B, E2B match gamma_train=3 (up to 4 for code)
        }
        const bool graph_ok = !rocwmma_fa_enabled && !(variant == Gemma4Variant::k26BA4B && cpu_moe_offload);
        return Gemma4MtpPolicy{variant, 4u, d_draft, true, is_edge, n_draft, graph_ok};
    }

    static constexpr int resolve_spec_window(
        Gemma4Variant variant,
        bool cpu_moe_offload,
        bool rocwmma_fa_enabled,
        int64_t max_output_tokens,
        int requested_spec,
        GemmaNextSpecKind kind = GemmaNextSpecKind::kGemma4Mtp) noexcept {
        if (max_output_tokens >= 0 && max_output_tokens <= 16) return 1;
        const uint32_t cap_u32 = resolve(
            variant, cpu_moe_offload, rocwmma_fa_enabled,
            max_output_tokens > 0 ? static_cast<uint32_t>(max_output_tokens) : 512u).recommended_draft_n;
        const int base_cap = static_cast<int>(cap_u32);
        const int cap = (kind == GemmaNextSpecKind::kGemmaNextEagle3 && !cpu_moe_offload)
                            ? ((base_cap > 4) ? base_cap : 4)
                            : base_cap;
        if (cap <= 0) return 1;
        const int hi = (cap > 2) ? cap : 2;
        if (requested_spec < 1) return 1;
        return (requested_spec > hi) ? hi : requested_spec;
    }
};

// 3. Common Adaptive Speculative & OS Memory Guard Bridges (Default-OFF)
inline strata::common::AdaptiveDraftWidthController make_gemma4_adaptive_draft_controller(
    bool cpu_moe_offload = false) noexcept {
    auto ctrl = strata::common::AdaptiveDraftWidthController::for_family(
        strata::common::SpecModelFamily::Gemma4GMtp);
    if (cpu_moe_offload) {
        ctrl.set_ram_spill(true, false);
    }
    return ctrl;
}

inline strata::common::PhaseAwareTempController make_gemma4_phase_temp_controller(
    strata::common::PhaseTempConfig cfg = {}) noexcept {
    return strata::common::PhaseAwareTempController(cfg);
}

inline strata::common::LinuxColdRegionAdviceResult advise_gemma4_ple_cold_region(
    void* addr,
    size_t len,
    PleResidencyMode residency = PleResidencyMode::kHostRam2MiBThp,
    bool try_mlock = false,
    bool force_enable = false) noexcept {
    if (residency != PleResidencyMode::kHostRam2MiBThp) {
        return strata::common::LinuxColdRegionAdviceResult{};
    }
    if (!force_enable && !is_gemma4_ple_fuse_enabled() &&
        !strata::common::is_rx7800xt_os_tune_enabled()) {
        return strata::common::LinuxColdRegionAdviceResult{};
    }
    if (strata::common::is_strict_zero_ssd_enabled() &&
        !strata::common::verify_swap_used_zero()) {
        return strata::common::LinuxColdRegionAdviceResult{};
    }
    return strata::common::advise_linux_cold_region(addr, len, try_mlock);
}

inline int bound_gemma4_mtp_accepted(
    const strata::common::PhaseAwareTempController& temp_ctrl,
    int proposed_accepted,
    bool phase_transition_occurred,
    int transition_index,
    bool force_enable = false) noexcept {
    if (!force_enable && !is_gemma4_mtp_opt_enabled() &&
        !strata::common::is_phase_aware_sampling_enabled()) {
        return std::max(0, proposed_accepted);
    }
    return temp_ctrl.bound_accepted(
        proposed_accepted, phase_transition_occurred, transition_index);
}

inline int bound_gemma4_mtp_accepted(
    const strata::common::PhaseAwareTempController& temp_ctrl,
    int proposed_accepted,
    const std::vector<int32_t>& draft_tokens,
    bool force_enable = false) noexcept {
    if (!force_enable && !is_gemma4_mtp_opt_enabled() &&
        !strata::common::is_phase_aware_sampling_enabled()) {
        return std::min(std::max(0, proposed_accepted),
                        static_cast<int>(draft_tokens.size()));
    }
    return temp_ctrl.bound_accepted(proposed_accepted, draft_tokens);
}

struct Gemma4MtpRuntimeController {
    strata::common::AdaptiveDraftWidthController draft_ctrl =
        make_gemma4_adaptive_draft_controller(false);
    strata::common::PhaseAwareTempController temp_ctrl{};

    static Gemma4MtpRuntimeController create(
        bool cpu_moe_offload = false,
        strata::common::PhaseTempConfig temp_cfg = {}) noexcept {
        Gemma4MtpRuntimeController out;
        out.draft_ctrl = make_gemma4_adaptive_draft_controller(cpu_moe_offload);
        out.temp_ctrl = make_gemma4_phase_temp_controller(temp_cfg);
        return out;
    }

    bool is_enabled() const noexcept {
        return is_gemma4_mtp_opt_enabled() ||
               strata::common::is_adaptive_spec_enabled();
    }

    int select_draft_width(
        Gemma4Variant variant,
        bool cpu_moe_offload,
        bool rocwmma_fa_enabled,
        int64_t max_output_tokens,
        int remaining_tokens = -1,
        GemmaNextSpecKind kind = GemmaNextSpecKind::kGemma4Mtp,
        bool force_enable = false) const noexcept {
        if (!force_enable && !is_enabled()) {
            return 0;
        }
        const int max_new_int =
            (max_output_tokens < 0)
                ? 512
                : static_cast<int>(std::min<int64_t>(
                      max_output_tokens,
                      static_cast<int64_t>(std::numeric_limits<int>::max())));
        const int adaptive_n = draft_ctrl.select_draft_width(max_new_int, remaining_tokens);
        if (adaptive_n <= 0) {
            return 0;
        }
        const int policy_cap = Gemma4MtpPolicy::resolve_spec_window(
            variant, cpu_moe_offload, rocwmma_fa_enabled, max_output_tokens, adaptive_n, kind);
        return std::min(adaptive_n, policy_cap);
    }

    int observe_and_bound(
        int proposed_accepted,
        int drafted,
        const std::vector<int32_t>& draft_tokens,
        bool force_enable = false) noexcept {
        if (!force_enable && !is_enabled()) {
            return std::min(std::max(0, proposed_accepted),
                            static_cast<int>(draft_tokens.size()));
        }
        const int bounded = bound_gemma4_mtp_accepted(
            temp_ctrl, proposed_accepted, draft_tokens, force_enable);
        draft_ctrl.observe(bounded, drafted);
        return bounded;
    }
};

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif  // STRATA_KERNELS_GEMMA4_PLE_MTP_RDNA3_HPP
