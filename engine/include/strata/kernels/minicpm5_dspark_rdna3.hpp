#pragma once

// ============================================================================
// Strata Engine - MiniCPM5-15B-A2.5B-DSpark Speculative Decoding Kernel Header
// Target: AMD Radeon RX 7800 XT (RDNA3 / gfx1101, 16 GiB GDDR6, 64 MiB MALL)
// Draft:  openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (5L, 428.6M params, 0.8032 GiB BF16)
// Safety: Opt-in default-OFF (STRATA_MINICPM5_DSPARK=1), lossless (Delta-KLD = 0.0)
// ============================================================================

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace kernels {
namespace minicpm5_dspark {

struct MiniCPM5DSparkSpec {
    static constexpr uint32_t kTargetNumLayers          = 28u;
    static constexpr uint32_t kTargetHiddenSize         = 2048u;
    static constexpr uint32_t kTargetVocabSize          = 130560u;
    static constexpr uint32_t kTargetNumKVHeads         = 2u;
    static constexpr uint32_t kTargetHeadDim            = 128u;
    static constexpr uint32_t kDraftNumLayers           = 5u;
    static constexpr uint32_t kCombinedKvLayers         = kTargetNumLayers + kDraftNumLayers;  // 33
    static constexpr uint64_t kDraftGgufBf16Bytes       = 862445472ull;  // 0.8032 GiB exact
    static constexpr uint32_t kMaxBlockSize             = 7u;
    static constexpr uint32_t kHybridBlockSizeLight     = 5u;
    static constexpr uint32_t kHybridBlockSizeHeavy     = 4u;
    static constexpr uint32_t kShortOutputGuardTokens   = 16u;
    static constexpr uint64_t kLinuxSafeVramMib         = 15872ull;  // 15.50 GiB
    static constexpr uint64_t kWin11SafeVramMib         = 14848ull;  // 14.50 GiB
    static constexpr std::array<uint32_t, 5> kCaptureLayers = {1u, 7u, 13u, 19u, 25u};
};

inline bool is_dspark_enabled() noexcept {
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, "STRATA_MINICPM5_DSPARK") != 0 || buf == nullptr) return false;
    const bool on = (buf[0] == '1' && buf[1] == '\0');
    std::free(buf);
    return on;
#else
    const char* raw = std::getenv("STRATA_MINICPM5_DSPARK");
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
#endif
}

enum class ReasoningMode : uint8_t { NonThinking = 0, Thinking = 1 };
enum class WorkloadDomain : uint8_t { Aggregate = 0, Math = 1, Code = 2, General = 3 };
enum class KvPrecision : uint8_t { F16 = 0, Q8_0 = 1, K8V4 = 2, Q4_0 = 3 };

struct AcceptancePrior {
    float mean_accept_t0;
    float mean_accept_t1;
    float min_cum_survival;
};

constexpr AcceptancePrior get_acceptance_prior(ReasoningMode mode, WorkloadDomain domain) noexcept {
    if (mode == ReasoningMode::Thinking) {
        switch (domain) {
            case WorkloadDomain::Math:      return {4.98f, 4.38f, 0.22f};
            case WorkloadDomain::Code:      return {4.41f, 3.76f, 0.25f};
            case WorkloadDomain::General:   return {3.67f, 2.97f, 0.30f};
            case WorkloadDomain::Aggregate: return {4.12f, 3.46f, 0.26f};
        }
    } else {
        switch (domain) {
            case WorkloadDomain::Math:      return {5.77f, 5.32f, 0.18f};
            case WorkloadDomain::Code:      return {4.66f, 3.96f, 0.24f};
            case WorkloadDomain::General:   return {2.89f, 2.59f, 0.38f};
            case WorkloadDomain::Aggregate: return {3.82f, 3.40f, 0.28f};
        }
    }
    return {4.12f, 3.46f, 0.26f};
}

// Exact GGML block-scaled KV bytes per token for N layers (2 KV heads x 128 head_dim = 256 elems/K or V)
constexpr uint64_t kv_bytes_per_token_layers(uint32_t n_layers, KvPrecision prec) noexcept {
    const uint64_t blocks = (MiniCPM5DSparkSpec::kTargetNumKVHeads * MiniCPM5DSparkSpec::kTargetHeadDim) / 32u;  // 8
    uint64_t per_layer = 0u;
    switch (prec) {
        case KvPrecision::F16:  per_layer = 2u * 256u * 2u; break;         // 1024 B
        case KvPrecision::Q8_0: per_layer = blocks * (34u + 34u); break;   // 544 B
        case KvPrecision::K8V4: per_layer = blocks * (34u + 18u); break;   // 416 B
        case KvPrecision::Q4_0: per_layer = blocks * (18u + 18u); break;   // 288 B
    }
    return static_cast<uint64_t>(n_layers) * per_layer;
}

struct CombinedVramBudget {
    uint64_t target_weights_bytes = 0u;
    uint64_t draft_weights_bytes  = MiniCPM5DSparkSpec::kDraftGgufBf16Bytes;
    uint64_t target_kv_bytes      = 0u;
    uint64_t draft_kv_bytes       = 0u;
    uint64_t total_bytes          = 0u;
    bool     fits_linux_1550gib   = false;
    bool     fits_win11_1450gib   = false;
};

constexpr CombinedVramBudget estimate_combined_vram(
    uint64_t target_weight_bytes,
    uint32_t ctx_tokens,
    KvPrecision kv_prec,
    uint64_t scratch_bytes = 768ull * 1024ull * 1024ull) noexcept {
    CombinedVramBudget b{};
    b.target_weights_bytes = target_weight_bytes;
    b.draft_weights_bytes  = MiniCPM5DSparkSpec::kDraftGgufBf16Bytes;
    b.target_kv_bytes      = kv_bytes_per_token_layers(MiniCPM5DSparkSpec::kTargetNumLayers, kv_prec) * ctx_tokens;
    b.draft_kv_bytes       = kv_bytes_per_token_layers(MiniCPM5DSparkSpec::kDraftNumLayers, kv_prec) * ctx_tokens;
    b.total_bytes          = b.target_weights_bytes + b.draft_weights_bytes + b.target_kv_bytes + b.draft_kv_bytes + scratch_bytes;
    b.fits_linux_1550gib   = b.total_bytes <= (MiniCPM5DSparkSpec::kLinuxSafeVramMib * 1024ull * 1024ull);
    b.fits_win11_1450gib   = b.total_bytes <= (MiniCPM5DSparkSpec::kWin11SafeVramMib * 1024ull * 1024ull);
    return b;
}

struct DSparkPolicy {
    bool     enabled               = false;
    bool     bypassed_short_output = false;
    uint32_t block_size            = 0u;
    float    min_cum_survival      = 0.26f;

    static constexpr DSparkPolicy resolve(
        bool opt_in_enabled,
        uint32_t max_new_tokens,
        float host_spill_fraction,
        ReasoningMode mode = ReasoningMode::Thinking,
        WorkloadDomain domain = WorkloadDomain::Aggregate) noexcept {
        DSparkPolicy p{};
        if (!opt_in_enabled) return p;
        if (max_new_tokens <= MiniCPM5DSparkSpec::kShortOutputGuardTokens) {
            p.bypassed_short_output = true;
            return p;
        }
        p.enabled = true;
        if (host_spill_fraction <= 0.0f) {
            p.block_size = MiniCPM5DSparkSpec::kMaxBlockSize;  // 7
        } else if (host_spill_fraction <= 0.25f) {
            p.block_size = MiniCPM5DSparkSpec::kHybridBlockSizeLight;  // 5
        } else {
            p.block_size = MiniCPM5DSparkSpec::kHybridBlockSizeHeavy;  // 4
        }
        p.min_cum_survival = get_acceptance_prior(mode, domain).min_cum_survival;
        return p;
    }
};

struct DSparkStepResult {
    uint32_t accepted_draft = 0u;
    uint32_t accepted_total = 0u;  // accepted_draft + 1 bonus/corrected token
    uint64_t next_kv_pos    = 0u;
};

// Lossless greedy verification for block_size = 7 (Delta-KLD = 0.0)
constexpr DSparkStepResult verify_block7_greedy(
    uint64_t kv_pos,
    const std::array<int32_t, MiniCPM5DSparkSpec::kMaxBlockSize>& draft_toks,
    const std::array<int32_t, MiniCPM5DSparkSpec::kMaxBlockSize + 1u>& target_argmax) noexcept {
    uint32_t k = 0u;
    while (k < MiniCPM5DSparkSpec::kMaxBlockSize && draft_toks[k] == target_argmax[k]) {
        ++k;
    }
    return {k, k + 1u, kv_pos + k + 1u};
}

}  // namespace minicpm5_dspark
}  // namespace kernels
}  // namespace strata
