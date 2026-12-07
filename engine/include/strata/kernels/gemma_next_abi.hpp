#pragma once

// Unified C++17 Kernel ABI for Gemma 4 (26B-A4B, 12B Unified, E4B, E2B) and
// future Gemma 5 (Gemma-Next) primitives.
//
// Activation:
//   - Default OFF: STRATA_GEMMA_NEXT_OPT=0 (compile-time & runtime).
//   - Zero overhead and Delta-KLD = 0.0 when disabled.
//   - Opt-in via compile flag -DSTRATA_GEMMA_NEXT_OPT=1 or runtime env STRATA_GEMMA_NEXT_OPT=1.
//
// Portability:
//   - Strict C++17, standalone standard headers only (no Windows.h macro clashes,
//     MSVC _dupenv_s safe env lookup, GCC/Clang/MSVC/HIPCC compatible).
//   - All ABI descriptor structs are standard-layout and trivially copyable for
//     C/C++ shared-library boundaries and direct GPU constant-memory upload.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#ifndef STRATA_GEMMA_NEXT_OPT
#define STRATA_GEMMA_NEXT_OPT 0
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_GN_HD __host__ __device__
#else
#define STRATA_GN_HD
#endif

#if defined(__GNUC__) || defined(__clang__)
#define STRATA_GN_LIKELY(x)   __builtin_expect(!!(x), 1)
#define STRATA_GN_UNLIKELY(x) __builtin_expect(!!(x), 0)
#else
#define STRATA_GN_LIKELY(x)   (x)
#define STRATA_GN_UNLIKELY(x) (x)
#endif

namespace strata {
namespace kernels {
namespace gemma_next {

constexpr uint16_t kAbiVersionMajor = 1u;
constexpr uint16_t kAbiVersionMinor = 0u;
constexpr uint32_t kAbiVersion      = (static_cast<uint32_t>(kAbiVersionMajor) << 16u) |
                                      static_cast<uint32_t>(kAbiVersionMinor);

constexpr uint32_t kMaxLayers         = 256u;
constexpr uint32_t kMaxRecursionDepth = 8u;
constexpr uint32_t kMaxEagleTaps      = 4u;
constexpr uint16_t kInvalidLayer      = 0xFFFFu;
constexpr uint16_t kNoKvSlot          = 0xFFFFu;

inline int read_env_binary_flag(const char* name) noexcept {
    if (name == nullptr) {
        return -1;
    }
#if defined(_WIN32) && defined(_MSC_VER)
    char* buf = nullptr;
    size_t len = 0;
    if (_dupenv_s(&buf, &len, name) != 0 || buf == nullptr) {
        return -1;
    }
    int result = -1;
    if (buf[0] == '1' && buf[1] == '\0') {
        result = 1;
    } else if (buf[0] == '0' && buf[1] == '\0') {
        result = 0;
    }
    std::free(buf);
    return result;
#else
    const char* env = std::getenv(name);
    if (env == nullptr) {
        return -1;
    }
    if (env[0] == '1' && env[1] == '\0') {
        return 1;
    }
    if (env[0] == '0' && env[1] == '\0') {
        return 0;
    }
    return -1;
#endif
}

inline bool is_gemma_next_opt_enabled() noexcept {
    static const bool kEnabled = []() noexcept -> bool {
        const int runtime_flag = read_env_binary_flag("STRATA_GEMMA_NEXT_OPT");
        if (runtime_flag == 0) {
            return false;
        }
        if (runtime_flag == 1) {
            return true;
        }
        return (STRATA_GEMMA_NEXT_OPT != 0);
    }();
    return STRATA_GN_UNLIKELY(kEnabled);
}

inline bool probe_gemma_next_opt_env() noexcept {
    const int runtime_flag = read_env_binary_flag("STRATA_GEMMA_NEXT_OPT");
    if (runtime_flag == 0) return false;
    if (runtime_flag == 1) return true;
    return (STRATA_GEMMA_NEXT_OPT != 0);
}

STRATA_GN_HD constexpr uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return (a < b) ? a : b;
}

STRATA_GN_HD constexpr uint32_t max_u32(uint32_t a, uint32_t b) noexcept {
    return (a > b) ? a : b;
}

enum class ModelFamily : uint8_t {
    kGemma4_26B_A4B     = 0,
    kGemma4_12B_Unified = 1,
    kGemma4_E4B         = 2,
    kGemma4_E2B         = 3,
    kGemmaNext_Custom   = 4,
};

enum class LayerMixKind : uint8_t {
    SWA               = 0,
    GLOBAL_KV_TIED    = 1,
    GLOBAL_COMPACT_KV = 2,
    LINEAR_RECURRENT  = 3,
    LINEAR_GDN        = 4,
    SHARED_KV         = 5,
};

enum class KvPrecision : uint8_t {
    kFp16    = 0,
    kBf16    = 1,
    kQ8_0    = 2,
    kK8V4    = 3,
    kQ4_0    = 4,
    kFp8E4M3 = 5,
};

enum class HeadDimClass : uint16_t {
    kD128  = 128u,
    kD256  = 256u,
    kD512  = 512u,
    kD768  = 768u,
    kD1024 = 1024u,
};

STRATA_GN_HD constexpr bool is_supported_head_dim(uint32_t head_dim) noexcept {
    return head_dim == 128u || head_dim == 256u || head_dim == 512u ||
           head_dim == 768u || head_dim == 1024u;
}

STRATA_GN_HD constexpr bool is_attention_mix(LayerMixKind k) noexcept {
    return k == LayerMixKind::SWA ||
           k == LayerMixKind::GLOBAL_KV_TIED ||
           k == LayerMixKind::GLOBAL_COMPACT_KV ||
           k == LayerMixKind::SHARED_KV;
}

STRATA_GN_HD constexpr bool is_linear_mix(LayerMixKind k) noexcept {
    return k == LayerMixKind::LINEAR_RECURRENT ||
           k == LayerMixKind::LINEAR_GDN;
}

STRATA_GN_HD constexpr bool owns_attention_kv(LayerMixKind k) noexcept {
    return k == LayerMixKind::SWA ||
           k == LayerMixKind::GLOBAL_KV_TIED ||
           k == LayerMixKind::GLOBAL_COMPACT_KV;
}

STRATA_GN_HD constexpr bool is_global_attention_mix(LayerMixKind k) noexcept {
    return k == LayerMixKind::GLOBAL_KV_TIED ||
           k == LayerMixKind::GLOBAL_COMPACT_KV;
}

struct CompactKvRowLayout {
    uint32_t head_dim       = 512u;
    uint32_t rot_dim        = 128u;
    uint32_t unrot_dim      = 384u;
    uint32_t compact_stride = 640u;

    STRATA_GN_HD static constexpr CompactKvRowLayout make(
        uint32_t head_dim,
        uint32_t rot_dim) noexcept {
        const uint32_t clamped_rot = min_u32(rot_dim, head_dim);
        return CompactKvRowLayout{
            head_dim,
            clamped_rot,
            head_dim - clamped_rot,
            head_dim + clamped_rot
        };
    }

    STRATA_GN_HD constexpr bool is_valid() const noexcept {
        return is_supported_head_dim(head_dim) &&
               rot_dim > 0u &&
               rot_dim < head_dim &&
               (rot_dim % 64u) == 0u &&
               (unrot_dim % 64u) == 0u &&
               compact_stride == (head_dim + rot_dim);
    }

    STRATA_GN_HD constexpr uint32_t k_offset() const noexcept { return 0u; }
    STRATA_GN_HD constexpr uint32_t v_offset() const noexcept { return rot_dim; }

    STRATA_GN_HD constexpr float memory_reduction_ratio() const noexcept {
        return head_dim > 0u
                   ? (1.0f - static_cast<float>(compact_stride) / static_cast<float>(2u * head_dim))
                   : 0.0f;
    }

    static void fold_knorm_into_qnorm(
        const CompactKvRowLayout& layout,
        const float* q_norm_in,
        const float* k_norm_in,
        float* q_norm_out) noexcept {
        for (uint32_t i = 0u; i < layout.rot_dim; ++i) {
            q_norm_out[i] = q_norm_in[i];
        }
        for (uint32_t i = layout.rot_dim; i < layout.head_dim; ++i) {
            q_norm_out[i] = q_norm_in[i] * k_norm_in[i];
        }
    }

    static void permute_head_vec_for_v_view(
        const CompactKvRowLayout& layout,
        const float* in_head,
        float* out_head) noexcept {
        std::memcpy(out_head, in_head + layout.rot_dim, layout.unrot_dim * sizeof(float));
        std::memcpy(out_head + layout.unrot_dim, in_head, layout.rot_dim * sizeof(float));
    }

    static void pack_row(
        const CompactKvRowLayout& layout,
        const float* k_rot,
        const float* v_base,
        float* compact_row) noexcept {
        std::memcpy(compact_row, k_rot, layout.rot_dim * sizeof(float));
        std::memcpy(compact_row + layout.rot_dim, v_base + layout.rot_dim, layout.unrot_dim * sizeof(float));
        std::memcpy(compact_row + layout.head_dim, v_base, layout.rot_dim * sizeof(float));
    }
};

struct HeadDimTilePlan {
    uint32_t    head_dim        = 512u;
    uint32_t    tile_m          = 32u;
    uint32_t    tile_n          = 32u;
    uint32_t    chunk_k         = 64u;
    uint32_t    num_chunks      = 8u;
    uint32_t    lds_pad_f16     = 8u;
    uint32_t    vgpr_cap        = 64u;
    uint32_t    lds_limit_bytes = 65536u;
    KvPrecision kv_prec         = KvPrecision::kFp16;
    uint8_t     chunk_qk        = 1u;
    uint8_t     chunk_pv        = 1u;
    uint8_t     use_wmma        = 0u;
    uint8_t     compact_kv      = 1u;

    STRATA_GN_HD constexpr uint32_t effective_stride_f16() const noexcept {
        return ((chunk_qk && chunk_pv) ? chunk_k : head_dim) + lds_pad_f16;
    }

    STRATA_GN_HD constexpr uint32_t estimated_lds_bytes() const noexcept {
        const uint32_t kv_tile_bytes = tile_n * effective_stride_f16() * sizeof(uint16_t);
        const uint32_t score_bytes   = tile_n * sizeof(float) * 4u;
        return kv_tile_bytes + score_bytes;
    }

    STRATA_GN_HD constexpr uint32_t blocks_per_cu_by_lds() const noexcept {
        const uint32_t b = estimated_lds_bytes();
        return (b == 0u) ? 0u : (lds_limit_bytes / b);
    }

    STRATA_GN_HD constexpr bool is_valid_gfx1101(bool is_global_layer) const noexcept {
        if (!is_supported_head_dim(head_dim)) return false;
        if (chunk_k == 0u || (head_dim % chunk_k) != 0u) return false;
        if (vgpr_cap > 64u) return false;
        if (head_dim >= 512u && chunk_qk && !chunk_pv) return false;
        if (head_dim >= 512u && chunk_qk && tile_n >= 64u) return false;
        if (head_dim >= 512u && use_wmma) return false;
        if (kv_prec == KvPrecision::kFp8E4M3) return false;
        if (is_global_layer && head_dim >= 512u &&
            (kv_prec == KvPrecision::kQ4_0 || kv_prec == KvPrecision::kK8V4)) {
            return false;
        }
        return estimated_lds_bytes() <= lds_limit_bytes;
    }
};

STRATA_GN_HD constexpr HeadDimTilePlan resolve_rdna3_tile_plan(
    uint32_t head_dim,
    LayerMixKind mix,
    KvPrecision kv_prec = KvPrecision::kFp16,
    uint32_t lds_limit_bytes = 65536u) noexcept {
    const uint8_t compact = (mix == LayerMixKind::GLOBAL_COMPACT_KV) ? 1u : 0u;
    if (head_dim <= 128u) {
        return HeadDimTilePlan{
            128u, 32u, 64u, 128u, 1u, 8u, 64u, lds_limit_bytes, kv_prec, 0u, 0u, 1u, compact
        };
    }
    if (head_dim <= 256u) {
        return HeadDimTilePlan{
            256u, 32u, 32u, 256u, 1u, 8u, 64u, lds_limit_bytes, kv_prec, 0u, 0u, 1u, compact
        };
    }
    const uint32_t kc = 64u;
    return HeadDimTilePlan{
        head_dim, 32u, 32u, kc, head_dim / kc, 8u, 64u, lds_limit_bytes, kv_prec, 1u, 1u, 0u, compact
    };
}

enum class KvShareMode : uint8_t {
    kSelfOwned         = 0,
    kShareFullKV       = 1,
    kShareKOnly        = 2,
    kShareVOnly        = 3,
    kShareFirstRecurse = 4,
};

struct LayerAbiDesc {
    uint16_t     layer_index      = 0u;
    uint16_t     donor_layer      = kInvalidLayer;
    uint16_t     kv_pool_slot     = kNoKvSlot;
    uint16_t     head_dim         = 256u;
    uint16_t     rot_dim          = 256u;
    uint16_t     n_head_q         = 8u;
    uint16_t     n_head_kv        = 2u;
    uint16_t     mor_block_id     = 0xFFFFu;
    uint32_t     swa_window       = 0u;
    uint32_t     linear_state_dim = 0u;
    uint16_t     linear_conv_k    = 0u;
    uint16_t     linear_chunk     = 0u;
    float        rope_theta       = 10000.0f;
    LayerMixKind mix_kind         = LayerMixKind::SWA;
    KvShareMode  kv_share_mode    = KvShareMode::kSelfOwned;
    KvPrecision  kv_prec          = KvPrecision::kFp16;
    uint8_t      has_moe          = 0u;
    uint8_t      has_ple          = 0u;
    uint8_t      k_eq_v           = 0u;
    uint8_t      reserved[2]      = {0u, 0u};
};

struct CrossLayerKvDag {
    uint32_t n_layers = 0u;
    std::array<uint16_t, kMaxLayers>    donor{};
    std::array<KvShareMode, kMaxLayers> mode{};
    std::array<uint16_t, kMaxLayers>    kv_slot{};

    STRATA_GN_HD constexpr void reset(uint32_t num_layers) noexcept {
        n_layers = min_u32(num_layers, kMaxLayers);
        for (uint32_t i = 0u; i < kMaxLayers; ++i) {
            donor[i]   = static_cast<uint16_t>(i);
            mode[i]    = KvShareMode::kSelfOwned;
            kv_slot[i] = kNoKvSlot;
        }
    }

    STRATA_GN_HD constexpr bool set_edge(
        uint16_t consumer_layer,
        uint16_t donor_layer,
        KvShareMode share_mode = KvShareMode::kShareFullKV) noexcept {
        if (consumer_layer >= n_layers || donor_layer >= consumer_layer) {
            return false;
        }
        donor[consumer_layer] = donor_layer;
        mode[consumer_layer]  = share_mode;
        return true;
    }

    STRATA_GN_HD constexpr uint16_t resolve_root_donor(uint16_t layer_idx) const noexcept {
        if (layer_idx >= n_layers) return kInvalidLayer;
        uint16_t cur = layer_idx;
        for (uint32_t hop = 0u; hop < n_layers; ++hop) {
            if (mode[cur] == KvShareMode::kSelfOwned || donor[cur] == cur) {
                return cur;
            }
            const uint16_t next = donor[cur];
            if (next >= cur || next >= n_layers) {
                return kInvalidLayer;
            }
            cur = next;
        }
        return kInvalidLayer;
    }

    STRATA_GN_HD constexpr bool validate_dag() const noexcept {
        if (n_layers > kMaxLayers) return false;
        for (uint32_t i = 0u; i < n_layers; ++i) {
            if (mode[i] == KvShareMode::kSelfOwned) {
                if (donor[i] != i && donor[i] != kInvalidLayer) return false;
            } else {
                if (donor[i] >= i) return false;
                if (resolve_root_donor(static_cast<uint16_t>(i)) == kInvalidLayer) return false;
            }
        }
        return true;
    }

    STRATA_GN_HD constexpr uint32_t assign_physical_kv_slots(
        const std::array<LayerAbiDesc, kMaxLayers>& layers) noexcept {
        uint16_t next_slot = 0u;
        for (uint32_t i = 0u; i < n_layers; ++i) {
            if (owns_attention_kv(layers[i].mix_kind) && mode[i] == KvShareMode::kSelfOwned) {
                kv_slot[i] = next_slot++;
            } else {
                kv_slot[i] = kNoKvSlot;
            }
        }
        for (uint32_t i = 0u; i < n_layers; ++i) {
            if (mode[i] != KvShareMode::kSelfOwned && is_attention_mix(layers[i].mix_kind)) {
                const uint16_t root = resolve_root_donor(static_cast<uint16_t>(i));
                if (root != kInvalidLayer && owns_attention_kv(layers[root].mix_kind)) {
                    kv_slot[i] = kv_slot[root];
                }
            }
        }
        return next_slot;
    }

    STRATA_GN_HD constexpr double kv_savings_ratio(
        uint32_t attention_layer_count,
        uint32_t owned_kv_slots) const noexcept {
        if (attention_layer_count == 0u || owned_kv_slots > attention_layer_count) return 0.0;
        return static_cast<double>(attention_layer_count - owned_kv_slots) /
               static_cast<double>(attention_layer_count);
    }
};

enum class MorRoutingKind : uint8_t {
    kDisabled     = 0,
    kFixedDepth   = 1,
    kExpertChoice = 2,
    kTokenChoice  = 3,
};

enum class MorKvPolicy : uint8_t {
    kNone                = 0,
    kRecursionWiseCache  = 1,
    kFirstRecursionShare = 2,
};

enum class MorSharingTopology : uint8_t {
    kNone           = 0,
    kMiddleCycle    = 1,
    kFullCycle      = 2,
    kMiddleSequence = 3,
};

struct MorDepthMetadata {
    MorRoutingKind     routing_kind                     = MorRoutingKind::kDisabled;
    MorKvPolicy        kv_policy                        = MorKvPolicy::kNone;
    MorSharingTopology sharing_topology                 = MorSharingTopology::kNone;
    uint8_t            enable_continuous_depth_batching = 0u;
    uint16_t           min_recursion_depth              = 1u;
    uint16_t           max_recursion_depth              = 1u;
    uint16_t           block_start_layer                = 0u;
    uint16_t           block_end_layer                  = 0u;
    uint16_t           test_time_depth_override         = 0u;
    uint16_t           reserved                         = 0u;
    float              router_sigmoid_threshold         = 0.5f;
    std::array<float, kMaxRecursionDepth> capacity_schedule{
        1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f
    };

    STRATA_GN_HD constexpr bool is_enabled() const noexcept {
        return routing_kind != MorRoutingKind::kDisabled && max_recursion_depth > 1u;
    }

    STRATA_GN_HD constexpr uint16_t effective_max_depth() const noexcept {
        if (!is_enabled()) return 1u;
        const uint16_t d = (test_time_depth_override > 0u) ? test_time_depth_override : max_recursion_depth;
        return (d > kMaxRecursionDepth) ? static_cast<uint16_t>(kMaxRecursionDepth) : d;
    }

    STRATA_GN_HD constexpr float estimated_kv_factor() const noexcept {
        if (!is_enabled()) return 1.0f;
        const uint16_t r_max = effective_max_depth();
        if (kv_policy == MorKvPolicy::kFirstRecursionShare) {
            return 1.0f / static_cast<float>(r_max);
        }
        float sum = 0.0f;
        for (uint16_t r = 0u; r < r_max; ++r) {
            const float cap = (capacity_schedule[r] > 0.0f) ? capacity_schedule[r] : 1.0f;
            sum += cap;
        }
        return sum / static_cast<float>(r_max);
    }

    STRATA_GN_HD constexpr bool validate(uint32_t n_layers) const noexcept {
        if (routing_kind == MorRoutingKind::kDisabled) {
            return max_recursion_depth <= 1u;
        }
        if (min_recursion_depth == 0u || max_recursion_depth < min_recursion_depth ||
            max_recursion_depth > kMaxRecursionDepth) {
            return false;
        }
        if (block_start_layer >= block_end_layer || block_end_layer > n_layers) {
            return false;
        }
        if (routing_kind == MorRoutingKind::kExpertChoice) {
            for (uint16_t r = 0u; r < max_recursion_depth; ++r) {
                if (capacity_schedule[r] <= 0.0f || capacity_schedule[r] > 1.0f) return false;
                if (r > 0u && capacity_schedule[r] > capacity_schedule[r - 1u]) return false;
            }
        }
        return true;
    }
};

enum class SpecDraftKind : uint8_t {
    NONE           = 0,
    G_MTP_4L       = 1,
    EAGLE3         = 2,
    MULTI_HEAD_MTP = 3,
};

struct ClusteredVocabDesc {
    uint32_t vocab_size         = 262144u;
    uint32_t n_clusters         = 2048u;
    uint32_t tokens_per_cluster = 128u;
    uint32_t top_clusters       = 32u;

    STRATA_GN_HD constexpr uint32_t effective_proj_rows() const noexcept {
        return n_clusters + top_clusters * tokens_per_cluster;
    }

    STRATA_GN_HD constexpr double mac_reduction_factor() const noexcept {
        const uint32_t rows = effective_proj_rows();
        return (rows > 0u) ? (static_cast<double>(vocab_size) / static_cast<double>(rows)) : 1.0;
    }
};

struct SpecDraftDescriptor {
    SpecDraftKind      kind                 = SpecDraftKind::NONE;
    uint8_t            zero_drafter_kv      = 0u;
    uint8_t            use_clustered_vocab  = 0u;
    uint8_t            hip_graph_safe       = 1u;
    uint16_t           n_draft_layers       = 0u;
    uint16_t           draft_hidden_dim     = 0u;
    uint16_t           max_draft_tokens     = 0u;
    uint16_t           tree_width           = 1u;
    uint16_t           short_output_guard   = 16u;
    uint16_t           n_eagle_taps         = 0u;
    std::array<uint16_t, kMaxEagleTaps> eagle_tap_layers{
        kInvalidLayer, kInvalidLayer, kInvalidLayer, kInvalidLayer
    };
    ClusteredVocabDesc clustered_vocab{};

    STRATA_GN_HD constexpr bool is_enabled() const noexcept {
        return kind != SpecDraftKind::NONE && max_draft_tokens > 0u;
    }

    STRATA_GN_HD constexpr uint16_t resolve_draft_len(
        uint32_t max_output_tokens,
        bool cpu_moe_offload) const noexcept {
        if (!is_enabled()) return 0u;
        if (max_output_tokens > 0u && max_output_tokens <= short_output_guard) {
            return 0u;
        }
        if (cpu_moe_offload && max_draft_tokens > 2u) {
            return 2u;
        }
        return max_draft_tokens;
    }

    STRATA_GN_HD constexpr bool validate(uint32_t target_n_layers) const noexcept {
        if (kind == SpecDraftKind::NONE) return true;
        if (max_draft_tokens == 0u || draft_hidden_dim == 0u) return false;
        if (kind == SpecDraftKind::G_MTP_4L) {
            return n_draft_layers == 4u && zero_drafter_kv == 1u;
        }
        if (kind == SpecDraftKind::EAGLE3) {
            if (n_eagle_taps == 0u || n_eagle_taps > kMaxEagleTaps || tree_width == 0u) {
                return false;
            }
            for (uint16_t i = 0u; i < n_eagle_taps; ++i) {
                if (eagle_tap_layers[i] >= target_n_layers) return false;
            }
            return true;
        }
        return n_draft_layers >= 1u;
    }
};

struct GemmaNextModelAbi {
    uint32_t         abi_version          = kAbiVersion;
    ModelFamily      family               = ModelFamily::kGemmaNext_Custom;
    uint8_t          reserved[3]          = {0u, 0u, 0u};
    uint32_t         n_layers             = 0u;
    uint32_t         n_embd               = 0u;
    uint32_t         native_max_ctx       = 262144u;
    float            final_logit_softcap  = 30.0f;
    float            attention_scale      = 1.0f;
    std::array<LayerAbiDesc, kMaxLayers> layers{};
    CrossLayerKvDag  kv_dag{};
    MorDepthMetadata mor{};
    SpecDraftDescriptor spec{};

    STRATA_GN_HD constexpr uint32_t count_mix(LayerMixKind kind) const noexcept {
        uint32_t c = 0u;
        for (uint32_t i = 0u; i < n_layers && i < kMaxLayers; ++i) {
            if (layers[i].mix_kind == kind) ++c;
        }
        return c;
    }

    STRATA_GN_HD constexpr uint64_t linear_state_bytes_fp32(uint32_t parallel_slots = 1u) const noexcept {
        uint64_t total = 0u;
        for (uint32_t i = 0u; i < n_layers && i < kMaxLayers; ++i) {
            const auto& L = layers[i];
            if (is_linear_mix(L.mix_kind)) {
                const uint64_t mat_elems = static_cast<uint64_t>(L.n_head_kv) *
                                           static_cast<uint64_t>(L.head_dim) *
                                           static_cast<uint64_t>(L.linear_state_dim);
                const uint64_t conv_elems = (L.linear_conv_k > 1u)
                    ? static_cast<uint64_t>(L.linear_conv_k - 1u) * static_cast<uint64_t>(L.n_head_kv) * L.head_dim
                    : 0u;
                total += (mat_elems + conv_elems) * sizeof(float) * parallel_slots;
            }
        }
        return total;
    }

    STRATA_GN_HD constexpr bool validate() const noexcept {
        if (abi_version != kAbiVersion || n_layers == 0u || n_layers > kMaxLayers) return false;
        if (!kv_dag.validate_dag()) return false;
        if (!mor.validate(n_layers)) return false;
        if (!spec.validate(n_layers)) return false;
        for (uint32_t i = 0u; i < n_layers; ++i) {
            const auto& L = layers[i];
            if (is_attention_mix(L.mix_kind)) {
                if (!is_supported_head_dim(L.head_dim)) return false;
                if (L.mix_kind == LayerMixKind::GLOBAL_COMPACT_KV) {
                    const auto layout = CompactKvRowLayout::make(L.head_dim, L.rot_dim);
                    if (!layout.is_valid()) return false;
                }
            }
            if (L.mix_kind == LayerMixKind::SHARED_KV) {
                const uint16_t root = kv_dag.resolve_root_donor(static_cast<uint16_t>(i));
                if (root == kInvalidLayer || !owns_attention_kv(layers[root].mix_kind)) return false;
                if (layers[root].head_dim != L.head_dim || layers[root].n_head_kv != L.n_head_kv) return false;
            }
        }
        return true;
    }
};

inline GemmaNextModelAbi make_gemma4_12b_unified_abi(bool compact_kv = true) noexcept {
    GemmaNextModelAbi abi{};
    abi.family = ModelFamily::kGemma4_12B_Unified;
    abi.n_layers = 48u;
    abi.n_embd = 3840u;
    abi.native_max_ctx = 262144u;
    abi.kv_dag.reset(48u);
    for (uint32_t i = 0u; i < 48u; ++i) {
        const bool is_global = ((i + 1u) % 6u == 0u);
        auto& L = abi.layers[i];
        L.layer_index = static_cast<uint16_t>(i);
        L.head_dim    = is_global ? 512u : 256u;
        L.rot_dim     = is_global ? 128u : 256u;
        L.n_head_q    = 16u;
        L.n_head_kv   = is_global ? 1u : 8u;
        L.swa_window  = is_global ? 0u : 1024u;
        L.rope_theta  = is_global ? 1000000.0f : 10000.0f;
        L.mix_kind    = is_global
                            ? (compact_kv ? LayerMixKind::GLOBAL_COMPACT_KV : LayerMixKind::GLOBAL_KV_TIED)
                            : LayerMixKind::SWA;
        L.k_eq_v      = is_global ? 1u : 0u;
    }
    abi.kv_dag.assign_physical_kv_slots(abi.layers);
    abi.spec.kind             = SpecDraftKind::G_MTP_4L;
    abi.spec.zero_drafter_kv  = 1u;
    abi.spec.n_draft_layers   = 4u;
    abi.spec.draft_hidden_dim = 1024u;
    abi.spec.max_draft_tokens = 3u;
    return abi;
}

inline GemmaNextModelAbi make_gemma4_e4b_abi() noexcept {
    GemmaNextModelAbi abi{};
    abi.family = ModelFamily::kGemma4_E4B;
    abi.n_layers = 42u;
    abi.n_embd = 2560u;
    abi.native_max_ctx = 131072u;
    abi.kv_dag.reset(42u);
    for (uint32_t i = 0u; i < 42u; ++i) {
        const bool is_global = ((i + 1u) % 6u == 0u);
        const bool is_shared = (i >= 24u);
        auto& L = abi.layers[i];
        L.layer_index = static_cast<uint16_t>(i);
        L.head_dim    = is_global ? 512u : 256u;
        L.rot_dim     = is_global ? 128u : 256u;
        L.n_head_q    = 8u;
        L.n_head_kv   = 2u;
        L.swa_window  = is_global ? 0u : 512u;
        L.rope_theta  = is_global ? 1000000.0f : 10000.0f;
        L.has_ple     = 1u;
        if (is_shared) {
            L.mix_kind      = LayerMixKind::SHARED_KV;
            L.kv_share_mode = KvShareMode::kShareFullKV;
            const uint16_t donor = is_global ? 23u : 22u;
            L.donor_layer   = donor;
            abi.kv_dag.set_edge(static_cast<uint16_t>(i), donor, KvShareMode::kShareFullKV);
        } else {
            L.mix_kind = is_global ? LayerMixKind::GLOBAL_KV_TIED : LayerMixKind::SWA;
        }
    }
    abi.kv_dag.assign_physical_kv_slots(abi.layers);
    abi.spec.kind                = SpecDraftKind::G_MTP_4L;
    abi.spec.zero_drafter_kv     = 1u;
    abi.spec.use_clustered_vocab = 1u;
    abi.spec.n_draft_layers      = 4u;
    abi.spec.draft_hidden_dim    = 1024u;
    abi.spec.max_draft_tokens    = 3u;
    return abi;
}

inline GemmaNextModelAbi make_gemma_next_preview_abi(uint16_t global_head_dim = 512u) noexcept {
    GemmaNextModelAbi abi{};
    abi.family = ModelFamily::kGemmaNext_Custom;
    abi.n_layers = 48u;
    abi.n_embd = 3840u;
    abi.native_max_ctx = 262144u;
    abi.kv_dag.reset(48u);
    for (uint32_t i = 0u; i < 48u; ++i) {
        auto& L = abi.layers[i];
        L.layer_index = static_cast<uint16_t>(i);
        L.n_head_q    = 16u;
        if ((i + 1u) % 6u == 0u) {
            L.mix_kind   = LayerMixKind::GLOBAL_COMPACT_KV;
            L.head_dim   = global_head_dim;
            L.rot_dim    = static_cast<uint16_t>(global_head_dim / 4u);
            L.n_head_kv  = 2u;
            L.rope_theta = 1000000.0f;
            L.k_eq_v     = 1u;
        } else if ((i + 1u) % 6u == 3u) {
            L.mix_kind   = LayerMixKind::SWA;
            L.head_dim   = 256u;
            L.rot_dim    = 256u;
            L.n_head_kv  = 4u;
            L.swa_window = 1024u;
            L.rope_theta = 10000.0f;
        } else {
            L.mix_kind         = LayerMixKind::LINEAR_GDN;
            L.head_dim         = 128u;
            L.rot_dim          = 0u;
            L.n_head_kv        = 16u;
            L.linear_state_dim = 128u;
            L.linear_conv_k    = 4u;
            L.linear_chunk     = 64u;
        }
    }
    abi.kv_dag.assign_physical_kv_slots(abi.layers);
    abi.mor.routing_kind                     = MorRoutingKind::kExpertChoice;
    abi.mor.kv_policy                        = MorKvPolicy::kFirstRecursionShare;
    abi.mor.sharing_topology                 = MorSharingTopology::kMiddleCycle;
    abi.mor.enable_continuous_depth_batching = 1u;
    abi.mor.min_recursion_depth              = 1u;
    abi.mor.max_recursion_depth              = 3u;
    abi.mor.block_start_layer                = 6u;
    abi.mor.block_end_layer                  = 42u;
    abi.mor.capacity_schedule                = {1.0f, 0.5f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    abi.spec.kind             = SpecDraftKind::EAGLE3;
    abi.spec.n_draft_layers   = 1u;
    abi.spec.draft_hidden_dim = 1024u;
    abi.spec.max_draft_tokens = 4u;
    abi.spec.tree_width       = 4u;
    abi.spec.n_eagle_taps     = 3u;
    abi.spec.eagle_tap_layers = {2u, 23u, 45u, kInvalidLayer};
    return abi;
}

static_assert(std::is_trivially_copyable<CompactKvRowLayout>::value, "CompactKvRowLayout must be POD");
static_assert(std::is_trivially_copyable<HeadDimTilePlan>::value, "HeadDimTilePlan must be POD");
static_assert(std::is_trivially_copyable<LayerAbiDesc>::value, "LayerAbiDesc must be POD");
static_assert(std::is_trivially_copyable<CrossLayerKvDag>::value, "CrossLayerKvDag must be POD");
static_assert(std::is_trivially_copyable<MorDepthMetadata>::value, "MorDepthMetadata must be POD");
static_assert(std::is_trivially_copyable<SpecDraftDescriptor>::value, "SpecDraftDescriptor must be POD");
static_assert(std::is_trivially_copyable<GemmaNextModelAbi>::value, "GemmaNextModelAbi must be POD");

}  // namespace gemma_next
}  // namespace kernels
}  // namespace strata
