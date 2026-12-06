// engine/include/strata/core/kv_1m_budget_planner.hpp (PR #14 Package C + PR #19 Lane 02)
// 4K-1M Context Budget Planner for BOTH:
//   1. Qwen4-35B-A3B (40L = 30 GDN + 10 QSA, 2 KV heads, 256 routed experts/layer)
//   2. Qwen4-27B Dense (64L = 48 GDN + 16 QSA, 4 KV heads, dense SwiGLU)
//
// Hardware envelope:
//   - RX 7800 XT Safe HIP Cap: 14,848 MiB (14.50 GiB), 64 MiB MALL, Wave32
//   - Host RAM: 32.0 GiB DDR5-5600 (25.5 GiB usable after OS/desktop reserve)
//   - WDDM Pinned Memory Separation: <= 12.0 GiB (12,288 MiB) pinned cap, with
//     Host KV placed in non-pinned pageable RAM + dedicated 64 MiB pinned DMA transfer ring.
//   - 0-SSD wear invariant (zero NVMe spill).
//
// Strictly header-only, opt-in default OFF (`STRATA_KV_1M_PLANNER=1`), zero `ink_*` changes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace strata {
namespace core {
namespace kv1m {

// Opt-in runtime toggle (default OFF)
inline bool kv_1m_budget_planner_enabled() noexcept {
    const char* env = std::getenv("STRATA_KV_1M_PLANNER");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Byte/MiB/GiB conversion constants
inline constexpr double kBytesPerMiB = 1024.0 * 1024.0;
inline constexpr double kBytesPerGiB = 1024.0 * 1024.0 * 1024.0;
inline constexpr double kMiBPerGiB   = 1024.0;

// Hardware limits (RX 7800 XT 16 GB + 32 GB DDR5 + Windows WDDM)
inline constexpr double kRx7800XtSafeHipCapMib   = 14848.0;  // 14.50 GiB exact
inline constexpr double kWddmPinnedCapMib        = 12288.0;  // 12.00 GiB exact
inline constexpr double kTransferRingPinnedMib   = 64.0;     // 64 MiB DMA transfer ring
inline constexpr double kDefaultHostRamTotalMib  = 32768.0;  // 32.00 GiB
inline constexpr double kDefaultHostRamUsableMib = 26112.0;  // 25.50 GiB usable

// Legacy 32K..1M context checkpoints (preserved for backward compatibility)
inline constexpr int64_t kCtxCheckpoints[5] = {
    32768,    // 32K
    131072,   // 128K
    262144,   // 256K
    524288,   // 512K
    1048576   // 1M
};

// Full 4K..1M context checkpoints (PR #19 Lane 02)
inline constexpr int64_t kCtxCheckpointsFull[8] = {
    4096,     // 4K
    8192,     // 8K
    16384,    // 16K
    32768,    // 32K
    131072,   // 128K
    262144,   // 256K
    524288,   // 512K
    1048576   // 1M
};

enum class KvQuantFormat : uint8_t {
    Int8       = 0,  // kv_q8.hpp: 528 B/(tok*head) for K+V -> 1056 B/cell (2H), 2112 B/cell (4H)
    K8V4       = 1,  // layer.cpp kv_hybrid: 408 B/(tok*head) -> 816 B/cell (2H), 1632 B/cell (4H)
    OctaveK3V4 = 2   // octave_kv_gfx1101.hpp: 248 B/(tok*head) -> 496 B/cell (2H), 992 B/cell (4H)
};

enum class PleQuantFormat : uint8_t {
    None   = 0,  // 0 B/row
    PleQ4  = 1,  // Q4_0: (2048/32) * 18 B = 1152 B/row
    PleCp2 = 2   // PLE-CP2: 512 B (2-bit symbols) + 16 B meta = 528 B/row
};

enum class DrafterMode : uint8_t {
    None    = 0,
    Mtp     = 1,  // In-file MTP layer (~460 MiB VRAM)
    DFlash2 = 2   // 5-layer block drafter Q4_0 (~536 MiB VRAM, ink_draft_rule.hpp)
};

enum class IndexerStorageMode : uint8_t {
    Fp32          = 0,  // 512 B/block -> 1280 MiB at 1M / 10 QSA layers
    Int8Fp16Scale = 1,  // 130 B/block ->  325 MiB at 1M / 10 QSA layers (-955 MiB)
    Int8Fp32Scale = 2   // 132 B/block ->  330 MiB at 1M / 10 QSA layers (-950 MiB)
};

enum class KvPlacementPolicy : uint8_t {
    AutoStreamOnOverflow     = 0,  // Keep KV in VRAM when small; stream from non-pinned Host RAM when large
    ForceVramResident        = 1,  // Keep entire KV cache in VRAM
    ForceHostStreamSeparated = 2   // Always store full KV in non-pinned Host RAM + VRAM active window + 64 MiB ring
};

inline constexpr uint64_t kv_bytes_per_cell(KvQuantFormat fmt) noexcept {
    switch (fmt) {
        case KvQuantFormat::Int8:       return 1056u;
        case KvQuantFormat::K8V4:       return 816u;
        case KvQuantFormat::OctaveK3V4: return 496u;
    }
    return 1056u;
}

// Geometry-aware bytes per cell for arbitrary n_head_kv and head_dim (e.g. 2H for 35B-A3B, 4H for 27B Dense).
inline constexpr uint64_t kv_bytes_per_cell(KvQuantFormat fmt, int64_t n_head_kv, int64_t head_dim) noexcept {
    if (n_head_kv <= 0 || head_dim <= 0) return 0u;
    const uint64_t nh = static_cast<uint64_t>(n_head_kv);
    const uint64_t hd = static_cast<uint64_t>(head_dim);
    switch (fmt) {
        case KvQuantFormat::Int8: {
            // K+V int8 codes + fp16 scale per 64 dims
            const uint64_t q8_per_plane = hd + (hd / 64u) * 2u;
            return nh * q8_per_plane * 2u;
        }
        case KvQuantFormat::K8V4: {
            // K int8 (hd + hd/64*2) + V q4_0 (hd/32 * 18)
            const uint64_t k_bytes = hd + (hd / 64u) * 2u;
            const uint64_t v_bytes = (hd / 32u) * 18u;
            return nh * (k_bytes + v_bytes);
        }
        case KvQuantFormat::OctaveK3V4: {
            // Verified AMD ROCM_OCTAVE K3V4 slot = 248 B/(tok*head) at head_dim=256 (scales linearly with hd/256)
            return nh * ((248u * hd) / 256u);
        }
    }
    return nh * (hd + (hd / 64u) * 2u) * 2u;
}

inline constexpr uint64_t ple_bytes_per_row(PleQuantFormat fmt) noexcept {
    switch (fmt) {
        case PleQuantFormat::None:   return 0u;
        case PleQuantFormat::PleQ4:  return 1152u;
        case PleQuantFormat::PleCp2: return 528u;
    }
    return 0u;
}

inline constexpr double drafter_vram_mib(DrafterMode mode) noexcept {
    switch (mode) {
        case DrafterMode::None:    return 0.0;
        case DrafterMode::Mtp:     return 460.0;
        case DrafterMode::DFlash2: return 536.0;
    }
    return 0.0;
}

inline constexpr uint64_t indexer_bytes_per_block(IndexerStorageMode mode) noexcept {
    switch (mode) {
        case IndexerStorageMode::Fp32:          return 512u;
        case IndexerStorageMode::Int8Fp16Scale: return 130u;
        case IndexerStorageMode::Int8Fp32Scale: return 132u;
    }
    return 512u;
}

inline constexpr const char* kv_format_name(KvQuantFormat fmt) noexcept {
    switch (fmt) {
        case KvQuantFormat::Int8:       return "INT8";
        case KvQuantFormat::K8V4:       return "K8V4";
        case KvQuantFormat::OctaveK3V4: return "Octave-K3V4";
    }
    return "INT8";
}

inline constexpr const char* ple_format_name(PleQuantFormat fmt) noexcept {
    switch (fmt) {
        case PleQuantFormat::None:   return "None";
        case PleQuantFormat::PleQ4:  return "PLE-Q4";
        case PleQuantFormat::PleCp2: return "PLE-CP2";
    }
    return "None";
}

inline constexpr const char* drafter_mode_name(DrafterMode mode) noexcept {
    switch (mode) {
        case DrafterMode::None:    return "None";
        case DrafterMode::Mtp:     return "MTP";
        case DrafterMode::DFlash2: return "DFlash2";
    }
    return "None";
}

// Qwen4-35B-A3B geometry matching `engine/include/strata/core/geometries/q4_lite.hpp`
struct Qwen4_35BA3BGeometry {
    int64_t n_layers         = 40;      // 30 GDN + 10 QSA
    int64_t n_gdn_layers     = 30;
    int64_t n_qsa_layers     = 10;
    int64_t n_embd           = 2048;
    int64_t n_ff_expert      = 512;
    int64_t n_experts        = 256;     // per layer (10,240 routed experts total)
    int64_t n_expert_used    = 8;
    int64_t n_head_kv        = 2;
    int64_t head_dim         = 256;
    int64_t ssm_state_size   = 128;
    int64_t ssm_v_heads      = 32;
    int64_t idx_dim          = 128;
    int64_t idx_block        = 4;
    int64_t n_vocab          = 248320;
    int64_t fp16_sink_tokens = 4;       // octave_kv.hpp: 4 BOS sink tokens
    int64_t fp16_local_win   = 64;      // octave_kv.hpp: 64 recent local tokens
};

// Qwen4-27B Dense geometry matching `engine/include/strata/core/geometries/q4_27b_dense.hpp`
struct Qwen4_27BDenseGeometry {
    int64_t n_layers         = 64;      // 48 GDN + 16 QSA/Full (3:1)
    int64_t n_gdn_layers     = 48;
    int64_t n_qsa_layers     = 16;
    int64_t n_embd           = 5120;
    int64_t n_ff             = 14336;   // Dense SwiGLU
    int64_t n_head           = 24;
    int64_t n_head_kv        = 4;       // GQA 6:1
    int64_t head_dim         = 256;
    int64_t ssm_state_size   = 128;
    int64_t ssm_v_heads      = 48;
    int64_t idx_dim          = 128;
    int64_t idx_block        = 4;
    int64_t n_vocab          = 248320;
    int64_t fp16_sink_tokens = 4;       // 4 BOS sink tokens
    int64_t fp16_local_win   = 64;      // 64 recent local tokens
    double  weight_bpw       = 3.75;    // IQ3_M / Q3_K_M / IQ4_XS average bpw (fits 14.5 GiB or partial RAM split)
    double  total_params_b   = 27.0;    // 27B dense parameters (embeddings + 64 layers + lm_head)
    double  workspace_vram_mib = 640.0; // HIP/ROCm activation + scratchpad headroom (no HIP Graphs)
};

struct BudgetHardwareProfile {
    double vram_safe_cap_mib            = kRx7800XtSafeHipCapMib;    // 14848 MiB (14.50 GiB)
    double host_ram_total_mib           = kDefaultHostRamTotalMib;   // 32768 MiB (32.00 GiB)
    double host_ram_usable_mib          = kDefaultHostRamUsableMib;  // 26112 MiB (25.50 GiB)
    double wddm_pinned_cap_mib          = kWddmPinnedCapMib;         // 12288 MiB (12.00 GiB)
    double transfer_ring_pinned_mib     = kTransferRingPinnedMib;    // 64 MiB pinned DMA ring
    double runtime_pinned_headroom_mib  = 256.0;                     // verify/session/drafter mapped buffers
    double dense_and_workspace_vram_mib = 3174.0;                    // ~3.10 GiB (dense/shared/embd/head/HIP scratch)
    double routed_bpw                   = 4.25;                      // Q4_K_M / IQ4 average bpw for routed experts
    int64_t vram_kv_stream_window_tokens = 32768;                    // Resident VRAM KV cache window when streaming
    double vram_kv_autostream_threshold_mib = 1536.0;                // Switch to Host KV streaming above 1.5 GiB KV
    bool   wddm_separate_host_kv        = true;                      // Host KV non-pinned + 64 MiB ring
};

struct Kv1mBudgetPlan {
    // Configuration
    int64_t            ctx_tokens = 0;
    KvQuantFormat      kv_fmt     = KvQuantFormat::OctaveK3V4;
    PleQuantFormat     ple_fmt    = PleQuantFormat::PleCp2;
    DrafterMode        drafter    = DrafterMode::DFlash2;
    IndexerStorageMode idx_mode   = IndexerStorageMode::Int8Fp16Scale;
    bool               kv_streamed_from_host = false;

    // VRAM breakdown (MiB)
    double vram_dense_workspace_mib = 0.0;
    double vram_gdn_state_mib       = 0.0;
    double vram_indexer_mib         = 0.0;
    double vram_kv_mib              = 0.0;
    double vram_drafter_mib         = 0.0;
    double vram_fixed_total_mib     = 0.0;
    double vram_expert_budget_mib   = 0.0;
    double vram_total_used_mib      = 0.0;
    bool   vram_within_safe_cap     = false;

    // Routed expert placement
    uint32_t total_routed_experts    = 0;
    double   expert_size_mib         = 0.0;
    uint32_t vram_resident_experts   = 0;
    double   vram_resident_ratio     = 0.0;
    uint32_t host_ram_experts        = 0;
    uint32_t nvme_spill_experts      = 0;

    // Host RAM breakdown (MiB)
    double ram_host_kv_pageable_mib = 0.0;
    double ram_ple_mib              = 0.0;
    double ram_host_experts_mib     = 0.0;
    double ram_transfer_ring_mib    = 0.0;
    double ram_runtime_overhead_mib = 0.0;
    double ram_total_used_mib       = 0.0;
    bool   ram_within_usable_cap    = false;

    // WDDM Pinned memory breakdown (MiB)
    double wddm_pinned_host_kv_mib       = 0.0;  // 0 when WDDM separation is enabled
    double wddm_pinned_transfer_ring_mib = 0.0;  // 64 MiB when WDDM separation is enabled
    double wddm_pinned_headroom_mib      = 0.0;
    double wddm_pinned_experts_mib       = 0.0;
    double wddm_pinned_total_mib         = 0.0;
    bool   wddm_pinned_within_cap        = false;
    double legacy_unseparated_pinned_mib = 0.0;  // Comparison: if Host KV were pinned as in legacy mode

    // 0-SSD & overall feasibility
    double nvme_spill_mib = 0.0;
    bool   zero_ssd       = false;
    bool   feasible       = false;

    // Convenience GiB accessors
    double vram_total_used_gib() const noexcept { return vram_total_used_mib / kMiBPerGiB; }
    double ram_total_used_gib() const noexcept { return ram_total_used_mib / kMiBPerGiB; }
    double wddm_pinned_total_gib() const noexcept { return wddm_pinned_total_mib / kMiBPerGiB; }
    double nvme_spill_gib() const noexcept { return nvme_spill_mib / kMiBPerGiB; }
};

// Budget plan for Qwen4-27B Dense (layer-split across RX 7800 XT 14,848 MiB VRAM + 32 GB DDR5, 0-SSD wear)
struct Dense27bBudgetPlan {
    int64_t            ctx_tokens = 0;
    KvQuantFormat      kv_fmt     = KvQuantFormat::OctaveK3V4;
    DrafterMode        drafter    = DrafterMode::None;
    IndexerStorageMode idx_mode   = IndexerStorageMode::Int8Fp16Scale;
    bool               kv_streamed_from_host = false;

    // VRAM breakdown (MiB)
    double vram_workspace_mib   = 0.0;
    double vram_gdn_state_mib   = 0.0;
    double vram_indexer_mib     = 0.0;
    double vram_kv_mib          = 0.0;
    double vram_drafter_mib     = 0.0;
    double vram_weights_mib     = 0.0;
    double vram_total_used_mib  = 0.0;
    bool   vram_within_safe_cap = false;

    // Dense layer placement
    uint32_t total_layers         = 0;
    double   layer_size_mib       = 0.0;
    uint32_t vram_resident_layers = 0;
    double   vram_resident_ratio  = 0.0;
    uint32_t host_ram_layers      = 0;
    uint32_t nvme_spill_layers    = 0;

    // Host RAM breakdown (MiB)
    double ram_host_kv_pageable_mib = 0.0;
    double ram_host_weights_mib     = 0.0;
    double ram_transfer_ring_mib    = 0.0;
    double ram_runtime_overhead_mib = 0.0;
    double ram_total_used_mib       = 0.0;
    bool   ram_within_usable_cap    = false;

    // WDDM Pinned memory breakdown (MiB)
    double wddm_pinned_host_kv_mib       = 0.0;
    double wddm_pinned_transfer_ring_mib = 0.0;
    double wddm_pinned_headroom_mib      = 0.0;
    double wddm_pinned_weights_mib       = 0.0;
    double wddm_pinned_total_mib         = 0.0;
    bool   wddm_pinned_within_cap        = false;

    // 0-SSD & overall feasibility
    double nvme_spill_mib = 0.0;
    bool   zero_ssd       = false;
    bool   feasible       = false;

    double vram_total_used_gib() const noexcept { return vram_total_used_mib / kMiBPerGiB; }
    double ram_total_used_gib() const noexcept { return ram_total_used_mib / kMiBPerGiB; }
    double wddm_pinned_total_gib() const noexcept { return wddm_pinned_total_mib / kMiBPerGiB; }
};

inline double compute_kv_total_mib(int64_t ctx_tokens,
                                   KvQuantFormat fmt,
                                   const Qwen4_35BA3BGeometry& g = {}) noexcept {
    if (ctx_tokens <= 0 || g.n_qsa_layers <= 0) return 0.0;
    const uint64_t bpc = kv_bytes_per_cell(fmt, g.n_head_kv, g.head_dim);
    double total_bytes = static_cast<double>(g.n_qsa_layers) *
                         static_cast<double>(ctx_tokens) *
                         static_cast<double>(bpc);
    // For Octave K3V4, account for protected FP16 4+64 BOS sink + local window tokens (2048 B/cell for 2H)
    if (fmt == KvQuantFormat::OctaveK3V4) {
        const int64_t protected_toks = std::min(ctx_tokens, g.fp16_sink_tokens + g.fp16_local_win);
        const double fp16_bpc = static_cast<double>(g.n_head_kv * g.head_dim * 2 * 2);
        total_bytes += static_cast<double>(g.n_qsa_layers) *
                       static_cast<double>(protected_toks) *
                       (fp16_bpc - static_cast<double>(bpc));
    }
    return total_bytes / kBytesPerMiB;
}

inline double compute_kv_total_mib_dense(int64_t ctx_tokens,
                                         KvQuantFormat fmt,
                                         const Qwen4_27BDenseGeometry& g = {}) noexcept {
    if (ctx_tokens <= 0 || g.n_qsa_layers <= 0) return 0.0;
    const uint64_t bpc = kv_bytes_per_cell(fmt, g.n_head_kv, g.head_dim);
    double total_bytes = static_cast<double>(g.n_qsa_layers) *
                         static_cast<double>(ctx_tokens) *
                         static_cast<double>(bpc);
    if (fmt == KvQuantFormat::OctaveK3V4) {
        const int64_t protected_toks = std::min(ctx_tokens, g.fp16_sink_tokens + g.fp16_local_win);
        const double fp16_bpc = static_cast<double>(g.n_head_kv * g.head_dim * 2 * 2);
        total_bytes += static_cast<double>(g.n_qsa_layers) *
                       static_cast<double>(protected_toks) *
                       (fp16_bpc - static_cast<double>(bpc));
    }
    return total_bytes / kBytesPerMiB;
}

inline double compute_indexer_mib(int64_t ctx_tokens,
                                  IndexerStorageMode mode,
                                  const Qwen4_35BA3BGeometry& g = {}) noexcept {
    if (ctx_tokens <= 0 || g.n_qsa_layers <= 0 || g.idx_block <= 0) return 0.0;
    const int64_t n_blocks = (ctx_tokens + g.idx_block - 1) / g.idx_block;
    const double total_bytes = static_cast<double>(g.n_qsa_layers) *
                               static_cast<double>(n_blocks) *
                               static_cast<double>(indexer_bytes_per_block(mode));
    return total_bytes / kBytesPerMiB;
}

inline double compute_indexer_mib_dense(int64_t ctx_tokens,
                                        IndexerStorageMode mode,
                                        const Qwen4_27BDenseGeometry& g = {}) noexcept {
    if (ctx_tokens <= 0 || g.n_qsa_layers <= 0 || g.idx_block <= 0) return 0.0;
    const int64_t n_blocks = (ctx_tokens + g.idx_block - 1) / g.idx_block;
    const double total_bytes = static_cast<double>(g.n_qsa_layers) *
                               static_cast<double>(n_blocks) *
                               static_cast<double>(indexer_bytes_per_block(mode));
    return total_bytes / kBytesPerMiB;
}

inline double compute_ple_mib(PleQuantFormat fmt, const Qwen4_35BA3BGeometry& g = {}) noexcept {
    const uint64_t bpr = ple_bytes_per_row(fmt);
    if (bpr == 0u || g.n_vocab <= 0 || g.n_layers <= 0) return 0.0;
    const double total_rows = static_cast<double>(g.n_vocab) * static_cast<double>(g.n_layers);
    return (total_rows * static_cast<double>(bpr)) / kBytesPerMiB;
}

inline Kv1mBudgetPlan plan_qwen4_35b_1m_budget(
    int64_t ctx_tokens,
    KvQuantFormat kv_fmt,
    PleQuantFormat ple_fmt,
    DrafterMode drafter,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) noexcept {
    Kv1mBudgetPlan p{};
    const int64_t safe_ctx = std::max<int64_t>(0, ctx_tokens);
    p.ctx_tokens = safe_ctx;
    p.kv_fmt     = kv_fmt;
    p.ple_fmt    = ple_fmt;
    p.drafter    = drafter;
    p.idx_mode   = idx_mode;

    // 1. Expert geometry (3 * n_embd * n_ff_expert per routed SwiGLU expert)
    const double params_per_expert =
        3.0 * static_cast<double>(g.n_embd) * static_cast<double>(g.n_ff_expert);
    const double bytes_per_expert = params_per_expert * (hw.routed_bpw / 8.0);
    p.expert_size_mib = bytes_per_expert / kBytesPerMiB;
    p.total_routed_experts = static_cast<uint32_t>(std::max<int64_t>(0, g.n_layers * g.n_experts));
    const double total_experts_mib = static_cast<double>(p.total_routed_experts) * p.expert_size_mib;

    // 2. Fixed VRAM components
    p.vram_dense_workspace_mib = hw.dense_and_workspace_vram_mib;
    // 30 GDN layers * 32 value heads * 128 * 128 * 2 B (FP16 recurrent state) = 30.0 MiB
    const double gdn_bytes = static_cast<double>(g.n_gdn_layers) *
                             static_cast<double>(g.ssm_v_heads) *
                             static_cast<double>(g.ssm_state_size) *
                             static_cast<double>(g.ssm_state_size) * 2.0;
    p.vram_gdn_state_mib = gdn_bytes / kBytesPerMiB;
    p.vram_indexer_mib   = compute_indexer_mib(safe_ctx, idx_mode, g);
    p.vram_drafter_mib   = drafter_vram_mib(drafter);

    // 3. KV placement decision (VRAM resident vs. non-pinned Host RAM streaming + VRAM window)
    const double full_kv_mib = compute_kv_total_mib(safe_ctx, kv_fmt, g);
    bool stream_kv = false;
    if (kv_policy == KvPlacementPolicy::ForceHostStreamSeparated) {
        stream_kv = true;
    } else if (kv_policy == KvPlacementPolicy::ForceVramResident) {
        stream_kv = false;
    } else {
        // AutoStreamOnOverflow: stream from Host RAM if full KV exceeds threshold or breaks VRAM cap
        const double vram_if_resident =
            p.vram_dense_workspace_mib + p.vram_gdn_state_mib + p.vram_indexer_mib + p.vram_drafter_mib + full_kv_mib;
        stream_kv = (full_kv_mib > hw.vram_kv_autostream_threshold_mib) ||
                    (vram_if_resident > hw.vram_safe_cap_mib);
    }
    p.kv_streamed_from_host = stream_kv;

    if (stream_kv) {
        const int64_t vram_win_toks = std::min(safe_ctx, hw.vram_kv_stream_window_tokens);
        p.vram_kv_mib              = compute_kv_total_mib(vram_win_toks, kv_fmt, g);
        p.ram_host_kv_pageable_mib = full_kv_mib;
    } else {
        p.vram_kv_mib              = full_kv_mib;
        p.ram_host_kv_pageable_mib = 0.0;
    }

    p.vram_fixed_total_mib = p.vram_dense_workspace_mib + p.vram_gdn_state_mib +
                             p.vram_indexer_mib + p.vram_kv_mib + p.vram_drafter_mib;

    // 4. Maximum VRAM-resident routed experts within Safe HIP Cap (14,848 MiB)
    p.vram_expert_budget_mib = std::max(0.0, hw.vram_safe_cap_mib - p.vram_fixed_total_mib);
    const uint32_t max_vram_experts =
        (p.expert_size_mib > 0.0) ? static_cast<uint32_t>(p.vram_expert_budget_mib / p.expert_size_mib) : 0u;
    p.vram_resident_experts = std::min(p.total_routed_experts, max_vram_experts);
    p.vram_resident_ratio   = (p.total_routed_experts > 0u)
                                  ? (static_cast<double>(p.vram_resident_experts) /
                                     static_cast<double>(p.total_routed_experts))
                                  : 1.0;
    p.vram_total_used_mib   = p.vram_fixed_total_mib +
                              static_cast<double>(p.vram_resident_experts) * p.expert_size_mib;
    p.vram_within_safe_cap  = (p.vram_fixed_total_mib <= hw.vram_safe_cap_mib) &&
                              (p.vram_total_used_mib <= hw.vram_safe_cap_mib + 1e-6);

    // 5. Host RAM budget (PLE + non-pinned Host KV + Transfer Ring + Runtime Headroom + Remaining Experts)
    p.ram_ple_mib              = compute_ple_mib(ple_fmt, g);
    p.ram_transfer_ring_mib    = hw.wddm_separate_host_kv ? hw.transfer_ring_pinned_mib : 0.0;
    p.ram_runtime_overhead_mib = hw.runtime_pinned_headroom_mib;

    const uint32_t remaining_experts = p.total_routed_experts - p.vram_resident_experts;
    const double ram_fixed_mib =
        p.ram_host_kv_pageable_mib + p.ram_ple_mib + p.ram_transfer_ring_mib + p.ram_runtime_overhead_mib;
    const double ram_for_experts_mib = std::max(0.0, hw.host_ram_usable_mib - ram_fixed_mib);
    const uint32_t max_ram_experts =
        (p.expert_size_mib > 0.0) ? static_cast<uint32_t>(ram_for_experts_mib / p.expert_size_mib) : 0u;

    p.host_ram_experts      = std::min(remaining_experts, max_ram_experts);
    p.nvme_spill_experts    = remaining_experts - p.host_ram_experts;
    p.ram_host_experts_mib  = static_cast<double>(p.host_ram_experts) * p.expert_size_mib;
    p.ram_total_used_mib    = ram_fixed_mib + p.ram_host_experts_mib;
    p.ram_within_usable_cap = (p.ram_total_used_mib <= hw.host_ram_usable_mib + 1e-6);

    // 0-SSD check: zero experts spilled to NVMe and fixed RAM fits usable RAM
    const double unplaced_experts_mib =
        std::max(0.0, total_experts_mib -
                          static_cast<double>(p.vram_resident_experts + p.host_ram_experts) * p.expert_size_mib);
    const double ram_overflow_mib = std::max(0.0, ram_fixed_mib - hw.host_ram_usable_mib);
    p.nvme_spill_mib = (p.nvme_spill_experts > 0u) ? unplaced_experts_mib : ram_overflow_mib;
    p.zero_ssd = (p.nvme_spill_experts == 0u) && (ram_overflow_mib <= 1e-6);

    // 6. WDDM Pinned Memory Separation (<= 12 GiB cap):
    //    - Host KV is pageable (0 MiB pinned); only the 64 MiB transfer ring is pinned.
    //    - Host experts are pinned up to the remaining WDDM pinned budget; any excess host
    //      experts stay pageable in RAM and stream via the 64 MiB pinned transfer ring.
    p.wddm_pinned_headroom_mib = hw.runtime_pinned_headroom_mib;
    if (hw.wddm_separate_host_kv) {
        p.wddm_pinned_host_kv_mib       = 0.0;
        p.wddm_pinned_transfer_ring_mib = hw.transfer_ring_pinned_mib;
        const double pin_budget_for_experts = std::max(
            0.0, hw.wddm_pinned_cap_mib - p.wddm_pinned_headroom_mib - p.wddm_pinned_transfer_ring_mib);
        p.wddm_pinned_experts_mib = std::min(p.ram_host_experts_mib, pin_budget_for_experts);
    } else {
        p.wddm_pinned_host_kv_mib       = p.ram_host_kv_pageable_mib;
        p.wddm_pinned_transfer_ring_mib = 0.0;
        p.wddm_pinned_experts_mib       = p.ram_host_experts_mib;
    }
    p.wddm_pinned_total_mib = p.wddm_pinned_host_kv_mib + p.wddm_pinned_transfer_ring_mib +
                              p.wddm_pinned_headroom_mib + p.wddm_pinned_experts_mib;
    p.wddm_pinned_within_cap = (p.wddm_pinned_total_mib <= hw.wddm_pinned_cap_mib + 1e-6);

    // Reference legacy pinned total (if Host KV + all Host experts were pinned without separation)
    p.legacy_unseparated_pinned_mib =
        p.ram_host_kv_pageable_mib + p.ram_host_experts_mib + p.wddm_pinned_headroom_mib;

    p.feasible = p.vram_within_safe_cap && p.ram_within_usable_cap &&
                 p.wddm_pinned_within_cap && p.zero_ssd;
    return p;
}

// Plan 4K..1M context budget for Qwen4-27B Dense (64L = 48 GDN + 16 QSA, 4 KV heads) strictly within
// 14,848 MiB VRAM + 32 GB DDR5 (25.5 GiB usable) with WDDM pinned separation and 0-SSD wear.
inline Dense27bBudgetPlan plan_qwen4_27b_dense_budget(
    int64_t ctx_tokens,
    KvQuantFormat kv_fmt,
    DrafterMode drafter = DrafterMode::None,
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_27BDenseGeometry& g = {}) noexcept {
    Dense27bBudgetPlan p{};
    const int64_t safe_ctx = std::max<int64_t>(0, ctx_tokens);
    p.ctx_tokens = safe_ctx;
    p.kv_fmt     = kv_fmt;
    p.drafter    = drafter;
    p.idx_mode   = idx_mode;

    // 1. Dense weight & per-layer sizing
    const double total_weights_mib =
        (g.total_params_b * 1e9 * (g.weight_bpw / 8.0)) / kBytesPerMiB;
    p.total_layers   = static_cast<uint32_t>(std::max<int64_t>(1, g.n_layers));
    p.layer_size_mib = total_weights_mib / static_cast<double>(p.total_layers);

    // 2. Fixed VRAM components (workspace + 48 GDN layers * 48 heads * 128 * 128 * 2 B = 72 MiB)
    p.vram_workspace_mib = g.workspace_vram_mib;
    const double gdn_bytes = static_cast<double>(g.n_gdn_layers) *
                             static_cast<double>(g.ssm_v_heads) *
                             static_cast<double>(g.ssm_state_size) *
                             static_cast<double>(g.ssm_state_size) * 2.0;
    p.vram_gdn_state_mib = gdn_bytes / kBytesPerMiB;
    p.vram_indexer_mib   = compute_indexer_mib_dense(safe_ctx, idx_mode, g);
    p.vram_drafter_mib   = drafter_vram_mib(drafter);

    // 3. KV placement decision
    const double full_kv_mib = compute_kv_total_mib_dense(safe_ctx, kv_fmt, g);
    bool stream_kv = false;
    if (kv_policy == KvPlacementPolicy::ForceHostStreamSeparated) {
        stream_kv = true;
    } else if (kv_policy == KvPlacementPolicy::ForceVramResident) {
        stream_kv = false;
    } else {
        const double vram_if_resident =
            p.vram_workspace_mib + p.vram_gdn_state_mib + p.vram_indexer_mib + p.vram_drafter_mib + full_kv_mib;
        stream_kv = (full_kv_mib > hw.vram_kv_autostream_threshold_mib) ||
                    (vram_if_resident > hw.vram_safe_cap_mib);
    }
    p.kv_streamed_from_host = stream_kv;

    if (stream_kv) {
        const int64_t vram_win_toks = std::min(safe_ctx, hw.vram_kv_stream_window_tokens);
        p.vram_kv_mib              = compute_kv_total_mib_dense(vram_win_toks, kv_fmt, g);
        p.ram_host_kv_pageable_mib = full_kv_mib;
    } else {
        p.vram_kv_mib              = full_kv_mib;
        p.ram_host_kv_pageable_mib = 0.0;
    }

    const double vram_non_weight_mib =
        p.vram_workspace_mib + p.vram_gdn_state_mib + p.vram_indexer_mib + p.vram_kv_mib + p.vram_drafter_mib;

    // 4. Place as many dense layers in VRAM as fit strictly within Safe HIP Cap (14,848 MiB)
    const double vram_weight_budget_mib = std::max(0.0, hw.vram_safe_cap_mib - vram_non_weight_mib);
    const uint32_t max_vram_layers =
        (p.layer_size_mib > 0.0) ? static_cast<uint32_t>(vram_weight_budget_mib / p.layer_size_mib) : 0u;
    p.vram_resident_layers = std::min(p.total_layers, max_vram_layers);
    p.vram_resident_ratio  = static_cast<double>(p.vram_resident_layers) / static_cast<double>(p.total_layers);
    p.vram_weights_mib     = static_cast<double>(p.vram_resident_layers) * p.layer_size_mib;
    p.vram_total_used_mib  = vram_non_weight_mib + p.vram_weights_mib;
    p.vram_within_safe_cap = (vram_non_weight_mib <= hw.vram_safe_cap_mib) &&
                             (p.vram_total_used_mib <= hw.vram_safe_cap_mib + 1e-6);

    // 5. Place remaining dense layers in Host DDR5 RAM (0-SSD check)
    p.ram_transfer_ring_mib    = hw.wddm_separate_host_kv ? hw.transfer_ring_pinned_mib : 0.0;
    p.ram_runtime_overhead_mib = hw.runtime_pinned_headroom_mib;

    const uint32_t remaining_layers = p.total_layers - p.vram_resident_layers;
    const double ram_fixed_mib =
        p.ram_host_kv_pageable_mib + p.ram_transfer_ring_mib + p.ram_runtime_overhead_mib;
    const double ram_for_weights_mib = std::max(0.0, hw.host_ram_usable_mib - ram_fixed_mib);
    const uint32_t max_ram_layers =
        (p.layer_size_mib > 0.0) ? static_cast<uint32_t>(ram_for_weights_mib / p.layer_size_mib) : 0u;

    p.host_ram_layers       = std::min(remaining_layers, max_ram_layers);
    p.nvme_spill_layers     = remaining_layers - p.host_ram_layers;
    p.ram_host_weights_mib  = static_cast<double>(p.host_ram_layers) * p.layer_size_mib;
    p.ram_total_used_mib    = ram_fixed_mib + p.ram_host_weights_mib;
    p.ram_within_usable_cap = (p.ram_total_used_mib <= hw.host_ram_usable_mib + 1e-6);

    const double ram_overflow_mib = std::max(0.0, ram_fixed_mib - hw.host_ram_usable_mib);
    p.nvme_spill_mib = (p.nvme_spill_layers > 0u)
                           ? (static_cast<double>(p.nvme_spill_layers) * p.layer_size_mib)
                           : ram_overflow_mib;
    p.zero_ssd = (p.nvme_spill_layers == 0u) && (ram_overflow_mib <= 1e-6);

    // 6. WDDM Pinned Memory Separation (<= 12 GiB cap)
    p.wddm_pinned_headroom_mib = hw.runtime_pinned_headroom_mib;
    if (hw.wddm_separate_host_kv) {
        p.wddm_pinned_host_kv_mib       = 0.0;
        p.wddm_pinned_transfer_ring_mib = hw.transfer_ring_pinned_mib;
        const double pin_budget_for_weights = std::max(
            0.0, hw.wddm_pinned_cap_mib - p.wddm_pinned_headroom_mib - p.wddm_pinned_transfer_ring_mib);
        p.wddm_pinned_weights_mib = std::min(p.ram_host_weights_mib, pin_budget_for_weights);
    } else {
        p.wddm_pinned_host_kv_mib       = p.ram_host_kv_pageable_mib;
        p.wddm_pinned_transfer_ring_mib = 0.0;
        p.wddm_pinned_weights_mib       = p.ram_host_weights_mib;
    }
    p.wddm_pinned_total_mib = p.wddm_pinned_host_kv_mib + p.wddm_pinned_transfer_ring_mib +
                              p.wddm_pinned_headroom_mib + p.wddm_pinned_weights_mib;
    p.wddm_pinned_within_cap = (p.wddm_pinned_total_mib <= hw.wddm_pinned_cap_mib + 1e-6);

    p.feasible = p.vram_within_safe_cap && p.ram_within_usable_cap &&
                 p.wddm_pinned_within_cap && p.zero_ssd;
    return p;
}

// Enumerate the legacy 32K..1M matrix for Qwen4-35B-A3B:
//   5 contexts (32K..1M) x 3 KV formats x 2 PLE formats (PLE-Q4, PLE-CP2) x 3 Drafters (None, MTP, DFlash2)
inline std::vector<Kv1mBudgetPlan> enumerate_qwen4_35b_1m_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) {
    constexpr KvQuantFormat kKvFormats[3] = {
        KvQuantFormat::Int8, KvQuantFormat::K8V4, KvQuantFormat::OctaveK3V4};
    constexpr PleQuantFormat kPleFormats[2] = {
        PleQuantFormat::PleQ4, PleQuantFormat::PleCp2};
    constexpr DrafterMode kDrafters[3] = {
        DrafterMode::None, DrafterMode::Mtp, DrafterMode::DFlash2};

    std::vector<Kv1mBudgetPlan> plans;
    plans.reserve(5 * 3 * 2 * 3);
    for (int64_t ctx : kCtxCheckpoints) {
        for (KvQuantFormat kv : kKvFormats) {
            for (PleQuantFormat ple : kPleFormats) {
                for (DrafterMode dr : kDrafters) {
                    plans.push_back(plan_qwen4_35b_1m_budget(ctx, kv, ple, dr, idx_mode, kv_policy, hw, g));
                }
            }
        }
    }
    return plans;
}

// Enumerate the full 4K..1M matrix for Qwen4-35B-A3B (8 contexts x 3 KV x 2 PLE x 3 Drafters = 144 plans)
inline std::vector<Kv1mBudgetPlan> enumerate_qwen4_35b_4k_to_1m_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_35BA3BGeometry& g = {}) {
    constexpr KvQuantFormat kKvFormats[3] = {
        KvQuantFormat::Int8, KvQuantFormat::K8V4, KvQuantFormat::OctaveK3V4};
    constexpr PleQuantFormat kPleFormats[2] = {
        PleQuantFormat::PleQ4, PleQuantFormat::PleCp2};
    constexpr DrafterMode kDrafters[3] = {
        DrafterMode::None, DrafterMode::Mtp, DrafterMode::DFlash2};

    std::vector<Kv1mBudgetPlan> plans;
    plans.reserve(8 * 3 * 2 * 3);
    for (int64_t ctx : kCtxCheckpointsFull) {
        for (KvQuantFormat kv : kKvFormats) {
            for (PleQuantFormat ple : kPleFormats) {
                for (DrafterMode dr : kDrafters) {
                    plans.push_back(plan_qwen4_35b_1m_budget(ctx, kv, ple, dr, idx_mode, kv_policy, hw, g));
                }
            }
        }
    }
    return plans;
}

// Enumerate the full 4K..1M matrix for Qwen4-27B Dense (8 contexts x 3 KV x 3 Drafters = 72 plans)
inline std::vector<Dense27bBudgetPlan> enumerate_qwen4_27b_dense_matrix(
    IndexerStorageMode idx_mode = IndexerStorageMode::Int8Fp16Scale,
    KvPlacementPolicy kv_policy = KvPlacementPolicy::AutoStreamOnOverflow,
    const BudgetHardwareProfile& hw = {},
    const Qwen4_27BDenseGeometry& g = {}) {
    constexpr KvQuantFormat kKvFormats[3] = {
        KvQuantFormat::Int8, KvQuantFormat::K8V4, KvQuantFormat::OctaveK3V4};
    constexpr DrafterMode kDrafters[3] = {
        DrafterMode::None, DrafterMode::Mtp, DrafterMode::DFlash2};

    std::vector<Dense27bBudgetPlan> plans;
    plans.reserve(8 * 3 * 3);
    for (int64_t ctx : kCtxCheckpointsFull) {
        for (KvQuantFormat kv : kKvFormats) {
            for (DrafterMode dr : kDrafters) {
                plans.push_back(plan_qwen4_27b_dense_budget(ctx, kv, dr, idx_mode, kv_policy, hw, g));
            }
        }
    }
    return plans;
}

}  // namespace kv1m
}  // namespace core
}  // namespace strata
