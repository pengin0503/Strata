// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/mall_kv_lora_fuser.hpp
//
// MALL-KV-LoRA-Fuser: Infinity-Cache-Pinned LoRA Adapter + QKV/FFN Fused
// Working-Set Scheduler.
//
// Addresses the ~20% LoRA throughput penalty observed on AMD RX 7800 XT
// (161.53 -> 129.06 tok/s on Strata Code workloads) caused by separate LoRA
// A/B kernel launches thrashing VRAM/MALL and adding per-layer launch overhead.
//
// Key mechanisms:
//   1. Dynamic runtime env toggle `mall_kv_lora_fuser_enabled()` reading
//      STRATA_MALL_KV_LORA_FUSER on every call (never static-const cached,
//      default OFF) while strictly enforcing STRATA_KV_FP8 == 0.
//   2. Contiguous 128-byte-aligned MALL-Resident Adapter Slab packing for all
//      active LoRA A & B matrices (rank 8..64, FP16/BF16/FP32) with exact
//      residency classification for RX 7800 XT 64 MiB Infinity Cache (MALL)
//      and clean fallback for RTX 3060 3 MiB L2.
//   3. Q/K/V and Gate/Up fused single-launch Wave32 pass scheduling, reducing
//      per-layer LoRA launches from 6-7 down to 2 (>= 3x reduction) and
//      estimating LoRA Overhead Recovery % and Recovered tok/s.
//   4. Host-verifiable fused QKV LoRA rank-update reference
//      `apply_fused_qkv_lora_f32` numerically equivalent (< 1e-5 max abs err)
//      to separate Q + s*B_q(A_q*x), K + s*B_k(A_k*x), V + s*B_v(A_v*x).
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in `namespace strata::core`.
//   - STRATA_KV_FP8 == 0 compile-time & runtime guard (FP8 strictly rejected).
//   - Full NaN / Inf / zero-rank / integer-overflow / bounds safety.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <span>
#include <vector>

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif

static_assert(STRATA_KV_FP8 == 0,
              "STRATA_KV_FP8 must be 0: FP8 KV/LoRA cache is strictly forbidden.");

namespace strata::core {

inline constexpr const char* kMallKvLoraFuserEnvVar = "STRATA_MALL_KV_LORA_FUSER";
inline constexpr const char* kMallKvLoraFp8EnvVar   = "STRATA_KV_FP8";

inline constexpr uint64_t kMallSlabAlignmentBytes     = 128ULL;
inline constexpr uint32_t kMallWave32Width            = 32U;
inline constexpr uint64_t kRx7800XtMallBytes          = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kRtx3060L2Bytes             = 3ULL * 1024ULL * 1024ULL;
inline constexpr double   kDefaultBaseTokPerSec       = 161.53;
inline constexpr double   kDefaultLoraUnfusedTokSec   = 129.06;
inline constexpr double   kDefaultMallPinBudgetFrac   = 0.85;
inline constexpr double   kMaxRecoverableOverheadFrac = 0.92;

// Case-insensitive whitespace-trimmed string match helper for env parsing.
inline bool mall_kv_lora_env_truthy(const char* env_name) noexcept {
    const char* raw = std::getenv(env_name);
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes");
}

// Returns true if STRATA_KV_FP8 is set to anything other than an explicit
// disabled value (unset, empty/whitespace, "0", "false", "off", "no").
// Fail-closed so values such as "2", "fp8", or "e4m3" are strictly rejected.
inline bool mall_kv_lora_fp8_env_requested() noexcept {
    const char* raw = std::getenv(kMallKvLoraFp8EnvVar);
    if (raw == nullptr) {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    const bool explicitly_disabled =
        ieq(raw, "0") || ieq(raw, "false") || ieq(raw, "off") || ieq(raw, "no");
    return !explicitly_disabled;
}

// Dynamic runtime environment toggle: reads STRATA_MALL_KV_LORA_FUSER on every
// call (NEVER static-const cached). Defaults to OFF (false).
// Strictly returns false if STRATA_KV_FP8 is requested in the environment.
inline bool mall_kv_lora_fuser_enabled() noexcept {
    if (mall_kv_lora_fp8_env_requested()) {
        return false;
    }
    return mall_kv_lora_env_truthy(kMallKvLoraFuserEnvVar);
}

enum class MallLoraDtype : uint8_t {
    kFp16 = 0,
    kBf16 = 1,
    kFp32 = 2,
    kFp8E4M3 = 3,  // Strictly rejected
    kFp8E5M2 = 4   // Strictly rejected
};

inline constexpr bool mall_lora_dtype_is_fp8(MallLoraDtype dt) noexcept {
    return dt == MallLoraDtype::kFp8E4M3 || dt == MallLoraDtype::kFp8E5M2;
}

inline constexpr uint64_t mall_lora_dtype_bytes(MallLoraDtype dt) noexcept {
    switch (dt) {
        case MallLoraDtype::kFp16:
        case MallLoraDtype::kBf16:
            return 2ULL;
        case MallLoraDtype::kFp32:
            return 4ULL;
        case MallLoraDtype::kFp8E4M3:
        case MallLoraDtype::kFp8E5M2:
            return 1ULL;
    }
    return 0ULL;
}

enum class MallKvLoraStatus : uint8_t {
    kOk = 0,
    kFp8Rejected = 1,
    kInvalidConfig = 2,
    kNonFiniteInput = 3,
    kOverflow = 4,
    kBufferSizeMismatch = 5
};

enum class MallResidencyMode : uint8_t {
    kFullMallPinned = 0,       // Entire multi-layer adapter slab + rank intermediates fit in cache
    kPerLayerL2Pinned = 1,     // Single-layer adapter slab + rank intermediates fit in cache
    kVramStreamingFallback = 2 // Exceeds cache; streams from VRAM while keeping fused launches
};

enum class MallLoraTargetKind : uint8_t {
    kQ = 0,
    kK = 1,
    kV = 2,
    kO = 3,
    kGate = 4,
    kUp = 5,
    kDown = 6
};

enum class MallFusedPassKind : uint8_t {
    kAttentionQkvFused = 0,
    kFfnGateUpFused = 1
};

// Overflow-safe uint64 arithmetic helpers.
inline bool mall_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool mall_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0ULL && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool mall_checked_align_up_u64(uint64_t value, uint64_t alignment, uint64_t& out) noexcept {
    if (alignment == 0ULL || (alignment & (alignment - 1ULL)) != 0ULL) {
        return false;
    }
    const uint64_t mask = alignment - 1ULL;
    if (value > std::numeric_limits<uint64_t>::max() - mask) {
        return false;
    }
    out = (value + mask) & ~mask;
    return true;
}

// GPU memory hierarchy & execution profile.
struct MallGpuProfile {
    const char* name             = "RX 7800 XT (gfx1101)";
    uint64_t    cache_bytes      = kRx7800XtMallBytes;
    uint64_t    alignment_bytes  = kMallSlabAlignmentBytes;
    uint32_t    wave_size        = kMallWave32Width;
    double      vram_bw_gb_s     = 624.0;
    double      cache_bw_gb_s    = 1900.0;
    double      launch_overhead_us = 6.5;
    double      pin_budget_fraction = kDefaultMallPinBudgetFrac;

    static constexpr MallGpuProfile rx7800xt() noexcept {
        return MallGpuProfile{
            "RX 7800 XT (gfx1101)",
            kRx7800XtMallBytes,
            kMallSlabAlignmentBytes,
            kMallWave32Width,
            624.0,
            1900.0,
            6.5,
            kDefaultMallPinBudgetFrac
        };
    }

    static constexpr MallGpuProfile rtx3060() noexcept {
        return MallGpuProfile{
            "RTX 3060 (sm_86)",
            kRtx3060L2Bytes,
            kMallSlabAlignmentBytes,
            kMallWave32Width,
            360.0,
            900.0,
            5.0,
            kDefaultMallPinBudgetFrac
        };
    }
};

// Model + LoRA adapter configuration.
struct MallKvLoraConfig {
    uint32_t      num_layers              = 32U;
    uint32_t      hidden_dim              = 4096U;
    uint32_t      q_dim                   = 4096U;
    uint32_t      kv_dim                  = 1024U;
    uint32_t      ffn_dim                 = 11008U;
    uint32_t      rank                    = 16U;
    uint32_t      batch_tokens            = 1U;
    MallLoraDtype adapter_dtype           = MallLoraDtype::kFp16;
    MallLoraDtype kv_cache_dtype          = MallLoraDtype::kFp16;

    // Active LoRA target projections per layer.
    bool enable_q    = true;
    bool enable_k    = true;
    bool enable_v    = true;
    bool enable_o    = true;
    bool enable_gate = true;
    bool enable_up   = true;
    bool enable_down = true;

    // Baseline benchmark telemetry for overhead recovery estimation.
    double base_tok_per_sec         = kDefaultBaseTokPerSec;
    double lora_unfused_tok_per_sec = kDefaultLoraUnfusedTokSec;
};

// One 128-byte-aligned tensor entry inside a layer's MALL-Resident Adapter Slab.
struct MallSlabEntry {
    MallLoraTargetKind target            = MallLoraTargetKind::kQ;
    bool               is_b_matrix       = false;
    uint32_t           rows              = 0U;
    uint32_t           cols              = 0U;
    uint64_t           offset_bytes      = 0ULL;
    uint64_t           raw_bytes         = 0ULL;
    uint64_t           aligned_bytes     = 0ULL;
    MallFusedPassKind  pass_kind         = MallFusedPassKind::kAttentionQkvFused;
};

// Descriptor of a fused single-launch Wave32 pass within a layer.
struct MallFusedPassDesc {
    MallFusedPassKind kind                 = MallFusedPassKind::kAttentionQkvFused;
    uint32_t          wave_size            = kMallWave32Width;
    uint32_t          fused_projections    = 0U;
    uint32_t          wave32_workgroups    = 0U;
    uint64_t          slab_offset_bytes    = 0ULL;
    uint64_t          slab_span_bytes      = 0ULL;
};

// Complete scheduling, residency, and throughput recovery plan.
struct MallKvLoraPlan {
    MallKvLoraStatus  status                        = MallKvLoraStatus::kOk;
    MallResidencyMode residency_mode                = MallResidencyMode::kFullMallPinned;

    uint64_t          alignment_bytes               = kMallSlabAlignmentBytes;
    uint64_t          layer_slab_bytes              = 0ULL;
    uint64_t          total_adapter_slab_bytes      = 0ULL;
    uint64_t          intermediate_activation_bytes = 0ULL;
    uint64_t          layer_working_set_bytes       = 0ULL;
    uint64_t          total_working_set_bytes       = 0ULL;
    uint64_t          effective_cache_budget_bytes  = 0ULL;
    double            cache_utilization_pct         = 0.0;

    uint32_t          unfused_launches_per_layer    = 0U;
    uint32_t          fused_launches_per_layer      = 0U;
    uint32_t          total_unfused_launches        = 0U;
    uint32_t          total_fused_launches          = 0U;
    double            launch_reduction_factor       = 1.0;

    double            lora_overhead_ms              = 0.0;
    double            recovered_overhead_ms         = 0.0;
    double            overhead_recovery_pct         = 0.0;
    double            recovered_tok_per_sec         = 0.0;

    std::vector<MallSlabEntry>     layer_slab_entries;
    std::vector<MallFusedPassDesc> fused_passes;

    bool ok() const noexcept { return status == MallKvLoraStatus::kOk; }
    bool fits_full_mall() const noexcept {
        return ok() && residency_mode == MallResidencyMode::kFullMallPinned;
    }
};

class MallKvLoraFuser {
public:
    static MallKvLoraPlan plan(const MallKvLoraConfig& cfg,
                               const MallGpuProfile& gpu = MallGpuProfile::rx7800xt()) {
        MallKvLoraPlan out{};
        out.alignment_bytes = gpu.alignment_bytes;

        // 1. Strict FP8 rejection (runtime env + adapter/KV dtype).
        if (mall_kv_lora_fp8_env_requested() ||
            mall_lora_dtype_is_fp8(cfg.adapter_dtype) ||
            mall_lora_dtype_is_fp8(cfg.kv_cache_dtype)) {
            out.status = MallKvLoraStatus::kFp8Rejected;
            return out;
        }

        // 2. Validate finite floating-point parameters and GPU profile.
        if (!std::isfinite(gpu.vram_bw_gb_s) || gpu.vram_bw_gb_s <= 0.0 ||
            !std::isfinite(gpu.cache_bw_gb_s) || gpu.cache_bw_gb_s <= 0.0 ||
            !std::isfinite(gpu.launch_overhead_us) || gpu.launch_overhead_us < 0.0 ||
            !std::isfinite(gpu.pin_budget_fraction) ||
            gpu.pin_budget_fraction <= 0.0 || gpu.pin_budget_fraction > 1.0 ||
            !std::isfinite(cfg.base_tok_per_sec) || cfg.base_tok_per_sec <= 0.0 ||
            !std::isfinite(cfg.lora_unfused_tok_per_sec) || cfg.lora_unfused_tok_per_sec <= 0.0) {
            out.status = MallKvLoraStatus::kNonFiniteInput;
            return out;
        }

        if (gpu.cache_bytes == 0ULL || gpu.wave_size == 0U ||
            gpu.alignment_bytes < kMallSlabAlignmentBytes ||
            (gpu.alignment_bytes & (gpu.alignment_bytes - 1ULL)) != 0ULL) {
            out.status = MallKvLoraStatus::kInvalidConfig;
            return out;
        }

        const uint64_t elem_bytes = mall_lora_dtype_bytes(cfg.adapter_dtype);
        if (elem_bytes == 0ULL || cfg.num_layers == 0U || cfg.hidden_dim == 0U ||
            cfg.q_dim == 0U || cfg.kv_dim == 0U || cfg.ffn_dim == 0U ||
            cfg.batch_tokens == 0U) {
            out.status = MallKvLoraStatus::kInvalidConfig;
            return out;
        }

        if (gpu.pin_budget_fraction >= 1.0) {
            out.effective_cache_budget_bytes = gpu.cache_bytes;
        } else {
            constexpr double kTwoPow64 = 18446744073709551616.0;
            const double scaled =
                std::floor(static_cast<double>(gpu.cache_bytes) * gpu.pin_budget_fraction);
            if (!std::isfinite(scaled) || scaled <= 0.0) {
                out.effective_cache_budget_bytes = 0ULL;
            } else if (scaled >= kTwoPow64) {
                out.effective_cache_budget_bytes = gpu.cache_bytes;
            } else {
                out.effective_cache_budget_bytes =
                    std::min<uint64_t>(static_cast<uint64_t>(scaled), gpu.cache_bytes);
            }
        }
        if (out.effective_cache_budget_bytes == 0ULL) {
            out.status = MallKvLoraStatus::kInvalidConfig;
            return out;
        }

        // 3. Zero-rank safety: clean no-op plan with zero slab & zero overhead.
        if (cfg.rank == 0U) {
            out.status = MallKvLoraStatus::kOk;
            out.residency_mode = MallResidencyMode::kFullMallPinned;
            out.recovered_tok_per_sec = cfg.base_tok_per_sec;
            return out;
        }

        // 4. Pack active LoRA A & B matrices into a contiguous 128B-aligned slab.
        uint64_t cursor = 0ULL;
        auto append_pair = [&](MallLoraTargetKind kind,
                               uint32_t in_dim,
                               uint32_t out_dim,
                               MallFusedPassKind pass_kind) -> bool {
            // A matrix: [rank, in_dim]
            uint64_t a_elems = 0ULL;
            uint64_t a_raw   = 0ULL;
            uint64_t a_align = 0ULL;
            if (!mall_checked_mul_u64(cfg.rank, in_dim, a_elems) ||
                !mall_checked_mul_u64(a_elems, elem_bytes, a_raw) ||
                !mall_checked_align_up_u64(a_raw, gpu.alignment_bytes, a_align)) {
                return false;
            }
            MallSlabEntry a_entry{};
            a_entry.target        = kind;
            a_entry.is_b_matrix   = false;
            a_entry.rows          = cfg.rank;
            a_entry.cols          = in_dim;
            a_entry.offset_bytes  = cursor;
            a_entry.raw_bytes     = a_raw;
            a_entry.aligned_bytes = a_align;
            a_entry.pass_kind     = pass_kind;
            out.layer_slab_entries.push_back(a_entry);
            if (!mall_checked_add_u64(cursor, a_align, cursor)) {
                return false;
            }

            // B matrix: [out_dim, rank]
            uint64_t b_elems = 0ULL;
            uint64_t b_raw   = 0ULL;
            uint64_t b_align = 0ULL;
            if (!mall_checked_mul_u64(out_dim, cfg.rank, b_elems) ||
                !mall_checked_mul_u64(b_elems, elem_bytes, b_raw) ||
                !mall_checked_align_up_u64(b_raw, gpu.alignment_bytes, b_align)) {
                return false;
            }
            MallSlabEntry b_entry{};
            b_entry.target        = kind;
            b_entry.is_b_matrix   = true;
            b_entry.rows          = out_dim;
            b_entry.cols          = cfg.rank;
            b_entry.offset_bytes  = cursor;
            b_entry.raw_bytes     = b_raw;
            b_entry.aligned_bytes = b_align;
            b_entry.pass_kind     = pass_kind;
            out.layer_slab_entries.push_back(b_entry);
            if (!mall_checked_add_u64(cursor, b_align, cursor)) {
                return false;
            }
            return true;
        };

        // Group 1: Attention pass (Q, K, V fused A + O epilogue)
        const uint64_t attn_start = cursor;
        uint32_t attn_projs = 0U;
        uint32_t attn_max_out = 0U;
        if (cfg.enable_q) {
            if (!append_pair(MallLoraTargetKind::kQ, cfg.hidden_dim, cfg.q_dim,
                             MallFusedPassKind::kAttentionQkvFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++attn_projs;
            attn_max_out = std::max(attn_max_out, cfg.q_dim);
        }
        if (cfg.enable_k) {
            if (!append_pair(MallLoraTargetKind::kK, cfg.hidden_dim, cfg.kv_dim,
                             MallFusedPassKind::kAttentionQkvFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++attn_projs;
            attn_max_out = std::max(attn_max_out, cfg.kv_dim);
        }
        if (cfg.enable_v) {
            if (!append_pair(MallLoraTargetKind::kV, cfg.hidden_dim, cfg.kv_dim,
                             MallFusedPassKind::kAttentionQkvFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++attn_projs;
            attn_max_out = std::max(attn_max_out, cfg.kv_dim);
        }
        if (cfg.enable_o) {
            if (!append_pair(MallLoraTargetKind::kO, cfg.q_dim, cfg.hidden_dim,
                             MallFusedPassKind::kAttentionQkvFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++attn_projs;
            attn_max_out = std::max(attn_max_out, cfg.hidden_dim);
        }
        if (attn_projs > 0U) {
            MallFusedPassDesc pass{};
            pass.kind              = MallFusedPassKind::kAttentionQkvFused;
            pass.wave_size         = gpu.wave_size;
            pass.fused_projections = attn_projs;
            pass.wave32_workgroups = 1U + (attn_max_out - 1U) / gpu.wave_size;
            pass.slab_offset_bytes = attn_start;
            pass.slab_span_bytes   = cursor - attn_start;
            out.fused_passes.push_back(pass);
        }

        // Group 2: FFN pass (Gate, Up fused A + Down epilogue)
        const uint64_t ffn_start = cursor;
        uint32_t ffn_projs = 0U;
        uint32_t ffn_max_out = 0U;
        if (cfg.enable_gate) {
            if (!append_pair(MallLoraTargetKind::kGate, cfg.hidden_dim, cfg.ffn_dim,
                             MallFusedPassKind::kFfnGateUpFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++ffn_projs;
            ffn_max_out = std::max(ffn_max_out, cfg.ffn_dim);
        }
        if (cfg.enable_up) {
            if (!append_pair(MallLoraTargetKind::kUp, cfg.hidden_dim, cfg.ffn_dim,
                             MallFusedPassKind::kFfnGateUpFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++ffn_projs;
            ffn_max_out = std::max(ffn_max_out, cfg.ffn_dim);
        }
        if (cfg.enable_down) {
            if (!append_pair(MallLoraTargetKind::kDown, cfg.ffn_dim, cfg.hidden_dim,
                             MallFusedPassKind::kFfnGateUpFused)) {
                out.status = MallKvLoraStatus::kOverflow;
                return out;
            }
            ++ffn_projs;
            ffn_max_out = std::max(ffn_max_out, cfg.hidden_dim);
        }
        if (ffn_projs > 0U) {
            MallFusedPassDesc pass{};
            pass.kind              = MallFusedPassKind::kFfnGateUpFused;
            pass.wave_size         = gpu.wave_size;
            pass.fused_projections = ffn_projs;
            pass.wave32_workgroups = 1U + (ffn_max_out - 1U) / gpu.wave_size;
            pass.slab_offset_bytes = ffn_start;
            pass.slab_span_bytes   = cursor - ffn_start;
            out.fused_passes.push_back(pass);
        }

        out.unfused_launches_per_layer = attn_projs + ffn_projs;
        out.fused_launches_per_layer   = static_cast<uint32_t>(out.fused_passes.size());

        // If no target projections enabled, treat as clean no-op.
        if (out.unfused_launches_per_layer == 0U) {
            out.status = MallKvLoraStatus::kOk;
            out.residency_mode = MallResidencyMode::kFullMallPinned;
            out.recovered_tok_per_sec = cfg.base_tok_per_sec;
            return out;
        }

        // 5. Total slab + intermediate rank activation working set (overflow-safe).
        out.layer_slab_bytes = cursor;
        if (!mall_checked_mul_u64(out.layer_slab_bytes, cfg.num_layers,
                                  out.total_adapter_slab_bytes)) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }

        // Intermediate rank activations (FP32) for the largest fused group:
        // batch_tokens * max_group_projs * rank * sizeof(float), 128B aligned.
        const uint64_t max_group_projs = static_cast<uint64_t>(std::max(attn_projs, ffn_projs));
        uint64_t inter_elems = 0ULL;
        uint64_t inter_raw   = 0ULL;
        if (!mall_checked_mul_u64(cfg.batch_tokens, max_group_projs, inter_elems) ||
            !mall_checked_mul_u64(inter_elems, cfg.rank, inter_elems) ||
            !mall_checked_mul_u64(inter_elems, sizeof(float), inter_raw) ||
            !mall_checked_align_up_u64(inter_raw, gpu.alignment_bytes,
                                       out.intermediate_activation_bytes)) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }

        if (!mall_checked_add_u64(out.layer_slab_bytes, out.intermediate_activation_bytes,
                                  out.layer_working_set_bytes) ||
            !mall_checked_add_u64(out.total_adapter_slab_bytes, out.intermediate_activation_bytes,
                                  out.total_working_set_bytes)) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }

        // 6. Classify cache residency (RX 7800 XT 64 MiB MALL vs RTX 3060 3 MiB L2 fallback).
        if (out.total_working_set_bytes <= out.effective_cache_budget_bytes) {
            out.residency_mode = MallResidencyMode::kFullMallPinned;
        } else if (out.layer_working_set_bytes <= out.effective_cache_budget_bytes) {
            out.residency_mode = MallResidencyMode::kPerLayerL2Pinned;
        } else {
            out.residency_mode = MallResidencyMode::kVramStreamingFallback;
        }

        out.cache_utilization_pct =
            (static_cast<double>(out.total_working_set_bytes) /
             static_cast<double>(gpu.cache_bytes)) * 100.0;

        // 7. Launch count reduction & throughput recovery estimate.
        uint64_t tot_unfused = 0ULL;
        uint64_t tot_fused   = 0ULL;
        if (!mall_checked_mul_u64(out.unfused_launches_per_layer, cfg.num_layers, tot_unfused) ||
            !mall_checked_mul_u64(out.fused_launches_per_layer, cfg.num_layers, tot_fused) ||
            tot_unfused > std::numeric_limits<uint32_t>::max() ||
            tot_fused > std::numeric_limits<uint32_t>::max()) {
            out.status = MallKvLoraStatus::kOverflow;
            return out;
        }
        out.total_unfused_launches = static_cast<uint32_t>(tot_unfused);
        out.total_fused_launches   = static_cast<uint32_t>(tot_fused);
        out.launch_reduction_factor =
            static_cast<double>(out.unfused_launches_per_layer) /
            static_cast<double>(out.fused_launches_per_layer);

        const double t_base_ms    = 1000.0 / cfg.base_tok_per_sec;
        const double t_unfused_ms = 1000.0 / cfg.lora_unfused_tok_per_sec;
        if (!std::isfinite(t_base_ms) || !std::isfinite(t_unfused_ms)) {
            out.status = MallKvLoraStatus::kNonFiniteInput;
            return out;
        }
        out.lora_overhead_ms      = std::max(0.0, t_unfused_ms - t_base_ms);

        if (out.lora_overhead_ms > 0.0) {
            const uint32_t saved_launches =
                (out.total_unfused_launches > out.total_fused_launches)
                    ? (out.total_unfused_launches - out.total_fused_launches)
                    : 0U;
            const double launch_saved_ms =
                static_cast<double>(saved_launches) * (gpu.launch_overhead_us * 1e-3);

            // Adapter slab bandwidth time saved when pinned in MALL/L2 vs VRAM streaming.
            const double bytes_moved = static_cast<double>(out.total_adapter_slab_bytes);
            const double vram_ms     = bytes_moved / (gpu.vram_bw_gb_s * 1e6);
            const double cache_ms    = bytes_moved / (gpu.cache_bw_gb_s * 1e6);
            const double raw_bw_saved_ms = std::max(0.0, vram_ms - cache_ms);

            double pin_bw_scale = 0.0;
            if (out.residency_mode == MallResidencyMode::kFullMallPinned) {
                // Full MALL pinning avoids both adapter VRAM reads and KV cache eviction thrashing.
                pin_bw_scale = 1.0;
            } else if (out.residency_mode == MallResidencyMode::kPerLayerL2Pinned) {
                pin_bw_scale = 0.40;
            } else {
                pin_bw_scale = 0.0;
            }

            const double raw_recovered_ms = launch_saved_ms + raw_bw_saved_ms * pin_bw_scale;
            const double max_recoverable_ms = out.lora_overhead_ms * kMaxRecoverableOverheadFrac;
            out.recovered_overhead_ms = std::clamp(raw_recovered_ms, 0.0, max_recoverable_ms);
            out.overhead_recovery_pct =
                (out.recovered_overhead_ms / out.lora_overhead_ms) * 100.0;
            out.recovered_tok_per_sec =
                1000.0 / (t_unfused_ms - out.recovered_overhead_ms);
        } else {
            out.recovered_overhead_ms = 0.0;
            out.overhead_recovery_pct = 0.0;
            out.recovered_tok_per_sec = cfg.lora_unfused_tok_per_sec;
        }

        out.status = MallKvLoraStatus::kOk;
        return out;
    }
};

// Packs separate LoRA A_q, A_k, A_v matrices ([rank, hidden_dim] each) into a
// single contiguous fused A_qkv matrix ([3 * rank, hidden_dim]) for single-pass
// QKV projection.
inline MallKvLoraStatus pack_qkv_lora_a_f32(std::span<const float> a_q,
                                            std::span<const float> a_k,
                                            std::span<const float> a_v,
                                            size_t rank,
                                            size_t hidden_dim,
                                            std::vector<float>& a_qkv_out) {
    if (mall_kv_lora_fp8_env_requested()) {
        return MallKvLoraStatus::kFp8Rejected;
    }
    if (rank == 0U) {
        a_qkv_out.clear();
        return MallKvLoraStatus::kOk;
    }
    if (hidden_dim == 0U) {
        return MallKvLoraStatus::kInvalidConfig;
    }
    uint64_t expected_u64 = 0ULL;
    uint64_t total_u64    = 0ULL;
    if (!mall_checked_mul_u64(rank, hidden_dim, expected_u64) ||
        !mall_checked_mul_u64(expected_u64, 3ULL, total_u64) ||
        total_u64 > std::numeric_limits<size_t>::max()) {
        return MallKvLoraStatus::kOverflow;
    }
    const size_t expected = static_cast<size_t>(expected_u64);
    if (a_q.size() != expected || a_k.size() != expected || a_v.size() != expected) {
        return MallKvLoraStatus::kBufferSizeMismatch;
    }
    auto all_finite = [](std::span<const float> s) noexcept {
        for (float v : s) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    };
    if (!all_finite(a_q) || !all_finite(a_k) || !all_finite(a_v)) {
        return MallKvLoraStatus::kNonFiniteInput;
    }

    a_qkv_out.resize(static_cast<size_t>(total_u64));
    std::copy(a_q.begin(), a_q.end(), a_qkv_out.begin());
    std::copy(a_k.begin(), a_k.end(), a_qkv_out.begin() + static_cast<std::ptrdiff_t>(expected));
    std::copy(a_v.begin(), a_v.end(),
              a_qkv_out.begin() + static_cast<std::ptrdiff_t>(2U * expected));
    return MallKvLoraStatus::kOk;
}

// Host-verifiable fused QKV LoRA rank-update reference.
// Computes in a single fused pass over x:
//   h_q = A_q * x,  h_k = A_k * x,  h_v = A_v * x   (via packed A_qkv [3*rank, hidden_dim])
//   Q += scale * (B_q * h_q)
//   K += scale * (B_k * h_k)
//   V += scale * (B_v * h_v)
// Numerically equivalent (< 1e-5 max abs error) to separate unfused Q/K/V LoRA passes.
inline MallKvLoraStatus apply_fused_qkv_lora_f32(std::span<const float> x,
                                                 std::span<const float> a_qkv_packed,
                                                 std::span<const float> b_q,
                                                 std::span<const float> b_k,
                                                 std::span<const float> b_v,
                                                 std::span<float>       q_out,
                                                 std::span<float>       k_out,
                                                 std::span<float>       v_out,
                                                 size_t                 num_tokens,
                                                 size_t                 hidden_dim,
                                                 size_t                 q_dim,
                                                 size_t                 kv_dim,
                                                 size_t                 rank,
                                                 float                  scale) {
    // 1. Strict FP8 runtime guard.
    if (mall_kv_lora_fp8_env_requested()) {
        return MallKvLoraStatus::kFp8Rejected;
    }

    // 2. Finite scale check.
    if (!std::isfinite(scale)) {
        return MallKvLoraStatus::kNonFiniteInput;
    }

    // 3. Zero-rank or zero-token safety: clean no-op.
    if (rank == 0U || num_tokens == 0U) {
        return MallKvLoraStatus::kOk;
    }

    if (hidden_dim == 0U || q_dim == 0U || kv_dim == 0U) {
        return MallKvLoraStatus::kInvalidConfig;
    }

    // 4. Overflow-safe buffer size checks.
    uint64_t x_sz = 0ULL, a_one_sz = 0ULL, a_tot_sz = 0ULL;
    uint64_t bq_sz = 0ULL, bkv_sz = 0ULL;
    uint64_t q_sz = 0ULL, kv_sz = 0ULL, inter_sz = 0ULL;
    if (!mall_checked_mul_u64(num_tokens, hidden_dim, x_sz) ||
        !mall_checked_mul_u64(rank, hidden_dim, a_one_sz) ||
        !mall_checked_mul_u64(a_one_sz, 3ULL, a_tot_sz) ||
        !mall_checked_mul_u64(q_dim, rank, bq_sz) ||
        !mall_checked_mul_u64(kv_dim, rank, bkv_sz) ||
        !mall_checked_mul_u64(num_tokens, q_dim, q_sz) ||
        !mall_checked_mul_u64(num_tokens, kv_dim, kv_sz) ||
        !mall_checked_mul_u64(rank, 3ULL, inter_sz)) {
        return MallKvLoraStatus::kOverflow;
    }

    if (x.size() != x_sz || a_qkv_packed.size() != a_tot_sz ||
        b_q.size() != bq_sz || b_k.size() != bkv_sz || b_v.size() != bkv_sz ||
        q_out.size() != q_sz || k_out.size() != kv_sz || v_out.size() != kv_sz) {
        return MallKvLoraStatus::kBufferSizeMismatch;
    }

    // 5. NaN / Inf validation on all inputs & initial outputs before mutating state.
    auto all_finite = [](std::span<const float> s) noexcept {
        for (float v : s) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
        return true;
    };
    if (!all_finite(x) || !all_finite(a_qkv_packed) ||
        !all_finite(b_q) || !all_finite(b_k) || !all_finite(b_v) ||
        !all_finite(q_out) || !all_finite(k_out) || !all_finite(v_out)) {
        return MallKvLoraStatus::kNonFiniteInput;
    }

    // 6. Fused single-pass Wave32-style rank projection & B epilogue per token.
    // Stage into temporary buffers so mid-computation float overflow never
    // partially mutates q_out / k_out / v_out.
    std::vector<double> h_qkv(static_cast<size_t>(inter_sz), 0.0);
    std::vector<float> q_tmp(q_out.begin(), q_out.end());
    std::vector<float> k_tmp(k_out.begin(), k_out.end());
    std::vector<float> v_tmp(v_out.begin(), v_out.end());
    const size_t r2 = 2U * rank;
    const double scale_d = static_cast<double>(scale);

    for (size_t t = 0U; t < num_tokens; ++t) {
        const float* x_row = x.data() + t * hidden_dim;
        std::fill(h_qkv.begin(), h_qkv.end(), 0.0);

        // Single pass over packed A_qkv [3*rank, hidden_dim] while x_row stays hot in L0/L1.
        for (size_t r = 0U; r < rank; ++r) {
            const float* aq_row = a_qkv_packed.data() + r * hidden_dim;
            const float* ak_row = a_qkv_packed.data() + (rank + r) * hidden_dim;
            const float* av_row = a_qkv_packed.data() + (r2 + r) * hidden_dim;

            double acc_q = 0.0;
            double acc_k = 0.0;
            double acc_v = 0.0;
            for (size_t h = 0U; h < hidden_dim; ++h) {
                const double xv = static_cast<double>(x_row[h]);
                acc_q += static_cast<double>(aq_row[h]) * xv;
                acc_k += static_cast<double>(ak_row[h]) * xv;
                acc_v += static_cast<double>(av_row[h]) * xv;
            }
            if (!std::isfinite(acc_q) || !std::isfinite(acc_k) || !std::isfinite(acc_v)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            h_qkv[r]        = acc_q;
            h_qkv[rank + r] = acc_k;
            h_qkv[r2 + r]   = acc_v;
        }

        // B_q epilogue -> Q += scale * (B_q * h_q)
        float* q_row = q_tmp.data() + t * q_dim;
        for (size_t o = 0U; o < q_dim; ++o) {
            const float* bq_row = b_q.data() + o * rank;
            double acc = 0.0;
            for (size_t r = 0U; r < rank; ++r) {
                acc += static_cast<double>(bq_row[r]) * h_qkv[r];
            }
            const double updated = static_cast<double>(q_row[o]) + scale_d * acc;
            const float updated_f = static_cast<float>(updated);
            if (!std::isfinite(updated) || !std::isfinite(updated_f)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            q_row[o] = updated_f;
        }

        // B_k & B_v epilogue -> K += scale * (B_k * h_k), V += scale * (B_v * h_v)
        float* k_row = k_tmp.data() + t * kv_dim;
        float* v_row = v_tmp.data() + t * kv_dim;
        for (size_t o = 0U; o < kv_dim; ++o) {
            const float* bk_row = b_k.data() + o * rank;
            const float* bv_row = b_v.data() + o * rank;
            double acc_k = 0.0;
            double acc_v = 0.0;
            for (size_t r = 0U; r < rank; ++r) {
                acc_k += static_cast<double>(bk_row[r]) * h_qkv[rank + r];
                acc_v += static_cast<double>(bv_row[r]) * h_qkv[r2 + r];
            }
            const double updated_k = static_cast<double>(k_row[o]) + scale_d * acc_k;
            const double updated_v = static_cast<double>(v_row[o]) + scale_d * acc_v;
            const float updated_kf = static_cast<float>(updated_k);
            const float updated_vf = static_cast<float>(updated_v);
            if (!std::isfinite(updated_k) || !std::isfinite(updated_v) ||
                !std::isfinite(updated_kf) || !std::isfinite(updated_vf)) {
                return MallKvLoraStatus::kNonFiniteInput;
            }
            k_row[o] = updated_kf;
            v_row[o] = updated_vf;
        }
    }

    std::copy(q_tmp.begin(), q_tmp.end(), q_out.begin());
    std::copy(k_tmp.begin(), k_tmp.end(), k_out.begin());
    std::copy(v_tmp.begin(), v_tmp.end(), v_out.begin());
    return MallKvLoraStatus::kOk;
}

}  // namespace strata::core
