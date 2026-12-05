#pragma once

// ============================================================================
// GPU-Resident HIP (gfx1101 Wave32) / CUDA Kernels for Jason Titus alesha-v3
// ============================================================================
// Eliminates per-layer host D2H/H2D round-trips on SessionState::R[8192] by
// keeping all 46 active FP32 tensors (HCWorkspaceEntry + 4x HCCrossPassMixer)
// and 160.5 KiB of workspace scratch resident in a single 256-byte aligned VRAM
// arena. All switches remain default OFF; T=1 and OFF never launch these kernels.

#include "strata/core/alesha_v3_loop.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {

struct AleshaV3DeviceMixer {
    float* delta_kappa = nullptr;  // [8192]
    float* dkappa_pass = nullptr;  // [7, 8192]
    float* dkappa_rem  = nullptr;  // [7, 8192]
    float* gamma       = nullptr;  // [8192]
    float* gamma_pass  = nullptr;  // [7, 8192]
    float* gamma_rem   = nullptr;  // [7, 8192]
    float* mix_a       = nullptr;  // [128, 8192]
    float* mix_b       = nullptr;  // [8192, 128]
    float* norm_weight = nullptr;  // [8192]
};

struct AleshaV3DeviceArena {
    void* base = nullptr;
    size_t total_bytes = 0;

    // HCWorkspaceEntry (10 tensors)
    float* entry_a       = nullptr;  // [128, 16384]
    float* entry_b       = nullptr;  // [8192, 128]
    float* g_mix_base    = nullptr;  // [8192]
    float* g_mix_pass    = nullptr;  // [7, 8192]
    float* g_mix_rem     = nullptr;  // [7, 8192]
    float* g_state_base  = nullptr;  // [8192]
    float* g_state_pass  = nullptr;  // [7, 8192]
    float* g_state_rem   = nullptr;  // [7, 8192]
    float* norm_a_weight = nullptr;  // [8192]
    float* norm_s_weight = nullptr;  // [8192]

    // 4 x HCCrossPassMixer (36 tensors: L15, 19, 23, 27)
    AleshaV3DeviceMixer mixers[strata::loop::alesha_v3::kNumMixers]{};

    // Per-token GPU scratch (zero per-token allocations)
    float* a_prelude = nullptr;  // [8192] prelude L11 exit
    float* s_prev    = nullptr;  // [8192] previous core pass L27 exit
    float* ns_na     = nullptr;  // [16384] concatenated [n_s || n_a]
    float* h_mid     = nullptr;  // [128] low-rank bottleneck
    float* delta     = nullptr;  // [8192] up-projected delta
};

constexpr size_t alesha_v3_align256(size_t n) noexcept {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

// Exact 256-byte-aligned VRAM footprint for all 46 active F32 tensors (48.88 MiB).
constexpr size_t alesha_v3_gpu_weight_bytes() noexcept {
    using namespace strata::loop::alesha_v3;
    const size_t f = sizeof(float);
    size_t bytes = 0;
    bytes += alesha_v3_align256(static_cast<size_t>(kRank) * kEntryInDim * f);
    bytes += alesha_v3_align256(static_cast<size_t>(kStateDim) * kRank * f);
    bytes += 4 * alesha_v3_align256(static_cast<size_t>(kStateDim) * f);
    bytes += 4 * alesha_v3_align256(static_cast<size_t>(kMaxExtraPasses) * kStateDim * f);
    const size_t one_mixer =
        3 * alesha_v3_align256(static_cast<size_t>(kStateDim) * f) +
        4 * alesha_v3_align256(static_cast<size_t>(kMaxExtraPasses) * kStateDim * f) +
        2 * alesha_v3_align256(static_cast<size_t>(kRank) * kStateDim * f);
    bytes += static_cast<size_t>(kNumMixers) * one_mixer;
    return bytes;
}

// Exact 256-byte-aligned VRAM scratch footprint for single-token decode (160.5 KiB).
constexpr size_t alesha_v3_gpu_scratch_bytes() noexcept {
    using namespace strata::loop::alesha_v3;
    const size_t f = sizeof(float);
    return alesha_v3_align256(static_cast<size_t>(kStateDim) * f) +
           alesha_v3_align256(static_cast<size_t>(kStateDim) * f) +
           alesha_v3_align256(static_cast<size_t>(kEntryInDim) * f) +
           alesha_v3_align256(static_cast<size_t>(kRank) * f) +
           alesha_v3_align256(static_cast<size_t>(kStateDim) * f);
}

constexpr size_t alesha_v3_gpu_total_bytes() noexcept {
    return alesha_v3_gpu_weight_bytes() + alesha_v3_gpu_scratch_bytes();
}

// Carves a caller-owned device buffer `base` (size >= alesha_v3_gpu_total_bytes()) and uploads all 46 active tensors.
bool alesha_v3_gpu_upload(const strata::loop::alesha_v3::AleshaV3Adapter& adapter,
                          void* device_base,
                          size_t device_bytes,
                          AleshaV3DeviceArena& arena,
                          void* stream,
                          std::string& err);

// Launches GPU-resident HCWorkspaceEntry at L12 for pass_idx >= 1 (updates d_out_R[8192] in place).
bool alesha_v3_gpu_workspace_entry(const AleshaV3DeviceArena& arena,
                                   const strata::loop::alesha_v3::AdapterSidecarConfig& cfg,
                                   const float* d_s_prev,
                                   const float* d_a_prelude,
                                   int pass_idx,
                                   int total_passes,
                                   float* d_out_R,
                                   void* stream,
                                   std::string& err);

// Launches GPU-resident HCCrossPassMixer at L15/19/23/27 for pass_idx >= 1 (updates d_out_R[8192] in place).
bool alesha_v3_gpu_cross_pass_mixer(const AleshaV3DeviceArena& arena,
                                    const strata::loop::alesha_v3::AdapterSidecarConfig& cfg,
                                    int mixer_idx,
                                    const float* d_x_R,
                                    const float* d_m_prev,
                                    int pass_idx,
                                    int total_passes,
                                    float* d_out_R,
                                    void* stream,
                                    std::string& err);

}  // namespace strata::kernels
