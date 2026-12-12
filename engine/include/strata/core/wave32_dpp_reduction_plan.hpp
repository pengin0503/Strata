#pragma once
// engine/include/strata/core/wave32_dpp_reduction_plan.hpp
//
// Pack 21 Lane 5 (Track B1: RDNA 3 Specialized Import #3):
// Wave32 Hardware DPP Zero-LDS Butterfly Reduction & Fused Online Softmax / RMSNorm Planner
// with Host-Verifiable Exact 32-Lane Tree Simulator & Dual-Vendor (gfx1101 / sm_86) Dispatch.
//
// Cherry-picked techniques:
//   - llama.cpp HIP Wave32: 4-step row_shr:1/2/4/8 DPP + cross-half exchange + readlane
//     zero-LDS intra-wave reductions for RMSNorm and Softmax.
//   - rocPrim (AMD ROCm): Wave32 DPP16 control words (0x111, 0x112, 0x114, 0x118, 0x142)
//     with permlanex16 / ds_bpermute cross-half reduction and optional inter-wave LDS
//     staging strictly gated on block_threads > 32.
//   - FlashAttention-ROCm: Fused single-pass Online Softmax (m, d) associative state
//     reduction over Wave32 DPP lanes with overflow/underflow/all-neg-inf guards.
//   - NVIDIA Ampere (RTX 3060, sm_86): Dual-vendor Warp32 __shfl_xor_sync(0xffffffff, v,
//     16/8/4/2/1) butterfly schedule descriptor for unified multi-GPU dispatch.
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic env toggle STRATA_WAVE32_DPP_REDUCE (default OFF; NEVER static-cached).
//   - Full NaN / +Inf / -Inf / empty / all-neg-inf / zero-rms / subnormal safety.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvWave32DppReduce = "STRATA_WAVE32_DPP_REDUCE";

inline constexpr std::uint32_t kDppWaveSize = 32u;
inline constexpr std::uint32_t kDppRowSize = 16u;
inline constexpr std::uint32_t kDppIntraWaveSteps = 5u;
inline constexpr std::uint32_t kDppMaxBlockThreads = 1024u;
inline constexpr std::uint32_t kDppMaxWavesPerBlock = kDppMaxBlockThreads / kDppWaveSize;

// Hardware DPP16 control words (AMD RDNA / CDNA ISA encoding).
inline constexpr std::uint16_t kDppCtrlRowShr1 = 0x111u;
inline constexpr std::uint16_t kDppCtrlRowShr2 = 0x112u;
inline constexpr std::uint16_t kDppCtrlRowShr4 = 0x114u;
inline constexpr std::uint16_t kDppCtrlRowShr8 = 0x118u;
inline constexpr std::uint16_t kDppCtrlRowBcast15 = 0x142u;
inline constexpr std::uint16_t kDppCtrlPermlaneX16 = 0x0010u;
inline constexpr std::uint16_t kDppCtrlDsBpermuteCrossHalf = 0x0011u;

// Dynamic env toggle: reads STRATA_WAVE32_DPP_REDUCE on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool wave32_dpp_reduce_enabled() noexcept {
    return env_flag_enabled(kEnvWave32DppReduce);
}

enum class DppTargetArch : std::uint8_t {
    Gfx1101Rdna3Wave32 = 0,   // AMD RX 7800 XT (RDNA 3, Wave32, hardware DPP16 + permlanex16)
    Sm86AmpereWarp32 = 1,     // NVIDIA RTX 3060 (Ampere, Warp32, __shfl_xor_sync)
    GenericScalarFallback = 2 // Portable host fallback
};

enum class DppReduceOp : std::uint8_t {
    Sum = 0,
    Max = 1,
    OnlineSoftmax = 2,
    RmsNorm = 3
};

enum class DppCrossHalfMode : std::uint8_t {
    PermlaneX16 = 0, // RDNA 3 native zero-LDS v_permlanex16_b32 + v_readlane_b32
    RowBcast15 = 1,  // DPP16 row_bcast:15 (0x142) + v_readlane_b32
    DsBpermute = 2   // ds_bpermute_b32 (uses LDS crossbar, 0 bytes LDS allocated)
};

enum class DppStepOp : std::uint8_t {
    DppRowShr1 = 0,
    DppRowShr2 = 1,
    DppRowShr4 = 2,
    DppRowShr8 = 3,
    DppPermlaneX16 = 4,
    DppRowBcast15 = 5,
    DppDsBpermuteCrossHalf = 6,
    CudaShflXor16 = 7,
    CudaShflXor8 = 8,
    CudaShflXor4 = 9,
    CudaShflXor2 = 10,
    CudaShflXor1 = 11,
    ScalarFold = 12
};

enum class DppNumericStatus : std::uint8_t {
    Ok = 0,
    EmptyInput = 1,
    InvalidInput = 2,
    NaNDetected = 3,
    InfDetected = 4,
    AllNegInfFallback = 5,
    PosInfTieFallback = 6,
    ZeroRmsFallback = 7,
    OverflowRescaled = 8
};

struct DppReductionStep {
    std::uint8_t step_index = 0u;
    DppStepOp op = DppStepOp::DppRowShr1;
    std::uint16_t dpp_ctrl = 0u;    // DPP16 control word or CUDA XOR mask
    std::uint8_t lane_delta = 0u;   // 1, 2, 4, 8, or 16
    std::uint8_t row_mask = 0xFu;   // 4-bit active row mask
    std::uint8_t bank_mask = 0xFu;  // 4-bit active bank mask
    bool bound_ctrl_zero = true;    // Out-of-bounds lanes supply identity/zero
    bool cross_half = false;        // Crosses the 16-lane half-wave boundary
    bool uses_lds = false;          // Always false for all 5 intra-wave steps
    const char* isa_mnemonic = "";
};

struct DppReductionSchedule {
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32;
    DppReduceOp op = DppReduceOp::Sum;
    DppCrossHalfMode cross_half_mode = DppCrossHalfMode::PermlaneX16;

    std::uint32_t wave_size = kDppWaveSize;
    std::uint32_t block_threads = kDppWaveSize;
    std::uint32_t num_waves = 1u;

    std::array<DppReductionStep, kDppIntraWaveSteps> steps{};
    std::uint8_t num_steps = static_cast<std::uint8_t>(kDppIntraWaveSteps);

    bool needs_readlane_broadcast = false; // True on gfx1101 after row_shr + cross-half
    bool needs_inter_wave_lds = false;     // True ONLY when block_threads > 32
    std::uint32_t lds_elements = 0u;       // 0 for single-wave blocks
    std::uint32_t lds_bytes = 0u;          // 0 for single-wave blocks
    std::uint32_t inter_wave_barriers = 0u;// 0 for single-wave blocks; 2 for multi-wave

    bool env_enabled = false;
    bool valid = true;
    const char* dispatch_backend = "";

    bool is_zero_lds() const noexcept {
        return !needs_inter_wave_lds && lds_bytes == 0u;
    }

    bool uses_hardware_dpp() const noexcept {
        return arch == DppTargetArch::Gfx1101Rdna3Wave32 && valid;
    }

    bool uses_cuda_shfl_xor() const noexcept {
        return arch == DppTargetArch::Sm86AmpereWarp32 && valid;
    }

    static DppReductionSchedule plan(
        DppTargetArch target_arch,
        DppReduceOp reduce_op,
        std::uint32_t threads_per_block = kDppWaveSize,
        DppCrossHalfMode cross_half = DppCrossHalfMode::PermlaneX16) noexcept {
        DppReductionSchedule sched{};
        sched.arch = target_arch;
        sched.op = reduce_op;
        sched.cross_half_mode = cross_half;
        sched.wave_size = kDppWaveSize;
        sched.env_enabled = wave32_dpp_reduce_enabled();

        if (threads_per_block == 0u) {
            sched.valid = false;
            sched.block_threads = 0u;
            sched.num_waves = 0u;
            sched.num_steps = 0u;
            sched.dispatch_backend = "invalid_zero_threads";
            return sched;
        }

        const std::uint32_t clamped_threads =
            std::min(threads_per_block, kDppMaxBlockThreads);
        sched.block_threads = clamped_threads;
        sched.num_waves = (clamped_threads + kDppWaveSize - 1u) / kDppWaveSize;
        sched.needs_inter_wave_lds = (clamped_threads > kDppWaveSize);

        if (sched.needs_inter_wave_lds) {
            // OnlineSoftmax stores (m, d) pairs per wave; Sum/Max/RmsNorm store 1 float per wave.
            const std::uint32_t elems_per_wave =
                (reduce_op == DppReduceOp::OnlineSoftmax) ? 2u : 1u;
            sched.lds_elements = sched.num_waves * elems_per_wave;
            sched.lds_bytes = sched.lds_elements * static_cast<std::uint32_t>(sizeof(float));
            sched.inter_wave_barriers = 2u;
        } else {
            sched.lds_elements = 0u;
            sched.lds_bytes = 0u;
            sched.inter_wave_barriers = 0u;
        }

        if (target_arch == DppTargetArch::Gfx1101Rdna3Wave32) {
            sched.dispatch_backend = "hip_gfx1101_wave32_dpp";
            sched.needs_readlane_broadcast = true;
            sched.num_steps = static_cast<std::uint8_t>(kDppIntraWaveSteps);

            sched.steps[0] = DppReductionStep{
                0u, DppStepOp::DppRowShr1, kDppCtrlRowShr1, 1u, 0xFu, 0xFu,
                true, false, false, "v_dpp16 row_shr:1 row_mask:0xf bank_mask:0xf"};
            sched.steps[1] = DppReductionStep{
                1u, DppStepOp::DppRowShr2, kDppCtrlRowShr2, 2u, 0xFu, 0xFu,
                true, false, false, "v_dpp16 row_shr:2 row_mask:0xf bank_mask:0xf"};
            sched.steps[2] = DppReductionStep{
                2u, DppStepOp::DppRowShr4, kDppCtrlRowShr4, 4u, 0xFu, 0xFu,
                true, false, false, "v_dpp16 row_shr:4 row_mask:0xf bank_mask:0xf"};
            sched.steps[3] = DppReductionStep{
                3u, DppStepOp::DppRowShr8, kDppCtrlRowShr8, 8u, 0xFu, 0xFu,
                true, false, false, "v_dpp16 row_shr:8 row_mask:0xf bank_mask:0xf"};

            switch (cross_half) {
                case DppCrossHalfMode::PermlaneX16:
                    sched.steps[4] = DppReductionStep{
                        4u, DppStepOp::DppPermlaneX16, kDppCtrlPermlaneX16, 16u, 0xFu, 0xFu,
                        true, true, false, "v_permlanex16_b32 + v_readlane_b32(31)"};
                    break;
                case DppCrossHalfMode::RowBcast15:
                    sched.steps[4] = DppReductionStep{
                        4u, DppStepOp::DppRowBcast15, kDppCtrlRowBcast15, 16u, 0xAu, 0xFu,
                        true, true, false, "v_dpp16 row_bcast:15 + v_readlane_b32(31)"};
                    break;
                case DppCrossHalfMode::DsBpermute:
                    sched.steps[4] = DppReductionStep{
                        4u, DppStepOp::DppDsBpermuteCrossHalf, kDppCtrlDsBpermuteCrossHalf, 16u,
                        0xFu, 0xFu, true, true, false, "ds_bpermute_b32(lane^16) + v_readlane_b32(31)"};
                    break;
                default:
                    sched.cross_half_mode = DppCrossHalfMode::PermlaneX16;
                    sched.steps[4] = DppReductionStep{
                        4u, DppStepOp::DppPermlaneX16, kDppCtrlPermlaneX16, 16u, 0xFu, 0xFu,
                        true, true, false, "v_permlanex16_b32 + v_readlane_b32(31)"};
                    break;
            }
        } else if (target_arch == DppTargetArch::Sm86AmpereWarp32) {
            sched.dispatch_backend = "cuda_sm86_warp32_shfl_xor";
            sched.needs_readlane_broadcast = false; // __shfl_xor_sync leaves result in all 32 lanes
            sched.num_steps = static_cast<std::uint8_t>(kDppIntraWaveSteps);

            sched.steps[0] = DppReductionStep{
                0u, DppStepOp::CudaShflXor16, 16u, 16u, 0xFu, 0xFu,
                false, true, false, "__shfl_xor_sync(0xffffffffu, v, 16)"};
            sched.steps[1] = DppReductionStep{
                1u, DppStepOp::CudaShflXor8, 8u, 8u, 0xFu, 0xFu,
                false, false, false, "__shfl_xor_sync(0xffffffffu, v, 8)"};
            sched.steps[2] = DppReductionStep{
                2u, DppStepOp::CudaShflXor4, 4u, 4u, 0xFu, 0xFu,
                false, false, false, "__shfl_xor_sync(0xffffffffu, v, 4)"};
            sched.steps[3] = DppReductionStep{
                3u, DppStepOp::CudaShflXor2, 2u, 2u, 0xFu, 0xFu,
                false, false, false, "__shfl_xor_sync(0xffffffffu, v, 2)"};
            sched.steps[4] = DppReductionStep{
                4u, DppStepOp::CudaShflXor1, 1u, 1u, 0xFu, 0xFu,
                false, false, false, "__shfl_xor_sync(0xffffffffu, v, 1)"};
        } else {
            sched.dispatch_backend = "host_scalar_fallback";
            sched.needs_readlane_broadcast = false;
            sched.num_steps = 1u;
            sched.steps[0] = DppReductionStep{
                0u, DppStepOp::ScalarFold, 0u, 1u, 0xFu, 0xFu,
                false, false, false, "scalar_tree_fold"};
        }

        return sched;
    }
};

// Dual-vendor dispatch descriptor pairing RDNA 3 (gfx1101) and Ampere (sm_86) schedules.
struct DppDualVendorDispatch {
    DppReductionSchedule rdna3_gfx1101{};
    DppReductionSchedule ampere_sm86{};
    bool env_enabled = false;

    static DppDualVendorDispatch build(
        DppReduceOp op,
        std::uint32_t block_threads = kDppWaveSize,
        DppCrossHalfMode gfx1101_cross_half = DppCrossHalfMode::PermlaneX16) noexcept {
        DppDualVendorDispatch d{};
        d.env_enabled = wave32_dpp_reduce_enabled();
        d.rdna3_gfx1101 = DppReductionSchedule::plan(
            DppTargetArch::Gfx1101Rdna3Wave32, op, block_threads, gfx1101_cross_half);
        d.ampere_sm86 = DppReductionSchedule::plan(
            DppTargetArch::Sm86AmpereWarp32, op, block_threads, gfx1101_cross_half);
        return d;
    }

    const DppReductionSchedule& for_arch(DppTargetArch arch) const noexcept {
        return (arch == DppTargetArch::Sm86AmpereWarp32) ? ampere_sm86 : rdna3_gfx1101;
    }
};

// Fused Online Softmax per-lane associative state (Milakov-Gimelshein / FlashAttention-ROCm).
struct DppOnlineSoftmaxState {
    float m = -std::numeric_limits<float>::infinity();
    float d = 0.0f;
};

struct DppOnlineSoftmaxResult {
    DppNumericStatus status = DppNumericStatus::Ok;
    float max_logit = -std::numeric_limits<float>::infinity();
    float denom = 0.0f;
    float prob_sum = 0.0f;
    std::size_t count = 0u;
    bool used_inter_wave_lds = false;
};

struct DppRmsNormResult {
    DppNumericStatus status = DppNumericStatus::Ok;
    float mean_sq = 0.0f;
    float inv_rms = 0.0f;
    std::size_t count = 0u;
    bool used_inter_wave_lds = false;
};

namespace dpp_detail {

inline float dpp_nan_propagating_max(float a, float b) noexcept {
    if (std::isnan(a) || std::isnan(b)) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return (a > b) ? a : b;
}

inline DppOnlineSoftmaxState dpp_combine_online_softmax(
    DppOnlineSoftmaxState a, DppOnlineSoftmaxState b) noexcept {
    if (std::isnan(a.m) || std::isnan(a.d) || std::isnan(b.m) || std::isnan(b.d)) {
        return DppOnlineSoftmaxState{
            std::numeric_limits<float>::quiet_NaN(),
            std::numeric_limits<float>::quiet_NaN()};
    }
    if (a.d == 0.0f && a.m == -std::numeric_limits<float>::infinity()) {
        return b;
    }
    if (b.d == 0.0f && b.m == -std::numeric_limits<float>::infinity()) {
        return a;
    }
    const float m = (a.m > b.m) ? a.m : b.m;
    const float da = (a.d == 0.0f) ? 0.0f : ((a.m == m) ? a.d : a.d * std::exp(a.m - m));
    const float db = (b.d == 0.0f) ? 0.0f : ((b.m == m) ? b.d : b.d * std::exp(b.m - m));
    return DppOnlineSoftmaxState{m, da + db};
}

// Executes the exact 5-step RDNA 3 Wave32 DPP16 reduction (row_shr:1/2/4/8 + cross-half + readlane).
template <typename T, typename CombineFn>
inline T simulate_gfx1101_wave32_dpp(
    std::array<T, kDppWaveSize> lanes,
    T identity,
    CombineFn combine,
    DppCrossHalfMode mode) noexcept {
    // Steps 0..3: Intra-row DPP16 row_shr:1, 2, 4, 8 (zero LDS, independent 16-lane rows).
    constexpr std::array<std::uint32_t, 4> kDeltas = {1u, 2u, 4u, 8u};
    for (std::uint32_t delta : kDeltas) {
        std::array<T, kDppWaveSize> next{};
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            const std::uint32_t row_lane = lane & (kDppRowSize - 1u);
            const T shifted = (row_lane >= delta) ? lanes[lane - delta] : identity;
            next[lane] = combine(lanes[lane], shifted);
        }
        lanes = next;
    }

    // Step 4: Cross-half 16-lane exchange (zero LDS bytes).
    std::array<T, kDppWaveSize> final_lanes{};
    if (mode == DppCrossHalfMode::RowBcast15) {
        // row_bcast:15 broadcasts lane 15 (Row 0 result) into Row 1 (lanes 16..31).
        const T row0_val = lanes[15];
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            if (lane >= kDppRowSize) {
                final_lanes[lane] = combine(lanes[lane], row0_val);
            } else {
                final_lanes[lane] = lanes[lane];
            }
        }
    } else {
        // v_permlanex16_b32 or ds_bpermute_b32(lane ^ 16): exchanges Row 0 <-> Row 1.
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            final_lanes[lane] = combine(lanes[lane], lanes[lane ^ kDppRowSize]);
        }
    }

    // v_readlane_b32(val, 31): zero-LDS scalar broadcast of lane 31 to all 32 lanes.
    return final_lanes[31];
}

// Executes the exact 5-step NVIDIA Ampere Warp32 __shfl_xor_sync(0xffffffff, v, 16/8/4/2/1).
template <typename T, typename CombineFn>
inline T simulate_sm86_warp32_shfl_xor(
    std::array<T, kDppWaveSize> lanes,
    CombineFn combine) noexcept {
    constexpr std::array<std::uint32_t, 5> kMasks = {16u, 8u, 4u, 2u, 1u};
    for (std::uint32_t mask : kMasks) {
        std::array<T, kDppWaveSize> next{};
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            next[lane] = combine(lanes[lane], lanes[lane ^ mask]);
        }
        lanes = next;
    }
    return lanes[0];
}

template <typename T, typename CombineFn>
inline T simulate_wave32_reduce(
    const std::array<T, kDppWaveSize>& lanes,
    T identity,
    CombineFn combine,
    DppTargetArch arch,
    DppCrossHalfMode mode) noexcept {
    if (arch == DppTargetArch::Sm86AmpereWarp32) {
        return simulate_sm86_warp32_shfl_xor(lanes, combine);
    }
    if (arch == DppTargetArch::GenericScalarFallback) {
        T acc = identity;
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            acc = combine(acc, lanes[lane]);
        }
        return acc;
    }
    return simulate_gfx1101_wave32_dpp(lanes, identity, combine, mode);
}

inline std::uint32_t normalize_block_threads(std::uint32_t block_threads) noexcept {
    if (block_threads == 0u) {
        return kDppWaveSize;
    }
    const std::uint32_t clamped = std::min(block_threads, kDppMaxBlockThreads);
    const std::uint32_t waves = (clamped + kDppWaveSize - 1u) / kDppWaveSize;
    return waves * kDppWaveSize;
}

}  // namespace dpp_detail

// ============================================================================
// 1. Host-Verifiable Wave32 DPP Sum Reduction
// ============================================================================

inline float wave32_dpp_reduce_sum(
    const std::array<float, kDppWaveSize>& lanes,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    return dpp_detail::simulate_wave32_reduce(
        lanes, 0.0f, [](float a, float b) noexcept { return a + b; }, arch, mode);
}

inline float wave32_dpp_reduce_sum(
    const float* data,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    if (data == nullptr || n == 0u) {
        return 0.0f;
    }

    const std::uint32_t eff_threads = dpp_detail::normalize_block_threads(block_threads);
    const std::uint32_t num_waves = eff_threads / kDppWaveSize;
    auto add_fn = [](float a, float b) noexcept { return a + b; };

    std::array<float, kDppWaveSize> wave_lds{};
    wave_lds.fill(0.0f);

    for (std::uint32_t w = 0u; w < num_waves; ++w) {
        std::array<float, kDppWaveSize> lanes{};
        lanes.fill(0.0f);
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            const std::uint32_t tid = w * kDppWaveSize + lane;
            float acc = 0.0f;
            for (std::size_t idx = tid; idx < n; idx += eff_threads) {
                acc += data[idx];
            }
            lanes[lane] = acc;
        }
        wave_lds[w] = dpp_detail::simulate_wave32_reduce(lanes, 0.0f, add_fn, arch, mode);
    }

    if (num_waves == 1u) {
        return wave_lds[0];
    }
    return dpp_detail::simulate_wave32_reduce(wave_lds, 0.0f, add_fn, arch, mode);
}

// ============================================================================
// 2. Host-Verifiable Wave32 DPP Max Reduction (NaN-propagating)
// ============================================================================

inline float wave32_dpp_reduce_max(
    const std::array<float, kDppWaveSize>& lanes,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    return dpp_detail::simulate_wave32_reduce(
        lanes,
        -std::numeric_limits<float>::infinity(),
        dpp_detail::dpp_nan_propagating_max,
        arch,
        mode);
}

inline float wave32_dpp_reduce_max(
    const float* data,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    if (data == nullptr || n == 0u) {
        return neg_inf;
    }

    const std::uint32_t eff_threads = dpp_detail::normalize_block_threads(block_threads);
    const std::uint32_t num_waves = eff_threads / kDppWaveSize;

    std::array<float, kDppWaveSize> wave_lds{};
    wave_lds.fill(neg_inf);

    for (std::uint32_t w = 0u; w < num_waves; ++w) {
        std::array<float, kDppWaveSize> lanes{};
        lanes.fill(neg_inf);
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            const std::uint32_t tid = w * kDppWaveSize + lane;
            float acc = neg_inf;
            for (std::size_t idx = tid; idx < n; idx += eff_threads) {
                acc = dpp_detail::dpp_nan_propagating_max(acc, data[idx]);
            }
            lanes[lane] = acc;
        }
        wave_lds[w] = dpp_detail::simulate_wave32_reduce(
            lanes, neg_inf, dpp_detail::dpp_nan_propagating_max, arch, mode);
    }

    if (num_waves == 1u) {
        return wave_lds[0];
    }
    return dpp_detail::simulate_wave32_reduce(
        wave_lds, neg_inf, dpp_detail::dpp_nan_propagating_max, arch, mode);
}

// ============================================================================
// 3. Host-Verifiable Fused Wave32 DPP Online Softmax (FlashAttention-ROCm)
// ============================================================================

inline DppOnlineSoftmaxResult wave32_dpp_online_softmax(
    const float* logits,
    float* probs_out,
    std::size_t n,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    DppOnlineSoftmaxResult res{};
    res.count = n;

    if (n == 0u) {
        res.status = DppNumericStatus::EmptyInput;
        return res;
    }
    if (logits == nullptr || probs_out == nullptr) {
        res.status = DppNumericStatus::InvalidInput;
        return res;
    }

    const std::uint32_t eff_threads = dpp_detail::normalize_block_threads(block_threads);
    const std::uint32_t num_waves = eff_threads / kDppWaveSize;
    res.used_inter_wave_lds = (num_waves > 1u);

    // Pre-scan for NaN and +Inf so we guarantee zero NaN leakage and exact +Inf limit semantics.
    std::size_t pos_inf_count = 0u;
    for (std::size_t i = 0u; i < n; ++i) {
        if (std::isnan(logits[i])) {
            for (std::size_t j = 0u; j < n; ++j) {
                probs_out[j] = 0.0f;
            }
            res.status = DppNumericStatus::NaNDetected;
            res.max_logit = std::numeric_limits<float>::quiet_NaN();
            res.denom = 0.0f;
            res.prob_sum = 0.0f;
            return res;
        }
        if (std::isinf(logits[i]) && logits[i] > 0.0f) {
            ++pos_inf_count;
        }
    }

    if (pos_inf_count > 0u) {
        const float tie_prob = 1.0f / static_cast<float>(pos_inf_count);
        float psum = 0.0f;
        for (std::size_t i = 0u; i < n; ++i) {
            if (std::isinf(logits[i]) && logits[i] > 0.0f) {
                probs_out[i] = tie_prob;
                psum += tie_prob;
            } else {
                probs_out[i] = 0.0f;
            }
        }
        res.status = DppNumericStatus::PosInfTieFallback;
        res.max_logit = std::numeric_limits<float>::infinity();
        res.denom = static_cast<float>(pos_inf_count);
        res.prob_sum = psum;
        return res;
    }

    // Fused single-pass Online Softmax (m, d) reduction via 5-step Wave32 DPP.
    const DppOnlineSoftmaxState identity{};
    std::array<DppOnlineSoftmaxState, kDppWaveSize> wave_lds{};
    wave_lds.fill(identity);

    for (std::uint32_t w = 0u; w < num_waves; ++w) {
        std::array<DppOnlineSoftmaxState, kDppWaveSize> lanes{};
        lanes.fill(identity);
        for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
            const std::uint32_t tid = w * kDppWaveSize + lane;
            DppOnlineSoftmaxState local = identity;
            for (std::size_t idx = tid; idx < n; idx += eff_threads) {
                const float x = logits[idx];
                if (x == -std::numeric_limits<float>::infinity()) {
                    continue;
                }
                const DppOnlineSoftmaxState elem{x, 1.0f};
                local = dpp_detail::dpp_combine_online_softmax(local, elem);
            }
            lanes[lane] = local;
        }
        wave_lds[w] = dpp_detail::simulate_wave32_reduce(
            lanes, identity, dpp_detail::dpp_combine_online_softmax, arch, mode);
    }

    const DppOnlineSoftmaxState global =
        (num_waves == 1u)
            ? wave_lds[0]
            : dpp_detail::simulate_wave32_reduce(
                  wave_lds, identity, dpp_detail::dpp_combine_online_softmax, arch, mode);

    // All -Inf guard: avoid exp(-inf - (-inf)) = NaN and division by zero.
    if (!std::isfinite(global.m) || !(global.d > 0.0f) || !std::isfinite(global.d)) {
        for (std::size_t i = 0u; i < n; ++i) {
            probs_out[i] = 0.0f;
        }
        res.status = DppNumericStatus::AllNegInfFallback;
        res.max_logit = global.m;
        res.denom = 0.0f;
        res.prob_sum = 0.0f;
        return res;
    }

    const float inv_d = 1.0f / global.d;
    float psum = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        const float x = logits[i];
        const float p = (x == -std::numeric_limits<float>::infinity())
                            ? 0.0f
                            : std::exp(x - global.m) * inv_d;
        probs_out[i] = p;
        psum += p;
    }

    res.status = DppNumericStatus::Ok;
    res.max_logit = global.m;
    res.denom = global.d;
    res.prob_sum = psum;
    return res;
}

// ============================================================================
// 4. Host-Verifiable Fused Wave32 DPP RMSNorm (llama.cpp HIP Wave32)
// ============================================================================

inline DppRmsNormResult wave32_dpp_rmsnorm(
    const float* input,
    const float* weight,
    float* output,
    std::size_t n,
    float eps = 1e-6f,
    std::uint32_t block_threads = kDppWaveSize,
    DppTargetArch arch = DppTargetArch::Gfx1101Rdna3Wave32,
    DppCrossHalfMode mode = DppCrossHalfMode::PermlaneX16) noexcept {
    DppRmsNormResult res{};
    res.count = n;

    if (n == 0u) {
        res.status = DppNumericStatus::EmptyInput;
        return res;
    }
    if (input == nullptr || output == nullptr) {
        res.status = DppNumericStatus::InvalidInput;
        return res;
    }

    const std::uint32_t eff_threads = dpp_detail::normalize_block_threads(block_threads);
    const std::uint32_t num_waves = eff_threads / kDppWaveSize;
    res.used_inter_wave_lds = (num_waves > 1u);

    // Validate inputs & weights for NaN / Inf.
    float max_abs = 0.0f;
    for (std::size_t i = 0u; i < n; ++i) {
        const float x = input[i];
        if (std::isnan(x) || (weight != nullptr && std::isnan(weight[i]))) {
            for (std::size_t j = 0u; j < n; ++j) {
                output[j] = 0.0f;
            }
            res.status = DppNumericStatus::NaNDetected;
            return res;
        }
        if (std::isinf(x) || (weight != nullptr && std::isinf(weight[i]))) {
            for (std::size_t j = 0u; j < n; ++j) {
                output[j] = 0.0f;
            }
            res.status = DppNumericStatus::InfDetected;
            return res;
        }
        const float ax = std::fabs(x);
        if (ax > max_abs) {
            max_abs = ax;
        }
    }

    const float safe_eps = (std::isfinite(eps) && eps > 0.0f) ? eps : 0.0f;
    auto add_fn = [](float a, float b) noexcept { return a + b; };

    auto compute_sum_sq = [&](float divisor) noexcept -> float {
        std::array<float, kDppWaveSize> wave_lds{};
        wave_lds.fill(0.0f);
        for (std::uint32_t w = 0u; w < num_waves; ++w) {
            std::array<float, kDppWaveSize> lanes{};
            lanes.fill(0.0f);
            for (std::uint32_t lane = 0u; lane < kDppWaveSize; ++lane) {
                const std::uint32_t tid = w * kDppWaveSize + lane;
                float acc = 0.0f;
                for (std::size_t idx = tid; idx < n; idx += eff_threads) {
                    const float xs = (divisor == 1.0f) ? input[idx] : (input[idx] / divisor);
                    acc += xs * xs;
                }
                lanes[lane] = acc;
            }
            wave_lds[w] = dpp_detail::simulate_wave32_reduce(lanes, 0.0f, add_fn, arch, mode);
        }
        if (num_waves == 1u) {
            return wave_lds[0];
        }
        return dpp_detail::simulate_wave32_reduce(wave_lds, 0.0f, add_fn, arch, mode);
    };

    const float sum_sq = compute_sum_sq(1.0f);
    const float mean_sq = sum_sq / static_cast<float>(n);
    const float denom_sq = mean_sq + safe_eps;

    // Overflow guard for large finite inputs (e.g. |x| > 1e19 where x^2 overflows FP32,
    // or near FLT_MAX where 1/max_abs would be subnormal) and mean_sq + safe_eps overflow.
    if ((!std::isfinite(sum_sq) || !std::isfinite(denom_sq)) && max_abs > 0.0f) {
        const float scaled_sum_sq = compute_sum_sq(max_abs);
        const float scaled_mean_sq = scaled_sum_sq / static_cast<float>(n);
        const float scaled_eps = (safe_eps / max_abs) / max_abs;
        const float denom = std::sqrt(scaled_mean_sq + scaled_eps);
        const float inv_rms_scaled = (denom > 0.0f && std::isfinite(denom)) ? (1.0f / denom) : 0.0f;

        for (std::size_t i = 0u; i < n; ++i) {
            const float w = (weight != nullptr) ? weight[i] : 1.0f;
            output[i] = (input[i] / max_abs) * inv_rms_scaled * w;
        }
        res.status = DppNumericStatus::OverflowRescaled;
        res.mean_sq = scaled_mean_sq;
        res.inv_rms = inv_rms_scaled / max_abs;
        return res;
    }

    // Zero-RMS guard (all zeros or subnormals underflowing to 0 with eps == 0).
    if (!(denom_sq > 0.0f) || !std::isfinite(denom_sq)) {
        for (std::size_t i = 0u; i < n; ++i) {
            output[i] = 0.0f;
        }
        res.status = DppNumericStatus::ZeroRmsFallback;
        res.mean_sq = 0.0f;
        res.inv_rms = 0.0f;
        return res;
    }

    const float inv_rms = 1.0f / std::sqrt(denom_sq);
    for (std::size_t i = 0u; i < n; ++i) {
        const float w = (weight != nullptr) ? weight[i] : 1.0f;
        output[i] = input[i] * inv_rms * w;
    }

    res.status = DppNumericStatus::Ok;
    res.mean_sq = mean_sq;
    res.inv_rms = inv_rms;
    return res;
}

}  // namespace strata::core
