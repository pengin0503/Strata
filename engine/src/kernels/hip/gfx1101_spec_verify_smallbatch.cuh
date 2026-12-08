// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
// @strata-tier: S
// @strata-lane: L4
//
// engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh
//
// Tier S (Lane 4): Universal Small-Batch K=2..4 (N=2..5) Speculative Verification
// for AMD RX 7800 XT (gfx1101, RDNA3 Wave32) on Windows 11 HIP.
//
// Components:
//   1. PR #8737 Win11 HIP guardrail validator (opt-in STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1,
//      default OFF; hard-forbids STRATA_MTP_COND_GRAPH, STRATA_MTP_DUAL_STREAM,
//      STRATA_MTP_FAST_PROB_SAMPLE, STRATA_VERIFY_ASYNC_LAUNCH!=0; enforces
//      STRATA_SPEC_PROB_GATE=top when tau > 0).
//   2. Model-agnostic Wave32 fused small-batch (N=2..5) quantized weight-reuse GEMV/verify
//      kernel with LDS activation caching (16x activation traffic reduction, 2 rows/wave,
//      native v_dot4_i32_i8 via __builtin_amdgcn_sudot4, 5-op zero-LDS DPP sum):
//        - Q4_K (GGUF 12)      : Gemma 4/5 MTP, DeepSeek DSpark
//        - Q8_0 (GGUF 8)       : Gemma 4/5 MTP, DeepSeek DSpark, Q8_0 lm_head
//        - S8_K_PACKED         : Qwen4-35B-A3B Q4Lite repacked S8_K
//        - S4_K_STRATA         : Qwen4-35B-A3B Q4Lite S4_K (134 B superblocks, screen/head)
//   3. Model-agnostic Wave32 exact rejection sampler (Delta-KLD = 0.0):
//        - Greedy mode (temp <= 0): fused float4 argmax + prefix accept + bonus select
//          + refresh IDs in a single launch (lowest-index tie-breaking).
//        - Stochastic mode (temp > 0): exact FP64 softmax / top-K / min-P / top-P
//          rejection sampling (point-mass or general draft q_j) + exact FP64 residual/bonus
//          CDF draw in a single stream (zero full-vocab D2H logits copy).
//        - Top-1 confidence gate (STRATA_SPEC_PROB_GATE=top) for tau > 0.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::kernels::hip_gfx1101_verify {

// ============================================================================
// 1. PR #8737 Win11 HIP Guardrails & Opt-In Gate (default OFF)
// ============================================================================

inline bool env_eq(const char* name, const char* expect) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && std::strcmp(v, expect) == 0;
}

inline bool env_is_one(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline bool env_is_nonzero(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

struct GuardrailStatus {
    bool enabled = false;
    bool wave32_ok = false;
    bool gfx1101_ok = false;
    bool guardrails_ok = false;
    const char* reason = "opt-in disabled";
};

/// Validates opt-in flag `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` (default OFF) and
/// enforces all PR #8737 Win11 HIP invariants. Pass `tau > 0.0f` when cumulative
/// probability gating is active so `STRATA_SPEC_PROB_GATE=top` is verified.
inline GuardrailStatus check_guardrails(float tau = 0.0f) noexcept {
    GuardrailStatus st{};
    const char* opt = std::getenv("STRATA_HIP_GFX1101_SPEC_VERIFY_SB");
    const bool force_w32 = (opt != nullptr && std::strcmp(opt, "force") == 0);
    if (!force_w32 && !(opt != nullptr && opt[0] == '1' && opt[1] == '\0')) {
        st.reason = "STRATA_HIP_GFX1101_SPEC_VERIFY_SB is OFF (default)";
        return st;
    }

    // PR #8737 hard prohibitions on Win11 HIP:
    if (env_is_nonzero("STRATA_MTP_COND_GRAPH")) {
        st.reason = "blocked: STRATA_MTP_COND_GRAPH forbidden on Win11 HIP (PR #8737)";
        return st;
    }
    if (env_is_nonzero("STRATA_MTP_DUAL_STREAM")) {
        st.reason = "blocked: STRATA_MTP_DUAL_STREAM forbidden on Win11 HIP (PR #8737)";
        return st;
    }
    if (env_is_nonzero("STRATA_MTP_FAST_PROB_SAMPLE")) {
        st.reason = "blocked: STRATA_MTP_FAST_PROB_SAMPLE CUDA-only path forbidden (PR #8737)";
        return st;
    }
    if (env_is_nonzero("STRATA_VERIFY_ASYNC_LAUNCH")) {
        st.reason = "blocked: STRATA_VERIFY_ASYNC_LAUNCH must be 0 on Win11 HIP (PR #8737)";
        return st;
    }
    if (tau > 0.0f) {
        const char* gate = std::getenv("STRATA_SPEC_PROB_GATE");
        if (gate != nullptr && gate[0] != '\0' && std::strcmp(gate, "top") != 0) {
            st.reason = "blocked: STRATA_SPEC_PROB_GATE must be 'top' when tau > 0 (PR #8737)";
            return st;
        }
    }
    st.guardrails_ok = true;

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess || hipGetDeviceProperties(&prop, dev) != hipSuccess) {
        st.reason = "hipGetDeviceProperties failed";
        return st;
    }
    st.wave32_ok = (prop.warpSize == 32);
    st.gfx1101_ok = (std::strncmp(prop.gcnArchName, "gfx1101", 7) == 0);
    if (!st.wave32_ok) {
        st.reason = "device is not Wave32";
        return st;
    }
    if (!st.gfx1101_ok && !force_w32) {
        st.reason = "device is not gfx1101 (set STRATA_HIP_GFX1101_SPEC_VERIFY_SB=force to override on Wave32)";
        return st;
    }
    st.enabled = true;
    st.reason = "enabled";
#else
    st.reason = "not compiled with HIP";
#endif
    return st;
}

inline bool smallbatch_verify_enabled(float tau = 0.0f) noexcept {
    static const GuardrailStatus cached_no_tau = check_guardrails(0.0f);
    if (tau <= 0.0f) return cached_no_tau.enabled;
    return check_guardrails(tau).enabled;
}

// ============================================================================
// 2. Shared Data Types (GGUF & Q4Lite Binary Layouts)
// ============================================================================

enum class VerifyQuantType : int {
    Q8_0        = 8,    // GGUF Q8_0 (34 B / 32 weights)
    Q4_K        = 12,   // GGUF Q4_K (144 B / 256 weights)
    S8_K_PACKED = 108,  // Q4Lite repacked S8_K: int8_t q[rows][K] + float ep[rows][K/64]
    S4_K_STRATA = 104,  // Q4Lite S4_K file form (134 B / 256 weights: fp16 D, u8 u[4], 128 B nibbles)
};

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// Self-contained binary-compatible block structs (guarded to avoid redefinition if
// strata-quant-common.h is already included in the same translation unit).
struct alignas(4) VerifyBlockQ8_1 {
    __half2 ds;      // .x = d, .y = s = d * sum(qs)
    int8_t  qs[32];
};
static_assert(sizeof(VerifyBlockQ8_1) == 36, "VerifyBlockQ8_1 must match GGUF block_q8_1 (36 B)");

struct VerifyBlockQ8_0 {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(VerifyBlockQ8_0) == 34, "VerifyBlockQ8_0 must match GGUF block_q8_0 (34 B)");

struct VerifyBlockQ4_K {
    __half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
static_assert(sizeof(VerifyBlockQ4_K) == 144, "VerifyBlockQ4_K must match GGUF block_q4_K (144 B)");

// Compact 64-byte device-to-host verify result (replaces multi-MB logits D2H copy).
struct alignas(64) SpecVerifyResult {
    int32_t keep;             // Accepted tokens + 1 bonus/corrected token in [1..N]
    int32_t next_tok;         // Newly sampled / argmax token at position keep - 1
    int32_t accepted_mask;    // Bit j = 1 iff draft j (0..K-1) was accepted
    int32_t n_valid;          // Window size N = K + 1 (2..5)
    int32_t argmax_ids[5];    // Per-row argmax (greedy mode) or sampled token ids
    int32_t refresh_ids[5];   // Ready-to-feed drafter refresh token ids (win[i+1] or next_tok)
    float   top1_conf[4];     // Optional top-1 softmax probability for STRATA_SPEC_PROB_GATE=top
};

struct SpecSampleParams {
    float    temperature = 0.0f;  // <= 0 => exact greedy
    float    top_p       = 1.0f;  // (0, 1]
    float    min_p       = 0.0f;  // [0, 1)
    int32_t  top_k       = 0;     // <= 0 => full vocab; > 0 => capped at kMaxTopK (64)
    uint64_t seed        = 0;
    uint64_t round_idx   = 0;
};

static constexpr int kMaxSmallBatchN = 5;   // K=1..4 => N = K+1 in 2..5
static constexpr int kMaxTopK        = 64;  // Matches q4_mtp.cu SpecSampling::top_k cap

// ============================================================================
// 3. gfx1101 Wave32 Device Primitives (Zero-LDS DPP + Native sudot4)
// ============================================================================

namespace detail {

__device__ __forceinline__ int w32_dp4a(int a, int b, int c) {
#if (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)) && \
    __has_builtin(__builtin_amdgcn_sudot4)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__)) && \
      __has_builtin(__builtin_amdgcn_sdot4)
    return __builtin_amdgcn_sdot4(a, b, c, false);
#else
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
    uint32_t sum = static_cast<uint32_t>(c);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int sa = static_cast<int8_t>((ua >> (i * 8)) & 0xFFu);
        const int sb = static_cast<int8_t>((ub >> (i * 8)) & 0xFFu);
        sum += static_cast<uint32_t>(sa * sb);
    }
    return static_cast<int>(sum);
#endif
}

__device__ __forceinline__ void gfx11_lds_barrier() {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0)
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float w32_sum_f32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
#endif
}

__device__ __forceinline__ float w32_max_f32(float v) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || defined(__gfx1034__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__)
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false)));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
#endif
}

// Exact FP64 Wave32 reduction via lo/hi 32-bit shuffles (portable across all ROCm LLVM versions).
__device__ __forceinline__ double w32_sum_f64(double v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const int lo = __shfl_xor(__double2loint(v), o, 32);
        const int hi = __shfl_xor(__double2hiint(v), o, 32);
        v += __hiloint2double(hi, lo);
    }
    return v;
}

__device__ __forceinline__ void w32_argmax_reduce(float& val, int32_t& idx) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float   ov = __shfl_xor(val, o, 32);
        const int32_t oi = __shfl_xor(idx, o, 32);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

__device__ __forceinline__ int ld_u16_pair_as_i32(const void* ptr, int i32) {
    const uint16_t* p = static_cast<const uint16_t*>(ptr);
    return static_cast<int>(static_cast<uint32_t>(p[2 * i32]) |
                            (static_cast<uint32_t>(p[2 * i32 + 1]) << 16));
}

__device__ __forceinline__ void q4k_scale_min(const uint8_t* scales8, int bq8_offset, uint16_t aux[2]) {
    const auto* scales = reinterpret_cast<const uint16_t*>(scales8);
    const int j  = bq8_offset >> 1;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm + 0];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
    aux[0] = static_cast<uint16_t>(((s0 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
    aux[1] = static_cast<uint16_t>(((s2 & 0x3f3fu) & ~hi) |
                                   ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
}

// Deterministic SplitMix64 uniform [0, 1) draw for reproducible Delta-KLD=0 rejection sampling.
__device__ __forceinline__ double uniform_u01(uint64_t seed, uint64_t round_idx, uint64_t stream_id) {
    uint64_t z = seed ^ (round_idx * 0x9E3779B97F4A7C15ull) ^ (stream_id * 0xBF58476D1CE4E5B9ull);
    z += 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    // Top 53 bits -> exact IEEE-754 double in [0, 1)
    return static_cast<double>(z >> 11) * (1.0 / 9007199254740992.0);
}

// ============================================================================
// 4. Fused Small-Batch Q8_1 Activation Quantizer (N=2..5 in 1 launch)
// ============================================================================

__global__ void __launch_bounds__(256)
quantize_q8_1_smallbatch_kernel(const float* __restrict__ X, VerifyBlockQ8_1* __restrict__ Y,
                                int n_in, int n_tok) {
    const int blk_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    const int tok     = static_cast<int>(blockIdx.y);
    const int nb      = n_in >> 5;
    if (tok >= n_tok || blk_idx >= nb) return;

    const int lane = threadIdx.x & 31;
    const float x = X[static_cast<std::size_t>(tok) * n_in + blk_idx * 32 + lane];
    const float amax = w32_max_f32(fabsf(x));
    const float sum  = w32_sum_f32(x);
    const float d    = amax * (1.0f / 127.0f);

    VerifyBlockQ8_1* dst = Y + static_cast<std::size_t>(tok) * nb + blk_idx;
    if (lane == 0) {
        constexpr float kHMax = 65504.0f;
        const float df = fabsf(d)   > kHMax ? copysignf(kHMax, d)   : d;
        const float sf = fabsf(sum) > kHMax ? copysignf(kHMax, sum) : sum;
        dst->ds = __halves2half2(__float2half(df), __float2half(sf));
    }
    int8_t q = 0;
    if (amax > 0.0f) {
        const float qf = rintf(x / d);
        q = static_cast<int8_t>(qf > 127.0f ? 127.0f : (qf < -127.0f ? -127.0f : qf));
    }
    dst->qs[lane] = q;
}

// ============================================================================
// 5. Wave32 Fused K=2..4 Quantized Weight-Reuse Verify Kernel (LDS-Cached X)
//    - 256 threads/block = 8 Wave32 waves, 2 output rows/wave = 16 rows/block
//    - Tiles K in 512-element chunks (16 q8_1 blocks/token staged in LDS once
//      and reused across all 16 output rows -> 16x reduction in X L2/VRAM reads)
//    - Decodes each weight block once into VGPRs and dots across all N_TOK tokens
// ============================================================================

template <int N_TOK>
__global__ void __launch_bounds__(256)
verify_mmvq_q4k_w32_kernel(const uint8_t* __restrict__ W, std::size_t row_bytes,
                           const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                           int n_in, int n_out, float global_scale) {
    // 16 q8_1 blocks = 512 elements per tile; N_TOK <= 5 => <= 2880 B LDS
    __shared__ VerifyBlockQ8_1 sx[N_TOK][16];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;  // 256-weight superblocks
    const int xb   = n_in >> 5;  // 32-weight q8_1 blocks

    const uint8_t* wr0 = r0_ok ? (W + static_cast<std::size_t>(row0) * row_bytes) : W;
    const uint8_t* wr1 = r1_ok ? (wr0 + row_bytes) : wr0;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    // Each Wave32 covers 2 superblocks (512 elements) per tile:
    // lanes 0..15 -> sb_local = 0 (iqs = 2*lane), lanes 16..31 -> sb_local = 1 (iqs = 2*(lane-16))
    const int sb_local = lane >> 4;
    const int iqs      = (lane & 15) * 2;
    const int bq8_off  = 2 * ((iqs >> 1) >> 2);
    const int q8_sub   = (iqs >> 1) & 3;

    for (int sb0 = 0; sb0 < n_sb; sb0 += 2) {
        const int sb_rem = (sb0 + 2 <= n_sb) ? 2 : 1;
        const int n_q8   = sb_rem * 8;
        // Cooperative LDS load of N_TOK x n_q8 VerifyBlockQ8_1 (9 int32s per block)
        const int total_i32 = N_TOK * n_q8 * 9;
        auto* sx_i32 = reinterpret_cast<int*>(sx);
        for (int idx = tid; idx < total_i32; idx += 256) {
            const int blk_flat = idx / 9;
            const int w_off    = idx - blk_flat * 9;
            const int t        = blk_flat / n_q8;
            const int b        = blk_flat - t * n_q8;
            const auto* src_i32 = reinterpret_cast<const int*>(
                X + static_cast<std::size_t>(t) * xb + sb0 * 8 + b);
            sx_i32[(t * 16 + b) * 9 + w_off] = src_i32[w_off];
        }
        gfx11_lds_barrier();

        const int sb = sb0 + sb_local;
        if (sb < n_sb) {
            auto run_row = [&](const uint8_t* wr, float (&acc)[N_TOK]) {
                const auto* blk = reinterpret_cast<const VerifyBlockQ4_K*>(wr) + sb;
                const int* q4 = reinterpret_cast<const int*>(blk->qs + 16 * bq8_off + 4 * q8_sub);
                const int raw0 = q4[0], raw1 = q4[4];
                uint16_t aux[2];
                q4k_scale_min(blk->scales, bq8_off, aux);
                const int v0_0 = (raw0 >> 0) & 0x0F0F0F0F;
                const int v1_0 = (raw1 >> 0) & 0x0F0F0F0F;
                const int v0_1 = (raw0 >> 4) & 0x0F0F0F0F;
                const int v1_1 = (raw1 >> 4) & 0x0F0F0F0F;
                const float2 dm = __half22float2(blk->dm);
                const int sc0 = static_cast<int>(aux[0] & 0xFFu);
                const int sc1 = static_cast<int>(aux[0] >> 8);
                const int m0  = static_cast<int>(aux[1] & 0xFFu);
                const int m1  = static_cast<int>(aux[1] >> 8);

                const int base_b = sb_local * 8 + bq8_off;
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    const VerifyBlockQ8_1* b0 = &sx[t][base_b + 0];
                    const VerifyBlockQ8_1* b1 = &sx[t][base_b + 1];
                    const int* q8_0 = reinterpret_cast<const int*>(b0->qs) + q8_sub;
                    const int* q8_1 = reinterpret_cast<const int*>(b1->qs) + q8_sub;
                    const int u0_0 = q8_0[0], u1_0 = q8_0[4];
                    const int u0_1 = q8_1[0], u1_1 = q8_1[4];

                    const int d1_0 = w32_dp4a(v1_0, u1_0, w32_dp4a(v0_0, u0_0, 0));
                    const int d2_0 = w32_dp4a(0x01010101, u1_0, w32_dp4a(0x01010101, u0_0, 0));
                    const int d1_1 = w32_dp4a(v1_1, u1_1, w32_dp4a(v0_1, u0_1, 0));
                    const int d2_1 = w32_dp4a(0x01010101, u1_1, w32_dp4a(0x01010101, u0_1, 0));

                    const float d8_0 = __low2float(b0->ds);
                    const float d8_1 = __low2float(b1->ds);
                    const float sumf_d = d8_0 * static_cast<float>(d1_0 * sc0) +
                                         d8_1 * static_cast<float>(d1_1 * sc1);
                    const float sumf_m = d8_0 * static_cast<float>(d2_0 * m0) +
                                         d8_1 * static_cast<float>(d2_1 * m1);
                    acc[t] += dm.x * sumf_d - dm.y * sumf_m;
                }
            };
            if (r0_ok) run_row(wr0, acc0);
            if (r1_ok) run_row(wr1, acc1);
        }
        gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        const float y0 = w32_sum_f32(acc0[t]) * global_scale;
        const float y1 = w32_sum_f32(acc1[t]) * global_scale;
        if (lane == 0) {
            if (r0_ok) Y[static_cast<std::size_t>(t) * n_out + row0]     = y0;
            if (r1_ok) Y[static_cast<std::size_t>(t) * n_out + row0 + 1] = y1;
        }
    }
}

template <int N_TOK>
__global__ void __launch_bounds__(256)
verify_mmvq_q80_w32_kernel(const uint8_t* __restrict__ W, std::size_t row_bytes,
                           const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                           int n_in, int n_out, float global_scale) {
    // 8 q8_1 blocks = 256 elements per tile (4 items/block x 8 blocks = 32 lanes)
    __shared__ VerifyBlockQ8_1 sx[N_TOK][8];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int xb = n_in >> 5;
    const uint8_t* wr0 = r0_ok ? (W + static_cast<std::size_t>(row0) * row_bytes) : W;
    const uint8_t* wr1 = r1_ok ? (wr0 + row_bytes) : wr0;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    const int b_local = lane >> 2;      // 0..7
    const int iqs     = (lane & 3) * 2; // 0, 2, 4, 6 (8 int8 weights per lane)

    for (int b0 = 0; b0 < xb; b0 += 8) {
        const int n_q8 = (b0 + 8 <= xb) ? 8 : (xb - b0);
        const int total_i32 = N_TOK * n_q8 * 9;
        auto* sx_i32 = reinterpret_cast<int*>(sx);
        for (int idx = tid; idx < total_i32; idx += 256) {
            const int blk_flat = idx / 9;
            const int w_off    = idx - blk_flat * 9;
            const int t        = blk_flat / n_q8;
            const int b        = blk_flat - t * n_q8;
            const auto* src_i32 = reinterpret_cast<const int*>(
                X + static_cast<std::size_t>(t) * xb + b0 + b);
            sx_i32[(t * 8 + b) * 9 + w_off] = src_i32[w_off];
        }
        gfx11_lds_barrier();

        const int kb = b0 + b_local;
        if (kb < xb) {
            auto run_row = [&](const uint8_t* wr, float (&acc)[N_TOK]) {
                const auto* blk = reinterpret_cast<const VerifyBlockQ8_0*>(wr) + kb;
                const int w0 = ld_u16_pair_as_i32(blk->qs, iqs + 0);
                const int w1 = ld_u16_pair_as_i32(blk->qs, iqs + 1);
                const float dw = __half2float(blk->d);
#pragma unroll
                for (int t = 0; t < N_TOK; ++t) {
                    const VerifyBlockQ8_1* bx = &sx[t][b_local];
                    const int* q8 = reinterpret_cast<const int*>(bx->qs);
                    int sumi = w32_dp4a(w0, q8[iqs + 0], 0);
                    sumi     = w32_dp4a(w1, q8[iqs + 1], sumi);
                    acc[t]  += dw * __low2float(bx->ds) * static_cast<float>(sumi);
                }
            };
            if (r0_ok) run_row(wr0, acc0);
            if (r1_ok) run_row(wr1, acc1);
        }
        gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        const float y0 = w32_sum_f32(acc0[t]) * global_scale;
        const float y1 = w32_sum_f32(acc1[t]) * global_scale;
        if (lane == 0) {
            if (r0_ok) Y[static_cast<std::size_t>(t) * n_out + row0]     = y0;
            if (r1_ok) Y[static_cast<std::size_t>(t) * n_out + row0 + 1] = y1;
        }
    }
}

// Q4Lite S8_K_PACKED (int8_t q[rows][K], float ep[rows][K/64]) with LDS q8_1 reuse + sudot4
template <int N_TOK>
__global__ void __launch_bounds__(256)
verify_mmvq_s8k_packed_w32_kernel(const int8_t* __restrict__ q, const float* __restrict__ ep,
                                  const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                                  int n_in, int n_out, int out_stride) {
    __shared__ VerifyBlockQ8_1 sx[N_TOK][8];  // 256 elements (1 superblock) per tile

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;
    const int xb   = n_in >> 5;
    const int g    = lane >> 3;        // group 0..3 (64 weights each)
    const int q8_b = lane >> 2;        // 0..7 (32-weight q8_1 block)
    const int sub  = (lane & 3) * 2;   // 0, 2, 4, 6 -> 8 int8 weights per lane

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int total_i32 = N_TOK * 8 * 9;
        auto* sx_i32 = reinterpret_cast<int*>(sx);
        for (int idx = tid; idx < total_i32; idx += 256) {
            const int blk_flat = idx / 9;
            const int w_off    = idx - blk_flat * 9;
            const int t        = blk_flat >> 3;
            const int b        = blk_flat & 7;
            const auto* src_i32 = reinterpret_cast<const int*>(
                X + static_cast<std::size_t>(t) * xb + sb * 8 + b);
            sx_i32[idx] = src_i32[w_off];
        }
        gfx11_lds_barrier();

        auto run_row = [&](int r, float (&acc)[N_TOK]) {
            const float eff = ep[static_cast<std::size_t>(r) * (n_in >> 6) + sb * 4 + g];
            const int* wp   = reinterpret_cast<const int*>(
                q + static_cast<std::size_t>(r) * n_in + sb * 256 + q8_b * 32) + sub;
            const int w0 = wp[0], w1 = wp[1];
#pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const VerifyBlockQ8_1* bx = &sx[t][q8_b];
                const int* xq = reinterpret_cast<const int*>(bx->qs) + sub;
                int sumi = w32_dp4a(w0, xq[0], 0);
                sumi     = w32_dp4a(w1, xq[1], sumi);
                acc[t]  += eff * __low2float(bx->ds) * static_cast<float>(sumi);
            }
        };
        if (r0_ok) run_row(row0, acc0);
        if (r1_ok) run_row(row0 + 1, acc1);
        gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        const float y0 = w32_sum_f32(acc0[t]);
        const float y1 = w32_sum_f32(acc1[t]);
        if (lane == 0) {
            if (r0_ok) Y[static_cast<std::size_t>(t) * out_stride + row0]     = y0;
            if (r1_ok) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1;
        }
    }
}

// Q4Lite S4_K_STRATA (134 B/256 weights: fp16 D, u8 u[4], 128 B nibbles, q = bits - 7.5)
// Uses exact integer identity: (bits - 7.5) = 0.5 * (2*bits - 15) in int8 -> native sudot4!
template <int N_TOK>
__global__ void __launch_bounds__(256)
verify_mmvq_s4k_strata_w32_kernel(const uint8_t* __restrict__ W,
                                  const VerifyBlockQ8_1* __restrict__ X, float* __restrict__ Y,
                                  int n_in, int n_out, int out_stride) {
    __shared__ VerifyBlockQ8_1 sx[N_TOK][8];  // 256 weights per superblock tile

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + wave) * 2;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row0 + 1 < n_out);

    const int n_sb = n_in >> 8;
    const int xb   = n_in >> 5;
    const int g    = lane >> 3;        // 0..3
    const int q8_b = lane >> 2;        // 0..7
    const int sub  = (lane & 3) * 2;   // 8 weights = 4 packed bytes per lane
    const std::size_t row_bytes = static_cast<std::size_t>(n_sb) * 134u;

    float acc0[N_TOK];
    float acc1[N_TOK];
#pragma unroll
    for (int t = 0; t < N_TOK; ++t) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (int sb = 0; sb < n_sb; ++sb) {
        const int total_i32 = N_TOK * 8 * 9;
        auto* sx_i32 = reinterpret_cast<int*>(sx);
        for (int idx = tid; idx < total_i32; idx += 256) {
            const int blk_flat = idx / 9;
            const int w_off    = idx - blk_flat * 9;
            const int t        = blk_flat >> 3;
            const int b        = blk_flat & 7;
            const auto* src_i32 = reinterpret_cast<const int*>(
                X + static_cast<std::size_t>(t) * xb + sb * 8 + b);
            sx_i32[idx] = src_i32[w_off];
        }
        gfx11_lds_barrier();

        auto run_row = [&](int r, float (&acc)[N_TOK]) {
            const uint8_t* sbp = W + static_cast<std::size_t>(r) * row_bytes + static_cast<std::size_t>(sb) * 134u;
            uint16_t d_bits;
            std::memcpy(&d_bits, sbp, 2);
            const float eff_half = 0.5f * __half2float(__ushort_as_half(d_bits)) *
                                   (static_cast<float>(sbp[2 + g]) * (1.0f / 255.0f));
            // Load 4 nibble bytes covering weights [lane*8 .. lane*8 + 7]
            const uint8_t* np = sbp + 6 + lane * 4;
            int8_t wq[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint8_t b = np[k];
                wq[2 * k + 0] = static_cast<int8_t>(static_cast<int>(b & 0x0Fu) * 2 - 15);
                wq[2 * k + 1] = static_cast<int8_t>(static_cast<int>(b >> 4)    * 2 - 15);
            }
            int w0, w1;
            std::memcpy(&w0, wq + 0, 4);
            std::memcpy(&w1, wq + 4, 4);
#pragma unroll
            for (int t = 0; t < N_TOK; ++t) {
                const VerifyBlockQ8_1* bx = &sx[t][q8_b];
                const int* xq = reinterpret_cast<const int*>(bx->qs) + sub;
                int sumi = w32_dp4a(w0, xq[0], 0);
                sumi     = w32_dp4a(w1, xq[1], sumi);
                acc[t]  += eff_half * __low2float(bx->ds) * static_cast<float>(sumi);
            }
        };
        if (r0_ok) run_row(row0, acc0);
        if (r1_ok) run_row(row0 + 1, acc1);
        gfx11_lds_barrier();
    }

#pragma unroll
    for (int t = 0; t < N_TOK; ++t) {
        const float y0 = w32_sum_f32(acc0[t]);
        const float y1 = w32_sum_f32(acc1[t]);
        if (lane == 0) {
            if (r0_ok) Y[static_cast<std::size_t>(t) * out_stride + row0]     = y0;
            if (r1_ok) Y[static_cast<std::size_t>(t) * out_stride + row0 + 1] = y1;
        }
    }
}

// ============================================================================
// 6. Wave32 Exact Rejection Sampler (Delta-KLD = 0.0, Greedy & Stochastic)
// ============================================================================

// Mode A: Fused Greedy Verify (temp <= 0) — 1 single-block launch for all N=2..5 rows.
// Bit-identical tie-breaking to q4_mtp.cu (lowest vocab id wins on equal logit).
__global__ void __launch_bounds__(512)
verify_greedy_fused_w32_kernel(const float* __restrict__ logits,
                               const int32_t* __restrict__ win_ids,
                               int N, int V, bool compute_top1_conf,
                               SpecVerifyResult* __restrict__ out) {
    __shared__ float   sh_val[16];
    __shared__ int32_t sh_idx[16];
    __shared__ double  sh_sum[16];
    __shared__ int32_t sh_am[kMaxSmallBatchN];
    __shared__ float   sh_conf[kMaxSmallBatchN];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int V4   = V >> 2;

    for (int r = 0; r < N; ++r) {
        const float* row = logits + static_cast<std::size_t>(r) * V;
        const bool aligned16 = (reinterpret_cast<uintptr_t>(row) & 15u) == 0u;
        float   best_v = -3.402823466e38f;
        int32_t best_i = 0;

        if (aligned16) {
            const float4* row4 = reinterpret_cast<const float4*>(row);
            for (int i4 = tid; i4 < V4; i4 += 512) {
                const float4 v = row4[i4];
                const int32_t base = i4 << 2;
                if (v.x > best_v || (v.x == best_v && base + 0 < best_i)) { best_v = v.x; best_i = base + 0; }
                if (v.y > best_v || (v.y == best_v && base + 1 < best_i)) { best_v = v.y; best_i = base + 1; }
                if (v.z > best_v || (v.z == best_v && base + 2 < best_i)) { best_v = v.z; best_i = base + 2; }
                if (v.w > best_v || (v.w == best_v && base + 3 < best_i)) { best_v = v.w; best_i = base + 3; }
            }
            for (int i = (V4 << 2) + tid; i < V; i += 512) {
                const float x = row[i];
                if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
            }
        } else {
            for (int i = tid; i < V; i += 512) {
                const float x = row[i];
                if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
            }
        }

        w32_argmax_reduce(best_v, best_i);
        if (lane == 0) { sh_val[warp] = best_v; sh_idx[warp] = best_i; }
        gfx11_lds_barrier();

        if (tid < 32) {
            float   v = (tid < 16) ? sh_val[tid] : -3.402823466e38f;
            int32_t i = (tid < 16) ? sh_idx[tid] : 0x7FFFFFFF;
            w32_argmax_reduce(v, i);
            if (tid == 0) { sh_val[0] = v; sh_am[r] = i; }
        }
        gfx11_lds_barrier();

        if (compute_top1_conf && r < N - 1) {
            const float mx = sh_val[0];
            double sum = 0.0;
            for (int i = tid; i < V; i += 512) {
                sum += exp(static_cast<double>(row[i]) - static_cast<double>(mx));
            }
            sum = w32_sum_f64(sum);
            if (lane == 0) sh_sum[warp] = sum;
            gfx11_lds_barrier();
            if (tid < 32) {
                double t = (tid < 16) ? sh_sum[tid] : 0.0;
                t = w32_sum_f64(t);
                if (tid == 0) sh_conf[r] = static_cast<float>(1.0 / t);
            }
            gfx11_lds_barrier();
        }
    }

    if (tid == 0) {
        int keep = 1;
        int mask = 0;
        while (keep < N && sh_am[keep - 1] == win_ids[keep]) {
            mask |= (1 << (keep - 1));
            ++keep;
        }
        out->keep          = keep;
        out->next_tok      = sh_am[keep - 1];
        out->accepted_mask = mask;
        out->n_valid       = N;
        for (int i = 0; i < kMaxSmallBatchN; ++i) {
            out->argmax_ids[i]  = (i < N) ? sh_am[i] : 0;
            out->refresh_ids[i] = (i < keep - 1) ? win_ids[i + 1]
                                : ((i == keep - 1) ? sh_am[keep - 1] : 0);
        }
        for (int i = 0; i < 4; ++i) {
            out->top1_conf[i] = (compute_top1_conf && i < N - 1) ? sh_conf[i] : 1.0f;
        }
    }
}

// Mode B: Exact Stochastic Rejection Sampler (Delta-KLD = 0.0) in 1 single-block launch.
// Supports:
//   - Point-mass greedy drafts (draft_probs == nullptr => q_j(d_j) = 1.0, exact match to q4_mtp.cu)
//   - General draft distributions (draft_probs != nullptr => q_j(v) for v in [0..V), row-major)
//   - Full-vocab exact FP64 softmax (when top_k <= 0 && top_p >= 1 && min_p <= 0)
//   - Exact top-K (<= 64) + min-P + top-P FP64 truncation (identical tie rules to q4_mtp.cu::make_dist)
__global__ void __launch_bounds__(512)
verify_stochastic_exact_w32_kernel(const float* __restrict__ target_logits,
                                   const float* __restrict__ draft_probs,  // nullptr => point-mass
                                   const int32_t* __restrict__ win_ids,
                                   int N, int V, SpecSampleParams sp,
                                   SpecVerifyResult* __restrict__ out) {
    __shared__ float   sh_max[16];
    __shared__ double  sh_sum[16];
    __shared__ int32_t sh_top_id[kMaxTopK];
    __shared__ float   sh_top_val[kMaxTopK];
    __shared__ double  sh_top_pr[kMaxTopK];
    __shared__ int32_t sh_cut;
    __shared__ int32_t sh_keep;
    __shared__ int32_t sh_next_tok;
    __shared__ int32_t sh_mask;
    __shared__ int32_t sh_done;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const double inv_t = 1.0 / static_cast<double>(sp.temperature);
    const bool use_filtered_topk = (sp.top_k > 0 || sp.top_p < 1.0f || sp.min_p > 0.0f);
    const int K_cap = (sp.top_k > 0 && sp.top_k < kMaxTopK) ? sp.top_k : kMaxTopK;

    if (tid == 0) {
        sh_keep     = 1;
        sh_next_tok = -1;
        sh_mask     = 0;
        sh_done     = 0;
    }
    gfx11_lds_barrier();

    const int K_drafts = N - 1;

    // Helper: compute exact row max in sh_max[0]
    auto reduce_row_max = [&](const float* row) {
        float mx = -3.402823466e38f;
        for (int i = tid; i < V; i += 512) mx = fmaxf(mx, row[i]);
        mx = w32_max_f32(mx);
        if (lane == 0) sh_max[warp] = mx;
        gfx11_lds_barrier();
        if (tid < 32) {
            float v = (tid < 16) ? sh_max[tid] : -3.402823466e38f;
            v = w32_max_f32(v);
            if (tid == 0) sh_max[0] = v;
        }
        gfx11_lds_barrier();
    };

    // Helper: exact top-K (<=64) extraction + min_p/top_p normalization in FP64
    // (iterative parallel argmax for K <= 64 guarantees exact tie-breaking with zero overflow)
    auto build_exact_topk_dist = [&](const float* row) {
        if (tid == 0) sh_cut = 0;
        gfx11_lds_barrier();
        const int actual_k = (K_cap < V) ? K_cap : V;
        for (int rank = 0; rank < actual_k; ++rank) {
            float   best_v = -3.402823466e38f;
            int32_t best_i = 0x7FFFFFFF;
            for (int i = tid; i < V; i += 512) {
                bool taken = false;
                for (int prev = 0; prev < rank; ++prev) {
                    if (sh_top_id[prev] == i) { taken = true; break; }
                }
                if (taken) continue;
                const float x = row[i];
                if (x > best_v || (x == best_v && i < best_i)) { best_v = x; best_i = i; }
            }
            w32_argmax_reduce(best_v, best_i);
            if (lane == 0) { sh_max[warp] = best_v; sh_sum[warp] = static_cast<double>(best_i); }
            gfx11_lds_barrier();
            if (tid < 32) {
                float   v = (tid < 16) ? sh_max[tid] : -3.402823466e38f;
                int32_t i = (tid < 16) ? static_cast<int32_t>(sh_sum[tid]) : 0x7FFFFFFF;
                w32_argmax_reduce(v, i);
                if (tid == 0) { sh_top_val[rank] = v; sh_top_id[rank] = i; }
            }
            gfx11_lds_barrier();
        }
        if (tid == 0) {
            double z = 0.0;
            const double v0 = static_cast<double>(sh_top_val[0]);
            for (int i = 0; i < actual_k; ++i) {
                sh_top_pr[i] = exp((static_cast<double>(sh_top_val[i]) - v0) * inv_t);
                z += sh_top_pr[i];
            }
            int cut = actual_k;
            if (sp.min_p > 0.0f) {
                int c2 = 1;
                while (c2 < actual_k && sh_top_pr[c2] >= static_cast<double>(sp.min_p)) ++c2;
                if (c2 < cut) cut = c2;
            }
            if (sp.top_p < 1.0f) {
                double acc = 0.0;
                for (int i = 0; i < cut; ++i) {
                    acc += sh_top_pr[i] / z;
                    if (acc >= static_cast<double>(sp.top_p)) { cut = i + 1; break; }
                }
            }
            double zc = 0.0;
            for (int i = 0; i < cut; ++i) zc += sh_top_pr[i];
            for (int i = 0; i < cut; ++i) sh_top_pr[i] /= zc;
            sh_cut = cut;
        }
        gfx11_lds_barrier();
    };

    // Helper: full-vocab exact FP64 softmax partition sum Z in sh_sum[0]
    auto reduce_full_softmax_z = [&](const float* row, double mx) {
        double s = 0.0;
        for (int i = tid; i < V; i += 512) {
            s += exp((static_cast<double>(row[i]) - mx) * inv_t);
        }
        s = w32_sum_f64(s);
        if (lane == 0) sh_sum[warp] = s;
        gfx11_lds_barrier();
        if (tid < 32) {
            double t = (tid < 16) ? sh_sum[tid] : 0.0;
            t = w32_sum_f64(t);
            if (tid == 0) sh_sum[0] = t;
        }
        gfx11_lds_barrier();
    };

    // Exact full-vocab residual/bonus draw on thread 0 (only executed ONCE per round: on first
    // rejection or on bonus row; zero extra launches, exact FP64 CDF, Delta-KLD = 0.0).
    auto draw_full_vocab_exact = [&](const float* row, double mx, double Z,
                                     const float* q_row, int32_t skip_id,
                                     double u_draw) -> int32_t {
        double res_z = 0.0;
        for (int i = 0; i < V; ++i) {
            if (i == skip_id && q_row == nullptr) continue;
            const double pv = exp((static_cast<double>(row[i]) - mx) * inv_t) / Z;
            const double qv = (q_row != nullptr) ? static_cast<double>(q_row[i]) : 0.0;
            const double diff = pv - qv;
            if (diff > 0.0) res_z += diff;
        }
        if (res_z <= 0.0) return (skip_id >= 0 && skip_id < V) ? skip_id : 0;
        double r = u_draw * res_z;
        int32_t last = 0;
        for (int i = 0; i < V; ++i) {
            if (i == skip_id && q_row == nullptr) continue;
            const double pv = exp((static_cast<double>(row[i]) - mx) * inv_t) / Z;
            const double qv = (q_row != nullptr) ? static_cast<double>(q_row[i]) : 0.0;
            const double diff = pv - qv;
            if (diff <= 0.0) continue;
            last = i;
            r -= diff;
            if (r <= 0.0) return i;
        }
        return last;
    };

    // Main rejection loop over K_drafts = N - 1 positions
    for (int j = 0; j < K_drafts; ++j) {
        if (sh_done) break;
        const float* row   = target_logits + static_cast<std::size_t>(j) * V;
        const float* q_row = draft_probs ? (draft_probs + static_cast<std::size_t>(j) * V) : nullptr;
        const int32_t d    = win_ids[1 + j];

        if (use_filtered_topk) {
            build_exact_topk_dist(row);
            if (tid == 0) {
                const int cut = sh_cut;
                double p_d = 0.0;
                for (int i = 0; i < cut; ++i) {
                    if (sh_top_id[i] == d) { p_d = sh_top_pr[i]; break; }
                }
                const double q_d = q_row ? static_cast<double>(q_row[d]) : 1.0;
                const double alpha = (q_d > 0.0) ? ((p_d < q_d) ? (p_d / q_d) : 1.0) : 0.0;
                const double u_acc = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j));
                if (u_acc < alpha) {
                    sh_mask |= (1 << j);
                    sh_keep += 1;
                } else {
                    const double u_res = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j + 1));
                    double z_res = 0.0;
                    for (int i = 0; i < cut; ++i) {
                        const int32_t vid = sh_top_id[i];
                        const double qv = q_row ? static_cast<double>(q_row[vid]) : ((vid == d) ? 1.0 : 0.0);
                        const double diff = sh_top_pr[i] - qv;
                        if (diff > 0.0) z_res += diff;
                    }
                    int32_t picked = sh_top_id[0];
                    if (z_res > 0.0) {
                        double r = u_res * z_res;
                        for (int i = 0; i < cut; ++i) {
                            const int32_t vid = sh_top_id[i];
                            const double qv = q_row ? static_cast<double>(q_row[vid]) : ((vid == d) ? 1.0 : 0.0);
                            const double diff = sh_top_pr[i] - qv;
                            if (diff <= 0.0) continue;
                            picked = vid;
                            r -= diff;
                            if (r <= 0.0) break;
                        }
                    }
                    sh_next_tok = picked;
                    sh_done     = 1;
                }
            }
            gfx11_lds_barrier();
        } else {
            reduce_row_max(row);
            const double mx = static_cast<double>(sh_max[0]);
            reduce_full_softmax_z(row, mx);
            if (tid == 0) {
                const double Z   = sh_sum[0];
                const double p_d = exp((static_cast<double>(row[d]) - mx) * inv_t) / Z;
                const double q_d = q_row ? static_cast<double>(q_row[d]) : 1.0;
                const double alpha = (q_d > 0.0) ? ((p_d < q_d) ? (p_d / q_d) : 1.0) : 0.0;
                const double u_acc = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j));
                if (u_acc < alpha) {
                    sh_mask |= (1 << j);
                    sh_keep += 1;
                } else {
                    const double u_res = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * j + 1));
                    sh_next_tok = draw_full_vocab_exact(row, mx, Z, q_row, d, u_res);
                    sh_done     = 1;
                }
            }
            gfx11_lds_barrier();
        }
    }

    // All K drafts accepted -> sample exact bonus token from row N - 1
    if (!sh_done) {
        const float* bonus_row = target_logits + static_cast<std::size_t>(K_drafts) * V;
        if (use_filtered_topk) {
            build_exact_topk_dist(bonus_row);
            if (tid == 0) {
                const int cut = sh_cut;
                const double u_b = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * K_drafts));
                double r = u_b;
                int32_t picked = sh_top_id[0];
                for (int i = 0; i < cut; ++i) {
                    picked = sh_top_id[i];
                    r -= sh_top_pr[i];
                    if (r <= 0.0) break;
                }
                sh_next_tok = picked;
            }
        } else {
            reduce_row_max(bonus_row);
            const double mx = static_cast<double>(sh_max[0]);
            reduce_full_softmax_z(bonus_row, mx);
            if (tid == 0) {
                const double u_b = uniform_u01(sp.seed, sp.round_idx, static_cast<uint64_t>(2 * K_drafts));
                sh_next_tok = draw_full_vocab_exact(bonus_row, mx, sh_sum[0], nullptr, -1, u_b);
            }
        }
        gfx11_lds_barrier();
    }

    if (tid == 0) {
        const int keep = sh_keep;
        out->keep          = keep;
        out->next_tok      = sh_next_tok;
        out->accepted_mask = sh_mask;
        out->n_valid       = N;
        for (int i = 0; i < kMaxSmallBatchN; ++i) {
            out->argmax_ids[i]  = (i < keep - 1) ? win_ids[i + 1]
                                : ((i == keep - 1) ? sh_next_tok : 0);
            out->refresh_ids[i] = out->argmax_ids[i];
        }
        for (int i = 0; i < 4; ++i) out->top1_conf[i] = 1.0f;
    }
}

}  // namespace detail

// ============================================================================
// 7. Public Host Launchers (Single-Stream, PR #8737 Guarded)
// ============================================================================

/// Quantize N in [2..5] FP32 activation rows to VerifyBlockQ8_1 in a single launch.
inline bool launch_quantize_q8_1_smallbatch(const float* X_f32, VerifyBlockQ8_1* X_q8_1,
                                            int n_in, int n_tok, hipStream_t stream) {
    if (!smallbatch_verify_enabled() || n_tok < 2 || n_tok > kMaxSmallBatchN || (n_in & 31) != 0) {
        return false;
    }
    const unsigned nb = static_cast<unsigned>(n_in >> 5);
    const dim3 grid((nb + 7u) / 8u, static_cast<unsigned>(n_tok));
    detail::quantize_q8_1_smallbatch_kernel<<<grid, 256, 0, stream>>>(X_f32, X_q8_1, n_in, n_tok);
    return true;
}

/// Fused Wave32 K=2..4 (N=2..5) quantized weight-reuse verify GEMV.
/// For S8_K_PACKED, pass `W_quant = int8_t* q` and `aux_scales = float* ep`.
/// For Q4_K, Q8_0, S4_K_STRATA, pass `aux_scales = nullptr`.
inline bool launch_verify_mmvq_smallbatch(VerifyQuantType qtype,
                                          const void* W_quant,
                                          const float* aux_scales,
                                          const VerifyBlockQ8_1* X_q8_1,
                                          float* Y,
                                          int n_in, int n_out, int n_tok,
                                          int out_stride, float global_scale,
                                          hipStream_t stream) {
    if (!smallbatch_verify_enabled() || n_tok < 2 || n_tok > kMaxSmallBatchN || n_out <= 0) {
        return false;
    }
    const unsigned blocks = static_cast<unsigned>((n_out + 15) / 16);  // 8 waves * 2 rows/wave

    auto dispatch = [&](auto tag) -> bool {
        constexpr int NT = decltype(tag)::value;
        switch (qtype) {
            case VerifyQuantType::Q4_K: {
                if ((n_in & 255) != 0) return false;
                const std::size_t rb = static_cast<std::size_t>(n_in >> 8) * 144u;
                detail::verify_mmvq_q4k_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), rb, X_q8_1, Y, n_in, n_out, global_scale);
                return true;
            }
            case VerifyQuantType::Q8_0: {
                if ((n_in & 31) != 0) return false;
                const std::size_t rb = static_cast<std::size_t>(n_in >> 5) * 34u;
                detail::verify_mmvq_q80_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), rb, X_q8_1, Y, n_in, n_out, global_scale);
                return true;
            }
            case VerifyQuantType::S8_K_PACKED: {
                if ((n_in & 255) != 0 || aux_scales == nullptr) return false;
                detail::verify_mmvq_s8k_packed_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const int8_t*>(W_quant), aux_scales, X_q8_1, Y, n_in, n_out, out_stride);
                return true;
            }
            case VerifyQuantType::S4_K_STRATA: {
                if ((n_in & 255) != 0) return false;
                detail::verify_mmvq_s4k_strata_w32_kernel<NT><<<blocks, 256, 0, stream>>>(
                    static_cast<const uint8_t*>(W_quant), X_q8_1, Y, n_in, n_out, out_stride);
                return true;
            }
            default:
                return false;
        }
    };

    switch (n_tok) {
        case 2: return dispatch(std::integral_constant<int, 2>{});
        case 3: return dispatch(std::integral_constant<int, 3>{});
        case 4: return dispatch(std::integral_constant<int, 4>{});
        case 5: return dispatch(std::integral_constant<int, 5>{});
        default: return false;
    }
}

/// Fused Wave32 exact rejection sampler (Delta-KLD = 0.0) for N=2..5 verify rows.
/// Single-stream, zero full-vocab logits D2H. Pass `tau > 0.0f` when probability gating is active.
inline bool launch_verify_rejection_sampler(const float* target_logits,
                                            const float* draft_probs,
                                            const int32_t* win_ids,
                                            int N, int V,
                                            const SpecSampleParams& sp,
                                            float tau,
                                            SpecVerifyResult* d_out,
                                            hipStream_t stream) {
    if (!smallbatch_verify_enabled(tau) || N < 2 || N > kMaxSmallBatchN || V <= 0 || !d_out) {
        return false;
    }
    if (sp.temperature <= 0.0f) {
        detail::verify_greedy_fused_w32_kernel<<<1, 512, 0, stream>>>(
            target_logits, win_ids, N, V, /*compute_top1_conf=*/(tau > 0.0f), d_out);
    } else {
        detail::verify_stochastic_exact_w32_kernel<<<1, 512, 0, stream>>>(
            target_logits, draft_probs, win_ids, N, V, sp, d_out);
    }
    return true;
}

#endif  // defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

}  // namespace strata::kernels::hip_gfx1101_verify
