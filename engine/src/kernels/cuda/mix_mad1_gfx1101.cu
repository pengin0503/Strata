// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/kernels/cuda/mix_mad1_gfx1101.cu
// Native RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1:
// - FWHT128 vector transform
// - v2 Zero-atomicAdd sub-run parallel mix.mad1 (u2/u3/u4/u5) GEMV
// - Batched top-K heterogeneous-bitwidth MoE (gate_up + fused SwiGLU/FWHT128 + weighted down)
// - i8 + BF16 Group128 GEMV (lm_head.weight)
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int kRunRows = 256;
constexpr int kChunkRows = 16;
constexpr int kBlockK = 128;
constexpr uint32_t kStateMask = 0xFFFu;  // L = 12

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

// RDNA 3 (gfx1101) Wave32 DPP sum reduction: replaces 4 of 5 __shfl_xor (ds_bpermute)
// stages with zero-LDS row_shl:1/2/4/8 DPP ops + 1 cross-half __shfl_xor(..., 16, 32).
// Result is exact sum in lane 0.
__device__ __forceinline__ float wave32_sum_dpp(float v) {
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x101, 0xf, 0xf, true));  // row_shl:1
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x102, 0xf, 0xf, true));  // row_shl:2
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x104, 0xf, 0xf, true));  // row_shl:4
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x108, 0xf, 0xf, true));  // row_shl:8
    v += __shfl_xor(v, 16, 32);
    return v;
}

inline bool env_mix_dpp_reduce() {
    static const bool enabled = []() {
        const char* v = std::getenv("STRATA_MIX_DPP_REDUCE");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

inline bool env_mix_moe_down_w2() {
    static const bool enabled = []() {
        const char* v = std::getenv("STRATA_MIX_MOE_DOWN_W2");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

inline bool env_mix_pf_wmma_v2() {
    static const bool enabled = []() {
        const char* v = std::getenv("STRATA_MIX_PF_WMMA_V2");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

inline bool env_mix_wmma_64x32() {
    static const bool enabled = []() {
        const char* v = std::getenv("STRATA_MIX_WMMA_64X32");
        return v && std::atoi(v) != 0;
    }();
    return enabled;
}

__device__ __forceinline__ float mad1_decode_q(uint32_t state, uint32_t mad_a, uint32_t mad_b) {
    // RDNA 3 full-rate decode (zero quarter-rate 32-bit integer multiplies!):
    // v_mad_u32_u24 + v_and_b32 + v_sad_u8(m, 0, -126) fuses the -126 bias into v_sad_u8!
    const uint32_t p = __umul24(state, mad_a) + mad_b;
    const uint32_t m = p & 0x3F3F3F3Fu;
    const int q = static_cast<int>(__builtin_amdgcn_sad_u8(m, 0u, static_cast<uint32_t>(-126)));
    return static_cast<float>(q);
}

template <int B>
__device__ __forceinline__ uint32_t load_raw_word(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    if constexpr (B == 2) {
        return static_cast<uint32_t>(blk_row_ptr[lane]);
    } else if constexpr (B == 4) {
        return static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(blk_row_ptr)[lane]);
    } else if constexpr (B == 3) {
        return (lane < 12) ? reinterpret_cast<const uint32_t*>(blk_row_ptr)[lane] : 0u;
    } else if constexpr (B == 5) {
        return (lane < 20) ? reinterpret_cast<const uint32_t*>(blk_row_ptr)[lane] : 0u;
    } else {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * (4u * B);
        const uint32_t byte_off = bit_pos >> 3;
        const uint32_t bit_shift = bit_pos & 7u;
        uint32_t word = static_cast<uint32_t>(blk_row_ptr[byte_off]) |
                        (static_cast<uint32_t>(blk_row_ptr[byte_off + 1]) << 8);
        return word >> bit_shift;
    }
}

template <int B>
__device__ __forceinline__ uint32_t unpack_4codes(uint32_t w_raw, int lane) {
    if constexpr (B == 3) {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * 12u;
        const int wi = static_cast<int>(bit_pos >> 5);
        const uint32_t sh = bit_pos & 31u;
        const uint32_t w0 = __shfl(w_raw, wi, 32);
        const uint32_t w1 = __shfl(w_raw, wi + 1, 32);
        return __builtin_amdgcn_alignbit(w1, w0, sh);
    } else if constexpr (B == 5) {
        const uint32_t bit_pos = static_cast<uint32_t>(lane) * 20u;
        const int wi = static_cast<int>(bit_pos >> 5);
        const uint32_t sh = bit_pos & 31u;
        const uint32_t w0 = __shfl(w_raw, wi, 32);
        const uint32_t w1 = __shfl(w_raw, wi + 1, 32);
        return __builtin_amdgcn_alignbit(w1, w0, sh);
    } else {
        return w_raw;
    }
}

template <int B>
__device__ __forceinline__ uint32_t load_4codes(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    return unpack_4codes<B>(load_raw_word<B>(blk_row_ptr, lane), lane);
}

__device__ __forceinline__ void fwht128_wave32_inplace(float& a0, float& a1, float& a2, float& a3, int lane) {
    {
        float t0 = a0 + a1, t1 = a0 - a1;
        float t2 = a2 + a3, t3 = a2 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
    {
        float t0 = a0 + a2, t2 = a0 - a2;
        float t1 = a1 + a3, t3 = a1 - a3;
        a0 = t0; a1 = t1; a2 = t2; a3 = t3;
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
        const float o0 = __shfl_xor(a0, mask, 32);
        const float o1 = __shfl_xor(a1, mask, 32);
        const float o2 = __shfl_xor(a2, mask, 32);
        const float o3 = __shfl_xor(a3, mask, 32);
        a0 = o0 + sgn * a0;
        a1 = o1 + sgn * a1;
        a2 = o2 + sgn * a2;
        a3 = o3 + sgn * a3;
    }
}

__global__ void __launch_bounds__(32)
fwht128_vec_kernel(const float* __restrict__ x, float* __restrict__ x_rot) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;
    const float4 v4 = reinterpret_cast<const float4*>(x + blk * kBlockK)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(x_rot + blk * kBlockK)[lane] = out4;
}

// Fused SwiGLU + FWHT128 for batched top-K MoE intermediate activations:
// Grid: (n_ff / 128, top_k), Block: 32 threads (1 Wave32).
// Input:  d_gu[slot, 0..n_ff-1] = gate, d_gu[slot, n_ff..2*n_ff-1] = up
// Output: d_h_rot[slot, 0..n_ff-1] = fwht128(silu(gate) * up)
__global__ void __launch_bounds__(32)
moe_swiglu_fwht128_kernel(const float* __restrict__ d_gu, float* __restrict__ d_h_rot, int n_ff) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;

    const float* gate_base = d_gu + static_cast<size_t>(slot) * (2 * n_ff) + blk * kBlockK;
    const float* up_base = gate_base + n_ff;
    const float4 gv = reinterpret_cast<const float4*>(gate_base)[lane];
    const float4 uv = reinterpret_cast<const float4*>(up_base)[lane];

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;

    fwht128_wave32_inplace(a0, a1, a2, a3, lane);

    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(d_h_rot + static_cast<size_t>(slot) * n_ff + blk * kBlockK)[lane] = out4;
}

__global__ void __launch_bounds__(32)
moe_swiglu_fwht128_f16_kernel(const float* __restrict__ d_gu, uint16_t* __restrict__ d_h_rot_f16, int n_ff) {
    const int blk = blockIdx.x;
    const int slot = blockIdx.y;
    const int lane = threadIdx.x;

    const float* gate_base = d_gu + static_cast<size_t>(slot) * (2 * n_ff) + blk * kBlockK;
    const float* up_base = gate_base + n_ff;
    const float4 gv = reinterpret_cast<const float4*>(gate_base)[lane];
    const float4 uv = reinterpret_cast<const float4*>(up_base)[lane];

    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;

    fwht128_wave32_inplace(a0, a1, a2, a3, lane);

    auto f2h2 = [](float x, float y) -> uint32_t {
        __half2 h = __floats2half2_rn(x, y);
        return *reinterpret_cast<const uint32_t*>(&h);
    };
    reinterpret_cast<uint2*>(d_h_rot_f16 + static_cast<size_t>(slot) * n_ff + blk * kBlockK)[lane] =
        make_uint2(f2h2(a0, a1), f2h2(a2, a3));
}

// Reusable device helper: computes CHUNK_ROWS-row chunk [chunk_base..chunk_base+CHUNK_ROWS-1] of mix.mad1 GEMV.
template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS = kChunkRows>
__device__ __forceinline__ void mix_mad1_chunk_device(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][CHUNK_ROWS],
    float& out_val,
    int tid) {
    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) row_acc[r] = 0.0f;

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        const float4 xv = reinterpret_cast<const float4*>(x_rot + blk_k * kBlockK)[lane];
        const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            const uint32_t c4 = load_4codes<B>(rp, lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const int row = chunk_base + r;
            const uint8_t* rp = codes + static_cast<size_t>(row) * row_bytes + blk_byte_off;
            const uint32_t c4 = load_4codes<B>(rp, lane);

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            float acc = mad1_decode_q(s0, mad_a, mad_b) * x0;
            acc = fmaf(mad1_decode_q(s1, mad_a, mad_b), x1, acc);
            acc = fmaf(mad1_decode_q(s2, mad_a, mad_b), x2, acc);
            acc = fmaf(mad1_decode_q(s3, mad_a, mad_b), x3, acc);

            // Deferred Wave32 reduction: multiply by group scale per-lane (uniform scalar load!)
            // and defer __shfl_xor until after the entire K-block loop (2x-4x fewer shuffles!).
            if constexpr (GROUP_BF16_SCALE) {
                const float gs = bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k]);
                row_acc[r] = fmaf(acc, gs, row_acc[r]);
            } else {
                row_acc[r] += acc;
            }
        }
    }

    // Reduce across Wave32 ONCE per output row after all K-blocks are accumulated.
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
        float acc = row_acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor(acc, off, 32);
        }
        if (lane == 0) smem[wave_id][r] = acc;
    }
    __syncthreads();

    if (tid < CHUNK_ROWS) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + tid];
        }
        out_val = sum;
    }
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES>
__device__ __forceinline__ void mix_mad1_chunk16_device(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][kChunkRows],
    float& out_val,
    int tid) {
    mix_mad1_chunk_device<B, GROUP_BF16_SCALE, NUM_WAVES, kChunkRows>(
        codes, scale_ptr, x_rot, chunk_base, K, mad_a, mad_b, smem, out_val, tid);
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS = kChunkRows>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_v2_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[NUM_WAVES][CHUNK_ROWS];
    const int chunk_base = blockIdx.x * CHUNK_ROWS;
    const int tid = threadIdx.x;
    float val = 0.0f;
    mix_mad1_chunk_device<B, GROUP_BF16_SCALE, NUM_WAVES, CHUNK_ROWS>(
        codes, scale_ptr, x_rot, chunk_base, K, mad_a, mad_b, smem, val, tid);
    if (tid < CHUNK_ROWS) y[chunk_base + tid] = val;
}

// Batched top-K heterogeneous-bitwidth gate_up kernel:
// Grid: (2*n_ff / 16, top_k), Block: 256 threads (8 Wave32s for max K-block latency hiding).
__global__ void __launch_bounds__(256)
moe_batched_gate_up_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[8][kChunkRows];
    const int chunk_base = blockIdx.x * kChunkRows;
    const int slot = blockIdx.y;
    const int tid = threadIdx.x;

    const Mix1ExpertDesc desc = table[top_ids[slot]];
    float val = 0.0f;
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk16_device<2, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 3:
            mix_mad1_chunk16_device<3, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 4:
            mix_mad1_chunk16_device<4, false, 8>(desc.codes, desc.scale, x_rot, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        default:
            break;
    }
    if (tid < kChunkRows) {
        d_gu[static_cast<size_t>(slot) * n_out + chunk_base + tid] = val;
    }
}

// Batched top-K heterogeneous-bitwidth down + weighted combine kernel:
// Grid: (n_embd / 16), Block: 128 threads (4 Wave32s for n_ff=512).
// Loops over all top_k active experts inside the workgroup -> ZERO atomicAdd, ZERO hipMemset!
__global__ void __launch_bounds__(128)
moe_batched_down_combine_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_out,
    int top_k,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[4][kChunkRows];
    const int chunk_base = blockIdx.x * kChunkRows;
    const int tid = threadIdx.x;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const Mix1ExpertDesc desc = table[top_ids[slot]];
        const float* h_ptr = d_h_rot + static_cast<size_t>(slot) * n_ff;
        float val = 0.0f;
        switch (desc.bits) {
            case 2:
                mix_mad1_chunk16_device<2, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 3:
                mix_mad1_chunk16_device<3, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 4:
                mix_mad1_chunk16_device<4, false, 4>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            default:
                break;
        }
        if (tid < kChunkRows) {
            total = fmaf(top_weights[slot], val, total);
        }
        __syncthreads();
    }

    if (tid < kChunkRows) {
        d_out[chunk_base + tid] = total;
    }
}

// Wave32 HIP GEMV for MIX1 v1 i8 + BF16 Group128 scale (lm_head.weight: 248320 x 2048).
// Vectorized 4-byte int32 load per lane (128 bytes/wave = 1 full 128-col group per iteration).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_i8_bf16g_gemv_kernel(
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int row = blockIdx.x * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * K);
    const uint16_t* row_s = scale_bf16 + static_cast<size_t>(row) * nkb;

    float sum = 0.0f;
    for (int blk = 0; blk < nkb; ++blk) {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);
        const float4 xv = reinterpret_cast<const float4*>(x + blk * kBlockK)[lane];

        float acc = static_cast<float>(c0) * xv.x;
        acc = fmaf(static_cast<float>(c1), xv.y, acc);
        acc = fmaf(static_cast<float>(c2), xv.z, acc);
        acc = fmaf(static_cast<float>(c3), xv.w, acc);

        // Deferred Wave32 reduction: multiply by uniform block scale per-lane (16x fewer shuffles!)
        sum = fmaf(acc, bf16_to_f32(row_s[blk]), sum);
    }

    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

// Vectorized Wave32 BF16 GEMV: 4 rows per 128-thread block (1 Wave32 per row), 8 bf16/lane/iter (uint4).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_bf16_gemv_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    float sum = 0.0f;
    if ((K & 7) == 0) {
        const uint4* row_w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = row_w8[i];
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xa.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
        }
    } else {
        const uint2* row_w4 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            const uint2 w = row_w4[i];
            const float4 xv = x4[i];
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xv.x, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xv.y, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xv.z, sum);
            sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xv.w, sum);
        }
    }
    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

// Fused HC down (256 x 8192 BF16) + silu(t / hc) + optional inject (4 x 8192 BF16).
// Grid: (hc_rank / 4 + (w_inject ? 1 : 0)), Block: 128 (4 Wave32s, 1 Wave32 per row).
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_hc_down_inject_bf16_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    const float* __restrict__ hn,
    float* __restrict__ t_out,
    float* __restrict__ raw_out,
    int hc_rank,
    int hc,
    int HD) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int down_blocks = (hc_rank + 3) >> 2;
    const bool is_inject = (static_cast<int>(blockIdx.x) >= down_blocks);
    const int row = is_inject ? warp : (static_cast<int>(blockIdx.x) * 4 + warp);
    if (is_inject) {
        if (!w_inject || row >= hc) return;
    } else {
        if (row >= hc_rank) return;
    }

    const uint16_t* w_base = is_inject ? w_inject : w_down;
    const uint4* row_w8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * HD);
    const float4* x4 = reinterpret_cast<const float4*>(hn);
    const int k8 = HD >> 3;
    float sum = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        const uint4 w = row_w8[i];
        const float4 xa = x4[i * 2];
        const float4 xb = x4[i * 2 + 1];
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)), xa.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
    }
    if constexpr (USE_DPP) {
        sum = wave32_sum_dpp(sum);
    } else {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_xor(sum, off, 32);
        }
    }
    if (lane == 0) {
        if (is_inject) {
            raw_out[row] = sum;
        } else {
            const float v = sum / static_cast<float>(hc);
            t_out[row] = v / (1.0f + __expf(-v));
        }
    }
}

// Fused HC up (hc*D x 256 BF16) + hc_mix (mean_c sigmoid(u[c,d]) * hn[c,d]).
// Grid: (D), Block: 128 (4 Wave32s, warp c = 0..3 handles branch c for column d).
// Each lane reads 1 single uint4 (8 bf16 = 16 B) -> 32 lanes * 8 = 256 = hc_rank!
template <bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_hc_up_mix_bf16_kernel(
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ t_in,
    const float* __restrict__ hn,
    float* __restrict__ x_out,
    int hc,
    int D) {
    __shared__ float s_t[256];
    __shared__ float s_acc[4];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d = static_cast<int>(blockIdx.x);

    // Load t[0..255] into LDS once per block
    const float4* t4 = reinterpret_cast<const float4*>(t_in);
    if (tid < 64) {
        reinterpret_cast<float4*>(s_t)[tid] = t4[tid];
    }
    __syncthreads();

    if (warp < hc) {
        const size_t row = static_cast<size_t>(warp) * D + d;
        const uint4 w = reinterpret_cast<const uint4*>(w_up + row * 256u)[lane];
        const float4 xa = reinterpret_cast<const float4*>(s_t)[lane * 2];
        const float4 xb = reinterpret_cast<const float4*>(s_t)[lane * 2 + 1];
        float sum = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)) * xa.x;
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.x >> 16)), xa.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)), xa.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.y >> 16)), xa.w, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)), xb.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.z >> 16)), xb.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)), xb.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(w.w >> 16)), xb.w, sum);
        if constexpr (USE_DPP) {
            sum = wave32_sum_dpp(sum);
        } else {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                sum += __shfl_xor(sum, off, 32);
            }
        }
        if (lane == 0) {
            s_acc[warp] = (1.0f / (1.0f + __expf(-sum))) * hn[row];
        }
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) acc += s_acc[c];
        x_out[d] = acc / static_cast<float>(hc);
    }
}

__global__ void mix_swiglu_mul_kernel(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

__global__ void mix_moe_add_shared_kernel(
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    float* __restrict__ y,
    int n) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float s = 1.0f / (1.0f + __expf(-sg[0]));
    y[i] = routed[i] + s * shared[i];
}

__global__ void __launch_bounds__(256)
mix_moe_add_shared_hc_inject_kernel(
    float* __restrict__ h,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const float s = 1.0f / (1.0f + __expf(-sg[0]));
    const float4 rv = reinterpret_cast<const float4*>(routed)[d4];
    const float4 sv = reinterpret_cast<const float4*>(shared)[d4];
    const float y0 = rv.x + s * sv.x;
    const float y1 = rv.y + s * sv.y;
    const float y2 = rv.z + s * sv.z;
    const float y3 = rv.w + s * sv.w;
    float4* h4 = reinterpret_cast<float4*>(h);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-raw[c] * inv_hc));
        const size_t idx = static_cast<size_t>(c) * D4 + d4;
        float4 hv = h4[idx];
        hv.x = fmaf(y0, w, hv.x);
        hv.y = fmaf(y1, w, hv.y);
        hv.z = fmaf(y2, w, hv.z);
        hv.w = fmaf(y3, w, hv.w);
        h4[idx] = hv;
    }
}

template <int B, bool GROUP_BF16_SCALE>
void launch_v2(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    const int nkb = K / kBlockK;
    if (N <= 1024 && (N & 7) == 0) {
        const dim3 grid(static_cast<unsigned>(N / 8));
        if (nkb <= 4) {
            hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 4, 8>), grid, dim3(4 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 8, 8>), grid, dim3(8 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>(N / kChunkRows));
    if (nkb <= 4) {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 4, kChunkRows>), grid, dim3(4 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
    } else {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 8, kChunkRows>), grid, dim3(8 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
    }
}

}  // namespace

void mix_fwht128_f32(const float* d_x, float* d_x_rot, int K, void* stream) {
    const int n_blocks = K / kBlockK;
    hipLaunchKernelGGL(
        fwht128_vec_kernel,
        dim3(static_cast<unsigned>(n_blocks)),
        dim3(32),
        0,
        static_cast<hipStream_t>(stream),
        d_x, d_x_rot);
}

void mix_mad1_gemv_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (group_bf16_scale) {
        switch (bits) {
            case 2: launch_v2<2, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 3: launch_v2<3, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 4: launch_v2<4, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 5: launch_v2<5, true>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: launch_v2<2, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 3: launch_v2<3, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 4: launch_v2<4, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            case 5: launch_v2<5, false>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    }
}

void mix_mad1_moe_topk_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n_gu = 2 * n_ff;

    // 1. FWHT128(x) once for all top_k experts (skipped when d_x == nullptr, meaning d_x_rot is pre-rotated)
    if (d_x != nullptr) {
        hipLaunchKernelGGL(
            fwht128_vec_kernel,
            dim3(static_cast<unsigned>(n_embd / kBlockK)),
            dim3(32),
            0, s,
            d_x, d_x_rot);
    }

    // 2. Batched top-K gate_up (heterogeneous u2/u3/u4 in one launch, 8 Wave32s/block)
    hipLaunchKernelGGL(
        moe_batched_gate_up_kernel,
        dim3(static_cast<unsigned>(n_gu / kChunkRows), static_cast<unsigned>(top_k)),
        dim3(256),
        0, s,
        d_gate_up_table, d_top_ids, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);

    // 3. Fused SwiGLU + FWHT128 across all top_k experts
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(top_k)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);

    // 4. Batched top-K down + weighted combine (zero atomicAdd, zero hipMemset)
    hipLaunchKernelGGL(
        moe_batched_down_combine_kernel,
        dim3(static_cast<unsigned>(n_embd / kChunkRows)),
        dim3(128),
        0, s,
        d_down_table, d_top_ids, d_top_weights, d_h_rot, d_out, top_k, n_ff, mad_a, mad_b);
}

void mix_i8_bf16g_gemv_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_i8_bf16g_gemv_kernel<true>), grid, dim3(128), 0, s,
                           d_codes, d_scale_bf16, d_x, d_y, N, K);
    } else {
        hipLaunchKernelGGL((mix_i8_bf16g_gemv_kernel<false>), grid, dim3(128), 0, s,
                           d_codes, d_scale_bf16, d_x, d_y, N, K);
    }
}

void mix_bf16_gemv_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_bf16_gemv_kernel<true>), grid, dim3(128), 0, s,
                           d_w_bf16, d_x, d_y, N, K);
    } else {
        hipLaunchKernelGGL((mix_bf16_gemv_kernel<false>), grid, dim3(128), 0, s,
                           d_w_bf16, d_x, d_y, N, K);
    }
}

void mix_swiglu_mul_f32(
    const float* d_gate,
    const float* d_up,
    float* d_out,
    int n,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(mix_swiglu_mul_kernel, grid, dim3(256), 0, s, d_gate, d_up, d_out, n);
}

void mix_moe_add_shared_f32(
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    float* d_y,
    int n,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((n + 255) / 256));
    hipLaunchKernelGGL(mix_moe_add_shared_kernel, grid, dim3(256), 0, s, d_routed, d_shared, d_sg, d_y, n);
}

void mix_moe_add_shared_hc_inject_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int hc,
    int D,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256));
    hipLaunchKernelGGL(mix_moe_add_shared_hc_inject_kernel, grid, dim3(256), 0, s,
                       d_h, d_routed, d_shared, d_sg, d_raw, hc, D);
}

void mix_hc_down_inject_bf16_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int hc_rank,
    int hc,
    int D,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int down_blocks = (hc_rank + 3) >> 2;
    const int total_blocks = down_blocks + (d_w_inject ? 1 : 0);
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_hc_down_inject_bf16_kernel<true>),
                           dim3(static_cast<unsigned>(total_blocks)), dim3(128), 0, s,
                           d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
    } else {
        hipLaunchKernelGGL((mix_hc_down_inject_bf16_kernel<false>),
                           dim3(static_cast<unsigned>(total_blocks)), dim3(128), 0, s,
                           d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
    }
}

void mix_hc_up_mix_bf16_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int hc,
    int D,
    int hc_rank,
    void* stream) {
    (void)hc_rank;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (env_mix_dpp_reduce()) {
        hipLaunchKernelGGL((mix_hc_up_mix_bf16_kernel<true>),
                           dim3(static_cast<unsigned>(D)), dim3(128), 0, s,
                           d_w_up, d_t, d_hn, d_x, hc, D);
    } else {
        hipLaunchKernelGGL((mix_hc_up_mix_bf16_kernel<false>),
                           dim3(static_cast<unsigned>(D)), dim3(128), 0, s,
                           d_w_up, d_t, d_hn, d_x, hc, D);
    }
}

// ============================================================================
// Batched T-token (T = 2..4) kernels for MTP speculative verify windows
// ============================================================================
namespace {

__global__ void __launch_bounds__(32)
fwht128_batch_kernel(const float* __restrict__ x, float* __restrict__ x_rot, int K) {
    const int blk = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x;
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 v4 = reinterpret_cast<const float4*>(x + off)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(x_rot + off)[lane] = out4;
}

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS, int T, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_batch_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int N,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[NUM_WAVES][CHUNK_ROWS][T];
    const int chunk_base = static_cast<int>(blockIdx.x) * CHUNK_ROWS;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS][T];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) row_acc[r][t] = 0.0f;
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xv[t] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(t) * K + blk_k * kBlockK)[lane];
        }

        // Software-pipelined 4-deep VRAM prefetch across warmup + CHUNK_ROWS (hides global load latency)
        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
        uint16_t gs_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            const int row = chunk_base + p;
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(row) * row_bytes + blk_byte_off, lane);
            if constexpr (GROUP_BF16_SCALE) {
                gs_pipe[p] = bf16_scale[static_cast<size_t>(row) * nkb + blk_k];
            }
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            float gs = 1.0f;
            if constexpr (GROUP_BF16_SCALE) {
                gs = bf16_to_f32(gs_pipe[r & 3]);
            }
            if (r + 4 < CHUNK_ROWS) {
                const int nxt = chunk_base + r + 4;
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(nxt) * row_bytes + blk_byte_off, lane);
                if constexpr (GROUP_BF16_SCALE) {
                    gs_pipe[r & 3] = bf16_scale[static_cast<size_t>(nxt) * nkb + blk_k];
                }
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int t = 0; t < T; ++t) {
                float acc = q0 * xv[t].x;
                acc = fmaf(q1, xv[t].y, acc);
                acc = fmaf(q2, xv[t].z, acc);
                acc = fmaf(q3, xv[t].w, acc);
                if constexpr (GROUP_BF16_SCALE) {
                    row_acc[r][t] = fmaf(acc, gs, row_acc[r][t]);
                } else {
                    row_acc[r][t] += acc;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc = row_acc[r][t];
            if constexpr (USE_DPP) {
                acc = wave32_sum_dpp(acc);
            } else {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off, 32);
                }
            }
            if (lane == 0) smem[wave_id][r][t] = acc;
        }
    }
    __syncthreads();

    if (tid < CHUNK_ROWS * T) {
        const int r = tid / T;
        const int t = tid % T;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][r][t];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + r];
        }
        y[static_cast<size_t>(t) * N + chunk_base + r] = sum;
    }
}

struct Mix1GemvMultiArgs {
    const uint8_t* codes[3];
    const void* scale[3];
    float* y[3];
    int N[3];
    int blk_end[3];
};

template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES, int CHUNK_ROWS, int T, int NUM_MATS, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_multi_batch_kernel(
    Mix1GemvMultiArgs args,
    const float* __restrict__ x_rot,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[NUM_WAVES][CHUNK_ROWS][T];
    const int bidx = static_cast<int>(blockIdx.x);
    int mid = 0;
    int blk_off = 0;
    if constexpr (NUM_MATS >= 2) {
        if (bidx >= args.blk_end[0]) {
            mid = 1;
            blk_off = args.blk_end[0];
            if constexpr (NUM_MATS >= 3) {
                if (bidx >= args.blk_end[1]) {
                    mid = 2;
                    blk_off = args.blk_end[1];
                }
            }
        }
    }

    const uint8_t* __restrict__ codes = args.codes[mid];
    const void* __restrict__ scale_ptr = args.scale[mid];
    float* __restrict__ y = args.y[mid];
    const int N = args.N[mid];
    const int chunk_base = (bidx - blk_off) * CHUNK_ROWS;
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    float row_acc[CHUNK_ROWS][T];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) row_acc[r][t] = 0.0f;
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xv[t] = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(t) * K + blk_k * kBlockK)[lane];
        }

        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
        uint16_t gs_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            const int row = chunk_base + p;
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(row) * row_bytes + blk_byte_off, lane);
            if constexpr (GROUP_BF16_SCALE) {
                gs_pipe[p] = bf16_scale[static_cast<size_t>(row) * nkb + blk_k];
            }
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            float gs = 1.0f;
            if constexpr (GROUP_BF16_SCALE) {
                gs = bf16_to_f32(gs_pipe[r & 3]);
            }
            if (r + 4 < CHUNK_ROWS) {
                const int nxt = chunk_base + r + 4;
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(nxt) * row_bytes + blk_byte_off, lane);
                if constexpr (GROUP_BF16_SCALE) {
                    gs_pipe[r & 3] = bf16_scale[static_cast<size_t>(nxt) * nkb + blk_k];
                }
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int t = 0; t < T; ++t) {
                float acc = q0 * xv[t].x;
                acc = fmaf(q1, xv[t].y, acc);
                acc = fmaf(q2, xv[t].z, acc);
                acc = fmaf(q3, xv[t].w, acc);
                if constexpr (GROUP_BF16_SCALE) {
                    row_acc[r][t] = fmaf(acc, gs, row_acc[r][t]);
                } else {
                    row_acc[r][t] += acc;
                }
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            float acc = row_acc[r][t];
            if constexpr (USE_DPP) {
                acc = wave32_sum_dpp(acc);
            } else {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off, 32);
                }
            }
            if (lane == 0) smem[wave_id][r][t] = acc;
        }
    }
    __syncthreads();

    if (tid < CHUNK_ROWS * T) {
        const int r = tid / T;
        const int t = tid % T;
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][r][t];
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[chunk_base + r];
        }
        y[static_cast<size_t>(t) * N + chunk_base + r] = sum;
    }
}

template <int T, int NUM_MATS>
void launch_multi_u5_bf16_t(
    const Mix1GemvMultiArgs& args, const float* d_x_rot,
    int total_blks, int total_N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    constexpr int kBatchChunk = 8;
    const int nkb = K / kBlockK;
    const dim3 grid(static_cast<unsigned>(total_blks));
    const bool use_dpp = env_mix_dpp_reduce();
    if (nkb <= 4 || (T >= 4 && total_N >= 2048)) {
        if (use_dpp) {
            hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 4, kBatchChunk, T, NUM_MATS, true>),
                               grid, dim3(4 * 32), 0, s,
                               args, d_x_rot, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 4, kBatchChunk, T, NUM_MATS, false>),
                               grid, dim3(4 * 32), 0, s,
                               args, d_x_rot, K, mad_a, mad_b);
        }
    } else {
        if (use_dpp) {
            hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 8, kBatchChunk, T, NUM_MATS, true>),
                               grid, dim3(8 * 32), 0, s,
                               args, d_x_rot, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_multi_batch_kernel<5, true, 8, kBatchChunk, T, NUM_MATS, false>),
                               grid, dim3(8 * 32), 0, s,
                               args, d_x_rot, K, mad_a, mad_b);
        }
    }
}

template <int B, bool GROUP_BF16_SCALE, int T>
void launch_batch_t(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    constexpr int kBatchChunk = 8;
    const int nkb = K / kBlockK;
    const dim3 grid(static_cast<unsigned>(N / kBatchChunk));
    const bool use_dpp = env_mix_dpp_reduce();
    if (nkb <= 4 || (T >= 4 && N >= 2048)) {
        if (use_dpp) {
            hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 4, kBatchChunk, T, true>),
                               grid, dim3(4 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 4, kBatchChunk, T, false>),
                               grid, dim3(4 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
        }
    } else {
        if (use_dpp) {
            hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 8, kBatchChunk, T, true>),
                               grid, dim3(8 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((mix_mad1_gemv_batch_kernel<B, GROUP_BF16_SCALE, 8, kBatchChunk, T, false>),
                               grid, dim3(8 * 32), 0, s,
                               d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b);
        }
    }
}

template <int B, bool GROUP_BF16_SCALE>
void launch_batch(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int T, int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    switch (T) {
        case 2: launch_batch_t<B, GROUP_BF16_SCALE, 2>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 3: launch_batch_t<B, GROUP_BF16_SCALE, 3>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 4: launch_batch_t<B, GROUP_BF16_SCALE, 4>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        case 5: launch_batch_t<B, GROUP_BF16_SCALE, 5>(d_codes, d_scale, d_x_rot, d_y, N, K, mad_a, mad_b, s); break;
        default:
            for (int t = 0; t < T; ++t) {
                launch_v2<B, GROUP_BF16_SCALE>(
                    d_codes, d_scale,
                    d_x_rot + static_cast<size_t>(t) * K,
                    d_y + static_cast<size_t>(t) * N,
                    N, K, mad_a, mad_b, s);
            }
            break;
    }
}

__global__ void __launch_bounds__(256)
moe_batched_gate_up_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int top_k,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    __shared__ float smem[8][kChunkRows];
    const int chunk_base = static_cast<int>(blockIdx.x) * kChunkRows;
    const int flat_slot = static_cast<int>(blockIdx.y);  // 0 .. T*top_k - 1
    const int tok = flat_slot / top_k;
    const int tid = threadIdx.x;

    const Mix1ExpertDesc desc = table[top_ids[flat_slot]];
    const float* xr = x_rot + static_cast<size_t>(tok) * n_embd;
    float val = 0.0f;
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk16_device<2, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 3:
            mix_mad1_chunk16_device<3, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        case 4:
            mix_mad1_chunk16_device<4, false, 8>(desc.codes, desc.scale, xr, chunk_base, n_embd, mad_a, mad_b, smem, val, tid);
            break;
        default:
            break;
    }
    if (tid < kChunkRows) {
        d_gu[static_cast<size_t>(flat_slot) * n_out + chunk_base + tid] = val;
    }
}

__global__ void __launch_bounds__(128)
moe_batched_down_combine_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_weights,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_out,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kDownChunk = 8;
    __shared__ float smem[4][kDownChunk];
    const int chunk_base = static_cast<int>(blockIdx.x) * kDownChunk;
    const int tok = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;

    const int32_t* tids = top_ids + static_cast<size_t>(tok) * top_k;
    const float* tw = top_weights + static_cast<size_t>(tok) * top_k;
    const float* h_base = d_h_rot + static_cast<size_t>(tok) * top_k * n_ff;

    float total = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        const Mix1ExpertDesc desc = table[tids[slot]];
        const float* h_ptr = h_base + static_cast<size_t>(slot) * n_ff;
        float val = 0.0f;
        switch (desc.bits) {
            case 2:
                mix_mad1_chunk_device<2, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 3:
                mix_mad1_chunk_device<3, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            case 4:
                mix_mad1_chunk_device<4, false, 4, kDownChunk>(desc.codes, desc.scale, h_ptr, chunk_base, n_ff, mad_a, mad_b, smem, val, tid);
                break;
            default:
                break;
        }
        if (tid < kDownChunk) {
            total = fmaf(tw[slot], val, total);
        }
        __syncthreads();
    }

    if (tid < kDownChunk) {
        d_out[static_cast<size_t>(tok) * n_embd + chunk_base + tid] = total;
    }
}

template <int T, bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_i8_bf16g_gemv_batch_kernel(
    const int8_t* __restrict__ codes,
    const uint16_t* __restrict__ scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(codes + static_cast<size_t>(row) * K);
    const uint16_t* row_s = scale_bf16 + static_cast<size_t>(row) * nkb;

    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    for (int blk = 0; blk < nkb; ++blk) {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const float f0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
        const float f1 = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu));
        const float f2 = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu));
        const float f3 = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu));
        const float gs = bf16_to_f32(row_s[blk]);

#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K + blk * kBlockK)[lane];
            float acc = f0 * xv.x;
            acc = fmaf(f1, xv.y, acc);
            acc = fmaf(f2, xv.z, acc);
            acc = fmaf(f3, xv.w, acc);
            sum[t] = fmaf(acc, gs, sum[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        if constexpr (USE_DPP) {
            s_val = wave32_sum_dpp(s_val);
        } else {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_val += __shfl_xor(s_val, off, 32);
            }
        }
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row] = s_val;
        }
    }
}

template <int T, bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_bf16_gemv_batch_kernel(
    const uint16_t* __restrict__ w_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    if (row >= N) return;

    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    if ((K & 7) == 0) {
        const uint4* row_w8 = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * K);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = row_w8[i];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
                const float4 xa = x4[i * 2];
                const float4 xb = x4[i * 2 + 1];
                sum[t] = fmaf(w0, xa.x, sum[t]);
                sum[t] = fmaf(w1, xa.y, sum[t]);
                sum[t] = fmaf(w2, xa.z, sum[t]);
                sum[t] = fmaf(w3, xa.w, sum[t]);
                sum[t] = fmaf(w4, xb.x, sum[t]);
                sum[t] = fmaf(w5, xb.y, sum[t]);
                sum[t] = fmaf(w6, xb.z, sum[t]);
                sum[t] = fmaf(w7, xb.w, sum[t]);
            }
        }
    } else {
        const uint2* row_w4 = reinterpret_cast<const uint2*>(w_bf16 + static_cast<size_t>(row) * K);
        const int k4 = K >> 2;
        for (int i = lane; i < k4; i += 32) {
            const uint2 w = row_w4[i];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
                sum[t] = fmaf(w0, xv.x, sum[t]);
                sum[t] = fmaf(w1, xv.y, sum[t]);
                sum[t] = fmaf(w2, xv.z, sum[t]);
                sum[t] = fmaf(w3, xv.w, sum[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        if constexpr (USE_DPP) {
            s_val = wave32_sum_dpp(s_val);
        } else {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_val += __shfl_xor(s_val, off, 32);
            }
        }
        if (lane == 0) {
            y[static_cast<size_t>(t) * N + row] = s_val;
        }
    }
}

template <int T, bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_hc_down_inject_bf16_batch_kernel(
    const uint16_t* __restrict__ w_down,
    const uint16_t* __restrict__ w_inject,
    const float* __restrict__ hn,
    float* __restrict__ t_out,
    float* __restrict__ raw_out,
    int hc_rank,
    int hc,
    int HD) {
    // 1 row per block, 4 Wave32s split K=HD -> 260 blocks on 60 CUs (zero 65-block tail effect!)
    __shared__ float s_wave[4][T];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const bool is_inject = (bid >= hc_rank);
    const int row = is_inject ? (bid - hc_rank) : bid;
    if (is_inject) {
        if (!w_inject || row >= hc) return;
    }

    const uint16_t* w_base = is_inject ? w_inject : w_down;
    const uint4* row_w8 = reinterpret_cast<const uint4*>(w_base + static_cast<size_t>(row) * HD);
    const int k8 = HD >> 3;
    float sum[T];
#pragma unroll
    for (int t = 0; t < T; ++t) sum[t] = 0.0f;

    for (int i = tid; i < k8; i += 128) {
        const uint4 w = row_w8[i];
        const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
        const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
        const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
        const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
        const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
        const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
        const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
        const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(hn + static_cast<size_t>(t) * HD);
            const float4 xa = x4[i * 2];
            const float4 xb = x4[i * 2 + 1];
            sum[t] = fmaf(w0, xa.x, sum[t]);
            sum[t] = fmaf(w1, xa.y, sum[t]);
            sum[t] = fmaf(w2, xa.z, sum[t]);
            sum[t] = fmaf(w3, xa.w, sum[t]);
            sum[t] = fmaf(w4, xb.x, sum[t]);
            sum[t] = fmaf(w5, xb.y, sum[t]);
            sum[t] = fmaf(w6, xb.z, sum[t]);
            sum[t] = fmaf(w7, xb.w, sum[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        float s_val = sum[t];
        if constexpr (USE_DPP) {
            s_val = wave32_sum_dpp(s_val);
        } else {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s_val += __shfl_xor(s_val, off, 32);
            }
        }
        if (lane == 0) s_wave[warp][t] = s_val;
    }
    __syncthreads();
    if (tid < T) {
        const float tot = s_wave[0][tid] + s_wave[1][tid] + s_wave[2][tid] + s_wave[3][tid];
        if (is_inject) {
            raw_out[static_cast<size_t>(tid) * hc + row] = tot;
        } else {
            const float v = tot / static_cast<float>(hc);
            t_out[static_cast<size_t>(tid) * hc_rank + row] = v / (1.0f + __expf(-v));
        }
    }
}

template <int T, bool USE_DPP = false>
__global__ void __launch_bounds__(128)
mix_hc_up_mix_bf16_batch_kernel(
    const uint16_t* __restrict__ w_up,
    const float* __restrict__ t_in,
    const float* __restrict__ hn,
    float* __restrict__ x_out,
    int hc,
    int D) {
    // Process 4 consecutive d columns per block -> 4x fewer s_t LDS loads & barriers + 4-way w_up MLP!
    __shared__ float s_t[T][256];
    __shared__ float s_acc[4][T][4];  // [k][t][warp]
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = static_cast<int>(blockIdx.x) * 4;
    const int HD = hc * D;

    if (tid < 64) {
#pragma unroll
        for (int t = 0; t < T; ++t) {
            reinterpret_cast<float4*>(s_t[t])[tid] =
                reinterpret_cast<const float4*>(t_in + static_cast<size_t>(t) * 256u)[tid];
        }
    }
    __syncthreads();

    if (warp < hc) {
        const size_t row0 = static_cast<size_t>(warp) * D + d0;
        // Issue all 4 uint4 loads of w_up in parallel before ALU
        const uint4 wv[4] = {
            reinterpret_cast<const uint4*>(w_up + (row0 + 0) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 1) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 2) * 256u)[lane],
            reinterpret_cast<const uint4*>(w_up + (row0 + 3) * 256u)[lane],
        };
        float4 xa[T], xb[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            xa[t] = reinterpret_cast<const float4*>(s_t[t])[lane * 2];
            xb[t] = reinterpret_cast<const float4*>(s_t[t])[lane * 2 + 1];
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint4 w = wv[k];
            const float w0 = bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu));
            const float w1 = bf16_to_f32(static_cast<uint16_t>(w.x >> 16));
            const float w2 = bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu));
            const float w3 = bf16_to_f32(static_cast<uint16_t>(w.y >> 16));
            const float w4 = bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu));
            const float w5 = bf16_to_f32(static_cast<uint16_t>(w.z >> 16));
            const float w6 = bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu));
            const float w7 = bf16_to_f32(static_cast<uint16_t>(w.w >> 16));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                float sum = w0 * xa[t].x;
                sum = fmaf(w1, xa[t].y, sum);
                sum = fmaf(w2, xa[t].z, sum);
                sum = fmaf(w3, xa[t].w, sum);
                sum = fmaf(w4, xb[t].x, sum);
                sum = fmaf(w5, xb[t].y, sum);
                sum = fmaf(w6, xb[t].z, sum);
                sum = fmaf(w7, xb[t].w, sum);
                if constexpr (USE_DPP) {
                    sum = wave32_sum_dpp(sum);
                } else {
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        sum += __shfl_xor(sum, off, 32);
                    }
                }
                if (lane == 0) {
                    s_acc[k][t][warp] = (1.0f / (1.0f + __expf(-sum))) * hn[static_cast<size_t>(t) * HD + row0 + k];
                }
            }
        }
    }
    __syncthreads();
    if (tid < 4 * T) {
        const int k = tid / T;
        const int t = tid % T;
        float acc = 0.0f;
#pragma unroll
        for (int c = 0; c < hc; ++c) acc += s_acc[k][t][c];
        x_out[static_cast<size_t>(t) * D + d0 + k] = acc / static_cast<float>(hc);
    }
}

__global__ void __launch_bounds__(256)
mix_moe_add_shared_hc_inject_batch_kernel(
    float* __restrict__ h,
    const float* __restrict__ routed,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int tok = static_cast<int>(blockIdx.y);
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const float s = 1.0f / (1.0f + __expf(-sg[tok]));
    const float4 rv = reinterpret_cast<const float4*>(routed + static_cast<size_t>(tok) * D)[d4];
    const float4 sv = reinterpret_cast<const float4*>(shared + static_cast<size_t>(tok) * D)[d4];
    const float y0 = rv.x + s * sv.x;
    const float y1 = rv.y + s * sv.y;
    const float y2 = rv.z + s * sv.z;
    const float y3 = rv.w + s * sv.w;
    float4* h4 = reinterpret_cast<float4*>(h + static_cast<size_t>(tok) * hc * D);
    const float* raw_t = raw + static_cast<size_t>(tok) * hc;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float w = 2.0f / (1.0f + __expf(-raw_t[c] * inv_hc));
        const size_t idx = static_cast<size_t>(c) * D4 + d4;
        float4 hv = h4[idx];
        hv.x = fmaf(y0, w, hv.x);
        hv.y = fmaf(y1, w, hv.y);
        hv.z = fmaf(y2, w, hv.z);
        hv.w = fmaf(y3, w, hv.w);
        h4[idx] = hv;
    }
}

}  // namespace

void mix_fwht128_batch_f32(const float* d_x, float* d_x_rot, int T, int K, void* stream) {
    if (T <= 1) {
        mix_fwht128_f32(d_x, d_x_rot, K, stream);
        return;
    }
    hipLaunchKernelGGL(
        fwht128_batch_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32),
        0,
        static_cast<hipStream_t>(stream),
        d_x, d_x_rot, K);
}

void mix_mad1_gemv_batch_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    const float* d_x_rot,
    float* d_y,
    int T,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (T <= 1) {
        mix_mad1_gemv_f32(d_codes, d_scale, d_x_rot, d_y, N, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (group_bf16_scale) {
        switch (bits) {
            case 2: launch_batch<2, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 3: launch_batch<3, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 4: launch_batch<4, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 5: launch_batch<5, true>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: launch_batch<2, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 3: launch_batch<3, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 4: launch_batch<4, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            case 5: launch_batch<5, false>(d_codes, d_scale, d_x_rot, d_y, T, N, K, mad_a, mad_b, s); break;
            default: break;
        }
    }
}

void mix_mad1_gemv_pair_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream) {
    if (bits != 5 || !group_bf16_scale || T < 1 || T > 5 || (N0 & 7) != 0 || (N1 & 7) != 0) {
        mix_mad1_gemv_batch_f32(d_codes0, d_scale0, d_x_rot, d_y0, T, N0, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes1, d_scale1, d_x_rot, d_y1, T, N1, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    Mix1GemvMultiArgs args{};
    args.codes[0] = d_codes0; args.scale[0] = d_scale0; args.y[0] = d_y0; args.N[0] = N0; args.blk_end[0] = N0 / 8;
    args.codes[1] = d_codes1; args.scale[1] = d_scale1; args.y[1] = d_y1; args.N[1] = N1; args.blk_end[1] = (N0 + N1) / 8;
    const int total_blks = args.blk_end[1];
    const int total_N = N0 + N1;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (T) {
        case 1: launch_multi_u5_bf16_t<1, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 2: launch_multi_u5_bf16_t<2, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 3: launch_multi_u5_bf16_t<3, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 4: launch_multi_u5_bf16_t<4, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 5: launch_multi_u5_bf16_t<5, 2>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        default: break;
    }
}

void mix_mad1_gemv_triple_batch_f32(
    const uint8_t* d_codes0, const void* d_scale0, float* d_y0, int N0,
    const uint8_t* d_codes1, const void* d_scale1, float* d_y1, int N1,
    const uint8_t* d_codes2, const void* d_scale2, float* d_y2, int N2,
    const float* d_x_rot,
    int T, int K, int bits, bool group_bf16_scale,
    uint32_t mad_a, uint32_t mad_b, void* stream) {
    if (bits != 5 || !group_bf16_scale || T < 1 || T > 5 || (N0 & 7) != 0 || (N1 & 7) != 0 || (N2 & 7) != 0) {
        mix_mad1_gemv_batch_f32(d_codes0, d_scale0, d_x_rot, d_y0, T, N0, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes1, d_scale1, d_x_rot, d_y1, T, N1, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        mix_mad1_gemv_batch_f32(d_codes2, d_scale2, d_x_rot, d_y2, T, N2, K, bits, group_bf16_scale, mad_a, mad_b, stream);
        return;
    }
    Mix1GemvMultiArgs args{};
    args.codes[0] = d_codes0; args.scale[0] = d_scale0; args.y[0] = d_y0; args.N[0] = N0; args.blk_end[0] = N0 / 8;
    args.codes[1] = d_codes1; args.scale[1] = d_scale1; args.y[1] = d_y1; args.N[1] = N1; args.blk_end[1] = (N0 + N1) / 8;
    args.codes[2] = d_codes2; args.scale[2] = d_scale2; args.y[2] = d_y2; args.N[2] = N2; args.blk_end[2] = (N0 + N1 + N2) / 8;
    const int total_blks = args.blk_end[2];
    const int total_N = N0 + N1 + N2;
    hipStream_t s = static_cast<hipStream_t>(stream);
    switch (T) {
        case 1: launch_multi_u5_bf16_t<1, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 2: launch_multi_u5_bf16_t<2, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 3: launch_multi_u5_bf16_t<3, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 4: launch_multi_u5_bf16_t<4, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        case 5: launch_multi_u5_bf16_t<5, 3>(args, d_x_rot, total_blks, total_N, K, mad_a, mad_b, s); break;
        default: break;
    }
}

void mix_mad1_moe_topk_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_top_weights,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_out,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (T <= 1) {
        mix_mad1_moe_topk_f32(d_gate_up_table, d_down_table, d_top_ids, d_top_weights,
                              d_x, d_x_rot, d_gu, d_h_rot, d_out, top_k, n_embd, n_ff, mad_a, mad_b, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n_gu = 2 * n_ff;
    if (d_x != nullptr) {
        mix_fwht128_batch_f32(d_x, d_x_rot, T, n_embd, stream);
    }
    hipLaunchKernelGGL(
        moe_batched_gate_up_batch_kernel,
        dim3(static_cast<unsigned>(n_gu / kChunkRows), static_cast<unsigned>(T * top_k)),
        dim3(256),
        0, s,
        d_gate_up_table, d_top_ids, d_x_rot, d_gu, top_k, n_gu, n_embd, mad_a, mad_b);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(T * top_k)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);
    hipLaunchKernelGGL(
        moe_batched_down_combine_batch_kernel,
        dim3(static_cast<unsigned>(n_embd / 8), static_cast<unsigned>(T)),
        dim3(128),
        0, s,
        d_down_table, d_top_ids, d_top_weights, d_h_rot, d_out, top_k, n_embd, n_ff, mad_a, mad_b);
}

void mix_i8_bf16g_gemv_batch_f32(
    const int8_t* d_codes,
    const uint16_t* d_scale_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream) {
    if (T <= 1) {
        mix_i8_bf16g_gemv_f32(d_codes, d_scale_bf16, d_x, d_y, N, K, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    const bool dpp = env_mix_dpp_reduce();
    switch (T) {
        case 2:
            if (dpp) hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<2, true>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<2, false>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            break;
        case 3:
            if (dpp) hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<3, true>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<3, false>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            break;
        case 4:
            if (dpp) hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<4, true>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<4, false>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            break;
        case 5:
            if (dpp) hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<5, true>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_i8_bf16g_gemv_batch_kernel<5, false>), grid, dim3(128), 0, s, d_codes, d_scale_bf16, d_x, d_y, N, K);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_i8_bf16g_gemv_f32(d_codes, d_scale_bf16, d_x + static_cast<size_t>(t) * K, d_y + static_cast<size_t>(t) * N, N, K, stream);
            }
            break;
    }
}

void mix_bf16_gemv_batch_f32(
    const uint16_t* d_w_bf16,
    const float* d_x,
    float* d_y,
    int T,
    int N,
    int K,
    void* stream) {
    if (T <= 1) {
        mix_bf16_gemv_f32(d_w_bf16, d_x, d_y, N, K, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    const bool dpp = env_mix_dpp_reduce();
    switch (T) {
        case 2:
            if (dpp) hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<2, true>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<2, false>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            break;
        case 3:
            if (dpp) hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<3, true>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<3, false>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            break;
        case 4:
            if (dpp) hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<4, true>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<4, false>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            break;
        case 5:
            if (dpp) hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<5, true>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            else     hipLaunchKernelGGL((mix_bf16_gemv_batch_kernel<5, false>), grid, dim3(128), 0, s, d_w_bf16, d_x, d_y, N, K);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_bf16_gemv_f32(d_w_bf16, d_x + static_cast<size_t>(t) * K, d_y + static_cast<size_t>(t) * N, N, K, stream);
            }
            break;
    }
}

void mix_hc_down_inject_bf16_batch_f32(
    const uint16_t* d_w_down,
    const uint16_t* d_w_inject,
    const float* d_hn,
    float* d_t,
    float* d_raw,
    int T,
    int hc_rank,
    int hc,
    int D,
    void* stream) {
    if (T <= 1) {
        mix_hc_down_inject_bf16_f32(d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, D, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int total_blocks = hc_rank + (d_w_inject ? hc : 0);
    const dim3 grid(static_cast<unsigned>(total_blocks));
    const bool dpp = env_mix_dpp_reduce();
    switch (T) {
        case 2:
            if (dpp) hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<2, true>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            else     hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<2, false>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            break;
        case 3:
            if (dpp) hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<3, true>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            else     hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<3, false>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            break;
        case 4:
            if (dpp) hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<4, true>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            else     hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<4, false>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            break;
        case 5:
            if (dpp) hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<5, true>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            else     hipLaunchKernelGGL((mix_hc_down_inject_bf16_batch_kernel<5, false>), grid, dim3(128), 0, s, d_w_down, d_w_inject, d_hn, d_t, d_raw, hc_rank, hc, hc * D);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_hc_down_inject_bf16_f32(
                    d_w_down, d_w_inject,
                    d_hn + static_cast<size_t>(t) * hc * D,
                    d_t + static_cast<size_t>(t) * hc_rank,
                    d_raw ? (d_raw + static_cast<size_t>(t) * hc) : nullptr,
                    hc_rank, hc, D, stream);
            }
            break;
    }
}

void mix_hc_up_mix_bf16_batch_f32(
    const uint16_t* d_w_up,
    const float* d_t,
    const float* d_hn,
    float* d_x,
    int T,
    int hc,
    int D,
    int hc_rank,
    void* stream) {
    if (T <= 1) {
        mix_hc_up_mix_bf16_f32(d_w_up, d_t, d_hn, d_x, hc, D, hc_rank, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(D / 4));
    const bool dpp = env_mix_dpp_reduce();
    switch (T) {
        case 2:
            if (dpp) hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<2, true>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            else     hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<2, false>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            break;
        case 3:
            if (dpp) hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<3, true>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            else     hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<3, false>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            break;
        case 4:
            if (dpp) hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<4, true>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            else     hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<4, false>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            break;
        case 5:
            if (dpp) hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<5, true>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            else     hipLaunchKernelGGL((mix_hc_up_mix_bf16_batch_kernel<5, false>), grid, dim3(128), 0, s, d_w_up, d_t, d_hn, d_x, hc, D);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_hc_up_mix_bf16_f32(
                    d_w_up,
                    d_t + static_cast<size_t>(t) * 256u,
                    d_hn + static_cast<size_t>(t) * hc * D,
                    d_x + static_cast<size_t>(t) * D,
                    hc, D, hc_rank, stream);
            }
            break;
    }
}

void mix_moe_add_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_routed,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int hc,
    int D,
    void* stream) {
    if (T <= 1) {
        mix_moe_add_shared_hc_inject_f32(d_h, d_routed, d_shared, d_sg, d_raw, hc, D, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(T));
    hipLaunchKernelGGL(mix_moe_add_shared_hc_inject_batch_kernel, grid, dim3(256), 0, s,
                       d_h, d_routed, d_shared, d_sg, d_raw, hc, D);
}

// ============================================================================
// Wave 4A: Deduplicated Batched MoE (T = 2..4, M = T * top_k <= 32)
// ============================================================================
namespace {

__global__ void __launch_bounds__(64)
moe_dedup_plan_kernel(
    const int32_t* __restrict__ top_ids,
    Mix1DedupPlan* __restrict__ plan,
    int T,
    int top_k) {
    const int M = T * top_k;  // <= 40
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_ids[64];
    __shared__ uint8_t s_rep[64];
    const int32_t my_eid = (tid < M) ? top_ids[tid] : -1;
    s_ids[tid] = my_eid;
    __syncthreads();

    bool is_rep = (tid < M);
    if (is_rep) {
        for (int j = 0; j < tid; ++j) {
            if (s_ids[j] == my_eid) {
                is_rep = false;
                break;
            }
        }
    }
    s_rep[tid] = is_rep ? 1 : 0;
    __syncthreads();

    int n_uniq = 0;
    int g = 0;
    for (int j = 0; j < M; ++j) {
        if (j < tid) g += s_rep[j];
        n_uniq += s_rep[j];
    }

    if (is_rep) {
        Mix1DedupGroup grp{};
        grp.eid = my_eid;
        uint8_t cnt = 0;
        for (int j = tid; j < M; ++j) {
            if (s_ids[j] == my_eid && cnt < 5) {
                grp.slots[cnt] = static_cast<uint8_t>(j);
                grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                ++cnt;
            }
        }
        grp.count = cnt;
        plan->groups[g] = grp;
    }

    if (tid >= n_uniq && tid < M) {
        Mix1DedupGroup empty{};
        empty.eid = -1;
        empty.count = 0;
        plan->groups[tid] = empty;
    }
}

template <int B, int NUM_WAVES, int CHUNK_ROWS, int C, int SMEM_C, bool USE_DPP = false>
__device__ __forceinline__ void mix_mad1_chunk_multi_device(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ f32_scale,
    const float* const (&x_ptrs)[C],
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][CHUNK_ROWS][SMEM_C],
    float (&out_vals)[C],
    int tid) {
    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    float row_acc[CHUNK_ROWS][C];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            row_acc[r][c] = 0.0f;
        }
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            xv[c] = reinterpret_cast<const float4*>(x_ptrs[c] + blk_k * kBlockK)[lane];
        }

        // Software-pipelined 4-deep VRAM prefetch across warmup + CHUNK_ROWS
        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(chunk_base + p) * row_bytes + blk_byte_off, lane);
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            if (r + 4 < CHUNK_ROWS) {
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(chunk_base + r + 4) * row_bytes + blk_byte_off, lane);
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int c = 0; c < C; ++c) {
                float acc = q0 * xv[c].x;
                acc = fmaf(q1, xv[c].y, acc);
                acc = fmaf(q2, xv[c].z, acc);
                acc = fmaf(q3, xv[c].w, acc);
                row_acc[r][c] += acc;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float acc = row_acc[r][c];
            if constexpr (USE_DPP) {
                acc = wave32_sum_dpp(acc);
            } else {
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off, 32);
                }
            }
            if (lane == 0) smem[wave_id][r][c] = acc;
        }
    }
    __syncthreads();

    if (tid < CHUNK_ROWS) {
        const float sc = f32_scale[chunk_base + tid];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid][c];
            out_vals[c] = sum * sc;
        }
    }
}

template <int NUM_WAVES, int CHUNK_ROWS, int C, int SMEM_C, bool USE_DPP = false>
__device__ __forceinline__ void dispatch_dedup_bits(
    const Mix1ExpertDesc& desc,
    const float* const (&x_ptrs)[C],
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][CHUNK_ROWS][SMEM_C],
    float (&out_vals)[C],
    int tid) {
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk_multi_device<2, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        case 3:
            mix_mad1_chunk_multi_device<3, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        case 4:
            mix_mad1_chunk_multi_device<4, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        default:
#pragma unroll
            for (int c = 0; c < C; ++c) out_vals[c] = 0.0f;
            break;
    }
}

template <int MAX_C, bool USE_DPP = false>
__global__ void __launch_bounds__(128)
moe_dedup_gate_up_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt == 0) return;

    __shared__ float smem16[4][16][2];
    __shared__ float smem8[4][8][MAX_C >= 3 ? MAX_C : 1];
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[grp.eid];

    if (cnt == 1) {
        const float* x_ptrs[1] = {x_rot + static_cast<size_t>(grp.toks[0]) * n_embd};
        float out_vals[1];
        dispatch_dedup_bits<4, 16, 1, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
        }
    } else if (cnt == 2 || MAX_C <= 2) {
        const float* x_ptrs[2] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd};
        float out_vals[2];
        dispatch_dedup_bits<4, 16, 2, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
            d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + tid] = out_vals[1];
        }
    } else if constexpr (MAX_C >= 3) {
        if (cnt == 3 || MAX_C == 3) {
            const float* x_ptrs[3] = {
                x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                x_rot + static_cast<size_t>(grp.toks[2]) * n_embd};
            for (int sub = 0; sub < 2; ++sub) {
                float out_vals[3];
                dispatch_dedup_bits<4, 8, 3, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                if (tid < 8) {
                    d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                    d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                    d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                }
                if (sub == 0) __syncthreads();
            }
        } else if constexpr (MAX_C >= 4) {
            if (cnt == 4 || MAX_C == 4) {
                const float* x_ptrs[4] = {
                    x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[3]) * n_embd};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[4];
                    dispatch_dedup_bits<4, 8, 4, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
                    }
                    if (sub == 0) __syncthreads();
                }
            } else if constexpr (MAX_C >= 5) {
                const float* x_ptrs[5] = {
                    x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[3]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[4]) * n_embd};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[5];
                    dispatch_dedup_bits<4, 8, 5, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
                        d_gu[static_cast<size_t>(grp.slots[4]) * n_out + chunk_base + sub * 8 + tid] = out_vals[4];
                    }
                    if (sub == 0) __syncthreads();
                }
            }
        }
    }
}

template <int MAX_C, int NUM_WAVES = 4, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32)
moe_dedup_down_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_down_tmp,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt == 0) return;

    __shared__ float smem16[NUM_WAVES][16][2];
    __shared__ float smem8[NUM_WAVES][8][MAX_C >= 3 ? MAX_C : 1];
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[grp.eid];

    if (cnt == 1) {
        const size_t s0 = grp.slots[0];
        const float* x_ptrs[1] = {d_h_rot + s0 * n_ff};
        float out_vals[1];
        dispatch_dedup_bits<NUM_WAVES, 16, 1, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_ff, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_down_tmp[s0 * n_embd + chunk_base + tid] = out_vals[0];
        }
    } else if (cnt == 2 || MAX_C <= 2) {
        const size_t s0 = grp.slots[0];
        const size_t s1 = grp.slots[1];
        const float* x_ptrs[2] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff};
        float out_vals[2];
        dispatch_dedup_bits<NUM_WAVES, 16, 2, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_ff, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_down_tmp[s0 * n_embd + chunk_base + tid] = out_vals[0];
            d_down_tmp[s1 * n_embd + chunk_base + tid] = out_vals[1];
        }
    } else if constexpr (MAX_C >= 3) {
        if (cnt == 3 || MAX_C == 3) {
            const size_t s0 = grp.slots[0];
            const size_t s1 = grp.slots[1];
            const size_t s2 = grp.slots[2];
            const float* x_ptrs[3] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff};
            for (int sub = 0; sub < 2; ++sub) {
                float out_vals[3];
                dispatch_dedup_bits<NUM_WAVES, 8, 3, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                if (tid < 8) {
                    d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                    d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                    d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                }
                if (sub == 0) __syncthreads();
            }
        } else if constexpr (MAX_C >= 4) {
            if (cnt == 4 || MAX_C == 4) {
                const size_t s0 = grp.slots[0];
                const size_t s1 = grp.slots[1];
                const size_t s2 = grp.slots[2];
                const size_t s3 = grp.slots[3];
                const float* x_ptrs[4] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff, d_h_rot + s3 * n_ff};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[4];
                    dispatch_dedup_bits<NUM_WAVES, 8, 4, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_down_tmp[s3 * n_embd + chunk_base + sub * 8 + tid] = out_vals[3];
                    }
                    if (sub == 0) __syncthreads();
                }
            } else if constexpr (MAX_C >= 5) {
                const size_t s0 = grp.slots[0];
                const size_t s1 = grp.slots[1];
                const size_t s2 = grp.slots[2];
                const size_t s3 = grp.slots[3];
                const size_t s4 = grp.slots[4];
                const float* x_ptrs[5] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff, d_h_rot + s3 * n_ff, d_h_rot + s4 * n_ff};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[5];
                    dispatch_dedup_bits<NUM_WAVES, 8, 5, (MAX_C >= 3 ? MAX_C : 1), USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_down_tmp[s3 * n_embd + chunk_base + sub * 8 + tid] = out_vals[3];
                        d_down_tmp[s4 * n_embd + chunk_base + sub * 8 + tid] = out_vals[4];
                    }
                    if (sub == 0) __syncthreads();
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
mix_moe_combine_shared_hc_inject_batch_kernel(
    float* __restrict__ d_h,
    const float* __restrict__ d_down_tmp,
    const float* __restrict__ d_top_weights,
    const float* __restrict__ d_shared,
    const float* __restrict__ d_sg,
    const float* __restrict__ d_raw,
    int top_k,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int tok = static_cast<int>(blockIdx.y);

    const float* tw = d_top_weights + static_cast<size_t>(tok) * top_k;
    const float4* down4 = reinterpret_cast<const float4*>(d_down_tmp + static_cast<size_t>(tok) * top_k * D);

    float4 routed = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int slot = 0; slot < top_k; ++slot) {
        const float w = tw[slot];
        const float4 v = down4[static_cast<size_t>(slot) * D4 + d4];
        routed.x = fmaf(w, v.x, routed.x);
        routed.y = fmaf(w, v.y, routed.y);
        routed.z = fmaf(w, v.z, routed.z);
        routed.w = fmaf(w, v.w, routed.w);
    }

    const float g = 1.0f / (1.0f + __expf(-d_sg[tok]));
    const float4 sh = reinterpret_cast<const float4*>(d_shared + static_cast<size_t>(tok) * D)[d4];
    const float y0 = fmaf(g, sh.x, routed.x);
    const float y1 = fmaf(g, sh.y, routed.y);
    const float y2 = fmaf(g, sh.z, routed.z);
    const float y3 = fmaf(g, sh.w, routed.w);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* raw_t = d_raw + static_cast<size_t>(tok) * hc;
    const size_t h_tok_base = static_cast<size_t>(tok) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const float inj = 2.0f / (1.0f + __expf(-raw_t[c] * inv_hc));
        float4* hp = reinterpret_cast<float4*>(d_h + h_tok_base + static_cast<size_t>(c) * D) + d4;
        float4 hv = *hp;
        hv.x = fmaf(y0, inj, hv.x);
        hv.y = fmaf(y1, inj, hv.y);
        hv.z = fmaf(y2, inj, hv.z);
        hv.w = fmaf(y3, inj, hv.w);
        *hp = hv;
    }
}

}  // namespace

void mix_mad1_moe_topk_dedup_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int M = T * top_k;
    const int n_gu = 2 * n_ff;

    if (d_x != nullptr) {
        hipLaunchKernelGGL(
            fwht128_batch_kernel,
            dim3(static_cast<unsigned>(n_embd / kBlockK), static_cast<unsigned>(T)),
            dim3(32),
            0, s,
            d_x, d_x_rot, n_embd);
    }

    hipLaunchKernelGGL(
        moe_dedup_plan_kernel,
        dim3(1),
        dim3(64),
        0, s,
        d_top_ids, d_plan, T, top_k);

    const bool use_dpp = env_mix_dpp_reduce();
    const bool use_down_w2 = env_mix_moe_down_w2();
    auto launch_gu = [&](auto max_c_tag) {
        constexpr int MC = decltype(max_c_tag)::value;
        const dim3 grid_gu(static_cast<unsigned>(n_gu / 16), static_cast<unsigned>(M));
        if (use_dpp) {
            hipLaunchKernelGGL((moe_dedup_gate_up_batch_kernel<MC, true>), grid_gu, dim3(128), 0, s,
                               d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((moe_dedup_gate_up_batch_kernel<MC, false>), grid_gu, dim3(128), 0, s,
                               d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        }
    };
    auto launch_dn = [&](auto max_c_tag) {
        constexpr int MC = decltype(max_c_tag)::value;
        const dim3 grid_dn(static_cast<unsigned>(n_embd / 16), static_cast<unsigned>(M));
        if (use_down_w2) {
            if (use_dpp) {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 2, true>), grid_dn, dim3(64), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            } else {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 2, false>), grid_dn, dim3(64), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            }
        } else {
            if (use_dpp) {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 4, true>), grid_dn, dim3(128), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            } else {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 4, false>), grid_dn, dim3(128), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            }
        }
    };
    switch (T) {
        case 2: launch_gu(std::integral_constant<int, 2>{}); break;
        case 3: launch_gu(std::integral_constant<int, 3>{}); break;
        case 4: launch_gu(std::integral_constant<int, 4>{}); break;
        default: launch_gu(std::integral_constant<int, 5>{}); break;
    }

    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(M)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);

    switch (T) {
        case 2: launch_dn(std::integral_constant<int, 2>{}); break;
        case 3: launch_dn(std::integral_constant<int, 3>{}); break;
        case 4: launch_dn(std::integral_constant<int, 4>{}); break;
        default: launch_dn(std::integral_constant<int, 5>{}); break;
    }
}

void mix_moe_combine_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_down_tmp,
    const float* d_top_weights,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int top_k,
    int hc,
    int D,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(T));
    hipLaunchKernelGGL(
        mix_moe_combine_shared_hc_inject_batch_kernel,
        grid,
        dim3(256),
        0, s,
        d_h, d_down_tmp, d_top_weights, d_shared, d_sg, d_raw, top_k, hc, D);
}

// ============================================================================
// Wave 4B: MTP-only on-the-fly Q4 symmetric Group128 lm_head (2x lower BW)
// ============================================================================
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t quant_q4_nib(int8_t c, float inv) {
    int q = __float2int_rn(static_cast<float>(c) * inv);
    q = q < -7 ? -7 : (q > 7 ? 7 : q);
    return static_cast<uint32_t>(q + 8);
}

__global__ void __launch_bounds__(128)
mix_quantize_i8_to_q4_kernel(
    const int8_t* __restrict__ i8_codes,
    const uint16_t* __restrict__ i8_scale_bf16,
    uint8_t* __restrict__ q4_codes,
    uint16_t* __restrict__ q4_scale_bf16,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(i8_codes + static_cast<size_t>(row) * K);
    const uint16_t* row_si = i8_scale_bf16 + static_cast<size_t>(row) * nkb;
    uint32_t* row_q4_u32 = reinterpret_cast<uint32_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
    uint16_t* row_so = q4_scale_bf16 + static_cast<size_t>(row) * nkb;

    auto quant_blk = [&](int blk) -> uint16_t {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);

        int a0 = c0 < 0 ? -static_cast<int>(c0) : static_cast<int>(c0);
        int a1 = c1 < 0 ? -static_cast<int>(c1) : static_cast<int>(c1);
        int a2 = c2 < 0 ? -static_cast<int>(c2) : static_cast<int>(c2);
        int a3 = c3 < 0 ? -static_cast<int>(c3) : static_cast<int>(c3);
        int m = max(max(a0, a1), max(a2, a3));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = max(m, __shfl_xor(m, off, 32));
        }

        const float inv = (m > 0) ? (7.0f / static_cast<float>(m)) : 0.0f;
        if (lane == 0) {
            const float ns = bf16_to_f32(row_si[blk]) * (static_cast<float>(m) * (1.0f / 7.0f));
            row_so[blk] = f32_to_bf16_rn(ns);
        }
        const uint32_t n0 = quant_q4_nib(c0, inv);
        const uint32_t n1 = quant_q4_nib(c1, inv);
        const uint32_t n2 = quant_q4_nib(c2, inv);
        const uint32_t n3 = quant_q4_nib(c3, inv);
        return static_cast<uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
    };

    // Interleave pairs of 128-element blocks into 128-byte/wave uint32 stores (halves GEMV loop & loads).
    const int nkb2 = nkb >> 1;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint16_t lo = quant_blk(blk2 * 2);
        const uint16_t hi = quant_blk(blk2 * 2 + 1);
        row_q4_u32[blk2 * 32 + lane] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

__global__ void __launch_bounds__(128)
mix_q4_bf16g_gemv_kernel(
    const uint8_t* __restrict__ q4_codes,
    const uint16_t* __restrict__ q4_scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const int nkb2 = nkb >> 1;
    const uint32_t* row_q4_u32 = reinterpret_cast<const uint32_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
    const uint32_t* row_s2 = reinterpret_cast<const uint32_t*>(q4_scale_bf16 + static_cast<size_t>(row) * nkb);

    float sum = 0.0f;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint32_t p32 = row_q4_u32[blk2 * 32 + lane];
        const uint32_t s_pair = row_s2[blk2];
        const float gs0 = bf16_to_f32(static_cast<uint16_t>(s_pair & 0xFFFFu));
        const float gs1 = bf16_to_f32(static_cast<uint16_t>(s_pair >> 16));

        const float4 xv0 = reinterpret_cast<const float4*>(x + (blk2 * 2) * kBlockK)[lane];
        float acc0 = static_cast<float>(static_cast<int>(p32 & 0xFu) - 8) * xv0.x;
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 4) & 0xFu) - 8), xv0.y, acc0);
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 8) & 0xFu) - 8), xv0.z, acc0);
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 12) & 0xFu) - 8), xv0.w, acc0);
        sum = fmaf(acc0, gs0, sum);

        const float4 xv1 = reinterpret_cast<const float4*>(x + (blk2 * 2 + 1) * kBlockK)[lane];
        float acc1 = static_cast<float>(static_cast<int>((p32 >> 16) & 0xFu) - 8) * xv1.x;
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 20) & 0xFu) - 8), xv1.y, acc1);
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 24) & 0xFu) - 8), xv1.z, acc1);
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 28) & 0xFu) - 8), xv1.w, acc1);
        sum = fmaf(acc1, gs1, sum);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor(sum, off, 32);
    }
    if (lane == 0) {
        y[row] = sum;
    }
}

}  // namespace

void mix_quantize_i8_to_q4_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(
        mix_quantize_i8_to_q4_kernel,
        grid,
        dim3(128),
        0, s,
        d_i8_codes, d_i8_scale_bf16, d_q4_codes, d_q4_scale_bf16, N, K);
}

void mix_q4_bf16g_gemv_f32(
    const uint8_t* d_q4_codes,
    const uint16_t* d_q4_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(
        mix_q4_bf16g_gemv_kernel,
        grid,
        dim3(128),
        0, s,
        d_q4_codes, d_q4_scale_bf16, d_x, d_y, N, K);
}

namespace {
__global__ void __launch_bounds__(128)
mix_gdn_gates_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int hv,
    int total) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt_bias[h];
    const float sp = v > 20.0f ? v : log1pf(expf(v));
    gate[i] = sp * ssm_a[h];
    beta[i] = 1.0f / (1.0f + expf(-b[i]));
}
}  // namespace

void mix_gdn_gates_f32(
    const float* d_a,
    const float* d_b,
    const float* d_dt_bias,
    const float* d_ssm_a,
    float* d_gate,
    float* d_beta,
    int hv,
    int T,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int total = T * hv;
    hipLaunchKernelGGL(
        mix_gdn_gates_kernel,
        dim3(static_cast<unsigned>((total + 127) / 128)),
        dim3(128),
        0, s,
        d_a, d_b, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, total);
}

namespace {

__global__ void __launch_bounds__(32)
mix_swiglu_fwht128_batch_f32_kernel(
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    float* __restrict__ d_out_rot,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 gv = reinterpret_cast<const float4*>(d_gate + off)[lane];
    const float4 uv = reinterpret_cast<const float4*>(d_up + off)[lane];
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(d_out_rot + off)[lane] = out4;
}

__global__ void __launch_bounds__(32)
mix_swiglu_fwht128_batch_f16_kernel(
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    uint16_t* __restrict__ d_out_rot_f16,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 gv = reinterpret_cast<const float4*>(d_gate + off)[lane];
    const float4 uv = reinterpret_cast<const float4*>(d_up + off)[lane];
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(d_out_rot_f16 + off)[lane] = u2;
}

__global__ void __launch_bounds__(32)
mix_fwht128_batch_to_f16_kernel(
    const float* __restrict__ d_x,
    float* __restrict__ d_x_rot_f32,
    uint16_t* __restrict__ d_x_rot_f16,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 v4 = reinterpret_cast<const float4*>(d_x + off)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    if (d_x_rot_f32 != nullptr) {
        float4 out4 = {a0, a1, a2, a3};
        reinterpret_cast<float4*>(d_x_rot_f32 + off)[lane] = out4;
    }
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(d_x_rot_f16 + off)[lane] = u2;
}

__global__ void __launch_bounds__(256)
mix_gather_rows_f32_to_f16_kernel(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    uint16_t* __restrict__ dst_f16,
    int M,
    int D) {
    const int row = static_cast<int>(blockIdx.y);
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int D4 = D >> 2;
    if (row >= M || d4 >= D4) return;
    const int src_row = idx[row];
    const float4 v = reinterpret_cast<const float4*>(src + static_cast<size_t>(src_row) * D)[d4];
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(dst_f16 + static_cast<size_t>(row) * D)[d4] = u2;
}

template <int T>
__global__ void __launch_bounds__(128)
mix_gdn_ab_gates_batch_kernel(
    const float* __restrict__ w_a,
    const float* __restrict__ w_b,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int hv,
    int K) {
    // 1 head h per block, 4 Wave32s split K -> 32 blocks, zero d_a/d_b memory traffic!
    __shared__ float s_a[4][T];
    __shared__ float s_b[4][T];
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = K >> 2;
    const float4* wa4 = reinterpret_cast<const float4*>(w_a + static_cast<size_t>(h) * K);
    const float4* wb4 = reinterpret_cast<const float4*>(w_b + static_cast<size_t>(h) * K);

    float acc_a[T];
    float acc_b[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

    for (int i = tid; i < K4; i += 128) {
        const float4 va = wa4[i];
        const float4 vb = wb4[i];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
            acc_a[t] = fmaf(va.x, xv.x, acc_a[t]);
            acc_a[t] = fmaf(va.y, xv.y, acc_a[t]);
            acc_a[t] = fmaf(va.z, xv.z, acc_a[t]);
            acc_a[t] = fmaf(va.w, xv.w, acc_a[t]);
            acc_b[t] = fmaf(vb.x, xv.x, acc_b[t]);
            acc_b[t] = fmaf(vb.y, xv.y, acc_b[t]);
            acc_b[t] = fmaf(vb.z, xv.z, acc_b[t]);
            acc_b[t] = fmaf(vb.w, xv.w, acc_b[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sa = wave32_sum_dpp(acc_a[t]);
        const float sb = wave32_sum_dpp(acc_b[t]);
        if (lane == 0) { s_a[warp][t] = sa; s_b[warp][t] = sb; }
    }
    __syncthreads();
    if (tid < T) {
        const float a_val = s_a[0][tid] + s_a[1][tid] + s_a[2][tid] + s_a[3][tid];
        const float b_val = s_b[0][tid] + s_b[1][tid] + s_b[2][tid] + s_b[3][tid];
        const float v = a_val + dt_bias[h];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate[static_cast<size_t>(tid) * hv + h] = sp * ssm_a[h];
        beta[static_cast<size_t>(tid) * hv + h] = 1.0f / (1.0f + expf(-b_val));
    }
}

}  // namespace

void mix_swiglu_fwht128_batch_f32(
    const float* d_gate, const float* d_up, float* d_out_rot, int T, int K, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_swiglu_fwht128_batch_f32_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_gate, d_up, d_out_rot, K);
}

void mix_swiglu_fwht128_batch_f16(
    const float* d_gate, const float* d_up, uint16_t* d_out_rot_f16, int T, int K, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_swiglu_fwht128_batch_f16_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_gate, d_up, d_out_rot_f16, K);
}

void mix_fwht128_batch_to_f16(
    const float* d_x, float* d_x_rot_f32, uint16_t* d_x_rot_f16, int T, int K, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_fwht128_batch_to_f16_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_x, d_x_rot_f32, d_x_rot_f16, K);
}

void mix_gather_rows_f32_to_f16(
    const float* d_src, const int* d_idx, uint16_t* d_dst_f16, int M, int D, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    hipLaunchKernelGGL(
        mix_gather_rows_f32_to_f16_kernel,
        dim3(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(M)),
        dim3(256), 0, s, d_src, d_idx, d_dst_f16, M, D);
}

void mix_gdn_ab_gates_batch_f32(
    const float* d_w_a, const float* d_w_b, const float* d_x,
    const float* d_dt_bias, const float* d_ssm_a,
    float* d_gate, float* d_beta,
    int T, int hv, int K, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(hv));
    switch (T) {
        case 1: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<1>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 2: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<2>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 3: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<3>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 4: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<4>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        default: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<5>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
    }
}

// ============================================================================
// Wave 4E: Batched Prefill helpers (dequant mix.mad1 -> BF16 for WMMA GEMM)
// ============================================================================
namespace {

template <int B, bool GROUP_BF16_SCALE>
__global__ void __launch_bounds__(32)
mix_mad1_dequant_to_bf16_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    uint16_t* __restrict__ w_bf16,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kDqRows = 16;
    const int chunk_base = static_cast<int>(blockIdx.x) * kDqRows;
    const int blk_k = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;
    const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int m = kSpan - 1; m >= 1; --m) {
        const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
        const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
        const uint32_t c4 = load_4codes<B>(rp, lane);
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
    }

    for (int r = 0; r < kDqRows; ++r) {
        const int row = chunk_base + r;
        const uint8_t* rp = codes + static_cast<size_t>(row) * row_bytes + blk_byte_off;
        const uint32_t c4 = load_4codes<B>(rp, lane);

        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

        const float sc = GROUP_BF16_SCALE
            ? bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k])
            : f32_scale[row];

        const uint16_t b0 = f32_to_bf16_rn(mad1_decode_q(s0, mad_a, mad_b) * sc);
        const uint16_t b1 = f32_to_bf16_rn(mad1_decode_q(s1, mad_a, mad_b) * sc);
        const uint16_t b2 = f32_to_bf16_rn(mad1_decode_q(s2, mad_a, mad_b) * sc);
        const uint16_t b3 = f32_to_bf16_rn(mad1_decode_q(s3, mad_a, mad_b) * sc);

        uint2* out_ptr = reinterpret_cast<uint2*>(w_bf16 + static_cast<size_t>(row) * K + blk_k * kBlockK);
        out_ptr[lane] = make_uint2(
            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
            static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
    }
}

__global__ void __launch_bounds__(256)
mix_f32_to_bf16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n4) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(in)[i];
    const uint16_t b0 = f32_to_bf16_rn(v.x);
    const uint16_t b1 = f32_to_bf16_rn(v.y);
    const uint16_t b2 = f32_to_bf16_rn(v.z);
    const uint16_t b3 = f32_to_bf16_rn(v.w);
    reinterpret_cast<uint2*>(out)[i] = make_uint2(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16));
}

__global__ void __launch_bounds__(256)
mix_gather_rows_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ idx,
    float* __restrict__ dst,
    int dim4) {
    const int row_out = static_cast<int>(blockIdx.y);
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d4 >= dim4) return;
    const int row_in = idx[row_out];
    reinterpret_cast<float4*>(dst + static_cast<size_t>(row_out) * (dim4 << 2))[d4] =
        reinterpret_cast<const float4*>(src + static_cast<size_t>(row_in) * (dim4 << 2))[d4];
}

__global__ void __launch_bounds__(256)
mix_scatter_add_weighted_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int dim) {
    const int row_in = static_cast<int>(blockIdx.y);
    const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const int tok = tok_idx[row_in];
    const float w = weights[row_in];
    atomicAdd(&dst[static_cast<size_t>(tok) * dim + d], w * src[static_cast<size_t>(row_in) * dim + d]);
}

}  // namespace

void mix_mad1_dequant_to_bf16_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    uint16_t* d_w_bf16,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>(K / kBlockK));
    if (group_bf16_scale) {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<2, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<3, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<4, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<5, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<2, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<3, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<4, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_bf16_kernel<5, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_bf16, K, mad_a, mad_b); break;
            default: break;
        }
    }
}

void mix_f32_to_bf16_f32(const float* d_in, uint16_t* d_out, int n, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n4 = n >> 2;
    hipLaunchKernelGGL(
        mix_f32_to_bf16_kernel,
        dim3(static_cast<unsigned>((n4 + 255) / 256)),
        dim3(256),
        0, s,
        d_in, d_out, n4);
}

void mix_gather_rows_f32(const float* d_src, const int32_t* d_idx, float* d_dst, int count, int dim, void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int dim4 = dim >> 2;
    hipLaunchKernelGGL(
        mix_gather_rows_kernel,
        dim3(static_cast<unsigned>((dim4 + 255) / 256), static_cast<unsigned>(count)),
        dim3(256),
        0, s,
        d_src, d_idx, d_dst, dim4);
}

void mix_scatter_add_weighted_f32(
    const float* d_src,
    const int32_t* d_tok_idx,
    const float* d_weights,
    float* d_dst,
    int count,
    int dim,
    void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_scatter_add_weighted_kernel,
        dim3(static_cast<unsigned>((dim + 255) / 256), static_cast<unsigned>(count)),
        dim3(256),
        0, s,
        d_src, d_tok_idx, d_weights, d_dst, dim);
}

namespace {
__global__ void __launch_bounds__(128)
moe_prefill_grouped_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const int32_t* __restrict__ exp_off,
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kChunk = 8;
    const int e = static_cast<int>(blockIdx.y);
    const int eo = exp_off[e];
    const int cnt = exp_off[e + 1] - eo;
    if (cnt <= 0) return;

    __shared__ float smem[4][kChunk][4];
    const int chunk_base = static_cast<int>(blockIdx.x) * kChunk;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[e];

    for (int t0 = 0; t0 < cnt; t0 += 4) {
        const int rem = cnt - t0;
        const size_t b0 = static_cast<size_t>(eo + t0);
        if (rem >= 4) {
            const float* x_ptrs[4] = {
                d_in + (b0 + 0) * K, d_in + (b0 + 1) * K, d_in + (b0 + 2) * K, d_in + (b0 + 3) * K};
            float out_vals[4];
            dispatch_dedup_bits<4, kChunk, 4>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            if (tid < kChunk) {
                d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
                d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
                d_out[(b0 + 2) * N_out + chunk_base + tid] = out_vals[2];
                d_out[(b0 + 3) * N_out + chunk_base + tid] = out_vals[3];
            }
        } else if (rem == 3) {
            const float* x_ptrs[3] = {d_in + (b0 + 0) * K, d_in + (b0 + 1) * K, d_in + (b0 + 2) * K};
            float out_vals[3];
            dispatch_dedup_bits<4, kChunk, 3>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            if (tid < kChunk) {
                d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
                d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
                d_out[(b0 + 2) * N_out + chunk_base + tid] = out_vals[2];
            }
        } else if (rem == 2) {
            const float* x_ptrs[2] = {d_in + (b0 + 0) * K, d_in + (b0 + 1) * K};
            float out_vals[2];
            dispatch_dedup_bits<4, kChunk, 2>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            if (tid < kChunk) {
                d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
                d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
            }
        } else {
            const float* x_ptrs[1] = {d_in + b0 * K};
            float out_vals[1];
            dispatch_dedup_bits<4, kChunk, 1>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            if (tid < kChunk) {
                d_out[b0 * N_out + chunk_base + tid] = out_vals[0];
            }
        }
        __syncthreads();
    }
}
}  // namespace

void mix_mad1_moe_prefill_grouped_f32(
    const Mix1ExpertDesc* d_table,
    const int32_t* d_exp_off,
    const float* d_in,
    float* d_out,
    int n_exp,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_prefill_grouped_kernel,
        dim3(static_cast<unsigned>(N_out / 8), static_cast<unsigned>(n_exp)),
        dim3(128),
        0, s,
        d_table, d_exp_off, d_in, d_out, N_out, K, mad_a, mad_b);
}

namespace {
__device__ __forceinline__ uint32_t f32x2_to_f16x2(float a, float b) {
    const __half2 h2 = __float22half2_rn(make_float2(a, b));
    uint32_t u;
    __builtin_memcpy(&u, &h2, sizeof(uint32_t));
    return u;
}

template <int B, bool GROUP_BF16_SCALE>
__global__ void __launch_bounds__(32)
mix_mad1_dequant_to_f16_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    uint16_t* __restrict__ w_f16,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kDqRows = 16;
    const int chunk_base = static_cast<int>(blockIdx.x) * kDqRows;
    const int blk_k = static_cast<int>(blockIdx.y);
    const int lane = threadIdx.x;

    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;
    const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int m = kSpan - 1; m >= 1; --m) {
        const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
        const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
        const uint32_t c4 = load_4codes<B>(rp, lane);
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
    }

    for (int r = 0; r < kDqRows; ++r) {
        const int row = chunk_base + r;
        const uint8_t* rp = codes + static_cast<size_t>(row) * row_bytes + blk_byte_off;
        const uint32_t c4 = load_4codes<B>(rp, lane);

        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

        const float sc = GROUP_BF16_SCALE
            ? bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k])
            : f32_scale[row];

        uint2* out_ptr = reinterpret_cast<uint2*>(w_f16 + static_cast<size_t>(row) * K + blk_k * kBlockK);
        out_ptr[lane] = make_uint2(
            f32x2_to_f16x2(mad1_decode_q(s0, mad_a, mad_b) * sc, mad1_decode_q(s1, mad_a, mad_b) * sc),
            f32x2_to_f16x2(mad1_decode_q(s2, mad_a, mad_b) * sc, mad1_decode_q(s3, mad_a, mad_b) * sc));
    }
}

__global__ void __launch_bounds__(256)
mix_f32_to_f16_kernel(const float* __restrict__ in, uint16_t* __restrict__ out, int n4) {
    const int base = (static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x)) * 4;
    if (base + 3 < n4) {
        const float4* in4 = reinterpret_cast<const float4*>(in) + base;
        uint2* out2 = reinterpret_cast<uint2*>(out) + base;
        const float4 v0 = in4[0];
        const float4 v1 = in4[1];
        const float4 v2 = in4[2];
        const float4 v3 = in4[3];
        out2[0] = make_uint2(f32x2_to_f16x2(v0.x, v0.y), f32x2_to_f16x2(v0.z, v0.w));
        out2[1] = make_uint2(f32x2_to_f16x2(v1.x, v1.y), f32x2_to_f16x2(v1.z, v1.w));
        out2[2] = make_uint2(f32x2_to_f16x2(v2.x, v2.y), f32x2_to_f16x2(v2.z, v2.w));
        out2[3] = make_uint2(f32x2_to_f16x2(v3.x, v3.y), f32x2_to_f16x2(v3.z, v3.w));
        return;
    }
    for (int i = base; i < n4 && i < base + 4; ++i) {
        const float4 v = reinterpret_cast<const float4*>(in)[i];
        reinterpret_cast<uint2*>(out)[i] = make_uint2(f32x2_to_f16x2(v.x, v.y), f32x2_to_f16x2(v.z, v.w));
    }
}

// Native RDNA 3 (gfx1101) WMMA FP16 GEMM: Y[M, N] = X[M, K] * W[N, K]^T.
// Block tile: BM=64 (tokens), BN=64 (N), BK=32 (K); 4 Wave32s (128 threads), each wave computes 32x32 (2x2 WMMA tiles).
typedef _Float16 mix_h16 __attribute__((ext_vector_type(16)));
typedef float mix_f8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ mix_h16 mix_wmma_ld16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(mix_h16, ab);
}

__global__ void __launch_bounds__(128)
mix_f16_wmma_gemm_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64, BN = 64, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;  // 40 halfs = 80 bytes (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int sub = lane & 15;      // 0..15
    const int half = lane >> 4;     // 0 or 1

    const int wm = wave_id >> 1;    // 0 or 1 (covers 32 rows of M)
    const int wn = wave_id & 1;     // 0 or 1 (covers 32 cols of N)

    mix_f8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Loader mapping: 128 threads load 64x32 = 2048 halfs = 256 uint4s -> 2 uint4 loads/thread per matrix
    const int ld_col = (tid & 3) * 8;      // 0, 8, 16, 24
    const int ld_row0 = tid >> 2;          // 0..31
    const int ld_row1 = ld_row0 + 32;      // 32..63

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gm0 = m0 + ld_row0;
        const int gm1 = m0 + ld_row1;
        *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
            (gm0 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
            (gm1 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);

        const int gn0 = n0 + ld_row0;
        const int gn1 = n0 + ld_row1;
        *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
            (gn0 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
            (gn1 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);

        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 32 + sub][kk]);
            const mix_h16 b1 = mix_wmma_ld16(&sW[wn * 32 + 16 + sub][kk]);

            // Note: on gfx11 WMMA, c[2*v + half, sub] = sum_k a_lane[sub, k] * b_lane[col, k].
            // Wait: in v_wmma_f32_16x16x16_f16_w32(A, B, C), A's row = (2*v + half) and B's col = sub!
            // Specifically: lane l provides A[l & 15, 0..15] and B[l & 15, 0..15], and produces C[row = 2*v + (l>>4), col = l & 15].
            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
        }
#endif
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col = n0 + wn * 32 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// High-intensity 128x128x32 RDNA 3 WMMA FP16 GEMM (8 Wave32s = 256 threads, 2x4 WMMA tiles/wave, 20 KiB LDS)
__global__ void __launch_bounds__(256, 2)
mix_f16_wmma_gemm_128x128_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;  // 40 halfs = 80 bytes
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;

    const int wm = wave_id >> 1;    // 0..3 (covers 32 rows of M)
    const int wn = wave_id & 1;     // 0..1 (covers 64 cols of N)

    mix_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // 256 threads load 128x32 = 4096 halfs = 512 uint4s -> 2 uint4 loads/thread per matrix
    const int ld_col = (tid & 3) * 8;      // 0, 8, 16, 24
    const int ld_row0 = tid >> 2;          // 0..63
    const int ld_row1 = ld_row0 + 64;      // 64..127

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int gm0 = m0 + ld_row0;
        const int gm1 = m0 + ld_row1;
        *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
            (gm0 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
            (gm1 < M) ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);

        const int gn0 = n0 + ld_row0;
        const int gn1 = n0 + ld_row1;
        *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
            (gn0 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
            (gn1 < N) ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + k0 + ld_col) : make_uint4(0, 0, 0, 0);

        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 64 + sub][kk]);
            const mix_h16 b1 = mix_wmma_ld16(&sW[wn * 64 + 16 + sub][kk]);
            const mix_h16 b2 = mix_wmma_ld16(&sW[wn * 64 + 32 + sub][kk]);
            const mix_h16 b3 = mix_wmma_ld16(&sW[wn * 64 + 48 + sub][kk]);

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
        }
#endif
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 64 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// Software-pipelined 128x128x32 RDNA 3 WMMA FP16 GEMM (Wave 9B, STRATA_MIX_PF_WMMA_V2=1):
// Prefetches next K-tile into registers BEFORE the 16 WMMA ops to overlap VRAM/L2 latency with compute
// while preserving 20 KiB LDS (2 WG/CU occupancy) and bit-exact FP16 WMMA outputs.
__global__ void __launch_bounds__(256, 2)
mix_f16_wmma_gemm_128x128_v2_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 128, BN = 128, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];

    // L2-aware 2D tile swizzle (GROUP_M = 8): keeps W's 128xK strip hot in gfx1101's 4 MiB L2 across 8 M-tiles
    const int num_pid_n = static_cast<int>(gridDim.x);
    const int num_pid_m = static_cast<int>(gridDim.y);
    const int pid = static_cast<int>(blockIdx.y) * num_pid_n + static_cast<int>(blockIdx.x);
    constexpr int kGroupM = 8;
    const int num_pid_in_group = kGroupM * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * kGroupM;
    const int group_size_m = min(num_pid_m - first_pid_m, kGroupM);
    const int pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int m0 = pid_m * BM;
    const int n0 = pid_n * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = wave_id >> 1;
    const int wn = wave_id & 1;

    mix_f8 acc[2][4];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    const int ld_col = (tid & 3) * 8;
    const int ld_row0 = tid >> 2;
    const int ld_row1 = ld_row0 + 64;
    const int gm0 = m0 + ld_row0;
    const int gm1 = m0 + ld_row1;
    const int gn0 = n0 + ld_row0;
    const int gn1 = n0 + ld_row1;
    const bool vm0 = (gm0 < M);
    const bool vm1 = (gm1 < M);
    const bool vn0 = (gn0 < N);
    const bool vn1 = (gn1 < N);

    // Prologue: load tile k0 = 0 into LDS
    *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
        vm0 ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
        vm1 ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
        vn0 ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) =
        vn1 ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + ld_col) : make_uint4(0, 0, 0, 0);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        uint4 nx0 = make_uint4(0, 0, 0, 0), nx1 = make_uint4(0, 0, 0, 0);
        uint4 nw0 = make_uint4(0, 0, 0, 0), nw1 = make_uint4(0, 0, 0, 0);
        if (kn < K) {
            if (vm0) nx0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + kn + ld_col);
            if (vm1) nx1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + kn + ld_col);
            if (vn0) nw0 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + kn + ld_col);
            if (vn1) nw1 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn1) * K + kn + ld_col);
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 64 + sub][kk]);
            const mix_h16 b1 = mix_wmma_ld16(&sW[wn * 64 + 16 + sub][kk]);
            const mix_h16 b2 = mix_wmma_ld16(&sW[wn * 64 + 32 + sub][kk]);
            const mix_h16 b3 = mix_wmma_ld16(&sW[wn * 64 + 48 + sub][kk]);

            acc[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0][0]);
            acc[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, acc[0][1]);
            acc[0][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b2, acc[0][2]);
            acc[0][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b3, acc[0][3]);
            acc[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1][0]);
            acc[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, acc[1][1]);
            acc[1][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b2, acc[1][2]);
            acc[1][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b3, acc[1][3]);
        }
#endif
        if (kn < K) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) = nx0;
            *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) = nx1;
            *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) = nw0;
            *reinterpret_cast<uint4*>(&sW[ld_row1][ld_col]) = nw1;
            __syncthreads();
        }
    }

#pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int col = n0 + wn * 64 + ni * 16 + sub;
            if (col < N) {
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                    if (row < M) {
                        Y[static_cast<size_t>(row) * N + col] = acc[mi][ni][v];
                    }
                }
            }
        }
    }
}

// JartX/vllm WMMA v4 64x32 tile (128 threads = 4 Wave32s, 7.5 KiB LDS = up to 4-5 WG/CU, register-prefetched next K-tile).
// Eliminates 60-CU underfill & Tail Effect on small-N / small-M dense prefill shapes (hc_down, router, sh_gate/up, attn.k/v, 192K M=256).
__global__ void __launch_bounds__(128)
mix_f16_wmma_gemm_64x32_v2_kernel(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int M,
    int N,
    int K) {
    constexpr int BM = 64, BN = 32, BK = 32, PAD = 8;
    constexpr int STRIDE = BK + PAD;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[BN][STRIDE];

    const int m0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wm = wave_id >> 1;  // 0..1 (32 rows/wave)
    const int wn = wave_id & 1;   // 0..1 (16 cols/wave)

    mix_f8 acc[2];
    acc[0] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    acc[1] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int ld_col = (tid & 3) * 8;
    const int ld_row0 = tid >> 2;       // 0..31
    const int ld_row1 = ld_row0 + 32;   // 32..63
    const int gm0 = m0 + ld_row0;
    const int gm1 = m0 + ld_row1;
    const int gn0 = n0 + ld_row0;
    const bool vm0 = (gm0 < M);
    const bool vm1 = (gm1 < M);
    const bool vn0 = (gn0 < N);

    *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) =
        vm0 ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) =
        vm1 ? *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + ld_col) : make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) =
        vn0 ? *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + ld_col) : make_uint4(0, 0, 0, 0);
    __syncthreads();

    for (int k0 = 0; k0 < K; k0 += BK) {
        const int kn = k0 + BK;
        uint4 nx0 = make_uint4(0, 0, 0, 0), nx1 = make_uint4(0, 0, 0, 0);
        uint4 nw0 = make_uint4(0, 0, 0, 0);
        if (kn < K) {
            if (vm0) nx0 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm0) * K + kn + ld_col);
            if (vm1) nx1 = *reinterpret_cast<const uint4*>(X + static_cast<size_t>(gm1) * K + kn + ld_col);
            if (vn0) nw0 = *reinterpret_cast<const uint4*>(W + static_cast<size_t>(gn0) * K + kn + ld_col);
        }

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#pragma unroll
        for (int kk = 0; kk < BK; kk += 16) {
            const mix_h16 a0 = mix_wmma_ld16(&sX[wm * 32 + sub][kk]);
            const mix_h16 a1 = mix_wmma_ld16(&sX[wm * 32 + 16 + sub][kk]);
            const mix_h16 b0 = mix_wmma_ld16(&sW[wn * 16 + sub][kk]);
            acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, acc[0]);
            acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, acc[1]);
        }
#endif
        if (kn < K) {
            __syncthreads();
            *reinterpret_cast<uint4*>(&sX[ld_row0][ld_col]) = nx0;
            *reinterpret_cast<uint4*>(&sX[ld_row1][ld_col]) = nx1;
            *reinterpret_cast<uint4*>(&sW[ld_row0][ld_col]) = nw0;
            __syncthreads();
        }
    }

    const int col = n0 + wn * 16 + sub;
    if (col < N) {
#pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int row = m0 + wm * 32 + mi * 16 + 2 * v + half;
                if (row < M) {
                    Y[static_cast<size_t>(row) * N + col] = acc[mi][v];
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
mix_hc_norm_f32_f16_kernel(
    const float* __restrict__ h,
    const float* __restrict__ w,
    int hc,
    int D,
    float eps,
    float* __restrict__ hn_f32,
    uint16_t* __restrict__ hn_f16) {
    __shared__ float sh[8];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const size_t base = (static_cast<size_t>(blockIdx.x) * hc + blockIdx.y) * D;
    const float4* h4 = reinterpret_cast<const float4*>(h + base);
    const float4* w4 = reinterpret_cast<const float4*>(w + static_cast<size_t>(blockIdx.y) * D);
    float4* hn4 = reinterpret_cast<float4*>(hn_f32 + base);
    uint2* h16_4 = reinterpret_cast<uint2*>(hn_f16 + base);

    if (D == 2048) {
        const float4 v0 = h4[tid];
        const float4 v1 = h4[tid + 256];
        float ss = v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w
                 + v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
        ss = wave32_sum_dpp(ss);
        if (lane == 0) sh[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float ws = (lane < 8) ? sh[lane] : 0.0f;
            ws = wave32_sum_dpp(ws);
            if (lane == 0) sh[0] = ws;
        }
        __syncthreads();
        const float r = rsqrtf(sh[0] / 2048.0f + eps);
        const float4 w0 = w4[tid];
        const float4 w1 = w4[tid + 256];
        const float4 o0 = make_float4(v0.x * r * (1.0f + w0.x), v0.y * r * (1.0f + w0.y),
                                      v0.z * r * (1.0f + w0.z), v0.w * r * (1.0f + w0.w));
        const float4 o1 = make_float4(v1.x * r * (1.0f + w1.x), v1.y * r * (1.0f + w1.y),
                                      v1.z * r * (1.0f + w1.z), v1.w * r * (1.0f + w1.w));
        hn4[tid] = o0;
        hn4[tid + 256] = o1;
        h16_4[tid] = make_uint2(f32x2_to_f16x2(o0.x, o0.y), f32x2_to_f16x2(o0.z, o0.w));
        h16_4[tid + 256] = make_uint2(f32x2_to_f16x2(o1.x, o1.y), f32x2_to_f16x2(o1.z, o1.w));
        return;
    }

    const int d4 = D >> 2;
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 v = h4[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = wave32_sum_dpp(ss);
    if (lane == 0) sh[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float ws = (lane < 8) ? sh[lane] : 0.0f;
        ws = wave32_sum_dpp(ws);
        if (lane == 0) sh[0] = ws;
    }
    __syncthreads();
    const float r = rsqrtf(sh[0] / static_cast<float>(D) + eps);
    for (int i = tid; i < d4; i += 256) {
        const float4 v = h4[i];
        const float4 wv = w4[i];
        const float4 o = make_float4(v.x * r * (1.0f + wv.x), v.y * r * (1.0f + wv.y),
                                     v.z * r * (1.0f + wv.z), v.w * r * (1.0f + wv.w));
        hn4[i] = o;
        h16_4[i] = make_uint2(f32x2_to_f16x2(o.x, o.y), f32x2_to_f16x2(o.z, o.w));
    }
}

__global__ void __launch_bounds__(256)
mix_hc_down_act_f16_kernel(
    const float* __restrict__ t,
    uint16_t* __restrict__ t_f16,
    int total4,
    float inv_hc) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    const float4 v = reinterpret_cast<const float4*>(t)[i];
    const float x0 = v.x * inv_hc; const float y0 = x0 / (1.0f + __expf(-x0));
    const float x1 = v.y * inv_hc; const float y1 = x1 / (1.0f + __expf(-x1));
    const float x2 = v.z * inv_hc; const float y2 = x2 / (1.0f + __expf(-x2));
    const float x3 = v.w * inv_hc; const float y3 = x3 / (1.0f + __expf(-x3));
    reinterpret_cast<uint2*>(t_f16)[i] = make_uint2(f32x2_to_f16x2(y0, y1), f32x2_to_f16x2(y2, y3));
}

// Zero-atomic token-centric prefill MoE combine + shared MLP + HC inject (float4 vectorized, 0 spills, exact parity).
__global__ void __launch_bounds__(256)
mix_pf_moe_combine_hc_inject_kernel(
    float* __restrict__ h,
    const float* __restrict__ dn_out,
    const int32_t* __restrict__ tok_slots,
    const float* __restrict__ rw,
    const float* __restrict__ shared,
    const float* __restrict__ sg,
    const float* __restrict__ raw,
    int n,
    int top_k,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int D4 = D >> 2;
    const int tok = static_cast<int>(blockIdx.y);
    if (d4 >= D4 || tok >= n) return;

    float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
    const int base_k = tok * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int slot = tok_slots[base_k + k];
        const float w = rw[base_k + k];
        const float4 v = reinterpret_cast<const float4*>(dn_out + static_cast<size_t>(slot) * D)[d4];
        sx = fmaf(w, v.x, sx);
        sy = fmaf(w, v.y, sy);
        sz = fmaf(w, v.z, sz);
        sw = fmaf(w, v.w, sw);
    }
    const float g = 1.0f / (1.0f + __expf(-sg[tok]));
    const float4 sh = reinterpret_cast<const float4*>(shared + static_cast<size_t>(tok) * D)[d4];
    sx = fmaf(g, sh.x, sx);
    sy = fmaf(g, sh.y, sy);
    sz = fmaf(g, sh.z, sz);
    sw = fmaf(g, sh.w, sw);

    const float* raw_t = raw + static_cast<size_t>(tok) * hc;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    for (int c = 0; c < hc; ++c) {
        const float rc = raw_t[c];
        const float sc = 2.0f / (1.0f + __expf(-rc * inv_hc));
        float4* h4 = reinterpret_cast<float4*>(h + (static_cast<size_t>(tok) * hc + c) * D) + d4;
        float4 hv = *h4;
        hv.x = fmaf(sc, sx, hv.x);
        hv.y = fmaf(sc, sy, hv.y);
        hv.z = fmaf(sc, sz, hv.z);
        hv.w = fmaf(sc, sw, hv.w);
        *h4 = hv;
    }
}

__global__ void __launch_bounds__(256)
mix_bf16_to_f16_kernel(const uint16_t* __restrict__ in, uint16_t* __restrict__ out, int n4) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const uint2 b = reinterpret_cast<const uint2*>(in)[i];
    const float f0 = bf16_to_f32(static_cast<uint16_t>(b.x & 0xFFFFu));
    const float f1 = bf16_to_f32(static_cast<uint16_t>(b.x >> 16));
    const float f2 = bf16_to_f32(static_cast<uint16_t>(b.y & 0xFFFFu));
    const float f3 = bf16_to_f32(static_cast<uint16_t>(b.y >> 16));
    reinterpret_cast<uint2*>(out)[i] = make_uint2(f32x2_to_f16x2(f0, f1), f32x2_to_f16x2(f2, f3));
}

__global__ void __launch_bounds__(128)
moe_prefill_tasks_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const float* __restrict__ d_in,
    float* __restrict__ d_out,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int kChunk = 8;
    const Mix1PrefillTask tk = tasks[blockIdx.y];
    __shared__ float smem[4][kChunk][4];
    const int chunk_base = static_cast<int>(blockIdx.x) * kChunk;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[tk.expert];
    const size_t b0 = static_cast<size_t>(tk.offset);
    const int cnt = static_cast<int>(tk.count);

    if (cnt == 4) {
        const float* x_ptrs[4] = {
            d_in + (b0 + 0) * K, d_in + (b0 + 1) * K, d_in + (b0 + 2) * K, d_in + (b0 + 3) * K};
        float out_vals[4];
        dispatch_dedup_bits<4, kChunk, 4>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
        if (tid < kChunk) {
            d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
            d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
            d_out[(b0 + 2) * N_out + chunk_base + tid] = out_vals[2];
            d_out[(b0 + 3) * N_out + chunk_base + tid] = out_vals[3];
        }
    } else if (cnt == 3) {
        const float* x_ptrs[3] = {d_in + (b0 + 0) * K, d_in + (b0 + 1) * K, d_in + (b0 + 2) * K};
        float out_vals[3];
        dispatch_dedup_bits<4, kChunk, 3>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
        if (tid < kChunk) {
            d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
            d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
            d_out[(b0 + 2) * N_out + chunk_base + tid] = out_vals[2];
        }
    } else if (cnt == 2) {
        const float* x_ptrs[2] = {d_in + (b0 + 0) * K, d_in + (b0 + 1) * K};
        float out_vals[2];
        dispatch_dedup_bits<4, kChunk, 2>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
        if (tid < kChunk) {
            d_out[(b0 + 0) * N_out + chunk_base + tid] = out_vals[0];
            d_out[(b0 + 1) * N_out + chunk_base + tid] = out_vals[1];
        }
    } else {
        const float* x_ptrs[1] = {d_in + b0 * K};
        float out_vals[1];
        dispatch_dedup_bits<4, kChunk, 1>(desc, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
        if (tid < kChunk) {
            d_out[b0 * N_out + chunk_base + tid] = out_vals[0];
        }
    }
}

}  // namespace

void mix_mad1_dequant_to_f16_f32(
    const uint8_t* d_codes,
    const void* d_scale,
    uint16_t* d_w_f16,
    int N,
    int K,
    int bits,
    bool group_bf16_scale,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(N / 16), static_cast<unsigned>(K / kBlockK));
    if (group_bf16_scale) {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<2, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<3, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<4, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<5, true>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            default: break;
        }
    } else {
        switch (bits) {
            case 2: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<2, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 3: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<3, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 4: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<4, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            case 5: hipLaunchKernelGGL((mix_mad1_dequant_to_f16_kernel<5, false>), grid, dim3(32), 0, s, d_codes, d_scale, d_w_f16, K, mad_a, mad_b); break;
            default: break;
        }
    }
}

void mix_f32_to_f16_f32(const float* d_in, uint16_t* d_out, int n, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n4 = n >> 2;
    const int n16 = (n4 + 3) >> 2;
    hipLaunchKernelGGL(
        mix_f32_to_f16_kernel,
        dim3(static_cast<unsigned>((n16 + 255) / 256)),
        dim3(256),
        0, s,
        d_in, d_out, n4);
}

void mix_f16_wmma_gemm_f32(
    const uint16_t* d_x_f16,
    const uint16_t* d_w_f16,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (env_mix_wmma_64x32() && (N & 31) == 0 && (K & 31) == 0) {
        const int wg_128 = ((N + 127) / 128) * ((M + 127) / 128);
        // Dispatch 64x32 v4 tile whenever 128x128 underfills 60 CUs or hits the 61..95 WG Tail Effect band
        if (M < 128 || N < 128 || wg_128 < 96) {
            const dim3 grid(static_cast<unsigned>((N + 31) / 32), static_cast<unsigned>((M + 63) / 64));
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_64x32_v2_kernel,
                grid,
                dim3(128),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
            return;
        }
    }
    if (M >= 128 && N >= 128) {
        const dim3 grid(static_cast<unsigned>((N + 127) / 128), static_cast<unsigned>((M + 127) / 128));
        if (env_mix_pf_wmma_v2()) {
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_128x128_v2_kernel,
                grid,
                dim3(256),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
        } else {
            hipLaunchKernelGGL(
                mix_f16_wmma_gemm_128x128_kernel,
                grid,
                dim3(256),
                0, s,
                d_x_f16, d_w_f16, d_y_f32, M, N, K);
        }
        return;
    }
    const dim3 grid(static_cast<unsigned>((N + 63) / 64), static_cast<unsigned>((M + 63) / 64));
    hipLaunchKernelGGL(
        mix_f16_wmma_gemm_kernel,
        grid,
        dim3(128),
        0, s,
        d_x_f16, d_w_f16, d_y_f32, M, N, K);
}

void mix_hc_norm_f32_f16(
    const float* d_h,
    const float* d_w,
    int N,
    int hc,
    int D,
    float eps,
    float* d_hn_f32,
    uint16_t* d_hn_f16,
    void* stream) {
    if (N <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_hc_norm_f32_f16_kernel,
        dim3(static_cast<unsigned>(N), static_cast<unsigned>(hc)),
        dim3(256),
        0, s,
        d_h, d_w, hc, D, eps, d_hn_f32, d_hn_f16);
}

void mix_hc_down_act_f16(
    const float* d_t,
    uint16_t* d_t_f16,
    int N,
    int rank,
    int hc,
    void* stream) {
    const int total4 = (N * rank) >> 2;
    if (total4 <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_hc_down_act_f16_kernel,
        dim3(static_cast<unsigned>((total4 + 255) / 256)),
        dim3(256),
        0, s,
        d_t, d_t_f16, total4, 1.0f / static_cast<float>(hc));
}

void mix_pf_moe_combine_hc_inject_f32(
    float* d_h,
    const float* d_dn_out,
    const int32_t* d_tok_slots,
    const float* d_rw,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int n,
    int top_k,
    int hc,
    int D,
    void* stream) {
    if (n <= 0 || D <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    hipLaunchKernelGGL(
        mix_pf_moe_combine_hc_inject_kernel,
        dim3(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(n)),
        dim3(256),
        0, s,
        d_h, d_dn_out, d_tok_slots, d_rw, d_shared, d_sg, d_raw, n, top_k, hc, D);
}

void mix_bf16_to_f16_f32(const uint16_t* d_in, uint16_t* d_out, int n, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int n4 = n >> 2;
    hipLaunchKernelGGL(
        mix_bf16_to_f16_kernel,
        dim3(static_cast<unsigned>((n4 + 255) / 256)),
        dim3(256),
        0, s,
        d_in, d_out, n4);
}

void mix_mad1_moe_prefill_tasks_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const float* d_in,
    float* d_out,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (n_tasks <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_prefill_tasks_kernel,
        dim3(static_cast<unsigned>(N_out / 8), static_cast<unsigned>(n_tasks)),
        dim3(128),
        0, s,
        d_table, d_tasks, d_in, d_out, N_out, K, mad_a, mad_b);
}

void mix_moe_swiglu_fwht128_batch_f32(const float* d_gu, float* d_h_rot, int count, int n_ff, void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(count)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);
}

void mix_moe_swiglu_fwht128_batch_f16(const float* d_gu, uint16_t* d_h_rot_f16, int count, int n_ff, void* stream) {
    if (count <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        moe_swiglu_fwht128_f16_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(count)),
        dim3(32),
        0, s,
        d_gu, d_h_rot_f16, n_ff);
}

namespace {
__global__ void __launch_bounds__(128)
mix_quantize_i8_to_q4_indexed_kernel(
    const int8_t* __restrict__ i8_codes,
    const uint16_t* __restrict__ i8_scale_bf16,
    const int32_t* __restrict__ row_ids,
    uint8_t* __restrict__ q4_codes,
    uint16_t* __restrict__ q4_scale_bf16,
    int N_sub,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int dst_row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (dst_row >= N_sub) return;
    const int src_row = row_ids[dst_row];

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(i8_codes + static_cast<size_t>(src_row) * K);
    const uint16_t* row_si = i8_scale_bf16 + static_cast<size_t>(src_row) * nkb;
    uint32_t* row_q4_u32 = reinterpret_cast<uint32_t*>(q4_codes + static_cast<size_t>(dst_row) * (K >> 1));
    uint16_t* row_so = q4_scale_bf16 + static_cast<size_t>(dst_row) * nkb;

    auto quant_blk = [&](int blk) -> uint16_t {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);

        int a0 = c0 < 0 ? -static_cast<int>(c0) : static_cast<int>(c0);
        int a1 = c1 < 0 ? -static_cast<int>(c1) : static_cast<int>(c1);
        int a2 = c2 < 0 ? -static_cast<int>(c2) : static_cast<int>(c2);
        int a3 = c3 < 0 ? -static_cast<int>(c3) : static_cast<int>(c3);
        int m = max(max(a0, a1), max(a2, a3));
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            m = max(m, __shfl_xor(m, off, 32));
        }

        const float inv = (m > 0) ? (7.0f / static_cast<float>(m)) : 0.0f;
        if (lane == 0) {
            const float ns = bf16_to_f32(row_si[blk]) * (static_cast<float>(m) * (1.0f / 7.0f));
            row_so[blk] = f32_to_bf16_rn(ns);
        }
        const uint32_t n0 = quant_q4_nib(c0, inv);
        const uint32_t n1 = quant_q4_nib(c1, inv);
        const uint32_t n2 = quant_q4_nib(c2, inv);
        const uint32_t n3 = quant_q4_nib(c3, inv);
        return static_cast<uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
    };

    const int nkb2 = nkb >> 1;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint16_t lo = quant_blk(blk2 * 2);
        const uint16_t hi = quant_blk(blk2 * 2 + 1);
        row_q4_u32[blk2 * 32 + lane] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

__global__ void __launch_bounds__(32)
mix_remap_token_id_kernel(int32_t* __restrict__ d_arg, const int32_t* __restrict__ row_ids) {
    if (threadIdx.x == 0) {
        d_arg[0] = row_ids[d_arg[0]];
    }
}
}  // namespace

void mix_quantize_i8_to_q4_indexed_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    const int32_t* d_row_ids,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N_sub,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_sub + 3) / 4));
    hipLaunchKernelGGL(
        mix_quantize_i8_to_q4_indexed_kernel,
        grid,
        dim3(128),
        0, s,
        d_i8_codes, d_i8_scale_bf16, d_row_ids, d_q4_codes, d_q4_scale_bf16, N_sub, K);
}

void mix_remap_token_id_f32(int32_t* d_arg, const int32_t* d_row_ids, void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(mix_remap_token_id_kernel, dim3(1), dim3(32), 0, s, d_arg, d_row_ids);
}

namespace {
__global__ void __launch_bounds__(256)
mix_add_bcast_kernel(
    const float* __restrict__ h2,
    const float* __restrict__ e2,
    float* __restrict__ R,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int t = static_cast<int>(blockIdx.y);
    const float4 ev = reinterpret_cast<const float4*>(e2 + static_cast<size_t>(t) * D)[d4];
    const size_t t_base = static_cast<size_t>(t) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const size_t off = t_base + static_cast<size_t>(c) * D;
        const float4 hv = reinterpret_cast<const float4*>(h2 + off)[d4];
        reinterpret_cast<float4*>(R + off)[d4] = make_float4(hv.x + ev.x, hv.y + ev.y, hv.z + ev.z, hv.w + ev.w);
    }
}
}  // namespace

void mix_add_bcast_f32(
    const float* d_h2,
    const float* d_e2,
    float* d_R,
    int T,
    int hc,
    int D,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    hipLaunchKernelGGL(
        mix_add_bcast_kernel,
        dim3(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(T)),
        dim3(256),
        0, s,
        d_h2, d_e2, d_R, hc, D);
}

namespace {

__global__ void __launch_bounds__(256)
mix_lm_head_lora_stage1_f16_kernel(
    const uint16_t* __restrict__ A_f16,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int D) {
    const int r = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* a_row = A_f16 + static_cast<size_t>(r) * D;
    const float* x_row = x + static_cast<size_t>(t) * D;
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) {
        sum = fmaf(__half2float(__ushort_as_half(a_row[d])), x_row[d], sum);
    }
    // Wave32 reduction
    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum, 8, 32);
    sum += __shfl_xor(sum, 4, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    __shared__ float s_wave[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_wave[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_wave[w];
        z[t * R + r] = tot;
    }
}

template <int T_CONST>
__global__ void __launch_bounds__(256)
mix_lm_head_lora_stage2_f16_kernel(
    const uint16_t* __restrict__ B_f16,
    const float* __restrict__ z,
    float* __restrict__ logits,
    int V,
    int R,
    float eff_scale) {
    __shared__ float s_z[320];
    const int tid = static_cast<int>(threadIdx.x);
    const int tr = T_CONST * R;
    for (int i = tid; i < tr; i += 256) {
        s_z[i] = z[i];
    }
    __syncthreads();

    const int v = static_cast<int>(blockIdx.x) * 256 + tid;
    if (v >= V) return;

    const uint16_t* b_row = B_f16 + static_cast<size_t>(v) * R;
    float acc[T_CONST];
#pragma unroll
    for (int t = 0; t < T_CONST; ++t) acc[t] = 0.0f;

    for (int r = 0; r < R; ++r) {
        const float b = __half2float(__ushort_as_half(b_row[r]));
#pragma unroll
        for (int t = 0; t < T_CONST; ++t) {
            acc[t] = fmaf(b, s_z[t * R + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T_CONST; ++t) {
        logits[static_cast<size_t>(t) * V + v] = fmaf(eff_scale, acc[t], logits[static_cast<size_t>(t) * V + v]);
    }
}

__global__ void __launch_bounds__(256)
mix_gather_f16_rows_kernel(
    const uint16_t* __restrict__ src,
    const int32_t* __restrict__ ids,
    uint16_t* __restrict__ dst,
    int n_rows,
    int cols) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total = static_cast<size_t>(n_rows) * cols;
    if (idx >= total) return;
    const int r = static_cast<int>(idx / cols);
    const int c = static_cast<int>(idx % cols);
    const int src_r = ids[r];
    dst[idx] = src[static_cast<size_t>(src_r) * cols + c];
}

}  // namespace

void mix_lm_head_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_logits,
    int T,
    int V,
    int R,
    int D,
    float eff_scale,
    void* stream) {
    if (T <= 0 || T > 5 || R <= 0 || R > 64 || eff_scale == 0.0f) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_lm_head_lora_stage1_f16_kernel,
        dim3(static_cast<unsigned>(R), static_cast<unsigned>(T)),
        dim3(256),
        0, s,
        d_A_f16, d_x, d_z, R, D);
    const dim3 grid2(static_cast<unsigned>((V + 255) / 256));
    switch (T) {
        case 1:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<1>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 2:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<2>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 3:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<3>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 4:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<4>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        case 5:
            hipLaunchKernelGGL(mix_lm_head_lora_stage2_f16_kernel<5>, grid2, dim3(256), 0, s, d_B_f16, d_z, d_logits, V, R, eff_scale);
            break;
        default:
            break;
    }
}

void mix_gather_f16_rows_f32(
    const uint16_t* d_src,
    const int32_t* d_ids,
    uint16_t* d_dst,
    int n_rows,
    int cols,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    const size_t total = static_cast<size_t>(n_rows) * cols;
    const dim3 grid(static_cast<unsigned>((total + 255) / 256));
    hipLaunchKernelGGL(mix_gather_f16_rows_kernel, grid, dim3(256), 0, s, d_src, d_ids, d_dst, n_rows, cols);
}

namespace {

// Fast N=4 specialization for hc.inject (N=4, K=8192): reads X row ONCE and reuses across all 4 W rows (4x less VRAM traffic!).
__global__ void __launch_bounds__(256)
mix_bf16_gemm_n4_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int K) {
    const int m = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float4* x4 = reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K);
    const uint2* w0 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(0) * K);
    const uint2* w1 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(1) * K);
    const uint2* w2 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(2) * K);
    const uint2* w3 = reinterpret_cast<const uint2*>(W + static_cast<size_t>(3) * K);
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const float4 xv = x4[i];
        const uint2 b0 = w0[i];
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.x & 0xFFFFu)), xv.x, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.x >> 16)), xv.y, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.y & 0xFFFFu)), xv.z, s0);
        s0 = fmaf(bf16_to_f32(static_cast<uint16_t>(b0.y >> 16)), xv.w, s0);
        const uint2 b1 = w1[i];
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x & 0xFFFFu)), xv.x, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.x >> 16)), xv.y, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y & 0xFFFFu)), xv.z, s1);
        s1 = fmaf(bf16_to_f32(static_cast<uint16_t>(b1.y >> 16)), xv.w, s1);
        const uint2 b2 = w2[i];
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.x & 0xFFFFu)), xv.x, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.x >> 16)), xv.y, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.y & 0xFFFFu)), xv.z, s2);
        s2 = fmaf(bf16_to_f32(static_cast<uint16_t>(b2.y >> 16)), xv.w, s2);
        const uint2 b3 = w3[i];
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.x & 0xFFFFu)), xv.x, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.x >> 16)), xv.y, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.y & 0xFFFFu)), xv.z, s3);
        s3 = fmaf(bf16_to_f32(static_cast<uint16_t>(b3.y >> 16)), xv.w, s3);
    }
    s0 = wave32_sum_dpp(s0);
    s1 = wave32_sum_dpp(s1);
    s2 = wave32_sum_dpp(s2);
    s3 = wave32_sum_dpp(s3);
    __shared__ float sw[4][8];
    if (lane == 0) {
        sw[0][wid] = s0;
        sw[1][wid] = s1;
        sw[2][wid] = s2;
        sw[3][wid] = s3;
    }
    __syncthreads();
    if (tid < 4) {
        float tot = sw[tid][0] + sw[tid][1] + sw[tid][2] + sw[tid][3]
                  + sw[tid][4] + sw[tid][5] + sw[tid][6] + sw[tid][7];
        Y[static_cast<size_t>(m) * 4 + tid] = tot;
    }
}

__global__ void __launch_bounds__(256)
mix_bf16_gemm_small_n_kernel(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y,
    int N,
    int K) {
    const int m = static_cast<int>(blockIdx.x);
    const int n = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* w_row = W + static_cast<size_t>(n) * K;
    const float* x_row = X + static_cast<size_t>(m) * K;
    float sum = 0.0f;
    const int K4 = K >> 2;
    for (int i = tid; i < K4; i += 256) {
        const uint2 wb = reinterpret_cast<const uint2*>(w_row)[i];
        const float4 xv = reinterpret_cast<const float4*>(x_row)[i];
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x & 0xFFFFu)), xv.x, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.x >> 16)), xv.y, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y & 0xFFFFu)), xv.z, sum);
        sum = fmaf(bf16_to_f32(static_cast<uint16_t>(wb.y >> 16)), xv.w, sum);
    }
    sum += __shfl_xor(sum, 16, 32);
    sum += __shfl_xor(sum, 8, 32);
    sum += __shfl_xor(sum, 4, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 1, 32);
    __shared__ float s_w[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) s_w[wid] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += s_w[w];
        Y[static_cast<size_t>(m) * N + n] = tot;
    }
}

template <int B, int STRIDE = 136, bool SWIZZLE = false>
__device__ __forceinline__ void dequant_mad1_run16_to_lds(
    const uint8_t* __restrict__ codes,
    int row_base,
    int blk_k,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    int lane,
    uint16_t sW_wave[16][STRIDE]) {
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;
    const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;

    const int run_base = (row_base / kRunRows) * kRunRows;
    const int chunk_in_run = row_base - run_base;
    uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
    for (int m = kSpan - 1; m >= 1; --m) {
        const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
        const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
        w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
    }
    uint32_t w_pipe[4];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(row_base + p) * row_bytes + blk_byte_off, lane);
    }

    uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
    for (int m = 0; m < kSpan - 1; ++m) {
        const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
    }

#pragma unroll
    for (int r = 0; r < 16; ++r) {
        const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
        if (r + 4 < 16) {
            w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(row_base + r + 4) * row_bytes + blk_byte_off, lane);
        }
        s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
        s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
        s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
        s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

        const int dst_col = SWIZZLE ? ((lane * 4) ^ ((r & 7) << 4)) : (lane * 4);
        reinterpret_cast<uint2*>(&sW_wave[r][dst_col])[0] = make_uint2(
            f32x2_to_f16x2(mad1_decode_q(s0, mad_a, mad_b), mad1_decode_q(s1, mad_a, mad_b)),
            f32x2_to_f16x2(mad1_decode_q(s2, mad_a, mad_b), mad1_decode_q(s3, mad_a, mad_b)));
    }
}

__global__ void __launch_bounds__(128, 3)
mix_mad1_moe_prefill_wmma_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int BM = 32;
    constexpr int BN = 64;
    constexpr int STRIDE = 136;  // 128 halfs + 8 half pad (16-byte aligned, bank-conflict-free)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const Mix1PrefillTask tk = tasks[blockIdx.y];
    const Mix1ExpertDesc desc = table[tk.expert];
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;  // 0..3 (each wave owns 16 rows)
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    // Loader mapping for sX[32][128]: 128 threads -> 16 rows x 8 threads/row, 2 passes (r0=0..15, r1=16..31)
    const int x_row0 = tid >> 3;        // 0..15
    const int x_row1 = x_row0 + 16;     // 16..31
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        if (x_row0 < m_len) {
            const uint16_t* src = X_f16 + static_cast<size_t>(eo + x_row0) * K + k0 + x_col;
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col])     = *reinterpret_cast<const uint4*>(src);
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col + 8]) = *reinterpret_cast<const uint4*>(src + 8);
        } else {
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col])     = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sX[x_row0][x_col + 8]) = make_uint4(0, 0, 0, 0);
        }
        if (m_len > 16) {
            if (x_row1 < m_len) {
                const uint16_t* src = X_f16 + static_cast<size_t>(eo + x_row1) * K + k0 + x_col;
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col])     = *reinterpret_cast<const uint4*>(src);
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col + 8]) = *reinterpret_cast<const uint4*>(src + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[x_row1][x_col + 8]) = make_uint4(0, 0, 0, 0);
            }
        }

        switch (desc.bits) {
            case 2: dequant_mad1_run16_to_lds<2>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 3: dequant_mad1_run16_to_lds<3>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            default: dequant_mad1_run16_to_lds<4>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
        }
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (m_len > 16) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 b = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
            }
        }
#endif
        __syncthreads();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) {
                Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            }
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) {
                    Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
                }
            }
        }
    }
}

// Wave 9B: BM=64 variant of fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE Prefill.
// Cuts MAD1 weight VRAM loads + dequantization ALU work in HALF for experts with > 32 tokens.
__global__ void __launch_bounds__(128, 2)
mix_mad1_moe_prefill_wmma_bm64_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STRIDE = 136;
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const Mix1PrefillTask tk = tasks[blockIdx.y];
    const Mix1ExpertDesc desc = table[tk.expert];
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    const int x_row0 = tid >> 3;        // 0..15
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        auto load_strip = [&](int base_r) {
            const int r = base_r + x_row0;
            if (r < m_len) {
                const uint16_t* src = X_f16 + static_cast<size_t>(eo + r) * K + k0 + x_col;
                *reinterpret_cast<uint4*>(&sX[r][x_col])     = *reinterpret_cast<const uint4*>(src);
                *reinterpret_cast<uint4*>(&sX[r][x_col + 8]) = *reinterpret_cast<const uint4*>(src + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[r][x_col])     = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[r][x_col + 8]) = make_uint4(0, 0, 0, 0);
            }
        };
        load_strip(0);
        if (m_len > 16) load_strip(16);
        if (m_len > 32) load_strip(32);
        if (m_len > 48) load_strip(48);

        switch (desc.bits) {
            case 2: dequant_mad1_run16_to_lds<2>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            case 3: dequant_mad1_run16_to_lds<3>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
            default: dequant_mad1_run16_to_lds<4>(desc.codes, wave_row_base, blk_k, K, mad_a, mad_b, lane, sW[wave_id]); break;
        }
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        if (m_len > 48) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][kk]);
                const mix_h16 a3 = mix_wmma_ld16(&sX[48 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a3, b, acc3);
            }
        } else if (m_len > 32) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                const mix_h16 a2 = mix_wmma_ld16(&sX[32 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a2, b, acc2);
            }
        } else if (m_len > 16) {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                const mix_h16 a1 = mix_wmma_ld16(&sX[16 + sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc1);
            }
        } else {
#pragma unroll
            for (int kk = 0; kk < 128; kk += 16) {
                const mix_h16 b  = mix_wmma_ld16(&sW[wave_id][sub][kk]);
                const mix_h16 a0 = mix_wmma_ld16(&sX[sub][kk]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc0);
            }
        }
#endif
        __syncthreads();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
            }
            if (m_len > 32) {
                const int m2 = 32 + 2 * v + half;
                if (m2 < m_len) Y_f32[static_cast<size_t>(eo + m2) * N_out + col] = acc2[v] * sc;
            }
            if (m_len > 48) {
                const int m3 = 48 + 2 * v + half;
                if (m3 < m_len) Y_f32[static_cast<size_t>(eo + m3) * N_out + col] = acc3[v] * sc;
            }
        }
    }
}

// Wave 9C: Prefill router post-pass (softmax + top-K + shared-expert gate sigmoid) after WMMA logits[N, E].
// 1 Wave32 per token -> < 0.05 ms for N=2048 (replaces 442 ms scalar k_router GEMV).
__global__ void __launch_bounds__(32)
mix_router_topk_sg_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ x,
    const float* __restrict__ sgw,
    float* __restrict__ sg_out,
    int32_t* __restrict__ idx_out,
    float* __restrict__ w_out,
    int E,
    int D,
    int top_k,
    int norm_topk) {
    const int tok = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);

    // 1. Shared-expert gate: sg = sigmoid(dot(sgw, x[tok]))
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(tok) * D);
    const float4* s4 = reinterpret_cast<const float4*>(sgw);
    const int d4 = D >> 2;
    float sg_acc = 0.0f;
    for (int i = lane; i < d4; i += 32) {
        const float4 xv = x4[i];
        const float4 sv = s4[i];
        sg_acc = fmaf(xv.x, sv.x, sg_acc);
        sg_acc = fmaf(xv.y, sv.y, sg_acc);
        sg_acc = fmaf(xv.z, sv.z, sg_acc);
        sg_acc = fmaf(xv.w, sv.w, sg_acc);
    }
    sg_acc = wave32_sum_dpp(sg_acc);
    if (lane == 0) {
        sg_out[tok] = 1.0f / (1.0f + __expf(-sg_acc));
    }

    // 2. Softmax over E <= 256 logits (8 elements per lane)
    const float* row = logits + static_cast<size_t>(tok) * E;
    float p[8];
    float vmax = -1e30f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        const float v = (e < E) ? row[e] : -1e30f;
        p[i] = v;
        if (v > vmax) vmax = v;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        vmax = fmaxf(vmax, __shfl_xor(vmax, off, 32));
    }
    float esum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = i * 32 + lane;
        if (e < E) {
            p[i] = __expf(p[i] - vmax);
            esum += p[i];
        } else {
            p[i] = 0.0f;
        }
    }
    esum = wave32_sum_dpp(esum);
    const float inv_s = 1.0f / __shfl(esum, 0, 32);
#pragma unroll
    for (int i = 0; i < 8; ++i) p[i] *= inv_s;

    // 3. Exact Top-K selection (tie-break: smaller expert id wins)
    float chosen[16];
    int cidx[16];
    float csum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float bv = -1.0f;
        int bi = 0x7fffffff;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int e = i * 32 + lane;
            if (e < E && p[i] > bv) { bv = p[i]; bi = e; }
        }
        float mv = bv;
        int mi = bi;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float ov = __shfl_xor(mv, off, 32);
            const int oi = __shfl_xor(mi, off, 32);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        chosen[k] = mv;
        cidx[k] = mi;
        csum += mv;
        if ((mi & 31) == lane) p[mi >> 5] = -1.0f;
    }
    if (lane == 0) {
        int32_t* oidx = idx_out + static_cast<size_t>(tok) * top_k;
        float* ow = w_out + static_cast<size_t>(tok) * top_k;
        const float inv_c = norm_topk ? (1.0f / csum) : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            oidx[k] = cidx[k];
            ow[k] = chosen[k] * inv_c;
        }
    }
}

// Multi-layer GPU FP16 Dense LoRA Step A: z[t, r] = dot(A_f16[r, :], x[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_a_f16_kernel(
    const uint16_t* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R) return;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((K & 7) == 0) {
        const uint4* a8 = reinterpret_cast<const uint4*>(A + static_cast<size_t>(r) * K);
        const int k8 = K >> 3;
        for (int i = lane; i < k8; i += 32) {
            const uint4 w = a8[i];
            const __half2 h0 = *reinterpret_cast<const __half2*>(&w.x);
            const __half2 h1 = *reinterpret_cast<const __half2*>(&w.y);
            const __half2 h2 = *reinterpret_cast<const __half2*>(&w.z);
            const __half2 h3 = *reinterpret_cast<const __half2*>(&w.w);
            const float2 f0 = __half22float2(h0);
            const float2 f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2);
            const float2 f3 = __half22float2(h3);
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K);
                const float4 xa = x4[i * 2];
                const float4 xb = x4[i * 2 + 1];
                acc[t] = fmaf(f0.x, xa.x, acc[t]);
                acc[t] = fmaf(f0.y, xa.y, acc[t]);
                acc[t] = fmaf(f1.x, xa.z, acc[t]);
                acc[t] = fmaf(f1.y, xa.w, acc[t]);
                acc[t] = fmaf(f2.x, xb.x, acc[t]);
                acc[t] = fmaf(f2.y, xb.y, acc[t]);
                acc[t] = fmaf(f3.x, xb.z, acc[t]);
                acc[t] = fmaf(f3.y, xb.w, acc[t]);
            }
        }
    } else {
        const uint16_t* a_row = A + static_cast<size_t>(r) * K;
        for (int k = lane; k < K; k += 32) {
            const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[k]));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + k], acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) z[static_cast<size_t>(t) * R + r] = s;
    }
}

// Multi-layer GPU FP16 Dense LoRA Step B: y[t, n] += scale * dot(B_f16[n, :], z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_f16_kernel(
    const uint16_t* __restrict__ B,
    const float* __restrict__ z,
    float* __restrict__ y,
    int N,
    int R,
    float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;

    const uint16_t* brow = B + static_cast<size_t>(n) * R;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int r = lane; r < R; r += 32) {
        const __half h = *reinterpret_cast<const __half*>(&brow[r]);
        const float bw = __half2float(h);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Single-launch Fused MoE rank-2 FP16 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_down_r2_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, 2, n_ff]
    const uint16_t* __restrict__ B_exps,  // [n_exp, D, 2]
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    float scale) {
    __shared__ float s_z[2];
    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int e = top_ids[slot];

    // Wave 0 computes z[0], z[1] = A[e] @ (silu(gate) * up)
    if (tid < 32) {
        const int lane = tid;
        const float* gate_p = d_gu + static_cast<size_t>(slot) * (2 * n_ff);
        const float* up_p = gate_p + n_ff;
        const uint16_t* a0_p = A_exps + static_cast<size_t>(e) * (2 * n_ff);
        const uint16_t* a1_p = a0_p + n_ff;
        const int n4 = n_ff >> 2;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int i = lane; i < n4; i += 32) {
            const float4 g = reinterpret_cast<const float4*>(gate_p)[i];
            const float4 u = reinterpret_cast<const float4*>(up_p)[i];
            const float h0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            const float h1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            const float h2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
            const float h3 = (g.w / (1.0f + __expf(-g.w))) * u.w;

            const uint2 w0 = reinterpret_cast<const uint2*>(a0_p)[i];
            const float2 f0a = __half22float2(*reinterpret_cast<const __half2*>(&w0.x));
            const float2 f0b = __half22float2(*reinterpret_cast<const __half2*>(&w0.y));
            acc0 = fmaf(f0a.x, h0, acc0);
            acc0 = fmaf(f0a.y, h1, acc0);
            acc0 = fmaf(f0b.x, h2, acc0);
            acc0 = fmaf(f0b.y, h3, acc0);

            const uint2 w1 = reinterpret_cast<const uint2*>(a1_p)[i];
            const float2 f1a = __half22float2(*reinterpret_cast<const __half2*>(&w1.x));
            const float2 f1b = __half22float2(*reinterpret_cast<const __half2*>(&w1.y));
            acc1 = fmaf(f1a.x, h0, acc1);
            acc1 = fmaf(f1a.y, h1, acc1);
            acc1 = fmaf(f1b.x, h2, acc1);
            acc1 = fmaf(f1b.y, h3, acc1);
        }
        acc0 = wave32_sum_dpp(acc0);
        acc1 = wave32_sum_dpp(acc1);
        if (lane == 0) {
            s_z[0] = acc0 * scale;
            s_z[1] = acc1 * scale;
        }
    }
    __syncthreads();

    const float z0 = s_z[0];
    const float z1 = s_z[1];
    const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_exps + static_cast<size_t>(e) * (2 * D));
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    for (int d = tid; d < D; d += 256) {
        const uint32_t bv = b2[d];
        const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
        out[d] += fmaf(bf.x, z0, bf.y * z1);
    }
}

// Fused Stage-2 for paired dense LoRAs sharing the same z[T, R]:
//   blocks [0, blocks1):            out1[t, n] += scale1 * dot(B1[n, :], z[t, :])
//   blocks [blocks1, blocks1+b2):   out2[t, n] += scale2 * dot(B2[n, :], z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_pair_f16_kernel(
    const uint16_t* __restrict__ B1,
    const uint16_t* __restrict__ B2,
    const float* __restrict__ z,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int N1,
    int N2,
    int R,
    float scale1,
    float scale2,
    int blocks1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_first = (bx < blocks1);
    const int n = (is_first ? bx : (bx - blocks1)) * 4 + warp;
    const int N = is_first ? N1 : N2;
    if (n >= N) return;

    const uint16_t* B = is_first ? B1 : B2;
    float* y = is_first ? out1 : out2;
    const float scale = is_first ? scale1 : scale2;

    const uint16_t* brow = B + static_cast<size_t>(n) * R;
    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    for (int r = lane; r < R; r += 32) {
        const __half h = *reinterpret_cast<const __half*>(&brow[r]);
        const float bw = __half2float(h);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) y[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Single-launch Fused MoE general-rank (1 <= R <= 64) FP16 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_down_general_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, R, n_ff]
    const uint16_t* __restrict__ B_exps,  // [n_exp, D, R]
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    int R,
    float scale) {
    __shared__ alignas(16) float s_h[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const float* gate_p = d_gu + static_cast<size_t>(slot) * 2 * n_ff;
    const float* up_p = gate_p + n_ff;
    const uint16_t* A_e = A_exps + static_cast<size_t>(e) * R * n_ff;
    const bool nff_aligned4 = ((n_ff & 3) == 0);

    // Stage 1: tile silu(gate)*up into s_h[256] so activation is computed once across all R ranks.
    for (int k_base = 0; k_base < n_ff; k_base += 256) {
        const int tile_len = (k_base + 256 <= n_ff) ? 256 : (n_ff - k_base);
        if (tid < tile_len) {
            const float g = gate_p[k_base + tid];
            const float u = up_p[k_base + tid];
            s_h[tid] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            const uint16_t* a_row = A_e + static_cast<size_t>(r) * n_ff + k_base;
            float acc = 0.0f;
            if (tile_len == 256 && nff_aligned4) {
                const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                const float4* h4 = reinterpret_cast<const float4*>(s_h);
                for (int i = lane; i < 64; i += 32) {
                    const uint2 w = a2[i];
                    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float4 hv = h4[i];
                    acc = fmaf(fa.x, hv.x, acc);
                    acc = fmaf(fa.y, hv.y, acc);
                    acc = fmaf(fb.x, hv.z, acc);
                    acc = fmaf(fb.y, hv.w, acc);
                }
            } else {
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                    acc = fmaf(aw, s_h[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_down_tmp[slot, d] += dot(B[e, d, :], s_z[:])
    const uint16_t* B_e = B_exps + static_cast<size_t>(e) * D * R;
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    if ((R & 1) == 0) {
        const int r2 = R >> 1;
        for (int d = tid; d < D; d += 256) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_e + static_cast<size_t>(d) * R);
            float sum = 0.0f;
            for (int i = 0; i < r2; ++i) {
                const uint32_t bv = b2[i];
                const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                sum = fmaf(bf.x, s_z[i * 2], sum);
                sum = fmaf(bf.y, s_z[i * 2 + 1], sum);
            }
            out[d] += sum;
        }
    } else {
        for (int d = tid; d < D; d += 256) {
            const uint16_t* b_row = B_e + static_cast<size_t>(d) * R;
            float sum = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[d] += sum;
        }
    }
}

}  // namespace

void mix_bf16_gemm_small_n_f32(
    const uint16_t* d_w_bf16,
    const float* d_x_f32,
    float* d_y_f32,
    int M,
    int N,
    int K,
    void* stream) {
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (N == 4) {
        hipLaunchKernelGGL(
            mix_bf16_gemm_n4_kernel,
            dim3(static_cast<unsigned>(M)),
            dim3(256),
            0, s,
            d_w_bf16, d_x_f32, d_y_f32, K);
        return;
    }
    hipLaunchKernelGGL(
        mix_bf16_gemm_small_n_kernel,
        dim3(static_cast<unsigned>(M), static_cast<unsigned>(N)),
        dim3(256),
        0, s,
        d_w_bf16, d_x_f32, d_y_f32, N, K);
}

void mix_mad1_moe_prefill_wmma_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (n_tasks <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(N_out / 64), static_cast<unsigned>(n_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b);
}

void mix_mad1_moe_prefill_wmma_bm64_f32(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (n_tasks <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(N_out / 64), static_cast<unsigned>(n_tasks));
    hipLaunchKernelGGL(
        mix_mad1_moe_prefill_wmma_bm64_kernel,
        grid,
        dim3(128),
        0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b);
}

void mix_router_topk_sg_f32(
    const float* d_logits,
    const float* d_x,
    const float* d_sgw,
    float* d_sg,
    int32_t* d_idx,
    float* d_w,
    int N,
    int E,
    int D,
    int top_k,
    bool norm_topk,
    void* stream) {
    if (N <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_router_topk_sg_kernel,
        dim3(static_cast<unsigned>(N)),
        dim3(32),
        0, s,
        d_logits, d_x, d_sgw, d_sg, d_idx, d_w, E, D, top_k, norm_topk ? 1 : 0);
}

void mix_dense_lora_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B_f16,
    const float* d_x,
    float* d_z,
    float* d_y,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream) {
    if (T <= 0 || N_out <= 0 || R <= 0 || K_in <= 0 || scale == 0.0f) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const dim3 gb(static_cast<unsigned>((N_out + 3) / 4));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<1>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<1>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<2>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<2>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<3>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<3>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<4>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<4>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<5>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_f16_kernel<5>), gb, dim3(128), 0, s, d_B_f16, d_z, d_y, N_out, R, scale);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_add_f16_f32(
                    d_A_f16, d_B_f16,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_y + static_cast<size_t>(t) * N_out,
                    1, N_out, R, K_in, scale, stream);
            }
            break;
    }
}

void mix_moe_lora_down_r2_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    float scale,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || scale == 0.0f) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_r2_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp, n_ff, D, scale);
}

void mix_dense_lora_pair_shared_a_add_f16_f32(
    const uint16_t* d_A_f16,
    const uint16_t* d_B1_f16,
    const uint16_t* d_B2_f16,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream) {
    if (T <= 0 || R <= 0 || K_in <= 0 || !d_A_f16 || !d_x || !d_z) return;
    const bool do1 = (d_B1_f16 != nullptr && d_out1 != nullptr && N1_out > 0 && scale1 != 0.0f);
    const bool do2 = (d_B2_f16 != nullptr && d_out2 != nullptr && N2_out > 0 && scale2 != 0.0f);
    if (!do1 && !do2) return;
    if (do1 && !do2) {
        mix_dense_lora_add_f16_f32(d_A_f16, d_B1_f16, d_x, d_z, d_out1, T, N1_out, R, K_in, scale1, stream);
        return;
    }
    if (!do1 && do2) {
        mix_dense_lora_add_f16_f32(d_A_f16, d_B2_f16, d_x, d_z, d_out2, T, N2_out, R, K_in, scale2, stream);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const int blocks1 = (N1_out + 3) / 4;
    const int blocks2 = (N2_out + 3) / 4;
    const dim3 gb(static_cast<unsigned>(blocks1 + blocks2));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<1>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<1>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<2>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<2>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<3>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<3>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<4>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<4>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_f16_kernel<5>), ga, dim3(128), 0, s, d_A_f16, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_f16_kernel<5>), gb, dim3(128), 0, s,
                               d_B1_f16, d_B2_f16, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_pair_shared_a_add_f16_f32(
                    d_A_f16, d_B1_f16, d_B2_f16,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out1 + static_cast<size_t>(t) * N1_out,
                    d_out2 + static_cast<size_t>(t) * N2_out,
                    1, N1_out, N2_out, R, K_in, scale1, scale2, stream);
            }
            break;
    }
}

void mix_moe_lora_down_general_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_f16 || !d_B_exps_f16 || !d_gu || !d_top_ids || !d_down_tmp) return;
    if (R == 2 && (n_ff & 3) == 0) {
        mix_moe_lora_down_r2_add_f16_f32(
            d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp,
            T, top_k, n_ff, D, scale, stream);
        return;
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_general_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_gu, d_top_ids, d_down_tmp, n_ff, D, R, scale);
}


namespace {

struct MixLoraBatchParam {
    StrataMixLoraSlotArg slots[kMixLoraBatchMaxSlots];
    int n_slots;
};
static_assert(sizeof(MixLoraBatchParam) <= 1024,
              "MixLoraBatchParam must stay well within 4 KB HIP/CUDA kernel arg limit");

// Shared block-level fused Multi-LoRA GEMV core (256 threads = 8 Wave32s, 256 output rows/block).
// Loads input vector x into __shared__ LDS once per K-tile, skips slots where eff_scale == 0.0f,
// computes z_i = A_i @ x in FP32, and accumulates y += eff_scale_i * B_i @ z_i in FP32 before
// writing back to y_row once.
__device__ __forceinline__ void mix_lora_batch_gemv_block_device(
    const uint16_t* const A_ptrs[kMixLoraBatchMaxSlots],
    const uint16_t* const B_ptrs[kMixLoraBatchMaxSlots],
    const int ranks[kMixLoraBatchMaxSlots],
    const float scales[kMixLoraBatchMaxSlots],
    int n_slots,
    const float* __restrict__ x_row,
    float* __restrict__ y_row,
    int N_out,
    int K_in) {
    constexpr int kTileK = 256;
    constexpr int kMaxSmemZ = 1024;
    __shared__ alignas(16) float s_x[kTileK];
    __shared__ float s_z[kMaxSmemZ];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;

    int z_off[kMixLoraBatchMaxSlots];
    int total_rank = 0;
    for (int si = 0; si < n_slots; ++si) {
        if (scales[si] == 0.0f || !A_ptrs[si] || !B_ptrs[si] || ranks[si] <= 0) {
            z_off[si] = -1;
        } else {
            z_off[si] = total_rank;
            total_rank += ranks[si];
        }
    }
    if (total_rank == 0) return;

    const bool k_aligned4 = ((K_in & 3) == 0);
    float y_acc = 0.0f;

    if (total_rank <= kMaxSmemZ) {
        for (int i = tid; i < total_rank; i += 256) {
            s_z[i] = 0.0f;
        }
        __syncthreads();

        // Stage 1: load each K-tile of x into LDS once and compute z_i = A_i @ x for all active slots.
        for (int k_base = 0; k_base < K_in; k_base += kTileK) {
            const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
            if (tid < tile_len) {
                s_x[tid] = x_row[k_base + tid];
            }
            __syncthreads();

            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint16_t* A_base = A_ptrs[si];
                const bool a_aligned8 = k_aligned4 && ((reinterpret_cast<uintptr_t>(A_base) & 7u) == 0u);

                for (int r = wid; r < R; r += 8) {
                    const uint16_t* a_row = A_base + static_cast<size_t>(r) * K_in + k_base;
                    float dot = 0.0f;
                    if (tile_len == kTileK && a_aligned8) {
                        const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                        const float4* x4 = reinterpret_cast<const float4*>(s_x);
                        for (int i = lane; i < 64; i += 32) {
                            const uint2 w = a2[i];
                            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                            const float4 xv = x4[i];
                            dot = fmaf(fa.x, xv.x, dot);
                            dot = fmaf(fa.y, xv.y, dot);
                            dot = fmaf(fb.x, xv.z, dot);
                            dot = fmaf(fb.y, xv.w, dot);
                        }
                    } else {
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = wave32_sum_dpp(dot);
                    if (lane == 0) {
                        s_z[z0 + r] += dot;
                    }
                }
            }
            __syncthreads();
        }

        // Stage 2: accumulate y += eff_scale_i * (B_i @ z_i) in FP32 across all active slots, then write once.
        if (n < N_out) {
            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint16_t* b_row = B_ptrs[si] + static_cast<size_t>(n) * R;
                float slot_acc = 0.0f;
                if ((R & 1) == 0 && (reinterpret_cast<uintptr_t>(b_row) & 3u) == 0u) {
                    const int r2 = R >> 1;
                    const uint32_t* b2 = reinterpret_cast<const uint32_t*>(b_row);
                    for (int i = 0; i < r2; ++i) {
                        const uint32_t bv = b2[i];
                        const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                        slot_acc = fmaf(bf.x, s_z[z0 + i * 2], slot_acc);
                        slot_acc = fmaf(bf.y, s_z[z0 + i * 2 + 1], slot_acc);
                    }
                } else {
                    for (int r = 0; r < R; ++r) {
                        const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                        slot_acc = fmaf(bw, s_z[z0 + r], slot_acc);
                    }
                }
                y_acc = fmaf(scales[si], slot_acc, y_acc);
            }
            y_row[n] += y_acc;
        }
        return;
    }

    // Fallback when combined rank across slots exceeds kMaxSmemZ: process rank slices into s_z.
    for (int si = 0; si < n_slots; ++si) {
        if (z_off[si] < 0) continue;
        const int R = ranks[si];
        const uint16_t* A_base = A_ptrs[si];
        const uint16_t* B_base = B_ptrs[si];
        const bool a_aligned8 = k_aligned4 && ((reinterpret_cast<uintptr_t>(A_base) & 7u) == 0u);

        for (int r_base = 0; r_base < R; r_base += kMaxSmemZ) {
            const int r_len = (r_base + kMaxSmemZ <= R) ? kMaxSmemZ : (R - r_base);
            for (int i = tid; i < r_len; i += 256) {
                s_z[i] = 0.0f;
            }
            __syncthreads();

            for (int k_base = 0; k_base < K_in; k_base += kTileK) {
                const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
                if (tid < tile_len) {
                    s_x[tid] = x_row[k_base + tid];
                }
                __syncthreads();

                for (int r_loc = wid; r_loc < r_len; r_loc += 8) {
                    const uint16_t* a_row = A_base + static_cast<size_t>(r_base + r_loc) * K_in + k_base;
                    float dot = 0.0f;
                    if (tile_len == kTileK && a_aligned8) {
                        const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                        const float4* x4 = reinterpret_cast<const float4*>(s_x);
                        for (int i = lane; i < 64; i += 32) {
                            const uint2 w = a2[i];
                            const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                            const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                            const float4 xv = x4[i];
                            dot = fmaf(fa.x, xv.x, dot);
                            dot = fmaf(fa.y, xv.y, dot);
                            dot = fmaf(fb.x, xv.z, dot);
                            dot = fmaf(fb.y, xv.w, dot);
                        }
                    } else {
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = wave32_sum_dpp(dot);
                    if (lane == 0) {
                        s_z[r_loc] += dot;
                    }
                }
                __syncthreads();
            }

            if (n < N_out) {
                const uint16_t* b_row = B_base + static_cast<size_t>(n) * R + r_base;
                float chunk_acc = 0.0f;
                for (int r_loc = 0; r_loc < r_len; ++r_loc) {
                    const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r_loc]));
                    chunk_acc = fmaf(bw, s_z[r_loc], chunk_acc);
                }
                y_acc = fmaf(scales[si], chunk_acc, y_acc);
            }
            __syncthreads();
        }
    }
    if (n < N_out) {
        y_row[n] += y_acc;
    }
}

__global__ void __launch_bounds__(256)
mix_lora_batch_2d_f16_kernel(
    MixLoraBatchParam param,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int N_out,
    int K_in) {
    const int t = static_cast<int>(blockIdx.y);
    const float* x_row = d_x + static_cast<size_t>(t) * K_in;
    float* y_row = d_y + static_cast<size_t>(t) * N_out;

    const uint16_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint16_t* B_ptrs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        A_ptrs[si] = param.slots[si].A_f16;
        B_ptrs[si] = param.slots[si].B_f16;
        ranks[si] = param.slots[si].rank;
        scales[si] = param.slots[si].eff_scale;
    }

    mix_lora_batch_gemv_block_device(
        A_ptrs, B_ptrs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

__global__ void __launch_bounds__(256)
mix_lora_batch_3d_moe_f16_kernel(
    MixLoraBatchParam param,
    const float* __restrict__ d_x,
    const int32_t* __restrict__ d_top_ids,
    float* __restrict__ d_y,
    int top_k,
    int N_out,
    int K_in,
    int broadcast_x) {
    const int eslot = static_cast<int>(blockIdx.y);
    const int e = d_top_ids[eslot];
    if (e < 0) return;

    const int x_idx = broadcast_x ? (eslot / top_k) : eslot;
    const float* x_row = d_x + static_cast<size_t>(x_idx) * K_in;
    float* y_row = d_y + static_cast<size_t>(eslot) * N_out;

    const uint16_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint16_t* B_ptrs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        const StrataMixLoraSlotArg& s = param.slots[si];
        if (s.eff_scale == 0.0f || !s.A_f16 || !s.B_f16 || s.rank <= 0 || (s.n_exp > 0 && e >= s.n_exp)) {
            A_ptrs[si] = nullptr;
            B_ptrs[si] = nullptr;
            ranks[si] = 0;
            scales[si] = 0.0f;
        } else {
            A_ptrs[si] = s.A_f16 + static_cast<size_t>(e) * static_cast<size_t>(s.rank) * static_cast<size_t>(K_in);
            B_ptrs[si] = s.B_f16 + static_cast<size_t>(e) * static_cast<size_t>(N_out) * static_cast<size_t>(s.rank);
            ranks[si] = s.rank;
            scales[si] = s.eff_scale;
        }
    }

    mix_lora_batch_gemv_block_device(
        A_ptrs, B_ptrs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

}  // namespace

void launch_mix_lora_batch_2d_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream) {
    if (!slots || n_slots <= 0 || !d_x || !d_y || T <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(T));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchParam param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_f16 && param.slots[i].B_f16 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_2d_f16_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_y, N_out, K_in);
    }
}

void launch_mix_lora_batch_3d_moe_f16(
    const StrataMixLoraSlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x) {
    const int n_eslots = T * top_k;
    if (!slots || n_slots <= 0 || !d_x || !d_top_ids || !d_y || n_eslots <= 0 || top_k <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(n_eslots));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchParam param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_f16 && param.slots[i].B_f16 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_3d_moe_f16_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_top_ids, d_y, top_k, N_out, K_in, broadcast_x ? 1 : 0);
    }
}


namespace {

// Q8_0 block layout: 32 elements per 34-byte block (uint16_t d_f16 at offset 0, int8_t qs[32] at offset 2).
__device__ __forceinline__ float q8_0_load_scale(const uint8_t* __restrict__ bp) {
    uint16_t d_bits;
    __builtin_memcpy(&d_bits, bp, sizeof(uint16_t));
    return __half2float(*reinterpret_cast<const __half*>(&d_bits));
}

__device__ __forceinline__ float q8_0_dequant_elem(const uint8_t* __restrict__ base, size_t idx) {
    const uint8_t* bp = base + (idx >> 5) * 34u;
    const float d = q8_0_load_scale(bp);
    const int8_t q = static_cast<int8_t>(bp[2u + (idx & 31u)]);
    return d * static_cast<float>(q);
}

struct MixLoraBatchQ8Param {
    StrataMixLoraQ8SlotArg slots[kMixLoraBatchMaxSlots];
    int n_slots;
};
static_assert(sizeof(MixLoraBatchQ8Param) <= 1024,
              "MixLoraBatchQ8Param must stay well within 4 KB HIP/CUDA kernel arg limit");

__device__ __forceinline__ float mix_lora_batch_q8_wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__)
    return wave32_sum_dpp(v);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
#endif
}

// Shared block-level fused Multi-LoRA Q8_0 GEMV core (256 threads = 8 Wave32s, 256 output rows/block).
// Loads input vector x into __shared__ LDS once per K-tile, skips slots where eff_scale == 0.0f,
// computes z_i = A_i_q8 @ x in FP32, and accumulates y += eff_scale_i * B_i_q8 @ z_i in FP32 before
// writing back to y_row once.
__device__ __forceinline__ void mix_lora_batch_q8_0_gemv_block_device(
    const uint8_t* const A_ptrs[kMixLoraBatchMaxSlots],
    const uint8_t* const B_ptrs[kMixLoraBatchMaxSlots],
    const size_t A_elem_offs[kMixLoraBatchMaxSlots],
    const size_t B_elem_offs[kMixLoraBatchMaxSlots],
    const int ranks[kMixLoraBatchMaxSlots],
    const float scales[kMixLoraBatchMaxSlots],
    int n_slots,
    const float* __restrict__ x_row,
    float* __restrict__ y_row,
    int N_out,
    int K_in) {
    constexpr int kTileK = 256;
    constexpr int kMaxSmemZ = 1024;
    __shared__ alignas(16) float s_x[kTileK];
    __shared__ float s_z[kMaxSmemZ];

    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;

    int z_off[kMixLoraBatchMaxSlots];
    int total_rank = 0;
    for (int si = 0; si < n_slots; ++si) {
        if (scales[si] == 0.0f || !A_ptrs[si] || !B_ptrs[si] || ranks[si] <= 0) {
            z_off[si] = -1;
        } else {
            z_off[si] = total_rank;
            total_rank += ranks[si];
        }
    }
    if (total_rank == 0) return;

    const bool k_aligned32 = ((K_in & 31) == 0);
    const size_t k_blks = static_cast<size_t>(K_in >> 5);
    float y_acc = 0.0f;

    if (total_rank <= kMaxSmemZ) {
        for (int i = tid; i < total_rank; i += 256) {
            s_z[i] = 0.0f;
        }
        __syncthreads();

        // Stage 1: load each K-tile of x into LDS once and compute z_i = A_i_q8 @ x for all active slots.
        for (int k_base = 0; k_base < K_in; k_base += kTileK) {
            const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
            if (tid < tile_len) {
                s_x[tid] = x_row[k_base + tid];
            }
            __syncthreads();

            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint8_t* A_base = A_ptrs[si];
                const size_t a_elem_off = A_elem_offs[si];

                for (int r = wid; r < R; r += 8) {
                    float dot = 0.0f;
                    if (k_aligned32) {
                        const int tile_blks = tile_len >> 5;
                        const uint8_t* a_tile = A_base +
                            ((a_elem_off >> 5) + static_cast<size_t>(r) * k_blks + static_cast<size_t>(k_base >> 5)) * 34u;
                        for (int b = 0; b < tile_blks; ++b) {
                            const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                            dot = fmaf(aw, s_x[(b << 5) + lane], dot);
                        }
                    } else {
                        const size_t row_elem_base =
                            a_elem_off + static_cast<size_t>(r) * static_cast<size_t>(K_in) + static_cast<size_t>(k_base);
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = q8_0_dequant_elem(A_base, row_elem_base + static_cast<size_t>(j));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = mix_lora_batch_q8_wave32_sum(dot);
                    if (lane == 0) {
                        s_z[z0 + r] += dot;
                    }
                }
            }
            __syncthreads();
        }

        // Stage 2: accumulate y += eff_scale_i * (B_i_q8 @ z_i) in FP32 across all active slots, then write once.
        if (n < N_out) {
            for (int si = 0; si < n_slots; ++si) {
                if (z_off[si] < 0) continue;
                const int R = ranks[si];
                const int z0 = z_off[si];
                const uint8_t* B_base = B_ptrs[si];
                const size_t b_elem_off = B_elem_offs[si];
                float slot_acc = 0.0f;
                if ((R & 31) == 0) {
                    const int r_blks = R >> 5;
                    const uint8_t* b_row = B_base +
                        ((b_elem_off >> 5) + static_cast<size_t>(n) * static_cast<size_t>(r_blks)) * 34u;
                    for (int b = 0; b < r_blks; ++b) {
                        const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                        const float d = q8_0_load_scale(bp);
                        float blk_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            blk_acc = fmaf(
                                static_cast<float>(static_cast<int8_t>(bp[2 + i])),
                                s_z[z0 + (b << 5) + i],
                                blk_acc);
                        }
                        slot_acc = fmaf(d, blk_acc, slot_acc);
                    }
                } else {
                    const size_t row_elem_base = b_elem_off + static_cast<size_t>(n) * static_cast<size_t>(R);
                    size_t cur_blk = ~static_cast<size_t>(0);
                    float cur_d = 0.0f;
                    const uint8_t* cur_bp = nullptr;
                    for (int r = 0; r < R; ++r) {
                        const size_t idx = row_elem_base + static_cast<size_t>(r);
                        const size_t blk = idx >> 5;
                        if (blk != cur_blk) {
                            cur_blk = blk;
                            cur_bp = B_base + blk * 34u;
                            cur_d = q8_0_load_scale(cur_bp);
                        }
                        const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                        slot_acc = fmaf(bw, s_z[z0 + r], slot_acc);
                    }
                }
                y_acc = fmaf(scales[si], slot_acc, y_acc);
            }
            y_row[n] += y_acc;
        }
        return;
    }

    // Fallback when combined rank across slots exceeds kMaxSmemZ: process rank slices into s_z.
    for (int si = 0; si < n_slots; ++si) {
        if (z_off[si] < 0) continue;
        const int R = ranks[si];
        const uint8_t* A_base = A_ptrs[si];
        const uint8_t* B_base = B_ptrs[si];
        const size_t a_elem_off = A_elem_offs[si];
        const size_t b_elem_off = B_elem_offs[si];

        for (int r_base = 0; r_base < R; r_base += kMaxSmemZ) {
            const int r_len = (r_base + kMaxSmemZ <= R) ? kMaxSmemZ : (R - r_base);
            for (int i = tid; i < r_len; i += 256) {
                s_z[i] = 0.0f;
            }
            __syncthreads();

            for (int k_base = 0; k_base < K_in; k_base += kTileK) {
                const int tile_len = (k_base + kTileK <= K_in) ? kTileK : (K_in - k_base);
                if (tid < tile_len) {
                    s_x[tid] = x_row[k_base + tid];
                }
                __syncthreads();

                for (int r_loc = wid; r_loc < r_len; r_loc += 8) {
                    const int r = r_base + r_loc;
                    float dot = 0.0f;
                    if (k_aligned32) {
                        const int tile_blks = tile_len >> 5;
                        const uint8_t* a_tile = A_base +
                            ((a_elem_off >> 5) + static_cast<size_t>(r) * k_blks + static_cast<size_t>(k_base >> 5)) * 34u;
                        for (int b = 0; b < tile_blks; ++b) {
                            const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                            dot = fmaf(aw, s_x[(b << 5) + lane], dot);
                        }
                    } else {
                        const size_t row_elem_base =
                            a_elem_off + static_cast<size_t>(r) * static_cast<size_t>(K_in) + static_cast<size_t>(k_base);
                        for (int j = lane; j < tile_len; j += 32) {
                            const float aw = q8_0_dequant_elem(A_base, row_elem_base + static_cast<size_t>(j));
                            dot = fmaf(aw, s_x[j], dot);
                        }
                    }
                    dot = mix_lora_batch_q8_wave32_sum(dot);
                    if (lane == 0) {
                        s_z[r_loc] += dot;
                    }
                }
                __syncthreads();
            }

            if (n < N_out) {
                float chunk_acc = 0.0f;
                if ((R & 31) == 0) {
                    const int r_blks = R >> 5;
                    const int b_start = r_base >> 5;
                    const int b_len = r_len >> 5;
                    const uint8_t* b_row = B_base +
                        ((b_elem_off >> 5) + static_cast<size_t>(n) * static_cast<size_t>(r_blks) + static_cast<size_t>(b_start)) * 34u;
                    for (int b = 0; b < b_len; ++b) {
                        const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                        const float d = q8_0_load_scale(bp);
                        float blk_acc = 0.0f;
#pragma unroll
                        for (int i = 0; i < 32; ++i) {
                            blk_acc = fmaf(
                                static_cast<float>(static_cast<int8_t>(bp[2 + i])),
                                s_z[(b << 5) + i],
                                blk_acc);
                        }
                        chunk_acc = fmaf(d, blk_acc, chunk_acc);
                    }
                } else {
                    const size_t row_elem_base =
                        b_elem_off + static_cast<size_t>(n) * static_cast<size_t>(R) + static_cast<size_t>(r_base);
                    size_t cur_blk = ~static_cast<size_t>(0);
                    float cur_d = 0.0f;
                    const uint8_t* cur_bp = nullptr;
                    for (int r_loc = 0; r_loc < r_len; ++r_loc) {
                        const size_t idx = row_elem_base + static_cast<size_t>(r_loc);
                        const size_t blk = idx >> 5;
                        if (blk != cur_blk) {
                            cur_blk = blk;
                            cur_bp = B_base + blk * 34u;
                            cur_d = q8_0_load_scale(cur_bp);
                        }
                        const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                        chunk_acc = fmaf(bw, s_z[r_loc], chunk_acc);
                    }
                }
                y_acc = fmaf(scales[si], chunk_acc, y_acc);
            }
            __syncthreads();
        }
    }
    if (n < N_out) {
        y_row[n] += y_acc;
    }
}

__global__ void __launch_bounds__(256)
mix_lora_batch_2d_q8_0_kernel(
    MixLoraBatchQ8Param param,
    const float* __restrict__ d_x,
    float* __restrict__ d_y,
    int N_out,
    int K_in) {
    const int t = static_cast<int>(blockIdx.y);
    const float* x_row = d_x + static_cast<size_t>(t) * K_in;
    float* y_row = d_y + static_cast<size_t>(t) * N_out;

    const uint8_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint8_t* B_ptrs[kMixLoraBatchMaxSlots];
    size_t A_elem_offs[kMixLoraBatchMaxSlots];
    size_t B_elem_offs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        A_ptrs[si] = static_cast<const uint8_t*>(param.slots[si].A_q8);
        B_ptrs[si] = static_cast<const uint8_t*>(param.slots[si].B_q8);
        A_elem_offs[si] = 0;
        B_elem_offs[si] = 0;
        ranks[si] = param.slots[si].rank;
        scales[si] = param.slots[si].eff_scale;
    }

    mix_lora_batch_q8_0_gemv_block_device(
        A_ptrs, B_ptrs, A_elem_offs, B_elem_offs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

__global__ void __launch_bounds__(256)
mix_lora_batch_3d_moe_q8_0_kernel(
    MixLoraBatchQ8Param param,
    const float* __restrict__ d_x,
    const int32_t* __restrict__ d_top_ids,
    float* __restrict__ d_y,
    int top_k,
    int N_out,
    int K_in,
    int broadcast_x,
    int y_stride,
    int y_col_offset) {
    const int eslot = static_cast<int>(blockIdx.y);
    const int e = d_top_ids[eslot];
    if (e < 0) return;

    const int x_idx = broadcast_x ? (eslot / top_k) : eslot;
    const float* x_row = d_x + static_cast<size_t>(x_idx) * static_cast<size_t>(K_in);
    const int eff_y_stride = (y_stride > 0) ? y_stride : N_out;
    float* y_row = d_y + static_cast<size_t>(eslot) * static_cast<size_t>(eff_y_stride) + y_col_offset;

    const uint8_t* A_ptrs[kMixLoraBatchMaxSlots];
    const uint8_t* B_ptrs[kMixLoraBatchMaxSlots];
    size_t A_elem_offs[kMixLoraBatchMaxSlots];
    size_t B_elem_offs[kMixLoraBatchMaxSlots];
    int ranks[kMixLoraBatchMaxSlots];
    float scales[kMixLoraBatchMaxSlots];
    for (int si = 0; si < param.n_slots; ++si) {
        const StrataMixLoraQ8SlotArg& s = param.slots[si];
        if (s.eff_scale == 0.0f || !s.A_q8 || !s.B_q8 || s.rank <= 0 || (s.n_exp > 0 && e >= s.n_exp)) {
            A_ptrs[si] = nullptr;
            B_ptrs[si] = nullptr;
            A_elem_offs[si] = 0;
            B_elem_offs[si] = 0;
            ranks[si] = 0;
            scales[si] = 0.0f;
        } else {
            A_ptrs[si] = static_cast<const uint8_t*>(s.A_q8);
            B_ptrs[si] = static_cast<const uint8_t*>(s.B_q8);
            A_elem_offs[si] = static_cast<size_t>(e) * static_cast<size_t>(s.rank) * static_cast<size_t>(K_in);
            B_elem_offs[si] = static_cast<size_t>(e) * static_cast<size_t>(N_out) * static_cast<size_t>(s.rank);
            ranks[si] = s.rank;
            scales[si] = s.eff_scale;
        }
    }

    mix_lora_batch_q8_0_gemv_block_device(
        A_ptrs, B_ptrs, A_elem_offs, B_elem_offs, ranks, scales, param.n_slots, x_row, y_row, N_out, K_in);
}

// Native Q8_0 Dense LoRA Stage 1: z[t, r] = dot(dequant_q8(A[r, :]), x[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_a_q8_0_kernel(
    const uint8_t* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ z,
    int R,
    int K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 4 + warp;
    if (r >= R) return;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((K & 31) == 0) {
        const int n_blk = K >> 5;
        const uint8_t* a_row = A + static_cast<size_t>(r) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = a_row + static_cast<size_t>(b) * 34u;
            const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(r) * K;
        for (int k = lane; k < K; k += 32) {
            const float aw = q8_0_dequant_elem(A, row_base + static_cast<size_t>(k));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(aw, x[static_cast<size_t>(t) * K + k], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) z[static_cast<size_t>(t) * R + r] = s;
    }
}

// Native Q8_0 Dense LoRA Stage 2: out[t, n] += scale * dot(dequant_q8(B[n, :]), z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_q8_0_kernel(
    const uint8_t* __restrict__ B,
    const float* __restrict__ z,
    float* __restrict__ out,
    int N,
    int R,
    float scale) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 4 + warp;
    if (n >= N) return;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((R & 31) == 0) {
        const int n_blk = R >> 5;
        const uint8_t* b_row = B + static_cast<size_t>(n) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
            const float bw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(n) * R;
        for (int r = lane; r < R; r += 32) {
            const float bw = q8_0_dequant_elem(B, row_base + static_cast<size_t>(r));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Fused Stage-2 for paired Q8_0 dense LoRAs sharing the same z[T, R]:
//   blocks [0, blocks1):          out1[t, n] += scale1 * dot(dequant_q8(B1[n, :]), z[t, :])
//   blocks [blocks1, blocks1+b2): out2[t, n] += scale2 * dot(dequant_q8(B2[n, :]), z[t, :])
template <int T>
__global__ void __launch_bounds__(128)
mix_dense_lora_b_pair_q8_0_kernel(
    const uint8_t* __restrict__ B1,
    const uint8_t* __restrict__ B2,
    const float* __restrict__ z,
    float* __restrict__ out1,
    float* __restrict__ out2,
    int N1,
    int N2,
    int R,
    float scale1,
    float scale2,
    int blocks1) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bx = static_cast<int>(blockIdx.x);
    const bool is_first = (bx < blocks1);
    const int n = (is_first ? bx : (bx - blocks1)) * 4 + warp;
    const int N = is_first ? N1 : N2;
    if (n >= N) return;

    const uint8_t* B = is_first ? B1 : B2;
    float* out = is_first ? out1 : out2;
    const float scale = is_first ? scale1 : scale2;

    float acc[T];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t] = 0.0f;

    if ((R & 31) == 0) {
        const int n_blk = R >> 5;
        const uint8_t* b_row = B + static_cast<size_t>(n) * static_cast<size_t>(n_blk) * 34u;
        for (int b = 0; b < n_blk; ++b) {
            const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
            const float bw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
            const int col = (b << 5) + lane;
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + col], acc[t]);
            }
        }
    } else {
        const size_t row_base = static_cast<size_t>(n) * R;
        for (int r = lane; r < R; r += 32) {
            const float bw = q8_0_dequant_elem(B, row_base + static_cast<size_t>(r));
#pragma unroll
            for (int t = 0; t < T; ++t) {
                acc[t] = fmaf(bw, z[static_cast<size_t>(t) * R + r], acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float s = wave32_sum_dpp(acc[t]);
        if (lane == 0) out[static_cast<size_t>(t) * N + n] += scale * s;
    }
}

// Single-launch Fused MoE gate/up FP16 LoRA add (1 <= R <= 64) into d_gu[slot, (is_up ? n_ff : 0) .. +n_ff-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_gate_up_add_f16_kernel(
    const uint16_t* __restrict__ A_exps,  // [n_exp, R, D]
    const uint16_t* __restrict__ B_exps,  // [n_exp, n_ff, R]
    const float* __restrict__ d_x,        // [T, D]
    const int32_t* __restrict__ top_ids,  // [T * top_k]
    float* __restrict__ d_gu,             // [T * top_k, 2 * n_ff]
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    int is_up) {
    __shared__ alignas(16) float s_x[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const int t = slot / top_k;
    const float* x_p = d_x + static_cast<size_t>(t) * D;
    const uint16_t* A_e = A_exps + static_cast<size_t>(e) * static_cast<size_t>(R) * D;
    const bool a_aligned8 = ((D & 3) == 0) && ((reinterpret_cast<uintptr_t>(A_e) & 7u) == 0u);

    // Stage 1: tile x[t, :] into s_x[256] once across all R ranks.
    for (int k_base = 0; k_base < D; k_base += 256) {
        const int tile_len = (k_base + 256 <= D) ? 256 : (D - k_base);
        if (tid < tile_len) {
            s_x[tid] = x_p[k_base + tid];
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            const uint16_t* a_row = A_e + static_cast<size_t>(r) * D + k_base;
            float acc = 0.0f;
            if (tile_len == 256 && a_aligned8) {
                const uint2* a2 = reinterpret_cast<const uint2*>(a_row);
                const float4* x4 = reinterpret_cast<const float4*>(s_x);
                for (int i = lane; i < 64; i += 32) {
                    const uint2 w = a2[i];
                    const float2 fa = __half22float2(*reinterpret_cast<const __half2*>(&w.x));
                    const float2 fb = __half22float2(*reinterpret_cast<const __half2*>(&w.y));
                    const float4 xv = x4[i];
                    acc = fmaf(fa.x, xv.x, acc);
                    acc = fmaf(fa.y, xv.y, acc);
                    acc = fmaf(fb.x, xv.z, acc);
                    acc = fmaf(fb.y, xv.w, acc);
                }
            } else {
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = __half2float(*reinterpret_cast<const __half*>(&a_row[j]));
                    acc = fmaf(aw, s_x[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_gu[slot, (is_up ? n_ff : 0) + j] += dot(B[e, j, :], s_z[:])
    const uint16_t* B_e = B_exps + static_cast<size_t>(e) * static_cast<size_t>(n_ff) * R;
    float* out = d_gu + static_cast<size_t>(slot) * 2 * n_ff + (is_up ? n_ff : 0);
    if ((R & 1) == 0 && (reinterpret_cast<uintptr_t>(B_e) & 3u) == 0u) {
        const int r2 = R >> 1;
        for (int j = tid; j < n_ff; j += 256) {
            const uint32_t* b2 = reinterpret_cast<const uint32_t*>(B_e + static_cast<size_t>(j) * R);
            float sum = 0.0f;
            for (int i = 0; i < r2; ++i) {
                const uint32_t bv = b2[i];
                const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bv));
                sum = fmaf(bf.x, s_z[i * 2], sum);
                sum = fmaf(bf.y, s_z[i * 2 + 1], sum);
            }
            out[j] += sum;
        }
    } else {
        for (int j = tid; j < n_ff; j += 256) {
            const uint16_t* b_row = B_e + static_cast<size_t>(j) * R;
            float sum = 0.0f;
            for (int r = 0; r < R; ++r) {
                const float bw = __half2float(*reinterpret_cast<const __half*>(&b_row[r]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[j] += sum;
        }
    }
}

// Single-launch Fused MoE gate/up native Q8_0 LoRA add (1 <= R <= 64) into d_gu[slot, (is_up ? n_ff : 0) .. +n_ff-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_gate_up_add_q8_0_kernel(
    const uint8_t* __restrict__ A_exps,   // [n_exp, R, D] Q8_0
    const uint8_t* __restrict__ B_exps,   // [n_exp, n_ff, R] Q8_0
    const float* __restrict__ d_x,        // [T, D]
    const int32_t* __restrict__ top_ids,  // [T * top_k]
    float* __restrict__ d_gu,             // [T * top_k, 2 * n_ff]
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    int is_up) {
    __shared__ alignas(16) float s_x[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const int t = slot / top_k;
    const float* x_p = d_x + static_cast<size_t>(t) * D;
    const bool d_aligned32 = ((D & 31) == 0);
    const size_t d_blks = static_cast<size_t>(D >> 5);

    // Stage 1: tile x[t, :] into s_x[256] once across all R ranks.
    for (int k_base = 0; k_base < D; k_base += 256) {
        const int tile_len = (k_base + 256 <= D) ? 256 : (D - k_base);
        if (tid < tile_len) {
            s_x[tid] = x_p[k_base + tid];
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            float acc = 0.0f;
            if (d_aligned32) {
                const int tile_blks = tile_len >> 5;
                const uint8_t* a_tile = A_exps +
                    ((static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * d_blks +
                     static_cast<size_t>(k_base >> 5)) * 34u;
                for (int b = 0; b < tile_blks; ++b) {
                    const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                    const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                    acc = fmaf(aw, s_x[(b << 5) + lane], acc);
                }
            } else {
                const size_t row_elem_base =
                    (static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * D +
                    static_cast<size_t>(k_base);
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = q8_0_dequant_elem(A_exps, row_elem_base + static_cast<size_t>(j));
                    acc = fmaf(aw, s_x[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_gu[slot, (is_up ? n_ff : 0) + j] += dot(dequant_q8(B[e, j, :]), s_z[:])
    float* out = d_gu + static_cast<size_t>(slot) * 2 * n_ff + (is_up ? n_ff : 0);
    if ((R & 31) == 0) {
        const int r_blks = R >> 5;
        const size_t exp_row_base = static_cast<size_t>(e) * n_ff;
        for (int j = tid; j < n_ff; j += 256) {
            const uint8_t* b_row = B_exps + (exp_row_base + static_cast<size_t>(j)) * static_cast<size_t>(r_blks) * 34u;
            float sum = 0.0f;
            for (int b = 0; b < r_blks; ++b) {
                const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                const float d = q8_0_load_scale(bp);
                float blk_acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    blk_acc = fmaf(static_cast<float>(static_cast<int8_t>(bp[2 + i])), s_z[(b << 5) + i], blk_acc);
                }
                sum = fmaf(d, blk_acc, sum);
            }
            out[j] += sum;
        }
    } else {
        const size_t exp_elem_base = static_cast<size_t>(e) * static_cast<size_t>(n_ff) * R;
        for (int j = tid; j < n_ff; j += 256) {
            const size_t row_elem_base = exp_elem_base + static_cast<size_t>(j) * R;
            float sum = 0.0f;
            size_t cur_blk = ~static_cast<size_t>(0);
            float cur_d = 0.0f;
            const uint8_t* cur_bp = nullptr;
            for (int r = 0; r < R; ++r) {
                const size_t idx = row_elem_base + static_cast<size_t>(r);
                const size_t blk = idx >> 5;
                if (blk != cur_blk) {
                    cur_blk = blk;
                    cur_bp = B_exps + blk * 34u;
                    cur_d = q8_0_load_scale(cur_bp);
                }
                const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[j] += sum;
        }
    }
}

// Single-launch Fused MoE general-rank (1 <= R <= 64) native Q8_0 LoRA down add directly into d_down_tmp[slot, 0..D-1]
__global__ void __launch_bounds__(256)
mix_moe_lora_down_general_add_q8_0_kernel(
    const uint8_t* __restrict__ A_exps,   // [n_exp, R, n_ff] Q8_0
    const uint8_t* __restrict__ B_exps,   // [n_exp, D, R] Q8_0
    const float* __restrict__ d_gu,       // [n_slots, 2 * n_ff]
    const int32_t* __restrict__ top_ids,  // [n_slots]
    float* __restrict__ d_down_tmp,       // [n_slots, D]
    int n_ff,
    int D,
    int R,
    float scale) {
    __shared__ alignas(16) float s_h[256];
    __shared__ float s_z[64];

    const int slot = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int e = top_ids[slot];
    if (e < 0) return;

    if (tid < R) s_z[tid] = 0.0f;

    const float* gate_p = d_gu + static_cast<size_t>(slot) * 2 * n_ff;
    const float* up_p = gate_p + n_ff;
    const bool nff_aligned32 = ((n_ff & 31) == 0);
    const size_t nff_blks = static_cast<size_t>(n_ff >> 5);

    // Stage 1: tile silu(gate)*up into s_h[256] so activation is computed once across all R ranks.
    for (int k_base = 0; k_base < n_ff; k_base += 256) {
        const int tile_len = (k_base + 256 <= n_ff) ? 256 : (n_ff - k_base);
        if (tid < tile_len) {
            const float g = gate_p[k_base + tid];
            const float u = up_p[k_base + tid];
            s_h[tid] = (g / (1.0f + __expf(-g))) * u;
        }
        __syncthreads();

        for (int r = wid; r < R; r += 8) {
            float acc = 0.0f;
            if (nff_aligned32) {
                const int tile_blks = tile_len >> 5;
                const uint8_t* a_tile = A_exps +
                    ((static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * nff_blks +
                     static_cast<size_t>(k_base >> 5)) * 34u;
                for (int b = 0; b < tile_blks; ++b) {
                    const uint8_t* bp = a_tile + static_cast<size_t>(b) * 34u;
                    const float aw = q8_0_load_scale(bp) * static_cast<float>(static_cast<int8_t>(bp[2 + lane]));
                    acc = fmaf(aw, s_h[(b << 5) + lane], acc);
                }
            } else {
                const size_t row_elem_base =
                    (static_cast<size_t>(e) * static_cast<size_t>(R) + static_cast<size_t>(r)) * n_ff +
                    static_cast<size_t>(k_base);
                for (int j = lane; j < tile_len; j += 32) {
                    const float aw = q8_0_dequant_elem(A_exps, row_elem_base + static_cast<size_t>(j));
                    acc = fmaf(aw, s_h[j], acc);
                }
            }
            acc = wave32_sum_dpp(acc);
            if (lane == 0) s_z[r] += acc;
        }
        __syncthreads();
    }

    if (tid < R) s_z[tid] *= scale;
    __syncthreads();

    // Stage 2: d_down_tmp[slot, d] += dot(dequant_q8(B[e, d, :]), s_z[:])
    float* out = d_down_tmp + static_cast<size_t>(slot) * D;
    if ((R & 31) == 0) {
        const int r_blks = R >> 5;
        const size_t exp_row_base = static_cast<size_t>(e) * D;
        for (int d = tid; d < D; d += 256) {
            const uint8_t* b_row = B_exps + (exp_row_base + static_cast<size_t>(d)) * static_cast<size_t>(r_blks) * 34u;
            float sum = 0.0f;
            for (int b = 0; b < r_blks; ++b) {
                const uint8_t* bp = b_row + static_cast<size_t>(b) * 34u;
                const float sc = q8_0_load_scale(bp);
                float blk_acc = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    blk_acc = fmaf(static_cast<float>(static_cast<int8_t>(bp[2 + i])), s_z[(b << 5) + i], blk_acc);
                }
                sum = fmaf(sc, blk_acc, sum);
            }
            out[d] += sum;
        }
    } else {
        const size_t exp_elem_base = static_cast<size_t>(e) * static_cast<size_t>(D) * R;
        for (int d = tid; d < D; d += 256) {
            const size_t row_elem_base = exp_elem_base + static_cast<size_t>(d) * R;
            float sum = 0.0f;
            size_t cur_blk = ~static_cast<size_t>(0);
            float cur_d = 0.0f;
            const uint8_t* cur_bp = nullptr;
            for (int r = 0; r < R; ++r) {
                const size_t idx = row_elem_base + static_cast<size_t>(r);
                const size_t blk = idx >> 5;
                if (blk != cur_blk) {
                    cur_blk = blk;
                    cur_bp = B_exps + blk * 34u;
                    cur_d = q8_0_load_scale(cur_bp);
                }
                const float bw = cur_d * static_cast<float>(static_cast<int8_t>(cur_bp[2u + (idx & 31u)]));
                sum = fmaf(bw, s_z[r], sum);
            }
            out[d] += sum;
        }
    }
}

}  // namespace

void launch_mix_lora_batch_2d_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    float* d_y,
    int T,
    int N_out,
    int K_in,
    void* stream) {
    if (!slots || n_slots <= 0 || !d_x || !d_y || T <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(T));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchQ8Param param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_q8 && param.slots[i].B_q8 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_2d_q8_0_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_y, N_out, K_in);
    }
}

void launch_mix_lora_batch_3d_moe_q8_0(
    const StrataMixLoraQ8SlotArg* slots,
    int n_slots,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_y,
    int T,
    int top_k,
    int N_out,
    int K_in,
    void* stream,
    bool broadcast_x,
    int y_stride,
    int y_col_offset) {
    const int n_eslots = T * top_k;
    if (!slots || n_slots <= 0 || !d_x || !d_top_ids || !d_y ||
        T <= 0 || top_k <= 0 || n_eslots <= 0 || N_out <= 0 || K_in <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N_out + 255) / 256), static_cast<unsigned>(n_eslots));

    for (int base = 0; base < n_slots; base += kMixLoraBatchMaxSlots) {
        MixLoraBatchQ8Param param{};
        const int count = (base + kMixLoraBatchMaxSlots <= n_slots) ? kMixLoraBatchMaxSlots : (n_slots - base);
        param.n_slots = count;
        bool any_active = false;
        for (int i = 0; i < count; ++i) {
            param.slots[i] = slots[base + i];
            if (param.slots[i].A_q8 && param.slots[i].B_q8 &&
                param.slots[i].rank > 0 && param.slots[i].eff_scale != 0.0f) {
                any_active = true;
            }
        }
        if (!any_active) continue;
        hipLaunchKernelGGL(
            mix_lora_batch_3d_moe_q8_0_kernel,
            grid,
            dim3(256),
            0, s,
            param, d_x, d_top_ids, d_y, top_k, N_out, K_in,
            broadcast_x ? 1 : 0, y_stride, y_col_offset);
    }
}

void mix_dense_lora_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B_q8,
    const float* d_x,
    float* d_z,
    float* d_out,
    int T,
    int N_out,
    int R,
    int K_in,
    float scale,
    void* stream) {
    if (T <= 0 || N_out <= 0 || R <= 0 || K_in <= 0 || scale == 0.0f) return;
    if (!d_A_q8 || !d_B_q8 || !d_x || !d_z || !d_out) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const dim3 gb(static_cast<unsigned>((N_out + 3) / 4));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<1>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<1>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<2>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<2>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<3>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<3>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<4>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<4>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<5>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_q8_0_kernel<5>), gb, dim3(128), 0, s, d_B_q8, d_z, d_out, N_out, R, scale);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_add_q8_0_f32(
                    d_A_q8, d_B_q8,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out + static_cast<size_t>(t) * N_out,
                    1, N_out, R, K_in, scale, stream);
            }
            break;
    }
}

void mix_dense_lora_pair_shared_a_add_q8_0_f32(
    const uint8_t* d_A_q8,
    const uint8_t* d_B1_q8,
    const uint8_t* d_B2_q8,
    const float* d_x,
    float* d_z,
    float* d_out1,
    float* d_out2,
    int T,
    int N1_out,
    int N2_out,
    int R,
    int K_in,
    float scale1,
    float scale2,
    void* stream) {
    if (T <= 0 || R <= 0 || K_in <= 0 || !d_A_q8 || !d_x || !d_z) return;
    const bool do1 = (d_B1_q8 != nullptr && d_out1 != nullptr && N1_out > 0 && scale1 != 0.0f);
    const bool do2 = (d_B2_q8 != nullptr && d_out2 != nullptr && N2_out > 0 && scale2 != 0.0f);
    if (!do1 && !do2) return;
    if (do1 && !do2) {
        mix_dense_lora_add_q8_0_f32(d_A_q8, d_B1_q8, d_x, d_z, d_out1, T, N1_out, R, K_in, scale1, stream);
        return;
    }
    if (!do1 && do2) {
        mix_dense_lora_add_q8_0_f32(d_A_q8, d_B2_q8, d_x, d_z, d_out2, T, N2_out, R, K_in, scale2, stream);
        return;
    }

    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 ga(static_cast<unsigned>((R + 3) / 4));
    const int blocks1 = (N1_out + 3) / 4;
    const int blocks2 = (N2_out + 3) / 4;
    const dim3 gb(static_cast<unsigned>(blocks1 + blocks2));
    switch (T) {
        case 1:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<1>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<1>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 2:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<2>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<2>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 3:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<3>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<3>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 4:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<4>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<4>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        case 5:
            hipLaunchKernelGGL((mix_dense_lora_a_q8_0_kernel<5>), ga, dim3(128), 0, s, d_A_q8, d_x, d_z, R, K_in);
            hipLaunchKernelGGL((mix_dense_lora_b_pair_q8_0_kernel<5>), gb, dim3(128), 0, s,
                               d_B1_q8, d_B2_q8, d_z, d_out1, d_out2, N1_out, N2_out, R, scale1, scale2, blocks1);
            break;
        default:
            for (int t = 0; t < T; ++t) {
                mix_dense_lora_pair_shared_a_add_q8_0_f32(
                    d_A_q8, d_B1_q8, d_B2_q8,
                    d_x + static_cast<size_t>(t) * K_in,
                    d_z,
                    d_out1 + static_cast<size_t>(t) * N1_out,
                    d_out2 + static_cast<size_t>(t) * N2_out,
                    1, N1_out, N2_out, R, K_in, scale1, scale2, stream);
            }
            break;
    }
}

void mix_moe_lora_gate_up_add_f16_f32(
    const uint16_t* d_A_exps_f16,
    const uint16_t* d_B_exps_f16,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_f16 || !d_B_exps_f16 || !d_x || !d_top_ids || !d_gu) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_gate_up_add_f16_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_f16, d_B_exps_f16, d_x, d_top_ids, d_gu, top_k, n_ff, D, R, scale, is_up ? 1 : 0);
}

void mix_moe_lora_gate_up_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_x,
    const int32_t* d_top_ids,
    float* d_gu,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    bool is_up,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_q8 || !d_B_exps_q8 || !d_x || !d_top_ids || !d_gu) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_gate_up_add_q8_0_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_q8, d_B_exps_q8, d_x, d_top_ids, d_gu, top_k, n_ff, D, R, scale, is_up ? 1 : 0);
}

void mix_moe_lora_down_general_add_q8_0_f32(
    const uint8_t* d_A_exps_q8,
    const uint8_t* d_B_exps_q8,
    const float* d_gu,
    const int32_t* d_top_ids,
    float* d_down_tmp,
    int T,
    int top_k,
    int n_ff,
    int D,
    int R,
    float scale,
    void* stream) {
    const int n_slots = T * top_k;
    if (n_slots <= 0 || top_k <= 0 || n_ff <= 0 || D <= 0 || R <= 0 || R > 64 || scale == 0.0f) return;
    if (!d_A_exps_q8 || !d_B_exps_q8 || !d_gu || !d_top_ids || !d_down_tmp) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_moe_lora_down_general_add_q8_0_kernel,
        dim3(static_cast<unsigned>(n_slots)),
        dim3(256),
        0, s,
        d_A_exps_q8, d_B_exps_q8, d_gu, d_top_ids, d_down_tmp, n_ff, D, R, scale);
}

}  // namespace strata::kernels
