// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/kernels/cuda/mix_mad1_gfx1101.cu
// Native RDNA 3 (gfx1101) Wave32 HIP kernels for MIX1 v1 mix.mad1 (FWHT128 + L=12 trellis).
//
// v2 RDNA 3 Architecture Optimizations:
// 1. Zero-LUT ALU decode: ((m * 0x01010101u) >> 24) - 126 (3 ALU ops, zero LDS LUT pressure).
// 2. Sub-run parallelism: splits each 256-row trellis run into 16-row independent chunks
//    (each chunk pre-warms only span-1 = 2..5 rows mod 256) -> 16x higher CU occupancy.
// 3. Zero-atomicAdd full-K workgroup: 256 threads (8 Wave32s) cover all K columns per 16-row
//    chunk, reduce across waves in LDS, and write y[row] directly (no hipMemset, no atomics).
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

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

__device__ __forceinline__ float mad1_decode_q(uint32_t state, uint32_t mad_a, uint32_t mad_b) {
    const uint32_t p = (state & 0xFFFFFFu) * (mad_a & 0xFFFFFFu) + mad_b;
    const uint32_t m = p & 0x3F3F3F3Fu;
    const int q = static_cast<int>((m * 0x01010101u) >> 24) - 126;
    return static_cast<float>(q);
}

// Read 4 consecutive B-bit LSB-first codes starting at bit index (lane * 4 * B) in blk_row_ptr.
template <int B>
__device__ __forceinline__ uint32_t load_4codes(const uint8_t* __restrict__ blk_row_ptr, int lane) {
    const uint32_t bit_pos = static_cast<uint32_t>(lane) * (4u * B);
    const uint32_t byte_off = bit_pos >> 3;
    const uint32_t bit_shift = bit_pos & 7u;
    if constexpr (B == 2) {
        return static_cast<uint32_t>(blk_row_ptr[byte_off]);
    } else if constexpr (B == 4) {
        return static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(blk_row_ptr + byte_off));
    } else {
        uint32_t word = static_cast<uint32_t>(blk_row_ptr[byte_off]) |
                        (static_cast<uint32_t>(blk_row_ptr[byte_off + 1]) << 8);
        if constexpr (B == 5) {
            word |= (static_cast<uint32_t>(blk_row_ptr[byte_off + 2]) << 16);
        }
        return word >> bit_shift;
    }
}

// Unnormalized 128-point FWHT: 1 Wave32 (32 lanes x 4 floats = 128 floats) per block.
__global__ void __launch_bounds__(32)
fwht128_vec_kernel(const float* __restrict__ x, float* __restrict__ x_rot) {
    const int blk = blockIdx.x;
    const int lane = threadIdx.x;  // 0..31
    const float4 v4 = reinterpret_cast<const float4*>(x + blk * kBlockK)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;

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

    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(x_rot + blk * kBlockK)[lane] = out4;
}

// v2 Zero-atomicAdd Sub-run Parallel Wave32 GEMV:
// Grid: (N / 16) workgroups, Block: (NUM_WAVES * 32) threads.
// Each workgroup computes 16 output rows y[chunk_base .. chunk_base + 15] across ALL K columns.
template <int B, bool GROUP_BF16_SCALE, int NUM_WAVES>
__global__ void __launch_bounds__(NUM_WAVES * 32)
mix_mad1_gemv_v2_kernel(
    const uint8_t* __restrict__ codes,
    const void* __restrict__ scale_ptr,
    const float* __restrict__ x_rot,
    float* __restrict__ y,
    int K,
    uint32_t mad_a,
    uint32_t mad_b) {
    const int chunk_idx = blockIdx.x;
    const int chunk_base = chunk_idx * kChunkRows;
    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;

    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;   // 0 .. NUM_WAVES-1
    const int lane = tid & 31;      // 0 .. 31

    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    const float* f32_scale = GROUP_BF16_SCALE ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16_scale = GROUP_BF16_SCALE ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    __shared__ float smem[NUM_WAVES][kChunkRows];

    float row_acc[kChunkRows];
#pragma unroll
    for (int r = 0; r < kChunkRows; ++r) row_acc[r] = 0.0f;

    // Each wave loops over its assigned FWHT128 blocks (strided by NUM_WAVES).
    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        const float4 xv = reinterpret_cast<const float4*>(x_rot + blk_k * kBlockK)[lane];
        const float x0 = xv.x, x1 = xv.y, x2 = xv.z, x3 = xv.w;

        // Pre-warm rolling 12-bit state from the (kSpan - 1) rows preceding chunk_in_run (mod 256).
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

        // Process the 16 rows of this chunk in registers.
#pragma unroll
        for (int r = 0; r < kChunkRows; ++r) {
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

#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_xor(acc, off, 32);
            }

            if (lane == 0) {
                if constexpr (GROUP_BF16_SCALE) {
                    acc *= bf16_to_f32(bf16_scale[static_cast<size_t>(row) * nkb + blk_k]);
                }
                row_acc[r] += acc;
            }
        }
    }

    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kChunkRows; ++r) {
            smem[wave_id][r] = row_acc[r];
        }
    }
    __syncthreads();

    // First 16 threads reduce across NUM_WAVES and write final y[chunk_base + r] directly (zero atomics!).
    if (tid < kChunkRows) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NUM_WAVES; ++w) {
            sum += smem[w][tid];
        }
        const int row = chunk_base + tid;
        if constexpr (!GROUP_BF16_SCALE) {
            sum *= f32_scale[row];
        }
        y[row] = sum;
    }
}

template <int B, bool GROUP_BF16_SCALE>
void launch_v2(
    const uint8_t* d_codes, const void* d_scale, const float* d_x_rot, float* d_y,
    int N, int K, uint32_t mad_a, uint32_t mad_b, hipStream_t s) {
    const dim3 grid(static_cast<unsigned>(N / kChunkRows));
    const int nkb = K / kBlockK;
    if (nkb <= 4) {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 4>), grid, dim3(4 * 32), 0, s,
                           d_codes, d_scale, d_x_rot, d_y, K, mad_a, mad_b);
    } else {
        hipLaunchKernelGGL((mix_mad1_gemv_v2_kernel<B, GROUP_BF16_SCALE, 8>), grid, dim3(8 * 32), 0, s,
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

}  // namespace strata::kernels
