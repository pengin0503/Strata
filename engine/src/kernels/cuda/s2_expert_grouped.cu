// src/kernels/cuda/s2_expert_grouped.cu - R4's grouped GPU expert.  Read the header first.
//
// THE ARITHMETIC IS `src/kernels/cpu/expert.cpp`'s, over the same bytes, one warp per output row.
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` is fp16 (one per 32 elements), so the float work is one multiply-add per
// 32-element chunk rather than one per element.
//
// PR #19 Wave 2 (W2-05): ROCm 10.2 64-bit kWarpFullMask, Wave32 __launch_bounds__, <= 65536 B/CU LDS static checks,
// 128-bit uint4/float4 coalesced access hints, and deduplicated quantized-row load & scratch dispatch (Delta-KLD = 0).
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/f16_bits.hpp"

#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr int THREADS = 256;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

// THE BLOB'S OWN GEOMETRY, from `include/strata/kernels/cpu/expert.hpp`.
constexpr int H = strata::core::kCompiledGeometry.n_embd;
constexpr int FF = strata::core::kCompiledGeometry.n_ff;
static_assert(H == strata::core::kCompiledGeometry.n_embd && FF == strata::core::kCompiledGeometry.n_ff,
              "s2_expert_grouped is compiled for core/geometry.hpp");
constexpr int QK = 64;                       // Q2_0's group: one fp16 scale per 64 weights
constexpr int ROW_GU = H / 4;                // 640 B of codes per gate/up row (2 bits per element)
constexpr int ROW_D = FF / 4;                // 160 B per down row
constexpr int SC_GU = H / QK;                // 40 fp16 scales per gate/up row
constexpr int SC_D = FF / QK;                // 10 per down row
constexpr size_t O_D_CODES = (size_t) 2 * FF * ROW_GU;
constexpr size_t O_GU_SCALES = O_D_CODES + (size_t) H * ROW_D;
constexpr size_t O_D_SCALES = O_GU_SCALES + (size_t) 2 * FF * SC_GU * 2;

inline bool is_aligned16(const void* p) {
    return ((uintptr_t) p & 15u) == 0;
}

__device__ __forceinline__ float f16_at(const uint8_t* p) {
    return __half2float(__ushort_as_half((uint16_t) (p[0] | (p[1] << 8))));
}

// fp16 at an even address, one 16-bit load (`f16_at` reads it as two bytes); same value.
__device__ __forceinline__ float f16_ld(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const unsigned short*) p));
}

__device__ __forceinline__ void s2_sync_lds() {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(kWarpFullMask, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_xor(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(kWarpFullMask, v, off));
    return v;
}

// Expand 4 packed 2-bit codes in one byte into 4 byte lanes for `__dp4a`.
__device__ __forceinline__ int expand_byte_codes(unsigned cbyte) {
    return (int) ((cbyte & 3u) | (((cbyte >> 2) & 3u) << 8) | (((cbyte >> 4) & 3u) << 16) |
                  (((cbyte >> 6) & 3u) << 24));
}

// Stage 32 int8 activations from a `block_q8_0` into 8 aligned 32-bit words.
__device__ __forceinline__ void stage_q8_words(const uint8_t* __restrict__ xb, int* dst) {
    const int8_t* q = (const int8_t*) (xb + 2);
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        int v;
        memcpy(&v, q + 4 * w, 4);
        dst[w] = v;
    }
}

/// ONE S2 ROW AGAINST A Q8_0 ACTIVATION, WARP-WIDE.
__device__ __forceinline__ float row_dot_s2_q8(const uint8_t* __restrict__ codes,
                                               const uint8_t* __restrict__ scales,
                                               const uint8_t* __restrict__ x_q8_0, int n_chunks, int lane,
                                               const float* __restrict__ x_scales = nullptr) {
    float acc = 0.0f;
    for (int c = lane; c < n_chunks; c += 32) {
        const uint8_t* cb = codes + (size_t) c * 8;             // 8 code bytes = 32 elements
        const uint8_t* xb = x_q8_0 + (size_t) c * 34;           // one block_q8_0
        const float dx = x_scales ? x_scales[c] : f16_at(xb);
        const int8_t* xq = (const int8_t*) (xb + 2);

        int s = 0;      // sum of code * x
        int hx = 0;     // sum of x
        const int ones = 0x01010101;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int cw = expand_byte_codes(cb[j]);
            int xw;
            memcpy(&xw, xq + 4 * j, 4);
            s = STRATA_DP4A(cw, xw, s);
            hx = STRATA_DP4A(ones, xw, hx);
        }
        const float dw = f16_at(scales + (size_t) (c >> 1) * 2);
        acc += dw * dx * (float) (s - hx);
    }
    return acc;
}

/// GATE AND UP, ONE WARP PER ROW (gate-major output).
__global__ void __launch_bounds__(THREADS)
gu_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
          long long blob_bytes, const uint8_t* __restrict__ x_q8_0,
          const float* __restrict__ x_scales, float* __restrict__ gate_up, int n_hits,
          const int32_t* __restrict__ d_count = nullptr,
          const int32_t* __restrict__ dst_index = nullptr, int tok_div = 0) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long slot = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long rows_per_hit = 2LL * FF;
    const long long total = (long long) n_hits * rows_per_hit;
    if (slot >= total) return;
    const int h = (int) (slot / rows_per_hit);
    if (d_count != nullptr && h >= *d_count) return;
    const int i = (int) (slot % rows_per_hit);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    if (tok_div > 0) {
        const int tok = dst_index[h] / tok_div;
        x_q8_0 += (size_t) tok * (size_t) (H / 32) * 34;
        if (x_scales != nullptr) x_scales += (size_t) tok * (size_t) (H / 32);
    }
    const float acc = row_dot_s2_q8(blob + (size_t) i * ROW_GU,
                                    blob + O_GU_SCALES + (size_t) i * SC_GU * 2, x_q8_0, H / 32, lane, x_scales);
    const float s = warp_sum(acc);
    if (lane != 0) return;
    const int r = i >> 1;
    const size_t base = (i & 1) ? ((size_t) n_hits * FF + (size_t) h * FF) : ((size_t) h * FF);
    gate_up[base + (size_t) r] = s;
}

__device__ __forceinline__ float s2_swiglu_op(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__global__ void __launch_bounds__(THREADS) swiglu_kernel(float* __restrict__ gate_up, long long n_pairs) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pairs) return;
    gate_up[i] = s2_swiglu_op(gate_up[i], gate_up[n_pairs + i]);
}

__global__ void __launch_bounds__(THREADS) swiglu_vec4_kernel(float4* __restrict__ gate_up4, long long n4) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 g = __ldg(gate_up4 + i);
    const float4 u = __ldg(gate_up4 + n4 + i);
    gate_up4[i] = make_float4(s2_swiglu_op(g.x, u.x), s2_swiglu_op(g.y, u.y),
                              s2_swiglu_op(g.z, u.z), s2_swiglu_op(g.w, u.w));
}

__global__ void __launch_bounds__(THREADS)
swiglu_quantize_q8_0_scaled_kernel(float* __restrict__ gate_up, long long n_pairs,
                                   uint8_t* __restrict__ blocks, float* __restrict__ scales) {
    const long long n_blocks = n_pairs >> 5;
    const long long b = ((long long) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= n_blocks) return;
    const int lane = threadIdx.x & 31;
    const long long idx = b * 32 + lane;
    const float xv = s2_swiglu_op(gate_up[idx], gate_up[n_pairs + idx]);
    gate_up[idx] = xv;
    uint8_t* out = blocks + b * 34;

    const float amax = warp_max_xor(fabsf(xv));
    const float s = amax > 0.f ? amax / 127.f : 0.f;
    const float inv = s > 0.f ? 1.f / s : 0.f;
    if (lane == 0) {
        scales[b] = s;
        const uint16_t d16bits = f16_from_f32(s);
        out[0] = (uint8_t) (d16bits & 0xFF);
        out[1] = (uint8_t) (d16bits >> 8);
    }
    const float t = xv * inv;
    const float r = t + (t >= 0.f ? 0.5f : -0.5f);
    int v = (int) r;
    v = v < -127 ? -127 : (v > 127 ? 127 : v);
    out[2 + lane] = (uint8_t) (int8_t) v;
}

/// DOWN, ONE WARP PER ROW.
__global__ void __launch_bounds__(THREADS)
down_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
            const int32_t* __restrict__ dst_index, long long blob_bytes,
            const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
            float* __restrict__ out, int n_hits, const int32_t* __restrict__ d_count = nullptr) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long row = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * H;
    if (row >= total) return;
    const int h = (int) (row / H);
    if (d_count != nullptr && h >= *d_count) return;
    const int r = (int) (row % H);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    const uint8_t* xb = h_q8_0 + (size_t) h * (size_t) (FF / 32) * 34;
    const float acc = row_dot_s2_q8(blob + O_D_CODES + (size_t) r * ROW_D,
                                    blob + O_D_SCALES + (size_t) r * SC_D * 2, xb, FF / 32, lane,
                                    h_scales ? h_scales + (size_t) h * (size_t) (FF / 32) : nullptr);
    const float s = warp_sum(acc);
    if (lane == 0) out[(size_t) dst_index[h] * H + r] = s;
}

// A chunk's two code words as the eight `dp4a` operands that pair with `X[0..7]`.
__device__ __forceinline__ void expand_codes(uint2 cb, int m[8]) {
    const unsigned M = 0x03030303u;
    m[0] = (int) (cb.x & M);
    m[1] = (int) ((cb.x >> 2) & M);
    m[2] = (int) ((cb.x >> 4) & M);
    m[3] = (int) ((cb.x >> 6) & M);
    m[4] = (int) (cb.y & M);
    m[5] = (int) ((cb.y >> 2) & M);
    m[6] = (int) ((cb.y >> 4) & M);
    m[7] = (int) ((cb.y >> 6) & M);
}

// The 32 int8 of the `block_q8_0` at `xb` regrouped into `X[0..7]` and their sum `hx`.
// Uses 128-bit `uint4` coalesced loads when `p` is 16-byte aligned, falling back to 32-bit `__ldg`.
__device__ __forceinline__ int load_x_chunk(const uint8_t* __restrict__ xb, int X[8]) {
    const uint8_t* q = xb + 2;
    const int off = (int) ((uintptr_t) q & 3);
    const unsigned* p = (const unsigned*) (q - off);
    const unsigned sh = (unsigned) off * 8;
    unsigned v[9];
    if (((uintptr_t) p & 15u) == 0) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(p));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(p + 4));
        v[0] = v0.x; v[1] = v0.y; v[2] = v0.z; v[3] = v0.w;
        v[4] = v1.x; v[5] = v1.y; v[6] = v1.z; v[7] = v1.w;
    } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = __ldg(p + j);
    }
    v[8] = off != 0 ? __ldg(p + 8) : 0u;
    unsigned n[8];
    int hx = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        n[j] = (unsigned) ((((unsigned long long) v[j + 1] << 32) | v[j]) >> sh);
        hx = STRATA_DP4A(0x01010101, (int) n[j], hx);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned t0 = __byte_perm(n[4 * h], n[4 * h + 1], 0x5140);      // a0 b0 a1 b1
        const unsigned t1 = __byte_perm(n[4 * h], n[4 * h + 1], 0x7362);      // a2 b2 a3 b3
        const unsigned t2 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x5140);  // c0 d0 c1 d1
        const unsigned t3 = __byte_perm(n[4 * h + 2], n[4 * h + 3], 0x7362);  // c2 d2 c3 d3
        X[4 * h + 0] = (int) __byte_perm(t0, t2, 0x5410);                    // a0 b0 c0 d0
        X[4 * h + 1] = (int) __byte_perm(t0, t2, 0x7632);                    // a1 b1 c1 d1
        X[4 * h + 2] = (int) __byte_perm(t1, t3, 0x5410);                    // a2 b2 c2 d2
        X[4 * h + 3] = (int) __byte_perm(t1, t3, 0x7632);                    // a3 b3 c3 d3
    }
    return hx;
}

__device__ __forceinline__ int chunk_s(const int m[8], const int X[8]) {
    int s = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) s = STRATA_DP4A(m[j], X[j], s);
    return s;
}

__device__ __forceinline__ void load_staged_x(const int* __restrict__ xs_w, int stride, int at, int X[8]) {
#pragma unroll
    for (int j = 0; j < 8; ++j) X[j] = xs_w[j * stride + at];
}

/// `gu_kernel`, new: ONE WARP PER (gate, up) PAIR.
__global__ void __launch_bounds__(THREADS)
gu_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
               long long blob_bytes, const uint8_t* __restrict__ x_q8_0,
               const float* __restrict__ x_scales, float* __restrict__ gate_up, int n_hits,
               const int32_t* __restrict__ d_count, const int32_t* __restrict__ dst_index,
               int tok_div) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long pair = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * FF;
    if (pair >= total) return;
    const int h = (int) (pair / FF);
    if (d_count != nullptr && h >= *d_count) return;
    const int r = (int) (pair % FF);
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    if (tok_div > 0) {
        const int tok = dst_index[h] / tok_div;
        x_q8_0 += (size_t) tok * (size_t) (H / 32) * 34;
        if (x_scales != nullptr) x_scales += (size_t) tok * (size_t) (H / 32);
    }
    const uint8_t* codes = blob + (size_t) (2 * r) * ROW_GU;
    const uint8_t* scales = blob + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int c = lane; c < H / 32; c += 32) {
        const uint8_t* xb = x_q8_0 + (size_t) c * 34;
        const float dx = x_scales ? x_scales[c] : f16_ld(xb);
        int X[8], m[8];
        const int hx = load_x_chunk(xb, X);
        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m);
        const float dw_g = f16_ld(scales + (size_t) (c >> 1) * 2);
        acc_g += dw_g * dx * (float) (chunk_s(m, X) - hx);
        expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m);
        const float dw_u = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
        acc_u += dw_u * dx * (float) (chunk_s(m, X) - hx);
    }
    const float sg = warp_sum(acc_g);
    const float su = warp_sum(acc_u);
    if (lane != 0) return;
    gate_up[(size_t) h * FF + (size_t) r] = sg;
    gate_up[(size_t) n_hits * FF + (size_t) h * FF + (size_t) r] = su;
}

/// `down_kernel`, new: ONE WARP PER PAIR OF ROWS `r, r + 1` of one hit.
__global__ void __launch_bounds__(THREADS)
down_pair_kernel(const uint8_t* __restrict__ blob_base, const int32_t* __restrict__ slot_index,
                 const int32_t* __restrict__ dst_index, long long blob_bytes,
                 const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                 float* __restrict__ out, int n_hits, const int32_t* __restrict__ d_count) {
    const int warps_per_block = (int) (blockDim.x >> 5);
    const long long pair = (long long) blockIdx.x * warps_per_block + (threadIdx.x >> 5);
    const long long total = (long long) n_hits * (H / 2);
    if (pair >= total) return;
    const int h = (int) (pair / (H / 2));
    if (d_count != nullptr && h >= *d_count) return;
    const int r = 2 * (int) (pair % (H / 2));
    const int lane = threadIdx.x & 31;

    const uint8_t* blob = blob_base + (size_t) slot_index[h] * (size_t) blob_bytes;
    const uint8_t* xrow = h_q8_0 + (size_t) h * (size_t) (FF / 32) * 34;
    const float* xs = h_scales ? h_scales + (size_t) h * (size_t) (FF / 32) : nullptr;
    const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
    const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = lane; c < FF / 32; c += 32) {
        const uint8_t* xb = xrow + (size_t) c * 34;
        const float dx = xs ? xs[c] : f16_ld(xb);
        int X[8], m[8];
        const int hx = load_x_chunk(xb, X);
        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m);
        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
        acc0 += dw0 * dx * (float) (chunk_s(m, X) - hx);
        expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m);
        const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
        acc1 += dw1 * dx * (float) (chunk_s(m, X) - hx);
    }
    const float s0 = warp_sum(acc0);
    const float s1 = warp_sum(acc1);
    if (lane != 0) return;
    const size_t o = (size_t) dst_index[h] * H + (size_t) r;
    out[o] = s0;
    out[o + 1] = s1;
}

__global__ void __launch_bounds__(THREADS)
activation_correction_kernel(const uint8_t* q8, const float* scales, float* hx, int chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const int8_t* q = (const int8_t*) (q8 + (size_t) c * 34 + 2);
    int sum = 0;
    for (int j = 0; j < 32; ++j) sum += q[j];
    hx[c] = __fmul_rn(scales[c], (float) sum);
}

__device__ __forceinline__ int dot4(const uint8_t* codes, const int8_t* q) {
    const int cw = expand_byte_codes(*codes);
    int xw;
    memcpy(&xw, q, sizeof xw);
    return STRATA_DP4A(cw, xw, 0);
}

__device__ __forceinline__ float row_dot_cpu_order(const uint8_t* codes, const uint8_t* scales,
                                                   const uint8_t* xq, const float* xs,
                                                   const float* hx, int blocks, int lane) {
    float acc = 0.0f;
    float corr = 0.0f;
    for (int b = 0; b < blocks; ++b) {
        const float d = f16_at(scales + 2 * b);
        const int lo = dot4(codes + b * 16 + lane,
                            (const int8_t*) (xq + (size_t) (2 * b) * 34 + 2) + lane * 4);
        const int hi = dot4(codes + b * 16 + 8 + lane,
                            (const int8_t*) (xq + (size_t) (2 * b + 1) * 34 + 2) + lane * 4);
        acc = __fmaf_rn(__fmul_rn(d, xs[2 * b]), (float) lo, acc);
        acc = __fmaf_rn(__fmul_rn(d, xs[2 * b + 1]), (float) hi, acc);
        if (lane == 0)
            corr = __fadd_rn(corr, __fmul_rn(d, __fadd_rn(hx[2 * b], hx[2 * b + 1])));
    }
    // _mm_add_ps(low128, high128), then two _mm_hadd_ps. The pair order is 4, 1, 2.
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 4, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 1, 8));
    acc = __fadd_rn(acc, __shfl_down_sync(kWarpFullMask, acc, 2, 8));
    return __fsub_rn(acc, corr);  // Only lane zero is consumed.
}

template <bool DOWN>
__global__ void __launch_bounds__(THREADS)
cpu_order_projection_kernel(const uint8_t* blob_base, const int32_t* slots,
                            const int32_t* destinations, long long blob_bytes,
                            const uint8_t* xq, const float* xs, const float* hx,
                            float* out, int n_hits) {
    constexpr int rows_per_hit = DOWN ? H : 2 * FF;
    const int row = blockIdx.x * (blockDim.x / 8) + threadIdx.x / 8;
    if (row >= n_hits * rows_per_hit) return;
    const int h = row / rows_per_hit;
    const int r = row % rows_per_hit;
    const int lane = threadIdx.x & 7;
    const uint8_t* blob = blob_base + (size_t) slots[h] * (size_t) blob_bytes;
    const int chunks_offset = DOWN ? h * (FF / 32) : 0;
    const uint8_t* codes = DOWN ? blob + O_D_CODES + (size_t) r * ROW_D : blob + (size_t) r * ROW_GU;
    const uint8_t* scales = DOWN ? blob + O_D_SCALES + (size_t) r * SC_D * 2
                                 : blob + O_GU_SCALES + (size_t) r * SC_GU * 2;
    const float value = row_dot_cpu_order(codes, scales, xq + (size_t) chunks_offset * 34,
                                          xs + chunks_offset, hx + chunks_offset,
                                          DOWN ? SC_D : SC_GU, lane);
    if (lane != 0) return;
    if (DOWN) out[(size_t) destinations[h] * H + r] = value;
    else out[((r & 1) ? (size_t) n_hits * FF : 0) + (size_t) h * FF + (r >> 1)] = value;
}

__global__ void __launch_bounds__(THREADS) cpu_order_swiglu_kernel(float* gu, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float g = gu[i];
    const float eg = expf(-g);
    gu[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, eg)), gu[pairs + i]);
}

__global__ void __launch_bounds__(THREADS)
cpu_order_quantize_kernel(const float* x, uint8_t* blocks, float* scales, float* hx, int chunks) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= chunks) return;
    const float* xb = x + c * 32;
    uint8_t* out = blocks + (size_t) c * 34;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xb[j]));
    const float s = amax > 0.0f ? __fdiv_rn(amax, 127.0f) : 0.0f;
    const float inv = s > 0.0f ? __fdiv_rn(1.0f, s) : 0.0f;
    scales[c] = s;
    const uint16_t bits = __half_as_ushort(__float2half_rn(s));
    out[0] = (uint8_t) bits;
    out[1] = (uint8_t) (bits >> 8);
    int sum = 0;
    for (int j = 0; j < 32; ++j) {
        const float t = __fmul_rn(xb[j], inv);
        int v = (int) __fadd_rn(t, t >= 0.0f ? 0.5f : -0.5f);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        out[2 + j] = (uint8_t) (int8_t) v;
        sum += v;
    }
    hx[c] = __fmul_rn(s, (float) sum);
}

void check(const char* who, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", who, cudaGetErrorString(e));
        std::exit(1);
    }
    (void) stream;
}

std::atomic<int> g_select_old{-1};
std::atomic<int> g_last_path{-1};

bool old_kernels() {
    const int s = g_select_old.load(std::memory_order_relaxed);
    if (s >= 0) return s != 0;
    static const bool env = [] {
        const char* e = std::getenv("STRATA_OLD_GROUPED");
        return e != nullptr && e[0] == '1';
    }();
    return env;
}

long long pair_min_hits() {
    if (g_select_old.load(std::memory_order_relaxed) >= 0) return 0;
    static const long long n = [] {
        const char* e = std::getenv("STRATA_GROUPED_PAIR_MIN_HITS");
        return e != nullptr ? std::atoll(e) : 0LL;
    }();
    return n;
}

bool new_grouped(const void* x_q8_0, const void* scratch) {
    const bool fast = !old_kernels() && ((uintptr_t) x_q8_0 & 3) == 0 && ((uintptr_t) scratch & 3) == 0;
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

bool new_hit(const void* blob_base, long long blob_bytes, const void* x_q8_0, const void* scratch, long long cap) {
    const bool fast = new_grouped(x_q8_0, scratch) && ((uintptr_t) blob_base & 7) == 0 && (blob_bytes & 7) == 0 &&
                      cap >= pair_min_hits();
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

struct GroupedScratchView {
    float* gate_up;
    uint8_t* h_q8_0;
    float* h_scales;
};

GroupedScratchView carve_grouped_scratch(void* scratch, int64_t n_entries) {
    const uint64_t gu_bytes = ((uint64_t) n_entries * (uint64_t) (2 * FF) * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) n_entries * (uint64_t) (FF / 32) * 34 + 15) & ~15ull;
    uint8_t* base = (uint8_t*) scratch;
    return {(float*) base, base + gu_bytes, (float*) (base + gu_bytes + q8_bytes)};
}

void launch_hit_gu(bool fast, const uint8_t* blob_base, const int32_t* slot_index, long long blob_bytes,
                   const uint8_t* x_q8_0, const float* x_scales, float* gate_up, long long cap,
                   const int32_t* d_count, const int32_t* dst_index, int tok_div, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) FF;
        gu_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    } else {
        const long long rows = cap * 2LL * FF;
        gu_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    }
}

bool swiglu_q8_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_S2_SWIGLU_Q8");
        return e == nullptr || e[0] != '0';
    }();
    return on;
}

void launch_hit_swiglu_q8(bool fast, float* gate_up, uint8_t* h_q8_0, float* h_scales, long long cap,
                          const float* x_scales, void* stream, const char* tag) {
    static_assert(FF % 32 == 0, "the fused SwiGLU + Q8_0 kernel works in whole 32-value blocks");
    cudaStream_t cs = (cudaStream_t) stream;
    const long long pairs = cap * (long long) FF;
    if (fast && x_scales != nullptr && swiglu_q8_on()) {
        const long long n_blocks = pairs >> 5;
        const int warps = THREADS / 32;
        swiglu_quantize_q8_0_scaled_kernel<<<(unsigned) ((n_blocks + warps - 1) / warps), THREADS, 0, cs>>>(
            gate_up, pairs, h_q8_0, h_scales);
        check(tag, stream);
    } else {
#if defined(STRATA_EXPERIMENTAL_SM60)
        if (strata::kernels::fuse_decode()) {
            if (x_scales != nullptr)
                swilu_quantize_q8_0_scaled(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, h_scales, stream);
            else
                swilu_quantize_q8_0(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, stream);
        } else
#endif
        {
            if ((pairs & 3) == 0 && is_aligned16(gate_up)) {
                const long long n4 = pairs >> 2;
                swiglu_vec4_kernel<<<(unsigned) ((n4 + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
                    reinterpret_cast<float4*>(gate_up), n4);
            } else {
                swiglu_kernel<<<(unsigned) ((pairs + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate_up, pairs);
            }
            check(tag, stream);
            if (x_scales != nullptr) quantize_q8_0_scaled(gate_up, h_q8_0, h_scales, pairs, stream);
            else quantize_q8_0(gate_up, h_q8_0, pairs, stream);
        }
    }
}

void launch_hit_down(bool fast, const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                     long long blob_bytes, const uint8_t* h_q8_0, const float* h_scales, float* out, long long cap,
                     const int32_t* d_count, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) (H / 2);
        down_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    } else {
        const long long rows = cap * (long long) H;
        down_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    }
}

void hit_grouped_s2_impl(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                         const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                         const float* x_scales, int tok_div, void* scratch, float* out, void* stream,
                         const char* gu_tag, const char* swiglu_tag, const char* down_tag) {
    if (cap <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    const bool fast = new_hit(blob_base, blob_bytes, x_q8_0, scratch, cap);
    const GroupedScratchView sv = carve_grouped_scratch(scratch, cap);
    launch_hit_gu(fast, blob_base, slot_index, blob_bytes, x_q8_0, x_scales, sv.gate_up, cap, d_count,
                  tok_div > 0 ? dst_index : nullptr, tok_div, cs);
    check(gu_tag, stream);
    launch_hit_swiglu_q8(fast, sv.gate_up, sv.h_q8_0, sv.h_scales, cap, x_scales, stream, swiglu_tag);
    launch_hit_down(fast, blob_base, slot_index, dst_index, blob_bytes, sv.h_q8_0,
                    x_scales != nullptr ? sv.h_scales : nullptr, out, cap, d_count, cs);
    check(down_tag, stream);
}

// Plan v0.3 P4 token graph: one warp; k <= 32.
__global__ void __launch_bounds__(32)
hit_select_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row, int k,
                  int n_expert, int32_t* __restrict__ slot, int32_t* __restrict__ dst,
                  int32_t* __restrict__ count) {
    const int lane = threadIdx.x;
    int s = -1;
    if (lane < k) {
        const int e = ids[lane];
        if (e >= 0 && e < n_expert) s = res_row[e];
    }
    const unsigned hit = (unsigned) __ballot_sync(kWarpFullMask, s >= 0);
    if (s >= 0) {
        const int at = __popc(hit & ((1u << lane) - 1u));
        slot[at] = s;
        dst[at] = lane;
    }
    if (lane == 0) *count = __popc(hit);
}

// Plan v0.3 P6: up to 128 routed entries; four warps, ballots compacted in entry order.
static_assert(4u * sizeof(int) <= kGfx1101MaxLdsBytes,
              "hit_select_multi_kernel LDS exceeds gfx1101 65536 B/CU budget");
__global__ void __launch_bounds__(128)
hit_select_multi_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ res_row, int n,
                        int n_expert, int32_t* __restrict__ slot, int32_t* __restrict__ dst,
                        int32_t* __restrict__ count) {
    __shared__ int warp_count[4];
    const int i = threadIdx.x, lane = i & 31, warp = i >> 5;
    int s = -1;
    if (i < n) {
        const int e = ids[i];
        if (e >= 0 && e < n_expert) s = res_row[e];
    }
    const unsigned hit = (unsigned) __ballot_sync(kWarpFullMask, s >= 0);
    if (lane == 0) warp_count[warp] = __popc(hit);
    s2_sync_lds();
    int before = 0;
    for (int w = 0; w < warp; ++w) before += warp_count[w];
    if (s >= 0) {
        const int at = before + __popc(hit & ((1u << lane) - 1u));
        slot[at] = s;
        dst[at] = i;
    }
    if (i == 0) *count = warp_count[0] + warp_count[1] + warp_count[2] + warp_count[3];
}

__global__ void __launch_bounds__(THREADS)
add_hits_kernel(float* __restrict__ parts, const float* __restrict__ hit_out,
                const int32_t* __restrict__ dst, const int32_t* __restrict__ count, int n_embd) {
    const int h = blockIdx.y;
    if (h >= *count) return;
    const size_t row = (size_t) dst[h] * (size_t) n_embd;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_embd; i += gridDim.x * blockDim.x)
        parts[row + i] += hit_out[row + i];
}

__global__ void __launch_bounds__(THREADS)
add_hits_vec4_kernel(float4* __restrict__ parts4, const float4* __restrict__ hit_out4,
                     const int32_t* __restrict__ dst, const int32_t* __restrict__ count, int n4) {
    const int h = blockIdx.y;
    if (h >= *count) return;
    const size_t row4 = (size_t) dst[h] * (size_t) n4;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += gridDim.x * blockDim.x) {
        float4 p = parts4[row4 + i];
        const float4 a = __ldg(hit_out4 + row4 + i);
        p.x += a.x;
        p.y += a.y;
        p.z += a.z;
        p.w += a.w;
        parts4[row4 + i] = p;
    }
}

// Plan v0.3 P6: experts GROUPED.
constexpr int GU_CHUNKS = (H / 32 + 31) / 32;
constexpr int GMAX = 8;
constexpr int kGroupPasses = (kVerifyMaxT + GMAX - 1) / GMAX;
static_assert(kGroupPasses * GMAX >= kVerifyMaxT, "a verify window's group can exceed the passes' entries");
constexpr int GU_ROWS = 32;                      // gate/up rows per block: 4 per warp
constexpr int D_ROWS = 64;                       // down rows per block: 8 per warp

static_assert(sizeof(int) * GMAX * (H / 4u) + sizeof(float) * GMAX * (H / 32u) <= kGfx1101MaxLdsBytes,
              "gu_grouped_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * GMAX * (FF / 4u) + sizeof(float) * GMAX * (FF / 32u) <= kGfx1101MaxLdsBytes,
              "down_grouped_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * 8u * GMAX * (H / 32u) + sizeof(int2) * GMAX * (H / 32u) <= kGfx1101MaxLdsBytes,
              "gu_grouped_t_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * 8u * GMAX * (FF / 32u) + sizeof(int2) * GMAX * (FF / 32u) <= kGfx1101MaxLdsBytes,
              "down_grouped_t_kernel LDS exceeds gfx1101 65536 B/CU budget");
static_assert(sizeof(int) * (128u * 4u + 129u) <= kGfx1101MaxLdsBytes,
              "group_resident_kernel LDS exceeds gfx1101 65536 B/CU budget");

__device__ __forceinline__ float chunk_dot(uint2 cb, const int* xw, float dw, float dx) {
    const uint8_t* cbytes = (const uint8_t*) &cb;
    int s = 0, hx = 0;
    const int ones = 0x01010101;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int cw = expand_byte_codes(cbytes[j]);
        s = STRATA_DP4A(cw, xw[j], s);
        hx = STRATA_DP4A(ones, xw[j], hx);
    }
    return dw * dx * (float) (s - hx);
}

template <int SKIP>
__global__ void __launch_bounds__(THREADS)
gu_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                  const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales,
                  float* __restrict__ gate_up, int cap_entries) {
    __shared__ int xs_q[GMAX][H / 4];
    __shared__ float xs_d[GMAX][H / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (SKIP > 0 && ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (H / 32); i += blockDim.x) {
        const int k = i / (H / 32), c = i - k * (H / 32);
        const uint8_t* xb = x_q8_0 + (size_t) ent_tok[e0 + k] * (size_t) (H / 32) * 34 + (size_t) c * 34;
        xs_d[k][c] = x_scales ? x_scales[(size_t) ent_tok[e0 + k] * (H / 32) + c] : f16_at(xb);
        stage_q8_words(xb, &xs_q[k][c * 8]);
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    for (int rr = warp; rr < GU_ROWS; rr += 8) {
        const int i = row0 + rr;
        const uint8_t* codes = blob + (size_t) i * ROW_GU;
        const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
        uint2 cb[GU_CHUNKS];
        float dw[GU_CHUNKS];
#pragma unroll
        for (int q = 0; q < GU_CHUNKS; ++q) {
            const int c = lane + 32 * q;
            if (c < H / 32) {
                cb[q] = *(const uint2*) (codes + (size_t) c * 8);
                dw[q] = f16_at(scales + (size_t) (c >> 1) * 2);
            }
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c >= H / 32) break;
                acc += chunk_dot(cb[q], &xs_q[k][c * 8], dw[q], xs_d[k][c]);
            }
            const float sum = warp_sum(acc);
            if (lane == 0) {
                const int e = e0 + k, r = i >> 1;
                const size_t base = (i & 1) ? ((size_t) cap_entries * FF + (size_t) e * FF) : ((size_t) e * FF);
                gate_up[base + (size_t) r] = sum;
            }
        }
    }
}

template <int SKIP>
__global__ void __launch_bounds__(THREADS)
down_grouped_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                    const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                    float* __restrict__ out) {
    __shared__ int hs_q[GMAX][FF / 4];
    __shared__ float hs_d[GMAX][FF / 32];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (SKIP > 0 && ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    for (int i = t; i < ne * (FF / 32); i += blockDim.x) {
        const int k = i / (FF / 32), c = i - k * (FF / 32);
        const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) (FF / 32) * 34 + (size_t) c * 34;
        hs_d[k][c] = h_scales ? h_scales[(size_t) (e0 + k) * (FF / 32) + c] : f16_at(xb);
        stage_q8_words(xb, &hs_q[k][c * 8]);
    }
    s2_sync_lds();
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    for (int rr = warp; rr < D_ROWS; rr += 8) {
        const int r = row0 + rr;
        const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
        const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
        const int c = lane;
        uint2 cb = make_uint2(0, 0);
        float dw = 0.0f;
        if (c < FF / 32) {
            cb = *(const uint2*) (codes + (size_t) c * 8);
            dw = f16_at(scales + (size_t) (c >> 1) * 2);
        }
        for (int k = 0; k < ne; ++k) {
            float acc = 0.0f;
            if (c < FF / 32) acc += chunk_dot(cb, &hs_q[k][c * 8], dw, hs_d[k][c]);
            const float sum = warp_sum(acc);
            if (lane == 0) out[(size_t) ent_dst[e0 + k] * H + r] = sum;
        }
    }
}

// Stages chunk `i = k * NC + c` of a group: its regrouped words at `xs_w[j * STRIDE + i]` and (dx, hx) at `xs_dh[i]`.
template <int STRIDE>
__device__ __forceinline__ void stage_chunk(const uint8_t* __restrict__ xb, float dx, int* xs_w, int2* xs_dh, int i) {
    int X[8];
    const int hx = load_x_chunk(xb, X);
#pragma unroll
    for (int j = 0; j < 8; ++j) xs_w[j * STRIDE + i] = X[j];
    xs_dh[i] = make_int2(__float_as_int(dx), hx);
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS)
gu_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                    const uint8_t* __restrict__ x_q8_0, const float* __restrict__ x_scales,
                    float* __restrict__ gate_up, int cap_entries) {
    constexpr int NC = H / 32;
    __shared__ int xs_w[8 * MAX_E * NC];
    __shared__ int2 xs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * GU_ROWS;
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const int tok = ent_tok[e0 + k];
                const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = x_scales ? x_scales[(size_t) tok * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, xs_w, xs_dh, t);
            }
            s2_sync_lds();
#pragma unroll 1
            for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
                const int i = row0 + 2 * pp;
                const uint8_t* codes = blob + (size_t) i * ROW_GU;
                const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c < NC) {
                        int m0[8], m1[8], X[8];
                        expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                        expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1);
                        const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                        const float dw1 = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                        load_staged_x(xs_w, NC, c, X);
                        const int2 dh = xs_dh[c];
                        const float dx = __int_as_float(dh.x);
                        acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                        acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                    }
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const int tok = ent_tok[e0 + k];
            const uint8_t* xb = x_q8_0 + (size_t) tok * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = x_scales ? x_scales[(size_t) tok * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, xs_w, xs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < GU_ROWS / 2; pp += 8) {
            const int i = row0 + 2 * pp;
            const uint8_t* codes = blob + (size_t) i * ROW_GU;
            const uint8_t* scales = blob + O_GU_SCALES + (size_t) i * SC_GU * 2;
            int m0[GU_CHUNKS][8], m1[GU_CHUNKS][8];
            float dw0[GU_CHUNKS], dw1[GU_CHUNKS];
#pragma unroll
            for (int q = 0; q < GU_CHUNKS; ++q) {
                const int c = lane + 32 * q;
                if (c < NC) {
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0[q]);
                    expand_codes(*(const uint2*) (codes + ROW_GU + (size_t) c * 8), m1[q]);
                    dw0[q] = f16_ld(scales + (size_t) (c >> 1) * 2);
                    dw1[q] = f16_ld(scales + SC_GU * 2 + (size_t) (c >> 1) * 2);
                }
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
                for (int q = 0; q < GU_CHUNKS; ++q) {
                    const int c = lane + 32 * q;
                    if (c >= NC) break;
                    const int at = k * NC + c;
                    int X[8];
                    load_staged_x(xs_w, MAX_E * NC, at, X);
                    const int2 dh = xs_dh[at];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0[q] * dx * (float) (chunk_s(m0[q], X) - dh.y);
                    acc1 += dw1[q] * dx * (float) (chunk_s(m1[q], X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const int e = e0 + k, r = i >> 1;
                    gate_up[(size_t) e * FF + (size_t) r] = s0;
                    gate_up[(size_t) cap_entries * FF + (size_t) e * FF + (size_t) r] = s1;
                }
            }
        }
    }
}

template <int SKIP, int MAX_E = GMAX>
__global__ void __launch_bounds__(THREADS)
down_grouped_t_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                      const uint8_t* __restrict__ h_q8_0, const float* __restrict__ h_scales,
                      float* __restrict__ out) {
    constexpr int NC = FF / 32;
    __shared__ int hs_w[8 * MAX_E * NC];
    __shared__ int2 hs_dh[MAX_E * NC];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g] + SKIP, ne = min(grp_start[g + 1] - e0, GMAX);
    if (ne <= 0) return;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int row0 = blockIdx.x * D_ROWS;
    if constexpr (MAX_E == 1) {
        for (int k = 0; k < ne; ++k) {
            if (k > 0) s2_sync_lds();
            if (t < NC) {
                const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) t * 34;
                const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + t] : f16_ld(xb);
                stage_chunk<NC>(xb, dx, hs_w, hs_dh, t);
            }
            s2_sync_lds();
            for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
                const int r = row0 + 2 * pp;
                const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
                const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
                const int c = lane;
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    int m0[8], m1[8], X[8];
                    expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                    expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                    const float dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                    const float dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
                    load_staged_x(hs_w, NC, c, X);
                    const int2 dh = hs_dh[c];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                    acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    } else {
        for (int i = t; i < ne * NC; i += blockDim.x) {
            const int k = i / NC, c = i - k * NC;
            const uint8_t* xb = h_q8_0 + (size_t) (e0 + k) * (size_t) NC * 34 + (size_t) c * 34;
            const float dx = h_scales ? h_scales[(size_t) (e0 + k) * NC + c] : f16_ld(xb);
            stage_chunk<MAX_E * NC>(xb, dx, hs_w, hs_dh, i);
        }
        s2_sync_lds();
        for (int pp = warp; pp < D_ROWS / 2; pp += 8) {
            const int r = row0 + 2 * pp;
            const uint8_t* codes = blob + O_D_CODES + (size_t) r * ROW_D;
            const uint8_t* scales = blob + O_D_SCALES + (size_t) r * SC_D * 2;
            const int c = lane;
            int m0[8], m1[8];
            float dw0 = 0.0f, dw1 = 0.0f;
            if (c < NC) {
                expand_codes(*(const uint2*) (codes + (size_t) c * 8), m0);
                expand_codes(*(const uint2*) (codes + ROW_D + (size_t) c * 8), m1);
                dw0 = f16_ld(scales + (size_t) (c >> 1) * 2);
                dw1 = f16_ld(scales + SC_D * 2 + (size_t) (c >> 1) * 2);
            }
            for (int k = 0; k < ne; ++k) {
                float acc0 = 0.0f, acc1 = 0.0f;
                if (c < NC) {
                    const int at = k * NC + c;
                    int X[8];
                    load_staged_x(hs_w, MAX_E * NC, at, X);
                    const int2 dh = hs_dh[at];
                    const float dx = __int_as_float(dh.x);
                    acc0 += dw0 * dx * (float) (chunk_s(m0, X) - dh.y);
                    acc1 += dw1 * dx * (float) (chunk_s(m1, X) - dh.y);
                }
                const float s0 = warp_sum(acc0);
                const float s1 = warp_sum(acc1);
                if (lane == 0) {
                    const size_t o = (size_t) ent_dst[e0 + k] * H + (size_t) r;
                    out[o] = s0;
                    out[o + 1] = s1;
                }
            }
        }
    }
}

// Plan v0.3 P6: groups built on the device when every expert is resident at `base + id * blob` (the MTP layer).
__global__ void __launch_bounds__(128)
group_resident_kernel(const int32_t* __restrict__ ids, int n, int k_per_tok, const uint8_t* base,
                      long long blob, unsigned long long* __restrict__ grp_ptr,
                      int32_t* __restrict__ grp_start, int32_t* __restrict__ counts,
                      int32_t* __restrict__ ent_dst, int32_t* __restrict__ ent_tok) {
    __shared__ int e_s[128], first_s[128], size_s[128], gidx_s[128], gstart_s[129];
    const int i = threadIdx.x;
    const int e = i < n ? ids[i] : -1;
    e_s[i] = e;
    s2_sync_lds();
    int first = i, rank = 0, size = 0;
    if (i < n) {
        for (int j = 0; j < i; ++j)
            if (e_s[j] == e) { if (first == i) first = j; ++rank; }
        if (first == i)
            for (int j = i; j < n; ++j) size += e_s[j] == e;
    }
    first_s[i] = first;
    size_s[i] = (i < n && first == i) ? size : 0;
    s2_sync_lds();
    if (i == 0) {
        int gi = 0, acc = 0;
        for (int j = 0; j < n; ++j)
            if (first_s[j] == j) {
                gidx_s[j] = gi;
                gstart_s[gi] = acc;
                grp_ptr[gi] = (unsigned long long) (base + (size_t) e_s[j] * (size_t) blob);
                grp_start[gi] = acc;
                acc += size_s[j];
                ++gi;
            }
        grp_start[gi] = acc;
        counts[0] = gi;
        counts[1] = acc;
    }
    s2_sync_lds();
    if (i < n) {
        const int at = gstart_s[gidx_s[first]] + rank;
        ent_dst[at] = i;
        ent_tok[at] = i / k_per_tok;
    }
}

void grouped_s2_impl(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                     const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream,
                     int max_group) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (max_group < 1 || max_group > kGroupPasses * GMAX) {
        std::fprintf(stderr, "moe_grouped_s2: a group of %d entries, at most %d\n", max_group, kGroupPasses * GMAX);
        std::exit(1);
    }
    constexpr bool kWide = kGroupPasses > 1;
    const bool second = kWide && max_group > GMAX;
    cudaStream_t cs = (cudaStream_t) stream;
    const GroupedScratchView sv = carve_grouped_scratch(scratch, cap_entries);
    const bool fast = new_grouped(x_q8_0, scratch);
    const bool single_entry = cap_entries <= 16 && !second;
    {
        const dim3 grid((unsigned) (2 * FF / GU_ROWS), (unsigned) cap_groups);
        if (fast) {
            if (single_entry)
                gu_grouped_t_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                    x_scales, sv.gate_up, (int) cap_entries);
            else
                gu_grouped_t_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                 x_scales, sv.gate_up, (int) cap_entries);
            if constexpr (kWide)
                if (second)
                    gu_grouped_t_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                        x_scales, sv.gate_up, (int) cap_entries);
        } else {
            gu_grouped_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0, x_scales,
                                                           sv.gate_up, (int) cap_entries);
            if constexpr (kWide)
                if (second)
                    gu_grouped_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                      x_scales, sv.gate_up, (int) cap_entries);
        }
        check("moe_grouped_s2/gu", stream);
    }
    launch_hit_swiglu_q8(fast, sv.gate_up, sv.h_q8_0, sv.h_scales, cap_entries, x_scales, stream,
                         "moe_grouped_s2/swiglu_q8");
    {
        const dim3 grid((unsigned) (H / D_ROWS), (unsigned) cap_groups);
        const float* hs = x_scales != nullptr ? sv.h_scales : nullptr;
        if (fast) {
            if (single_entry)
                down_grouped_t_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                      sv.h_q8_0, hs, out);
            else
                down_grouped_t_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                   sv.h_q8_0, hs, out);
            if constexpr (kWide)
                if (second)
                    down_grouped_t_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                          sv.h_q8_0, hs, out);
        } else {
            down_grouped_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                             sv.h_q8_0, hs, out);
            if constexpr (kWide)
                if (second)
                    down_grouped_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                        sv.h_q8_0, hs, out);
        }
        check("moe_grouped_s2/down", stream);
    }
}

}  // namespace

void moe_grouped_select_old(int old) { g_select_old.store(old < 0 ? -1 : (old != 0 ? 1 : 0)); }

int moe_grouped_last_path() { return g_last_path.exchange(-1, std::memory_order_relaxed); }

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    if (n_hits <= 0) return 0;
    const uint64_t gu = (uint64_t) n_hits * (uint64_t) (2 * n_ff) * 4;
    const uint64_t q8 = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 34;
    const uint64_t hs = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 4;
    const uint64_t xh = (uint64_t) (n_embd / 32) * 4;
    return ((gu + 15) & ~15ull) + ((q8 + 15) & ~15ull) + 2 * ((hs + 15) & ~15ull) +
           ((xh + 15) & ~15ull);
}

void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                        int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out,
                        void* stream, const float* x_scales) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, nullptr, n_hits, blob_bytes, x_q8_0, x_scales, 0,
                        scratch, out, stream, "moe_hit_grouped_s2/gu", "moe_hit_grouped_s2/swiglu_q8",
                        "moe_hit_grouped_s2/down");
}

void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    if (k < 1 || k > 32) { std::fprintf(stderr, "moe_hit_select: k must be 1..32\n"); std::exit(1); }
    hit_select_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, res_row, k, n_expert, slot, dst, count);
    check("moe_hit_select", stream);
}

void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, x_scales, 0,
                        scratch, out, stream, "moe_hit_grouped_s2_dev/gu", "moe_hit_grouped_s2_dev/swiglu_q8",
                        "moe_hit_grouped_s2_dev/down");
}

void moe_hit_select_multi(const int32_t* ids, const int32_t* res_row, int n, int n_expert, int32_t* slot, int32_t* dst,
                          int32_t* count, void* stream) {
    if (n < 1 || n > 128) { std::fprintf(stderr, "moe_hit_select_multi: n must be 1..128\n"); std::exit(1); }
    hit_select_multi_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, res_row, n, n_expert, slot, dst, count);
    check("moe_hit_select_multi", stream);
}

void moe_hit_grouped_s2_multi(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                              const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                              const float* x_scales, int k_per_token, void* scratch, float* out, void* stream) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, x_scales, k_per_token,
                        scratch, out, stream, "moe_hit_grouped_s2_multi/gu", "moe_hit_grouped_s2_multi/swiglu_q8",
                        "moe_hit_grouped_s2_multi/down");
}

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    if (n < 1 || n > 128) { std::fprintf(stderr, "moe_group_resident: n must be 1..128\n"); std::exit(1); }
    group_resident_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, n, k_per_tok, base, (long long) blob, grp_ptr,
                                                               grp_start, counts, ent_dst, ent_tok);
    check("moe_group_resident", stream);
}

void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    grouped_s2_impl(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales,
                    scratch, out, stream, GMAX);
}

#if STRATA_VERIFY_MAX_T > 8
void moe_grouped_s2_wide(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                         const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream,
                         int max_group) {
    grouped_s2_impl(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales,
                    scratch, out, stream, max_group);
}
#endif

void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    if (cap <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if ((n_embd & 3) == 0 && is_aligned16(parts) && is_aligned16(hit_out)) {
        const int n4 = (int) (n_embd >> 2);
        const unsigned bx = (unsigned) ((n4 + THREADS - 1) / THREADS < 8 ? (n4 + THREADS - 1) / THREADS : 8);
        add_hits_vec4_kernel<<<dim3(bx, (unsigned) cap), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(parts), reinterpret_cast<const float4*>(hit_out), dst, count, n4);
    } else {
        const unsigned bx = (unsigned) ((n_embd + THREADS - 1) / THREADS < 8 ? (n_embd + THREADS - 1) / THREADS : 8);
        add_hits_kernel<<<dim3(bx, (unsigned) cap), THREADS, 0, cs>>>(parts, hit_out, dst, count, (int) n_embd);
    }
    check("moe_hit_add", stream);
}

void moe_hit_grouped_s2_cpu_order(const uint8_t* blob_base, const int32_t* slot_index,
                                  const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes,
                                  const uint8_t* x_q8_0, void* scratch, float* out, void* stream,
                                  const float* x_scales, float* gate_up_trace) {
    if (n_hits <= 0) return;
    if (x_scales == nullptr) {
        std::fprintf(stderr, "moe_hit_grouped_s2_cpu_order requires fp32 activation scales\n");
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const uint64_t gu_bytes = ((uint64_t) n_hits * 2 * FF * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) n_hits * (FF / 32) * 34 + 15) & ~15ull;
    const uint64_t scale_bytes = ((uint64_t) n_hits * (FF / 32) * 4 + 15) & ~15ull;
    float* gu = (float*) scratch;
    uint8_t* hq = (uint8_t*) scratch + gu_bytes;
    float* hs = (float*) (hq + q8_bytes);
    float* hh = (float*) ((uint8_t*) hs + scale_bytes);
    float* xh = (float*) ((uint8_t*) hh + scale_bytes);
    activation_correction_kernel<<<(H / 32 + THREADS - 1) / THREADS, THREADS, 0, cs>>>(
        x_q8_0, x_scales, xh, H / 32);
    check("cpu_order/input_correction", stream);
    const int rows_per_block = THREADS / 8;
    cpu_order_projection_kernel<false><<<(unsigned) ((n_hits * 2 * FF + rows_per_block - 1) / rows_per_block),
                                         THREADS, 0, cs>>>(
        blob_base, slot_index, dst_index, blob_bytes, x_q8_0, x_scales, xh, gu, (int) n_hits);
    check("cpu_order/gate_up", stream);
    if (gate_up_trace != nullptr &&
        cudaMemcpyAsync(gate_up_trace, gu, (size_t) n_hits * 2 * FF * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
        std::fprintf(stderr, "cpu_order/gate_up_trace copy failed\n");
        std::exit(1);
    }
    cpu_order_swiglu_kernel<<<(unsigned) ((n_hits * FF + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        gu, (int) n_hits * FF);
    check("cpu_order/swiglu", stream);
    cpu_order_quantize_kernel<<<(unsigned) ((n_hits * (FF / 32) + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        gu, hq, hs, hh, (int) n_hits * (FF / 32));
    check("cpu_order/intermediate_quantize", stream);
    cpu_order_projection_kernel<true><<<(unsigned) ((n_hits * H + rows_per_block - 1) / rows_per_block),
                                        THREADS, 0, cs>>>(
        blob_base, slot_index, dst_index, blob_bytes, hq, hs, hh, out, (int) n_hits);
    check("cpu_order/down", stream);
}

}  // namespace strata::kernels
