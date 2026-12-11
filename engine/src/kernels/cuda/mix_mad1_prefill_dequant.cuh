#pragma once
// Split compilation unit part of mix_mad1_gfx1101.cu: Wave 4E+ batched prefill WMMA,
// router top-k, GPU router plan, BM64 template split, and LoRA prefill kernels.
// Included exclusively by mix_mad1_gfx1101.cu at file scope.

namespace strata::kernels {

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

}  // namespace strata::kernels
