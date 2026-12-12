// src/ling32/ling32_kernels.cu - CUDA kernels of the Ling-3.2-Air engine.  Written for this engine from the maths of the model
// (docs 02 / 05 of the hand-off pack and the upstream modeling file); the S_K superblock layout is the one of src/quant/sk_codecs.cpp.
// Built without fast-math: the float steps are IEEE, so the FWHT and the Q8_1 quantiser reproduce the CPU functions bit for bit.
#include "ling32_dev.cuh"

// RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) EXCLUSIVE.
#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {
int g_w2_nt = [] { const char* e = std::getenv("STRATA_L32_W2_NT"); return e ? std::atoi(e) : 0; }();
int g_w2_pack = [] { const char* e = std::getenv("STRATA_L32_W2_PACK"); return e ? std::atoi(e) : -1; }();   // AMD trunk GEMM from a coalesced repack of the S8 weights: 1 on, 0 off, -1 = by the device (on for gfx12)
int g_w2_etn = [] { const char* e = std::getenv("STRATA_L32_W2_ETN"); return e ? std::atoi(e) : 0; }();

#define L32_CHECK(call)                                                                                    \
    do {                                                                                                   \
        cudaError_t e_ = (call);                                                                           \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "ling32 CUDA error %s at %s:%d: %s\n", #call, __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::abort();                                                                                  \
        }                                                                                                  \
    } while (0)

namespace {

using namespace dev;

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "ling32_kernels requires Wave32 (gfx1101)");
#endif

__device__ __forceinline__ void l32k_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // gfx11 simm16: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float warp_sum32(float v) {
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    return v;
}

__device__ __forceinline__ float warp_max16(float v) {
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false)));
    v = fmaxf(v, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false)));
    return v;
}

template <bool FWHT>
__global__ void __launch_bounds__(128, 4) quant_q8_kernel(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) fwht128_warp(v, lane);
    q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}

__global__ void __launch_bounds__(128, 4) fwht128_kernel(const float* __restrict__ x, float* __restrict__ y, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    fwht128_warp(v, lane);
    *reinterpret_cast<float4*>(y + static_cast<size_t>(blk) * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

template <int CODE, int NT, bool Q8>
__global__ void __launch_bounds__(128, 4) gemv_sk_kernel(const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, int N, float* __restrict__ out,
                                                       int out_stride, int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    pdl_trigger();
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nsb = K >> 8;
    prefetch_row_l2(W + static_cast<size_t>(row) * nsb * Sk<CODE>::kBytes, nsb * Sk<CODE>::kBytes, lane);
    pdl_wait();
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    row_dot<CODE, NT, Q8>(W + static_cast<size_t>(row) * nsb * Sk<CODE>::kBytes, nsb, act, K, N, t0, lane, acc);
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = warp_sum32(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) {
                float* o = out + static_cast<size_t>(t0 + t) * out_stride + row;
                *o = accumulate ? *o + acc[t] : acc[t];
            }
    }
}

template <int CODE, int NT>
void launch_gemv_nt(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    const dim3 grid((rows + 3) / 4, (N + NT - 1) / NT);
    if (q8) gemv_sk_kernel<CODE, NT, true><<<grid, 128, 0, s>>>(W, rows, K, act, N, out, out_stride, accumulate);
    else gemv_sk_kernel<CODE, NT, false><<<grid, 128, 0, s>>>(W, rows, K, act, N, out, out_stride, accumulate);
}
template <int CODE>
void launch_gemv_code(const uint8_t* W, int rows, int K, const void* act, bool q8, int N, float* out, int out_stride, int accumulate, cudaStream_t s) {
    if (N <= 1) launch_gemv_nt<CODE, 1>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 4) launch_gemv_nt<CODE, 4>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else if (N <= 8) launch_gemv_nt<CODE, 8>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
    else launch_gemv_nt<CODE, 16>(W, rows, K, act, q8, N, out, out_stride, accumulate, s);
}

// ------------------------------------------------------------------------------------------------ float matrices, norms, embedding
// NR weight rows per warp for batches (L32-SPARK): the activation block of a token group is read once for NR rows instead of once per row (the 4096-token router gate was L2-bound at 1.2 TFLOP/s).
// Per output the arithmetic is the one of gemv_f32_kernel below, statement for statement (lane-strided float4 steps, the same expression, the same xor-shuffle reduction): bit-identical results.
template <int NT, int NR>
__global__ void __launch_bounds__(128, 2) gemv_f32_rows_kernel(const float* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row0 = (blockIdx.x * 4 + (threadIdx.x >> 5)) * NR;
    if (row0 >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NR][NT];
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = 0.0f;
    const float4* wr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) wr[r] = reinterpret_cast<const float4*>(W + static_cast<size_t>(min(row0 + r, rows - 1)) * K);
    for (int i = lane; i < (K >> 2); i += 32) {
        float4 w[NR];
#pragma unroll
        for (int r = 0; r < NR; ++r) w[r] = wr[r][i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K)[i];
#pragma unroll
            for (int r = 0; r < NR; ++r) acc[r][t] += w[r].x * xv.x + w[r].y * xv.y + w[r].z * xv.z + w[r].w * xv.w;
        }
    }
#pragma unroll
    for (int r = 0; r < NR; ++r)
#pragma unroll
        for (int t = 0; t < NT; ++t) acc[r][t] = warp_sum32(acc[r][t]);
    if (lane == 0)
#pragma unroll
        for (int r = 0; r < NR; ++r)
#pragma unroll
            for (int t = 0; t < NT; ++t)
                if (row0 + r < rows && t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row0 + r] = acc[r][t];
}

template <int NT>
__global__ void __launch_bounds__(128, 4) gemv_f32_kernel(const float* __restrict__ W, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const float4* wr = reinterpret_cast<const float4*>(W + static_cast<size_t>(row) * K);
    for (int i = lane; i < (K >> 2); i += 32) {
        const float4 w = wr[i];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K)[i];
            acc[t] += w.x * xv.x + w.y * xv.y + w.z * xv.z + w.w * xv.w;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = warp_sum32(acc[t]);
    if (lane == 0)
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) out[static_cast<size_t>(t0 + t) * rows + row] = acc[t];
}

__global__ void __launch_bounds__(256, 4) rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ gamma, float eps, float* __restrict__ y, int D) {
    const float* xr = x + static_cast<size_t>(blockIdx.x) * D;
    float* yr = y + static_cast<size_t>(blockIdx.x) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    __shared__ float part[32];
    ss = warp_sum32(ss);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = ss;
    l32k_lds_barrier();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x >> 5) ? part[threadIdx.x] : 0.0f;
        v = warp_sum32(v);
        if (threadIdx.x == 0) part[0] = v;
    }
    l32k_lds_barrier();
    const float r = 1.0f / sqrtf(part[0] / static_cast<float>(D) + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * r * (gamma ? gamma[i] : 1.0f);
}

__global__ void __launch_bounds__(256, 4) embed_s8k_kernel(const uint8_t* __restrict__ W, int D, const int* __restrict__ ids, float* __restrict__ x) {
    const int nsb = D >> 8;
    const uint8_t* row = W + static_cast<size_t>(ids[blockIdx.x]) * nsb * 262;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const uint8_t* blk = row + (i >> 8) * 262;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const float eff = Dh * (static_cast<float>(blk[2 + ((i & 255) >> 6)]) / 255.0f);
        x[static_cast<size_t>(blockIdx.x) * D + i] = static_cast<float>(static_cast<int8_t>(blk[6 + (i & 255)])) * eff;
    }
}


// RDNA3 WMMA trunk GEMM is provided by ling32_wmma2.inc (dead CUDA PTX gemm_sk_tc_kernel stripped).


// ------------------------------------------------------------------------------------------------ packed S8_K (decode GEMV)
// A S8_K matrix repacked at load: q int8 [rows][K] (16-byte aligned rows) and the group scales eff = D * (u / 255) as fp32 [rows][K / 64] (the exact value the superblock path computes).
// One warp per row, 16 weights per lane and step in one 16-byte load, the group scale shared by 4 lanes.
__global__ void __launch_bounds__(256, 4) repack_s8_kernel(const uint8_t* __restrict__ W, int rows, int K, int8_t* __restrict__ q, float* __restrict__ sc) {
    const int nsb = K >> 8;
    const size_t total = static_cast<size_t>(rows) * nsb * 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t g = i & 3, sbi = i >> 2;               // group within the superblock, superblock index (row * nsb + sb)
        const uint8_t* blk = W + sbi * 262;
        const float Dh = __half2float(__ushort_as_half(static_cast<unsigned short>(blk[0] | (blk[1] << 8))));
        const size_t row = sbi / nsb, sb = sbi % nsb;
        sc[row * (K >> 6) + sb * 4 + g] = Dh * (static_cast<float>(blk[2 + g]) / 255.0f);
        int8_t* dst = q + row * K + sb * 256 + g * 64;
        for (int j = 0; j < 64; ++j) dst[j] = static_cast<int8_t>(blk[6 + g * 64 + j]);
    }
}

template <int NT>
__global__ void __launch_bounds__(128, 4) gemv_s8p_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, int rows, int K, const float* __restrict__ x, int N, float* __restrict__ out, int out_stride,
                                                       int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, t0 = blockIdx.y * NT, nch = K >> 4;
    float acc[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = 0.0f;
    const uint4* qr = reinterpret_cast<const uint4*>(q + static_cast<size_t>(row) * K);
    const float* sr = sc + static_cast<size_t>(row) * (K >> 6);
    for (int c = lane; c < nch; c += 32) {
        const uint4 w = qr[c];
        const float s = sr[c >> 2];
        const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            if (t0 + t >= N) break;
            const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0 + t) * K + static_cast<size_t>(c) * 16);
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 xv = xp[j];
                d += static_cast<float>(static_cast<int8_t>(ww[j] & 0xFFu)) * xv.x;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 8) & 0xFFu)) * xv.y;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 16) & 0xFFu)) * xv.z;
                d += static_cast<float>(static_cast<int8_t>((ww[j] >> 24) & 0xFFu)) * xv.w;
            }
            acc[t] += s * d;
        }
    }
#pragma unroll
    for (int t = 0; t < NT; ++t) acc[t] = warp_sum32(acc[t]);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < NT; ++t)
            if (t0 + t < N) {
                float* o = out + static_cast<size_t>(t0 + t) * out_stride + row;
                *o = accumulate ? *o + acc[t] : acc[t];
            }
    }
}


// ------------------------------------------------------------------------------------------------ packed S8_K for single-token decode
// An S8_K matrix repacked once at load into q int8 [rows][K] (payload bytes in row order, 256 B per superblock) and eff fp32 [rows][K / 64] = D * (u / 255) (the exact value row_dot computes per group):
// a lane then reads its 8 weights of a superblock as ONE aligned 8-byte word and the group scale as one float, instead of 8 byte loads at odd addresses + 3 more.  The arithmetic per lane is the one of row_dot
// (float activation, N = 1): s = sum_j q_j x_j in order, acc += eff * s per superblock, then the same butterfly: the results are bit-identical to gemv_sk.
__global__ void __launch_bounds__(128, 4) gemv_s8p1_kernel(const int8_t* __restrict__ q, const float* __restrict__ ep, int rows, int K, const float* __restrict__ x, float* __restrict__ out, int accumulate) {
    const int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    pdl_trigger();
    if (row >= rows) return;
    const int lane = threadIdx.x & 31, nsb = K >> 8;
    const int g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    const int8_t* qr = q + static_cast<size_t>(row) * K;
    const float* er = ep + static_cast<size_t>(row) * (K >> 6);
    prefetch_row_l2(qr, K, lane);
    prefetch_row_l2(er, (K >> 6) * 4, lane);
    pdl_wait();
    float acc = 0.0f;
#pragma unroll 2
    for (int sb = 0; sb < nsb; ++sb) {
        const float eff = er[sb * 4 + g];
        const uint2 w = *reinterpret_cast<const uint2*>(qr + sb * 256 + idx0);
        const float4* xp = reinterpret_cast<const float4*>(x + sb * 256 + idx0);
        const float4 xa = xp[0], xb2 = xp[1];
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb2.x, xb2.y, xb2.z, xb2.w};
        const uint32_t ww[2] = {w.x, w.y};
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t byte = (ww[j >> 2] >> (8 * (j & 3))) & 0xFFu;
            s += static_cast<float>(static_cast<int8_t>(byte)) * xs[j];
        }
        acc += eff * s;
    }
    acc = warp_sum32(acc);
    if (lane == 0) {
        float* o = out + row;
        *o = accumulate ? *o + acc : acc;
    }
}

#define W2_SUNROLL 4
#include "ling32_wmma2.inc"

}  // namespace

const void* w2_split_acts(const float* x, size_t rows_n, int K, int mode, cudaStream_t s, size_t* dl, size_t* dm) {
    return (mode & 1) ? w2_split_impl<1>(x, rows_n, K, s, dl, dm) : w2_split_impl<0>(x, rows_n, K, s, dl, dm);
}
void w2_reserve(cudaStream_t s) {
    if (g_w2_pack > 0) (void)w2p_scratch(s);   // the repack scratch of the packed trunk GEMM, taken here with the other scratch (before the KV cache); nullptr = no room, the unpacked kernel is used
    std::lock_guard<std::mutex> lk(w2_mu());
    W2Scratch& sc = w2_map()[s];
    if (!sc.p) {
        sc.cap = static_cast<size_t>(1024) * 8192;
        if (cudaMalloc(reinterpret_cast<void**>(&sc.p), w2_scratch_halves(sc.cap) * sizeof(__half)) != cudaSuccess) { std::fprintf(stderr, "ling32: no memory for the split activations\n"); std::abort(); }
    }
}

// ------------------------------------------------------------------------------------------------ host launchers
void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    const int n128 = M * (K / 128);
    const int blocks = (n128 + 3) / 4;
    if (fwht) quant_q8_kernel<true><<<blocks, 128, 0, s>>>(x, out, n128);
    else quant_q8_kernel<false><<<blocks, 128, 0, s>>>(x, out, n128);
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    const int n128 = M * (K / 128);
    fwht128_kernel<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}



void repack_s8(const uint8_t* W, int rows, int K, int8_t* q, float* sc, cudaStream_t s) {
    const size_t total = static_cast<size_t>(rows) * (K >> 6);
    const unsigned grid = static_cast<unsigned>(std::min<size_t>(4096, std::max<size_t>(1, (total + 255) / 256)));
    repack_s8_kernel<<<grid, 256, 0, s>>>(W, rows, K, q, sc);
}

void gemv_s8p(const int8_t* q, const float* sc, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (N <= 1) gemv_s8p_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(q, sc, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
    else gemv_s8p_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(q, sc, rows, K, x, N, out, out_stride, accumulate ? 1 : 0);
}

void gemv_s8p1(const int8_t* q, const float* ep, int rows, int K, const float* x, float* out, bool accumulate, cudaStream_t s) {
    gemv_s8p1_kernel<<<(rows + 3) / 4, 128, 0, s>>>(q, ep, rows, K, x, out, accumulate ? 1 : 0);
}

int g_tc_min_n = 0;   // 0: the float / dp4a GEMV always; n > 0: float activations with at least n tokens go through the tensor-core GEMM

int g_tc_mode = 0;   // bit 0: split the activation in three fp16 terms (exact float); bit 1: a fresh accumulator per MMA, summed in fp32 (no long chain in the tensor core)

template <int CODE, int MODE>
static void launch_tc_mode(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    launch_w2<CODE, MODE>(W, rows, K, x, N, out, out_stride, accumulate, s);
}

template <int CODE>
static void launch_tc_code(const uint8_t* W, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    switch (g_tc_mode & 3) {
    case 1: launch_tc_mode<CODE, 1>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 2: launch_tc_mode<CODE, 2>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 3: launch_tc_mode<CODE, 3>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    default: launch_tc_mode<CODE, 0>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    }
}

void gemm_sk_tc(const uint8_t* W, int code, int rows, int K, const float* x, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    switch (code) {
    case 4: launch_tc_code<4>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 5: launch_tc_code<5>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 6: launch_tc_code<6>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    case 8: launch_tc_code<8>(W, rows, K, x, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemm_sk_tc: unknown S_K code %d\n", code); std::abort();
    }
}

void gemv_sk(const uint8_t* W, int code, int rows, int K, const void* act, bool act_q8, int N, float* out, int out_stride, bool accumulate, cudaStream_t s) {
    if (!act_q8 && g_tc_min_n > 0 && N >= g_tc_min_n && (K & 255) == 0) { gemm_sk_tc(W, code, rows, K, static_cast<const float*>(act), N, out, out_stride, accumulate, s); return; }
    switch (code) {
    case 2: launch_gemv_code<2>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 3: launch_gemv_code<3>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 4: launch_gemv_code<4>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 5: launch_gemv_code<5>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 6: launch_gemv_code<6>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    case 8: launch_gemv_code<8>(W, rows, K, act, act_q8, N, out, out_stride, accumulate, s); break;
    default: std::fprintf(stderr, "ling32: gemv_sk: unknown S_K code %d\n", code); std::abort();
    }
}

static bool gemv_f32_rows_on() {   // STRATA_L32_GATE_ROWS=0 turns the row-blocked batch kernel off (A/B); on by default, bit-identical to gemv_f32_kernel
    static const bool on = [] { const char* e = std::getenv("STRATA_L32_GATE_ROWS"); return !(e && e[0] == '0'); }();
    return on;
}
void gemv_f32(const float* W, int rows, int K, const float* x, int N, float* out, cudaStream_t s) {
    if (N <= 1) gemv_f32_kernel<1><<<dim3((rows + 3) / 4, N), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N <= 4) gemv_f32_kernel<4><<<dim3((rows + 3) / 4, (N + 3) / 4), 128, 0, s>>>(W, rows, K, x, N, out);
    else if (N >= 64 && rows % 4 == 0 && (K & 3) == 0 && gemv_f32_rows_on()) gemv_f32_rows_kernel<8, 4><<<dim3((rows + 15) / 16, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
    else gemv_f32_kernel<8><<<dim3((rows + 3) / 4, (N + 7) / 8), 128, 0, s>>>(W, rows, K, x, N, out);
}

void rmsnorm(const float* x, const float* gamma, float eps, float* y, int N, int D, cudaStream_t s) { rmsnorm_kernel<<<N, 256, 0, s>>>(x, gamma, eps, y, D); }

void embed_s8k(const uint8_t* W, int D, const int* ids, int N, float* x, cudaStream_t s) { embed_s8k_kernel<<<N, 256, 0, s>>>(W, D, ids, x); }

}  // namespace strata::ling32::gpu
