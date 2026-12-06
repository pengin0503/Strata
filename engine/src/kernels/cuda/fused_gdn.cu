// src/kernels/cuda/fused_gdn.cu - see include/strata/kernels/fused_gdn.hpp.
#include "strata/kernels/fused_gdn.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_runtime.h>
#ifndef STRATA_HIP_LDS_BARRIER
#define STRATA_HIP_LDS_BARRIER() __syncthreads()
#endif

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int S = 128;          // state size (rows = cols = 128)
static_assert(S == strata::core::kCompiledGeometry.ssm_state_size, "fused_gdn is compiled for core/geometry.hpp");
constexpr int RG = 4;           // row groups
constexpr int RPG = S / RG;     // 32 rows per thread
constexpr int kGdnLdsStride = S + 1;  // +1 float padding (129 dwords, gcd(129, 32) == 1) for bank-conflict-free LDS
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr float kGdnSubnormalFloor = 1.17549435e-38f;  // FLT_MIN

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "fused_gdn RDNA3/RDNA4 path requires Wave32");
#endif

#if defined(__gfx1101__)
#define STRATA_GDN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_GDN_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

// Bit-exact Wave32 butterfly reduction (XOR 16 -> 8 -> 4 -> 2 -> 1):
// Uses native RDNA3/RDNA4 DPP + permlanex16 (zero LDS traffic) on gfx11*/gfx12*,
// falling back to __shfl_xor_sync on CUDA and other HIP targets.
__device__ __forceinline__ float gdn_wave32_sum(float v) {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_GDN_DPP(val, ctrl) __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(val), ctrl, 0xf, 0xf, false))
    v += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(v), 0x76543210, 0xfedcba98, false, false));
    v += STRATA_GDN_DPP(v, 0x168);
    v += STRATA_GDN_DPP(v, 0x164);
    v += STRATA_GDN_DPP(v, 0x162);
    v += STRATA_GDN_DPP(v, 0x161);
#undef STRATA_GDN_DPP
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
#endif
    return v;
}

// SILU: the output gate is SiLU(z) (Qwen3.6, qwen35moe) instead of sigmoid(z) (Flash-Next); a compile-time flag, so
// the sigmoid instantiation is the kernel it was.
template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(S * RG, 2) gdn_step_norm_kernel(float* __restrict__ state, const float* __restrict__ q,
                                                               const float* __restrict__ k, const float* __restrict__ v,
                                                               const float* __restrict__ gate,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ z,
                                                               const float* __restrict__ gamma, float eps,
                                                               float* __restrict__ y, int h_k, int h_v) {
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][kGdnLdsStride];
    __shared__ float red_o[RG][kGdnLdsStride];
    __shared__ float wsum[S * RG / 32];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) + sizeof(wsum) <= kGfx1101MaxLdsBytes,
                  "gdn_step_norm_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int col = threadIdx.x;          // 0..127
    const int rg = threadIdx.y;           // 0..3
    const int tid = rg * S + col;
    const int qh = head % h_k;
    if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = q[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    __syncthreads();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][col] = kv;
    __syncthreads();
    const float kv_col = red_kv[0][col] + red_kv[1][col] + red_kv[2][col] + red_kv[3][col];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][col] = o;
    __syncthreads();
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = (red_o[0][col] + red_o[1][col] + red_o[2][col] + red_o[3][col]) * rsqrtf((float) S);
        sq_part = oc * oc;
    }
    // RMS over the head's 128 outputs: warps of row group 0 are threads 0..127.
    sq_part = gdn_wave32_sum(sq_part);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
        const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
        const float zz = z[head * S + col];
        if constexpr (SILU) y[head * S + col] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
        else y[head * S + col] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    }
}

__global__ void STRATA_GDN_LAUNCH_BOUNDS(S, 4) gdn_conv_l2_kernel(float* __restrict__ hist, const float* __restrict__ qkv,
                                                        const float* __restrict__ w, float* __restrict__ h,
                                                        int qk_heads, float eps) {
    __shared__ float part[S / 32];
    static_assert(sizeof(part) <= kGfx1101MaxLdsBytes, "gdn_conv_l2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int c = blockIdx.x * S + threadIdx.x;
    const float v0 = hist[c * 3], v1 = hist[c * 3 + 1], v2 = hist[c * 3 + 2], x = qkv[c];
    const float4 wv = reinterpret_cast<const float4*>(w)[c];
    float sum = v0 * wv.x + v1 * wv.y + v2 * wv.z + x * wv.w;
    hist[c * 3] = v1;
    hist[c * 3 + 1] = v2;
    hist[c * 3 + 2] = x;
    float y = sum / (1.0f + __expf(-sum));
    if ((int) blockIdx.x < qk_heads) {
        const float sq = gdn_wave32_sum(y * y);
        if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sq;
        __syncthreads();
        const float ss = part[0] + part[1] + part[2] + part[3];
        const float denom = fmaxf(ss + eps, kGdnSubnormalFloor);
        y *= isfinite(denom) ? rsqrtf(denom) : 0.0f;
    }
    h[c] = y;
}

__global__ void STRATA_GDN_LAUNCH_BOUNDS(256, 2) gdn_ab_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                     const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                     const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                     float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    acc = gdn_wave32_sum(acc);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : (v < -88.0f ? 0.0f : log1pf(__expf(v)));
        gate[r] = sp * ssm_a[r];
    }
}

// Opt-in STRATA_GDN_AB_SMALLBLK=1 (Delta-KLD=0): 1 Wave32 per block (64 blocks for Qwen4 hv=32) saturating all 60 CUs on gfx1101.
__global__ void STRATA_GDN_LAUNCH_BOUNDS(32, 4) gdn_ab_smallblk_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                                       const uint16_t* __restrict__ wb, const float* __restrict__ dt,
                                                                       const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                                       float* __restrict__ beta, int n, int h_v) {
    const int row = blockIdx.x, lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc = 0.0f;
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float4 xa = *reinterpret_cast<const float4*>(x + j * 8);
        const float4 xb = *reinterpret_cast<const float4*>(x + j * 8 + 4);
        acc = fmaf(__uint_as_float(wv.x << 16), xa.x, acc); acc = fmaf(__uint_as_float(wv.x & 0xffff0000u), xa.y, acc);
        acc = fmaf(__uint_as_float(wv.y << 16), xa.z, acc); acc = fmaf(__uint_as_float(wv.y & 0xffff0000u), xa.w, acc);
        acc = fmaf(__uint_as_float(wv.z << 16), xb.x, acc); acc = fmaf(__uint_as_float(wv.z & 0xffff0000u), xb.y, acc);
        acc = fmaf(__uint_as_float(wv.w << 16), xb.z, acc); acc = fmaf(__uint_as_float(wv.w & 0xffff0000u), xb.w, acc);
    }
    acc = gdn_wave32_sum(acc);
    if (lane != 0) return;
    if (is_beta) {
        beta[r] = 1.0f / (1.0f + __expf(-acc));
    } else {
        const float v = acc + dt[r];
        const float sp = v > 20.0f ? v : (v < -88.0f ? 0.0f : log1pf(__expf(v)));
        gate[r] = sp * ssm_a[r];
    }
}

}  // namespace

void fused_gdn_conv_l2(float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || qk_heads < 0 || qk_heads > channels / S) {
        std::fprintf(stderr, "fused_gdn_conv_l2: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_kernel<<<(unsigned) (channels / S), S, 0, (cudaStream_t) stream>>>(history, qkv, conv_w, h, qk_heads, eps);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_conv_l2: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void fused_gdn_ab(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, void* stream) {
    if (!x || !w_alpha || !w_beta || !dt || !ssm_a || !gate || !beta || n_embd % 8 != 0 || h_v <= 0) {
        std::fprintf(stderr, "fused_gdn_ab: invalid arguments\n");
        std::exit(1);
    }
    static const bool ab_smallblk = [] { const char* e = std::getenv("STRATA_GDN_AB_SMALLBLK"); return e && e[0] == '1'; }();
    if (ab_smallblk) {
        gdn_ab_smallblk_kernel<<<(unsigned) (2 * h_v), 32, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                        beta, n_embd, h_v);
    } else {
        gdn_ab_kernel<<<(unsigned) ((2 * h_v + 7) / 8), 256, 0, (cudaStream_t) stream>>>(x, w_alpha, w_beta, dt, ssm_a, gate,
                                                                                         beta, n_embd, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "fused_gdn_ab: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

// Opt-in STRATA_GDN_STEP_SPLIT=1 (Wave M1-D1, Delta-KLD=0): 2 blocks/head (64 blocks for Qwen4 HV=32 -> 60-CU saturation on gfx1101)
// + 128-thread 0-idle-wave RMS norm & gate epilogue.
constexpr int kSplitCols = 64;
constexpr int kSplitLdsStride = kSplitCols + 1;

__global__ void STRATA_GDN_LAUNCH_BOUNDS(kSplitCols * RG, 2) gdn_step_split2_kernel(
    float* __restrict__ state, const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ gate, const float* __restrict__ beta,
    float* __restrict__ y, int h_k, int h_v) {
    __shared__ float sk[S], sq[S];
    __shared__ float red_kv[RG][kSplitLdsStride];
    __shared__ float red_o[RG][kSplitLdsStride];
    static_assert(sizeof(sk) + sizeof(sq) + sizeof(red_kv) + sizeof(red_o) <= kGfx1101MaxLdsBytes,
                  "gdn_step_split2_kernel LDS exceeds gfx1101 64 KB/CU");
    const int head = blockIdx.x;
    const int lc = threadIdx.x;               // 0..63
    const int col = blockIdx.y * kSplitCols + lc;
    const int rg = threadIdx.y;               // 0..3
    const int tid = rg * kSplitCols + lc;
    const int qh = head % h_k;
    if (tid < S) { sk[tid] = k[qh * S + tid]; sq[tid] = q[qh * S + tid]; }
    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    const size_t row_stride = (size_t) h_v * S;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    STRATA_HIP_LDS_BARRIER();
    const float g_raw = __expf(gate[head]);
    const float g = isfinite(g_raw) ? g_raw : 0.0f;
    float kv = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
    red_kv[rg][lc] = kv;
    STRATA_HIP_LDS_BARRIER();
    const float kv_col = red_kv[0][lc] + red_kv[1][lc] + red_kv[2][lc] + red_kv[3][lc];
    const float delta = (v[head * S + col] - g * kv_col) * beta[head];
    float o = 0.0f;
#pragma unroll
    for (int r = 0; r < RPG; ++r) {
        s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
        o = fmaf(s[r], sq[rg * RPG + r], o);
        base[r * row_stride] = s[r];
    }
    red_o[rg][lc] = o;
    STRATA_HIP_LDS_BARRIER();
    if (rg == 0) {
        y[head * S + col] = (red_o[0][lc] + red_o[1][lc] + red_o[2][lc] + red_o[3][lc]) * rsqrtf((float) S);
    }
}

template <bool SILU>
__global__ void STRATA_GDN_LAUNCH_BOUNDS(S, 4) gdn_step_out_norm_128_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps, float* __restrict__ y) {
    __shared__ float wsum[S / 32];
    const int head = blockIdx.x, col = threadIdx.x;
    const size_t idx = (size_t) head * S + col;
    const float oc = y[idx];
    const float sq_part = gdn_wave32_sum(oc * oc);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    STRATA_HIP_LDS_BARRIER();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float denom = fmaxf(ss / (float) S + eps, kGdnSubnormalFloor);
    const float scale = isfinite(denom) ? rsqrtf(denom) : 0.0f;
    const float zz = z[idx];
    if constexpr (SILU) y[idx] = oc * scale * gamma[col] * (zz / (1.0f + __expf(-zz)));
    else y[idx] = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
}

namespace {
template <bool SILU>
void step_norm(float* state, const float* q, const float* k, const float* v, const float* gate, const float* beta,
               const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, void* stream) {
    if (!state || !q || !k || !v || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v <= 0 || h_v % h_k) {
        std::fprintf(stderr, "fused_gdn_step_norm: invalid arguments\n");
        std::exit(1);
    }
    static const bool step_split = [] { const char* e = std::getenv("STRATA_GDN_STEP_SPLIT"); return e != nullptr && e[0] == '1'; }();
    if (step_split) {
        gdn_step_split2_kernel<<<dim3((unsigned) h_v, 2u), dim3(kSplitCols, RG), 0, (cudaStream_t) stream>>>(
            state, q, k, v, gate, beta, y, h_k, h_v);
        gdn_step_out_norm_128_kernel<SILU><<<(unsigned) h_v, S, 0, (cudaStream_t) stream>>>(z, gamma, eps, y);
    } else {
        gdn_step_norm_kernel<SILU><<<(unsigned) h_v, dim3(S, RG), 0, (cudaStream_t) stream>>>(state, q, k, v, gate, beta,
                                                                                             z, gamma, eps, y, h_k, h_v);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gdn_step_norm: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
}  // namespace

void fused_gdn_step_norm(float* state, const float* q, const float* k, const float* v, const float* gate,
                         const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k, int h_v,
                         void* stream) {
    step_norm<false>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

void fused_gdn_step_norm_silu(float* state, const float* q, const float* k, const float* v, const float* gate,
                              const float* beta, const float* z, const float* gamma, float eps, float* y, int h_k,
                              int h_v, void* stream) {
    step_norm<true>(state, q, k, v, gate, beta, z, gamma, eps, y, h_k, h_v, stream);
}

}  // namespace strata::kernels
