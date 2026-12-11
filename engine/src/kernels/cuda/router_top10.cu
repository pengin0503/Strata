// src/kernels/cuda/router_top10.cu - P2.S2: the MoE router.
//
// P2.S2's spec: "BF16 GEMV, softmax / top-k / renormalize per docs/semantics.md; emits (expert_id, weight) x 10
// per token".  This is the softmax/top-k/renormalize half; the BF16 GEMV that produces the logits is a
// separate kernel and is NOT here.
//
// The semantics are transcribed from `ref/moe.py::router`, which is itself transcribed from llama-graph.cpp:
//
//     p   = softmax(logits)                       over ALL experts, not over the selected subset
//     ids = stable argsort(-p)[:k]                ties break by INDEX, ascending
//     w   = gather(p, ids)
//     s   = max(sum(w), 2**-14)                   ggml_clamp(..., 2**-14, INF)
//     return ids, w / s
//
// PR #19 Wave 2 (W2-05): ROCm 10.2 64-bit kWarpFullMask, Wave32 __launch_bounds__, <= 65536 B/CU LDS static checks,
// deduplicated warp/block argmax & max reductions, deterministic lowest-index tie-breaking, and NaN-safe softmax
// normalization (Delta-KLD = 0).
// Wave 23: RDNA3/4 (gfx11/gfx12, !STRATA_HIP_GFX906) Wave32 DPP (v_permlanex16_b32 + row_xmask) warp max, argmax,
// and bit-exact FP64 warp sum reductions; single-warp block_max_f fast path; redundant __syncthreads() removal.
#include "strata/kernels/router_top10.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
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

constexpr int RT_MAX_THREADS = 512;
constexpr double kRouterRenormFloor = 6.103515625e-05;  // 2**-14
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;
constexpr std::size_t kRouterStaticLdsBytes =
    (RT_MAX_THREADS / 32u) * (sizeof(float) + sizeof(int)) + 2u * sizeof(double);
constexpr std::size_t kRouter512DynLdsBytes =
    ((512u + 15u) & ~15u) + 512u * sizeof(double) + 512u * sizeof(float);
static_assert(kRouterStaticLdsBytes + kRouter512DynLdsBytes <= kGfx1101MaxLdsBytes,
              "router_top10 512-expert LDS exceeds gfx1101 65536 B/CU budget");

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
     defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_ROUTER_DPP_W32 1
#else
#define STRATA_ROUTER_DPP_W32 0
#endif

template <int O>
__device__ __forceinline__ int router_shfl_xor_i32(int v) {
#if STRATA_ROUTER_DPP_W32
    if constexpr (O == 16) {
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, v, 0x160 | O, 0xf, 0xf, false);
    }
#else
    return __shfl_xor_sync(kWarpFullMask, v, O);
#endif
}

template <int O>
__device__ __forceinline__ float router_shfl_xor_f32(float v) {
#if STRATA_ROUTER_DPP_W32
    return __int_as_float(router_shfl_xor_i32<O>(__float_as_int(v)));
#else
    return __shfl_xor_sync(kWarpFullMask, v, O);
#endif
}

template <int O>
__device__ __forceinline__ double router_shfl_xor_f64(double v) {
#if STRATA_ROUTER_DPP_W32
    int halves[2];
    memcpy(halves, &v, sizeof(double));
    halves[0] = router_shfl_xor_i32<O>(halves[0]);
    halves[1] = router_shfl_xor_i32<O>(halves[1]);
    double out;
    memcpy(&out, halves, sizeof(double));
    return out;
#else
    return __shfl_xor_sync(kWarpFullMask, v, O);
#endif
}

__device__ __forceinline__ float warp_max_f(float v) {
#if STRATA_ROUTER_DPP_W32
    v = fmaxf(v, router_shfl_xor_f32<16>(v));
    v = fmaxf(v, router_shfl_xor_f32<8>(v));
    v = fmaxf(v, router_shfl_xor_f32<4>(v));
    v = fmaxf(v, router_shfl_xor_f32<2>(v));
    v = fmaxf(v, router_shfl_xor_f32<1>(v));
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(kWarpFullMask, v, off));
    }
#endif
    return v;
}

__device__ __forceinline__ float block_max_f(float v, float* s_red, int tid, int nt) {
    v = warp_max_f(v);
    if (nt <= 32) {
#if STRATA_ROUTER_DPP_W32
        return v;
#else
        return __shfl_sync(kWarpFullMask, v, 0);
#endif
    }
    if ((tid & 31) == 0) s_red[tid >> 5] = v;
    __syncthreads();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float r = (tid < nw) ? s_red[tid] : -INFINITY;
        r = warp_max_f(r);
        if (tid == 0) s_red[0] = r;
    }
    __syncthreads();
    return s_red[0];
}

template <int O>
__device__ __forceinline__ void warp_argmax_xor_step(float& bv, int& bi) {
    const float ov = router_shfl_xor_f32<O>(bv);
    const int oi = router_shfl_xor_i32<O>(bi);
    if (ov > bv || (ov == bv && oi < bi)) {
        bv = ov;
        bi = oi;
    }
}

__device__ __forceinline__ void warp_argmax_xor(float& bv, int& bi) {
    warp_argmax_xor_step<16>(bv, bi);
    warp_argmax_xor_step<8>(bv, bi);
    warp_argmax_xor_step<4>(bv, bi);
    warp_argmax_xor_step<2>(bv, bi);
    warp_argmax_xor_step<1>(bv, bi);
}

__device__ __forceinline__ void warp_argmax_down(float& bv, int& bi) {
#if STRATA_ROUTER_DPP_W32
    warp_argmax_xor(bv, bi);
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(kWarpFullMask, bv, off);
        const int oi = __shfl_down_sync(kWarpFullMask, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
#endif
}

__device__ __forceinline__ void block_argmax(float bv, int bi, float* s_red, int* s_rid, int tid, int nt,
                                             int n_expert, float& out_v, int& out_i) {
    warp_argmax_down(bv, bi);
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = bv;
        s_rid[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid < 32) {
        const int nw = (nt + 31) >> 5;
        float v = (tid < nw) ? s_red[tid] : -INFINITY;
        int ix = (tid < nw) ? s_rid[tid] : n_expert;
        warp_argmax_down(v, ix);
        if (tid == 0) {
            out_v = v;
            out_i = ix;
        }
    }
}

__device__ __forceinline__ double safe_exp_shifted(float logit, float mx) {
    return (isfinite(logit) && isfinite(mx)) ? exp((double) logit - (double) mx) : 0.0;
}

__device__ __forceinline__ float safe_inv_sum(double sum) {
    return (isfinite(sum) && sum > 0.0) ? (float) (1.0 / sum) : 0.0f;
}

__device__ __forceinline__ double safe_renorm_denom(double s) {
    return (isfinite(s) && s > kRouterRenormFloor) ? s : kRouterRenormFloor;
}

__device__ __forceinline__ void renormalize_row_safe(float* row_w, int k, int k_active, double ref_sum) {
    const double sc = safe_renorm_denom(ref_sum);
    for (int i = 0; i < k_active; ++i) {
        const float wi = row_w[i];
        row_w[i] = isfinite(wi) ? (float) ((double) wi / sc) : 0.0f;
    }
    for (int i = k_active; i < k; ++i) row_w[i] = 0.0f;
}

/// One BLOCK per token, so the reductions have somewhere to happen.  `n_tokens` is 1 in decode; the grid keeps
/// the batch case working without a second code path.
__global__ void __launch_bounds__(RT_MAX_THREADS)
router_top10_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                    int* __restrict__ ids, float* __restrict__ weights) {
    // `s_taken` is first so the other two keep their alignment without an offset parameter.
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    // Max over all finite logits (exact, order-independent tree reduction).
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = l[e];
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    // Exponentials once each, in parallel.
    for (int e = tid; e < n_expert; e += nt) s_ex[e] = safe_exp_shifted(l[e], mx);
    __syncthreads();

    // Ascending double sum on thread 0 to preserve reference summation order.
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = safe_inv_sum(s_sum);

    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) {
        s_p[e] = (float) (s_ex[e] * inv);
        s_taken[e] = 0;
    }

    // k passes of deterministic block-wide argmax (ties broken by ascending expert index).
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            ids[(size_t) t * k + i] = win_i;
            weights[(size_t) t * k + i] = win_v;
            s_taken[win_i] = 1;
        }
        if (i + 1 < k) __syncthreads();
    }

    // Renormalise with ggml's 2**-14 lower clamp (order preserved, NaN-safe).
    if (tid == 0) {
        float* row_w = weights + (size_t) t * k;
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            const float wi = row_w[i];
            if (isfinite(wi)) s += (double) wi;
        }
        renormalize_row_safe(row_w, k, k, s);
    }
}


#if defined(STRATA_HIP_GFX906)
// AMD (wave64): the same routing in ONE wavefront per token.
constexpr int RW_PER = 8;   // n_expert <= 64 * 8
static_assert(64u * RW_PER * sizeof(double) + sizeof(double) <= kGfx1101MaxLdsBytes,
              "router_top10_wave_kernel LDS exceeds 65536 B/CU budget");
__global__ void __launch_bounds__(64) router_top10_wave_kernel(const float* __restrict__ logits, int n_tokens,
                                                               int n_expert, int k, int* __restrict__ ids,
                                                               float* __restrict__ weights) {
    __shared__ double s_ex[64 * RW_PER];
    __shared__ double s_sum;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int lane = threadIdx.x;
    const float* l = logits + (size_t) t * n_expert;
    float lv[RW_PER];
    float mx = -INFINITY;
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        lv[j] = e < n_expert ? l[e] : -INFINITY;
        if (isfinite(lv[j])) mx = fmaxf(mx, lv[j]);
    }
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 64));
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        if (e < n_expert) s_ex[e] = safe_exp_shifted(lv[j], mx);
    }
    __syncthreads();
    if (lane == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
    }
    __syncthreads();
    const float inv = safe_inv_sum(s_sum);
    float p[RW_PER];
#pragma unroll
    for (int j = 0; j < RW_PER; ++j) {
        const int e = lane + 64 * j;
        p[j] = e < n_expert ? (float) (s_ex[e] * inv) : -INFINITY;
    }
    unsigned taken = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < RW_PER; ++j) {
            const int e = lane + 64 * j;
            if (e >= n_expert || (taken >> j & 1u)) continue;
            if (p[j] > bv || (p[j] == bv && e < bi)) { bv = p[j]; bi = e; }
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 64);
            const int oi = __shfl_xor(bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (bi >= n_expert) break;
        if ((bi & 63) == lane) taken |= 1u << (bi >> 6);
        if (lane == 0) { ids[(size_t) t * k + i] = bi; weights[(size_t) t * k + i] = bv; }
    }
    if (lane == 0) {
        float* row_w = weights + (size_t) t * k;
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            const float wi = row_w[i];
            if (isfinite(wi)) s += (double) wi;
        }
        renormalize_row_safe(row_w, k, k, s);
    }
}
#endif  // STRATA_HIP_GFX906

#if defined(__HIPCC__)
// ---- S6, AMD: bit-identical router without serial bottlenecks on Wave32 (gfx1101 / gfx1201).
// Uses a certified FP64 bracket for `inv = (float)(1.0 / sum)` (falling back to the serial sum on borderline or
// non-finite rows), Wave32 register butterfly argmax on wave 0, and register-order renormalization.
template <bool FORCE_SERIAL>
__global__ void __launch_bounds__(RT_MAX_THREADS)
router_top10_fast_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                         int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ double s_dred[RT_MAX_THREADS / 32];
    __shared__ float s_inv;
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nt = blockDim.x, nw = (nt + 31) >> 5;
    const float* l = logits + (size_t) t * n_expert;

    // Exact max over finite logits.
    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = l[e];
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    // Exponentials and tree sum for the certified bracket.
    double part = 0.0;
    for (int e = tid; e < n_expert; e += nt) {
        const double x = safe_exp_shifted(l[e], mx);
        s_ex[e] = x;
        part += x;
    }
    part += router_shfl_xor_f64<16>(part);
    part += router_shfl_xor_f64<8>(part);
    part += router_shfl_xor_f64<4>(part);
    part += router_shfl_xor_f64<2>(part);
    part += router_shfl_xor_f64<1>(part);
    if (lane == 0) s_dred[warp] = part;
    __syncthreads();
    double tot = 0.0;
    for (int w = 0; w < nw; ++w) tot += s_dred[w];
    const double lo = tot * (1.0 - 0x1p-40), hi = tot * (1.0 + 0x1p-40);
    const float f_lo = (float) (1.0 / hi), f_hi = (float) (1.0 / lo);
    float inv;
    if (!FORCE_SERIAL && tot >= 1.0 && hi < 1e300 && f_lo == f_hi) {
        inv = f_lo;
    } else {
        if (tid == 0) {
            double sum = 0.0;
            for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
            s_inv = safe_inv_sum(sum);
        }
        __syncthreads();
        inv = s_inv;
    }
    if (warp != 0) return;

    // Wave 0: lane holds experts lane + 32*j.
    constexpr int PER = 16;
    float pv[PER];
    unsigned live = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int e = lane + 32 * j;
        pv[j] = -INFINITY;
        if (e < n_expert) { pv[j] = (float) (s_ex[e] * inv); live |= 1u << j; }
    }
    float my_w = 0.0f;
    int my_id = 0, nsel = 0;
    for (int i = 0; i < k; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int e = lane + 32 * j;
            if (((live >> j) & 1u) && (pv[j] > bv || (pv[j] == bv && e < bi))) {
                bv = pv[j];
                bi = e;
            }
        }
        warp_argmax_xor(bv, bi);
        if (bi >= n_expert) break;
        if ((bi & 31) == lane) live &= ~(1u << (bi >> 5));
        if (lane == i) { my_w = bv; my_id = bi; }
        nsel = i + 1;
    }
    if (nsel == k) {
        double s = 0.0;
        for (int i = 0; i < k; ++i) {
            const float wi = __shfl_sync(kWarpFullMask, my_w, i);
            if (isfinite(wi)) s += (double) wi;
        }
        const double sc = safe_renorm_denom(s);
        if (lane < k) {
            ids[(size_t) t * k + lane] = my_id;
            weights[(size_t) t * k + lane] = isfinite(my_w) ? (float) ((double) my_w / sc) : 0.0f;
        }
    } else {
        if (lane < nsel) { ids[(size_t) t * k + lane] = my_id; weights[(size_t) t * k + lane] = my_w; }
        __threadfence();
        if (lane == 0) {
            float* row_w = weights + (size_t) t * k;
            double s = 0.0;
            for (int i = 0; i < k; ++i) {
                const float wi = row_w[i];
                if (isfinite(wi)) s += (double) wi;
            }
            renormalize_row_safe(row_w, k, k, s);
        }
    }
}
#endif

// STRATA_MOE_DECOUPLED_K1 / STRATA_MOE_DECOUPLED_K2 (opt-in, default OFF):
// Decoupled Reference-Set Renormalization (Chen & Yao, arXiv:2609.04575).
// Executes top-k1 experts while normalizing weights by the softmax probability mass of the top-k2 experts:
//   w_i = p_(i) / max(sum_{j < k2} p_(j), 2**-14)  for 0 <= i < k1,  and  0.0f for k1 <= i < k.
__global__ void __launch_bounds__(RT_MAX_THREADS)
router_decoupled_kernel(const float* __restrict__ logits, int n_tokens, int n_expert, int k,
                        int k1, int k2, int* __restrict__ ids, float* __restrict__ weights) {
    extern __shared__ unsigned char s_raw[];
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    unsigned char* s_taken = s_raw;
    double* s_ex = (double*) (s_raw + taken_bytes);
    __shared__ float s_red[RT_MAX_THREADS / 32];
    __shared__ int s_rid[RT_MAX_THREADS / 32];
    __shared__ double s_sum;
    __shared__ double s_ref_sum;

    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const float* l = logits + (size_t) t * n_expert;

    float mx = -INFINITY;
    for (int e = tid; e < n_expert; e += nt) {
        const float v = l[e];
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max_f(mx, s_red, tid, nt);

    for (int e = tid; e < n_expert; e += nt) s_ex[e] = safe_exp_shifted(l[e], mx);
    __syncthreads();
    if (tid == 0) {
        double sum = 0.0;
        for (int e = 0; e < n_expert; ++e) sum += s_ex[e];
        s_sum = sum;
        s_ref_sum = 0.0;
    }
    __syncthreads();
    const float inv = safe_inv_sum(s_sum);
    float* s_p = (float*) (s_ex + n_expert);
    for (int e = tid; e < n_expert; e += nt) {
        s_p[e] = (float) (s_ex[e] * inv);
        s_taken[e] = 0;
    }

    const int k_scan = (k2 > k ? k2 : k);
    for (int i = 0; i < k_scan; ++i) {
        float bv = -INFINITY;
        int bi = n_expert;
        for (int e = tid; e < n_expert; e += nt) {
            if (s_taken[e]) continue;
            const float pe = s_p[e];
            if (pe > bv || (pe == bv && e < bi)) { bv = pe; bi = e; }
        }
        float win_v = -INFINITY;
        int win_i = n_expert;
        block_argmax(bv, bi, s_red, s_rid, tid, nt, n_expert, win_v, win_i);
        if (tid == 0 && win_i < n_expert) {
            s_taken[win_i] = 1;
            if (i < k) {
                ids[(size_t) t * k + i] = win_i;
                weights[(size_t) t * k + i] = (i < k1) ? win_v : 0.0f;
            }
            if (i < k2 && isfinite(win_v)) s_ref_sum += (double) win_v;
        }
        if (i + 1 < k_scan) __syncthreads();
    }

    if (tid == 0) {
        renormalize_row_safe(weights + (size_t) t * k, k, k1, s_ref_sum);
    }
}

int router_threads(int n_expert) {
    int threads = n_expert < RT_MAX_THREADS ? n_expert : RT_MAX_THREADS;
    return (threads + 31) & ~31;  // at least one full Wave32 for reductions
}

size_t router_smem_bytes(int n_expert) {
    const size_t taken_bytes = ((size_t) n_expert + 15u) & ~(size_t) 15u;
    return taken_bytes + (size_t) n_expert * sizeof(double) + (size_t) n_expert * sizeof(float);
}

void check_and_sync(const char* tag, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", tag, cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream == nullptr) {
        const cudaError_t s = cudaDeviceSynchronize();
        if (s != cudaSuccess) {
            std::fprintf(stderr, "%s: %s\n", tag, cudaGetErrorString(s));
            std::exit(1);
        }
    }
}

#if defined(__HIPCC__)
void launch_generic(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights, void* stream,
                    int mode) {   // mode 0: router_top10_kernel, 1: HIP fast kernel, 2: fast kernel serial path
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert);
    if (mode == 1) {
        router_top10_fast_kernel<false><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    if (mode == 2) {
        router_top10_fast_kernel<true><<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, ids, weights);
        return;
    }
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
}
#endif

}  // namespace

bool router_top10_variant(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                          void* stream, int variant) {
#if defined(__HIPCC__)
    if (n_tokens <= 0 || n_expert <= 64 || n_expert > 512 || k <= 0 || k > 32) return false;
    if (variant < 0 || variant > 2) return false;
    launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, variant);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) logits; (void) n_tokens; (void) n_expert; (void) k; (void) ids; (void) weights; (void) stream;
    (void) variant;
    return false;
#endif
}

void router_top10(const float* logits, int n_tokens, int n_expert, int k, int* ids, float* weights,
                  void* stream) {
    // Opt-in Decoupled Reference-Set Renormalization (arXiv:2609.04575), strictly default OFF.
    static const int dec_k1_env = [] {
        const char* v = std::getenv("STRATA_MOE_DECOUPLED_K1");
        return v ? std::atoi(v) : 0;
    }();
    static const int dec_k2_env = [] {
        const char* v = std::getenv("STRATA_MOE_DECOUPLED_K2");
        return v ? std::atoi(v) : 0;
    }();
    if ((dec_k1_env > 0 || dec_k2_env > 0) && n_tokens > 0 && n_expert > 0 && k > 0 && k <= 64) {
        const int k1 = (dec_k1_env > 0 && dec_k1_env <= k) ? dec_k1_env : k;
        int k2 = (dec_k2_env > 0) ? dec_k2_env : k;
        if (k2 < k1) k2 = k1;
        if (k2 > n_expert) k2 = n_expert;
        const int threads = router_threads(n_expert);
        const size_t smem = router_smem_bytes(n_expert);
        router_decoupled_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
            logits, n_tokens, n_expert, k, k1, k2, ids, weights);
        check_and_sync("router_decoupled", stream);
        return;
    }
#if defined(__HIPCC__)
    {
#if defined(STRATA_HIP_GFX906)
        static const bool old = std::getenv("STRATA_HIP_ROUTER_FAST") == nullptr;
#else
        static const bool old = std::getenv("STRATA_HIP_ROUTER_OLD") != nullptr;
#endif
        if (!old && n_tokens > 0 && n_expert > 64 && n_expert <= 512 && k > 0 && k <= 32) {
            launch_generic(logits, n_tokens, n_expert, k, ids, weights, stream, 1);
            check_and_sync("router_top10", stream);
            return;
        }
    }
#endif
    if (n_tokens <= 0 || n_expert <= 0 || k <= 0) return;
    if (k > 64) {
        std::fprintf(stderr, "router_top10: k %d exceeds the kernel's 64\n", k);
        std::exit(1);
    }
    if (n_expert > RT_MAX_THREADS * 64) {
        std::fprintf(stderr, "router_top10: n_expert %d is past the kernel's %d\n", n_expert,
                     RT_MAX_THREADS * 64);
        std::exit(1);
    }
#if defined(STRATA_HIP_GFX906)
    static const bool router_block = (std::getenv("STRATA_ROUTER_BLOCK") != nullptr);
    if (n_expert <= 64 * RW_PER && !router_block) {
        router_top10_wave_kernel<<<(unsigned) n_tokens, 64, 0, (cudaStream_t) stream>>>(logits, n_tokens, n_expert, k,
                                                                                       ids, weights);
        check_and_sync("router_top10", stream);
        return;
    }
#endif
    const int threads = router_threads(n_expert);
    const size_t smem = router_smem_bytes(n_expert);
    router_top10_kernel<<<(unsigned) n_tokens, threads, smem, (cudaStream_t) stream>>>(
        logits, n_tokens, n_expert, k, ids, weights);
    check_and_sync("router_top10", stream);
}

}  // namespace strata::kernels
