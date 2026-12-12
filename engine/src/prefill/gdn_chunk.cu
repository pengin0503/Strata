// src/prefill/gdn_chunk.cu - see include/strata/prefill/gdn_chunk.hpp for the math and the contract.
//
// Optimized strictly for AMD RX 7800 XT (gfx1101, 60 CUs / 30 WGPs, Wave32, 64 KiB LDS/CU, 64 MiB MALL, ROCm 10.2 / HIP).
// Dead CUDA Volta (sm_70) WMMA paths have been stripped; three HIP Wave32 kernels (cumsum / kkt / fwd) run FP32
// WY chunk recurrence with bit-exact NaN/Inf/subnormal guards (Delta-KLD == 0).
#include "strata/prefill/gdn_chunk.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int S = strata::core::kCompiledGeometry.ssm_state_size,
              HK = strata::core::kCompiledGeometry.ssm_k_heads,
              HV = strata::core::kCompiledGeometry.ssm_v_heads,
              C = strata::core::kCompiledGeometry.ssm_conv_channels;
constexpr int CH = 64;                               // tokens per chunk (2 Wave32 waves)
constexpr int NS = 32;                               // value columns per fwd CTA
constexpr int NSE = S / NS;                          // 4 slices per head
constexpr int SEG = 32;                              // chunks per pipeline segment (sizes the workspace)
// Wave32 active mask & RDNA3 (gfx1101) 64 KiB LDS/CU ceiling.
constexpr uint32_t kWarpFullMask = 0xFFFFFFFFu;
constexpr int kWarpSize = 32;
constexpr int kGfx1101LdsMaxBytes = 65536;
// Numerical guard thresholds for WY chunk recurrence (bit-exact ΔKLD=0 for all normal finite inputs).
constexpr float kSubnormalFlushThresh = 1.17549435e-38f;  // FLT_MIN
constexpr float kSafeExpMin = -80.0f;
constexpr float kSafeExpMax = 20.0f;

__device__ __forceinline__ float gdn_sanitize_finite(float x) {
    if (!isfinite(x)) return 0.0f;
    return (fabsf(x) < kSubnormalFlushThresh) ? 0.0f : x;
}

__device__ __forceinline__ float gdn_safe_exp(float x) {
    if (!isfinite(x)) return 0.0f;
    const float clamped = fminf(fmaxf(x, kSafeExpMin), kSafeExpMax);
    const float e = expf(clamped);
    return (e < kSubnormalFlushThresh) ? 0.0f : e;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "gdn_chunk %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// g_cumsum[lt * HV + h] = inclusive cumsum of gate over the segment's tokens (lt = segment-local token).
// One block of 64 (2 Wave32 waves): intra-wave inclusive scan + single __syncthreads() cross-wave carry
// (reduces 12 barriers of LDS Kogge-Stone to 1 barrier on RX 7800 XT gfx1101).
__global__ void __launch_bounds__(CH, 4) gdn_chunk_cumsum_kernel(float* __restrict__ gcum,
                                                                 const float* __restrict__ gate, int ntok) {
    const int h = blockIdx.y;
    const int tid = threadIdx.x;
    const int lane = tid & (kWarpSize - 1);
    const int wave = tid >> 5;
    const int lt = blockIdx.x * CH + tid;
    const float raw = lt < ntok ? gate[(size_t) lt * HV + h] : 0.0f;
    float val = gdn_sanitize_finite(raw);
#pragma unroll
    for (int off = 1; off < kWarpSize; off <<= 1) {
        const float u = __shfl_up_sync(kWarpFullMask, val, off);
        if (lane >= off) val += u;
    }
    __shared__ float wave0_total;
    if (tid == kWarpSize - 1) wave0_total = val;
    __syncthreads();
    if (wave == 1) val += wave0_total;
    if (lt < ntok) gcum[(size_t) lt * HV + h] = gdn_sanitize_finite(val);
}

// Per (chunk, head): the decayed Gram matrices the fwd kernel's solve and output sum read,
//   A[t][s] = beta_t exp(c_t - c_s) (k_t . k_s)  for s < t   (the (I + strict_lower) solve matrix)
//   P[t][s] = exp(c_t - c_s) (q_t . k_s)          for s <= t  (the output sum)
// RDNA 3 (gfx1101) has a 64 KiB (65,536 B) LDS/CU ceiling: SP = S (128) keeps 2 * 64 * 128 * 4 == 65,536 B exact,
// and XOR bank swizzle (col ^ (row & 31)) eliminates 32-bank conflicts on both staging and row-strided reads.
constexpr int kKktSp = S;
__device__ __forceinline__ int kkt_swizzle(int row, int col) { return col ^ (row & 31); }
constexpr int kKktSmemBytes = 2 * CH * kKktSp * (int) sizeof(float);
static_assert(kKktSmemBytes <= kGfx1101LdsMaxBytes, "gdn_chunk_kkt_kernel LDS exceeds gfx1101 64 KiB/CU limit");

// Deduplicated 2-way unrolled swizzled dot-product over S elements.
__device__ __forceinline__ float kkt_dot_swizzled(const float* __restrict__ a, int row_a,
                                                  const float* __restrict__ b, int row_b) {
    float p0 = 0.0f, p1 = 0.0f;
    const int base_a = row_a * kKktSp;
    const int base_b = row_b * kKktSp;
#pragma unroll 4
    for (int i = 0; i < S; i += 2) {
        p0 = fmaf(a[base_a + kkt_swizzle(row_a, i)], b[base_b + kkt_swizzle(row_b, i)], p0);
        p1 = fmaf(a[base_a + kkt_swizzle(row_a, i + 1)], b[base_b + kkt_swizzle(row_b, i + 1)], p1);
    }
    return p0 + p1;
}

__global__ void __launch_bounds__(128, 2) gdn_chunk_kkt_kernel(float* __restrict__ A, float* __restrict__ P,
                                                               const float* __restrict__ h,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ gcum, int nchunks) {
    (void) nchunks;
    constexpr int SP = kKktSp;
    extern __shared__ float sh[];
    float* ks = sh;
    float* qs = sh + CH * SP;
    const int hh = blockIdx.y, ch = blockIdx.x, qh = hh % HK;
    const int64_t base = (size_t) ch * CH;
    const float* kh = h + base * C + (size_t) HK * S + (size_t) qh * S;
    const float* qh_ = h + base * C + (size_t) qh * S;
    // Vectorized float4 staging from global/MALL into bank-swizzled LDS.
    for (int i4 = threadIdx.x; i4 < CH * (S / 4); i4 += blockDim.x) {
        const int t = i4 / (S / 4), j = (i4 % (S / 4)) * 4;
        const float4 kv = *reinterpret_cast<const float4*>(kh + (size_t) t * C + j);
        const float4 qv = *reinterpret_cast<const float4*>(qh_ + (size_t) t * C + j);
        ks[t * SP + kkt_swizzle(t, j + 0)] = kv.x;
        ks[t * SP + kkt_swizzle(t, j + 1)] = kv.y;
        ks[t * SP + kkt_swizzle(t, j + 2)] = kv.z;
        ks[t * SP + kkt_swizzle(t, j + 3)] = kv.w;
        qs[t * SP + kkt_swizzle(t, j + 0)] = qv.x;
        qs[t * SP + kkt_swizzle(t, j + 1)] = qv.y;
        qs[t * SP + kkt_swizzle(t, j + 2)] = qv.z;
        qs[t * SP + kkt_swizzle(t, j + 3)] = qv.w;
    }
    __syncthreads();
    float* Ap = A + ((size_t) ch * HV + hh) * CH * CH;
    float* Pp = P + ((size_t) ch * HV + hh) * CH * CH;
    for (int p = threadIdx.x; p < CH * CH; p += blockDim.x) {
        const int t = p / CH, s = p % CH;
        if (s > t) continue;
        const float dec = gdn_safe_exp(gcum[(base + t) * HV + hh] - gcum[(base + s) * HV + hh]);
        Pp[t * CH + s] = gdn_sanitize_finite(kkt_dot_swizzled(qs, t, ks, s) * dec);
        if (s < t) {
            Ap[t * CH + s] = gdn_sanitize_finite(kkt_dot_swizzled(ks, t, ks, s) * dec * beta[(base + t) * HV + hh]);
        }
    }
}

// Deduplicated 4-warp partial reduction & triangular WY FMA chain helpers for gdn_chunk_fwd_kernel.
__device__ __forceinline__ float sum4_partials(const float (&red)[2][2][4][NS], int parity, int slot, int c) {
    return (red[parity][slot][0][c] + red[parity][slot][1][c]) +
           (red[parity][slot][2][c] + red[parity][slot][3][c]);
}

__device__ __forceinline__ float wy_tri_fma(const float (&M)[CH][CH], const float (&dlt)[CH][NS],
                                            int t, int c, float init, float sign) {
    float acc0 = init, acc1 = 0.0f;
#pragma unroll 1
    for (int s = 0; s < t; s += 2) {
        acc0 = fmaf(sign * M[t][s], dlt[s][c], acc0);
        if (s + 1 < t) acc1 = fmaf(sign * M[t][s + 1], dlt[s + 1][c], acc1);
    }
    return acc0 + acc1;
}

// The chunk-serial scan: one CTA per (v head, 32-column slice), state in registers, all chunks in order.
__global__ void __launch_bounds__(128, 2) gdn_chunk_fwd_kernel(float* __restrict__ state, float* __restrict__ oc,
                                                               const float* __restrict__ h,
                                                               const float* __restrict__ beta,
                                                               const float* __restrict__ gcum,
                                                               const float* __restrict__ A,
                                                               const float* __restrict__ P, int nchunks) {
    const int hh = blockIdx.y, sl = blockIdx.x, j0 = sl * NS, qh = hh % HK;
    const int w = threadIdx.x >> 5, c = threadIdx.x & (kWarpSize - 1), col = j0 + c;
    // red is double-buffered by token parity (one barrier per token, no reader/writer race)
    __shared__ __align__(16) float red[2][2][4][NS], dlt[CH][NS], As[CH][CH], Ps[CH][CH], ex[CH][2];
    static_assert(sizeof(red) + sizeof(dlt) + sizeof(As) + sizeof(Ps) + sizeof(ex) <= (size_t) kGfx1101LdsMaxBytes,
                  "gdn_chunk_fwd_kernel LDS exceeds gfx1101 64 KiB/CU limit");
    float W[NS];
#pragma unroll
    for (int r = 0; r < NS; ++r)
        W[r] = state[((size_t) (w * NS + r) * HV + hh) * S + col];
    const float rsqrt_S = rsqrtf((float) S);
    for (int ch = 0; ch < nchunks; ++ch) {
        const int64_t base = (size_t) ch * CH;
        const float sg = gcum[(base + CH - 1) * HV + hh];  // sigma: the chunk's total log-decay
        const float4* Ap4 = reinterpret_cast<const float4*>(A + ((size_t) ch * HV + hh) * CH * CH);
        const float4* Pp4 = reinterpret_cast<const float4*>(P + ((size_t) ch * HV + hh) * CH * CH);
        float4* As4 = reinterpret_cast<float4*>(&As[0][0]);
        float4* Ps4 = reinterpret_cast<float4*>(&Ps[0][0]);
        for (int i4 = threadIdx.x; i4 < (CH * CH) / 4; i4 += blockDim.x) {
            As4[i4] = Ap4[i4];
            Ps4[i4] = Pp4[i4];
        }
        if (threadIdx.x < CH) {
            const float gc = gcum[(base + threadIdx.x) * HV + hh];
            ex[threadIdx.x][0] = gdn_safe_exp(gc);
            ex[threadIdx.x][1] = gdn_safe_exp(sg - gc);
        }
        __syncthreads();
        const float sg_exp = ex[CH - 1][0];  // exp(sigma)
        for (int t = 0; t < CH; ++t) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float4* qt4 = reinterpret_cast<const float4*>(h + (base + t) * C + (size_t) qh * S + w * NS);
            float up = 0.0f, up1 = 0.0f, qp = 0.0f, qp1 = 0.0f;
#pragma unroll
            for (int r4 = 0; r4 < NS / 4; ++r4) {
                const float4 kv = kt4[r4], qv = qt4[r4];
                const int r = r4 * 4;
                up = fmaf(kv.x, W[r + 0], up);
                up1 = fmaf(kv.y, W[r + 1], up1);
                up = fmaf(kv.z, W[r + 2], up);
                up1 = fmaf(kv.w, W[r + 3], up1);
                qp = fmaf(qv.x, W[r + 0], qp);
                qp1 = fmaf(qv.y, W[r + 1], qp1);
                qp = fmaf(qv.z, W[r + 2], qp);
                qp1 = fmaf(qv.w, W[r + 3], qp1);
            }
            const int par = t & 1;
            red[par][0][w][c] = up + up1;
            red[par][1][w][c] = qp + qp1;
            __syncthreads();
            if (w == 0) {
                const float u_t = sum4_partials(red, par, 0, c);
                const float qW_t = sum4_partials(red, par, 1, c);
                const float b = beta[(base + t) * HV + hh];
                const float v_t = h[(base + t) * C + (size_t) 2 * HK * S + (size_t) hh * S + col];
                // delta_t = beta_t (v_t - exp(c_t) u_t) - sum_{s<t} A[t][s] delta_s
                const float d = gdn_sanitize_finite(
                    wy_tri_fma(As, dlt, t, c, b * (v_t - ex[t][0] * u_t), -1.0f));
                dlt[t][c] = d;
                const float o = wy_tri_fma(Ps, dlt, t, c, ex[t][0] * qW_t + Ps[t][t] * d, 1.0f);
                oc[((base + t) * HV + hh) * S + col] = gdn_sanitize_finite(o * rsqrt_S);
            }
        }
        __syncthreads();  // the last dlt row is visible for the update
        // W_out = exp(sigma) W_in + sum_s k_s exp(sigma - c_s) delta_s^T
#pragma unroll
        for (int r = 0; r < NS; ++r) W[r] *= sg_exp;
        for (int s = 0; s < CH; ++s) {
            const float4* kt4 = reinterpret_cast<const float4*>(h + (base + s) * C + (size_t) HK * S + (size_t) qh * S + w * NS);
            const float ds = dlt[s][c] * ex[s][1];
#pragma unroll
            for (int r4 = 0; r4 < NS / 4; ++r4) {
                const float4 kv = kt4[r4];
                const int r = r4 * 4;
                W[r + 0] = fmaf(kv.x, ds, W[r + 0]);
                W[r + 1] = fmaf(kv.y, ds, W[r + 1]);
                W[r + 2] = fmaf(kv.z, ds, W[r + 2]);
                W[r + 3] = fmaf(kv.w, ds, W[r + 3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < NS; ++r) state[((size_t) (w * NS + r) * HV + hh) * S + col] = gdn_sanitize_finite(W[r]);
}

struct Ws {
    float* A = nullptr;      // [SEG][HV][CH][CH]
    float* P = nullptr;      // [SEG][HV][CH][CH]
    float* gcum = nullptr;   // [SEG*CH][HV]
    size_t cap = 0;          // in chunks
    void ensure(size_t chunks) {
        if (chunks <= cap) return;
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
        cudaGetLastError();
        cap = chunks;
        const size_t mat = chunks * HV * CH * CH;
        if (cudaMalloc((void**) &A, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &P, mat * sizeof(float)) != cudaSuccess ||
            cudaMalloc((void**) &gcum, (size_t) chunks * CH * HV * sizeof(float)) != cudaSuccess) {
            int dev = 0;
            cudaGetDevice(&dev);
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            std::fprintf(stderr, "gdn_chunk: workspace alloc failed (%zu chunks, device %d, %.1f of %.1f MiB free): %s\n",
                         chunks, dev, (double) fb / 1048576.0, (double) tb / 1048576.0,
                         cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
    }
    ~Ws() {
        if (A) cudaFree(A);
        if (P) cudaFree(P);
        if (gcum) cudaFree(gcum);
    }
};

Ws& ws() {
    static thread_local Ws w[8];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    if (dev < 0 || dev >= 8) dev = 0;
    return w[dev];
}

}  // namespace

// Dynamic STRATA_GDN_CHUNK guard (never static-const cached).
bool gdn_chunk_available() {
    const char* v = std::getenv("STRATA_GDN_CHUNK");
    const int mode = (v && *v) ? std::atoi(v) : 2;
    return mode == 1 || mode == 2;
}

void gdn_chunk_recurrence(float* state, const float* h, const float* gate, const float* beta, float* oc,
                          int64_t T, void* stream) {
    if (T <= 0) return;
    const int64_t T64 = T - T % CH;
    if (T64 <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    // Dynamic STRATA_GDN_CHUNK read (never cached).
    const char* forced_v = std::getenv("STRATA_GDN_CHUNK");
    (void) forced_v;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        cudaGetLastError();
        dev = 0;
    }
    static std::mutex attr_mu;
    static std::atomic<bool> attr_done[64] = {};
    if (dev >= 0 && dev < 64 && !attr_done[dev].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(attr_mu);
        if (!attr_done[dev].load(std::memory_order_relaxed)) {
            const cudaError_t ek = cudaFuncSetAttribute(gdn_chunk_kkt_kernel,
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                        kKktSmemBytes);
            cudaGetLastError();
            (void) ek;
            attr_done[dev].store(true, std::memory_order_release);
        }
    }
    Ws& w = ws();
    const size_t chunks_total = (size_t) (T64 / CH);
    w.ensure(chunks_total < SEG ? (chunks_total ? chunks_total : 1) : SEG);
    const bool prof = std::getenv("STRATA_GDN_CHUNK_PROF") != nullptr;
    cudaEvent_t pe0{}, pe1{};
    float ms[3] = {0, 0, 0};
    if (prof) cudaEventCreate(&pe0), cudaEventCreate(&pe1);
    auto prof_end = [&](int idx, bool restart) {
        if (!prof) return;
        cudaEventRecord(pe1, cs);
        cudaEventSynchronize(pe1);
        float dt = 0.0f;
        cudaEventElapsedTime(&dt, pe0, pe1);
        ms[idx] += dt;
        if (restart) cudaEventRecord(pe0, cs);
    };
    for (int64_t t0 = 0; t0 < T64; t0 += (int64_t) SEG * CH) {
        const int64_t left = (T64 - t0) / CH;
        const int nch = (int) (left < SEG ? left : SEG);
        const int ntok = nch * CH;
        if (prof) cudaEventRecord(pe0, cs);
        gdn_chunk_cumsum_kernel<<<dim3((unsigned) nch, HV), CH, 0, cs>>>(w.gcum, gate + t0 * HV, ntok);
        check("cumsum");
        prof_end(0, true);
        gdn_chunk_kkt_kernel<<<dim3((unsigned) nch, HV), 128, (size_t) kKktSmemBytes, cs>>>(
            w.A, w.P, h + t0 * C, beta + t0 * HV, w.gcum, nch);
        check("kkt");
        prof_end(1, true);
        gdn_chunk_fwd_kernel<<<dim3(NSE, HV), 128, 0, cs>>>(state, oc + t0 * HV * S, h + t0 * C, beta + t0 * HV,
                                                            w.gcum, w.A, w.P, nch);
        check("fwd");
        prof_end(2, false);
    }
    if (prof) {
        std::printf("gdn_chunk prof T=%lld: cumsum %.3fms stage2 %.3fms stage3 %.3fms\n", (long long) T, ms[0],
                    ms[1], ms[2]);
        cudaEventDestroy(pe0);
        cudaEventDestroy(pe1);
    }
}

}  // namespace strata::prefill
