// src/prefill/moe_fused.cu - see include/strata/prefill/moe_fused.hpp
// RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) exclusive
// Q2_0 prompt experts on RDNA3 matrix cores (v_wmma_i32_16x16x16_iu8_w32) with GPU grouping.
#include "strata/prefill/moe_fused.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::prefill::fused {
namespace {

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "prefill fused experts: %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

constexpr size_t kGfx1101MaxLdsBytes = 65536u;
constexpr int kQuantThreads = 256;       // 8 x Wave32
constexpr int kGroupMaxThreads = 1024;   // 32 x Wave32
static_assert(kQuantThreads % 32 == 0 && kGroupMaxThreads % 32 == 0, "gfx1101 Wave32 threadblock multiple");
static_assert((size_t) kGroupMaxThreads * sizeof(int32_t) <= kGfx1101MaxLdsBytes, "count_kernel LDS <= 64 KB/CU");

__device__ __forceinline__ float finite_or_zero(float v) { return isfinite(v) ? v : 0.0f; }
template <int A, int B, int C> __device__ __forceinline__ void zero_acc3(float (&acc)[A][B][C]) {
#pragma unroll
    for (int i = 0; i < A; ++i)
#pragma unroll
        for (int j = 0; j < B; ++j)
#pragma unroll
            for (int k = 0; k < C; ++k) acc[i][j][k] = 0.0f;
}

__device__ __forceinline__ float safe_swiglu(float gt, float up) {
    const float g = finite_or_zero(gt), u = finite_or_zero(up);
    const float y = g / (1.0f + __expf(-g)) * u;
    return isfinite(y) ? y : 0.0f;
}

// Pure RDNA3 Wave32 (gfx1101) DPP / permlanex16 reductions and scans.
template <int O>
__device__ __forceinline__ float warp_xor_f32(float v) {
    const int x = __float_as_int(v);
    if constexpr (O == 16)
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    else
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | O, 0xF, 0xF, false));
}

template <int O>
__device__ __forceinline__ int warp_xor_i32(int v) {
    if constexpr (O == 16)
        return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
    else
        return __builtin_amdgcn_mov_dpp(v, 0x160 | O, 0xF, 0xF, false);
}

template <int StartOff = 16>
__device__ __forceinline__ float warp_reduce_max(float v) {
    if constexpr (StartOff >= 16) v = fmaxf(v, warp_xor_f32<16>(v));
    if constexpr (StartOff >= 8)  v = fmaxf(v, warp_xor_f32<8>(v));
    if constexpr (StartOff >= 4)  v = fmaxf(v, warp_xor_f32<4>(v));
    if constexpr (StartOff >= 2)  v = fmaxf(v, warp_xor_f32<2>(v));
    if constexpr (StartOff >= 1)  v = fmaxf(v, warp_xor_f32<1>(v));
    return v;
}

template <int StartOff = 16>
__device__ __forceinline__ int warp_reduce_sum(int v) {
    if constexpr (StartOff >= 16) v += warp_xor_i32<16>(v);
    if constexpr (StartOff >= 8)  v += warp_xor_i32<8>(v);
    if constexpr (StartOff >= 4)  v += warp_xor_i32<4>(v);
    if constexpr (StartOff >= 2)  v += warp_xor_i32<2>(v);
    if constexpr (StartOff >= 1)  v += warp_xor_i32<1>(v);
    return v;
}

__device__ __forceinline__ int warp_incl_scan(int x, int lane) {
    // Wave32 inclusive scan: in-register DPP row_shr (bound_ctrl=true zeroes OOB lanes per 16-lane row),
    // then permlanex16 broadcasts lane 15's row-0 total into lanes 16..31.
    x += __builtin_amdgcn_mov_dpp(x, 0x111, 0xF, 0xF, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x112, 0xF, 0xF, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x114, 0xF, 0xF, true);
    x += __builtin_amdgcn_mov_dpp(x, 0x118, 0xF, 0xF, true);
    const int carry = __builtin_amdgcn_permlanex16(x, x, 0xffffffffu, 0xffffffffu, false, false);
    if (lane >= 16) x += carry;
    return x;
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, then {d0, c0, d1, c1}
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
constexpr int GU_ROWS = kMoeGuRows, D_ROWS = kMoeEmbd;
constexpr int ROW_GU = kMoeEmbd / 4, ROW_D = kMoeFF / 4;
constexpr int SC_GU = kMoeEmbd / 64, SC_D = kMoeFF / 64;
constexpr int H_ROW_BYTES = SC_D * AB;
static_assert(kMoeEmbd % 64 == 0 && kMoeFF % 64 == 0, "the Strata Q2 blob holds whole 64-weight blocks");
constexpr size_t O_GU_CODES = 0, O_D_CODES = (size_t) GU_ROWS * ROW_GU, O_GU_SC = O_D_CODES + (size_t) D_ROWS * ROW_D,
                 O_D_SC = O_GU_SC + (size_t) GU_ROWS * SC_GU * 2;

// gfx11 WMMA activation K-order: value 4b + t of a 16-value word at 4t + b.
__host__ __device__ __forceinline__ int act_pos(int k) {
    return (k & 16) | ((k & 3) << 2) | ((k >> 2) & 3);
}

struct Tables {
    int32_t *cnt, *off, *fill, *ts;      // per expert: rows, first row (E + 1), placement cursor, first tile (E + 1)
    int2* tiles;                         // {expert, first row}, in expert order
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations: one Wave32 per 64 values
__global__ void __launch_bounds__(kQuantThreads, 4)
quant_act_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = finite_or_zero(x[w * 64 + lane]), v1 = finite_or_zero(x[w * 64 + 32 + lane]);
    const float a0 = warp_reduce_max(fabsf(v0)), a1 = warp_reduce_max(fabsf(v1));
    const int q0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
    const int q1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
    const int s0 = warp_reduce_sum(q0), s1 = warp_reduce_sum(q1);
    uint8_t* out = xa + w * AB;
    out[act_pos(lane)] = (uint8_t) (int8_t) q0;
    out[32 + act_pos(lane)] = (uint8_t) (int8_t) q1;
    if (lane == 0)
        *(float4*) (out + 64) = make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f, -(MAGICF + (float) s0),
                                            isfinite(a1) ? a1 / 127.0f : 0.0f, -(MAGICF + (float) s1));
}

// ---- grouping: counts, offsets and tiles, placement
__global__ void __launch_bounds__(kGroupMaxThreads, 1)
count_kernel(const int32_t* __restrict__ ids, int64_t n, int E, int32_t* __restrict__ cnt) {
    extern __shared__ int32_t hist[];
    for (int e = threadIdx.x; e < E; e += blockDim.x) hist[e] = 0;
    __syncthreads();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const int e = ids[i];
        if ((unsigned) e < (unsigned) E) atomicAdd(&hist[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += blockDim.x)
        if (hist[e]) atomicAdd(&cnt[e], hist[e]);
}

__device__ int block_excl_sum(int v, int* total, int* sh) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int x = warp_incl_scan(v, lane);
    if (lane == 31) sh[w] = x;
    __syncthreads();
    if (w == 0) sh[lane] = warp_incl_scan(lane < nw ? sh[lane] : 0, lane);
    __syncthreads();
    const int r = x - v + (w > 0 ? sh[w - 1] : 0);
    *total = sh[nw - 1];
    __syncthreads();
    return r;
}

__device__ __forceinline__ void write_expert_tiles(Tables tb, int e, int o, int fill_val, int to, int nt) {
    tb.off[e] = o;
    tb.fill[e] = fill_val;
    tb.ts[e] = to;
    for (int i = 0; i < nt; ++i) tb.tiles[to + i] = make_int2(e, o + i * kTileRows);
}

__global__ void __launch_bounds__(kGroupMaxThreads, 1)
scan_kernel(Tables tb, int E) {
    __shared__ int sh[32];
    static_assert(sizeof(sh) <= kGfx1101MaxLdsBytes, "gfx1101 LDS <= 64 KB/CU");
    const int e = threadIdx.x;
    const int c = e < E ? max(0, tb.cnt[e]) : 0, nt = (c + kTileRows - 1) / kTileRows;
    int rows = 0, tiles = 0;
    const int o = block_excl_sum(c, &rows, sh), to = block_excl_sum(nt, &tiles, sh);
    if (e < E) write_expert_tiles(tb, e, o, o, to, nt);
    if (e == 0) {
        tb.off[E] = rows;
        tb.ts[E] = tiles;
    }
}

__global__ void __launch_bounds__(kGroupMaxThreads, 1)
bounds_kernel(const int32_t* __restrict__ bounds, Tables tb, int E) {
    __shared__ int sh[32];
    static_assert(sizeof(sh) <= kGfx1101MaxLdsBytes, "gfx1101 LDS <= 64 KB/CU");
    const int e = threadIdx.x;
    const int o = e < E ? bounds[e] : 0;
    const int c = e < E ? max(0, bounds[e + 1] - o) : 0, nt = (c + kTileRows - 1) / kTileRows;
    int tiles = 0;
    const int to = block_excl_sum(nt, &tiles, sh);
    if (e < E) {
        tb.cnt[e] = c;
        write_expert_tiles(tb, e, o, o + c, to, nt);
    }
    if (e == 0) {
        tb.off[E] = bounds[E];
        tb.ts[E] = tiles;
    }
}

__global__ void __launch_bounds__(kQuantThreads, 4)
place_kernel(const int32_t* __restrict__ ids, int64_t n, int k, int E, Tables tb,
             int32_t* __restrict__ slot, int32_t* __restrict__ src) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int e = ids[i];
    if ((unsigned) e >= (unsigned) E) { slot[i] = 0; return; }
    const int p = atomicAdd(&tb.fill[e], 1);
    slot[i] = p;
    src[p] = (int32_t) (i / k);
}

// ---- RDNA3 (gfx1101) matrix cores: v_wmma_i32_16x16x16_iu8_w32
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_FUSED_W11 1
#else
#define STRATA_FUSED_W11 0
#endif
typedef int w11_i4 __attribute__((ext_vector_type(4)));
typedef int w11_i8 __attribute__((ext_vector_type(8)));
constexpr int W_ROWS = 128;                       // weight rows per work item (GU: 64 features = one H block)
constexpr int W_THREADS = 256;                    // 8 waves: 4 along the weight rows (32 each) x 2 along the tile (32)

__device__ __forceinline__ w11_i8 wmma_iu8(w11_i4 a, w11_i4 b, w11_i8 c) {
#if STRATA_FUSED_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

template <bool GU>
__global__ void __launch_bounds__(W_THREADS, 2)
expert_w11_kernel(const Batch b, const Tables tb, const uint8_t* __restrict__ act, const int32_t* __restrict__ src,
                  uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_FUSED_W11
    constexpr int NKB = GU ? SC_GU : SC_D;
    constexpr int NFB = (GU ? GU_ROWS : D_ROWS) / W_ROWS;
    static_assert(GU_ROWS % W_ROWS == 0 && D_ROWS % W_ROWS == 0, "the Strata Q2 gfx11 kernel: weight rows are whole work items of 128");
    constexpr int CODE_LD = GU ? ROW_GU : ROW_D;
    constexpr size_t O_CODES = GU ? O_GU_CODES : O_D_CODES, O_SC = GU ? O_GU_SC : O_D_SC;
    constexpr int ACT_LD = NKB * AB;
    constexpr unsigned M2 = 0x03030303u;
    __shared__ __align__(16) uint16_t wsc[W_ROWS * NKB];
    __shared__ int srow[kTileRows];
    __shared__ float hs[GU ? kTileRows : 1][GU ? 65 : 1];
    static_assert(W_THREADS % 32 == 0, "gfx1101 Wave32 threadblock multiple");
    static_assert(sizeof(wsc) + sizeof(srow) + sizeof(hs) <= kGfx1101MaxLdsBytes, "gfx1101 LDS <= 64 KB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * W_ROWS;
        __syncthreads();
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        {
            const uint4* s4 = reinterpret_cast<const uint4*>(blob + O_SC + (size_t) rbase * NKB * 2);
            for (int i = tid; i < W_ROWS * NKB / 8; i += W_THREADS) reinterpret_cast<uint4*>(wsc)[i] = s4[i];
        }
        __syncthreads();
        const bool on = 32 * wn < nrows;
        float acc[2][2][8];
        zero_acc3(acc);
        if (on) {
            const uint8_t* arow[2];
            const uint8_t* brow[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) arow[mt] = blob + O_CODES + (size_t) (rbase + 32 * wm + 16 * mt + l16) * CODE_LD;
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
            uint4 ac[2], bq[2][4];
            float4 bs[2];
            auto fetch = [&](int kb, uint4 (&a)[2], uint4 (&q)[2][4], float4 (&s)[2]) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) a[mt] = *reinterpret_cast<const uint4*>(arow[mt] + kb * 16);
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + kb * AB);
                    q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
                    s[nt] = *reinterpret_cast<const float4*>(brow[nt] + kb * AB + 64);
                }
            };
            fetch(0, ac, bq, bs);
            for (int kb = 0; kb < NKB; ++kb) {
                uint4 nac[2], nbq[2][4];
                float4 nbs[2];
                if (kb + 1 < NKB) fetch(kb + 1, nac, nbq, nbs);
                w11_i8 c[2][2][2];
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) c[h][mt][nt] = w11_i8{0, 0, 0, 0, 0, 0, 0, 0};
                __builtin_amdgcn_s_setprio(1);
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    w11_i4 A[2];
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const unsigned wd = ks == 0 ? ac[mt].x : ks == 1 ? ac[mt].y : ks == 2 ? ac[mt].z : ac[mt].w;
                        A[mt] = w11_i4{(int) (wd & M2), (int) ((wd >> 2) & M2), (int) ((wd >> 4) & M2),
                                       (int) ((wd >> 6) & M2)};
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const uint4 q = bq[nt][ks];
                        const w11_i4 B = w11_i4{(int) q.x, (int) q.y, (int) q.z, (int) q.w};
#pragma unroll
                        for (int mt = 0; mt < 2; ++mt) c[ks >> 1][mt][nt] = wmma_iu8(A[mt], B, c[ks >> 1][mt][nt]);
                    }
                }
                __builtin_amdgcn_s_setprio(0);
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    float dw[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int m = 32 * wm + 16 * mt + 2 * i + hi;
                        dw[i] = __half2float(__ushort_as_half(wsc[m * NKB + kb]));
                    }
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const float4 z = bs[nt];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float u0 = __int_as_float(MAGIC + c[0][mt][nt][i]) + z.y;
                            const float u1 = __int_as_float(MAGIC + c[1][mt][nt][i]) + z.w;
                            acc[mt][nt][i] = fmaf(dw[i], fmaf(z.z, u1, z.x * u0), acc[mt][nt][i]);
                        }
                    }
                }
                if (kb + 1 < NKB) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) ac[mt] = nac[mt];
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bs[nt] = nbs[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = warp_xor_f32<16>(acc[mt][nt][i]);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = safe_swiglu(gt, up);
                        }
            }
            __syncthreads();
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * AB;
                    int sum = 0;
                    uint32_t wd[8] = {};
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int qv = __float2int_rn(hs[r][32 * hh + j] * inv);
                        sum += qv;
                        const int p = act_pos(j);
                        wd[p >> 2] |= (uint32_t) (uint8_t) (int8_t) qv << (8 * (p & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float2*>(o + 64 + 8 * hh) = make_float2(am / 127.0f, -(MAGICF + (float) sum));
                }
            }
        } else if (on) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int r = 32 * wn + 16 * nt + l16;
                    if (r < nrows) {
                        float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                        for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
                    }
                }
        }
    }
#else
    __builtin_trap();
#endif
}

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

struct DevInfo {
    int cc = 0, sms = 0, occ_gu = 0, occ_d = 0;
};
std::mutex g_mu;
DevInfo g_dev[32];
std::atomic<bool> g_dev_done[32]{};

// Resident blocks per WGP for the gfx11 WMMA prompt-expert persistent grids.
// STRATA_PF_OCC=N overrides the blocks-per-WGP multiplier.
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}

void init_dev_info(int dev, DevInfo& d) {
    hipDeviceProp_t prop{};
    (void) hipDeviceGetAttribute(&d.sms, hipDeviceAttributeMultiprocessorCount, dev);
    hipFuncAttributes fa{};
    if (hipGetDeviceProperties(&prop, dev) != hipSuccess || !strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ||
        hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(expert_w11_kernel<true>)) != hipSuccess) {
        (void) hipGetLastError();
        return;
    }
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&d.occ_gu, expert_w11_kernel<true>, W_THREADS, 0) != hipSuccess ||
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&d.occ_d, expert_w11_kernel<false>, W_THREADS, 0) != hipSuccess)
        d.occ_gu = d.occ_d = 0;
    d.cc = d.occ_gu >= 1 && d.occ_d >= 1 ? 80 : 0;
    (void) hipGetLastError();
}

const DevInfo& dev_info() {
    int dev = 0;
    (void) hipGetDevice(&dev);
    const int idx = dev & 31;
    DevInfo& d = g_dev[idx];
    if (g_dev_done[idx].load(std::memory_order_acquire)) return d;
    std::lock_guard<std::mutex> lk(g_mu);
    if (g_dev_done[idx].load(std::memory_order_relaxed)) return d;
    init_dev_info(dev, d);
    g_dev_done[idx].store(true, std::memory_order_release);
    return d;
}

}  // namespace

bool built() { return true; }
bool available() { return dev_info().cc >= 75; }
bool enabled() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    return env && available() && strata::prefill::pf_fused_override().load(std::memory_order_relaxed) != 0;
}
bool requested() {
    static const bool env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v != nullptr && v[0] == '1';
    }();
    const int ov = strata::prefill::pf_fused_override().load(std::memory_order_relaxed);
    return (env || ov == strata::prefill::kPfFusedKernelsOnly) && available() && ov != 0;
}

size_t act_bytes(int64_t rows, int64_t cols) { return (size_t) rows * (size_t) (cols / 64) * AB; }
size_t group_bytes(int64_t n, int n_expert) {
    return tiles_at(n_expert) + ((size_t) (n + kTileRows - 1) / kTileRows + (size_t) n_expert) * sizeof(int2);
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_kernel<<<blocks(nblk, 8), kQuantThreads, 0, (hipStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(hipGetLastError(), "quantize_act");
}

void group(const int32_t* ids, int64_t n, int k, int n_expert, void* scratch, int32_t* slot, int32_t* src,
           void* stream) {
    if (n_expert < 1 || n_expert > 1024) {
        std::fprintf(stderr, "prefill fused experts: %d experts (the grouping takes 1 to 1024)\n", n_expert);
        std::exit(1);
    }
    const hipStream_t s = (hipStream_t) stream;
    const Tables tb = tables(scratch, n_expert);
    ck(hipMemsetAsync(tb.cnt, 0, (size_t) n_expert * 4, s), "group memset");
    if (n > 0) {
        const unsigned nb = std::min<unsigned>(blocks(n, kGroupMaxThreads), 4u * (unsigned) std::max(dev_info().sms, 1));
        count_kernel<<<nb, kGroupMaxThreads, (size_t) n_expert * 4, s>>>(ids, n, n_expert, tb.cnt);
    }
    scan_kernel<<<1, (unsigned) ((n_expert + 31) / 32 * 32), 0, s>>>(tb, n_expert);
    if (n > 0) place_kernel<<<blocks(n, kQuantThreads), kQuantThreads, 0, s>>>(ids, n, k, n_expert, tb, slot, src);
    ck(hipGetLastError(), "group");
}

void group_bounds(const int32_t* bounds, int n_expert, void* scratch, void* stream) {
    if (n_expert < 1 || n_expert > 1024) {
        std::fprintf(stderr, "prefill fused experts: a group of %d experts (the grouping takes 1 to 1024)\n", n_expert);
        std::exit(1);
    }
    bounds_kernel<<<1, (unsigned) ((n_expert + 31) / 32 * 32), 0, (hipStream_t) stream>>>(bounds, tables(scratch, n_expert), n_expert);
    ck(hipGetLastError(), "group_bounds");
}

void experts(const Batch& b, int n_expert, int64_t n, const void* scratch, const void* xa, const int32_t* src,
             void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    const hipStream_t s = (hipStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS / W_ROWS), (int64_t) d.sms * wgp_blocks(d.occ_gu));
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS / W_ROWS), (int64_t) d.sms * wgp_blocks(d.occ_d));
    expert_w11_kernel<true><<<g_gu, W_THREADS, 0, s>>>(b, tb, (const uint8_t*) xa, src, (uint8_t*) ha, nullptr);
    expert_w11_kernel<false><<<g_d, W_THREADS, 0, s>>>(b, tb, (const uint8_t*) ha, src, nullptr, dm);
    ck(hipGetLastError(), "experts");
}

}  // namespace strata::prefill::fused
