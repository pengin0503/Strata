// src/ling32/ling32_moe_tc.cu - routed experts for batches of tokens (prefill chunks, verify batches): the (token, expert) pairs are grouped by expert so that
// each expert slab is read once per batch, and the S_K weights are decoded to fp16 tiles for RDNA3 WMMA (16x16x16, fp32 accumulate).
// RX 7800 XT (gfx1101, 60 CUs, Wave32, ROCm 10.2 / HIP) EXCLUSIVE: dead CUDA PTX mma/ldsm/cp_async/Volta paths stripped.
// The per-pair kernels in ling32_layers.cu stay the path for single-token decode.  A null slab address (an expert the store does not hold) writes nothing.
#include "ling32_dev.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>

namespace strata::ling32::gpu {

namespace {

using namespace dev;

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "ling32_moe_tc requires Wave32 (gfx1101)");
#endif

constexpr int kTn = 16;      // tokens per tile (one wmma n-fragment)
static std::atomic<int> g_moe_max_code{8};

static int tn_for(int P, int n_exp) {
    (void) P;
    (void) n_exp;
    return g_w2_etn >= 2 ? 32 : 16;
}

// WGP-safe LDS-only barrier for RX 7800 XT (gfx1101): waits on lgkmcnt(0) without draining in-flight vmcnt.
__device__ __forceinline__ void l32_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Pure Wave32 DPP inclusive prefix scan (row_shr:1/2/4/8 with bound_ctrl=true + readlane 15 carry).
__device__ __forceinline__ int l32_wave32_scan_inc_i32(int v, int lane) {
    v += __builtin_amdgcn_mov_dpp(v, 0x111, 0xF, 0xF, true);   // row_shr:1
    v += __builtin_amdgcn_mov_dpp(v, 0x112, 0xF, 0xF, true);   // row_shr:2
    v += __builtin_amdgcn_mov_dpp(v, 0x114, 0xF, 0xF, true);   // row_shr:4
    v += __builtin_amdgcn_mov_dpp(v, 0x118, 0xF, 0xF, true);   // row_shr:8
    const int lo_sum = __builtin_amdgcn_readlane(v, 15);
    if (lane >= 16) v += lo_sum;
    return v;
}

// Grouping of the P = tokens * top_k pairs by expert; tiles of up to tn pairs of one expert.
// RX 7800 XT Wave32 DPP parallel prefix scan across all 1024 experts (replaces 1024-step serial thread-0 scan).
__global__ void __launch_bounds__(1024, 1) moe_route_kernel(const int* __restrict__ idx, int P, int n_exp, int* __restrict__ perm, int* __restrict__ exp_start, int* __restrict__ exp_cnt,
                                                            int* __restrict__ tile_e, int* __restrict__ tile_j, int* __restrict__ ntiles, int tn) {
    __shared__ int cnt[1024], start[1024], fill[1024];
    __shared__ int w_cnt[32], w_tile[32];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int wave = t >> 5;
    if (t < n_exp) { cnt[t] = 0; fill[t] = 0; }
    l32_lds_barrier();
    for (int p = t; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) atomicAdd(&cnt[e], 1);
    }
    l32_lds_barrier();
    const int c = t < n_exp ? cnt[t] : 0;
    const int nt_e = (c + tn - 1) / tn;
    const int inc_c = l32_wave32_scan_inc_i32(c, lane);
    const int inc_t = l32_wave32_scan_inc_i32(nt_e, lane);
    if (lane == 31) {
        w_cnt[wave] = inc_c;
        w_tile[wave] = inc_t;
    }
    l32_lds_barrier();
    if (wave == 0) {
        const int wc = w_cnt[lane];
        const int wt = w_tile[lane];
        const int sc = l32_wave32_scan_inc_i32(wc, lane);
        const int st = l32_wave32_scan_inc_i32(wt, lane);
        w_cnt[lane] = sc - wc;
        w_tile[lane] = st - wt;
        if (lane == 31) ntiles[0] = st;
    }
    l32_lds_barrier();
    if (t < n_exp) {
        const int s0 = w_cnt[wave] + inc_c - c;
        const int ts0 = w_tile[wave] + inc_t - nt_e;
        start[t] = s0;
        exp_start[t] = s0;
        exp_cnt[t] = c;
        for (int j = 0; j < nt_e; ++j) {
            tile_e[ts0 + j] = t;
            tile_j[ts0 + j] = j;
        }
    }
    l32_lds_barrier();
    for (int p = t; p < P; p += blockDim.x) {
        const int e = idx[p];
        if (e >= 0 && e < n_exp) perm[start[e] + atomicAdd(&fill[e], 1)] = p;
    }
}

#define W2_SUNROLL 2
#include "ling32_wmma2.inc"

}  // namespace

static int tiles_for(const MoeTcWork& w, int P) { return std::min(w.max_tiles, (P + kTn - 1) / kTn + w.n_exp); }

bool moe_tc_alloc(MoeTcWork& w, int max_pairs, int n_exp) {
    w.max_tiles = (max_pairs + kTn - 1) / kTn + n_exp;
    w.n_exp = n_exp;
    return cudaMalloc(reinterpret_cast<void**>(&w.perm), size_t(max_pairs) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.tile_e), size_t(w.max_tiles) * 4) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&w.tile_j), size_t(w.max_tiles) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.exp_start), size_t(n_exp) * 4) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&w.exp_cnt), size_t(n_exp) * 4) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.ntiles), 4) == cudaSuccess;
}

void moe_tc_free(MoeTcWork& w) {
    for (int* p : {w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles})
        if (p) cudaFree(p);
    w = MoeTcWork{};
}

void set_moe_max_code(int code) { g_moe_max_code.store(code < 4 ? 4 : code > 8 ? 8 : code); }

void moe_tc_route(const MoeTcWork& w, const int* idx, int P, cudaStream_t s) {
    moe_route_kernel<<<1, 1024, 0, s>>>(idx, P, w.n_exp, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, tn_for(P, w.n_exp));
}

template <bool DN, int MODE>
static void launch_moe_tc(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s, bool low_codes) {
    size_t dl, dm;
    const __half* xh = static_cast<const __half*>(w2_split_acts(x, static_cast<size_t>(DN ? P : P / top_k), K, MODE, s, &dl, &dm));
    const dim3 grid((rows + kW2Rows * kW2Waves - 1) / (kW2Rows * kW2Waves), tiles_for(w, P));
#define L32_W2_LAUNCH(C, E) moe_w2_kernel<DN, MODE, C, E><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.exp_start, w.exp_cnt, w.tile_e, w.tile_j, w.ntiles, top_k, rows, K, xh, dl, dm, out)
    if (g_w2_etn >= 2) {   // tiles of 32 pairs: an expert slab is decoded once per 32 pairs instead of once per 16
        if (low_codes) {   // the MTP layer: its 2 / 3-bit experts (the blocks of the other codes leave at once)
            L32_W2_LAUNCH(2, 2);
            L32_W2_LAUNCH(3, 2);
        }
        L32_W2_LAUNCH(4, 2);
        L32_W2_LAUNCH(5, 2);
        L32_W2_LAUNCH(6, 2);
        L32_W2_LAUNCH(8, 2);
    } else {
        if (low_codes) {
            L32_W2_LAUNCH(2, 1);
            L32_W2_LAUNCH(3, 1);
        }
        L32_W2_LAUNCH(4, 1);
        L32_W2_LAUNCH(5, 1);
        L32_W2_LAUNCH(6, 1);
        L32_W2_LAUNCH(8, 1);
    }
#undef L32_W2_LAUNCH
}

template <bool DN>
static void launch_moe_mode(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int rows, int K, const float* x, float* out, cudaStream_t s, bool low_codes) {
    switch (g_tc_mode & 3) {
    case 1: launch_moe_tc<DN, 1>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    case 2: launch_moe_tc<DN, 2>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    case 3: launch_moe_tc<DN, 3>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    default: launch_moe_tc<DN, 0>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, rows, K, x, out, s, low_codes); break;
    }
}

void moe_tc_gu(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, cudaStream_t s, bool low_codes) {
    launch_moe_mode<false>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, 2 * I, D, x, gu, s, low_codes);
}

void moe_tc_dn(const MoeTcWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, cudaStream_t s, bool low_codes) {
    launch_moe_mode<true>(w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, s, low_codes);
}

}  // namespace strata::ling32::gpu
