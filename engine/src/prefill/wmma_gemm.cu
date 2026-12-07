// src/prefill/wmma_gemm.cu - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill (gfx1100/gfx1101).
//
// Computes Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA intrinsics:
//   * X is T x K row-major (leading dim K), fp16 or bf16
//   * W is N x K row-major (leading dim K), fp16 or bf16
//   * Y is T x N row-major with leading dimension ldy >= N, fp32
//
// Hardware: AMD RDNA3 (gfx1100/gfx1101, Wave32, 64 KiB LDS/CU, 64 MiB MALL)
//   * v_wmma_f32_16x16x16_f16_w32 / v_wmma_f32_16x16x16_bf16_w32
//   * Tile variants:
//       1. gemm_wmma_16x16_1w: 1 wave (32 threads), 16T x 16N x 16K tile, zero LDS/barriers, small T/N.
//       2. gemm_wmma_64x64_4w: 4 waves (128 threads), 64T x 64N x 16K tile, bank-conflict-free LDS for W.
//       3. gemm_wmma_v2_64x128x32: 8 waves (256 threads), 64T x 128N x 32K, 30 KiB LDS (2 WG/CU on gfx1101).

#include "wmma_gemm.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bfloat16.h>

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "strata/kernels/gfx_arch.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif

// STRATA_WMMA_GFX11 is defined by the BUILD (CMakeLists.txt, from CMAKE_HIP_ARCHITECTURES), not inferred
// from compiler macros, so host and device passes agree uniformly.
#if defined(STRATA_WMMA_GFX11)

using v8fp32 = float __attribute__((ext_vector_type(8)));

// RDNA3 (gfx1101) Wave32 & LDS hardware invariants.
constexpr int kGfx1101WaveSize = 32;
constexpr size_t kGfx1101LdsMaxBytes = 65536;  // 64 KiB LDS per CU
constexpr int kLdsPadHalf = 8;                 // +16 B padding: preserves uint4 alignment & avoids 32-bank conflicts

// Wave AA (AA-7): RDNA3 gfx1101 WMMA tile swizzling (GroupSize=8) + s_setprio(1/0) wave priority hints.
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
#define STRATA_RDNA3_WMMA_SETPRIO(prio) __builtin_amdgcn_s_setprio((prio))
#else
#define STRATA_RDNA3_WMMA_SETPRIO(prio) ((void) 0)
#endif

template <int GroupSize = 8>
__device__ __forceinline__ void rdna3_swizzle_tile_id(
    int bx, int by, int grid_x, int grid_y, int& out_m_blk, int& out_n_blk) {
    const int linear = by * grid_x + bx;
    const int blocks_per_group = GroupSize * grid_x;
    const int group_id = linear / blocks_per_group;
    const int first_m = group_id * GroupSize;
    const int group_m = min(GroupSize, grid_y - first_m);
    const int rem = linear - group_id * blocks_per_group;
    out_m_blk = first_m + (rem % group_m);
    out_n_blk = rem / group_m;
}

static bool strata_wmma_gfx11_device() {
    static std::atomic<int> cache[64];   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) return false;
    int c = cache[dev].load(std::memory_order_acquire);
    if (c == 0) {
        hipDeviceProp_t prop{};
        const bool ok = hipGetDeviceProperties(&prop, dev) == hipSuccess &&
                        strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
        c = ok ? 1 : 2;
        cache[dev].store(c, std::memory_order_release);
    }
    return c == 1;
}

bool strata_pf_padded_gemm_available() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata_wmma_gfx11_device() || strata::kernels::hip_unsloth::hip_wmma_device_available();
#else
    return strata_wmma_gfx11_device();
#endif
}

template <typename ElemT>
struct WmmaTraits;

template <>
struct WmmaTraits<_Float16> {
    using vec_t = _Float16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
using wmma_bf16_v16_short = short __attribute__((ext_vector_type(16)));
using wmma_bf16_v16_bf16  = __bf16 __attribute__((ext_vector_type(16)));

template <typename A, typename B, typename C>
__device__ __forceinline__ auto wmma_bf16_w32_adapt(A a, B b, C c, int)
    -> decltype(__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c)) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C wmma_bf16_w32_adapt(A a, B b, C c, long) {
    using AltT = typename std::conditional<std::is_same<A, wmma_bf16_v16_short>::value,
                                           wmma_bf16_v16_bf16, wmma_bf16_v16_short>::type;
    AltT aa, bb;
    __builtin_memcpy(&aa, &a, sizeof(aa));
    __builtin_memcpy(&bb, &b, sizeof(bb));
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(aa, bb, c);
}

template <typename A, typename B, typename C>
__device__ __forceinline__ C wmma_bf16_w32(A a, B b, C c) {
    return wmma_bf16_w32_adapt(a, b, c, 0);
}
#endif

template <>
struct WmmaTraits<__bf16> {
    using vec_t = __bf16 __attribute__((ext_vector_type(16)));
    __device__ static inline v8fp32 mma(vec_t a, vec_t b, v8fp32 c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        return wmma_bf16_w32(a, b, c);
#else
        (void) a; (void) b; (void) c;
        __builtin_trap();
#endif
    }
};

// WGP-safe LDS-only barrier: prevents ROCm 10.2 clang from dropping lgkmcnt(0) / s_wait_dscnt
// before s_barrier in WGP mode on gfx11/gfx12.
static __device__ __forceinline__ void hip_lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Shared device helpers (deduplicated across 16x16_1w, 64x64_4w, and v2_64x128x32).
template <typename ElemT>
__device__ __forceinline__ typename WmmaTraits<ElemT>::vec_t load_frag_row(
    const uint16_t* __restrict__ src, int row, int64_t limit, int64_t stride, int k_tile) {
    typename WmmaTraits<ElemT>::vec_t frag;
    if (row < limit) {
        __builtin_memcpy(&frag, src + (int64_t) row * stride + k_tile, sizeof(frag));
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) frag[i] = 0;
    }
    return frag;
}

__device__ __forceinline__ void store_wmma_tile(
    const v8fp32& acc, float* __restrict__ Y, int m_base, int n_base,
    int64_t T, int64_t N, int64_t ldy, float beta, int lane_lo, int lane_hi) {
    const int out_n = n_base + lane_lo;
    if (out_n >= N) return;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int out_m = m_base + 2 * i + lane_hi;
        if (out_m < T) {
            float* dst = Y + (int64_t) out_m * ldy + out_n;
            *dst = (beta == 0.0f) ? acc[i] : (beta * (*dst) + acc[i]);
        }
    }
}

// ===========================================================================
// Variant 1: 16x16_1w - Single-wave kernel for small T / N (zero LDS).
// ===========================================================================
template <typename ElemT>
__global__ void __launch_bounds__(kGfx1101WaveSize, 8) gemm_wmma_16x16_1w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    const int m_tile = blockIdx.y * 16;
    const int n_tile = blockIdx.x * 16;
    if (m_tile >= T || n_tile >= N) return;

    const int lane = threadIdx.x;   // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;
    v8fp32 c_acc = {0, 0, 0, 0, 0, 0, 0, 0};

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        const auto a_frag = load_frag_row<ElemT>(X, m_tile + lane_lo, T, K, k_tile);
        const auto b_frag = load_frag_row<ElemT>(W, n_tile + lane_lo, N, K, k_tile);
        c_acc = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc);
    }
    store_wmma_tile(c_acc, Y, m_tile, n_tile, T, N, ldy, beta, lane_lo, lane_hi);
}

// ===========================================================================
// Variant 2: 64x64_4w - 4 waves per block (128 threads), 64T x 64N tile.
// Double-buffered bank-conflict-free LDS tile for W (6 KiB total <= 64 KiB/CU).
// ===========================================================================
template <typename ElemT, bool Swizzle = false>
__global__ void __launch_bounds__(128, 4) gemm_wmma_64x64_4w(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    }
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 64;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;   // 0..127
    const int wave_id = tid >> 5;  // 0..3
    const int lane = tid & 31;     // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Bank-conflict-free padded LDS stride: 16 + 8 = 24 halfs (48 B, 16 B aligned for uint4).
    constexpr int kLdsKStride = 16 + kLdsPadHalf;
    alignas(16) __shared__ ElemT b_lds[2][64][kLdsKStride];
    static_assert(sizeof(b_lds) <= kGfx1101LdsMaxBytes, "gemm_wmma_64x64_4w LDS exceeds gfx1101 64 KiB/CU");

    const int row_in_tile = tid >> 1;     // 0..63
    const int k_sub = (tid & 1) << 3;     // 0 or 8
    const int actual_n = n_tile + row_in_tile;

    auto load_w_into_lds = [&](int buf, int k_tile) {
        const int actual_k = k_tile + k_sub;
        uint4 val = {0, 0, 0, 0};
        if (actual_n < N && actual_k < K) {
            val = *reinterpret_cast<const uint4*>(W + (int64_t) actual_n * K + actual_k);
        }
        *reinterpret_cast<uint4*>(&b_lds[buf][row_in_tile][k_sub]) = val;
    };

    load_w_into_lds(0, 0);
    hip_lds_barrier();

    const int m_row = m_tile + wave_id * 16 + lane_lo;
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 16) {
        const int next_buf = 1 - cur_buf;
        if (k_tile + 16 < K) load_w_into_lds(next_buf, k_tile + 16);

        const vec_t a_frag = load_frag_row<ElemT>(X, m_row, T, K, k_tile);
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            vec_t b_frag;
            __builtin_memcpy(&b_frag, &b_lds[cur_buf][j * 16 + lane_lo][0], sizeof(vec_t));
            c_acc[j] = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc[j]);
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }

        hip_lds_barrier();
        cur_buf = next_buf;
    }

    const int m_tile_wave = m_tile + wave_id * 16;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        store_wmma_tile(c_acc[j], Y, m_tile_wave, n_tile + j * 16, T, N, ldy, beta, lane_lo, lane_hi);
    }
}

// ===========================================================================
// W2-2 (opt-in STRATA_WMMA_GEMM_V2=1|2): 64x128x32, 8 waves (256 threads),
// A/B double-buffered LDS (30.0 KiB total -> 2 WG/CU on gfx1101).
// ===========================================================================
template <typename ElemT, bool Swizzle = false>
__global__ void __launch_bounds__(256, 2) gemm_wmma_v2_64x128x32(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    if constexpr (Swizzle) {
        rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    }
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 128;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 5;   // 0..7
    const int wm = wave_id >> 1;    // 0..3
    const int wn = wave_id & 1;     // 0..1
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Double-buffered padded LDS: A [2][64][40] (10 KiB) + B [2][128][40] (20 KiB) = 30.0 KiB
    constexpr int kLdsK32Stride = 32 + kLdsPadHalf;
    alignas(16) __shared__ ElemT a_lds[2][64][kLdsK32Stride];
    alignas(16) __shared__ ElemT b_lds[2][128][kLdsK32Stride];
    static_assert(sizeof(a_lds) + sizeof(b_lds) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_v2_64x128x32 LDS exceeds gfx1101 64 KiB/CU");
    static_assert(2 * (sizeof(a_lds) + sizeof(b_lds)) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_v2_64x128x32 must fit 2 WG/CU in gfx1101 64 KiB LDS");

    const int row0 = tid >> 2;         // 0..63
    const int col = (tid & 3) << 3;    // 0, 8, 16, 24
    const int actual_m = m_tile + row0;
    const int actual_n0 = n_tile + row0;
    const int actual_n1 = n_tile + row0 + 64;

    auto load_ab = [&](int buf, int k_tile) {
        const int ak = k_tile + col;
        uint4 va = {0, 0, 0, 0}, vb0 = {0, 0, 0, 0}, vb1 = {0, 0, 0, 0};
        if (actual_m < T && ak < K)  va  = *reinterpret_cast<const uint4*>(X + (int64_t) actual_m * K + ak);
        if (actual_n0 < N && ak < K) vb0 = *reinterpret_cast<const uint4*>(W + (int64_t) actual_n0 * K + ak);
        if (actual_n1 < N && ak < K) vb1 = *reinterpret_cast<const uint4*>(W + (int64_t) actual_n1 * K + ak);
        *reinterpret_cast<uint4*>(&a_lds[buf][row0][col]) = va;
        *reinterpret_cast<uint4*>(&b_lds[buf][row0][col]) = vb0;
        *reinterpret_cast<uint4*>(&b_lds[buf][row0 + 64][col]) = vb1;
    };

    load_ab(0, 0);
    hip_lds_barrier();

    const int m_lds = wm * 16 + lane_lo;
    const int n_lds = wn * 64 + lane_lo;
    int cur_buf = 0;

    for (int k_tile = 0; k_tile < K; k_tile += 32) {
        const int next_buf = 1 - cur_buf;
        if (k_tile + 32 < K) load_ab(next_buf, k_tile + 32);
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(1); }
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            vec_t a_frag;
            __builtin_memcpy(&a_frag, &a_lds[cur_buf][m_lds][ks], sizeof(vec_t));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vec_t b_frag;
                __builtin_memcpy(&b_frag, &b_lds[cur_buf][n_lds + j * 16][ks], sizeof(vec_t));
                c_acc[j] = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc[j]);
            }
        }
        if constexpr (Swizzle) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        hip_lds_barrier();
        cur_buf = next_buf;
    }

    const int m_tile_wave = m_tile + wm * 16;
    const int n_tile_wave = n_tile + wn * 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        store_wmma_tile(c_acc[j], Y, m_tile_wave, n_tile_wave + j * 16, T, N, ldy, beta, lane_lo, lane_hi);
    }
}

// ===========================================================================
// Wave AA (AA-7, opt-in STRATA_RDNA3_WMMA_SWIZZLE=1): 64x128x64, 8 waves (256 threads),
// single-buffered padded LDS (27.0 KiB <= 31.5 KiB -> 2 WG/CU = 4 waves/SIMD on gfx1101),
// GroupSize=8 vertical tile swizzling, and s_setprio(1/0) bracketing WMMA K-loops.
// ===========================================================================
template <typename ElemT>
__global__ void __launch_bounds__(256, 2) gemm_wmma_rdna3_sb_64x128x64(
    const uint16_t* __restrict__ X,
    const uint16_t* __restrict__ W,
    float* __restrict__ Y,
    int64_t T, int64_t N, int64_t K, int64_t ldy, float beta) {

    using vec_t = typename WmmaTraits<ElemT>::vec_t;
    int m_blk = blockIdx.y;
    int n_blk = blockIdx.x;
    rdna3_swizzle_tile_id<8>(blockIdx.x, blockIdx.y, gridDim.x, gridDim.y, m_blk, n_blk);
    const int m_tile = m_blk * 64;
    const int n_tile = n_blk * 128;
    if (m_tile >= T || n_tile >= N) return;

    const int tid = threadIdx.x;    // 0..255
    const int wave_id = tid >> 5;   // 0..7
    const int wm = wave_id >> 1;    // 0..3
    const int wn = wave_id & 1;     // 0..1
    const int lane = tid & 31;      // 0..31
    const int lane_lo = lane & 15;
    const int lane_hi = lane >> 4;

    v8fp32 c_acc[4] = {{0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0},
                       {0, 0, 0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0, 0, 0}};

    // Single-buffered padded LDS: A [64][72] (9.0 KiB) + B [128][72] (18.0 KiB) = 27.0 KiB (<= 31.5 KiB).
    constexpr int kLdsK64Stride = 64 + kLdsPadHalf;
    alignas(16) __shared__ ElemT a_lds[64][kLdsK64Stride];
    alignas(16) __shared__ ElemT b_lds[128][kLdsK64Stride];
    static_assert(sizeof(a_lds) + sizeof(b_lds) <= 32256,
                  "gemm_wmma_rdna3_sb_64x128x64 LDS exceeds 31.5 KiB single-buffered target");
    static_assert(2 * (sizeof(a_lds) + sizeof(b_lds)) <= kGfx1101LdsMaxBytes,
                  "gemm_wmma_rdna3_sb_64x128x64 must fit 2 WG/CU in gfx1101 64 KiB LDS");

    const int r32 = tid >> 3;          // 0..31
    const int c8 = (tid & 7) << 3;     // 0, 8, 16, 24, 32, 40, 48, 56
    const int am0 = m_tile + r32, am1 = m_tile + r32 + 32;
    const int an0 = n_tile + r32, an1 = n_tile + r32 + 32;
    const int an2 = n_tile + r32 + 64, an3 = n_tile + r32 + 96;

    uint4 ra0 = {0, 0, 0, 0}, ra1 = {0, 0, 0, 0};
    uint4 rb0 = {0, 0, 0, 0}, rb1 = {0, 0, 0, 0}, rb2 = {0, 0, 0, 0}, rb3 = {0, 0, 0, 0};

    auto load_gmem = [&](int k_tile) {
        const int ak = k_tile + c8;
        ra0 = (am0 < T && ak < K) ? *reinterpret_cast<const uint4*>(X + (int64_t) am0 * K + ak) : uint4{0, 0, 0, 0};
        ra1 = (am1 < T && ak < K) ? *reinterpret_cast<const uint4*>(X + (int64_t) am1 * K + ak) : uint4{0, 0, 0, 0};
        rb0 = (an0 < N && ak < K) ? *reinterpret_cast<const uint4*>(W + (int64_t) an0 * K + ak) : uint4{0, 0, 0, 0};
        rb1 = (an1 < N && ak < K) ? *reinterpret_cast<const uint4*>(W + (int64_t) an1 * K + ak) : uint4{0, 0, 0, 0};
        rb2 = (an2 < N && ak < K) ? *reinterpret_cast<const uint4*>(W + (int64_t) an2 * K + ak) : uint4{0, 0, 0, 0};
        rb3 = (an3 < N && ak < K) ? *reinterpret_cast<const uint4*>(W + (int64_t) an3 * K + ak) : uint4{0, 0, 0, 0};
    };

    auto store_lds = [&]() {
        *reinterpret_cast<uint4*>(&a_lds[r32][c8]) = ra0;
        *reinterpret_cast<uint4*>(&a_lds[r32 + 32][c8]) = ra1;
        *reinterpret_cast<uint4*>(&b_lds[r32][c8]) = rb0;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 32][c8]) = rb1;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 64][c8]) = rb2;
        *reinterpret_cast<uint4*>(&b_lds[r32 + 96][c8]) = rb3;
    };

    load_gmem(0);
    store_lds();
    hip_lds_barrier();

    const int m_lds = wm * 16 + lane_lo;
    const int n_lds = wn * 64 + lane_lo;

    for (int k_tile = 0; k_tile < K; k_tile += 64) {
        const bool more = (k_tile + 64 < K);
        if (more) load_gmem(k_tile + 64);

        STRATA_RDNA3_WMMA_SETPRIO(1);
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            vec_t a_frag;
            __builtin_memcpy(&a_frag, &a_lds[m_lds][ks], sizeof(vec_t));
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                vec_t b_frag;
                __builtin_memcpy(&b_frag, &b_lds[n_lds + j * 16][ks], sizeof(vec_t));
                c_acc[j] = WmmaTraits<ElemT>::mma(a_frag, b_frag, c_acc[j]);
            }
        }
        STRATA_RDNA3_WMMA_SETPRIO(0);

        if (more) {
            hip_lds_barrier();
            store_lds();
            hip_lds_barrier();
        }
    }

    const int m_tile_wave = m_tile + wm * 16;
    const int n_tile_wave = n_tile + wn * 64;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        store_wmma_tile(c_acc[j], Y, m_tile_wave, n_tile_wave + j * 16, T, N, ldy, beta, lane_lo, lane_hi);
    }
}

// Opt-in (default OFF, ΔKLD=0.0 when unset) RDNA3 GroupSize=8 tile swizzling + s_setprio(1/0) + single-buffered LDS.
static inline bool rdna3_wmma_swizzle_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_RDNA3_WMMA_SWIZZLE");
        return v != nullptr && std::atoi(v) > 0;
    }();
    return on;
}

static inline int wmma_gemm_v2_mode() {
    static const int m = [] { const char* v = std::getenv("STRATA_WMMA_GEMM_V2"); return v ? std::atoi(v) : 0; }();
    return m;
}

// Opt-in (default OFF, ΔKLD=0) small-M / Split-K tile dispatch hints for 60-CU gfx1101.
static inline bool wmma_splitk_hints_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WMMA_SPLITK_HINTS");
        return v != nullptr && std::atoi(v) > 0;
    }();
    return on;
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
static inline bool wmma_use_unsloth() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_WMMA_UNSLOTH");
        return v != nullptr && std::atoi(v) > 0;
    }();
    return on;
}
#endif

template <typename ElemT>
static inline bool strata_wmma_gemm_dispatch(const uint16_t* X, const uint16_t* W, float* Y,
                                             int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                             void* stream) {
    if (!X || !W || !Y || T <= 0 || N <= 0 || K <= 0) return false;
    if (!strata_wmma_gfx11_device()) return false;
    if (K % 16 != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return false;

    hipStream_t s = static_cast<hipStream_t>(stream);
    const bool aligned16 = ((((uintptr_t) X | (uintptr_t) W) & 15u) == 0);
    const bool swizzle = rdna3_wmma_swizzle_enabled();
    if (swizzle && aligned16 && T >= 32 && N >= 64 && (K % 64 == 0)) {
        dim3 block(256);
        dim3 grid((uint32_t) ((N + 127) / 128), (uint32_t) ((T + 63) / 64), 1);
        gemm_wmma_rdna3_sb_64x128x64<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        return true;
    }
    const int v2 = wmma_gemm_v2_mode();
    if (aligned16 && v2 >= 1 && T >= 32 && N >= 64 && (K % 32 == 0)) {
        dim3 block(256);
        dim3 grid((uint32_t) ((N + 127) / 128), (uint32_t) ((T + 63) / 64), 1);
        if (swizzle) {
            gemm_wmma_v2_64x128x32<ElemT, true><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        } else {
            gemm_wmma_v2_64x128x32<ElemT, false><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        }
        return true;
    }

    // Opt-in small-M tile hint: for 16 <= T < 32 with wide N >= 64, 64x64_4w gives 4x better W reuse in LDS.
    const bool small_m_prefer_64x64 = wmma_splitk_hints_enabled() && T >= 16 && N >= 64 && K >= 1024;
    if (aligned16 && ((T >= 32 && N >= 32) || small_m_prefer_64x64)) {
        dim3 block(128);
        dim3 grid((uint32_t) ((N + 63) / 64), (uint32_t) ((T + 63) / 64), 1);
        if (swizzle) {
            gemm_wmma_64x64_4w<ElemT, true><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        } else {
            gemm_wmma_64x64_4w<ElemT, false><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
        }
    } else {
        dim3 block(kGfx1101WaveSize);
        dim3 grid((uint32_t) ((N + 15) / 16), (uint32_t) ((T + 15) / 16), 1);
        gemm_wmma_16x16_1w<ElemT><<<grid, block, 0, s>>>(X, W, Y, T, N, K, ldy, beta);
    }
    return true;
}

bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (wmma_use_unsloth() || !strata_wmma_gfx11_device()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
    }
#endif
    return strata_wmma_gemm_dispatch<_Float16>(X, W, Y, T, N, K, ldy, beta, stream);
}

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (wmma_use_unsloth() || !strata_wmma_gfx11_device()) {
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
    }
#endif
    return strata_wmma_gemm_dispatch<__bf16>(X, W, Y, T, N, K, ldy, beta, stream);
}

// ===========================================================================
// S23 (opt-in STRATA_PF_GEMM=1): grouped-order prompt projection WMMA kernels.
// ===========================================================================
namespace pfg {
typedef _Float16 h16 __attribute__((ext_vector_type(16)));
typedef __bf16 hb16 __attribute__((ext_vector_type(16)));
typedef float f8 __attribute__((ext_vector_type(8)));
typedef uint32_t hx_u4 __attribute__((ext_vector_type(4)));
constexpr int BM = 128, BK = 32, LDK = BK + kLdsPadHalf, GM = 8;

template <typename VecT, typename SrcT>
__device__ __forceinline__ VecT load_vec16(const SrcT* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(VecT, w);
}

__device__ __forceinline__ void grouped_tile_origin(int b, int M, int N, int bm, int bn, int& m0, int& n0) {
    const int num_m = (M + bm - 1) / bm;
    const int num_n = (N + bn - 1) / bn;
    const int group = b / (GM * num_n);
    const int first_m = group * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem = b % (GM * num_n);
    m0 = (first_m + rem % gsize) * bm;
    n0 = (rem / gsize) * bn;
}

template <int TN>
__device__ __forceinline__ void store_acc_grid(const f8 (&acc)[4][TN], float* __restrict__ Y,
                                               int m0, int n0, int M, int N, int ldy,
                                               int wm, int wn, int WN, int l16, int hi, int accumulate) {
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    float* y = Y + (size_t) m * ldy + n;
                    *y = accumulate ? *y + acc[i][j][e] : acc[i][j][e];
                }
            }
        }
}

template <int BN, int WN, bool SetPrio = false>
__global__ void __launch_bounds__(256, 1) kernel(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                 float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                 int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int TN = WN / 16, NB = BN / 64;
    __shared__ __align__(16) _Float16 sA[2][BM][LDK];
    __shared__ __align__(16) _Float16 sB[2][BN][LDK];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 2, sq = tid & 3;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    f8 acc[4][TN];
    for (int i = 0; i < 4; ++i) for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    uint4 ra0 = ldA(0, sr), ra1 = ldA(0, sr + 64), rb0 = ldB(0, sr), rb1 = ldB(0, sr + 64), rb2 = rb0, rb3 = rb0;
    if constexpr (NB > 2) { rb2 = ldB(0, sr + 128); rb3 = ldB(0, sr + 192); }
    int buf = 0;
    auto store_stage = [&](int b_idx) {
        *reinterpret_cast<uint4*>(&sA[b_idx][sr][8 * sq]) = ra0;
        *reinterpret_cast<uint4*>(&sA[b_idx][sr + 64][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sB[b_idx][sr][8 * sq]) = rb0;
        *reinterpret_cast<uint4*>(&sB[b_idx][sr + 64][8 * sq]) = rb1;
        if constexpr (NB > 2) {
            *reinterpret_cast<uint4*>(&sB[b_idx][sr + 128][8 * sq]) = rb2;
            *reinterpret_cast<uint4*>(&sB[b_idx][sr + 192][8 * sq]) = rb3;
        }
    };
    store_stage(0);
    hip_lds_barrier();
    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = k0 + BK < K;
        if (more) {
            ra0 = ldA(k0 + BK, sr); ra1 = ldA(k0 + BK, sr + 64); rb0 = ldB(k0 + BK, sr); rb1 = ldB(k0 + BK, sr + 64);
            if constexpr (NB > 2) { rb2 = ldB(k0 + BK, sr + 128); rb3 = ldB(k0 + BK, sr + 192); }
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            h16 a[4], bb[TN];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = load_vec16<h16>(&sA[buf][64 * wm + 16 * i + l16][ks]);
#pragma unroll
            for (int j = 0; j < TN; ++j) bb[j] = load_vec16<h16>(&sB[buf][WN * wn + 16 * j + l16][ks]);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a[i], bb[j], acc[i][j]);
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            const int nb = buf ^ 1;
            store_stage(nb);
            hip_lds_barrier();
            buf = nb;
        }
    }
    store_acc_grid<TN>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

template <bool SetPrio = false>
__global__ void __launch_bounds__(256, 1) kernel_bk64(const _Float16* __restrict__ X, const _Float16* __restrict__ W,
                                                      float* __restrict__ Y, int M, int N, int K, int ldy, int accumulate,
                                                      int ldx, int ldw) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 256, WN = 64, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) _Float16 sA[BM][LDK64];
    __shared__ __align__(16) _Float16 sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_bk64 LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(W + (size_t) min(n0 + r, N - 1) * ldw + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6, rb7;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
        rb4 = ldB(k0, sr + 128); rb5 = ldB(k0, sr + 160); rb6 = ldB(k0, sr + 192); rb7 = ldB(k0, sr + 224);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
        *reinterpret_cast<uint4*>(&sB[sr + 128][8 * sq]) = rb4; *reinterpret_cast<uint4*>(&sB[sr + 160][8 * sq]) = rb5;
        *reinterpret_cast<uint4*>(&sB[sr + 192][8 * sq]) = rb6; *reinterpret_cast<uint4*>(&sB[sr + 224][8 * sq]) = rb7;
    };
    f8 acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(1); }
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const h16 a0 = load_vec16<h16>(&sA[ar][ks]), a1 = load_vec16<h16>(&sA[ar + 16][ks]),
                      a2 = load_vec16<h16>(&sA[ar + 32][ks]), a3 = load_vec16<h16>(&sA[ar + 48][ks]);
            const h16 b0 = load_vec16<h16>(&sB[br][ks]), b1 = load_vec16<h16>(&sB[br + 16][ks]),
                      b2 = load_vec16<h16>(&sB[br + 32][ks]), b3 = load_vec16<h16>(&sB[br + 48][ks]);
#define PFG_ROW(i, a)                                                                                                 \
    acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[i][0]);                                         \
    acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[i][1]);                                         \
    acc[i][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[i][2]);                                         \
    acc[i][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[i][3]);
            PFG_ROW(0, a0) PFG_ROW(1, a1) PFG_ROW(2, a2) PFG_ROW(3, a3)
#undef PFG_ROW
        }
        if constexpr (SetPrio) { STRATA_RDNA3_WMMA_SETPRIO(0); }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
    store_acc_grid<4>(acc, Y, m0, n0, M, N, ldy, wm, wn, WN, l16, hi, accumulate);
#endif
}

__global__ void __launch_bounds__(256, 1) kernel_hcdown(const uint16_t* __restrict__ X, int ldx,
                                                        const uint16_t* __restrict__ Wd, const uint16_t* __restrict__ Wi,
                                                        int nd, int ni, float* __restrict__ lo, float* __restrict__ inj,
                                                        int M, int K) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 128, WN = 32, TN = 2, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcdown LDS exceeds gfx1101 64 KiB/CU");
    const int N = nd + ni;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        const uint16_t* row = n < nd ? Wd + (size_t) n * K : Wi + (size_t) (n - nd) * K;
        return *reinterpret_cast<const uint4*>(row + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]), b1 = load_vec16<hb16>(&sB[br + 16][ks]);
            acc[0][0] = wmma_bf16_w32(a0, b0, acc[0][0]);
            acc[1][0] = wmma_bf16_w32(a1, b0, acc[1][0]);
            acc[2][0] = wmma_bf16_w32(a2, b0, acc[2][0]);
            acc[3][0] = wmma_bf16_w32(a3, b0, acc[3][0]);
            acc[0][1] = wmma_bf16_w32(a0, b1, acc[0][1]);
            acc[1][1] = wmma_bf16_w32(a1, b1, acc[1][1]);
            acc[2][1] = wmma_bf16_w32(a2, b1, acc[2][1]);
            acc[3][1] = wmma_bf16_w32(a3, b1, acc[3][1]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    if (n < nd) lo[(size_t) m * nd + n] = acc[i][j][e];
                    else inj[(size_t) m * ni + (n - nd)] = acc[i][j][e];
                }
            }
        }
#endif
}

constexpr int HX_N = 320, HX_BN = 160, HX_BM = 96, HX_BK = 64, HX_LDK = HX_BK + kLdsPadHalf, HX_NT = 192, HX_K = 10240;

template <int HX_N_T, int HX_BN_T, int HX_K_T>
__global__ void __launch_bounds__(HX_NT, 1) kernel_hcd_exact(const uint16_t* __restrict__ X, int ldx,
                                                             const uint16_t* __restrict__ W, float* __restrict__ Y, int M) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int K = HX_K_T, BN = HX_BN_T, BMT = HX_BM, BK = HX_BK, NT = HX_NT;
    constexpr int NW = BN / 32;
    __shared__ __align__(16) uint16_t sA[BMT][HX_LDK];
    __shared__ __align__(16) uint16_t sB[BN][HX_LDK];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcd_exact LDS exceeds gfx1101 64 KiB/CU");
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave % 3, wn = wave / 3, nbase = BN * (blockIdx.x & 1);
    const int tt = blockIdx.x >> 1, m0 = tt * BMT;
    constexpr int nslab = K / BK;
    const int rot = (2 * (tt & 31)) % nslab;
    hx_u4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3, rb4, rb5, rb6;
#define HX_LDA(v, i) { const int idx = tid + NT * (i), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * q); }
#define HX_LDB(v, i) { const int idx = min(tid + NT * (i), BN * 8 - 1), r = idx >> 3, q = idx & 7; v = *reinterpret_cast<const hx_u4*>(W + (size_t) (nbase + r) * K + k0 + 8 * q); }
#define HX_STA(v, i) { const int idx = tid + NT * (i); *reinterpret_cast<hx_u4*>(&sA[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_STB(v, i) { const int idx = tid + NT * (i); if (idx < BN * 8) *reinterpret_cast<hx_u4*>(&sB[idx >> 3][8 * (idx & 7)]) = v; }
#define HX_LOAD(k0v) { const int k0 = (k0v); HX_LDA(ra0, 0) HX_LDA(ra1, 1) HX_LDA(ra2, 2) HX_LDA(ra3, 3) HX_LDB(rb0, 0) HX_LDB(rb1, 1) HX_LDB(rb2, 2) HX_LDB(rb3, 3) HX_LDB(rb4, 4) HX_LDB(rb5, 5) HX_LDB(rb6, 6) }
#define HX_STORE() { HX_STA(ra0, 0) HX_STA(ra1, 1) HX_STA(ra2, 2) HX_STA(ra3, 3) HX_STB(rb0, 0) HX_STB(rb1, 1) HX_STB(rb2, 2) HX_STB(rb3, 3) HX_STB(rb4, 4) HX_STB(rb5, 5) HX_STB(rb6, 6) }
    f8 acc[2][NW];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NW; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    HX_LOAD(rot * BK);
    HX_STORE();
    hip_lds_barrier();
    const int ar = 32 * wm + l16, br = (16 * NW) * wn + l16;
    for (int s = 0; s < nslab; ++s) {
        const bool more = s + 1 < nslab;
        if (more) HX_LOAD(((s + 1 + rot) % nslab) * BK);
#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]);
#pragma unroll
            for (int j = 0; j < NW; ++j) {
                const hb16 bj = load_vec16<hb16>(&sB[br + 16 * j][ks]);
                acc[0][j] = wmma_bf16_w32(a0, bj, acc[0][j]);
                acc[1][j] = wmma_bf16_w32(a1, bj, acc[1][j]);
            }
        }
        if (more) {
            hip_lds_barrier();
            HX_STORE();
            hip_lds_barrier();
        }
    }
#undef HX_LDA
#undef HX_LDB
#undef HX_STA
#undef HX_STB
#undef HX_LOAD
#undef HX_STORE
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < NW; ++j) {
            const int n = nbase + (16 * NW) * wn + 16 * j + l16;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
                if (m < M) Y[(size_t) m * HX_N_T + n] = acc[i][j][e];
            }
        }
#endif
}

template <bool OUT_F16>
__global__ void __launch_bounds__(256, 1) kernel_hcdown_silu(const uint16_t* __restrict__ X, int ldx,
                                                             const uint16_t* __restrict__ Wd,
                                                             const uint16_t* __restrict__ Wi, int nd, int ni,
                                                             uint16_t* __restrict__ lo16, float* __restrict__ inj,
                                                             int M, int K, float inv_hc) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
    constexpr int BN = 128, WN = 32, TN = 2, BK64 = 64, LDK64 = BK64 + kLdsPadHalf;
    __shared__ __align__(16) uint16_t sA[BM][LDK64];
    __shared__ __align__(16) uint16_t sB[BN][LDK64];
    static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101LdsMaxBytes, "pfg::kernel_hcdown_silu LDS exceeds gfx1101 64 KiB/CU");
    const int N = nd + ni;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, l16 = lane & 15, hi = lane >> 4;
    const int wm = wave & 1, wn = wave >> 1;
    int m0 = 0, n0 = 0;
    grouped_tile_origin(blockIdx.x, M, N, BM, BN, m0, n0);
    const int sr = tid >> 3, sq = tid & 7;
    auto ldA = [&](int k0, int r) -> uint4 {
        return *reinterpret_cast<const uint4*>(X + (size_t) min(m0 + r, M - 1) * ldx + k0 + 8 * sq);
    };
    auto ldB = [&](int k0, int r) -> uint4 {
        const int n = min(n0 + r, N - 1);
        const uint16_t* row = n < nd ? Wd + (size_t) n * K : Wi + (size_t) (n - nd) * K;
        return *reinterpret_cast<const uint4*>(row + k0 + 8 * sq);
    };
    uint4 ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
    auto load = [&](int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        rb0 = ldB(k0, sr); rb1 = ldB(k0, sr + 32); rb2 = ldB(k0, sr + 64); rb3 = ldB(k0, sr + 96);
    };
    auto store = [&]() {
        *reinterpret_cast<uint4*>(&sA[sr][8 * sq]) = ra0; *reinterpret_cast<uint4*>(&sA[sr + 32][8 * sq]) = ra1;
        *reinterpret_cast<uint4*>(&sA[sr + 64][8 * sq]) = ra2; *reinterpret_cast<uint4*>(&sA[sr + 96][8 * sq]) = ra3;
        *reinterpret_cast<uint4*>(&sB[sr][8 * sq]) = rb0; *reinterpret_cast<uint4*>(&sB[sr + 32][8 * sq]) = rb1;
        *reinterpret_cast<uint4*>(&sB[sr + 64][8 * sq]) = rb2; *reinterpret_cast<uint4*>(&sB[sr + 96][8 * sq]) = rb3;
    };
    f8 acc[4][TN];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    load(0);
    store();
    hip_lds_barrier();
    const int ar = 64 * wm + l16, br = WN * wn + l16;
    for (int k0 = 0; k0 < K; k0 += BK64) {
        const bool more = k0 + BK64 < K;
        if (more) load(k0 + BK64);
#pragma unroll
        for (int ks = 0; ks < BK64; ks += 16) {
            const hb16 a0 = load_vec16<hb16>(&sA[ar][ks]), a1 = load_vec16<hb16>(&sA[ar + 16][ks]),
                       a2 = load_vec16<hb16>(&sA[ar + 32][ks]), a3 = load_vec16<hb16>(&sA[ar + 48][ks]);
            const hb16 b0 = load_vec16<hb16>(&sB[br][ks]), b1 = load_vec16<hb16>(&sB[br + 16][ks]);
            acc[0][0] = wmma_bf16_w32(a0, b0, acc[0][0]);
            acc[1][0] = wmma_bf16_w32(a1, b0, acc[1][0]);
            acc[2][0] = wmma_bf16_w32(a2, b0, acc[2][0]);
            acc[3][0] = wmma_bf16_w32(a3, b0, acc[3][0]);
            acc[0][1] = wmma_bf16_w32(a0, b1, acc[0][1]);
            acc[1][1] = wmma_bf16_w32(a1, b1, acc[1][1]);
            acc[2][1] = wmma_bf16_w32(a2, b1, acc[2][1]);
            acc[3][1] = wmma_bf16_w32(a3, b1, acc[3][1]);
        }
        if (more) {
            hip_lds_barrier();
            store();
            hip_lds_barrier();
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int n = n0 + WN * wn + 16 * j + l16;
            if (n >= N) continue;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
                if (m < M) {
                    const float v = acc[i][j][e];
                    if (n < nd) {
                        const float x = v * inv_hc;
                        const float s = x / (1.0f + __expf(-x));
                        if constexpr (OUT_F16) {
                            const float sc = isnan(s) ? s : fminf(fmaxf(s, -65504.0f), 65504.0f);
                            lo16[(size_t) m * nd + n] = __half_as_ushort(__float2half_rn(sc));
                        } else {
                            uint32_t u = __float_as_uint(s);
                            if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                                lo16[(size_t) m * nd + n] = 0x7FC0u;
                            } else {
                                u += 0x7FFFu + ((u >> 16) & 1u);
                                lo16[(size_t) m * nd + n] = static_cast<uint16_t>(u >> 16);
                            }
                        }
                    } else {
                        inj[(size_t) m * ni + (n - nd)] = v;
                    }
                }
            }
        }
#endif
}
}  // namespace pfg

bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream) {
    if (!X || !Wd || !Wi || !lo || !inj || T < 64 || nd < 1 || ni < 0 || K % 64 != 0 || ldx < K || ldx % 8 != 0) return false;
    if ((((uintptr_t) X | (uintptr_t) Wd | (uintptr_t) Wi) & 15u) != 0) return false;
    if (T > (1LL << 30) || K > (1LL << 30) || ldx > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    const unsigned grid = (unsigned) (mt * ((nd + ni + 127) / 128));
    pfg::kernel_hcdown<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni,
                                                                            lo, inj, (int) T, (int) K);
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_silu_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                                int64_t ni, uint16_t* lo16, float* inj, int64_t T, int64_t K, float inv_hc,
                                bool out_f16, void* stream) {
    if (!X || !Wd || !Wi || !lo16 || !inj || T < 64 || nd < 1 || ni < 0 || K < 64 || K % 64 != 0 || ldx < K || ldx % 8 != 0)
        return false;
    if ((((uintptr_t) X | (uintptr_t) Wd | (uintptr_t) Wi) & 15u) != 0) return false;
    if (T > (1LL << 30) || K > (1LL << 30) || ldx > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) return false;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    const unsigned grid = (unsigned) (mt * ((nd + ni + 127) / 128));
    hipStream_t s = static_cast<hipStream_t>(stream);
    if (out_f16) {
        pfg::kernel_hcdown_silu<true><<<grid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
    } else {
        pfg::kernel_hcdown_silu<false><<<grid, 256, 0, s>>>(X, (int) ldx, Wd, Wi, (int) nd, (int) ni, lo16, inj, (int) T, (int) K, inv_hc);
    }
    return hipGetLastError() == hipSuccess;
}

bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream) {
    if (!X || !W || !Y || T < 1 || ldx < K || ldx % 8 != 0 || ldx > (1LL << 30) || T > (1LL << 30))
        return false;
    if (!strata_wmma_gfx11_device()) return false;
    const unsigned grid = (unsigned) (2 * ((T + pfg::HX_BM - 1) / pfg::HX_BM));
    if (N == pfg::HX_N && K == pfg::HX_K) {
        pfg::kernel_hcd_exact<320, 160, 10240><<<grid, pfg::HX_NT, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, W, Y, (int) T);
        return hipGetLastError() == hipSuccess;
    }
    if (N == 256 && K == 8192) {
        pfg::kernel_hcd_exact<256, 128, 8192><<<grid, pfg::HX_NT, 0, static_cast<hipStream_t>(stream)>>>(X, (int) ldx, W, Y, (int) T);
        return hipGetLastError() == hipSuccess;
    }
    return false;
}

bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream) {
    return strata_pf_gemm_f16_ld(X, K, W, K, Y, T, N, K, ldy, beta, stream);
}

bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
    if (!X || !W || !Y || T < 64 || N < 512 || K % pfg::BK != 0 || K < pfg::BK) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    if (ldy <= 0) ldy = N;
    if (ldx < K || ldw < K || ldx % 8 != 0 || ldw % 8 != 0 || ldx > (1LL << 30) || ldw > (1LL << 30)) return false;
    if (ldy < N || T > (1LL << 30) || N > (1LL << 30) || K > (1LL << 30)) return false;
    if (!strata_wmma_gfx11_device()) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, ldx, W, ldw, Y, T, N, K, ldy, beta, stream);
#else
        return false;
#endif
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int acc = beta == 1.0f ? 1 : 0;
    const int64_t mt = (T + pfg::BM - 1) / pfg::BM;
    static const bool bk64 = [] { const char* v = std::getenv("STRATA_PF_BK64"); return !v || v[0] != '0'; }();
    const bool setprio = rdna3_wmma_swizzle_enabled();
    if (N >= 1024 && bk64 && K % 64 == 0) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        if (setprio) {
            pfg::kernel_bk64<true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                        (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            pfg::kernel_bk64<false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                         (int) ldy, acc, (int) ldx, (int) ldw);
        }
    } else if (N >= 1024) {
        const unsigned grid = (unsigned) (mt * ((N + 255) / 256));
        if (setprio) {
            pfg::kernel<256, 64, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                            (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            pfg::kernel<256, 64, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                             (int) ldy, acc, (int) ldx, (int) ldw);
        }
    } else {
        const unsigned grid = (unsigned) (mt * ((N + 127) / 128));
        if (setprio) {
            pfg::kernel<128, 32, true><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                            (int) ldy, acc, (int) ldx, (int) ldw);
        } else {
            pfg::kernel<128, 32, false><<<grid, 256, 0, s>>>((const _Float16*) X, (const _Float16*) W, Y, (int) T, (int) N, (int) K,
                                                             (int) ldy, acc, (int) ldx, (int) ldw);
        }
    }
    return hipGetLastError() == hipSuccess;
}

#else
// Non-GFX11 compilation fallback (forwards to RDNA4 gfx12 Wave32 WMMA when built with HIP)
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, ldx, W, ldw, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) ldx; (void) W; (void) ldw; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_pf_padded_gemm_available() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_wmma_device_available();
#else
    return false;
#endif
}
bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                           int64_t, int64_t, void*) {
    return false;
}
bool strata_pf_hcdown_silu_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, uint16_t*,
                                float*, int64_t, int64_t, float, bool, void*) {
    return false;
}
bool strata_pf_hcdown_exact_bf16(const uint16_t*, int64_t, const uint16_t*, float*, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_f16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(X, K, W, K, Y, T, N, K, ldy, beta, stream);
#else
    (void) X; (void) W; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return false;
#endif
}
#endif
