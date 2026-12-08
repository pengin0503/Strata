// engine/src/kernels/hip/hip_dpp.cuh
// Bit-exact (0-ULP, dKLD = 0.0) Wave32 register-only XOR butterfly primitives for RDNA3 (gfx1101).
// Descending order (M = 16 -> 8 -> 4 -> 2 -> 1):
//   M = 16      : v_permlanex16_b32 (cross-row 16-lane swap, pure VALU, 0 LDS)
//   M = 8,4,2,1 : DPP16 row_xmask:M (dpp_ctrl = 0x160 | M, folds into v_add_f32_dpp / v_max_f32_dpp)
//
// Round 25 Track 2 hot sites (Niko1221/Strata@7f7dda38):
//   P1: engine/src/kernels/cuda/qsa_select.cu:2063 (block_scores_multi_body)
//   P2: engine/src/kernels/cuda/iq_kernels.cu:7128-7131 (native_gu_fused_kernel)
//   P3: engine/src/kernels/cuda/iq_kernels.cu:2075-2078, 2124-2127, 2133-2137 (row_dot2_*_sub16)
//   P4: engine/src/kernels/cuda/iq_kernels.cu:976-980 (warp_sum)
//   P5: engine/src/kernels/cuda/iq_kernels.cu:1871, 1920, 1956, 1992, 2029, 6794, 6851
#pragma once

#include <cstdint>
#include <cuda_runtime.h>

#if !defined(STRATA_HIP_DPP_REDUCE)
#  if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__) && !defined(STRATA_HIP_GFX906)
#    define STRATA_HIP_DPP_REDUCE 1
#  else
#    define STRATA_HIP_DPP_REDUCE 0
#  endif
#endif

#if STRATA_HIP_DPP_REDUCE && (!defined(__HIP_PLATFORM_AMD__) || defined(STRATA_HIP_GFX906))
#  undef STRATA_HIP_DPP_REDUCE
#  define STRATA_HIP_DPP_REDUCE 0
#endif

namespace strata::kernels::hip_dpp {

template <int M>
__device__ __forceinline__ int xor_move_i32(int bits) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8 || M == 16, "Wave32 XOR mask must be 1,2,4,8,16");
#if STRATA_HIP_DPP_REDUCE
    if constexpr (M == 16) {
        return __builtin_amdgcn_permlanex16(bits, bits, 0x76543210u, 0xfedcba98u, false, false);
    } else {
        return __builtin_amdgcn_update_dpp(0, bits, 0x160 | M, 0xf, 0xf, false);
    }
#else
    return __shfl_xor_sync(0xffffffffu, bits, M);
#endif
}

template <int M>
__device__ __forceinline__ float xor_move(float v) {
    return __int_as_float(xor_move_i32<M>(__float_as_int(v)));
}

template <int M>
__device__ __forceinline__ int xor_move(int v) {
    return xor_move_i32<M>(v);
}

template <int M>
__device__ __forceinline__ uint32_t xor_move(uint32_t v) {
    return static_cast<uint32_t>(xor_move_i32<M>(static_cast<int>(v)));
}

template <int M>
__device__ __forceinline__ uint64_t xor_move(uint64_t v) {
    const uint32_t lo = xor_move<M>(static_cast<uint32_t>(v));
    const uint32_t hi = xor_move<M>(static_cast<uint32_t>(v >> 32));
    return static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32);
}

template <int WIDTH = 32, typename T>
__device__ __forceinline__ T warp_sum(T v) {
    static_assert(WIDTH == 2 || WIDTH == 4 || WIDTH == 8 || WIDTH == 16 || WIDTH == 32, "invalid WIDTH");
    if constexpr (WIDTH >= 32) v += xor_move<16>(v);
    if constexpr (WIDTH >= 16) v += xor_move<8>(v);
    if constexpr (WIDTH >= 8)  v += xor_move<4>(v);
    if constexpr (WIDTH >= 4)  v += xor_move<2>(v);
    if constexpr (WIDTH >= 2)  v += xor_move<1>(v);
    return v;
}

template <int WIDTH = 32>
__device__ __forceinline__ float warp_max(float v) {
    static_assert(WIDTH == 2 || WIDTH == 4 || WIDTH == 8 || WIDTH == 16 || WIDTH == 32, "invalid WIDTH");
    if constexpr (WIDTH >= 32) v = fmaxf(v, xor_move<16>(v));
    if constexpr (WIDTH >= 16) v = fmaxf(v, xor_move<8>(v));
    if constexpr (WIDTH >= 8)  v = fmaxf(v, xor_move<4>(v));
    if constexpr (WIDTH >= 4)  v = fmaxf(v, xor_move<2>(v));
    if constexpr (WIDTH >= 2)  v = fmaxf(v, xor_move<1>(v));
    return v;
}

template <int WIDTH = 32, typename T>
__device__ __forceinline__ void warp_sum_pair(T& a, T& b) {
    static_assert(WIDTH == 2 || WIDTH == 4 || WIDTH == 8 || WIDTH == 16 || WIDTH == 32, "invalid WIDTH");
    if constexpr (WIDTH >= 32) { a += xor_move<16>(a); b += xor_move<16>(b); }
    if constexpr (WIDTH >= 16) { a += xor_move<8>(a);  b += xor_move<8>(b);  }
    if constexpr (WIDTH >= 8)  { a += xor_move<4>(a);  b += xor_move<4>(b);  }
    if constexpr (WIDTH >= 4)  { a += xor_move<2>(a);  b += xor_move<2>(b);  }
    if constexpr (WIDTH >= 2)  { a += xor_move<1>(a);  b += xor_move<1>(b);  }
}

template <int WIDTH = 32>
__device__ __forceinline__ void warp_amax_sum(float& amax, float& sum) {
    static_assert(WIDTH == 2 || WIDTH == 4 || WIDTH == 8 || WIDTH == 16 || WIDTH == 32, "invalid WIDTH");
    if constexpr (WIDTH >= 32) { amax = fmaxf(amax, xor_move<16>(amax)); sum += xor_move<16>(sum); }
    if constexpr (WIDTH >= 16) { amax = fmaxf(amax, xor_move<8>(amax));  sum += xor_move<8>(sum);  }
    if constexpr (WIDTH >= 8)  { amax = fmaxf(amax, xor_move<4>(amax));  sum += xor_move<4>(sum);  }
    if constexpr (WIDTH >= 4)  { amax = fmaxf(amax, xor_move<2>(amax));  sum += xor_move<2>(sum);  }
    if constexpr (WIDTH >= 2)  { amax = fmaxf(amax, xor_move<1>(amax));  sum += xor_move<1>(sum);  }
}

}  // namespace strata::kernels::hip_dpp
