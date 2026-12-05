// include/strata/kernels/gfx11_nt_load.hpp
// Opt-in RDNA 3 (gfx1101) non-temporal weight load helper (STRATA_GFX11_NT_WEIGHTS=1) and
// occupancy attribute macro (STRATA_GFX1101_NH_WPE) for Wave 14 Infinity Cache preservation.
// On gfx1101, __builtin_nontemporal_load emits slc=1 dlc=1 so streaming MoE weights bypass the
// 64 MB Infinity Cache instead of evicting hot KV cache and activations.
#pragma once

#include <cstdint>

namespace strata::kernels {

#if defined(__HIPCC__) && defined(STRATA_GFX11_NT_WEIGHTS)
template <typename T>
__device__ __forceinline__ T gfx11_nt_load(const T* ptr) {
    return __builtin_nontemporal_load(ptr);
}
#elif defined(__CUDACC__) || defined(__HIPCC__)
template <typename T>
__device__ __forceinline__ T gfx11_nt_load(const T* ptr) {
    return *ptr;
}
#else
template <typename T>
inline T gfx11_nt_load(const T* ptr) {
    return *ptr;
}
#endif

}  // namespace strata::kernels

#if defined(__HIPCC__) && defined(STRATA_GFX1101_NH_WPE)
#define STRATA_GFX1101_WAVES_PER_EU __attribute__((amdgpu_waves_per_eu(2, 4)))
#else
#define STRATA_GFX1101_WAVES_PER_EU
#endif
