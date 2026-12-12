// src/prefill/gdn_tc.cuh - RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB MALL, ROCm 10.2 / HIP) exclusive stub.
// CUDA sm_80+/sm_90/sm_120 PTX (ldmatrix / mma.sync / ld.shared.v4 / redux.sync) paths have been stripped.
// On RX 7800 XT (gfx1101), prefill GDN uses native RDNA3 HIP WMMA (kernels_gdn_hip_wmma.cuh) and
// quad-lane Wave32 DPP recurrence kernels (kernels_gdn_hip_quad.cuh).
#pragma once

#if !defined(__HIPCC__)
#include <cstddef>
#include <cstdint>

constexpr int GTC_KP = S + 8;
constexpr int GTC_VP = S + 4;
constexpr int GTC_PP = GCH + 8;
constexpr int GTC_CW = S / 16;
constexpr int GTC_NB = GSB / GCH;

template <bool NORM>
constexpr size_t kTcScanSmem = 2 * (4 * GCH * GTC_KP * 2 + GCH * GTC_VP * 4 + (NORM ? GCH * GTC_VP * 4 : 0) +
                                    4 * GCH * GTC_PP * 2 + GCH * 16 + (NORM ? GCH * GTC_CW * 4 : 0)) + 16;
constexpr size_t kTcScanSmemSplit = 2 * (4 * GCH * GTC_KP * 2 + GCH * 16) + GCH * GTC_VP * 4 + 4 * GCH * GTC_PP * 2 + 16;
constexpr size_t kTcScanSmemSplitNorm = kTcScanSmemSplit + GTC_CW * GCH * 4;
constexpr size_t kTcPrepSmem = (size_t) 4 * GCH * GTC_KP * 2 + 2 * GCH * GTP * 4;

struct GtcScratch {
    uint16_t* ti;
    float* te;
    float4* sc;
    uint16_t* kq;
    uint16_t* pi;
};

inline GtcScratch gdn_tc_scratch() {
    return {nullptr, nullptr, nullptr, nullptr, nullptr};
}

__global__ void gdn_tc_prep_kernel(const float* __restrict__, const float* __restrict__,
                                   const float* __restrict__, uint16_t* __restrict__,
                                   float* __restrict__, float4* __restrict__,
                                   uint16_t* __restrict__, uint16_t* __restrict__, int64_t,
                                   int64_t) {
    __trap();
}

template <bool NORM, bool SPLIT = false, int NP = 3, int NTL = 1>
__global__ void gdn_tc_scan_kernel(float* __restrict__, const float* __restrict__, const uint16_t* __restrict__,
                                   const float* __restrict__, const float4* __restrict__, const uint16_t* __restrict__,
                                   const uint16_t* __restrict__, float* __restrict__, int64_t, int, int64_t,
                                   const float* __restrict__ = nullptr, const float* __restrict__ = nullptr, float = 0.0f,
                                   uint16_t* __restrict__ = nullptr, int64_t = 0) {
    __trap();
}
#endif  // !__HIPCC__
