// Split module from engine/src/prefill/kernels.cu: RX 7800 XT (gfx1101, ROCm 10.2 / HIP) exclusive stub.
// CUDA sm_80+/sm_90/sm_120 PTX (cp.async / prefetch.global.L2 / keyhead / tensor-core GDN) paths have been stripped.
// On RX 7800 XT (gfx1101), GDN prefill dispatches to kernels_gdn_hip_quad.cuh, kernels_gdn_hip_wmma.cuh, and gdn_chunk.cu.
#pragma once

#if !defined(__HIPCC__)
#include <cstddef>
#include <cstdint>

constexpr int GDN_TB = 8;
constexpr int VPK = HV / HK;
constexpr int64_t kGdnChunkedMin = 128;
constexpr int64_t kGdnTcMin = 128;
constexpr int GCH = 32;
constexpr int GSB = 2048;
constexpr int GDV = 16;
constexpr int GKP = S + 4;
constexpr int GTP = GCH + 1;

#include "gdn_tc.cuh"

inline bool gdn_keyhead_ok() { return false; }

inline float* gdn_chunk_scratch() { return nullptr; }

inline cudaError_t gdn_rec_chunked(float*, const float*, const float*, const float*, float*, int64_t T,
                                   cudaStream_t) {
    return T <= 0 ? cudaSuccess : cudaErrorNotSupported;
}

inline int gdn_tc_tiles() { return 1; }

struct GdnTcNorm {
    const float* z;
    const float* gamma;
    float eps;
    uint16_t* y16;
    int64_t ld16;
};

inline cudaError_t gdn_rec_tc(float*, const float*, const float*, const float*, float*, int64_t T,
                              cudaStream_t, bool = false, int = 3, const GdnTcNorm* = nullptr, int = 1) {
    return T <= 0 ? cudaSuccess : cudaErrorNotSupported;
}

inline const char* gdn_chunk_why(bool, cudaError_t, bool, bool = false) {
    return "CUDA GDN chunk/TC kernels stripped in RX 7800 XT (gfx1101) HIP-exclusive build";
}
#endif  // !__HIPCC__
