// src/prefill/moe_fp8_mxf_tc.cu - RX 7800 XT (gfx1101, Wave32, 60 CUs, ROCm 10.2 / HIP) exclusive stub.
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Hardware MXFP8 (mxf8f6f4 UE8M0 block-scaled E4M3) tensor-core MoE prefill is Blackwell (sm_120) only and
// absent on RX 7800 XT (gfx1101 / RDNA3). All dead CUDA sm_120 PTX (cp.async, ldmatrix, mma.mxf8f6f4,
// __nv_fp8_e4m3) and CUDA device-attribute probes are stripped; the public interface and STRATA_PF_MXFP8_MOE
// env toggle are preserved for clean HIP-exclusive builds.
#include "strata/prefill/moe_fp8_mxf_tc.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "strata/quant/types.hpp"

namespace strata::prefill::fp8_mxf_tc {
namespace {

#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "moe_fp8_mxf_tc requires Wave32 (gfx1101)");
#endif

constexpr int T_Q5_1 = static_cast<int>(strata::quant::Type::Q5_1);
constexpr int T_Q8_0 = static_cast<int>(strata::quant::Type::Q8_0);
constexpr int T_Q4_K = static_cast<int>(strata::quant::Type::Q4_K);
constexpr int T_Q5_K = static_cast<int>(strata::quant::Type::Q5_K);
constexpr int T_IQ3_XXS = static_cast<int>(strata::quant::Type::IQ3_XXS);
constexpr int T_IQ4_NL = static_cast<int>(strata::quant::Type::IQ4_NL);
constexpr int T_IQ3_S = static_cast<int>(strata::quant::Type::IQ3_S);
constexpr int T_IQ2_S = static_cast<int>(strata::quant::Type::IQ2_S);
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);

constexpr int K_STEP = 64;

inline bool gu_covered(int t) {
    return t == T_IQ3_S || t == T_IQ3_XXS || t == T_IQ2_S || t == T_IQ4_XS ||
           t == T_Q4_K || t == T_Q5_K || t == T_Q8_0;
}

inline bool d_covered(int t) {
    return t == T_IQ4_NL || t == T_Q5_1 || t == T_Q8_0;
}

}  // namespace

bool built() { return false; }

bool available() { return false; }

bool wanted(int gu_type, int d_type) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_MXFP8_MOE");
        if (v == nullptr || v[0] == '\0') return 0;
        return std::atoi(v) != 0 ? 1 : 0;
    }();
    if (env == 0) return false;
    return available() && gu_covered(gu_type) && d_covered(d_type);
}

void quantize_act(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    (void) x;
    (void) xa;
    (void) stream;
    if (cols < 0 || cols % K_STEP != 0) {
        std::fprintf(stderr, "fp8_mxf_tc::quantize_act: cols=%lld must be a non-negative multiple of %d\n",
                     static_cast<long long>(cols), K_STEP);
        std::exit(1);
    }
    if (rows <= 0 || cols == 0) return;
    std::fprintf(stderr, "fp8_mxf_tc::quantize_act: MXFP8 tensor-core path is not available on RX 7800 XT (gfx1101)\n");
    std::exit(1);
}

void experts(const strata::prefill::fused::Batch& b, const strata::prefill::fused::NativeGeom& g, int n_expert,
             int64_t n, const void* scratch, const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    (void) g;
    (void) n_expert;
    (void) scratch;
    (void) xa;
    (void) src;
    (void) ha;
    (void) dm;
    (void) stream;
    if (b.e1 <= b.e0 || n <= 0) return;
    std::fprintf(stderr, "fp8_mxf_tc::experts: MXFP8 tensor-core path is not available on RX 7800 XT (gfx1101)\n");
    std::exit(1);
}

}  // namespace strata::prefill::fp8_mxf_tc
