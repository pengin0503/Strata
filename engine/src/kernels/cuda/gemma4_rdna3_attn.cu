// Opt-in RDNA3 (gfx1101) Dual-Chunked FlashAttention Decode Kernel for Gemma 4 & Gemma-Next.
// Strictly gated by STRATA_GEMMA4_RDNA3_FA=1 (default OFF -> Delta-KLD = 0.0 when unset).
//
// Targets:
//   - AMD Radeon RX 7800 XT (gfx1101, Wave32, 64 KiB LDS/CU, 60 CUs)
//   - Ubuntu 24.04.5 LTS + ROCm 10.2.0 (hipcc) & Windows 11 + ROCm 10.2 (clang-cl/HIP)
//   - Global attention head_dim = 512 (KC=64, TILE_N=32, +8 FP16 LDS padding -> 4,608 B LDS)
//   - DPP row_xmask + v_permlanex16_b32 Wave32 reductions (zero ds_bpermute)

#include "strata/kernels/gemma4_rdna3_head512_fa.hpp"

#include <cmath>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_G4_STREAM_T hipStream_t
#define STRATA_G4_HALF     __half
#else
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define STRATA_G4_STREAM_T cudaStream_t
#define STRATA_G4_HALF     __half
#endif

#if defined(__has_builtin)
#define STRATA_G4_HAS_BUILTIN(x) __has_builtin(x)
#else
#define STRATA_G4_HAS_BUILTIN(x) 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    STRATA_G4_HAS_BUILTIN(__builtin_amdgcn_permlanex16) && \
    STRATA_G4_HAS_BUILTIN(__builtin_amdgcn_mov_dpp)
#define STRATA_G4_HAS_PERMLANEX16 1
#else
#define STRATA_G4_HAS_PERMLANEX16 0
#endif

namespace strata {
namespace kernels {
namespace gemma4 {

template <int MASK>
__device__ __forceinline__ float g4_xor_shfl_w32(float v) {
#if STRATA_G4_HAS_PERMLANEX16
    if constexpr (MASK == 16) {
        int vi = __float_as_int(v);
        int ri = __builtin_amdgcn_permlanex16(
            vi, vi, static_cast<int>(0x76543210u), static_cast<int>(0xfedcba98u), false, false);
        return __int_as_float(ri);
    } else {
        int vi = __float_as_int(v);
        int ri = __builtin_amdgcn_mov_dpp(vi, 0x0100 | MASK, 0xf, 0xf, true);
        return __int_as_float(ri);
    }
#elif defined(__HIPCC__)
    return __shfl_xor(v, MASK, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, MASK);
#endif
}

__device__ __forceinline__ float g4_warp_max_w32(float v) {
    v = fmaxf(v, g4_xor_shfl_w32<1>(v));
    v = fmaxf(v, g4_xor_shfl_w32<2>(v));
    v = fmaxf(v, g4_xor_shfl_w32<4>(v));
    v = fmaxf(v, g4_xor_shfl_w32<8>(v));
    v = fmaxf(v, g4_xor_shfl_w32<16>(v));
    return v;
}

__device__ __forceinline__ float g4_warp_sum_w32(float v) {
    v += g4_xor_shfl_w32<1>(v);
    v += g4_xor_shfl_w32<2>(v);
    v += g4_xor_shfl_w32<4>(v);
    v += g4_xor_shfl_w32<8>(v);
    v += g4_xor_shfl_w32<16>(v);
    return v;
}

__global__ void __launch_bounds__(32, 4) gemma4_rdna3_decode_d512_kernel(
    const float* __restrict__ q,
    const STRATA_G4_HALF* __restrict__ k_cache,
    const STRATA_G4_HALF* __restrict__ v_cache,
    float* __restrict__ out,
    int n_head_q,
    int n_head_kv,
    int seq_len,
    int stride_k,
    int stride_v) {
    constexpr int D = 512;
    constexpr int TILE_N = 32;
    constexpr int KC = 64;
    constexpr int LDS_STRIDE = KC + 8;

    const int hq = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (hq >= n_head_q) {
        return;
    }

    const int gqa = n_head_q / n_head_kv;
    const int hkv = hq / gqa;
    const float* qh = q + static_cast<size_t>(hq) * D;
    const STRATA_G4_HALF* kh = k_cache + static_cast<size_t>(hkv) * seq_len * stride_k;
    const STRATA_G4_HALF* vh = v_cache + static_cast<size_t>(hkv) * seq_len * stride_v;

    __shared__ STRATA_G4_HALF s_tile[TILE_N][LDS_STRIDE];
    __shared__ float s_scores[TILE_N];

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        acc[i] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += TILE_N) {
        const int t_cnt = (seq_len - t0 < TILE_N) ? (seq_len - t0) : TILE_N;

        float score_lane = (lane < t_cnt) ? 0.0f : -INFINITY;
        for (int c = 0; c < D; c += KC) {
            for (int r = 0; r < t_cnt; ++r) {
                const STRATA_G4_HALF* src = kh + static_cast<size_t>(t0 + r) * stride_k + c;
                s_tile[r][lane] = src[lane];
                s_tile[r][lane + 32] = src[lane + 32];
            }
            __syncthreads();

            if (lane < t_cnt) {
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < KC; ++d) {
                    dot = fmaf(qh[c + d], __half2float(s_tile[lane][d]), dot);
                }
                score_lane += dot;
            }
            __syncthreads();
        }

        const float m_tile = g4_warp_max_w32(score_lane);
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = isfinite(m_run) ? __expf(m_run - m_new) : 0.0f;
        const float p_lane = (lane < t_cnt) ? __expf(score_lane - m_new) : 0.0f;
        const float l_tile = g4_warp_sum_w32(p_lane);

        s_scores[lane] = p_lane;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i] *= alpha;
        }
        l_run = l_run * alpha + l_tile;
        m_run = m_new;

        for (int ci = 0; ci < (D / KC); ++ci) {
            const int c = ci * KC;
            for (int r = 0; r < t_cnt; ++r) {
                const STRATA_G4_HALF* src = vh + static_cast<size_t>(t0 + r) * stride_v + c;
                s_tile[r][lane] = src[lane];
                s_tile[r][lane + 32] = src[lane + 32];
            }
            __syncthreads();

            float v0 = acc[ci * 2 + 0];
            float v1 = acc[ci * 2 + 1];
            for (int r = 0; r < t_cnt; ++r) {
                const float p = s_scores[r];
                v0 = fmaf(p, __half2float(s_tile[r][lane]), v0);
                v1 = fmaf(p, __half2float(s_tile[r][lane + 32]), v1);
            }
            acc[ci * 2 + 0] = v0;
            acc[ci * 2 + 1] = v1;
            __syncthreads();
        }
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    float* oh = out + static_cast<size_t>(hq) * D;
#pragma unroll
    for (int ci = 0; ci < (D / KC); ++ci) {
        oh[ci * KC + lane] = acc[ci * 2 + 0] * inv_l;
        oh[ci * KC + lane + 32] = acc[ci * 2 + 1] * inv_l;
    }
}

bool launch_gemma4_rdna3_decode_d512(
    const float* q,
    const void* k_cache_f16,
    const void* v_cache_f16,
    float* out,
    int n_head_q,
    int n_head_kv,
    int seq_len,
    int stride_k,
    int stride_v,
    void* stream) {
    if (!is_gemma4_rdna3_fa_enabled() || n_head_q <= 0 || n_head_kv <= 0 || seq_len <= 0) {
        return false;
    }
    const dim3 grid(static_cast<unsigned int>(n_head_q), 1u, 1u);
    const dim3 block(32u, 1u, 1u);
    auto st = static_cast<STRATA_G4_STREAM_T>(stream);
    gemma4_rdna3_decode_d512_kernel<<<grid, block, 0, st>>>(
        q,
        static_cast<const STRATA_G4_HALF*>(k_cache_f16),
        static_cast<const STRATA_G4_HALF*>(v_cache_f16),
        out,
        n_head_q,
        n_head_kv,
        seq_len,
        stride_k,
        stride_v);
    return true;
}

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#else

namespace strata {
namespace kernels {
namespace gemma4 {

bool launch_gemma4_rdna3_decode_d512(
    const float*,
    const void*,
    const void*,
    float*,
    int,
    int,
    int,
    int,
    int,
    void*) {
    return false;
}

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif
