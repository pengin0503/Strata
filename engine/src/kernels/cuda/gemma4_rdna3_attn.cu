// Opt-in RDNA3 (gfx1101, Wave32, 64 KiB LDS) Gemma 4 Global Attention (head_dim=512)
// Dual-Chunked QK+PV kernel with DPP + v_permlanex16_b32 reductions (zero ds_bpermute)
// and Compact 640-value K=V strided view support.
//
// Default OFF (STRATA_GEMMA4_RDNA3_FA=1 to enable; Delta-KLD = 0.0 when unset).

#include "strata/kernels/gemma4_rdna3_head512_fa.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define STRATA_G4_STREAM_T hipStream_t
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#define STRATA_G4_STREAM_T cudaStream_t
#endif

#if defined(__HIPCC__) || defined(__CUDACC__)

namespace strata {
namespace kernels {
namespace gemma4 {

namespace {

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__))
#define STRATA_G4_HAS_PERMLANEX16 1
#else
#define STRATA_G4_HAS_PERMLANEX16 0
#endif

template <int MASK>
__device__ __forceinline__ float g4_shfl_xor_w32(float v) {
#if STRATA_G4_HAS_PERMLANEX16
    const int x = __float_as_int(v);
    if constexpr (MASK == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    } else {
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | MASK, 0xF, 0xF, false));
    }
#else
    return __shfl_xor_sync(0xffffffffu, v, MASK);
#endif
}

__device__ __forceinline__ float g4_warp_sum_w32(float v) {
    v += g4_shfl_xor_w32<16>(v);
    v += g4_shfl_xor_w32<8>(v);
    v += g4_shfl_xor_w32<4>(v);
    v += g4_shfl_xor_w32<2>(v);
    v += g4_shfl_xor_w32<1>(v);
    return v;
}

__device__ __forceinline__ float g4_warp_max_w32(float v) {
    v = fmaxf(v, g4_shfl_xor_w32<16>(v));
    v = fmaxf(v, g4_shfl_xor_w32<8>(v));
    v = fmaxf(v, g4_shfl_xor_w32<4>(v));
    v = fmaxf(v, g4_shfl_xor_w32<2>(v));
    v = fmaxf(v, g4_shfl_xor_w32<1>(v));
    return v;
}

// Dual-chunked QK+PV decode attention kernel for Gemma 4 Global layers (head_dim=512).
// - 1 Wave32 (32 threads) per query head, TILE_N=32 KV tokens, KC=64 chunk width.
// - LDS footprint: 32 * (64 + 8) * 2 B = 4,608 B (<= 16 KiB -> max occupancy on gfx1101).
// - Supports both standard KV (stride=512, v_off=0) and Compact K=V 640-row (stride=640, v_off=128).
// - Always uses Gemma 4 attn_scale = 1.0f.
__global__ void __launch_bounds__(32, 8) gemma4_rdna3_decode_d512_kernel(
    const float* __restrict__ q,          // [n_head_q, 512]
    const __half* __restrict__ k_cache,   // [n_head_kv, seq_len, stride_k]
    const __half* __restrict__ v_cache,   // [n_head_kv, seq_len, stride_v]
    float* __restrict__ out,              // [n_head_q, 512]
    int n_head_q,
    int n_head_kv,
    int seq_len,
    int stride_k,
    int stride_v) {
    constexpr int D = 512;
    constexpr int TILE_N = 32;
    constexpr int KC = 64;
    constexpr int LDS_STRIDE = KC + 8;  // +8 FP16 bank-conflict padding

    const int hq = static_cast<int>(blockIdx.x);
    if (hq >= n_head_q) return;
    const int lane = static_cast<int>(threadIdx.x);  // 0..31
    const int gqa = n_head_q / n_head_kv;
    const int hkv = hq / gqa;

    const float* qh = q + static_cast<size_t>(hq) * D;
    const __half* kh = k_cache + static_cast<size_t>(hkv) * seq_len * stride_k;
    const __half* vh = v_cache + static_cast<size_t>(hkv) * seq_len * stride_v;

    // 4,608 B padded LDS tile shared sequentially between K chunks and V chunks
    __shared__ __half s_tile[TILE_N][LDS_STRIDE];
    __shared__ float s_scores[TILE_N];

    // 16 output dims per lane (32 * 16 = 512)
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int t0 = 0; t0 < seq_len; t0 += TILE_N) {
        const int t_cnt = (seq_len - t0) < TILE_N ? (seq_len - t0) : TILE_N;
        float score_lane = (lane < t_cnt) ? 0.0f : -1e30f;

        // Pass 1: 8 chunks of KC=64 for QK^T (attn_scale = 1.0f)
        for (int c = 0; c < D; c += KC) {
            // Stage [t_cnt x 64] K chunk into LDS (2 halfs per lane per row)
            for (int r = 0; r < t_cnt; ++r) {
                const __half* src = kh + static_cast<size_t>(t0 + r) * stride_k + c;
                s_tile[r][lane]      = src[lane];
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

        // Online softmax across 32-token tile via DPP + v_permlanex16_b32
        const float m_tile = g4_warp_max_w32(score_lane);
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (t0 == 0) ? 0.0f : __expf(m_run - m_new);
        const float p_lane = (lane < t_cnt) ? __expf(score_lane - m_new) : 0.0f;
        const float l_tile = g4_warp_sum_w32(p_lane);

        s_scores[lane] = p_lane;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] *= alpha;
        l_run = l_run * alpha + l_tile;
        m_run = m_new;

        // Pass 2: 8 chunks of KC=64 for P*V (2 dims per lane per chunk -> 16 dims total)
        for (int ci = 0; ci < 8; ++ci) {
            const int c = ci * KC;
            for (int r = 0; r < t_cnt; ++r) {
                const __half* src = vh + static_cast<size_t>(t0 + r) * stride_v + c;
                s_tile[r][lane]      = src[lane];
                s_tile[r][lane + 32] = src[lane + 32];
            }
            __syncthreads();

            float v0 = acc[ci * 2 + 0];
            float v1 = acc[ci * 2 + 1];
            for (int r = 0; r < t_cnt; ++r) {
                const float p = s_scores[r];
                v0 = fmaf(p, __half2float(s_tile[r][lane]),      v0);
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
    for (int ci = 0; ci < 8; ++ci) {
        oh[ci * KC + lane]      = acc[ci * 2 + 0] * inv_l;
        oh[ci * KC + lane + 32] = acc[ci * 2 + 1] * inv_l;
    }
}

}  // namespace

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
    auto st = reinterpret_cast<STRATA_G4_STREAM_T>(stream);
    gemma4_rdna3_decode_d512_kernel<<<static_cast<unsigned>(n_head_q), 32, 0, st>>>(
        q,
        reinterpret_cast<const __half*>(k_cache_f16),
        reinterpret_cast<const __half*>(v_cache_f16),
        out,
        n_head_q, n_head_kv, seq_len, stride_k, stride_v);
    return true;
}

}  // namespace gemma4
}  // namespace kernels
}  // namespace strata

#endif  // __HIPCC__ || __CUDACC__
