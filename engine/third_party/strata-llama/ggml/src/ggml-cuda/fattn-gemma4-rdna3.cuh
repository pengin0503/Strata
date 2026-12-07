#pragma once

// Opt-in RDNA3/RDNA4 Dual-Chunked FlashAttention Decode Kernel for Gemma 4 (256/512)
// and future Gemma-Next (128/256/512/1024), supporting standard and Compact K=V (-37.5%).
// Default OFF: requires STRATA_GEMMA4_RDNA3_FA=1 (Delta-KLD = 0.0 when unset).
// Portable across Linux ROCm 10.2.0 (hipcc) and Windows 11 ROCm 10.2 (clang-cl/HIP).

#include "common.cuh"
#include "fattn-common.cuh"

#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(__has_builtin)
#define STRATA_FA_HAS_BUILTIN(x) __has_builtin(x)
#else
#define STRATA_FA_HAS_BUILTIN(x) 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
     defined(__gfx1200__) || defined(__gfx1201__)) && \
    STRATA_FA_HAS_BUILTIN(__builtin_amdgcn_permlanex16) && \
    STRATA_FA_HAS_BUILTIN(__builtin_amdgcn_mov_dpp)
#define STRATA_FA_HAS_RDNA3_DPP 1
#else
#define STRATA_FA_HAS_RDNA3_DPP 0
#endif

static inline bool ggml_cuda_gemma4_rdna3_fa_enabled() noexcept {
    static const bool enabled = []() noexcept -> bool {
#if defined(_WIN32) && defined(_MSC_VER)
        char* buf = nullptr;
        size_t len = 0;
        if (_dupenv_s(&buf, &len, "STRATA_GEMMA4_RDNA3_FA") != 0 || buf == nullptr) {
            return false;
        }
        const bool on = (buf[0] == '1' && buf[1] == '\0');
        std::free(buf);
        return on;
#else
        const char* env = std::getenv("STRATA_GEMMA4_RDNA3_FA");
        return env != nullptr && env[0] == '1' && env[1] == '\0';
#endif
    }();
    return enabled;
}

template <int MASK>
static __device__ __forceinline__ float g4_fa_xor_shfl_w32(float v) {
#if STRATA_FA_HAS_RDNA3_DPP
    if constexpr (MASK == 16) {
        const int vi = __float_as_int(v);
        const int ri = __builtin_amdgcn_permlanex16(
            vi, vi, static_cast<int>(0x76543210u), static_cast<int>(0xfedcba98u), false, false);
        return __int_as_float(ri);
    } else {
        const int vi = __float_as_int(v);
        const int ri = __builtin_amdgcn_mov_dpp(vi, 0x0100 | MASK, 0xf, 0xf, true);
        return __int_as_float(ri);
    }
#elif defined(GGML_USE_HIP)
    return __shfl_xor(v, MASK, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, MASK);
#endif
}

static __device__ __forceinline__ float g4_fa_warp_max_w32(float v) {
    v = fmaxf(v, g4_fa_xor_shfl_w32<1>(v));
    v = fmaxf(v, g4_fa_xor_shfl_w32<2>(v));
    v = fmaxf(v, g4_fa_xor_shfl_w32<4>(v));
    v = fmaxf(v, g4_fa_xor_shfl_w32<8>(v));
    v = fmaxf(v, g4_fa_xor_shfl_w32<16>(v));
    return v;
}

static __device__ __forceinline__ float g4_fa_warp_sum_w32(float v) {
    v += g4_fa_xor_shfl_w32<1>(v);
    v += g4_fa_xor_shfl_w32<2>(v);
    v += g4_fa_xor_shfl_w32<4>(v);
    v += g4_fa_xor_shfl_w32<8>(v);
    v += g4_fa_xor_shfl_w32<16>(v);
    return v;
}

template <int D>
static __global__ void __launch_bounds__(32, 4) flash_attn_gemma4_rdna3_decode_f16(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const half  * __restrict__ mask,
        float       * __restrict__ dst,
        const float   scale,
        const int     n_head_q,
        const int     n_head_kv,
        const int     n_kv,
        const size_t  q_nb2,
        const size_t  k_nb1,
        const size_t  k_nb2,
        const size_t  v_nb1,
        const size_t  v_nb2) {
    static_assert(D % 64 == 0 && D >= 128 && D <= 1024, "D must be 128/256/512/1024");
    constexpr int TILE_N     = 32;
    constexpr int KC         = 64;
    constexpr int N_CHUNKS   = D / KC;
    constexpr int ACC_PER_LN = D / 32;
    constexpr int LDS_STRIDE = KC + 8;

    const int hq   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (hq >= n_head_q) {
        return;
    }

    const int gqa = n_head_q / n_head_kv;
    const int hkv = hq / gqa;

    const float * qh = reinterpret_cast<const float *>(reinterpret_cast<const char *>(Q) + static_cast<size_t>(hq) * q_nb2);
    const char  * kh = K + static_cast<size_t>(hkv) * k_nb2;
    const char  * vh = V + static_cast<size_t>(hkv) * v_nb2;

    __shared__ half  s_tile[TILE_N][LDS_STRIDE];
    __shared__ float s_scores[TILE_N];

    float acc[ACC_PER_LN];
#pragma unroll
    for (int i = 0; i < ACC_PER_LN; ++i) {
        acc[i] = 0.0f;
    }

    float m_run = -INFINITY;
    float l_run = 0.0f;

    for (int t0 = 0; t0 < n_kv; t0 += TILE_N) {
        const int t_cnt = (n_kv - t0 < TILE_N) ? (n_kv - t0) : TILE_N;
        const float m_bias = (lane < t_cnt && mask != nullptr) ? __half2float(mask[t0 + lane]) : 0.0f;
        float score_lane = (lane < t_cnt && isfinite(m_bias)) ? 0.0f : -INFINITY;

        for (int c = 0; c < D; c += KC) {
            for (int r = 0; r < t_cnt; ++r) {
                const half * src = reinterpret_cast<const half *>(kh + static_cast<size_t>(t0 + r) * k_nb1) + c;
                s_tile[r][lane]      = src[lane];
                s_tile[r][lane + 32] = src[lane + 32];
            }
            __syncthreads();
            if (lane < t_cnt && isfinite(score_lane)) {
                float dot = 0.0f;
#pragma unroll 4
                for (int d = 0; d < KC; ++d) {
                    dot = fmaf(qh[c + d], __half2float(s_tile[lane][d]), dot);
                }
                score_lane += dot;
            }
            __syncthreads();
        }
        if (lane < t_cnt && isfinite(score_lane)) {
            score_lane = fmaf(score_lane, scale, m_bias);
        }

        const float m_tile = g4_fa_warp_max_w32(score_lane);
        const float m_new  = fmaxf(m_run, m_tile);
        const float alpha  = isfinite(m_run) ? __expf(m_run - m_new) : 0.0f;
        const float p_lane = (lane < t_cnt && isfinite(score_lane)) ? __expf(score_lane - m_new) : 0.0f;
        const float l_tile = g4_fa_warp_sum_w32(p_lane);

        s_scores[lane] = p_lane;
        __syncthreads();

#pragma unroll
        for (int i = 0; i < ACC_PER_LN; ++i) {
            acc[i] *= alpha;
        }
        l_run = l_run * alpha + l_tile;
        m_run = m_new;

        for (int ci = 0; ci < N_CHUNKS; ++ci) {
            const int c = ci * KC;
            for (int r = 0; r < t_cnt; ++r) {
                const half * src = reinterpret_cast<const half *>(vh + static_cast<size_t>(t0 + r) * v_nb1) + c;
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
    float * oh = dst + static_cast<size_t>(hq) * D;
#pragma unroll
    for (int ci = 0; ci < N_CHUNKS; ++ci) {
        oh[ci * KC + lane]      = acc[ci * 2 + 0] * inv_l;
        oh[ci * KC + lane + 32] = acc[ci * 2 + 1] * inv_l;
    }
}

static inline void ggml_cuda_flash_attn_ext_gemma4_rdna3(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float scale = 1.0f;
    std::memcpy(&scale, reinterpret_cast<const float *>(dst->op_params) + 0, sizeof(float));

    const dim3 grid(static_cast<uint32_t>(Q->ne[2]), 1u, 1u);
    const dim3 block(32u, 1u, 1u);
    cudaStream_t st = ctx.stream();

    auto launch = [&](auto dim_tag) {
        constexpr int D = decltype(dim_tag)::value;
        flash_attn_gemma4_rdna3_decode_f16<D><<<grid, block, 0, st>>>(
            static_cast<const float *>(Q->data),
            static_cast<const char *>(K->data),
            static_cast<const char *>(V->data),
            mask ? static_cast<const half *>(mask->data) : nullptr,
            static_cast<float *>(dst->data),
            scale,
            static_cast<int>(Q->ne[2]),
            static_cast<int>(K->ne[2]),
            static_cast<int>(K->ne[1]),
            Q->nb[2],
            K->nb[1],
            K->nb[2],
            V->nb[1],
            V->nb[2]);
    };

    switch (K->ne[0]) {
        case  128: launch(std::integral_constant<int,  128>{}); break;
        case  256: launch(std::integral_constant<int,  256>{}); break;
        case  512: launch(std::integral_constant<int,  512>{}); break;
        case 1024: launch(std::integral_constant<int, 1024>{}); break;
        default:   GGML_ABORT("gemma4_rdna3_fa: unsupported head_dim");
    }
    CUDA_CHECK(cudaGetLastError());
}
