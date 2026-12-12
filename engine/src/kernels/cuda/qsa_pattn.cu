// src/kernels/cuda/qsa_pattn.cu - RX 7800 XT (gfx1101, Wave32, 60 CUs) QSA prompt attention.
// Bit-identical to qsa_decode_attn_batch on int8 K/V (opt-in STRATA_PATTN_SM60=1).
#include "strata/kernels/qsa_pattn.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/core/geometry.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifndef STRATA_HIP_LDS_BARRIER
#define STRATA_HIP_LDS_BARRIER() __syncthreads()
#endif

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {

int pattn_mode() {
    const char* v = std::getenv("STRATA_PATTN_SM60");
    const int x = (v != nullptr && *v != '\0') ? std::atoi(v) : 0;
    if (x == 0) return 0;
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr, "strata pattn: STRATA_PATTN_SM60=%d: gfx1101 Wave32 QSA prompt attention "
                             "(bit-exact int8 K/V)\n", x);
    }
    return 1;
}

namespace {

constexpr int HD = 256;
constexpr int G = strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv;
static_assert(HD == strata::core::kCompiledGeometry.head_dim &&
              G == strata::core::kCompiledGeometry.n_head / strata::core::kCompiledGeometry.n_head_kv,
              "qsa_pattn is compiled for core/geometry.hpp");
constexpr bool kPattnSupportedG = (G == 8 || G == 12);
constexpr int CHUNK = 64;
constexpr int SP_STRIDE = CHUNK + 1;  // +1 pad eliminates 8/12-way LDS bank conflicts on sp[h][c1] writes
constexpr int THREADS = 256;
constexpr int WARPS = THREADS / 32;
constexpr int NSC = HD / KV_Q8_GROUP;   // scales per row (4)

__device__ __forceinline__ float safe_expf_fast(float diff) {
    return isfinite(diff) ? __expf(diff) : (diff > 0.0f ? FLT_MAX : 0.0f);
}

template <int O>
__device__ __forceinline__ float shfl_xor_f32(float v) {
    const int x = __float_as_int(v);
    if constexpr (O == 16) {
        return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xfedcba98u, false, false));
    } else {
        static_assert(O == 1 || O == 2 || O == 4 || O == 8, "invalid DPP row_xmask");
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | O, 0xf, 0xf, false));
    }
}

__device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_xor_f32<16>(v); v += shfl_xor_f32<8>(v);
    v += shfl_xor_f32<4>(v); v += shfl_xor_f32<2>(v);
    v += shfl_xor_f32<1>(v);
    return v;
}
__device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_xor_f32<16>(v)); v = fmaxf(v, shfl_xor_f32<8>(v));
    v = fmaxf(v, shfl_xor_f32<4>(v)); v = fmaxf(v, shfl_xor_f32<2>(v));
    v = fmaxf(v, shfl_xor_f32<1>(v));
    return v;
}

__device__ __forceinline__ long long cell_row(const QsaAttnPools& p, const int32_t* __restrict__ ids, int c0, int t,
                                              int n_here, int n_kv_heads, int kvh, int page_size) {
    long long r = -1;
    if (t < n_here) {
        const int cell = __ldg(ids + c0 + t);
        if (cell >= 0) {
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
    }
    return r;
}

__device__ __forceinline__ void stage_rows(const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
                                           const long long* srow, int n_here, int t, int8_t (*sk)[HD],
                                           float (*sks)[NSC]) {
    uint4 kv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int idx = t + THREADS * j, c = idx >> 4, part = idx & 15;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        kv[j] = __ldg(reinterpret_cast<const uint4*>(codes + rr * HD) + part);
    }
    float sc;
    {
        const int c = t >> 2, g = t & 3;
        const long long row = srow[c];
        const long long rr = (c < n_here && row >= 0) ? row : 0;
        sc = __half2float(__ushort_as_half(__ldg(scales + rr * NSC + g)));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) reinterpret_cast<uint4*>(&sk[0][0])[t + THREADS * j] = kv[j];
    sks[t >> 2][t & 3] = sc;
}

constexpr int PS_BLK = G * CHUNK + 2 * CHUNK + 2 * G;
constexpr int NCM = 33;

template <bool W32_BUTTERFLY = false>
__device__ __forceinline__ int px_head(int i, int lane) {
    if constexpr (W32_BUTTERFLY && G == 8) {
        return i ^ ((lane >> 1) & 7);
    }
    const int b3 = (lane >> 3) & 1, b2 = (lane >> 2) & 1;
    if constexpr (G == 8) {
        return i ^ (4 * b3 + 2 * b2 + ((lane >> 1) & 1));
    } else if constexpr (G == 12) {
        return 6 * ((i / 6) ^ b3) + ((i % 6 + 3 * b2) % 6);
    } else {
        return i;
    }
}

template <bool W32_BUTTERFLY = false>
__device__ __forceinline__ void load_q_perm(const float* __restrict__ qh, int lane, float4 (&qa)[G], float4 (&qb)[G]) {
#pragma unroll
    for (int i = 0; i < G; ++i) {
        const float4* p4 = reinterpret_cast<const float4*>(qh + (size_t) px_head<W32_BUTTERFLY>(i, lane) * HD + lane * 8);
        qa[i] = __ldg(p4);
        qb[i] = __ldg(p4 + 1);
    }
}

__device__ __forceinline__ void dequant8(const int8_t* krow, float sc, int lane, float (&k8)[8]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(krow + lane * 8);
    const int8_t* cb = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int e = 0; e < 8; ++e) k8[e] = (float) cb[e] * sc;
}

__device__ __forceinline__ float dot8(const float (&k8)[8], const float4& qa, const float4& qb) {
    return k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w + k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z +
           k8[7] * qb.w;
}

template <int UNR = 1, bool W32_BUTTERFLY = false>
__device__ __forceinline__ void score_chunk_x(const float4 (&qa)[G], const float4 (&qb)[G], const int8_t (*sk)[HD],
                                              const float (*sks)[NSC], const long long* srow, float (*sp)[SP_STRIDE],
                                              int n_here, float scale, int warp, int lane) {
    const bool h16 = (lane & 16) != 0, even = (lane & 1) == 0;
#pragma unroll UNR
    for (int i = 0; i < CHUNK / WARPS; i += 2) {
        const int ca = warp + WARPS * i, cb = warp + WARPS * (i + 1);
        const bool va = ca < n_here && srow[ca] >= 0, vb = cb < n_here && srow[cb] >= 0;
        if (!va && !vb) {
            if (lane < G) { sp[lane][ca] = -FLT_MAX; sp[lane][cb] = -FLT_MAX; }
            continue;
        }
        const int c1 = h16 ? cb : ca, c2 = h16 ? ca : cb;
        float r[G];
        {
            float k8[8];
            dequant8(sk[c2], sks[c2][lane >> 3], lane, k8);
            float p2[G];
#pragma unroll
            for (int s = 0; s < G; ++s) p2[s] = dot8(k8, qa[s], qb[s]);
            dequant8(sk[c1], sks[c1][lane >> 3], lane, k8);
#pragma unroll
            for (int s = 0; s < G; ++s) r[s] = dot8(k8, qa[s], qb[s]) + shfl_xor_f32<16>(p2[s]);
        }
        const bool vmine = h16 ? vb : va;
        if constexpr (G == 8) {
            float r4[4], r2[2];
#pragma unroll
            for (int s = 0; s < 4; ++s) r4[s] = r[s] + shfl_xor_f32<8>(r[s + 4]);
#pragma unroll
            for (int s = 0; s < 2; ++s) r2[s] = r4[s] + shfl_xor_f32<4>(r4[s + 2]);
            const float x = r2[0] + shfl_xor_f32<2>(r2[1]);
            const float score = x + shfl_xor_f32<1>(x);
            if constexpr (W32_BUTTERFLY) {
                if (even && vmine) sp[px_head<true>(0, lane)][c1] = score * scale;
            } else {
                if (even && vmine) sp[((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1)][c1] = score * scale;
            }
        } else if constexpr (G == 12) {
            const bool h2 = (lane & 2) != 0;
            const int hb = W32_BUTTERFLY ? px_head<true>(0, lane) : (6 * ((lane >> 3) & 1) + 3 * ((lane >> 2) & 1));
            const int h0 = hb + (h2 ? 2 : 0), h1 = hb + 1;
            float r6[6];
#pragma unroll
            for (int s = 0; s < 6; ++s) r6[s] = r[s] + shfl_xor_f32<8>(r[s + 6]);
            float r3[3];
#pragma unroll
            for (int s = 0; s < 3; ++s) r3[s] = r6[s] + shfl_xor_f32<4>(r6[s + 3]);
            const float x0 = (h2 ? r3[2] : r3[0]) + shfl_xor_f32<2>(h2 ? r3[0] : r3[2]);
            const float x1 = r3[1] + shfl_xor_f32<2>(r3[1]);
            const float o0 = x0 + shfl_xor_f32<1>(x0);
            const float o1 = x1 + shfl_xor_f32<1>(x1);
            if (even && vmine) {
                sp[h0][c1] = o0 * scale;
                if (!h2) sp[h1][c1] = o1 * scale;
            }
        }
        if (lane < G) {
            if (!va) sp[lane][ca] = -FLT_MAX;
            if (!vb) sp[lane][cb] = -FLT_MAX;
        }
    }
}

template <int UNR, bool W32_BUTTERFLY = false>
__global__ void __launch_bounds__(THREADS, 2) ps_score_x_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                const int32_t* __restrict__ ids,
                                                                const int32_t* __restrict__ step, int n_kv_heads,
                                                                int page_size, float scale, float* __restrict__ blocks,
                                                                int n_chunks, int cap) {
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    float* const blk = blocks + (((size_t) blockIdx.z * n_kv_heads + kvh) * n_chunks + chunk) * PS_BLK;
    __shared__ __align__(16) int8_t sk[CHUNK][HD];
    __shared__ __align__(16) float sks[CHUNK][NSC];
    __shared__ float sp[G][SP_STRIDE];
    __shared__ long long srow[CHUNK];
    const int n_ids = __ldg(step + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) { blk[G * CHUNK + 2 * CHUNK + t] = -FLT_MAX; blk[G * CHUNK + 2 * CHUNK + G + t] = 0.0f; }
        return;
    }
    if (t < CHUNK) {
        const long long r = cell_row(p, ids, c0, t, n_here, n_kv_heads, kvh, page_size);
        srow[t] = r;
        reinterpret_cast<long long*>(blk + G * CHUNK)[t] = r;
    }
    float4 qa[G], qb[G];
    load_q_perm<W32_BUTTERFLY>(q + (size_t) (kvh * G) * HD, lane, qa, qb);
    STRATA_HIP_LDS_BARRIER();
    stage_rows(p.k_q, p.k_scale, srow, n_here, t, sk, sks);
    STRATA_HIP_LDS_BARRIER();
    score_chunk_x<UNR, W32_BUTTERFLY>(qa, qb, sk, sks, srow, sp, n_here, scale, warp, lane);
    STRATA_HIP_LDS_BARRIER();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? safe_expf_fast(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? safe_expf_fast(b - m) : 0.0f;
        blk[h * CHUNK + lane] = ea;
        blk[h * CHUNK + lane + 32] = eb;
        const float l = warp_sum_x(ea + eb);
        if (lane == 0) {
            blk[G * CHUNK + 2 * CHUNK + h] = isfinite(m) ? m : -FLT_MAX;
            blk[G * CHUNK + 2 * CHUNK + G + h] = isfinite(l) ? l : 0.0f;
        }
    }
}

template <bool W32_BUTTERFLY = false>
__global__ void __launch_bounds__(64, 4) ps_value_d4_kernel(QsaAttnPools p, const int32_t* __restrict__ steps,
                                                            const float* __restrict__ blocks, int n_kv_heads, int n_chunks,
                                                            float* __restrict__ attn) {
    constexpr int NT = 64;
    static_assert(G % 4 == 0 && (G * CHUNK) % NT == 0, "aligned float4 weight rows and whole transpose passes");
    static_assert(PS_BLK % 2 == 0 && (G * CHUNK) % 2 == 0, "aligned int64 row indices in every chunk");
    const int kvh = blockIdx.x, z = blockIdx.y;
    const int t = threadIdx.x;
    const float* const blk0 = blocks + ((size_t) z * n_kv_heads + kvh) * n_chunks * PS_BLK;
    __shared__ float sm_m[NCM][G], sm_w[NCM][G], sm_l[NCM][G];
    __shared__ float sL[G];
    __shared__ __align__(16) float spt[CHUNK][G];
    __shared__ long long srow[CHUNK];
    const int width = __ldg(steps + (size_t) z * kStepCount + kStepWidth);
    const int n_act = width > 0 ? min(n_chunks, (width - 1) / CHUNK + 1) : 0;
    for (int i = t; i < n_act * G; i += NT) {
        const int c = i / G, h = i % G;
        sm_m[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + h);
        sm_l[c][h] = __ldg(blk0 + (size_t) c * PS_BLK + G * CHUNK + 2 * CHUNK + G + h);
    }
    STRATA_HIP_LDS_BARRIER();
    if (t < G) {
        float M = -FLT_MAX;
        for (int c = 0; c < n_act; ++c) M = fmaxf(M, sm_m[c][t]);
        float L = 0.0f;
        for (int c = 0; c < n_act; ++c) {
            const float m = sm_m[c][t];
            const float w = safe_expf_fast(m - M);
            sm_w[c][t] = w;
            const float L_next = fmaf(sm_l[c][t], w, L);
            L = (m == -FLT_MAX || !isfinite(m)) ? L : L_next;
        }
        sL[t] = L;
    }
    STRATA_HIP_LDS_BARRIER();
    const int d0 = 4 * t, g = d0 / KV_Q8_GROUP;
    float acc[4][G];
#pragma unroll
    for (int h = 0; h < G; ++h)
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d][h] = 0.0f;
    for (int c = 0; c < n_act; ++c) {
        const float* blk = blk0 + (size_t) c * PS_BLK;
        const int n_here = min(CHUNK, width - c * CHUNK);
        if (c > 0) STRATA_HIP_LDS_BARRIER();
        const long long row = __ldg(reinterpret_cast<const long long*>(blk + G * CHUNK) + t);
        srow[t] = row;
#pragma unroll
        for (int j = 0; j < G * CHUNK / NT; ++j) {
            const int idx = t + NT * j, h = idx / CHUNK, cell = idx % CHUNK;
            spt[cell][h] = __ldg(blk + idx);
        }
        const bool masked = __syncthreads_or(t < n_here && row < 0) != 0;
        float a[4][G];
#pragma unroll
        for (int h = 0; h < G; ++h)
#pragma unroll
            for (int d = 0; d < 4; ++d) a[d][h] = 0.0f;
        const auto fold4 = [&](int cl, uint32_t codes, float sc) {
            const float v[4] = {
                (float) (int8_t) (codes & 0xFF) * sc,
                (float) (int8_t) ((codes >> 8) & 0xFF) * sc,
                (float) (int8_t) ((codes >> 16) & 0xFF) * sc,
                (float) (int8_t) (codes >> 24) * sc
            };
            const float4* w4 = reinterpret_cast<const float4*>(spt[cl]);
#pragma unroll
            for (int h = 0; h < G; h += 4) {
                const float4 w = w4[h >> 2];
#pragma unroll
                for (int d = 0; d < 4; ++d) {
                    a[d][h]     = fmaf(w.x, v[d], a[d][h]);
                    a[d][h + 1] = fmaf(w.y, v[d], a[d][h + 1]);
                    a[d][h + 2] = fmaf(w.z, v[d], a[d][h + 2]);
                    a[d][h + 3] = fmaf(w.w, v[d], a[d][h + 3]);
                }
            }
        };
        const auto vld = [&](int cl, uint32_t& codes, float& sc) {
            const long long r = srow[cl];
            const long long rr = r >= 0 ? r : 0;
            codes = __ldg(reinterpret_cast<const uint32_t*>(p.v_q + rr * HD + d0));
            sc = __half2float(__ushort_as_half(__ldg(p.v_scale + rr * NSC + g)));
        };
        if (!masked) {
            int cl = 0;
            for (; cl + 4 <= n_here; cl += 4) {
                uint32_t k0, k1, k2, k3;
                float s0, s1, s2, s3;
                vld(cl, k0, s0); vld(cl + 1, k1, s1); vld(cl + 2, k2, s2); vld(cl + 3, k3, s3);
                fold4(cl, k0, s0);
                fold4(cl + 1, k1, s1);
                fold4(cl + 2, k2, s2);
                fold4(cl + 3, k3, s3);
            }
            for (; cl < n_here; ++cl) {
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        } else {
            for (int cl = 0; cl < n_here; ++cl) {
                if (srow[cl] < 0) continue;
                uint32_t k0;
                float s0;
                vld(cl, k0, s0);
                fold4(cl, k0, s0);
            }
        }
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const bool live = !(sm_m[c][h] == -FLT_MAX);
            const float w = sm_w[c][h];
#pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float acc_next = fmaf(a[d][h], w, acc[d][h]);
                acc[d][h] = live ? acc_next : acc[d][h];
            }
        }
    }
    float* out = attn + ((size_t) z * n_kv_heads + kvh) * G * HD;
#pragma unroll
    for (int h = 0; h < G; ++h) {
        const float L = sL[h];
        const bool ok_l = (L > 0.0f && isfinite(L));
        *reinterpret_cast<float4*>(out + (size_t) h * HD + d0) =
            make_float4(ok_l ? acc[0][h] / L : 0.0f, ok_l ? acc[1][h] / L : 0.0f,
                        ok_l ? acc[2][h] / L : 0.0f, ok_l ? acc[3][h] / L : 0.0f);
    }
}

}  // namespace

bool qsa_pattn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                     const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                     void* stream) {
    return qsa_pattn_batch_any_arch(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, n_q, stream);
}

bool qsa_pattn_batch_any_arch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                              int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                              int64_t n_q, void* stream) {
    if constexpr (!kPattnSupportedG) return false;
    if (n_q <= 0) return true;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_q4 != nullptr ||
        pools.v_q4 != nullptr || !pools.k_scale || !pools.v_scale)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const float scale = 1.0f / sqrtf((float) HD);
    if (n_chunks > NCM) return false;
    const uint64_t per_q = (uint64_t) s.n_head_kv * (uint64_t) n_chunks * PS_BLK;
    const int64_t max_batch = (int64_t) (scratch_floats / per_q);
    if (max_batch < 1) return false;
    const int64_t n_batches = (n_q + max_batch - 1) / max_batch;
    const int64_t batch = (n_q + n_batches - 1) / n_batches;
    const char* w32_env = std::getenv("STRATA_QSA_PATTN_W32");
    const bool w32_butterfly = (w32_env != nullptr && w32_env[0] == '1' && w32_env[1] == '\0');
    for (int64_t t0 = 0; t0 < n_q; t0 += batch) {
        const int64_t nb = n_q - t0 < batch ? n_q - t0 : batch;
        const dim3 g1((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) nb);
        const dim3 g2((unsigned) s.n_head_kv, (unsigned) nb);
        const float* qb = q + (size_t) t0 * s.n_head * HD;
        const int32_t* ib = ids + (size_t) t0 * cap;
        const int32_t* sb = steps + (size_t) t0 * kStepCount;
        if (w32_butterfly) {
            ps_score_x_kernel<1, true><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                               scratch, n_chunks, (int) cap);
            ps_value_d4_kernel<true><<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                                        attn + (size_t) t0 * s.n_head * HD);
        } else {
            ps_score_x_kernel<1, false><<<g1, THREADS, 0, st>>>(qb, pools, ib, sb, (int) s.n_head_kv, (int) s.page_size, scale,
                                                                scratch, n_chunks, (int) cap);
            ps_value_d4_kernel<false><<<g2, 64, 0, st>>>(pools, sb, scratch, (int) s.n_head_kv, n_chunks,
                                                         attn + (size_t) t0 * s.n_head * HD);
        }
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr, "strata pattn: launch failed (%s); the usual attention runs instead\n", cudaGetErrorString(e));
        }
        return false;
    }
    return true;
}

}  // namespace strata::kernels
