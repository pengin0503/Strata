// src/prefill/kernels.cu - see include/strata/prefill/kernels.hpp.
// RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) exclusive.
#include "strata/prefill/kernels.hpp"
#include "strata/kernels/mrope.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/router_top10.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/device_error_exit.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "strata/core/geometry.hpp"

namespace strata::prefill {
namespace {

constexpr int kGfx1101WaveSize = 32;
constexpr int kGfx1101CuCount = 60;
static_assert(kGfx1101WaveSize == 32, "RX 7800 XT (gfx1101) Wave32 exclusive");

#include "kernels_common.cuh"
#include "kernels_gr.cuh"
#include "kernels_gdn_base.cuh"
#include "kernels_gdn_hip_quad.cuh"
#include "kernels_gdn_hip_wmma.cuh"
#include "kernels_moe_qsa.cuh"
}  // namespace

void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const strata::kernels::KvHostPools* host, const strata::kernels::KvHostPools* stage) {
    if (T <= 0) return;
    kv_append_kernel<<<dim3((unsigned) T, 2, 8), 64, 0, (hipStream_t) stream>>>(
        K, V, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale,
        host ? *host : strata::kernels::KvHostPools{}, stage ? *stage : strata::kernels::KvHostPools{});
    check("kv_append");
}

void set_act_f16(bool on) {
    const int v = on ? 1 : 0;
    if (hipMemcpyToSymbol(HIP_SYMBOL(g_act_f16), &v, sizeof v) != hipSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 activation image failed: %s\n", hipGetErrorString(hipGetLastError()));
        std::exit(1);
    }
}

void set_f16_range(bool on) {
    const int v = on ? 1 : 0;
    if (hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_on), &v, sizeof v) != hipSuccess) {
        std::fprintf(stderr, "prefill: setting the FP16 range check failed: %s\n", hipGetErrorString(hipGetLastError()));
        std::exit(1);
    }
}

bool f16_range_read(float& max_abs, unsigned long long& over, bool reset) {
    unsigned bits = 0;
    unsigned long long o = 0;
    if (hipMemcpyFromSymbol(&bits, HIP_SYMBOL(g_f16_range_max), sizeof bits) != hipSuccess ||
        hipMemcpyFromSymbol(&o, HIP_SYMBOL(g_f16_range_over), sizeof o) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    union { unsigned u; float f; } c;
    c.u = bits;
    max_abs = c.f;
    over = o;
    if (reset) {
        const unsigned z = 0;
        const unsigned long long zz = 0;
        /* both writes must run even when the first fails, else the untouched symbol keeps a stale
           cumulative count and the next read reports it after a reset was requested */
        const hipError_t e_max = hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_max), &z, sizeof z);
        const hipError_t e_over = hipMemcpyToSymbol(HIP_SYMBOL(g_f16_range_over), &zz, sizeof zz);
        if (e_max != hipSuccess || e_over != hipSuccess) {
            (void) hipGetLastError();
            return false;
        }
    }
    return true;
}

void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (hipStream_t) stream>>>(x, y, n);
    check("to_f16");
}

void round_f16(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    round_f16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (hipStream_t) stream>>>(x, y, n);
    check("round_f16");
}

void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    if (n <= 0) return;
    to_bf16_kernel<<<(unsigned) ((n + 255) / 256 < 4096 ? (n + 255) / 256 : 4096), 256, 0, (hipStream_t) stream>>>(x, y, ylo, n);
    check("to_bf16");
}

void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo, bool f16img) {
    gr_norm_kernel<<<(unsigned) (T * HC), 256, 0, (hipStream_t) stream>>>(R, w_norm, eps, xn, xn16, xn16_lo, f16img ? 1 : 0);
    check("gr_norm");
}

void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    gr_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (hipStream_t) stream>>>(R, w_norm, eps, rs, xn16, xn16_lo,
                                                                             ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_norm_rs");
}

void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_r_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(R, rs, w_norm, gated, mixed, mixed16, T,
                                                                         mixed_h, mixed16_lo);
    check("gr_mix_r");
}

bool gr_upmix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
              float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    static strata::core::PerDeviceFlag<> gfx11_dev;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const bool gfx11 = gfx11_dev.get(dev, [](int d) {
        hipDeviceProp_t p{};
        return hipGetDeviceProperties(&p, d) == hipSuccess && strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName);
    });
    if (!gfx11 || T <= 0) return false;
    if (rdna3_wmma_swizzle_enabled()) {
        gr_upmix_kernel<true><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (hipStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    } else {
        gr_upmix_kernel<false><<<dim3(N / UM_D, (unsigned) ((T + UM_T - 1) / UM_T)), 512, 0, (hipStream_t) stream>>>(
            lo16, w_up, R, rs, w_norm, mixed, mixed16, mixed_h, T);
    }
    check("gr_upmix");
    return true;
}

void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    gr_write_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (hipStream_t) stream>>>(R, bo, inj, inj_ld, w_norm_next, eps,
                                                                                    rs, xn16, xn16_lo,
                                                                                    ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_write_norm_rs");
}

void gr_write_cvec_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* v_l,
                           const float* s_l, const int* on, int mode, const float* w_norm_next, float eps, float* rs,
                           uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo, int64_t ldx, bool f16img) {
    gr_write_cvec_norm_rs_kernel<<<(unsigned) (T * HC), 256, 0, (hipStream_t) stream>>>(
        R, bo, inj, inj_ld, v_l, s_l, on, mode, w_norm_next, eps, rs, xn16, xn16_lo, ldx > 0 ? ldx : D, f16img ? 1 : 0);
    check("gr_write_cvec_norm_rs");
}

void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    gr_silu_kernel<<<blocks_for(T * LR), 256, 0, (hipStream_t) stream>>>(lo, lo16, lo16_lo, T * LR);
    check("gr_silu");
}

void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    gr_mix_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(xn, gated, mixed, mixed16, T, mixed_h, mixed16_lo);
    check("gr_mix");
}

void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    gr_write_kernel<<<blocks_for(T * D), 256, 0, (hipStream_t) stream>>>(R, bo, inj, inj_ld, T);
    check("gr_write");
}

void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    gr_broadcast_kernel<<<blocks_for(T * D), 256, 0, (hipStream_t) stream>>>(e, R, T);
    check("gr_broadcast");
}

void gdn_gates(const float* ab, const float* dt, const float* ssm_a, float* gate, float* beta, int64_t T, void* stream) {
    gdn_gates_kernel<<<blocks_for(T * HV), 256, 0, (hipStream_t) stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}

void gdn_conv(float* history, const float* qkv, const float* conv_w, float* h, int64_t T, float eps, void* stream) {
    static const bool serial = std::getenv("STRATA_GDN_CONV_SERIAL") != nullptr;   // the old walk (A/B)
    const hipStream_t hs = (hipStream_t) stream;
    if (serial || T <= CONV_TILE) {
        gdn_conv_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, conv_w, h, T);
    } else {
        static const int fused_mode = [] { const char* v = std::getenv("STRATA_GDN_CONVL2"); return v ? std::atoi(v) : 0; }();
        const bool fused = fused_mode != 0;
        if (fused_mode >= 2) {
            gdn_conv_w_kernel<<<dim3(C / 128, (unsigned) ((T + 4 * CONVW_TOK - 1) / (4 * CONVW_TOK))), 128, 0, hs>>>(
                history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        if (fused) {
            gdn_conv_l2_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, hs>>>(
                history, qkv, conv_w, h, T, eps);
            gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
            check("gdn_conv");
            return;
        }
        gdn_conv_tiled_kernel<<<dim3(C / 128, (unsigned) ((T + CONV_TILE - 1) / CONV_TILE)), 128, 0, hs>>>(
            history, qkv, conv_w, h, T);
        gdn_conv_hist_kernel<<<C / 128, 128, 0, hs>>>(history, qkv, T);
    }
    gdn_l2_kernel<<<dim3(2 * HK, (unsigned) T), S, 0, hs>>>(h, eps);
    check("gdn_conv");
}

// GDN recurrence dispatch (gfx1101 HIP exclusive). Preserves GDN Linear-Only / state-only guard (`with_out`).
static void gdn_recurrence_impl(int variant, float* state, const float* h, const float* gate, const float* beta,
                                const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                                void* stream, int64_t ld16, bool with_out) {
    if (ld16 <= 0) ld16 = (int64_t) HV * S;
    const hipStream_t hs = (hipStream_t) stream;
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;   // the one-block-per-head kernel (A/B)

    if (variant == 0 || variant == 1) {
        // STRATA_GDN_CHUNKED=1 (opt-in, FP16) or STRATA_GDN_MMA=1 / STRATA_GDN_MMA_DEFAULT=1 (opt-in, BF16->FP32):
        // the chunked recurrence on gfx11 matrix cores (requires `with_out` because the scan fuses output norm).
        static const bool chunked = gdn_chunked_env() != 0;
        static const bool mma_bf16 = gdn_mma_bf16_on();
        if ((chunked || mma_bf16) && !serial && with_out &&
            gdn_rec_wmma(state, h, gate, beta, z, gamma, eps, y, y16, T, hs, ld16)) {
            check(mma_bf16 ? "gdn_recurrence (chunked, BF16 WMMA)" : "gdn_recurrence (chunked, WMMA)");
            return;
        }
    }
    if (variant == 3) {   // diagnostics: quad recurrence + old norm kernel
        if (T > 0) {
            gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
        }
        return;
    }
    if (variant == 4 || variant == 5) {   // diagnostics: quad PP / two-column kernels + norm
        if (T > 0) {
            if (variant == 5)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad pp)");
        return;
    }
    if (variant == 1) {
        if (T > 0) {
            static const int pp = [] { const char* v = std::getenv("STRATA_GDN_PP"); return v ? std::atoi(v) : 0; }();
            if (pp == 2)
                gdn_rec_quad2c_kernel<<<HV * (S / C2CB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else if (pp)
                gdn_rec_quad_pp_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            else
                gdn_rec_quad_kernel<<<HV * (S / QCB), QTH, 0, hs>>>(state, h, gate, beta, y, T);
            static const bool noy = [] { const char* v = std::getenv("STRATA_GDN_NOY"); return v && std::atoi(v) != 0; }();
            if (with_out && noy)
                gdn_out_norm_loop_kernel<false><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
            else if (with_out)
                gdn_out_norm_loop_kernel<true><<<(unsigned) std::min<int64_t>(T * HV, 4096), S, 0, hs>>>(
                    z, gamma, eps, y, y16, T * HV, ld16);
        }
        check("gdn_recurrence (quad)");
        return;
    }

    if ((serial && with_out) || T <= 0 || variant == 2) {
        gdn_rec_kernel<<<HV, dim3(S, RG), 0, hs>>>(state, h, gate, beta, z, gamma, eps, y, y16, T, ld16);
    } else {
        static const bool pipe = [] { const char* v = std::getenv("STRATA_GDN_PIPELINE"); return v == nullptr || std::atoi(v) != 0; }();
        if (pipe)
            gdn_rec_cols_pipe_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(state, h, gate, beta, y, T);
        else
            gdn_rec_cols_kernel<<<HV * NCB, dim3(CB, RG), 0, hs>>>(state, h, gate, beta, y, T);
        if (with_out)
            gdn_out_norm_kernel<<<dim3((unsigned) T, HV), S, 0, hs>>>(z, gamma, eps, y, y16, ld16);
    }
    check("gdn_recurrence");
}

void gdn_recurrence_variant(int variant, float* state, const float* h, const float* gate, const float* beta,
                            const float* z, const float* gamma, float eps, float* y, uint16_t* y16, int64_t T,
                            void* stream, int64_t ld16) {
    gdn_recurrence_impl(variant, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, /*with_out=*/true);
}

void gdn_recurrence(float* state, const float* h, const float* gate, const float* beta, const float* z,
                    const float* gamma, float eps, float* y, uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, z, gamma, eps, y, y16, T, stream, ld16, true);
}

bool gdn_conv_recurrence_fused(float* history, const float* qkv, const float* conv_w, float* hbuf, float* state, const float* gate,
                               const float* beta, const float* z, const float* gamma, float eps, float l2eps, float* y,
                               uint16_t* y16, int64_t T, void* stream, int64_t ld16) {
    return gdn_fused_impl(history, qkv, conv_w, hbuf, state, gate, beta, z, gamma, eps, l2eps, y, y16, T, stream, ld16);
}

void gdn_recurrence_state_only(float* state, const float* h, const float* gate, const float* beta, float* y,
                               int64_t T, void* stream) {
    static const bool head = [] { const char* v = std::getenv("STRATA_GDN_HEAD"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool serial = std::getenv("STRATA_GDN_REC_HEADS") != nullptr;
    gdn_recurrence_impl(head && !serial ? 1 : 0, state, h, gate, beta, nullptr, nullptr, 0.0f, y, nullptr, T,
                        stream, 0, /*with_out=*/false);
}

void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, void* stream) {
    if (n_expert == 512)
        route_kernel<16><<<(unsigned) ((T + 7) / 8), 256, 0, (hipStream_t) stream>>>(logits, ids, weights, T);
    else if (n_expert == 256)
        route_kernel<8><<<(unsigned) ((T + 7) / 8), 256, 0, (hipStream_t) stream>>>(logits, ids, weights, T);
    else
        strata::kernels::router_top10(logits, (int) T, (int) n_expert, KU, ids, weights, stream);
    check("route");
}

void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<false><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (hipStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant");
}

void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    blob_dequant_kernel<true><<<blocks_for((int64_t) BLOB_GU_ROWS * BLOB_ROW_GU + (int64_t) N * BLOB_ROW_D), 256, 0, (hipStream_t) stream>>>(blob, gu16, down16);
    check("blob_dequant_f16");
}

__global__ void __launch_bounds__(32, 8) fewrows_record_kernel(uint8_t* rec, unsigned long long blob, int ne, int o0) {
    const int i = threadIdx.x;
    int32_t* r = reinterpret_cast<int32_t*>(rec + 8);
    if (i == 0) {
        *reinterpret_cast<unsigned long long*>(rec) = blob;
        r[0] = 0;
        r[1] = ne;
        r[2] = 1;
        r[3] = 0;
    }
    if (i < ne) r[4 + i] = o0 + i;
}

void fewrows_record(void* rec, const void* blob, int ne, int o0, void* stream) {
    fewrows_record_kernel<<<1, 32, 0, (hipStream_t) stream>>>((uint8_t*) rec, (unsigned long long) (uintptr_t) blob, ne, o0);
    check("fewrows_record");
}

void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    if (n <= 0) return;
    swiglu_il_kernel<<<blocks_for(n * FFC), 256, 0, (hipStream_t) stream>>>(gu, h16, n);
    check("swiglu_interleaved");
}

void swiglu_split_f16(const float* gu, uint16_t* h16, int64_t rows, int n_ff, bool interleaved, void* stream) {
    if (rows <= 0) return;
    swiglu_split_f16_kernel<<<blocks_for(rows * n_ff), 256, 0, (hipStream_t) stream>>>(gu, h16, rows, n_ff, interleaved);
    check("swiglu_split_f16");
}

void swiglu_pair(const float* g, const float* u, uint16_t* h16, int64_t n, void* stream) {
    swiglu_pair_kernel<<<blocks_for(n * FFC), 256, 0, (hipStream_t) stream>>>(g, u, h16, n);
    check("swiglu_pair");
}

namespace {
__global__ void __launch_bounds__(256, 4) copy_i32_kernel(int32_t* __restrict__ dst, const int32_t* __restrict__ src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
__global__ void __launch_bounds__(256, 4) copy_f4_kernel(float4* __restrict__ dst, const float4* __restrict__ src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}
}  // namespace

void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t n4 = n / 4, b = std::min<int64_t>((n4 + 255) / 256, 4096);
    if (n4 > 0) copy_f4_kernel<<<(unsigned) b, 256, 0, (hipStream_t) stream>>>((float4*) dst, (const float4*) src, n4);
    if (n % 4) copy_i32((int32_t*) dst + n4 * 4, (const int32_t*) src + n4 * 4, n % 4, stream);
    check("copy_f32_wide");
}

void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const int64_t b = (n + 255) / 256;
    copy_i32_kernel<<<(unsigned) (b < 256 ? b : 256), 256, 0, (hipStream_t) stream>>>(dst, src, n);
    check("copy_i32");
}

void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    gather_rows16_kernel<<<blocks_for(n * (width / 8)), 256, 0, (hipStream_t) stream>>>(x16, src, dst16, n, width);
    check("gather_rows16");
}

namespace {
__global__ void __launch_bounds__(256, 4) moe_combine_peer_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                        const float* __restrict__ w, const float* __restrict__ shared,
                                        const float* __restrict__ sg, const float* __restrict__ peer, int64_t rows_local,
                                        float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) s = fmaf(w[t * KU + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + peer[i]) + shared[i] * sigm(sg[t]);
}

__global__ void __launch_bounds__(256, 4) peer_scatter_add_kernel(float* __restrict__ sum, const float* __restrict__ rows,
                                        const float* __restrict__ wk, const int32_t* __restrict__ pair, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * N) return;
    const int64_t r = i / N, d = i % N;
    const int32_t p = pair[r];
    float* o = sum + (int64_t) (p / KU) * N + d;
    *o = fmaf(wk[p], rows[i], *o);
}

__global__ void __launch_bounds__(256, 4) moe_combine_peer16_kernel(const float* __restrict__ Dm, const int32_t* __restrict__ slot,
                                          const float* __restrict__ w, const float* __restrict__ shared,
                                          const float* __restrict__ sg, const uint16_t* __restrict__ peer16,
                                          int64_t rows_local, float* __restrict__ bo, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * N) return;
    const int64_t t = i / N, d = i % N;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KU; ++k) {
        const int32_t r = slot[t * KU + k];
        if (r < rows_local) s = fmaf(w[t * KU + k], Dm[(int64_t) r * N + d], s);
    }
    bo[i] = (s + __half2float(__ushort_as_half(peer16[i]))) + shared[i] * sigm(sg[t]);
}

__global__ void __launch_bounds__(256, 4) peer_gather_add_kernel(float* __restrict__ sum, const float* __restrict__ rows, int64_t r0,
                                       const float* __restrict__ wk, const int32_t* __restrict__ pair,
                                       const int32_t* __restrict__ tok, const int32_t* __restrict__ start,
                                       const int32_t* __restrict__ list) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= N) return;
    const int b = blockIdx.y;
    float* o = sum + (int64_t) tok[b] * N + d;
    float s = *o;
    for (int i = start[b]; i < start[b + 1]; ++i) {
        const int r = list[i];
        s = fmaf(wk[pair[r]], rows[(r - r0) * N + d], s);
    }
    *o = s;
}

__global__ void __launch_bounds__(256, 4) sums_to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hf_sat(x[i]);
}

__global__ void __launch_bounds__(256, 4) f16_to_f32_wide_kernel(float4* __restrict__ dst, const uint4* __restrict__ src, int64_t n8) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;   // eight values
    if (i >= n8) return;
    const uint4 v = src[i];
    const __half2* h = reinterpret_cast<const __half2*>(&v);
    const float2 a = __half22float2(h[0]), b = __half22float2(h[1]), c = __half22float2(h[2]), e = __half22float2(h[3]);
    dst[2 * i] = make_float4(a.x, a.y, b.x, b.y);
    dst[2 * i + 1] = make_float4(c.x, c.y, e.x, e.y);
}
}  // namespace

void moe_combine_peer16(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                        const uint16_t* peer16, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer16_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(Dm, slot, w, shared, sg, peer16,
                                                                                    rows_local, bo, T);
    check("moe_combine_peer16");
}

void peer_gather_add(float* sum, const float* rows, int64_t r0, const float* wk, const int32_t* pair, const int32_t* tok,
                     const int32_t* start, const int32_t* list, int64_t n_tok, void* stream) {
    if (n_tok <= 0) return;
    peer_gather_add_kernel<<<dim3((unsigned) ((N + 255) / 256), (unsigned) n_tok), 256, 0, (hipStream_t) stream>>>(
        sum, rows, r0, wk, pair, tok, start, list);
    check("peer_gather_add");
}

void sums_to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    sums_to_f16_kernel<<<blocks_for(n), 256, 0, (hipStream_t) stream>>>(x, y, n);
    check("sums_to_f16");
}

void f16_to_f32_wide(float* dst, const uint16_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    f16_to_f32_wide_kernel<<<blocks_for(n / 8), 256, 0, (hipStream_t) stream>>>(reinterpret_cast<float4*>(dst),
                                                                                 reinterpret_cast<const uint4*>(src), n / 8);
    check("f16_to_f32_wide");
}

void moe_combine_peer(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg,
                      const float* peer, int64_t rows_local, float* bo, int64_t T, void* stream) {
    moe_combine_peer_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(Dm, slot, w, shared, sg, peer, rows_local,
                                                                                  bo, T);
    check("moe_combine_peer");
}

void peer_scatter_add(float* sum, const float* rows, const float* wk, const int32_t* pair, int64_t n, void* stream) {
    if (n <= 0) return;
    peer_scatter_add_kernel<<<blocks_for(n * N), 256, 0, (hipStream_t) stream>>>(sum, rows, wk, pair, n);
    check("peer_scatter_add");
}

void moe_combine(const float* Dm, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, void* stream, const float* row_sd) {
#ifndef STRATA_W_NO_COMB
    if (((reinterpret_cast<uintptr_t>(Dm) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(bo)) & 15) == 0) {
        moe_combine4_kernel<<<blocks_for(T * (N / 4)), 256, 0, (hipStream_t) stream>>>(
            Dm, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T, row_sd);
        check("moe_combine");
        return;
    }
#endif
    moe_combine_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(Dm, slot, w, shared, sg, bo, T, row_sd);
    check("moe_combine");
}

void moe_combine16(const uint16_t* Dm16, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo, int64_t T,
                   void* stream) {
    if (T <= 0) return;
    moe_combine16_kernel<<<blocks_for(T * (N / 4)), 256, 0, (hipStream_t) stream>>>(
        Dm16, slot, w, reinterpret_cast<const float4*>(shared), sg, reinterpret_cast<float4*>(bo), T);
    check("moe_combine16");
}

void moe_shared_init(const float* shared, const float* sg, float* acc, int64_t T, void* stream) {
    if (T <= 0) return;
    moe_shared_init_kernel<<<blocks_for(T * N), 256, 0, (hipStream_t) stream>>>(shared, sg, acc, T);
    check("moe_shared_init");
}

void moe_scatter_add(const float* Dm, const int32_t* u_tok, const int32_t* u_off, const int32_t* u_rows,
                     const float* u_w, int64_t n_u, float* acc, void* stream) {
    if (n_u <= 0) return;
    const dim3 grid((unsigned) n_u, (unsigned) ((N + 255) / 256));
    moe_scatter_add_kernel<<<grid, 256, 0, (hipStream_t) stream>>>(Dm, u_tok, u_off, u_rows, u_w, acc);
    check("moe_scatter_add");
}

void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    if (rows <= 0) return;
    rms_rows_kernel<<<(unsigned) rows, 256, 0, (hipStream_t) stream>>>(x, w, cols, ld, eps);
    check("rms_rows");
}

void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const strata::kernels::RopeScaling& scaling, void* stream) {
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rope_kernel<true><<<(unsigned) (T * heads), 32, 0, (hipStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    else
        rope_kernel<false><<<(unsigned) (T * heads), 32, 0, (hipStream_t) stream>>>(
            x, heads, dim, ld, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high, k.ext_factor, k.attn_factor,
            strata::kernels::mrope_table(), rt);
    check("rope");
}

void rms_rope_rows(const float* in, int64_t in_ts, int64_t in_hs, float* out, int64_t out_ts, const float* w, int64_t T,
                   int64_t heads, int64_t dim, float eps, int64_t pos0, const strata::kernels::RopeScaling& scaling,
                   void* stream) {
    if (T <= 0) return;
    if (dim < 64 || dim > 256) {
        std::fprintf(stderr, "prefill rms_rope_rows: dim %lld is outside 64..256\n", (long long) dim);
        std::exit(1);
    }
    if (const char* why = strata::kernels::rope_scaling_invalid(scaling)) {
        std::fprintf(stderr, "prefill rope: invalid rope scaling: %s\n", why);
        std::exit(1);
    }
    const float theta_scale = powf((float) scaling.freq_base, -2.0f / 64.0f);
    const strata::kernels::RopeKernelArgs k = scaling.kernel_args(64);
    const strata::kernels::RopeTab rt = strata::kernels::rope_table_for(scaling);
    if (rt.cos != nullptr)
        rms_rope_rows_kernel<true><<<(unsigned) (T * heads), 256, 0, (hipStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    else
        rms_rope_rows_kernel<false><<<(unsigned) (T * heads), 256, 0, (hipStream_t) stream>>>(
            in, in_ts, in_hs, out, out_ts, w, heads, dim, eps, pos0, theta_scale, k.freq_scale, k.corr_low, k.corr_high,
            k.ext_factor, k.attn_factor, strata::kernels::mrope_table(), rt);
    check("rms_rope_rows");
}

void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    split_q_kernel<<<blocks_for(T * 24 * 256), 256, 0, (hipStream_t) stream>>>(q_full, q, T);
    check("split_q");
}

void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream, int64_t ld16) {
    gate_attn_kernel<<<blocks_for(T * 24 * 256), 256, 0, (hipStream_t) stream>>>(attn, q_full, out16, T,
                                                                                 ld16 > 0 ? ld16 : 24 * 256);
    check("gate_attn");
}

}  // namespace strata::prefill
