// src/prefill/gemm.cu - see include/strata/prefill/gemm.hpp.
// RX 7800 XT (gfx1101, Wave32, 60 CUs, 64 MiB Infinity Cache, ROCm 10.2 / HIP) exclusive prefill GEMM dispatch.
#include "strata/prefill/gemm.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/core/arch_defaults.hpp"   // prompt_f16_resolve (inline)
#include "strata/core/emulate.hpp"
#if defined(STRATA_PREFILL_MMQ)
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"
#endif

#include "wmma_gemm.h"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <unordered_map>

#if defined(STRATA_HIPBLASLT_AVAILABLE)
// The HIP compatibility shim maps CUDA shuffle spellings to Strata helpers.
// hipBLASLt's public headers declare native HIP shuffle functions, so keep
// those declarations from being macro-expanded in this translation unit.
#undef __shfl_xor_sync
#undef __shfl_down_sync
#undef __shfl_up_sync
#undef __shfl_sync
#undef __ballot_sync

#include "hipblaslt_tuning.hpp"
#include <filesystem>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <fstream>
#include <set>
#include <sstream>
#include <tuple>
#endif

#if defined(STRATA_ROCBLAS_AVAILABLE)
#include "rocblas_tuning.hpp"
#include "strata/core/amd_community.hpp"
#include <hip/hip_runtime_api.h>
#include <rocblas/rocblas.h>
#include <filesystem>
#include <string>
#include <system_error>
#include <tuple>
#endif

#include <hip/hip_fp16.h>

namespace strata::prefill {
#include "gemm_hiplt.inl"

void gemm_set_dense_f32(int) {}

bool Gemm::bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K) {
#if defined(STRATA_HIPBLASLT_AVAILABLE)
    static std::atomic<bool> told{false};
    if (!hipblaslt_state_ || N != 320 || K != 10240 || T < 1) {
        if (N == 320 && K == 10240 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: no hipBLASLt tuning table is loaded, so the exact kernel has nothing to match: "
                                 "the hyper-connection down projection stays on hipBLAS\n");
        return false;
    }
    const int id = hipblaslt_solution_for(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, T, N, K, N, 0.0f);
    if (id != 1176 && id != 1177) {
        if (T >= 4096 && !told.exchange(true))
            std::fprintf(stderr, "strata: STRATA_HCD_EXACT: the tuning table gives the hyper-connection down projection (N 320, K 10240) "
                                 "solution %d at T %lld, not 1176 / 1177: hipBLASLt runs it\n",
                         id, (long long) T);
        return false;
    }
    return strata_pf_hcdown_exact_bf16(X, ldx, W, Y, T, N, K, stream_);
#else
    (void) X; (void) ldx; (void) W; (void) Y; (void) T; (void) N; (void) K;
    return false;
#endif
}

namespace {
__global__ void __launch_bounds__(256, 4) rdna2_bf16_to_f32_kernel(const uint16_t* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __uint_as_float((uint32_t) in[i] << 16);
}
__global__ void __launch_bounds__(256, 4) rdna2_f16_to_f32_kernel(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}
void rdna2_widen(const uint16_t* in, float* out, int64_t n, bool bf16, hipStream_t st) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) rdna2_bf16_to_f32_kernel<<<blocks, 256, 0, st>>>(in, out, n);
    else rdna2_f16_to_f32_kernel<<<blocks, 256, 0, st>>>(reinterpret_cast<const __half*>(in), out, n);
}
bool rdna2_sgemm_on(int64_t N) {
    static const int mode = [] {   // 0 off (unset), 1 gfx103x devices, 2 every AMD device
        const char* v = std::getenv("STRATA_RDNA2_SGEMM");
        if (v == nullptr || v[0] == '\0') return 0;
        if (std::strcmp(v, "all") == 0) return 2;
        return std::atoi(v) > 0 ? 1 : 0;
    }();
    if (mode == 0 || N < 64) return false;
    if (mode == 2) return true;
    static std::atomic<int> arch[64] = {};   // per device: 0 not known, 1 gfx103x, 2 another architecture
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return false; }
    int v = arch[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return false; }
        v = std::strncmp(prop.gcnArchName, "gfx103", 6) == 0 ? 1 : 2;
        arch[dev].store(v, std::memory_order_relaxed);
    }
    return v == 1;
}
bool rdna2_grow(uint16_t*& p, int64_t& have_u16, int64_t want_f32) {
    const int64_t want = 2 * want_f32;
    if (have_u16 >= want) return true;
    if (p) (void) hipFree(p);
    p = nullptr;
    have_u16 = 0;
    if (hipMalloc((void**) &p, (size_t) want * 2) != hipSuccess) { (void) hipGetLastError(); p = nullptr; return false; }
    have_u16 = want;
    return true;
}
constexpr int64_t kRdna2SliceF32 = 32ll << 20;   // 128 MiB of FP32 activations per slice
}  // namespace

bool Gemm::rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                       float beta, bool bf16) {
    if (K <= 0 || !rdna2_sgemm_on(N)) return false;
    const int64_t rows = std::max<int64_t>(1, std::min<int64_t>(T, kRdna2SliceF32 / K));
    if (tc_w_elems_ < 2 * N * K || tc_x_elems_ < 2 * rows * K) (void) hipStreamSynchronize((hipStream_t) stream_);
    if (!rdna2_grow(tc_w_, tc_w_elems_, N * K) || !rdna2_grow(tc_x_, tc_x_elems_, rows * K)) return false;
    float* const wf = reinterpret_cast<float*>(tc_w_);
    float* const xf = reinterpret_cast<float*>(tc_x_);
    const float alpha = 1.0f;
    rdna2_widen(W, wf, N * K, bf16, (hipStream_t) stream_);
    for (int64_t t0 = 0; t0 < T; t0 += rows) {
        const int64_t n = std::min<int64_t>(rows, T - t0);
        rdna2_widen(X + t0 * K, xf, n * K, bf16, (hipStream_t) stream_);
        ck(hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) N, (int) n, (int) K, &alpha, wf,
                        (int) K, xf, (int) K, &beta, Y + t0 * ldy, (int) ldy),
           "hipblasSgemm (RDNA2)");
    }
    return true;
}

bool Gemm::bf16_converts_x() const { return false; }

// RDNA3 Wave32 (gfx1101) fallback dot-product GEMM with 128-bit vectorized loads and pure DPP/permlanex16 reduction.
template <bool kBf16>
__global__ void __launch_bounds__(256, 2) hip_gemm_fallback_kernel(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                                         float* __restrict__ Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                                         int64_t ldx, float beta) {
    const int64_t n = blockIdx.x;
    const int64_t t = blockIdx.y;
    if (n >= N || t >= T) return;
    const uint16_t* __restrict__ w_row = W + n * K;
    const uint16_t* __restrict__ x_row = X + t * ldx;
    float sum = 0.0f;
    if (((K & 7) == 0) && ((((uintptr_t) w_row | (uintptr_t) x_row) & 15u) == 0)) {
        const int64_t k8 = K >> 3;
        const uint4* __restrict__ w4 = reinterpret_cast<const uint4*>(w_row);
        const uint4* __restrict__ x4 = reinterpret_cast<const uint4*>(x_row);
        auto acc_pair = [&](uint32_t wp, uint32_t xp) {
            if constexpr (kBf16) {
                sum = fmaf(__uint_as_float((wp & 0xffffu) << 16), __uint_as_float((xp & 0xffffu) << 16), sum);
                sum = fmaf(__uint_as_float(wp & 0xffff0000u), __uint_as_float(xp & 0xffff0000u), sum);
            } else {
                const __half2 wh = *reinterpret_cast<const __half2*>(&wp);
                const __half2 xh = *reinterpret_cast<const __half2*>(&xp);
                const float2 wf = __half22float2(wh);
                const float2 xf = __half22float2(xh);
                sum = fmaf(wf.x, xf.x, sum);
                sum = fmaf(wf.y, xf.y, sum);
            }
        };
        for (int64_t i = threadIdx.x; i < k8; i += blockDim.x) {
            const uint4 wv = w4[i];
            const uint4 xv = x4[i];
            acc_pair(wv.x, xv.x);
            acc_pair(wv.y, xv.y);
            acc_pair(wv.z, xv.z);
            acc_pair(wv.w, xv.w);
        }
    } else {
        for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
            float wv, xv;
            if constexpr (kBf16) {
                wv = __uint_as_float((uint32_t) w_row[k] << 16);
                xv = __uint_as_float((uint32_t) x_row[k] << 16);
            } else {
                wv = __half2float(*reinterpret_cast<const __half*>(&w_row[k]));
                xv = __half2float(*reinterpret_cast<const __half*>(&x_row[k]));
            }
            sum = fmaf(wv, xv, sum);
        }
    }
#define STRATA_GEMM_DPP(v, m) __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), (m), 0xf, 0xf, false))
    sum += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(sum), __float_as_int(sum), 0x76543210u, 0xfedcba98u, false, false));
    sum += STRATA_GEMM_DPP(sum, 0x168);
    sum += STRATA_GEMM_DPP(sum, 0x164);
    sum += STRATA_GEMM_DPP(sum, 0x162);
    sum += STRATA_GEMM_DPP(sum, 0x161);
    __shared__ float wsum[8];
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 8) {
        float s = wsum[threadIdx.x];
        s += STRATA_GEMM_DPP(s, 0x164);
        s += STRATA_GEMM_DPP(s, 0x162);
        s += STRATA_GEMM_DPP(s, 0x161);
        if (threadIdx.x == 0) {
            float* dst = Y + t * ldy + n;
            *dst = (beta == 0.0f) ? s : fmaf(beta, *dst, s);
        }
    }
#undef STRATA_GEMM_DPP
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta, int64_t ldx, bool /*x_f16*/) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;
    if (ldx <= K) ldx = 0;

    static const bool wmma_on = [] {
        const char* v = std::getenv("STRATA_WMMA_GEMM");
        const char* v2 = std::getenv("STRATA_WMMA_GEMM_V2");
        return (v && v[0] != 0 && v[0] != '0') || (v2 && std::atoi(v2) > 0);
    }();
    static const bool bf16_on = [] { const char* v = std::getenv("STRATA_WMMA_BF16"); return !v || (v[0] != 0 && v[0] != '0'); }();
    if (wmma_on && bf16_on && ldx == 0 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_bf16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }

    if (f16_io_) {
        if (beta != 0.0f) { std::fprintf(stderr, "prefill gemm: an accumulating BF16 GEMM on the FP16 prompt path\n"); std::exit(1); }
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min(rows, N - r0);
            bf16_to_f16_rows<<<1024, 256, 0, (hipStream_t) stream_>>>(W + r0 * K, (__half*) scratch_, n * K);
            f16_inplace(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }

    const float alpha = 1.0f;
#if defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::bf16, X, W, Y, T, N, K, ldy,
                      beta, stream_, ldx)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt bf16");
        return;
    }
#endif
    if (ldx == 0 && rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, true)) return;

    static bool rocblas_bf16_broken = false;
    cublasStatus_t st = HIPBLAS_STATUS_INTERNAL_ERROR;
    if (!rocblas_bf16_broken) {
        st = cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                          CUDA_R_16BF, (int) K, X, CUDA_R_16BF, (int) (ldx ? ldx : K), &beta, Y, CUDA_R_32F, (int) ldy,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (st != CUBLAS_STATUS_SUCCESS && K > 0) {
        if (!rocblas_bf16_broken) {
            (void) hipGetLastError();
            rocblas_bf16_broken = true;
            std::fprintf(stderr,
                         "prefill gemm: rocBLAS BF16 hipblasGemmEx failed (status %d) for N=%lld T=%lld K=%lld; "
                         "switching fallback to HIP Wave32 kernel\n",
                         (int) st, (long long) N, (long long) T, (long long) K);
        }
        const int64_t ldx_eff = ldx ? ldx : K;
        dim3 grid((unsigned) N, (unsigned) T);
        hip_gemm_fallback_kernel<true><<<grid, 256, 0, (hipStream_t) stream_>>>(X, W, Y, T, N, K, ldy, ldx_eff, beta);
        return;
    }
    ck(st, "hipblasGemmEx bf16");
    STRATA_ABSORB_HIPBLAS_STICKY("hipblasGemmEx bf16");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0) return;
    if (ldy <= 0) ldy = N;

    static const bool wmma_on = [] {
        const char* v = std::getenv("STRATA_WMMA_GEMM");
        const char* v2 = std::getenv("STRATA_WMMA_GEMM_V2");
        return (v && v[0] != 0 && v[0] != '0') || (v2 && std::atoi(v2) > 0);
    }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    static const bool wmma_v2 = [] { const char* v = std::getenv("STRATA_WMMA_GEMM_V2"); return v && std::atoi(v) > 0; }();
    if (wmma_v2 && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }
    if (pf_on && T >= pf_min_t && strata_pf_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) return;
    if (wmma_on && T >= 16 && (beta == 0.0f || beta == 1.0f) &&
        strata_wmma_gemm_f16(X, W, Y, T, N, K, ldy, beta, stream_)) {
        return;
    }

    if (f16_io_ && beta == 0.0f) { f16_inplace(X, W, Y, T, N, K, ldy); return; }

    const float alpha = 1.0f;
#if defined(STRATA_HIPBLASLT_AVAILABLE)
    if (try_hipblaslt(hipblaslt_state_, strata::prefill::hipblaslt::InputType::f16, X, W, Y, T, N, K, ldy,
                      beta, stream_)) {
        STRATA_ABSORB_HIPBLAS_STICKY("hipBLASLt f16");
        return;
    }
#endif
    if (rdna2_sgemm(X, W, Y, T, N, K, ldy, beta, false)) return;

    static bool rocblas_f16_broken = false;
    cublasStatus_t st = HIPBLAS_STATUS_INTERNAL_ERROR;
    if (!rocblas_f16_broken) {
        st = cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &alpha, W,
                          CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &beta, Y, CUDA_R_32F, (int) ldy,
                          CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    }
    if (st != CUBLAS_STATUS_SUCCESS && K > 0) {
        if (!rocblas_f16_broken) {
            (void) hipGetLastError();
            rocblas_f16_broken = true;
            std::fprintf(stderr,
                         "prefill gemm: rocBLAS F16 hipblasGemmEx failed (status %d) for N=%lld T=%lld K=%lld; "
                         "switching fallback to HIP Wave32 kernel\n",
                         (int) st, (long long) N, (long long) T, (long long) K);
        }
        dim3 grid((unsigned) N, (unsigned) T);
        hip_gemm_fallback_kernel<false><<<grid, 256, 0, (hipStream_t) stream_>>>(X, W, Y, T, N, K, ldy, K, beta);
        return;
    }
    ck(st, "hipblasGemmEx f16");
    STRATA_ABSORB_HIPBLAS_STICKY("hipblasGemmEx f16");
}

#if defined(STRATA_PREFILL_MMQ)
bool Gemm::native_mmq(const uint16_t* X, int type, const void* W, float* Y, int64_t T, int64_t N, int64_t K,
                      int64_t ldy) {
    namespace mmq = strata::prefill::mmq;
    constexpr int64_t kRows = 1024, kMaxK = 8192;
    static const bool enabled = [] {
        const char* e = std::getenv("STRATA_DENSE_MMQ");
        return e && e[0] == '1';
    }();
    if (!enabled || mmq_failed_ || !mmq::built() || !mmq::fits(type, N)) return false;
    if (K > kMaxK || K % 256 != 0) return false;
    int64_t R = scratch_elems_ / (2 * K);
    if (R > kRows) R = kRows;
    if (R > T) R = T;
    if (R < 1) return false;
    if (ldy <= 0) ldy = N;

    const auto up = [](size_t v) { return (v + 255) & ~(size_t) 255; };
    const size_t ids_rows = (size_t) mmq::mmq_ids_table_rows((uint64_t) kRows, (uint64_t) kRows);
    const size_t ident_off = up(mmq::q8_bytes(kRows, kMaxK));
    const size_t bounds_off = ident_off + up(ids_rows * 4);
    if (!mmq_buf_) {
        if (hipMalloc(&mmq_buf_, bounds_off + 256) != hipSuccess) {
            (void) hipGetLastError();
            mmq_failed_ = true;
            return false;
        }
        mmq_ctx_ = new mmq::Context();
        mmq::iota((int32_t*) ((uint8_t*) mmq_buf_ + ident_off), (int64_t) ids_rows, stream_);
        std::fprintf(stderr, "prefill gemm: dense MMQ on (STRATA_DENSE_MMQ=1)\n");
    }
    void* xq = mmq_buf_;
    const int32_t* ident = (const int32_t*) ((uint8_t*) mmq_buf_ + ident_off);
    int32_t* bounds = (int32_t*) ((uint8_t*) mmq_buf_ + bounds_off);
    float* xf = (float*) scratch_;
    auto* ctx = static_cast<mmq::Context*>(mmq_ctx_);

    for (int64_t r0 = 0; r0 < T; r0 += R) {
        const int64_t rows = (T - r0 < R) ? T - r0 : R;
        mmq::f16_to_f32(X + r0 * K, xf, rows * K, stream_);
        mmq::quantize(xf, nullptr, xq, type, K, K, rows, stream_);
        mmq::set_bounds(bounds, (int32_t) rows, stream_);
        mmq::Product p;
        p.w = W;
        p.type = type;
        p.w_rows = N;
        p.w_cols = K;
        p.expert_bytes = mmq::matrix_bytes(type, N, K);
        p.n = 1;
        p.xq = xq;
        p.bounds = bounds;
        p.ids = ident;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = Y + r0 * ldy;
        p.ld_dst = ldy;
        ctx->run(p, stream_);
    }
    return true;
}
#endif

void Gemm::f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    const float one = 1.0f, zero = 0.0f;
    bool done = false;
#if defined(STRATA_ROCBLAS_AVAILABLE)
    done = try_rocblas_f16o(rocblas_state_, X, W, Y, T, N, K, ldy);
#endif
    if (!done) {
        ck(cublasGemmEx((cublasHandle_t) handle_, CUBLAS_OP_T, CUBLAS_OP_N, (int) N, (int) T, (int) K, &one, W,
                        CUDA_R_16F, (int) K, X, CUDA_R_16F, (int) K, &zero, Y, CUDA_R_16F, (int) (2 * ldy),
                        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT),
           "hipblasGemmEx f16 out");
    }
    static const bool dbg_nan = std::getenv("STRATA_DBG_NAN") != nullptr;
    widen_rows_f16<<<(unsigned) T, 256, 0, (hipStream_t) stream_>>>(Y, N, ldy, dbg_nan ? 1 : 0);
    if (dbg_nan) {
        unsigned long long bad = 0, zero_count = 0;
        const hipStream_t hs = (hipStream_t) stream_;
        if (hipMemcpyFromSymbolAsync(&bad, HIP_SYMBOL(g_f16_nonfinite), sizeof bad, 0, hipMemcpyDeviceToHost, hs) == hipSuccess &&
            hipStreamSynchronize(hs) == hipSuccess && bad != 0) {
            std::fprintf(stderr, "strata prefill: STRATA_DBG_NAN: %llu non-finite FP16 GEMM outputs (T=%lld N=%lld K=%lld; FP16 ends at 65504)\n",
                         bad, (long long) T, (long long) N, (long long) K);
            (void) hipMemcpyToSymbolAsync(HIP_SYMBOL(g_f16_nonfinite), &zero_count, sizeof zero_count, 0, hipMemcpyHostToDevice, hs);
        }
    }
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta, int64_t ldx) {
    static const bool pad_on = [] { const char* v = std::getenv("STRATA_PF_PAD"); return v && v[0] == '1'; }();
    static const bool pf_on = [] { const char* v = std::getenv("STRATA_PF_GEMM"); return v && v[0] == '1'; }();
    static const int64_t pf_min_t = [] { const char* v = std::getenv("STRATA_PF_SWITCH_MIN_T"); return v ? (int64_t) std::atoll(v) : (int64_t) 0; }();
    if (pad_on && pf_on && T >= pf_min_t && T >= 64 && N >= 512 && K % 32 == 0 && N * (K + 64) <= scratch_elems_ &&
        strata_pf_padded_gemm_available()) {
        const int64_t ldw = K + 64;
        if (strata::kernels::dequant_f16_ld(ggml_type, W_blocks, 0, N, K, ldw, scratch_, stream_) &&
            strata_pf_gemm_f16_ld(X, ldx > 0 ? ldx : K, scratch_, ldw, Y, T, N, K, ldy, beta, stream_)) {
            return;
        }
    }
    if (ldx > 0 && ldx != K) {
        const int64_t rows = scratch_elems_ / K;
        bool ok = rows > 0 && strata_pf_padded_gemm_available();
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; ok && r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            ok = strata_pf_gemm_f16_ld(X, ldx, scratch_, K, Y + r0, T, n, K, ldy, beta, stream_);
        }
        if (ok) return;
        const uint16_t* Xu = unpad_x(X, T, K, ldx);
        if (Xu != nullptr) {
            native(Xu, ggml_type, W_blocks, Y, T, N, K, ldy, beta, 0);
            return;
        }
        std::fprintf(stderr, "prefill gemm: a padded X (ldx %lld, K %lld) has no path on this card and could not be "
                             "copied unpadded (no device memory)\n", (long long) ldx, (long long) K);
        std::exit(1);
    }
#if defined(STRATA_PREFILL_MMQ)
    if (beta == 0.0f && (ldx == 0 || ldx == K) && native_mmq(X, ggml_type, W_blocks, Y, T, N, K, ldy)) return;
#endif
    // Opt-in FP16 dequantized dense weight cache on RX 7800 XT (STRATA_PF_W16_CACHE_MIB=N|auto|0; default off unless set).
    if (w16_budget_ < 0) {
        const char* v = std::getenv("STRATA_PF_W16_CACHE_MIB");
        if (v != nullptr && std::strcmp(v, "auto") == 0) {
            w16_budget_ = 16ll << 30;
            w16_reserve_ = kW16AutoReserve;
        } else if (v != nullptr) {
            w16_budget_ = (int64_t) std::atoll(v) * (1ll << 20);
            w16_reserve_ = 2ll << 30;
        } else {
            w16_budget_ = w16_auto_default_().load() ? (16ll << 30) : 0;
            w16_reserve_ = kW16AutoReserve;
        }
    }
    if (w16_budget_ > 0 && !side_scratch_) {
        const int64_t bytes = N * K * 2;
        uint16_t* cw = nullptr;
        for (const W16Entry& e : w16_)
            if (e.p == W_blocks && e.type == ggml_type && e.n == N && e.k == K) { cw = e.d; break; }
        if (cw == nullptr && w16_used_ + bytes <= w16_budget_) {
            size_t fb = 0, tb = 0;
            if (hipMemGetInfo(&fb, &tb) == hipSuccess && fb > (size_t) bytes + (size_t) w16_reserve_ &&
                hipMalloc((void**) &cw, (size_t) bytes) == hipSuccess) {
                strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, cw, stream_);
                w16_.push_back({W_blocks, ggml_type, N, K, cw});
                w16_used_ += bytes;
            } else {
                (void) hipGetLastError();
                cw = nullptr;
                if (w16_budget_ > 0 && !w16_logged_) {
                    w16_logged_ = true;
                    std::fprintf(stderr, "strata prefill: FP16 weight cache %lld MiB (the card keeps %lld MiB free; STRATA_PF_W16_CACHE_MIB=0 turns it off)\n",
                                 (long long) (w16_used_ >> 20), (long long) (w16_reserve_ >> 20));
                }
                w16_budget_ = w16_used_ > 0 ? w16_used_ : 0;
            }
        }
        if (cw != nullptr) {
            f16(X, cw, Y, T, N, K, ldy, beta);
            return;
        }
    }
    if (N * K > scratch_elems_) {
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) { std::fprintf(stderr, "prefill gemm: scratch too small for K=%lld\n", (long long) K); std::exit(1); }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = (N - r0 < rows) ? N - r0 : rows;
            strata::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        if (side_scratch_) (void) hipEventRecord((hipEvent_t) side_free_[0], (hipStream_t) stream_);
        return;
    }
    if (side_scratch_) {
        uint16_t* const s = side_cur_ == 0 ? scratch_ : side_scratch_;
        (void) hipStreamWaitEvent((hipStream_t) side_stream_, (hipEvent_t) side_free_[side_cur_], 0);
        strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, s, side_stream_);
        (void) hipEventRecord((hipEvent_t) side_ready_[side_cur_], (hipStream_t) side_stream_);
        (void) hipStreamWaitEvent((hipStream_t) stream_, (hipEvent_t) side_ready_[side_cur_], 0);
        f16(X, s, Y, T, N, K, ldy, beta);
        (void) hipEventRecord((hipEvent_t) side_free_[side_cur_], (hipStream_t) stream_);
        side_cur_ ^= 1;
        return;
    }
    strata::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

}  // namespace strata::prefill
