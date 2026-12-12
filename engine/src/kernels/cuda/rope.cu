// src/kernels/cuda/rope.cu - P2.S2 + PR #19 W2-04: NEOX partial RoPE.
//
// Semantics from `ref/qsa.py` (`rope_freqs` + `rope_neox`), validated by `bench/micro/rope_xcheck`:
//     inv[i] = theta ** (-2i / n_rot)          i in [0, n_rot/2)
//     ang    = pos * inv
//     out[:half]      = a*cos - b*sin          a = x[:half], b = x[half:n_rot]
//     out[half:n_rot] = a*sin + b*cos
//
// Host builds the float64 cos/sin table once (with linear/YaRN scaling folded in), precomputing
// inv[i] (and YaRN ramp[i]) once per pair instead of per (pos, pair). Device kernel uses Wave32
// gfx1101 launch bounds, skips redundant tail copies when in-place (x == out), and vectorizes
// aligned float4 loads/stores while preserving bit-exact `rope_neox_pair` arithmetic (dKLD=0).
#include "strata/kernels/rope.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::kernels {

namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "rope.cu requires gfx1101 Wave32");
#endif

#if defined(__gfx1101__)
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

constexpr int kRopeThreads = 128;

// The process's rope config (rope_scaling.hpp): one writer at startup, readers after.
RopeScaling g_rope_scaling;

__device__ __forceinline__ bool dev_aligned_f4(const void* p) { return ((uintptr_t) p & 15u) == 0u; }

__device__ __forceinline__ void copy_tail_f32(const float* __restrict__ xr, float* __restrict__ orow,
                                              int n_rot, int head_dim) {
    if (xr == orow || n_rot >= head_dim) return;
    int d = n_rot;
    if (dev_aligned_f4(xr + d) && dev_aligned_f4(orow + d)) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll 4
#endif
        for (; d + 4 <= head_dim; d += 4) {
            *reinterpret_cast<float4*>(orow + d) = *reinterpret_cast<const float4*>(xr + d);
        }
    }
    for (; d < head_dim; ++d) orow[d] = xr[d];
}

// ONE THREAD PER ROW: removes inter-thread write races between tail copy and rotation.
__global__ void STRATA_ROPE_LAUNCH_BOUNDS(kRopeThreads, 4)
rope_neox_kernel(const float* __restrict__ x, float* __restrict__ out, long long rows,
                 int head_dim, int n_rot, const float* __restrict__ cos_tab,
                 const float* __restrict__ sin_tab, const int* __restrict__ pos,
                 const int32_t* __restrict__ mtab) {
    const long long r = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const int half = n_rot >> 1;
    const float* xr = x + r * head_dim;
    float* orow = out + r * head_dim;

    copy_tail_f32(xr, orow, n_rot, head_dim);

    const int pr = pos[r] < 0 ? 0 : pos[r];
    if (mtab == nullptr) {
        const float* cr = cos_tab + (size_t) pr * half;
        const float* sr = sin_tab + (size_t) pr * half;
        int i = 0;
        if (dev_aligned_f4(xr) && dev_aligned_f4(xr + half) &&
            dev_aligned_f4(orow) && dev_aligned_f4(orow + half) &&
            dev_aligned_f4(cr) && dev_aligned_f4(sr)) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll 4
#endif
            for (; i + 4 <= half; i += 4) {
                const float4 a = *reinterpret_cast<const float4*>(xr + i);
                const float4 b = *reinterpret_cast<const float4*>(xr + half + i);
                const float4 c = *reinterpret_cast<const float4*>(cr + i);
                const float4 s = *reinterpret_cast<const float4*>(sr + i);
                float4 oa, ob;
                rope_neox_pair(a.x, b.x, c.x, s.x, oa.x, ob.x);
                rope_neox_pair(a.y, b.y, c.y, s.y, oa.y, ob.y);
                rope_neox_pair(a.z, b.z, c.z, s.z, oa.z, ob.z);
                rope_neox_pair(a.w, b.w, c.w, s.w, oa.w, ob.w);
                *reinterpret_cast<float4*>(orow + i) = oa;
                *reinterpret_cast<float4*>(orow + half + i) = ob;
            }
        }
        for (; i < half; ++i) {
            rope_neox_pair(xr[i], xr[half + i], cr[i], sr[i], orow[i], orow[half + i]);
        }
        return;
    }

    for (int i = 0; i < half; ++i) {
        const int mp = mrope_pos(mtab, pr, i);
        const size_t toff = (size_t) (mp < 0 ? 0 : mp) * half;
        rope_neox_pair(xr[i], xr[half + i], cos_tab[toff + i], sin_tab[toff + i], orow[i], orow[half + i]);
    }
}

void write_cs_guarded(double ang, double ms, float& cos_out, float& sin_out) {
    const float c = (float) (std::cos(ang) * ms);
    const float s = (float) (std::sin(ang) * ms);
    if (std::isfinite(c) && std::isfinite(s)) {
        cos_out = c;
        sin_out = s;
    } else {
        cos_out = 1.0f;
        sin_out = 0.0f;
    }
}

}  // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    if (n_rot <= 0 || (n_rot & 1) != 0 || max_pos <= 0 || cos_tab == nullptr || sin_tab == nullptr) return;
    const int half = n_rot >> 1;
    const double safe_theta = (theta > 0.0 && std::isfinite(theta)) ? theta : 1.0;
    std::vector<double> inv(half);
    for (int i = 0; i < half; ++i) {
        inv[i] = std::pow(safe_theta, -2.0 * (double) i / (double) n_rot);
    }
    for (int p = 0; p < max_pos; ++p) {
        const size_t row = (size_t) p * half;
        for (int i = 0; i < half; ++i) {
            const double ang = (double) p * inv[i];
            write_cs_guarded(ang, 1.0, cos_tab[row + i], sin_tab[row + i]);
        }
    }
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    if (sc.type == RopeScalingType::None) {
        build_rope_table(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab);
        return;
    }
    if (n_rot <= 0 || (n_rot & 1) != 0 || max_pos <= 0 || cos_tab == nullptr || sin_tab == nullptr) return;
    const int half = n_rot >> 1;
    const double safe_base = (sc.freq_base > 0.0 && std::isfinite(sc.freq_base)) ? sc.freq_base : 1.0;
    const double fs = std::isfinite(sc.freq_scale()) ? sc.freq_scale() : 1.0;
    const double ms = std::isfinite(sc.mscale()) ? sc.mscale() : 1.0;
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;

    std::vector<double> inv(half);
    std::vector<double> ramp(half, 0.0);
    for (int i = 0; i < half; ++i) {
        inv[i] = std::pow(safe_base, -2.0 * (double) i / (double) n_rot);
        if (correct) {
            ramp[i] = (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor;
        }
    }
    for (int p = 0; p < max_pos; ++p) {
        const size_t row = (size_t) p * half;
        for (int i = 0; i < half; ++i) {
            const double extrap = (double) p * inv[i];
            const double interp = fs * extrap;
            const double ang = correct ? (interp * (1.0 - ramp[i]) + extrap * ramp[i]) : interp;
            write_cs_guarded(ang, ms, cos_tab[row + i], sin_tab[row + i]);
        }
    }
}

void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream) {
    if (rows <= 0 || n_rot <= 0 || head_dim <= 0) return;
    if (x == nullptr || out == nullptr || cos_tab == nullptr || sin_tab == nullptr || pos == nullptr) return;
    if ((n_rot & 1) != 0 || n_rot > head_dim) {
        std::fprintf(stderr, "rope_neox_apply: n_rot %d must be even and <= head_dim %d\n", n_rot, head_dim);
        std::exit(1);
    }
    const unsigned grid = (unsigned) ((rows + kRopeThreads - 1) / kRopeThreads);
    rope_neox_kernel<<<grid, kRopeThreads, 0, (cudaStream_t) stream>>>(x, out, rows, head_dim, n_rot, cos_tab,
                                                                       sin_tab, pos, mrope_table());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "rope_neox_apply launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (stream == nullptr) cudaDeviceSynchronize();
#endif
}

}  // namespace strata::kernels
