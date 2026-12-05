#include "strata/kernels/alesha_v3_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::kernels {

namespace {

using namespace strata::loop::alesha_v3;

constexpr int kBlockThreads = 256;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#if defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        val += __shfl_down(val, off);
    }
#else
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, off);
    }
#endif
    return val;
}

__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid = threadIdx.x;
    const int lane = tid & (warpSize - 1);
    const int wid = tid / warpSize;
    const int nwarps = kBlockThreads / warpSize;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    if (wid == 0) {
        float wsum = (lane < nwarps) ? smem[lane] : 0.0f;
        wsum = warp_reduce_sum(wsum);
        if (lane == 0) smem[0] = wsum;
    }
    __syncthreads();
    return smem[0];
}

// 1. Per-stream GroupedRMSNorm: grid=(4), block=(256)
__global__ void k_alesha_gnorm(const float* __restrict__ x,
                               const float* __restrict__ weight,
                               float* __restrict__ out,
                               int out_stride,
                               float eps) {
    __shared__ float smem[kBlockThreads];
    const int h      = blockIdx.x;  // 0..3
    const size_t t   = static_cast<size_t>(blockIdx.y);
    const int tid    = threadIdx.x;
    const int base   = h * kHiddenDim;
    const float* xt  = x   + t * static_cast<size_t>(kStateDim);
    float*       ot  = out + t * static_cast<size_t>(out_stride);

    constexpr int kElemsPerThread = kHiddenDim / kBlockThreads;  // 8
    float vals[kElemsPerThread];
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < kElemsPerThread; ++j) {
        const int d = tid + j * kBlockThreads;
        const float v = xt[base + d];
        vals[j] = v;
        ss = __fmaf_rn(v, v, ss);
    }
    const float sum_sq = block_reduce_sum(ss, smem);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHiddenDim)) + eps);

    #pragma unroll
    for (int j = 0; j < kElemsPerThread; ++j) {
        const int d = tid + j * kBlockThreads;
        ot[base + d] = (vals[j] * inv_rms) * weight[base + d];
    }
}

// 2. Low-rank down-projection: h_mid[r] = dot(in[0..in_dim-1], W_a[r, :])
//    grid=(128), block=(256)
__global__ void k_alesha_proj_a(const float* __restrict__ in,
                                const float* __restrict__ w_a,
                                float* __restrict__ h_mid,
                                int in_dim) {
    __shared__ float smem[kBlockThreads];
    const int r       = blockIdx.x;  // 0..127
    const size_t t    = static_cast<size_t>(blockIdx.y);
    const int tid     = threadIdx.x;
    const float* in_t = in + t * static_cast<size_t>(in_dim);
    const float* row  = w_a + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

    const int in_dim4 = in_dim >> 2;
    const float4* in4 = reinterpret_cast<const float4*>(in_t);
    const float4* row4 = reinterpret_cast<const float4*>(row);
    float acc = 0.0f;
    for (int i = tid; i < in_dim4; i += kBlockThreads) {
        const float4 a = in4[i];
        const float4 b = row4[i];
        acc = __fmaf_rn(a.x, b.x, acc);
        acc = __fmaf_rn(a.y, b.y, acc);
        acc = __fmaf_rn(a.z, b.z, acc);
        acc = __fmaf_rn(a.w, b.w, acc);
    }
    const float sum = block_reduce_sum(acc, smem);
    if (tid == 0) h_mid[t * static_cast<size_t>(kRank) + r] = sum;
}

// 3. Low-rank up-projection: delta[i] = dot(h_mid[0..127], W_b[i, :])
//    grid=(8192 / 256 = 32), block=(256), h_mid cached in 512 B LDS
__global__ void k_alesha_proj_b(const float* __restrict__ h_mid,
                                const float* __restrict__ w_b,
                                float* __restrict__ delta) {
    __shared__ float s_mid[kRank];
    const size_t t  = static_cast<size_t>(blockIdx.y);
    const int tid   = threadIdx.x;
    const float* hm = h_mid + t * static_cast<size_t>(kRank);
    if (tid < kRank) s_mid[tid] = hm[tid];
    __syncthreads();

    const int i = blockIdx.x * kBlockThreads + tid;
    if (i >= kStateDim) return;
    const float4* mid4 = reinterpret_cast<const float4*>(s_mid);
    const float4* row4 = reinterpret_cast<const float4*>(w_b + static_cast<size_t>(i) * static_cast<size_t>(kRank));
    float acc = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kRank / 4; ++r) {
        const float4 m = mid4[r];
        const float4 w = row4[r];
        acc = __fmaf_rn(m.x, w.x, acc);
        acc = __fmaf_rn(m.y, w.y, acc);
        acc = __fmaf_rn(m.z, w.z, acc);
        acc = __fmaf_rn(m.w, w.w, acc);
    }
    delta[t * static_cast<size_t>(kStateDim) + i] = acc;
}

// 4a. Fused per-stream HCWorkspaceEntry combine: grid=(4), block=(256)
__global__ void k_alesha_entry_combine(const float* __restrict__ a,
                                       const float* __restrict__ n_s,
                                       int ns_stride,
                                       const float* __restrict__ delta,
                                       const float* __restrict__ g_state_base,
                                       const float* __restrict__ g_state_pass_row,
                                       const float* __restrict__ g_state_rem_row,
                                       const float* __restrict__ g_mix_base,
                                       const float* __restrict__ g_mix_pass_row,
                                       const float* __restrict__ g_mix_rem_row,
                                       float* __restrict__ out,
                                       int s_hat_rms_match,
                                       int delta_rms_match,
                                       float eps) {
    __shared__ float smem[kBlockThreads];
    const int h    = blockIdx.x;
    const size_t t = static_cast<size_t>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;
    a     += t * static_cast<size_t>(kStateDim);
    n_s   += t * static_cast<size_t>(ns_stride);
    delta += t * static_cast<size_t>(kStateDim);
    out   += t * static_cast<size_t>(kStateDim);

    float sa = 0.0f, sns = 0.0f, sd = 0.0f;
    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const int i = base + d;
        const float va = a[i];
        const float vs = n_s[i];
        const float vd = delta[i];
        sa  = __fmaf_rn(va, va, sa);
        sns = __fmaf_rn(vs, vs, sns);
        sd  = __fmaf_rn(vd, vd, sd);
    }
    const float inv_d = 1.0f / static_cast<float>(kHiddenDim);
    const float rms_a     = sqrtf(block_reduce_sum(sa,  smem) * inv_d + eps);
    const float rms_ns    = sqrtf(block_reduce_sum(sns, smem) * inv_d + eps);
    const float rms_delta = delta_rms_match ? sqrtf(block_reduce_sum(sd, smem) * inv_d + eps) : 1.0f;

    const float s_scale = s_hat_rms_match ? (rms_a / rms_ns) : rms_a;
    const float d_scale = delta_rms_match ? (rms_a / rms_delta) : 1.0f;

    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const int i = base + d;
        const float s_hat = n_s[i] * s_scale;
        const float gs    = g_state_base[i] + g_state_pass_row[i] + g_state_rem_row[i];
        const float gm    = g_mix_base[i]   + g_mix_pass_row[i]   + g_mix_rem_row[i];
        const float mixed = a[i] + tanhf(gs) * (s_hat - a[i]);
        if (delta_rms_match) {
            out[i] = mixed + tanhf(gm) * (delta[i] * d_scale);
        } else {
            out[i] = mixed + gm * delta[i];
        }
    }
}

// 4b. Fused per-stream HCCrossPassMixer combine: grid=(4), block=(256)
__global__ void k_alesha_mixer_combine(const float* __restrict__ x,
                                       const float* __restrict__ delta,
                                       const float* __restrict__ dk_base,
                                       const float* __restrict__ dk_pass_row,
                                       const float* __restrict__ dk_rem_row,
                                       const float* __restrict__ gm_base,
                                       const float* __restrict__ gm_pass_row,
                                       const float* __restrict__ gm_rem_row,
                                       float* __restrict__ out,
                                       int delta_rms_match,
                                       float eps) {
    __shared__ float smem[kBlockThreads];
    const int h    = blockIdx.x;
    const size_t t = static_cast<size_t>(blockIdx.y);
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;
    x     += t * static_cast<size_t>(kStateDim);
    delta += t * static_cast<size_t>(kStateDim);
    out   += t * static_cast<size_t>(kStateDim);

    float d_scale = 1.0f;
    if (delta_rms_match) {
        float sx = 0.0f, sd = 0.0f;
        for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
            const int i = base + d;
            const float vx = x[i];
            const float vd = delta[i];
            sx = __fmaf_rn(vx, vx, sx);
            sd = __fmaf_rn(vd, vd, sd);
        }
        const float inv_d = 1.0f / static_cast<float>(kHiddenDim);
        const float rms_x     = sqrtf(block_reduce_sum(sx, smem) * inv_d + eps);
        const float rms_delta = sqrtf(block_reduce_sum(sd, smem) * inv_d + eps);
        d_scale = rms_x / rms_delta;
    }

    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const int i = base + d;
        const float dk = dk_base[i] + dk_pass_row[i] + dk_rem_row[i];
        const float gm = gm_base[i] + gm_pass_row[i] + gm_rem_row[i];
        if (delta_rms_match) {
            out[i] = (1.0f + tanhf(dk)) * x[i] + tanhf(gm) * (delta[i] * d_scale);
        } else {
            out[i] = (1.0f + dk) * x[i] + gm * delta[i];
        }
    }
}

struct ArenaCursor {
    uint8_t* ptr = nullptr;
    size_t used  = 0;

    float* take_f32(size_t count) {
        float* out = reinterpret_cast<float*>(ptr + used);
        used += alesha_v3_align256(count * sizeof(float));
        return out;
    }
};

bool copy_vec(const std::vector<float>& src, float* dst, cudaStream_t cs, std::string& err) {
    const cudaError_t e = cudaMemcpyAsync(dst, src.data(), src.size() * sizeof(float), cudaMemcpyHostToDevice, cs);
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_upload: cudaMemcpyAsync failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace

bool alesha_v3_gpu_upload(const AleshaV3Adapter& adapter,
                          void* device_base,
                          size_t device_bytes,
                          AleshaV3DeviceArena& arena,
                          void* stream,
                          std::string& err,
                          int max_tokens) {
    if (!adapter.is_loaded()) {
        err = "alesha_v3_gpu_upload: adapter is not loaded";
        return false;
    }
    if (max_tokens < 1) {
        err = "alesha_v3_gpu_upload: max_tokens must be >= 1";
        return false;
    }
    const size_t need = alesha_v3_gpu_total_bytes(max_tokens);
    if (device_base == nullptr || device_bytes < need) {
        err = "alesha_v3_gpu_upload: insufficient device arena bytes";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    arena = AleshaV3DeviceArena{};
    arena.base = device_base;
    arena.total_bytes = need;

    ArenaCursor c{static_cast<uint8_t*>(device_base), 0};
    const auto& ew = adapter.entry();

    arena.entry_a       = c.take_f32(ew.entry_a.size());
    arena.entry_b       = c.take_f32(ew.entry_b.size());
    arena.g_mix_base    = c.take_f32(ew.g_mix_base.size());
    arena.g_mix_pass    = c.take_f32(ew.g_mix_pass.size());
    arena.g_mix_rem     = c.take_f32(ew.g_mix_rem.size());
    arena.g_state_base  = c.take_f32(ew.g_state_base.size());
    arena.g_state_pass  = c.take_f32(ew.g_state_pass.size());
    arena.g_state_rem   = c.take_f32(ew.g_state_rem.size());
    arena.norm_a_weight = c.take_f32(ew.norm_a_weight.size());
    arena.norm_s_weight = c.take_f32(ew.norm_s_weight.size());

    if (!copy_vec(ew.entry_a,       arena.entry_a,       cs, err)) return false;
    if (!copy_vec(ew.entry_b,       arena.entry_b,       cs, err)) return false;
    if (!copy_vec(ew.g_mix_base,    arena.g_mix_base,    cs, err)) return false;
    if (!copy_vec(ew.g_mix_pass,    arena.g_mix_pass,    cs, err)) return false;
    if (!copy_vec(ew.g_mix_rem,     arena.g_mix_rem,     cs, err)) return false;
    if (!copy_vec(ew.g_state_base,  arena.g_state_base,  cs, err)) return false;
    if (!copy_vec(ew.g_state_pass,  arena.g_state_pass,  cs, err)) return false;
    if (!copy_vec(ew.g_state_rem,   arena.g_state_rem,   cs, err)) return false;
    if (!copy_vec(ew.norm_a_weight, arena.norm_a_weight, cs, err)) return false;
    if (!copy_vec(ew.norm_s_weight, arena.norm_s_weight, cs, err)) return false;

    for (int m = 0; m < kNumMixers; ++m) {
        const auto& mw = adapter.mixer(m);
        auto& dm = arena.mixers[m];
        dm.delta_kappa = c.take_f32(mw.delta_kappa.size());
        dm.dkappa_pass = c.take_f32(mw.dkappa_pass.size());
        dm.dkappa_rem  = c.take_f32(mw.dkappa_rem.size());
        dm.gamma       = c.take_f32(mw.gamma.size());
        dm.gamma_pass  = c.take_f32(mw.gamma_pass.size());
        dm.gamma_rem   = c.take_f32(mw.gamma_rem.size());
        dm.mix_a       = c.take_f32(mw.mix_a.size());
        dm.mix_b       = c.take_f32(mw.mix_b.size());
        dm.norm_weight = c.take_f32(mw.norm_weight.size());

        if (!copy_vec(mw.delta_kappa, dm.delta_kappa, cs, err)) return false;
        if (!copy_vec(mw.dkappa_pass, dm.dkappa_pass, cs, err)) return false;
        if (!copy_vec(mw.dkappa_rem,  dm.dkappa_rem,  cs, err)) return false;
        if (!copy_vec(mw.gamma,       dm.gamma,       cs, err)) return false;
        if (!copy_vec(mw.gamma_pass,  dm.gamma_pass,  cs, err)) return false;
        if (!copy_vec(mw.gamma_rem,   dm.gamma_rem,   cs, err)) return false;
        if (!copy_vec(mw.mix_a,       dm.mix_a,       cs, err)) return false;
        if (!copy_vec(mw.mix_b,       dm.mix_b,       cs, err)) return false;
        if (!copy_vec(mw.norm_weight, dm.norm_weight, cs, err)) return false;
    }

    arena.max_tokens = max_tokens;
    const size_t nt = static_cast<size_t>(max_tokens);
    arena.a_prelude = c.take_f32(nt * kStateDim);
    arena.s_prev    = c.take_f32(nt * kStateDim);
    arena.ns_na     = c.take_f32(nt * kEntryInDim);
    arena.h_mid     = c.take_f32(nt * kRank);
    arena.delta     = c.take_f32(nt * kStateDim);
    return true;
}

bool alesha_v3_gpu_workspace_entry_batched(const AleshaV3DeviceArena& arena,
                                           const AdapterSidecarConfig& cfg,
                                           const float* d_s_prev,
                                           const float* d_a_prelude,
                                           int n_tokens,
                                           int pass_idx,
                                           int total_passes,
                                           float* d_out_R,
                                           void* stream,
                                           std::string& err) {
    if (arena.base == nullptr || d_s_prev == nullptr || d_a_prelude == nullptr ||
        d_out_R == nullptr || n_tokens < 1 || n_tokens > arena.max_tokens) {
        err = "alesha_v3_gpu_workspace_entry_batched: invalid argument or null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());
    const unsigned int nt = static_cast<unsigned int>(n_tokens);

    float* d_ns = arena.ns_na;
    float* d_na = arena.ns_na + kStateDim;

    k_alesha_gnorm<<<dim3(kNumStreams, nt), kBlockThreads, 0, cs>>>(
        d_s_prev, arena.norm_s_weight, d_ns, kEntryInDim, kRmsEps);
    k_alesha_gnorm<<<dim3(kNumStreams, nt), kBlockThreads, 0, cs>>>(
        d_a_prelude, arena.norm_a_weight, d_na, kEntryInDim, kRmsEps);
    k_alesha_proj_a<<<dim3(kRank, nt), kBlockThreads, 0, cs>>>(
        arena.ns_na, arena.entry_a, arena.h_mid, kEntryInDim);
    k_alesha_proj_b<<<dim3(kStateDim / kBlockThreads, nt), kBlockThreads, 0, cs>>>(
        arena.h_mid, arena.entry_b, arena.delta);
    k_alesha_entry_combine<<<dim3(kNumStreams, nt), kBlockThreads, 0, cs>>>(
        d_a_prelude, d_ns, kEntryInDim, arena.delta,
        arena.g_state_base,
        arena.g_state_pass + static_cast<size_t>(sl.p_eff) * kStateDim,
        arena.g_state_rem  + static_cast<size_t>(sl.r_eff) * kStateDim,
        arena.g_mix_base,
        arena.g_mix_pass   + static_cast<size_t>(sl.p_eff) * kStateDim,
        arena.g_mix_rem    + static_cast<size_t>(sl.r_eff) * kStateDim,
        d_out_R,
        cfg.s_hat_mode == SHatMode::RmsMatch ? 1 : 0,
        cfg.delta_rms_match ? 1 : 0,
        kRmsEps);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_workspace_entry_batched launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool alesha_v3_gpu_cross_pass_mixer_batched(const AleshaV3DeviceArena& arena,
                                            const AdapterSidecarConfig& cfg,
                                            int mixer_idx,
                                            const float* d_x_R,
                                            const float* d_m_prev,
                                            int n_tokens,
                                            int pass_idx,
                                            int total_passes,
                                            float* d_out_R,
                                            void* stream,
                                            std::string& err) {
    if (arena.base == nullptr || mixer_idx < 0 || mixer_idx >= kNumMixers ||
        d_x_R == nullptr || d_m_prev == nullptr || d_out_R == nullptr ||
        n_tokens < 1 || n_tokens > arena.max_tokens) {
        err = "alesha_v3_gpu_cross_pass_mixer_batched: invalid argument or null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& dm = arena.mixers[mixer_idx];
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());
    const unsigned int nt = static_cast<unsigned int>(n_tokens);

    float* d_u = arena.ns_na;
    k_alesha_gnorm<<<dim3(kNumStreams, nt), kBlockThreads, 0, cs>>>(
        d_m_prev, dm.norm_weight, d_u, kStateDim, kRmsEps);
    k_alesha_proj_a<<<dim3(kRank, nt), kBlockThreads, 0, cs>>>(
        d_u, dm.mix_a, arena.h_mid, kStateDim);
    k_alesha_proj_b<<<dim3(kStateDim / kBlockThreads, nt), kBlockThreads, 0, cs>>>(
        arena.h_mid, dm.mix_b, arena.delta);
    k_alesha_mixer_combine<<<dim3(kNumStreams, nt), kBlockThreads, 0, cs>>>(
        d_x_R, arena.delta,
        dm.delta_kappa,
        dm.dkappa_pass + static_cast<size_t>(sl.p_eff) * kStateDim,
        dm.dkappa_rem  + static_cast<size_t>(sl.r_eff) * kStateDim,
        dm.gamma,
        dm.gamma_pass  + static_cast<size_t>(sl.p_eff) * kStateDim,
        dm.gamma_rem   + static_cast<size_t>(sl.r_eff) * kStateDim,
        d_out_R,
        cfg.delta_rms_match ? 1 : 0,
        kRmsEps);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        err = std::string("alesha_v3_gpu_cross_pass_mixer_batched launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool alesha_v3_gpu_workspace_entry(const AleshaV3DeviceArena& arena,
                                   const AdapterSidecarConfig& cfg,
                                   const float* d_s_prev,
                                   const float* d_a_prelude,
                                   int pass_idx,
                                   int total_passes,
                                   float* d_out_R,
                                   void* stream,
                                   std::string& err) {
    return alesha_v3_gpu_workspace_entry_batched(
        arena, cfg, d_s_prev, d_a_prelude, 1, pass_idx, total_passes, d_out_R, stream, err);
}

bool alesha_v3_gpu_cross_pass_mixer(const AleshaV3DeviceArena& arena,
                                    const AdapterSidecarConfig& cfg,
                                    int mixer_idx,
                                    const float* d_x_R,
                                    const float* d_m_prev,
                                    int pass_idx,
                                    int total_passes,
                                    float* d_out_R,
                                    void* stream,
                                    std::string& err) {
    return alesha_v3_gpu_cross_pass_mixer_batched(
        arena, cfg, mixer_idx, d_x_R, d_m_prev, 1, pass_idx, total_passes, d_out_R, stream, err);
}

}  // namespace strata::kernels
