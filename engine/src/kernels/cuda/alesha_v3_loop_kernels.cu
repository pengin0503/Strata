#include "strata/kernels/alesha_v3_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace strata::kernels {

namespace {

using namespace strata::loop::alesha_v3;

constexpr int kBlockThreads = 256;
constexpr int kNumWarps = kBlockThreads / 32;
static_assert(kBlockThreads == 256 && kNumWarps == 8, "alesha_v3_loop_kernels assumes 256 threads (8 Wave32 warps)");

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

__device__ __forceinline__ float alesha_warp_sum_f32(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xF, 0xF, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xF, 0xF, false));
    return v;
#else
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kWarpFullMask, v, o);
    return v;
#endif
}

// smem needs kNumWarps + 1 floats: [0..kNumWarps-1] hold warp partials and [kNumWarps] holds the broadcast
// result so back-to-back calls never race on the broadcast slot across barrier 1.
__device__ __forceinline__ float block_reduce_sum(float val, float* smem) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    val = alesha_warp_sum_f32(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    if (warp == 0) {
        float w = lane < kNumWarps ? smem[lane] : 0.0f;
        w = alesha_warp_sum_f32(w);
        if (lane == 0) smem[kNumWarps] = w;
    }
    __syncthreads();
    return smem[kNumWarps];
}

// 1. Per-stream GroupedRMSNorm: grid=(4), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_gnorm(const float* __restrict__ x,
                               const float* __restrict__ weight,
                               float* __restrict__ out,
                               float eps) {
    __shared__ float smem[kNumWarps + 1];
    const int h    = blockIdx.x;  // 0..3
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

    float ss = 0.0f;
    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        const float v = x[base + d];
        ss = __fmaf_rn(v, v, ss);
    }
    const float sum_sq = block_reduce_sum(ss, smem);
    const float inv_rms = rsqrtf(sum_sq * (1.0f / static_cast<float>(kHiddenDim)) + eps);

    for (int d = tid; d < kHiddenDim; d += kBlockThreads) {
        out[base + d] = (x[base + d] * inv_rms) * weight[base + d];
    }
}

// 2. Low-rank down-projection: h_mid[r] = dot(in[0..in_dim-1], W_a[r, :])
//    grid=(128), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_proj_a(const float* __restrict__ in,
                                const float* __restrict__ w_a,
                                float* __restrict__ h_mid,
                                int in_dim) {
    __shared__ float smem[kNumWarps + 1];
    const int r   = blockIdx.x;  // 0..127
    const int tid = threadIdx.x;
    const float* row = w_a + static_cast<size_t>(r) * static_cast<size_t>(in_dim);

    float acc = 0.0f;
    for (int i = tid; i < in_dim; i += kBlockThreads) {
        acc = __fmaf_rn(in[i], row[i], acc);
    }
    const float sum = block_reduce_sum(acc, smem);
    if (tid == 0) h_mid[r] = sum;
}

// 3. Low-rank up-projection: delta[i] = dot(h_mid[0..127], W_b[i, :])
//    grid=(8192 / 256 = 32), block=(256), h_mid cached in 512 B LDS
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_proj_b(const float* __restrict__ h_mid,
                                const float* __restrict__ w_b,
                                float* __restrict__ delta) {
    __shared__ float s_mid[kRank];
    const int tid = threadIdx.x;
    if (tid < kRank) s_mid[tid] = h_mid[tid];
    __syncthreads();

    const int i = blockIdx.x * kBlockThreads + tid;
    if (i >= kStateDim) return;
    const float* row = w_b + static_cast<size_t>(i) * static_cast<size_t>(kRank);
    float acc = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kRank; ++r) {
        acc = __fmaf_rn(s_mid[r], row[r], acc);
    }
    delta[i] = acc;
}

// 4a. Fused per-stream HCWorkspaceEntry combine: grid=(4), block=(256)
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_entry_combine(const float* __restrict__ a,
                                       const float* __restrict__ n_s,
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
    __shared__ float smem[kNumWarps + 1];
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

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
__global__ void __launch_bounds__(kBlockThreads, 4) k_alesha_mixer_combine(const float* __restrict__ x,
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
    __shared__ float smem[kNumWarps + 1];
    const int h    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int base = h * kHiddenDim;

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
                          std::string& err) {
    if (!adapter.is_loaded()) {
        err = "alesha_v3_gpu_upload: adapter is not loaded";
        return false;
    }
    const size_t need = alesha_v3_gpu_total_bytes();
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

    arena.a_prelude = c.take_f32(kStateDim);
    arena.s_prev    = c.take_f32(kStateDim);
    arena.ns_na     = c.take_f32(kEntryInDim);
    arena.h_mid     = c.take_f32(kRank);
    arena.delta     = c.take_f32(kStateDim);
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
    if (arena.base == nullptr || d_s_prev == nullptr || d_a_prelude == nullptr || d_out_R == nullptr) {
        err = "alesha_v3_gpu_workspace_entry: null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());

    float* d_ns = arena.ns_na;
    float* d_na = arena.ns_na + kStateDim;

    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_s_prev,    arena.norm_s_weight, d_ns, kRmsEps);
    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_a_prelude, arena.norm_a_weight, d_na, kRmsEps);
    k_alesha_proj_a<<<kRank, kBlockThreads, 0, cs>>>(arena.ns_na, arena.entry_a, arena.h_mid, kEntryInDim);
    k_alesha_proj_b<<<kStateDim / kBlockThreads, kBlockThreads, 0, cs>>>(arena.h_mid, arena.entry_b, arena.delta);
    k_alesha_entry_combine<<<kNumStreams, kBlockThreads, 0, cs>>>(
        d_a_prelude, d_ns, arena.delta,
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
        err = std::string("alesha_v3_gpu_workspace_entry launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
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
    if (arena.base == nullptr || mixer_idx < 0 || mixer_idx >= kNumMixers ||
        d_x_R == nullptr || d_m_prev == nullptr || d_out_R == nullptr) {
        err = "alesha_v3_gpu_cross_pass_mixer: invalid argument or null device pointer";
        return false;
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& dm = arena.mixers[mixer_idx];
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, cfg.max_trained_slot());

    float* d_u = arena.ns_na;
    k_alesha_gnorm<<<kNumStreams, kBlockThreads, 0, cs>>>(d_m_prev, dm.norm_weight, d_u, kRmsEps);
    k_alesha_proj_a<<<kRank, kBlockThreads, 0, cs>>>(d_u, dm.mix_a, arena.h_mid, kStateDim);
    k_alesha_proj_b<<<kStateDim / kBlockThreads, kBlockThreads, 0, cs>>>(arena.h_mid, dm.mix_b, arena.delta);
    k_alesha_mixer_combine<<<kNumStreams, kBlockThreads, 0, cs>>>(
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
        err = std::string("alesha_v3_gpu_cross_pass_mixer launch failed: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

}  // namespace strata::kernels
