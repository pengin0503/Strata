// Safe 78-Site 2-Launch Hyper-Connection (HC) Fusion + Wave32 DPP Non-Greedy
// Sampling Prototype for AMD Radeon RX 7800 XT (gfx1101 / RDNA 3).
// Opt-in default OFF; enforces STRATA_HC_Q8=0 (exact FP16/FP32, guards #8345);
// cuts ~234 WDDM launches/round without hipGraph or TDR 4101 risk.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#ifndef STRATA_RX7800XT_HC_FUSION_SAMPLE
#define STRATA_RX7800XT_HC_FUSION_SAMPLE 0
#endif

#ifndef STRATA_HC_Q8
#define STRATA_HC_Q8 0
#endif

#if STRATA_HC_Q8 != 0
#error "STRATA_HC_Q8 must remain 0 on gfx1101 (exact FP16/FP32 HC; avoids #8345)"
#endif
static_assert(STRATA_HC_Q8 == 0, "STRATA_HC_Q8 must be 0 on gfx1101 (exact FP16/FP32 HC)");

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__ __forceinline__
#define STRATA_DEV __device__ __forceinline__
#else
#define STRATA_HD inline
#define STRATA_DEV inline
#endif

namespace strata::gfx1101 {

inline constexpr int kHcStreams = 4;
inline constexpr int kHcSitesPerRound = 78;
inline constexpr int kHcLaunchesSavedPerRound = kHcSitesPerRound * 3;  // ~234
inline constexpr int kWaveSize = 32;
inline constexpr int kSamplerBlockThreads = 256;
inline constexpr int kSamplerWaves = kSamplerBlockThreads / kWaveSize;  // 8
inline constexpr int kSamplerMaxCandidates = 256;

struct Hc4Coeffs {
    float h_pre[kHcStreams];
    float h_post[kHcStreams];
    float h_res[kHcStreams * kHcStreams];  // row-major [j * 4 + i]
};

struct SampleParams {
    float temperature = 1.0f;
    int top_k = 0;       // <= 0 disables top-k cap
    float top_p = 1.0f;  // >= 1.0 disables nucleus truncation
    float min_p = 0.0f;  // <= 0.0 disables min-p floor
    uint64_t seed = 0x9E3779B97F4A7C15ULL;
    uint64_t step = 0;
};

struct SampleResult {
    int32_t token_id = 0;
    float token_prob = 1.0f;
    int32_t kept_candidates = 1;
};

STRATA_HD uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

STRATA_HD float uniform_open01(uint64_t seed, uint64_t step) {
    const uint64_t bits = splitmix64(seed ^ (step * 0xD1B54A32D192ED03ULL));
    return (static_cast<float>(static_cast<uint32_t>(bits >> 40)) + 0.5f) * (1.0f / 16777216.0f);
}

#if defined(__HIP_DEVICE_COMPILE__)

// Wave32 DPP butterfly reductions on gfx1101 (zero LDS, zero barriers).
STRATA_DEV float wave32_dpp_sum(float v) {
    auto f = [](int x) { return __int_as_float(x); };
    auto i = [](float x) { return __float_as_int(x); };
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x111, 0xf, 0xf, true));  // row_xmask:1
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x112, 0xf, 0xf, true));  // row_xmask:2
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x114, 0xf, 0xf, true));  // row_xmask:4
    v += f(__builtin_amdgcn_mov_dpp(i(v), 0x118, 0xf, 0xf, true));  // row_xmask:8
    v += f(__builtin_amdgcn_permlanex16(i(v), i(v), 0, 0, true, false));
    return v;
}

STRATA_DEV float wave32_dpp_max(float v) {
    auto f = [](int x) { return __int_as_float(x); };
    auto i = [](float x) { return __float_as_int(x); };
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x111, 0xf, 0xf, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x112, 0xf, 0xf, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x114, 0xf, 0xf, true)));
    v = fmaxf(v, f(__builtin_amdgcn_mov_dpp(i(v), 0x118, 0xf, 0xf, true)));
    v = fmaxf(v, f(__builtin_amdgcn_permlanex16(i(v), i(v), 0, 0, true, false)));
    return v;
}

// Launch 1/2: Fused 4-stream H_pre contraction + RMSNorm epilogue.
__global__ void hc4_pre_rmsnorm_kernel(
    const float* __restrict__ x_streams, const Hc4Coeffs* __restrict__ coeffs,
    const float* __restrict__ rms_weight, float* __restrict__ y_norm, int hidden_dim, float eps) {
    __shared__ __align__(16) float smem_wave_sq[kSamplerWaves];
    const int tok = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWaveSize - 1), wave = tid / kWaveSize;
    const float* x_tok = x_streams + static_cast<size_t>(tok) * kHcStreams * hidden_dim;

    float local_sq = 0.0f;
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        const float acc = coeffs->h_pre[0] * x_tok[0 * hidden_dim + d] +
                          coeffs->h_pre[1] * x_tok[1 * hidden_dim + d] +
                          coeffs->h_pre[2] * x_tok[2 * hidden_dim + d] +
                          coeffs->h_pre[3] * x_tok[3 * hidden_dim + d];
        y_norm[static_cast<size_t>(tok) * hidden_dim + d] = acc;
        local_sq += acc * acc;
    }
    const float w_sq = wave32_dpp_sum(local_sq);
    if (lane == 0) smem_wave_sq[wave] = w_sq;
    __syncthreads();

    const float total_sq = wave32_dpp_sum((lane < kSamplerWaves) ? smem_wave_sq[lane] : 0.0f);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        const size_t idx = static_cast<size_t>(tok) * hidden_dim + d;
        y_norm[idx] = y_norm[idx] * inv_rms * rms_weight[d];
    }
}

// Launch 2/2: Fused 4-stream H_res residual mix + H_post + optional RMSNorm epilogue.
__global__ void hc4_post_res_mix_rmsnorm_kernel(
    const float* __restrict__ x_streams, const float* __restrict__ sublayer_out,
    const Hc4Coeffs* __restrict__ coeffs, float* __restrict__ x_next,
    const float* __restrict__ ep_h_pre, const float* __restrict__ ep_rms_w,
    float* __restrict__ ep_norm_out, int hidden_dim, float eps) {
    __shared__ __align__(16) float smem_wave_sq[kSamplerWaves];
    const int tok = static_cast<int>(blockIdx.x), tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWaveSize - 1), wave = tid / kWaveSize;
    const float* x_tok = x_streams + static_cast<size_t>(tok) * kHcStreams * hidden_dim;
    float* xn_tok = x_next + static_cast<size_t>(tok) * kHcStreams * hidden_dim;
    const float* f_tok = sublayer_out + static_cast<size_t>(tok) * hidden_dim;
    const bool do_ep = (ep_h_pre != nullptr && ep_rms_w != nullptr && ep_norm_out != nullptr);
    float local_sq = 0.0f;

    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        const float x0 = x_tok[0 * hidden_dim + d], x1 = x_tok[1 * hidden_dim + d];
        const float x2 = x_tok[2 * hidden_dim + d], x3 = x_tok[3 * hidden_dim + d], fv = f_tok[d];
        float out_s[kHcStreams];
        #pragma unroll
        for (int j = 0; j < kHcStreams; ++j) {
            const float* r = coeffs->h_res + j * kHcStreams;
            out_s[j] = r[0] * x0 + r[1] * x1 + r[2] * x2 + r[3] * x3 + coeffs->h_post[j] * fv;
            xn_tok[j * hidden_dim + d] = out_s[j];
        }
        if (do_ep) {
            const float c = ep_h_pre[0] * out_s[0] + ep_h_pre[1] * out_s[1] +
                            ep_h_pre[2] * out_s[2] + ep_h_pre[3] * out_s[3];
            ep_norm_out[static_cast<size_t>(tok) * hidden_dim + d] = c;
            local_sq += c * c;
        }
    }
    if (!do_ep) return;
    const float w_sq = wave32_dpp_sum(local_sq);
    if (lane == 0) smem_wave_sq[wave] = w_sq;
    __syncthreads();
    const float total_sq = wave32_dpp_sum((lane < kSamplerWaves) ? smem_wave_sq[lane] : 0.0f);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(hidden_dim) + eps);
    for (int d = tid; d < hidden_dim; d += blockDim.x) {
        const size_t idx = static_cast<size_t>(tok) * hidden_dim + d;
        ep_norm_out[idx] = ep_norm_out[idx] * inv_rms * ep_rms_w[d];
    }
}

// Wave32 DPP Non-Greedy Sampling Kernel (zero host roundtrip, zero hipGraph).
__global__ void wave32_dpp_sample_kernel(
    const float* __restrict__ logits, int vocab_size, SampleParams params,
    int32_t* __restrict__ out_token_id, float* __restrict__ out_token_prob) {
    __shared__ __align__(16) float smem_wave_max[kSamplerWaves];
    __shared__ __align__(16) float smem_wave_sum[kSamplerWaves];
    __shared__ __align__(16) float smem_cand_prob[kSamplerMaxCandidates];
    __shared__ __align__(16) int32_t smem_cand_id[kSamplerMaxCandidates];
    __shared__ __align__(16) int32_t smem_cand_count[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & (kWaveSize - 1), wave = tid / kWaveSize;
    float local_max = -std::numeric_limits<float>::infinity();
    for (int i = tid; i < vocab_size; i += blockDim.x) local_max = fmaxf(local_max, logits[i]);
    const float w_max = wave32_dpp_max(local_max);
    if (lane == 0) smem_wave_max[wave] = w_max;
    if (tid == 0) smem_cand_count[0] = 0;
    __syncthreads();

    const float max_logit = wave32_dpp_max(
        (lane < kSamplerWaves) ? smem_wave_max[lane] : -std::numeric_limits<float>::infinity());
    if (params.temperature <= 0.0f) {
        if (tid == 0) {
            int32_t best_id = 0;
            float best_val = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[i] > best_val) { best_val = logits[i]; best_id = i; }
            }
            out_token_id[0] = best_id;
            if (out_token_prob != nullptr) out_token_prob[0] = 1.0f;
        }
        return;
    }

    const float inv_temp = 1.0f / params.temperature;
    float local_sum = 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) local_sum += expf((logits[i] - max_logit) * inv_temp);
    const float w_sum = wave32_dpp_sum(local_sum);
    if (lane == 0) smem_wave_sum[wave] = w_sum;
    __syncthreads();

    const float inv_sum = 1.0f / wave32_dpp_sum((lane < kSamplerWaves) ? smem_wave_sum[lane] : 0.0f);
    const float min_p_thresh = (params.min_p > 0.0f) ? (params.min_p * inv_sum) : 0.0f;
    for (int i = tid; i < vocab_size; i += blockDim.x) {
        const float p = expf((logits[i] - max_logit) * inv_temp) * inv_sum;
        if (p >= min_p_thresh) {
            const int32_t slot = atomicAdd(&smem_cand_count[0], 1);
            if (slot < kSamplerMaxCandidates) { smem_cand_prob[slot] = p; smem_cand_id[slot] = i; }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int n = smem_cand_count[0] > kSamplerMaxCandidates ? kSamplerMaxCandidates : smem_cand_count[0];
        for (int i = 1; i < n; ++i) {
            const float kp = smem_cand_prob[i];
            const int32_t ki = smem_cand_id[i];
            int j = i - 1;
            while (j >= 0 && (smem_cand_prob[j] < kp || (smem_cand_prob[j] == kp && smem_cand_id[j] > ki))) {
                smem_cand_prob[j + 1] = smem_cand_prob[j];
                smem_cand_id[j + 1] = smem_cand_id[j];
                --j;
            }
            smem_cand_prob[j + 1] = kp;
            smem_cand_id[j + 1] = ki;
        }
        if (params.top_k > 0 && params.top_k < n) n = params.top_k;
        float cdf = 0.0f;
        int kept = 0;
        for (int i = 0; i < n; ++i) {
            cdf += smem_cand_prob[i];
            kept = i + 1;
            if (params.top_p > 0.0f && params.top_p < 1.0f && cdf >= params.top_p) break;
        }
        const float u = uniform_open01(params.seed, params.step) * cdf;
        float acc = 0.0f;
        int32_t chosen = smem_cand_id[kept - 1];
        float chosen_p = smem_cand_prob[kept - 1] / cdf;
        for (int i = 0; i < kept; ++i) {
            acc += smem_cand_prob[i];
            if (u <= acc) { chosen = smem_cand_id[i]; chosen_p = smem_cand_prob[i] / cdf; break; }
        }
        out_token_id[0] = chosen;
        if (out_token_prob != nullptr) out_token_prob[0] = chosen_p;
    }
}

#endif  // __HIP_DEVICE_COMPILE__

// Hardware-Free C++20 Host Emulation (Wave32 DPP butterfly + 2-Launch HC + Sampler)
inline float host_wave32_dpp_sum(const float* vals, int count) {
    float wave_acc[kWaveSize] = {};
    for (int i = 0; i < count; ++i) wave_acc[i & (kWaveSize - 1)] += vals[i];
    for (int stride : {1, 2, 4, 8, 16}) {
        float next_acc[kWaveSize];
        for (int lane = 0; lane < kWaveSize; ++lane) next_acc[lane] = wave_acc[lane] + wave_acc[lane ^ stride];
        std::memcpy(wave_acc, next_acc, sizeof(wave_acc));
    }
    return wave_acc[0];
}

inline void hc4_launch1_pre_rmsnorm_host(
    const float* x_streams, const Hc4Coeffs& c, const float* rms_w,
    float* y_norm, int num_tokens, int hidden_dim, float eps = 1e-6f) {
    std::vector<float> sq(static_cast<size_t>(hidden_dim));
    for (int t = 0; t < num_tokens; ++t) {
        const float* x_tok = x_streams + static_cast<size_t>(t) * kHcStreams * hidden_dim;
        float* y_tok = y_norm + static_cast<size_t>(t) * hidden_dim;
        for (int d = 0; d < hidden_dim; ++d) {
            const float a = c.h_pre[0] * x_tok[0 * hidden_dim + d] + c.h_pre[1] * x_tok[1 * hidden_dim + d] +
                            c.h_pre[2] * x_tok[2 * hidden_dim + d] + c.h_pre[3] * x_tok[3 * hidden_dim + d];
            y_tok[d] = a;
            sq[static_cast<size_t>(d)] = a * a;
        }
        const float inv_rms = 1.0f / std::sqrt(host_wave32_dpp_sum(sq.data(), hidden_dim) / hidden_dim + eps);
        for (int d = 0; d < hidden_dim; ++d) y_tok[d] = y_tok[d] * inv_rms * rms_w[d];
    }
}

inline void hc4_launch2_post_res_mix_host(
    const float* x_streams, const float* sublayer_out, const Hc4Coeffs& c, float* x_next,
    int num_tokens, int hidden_dim, const float* ep_h_pre = nullptr,
    const float* ep_rms_w = nullptr, float* ep_norm_out = nullptr, float eps = 1e-6f) {
    const bool do_ep = (ep_h_pre != nullptr && ep_rms_w != nullptr && ep_norm_out != nullptr);
    std::vector<float> sq(do_ep ? static_cast<size_t>(hidden_dim) : 0U);
    for (int t = 0; t < num_tokens; ++t) {
        const float* x_tok = x_streams + static_cast<size_t>(t) * kHcStreams * hidden_dim;
        float* xn_tok = x_next + static_cast<size_t>(t) * kHcStreams * hidden_dim;
        const float* f_tok = sublayer_out + static_cast<size_t>(t) * hidden_dim;
        for (int d = 0; d < hidden_dim; ++d) {
            const float x0 = x_tok[0 * hidden_dim + d], x1 = x_tok[1 * hidden_dim + d];
            const float x2 = x_tok[2 * hidden_dim + d], x3 = x_tok[3 * hidden_dim + d], fv = f_tok[d];
            float out_s[kHcStreams];
            for (int j = 0; j < kHcStreams; ++j) {
                const float* r = c.h_res + j * kHcStreams;
                out_s[j] = r[0] * x0 + r[1] * x1 + r[2] * x2 + r[3] * x3 + c.h_post[j] * fv;
                xn_tok[j * hidden_dim + d] = out_s[j];
            }
            if (do_ep) {
                const float col = ep_h_pre[0] * out_s[0] + ep_h_pre[1] * out_s[1] +
                                  ep_h_pre[2] * out_s[2] + ep_h_pre[3] * out_s[3];
                ep_norm_out[static_cast<size_t>(t) * hidden_dim + d] = col;
                sq[static_cast<size_t>(d)] = col * col;
            }
        }
        if (do_ep) {
            const float inv_rms = 1.0f / std::sqrt(host_wave32_dpp_sum(sq.data(), hidden_dim) / hidden_dim + eps);
            float* ep_tok = ep_norm_out + static_cast<size_t>(t) * hidden_dim;
            for (int d = 0; d < hidden_dim; ++d) ep_tok[d] = ep_tok[d] * inv_rms * ep_rms_w[d];
        }
    }
}

inline SampleResult wave32_dpp_sample_host(const float* logits, int vocab_size, const SampleParams& params) {
    int32_t best_id = 0;
    float max_logit = logits[0];
    for (int i = 1; i < vocab_size; ++i) {
        if (logits[i] > max_logit) { max_logit = logits[i]; best_id = i; }
    }
    if (params.temperature <= 0.0f) return SampleResult{best_id, 1.0f, 1};
    const float inv_temp = 1.0f / params.temperature;
    std::vector<float> exps(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) exps[static_cast<size_t>(i)] = std::exp((logits[i] - max_logit) * inv_temp);
    const float inv_sum = 1.0f / host_wave32_dpp_sum(exps.data(), vocab_size);
    const float min_p_thresh = (params.min_p > 0.0f) ? (params.min_p * inv_sum) : 0.0f;
    struct Cand { float prob; int32_t id; };
    std::vector<Cand> cands;
    cands.reserve(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        const float p = exps[static_cast<size_t>(i)] * inv_sum;
        if (p >= min_p_thresh || i == best_id) cands.push_back(Cand{p, i});
    }
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        return a.prob != b.prob ? a.prob > b.prob : a.id < b.id;
    });
    if (params.top_k > 0 && params.top_k < static_cast<int>(cands.size())) cands.resize(static_cast<size_t>(params.top_k));
    float cdf = 0.0f;
    size_t kept = 0;
    for (size_t i = 0; i < cands.size(); ++i) {
        cdf += cands[i].prob;
        kept = i + 1;
        if (params.top_p > 0.0f && params.top_p < 1.0f && cdf >= params.top_p) break;
    }
    cands.resize(kept);
    const float u = uniform_open01(params.seed, params.step) * cdf;
    float acc = 0.0f;
    for (const Cand& c : cands) {
        acc += c.prob;
        if (u <= acc) return SampleResult{c.id, c.prob / cdf, static_cast<int32_t>(kept)};
    }
    return SampleResult{cands.back().id, cands.back().prob / cdf, static_cast<int32_t>(kept)};
}

}  // namespace strata::gfx1101
