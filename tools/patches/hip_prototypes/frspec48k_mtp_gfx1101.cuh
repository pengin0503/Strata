// Hardware-free HIP / C++20 prototype for AMD RX 7800 XT (gfx1101):
//   - FR-Spec 48K MALL-resident draft LM-head (49,152 IDs, 56.625 MiB < 64 MiB MALL)
//   - e45bb952 MTP zero-copy QSA top-2048 block index_share across verify width T=1..6
//   - CurveK/EVICT 448 B warm-state verify_lut_ms[4][7] ABI (tools/spec_curvek_sam.py)
//   - Wave32 DPP reduction & strict __shared__ __align__(16) gfx1101 hygiene
#pragma once

#ifndef STRATA_RX7800XT_FRSPEC48K_MTP
#define STRATA_RX7800XT_FRSPEC48K_MTP 0
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__
#define STRATA_DEV __device__
#define STRATA_GLOBAL __global__
#define STRATA_FORCEINLINE __forceinline__
#else
#define STRATA_HD
#define STRATA_DEV
#define STRATA_GLOBAL
#define STRATA_FORCEINLINE inline
#ifndef __align__
#define __align__(n) alignas(n)
#endif
#endif

namespace strata::rx7800xt::frspec48k {

// 1. Exact RX 7800 XT (gfx1101) / Qwen4 / FR-Spec 48K / CurveK Constants
inline constexpr uint32_t QWEN4_FULL_VOCAB      = 248320u;
inline constexpr uint32_t FRSPEC_48K_VOCAB      = 49152u;
inline constexpr uint32_t Q4K_ROW_BYTES         = 1208u;
inline constexpr uint64_t RX7800XT_MALL_BYTES   = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t FRSPEC_48K_MALL_BYTES =
    static_cast<uint64_t>(FRSPEC_48K_VOCAB) * static_cast<uint64_t>(Q4K_ROW_BYTES);

// 49,152 * 1,208 = 59,375,616 B = 56.625 MiB < 64 MiB Infinity Cache (MALL)
static_assert(FRSPEC_48K_VOCAB * Q4K_ROW_BYTES < 64u * 1024u * 1024u,
              "FR-Spec 48K draft LM-head (56.625 MiB) must fit inside 64 MiB MALL");
static_assert(FRSPEC_48K_MALL_BYTES == 59375616ULL,
              "FR-Spec 48K footprint must equal 59,375,616 bytes (56.625 MiB)");
static_assert(FRSPEC_48K_VOCAB < QWEN4_FULL_VOCAB,
              "FR-Spec 48K draft vocab must be a strict subset of Qwen4 full vocab");

inline constexpr uint32_t CURVEK_CTX_BUCKETS    = 4u;
inline constexpr uint32_t CURVEK_LUT_WIDTH      = 7u;  // T in {0..6}, active T=1..6
inline constexpr uint32_t CURVEK_MAX_K          = 5u;
inline constexpr uint32_t WAVE32_SIZE           = 32u;
inline constexpr uint32_t QK_K                  = 256u;
inline constexpr uint32_t MTP_QSA_TOP_K_BLOCKS  = 2048u;
inline constexpr uint32_t MTP_MIN_VERIFY_WIDTH  = 1u;
inline constexpr uint32_t MTP_MAX_VERIFY_WIDTH  = 6u;

// 2. CurveK/EVICT 448 B Warm-State Binary ABI (matches tools/spec_curvek_sam.py)
struct alignas(8) CurveKWarmStateLut {
    double verify_lut_ms[CURVEK_CTX_BUCKETS][CURVEK_LUT_WIDTH];
    double lut_samples[CURVEK_CTX_BUCKETS][CURVEK_LUT_WIDTH];
};

static_assert(sizeof(CurveKWarmStateLut) == 448,
              "CurveKWarmStateLut must be exactly 448 bytes (<28d28d>)");
static_assert(std::is_trivially_copyable_v<CurveKWarmStateLut>,
              "CurveKWarmStateLut must be trivially copyable for binary ABI");
static_assert(offsetof(CurveKWarmStateLut, verify_lut_ms) == 0);
static_assert(offsetof(CurveKWarmStateLut, lut_samples) == 224);

STRATA_HD STRATA_FORCEINLINE void curvek_lut_to_bytes(
    const CurveKWarmStateLut& lut, uint8_t out_bytes[448]) {
    std::memcpy(out_bytes, &lut, sizeof(CurveKWarmStateLut));
}

STRATA_HD STRATA_FORCEINLINE void curvek_lut_from_bytes(
    const uint8_t in_bytes[448], CurveKWarmStateLut& out_lut) {
    std::memcpy(&out_lut, in_bytes, sizeof(CurveKWarmStateLut));
}

// 7-element Pool Adjacent Violators (PAV) isotonic regression on T=1..6
STRATA_HD STRATA_FORCEINLINE void curvek_pav_nondecreasing_tail(double row[CURVEK_LUT_WIDTH]) {
    double block_sum[CURVEK_LUT_WIDTH - 1];
    int block_cnt[CURVEK_LUT_WIDTH - 1];
    int n_blocks = 0;
    for (uint32_t i = 1; i < CURVEK_LUT_WIDTH; ++i) {
        block_sum[n_blocks] = row[i];
        block_cnt[n_blocks] = 1;
        ++n_blocks;
        while (n_blocks >= 2) {
            const double prev_avg = block_sum[n_blocks - 2] / static_cast<double>(block_cnt[n_blocks - 2]);
            const double curr_avg = block_sum[n_blocks - 1] / static_cast<double>(block_cnt[n_blocks - 1]);
            if (prev_avg > curr_avg) {
                block_sum[n_blocks - 2] += block_sum[n_blocks - 1];
                block_cnt[n_blocks - 2] += block_cnt[n_blocks - 1];
                --n_blocks;
            } else {
                break;
            }
        }
    }
    row[0] = 0.0;
    uint32_t dst = 1;
    for (int b = 0; b < n_blocks; ++b) {
        const double avg = block_sum[b] / static_cast<double>(block_cnt[b]);
        for (int c = 0; c < block_cnt[b]; ++c) row[dst++] = avg;
    }
}

STRATA_HD STRATA_FORCEINLINE double curvek_update_verify_lut(
    CurveKWarmStateLut& lut, uint32_t ctx_bucket, uint32_t verify_width, double measured_ms,
    double ema_alpha = 0.15, double clip_fraction = 0.25, double huber_delta_fraction = 0.10) {
    if (ctx_bucket >= CURVEK_CTX_BUCKETS || verify_width < 1u || verify_width >= CURVEK_LUT_WIDTH) {
        return 0.0;
    }
    const double cur = lut.verify_lut_ms[ctx_bucket][verify_width];
    const double lo = cur * (1.0 - clip_fraction), hi = cur * (1.0 + clip_fraction);
    const double clipped = (measured_ms < lo) ? lo : ((measured_ms > hi) ? hi : measured_ms);
    const double residual = clipped - cur;
    const double delta = (cur * huber_delta_fraction > 1e-6) ? (cur * huber_delta_fraction) : 1e-6;
    const double huber_step =
        (std::fabs(residual) <= delta) ? residual : std::copysign(delta, residual);
    lut.verify_lut_ms[ctx_bucket][verify_width] = cur + ema_alpha * huber_step;
    curvek_pav_nondecreasing_tail(lut.verify_lut_ms[ctx_bucket]);
    lut.lut_samples[ctx_bucket][verify_width] += 1.0;
    return lut.verify_lut_ms[ctx_bucket][verify_width];
}

// 3. Q4_K Super-Block Layout & Wave32 DPP Reduction Primitives
struct Q4KSuperBlock {
    uint16_t d;           // IEEE-754 fp16 super-block scale
    uint16_t dmin;        // IEEE-754 fp16 super-block min
    uint8_t  scales[12];  // 8x 6-bit packed scales & mins
    uint8_t  qs[128];     // 256x 4-bit quantized weights
};
static_assert(sizeof(Q4KSuperBlock) == 144, "GGML Q4_K super-block must be 144 bytes");

STRATA_HD STRATA_FORCEINLINE float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant, e = 127u - 14u;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            bits = sign | (e << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

STRATA_HD STRATA_FORCEINLINE void unpack_q4k_scale_min(
    uint32_t j, const uint8_t scales[12], uint8_t& sc, uint8_t& m) {
    if (j < 4u) {
        sc = static_cast<uint8_t>(scales[j] & 63u);
        m  = static_cast<uint8_t>(scales[j + 4u] & 63u);
    } else {
        sc = static_cast<uint8_t>((scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6) << 4));
        m  = static_cast<uint8_t>((scales[j + 4u] >> 4)    | ((scales[j] >> 6) << 4));
    }
}

// Each Wave32 lane (0..31) accumulates 8 weights (1 per 32-weight sub-block)
STRATA_HD STRATA_FORCEINLINE float q4k_dot_block_lane(
    const Q4KSuperBlock& blk, const float* x_block, uint32_t lane) {
    const float d = fp16_to_fp32(blk.d), dmin = fp16_to_fp32(blk.dmin);
    float acc = 0.0f;
    for (uint32_t g = 0u; g < 4u; ++g) {
        uint8_t sc0 = 0u, m0 = 0u, sc1 = 0u, m1 = 0u;
        unpack_q4k_scale_min(2u * g, blk.scales, sc0, m0);
        unpack_q4k_scale_min(2u * g + 1u, blk.scales, sc1, m1);
        const uint8_t qbyte = blk.qs[g * 32u + lane];
        const float w_lo = (d * static_cast<float>(sc0)) * static_cast<float>(qbyte & 0x0Fu)
                         - (dmin * static_cast<float>(m0));
        const float w_hi = (d * static_cast<float>(sc1)) * static_cast<float>(qbyte >> 4)
                         - (dmin * static_cast<float>(m1));
        acc += w_lo * x_block[g * 64u + lane] + w_hi * x_block[g * 64u + 32u + lane];
    }
    return acc;
}

#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN__)
STRATA_DEV STRATA_FORCEINLINE float dpp_xor_f32(float v, int dpp_ctrl) {
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t shuf = __builtin_amdgcn_mov_dpp(bits, dpp_ctrl, 0xF, 0xF, true);
    float out = 0.0f;
    std::memcpy(&out, &shuf, sizeof(out));
    return out;
}

// gfx1101 Wave32 DPP butterfly reduction: row_xmask:1,2,4,8 + v_permlanex16_b32
STRATA_DEV STRATA_FORCEINLINE float wave32_dpp_reduce_sum(float v) {
    v += dpp_xor_f32(v, 0x101);
    v += dpp_xor_f32(v, 0x102);
    v += dpp_xor_f32(v, 0x104);
    v += dpp_xor_f32(v, 0x108);
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t hi16 = __builtin_amdgcn_permlanex16(bits, bits, 0u, 0u, false, false);
    float partner = 0.0f;
    std::memcpy(&partner, &hi16, sizeof(partner));
    return v + partner;
}
#endif

// Deterministic host-side Wave32 DPP butterfly reduction (exact XOR 1,2,4,8,16 order)
STRATA_HD STRATA_FORCEINLINE float wave32_dpp_reduce_sum_host(const float lanes[WAVE32_SIZE]) {
    float buf[WAVE32_SIZE];
    for (uint32_t i = 0u; i < WAVE32_SIZE; ++i) buf[i] = lanes[i];
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        float next[WAVE32_SIZE];
        for (uint32_t i = 0u; i < WAVE32_SIZE; ++i) next[i] = buf[i] + buf[i ^ mask];
        for (uint32_t i = 0u; i < WAVE32_SIZE; ++i) buf[i] = next[i];
    }
    return buf[0];
}

// 4. e45bb952 MTP Zero-Copy QSA Top-2048 Block Index Sharing (T = 1..6)
struct MtpIndexShareView {
    const uint32_t* topk_block_indices = nullptr;
    uint32_t num_indices = 0u, num_layers = 0u, kv_seq_len = 0u;
    uint32_t verify_width = 1u, step_slot = 0u;
    uint64_t generation_epoch = 0u;

    STRATA_HD STRATA_FORCEINLINE bool valid() const {
        return topk_block_indices != nullptr &&
               num_indices > 0u && num_indices <= MTP_QSA_TOP_K_BLOCKS &&
               verify_width >= MTP_MIN_VERIFY_WIDTH && verify_width <= MTP_MAX_VERIFY_WIDTH &&
               step_slot < verify_width;
    }
};

struct MtpIndexShareHandle {
    const uint32_t* topk_block_indices = nullptr;  // Non-owning device/host pointer
    uint32_t num_indices = 0u, num_layers = 0u, kv_seq_len = 0u;
    uint64_t generation_epoch = 0u;
    uint32_t active_verify_width = 1u, zero_copy_shares = 0u;

    STRATA_HD STRATA_FORCEINLINE bool bind_draft_indices(
        const uint32_t* indices_ptr, uint32_t count,
        uint32_t layers, uint32_t kv_len, uint64_t epoch) {
        if (indices_ptr == nullptr || count == 0u || count > MTP_QSA_TOP_K_BLOCKS) return false;
        topk_block_indices = indices_ptr;
        num_indices = count;
        num_layers = layers;
        kv_seq_len = kv_len;
        generation_epoch = epoch;
        active_verify_width = 1u;
        zero_copy_shares = 0u;
        return true;
    }

    STRATA_HD STRATA_FORCEINLINE MtpIndexShareView share_for_verify_step(
        uint32_t verify_width_t, uint32_t step_slot) {
        MtpIndexShareView view{};
        if (topk_block_indices == nullptr || verify_width_t < MTP_MIN_VERIFY_WIDTH ||
            verify_width_t > MTP_MAX_VERIFY_WIDTH || step_slot >= verify_width_t) {
            return view;
        }
        active_verify_width = verify_width_t;
        ++zero_copy_shares;
        view = {topk_block_indices, num_indices, num_layers, kv_seq_len,
                verify_width_t, step_slot, generation_epoch};
        return view;
    }
};

// 5. Row-Indexed FR-Spec 48K Draft LM-Head GEMV + Qwen4 Token ID Remapping
struct DraftArgmaxResult {
    uint32_t draft_idx = 0u;
    uint32_t full_token_id = 0u;
    float    logit = -std::numeric_limits<float>::infinity();
};

#if STRATA_RX7800XT_FRSPEC48K_MTP

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
// 1 workgroup = 4 waves (128 threads) = 4 draft vocab rows per workgroup
STRATA_GLOBAL void frspec48k_q4k_lm_head_wave32_kernel(
    const Q4KSuperBlock* __restrict__ lm_head_weights,
    const uint32_t*      __restrict__ draft_vocab_map,  // draft_vocab_48k.bin (nullptr if pre-packed)
    const float*         __restrict__ hidden_state,
    float*               __restrict__ draft_logits,
    uint32_t n_draft_rows, uint32_t blocks_per_row) {
    __shared__ __align__(16) float s_x_tile[QK_K];
    __shared__ __align__(16) float s_wave_out[4];

    const uint32_t tid = threadIdx.x, wave_id = tid / WAVE32_SIZE, lane = tid % WAVE32_SIZE;
    const uint32_t draft_row = blockIdx.x * 4u + wave_id;
    const bool active = (draft_row < n_draft_rows);
    const uint32_t weight_row =
        active ? (draft_vocab_map ? draft_vocab_map[draft_row] : draft_row) : 0u;

    float lane_sum = 0.0f;
    for (uint32_t b = 0u; b < blocks_per_row; ++b) {
        const uint32_t base = b * QK_K;
        for (uint32_t i = tid; i < QK_K; i += blockDim.x) s_x_tile[i] = hidden_state[base + i];
        __syncthreads();
        if (active) {
            lane_sum += q4k_dot_block_lane(
                lm_head_weights[static_cast<size_t>(weight_row) * blocks_per_row + b], s_x_tile, lane);
        }
        __syncthreads();
    }
    if (active) {
        const float row_dot = wave32_dpp_reduce_sum(lane_sum);
        if (lane == 0u) {
            s_wave_out[wave_id] = row_dot;
            draft_logits[draft_row] = s_wave_out[wave_id];
        }
    }
}
#endif

inline void frspec48k_q4k_gemv_host(
    const Q4KSuperBlock* lm_head_weights, const uint32_t* draft_vocab_map,
    const float* hidden_state, float* draft_logits,
    uint32_t n_draft_rows, uint32_t blocks_per_row) {
    for (uint32_t r = 0u; r < n_draft_rows; ++r) {
        const uint32_t weight_row = draft_vocab_map ? draft_vocab_map[r] : r;
        float lanes[WAVE32_SIZE] = {};
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const Q4KSuperBlock& blk =
                lm_head_weights[static_cast<size_t>(weight_row) * blocks_per_row + b];
            const float* x_blk = hidden_state + static_cast<size_t>(b) * QK_K;
            for (uint32_t lane = 0u; lane < WAVE32_SIZE; ++lane) {
                lanes[lane] += q4k_dot_block_lane(blk, x_blk, lane);
            }
        }
        draft_logits[r] = wave32_dpp_reduce_sum_host(lanes);
    }
}

inline DraftArgmaxResult frspec48k_argmax_remap(
    const float* draft_logits, const uint32_t* draft_vocab_map, uint32_t n_draft_rows) {
    DraftArgmaxResult res{};
    for (uint32_t i = 0u; i < n_draft_rows; ++i) {
        if (draft_logits[i] > res.logit) {
            res.logit = draft_logits[i];
            res.draft_idx = i;
            res.full_token_id = draft_vocab_map ? draft_vocab_map[i] : i;
        }
    }
    return res;
}

#endif  // STRATA_RX7800XT_FRSPEC48K_MTP

}  // namespace strata::rx7800xt::frspec48k
