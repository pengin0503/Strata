// SPDX-License-Identifier: MIT
// Hardware-free HIP/C++20 prototype: shura.cpp / BasinKV Pooled-Only QSA Indexer
// Target: AMD RX 7800 XT (gfx1101, Wave32) | Qwen4-35B-A3B (10 QSA layers, top-2048)
// Footprint: r=4 pooling -> 256 B / 4 tok = 64 B/tok/layer (320 MiB @ 512K x 10 layers)

#pragma once

#ifndef STRATA_RX7800XT_POOLED_QSA_INDEXER
#define STRATA_RX7800XT_POOLED_QSA_INDEXER 0
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__HIP_DEVICE_COMPILE__)
#define STRATA_HD __host__ __device__ __forceinline__
#define STRATA_DEV __device__ __forceinline__
#else
#define STRATA_HD inline
#define STRATA_DEV inline
#endif

#if STRATA_RX7800XT_POOLED_QSA_INDEXER

namespace strata::hip_proto::pooled_qsa {

// 1. Qwen4-35B-A3B & gfx1101 Constants
inline constexpr uint32_t kWaveSize            = 32;
inline constexpr uint32_t kQsaLayers           = 10;     // Full-attention QSA layers
inline constexpr uint32_t kPoolStride          = 4;      // r=4 tokens per pooled block
inline constexpr uint32_t kIndexDim            = 112;    // 7 x 16B coalesced channels
inline constexpr uint32_t kRotaryDim           = 64;     // Partial IMRoPE rotary channels
inline constexpr uint32_t kTopKTokens          = 2048;   // Top-2048 tokens per QSA layer
inline constexpr uint32_t kTopKBlocks          = kTopKTokens / kPoolStride;  // 512 blocks
inline constexpr uint32_t kStage1ShortlistMult = 4;      // Stage-1 shortlist = 2048 blocks
inline constexpr uint32_t kClockCapacity       = 4096;   // Fixed GPU CLOCK working set
inline constexpr uint32_t kRecentRingCapacity  = 64;     // FP16 recent ring buffer
inline constexpr uint32_t kUnpooledBytesPerTok = 512;    // Baseline unpooled entry
inline constexpr uint32_t kPooledBytesPerTok   = 64;     // 8x smaller pooled entry
inline constexpr float    kRmsEps              = 1e-6f;
inline constexpr float    kRopeBase            = 1000000.0f;

// 2. Exact 64 B/tok/layer Pooled Indexer Entry (256 B per r=4 block)
struct alignas(16) PooledQsaBlock4 {
    int8_t   k_mean[kIndexDim];  // 112 B: symmetric INT8 mean-pooled key
    int8_t   k_max[kIndexDim];   // 112 B: symmetric INT8 elementwise max-pooled key
    float    scale_mean;         //   4 B: dequant scale for k_mean
    float    scale_max;          //   4 B: dequant scale for k_max
    float    norm_rms_mean;      //   4 B: mean pre-norm RMS diagnostic
    float    max_l2_norm;        //   4 B: max L2 norm bound
    uint32_t block_id;           //   4 B: token_start / 4
    uint32_t token_count;        //   4 B: valid tokens in block (1..4)
    uint32_t flags;              //   4 B: bit0=valid, bit1=sink
    uint32_t reserved;           //   4 B: 16-byte tail alignment
};

static_assert(sizeof(PooledQsaBlock4) == 256 && alignof(PooledQsaBlock4) == 16,
              "PooledQsaBlock4 must be 256 B (64 B/tok) and 16-byte aligned");
static_assert(sizeof(PooledQsaBlock4) / kPoolStride == kPooledBytesPerTok &&
              kUnpooledBytesPerTok / kPooledBytesPerTok == 8,
              "Must equal 64 B/tok/layer (8x smaller than unpooled)");

constexpr uint64_t pooled_indexer_bytes(uint64_t ctx_tokens, uint32_t layers = kQsaLayers) noexcept {
    return ((ctx_tokens + kPoolStride - 1ULL) / kPoolStride) * sizeof(PooledQsaBlock4) * layers;
}
static_assert(pooled_indexer_bytes(524288ULL, kQsaLayers) == 320ULL * 1024ULL * 1024ULL,
              "512K x 10 layers must equal 320 MiB");

// 3. 16-Byte Coalesced Host Cold KV Fetch Descriptor
struct alignas(16) HostColdKvFetchDesc {
    uint64_t host_va_bytes;   // Pinned host KV byte offset (16B aligned)
    uint32_t block_id;        // Source 4-token block index
    uint32_t dst_slot;        // Destination GPU CLOCK slot index
    uint16_t layer_id;        // QSA layer index [0..9]
    uint16_t byte_len;        // Transfer size in bytes (multiple of 16)
    uint32_t flags;           // bit0=int8_kv, bit1=prefetch
    uint64_t seq_tag;         // Monotonic request tag

    STRATA_HD bool is_coalesced_16b() const noexcept {
        return ((host_va_bytes & 15ULL) == 0ULL) && ((byte_len & 15U) == 0U) && (byte_len > 0U);
    }
};

static_assert(alignof(HostColdKvFetchDesc) == 16 && sizeof(HostColdKvFetchDesc) == 32,
              "HostColdKvFetchDesc must be 16B aligned and 32B");

// 4. Wave32 DPP Reductions (gfx1101 intrinsics + C++20 host fallback)
STRATA_DEV float wave32_dpp_reduce_sum(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    v += __builtin_amdgcn_update_dpp(v, v, 0x101, 0xf, 0xf, true);  // row_xmask:1
    v += __builtin_amdgcn_update_dpp(v, v, 0x102, 0xf, 0xf, true);  // row_xmask:2
    v += __builtin_amdgcn_update_dpp(v, v, 0x104, 0xf, 0xf, true);  // row_xmask:4
    v += __builtin_amdgcn_update_dpp(v, v, 0x108, 0xf, 0xf, true);  // row_xmask:8
    v += __builtin_amdgcn_permlanex16(v, v, 0, 0, false, false);    // swap half-waves
#endif
    return v;
}

STRATA_DEV float wave32_dpp_reduce_max(float v) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    for (int ctrl : {0x101, 0x102, 0x104, 0x108}) {
        const float b = __builtin_amdgcn_update_dpp(v, v, ctrl, 0xf, 0xf, true);
        v = v > b ? v : b;
    }
    const float other = __builtin_amdgcn_permlanex16(v, v, 0, 0, false, false);
    v = v > other ? v : other;
#endif
    return v;
}

// 5. index_k_norm (RMSNorm) + IMRoPE Partial Rotary + r=4 Max/Mean Pooling
STRATA_HD float index_k_norm(const float* in, const float* weight, float* out,
                             uint32_t dim = kIndexDim, float eps = kRmsEps) noexcept {
    float sum_sq = 0.0f;
    for (uint32_t i = 0; i < dim; ++i) sum_sq += in[i] * in[i];
    const float rms = std::sqrt(sum_sq / static_cast<float>(dim) + eps);
    const float inv_rms = 1.0f / rms;
    for (uint32_t i = 0; i < dim; ++i) out[i] = in[i] * inv_rms * (weight ? weight[i] : 1.0f);
    return rms;
}

STRATA_HD void apply_imrope_partial(float* vec, uint32_t pos_t, uint32_t pos_h, uint32_t pos_w,
                                    uint32_t rotary_dim = kRotaryDim, float rope_base = kRopeBase) noexcept {
    const uint32_t axes[3] = {pos_t, pos_h, pos_w};
    for (uint32_t p = 0; p < rotary_dim / 2U; ++p) {
        const float inv_freq = std::pow(rope_base, -static_cast<float>(2U * p) / static_cast<float>(rotary_dim));
        const float angle = static_cast<float>(axes[p % 3U]) * inv_freq;
        const float c = std::cos(angle), s = std::sin(angle);
        const float x0 = vec[2U * p], x1 = vec[2U * p + 1U];
        vec[2U * p]      = x0 * c - x1 * s;
        vec[2U * p + 1U] = x0 * s + x1 * c;
    }
}

STRATA_HD int8_t quantize_sym_i8(float v, float inv_scale) noexcept {
    return static_cast<int8_t>(std::lrintf(std::clamp(v * inv_scale, -127.0f, 127.0f)));
}

STRATA_HD void pool_block4_key(const float* raw_keys, const float* norm_weight,
                               uint32_t token_start, uint32_t count,
                               PooledQsaBlock4& out_block, bool is_sink = false) noexcept {
    const uint32_t n = std::clamp(count, 1U, kPoolStride);
    float mean_buf[kIndexDim]{}, max_buf[kIndexDim], tmp[kIndexDim];
    std::fill(max_buf, max_buf + kIndexDim, -std::numeric_limits<float>::infinity());
    float rms_accum = 0.0f, max_l2 = 0.0f;
    for (uint32_t t = 0; t < n; ++t) {
        const uint32_t pos = token_start + t;
        rms_accum += index_k_norm(raw_keys + t * kIndexDim, norm_weight, tmp);
        apply_imrope_partial(tmp, pos, pos, pos);
        float sq = 0.0f;
        for (uint32_t d = 0; d < kIndexDim; ++d) {
            mean_buf[d] += tmp[d];
            max_buf[d] = std::max(max_buf[d], tmp[d]);
            sq += tmp[d] * tmp[d];
        }
        max_l2 = std::max(max_l2, std::sqrt(sq));
    }
    const float inv_n = 1.0f / static_cast<float>(n);
    float abs_mean = 0.0f, abs_max = 0.0f;
    for (uint32_t d = 0; d < kIndexDim; ++d) {
        mean_buf[d] *= inv_n;
        abs_mean = std::max(abs_mean, std::fabs(mean_buf[d]));
        abs_max  = std::max(abs_max,  std::fabs(max_buf[d]));
    }
    const float s_mean = abs_mean > 0.0f ? (abs_mean / 127.0f) : 1.0f;
    const float s_max  = abs_max  > 0.0f ? (abs_max  / 127.0f) : 1.0f;
    for (uint32_t d = 0; d < kIndexDim; ++d) {
        out_block.k_mean[d] = quantize_sym_i8(mean_buf[d], 1.0f / s_mean);
        out_block.k_max[d]  = quantize_sym_i8(max_buf[d],  1.0f / s_max);
    }
    out_block.scale_mean    = s_mean;
    out_block.scale_max     = s_max;
    out_block.norm_rms_mean = rms_accum * inv_n;
    out_block.max_l2_norm   = max_l2;
    out_block.block_id      = token_start / kPoolStride;
    out_block.token_count   = n;
    out_block.flags         = 1U | (is_sink ? 2U : 0U);
    out_block.reserved      = 0U;
}

// 6. 3-Stage Top-K Block Scorer (top-2048 tokens = 512 blocks)
struct ScoredBlock {
    uint32_t block_id;
    float    score;
};

STRATA_HD float score_block_exact(const float* q, const PooledQsaBlock4& blk,
                                  float max_blend = 0.35f) noexcept {
    float dot_mean = 0.0f, dot_max = 0.0f;
    for (uint32_t d = 0; d < kIndexDim; ++d) {
        dot_mean += q[d] * static_cast<float>(blk.k_mean[d]);
        dot_max  += q[d] * static_cast<float>(blk.k_max[d]);
    }
    return (1.0f - max_blend) * (dot_mean * blk.scale_mean) + max_blend * (dot_max * blk.scale_max);
}

#if defined(__HIP_DEVICE_COMPILE__)
__global__ void pooled_qsa_stage2_score_kernel(const float* __restrict__ q_vec,
                                               const PooledQsaBlock4* __restrict__ blocks,
                                               const uint32_t* __restrict__ cand_ids,
                                               uint32_t num_cands, float max_blend,
                                               float* __restrict__ out_scores) {
    __shared__ __align__(16) float s_q[kIndexDim];
    const uint32_t lane = threadIdx.x & (kWaveSize - 1U);
    for (uint32_t d = threadIdx.x; d < kIndexDim; d += blockDim.x) s_q[d] = q_vec[d];
    __syncthreads();
    const uint32_t wave_global = (blockIdx.x * blockDim.x + threadIdx.x) / kWaveSize;
    if (wave_global >= num_cands) return;
    const PooledQsaBlock4& blk = blocks[cand_ids[wave_global]];
    float acc_mean = 0.0f, acc_max = 0.0f;
    for (uint32_t d = lane; d < kIndexDim; d += kWaveSize) {
        acc_mean += s_q[d] * static_cast<float>(blk.k_mean[d]);
        acc_max  += s_q[d] * static_cast<float>(blk.k_max[d]);
    }
    const float s_mean = wave32_dpp_reduce_sum(acc_mean) * blk.scale_mean;
    const float s_max  = wave32_dpp_reduce_sum(acc_max)  * blk.scale_max;
    if (lane == 0U) out_scores[wave_global] = (1.0f - max_blend) * s_mean + max_blend * s_max;
}
#endif

inline std::vector<ScoredBlock> select_topk_blocks_3stage(const float* q,
                                                          const PooledQsaBlock4* blocks,
                                                          uint32_t num_blocks,
                                                          uint32_t top_k_blocks = kTopKBlocks,
                                                          float max_blend = 0.35f) {
    if (num_blocks == 0U || top_k_blocks == 0U) return {};
    const uint32_t k_out = std::min(num_blocks, top_k_blocks);
    const uint32_t shortlist_k = std::min(num_blocks, k_out * kStage1ShortlistMult);

    // Stage 1: Coarse INT8 query-key dot screen (shortlist 4x top-K)
    float q_abs = 0.0f;
    for (uint32_t d = 0; d < kIndexDim; ++d) q_abs = std::max(q_abs, std::fabs(q[d]));
    const float q_scale = q_abs > 0.0f ? (q_abs / 127.0f) : 1.0f;
    int8_t q_i8[kIndexDim];
    for (uint32_t d = 0; d < kIndexDim; ++d) q_i8[d] = quantize_sym_i8(q[d], 1.0f / q_scale);

    std::vector<ScoredBlock> stage1(num_blocks);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        int32_t im = 0, ix = 0;
        for (uint32_t d = 0; d < kIndexDim; ++d) {
            im += static_cast<int32_t>(q_i8[d]) * static_cast<int32_t>(blocks[b].k_mean[d]);
            ix += static_cast<int32_t>(q_i8[d]) * static_cast<int32_t>(blocks[b].k_max[d]);
        }
        stage1[b] = {b, q_scale * ((1.0f - max_blend) * im * blocks[b].scale_mean +
                                   max_blend * ix * blocks[b].scale_max)};
    }
    auto cmp_desc = [](const ScoredBlock& a, const ScoredBlock& b) {
        return (a.score != b.score) ? (a.score > b.score) : (a.block_id < b.block_id);
    };
    if (shortlist_k < num_blocks) {
        std::nth_element(stage1.begin(), stage1.begin() + shortlist_k, stage1.end(), cmp_desc);
        stage1.resize(shortlist_k);
    }

    // Stage 2: Exact FP32-query x dequantized pooled block score
    for (auto& cand : stage1) {
        const uint32_t idx = cand.block_id;
        cand.block_id = blocks[idx].block_id;
        cand.score = score_block_exact(q, blocks[idx], max_blend);
    }

    // Stage 3: Final top-K (512 blocks = 2048 tokens) sorted descending
    if (k_out < stage1.size()) {
        std::nth_element(stage1.begin(), stage1.begin() + k_out, stage1.end(), cmp_desc);
        stage1.resize(k_out);
    }
    std::sort(stage1.begin(), stage1.end(), cmp_desc);
    return stage1;
}

// 7. Fixed GPU CLOCK Working Set (4096 CLOCK + 64 FP16 Recent Ring)
struct ClockSlot {
    uint32_t token_id = 0xFFFFFFFFU;
    uint8_t  ref_bit = 0, valid = 0, pinned = 0, pad = 0;
};

struct ClockWorkingSet {
    std::array<ClockSlot, kClockCapacity>     clock_slots{};
    std::array<uint32_t, kRecentRingCapacity> recent_ring{};
    uint32_t clock_hand = 0, clock_live = 0, recent_head = 0, recent_count = 0;
    uint64_t hits = 0, misses = 0, evictions = 0;

    ClockWorkingSet() { recent_ring.fill(0xFFFFFFFFU); }

    bool in_recent_ring(uint32_t tok) const noexcept {
        for (uint32_t i = 0; i < recent_count; ++i) if (recent_ring[i] == tok) return true;
        return false;
    }

    int32_t find_clock_slot(uint32_t tok) const noexcept {
        for (uint32_t i = 0; i < kClockCapacity; ++i)
            if (clock_slots[i].valid && clock_slots[i].token_id == tok) return static_cast<int32_t>(i);
        return -1;
    }

    uint32_t admit_clock_only(uint32_t tok, bool pin = false, uint32_t* evicted_out = nullptr) noexcept {
        if (const int32_t existing = find_clock_slot(tok); existing >= 0) {
            clock_slots[existing].ref_bit = 1;
            if (pin) clock_slots[existing].pinned = 1;
            return static_cast<uint32_t>(existing);
        }
        for (uint32_t scanned = 0; scanned < kClockCapacity * 2U; ++scanned) {
            ClockSlot& s = clock_slots[clock_hand];
            const uint32_t idx = clock_hand;
            clock_hand = (clock_hand + 1U) % kClockCapacity;
            if (!s.valid) {
                s = {tok, 1, 1, static_cast<uint8_t>(pin ? 1 : 0), 0};
                ++clock_live;
                return idx;
            }
            if (s.pinned) continue;
            if (s.ref_bit) { s.ref_bit = 0; continue; }
            if (evicted_out) *evicted_out = s.token_id;
            ++evictions;
            s = {tok, 1, 1, static_cast<uint8_t>(pin ? 1 : 0), 0};
            return idx;
        }
        return 0xFFFFFFFFU;
    }

    uint32_t push_recent_fp16(uint32_t tok, uint32_t* evicted_from_clock = nullptr) noexcept {
        uint32_t graduated = 0xFFFFFFFFU;
        if (recent_count == kRecentRingCapacity) {
            graduated = recent_ring[recent_head];
            admit_clock_only(graduated, false, evicted_from_clock);
        } else {
            ++recent_count;
        }
        recent_ring[recent_head] = tok;
        recent_head = (recent_head + 1U) % kRecentRingCapacity;
        return graduated;
    }

    bool touch_or_admit(uint32_t tok, uint32_t* dst_slot_out = nullptr, uint32_t* evicted_out = nullptr) noexcept {
        if (in_recent_ring(tok)) {
            ++hits;
            if (dst_slot_out) *dst_slot_out = 0xFFFFFFFFU;
            return true;
        }
        if (const int32_t idx = find_clock_slot(tok); idx >= 0) {
            clock_slots[idx].ref_bit = 1;
            ++hits;
            if (dst_slot_out) *dst_slot_out = static_cast<uint32_t>(idx);
            return true;
        }
        ++misses;
        const uint32_t slot = admit_clock_only(tok, false, evicted_out);
        if (dst_slot_out) *dst_slot_out = slot;
        return false;
    }
};

}  // namespace strata::hip_proto::pooled_qsa

#endif  // STRATA_RX7800XT_POOLED_QSA_INDEXER
