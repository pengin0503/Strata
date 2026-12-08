#pragma once
// Hardware-free HIP/C++20 prototype for vLLM Octave KV (octave_k3v4, 248 B/slot)
// Target: AMD Radeon RX 7800 XT (gfx1101, RDNA 3, Wave32)
// Model:  Qwen4-35B-A3B (head_dim=256: 64 rotary + 192 non-rotary)

#ifndef STRATA_RX7800XT_OCTAVE_K3V4
#define STRATA_RX7800XT_OCTAVE_K3V4 0
#endif

#include <bit>
#include <cmath>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__
#define STRATA_FINL __forceinline__
#else
#define STRATA_HD
#define STRATA_FINL inline
#endif

namespace strata::octave_k3v4 {

inline constexpr int kHeadDim = 256;
inline constexpr int kRotaryDims = 64;
inline constexpr int kNonRotaryDims = 192;
inline constexpr int kBlockDims = 64;
inline constexpr int kNumBlocks = 4;
inline constexpr int kWaveSize = 32;
inline constexpr int kMaxMtpTokens = 6;
inline constexpr std::size_t kSlotBytes = 248;
inline constexpr std::size_t kFp16SlotBytes = 2 * kHeadDim * sizeof(uint16_t);  // 1024 B

// 8-level (3-bit) & 16-level (4-bit) symmetric Lloyd-Max codebooks for N(0, 1).
inline constexpr float kLut3One = 58.0f;
inline constexpr int8_t kLut3Int8[8] = {-125, -78, -44, -14, 14, 44, 78, 125};
inline constexpr float kLut3Norm[8] = {
    -125.0f / 58.0f, -78.0f / 58.0f, -44.0f / 58.0f, -14.0f / 58.0f,
      14.0f / 58.0f,  44.0f / 58.0f,  78.0f / 58.0f, 125.0f / 58.0f};

inline constexpr float kLut4One = 46.0f;
inline constexpr int8_t kLut4Int8[16] = {
    -126, -95, -74, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 74, 95, 126};
inline constexpr float kLut4Norm[16] = {
    -126.0f / 46.0f, -95.0f / 46.0f, -74.0f / 46.0f, -58.0f / 46.0f,
     -43.0f / 46.0f, -30.0f / 46.0f, -18.0f / 46.0f,  -6.0f / 46.0f,
       6.0f / 46.0f,  18.0f / 46.0f,  30.0f / 46.0f,  43.0f / 46.0f,
      58.0f / 46.0f,  74.0f / 46.0f,  95.0f / 46.0f, 126.0f / 46.0f};

constexpr uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) {
    return (static_cast<uint32_t>(static_cast<uint8_t>(b0))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

inline constexpr uint32_t kLut3Lo  = pack_i8x4(kLut3Int8[0],  kLut3Int8[1],  kLut3Int8[2],  kLut3Int8[3]);
inline constexpr uint32_t kLut3Hi  = pack_i8x4(kLut3Int8[4],  kLut3Int8[5],  kLut3Int8[6],  kLut3Int8[7]);
inline constexpr uint32_t kLut4Lo0 = pack_i8x4(kLut4Int8[0],  kLut4Int8[1],  kLut4Int8[2],  kLut4Int8[3]);
inline constexpr uint32_t kLut4Hi0 = pack_i8x4(kLut4Int8[4],  kLut4Int8[5],  kLut4Int8[6],  kLut4Int8[7]);
inline constexpr uint32_t kLut4Lo1 = pack_i8x4(kLut4Int8[8],  kLut4Int8[9],  kLut4Int8[10], kLut4Int8[11]);
inline constexpr uint32_t kLut4Hi1 = pack_i8x4(kLut4Int8[12], kLut4Int8[13], kLut4Int8[14], kLut4Int8[15]);

// Exact 248 B/slot packed layout (zero padding, 8-byte multiple):
//   k_rope_q4[8]     ( 32 B): 64 rotary K dims @ 4-bit
//   k_nope_q3_lo[12] ( 48 B): 192 non-rotary K dims, 2-bit low plane
//   k_nope_q3_hi[6]  ( 24 B): 192 non-rotary K dims, 1-bit high plane
//   v_q4[32]         (128 B): 256 V dims @ 4-bit
//   k_scales[4]      (  8 B): 4 blocked FP16 K scales (1 RoPE + 3 NoPE)
//   v_scales[4]      (  8 B): 4 blocked FP16 V scales (4 x 64-dim blocks)
struct OctaveK3V4Slot {
    uint32_t k_rope_q4[8];
    uint32_t k_nope_q3_lo[12];
    uint32_t k_nope_q3_hi[6];
    uint32_t v_q4[32];
    uint16_t k_scales[4];
    uint16_t v_scales[4];
};
static_assert(sizeof(OctaveK3V4Slot) == kSlotBytes, "OctaveK3V4Slot must be exactly 248 bytes");
static_assert(alignof(OctaveK3V4Slot) == 4, "OctaveK3V4Slot must be 4-byte aligned");

// Bit-exact C++20 host fallback for AMDGPU v_perm_b32(src0, src1, selector).
STRATA_HD STRATA_FINL uint32_t host_v_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
    const uint64_t table = (static_cast<uint64_t>(src0) << 32) | static_cast<uint64_t>(src1);
    uint32_t out = 0;
    for (int lane = 0; lane < 4; ++lane) {
        const uint32_t idx = (sel >> (8 * lane)) & 0xFFu;
        uint32_t b = 0xFFu;
        if (idx < 8u)       b = static_cast<uint32_t>((table >> (8u * idx)) & 0xFFu);
        else if (idx == 8u) b = (src1 & 0x00008000u) ? 0xFFu : 0x00u;
        else if (idx == 9u) b = (src1 & 0x80000000u) ? 0xFFu : 0x00u;
        else if (idx == 10u) b = (src0 & 0x00008000u) ? 0xFFu : 0x00u;
        else if (idx == 11u) b = (src0 & 0x80000000u) ? 0xFFu : 0x00u;
        else if (idx == 12u) b = 0x00u;
        out |= (b << (8 * lane));
    }
    return out;
}

STRATA_HD STRATA_FINL uint32_t v_perm_b32_u32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_perm(src0, src1, sel);
#else
    return host_v_perm_b32(src0, src1, sel);
#endif
}

STRATA_HD STRATA_FINL uint32_t unpack_q3_x4(uint32_t sel_4) {
    return v_perm_b32_u32(kLut3Hi, kLut3Lo, sel_4 & 0x07070707u);
}

STRATA_HD STRATA_FINL uint32_t unpack_q4_x4(uint32_t sel_4) {
    const uint32_t lo_idx = sel_4 & 0x07070707u;
    const uint32_t lo_val = v_perm_b32_u32(kLut4Hi0, kLut4Lo0, lo_idx);
    const uint32_t hi_val = v_perm_b32_u32(kLut4Hi1, kLut4Lo1, lo_idx);
    const uint32_t mask = ((sel_4 >> 3) & 0x01010101u) * 0xFFu;
    return (lo_val & ~mask) | (hi_val & mask);
}

STRATA_HD STRATA_FINL uint16_t fp32_to_fp16(float f) {
    const uint32_t x = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (x >> 16) & 0x8000u, exp = (x >> 23) & 0xFFu, mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    const int ub = static_cast<int>(exp) - 127;
    if (ub > 15) return static_cast<uint16_t>(sign | 0x7BFFu);
    if (ub < -14) {
        if (ub < -24) return static_cast<uint16_t>(sign);
        return static_cast<uint16_t>(sign | ((mant | 0x00800000u) >> static_cast<uint32_t>(-1 - ub)));
    }
    return static_cast<uint16_t>(sign | ((static_cast<uint32_t>(ub + 15) << 10) + ((mant + 0x1000u) >> 13)));
}

STRATA_HD STRATA_FINL float fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x03FFu;
    if (exp == 0u) {
        if (mant == 0u) return std::bit_cast<float>(sign);
        uint32_t m = mant;
        int e = -14;
        while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
        return std::bit_cast<float>(sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03FFu) << 13));
    }
    if (exp == 31u) return std::bit_cast<float>(sign | 0x7F800000u | (mant << 13));
    return std::bit_cast<float>(sign | ((exp + 112u) << 23) | (mant << 13));
}

STRATA_HD STRATA_FINL float block_sign(int block_id, int idx) {
    uint32_t h = static_cast<uint32_t>(block_id * 64 + idx) * 2654435761u ^ 0x9E3779B9u;
    return ((h ^ (h >> 16)) & 1u) ? -1.0f : 1.0f;
}

STRATA_HD STRATA_FINL void fwht_64_inplace(float v[64]) {
    for (int len = 1; len < 64; len <<= 1) {
        for (int i = 0; i < 64; i += (len << 1)) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 64; ++i) v[i] *= 0.125f;
}

STRATA_HD STRATA_FINL void rotate_block_64(const float* in, float out[64], int block_id) {
    for (int i = 0; i < 64; ++i) out[i] = in[i] * block_sign(block_id, i);
    fwht_64_inplace(out);
}

STRATA_HD STRATA_FINL void unrotate_block_64(const float* in, float out[64], int block_id) {
    for (int i = 0; i < 64; ++i) out[i] = in[i];
    fwht_64_inplace(out);
    for (int i = 0; i < 64; ++i) out[i] *= block_sign(block_id, i);
}

STRATA_HD STRATA_FINL uint8_t nearest_code(float val, const float* lut, int levels) {
    uint8_t best = 0;
    float best_err = std::fabs(val - lut[0]);
    for (int c = 1; c < levels; ++c) {
        const float err = std::fabs(val - lut[c]);
        if (err < best_err) { best_err = err; best = static_cast<uint8_t>(c); }
    }
    return best;
}

// Inner-product-preserving scale: guarantees x . (scale * c) = |x|^2 (falls back to (x.c)/(c.c)).
STRATA_HD STRATA_FINL float compute_ip_preserving_scale(
    const float x[64], const uint8_t codes[64], const float* lut) {
    float x_dot_x = 0.0f, x_dot_c = 0.0f, c_dot_c = 0.0f;
    for (int i = 0; i < 64; ++i) {
        const float ci = lut[codes[i]];
        x_dot_x += x[i] * x[i];
        x_dot_c += x[i] * ci;
        c_dot_c += ci * ci;
    }
    if (x_dot_c > 1e-12f) return x_dot_x / x_dot_c;
    return (c_dot_c > 1e-12f) ? (x_dot_c / c_dot_c) : 0.0f;
}

STRATA_HD STRATA_FINL void pack_q4_block_64(const float rot[64], uint32_t out_w[8], uint16_t& out_scale) {
    float sum_sq = 0.0f;
    for (int i = 0; i < 64; ++i) sum_sq += rot[i] * rot[i];
    const float rms = std::sqrt(sum_sq / 64.0f), inv_rms = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
    uint8_t codes[64];
    for (int i = 0; i < 64; ++i) codes[i] = nearest_code(rot[i] * inv_rms, kLut4Norm, 16);
    out_scale = fp32_to_fp16(compute_ip_preserving_scale(rot, codes, kLut4Norm));
    for (int w = 0; w < 8; ++w) {
        uint32_t p = 0;
        for (int b = 0; b < 4; ++b)
            p |= (((codes[w * 8 + b] & 0xFu) | ((codes[w * 8 + b + 4] & 0xFu) << 4)) << (8 * b));
        out_w[w] = p;
    }
}

STRATA_HD STRATA_FINL void pack_q3_block_64(
    const float rot[64], uint32_t lo_w[4], uint32_t hi_w[2], uint16_t& out_scale) {
    float sum_sq = 0.0f;
    for (int i = 0; i < 64; ++i) sum_sq += rot[i] * rot[i];
    const float rms = std::sqrt(sum_sq / 64.0f), inv_rms = (rms > 1e-12f) ? (1.0f / rms) : 0.0f;
    uint8_t codes[64];
    for (int i = 0; i < 64; ++i) codes[i] = nearest_code(rot[i] * inv_rms, kLut3Norm, 8);
    out_scale = fp32_to_fp16(compute_ip_preserving_scale(rot, codes, kLut3Norm));
    for (int w = 0; w < 4; ++w) {
        uint32_t p = 0;
        for (int g = 0; g < 4; ++g)
            for (int b = 0; b < 4; ++b)
                p |= ((codes[w * 16 + g * 4 + b] & 0x3u) << (8 * b + 2 * g));
        lo_w[w] = p;
    }
    for (int w = 0; w < 2; ++w) {
        uint32_t p = 0;
        for (int g = 0; g < 8; ++g)
            for (int b = 0; b < 4; ++b)
                p |= (((codes[w * 32 + g * 4 + b] >> 2) & 0x1u) << (8 * b + g));
        hi_w[w] = p;
    }
}

STRATA_HD inline void pack_slot(const float* k_in, const float* v_in, OctaveK3V4Slot& slot) {
    float rot[64];
    rotate_block_64(k_in, rot, 0);
    pack_q4_block_64(rot, slot.k_rope_q4, slot.k_scales[0]);
    for (int blk = 0; blk < 3; ++blk) {
        rotate_block_64(k_in + 64 * (blk + 1), rot, blk + 1);
        pack_q3_block_64(rot, &slot.k_nope_q3_lo[blk * 4], &slot.k_nope_q3_hi[blk * 2], slot.k_scales[blk + 1]);
    }
    for (int blk = 0; blk < 4; ++blk) {
        rotate_block_64(v_in + 64 * blk, rot, 4 + blk);
        pack_q4_block_64(rot, &slot.v_q4[blk * 8], slot.v_scales[blk]);
    }
}

STRATA_HD STRATA_FINL float dot4_i8(const float* q, uint32_t p) {
    return q[0] * static_cast<float>(static_cast<int8_t>(p & 0xFFu)) +
           q[1] * static_cast<float>(static_cast<int8_t>((p >> 8) & 0xFFu)) +
           q[2] * static_cast<float>(static_cast<int8_t>((p >> 16) & 0xFFu)) +
           q[3] * static_cast<float>(static_cast<int8_t>((p >> 24) & 0xFFu));
}

STRATA_HD STRATA_FINL void axpy4_i8(float a, uint32_t p, float* acc) {
    acc[0] += a * static_cast<float>(static_cast<int8_t>(p & 0xFFu));
    acc[1] += a * static_cast<float>(static_cast<int8_t>((p >> 8) & 0xFFu));
    acc[2] += a * static_cast<float>(static_cast<int8_t>((p >> 16) & 0xFFu));
    acc[3] += a * static_cast<float>(static_cast<int8_t>((p >> 24) & 0xFFu));
}

STRATA_HD inline float dot_q_k_packed(const float* q_rot, const OctaveK3V4Slot& slot) {
    float sum0 = 0.0f;
    for (int w = 0; w < 8; ++w) {
        const uint32_t word = slot.k_rope_q4[w];
        sum0 += dot4_i8(q_rot + w * 8, unpack_q4_x4(word & 0x0F0F0F0Fu));
        sum0 += dot4_i8(q_rot + w * 8 + 4, unpack_q4_x4((word >> 4) & 0x0F0F0F0Fu));
    }
    float total = sum0 * (fp16_to_fp32(slot.k_scales[0]) / kLut4One);
    for (int blk = 0; blk < 3; ++blk) {
        float sum_b = 0.0f;
        const float* qb = q_rot + 64 * (blk + 1);
        const uint32_t* lo_w = &slot.k_nope_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.k_nope_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            sum_b += dot4_i8(qb + g * 4, unpack_q3_x4(lo | (hi << 2)));
        }
        total += sum_b * (fp16_to_fp32(slot.k_scales[blk + 1]) / kLut3One);
    }
    return total;
}

STRATA_HD inline void accum_v_packed(float prob, const OctaveK3V4Slot& slot, float* acc_rot) {
    for (int blk = 0; blk < 4; ++blk) {
        const float alpha = prob * (fp16_to_fp32(slot.v_scales[blk]) / kLut4One);
        float* ab = acc_rot + 64 * blk;
        const uint32_t* vw = &slot.v_q4[blk * 8];
        for (int w = 0; w < 8; ++w) {
            const uint32_t word = vw[w];
            axpy4_i8(alpha, unpack_q4_x4(word & 0x0F0F0F0Fu), ab + w * 8);
            axpy4_i8(alpha, unpack_q4_x4((word >> 4) & 0x0F0F0F0Fu), ab + w * 8 + 4);
        }
    }
}

STRATA_HD inline void unpack_slot(const OctaveK3V4Slot& slot, float* k_out, float* v_out) {
    float rot[64];
    auto unpack_q4_blk = [&](const uint32_t* words, uint16_t sc, float* dst, int blk_id) {
        const float s = fp16_to_fp32(sc) / kLut4One;
        for (int w = 0; w < 8; ++w) {
            const uint32_t u0 = unpack_q4_x4(words[w] & 0x0F0F0F0Fu);
            const uint32_t u1 = unpack_q4_x4((words[w] >> 4) & 0x0F0F0F0Fu);
            for (int b = 0; b < 4; ++b) {
                rot[w * 8 + b]     = static_cast<float>(static_cast<int8_t>((u0 >> (8 * b)) & 0xFFu)) * s;
                rot[w * 8 + b + 4] = static_cast<float>(static_cast<int8_t>((u1 >> (8 * b)) & 0xFFu)) * s;
            }
        }
        unrotate_block_64(rot, dst, blk_id);
    };
    unpack_q4_blk(slot.k_rope_q4, slot.k_scales[0], k_out, 0);
    for (int blk = 0; blk < 3; ++blk) {
        const float sb = fp16_to_fp32(slot.k_scales[blk + 1]) / kLut3One;
        const uint32_t* lo_w = &slot.k_nope_q3_lo[blk * 4];
        const uint32_t* hi_w = &slot.k_nope_q3_hi[blk * 2];
        for (int g = 0; g < 16; ++g) {
            const uint32_t lo = (lo_w[g >> 2] >> (2 * (g & 3))) & 0x03030303u;
            const uint32_t hi = (hi_w[g >> 3] >> (g & 7)) & 0x01010101u;
            const uint32_t u = unpack_q3_x4(lo | (hi << 2));
            for (int b = 0; b < 4; ++b)
                rot[g * 4 + b] = static_cast<float>(static_cast<int8_t>((u >> (8 * b)) & 0xFFu)) * sb;
        }
        unrotate_block_64(rot, k_out + 64 * (blk + 1), blk + 1);
    }
    for (int blk = 0; blk < 4; ++blk)
        unpack_q4_blk(&slot.v_q4[blk * 8], slot.v_scales[blk], v_out + 64 * blk, 4 + blk);
}

inline void octave_k3v4_mtp_verify_host(
    const float* q_tokens, const OctaveK3V4Slot* kv_slots,
    int prefix_len, int num_mtp_tokens, float softmax_scale,
    float* out_tokens, float* out_logits = nullptr) {
    const int T = (num_mtp_tokens < 1) ? 1 : ((num_mtp_tokens > kMaxMtpTokens) ? kMaxMtpTokens : num_mtp_tokens);
    float q_rot[kMaxMtpTokens][kHeadDim];
    for (int t = 0; t < T; ++t)
        for (int blk = 0; blk < kNumBlocks; ++blk)
            rotate_block_64(q_tokens + t * kHeadDim + blk * 64, q_rot[t] + blk * 64, blk);
    const int total_kv = prefix_len + T;
    for (int t = 0; t < T; ++t) {
        const int causal_end = prefix_len + t + 1;
        float max_l = -1e30f;
        for (int s = 0; s < causal_end; ++s) {
            const float l = dot_q_k_packed(q_rot[t], kv_slots[s]) * softmax_scale;
            if (out_logits) out_logits[t * total_kv + s] = l;
            if (l > max_l) max_l = l;
        }
        float acc_rot[kHeadDim] = {}, denom = 0.0f;
        for (int s = 0; s < causal_end; ++s) {
            const float p = std::exp(dot_q_k_packed(q_rot[t], kv_slots[s]) * softmax_scale - max_l);
            denom += p;
            accum_v_packed(p, kv_slots[s], acc_rot);
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int d = 0; d < kHeadDim; ++d) acc_rot[d] *= inv_d;
        for (int blk = 0; blk < kNumBlocks; ++blk)
            unrotate_block_64(acc_rot + blk * 64, out_tokens + t * kHeadDim + blk * 64, 4 + blk);
    }
}

#if defined(__HIPCC__)
// Wave32 (32-lane) fused direct-from-packed decode + MTP verify (T = 1..6) HIP kernel.
__global__ __launch_bounds__(kWaveSize) void octave_k3v4_mtp_verify_kernel(
    const float* __restrict__ q_tokens, const OctaveK3V4Slot* __restrict__ kv_slots,
    int prefix_len, int num_mtp_tokens, float softmax_scale, float* __restrict__ out_tokens) {
    __shared__ __align__(16) float smem_q_rot[kMaxMtpTokens * kHeadDim];
    __shared__ __align__(16) float smem_acc[kMaxMtpTokens * kHeadDim];
    __shared__ __align__(16) float smem_scores[kWaveSize];
    const int lane = static_cast<int>(threadIdx.x);
    const int T = (num_mtp_tokens < 1) ? 1 : ((num_mtp_tokens > kMaxMtpTokens) ? kMaxMtpTokens : num_mtp_tokens);
    if (lane < T * kNumBlocks) {
        const int t = lane / kNumBlocks, blk = lane % kNumBlocks;
        rotate_block_64(q_tokens + t * kHeadDim + blk * 64, &smem_q_rot[t * kHeadDim + blk * 64], blk);
    }
    for (int i = lane; i < T * kHeadDim; i += kWaveSize) smem_acc[i] = 0.0f;
    __syncthreads();
    for (int t = 0; t < T; ++t) {
        const int causal_end = prefix_len + t + 1;
        float lane_max = -1e30f;
        for (int s = lane; s < causal_end; s += kWaveSize) {
            const float l = dot_q_k_packed(&smem_q_rot[t * kHeadDim], kv_slots[s]) * softmax_scale;
            if (l > lane_max) lane_max = l;
        }
        for (int off = kWaveSize >> 1; off > 0; off >>= 1) {
            const float other = __shfl_xor(lane_max, off, kWaveSize);
            if (other > lane_max) lane_max = other;
        }
        smem_scores[lane] = lane_max;
        __syncthreads();
        const float max_l = smem_scores[0];
        float denom = 0.0f;
        for (int s = 0; s < causal_end; ++s) {
            const float p = expf(dot_q_k_packed(&smem_q_rot[t * kHeadDim], kv_slots[s]) * softmax_scale - max_l);
            denom += p;
            if (lane == 0) accum_v_packed(p, kv_slots[s], &smem_acc[t * kHeadDim]);
        }
        __syncthreads();
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        for (int d = lane; d < kHeadDim; d += kWaveSize) smem_acc[t * kHeadDim + d] *= inv_d;
        __syncthreads();
    }
    if (lane < T * kNumBlocks) {
        const int t = lane / kNumBlocks, blk = lane % kNumBlocks;
        unrotate_block_64(&smem_acc[t * kHeadDim + blk * 64], out_tokens + t * kHeadDim + blk * 64, 4 + blk);
    }
}
#endif

constexpr uint64_t compute_kv_footprint_bytes(uint64_t seq_len, uint32_t num_layers, uint32_t num_kv_heads) {
    return seq_len * static_cast<uint64_t>(num_layers) * static_cast<uint64_t>(num_kv_heads) * kSlotBytes;
}
constexpr double compression_ratio_vs_fp16() {
    return static_cast<double>(kFp16SlotBytes) / static_cast<double>(kSlotBytes);
}

}  // namespace strata::octave_k3v4
