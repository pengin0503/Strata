// engine/include/strata/kernels/turboquant_kv.hpp
// PR #14 Package E2: TurboQuant 3.5-bit KV Cache Compression Prototype (C++17 Header-Only)
// Target: Qwen4-35B-A3B (10 QSA layers, 2 KV heads, head_dim = 256) on single RX 7800 XT (gfx1101)
//
// Algorithm (Zandieh et al., ICLR 2026 — "TurboQuant: Online Vector Quantization with Near-optimal
// Distortion Rate"):
//   - Stage 1 (MSE-optimal rotated scalar quantization):
//       Apply deterministic orthogonal Randomized Walsh-Hadamard Transform (RWHT: H * D2 * H * D1)
//       so coordinates follow an analytically known concentrated Beta/Gaussian distribution N(0, 1/d),
//       then quantize each coordinate with the exact 3-bit (8-level) Gaussian Lloyd-Max codebook.
//   - Stage 2 (1-bit QJL residual correction for Keys):
//       Compute the residual r = k_rot - k_hat in rotated space and project with a fast structured
//       Johnson-Lindenstrauss transform S_qjl = sqrt(d) * (H * D4 * H * D3), storing 1 sign bit per
//       coordinate plus fp16 norms. This yields an unbiased inner product estimator:
//         E[ <q, k>_est ] = <q, k>
//       eliminating the ~3.45% softmax logit shrinkage of 3-bit MSE-only quantization.
//   - Values (V):
//       Compressed with Stage 1 (RWHT + 3-bit Lloyd-Max + fp16 norm) and dequantized via inverse RWHT.
//
// Memory footprint at head_dim = 256:
//   - Key  (K): 96 B (3-bit codes) + 32 B (1-bit QJL signs) + 4 B (fp16 k_norm, r_norm) = 132 B
//   - Val  (V): 96 B (3-bit codes) + 2 B (fp16 v_norm)                                  =  98 B
//   - Total KV per (token, kv_head): 230 B (3.59 eff. bits/dim, 3.5-bit class)
//   - Qwen4-35B-A3B @ 1M context (1,048,576 tokens, 10 QSA layers, 2 KV heads):
//       230 * 10 * 2 * 1,048,576 = 4,823,449,600 B = 4.492 GiB (<= 4.6 GiB; fits in 14.50 GiB Safe Cap)
//
// Strictly opt-in (default OFF via STRATA_TURBOQUANT_KV=1), zero `ink_*` modifications.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRATA_TQ_HD __host__ __device__
#else
#define STRATA_TQ_HD
#endif

namespace strata {
namespace kernels {
namespace turboquant {

// -----------------------------------------------------------------------------
// Opt-in runtime toggle (default OFF)
// -----------------------------------------------------------------------------
inline bool turboquant_kv_enabled(const char* env_override = nullptr) noexcept {
    const char* env = (env_override != nullptr) ? env_override : std::getenv("STRATA_TURBOQUANT_KV");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

struct TurboQuantConfig {
    bool enabled = false;
    int k_mse_bits = 3;
    int k_qjl_bits = 1;
    int v_mse_bits = 3;
    int sink_tokens = 4;    // optional FP16 BOS attention-sink protection
    int local_window = 64;  // optional FP16 recent local window
};

inline TurboQuantConfig turboquant_config_from_env() noexcept {
    TurboQuantConfig cfg;
    cfg.enabled = turboquant_kv_enabled();
    return cfg;
}

// -----------------------------------------------------------------------------
// Architecture & Capacity Constants (Qwen4-35B-A3B / RX 7800 XT gfx1101)
// -----------------------------------------------------------------------------
constexpr int kHeadDim = 256;
constexpr int kQwen4QsaLayers = 10;
constexpr int kQwen4KvHeads = 2;
constexpr uint64_t kContext1M = 1048576ULL;
constexpr uint64_t kRx7800XtSafeHipCapMiB = 14848ULL;  // 14.50 GiB Safe HIP Cap (stock clocks)

// Compressed byte sizes per (token, kv_head) at head_dim = 256
constexpr size_t kKeyPackedCodeBytes = (static_cast<size_t>(kHeadDim) * 3u) / 8u;  // 96 B
constexpr size_t kKeyQjlSignBytes = static_cast<size_t>(kHeadDim) / 8u;            // 32 B
constexpr size_t kKeyMetaBytes = 4u;                                               // 2 x fp16 (k_norm, r_norm)
constexpr size_t kKeyBytesPerTokenHead = kKeyPackedCodeBytes + kKeyQjlSignBytes + kKeyMetaBytes;  // 132 B

constexpr size_t kValPackedCodeBytes = (static_cast<size_t>(kHeadDim) * 3u) / 8u;  // 96 B
constexpr size_t kValMetaBytes = 2u;                                               // 1 x fp16 (v_norm)
constexpr size_t kValBytesPerTokenHead = kValPackedCodeBytes + kValMetaBytes;      // 98 B

constexpr size_t kKvBytesPerTokenHead = kKeyBytesPerTokenHead + kValBytesPerTokenHead;  // 230 B

// Effective bits per coordinate across K+V (including all norm metadata)
constexpr double kEffectiveBitsPerDim =
    static_cast<double>(kKvBytesPerTokenHead * 8u) / static_cast<double>(2 * kHeadDim);  // 3.59375 bits/dim

// Constexpr VRAM capacity calculators
constexpr uint64_t key_vram_bytes(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return seq_len * static_cast<uint64_t>(num_qsa_layers) *
           static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(kKeyBytesPerTokenHead);
}

constexpr uint64_t val_vram_bytes(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return seq_len * static_cast<uint64_t>(num_qsa_layers) *
           static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(kValBytesPerTokenHead);
}

constexpr uint64_t total_kv_vram_bytes(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return seq_len * static_cast<uint64_t>(num_qsa_layers) *
           static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(kKvBytesPerTokenHead);
}

constexpr double total_kv_vram_gib(
    uint64_t seq_len,
    int num_qsa_layers = kQwen4QsaLayers,
    int num_kv_heads = kQwen4KvHeads) noexcept {
    return static_cast<double>(total_kv_vram_bytes(seq_len, num_qsa_layers, num_kv_heads)) /
           static_cast<double>(1024ULL * 1024ULL * 1024ULL);
}

constexpr double kQwen41mKvVramGiB = total_kv_vram_gib(kContext1M, kQwen4QsaLayers, kQwen4KvHeads);

// -----------------------------------------------------------------------------
// Exact 3-bit (8-level) Gaussian Lloyd-Max Scalar Quantizer (Max 1960)
// For Z ~ N(0, 1): MSE distortion = 0.03454
// -----------------------------------------------------------------------------
constexpr float kLloydMax3Centroids[8] = {
    -2.1519927f, -1.3439093f, -0.7560053f, -0.2450942f,
     0.2450942f,  0.7560053f,  1.3439093f,  2.1519927f
};

constexpr float kLloydMax3Thresholds[7] = {
    -1.7479510f, -1.0499573f, -0.5005497f, 0.0f,
     0.5005497f,  1.0499573f,  1.7479510f
};

// sqrt(pi / 2) constant for unbiased 1-bit QJL inner product scaling
constexpr float kSqrtPiOver2 = 1.25331413731550025f;
constexpr float kInvSqrtHeadDim = 0.0625f;  // 1.0f / sqrt(256.0f)
constexpr float kSqrtHeadDim = 16.0f;       // sqrt(256.0f)

// Deterministic seeds for RWHT rotation (Pi = H * D2 * H * D1) and QJL projection (S = sqrt(d) * H * D4 * H * D3)
constexpr uint32_t kRotSeed1 = 0x5451314Bu;  // "TQ1K"
constexpr uint32_t kRotSeed2 = 0x5451324Bu;  // "TQ2K"
constexpr uint32_t kQjlSeed1 = 0x514A4C31u;  // "QJL1"
constexpr uint32_t kQjlSeed2 = 0x514A4C32u;  // "QJL2"

// -----------------------------------------------------------------------------
// Compact IEEE 754 binary16 (fp16) conversion helpers (portable, no intrinsics required)
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline uint16_t fp32_to_fp16(float value) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 255u) {
        if (mant != 0u) return static_cast<uint16_t>(sign | 0x7E00u);  // NaN
        return static_cast<uint16_t>(sign | 0x7C00u);                  // Inf
    }
    const int unbiased = static_cast<int>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // clamp to max finite fp16 (65504)
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);  // underflow to 0
    }
    if (unbiased < -14) {
        // Subnormal fp16
        const uint32_t full_mant = mant | 0x00800000u;
        const int shift = -14 - unbiased + 13;
        const uint32_t half_mant = (full_mant + (1u << (shift - 1))) >> shift;
        return static_cast<uint16_t>(sign | (half_mant & 0x03FFu));
    }
    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    const uint32_t rounded_mant = mant + 0x00001000u;
    if (rounded_mant & 0x00800000u) {
        const uint32_t next_exp = h_exp + 1u;
        if (next_exp >= 31u) return static_cast<uint16_t>(sign | 0x7BFFu);
        return static_cast<uint16_t>(sign | (next_exp << 10));
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | (rounded_mant >> 13));
}

STRATA_TQ_HD inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h & 0x8000u)) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            // Normalize subnormal
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            const uint32_t f_exp = static_cast<uint32_t>(e + 127);
            out = sign | (f_exp << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        const uint32_t f_exp = exp + 112u;
        out = sign | (f_exp << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

// -----------------------------------------------------------------------------
// Deterministic Orthogonal Randomized Walsh-Hadamard Transform (RWHT, dim = 256)
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline float det_sign(uint32_t seed, int idx) noexcept {
    uint32_t x = seed ^ (static_cast<uint32_t>(idx) * 0x9E3779B9u);
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (x & 1u) ? -1.0f : 1.0f;
}

STRATA_TQ_HD inline void fwht256_inplace(float* x) noexcept {
    for (int h = 1; h < kHeadDim; h <<= 1) {
        const int step = h << 1;
        for (int i = 0; i < kHeadDim; i += step) {
            for (int j = i; j < i + h; ++j) {
                const float a = x[j];
                const float b = x[j + h];
                x[j] = a + b;
                x[j + h] = a - b;
            }
        }
    }
    for (int i = 0; i < kHeadDim; ++i) {
        x[i] *= kInvSqrtHeadDim;
    }
}

// Forward orthogonal rotation: y = H * D2 * H * D1 * x
STRATA_TQ_HD inline void rwht256_forward(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] = in[i] * det_sign(seed1, i);
    }
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] *= det_sign(seed2, i);
    }
    fwht256_inplace(out);
}

// Exact inverse orthogonal rotation: x = D1 * H * D2 * H * y
STRATA_TQ_HD inline void rwht256_inverse(
    const float* in,
    float* out,
    uint32_t seed1 = kRotSeed1,
    uint32_t seed2 = kRotSeed2) noexcept {
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] = in[i];
    }
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] *= det_sign(seed2, i);
    }
    fwht256_inplace(out);
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] *= det_sign(seed1, i);
    }
}

// Fast structured JL projection for 1-bit QJL: S_qjl(x) = sqrt(d) * (H * D4 * H * D3 * x)
STRATA_TQ_HD inline void qjl_project256(
    const float* in,
    float* out,
    uint32_t seed1 = kQjlSeed1,
    uint32_t seed2 = kQjlSeed2) noexcept {
    rwht256_forward(in, out, seed1, seed2);
    for (int i = 0; i < kHeadDim; ++i) {
        out[i] *= kSqrtHeadDim;
    }
}

// -----------------------------------------------------------------------------
// Bit-packing helpers (3-bit codes: 256 -> 96 bytes; 1-bit signs: 256 -> 32 bytes)
// -----------------------------------------------------------------------------
STRATA_TQ_HD inline void pack_3bit_256(const uint8_t* codes, uint8_t* packed96) noexcept {
    for (int g = 0; g < kHeadDim / 8; ++g) {
        const uint8_t* c = codes + g * 8;
        const uint32_t bits24 =
            (static_cast<uint32_t>(c[0] & 0x7u) << 0)  |
            (static_cast<uint32_t>(c[1] & 0x7u) << 3)  |
            (static_cast<uint32_t>(c[2] & 0x7u) << 6)  |
            (static_cast<uint32_t>(c[3] & 0x7u) << 9)  |
            (static_cast<uint32_t>(c[4] & 0x7u) << 12) |
            (static_cast<uint32_t>(c[5] & 0x7u) << 15) |
            (static_cast<uint32_t>(c[6] & 0x7u) << 18) |
            (static_cast<uint32_t>(c[7] & 0x7u) << 21);
        packed96[g * 3 + 0] = static_cast<uint8_t>(bits24 & 0xFFu);
        packed96[g * 3 + 1] = static_cast<uint8_t>((bits24 >> 8) & 0xFFu);
        packed96[g * 3 + 2] = static_cast<uint8_t>((bits24 >> 16) & 0xFFu);
    }
}

STRATA_TQ_HD inline void unpack_3bit_256(const uint8_t* packed96, uint8_t* codes) noexcept {
    for (int g = 0; g < kHeadDim / 8; ++g) {
        const uint32_t bits24 =
            static_cast<uint32_t>(packed96[g * 3 + 0]) |
            (static_cast<uint32_t>(packed96[g * 3 + 1]) << 8) |
            (static_cast<uint32_t>(packed96[g * 3 + 2]) << 16);
        uint8_t* c = codes + g * 8;
        c[0] = static_cast<uint8_t>((bits24 >> 0) & 0x7u);
        c[1] = static_cast<uint8_t>((bits24 >> 3) & 0x7u);
        c[2] = static_cast<uint8_t>((bits24 >> 6) & 0x7u);
        c[3] = static_cast<uint8_t>((bits24 >> 9) & 0x7u);
        c[4] = static_cast<uint8_t>((bits24 >> 12) & 0x7u);
        c[5] = static_cast<uint8_t>((bits24 >> 15) & 0x7u);
        c[6] = static_cast<uint8_t>((bits24 >> 18) & 0x7u);
        c[7] = static_cast<uint8_t>((bits24 >> 21) & 0x7u);
    }
}

STRATA_TQ_HD inline uint8_t quantize_lloyd_max_3bit(float z) noexcept {
    uint8_t c = 0;
    for (int t = 0; t < 7; ++t) {
        c += (z > kLloydMax3Thresholds[t]) ? 1u : 0u;
    }
    return c;
}

// -----------------------------------------------------------------------------
// Compact Compressed KV Slot Structures (head_dim = 256)
// -----------------------------------------------------------------------------
struct QuantizedKey256 {
    uint8_t codes_3bit[kKeyPackedCodeBytes];  // 96 B: 3-bit Lloyd-Max codes in rotated space
    uint8_t qjl_signs[kKeyQjlSignBytes];      // 32 B: 1-bit QJL residual sign bits (bit=1 -> +1, bit=0 -> -1)
    uint16_t k_norm_fp16;                     //  2 B: ||k||_2 in fp16
    uint16_t r_norm_fp16;                     //  2 B: ||k_rot - k_hat||_2 in fp16
};
static_assert(sizeof(QuantizedKey256) == kKeyBytesPerTokenHead,
              "QuantizedKey256 must be exactly 132 bytes");

struct QuantizedValue256 {
    uint8_t codes_3bit[kValPackedCodeBytes];  // 96 B: 3-bit Lloyd-Max codes in rotated space
    uint16_t v_norm_fp16;                     //  2 B: ||v||_2 in fp16
};
static_assert(sizeof(QuantizedValue256) == kValBytesPerTokenHead,
              "QuantizedValue256 must be exactly 98 bytes");

// Pre-transformed query state (computed once per query token/head, reused across all cached keys)
struct PreparedQuery256 {
    float q_rot[kHeadDim];  // Pi * q
    float q_qjl[kHeadDim];  // S_qjl * (Pi * q)
};

// -----------------------------------------------------------------------------
// Core API: Quantize K, Prepare Q, Unbiased Dot(Q, K), Quantize V, Dequantize V
// -----------------------------------------------------------------------------

STRATA_TQ_HD inline void prepare_query(const float* q, PreparedQuery256& out) noexcept {
    rwht256_forward(q, out.q_rot);
    qjl_project256(out.q_rot, out.q_qjl);
}

STRATA_TQ_HD inline void quantize_k(const float* k, QuantizedKey256& out) noexcept {
    float k_rot[kHeadDim];
    rwht256_forward(k, k_rot);

    double norm2 = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        norm2 += static_cast<double>(k_rot[i]) * static_cast<double>(k_rot[i]);
    }
    const float k_norm = static_cast<float>(std::sqrt(norm2));
    if (k_norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const uint16_t k_norm_h = fp32_to_fp16(k_norm);
    const float k_norm_q = fp16_to_fp32(k_norm_h);
    const float inv_sigma = (k_norm_q > 1e-12f) ? (kSqrtHeadDim / k_norm_q) : 0.0f;
    const float sigma = k_norm_q * kInvSqrtHeadDim;

    uint8_t codes[kHeadDim];
    float residual[kHeadDim];
    double res_norm2 = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        const float z = k_rot[i] * inv_sigma;
        const uint8_t c = quantize_lloyd_max_3bit(z);
        codes[i] = c;
        const float k_hat_i = kLloydMax3Centroids[c] * sigma;
        const float r_i = k_rot[i] - k_hat_i;
        residual[i] = r_i;
        res_norm2 += static_cast<double>(r_i) * static_cast<double>(r_i);
    }

    pack_3bit_256(codes, out.codes_3bit);
    out.k_norm_fp16 = k_norm_h;

    const float r_norm = static_cast<float>(std::sqrt(res_norm2));
    out.r_norm_fp16 = fp32_to_fp16(r_norm);

    float r_proj[kHeadDim];
    qjl_project256(residual, r_proj);
    for (int b = 0; b < static_cast<int>(kKeyQjlSignBytes); ++b) {
        uint8_t mask = 0;
        for (int bit = 0; bit < 8; ++bit) {
            if (r_proj[b * 8 + bit] >= 0.0f) {
                mask |= static_cast<uint8_t>(1u << bit);
            }
        }
        out.qjl_signs[b] = mask;
    }
}

// Stage-1-only (3-bit MSE without QJL) inner product estimate — useful for ablation / comparison
STRATA_TQ_HD inline float estimate_dot_mse_only(
    const PreparedQuery256& pq,
    const QuantizedKey256& qk) noexcept {
    const float k_norm = fp16_to_fp32(qk.k_norm_fp16);
    if (k_norm == 0.0f) return 0.0f;

    uint8_t codes[kHeadDim];
    unpack_3bit_256(qk.codes_3bit, codes);

    double mse_acc = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        mse_acc += static_cast<double>(pq.q_rot[i]) * static_cast<double>(kLloydMax3Centroids[codes[i]]);
    }
    return static_cast<float>(mse_acc * static_cast<double>(k_norm * kInvSqrtHeadDim));
}

// Full TurboQuant 3.5-bit unbiased inner product estimator: <q, k_hat> + QJL(<q, residual>)
STRATA_TQ_HD inline float estimate_dot_unbiased(
    const PreparedQuery256& pq,
    const QuantizedKey256& qk) noexcept {
    const float k_norm = fp16_to_fp32(qk.k_norm_fp16);
    if (k_norm == 0.0f) return 0.0f;

    uint8_t codes[kHeadDim];
    unpack_3bit_256(qk.codes_3bit, codes);

    double mse_acc = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        mse_acc += static_cast<double>(pq.q_rot[i]) * static_cast<double>(kLloydMax3Centroids[codes[i]]);
    }
    const double mse_dot = mse_acc * static_cast<double>(k_norm * kInvSqrtHeadDim);

    const float r_norm = fp16_to_fp32(qk.r_norm_fp16);
    if (r_norm == 0.0f) {
        return static_cast<float>(mse_dot);
    }

    double qjl_acc = 0.0;
    for (int b = 0; b < static_cast<int>(kKeyQjlSignBytes); ++b) {
        const uint8_t mask = qk.qjl_signs[b];
        const int base = b * 8;
        for (int bit = 0; bit < 8; ++bit) {
            const float sgn = ((mask >> bit) & 1u) ? 1.0f : -1.0f;
            qjl_acc += static_cast<double>(pq.q_qjl[base + bit]) * static_cast<double>(sgn);
        }
    }
    const double qjl_scale = (static_cast<double>(kSqrtPiOver2) * static_cast<double>(r_norm)) /
                             static_cast<double>(kHeadDim);
    return static_cast<float>(mse_dot + qjl_scale * qjl_acc);
}

// Convenience wrapper taking raw q (rotates q on the fly)
STRATA_TQ_HD inline float estimate_dot_unbiased(const float* q, const QuantizedKey256& qk) noexcept {
    PreparedQuery256 pq;
    prepare_query(q, pq);
    return estimate_dot_unbiased(pq, qk);
}

// Value (V) compression: RWHT + 3-bit Lloyd-Max + fp16 norm
STRATA_TQ_HD inline void quantize_v(const float* v, QuantizedValue256& out) noexcept {
    float v_rot[kHeadDim];
    rwht256_forward(v, v_rot);

    double norm2 = 0.0;
    for (int i = 0; i < kHeadDim; ++i) {
        norm2 += static_cast<double>(v_rot[i]) * static_cast<double>(v_rot[i]);
    }
    const float v_norm = static_cast<float>(std::sqrt(norm2));
    if (v_norm <= 1e-12f) {
        std::memset(&out, 0, sizeof(out));
        return;
    }

    const uint16_t v_norm_h = fp32_to_fp16(v_norm);
    const float v_norm_q = fp16_to_fp32(v_norm_h);
    const float inv_sigma = (v_norm_q > 1e-12f) ? (kSqrtHeadDim / v_norm_q) : 0.0f;

    uint8_t codes[kHeadDim];
    for (int i = 0; i < kHeadDim; ++i) {
        codes[i] = quantize_lloyd_max_3bit(v_rot[i] * inv_sigma);
    }
    pack_3bit_256(codes, out.codes_3bit);
    out.v_norm_fp16 = v_norm_h;
}

// Dequantize V in rotated space (for batched attention accumulation before a single inverse RWHT)
STRATA_TQ_HD inline void dequantize_v_rotated(const QuantizedValue256& qv, float* out_v_rot) noexcept {
    const float v_norm = fp16_to_fp32(qv.v_norm_fp16);
    if (v_norm == 0.0f) {
        for (int i = 0; i < kHeadDim; ++i) out_v_rot[i] = 0.0f;
        return;
    }
    uint8_t codes[kHeadDim];
    unpack_3bit_256(qv.codes_3bit, codes);
    const float sigma = v_norm * kInvSqrtHeadDim;
    for (int i = 0; i < kHeadDim; ++i) {
        out_v_rot[i] = kLloydMax3Centroids[codes[i]] * sigma;
    }
}

// Full Value (V) dequantization back to original coordinate space via inverse RWHT
STRATA_TQ_HD inline void dequantize_v(const QuantizedValue256& qv, float* out_v) noexcept {
    float v_rot[kHeadDim];
    dequantize_v_rotated(qv, v_rot);
    rwht256_inverse(v_rot, out_v);
}

}  // namespace turboquant
}  // namespace kernels
}  // namespace strata
