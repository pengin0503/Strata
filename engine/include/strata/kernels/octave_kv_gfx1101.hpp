#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace strata {
namespace kernels {
namespace octave_gfx1101 {

// Opt-in runtime toggle (default OFF)
inline bool octave_kv_gfx1101_enabled() {
    const char* env = std::getenv("STRATA_OCTAVE_KV_GFX1101");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Verified AMD ROCM_OCTAVE constants (vLLM PR #59774 / Dec 4, 2026 ROCm Blog)
constexpr int   kHeadDim       = 256;
constexpr int   kRopeDim       = 64;     // partial_rotary_factor = 0.25 (Qwen3.5/3.8/4)
constexpr int   kHadamardBlock = 64;
constexpr float kLutOne        = 64.0f;  // Fixed-point divisor keeping scales out of fp16 subnormals
constexpr float kLutMult3      = 59.0f;
constexpr float kLutMult4      = 46.0f;
constexpr uint32_t kSignSeed   = 0x5E17u;

// RX 7800 XT (gfx1101) has 60 CUs (vs 96 CUs on gfx1100 -> 192 splits).
// 120 splits = 2 splits/CU (exact load balance on gfx1101).
constexpr int kGfx1101WmmaSplits = 120;

// Slot sizes in bytes per (token * kv_head) at head_dim = 256
constexpr int kSlotBytesK3V3Compact = 196;
constexpr int kSlotBytesK3V3        = 216;
constexpr int kSlotBytesK3V4        = 248;

// Exact 8-level Gaussian Lloyd-Max 3-bit codebook & packed v_perm_b32 words
constexpr int8_t  kLut3[8]   = {-127, -79, -45, -14, 14, 45, 79, 127};
constexpr float   kThr3[7]   = {-103.f, -62.f, -29.5f, 0.f, 29.5f, 62.f, 103.f};
constexpr uint32_t kLut3Lo   = 0xF2D3B181u;  // -127, -79, -45, -14
constexpr uint32_t kLut3Hi   = 0x7F4F2D0Eu;  //   14,  45,  79, 127

// Exact 16-level Gaussian Lloyd-Max 4-bit codebook & packed v_perm_b32 words
constexpr int8_t  kLut4[16]  = {-126, -95, -74, -58, -43, -30, -18, -6, 6, 18, 30, 43, 58, 74, 95, 126};
constexpr float   kThr4[15]  = {-110.5f, -84.5f, -66.f, -50.5f, -36.5f, -24.f, -12.f, 0.f,
                                 12.f, 24.f, 36.5f, 50.5f, 66.f, 84.5f, 110.5f};
constexpr uint32_t kLut4_0   = 0xC6B6A182u;  // -126, -95, -74, -58
constexpr uint32_t kLut4_1   = 0xFAEEE2D5u;  //  -43, -30, -18,  -6
constexpr uint32_t kLut4_2   = 0x2B1E1206u;  //    6,  18,  30,  43
constexpr uint32_t kLut4_3   = 0x7E5F4A3Au;  //   58,  74,  95, 126

// Target-guard helper: accepts both gfx1100 and gfx1101 (Navi 32 / RX 7800 XT)
inline bool is_octave_rdna3_arch_supported(const char* gcn_arch_name) {
    if (gcn_arch_name == nullptr) return false;
    return std::strncmp(gcn_arch_name, "gfx1100", 7) == 0 ||
           std::strncmp(gcn_arch_name, "gfx1101", 7) == 0;
}

// Single-instruction v_perm_b32 on RDNA 3 (gfx1100/gfx1101) with bit-exact host emulation
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1100__) || defined(__gfx1101__))
__device__ __forceinline__ uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    return __builtin_amdgcn_perm(hi, lo, sel);
}
#else
inline uint32_t perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t byte_val = 0;
        if (s < 4u) {
            byte_val = static_cast<uint8_t>((lo >> (8u * s)) & 0xFFu);
        } else if (s < 8u) {
            byte_val = static_cast<uint8_t>((hi >> (8u * (s - 4u))) & 0xFFu);
        } else if (s == 0x0Cu) {
            byte_val = 0x00u;
        }
        out |= (static_cast<uint32_t>(byte_val) << (8 * i));
    }
    return out;
}
#endif

// Unpack 4 packed 3-bit codes (each in a byte of `codes`, range 0..7) via 1 v_perm_b32
inline uint32_t unpack_lut3_4x(uint32_t codes_4bytes) {
    return perm_b32(kLut3Hi, kLut3Lo, codes_4bytes & 0x07070707u);
}

// Unpack 4 packed 4-bit codes (each in a byte of `codes`, range 0..15) via 2 v_perm_b32
inline uint32_t unpack_lut4_4x(uint32_t codes_4bytes) {
    uint32_t lo = perm_b32(kLut4_1, kLut4_0, codes_4bytes & 0x07070707u);
    uint32_t hi = perm_b32(kLut4_3, kLut4_2, codes_4bytes & 0x07070707u);
    uint32_t m  = ((codes_4bytes >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

// Orthogonal Normalized Fast Walsh-Hadamard Transform in-place (N must be power of 2: 64 or 256)
inline void fwht_inplace(float* x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += (h << 1)) {
            for (int j = i; j < i + h; ++j) {
                float a = x[j];
                float b = x[j + h];
                x[j]     = a + b;
                x[j + h] = a - b;
            }
        }
    }
    const float inv_sqrt_n = 1.0f / std::sqrt(static_cast<float>(n));
    for (int i = 0; i < n; ++i) {
        x[i] *= inv_sqrt_n;
    }
}

// Quantize a rotated block of length B (64 or 256) with norm-preserving scale:
// Guarantees x . x_hat == ||x||_2^2 (prevents ~3% softmax shrinkage at 380K context).
inline float quantize_block_norm_preserving(
    const float* x, int b_len, int bits, uint8_t* out_codes) {
    double s2 = 0.0;
    for (int i = 0; i < b_len; ++i) {
        s2 += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    }
    const float rms = std::fmax(static_cast<float>(std::sqrt(s2 / b_len)), 1e-12f);
    const float mult = (bits == 4) ? kLutMult4 : kLutMult3;

    double dot_num = 0.0;
    for (int i = 0; i < b_len; ++i) {
        const float y = x[i] * (mult / rms);
        uint8_t c = 0;
        if (bits == 4) {
            for (int k = 0; k < 15; ++k) c += (y > kThr4[k]) ? 1 : 0;
            dot_num += static_cast<double>(x[i]) * static_cast<double>(kLut4[c]);
        } else {
            for (int k = 0; k < 7; ++k) c += (y > kThr3[k]) ? 1 : 0;
            dot_num += static_cast<double>(x[i]) * static_cast<double>(kLut3[c]);
        }
        out_codes[i] = c;
    }
    if (dot_num <= 0.0) return 0.0f;
    return static_cast<float>((s2 / dot_num) * static_cast<double>(kLutOne));
}

inline void dequantize_block(
    const uint8_t* codes, int b_len, int bits, float stored_scale, float* out_x) {
    const float eff_scale = stored_scale / kLutOne;
    for (int i = 0; i < b_len; i += 4) {
        uint32_t packed = static_cast<uint32_t>(codes[i + 0])
                        | (static_cast<uint32_t>(codes[i + 1]) << 8)
                        | (static_cast<uint32_t>(codes[i + 2]) << 16)
                        | (static_cast<uint32_t>(codes[i + 3]) << 24);
        uint32_t vals = (bits == 4) ? unpack_lut4_4x(packed) : unpack_lut3_4x(packed);
        for (int j = 0; j < 4; ++j) {
            int8_t q = static_cast<int8_t>((vals >> (8 * j)) & 0xFFu);
            out_x[i + j] = static_cast<float>(q) * eff_scale;
        }
    }
}

}  // namespace octave_gfx1101
}  // namespace kernels
}  // namespace strata
