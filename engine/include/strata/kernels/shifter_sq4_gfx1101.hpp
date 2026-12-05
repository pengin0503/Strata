#pragma once

// Opt-in Shifter Quantization (SQ4-G8A2S2 / SHI2-G4A1S1, arXiv:2611.33080) for RDNA 3 (gfx1101)
// Activation: STRATA_SHIFTER_SQ4=1 (default OFF; zero impact on existing quant formats)
//
// Core properties:
//   - SQ4-G8A2S2 : 4.50 bpw (group=8, 4-bit signed q, 2-bit offset a_g, 2-bit right-shift r_g)
//   - SHI2-G4A1S1: 2.50 bpw (group=4, 2-bit signed q, 1-bit offset a_g, 1-bit right-shift r_g)
//   - 3-step integer dequant: z = (q << m) + a_g; v = (z << l) >> r_g; P = clip_t(v >> d)
//   - Unbroken full-K INT32 accumulation (no per-group FP32 rescale in inner loop)
//   - gfx1101 dispatch:
//       * Decode (M <= 8) : __builtin_amdgcn_sudot4 / v_dot4_i32_iu8 (bandwidth-bound)
//       * Prefill (M >= 64, LDS-tiled):
//           - SHI2 -> __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32 (1,024 ops/clk/CU = 2x f16/iu8 WMMA)
//           - SQ4  -> __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32 (512 ops/clk/CU)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>

namespace strata {
namespace kernels {
namespace shifter {

inline bool is_shifter_sq4_enabled() noexcept {
    const char* env = std::getenv("STRATA_SHIFTER_SQ4");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

enum class ShifterFormat : uint8_t {
    SQ4_G8A2S2 = 0,   // 4.50 bpw
    SHI2_G4A1S1 = 1   // 2.50 bpw
};

enum class Gfx1101DispatchPath : uint8_t {
    DECODE_SUDOT4_GEMV = 0,       // M <= 8  (includes MTP K=3 verify 2..=5 rows, cf. hipfire #987)
    PREFILL_WMMA_IU8_LDS = 1,     // M >= 64, SQ4 (512 ops/clk/CU)
    PREFILL_WMMA_IU4_LDS = 2,     // M >= 64, SHI2 (1,024 ops/clk/CU = 2x speedup on RX 7800 XT)
    MIDBATCH_SUDOT4_TILED = 3     // 8 < M < 64
};

constexpr Gfx1101DispatchPath select_gfx1101_path(ShifterFormat fmt, uint32_t batch_m) noexcept {
    if (batch_m <= 8u) {
        return Gfx1101DispatchPath::DECODE_SUDOT4_GEMV;
    }
    if (batch_m < 64u) {
        return Gfx1101DispatchPath::MIDBATCH_SUDOT4_TILED;
    }
    return (fmt == ShifterFormat::SHI2_G4A1S1)
        ? Gfx1101DispatchPath::PREFILL_WMMA_IU4_LDS
        : Gfx1101DispatchPath::PREFILL_WMMA_IU8_LDS;
}

constexpr float bits_per_weight(ShifterFormat fmt) noexcept {
    return (fmt == ShifterFormat::SQ4_G8A2S2) ? 4.50f : 2.50f;
}

// 3-step integer dequantization (arXiv:2611.33080):
//   z = (q << m) + a_g
//   v = (z << l) >> r_g
//   P = clip(v >> d, -clip_limit, +clip_limit)
inline int32_t shifter_dequant_elem(
    int32_t q,
    int32_t a_g,
    uint8_t r_g,
    uint8_t m,
    uint8_t l,
    uint8_t d,
    int32_t clip_limit
) noexcept {
    const int32_t z = (q << m) + a_g;
    const int32_t v = (z << l) >> r_g;
    const int32_t shifted = v >> d;
    if (shifted > clip_limit) return clip_limit;
    if (shifted < -clip_limit) return -clip_limit;
    return shifted;
}

// Packed SQ4-G8A2S2 block: 8 weights in 36 bits = 4.50 bpw
// Stored as 2 blocks (16 weights) in 9 bytes (72 bits) for byte alignment.
struct alignas(1) Sq4G8A2S2Pair {
    uint8_t q_packed[8];   // 16 signed 4-bit weights (two's complement in nibbles [-8, 7])
    uint8_t meta;          // [1:0]=a0, [3:2]=r0, [5:4]=a1, [7:6]=r1
};
static_assert(sizeof(Sq4G8A2S2Pair) == 9, "SQ4-G8A2S2 pair must be exactly 9 bytes (4.50 bpw)");

// Packed SHI2-G4A1S1 block: 4 weights in 10 bits = 2.50 bpw
// Stored as 4 blocks (16 weights) in 5 bytes (40 bits) for byte alignment.
struct alignas(1) Shi2G4A1S1Quad {
    uint8_t q_packed[4];   // 16 signed 2-bit weights ([-2, 1] in 2-bit two's complement)
    uint8_t meta;          // 4 groups x (1-bit a_g + 1-bit r_g)
};
static_assert(sizeof(Shi2G4A1S1Quad) == 5, "SHI2-G4A1S1 quad must be exactly 5 bytes (2.50 bpw)");

inline int8_t sign_extend_4bit(uint8_t nib) noexcept {
    return (nib & 0x08u) ? static_cast<int8_t>(nib | 0xF0u) : static_cast<int8_t>(nib & 0x0Fu);
}

inline int8_t sign_extend_2bit(uint8_t crumb) noexcept {
    return (crumb & 0x02u) ? static_cast<int8_t>(crumb | 0xFCu) : static_cast<int8_t>(crumb & 0x03u);
}

inline Sq4G8A2S2Pair pack_sq4_pair(
    const int8_t w16[16],
    uint8_t a0, uint8_t r0,
    uint8_t a1, uint8_t r1
) noexcept {
    Sq4G8A2S2Pair p{};
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = static_cast<uint8_t>(w16[2 * i]) & 0x0Fu;
        const uint8_t hi = static_cast<uint8_t>(w16[2 * i + 1]) & 0x0Fu;
        p.q_packed[i] = static_cast<uint8_t>(lo | (hi << 4));
    }
    p.meta = static_cast<uint8_t>(
        (a0 & 0x03u) |
        ((r0 & 0x03u) << 2) |
        ((a1 & 0x03u) << 4) |
        ((r1 & 0x03u) << 6)
    );
    return p;
}

inline void dequant_sq4_pair_i8(
    const Sq4G8A2S2Pair& p,
    int8_t out16[16],
    uint8_t m = 2,
    uint8_t l = 3,
    uint8_t d = 1
) noexcept {
    const uint8_t a[2] = { static_cast<uint8_t>(p.meta & 0x03u), static_cast<uint8_t>((p.meta >> 4) & 0x03u) };
    const uint8_t r[2] = { static_cast<uint8_t>((p.meta >> 2) & 0x03u), static_cast<uint8_t>((p.meta >> 6) & 0x03u) };
    for (int i = 0; i < 16; ++i) {
        const uint8_t byte = p.q_packed[i >> 1];
        const uint8_t nib = (i & 1) ? ((byte >> 4) & 0x0Fu) : (byte & 0x0Fu);
        const int32_t q = static_cast<int32_t>(sign_extend_4bit(nib));
        const int g = i >> 3;  // 0 for [0..7], 1 for [8..15]
        out16[i] = static_cast<int8_t>(shifter_dequant_elem(q, a[g], r[g], m, l, d, 127));
    }
}

inline Shi2G4A1S1Quad pack_shi2_quad(
    const int8_t w16[16],
    const uint8_t a4[4],
    const uint8_t r4[4]
) noexcept {
    Shi2G4A1S1Quad qd{};
    for (int b = 0; b < 4; ++b) {
        uint8_t byte = 0;
        for (int k = 0; k < 4; ++k) {
            byte |= static_cast<uint8_t>((static_cast<uint8_t>(w16[4 * b + k]) & 0x03u) << (2 * k));
        }
        qd.q_packed[b] = byte;
    }
    uint8_t meta = 0;
    for (int g = 0; g < 4; ++g) {
        meta |= static_cast<uint8_t>(((a4[g] & 0x01u) | ((r4[g] & 0x01u) << 1)) << (2 * g));
    }
    qd.meta = meta;
    return qd;
}

inline void dequant_shi2_quad_i4(
    const Shi2G4A1S1Quad& qd,
    int8_t out16[16],
    uint8_t m = 1,
    uint8_t l = 1,
    uint8_t d = 0
) noexcept {
    for (int g = 0; g < 4; ++g) {
        const uint8_t a_g = (qd.meta >> (2 * g)) & 0x01u;
        const uint8_t r_g = (qd.meta >> (2 * g + 1)) & 0x01u;
        const uint8_t byte = qd.q_packed[g];
        for (int k = 0; k < 4; ++k) {
            const int32_t q = static_cast<int32_t>(sign_extend_2bit((byte >> (2 * k)) & 0x03u));
            out16[4 * g + k] = static_cast<int8_t>(shifter_dequant_elem(q, a_g, r_g, m, l, d, 7));
        }
    }
}

// Unbroken full-K INT32 dot product over SQ4 pairs (emulates gfx1101 v_dot4_i32_iu8 / sudot4)
inline int32_t dot_sq4_i32(
    const Sq4G8A2S2Pair* pairs,
    const int8_t* act_i8,
    uint32_t n_pairs
) noexcept {
    int32_t acc = 0;
    int8_t w16[16];
    for (uint32_t p = 0; p < n_pairs; ++p) {
        dequant_sq4_pair_i8(pairs[p], w16);
        const int8_t* a = act_i8 + (p * 16u);
        for (int i = 0; i < 16; ++i) {
            acc += static_cast<int32_t>(w16[i]) * static_cast<int32_t>(a[i]);
        }
    }
    return acc;
}

// In-place Fast Walsh-Hadamard Transform (H_128 / H_512) for outlier smoothing
inline void fwht_inplace(float* x, uint32_t n) noexcept {
    for (uint32_t len = 1; len < n; len <<= 1) {
        for (uint32_t i = 0; i < n; i += (len << 1)) {
            for (uint32_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
        }
    }
}

}  // namespace shifter
}  // namespace kernels
}  // namespace strata
