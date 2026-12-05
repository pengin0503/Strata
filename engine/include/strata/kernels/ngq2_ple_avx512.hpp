#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__AVX512F__) && defined(__AVX512VBMI__)
#include <immintrin.h>
#endif

namespace strata {
namespace kernels {
namespace ngq2_ple {

// Opt-in runtime toggle (default OFF)
inline bool ngq2_ple_avx512_enabled() {
    const char* env = std::getenv("STRATA_NGQ2_PLE_AVX512");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

// Verified NGQ2 / Conditional Program 2-bit QTIP Bitshift Trellis constants (arXiv:2610.21810)
constexpr int kTrellisStateBits = 16;   // L = 16 (65,536 states)
constexpr int kBitsPerValue     = 2;    // K = 2
constexpr int kValuesPerStep    = 2;    // V = 2 (kV = 4 bits = 1 nibble/step)
constexpr int kTlutBits         = 9;    // Q = 9 (512 x 2 fp32 = 4 KB, fits Zen 5 48 KB L1D)
constexpr int kTlutEntries      = 512;

// Exact Qwen4-35B-A3B PLE (d=2048) vs Qwen3.8-Flash-Next PLE (d=160) storage math
constexpr int    kQwen4PleDim       = 2048;
constexpr int    kQwen4RowBytes     = kQwen4PleDim / 4;  // 512 B = 8 x 64 B cache lines
constexpr double kQwen4Ngq2Bpp      = 2.0 + (16.0 / kQwen4PleDim);  // 2.0078125 bpp -> 5.14 GB total
constexpr int    kFlashNextPleDim   = 160;
constexpr int    kFlashNextRowBytes = kFlashNextPleDim / 4;  // 40 B/row

// Convert IEEE-754 bf16 (uint16_t) to fp32
inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

// Exact QTIP quantlut_sym hash: h = s * (s + 1), idx = (h >> 6) & 0x1FF, sign0 = bit 15
inline void decode_state_scalar(
    uint16_t state,
    const float (*tlut)[2],
    float gain,
    float& out0,
    float& out1) {
    const uint32_t s = static_cast<uint32_t>(state);
    const uint32_t h = (s + 1u) * s;
    const uint32_t idx = (h >> 6) & 0x1FFu;
    const float sflp = ((h >> 15) & 1u) ? -1.0f : 1.0f;
    out0 = tlut[idx][0] * sflp * gain;
    out1 = tlut[idx][1] * gain;
}

// Extract 16-bit tail-biting sliding-window trellis state for step `t` (0 <= t < n_bytes * 2)
// High nibble first: byte b stores symbol 2b in [7:4] and 2b+1 in [3:0].
inline uint16_t extract_tail_biting_state(const uint8_t* sym, int n_bytes, int step) {
    const int b = step >> 1;
    const int b0 = b % n_bytes;
    const int b1 = (b + 1) % n_bytes;
    if ((step & 1) == 0) {
        return static_cast<uint16_t>((static_cast<uint16_t>(sym[b0]) << 8) |
                                      static_cast<uint16_t>(sym[b1]));
    }
    const int b2 = (b + 2) % n_bytes;
    const uint32_t w = (static_cast<uint32_t>(sym[b0]) << 16)
                     | (static_cast<uint32_t>(sym[b1]) << 8)
                     | static_cast<uint32_t>(sym[b2]);
    return static_cast<uint16_t>((w >> 4) & 0xFFFFu);
}

// Portable bit-exact reference decoder for any even dimension d (160, 2048, etc.)
inline void decode_ngq2_row_scalar(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    float* __restrict out_fp32) {
    const int n_bytes = dim / 4;
    const int n_steps = dim / 2;
    const float gain = bf16_to_fp32(gain_bf16);
    for (int t = 0; t < n_steps; ++t) {
        const uint16_t s = extract_tail_biting_state(sym, n_bytes, t);
        decode_state_scalar(s, tlut, gain, out_fp32[2 * t], out_fp32[2 * t + 1]);
    }
}

#if defined(__AVX512F__) && defined(__AVX512VBMI__)
// Zen 5 (Ryzen 7 9700X) AVX-512 VBMI fast-path:
// Uses _mm512_maskz_permutexvar_epi8 + unrolled scalar 64-bit L1D loads (avoids 64-uop VPGATHERDD).
inline void decode_16_steps_avx512(
    const uint8_t* __restrict window10,
    const uint64_t* __restrict tlut_u64,
    __m512 vgain,
    float* __restrict out_fp32) {
    alignas(64) uint8_t raw_buf[64] = {};
    std::memcpy(raw_buf, window10, 10);
    __m512i raw = _mm512_load_si512(raw_buf);

    // Per 32-bit lane: even step k -> {k+1, k, 0, 0} >> 0; odd step k -> {k+2, k+1, k, 0} >> 4
    alignas(64) static constexpr uint8_t kPermIdx[64] = {
        1, 0, 0, 0,  2, 1, 0, 0,
        2, 1, 0, 0,  3, 2, 1, 0,
        3, 2, 0, 0,  4, 3, 2, 0,
        4, 3, 0, 0,  5, 4, 3, 0,
        5, 4, 0, 0,  6, 5, 4, 0,
        6, 5, 0, 0,  7, 6, 5, 0,
        7, 6, 0, 0,  8, 7, 6, 0,
        8, 7, 0, 0,  9, 8, 7, 0
    };
    const __m512i perm_idx = _mm512_load_si512(kPermIdx);
    const __mmask64 lane_mask = 0x7373737373737373ULL;
    const __m512i vshift = _mm512_setr_epi32(0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4);
    __m512i w = _mm512_maskz_permutexvar_epi8(lane_mask, perm_idx, raw);
    __m512i s = _mm512_and_epi32(_mm512_srlv_epi32(w, vshift), _mm512_set1_epi32(0xFFFF));

    // HYB hash: h = s * (s + 1)
    __m512i h = _mm512_add_epi32(_mm512_mullo_epi32(s, s), s);
    __m512i vidx = _mm512_and_epi32(_mm512_srli_epi32(h, 6), _mm512_set1_epi32(511));
    __m512i vsgn = _mm512_and_epi32(_mm512_slli_epi32(h, 16), _mm512_set1_epi32(0x80000000));

    alignas(64) uint32_t idx[16];
    alignas(64) uint64_t tmp[16];
    _mm512_store_si512(idx, vidx);
    for (int i = 0; i < 16; ++i) {
        tmp[i] = tlut_u64[idx[i]];
    }

    const __m512i zero = _mm512_setzero_si512();
    const __m512i lo_perm = _mm512_setr_epi32(0, 16, 1, 16, 2, 16, 3, 16, 4, 16, 5, 16, 6, 16, 7, 16);
    const __m512i hi_perm = _mm512_setr_epi32(8, 16, 9, 16, 10, 16, 11, 16, 12, 16, 13, 16, 14, 16, 15, 16);
    __m512i sgn0 = _mm512_permutex2var_epi32(vsgn, lo_perm, zero);
    __m512i sgn1 = _mm512_permutex2var_epi32(vsgn, hi_perm, zero);

    __m512i p0 = _mm512_xor_si512(_mm512_load_si512(&tmp[0]), sgn0);
    __m512i p1 = _mm512_xor_si512(_mm512_load_si512(&tmp[8]), sgn1);
    _mm512_storeu_ps(out_fp32 + 0,  _mm512_mul_ps(_mm512_castsi512_ps(p0), vgain));
    _mm512_storeu_ps(out_fp32 + 16, _mm512_mul_ps(_mm512_castsi512_ps(p1), vgain));
}
#endif

// Dispatch entry point: uses Zen 5 AVX-512 VBMI when compiled with -mavx512vbmi, else scalar
inline void decode_ngq2_row(
    const uint8_t* __restrict sym,
    int dim,
    uint16_t gain_bf16,
    const float (*tlut)[2],
    float* __restrict out_fp32) {
#if defined(__AVX512F__) && defined(__AVX512VBMI__)
    if ((dim % 32) == 0) {
        const int n_bytes = dim / 4;
        const int n_chunks = dim / 32;  // 8 bytes -> 16 steps -> 32 floats
        const uint64_t* tlut_u64 = reinterpret_cast<const uint64_t*>(tlut);
        const __m512 vgain = _mm512_set1_ps(bf16_to_fp32(gain_bf16));
        for (int c = 0; c < n_chunks - 1; ++c) {
            decode_16_steps_avx512(sym + c * 8, tlut_u64, vgain, out_fp32 + c * 32);
        }
        uint8_t wrap10[10];
        std::memcpy(wrap10, sym + (n_bytes - 8), 8);
        wrap10[8] = sym[0];
        wrap10[9] = sym[1];
        decode_16_steps_avx512(wrap10, tlut_u64, vgain, out_fp32 + (n_chunks - 1) * 32);
        return;
    }
#endif
    decode_ngq2_row_scalar(sym, dim, gain_bf16, tlut, out_fp32);
}

}  // namespace ngq2_ple
}  // namespace kernels
}  // namespace strata
