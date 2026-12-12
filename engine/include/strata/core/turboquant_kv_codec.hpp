// SPDX-License-Identifier: MIT
// engine/include/strata/core/turboquant_kv_codec.hpp
//
// Pack 19 Lane 6 (Track B: SOTA Inference Harvest)
// TurboQuant (ICLR 2026) + UltraQuant (2026) + StreamingLLM Attention-Sink Protection
// Asymmetric Hadamard KV Codec for high-compression, near-lossless long-context KV caching
// targeting RX 7800 XT (16 GiB) and dual-GPU (28 GiB) deployments.
//
// Hard Invariants:
//   1. FP8 is STRICTLY FORBIDDEN (STRATA_KV_FP8=0 invariant). Any FP8 format or request
//      is explicitly rejected.
//   2. Dynamic environment toggle turboquant_kv_enabled() reads STRATA_TURBOQUANT_KV on
//      every call (never static-const cached; default OFF).
//   3. Data-oblivious Randomized Hadamard Transform (RHT = FWHT * D) spreads channel
//      outliers without per-model calibration.
//   4. Asymmetric K/V quantization:
//        - Keys (K):   Rotated symmetric Q8_0 (int8_t + FP16/FP32 per-head scale).
//        - Values (V): Rotated 3-bit (8-level) or 4-bit (16-level) Lloyd-Max
//                      Gaussian-optimal non-uniform codebook with per-group RMS scale
//                      and bit-packed storage (3-bit: 8 vals -> 3 bytes; 4-bit: 2 vals -> 1 byte).
//   5. Attention-Sink + Local-Window Guard (TurboQuantTierPolicy): keeps the first
//      sink_tokens (default 8) and most recent recent_window (default 128) tokens
//      uncompressed (FP16/FP32), compressing only middle tokens.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kTurboQuantKvEnvVar = "STRATA_TURBOQUANT_KV";
inline constexpr const char* kKvFp8EnvVar = "STRATA_KV_FP8";
inline constexpr uint64_t kDefaultRademacherSeed = 0x545552424F515631ULL;  // "TURBOQV1"
inline constexpr float kZeroNormEpsilon = 1e-12f;

// ---------------------------------------------------------------------------
// Environment toggles & hard FP8-rejection invariant
// ---------------------------------------------------------------------------

inline bool parse_env_flag_true(const char* raw) noexcept {
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  if (std::strcmp(raw, "1") == 0) {
    return true;
  }
  auto eq_icase = [](const char* a, const char* b) noexcept -> bool {
    while (*a != '\0' && *b != '\0') {
      char ca = *a;
      char cb = *b;
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
      if (ca != cb) return false;
      ++a;
      ++b;
    }
    return *a == '\0' && *b == '\0';
  };
  return eq_icase(raw, "true") || eq_icase(raw, "on") || eq_icase(raw, "yes");
}

inline bool parse_env_flag_explicit_false(const char* raw) noexcept {
  if (raw == nullptr || raw[0] == '\0') {
    return true;
  }
  if (std::strcmp(raw, "0") == 0) {
    return true;
  }
  auto eq_icase = [](const char* a, const char* b) noexcept -> bool {
    while (*a != '\0' && *b != '\0') {
      char ca = *a;
      char cb = *b;
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
      if (ca != cb) return false;
      ++a;
      ++b;
    }
    return *a == '\0' && *b == '\0';
  };
  return eq_icase(raw, "false") || eq_icase(raw, "off") || eq_icase(raw, "no");
}

/// Dynamic runtime toggle reading STRATA_TURBOQUANT_KV on every invocation.
/// NEVER static-const cached. Default OFF when unset or "0".
inline bool turboquant_kv_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  const char* raw = std::getenv(kTurboQuantKvEnvVar);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  return parse_env_flag_true(raw);
}

/// Returns true if STRATA_KV_FP8 was erroneously requested in the environment
/// (any non-empty value other than "0"/"false"/"off"/"no").
/// Callers MUST treat this as a hard invariant violation and never enable FP8.
inline bool kv_fp8_env_requested() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
  const char* raw = std::getenv(kKvFp8EnvVar);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
  return !parse_env_flag_explicit_false(raw);
}

// ---------------------------------------------------------------------------
// Quantization formats (FP8 explicitly forbidden)
// ---------------------------------------------------------------------------

enum class KvQuantFormat : uint8_t {
  FP16 = 0,
  FP32 = 1,
  Q8_0 = 2,
  LLOYD_MAX_3BIT = 3,
  LLOYD_MAX_4BIT = 4,
  FP8_E4M3_FORBIDDEN = 5,
  FP8_E5M2_FORBIDDEN = 6,
};

constexpr bool is_fp8_format(KvQuantFormat fmt) noexcept {
  return fmt == KvQuantFormat::FP8_E4M3_FORBIDDEN ||
         fmt == KvQuantFormat::FP8_E5M2_FORBIDDEN;
}

constexpr bool is_allowed_kv_format(KvQuantFormat fmt) noexcept {
  return !is_fp8_format(fmt) &&
         (fmt == KvQuantFormat::FP16 || fmt == KvQuantFormat::FP32 ||
          fmt == KvQuantFormat::Q8_0 || fmt == KvQuantFormat::LLOYD_MAX_3BIT ||
          fmt == KvQuantFormat::LLOYD_MAX_4BIT);
}

/// Explicitly validates that a format is not FP8 and that STRATA_KV_FP8=0 invariant holds.
inline bool validate_no_fp8(KvQuantFormat fmt, bool check_env = true) noexcept {
  if (is_fp8_format(fmt) || !is_allowed_kv_format(fmt)) {
    return false;
  }
  if (check_env && kv_fp8_env_requested()) {
    return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Portable IEEE-754 binary16 (FP16) conversion helpers for compact scales
// ---------------------------------------------------------------------------

inline uint16_t float_to_fp16(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint32_t sign = (bits >> 16) & 0x8000u;
  const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
  uint32_t mant = bits & 0x7FFFFFu;

  if (exp == 128) {
    // Inf or NaN
    if (mant == 0) {
      return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
  }
  if (exp > 15) {
    // Clamp overflow to max finite FP16 (65504.0) to avoid introducing Inf scales
    return static_cast<uint16_t>(sign | 0x7BFFu);
  }
  if (exp < -14) {
    if (exp < -24) {
      return static_cast<uint16_t>(sign);
    }
    mant |= 0x800000u;
    const uint32_t shift = static_cast<uint32_t>(-14 - exp + 13);
    const uint32_t rounded = (mant + (1u << (shift - 1u))) >> shift;
    return static_cast<uint16_t>(sign | rounded);
  }

  const uint32_t h_exp = static_cast<uint32_t>(exp + 15) << 10;
  // Round-to-nearest-even
  const uint32_t lsb = (mant >> 13) & 1u;
  const uint32_t round_bias = 0xFFFu + lsb;
  uint32_t h_mant = (mant + round_bias) >> 13;
  if (h_mant == 0x400u) {
    if (exp == 15) {
      // Carry out of max finite exponent would yield Inf (0x7C00); clamp to 65504.0 (0x7BFF).
      return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    return static_cast<uint16_t>(sign | (h_exp + 0x400u));
  }
  return static_cast<uint16_t>(sign | h_exp | (h_mant & 0x3FFu));
}

inline float fp16_to_float(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;

  if (exp == 0) {
    if (mant == 0) {
      return std::bit_cast<float>(sign);
    }
    // Subnormal
    int32_t e = -14;
    while ((mant & 0x400u) == 0) {
      mant <<= 1;
      --e;
    }
    mant &= 0x3FFu;
    const uint32_t f_bits =
        sign | (static_cast<uint32_t>(e + 127) << 23) | (mant << 13);
    return std::bit_cast<float>(f_bits);
  }
  if (exp == 31) {
    const uint32_t f_bits = sign | 0x7F800000u | (mant << 13);
    return std::bit_cast<float>(f_bits);
  }
  const uint32_t f_bits = sign | ((exp + 112u) << 23) | (mant << 13);
  return std::bit_cast<float>(f_bits);
}

// ---------------------------------------------------------------------------
// Power-of-2 validation, deterministic Rademacher signs & normalized FWHT
// ---------------------------------------------------------------------------

constexpr bool is_power_of_two(int n) noexcept {
  return n > 0 && (n & (n - 1)) == 0;
}

/// Supported transformer head dimensions for TurboQuant FWHT (64, 128, 256).
constexpr bool is_supported_head_dim(int dim) noexcept {
  return dim == 64 || dim == 128 || dim == 256;
}

/// Deterministic splitmix64-derived Rademacher sign (+1.0f or -1.0f).
constexpr float rademacher_sign(int index, uint64_t seed = kDefaultRademacherSeed) noexcept {
  uint64_t z = seed + (static_cast<uint64_t>(static_cast<uint32_t>(index)) + 1ULL) * 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  z = z ^ (z >> 31);
  return (z & 1ULL) == 0ULL ? 1.0f : -1.0f;
}

/// Applies deterministic Rademacher diagonal sign-flip D in-place.
inline bool apply_rademacher_inplace(float* x, int dim,
                                     uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (x == nullptr || !is_power_of_two(dim)) {
    return false;
  }
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) {
      return false;
    }
  }
  for (int i = 0; i < dim; ++i) {
    x[i] *= rademacher_sign(i, seed);
  }
  return true;
}

/// In-place normalized Walsh-Hadamard Transform (orthogonal & involutory):
///   ||FWHT(x)||_2 == ||x||_2
///   FWHT(FWHT(x)) == x
/// Supports power-of-2 head dimensions (specifically 64, 128, 256, and any power-of-2 >= 2).
inline bool fwht_inplace(float* x, int dim) noexcept {
  if (x == nullptr || dim < 2 || !is_power_of_two(dim)) {
    return false;
  }
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(x[i])) {
      return false;
    }
  }

  for (int len = 1; len < dim; len <<= 1) {
    const int step = len << 1;
    for (int i = 0; i < dim; i += step) {
      for (int j = 0; j < len; ++j) {
        const float u = x[i + j];
        const float v = x[i + j + len];
        x[i + j] = u + v;
        x[i + j + len] = u - v;
      }
    }
  }

  const float inv_sqrt_dim = 1.0f / std::sqrt(static_cast<float>(dim));
  for (int i = 0; i < dim; ++i) {
    x[i] *= inv_sqrt_dim;
    if (!std::isfinite(x[i])) {
      return false;
    }
  }
  return true;
}

/// Forward Randomized Hadamard Transform: y = FWHT(D * x).
/// Orthogonal (||y|| == ||x||) and data-obliviously spreads outlier channels.
inline bool rht_forward_inplace(float* x, int dim,
                                uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!apply_rademacher_inplace(x, dim, seed)) {
    return false;
  }
  return fwht_inplace(x, dim);
}

/// Inverse Randomized Hadamard Transform: x = D * FWHT(y).
/// Exact inverse of rht_forward_inplace: rht_inverse(rht_forward(x)) == x.
inline bool rht_inverse_inplace(float* x, int dim,
                                uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (!fwht_inplace(x, dim)) {
    return false;
  }
  return apply_rademacher_inplace(x, dim, seed);
}

// ---------------------------------------------------------------------------
// Lloyd-Max Gaussian-optimal non-uniform codebooks for N(0, 1) (Max, 1960)
// ---------------------------------------------------------------------------

/// 3-bit (8-level) Lloyd-Max optimal centroids for standard normal N(0, 1).
inline constexpr std::array<float, 8> kLloydMax3BitCentroids = {
    -2.151946f, -1.343909f, -0.756005f, -0.245094f,
     0.245094f,  0.756005f,  1.343909f,  2.151946f,
};

/// 3-bit midpoint decision thresholds (7 boundaries separating 8 levels).
inline constexpr std::array<float, 7> kLloydMax3BitThresholds = {
    -1.747928f, -1.049957f, -0.500550f, 0.0f,
     0.500550f,  1.049957f,  1.747928f,
};

/// 4-bit (16-level) Lloyd-Max optimal centroids for standard normal N(0, 1).
inline constexpr std::array<float, 16> kLloydMax4BitCentroids = {
    -2.732593f, -2.069017f, -1.618049f, -1.256225f,
    -0.942343f, -0.656757f, -0.388051f, -0.128399f,
     0.128399f,  0.388051f,  0.656757f,  0.942343f,
     1.256225f,  1.618049f,  2.069017f,  2.732593f,
};

/// 4-bit midpoint decision thresholds (15 boundaries separating 16 levels).
inline constexpr std::array<float, 15> kLloydMax4BitThresholds = {
    -2.400805f, -1.843533f, -1.437137f, -1.099284f,
    -0.799550f, -0.522404f, -0.258225f,  0.0f,
     0.258225f,  0.522404f,  0.799550f,  1.099284f,
     1.437137f,  1.843533f,  2.400805f,
};

constexpr uint8_t quantize_scalar_lloyd_3bit(float z) noexcept {
  uint8_t idx = 0;
  for (std::size_t i = 0; i < kLloydMax3BitThresholds.size(); ++i) {
    if (z >= kLloydMax3BitThresholds[i]) {
      idx = static_cast<uint8_t>(i + 1);
    } else {
      break;
    }
  }
  return idx;
}

constexpr uint8_t quantize_scalar_lloyd_4bit(float z) noexcept {
  uint8_t idx = 0;
  for (std::size_t i = 0; i < kLloydMax4BitThresholds.size(); ++i) {
    if (z >= kLloydMax4BitThresholds[i]) {
      idx = static_cast<uint8_t>(i + 1);
    } else {
      break;
    }
  }
  return idx;
}

// ---------------------------------------------------------------------------
// Bit-packing helpers (3-bit: 8 values -> 3 bytes; 4-bit: 2 values -> 1 byte)
// ---------------------------------------------------------------------------

constexpr std::size_t packed_v_payload_bytes(int dim, int bits) noexcept {
  if (dim <= 0) return 0;
  if (bits == 3) {
    return (static_cast<std::size_t>(dim) / 8u) * 3u;
  }
  if (bits == 4) {
    return static_cast<std::size_t>(dim) / 2u;
  }
  return 0;
}

/// Packs 8 3-bit indices (each in [0, 7]) into 3 bytes (little-endian bitstream).
inline void pack_8x3bit(const uint8_t in[8], uint8_t out[3]) noexcept {
  const uint32_t w =
      (static_cast<uint32_t>(in[0] & 0x7u) << 0) |
      (static_cast<uint32_t>(in[1] & 0x7u) << 3) |
      (static_cast<uint32_t>(in[2] & 0x7u) << 6) |
      (static_cast<uint32_t>(in[3] & 0x7u) << 9) |
      (static_cast<uint32_t>(in[4] & 0x7u) << 12) |
      (static_cast<uint32_t>(in[5] & 0x7u) << 15) |
      (static_cast<uint32_t>(in[6] & 0x7u) << 18) |
      (static_cast<uint32_t>(in[7] & 0x7u) << 21);
  out[0] = static_cast<uint8_t>(w & 0xFFu);
  out[1] = static_cast<uint8_t>((w >> 8) & 0xFFu);
  out[2] = static_cast<uint8_t>((w >> 16) & 0xFFu);
}

/// Unpacks 3 bytes into 8 3-bit indices (each in [0, 7]).
inline void unpack_8x3bit(const uint8_t in[3], uint8_t out[8]) noexcept {
  const uint32_t w =
      static_cast<uint32_t>(in[0]) |
      (static_cast<uint32_t>(in[1]) << 8) |
      (static_cast<uint32_t>(in[2]) << 16);
  out[0] = static_cast<uint8_t>((w >> 0) & 0x7u);
  out[1] = static_cast<uint8_t>((w >> 3) & 0x7u);
  out[2] = static_cast<uint8_t>((w >> 6) & 0x7u);
  out[3] = static_cast<uint8_t>((w >> 9) & 0x7u);
  out[4] = static_cast<uint8_t>((w >> 12) & 0x7u);
  out[5] = static_cast<uint8_t>((w >> 15) & 0x7u);
  out[6] = static_cast<uint8_t>((w >> 18) & 0x7u);
  out[7] = static_cast<uint8_t>((w >> 21) & 0x7u);
}

/// Packs 2 4-bit indices (each in [0, 15]) into 1 byte.
constexpr uint8_t pack_2x4bit(uint8_t lo, uint8_t hi) noexcept {
  return static_cast<uint8_t>((lo & 0x0Fu) | ((hi & 0x0Fu) << 4));
}

constexpr void unpack_2x4bit(uint8_t packed, uint8_t& lo, uint8_t& hi) noexcept {
  lo = static_cast<uint8_t>(packed & 0x0Fu);
  hi = static_cast<uint8_t>((packed >> 4) & 0x0Fu);
}

// ---------------------------------------------------------------------------
// Keys (K): Rotated symmetric Q8_0 (int8_t + per-head FP32/FP16 scale)
// ---------------------------------------------------------------------------

struct QuantizedKeyQ8 {
  int dim = 0;
  float scale_f32 = 0.0f;
  uint16_t scale_f16 = 0;
  std::vector<int8_t> data;

  std::size_t storage_bytes(bool use_fp16_scale = true) const noexcept {
    return data.size() * sizeof(int8_t) + (use_fp16_scale ? sizeof(uint16_t) : sizeof(float));
  }
};

/// Quantizes a Key head vector into rotated symmetric Q8_0.
/// Guards against NaN/Inf and zero-norm inputs.
inline bool quantize_k_rotated_q8(const float* k_in, int dim,
                                  int8_t* out_q8, float* out_scale_f32,
                                  uint16_t* out_scale_f16 = nullptr,
                                  uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (k_in == nullptr || out_q8 == nullptr || out_scale_f32 == nullptr ||
      !is_power_of_two(dim) || dim < 2) {
    return false;
  }

  std::vector<float> rot(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(k_in[i])) {
      return false;
    }
    rot[static_cast<std::size_t>(i)] = k_in[i];
  }

  if (!rht_forward_inplace(rot.data(), dim, seed)) {
    return false;
  }

  float max_abs = 0.0f;
  for (int i = 0; i < dim; ++i) {
    const float a = std::fabs(rot[static_cast<std::size_t>(i)]);
    if (a > max_abs) max_abs = a;
  }

  if (!std::isfinite(max_abs) || max_abs <= kZeroNormEpsilon) {
    *out_scale_f32 = 0.0f;
    if (out_scale_f16 != nullptr) *out_scale_f16 = 0;
    std::memset(out_q8, 0, static_cast<std::size_t>(dim));
    return true;
  }

  const float scale = max_abs / 127.0f;
  const float inv_scale = 127.0f / max_abs;
  *out_scale_f32 = scale;
  if (out_scale_f16 != nullptr) {
    *out_scale_f16 = float_to_fp16(scale);
  }

  for (int i = 0; i < dim; ++i) {
    const float scaled = rot[static_cast<std::size_t>(i)] * inv_scale;
    const int q = static_cast<int>(std::lround(scaled));
    out_q8[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
  }
  return true;
}

inline bool quantize_k_rotated_q8(const float* k_in, int dim,
                                  QuantizedKeyQ8& out,
                                  uint64_t seed = kDefaultRademacherSeed) {
  if (!is_power_of_two(dim) || dim < 2) {
    return false;
  }
  out.dim = dim;
  out.data.resize(static_cast<std::size_t>(dim));
  return quantize_k_rotated_q8(k_in, dim, out.data.data(), &out.scale_f32, &out.scale_f16, seed);
}

/// Dequantizes a rotated Q8_0 Key back to original space (or leaves in rotated space if inverse_rotate=false).
inline bool dequantize_k_rotated_q8(const int8_t* k_q8, float scale, int dim,
                                    float* out_k, bool inverse_rotate = true,
                                    uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (k_q8 == nullptr || out_k == nullptr || !is_power_of_two(dim) || dim < 2) {
    return false;
  }
  if (!std::isfinite(scale) || scale < 0.0f) {
    return false;
  }
  if (scale <= kZeroNormEpsilon) {
    for (int i = 0; i < dim; ++i) {
      out_k[i] = 0.0f;
    }
    return true;
  }
  for (int i = 0; i < dim; ++i) {
    const float v = static_cast<float>(k_q8[i]) * scale;
    if (!std::isfinite(v)) {
      return false;
    }
    out_k[i] = v;
  }
  if (inverse_rotate) {
    return rht_inverse_inplace(out_k, dim, seed);
  }
  return true;
}

/// Fast rotated inner-product helper <q_rotated, dequant(k_rot_q8)> with NaN/Inf/zero-norm guards.
/// Since RHT is orthogonal, <RHT(q), RHT(k)> == <q, k>, avoiding inverse-rotating K on every decode step.
inline float dot_rotated_q8_f32(const float* q_rotated, const int8_t* k_rot_q8,
                                float k_scale, int dim) noexcept {
  if (q_rotated == nullptr || k_rot_q8 == nullptr || dim <= 0) {
    return 0.0f;
  }
  if (!std::isfinite(k_scale) || k_scale <= kZeroNormEpsilon) {
    return 0.0f;
  }
  double acc = 0.0;
  for (int i = 0; i < dim; ++i) {
    const float qv = q_rotated[i];
    if (!std::isfinite(qv)) {
      return 0.0f;
    }
    acc += static_cast<double>(qv) * static_cast<double>(k_rot_q8[i]);
  }
  const float result = static_cast<float>(acc * static_cast<double>(k_scale));
  return std::isfinite(result) ? result : 0.0f;
}

/// Checked variant returning false on invalid pointer, invalid dim, or NaN/Inf inputs.
inline bool dot_rotated_q8_f32_checked(const float* q_rotated, const int8_t* k_rot_q8,
                                       float k_scale, int dim, float& out_dot) noexcept {
  out_dot = 0.0f;
  if (q_rotated == nullptr || k_rot_q8 == nullptr || dim <= 0) {
    return false;
  }
  if (!std::isfinite(k_scale) || k_scale < 0.0f) {
    return false;
  }
  if (k_scale <= kZeroNormEpsilon) {
    for (int i = 0; i < dim; ++i) {
      if (!std::isfinite(q_rotated[i])) {
        return false;
      }
    }
    out_dot = 0.0f;
    return true;
  }
  double acc = 0.0;
  for (int i = 0; i < dim; ++i) {
    const float qv = q_rotated[i];
    if (!std::isfinite(qv)) {
      return false;
    }
    acc += static_cast<double>(qv) * static_cast<double>(k_rot_q8[i]);
  }
  const float result = static_cast<float>(acc * static_cast<double>(k_scale));
  if (!std::isfinite(result)) {
    return false;
  }
  out_dot = result;
  return true;
}

// ---------------------------------------------------------------------------
// Values (V): Rotated 3-bit / 4-bit Lloyd-Max non-uniform codebook + bit-packing
// ---------------------------------------------------------------------------

struct QuantizedValuePacked {
  int dim = 0;
  int bits = 3;          // 3 or 4
  int group_size = 0;    // divisor of dim, multiple of 8 (or dim for per-head)
  std::vector<float> group_scales_f32;
  std::vector<uint16_t> group_scales_f16;
  std::vector<uint8_t> packed;

  std::size_t storage_bytes(bool use_fp16_scale = true) const noexcept {
    const std::size_t scale_bytes =
        use_fp16_scale ? (group_scales_f16.size() * sizeof(uint16_t))
                       : (group_scales_f32.size() * sizeof(float));
    return packed.size() + scale_bytes;
  }
};

/// Quantizes a Value head vector using RHT + per-group RMS scale + 3-bit or 4-bit Lloyd-Max centroids.
/// Packs 8 x 3-bit values into 3 bytes, or 2 x 4-bit values into 1 byte.
inline bool quantize_v_rotated_lloyd(const float* v_in, int dim, int bits,
                                     int group_size, QuantizedValuePacked& out,
                                     uint64_t seed = kDefaultRademacherSeed) {
  if (v_in == nullptr || !is_power_of_two(dim) || dim < 8) {
    return false;
  }
  if (bits != 3 && bits != 4) {
    return false;
  }
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) {
    return false;
  }

  std::vector<float> rot(static_cast<std::size_t>(dim));
  for (int i = 0; i < dim; ++i) {
    if (!std::isfinite(v_in[i])) {
      return false;
    }
    rot[static_cast<std::size_t>(i)] = v_in[i];
  }

  if (!rht_forward_inplace(rot.data(), dim, seed)) {
    return false;
  }

  const int num_groups = dim / eff_group;
  out.dim = dim;
  out.bits = bits;
  out.group_size = eff_group;
  out.group_scales_f32.assign(static_cast<std::size_t>(num_groups), 0.0f);
  out.group_scales_f16.assign(static_cast<std::size_t>(num_groups), 0);
  out.packed.assign(packed_v_payload_bytes(dim, bits), 0);

  std::vector<uint8_t> indices(static_cast<std::size_t>(dim), 0);

  for (int g = 0; g < num_groups; ++g) {
    const int base = g * eff_group;
    double sum_sq = 0.0;
    for (int i = 0; i < eff_group; ++i) {
      const double val = static_cast<double>(rot[static_cast<std::size_t>(base + i)]);
      sum_sq += val * val;
    }
    const float rms = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(eff_group)));
    if (!std::isfinite(rms) || rms <= kZeroNormEpsilon) {
      out.group_scales_f32[static_cast<std::size_t>(g)] = 0.0f;
      out.group_scales_f16[static_cast<std::size_t>(g)] = 0;
      for (int i = 0; i < eff_group; ++i) {
        indices[static_cast<std::size_t>(base + i)] = 0;
      }
      continue;
    }

    out.group_scales_f32[static_cast<std::size_t>(g)] = rms;
    out.group_scales_f16[static_cast<std::size_t>(g)] = float_to_fp16(rms);
    const float inv_rms = 1.0f / rms;

    for (int i = 0; i < eff_group; ++i) {
      const float z = rot[static_cast<std::size_t>(base + i)] * inv_rms;
      indices[static_cast<std::size_t>(base + i)] =
          (bits == 3) ? quantize_scalar_lloyd_3bit(z) : quantize_scalar_lloyd_4bit(z);
    }
  }

  if (bits == 3) {
    std::size_t byte_pos = 0;
    for (int i = 0; i < dim; i += 8) {
      pack_8x3bit(&indices[static_cast<std::size_t>(i)], &out.packed[byte_pos]);
      byte_pos += 3;
    }
  } else {
    std::size_t byte_pos = 0;
    for (int i = 0; i < dim; i += 2) {
      out.packed[byte_pos++] = pack_2x4bit(indices[static_cast<std::size_t>(i)],
                                           indices[static_cast<std::size_t>(i + 1)]);
    }
  }
  return true;
}

/// Dequantizes bit-packed 3-bit or 4-bit Lloyd-Max Values with per-group RMS scales (FP32)
/// and NaN/Inf/zero-norm guards. Optionally applies inverse RHT to return original-space V.
inline bool dequant_v_packed(const uint8_t* packed, const float* group_scales,
                             int dim, int bits, int group_size, float* out_v,
                             bool inverse_rotate = true,
                             uint64_t seed = kDefaultRademacherSeed) noexcept {
  if (packed == nullptr || group_scales == nullptr || out_v == nullptr ||
      !is_power_of_two(dim) || dim < 8) {
    return false;
  }
  if (bits != 3 && bits != 4) {
    return false;
  }
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) {
    return false;
  }
  const int num_groups = dim / eff_group;
  for (int g = 0; g < num_groups; ++g) {
    if (!std::isfinite(group_scales[g]) || group_scales[g] < 0.0f) {
      return false;
    }
  }

  if (bits == 3) {
    std::size_t byte_pos = 0;
    uint8_t idx[8];
    for (int i = 0; i < dim; i += 8) {
      unpack_8x3bit(&packed[byte_pos], idx);
      byte_pos += 3;
      for (int k = 0; k < 8; ++k) {
        const int pos = i + k;
        const float scale = group_scales[pos / eff_group];
        const float v = (scale <= kZeroNormEpsilon)
                            ? 0.0f
                            : (kLloydMax3BitCentroids[idx[k]] * scale);
        if (!std::isfinite(v)) {
          return false;
        }
        out_v[pos] = v;
      }
    }
  } else {
    std::size_t byte_pos = 0;
    for (int i = 0; i < dim; i += 2) {
      uint8_t lo = 0;
      uint8_t hi = 0;
      unpack_2x4bit(packed[byte_pos++], lo, hi);
      const float s0 = group_scales[i / eff_group];
      const float s1 = group_scales[(i + 1) / eff_group];
      const float v0 = (s0 <= kZeroNormEpsilon) ? 0.0f : (kLloydMax4BitCentroids[lo] * s0);
      const float v1 = (s1 <= kZeroNormEpsilon) ? 0.0f : (kLloydMax4BitCentroids[hi] * s1);
      if (!std::isfinite(v0) || !std::isfinite(v1)) {
        return false;
      }
      out_v[i] = v0;
      out_v[i + 1] = v1;
    }
  }

  if (inverse_rotate) {
    return rht_inverse_inplace(out_v, dim, seed);
  }
  return true;
}

/// Convenience overload accepting FP16 per-group scales.
inline bool dequant_v_packed_f16(const uint8_t* packed, const uint16_t* group_scales_f16,
                                 int dim, int bits, int group_size, float* out_v,
                                 bool inverse_rotate = true,
                                 uint64_t seed = kDefaultRademacherSeed) {
  if (group_scales_f16 == nullptr || !is_power_of_two(dim) || dim < 8) {
    return false;
  }
  const int eff_group = (group_size <= 0) ? dim : group_size;
  if (eff_group < 8 || (dim % eff_group) != 0) {
    return false;
  }
  const int num_groups = dim / eff_group;
  std::vector<float> scales_f32(static_cast<std::size_t>(num_groups));
  for (int g = 0; g < num_groups; ++g) {
    scales_f32[static_cast<std::size_t>(g)] = fp16_to_float(group_scales_f16[g]);
  }
  return dequant_v_packed(packed, scales_f32.data(), dim, bits, eff_group, out_v,
                          inverse_rotate, seed);
}

inline bool dequant_v_packed(const QuantizedValuePacked& qv, float* out_v,
                             bool use_fp16_scales = false,
                             bool inverse_rotate = true,
                             uint64_t seed = kDefaultRademacherSeed) {
  if (!is_power_of_two(qv.dim) || qv.dim < 8 || (qv.bits != 3 && qv.bits != 4)) {
    return false;
  }
  const int eff_group = (qv.group_size <= 0) ? qv.dim : qv.group_size;
  if (eff_group < 8 || (qv.dim % eff_group) != 0) {
    return false;
  }
  const std::size_t expected_packed = packed_v_payload_bytes(qv.dim, qv.bits);
  const std::size_t expected_groups = static_cast<std::size_t>(qv.dim / eff_group);
  if (qv.packed.size() < expected_packed) {
    return false;
  }
  if (use_fp16_scales) {
    if (qv.group_scales_f16.size() < expected_groups) {
      return false;
    }
    return dequant_v_packed_f16(qv.packed.data(), qv.group_scales_f16.data(), qv.dim,
                                qv.bits, eff_group, out_v, inverse_rotate, seed);
  }
  if (qv.group_scales_f32.size() < expected_groups) {
    return false;
  }
  return dequant_v_packed(qv.packed.data(), qv.group_scales_f32.data(), qv.dim,
                          qv.bits, eff_group, out_v, inverse_rotate, seed);
}

// ---------------------------------------------------------------------------
// Attention-Sink + Local-Window Guard (TurboQuantTierPolicy)
// ---------------------------------------------------------------------------

enum class KvTokenTier : uint8_t {
  SINK_UNCOMPRESSED = 0,
  MIDDLE_TURBOQUANT = 1,
  RECENT_UNCOMPRESSED = 2,
};

struct KvMemoryCompressionStats {
  uint64_t fp16_baseline_bytes = 0;
  uint64_t turboquant_total_bytes = 0;
  uint32_t sink_token_count = 0;
  uint32_t middle_compressed_count = 0;
  uint32_t recent_token_count = 0;
  double compression_ratio = 1.0;        // fp16_baseline_bytes / turboquant_total_bytes
  double byte_reduction_fraction = 0.0;  // 1.0 - (turboquant_total_bytes / fp16_baseline_bytes)
};

struct TurboQuantTierPolicy {
  uint32_t sink_tokens = 8;
  uint32_t recent_window = 128;
  KvQuantFormat uncompressed_format = KvQuantFormat::FP16;
  KvQuantFormat key_format = KvQuantFormat::Q8_0;
  KvQuantFormat value_format = KvQuantFormat::LLOYD_MAX_3BIT;
  uint32_t v_group_size = 0;       // 0 => per-head (head_dim)
  bool use_fp16_scales = true;     // 2-byte FP16 scale per head/group (standard Q8_0 style)

  /// Validates policy invariants, explicitly rejecting any FP8 mode.
  bool is_valid(bool check_fp8_env = true) const noexcept {
    if (!validate_no_fp8(uncompressed_format, check_fp8_env) ||
        !validate_no_fp8(key_format, check_fp8_env) ||
        !validate_no_fp8(value_format, check_fp8_env)) {
      return false;
    }
    if (uncompressed_format != KvQuantFormat::FP16 &&
        uncompressed_format != KvQuantFormat::FP32) {
      return false;
    }
    if (key_format != KvQuantFormat::Q8_0) {
      return false;
    }
    if (value_format != KvQuantFormat::LLOYD_MAX_3BIT &&
        value_format != KvQuantFormat::LLOYD_MAX_4BIT) {
      return false;
    }
    return true;
  }

  /// Classifies a token position in [0, total_tokens) into Sink, Middle (compressed), or Recent.
  KvTokenTier classify_token(uint32_t token_pos, uint32_t total_tokens) const noexcept {
    if (token_pos < sink_tokens) {
      return KvTokenTier::SINK_UNCOMPRESSED;
    }
    if (total_tokens <= recent_window || token_pos >= (total_tokens - recent_window)) {
      return KvTokenTier::RECENT_UNCOMPRESSED;
    }
    return KvTokenTier::MIDDLE_TURBOQUANT;
  }

  bool should_compress(uint32_t token_pos, uint32_t total_tokens) const noexcept {
    return classify_token(token_pos, total_tokens) == KvTokenTier::MIDDLE_TURBOQUANT;
  }

  /// Bytes per single uncompressed KV token-head (K + V).
  uint64_t uncompressed_kv_bytes_per_head(uint32_t head_dim) const noexcept {
    const uint64_t elem_bytes = (uncompressed_format == KvQuantFormat::FP32) ? 4ULL : 2ULL;
    return 2ULL * static_cast<uint64_t>(head_dim) * elem_bytes;
  }

  /// Bytes per single compressed KV token-head (K in Q8_0 + V in 3-bit or 4-bit Lloyd-Max).
  uint64_t compressed_kv_bytes_per_head(uint32_t head_dim) const noexcept {
    if (head_dim == 0) {
      return 0ULL;
    }
    const uint64_t scale_bytes = use_fp16_scales ? 2ULL : 4ULL;
    const uint64_t k_bytes = static_cast<uint64_t>(head_dim) + scale_bytes;
    const int v_bits = (value_format == KvQuantFormat::LLOYD_MAX_3BIT) ? 3 : 4;
    const uint32_t eff_group = (v_group_size == 0 || v_group_size > head_dim || (head_dim % v_group_size) != 0)
                                   ? head_dim
                                   : v_group_size;
    const uint64_t v_groups = static_cast<uint64_t>(head_dim / eff_group);
    const uint64_t v_bytes =
        static_cast<uint64_t>(packed_v_payload_bytes(static_cast<int>(head_dim), v_bits)) +
        v_groups * scale_bytes;
    return k_bytes + v_bytes;
  }

  /// Computes exact KV cache memory usage and compression ratio vs FP16 baseline.
  KvMemoryCompressionStats compute_memory_stats(uint32_t total_tokens,
                                                uint32_t head_dim,
                                                uint32_t num_kv_heads = 1,
                                                uint32_t num_layers = 1) const noexcept {
    KvMemoryCompressionStats stats{};
    if (total_tokens == 0 || head_dim == 0 || num_kv_heads == 0 || num_layers == 0 ||
        !is_valid(/*check_fp8_env=*/false)) {
      return stats;
    }

    const uint32_t actual_sink = std::min(sink_tokens, total_tokens);
    const uint32_t remaining = total_tokens - actual_sink;
    const uint32_t actual_recent = std::min(recent_window, remaining);
    const uint32_t actual_middle = remaining - actual_recent;

    stats.sink_token_count = actual_sink;
    stats.recent_token_count = actual_recent;
    stats.middle_compressed_count = actual_middle;

    const uint64_t heads_total =
        static_cast<uint64_t>(num_kv_heads) * static_cast<uint64_t>(num_layers);
    const uint64_t fp16_per_head = 2ULL * static_cast<uint64_t>(head_dim) * 2ULL;
    const uint64_t uncomp_per_head = uncompressed_kv_bytes_per_head(head_dim);
    const uint64_t comp_per_head = compressed_kv_bytes_per_head(head_dim);

    stats.fp16_baseline_bytes =
        static_cast<uint64_t>(total_tokens) * fp16_per_head * heads_total;
    stats.turboquant_total_bytes =
        (static_cast<uint64_t>(actual_sink + actual_recent) * uncomp_per_head +
         static_cast<uint64_t>(actual_middle) * comp_per_head) *
        heads_total;

    if (stats.turboquant_total_bytes > 0) {
      stats.compression_ratio =
          static_cast<double>(stats.fp16_baseline_bytes) /
          static_cast<double>(stats.turboquant_total_bytes);
      stats.byte_reduction_fraction =
          1.0 - (static_cast<double>(stats.turboquant_total_bytes) /
                 static_cast<double>(stats.fp16_baseline_bytes));
    }
    return stats;
  }
};

}  // namespace strata::core
