// SPDX-License-Identifier: MIT
// engine/include/strata/core/rope_aware_mla_quant.hpp
//
// Pack 20 Lane 9 (Track B: SOTA Harvest Wave 2)
// DeepSeek MLA + SnapMLA (2026) RoPE-Aware Heterogeneous Per-Token KV Quantizer
//
// Design:
//   Preserves the quantization-sensitive RoPE positional subspace (rope_dim, e.g. 64)
//   in high precision (IEEE-754 FP16 via pure C++20 bit-level conversion), while
//   quantizing the NoPE latent/content subspace (nope_dim, e.g. 512 for MLA or 128
//   for GQA) to symmetric per-token Q8_0 or packed Q4_0 with an FP32 scale.
//
// Hard Invariants:
//   1. FP8 is STRICTLY FORBIDDEN (STRATA_KV_FP8 == 0 compile-time & runtime guard).
//      Any FP8 format or STRATA_KV_FP8=1 environment request is explicitly rejected.
//   2. Dynamic environment toggle rope_aware_kv_quant_enabled() reads
//      STRATA_ROPE_AWARE_KV_QUANT on every call (NEVER static-const cached; default OFF).
//   3. Zero-allocation fused dot product dot_mla_query_token(...) computes
//      <q_rope, k_rope_f16> + <q_nope, k_nope_q> directly without materializing a
//      full dequantization buffer.
//   4. Full NaN/Inf, zero-norm, odd-dimension, and bounds safety.
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0,
              "STRATA_KV_FP8 must be 0: FP8 KV cache is strictly forbidden.");

namespace strata::core {

inline constexpr const char* kRopeAwareKvQuantEnvVar = "STRATA_ROPE_AWARE_KV_QUANT";
inline constexpr const char* kRopeAwareKvFp8EnvVar = "STRATA_KV_FP8";

namespace rope_mla_detail {

inline constexpr float kZeroNormEps = 1e-12f;
inline constexpr float kFp16MaxFinite = 65504.0f;
inline constexpr float kQ8MaxLevel = 127.0f;
inline constexpr float kQ4MaxLevel = 7.0f;  // Symmetric [-7, 7], stored with +8 bias in [1, 15]
inline constexpr uint8_t kQ4ZeroBias = 8u;
inline constexpr uint8_t kQ4ZeroByte = static_cast<uint8_t>((kQ4ZeroBias << 4) | kQ4ZeroBias);

inline bool parse_env_bool(const char* raw) noexcept {
  if (raw == nullptr || raw[0] == '\0') {
    return false;
  }
  auto is_ws = [](unsigned char c) noexcept -> bool {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
  };
  while (*raw != '\0' && is_ws(static_cast<unsigned char>(*raw))) {
    ++raw;
  }
  if (*raw == '\0') {
    return false;
  }
  auto eq_icase_trimmed = [&](const char* a, const char* b) noexcept -> bool {
    while (*a != '\0' && *b != '\0') {
      char ca = *a;
      char cb = *b;
      if (ca >= 'A' && ca <= 'Z') ca = static_cast<char>(ca - 'A' + 'a');
      if (cb >= 'A' && cb <= 'Z') cb = static_cast<char>(cb - 'A' + 'a');
      if (ca != cb) return false;
      ++a;
      ++b;
    }
    while (*a != '\0' && is_ws(static_cast<unsigned char>(*a))) {
      ++a;
    }
    return *a == '\0' && *b == '\0';
  };
  return eq_icase_trimmed(raw, "1") || eq_icase_trimmed(raw, "true") ||
         eq_icase_trimmed(raw, "on") || eq_icase_trimmed(raw, "yes");
}

inline constexpr bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
  if (a == 0ULL || b == 0ULL) {
    out = 0ULL;
    return true;
  }
  if (a > std::numeric_limits<uint64_t>::max() / b) {
    return false;
  }
  out = a * b;
  return true;
}

}  // namespace rope_mla_detail

// ---------------------------------------------------------------------------
// Dynamic Environment Toggles & Hard FP8 Rejection
// ---------------------------------------------------------------------------

/// Dynamic runtime toggle reading STRATA_ROPE_AWARE_KV_QUANT on every call.
/// NEVER static-const cached. Default OFF when unset or "0".
[[nodiscard]] inline bool rope_aware_kv_quant_enabled() noexcept {
  return rope_mla_detail::parse_env_bool(std::getenv(kRopeAwareKvQuantEnvVar));
}

/// Returns true if STRATA_KV_FP8 was erroneously enabled in the environment.
[[nodiscard]] inline bool rope_aware_kv_fp8_env_requested() noexcept {
  return rope_mla_detail::parse_env_bool(std::getenv(kRopeAwareKvFp8EnvVar));
}

// ---------------------------------------------------------------------------
// Formats & Status Codes
// ---------------------------------------------------------------------------

enum class RopeAwareNopeFormat : uint8_t {
  kQ8_0 = 0,         // Symmetric per-token int8 [-127, 127] + FP32 scale
  kQ4_0 = 1,         // Symmetric per-token packed 4-bit [-7, 7] (+8 bias) + FP32 scale
  kFp8E4M3 = 2,      // STRICTLY FORBIDDEN (rejected by all APIs)
  kFp8E5M2 = 3,      // STRICTLY FORBIDDEN (rejected by all APIs)
  kFp8Forbidden = 4  // STRICTLY FORBIDDEN (rejected by all APIs)
};

enum class RopeAwareMlaStatus : uint8_t {
  kOk = 0,
  kFp8Forbidden,
  kInvalidArgument,
  kDimensionMismatch,
  kNonFiniteInput,
  kCorruptToken,
};

[[nodiscard]] inline constexpr bool is_rope_aware_fp8_format(
    RopeAwareNopeFormat fmt) noexcept {
  return fmt == RopeAwareNopeFormat::kFp8E4M3 ||
         fmt == RopeAwareNopeFormat::kFp8E5M2 ||
         fmt == RopeAwareNopeFormat::kFp8Forbidden;
}

[[nodiscard]] inline constexpr bool is_supported_rope_aware_format(
    RopeAwareNopeFormat fmt) noexcept {
  return fmt == RopeAwareNopeFormat::kQ8_0 || fmt == RopeAwareNopeFormat::kQ4_0;
}

[[nodiscard]] inline RopeAwareMlaStatus validate_rope_aware_format(
    RopeAwareNopeFormat fmt) noexcept {
  if (is_rope_aware_fp8_format(fmt) || rope_aware_kv_fp8_env_requested()) {
    return RopeAwareMlaStatus::kFp8Forbidden;
  }
  if (!is_supported_rope_aware_format(fmt)) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }
  return RopeAwareMlaStatus::kOk;
}

[[nodiscard]] inline constexpr size_t rope_aware_nope_storage_bytes(
    uint32_t nope_dim, RopeAwareNopeFormat fmt) noexcept {
  if (fmt == RopeAwareNopeFormat::kQ8_0) {
    return static_cast<size_t>(nope_dim);
  }
  if (fmt == RopeAwareNopeFormat::kQ4_0) {
    return (static_cast<size_t>(nope_dim) + 1u) / 2u;
  }
  return 0u;
}

// ---------------------------------------------------------------------------
// Pure C++20 IEEE-754 Binary16 (FP16) <-> Binary32 (FP32) Conversion
// ---------------------------------------------------------------------------

/// Converts IEEE-754 float32 to IEEE-754 float16 (round-to-nearest-even).
[[nodiscard]] inline constexpr uint16_t f32_to_f16(float value) noexcept {
  const uint32_t bits = std::bit_cast<uint32_t>(value);
  const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
  const uint32_t exp = (bits >> 23) & 0xFFu;
  const uint32_t mant = bits & 0x007FFFFFu;

  // NaN or Infinity
  if (exp == 0xFFu) {
    if (mant != 0u) {
      const uint16_t payload = static_cast<uint16_t>(mant >> 13);
      return static_cast<uint16_t>(sign | 0x7E00u | (payload ? payload : 1u));
    }
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  // Rebias exponent from FP32 (bias 127) to FP16 (bias 15)
  const int32_t half_exp = static_cast<int32_t>(exp) - 127 + 15;

  // Overflow to Inf
  if (half_exp >= 31) {
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  // Subnormal or underflow to signed zero
  if (half_exp <= 0) {
    if (half_exp < -10) {
      return sign;
    }
    const uint32_t full_mant = mant | 0x00800000u;
    const uint32_t shift = static_cast<uint32_t>(14 - half_exp);
    const uint32_t half_mant = full_mant >> shift;
    const uint32_t remainder = full_mant & ((1u << shift) - 1u);
    const uint32_t halfway = 1u << (shift - 1u);

    uint32_t rounded = half_mant;
    if (remainder > halfway || (remainder == halfway && (half_mant & 1u) != 0u)) {
      ++rounded;
    }
    return static_cast<uint16_t>(sign | static_cast<uint16_t>(rounded));
  }

  // Normal FP16 with round-to-nearest-even
  const uint32_t half_mant = mant >> 13;
  const uint32_t remainder = mant & 0x1FFFu;
  uint32_t result = (static_cast<uint32_t>(half_exp) << 10) | half_mant;
  if (remainder > 0x1000u || (remainder == 0x1000u && (half_mant & 1u) != 0u)) {
    ++result;
  }
  return static_cast<uint16_t>(sign | static_cast<uint16_t>(result));
}

/// Converts IEEE-754 float16 to IEEE-754 float32 exactly.
[[nodiscard]] inline constexpr float f16_to_f32(uint16_t h) noexcept {
  const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x03FFu;

  uint32_t out_bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      out_bits = sign;
    } else {
      uint32_t m = mant;
      int32_t e = -14;
      while ((m & 0x0400u) == 0u) {
        m <<= 1;
        --e;
      }
      m &= 0x03FFu;
      const uint32_t f32_exp = static_cast<uint32_t>(e + 127);
      out_bits = sign | (f32_exp << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    if (mant == 0u) {
      out_bits = sign | 0x7F800000u;
    } else {
      out_bits = sign | 0x7FC00000u | (mant << 13);
    }
  } else {
    const uint32_t f32_exp = exp + (127u - 15u);
    out_bits = sign | (f32_exp << 23) | (mant << 13);
  }
  return std::bit_cast<float>(out_bits);
}

// ---------------------------------------------------------------------------
// Heterogeneous Per-Token KV Representation
// ---------------------------------------------------------------------------

struct RopeAwareKvToken {
  uint32_t rope_dim = 0;
  uint32_t nope_dim = 0;
  RopeAwareNopeFormat nope_format = RopeAwareNopeFormat::kQ8_0;
  float nope_scale = 0.0f;
  std::vector<uint16_t> rope_fp16;  // Length == rope_dim
  std::vector<uint8_t> nope_data;   // Length == rope_aware_nope_storage_bytes(nope_dim, nope_format)

  /// Exact serialized payload size in bytes (RoPE FP16 + quantized NoPE + FP32 scale).
  [[nodiscard]] size_t payload_bytes() const noexcept {
    const size_t scale_bytes = (nope_dim > 0u) ? sizeof(nope_scale) : 0u;
    return rope_fp16.size() * sizeof(uint16_t) +
           nope_data.size() * sizeof(uint8_t) +
           scale_bytes;
  }

  /// Validates internal invariants of a packed token.
  [[nodiscard]] bool is_valid() const noexcept {
    if (is_rope_aware_fp8_format(nope_format) || !is_supported_rope_aware_format(nope_format)) {
      return false;
    }
    if (rope_dim == 0u && nope_dim == 0u) {
      return false;
    }
    if (rope_fp16.size() != static_cast<size_t>(rope_dim)) {
      return false;
    }
    if (nope_data.size() != rope_aware_nope_storage_bytes(nope_dim, nope_format)) {
      return false;
    }
    if (!std::isfinite(nope_scale) || nope_scale < 0.0f) {
      return false;
    }
    return true;
  }
};

// ---------------------------------------------------------------------------
// Quantize / Dequantize / Fused Query-Token Dot Product
// ---------------------------------------------------------------------------

/// Quantizes one MLA/GQA KV token heterogeneously:
///   - k_rope[0..rope_dim) -> IEEE-754 FP16 (clamped to finite FP16 range)
///   - k_nope[0..nope_dim) -> symmetric per-token Q8_0 or packed Q4_0 with FP32 scale
[[nodiscard]] inline RopeAwareMlaStatus quantize_mla_token(
    const float* k_rope,
    uint32_t rope_dim,
    const float* k_nope,
    uint32_t nope_dim,
    RopeAwareNopeFormat nope_format,
    RopeAwareKvToken& out_token) {
  out_token = RopeAwareKvToken{};

  const RopeAwareMlaStatus fmt_status = validate_rope_aware_format(nope_format);
  if (fmt_status != RopeAwareMlaStatus::kOk) {
    return fmt_status;
  }
  if (rope_dim == 0u && nope_dim == 0u) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }
  if ((rope_dim > 0u && k_rope == nullptr) || (nope_dim > 0u && k_nope == nullptr)) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }

  for (uint32_t i = 0; i < rope_dim; ++i) {
    if (!std::isfinite(k_rope[i])) {
      return RopeAwareMlaStatus::kNonFiniteInput;
    }
  }
  float nope_max_abs = 0.0f;
  for (uint32_t i = 0; i < nope_dim; ++i) {
    const float v = k_nope[i];
    if (!std::isfinite(v)) {
      return RopeAwareMlaStatus::kNonFiniteInput;
    }
    const float av = std::fabs(v);
    if (av > nope_max_abs) {
      nope_max_abs = av;
    }
  }

  out_token.rope_dim = rope_dim;
  out_token.nope_dim = nope_dim;
  out_token.nope_format = nope_format;
  out_token.rope_fp16.resize(rope_dim);

  for (uint32_t i = 0; i < rope_dim; ++i) {
    const float clamped = std::clamp(
        k_rope[i], -rope_mla_detail::kFp16MaxFinite, rope_mla_detail::kFp16MaxFinite);
    out_token.rope_fp16[i] = f32_to_f16(clamped);
  }

  const size_t storage_bytes = rope_aware_nope_storage_bytes(nope_dim, nope_format);
  out_token.nope_data.resize(storage_bytes);

  if (nope_dim == 0u || nope_max_abs <= rope_mla_detail::kZeroNormEps) {
    out_token.nope_scale = 0.0f;
    const uint8_t fill_byte = (nope_format == RopeAwareNopeFormat::kQ4_0)
                                  ? rope_mla_detail::kQ4ZeroByte
                                  : 0u;
    std::fill(out_token.nope_data.begin(), out_token.nope_data.end(), fill_byte);
    return RopeAwareMlaStatus::kOk;
  }

  if (nope_format == RopeAwareNopeFormat::kQ8_0) {
    const float scale = nope_max_abs / rope_mla_detail::kQ8MaxLevel;
    const float inv_scale = 1.0f / scale;
    out_token.nope_scale = scale;
    for (uint32_t i = 0; i < nope_dim; ++i) {
      const float scaled = k_nope[i] * inv_scale;
      const long rounded = std::lround(scaled);
      const int32_t clamped = static_cast<int32_t>(std::clamp<long>(rounded, -127L, 127L));
      out_token.nope_data[i] = static_cast<uint8_t>(static_cast<int8_t>(clamped));
    }
  } else {
    const float scale = nope_max_abs / rope_mla_detail::kQ4MaxLevel;
    const float inv_scale = 1.0f / scale;
    out_token.nope_scale = scale;
    for (uint32_t i = 0; i < nope_dim; i += 2u) {
      const long r0 = std::lround(k_nope[i] * inv_scale);
      const int32_t q0 = static_cast<int32_t>(std::clamp<long>(r0, -7L, 7L));
      const uint8_t lo = static_cast<uint8_t>(
          q0 + static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias)) & 0x0Fu;

      uint8_t hi = rope_mla_detail::kQ4ZeroBias;
      if (i + 1u < nope_dim) {
        const long r1 = std::lround(k_nope[i + 1u] * inv_scale);
        const int32_t q1 = static_cast<int32_t>(std::clamp<long>(r1, -7L, 7L));
        hi = static_cast<uint8_t>(
            q1 + static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias)) & 0x0Fu;
      }
      out_token.nope_data[i >> 1] = static_cast<uint8_t>((hi << 4) | lo);
    }
  }

  return RopeAwareMlaStatus::kOk;
}

/// Convenience overload accepting std::vector<float> subspaces.
[[nodiscard]] inline RopeAwareMlaStatus quantize_mla_token(
    const std::vector<float>& k_rope,
    const std::vector<float>& k_nope,
    RopeAwareNopeFormat nope_format,
    RopeAwareKvToken& out_token) {
  if (k_rope.size() > std::numeric_limits<uint32_t>::max() ||
      k_nope.size() > std::numeric_limits<uint32_t>::max()) {
    out_token = RopeAwareKvToken{};
    return RopeAwareMlaStatus::kInvalidArgument;
  }
  return quantize_mla_token(
      k_rope.empty() ? nullptr : k_rope.data(),
      static_cast<uint32_t>(k_rope.size()),
      k_nope.empty() ? nullptr : k_nope.data(),
      static_cast<uint32_t>(k_nope.size()),
      nope_format,
      out_token);
}

/// Dequantizes a RopeAwareKvToken back into separate FP32 RoPE and NoPE buffers.
[[nodiscard]] inline RopeAwareMlaStatus dequantize_mla_token(
    const RopeAwareKvToken& token,
    float* out_k_rope,
    uint32_t rope_dim,
    float* out_k_nope,
    uint32_t nope_dim) noexcept {
  const RopeAwareMlaStatus fmt_status = validate_rope_aware_format(token.nope_format);
  if (fmt_status != RopeAwareMlaStatus::kOk) {
    return fmt_status;
  }
  if (!token.is_valid()) {
    return RopeAwareMlaStatus::kCorruptToken;
  }
  if (rope_dim != token.rope_dim || nope_dim != token.nope_dim) {
    return RopeAwareMlaStatus::kDimensionMismatch;
  }
  if ((rope_dim > 0u && out_k_rope == nullptr) || (nope_dim > 0u && out_k_nope == nullptr)) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }

  for (uint32_t i = 0; i < rope_dim; ++i) {
    const float v = f16_to_f32(token.rope_fp16[i]);
    if (!std::isfinite(v)) {
      return RopeAwareMlaStatus::kCorruptToken;
    }
    out_k_rope[i] = v;
  }

  if (nope_dim == 0u) {
    return RopeAwareMlaStatus::kOk;
  }
  if (token.nope_scale == 0.0f) {
    for (uint32_t i = 0; i < nope_dim; ++i) {
      out_k_nope[i] = 0.0f;
    }
    return RopeAwareMlaStatus::kOk;
  }

  const float scale = token.nope_scale;
  if (token.nope_format == RopeAwareNopeFormat::kQ8_0) {
    for (uint32_t i = 0; i < nope_dim; ++i) {
      const int8_t q = static_cast<int8_t>(token.nope_data[i]);
      const float val = static_cast<float>(q) * scale;
      if (!std::isfinite(val)) {
        return RopeAwareMlaStatus::kCorruptToken;
      }
      out_k_nope[i] = val;
    }
  } else {
    for (uint32_t i = 0; i < nope_dim; i += 2u) {
      const uint8_t packed = token.nope_data[i >> 1];
      const int32_t q0 = static_cast<int32_t>(packed & 0x0Fu) -
                         static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias);
      const float v0 = static_cast<float>(q0) * scale;
      if (!std::isfinite(v0)) {
        return RopeAwareMlaStatus::kCorruptToken;
      }
      out_k_nope[i] = v0;
      if (i + 1u < nope_dim) {
        const int32_t q1 = static_cast<int32_t>((packed >> 4) & 0x0Fu) -
                           static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias);
        const float v1 = static_cast<float>(q1) * scale;
        if (!std::isfinite(v1)) {
          return RopeAwareMlaStatus::kCorruptToken;
        }
        out_k_nope[i + 1u] = v1;
      }
    }
  }

  return RopeAwareMlaStatus::kOk;
}

/// Convenience overload writing into std::vector<float> buffers.
[[nodiscard]] inline RopeAwareMlaStatus dequantize_mla_token(
    const RopeAwareKvToken& token,
    std::vector<float>& out_k_rope,
    std::vector<float>& out_k_nope) {
  const RopeAwareMlaStatus fmt_status = validate_rope_aware_format(token.nope_format);
  if (fmt_status != RopeAwareMlaStatus::kOk) {
    return fmt_status;
  }
  if (!token.is_valid()) {
    return RopeAwareMlaStatus::kCorruptToken;
  }
  out_k_rope.resize(token.rope_dim);
  out_k_nope.resize(token.nope_dim);
  return dequantize_mla_token(
      token,
      out_k_rope.empty() ? nullptr : out_k_rope.data(),
      token.rope_dim,
      out_k_nope.empty() ? nullptr : out_k_nope.data(),
      token.nope_dim);
}

/// Fused zero-allocation attention score dot product:
///   <q_rope, k_rope_f16> + <q_nope, k_nope_q>
[[nodiscard]] inline RopeAwareMlaStatus dot_mla_query_token(
    const float* q_rope,
    uint32_t rope_dim,
    const float* q_nope,
    uint32_t nope_dim,
    const RopeAwareKvToken& token,
    float& out_dot) noexcept {
  out_dot = 0.0f;

  const RopeAwareMlaStatus fmt_status = validate_rope_aware_format(token.nope_format);
  if (fmt_status != RopeAwareMlaStatus::kOk) {
    return fmt_status;
  }
  if (!token.is_valid()) {
    return RopeAwareMlaStatus::kCorruptToken;
  }
  if (rope_dim != token.rope_dim || nope_dim != token.nope_dim) {
    return RopeAwareMlaStatus::kDimensionMismatch;
  }
  if ((rope_dim > 0u && q_rope == nullptr) || (nope_dim > 0u && q_nope == nullptr)) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }

  double rope_acc = 0.0;
  for (uint32_t i = 0; i < rope_dim; ++i) {
    const float qv = q_rope[i];
    if (!std::isfinite(qv)) {
      return RopeAwareMlaStatus::kNonFiniteInput;
    }
    const float kv = f16_to_f32(token.rope_fp16[i]);
    if (!std::isfinite(kv)) {
      return RopeAwareMlaStatus::kCorruptToken;
    }
    rope_acc += static_cast<double>(qv) * static_cast<double>(kv);
  }

  double nope_acc = 0.0;
  if (nope_dim > 0u) {
    if (token.nope_scale == 0.0f) {
      for (uint32_t i = 0; i < nope_dim; ++i) {
        if (!std::isfinite(q_nope[i])) {
          return RopeAwareMlaStatus::kNonFiniteInput;
        }
      }
    } else if (token.nope_format == RopeAwareNopeFormat::kQ8_0) {
      double unscaled = 0.0;
      for (uint32_t i = 0; i < nope_dim; ++i) {
        const float qv = q_nope[i];
        if (!std::isfinite(qv)) {
          return RopeAwareMlaStatus::kNonFiniteInput;
        }
        const int8_t kv_q = static_cast<int8_t>(token.nope_data[i]);
        unscaled += static_cast<double>(qv) * static_cast<double>(kv_q);
      }
      nope_acc = unscaled * static_cast<double>(token.nope_scale);
    } else {
      double unscaled = 0.0;
      for (uint32_t i = 0; i < nope_dim; i += 2u) {
        const float q0 = q_nope[i];
        if (!std::isfinite(q0)) {
          return RopeAwareMlaStatus::kNonFiniteInput;
        }
        const uint8_t packed = token.nope_data[i >> 1];
        const int32_t k0 = static_cast<int32_t>(packed & 0x0Fu) -
                           static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias);
        unscaled += static_cast<double>(q0) * static_cast<double>(k0);

        if (i + 1u < nope_dim) {
          const float q1 = q_nope[i + 1u];
          if (!std::isfinite(q1)) {
            return RopeAwareMlaStatus::kNonFiniteInput;
          }
          const int32_t k1 = static_cast<int32_t>((packed >> 4) & 0x0Fu) -
                             static_cast<int32_t>(rope_mla_detail::kQ4ZeroBias);
          unscaled += static_cast<double>(q1) * static_cast<double>(k1);
        }
      }
      nope_acc = unscaled * static_cast<double>(token.nope_scale);
    }
  }

  const double total = rope_acc + nope_acc;
  if (!std::isfinite(total) ||
      std::fabs(total) > static_cast<double>(std::numeric_limits<float>::max())) {
    return RopeAwareMlaStatus::kNonFiniteInput;
  }
  out_dot = static_cast<float>(total);
  return RopeAwareMlaStatus::kOk;
}

/// Convenience overload accepting std::vector<float> query subspaces.
[[nodiscard]] inline RopeAwareMlaStatus dot_mla_query_token(
    const std::vector<float>& q_rope,
    const std::vector<float>& q_nope,
    const RopeAwareKvToken& token,
    float& out_dot) noexcept {
  if (q_rope.size() > std::numeric_limits<uint32_t>::max() ||
      q_nope.size() > std::numeric_limits<uint32_t>::max()) {
    out_dot = 0.0f;
    return RopeAwareMlaStatus::kInvalidArgument;
  }
  return dot_mla_query_token(
      q_rope.empty() ? nullptr : q_rope.data(),
      static_cast<uint32_t>(q_rope.size()),
      q_nope.empty() ? nullptr : q_nope.data(),
      static_cast<uint32_t>(q_nope.size()),
      token,
      out_dot);
}

// ---------------------------------------------------------------------------
// Exact Memory Footprint & Bandwidth Reduction Calculator
// ---------------------------------------------------------------------------

struct MlaBandwidthStats {
  uint32_t rope_dim = 0;
  uint32_t nope_dim = 0;
  uint32_t num_layers = 0;
  uint32_t num_kv_heads = 0;
  uint64_t seq_len = 0;
  RopeAwareNopeFormat nope_format = RopeAwareNopeFormat::kQ8_0;
  uint64_t fp16_bytes_per_token_per_head = 0;
  uint64_t quant_bytes_per_token_per_head = 0;
  uint64_t fp16_total_bytes = 0;
  uint64_t quant_total_bytes = 0;
  uint64_t bytes_saved = 0;
  double bandwidth_reduction_ratio = 0.0;
  double compression_ratio = 0.0;
};

/// Computes exact memory footprint and KV bandwidth reduction vs full FP16 MLA/GQA KV.
[[nodiscard]] inline RopeAwareMlaStatus compute_mla_bandwidth_stats(
    uint32_t rope_dim,
    uint32_t nope_dim,
    RopeAwareNopeFormat nope_format,
    uint64_t seq_len,
    uint32_t num_layers,
    uint32_t num_kv_heads,
    MlaBandwidthStats& out_stats) noexcept {
  out_stats = MlaBandwidthStats{};

  const RopeAwareMlaStatus fmt_status = validate_rope_aware_format(nope_format);
  if (fmt_status != RopeAwareMlaStatus::kOk) {
    return fmt_status;
  }
  if (rope_dim == 0u && nope_dim == 0u) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }

  const uint64_t fp16_per_tok =
      (static_cast<uint64_t>(rope_dim) + static_cast<uint64_t>(nope_dim)) * 2ULL;
  const uint64_t nope_bytes = static_cast<uint64_t>(
      rope_aware_nope_storage_bytes(nope_dim, nope_format));
  const uint64_t scale_bytes = (nope_dim > 0u) ? static_cast<uint64_t>(sizeof(float)) : 0ULL;
  const uint64_t quant_per_tok =
      static_cast<uint64_t>(rope_dim) * 2ULL + nope_bytes + scale_bytes;

  uint64_t seq_layers = 0ULL;
  uint64_t token_head_layers = 0ULL;
  uint64_t fp16_total = 0ULL;
  uint64_t quant_total = 0ULL;
  if (!rope_mla_detail::checked_mul_u64(seq_len, static_cast<uint64_t>(num_layers), seq_layers) ||
      !rope_mla_detail::checked_mul_u64(seq_layers, static_cast<uint64_t>(num_kv_heads), token_head_layers) ||
      !rope_mla_detail::checked_mul_u64(fp16_per_tok, token_head_layers, fp16_total) ||
      !rope_mla_detail::checked_mul_u64(quant_per_tok, token_head_layers, quant_total)) {
    return RopeAwareMlaStatus::kInvalidArgument;
  }

  out_stats.rope_dim = rope_dim;
  out_stats.nope_dim = nope_dim;
  out_stats.num_layers = num_layers;
  out_stats.num_kv_heads = num_kv_heads;
  out_stats.seq_len = seq_len;
  out_stats.nope_format = nope_format;
  out_stats.fp16_bytes_per_token_per_head = fp16_per_tok;
  out_stats.quant_bytes_per_token_per_head = quant_per_tok;
  out_stats.fp16_total_bytes = fp16_total;
  out_stats.quant_total_bytes = quant_total;
  out_stats.bytes_saved = (out_stats.fp16_total_bytes > out_stats.quant_total_bytes)
                              ? (out_stats.fp16_total_bytes - out_stats.quant_total_bytes)
                              : 0ULL;

  if (fp16_per_tok > 0ULL && quant_per_tok > 0ULL) {
    out_stats.bandwidth_reduction_ratio =
        static_cast<double>(static_cast<int64_t>(fp16_per_tok) -
                            static_cast<int64_t>(quant_per_tok)) /
        static_cast<double>(fp16_per_tok);
    out_stats.compression_ratio =
        static_cast<double>(fp16_per_tok) / static_cast<double>(quant_per_tok);
  }

  return RopeAwareMlaStatus::kOk;
}

}  // namespace strata::core
