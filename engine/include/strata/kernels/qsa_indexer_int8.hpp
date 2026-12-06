// engine/include/strata/kernels/qsa_indexer_int8.hpp (PR #14 Package C)
// QSA Indexer INT8 Quantization (per-block FP16/FP32 scale) + Two-Pass Exact Top-K Rescore.
//
// Motivation (1M context on RX 7800 XT, Safe HIP Cap = 14848 MiB / 14.50 GiB):
//   - Qwen4-35B-A3B has 10 QSA layers, idx_dim = 128, idx_block = 4 (262,144 blocks/layer at 1M).
//   - FP32 idx_pooled: 10 * 262,144 * 512 B = 1,280.0 MiB (1.25 GiB).
//   - INT8 + per-block FP16 scale (130 B/block): 10 * 262,144 * 130 B = 325.0 MiB (-955.0 MiB).
//   - INT8 + per-block FP32 scale (132 B/block): 10 * 262,144 * 132 B = 330.0 MiB (-950.0 MiB).
//
// Exactness guarantee (Delta-KLD = 0):
//   - Pass 1 scores all blocks in INT8 and computes a rigorous per-block error bound `eps[b]`
//     using ceiling-rounded per-block scale (eliminating clipping error) and Cauchy-Schwarz / L1
//     enclosure: |S_fp32(b) - S_int8(b)| <= eps[b].
//   - Candidate set takes top-(K + margin) coarse blocks plus any block whose upper bound
//     `S_int8(b) + eps[b]` reaches or exceeds the K-th largest lower bound `S_int8 - eps`.
//   - Pass 2 rescores ONLY the candidate blocks in exact FP32 (matching `qsa_select.cu`
//     `sum_h relu(dot(q_h, k))` and `order_key` tie-breaking by lowest block index).
//   - Therefore, the selected Top-K block set and ordering are 100% identical to full FP32.
//
// Strictly header-only, opt-in default OFF (`STRATA_QSA_INDEXER_INT8=1`), zero `ink_*` changes.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define STRATA_IDX8_HD __host__ __device__
#else
#define STRATA_IDX8_HD
#endif

namespace strata {
namespace kernels {
namespace qsa_idx8 {

// Geometry constants matching `core/geometry.hpp` and `qsa_select.cu`
inline constexpr int kIdxDim        = 128;
inline constexpr int kIdxHeads      = 4;
inline constexpr int kIdxBlockCells = 4;

// Per-block storage footprints (bytes)
inline constexpr uint64_t kBlockBytesFp32     = static_cast<uint64_t>(kIdxDim) * sizeof(float);  // 512 B
inline constexpr uint64_t kBlockBytesInt8Fp16 = static_cast<uint64_t>(kIdxDim) + 2u;             // 130 B
inline constexpr uint64_t kBlockBytesInt8Fp32 = static_cast<uint64_t>(kIdxDim) + 4u;             // 132 B

// Opt-in runtime toggle (default OFF)
inline bool qsa_indexer_int8_enabled() noexcept {
    const char* env = std::getenv("STRATA_QSA_INDEXER_INT8");
    return env != nullptr && std::strcmp(env, "1") == 0;
}

struct QsaIndexerInt8Config {
    bool enabled         = false;  // Opt-in default OFF
    bool use_fp16_scale  = true;   // true: 130 B/block (-955 MiB @ 1M/10L); false: 132 B/block (-950 MiB)
    bool exact_two_pass  = true;   // Enforce rigorous error-bound closure for 100% FP32 Top-K parity
    int64_t coarse_margin = 128;   // Minimum extra candidates beyond top_k for Pass 2 FP32 rescore
};

inline QsaIndexerInt8Config qsa_indexer_int8_config_from_env() noexcept {
    QsaIndexerInt8Config cfg;
    cfg.enabled = qsa_indexer_int8_enabled();
    if (const char* v = std::getenv("STRATA_QSA_INDEXER_INT8_FP32_SCALE"); v != nullptr && std::strcmp(v, "1") == 0) {
        cfg.use_fp16_scale = false;
    }
    if (const char* v = std::getenv("STRATA_QSA_INDEXER_INT8_MARGIN"); v != nullptr && v[0] != '\0') {
        const long long m = std::strtoll(v, nullptr, 10);
        if (m >= 0 && m <= 65536) {
            cfg.coarse_margin = static_cast<int64_t>(m);
        }
    }
    return cfg;
}

// Packed per-block INT8 representations
#pragma pack(push, 1)
struct QsaIdxBlockInt8Fp16 {
    int8_t   q[kIdxDim];
    uint16_t scale_fp16;  // IEEE-754 binary16 scale (rounded up so |k_i| <= 127 * scale)
};

struct QsaIdxBlockInt8Fp32 {
    int8_t q[kIdxDim];
    float  scale_fp32;    // IEEE-754 binary32 scale
};
#pragma pack(pop)

static_assert(sizeof(QsaIdxBlockInt8Fp16) == kBlockBytesInt8Fp16,
              "QsaIdxBlockInt8Fp16 must be exactly 130 bytes");
static_assert(sizeof(QsaIdxBlockInt8Fp32) == kBlockBytesInt8Fp32,
              "QsaIdxBlockInt8Fp32 must be exactly 132 bytes");

// Memory footprint helpers
inline constexpr int64_t idx_pooled_blocks_for_ctx(int64_t ctx_tokens,
                                                   int64_t idx_block = kIdxBlockCells) noexcept {
    return (ctx_tokens > 0 && idx_block > 0) ? ((ctx_tokens + idx_block - 1) / idx_block) : 0;
}

inline constexpr uint64_t idx_pooled_fp32_bytes(int64_t n_qsa_layers, int64_t n_blocks) noexcept {
    return (n_qsa_layers > 0 && n_blocks > 0)
               ? static_cast<uint64_t>(n_qsa_layers) * static_cast<uint64_t>(n_blocks) * kBlockBytesFp32
               : 0u;
}

inline constexpr uint64_t idx_pooled_int8_bytes(int64_t n_qsa_layers,
                                                int64_t n_blocks,
                                                bool fp16_scale = true) noexcept {
    return (n_qsa_layers > 0 && n_blocks > 0)
               ? static_cast<uint64_t>(n_qsa_layers) * static_cast<uint64_t>(n_blocks) *
                     (fp16_scale ? kBlockBytesInt8Fp16 : kBlockBytesInt8Fp32)
               : 0u;
}

// Portable IEEE-754 FP16 <-> FP32 conversion (zero external dependencies)
STRATA_IDX8_HD inline float fp16_to_fp32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal fp16 -> normal fp32
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

// Round-to-nearest-even FP32 -> FP16
STRATA_IDX8_HD inline uint16_t fp32_to_fp16_rne(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf / NaN
        const uint16_t h_mant = (mant != 0u) ? static_cast<uint16_t>(0x0200u | (mant >> 13)) : 0u;
        return static_cast<uint16_t>(sign | 0x7C00u | h_mant);
    }

    const int32_t unbiased = static_cast<int32_t>(exp) - 127;
    if (unbiased > 15) {
        return static_cast<uint16_t>(sign | 0x7BFFu);  // Saturate to max finite fp16 (65504.0)
    }
    if (unbiased < -24) {
        return static_cast<uint16_t>(sign);  // Underflow to zero
    }
    if (unbiased < -14) {
        // Subnormal fp16
        const uint32_t full_mant = 0x00800000u | mant;
        const int32_t shift = -14 - unbiased + 13;  // in [14, 23]
        const uint32_t half = 1u << (shift - 1);
        const uint32_t mask = (1u << shift) - 1u;
        uint32_t q = full_mant >> shift;
        const uint32_t rem = full_mant & mask;
        if (rem > half || (rem == half && (q & 1u))) {
            ++q;
        }
        return static_cast<uint16_t>(sign | q);
    }

    const uint32_t h_exp = static_cast<uint32_t>(unbiased + 15);
    uint32_t q = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
        ++q;
        if (q == 0x0400u) {
            q = 0u;
            if (h_exp + 1u >= 0x1Fu) {
                return static_cast<uint16_t>(sign | 0x7BFFu);
            }
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | q);
}

// Ceiling-rounded non-negative FP32 -> FP16: guarantees fp16_to_fp32(result) >= x (for finite x >= 0).
// Prevents INT8 clipping error so |k[i] - q[i] * scale| <= 0.5 * scale always holds strictly.
STRATA_IDX8_HD inline uint16_t fp32_to_fp16_ceil_nonneg(float x) noexcept {
    if (!(x > 0.0f)) return 0u;
    uint16_t h = fp32_to_fp16_rne(x);
    if (h < 0x7BFFu && fp16_to_fp32(h) < x) {
        ++h;
    }
    return h;
}

// Same order key as `qsa_select.cu` and `qsa_two_pass.hpp` (NaN lowest, -0 as +0)
STRATA_IDX8_HD inline uint32_t order_key_f32(float s) noexcept {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(uint32_t));
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Quantize a single dim=128 FP32 pooled indexer block into INT8 + FP16 scale (130 B/block)
STRATA_IDX8_HD inline void quantize_idx_block_int8_fp16(const float* src_128,
                                                        QsaIdxBlockInt8Fp16& dst) noexcept {
    float max_abs = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) {
        const float a = std::fabs(src_128[d]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 0.0f) {
        dst.scale_fp16 = 0u;
        for (int d = 0; d < kIdxDim; ++d) dst.q[d] = 0;
        return;
    }
    const float raw_scale = max_abs / 127.0f;
    dst.scale_fp16 = fp32_to_fp16_ceil_nonneg(raw_scale);
    const float scale = fp16_to_fp32(dst.scale_fp16);
    const float inv_scale = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    for (int d = 0; d < kIdxDim; ++d) {
        int qv = static_cast<int>(std::lround(src_128[d] * inv_scale));
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        dst.q[d] = static_cast<int8_t>(qv);
    }
}

// Quantize a single dim=128 FP32 pooled indexer block into INT8 + FP32 scale (132 B/block)
STRATA_IDX8_HD inline void quantize_idx_block_int8_fp32(const float* src_128,
                                                        QsaIdxBlockInt8Fp32& dst) noexcept {
    float max_abs = 0.0f;
    for (int d = 0; d < kIdxDim; ++d) {
        const float a = std::fabs(src_128[d]);
        if (a > max_abs) max_abs = a;
    }
    if (max_abs <= 0.0f) {
        dst.scale_fp32 = 0.0f;
        for (int d = 0; d < kIdxDim; ++d) dst.q[d] = 0;
        return;
    }
    // Slight upward nudge (1 + 1e-6) guarantees |src_128[d] / scale| <= 127.0f without clipping
    const float scale = (max_abs / 127.0f) * (1.0f + 1e-6f);
    dst.scale_fp32 = scale;
    const float inv_scale = 1.0f / scale;
    for (int d = 0; d < kIdxDim; ++d) {
        int qv = static_cast<int>(std::lround(src_128[d] * inv_scale));
        if (qv > 127) qv = 127;
        if (qv < -127) qv = -127;
        dst.q[d] = static_cast<int8_t>(qv);
    }
}

// Batch quantize [n_blocks, 128] FP32 pooled indexer keys
inline void quantize_idx_pooled_int8_fp16(const float* pooled_fp32,
                                          int64_t n_blocks,
                                          QsaIdxBlockInt8Fp16* dst_blocks) noexcept {
    for (int64_t b = 0; b < n_blocks; ++b) {
        quantize_idx_block_int8_fp16(pooled_fp32 + b * kIdxDim, dst_blocks[b]);
    }
}

inline void quantize_idx_pooled_int8_fp32(const float* pooled_fp32,
                                          int64_t n_blocks,
                                          QsaIdxBlockInt8Fp32* dst_blocks) noexcept {
    for (int64_t b = 0; b < n_blocks; ++b) {
        quantize_idx_block_int8_fp32(pooled_fp32 + b * kIdxDim, dst_blocks[b]);
    }
}

STRATA_IDX8_HD inline float block_scale(const QsaIdxBlockInt8Fp16& blk) noexcept {
    return fp16_to_fp32(blk.scale_fp16);
}

STRATA_IDX8_HD inline float block_scale(const QsaIdxBlockInt8Fp32& blk) noexcept {
    return blk.scale_fp32;
}

template <typename Int8BlockT>
STRATA_IDX8_HD inline void dequantize_idx_block_int8(const Int8BlockT& blk, float* out_128) noexcept {
    const float s = block_scale(blk);
    for (int d = 0; d < kIdxDim; ++d) {
        out_128[d] = static_cast<float>(blk.q[d]) * s;
    }
}

// Exact FP32 block score matching `qsa_select.cu` (`block_scores_kernel`):
//   score(q, k) = sum_{h=0..3} max(0, dot(q[h], k))
STRATA_IDX8_HD inline float score_idx_block_fp32(const float* q_idx, const float* k_fp32) noexcept {
    float score = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float dot = 0.0f;
        for (int d = 0; d < kIdxDim; ++d) {
            dot += qh[d] * k_fp32[d];
        }
        if (dot > 0.0f) score += dot;
    }
    return score;
}

// Coarse INT8 block score (per-block scale factored out of the 128-element dot product)
template <typename Int8BlockT>
STRATA_IDX8_HD inline float score_idx_block_int8(const float* q_idx, const Int8BlockT& blk) noexcept {
    const float s = block_scale(blk);
    if (s == 0.0f) return 0.0f;
    float score = 0.0f;
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        float dot_q = 0.0f;
        for (int d = 0; d < kIdxDim; ++d) {
            dot_q += qh[d] * static_cast<float>(blk.q[d]);
        }
        const float dot = dot_q * s;
        if (dot > 0.0f) score += dot;
    }
    return score;
}

// Precomputed query norm factor for rigorous error-bound enclosure:
// For any block with |k[d] - k_hat[d]| <= 0.5 * scale:
//   |dot(q_h, k) - dot(q_h, k_hat)| <= min(||q_h||_1 * 0.5 * scale, ||q_h||_2 * sqrt(128) * 0.5 * scale)
// Since ReLU is 1-Lipschitz, summed over 4 heads:
//   |S_fp32(b) - S_int8(b)| <= q_err_coeff * scale + fp_safety
inline float query_error_coeff(const float* q_idx) noexcept {
    double coeff = 0.0;
    const double sqrt_dim = std::sqrt(static_cast<double>(kIdxDim));
    for (int h = 0; h < kIdxHeads; ++h) {
        const float* qh = q_idx + h * kIdxDim;
        double l1 = 0.0;
        double l2_sq = 0.0;
        for (int d = 0; d < kIdxDim; ++d) {
            const double a = std::fabs(static_cast<double>(qh[d]));
            l1 += a;
            l2_sq += a * a;
        }
        const double l2 = std::sqrt(l2_sq);
        const double head_bound = std::min(l1, l2 * sqrt_dim) * 0.5;
        coeff += head_bound;
    }
    // 1.001x margin absorbs FP32 accumulation/rounding differences across 128 MACs
    return static_cast<float>(coeff * 1.001);
}

// Exact FP32 reference Top-K block selection (descending by `order_key_f32`, ties broken by lowest block ID)
inline void select_topk_blocks_fp32_ref(const float* pooled_fp32,
                                        const float* q_idx,
                                        int64_t n_blocks,
                                        int64_t top_k,
                                        std::vector<int32_t>& out_block_ids,
                                        std::vector<float>* out_scores = nullptr) {
    out_block_ids.clear();
    if (out_scores != nullptr) out_scores->clear();
    if (n_blocks <= 0 || top_k <= 0) return;

    const int64_t k = std::min(top_k, n_blocks);
    struct Entry {
        uint32_t key;
        int32_t  id;
        float    score;
    };
    std::vector<Entry> entries(static_cast<size_t>(n_blocks));
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float sc = score_idx_block_fp32(q_idx, pooled_fp32 + b * kIdxDim);
        entries[static_cast<size_t>(b)] = {order_key_f32(sc), static_cast<int32_t>(b), sc};
    }

    auto cmp = [](const Entry& a, const Entry& b) {
        if (a.key != b.key) return a.key > b.key;
        return a.id < b.id;
    };
    std::partial_sort(entries.begin(), entries.begin() + static_cast<std::ptrdiff_t>(k), entries.end(), cmp);

    out_block_ids.resize(static_cast<size_t>(k));
    if (out_scores != nullptr) out_scores->resize(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        out_block_ids[static_cast<size_t>(i)] = entries[static_cast<size_t>(i)].id;
        if (out_scores != nullptr) {
            (*out_scores)[static_cast<size_t>(i)] = entries[static_cast<size_t>(i)].score;
        }
    }
}

struct TwoPassStats {
    int64_t n_blocks            = 0;
    int64_t top_k               = 0;
    int64_t coarse_candidates   = 0;  // min(n_blocks, top_k + margin)
    int64_t bound_extra_added   = 0;  // Additional blocks pulled in by rigorous error-bound closure
    int64_t candidates_rescored = 0;  // Total blocks rescored in FP32 in Pass 2
    double  rescore_ratio       = 0.0;
};

struct TwoPassSelectResult {
    std::vector<int32_t> block_ids;
    std::vector<float>   scores;
    TwoPassStats         stats;
};

// Two-Pass Exact Top-K Selection over INT8 quantized `idx_pooled` blocks:
//   Pass 1: Score all `n_blocks` in INT8 and compute per-block error enclosure `[s - eps, s + eps]`.
//   Filter: Union of top-(K + margin) coarse blocks and all blocks with `s + eps >= T_k_lower_bound`.
//   Pass 2: Rescore only candidate blocks in exact FP32 via `pooled_fp32` (or host-backed exact keys)
//           and emit exact Top-K blocks (100% identical set and order to `select_topk_blocks_fp32_ref`).
template <typename Int8BlockT>
inline TwoPassSelectResult select_topk_blocks_two_pass_int8(const Int8BlockT* pooled_int8,
                                                            const float* pooled_fp32_exact,
                                                            const float* q_idx,
                                                            int64_t n_blocks,
                                                            int64_t top_k,
                                                            int64_t coarse_margin = 128,
                                                            bool exact_bound_closure = true) {
    TwoPassSelectResult res;
    res.stats.n_blocks = n_blocks;
    res.stats.top_k = std::min(top_k, n_blocks);
    if (n_blocks <= 0 || top_k <= 0) return res;

    const int64_t k = res.stats.top_k;
    const float q_coeff = query_error_coeff(q_idx);

    struct CoarseEntry {
        float   score;
        float   eps;
        int32_t id;
    };
    std::vector<CoarseEntry> coarse(static_cast<size_t>(n_blocks));
    std::vector<float> lower_bounds(static_cast<size_t>(n_blocks));

    // Pass 1: INT8 coarse scoring + rigorous per-block error bound
    for (int64_t b = 0; b < n_blocks; ++b) {
        const float sc = score_idx_block_int8(q_idx, pooled_int8[b]);
        const float s  = block_scale(pooled_int8[b]);
        const float eps = q_coeff * s + 1e-5f * (1.0f + std::fabs(sc));
        coarse[static_cast<size_t>(b)] = {sc, eps, static_cast<int32_t>(b)};
        lower_bounds[static_cast<size_t>(b)] = sc - eps;
    }

    // K-th largest guaranteed lower bound T_lb:
    // Any block with true score >= T_true MUST satisfy (sc + eps) >= T_true >= T_lb.
    float t_lb = -std::numeric_limits<float>::infinity();
    if (exact_bound_closure) {
        auto kth_it = lower_bounds.begin() + static_cast<std::ptrdiff_t>(k - 1);
        std::nth_element(lower_bounds.begin(), kth_it, lower_bounds.end(),
                         [](float a, float b) { return a > b; });
        t_lb = *kth_it;
    }

    // Select top-(K + margin) by coarse score
    const int64_t base_cand = std::min(n_blocks, k + std::max<int64_t>(0, coarse_margin));
    res.stats.coarse_candidates = base_cand;

    std::vector<int32_t> order(static_cast<size_t>(n_blocks));
    for (int64_t b = 0; b < n_blocks; ++b) order[static_cast<size_t>(b)] = static_cast<int32_t>(b);
    auto coarse_cmp = [&](int32_t a, int32_t b) {
        const float sa = coarse[static_cast<size_t>(a)].score;
        const float sb = coarse[static_cast<size_t>(b)].score;
        if (sa != sb) return sa > sb;
        return a < b;
    };
    if (base_cand < n_blocks) {
        std::nth_element(order.begin(),
                         order.begin() + static_cast<std::ptrdiff_t>(base_cand),
                         order.end(),
                         coarse_cmp);
    }

    std::vector<uint8_t> is_cand(static_cast<size_t>(n_blocks), 0u);
    std::vector<int32_t> candidates;
    candidates.reserve(static_cast<size_t>(base_cand));
    for (int64_t i = 0; i < base_cand; ++i) {
        const int32_t id = order[static_cast<size_t>(i)];
        is_cand[static_cast<size_t>(id)] = 1u;
        candidates.push_back(id);
    }

    // Rigorous closure: add any remaining block whose upper bound reaches T_lb
    int64_t extra = 0;
    if (exact_bound_closure) {
        for (int64_t b = 0; b < n_blocks; ++b) {
            if (is_cand[static_cast<size_t>(b)]) continue;
            const auto& ce = coarse[static_cast<size_t>(b)];
            if (ce.score + ce.eps >= t_lb) {
                is_cand[static_cast<size_t>(b)] = 1u;
                candidates.push_back(static_cast<int32_t>(b));
                ++extra;
            }
        }
    }
    res.stats.bound_extra_added = extra;
    res.stats.candidates_rescored = static_cast<int64_t>(candidates.size());
    res.stats.rescore_ratio = static_cast<double>(candidates.size()) / static_cast<double>(n_blocks);

    // Pass 2: Exact FP32 rescore on candidates only
    struct ExactEntry {
        uint32_t key;
        int32_t  id;
        float    score;
    };
    std::vector<ExactEntry> exact(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        const int32_t id = candidates[i];
        const float sc = score_idx_block_fp32(q_idx, pooled_fp32_exact + static_cast<int64_t>(id) * kIdxDim);
        exact[i] = {order_key_f32(sc), id, sc};
    }

    auto exact_cmp = [](const ExactEntry& a, const ExactEntry& b) {
        if (a.key != b.key) return a.key > b.key;
        return a.id < b.id;
    };
    std::partial_sort(exact.begin(), exact.begin() + static_cast<std::ptrdiff_t>(k), exact.end(), exact_cmp);

    res.block_ids.resize(static_cast<size_t>(k));
    res.scores.resize(static_cast<size_t>(k));
    for (int64_t i = 0; i < k; ++i) {
        res.block_ids[static_cast<size_t>(i)] = exact[static_cast<size_t>(i)].id;
        res.scores[static_cast<size_t>(i)] = exact[static_cast<size_t>(i)].score;
    }
    return res;
}

}  // namespace qsa_idx8
}  // namespace kernels
}  // namespace strata
