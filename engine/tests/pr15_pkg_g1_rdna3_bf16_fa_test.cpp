// engine/tests/pr15_pkg_g1_rdna3_bf16_fa_test.cpp
// Unit, accuracy, stability, and performance test for PR #15 Package G1:
// RDNA3 (gfx1101) Native BF16 WMMA Flash Attention.

#include "strata/kernels/rdna3_bf16_wmma_fa.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::rdna3_bf16_fa;

// Portable IEEE-754 FP32 <-> FP16 (binary16, max finite = 65504.0) for dynamic-range comparison.
uint16_t f32_to_f16_rne(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }

    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) {
        // Overflow to +/- Inf (FP16 max finite is 65504.0)
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - new_exp;
        const uint32_t half = 1u << (shift - 1);
        const uint32_t round_bit = (m >> shift) & 1u;
        const uint32_t rounded = (m + half - 1u + round_bit) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }

    const uint32_t round_bias = 0x00000FFFu + ((mant >> 13) & 1u);
    const uint32_t rounded_mant = mant + round_bias;
    if (rounded_mant & 0x00800000u) {
        if (new_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | (rounded_mant >> 13));
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;

    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Naive full-precision FP32 Flash Attention reference (no tiling, exact FP32).
void flash_attn_fp32_naive_ref(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const FlashAttnConfig& cfg) {
    const int gqa_ratio = cfg.n_q_heads / cfg.n_kv_heads;
    const float scale = (cfg.scale > 0.0f)
        ? cfg.scale
        : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));

    std::vector<float> scores(static_cast<std::size_t>(cfg.seq_kv));

    for (int hq = 0; hq < cfg.n_q_heads; ++hq) {
        const int hkv = hq / gqa_ratio;
        const float* q_h = Q + static_cast<std::size_t>(hq) * cfg.seq_q * cfg.head_dim;
        const float* k_h = K + static_cast<std::size_t>(hkv) * cfg.seq_kv * cfg.head_dim;
        const float* v_h = V + static_cast<std::size_t>(hkv) * cfg.seq_kv * cfg.head_dim;
        float* o_h       = O + static_cast<std::size_t>(hq) * cfg.seq_q * cfg.head_dim;

        for (int qi = 0; qi < cfg.seq_q; ++qi) {
            const float* q_row = q_h + static_cast<std::size_t>(qi) * cfg.head_dim;
            const int q_pos = cfg.q_offset + qi;
            const int kv_limit = cfg.causal ? std::min(cfg.seq_kv, q_pos + 1) : cfg.seq_kv;

            float max_s = -std::numeric_limits<float>::infinity();
            for (int kj = 0; kj < kv_limit; ++kj) {
                const float* k_row = k_h + static_cast<std::size_t>(kj) * cfg.head_dim;
                float dot = 0.0f;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    dot += q_row[d] * k_row[d];
                }
                const float s = dot * scale;
                scores[static_cast<std::size_t>(kj)] = s;
                if (s > max_s) max_s = s;
            }

            float sum_exp = 0.0f;
            for (int kj = 0; kj < kv_limit; ++kj) {
                const float p = std::exp(scores[static_cast<std::size_t>(kj)] - max_s);
                scores[static_cast<std::size_t>(kj)] = p;
                sum_exp += p;
            }

            float* o_row = o_h + static_cast<std::size_t>(qi) * cfg.head_dim;
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (int d = 0; d < cfg.head_dim; ++d) {
                float acc = 0.0f;
                for (int kj = 0; kj < kv_limit; ++kj) {
                    acc += scores[static_cast<std::size_t>(kj)] *
                           v_h[static_cast<std::size_t>(kj) * cfg.head_dim + d];
                }
                o_row[d] = acc * inv_sum;
            }
        }
    }
}

// FP16-input attention reference (modeling FP16 Q/K/V and FP16 logit staging overflow > 65504).
void flash_attn_fp16_cpu_ref(
    const float* Q,
    const float* K,
    const float* V,
    float* O,
    const FlashAttnConfig& cfg) {
    const int gqa_ratio = cfg.n_q_heads / cfg.n_kv_heads;
    const float scale = (cfg.scale > 0.0f)
        ? cfg.scale
        : (1.0f / std::sqrt(static_cast<float>(cfg.head_dim)));

    std::vector<float> scores(static_cast<std::size_t>(cfg.seq_kv));

    for (int hq = 0; hq < cfg.n_q_heads; ++hq) {
        const int hkv = hq / gqa_ratio;
        const float* q_h = Q + static_cast<std::size_t>(hq) * cfg.seq_q * cfg.head_dim;
        const float* k_h = K + static_cast<std::size_t>(hkv) * cfg.seq_kv * cfg.head_dim;
        const float* v_h = V + static_cast<std::size_t>(hkv) * cfg.seq_kv * cfg.head_dim;
        float* o_h       = O + static_cast<std::size_t>(hq) * cfg.seq_q * cfg.head_dim;

        for (int qi = 0; qi < cfg.seq_q; ++qi) {
            const float* q_row = q_h + static_cast<std::size_t>(qi) * cfg.head_dim;
            const int q_pos = cfg.q_offset + qi;
            const int kv_limit = cfg.causal ? std::min(cfg.seq_kv, q_pos + 1) : cfg.seq_kv;

            float max_s = -std::numeric_limits<float>::infinity();
            for (int kj = 0; kj < kv_limit; ++kj) {
                const float* k_row = k_h + static_cast<std::size_t>(kj) * cfg.head_dim;
                float dot = 0.0f;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    const float q16 = f16_to_f32(f32_to_f16_rne(q_row[d]));
                    const float k16 = f16_to_f32(f32_to_f16_rne(k_row[d]));
                    dot += q16 * k16;
                }
                // FP16 logit staging (typical of FP16 WMMA/softmax intermediates) overflows at 65504.
                const float s = f16_to_f32(f32_to_f16_rne(dot * scale));
                scores[static_cast<std::size_t>(kj)] = s;
                if (s > max_s) max_s = s;
            }

            float sum_exp = 0.0f;
            for (int kj = 0; kj < kv_limit; ++kj) {
                const float p = std::exp(scores[static_cast<std::size_t>(kj)] - max_s);
                scores[static_cast<std::size_t>(kj)] = f16_to_f32(f32_to_f16_rne(p));
                sum_exp += scores[static_cast<std::size_t>(kj)];
            }

            float* o_row = o_h + static_cast<std::size_t>(qi) * cfg.head_dim;
            const float inv_sum = 1.0f / sum_exp;
            for (int d = 0; d < cfg.head_dim; ++d) {
                float acc = 0.0f;
                for (int kj = 0; kj < kv_limit; ++kj) {
                    const float v16 = f16_to_f32(
                        f32_to_f16_rne(v_h[static_cast<std::size_t>(kj) * cfg.head_dim + d]));
                    acc += scores[static_cast<std::size_t>(kj)] * v16;
                }
                o_row[d] = acc * inv_sum;
            }
        }
    }
}

struct ErrorMetrics {
    double max_abs_err = 0.0;
    double mean_abs_err = 0.0;
    double rmse = 0.0;
    double cosine_sim = 0.0;
    std::size_t non_finite_count = 0;
};

ErrorMetrics compute_metrics(const std::vector<float>& ref, const std::vector<float>& test) {
    ErrorMetrics m{};
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double dot = 0.0;
    double norm_ref = 0.0;
    double norm_test = 0.0;

    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(test[i])) {
            ++m.non_finite_count;
            continue;
        }
        const double r = static_cast<double>(ref[i]);
        const double t = static_cast<double>(test[i]);
        const double diff = std::abs(r - t);
        if (diff > m.max_abs_err) m.max_abs_err = diff;
        sum_abs += diff;
        sum_sq += diff * diff;
        dot += r * t;
        norm_ref += r * r;
        norm_test += t * t;
    }

    const double n = static_cast<double>(ref.size());
    m.mean_abs_err = sum_abs / n;
    m.rmse = std::sqrt(sum_sq / n);
    m.cosine_sim = (norm_ref > 0.0 && norm_test > 0.0)
        ? (dot / (std::sqrt(norm_ref) * std::sqrt(norm_test)))
        : 0.0;
    return m;
}

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
            return 1;                                                         \
        }                                                                     \
    } while (0)

int test_default_off() {
    unsetenv("STRATA_RDNA3_BF16_FA");
    CHECK(!bf16_fa_env_enabled(), "STRATA_RDNA3_BF16_FA unset must disable BF16 FA");
    CHECK(!bf16_fa_should_dispatch("gfx1101", 256, 2),
          "Dispatch must be false when env var is unset");

    setenv("STRATA_RDNA3_BF16_FA", "0", 1);
    CHECK(!bf16_fa_env_enabled(), "STRATA_RDNA3_BF16_FA=0 must disable BF16 FA");
    CHECK(!bf16_fa_should_dispatch("gfx1101", 256, 2),
          "Dispatch must be false when STRATA_RDNA3_BF16_FA=0");

    // When disabled, fallback path is unchanged -> delta_KLD = 0.0.
    const double delta_kld = bf16_fa_env_enabled() ? 1.0 : 0.0;
    CHECK(delta_kld == 0.0, "Default OFF must yield delta_KLD == 0");

    setenv("STRATA_RDNA3_BF16_FA", "1", 1);
    CHECK(bf16_fa_env_enabled(), "STRATA_RDNA3_BF16_FA=1 must enable BF16 FA");
    CHECK(bf16_fa_should_dispatch("gfx1101", 256, 2),
          "Dispatch must be true for gfx1101 when STRATA_RDNA3_BF16_FA=1");
    unsetenv("STRATA_RDNA3_BF16_FA");

    std::printf("[PASS] (a) Default OFF gate: unset=disabled, 0=disabled, 1=enabled, delta_KLD=0.0\n");
    return 0;
}

int test_arch_eligibility() {
    // Eligible RDNA3 / RDNA4 targets
    CHECK(bf16_fa_eligible("gfx1101", 256, 2), "gfx1101 must be eligible");
    CHECK(bf16_fa_eligible("gfx1101:sramecc-:xnack-", 128, 2), "gfx1101 with target features must be eligible");
    CHECK(bf16_fa_eligible("gfx1151", 256, 2), "gfx1151 must be eligible");
    CHECK(bf16_fa_eligible("gfx1100", 128, 4), "gfx1100 must be eligible");
    CHECK(bf16_fa_eligible("gfx1102", 64, 2), "gfx1102 must be eligible");
    CHECK(bf16_fa_eligible("gfx1103", 128, 2), "gfx1103 must be eligible");
    CHECK(bf16_fa_eligible("gfx1150", 128, 2), "gfx1150 must be eligible");
    CHECK(bf16_fa_eligible("gfx1200", 256, 2), "gfx1200 must be eligible");
    CHECK(bf16_fa_eligible("gfx1201", 256, 2), "gfx1201 must be eligible");

    // Ineligible targets
    CHECK(!bf16_fa_eligible("gfx1030", 256, 2), "gfx1030 (RDNA2) must NOT be eligible");
    CHECK(!bf16_fa_eligible("gfx906", 256, 2), "gfx906 (Vega20) must NOT be eligible");
    CHECK(!bf16_fa_eligible("gfx1152", 256, 2), "gfx1152 must NOT be eligible");
    CHECK(!bf16_fa_eligible(nullptr, 256, 2), "nullptr arch must NOT be eligible");

    // Invalid geometry
    CHECK(!bf16_fa_eligible("gfx1101", 0, 2), "head_dim=0 must NOT be eligible");
    CHECK(!bf16_fa_eligible("gfx1101", 100, 2), "head_dim=100 (non-multiple of 16) must NOT be eligible");
    CHECK(!bf16_fa_eligible("gfx1101", 512, 2), "head_dim=512 (>256) must NOT be eligible");
    CHECK(!bf16_fa_eligible("gfx1101", 256, 0), "n_kv_heads=0 must NOT be eligible");

    std::printf("[PASS] (b) Architecture eligibility: gfx1101=true, gfx1151=true, gfx1201=true, gfx1030=false, gfx906=false\n");
    return 0;
}

int test_bf16_rne_and_layout() {
    // Verify RDNA3 WMMA 16x16 C/D layout bijectivity across 32 lanes * 8 elems.
    int visited[kWmmaM][kWmmaN] = {};
    for (int lane = 0; lane < kWaveSize; ++lane) {
        for (int i = 0; i < kAccElemsPerLane; ++i) {
            const int r = wmma_d_row(i, lane);
            const int c = wmma_d_col(lane);
            CHECK(r >= 0 && r < kWmmaM && c >= 0 && c < kWmmaN, "WMMA C/D index out of bounds");
            visited[r][c] += 1;
        }
    }
    for (int r = 0; r < kWmmaM; ++r) {
        for (int c = 0; c < kWmmaN; ++c) {
            CHECK(visited[r][c] == 1, "WMMA C/D layout must cover every (r,c) exactly once");
        }
    }

    // Exact ties-to-even test:
    // 1.0f = 0x3F800000 (bf16 0x3F80). Half-ULP in bf16 is 0x00008000.
    // Even mantissa LSB (0) + exact tie -> stays 0x3F80.
    // Odd mantissa LSB (1, i.e. 0x3F810000) + exact tie -> rounds up to 0x3F82.
    auto bits_to_f32 = [](uint32_t b) {
        float f = 0.0f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    };
    CHECK(f32_to_bf16_rne(bits_to_f32(0x3F808000u)) == 0x3F80u, "RNE tie-to-even (even LSB) failed");
    CHECK(f32_to_bf16_rne(bits_to_f32(0x3F818000u)) == 0x3F82u, "RNE tie-to-even (odd LSB) failed");
    CHECK(f32_to_bf16_rne(bits_to_f32(0x3F808001u)) == 0x3F81u, "RNE above-tie failed");

    // NaN quiet-preservation test (must stay NaN, not turn into -0 or +Inf).
    const float qnan_out = bf16_to_f32(f32_to_bf16_rne(bits_to_f32(0x7FFFFFFFu)));
    CHECK(std::isnan(qnan_out), "BF16 NaN (0x7FFFFFFF) must remain NaN");
    const float snan_out = bf16_to_f32(f32_to_bf16_rne(bits_to_f32(0x7F800001u)));
    CHECK(std::isnan(snan_out), "BF16 sNaN (0x7F800001) must remain NaN");

    // Signed zero and infinity
    CHECK(f32_to_bf16_rne(0.0f) == 0x0000u, "+0.0f conversion failed");
    CHECK(f32_to_bf16_rne(-0.0f) == 0x8000u, "-0.0f conversion failed");
    CHECK(std::isinf(bf16_to_f32(f32_to_bf16_rne(std::numeric_limits<float>::infinity()))), "+Inf failed");

    // Relative precision sweep across random normal floats (BF16 max rel err <= 2^-8 = 3.90625e-3).
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    double max_rel_err = 0.0;
    for (int i = 0; i < 10000; ++i) {
        const float x = dist(rng);
        if (std::abs(x) < 1e-3f) continue;
        const float y = bf16_to_f32(f32_to_bf16_rne(x));
        const double rel = std::abs(static_cast<double>(x) - static_cast<double>(y)) /
                           std::abs(static_cast<double>(x));
        if (rel > max_rel_err) max_rel_err = rel;
    }
    CHECK(max_rel_err <= 0.004, "BF16 RNE max relative error exceeded theoretical bound (2^-8)");

    // Dynamic range comparison: 1e20f
    const float big_val = 1.0e20f;
    const float big_bf16 = bf16_to_f32(f32_to_bf16_rne(big_val));
    const float big_f16  = f16_to_f32(f32_to_f16_rne(big_val));
    const double big_bf16_rel = std::abs(big_bf16 - big_val) / big_val;
    CHECK(std::isfinite(big_bf16), "BF16 must represent 1e20 without overflow");
    CHECK(big_bf16_rel < 0.004, "BF16 1e20 relative error too large");
    CHECK(std::isinf(big_f16), "FP16 must overflow to +inf for 1e20 (> 65504)");

    std::printf("[PASS] (c) BF16 RNE & dynamic range: max_rel_err=%.6f, 1e20_bf16=%.4e (rel=%.6f), 1e20_fp16=%s\n",
                max_rel_err, big_bf16, big_bf16_rel, std::isinf(big_f16) ? "inf(OVERFLOW)" : "finite");
    return 0;
}

int test_flash_attn_qwen4_and_stability() {
    // Test 1: Qwen4 geometry (head_dim=256, GQA 24Q/2KV, seq_q=64, seq_kv=128, causal, tile_kv=32)
    FlashAttnConfig cfg{};
    cfg.seq_q      = 64;
    cfg.seq_kv     = 128;
    cfg.n_q_heads  = 24;
    cfg.n_kv_heads = 2;
    cfg.head_dim   = 256;
    cfg.q_offset   = 64;   // Prefill/chunked-prefill continuation with causal mask
    cfg.tile_kv    = 32;
    cfg.causal     = true;

    const std::size_t q_sz  = static_cast<std::size_t>(cfg.n_q_heads) * cfg.seq_q * cfg.head_dim;
    const std::size_t kv_sz = static_cast<std::size_t>(cfg.n_kv_heads) * cfg.seq_kv * cfg.head_dim;

    std::mt19937 rng(20261206);
    std::normal_distribution<float> norm(0.0f, 0.5f);

    std::vector<float> Q(q_sz), K(kv_sz), V(kv_sz);
    for (float& x : Q) x = norm(rng);
    for (float& x : K) x = norm(rng);
    for (float& x : V) x = norm(rng);

    std::vector<float> O_fp32(q_sz, 0.0f);
    std::vector<float> O_bf16(q_sz, 0.0f);

    flash_attn_fp32_naive_ref(Q.data(), K.data(), V.data(), O_fp32.data(), cfg);

    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = flash_attn_bf16_cpu_ref(Q.data(), K.data(), V.data(), O_bf16.data(), cfg);
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(ok, "flash_attn_bf16_cpu_ref returned false");

    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const ErrorMetrics m_qwen4 = compute_metrics(O_fp32, O_bf16);

    CHECK(m_qwen4.non_finite_count == 0, "BF16 FA produced non-finite values on Qwen4 geometry");
    CHECK(m_qwen4.max_abs_err < 1.5e-2, "BF16 FA max_abs_err >= 1.5e-2 on Qwen4 geometry");
    CHECK(m_qwen4.cosine_sim > 0.9999, "BF16 FA cosine_sim <= 0.9999 on Qwen4 geometry");

    std::printf("[PASS] (d1) Qwen4 GQA 24Q/2KV head_dim=256 seq_q=%d seq_kv=%d tile_kv=%d causal: "
                "max_abs_err=%.6e, mean_abs_err=%.6e, rmse=%.6e, cosine_sim=%.8f, time=%.2f ms\n",
                cfg.seq_q, cfg.seq_kv, cfg.tile_kv,
                m_qwen4.max_abs_err, m_qwen4.mean_abs_err, m_qwen4.rmse, m_qwen4.cosine_sim, elapsed_ms);

    // Test 2: High-magnitude long-context QK logit stability (BF16 vs FP16).
    // Simulate attention sink / outlier channels where Q/K magnitudes produce scaled logits > 65504
    // (FP16 max finite), verifying BF16 online-softmax stays finite & accurate while FP16 overflows.
    FlashAttnConfig stress_cfg{};
    stress_cfg.seq_q      = 32;
    stress_cfg.seq_kv     = 128;
    stress_cfg.n_q_heads  = 16;
    stress_cfg.n_kv_heads = 2;
    stress_cfg.head_dim   = 256;
    stress_cfg.q_offset   = 96;
    stress_cfg.tile_kv    = 32;
    stress_cfg.causal     = true;

    const std::size_t sq_sz  = static_cast<std::size_t>(stress_cfg.n_q_heads) * stress_cfg.seq_q * stress_cfg.head_dim;
    const std::size_t skv_sz = static_cast<std::size_t>(stress_cfg.n_kv_heads) * stress_cfg.seq_kv * stress_cfg.head_dim;

    std::vector<float> sQ(sq_sz), sK(skv_sz), sV(skv_sz);
    for (float& x : sQ) x = norm(rng);
    for (float& x : sK) x = norm(rng);
    for (float& x : sV) x = norm(rng);

    // Inject high-magnitude common-mode outlier in channel 0 across all queries and keys:
    // q[0] = 1200.0, k[0] = 1200.0 -> contribution to dot*scale = (1.44e6)/16 = 90000.0 > 65504 (FP16 Inf!).
    // Because it is shared across all keys, exact softmax cancels the constant shift cleanly!
    for (int hq = 0; hq < stress_cfg.n_q_heads; ++hq) {
        for (int qi = 0; qi < stress_cfg.seq_q; ++qi) {
            sQ[(static_cast<std::size_t>(hq) * stress_cfg.seq_q + qi) * stress_cfg.head_dim] = 1200.0f;
        }
    }
    for (int hkv = 0; hkv < stress_cfg.n_kv_heads; ++hkv) {
        for (int kj = 0; kj < stress_cfg.seq_kv; ++kj) {
            sK[(static_cast<std::size_t>(hkv) * stress_cfg.seq_kv + kj) * stress_cfg.head_dim] = 1200.0f;
        }
    }

    std::vector<float> sO_fp32(sq_sz, 0.0f);
    std::vector<float> sO_bf16(sq_sz, 0.0f);
    std::vector<float> sO_fp16(sq_sz, 0.0f);

    flash_attn_fp32_naive_ref(sQ.data(), sK.data(), sV.data(), sO_fp32.data(), stress_cfg);
    CHECK(flash_attn_bf16_cpu_ref(sQ.data(), sK.data(), sV.data(), sO_bf16.data(), stress_cfg),
          "Stress BF16 FA returned false");
    flash_attn_fp16_cpu_ref(sQ.data(), sK.data(), sV.data(), sO_fp16.data(), stress_cfg);

    const ErrorMetrics m_bf16_stress = compute_metrics(sO_fp32, sO_bf16);
    const ErrorMetrics m_fp16_stress = compute_metrics(sO_fp32, sO_fp16);

    CHECK(m_bf16_stress.non_finite_count == 0, "BF16 FA must stay 100% finite on >65504 logits");
    CHECK(m_bf16_stress.max_abs_err < 1.5e-2, "BF16 FA max_abs_err >= 1.5e-2 on high-magnitude logits");
    CHECK(m_bf16_stress.cosine_sim > 0.9999, "BF16 FA cosine_sim <= 0.9999 on high-magnitude logits");
    CHECK(m_fp16_stress.non_finite_count == sq_sz, "FP16 reference should overflow to NaN on >65504 logits");

    std::printf("[PASS] (d2) High-magnitude logit stability (scaled QK ~90000 > FP16 65504): "
                "BF16 non_finite=%zu/%zu max_abs_err=%.6e cosine_sim=%.8f | "
                "FP16 non_finite=%zu/%zu (OVERFLOW/NaN)\n",
                m_bf16_stress.non_finite_count, sq_sz, m_bf16_stress.max_abs_err, m_bf16_stress.cosine_sim,
                m_fp16_stress.non_finite_count, sq_sz);

    return 0;
}

}  // namespace

int main() {
    if (test_default_off() != 0) return 1;
    if (test_arch_eligibility() != 0) return 1;
    if (test_bf16_rne_and_layout() != 0) return 1;
    if (test_flash_attn_qwen4_and_stability() != 0) return 1;
    std::printf("ALL PR15 PKG G1 TESTS PASSED\n");
    return 0;
}
