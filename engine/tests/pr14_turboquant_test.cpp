// pr14_turboquant_test.cpp
// Unit test for PR #14 Package E2: TurboQuant 3.5-bit KV compression prototype (turboquant_kv.hpp).
// Verifies:
//   1. Default-OFF opt-in behavior (STRATA_TURBOQUANT_KV)
//   2. Compressed KV sizes and Qwen4-35B-A3B 1M context (10 QSA layers, 2 KV heads) VRAM <= 4.6 GiB
//   3. Orthogonal RWHT round-trip & inner product preservation
//   4. Unbiased inner product estimation on 1000 normal Q/K pairs (head_dim = 256):
//        - Pearson correlation r > 0.96
//        - Low bias (mean signed error & regression slope ~1.0, eliminating 3-bit MSE shrinkage)
//   5. Value (V) quantization/dequantization fidelity
//   6. Edge cases (zero vectors, scale invariance)

#include "strata/kernels/turboquant_kv.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace tq = strata::kernels::turboquant;

static int g_failures = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            std::fprintf(stderr, "FAIL: %s (line %d)\n", (msg), __LINE__);     \
            ++g_failures;                                                      \
        }                                                                      \
    } while (0)

static void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static double dot_f32(const float* a, const float* b, int n) {
    double s = 0.0;
    for (int i = 0; i < n; ++i) {
        s += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    }
    return s;
}

static double norm_f32(const float* a, int n) {
    return std::sqrt(dot_f32(a, a, n));
}

int main() {
    std::printf("=== PR #14 Package E2: TurboQuant 3.5-bit KV Unit Tests ===\n");

    // -------------------------------------------------------------------------
    // Test 1: Opt-in default OFF toggle
    // -------------------------------------------------------------------------
    set_env_var("STRATA_TURBOQUANT_KV", nullptr);
    CHECK(!tq::turboquant_kv_enabled(), "default OFF when STRATA_TURBOQUANT_KV unset");
    CHECK(!tq::turboquant_config_from_env().enabled, "config default OFF");

    set_env_var("STRATA_TURBOQUANT_KV", "0");
    CHECK(!tq::turboquant_kv_enabled(), "OFF when STRATA_TURBOQUANT_KV=0");

    set_env_var("STRATA_TURBOQUANT_KV", "1");
    CHECK(tq::turboquant_kv_enabled(), "ON when STRATA_TURBOQUANT_KV=1");
    set_env_var("STRATA_TURBOQUANT_KV", nullptr);
    std::printf("[Test 1] Opt-in default OFF toggle: PASS\n");

    // -------------------------------------------------------------------------
    // Test 2: Compressed slot sizes & 1M 10-layer Qwen4-35B-A3B KV VRAM <= 4.6 GiB
    // -------------------------------------------------------------------------
    static_assert(tq::kHeadDim == 256, "head_dim must be 256");
    static_assert(tq::kKeyBytesPerTokenHead == 132, "K slot must be 132 B");
    static_assert(tq::kValBytesPerTokenHead == 98, "V slot must be 98 B");
    static_assert(tq::kKvBytesPerTokenHead == 230, "K+V slot must be 230 B");
    static_assert(tq::kQwen41mKvVramGiB <= 4.6, "1M 10-layer KV VRAM must be <= 4.6 GiB");

    const uint64_t kv_1m_bytes = tq::total_kv_vram_bytes(tq::kContext1M, 10, 2);
    const double kv_1m_gib = tq::total_kv_vram_gib(tq::kContext1M, 10, 2);
    CHECK(kv_1m_gib > 4.0 && kv_1m_gib <= 4.6, "1M 10-layer KV VRAM within (4.0, 4.6] GiB");
    std::printf(
        "[Test 2] KV Sizing: K=%zu B, V=%zu B, K+V=%zu B (%.3f bits/dim), "
        "1M (10 QSA layers, 2 KV heads) = %llu B (%.3f GiB <= 4.6 GiB): PASS\n",
        tq::kKeyBytesPerTokenHead,
        tq::kValBytesPerTokenHead,
        tq::kKvBytesPerTokenHead,
        tq::kEffectiveBitsPerDim,
        static_cast<unsigned long long>(kv_1m_bytes),
        kv_1m_gib);

    // -------------------------------------------------------------------------
    // Test 3: RWHT orthogonality & round-trip exactness
    // -------------------------------------------------------------------------
    std::mt19937 rng(20261206u);
    std::normal_distribution<float> norm_dist(0.0f, 1.0f);

    float x[tq::kHeadDim], y[tq::kHeadDim], x_rec[tq::kHeadDim];
    float q_tmp[tq::kHeadDim], q_rot[tq::kHeadDim];
    for (int i = 0; i < tq::kHeadDim; ++i) {
        x[i] = norm_dist(rng);
        q_tmp[i] = norm_dist(rng);
    }
    tq::rwht256_forward(x, y);
    tq::rwht256_inverse(y, x_rec);
    tq::rwht256_forward(q_tmp, q_rot);

    float max_rt_err = 0.0f;
    for (int i = 0; i < tq::kHeadDim; ++i) {
        max_rt_err = std::max(max_rt_err, std::fabs(x[i] - x_rec[i]));
    }
    const double orig_dot = dot_f32(q_tmp, x, tq::kHeadDim);
    const double rot_dot = dot_f32(q_rot, y, tq::kHeadDim);
    CHECK(max_rt_err < 1e-5f, "RWHT round-trip max error < 1e-5");
    CHECK(std::fabs(orig_dot - rot_dot) < 1e-4, "RWHT preserves inner product");
    std::printf("[Test 3] RWHT Orthogonality: max_rt_err=%.2e, |dot_diff|=%.2e: PASS\n",
                max_rt_err, std::fabs(orig_dot - rot_dot));

    // -------------------------------------------------------------------------
    // Test 4: TurboQuant 3.5-bit Unbiased Inner Product on 1000 normal Q/K pairs
    // -------------------------------------------------------------------------
    constexpr int kNumPairs = 1000;
    std::vector<double> truth(kNumPairs);
    std::vector<double> est_tq(kNumPairs);
    std::vector<double> est_mse(kNumPairs);

    double sum_t = 0.0, sum_e = 0.0, sum_m = 0.0;
    double sum_err_tq = 0.0, sum_sq_err_tq = 0.0;
    double sum_t_sq = 0.0, sum_te = 0.0, sum_tm = 0.0;

    for (int p = 0; p < kNumPairs; ++p) {
        float q[tq::kHeadDim], k[tq::kHeadDim];
        for (int i = 0; i < tq::kHeadDim; ++i) {
            q[i] = norm_dist(rng);
            k[i] = norm_dist(rng);
        }
        tq::PreparedQuery256 pq;
        tq::prepare_query(q, pq);

        tq::QuantizedKey256 qk;
        tq::quantize_k(k, qk);

        const double dt = dot_f32(q, k, tq::kHeadDim);
        const double de = static_cast<double>(tq::estimate_dot_unbiased(pq, qk));
        const double dm = static_cast<double>(tq::estimate_dot_mse_only(pq, qk));

        truth[p] = dt;
        est_tq[p] = de;
        est_mse[p] = dm;

        sum_t += dt;
        sum_e += de;
        sum_m += dm;
        sum_err_tq += (de - dt);
        sum_sq_err_tq += (de - dt) * (de - dt);
        sum_t_sq += dt * dt;
        sum_te += dt * de;
        sum_tm += dt * dm;
    }

    const double mean_t = sum_t / kNumPairs;
    const double mean_e = sum_e / kNumPairs;
    double cov = 0.0, var_t = 0.0, var_e = 0.0;
    for (int p = 0; p < kNumPairs; ++p) {
        const double dt = truth[p] - mean_t;
        const double de = est_tq[p] - mean_e;
        cov += dt * de;
        var_t += dt * dt;
        var_e += de * de;
    }
    const double pearson_r = cov / std::sqrt(var_t * var_e);
    const double mean_bias = sum_err_tq / kNumPairs;
    const double rmse = std::sqrt(sum_sq_err_tq / kNumPairs);
    const double slope_tq = sum_te / sum_t_sq;
    const double slope_mse = sum_tm / sum_t_sq;

    CHECK(pearson_r > 0.96, "TurboQuant 3.5-bit Pearson r > 0.96");
    CHECK(std::fabs(mean_bias) < 0.35, "TurboQuant 3.5-bit low mean bias on N(0,1)^256");
    CHECK(std::fabs(slope_tq - 1.0) < 0.025, "TurboQuant 3.5-bit unbiased regression slope near 1.0");
    CHECK(std::fabs(slope_tq - 1.0) < std::fabs(slope_mse - 1.0),
          "QJL residual correction reduces shrinkage bias vs 3-bit MSE-only");

    std::printf(
        "[Test 4] 1000 Normal Q/K Pairs (dim=256): Pearson r=%.5f (>0.96), "
        "mean_bias=%+.4f, RMSE=%.4f, slope_TQ=%.4f vs slope_MSE3=%.4f: PASS\n",
        pearson_r, mean_bias, rmse, slope_tq, slope_mse);

    // -------------------------------------------------------------------------
    // Test 4b: Positively correlated Q/K pairs (explicit non-zero mean dot bias check)
    // -------------------------------------------------------------------------
    double corr_true_sum = 0.0, corr_tq_sum = 0.0, corr_mse_sum = 0.0;
    for (int p = 0; p < kNumPairs; ++p) {
        float q[tq::kHeadDim], k[tq::kHeadDim];
        for (int i = 0; i < tq::kHeadDim; ++i) {
            q[i] = norm_dist(rng);
            k[i] = 0.7f * q[i] + 0.7141428f * norm_dist(rng);
        }
        tq::QuantizedKey256 qk;
        tq::quantize_k(k, qk);
        tq::PreparedQuery256 pq;
        tq::prepare_query(q, pq);
        corr_true_sum += dot_f32(q, k, tq::kHeadDim);
        corr_tq_sum += static_cast<double>(tq::estimate_dot_unbiased(pq, qk));
        corr_mse_sum += static_cast<double>(tq::estimate_dot_mse_only(pq, qk));
    }
    const double rel_bias_tq = (corr_tq_sum - corr_true_sum) / corr_true_sum;
    const double rel_bias_mse = (corr_mse_sum - corr_true_sum) / corr_true_sum;
    CHECK(std::fabs(rel_bias_tq) < 0.015, "Correlated Q/K relative bias < 1.5%");
    CHECK(std::fabs(rel_bias_tq) < std::fabs(rel_bias_mse),
          "Correlated Q/K: QJL beats MSE-only bias");
    std::printf(
        "[Test 4b] Correlated Q/K Bias Check (1000 pairs): rel_bias_TQ=%+.4f%% vs rel_bias_MSE3=%+.4f%%: PASS\n",
        rel_bias_tq * 100.0, rel_bias_mse * 100.0);

    // -------------------------------------------------------------------------
    // Test 5: Value (V) Quantization & Dequantization Fidelity
    // -------------------------------------------------------------------------
    double sum_cos_v = 0.0, sum_rel_err_v = 0.0;
    for (int p = 0; p < kNumPairs; ++p) {
        float v[tq::kHeadDim], v_rec[tq::kHeadDim];
        for (int i = 0; i < tq::kHeadDim; ++i) {
            v[i] = norm_dist(rng);
        }
        tq::QuantizedValue256 qv;
        tq::quantize_v(v, qv);
        tq::dequantize_v(qv, v_rec);

        const double nv = norm_f32(v, tq::kHeadDim);
        const double nr = norm_f32(v_rec, tq::kHeadDim);
        const double cos_sim = dot_f32(v, v_rec, tq::kHeadDim) / (nv * nr);
        double diff2 = 0.0;
        for (int i = 0; i < tq::kHeadDim; ++i) {
            const double d = static_cast<double>(v[i] - v_rec[i]);
            diff2 += d * d;
        }
        sum_cos_v += cos_sim;
        sum_rel_err_v += std::sqrt(diff2) / nv;
    }
    const double avg_cos_v = sum_cos_v / kNumPairs;
    const double avg_rel_err_v = sum_rel_err_v / kNumPairs;
    CHECK(avg_cos_v > 0.975, "V dequantization cosine similarity > 0.975");
    CHECK(avg_rel_err_v < 0.22, "V dequantization relative RMSE < 0.22");
    std::printf("[Test 5] Value (V) 3-bit Dequantization (1000 vectors): avg_cos=%.5f, avg_rel_RMSE=%.4f: PASS\n",
                avg_cos_v, avg_rel_err_v);

    // -------------------------------------------------------------------------
    // Test 6: Edge cases (zero vectors & scale invariance)
    // -------------------------------------------------------------------------
    float zeros[tq::kHeadDim] = {0.0f};
    tq::QuantizedKey256 qk_zero;
    tq::quantize_k(zeros, qk_zero);
    const float dot_zero = tq::estimate_dot_unbiased(q_tmp, qk_zero);
    CHECK(dot_zero == 0.0f && !std::isnan(dot_zero), "Zero K vector yields exact 0.0 dot");

    tq::QuantizedValue256 qv_zero;
    tq::quantize_v(zeros, qv_zero);
    float v_zero_rec[tq::kHeadDim];
    tq::dequantize_v(qv_zero, v_zero_rec);
    bool all_zero = true;
    for (int i = 0; i < tq::kHeadDim; ++i) {
        if (v_zero_rec[i] != 0.0f) all_zero = false;
    }
    CHECK(all_zero, "Zero V vector dequantizes to all zeros");

    // Scale invariance: multiply K by 100.0
    float k_scaled[tq::kHeadDim];
    for (int i = 0; i < tq::kHeadDim; ++i) k_scaled[i] = x[i] * 100.0f;
    tq::QuantizedKey256 qk_1, qk_100;
    tq::quantize_k(x, qk_1);
    tq::quantize_k(k_scaled, qk_100);
    const float d1 = tq::estimate_dot_unbiased(q_tmp, qk_1);
    const float d100 = tq::estimate_dot_unbiased(q_tmp, qk_100);
    CHECK(std::fabs(d100 - d1 * 100.0f) <= std::fabs(d1 * 100.0f) * 0.01f + 1e-2f,
          "Scale invariance (100x K) preserved within fp16 norm precision");
    std::printf("[Test 6] Edge Cases (zero K/V & 100x scale invariance): PASS\n");

    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL PR #14 PACKAGE E2 TURBOQUANT TESTS PASSED ===\n");
    return 0;
}
