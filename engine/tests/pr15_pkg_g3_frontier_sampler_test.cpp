// engine/tests/pr15_pkg_g3_frontier_sampler_test.cpp
// PR #15 Package G3: Frontier Zero-VRAM Sampler Pack (EES + EDT + CCD/EAACD)
// C++17 unit + performance verification test.

#include "strata/core/frontier_sampler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s (line %d): %s\n", __func__,       \
                         __LINE__, msg);                                      \
            ++g_failures;                                                     \
        }                                                                     \
    } while (0)

double compute_kld_from_logits(const std::vector<float>& p_logits,
                               const std::vector<float>& q_logits) {
    const size_t n = p_logits.size();
    double max_p = -std::numeric_limits<double>::infinity();
    double max_q = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        if (p_logits[i] > max_p) max_p = p_logits[i];
        if (q_logits[i] > max_q) max_q = q_logits[i];
    }
    double sum_p = 0.0, sum_q = 0.0;
    for (size_t i = 0; i < n; ++i) {
        sum_p += std::exp(static_cast<double>(p_logits[i]) - max_p);
        sum_q += std::exp(static_cast<double>(q_logits[i]) - max_q);
    }
    double kld = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double p = std::exp(static_cast<double>(p_logits[i]) - max_p) / sum_p;
        const double q = std::exp(static_cast<double>(q_logits[i]) - max_q) / sum_q;
        if (p > 0.0) {
            kld += p * std::log(p / q);
        }
    }
    return kld;
}

// (a) All default OFF -> bit-exact logits (delta-KLD = 0)
void test_default_off_bit_exact() {
    strata::core::FrontierSamplerConfig cfg;
    CHECK(!cfg.ees_enabled && !cfg.edt_enabled && !cfg.ccd_enabled,
          "All primitives must default OFF");
    CHECK(!cfg.any_enabled(), "any_enabled() must be false by default");

    std::vector<float> orig(4096);
    std::vector<float> lower(4096);
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 3.0f);
    for (size_t i = 0; i < orig.size(); ++i) {
        orig[i] = dist(rng);
        lower[i] = dist(rng);
    }
    std::vector<float> work = orig;

    strata::core::FrontierSamplerScratch scratch;
    const auto res = strata::core::apply_frontier_sampler(
        work.data(), work.size(), cfg, scratch, lower.data());

    CHECK(res.passthrough, "Result must report passthrough=true when default OFF");
    CHECK(!res.ees_applied && !res.edt_applied && !res.ccd_applied,
          "No primitive should be applied when default OFF");
    CHECK(std::memcmp(work.data(), orig.data(), orig.size() * sizeof(float)) == 0,
          "Logits must be bit-exact unchanged when default OFF");
    const double dkld = compute_kld_from_logits(orig, work);
    CHECK(dkld == 0.0, "Delta-KLD must be strictly 0.0");

    std::printf("[PASS] (a) Default OFF bit-exact passthrough: delta_KLD=%.1f, memcmp=0\n", dkld);
}

// (b) EES first-crossing cutoff on peaked (k*=1), bimodal (k*=2), flat uniform,
//     and temperature monotonicity without retuning.
void test_ees_cutoff_and_monotonicity() {
    strata::core::FrontierSamplerScratch scratch;

    // 1. Peaked distribution -> k* = 1
    {
        std::vector<float> logits(64, 0.0f);
        logits[7] = 10.0f;
        const size_t k_star = strata::core::apply_ees(logits.data(), logits.size(), 256, scratch);
        CHECK(k_star == 1, "Peaked distribution must yield k*=1");
        size_t finite_count = 0;
        for (float v : logits) {
            if (std::isfinite(v)) ++finite_count;
        }
        CHECK(finite_count == 1 && logits[7] == 10.0f, "Only peak token should remain finite");
    }

    // 2. Bimodal distribution -> k* = 2
    {
        std::vector<float> logits(64, 0.0f);
        logits[3] = 10.0f;
        logits[19] = 10.0f;
        const size_t k_star = strata::core::apply_ees(logits.data(), logits.size(), 256, scratch);
        CHECK(k_star == 2, "Bimodal distribution must yield k*=2");
        size_t finite_count = 0;
        for (float v : logits) {
            if (std::isfinite(v)) ++finite_count;
        }
        CHECK(finite_count == 2 && logits[3] == 10.0f && logits[19] == 10.0f,
              "Both bimodal peaks should remain finite");
    }

    // 3. Flat uniform distribution -> retains full prefix (k* = V)
    {
        constexpr size_t kV = 64;
        std::vector<float> logits(kV, 1.5f);
        const size_t k_star = strata::core::apply_ees(logits.data(), logits.size(), 256, scratch);
        CHECK(k_star == kV, "Flat uniform distribution must retain all V tokens");
        size_t finite_count = 0;
        for (float v : logits) {
            if (std::isfinite(v)) ++finite_count;
        }
        CHECK(finite_count == kV, "All tokens in flat uniform must remain finite");
    }

    // 4. Monotonicity across temperatures without retuning
    {
        constexpr size_t kV = 128;
        std::vector<float> base(kV);
        for (size_t i = 0; i < kV; ++i) {
            base[i] = -0.35f * static_cast<float>(i);
        }
        const float temps[] = {0.2f, 0.4f, 0.6f, 0.8f, 1.0f, 1.5f, 2.0f, 3.0f};
        std::vector<size_t> k_stars;
        for (float t : temps) {
            std::vector<float> scaled(kV);
            for (size_t i = 0; i < kV; ++i) {
                scaled[i] = base[i] / t;
            }
            k_stars.push_back(strata::core::apply_ees(scaled.data(), scaled.size(), 256, scratch));
        }
        for (size_t i = 1; i < k_stars.size(); ++i) {
            CHECK(k_stars[i] >= k_stars[i - 1],
                  "EES k* must be non-decreasing as temperature increases");
        }
        CHECK(k_stars.front() < k_stars.back(),
              "EES k* must expand from low temperature to high temperature");

        std::printf("[PASS] (b) EES cutoffs: peaked=1, bimodal=2, uniform=64 | temp sweep k*=[");
        for (size_t i = 0; i < k_stars.size(); ++i) {
            std::printf("%zu%s", k_stars[i], (i + 1 < k_stars.size()) ? "," : "");
        }
        std::printf("]\n");
    }
}

// (c) EDT temperature adaptation: low entropy -> lower T_eff (sharper),
//     high entropy -> higher T_eff (exploratory), clamped safely.
void test_edt_adaptation() {
    strata::core::FrontierSamplerConfig cfg;
    cfg.edt_enabled = true;
    cfg.edt_t0 = 0.6f;
    cfg.edt_n = 0.8f;
    cfg.edt_theta = 1.0f;
    cfg.edt_t_min = 0.05f;
    cfg.edt_t_max = 2.0f;

    strata::core::FrontierSamplerScratch scratch;

    // Low entropy (peaked)
    std::vector<float> peaked(64, 0.0f);
    peaked[0] = 10.0f;
    float h_low = 0.0f;
    const float t_low = strata::core::apply_edt(peaked.data(), peaked.size(), cfg, scratch, &h_low);

    // Medium entropy
    std::vector<float> med(64, -10.0f);
    med[0] = 2.0f;
    med[1] = 1.5f;
    med[2] = 1.0f;
    med[3] = 0.5f;
    float h_med = 0.0f;
    const float t_med = strata::core::apply_edt(med.data(), med.size(), cfg, scratch, &h_med);

    // High entropy (uniform)
    std::vector<float> flat(64, 1.0f);
    float h_high = 0.0f;
    const float t_high = strata::core::apply_edt(flat.data(), flat.size(), cfg, scratch, &h_high);

    CHECK(h_low < h_med && h_med < h_high, "Entropies should satisfy h_low < h_med < h_high");
    CHECK(t_low < t_med && t_med < t_high, "EDT T_eff should increase monotonically with entropy");
    CHECK(t_low >= cfg.edt_t_min && t_high <= cfg.edt_t_max, "EDT T_eff must stay within [t_min, t_max]");

    // Extreme zero-entropy clamp safety (no NaN/Inf)
    const float t_zero_h = strata::core::compute_edt_temperature(0.0, 0.6f, 0.8f, 1.0f, 0.05f, 2.0f);
    CHECK(std::isfinite(t_zero_h) && std::fabs(t_zero_h - 0.05f) < 1e-6f,
          "Zero entropy must clamp safely to t_min");

    // Upper clamp safety
    const float t_upper = strata::core::compute_edt_temperature(5.0, 5.0f, 0.8f, 1.0f, 0.05f, 2.0f);
    CHECK(std::isfinite(t_upper) && std::fabs(t_upper - 2.0f) < 1e-6f,
          "Large T0 must clamp safely to t_max");

    std::printf("[PASS] (c) EDT adaptation: low(H=%.4f -> T=%.4f), med(H=%.4f -> T=%.4f), "
                "high(H=%.4f -> T=%.4f), clamp=[%.2f, %.2f]\n",
                h_low, t_low, h_med, t_med, h_high, t_high, t_zero_h, t_upper);
}

// (d) CCD confidence gate: confident token (p_top1 = 0.92 >= 0.70) skips contrastive pass
//     completely (bit-exact); uncertain token (p_top1 = 0.40) boosts upper-layer signal over
//     lower-layer hallucination while respecting plausibility mask.
void test_ccd_confidence_gate_and_contrast() {
    strata::core::FrontierSamplerConfig cfg;
    cfg.ccd_enabled = true;
    cfg.ccd_alpha = 0.3f;
    cfg.ccd_conf_thresh = 0.70f;
    cfg.ccd_beta = 0.1f;

    strata::core::FrontierSamplerScratch scratch;

    // 1. Confident token: p_top1 = 0.92 >= 0.70 -> bit-exact skip
    {
        std::vector<float> upper = {
            std::log(0.92f), std::log(0.04f), std::log(0.02f), std::log(0.02f)
        };
        const std::vector<float> upper_orig = upper;
        std::vector<float> lower = {10.0f, -10.0f, -10.0f, -10.0f};

        float p_top1 = 0.0f;
        size_t plausible = 999;
        const bool applied = strata::core::apply_ccd(
            upper.data(), lower.data(), upper.size(), cfg, scratch, &p_top1, &plausible);

        CHECK(!applied, "Confident token (p_top1=0.92 >= 0.70) must skip CCD");
        CHECK(std::fabs(p_top1 - 0.92f) < 1e-4f, "Measured p_top1 should be ~0.92");
        CHECK(plausible == 0, "Zero contrastive work when skipped");
        CHECK(std::memcmp(upper.data(), upper_orig.data(), upper.size() * sizeof(float)) == 0,
              "Confident token logits must remain bit-exact");
    }

    // 2. Uncertain token: p_top1 = 0.40 < 0.70 -> contrastive boost + plausibility mask
    {
        // p_upper = [0.40, 0.35, 0.20, 0.02, 0.03]; beta * p_top1 = 0.04
        // Plausible: tokens 0, 1, 2. Implausible: tokens 3, 4.
        std::vector<float> upper = {
            std::log(0.40f),  // token 0: lower-layer hallucination
            std::log(0.35f),  // token 1: true upper-layer signal
            std::log(0.20f),  // token 2: plausible alternative
            std::log(0.02f),  // token 3: implausible garbage (even with extreme negative lower logit)
            std::log(0.03f)   // token 4: implausible
        };
        const std::vector<float> upper_orig = upper;
        std::vector<float> lower = {
            4.0f,    // lower strongly favors hallucination token 0
            -2.0f,   // lower misses factual token 1
            0.0f,
            -50.0f,  // extreme negative lower logit on implausible token 3 (must stay masked!)
            -20.0f
        };

        float p_top1 = 0.0f;
        size_t plausible = 0;
        const bool applied = strata::core::apply_ccd(
            upper.data(), lower.data(), upper.size(), cfg, scratch, &p_top1, &plausible);

        CHECK(applied, "Uncertain token (p_top1=0.40 < 0.70) must trigger CCD");
        CHECK(std::fabs(p_top1 - 0.40f) < 1e-4f, "Measured p_top1 should be ~0.40");
        CHECK(plausible == 3, "Exactly 3 tokens should pass plausibility mask (p >= 0.04)");

        // Verify exact contrastive formula on plausible tokens
        for (size_t i = 0; i < 3; ++i) {
            const float expected = (1.0f + cfg.ccd_alpha) * upper_orig[i] - cfg.ccd_alpha * lower[i];
            CHECK(std::fabs(upper[i] - expected) < 1e-5f,
                  "Plausible token must match (1+alpha)*l_upper - alpha*l_lower");
        }
        // Upper-layer factual signal (token 1) must now beat lower-layer hallucination (token 0)
        CHECK(upper[1] > upper[0],
              "Contrastive adjustment must boost upper-layer signal (token 1) over hallucination (token 0)");
        // Implausible tokens must be masked to -inf
        CHECK(std::isinf(upper[3]) && upper[3] < 0.0f,
              "Implausible token 3 must be masked to -inf despite negative lower logit");
        CHECK(std::isinf(upper[4]) && upper[4] < 0.0f,
              "Implausible token 4 must be masked to -inf");

        std::printf("[PASS] (d) CCD gate & contrast: confident(p1=0.92 -> skipped, bit-exact) | "
                    "uncertain(p1=%.2f -> applied, plausible=%zu, l'[1]=%.3f > l'[0]=%.3f, masked=-inf)\n",
                    p_top1, plausible, upper[1], upper[0]);
    }
}

// (e) Performance benchmark on Qwen4 vocabulary (V = 248,320)
void test_perf_qwen4_vocab() {
    constexpr size_t kQwen4Vocab = 248320;
    constexpr int kWarmup = 20;
    constexpr int kIters = 200;

    std::mt19937 rng(1337);
    std::normal_distribution<float> bg_dist(-6.0f, 1.5f);

    // Construct realistic Qwen4-scale upper & lower logits:
    // Case 1: Confident decode step (p_top1 ~ 0.85, CCD gate skips)
    // Case 2: Uncertain decode step (p_top1 ~ 0.35, full CCD + EDT + EES)
    std::vector<float> base_confident(kQwen4Vocab);
    std::vector<float> base_uncertain(kQwen4Vocab);
    std::vector<float> lower(kQwen4Vocab);
    for (size_t i = 0; i < kQwen4Vocab; ++i) {
        const float v = bg_dist(rng);
        base_confident[i] = v;
        base_uncertain[i] = v;
        lower[i] = bg_dist(rng);
    }
    // Hot head for confident step
    base_confident[1000] = 14.0f;
    base_confident[2000] = 11.5f;
    base_confident[3000] = 11.0f;

    // Hot head for uncertain step
    base_uncertain[1000] = 12.0f;
    base_uncertain[2000] = 11.7f;
    base_uncertain[3000] = 11.4f;
    base_uncertain[4000] = 11.1f;
    base_uncertain[5000] = 10.6f;

    strata::core::FrontierSamplerConfig cfg;
    cfg.ees_enabled = true;
    cfg.ees_top_m = 256;
    cfg.edt_enabled = true;
    cfg.ccd_enabled = true;

    strata::core::FrontierSamplerScratch scratch;
    scratch.reserve(256);

    std::vector<float> work(kQwen4Vocab);
    volatile size_t sink = 0;

    auto bench = [&](const std::vector<float>& src, const char* label) -> double {
        for (int i = 0; i < kWarmup; ++i) {
            std::memcpy(work.data(), src.data(), kQwen4Vocab * sizeof(float));
            auto r = strata::core::apply_frontier_sampler(work.data(), kQwen4Vocab, cfg, scratch, lower.data());
            sink += r.ees_k_star;
        }
        double total_us = 0.0;
        for (int i = 0; i < kIters; ++i) {
            std::memcpy(work.data(), src.data(), kQwen4Vocab * sizeof(float));
            const auto t0 = std::chrono::steady_clock::now();
            auto r = strata::core::apply_frontier_sampler(work.data(), kQwen4Vocab, cfg, scratch, lower.data());
            const auto t1 = std::chrono::steady_clock::now();
            total_us += std::chrono::duration<double, std::micro>(t1 - t0).count();
            sink += r.ees_k_star;
        }
        const double avg_us = total_us / static_cast<double>(kIters);
        std::printf("[PERF] (e) Qwen4 V=%zu %s (EES+EDT+CCD, M=256): %.2f us/token (%.3f ms)\n",
                    kQwen4Vocab, label, avg_us, avg_us / 1000.0);
        return avg_us;
    };

    const double us_conf = bench(base_confident, "confident (CCD gate skip)");
    const double us_uncert = bench(base_uncertain, "uncertain (CCD+EDT+EES full)");
    (void)sink;

    CHECK(us_conf < 1000.0, "Confident EES+EDT+CCD latency must be sub-millisecond (< 1000 us/token)");
    CHECK(us_uncert < 1000.0, "Uncertain EES+EDT+CCD latency must be sub-millisecond (< 1000 us/token)");
}

}  // namespace

int main() {
    test_default_off_bit_exact();
    test_ees_cutoff_and_monotonicity();
    test_edt_adaptation();
    test_ccd_confidence_gate_and_contrast();
    test_perf_qwen4_vocab();

    if (g_failures == 0) {
        std::printf("\nALL PR #15 PACKAGE G3 FRONTIER SAMPLER TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "\nPR #15 PACKAGE G3 FAILED (%d failures)\n", g_failures);
    return 1;
}
