// engine/tests/pr15_pkg_g2_soft_thinking_test.cpp
// PR #15 Package G2: Soft Thinking unit + precision + performance verification.
#include "strata/core/soft_thinking.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace strata::core;

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << " (" << (msg)    \
                      << ")\n";                                                       \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

void clear_soft_thinking_env() {
    unsetenv("STRATA_SOFT_THINKING");
    unsetenv("STRATA_SOFT_THINKING_TOPK");
    unsetenv("STRATA_SOFT_THINKING_MIN_P");
    unsetenv("STRATA_SOFT_THINKING_COLD_STOP_ENTROPY");
    unsetenv("STRATA_SOFT_THINKING_MAX_STEPS");
}

void test_a_default_off_passthrough() {
    clear_soft_thinking_env();

    SoftThinkingEngine eng;
    eng.set_think_tokens(151667, 151668);

    CHECK(!eng.enabled(), "default STRATA_SOFT_THINKING must be OFF");
    CHECK(eng.config().top_k == 8, "default top_k == 8");
    CHECK(std::fabs(eng.config().min_p - 0.05f) < 1e-6f, "default min_p == 0.05");
    CHECK(std::fabs(eng.config().cold_stop_entropy - 0.15f) < 1e-6f, "default cold_stop_entropy == 0.15");
    CHECK(eng.config().max_steps == 0, "default max_steps == 0 (unlimited)");
    CHECK(!eng.should_bypass_spec_decode(), "spec decode must NOT be bypassed when OFF");

    // Even if <think> is observed, OFF engine must keep spec decode active and passthrough bit-exactly.
    eng.observe_token(151667);
    CHECK(eng.in_think_block(), "think state tracked");
    CHECK(!eng.should_bypass_spec_decode(), "OFF engine never bypasses spec decode inside <think>");

    const int32_t tids[4] = {10, 20, 30, 40};
    const float probs[4] = {0.25f, 0.25f, 0.25f, 0.25f};
    std::vector<float> emb_table(64 * 16, 1.0f);
    std::vector<float> out_emb(16, -999.0f);

    const SoftStepResult r1 = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 16, out_emb.data(), 42);
    CHECK(r1.mode == SoftStepMode::Discrete, "OFF mode returns Discrete");
    CHECK(r1.token_id == 42, "OFF mode preserves exact sampled token ID");
    CHECK(out_emb[0] == -999.0f && out_emb[15] == -999.0f, "OFF mode does not touch out_emb");

    const float logits[8] = {0.1f, 0.2f, 2.5f, 2.4f, 2.3f, 0.0f, -1.0f, 0.5f};
    const SoftStepResult r2 = eng.step_from_logits(
        logits, 8, 1.0f, emb_table.data(), EmbedDType::FP32, 16, out_emb.data(), 7);
    CHECK(r2.mode == SoftStepMode::Discrete, "OFF logits path returns Discrete");
    CHECK(r2.token_id == 7, "OFF logits path preserves exact sampled token ID");

    std::cout << "[PASS] (a) Default OFF passthrough (ΔKLD=0, should_bypass_spec_decode==false)\n";
}

void test_b_think_state_and_spec_decode_mutex() {
    clear_soft_thinking_env();
    setenv("STRATA_SOFT_THINKING", "1", 1);
    setenv("STRATA_SOFT_THINKING_TOPK", "8", 1);
    setenv("STRATA_SOFT_THINKING_MIN_P", "0.05", 1);
    setenv("STRATA_SOFT_THINKING_COLD_STOP_ENTROPY", "0.15", 1);
    setenv("STRATA_SOFT_THINKING_MAX_STEPS", "2", 1);

    SoftThinkingEngine eng;
    constexpr int32_t kThinkStart = 151667;
    constexpr int32_t kThinkEnd = 151668;
    eng.set_think_tokens(kThinkStart, kThinkEnd);

    CHECK(eng.enabled(), "STRATA_SOFT_THINKING=1 enables engine");
    CHECK(eng.config().max_steps == 2, "STRATA_SOFT_THINKING_MAX_STEPS=2 parsed");

    const int32_t tids[4] = {1, 2, 3, 4};
    const float probs[4] = {0.30f, 0.28f, 0.22f, 0.20f};
    std::vector<float> emb_table(16 * 8, 0.5f);
    std::vector<float> out_emb(8, 0.0f);

    // 1. Before <think>: outside think block, spec decode active, returns Discrete.
    CHECK(!eng.in_think_block(), "initially outside <think>");
    CHECK(!eng.should_bypass_spec_decode(), "spec decode active before <think>");
    SoftStepResult r_before = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 8, out_emb.data(), 99);
    CHECK(r_before.mode == SoftStepMode::Discrete, "outside <think> returns Discrete");
    CHECK(r_before.token_id == 99, "outside <think> preserves sampled token");

    // 2. Enter <think>: spec decode suspended, returns Soft up to max_steps=2.
    eng.observe_token(kThinkStart);
    CHECK(eng.in_think_block(), "inside <think> after start token");
    CHECK(eng.should_bypass_spec_decode(), "spec decode suspended inside <think>");

    SoftStepResult r_in1 = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 8, out_emb.data());
    CHECK(r_in1.mode == SoftStepMode::Soft, "step 1 inside <think> is Soft");
    CHECK(eng.should_bypass_spec_decode(), "still bypassing spec decode after step 1 (< max_steps)");

    SoftStepResult r_in2 = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 8, out_emb.data());
    CHECK(r_in2.mode == SoftStepMode::Soft, "step 2 inside <think> is Soft");
    CHECK(!eng.should_bypass_spec_decode(), "spec decode resumes once max_steps reached");

    SoftStepResult r_cap = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 8, out_emb.data(), 123);
    CHECK(r_cap.mode == SoftStepMode::Discrete, "step 3 capped by max_steps -> Discrete");
    CHECK(r_cap.token_id == 123, "capped step preserves sampled token");

    // 3. Re-enter new <think> block and exit with </think>.
    eng.observe_token(kThinkStart);
    CHECK(eng.in_think_block() && eng.should_bypass_spec_decode(), "new <think> resets step counter");
    eng.observe_token(kThinkEnd);
    CHECK(!eng.in_think_block(), "exited <think> on </think>");
    CHECK(!eng.should_bypass_spec_decode(), "spec decode resumes immediately upon </think>");

    SoftStepResult r_after = eng.step_from_topk_probs(
        tids, probs, 4, emb_table.data(), EmbedDType::FP32, 8, out_emb.data(), 77);
    CHECK(r_after.mode == SoftStepMode::Discrete, "after </think> returns Discrete");
    CHECK(r_after.token_id == 77, "after </think> preserves sampled token");

    clear_soft_thinking_env();
    std::cout << "[PASS] (b) <think>/</think> transitions, max_steps cap & spec-decode mutual exclusion\n";
}

void test_c_cold_stop_and_embedding_accuracy() {
    SoftThinkingConfig cfg;
    cfg.enabled = true;
    cfg.top_k = 8;
    cfg.min_p = 0.05f;
    cfg.cold_stop_entropy = 0.15f;
    cfg.max_steps = 0;
    cfg.think_start_token_id = 1000;
    cfg.think_end_token_id = 1001;

    SoftThinkingEngine eng(cfg);
    eng.observe_token(1000);

    constexpr size_t kVocab = 64;
    constexpr size_t kEmbd = 512;

    std::mt19937 rng(20250521);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> emb_f32(kVocab * kEmbd);
    std::vector<uint16_t> emb_f16(kVocab * kEmbd);
    std::vector<uint16_t> emb_bf16(kVocab * kEmbd);
    for (size_t i = 0; i < kVocab * kEmbd; ++i) {
        const float v = dist(rng);
        emb_f32[i] = v;
        emb_f16[i] = detail::f32_to_fp16(v);
        emb_bf16[i] = detail::f32_to_bf16(v);
    }

    std::vector<float> out_f32(kEmbd, 0.0f);
    std::vector<float> out_f16(kEmbd, 0.0f);
    std::vector<float> out_bf16(kEmbd, 0.0f);

    // 1. Peaked distribution (low entropy < 0.15 nats): p = {0.975, 0.025} -> H ≈ 0.117 nats
    // Note: 0.025 < min_p * 0.975 = 0.04875, so also test a case where 2nd token passes min_p
    // with low entropy: set min_p=0.01 temporarily or use p={0.97, 0.03} with min_p=0.01 -> H ≈ 0.1347 nats.
    {
        SoftThinkingConfig low_minp = cfg;
        low_minp.min_p = 0.01f;
        SoftThinkingEngine eng_low(low_minp);
        eng_low.observe_token(1000);

        const int32_t tids[2] = {5, 12};
        const float probs[2] = {0.97f, 0.03f};  // H = -0.97*ln(0.97) - 0.03*ln(0.03) = 0.13474 nats < 0.15
        const SoftStepResult r = eng_low.step_from_topk_probs(
            tids, probs, 2, emb_f32.data(), EmbedDType::FP32, kEmbd, out_f32.data());
        CHECK(r.mode == SoftStepMode::Discrete, "peaked low-entropy distribution snaps to Discrete");
        CHECK(r.cold_stop_triggered, "cold_stop_triggered == true");
        CHECK(r.token_id == 5, "snaps to exact argmax token ID");
        CHECK(r.entropy < 0.15f && r.entropy > 0.10f, "computed entropy matches analytical ~0.1347 nats");
    }

    // 2. One-hot distribution (p_top1 >= 1 - eps):
    {
        const int32_t tids[2] = {19, 3};
        const float probs[2] = {0.9999995f, 0.0000005f};
        const SoftStepResult r = eng.step_from_topk_probs(
            tids, probs, 2, emb_f32.data(), EmbedDType::FP32, kEmbd, out_f32.data());
        CHECK(r.mode == SoftStepMode::Discrete, "one-hot distribution snaps to Discrete");
        CHECK(r.token_id == 19, "one-hot returns exact top1 token");
    }

    // 3. Uncertain distribution (high entropy) vs FP64 reference across FP32, FP16, BF16:
    const int32_t tids[8] = {3, 17, 29, 41, 7, 55, 11, 62};
    const float probs[8] = {0.24f, 0.19f, 0.15f, 0.13f, 0.10f, 0.08f, 0.06f, 0.05f};
    // min_p * p_max = 0.05 * 0.24 = 0.012 <= 0.05 -> all 8 kept, sum = 1.00.

    std::vector<double> ref_f64(kEmbd, 0.0);
    double p_sum64 = 0.0;
    for (int i = 0; i < 8; ++i) p_sum64 += static_cast<double>(probs[i]);
    for (int i = 0; i < 8; ++i) {
        const double w = static_cast<double>(probs[i]) / p_sum64;
        const size_t base = static_cast<size_t>(tids[i]) * kEmbd;
        for (size_t d = 0; d < kEmbd; ++d) {
            ref_f64[d] += w * static_cast<double>(emb_f32[base + d]);
        }
    }

    const SoftStepResult r32 = eng.step_from_topk_probs(
        tids, probs, 8, emb_f32.data(), EmbedDType::FP32, kEmbd, out_f32.data());
    const SoftStepResult r16 = eng.step_from_topk_probs(
        tids, probs, 8, emb_f16.data(), EmbedDType::FP16, kEmbd, out_f16.data());
    const SoftStepResult rbf = eng.step_from_topk_probs(
        tids, probs, 8, emb_bf16.data(), EmbedDType::BF16, kEmbd, out_bf16.data());

    CHECK(r32.mode == SoftStepMode::Soft && r32.active_k == 8, "FP32 high-entropy returns Soft (k=8)");
    CHECK(r16.mode == SoftStepMode::Soft && r16.active_k == 8, "FP16 high-entropy returns Soft (k=8)");
    CHECK(rbf.mode == SoftStepMode::Soft && rbf.active_k == 8, "BF16 high-entropy returns Soft (k=8)");
    CHECK(!r32.cold_stop_triggered && r32.entropy > 1.8f, "high entropy > 1.8 nats");

    double err_f32 = 0.0;
    double err_f16 = 0.0;
    double err_bf16 = 0.0;
    for (size_t d = 0; d < kEmbd; ++d) {
        err_f32 = std::max(err_f32, std::fabs(static_cast<double>(out_f32[d]) - ref_f64[d]));
        err_f16 = std::max(err_f16, std::fabs(static_cast<double>(out_f16[d]) - ref_f64[d]));
        err_bf16 = std::max(err_bf16, std::fabs(static_cast<double>(out_bf16[d]) - ref_f64[d]));
    }

    CHECK(err_f32 < 1e-6, "FP32 max_abs_err < 1e-6");
    CHECK(err_f16 < 2e-3, "FP16 max_abs_err < 2e-3");
    CHECK(err_bf16 < 2e-3, "BF16 max_abs_err < 2e-3");

    // 4. Also verify step_from_logits matches FP64 reference on the same top-8 logits.
    std::vector<float> logits(kVocab, -20.0f);
    for (int i = 0; i < 8; ++i) {
        logits[static_cast<size_t>(tids[i])] = std::log(probs[i]);
    }
    std::vector<float> out_logits(kEmbd, 0.0f);
    const SoftStepResult rl = eng.step_from_logits(
        logits.data(), kVocab, 1.0f, emb_f32.data(), EmbedDType::FP32, kEmbd, out_logits.data());
    double err_logits = 0.0;
    for (size_t d = 0; d < kEmbd; ++d) {
        err_logits = std::max(err_logits, std::fabs(static_cast<double>(out_logits[d]) - ref_f64[d]));
    }
    CHECK(rl.mode == SoftStepMode::Soft && rl.active_k == 8, "step_from_logits returns Soft (k=8)");
    CHECK(err_logits < 1e-6, "step_from_logits FP32 max_abs_err < 1e-6");

    std::cout << std::scientific << std::setprecision(3)
              << "[PASS] (c) Cold-stop guard & FP64 reference precision: "
              << "FP32 max_abs_err=" << err_f32
              << ", FP16 max_abs_err=" << err_f16
              << ", BF16 max_abs_err=" << err_bf16
              << ", logits->FP32 max_abs_err=" << err_logits
              << " (H=" << std::fixed << std::setprecision(4) << r32.entropy << " nats)\n";
}

void test_d_perf_benchmark() {
    constexpr size_t kSteps = 10000;
    constexpr size_t kEmbd = 2048;
    constexpr size_t kTopK = 8;
    constexpr size_t kVocab = 256;

    SoftThinkingConfig cfg;
    cfg.enabled = true;
    cfg.top_k = kTopK;
    cfg.min_p = 0.05f;
    cfg.cold_stop_entropy = 0.15f;
    cfg.max_steps = 0;
    cfg.think_start_token_id = 1000;
    cfg.think_end_token_id = 1001;

    SoftThinkingEngine eng(cfg);
    eng.observe_token(1000);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> emb_f32(kVocab * kEmbd);
    std::vector<uint16_t> emb_f16(kVocab * kEmbd);
    std::vector<uint16_t> emb_bf16(kVocab * kEmbd);
    for (size_t i = 0; i < kVocab * kEmbd; ++i) {
        const float v = dist(rng);
        emb_f32[i] = v;
        emb_f16[i] = detail::f32_to_fp16(v);
        emb_bf16[i] = detail::f32_to_bf16(v);
    }

    int32_t tids[kTopK] = {3, 19, 47, 83, 112, 149, 201, 244};
    const float probs[kTopK] = {0.22f, 0.18f, 0.15f, 0.13f, 0.11f, 0.09f, 0.07f, 0.05f};
    std::vector<float> out_emb(kEmbd, 0.0f);

    auto run_bench = [&](const void* table, EmbedDType dtype, const char* label) {
        // Warmup
        for (size_t i = 0; i < 200; ++i) {
            (void)eng.step_from_topk_probs(tids, probs, kTopK, table, dtype, kEmbd, out_emb.data());
        }

        volatile float sink = 0.0f;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t step = 0; step < kSteps; ++step) {
            tids[0] = static_cast<int32_t>(step % kVocab);
            const SoftStepResult r =
                eng.step_from_topk_probs(tids, probs, kTopK, table, dtype, kEmbd, out_emb.data());
            sink = sink + out_emb[step & (kEmbd - 1)] + static_cast<float>(r.active_k);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double total_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        const double us_per_step = total_us / static_cast<double>(kSteps);
        std::cout << std::fixed << std::setprecision(3)
                  << "[PERF] " << label << ": " << kSteps << " steps (n_embd=" << kEmbd
                  << ", top_k=" << kTopK << ") -> " << us_per_step << " us/step ("
                  << (total_us / 1000.0) << " ms total, sink=" << static_cast<float>(sink) << ")\n";
    };

    run_bench(emb_f32.data(), EmbedDType::FP32, "FP32");
    run_bench(emb_f16.data(), EmbedDType::FP16, "FP16");
    run_bench(emb_bf16.data(), EmbedDType::BF16, "BF16");
}

}  // namespace

int main() {
    test_a_default_off_passthrough();
    test_b_think_state_and_spec_decode_mutex();
    test_c_cold_stop_and_embedding_accuracy();
    test_d_perf_benchmark();

    if (g_failures == 0) {
        std::cout << "ALL PR #15 PACKAGE G2 SOFT THINKING TESTS PASSED (0 failures)\n";
        return 0;
    }
    std::cerr << "PR #15 PACKAGE G2 SOFT THINKING TESTS FAILED (" << g_failures << " failures)\n";
    return 1;
}
