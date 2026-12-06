// engine/tests/pr19_w3_planners_dedup_test.cpp
//
// PR #19 Wave 3 Lane W3-07: Single-TU ODR, default-OFF (Delta-KLD=0), env-parsing,
// and edge-case verification for all 5 deduplicated PR #14/#15/#16 core planners
// sharing strata_opt_common.hpp (Win11 MSVC/Clang-CL + Linux GCC C++17 portable).

#include "strata/core/strata_opt_common.hpp"
#include "strata/core/soft_thinking.hpp"
#include "strata/core/rx7800xt_waste_cut.hpp"
#include "strata/core/ja_soft_guard.hpp"
#include "strata/core/gdn_thought_surgery.hpp"
#include "strata/core/bottleneck_budget_v2.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check_cond(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(x) check_cond((x), #x, __LINE__)

void set_env_var(const char* name, const char* value) {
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

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

void clear_all_test_envs() {
    const char* vars[] = {
        "STRATA_SOFT_THINKING",
        "STRATA_SOFT_THINKING_TOPK",
        "STRATA_SOFT_THINKING_MIN_P",
        "STRATA_SOFT_THINKING_COLD_STOP_ENTROPY",
        "STRATA_SOFT_THINKING_MAX_STEPS",
        "STRATA_RX7800XT_WASTE_CUT",
        "GPU_MAX_HW_QUEUES",
        "STRATA_JA_SOFT_GUARD",
        "STRATA_JA_SOFT_PENALTY",
        "STRATA_BOTTLENECK_TELEMETRY",
    };
    for (const char* v : vars) unset_env_var(v);
    for (const auto& sw : strata::core::kRx7800XtWasteCutSwitches) unset_env_var(sw.name);
}

void test_single_tu_invariants_and_default_off() {
    using namespace strata::core;
    clear_all_test_envs();

    static_assert(opt::kRx7800XtSafeHipCapMiB == 14848.0, "Safe HIP Cap must be 14848 MiB");
    static_assert(kRdna3MallBytes == (64ULL << 20), "RDNA3 MALL must be 64 MiB");
    static_assert(kQwen4GdnSnapshotBytes <= kRdna3MallBytes, "GDN snapshot fits in MALL");

    // 1. SoftThinking default OFF -> Discrete passthrough, Delta-KLD = 0
    SoftThinkingEngine st;
    st.set_think_tokens(100, 101);
    st.observe_token(100);
    CHECK(!st.enabled());
    CHECK(!st.should_bypass_spec_decode());
    float emb[16] = {};
    float out_emb[4] = {-7.0f, -7.0f, -7.0f, -7.0f};
    const int32_t tids[2] = {0, 1};
    const float probs[2] = {0.5f, 0.5f};
    const auto st_res = st.step_from_topk_probs(tids, probs, 2, emb, EmbedDType::FP32, 4, out_emb, 13);
    CHECK(st_res.mode == SoftStepMode::Discrete && st_res.token_id == 13);
    CHECK(out_emb[0] == -7.0f);

    // 2. WasteCut default OFF -> empty env vector
    CHECK(!rx7800xt_waste_cut_enabled());
    CHECK(rx7800xt_waste_cut_env("gfx1101").empty());
    CHECK(gpu_max_hw_queues_warning().empty());

    // 3. JaSoftGuard default OFF -> 0 writes, Delta-KLD = 0
    auto ja = JaSoftGuard::from_env();
    CHECK(!ja.config().enabled);
    CHECK(std::fabs(ja.config().penalty - kDefaultJaSoftPenalty) < 1e-6f);
    ja.set_targets({0, 1});
    float logits[3] = {1.0f, 2.0f, 3.0f};
    CHECK(!ja.apply(logits, 3));
    CHECK(logits[0] == 1.0f && logits[1] == 2.0f && logits[2] == 3.0f);
    CHECK(ja.make_dense_bias(3).empty());

    // 4. BottleneckBudgetV2 default OFF -> disabled, Delta-KLD = 0.0
    const auto bt = BottleneckTelemetryConfig::from_env();
    CHECK(!bottleneck_telemetry_enabled());
    CHECK(!bt.enabled && bt.delta_kld == 0.0);

    std::printf("[PASS] test_single_tu_invariants_and_default_off\n");
}

void test_soft_thinking_env_and_edges() {
    using namespace strata::core;
    clear_all_test_envs();

    // Malformed / out-of-range env values fall back or clamp safely
    set_env_var("STRATA_SOFT_THINKING", "true");  // strict opt-in: only "1" enables
    CHECK(!load_soft_thinking_config_from_env().enabled);

    set_env_var("STRATA_SOFT_THINKING", "1");
    set_env_var("STRATA_SOFT_THINKING_TOPK", "9999");
    set_env_var("STRATA_SOFT_THINKING_MIN_P", "nan");
    set_env_var("STRATA_SOFT_THINKING_COLD_STOP_ENTROPY", "-5.0");
    set_env_var("STRATA_SOFT_THINKING_MAX_STEPS", "abc");

    const auto cfg = load_soft_thinking_config_from_env();
    CHECK(cfg.enabled);
    CHECK(cfg.top_k == 256);
    CHECK(std::fabs(cfg.min_p - 0.05f) < 1e-6f);
    CHECK(std::fabs(cfg.cold_stop_entropy - 0.0f) < 1e-6f);
    CHECK(cfg.max_steps == 0);

    // Null / empty inputs inside <think> gracefully return Discrete
    SoftThinkingEngine eng(cfg);
    eng.set_think_tokens(10, 11);
    eng.observe_token(10);
    const auto r_null = eng.step_from_topk_probs(nullptr, nullptr, 0, nullptr, EmbedDType::FP32, 0, nullptr, 5);
    CHECK(r_null.mode == SoftStepMode::Discrete && r_null.token_id == 5);
    const auto r_null_l = eng.step_from_logits(nullptr, 0, 1.0f, nullptr, EmbedDType::FP32, 0, nullptr, 6);
    CHECK(r_null_l.mode == SoftStepMode::Discrete && r_null_l.token_id == 6);

    clear_all_test_envs();
    std::printf("[PASS] test_soft_thinking_env_and_edges\n");
}

void test_waste_cut_edges() {
    using namespace strata::core;
    clear_all_test_envs();

    CHECK(waste_cut_env_truthy("1"));
    CHECK(waste_cut_env_truthy("TRUE"));
    CHECK(waste_cut_env_truthy("yes"));
    CHECK(!waste_cut_env_truthy("0"));
    CHECK(!waste_cut_env_truthy(nullptr));

    set_env_var("STRATA_RX7800XT_WASTE_CUT", "1");
    set_env_var("STRATA_TOPK_BATCH", "2");
    const auto sws = rx7800xt_waste_cut_env("GFX1101:xnack-");
    CHECK(sws.size() == 8);
    for (const auto& kv : sws) {
        CHECK(kv.first != "GPU_MAX_HW_QUEUES");
        CHECK(kv.first != "STRATA_TOPK_BATCH");
    }
    CHECK(rx7800xt_waste_cut_env("gfx1030").empty());

    set_env_var("GPU_MAX_HW_QUEUES", "4");
    CHECK(gpu_max_hw_queues_warning().find("GPU_MAX_HW_QUEUES=4") != std::string::npos);

    clear_all_test_envs();
    std::printf("[PASS] test_waste_cut_edges\n");
}

void test_ja_soft_guard_env_and_edges() {
    using namespace strata::core;
    clear_all_test_envs();

    set_env_var("STRATA_JA_SOFT_GUARD", "1");
    set_env_var("STRATA_JA_SOFT_PENALTY", "-60.0");  // clamps to kMinAllowedSoftPenalty (-50)
    auto guard = JaSoftGuard::from_env();
    CHECK(guard.config().enabled);
    CHECK(std::fabs(guard.config().penalty - kMinAllowedSoftPenalty) < 1e-6f);

    set_env_var("STRATA_JA_SOFT_PENALTY", "-100.0");  // hard-ban rejected -> default -3.5
    CHECK(std::fabs(ja_soft_guard_penalty() - kDefaultJaSoftPenalty) < 1e-6f);
    set_env_var("STRATA_JA_SOFT_PENALTY", "inf");
    CHECK(std::fabs(ja_soft_guard_penalty() - kDefaultJaSoftPenalty) < 1e-6f);

    // Dense bias & code fence exemption + reset
    guard.set_targets({1, 3});
    const auto dense_on = guard.make_dense_bias(5);
    CHECK(dense_on.size() == 5 && std::fabs(dense_on[1] - kMinAllowedSoftPenalty) < 1e-6f && dense_on[0] == 0.0f);

    guard.on_token_text("```cpp\nint x = 0;\n");
    CHECK(guard.in_fenced_code());
    CHECK(guard.make_dense_bias(5).empty());
    guard.reset();
    CHECK(!guard.in_code_context());

    clear_all_test_envs();
    std::printf("[PASS] test_ja_soft_guard_env_and_edges\n");
}

void test_gdn_thought_surgery_edges() {
    using namespace strata::core;

    // Ring buffer wraparound & zero-byte safety
    GdnSnapshotRing ring(2);
    const uint32_t s0[4] = {1, 2, 3, 4};
    const uint32_t s1[4] = {5, 6, 7, 8};
    const uint32_t s2[4] = {9, 10, 11, 12};
    ring.save(10, s0, sizeof(s0));
    ring.save(20, s1, sizeof(s1));
    ring.save(30, s2, sizeof(s2));  // evicts token_pos 10

    uint32_t out[4] = {};
    CHECK(!ring.restore(10, out, sizeof(out)));
    CHECK(ring.restore(20, out, sizeof(out)) && std::memcmp(out, s1, sizeof(s1)) == 0);
    CHECK(ring.restore(30, out, sizeof(out)) && std::memcmp(out, s2, sizeof(s2)) == 0);

    // Exact beta-independent TF-Rewind roundtrip (even with beta_t = 0.99)
    float S_orig[4] = {1.5f, -0.5f, 2.0f, 0.25f};
    const float k[2] = {0.6f, -0.8f};
    const float c_t[2] = {0.4f, -0.3f};
    const float alpha_t = 0.85f;
    float S_next[4];
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            S_next[i * 2 + j] = alpha_t * S_orig[i * 2 + j] + c_t[i] * k[j];
        }
    }
    gdn_tf_rewind_head_f32(S_next, k, c_t, 2, 2, alpha_t);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(std::isfinite(S_next[i]) && std::fabs(S_next[i] - S_orig[i]) < 1e-5f);
    }

    std::printf("[PASS] test_gdn_thought_surgery_edges\n");
}

void test_bottleneck_budget_v2_edges() {
    using namespace strata::core;
    clear_all_test_envs();

    set_env_var("STRATA_BOTTLENECK_TELEMETRY", "1");
    CHECK(bottleneck_telemetry_enabled());
    set_env_var("STRATA_BOTTLENECK_TELEMETRY", "0");
    CHECK(!bottleneck_telemetry_enabled());

    // Non-finite / negative input clamping
    StageBudgetV2Input bad;
    bad.gddr6_peak_gbps = std::numeric_limits<double>::quiet_NaN();
    bad.gddr6_efficiency = -2.0;
    bad.active_bytes_per_token_gb = -5.0;
    bad.wddm_mailbox_sync_ms = -1.0;
    bad.launch_overhead_ms = std::numeric_limits<double>::infinity();
    const auto r = evaluate_stage_budget_v2(bad);
    CHECK(std::isfinite(r.total_ms) && r.total_ms == 0.0);
    CHECK(std::fabs(r.component_sum_ms() - r.total_ms) < 1e-9);
    CHECK(r.delta_kld == 0.0);

    const auto ladder = evaluate_cumulative_attack_ladder();
    CHECK(ladder.japanese.size() == 7 && ladder.code.size() == 7);
    CHECK(ladder.japanese.back().total_ms < ladder.japanese.front().total_ms);
    CHECK(ladder.code.back().total_ms < ladder.code.front().total_ms);

    clear_all_test_envs();
    std::printf("[PASS] test_bottleneck_budget_v2_edges\n");
}

}  // namespace

int main() {
    test_single_tu_invariants_and_default_off();
    test_soft_thinking_env_and_edges();
    test_waste_cut_edges();
    test_ja_soft_guard_env_and_edges();
    test_gdn_thought_surgery_edges();
    test_bottleneck_budget_v2_edges();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W3-07 PLANNERS DEDUP TESTS PASSED (0 failures).\n");
    return 0;
}
