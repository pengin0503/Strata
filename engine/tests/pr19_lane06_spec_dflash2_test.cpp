// =============================================================================
// Strata Engine - PR19 Lane 06 Verification Test
// Speculative Decoding, MTP Cum-Window & DFlash-2 Block Draft Engine
//
// Target Hardware: Stock-clocked AMD Radeon RX 7800 XT (gfx1101, 14848 MiB
//                  Safe HIP Cap) + Ryzen 7 9700X (Windows 11 + ROCm 10.2)
// Portability    : Clean C++17 (MSVC / Clang-CL / GCC), Win11 portable
// Invariants     : Lossless exact rejection sampling (Delta-KLD = 0.0),
//                  all new switches opt-in default OFF, Safe HIP Cap <= 14848 MiB
// =============================================================================

#include "strata/spec/dflash2_block_draft_planner.hpp"
#if defined(STRATA_LANE06_LINK_SPEC_CPP)
#include "strata/spec/controller.hpp"
#include "strata/spec/draft_policy.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_portable(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

void test_opt_in_default_off_gates() {
    using namespace strata::spec;

    set_env_portable(kDFlash2EnvVar, nullptr);
    set_env_portable(kSpecEwmaThrottleEnvVar, nullptr);

    check(!is_dflash2_env_enabled(), "STRATA_DFLASH2_BLOCK_DRAFT must default OFF when unset");
    check(!is_spec_ewma_throttle_enabled(), "STRATA_SPEC_EWMA_THROTTLE must default OFF when unset");

    for (const char* bad : {"0", "", "true", "yes", "10", "on"}) {
        set_env_portable(kDFlash2EnvVar, bad);
        set_env_portable(kSpecEwmaThrottleEnvVar, bad);
        check(!is_dflash2_env_enabled(), "DFlash-2 env gate must reject non-'1' values");
        check(!is_spec_ewma_throttle_enabled(), "EWMA throttle env gate must reject non-'1' values");
    }

    // AdaptiveDraftDepthController with env OFF keeps static n_max and Delta-KLD == 0.0
    AdaptiveDepthConfig cfg{};
    cfg.n_max = 7;
    AdaptiveDraftDepthController off_ctrl(cfg);
    check(!off_ctrl.enabled(), "AdaptiveDraftDepthController disabled by default");
    check(off_ctrl.recommended_depth() == 7, "Disabled controller preserves static n_max");
    off_ctrl.observe_step(7, 0);
    check(off_ctrl.recommended_depth() == 7, "Disabled controller does not mutate depth");
    check(off_ctrl.delta_kld() == 0.0, "Disabled controller Delta-KLD == 0.0");

    set_env_portable(kDFlash2EnvVar, nullptr);
    set_env_portable(kSpecEwmaThrottleEnvVar, nullptr);
    std::cout << "[PASS] Opt-in default-OFF gates verified (Delta-KLD = 0.0)\n";
}

void test_dflash2_block_planning_and_vram_fallback() {
    using namespace strata::spec;

    // 1. Primary DFlash-2 across all 4 RX 7800 XT profiles (<= 14848 MiB Safe HIP Cap)
    const TargetModelFamily families[] = {
        TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M,
        TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S,
        TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18,
        TargetModelFamily::Qwen4_35B_A3B_MoE_Silver_PR18,
    };
    for (TargetModelFamily fam : families) {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(fam);
        const DFlash2Plan p = plan_dflash2_spec_decode(req, "1");
        check(p.active && p.vram_fit, "Profile fits DFlash-2 inside 14848 MiB cap");
        check(p.mode == SpecDraftMode::DFlash2ParallelBlock, "Selects DFlash-2 parallel block");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "Peak VRAM <= 14848 MiB");
        check(p.draft_forward_passes_per_step == 1 && p.draft_n_max == 7, "Single-pass n_max=7 block");
        check(p.projected_speedup > p.sequential_eagle3_speedup, "DFlash-2 beats sequential EAGLE-3");
        check(p.delta_kld == 0.0, "DFlash-2 plan Delta-KLD == 0.0");
    }

    // 2. Approaching 14848 MiB cap: Q8_0 DFlash-2 pack too big -> automatic EAGLE-3 fallback
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
        req.target.base_weights_mib = 12300.0;
        req.target.kv_and_runtime_mib = 1700.0; // Base = 14000 MiB (848 MiB headroom)
        req.dflash2_drafter_mib = 1024.0;       // 14000 + 1072 = 15072 > 14848
        req.dflash2_scratch_mib = 48.0;
        req.eagle3_drafter_mib = 780.0;         // 14000 + 820 = 14820 <= 14848
        req.eagle3_scratch_mib = 40.0;
        const DFlash2Plan p = plan_dflash2_spec_decode(req, "1");
        check(p.active && p.vram_fit, "EAGLE-3 fallback activates when DFlash-2 exceeds 14848 MiB");
        check(p.mode == SpecDraftMode::Eagle3SequentialFallback, "Mode is Eagle3SequentialFallback");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "EAGLE-3 fallback stays <= 14848 MiB");
        check(p.delta_kld == 0.0, "EAGLE-3 fallback Delta-KLD == 0.0");
    }

    // 3. Tight VRAM near 14848 MiB: neither DFlash-2 nor EAGLE-3 fits -> vanilla lossless fallback
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
        req.target.base_weights_mib = 12600.0;
        req.target.kv_and_runtime_mib = 1700.0; // Base = 14300 MiB (548 MiB headroom)
        const DFlash2Plan p = plan_dflash2_spec_decode(req, "1");
        check(!p.active && !p.vram_fit, "Vanilla fallback when neither drafter fits 14848 MiB");
        check(p.mode == SpecDraftMode::Disabled, "Mode is Disabled (vanilla decode)");
        check(p.draft_n_max == 0 && p.projected_speedup == 1.0, "Vanilla decode speedup=1.0, n_max=0");
        check(p.peak_vram_mib == 14300.0 && p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "Peak VRAM unchanged");
        check(p.delta_kld == 0.0, "Vanilla fallback Delta-KLD == 0.0");
    }

    // 4. NaN / negative cap sanitization falls back to kRx7800XtSafeHipCapMiB
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S);
        req.safe_hip_cap_mib = std::numeric_limits<double>::quiet_NaN();
        const DFlash2Plan p = plan_dflash2_spec_decode(req, "1");
        check(p.safe_hip_cap_mib == kRx7800XtSafeHipCapMiB, "NaN cap sanitizes to 14848 MiB");
        check(p.active && p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "Sanitized cap succeeds safely");
    }

    std::cout << "[PASS] DFlash-2 block planning & 14848 MiB VRAM fallback cascade verified\n";
}

void test_ewma_adaptive_depth_throttling() {
    using namespace strata::spec;

    AdaptiveDepthConfig cfg{};
    cfg.n_max = 7;
    cfg.initial_alpha = 0.80;
    cfg.ema_up = 0.15;
    cfg.ema_down = 0.35;
    cfg.min_speedup_gain = 1.05;
    cfg.widen_cooldown_steps = 3;
    cfg.parallel_block_draft = true;

    AdaptiveDraftDepthController ctrl(cfg, "1");
    check(ctrl.enabled(), "AdaptiveDraftDepthController enabled with override '1'");
    const int k_init = ctrl.recommended_depth();
    check(k_init >= 4 && k_init <= 7, "High initial alpha starts with wide parallel block");

    // Simulate a hard prompt (0 accepted tokens per step): must rapidly throttle to k=0 (vanilla)
    int steps_to_throttle = 0;
    for (int i = 1; i <= 20; ++i) {
        const int k = ctrl.recommended_depth();
        ctrl.observe_step(k, 0);
        if (ctrl.recommended_depth() == 0) {
            steps_to_throttle = i;
            break;
        }
    }
    check(steps_to_throttle > 0 && steps_to_throttle <= 8,
          "Hard prompt throttles to vanilla (k=0) within <= 8 steps to stop thrashing");
    check(ctrl.delta_kld() == 0.0, "Throttled controller keeps Delta-KLD == 0.0");

    // Vanilla cooldown probe brings back k=1, then sustained high acceptance recovers depth smoothly
    for (int i = 0; i < 6; ++i) {
        ctrl.observe_step(0, 0);
    }
    check(ctrl.recommended_depth() >= 1, "Vanilla probe re-enables k=1 after cooldown");

    // Hysteresis check: 1 good step should not jump immediately from k=1 to k=7
    const int k_before_recover = ctrl.recommended_depth();
    ctrl.observe_step(k_before_recover, k_before_recover);
    check(ctrl.recommended_depth() <= k_before_recover + 1, "Hysteresis prevents sudden depth spikes");

    for (int i = 0; i < 40; ++i) {
        const int k = ctrl.recommended_depth();
        ctrl.observe_step(k, k);
    }
    check(ctrl.recommended_depth() >= 5, "Sustained high acceptance recovers wide block depth");

    // EOS mid-block must NOT falsely penalize EWMA acceptance rate
    const double alpha_before_eos = ctrl.ewma_alpha();
    ctrl.observe_step(7, 2, /*eos_hit=*/true, /*eos_pos=*/1); // 2 of 2 prefix tokens before EOS accepted => 100%
    check(ctrl.ewma_alpha() >= alpha_before_eos - 1e-12,
          "EOS mid-block with full prefix match does not depress EWMA alpha");

    std::cout << "[PASS] EWMA adaptive depth throttling verified (throttled in "
              << steps_to_throttle << " steps, hysteresis + EOS-safe, Delta-KLD = 0.0)\n";
}

void test_lossless_exact_rejection_sampling_invariants() {
    using namespace strata::spec;

    // 1. Peaked / skewed / identical / disjoint / unnormalized distributions => exact Delta-KLD == 0.0
    struct DistPair {
        const char* label;
        std::vector<double> p;
        std::vector<double> q;
    };
    const DistPair cases[] = {
        {"identical", {0.5, 0.3, 0.15, 0.05}, {0.5, 0.3, 0.15, 0.05}},
        {"disjoint",  {0.7, 0.3, 0.0, 0.0},   {0.0, 0.0, 0.6, 0.4}},
        {"skewed",    {0.91, 0.05, 0.03, 0.01}, {0.10, 0.40, 0.30, 0.20}},
        {"unnormalized", {10.0, 5.0, 3.0, 2.0}, {1.0, 2.0, 3.0, 4.0}},
    };
    for (const auto& c : cases) {
        double kld = -1.0, max_diff = -1.0;
        verify_exact_rejection_marginal(c.p, c.q, kld, max_diff);
        check(kld == 0.0, c.label);
        check(max_diff < 1e-14, "Exact rejection marginal matches target distribution to <1e-14");
    }

    // 2. Monte Carlo DFlash-2 block simulation (n_max=7)
    const RejectionSamplingResult sim7 = run_exact_rejection_sampling_sim(7, 5000, 0.80, 0.16, 1.12, 20261206ULL);
    check(sim7.exact_analytical_delta_kld == 0.0, "Monte Carlo n_max=7 analytical Delta-KLD == 0.0");
    check(sim7.max_marginal_abs_diff < 1e-14, "Monte Carlo n_max=7 max|p_out - p| < 1e-14");
    check(sim7.empirical_tv_distance < 0.02, "Monte Carlo empirical TV distance < 0.02");
    check(sim7.mean_accepted_tokens_per_step >= 4.2 && sim7.mean_accepted_tokens_per_step <= 4.8,
          "Monte Carlo mean accepted tokens/step in [4.2, 4.8]");

    // 3. Edge case: n_max == 0 (vanilla decode) and num_steps == 0
    const RejectionSamplingResult sim0 = run_exact_rejection_sampling_sim(0, 2000, 0.80, 0.16, 1.12, 42ULL);
    check(sim0.exact_analytical_delta_kld == 0.0, "Vanilla n_max=0 analytical Delta-KLD == 0.0");
    check(sim0.mean_accepted_tokens_per_step == 1.0, "Vanilla n_max=0 emits exactly 1.0 tok/step");
    check(sim0.simulated_speedup == 1.0, "Vanilla n_max=0 speedup == 1.0");

    const RejectionSamplingResult sim_empty = run_exact_rejection_sampling_sim(7, 0, 0.80);
    check(sim_empty.exact_analytical_delta_kld == 0.0 && sim_empty.simulated_speedup == 1.0,
          "Zero-step simulation exits cleanly without NaN/div0");

    std::cout << "[PASS] Lossless exact rejection sampling invariants verified (Delta-KLD = 0.0, TV = "
              << std::fixed << std::setprecision(4) << sim7.empirical_tv_distance << ")\n";
}

void test_mtp_cum_window_edge_cases() {
    using namespace strata::spec;

    // 1. Zero draft tokens: max_drafts == 0 or max_t == 1
    {
        const auto p0 = plan_mtp_cum_window(/*max_t=*/8, /*max_drafts=*/0, /*pos=*/100, /*acc=*/0,
                                            /*max_cells=*/4096, {10, 20, 30}, 2);
        check(p0.max_steps == 0 && p0.emitted_drafts == 0 && !p0.eos_truncated,
              "MTP cum-window zero max_drafts yields 0 steps");
        const auto p1 = plan_mtp_cum_window(/*max_t=*/1, /*max_drafts=*/7, /*pos=*/100, /*acc=*/0,
                                            /*max_cells=*/4096, {10, 20, 30}, 2);
        check(p1.max_steps == 0 && p1.emitted_drafts == 0, "MTP cum-window max_t=1 yields 0 steps");
    }

    // 2. Context limit boundary clamping: pos + accepted >= max_cells -> 0 (never negative!)
    {
        const auto at_cap = plan_mtp_cum_window(8, 7, 4096, 0, 4096, {10, 20, 30}, 2);
        check(at_cap.max_steps == 0 && at_cap.emitted_drafts == 0,
              "MTP cum-window at max_cells clamps max_steps to 0");
        const auto past_cap = plan_mtp_cum_window(8, 7, 4100, 2, 4096, {10, 20, 30}, 2);
        check(past_cap.max_steps == 0 && past_cap.emitted_drafts == 0,
              "MTP cum-window past max_cells never produces negative max_steps");
        const auto near_cap = plan_mtp_cum_window(8, 7, 4092, 1, 4096, {10, 20, 30, 40, 50}, 2);
        check(near_cap.max_steps == 3 && near_cap.emitted_drafts == 3 && !near_cap.eos_truncated,
              "MTP cum-window near max_cells clamps cleanly to remaining 3 cells");
    }

    // 3. Max draft tokens (full 7-token block without EOS)
    {
        const auto full = plan_mtp_cum_window(8, 7, 512, 0, 8192, {11, 12, 13, 14, 15, 16, 17}, 151645);
        check(full.max_steps == 7 && full.emitted_drafts == 7 && !full.eos_truncated && full.eos_index == -1,
              "MTP cum-window full 7-token block emits all 7 drafts");
    }

    // 4. EOS mid-block truncation (halts immediately at EOS, no post-EOS drafts emitted)
    {
        constexpr int32_t kQwenEos = 151645;
        const auto mid = plan_mtp_cum_window(8, 7, 512, 1, 8192,
                                             {42, 99, kQwenEos, 100, 101, 102, 103}, kQwenEos);
        check(mid.max_steps == 7, "Full budget available before EOS");
        check(mid.eos_truncated && mid.eos_index == 2 && mid.emitted_drafts == 3,
              "EOS at index 2 truncates block to 3 drafts (indices 0..2)");
    }

    std::cout << "[PASS] MTP cum-window edge cases verified (zero/max drafts, max_cells clamp, EOS mid-block)\n";
}

#if defined(STRATA_LANE06_LINK_SPEC_CPP)
void test_linked_controller_and_draft_policy() {
    using namespace strata::spec;

    // 1. Controller asymmetric fast-throttle (opt-in) vs default symmetric EWMA
    set_env_portable("STRATA_SPEC_EWMA_FAST_THROTTLE", nullptr);
    Controller c_default;
    int default_rounds = 0;
    Choice ch = c_default.choose(0, 0, true);
    for (int i = 1; i <= 100; ++i) {
        c_default.observe(ch, 0, 0);
        ch = c_default.choose(0, 0, true);
        if (ch.source == Source::None) { default_rounds = i; break; }
    }

    set_env_portable("STRATA_SPEC_EWMA_FAST_THROTTLE", "1");
    Controller c_fast;
    int fast_rounds = 0;
    Choice ch_f = c_fast.choose(0, 0, true);
    for (int i = 1; i <= 100; ++i) {
        c_fast.observe(ch_f, 0, 0);
        ch_f = c_fast.choose(0, 0, true);
        if (ch_f.source == Source::None) { fast_rounds = i; break; }
    }
    set_env_portable("STRATA_SPEC_EWMA_FAST_THROTTLE", nullptr);

    check(default_rounds > 0 && fast_rounds > 0 && fast_rounds < default_rounds,
          "Opt-in STRATA_SPEC_EWMA_FAST_THROTTLE=1 throttles hard prompts faster than default");

    // 2. Controller & DraftPolicy NaN / out-of-range resilience
    CostModel bad_cost{};
    bad_cost.distinct_ratio.fill(0.0);
    bad_cost.hit_rate = 2.0;
    check(std::isfinite(bad_cost.step_ms(-5, true)) && bad_cost.step_ms(-5, true) > 0.0,
          "CostModel::step_ms guards negative k and zero distinct_ratio");

    DraftPolicy dp(8);
    DraftPolicy::ChainState st{};
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    (void) dp.keep_draft(st, 0, nan_f, 8);
    check(std::isfinite(st.e) && std::isfinite(st.q), "DraftPolicy::keep_draft guards NaN probability");
    dp.observe(false, 4, 99, 0, std::numeric_limits<double>::infinity());
    check(std::isfinite(dp.cost_ms(4)), "DraftPolicy::observe ignores infinite round_ms");

    std::cout << "[PASS] Linked Controller & DraftPolicy hardening verified (default="
              << default_rounds << " rounds vs fast_throttle=" << fast_rounds << " rounds)\n";
}
#endif

} // namespace

int main() {
    std::cout << "=== Strata PR19 Lane 06: Speculative Decoding, MTP & DFlash-2 Verification ===\n";
    test_opt_in_default_off_gates();
    test_dflash2_block_planning_and_vram_fallback();
    test_ewma_adaptive_depth_throttling();
    test_lossless_exact_rejection_sampling_invariants();
    test_mtp_cum_window_edge_cases();
#if defined(STRATA_LANE06_LINK_SPEC_CPP)
    test_linked_controller_and_draft_policy();
#endif

    if (g_failures == 0) {
        std::cout << "=== ALL PR19 LANE 06 TESTS PASSED (0 failures, 0 warnings, Delta-KLD = 0.0) ===\n";
        return 0;
    }
    std::cerr << "=== PR19 LANE 06 TESTS FAILED (" << g_failures << " failures) ===\n";
    return 1;
}
