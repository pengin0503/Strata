// engine/tests/pr19_lane04_moe_dense_test.cpp
//
// PR #19 Lane 04 Verification Suite:
//   1. ReMoE Trust-KL Router bounds, Fixed-Baseline KLD tiers, and numerical edge-cases
//   2. Qwen4-27B Dense Planner VRAM budgets (14848 MiB RX 7800 XT Safe HIP Cap) & 100%-VRAM fast-path guards
//   3. Pr18RuntimeHooks & layer.cpp live-wiring invariants (default OFF, zero_kld, gold, silver, MALL pin, EWMA hotset)
//
// Windows 11 (MSVC / Clang-CL) + Linux (GCC / Clang) portable C++17 test, 0 GPU required.

#include "strata/core/pr18_runtime_hooks.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"
#include "strata/core/remoe_trustkl_router.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
#endif
}

void clear_all_pr18_env() {
    set_env_var(kEnvPr18Pack, nullptr);
    set_env_var(kEnvRdna3MallPin, nullptr);
    set_env_var(kEnvOnlineHotsetTracker, nullptr);
    set_env_var(kEnvElasticVramRebalance, nullptr);
    set_env_var(kEnvColdDynamicTopK, nullptr);
    set_env_var(kEnvMixedColdQuant, nullptr);
    set_env_var(kEnvQwen427BDensePlanner, nullptr);
    set_env_var(kEnvDFlash2BlockDraft, nullptr);
    set_env_var(kEnvFusedGdnGfx1101, nullptr);
    set_env_var(kEnvRemoeTrustKlRouter, nullptr);
}

void test_remoe_trustkl_bounds_and_edge_cases() {
    clear_all_pr18_env();

    // 1. Default OFF invariant (Delta-KLD = 0.0, bit-identical logits, 0 MiB VRAM)
    CHECK(!is_remoe_trustkl_enabled_from_env());
    CHECK(RemoeTrustKlRouter::extra_vram_mib() == 0.0);
    {
        RemoeTrustKlRouter router(RemoeTrustKlConfig::from_env());
        CHECK(!router.is_enabled());
        std::vector<float> logits(128, 0.0f);
        std::vector<uint8_t> hot(128, 1u);
        for (std::size_t i = 0; i < 128; ++i) {
            logits[i] = 1.5f - 0.02f * static_cast<float>(i);
        }
        const std::vector<float> orig = logits;
        const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), hot.data(), 8u);
        CHECK(res.observed_tier == TrustKlTier::Disabled);
        CHECK(res.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(res.applied_alpha == 0.0f);
        CHECK(!res.topk_changed);
        CHECK(logits == orig);
    }

    // 2. Fixed-Baseline KLD tier classification including NaN / +/-Inf
    CHECK(classify_kld_tier(0.0) == TrustKlTier::GoldAutoAccept);
    CHECK(classify_kld_tier(0.001) == TrustKlTier::GoldAutoAccept);
    CHECK(classify_kld_tier(0.0010001) == TrustKlTier::SilverAcceptable);
    CHECK(classify_kld_tier(0.005) == TrustKlTier::SilverAcceptable);
    CHECK(classify_kld_tier(0.0050001) == TrustKlTier::Reject);
    CHECK(classify_kld_tier(std::numeric_limits<double>::quiet_NaN()) == TrustKlTier::Reject);
    CHECK(classify_kld_tier(std::numeric_limits<double>::infinity()) == TrustKlTier::Reject);
    CHECK(classify_kld_tier(-std::numeric_limits<double>::infinity()) == TrustKlTier::Reject);

    // 3. Extreme raw alpha damping strictly respects Gold (<= 0.001) & Silver (<= 0.005)
    std::vector<float> base(128, 0.0f);
    std::vector<uint8_t> half_hot(128, 0u);
    for (std::size_t e = 0; e < 128; ++e) {
        base[e] = -0.015f * static_cast<float>(e);
        half_hot[e] = (e % 2 == 0) ? 1u : 0u;
    }

    {
        RemoeTrustKlConfig cfg = RemoeTrustKlConfig::gold_preset(true);
        cfg.raw_alpha_reuse = 50.0f;
        cfg.max_bisect_iters = 0;  // Edge case: clamped safely to >= 1
        RemoeTrustKlRouter router(cfg);
        std::vector<float> logits = base;
        const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), half_hot.data(), 8u);
        CHECK(res.damped);
        CHECK(std::isfinite(res.delta_kld_vs_fixed_baseline));
        CHECK(res.delta_kld_vs_fixed_baseline <= kRemoeGoldKldCap);
        CHECK(res.observed_tier == TrustKlTier::GoldAutoAccept);
    }

    {
        RemoeTrustKlConfig cfg = RemoeTrustKlConfig::silver_preset(true);
        cfg.raw_alpha_reuse = 100.0f;
        RemoeTrustKlRouter router(cfg);
        std::vector<float> logits = base;
        const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), half_hot.data(), 8u);
        CHECK(res.damped);
        CHECK(std::isfinite(res.delta_kld_vs_fixed_baseline));
        CHECK(res.delta_kld_vs_fixed_baseline <= kRemoeSilverKldCap);
        CHECK(res.observed_tier != TrustKlTier::Reject);
    }

    // 4. Non-finite logits (NaN / +Inf) trigger clean backoff without mutating logits
    {
        RemoeTrustKlRouter router(RemoeTrustKlConfig::gold_preset(true));
        std::vector<float> nan_logits = base;
        nan_logits[7] = std::numeric_limits<float>::quiet_NaN();
        const RouterStepResult res =
            router.apply_in_place(nan_logits.data(), nan_logits.size(), half_hot.data(), 8u);
        CHECK(res.rejected_and_backed_off);
        CHECK(res.applied_alpha == 0.0f);
        CHECK(res.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(std::isnan(nan_logits[7]));
        CHECK(nan_logits[0] == base[0]);

        std::vector<float> inf_logits = base;
        inf_logits[3] = std::numeric_limits<float>::infinity();
        const RouterStepResult res_inf =
            router.apply_in_place(inf_logits.data(), inf_logits.size(), half_hot.data(), 8u);
        CHECK(res_inf.rejected_and_backed_off);
        CHECK(res_inf.applied_alpha == 0.0f);
        CHECK(res_inf.delta_kld_vs_fixed_baseline == 0.0);
    }

    // 5. Degenerate inputs & config guards
    {
        RemoeTrustKlConfig bad_cfg = RemoeTrustKlConfig::gold_preset(true);
        bad_cfg.kld_cap = std::numeric_limits<double>::quiet_NaN();
        CHECK(bad_cfg.effective_kld_cap() == 0.0);

        std::vector<uint16_t> topk;
        select_topk_experts(base.data(), base.size(), 0u, topk);
        CHECK(topk.empty());
        select_topk_experts(nullptr, 128u, 8u, topk);
        CHECK(topk.empty());

        strata::core::detail::LayerVramLruCache zero_cache(128u, 0u);
        CHECK(!zero_cache.access(0u));
        CHECK(!zero_cache.access(999u));

        Qwen4SimParams zero_tok_params{};
        zero_tok_params.num_tokens = 0u;
        const Qwen4SimMetrics m = run_qwen4_remoe_simulation_mode(
            zero_tok_params, RemoeTrustKlConfig::gold_preset(true), "ZeroTokens", nullptr);
        CHECK(std::isfinite(m.projected_tpot_ms));
        CHECK(std::isfinite(m.projected_decode_tok_s));
    }
}

void test_qwen4_27b_dense_vram_budgets_and_guards() {
    clear_all_pr18_env();

    // 1. Default OFF invariant
    CHECK(!qwen4_27b_dense_planner_enabled());
    {
        Qwen427BDensePlanner planner(Qwen427BDenseConfig::from_env());
        const Qwen427BDensePlan p = planner.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
        CHECK(!p.enabled);
        CHECK(p.valid);
        CHECK(p.delta_kld == 0.0);
        CHECK(p.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    }

    // 2. Active planner modes under 14848 MiB RX 7800 XT Safe HIP Cap
    Qwen427BDenseConfig cfg{};
    cfg.enabled = true;
    cfg.safe_hip_cap_mib = kQwen427BDenseSafeHipCapMiB;
    Qwen427BDensePlanner planner(cfg);

    const Qwen427BDensePlan p_zero = planner.plan(Qwen427BDenseMode::ZeroKldAsyncPcieStream, 32768u);
    CHECK(p_zero.valid);
    CHECK(p_zero.delta_kld == 0.0);
    CHECK(p_zero.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(p_zero.vram_pinned_layers + p_zero.pcie_streamed_layers == 64);

    const Qwen427BDensePlan p_gold = planner.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
    CHECK(p_gold.valid);
    CHECK(p_gold.fully_vram_resident);
    CHECK(p_gold.vram_pinned_layers == 64 && p_gold.pcie_streamed_layers == 0);
    CHECK(p_gold.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(p_gold.delta_kld > 0.0 && p_gold.delta_kld <= kFixedBaselineKldGoldCap);
    CHECK(p_gold.kld_tier == FixedBaselineKldTier::GoldAutoAccept);

    const Qwen427BDensePlan p_silver = planner.plan(Qwen427BDenseMode::SilverDynamicMixedVram, 131072u);
    CHECK(p_silver.valid);
    CHECK(p_silver.fully_vram_resident);
    CHECK(p_silver.vram_pinned_layers == 64 && p_silver.pcie_streamed_layers == 0);
    CHECK(p_silver.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(p_silver.delta_kld <= kFixedBaselineKldSilverCap);
    CHECK(p_silver.kld_tier == FixedBaselineKldTier::SilverAcceptable);

    // 3. IQ2 hard rejection & Q4_K override Delta-KLD = 0.0
    const Qwen427BDensePlan p_iq2 = planner.plan(
        Qwen427BDenseMode::GoldDynamicMixedVram, 32768u, DenseQuantFormat::IQ2_Forbidden, true);
    CHECK(!p_iq2.valid);
    CHECK(p_iq2.iq2_rejected);
    CHECK(p_iq2.kld_tier == FixedBaselineKldTier::Reject);
    CHECK(estimate_dense_middle_ffn_delta_kld(DenseQuantFormat::Q4_K) == 0.0);
    CHECK(estimate_dense_middle_ffn_delta_kld(DenseQuantFormat::Q6_K) == 0.0);
    CHECK(estimate_dense_middle_ffn_delta_kld(DenseQuantFormat::IQ3_M) <= kFixedBaselineKldGoldCap);
    CHECK(estimate_dense_middle_ffn_delta_kld(DenseQuantFormat::IQ3_S) <= kFixedBaselineKldSilverCap);

    // 4. 100%-VRAM fast-path guard helpers at 14848 MiB boundary
    CHECK(planner.can_fit_100pct_vram(14000.0, 464.0, 384.0));   // 14848.0 MiB exact fit
    CHECK(!planner.can_fit_100pct_vram(14001.0, 464.0, 384.0));  // 14849.0 MiB exceeds cap
    CHECK(!planner.can_fit_100pct_vram(std::numeric_limits<double>::quiet_NaN(), 0.0, 384.0));
    CHECK(!planner.can_fit_100pct_vram(-10.0, 0.0, 384.0));
    CHECK(std::abs(planner.vram_headroom_mib(14334.0) - 514.0) < 1e-6);
    CHECK(planner.vram_headroom_mib(16000.0) == 0.0);

    // 5. Degenerate configuration guards (no div-by-zero / NaN / UB)
    {
        Qwen427BDenseConfig bad{};
        bad.enabled = true;
        bad.num_layers = 0;
        Qwen427BDensePlanner bad_planner(bad);
        const Qwen427BDensePlan bp = bad_planner.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
        CHECK(!bp.valid);
        CHECK(bp.kld_tier == FixedBaselineKldTier::Reject);
    }
    {
        Qwen427BDenseConfig zero_kv{};
        zero_kv.enabled = true;
        zero_kv.int8_kv_mib_per_1k_tokens = 0.0;
        zero_kv.gddr6_effective_gbps = 0.0;
        zero_kv.pcie4_x16_effective_gbps = 0.0;
        zero_kv.protected_edge_ffn_layers_each_side = -4;
        Qwen427BDensePlanner zplanner(zero_kv);
        const Qwen427BDensePlan zp = zplanner.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
        CHECK(zp.max_vram_context_tokens == 0u);
        CHECK(std::isfinite(zp.estimated_decode_tok_s));
        CHECK(zp.protected_edge_ffn_layers == 0);
    }
}

void test_layer_live_wiring_invariants() {
    // 1. Default OFF: zero behavior change across MALL pin, ReMoE logits, and EWMA hotset
    clear_all_pr18_env();
    {
        Pr18RuntimeHooks hooks;
        CHECK(!hooks.flags().any_feature_enabled());
        const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
        CHECK(!load.mall_plan.enabled);
        CHECK(load.mall_plan.delta_kld == 0.0);
        CHECK(load.estimated_delta_kld == 0.0);

        std::vector<float> logits(128, 0.0f);
        std::vector<uint8_t> hot(128, 0u);
        for (std::size_t e = 0; e < 128; ++e) {
            logits[e] = 2.0f - 0.03f * static_cast<float>(e);
            hot[e] = (e < 64) ? 1u : 0u;
        }
        const std::vector<float> orig = logits;
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), logits.size(), hot.data(), 8u);
        CHECK(r.observed_tier == TrustKlTier::Disabled);
        CHECK(r.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(r.applied_alpha == 0.0f);
        CHECK(logits == orig);

        const std::vector<RoutedExpertCandidate> top8 = {
            {0, 0.30, true}, {1, 0.22, true}, {2, 0.16, false}, {3, 0.12, false},
            {4, 0.08, false}, {5, 0.05, true}, {6, 0.04, false}, {7, 0.03, false}
        };
        const LayerRouteOutcome out = hooks.on_layer_route(0u, top8);
        CHECK(!out.hotset_recorded);
        CHECK(!out.pruning_applied);
        CHECK(out.kept_experts.size() == 8u);
        CHECK(out.routing_kld_estimate == 0.0);
    }

    // 2. zero_kld pack: MALL pin + EWMA hotset ON, ReMoE OFF, strictly Delta-KLD = 0.0
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "zero_kld");
    {
        Pr18RuntimeHooks hooks;
        CHECK(hooks.flags().rdna3_mall_pin);
        CHECK(hooks.flags().online_hotset_tracker);
        CHECK(!hooks.flags().remoe_trustkl_router);

        const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
        CHECK(load.mall_plan.enabled);
        CHECK(load.mall_plan.delta_kld == 0.0);
        CHECK(load.mall_plan.pinned_working_set_bytes <= kRx7800XtDefaultMallPinBudgetBytes);
        CHECK(load.estimated_delta_kld == 0.0);

        bool router_pinned = false;
        bool shared_pinned = false;
        for (const auto& a : load.mall_plan.assignments) {
            if (a.role == TensorRole::RouterWeights && a.policy == MallCachePolicy::TemporalMallPin) {
                router_pinned = true;
            }
            if (a.role == TensorRole::SharedExpert && a.policy == MallCachePolicy::TemporalMallPin) {
                shared_pinned = true;
            }
        }
        CHECK(router_pinned);
        CHECK(shared_pinned);

        const std::vector<RoutedExpertCandidate> top8 = {
            {0, 0.30, true}, {1, 0.22, true}, {2, 0.16, false}, {3, 0.12, false},
            {4, 0.08, false}, {5, 0.05, true}, {6, 0.04, false}, {7, 0.03, false}
        };
        const LayerRouteOutcome out = hooks.on_layer_route(0u, top8);
        CHECK(out.hotset_recorded);
        CHECK(out.hotset_activations_recorded == 8u);
        CHECK(!out.pruning_applied);
        CHECK(hooks.hotset_tracker().current_hotness(0u, 0u) > 0.0);
    }

    // 3. gold pack: ReMoE Gold (<= 0.001) + EWMA hotset + Qwen4-27B Dense 100% VRAM
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");
    {
        Pr18RuntimeHooks hooks;
        CHECK(hooks.flags().remoe_trustkl_router);
        CHECK(hooks.flags().remoe_tier == TrustKlTier::GoldAutoAccept);

        const ModelLoadSummary dense_load = hooks.on_model_load(14848.0, true, 32768u);
        CHECK(dense_load.fully_vram_resident);
        CHECK(dense_load.peak_vram_mib <= 14848.0 + 1e-6);
        CHECK(dense_load.estimated_delta_kld <= kFixedBaselineKldGoldCap);
        CHECK(dense_load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);

        std::vector<float> logits(128, 0.0f);
        std::vector<uint8_t> hot(128, 0u);
        for (std::size_t e = 0; e < 128; ++e) {
            logits[e] = 1.6f - 0.025f * static_cast<float>(e);
            hot[e] = (e < 64) ? 1u : 0u;
        }
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), logits.size(), hot.data(), 8u);
        CHECK(r.applied_alpha > 0.0f);
        CHECK(r.delta_kld_vs_fixed_baseline <= kRemoeGoldKldCap);
        CHECK(r.observed_tier == TrustKlTier::GoldAutoAccept);
    }

    // 4. Individual env override precedence: gold pack + STRATA_REMOE_TRUSTKL_ROUTER=0
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");
    set_env_var(kEnvRemoeTrustKlRouter, "0");
    {
        Pr18RuntimeHooks hooks;
        CHECK(hooks.flags().rdna3_mall_pin);
        CHECK(hooks.flags().online_hotset_tracker);
        CHECK(!hooks.flags().remoe_trustkl_router);
        CHECK(hooks.flags().remoe_tier == TrustKlTier::Disabled);

        std::vector<float> logits(128, 0.5f);
        std::vector<uint8_t> hot(128, 1u);
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), logits.size(), hot.data(), 8u);
        CHECK(r.observed_tier == TrustKlTier::Disabled);
        CHECK(r.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(r.applied_alpha == 0.0f);
    }

    clear_all_pr18_env();
}

}  // namespace

int main() {
    std::printf("=== PR #19 Lane 04: MoE Routing, Expert Cache & Qwen4-27B Dense Test ===\n");
    test_remoe_trustkl_bounds_and_edge_cases();
    test_qwen4_27b_dense_vram_budgets_and_guards();
    test_layer_live_wiring_invariants();

    if (g_failures == 0) {
        std::printf("ALL PR19 LANE 04 TESTS PASSED (%d/%d checks, 0 failures, 0 warnings)\n",
                    g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "PR19 LANE 04 TESTS FAILED (%d failure(s) out of %d checks)\n",
                 g_failures, g_checks);
    return 1;
}
