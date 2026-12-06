// engine/tests/wave_p_pr18_umbrella_test.cpp
//
// Wave P Package P1 + PR #19 Lane 10 Umbrella Verification Test:
// Includes ALL PR #18 headers (Waves K, L, M, N, O) in a single translation unit
// to verify:
//   1. 0 ODR collisions and 0 macro/redefinition warnings under -std=c++17 -Wall -Wextra -Werror
//   2. Full end-to-end STRATA_PR18_PACK lifecycle: off -> zero_kld -> gold -> silver
//   3. Zero-overhead fast path when pack == Off
//   4. Thread-safe atomic telemetry counters & AGY (Neon) format_json_telemetry() output
//   5. Cross-platform Windows 11 / POSIX env var handling.

#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/mixed_cold_quant_planner.hpp"
#include "strata/core/elastic_vram_rebalancer.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"
#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/online_router_hotset_tracker.hpp"
#include "strata/core/remoe_trustkl_router.hpp"
#include "strata/spec/dflash2_block_draft_planner.hpp"
#include "strata/kernels/fused_gdn_gfx1101_planner.hpp"
#include "strata/core/pr18_runtime_hooks.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::core;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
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

void clear_all_env() {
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

void verify_lifecycle_mode(const char* mode_str,
                           Pr18PackMode expected_mode,
                           bool expect_any_enabled,
                           bool expect_o1,
                           bool expect_o3,
                           bool expect_o2,
                           TrustKlTier expected_remoe_tier) {
    clear_all_env();
    if (mode_str != nullptr) {
        set_env_var(kEnvPr18Pack, mode_str);
    }

    Pr18RuntimeHooks hooks;
    const auto& f = hooks.flags();
    CHECK(f.pack_mode == expected_mode);
    CHECK(f.any_feature_enabled() == expect_any_enabled);
    CHECK(hooks.is_fast_path_off() == (expected_mode == Pr18PackMode::Off));
    CHECK(f.dflash2_block_draft == expect_o1);
    CHECK(f.fused_gdn_gfx1101 == expect_o3);
    CHECK(f.remoe_trustkl_router == expect_o2);
    CHECK(f.remoe_tier == expected_remoe_tier);

    // 1. Model load (MoE Qwen4-35B-A3B @ 32K ctx, RX 7800 XT Safe HIP Cap 14848 MiB)
    const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.dflash2_plan.active == expect_o1);
    CHECK(load.dflash2_plan.delta_kld == 0.0);
    CHECK(load.fused_gdn_plan.active == expect_o3);
    CHECK(load.fused_gdn_plan.delta_kld == 0.0);
    CHECK(!load.fused_gdn_plan.uses_hip_graphs);

    if (expected_mode == Pr18PackMode::Off || expected_mode == Pr18PackMode::ZeroKld) {
        CHECK(load.estimated_delta_kld == 0.0);
        CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    } else if (expected_mode == Pr18PackMode::Gold) {
        CHECK(load.estimated_delta_kld <= kFixedBaselineKldGoldCap);
        CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    } else if (expected_mode == Pr18PackMode::Silver) {
        CHECK(load.estimated_delta_kld <= kFixedBaselineKldSilverCap);
        CHECK(load.kld_tier == FixedBaselineKldTier::SilverAcceptable);
    }

    // 2. Context resize (32K -> 128K)
    const ElasticVramPlan resize = hooks.on_context_resize(131072u);
    CHECK(resize.valid);
    CHECK(resize.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(resize.delta_kld == 0.0);

    // 3. Layer route logits (O2 ReMoE Trust-KL)
    std::vector<float> logits(128, 0.0f);
    std::vector<uint8_t> hot_mask(128, 0);
    for (std::size_t e = 0; e < 128; ++e) {
        logits[e] = 1.8f - 0.025f * static_cast<float>(e);
        hot_mask[e] = (e < 56) ? 1u : 0u;
    }
    const std::vector<float> orig_logits = logits;
    const RouterStepResult o2_res =
        hooks.on_layer_route_logits(logits.data(), logits.size(), hot_mask.data(), 8u);
    if (!expect_o2) {
        CHECK(o2_res.observed_tier == TrustKlTier::Disabled);
        CHECK(o2_res.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(o2_res.applied_alpha == 0.0f);
        CHECK(logits == orig_logits);
    } else {
        CHECK(o2_res.applied_alpha > 0.0f);
        const double cap = (expected_remoe_tier == TrustKlTier::GoldAutoAccept)
                               ? kRemoeGoldKldCap
                               : kRemoeSilverKldCap;
        CHECK(o2_res.delta_kld_vs_fixed_baseline <= cap);
        CHECK(o2_res.observed_tier != TrustKlTier::Reject);
    }

    // 4. Layer route top-k (K1 + M2)
    const std::vector<RoutedExpertCandidate> top8 = {
        {0, 0.35, true}, {1, 0.25, true}, {2, 0.16, false}, {3, 0.11, false},
        {4, 0.07, false}, {5, 0.03, true}, {6, 0.018, false}, {7, 0.012, false}
    };
    const LayerRouteOutcome route = hooks.on_layer_route(0u, top8);
    CHECK(route.kept_hot_count == 3);  // 100% hot preservation across all modes
    CHECK(route.hotset_recorded == f.online_hotset_tracker);
    CHECK(route.pruning_applied == f.cold_dynamic_topk);

    // 5. Hardened telemetry counters & AGY (Neon) JSON output
    const Pr18TelemetrySnapshot snap = hooks.telemetry_snapshot();
    if (expected_mode == Pr18PackMode::Off) {
        // Zero-overhead fast path: zero atomic updates on Off
        CHECK(snap.model_load_calls == 0u);
        CHECK(snap.context_resize_calls == 0u);
        CHECK(snap.route_hook_calls == 0u);
        CHECK(snap.route_logits_calls == 0u);
        CHECK(snap.mall_pin_hits == 0u);
        CHECK(snap.fallback_triggers == 0u);
    } else {
        CHECK(snap.model_load_calls == 1u);
        CHECK(snap.context_resize_calls == 1u);
        CHECK(snap.route_hook_calls == 1u);
        CHECK(snap.route_logits_calls == (expect_o2 ? 1u : 0u));
        CHECK(snap.mall_pin_hits >= 3u);
    }

    const std::string banner = hooks.format_startup_banner();
    CHECK(banner.find('\n') == std::string::npos);
    CHECK(banner.find("o1_dflash2=") != std::string::npos);
    CHECK(banner.find("o2_remoe=") != std::string::npos);
    CHECK(banner.find("o3_gdn=") != std::string::npos);

    const std::string json = hooks.format_json_telemetry();
    CHECK(!json.empty());
    CHECK(json.front() == '{' && json.back() == '}');
    CHECK(json.find('\n') == std::string::npos);
    CHECK(json.find("\"pack\":\"") != std::string::npos);
    CHECK(json.find("\"route_hook_calls\":") != std::string::npos);
    CHECK(json.find("\"mall_pin_hits\":") != std::string::npos);
    CHECK(json.find("\"fallback_triggers\":") != std::string::npos);

    hooks.reset_telemetry();
    CHECK(hooks.route_hook_calls() == 0u);
    CHECK(hooks.mall_pin_hits() == 0u);
    CHECK(hooks.fallback_triggers() == 0u);

    std::printf("  [%s] %s\n", pr18_pack_mode_name(expected_mode), banner.c_str());
}

void verify_concurrent_umbrella_smoke() {
    clear_all_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
    const std::uint64_t initial_mall_hits = hooks.mall_pin_hits();
    CHECK(load.mall_plan.enabled);
    CHECK(initial_mall_hits > 0u);

    constexpr int kThreads = 4;
    constexpr int kIters = 100;
    const std::vector<RoutedExpertCandidate> top8 = {
        {0, 0.35, true}, {1, 0.25, true}, {2, 0.16, false}, {3, 0.11, false},
        {4, 0.07, false}, {5, 0.03, true}, {6, 0.018, false}, {7, 0.012, false}
    };

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&hooks, &top8, t]() {
            for (int i = 0; i < kIters; ++i) {
                const auto out = hooks.on_layer_route(static_cast<std::uint32_t>(t), top8);
                CHECK(out.kept_hot_count == 3);
                if (i % 25 == 0) {
                    const std::string j = hooks.format_json_telemetry();
                    CHECK(!j.empty() && j.front() == '{' && j.back() == '}');
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    CHECK(hooks.route_hook_calls() == static_cast<std::uint64_t>(kThreads * kIters));
    CHECK(hooks.mall_pin_hits() == initial_mall_hits + static_cast<std::uint64_t>(kThreads * kIters * 3));
}

}  // namespace

int main() {
    std::printf("=== Wave P Package P1 + PR #19 Lane 10: 10-Header Umbrella & Telemetry Test ===\n");

    // Verify all 3 namespaces (strata::core, strata::spec, strata::kernels) coexist cleanly.
    CHECK(strata::spec::kRx7800XtSafeHipCapMiB == 14848.0);
    CHECK(strata::kernels::kGfx1101WaveSize == 32U);
    CHECK(strata::core::kFixedBaselineKldGoldCap == 0.001);
    CHECK(strata::core::kFixedBaselineKldSilverCap == 0.005);

    // Full end-to-end STRATA_PR18_PACK lifecycle: off -> zero_kld -> gold -> silver
    verify_lifecycle_mode("off", Pr18PackMode::Off, false, false, false, false, TrustKlTier::Disabled);
    verify_lifecycle_mode("zero_kld", Pr18PackMode::ZeroKld, true, true, true, false, TrustKlTier::Disabled);
    verify_lifecycle_mode("gold", Pr18PackMode::Gold, true, true, true, true, TrustKlTier::GoldAutoAccept);
    verify_lifecycle_mode("silver", Pr18PackMode::Silver, true, true, true, true, TrustKlTier::SilverAcceptable);

    // Multi-threaded umbrella smoke check
    verify_concurrent_umbrella_smoke();

    clear_all_env();
    if (g_failures == 0) {
        std::printf("=== UMBRELLA TEST PASSED (10 headers, 0 ODR collisions, 0 warnings, 0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== UMBRELLA TEST FAILED (%d failure(s)) ===\n", g_failures);
    return 1;
}
