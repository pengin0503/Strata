// engine/tests/pr19_lane10_full_engine_integration_test.cpp
//
// PR #19 Lane 10 (Build System, Win11 Portability, Unified Runtime Hooks & Full CTest Harness)
// End-to-End Integration Verification Test:
//   - Target: Stock-clocked AMD Radeon RX 7800 XT (gfx1101, 14848 MiB Safe HIP Cap)
//             + Ryzen 7 9700X + 32 GB DDR5-5600 on Windows 11 (MSVC/Clang-CL) & Linux (GCC/Clang)
//   - Verifies:
//     1. Zero-overhead fast path when STRATA_PR18_PACK is unset / "off" (Delta-KLD = 0.0)
//     2. Full lifecycle across all pack modes (off | zero_kld | gold | silver) for MoE & Dense
//     3. Multi-threaded thread safety of atomic telemetry counters & mutex-guarded hotset/router
//     4. Defensive fallback trigger accounting (null buffers, out-of-range layer IDs, explicit triggers)
//     5. Single-line AGY (Neon) JSON telemetry structural & numerical validation
//     6. Win11-portable environment handling (#if defined(_WIN32) _putenv_s).

#include "strata/core/pr18_runtime_hooks.hpp"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace strata::core;

std::atomic<int> g_failures{0};

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        g_failures.fetch_add(1, std::memory_order_relaxed);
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

bool is_structurally_valid_single_line_json_object(const std::string& s) {
    if (s.size() < 2 || s.front() != '{' || s.back() != '}') {
        return false;
    }
    int brace_depth = 0;
    bool in_string = false;
    for (std::size_t i = 0; i < s.size(); ++i) {
        const char ch = s[i];
        if (ch == '\n' || ch == '\r') {
            return false;
        }
        if (ch == '"' && (i == 0 || s[i - 1] != '\\')) {
            in_string = !in_string;
            continue;
        }
        if (!in_string) {
            if (ch == '{') {
                ++brace_depth;
            } else if (ch == '}') {
                --brace_depth;
                if (brace_depth < 0) {
                    return false;
                }
            }
        }
    }
    return !in_string && brace_depth == 0;
}

void test_zero_overhead_off_fast_path() {
    std::printf("--- Test 1: Zero-overhead Off fast path (Delta-KLD=0, 0 atomic updates) ---\n");
    clear_all_env();

    Pr18RuntimeHooks hooks;
    CHECK(hooks.is_fast_path_off());
    CHECK(hooks.flags().pack_mode == Pr18PackMode::Off);
    CHECK(!hooks.flags().any_feature_enabled());

    const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(hooks.model_loaded());
    CHECK(load.estimated_delta_kld == 0.0);
    CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(!load.dflash2_plan.active);
    CHECK(!load.fused_gdn_plan.active);
    CHECK(!load.fused_gdn_plan.uses_hip_graphs);

    std::vector<float> logits(64, 1.25f);
    std::vector<uint8_t> hot_mask(64, 1u);
    const std::vector<float> orig_logits = logits;
    const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), logits.size(), hot_mask.data(), 8u);
    CHECK(r.observed_tier == TrustKlTier::Disabled);
    CHECK(r.delta_kld_vs_fixed_baseline == 0.0);
    CHECK(r.applied_alpha == 0.0f);
    CHECK(logits == orig_logits);

    const std::vector<RoutedExpertCandidate> top4 = {
        {0, 0.40, true}, {1, 0.30, true}, {2, 0.20, false}, {3, 0.10, false}
    };
    const LayerRouteOutcome out = hooks.on_layer_route(0u, top4);
    CHECK(out.kept_experts.size() == 4u);
    CHECK(out.kept_hot_count == 2);
    CHECK(out.dropped_cold_count == 0);
    CHECK(!out.pruning_applied);
    CHECK(!out.hotset_recorded);
    CHECK(out.routing_kld_estimate == 0.0);

    const Pr18TelemetrySnapshot snap = hooks.telemetry_snapshot();
    CHECK(snap.model_load_calls == 0u);
    CHECK(snap.context_resize_calls == 0u);
    CHECK(snap.route_hook_calls == 0u);
    CHECK(snap.route_logits_calls == 0u);
    CHECK(snap.mall_pin_hits == 0u);
    CHECK(snap.fallback_triggers == 0u);

    const std::string json = hooks.format_json_telemetry();
    CHECK(is_structurally_valid_single_line_json_object(json));
    CHECK(json.find("\"pack\":\"off\"") != std::string::npos);
    CHECK(json.find("\"fast_path_off\":true") != std::string::npos);
    CHECK(json.find("\"route_hook_calls\":0") != std::string::npos);
    std::printf("  [PASS] Off JSON: %s\n", json.c_str());
}

void test_all_pack_modes_moe_and_dense() {
    std::printf("--- Test 2: All pack modes (off|zero_kld|gold|silver) for MoE & Dense ---\n");
    struct ModeCase {
        const char* env_val;
        Pr18PackMode mode;
        double max_kld;
        bool expect_active;
    };
    const ModeCase cases[] = {
        {"off", Pr18PackMode::Off, 0.0, false},
        {"zero_kld", Pr18PackMode::ZeroKld, 0.0, true},
        {"gold", Pr18PackMode::Gold, kFixedBaselineKldGoldCap, true},
        {"silver", Pr18PackMode::Silver, kFixedBaselineKldSilverCap, true},
    };

    for (const auto& tc : cases) {
        for (bool is_dense : {false, true}) {
            clear_all_env();
            set_env_var(kEnvPr18Pack, tc.env_val);

            Pr18RuntimeHooks hooks;
            CHECK(hooks.flags().pack_mode == tc.mode);
            CHECK(hooks.is_fast_path_off() == !tc.expect_active);

            const ModelLoadSummary load = hooks.on_model_load(14848.0, is_dense, 32768u);
            CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
            CHECK(load.estimated_delta_kld <= tc.max_kld + 1e-12);
            CHECK(load.kld_tier != FixedBaselineKldTier::Reject);
            CHECK(!load.fused_gdn_plan.uses_hip_graphs);

            // Context resize ladder: 4K -> 32K -> 128K -> 1M (MoE) or 4K -> 64K (Dense)
            const std::uint32_t target_ctx = is_dense ? 65536u : 1048576u;
            const ElasticVramPlan resize = hooks.on_context_resize(target_ctx);
            CHECK(resize.valid);
            CHECK(resize.peak_vram_mib <= 14848.0 + 1e-6);
            CHECK(resize.delta_kld == 0.0);

            const std::string json = hooks.format_json_telemetry();
            CHECK(is_structurally_valid_single_line_json_object(json));
            CHECK(json.find(std::string("\"pack\":\"") + tc.env_val + "\"") != std::string::npos);
            CHECK(json.find(is_dense ? "\"is_dense\":true" : "\"is_dense\":false") != std::string::npos);
        }
    }
    std::printf("  [PASS] All 4 modes x (MoE + Dense) verified within 14848 MiB Safe HIP Cap\n");
}

void test_multithreaded_thread_safety() {
    std::printf("--- Test 3: Multi-threaded thread safety (8 threads x 250 iters) ---\n");
    clear_all_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.mall_plan.enabled);
    const std::uint64_t initial_mall_hits = hooks.mall_pin_hits();
    CHECK(initial_mall_hits > 0u);

    constexpr int kThreads = 8;
    constexpr int kIters = 250;
    const std::vector<RoutedExpertCandidate> top8 = {
        {10, 0.34, true}, {20, 0.24, true}, {30, 0.17, false}, {40, 0.12, false},
        {50, 0.095, false}, {99, 0.005, true}, {77, 0.018, false}, {88, 0.012, false}
    };

    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&hooks, &top8, t]() {
            std::vector<float> logits(128, 0.0f);
            std::vector<uint8_t> hot_mask(128, 0u);
            for (std::size_t e = 0; e < 128; ++e) {
                logits[e] = 2.0f - 0.025f * static_cast<float>(e);
                hot_mask[e] = (e < 48) ? 1u : 0u;
            }
            for (int i = 0; i < kIters; ++i) {
                const LayerRouteOutcome out =
                    hooks.on_layer_route(static_cast<std::uint32_t>(t % 4), top8);
                CHECK(out.kept_hot_count == 3);
                CHECK(out.pruning_applied);

                std::vector<float> step_logits = logits;
                const RouterStepResult r = hooks.on_layer_route_logits(
                    step_logits.data(), step_logits.size(), hot_mask.data(), 8u);
                CHECK(r.observed_tier != TrustKlTier::Reject);
                CHECK(r.delta_kld_vs_fixed_baseline <= kRemoeGoldKldCap);

                if (i % 50 == 0) {
                    const std::string j = hooks.format_json_telemetry();
                    CHECK(is_structurally_valid_single_line_json_object(j));
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }

    const Pr18TelemetrySnapshot snap = hooks.telemetry_snapshot();
    const std::uint64_t expected_calls = static_cast<std::uint64_t>(kThreads * kIters);
    CHECK(snap.route_hook_calls == expected_calls);
    CHECK(snap.route_logits_calls == expected_calls);
    CHECK(snap.mall_pin_hits == initial_mall_hits + expected_calls * 3u);
    CHECK(snap.fallback_triggers == 0u);

    const std::string json = hooks.format_json_telemetry();
    CHECK(is_structurally_valid_single_line_json_object(json));
    CHECK(json.find("\"route_hook_calls\":2000") != std::string::npos);
    CHECK(json.find("\"route_logits_calls\":2000") != std::string::npos);
    std::printf("  [PASS] 8-thread stress: route_hook_calls=%llu, mall_pin_hits=%llu, fallbacks=%llu\n",
                static_cast<unsigned long long>(snap.route_hook_calls),
                static_cast<unsigned long long>(snap.mall_pin_hits),
                static_cast<unsigned long long>(snap.fallback_triggers));
}

void test_fallback_triggers_and_reset() {
    std::printf("--- Test 4: Defensive fallback triggers & telemetry reset ---\n");
    clear_all_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    hooks.on_model_load(14848.0, false, 32768u);
    CHECK(hooks.fallback_triggers() == 0u);

    // 1. Null buffer passed to on_layer_route_logits -> safe no-op + fallback trigger
    const RouterStepResult null_res = hooks.on_layer_route_logits(nullptr, 0u, nullptr, 8u);
    CHECK(null_res.observed_tier == TrustKlTier::Disabled);
    CHECK(null_res.applied_alpha == 0.0f);
    CHECK(hooks.fallback_triggers() == 1u);

    // 2. Out-of-range layer_id passed to on_layer_route -> safe + fallback trigger
    const std::vector<RoutedExpertCandidate> top2 = {
        {0, 0.60, true}, {1, 0.40, false}
    };
    const LayerRouteOutcome oob_out = hooks.on_layer_route(99999u, top2);
    CHECK(!oob_out.hotset_recorded);
    CHECK(oob_out.kept_hot_count == 1);
    CHECK(hooks.fallback_triggers() == 2u);

    // 3. Explicit engine-side fallback report
    hooks.record_fallback_trigger(3u);
    CHECK(hooks.fallback_triggers() == 5u);

    const std::string json = hooks.format_json_telemetry();
    CHECK(is_structurally_valid_single_line_json_object(json));
    CHECK(json.find("\"fallback_triggers\":5") != std::string::npos);

    // 4. Reset zeroes all counters cleanly
    hooks.reset_telemetry();
    const Pr18TelemetrySnapshot snap = hooks.telemetry_snapshot();
    CHECK(snap.model_load_calls == 0u);
    CHECK(snap.context_resize_calls == 0u);
    CHECK(snap.route_hook_calls == 0u);
    CHECK(snap.route_logits_calls == 0u);
    CHECK(snap.mall_pin_hits == 0u);
    CHECK(snap.fallback_triggers == 0u);
    std::printf("  [PASS] Fallback triggers and reset verified\n");
}

void test_env_override_disables_fast_path_off() {
    std::printf("--- Test 5: Individual env override on pack=off activates only chosen hook ---\n");
    clear_all_env();
    set_env_var(kEnvPr18Pack, "off");
    set_env_var(kEnvRdna3MallPin, "1");

    Pr18RuntimeHooks hooks;
    CHECK(hooks.flags().pack_mode == Pr18PackMode::Off);
    CHECK(hooks.flags().rdna3_mall_pin);
    CHECK(hooks.flags().any_feature_enabled());
    CHECK(!hooks.is_fast_path_off());

    const ModelLoadSummary load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.mall_plan.enabled);
    CHECK(load.estimated_delta_kld == 0.0);
    const std::uint64_t after_load_hits = hooks.mall_pin_hits();
    CHECK(after_load_hits > 0u);

    const std::vector<RoutedExpertCandidate> top2 = {
        {0, 0.70, true}, {1, 0.30, false}
    };
    const LayerRouteOutcome out = hooks.on_layer_route(0u, top2);
    CHECK(out.kept_hot_count == 1);
    CHECK(hooks.route_hook_calls() == 1u);
    CHECK(hooks.mall_pin_hits() == after_load_hits + 1u);
    std::printf("  [PASS] Selective env override verified\n");
}

}  // namespace

int main() {
    std::printf("=== PR #19 Lane 10: Full Engine Integration & Runtime Hooks Test ===\n");
    test_zero_overhead_off_fast_path();
    test_all_pack_modes_moe_and_dense();
    test_multithreaded_thread_safety();
    test_fallback_triggers_and_reset();
    test_env_override_disables_fast_path_off();

    clear_all_env();
    const int fails = g_failures.load(std::memory_order_relaxed);
    if (fails == 0) {
        std::printf("=== ALL 5 INTEGRATION TESTS PASSED (0 warnings, 0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== INTEGRATION TEST FAILED (%d failure(s)) ===\n", fails);
    return 1;
}
