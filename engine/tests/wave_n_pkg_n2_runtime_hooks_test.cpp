// engine/tests/wave_n_pkg_n2_runtime_hooks_test.cpp
// Wave N Package N2 Verification Test

#include "strata/core/pr18_runtime_hooks.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

void clear_all_pr18_env() {
    ::unsetenv(kEnvPr18Pack);
    ::unsetenv(kEnvRdna3MallPin);
    ::unsetenv(kEnvOnlineHotsetTracker);
    ::unsetenv(kEnvElasticVramRebalance);
    ::unsetenv(kEnvColdDynamicTopK);
    ::unsetenv(kEnvMixedColdQuant);
    ::unsetenv(kEnvQwen427BDensePlanner);
}

void test_all_modes_and_overrides() {
    clear_all_pr18_env();
    {
        Pr18RuntimeHooks h;
        CHECK(h.flags().pack_mode == Pr18PackMode::Off && !h.flags().any_feature_enabled());
        const auto load = h.on_model_load(14848.0, false, 4096u);
        CHECK(load.estimated_delta_kld == 0.0 && load.peak_vram_mib <= 14848.0 + 1e-6);
    }
    ::setenv(kEnvPr18Pack, "zero_kld", 1);
    {
        Pr18RuntimeHooks h;
        const auto load = h.on_model_load(14848.0, false, 32768u);
        CHECK(load.estimated_delta_kld == 0.0 && h.flags().rdna3_mall_pin && h.flags().online_hotset_tracker && h.flags().elastic_vram_rebalance);
        const auto p1m = h.on_context_resize(1048576u);
        CHECK(p1m.valid && p1m.peak_vram_mib <= 14848.0 + 1e-6 && !p1m.host_weight_reload_required);
    }
    ::setenv(kEnvPr18Pack, "gold", 1);
    {
        Pr18RuntimeHooks h;
        const auto load = h.on_model_load(14848.0, false, 32768u);
        CHECK(load.estimated_delta_kld <= kFixedBaselineKldGoldCap && load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        const auto dense = h.on_model_load(14848.0, true, 32768u);
        CHECK(dense.fully_vram_resident && dense.dense_plan.vram_pinned_layers == 64 && dense.estimated_delta_kld <= kFixedBaselineKldGoldCap);
    }
    ::setenv(kEnvPr18Pack, "silver", 1);
    {
        Pr18RuntimeHooks h;
        const auto load = h.on_model_load(14848.0, false, 32768u);
        CHECK(load.estimated_delta_kld <= kFixedBaselineKldSilverCap && load.kld_tier == FixedBaselineKldTier::SilverAcceptable);
    }
    clear_all_pr18_env();
    ::setenv(kEnvPr18Pack, "gold", 1);
    ::setenv(kEnvColdDynamicTopK, "0", 1);
    {
        Pr18RuntimeHooks h;
        CHECK(!h.flags().cold_dynamic_topk && h.flags().mixed_cold_quant && h.flags().any_env_override_applied);
    }
    clear_all_pr18_env();
    ::setenv(kEnvPr18Pack, "gold", 1);
    {
        Pr18RuntimeHooks h;
        h.on_model_load(14848.0, false, 32768u);
        const std::vector<RoutedExpertCandidate> top8 = {
            {10, 0.340, true}, {20, 0.240, true}, {30, 0.170, false}, {40, 0.120, false},
            {50, 0.095, false}, {99, 0.005, true}, {77, 0.018, false}, {88, 0.012, false}
        };
        const auto out = h.on_layer_route(5u, top8);
        CHECK(out.pruning_applied && out.kept_hot_count == 3 && out.dropped_cold_count == 2 && out.kept_experts.size() == 6u);
    }
}

}  // namespace

int main() {
    test_all_modes_and_overrides();
    clear_all_pr18_env();
    if (g_failures == 0) {
        std::printf("=== ALL PR18 RUNTIME HOOK TESTS PASSED ===\n");
        return 0;
    }
    return 1;
}
