// engine/tests/pr19_w2_common_dedup_test.cpp
//
// PR #19 Wave 2 Lane W2-06: Unit & regression tests for strata_opt_common.hpp
// and deduplicated K1 / M1 / M2 planners (Win11 MSVC/Clang-CL + Linux GCC C++17 portable).

#include "strata/core/strata_opt_common.hpp"
#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/online_router_hotset_tracker.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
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

void test_constants_and_iq2_guard() {
    using namespace strata::core;

    static_assert(kKldGoldMax == 0.001, "kKldGoldMax mismatch");
    static_assert(kKldSilverMax == 0.005, "kKldSilverMax mismatch");
    static_assert(opt::kRx7800XtSafeHipCapMiB == 14848.0, "opt::kRx7800XtSafeHipCapMiB mismatch");
    static_assert(kRdna3MallBytes == (64ULL << 20), "kRdna3MallBytes mismatch");

    static_assert(kFixedBaselineKldGoldCap == kKldGoldMax, "Gold cap mismatch");
    static_assert(kFixedBaselineKldSilverCap == kKldSilverMax, "Silver cap mismatch");
    static_assert(kRx7800XtMallTotalBytes == kRdna3MallBytes, "M1 MALL constant mismatch");
    static_assert(kRx7800XtSafeHipVramCapMiB == 14848ULL, "M1 Safe HIP cap mismatch");
    static_assert(kDefaultSafeVramCapMiB == opt::kRx7800XtSafeHipCapMiB, "M2 Safe HIP cap mismatch");

    static_assert(is_iq2_gguf_type(16), "IQ2_XXS (16) must be flagged");
    static_assert(is_iq2_gguf_type(17), "IQ2_XS (17) must be flagged");
    static_assert(is_iq2_gguf_type(22), "IQ2_S (22) must be flagged");
    static_assert(!is_iq2_gguf_type(0), "F32 (0) is not IQ2");
    static_assert(!is_iq2_gguf_type(12), "Q4_K (12) is not IQ2");
    static_assert(!is_iq2_gguf_type(18), "IQ3_XXS (18) is not IQ2");
    static_assert(!is_iq2_gguf_type(21), "IQ3_S (21) is not IQ2");
    static_assert(!is_iq2_gguf_type(-1), "negative type is not IQ2");

    CHECK(kKldGoldMax == 0.001);
    CHECK(kKldSilverMax == 0.005);
    CHECK(opt::kRx7800XtSafeHipCapMiB == 14848.0);
    CHECK(kRdna3MallBytes == (64ULL << 20));
    CHECK(is_iq2_gguf_type(16) && is_iq2_gguf_type(17) && is_iq2_gguf_type(22));
    CHECK(!is_iq2_gguf_type(18) && !is_iq2_gguf_type(21));
    std::printf("[PASS] test_constants_and_iq2_guard\n");
}

void test_env_parsers() {
    using namespace strata::core;

    constexpr const char* kFlagVar = "STRATA_W2_06_TEST_FLAG";
    constexpr const char* kDblVar = "STRATA_W2_06_TEST_DBL";
    constexpr const char* kIntVar = "STRATA_W2_06_TEST_INT";

    unset_env_var(kFlagVar);
    CHECK(!env_flag_enabled(nullptr));
    CHECK(!env_flag_enabled(""));
    CHECK(!env_flag_enabled(kFlagVar));

    set_env_var(kFlagVar, "0");
    CHECK(!env_flag_enabled(kFlagVar));
    set_env_var(kFlagVar, "true");
    CHECK(!env_flag_enabled(kFlagVar));
    set_env_var(kFlagVar, "10");
    CHECK(!env_flag_enabled(kFlagVar));
    set_env_var(kFlagVar, "1");
    CHECK(env_flag_enabled(kFlagVar));
    unset_env_var(kFlagVar);

    unset_env_var(kDblVar);
    CHECK(env_double(nullptr, 3.5) == 3.5);
    CHECK(env_double(kDblVar, 3.5) == 3.5);
    set_env_var(kDblVar, "0.025");
    CHECK(std::fabs(env_double(kDblVar, 1.0) - 0.025) < 1e-12);
    set_env_var(kDblVar, "-12.5");
    CHECK(std::fabs(env_double(kDblVar, 1.0) - (-12.5)) < 1e-12);
    set_env_var(kDblVar, "1.5abc");
    CHECK(env_double(kDblVar, 9.0) == 9.0);
    set_env_var(kDblVar, "nan");
    CHECK(env_double(kDblVar, 7.0) == 7.0);
    set_env_var(kDblVar, "inf");
    CHECK(env_double(kDblVar, 8.0) == 8.0);
    unset_env_var(kDblVar);

    unset_env_var(kIntVar);
    CHECK(env_int(nullptr, 42) == 42);
    CHECK(env_int(kIntVar, 42) == 42);
    set_env_var(kIntVar, "64");
    CHECK(env_int(kIntVar, 0) == 64);
    set_env_var(kIntVar, "-7");
    CHECK(env_int(kIntVar, 0) == -7);
    set_env_var(kIntVar, "12xyz");
    CHECK(env_int(kIntVar, 5) == 5);
    set_env_var(kIntVar, "3.14");
    CHECK(env_int(kIntVar, 5) == 5);
    set_env_var(kIntVar, "999999999999999999");
    CHECK(env_int(kIntVar, 11) == 11);
    unset_env_var(kIntVar);

    std::printf("[PASS] test_env_parsers\n");
}

void test_kld_tier_classifier() {
    using namespace strata::core;

    CHECK(classify_fixed_baseline_kld(-0.001) == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(classify_fixed_baseline_kld(0.0) == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(classify_fixed_baseline_kld(kKldGoldMax) == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(classify_fixed_baseline_kld(0.001001) == FixedBaselineKldTier::SilverAcceptable);
    CHECK(classify_fixed_baseline_kld(kKldSilverMax) == FixedBaselineKldTier::SilverAcceptable);
    CHECK(classify_fixed_baseline_kld(0.005001) == FixedBaselineKldTier::Reject);
    CHECK(classify_fixed_baseline_kld(std::numeric_limits<double>::quiet_NaN()) ==
          FixedBaselineKldTier::Reject);
    CHECK(classify_fixed_baseline_kld(std::numeric_limits<double>::infinity()) ==
          FixedBaselineKldTier::Reject);

    CHECK(std::strcmp(fixed_baseline_kld_tier_name(FixedBaselineKldTier::GoldAutoAccept),
                      "GoldAutoAccept") == 0);
    CHECK(std::strcmp(fixed_baseline_kld_tier_name(FixedBaselineKldTier::SilverAcceptable),
                      "SilverAcceptable") == 0);
    CHECK(std::strcmp(fixed_baseline_kld_tier_name(FixedBaselineKldTier::Reject), "Reject") == 0);
    std::printf("[PASS] test_kld_tier_classifier\n");
}

void test_deduped_planners_opt_in_default_off() {
    using namespace strata::core;

    unset_env_var("STRATA_COLD_DYNAMIC_TOPK");
    unset_env_var(kEnvRdna3MallPin);
    unset_env_var(kEnvOnlineHotsetTracker);

    CHECK(!cold_dynamic_topk_enabled());
    CHECK(!is_rdna3_mall_pin_enabled());
    CHECK(!is_online_hotset_tracker_enabled());

    // K1 opt-in OFF => exact baseline, Delta-KLD = 0.0
    const auto k1_cfg = ColdDynamicTopKConfig::from_env();
    CHECK(!k1_cfg.enabled);
    std::vector<RoutedExpertCandidate> cands = {
        {0, 0.50, true}, {1, 0.30, true}, {2, 0.18, false}, {3, 0.01, false}, {4, 0.01, false}};
    const auto k1_res = prune_cold_tail_experts(cands, k1_cfg);
    CHECK(!k1_res.pruning_applied);
    CHECK(k1_res.dropped_cold_count == 0);
    CHECK(k1_res.routing_kld_estimate == 0.0);
    CHECK(k1_res.kept_experts.size() == cands.size());

    // M1 opt-in OFF => DefaultUnhinted, Delta-KLD = 0.0
    Rdna3InfinityCacheExpertPinPlanner mall_planner;
    std::vector<MallTensorDescriptor> tensors = {
        {1, 0, TensorRole::SharedExpert, 4ULL * kMiB, 1.0},
        {2, 0, TensorRole::ColdInfrequentWeight, 8ULL * kMiB, 0.05}};
    const auto m1_off = mall_planner.plan(tensors);
    CHECK(!m1_off.enabled);
    CHECK(m1_off.delta_kld == 0.0);
    CHECK(m1_off.pinned_tensor_count == 0);
    CHECK(m1_off.assignments.size() == 2);
    CHECK(m1_off.assignments[0].policy == MallCachePolicy::DefaultUnhinted);

    // M1 opt-in ON via explicit gate => SharedExpert pinned, ColdInfrequentWeight bypassed
    const auto m1_on = mall_planner.plan_with_gate(tensors, true);
    CHECK(m1_on.enabled);
    CHECK(m1_on.delta_kld == 0.0);
    CHECK(m1_on.pinned_tensor_count == 1);
    CHECK(m1_on.bypassed_tensor_count == 1);
    CHECK(m1_on.assignments[0].flags.bypass_mall == false);
    CHECK(m1_on.assignments[1].flags.bypass_mall == true);
    CHECK(m1_on.assignments[1].flags.slc == 1);

    // M2 opt-in OFF => zero swaps, Delta-KLD = 0.0, VRAM <= 14848 MiB
    OnlineRouterHotsetTracker tracker;
    CHECK(!tracker.enabled());
    CHECK(tracker.delta_kld() == 0.0);
    CHECK(tracker.current_vram_mib() <= opt::kRx7800XtSafeHipCapMiB + 1e-6);

    set_env_var("STRATA_COLD_DYNAMIC_TOPK", "1");
    set_env_var(kEnvRdna3MallPin, "1");
    set_env_var(kEnvOnlineHotsetTracker, "1");
    CHECK(cold_dynamic_topk_enabled());
    CHECK(is_rdna3_mall_pin_enabled());
    CHECK(is_online_hotset_tracker_enabled());
    unset_env_var("STRATA_COLD_DYNAMIC_TOPK");
    unset_env_var(kEnvRdna3MallPin);
    unset_env_var(kEnvOnlineHotsetTracker);

    std::printf("[PASS] test_deduped_planners_opt_in_default_off\n");
}

}  // namespace

int main() {
    test_constants_and_iq2_guard();
    test_env_parsers();
    test_kld_tier_classifier();
    test_deduped_planners_opt_in_default_off();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W2-06 COMMON DEDUP TESTS PASSED (0 failures).\n");
    return 0;
}
