// Target repo path: engine/tests/wave_m_pkg_m1_m2_test.cpp
// Unit tests & verification for Wave M Packages M1 & M2 (AMD RX 7800 XT gfx1101 + Qwen4-35B-A3B).

#include "strata/core/rdna3_infinity_cache_expert_pin.hpp"
#include "strata/core/online_router_hotset_tracker.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
#endif
}

std::vector<strata::core::MallTensorDescriptor> build_rx7800xt_decode_tensors() {
    using namespace strata::core;
    std::vector<MallTensorDescriptor> tensors;
    uint32_t next_id = 1;
    for (uint32_t slice = 0; slice < 4; ++slice) {
        tensors.push_back(MallTensorDescriptor{next_id++, slice, TensorRole::SharedExpert, 2ULL * kMiB, 1.0});
    }
    tensors.push_back(MallTensorDescriptor{next_id++, 0, TensorRole::RouterWeights, 4ULL * kMiB, 1.0});
    for (uint32_t slice = 0; slice < 6; ++slice) {
        tensors.push_back(MallTensorDescriptor{next_id++, slice, TensorRole::AttentionQkvO, 2ULL * kMiB, 1.0});
    }
    for (uint32_t e = 0; e < 128; ++e) {
        const double prob = (e < 8)
                                ? (0.45 - 0.03 * static_cast<double>(e))
                                : (0.04 / (1.0 + 0.15 * static_cast<double>(e - 8)));
        tensors.push_back(MallTensorDescriptor{next_id++, e % 40, TensorRole::RoutedExpert, 3ULL * kMiB, prob});
    }
    tensors.push_back(MallTensorDescriptor{next_id++, 0, TensorRole::ColdInfrequentWeight, 64ULL * kMiB, 0.05});
    return tensors;
}

void test_default_off_gates() {
    using namespace strata::core;
    set_env_var(kEnvRdna3MallPin, nullptr);
    assert(!is_rdna3_mall_pin_enabled());
    set_env_var(kEnvRdna3MallPin, "0");
    assert(!is_rdna3_mall_pin_enabled());
    set_env_var(kEnvRdna3MallPin, "true");
    assert(!is_rdna3_mall_pin_enabled());

    const auto tensors = build_rx7800xt_decode_tensors();
    Rdna3InfinityCacheExpertPinPlanner planner{};
    const auto off_plan = planner.plan(tensors);
    assert(!off_plan.enabled && off_plan.delta_kld == 0.0 && off_plan.pinned_working_set_bytes == 0);
    assert(std::fabs(off_plan.effective_aggregate_bw_gbs - kRx7800XtGddr6BandwidthGBs) < 1e-9);

    set_env_var(kEnvRdna3MallPin, "1");
    assert(is_rdna3_mall_pin_enabled());
    set_env_var(kEnvRdna3MallPin, nullptr);

    set_env_var(kEnvOnlineHotsetTracker, nullptr);
    assert(!is_online_hotset_tracker_enabled());
    OnlineRouterHotsetTracker off_tracker{};
    assert(!off_tracker.enabled() && off_tracker.delta_kld() == 0.0 && off_tracker.total_swaps_executed() == 0);

    std::cout << "[PASS] Default OFF env gates verified (M1 & M2, Delta-KLD = 0.0)\n";
}

void test_m1_mall_pinning() {
    using namespace strata::core;
    set_env_var(kEnvRdna3MallPin, "1");
    const auto tensors = build_rx7800xt_decode_tensors();
    Rdna3InfinityCacheExpertPinPlanner planner{};
    const auto plan = planner.plan(tensors);
    set_env_var(kEnvRdna3MallPin, nullptr);

    assert(plan.enabled && plan.delta_kld == 0.0);
    assert(plan.pinned_working_set_bytes == 48ULL * kMiB);
    assert(plan.reserved_activation_kv_bytes == 16ULL * kMiB);
    assert(plan.effective_aggregate_bw_gbs > kRx7800XtGddr6BandwidthGBs);
    assert(plan.mtp_off_decode_speedup > 1.0);
    std::cout << "[PASS] M1 RX 7800 XT MALL Pinning verified\n";
}

void test_m2_online_hotset_shift_simulation() {
    using namespace strata::core;
    WorkloadShiftSimConfig sim_cfg{};
    const auto sim_off = run_two_phase_workload_shift_simulation(sim_cfg, false);
    assert(!sim_off.tracker_enabled && sim_off.total_swaps_executed == 0 && sim_off.delta_kld == 0.0);

    set_env_var(kEnvOnlineHotsetTracker, "1");
    const auto sim_on = run_two_phase_workload_shift_simulation(sim_cfg, is_online_hotset_tracker_enabled());
    set_env_var(kEnvOnlineHotsetTracker, nullptr);

    assert(sim_on.tracker_enabled && sim_on.delta_kld == 0.0 && !sim_on.vram_cap_violated);
    assert(sim_on.decode_stalls == 0 && sim_on.max_swaps_observed_per_token <= sim_cfg.tracker_config.max_swaps_per_token);
    assert(sim_on.online_phase2_tail_hit_rate > sim_on.static_phase2_tail_hit_rate + 0.50);
    std::cout << "[PASS] M2 Online Router Hotset Tracker verified\n";
}

}  // namespace

int main() {
    test_default_off_gates();
    test_m1_mall_pinning();
    test_m2_online_hotset_shift_simulation();
    std::cout << "ALL WAVE M PACKAGES M1 & M2 TESTS PASSED.\n";
    return 0;
}
