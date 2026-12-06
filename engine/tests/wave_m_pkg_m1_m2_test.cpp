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

std::vector<strata::core::MallTensorDescriptor> build_rx7800xt_decode_tensors() {
    using namespace strata::core;
    std::vector<MallTensorDescriptor> tensors;
    uint32_t next_id = 1;

    // 1. Shared Expert active slices (8 MiB, accessed every token)
    for (uint32_t slice = 0; slice < 4; ++slice) {
        tensors.push_back(MallTensorDescriptor{
            next_id++, slice, TensorRole::SharedExpert, 2ULL * kMiB, 1.0});
    }

    // 2. Router weights across 40 layers (4 MiB total, accessed every token)
    tensors.push_back(MallTensorDescriptor{
        next_id++, 0, TensorRole::RouterWeights, 4ULL * kMiB, 1.0});

    // 3. Attention QKV/O active slices (12 MiB total, accessed every token)
    for (uint32_t slice = 0; slice < 6; ++slice) {
        tensors.push_back(MallTensorDescriptor{
            next_id++, slice, TensorRole::AttentionQkvO, 2ULL * kMiB, 1.0});
    }

    // 4. Routed experts (128 experts, 3 MiB each = 384 MiB total, Zipfian hotness)
    //    Top 8 ultra-hot experts (24 MiB) fit into remaining 24 MiB of the 48 MiB MALL budget.
    for (uint32_t e = 0; e < 128; ++e) {
        const double prob = (e < 8)
                                ? (0.45 - 0.03 * static_cast<double>(e))
                                : (0.04 / (1.0 + 0.15 * static_cast<double>(e - 8)));
        tensors.push_back(MallTensorDescriptor{
            next_id++, e % 40, TensorRole::RoutedExpert, 3ULL * kMiB, prob});
    }

    // 5. Cold / infrequent large weights (e.g. cold lm_head / embedding tables: 64 MiB)
    tensors.push_back(MallTensorDescriptor{
        next_id++, 0, TensorRole::ColdInfrequentWeight, 64ULL * kMiB, 0.05});

    return tensors;
}

void test_default_off_gates() {
    using namespace strata::core;

    // M1 gate tests: unset / "0" / "true" -> OFF; only "1" -> ON
    set_env_var(kEnvRdna3MallPin, nullptr);
    assert(!is_rdna3_mall_pin_enabled());

    set_env_var(kEnvRdna3MallPin, "0");
    assert(!is_rdna3_mall_pin_enabled());

    set_env_var(kEnvRdna3MallPin, "true");
    assert(!is_rdna3_mall_pin_enabled());

    const auto tensors = build_rx7800xt_decode_tensors();
    Rdna3InfinityCacheExpertPinPlanner planner{};
    const auto off_plan = planner.plan(tensors);
    assert(!off_plan.enabled);
    assert(off_plan.delta_kld == 0.0);
    assert(off_plan.pinned_working_set_bytes == 0);
    assert(std::fabs(off_plan.effective_aggregate_bw_gbs - kRx7800XtGddr6BandwidthGBs) < 1e-9);
    assert(std::fabs(off_plan.mtp_off_decode_speedup - 1.0) < 1e-9);
    for (const auto& a : off_plan.assignments) {
        assert(a.policy == MallCachePolicy::DefaultUnhinted);
        assert(!a.pinned_in_mall);
    }

    set_env_var(kEnvRdna3MallPin, "1");
    assert(is_rdna3_mall_pin_enabled());
    set_env_var(kEnvRdna3MallPin, nullptr);

    // M2 gate tests: unset / "0" / "true" -> OFF; only "1" -> ON
    set_env_var(kEnvOnlineHotsetTracker, nullptr);
    assert(!is_online_hotset_tracker_enabled());

    set_env_var(kEnvOnlineHotsetTracker, "0");
    assert(!is_online_hotset_tracker_enabled());

    set_env_var(kEnvOnlineHotsetTracker, "true");
    assert(!is_online_hotset_tracker_enabled());

    OnlineRouterHotsetTracker off_tracker{};
    assert(!off_tracker.enabled());
    assert(off_tracker.delta_kld() == 0.0);
    assert(off_tracker.total_swaps_executed() == 0);

    set_env_var(kEnvOnlineHotsetTracker, "1");
    assert(is_online_hotset_tracker_enabled());
    set_env_var(kEnvOnlineHotsetTracker, nullptr);

    std::cout << "[PASS] Default OFF env gates verified (M1 & M2, Delta-KLD = 0.0)\n";
}

void test_m1_mall_pinning() {
    using namespace strata::core;

    set_env_var(kEnvRdna3MallPin, "1");
    assert(is_rdna3_mall_pin_enabled());

    const auto tensors = build_rx7800xt_decode_tensors();
    Rdna3InfinityCacheExpertPinPlanner planner{};
    const auto plan = planner.plan(tensors);

    assert(plan.enabled);
    assert(plan.delta_kld == 0.0);
    assert(plan.total_mall_bytes == 64ULL * kMiB);
    assert(plan.mall_pin_budget_bytes == 48ULL * kMiB);
    assert(plan.reserved_activation_kv_bytes == 16ULL * kMiB);
    assert(plan.pinned_working_set_bytes <= 48ULL * kMiB);
    assert(plan.pinned_working_set_bytes == 48ULL * kMiB);  // 8 + 4 + 12 + 24 = 48 MiB exact
    assert(plan.effective_aggregate_bw_gbs > kRx7800XtGddr6BandwidthGBs);
    assert(plan.mtp_off_decode_speedup > 1.0);

    std::size_t shared_pinned = 0;
    std::size_t router_pinned = 0;
    std::size_t attn_pinned = 0;
    std::size_t hot_experts_pinned = 0;
    std::size_t cold_bypassed = 0;

    for (const auto& a : plan.assignments) {
        if (a.role == TensorRole::SharedExpert ||
            a.role == TensorRole::RouterWeights ||
            a.role == TensorRole::AttentionQkvO) {
            assert(a.policy == MallCachePolicy::TemporalMallPin);
            assert(a.flags.glc == 0 && a.flags.slc == 0 && !a.flags.bypass_mall);
            assert(a.pinned_in_mall);
            if (a.role == TensorRole::SharedExpert) ++shared_pinned;
            if (a.role == TensorRole::RouterWeights) ++router_pinned;
            if (a.role == TensorRole::AttentionQkvO) ++attn_pinned;
        } else if (a.role == TensorRole::ColdInfrequentWeight) {
            assert(a.policy == MallCachePolicy::NonTemporalBypass);
            assert(a.flags.slc == 1 && a.flags.bypass_mall);
            assert(!a.pinned_in_mall);
            ++cold_bypassed;
        } else if (a.role == TensorRole::RoutedExpert) {
            if (a.pinned_in_mall) {
                assert(a.policy == MallCachePolicy::TemporalMallPin);
                assert(a.flags.glc == 0 && a.flags.slc == 0);
                ++hot_experts_pinned;
            } else {
                assert(a.policy == MallCachePolicy::NonTemporalBypass);
                assert(a.flags.slc == 1 && a.flags.bypass_mall);
                ++cold_bypassed;
            }
        }
    }

    assert(shared_pinned == 4);
    assert(router_pinned == 1);
    assert(attn_pinned == 6);
    assert(hot_experts_pinned == 8);
    assert(cold_bypassed == 121);  // 120 cold routed experts + 1 cold infrequent tensor

    set_env_var(kEnvRdna3MallPin, nullptr);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] M1 RX 7800 XT MALL Pinning:\n"
              << "  pinned_working_set_mib   = "
              << (static_cast<double>(plan.pinned_working_set_bytes) / static_cast<double>(kMiB))
              << " / "
              << (static_cast<double>(plan.mall_pin_budget_bytes) / static_cast<double>(kMiB))
              << " MiB (reserved_kv_act = "
              << (static_cast<double>(plan.reserved_activation_kv_bytes) / static_cast<double>(kMiB))
              << " MiB)\n"
              << "  pinned_tensors           = " << plan.pinned_tensor_count
              << " (bypassed_SLC1 = " << plan.bypassed_tensor_count << ")\n"
              << "  mall_traffic_fraction    = " << (plan.mall_traffic_fraction * 100.0) << "%\n"
              << "  effective_aggregate_bw   = " << plan.effective_aggregate_bw_gbs
              << " GB/s (baseline = " << plan.baseline_gddr6_bw_gbs << " GB/s, "
              << plan.bandwidth_uplift_ratio << "x)\n"
              << "  mtp_off_decode_speedup   = " << plan.mtp_off_decode_speedup << "x (+"
              << ((plan.mtp_off_decode_speedup - 1.0) * 100.0) << "%)\n"
              << "  delta_kld                = " << plan.delta_kld << "\n";
}

void test_m2_online_hotset_shift_simulation() {
    using namespace strata::core;

    WorkloadShiftSimConfig sim_cfg{};

    // First verify disabled mode executes 0 swaps and matches static pinning identically.
    const auto sim_off = run_two_phase_workload_shift_simulation(sim_cfg, false);
    assert(!sim_off.tracker_enabled);
    assert(sim_off.delta_kld == 0.0);
    assert(sim_off.total_swaps_executed == 0);
    assert(sim_off.max_swaps_observed_per_token == 0);
    assert(std::fabs(sim_off.online_phase2_hit_rate - sim_off.static_phase2_hit_rate) < 1e-12);
    assert(!sim_off.vram_cap_violated);

    // Now verify enabled mode via STRATA_ONLINE_HOTSET_TRACKER=1.
    set_env_var(kEnvOnlineHotsetTracker, "1");
    assert(is_online_hotset_tracker_enabled());
    const auto sim_on =
        run_two_phase_workload_shift_simulation(sim_cfg, is_online_hotset_tracker_enabled());
    set_env_var(kEnvOnlineHotsetTracker, nullptr);

    assert(sim_on.tracker_enabled);
    assert(sim_on.delta_kld == 0.0);
    assert(!sim_on.vram_cap_violated);
    assert(sim_on.peak_vram_mib <= kDefaultSafeVramCapMiB + 1e-6);
    assert(sim_on.decode_stalls == 0);
    assert(sim_on.max_swaps_observed_per_token <= sim_cfg.tracker_config.max_swaps_per_token);
    assert(sim_on.total_swaps_executed > 0);
    assert(sim_on.online_phase2_hit_rate > sim_on.static_phase2_hit_rate + 0.20);
    assert(sim_on.online_phase2_tail_hit_rate > sim_on.static_phase2_tail_hit_rate + 0.50);

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "[PASS] M2 Online Router Hotset Tracker (2-Phase Shift: JP 128t -> Code 128t):\n"
              << "  phase1_hit_rate (static vs online)      = "
              << (sim_on.static_phase1_hit_rate * 100.0) << "% vs "
              << (sim_on.online_phase1_hit_rate * 100.0) << "%\n"
              << "  phase2_avg_hit_rate (static vs online)  = "
              << (sim_on.static_phase2_hit_rate * 100.0) << "% vs "
              << (sim_on.online_phase2_hit_rate * 100.0) << "% (+"
              << sim_on.phase2_hit_rate_gain_pct << " pp)\n"
              << "  phase2_tail32_hit_rate (static vs onl)  = "
              << (sim_on.static_phase2_tail_hit_rate * 100.0) << "% vs "
              << (sim_on.online_phase2_tail_hit_rate * 100.0) << "% (+"
              << sim_on.phase2_tail_recovery_gain_pct << " pp)\n"
              << "  total_async_dma_swaps                   = " << sim_on.total_swaps_executed
              << " (max_swaps/token = " << sim_on.max_swaps_observed_per_token
              << " <= " << sim_cfg.tracker_config.max_swaps_per_token << ")\n"
              << "  peak_vram_mib                           = " << sim_on.peak_vram_mib
              << " / " << kDefaultSafeVramCapMiB << " MiB (cap_violated = "
              << (sim_on.vram_cap_violated ? "true" : "false") << ")\n"
              << "  decode_stalls                           = " << sim_on.decode_stalls << "\n"
              << "  delta_kld                               = " << sim_on.delta_kld << "\n";
}

}  // namespace

int main() {
    test_default_off_gates();
    test_m1_mall_pinning();
    test_m2_online_hotset_shift_simulation();
    std::cout << "ALL WAVE M PACKAGES M1 & M2 TESTS PASSED.\n";
    return 0;
}
