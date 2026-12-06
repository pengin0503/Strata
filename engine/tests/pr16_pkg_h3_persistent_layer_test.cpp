// engine/tests/pr16_pkg_h3_persistent_layer_test.cpp
//
// Verification suite for PR #16 Package H3:
// RDNA3 (gfx1101) Persistent Layer Megakernel Contract & Producer-Consumer Stage Ring.

#include "strata/kernels/gfx11_persistent_layer.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>

namespace {

using namespace strata::kernels;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] line " << line << ": " << expr << "\n";
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_default_off_opt_in() {
    ::unsetenv(kEnvGfx11PersistentLayer);
    CHECK(!is_gfx11_persistent_layer_enabled());

    PersistentSimulationConfig cfg{};
    cfg.force_enable = false;
    const PersistentSimulationResult off_res = simulate_persistent_layer_pipeline(cfg);
    CHECK(!off_res.enabled);
    CHECK(off_res.bit_exact);
    CHECK(off_res.delta_kld == 0.0);

    ::setenv(kEnvGfx11PersistentLayer, "0", 1);
    CHECK(!is_gfx11_persistent_layer_enabled());

    ::setenv(kEnvGfx11PersistentLayer, "1", 1);
    CHECK(is_gfx11_persistent_layer_enabled());

    // Restore clean default-OFF state.
    ::unsetenv(kEnvGfx11PersistentLayer);
    CHECK(!is_gfx11_persistent_layer_enabled());

    std::cout << "[PASS] (a) Default OFF opt-in gate: STRATA_GFX11_PERSISTENT_LAYER unset -> disabled, delta_kld="
              << std::fixed << std::setprecision(6) << off_res.delta_kld << "\n";
}

void test_arch_schedule_and_ring_transitions() {
    // 1. RX 7800 XT (gfx1101, 60 CUs / 30 WGPs) schedule verification.
    const PersistentLayerSchedule rx7800xt = build_persistent_layer_schedule("gfx1101", 60u);
    CHECK(rx7800xt.is_valid());
    CHECK(rx7800xt.n_cus == 60u);
    CHECK(rx7800xt.n_wgps == 30u);
    CHECK(rx7800xt.total_assigned_wgps() == 30u);
    CHECK(rx7800xt.wgps_for(PersistentStage::RMSNorm) == 2u);
    CHECK(rx7800xt.wgps_for(PersistentStage::GDN_QSA) == 8u);
    CHECK(rx7800xt.wgps_for(PersistentStage::Router) == 2u);
    CHECK(rx7800xt.wgps_for(PersistentStage::ResidentMoE) == 16u);
    CHECK(rx7800xt.wgps_for(PersistentStage::Combine) == 2u);

    // Feature-suffixed gfx1101 string should also be accepted.
    const PersistentLayerSchedule rx7800xt_suffix =
        build_persistent_layer_schedule("gfx1101:sramecc-:xnack-", 60u);
    CHECK(rx7800xt_suffix.is_valid());

    // 2. Invalid architectures must be rejected.
    CHECK(!is_gfx1101_arch("gfx906"));
    CHECK(!is_gfx1101_arch("gfx1030"));
    CHECK(!is_gfx1101_arch("gfx1100"));
    CHECK(!is_gfx1101_arch("gfx1102"));
    CHECK(!is_gfx1101_arch("gfx1201"));
    CHECK(!is_gfx1101_arch(nullptr));
    CHECK(!build_persistent_layer_schedule("gfx906", 60u).is_valid());
    CHECK(!build_persistent_layer_schedule("gfx1030", 60u).is_valid());

    // 3. 64-bit (seq_tag, done_wgps) pack/unpack round-trip check.
    constexpr std::uint32_t kTestSeq = 0x12345678u;
    constexpr std::uint32_t kTestWgps = 30u;
    constexpr std::uint64_t kPacked = PersistentStageSignal::pack(kTestSeq, kTestWgps);
    CHECK(PersistentStageSignal::unpack_seq_tag(kPacked) == kTestSeq);
    CHECK(PersistentStageSignal::unpack_done_wgps(kPacked) == kTestWgps);
    CHECK(PersistentStageSignal::pack(1u, 30u) < PersistentStageSignal::pack(2u, 1u));

    // 4. Full 40 layers x 10 tokens producer-consumer stage ring simulation.
    ::setenv(kEnvGfx11PersistentLayer, "1", 1);
    PersistentSimulationConfig sim_cfg{};
    sim_cfg.gcn_arch_name = "gfx1101";
    sim_cfg.n_cus = 60u;
    sim_cfg.n_layers = 40u;
    sim_cfg.n_tokens = 10u;
    sim_cfg.force_enable = false;  // driven by env var
    const PersistentSimulationResult sim = simulate_persistent_layer_pipeline(sim_cfg);
    ::unsetenv(kEnvGfx11PersistentLayer);

    CHECK(sim.enabled);
    CHECK(sim.schedule_valid);
    CHECK(sim.n_cus == 60u);
    CHECK(sim.n_wgps == 30u);
    CHECK(sim.deadlocks == 0u);
    CHECK(sim.monotonic_violations == 0u);
    CHECK(sim.total_stage_transitions == 40ull * 10ull * 5ull);
    CHECK(sim.total_wgp_signals == 40ull * 10ull * 30ull);
    CHECK(sim.bit_exact);
    CHECK(sim.delta_kld == 0.0);
    CHECK(sim.final_checksum_standard == sim.final_checksum_persistent);

    std::cout << "[PASS] (b) gfx1101 schedule (30 WGPs / 60 CUs: "
              << rx7800xt.wgps_for(PersistentStage::RMSNorm) << "+"
              << rx7800xt.wgps_for(PersistentStage::GDN_QSA) << "+"
              << rx7800xt.wgps_for(PersistentStage::Router) << "+"
              << rx7800xt.wgps_for(PersistentStage::ResidentMoE) << "+"
              << rx7800xt.wgps_for(PersistentStage::Combine)
              << "), rejected gfx906/gfx1030, 40L x 10tok transitions="
              << sim.total_stage_transitions
              << ", wgp_signals=" << sim.total_wgp_signals
              << ", deadlocks=" << sim.deadlocks
              << ", monotonic_violations=" << sim.monotonic_violations
              << ", bit_exact=" << (sim.bit_exact ? "true" : "false")
              << ", checksum=0x" << std::hex << sim.final_checksum_persistent << std::dec << "\n";
}

void test_launch_overhead_savings() {
    PersistentSimulationConfig cfg{};
    cfg.gcn_arch_name = "gfx1101";
    cfg.n_cus = 60u;
    cfg.n_layers = 40u;
    cfg.n_tokens = 10u;
    cfg.standard_launches_per_layer = 12u;
    cfg.standard_launch_overhead_us = 4.5;
    cfg.persistent_launch_overhead_us = 1.7;
    cfg.force_enable = true;

    const PersistentSimulationResult res = simulate_persistent_layer_pipeline(cfg);

    CHECK(res.standard_launches_per_token == 480u);
    CHECK(res.persistent_launches_per_token == 40u);
    CHECK(std::fabs(res.standard_overhead_per_token_ms - 2.160) < 1e-9);
    CHECK(std::fabs(res.persistent_overhead_per_token_ms - 0.068) < 1e-9);
    CHECK(std::fabs(res.saved_overhead_per_token_ms - 2.092) < 1e-9);
    CHECK(res.launch_overhead_reduction_pct > 96.85 && res.launch_overhead_reduction_pct < 96.86);

    std::cout << "[PASS] (c) Launch-overhead savings (40 layers): "
              << res.standard_launches_per_token << " launches @ 4.5 us = "
              << std::fixed << std::setprecision(3) << res.standard_overhead_per_token_ms
              << " ms/tok -> " << res.persistent_launches_per_token << " persistent launches @ 1.7 us = "
              << res.persistent_overhead_per_token_ms << " ms/tok, saved="
              << res.saved_overhead_per_token_ms << " ms/tok ("
              << std::setprecision(2) << res.launch_overhead_reduction_pct << "% reduction)\n";
}

}  // namespace

int main() {
    test_default_off_opt_in();
    test_arch_schedule_and_ring_transitions();
    test_launch_overhead_savings();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "ALL PR #16 PACKAGE H3 TESTS PASSED (0 failures, delta_kld=0.0)\n";
    return 0;
}
