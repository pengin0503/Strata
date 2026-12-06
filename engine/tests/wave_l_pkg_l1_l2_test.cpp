// engine/tests/wave_l_pkg_l1_l2_test.cpp
//
// Wave L Packages L1 & L2 Verification Suite
//   L1: Elastic VRAM Rebalancer (4K/32K/128K/256K/1M, <= 14848 MiB, Delta-KLD = 0.0)
//       + JointKldSpeedOptimizer (PR #16 + K1 + K2 under Gold <= 0.001 & Silver <= 0.005)
//   L2: Qwen4-27B Dense Day-0 Readiness Planner (ZeroKldAsyncPcieStream,
//       GoldDynamicMixedVram 100% VRAM, SilverDynamicMixedVram 100% VRAM + 64K-128K KV)
//   Hard Guard: IQ2 strictly forbidden & rejected in both L1 and L2.

#include "strata/core/elastic_vram_rebalancer.hpp"
#include "strata/core/qwen4_27b_dense_planner.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>

using namespace strata::core;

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

void test_default_off_gates() {
    std::cout << "[TEST 1] Default OFF Env-Var Gates (Delta-KLD = 0.0)\n";

    // Unset -> OFF
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", nullptr);
    set_env_var("STRATA_QWEN4_27B_DENSE_PLANNER", nullptr);
    assert(!elastic_vram_rebalance_enabled());
    assert(!qwen4_27b_dense_planner_enabled());

    // "0" -> OFF
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "0");
    set_env_var("STRATA_QWEN4_27B_DENSE_PLANNER", "0");
    assert(!elastic_vram_rebalance_enabled());
    assert(!qwen4_27b_dense_planner_enabled());

    // Arbitrary non-"1" -> OFF
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "true");
    set_env_var("STRATA_QWEN4_27B_DENSE_PLANNER", "yes");
    assert(!elastic_vram_rebalance_enabled());
    assert(!qwen4_27b_dense_planner_enabled());

    // Verify disabled plans report Delta-KLD = 0.0
    ElasticVramRebalancer reb(ElasticVramConfig::from_env());
    const ElasticVramPlan p1 = reb.plan_for_context(131072u);
    assert(!p1.enabled);
    assert(p1.delta_kld == 0.0);
    assert(p1.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);

    Qwen427BDensePlanner dense(Qwen427BDenseConfig::from_env());
    const Qwen427BDensePlan p2 = dense.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
    assert(!p2.enabled);
    assert(p2.delta_kld == 0.0);
    assert(p2.kld_tier == FixedBaselineKldTier::GoldAutoAccept);

    // "1" -> ON
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "1");
    set_env_var("STRATA_QWEN4_27B_DENSE_PLANNER", "1");
    assert(elastic_vram_rebalance_enabled());
    assert(qwen4_27b_dense_planner_enabled());

    std::cout << "  PASS: Both gates default OFF (unset/\"0\"/non-\"1\"), Delta-KLD=0.0 when OFF, \"1\" enables.\n\n";
}

void test_elastic_vram_rebalancer_4k_to_1m() {
    std::cout << "[TEST 2] Elastic VRAM Rebalancer (4K / 32K / 128K / 256K / 1M tokens, Cap <= 14848 MiB)\n";
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "1");
    ElasticVramRebalancer reb(ElasticVramConfig::from_env());
    assert(reb.config().enabled);

    int prev_experts = 999999;
    double prev_kv = -1.0;

    for (std::uint32_t ctx : kSupportedElasticContextLengths) {
        const ElasticVramPlan p = reb.plan_for_context(ctx);
        assert(p.enabled);
        assert(p.valid);
        assert(!p.host_weight_reload_required);
        assert(p.delta_kld == 0.0);
        assert(p.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        assert(p.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);
        assert(p.host_kv_spill_mib == 0.0);
        assert(p.expert_cache_pool_mib >= reb.config().min_expert_cache_mib);

        // Monotonicity: as context grows, KV pool grows and expert cache shrinks smoothly
        assert(p.kv_cache_pool_mib > prev_kv);
        assert(p.resident_experts < prev_experts);
        prev_kv = p.kv_cache_pool_mib;
        prev_experts = p.resident_experts;

        std::cout << "  ctx=" << std::setw(7) << ctx
                  << " | KV=" << std::fixed << std::setprecision(1) << std::setw(6) << p.kv_cache_pool_mib << " MiB"
                  << " | ExpertPool=" << std::setw(7) << p.expert_cache_pool_mib << " MiB"
                  << " (" << std::setw(4) << p.resident_experts << "/" << p.total_experts << ")"
                  << " | PeakVRAM=" << std::setw(7) << p.peak_vram_mib << " MiB"
                  << " | Reload=" << (p.host_weight_reload_required ? "YES" : "NO")
                  << " | dKLD=" << std::setprecision(6) << p.delta_kld << "\n";
    }

    // Verify bidirectional transition (4K -> 1M evicts, 1M -> 32K reclaims) with zero host reload
    const ElasticRebalanceTransition grow = reb.compute_transition(4096u, 1048576u);
    assert(!grow.host_weight_reload_required);
    assert(grow.experts_evicted > 0 && grow.experts_reclaimed == 0);
    assert(grow.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);
    assert(grow.delta_kld == 0.0);

    const ElasticRebalanceTransition shrink = reb.compute_transition(1048576u, 32768u);
    assert(!shrink.host_weight_reload_required);
    assert(shrink.experts_reclaimed > 0 && shrink.experts_evicted == 0);
    assert(shrink.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);
    assert(shrink.delta_kld == 0.0);

    std::cout << "  Transition 4K->1M: evicted=" << grow.experts_evicted
              << " experts, reload=NO | 1M->32K: reclaimed=" << shrink.experts_reclaimed
              << " experts, reload=NO\n  PASS\n\n";
}

void test_joint_kld_speed_optimizer() {
    std::cout << "[TEST 3] JointKldSpeedOptimizer (PR #16 + K1 + K2 under Gold <= 0.001 & Silver <= 0.005)\n";
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "1");
    JointKldSpeedOptimizer opt(ElasticVramConfig::from_env());

    // Gold budget (<= 0.001) across all 5 context lengths (4K..1M) with IQ3_M
    std::cout << "  --- Gold Budget (<= 0.001, IQ3_M) ---\n";
    for (std::uint32_t ctx : kSupportedElasticContextLengths) {
        JointOptimizerRequest req;
        req.context_tokens = ctx;
        req.kld_budget = kFixedBaselineKldGoldCap;
        req.requested_cold_quant = JointColdQuantFormat::IQ3_M;

        const JointOptimizerResult r = opt.optimize(req);
        assert(r.valid);
        assert(!r.iq2_rejected);
        assert(r.vram_cap_satisfied);
        assert(r.kld_budget_satisfied);
        assert(r.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);
        assert(r.total_delta_kld <= kFixedBaselineKldGoldCap + 1e-12);
        assert(r.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        assert(r.joint_tok_s > r.baseline_tok_s);
        assert(r.pr16_delta_kld == 0.0);
        assert(std::abs(r.k1_delta_kld - kWaveLK1MeasuredDeltaKld) < 1e-12);

        std::cout << "  ctx=" << std::setw(7) << ctx
                  << " | PeakVRAM=" << std::fixed << std::setprecision(1) << std::setw(7) << r.peak_vram_mib << " MiB"
                  << " | Res=" << std::setw(4) << r.total_vram_resident_experts
                  << " (hot=" << r.hot_full_precision_experts << ",cold=" << r.cold_quant_vram_experts << ")"
                  << " | dKLD=" << std::setprecision(6) << r.total_delta_kld
                  << " [" << fixed_baseline_kld_tier_name(r.kld_tier) << "]"
                  << " | Base=" << std::setprecision(2) << r.baseline_tok_s
                  << " -> Joint=" << r.joint_tok_s << " tok/s (" << r.speedup_vs_baseline << "x)\n";
    }

    // Silver budget (<= 0.005) across 128K & 1M with IQ3_S
    std::cout << "  --- Silver Budget (<= 0.005, IQ3_S) ---\n";
    for (std::uint32_t ctx : {131072u, 1048576u}) {
        JointOptimizerRequest req;
        req.context_tokens = ctx;
        req.kld_budget = kFixedBaselineKldSilverCap;
        req.requested_cold_quant = JointColdQuantFormat::IQ3_S;

        const JointOptimizerResult r = opt.optimize(req);
        assert(r.valid);
        assert(!r.iq2_rejected);
        assert(r.vram_cap_satisfied);
        assert(r.kld_budget_satisfied);
        assert(r.peak_vram_mib <= kWaveLRx7800XtSafeHipCapMiB + 1e-6);
        assert(r.total_delta_kld <= kFixedBaselineKldSilverCap + 1e-12);
        assert(r.kld_tier != FixedBaselineKldTier::Reject);
        assert(r.joint_tok_s > r.baseline_tok_s);

        std::cout << "  ctx=" << std::setw(7) << ctx
                  << " | PeakVRAM=" << std::fixed << std::setprecision(1) << std::setw(7) << r.peak_vram_mib << " MiB"
                  << " | Res=" << std::setw(4) << r.total_vram_resident_experts
                  << " (hot=" << r.hot_full_precision_experts << ",cold=" << r.cold_quant_vram_experts << ")"
                  << " | dKLD=" << std::setprecision(6) << r.total_delta_kld
                  << " [" << fixed_baseline_kld_tier_name(r.kld_tier) << "]"
                  << " | Base=" << std::setprecision(2) << r.baseline_tok_s
                  << " -> Joint=" << r.joint_tok_s << " tok/s (" << r.speedup_vs_baseline << "x)\n";
    }

    // IQ2 Hard Guard in L1 JointKldSpeedOptimizer
    JointOptimizerRequest iq2_req;
    iq2_req.context_tokens = 32768u;
    iq2_req.kld_budget = kFixedBaselineKldSilverCap;
    iq2_req.requested_cold_quant = JointColdQuantFormat::IQ2_Forbidden;
    const JointOptimizerResult iq2_res = opt.optimize(iq2_req);
    assert(!iq2_res.valid);
    assert(iq2_res.iq2_rejected);
    assert(iq2_res.kld_tier == FixedBaselineKldTier::Reject);
    std::cout << "  L1 IQ2 Guard: iq2_rejected=" << (iq2_res.iq2_rejected ? "TRUE" : "FALSE")
              << ", tier=" << fixed_baseline_kld_tier_name(iq2_res.kld_tier) << "\n  PASS\n\n";
}

void test_qwen4_27b_dense_planner() {
    std::cout << "[TEST 4] Qwen4-27B Dense Day-0 Readiness Planner (3 Modes + IQ2 Guard)\n";
    set_env_var("STRATA_QWEN4_27B_DENSE_PLANNER", "1");
    Qwen427BDensePlanner planner(Qwen427BDenseConfig::from_env());
    assert(planner.config().enabled);

    // Verify Fixed-Baseline Q4_K ~ 16.37 GB
    const double base_gb = planner.config().fixed_baseline_q4k_gb();
    assert(std::abs(base_gb - 16.36875) < 0.01);
    std::cout << "  Fixed-Baseline Q4_K (4.85 bpw): " << std::fixed << std::setprecision(2)
              << base_gb << " GB (" << planner.config().fixed_baseline_q4k_mib() << " MiB)\n";

    // Mode 1: ZeroKldAsyncPcieStream (Delta-KLD = 0.0, Gold)
    const Qwen427BDensePlan m1 = planner.plan(Qwen427BDenseMode::ZeroKldAsyncPcieStream, 32768u);
    assert(m1.valid);
    assert(!m1.iq2_rejected);
    assert(!m1.fully_vram_resident);
    assert(m1.vram_pinned_layers > 0 && m1.pcie_streamed_layers > 0);
    assert(m1.vram_pinned_layers + m1.pcie_streamed_layers == 64);
    assert(m1.peak_vram_mib <= kQwen427BDenseSafeHipCapMiB + 1e-6);
    assert(m1.delta_kld == 0.0);
    assert(m1.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    assert(m1.pcie_bottlenecked);

    std::cout << "  Mode 1 [" << qwen4_27b_dense_mode_name(m1.mode) << "]"
              << " | Pinned=" << m1.vram_pinned_layers << "/64"
              << " | PCIeStream=" << m1.pcie_streamed_layers << "L (" << std::setprecision(1) << m1.weights_pcie_stream_mib << " MiB)"
              << " | PeakVRAM=" << m1.peak_vram_mib << " MiB"
              << " | dKLD=" << std::setprecision(5) << m1.delta_kld << " [" << fixed_baseline_kld_tier_name(m1.kld_tier) << "]"
              << " | Decode=" << std::setprecision(2) << m1.estimated_decode_tok_s << " tok/s\n";

    // Mode 2: GoldDynamicMixedVram (Delta-KLD <= 0.001, Gold, 100% VRAM resident)
    const Qwen427BDensePlan m2 = planner.plan(Qwen427BDenseMode::GoldDynamicMixedVram, 32768u);
    assert(m2.valid);
    assert(!m2.iq2_rejected);
    assert(m2.fully_vram_resident);
    assert(m2.vram_pinned_layers == 64 && m2.pcie_streamed_layers == 0);
    assert(m2.middle_ffn_quant == DenseQuantFormat::IQ3_M);
    assert(m2.peak_vram_mib <= kQwen427BDenseSafeHipCapMiB + 1e-6);
    assert(m2.delta_kld > 0.0 && m2.delta_kld <= kFixedBaselineKldGoldCap);
    assert(m2.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    assert(!m2.pcie_bottlenecked);
    assert(m2.estimated_decode_tok_s > m1.estimated_decode_tok_s * 2.0);

    std::cout << "  Mode 2 [" << qwen4_27b_dense_mode_name(m2.mode) << "]"
              << " | VRAM=100% (64/64)"
              << " | MidFFN=" << dense_quant_format_name(m2.middle_ffn_quant)
              << " | PeakVRAM=" << std::setprecision(1) << m2.peak_vram_mib << " MiB"
              << " | MaxKV=" << m2.max_kv_headroom_mib << " MiB (" << (m2.max_vram_context_tokens / 1024u) << "K)"
              << " | dKLD=" << std::setprecision(5) << m2.delta_kld << " [" << fixed_baseline_kld_tier_name(m2.kld_tier) << "]"
              << " | Decode=" << std::setprecision(2) << m2.estimated_decode_tok_s << " tok/s\n";

    // Mode 3: SilverDynamicMixedVram (0.001 < Delta-KLD <= 0.005, Silver, 100% VRAM + 64K-128K KV)
    const Qwen427BDensePlan m3 = planner.plan(Qwen427BDenseMode::SilverDynamicMixedVram, 131072u);
    assert(m3.valid);
    assert(!m3.iq2_rejected);
    assert(m3.fully_vram_resident);
    assert(m3.vram_pinned_layers == 64 && m3.pcie_streamed_layers == 0);
    assert(m3.middle_ffn_quant == DenseQuantFormat::IQ3_S);
    assert(m3.peak_vram_mib <= kQwen427BDenseSafeHipCapMiB + 1e-6);
    assert(m3.max_kv_headroom_mib > m2.max_kv_headroom_mib);
    assert(m3.max_vram_context_tokens >= 65536u);
    assert(m3.max_vram_context_tokens >= 131072u);
    assert(m3.delta_kld > kFixedBaselineKldGoldCap && m3.delta_kld <= kFixedBaselineKldSilverCap);
    assert(m3.kld_tier == FixedBaselineKldTier::SilverAcceptable);
    assert(!m3.pcie_bottlenecked);
    assert(m3.estimated_decode_tok_s > m2.estimated_decode_tok_s);

    std::cout << "  Mode 3 [" << qwen4_27b_dense_mode_name(m3.mode) << "]"
              << " | VRAM=100% (64/64)"
              << " | MidFFN=" << dense_quant_format_name(m3.middle_ffn_quant)
              << " | PeakVRAM=" << std::setprecision(1) << m3.peak_vram_mib << " MiB"
              << " | MaxKV=" << m3.max_kv_headroom_mib << " MiB (" << (m3.max_vram_context_tokens / 1024u) << "K)"
              << " | dKLD=" << std::setprecision(5) << m3.delta_kld << " [" << fixed_baseline_kld_tier_name(m3.kld_tier) << "]"
              << " | Decode=" << std::setprecision(2) << m3.estimated_decode_tok_s << " tok/s\n";

    // IQ2 Hard Guard in L2 Qwen427BDensePlanner
    const Qwen427BDensePlan iq2 = planner.plan(
        Qwen427BDenseMode::SilverDynamicMixedVram, 65536u, DenseQuantFormat::IQ2_Forbidden, true);
    assert(!iq2.valid);
    assert(iq2.iq2_rejected);
    assert(iq2.kld_tier == FixedBaselineKldTier::Reject);
    std::cout << "  L2 IQ2 Guard: iq2_rejected=" << (iq2.iq2_rejected ? "TRUE" : "FALSE")
              << ", tier=" << fixed_baseline_kld_tier_name(iq2.kld_tier) << "\n  PASS\n\n";
}

}  // namespace

int main() {
    std::cout << "=== Wave L Packages L1 & L2 Verification (RX 7800 XT 14848 MiB Safe HIP Cap) ===\n\n";
    test_default_off_gates();
    test_elastic_vram_rebalancer_4k_to_1m();
    test_joint_kld_speed_optimizer();
    test_qwen4_27b_dense_planner();
    std::cout << "ALL WAVE L PKG L1 & L2 TESTS PASSED (EXIT 0)\n";
    return 0;
}
