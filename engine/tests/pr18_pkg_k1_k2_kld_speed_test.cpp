// engine/tests/pr18_pkg_k1_k2_kld_speed_test.cpp
//
// Verification suite for PR #18 Packages K1 & K2:
//   - Package K1: Cold-Miss-Only Dynamic Top-K Pruning (STRATA_COLD_DYNAMIC_TOPK)
//   - Package K2: Hot-Untouched Mixed-Precision Cold-Expert Planner (STRATA_MIXED_COLD_QUANT)
// Target: RX 7800 XT (gfx1101, Safe HIP Cap 14848 MiB) + Qwen4-35B-A3B

#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/mixed_cold_quant_planner.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& msg) {
    if (!condition) {
        throw std::runtime_error("ASSERTION FAILED: " + msg);
    }
}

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

void test_default_off_gates() {
    using namespace strata::core;

    // 1. Unset -> OFF, Delta-KLD = 0.0
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", nullptr);
    set_env_var("STRATA_MIXED_COLD_QUANT", nullptr);
    require(!cold_dynamic_topk_enabled(), "STRATA_COLD_DYNAMIC_TOPK must default OFF when unset");
    require(!mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT must default OFF when unset");

    const ColdDynamicTopKConfig k1_unset = ColdDynamicTopKConfig::from_env();
    require(!k1_unset.enabled, "K1 config must be disabled when unset");
    require(k1_unset.delta_kld_when_disabled == 0.0, "K1 disabled Delta-KLD must be 0.0");

    Qwen4ColdPruningSimConfig sim_off;
    sim_off.pruning_cfg = k1_unset;
    const Qwen4ColdPruningSimReport sim_off_rep = simulate_qwen4_40layer_cold_pruning(sim_off);
    require(sim_off_rep.delta_kld_vs_fixed_baseline == 0.0, "K1 OFF sim Delta-KLD must be 0.0");
    require(sim_off_rep.cold_misses_eliminated == 0, "K1 OFF must eliminate 0 cold misses");

    const MixedColdQuantConfig k2_unset = MixedColdQuantConfig::from_env();
    require(!k2_unset.enabled, "K2 config must be disabled when unset");
    const MixedColdQuantPlan plan_off = plan_mixed_cold_quant(k2_unset);
    require(plan_off.estimated_delta_kld == 0.0, "K2 OFF Delta-KLD must be 0.0");
    require(plan_off.extra_vram_experts_gained == 0, "K2 OFF must gain 0 extra experts");

    // 2. "0" -> OFF
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", "0");
    set_env_var("STRATA_MIXED_COLD_QUANT", "0");
    require(!cold_dynamic_topk_enabled(), "STRATA_COLD_DYNAMIC_TOPK=0 must be OFF");
    require(!mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT=0 must be OFF");

    // 3. "1" -> ON
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", "1");
    set_env_var("STRATA_MIXED_COLD_QUANT", "1");
    require(cold_dynamic_topk_enabled(), "STRATA_COLD_DYNAMIC_TOPK=1 must be ON");
    require(mixed_cold_quant_enabled(), "STRATA_MIXED_COLD_QUANT=1 must be ON");

    // Restore clean unset state
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", nullptr);
    set_env_var("STRATA_MIXED_COLD_QUANT", nullptr);

    std::cout << "[PASS] Default OFF env-var gates (STRATA_COLD_DYNAMIC_TOPK & STRATA_MIXED_COLD_QUANT, Delta-KLD = 0.0)\n";
}

void test_kld_tier_classifier() {
    using namespace strata::core;

    require(classify_fixed_baseline_kld(0.0008) == FixedBaselineKldTier::GoldAutoAccept,
            "0.0008 must classify as GoldAutoAccept");
    require(classify_fixed_baseline_kld(0.0010) == FixedBaselineKldTier::GoldAutoAccept,
            "0.0010 boundary must classify as GoldAutoAccept");
    require(classify_fixed_baseline_kld(0.0032) == FixedBaselineKldTier::SilverAcceptable,
            "0.0032 must classify as SilverAcceptable");
    require(classify_fixed_baseline_kld(0.0050) == FixedBaselineKldTier::SilverAcceptable,
            "0.0050 boundary must classify as SilverAcceptable");
    require(classify_fixed_baseline_kld(0.0080) == FixedBaselineKldTier::Reject,
            "0.0080 must classify as Reject");
    require(classify_fixed_baseline_kld(std::numeric_limits<double>::quiet_NaN()) ==
                FixedBaselineKldTier::Reject,
            "NaN must classify as Reject");

    std::cout << "[PASS] Fixed-Baseline KLD Tier Classifier (0.0008->GoldAutoAccept, 0.0032->SilverAcceptable, 0.008->Reject)\n";
}

void test_hot_preservation_and_renormalization() {
    using namespace strata::core;

    ColdDynamicTopKConfig cfg;
    cfg.enabled = true;
    cfg.max_cold_drops = 2;
    cfg.min_active_experts = 6;
    cfg.weight_threshold = 0.025;

    // Include a VRAM-hot expert with weight 0.010 (< 0.025) to prove hot experts are NEVER pruned,
    // plus 3 cold experts below threshold (only 2 may be dropped due to max_cold_drops=2 & min_active=6).
    const std::vector<RoutedExpertCandidate> candidates = {
        {10, 0.340, true},   // hot
        {22, 0.240, true},   // hot
        {35, 0.175, false},  // cold above threshold
        {41, 0.120, true},   // hot
        {57, 0.065, false},  // cold above threshold
        {63, 0.010, true},   // hot BELOW threshold -> MUST BE PRESERVED!
        {78, 0.022, false},  // cold below threshold -> eligible
        {91, 0.014, false},  // cold below threshold -> eligible (smallest cold)
        // Wait: top-8 exact
    };

    const ColdDynamicTopKResult res = prune_cold_tail_experts(candidates, cfg);
    require(res.input_hot_count == 4, "Expected 4 input hot experts");
    require(res.kept_hot_count == 4, "100% of VRAM-resident hot experts must be preserved");
    require(res.dropped_cold_count == 2, "Expected 2 cold tail experts dropped");
    require(res.kept_experts.size() == 6, "Remaining active experts must be 6 (>= min_active_experts)");
    require(std::fabs(res.renormalized_weight_sum - 1.0) < 1e-12,
            "Renormalized weights must sum to 1.0");

    // Verify expert 63 (hot, weight 0.010) survived
    bool hot_low_weight_survived = false;
    for (const auto& e : res.kept_experts) {
        if (e.expert_id == 63 && e.is_vram_hot) {
            hot_low_weight_survived = true;
        }
    }
    require(hot_low_weight_survived, "Low-weight VRAM-hot expert #63 must survive pruning");

    std::cout << "[PASS] Cold-Miss-Only Pruning unit invariants (hot=4/4 preserved, dropped_cold=2, sum="
              << std::fixed << std::setprecision(12) << res.renormalized_weight_sum << ")\n";
}

void test_qwen4_40layer_simulation() {
    using namespace strata::core;

    Qwen4ColdPruningSimConfig sim_cfg;
    sim_cfg.num_layers = 40;
    sim_cfg.num_tokens = 64;
    sim_cfg.pruning_cfg.enabled = true;
    sim_cfg.pruning_cfg.max_cold_drops = 2;
    sim_cfg.pruning_cfg.min_active_experts = 6;
    sim_cfg.pruning_cfg.weight_threshold = 0.025;

    const Qwen4ColdPruningSimReport rep = simulate_qwen4_40layer_cold_pruning(sim_cfg);
    require(rep.layers_simulated == 40, "Must simulate 40 Qwen4 layers");
    require(rep.total_hot_experts_preserved == rep.total_hot_experts_seen,
            "40-layer sim must preserve 100% of hot experts");
    require(rep.cold_misses_eliminated > 0, "Must eliminate > 0 cold misses");
    require(rep.cold_miss_reduction_pct > 15.0, "Cold-miss reduction should exceed 15%");
    require(rep.estimated_ms_per_tok_saved > 0.0, "Must save > 0 ms/tok");
    require(rep.kld_tier == FixedBaselineKldTier::GoldAutoAccept ||
                rep.kld_tier == FixedBaselineKldTier::SilverAcceptable,
            "40-layer cold-only pruning must stay within Gold/Silver KLD tier");

    std::cout << "[PASS] Package K1 40-Layer Qwen4 Simulation: "
              << "hot_preserved=" << rep.total_hot_experts_preserved << "/"
              << rep.total_hot_experts_seen
              << ", cold_miss_reduction=" << std::fixed << std::setprecision(2)
              << rep.cold_miss_reduction_pct << "%"
              << ", saved=" << std::setprecision(3) << rep.estimated_ms_per_tok_saved << " ms/tok"
              << ", Delta-KLD=" << std::setprecision(6) << rep.delta_kld_vs_fixed_baseline
              << " (" << fixed_baseline_kld_tier_name(rep.kld_tier) << ")\n";
}

void test_mixed_cold_quant_planner() {
    using namespace strata::core;

    // 1. Gold-target plan: Hot-untouched (25%) + IQ3_M (3.70 bpw) cold tail
    MixedColdQuantConfig gold_cfg;
    gold_cfg.enabled = true;
    gold_cfg.cold_tail_format = ExpertQuantFormat::IQ3_M;
    gold_cfg.kld_budget = kFixedBaselineKldGoldCap;

    const MixedColdQuantPlan gold_plan = plan_mixed_cold_quant(gold_cfg);
    require(gold_plan.plan_valid, "Gold IQ3_M plan must be valid");
    require(gold_plan.attention_full_precision && gold_plan.shared_expert_full_precision &&
                gold_plan.gdn_full_precision,
            "Attention, Shared Expert, and GDN must remain full precision");
    require(gold_plan.total_vram_mib <= kRx7800XtSafeHipCapMiB,
            "Gold plan VRAM must be <= 14848 MiB");
    require(gold_plan.extra_vram_experts_pct > 15.0,
            "Gold IQ3_M plan must gain > 15% extra VRAM-resident experts");
    require(gold_plan.kld_tier == FixedBaselineKldTier::GoldAutoAccept,
            "Gold IQ3_M plan must achieve GoldAutoAccept (<= 0.001)");
    require(gold_plan.hit_rate_uplift > 0.0, "Gold plan must increase VRAM hit rate");
    require(gold_plan.mtp_off_tok_s_uplift_pct > 0.0, "Gold plan must increase MTP-off tok/s");

    // 2. Silver-cap plan: Hot-untouched (25%) + IQ3_S (3.50 bpw) cold tail
    MixedColdQuantConfig silver_cfg;
    silver_cfg.enabled = true;
    silver_cfg.cold_tail_format = ExpertQuantFormat::IQ3_S;
    silver_cfg.kld_budget = kFixedBaselineKldSilverCap;

    const MixedColdQuantPlan silver_plan = plan_mixed_cold_quant(silver_cfg);
    require(silver_plan.plan_valid, "Silver IQ3_S plan must be valid");
    require(silver_plan.total_vram_mib <= kRx7800XtSafeHipCapMiB,
            "Silver plan VRAM must be <= 14848 MiB");
    require(silver_plan.extra_vram_experts_pct > gold_plan.extra_vram_experts_pct,
            "Silver IQ3_S plan should gain more VRAM experts than IQ3_M");
    require(silver_plan.kld_tier == FixedBaselineKldTier::SilverAcceptable ||
                silver_plan.kld_tier == FixedBaselineKldTier::GoldAutoAccept,
            "Silver IQ3_S plan must stay within Gold/Silver KLD cap");

    // 3. IQ2 must be strictly blocked/rejected
    require(!is_cold_quant_format_allowed(ExpertQuantFormat::IQ2_Forbidden),
            "IQ2 must never be allowed");
    MixedColdQuantConfig iq2_cfg;
    iq2_cfg.enabled = true;
    iq2_cfg.cold_tail_format = ExpertQuantFormat::IQ2_Forbidden;
    iq2_cfg.kld_budget = kFixedBaselineKldSilverCap;
    const MixedColdQuantPlan iq2_plan = plan_mixed_cold_quant(iq2_cfg);
    require(!iq2_plan.plan_valid && iq2_plan.kld_tier == FixedBaselineKldTier::Reject,
            "IQ2 plan must be rejected");

    std::cout << "[PASS] Package K2 Gold Plan (IQ3_M 3.70bpw): "
              << "VRAM=" << std::fixed << std::setprecision(1) << gold_plan.total_vram_mib
              << "/" << kRx7800XtSafeHipCapMiB << " MiB"
              << ", experts=" << gold_plan.baseline_vram_experts << "->"
              << gold_plan.planned_vram_experts << " (+" << std::setprecision(2)
              << gold_plan.extra_vram_experts_pct << "%)"
              << ", hit_rate=" << std::setprecision(2) << (gold_plan.baseline_hit_rate * 100.0)
              << "%->" << (gold_plan.planned_hit_rate * 100.0) << "%"
              << ", Delta-KLD=" << std::setprecision(6) << gold_plan.estimated_delta_kld
              << " (" << fixed_baseline_kld_tier_name(gold_plan.kld_tier) << ")"
              << ", MTP-off=" << std::setprecision(2) << gold_plan.baseline_mtp_off_tok_s
              << "->" << gold_plan.projected_mtp_off_tok_s << " tok/s (+"
              << gold_plan.mtp_off_tok_s_uplift_pct << "%)\n";

    std::cout << "[PASS] Package K2 Silver Plan (IQ3_S 3.50bpw): "
              << "VRAM=" << std::fixed << std::setprecision(1) << silver_plan.total_vram_mib
              << "/" << kRx7800XtSafeHipCapMiB << " MiB"
              << ", experts=" << silver_plan.baseline_vram_experts << "->"
              << silver_plan.planned_vram_experts << " (+" << std::setprecision(2)
              << silver_plan.extra_vram_experts_pct << "%)"
              << ", hit_rate=" << std::setprecision(2) << (silver_plan.baseline_hit_rate * 100.0)
              << "%->" << (silver_plan.planned_hit_rate * 100.0) << "%"
              << ", Delta-KLD=" << std::setprecision(6) << silver_plan.estimated_delta_kld
              << " (" << fixed_baseline_kld_tier_name(silver_plan.kld_tier) << ")"
              << ", MTP-off=" << std::setprecision(2) << silver_plan.baseline_mtp_off_tok_s
              << "->" << silver_plan.projected_mtp_off_tok_s << " tok/s (+"
              << silver_plan.mtp_off_tok_s_uplift_pct << "%)\n";

    std::cout << "[PASS] Package K2 IQ2 Guard: IQ2_Forbidden strictly rejected (tier="
              << fixed_baseline_kld_tier_name(iq2_plan.kld_tier) << ")\n";
}

}  // namespace

int main() {
    try {
        test_default_off_gates();
        test_kld_tier_classifier();
        test_hot_preservation_and_renormalization();
        test_qwen4_40layer_simulation();
        test_mixed_cold_quant_planner();
        std::cout << "ALL PR18 PACKAGES K1 & K2 TESTS PASSED.\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
