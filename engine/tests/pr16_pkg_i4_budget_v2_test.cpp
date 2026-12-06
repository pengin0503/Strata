// engine/tests/pr16_pkg_i4_budget_v2_test.cpp
// Verification test suite for PR #16 Wave 2 Package I4:
//   (a) Default OFF env gating (STRATA_BOTTLENECK_TELEMETRY unset / "0" -> disabled, "1" -> enabled; Delta-KLD = 0.0).
//   (b) Exact additive accounting (abs(sum_components - total_ms) < 1e-9) and dominant bottleneck
//       classification across all 5 synthetic edge cases.
//   (c) Strict monotonic latency reduction across Stages 0 -> 5 for both Japanese and Code workloads,
//       plus baseline & 100%-VRAM roofline sanity checks and full cumulative ladder printout.

#include "strata/core/bottleneck_budget_v2.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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

void assert_additive_invariant(const strata::core::StageBudgetV2Report& r) {
    const double sum = r.gddr6_read_ms + r.cpu_miss_stall_ms + r.pcie_prefetch_exposed_ms +
                       r.wddm_mailbox_sync_ms + r.launch_overhead_ms;
    const double diff = std::fabs(sum - r.total_ms);
    assert(diff < 1e-9);
    assert(std::fabs(r.component_sum_ms() - r.total_ms) < 1e-9);
    assert(r.delta_kld == 0.0);
}

void test_a_default_off_env_gating() {
    set_env_var("STRATA_BOTTLENECK_TELEMETRY", nullptr);
    const auto cfg_unset = strata::core::BottleneckTelemetryConfig::from_env();
    assert(!strata::core::bottleneck_telemetry_enabled());
    assert(!cfg_unset.enabled);
    assert(cfg_unset.delta_kld == 0.0);

    set_env_var("STRATA_BOTTLENECK_TELEMETRY", "0");
    const auto cfg_zero = strata::core::BottleneckTelemetryConfig::from_env();
    assert(!strata::core::bottleneck_telemetry_enabled());
    assert(!cfg_zero.enabled);
    assert(cfg_zero.delta_kld == 0.0);

    set_env_var("STRATA_BOTTLENECK_TELEMETRY", "true");
    assert(!strata::core::bottleneck_telemetry_enabled());

    set_env_var("STRATA_BOTTLENECK_TELEMETRY", "1");
    const auto cfg_one = strata::core::BottleneckTelemetryConfig::from_env();
    assert(strata::core::bottleneck_telemetry_enabled());
    assert(cfg_one.enabled);
    assert(cfg_one.delta_kld == 0.0);

    set_env_var("STRATA_BOTTLENECK_TELEMETRY", nullptr);
    assert(!strata::core::bottleneck_telemetry_enabled());

    std::printf("[PASS] test_a_default_off_env_gating (STRATA_BOTTLENECK_TELEMETRY default OFF, Delta-KLD=0.0)\n");
}

void test_b_additive_accounting_and_dominant_edge_cases() {
    strata::core::StageBudgetV2Input base;
    base.stage_id = "EDGE";
    base.stage_label = "Synthetic";
    base.workload = "Synthetic";
    base.gddr6_peak_gbps = 624.0;
    base.gddr6_efficiency = 0.94;
    base.active_bytes_per_token_gb = 1.81875;
    base.dense_and_shared_fraction = 0.30;
    base.vram_hit_rate = 1.0;
    base.cpu_miss_effective_gbps = 80.0;
    base.cpu_miss_overlap_ratio = 0.0;
    base.pcie_prefetch_fraction = 0.0;
    base.pcie_effective_gbps = 26.0;
    base.pcie_prefetch_overlap_ratio = 0.0;
    base.wddm_mailbox_sync_ms = 0.05;
    base.launch_overhead_ms = 0.05;
    base.mtp_speedup = 2.5;

    {
        auto in = base;
        const auto r = strata::core::evaluate_stage_budget_v2(in);
        assert_additive_invariant(r);
        assert(r.dominant_bottleneck == strata::core::BottleneckKind::Gddr6Bandwidth);
    }
    {
        auto in = base;
        in.vram_hit_rate = 0.0;
        in.cpu_miss_effective_gbps = 20.0;
        const auto r = strata::core::evaluate_stage_budget_v2(in);
        assert_additive_invariant(r);
        assert(r.dominant_bottleneck == strata::core::BottleneckKind::CpuMissStall);
    }
    {
        auto in = base;
        in.vram_hit_rate = 0.0;
        in.pcie_prefetch_fraction = 1.0;
        in.pcie_effective_gbps = 8.0;
        in.pcie_prefetch_overlap_ratio = 0.0;
        const auto r = strata::core::evaluate_stage_budget_v2(in);
        assert_additive_invariant(r);
        assert(r.dominant_bottleneck == strata::core::BottleneckKind::PciePrefetchExposed);
    }
    {
        auto in = base;
        in.wddm_mailbox_sync_ms = 12.5;
        const auto r = strata::core::evaluate_stage_budget_v2(in);
        assert_additive_invariant(r);
        assert(r.dominant_bottleneck == strata::core::BottleneckKind::WddmMailboxSync);
    }
    {
        auto in = base;
        in.launch_overhead_ms = 15.0;
        const auto r = strata::core::evaluate_stage_budget_v2(in);
        assert_additive_invariant(r);
        assert(r.dominant_bottleneck == strata::core::BottleneckKind::LaunchOverhead);
    }

    std::printf("[PASS] test_b_additive_accounting_and_dominant_edge_cases (all 5 dominant classes verified, |sum-total| < 1e-9)\n");
}

void print_ladder_table(const char* title, const std::vector<strata::core::StageBudgetV2Report>& ladder) {
    std::printf("\n=== Cumulative Attack Ladder: %s (RX 7800 XT 624 GB/s + Qwen4-35B-A3B) ===\n", title);
    std::printf("%-9s | %-42s | %6s | %6s | %6s | %6s | %6s | %7s | %7s | %7s | %6s | %-18s\n",
                "Stage", "Optimization", "GDDR6", "CPU", "PCIe", "WDDM", "Launch",
                "Total", "MTP-off", "MTP-on", "Ceil%", "Dominant");
    std::printf("----------+--------------------------------------------+--------+--------+--------+--------+--------+---------+---------+---------+--------+-------------------\n");
    for (const auto& r : ladder) {
        std::printf("%-9s | %-42s | %6.3f | %6.3f | %6.3f | %6.3f | %6.3f | %7.3f | %7.2f | %7.2f | %5.1f%% | %-18s\n",
                    r.stage_id.c_str(),
                    r.stage_label.c_str(),
                    r.gddr6_read_ms,
                    r.cpu_miss_stall_ms,
                    r.pcie_prefetch_exposed_ms,
                    r.wddm_mailbox_sync_ms,
                    r.launch_overhead_ms,
                    r.total_ms,
                    r.mtp_off_tok_s,
                    r.mtp_on_tok_s,
                    r.ceiling_pct,
                    strata::core::bottleneck_kind_name(r.dominant_bottleneck));
    }
}

void verify_ladder_properties(const std::vector<strata::core::StageBudgetV2Report>& ladder,
                              double expected_s0_off_min,
                              double expected_s0_off_max,
                              double expected_s0_on_min,
                              double expected_s0_on_max) {
    assert(ladder.size() == 7u);

    const auto& s0 = ladder[0];
    assert(s0.mtp_off_tok_s >= expected_s0_off_min && s0.mtp_off_tok_s <= expected_s0_off_max);
    assert(s0.mtp_on_tok_s >= expected_s0_on_min && s0.mtp_on_tok_s <= expected_s0_on_max);
    assert(s0.dominant_bottleneck == strata::core::BottleneckKind::CpuMissStall);

    for (std::size_t i = 0; i < ladder.size(); ++i) {
        assert_additive_invariant(ladder[i]);
        if (i > 0) {
            assert(ladder[i].total_ms < ladder[i - 1].total_ms);
            assert(ladder[i].mtp_off_tok_s > ladder[i - 1].mtp_off_tok_s);
            assert(ladder[i].mtp_on_tok_s > ladder[i - 1].mtp_on_tok_s);
            assert(ladder[i].ceiling_pct > ladder[i - 1].ceiling_pct);
        }
    }

    const auto& s5a = ladder[5];
    const auto& s5b = ladder[6];
    assert(s5a.dominant_bottleneck == strata::core::BottleneckKind::Gddr6Bandwidth);
    assert(s5b.dominant_bottleneck == strata::core::BottleneckKind::Gddr6Bandwidth);
    assert(s5b.mtp_off_tok_s >= 310.0 && s5b.mtp_off_tok_s <= 330.0);
}

void test_c_monotonic_cumulative_ladder() {
    const auto all = strata::core::evaluate_cumulative_attack_ladder();

    verify_ladder_properties(all.japanese, 47.0, 50.0, 116.0, 120.0);
    verify_ladder_properties(all.code, 52.0, 55.5, 141.0, 145.0);

    print_ladder_table("Japanese (35% base hit)", all.japanese);
    print_ladder_table("Code (45% base hit)", all.code);

    std::printf("\n[PASS] test_c_monotonic_cumulative_ladder (strict monotonic reduction Stages 0->5b for JA & Code)\n");
}

}  // namespace

int main() {
    test_a_default_off_env_gating();
    test_b_additive_accounting_and_dominant_edge_cases();
    test_c_monotonic_cumulative_ladder();
    std::printf("\nALL PR #16 WAVE 2 PKG I4 TESTS PASSED (Delta-KLD = 0.0)\n");
    return 0;
}
