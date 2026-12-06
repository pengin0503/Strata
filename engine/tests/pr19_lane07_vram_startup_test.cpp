// engine/tests/pr19_lane07_vram_startup_test.cpp
//
// PR #19 Lane 07 (VRAM Safety, WDDM Guard, Startup & Memory Subsystem) Verification Suite
// Target: AMD Radeon RX 7800 XT (gfx1101, 16 GB VRAM / Safe HIP Cap 14848 MiB = 14.50 GiB)
//         + Ryzen 7 9700X + 32 GB DDR5-5600 on Windows 11 + ROCm 10.2
//
// Portable C++17 (Windows MSVC / Clang-CL + GCC / Clang), zero GPU required.

#include "strata/core/elastic_vram_rebalancer.hpp"
#include "strata/platform/memory.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>

using namespace strata::core;

namespace {

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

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

void test_default_off_and_kld_zero() {
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", nullptr);
    CHECK(!elastic_vram_rebalance_enabled());

    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "0");
    CHECK(!elastic_vram_rebalance_enabled());

    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "true");
    CHECK(!elastic_vram_rebalance_enabled());

    ElasticVramRebalancer reb(ElasticVramConfig::from_env());
    for (std::uint32_t ctx : kSupportedElasticContextLengths) {
        const ElasticVramPlan p = reb.plan_for_context(ctx);
        CHECK(!p.enabled);
        CHECK(p.valid);
        CHECK(p.delta_kld == 0.0);
        CHECK(p.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        CHECK(p.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
        CHECK(!p.host_weight_reload_required);
    }

    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "1");
    CHECK(elastic_vram_rebalance_enabled());
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", nullptr);
}

void test_elastic_rebalance_4k_to_1m_hard_ceiling() {
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", "1");
    ElasticVramRebalancer reb(ElasticVramConfig::from_env());
    CHECK(reb.config().enabled);

    double prev_kv = -1.0;
    int prev_experts = std::numeric_limits<int>::max();

    for (std::uint32_t ctx : kSupportedElasticContextLengths) {
        const ElasticVramPlan p = reb.plan_for_context(ctx);
        CHECK(p.enabled);
        CHECK(p.valid);
        CHECK(!p.host_weight_reload_required);
        CHECK(p.delta_kld == 0.0);
        CHECK(p.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        // Strict hard ceiling: zero overshoot past 14848 MiB.
        CHECK(p.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
        CHECK(p.headroom_mib >= 0.0);
        CHECK(p.host_kv_spill_mib == 0.0);
        CHECK(p.expert_cache_pool_mib >= reb.config().min_expert_cache_mib);
        CHECK(p.kv_cache_pool_mib > prev_kv);
        CHECK(p.resident_experts < prev_experts);
        prev_kv = p.kv_cache_pool_mib;
        prev_experts = p.resident_experts;
    }

    // Bidirectional transitions across 4K <-> 1M with zero host reload and <= 14848 MiB peak.
    const ElasticRebalanceTransition grow = reb.compute_transition(kElasticMinContextTokens, kElasticMaxContextTokens);
    CHECK(!grow.host_weight_reload_required);
    CHECK(grow.experts_evicted > 0);
    CHECK(grow.experts_reclaimed == 0);
    CHECK(grow.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
    CHECK(grow.delta_kld == 0.0);

    const ElasticRebalanceTransition shrink = reb.compute_transition(kElasticMaxContextTokens, kElasticMinContextTokens);
    CHECK(!shrink.host_weight_reload_required);
    CHECK(shrink.experts_reclaimed == grow.experts_evicted);
    CHECK(shrink.experts_evicted == 0);
    CHECK(shrink.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
    CHECK(shrink.delta_kld == 0.0);

    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", nullptr);
}

void test_boundary_clamping_and_invalid_inputs() {
    // 4K-1M context boundary clamping helper.
    CHECK(clamp_elastic_context_tokens(0u) == kElasticMinContextTokens);
    CHECK(clamp_elastic_context_tokens(1024u) == kElasticMinContextTokens);
    CHECK(clamp_elastic_context_tokens(4096u) == 4096u);
    CHECK(clamp_elastic_context_tokens(131072u) == 131072u);
    CHECK(clamp_elastic_context_tokens(1048576u) == 1048576u);
    CHECK(clamp_elastic_context_tokens(2097152u) == kElasticMaxContextTokens);

    // Oversized VRAM cap (e.g. raw 16384 MiB or 24576 MiB) must be hard-clamped to 14848 MiB.
    CHECK(clamp_safe_hip_cap_mib(16384.0) == kRx7800XtHardVramCeilingMiB);
    CHECK(clamp_safe_hip_cap_mib(24576.0) == kRx7800XtHardVramCeilingMiB);
    CHECK(clamp_safe_hip_cap_mib(12000.0) == 12000.0);
    CHECK(clamp_safe_hip_cap_mib(-100.0) == 0.0);
    CHECK(clamp_safe_hip_cap_mib(std::numeric_limits<double>::quiet_NaN()) == 0.0);
    CHECK(clamp_safe_hip_cap_mib(std::numeric_limits<double>::infinity()) == 0.0);

    ElasticVramConfig oversized;
    oversized.enabled = true;
    oversized.safe_hip_cap_mib = 16384.0;
    CHECK(oversized.effective_safe_hip_cap_mib() == kRx7800XtHardVramCeilingMiB);

    ElasticVramRebalancer reb_over(oversized);
    const std::uint32_t edge_contexts[] = {0u, 512u, 4096u, 32768u, 131072u, 262144u, 1048576u, 2097152u, 4194304u};
    for (std::uint32_t ctx : edge_contexts) {
        const ElasticVramPlan p = reb_over.plan_for_context(ctx);
        CHECK(p.valid);
        CHECK(p.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
        CHECK(p.headroom_mib >= 0.0);
        if (ctx >= 2097152u) {
            CHECK(p.host_kv_spill_mib > 0.0);
        }
    }

    // JointKldSpeedOptimizer also respects 14848 MiB ceiling even with oversized config & rejects IQ2.
    JointKldSpeedOptimizer opt(oversized);
    JointOptimizerRequest req;
    req.context_tokens = kElasticMaxContextTokens;
    req.kld_budget = kFixedBaselineKldGoldCap;
    req.requested_cold_quant = JointColdQuantFormat::IQ3_M;
    const JointOptimizerResult r = opt.optimize(req);
    CHECK(r.valid);
    CHECK(r.vram_cap_satisfied);
    CHECK(r.peak_vram_mib <= kRx7800XtHardVramCeilingMiB);
    CHECK(r.total_delta_kld <= kFixedBaselineKldGoldCap + 1e-12);

    req.requested_cold_quant = JointColdQuantFormat::IQ2_Forbidden;
    const JointOptimizerResult r_iq2 = opt.optimize(req);
    CHECK(!r_iq2.valid);
    CHECK(r_iq2.iq2_rejected);
    CHECK(r_iq2.kld_tier == FixedBaselineKldTier::Reject);

    // Invalid NaN/negative config is safely rejected without NaN propagation.
    ElasticVramConfig bad_cfg;
    bad_cfg.enabled = true;
    bad_cfg.full_precision_expert_mib = -1.0;
    const ElasticVramPlan bad_plan = ElasticVramRebalancer(bad_cfg).plan_for_context(4096u);
    CHECK(!bad_plan.valid);
    CHECK(std::isfinite(bad_plan.peak_vram_mib));
}

void test_win11_gfx1101_safety_invariants() {
    // Clean safe baseline: GPU_MAX_HW_QUEUES unset, STRATA_HIP_GRAPH=0, cap <= 14848 MiB.
    set_env_var("GPU_MAX_HW_QUEUES", nullptr);
    set_env_var("STRATA_HIP_GRAPH", "0");
    set_env_var("STRATA_ELASTIC_VRAM_REBALANCE", nullptr);

    const Win11Gfx1101SafetyAudit safe_audit = Win11Gfx1101SafetyAudit::from_env(14848.0);
    CHECK(!safe_audit.gpu_max_hw_queues_set);
    CHECK(!safe_audit.hip_graph_enabled);
    CHECK(!safe_audit.elastic_rebalance_enabled);
    CHECK(!safe_audit.vram_cap_clamped);
    CHECK(safe_audit.effective_vram_cap_mib == 14848.0);
    CHECK(safe_audit.is_safe());

    // Violation 1: GPU_MAX_HW_QUEUES unexpectedly set on Win11.
    set_env_var("GPU_MAX_HW_QUEUES", "1");
    const Win11Gfx1101SafetyAudit hwq_audit = Win11Gfx1101SafetyAudit::from_env(14848.0);
    CHECK(hwq_audit.gpu_max_hw_queues_set);
    CHECK(!hwq_audit.is_safe());
    set_env_var("GPU_MAX_HW_QUEUES", nullptr);

    // Violation 2: STRATA_HIP_GRAPH=1 enabled on Win11 ROCm 10 (0xC0000374 risk).
    set_env_var("STRATA_HIP_GRAPH", "1");
    const Win11Gfx1101SafetyAudit hg_audit = Win11Gfx1101SafetyAudit::from_env(14848.0);
    CHECK(hg_audit.hip_graph_enabled);
    CHECK(!hg_audit.is_safe());
    set_env_var("STRATA_HIP_GRAPH", "0");

    // Oversized cap is clamped to 14848 MiB and flagged.
    const Win11Gfx1101SafetyAudit clamp_audit = Win11Gfx1101SafetyAudit::from_env(16384.0);
    CHECK(clamp_audit.vram_cap_clamped);
    CHECK(clamp_audit.effective_vram_cap_mib == 14848.0);
    CHECK(clamp_audit.is_safe());

    set_env_var("STRATA_HIP_GRAPH", nullptr);
}

void test_ddr5_host_pin_cap_and_zero_ssd_wear() {
    // 32 GiB DDR5-5600 -> 24 GiB safe pin cap (leaves 8 GiB OS/WDDM headroom for 0-SSD-wear).
    const std::uint64_t ram_32g = 32ull << 30;
    const std::uint64_t cap_32g = compute_safe_host_pin_cap_bytes(ram_32g);
    CHECK(cap_32g == (24ull << 30));
    CHECK(ram_32g - cap_32g >= kHostDdr5MinOsHeadroomBytes);

    // 16 GiB RAM -> 12 GiB safe pin cap (4 GiB OS headroom).
    const std::uint64_t ram_16g = 16ull << 30;
    CHECK(compute_safe_host_pin_cap_bytes(ram_16g) == (12ull << 30));

    // 8 GiB RAM -> 4 GiB safe pin cap (4 GiB OS headroom).
    const std::uint64_t ram_8g = 8ull << 30;
    CHECK(compute_safe_host_pin_cap_bytes(ram_8g) == (4ull << 30));

    // Zero RAM -> 0.
    CHECK(compute_safe_host_pin_cap_bytes(0) == 0);

    // Verify file_cache_keeps (strata/platform/memory.hpp) respects 4 GiB margin on 32 GiB DDR5.
    CHECK(strata::platform::file_cache_keeps(ram_32g, 20ull << 30, 6ull << 30));
    CHECK(!strata::platform::file_cache_keeps(ram_32g, 26ull << 30, 6ull << 30));
}

}  // namespace

int main() {
    test_default_off_and_kld_zero();
    test_elastic_rebalance_4k_to_1m_hard_ceiling();
    test_boundary_clamping_and_invalid_inputs();
    test_win11_gfx1101_safety_invariants();
    test_ddr5_host_pin_cap_and_zero_ssd_wear();

    if (g_failures != 0) {
        std::fprintf(stderr, "PR19 LANE 07 VRAM/STARTUP TEST FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 LANE 07 VRAM SAFETY & STARTUP TESTS PASSED (EXIT 0)\n");
    return 0;
}
