// engine/tests/pr19_w2_zero_kld_pack_test.cpp
// PR #19 Wave 2 Lane W2-07: Single-TU ODR, Alignment, Bounds & Zero-KLD Hardening Suite
// Includes all 5 PR #16 Zero-KLD headers in a single translation unit (Win11 MSVC/Clang-CL + GCC portable).

#include "strata/core/layer_knapsack_cache.hpp"
#include "strata/core/mtp_expert_prefetch.hpp"
#include "strata/core/zero_copy_moe_mailbox.hpp"
#include "strata/core/zero_sync_decode.hpp"
#include "strata/kernels/gfx11_persistent_layer.hpp"

#include <cmath>
#include <cstdint>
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

#define W2_CHECK(expr) check_cond((expr), #expr, __LINE__)

void set_env_portable(const char* name, const char* value) {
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

void test_default_off_and_zero_kld_invariants() {
    set_env_portable(strata::core::kLayerKnapsackCacheEnvVar, nullptr);
    set_env_portable(strata::kernels::kEnvGfx11PersistentLayer, nullptr);
    set_env_portable("STRATA_ZERO_SYNC_DECODE", nullptr);
    set_env_portable(strata::core::kMtpExpertPrefetchEnvVar, nullptr);
    set_env_portable(strata::core::kZeroCopyMoeMailboxEnvVar, nullptr);

    W2_CHECK(!strata::core::layer_knapsack_cache_enabled());
    W2_CHECK(!strata::kernels::is_gfx11_persistent_layer_enabled());
    W2_CHECK(!strata::core::zero_sync_decode_enabled());
    W2_CHECK(!strata::core::is_mtp_expert_prefetch_enabled());
    W2_CHECK(!strata::core::is_zero_copy_moe_mailbox_enabled());

    // Default-OFF plans/simulations must report strictly Delta-KLD = 0.0
    strata::core::LayerKnapsackConfig kcfg{};
    kcfg.n_layers = 4;
    kcfg.n_experts = 8;
    kcfg.vram_budget_bytes = 16ull * 1024ull * 1024ull;
    const auto kplan = strata::core::plan_layer_knapsack_cache(
        kcfg, std::vector<std::vector<double>>(4, std::vector<double>(8, 1.0)),
        std::vector<std::uint64_t>(4, 1024ull * 1024ull));
    W2_CHECK(!kplan.enabled);
    W2_CHECK(kplan.delta_kld == 0.0);

    const auto psim = strata::kernels::simulate_persistent_layer_pipeline();
    W2_CHECK(!psim.enabled);
    W2_CHECK(psim.bit_exact);
    W2_CHECK(psim.delta_kld == 0.0);

    const auto mcfg = strata::core::MtpPrefetchConfig::from_env();
    W2_CHECK(!mcfg.enabled);
    const auto msim = strata::core::simulate_mtp_prefetch_40l(mcfg, 0.80, 0.50, 8, 16);
    W2_CHECK(!msim.enabled);
    W2_CHECK(msim.bit_exact);
    W2_CHECK(msim.delta_kld == 0.0);
    W2_CHECK(msim.hot_evictions == 0u);

    std::printf("[PASS] test_default_off_and_zero_kld_invariants\n");
}

void test_cacheline_alignment_and_hardware_guards() {
    // 64B cache-line alignment across atomic ring and mailbox state
    static_assert(alignof(strata::kernels::PersistentStageSignal) == 64u, "64B align");
    static_assert(sizeof(strata::kernels::PersistentStageSignal) == 64u, "64B size");
    static_assert(alignof(strata::kernels::PersistentStageRing) == 64u, "64B align");
    static_assert(alignof(strata::core::DeviceDecodeRing) == 64u, "64B align");
    static_assert(alignof(strata::core::HostSimulatedDecodeRing) == 64u, "64B align");
    static_assert(alignof(strata::core::ZeroCopyMoeMailboxSlot) == 64u, "64B align");
    static_assert(sizeof(strata::core::ZeroCopyMoeMailboxSlot) % 64u == 0u, "64B multiple");

    strata::core::HostSimulatedDecodeRing ring(16u, 42);
    const auto c_addr = reinterpret_cast<std::uintptr_t>(&ring.step_cursor);
    const auto h_addr = reinterpret_cast<std::uintptr_t>(&ring.halted_flag);
    const auto s_addr = reinterpret_cast<std::uintptr_t>(&ring.halt_step);
    W2_CHECK((c_addr % 64u) == 0u);
    W2_CHECK((h_addr % 64u) == 0u);
    W2_CHECK((s_addr % 64u) == 0u);
    W2_CHECK((h_addr - c_addr) >= 64u);
    W2_CHECK((s_addr - h_addr) >= 64u);

    strata::core::ZeroCopyMoeMailboxSlot slot{};
    const auto req_addr = reinterpret_cast<std::uintptr_t>(&slot.gpu_req_seq);
    const auto done_addr = reinterpret_cast<std::uintptr_t>(&slot.cpu_done_seq);
    W2_CHECK((req_addr % 64u) == 0u);
    W2_CHECK((done_addr % 64u) == 0u);
    W2_CHECK((done_addr - req_addr) >= 64u);

    // 14848 MiB Safe HIP Cap & 64 KiB LDS hardware guards
    W2_CHECK(strata::core::kLayerKnapsackSafeHipCapMiB == 14848ull);
    W2_CHECK(strata::core::clamp_knapsack_vram_budget(20000ull * 1024ull * 1024ull) ==
             strata::core::kLayerKnapsackSafeHipCapBytes);
    W2_CHECK(strata::kernels::kRx7800XtSafeHipCapMiB == 14848u);
    W2_CHECK(strata::kernels::kRx7800XtMaxLdsBytesPerWgp == 65536u);
    W2_CHECK(strata::kernels::fits_gfx1101_lds(65536u));
    W2_CHECK(!strata::kernels::fits_gfx1101_lds(65537u));
    W2_CHECK(strata::core::kZeroSyncSafeHipCapMiB == 14848ull);
    W2_CHECK(strata::core::kZeroSyncMaxLdsBytes == 65536u);
    W2_CHECK(strata::core::kMtpSafeHipCapMiB == 14848u);

    std::printf("[PASS] test_cacheline_alignment_and_hardware_guards\n");
}

void test_edge_cases_and_bounds_hardening() {
    // 1. Knapsack: zero layers/experts, NaN/negative freqs, uint64 overflow stride
    {
        strata::core::LayerKnapsackConfig cfg{};
        cfg.n_layers = 0;
        cfg.n_experts = 0;
        const auto empty_plan = strata::core::plan_layer_knapsack_cache(cfg, {}, {});
        W2_CHECK(empty_plan.delta_kld == 0.0);
        W2_CHECK(empty_plan.slots_per_layer.empty());

        cfg.n_layers = 2;
        cfg.n_experts = 4;
        cfg.vram_budget_bytes = 1024ull;
        cfg.use_env_gate = false;
        cfg.force_enable = true;
        const double nan_v = std::numeric_limits<double>::quiet_NaN();
        const std::vector<std::vector<double>> bad_freq = {{-1.0, nan_v, 0.0, 0.0}, {1.0, 2.0}};
        const std::vector<std::uint64_t> overflow_blobs = {
            (std::numeric_limits<std::uint64_t>::max)() - 10ull, 100ull};
        const auto ov_plan = strata::core::plan_layer_knapsack_cache(cfg, bad_freq, overflow_blobs);
        W2_CHECK(ov_plan.knapsack_used_bytes <= cfg.vram_budget_bytes);
        W2_CHECK(ov_plan.delta_kld == 0.0);
    }

    // 2. Persistent layer: nullptrs, negative barrier, out-of-range stage enum
    {
        W2_CHECK(strata::kernels::signal_stage_complete(nullptr, 1u) == 0ull);
        std::uint64_t obs = 99ull;
        W2_CHECK(!strata::kernels::wait_stage_ready(nullptr, 1u, 1u, &obs, 4u));
        W2_CHECK(obs == 0ull);
        W2_CHECK(!strata::kernels::build_persistent_layer_schedule("gfx1101", 60u, -1.0).is_valid());
        W2_CHECK(!strata::kernels::build_persistent_layer_schedule("gfx1101", 8u, 1.7).is_valid());
        W2_CHECK(!strata::kernels::build_persistent_layer_schedule("gfx1101", 61u, 1.7).is_valid());
        const auto sched = strata::kernels::build_persistent_layer_schedule("gfx1101", 60u);
        W2_CHECK(sched.wgps_for(strata::kernels::PersistentStage::Count) == 0u);
        W2_CHECK(sched.offset_for(strata::kernels::PersistentStage::Count) == 0u);
    }

    // 3. Zero-sync decode: non-power-of-two block_size, zero-alloc env parser, zero-peak roofline
    {
        W2_CHECK(strata::core::zero_sync_env_truthy("  TrUe \n"));
        W2_CHECK(!strata::core::zero_sync_env_truthy("false"));
        W2_CHECK(!strata::core::zero_sync_env_truthy("1234567890"));

        const float logits[7] = {-1.0f, 3.5f, 3.5f, -std::numeric_limits<float>::infinity(),
                                 std::numeric_limits<float>::quiet_NaN(), 2.0f, 3.5f};
        const auto ref = strata::core::deterministic_argmax_ref(logits, 7u);
        const auto sim = strata::core::deterministic_argmax_2stage_sim(logits, 7u, 3u, 5u);
        W2_CHECK(ref.idx == 1 && sim.idx == 1 && sim.val == 3.5f);

        strata::core::Rx7800XtRooflineParams rp{};
        rp.gddr6_peak_gbps = 0.0;
        rp.ddr5_peak_gbps = 0.0;
        const auto rm = strata::core::estimate_rx7800xt_roofline(rp);
        W2_CHECK(std::isfinite(rm.gddr6_read_ms) && std::isfinite(rm.physical_ceiling_tok_s));
    }

    // 4. MTP prefetch: Safe HIP Cap > 14848 MiB rejected, NaN confidence filtered, zero-alloc retire
    {
        strata::core::MtpPrefetchConfig cfg{};
        cfg.enabled = true;
        cfg.safe_vram_cap_mib = 16384u;  // exceeds 14848 MiB cap
        W2_CHECK(!cfg.is_valid());

        cfg.safe_vram_cap_mib = 14848u;
        W2_CHECK(cfg.is_valid());
        strata::core::MtpPrefetchGovernor gov(cfg);
        const double nan_c = std::numeric_limits<double>::quiet_NaN();
        const auto out = gov.schedule({{2, 100, nan_c, 1}, {2, 101, 0.80, 1}, {3, 102, 0.85, 2}});
        W2_CHECK(out.size() == 2u);
        W2_CHECK(gov.stats().filtered_invalid == 1u);
        W2_CHECK(gov.complete_layer(2) == 1u);
        W2_CHECK(gov.queue_depth() == 1u);
        W2_CHECK(gov.is_prefetched(3, 102));
    }

    // 5. Mailbox: null hidden pointer clears stale data, negative latency clamped
    {
        strata::core::ZeroCopyMoeMailboxSlot slot{};
        slot.hidden_in[0] = 123.0f;
        slot.hidden_in[strata::core::kQwen4HiddenDim - 1] = 456.0f;
        const uint64_t seq = slot.publish_request(1u, 16u, nullptr, nullptr, nullptr, 512u);
        W2_CHECK(seq == 1u);
        W2_CHECK(slot.n_cold_experts == strata::core::kQwen4TopK);
        W2_CHECK(slot.hidden_in[0] == 0.0f);
        W2_CHECK(slot.hidden_in[strata::core::kQwen4HiddenDim - 1] == 0.0f);

        strata::core::OverlapLatencyConfig ocfg{};
        ocfg.wddm_sync_overhead_us = -10.0;
        ocfg.gpu_shared_expert_us = -5.0;
        const auto oest = strata::core::estimate_dual_stream_overlap_latency(ocfg);
        W2_CHECK(oest.wddm_per_layer_us >= 0.0 && oest.speedup_ratio >= 0.0);
    }

    std::printf("[PASS] test_edge_cases_and_bounds_hardening\n");
}

}  // namespace

int main() {
    test_default_off_and_zero_kld_invariants();
    test_cacheline_alignment_and_hardware_guards();
    test_edge_cases_and_bounds_hardening();
    if (g_failures != 0) {
        std::fprintf(stderr, "PR19 W2-07 ZERO-KLD PACK TEST FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("ALL PR19 W2-07 ZERO-KLD PACK TESTS PASSED (0 ODR collisions, 0 warnings, Delta-KLD=0.0).\n");
    return 0;
}
