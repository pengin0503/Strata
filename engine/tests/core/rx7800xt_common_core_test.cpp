// engine/tests/core/rx7800xt_common_core_test.cpp
//
// Standalone C++17 test suite (always-active CHECKs, never assert) for the
// unified strata::common layer across Qwen4-35B-A3B, Gemma4 family, and
// MiniCPM5-15B-A2.5B + DSpark on RX 7800 XT (gfx1101) + Ryzen 7 9700X.

#include "strata/common/rx7800xt_env_guard.hpp"
#include "strata/common/rx7800xt_os_mem_guard.hpp"
#include "strata/common/zen5_hybrid_scheduler.hpp"
#include "strata/common/rdna3_wave32_primitives.hpp"
#include "strata/common/photon_r_kv_cleanroom.hpp"
#include "strata/common/rx7800xt_kv_tiered_pager.hpp"
#include "strata/common/adaptive_spec_controller.hpp"
#include "strata/common/moe_hotset_and_trustkl.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace strata::common;

int g_failures = 0;
int g_checks = 0;

void check_impl(bool cond, const char* expr, int line) noexcept {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl(static_cast<bool>(expr), #expr, __LINE__)

void set_env_var(const char* name, const char* value) noexcept {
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

void clear_all_common_env() noexcept {
    const char* vars[] = {
        "GPU_MAX_HW_QUEUES",
        "HSA_OVERRIDE_GFX_VERSION",
        "STRATA_HIP_GRAPH",
        "STRATA_RX7800XT_OS_TUNE",
        "STRATA_MINICPM5_OS_TUNE",
        "STRATA_STRICT_ZERO_SSD",
        "STRATA_WDDM_ANTI_SAWTOOTH",
        "STRATA_WIN32_LARGE_PAGES",
        "STRATA_RX7800XT_NT_MALL",
        "STRATA_MINICPM5_NT_MALL",
        "STRATA_GEMMA4_MOE_NT_MALL",
        "STRATA_RX7800XT_RDNA3_FA",
        "STRATA_MINICPM5_RDNA3_FA",
        "STRATA_GEMMA4_RDNA3_FA",
        "STRATA_RX7800XT_DUAL_STREAM",
        "STRATA_MINICPM5_DUAL_STREAM",
        "STRATA_GEMMA4_MOE_DUAL_STREAM",
        "STRATA_RX7800XT_ZEN5_COLD",
        "STRATA_MINICPM5_ZEN5_COLD_EXPERT",
        "STRATA_ZEN5_FAST_POOL",
        "STRATA_RX7800XT_HOTSET",
        "STRATA_MINICPM5_HOTSET_REBALANCE",
        "STRATA_RX7800XT_TRUSTKL",
        "STRATA_MINICPM5_TRUSTKL_TOPK",
        "STRATA_COLD_DYNAMIC_TOPK",
        "STRATA_RX7800XT_KV_PAGER",
        "STRATA_MINICPM5_OCTAVE_KV",
        "STRATA_GEMMA4_KV_RING",
        "STRATA_QSA_HOST_KV_OFFLOAD",
        "STRATA_RX7800XT_PHOTON_KV",
        "STRATA_RX7800XT_ADAPTIVE_SPEC",
        "STRATA_MINICPM5_DSPARK",
        "STRATA_GEMMA4_MTP_OPT",
        "STRATA_ADAPTIVE_DRAFT_WIDTH",
        "STRATA_PHASE_AWARE_SAMPLING",
    };
    for (const char* v : vars) {
        set_env_var(v, nullptr);
    }
}

// ============================================================================
// 1. Opt-in Flags Default-OFF, Alias Resolution & Delta-KLD = 0.0
// ============================================================================
void test_env_flags_aliases_and_safety() {
    clear_all_common_env();

    // All flags default OFF -> Delta-KLD == 0.0
    const Rx7800XtEnvFlags def_flags = parse_rx7800xt_env_flags();
    CHECK(!def_flags.any_enabled());
    CHECK(!def_flags.os_tune);
    CHECK(!def_flags.nt_mall);
    CHECK(!def_flags.rdna3_fa);
    CHECK(!def_flags.dual_stream);
    CHECK(!def_flags.zen5_cold_expert);
    CHECK(!def_flags.hotset_rebalance);
    CHECK(!def_flags.trustkl_topk);
    CHECK(!def_flags.kv_tiered_pager);
    CHECK(!def_flags.photon_kv_cleanroom);
    CHECK(!def_flags.adaptive_spec);
    CHECK(def_flags.baseline_delta_kld() == 0.0);

    // Module-level guards default OFF
    CHECK(!is_rx7800xt_os_tune_enabled());
    CHECK(!is_strict_zero_ssd_enabled());
    CHECK(!is_wddm_anti_sawtooth_enabled());
    CHECK(!is_win32_large_pages_enabled());
    CHECK(!is_zen5_cold_enabled());
    CHECK(!is_hotset_rebalance_enabled());
    CHECK(!is_dual_stream_enabled());
    CHECK(!is_nt_mall_enabled(Rdna3ModelFamily::Common));
    CHECK(!is_rdna3_fa_enabled(Rdna3ModelFamily::Common));
    CHECK(!photon_kv_enabled());
    CHECK(!check_photon_kv_guard().enabled);
    CHECK(check_photon_kv_guard().delta_kld == 0.0);
    CHECK(check_photon_kv_guard().allocations == 0);
    CHECK(!is_rx7800xt_kv_pager_enabled());
    CHECK(!is_adaptive_spec_enabled());
    CHECK(!hotset_enabled_from_env());
    CHECK(!trustkl_enabled_from_env());

    // Non-"1" values must NOT enable strict opt-in alias chains
    set_env_var("STRATA_RX7800XT_PHOTON_KV", "true");
    set_env_var("STRATA_RX7800XT_OS_TUNE", "0");
    CHECK(!parse_rx7800xt_env_flags().photon_kv_cleanroom);
    CHECK(!parse_rx7800xt_env_flags().os_tune);
    clear_all_common_env();

    // Backward-compatible alias resolution
    set_env_var("STRATA_MINICPM5_OS_TUNE", "1");
    set_env_var("STRATA_GEMMA4_MOE_NT_MALL", "1");
    set_env_var("STRATA_MINICPM5_RDNA3_FA", "1");
    set_env_var("STRATA_GEMMA4_MOE_DUAL_STREAM", "1");
    set_env_var("STRATA_ZEN5_FAST_POOL", "1");
    set_env_var("STRATA_MINICPM5_HOTSET_REBALANCE", "1");
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", "1");
    set_env_var("STRATA_GEMMA4_KV_RING", "1");
    set_env_var("STRATA_RX7800XT_PHOTON_KV", "1");
    set_env_var("STRATA_MINICPM5_DSPARK", "1");

    const Rx7800XtEnvFlags alias_flags = parse_rx7800xt_env_flags();
    CHECK(alias_flags.os_tune);
    CHECK(alias_flags.nt_mall);
    CHECK(alias_flags.rdna3_fa);
    CHECK(alias_flags.dual_stream);
    CHECK(alias_flags.zen5_cold_expert);
    CHECK(alias_flags.hotset_rebalance);
    CHECK(alias_flags.trustkl_topk);
    CHECK(alias_flags.kv_tiered_pager);
    CHECK(alias_flags.photon_kv_cleanroom);
    CHECK(alias_flags.adaptive_spec);
    CHECK(alias_flags.any_enabled());

    // Canonical "0" overrides alias "1"
    set_env_var("STRATA_RX7800XT_TRUSTKL", "0");
    set_env_var("STRATA_RX7800XT_KV_PAGER", "0");
    const Rx7800XtEnvFlags override_flags = parse_rx7800xt_env_flags();
    CHECK(!override_flags.trustkl_topk);
    CHECK(!override_flags.kv_tiered_pager);
    CHECK(!trustkl_enabled_from_env());
    CHECK(!is_rx7800xt_kv_pager_enabled());
    clear_all_common_env();

    // Safety audit: Linux ROCm 10.2.0 clean pass
    SafetyAuditInput linux_ok{};
    linux_ok.platform = PlatformKind::LinuxRocm;
    linux_ok.vram_mib = 15872;
    linux_ok.ram_mib = 28160;
    linux_ok.swap_used_mib = 0;
    linux_ok.weight_quant = "UD-IQ3_S";
    CHECK(audit_rx7800xt_safety(linux_ok).ok);

    // Safety audit: Win11 WDDM requires STRATA_HIP_GRAPH=0 and <= 14848 MiB
    SafetyAuditInput win_bad{};
    win_bad.platform = PlatformKind::Win11Wddm;
    win_bad.vram_mib = 15000;
    win_bad.ram_mib = 26112;
    win_bad.swap_used_mib = 128;
    win_bad.weight_quant = "IQ2_XS";
    const SafetyAuditResult win_res = audit_rx7800xt_safety(win_bad);
    CHECK(!win_res.ok);
    CHECK(win_res.violations.size() >= 4);

    set_env_var("GPU_MAX_HW_QUEUES", "6");
    set_env_var("HSA_OVERRIDE_GFX_VERSION", "11.0.0");
    set_env_var("STRATA_HIP_GRAPH", "0");
    SafetyAuditInput win_env_bad{};
    win_env_bad.platform = PlatformKind::Win11Wddm;
    win_env_bad.vram_mib = 14848;
    win_env_bad.ram_mib = 26112;
    win_env_bad.swap_used_mib = 0;
    const SafetyAuditResult env_res = audit_rx7800xt_safety(win_env_bad);
    CHECK(!env_res.ok);
    CHECK(env_res.violations.size() == 2);
    clear_all_common_env();

    // RDNA3 Wave32 hardware spec & MALL policy sanity
    CHECK(Gfx1101HardwareSpec::kNumCus == 60U);
    CHECK(Gfx1101HardwareSpec::kNumWgps == 30U);
    CHECK(Gfx1101HardwareSpec::kWaveSize == 32U);
    CHECK(Gfx1101HardwareSpec::vgpr_within_guardrail(64U));
    CHECK(!Gfx1101HardwareSpec::vgpr_within_guardrail(80U));
    CHECK(cache_hint_for(MallCachePolicy::NT_STREAMING).use_nontemporal_load);
    CHECK(!cache_hint_for(MallCachePolicy::HOT_PIN).use_nontemporal_load);
}

// ============================================================================
// 2. Linux/Win11 0-SSD & WDDM Anti-Sawtooth Invariants
// ============================================================================
void test_os_mem_guard_and_wddm() {
    clear_all_common_env();

    const char* meminfo_ok =
        "MemTotal:       32768000 kB\n"
        "MemAvailable:   29000000 kB\n"
        "SwapTotal:       8388608 kB\n"
        "SwapFree:        8388608 kB\n";
    const LinuxMemInfo info_ok = parse_proc_meminfo_string(meminfo_ok);
    CHECK(info_ok.parsed_ok());
    CHECK(info_ok.swap_used_kib() == 0ULL);
    CHECK(verify_swap_used_zero(info_ok));

    const ZeroSsdCheckResult z_ok = verify_linux_zero_ssd_budget(info_ok, 24000ULL);
    CHECK(z_ok.ok);
    CHECK(z_ok.swap_zero);
    CHECK(z_ok.within_ram_cap);

    const char* meminfo_swap =
        "MemTotal:       32768000 kB\n"
        "MemAvailable:   16000000 kB\n"
        "SwapTotal:       8388608 kB\n"
        "SwapFree:        8000000 kB\n";
    const LinuxMemInfo info_swap = parse_proc_meminfo_string(meminfo_swap);
    CHECK(info_swap.parsed_ok());
    CHECK(info_swap.swap_used_kib() == 388608ULL);
    CHECK(!verify_swap_used_zero(info_swap));
    CHECK(!verify_linux_zero_ssd_budget(info_swap, 12000ULL).ok);

    // WDDM anti-sawtooth guard (14,848 MiB ceiling, 768 MiB reserve -> 14,080 MiB soft limit)
    WddmAntiSawtoothGuard guard(14848ULL, 768ULL, 768ULL);
    CHECK(guard.ceiling_bytes() == 14848ULL * kMiB);
    CHECK(guard.soft_limit_bytes() == 14080ULL * kMiB);
    CHECK(guard.low_watermark_bytes() == 13312ULL * kMiB);
    CHECK(guard.try_acquire(13500ULL * kMiB));
    CHECK(!guard.is_throttled());
    CHECK(!guard.try_acquire(1000ULL * kMiB));
    CHECK(guard.is_throttled());
    guard.on_free(1000ULL * kMiB);  // drops to 12,500 MiB <= 13,312 MiB low watermark
    CHECK(!guard.is_throttled());

    // WDDM DXGI reclaim tracker detects Shrink<->Grow oscillation
    WddmDxgiReclaimTracker reclaim(256ULL * kMiB, 5000ULL);
    reclaim.on_alloc(4096ULL * kMiB);
    reclaim.observe_dxgi_free(2048ULL * kMiB);
    reclaim.on_free(512ULL * kMiB);
    CHECK(reclaim.is_reclaim_hold_active());
    reclaim.observe_dxgi_free(1536ULL * kMiB);
    CHECK(reclaim.sawtooth_events() >= 1ULL);
    CHECK(reclaim.should_suppress_regrow(512ULL * kMiB));

    // Win32 2 MiB large-page planner
    const Win32LargePagePlan lp_off = advise_win32_large_pages(5ULL * kMiB, false);
    CHECK(!lp_off.use_large_pages);
    CHECK(lp_off.page_size_bytes == kWin32StandardPageBytes);

    const Win32LargePagePlan lp_on = advise_win32_large_pages(5ULL * kMiB, true);
    CHECK(lp_on.use_large_pages);
    CHECK(lp_on.page_size_bytes == kWin32LargePageBytes);
    CHECK(lp_on.aligned_bytes == 6ULL * kMiB);
    CHECK(lp_on.page_count == 3ULL);
}

// ============================================================================
// 3. Zen5 64B Mailbox & Dual-Stream Deterministic Merge
// ============================================================================
void test_zen5_mailbox_and_dual_stream() {
    clear_all_common_env();

    CHECK(alignof(ZeroCopyDoorbellSlab) == 64);
    CHECK(sizeof(ZeroCopyDoorbellSlab) == 256);
    CHECK(alignof(ZeroCopyMoeMailboxSlot) == 64);

    const Zen5CorePinningPlan pin = make_ryzen7_9700x_pinning_plan();
    CHECK(pin.is_disjoint());
    CHECK(pin.worker_core_count == 7U);
    CHECK(pin.gpu_core_index == 7U);

    const auto spin_linux = plan_zen5_adaptive_spin(false);
    const auto spin_win11 = plan_zen5_adaptive_spin(true);
    CHECK(spin_linux.hot_spin_iters > spin_win11.hot_spin_iters);
    CHECK(spin_win11.sleep_backoff_us > spin_linux.sleep_backoff_us);

    // Hybrid cost model: SwapUsed == 0 on both platforms
    const HybridLayerCostModel cost_linux(make_qwen4_moe_geometry(8ULL * 1024ULL * 1024ULL),
                                          make_platform_caps(TargetPlatform::LinuxRocm102));
    const HybridPlacementPlan plan_linux = cost_linux.compute_placement();
    CHECK(plan_linux.swap_used_bytes == 0ULL);
    CHECK(plan_linux.fits_without_swap);

    // Dual-stream deterministic merge: ((shared + gpu_hot) + cpu_cold)
    ColdWorkerPoolHarness pool(2, plan_zen5_adaptive_spin(false));
    pool.set_worker_callback([](ZeroCopyMoeMailboxSlot& slot) {
        for (uint32_t i = 0; i < slot.hidden_dim; ++i) {
            slot.cold_output[i] = 0.25f * slot.input_hidden[i];
        }
    });
    CHECK(pool.start());

    Zen5EnvGuards env;
    env.zen5_cold_enabled = true;
    env.dual_stream_enabled = true;
    DualStreamLayerDispatcher dispatcher(&pool, env);

    ZeroCopyMoeMailboxSlot slot;
    slot.reset();
    slot.layer_idx = 3;
    slot.hidden_dim = 16;
    slot.top_k = 4;
    slot.expert_ids = {1, 2, 3, 4};
    slot.expert_weights = {0.4f, 0.3f, 0.2f, 0.1f};
    slot.is_cold_expert = {0, 0, 1, 1};
    for (uint32_t i = 0; i < slot.hidden_dim; ++i) {
        slot.input_hidden[i] = static_cast<float>(i + 1) * 0.5f;
    }

    auto gpu_eval = [](ZeroCopyMoeMailboxSlot& s) {
        for (uint32_t i = 0; i < s.hidden_dim; ++i) {
            s.shared_output[i] = 0.5f * s.input_hidden[i];
            s.hot_output[i] = 0.25f * s.input_hidden[i];
        }
    };

    std::vector<float> out_a(slot.hidden_dim, 0.0f);
    std::vector<float> out_b(slot.hidden_dim, 0.0f);
    CHECK(dispatcher.dispatch_layer(slot, out_a.data(), gpu_eval));
    CHECK(dispatcher.dispatch_layer(slot, out_b.data(), gpu_eval));

    for (uint32_t i = 0; i < slot.hidden_dim; ++i) {
        CHECK(out_a[i] == out_b[i]);
        CHECK(std::abs(out_a[i] - slot.input_hidden[i]) < 1e-6f);
    }

    pool.stop();
}

// ============================================================================
// 4. Cleanroom PHOTON-R + Convex Zero-Breaker + Separable DC + Water-Filling
// ============================================================================
void test_photon_cleanroom_and_water_filling() {
    // 4a. Dual-Slot Min-Entropy Split (C_b = 32 tokens -> 2 slots)
    const std::size_t C_b = 32;
    const std::size_t dim = 16;
    std::vector<std::vector<double>> keys(C_b, std::vector<double>(dim, 0.0));
    std::vector<std::vector<double>> vals(C_b, std::vector<double>(dim, 0.0));
    for (std::size_t i = 0; i < C_b; ++i) {
        const double cluster = (i < 16) ? -2.0 : 2.0;
        for (std::size_t d = 0; d < dim; ++d) {
            keys[i][d] = cluster + 0.05 * static_cast<double>((i + d) % 5);
            vals[i][d] = 0.1 * static_cast<double>(i) + 0.01 * static_cast<double>(d);
        }
    }

    DualSlotMinEntropySplit splitter(C_b, 48);
    const DualSlotSplitResult split = splitter.split_tokens(keys, vals, 0.0);
    CHECK(split.valid);
    CHECK(std::abs(split.total_mass - static_cast<double>(C_b)) < 1e-9);
    CHECK(std::abs((split.slot1.mass + split.slot2.mass) - static_cast<double>(C_b)) < 1e-9);
    CHECK(split.within_sse <= split.total_sse + 1e-9);
    CHECK(split.entropy_reduction > 0.5);

    // 4b. Semigroup Parent Compaction across all 4 residual edge cases (G = 16)
    SemigroupParentCompactor compactor(16, 48);
    std::vector<KvSlot> parent_slots = {split.slot1, split.slot2};

    auto make_residual = [&](std::size_t k_p) {
        std::vector<KvSlot> res_slots;
        for (std::size_t c = 0; c < k_p; ++c) {
            KvSlot s1 = split.slot1;
            KvSlot s2 = split.slot2;
            s1.phase_center = 100.0 + static_cast<double>(c * 2);
            s2.phase_center = 101.0 + static_cast<double>(c * 2);
            res_slots.push_back(std::move(s1));
            res_slots.push_back(std::move(s2));
        }
        return res_slots;
    };

    const RecomposeResult r0 = compactor.recompose_with_residual(parent_slots, make_residual(0), 0);
    CHECK(r0.valid && r0.edge_case == ResidualEdgeCase::EmptyZero && !r0.promoted_to_parent);
    CHECK(std::abs(r0.total_mass - 32.0) < 1e-9);

    const RecomposeResult r5 = compactor.recompose_with_residual(parent_slots, make_residual(5), 5);
    CHECK(r5.valid && r5.edge_case == ResidualEdgeCase::PartialInterior && !r5.promoted_to_parent);
    CHECK(std::abs(r5.total_mass - 32.0 * 6.0) < 1e-9);

    const RecomposeResult r15 = compactor.recompose_with_residual(parent_slots, make_residual(15), 15);
    CHECK(r15.valid && r15.edge_case == ResidualEdgeCase::BoundaryMinusOne && !r15.promoted_to_parent);
    CHECK(std::abs(r15.total_mass - 32.0 * 16.0) < 1e-9);

    const RecomposeResult r16 = compactor.recompose_with_residual(parent_slots, make_residual(16), 16, true);
    CHECK(r16.valid && r16.edge_case == ResidualEdgeCase::FullGroupCompact && r16.promoted_to_parent);
    CHECK(r16.slots.size() == 2);
    CHECK(std::abs(r16.total_mass - 32.0 * 17.0) < 1e-9);

    // 4c. Post-RoPE Convex Zero-Breaker (0 violations after repair)
    PostRoPeConvexZeroBreaker convex_guard(1e-9);
    std::vector<double> breaker_key(dim, 10.0);  // Deliberately outside raw convex hull
    const ConvexHullCheckResult ch = convex_guard.verify_and_enforce(breaker_key, keys);
    CHECK(ch.violations_before > 0);
    CHECK(ch.repaired);
    CHECK(ch.violations_after == 0);
    CHECK(ch.slot_norm_after <= ch.max_raw_norm + 1e-9);

    // 4d. Separable RoPE DC Corrector (Partial-RoPE: head_dim=32, rope_dim=16)
    RopeDcParams rope_p{};
    rope_p.head_dim = 32;
    rope_p.rope_dim = 16;
    rope_p.mode = RopeMode::Partial;
    SeparableRopeDcCorrector dc_corr(rope_p);

    std::vector<std::vector<double>> ref_k(8, std::vector<double>(32, 0.0));
    std::vector<std::vector<double>> app_k(2, std::vector<double>(32, 0.0));
    for (std::size_t i = 0; i < 8; ++i) {
        for (std::size_t d = 0; d < 32; ++d) {
            ref_k[i][d] = std::sin(0.3 * static_cast<double>(i + 1) + 0.1 * static_cast<double>(d));
        }
        dc_corr.apply_rope(ref_k[i], static_cast<double>(i), false);
    }
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t d = 0; d < 32; ++d) {
            app_k[i][d] = 0.25 * static_cast<double>(i + 1);
        }
    }
    const DcCorrectionReport dc_rep = dc_corr.correct_separable(ref_k, app_k, {4.0, 4.0});
    CHECK(dc_rep.valid);
    CHECK(dc_rep.delta_dc_rotary < 1e-10);
    CHECK(dc_rep.delta_dc_nope < 1e-10);
    CHECK(dc_rep.delta_dc_total < 1e-10);

    // 4e. Distributed Quota Water-Filling promotion & H2D DMA coalescing
    std::vector<KvPageDescriptor> pages;
    for (uint32_t pid = 0; pid < 8; ++pid) {
        KvPageDescriptor p{};
        p.page_id = pid;
        p.layer_id = (pid < 4) ? 0u : 1u;
        p.token_start = pid * kPageTokens;
        p.token_count = kPageTokens;
        p.tier = KvTier::Tier2_HostPinned;
        p.precision = KvPrecision::OctavePolar3_5;
        p.byte_size = 4096u;
        p.host_offset_bytes = static_cast<uint64_t>(pid) * 4096ULL;
        p.attention_salience = (pid == 0 || pid == 4) ? 10.0f : 5.0f;
        pages.push_back(p);
    }
    // Add an evictable Tier 1 page so eviction path is also exercised
    KvPageDescriptor t1{};
    t1.page_id = 99;
    t1.layer_id = 0;
    t1.token_start = 0;
    t1.token_count = kPageTokens;
    t1.tier = KvTier::Tier1_VramCompressed;
    t1.precision = KvPrecision::OctavePolar3_5;
    t1.byte_size = 4096u;
    t1.attention_salience = 0.1f;
    pages.push_back(t1);

    WaterFillerConfig wf_cfg{};
    wf_cfg.min_layer_quota_bytes = 4096ULL;
    DistributedQuotaWaterFiller filler(wf_cfg);
    const WaterFillPlanResult wf = filler.plan(pages, 16384ULL, 12288ULL, 4096ULL);
    CHECK(wf.promoted_page_ids.size() == 4);
    CHECK(wf.promoted_bytes == 16384ULL);
    CHECK(!wf.coalesced_h2d_runs.empty());
    CHECK(!wf.evicted_tier1_page_ids.empty());
}

// ============================================================================
// 5. Adaptive Spec Short-Output Guard, Gemma4 Q4_0 Rejection & Trust-KL Bounds
// ============================================================================
void test_spec_gemma4_and_trustkl() {
    // 5a. Short-output guard & MiniCPM5 DSpark RAM-spill step-down
    auto minicpm_spec = AdaptiveDraftWidthController::for_family(SpecModelFamily::MiniCpm5DSpark);
    CHECK(minicpm_spec.select_draft_width(16) == 0);   // short-output guard
    CHECK(minicpm_spec.select_draft_width(128) == 7);  // initial width 7
    minicpm_spec.set_ram_spill(true, false);
    CHECK(minicpm_spec.select_draft_width(128) == 5);  // 7 -> 5 under RAM spill
    minicpm_spec.set_ram_spill(true, true);
    CHECK(minicpm_spec.select_draft_width(128) == 4);  // 5 -> 4 under severe spill

    auto gemma_spec = AdaptiveDraftWidthController::for_family(SpecModelFamily::Gemma4GMtp);
    CHECK(gemma_spec.select_draft_width(128) == 3);
    gemma_spec.set_ram_spill(true, false);
    CHECK(gemma_spec.select_draft_width(128) == 2);

    // 5b. PhaseAwareTempController (<think> & <|channel>thought)
    PhaseAwareTempController phase_ctrl;
    CHECK(phase_ctrl.phase() == DecodePhase::Answer);
    CHECK(std::abs(phase_ctrl.current_temp() - 0.6) < 1e-9);
    CHECK(phase_ctrl.on_text("<|channel>thought"));
    CHECK(phase_ctrl.phase() == DecodePhase::Think);
    CHECK(std::abs(phase_ctrl.current_temp() - 0.9) < 1e-9);
    const std::vector<std::string_view> pieces = {"ok", "<channel|", "after"};
    CHECK(phase_ctrl.bound_accepted(3, pieces) == 2);  // clamped at transition token

    // 5c. Lossless speculative verify (Delta-KLD = 0.0)
    SpecVerifyStep s0{1, {0.1, 0.8, 0.1}, {0.1, 0.8, 0.1}};
    SpecVerifyStep s1{2, {0.7, 0.2, 0.1}, {0.2, 0.2, 0.6}};
    const SpecVerifyResult vr = verify_speculative_lossless({s0, s1}, {}, true);
    CHECK(vr.accepted_count == 1);
    CHECK(vr.correction_token == 0);
    CHECK(!vr.all_accepted);

    // 5d. Gemma4 Q4_0 & K8V4 KV rejection (both env_guard & kv_tiered_pager)
    CHECK(!is_kv_quant_allowed(ModelFamilyPolicy::Gemma4_26B_A4B, "Q4_0"));
    CHECK(!is_kv_quant_allowed(ModelFamilyPolicy::Gemma4_26B_A4B, "K8V4"));
    CHECK(!is_kv_quant_allowed(ModelFamilyPolicy::Gemma4_12B, "Q4_0"));
    CHECK(is_kv_quant_allowed(ModelFamilyPolicy::Gemma4_12B, "Q8_0"));
    CHECK(is_kv_quant_allowed(ModelFamilyPolicy::MiniCPM5_15B_A25B, "Q8_0"));

    const auto gemma_global = ModelKvConstraintPolicy::for_gemma4_global_d512();
    CHECK(!gemma_global.is_precision_allowed(KvPrecision::Q4_0));
    CHECK(!gemma_global.is_precision_allowed(KvPrecision::K8V4));
    CHECK(gemma_global.sanitize_precision(KvPrecision::Q4_0) == KvPrecision::Q8_0);
    CHECK(gemma_global.sanitize_precision(KvPrecision::K8V4) == KvPrecision::Q8_0);

    // 5e. Trust-KL bounds across 128E (Gemma4), 160E (MiniCPM5), 256E (Qwen4)
    const TrustKlDynamicPruner::Config cfgs[3] = {
        TrustKlDynamicPruner::Config::gemma4(true),    // 128E, K=8, min_active=6
        TrustKlDynamicPruner::Config::minicpm5(true),  // 160E, K=16, min_active=10
        TrustKlDynamicPruner::Config::qwen4(true),     // 256E, K=8, min_active=6
    };
    const double target_sums[3] = {1.0, 3.66, 1.0};

    for (int idx = 0; idx < 3; ++idx) {
        const auto& cfg = cfgs[idx];
        const double target_sum = target_sums[idx];

        // Build top-K distribution with 2 small CPU-cold tail experts
        std::vector<TrustKlDynamicPruner::ExpertSlot> slots(cfg.top_k);
        double raw_sum = 0.0;
        for (std::uint32_t k = 0; k < cfg.top_k; ++k) {
            slots[k].expert_id = k;
            slots[k].is_vram_hot = (k < cfg.top_k - 2);
            slots[k].weight = (k < cfg.top_k - 2) ? (1.0 / static_cast<double>(k + 1)) : 0.015;
            raw_sum += slots[k].weight;
        }
        for (auto& sl : slots) {
            sl.weight *= (target_sum / raw_sum);
        }

        // Default-OFF check
        auto off_cfg = cfg;
        off_cfg.enabled = false;
        TrustKlDynamicPruner off_pruner(off_cfg);
        const auto off_res = off_pruner.prune(slots);
        CHECK(!off_res.pruning_applied);
        CHECK(off_res.kept.size() == cfg.top_k);

        // Enabled check: bounded by 0.5 * dropped_mass^2 <= 0.005 & sum preserved
        TrustKlDynamicPruner on_pruner(cfg);
        const auto on_res = on_pruner.prune(slots);
        CHECK(on_res.pruning_applied);
        CHECK(!on_res.backed_off);
        CHECK(on_res.estimated_kld <= 0.005 + 1e-12);
        CHECK(0.5 * on_res.dropped_mass * on_res.dropped_mass <= 0.005 + 1e-12);
        CHECK(on_res.kept.size() >= cfg.min_active_experts);
        CHECK(std::abs(on_res.renormalized_weight_sum - target_sum) < 1e-6);

        // High-entropy guard: uniform weights -> H(p)/ln(K) == 1.0 > 0.98 -> back off
        std::vector<TrustKlDynamicPruner::ExpertSlot> uniform_slots(cfg.top_k);
        for (std::uint32_t k = 0; k < cfg.top_k; ++k) {
            uniform_slots[k].expert_id = k;
            uniform_slots[k].weight = target_sum / static_cast<double>(cfg.top_k);
            uniform_slots[k].is_vram_hot = false;
        }
        const auto uni_res = on_pruner.prune(uniform_slots);
        CHECK(uni_res.backed_off);
        CHECK(!uni_res.pruning_applied);
        CHECK(uni_res.kept.size() == cfg.top_k);
    }

    // 5f. MiraHotStageCache 85/15 split & ZipfEmaHotsetTracker VRAM cap
    MiraHotStageCache cache(4, 128, 0.85, 2, 20);
    const auto split_l0 = cache.layer_split(0);
    CHECK(split_l0.hot_capacity == 17);
    CHECK(split_l0.stage_capacity == 3);
    CHECK(cache.access(0, 5) == MiraHotStageCache::AccessOutcome::MissCold);
    CHECK(cache.access(0, 5) == MiraHotStageCache::AccessOutcome::PromotedToHot);
    CHECK(cache.is_hot(0, 5));

    ZipfEmaHotsetTracker tracker(4, 128);
    tracker.record_access(0, 5, 1.0);
    const auto hot_plan = tracker.solve_hotset_counts(10.0, 14000.0, ZipfEmaHotsetTracker::OsPlatform::Win11);
    CHECK(hot_plan.within_vram_cap);
    CHECK(hot_plan.total_estimated_vram_mib <= 14848.0 + 1e-6);
}

}  // namespace

int main() {
    test_env_flags_aliases_and_safety();
    test_os_mem_guard_and_wddm();
    test_zen5_mailbox_and_dual_stream();
    test_photon_cleanroom_and_water_filling();
    test_spec_gemma4_and_trustkl();

    if (g_failures == 0) {
        std::printf("[PASS] rx7800xt_common_core_test: %d checks passed.\n", g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] rx7800xt_common_core_test: %d/%d checks failed.\n",
                 g_failures, g_checks);
    return 1;
}
