// engine/tests/wave_n_pkg_n2_runtime_hooks_test.cpp
//
// Wave N Package N2 + Wave P Package P1 Verification Test:
// Super-Simple Unified Runtime Switchboard & Minimal Engine Hook (pr18_runtime_hooks.hpp)
// with Wave O (O1 DFlash-2, O2 ReMoE Trust-KL, O3 Fused GDN gfx1101) integration.
// Target: AMD Radeon RX 7800 XT (gfx1101, 14848 MiB) + Ryzen 7 9700X (Windows 11)

#include "strata/core/pr18_runtime_hooks.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace strata::core;

int g_failures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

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

void clear_all_pr18_env() {
    set_env_var(kEnvPr18Pack, nullptr);
    set_env_var(kEnvRdna3MallPin, nullptr);
    set_env_var(kEnvOnlineHotsetTracker, nullptr);
    set_env_var(kEnvElasticVramRebalance, nullptr);
    set_env_var(kEnvColdDynamicTopK, nullptr);
    set_env_var(kEnvMixedColdQuant, nullptr);
    set_env_var(kEnvQwen427BDensePlanner, nullptr);
    set_env_var(kEnvDFlash2BlockDraft, nullptr);
    set_env_var(kEnvFusedGdnGfx1101, nullptr);
    set_env_var(kEnvRemoeTrustKlRouter, nullptr);
}

void test_pack_mode_off_default() {
    std::printf("--- Test 1: STRATA_PR18_PACK unset / \"\" / \"off\" (DEFAULT) ---\n");
    const char* cases[] = {nullptr, "", "off", "OFF", "unknown_value"};
    for (const char* val : cases) {
        clear_all_pr18_env();
        if (val != nullptr) {
            set_env_var(kEnvPr18Pack, val);
        }
        Pr18RuntimeHooks hooks;
        const auto& f = hooks.flags();
        CHECK(f.pack_mode == Pr18PackMode::Off);
        CHECK(!f.any_feature_enabled());
        CHECK(!f.rdna3_mall_pin);
        CHECK(!f.online_hotset_tracker);
        CHECK(!f.elastic_vram_rebalance);
        CHECK(!f.cold_dynamic_topk);
        CHECK(!f.mixed_cold_quant);
        CHECK(!f.qwen4_27b_dense_planner);
        CHECK(!f.dflash2_block_draft);
        CHECK(!f.fused_gdn_gfx1101);
        CHECK(!f.remoe_trustkl_router);
        CHECK(f.remoe_tier == TrustKlTier::Disabled);

        const auto load = hooks.on_model_load(14848.0, false, 4096u);
        CHECK(load.estimated_delta_kld == 0.0);
        CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
        CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
        CHECK(!load.mall_plan.enabled);
        CHECK(!load.elastic_plan.enabled);
        CHECK(!load.mixed_quant_plan.enabled);
        CHECK(!load.dflash2_plan.active);
        CHECK(load.dflash2_plan.delta_kld == 0.0);
        CHECK(!load.fused_gdn_plan.active);
        CHECK(load.fused_gdn_plan.delta_kld == 0.0);

        if (val == nullptr) {
            const std::string banner = hooks.format_startup_banner();
            CHECK(banner.find('\n') == std::string::npos);
            CHECK(banner.find("pack=off") != std::string::npos);
            CHECK(banner.find("o1_dflash2=0") != std::string::npos);
            CHECK(banner.find("o2_remoe=off") != std::string::npos);
            CHECK(banner.find("o3_gdn=0") != std::string::npos);
            CHECK(banner.find("vram_cap=14848MiB") != std::string::npos);
            std::printf("  Banner (off): %s\n", banner.c_str());
        }
    }
    std::printf("[PASS] Test 1\n");
}

void test_pack_mode_zero_kld() {
    std::printf("--- Test 2: STRATA_PR18_PACK=zero_kld (M1+M2+L1+O1+O3, Delta-KLD=0.0) ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "zero_kld");

    Pr18RuntimeHooks hooks;
    const auto& f = hooks.flags();
    CHECK(f.pack_mode == Pr18PackMode::ZeroKld);
    CHECK(f.any_feature_enabled());
    CHECK(f.rdna3_mall_pin);
    CHECK(f.online_hotset_tracker);
    CHECK(f.elastic_vram_rebalance);
    CHECK(!f.cold_dynamic_topk);
    CHECK(!f.mixed_cold_quant);
    CHECK(!f.qwen4_27b_dense_planner);
    CHECK(f.dflash2_block_draft);
    CHECK(f.fused_gdn_gfx1101);
    CHECK(!f.remoe_trustkl_router);
    CHECK(f.remoe_tier == TrustKlTier::Disabled);

    const auto load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.estimated_delta_kld == 0.0);
    CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.mall_plan.enabled);
    CHECK(load.mall_plan.delta_kld == 0.0);
    CHECK(load.mall_plan.pinned_tensor_count > 0);
    CHECK(load.elastic_plan.enabled);
    CHECK(load.elastic_plan.delta_kld == 0.0);
    CHECK(!load.mixed_quant_plan.enabled);
    CHECK(load.dflash2_plan.active);
    CHECK(load.dflash2_plan.vram_fit);
    CHECK(load.dflash2_plan.delta_kld == 0.0);
    CHECK(load.dflash2_plan.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.fused_gdn_plan.active);
    CHECK(!load.fused_gdn_plan.uses_hip_graphs);
    CHECK(load.fused_gdn_plan.delta_kld == 0.0);

    const std::string banner = hooks.format_startup_banner();
    CHECK(banner.find('\n') == std::string::npos);
    CHECK(banner.find("pack=zero_kld") != std::string::npos);
    CHECK(banner.find("o1_dflash2=1") != std::string::npos);
    CHECK(banner.find("o2_remoe=off") != std::string::npos);
    CHECK(banner.find("o3_gdn=1") != std::string::npos);
    std::printf("  Banner (zero_kld): %s\n", banner.c_str());
    std::printf("[PASS] Test 2\n");
}

void test_pack_mode_gold() {
    std::printf("--- Test 3: STRATA_PR18_PACK=gold (zero_kld+K1+K2/L2 Gold+O2 Gold) ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    const auto& f = hooks.flags();
    CHECK(f.pack_mode == Pr18PackMode::Gold);
    CHECK(f.rdna3_mall_pin);
    CHECK(f.online_hotset_tracker);
    CHECK(f.elastic_vram_rebalance);
    CHECK(f.cold_dynamic_topk);
    CHECK(f.mixed_cold_quant);
    CHECK(f.qwen4_27b_dense_planner);
    CHECK(f.dflash2_block_draft);
    CHECK(f.fused_gdn_gfx1101);
    CHECK(f.remoe_trustkl_router);
    CHECK(f.remoe_tier == TrustKlTier::GoldAutoAccept);
    CHECK(f.cold_quant_format == ExpertQuantFormat::IQ3_M);

    const auto load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.estimated_delta_kld > 0.0);
    CHECK(load.estimated_delta_kld <= kFixedBaselineKldGoldCap);
    CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.mixed_quant_plan.enabled);
    CHECK(load.mixed_quant_plan.plan_valid);
    CHECK(load.mixed_quant_plan.applied_cold_format == ExpertQuantFormat::IQ3_M);
    CHECK(load.dflash2_plan.active);
    CHECK(load.fused_gdn_plan.active);

    const std::string banner = hooks.format_startup_banner();
    CHECK(banner.find('\n') == std::string::npos);
    CHECK(banner.find("pack=gold") != std::string::npos);
    CHECK(banner.find("IQ3_M") != std::string::npos);
    CHECK(banner.find("o1_dflash2=1") != std::string::npos);
    CHECK(banner.find("o2_remoe=GoldAutoAccept") != std::string::npos);
    CHECK(banner.find("o3_gdn=1") != std::string::npos);
    std::printf("  Banner (gold): %s\n", banner.c_str());
    std::printf("[PASS] Test 3\n");
}

void test_pack_mode_silver() {
    std::printf("--- Test 4: STRATA_PR18_PACK=silver (zero_kld+K1+K2/L2 Silver+O2 Silver) ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "silver");

    Pr18RuntimeHooks hooks;
    const auto& f = hooks.flags();
    CHECK(f.pack_mode == Pr18PackMode::Silver);
    CHECK(f.rdna3_mall_pin);
    CHECK(f.online_hotset_tracker);
    CHECK(f.elastic_vram_rebalance);
    CHECK(f.cold_dynamic_topk);
    CHECK(f.mixed_cold_quant);
    CHECK(f.qwen4_27b_dense_planner);
    CHECK(f.dflash2_block_draft);
    CHECK(f.fused_gdn_gfx1101);
    CHECK(f.remoe_trustkl_router);
    CHECK(f.remoe_tier == TrustKlTier::SilverAcceptable);
    CHECK(f.cold_quant_format == ExpertQuantFormat::IQ3_S);

    const auto load = hooks.on_model_load(14848.0, false, 32768u);
    CHECK(load.estimated_delta_kld > kFixedBaselineKldGoldCap);
    CHECK(load.estimated_delta_kld <= kFixedBaselineKldSilverCap);
    CHECK(load.kld_tier == FixedBaselineKldTier::SilverAcceptable);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.mixed_quant_plan.enabled);
    CHECK(load.mixed_quant_plan.plan_valid);
    CHECK(load.mixed_quant_plan.applied_cold_format == ExpertQuantFormat::IQ3_S);
    CHECK(load.dflash2_plan.active);
    CHECK(load.fused_gdn_plan.active);

    const std::string banner = hooks.format_startup_banner();
    CHECK(banner.find('\n') == std::string::npos);
    CHECK(banner.find("pack=silver") != std::string::npos);
    CHECK(banner.find("IQ3_S") != std::string::npos);
    CHECK(banner.find("o1_dflash2=1") != std::string::npos);
    CHECK(banner.find("o2_remoe=SilverAcceptable") != std::string::npos);
    CHECK(banner.find("o3_gdn=1") != std::string::npos);
    std::printf("  Banner (silver): %s\n", banner.c_str());
    std::printf("[PASS] Test 4\n");
}

void test_individual_env_override_precedence() {
    std::printf("--- Test 5: Individual env var override precedence (all 9 flags) ---\n");
    // Case A: STRATA_PR18_PACK=gold + STRATA_COLD_DYNAMIC_TOPK=0 + STRATA_REMOE_TRUSTKL_ROUTER=0
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");
    set_env_var(kEnvColdDynamicTopK, "0");
    set_env_var(kEnvRemoeTrustKlRouter, "0");

    Pr18RuntimeHooks hooks;
    const auto& f = hooks.flags();
    CHECK(f.pack_mode == Pr18PackMode::Gold);
    CHECK(f.any_env_override_applied);
    CHECK(!f.cold_dynamic_topk);
    CHECK(!f.remoe_trustkl_router);
    CHECK(f.remoe_tier == TrustKlTier::Disabled);
    CHECK(f.rdna3_mall_pin);
    CHECK(f.online_hotset_tracker);
    CHECK(f.elastic_vram_rebalance);
    CHECK(f.mixed_cold_quant);
    CHECK(f.qwen4_27b_dense_planner);
    CHECK(f.dflash2_block_draft);
    CHECK(f.fused_gdn_gfx1101);

    hooks.on_model_load(14848.0, false, 4096u);
    const std::vector<RoutedExpertCandidate> cands = {
        {1, 0.35, true}, {2, 0.25, true}, {3, 0.16, true}, {4, 0.10, false},
        {5, 0.06, false}, {6, 0.05, false}, {7, 0.018, false}, {8, 0.012, false}
    };
    const auto route = hooks.on_layer_route(0u, cands);
    CHECK(!route.pruning_applied);
    CHECK(route.dropped_cold_count == 0);
    CHECK(route.kept_experts.size() == 8u);
    CHECK(route.hotset_recorded);
    CHECK(route.routing_kld_estimate == 0.0);

    // Case B: STRATA_PR18_PACK=off + STRATA_RDNA3_MALL_PIN=1 + STRATA_DFLASH2_BLOCK_DRAFT=1 + STRATA_FUSED_GDN_GFX1101=1
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "off");
    set_env_var(kEnvRdna3MallPin, "1");
    set_env_var(kEnvDFlash2BlockDraft, "1");
    set_env_var(kEnvFusedGdnGfx1101, "1");
    Pr18RuntimeHooks hooks_b;
    CHECK(hooks_b.flags().rdna3_mall_pin);
    CHECK(hooks_b.flags().dflash2_block_draft);
    CHECK(hooks_b.flags().fused_gdn_gfx1101);
    CHECK(!hooks_b.flags().online_hotset_tracker);
    CHECK(!hooks_b.flags().elastic_vram_rebalance);
    CHECK(!hooks_b.flags().cold_dynamic_topk);
    CHECK(!hooks_b.flags().mixed_cold_quant);
    CHECK(!hooks_b.flags().remoe_trustkl_router);
    CHECK(hooks_b.flags().any_env_override_applied);

    // Case C: STRATA_PR18_PACK=zero_kld + STRATA_REMOE_TRUSTKL_ROUTER=1 -> safe Gold tier fallback
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "zero_kld");
    set_env_var(kEnvRemoeTrustKlRouter, "1");
    Pr18RuntimeHooks hooks_c;
    CHECK(hooks_c.flags().remoe_trustkl_router);
    CHECK(hooks_c.flags().remoe_tier == TrustKlTier::GoldAutoAccept);

    std::printf("  Override gold+k1=0+o2=0 banner: %s\n", hooks.format_startup_banner().c_str());
    std::printf("[PASS] Test 5\n");
}

void test_context_resize_4k_128k_1m() {
    std::printf("--- Test 6: Context resize 4K -> 128K -> 1M (peak_vram <= 14848 MiB) ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "zero_kld");

    Pr18RuntimeHooks hooks;
    hooks.on_model_load(14848.0, false, 4096u);

    const auto p4k = hooks.on_context_resize(4096u);
    const auto p128k = hooks.on_context_resize(131072u);
    const auto p1m = hooks.on_context_resize(1048576u);

    CHECK(p4k.valid && p128k.valid && p1m.valid);
    CHECK(p4k.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(p128k.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(p1m.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(!p4k.host_weight_reload_required);
    CHECK(!p128k.host_weight_reload_required);
    CHECK(!p1m.host_weight_reload_required);
    CHECK(p4k.delta_kld == 0.0 && p128k.delta_kld == 0.0 && p1m.delta_kld == 0.0);

    // KV pool grows monotonically; expert pool yields smoothly
    CHECK(p4k.kv_cache_pool_mib < p128k.kv_cache_pool_mib);
    CHECK(p128k.kv_cache_pool_mib < p1m.kv_cache_pool_mib);
    CHECK(p4k.resident_experts > p128k.resident_experts);
    CHECK(p128k.resident_experts > p1m.resident_experts);
    CHECK(p1m.resident_experts > 0);

    std::printf("  4K   : kv=%.1f MiB, experts=%d (%.1f MiB), peak=%.1f MiB\n",
                p4k.kv_cache_pool_mib, p4k.resident_experts, p4k.expert_cache_pool_mib, p4k.peak_vram_mib);
    std::printf("  128K : kv=%.1f MiB, experts=%d (%.1f MiB), peak=%.1f MiB\n",
                p128k.kv_cache_pool_mib, p128k.resident_experts, p128k.expert_cache_pool_mib, p128k.peak_vram_mib);
    std::printf("  1M   : kv=%.1f MiB, experts=%d (%.1f MiB), peak=%.1f MiB\n",
                p1m.kv_cache_pool_mib, p1m.resident_experts, p1m.expert_cache_pool_mib, p1m.peak_vram_mib);
    std::printf("[PASS] Test 6\n");
}

void test_qwen4_27b_dense_gold_mode() {
    std::printf("--- Test 7: Qwen4-27B Dense mode (gold -> 100%% VRAM) ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    const auto load = hooks.on_model_load(14848.0, true, 32768u);
    CHECK(load.is_qwen4_27b_dense);
    CHECK(load.dense_plan.enabled);
    CHECK(load.dense_plan.valid);
    CHECK(load.dense_plan.fully_vram_resident);
    CHECK(load.fully_vram_resident);
    CHECK(load.dense_plan.vram_pinned_layers == 64);
    CHECK(load.dense_plan.pcie_streamed_layers == 0);
    CHECK(load.dense_plan.middle_ffn_quant == DenseQuantFormat::IQ3_M);
    CHECK(load.peak_vram_mib <= 14848.0 + 1e-6);
    CHECK(load.estimated_delta_kld <= kFixedBaselineKldGoldCap);
    CHECK(load.kld_tier == FixedBaselineKldTier::GoldAutoAccept);
    CHECK(load.dflash2_plan.active);
    CHECK(load.dflash2_plan.peak_vram_mib <= 14848.0 + 1e-6);

    const auto resize_64k = hooks.on_context_resize(65536u);
    CHECK(resize_64k.valid);
    CHECK(resize_64k.peak_vram_mib <= 14848.0 + 1e-6);

    std::printf("  Dense Gold: pinned=%d/%d layers, peak=%.1f MiB, est_dKLD=%.5f, tok/s=%.2f\n",
                load.dense_plan.vram_pinned_layers, load.dense_plan.total_layers,
                load.peak_vram_mib, load.estimated_delta_kld, load.dense_plan.estimated_decode_tok_s);
    std::printf("  Banner (dense gold): %s\n", hooks.format_startup_banner().c_str());
    std::printf("[PASS] Test 7\n");
}

void test_on_layer_route_hot_expert_preservation() {
    std::printf("--- Test 8: on_layer_route hot-expert preservation & cold tail pruning ---\n");
    clear_all_pr18_env();
    set_env_var(kEnvPr18Pack, "gold");

    Pr18RuntimeHooks hooks;
    hooks.on_model_load(14848.0, false, 32768u);

    // Include a VRAM-resident hot expert (id=99) with very tiny weight 0.005 (< 0.025 threshold)
    // alongside 2 cold tail experts (id=77, id=88) below threshold.
    // Contract: hot expert 99 MUST be 100% preserved; only cold tail experts 77 and 88 are pruned.
    const std::vector<RoutedExpertCandidate> top8 = {
        {10, 0.340, true},
        {20, 0.240, true},
        {30, 0.170, false},
        {40, 0.120, false},
        {50, 0.095, false},
        {99, 0.005, true},   // Hot expert with tiny weight -> MUST NEVER BE PRUNED
        {77, 0.018, false},  // Cold tail expert -> pruned
        {88, 0.012, false},  // Cold tail expert -> pruned
    };

    const auto out = hooks.on_layer_route(5u, top8);
    CHECK(out.pruning_applied);
    CHECK(out.input_hot_count == 3);
    CHECK(out.kept_hot_count == 3);  // 100% hot preservation!
    CHECK(out.dropped_cold_count == 2);
    CHECK(out.kept_experts.size() == 6u);
    CHECK(out.hotset_recorded);
    CHECK(out.hotset_activations_recorded == 8u);

    bool found_hot_99 = false;
    double weight_sum = 0.0;
    for (const auto& e : out.kept_experts) {
        weight_sum += e.weight;
        if (e.expert_id == 99) {
            found_hot_99 = true;
            CHECK(e.is_vram_hot);
        }
        CHECK(e.expert_id != 77);
        CHECK(e.expert_id != 88);
    }
    CHECK(found_hot_99);
    CHECK(std::fabs(weight_sum - 1.0) < 1e-9);
    CHECK(hooks.hotset_tracker().current_hotness(5u, 10u) > 0.0);

    std::printf("  Layer 5 route: kept=%zu (hot=%d/%d preserved), dropped_cold=%d, weight_sum=%.6f, kld_est=%.6f\n",
                out.kept_experts.size(), out.kept_hot_count, out.input_hot_count,
                out.dropped_cold_count, weight_sum, out.routing_kld_estimate);
    std::printf("[PASS] Test 8\n");
}

void test_on_layer_route_logits_wave_o2() {
    std::printf("--- Test 9: Wave O2 on_layer_route_logits (zero_kld no-op, gold <=0.001, silver <=0.005) ---\n");
    constexpr std::size_t kNumExperts = 128;
    std::vector<float> base_logits(kNumExperts, 0.0f);
    std::vector<uint8_t> hot_mask(kNumExperts, 0);
    for (std::size_t e = 0; e < kNumExperts; ++e) {
        base_logits[e] = 2.0f - 0.03f * static_cast<float>(e);
        hot_mask[e] = (e < 48) ? 1u : 0u;
    }

    // 1. zero_kld: strictly no-op (remoe_trustkl_router == false)
    {
        clear_all_pr18_env();
        set_env_var(kEnvPr18Pack, "zero_kld");
        Pr18RuntimeHooks hooks;
        hooks.on_model_load(14848.0, false, 32768u);
        std::vector<float> logits = base_logits;
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), kNumExperts, hot_mask.data(), 8u);
        CHECK(r.observed_tier == TrustKlTier::Disabled);
        CHECK(r.delta_kld_vs_fixed_baseline == 0.0);
        CHECK(r.applied_alpha == 0.0f);
        CHECK(logits == base_logits);
    }

    // 2. gold: active, bounded by GoldAutoAccept (<= 0.001)
    {
        clear_all_pr18_env();
        set_env_var(kEnvPr18Pack, "gold");
        Pr18RuntimeHooks hooks;
        hooks.on_model_load(14848.0, false, 32768u);
        std::vector<float> logits = base_logits;
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), kNumExperts, hot_mask.data(), 8u);
        CHECK(r.applied_alpha > 0.0f);
        CHECK(r.delta_kld_vs_fixed_baseline <= kRemoeGoldKldCap);
        CHECK(r.observed_tier == TrustKlTier::GoldAutoAccept);
        CHECK(logits[0] > base_logits[0]);
        CHECK(logits[100] == base_logits[100]);
        std::printf("  Gold O2 logits: alpha=%.4f, dKLD=%.6f, tier=%s\n",
                    static_cast<double>(r.applied_alpha), r.delta_kld_vs_fixed_baseline,
                    trust_kl_tier_name(r.observed_tier));
    }

    // 3. silver: active, bounded by SilverAcceptable (<= 0.005)
    {
        clear_all_pr18_env();
        set_env_var(kEnvPr18Pack, "silver");
        Pr18RuntimeHooks hooks;
        hooks.on_model_load(14848.0, false, 32768u);
        std::vector<float> logits = base_logits;
        const RouterStepResult r = hooks.on_layer_route_logits(logits.data(), kNumExperts, hot_mask.data(), 8u);
        CHECK(r.applied_alpha > 0.0f);
        CHECK(r.delta_kld_vs_fixed_baseline <= kRemoeSilverKldCap);
        CHECK(r.observed_tier == TrustKlTier::GoldAutoAccept ||
              r.observed_tier == TrustKlTier::SilverAcceptable);
        std::printf("  Silver O2 logits: alpha=%.4f, dKLD=%.6f, tier=%s\n",
                    static_cast<double>(r.applied_alpha), r.delta_kld_vs_fixed_baseline,
                    trust_kl_tier_name(r.observed_tier));
    }

    std::printf("[PASS] Test 9\n");
}

}  // namespace

int main() {
    std::printf("=== Wave N Package N2 + Wave P1: pr18_runtime_hooks.hpp Verification ===\n");
    test_pack_mode_off_default();
    test_pack_mode_zero_kld();
    test_pack_mode_gold();
    test_pack_mode_silver();
    test_individual_env_override_precedence();
    test_context_resize_4k_128k_1m();
    test_qwen4_27b_dense_gold_mode();
    test_on_layer_route_hot_expert_preservation();
    test_on_layer_route_logits_wave_o2();

    clear_all_pr18_env();
    if (g_failures == 0) {
        std::printf("=== ALL 9 TESTS PASSED (0 failures) ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== FAILED: %d check(s) failed ===\n", g_failures);
    return 1;
}
