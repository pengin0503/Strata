// engine/tests/pr11_thinking_adaptive_loop_test.cpp
// Standalone C++17 unit test suite verifying PR #11 Waves 1-4:
//   - AdaptiveLoopController (default-OFF, think-only, entropy/margin escalation + hysteresis)
//   - ThinkEfficiencyEngine (hesitation penalty, soft-to-hard </think> ramp, ROM_CSC, SwiReasoning)
//   - Qwen4-Flash 32GB + NVMe readiness (MiraTierConfig, GdnSnapshotRing + TF-Rewind, TeGu CCD,
//     Qwen4FlashTierPlanner, NvmePrefetchPlan + PhaseSplitHitStats, GdnThoughtRewindGuard)
#include "strata/core/adaptive_loop_controller.hpp"
#include "strata/core/expert_steering.hpp"
#include "strata/core/gdn_thought_surgery.hpp"
#include "strata/core/mira_tier_policy.hpp"
#include "strata/core/nvme_expert_prefetch_plan.hpp"
#include "strata/core/qwen4_flash_tier_planner.hpp"
#include "strata/core/think_efficiency_engine.hpp"
#include "strata/core/thought_rewind_and_ccd_controller.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

int main() {
    using namespace strata::core;

    // 1. AdaptiveLoopController: strict default-OFF invariant
    {
        AdaptiveLoopConfig off_cfg{};
        CHECK(!off_cfg.enabled);
        AdaptiveLoopController ctl(off_cfg);
        TokenUncertainty high_u{3.5f, 0.05f, 0.5f};
        CHECK(ctl.select_passes(1, true, high_u) == 1);
        CHECK(ctl.select_passes(3, false, high_u) == 3);
    }

    // 2. AdaptiveLoopController: entropy & margin escalation + hysteresis + think_only drop
    {
        AdaptiveLoopConfig cfg{};
        cfg.enabled = true;
        cfg.think_only = true;
        cfg.max_passes = 3;
        cfg.entropy_t2 = 1.2f;
        cfg.entropy_t3 = 2.2f;
        cfg.margin_t3 = 0.5f;
        cfg.hold_tokens = 2;

        AdaptiveLoopController ctl(cfg);
        const float sharp[4] = {10.0f, 1.0f, 0.0f, -1.0f};
        const float flat[4]  = {1.0f, 0.9f, 0.85f, 0.8f};
        const auto u_sharp = compute_topk_uncertainty(sharp, 4);
        const auto u_flat  = compute_topk_uncertainty(flat, 4);
        CHECK(u_sharp.entropy_nats < 0.05f && u_sharp.top1_top2_margin > 8.0f);
        CHECK(u_flat.entropy_nats > 1.3f && u_flat.top1_top2_margin < 0.2f);

        CHECK(ctl.select_passes(3, true, u_sharp) == 1);
        CHECK(ctl.select_passes(3, true, u_flat) == 3);
        CHECK(ctl.select_passes(3, true, u_sharp) == 3);
        CHECK(ctl.select_passes(3, true, u_sharp) == 3);
        CHECK(ctl.select_passes(3, true, u_sharp) == 1);
        CHECK(ctl.select_passes(3, false, u_flat) == 1);
        CHECK(ctl.stats().t1_tokens == 3 && ctl.stats().t3_tokens == 3);
    }

    // 3. ThinkEfficiencyEngine: hesitation penalty + 85%..100% soft-to-hard </think> ramp + ROM_CSC
    {
        V7ThinkControls ctl{};
        ctl.hesitation_penalty = -2.5f;
        ctl.think_hard_cap = 1000;
        ctl.swireasoning_entropy_h = 1.5f;
        ThinkEfficiencyEngine eng(ctl, /*close_think_id=*/42, /*hesitation_ids=*/{7, 13});

        auto a_out = eng.step(false, 950, 2.5f);
        CHECK(!a_out.apply_hesitation_penalty && !a_out.force_close_think && a_out.close_think_logit_boost == 0.0f);

        auto a_mid = eng.step(true, 500, 2.0f);
        CHECK(a_mid.apply_hesitation_penalty && std::fabs(a_mid.hesitation_delta - (-2.5f)) < 1e-6f);
        CHECK(a_mid.close_think_logit_boost == 0.0f && !a_mid.force_close_think);
        CHECK(a_mid.enter_latent_thought);

        auto a_soft = eng.step(true, 925, 0.5f);
        CHECK(a_soft.close_think_logit_boost >= 4.0f && !a_soft.force_close_think);

        float logits[64] = {};
        eng.apply_to_logits(logits, 64, a_soft);
        CHECK(std::fabs(logits[7] - (-2.5f)) < 1e-6f);
        CHECK(std::fabs(logits[13] - (-2.5f)) < 1e-6f);
        CHECK(logits[42] >= 4.0f);

        auto a_hard = eng.step(true, 1000, 0.5f);
        CHECK(a_hard.force_close_think);
    }

    // 4. Qwen4-Flash Readiness: MiraTierPolicy + GDN TF-Rewind + TeGu CCD
    {
        MiraTierConfig mcfg{};
        mcfg.enabled = true;
        mcfg.hot_fraction = 0.96f;
        auto sp = mira_compute_split(5488, mcfg);
        CHECK(sp.hot_slots + sp.stage_slots == 5488 && sp.stage_slots > 0);

        float S0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const float k[2] = {0.5f, -0.25f};
        const float c[2] = {2.0f, 4.0f};
        const float alpha = 0.8f;
        float S1[4];
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                S1[i * 2 + j] = alpha * S0[i * 2 + j] + c[i] * k[j];
        gdn_tf_rewind_head_f32(S1, k, c, 2, 2, alpha);
        for (int i = 0; i < 4; ++i) CHECK(std::fabs(S1[i] - S0[i]) < 1e-5f);

        const float main_l[3] = {5.0f, 4.5f, -10.0f};
        const float mtp_l[3]  = {4.0f, 4.8f, -10.0f};
        float out_l[3] = {};
        tegu_ccd_contrast_logits(main_l, mtp_l, 3, 0.5f, 0.1f, out_l);
        CHECK(out_l[0] > main_l[0] && out_l[1] < main_l[1] && std::fabs(out_l[2] - main_l[2]) < 1e-6f);
    }

    // 5. Qwen4-Flash 125B-A6B + 51B PLE 3-Tier Planner (RX 7800 XT 14.50 GiB + 32 GB vs 96 GB DDR5)
    {
        HostMemoryProfile hw32{};
        auto plan32 = plan_qwen4_flash_3tier(hw32, 4.25, 32768, true);
        CHECK(plan32.expert_size_mib > 2.4 && plan32.expert_size_mib < 2.6);
        CHECK(plan32.vram_expert_slots_total > 3500);
        CHECK(plan32.vram_expert_slots_hot + plan32.vram_expert_slots_stage == plan32.vram_expert_slots_total);
        CHECK(plan32.ple_ngq2_gib > 11.0 && plan32.ple_ngq2_gib < 13.0);
        CHECK(plan32.ple_fits_host_ram);
        CHECK(plan32.requires_nvme_tier);

        HostMemoryProfile hw96{};
        hw96.host_ram_total_gib = 96.0;
        auto plan96 = plan_qwen4_flash_3tier(hw96, 4.25, 32768, true);
        CHECK(!plan96.requires_nvme_tier);
        CHECK(plan96.nvme_cold_spill_gib < 0.01);

        std::printf("  [Qwen4-Flash 32GB] expert=%.2f MiB, total_routed=%.2f GiB, VRAM_slots=%u (HOT=%u STAGE=%u), PLE_NGQ2=%.2f GiB, RAM_cache=%.2f GiB, NVMe_spill=%.2f GiB\n",
            plan32.expert_size_mib, plan32.routed_experts_total_gib,
            plan32.vram_expert_slots_total, plan32.vram_expert_slots_hot, plan32.vram_expert_slots_stage,
            plan32.ple_ngq2_gib, plan32.host_ram_expert_cache_gib, plan32.nvme_cold_spill_gib);
    }

    // 6. 32GB DDR5 + NVMe Lookahead Prefetch Batch & Phase-Split Telemetry (Qwen4-35B-A3B & Qwen4-Flash)
    {
        PhaseSplitHitStats hs{};
        hs.record_prefill(false);
        hs.record_prefill(true);
        hs.record_decode(true, false);
        hs.record_decode(false, true);
        hs.record_decode(false, true);
        hs.record_decode(false, false);
        CHECK(std::fabs(hs.prefill_hit_rate() - 0.5) < 1e-6);
        CHECK(std::fabs(hs.decode_memory_hit_rate() - 0.75) < 1e-6);

        LookaheadPrediction pred{};
        pred.layer = 5;
        pred.experts = {10, 20, 30, 20};
        pred.confidences = {0.4f, 0.2f, 0.35f, 0.2f};
        auto batch = build_lookahead_prefetch_batch(
            /*next_layer=*/5, pred, /*max_jobs=*/2,
            [](int32_t, int32_t ex) { return ex == 10; },
            [](int32_t, int32_t ex) { return ex == 30 ? 0.9f : 0.1f; }
        );
        CHECK(batch.count == 2);
        CHECK(batch.jobs[0].expert == 30 && batch.jobs[1].expert == 20);
        CHECK(batch.jobs[0].priority > batch.jobs[1].priority);
    }

    // 7. Wave 4: GDN Thought Rewind Guard & TeGu CCD opt-in mutual exclusion
    {
        ThoughtSurgeryConfig off_cfg{};
        CHECK(!off_cfg.gdn_rewind_enabled && off_cfg.tegu_ccd_alpha == 0.0f);
        float main_l[3] = {5.0f, 4.5f, -10.0f};
        float mtp_l[3]  = {4.0f, 4.8f, -10.0f};
        float out_l[3]  = {0.0f, 0.0f, 0.0f};
        CHECK(!apply_tegu_ccd_opt_in(off_cfg, false, main_l, mtp_l, 3, out_l));

        ThoughtSurgeryConfig on_cfg{};
        on_cfg.gdn_rewind_enabled = true;
        on_cfg.snapshot_interval_tokens = 32;
        on_cfg.max_stalled_hesitations = 3;
        on_cfg.tegu_ccd_alpha = 0.5f;
        on_cfg.tegu_ccd_beta = 0.1f;

        GdnThoughtRewindGuard guard(on_cfg);
        CHECK(!guard.should_snapshot(false, 32));
        CHECK(guard.should_snapshot(true, 32));
        CHECK(!guard.observe_token(true, true));
        CHECK(!guard.observe_token(true, true));
        CHECK(guard.observe_token(true, true));
        CHECK(guard.rewinds_triggered() == 1);

        CHECK(!apply_tegu_ccd_opt_in(on_cfg, /*alesha_loop_active=*/true, main_l, mtp_l, 3, out_l));
        CHECK(apply_tegu_ccd_opt_in(on_cfg, /*alesha_loop_active=*/false, main_l, mtp_l, 3, out_l));
        CHECK(out_l[0] > main_l[0] && out_l[1] < main_l[1]);
    }

    std::printf("pr11_thinking_adaptive_loop_test: ALL PASSED\n");
    return 0;
}
