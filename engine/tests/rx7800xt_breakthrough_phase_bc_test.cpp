// engine/tests/rx7800xt_breakthrough_phase_bc_test.cpp
// CPU unit tests for RX 7800 XT Breakthrough Optimization Phase B & C contracts:
//   - Phase B2: STRATA_RDNA3_BF16_FA default OFF & gfx1101/gfx1201 eligibility
//   - Phase C1: STRATA_COLD_DYNAMIC_TOPK standalone default OFF, env overrides,
//               VRAM-resident hot 100% preservation, cold tail pruning -> ids=-1 / w=0,
//               and exact router weight-sum renormalization
//   - Phase C2: STRATA_MTP_CUM_P default OFF, lossless cumulative survival cutoff,
//               and verify-window trimming parity

#include "strata/core/cold_dynamic_topk.hpp"
#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/zero_copy_moe_mailbox.hpp"
#include "strata/kernels/rdna3_bf16_wmma_fa.hpp"
#include "strata/spec/mtp_cum_window.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void test_default_off_invariants() {
    set_env_var("STRATA_RDNA3_BF16_FA", nullptr);
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", nullptr);
    set_env_var("STRATA_MTP_CUM_P", nullptr);

    check(!strata::kernels::rdna3_bf16_fa::bf16_fa_env_enabled(),
          "STRATA_RDNA3_BF16_FA must default OFF");
    check(!strata::kernels::rdna3_bf16_fa::bf16_fa_should_dispatch("gfx1101", 256, 2),
          "BF16 FA must not dispatch when env unset");
    check(!strata::core::cold_dynamic_topk_enabled(),
          "STRATA_COLD_DYNAMIC_TOPK must default OFF");
    check(strata::spec::mtp_cum_p() == 0.0 && !strata::spec::mtp_cum_enabled(),
          "STRATA_MTP_CUM_P must default OFF (0.0)");

    set_env_var("STRATA_RDNA3_BF16_FA", "1");
    check(strata::kernels::rdna3_bf16_fa::bf16_fa_should_dispatch("gfx1101", 256, 2),
          "BF16 FA must dispatch on gfx1101 head_dim=256 when STRATA_RDNA3_BF16_FA=1");
    check(!strata::kernels::rdna3_bf16_fa::bf16_fa_should_dispatch("gfx906", 256, 2),
          "BF16 FA must refuse non-RDNA3/4 gfx906");
    set_env_var("STRATA_RDNA3_BF16_FA", nullptr);
}

void test_cold_dynamic_topk_window_host() {
    using namespace strata::core;

    constexpr int kExperts = 32;
    constexpr int kTopK = 8;
    std::vector<int32_t> res(kExperts, -1);
    // Experts 0, 1, 2, 3, 4 are VRAM-resident hot; 10..31 are CPU-offloaded cold.
    for (int e = 0; e < 5; ++e) res[e] = e;

    // 2 tokens x 8 routed experts:
    // Token 0: 4 hot (0..3) + 4 cold (10, 11, 12, 13); 3 cold are below 0.025 (0.010, 0.015, 0.020),
    //          max_cold_drops=2 -> must drop only the 2 smallest (10: 0.010 and 11: 0.015), keep 12 (0.020),
    //          and NEVER drop hot expert 3 even though its weight is 0.005!
    // Token 1: 6 hot + 2 cold above threshold -> 0 drops.
    std::vector<int32_t> ids = {
        0, 1, 2, 3, 10, 11, 12, 13,
        0, 1, 2, 3,  4, 14, 15, 16
    };
    std::vector<float> weights = {
        0.400f, 0.300f, 0.150f, 0.005f, 0.010f, 0.015f, 0.020f, 0.100f,
        0.250f, 0.200f, 0.150f, 0.100f, 0.100f, 0.080f, 0.070f, 0.050f
    };

    // Disabled config must leave everything untouched (Delta-KLD = 0)
    ColdDynamicTopKConfig off_cfg;
    off_cfg.enabled = false;
    auto ids_off = ids;
    auto w_off = weights;
    check(prune_cold_tail_window_host(ids_off.data(), w_off.data(), res.data(), 2, kTopK, kExperts, off_cfg) == 0,
          "Disabled ColdDynamicTopK must prune 0 entries");
    check(ids_off == ids && w_off == weights, "Disabled ColdDynamicTopK must be bitwise no-op");

    // Enabled config
    ColdDynamicTopKConfig on_cfg;
    on_cfg.enabled = true;
    on_cfg.max_cold_drops = 2;
    on_cfg.min_active_experts = 6;
    on_cfg.weight_threshold = 0.025;

    const int dropped = prune_cold_tail_window_host(ids.data(), weights.data(), res.data(), 2, kTopK, kExperts, on_cfg);
    check(dropped == 2, "Must drop exactly 2 cold tail experts on token 0 and 0 on token 1");
    // Hot expert 3 (weight 0.005 < 0.025) MUST remain untouched (not pruned!)
    check(ids[3] == 3 && weights[3] > 0.005f, "VRAM-resident hot expert must NEVER be pruned");
    // Cold experts 10 (slot 4) and 11 (slot 5) must be marked -1 / 0.0f
    check(ids[4] == -1 && weights[4] == 0.0f, "Smallest cold tail expert 10 must be pruned to id=-1, w=0");
    check(ids[5] == -1 && weights[5] == 0.0f, "Second smallest cold tail expert 11 must be pruned to id=-1, w=0");
    // Cold expert 12 (slot 6) must be kept due to max_cold_drops=2
    check(ids[6] == 12 && weights[6] > 0.020f, "Third cold tail expert 12 must be kept by max_cold_drops cap");

    // Weight sum preservation for both tokens
    float sum0 = 0.0f, sum1 = 0.0f;
    for (int r = 0; r < kTopK; ++r) {
        sum0 += weights[r];
        sum1 += weights[kTopK + r];
    }
    check(std::fabs(sum0 - 1.0f) < 1e-5f, "Token 0 renormalized weight sum must equal original sum 1.0");
    check(std::fabs(sum1 - 1.0f) < 1e-5f, "Token 1 untouched weight sum must equal 1.0");

    // Env override parsing
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", "1");
    set_env_var("STRATA_COLD_TOPK_MAX_DROPS", "1");
    set_env_var("STRATA_COLD_TOPK_MIN_ACTIVE", "7");
    set_env_var("STRATA_COLD_TOPK_MIN_WEIGHT", "0.03");
    const auto env_cfg = ColdDynamicTopKConfig::from_env();
    check(env_cfg.enabled && env_cfg.max_cold_drops == 1 && env_cfg.min_active_experts == 7 &&
              std::fabs(env_cfg.weight_threshold - 0.03) < 1e-9,
          "ColdDynamicTopKConfig::from_env must parse optional tuning overrides");
    set_env_var("STRATA_COLD_DYNAMIC_TOPK", nullptr);
    set_env_var("STRATA_COLD_TOPK_MAX_DROPS", nullptr);
    set_env_var("STRATA_COLD_TOPK_MIN_ACTIVE", nullptr);
    set_env_var("STRATA_COLD_TOPK_MIN_WEIGHT", nullptr);
}

void test_mtp_cum_p_wiring_contract() {
    using namespace strata::spec;
    const std::vector<float> probs = {0.80f, 0.50f, 0.40f};  // cum: 0.80, 0.40, 0.16
    // Threshold 0.25 -> keeps drafts 0 (0.80) and 1 (0.40), stops before draft 2 (0.16 < 0.25) -> window = 3 (1 base + 2 drafts)
    MtpCumChain chain(0.25);
    check(chain.step(probs[0]), "Draft 0 (cum=0.80) kept");
    check(chain.step(probs[1]), "Draft 1 (cum=0.40) kept");
    check(!chain.step(probs[2]), "Draft 2 (cum=0.16 < 0.25) stopped");
    check(chain.verify_window() == 3, "MtpCumChain verify_window must be 3");
    check(choose_cum_mtp_window(probs.data(), 4, 0.25) == 3,
          "choose_cum_mtp_window must match MtpCumChain verify_window");
}


void test_phase_d_format_agnostic_opt() {
    using namespace strata::core;
    for (const char* k : {"STRATA_PF_HC_FUSE", "STRATA_RDNA3_BF16_FA", "STRATA_COLD_DYNAMIC_TOPK",
                          "STRATA_MTP_CUM_P", "STRATA_DECODE_MEGA_FUSE", "STRATA_ZERO_SYNC_DECODE",
                          "STRATA_ZERO_COPY_MOE_MAILBOX", "STRATA_NORM_ROPE", "STRATA_FUSE_CONVAB",
                          "STRATA_Q4_FUSED", "GPU_MAX_HW_QUEUES", "STRATA_HIP_GRAPH", "STRATA_HIP_SAFE_CAP_MIB"}) {
        set_env_var(k, nullptr);
    }

    const auto off = FormatAgnosticOptConfig::from_env();
    check(!off.any_enabled(), "FormatAgnosticOptConfig must default all switches OFF (Delta-KLD = 0)");
    check(!resolve_fusion_flag("STRATA_NORM_ROPE", true), "Specific fusion flag must be OFF when unset");

    // STRATA_DECODE_MEGA_FUSE=1 enables sub-fusions unless explicitly killed with =0
    set_env_var("STRATA_DECODE_MEGA_FUSE", "1");
    check(resolve_fusion_flag("STRATA_NORM_ROPE", true), "STRATA_DECODE_MEGA_FUSE=1 enables Norm+RoPE fusion");
    check(resolve_fusion_flag("STRATA_FUSE_CONVAB", true), "STRATA_DECODE_MEGA_FUSE=1 enables Conv+AB fusion");
    check(resolve_fusion_flag("STRATA_Q4_FUSED", true), "STRATA_DECODE_MEGA_FUSE=1 enables q4lite fused path");
    set_env_var("STRATA_FUSE_CONVAB", "0");
    check(!resolve_fusion_flag("STRATA_FUSE_CONVAB", true), "Explicit =0 kill-switch must override STRATA_DECODE_MEGA_FUSE=1");
    set_env_var("STRATA_FUSE_CONVAB", nullptr);
    set_env_var("STRATA_DECODE_MEGA_FUSE", nullptr);

    // Hardware safety invariants
    set_env_var("STRATA_HIP_GRAPH", "0");
    set_env_var("STRATA_HIP_SAFE_CAP_MIB", "14848");
    check(audit_rx7800xt_win11_invariants().all_ok(), "Default safe Win11 RX 7800 XT invariants must pass");
    set_env_var("GPU_MAX_HW_QUEUES", "1");
    check(!audit_rx7800xt_win11_invariants().gpu_max_hw_queues_unset, "GPU_MAX_HW_QUEUES set must fail safety audit");
    set_env_var("GPU_MAX_HW_QUEUES", nullptr);
    set_env_var("STRATA_HIP_GRAPH", nullptr);
    set_env_var("STRATA_HIP_SAFE_CAP_MIB", nullptr);
}


void test_phase_e_zero_ssd_and_hardening() {
    using namespace strata::core;
    set_env_var("STRATA_STRICT_ZERO_SSD", nullptr);
    check(!strict_zero_ssd_from_env(), "STRATA_STRICT_ZERO_SSD must default OFF");
    check(auto_ram_copy_mode(nullptr, false).soft, "Default auto_ram_copy_mode stays soft=true");
    check(!auto_ram_copy_mode(nullptr, true).soft, "strict_zero_ssd=true forces soft=false");

    set_env_var("STRATA_STRICT_ZERO_SSD", "1");
    check(strict_zero_ssd_from_env(), "STRATA_STRICT_ZERO_SSD=1 enables strict 0-SSD");
    check(FormatAgnosticOptConfig::from_env().strict_zero_ssd, "FormatAgnosticOptConfig tracks strict_zero_ssd");
    set_env_var("STRATA_STRICT_ZERO_SSD", nullptr);

    // ZeroCopyDoorbellSlab 64B cache-line isolation
    check(sizeof(ZeroCopyDoorbellSlab) == 256u, "ZeroCopyDoorbellSlab must be 4x64B = 256B");

    // STRATA_MTP_CUM_P edge-case hardening
    set_env_var("STRATA_MTP_CUM_P", "0.25garbage");
    check(strata::spec::mtp_cum_p() == 0.0, "STRATA_MTP_CUM_P must reject trailing garbage");
    set_env_var("STRATA_MTP_CUM_P", "1.0");
    check(strata::spec::mtp_cum_p() < 1.0 && strata::spec::mtp_cum_p() > 0.999,
          "STRATA_MTP_CUM_P=1.0 must clamp slightly below 1.0 to avoid T=1 collapse");
    set_env_var("STRATA_MTP_CUM_P", nullptr);
}

}  // namespace

int main() {
    test_default_off_invariants();
    test_cold_dynamic_topk_window_host();
    test_mtp_cum_p_wiring_contract();
    test_phase_d_format_agnostic_opt();
    test_phase_e_zero_ssd_and_hardening();
    if (g_failures == 0) {
        std::cout << "rx7800xt_breakthrough_phase_bc_test: ALL PASS\n";
        return 0;
    }
    std::cerr << "rx7800xt_breakthrough_phase_bc_test: " << g_failures << " FAILURES\n";
    return 1;
}
