#include "strata/spec/dflash2_block_draft_planner.hpp"
#include "strata/kernels/fused_gdn_gfx1101_planner.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_portable(const char* name, const char* value) {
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
    using namespace strata::spec;
    using namespace strata::kernels;

    // Clear both env vars
    set_env_portable(kDFlash2EnvVar, nullptr);
    set_env_portable(kFusedGdnEnvVar, nullptr);

    check(!is_dflash2_env_enabled(), "O1 env gate must be OFF when unset");
    check(!is_fused_gdn_env_enabled(), "O3 env gate must be OFF when unset");

    // Verify "0" and non-"1" strings remain OFF
    for (const char* v : {"0", "", "true", "yes", "2"}) {
        set_env_portable(kDFlash2EnvVar, v);
        set_env_portable(kFusedGdnEnvVar, v);
        check(!is_dflash2_env_enabled(), "O1 env gate must reject non-'1' values");
        check(!is_fused_gdn_env_enabled(), "O3 env gate must reject non-'1' values");
    }

    // Plan when OFF -> inactive, Delta-KLD == 0.0
    set_env_portable(kDFlash2EnvVar, "0");
    DFlash2PlannerRequest req{};
    req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
    const DFlash2Plan off_o1 = plan_dflash2_spec_decode(req);
    check(!off_o1.active && off_o1.mode == SpecDraftMode::Disabled, "O1 disabled plan inactive");
    check(off_o1.delta_kld == 0.0, "O1 disabled Delta-KLD must be 0.0");
    check(off_o1.projected_speedup == 1.0, "O1 disabled speedup must be 1.0");

    set_env_portable(kFusedGdnEnvVar, "0");
    GdnKernelConfig cfg{};
    const GdnSchedulePlan off_o3 = plan_fused_gdn_gfx1101(cfg);
    check(!off_o3.active, "O3 disabled plan inactive");
    check(off_o3.delta_kld == 0.0, "O3 disabled Delta-KLD must be 0.0");
    check(off_o3.launches_per_tok_after == 2160U, "O3 disabled keeps 2160 launches/tok");

    // Clean up env vars
    set_env_portable(kDFlash2EnvVar, nullptr);
    set_env_portable(kFusedGdnEnvVar, nullptr);

    std::cout << "[PASS] Default OFF gates verified (O1 & O3 strictly opt-in, Delta-KLD = 0.0)\n";
}

void test_o1_dflash2_and_eagle3_plans() {
    using namespace strata::spec;

    set_env_portable(kDFlash2EnvVar, "1");
    check(is_dflash2_env_enabled(), "O1 env gate must be ON when set to '1'");

    // 1. Qwen4-27B Dense Gold IQ3_M (100% VRAM) -> DFlash-2 active
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
        const DFlash2Plan p = plan_dflash2_spec_decode(req);
        check(p.active && p.vram_fit, "27B Gold DFlash-2 must be active and fit VRAM");
        check(p.mode == SpecDraftMode::DFlash2ParallelBlock, "27B Gold selects DFlash-2");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "27B Gold peak VRAM <= 14848 MiB");
        check(p.draft_n_max == 7 && p.draft_forward_passes_per_step == 1,
              "27B Gold single-pass block draft n_max=7");
        check(p.expected_accepted_tokens >= 4.2 && p.expected_accepted_tokens <= 4.8,
              "27B Gold expected accepted in [4.2, 4.8]");
        check(p.projected_speedup > p.sequential_eagle3_speedup,
              "27B Gold parallel block draft beats sequential EAGLE-3");
        check(p.delta_kld == 0.0, "27B Gold Delta-KLD == 0.0");

        std::cout << "[PASS] O1 Qwen4-27B Gold IQ3_M (DFlash-2): peak_vram="
                  << std::fixed << std::setprecision(1) << p.peak_vram_mib
                  << " MiB (<=14848), n_max=" << p.draft_n_max
                  << ", E[acc]=" << std::setprecision(2) << p.expected_accepted_tokens
                  << ", speedup=" << p.projected_speedup << "x (vs EAGLE-3 "
                  << p.sequential_eagle3_speedup << "x), tok/s="
                  << std::setprecision(1) << p.baseline_tok_per_sec << "->"
                  << p.projected_tok_per_sec << ", Delta-KLD=" << p.delta_kld << "\n";
    }

    // 2. Qwen4-27B Dense Silver IQ3_S (100% VRAM) -> DFlash-2 active
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S);
        const DFlash2Plan p = plan_dflash2_spec_decode(req);
        check(p.active && p.vram_fit, "27B Silver DFlash-2 must be active and fit VRAM");
        check(p.mode == SpecDraftMode::DFlash2ParallelBlock, "27B Silver selects DFlash-2");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "27B Silver peak VRAM <= 14848 MiB");
        check(p.delta_kld == 0.0, "27B Silver Delta-KLD == 0.0");

        std::cout << "[PASS] O1 Qwen4-27B Silver IQ3_S (DFlash-2): peak_vram="
                  << std::fixed << std::setprecision(1) << p.peak_vram_mib
                  << " MiB (<=14848), speedup=" << std::setprecision(2) << p.projected_speedup
                  << "x, Delta-KLD=" << p.delta_kld << "\n";
    }

    // 3. Qwen4-27B Dense Gold IQ3_M -> Automatic EAGLE-3 fallback when DFlash-2 ckpt unavailable
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
        req.dflash2_checkpoint_available = false;
        const DFlash2Plan p = plan_dflash2_spec_decode(req);
        check(p.active && p.vram_fit, "27B Gold EAGLE-3 fallback must fit VRAM");
        check(p.mode == SpecDraftMode::Eagle3SequentialFallback,
              "27B Gold falls back to EAGLE-3");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB,
              "27B Gold EAGLE-3 peak VRAM <= 14848 MiB");
        check(p.delta_kld == 0.0, "27B Gold EAGLE-3 Delta-KLD == 0.0");

        std::cout << "[PASS] O1 Qwen4-27B Gold IQ3_M (EAGLE-3 fallback): peak_vram="
                  << std::fixed << std::setprecision(1) << p.peak_vram_mib
                  << " MiB (<=14848), passes=" << p.draft_forward_passes_per_step
                  << ", speedup=" << std::setprecision(2) << p.projected_speedup
                  << "x, Delta-KLD=" << p.delta_kld << "\n";
    }

    // 4. Qwen4-35B-A3B MoE Gold & Silver (PR#16 + PR#18 synergy)
    for (TargetModelFamily fam : {TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18,
                                  TargetModelFamily::Qwen4_35B_A3B_MoE_Silver_PR18}) {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(fam);
        const DFlash2Plan p = plan_dflash2_spec_decode(req);
        check(p.active && p.vram_fit, "35B-A3B DFlash-2 must be active and fit VRAM");
        check(p.mode == SpecDraftMode::DFlash2ParallelBlock, "35B-A3B selects DFlash-2");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "35B-A3B peak VRAM <= 14848 MiB");
        check(p.projected_speedup > p.sequential_eagle3_speedup,
              "35B-A3B DFlash-2 beats sequential EAGLE-3");
        check(p.delta_kld == 0.0, "35B-A3B Delta-KLD == 0.0");

        std::cout << "[PASS] O1 " << req.target.name << ": peak_vram="
                  << std::fixed << std::setprecision(1) << p.peak_vram_mib
                  << " MiB (<=14848), speedup=" << std::setprecision(2) << p.projected_speedup
                  << "x, tok/s=" << std::setprecision(1) << p.baseline_tok_per_sec << "->"
                  << p.projected_tok_per_sec << ", Delta-KLD=" << p.delta_kld << "\n";
    }

    // 5. Safe HIP Cap enforcement when headroom is insufficient
    {
        DFlash2PlannerRequest req{};
        req.target = make_target_profile(TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M);
        req.target.kv_and_runtime_mib = 2250.0; // Base = 14350 MiB, headroom = 498 MiB < 728 MiB
        const DFlash2Plan p = plan_dflash2_spec_decode(req);
        check(!p.active && !p.vram_fit, "Over-cap config must safely disable spec decode");
        check(p.mode == SpecDraftMode::Disabled, "Over-cap mode must be Disabled");
        check(p.peak_vram_mib <= kRx7800XtSafeHipCapMiB, "Over-cap fallback preserves <=14848 MiB");
        check(p.delta_kld == 0.0, "Over-cap fallback Delta-KLD == 0.0");
    }

    // 6. Deterministic Exact Rejection Sampling Verifier Simulation
    {
        const RejectionSamplingResult sim = run_exact_rejection_sampling_sim(
            /*n_max=*/7, /*num_steps=*/5000, /*target_draft_overlap=*/0.81,
            /*draft_pass_ratio=*/0.16, /*verify_overhead=*/1.12, /*seed=*/20261206ULL);

        check(sim.exact_analytical_delta_kld == 0.0,
              "Exact rejection sampling analytical Delta-KLD must be 0.0");
        check(sim.max_marginal_abs_diff < 1e-12,
              "Exact rejection sampling marginal p_out == p within 1e-12");
        check(sim.empirical_tv_distance < 0.02,
              "Empirical TV distance converges to target p");
        check(sim.mean_accepted_tokens_per_step >= 4.2 &&
                  sim.mean_accepted_tokens_per_step <= 4.8,
              "Simulated accepted tokens/step in [4.2, 4.8]");
        check(sim.simulated_speedup > 3.0, "Simulated DFlash-2 speedup > 3.0x");

        std::cout << "[PASS] O1 Exact Rejection Sampling Sim (" << sim.total_steps
                  << " steps, " << sim.total_emitted_tokens << " tokens): "
                  << "analytical_Delta-KLD=" << sim.exact_analytical_delta_kld
                  << ", max|p_out-p|=" << std::scientific << std::setprecision(2)
                  << sim.max_marginal_abs_diff
                  << ", emp_TV=" << std::fixed << std::setprecision(4)
                  << sim.empirical_tv_distance
                  << ", mean_acc=" << std::setprecision(3) << sim.mean_accepted_tokens_per_step
                  << " tok/step, speedup=" << std::setprecision(2) << sim.simulated_speedup
                  << "x\n";
    }

    set_env_portable(kDFlash2EnvVar, nullptr);
}

void test_o3_fused_gdn_gfx1101() {
    using namespace strata::kernels;

    set_env_portable(kFusedGdnEnvVar, "1");
    check(is_fused_gdn_env_enabled(), "O3 env gate must be ON when set to '1'");

    // 1. Scheduler, LDS footprint, launch reduction, and latency savings
    GdnKernelConfig cfg{};
    const GdnSchedulePlan plan = plan_fused_gdn_gfx1101(cfg);

    check(plan.active, "O3 plan must be active when opted in");
    check(!plan.uses_hip_graphs, "O3 must NOT use unstable Windows HIP Graphs");
    check(plan.wave_size == 32U, "O3 targets gfx1101 Wave32");
    check(plan.lds_fit_decode && plan.decode_lds_bytes <= kGfx1101MaxLdsBytesPerCu,
          "O3 decode LDS <= 65536 B/CU");
    check(plan.lds_fit_prefill && plan.prefill_wy_lds_bytes <= kGfx1101MaxLdsBytesPerCu,
          "O3 prefill WY LDS <= 65536 B/CU");
    check(plan.launches_per_tok_before == 2160U && plan.launches_per_tok_after == 30U,
          "O3 launch reduction 2160 -> 30 across 30 GDN layers");
    check(plan.launch_overhead_saved_ms >= 2.4 && plan.launch_overhead_saved_ms <= 3.6,
          "O3 Windows ROCm launch savings in [2.4, 3.6] ms/tok");
    check(plan.decode_speedup > 1.25, "O3 decode speedup > 1.25x");
    check(plan.prefill_wy_speedup > 2.0, "O3 WY-form prefill speedup > 2.0x");
    check(plan.delta_kld == 0.0, "O3 Delta-KLD == 0.0");

    std::cout << "[PASS] O3 Fused GDN gfx1101 Schedule: launches="
              << plan.launches_per_tok_before << "->" << plan.launches_per_tok_after
              << ", decode_LDS=" << plan.decode_lds_bytes << " B (<=65536), "
              << "prefill_WY_LDS=" << plan.prefill_wy_lds_bytes << " B (<=65536), "
              << "HIP_graphs=" << (plan.uses_hip_graphs ? "ON" : "OFF")
              << ", launch_saved=" << std::fixed << std::setprecision(3)
              << plan.launch_overhead_saved_ms << " ms/tok"
              << ", total_saved=" << plan.total_decode_ms_saved << " ms/tok"
              << ", decode_speedup=" << std::setprecision(2) << plan.decode_speedup << "x"
              << ", prefill_WY_speedup=" << plan.prefill_wy_speedup << "x"
              << ", Delta-KLD=" << plan.delta_kld << "\n";

    // 2. Numerical exactness: Unfused vs Fused LDS-Tiled across randomized 128x128 states
    std::mt19937 rng(20261206U);
    std::uniform_real_distribution<float> dist_val(-0.5f, 0.5f);
    std::uniform_real_distribution<float> dist_g(0.75f, 0.99f);
    std::uniform_real_distribution<float> dist_beta(0.05f, 0.45f);

    const uint32_t d_k = cfg.d_k;
    const uint32_t d_v = cfg.d_v;
    double worst_state_err = 0.0;
    double worst_out_err = 0.0;

    for (int trial = 0; trial < 8; ++trial) {
        std::vector<float> S_in(static_cast<std::size_t>(d_k) * d_v);
        std::vector<float> q(d_k), k(d_k), v(d_v);
        for (float& x : S_in) x = dist_val(rng);
        for (float& x : q) x = dist_val(rng) * 0.25f;
        for (float& x : k) x = dist_val(rng) * 0.25f;
        for (float& x : v) x = dist_val(rng);
        const float g = dist_g(rng);
        const float beta = dist_beta(rng);

        std::vector<float> S_unfused, out_unfused;
        std::vector<float> S_fused, out_fused;

        gdn_step_unfused_reference(S_in, q, k, v, g, beta, d_k, d_v, S_unfused, out_unfused);
        gdn_step_fused_lds_tiled(S_in, q, k, v, g, beta, d_k, d_v,
                                 cfg.decode_tile_k, cfg.decode_tile_v, S_fused, out_fused);

        const GdnNumericalAudit audit =
            audit_vec_diff(S_unfused, S_fused, out_unfused, out_fused, 1e-6);
        check(audit.passed, "O3 fused vs unfused GDN step max_abs_err < 1e-6");
        check(audit.delta_kld == 0.0, "O3 fused GDN Delta-KLD == 0.0");
        worst_state_err = std::max(worst_state_err, audit.max_state_abs_err);
        worst_out_err = std::max(worst_out_err, audit.max_out_abs_err);
    }

    std::cout << "[PASS] O3 Fused vs Unfused GDN Recurrence (8x 128x128 trials): "
              << "max_state_err=" << std::scientific << std::setprecision(2) << worst_state_err
              << ", max_out_err=" << worst_out_err << " (< 1e-6), Delta-KLD=0.0\n";

    // 3. Numerical exactness: WY-Form Chunked Prefill vs Sequential GDN (chunk C=16, 32x32)
    {
        const uint32_t ck = 32U;
        const uint32_t cv = 32U;
        const std::size_t C = 16U;
        std::vector<float> S0(static_cast<std::size_t>(ck) * cv);
        for (float& x : S0) x = dist_val(rng) * 0.5f;

        std::vector<std::vector<float>> Q(C, std::vector<float>(ck));
        std::vector<std::vector<float>> K(C, std::vector<float>(ck));
        std::vector<std::vector<float>> V(C, std::vector<float>(cv));
        std::vector<float> g_vec(C), b_vec(C);
        for (std::size_t t = 0; t < C; ++t) {
            for (float& x : Q[t]) x = dist_val(rng) * 0.25f;
            for (float& x : K[t]) x = dist_val(rng) * 0.25f;
            for (float& x : V[t]) x = dist_val(rng) * 0.5f;
            g_vec[t] = dist_g(rng);
            b_vec[t] = dist_beta(rng);
        }

        // Sequential reference
        std::vector<float> S_seq = S0;
        std::vector<std::vector<float>> O_seq(C);
        for (std::size_t t = 0; t < C; ++t) {
            std::vector<float> S_next;
            gdn_step_unfused_reference(S_seq, Q[t], K[t], V[t], g_vec[t], b_vec[t],
                                       ck, cv, S_next, O_seq[t]);
            S_seq = std::move(S_next);
        }

        // WY-form chunked reference
        std::vector<float> S_wy;
        std::vector<std::vector<float>> O_wy;
        gdn_prefill_wy_chunk_reference(S0, Q, K, V, g_vec, b_vec, ck, cv, S_wy, O_wy);

        double wy_state_err = 0.0;
        double wy_out_err = 0.0;
        for (std::size_t i = 0; i < S_seq.size(); ++i) {
            wy_state_err =
                std::max(wy_state_err, static_cast<double>(std::fabs(S_seq[i] - S_wy[i])));
        }
        for (std::size_t t = 0; t < C; ++t) {
            for (uint32_t j = 0; j < cv; ++j) {
                wy_out_err =
                    std::max(wy_out_err,
                             static_cast<double>(std::fabs(O_seq[t][j] - O_wy[t][j])));
            }
        }
        check(wy_state_err < 1e-6 && wy_out_err < 1e-6,
              "O3 WY-form chunked prefill matches sequential GDN within 1e-6");

        std::cout << "[PASS] O3 WY-Form Chunked Prefill vs Sequential (C=" << C
                  << ", 32x32): max_state_err=" << std::scientific << std::setprecision(2)
                  << wy_state_err << ", max_out_err=" << wy_out_err
                  << " (< 1e-6), Delta-KLD=0.0\n";
    }

    set_env_portable(kFusedGdnEnvVar, nullptr);
}

} // namespace

int main() {
    std::cout << "=== Strata Wave O Packages O1 & O3 Verification (RX 7800 XT gfx1101) ===\n";
    test_default_off_gates();
    test_o1_dflash2_and_eagle3_plans();
    test_o3_fused_gdn_gfx1101();

    if (g_failures == 0) {
        std::cout << "=== ALL WAVE O PKG O1 & O3 TESTS PASSED (0 failures, Delta-KLD = 0.0) ===\n";
        return 0;
    }
    std::cerr << "=== FAILED: " << g_failures << " assertion(s) failed ===\n";
    return 1;
}
