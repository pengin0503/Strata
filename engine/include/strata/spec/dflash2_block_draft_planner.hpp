#pragma once

// =============================================================================
// Strata Engine - Wave O Package O1
// DFlash-2 Parallel Block-Diffusion Speculative Decoding Planner
// with Automatic EAGLE-3 Fallback & Exact Rejection Sampling Verifier
//
// Target Repo Path: engine/include/strata/spec/dflash2_block_draft_planner.hpp
// Target Hardware : Single stock-clocked AMD Radeon RX 7800 XT (gfx1101)
//                   16 GB VRAM / Safe HIP Cap 14848 MiB, 64 MiB MALL,
//                   624 GB/s GDDR6 (no OC) + Ryzen 7 9700X (Windows 11)
// Opt-in Gate     : STRATA_DFLASH2_BLOCK_DRAFT="1" (default OFF, Delta-KLD = 0)
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace strata::spec {

// Hardware & drafter footprint constants for stock RX 7800 XT (gfx1101)
inline constexpr double kRx7800XtTotalVramMiB = 16384.0;
inline constexpr double kRx7800XtSafeHipCapMiB = 14848.0;
inline constexpr double kRx7800XtMallMiB = 64.0;
inline constexpr double kRx7800XtBandwidthGBs = 624.0;

inline constexpr double kDFlash2DrafterQ4KMiB = 680.0;
inline constexpr double kDFlash2ScratchMiB = 48.0;
inline constexpr double kEagle3FallbackQ4KMMiB = 780.0;
inline constexpr double kEagle3ScratchMiB = 40.0;

inline constexpr const char* kDFlash2EnvVar = "STRATA_DFLASH2_BLOCK_DRAFT";

enum class TargetModelFamily {
    Qwen4_27B_Dense_Gold_IQ3M,
    Qwen4_27B_Dense_Silver_IQ3S,
    Qwen4_35B_A3B_MoE_Gold_PR18,
    Qwen4_35B_A3B_MoE_Silver_PR18,
    Custom
};

enum class SpecDraftMode {
    Disabled,
    DFlash2ParallelBlock,
    Eagle3SequentialFallback
};

struct TargetModelProfile {
    TargetModelFamily family = TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M;
    const char* name = "Qwen4-27B-Dense-Gold-IQ3_M";
    double base_weights_mib = 12100.0;
    double kv_and_runtime_mib = 1650.0;
    double baseline_tok_per_sec = 32.5;
    double target_verify_overhead = 1.12;   // Parallel verification cost vs 1-tok decode
    double dflash2_pass_ratio = 0.16;       // Single parallel block-diffusion pass / target 1-tok
    double eagle3_step_ratio = 0.085;       // Single sequential EAGLE-3 step / target 1-tok
    double dflash2_expected_accepted = 4.55;// Expected accepted tokens/step in [4.2, 4.8]
    double eagle3_expected_accepted = 3.10; // Expected accepted tokens/step for EAGLE-3
    int dflash2_n_max = 7;                  // Block size 8 => 7 draft tokens + 1 anchor
    int eagle3_n_max = 5;                   // Sequential autoregressive draft depth

    double base_vram_mib() const noexcept {
        return base_weights_mib + kv_and_runtime_mib;
    }
};

inline TargetModelProfile make_target_profile(TargetModelFamily family) noexcept {
    TargetModelProfile p{};
    p.family = family;
    switch (family) {
        case TargetModelFamily::Qwen4_27B_Dense_Gold_IQ3M:
            p.name = "Qwen4-27B-Dense-Gold-IQ3_M (Wave L2 100% VRAM)";
            p.base_weights_mib = 12100.0;
            p.kv_and_runtime_mib = 1650.0; // Total 13750 MiB, headroom 1098 MiB
            p.baseline_tok_per_sec = 32.5;
            p.target_verify_overhead = 1.12;
            p.dflash2_pass_ratio = 0.16;
            p.eagle3_step_ratio = 0.085;
            p.dflash2_expected_accepted = 4.55;
            p.eagle3_expected_accepted = 3.10;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_27B_Dense_Silver_IQ3S:
            p.name = "Qwen4-27B-Dense-Silver-IQ3_S (Wave L2 100% VRAM)";
            p.base_weights_mib = 11150.0;
            p.kv_and_runtime_mib = 1650.0; // Total 12800 MiB, headroom 2048 MiB
            p.baseline_tok_per_sec = 35.8;
            p.target_verify_overhead = 1.11;
            p.dflash2_pass_ratio = 0.16;
            p.eagle3_step_ratio = 0.085;
            p.dflash2_expected_accepted = 4.45;
            p.eagle3_expected_accepted = 3.05;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_35B_A3B_MoE_Gold_PR18:
            p.name = "Qwen4-35B-A3B-MoE-Gold (PR#16+PR#18)";
            p.base_weights_mib = 12450.0;
            p.kv_and_runtime_mib = 1150.0; // Total 13600 MiB, headroom 1248 MiB
            p.baseline_tok_per_sec = 92.0;
            p.target_verify_overhead = 1.24; // MoE routing expands slightly with verify width
            p.dflash2_pass_ratio = 0.24;
            p.eagle3_step_ratio = 0.12;
            p.dflash2_expected_accepted = 4.40;
            p.eagle3_expected_accepted = 2.95;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Qwen4_35B_A3B_MoE_Silver_PR18:
            p.name = "Qwen4-35B-A3B-MoE-Silver (PR#16+PR#18)";
            p.base_weights_mib = 11850.0;
            p.kv_and_runtime_mib = 1150.0; // Total 13000 MiB, headroom 1848 MiB
            p.baseline_tok_per_sec = 104.0;
            p.target_verify_overhead = 1.22;
            p.dflash2_pass_ratio = 0.24;
            p.eagle3_step_ratio = 0.12;
            p.dflash2_expected_accepted = 4.35;
            p.eagle3_expected_accepted = 2.90;
            p.dflash2_n_max = 7;
            p.eagle3_n_max = 5;
            break;
        case TargetModelFamily::Custom:
        default:
            p.name = "Custom";
            break;
    }
    return p;
}

struct DFlash2PlannerRequest {
    TargetModelProfile target{};
    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
    double dflash2_drafter_mib = kDFlash2DrafterQ4KMiB;
    double dflash2_scratch_mib = kDFlash2ScratchMiB;
    double eagle3_drafter_mib = kEagle3FallbackQ4KMMiB;
    double eagle3_scratch_mib = kEagle3ScratchMiB;
    bool dflash2_checkpoint_available = true;
    bool allow_eagle3_fallback = true;
};

struct DFlash2Plan {
    bool env_enabled = false;
    bool active = false;
    bool vram_fit = false;
    SpecDraftMode mode = SpecDraftMode::Disabled;

    double safe_hip_cap_mib = kRx7800XtSafeHipCapMiB;
    double base_vram_mib = 0.0;
    double drafter_vram_mib = 0.0;
    double peak_vram_mib = 0.0;
    double remaining_headroom_mib = 0.0;

    int draft_n_max = 0;
    int draft_forward_passes_per_step = 0; // 1 for DFlash-2 parallel block; n_max for EAGLE-3
    double expected_accepted_tokens = 1.0;
    double projected_speedup = 1.0;
    double sequential_eagle3_speedup = 1.0;
    double baseline_tok_per_sec = 0.0;
    double projected_tok_per_sec = 0.0;

    // Guaranteed 0.0 via exact rejection sampling (or when disabled)
    double delta_kld = 0.0;
    std::string reason;
};

// Strictly opt-in: ONLY exact string "1" enables; unset / "0" / any other value => OFF.
inline bool is_dflash2_env_enabled(const char* env_value_override = nullptr) noexcept {
    const char* val = env_value_override ? env_value_override : std::getenv(kDFlash2EnvVar);
    if (val == nullptr) {
        return false;
    }
    return std::strcmp(val, "1") == 0;
}

inline double compute_spec_speedup(double expected_accepted,
                                   double draft_cost_ratio,
                                   double verify_overhead) noexcept {
    const double step_cost = draft_cost_ratio + verify_overhead;
    if (step_cost <= 0.0) {
        return 1.0;
    }
    return std::max(1.0, expected_accepted / step_cost);
}

inline DFlash2Plan plan_dflash2_spec_decode(const DFlash2PlannerRequest& req,
                                            const char* env_value_override = nullptr) {
    DFlash2Plan plan{};
    plan.safe_hip_cap_mib = req.safe_hip_cap_mib;
    plan.base_vram_mib = req.target.base_vram_mib();
    plan.peak_vram_mib = plan.base_vram_mib;
    plan.remaining_headroom_mib = req.safe_hip_cap_mib - plan.peak_vram_mib;
    plan.baseline_tok_per_sec = req.target.baseline_tok_per_sec;
    plan.projected_tok_per_sec = req.target.baseline_tok_per_sec;
    plan.delta_kld = 0.0;

    // Reference sequential EAGLE-3 speedup for comparison
    const double eagle3_seq_cost =
        static_cast<double>(req.target.eagle3_n_max) * req.target.eagle3_step_ratio;
    plan.sequential_eagle3_speedup = compute_spec_speedup(
        req.target.eagle3_expected_accepted, eagle3_seq_cost, req.target.target_verify_overhead);

    plan.env_enabled = is_dflash2_env_enabled(env_value_override);
    if (!plan.env_enabled) {
        plan.active = false;
        plan.vram_fit = (plan.base_vram_mib <= req.safe_hip_cap_mib);
        plan.mode = SpecDraftMode::Disabled;
        plan.reason = "Disabled by default (set STRATA_DFLASH2_BLOCK_DRAFT=1 to opt in)";
        return plan;
    }

    const double dflash2_total_add = req.dflash2_drafter_mib + req.dflash2_scratch_mib;
    const double eagle3_total_add = req.eagle3_drafter_mib + req.eagle3_scratch_mib;

    // 1. Primary path: DFlash-2 single-pass parallel block-diffusion drafter
    if (req.dflash2_checkpoint_available &&
        (plan.base_vram_mib + dflash2_total_add) <= req.safe_hip_cap_mib) {
        plan.active = true;
        plan.vram_fit = true;
        plan.mode = SpecDraftMode::DFlash2ParallelBlock;
        plan.drafter_vram_mib = dflash2_total_add;
        plan.peak_vram_mib = plan.base_vram_mib + dflash2_total_add;
        plan.remaining_headroom_mib = req.safe_hip_cap_mib - plan.peak_vram_mib;
        plan.draft_n_max = req.target.dflash2_n_max;
        plan.draft_forward_passes_per_step = 1; // Single parallel block-diffusion pass
        plan.expected_accepted_tokens = req.target.dflash2_expected_accepted;
        plan.projected_speedup = compute_spec_speedup(
            req.target.dflash2_expected_accepted,
            req.target.dflash2_pass_ratio,
            req.target.target_verify_overhead);
        plan.projected_tok_per_sec = plan.baseline_tok_per_sec * plan.projected_speedup;
        plan.delta_kld = 0.0;
        plan.reason = "DFlash-2 parallel block draft active within RX 7800 XT Safe HIP Cap";
        return plan;
    }

    // 2. Automatic fallback: EAGLE-3 sequential drafter (~0.75 GiB Q4_K_M / Q8_0)
    if (req.allow_eagle3_fallback &&
        (plan.base_vram_mib + eagle3_total_add) <= req.safe_hip_cap_mib) {
        plan.active = true;
        plan.vram_fit = true;
        plan.mode = SpecDraftMode::Eagle3SequentialFallback;
        plan.drafter_vram_mib = eagle3_total_add;
        plan.peak_vram_mib = plan.base_vram_mib + eagle3_total_add;
        plan.remaining_headroom_mib = req.safe_hip_cap_mib - plan.peak_vram_mib;
        plan.draft_n_max = req.target.eagle3_n_max;
        plan.draft_forward_passes_per_step = req.target.eagle3_n_max;
        plan.expected_accepted_tokens = req.target.eagle3_expected_accepted;
        plan.projected_speedup = plan.sequential_eagle3_speedup;
        plan.projected_tok_per_sec = plan.baseline_tok_per_sec * plan.projected_speedup;
        plan.delta_kld = 0.0;
        plan.reason = req.dflash2_checkpoint_available
                          ? "Fallback to EAGLE-3 drafter within Safe HIP Cap"
                          : "DFlash-2 checkpoint unavailable; automatic EAGLE-3 fallback active";
        return plan;
    }

    // 3. Safe cap protection: never exceed 14848 MiB
    plan.active = false;
    plan.vram_fit = false;
    plan.mode = SpecDraftMode::Disabled;
    plan.drafter_vram_mib = 0.0;
    plan.peak_vram_mib = plan.base_vram_mib;
    plan.remaining_headroom_mib = req.safe_hip_cap_mib - plan.peak_vram_mib;
    plan.delta_kld = 0.0;
    plan.reason = "Insufficient VRAM headroom inside RX 7800 XT 14848 MiB Safe HIP Cap; disabled";
    return plan;
}

// =============================================================================
// Deterministic Exact Rejection Sampling Verifier Simulation
// Proves lossless output distribution (exact analytical Delta-KLD == 0.0)
// and simulates multi-token block acceptance & speedup.
// =============================================================================

struct RejectionSamplingResult {
    double exact_analytical_delta_kld = 0.0; // KL(p || p_out) where p_out is exact rejection marginal
    double max_marginal_abs_diff = 0.0;      // max_x |p_out(x) - p(x)|
    double empirical_tv_distance = 0.0;      // 0.5 * sum_x |p_emp(x) - p(x)|
    double mean_accepted_tokens_per_step = 0.0; // Includes guaranteed bonus/resampled token
    double mean_draft_accept_rate = 0.0;
    double simulated_speedup = 1.0;
    uint64_t total_steps = 0;
    uint64_t total_emitted_tokens = 0;
};

// Computes exact output marginal p_out(x) of Leviathan/Chen rejection sampling:
//   p_out(x) = q(x) * min(1, p(x)/q(x)) + (1 - alpha) * max(0, p(x) - q(x)) / Z
// where alpha = sum_y min(p(y), q(y)) and Z = sum_y max(0, p(y) - q(y)) = 1 - alpha.
// Analytically p_out(x) == p(x) identically => Delta-KLD == 0.0.
inline void verify_exact_rejection_marginal(const std::vector<double>& p,
                                            const std::vector<double>& q,
                                            double& out_delta_kld,
                                            double& out_max_abs_diff) {
    const std::size_t vocab = p.size();
    double alpha = 0.0;
    double z_residual = 0.0;
    std::vector<double> residual(vocab, 0.0);

    for (std::size_t i = 0; i < vocab; ++i) {
        alpha += std::min(p[i], q[i]);
        residual[i] = std::max(0.0, p[i] - q[i]);
        z_residual += residual[i];
    }

    double kld = 0.0;
    double max_diff = 0.0;
    for (std::size_t i = 0; i < vocab; ++i) {
        const double accept_prob = (q[i] > 0.0) ? std::min(1.0, p[i] / q[i]) : 0.0;
        const double p_accept = q[i] * accept_prob;
        const double p_resample = (z_residual > 0.0) ? (1.0 - alpha) * (residual[i] / z_residual) : 0.0;
        const double p_out = p_accept + p_resample;

        max_diff = std::max(max_diff, std::abs(p_out - p[i]));
        if (p[i] > 0.0 && p_out > 0.0) {
            kld += p[i] * std::log(p[i] / p_out);
        }
    }

    // Clamp tiny floating-point rounding below 1e-14 to exact 0.0
    out_delta_kld = (std::abs(kld) < 1e-14) ? 0.0 : std::max(0.0, kld);
    out_max_abs_diff = max_diff;
}

inline RejectionSamplingResult run_exact_rejection_sampling_sim(
    int n_max = 7,
    uint64_t num_steps = 4000,
    double target_draft_overlap = 0.80, // Yields ~4.4-4.6 accepted tokens/step for n_max=7
    double draft_pass_ratio = 0.16,
    double verify_overhead = 1.12,
    uint64_t seed = 20261206ULL) {
    RejectionSamplingResult res{};
    res.total_steps = num_steps;

    // Construct a realistic peaked target distribution p over vocab size V=16
    constexpr std::size_t kVocab = 16;
    std::vector<double> p(kVocab, 0.0);
    double p_sum = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        p[i] = std::exp(-0.45 * static_cast<double>(i));
        p_sum += p[i];
    }
    for (double& x : p) {
        x /= p_sum;
    }

    // Construct draft distribution q with controlled overlap (1 - TV(p, q) ~= target_draft_overlap)
    // Mixing p with a shifted distribution keeps exact support and realistic acceptance probability.
    std::vector<double> shifted(kVocab, 0.0);
    for (std::size_t i = 0; i < kVocab; ++i) {
        shifted[i] = p[(i + 5) % kVocab];
    }
    const double mix = std::clamp(target_draft_overlap, 0.1, 0.99);
    std::vector<double> q(kVocab, 0.0);
    double q_sum = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        q[i] = mix * p[i] + (1.0 - mix) * shifted[i];
        q_sum += q[i];
    }
    for (double& x : q) {
        x /= q_sum;
    }

    // 1. Exact analytical proof: p_out == p => Delta-KLD == 0.0
    verify_exact_rejection_marginal(p, q, res.exact_analytical_delta_kld, res.max_marginal_abs_diff);

    // Precompute residual distribution norm(max(0, p - q))
    std::vector<double> residual(kVocab, 0.0);
    double z_res = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        residual[i] = std::max(0.0, p[i] - q[i]);
        z_res += residual[i];
    }
    if (z_res > 0.0) {
        for (double& r : residual) {
            r /= z_res;
        }
    } else {
        residual = p;
    }

    // 2. Deterministic Monte Carlo block verification simulation
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::discrete_distribution<std::size_t> dist_p(p.begin(), p.end());
    std::discrete_distribution<std::size_t> dist_q(q.begin(), q.end());
    std::discrete_distribution<std::size_t> dist_res(residual.begin(), residual.end());

    std::vector<uint64_t> emp_counts(kVocab, 0);
    uint64_t total_draft_proposed = 0;
    uint64_t total_draft_accepted = 0;
    uint64_t total_emitted = 0;

    for (uint64_t step = 0; step < num_steps; ++step) {
        int accepted_in_block = 0;
        bool rejected = false;

        for (int pos = 0; pos < n_max; ++pos) {
            const std::size_t draft_tok = dist_q(rng);
            ++total_draft_proposed;

            const double ratio = (q[draft_tok] > 0.0) ? (p[draft_tok] / q[draft_tok]) : 0.0;
            const double accept_prob = std::min(1.0, ratio);
            if (u01(rng) <= accept_prob) {
                ++accepted_in_block;
                ++total_draft_accepted;
                ++emp_counts[draft_tok];
            } else {
                // Exact rejection resampling from norm(max(0, p - q))
                const std::size_t resampled_tok = dist_res(rng);
                ++emp_counts[resampled_tok];
                rejected = true;
                break;
            }
        }

        if (!rejected) {
            // All n_max draft tokens accepted => draw 1 bonus token from p
            const std::size_t bonus_tok = dist_p(rng);
            ++emp_counts[bonus_tok];
        }

        // Every verify step emits (accepted_in_block + 1) lossless tokens
        total_emitted += static_cast<uint64_t>(accepted_in_block + 1);
    }

    res.total_emitted_tokens = total_emitted;
    res.mean_accepted_tokens_per_step =
        static_cast<double>(total_emitted) / static_cast<double>(num_steps);
    res.mean_draft_accept_rate =
        (total_draft_proposed > 0)
            ? static_cast<double>(total_draft_accepted) / static_cast<double>(total_draft_proposed)
            : 0.0;

    // Empirical total variation distance against exact target p
    double tv = 0.0;
    for (std::size_t i = 0; i < kVocab; ++i) {
        const double p_emp =
            static_cast<double>(emp_counts[i]) / static_cast<double>(total_emitted);
        tv += std::abs(p_emp - p[i]);
    }
    res.empirical_tv_distance = 0.5 * tv;

    res.simulated_speedup = compute_spec_speedup(
        res.mean_accepted_tokens_per_step, draft_pass_ratio, verify_overhead);

    return res;
}

} // namespace strata::spec
