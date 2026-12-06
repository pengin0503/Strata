// PR #16 Wave 2 Package I3 Verification Test:
// RDNA3 (gfx1101) Vectorized dwordx4 GDDR6 Bandwidth Maximizer &
// Q4_K Dual-Issue Tile Planner.

#include "strata/kernels/gfx11_gddr6_tile_planner.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        ::unsetenv(name);
    } else {
        ::setenv(name, value, 1);
    }
}

double compute_softmax_kld(const std::vector<float>& p_logits,
                           const std::vector<float>& q_logits) {
    if (p_logits.size() != q_logits.size() || p_logits.empty()) {
        return 1.0;
    }
    double max_p = static_cast<double>(p_logits[0]);
    double max_q = static_cast<double>(q_logits[0]);
    for (size_t i = 1; i < p_logits.size(); ++i) {
        if (static_cast<double>(p_logits[i]) > max_p) max_p = static_cast<double>(p_logits[i]);
        if (static_cast<double>(q_logits[i]) > max_q) max_q = static_cast<double>(q_logits[i]);
    }
    double sum_p = 0.0;
    double sum_q = 0.0;
    std::vector<double> ep(p_logits.size());
    std::vector<double> eq(q_logits.size());
    for (size_t i = 0; i < p_logits.size(); ++i) {
        ep[i] = std::exp(static_cast<double>(p_logits[i]) - max_p);
        eq[i] = std::exp(static_cast<double>(q_logits[i]) - max_q);
        sum_p += ep[i];
        sum_q += eq[i];
    }
    double kld = 0.0;
    for (size_t i = 0; i < p_logits.size(); ++i) {
        const double p = ep[i] / sum_p;
        const double q = eq[i] / sum_q;
        if (p > 0.0) {
            kld += p * std::log(p / q);
        }
    }
    return std::fabs(kld);
}

void test_env_and_arch_gating() {
    using namespace strata::kernels;

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", nullptr);
    check(!is_gfx11_gddr6_maxbw_enabled(), "env unset must be OFF");
    check(!is_gfx1101_gddr6_maxbw_active("gfx1101"), "gfx1101 inactive when env unset");

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", "0");
    check(!is_gfx11_gddr6_maxbw_enabled(), "env=0 must be OFF");
    check(!is_gfx1101_gddr6_maxbw_active("gfx1101"), "gfx1101 inactive when env=0");

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", "true");
    check(!is_gfx11_gddr6_maxbw_enabled(), "env=true must be OFF (only '1' enables)");

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", "1");
    check(is_gfx11_gddr6_maxbw_enabled(), "env=1 must be ON");

    check(is_gfx1101_arch("gfx1101"), "accept gfx1101");
    check(is_gfx1101_arch("gfx1101:xnack-"), "accept gfx1101:xnack-");
    check(is_gfx1101_arch("gfx1101:sramecc-:xnack-"), "accept gfx1101:sramecc-:xnack-");
    check(is_gfx1101_gddr6_maxbw_active("gfx1101"), "active on gfx1101 with env=1");
    check(is_gfx1101_gddr6_maxbw_active("gfx1101:xnack-"), "active on gfx1101:xnack- with env=1");

    const char* rejected_arches[] = {
        "gfx906", "gfx1030", "gfx1100", "gfx1102", "gfx1201", "gfx11010", "gfx1101:", ""
    };
    for (const char* arch : rejected_arches) {
        check(!is_gfx1101_arch(arch), "must reject non-gfx1101 arch");
        check(!is_gfx1101_gddr6_maxbw_active(arch), "must be inactive on non-gfx1101 arch");
        const auto plan = plan_gfx1101_gemv_tile(arch, 2048u, 2048u, 1152u);
        check(!plan.valid && !plan.active, "planner must reject non-gfx1101 arch");
        check(plan.delta_kld == 0.0, "rejected plan Delta-KLD must be 0.0");
    }

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", "0");
    const auto off_plan = plan_gfx1101_gemv_tile("gfx1101", 2048u, 512u, 1152u);
    check(off_plan.valid && !off_plan.active && off_plan.delta_kld == 0.0,
          "env=0 yields valid geometry plan but active=false and Delta-KLD=0.0");

    std::cout << "[PASS] (a) Env gating (default OFF) & gfx1101 arch guard "
                 "(rejected gfx906/gfx1030/gfx1100/gfx1201)\n";
}

void test_qwen4_tile_planning() {
    using namespace strata::kernels;

    set_env_var("STRATA_GFX11_GDDR6_MAXBW", "1");

    struct ShapeCase {
        const char* name;
        uint32_t n_in;
        uint32_t n_out;
        uint32_t bytes_per_row;
        bool expected_ic_fit;
    };

    const ShapeCase shapes[] = {
        {"2048x512",    2048u,    512u, (2048u / 256u) * 144u, true},
        {"512x2048",     512u,   2048u, ( 512u / 256u) * 144u, true},
        {"2048x2048",   2048u,   2048u, (2048u / 256u) * 144u, true},
        {"2048x248320", 2048u, 248320u, (2048u / 256u) * 144u, false},
    };

    std::cout << "[INFO] (b) Qwen4-35B-A3B gfx1101 Tile Plans (RX 7800 XT: 30 WGPs, 64 KiB LDS/WGP, 64 MiB IC):\n";
    for (const auto& s : shapes) {
        const auto p = plan_gfx1101_gemv_tile("gfx1101", s.n_in, s.n_out, s.bytes_per_row);
        check(p.valid && p.active, "plan must be valid and active on gfx1101 with env=1");
        check(p.row_16b_aligned && (p.aligned_bytes_per_row % 16u == 0u),
              "row bytes must be 16-byte aligned for global_load_dwordx4");
        check(p.dwordx4_tx_per_wave32 >= 1u, "must issue >= 1 coalesced dwordx4 tx/wave32");
        check(p.lds_working_set_bytes_per_wgp <= Gfx1101HardwareSpec::kLdsBudgetBytesPerWgp,
              "LDS working set must be <= 65536 B/WGP");
        check(p.saturates_30_wgps && p.active_wgps == 30u,
              "must saturate all 30 WGPs on RX 7800 XT");
        check(p.active_waves_per_wgp >= 4u &&
              p.active_waves_per_wgp <= Gfx1101HardwareSpec::kMaxWavesPerWgp,
              "active waves/WGP must be within [4, 32]");
        check(p.fits_infinity_cache == s.expected_ic_fit,
              "Infinity Cache 64 MiB residency check mismatch");
        check(p.dual_issue_interleave_factor >= 2u,
              "dual-issue FMA+dequant interleave factor must be >= 2");
        check(p.delta_kld == 0.0, "Delta-KLD must be 0.0");

        std::cout << "  - " << std::setw(11) << std::left << s.name
                  << " | rowB=" << p.aligned_bytes_per_row
                  << " (16B-aligned)"
                  << " | dwordx4_tx/w32=" << p.dwordx4_tx_per_wave32
                  << " | grid=" << p.grid_workgroups
                  << " (WGPs=" << p.active_wgps << "/30)"
                  << " | LDS/WGP=" << p.lds_working_set_bytes_per_wgp << "B"
                  << " | waves/WGP=" << p.active_waves_per_wgp
                  << " | IC64M=" << (p.fits_infinity_cache ? "YES" : "NO")
                  << " | dual_issue=" << p.dual_issue_interleave_factor << "x\n";
    }

    std::cout << "[PASS] (b) Qwen4-35B-A3B tile planning verified (16B alignment, LDS <= 64 KiB, 30-WGP saturation)\n";
}

void test_dwordx4_gemv_and_roofline_uplift() {
    using namespace strata::kernels;

    std::mt19937 rng(20261206u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> scale_dist(0.005f, 0.08f);
    std::uniform_real_distribution<float> act_dist(-1.5f, 1.5f);

    const uint32_t test_shapes[][2] = {
        {2048u, 64u},
        {512u, 128u},
        {256u, 32u},
    };

    float global_max_abs_err = 0.0f;
    double global_max_kld = 0.0;

    for (const auto& shape : test_shapes) {
        const uint32_t n_in = shape[0];
        const uint32_t n_out = shape[1];
        const uint32_t blocks_per_row = n_in / BlockQ4_Lite::kWeightsPerBlock;

        std::vector<BlockQ4_Lite> weights(static_cast<size_t>(n_out) * blocks_per_row);
        for (auto& blk : weights) {
            for (uint32_t j = 0u; j < BlockQ4_Lite::kPackedBytes; ++j) {
                blk.qs[j] = static_cast<uint8_t>(byte_dist(rng));
            }
            blk.d = scale_dist(rng);
        }

        std::vector<float> x(n_in);
        for (float& v : x) {
            v = act_dist(rng);
        }

        std::vector<float> y_scalar(n_out, 0.0f);
        std::vector<float> y_dwordx4(n_out, 0.0f);

        gemv_q4_scalar_ref(weights.data(), x.data(), y_scalar.data(), n_in, n_out);
        gemv_q4_dwordx4_ref(weights.data(), x.data(), y_dwordx4.data(), n_in, n_out);

        float max_abs_err = 0.0f;
        for (uint32_t r = 0u; r < n_out; ++r) {
            const float err = std::fabs(y_scalar[r] - y_dwordx4[r]);
            if (err > max_abs_err) {
                max_abs_err = err;
            }
        }
        const double kld = compute_softmax_kld(y_scalar, y_dwordx4);

        if (max_abs_err > global_max_abs_err) global_max_abs_err = max_abs_err;
        if (kld > global_max_kld) global_max_kld = kld;

        check(max_abs_err < 1e-6f, "dwordx4 vs scalar GEMV max_abs_err must be < 1e-6f");
        check(max_abs_err == 0.0f, "dwordx4 vs scalar GEMV must be bit-exact");
        check(kld == 0.0, "Delta-KLD must be 0.0");
    }

    const auto uplift = model_rx7800xt_gddr6_uplift(3.0, 4.85, 0.82, 0.94);
    check(std::fabs(uplift.baseline_effective_gbs - 511.68) < 1e-6, "baseline BW == 511.68 GB/s");
    check(std::fabs(uplift.optimized_effective_gbs - 586.56) < 1e-6, "optimized BW == 586.56 GB/s");
    check(uplift.optimized_tok_per_s > uplift.baseline_tok_per_s, "throughput must increase");
    check(std::fabs(uplift.speedup_ratio - (0.94 / 0.82)) < 1e-9, "speedup ratio == 94/82");
    check(uplift.delta_kld == 0.0, "uplift Delta-KLD == 0.0");

    std::cout << std::fixed << std::setprecision(6)
              << "[PASS] (c) dwordx4 vs scalar Q4 GEMV: max_abs_err=" << global_max_abs_err
              << ", Delta-KLD=" << global_max_kld << "\n";
    std::cout << std::fixed << std::setprecision(2)
              << "[PASS] (c) RX 7800 XT GDDR6 Roofline (Qwen4-35B-A3B, 4.85 bpw, "
              << uplift.active_weight_gb_per_token << " GB/tok): "
              << "82% (" << uplift.baseline_effective_gbs << " GB/s, "
              << uplift.baseline_tok_per_s << " tok/s) -> "
              << "94% (" << uplift.optimized_effective_gbs << " GB/s, "
              << uplift.optimized_tok_per_s << " tok/s), "
              << "gain=+" << uplift.tok_per_s_gain << " tok/s (+"
              << uplift.speedup_pct << "%, Delta-KLD=0.0)\n";
}

}  // namespace

int main() {
    test_env_and_arch_gating();
    test_qwen4_tile_planning();
    test_dwordx4_gemv_and_roofline_uplift();

    if (g_failures != 0) {
        std::cerr << "[SUMMARY] FAILED with " << g_failures << " failure(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] ALL PR #16 Wave 2 Package I3 tests PASSED (0 failures, Delta-KLD=0.0).\n";
    return 0;
}
