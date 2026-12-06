// Copyright (c) 2026 Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/pr19_lane01_hip_gfx1101_test.cpp
// PR #19 Lane 01: HIP / RDNA3 gfx1101 Kernel & GDN / MMVQ / WMMA Verification Suite
// Win11 MSVC/Clang-CL + Linux GCC/Clang portable (C++17, -Wall -Wextra -Werror clean).

#include "strata/kernels/fused_gdn_gfx1101_planner.hpp"
#include "strata/kernels/gfx_arch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_failures;                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
        }                                                                                          \
    } while (0)

void set_env_portable(const char* name, const char* value) {
#if defined(_WIN32)
    (void) _putenv_s(name, value ? value : "");
#else
    if (value == nullptr || value[0] == '\0') {
        (void) unsetenv(name);
    } else {
        (void) setenv(name, value, 1);
    }
#endif
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::in | std::ios::binary);
    if (!ifs.is_open()) {
        return {};
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

std::string resolve_repo_file(const std::string& rel_path) {
    const char* prefixes[] = {"", "../", "../../"};
    for (const char* p : prefixes) {
        const std::string candidate = std::string(p) + rel_path;
        std::ifstream ifs(candidate);
        if (ifs.good()) {
            return candidate;
        }
    }
    return rel_path;
}

void test_hardware_and_policy_invariants() {
    using namespace strata::kernels;

    CHECK(kGfx1101WaveSize == 32U, "gfx1101 wave size must be Wave32");
    CHECK(kGfx1101MaxLdsBytesPerCu == 65536U, "gfx1101 LDS/CU must be 65536 B");
    CHECK(kGfx1101LdsBanks == 32U, "gfx1101 LDS banks must be 32");
    CHECK(kGfx1101NumCus == 60U, "RX 7800 XT CU count must be 60");
    CHECK(kGfx1101SafeHipCapMiB == 14848U, "RX 7800 XT Safe HIP Cap must be 14848 MiB");

    // Architecture classification checks
    CHECK(gfx_arch_is_discrete_rdna3("gfx1101"), "gfx1101 is discrete RDNA3");
    CHECK(gfx_arch_is_discrete_rdna3("gfx1101:sramecc-:xnack-"), "gfx1101 target-id recognized");
    CHECK(gfx_arch_is_gfx11_wmma("gfx1101"), "gfx1101 supports Wave32 WMMA");
    CHECK(!gfx_arch_is_gfx11_wmma("gfx1030"), "gfx1030 does not support WMMA");

    // Opt-in default OFF & Win11 portable env handling
    set_env_portable(kFusedGdnEnvVar, nullptr);
    set_env_portable(kHipGraphEnvVar, nullptr);
    CHECK(!is_fused_gdn_env_enabled(), "STRATA_FUSED_GDN_GFX1101 must default OFF when unset");
    CHECK(is_hip_graph_policy_compliant(), "STRATA_HIP_GRAPH unset must be policy compliant");

    set_env_portable(kFusedGdnEnvVar, "0");
    CHECK(!is_fused_gdn_env_enabled(), "STRATA_FUSED_GDN_GFX1101=0 must be OFF");
    set_env_portable(kFusedGdnEnvVar, "true");
    CHECK(!is_fused_gdn_env_enabled(), "STRATA_FUSED_GDN_GFX1101=true must be OFF (strict '1' only)");
    set_env_portable(kFusedGdnEnvVar, "1");
    CHECK(is_fused_gdn_env_enabled(), "STRATA_FUSED_GDN_GFX1101=1 must be ON");
    set_env_portable(kFusedGdnEnvVar, nullptr);

    CHECK(is_hip_graph_policy_compliant("0"), "STRATA_HIP_GRAPH=0 must be compliant");
    CHECK(!is_hip_graph_policy_compliant("1"), "STRATA_HIP_GRAPH=1 must be rejected on Win11 ROCm 10.2");
}

void test_lds_bank_conflict_and_dispatch_plan() {
    using namespace strata::kernels;

    // Bank-conflict-free stride checks (gcd(stride, 32) == 1)
    CHECK(is_lds_stride_bank_conflict_free(9U), "stride 9 (WMMA s_x) is bank-conflict-free");
    CHECK(is_lds_stride_bank_conflict_free(17U), "stride 17 (GR g) is bank-conflict-free");
    CHECK(is_lds_stride_bank_conflict_free(33U), "stride 33 (WY C=32+1) is bank-conflict-free");
    CHECK(is_lds_stride_bank_conflict_free(65U), "stride 65 (GDN tile_v=64+1) is bank-conflict-free");
    CHECK(is_lds_stride_bank_conflict_free(129U), "stride 129 (GDN S=128+1) is bank-conflict-free");
    CHECK(!is_lds_stride_bank_conflict_free(8U), "stride 8 causes 4-way bank conflicts");
    CHECK(!is_lds_stride_bank_conflict_free(16U), "stride 16 causes 2-way bank conflicts");
    CHECK(!is_lds_stride_bank_conflict_free(32U), "stride 32 causes 32-way bank conflicts");
    CHECK(!is_lds_stride_bank_conflict_free(64U), "stride 64 causes bank conflicts");
    CHECK(!is_lds_stride_bank_conflict_free(128U), "stride 128 causes bank conflicts");

    // Default OFF dispatch plan
    GdnKernelConfig cfg{};
    const GdnWave32DispatchPlan dp_off = build_gdn_wave32_dispatch_plan(cfg, 512U, "0", "0");
    CHECK(!dp_off.active, "Dispatch plan inactive when opt-in switch is OFF");
    CHECK(!dp_off.uses_hip_graphs, "Dispatch plan never uses HIP Graphs");
    CHECK(dp_off.delta_kld == 0.0, "Delta-KLD must be 0.0 when OFF");

    // Opt-in ON dispatch plan (Win11 ROCm 10.2 compliant)
    const GdnWave32DispatchPlan dp_on = build_gdn_wave32_dispatch_plan(cfg, 512U, "1", "0");
    CHECK(dp_on.active, "Dispatch plan active when STRATA_FUSED_GDN_GFX1101=1 and STRATA_HIP_GRAPH=0");
    CHECK(!dp_on.uses_hip_graphs, "uses_hip_graphs strictly false on gfx1101");
    CHECK(dp_on.hip_graph_policy_ok, "HIP graph policy compliant");
    CHECK(dp_on.lds_fit_decode && dp_on.decode_lds_bytes <= kGfx1101MaxLdsBytesPerCu, "Decode LDS fits <= 64 KB/CU");
    CHECK(dp_on.lds_fit_prefill && dp_on.prefill_lds_bytes <= kGfx1101MaxLdsBytesPerCu, "Prefill LDS fits <= 64 KB/CU");
    CHECK(dp_on.decode_bank_conflict_free, "Decode LDS stride is bank-conflict-free");
    CHECK(dp_on.prefill_bank_conflict_free, "Prefill LDS stride is bank-conflict-free");
    CHECK(dp_on.aligned_128b_loads, "128-bit dwordx4 alignment holds for default config");
    CHECK(dp_on.decode_waves_per_wg == 8U, "Default decode workgroup has 8 Wave32s");
    CHECK(dp_on.decode_grid_x == cfg.num_heads && dp_on.decode_grid_y == 2U, "Decode grid covers 32 heads x 2 V-tiles");
    CHECK(dp_on.prefill_grid_y == 16U, "Prefill 512 tokens / chunk 32 = 16 chunks");
    CHECK(dp_on.decode_recommended_min_blocks >= 1U && dp_on.decode_recommended_min_blocks <= 2U,
          "Recommended min blocks per CU within [1, 2]");
    CHECK(dp_on.delta_kld == 0.0, "Delta-KLD must be 0.0 when ON");

    // HIP Graph violation blocks activation
    const GdnWave32DispatchPlan dp_graph_bad = build_gdn_wave32_dispatch_plan(cfg, 512U, "1", "1");
    CHECK(!dp_graph_bad.hip_graph_policy_ok, "STRATA_HIP_GRAPH=1 flagged non-compliant");
    CHECK(!dp_graph_bad.active, "Non-compliant HIP Graph policy disables dispatch");

    // Oversized LDS config rejected
    GdnKernelConfig big_cfg = cfg;
    big_cfg.decode_tile_k = 256U;
    big_cfg.decode_tile_v = 256U;
    const GdnWave32DispatchPlan dp_big = build_gdn_wave32_dispatch_plan(big_cfg, 128U, "1", "0");
    CHECK(!dp_big.lds_fit_decode, "Oversized decode tile must fail 64 KB/CU LDS check");
    CHECK(!dp_big.active, "Oversized LDS config must not activate");

    // Schedule plan parity
    const GdnSchedulePlan sched = plan_fused_gdn_gfx1101(cfg, "1");
    CHECK(sched.active && !sched.uses_hip_graphs, "Schedule plan active without HIP graphs");
    CHECK(sched.launches_eliminated == 2130U, "Eliminates 2130 launches/tok across 30 GDN layers");
    CHECK(sched.delta_kld == 0.0, "Schedule plan Delta-KLD == 0.0");
}

void test_numerical_parity_and_nan_inf_subnormal_guards() {
    using namespace strata::kernels;

    // 1. Finite/subnormal sanitizer (Delta-KLD == 0 on normal inputs)
    CHECK(gdn_sanitize_finite_f32(1.25f) == 1.25f, "Normal positive float preserved bit-exact");
    CHECK(gdn_sanitize_finite_f32(-0.5f) == -0.5f, "Normal negative float preserved bit-exact");
    CHECK(gdn_sanitize_finite_f32(0.0f) == 0.0f, "Zero preserved");
    CHECK(gdn_sanitize_finite_f32(std::numeric_limits<float>::quiet_NaN()) == 0.0f, "NaN sanitized to 0");
    CHECK(gdn_sanitize_finite_f32(std::numeric_limits<float>::infinity()) == 0.0f, "+Inf sanitized to 0");
    CHECK(gdn_sanitize_finite_f32(-std::numeric_limits<float>::infinity()) == 0.0f, "-Inf sanitized to 0");
    CHECK(gdn_sanitize_finite_f32(std::numeric_limits<float>::denorm_min()) == 0.0f, "Subnormal flushed to 0");

    // 2. Unfused vs Fused LDS-Tiled single-step GDN parity
    constexpr uint32_t d_k = 64U;
    constexpr uint32_t d_v = 64U;
    std::vector<float> S_in(d_k * d_v);
    std::vector<float> q(d_k), k(d_k), v(d_v);
    for (uint32_t i = 0; i < d_k * d_v; ++i) {
        S_in[i] = 0.01f * std::sin(static_cast<float>(i + 1) * 0.17f);
    }
    for (uint32_t i = 0; i < d_k; ++i) {
        q[i] = 0.25f * std::cos(static_cast<float>(i + 1) * 0.31f);
        k[i] = 0.25f * std::sin(static_cast<float>(i + 1) * 0.23f);
    }
    for (uint32_t j = 0; j < d_v; ++j) {
        v[j] = 0.5f * std::sin(static_cast<float>(j + 1) * 0.13f);
    }

    std::vector<float> S_ref, out_ref, S_fused, out_fused;
    gdn_step_unfused_reference(S_in, q, k, v, 0.92f, 0.35f, d_k, d_v, S_ref, out_ref);
    gdn_step_fused_lds_tiled(S_in, q, k, v, 0.92f, 0.35f, d_k, d_v, 32U, 32U, S_fused, out_fused);
    const GdnNumericalAudit step_audit = audit_vec_diff(S_ref, S_fused, out_ref, out_fused, 1e-6);
    CHECK(step_audit.passed && step_audit.delta_kld == 0.0, "Fused LDS-tiled GDN step matches unfused reference (Delta-KLD=0)");

    // 3. WY-Form Chunked Prefill parity vs sequential GDN steps (C = 8)
    constexpr std::size_t C = 8;
    std::vector<std::vector<float>> Q_c(C, std::vector<float>(d_k));
    std::vector<std::vector<float>> K_c(C, std::vector<float>(d_k));
    std::vector<std::vector<float>> V_c(C, std::vector<float>(d_v));
    std::vector<float> g_c(C), beta_c(C);
    for (std::size_t t = 0; t < C; ++t) {
        g_c[t] = 0.85f + 0.01f * static_cast<float>(t);
        beta_c[t] = 0.20f + 0.02f * static_cast<float>(t);
        for (uint32_t i = 0; i < d_k; ++i) {
            Q_c[t][i] = 0.15f * std::cos(static_cast<float>((t + 1) * 31 + i));
            K_c[t][i] = 0.15f * std::sin(static_cast<float>((t + 1) * 19 + i));
        }
        for (uint32_t j = 0; j < d_v; ++j) {
            V_c[t][j] = 0.30f * std::cos(static_cast<float>((t + 1) * 11 + j));
        }
    }

    std::vector<float> S_seq = S_in;
    std::vector<std::vector<float>> O_seq(C);
    for (std::size_t t = 0; t < C; ++t) {
        std::vector<float> S_next, o_t;
        gdn_step_unfused_reference(S_seq, Q_c[t], K_c[t], V_c[t], g_c[t], beta_c[t], d_k, d_v, S_next, o_t);
        S_seq = std::move(S_next);
        O_seq[t] = std::move(o_t);
    }

    std::vector<float> S_wy;
    std::vector<std::vector<float>> O_wy;
    gdn_prefill_wy_chunk_reference(S_in, Q_c, K_c, V_c, g_c, beta_c, d_k, d_v, S_wy, O_wy);
    const GdnNumericalAudit wy_audit = audit_vec_diff(S_seq, S_wy, O_seq[C - 1], O_wy[C - 1], 1e-5);
    CHECK(wy_audit.passed && wy_audit.delta_kld == 0.0, "WY-form chunked prefill matches sequential GDN (Delta-KLD=0)");

    // 4. Extreme zero-decay guard in WY-form chunked prefill (must produce zero NaNs)
    std::vector<float> g_zero(C, 0.0f);
    std::vector<float> S_wy_zero;
    std::vector<std::vector<float>> O_wy_zero;
    gdn_prefill_wy_chunk_reference(S_in, Q_c, K_c, V_c, g_zero, beta_c, d_k, d_v, S_wy_zero, O_wy_zero);
    bool all_finite = true;
    for (float x : S_wy_zero) {
        if (!std::isfinite(x)) all_finite = false;
    }
    for (const auto& row : O_wy_zero) {
        for (float x : row) {
            if (!std::isfinite(x)) all_finite = false;
        }
    }
    CHECK(all_finite, "WY-form chunked prefill stays 100% finite even when g == 0.0f");
}

void test_kernel_source_contracts() {
    struct Contract {
        const char* rel_path;
        std::vector<const char*> required_tokens;
    };

    const std::vector<Contract> contracts = {
        {
            "engine/src/kernels/cuda/rdna_mmvq.cu",
            {
                "__AMDGCN_WAVEFRONT_SIZE == 32",
                "kGfx1101MaxLdsBytes = 65536u",
                "STRATA_MMVQ_LAUNCH_BOUNDS",
                "constexpr int kSxStride = 9;",
                "static_assert(sizeof(s_x) + sizeof(s_xd) <= kGfx1101MaxLdsBytes"
            }
        },
        {
            "engine/src/kernels/cuda/rdna_gr.cu",
            {
                "__AMDGCN_WAVEFRONT_SIZE == 32",
                "kGfx1101MaxLdsBytes = 65536u",
                "kGrSubnormalFloor",
                "STRATA_GR_LAUNCH_BOUNDS",
                "constexpr int kUcStride = UC + 1;",
                "isfinite(amax)",
                "isfinite(denom)"
            }
        },
        {
            "engine/src/kernels/cuda/fused_gdn.cu",
            {
                "__AMDGCN_WAVEFRONT_SIZE == 32",
                "kGfx1101MaxLdsBytes = 65536u",
                "kGdnLdsStride = S + 1",
                "kGdnSubnormalFloor",
                "STRATA_GDN_LAUNCH_BOUNDS",
                "gdn_wave32_sum",
                "__builtin_amdgcn_permlanex16",
                "isfinite(denom)"
            }
        },
        {
            "engine/src/kernels/hip/hip_unsloth_wmma.cu",
            {
                "__AMDGCN_WAVEFRONT_SIZE == 32",
                "kGfx1101MaxLdsBytes = 65536u",
                "STRATA_WMMA_LAUNCH_BOUNDS",
                "constexpr int kSxStride = 9;",
                "static_assert(sizeof(b_lds) <= kGfx1101MaxLdsBytes",
                "static_assert(sizeof(sA) + sizeof(sB) <= kGfx1101MaxLdsBytes",
                "static_assert(sizeof(sW) + sizeof(sX) + sizeof(s_grid) <= kGfx1101MaxLdsBytes",
                "const int k_align = (ggml_type == 8 || ggml_type == 40) ? 64 : 256;"
            }
        }
    };

    for (const auto& c : contracts) {
        const std::string resolved = resolve_repo_file(c.rel_path);
        const std::string content = read_text_file(resolved);
        CHECK(!content.empty(), (std::string("Readable kernel source: ") + c.rel_path).c_str());
        for (const char* tok : c.required_tokens) {
            CHECK(content.find(tok) != std::string::npos,
                  (std::string(c.rel_path) + " missing contract token: " + tok).c_str());
        }
    }
}

}  // namespace

int main() {
    test_hardware_and_policy_invariants();
    test_lds_bank_conflict_and_dispatch_plan();
    test_numerical_parity_and_nan_inf_subnormal_guards();
    test_kernel_source_contracts();

    if (g_failures == 0) {
        std::printf("[PASS] pr19_lane01_hip_gfx1101_test: %d/%d checks passed (0 warnings, Delta-KLD=0).\n",
                    g_checks, g_checks);
        return 0;
    }
    std::fprintf(stderr, "[FAIL] pr19_lane01_hip_gfx1101_test: %d/%d checks failed.\n",
                 g_failures, g_checks);
    return 1;
}
