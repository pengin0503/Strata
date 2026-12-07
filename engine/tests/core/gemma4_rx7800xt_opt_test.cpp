// Gemma 4 (26B-A4B, 12B Unified, E4B, E2B) RX 7800 XT (gfx1101) Optimization Unit Tests
// Uses always-active STRATA_TEST_CHECK (never disabled by -DNDEBUG).

#include "strata/kernels/gemma4_kv_ring.hpp"
#include "strata/kernels/gemma4_rdna3_head512_fa.hpp"
#include "strata/kernels/gemma4_moe_rdna3.hpp"
#include "strata/kernels/gemma4_ple_mtp_rdna3.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define STRATA_TEST_CHECK(cond)                                                       \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

struct ScopedUnsetEnv {
    std::string name;
    bool had = false;
    std::string old_val;
    explicit ScopedUnsetEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(name.c_str())) {
            had = true;
            old_val = v;
        }
#if defined(_WIN32)
        _putenv_s(name.c_str(), "");
#else
        unsetenv(name.c_str());
#endif
    }
    ~ScopedUnsetEnv() {
#if defined(_WIN32)
        _putenv_s(name.c_str(), had ? old_val.c_str() : "");
#else
        if (had) setenv(name.c_str(), old_val.c_str(), 1);
        else unsetenv(name.c_str());
#endif
    }
};

void test_default_off_invariants() {
    ScopedUnsetEnv e1("STRATA_GEMMA4_KV_RING");
    ScopedUnsetEnv e2("STRATA_GEMMA4_RDNA3_FA");
    ScopedUnsetEnv e3("STRATA_GEMMA4_MOE_RDNA3");
    ScopedUnsetEnv e4("STRATA_GEMMA4_MOE_DUAL_STREAM");
    ScopedUnsetEnv e5("STRATA_GEMMA4_MOE_NT_MALL");
    ScopedUnsetEnv e6("STRATA_GEMMA4_PLE_FUSE");
    ScopedUnsetEnv e7("STRATA_GEMMA4_MTP_OPT");

    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_kv_ring_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_rdna3_fa_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_moe_rdna3_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_moe_dual_stream_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_moe_nt_mall_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_ple_fuse_enabled());
    STRATA_TEST_CHECK(!strata::kernels::gemma4::is_gemma4_mtp_opt_enabled());
    std::printf("[PASS] 1. All 7 Gemma 4 opt-in env flags default OFF (Delta-KLD = 0.0)\n");
}

void test_all_four_geometries_and_kv_sharing() {
    using namespace strata::kernels::gemma4;
    const auto g26 = make_gemma4_26b_a4b_geometry();
    const auto g12 = make_gemma4_12b_unified_geometry();
    const auto ge4 = make_gemma4_e4b_geometry();
    const auto ge2 = make_gemma4_e2b_geometry();

    STRATA_TEST_CHECK(g26.n_layer == 30 && g26.n_embd == 2816 && g26.n_ff_exp == 704 && g26.k_eq_v_global);
    STRATA_TEST_CHECK(g12.n_layer == 48 && g12.n_embd == 3840 && g12.n_head_kv_global == 1 && g12.k_eq_v_global);
    STRATA_TEST_CHECK(ge4.n_layer == 42 && ge4.swa_window == 512 && !ge4.k_eq_v_global && ge4.ple_dim == 256);
    STRATA_TEST_CHECK(ge2.n_layer == 35 && ge2.swa_period == 5 && !ge2.k_eq_v_global && ge2.use_double_wide_mlp);

    // E4B Cross-Layer KV Sharing: layers 0..23 owned (20 SWA + 4 Global), 24..41 -> 22/23 (42.86% saved)
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_layers(ge4) == 24u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_global_layers(ge4) == 4u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_swa_layers(ge4) == 20u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge4, 24u) == 22u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge4, 29u) == 23u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge4, 41u) == 23u);
    STRATA_TEST_CHECK(std::fabs(CrossLayerKvShareMap::kv_savings_ratio(ge4) - (18.0 / 42.0)) < 1e-6);

    // E2B Cross-Layer KV Sharing: layers 0..14 owned (12 SWA + 3 Global), 15..34 -> 13/14 (57.14% saved)
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_layers(ge2) == 15u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_global_layers(ge2) == 3u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::owned_swa_layers(ge2) == 12u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge2, 15u) == 13u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge2, 19u) == 14u);
    STRATA_TEST_CHECK(CrossLayerKvShareMap::donor_layer(ge2, 34u) == 14u);
    STRATA_TEST_CHECK(std::fabs(CrossLayerKvShareMap::kv_savings_ratio(ge2) - (20.0 / 35.0)) < 1e-6);

    std::printf("[PASS] 2. All 4 Gemma 4 geometries + E4B/E2B Cross-Layer KV Sharing exact\n");
}

void test_rdna3_head512_fa_and_compact_kv_parity() {
    using namespace strata::kernels::gemma4;
    const auto cfg_g = make_gfx1101_global_d512_config(Gemma4KvPrecision::kFp16, true);
    STRATA_TEST_CHECK(cfg_g.is_valid_gfx1101_config());
    STRATA_TEST_CHECK(cfg_g.lds_bytes() <= Rdna3Gemma4FaConfig::kGfx1101TargetLdsBytes);
    STRATA_TEST_CHECK(cfg_g.blocks_per_cu_by_lds() >= 4u);

    // Verify rejected dead ends are blocked
    auto bad_lever_a = cfg_g; bad_lever_a.chunk_pv = false;
    STRATA_TEST_CHECK(!bad_lever_a.is_valid_gfx1101_config());
    auto bad_tile64 = cfg_g; bad_tile64.tile_n = 64u;
    STRATA_TEST_CHECK(!bad_tile64.is_valid_gfx1101_config());
    auto bad_wmma512 = cfg_g; bad_wmma512.use_wmma = true;
    STRATA_TEST_CHECK(!bad_wmma512.is_valid_gfx1101_config());
    auto bad_fp8 = make_gfx1101_global_d512_config(Gemma4KvPrecision::kFp8E4M3, false);
    STRATA_TEST_CHECK(!bad_fp8.is_valid_gfx1101_config());
    auto bad_q4 = make_gfx1101_global_d512_config(Gemma4KvPrecision::kQ4_0, false);
    STRATA_TEST_CHECK(!bad_q4.is_valid_gfx1101_config());

    // Numerical parity: dual-chunked (KC=64, TILE=32) on Compact 640-row vs naive separate K(512)/V(512)
    constexpr uint32_t D = 512u;
    constexpr uint32_t T = 45u;
    std::vector<float> q(D), q_folded(D), q_norm(D), k_norm(D);
    for (uint32_t d = 0; d < D; ++d) {
        q_norm[d] = 0.8f + 0.001f * static_cast<float>(d % 37);
        k_norm[d] = 1.1f - 0.002f * static_cast<float>(d % 29);
        q[d] = std::sin(0.03f * static_cast<float>(d + 1));
    }
    std::vector<float> q_norm_fold(D);
    CompactGlobalKVRow::fold_knorm_into_qnorm(q_norm.data(), k_norm.data(), q_norm_fold.data());
    for (uint32_t d = 0; d < D; ++d) q_folded[d] = q[d] * q_norm_fold[d];

    std::vector<float> k_std(T * D), v_std(T * D), kv_compact(T * CompactGlobalKVRow::kCompactStride);
    for (uint32_t t = 0; t < T; ++t) {
        std::vector<float> v_base(D), k_rot(128);
        for (uint32_t d = 0; d < D; ++d) {
            v_base[d] = std::cos(0.02f * static_cast<float>(t * 17 + d));
        }
        for (uint32_t d = 0; d < 128; ++d) {
            k_rot[d] = v_base[d] * k_norm[d] * 0.95f;  // simulated RoPE(k_norm(v))
            k_std[t * D + d] = k_rot[d];
        }
        for (uint32_t d = 128; d < D; ++d) {
            k_std[t * D + d] = v_base[d] * k_norm[d];
        }
        for (uint32_t d = 0; d < D; ++d) v_std[t * D + d] = v_base[d];
        CompactGlobalKVRow::pack_row(k_rot.data(), v_base.data(), &kv_compact[t * CompactGlobalKVRow::kCompactStride]);
    }

    std::vector<float> q_std(D);
    for (uint32_t d = 0; d < D; ++d) q_std[d] = q[d] * q_norm[d];

    std::vector<float> out_std(D), out_cmp(D), out_std_perm(D);
    gemma4_dual_chunked_fa_ref(q_std.data(), k_std.data(), v_std.data(), T, D, D, D, T, D, out_std.data());
    gemma4_dual_chunked_fa_ref(
        q_folded.data(),
        kv_compact.data(),
        kv_compact.data() + CompactGlobalKVRow::kRotDim,
        T, D, CompactGlobalKVRow::kCompactStride, CompactGlobalKVRow::kCompactStride,
        32u, 64u, out_cmp.data());

    CompactGlobalKVRow::permute_head_vec_for_v_view(out_std.data(), out_std_perm.data());
    for (uint32_t d = 0; d < D; ++d) {
        STRATA_TEST_CHECK(std::fabs(out_cmp[d] - out_std_perm[d]) < 1e-5f);
    }
    std::printf("[PASS] 3. RDNA3 dual-chunked D=512 FA + Compact 640-row K=V bit-tight parity (<1e-5)\n");
}

void test_moe_ple_and_mtp_contracts() {
    using namespace strata::kernels::gemma4;
    // MoE 26B-A4B
    STRATA_TEST_CHECK(Gemma4Moe26BGeometry::is_wave32_tail_free());
    const auto nt_exp = resolve_gfx1101_mall_policy(MallCacheRole::kRoutedExpertWeights, true);
    const auto nt_rtr = resolve_gfx1101_mall_policy(MallCacheRole::kRouterFp32Weights, true);
    STRATA_TEST_CHECK(nt_exp.slc && nt_exp.dlc);
    STRATA_TEST_CHECK(!nt_rtr.slc && !nt_rtr.dlc);

    FusedGeGluWave32Plan ge_plan{};
    STRATA_TEST_CHECK(ge_plan.is_occupancy_safe());

    std::vector<float> logits(128, -1.0f);
    logits[5] = 4.0f; logits[17] = 3.5f; logits[99] = 3.0f;
    const auto routed = gemma4_route_top8_fp32_ref(logits.data());
    STRATA_TEST_CHECK(routed.ids[0] == 5 && routed.ids[1] == 17 && routed.ids[2] == 99);
    float wsum = 0.0f;
    for (int k = 0; k < 8; ++k) wsum += routed.weights[k];
    STRATA_TEST_CHECK(std::fabs(wsum - 1.0f) < 1e-5f);

    const auto budget = Gemma4MoeCacheBudget::plan(13500u, 1800u, 1466u);
    STRATA_TEST_CHECK(!budget.full_vram_resident && budget.decode_only_lru && budget.expert_cache_vram_mib == 11224u);

    // PLE megakernel & residency
    const auto e4_ple = FusedPleMegakernelPlan::for_e4b();
    const auto e2_ple = FusedPleMegakernelPlan::for_e2b();
    STRATA_TEST_CHECK(e4_ple.fits_gfx1101_lds() && e4_ple.saved_launches_per_token() == 210u);
    STRATA_TEST_CHECK(e2_ple.fits_gfx1101_lds() && e2_ple.saved_launches_per_token() == 175u);
    STRATA_TEST_CHECK(is_ple_quant_recommended(PleQuantType::kQ5K));
    STRATA_TEST_CHECK(!is_ple_quant_recommended(PleQuantType::kQ4K));
    STRATA_TEST_CHECK(select_ple_residency(10800u) == PleResidencyMode::kVramFullResident);

    // 4-layer G-MTP policy & clustered vocab
    STRATA_TEST_CHECK(ClusteredVocabHeadSpec::mac_reduction_factor() > 42.0);
    const auto m26_hyb = Gemma4MtpPolicy::resolve(Gemma4Variant::k26BA4B, true, false, 512u);
    const auto m12_vram = Gemma4MtpPolicy::resolve(Gemma4Variant::k12BUnified, false, false, 512u);
    const auto m_short = Gemma4MtpPolicy::resolve(Gemma4Variant::k26BA4B, false, false, 8u);
    STRATA_TEST_CHECK(m26_hyb.recommended_draft_n == 2u && !m26_hyb.hip_graph_safe);
    STRATA_TEST_CHECK(m12_vram.recommended_draft_n == 3u && m12_vram.hip_graph_safe);
    STRATA_TEST_CHECK(m_short.recommended_draft_n == 0u);

    std::printf("[PASS] 4. Gemma 4 26B MoE, E4B/E2B PLE megakernel & 4-Layer G-MTP contracts verified\n");
}

}  // namespace

int main() {
    test_default_off_invariants();
    test_all_four_geometries_and_kv_sharing();
    test_rdna3_head512_fa_and_compact_kv_parity();
    test_moe_ple_and_mtp_contracts();
    std::printf("GEMMA4_RX7800XT_OPT_TEST PASS: all 4 suites passed\n");
    return 0;
}
