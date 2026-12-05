#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

#include "../include/strata/kernels/gemma4_kv_ring.hpp"
#include "../include/strata/kernels/shifter_sq4_gfx1101.hpp"

using namespace strata::kernels::gemma4;
using namespace strata::kernels::shifter;

static void test_gemma4_geometry_and_ring() {
    assert(!is_gemma4_kv_ring_enabled());  // Default OFF invariant

    constexpr auto g26 = make_gemma4_26b_a4b_geometry();
    assert(g26.n_layer == 30);
    assert(g26.n_expert == 128 && g26.n_expert_used == 8);
    uint32_t global_cnt = 0;
    for (uint32_t l = 0; l < g26.n_layer; ++l) {
        const bool is_g = is_global_layer(g26, l);
        if (is_g) {
            assert(l == 5 || l == 11 || l == 17 || l == 23 || l == 29);
            ++global_cnt;
        }
    }
    assert(global_cnt == 5);

    constexpr auto g12 = make_gemma4_12b_unified_geometry();
    assert(g12.n_layer == 48);
    uint32_t g12_global = 0;
    for (uint32_t l = 0; l < g12.n_layer; ++l) {
        if (is_global_layer(g12, l)) ++g12_global;
    }
    assert(g12_global == 8);

    // SWA ring capacity: GGML_PAD(1024 + 512, 256) == 1536
    assert(swa_ring_capacity(1024, 512) == 1536);
    assert(swa_ring_slot(1536, 1536) == 0);
    assert(swa_ring_slot(2000, 1536) == 464);

    // Partial RoPE freq table: 64x 1.0f + 192x 1e30f
    const auto freqs = build_global_prope_freqs(g26);
    assert(freqs.size() == 256);
    for (uint32_t i = 0; i < 64; ++i) assert(freqs[i] == 1.0f);
    for (uint32_t i = 64; i < 256; ++i) assert(freqs[i] == 1.0e30f);

    // Final logit softcap=30.0
    assert(std::fabs(apply_final_logit_softcap(0.0f, 30.0f)) < 1e-6f);
    assert(apply_final_logit_softcap(1000.0f, 30.0f) <= 30.0f);
    assert(apply_final_logit_softcap(-1000.0f, 30.0f) >= -30.0f);

    // RDNA 3 head_dim=512 LDS tile budget
    static_assert(Rdna3Head512TileConfig::estimated_lds_bytes() == 16384u, "16 KB LDS");
    static_assert(Rdna3Head512TileConfig::estimated_lds_bytes() < Rdna3Head512TileConfig::kLdsLimitBytes, "Fits 64 KB LDS");
    assert(Rdna3Head512TileConfig::prefer_f16_kv_on_gfx1101(4000, 1200));
    assert(!Rdna3Head512TileConfig::prefer_f16_kv_on_gfx1101(1500, 1200));
}

static void test_gemma4_compact_kv_equivalence() {
    // Verify -37.5% memory reduction
    assert(std::fabs(CompactGlobalKVRow::memory_reduction_ratio() - 0.375f) < 1e-6f);

    constexpr uint32_t D = CompactGlobalKVRow::kHeadDim;
    constexpr uint32_t R = CompactGlobalKVRow::kRotDim;

    std::vector<float> q_raw(D), q_norm(D), k_norm(D), v_base(D), k_rot(R), o_proj_row(D);
    for (uint32_t i = 0; i < D; ++i) {
        q_raw[i] = std::sin(0.031f * static_cast<float>(i + 1));
        q_norm[i] = 0.8f + 0.001f * static_cast<float>(i % 17);
        k_norm[i] = 1.1f - 0.002f * static_cast<float>(i % 13);
        v_base[i] = std::cos(0.027f * static_cast<float>(i + 3));
        o_proj_row[i] = std::sin(0.019f * static_cast<float>(i + 7));
    }
    for (uint32_t i = 0; i < R; ++i) {
        k_rot[i] = v_base[i] * k_norm[i] * 0.95f;  // simulated RoPE(k_norm(v_base[0..127]))
    }

    // Reference separate K and V
    std::vector<float> q_ref(D), k_ref(D);
    for (uint32_t i = 0; i < D; ++i) {
        q_ref[i] = q_raw[i] * q_norm[i];
        k_ref[i] = (i < R) ? k_rot[i] : (v_base[i] * k_norm[i]);
    }
    double dot_qk_ref = 0.0;
    double dot_ov_ref = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        dot_qk_ref += static_cast<double>(q_ref[i]) * static_cast<double>(k_ref[i]);
        dot_ov_ref += static_cast<double>(o_proj_row[i]) * static_cast<double>(v_base[i]);
    }

    // Compact 640-value K=V row with folded q_norm and permuted o_proj
    std::vector<float> q_norm_folded(D), o_proj_perm(D);
    CompactGlobalKVRow::fold_knorm_into_qnorm(q_norm.data(), k_norm.data(), q_norm_folded.data());
    CompactGlobalKVRow::permute_head_vec_for_v_view(o_proj_row.data(), o_proj_perm.data());

    std::vector<float> compact_row(CompactGlobalKVRow::kCompactStride);
    CompactGlobalKVRow::pack_row(k_rot.data(), v_base.data(), compact_row.data());

    const float* k_cmp = CompactGlobalKVRow::k_view(compact_row.data());
    const float* v_cmp = CompactGlobalKVRow::v_view(compact_row.data());

    double dot_qk_cmp = 0.0;
    double dot_ov_cmp = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        const float q_eff = q_raw[i] * q_norm_folded[i];
        dot_qk_cmp += static_cast<double>(q_eff) * static_cast<double>(k_cmp[i]);
        dot_ov_cmp += static_cast<double>(o_proj_perm[i]) * static_cast<double>(v_cmp[i]);
    }

    assert(std::fabs(dot_qk_ref - dot_qk_cmp) < 1e-4);
    assert(std::fabs(dot_ov_ref - dot_ov_cmp) < 1e-4);
}

static void test_shifter_sq4_and_shi2() {
    assert(!is_shifter_sq4_enabled());  // Default OFF invariant
    assert(bits_per_weight(ShifterFormat::SQ4_G8A2S2) == 4.50f);
    assert(bits_per_weight(ShifterFormat::SHI2_G4A1S1) == 2.50f);

    // Dispatch selection on gfx1101
    assert(select_gfx1101_path(ShifterFormat::SQ4_G8A2S2, 1) == Gfx1101DispatchPath::DECODE_SUDOT4_GEMV);
    assert(select_gfx1101_path(ShifterFormat::SQ4_G8A2S2, 4) == Gfx1101DispatchPath::DECODE_SUDOT4_GEMV);
    assert(select_gfx1101_path(ShifterFormat::SQ4_G8A2S2, 16) == Gfx1101DispatchPath::MIDBATCH_SUDOT4_TILED);
    assert(select_gfx1101_path(ShifterFormat::SQ4_G8A2S2, 128) == Gfx1101DispatchPath::PREFILL_WMMA_IU8_LDS);
    assert(select_gfx1101_path(ShifterFormat::SHI2_G4A1S1, 128) == Gfx1101DispatchPath::PREFILL_WMMA_IU4_LDS);

    // SQ4 pack -> dequant -> INT32 dot parity
    const int8_t w16[16] = {-8, -5, -3, -1, 0, 1, 2, 7, -4, -2, 0, 3, 4, 5, 6, -7};
    const int8_t a16[16] = {1, -2, 3, -4, 5, -6, 7, -8, 2, -1, 4, -3, 6, -5, 8, -7};
    const auto pair = pack_sq4_pair(w16, 1, 1, 2, 2);
    int8_t dq[16];
    dequant_sq4_pair_i8(pair, dq);

    int32_t expected_dot = 0;
    for (int i = 0; i < 16; ++i) {
        expected_dot += static_cast<int32_t>(dq[i]) * static_cast<int32_t>(a16[i]);
    }
    assert(dot_sq4_i32(&pair, a16, 1) == expected_dot);

    // SHI2 pack -> dequant range check [-7, 7]
    const int8_t w2[16] = {-2, -1, 0, 1, 1, 0, -1, -2, -2, 1, -1, 0, 0, 1, -2, -1};
    const uint8_t a4[4] = {0, 1, 1, 0};
    const uint8_t r4[4] = {0, 1, 0, 1};
    const auto quad = pack_shi2_quad(w2, a4, r4);
    int8_t dq2[16];
    dequant_shi2_quad_i4(quad, dq2);
    for (int i = 0; i < 16; ++i) {
        assert(dq2[i] >= -7 && dq2[i] <= 7);
    }

    // FWHT H_512 involution: FWHT(FWHT(x)) == 512 * x
    constexpr uint32_t N = 512;
    std::vector<float> x(N), orig(N);
    for (uint32_t i = 0; i < N; ++i) {
        x[i] = static_cast<float>((static_cast<int>(i % 11) - 5)) * 0.25f;
        orig[i] = x[i];
    }
    fwht_inplace(x.data(), N);
    fwht_inplace(x.data(), N);
    for (uint32_t i = 0; i < N; ++i) {
        assert(std::fabs(x[i] - static_cast<float>(N) * orig[i]) < 1e-3f);
    }
}

int main() {
    test_gemma4_geometry_and_ring();
    test_gemma4_compact_kv_equivalence();
    test_shifter_sq4_and_shi2();
    std::cout << "v11_gemma4_and_shifter_test: ALL PASSED\n";
    return 0;
}
