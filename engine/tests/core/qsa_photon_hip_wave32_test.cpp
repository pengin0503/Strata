// tests/core/qsa_photon_hip_wave32_test.cpp - Unit tests for Wave U6:
// Wave32 (gfx1101, 64 KiB LDS) ROCm HIP-native PHOTON-Hopfield residual kernel contract,
// STRATA_QSA_PHOTON_HIP=1 default-OFF gate (Delta-KLD = 0.0 when off), Wave32 butterfly
// reductions (0xffffffffu mask), 0-way LDS bank conflicts, and <= 32 KiB LDS budget.
#include "strata/kernels/qsa_photon_hip_wave32.hpp"

#include <array>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <vector>

#define STRATA_TEST_CHECK(cond)                                                              \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

bool approx_eq(float a, float b, float eps = 1e-4f) {
    return std::fabs(a - b) <= eps;
}

strata::core::QsaLsePartial compute_exact_subset_partial(
        const float* q, const float* k_seq, const float* v_seq,
        int n_kv_heads, int kv_head, int head_dim,
        const std::vector<int32_t>& cells, float scale) {
    auto out = strata::core::QsaLsePartial::empty(head_dim);
    const size_t hd  = static_cast<size_t>(head_dim);
    const size_t hkv = static_cast<size_t>(n_kv_heads);

    for (int32_t cell : cells) {
        const size_t off = (static_cast<size_t>(cell) * hkv + static_cast<size_t>(kv_head)) * hd;
        float dot = 0.0f;
        for (size_t d = 0; d < hd; ++d) dot += q[d] * k_seq[off + d];
        const float s     = dot * scale;
        const float m_new = std::max(out.m, s);
        const float e_old = (out.m == -FLT_MAX) ? 0.0f : std::exp(out.m - m_new);
        const float e_new = std::exp(s - m_new);
        out.l             = out.l * e_old + e_new;
        for (size_t d = 0; d < hd; ++d) {
            out.acc[d] = out.acc[d] * e_old + e_new * v_seq[off + d];
        }
        out.m = m_new;
    }
    return out;
}

}  // namespace

int main() {
    using namespace strata::kernels::photon_hip;
    using namespace strata::core;

    // 1. Default-OFF opt-in runtime gate (`STRATA_QSA_PHOTON_HIP=1`) & gfx1101 Wave32 target guard
    {
        STRATA_TEST_CHECK(!qsa_photon_hip_env_enabled("0"));
        STRATA_TEST_CHECK(!qsa_photon_hip_env_enabled(""));
        STRATA_TEST_CHECK(!qsa_photon_hip_env_enabled("true"));
        STRATA_TEST_CHECK(!qsa_photon_hip_env_enabled("10"));
        STRATA_TEST_CHECK(qsa_photon_hip_env_enabled("1"));

        STRATA_TEST_CHECK(is_gfx1101_target("gfx1101"));
        STRATA_TEST_CHECK(is_gfx1101_target("gfx1101:sramecc-:xnack-"));
        STRATA_TEST_CHECK(!is_gfx1101_target("gfx1100"));
        STRATA_TEST_CHECK(is_photon_hip_wave32_arch_supported("gfx1101"));
        STRATA_TEST_CHECK(is_photon_hip_wave32_arch_supported("gfx1100"));
        STRATA_TEST_CHECK(is_photon_hip_wave32_arch_supported("gfx1201"));
        STRATA_TEST_CHECK(!is_photon_hip_wave32_arch_supported("gfx90a"));   // CDNA2 Wave64
        STRATA_TEST_CHECK(!is_photon_hip_wave32_arch_supported("gfx942"));   // CDNA3 Wave64
        STRATA_TEST_CHECK(!is_photon_hip_wave32_arch_supported(nullptr));

        // Default OFF on gfx1101
        const auto cfg_off = resolve_qsa_photon_hip_config(false, 1.0f, 512, "0", "gfx1101", 32);
        STRATA_TEST_CHECK(!cfg_off.enabled);
        STRATA_TEST_CHECK(cfg_off.arch_supported);
        STRATA_TEST_CHECK(cfg_off.topk_override == 0);
        const auto core_off = cfg_off.to_core_config();
        STRATA_TEST_CHECK(!core_off.enabled);
        STRATA_TEST_CHECK(!core_off.allow_hip_fallback);

        // Opt-in ON via STRATA_QSA_PHOTON_HIP=1 on RX 7800 XT (gfx1101, Wave32)
        const auto cfg_on = resolve_qsa_photon_hip_config(false, 0.85f, 512, "1", "gfx1101:sramecc-:xnack-", 32);
        STRATA_TEST_CHECK(cfg_on.enabled);
        STRATA_TEST_CHECK(cfg_on.arch_supported);
        STRATA_TEST_CHECK(approx_eq(cfg_on.alpha, 0.85f));
        STRATA_TEST_CHECK(cfg_on.topk_override == 512);
        const auto core_on = cfg_on.to_core_config();
        STRATA_TEST_CHECK(core_on.enabled);
        STRATA_TEST_CHECK(core_on.allow_hip_fallback);
        STRATA_TEST_CHECK(qsa_photon_effective_selection_width(2051, 4, core_on) == 515);

        // Reject Wave64 or non-RDNA3/4 architectures even if env=1
        const auto cfg_wave64 = resolve_qsa_photon_hip_config(true, 1.0f, 512, "1", "gfx1101", 64);
        STRATA_TEST_CHECK(!cfg_wave64.enabled);
        STRATA_TEST_CHECK(!cfg_wave64.arch_supported);

        const auto cfg_cdna = resolve_qsa_photon_hip_config(true, 1.0f, 512, "1", "gfx90a", 32);
        STRATA_TEST_CHECK(!cfg_cdna.enabled);
        STRATA_TEST_CHECK(!cfg_cdna.arch_supported);

        // Invalid alpha/topk fallback
        const auto cfg_san = resolve_qsa_photon_hip_config(true, -5.0f, -1, "0", "gfx1101", 32, 0);
        STRATA_TEST_CHECK(cfg_san.enabled);
        STRATA_TEST_CHECK(approx_eq(cfg_san.alpha, 1.0f));
        STRATA_TEST_CHECK(cfg_san.topk_override == 0);
        STRATA_TEST_CHECK(cfg_san.splits == kPhotonSplits);
    }

    // 2. LDS Budget (<= 32 KiB per workgroup out of 64 KiB on gfx1101 -> >= 2 WG/CU)
    {
        const auto& plan = kDefaultGfx1101LdsPlan;
        STRATA_TEST_CHECK(plan.head_dim_padded == 257u);
        STRATA_TEST_CHECK(plan.wave_scratch_stride == 33u);
        STRATA_TEST_CHECK(plan.sync_atoms_bytes <= kGfx1101LdsBudgetBytes);
        STRATA_TEST_CHECK(plan.atom_chunks_bytes <= kGfx1101LdsBudgetBytes);
        STRATA_TEST_CHECK(plan.merge_bytes <= kGfx1101LdsBudgetBytes);
        STRATA_TEST_CHECK(plan.fits_32k_budget());
        STRATA_TEST_CHECK(plan.min_workgroups_per_cu() >= 2u);

        // Qwen4-27B Dense (head_dim=256, GQA=6, 256K -> 4096 blocks) also fits <= 32 KiB LDS
        const auto plan_dense = compute_photon_hip_lds_plan(256, 6, 4096, 4, 64);
        STRATA_TEST_CHECK(plan_dense.fits_32k_budget());
        STRATA_TEST_CHECK(plan_dense.min_workgroups_per_cu() >= 2u);
    }

    // 3. Zero-way LDS Bank Conflict Verification (RDNA3 32 banks x 4 bytes)
    {
        // Sanity: unpadded stride=256 causes a 31-way bank conflict on columnar access
        std::array<uint32_t, kWave32Size> unpadded_col{};
        for (int lane = 0; lane < kWave32Size; ++lane) {
            unpadded_col[static_cast<size_t>(lane)] = static_cast<uint32_t>(lane * 256);
        }
        STRATA_TEST_CHECK(count_wave32_lds_bank_conflicts(unpadded_col, kWave32FullMask) == 31u);

        // Padded stride=257 achieves 0-way bank conflicts for BOTH contiguous row and columnar accesses
        for (uint32_t chunk = 0; chunk < 8u; ++chunk) {
            std::array<uint32_t, kWave32Size> row_addrs{};
            for (int lane = 0; lane < kWave32Size; ++lane) {
                row_addrs[static_cast<size_t>(lane)] =
                    lds_padded_offset(3u, chunk * 32u + static_cast<uint32_t>(lane), 256u);
            }
            STRATA_TEST_CHECK(count_wave32_lds_bank_conflicts(row_addrs, kWave32FullMask) == 0u);
        }
        for (uint32_t col = 0; col < 256u; col += 17u) {
            std::array<uint32_t, kWave32Size> col_addrs{};
            for (int lane = 0; lane < kWave32Size; ++lane) {
                col_addrs[static_cast<size_t>(lane)] =
                    lds_padded_offset(static_cast<uint32_t>(lane), col, 256u);
            }
            STRATA_TEST_CHECK(count_wave32_lds_bank_conflicts(col_addrs, kWave32FullMask) == 0u);
        }

        // Padded wave scratch (stride=33) achieves 0-way bank conflicts on columnar & row accesses
        std::array<uint32_t, kWave32Size> scratch_col{};
        for (int lane = 0; lane < kWave32Size; ++lane) {
            scratch_col[static_cast<size_t>(lane)] =
                lds_padded_offset(static_cast<uint32_t>(lane), 0u, 32u);
        }
        STRATA_TEST_CHECK(count_wave32_lds_bank_conflicts(scratch_col, kWave32FullMask) == 0u);

        // Uniform broadcast read of `s_covered[blk]` across all 32 lanes -> 0-way bank conflict
        std::array<uint32_t, kWave32Size> bcast_addrs{};
        bcast_addrs.fill(1024u);
        STRATA_TEST_CHECK(count_wave32_lds_bank_conflicts(bcast_addrs, kWave32FullMask) == 0u);
    }

    // 4. Wave32 Butterfly Reductions (`0xffffffffu` mask, 5 XOR stages: 16, 8, 4, 2, 1)
    {
        std::array<float, kWave32Size> vals{};
        std::array<int, kWave32Size>   idxs{};
        double exact_sum = 0.0;
        for (int l = 0; l < kWave32Size; ++l) {
            vals[static_cast<size_t>(l)] = static_cast<float>(l + 1) * 0.5f;
            idxs[static_cast<size_t>(l)] = l;
            exact_sum += static_cast<double>(vals[static_cast<size_t>(l)]);
        }

        const auto sum_lanes = wave32_host_butterfly_sum(vals, kWave32FullMask);
        for (int l = 0; l < kWave32Size; ++l) {
            STRATA_TEST_CHECK(approx_eq(sum_lanes[static_cast<size_t>(l)], static_cast<float>(exact_sum), 1e-5f));
        }

        // Partial mask test (lower 16 lanes active = 0x0000ffffu)
        const auto half_sum = wave32_host_butterfly_sum(vals, 0x0000ffffu);
        STRATA_TEST_CHECK(approx_eq(half_sum[0], 68.0f, 1e-5f));  // 0.5 * (16 * 17 / 2) = 68.0

        // Butterfly max with negative values
        std::array<float, kWave32Size> neg_vals{};
        for (int l = 0; l < kWave32Size; ++l) {
            neg_vals[static_cast<size_t>(l)] = -100.0f + static_cast<float>(l);
        }
        neg_vals[19] = -2.5f;
        const auto max_lanes = wave32_host_butterfly_max(neg_vals, kWave32FullMask);
        for (int l = 0; l < kWave32Size; ++l) {
            STRATA_TEST_CHECK(approx_eq(max_lanes[static_cast<size_t>(l)], -2.5f, 1e-6f));
        }

        // Butterfly argmax with deterministic smallest-index tie-break
        neg_vals[7] = -2.5f;  // Tie between lane 7 and lane 19 -> lane 7 must win
        const auto argmax_lanes = wave32_host_butterfly_argmax(neg_vals, idxs, kWave32FullMask);
        for (int l = 0; l < kWave32Size; ++l) {
            STRATA_TEST_CHECK(approx_eq(argmax_lanes[static_cast<size_t>(l)].val, -2.5f, 1e-6f));
            STRATA_TEST_CHECK(argmax_lanes[static_cast<size_t>(l)].idx == 7);
        }

        // Wave32-striped FP32 dot product at full head_dim=256
        std::vector<float> a(256), b(256);
        double ref_dot = 0.0;
        for (int d = 0; d < 256; ++d) {
            a[static_cast<size_t>(d)] = std::sin(static_cast<float>(d) * 0.13f);
            b[static_cast<size_t>(d)] = std::cos(static_cast<float>(d) * 0.07f);
            ref_dot += static_cast<double>(a[static_cast<size_t>(d)]) * static_cast<double>(b[static_cast<size_t>(d)]);
        }
        const float w32_dot = wave32_host_dot_f32(a.data(), b.data(), 256);
        STRATA_TEST_CHECK(approx_eq(w32_dot, static_cast<float>(ref_dot), 1e-4f));

        // Edge cases: active_mask == 0, 0-length dot, non-power-of-2 dot (dim = 37)
        const auto zero_mask_sum = wave32_host_butterfly_sum(vals, 0u);
        STRATA_TEST_CHECK(zero_mask_sum[0] == 0.0f);
        STRATA_TEST_CHECK(wave32_host_dot_f32(a.data(), b.data(), 0) == 0.0f);
        double ref_dot_37 = 0.0;
        for (int d = 0; d < 37; ++d) {
            ref_dot_37 += static_cast<double>(a[static_cast<size_t>(d)]) * static_cast<double>(b[static_cast<size_t>(d)]);
        }
        STRATA_TEST_CHECK(approx_eq(wave32_host_dot_f32(a.data(), b.data(), 37), static_cast<float>(ref_dot_37), 1e-4f));
    }

    // 5. Portable FP16 <-> FP32 Round-Trip Sanity
    {
        const float samples[] = {0.0f, -0.0f, 1.0f, -2.5f, 10.0f, 0.0009765625f, 65504.0f};
        for (float v : samples) {
            const float rt = f16_bits_to_f32(f32_to_f16_bits(v));
            STRATA_TEST_CHECK(approx_eq(rt, v, 1e-3f));
        }
        STRATA_TEST_CHECK(std::isinf(f16_bits_to_f32(f32_to_f16_bits(1e9f))));
        STRATA_TEST_CHECK(std::isnan(f16_bits_to_f32(f32_to_f16_bits(std::numeric_limits<float>::quiet_NaN()))));
    }

    // 6. End-to-End Wave32 HIP PHOTON-Hopfield Residual Contract & Parity with Core Reference
    //    Tested at full Qwen4-35B-A3B `head_dim = 256`, `n_kv_heads = 2`, 12 blocks (768 tokens).
    {
        constexpr int n_kv_heads = 2;
        constexpr int hd         = kPhotonHeadDim;  // 256
        constexpr int n_blks     = 12;
        constexpr int n_kv       = n_blks * kPhotonBlockTokens;  // 768 tokens
        const float   scale      = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<float> k_seq(static_cast<size_t>(n_kv * n_kv_heads * hd), 0.0f);
        std::vector<float> v_seq(static_cast<size_t>(n_kv * n_kv_heads * hd), 0.0f);

        for (int pos = 0; pos < n_kv; ++pos) {
            const int blk = pos / kPhotonBlockTokens;
            const size_t off = (static_cast<size_t>(pos) * n_kv_heads + 0) * hd;
            if (blk == 0) {
                // Buried needle block (unselected by QSA): strong key along dim 0..3, value = 10.0 on dim 0
                for (int d = 0; d < 4; ++d) k_seq[off + static_cast<size_t>(d)] = 6.0f;
                v_seq[off + 0] = 10.0f;
            } else if (blk == 5) {
                // Bimodal block to exercise 2-means Hopfield split
                const bool upper = (pos % kPhotonBlockTokens) >= 24;
                k_seq[off + 10] = upper ? 2.0f : -2.0f;
                v_seq[off + 10] = upper ? 4.0f : -4.0f;
            } else if (blk == 11) {
                // Selected local block by QSA
                k_seq[off + 4] = 1.0f;
                v_seq[off + 4] = 1.5f;
            } else {
                // Mild background blocks
                k_seq[off + static_cast<size_t>(blk % 32) + 32] = 0.25f;
                v_seq[off + static_cast<size_t>(blk % 32) + 32] = 0.5f;
            }
        }

        // Build both Wave32 HIP reference (FP32 atoms + FP16 atoms) and Core reference
        QsaPhotonHipWave32Reference hip_ref_f32(n_kv_heads, hd, 64, /*fp16_atoms=*/false);
        QsaPhotonHipWave32Reference hip_ref_f16(n_kv_heads, hd, 64, /*fp16_atoms=*/true);
        QsaPhotonResidualBank       core_ref(n_kv_heads, hd, 64);

        STRATA_TEST_CHECK(hip_ref_f32.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == n_blks);
        STRATA_TEST_CHECK(hip_ref_f32.built_blocks() == n_blks);
        STRATA_TEST_CHECK(hip_ref_f32.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == 0);  // lazy no-op

        STRATA_TEST_CHECK(hip_ref_f16.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == n_blks);
        STRATA_TEST_CHECK(core_ref.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == n_blks);

        // Query strongly aligns with buried Block 0 (`dot = 4 * 36 = 144`, `dot * scale = 9.0`)
        std::vector<float> q(hd, 0.0f);
        for (int d = 0; d < 4; ++d) q[static_cast<size_t>(d)] = 6.0f;
        q[4]  = 1.0f;
        q[10] = 0.5f;

        // QSA selects only Block 11 (cells 704..767), dropping Blocks 0..10
        std::vector<int32_t> selected_ids;
        for (int c = 11 * kPhotonBlockTokens; c < n_kv; ++c) selected_ids.push_back(c);

        const auto qsa_chunk = compute_exact_subset_partial(
            q.data(), k_seq.data(), v_seq.data(), n_kv_heads, 0, hd, selected_ids, scale);
        const std::vector<QsaLsePartial> qsa_chunks = {qsa_chunk};

        const auto out_stock = merge_qsa_and_photon_lse(qsa_chunks, QsaLsePartial::empty(hd), hd);

        // (a) Default OFF (`STRATA_QSA_PHOTON_HIP=0`) -> Delta-KLD = 0.0 (bit-for-bit identical)
        const auto cfg_off = resolve_qsa_photon_hip_config(false, 1.0f, 0, "0", "gfx1101", 32);
        const auto splits_off = hip_ref_f32.accumulate_residual_splits(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_off);
        for (const auto& sp : splits_off) STRATA_TEST_CHECK(sp.is_empty());
        const auto out_off = QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(
            qsa_chunks, splits_off, hd);
        for (int d = 0; d < hd; ++d) {
            STRATA_TEST_CHECK(out_off[static_cast<size_t>(d)] == out_stock[static_cast<size_t>(d)]);
        }
        STRATA_TEST_CHECK(compute_logits_kld(out_stock, out_off) == 0.0);
        STRATA_TEST_CHECK(approx_eq(out_stock[0], 0.0f));  // stock QSA missed buried Block 0

        // (b) Enabled ON (`STRATA_QSA_PHOTON_HIP=1`, gfx1101 Wave32, 32 splits)
        const auto cfg_on = resolve_qsa_photon_hip_config(false, 1.0f, 0, "1", "gfx1101", 32, kPhotonSplits);
        STRATA_TEST_CHECK(cfg_on.enabled);

        const auto splits_f32 = hip_ref_f32.accumulate_residual_splits(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on);
        const auto out_hip_f32 = QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(
            qsa_chunks, splits_f32, hd);

        const auto splits_f16 = hip_ref_f16.accumulate_residual_splits(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on);
        const auto out_hip_f16 = QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(
            qsa_chunks, splits_f16, hd);

        // Compare against core PR #8511 reference
        const auto core_res = core_ref.accumulate_residual(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on.to_core_config());
        const auto out_core = merge_qsa_and_photon_lse(qsa_chunks, core_res, hd);

        // Buried Block 0 recovered (dim 0 near 10.0)
        STRATA_TEST_CHECK(out_hip_f32[0] > 9.5f && out_hip_f32[0] <= 10.0f);
        STRATA_TEST_CHECK(out_hip_f16[0] > 9.5f && out_hip_f16[0] <= 10.0f);

        // Exact numerical parity between Wave32 32-split HIP reference and core single-pass reference
        for (int d = 0; d < hd; ++d) {
            STRATA_TEST_CHECK(approx_eq(out_hip_f32[static_cast<size_t>(d)], out_core[static_cast<size_t>(d)], 1e-4f));
            STRATA_TEST_CHECK(approx_eq(out_hip_f16[static_cast<size_t>(d)], out_core[static_cast<size_t>(d)], 5e-3f));
        }

        // (c) Full coverage -> zero double-counting -> Delta-KLD = 0.0
        std::vector<int32_t> all_ids(n_kv);
        std::iota(all_ids.begin(), all_ids.end(), 0);
        const auto splits_full = hip_ref_f32.accumulate_residual_splits(
            q.data(), 0, n_kv, all_ids.data(), static_cast<int>(all_ids.size()), scale, cfg_on);
        for (const auto& sp : splits_full) STRATA_TEST_CHECK(sp.is_empty());
        const auto out_full_cov = QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(
            qsa_chunks, splits_full, hd);
        STRATA_TEST_CHECK(compute_logits_kld(out_stock, out_full_cov) == 0.0);

        // Partial coverage (32/64 tokens in Block 0 covered) reduces Block 0 residual weight by 0.5x
        std::vector<int32_t> half_ids = selected_ids;
        for (int c = 0; c < 32; ++c) half_ids.push_back(c);
        const auto splits_half = hip_ref_f32.accumulate_residual_splits(
            q.data(), 0, n_kv, half_ids.data(), static_cast<int>(half_ids.size()), scale, cfg_on);
        // Block 0 lives in split 0 (`blk % 32 == 0`)
        STRATA_TEST_CHECK(!splits_f32[0].is_empty());
        STRATA_TEST_CHECK(!splits_half[0].is_empty());
        const double mass_full_blk0 =
            static_cast<double>(splits_f32[0].l) * std::exp(0.0);
        const double mass_half_blk0 =
            static_cast<double>(splits_half[0].l) * std::exp(static_cast<double>(splits_half[0].m - splits_f32[0].m));
        STRATA_TEST_CHECK(mass_half_blk0 > 0.45 * mass_full_blk0 && mass_half_blk0 < 0.55 * mass_full_blk0);

        // (d) Invalidation clears built blocks and yields empty splits
        hip_ref_f32.invalidate();
        STRATA_TEST_CHECK(hip_ref_f32.built_blocks() == 0);
        const auto splits_inv = hip_ref_f32.accumulate_residual_splits(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on);
        for (const auto& sp : splits_inv) STRATA_TEST_CHECK(sp.is_empty());

        // (e) 0-length and partial-block (<64 tokens) sync_blocks edge cases
        STRATA_TEST_CHECK(hip_ref_f32.sync_blocks(k_seq.data(), v_seq.data(), 0) == 0);
        STRATA_TEST_CHECK(hip_ref_f32.built_blocks() == 0);
        STRATA_TEST_CHECK(hip_ref_f32.sync_blocks(k_seq.data(), v_seq.data(), 31) == 0);
        STRATA_TEST_CHECK(hip_ref_f32.built_blocks() == 0);
    }

    std::printf(
        "qsa_photon_hip_wave32_test: ok (sync_lds=%uB, chunks_lds=%uB, merge_lds=%uB, wg_per_cu>=%u)\n",
        kDefaultGfx1101LdsPlan.sync_atoms_bytes,
        kDefaultGfx1101LdsPlan.atom_chunks_bytes,
        kDefaultGfx1101LdsPlan.merge_bytes,
        kDefaultGfx1101LdsPlan.min_workgroups_per_cu());
    return 0;
}
