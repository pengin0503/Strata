// tests/core/qsa_photon_residual_test.cpp - Unit tests for STRATA_QSA_PHOTON=1 runtime gate,
// RX 7800 XT 256K VRAM budget estimator, and PHOTON-Hopfield Zero-Drop QSA residual contract.
#include "strata/core/qsa_photon_residual.hpp"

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

// Compute exact dense attention partial over a subset of cells [indices] for verification.
strata::core::QsaLsePartial compute_exact_subset_partial(
        const float* q, const float* k_seq, const float* v_seq,
        int n_kv_heads, int kv_head, int head_dim,
        const std::vector<int32_t>& cells, float scale) {
    auto out = strata::core::QsaLsePartial::empty(head_dim);
    const size_t hd = static_cast<size_t>(head_dim);
    const size_t hkv = static_cast<size_t>(n_kv_heads);

    for (int32_t cell : cells) {
        const size_t off = (static_cast<size_t>(cell) * hkv + static_cast<size_t>(kv_head)) * hd;
        float dot = 0.0f;
        for (size_t d = 0; d < hd; ++d) dot += q[d] * k_seq[off + d];
        const float s = dot * scale;
        const float m_new = std::max(out.m, s);
        const float e_old = (out.m == -FLT_MAX) ? 0.0f : std::exp(out.m - m_new);
        const float e_new = std::exp(s - m_new);
        out.l = out.l * e_old + e_new;
        for (size_t d = 0; d < hd; ++d) {
            out.acc[d] = out.acc[d] * e_old + e_new * v_seq[off + d];
        }
        out.m = m_new;
    }
    return out;
}

}  // namespace

int main() {
    using namespace strata::core;

    // 1. Default-OFF opt-in runtime gate & HIP safety
    STRATA_TEST_CHECK(!qsa_photon_env_enabled("0"));
    STRATA_TEST_CHECK(!qsa_photon_env_enabled(""));
    STRATA_TEST_CHECK(!qsa_photon_env_enabled("true"));
    STRATA_TEST_CHECK(!qsa_photon_env_enabled("10"));
    STRATA_TEST_CHECK(qsa_photon_env_enabled("1"));

    // Default config is strictly OFF
    {
        const auto cfg_off = qsa_photon_resolve_config(false, 1.0f, 0, "0", /*is_hip=*/false);
        STRATA_TEST_CHECK(!cfg_off.enabled);
        STRATA_TEST_CHECK(cfg_off.topk_override == 0);
        STRATA_TEST_CHECK(approx_eq(cfg_off.alpha, 1.0f));
        STRATA_TEST_CHECK(qsa_photon_effective_selection_width(2051, 4, cfg_off) == 2051);
    }

    // Opt-in via STRATA_QSA_PHOTON=1 on non-HIP backend
    {
        const auto cfg_on = qsa_photon_resolve_config(false, 0.75f, 512, "1", /*is_hip=*/false);
        STRATA_TEST_CHECK(cfg_on.enabled);
        STRATA_TEST_CHECK(approx_eq(cfg_on.alpha, 0.75f));
        STRATA_TEST_CHECK(cfg_on.topk_override == 512);
        // w_ov = 512 + 4 - 1 = 515 < 2051
        STRATA_TEST_CHECK(qsa_photon_effective_selection_width(2051, 4, cfg_on) == 515);
        // Never widens beyond stock_width
        STRATA_TEST_CHECK(qsa_photon_effective_selection_width(256, 4, cfg_on) == 256);
    }

    // HIP-safe: __HIPCC__ disables CUDA-only PHOTON path unless explicitly opted in
    {
        const auto cfg_hip = qsa_photon_resolve_config(true, 1.0f, 512, "1", /*is_hip=*/true, false);
        STRATA_TEST_CHECK(!cfg_hip.enabled);
        STRATA_TEST_CHECK(cfg_hip.topk_override == 0);
        STRATA_TEST_CHECK(qsa_photon_effective_selection_width(2051, 4, cfg_hip) == 2051);

        // Explicit HIP fallback opt-in
        const auto cfg_hip_opt = qsa_photon_resolve_config(true, 1.0f, 512, "0", /*is_hip=*/true, true);
        STRATA_TEST_CHECK(cfg_hip_opt.enabled);
        STRATA_TEST_CHECK(cfg_hip_opt.topk_override == 512);
    }

    // Invalid alpha falls back to 1.0
    {
        const auto cfg_bad_alpha = qsa_photon_resolve_config(true, -2.0f, -10, "0", false);
        STRATA_TEST_CHECK(cfg_bad_alpha.enabled);
        STRATA_TEST_CHECK(approx_eq(cfg_bad_alpha.alpha, 1.0f));
        STRATA_TEST_CHECK(cfg_bad_alpha.topk_override == 0);
    }

    // 2. Exact VRAM budget estimator for RX 7800 XT 256K (q4_lite: 10 QSA layers, 2 KV heads, HD=256, G=8)
    {
        const auto spec_res = rx7800xt_256k_q4_lite_vram_spec(/*include_pure_buffers=*/false);
        const auto est_off = estimate_qsa_photon_vram(spec_res, /*enabled=*/false);
        STRATA_TEST_CHECK(est_off.total_bytes == 0);
        STRATA_TEST_CHECK(est_off.total_mib == 0.0);
        STRATA_TEST_CHECK(qsa_photon_fits_vram(est_off, 0, 0));

        const auto est_res = estimate_qsa_photon_vram(spec_res, /*enabled=*/true);
        STRATA_TEST_CHECK(est_res.max_blocks == 4096);
        STRATA_TEST_CHECK(est_res.ak_bytes == 8ULL * 1024ULL * 1024ULL);        // 8 MiB
        STRATA_TEST_CHECK(est_res.av_bytes == 8ULL * 1024ULL * 1024ULL);        // 8 MiB
        STRATA_TEST_CHECK(est_res.alw_bytes == 64ULL * 1024ULL);                // 64 KiB
        STRATA_TEST_CHECK(est_res.atom_acc_bytes == 8ULL * 1024ULL * 1024ULL);  // 8 MiB
        STRATA_TEST_CHECK(est_res.atom_m_bytes == 32ULL * 1024ULL);             // 32 KiB
        STRATA_TEST_CHECK(est_res.atom_l_bytes == 32ULL * 1024ULL);             // 32 KiB
        STRATA_TEST_CHECK(est_res.pure_routing_bytes == 0);
        // 10 * (24 MiB + 128 KiB + 4 B) = 241.25 MiB (+40 B)
        STRATA_TEST_CHECK(est_res.total_mib > 241.0 && est_res.total_mib < 241.5);

        const auto spec_full = rx7800xt_256k_q4_lite_vram_spec(/*include_pure_buffers=*/true);
        const auto est_full = estimate_qsa_photon_vram(spec_full, /*enabled=*/true);
        STRATA_TEST_CHECK(est_full.pure_routing_bytes == 512ULL * 1024ULL);  // 256 KiB blk_scores + 256 KiB top_blks
        // 10 * (24 MiB + 640 KiB + 4 B) = 246.25 MiB (+40 B)
        STRATA_TEST_CHECK(est_full.total_mib > 246.0 && est_full.total_mib < 246.5);

        // Fits comfortably within 16 GiB RX 7800 XT when >= 512 MiB free headroom above reserve
        STRATA_TEST_CHECK(qsa_photon_fits_vram(est_full, 1024ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL));
        STRATA_TEST_CHECK(!qsa_photon_fits_vram(est_full, 700ULL * 1024ULL * 1024ULL, 512ULL * 1024ULL * 1024ULL));
    }

    // 3. Hopfield 2-means atom builder: two well-separated clusters inside a 64-token block
    {
        constexpr int hd = 8;
        std::vector<float> k_blk(kQsaPhotonBlockTokens * hd, 0.0f);
        std::vector<float> v_blk(kQsaPhotonBlockTokens * hd, 0.0f);
        for (int i = 0; i < 40; ++i) {
            k_blk[static_cast<size_t>(i) * hd + 0] = 2.0f;
            v_blk[static_cast<size_t>(i) * hd + 1] = 5.0f;
        }
        for (int i = 40; i < kQsaPhotonBlockTokens; ++i) {
            k_blk[static_cast<size_t>(i) * hd + 0] = -3.0f;
            v_blk[static_cast<size_t>(i) * hd + 2] = 9.0f;
        }
        const auto atoms = build_hopfield_block_atoms(k_blk.data(), v_blk.data(), kQsaPhotonBlockTokens, hd);
        STRATA_TEST_CHECK(atoms.valid_tokens == 64);
        STRATA_TEST_CHECK(atoms.atoms[0].count + atoms.atoms[1].count == 64);
        // One cluster has 40 tokens (k[0]=2, v[1]=5), the other has 24 tokens (k[0]=-3, v[2]=9)
        const int idx40 = (atoms.atoms[0].count == 40) ? 0 : 1;
        const int idx24 = 1 - idx40;
        STRATA_TEST_CHECK(atoms.atoms[idx40].count == 40);
        STRATA_TEST_CHECK(atoms.atoms[idx24].count == 24);
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx40].k[0], 2.0f));
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx40].v[1], 5.0f));
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx40].log_weight, std::log(40.0f)));
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx24].k[0], -3.0f));
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx24].v[2], 9.0f));
        STRATA_TEST_CHECK(approx_eq(atoms.atoms[idx24].log_weight, std::log(24.0f)));
    }

    // 4. Residual accumulator contract:
    //    (a) Delta-KLD = 0.0 (bit-for-bit identical) when disabled
    //    (b) Exact recovery of buried unselected block when enabled
    //    (c) Exact per-cell coverage subtraction (`rem = 64 - covered`)
    //    (d) Lazy sync & invalidation on prefill/reset
    {
        constexpr int n_kv_heads = 2;
        constexpr int hd = 8;
        constexpr int n_blks = 3;
        constexpr int n_kv = n_blks * kQsaPhotonBlockTokens;  // 192 tokens
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

        std::vector<float> k_seq(static_cast<size_t>(n_kv * n_kv_heads * hd), 0.0f);
        std::vector<float> v_seq(static_cast<size_t>(n_kv * n_kv_heads * hd), 0.0f);

        // Block 0 (unselected "buried needle"): strong key match along dim 0, value = 10.0 on dim 0
        // Block 1 (half-covered): moderate key along dim 1, value = 3.0 on dim 1
        // Block 2 (fully selected by QSA): weak key along dim 2, value = 1.0 on dim 2
        for (int pos = 0; pos < n_kv; ++pos) {
            const int blk = pos / kQsaPhotonBlockTokens;
            const size_t off = (static_cast<size_t>(pos) * n_kv_heads + 0) * hd;
            if (blk == 0) {
                k_seq[off + 0] = 4.0f;
                v_seq[off + 0] = 10.0f;
            } else if (blk == 1) {
                k_seq[off + 1] = 1.0f;
                v_seq[off + 1] = 3.0f;
            } else {
                k_seq[off + 2] = 0.5f;
                v_seq[off + 2] = 1.0f;
            }
        }

        QsaPhotonResidualBank bank(n_kv_heads, hd, 64);
        STRATA_TEST_CHECK(bank.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == 3);
        STRATA_TEST_CHECK(bank.built_blocks() == 3);
        // Lazy no-op on subsequent step within same block
        STRATA_TEST_CHECK(bank.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == 0);

        // Query strongly aligns with buried Block 0
        std::vector<float> q(hd, 0.0f);
        q[0] = 4.0f;
        q[2] = 0.5f;

        // QSA selects only Block 2 (cells 128..191), hard-dropping Block 0 and Block 1
        std::vector<int32_t> selected_ids;
        for (int c = 128; c < 192; ++c) selected_ids.push_back(c);

        const auto qsa_chunk = compute_exact_subset_partial(
            q.data(), k_seq.data(), v_seq.data(), n_kv_heads, 0, hd, selected_ids, scale);
        const std::vector<QsaLsePartial> qsa_chunks = {qsa_chunk};

        // (a) Disabled gate -> empty residual -> bit-for-bit identical to stock QSA (Delta-KLD = 0.0)
        const auto cfg_off = qsa_photon_resolve_config(false, 1.0f, 0, "0", false);
        const auto res_off = bank.accumulate_residual(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_off);
        STRATA_TEST_CHECK(res_off.is_empty());
        const auto out_stock = merge_qsa_and_photon_lse(qsa_chunks, QsaLsePartial::empty(hd), hd);
        const auto out_off = merge_qsa_and_photon_lse(qsa_chunks, res_off, hd);
        for (int d = 0; d < hd; ++d) {
            STRATA_TEST_CHECK(out_off[static_cast<size_t>(d)] == out_stock[static_cast<size_t>(d)]);
        }
        // Stock QSA completely misses Block 0's value (dim 0 == 0.0)
        STRATA_TEST_CHECK(approx_eq(out_stock[0], 0.0f));
        STRATA_TEST_CHECK(approx_eq(out_stock[2], 1.0f));

        // (b) Enabled gate -> Hopfield residual recovers Block 0's buried value (dim 0 near 10.0)
        const auto cfg_on = qsa_photon_resolve_config(true, 1.0f, 0, "0", false);
        const auto res_on = bank.accumulate_residual(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on);
        STRATA_TEST_CHECK(!res_on.is_empty());
        const auto out_on = merge_qsa_and_photon_lse(qsa_chunks, res_on, hd);
        // Exact analytical check: Block 0 score = 16/sqrt(8) + ln(64) ~= 9.816 vs Block 2 score = 0.25/sqrt(8) + ln(64) ~= 4.247
        STRATA_TEST_CHECK(out_on[0] > 9.5f && out_on[0] <= 10.0f);

        // (c) Full coverage check: if all 192 cells are selected, residual is empty (zero double-counting!)
        std::vector<int32_t> all_ids(n_kv);
        std::iota(all_ids.begin(), all_ids.end(), 0);
        const auto res_full_cov = bank.accumulate_residual(
            q.data(), 0, n_kv, all_ids.data(), static_cast<int>(all_ids.size()), scale, cfg_on);
        STRATA_TEST_CHECK(res_full_cov.is_empty());

        // Partial coverage check: covering 32 of 64 tokens in Block 0 halves its residual mass (rem/64 = 0.5)
        std::vector<int32_t> half_ids = selected_ids;
        for (int c = 0; c < 32; ++c) half_ids.push_back(c);
        const auto res_half = bank.accumulate_residual(
            q.data(), 0, n_kv, half_ids.data(), static_cast<int>(half_ids.size()), scale, cfg_on);
        STRATA_TEST_CHECK(!res_half.is_empty());
        // With Block 0 halved, log-weight drops by ln(2), so total residual weight l*exp(m) is strictly smaller
        const double mass_unselected = static_cast<double>(res_on.l) * std::exp(static_cast<double>(res_on.m - res_on.m));
        const double mass_half = static_cast<double>(res_half.l) * std::exp(static_cast<double>(res_half.m - res_on.m));
        STRATA_TEST_CHECK(mass_half < mass_unselected);
        STRATA_TEST_CHECK(mass_half > 0.45 * mass_unselected && mass_half < 0.55 * mass_unselected);

        // (d) Invalidation on prefill/reset clears built blocks
        bank.invalidate();
        STRATA_TEST_CHECK(bank.built_blocks() == 0);
        const auto res_inv = bank.accumulate_residual(
            q.data(), 0, n_kv, selected_ids.data(), static_cast<int>(selected_ids.size()), scale, cfg_on);
        STRATA_TEST_CHECK(res_inv.is_empty());

        // (e) Edge cases: 0-length & partial-block sync_blocks, and empty selection (nullptr, 0)
        STRATA_TEST_CHECK(bank.sync_blocks(k_seq.data(), v_seq.data(), 0) == 0);
        STRATA_TEST_CHECK(bank.built_blocks() == 0);
        STRATA_TEST_CHECK(bank.sync_blocks(k_seq.data(), v_seq.data(), 31) == 0);
        STRATA_TEST_CHECK(bank.built_blocks() == 0);
        STRATA_TEST_CHECK(bank.sync_blocks(k_seq.data(), v_seq.data(), n_kv) == 3);
        const auto res_none_sel = bank.accumulate_residual(q.data(), 0, n_kv, nullptr, 0, scale, cfg_on);
        STRATA_TEST_CHECK(!res_none_sel.is_empty());
    }

    std::printf("qsa_photon_residual_test: ok\n");
    return 0;
}
