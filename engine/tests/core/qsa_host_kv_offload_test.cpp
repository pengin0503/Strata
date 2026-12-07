// tests/core/qsa_host_kv_offload_test.cpp - Unit tests for STRATA_QSA_HOST_KV_OFFLOAD=1
// runtime gate, 3.19 MiB shared double-buffered VRAM scratch estimator (2 x 513 blocks),
// ascending cell-ID to compact local-slot deduplicator/remapper (`compact_selected_blocks`),
// PCIe 4.0 x16 DMA estimator (0.67 ms/tok K8V4 at 25 GB/s), and 512K/1M 32 GB RAM 0-SSD verifier.
#include "strata/core/qsa_host_kv_offload.hpp"

#include <cstdlib>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#define STRATA_TEST_CHECK(cond)                                                              \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

namespace {

bool approx_eq(double a, double b, double eps = 1e-3) {
    return std::fabs(a - b) <= eps;
}

}  // namespace

int main() {
    using namespace strata::core;

    // 1. Default-OFF opt-in gate (STRATA_QSA_HOST_KV_OFFLOAD=1) & Delta-KLD = 0.0 contract
    {
        STRATA_TEST_CHECK(!qsa_host_kv_offload_env_enabled("0"));
        STRATA_TEST_CHECK(!qsa_host_kv_offload_env_enabled(""));
        STRATA_TEST_CHECK(!qsa_host_kv_offload_env_enabled("true"));
        STRATA_TEST_CHECK(!qsa_host_kv_offload_env_enabled("10"));
        STRATA_TEST_CHECK(qsa_host_kv_offload_env_enabled("1"));

        const auto cfg_off = qsa_host_kv_offload_resolve_config(false, "0");
        STRATA_TEST_CHECK(!cfg_off.enabled);
        STRATA_TEST_CHECK(cfg_off.double_buffered);
        STRATA_TEST_CHECK(cfg_off.max_blocks_per_layer == 513);
        STRATA_TEST_CHECK(approx_eq(cfg_off.pcie_bandwidth_gbps, 25.0, 1e-6));
        STRATA_TEST_CHECK(!cfg_off.pin_host_kv);
        STRATA_TEST_CHECK(qsa_host_kv_offload_expected_delta_kld(cfg_off) == 0.0);

        const auto cfg_on = qsa_host_kv_offload_resolve_config(false, "1");
        STRATA_TEST_CHECK(cfg_on.enabled);
        STRATA_TEST_CHECK(qsa_host_kv_offload_expected_delta_kld(cfg_on) == 0.0);

        // Invalid bandwidth / block count safely fall back to defaults
        const auto cfg_fallback = qsa_host_kv_offload_resolve_config(true, "0", true, -5, -10.0, false);
        STRATA_TEST_CHECK(cfg_fallback.enabled);
        STRATA_TEST_CHECK(cfg_fallback.max_blocks_per_layer == 513);
        STRATA_TEST_CHECK(approx_eq(cfg_fallback.pcie_bandwidth_gbps, 25.0, 1e-6));
    }

    // 2. 3.19 MiB shared double-buffered VRAM scratch estimator (2 x 513 blocks, K8V4)
    {
        QsaHostKvScratchSpec spec;  // Defaults: q4_lite (10 QSA, 2H, HD=256, idx_block=4, top_k=2048, tail=1, 2 bufs, K8V4)

        // Disabled -> strictly 0 bytes
        const auto est_off = estimate_qsa_host_kv_vram_scratch(spec, /*enabled=*/false);
        STRATA_TEST_CHECK(est_off.total_bytes == 0ULL);
        STRATA_TEST_CHECK(est_off.total_mib == 0.0);

        // Enabled -> 2 * 513 * 4 * 816 = 3,348,864 B = 3.1937255859375 MiB (~3.19 MiB)
        const auto est_on = estimate_qsa_host_kv_vram_scratch(spec, /*enabled=*/true);
        STRATA_TEST_CHECK(est_on.shared_across_layers);
        STRATA_TEST_CHECK(est_on.max_blocks_per_buffer == 513ULL);
        STRATA_TEST_CHECK(est_on.num_buffers == 2ULL);
        STRATA_TEST_CHECK(est_on.total_blocks == 1026ULL);
        STRATA_TEST_CHECK(est_on.bytes_per_cell == 816ULL);
        STRATA_TEST_CHECK(est_on.bytes_per_block == 3264ULL);
        STRATA_TEST_CHECK(est_on.per_buffer_bytes == 1674432ULL);
        STRATA_TEST_CHECK(est_on.total_bytes == 3348864ULL);
        STRATA_TEST_CHECK(approx_eq(est_on.total_mib, 3.1937255859375, 1e-6));
        STRATA_TEST_CHECK(est_on.total_mib > 3.19 && est_on.total_mib < 3.20);

        // Verify bytes-per-cell across other formats at q4_lite (2H, HD=256)
        STRATA_TEST_CHECK(qsa_host_kv_bytes_per_cell(QsaHostKvFormat::Int8) == 1056ULL);
        STRATA_TEST_CHECK(qsa_host_kv_bytes_per_cell(QsaHostKvFormat::OctaveK3V4) == 496ULL);
        STRATA_TEST_CHECK(qsa_host_kv_bytes_per_cell(QsaHostKvFormat::Fp16) == 2048ULL);
        // 4H geometry (Qwen4-27B Dense) doubles K8V4 cell size to 1632 B
        STRATA_TEST_CHECK(qsa_host_kv_bytes_per_cell(QsaHostKvFormat::K8V4, 4, 256) == 1632ULL);
    }

    // 3. Ascending cell-ID -> compact local-slot deduplicator/remapper (`compact_selected_blocks`)
    {
        // (a) Ascending fast path with same-block sharing, duplicates, contiguous runs, and sentinels
        // Blocks referenced: 0 (cells 0,1,3), 1 (cell 4,4), 5 (cells 20,22), 6 (cell 27), 100 (cell 401)
        const std::vector<int32_t> cells = {-1, 0, 1, 3, 4, 4, 20, 22, 27, -1, 401};
        const auto res = compact_selected_blocks(cells, /*idx_block=*/4, /*max_blocks=*/513);

        STRATA_TEST_CHECK(res.input_was_ascending);
        STRATA_TEST_CHECK(!res.overflowed);
        STRATA_TEST_CHECK(res.invalid_cell_count == 2);
        STRATA_TEST_CHECK(res.valid_cell_count == 9);
        STRATA_TEST_CHECK(res.dropped_overflow_cells == 0);
        STRATA_TEST_CHECK(res.total_unique_blocks_seen == 5);

        const std::vector<int32_t> expected_blocks = {0, 1, 5, 6, 100};
        STRATA_TEST_CHECK(res.unique_block_ids == expected_blocks);

        // Verify exact bit-for-bit cell identity round-trip invariant
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i] < 0) {
                STRATA_TEST_CHECK(res.remapped_cells[i] == -1);
            } else {
                const int32_t local_cell = res.remapped_cells[i];
                STRATA_TEST_CHECK(local_cell >= 0);
                const int32_t slot = local_cell / 4;
                const int32_t off = local_cell % 4;
                STRATA_TEST_CHECK(res.unique_block_ids[static_cast<size_t>(slot)] * 4 + off == cells[i]);
            }
        }

        // Verify coalesced DMA runs: [0,1] (len 2), [5,6] (len 2), [100] (len 1)
        STRATA_TEST_CHECK(res.dma_runs.size() == 3);
        STRATA_TEST_CHECK(res.dma_runs[0].host_block_start == 0 && res.dma_runs[0].local_slot_start == 0 && res.dma_runs[0].block_count == 2);
        STRATA_TEST_CHECK(res.dma_runs[1].host_block_start == 5 && res.dma_runs[1].local_slot_start == 2 && res.dma_runs[1].block_count == 2);
        STRATA_TEST_CHECK(res.dma_runs[2].host_block_start == 100 && res.dma_runs[2].local_slot_start == 4 && res.dma_runs[2].block_count == 1);

        // Simulate byte-exact host-to-scratch gather and verify zero-error readout (Delta-KLD = 0.0)
        std::vector<int32_t> host_kv(408);
        for (int32_t c = 0; c < 408; ++c) host_kv[static_cast<size_t>(c)] = c * 17 + 3;
        std::vector<int32_t> vram_scratch(res.unique_block_ids.size() * 4, -999);
        for (const auto& run : res.dma_runs) {
            for (int32_t b = 0; b < run.block_count; ++b) {
                const size_t src = static_cast<size_t>((run.host_block_start + b) * 4);
                const size_t dst = static_cast<size_t>((run.local_slot_start + b) * 4);
                for (size_t t = 0; t < 4; ++t) vram_scratch[dst + t] = host_kv[src + t];
            }
        }
        for (size_t i = 0; i < cells.size(); ++i) {
            if (cells[i] >= 0) {
                STRATA_TEST_CHECK(vram_scratch[static_cast<size_t>(res.remapped_cells[i])] == host_kv[static_cast<size_t>(cells[i])]);
            }
        }
    }

    {
        // (b) Unsorted input still yields strictly ascending unique_block_ids & exact remapping
        const std::vector<int32_t> unsorted = {401, 27, 4, 20, 0, 22, 4};
        const auto res = compact_selected_blocks(unsorted, /*idx_block=*/4, /*max_blocks=*/513);
        STRATA_TEST_CHECK(!res.input_was_ascending);
        STRATA_TEST_CHECK(!res.overflowed);
        const std::vector<int32_t> expected_blocks = {0, 1, 5, 6, 100};
        STRATA_TEST_CHECK(res.unique_block_ids == expected_blocks);
        for (size_t i = 0; i < unsorted.size(); ++i) {
            const int32_t lc = res.remapped_cells[i];
            STRATA_TEST_CHECK(res.unique_block_ids[static_cast<size_t>(lc / 4)] * 4 + (lc % 4) == unsorted[i]);
        }
    }

    {
        // (c) Capacity cap (max_blocks = 513) & overflow handling
        std::vector<int32_t> dense_515_blocks;
        dense_515_blocks.reserve(515);
        for (int32_t b = 0; b < 515; ++b) {
            dense_515_blocks.push_back(b * 4 + 2);
        }
        const auto res = compact_selected_blocks(dense_515_blocks, /*idx_block=*/4, /*max_blocks=*/513);
        STRATA_TEST_CHECK(res.input_was_ascending);
        STRATA_TEST_CHECK(res.overflowed);
        STRATA_TEST_CHECK(res.total_unique_blocks_seen == 515);
        STRATA_TEST_CHECK(res.unique_block_ids.size() == 513);
        STRATA_TEST_CHECK(res.valid_cell_count == 513);
        STRATA_TEST_CHECK(res.dropped_overflow_cells == 2);
        STRATA_TEST_CHECK(res.remapped_cells[512] == 512 * 4 + 2);
        STRATA_TEST_CHECK(res.remapped_cells[513] == -1);
        STRATA_TEST_CHECK(res.remapped_cells[514] == -1);
        STRATA_TEST_CHECK(res.dma_runs.size() == 1);
        STRATA_TEST_CHECK(res.dma_runs[0].block_count == 513);
    }

    {
        // (d) Edge cases: empty input, all-sentinel input, idx_block <= 0, max_blocks == 0, NaN/Inf bandwidth
        const auto res_empty = compact_selected_blocks({}, /*idx_block=*/4, /*max_blocks=*/513);
        STRATA_TEST_CHECK(res_empty.remapped_cells.empty());
        STRATA_TEST_CHECK(res_empty.unique_block_ids.empty());
        STRATA_TEST_CHECK(res_empty.dma_runs.empty());
        STRATA_TEST_CHECK(!res_empty.overflowed);

        const std::vector<int32_t> all_neg = {-1, -5, -100};
        const auto res_neg = compact_selected_blocks(all_neg, /*idx_block=*/4, /*max_blocks=*/513);
        STRATA_TEST_CHECK(res_neg.valid_cell_count == 0);
        STRATA_TEST_CHECK(res_neg.invalid_cell_count == 3);
        STRATA_TEST_CHECK(res_neg.unique_block_ids.empty());
        STRATA_TEST_CHECK(res_neg.remapped_cells == std::vector<int32_t>({-1, -1, -1}));

        const auto res_bad_blk = compact_selected_blocks({0, 4, 8}, /*idx_block=*/0, /*max_blocks=*/513);
        STRATA_TEST_CHECK(res_bad_blk.unique_block_ids.empty());
        STRATA_TEST_CHECK(res_bad_blk.remapped_cells == std::vector<int32_t>({-1, -1, -1}));

        const auto res_unbounded = compact_selected_blocks({0, 4}, /*idx_block=*/4, /*max_blocks=*/0);
        STRATA_TEST_CHECK(res_unbounded.unique_block_ids == std::vector<int32_t>({0, 1}));
        STRATA_TEST_CHECK(!res_unbounded.overflowed);

        const auto cfg_nan_bw = qsa_host_kv_offload_resolve_config(
            true, "0", true, 513, std::numeric_limits<double>::quiet_NaN(), false);
        STRATA_TEST_CHECK(approx_eq(cfg_nan_bw.pcie_bandwidth_gbps, 25.0, 1e-6));
        const auto cfg_inf_bw = qsa_host_kv_offload_resolve_config(
            true, "0", true, 513, std::numeric_limits<double>::infinity(), false);
        STRATA_TEST_CHECK(std::isfinite(cfg_inf_bw.pcie_bandwidth_gbps) || cfg_inf_bw.pcie_bandwidth_gbps > 0.0);
    }

    // 4. PCIe 4.0 x16 DMA latency / bandwidth estimator (0.67 ms/tok K8V4 at 25 GB/s)
    {
        QsaHostKvDmaSpec spec;  // 10 QSA layers, 513 blocks/layer, K8V4, 25.0 GB/s

        const auto dma_off = estimate_qsa_host_kv_dma(spec, /*enabled=*/false);
        STRATA_TEST_CHECK(dma_off.bytes_per_token == 0ULL);
        STRATA_TEST_CHECK(dma_off.raw_dma_ms_per_token == 0.0);

        const auto dma = estimate_qsa_host_kv_dma(spec, /*enabled=*/true);
        STRATA_TEST_CHECK(dma.bytes_per_layer == 1674432ULL);
        STRATA_TEST_CHECK(dma.bytes_per_token == 16744320ULL);
        // 16,744,320 B / 25e9 B/s = 0.0006697728 s = 0.6697728 ms/tok (~0.67 ms/tok)
        STRATA_TEST_CHECK(approx_eq(dma.raw_dma_ms_per_token, 0.6697728, 1e-5));
        STRATA_TEST_CHECK(dma.raw_dma_ms_per_token > 0.665 && dma.raw_dma_ms_per_token < 0.675);
        STRATA_TEST_CHECK(approx_eq(dma.effective_dma_ms_per_token, dma.raw_dma_ms_per_token, 1e-9));
        STRATA_TEST_CHECK(dma.dma_ceiling_tok_per_sec > 1490.0 && dma.dma_ceiling_tok_per_sec < 1500.0);

        // At 100 tok/s decode, K8V4 host offload needs only ~1.67 GB/s (6.7% of PCIe 4.0 x16)
        const double req_gbps_100 = qsa_host_kv_required_pcie_gbps(dma, 100.0);
        STRATA_TEST_CHECK(approx_eq(req_gbps_100, 1.674432, 1e-5));

        // Double-buffer 50% compute overlap halves effective DMA latency
        spec.double_buffer_overlap_ratio = 0.5;
        const auto dma_ov = estimate_qsa_host_kv_dma(spec, /*enabled=*/true);
        STRATA_TEST_CHECK(approx_eq(dma_ov.effective_dma_ms_per_token, 0.3348864, 1e-5));
    }

    // 5. 512K & 1M 32 GB RAM 0-SSD safety verifier
    {
        // 512K K8V4 on 32 GiB RAM: 3.984 GiB host KV + 12 GiB weights + 6.5 GiB OS = 22.48 GiB <= 32 GiB (0-SSD safe)
        const auto spec_512k = qsa_host_kv_rx7800xt_32gb_512k_spec(QsaHostKvFormat::K8V4);
        const auto v_512k = verify_qsa_host_kv_zero_ssd_safety(spec_512k, /*enabled=*/true);
        STRATA_TEST_CHECK(v_512k.zero_ssd_safe);
        STRATA_TEST_CHECK(v_512k.host_ram_fits);
        STRATA_TEST_CHECK(v_512k.vram_scratch_fits);
        STRATA_TEST_CHECK(v_512k.pinned_cap_ok);
        STRATA_TEST_CHECK(v_512k.ssd_spill_bytes == 0ULL);
        STRATA_TEST_CHECK(v_512k.host_kv_bytes == 4278190080ULL);  // 4080 MiB = 3.984375 GiB
        STRATA_TEST_CHECK(approx_eq(v_512k.host_kv_gib, 3.984375, 1e-5));
        STRATA_TEST_CHECK(approx_eq(v_512k.vram_scratch_mib, 3.1937255859375, 1e-5));
        STRATA_TEST_CHECK(v_512k.vram_saved_gib > 3.98);

        // 1M K8V4 on 32 GiB RAM: 7.969 GiB host KV + 12 GiB weights + 6.5 GiB OS = 26.47 GiB <= 32 GiB (0-SSD safe)
        const auto spec_1m = qsa_host_kv_rx7800xt_32gb_1m_spec(QsaHostKvFormat::K8V4);
        const auto v_1m = verify_qsa_host_kv_zero_ssd_safety(spec_1m, /*enabled=*/true);
        STRATA_TEST_CHECK(v_1m.zero_ssd_safe);
        STRATA_TEST_CHECK(v_1m.host_ram_fits);
        STRATA_TEST_CHECK(v_1m.vram_scratch_fits);
        STRATA_TEST_CHECK(v_1m.ssd_spill_bytes == 0ULL);
        STRATA_TEST_CHECK(v_1m.host_kv_bytes == 8556380160ULL);  // 8160 MiB = 7.96875 GiB
        STRATA_TEST_CHECK(approx_eq(v_1m.host_kv_gib, 7.96875, 1e-5));
        STRATA_TEST_CHECK(v_1m.host_ram_headroom_gib > 5.5);
        STRATA_TEST_CHECK(v_1m.vram_saved_gib > 7.96);

        // 1M FP16 on 32 GiB RAM: 20.0 GiB host KV + 18.5 GiB base = 38.5 GiB > 32 GiB -> NOT 0-SSD safe (6.5 GiB spill)
        const auto spec_1m_fp16 = qsa_host_kv_rx7800xt_32gb_1m_spec(QsaHostKvFormat::Fp16);
        const auto v_1m_fp16 = verify_qsa_host_kv_zero_ssd_safety(spec_1m_fp16, /*enabled=*/true);
        STRATA_TEST_CHECK(!v_1m_fp16.zero_ssd_safe);
        STRATA_TEST_CHECK(!v_1m_fp16.host_ram_fits);
        STRATA_TEST_CHECK(v_1m_fp16.ssd_spill_bytes > 0ULL);
        STRATA_TEST_CHECK(approx_eq(v_1m_fp16.ssd_spill_gib, 6.5, 1e-3));

        // Disabled mode reports zero host KV and zero VRAM scratch
        const auto v_off = verify_qsa_host_kv_zero_ssd_safety(spec_1m, /*enabled=*/false);
        STRATA_TEST_CHECK(v_off.zero_ssd_safe);
        STRATA_TEST_CHECK(v_off.host_kv_bytes == 0ULL);
        STRATA_TEST_CHECK(v_off.vram_scratch_bytes == 0ULL);
    }

    std::printf("qsa_host_kv_offload_test: ALL PASSED\n");
    return 0;
}
