// PR #14 Package C unit tests:
//   1. Opt-in default OFF contract for both headers.
//   2. QSA Indexer INT8 footprint math (1M / 10 QSA layers: 1280 MiB -> 325/330 MiB, -955/-950 MiB).
//   3. INT8 Two-Pass Exact Top-K 100% parity against FP32 reference (Delta-KLD = 0) on
//      2048 blocks x top-64 (normal random, heavy-tail outliers, exact ties, zero vectors).
//   4. Qwen4-35B-A3B (30 GDN + 10 QSA) 32K..1M budget matrix across INT8 / K8V4 / Octave K3V4,
//      PLE-Q4 / PLE-CP2, None / MTP / DFlash2, verifying 1M fits within 14.50 GiB VRAM,
//      25.50 GiB RAM, <= 12.00 GiB WDDM pinned cap (Host KV non-pinned + 64 MiB ring), and 0-SSD.
#include "strata/core/kv_1m_budget_planner.hpp"
#include "strata/kernels/qsa_indexer_int8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond, msg)                                                                   \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

void test_opt_in_default_off() {
    EXPECT_TRUE(!strata::kernels::qsa_idx8::qsa_indexer_int8_enabled(),
                "qsa_indexer_int8_enabled() must default to OFF");
    EXPECT_TRUE(!strata::core::kv1m::kv_1m_budget_planner_enabled(),
                "kv_1m_budget_planner_enabled() must default to OFF");
    const auto cfg = strata::kernels::qsa_idx8::qsa_indexer_int8_config_from_env();
    EXPECT_TRUE(!cfg.enabled, "QsaIndexerInt8Config::enabled must default to false");
    std::printf("[PASS] Opt-in default OFF verified\n");
}

void test_indexer_1m_memory_savings() {
    using namespace strata::kernels::qsa_idx8;
    constexpr int64_t kQsaLayers = 10;
    constexpr int64_t kCtx1M     = 1048576;
    const int64_t n_blocks = idx_pooled_blocks_for_ctx(kCtx1M);
    EXPECT_TRUE(n_blocks == 262144, "1M / 4 = 262,144 blocks per layer");

    const double fp32_mib     = static_cast<double>(idx_pooled_fp32_bytes(kQsaLayers, n_blocks)) / (1024.0 * 1024.0);
    const double int8_fp16_mib = static_cast<double>(idx_pooled_int8_bytes(kQsaLayers, n_blocks, true)) / (1024.0 * 1024.0);
    const double int8_fp32_mib = static_cast<double>(idx_pooled_int8_bytes(kQsaLayers, n_blocks, false)) / (1024.0 * 1024.0);
    const double saved_fp16   = fp32_mib - int8_fp16_mib;
    const double saved_fp32   = fp32_mib - int8_fp32_mib;

    EXPECT_TRUE(std::fabs(fp32_mib - 1280.0) < 1e-6, "FP32 1M 10L must be 1280.0 MiB");
    EXPECT_TRUE(std::fabs(int8_fp16_mib - 325.0) < 1e-6, "INT8+FP16 1M 10L must be 325.0 MiB");
    EXPECT_TRUE(std::fabs(int8_fp32_mib - 330.0) < 1e-6, "INT8+FP32 1M 10L must be 330.0 MiB");
    EXPECT_TRUE(std::fabs(saved_fp16 - 955.0) < 1e-6, "INT8+FP16 saving must be 955.0 MiB");
    EXPECT_TRUE(std::fabs(saved_fp32 - 950.0) < 1e-6, "INT8+FP32 saving must be 950.0 MiB");

    std::printf("[PASS] Indexer 1M 10L footprint: FP32=%.1f MiB -> INT8+FP16=%.1f MiB (-%.1f MiB), "
                "INT8+FP32=%.1f MiB (-%.1f MiB)\n",
                fp32_mib, int8_fp16_mib, saved_fp16, int8_fp32_mib, saved_fp32);
}

void verify_two_pass_parity_case(const char* label,
                                 const std::vector<float>& pooled_fp32,
                                 const std::vector<float>& q_idx,
                                 int64_t n_blocks,
                                 int64_t top_k) {
    using namespace strata::kernels::qsa_idx8;

    std::vector<int32_t> ref_ids;
    std::vector<float>   ref_scores;
    select_topk_blocks_fp32_ref(pooled_fp32.data(), q_idx.data(), n_blocks, top_k, ref_ids, &ref_scores);

    std::vector<QsaIdxBlockInt8Fp16> q8_fp16(static_cast<size_t>(n_blocks));
    std::vector<QsaIdxBlockInt8Fp32> q8_fp32(static_cast<size_t>(n_blocks));
    quantize_idx_pooled_int8_fp16(pooled_fp32.data(), n_blocks, q8_fp16.data());
    quantize_idx_pooled_int8_fp32(pooled_fp32.data(), n_blocks, q8_fp32.data());

    const auto res_fp16 = select_topk_blocks_two_pass_int8(
        q8_fp16.data(), pooled_fp32.data(), q_idx.data(), n_blocks, top_k, /*coarse_margin=*/64, true);
    const auto res_fp32 = select_topk_blocks_two_pass_int8(
        q8_fp32.data(), pooled_fp32.data(), q_idx.data(), n_blocks, top_k, /*coarse_margin=*/64, true);

    EXPECT_TRUE(res_fp16.block_ids == ref_ids, "INT8+FP16 Two-Pass Top-K IDs must match FP32 100%");
    EXPECT_TRUE(res_fp32.block_ids == ref_ids, "INT8+FP32 Two-Pass Top-K IDs must match FP32 100%");
    EXPECT_TRUE(res_fp16.scores == ref_scores, "INT8+FP16 Two-Pass Top-K scores must be bit-identical to FP32");
    EXPECT_TRUE(res_fp32.scores == ref_scores, "INT8+FP32 Two-Pass Top-K scores must be bit-identical to FP32");

    std::printf("  [case %-18s] 100%% exact match (top-%lld / %lld) | "
                "FP16-scale rescored=%lld (%.1f%%) | FP32-scale rescored=%lld (%.1f%%)\n",
                label,
                static_cast<long long>(top_k),
                static_cast<long long>(n_blocks),
                static_cast<long long>(res_fp16.stats.candidates_rescored),
                res_fp16.stats.rescore_ratio * 100.0,
                static_cast<long long>(res_fp32.stats.candidates_rescored),
                res_fp32.stats.rescore_ratio * 100.0);
}

void test_two_pass_exact_topk() {
    using namespace strata::kernels::qsa_idx8;
    constexpr int64_t kNBlocks = 2048;
    constexpr int64_t kTopK    = 64;

    std::mt19937 rng(20261206u);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    // Case 1: Standard Gaussian keys & queries (8 independent trials)
    for (int trial = 0; trial < 8; ++trial) {
        std::vector<float> pooled(static_cast<size_t>(kNBlocks * kIdxDim));
        std::vector<float> q_idx(static_cast<size_t>(kIdxHeads * kIdxDim));
        for (float& v : pooled) v = norm(rng);
        for (float& v : q_idx)  v = norm(rng);

        // Inject realistic sparse peaks so top-64 stands out like real QSA attention
        for (int b = 0; b < 48; ++b) {
            const int target = static_cast<int>(rng() % kNBlocks);
            for (int d = 0; d < kIdxDim; ++d) {
                pooled[static_cast<size_t>(target) * kIdxDim + d] += 0.6f * q_idx[d];
            }
        }
        if (trial == 0) {
            verify_two_pass_parity_case("gaussian_2048x64", pooled, q_idx, kNBlocks, kTopK);
        } else {
            std::vector<int32_t> ref_ids;
            select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kNBlocks, kTopK, ref_ids);
            std::vector<QsaIdxBlockInt8Fp16> q8(static_cast<size_t>(kNBlocks));
            quantize_idx_pooled_int8_fp16(pooled.data(), kNBlocks, q8.data());
            const auto res = select_topk_blocks_two_pass_int8(
                q8.data(), pooled.data(), q_idx.data(), kNBlocks, kTopK, 64, true);
            EXPECT_TRUE(res.block_ids == ref_ids, "Multi-trial Gaussian Two-Pass Top-K must match 100%");
        }
    }

    // Case 2: Heavy-tail outliers + near-ties + exact ties + zero blocks
    {
        std::vector<float> pooled(static_cast<size_t>(kNBlocks * kIdxDim));
        std::vector<float> q_idx(static_cast<size_t>(kIdxHeads * kIdxDim));
        for (float& v : pooled) v = norm(rng) * 0.25f;
        for (float& v : q_idx)  v = norm(rng);

        // Zero blocks
        for (int b = 0; b < 16; ++b) {
            for (int d = 0; d < kIdxDim; ++d) pooled[static_cast<size_t>(b) * kIdxDim + d] = 0.0f;
        }
        // Heavy outlier channel in some blocks
        for (int b = 100; b < 130; ++b) {
            pooled[static_cast<size_t>(b) * kIdxDim + (b % kIdxDim)] = 42.0f;
        }
        // Exact duplicate blocks competing at the Top-64 boundary
        for (int b = 500; b < 520; ++b) {
            for (int d = 0; d < kIdxDim; ++d) {
                pooled[static_cast<size_t>(b) * kIdxDim + d] = q_idx[d] * 0.5f;
            }
        }
        verify_two_pass_parity_case("outliers_and_ties", pooled, q_idx, kNBlocks, kTopK);
    }

    std::printf("[PASS] Two-Pass INT8 Top-K 100%% parity (Delta-KLD = 0) verified\n");
}

void test_1m_budget_planner() {
    using namespace strata::core::kv1m;

    const BudgetHardwareProfile hw{};
    const Qwen4_35BA3BGeometry  g{};

    // 1. Verify key 1M Octave K3V4 + PLE-CP2 + Indexer INT8 + WDDM separation scenarios
    const auto plan_1m_dflash2_stream = plan_qwen4_35b_1m_budget(
        1048576, KvQuantFormat::OctaveK3V4, PleQuantFormat::PleCp2, DrafterMode::DFlash2,
        IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow, hw, g);

    const auto plan_1m_mtp_stream = plan_qwen4_35b_1m_budget(
        1048576, KvQuantFormat::OctaveK3V4, PleQuantFormat::PleCp2, DrafterMode::Mtp,
        IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow, hw, g);

    const auto plan_1m_dflash2_vram_kv = plan_qwen4_35b_1m_budget(
        1048576, KvQuantFormat::OctaveK3V4, PleQuantFormat::PleCp2, DrafterMode::DFlash2,
        IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::ForceVramResident, hw, g);

    EXPECT_TRUE(plan_1m_dflash2_stream.feasible, "1M Octave K3V4 + PLE-CP2 + DFlash2 (stream) must be feasible");
    EXPECT_TRUE(plan_1m_dflash2_stream.vram_total_used_gib() <= 14.50 + 1e-6, "VRAM must fit <= 14.50 GiB");
    EXPECT_TRUE(plan_1m_dflash2_stream.ram_total_used_gib() <= 25.50 + 1e-6, "RAM must fit <= 25.50 GiB");
    EXPECT_TRUE(plan_1m_dflash2_stream.wddm_pinned_total_gib() <= 12.00 + 1e-6, "WDDM pinned must fit <= 12.00 GiB");
    EXPECT_TRUE(plan_1m_dflash2_stream.wddm_pinned_host_kv_mib == 0.0, "Host KV must NOT be pinned under WDDM separation");
    EXPECT_TRUE(std::fabs(plan_1m_dflash2_stream.wddm_pinned_transfer_ring_mib - 64.0) < 1e-6,
                "Pinned transfer ring must be 64 MiB");
    EXPECT_TRUE(plan_1m_dflash2_stream.zero_ssd, "1M Octave K3V4 + PLE-CP2 + DFlash2 must achieve 0-SSD");
    EXPECT_TRUE(plan_1m_dflash2_stream.vram_resident_experts > 6000u,
                "1M KV-streamed Octave K3V4 should keep >6000 experts in VRAM");

    EXPECT_TRUE(plan_1m_mtp_stream.feasible && plan_1m_mtp_stream.zero_ssd,
                "1M Octave K3V4 + PLE-CP2 + MTP must be feasible & 0-SSD");

    EXPECT_TRUE(plan_1m_dflash2_vram_kv.feasible && plan_1m_dflash2_vram_kv.zero_ssd,
                "1M Octave K3V4 + PLE-CP2 + DFlash2 even with full VRAM KV must be feasible & 0-SSD");
    EXPECT_TRUE(plan_1m_dflash2_vram_kv.vram_resident_experts > 3500u,
                "Full VRAM KV 1M Octave K3V4 should still keep >3500 experts in VRAM");

    // 2. Contrast: INT8 KV + PLE-Q4 @ 1M must exceed 25.5 GiB RAM (cannot achieve 0-SSD)
    const auto plan_1m_int8_pleq4 = plan_qwen4_35b_1m_budget(
        1048576, KvQuantFormat::Int8, PleQuantFormat::PleQ4, DrafterMode::DFlash2,
        IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow, hw, g);
    EXPECT_TRUE(!plan_1m_int8_pleq4.zero_ssd, "1M INT8 KV + PLE-Q4 must spill to NVMe (not 0-SSD)");
    EXPECT_TRUE(plan_1m_int8_pleq4.legacy_unseparated_pinned_mib > kWddmPinnedCapMib,
                "Legacy unseparated pinning at 1M INT8 KV must exceed 12 GiB WDDM cap");

    // 3. Full 90-combination matrix enumeration (5 ctx x 3 KV x 2 PLE x 3 Drafter)
    const auto matrix = enumerate_qwen4_35b_1m_matrix(
        IndexerStorageMode::Int8Fp16Scale, KvPlacementPolicy::AutoStreamOnOverflow, hw, g);
    EXPECT_TRUE(matrix.size() == 90u, "Matrix must contain 5*3*2*3 = 90 combinations");

    int feasible_1m_count = 0;
    for (const auto& p : matrix) {
        EXPECT_TRUE(p.vram_within_safe_cap, "All auto-streamed matrix entries must respect 14.50 GiB Safe HIP Cap");
        EXPECT_TRUE(p.wddm_pinned_within_cap, "All WDDM-separated matrix entries must respect <= 12.00 GiB pinned cap");
        if (p.ctx_tokens == 1048576 && p.feasible) {
            ++feasible_1m_count;
        }
    }
    EXPECT_TRUE(feasible_1m_count > 0, "At least one 1M configuration must be fully feasible (0-SSD)");

    std::printf("[PASS] 1M Budget Planner verified (%zu matrix entries, %d feasible 0-SSD @ 1M)\n",
                matrix.size(), feasible_1m_count);
    std::printf("  1M Octave-K3V4 + PLE-CP2 + DFlash2 (Host-Stream): VRAM=%.2f GiB, RAM=%.2f GiB, "
                "WDDM-Pin=%.2f GiB (LegacyPin=%.2f GiB), VRAM-Experts=%u/%u (%.1f%%), 0-SSD=%s\n",
                plan_1m_dflash2_stream.vram_total_used_gib(),
                plan_1m_dflash2_stream.ram_total_used_gib(),
                plan_1m_dflash2_stream.wddm_pinned_total_gib(),
                plan_1m_dflash2_stream.legacy_unseparated_pinned_mib / kMiBPerGiB,
                plan_1m_dflash2_stream.vram_resident_experts,
                plan_1m_dflash2_stream.total_routed_experts,
                plan_1m_dflash2_stream.vram_resident_ratio * 100.0,
                plan_1m_dflash2_stream.zero_ssd ? "YES" : "NO");
    std::printf("  1M Octave-K3V4 + PLE-CP2 + DFlash2 (Full-VRAM-KV): VRAM=%.2f GiB, RAM=%.2f GiB, "
                "WDDM-Pin=%.2f GiB, VRAM-Experts=%u/%u (%.1f%%), 0-SSD=%s\n",
                plan_1m_dflash2_vram_kv.vram_total_used_gib(),
                plan_1m_dflash2_vram_kv.ram_total_used_gib(),
                plan_1m_dflash2_vram_kv.wddm_pinned_total_gib(),
                plan_1m_dflash2_vram_kv.vram_resident_experts,
                plan_1m_dflash2_vram_kv.total_routed_experts,
                plan_1m_dflash2_vram_kv.vram_resident_ratio * 100.0,
                plan_1m_dflash2_vram_kv.zero_ssd ? "YES" : "NO");
    std::printf("  1M Octave-K3V4 + PLE-CP2 + MTP     (Host-Stream): VRAM=%.2f GiB, RAM=%.2f GiB, "
                "WDDM-Pin=%.2f GiB, VRAM-Experts=%u/%u (%.1f%%), 0-SSD=%s\n",
                plan_1m_mtp_stream.vram_total_used_gib(),
                plan_1m_mtp_stream.ram_total_used_gib(),
                plan_1m_mtp_stream.wddm_pinned_total_gib(),
                plan_1m_mtp_stream.vram_resident_experts,
                plan_1m_mtp_stream.total_routed_experts,
                plan_1m_mtp_stream.vram_resident_ratio * 100.0,
                plan_1m_mtp_stream.zero_ssd ? "YES" : "NO");
    std::printf("  1M INT8        + PLE-Q4  + DFlash2 (Host-Stream): VRAM=%.2f GiB, RAM=%.2f GiB, "
                "WDDM-Pin=%.2f GiB (LegacyPin=%.2f GiB), NVMe-Spill=%.2f GiB, 0-SSD=%s\n",
                plan_1m_int8_pleq4.vram_total_used_gib(),
                plan_1m_int8_pleq4.ram_total_used_gib(),
                plan_1m_int8_pleq4.wddm_pinned_total_gib(),
                plan_1m_int8_pleq4.legacy_unseparated_pinned_mib / kMiBPerGiB,
                plan_1m_int8_pleq4.nvme_spill_gib(),
                plan_1m_int8_pleq4.zero_ssd ? "YES" : "NO");
}

}  // namespace

int main() {
    test_opt_in_default_off();
    test_indexer_1m_memory_savings();
    test_two_pass_exact_topk();
    test_1m_budget_planner();

    if (g_failures != 0) {
        std::fprintf(stderr, "\nFAILED with %d error(s).\n", g_failures);
        return 1;
    }
    std::printf("\nALL PR #14 PACKAGE C TESTS PASSED (0 failures).\n");
    return 0;
}
