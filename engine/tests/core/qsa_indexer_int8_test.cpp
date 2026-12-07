// engine/tests/core/qsa_indexer_int8_test.cpp
// Wave T1 unit tests for strata/kernels/qsa_indexer_int8.hpp:
//   1. Opt-in default-OFF gate (`STRATA_QSA_INDEXER_INT8=1`, Delta-KLD = 0.0 when off).
//   2. RX 7800 XT 256K VRAM math (130 B/block vs 512 B/block: 320.00 MiB -> 81.25 MiB, +238.75 MiB freed)
//      and 1M VRAM math (1280.0 MiB -> 325.0 MiB, +955.0 MiB freed).
//   3. NaN / +Inf / -Inf / FP16-overflow / FP32-subnormal / FP16-subnormal / negative-scale clamping.
//   4. Exact Top-K recall parity (100% IDs, order, and bit-identical FP32 scores; Delta-KLD = 0.0)
//      across normal, sparse-peak, tie-breaking, and adversarial edge-case pools.
#include "strata/kernels/qsa_indexer_int8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

using namespace strata::kernels::qsa_idx8;

int g_failures = 0;

#define EXPECT(cond, msg)                                                                        \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));               \
            ++g_failures;                                                                        \
        }                                                                                        \
    } while (0)

bool same_f32_bits_or_nan(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    uint32_t ba = 0, bb = 0;
    std::memcpy(&ba, &a, sizeof(uint32_t));
    std::memcpy(&bb, &b, sizeof(uint32_t));
    return ba == bb;
}

void test_opt_in_default_off_and_zero_kld_dispatch() {
    EXPECT(!qsa_indexer_int8_env_enabled(nullptr), "nullptr env must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled(""), "empty env must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled("0"), "\"0\" must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled("false"), "\"false\" must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled("true"), "\"true\" must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled("2"), "\"2\" must be OFF");
    EXPECT(!qsa_indexer_int8_env_enabled("10"), "\"10\" must be OFF");
    EXPECT(qsa_indexer_int8_env_enabled("1"), "\"1\" must be ON");

    const char* env = std::getenv("STRATA_QSA_INDEXER_INT8");
    if (env == nullptr || std::strcmp(env, "1") != 0) {
        EXPECT(!qsa_indexer_int8_enabled(), "STRATA_QSA_INDEXER_INT8 must default OFF");
        const auto cfg = qsa_indexer_int8_config_from_env();
        EXPECT(!cfg.enabled, "default config.enabled must be false");
        EXPECT(cfg.use_fp16_scale, "default config.use_fp16_scale must be true");
        EXPECT(cfg.exact_two_pass, "default config.exact_two_pass must be true");
        EXPECT(cfg.coarse_margin == 128, "default config.coarse_margin must be 128");
    }

    // When disabled, dispatcher runs exact FP32 directly without touching INT8 storage (Delta-KLD = 0.0)
    constexpr int64_t kN = 256;
    constexpr int64_t kK = 32;
    std::mt19937 rng(0x20261207u);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> pooled(static_cast<size_t>(kN) * kIdxDim);
    std::vector<float> q_idx(static_cast<size_t>(kIdxHeads) * kIdxDim);
    for (float& v : pooled) v = dist(rng);
    for (float& v : q_idx) v = dist(rng);

    std::vector<int32_t> ref_ids;
    std::vector<float> ref_scores;
    select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kN, kK, ref_ids, &ref_scores);

    QsaIndexerInt8Config off_cfg{};
    off_cfg.enabled = false;
    const auto res_off = select_topk_blocks_with_config<QsaIdxBlockInt8Fp16>(
        off_cfg, nullptr, pooled.data(), q_idx.data(), kN, kK);
    EXPECT(res_off.block_ids == ref_ids, "OFF dispatch must match FP32 ref IDs exactly");
    EXPECT(res_off.scores == ref_scores, "OFF dispatch must match FP32 ref scores bit-for-bit (Delta-KLD = 0.0)");
    EXPECT(res_off.stats.rescore_ratio == 1.0, "OFF dispatch must use full FP32 path");

    std::printf("[PASS] test_opt_in_default_off_and_zero_kld_dispatch\n");
}

void test_rx7800xt_256k_and_1m_vram_footprint() {
    EXPECT(kBlockBytesFp32 == 512u, "FP32 block must be 512 B");
    EXPECT(sizeof(QsaIdxBlockInt8Fp16) == 130u, "INT8+FP16 block must be 130 B");
    EXPECT(sizeof(QsaIdxBlockInt8Fp32) == 132u, "INT8+FP32 block must be 132 B");

    constexpr double kMiB = 1024.0 * 1024.0;
    constexpr int64_t kQsaLayers = 10;

    // 256K context on RX 7800 XT (Qwen4-35B-A3B: 10 QSA layers, idx_block = 4 -> 65,536 blocks/layer)
    const int64_t blocks_256k = idx_pooled_blocks_for_ctx(262144, kIdxBlockCells);
    EXPECT(blocks_256k == 65536, "256K / 4 must be 65,536 blocks/layer");

    const uint64_t fp32_256k_b = idx_pooled_fp32_bytes(kQsaLayers, blocks_256k);
    const uint64_t i8_fp16_256k_b = idx_pooled_int8_bytes(kQsaLayers, blocks_256k, true);
    const uint64_t saved_256k_b = idx_pooled_vram_saved_bytes(kQsaLayers, blocks_256k, true);

    const double fp32_256k_mib = static_cast<double>(fp32_256k_b) / kMiB;
    const double i8_fp16_256k_mib = static_cast<double>(i8_fp16_256k_b) / kMiB;
    const double saved_256k_mib = static_cast<double>(saved_256k_b) / kMiB;

    EXPECT(fp32_256k_b == 335544320ull, "256K 10L FP32 must be 335,544,320 B (320.00 MiB)");
    EXPECT(i8_fp16_256k_b == 85196800ull, "256K 10L INT8+FP16 must be 85,196,800 B (81.25 MiB)");
    EXPECT(saved_256k_b == 250347520ull, "256K 10L VRAM freed must be 250,347,520 B (238.75 MiB)");
    EXPECT(std::fabs(fp32_256k_mib - 320.0) < 1e-9, "256K FP32 must be 320.00 MiB");
    EXPECT(std::fabs(i8_fp16_256k_mib - 81.25) < 1e-9, "256K INT8+FP16 must be 81.25 MiB");
    EXPECT(std::fabs(saved_256k_mib - 238.75) < 1e-9, "256K VRAM freed must be +238.75 MiB");

    // 1M context cross-check
    const int64_t blocks_1m = idx_pooled_blocks_for_ctx(1048576, kIdxBlockCells);
    EXPECT(blocks_1m == 262144, "1M / 4 must be 262,144 blocks/layer");
    const double saved_1m_mib = static_cast<double>(idx_pooled_vram_saved_bytes(kQsaLayers, blocks_1m, true)) / kMiB;
    EXPECT(std::fabs(saved_1m_mib - 955.0) < 1e-9, "1M VRAM freed must be +955.00 MiB");

    std::printf("[PASS] test_rx7800xt_256k_and_1m_vram_footprint "
                "(256K: %.2f MiB -> %.2f MiB, freed +%.2f MiB)\n",
                fp32_256k_mib, i8_fp16_256k_mib, saved_256k_mib);
}

void test_nan_inf_subnormal_scale_clamping() {
    const float kNan = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const float kDenormMin = std::numeric_limits<float>::denorm_min();
    const float kFltMin = std::numeric_limits<float>::min();

    // 1. Direct fp32_to_fp16_ceil_nonneg clamping checks
    EXPECT(fp32_to_fp16_ceil_nonneg(kNan) == kFp16PosInfBits, "NaN must map to +Inf sentinel");
    EXPECT(fp32_to_fp16_ceil_nonneg(kInf) == kFp16PosInfBits, "+Inf must map to +Inf sentinel");
    EXPECT(fp32_to_fp16_ceil_nonneg(-kInf) == kFp16PosInfBits, "-Inf must map to +Inf sentinel");
    EXPECT(fp32_to_fp16_ceil_nonneg(65505.0f) == kFp16PosInfBits, ">65504 must map to +Inf sentinel");
    EXPECT(fp32_to_fp16_ceil_nonneg(1.0e12f) == kFp16PosInfBits, "huge float must map to +Inf sentinel");
    EXPECT(fp32_to_fp16_ceil_nonneg(0.0f) == 0u, "+0.0f must map to 0");
    EXPECT(fp32_to_fp16_ceil_nonneg(-0.0f) == 0u, "-0.0f must map to 0");
    EXPECT(fp32_to_fp16_ceil_nonneg(-1.0f) == 0u, "negative finite must map to 0");

    // Subnormal inputs (both FP32 subnormals and FP16-subnormal range) must clamp up to min normal FP16 (0x0400u)
    const float subnormal_probes[] = {
        kDenormMin, 1.0e-42f, 1.0e-40f, kFltMin, 1.0e-20f, 5.9604645e-8f, 1.0e-6f, 6.1035e-5f, kFp16MinNormalValue
    };
    for (float x : subnormal_probes) {
        const uint16_t h = fp32_to_fp16_ceil_nonneg(x);
        EXPECT(h == kFp16MinNormalBits, "subnormal-range scale must clamp to min normal FP16 (0x0400)");
        EXPECT(fp16_to_fp32(h) >= x, "clamped FP16 scale must satisfy ceiling invariant");
    }

    // Normal range values must preserve ceiling property and stay normal
    const float normal_probes[] = {1.0e-4f, 0.00314159f, 0.1234567f, 1.0f, 42.75f, 65504.0f};
    for (float x : normal_probes) {
        const uint16_t h = fp32_to_fp16_ceil_nonneg(x);
        EXPECT(h >= kFp16MinNormalBits && h <= kFp16MaxFiniteBits, "normal scale must stay in normal FP16 range");
        EXPECT(fp16_to_fp32(h) >= x, "normal FP16 scale must satisfy ceiling invariant");
    }

    // 2. Block quantization under FP32 subnormal inputs (verifies no 1/scale overflow or NaN UB)
    {
        std::vector<float> sub_blk(kIdxDim, 0.0f);
        sub_blk[0] = kDenormMin;
        sub_blk[1] = -1.0e-40f;
        sub_blk[2] = kFltMin;
        sub_blk[3] = -kFltMin;

        QsaIdxBlockInt8Fp16 b16{};
        QsaIdxBlockInt8Fp32 b32{};
        quantize_idx_block_int8_fp16(sub_blk.data(), b16);
        quantize_idx_block_int8_fp32(sub_blk.data(), b32);

        EXPECT(b16.scale_fp16 == kFp16MinNormalBits, "FP32-subnormal block FP16 scale must clamp to min normal");
        EXPECT(std::isnormal(b32.scale_fp32) && b32.scale_fp32 >= kFp32MinNormalScale,
               "FP32-subnormal block FP32 scale must clamp to >= FLT_MIN (normal)");
        EXPECT(b32.q[2] == 1 && b32.q[3] == -1, "FLT_MIN entries with FLT_MIN scale must quantize to +/-1");
        for (int d = 0; d < kIdxDim; ++d) {
            EXPECT(b16.q[d] >= -127 && b16.q[d] <= 127, "FP16-scale quantized entry out of [-127, 127]");
            EXPECT(b32.q[d] >= -127 && b32.q[d] <= 127, "FP32-scale quantized entry out of [-127, 127]");
        }
    }

    // 3. Block quantization under NaN / +Inf / -Inf / FP16-overflow
    {
        std::vector<float> bad_blk(kIdxDim, 1.0f);
        bad_blk[7] = kNan;
        QsaIdxBlockInt8Fp16 b16{};
        QsaIdxBlockInt8Fp32 b32{};
        quantize_idx_block_int8_fp16(bad_blk.data(), b16);
        quantize_idx_block_int8_fp32(bad_blk.data(), b32);
        EXPECT(b16.scale_fp16 == kFp16PosInfBits, "NaN block must set FP16 +Inf sentinel");
        EXPECT(std::isinf(b32.scale_fp32) && b32.scale_fp32 > 0.0f, "NaN block must set FP32 +Inf sentinel");
        for (int d = 0; d < kIdxDim; ++d) {
            EXPECT(b16.q[d] == 0 && b32.q[d] == 0, "NaN block must zero quantized payload");
        }

        bad_blk[7] = -kInf;
        quantize_idx_block_int8_fp16(bad_blk.data(), b16);
        quantize_idx_block_int8_fp32(bad_blk.data(), b32);
        EXPECT(b16.scale_fp16 == kFp16PosInfBits, "-Inf block must set FP16 +Inf sentinel");
        EXPECT(std::isinf(b32.scale_fp32) && b32.scale_fp32 > 0.0f, "-Inf block must set FP32 +Inf sentinel");

        std::vector<float> big_blk(kIdxDim, 0.0f);
        big_blk[0] = 1.0e8f;  // raw_scale = 787401.57 > 65504
        quantize_idx_block_int8_fp16(big_blk.data(), b16);
        quantize_idx_block_int8_fp32(big_blk.data(), b32);
        EXPECT(b16.scale_fp16 == kFp16PosInfBits, "FP16-overflow block must set FP16 +Inf sentinel");
        EXPECT(std::isfinite(b32.scale_fp32) && b32.scale_fp32 > 0.0f, "FP32 scale must handle 1e8f finitely");
    }

    std::printf("[PASS] test_nan_inf_subnormal_scale_clamping\n");
}

void test_exact_topk_recall_parity_normal_and_adversarial() {
    constexpr int64_t kBlocks = 4096;
    std::mt19937 rng(0x780057A7u);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> pooled(static_cast<size_t>(kBlocks) * kIdxDim);
    for (float& v : pooled) v = dist(rng);

    std::vector<float> q_idx(static_cast<size_t>(kIdxHeads) * kIdxDim);
    for (float& v : q_idx) v = dist(rng);

    // Inject sparse high-scoring blocks (realistic QSA retrieval peaks)
    for (int i = 0; i < 64; ++i) {
        const size_t blk = static_cast<size_t>((i * 59 + 13) % kBlocks);
        for (int d = 0; d < kIdxDim; ++d) {
            pooled[blk * kIdxDim + static_cast<size_t>(d)] += 0.75f * q_idx[static_cast<size_t>(d)];
        }
    }

    // Exact tie-breaking blocks
    for (int d = 0; d < kIdxDim; ++d) {
        pooled[static_cast<size_t>(42) * kIdxDim + static_cast<size_t>(d)] =
            pooled[static_cast<size_t>(1000) * kIdxDim + static_cast<size_t>(d)];
        pooled[static_cast<size_t>(2000) * kIdxDim + static_cast<size_t>(d)] =
            pooled[static_cast<size_t>(1000) * kIdxDim + static_cast<size_t>(d)];
    }

    // Zero blocks, FP32 subnormal blocks, FP16-subnormal-scale blocks, outliers, NaN/+Inf/-Inf, FP16 overflow
    for (int d = 0; d < kIdxDim; ++d) {
        pooled[static_cast<size_t>(5) * kIdxDim + static_cast<size_t>(d)] = 0.0f;
        pooled[static_cast<size_t>(6) * kIdxDim + static_cast<size_t>(d)] = std::numeric_limits<float>::denorm_min();
        pooled[static_cast<size_t>(7) * kIdxDim + static_cast<size_t>(d)] = 1.0e-6f * q_idx[static_cast<size_t>(d)];
    }
    pooled[static_cast<size_t>(333) * kIdxDim + 11] = std::numeric_limits<float>::quiet_NaN();
    pooled[static_cast<size_t>(444) * kIdxDim + 12] = std::numeric_limits<float>::infinity();
    pooled[static_cast<size_t>(555) * kIdxDim + 13] = -std::numeric_limits<float>::infinity();
    pooled[static_cast<size_t>(666) * kIdxDim + 14] = 1.0e8f;  // FP16 scale overflow

    std::vector<QsaIdxBlockInt8Fp16> q_fp16(static_cast<size_t>(kBlocks));
    std::vector<QsaIdxBlockInt8Fp32> q_fp32(static_cast<size_t>(kBlocks));
    quantize_idx_pooled_int8_fp16(pooled.data(), kBlocks, q_fp16.data());
    quantize_idx_pooled_int8_fp32(pooled.data(), kBlocks, q_fp32.data());

    // Also inject a manually corrupted negative scale to confirm Pass 2 fallback protects parity
    q_fp16[777].scale_fp16 = 0xBC00u;  // -1.0 in FP16
    q_fp32[777].scale_fp32 = -1.0f;

    const int64_t ks[] = {1, 16, 64, 256, 512};
    for (int64_t k : ks) {
        std::vector<int32_t> ref_ids;
        std::vector<float> ref_scores;
        select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kBlocks, k, ref_ids, &ref_scores);

        QsaIndexerInt8Config on_cfg{};
        on_cfg.enabled = true;
        on_cfg.use_fp16_scale = true;
        on_cfg.exact_two_pass = true;
        on_cfg.coarse_margin = 128;

        const auto r16 = select_topk_blocks_with_config(on_cfg, q_fp16.data(), pooled.data(), q_idx.data(), kBlocks, k);
        const auto r32 = select_topk_blocks_with_config(on_cfg, q_fp32.data(), pooled.data(), q_idx.data(), kBlocks, k);

        EXPECT(r16.block_ids == ref_ids, "INT8+FP16 exact Top-K IDs must achieve 100% recall & order parity");
        EXPECT(r32.block_ids == ref_ids, "INT8+FP32 exact Top-K IDs must achieve 100% recall & order parity");
        EXPECT(r16.scores.size() == ref_scores.size(), "INT8+FP16 scores length mismatch");
        EXPECT(r32.scores.size() == ref_scores.size(), "INT8+FP32 scores length mismatch");
        for (size_t i = 0; i < ref_scores.size(); ++i) {
            EXPECT(same_f32_bits_or_nan(r16.scores[i], ref_scores[i]), "INT8+FP16 score bit mismatch");
            EXPECT(same_f32_bits_or_nan(r32.scores[i], ref_scores[i]), "INT8+FP32 score bit mismatch");
        }
        if (k == 64) {
            EXPECT(r16.stats.candidates_rescored < kBlocks,
                   "INT8+FP16 two-pass must prune candidates on 4096 blocks");
            EXPECT(r32.stats.candidates_rescored < kBlocks,
                   "INT8+FP32 two-pass must prune candidates on 4096 blocks");
            std::printf("  [top-%lld / %lld] 100%% exact recall parity | FP16 rescored=%lld (%.1f%%) | "
                        "FP32 rescored=%lld (%.1f%%)\n",
                        static_cast<long long>(k),
                        static_cast<long long>(kBlocks),
                        static_cast<long long>(r16.stats.candidates_rescored),
                        r16.stats.rescore_ratio * 100.0,
                        static_cast<long long>(r32.stats.candidates_rescored),
                        r32.stats.rescore_ratio * 100.0);
        }
    }

    // Non-finite query fallback parity
    {
        std::vector<float> nan_q = q_idx;
        nan_q[19] = std::numeric_limits<float>::quiet_NaN();
        std::vector<int32_t> ref_ids;
        std::vector<float> ref_scores;
        select_topk_blocks_fp32_ref(pooled.data(), nan_q.data(), kBlocks, 32, ref_ids, &ref_scores);

        const auto rq = select_topk_blocks_two_pass_int8(q_fp16.data(), pooled.data(), nan_q.data(), kBlocks, 32, 64, true);
        EXPECT(rq.block_ids == ref_ids, "NaN query must fall back to exact FP32 parity");
        EXPECT(rq.stats.rescore_ratio == 1.0, "NaN query must force full FP32 rescore");
    }

    std::printf("[PASS] test_exact_topk_recall_parity_normal_and_adversarial\n");
}

}  // namespace

int main() {
    test_opt_in_default_off_and_zero_kld_dispatch();
    test_rx7800xt_256k_and_1m_vram_footprint();
    test_nan_inf_subnormal_scale_clamping();
    test_exact_topk_recall_parity_normal_and_adversarial();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d assertion(s) failed.\n", g_failures);
        return 1;
    }
    std::printf("ALL qsa_indexer_int8_test CHECKS PASSED (0 failures).\n");
    return 0;
}
