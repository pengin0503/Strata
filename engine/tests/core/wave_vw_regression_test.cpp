// SPDX-License-Identifier: MIT
// engine/tests/core/wave_vw_regression_test.cpp
//
// Wave X5: Unified Wave S/T/U/V/W standalone host C++17 regression test
// (zero CUDA/HIP runtime dependencies).
//
// Exercises:
//   1. All opt-in env flags default to OFF (Delta-KLD = 0.0 invariant)
//   2. strata::platform::linux_mem_tune safe madvise/mlock budget guards (32 GB RAM ceiling)
//   3. strata::kernels::photon_hip Wave32 tile/residual host math accuracy
//   4. strata::kernels::qsa_idx8 INT8 quantization/scoring monotonicity & rigorous bounds
//   5. strata::core kv_grow_rules hold/hetero refill rules under 256K & 512K budgets
//   6. strata::core::kv1m & strata::core::qsa_host_kv_offload 16 GB VRAM + 32 GB RAM 0-SSD invariants

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "strata/core/kv_1m_budget_planner.hpp"
#include "strata/core/kv_grow_rules.hpp"
#include "strata/core/qsa_host_kv_offload.hpp"
#include "strata/kernels/qsa_indexer_int8.hpp"
#include "strata/kernels/qsa_photon_hip_wave32.hpp"
#include "strata/platform/linux_mem_tune.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

void check_near_impl(double a, double b, double tol, const char* expr, int line) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol)) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s (got %.9g, expected %.9g, tol %.3g)\n",
                     line, expr, a, b, tol);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_NEAR(a, b, tol) check_near_impl((a), (b), (tol), #a " ~= " #b, __LINE__)

// Deterministic xorshift32 PRNG for reproducible tests without <random> overhead.
struct XorShift32 {
    uint32_t state = 0x13579BDFu;
    explicit XorShift32(uint32_t seed) : state(seed ? seed : 1u) {}
    uint32_t next_u32() noexcept {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }
    // Uniform float in [-1.0f, 1.0f]
    float next_sym() noexcept {
        const float u = static_cast<float>(next_u32() & 0x00FFFFFFu) / static_cast<float>(0x00800000u);
        return u - 1.0f;
    }
};

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

struct ScopedUnsetEnvList {
    struct Entry {
        std::string name;
        bool had_orig = false;
        std::string orig_val;
    };
    std::vector<Entry> entries;

    explicit ScopedUnsetEnvList(std::initializer_list<const char*> names) {
        entries.reserve(names.size());
        for (const char* n : names) {
            Entry e;
            e.name = n;
            const char* cur = std::getenv(n);
            if (cur != nullptr) {
                e.had_orig = true;
                e.orig_val = cur;
            }
            entries.push_back(std::move(e));
            set_env_var(n, nullptr);
        }
    }

    ~ScopedUnsetEnvList() {
        for (const auto& e : entries) {
            set_env_var(e.name.c_str(), e.had_orig ? e.orig_val.c_str() : nullptr);
        }
    }
};

// ---------------------------------------------------------------------------
// 1. All opt-in env flags default to OFF (Delta-KLD = 0.0 invariant)
// ---------------------------------------------------------------------------
void test_opt_in_env_defaults_off_and_zero_delta_kld() {
    ScopedUnsetEnvList env_guard({
        "STRATA_LINUX_PLE_MLOCK",
        "STRATA_QSA_PHOTON_HIP",
        "STRATA_QSA_INDEXER_INT8",
        "STRATA_QSA_INDEXER_INT8_FP32_SCALE",
        "STRATA_QSA_INDEXER_INT8_MARGIN",
        "STRATA_QSA_HOST_KV_OFFLOAD",
        "STRATA_KV_GROW_REFILL_HETERO",
        "STRATA_KV_GROW_HOLD",
        "STRATA_KV_1M_PLANNER",
        "STRATA_QSA_PHOTON",
    });
    namespace lmt = strata::platform::linux_mem_tune;
    namespace ph  = strata::kernels::photon_hip;
    namespace ix  = strata::kernels::qsa_idx8;
    namespace kv1 = strata::core::kv1m;

    // linux_mem_tune: STRATA_LINUX_PLE_MLOCK default OFF
    CHECK(!lmt::ple_mlock_env_enabled());
    CHECK(!lmt::ple_mlock_env_enabled(""));
    CHECK(!lmt::ple_mlock_env_enabled("0"));
    CHECK(!lmt::ple_mlock_env_enabled("true"));
    CHECK(lmt::ple_mlock_env_enabled("1"));
    const lmt::LinuxMemTuneConfig lmt_cfg = lmt::LinuxMemTuneConfig::from_env();
    CHECK(!lmt_cfg.enabled);
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok          = true;
        env.mem_total_bytes     = 32ULL * lmt::kGiB;
        env.mem_available_bytes = 24ULL * lmt::kGiB;
        env.rlimit_ok           = true;
        env.rlimit_memlock_soft = lmt::kUnlimited;
        env.thp_mode            = lmt::ThpMode::Madvise;
        const lmt::PleTunePlan plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, lmt_cfg);
        CHECK(plan.decision == lmt::TuneDecision::DisabledByEnv);
        CHECK(!plan.should_madvise_willneed);
        CHECK(!plan.should_madvise_hugepage);
        CHECK(!plan.should_mlock);
    }

    // qsa_photon_hip_wave32: STRATA_QSA_PHOTON_HIP default OFF -> Delta-KLD == 0.0
    CHECK(!ph::qsa_photon_hip_env_enabled());
    CHECK(!ph::qsa_photon_hip_env_enabled("0"));
    CHECK(ph::qsa_photon_hip_env_enabled("1"));
    const ph::QsaPhotonHipConfig ph_cfg = ph::resolve_qsa_photon_hip_config();
    CHECK(!ph_cfg.enabled);
    CHECK(ph_cfg.topk_override == 0);
    {
        constexpr int kHd = 32;
        ph::QsaPhotonHipWave32Reference ref(1, kHd, 8, false);
        std::vector<float> k_seq(static_cast<size_t>(ph::kPhotonBlockTokens) * kHd, 0.25f);
        std::vector<float> v_seq(static_cast<size_t>(ph::kPhotonBlockTokens) * kHd, 0.50f);
        CHECK(ref.sync_blocks(k_seq.data(), v_seq.data(), ph::kPhotonBlockTokens) == 1);

        std::vector<float> q(kHd, 0.1f);
        const auto splits = ref.accumulate_residual_splits(q.data(), 0, ph::kPhotonBlockTokens, nullptr, 0, 0.125f, ph_cfg);
        CHECK(splits.size() == static_cast<size_t>(ph::kPhotonSplits));
        for (const auto& sp : splits) {
            CHECK(sp.is_empty());
        }

        strata::core::QsaLsePartial chunk = strata::core::QsaLsePartial::empty(kHd);
        chunk.m = 1.25f;
        chunk.l = 2.0f;
        for (int d = 0; d < kHd; ++d) chunk.acc[static_cast<size_t>(d)] = 0.3f * static_cast<float>(d + 1);
        const std::vector<strata::core::QsaLsePartial> qsa_chunks{chunk};

        const auto stock_out = strata::core::merge_qsa_and_photon_lse(
            qsa_chunks, strata::core::QsaLsePartial::empty(kHd), kHd);
        const auto off_out = ph::QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(
            qsa_chunks, splits, kHd);
        CHECK(stock_out == off_out);
        CHECK(ph::compute_logits_kld(stock_out, off_out) == 0.0);
    }

    // qsa_indexer_int8: STRATA_QSA_INDEXER_INT8 default OFF -> exact FP32 path
    CHECK(!ix::qsa_indexer_int8_enabled());
    CHECK(!ix::qsa_indexer_int8_env_enabled(nullptr));
    CHECK(!ix::qsa_indexer_int8_env_enabled("0"));
    CHECK(ix::qsa_indexer_int8_env_enabled("1"));
    const ix::QsaIndexerInt8Config ix_cfg = ix::qsa_indexer_int8_config_from_env();
    CHECK(!ix_cfg.enabled);
    {
        constexpr int64_t kBlocks = 16;
        constexpr int64_t kTopK   = 4;
        std::vector<float> pooled(static_cast<size_t>(kBlocks * ix::kIdxDim), 0.0f);
        std::vector<float> q_idx(static_cast<size_t>(ix::kIdxHeads * ix::kIdxDim), 0.1f);
        for (int64_t b = 0; b < kBlocks; ++b) {
            pooled[static_cast<size_t>(b * ix::kIdxDim)] = static_cast<float>(b + 1) * 0.25f;
        }
        std::vector<ix::QsaIdxBlockInt8Fp16> q_blocks(static_cast<size_t>(kBlocks));
        ix::quantize_idx_pooled_int8_fp16(pooled.data(), kBlocks, q_blocks.data());

        std::vector<int32_t> ref_ids;
        std::vector<float>   ref_scores;
        ix::select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kBlocks, kTopK, ref_ids, &ref_scores);

        const auto off_res = ix::select_topk_blocks_with_config(
            ix_cfg, q_blocks.data(), pooled.data(), q_idx.data(), kBlocks, kTopK);
        CHECK(off_res.block_ids == ref_ids);
        CHECK(off_res.scores == ref_scores);
        CHECK(off_res.stats.rescore_ratio == 1.0);
        CHECK(ph::compute_logits_kld(ref_scores, off_res.scores) == 0.0);
    }

    // qsa_host_kv_offload: STRATA_QSA_HOST_KV_OFFLOAD default OFF -> 0 extra VRAM, Delta-KLD == 0.0
    CHECK(!strata::core::qsa_host_kv_offload_env_enabled());
    CHECK(!strata::core::qsa_host_kv_offload_env_enabled("0"));
    CHECK(strata::core::qsa_host_kv_offload_env_enabled("1"));
    const auto offload_cfg = strata::core::qsa_host_kv_offload_resolve_config();
    CHECK(!offload_cfg.enabled);
    CHECK(strata::core::qsa_host_kv_offload_expected_delta_kld(offload_cfg) == 0.0);
    {
        strata::core::QsaHostKvScratchSpec sspec;
        const auto sest = strata::core::estimate_qsa_host_kv_vram_scratch(sspec, offload_cfg.enabled);
        CHECK(sest.total_bytes == 0ULL);
        strata::core::QsaHostKvDmaSpec dspec;
        const auto dest = strata::core::estimate_qsa_host_kv_dma(dspec, offload_cfg.enabled);
        CHECK(dest.bytes_per_token == 0ULL);
    }

    // kv_grow_rules: STRATA_KV_GROW_REFILL_HETERO & STRATA_KV_GROW_HOLD default OFF
    CHECK(!strata::core::kv_grow_refill_hetero_enabled());
    CHECK(!strata::core::kv_grow_hold_enabled());
    const auto kvg_opt = strata::core::kv_grow_opt_in_from_env();
    CHECK(!kvg_opt.refill_hetero);
    CHECK(!kvg_opt.hold);

    // kv_1m_budget_planner: STRATA_KV_1M_PLANNER / STRATA_QSA_PHOTON / STRATA_QSA_INDEXER_INT8 default OFF
    CHECK(!kv1::kv_1m_budget_planner_enabled());
    CHECK(!kv1::qsa_photon_budget_enabled());
    CHECK(!kv1::qsa_indexer_int8_budget_enabled());
    CHECK(!kv1::qsa_indexer_int8_fp32_scale_enabled());
    CHECK(kv1::resolve_indexer_mode_from_env() == kv1::IndexerStorageMode::Fp32);
    CHECK(kv1::resolve_photon_mode_from_env() == kv1::PhotonResidualMode::Disabled);
    const auto def_plan = kv1::plan_qwen4_35b_from_env(262144);
    CHECK(def_plan.idx_mode == kv1::IndexerStorageMode::Fp32);
    CHECK(def_plan.photon_mode == kv1::PhotonResidualMode::Disabled);
    CHECK(def_plan.vram_photon_mib == 0.0);
    CHECK(def_plan.vram_indexer_savings_mib == 0.0);

    std::printf("[PASS] 1. Opt-in env defaults OFF & Delta-KLD = 0.0 invariant\n");
}

// ---------------------------------------------------------------------------
// 2. linux_mem_tune safe madvise/mlock budget guards (32 GB RAM ceiling)
// ---------------------------------------------------------------------------
void test_linux_mem_tune_guards() {
    namespace lmt = strata::platform::linux_mem_tune;

    CHECK(lmt::kDefaultHeadroomFloorBytes == 2560ULL * lmt::kMiB);
    CHECK(lmt::kQ51PleTableBytes == 15365245501ULL);

    // /proc/meminfo parser on a 32 GiB host
    const std::string meminfo_32g =
        "MemTotal:       33554432 kB\n"
        "MemFree:         8388608 kB\n"
        "MemAvailable:   20971520 kB\n";
    uint64_t avail = 0, total = 0;
    CHECK(lmt::parse_meminfo_text(meminfo_32g, avail, total));
    CHECK(total == 32ULL * lmt::kGiB);
    CHECK(avail == 20ULL * lmt::kGiB);

    // THP mode parser
    CHECK(lmt::parse_thp_enabled_text("always [madvise] never\n") == lmt::ThpMode::Madvise);
    CHECK(lmt::parse_thp_enabled_text("[always] madvise never\n") == lmt::ThpMode::Always);
    CHECK(lmt::parse_thp_enabled_text("always madvise [never]\n") == lmt::ThpMode::Never);
    CHECK(lmt::parse_thp_enabled_text("corrupt") == lmt::ThpMode::Unknown);

    // Page alignment helper
    {
        alignas(4096) uint8_t buf[8192] = {};
        const auto aligned = lmt::align_range_to_page(buf + 137, 5000, 4096ULL);
        CHECK(aligned.addr == buf);
        CHECK(aligned.length == 8192ULL);
        const auto bad = lmt::align_range_to_page(nullptr, 4096ULL, 4096ULL);
        CHECK(bad.addr == nullptr && bad.length == 0ULL);
    }

    lmt::LinuxMemTuneConfig cfg;
    cfg.enabled = true;
    cfg.headroom_floor_bytes = lmt::kDefaultHeadroomFloorBytes;
    cfg.allow_thp_madvise = true;

    // Guard A: Meminfo unavailable -> refused
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok = false;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        CHECK(plan.decision == lmt::TuneDecision::RefusedMeminfoUnavailable);
        CHECK(!plan.should_madvise_willneed && !plan.should_mlock);
    }

    // Guard B: 32 GiB RAM host with 16.0 GiB MemAvailable -> 16.0 - 2.5 = 13.5 GiB < 14.31 GiB PLE -> refused
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok          = true;
        env.mem_total_bytes     = 32ULL * lmt::kGiB;
        env.mem_available_bytes = 16ULL * lmt::kGiB;
        env.rlimit_ok           = true;
        env.rlimit_memlock_soft = lmt::kUnlimited;
        env.thp_mode            = lmt::ThpMode::Madvise;

        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        CHECK(plan.decision == lmt::TuneDecision::RefusedInsufficientHeadroom);
        CHECK(plan.max_safe_lock_bytes == (16ULL * lmt::kGiB - lmt::kDefaultHeadroomFloorBytes));
        CHECK(!plan.should_madvise_willneed);
        CHECK(!plan.should_madvise_hugepage);
        CHECK(!plan.should_mlock);
    }

    // Guard C: Exact boundary: MemAvailable = table_bytes + floor - 1 -> refused; + 0 -> allowed
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok          = true;
        env.mem_total_bytes     = 32ULL * lmt::kGiB;
        env.rlimit_ok           = true;
        env.rlimit_memlock_soft = lmt::kUnlimited;
        env.thp_mode            = lmt::ThpMode::Madvise;

        env.mem_available_bytes = lmt::kQ51PleTableBytes + lmt::kDefaultHeadroomFloorBytes - 1ULL;
        CHECK(lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg).decision ==
              lmt::TuneDecision::RefusedInsufficientHeadroom);

        env.mem_available_bytes = lmt::kQ51PleTableBytes + lmt::kDefaultHeadroomFloorBytes;
        const auto ok_plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        CHECK(ok_plan.decision == lmt::TuneDecision::ApplyWillneedAndMlock);
        CHECK(ok_plan.should_madvise_willneed);
        CHECK(ok_plan.should_madvise_hugepage);
        CHECK(ok_plan.should_mlock);
    }

    // Guard D: Headroom OK (20 GiB avail on 32 GiB host), but RLIMIT_MEMLOCK = 64 KiB -> WILLNEED only
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok          = true;
        env.mem_total_bytes     = 32ULL * lmt::kGiB;
        env.mem_available_bytes = 20ULL * lmt::kGiB;
        env.rlimit_ok           = true;
        env.rlimit_memlock_soft = 64ULL * lmt::kKiB;
        env.thp_mode            = lmt::ThpMode::Never;

        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        CHECK(plan.decision == lmt::TuneDecision::ApplyWillneedOnlyRlimitLow);
        CHECK(plan.should_madvise_willneed);
        CHECK(!plan.should_madvise_hugepage);  // THP is [never]
        CHECK(!plan.should_mlock);
    }

    // Guard E: Null mapping pointer rejected cleanly before syscalls
    {
        lmt::LinuxMemEnv env;
        env.meminfo_ok          = true;
        env.mem_total_bytes     = 32ULL * lmt::kGiB;
        env.mem_available_bytes = 20ULL * lmt::kGiB;
        env.rlimit_ok           = true;
        env.rlimit_memlock_soft = lmt::kUnlimited;
        const auto res = lmt::apply_ple_mem_tune_with_env(nullptr, lmt::kQ51PleTableBytes, env, cfg);
        CHECK(res.plan.decision == lmt::TuneDecision::InvalidRange);
        CHECK(!res.madvise_willneed_called && !res.mlock_called);
    }

    std::printf("[PASS] 2. linux_mem_tune safe madvise/mlock budget guards (32 GB RAM ceiling)\n");
}

// ---------------------------------------------------------------------------
// 3. qsa_photon_hip_wave32 Wave32 tile/residual host math accuracy
// ---------------------------------------------------------------------------
void test_qsa_photon_hip_wave32_math() {
    namespace ph = strata::kernels::photon_hip;

    // Arch & LDS budget invariants for RX 7800 XT (gfx1101)
    CHECK(ph::is_gfx1101_target("gfx1101"));
    CHECK(!ph::is_gfx1101_target("gfx1100"));
    CHECK(ph::is_photon_hip_wave32_arch_supported("gfx1101"));
    CHECK(!ph::is_photon_hip_wave32_arch_supported("gfx90a"));
    CHECK(ph::kDefaultGfx1101LdsPlan.fits_32k_budget());
    CHECK(ph::kDefaultGfx1101LdsPlan.min_workgroups_per_cu() >= 2u);

    // LDS bank-conflict verification: unpadded 256 stride -> 31 conflicts; padded 257 -> 0 conflicts
    {
        std::array<uint32_t, ph::kWave32Size> unpadded{};
        std::array<uint32_t, ph::kWave32Size> padded{};
        for (int lane = 0; lane < ph::kWave32Size; ++lane) {
            unpadded[static_cast<size_t>(lane)] = static_cast<uint32_t>(lane) * 256u;
            padded[static_cast<size_t>(lane)]   = ph::lds_padded_offset(static_cast<uint32_t>(lane), 0u, 256u);
        }
        CHECK(ph::count_wave32_lds_bank_conflicts(unpadded) == 31u);
        CHECK(ph::count_wave32_lds_bank_conflicts(padded) == 0u);
    }

    // Wave32 butterfly sum / max / argmax (with deterministic smallest-index tie-break & partial mask)
    {
        std::array<float, ph::kWave32Size> vals{};
        std::array<int, ph::kWave32Size>   idxs{};
        double expected_sum = 0.0;
        for (int l = 0; l < ph::kWave32Size; ++l) {
            vals[static_cast<size_t>(l)] = static_cast<float>((l % 7) - 2);
            idxs[static_cast<size_t>(l)] = 100 + l;
            expected_sum += static_cast<double>(vals[static_cast<size_t>(l)]);
        }
        const auto sum_out = ph::wave32_host_butterfly_sum(vals);
        const auto max_out = ph::wave32_host_butterfly_max(vals);
        const auto am_out  = ph::wave32_host_butterfly_argmax(vals, idxs);
        for (int l = 0; l < ph::kWave32Size; ++l) {
            CHECK_NEAR(sum_out[static_cast<size_t>(l)], expected_sum, 1e-5);
            CHECK_NEAR(max_out[static_cast<size_t>(l)], 4.0, 1e-6);
            // Value 4.0 occurs at l = 6, 13, 20, 27 -> smallest idx is 106
            CHECK(am_out[static_cast<size_t>(l)].idx == 106);
        }

        // Partial mask: only lanes 0..7 active
        const auto partial_sum = ph::wave32_host_butterfly_sum(vals, 0x000000FFu);
        double expected_part = 0.0;
        for (int l = 0; l < 8; ++l) expected_part += static_cast<double>(vals[static_cast<size_t>(l)]);
        CHECK_NEAR(partial_sum[0], expected_part, 1e-5);
    }

    // FP32 <-> FP16 round-trip accuracy
    {
        const float samples[] = {0.0f, -0.0f, 1.0f, -2.5f, 0.0625f, 123.5f, -0.000244140625f};
        for (float v : samples) {
            const float rt = ph::f16_bits_to_f32(ph::f32_to_f16_bits(v));
            CHECK_NEAR(rt, v, 1e-3);
        }
    }

    // Wave32 dot product vs FP64 reference
    {
        XorShift32 rng(42u);
        constexpr int kDim = ph::kPhotonHeadDim;
        std::vector<float> a(kDim), b(kDim);
        double ref_dot = 0.0;
        for (int d = 0; d < kDim; ++d) {
            a[static_cast<size_t>(d)] = rng.next_sym();
            b[static_cast<size_t>(d)] = rng.next_sym();
            ref_dot += static_cast<double>(a[static_cast<size_t>(d)]) * static_cast<double>(b[static_cast<size_t>(d)]);
        }
        const float w32_dot = ph::wave32_host_dot_f32(a.data(), b.data(), kDim);
        CHECK_NEAR(w32_dot, ref_dot, 1e-4);
    }

    // End-to-end Wave32 PHOTON-Hopfield residual pipeline:
    // 4 blocks (256 tokens), 2 KV heads, head_dim = 64; verify split-K invariance & exact coverage subtraction.
    {
        constexpr int kHeads = 2;
        constexpr int kHd    = 64;
        constexpr int kBlks  = 4;
        constexpr int kNKv   = kBlks * ph::kPhotonBlockTokens;  // 256

        XorShift32 rng(777u);
        std::vector<float> k_seq(static_cast<size_t>(kNKv * kHeads * kHd));
        std::vector<float> v_seq(static_cast<size_t>(kNKv * kHeads * kHd));
        for (int t = 0; t < kNKv; ++t) {
            const float cluster_sign = ((t % ph::kPhotonBlockTokens) < 32) ? 1.0f : -1.0f;
            for (int h = 0; h < kHeads; ++h) {
                for (int d = 0; d < kHd; ++d) {
                    const size_t off = (static_cast<size_t>(t) * kHeads + static_cast<size_t>(h)) * kHd + static_cast<size_t>(d);
                    k_seq[off] = 0.5f * cluster_sign + 0.1f * rng.next_sym();
                    v_seq[off] = 0.25f * static_cast<float>((t / ph::kPhotonBlockTokens) + 1) + 0.05f * rng.next_sym();
                }
            }
        }

        ph::QsaPhotonHipWave32Reference ref(kHeads, kHd, 16, false);
        CHECK(ref.sync_blocks(k_seq.data(), v_seq.data(), kNKv) == kBlks);
        CHECK(ref.built_blocks() == kBlks);
        // Incremental sync with same n_kv builds 0 new blocks
        CHECK(ref.sync_blocks(k_seq.data(), v_seq.data(), kNKv) == 0);

        std::vector<float> q(kHd, 0.2f);
        // Select all 64 cells of block 0 -> block 0 must be 100% subtracted from residual
        std::vector<int32_t> sel_blk0(static_cast<size_t>(ph::kPhotonBlockTokens));
        for (int i = 0; i < ph::kPhotonBlockTokens; ++i) sel_blk0[static_cast<size_t>(i)] = i;

        const auto cfg_s1  = ph::resolve_qsa_photon_hip_config(true, 1.0f, 64, "1", "gfx1101", 32, 1, false);
        const auto cfg_s32 = ph::resolve_qsa_photon_hip_config(true, 1.0f, 64, "1", "gfx1101", 32, 32, false);
        CHECK(cfg_s1.enabled && cfg_s32.enabled);

        const float scale = 1.0f / std::sqrt(static_cast<float>(kHd));
        const auto sp1  = ref.accumulate_residual_splits(q.data(), 0, kNKv, sel_blk0.data(), static_cast<int>(sel_blk0.size()), scale, cfg_s1);
        const auto sp32 = ref.accumulate_residual_splits(q.data(), 0, kNKv, sel_blk0.data(), static_cast<int>(sel_blk0.size()), scale, cfg_s32);

        // Block 0 is fully covered, so split 0 (which only owns block 0 when splits=32 and n_blks=4) must be empty
        CHECK(sp32[0].is_empty());
        CHECK(!sp32[1].is_empty());
        CHECK(!sp32[2].is_empty());
        CHECK(!sp32[3].is_empty());

        strata::core::QsaLsePartial qsa_chunk = strata::core::QsaLsePartial::empty(kHd);
        qsa_chunk.m = 0.5f;
        qsa_chunk.l = 1.5f;
        for (int d = 0; d < kHd; ++d) qsa_chunk.acc[static_cast<size_t>(d)] = 0.2f * static_cast<float>(d + 1);
        const std::vector<strata::core::QsaLsePartial> qsa_chunks{qsa_chunk};

        const auto out_s1  = ph::QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(qsa_chunks, sp1, kHd);
        const auto out_s32 = ph::QsaPhotonHipWave32Reference::merge_qsa_and_photon_splits_wave32(qsa_chunks, sp32, kHd);
        double max_diff = 0.0;
        for (int d = 0; d < kHd; ++d) {
            max_diff = std::max(max_diff, std::fabs(static_cast<double>(out_s1[static_cast<size_t>(d)]) -
                                                    static_cast<double>(out_s32[static_cast<size_t>(d)])));
        }
        CHECK(max_diff < 1e-5);
    }

    std::printf("[PASS] 3. qsa_photon_hip_wave32 Wave32 tile/residual host math accuracy\n");
}

// ---------------------------------------------------------------------------
// 4. qsa_indexer_int8 quantization/scoring monotonicity & rigorous bounds
// ---------------------------------------------------------------------------
void test_qsa_indexer_int8_bounds_and_monotonicity() {
    namespace ix = strata::kernels::qsa_idx8;

    // Memory footprint invariants (10 QSA layers)
    const int64_t blks_256k = ix::idx_pooled_blocks_for_ctx(262144);
    const int64_t blks_1m   = ix::idx_pooled_blocks_for_ctx(1048576);
    CHECK(blks_256k == 65536);
    CHECK(blks_1m == 262144);
    CHECK_NEAR(static_cast<double>(ix::idx_pooled_fp32_bytes(10, blks_256k)) / (1024.0 * 1024.0), 320.0, 1e-9);
    CHECK_NEAR(static_cast<double>(ix::idx_pooled_int8_bytes(10, blks_256k, true)) / (1024.0 * 1024.0), 81.25, 1e-9);
    CHECK_NEAR(static_cast<double>(ix::idx_pooled_vram_saved_bytes(10, blks_256k, true)) / (1024.0 * 1024.0), 238.75, 1e-9);
    CHECK_NEAR(static_cast<double>(ix::idx_pooled_vram_saved_bytes(10, blks_1m, true)) / (1024.0 * 1024.0), 955.0, 1e-9);

    // Ceiling FP16 scale invariant: fp16_to_fp32(fp32_to_fp16_ceil_nonneg(x)) >= x
    {
        const float test_scales[] = {1e-7f, 6.103515625e-5f, 0.0012345f, 0.3333333f, 12.3456f, 65500.0f};
        for (float x : test_scales) {
            const uint16_t h = ix::fp32_to_fp16_ceil_nonneg(x);
            const float up   = ix::fp16_to_fp32(h);
            CHECK(std::isfinite(up) && up >= x);
            CHECK(up >= ix::kFp16MinNormalValue);
        }
        CHECK(ix::fp32_to_fp16_ceil_nonneg(70000.0f) == ix::kFp16PosInfBits);
        CHECK(ix::fp32_to_fp16_ceil_nonneg(std::numeric_limits<float>::quiet_NaN()) == ix::kFp16PosInfBits);
        CHECK(ix::fp32_to_fp16_ceil_nonneg(0.0f) == 0u);
    }

    // order_key_f32 strict monotonicity & edge cases
    {
        const float ordered[] = {-100.0f, -1.5f, -1e-6f, 0.0f, 1e-6f, 1.5f, 100.0f};
        for (size_t i = 1; i < sizeof(ordered) / sizeof(ordered[0]); ++i) {
            CHECK(ix::order_key_f32(ordered[i - 1]) < ix::order_key_f32(ordered[i]));
        }
        CHECK(ix::order_key_f32(-0.0f) == ix::order_key_f32(0.0f));
        CHECK(ix::order_key_f32(std::numeric_limits<float>::quiet_NaN()) == 0u);
    }

    // Scoring monotonicity under positive scaling + rigorous per-block error enclosure
    XorShift32 rng(2026u);
    std::vector<float> q_idx(static_cast<size_t>(ix::kIdxHeads * ix::kIdxDim));
    for (float& v : q_idx) v = rng.next_sym();
    const float q_coeff = ix::query_error_coeff(q_idx.data());
    CHECK(std::isfinite(q_coeff) && q_coeff > 0.0f);

    {
        std::vector<float> base_k(ix::kIdxDim);
        for (int d = 0; d < ix::kIdxDim; ++d) {
            // Align with head 0 so dot product is strictly positive
            base_k[static_cast<size_t>(d)] = q_idx[static_cast<size_t>(d)] * 0.5f;
        }
        float prev_fp32 = -1.0f;
        float prev_int8 = -1.0f;
        const float scales[] = {0.25f, 0.5f, 1.0f, 2.0f, 4.0f};
        for (float mult : scales) {
            std::vector<float> scaled_k(ix::kIdxDim);
            for (int d = 0; d < ix::kIdxDim; ++d) scaled_k[static_cast<size_t>(d)] = base_k[static_cast<size_t>(d)] * mult;
            ix::QsaIdxBlockInt8Fp16 blk16{};
            ix::quantize_idx_block_int8_fp16(scaled_k.data(), blk16);
            const float s_fp32 = ix::score_idx_block_fp32(q_idx.data(), scaled_k.data());
            const float s_int8 = ix::score_idx_block_int8(q_idx.data(), blk16);
            CHECK(s_fp32 > prev_fp32);
            CHECK(s_int8 > prev_int8);
            prev_fp32 = s_fp32;
            prev_int8 = s_int8;
        }
    }

    // Two-pass exact Top-K parity across 512 blocks (normal + zero + subnormal + NaN sentinel)
    {
        constexpr int64_t kBlocks = 512;
        constexpr int64_t kTopK   = 32;
        std::vector<float> pooled(static_cast<size_t>(kBlocks * ix::kIdxDim), 0.0f);
        for (int64_t b = 0; b < kBlocks; ++b) {
            float* row = pooled.data() + b * ix::kIdxDim;
            if (b == 5) {
                // All-zero block
                continue;
            } else if (b == 11) {
                // Tiny subnormal-scale block
                for (int d = 0; d < ix::kIdxDim; ++d) row[d] = 1e-6f * rng.next_sym();
            } else if (b == 17) {
                // Non-finite sentinel block -> must force Pass 2 rescore without crashing
                for (int d = 0; d < ix::kIdxDim; ++d) row[d] = 0.2f * rng.next_sym();
                row[3] = std::numeric_limits<float>::quiet_NaN();
            } else {
                const float amp = (b < 40) ? 2.5f : 0.4f;
                for (int d = 0; d < ix::kIdxDim; ++d) row[d] = amp * rng.next_sym();
            }
        }

        std::vector<ix::QsaIdxBlockInt8Fp16> blk16(static_cast<size_t>(kBlocks));
        std::vector<ix::QsaIdxBlockInt8Fp32> blk32(static_cast<size_t>(kBlocks));
        ix::quantize_idx_pooled_int8_fp16(pooled.data(), kBlocks, blk16.data());
        ix::quantize_idx_pooled_int8_fp32(pooled.data(), kBlocks, blk32.data());

        // Check rigorous error-bound enclosure on every finite block
        for (int64_t b = 0; b < kBlocks; ++b) {
            if (b == 17) {
                CHECK(!std::isfinite(ix::block_scale(blk16[static_cast<size_t>(b)])));
                CHECK(!std::isfinite(ix::block_scale(blk32[static_cast<size_t>(b)])));
                continue;
            }
            const float* row = pooled.data() + b * ix::kIdxDim;
            const float s_fp32 = ix::score_idx_block_fp32(q_idx.data(), row);

            const float s_i16  = ix::score_idx_block_int8(q_idx.data(), blk16[static_cast<size_t>(b)]);
            const float sc16   = ix::block_scale(blk16[static_cast<size_t>(b)]);
            const float eps16  = q_coeff * sc16 + 1e-5f * (1.0f + std::fabs(s_i16));
            CHECK(std::fabs(s_fp32 - s_i16) <= eps16);

            const float s_i32  = ix::score_idx_block_int8(q_idx.data(), blk32[static_cast<size_t>(b)]);
            const float sc32   = ix::block_scale(blk32[static_cast<size_t>(b)]);
            const float eps32  = q_coeff * sc32 + 1e-5f * (1.0f + std::fabs(s_i32));
            CHECK(std::fabs(s_fp32 - s_i32) <= eps32);
        }

        std::vector<int32_t> ref_ids;
        std::vector<float>   ref_scores;
        ix::select_topk_blocks_fp32_ref(pooled.data(), q_idx.data(), kBlocks, kTopK, ref_ids, &ref_scores);

        const auto res16 = ix::select_topk_blocks_two_pass_int8(
            blk16.data(), pooled.data(), q_idx.data(), kBlocks, kTopK, 32, true);
        const auto res32 = ix::select_topk_blocks_two_pass_int8(
            blk32.data(), pooled.data(), q_idx.data(), kBlocks, kTopK, 32, true);

        CHECK(res16.block_ids == ref_ids);
        CHECK(res16.scores == ref_scores);
        CHECK(res16.stats.candidates_rescored < kBlocks);

        CHECK(res32.block_ids == ref_ids);
        CHECK(res32.scores == ref_scores);
        CHECK(res32.stats.candidates_rescored < kBlocks);
    }

    std::printf("[PASS] 4. qsa_indexer_int8 quantization/scoring monotonicity & rigorous bounds\n");
}

// ---------------------------------------------------------------------------
// 5. kv_grow_rules hold/hetero refill rules under 256K & 512K budgets
// ---------------------------------------------------------------------------
void test_kv_grow_rules_256k_512k() {
    using namespace strata::core;

    constexpr int64_t kStep = 16384;
    constexpr int64_t k256K = 262144;
    constexpr int64_t k512K = 524288;

    // Step alignment & clamping for 256K and 512K
    CHECK(kv_grow_target(1, kStep, k256K) == kStep);
    CHECK(kv_grow_target(250000, kStep, k256K) == k256K);
    CHECK(kv_grow_target(300000, kStep, k256K) == k256K);
    CHECK(kv_grow_target(500000, kStep, k512K) == 507904);
    CHECK(kv_grow_target(510000, kStep, k512K) == k512K);
    CHECK(kv_grow_target(600000, kStep, k512K) == k512K);

    // Band planning: lowers lo toward floor first, then retreats top up to top_cap
    {
        const int64_t slots = 100, floor = 20, top_init = 70, min_loan = 10;
        CHECK(kv_grow_top_cap(slots, top_init, floor, floor, min_loan, false) == top_init);
        CHECK(kv_grow_top_cap(slots, top_init, floor, floor, min_loan, true) == 90);

        auto freeable = [](int64_t lo, int64_t top) -> int64_t {
            // 1 chunk per 4 slots
            return (top > lo) ? ((top - lo) / 4) : 0;
        };
        // Need 5 chunks (20 slots): taken solely from [floor, top_init) -> lo = 50, top = 70
        const KvGrowBand b1 = kv_grow_plan_band(70, 70, slots, floor, min_loan, true, 5, 0, freeable);
        CHECK(b1.lo == 50 && b1.top == 70);
        // Need 15 chunks (60 slots): exhausts [20, 70) (50 slots) + retreats top by 10 -> [20, 80)
        const KvGrowBand b2 = kv_grow_plan_band(70, 70, slots, floor, min_loan, true, 15, 0, freeable);
        CHECK(b2.lo == 20 && b2.top == 80);
    }

    // Issue #1128 hold rule under 256K budget
    {
        // Current = 256K, short request = 4K, parked conversation = 220K
        const auto off_256k = kv_grow_trim_target(4096, k256K, kStep, 20, 70, /*hold=*/false, 220000, 256, k256K);
        CHECK(off_256k.target_cells == kStep);
        CHECK(off_256k.should_trim);

        const auto on_256k = kv_grow_trim_target(4096, k256K, kStep, 20, 70, /*hold=*/true, 220000, 256, k256K);
        // 220000 + 256 = 220256 -> step-aligned to 14 * 16384 = 229376; 262144 >= 229376 + 32768 -> should_trim
        CHECK(on_256k.target_cells == 229376);
        CHECK(on_256k.should_trim);

        // Parked = 240K -> target = 245760; 262144 < 245760 + 32768 -> must HOLD (no trim)
        const auto hold_256k = kv_grow_trim_target(4096, k256K, kStep, 20, 70, /*hold=*/true, 240000, 256, k256K);
        CHECK(hold_256k.target_cells == 245760);
        CHECK(!hold_256k.should_trim);
    }

    // Issue #1128 hold rule under 512K budget
    {
        // Parked = 490K -> 490256 -> 30 * 16384 = 491520; 524288 >= 491520 + 32768 (524288) -> exact trim boundary
        const auto edge_512k = kv_grow_trim_target(4096, k512K, kStep, 10, 80, /*hold=*/true, 490000, 256, k512K);
        CHECK(edge_512k.target_cells == 491520);
        CHECK(edge_512k.should_trim);

        // Parked = 500K -> 500256 -> 31 * 16384 = 507904; 524288 < 507904 + 32768 -> HOLD
        const auto hold_512k = kv_grow_trim_target(4096, k512K, kStep, 10, 80, /*hold=*/true, 500000, 256, k512K);
        CHECK(hold_512k.target_cells == 507904);
        CHECK(!hold_512k.should_trim);
    }

    // PR #8212 heterogeneous refill & D2D move-undo
    {
        // 6 slots: front slots 0, 1 have 2 MiB room; tail slots 2, 3, 4, 5 have 4 MiB room.
        const uint64_t rooms[6] = {200, 200, 400, 400, 400, 400};
        // 6 experts: exp 0 (200B, currently in tail slot 4 via prior move from src 0),
        //            exp 1 (400B, evicted), exp 2 (200B, evicted), exp 3 (400B, evicted).
        const uint64_t blobs[6] = {200, 400, 200, 400, 200, 400};
        std::vector<int32_t> host_res = {4, -1, -1, -1, 2, 3};
        std::vector<KvGrowMove> moves = {{0, 0, 4}};
        // Profile wants large exp 1 (400B) first, then small exp 2 (200B)
        std::vector<int32_t> profile = {1, 2, 3};

        auto slot_room = [&](int32_t s) -> uint64_t { return rooms[static_cast<size_t>(s)]; };
        auto exp_bytes = [&](int32_t e) -> uint64_t { return blobs[static_cast<size_t>(e)]; };

        // Legacy OFF: no undo moves, slot 0 (200B) skips large exp 1 (400B) and takes exp 2 (200B),
        // slot 1 (200B) cannot take exp 3 (400B) -> only 1 fill, exp 1 remains evicted.
        const auto leg = kv_trim_plan_refill(0, 2, 2, 6, moves, host_res, profile, slot_room, exp_bytes, /*hetero=*/false);
        CHECK(leg.undo_moves.empty());
        CHECK(leg.kept_moves.size() == 1);
        CHECK(leg.fills.size() == 1);
        CHECK(leg.fills[0].expert == 2 && leg.fills[0].slot == 0);

        // Hetero ON: restores exp 0 (200B) from tail slot 4 (400B) -> front slot 0 (200B),
        // reopening tail slot 4 (400B). Refill slots sorted ascending room: [1 (200B), 4 (400B)].
        // Slot 1 gets exp 2 (200B); reopened slot 4 gets exp 1 (400B) -> 2 fills, zero head-of-line stall!
        const auto het = kv_trim_plan_refill(0, 2, 2, 6, moves, host_res, profile, slot_room, exp_bytes, /*hetero=*/true);
        CHECK(het.undo_moves.size() == 1);
        CHECK(het.undo_moves[0].expert == 0 && het.undo_moves[0].src == 0 && het.undo_moves[0].dst == 4);
        CHECK(het.kept_moves.empty());
        CHECK(het.refill_slots.size() == 2);
        CHECK(het.refill_slots[0] == 1 && het.refill_slots[1] == 4);
        CHECK(het.fills.size() == 2);
        CHECK(het.fills[0].expert == 2 && het.fills[0].slot == 1);
        CHECK(het.fills[1].expert == 1 && het.fills[1].slot == 4);
    }

    // Cold victim picker skips small cork at cold.back() and picks coldest fitting slot
    {
        const KvColdCandidate cold[3] = {
            {5.0f, 10, 2, 400},
            {2.0f, 11, 3, 400},
            {1.0f, 12, 4, 200},  // coldest, but too small for 400B expert
        };
        CHECK(kv_ensure_pick_cold_victim(cold, 3, 6.0f, 400) == 1);
        CHECK(kv_ensure_pick_cold_victim(cold, 3, 1.5f, 400) == -1);
    }

    // Edge cases: step <= 0 in kv_grow_trim_target
    {
        const auto zero_step = kv_grow_trim_target(4096, k256K, 0, 20, 70, /*hold=*/true, 100000, 256, k256K);
        CHECK(!zero_step.should_trim && zero_step.target_cells == k256K);
        const auto neg_step = kv_grow_trim_target(4096, k256K, -16384, 20, 70, /*hold=*/true, 100000, 256, k256K);
        CHECK(!neg_step.should_trim && neg_step.target_cells == k256K);
    }

    // Adaptive arming guards
    CHECK(!kv_grow_may_evict_experts(true, true, true, false, false));
    CHECK(kv_grow_may_evict_experts(true, true, true, false, true));
    CHECK(!kv_grow_should_run_adapt(true, true, true));
    CHECK(kv_grow_should_run_adapt(true, false, true));
    CHECK(!kv_grow_should_save_profile(true, true, false, true));
    CHECK(kv_grow_should_save_profile(true, true, true, true));

    std::printf("[PASS] 5. kv_grow_rules hold/hetero refill rules under 256K & 512K budgets\n");
}

// ---------------------------------------------------------------------------
// 6. kv_1m_budget_planner & qsa_host_kv_offload 16 GB VRAM + 32 GB RAM 0-SSD invariants
// ---------------------------------------------------------------------------
void test_kv_1m_budget_planner_and_host_offload_invariants() {
    namespace kv1 = strata::core::kv1m;

    // 256K VRAM-fast preset on Linux (15.5 GiB VRAM / 28 GiB usable RAM) & Win11 (14.5 GiB / 25.5 GiB / 12 GiB pinned)
    for (kv1::HostOsTarget os : {kv1::HostOsTarget::Linux, kv1::HostOsTarget::Win11}) {
        const auto p256 = kv1::plan_rx7800xt_256k_vram_fast(os);
        CHECK(p256.ctx_tokens == 262144);
        CHECK(p256.feasible);
        CHECK(p256.zero_ssd);
        CHECK(p256.nvme_spill_mib == 0.0);
        CHECK(p256.nvme_spill_experts == 0u);
        CHECK(!p256.kv_streamed_from_host);
        CHECK(p256.vram_within_safe_cap);
        CHECK(p256.ram_within_usable_cap);
        CHECK(p256.wddm_pinned_within_cap);

        // Wave T5 PHOTON (+241.25 MiB) + INT8 Indexer (-238.75 MiB) = +2.50 MiB net delta at 256K
        CHECK_NEAR(p256.vram_photon_mib, kv1::kPhoton256kQ4LiteVramMib, 0.01);
        CHECK_NEAR(p256.vram_indexer_savings_mib, -kv1::kIndexerInt8256kQ4LiteVramDeltaMib, 1e-6);
        CHECK_NEAR(p256.vram_photon_indexer_net_delta_mib, kv1::kPhotonPlusInt8256kQ4LiteNetDeltaMib, 0.01);
    }

    // 512K Zero-SSD preset on Linux & Win11
    for (kv1::HostOsTarget os : {kv1::HostOsTarget::Linux, kv1::HostOsTarget::Win11}) {
        const auto p512 = kv1::plan_rx7800xt_512k_zero_ssd(os);
        CHECK(p512.ctx_tokens == 524288);
        CHECK(p512.feasible);
        CHECK(p512.zero_ssd);
        CHECK(p512.nvme_spill_mib == 0.0);
        CHECK(p512.nvme_spill_experts == 0u);
        CHECK(p512.kv_streamed_from_host);
        CHECK(p512.vram_within_safe_cap);
        CHECK(p512.ram_within_usable_cap);
        CHECK(p512.wddm_pinned_within_cap);
        CHECK(p512.wddm_pinned_host_kv_mib == 0.0);
        CHECK(p512.wddm_pinned_transfer_ring_mib == kv1::kTransferRingPinnedMib);
        if (os == kv1::HostOsTarget::Win11) {
            CHECK(p512.vram_total_used_mib <= kv1::kRx7800XtWin11SafeHipCapMib + 1e-6);
            CHECK(p512.wddm_pinned_total_mib <= kv1::kWddmPinnedCapMib + 1e-6);
        } else {
            CHECK(p512.vram_total_used_mib <= kv1::kRx7800XtLinuxSafeHipCapMib + 1e-6);
        }
    }

    // Qwen4-27B Dense 256K & 512K 0-SSD invariants on Linux & Win11
    for (kv1::HostOsTarget os : {kv1::HostOsTarget::Linux, kv1::HostOsTarget::Win11}) {
        const auto hw = kv1::make_rx7800xt_profile(os, kv1::PhotonResidualMode::ResidualOnly);
        for (int64_t ctx : {int64_t{262144}, int64_t{524288}}) {
            const auto dplan = kv1::plan_qwen4_27b_dense_budget(
                ctx, kv1::KvQuantFormat::OctaveK3V4, kv1::DrafterMode::None,
                kv1::IndexerStorageMode::Int8Fp16Scale, kv1::KvPlacementPolicy::AutoStreamOnOverflow, hw);
            CHECK(dplan.feasible);
            CHECK(dplan.zero_ssd);
            CHECK(dplan.nvme_spill_layers == 0u);
            CHECK(dplan.vram_within_safe_cap);
            CHECK(dplan.ram_within_usable_cap);
            CHECK(dplan.wddm_pinned_within_cap);
        }
    }

    // qsa_host_kv_offload: 3.19 MiB scratch, 0.67 ms/tok DMA, compact_selected_blocks, 512K 0-SSD safety
    {
        using namespace strata::core;

        QsaHostKvScratchSpec sspec;
        const auto scratch = estimate_qsa_host_kv_vram_scratch(sspec, true);
        CHECK(scratch.max_blocks_per_buffer == 513ULL);
        CHECK(scratch.total_blocks == 1026ULL);
        CHECK(scratch.total_bytes == 3348864ULL);
        CHECK_NEAR(scratch.total_mib, 3.1937255859375, 1e-4);

        QsaHostKvDmaSpec dspec;
        const auto dma = estimate_qsa_host_kv_dma(dspec, true);
        CHECK(dma.bytes_per_token == 16744320ULL);
        CHECK_NEAR(dma.raw_dma_ms_per_token, 0.6697728, 1e-4);
        CHECK(dma.dma_ceiling_tok_per_sec > 1400.0);

        // Ascending & unsorted cell compaction round-trip invariant
        const std::vector<int32_t> asc_cells = {-1, 8, 9, 11, 12, 13, 40, 43};
        const auto comp_asc = compact_selected_blocks(asc_cells, 4, 513);
        CHECK(comp_asc.input_was_ascending);
        CHECK(comp_asc.invalid_cell_count == 1);
        CHECK(comp_asc.valid_cell_count == 7);
        CHECK(comp_asc.unique_block_ids == std::vector<int32_t>({2, 3, 10}));
        CHECK(comp_asc.dma_runs.size() == 2);  // [2..3] coalesced + [10]
        for (size_t i = 0; i < asc_cells.size(); ++i) {
            if (asc_cells[i] < 0) {
                CHECK(comp_asc.remapped_cells[i] == -1);
            } else {
                const int32_t lc = comp_asc.remapped_cells[i];
                CHECK(comp_asc.unique_block_ids[static_cast<size_t>(lc / 4)] * 4 + (lc % 4) == asc_cells[i]);
            }
        }

        const std::vector<int32_t> uns_cells = {43, 12, 8, 40, 9, -1};
        const auto comp_uns = compact_selected_blocks(uns_cells, 4, 513);
        CHECK(!comp_uns.input_was_ascending);
        CHECK(comp_uns.unique_block_ids == std::vector<int32_t>({2, 3, 10}));
        for (size_t i = 0; i < uns_cells.size(); ++i) {
            if (uns_cells[i] < 0) {
                CHECK(comp_uns.remapped_cells[i] == -1);
            } else {
                const int32_t lc = comp_uns.remapped_cells[i];
                CHECK(comp_uns.unique_block_ids[static_cast<size_t>(lc / 4)] * 4 + (lc % 4) == uns_cells[i]);
            }
        }

        // 512K K8V4 32 GB RAM 0-SSD safety verifier
        const auto spec512 = qsa_host_kv_rx7800xt_32gb_512k_spec(QsaHostKvFormat::K8V4);
        const auto verdict512 = verify_qsa_host_kv_zero_ssd_safety(spec512, true);
        CHECK(verdict512.zero_ssd_safe);
        CHECK(verdict512.host_ram_fits);
        CHECK(verdict512.vram_scratch_fits);
        CHECK(verdict512.pinned_cap_ok);
        CHECK(verdict512.ssd_spill_bytes == 0ULL);
    }

    std::printf("[PASS] 6. kv_1m_budget_planner & qsa_host_kv_offload 16 GB VRAM + 32 GB RAM 0-SSD invariants\n");
}

}  // namespace

int main() {
    test_opt_in_env_defaults_off_and_zero_delta_kld();
    test_linux_mem_tune_guards();
    test_qsa_photon_hip_wave32_math();
    test_qsa_indexer_int8_bounds_and_monotonicity();
    test_kv_grow_rules_256k_512k();
    test_kv_1m_budget_planner_and_host_offload_invariants();

    if (g_failures != 0) {
        std::fprintf(stderr, "WAVE_VW_REGRESSION_TEST FAILED: %d/%d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("WAVE_VW_REGRESSION_TEST PASS: %d/%d checks passed\n", g_checks, g_checks);
    return 0;
}
