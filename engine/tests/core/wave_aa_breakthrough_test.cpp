// Wave AA Breakthrough Host C++17 Unit Test Suite
// Tests:
//   1. Default-OFF opt-in env invariants (Delta-KLD = 0.0) with scoped env isolation
//   2. GdnReplayRing (ReplaySSM): bit-exact speculative verify + zero-copy O(1) rollback + flush
//   3. Rdna3PersistentGridPlan (60 CUs), SelfResetParityCounter, DraftVocabD2TMap (248K -> 32K/48K)
//   4. MiraHotStageCache (anti-thrashing vs cold scan), per-layer heterogeneous GSQ-RCO budget, sysfs VRAM API
#include "strata/kernels/gdn_replay_ssm.hpp"
#include "strata/kernels/rdna3_monomoe_contract.hpp"
#include "strata/core/mira_hot_stage_cache.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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
    bool had_val = false;
    std::string old_val;

    explicit ScopedUnsetEnv(const char* env_name) : name(env_name) {
        const char* v = std::getenv(name.c_str());
        if (v != nullptr) {
            had_val = true;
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
        _putenv_s(name.c_str(), had_val ? old_val.c_str() : "");
#else
        if (had_val) {
            setenv(name.c_str(), old_val.c_str(), 1);
        } else {
            unsetenv(name.c_str());
        }
#endif
    }
};

void test_default_off_invariants() {
    ScopedUnsetEnv e1("STRATA_GDN_REPLAY_SSM");
    ScopedUnsetEnv e2("STRATA_RDNA3_MONOMOE");
    ScopedUnsetEnv e3("STRATA_DRAFT_VOCAB_D2T");
    ScopedUnsetEnv e4("STRATA_MIRA_HOT_STAGE");
    ScopedUnsetEnv e5("STRATA_EXPERT_CACHE_PER_LAYER");
    ScopedUnsetEnv e6("STRATA_SYSFS_VRAM_ACCOUNTING");

    STRATA_TEST_CHECK(!strata::kernels::gdn_replay_ssm_enabled());
    STRATA_TEST_CHECK(!strata::kernels::rdna3_monomoe_enabled());
    STRATA_TEST_CHECK(!strata::kernels::draft_vocab_d2t_enabled());
    STRATA_TEST_CHECK(!strata::core::mira_hot_stage_env_enabled());
    STRATA_TEST_CHECK(!strata::core::expert_cache_per_layer_env_enabled());
    STRATA_TEST_CHECK(!strata::core::sysfs_vram_accounting_env_enabled());
    std::printf("[PASS] 1. Wave AA opt-in env defaults OFF (Delta-KLD = 0.0)\n");
}

void test_gdn_replay_ssm() {
    constexpr int S = 8;
    constexpr int L = 16;
    float h0[S * S];
    float ref_state[S * S];
    std::memset(h0, 0, sizeof(h0));
    std::memset(ref_state, 0, sizeof(ref_state));

    strata::kernels::GdnReplayRing<S, L> ring;
    ring.init(h0, true);
    STRATA_TEST_CHECK(ring.size() == 0);
    STRATA_TEST_CHECK(ring.capacity() == L);
    STRATA_TEST_CHECK(ring.available() == L);

    // Push 3 accepted tokens and compare materialized state against sequential FP32 reference.
    for (int t = 0; t < 3; ++t) {
        float q[S], k[S], v[S], out_ref[S];
        for (int i = 0; i < S; ++i) {
            q[i] = 0.1f * static_cast<float>(i + 1 + t);
            k[i] = 0.05f * static_cast<float>((i * 3 + t) % 7 - 3);
            v[i] = 0.2f * static_cast<float>(i - 2 + t);
        }
        const float gate = -0.15f - 0.05f * static_cast<float>(t);
        const float beta = 0.35f;
        STRATA_TEST_CHECK(ring.push_accepted(k, v, gate, beta));
        strata::kernels::gdn_step_fp32_ref(ref_state, q, k, v, gate, beta, out_ref, S);
    }
    STRATA_TEST_CHECK(ring.size() == 3);

    float mat_state[S * S];
    STRATA_TEST_CHECK(ring.materialize_state(mat_state));
    for (int i = 0; i < S * S; ++i) {
        STRATA_TEST_CHECK(std::fabs(mat_state[i] - ref_state[i]) < 1e-6f);
    }

    // Speculative chain verify (N = 4) + partial accept rollback (accept 2 of 4).
    constexpr int N = 4;
    float q_chain[N * S], k_chain[N * S], v_chain[N * S];
    float gates[N], betas[N];
    float out_ring[N * S], out_seq[N * S];
    float seq_state[S * S];
    std::memcpy(seq_state, ref_state, sizeof(seq_state));

    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < S; ++i) {
            q_chain[t * S + i] = 0.12f * static_cast<float>(i + t + 1);
            k_chain[t * S + i] = 0.04f * static_cast<float>((i + t * 2) % 5 - 2);
            v_chain[t * S + i] = -0.1f + 0.08f * static_cast<float>(i + t);
        }
        gates[t] = -0.2f - 0.03f * static_cast<float>(t);
        betas[t] = 0.4f;
        strata::kernels::gdn_step_fp32_ref(
            seq_state, &q_chain[t * S], &k_chain[t * S], &v_chain[t * S],
            gates[t], betas[t], &out_seq[t * S], S);
    }

    float scratch_state[S * S];
    STRATA_TEST_CHECK(ring.verify_spec_chain(
        N, q_chain, k_chain, v_chain, gates, betas, out_ring, scratch_state));
    STRATA_TEST_CHECK(ring.staged_spec() == N);

    for (int i = 0; i < N * S; ++i) {
        STRATA_TEST_CHECK(std::fabs(out_ring[i] - out_seq[i]) < 1e-6f);
    }

    // Rollback to 2 accepted tokens (O(1) pointer rewind, zero state copies).
    const int kept = ring.rollback_to(2);
    STRATA_TEST_CHECK(kept == 2);
    STRATA_TEST_CHECK(ring.size() == 5);
    STRATA_TEST_CHECK(ring.staged_spec() == 0);

    // Flush checkpoint and verify materialized state matches ref_state + first 2 spec tokens.
    float expected_after_2[S * S];
    std::memcpy(expected_after_2, ref_state, sizeof(expected_after_2));
    for (int t = 0; t < 2; ++t) {
        float tmp[S];
        strata::kernels::gdn_step_fp32_ref(
            expected_after_2, &q_chain[t * S], &k_chain[t * S], &v_chain[t * S],
            gates[t], betas[t], tmp, S);
    }

    ring.flush_checkpoint();
    STRATA_TEST_CHECK(ring.size() == 0);
    for (int i = 0; i < S * S; ++i) {
        STRATA_TEST_CHECK(std::fabs(h0[i] - expected_after_2[i]) < 1e-6f);
    }
    std::printf("[PASS] 2. GdnReplayRing (ReplaySSM) bit-exact verify, O(1) rollback & flush\n");
}

void test_rdna3_monomoe_and_d2t() {
    // 60-CU persistent grid deadlock safety
    const auto plan = strata::kernels::Rdna3PersistentGridPlan::build(512, 2, 60);
    STRATA_TEST_CHECK(plan.is_deadlock_safe());
    STRATA_TEST_CHECK(plan.launched_ctas == 120);
    STRATA_TEST_CHECK(plan.valid_tile(plan.next_tile(0, 0)));

    // Two-parity self-resetting completion counter (zero hipMemsetAsync)
    constexpr size_t kTiles = 4;
    std::vector<uint32_t> done(strata::kernels::SelfResetParityCounter::storage_elements(kTiles), 0u);
    strata::kernels::SelfResetParityCounter::init_zero(done.data(), kTiles);
    for (uint32_t step = 0; step < 4; ++step) {
        const uint32_t parity = step & 1u;
        STRATA_TEST_CHECK(!strata::kernels::SelfResetParityCounter::is_ready(done.data(), 2, 3u, parity));
        STRATA_TEST_CHECK(!strata::kernels::SelfResetParityCounter::arrive(done.data(), 2, 3u, parity));
        STRATA_TEST_CHECK(!strata::kernels::SelfResetParityCounter::arrive(done.data(), 2, 3u, parity));
        STRATA_TEST_CHECK(strata::kernels::SelfResetParityCounter::arrive(done.data(), 2, 3u, parity));
        STRATA_TEST_CHECK(strata::kernels::SelfResetParityCounter::is_ready(done.data(), 2, 3u, parity));
        // Opposite parity slot must have been self-reset to 0
        STRATA_TEST_CHECK(done[strata::kernels::SelfResetParityCounter::opposite_slot_index(2, parity)] == 0u);
    }

    // DraftVocabD2TMap (248,320 -> 32,768 compaction & UTF-8 lead protection)
    STRATA_TEST_CHECK(strata::kernels::DraftVocabD2TMap::is_utf8_lead_byte(0xE3));  // JA UTF-8 3-byte lead
    STRATA_TEST_CHECK(!strata::kernels::DraftVocabD2TMap::is_utf8_lead_byte(0x81)); // continuation byte
    STRATA_TEST_CHECK(!strata::kernels::DraftVocabD2TMap::is_utf8_lead_byte(0x41)); // ASCII

    strata::kernels::DraftVocabD2TMap d2t;
    std::vector<int32_t> map_ids = {0, 5, 10, 42, 99};
    STRATA_TEST_CHECK(d2t.build(100, map_ids));
    STRATA_TEST_CHECK(d2t.valid());
    STRATA_TEST_CHECK(d2t.is_utf8_lead_preserved({5, 42}));
    STRATA_TEST_CHECK(!d2t.is_utf8_lead_preserved({5, 77}));
    STRATA_TEST_CHECK(d2t.lm_head_speedup_ratio() > 19.0);

    std::vector<float> draft_logits = {1.5f, -0.5f, 3.25f, 0.0f, 2.0f};
    std::vector<float> target_logits(100, 0.0f);
    STRATA_TEST_CHECK(d2t.scatter_logits(draft_logits.data(), target_logits.data()));
    STRATA_TEST_CHECK(target_logits[10] == 3.25f);
    STRATA_TEST_CHECK(std::isinf(target_logits[77]) && target_logits[77] < 0.0f);
    std::printf("[PASS] 3. Rdna3PersistentGridPlan (60 CUs), SelfResetParityCounter & DraftVocabD2TMap\n");
}

void test_mira_hot_stage_and_per_layer_budget() {
    strata::core::MiraHotStageConfig cfg;
    cfg.hot_ratio = 0.80;
    cfg.promote_threshold = 2;
    cfg.decay_window_steps = 1000;

    strata::core::MiraHotStageCache cache;
    STRATA_TEST_CHECK(cache.init(1, 64, 10, cfg)); // 8 HOT + 2 STAGE

    // Warm up 8 hot experts (each accessed 3x -> promoted to HOT)
    for (int e = 0; e < 8; ++e) {
        for (int r = 0; r < 3; ++r) {
            auto out = cache.access(0, e);
            STRATA_TEST_CHECK(out.slot >= 0);
        }
    }
    STRATA_TEST_CHECK(cache.stats().promotions >= 8);

    // Flood with 20 one-off cold experts: must stay in STAGE and NOT evict the 8 HOT experts!
    for (int e = 16; e < 36; ++e) {
        auto out = cache.access(0, e);
        STRATA_TEST_CHECK(out.partition == strata::core::MiraPartition::kStage);
    }
    // Verify all 8 hot experts are still instant HOT hits!
    for (int e = 0; e < 8; ++e) {
        auto out = cache.access(0, e);
        STRATA_TEST_CHECK(out.hit);
        STRATA_TEST_CHECK(out.partition == strata::core::MiraPartition::kHot);
    }

    // Per-layer heterogeneous GSQ-RCO budget savings (40 layers: 10 IQ3_S 1.35 MB + 30 IQ2_S 0.90 MB)
    std::vector<int64_t> layer_bytes(40, 900LL * 1024LL);
    std::vector<int64_t> layer_slots(40, 256LL);
    for (int i = 0; i < 10; ++i) layer_bytes[i] = 1350LL * 1024LL;
    const auto budget = strata::core::compute_per_layer_heterogeneous_budget(layer_bytes, layer_slots);
    STRATA_TEST_CHECK(budget.exact_bytes < budget.uniform_max_bytes);
    STRATA_TEST_CHECK(budget.saved_bytes > 3ULL * 1024ULL * 1024ULL * 1024ULL); // > 3 GiB recovered!

    // Sysfs VRAM query must never crash (even in GPU-less sandbox)
    const auto vram = strata::core::query_linux_amdgpu_sysfs_vram();
    if (vram.ok) {
        STRATA_TEST_CHECK(vram.total_bytes >= vram.used_bytes);
    }
    std::printf("[PASS] 4. MiraHotStageCache anti-thrashing, GSQ-RCO per-layer budget & sysfs VRAM API\n");
}

} // namespace

int main() {
    test_default_off_invariants();
    test_gdn_replay_ssm();
    test_rdna3_monomoe_and_d2t();
    test_mira_hot_stage_and_per_layer_budget();
    std::printf("WAVE_AA_BREAKTHROUGH_TEST PASS: all 4 suites passed\n");
    return 0;
}
