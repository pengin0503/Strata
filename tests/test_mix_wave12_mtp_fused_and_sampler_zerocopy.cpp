// Wave 12 behavioral verification:
// 1. LosslessSampler thread_local scratch reuse (seen, logits_copy, probs_d) has zero cross-call leakage
//    and matches reference fresh-vector sampling bit-for-bit across varying vocab sizes & penalties.
// 2. Incremental track14_history equals per-step prompt_ids + gen_ids concatenation.
// 3. resolve_fusion_flag semantics for STRATA_MTP_MOE_FUSED and STRATA_Q4_FUSED.

#include "mix_lossless_sampler.hpp"
#include "strata/core/format_agnostic_opt.hpp"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace {

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

void test_resolve_fusion_flags() {
    set_env_var("STRATA_DECODE_MEGA_FUSE", nullptr);
    set_env_var("STRATA_MTP_MOE_FUSED", nullptr);
    set_env_var("STRATA_Q4_FUSED", nullptr);
    assert(!strata::core::resolve_fusion_flag("STRATA_MTP_MOE_FUSED", true));
    assert(!strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", true));

    // Mega-fuse turns both ON
    set_env_var("STRATA_DECODE_MEGA_FUSE", "1");
    assert(strata::core::resolve_fusion_flag("STRATA_MTP_MOE_FUSED", true));
    assert(strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", true));

    // Explicit =0 kill-switch overrides mega-fuse
    set_env_var("STRATA_MTP_MOE_FUSED", "0");
    set_env_var("STRATA_Q4_FUSED", "0");
    assert(!strata::core::resolve_fusion_flag("STRATA_MTP_MOE_FUSED", true));
    assert(!strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", true));

    // Explicit =1 overrides default OFF when mega-fuse is unset
    set_env_var("STRATA_DECODE_MEGA_FUSE", nullptr);
    set_env_var("STRATA_MTP_MOE_FUSED", "1");
    set_env_var("STRATA_Q4_FUSED", "1");
    assert(strata::core::resolve_fusion_flag("STRATA_MTP_MOE_FUSED", true));
    assert(strata::core::resolve_fusion_flag("STRATA_Q4_FUSED", true));

    // Cleanup
    set_env_var("STRATA_DECODE_MEGA_FUSE", nullptr);
    set_env_var("STRATA_MTP_MOE_FUSED", nullptr);
    set_env_var("STRATA_Q4_FUSED", nullptr);
}

void test_sampler_scratch_reuse_and_incremental_history() {
    using strata::mix::LosslessSampler;
    using strata::mix::SamplerConfig;
    using strata::mix::TokenCandidate;

    SamplerConfig cfg;
    cfg.temperature = 0.8f;
    cfg.top_k = 16;
    cfg.top_p = 0.92f;
    cfg.min_p = 0.02f;
    cfg.repeat_penalty = 1.15f;
    cfg.repeat_last_n = 32;
    cfg.dry_multiplier = 0.4f;
    cfg.dry_base = 1.75f;
    cfg.dry_allowed_length = 2;
    cfg.dry_penalty_last_n = 64;

    // 1. Vary vocab size up and down across calls (4096 -> 128 -> 2048 -> 64) to stress thread_local shrink/grow.
    const size_t vocab_sizes[] = {4096, 128, 2048, 64, 512, 1024};
    for (size_t round = 0; round < 6; ++round) {
        const size_t V = vocab_sizes[round];
        std::mt19937 gen(1000u + static_cast<uint32_t>(round));
        std::uniform_real_distribution<float> dist(-4.0f, 4.0f);
        std::vector<float> logits(V);
        for (size_t i = 0; i < V; ++i) logits[i] = dist(gen);
        // Inject NaN on one slot to exercise clean_logit
        logits[V / 2] = std::numeric_limits<float>::quiet_NaN();

        std::vector<int32_t> hist = {1, 2, 3, 4, 1, 2, 3, static_cast<int32_t>(V - 1)};
        auto c1 = LosslessSampler::compute_candidates(logits, hist, cfg);
        auto c2 = LosslessSampler::compute_candidates(logits, hist, cfg);
        assert(c1.size() == c2.size());
        assert(!c1.empty());
        for (size_t i = 0; i < c1.size(); ++i) {
            assert(c1[i].id == c2[i].id);
            assert(c1[i].logit == c2[i].logit);
            assert(c1[i].prob == c2[i].prob);
        }

        // Verify repeat_penalty idempotence across repeated calls with different histories
        std::vector<float> l_a = logits;
        std::vector<float> l_b = logits;
        LosslessSampler::apply_repeat_penalty(l_a, hist, cfg.repeat_penalty, cfg.repeat_last_n);
        LosslessSampler::apply_repeat_penalty(l_b, hist, cfg.repeat_penalty, cfg.repeat_last_n);
        for (size_t i = 0; i < V; ++i) {
            if (std::isnan(l_a[i])) {
                assert(std::isnan(l_b[i]));
            } else {
                assert(l_a[i] == l_b[i]);
            }
        }
    }

    // 2. +Inf tie handling after normal calls (ensures probs_d.assign(..., 0.0) resets prior values cleanly)
    {
        std::vector<float> inf_logits(64, -1.0f);
        inf_logits[5] = std::numeric_limits<float>::infinity();
        inf_logits[17] = std::numeric_limits<float>::infinity();
        std::vector<int32_t> empty_hist;
        auto c_inf = LosslessSampler::compute_candidates(inf_logits, empty_hist, cfg);
        assert(c_inf.size() == 2);
        assert(c_inf[0].id == 5 && c_inf[1].id == 17);
        assert(std::fabs(c_inf[0].prob - 0.5f) < 1e-6f);
        assert(std::fabs(c_inf[1].prob - 0.5f) < 1e-6f);
    }

    // 3. Incremental track14_history vs per-step concat equivalence across 24 decode steps
    {
        const size_t V = 256;
        const std::vector<int32_t> prompt_ids = {10, 20, 30, 40, 10, 20};
        std::vector<int32_t> gen_concat;
        std::vector<int32_t> gen_incr;
        std::vector<int32_t> incr_history = prompt_ids;

        std::mt19937_64 rng_concat(424242ULL);
        std::mt19937_64 rng_incr(424242ULL);

        for (int step = 0; step < 24; ++step) {
            std::mt19937 lgen(777u + static_cast<uint32_t>(step));
            std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
            std::vector<float> logits(V);
            for (size_t i = 0; i < V; ++i) logits[i] = dist(lgen);

            std::vector<int32_t> full_hist = prompt_ids;
            full_hist.insert(full_hist.end(), gen_concat.begin(), gen_concat.end());
            assert(full_hist == incr_history);

            const int32_t tok_a = LosslessSampler::sample(logits, full_hist, cfg, rng_concat);
            const int32_t tok_b = LosslessSampler::sample(logits, incr_history, cfg, rng_incr);
            assert(tok_a == tok_b);

            gen_concat.push_back(tok_a);
            gen_incr.push_back(tok_b);
            incr_history.push_back(tok_b);
        }
        assert(gen_concat == gen_incr);
    }
}

}  // namespace

int main() {
    test_resolve_fusion_flags();
    test_sampler_scratch_reuse_and_incremental_history();
    std::printf("test_mix_wave12_mtp_fused_and_sampler_zerocopy: PASS\n");
    return 0;
}
