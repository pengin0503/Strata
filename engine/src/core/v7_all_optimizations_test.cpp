// src/core/v7_all_optimizations_test.cpp
// Self-contained C++17 unit test suite covering all v7.0 optimization headers (no GPU required).
#include "strata/core/expert_steering.hpp"
#include "strata/core/gdn_thought_surgery.hpp"
#include "strata/core/mira_tier_policy.hpp"
#include "strata/core/octave_kv.hpp"
#include "strata/core/rom_csc_exit.hpp"
#include "strata/core/swireasoning.hpp"
#include "strata/ngram/ple_cp2.hpp"
#include "strata/spec/ubtree_verify.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++g_fails; } } while (0)

int main() {
    using namespace strata::core;
    using namespace strata::ngram;
    using namespace strata::spec;

    // 1. Uniform CP 2-bit PLE compression & LUT dequantization
    {
        const size_t dim = 64;
        std::vector<float> src(dim), rec(dim);
        for (size_t i = 0; i < dim; ++i) src[i] = static_cast<float>(i % 4) * 0.5f - 0.75f;
        std::vector<uint8_t> packed(ple_cp2_row_bytes(dim));
        ple_cp2_quantize_row(src.data(), dim, packed.data());
        ple_cp2_dequantize_row(packed.data(), dim, rec.data());
        for (size_t i = 0; i < dim; ++i) CHECK(std::fabs(src[i] - rec[i]) < 1e-4f);
    }

    // 2. Octave KV (k3v4 + FP16 4+64 window protection)
    {
        OctaveKvConfig cfg;
        CHECK(!cfg.enabled);
        CHECK(octave_kv_is_fp16_protected(0, 1000, cfg));
        CHECK(octave_kv_is_fp16_protected(3, 1000, cfg));
        CHECK(!octave_kv_is_fp16_protected(4, 1000, cfg));
        CHECK(!octave_kv_is_fp16_protected(935, 1000, cfg));
        CHECK(octave_kv_is_fp16_protected(936, 1000, cfg));
        float x[32], y[32];
        uint8_t q[32];
        for (int i = 0; i < 32; ++i) x[i] = -1.0f + 2.0f * (static_cast<float>(i) / 31.0f);
        OctaveGroupMeta meta{};
        octave_quantize_group32(x, 4, meta, q);
        octave_dequantize_group32(meta, q, y);
        float max_err = 0.0f;
        for (int i = 0; i < 32; ++i) max_err = std::max(max_err, std::fabs(x[i] - y[i]));
        CHECK(max_err < 0.08f);
    }

    // 3. Mira Small-VRAM Tiering Policy
    {
        MiraTierConfig cfg;
        const auto sp = mira_compute_split(1000, cfg);
        CHECK(sp.hot_slots == 960 && sp.stage_slots == 40);
        CHECK(std::fabs(mira_admission_score(1.0f, 0.5f, 0.7f) - 0.85f) < 1e-5f);
    }

    // 4. UBTree & Lossless Block Verification
    {
        std::vector<UbTreeNode> nodes = {
            {1, -1, 0, 0.0f}, {2, 0, 1, -0.1f}, {3, 0, 1, -2.5f}, {4, 1, 2, -0.2f}
        };
        const auto pruned = ubtree_prune_to_budget(nodes, 3);
        CHECK(pruned.size() == 3);
        const float p[3] = {0.9f, 0.8f, 0.7f};
        const float q[3] = {0.8f, 0.8f, 0.9f};
        const float u[3] = {0.5f, 0.5f, 0.95f};
        CHECK(block_verify_accept_len(p, q, u, 3) == 2);
    }

    // 5. SwiReasoning Entropy Switcher & Soft Embedding Mix
    {
        SwiReasoningState st;
        st.enabled = true;
        st.fixed_threshold = 1.0f;
        const float low_p[2] = {0.99f, 0.01f};
        const float high_p[4] = {0.25f, 0.25f, 0.25f, 0.25f};
        CHECK(!swireasoning_step(st, shannon_entropy_f32(low_p, 2)));
        CHECK(swireasoning_step(st, shannon_entropy_f32(high_p, 4)));
        CHECK(!swireasoning_step(st, shannon_entropy_f32(low_p, 2)));
        const float r0[2] = {1.0f, 0.0f}, r1[2] = {0.0f, 1.0f};
        const float* rows[2] = {r0, r1};
        const float pr[2] = {0.25f, 0.75f};
        float out[2] = {0, 0};
        swireasoning_mix_embedding_f32(rows, pr, 2, 2, out);
        CHECK(std::fabs(out[0] - 0.25f) < 1e-6f && std::fabs(out[1] - 0.75f) < 1e-6f);
    }

    // 6. Expert Steering & TeGu/CCD Contrastive Decoding
    {
        float logits[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        const int plan_ids[1] = {2};
        steer_suppress_planning_experts(logits, 4, plan_ids, 1, -2.5f);
        CHECK(std::fabs(logits[2] - 0.5f) < 1e-6f);
        const float main_l[3] = {5.0f, 4.0f, -10.0f};
        const float mtp_l[3] = {4.0f, 5.0f, 0.0f};
        float out_l[3] = {0, 0, 0};
        tegu_ccd_contrast_logits(main_l, mtp_l, 3, 0.5f, 0.1f, out_l);
        CHECK(out_l[0] > 5.0f && out_l[1] < 4.0f && out_l[2] == -10.0f);
    }

    // 7. ROM_CSC Streaming Early Exit
    {
        RomCscDetector det;
        det.enabled = true;
        det.min_think_tokens = 10;
        det.consecutive_hits_required = 2;
        CHECK(!rom_csc_should_exit(det, 0.95f, 5));
        CHECK(!rom_csc_should_exit(det, 0.95f, 12));
        CHECK(rom_csc_should_exit(det, 0.95f, 13));
    }

    // 8. GDN 60 MiB Snapshot Ring & Beta-Independent TF-Rewind
    {
        CHECK(kQwen4GdnSnapshotBytes == 62'914'560ull);
        GdnSnapshotRing ring(2);
        float state0[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        ring.save(100, state0, sizeof(state0));
        float cur[4] = {0, 0, 0, 0};
        CHECK(ring.restore(100, cur, sizeof(cur)));
        CHECK(cur[3] == 4.0f);

        // Forward 1 step with beta=0.99 (where Sherman-Morrison explodes), then TF-Rewind
        const float k[2] = {0.6f, -0.8f};
        const float v[2] = {1.5f, -0.5f};
        const float alpha = 0.98f, beta = 0.99f;
        float sk[2] = {
            cur[0] * k[0] + cur[1] * k[1],
            cur[2] * k[0] + cur[3] * k[1],
        };
        float c_t[2] = {beta * (v[0] - alpha * sk[0]), beta * (v[1] - alpha * sk[1])};
        float next_s[4] = {
            alpha * cur[0] + c_t[0] * k[0], alpha * cur[1] + c_t[0] * k[1],
            alpha * cur[2] + c_t[1] * k[0], alpha * cur[3] + c_t[1] * k[1],
        };
        gdn_tf_rewind_head_f32(next_s, k, c_t, 2, 2, alpha);
        for (int i = 0; i < 4; ++i) CHECK(std::fabs(next_s[i] - state0[i]) < 1e-5f);
    }

    if (g_fails == 0) std::printf("v7_all_optimizations_test: OK (all 8 modules passed)\n");
    return g_fails == 0 ? 0 : 1;
}
