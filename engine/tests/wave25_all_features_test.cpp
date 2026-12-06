// engine/tests/wave25_all_features_test.cpp
#include "strata/artifact/model_family.hpp"
#include "strata/core/tap_plan.hpp"
#include "strata/core/v8_multimodel_geometry.hpp"
#include "strata/spec/sam_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

namespace {
int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
} while (0)
}  // namespace

int main() {
    {
        using namespace strata::core::tap_plan;
        Style s{};
        CHECK(parse_style("output", s) && s == Style::Output);
        CHECK(parse_style("block-input", s) && s == Style::BlockInput);
        CHECK(!parse_style("invalid", s));

        const std::vector<int> req = {19, 23, 27, 31, 35};
        const auto out_layers = stage_layers(req, Style::Output, 0, 40, 40);
        const auto bi_layers = stage_layers(req, Style::BlockInput, 0, 40, 40);
        CHECK(out_layers == std::vector<int>({19, 23, 27, 31, 35}));
        CHECK(bi_layers == std::vector<int>({20, 24, 28, 32, 36}));

        const auto s0 = stage_layers(req, Style::BlockInput, 0, 25, 40);
        const auto s1 = stage_layers(req, Style::BlockInput, 25, 40, 40);
        CHECK(s0.size() == 2 && s1.size() == 3);
        CHECK(slot0(req, Style::BlockInput, 25, 40) == 2);
        CHECK(total(req, Style::BlockInput, 40) == 5);
    }

    {
        constexpr int nh = 16, nkv = 2;
        constexpr int n_qgrp = nh >> 2;
        CHECK(n_qgrp == 4);
        for (int qgrp = 0; qgrp < n_qgrp; ++qgrp) {
            const int kvh = qgrp / (n_qgrp / nkv);
            CHECK(kvh == (qgrp < 2 ? 0 : 1));
        }
        std::vector<double> x(128), y(128);
        double norm_x = 0.0, norm_y = 0.0;
        for (int i = 0; i < 128; ++i) { x[i] = std::sin(i * 0.37 + 1.0); norm_x += x[i] * x[i]; }
        const int pos = 137;
        for (int i = 0; i < 64; ++i) {
            const double inv = std::pow(1e7, -2.0 * i / 128.0);
            const double ang = pos * inv;
            const double c = std::cos(ang), s = std::sin(ang);
            y[i] = x[i] * c - x[i + 64] * s;
            y[i + 64] = x[i + 64] * c + x[i] * s;
        }
        for (double v : y) norm_y += v * v;
        CHECK(std::fabs(norm_x - norm_y) < 1e-10);
    }

    {
        using namespace strata::core::v8;
        GgufMetaProbe p_qsa{};
        p_qsa.arch = "qwen4";
        p_qsa.block_count = 64;
        p_qsa.embedding_length = 5120;
        p_qsa.feed_forward_length = 14336;
        p_qsa.expert_count = 0;
        p_qsa.full_attention_interval = 4;
        p_qsa.indexer_head_count = 4;
        p_qsa.q_proj_out_dim = 12288;
        const auto d_qsa = detect_qwen4_27b_profile(p_qsa);
        CHECK(d_qsa.mode == Qwen427BArchMode::HYBRID_GDN_QSA);
        CHECK(d_qsa.profile.n_gdn_layers == 48 && d_qsa.profile.n_global_or_qsa_layers == 16);
        CHECK(d_qsa.has_attn_output_gate && d_qsa.requires_q8_gate_guard);
        CHECK(d_qsa.profile.ffn.safe_split_k_slots() == 48);

        GgufMetaProbe p_full = p_qsa;
        p_full.indexer_head_count = 0;
        p_full.hc_count = 0;
        p_full.feed_forward_length = 17408;
        const auto d_full = detect_qwen4_27b_profile(p_full);
        CHECK(d_full.mode == Qwen427BArchMode::HYBRID_GDN_FULL);
        CHECK(d_full.profile.ffn.intermediate_size == 17408);

        GgufMetaProbe p_dense = p_qsa;
        p_dense.full_attention_interval = 1;
        p_dense.ssm_state_size = 0;
        const auto d_dense = detect_qwen4_27b_profile(p_dense);
        CHECK(d_dense.mode == Qwen427BArchMode::PURE_DENSE_FULL);
        CHECK(d_dense.profile.n_gdn_layers == 0 && d_dense.profile.n_global_or_qsa_layers == 64);
        CHECK(d_dense.profile.gdn_state_gib == 0.0);
    }

    {
        CHECK(strata::model_family_from_arch("qwen4exp") == strata::ModelFamily::Qwen4Exp);
        CHECK(strata::model_family_from_arch("qwen4") == strata::ModelFamily::Qwen4Dense);
        CHECK(strata::model_family_from_arch("qwen4_text") == strata::ModelFamily::Qwen4Dense);
        CHECK(strata::model_family_from_arch("qwen35") == strata::ModelFamily::Qwen4Dense);
        CHECK(strata::model_family_runs(strata::ModelFamily::Qwen4Exp));
    }

    if (g_fails == 0) std::printf("wave25_all_features_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
