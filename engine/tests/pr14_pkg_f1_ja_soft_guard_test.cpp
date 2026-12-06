// pr14_pkg_f1_ja_soft_guard_test.cpp
// PR #14 Package F1 unit & performance tests for strata::core::JaSoftGuard
// Build:
//   g++ -std=c++17 -O2 -Wall -Wextra -Iengine/include \
//       engine/tests/pr14_pkg_f1_ja_soft_guard_test.cpp -o pr14_pkg_f1_ja_soft_guard_test

#include "strata/core/ja_soft_guard.hpp"
#include "strata/core/logit_bias.hpp"

#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::core;

static double compute_kl_divergence(const std::vector<float>& p_logits,
                                    const std::vector<float>& q_logits) {
    assert(p_logits.size() == q_logits.size());
    auto softmax = [](const std::vector<float>& l) {
        double max_v = l[0];
        for (float v : l) {
            if (v > max_v) max_v = v;
        }
        std::vector<double> probs(l.size());
        double sum = 0.0;
        for (size_t i = 0; i < l.size(); ++i) {
            probs[i] = std::exp(static_cast<double>(l[i]) - max_v);
            sum += probs[i];
        }
        for (double& p : probs) p /= sum;
        return probs;
    };
    const auto p = softmax(p_logits);
    const auto q = softmax(q_logits);
    double kl = 0.0;
    for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] > 0.0 && q[i] > 0.0) {
            kl += p[i] * std::log(p[i] / q[i]);
        }
    }
    return kl;
}

static void test_default_off_zero_kld() {
    // Unset env -> strictly opt-in default OFF
    unsetenv("STRATA_JA_SOFT_GUARD");
    unsetenv("STRATA_JA_SOFT_PENALTY");

    auto guard = JaSoftGuard::from_env();
    assert(!guard.config().enabled);
    assert(std::fabs(guard.config().penalty - (-3.5f)) < 1e-6f);

    std::vector<std::string> vocab = {"日本", "这", "안녕", "Привет", "def"};
    const size_t n_targets = guard.build_from_vocab(vocab);
    assert(n_targets == 3);  // 这, 안녕, Привет

    const std::vector<float> orig_logits = {1.2f, 2.5f, 0.8f, -0.3f, 0.4f};
    std::vector<float> logits = orig_logits;
    const bool applied = guard.apply(logits.data(), logits.size());
    assert(!applied);
    assert(logits == orig_logits);
    const double d_kld = compute_kl_divergence(orig_logits, logits);
    assert(d_kld == 0.0);

    // Env overrides: enabled=1, custom soft penalty, and hard-ban (-100) rejected
    assert(ja_soft_guard_enabled("1"));
    assert(!ja_soft_guard_enabled("0"));
    assert(std::fabs(ja_soft_guard_penalty("-4.25") - (-4.25f)) < 1e-6f);
    assert(std::fabs(ja_soft_guard_penalty("-100") - (-3.5f)) < 1e-6f);
    assert(std::fabs(ja_soft_guard_penalty("2.0") - (-3.5f)) < 1e-6f);

    std::printf("[PASS] test_default_off_zero_kld (delta_KLD=%.1f, default_penalty=%.1f)\n",
                d_kld, guard.config().penalty);
}

static void test_outside_code_suppression_and_softness() {
    JaSoftGuardConfig cfg;
    cfg.enabled = true;
    cfg.penalty = -3.5f;
    JaSoftGuard guard(cfg);

    // Mixed vocab: JIS kanji, kana, ASCII/Python code vs Simplified Chinese, Hangul, Cyrillic
    std::vector<std::string> vocab = {
        "日本語",      // 0: JIS kanji (exempt)
        "時間",        // 1: JIS kanji (exempt)
        "会議",        // 2: JIS kanji (exempt)
        "写真",        // 3: JIS kanji (exempt)
        "こんにちは",  // 4: Hiragana (exempt)
        "カタカナ",    // 5: Katakana (exempt)
        "def ",        // 6: Python keyword (exempt)
        "return",      // 7: Python keyword (exempt)
        "这个",        // 8: Simplified Chinese (penalize)
        "我们",        // 9: Simplified Chinese (penalize)
        "说明",        // 10: Simplified Chinese (penalize)
        "请问",        // 11: Simplified Chinese (penalize)
        "错误",        // 12: Simplified Chinese (penalize)
        "안녕",        // 13: Hangul (penalize)
        "ㄱ",          // 14: Hangul Compat Jamo (penalize)
        "Привет",      // 15: Cyrillic (penalize)
    };
    const size_t n_targets = guard.build_from_vocab(vocab);
    assert(n_targets == 8);  // IDs 8..15

    guard.on_token_text("日本語の解説を");
    assert(!guard.in_code_context());

    std::vector<float> logits(vocab.size(), 5.0f);
    // Give legitimate citation token 8 a strong margin (12.0 vs 5.0): soft penalty -3.5 leaves 8.5 > 5.0
    logits[8] = 12.0f;
    const bool applied = guard.apply(logits.data(), logits.size());
    assert(applied);

    for (size_t i = 0; i < 8; ++i) {
        assert(std::fabs(logits[i] - 5.0f) < 1e-6f);
    }
    assert(std::fabs(logits[8] - 8.5f) < 1e-6f);
    assert(std::isfinite(logits[8]));  // Soft penalty, never -inf!
    for (size_t i = 9; i < 16; ++i) {
        assert(std::fabs(logits[i] - 1.5f) < 1e-6f);
    }

    std::printf("[PASS] test_outside_code_suppression_and_softness (0 FP on JIS/kana/code, soft -3.5 applied)\n");
}

static void test_code_fence_and_inline_exemption() {
    JaSoftGuardConfig cfg;
    cfg.enabled = true;
    cfg.penalty = -3.5f;
    JaSoftGuard guard(cfg);
    guard.set_targets({1, 2});

    auto check_apply = [&](bool expect_active) {
        std::vector<float> logits = {1.0f, 4.0f, 4.0f};
        const bool active = guard.apply(logits.data(), logits.size());
        assert(active == expect_active);
        if (expect_active) {
            assert(std::fabs(logits[1] - 0.5f) < 1e-6f);
            assert(std::fabs(logits[2] - 0.5f) < 1e-6f);
        } else {
            assert(std::fabs(logits[1] - 4.0f) < 1e-6f);
            assert(std::fabs(logits[2] - 4.0f) < 1e-6f);
        }
    };

    // 1. Prose -> guarded
    guard.on_token_text("以下はPythonコードです:\n");
    assert(!guard.in_code_context());
    check_apply(true);

    // 2. Enter ```python fenced block (split across tokens)
    guard.on_token_text("`");
    guard.on_token_text("``");
    assert(guard.in_fenced_code());
    assert(guard.in_code_context());
    check_apply(false);

    guard.on_token_text("python\n");
    assert(guard.in_fenced_code());
    check_apply(false);

    guard.on_token_text("msg = \"这个是测试 안녕\"\n");
    assert(guard.in_fenced_code());
    check_apply(false);

    // False closing fence with trailing non-whitespace must stay inside code block
    guard.on_token_text("```not_a_close\n");
    assert(guard.in_fenced_code());
    check_apply(false);

    // 3. Exit ``` fenced block -> guard recovers automatically
    guard.on_token_text("```");
    assert(!guard.in_code_context());
    check_apply(true);

    guard.on_token_text("\n");
    assert(!guard.in_fenced_code());
    assert(!guard.in_code_context());
    check_apply(true);

    // 4. Tilde fence ~~~
    guard.on_token_text("~~~cpp\nint x = 1;\n");
    assert(guard.in_fenced_code());
    check_apply(false);
    guard.on_token_text("~~~\n");
    assert(!guard.in_code_context());
    check_apply(true);

    // 5. Inline code `...` exemption & immediate recovery
    guard.on_token_text("関数 ");
    assert(!guard.in_code_context());
    check_apply(true);

    guard.on_token_text("`");
    assert(guard.in_inline_code());
    assert(guard.in_code_context());
    check_apply(false);

    guard.on_token_text("foo_bar");
    assert(guard.in_code_context());
    check_apply(false);

    guard.on_token_text("`");
    assert(!guard.in_inline_code());
    assert(!guard.in_code_context());
    check_apply(true);

    // 6. Stray unmatched backtick recovers across blank line (\n\n)
    guard.on_token_text("孤立バッククォート ` テスト\n\n次の段落");
    assert(!guard.in_code_context());
    check_apply(true);

    std::printf("[PASS] test_code_fence_and_inline_exemption (```python, ~~~, split tokens, inline `, recovery)\n");
}

static void test_utf8_multibyte_boundaries() {
    Utf8StreamDecoder dec;
    std::vector<uint32_t> cps;
    auto emit = [&](uint32_t cp) { cps.push_back(cp); };

    // Split 3-byte UTF-8 chars:
    //   'あ' = U+3042 (E3 81 82)
    //   '这' = U+8FD9 (E8 BF 99)
    //   '한' = U+D55C (ED 95 9C)
    // Split 4-byte UTF-8 char:
    //   '😀' = U+1F600 (F0 9F 98 80)
    const uint8_t bytes[] = {
        0xE3, 0x81, 0x82,
        0xE8, 0xBF, 0x99,
        0xED, 0x95, 0x9C,
        0xF0, 0x9F, 0x98, 0x80,
    };

    // Feed 1 byte per token
    for (size_t i = 0; i < sizeof(bytes); ++i) {
        const char ch = static_cast<char>(bytes[i]);
        dec.feed(&ch, 1, emit);
    }
    assert(!dec.has_pending());
    assert(cps.size() == 4);
    assert(cps[0] == 0x3042u);
    assert(cps[1] == 0x8FD9u);
    assert(cps[2] == 0xD55Cu);
    assert(cps[3] == 0x1F600u);

    // Verify script classification on decoded codepoints
    assert(classify_codepoint(cps[0]) == kScriptNone);
    assert(classify_codepoint(cps[1]) == kScriptSimplifiedHan);
    assert(classify_codepoint(cps[2]) == kScriptHangul);
    assert(classify_codepoint(cps[3]) == kScriptNone);

    // Verify JaSoftGuard handles split UTF-8 tokens around code fences cleanly
    JaSoftGuardConfig cfg;
    cfg.enabled = true;
    JaSoftGuard guard(cfg);
    guard.set_targets({0});
    const char part1[] = {'\xE8', '\xBF'};
    const char part2[] = {'\x99', '\n', '`', '`', '`'};
    guard.on_token_bytes(part1, sizeof(part1));
    assert(guard.has_pending_utf8());
    assert(!guard.in_code_context());
    guard.on_token_bytes(part2, sizeof(part2));
    assert(!guard.has_pending_utf8());
    assert(guard.in_fenced_code());

    std::printf("[PASS] test_utf8_multibyte_boundaries (1-byte splits for 3B/4B UTF-8 + fence transition)\n");
}

static void test_table_io_and_strata_logit_bias_interop() {
    JaSoftGuardConfig cfg;
    cfg.enabled = true;
    cfg.penalty = -3.5f;
    JaSoftGuard src(cfg);
    src.set_targets({3, 17, 42, 1024});

    // 1. Binary JASG v1 round-trip
    const std::string bin_path = "pkg_f1_roundtrip.jasg";
    std::string err;
    assert(src.save_table_binary(bin_path, err));

    JaSoftGuard dst_bin(cfg);
    assert(dst_bin.load_table_binary(bin_path, err));
    assert(dst_bin.target_ids() == src.target_ids());
    assert(std::fabs(dst_bin.config().penalty - (-3.5f)) < 1e-6f);
    std::remove(bin_path.c_str());

    // 2. JSON loader
    const std::string json_str =
        R"({"version": 1, "default_penalty": -4.0, "token_ids": [1024, 3, 42, 17, 3]})";
    JaSoftGuard dst_json(cfg);
    assert(dst_json.load_table_json_string(json_str, err));
    assert(dst_json.target_ids() == src.target_ids());
    assert(std::fabs(dst_json.config().penalty - (-4.0f)) < 1e-6f);

    // 3. Interoperability with Strata's existing strata::core::parse_logit_bias
    const std::string bias_str = src.to_logit_bias_string();
    std::vector<float> strata_dense;
    assert(strata::core::parse_logit_bias(bias_str, 2048, strata_dense, err));
    assert(strata_dense.size() == 2048);
    for (int32_t id : src.target_ids()) {
        assert(std::fabs(strata_dense[static_cast<size_t>(id)] - (-3.5f)) < 1e-6f);
    }
    assert(std::fabs(strata_dense[0]) < 1e-6f);

    JaSoftGuard dst_bias(cfg);
    assert(dst_bias.load_logit_bias_string(bias_str, 2048, err));
    assert(dst_bias.target_ids() == src.target_ids());

    std::printf("[PASS] test_table_io_and_strata_logit_bias_interop (JASG binary, JSON, strata::core::parse_logit_bias)\n");
}

static void test_performance_100k_tokens() {
    JaSoftGuardConfig cfg;
    cfg.enabled = true;
    cfg.penalty = -3.5f;
    JaSoftGuard guard(cfg);

    const std::vector<std::string> stream_pattern = {
        "日本語の", "推論品質を", "維持しながら", " `code_var` ", "を説明します。\n",
        "```python\n", "def solve(x):\n", "    return x * 2  # comment\n", "```\n",
        "次のステップでは", "高速化を確認します。\n",
    };

    constexpr int kTotalTokens = 100000;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kTotalTokens; ++i) {
        const auto& tok = stream_pattern[static_cast<size_t>(i) % stream_pattern.size()];
        guard.on_token_bytes(tok.data(), tok.size());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ns_per_tok = (elapsed_ms * 1e6) / static_cast<double>(kTotalTokens);

    assert(guard.stats().tokens_seen == static_cast<uint64_t>(kTotalTokens));
    assert(guard.stats().tokens_in_code > 0);
    assert(guard.stats().tokens_outside_code > 0);
    assert(elapsed_ms < 10.0);  // Requirement: 100,000 tokens < 10 ms (< 0.1 us/tok)

    std::printf("[PASS] test_performance_100k_tokens (100,000 tokens in %.3f ms = %.1f ns/tok, limit < 10.0 ms)\n",
                elapsed_ms, ns_per_tok);
}

int main() {
    test_default_off_zero_kld();
    test_outside_code_suppression_and_softness();
    test_code_fence_and_inline_exemption();
    test_utf8_multibyte_boundaries();
    test_table_io_and_strata_logit_bias_interop();
    test_performance_100k_tokens();
    std::printf("ALL PACKAGE F1 TESTS PASSED.\n");
    return 0;
}
