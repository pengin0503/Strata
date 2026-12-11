#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "../engine/src/mix/mix_composite_drafter.hpp"
#include "../engine/src/mix/mix_lossless_sampler.hpp"
#include "../engine/src/mix/mix_quality_guards.hpp"

namespace {

using namespace strata::mix;

int g_failures = 0;

#define CHECK(cond, msg)                                                   \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

void test_json_grammar_mask_bitset_64_levels() {
  static_assert(sizeof(JsonGrammarMask) <= 32u,
                "JsonGrammarMask must pack 64-level stack into uint64_t bitset (<= 32B)");

  JsonGrammarMask mask(/*root_object_only=*/true);
  // Build 64 alternating nested containers: {"a":[{"a":[...]}]}
  // 32 objects + 32 arrays = 64 levels.
  std::string open_seq;
  for (int i = 0; i < 32; ++i) {
    CHECK(mask.advance("{\"a\":["), "alternating object+array open must succeed up to depth 64");
  }
  CHECK(mask.nesting_depth() == 64u, "nesting_depth must reach 64");
  CHECK(!mask.is_token_allowed("{"), "depth 65 must be rejected");
  CHECK(!mask.is_token_allowed("["), "depth 65 array must be rejected");
  CHECK(mask.advance("1"), "value inside depth-64 array must succeed");
  for (int i = 0; i < 32; ++i) {
    CHECK(!mask.is_token_allowed("}"), "mismatched } when expecting ] must fail");
    CHECK(mask.advance("]"), "closing ] must match Array bit");
    CHECK(!mask.is_token_allowed("]"), "mismatched ] when expecting } must fail");
    CHECK(mask.advance("}"), "closing } must match Object bit");
  }
  CHECK(mask.nesting_depth() == 0u, "nesting_depth must return to 0");
  CHECK(mask.is_complete(), "64-level JSON must be complete");
}

void test_suffix_v3_ring_bucket_wraparound() {
  SuffixV3Drafter::Config cfg;
  cfg.min_match_len = 3;
  cfg.bucket_cap = 8;  // Small cap to force heavy wrap-around
  SuffixV3Drafter drafter(cfg);

  // Push 40 occurrences of [10, 20, 30] followed by unique marker (1000 + i).
  for (int i = 0; i < 40; ++i) {
    drafter.append_token(10);
    drafter.append_token(20);
    drafter.append_token(30);
    drafter.append_token(1000 + i);
  }
  // Query with [10, 20, 30] -> must return newest continuation (1039)!
  drafter.append_token(10);
  drafter.append_token(20);
  drafter.append_token(30);
  const auto res = drafter.propose(3);
  CHECK(res.matched, "wrapped BucketRing must still match");
  CHECK(res.match_len == 3u, "exact 3-token match expected");
  CHECK(!res.draft_tokens.empty() && res.draft_tokens[0] == 1039,
        "BucketRing newest-first order must propose most recent continuation (1039)");
}

void test_sampler_ieee754_nan_rejection_and_perf() {
  constexpr size_t kVocab = 248320;
  std::vector<float> logits(kVocab, -5.0f);
  std::mt19937 rng(99);
  std::normal_distribution<float> nd(0.0f, 2.5f);
  for (size_t i = 0; i < kVocab; ++i) logits[i] = nd(rng);
  // Inject NaNs at index 0, inside initial top-K window, and in the 248K tail
  logits[0] = std::numeric_limits<float>::quiet_NaN();
  logits[123] = std::numeric_limits<float>::quiet_NaN();
  logits[200000] = std::numeric_limits<float>::quiet_NaN();
  logits[123456] = 25.0f;

  // Greedy path
  const auto g = LosslessSampler::compute_candidates(logits, {}, SamplerConfig::exact_greedy());
  CHECK(g.size() == 1u && g[0].id == 123456, "greedy IEEE-754 fast path must reject NaNs and pick 123456");

  // Top-256 heap path
  SamplerConfig cfg = SamplerConfig::code_json();
  cfg.min_p = 0.0f;
  const auto t0 = std::chrono::steady_clock::now();
  const auto c = LosslessSampler::compute_candidates(logits, {}, cfg);
  const auto t1 = std::chrono::steady_clock::now();
  const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  CHECK(c.size() == 256u && c[0].id == 123456, "heap Top-K must pick 123456 first");
  for (const auto& tc : c) {
    CHECK(!std::isnan(tc.logit) && tc.id != 0 && tc.id != 123 && tc.id != 200000,
          "NaN tokens must not pollute Top-256 when finite tokens exist");
  }
  std::printf("Wave 6 IEEE-754 zero-isnan Top-K (V=248320, K=256): %.3f ms\n", ms);
}

}  // namespace

int main() {
  test_json_grammar_mask_bitset_64_levels();
  test_suffix_v3_ring_bucket_wraparound();
  test_sampler_ieee754_nan_rejection_and_perf();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave6_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("mix_wave6_test: ALL PASS\n");
  return 0;
}
