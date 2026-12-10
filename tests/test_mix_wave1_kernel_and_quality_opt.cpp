#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../engine/src/mix/mix_longctx_yarn_leansparse.hpp"
#include "../engine/src/mix/mix_quality_and_spec_opt.hpp"
#include "../engine/src/mix/mix_serve_session.hpp"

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

void test_adaptive_spec_k_hysteresis() {
  // Default OFF stays fixed at K=1
  AdaptiveSpecKController off_ctrl{};
  for (int i = 0; i < 20; ++i) {
    CHECK(off_ctrl.observe_step(1, 1) == 1, "OFF controller must stay at K=1");
  }

  AdaptiveSpecKConfig cfg{};
  cfg.enabled = true;
  AdaptiveSpecKController ctrl(cfg);

  // High acceptance (code-like) smoothly ramps 1 -> 2 -> 3
  for (int i = 0; i < 12; ++i) ctrl.observe_step(ctrl.current_k(), ctrl.current_k());
  CHECK(ctrl.current_k() == 3, "sustained high acceptance must reach K=3");

  // Noisy borderline acceptance around 0.67 (inside [0.65, 0.78] deadband) must NOT oscillate
  const int trans_before = ctrl.transitions();
  for (int i = 0; i < 20; ++i) {
    ctrl.observe_step(3, 2);  // 0.667 inside deadband
  }
  CHECK(ctrl.transitions() == trans_before,
        "deadband hysteresis must prevent K oscillation around 0.67");

  // Sustained low acceptance ramps back down 3 -> 2 -> 1
  for (int i = 0; i < 20; ++i) ctrl.observe_step(ctrl.current_k(), 0);
  CHECK(ctrl.current_k() == 1, "sustained low acceptance must step down to K=1");
}

void test_think_code_fence_and_ja_paraphrase_loop() {
  // Inside open Markdown code fence -> must close fence before </think>
  const std::string mid_fence = "Let me check:\n```python\ndef solve():\n    return 1";
  const auto r1 = analyze_think_text_for_safe_close(mid_fence);
  CHECK(r1.in_code_fence && r1.safe_close_sequence == "\n```\n</think>\n",
        "open code fence must emit \\n```\\n</think>\\n");

  // Closed fence -> standard </think>
  const std::string closed_fence = "```python\nx = 1\n```\ndone.";
  const auto r2 = analyze_think_text_for_safe_close(closed_fence);
  CHECK(!r2.in_code_fence && r2.safe_close_sequence == "\n</think>\n",
        "closed code fence must emit standard \\n</think>\\n");

  // Japanese circular paraphrase loop (>= 4 markers)
  const std::string ja_loop =
      "\xE3\x81\xA4\xE3\x81\xBE\xE3\x82\x8A A\xE3\x81\xA7\xE3\x81\x99\xE3\x80\x82"
      "\xE8\xA8\x80\xE3\x81\x84\xE6\x8F\x9B\xE3\x81\x88\xE3\x82\x8B\xE3\x81\xA8 B\xE3\x81\xA7\xE3\x81\x99\xE3\x80\x82"
      "\xE8\xA6\x81\xE3\x81\x99\xE3\x82\x8B\xE3\x81\xAB A\xE3\x81\xA7\xE3\x81\x99\xE3\x80\x82"
      "\xE5\xBE\x85\xE3\x81\xA3\xE3\x81\xA6\xE3\x80\x81\xE3\x82\x82\xE3\x81\x86\xE4\xB8\x80\xE5\xBA\xA6\xE6\x95\xB4\xE7\x90\x86";
  const auto r3 = analyze_think_text_for_safe_close(ja_loop);
  CHECK(r3.ja_paraphrase_loop && r3.ja_marker_hits >= 4,
        "Japanese paraphrase discourse loop must be detected");
}

void test_mixed_ja_code_lora_scorer() {
  // Pure English + Python code -> bypass
  const auto eng = score_mixed_ja_code_lora(
      "Fix the off-by-one bug in:\ndef foo(xs):\n    return xs[len(xs)]\n");
  CHECK(!eng.activate_ja_lora && eng.scale == 0.0f,
        "pure English/code must bypass JA LoRA");

  // English code with 1 stray CJK comment char -> bypass (avoid false trigger)
  const auto stray = score_mixed_ja_code_lora(
      "int main() { /* \xE6\xB3\xA8 */ return 0; }");
  CHECK(!stray.activate_ja_lora && stray.scale == 0.0f,
        "1 stray CJK comment char in English code must bypass JA LoRA");

  // Mixed Japanese instruction + Python code -> activate JA LoRA!
  const auto mixed = score_mixed_ja_code_lora(
      "\xE3\x81\x93\xE3\x81\xAEPython\xE3\x82\xB3\xE3\x83\xBC\xE3\x83\x89\xE3\x82\x92\xE6\x9C\x80\xE9\x81\xA9\xE5\x8C\x96\xE3\x81\x97\xE3\x81\xA6:\n"
      "for i in range(1000): total += arr[i]\n");
  CHECK(mixed.activate_ja_lora && mixed.scale == 1.0f,
        "mixed Japanese instruction + Python code must activate JA LoRA");
}

void test_20_turn_gdn_checkpoint_ring_stress() {
  // Simulate 20 turns with 10-turn ring cap (scaled payload to keep CPU test fast
  // while preserving exact 10-turn ring wrap & RAM budget invariant).
  constexpr std::size_t kTurnPayload = 64 * 1024;  // 64 KiB per turn (scaled 1:1000)
  constexpr std::size_t kMaxTurns = 10;
  constexpr std::size_t kMaxRam = kMaxTurns * kTurnPayload;
  GdnTurnCheckpointRing ring(kMaxTurns, kMaxRam);

  for (std::uint64_t turn = 1; turn <= 20; ++turn) {
    std::vector<std::uint8_t> state(kTurnPayload, static_cast<std::uint8_t>(turn));
    const bool saved = ring.save_turn(turn, static_cast<std::size_t>(turn * 512),
                                      std::move(state));
    CHECK(saved, "checkpoint save_turn succeeded");
    CHECK(ring.size() <= kMaxTurns, "ring must never exceed 10 turns");
    CHECK(ring.current_ram_bytes() <= kMaxRam,
          "ring RAM usage must never exceed configured ceiling");
  }

  CHECK(ring.size() == 10 && ring.evicted_count() == 10,
        "20 turns into 10-turn ring must keep latest 10 and evict 10");

  // Rollback lookup for edit at token_pos 7800 (should find turn 15 at pos 7680)
  const auto* cp = ring.find_best_rollback(7800);
  CHECK(cp != nullptr && cp->turn_id == 15 && cp->token_pos == 7680,
        "edit rollback must locate exact latest GDN checkpoint <= divergence pos");
  CHECK(!cp->state_bytes.empty() && cp->state_bytes[0] == 15u,
        "recovered GDN checkpoint payload must match turn 15 state");
}

void test_yarn_512k_1m_frequency_stability() {
  for (uint32_t target_ctx : {262144u, 524288u, 1048576u}) {
    YarnRopeConfig ycfg{};
    ycfg.orig_ctx = 262144;
    ycfg.target_ctx = target_ctx;
    ycfg.dim = 128;
    const auto sched = compute_yarn_inv_freqs(ycfg);
    CHECK(sched.inv_freqs.size() == 64, "dim=128 must produce 64 RoPE freq pairs");
    CHECK(std::isfinite(sched.mscale) && sched.mscale > 0.0,
          "YaRN mscale must stay positive and finite up to 1M");
    for (float f : sched.inv_freqs) {
      CHECK(std::isfinite(f) && f > 0.0f, "all YaRN inv_freqs entries must be finite > 0");
    }
  }
}

}  // namespace

int main() {
  test_adaptive_spec_k_hysteresis();
  test_think_code_fence_and_ja_paraphrase_loop();
  test_mixed_ja_code_lora_scorer();
  test_20_turn_gdn_checkpoint_ring_stress();
  test_yarn_512k_1m_frequency_stability();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave1_kernel_and_quality_opt_test: %d FAILURES\n",
                 g_failures);
    return 1;
  }
  std::printf("mix_wave1_kernel_and_quality_opt_test: ALL PASS\n");
  return 0;
}
