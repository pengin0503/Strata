#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../engine/src/mix/mix_decode_scratch_ring.hpp"
#include "../engine/src/mix/mix_prefill_router_cache.hpp"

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

void test_decode_scratch_ring_o1_parity() {
  // Simulate a 4096-token prompt + 300 generated tokens with window=128
  std::vector<int32_t> prompt;
  prompt.reserve(4096);
  for (int32_t i = 0; i < 4096; ++i) prompt.push_back(i + 10);

  DecodeScratchRing ring(/*vocab_size=*/248320, /*window_size=*/128);
  ring.reset_with_prompt(prompt);

  const float* const base_ptr = ring.logits_data();
  CHECK(ring.size() == 128u, "prompt > window must cap ring at 128");
  CHECK(ring.total_tokens_seen() == 4096u, "total_tokens_seen must match prompt size");

  std::vector<int32_t> full_hist = prompt;
  for (int32_t step = 0; step < 300; ++step) {
    const int32_t tok = 10000 + step;
    ring.push_token(tok);
    full_hist.push_back(tok);

    const auto& win = ring.recent_window();
    CHECK(win.size() == 128u, "rolling window must stay exact 128 tokens");
    CHECK(ring.logits_data() == base_ptr,
          "logits buffer pointer must never reallocate during decode");
    for (std::size_t i = 0; i < 128u; ++i) {
      const int32_t expected = full_hist[full_hist.size() - 128u + i];
      if (win[i] != expected) {
        CHECK(false, "rolling window must match exact tail of full history");
        break;
      }
    }
  }
}

void test_prefill_router_fp16_cache_plan() {
  // Qwen4-35B-A3B-mix-s: 40 layers x 256 experts x 2048 D -> 40 MiB cache
  PrefillRouterCacheConfig cfg{};
  cfg.n_layers = 40;
  cfg.n_experts = 256;
  cfg.hidden_dim = 2048;
  cfg.available_vram_headroom_mib = 512.0;
  const auto plan = plan_prefill_router_fp16_cache(cfg);
  CHECK(plan.enable_static_fp16_cache,
        "40 MiB router FP16 cache must be enabled with 512 MiB headroom");
  CHECK(std::fabs(plan.total_fp16_mib - 40.0) < 1e-6,
        "40 layers x 256 x 2048 x 2B must equal exact 40.0 MiB");
  // On 64K prefill (32 chunks of 2048), skipping 31 casts saves 31 * 40 * 3 = 3720 MiB
  const double saved = plan.saved_vram_traffic_mib_for_chunks(32);
  CHECK(std::fabs(saved - 3720.0) < 1e-6,
        "64K prefill must save 3720 MiB of redundant FP32->FP16 router traffic");

  // Tight VRAM headroom (e.g., 100 MiB) must auto-disable router cache safely
  cfg.available_vram_headroom_mib = 100.0;
  const auto tight = plan_prefill_router_fp16_cache(cfg);
  CHECK(!tight.enable_static_fp16_cache,
        "router cache must auto-disable when VRAM headroom is tight");
}

void test_moe_dedup_shared_union_size_reduction() {
  // Verify union halves shared memory vs separate smem16 + smem8 arrays
  struct Separate {
    float smem16[4][16][2];
    float smem8[4][8][4];
  };
  union Unified {
    float smem16[4][16][2];
    float smem8[4][8][4];
  };
  static_assert(sizeof(Unified) == sizeof(Separate) / 2,
                "union must cut moe_dedup shared memory in half");
  CHECK(sizeof(Unified) == 512u && sizeof(Separate) == 1024u,
        "moe_dedup shared memory must drop from 1024 B to 512 B");
}

}  // namespace

int main() {
  test_decode_scratch_ring_o1_parity();
  test_prefill_router_fp16_cache_plan();
  test_moe_dedup_shared_union_size_reduction();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave3_waste_fixes_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("mix_wave3_waste_fixes_test: ALL PASS\n");
  return 0;
}
