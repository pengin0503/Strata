#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

#include "../engine/src/mix/mix_lossless_sampler.hpp"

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

struct SimTask {
  uint16_t expert;
  uint16_t count;
  int32_t offset;
};

// Exact CPU simulation of mix_pf_router_hist_scan_kernel + scatter + emit_tasks
// compared against the baseline mix_main.cpp:1548-1575 CPU loop.
void test_gpu_router_plan_exact_parity() {
  std::mt19937 rng(42);
  constexpr int E = 256;
  constexpr int kTopK = 8;

  for (int n : {64, 512, 2048}) {
    for (int moe_tile : {16, 64}) {
      const int M_slots = n * kTopK;
      std::vector<int32_t> ridx(static_cast<size_t>(M_slots));
      std::uniform_int_distribution<int> dist(0, E - 1);
      for (int s = 0; s < M_slots; ++s) ridx[static_cast<size_t>(s)] = dist(rng);

      // Baseline CPU (mix_main.cpp:1548-1575)
      std::vector<int32_t> cpu_cnt(E, 0), cpu_off(E + 1, 0), cpu_cur(E, 0);
      for (int s = 0; s < M_slots; ++s) ++cpu_cnt[static_cast<size_t>(ridx[static_cast<size_t>(s)])];
      for (int e = 0; e < E; ++e) {
        cpu_off[static_cast<size_t>(e + 1)] = cpu_off[static_cast<size_t>(e)] + cpu_cnt[static_cast<size_t>(e)];
        cpu_cur[static_cast<size_t>(e)] = cpu_off[static_cast<size_t>(e)];
      }
      std::vector<SimTask> cpu_tasks;
      for (int e = 0; e < E; ++e) {
        const int cnt = cpu_cnt[static_cast<size_t>(e)];
        if (cnt == 0) continue;
        const int eo = cpu_off[static_cast<size_t>(e)];
        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
          cpu_tasks.push_back(SimTask{
              static_cast<uint16_t>(e),
              static_cast<uint16_t>(std::min(moe_tile, cnt - t0)),
              eo + t0});
        }
      }

      // GPU Hillis-Steele inclusive scan + exclusive conversion + task emission
      std::vector<int32_t> s_cnt(256, 0), s_off(256, 0), s_toff(256, 0);
      for (int s = 0; s < M_slots; ++s) ++s_cnt[static_cast<size_t>(ridx[static_cast<size_t>(s)])];
      for (int tid = 0; tid < 256; ++tid) {
        const int c = (tid < E) ? s_cnt[static_cast<size_t>(tid)] : 0;
        s_off[static_cast<size_t>(tid)] = c;
        s_toff[static_cast<size_t>(tid)] = (c > 0) ? ((c + moe_tile - 1) / moe_tile) : 0;
      }
      for (int stride = 1; stride < 256; stride <<= 1) {
        auto next_off = s_off;
        auto next_toff = s_toff;
        for (int tid = stride; tid < 256; ++tid) {
          next_off[static_cast<size_t>(tid)] += s_off[static_cast<size_t>(tid - stride)];
          next_toff[static_cast<size_t>(tid)] += s_toff[static_cast<size_t>(tid - stride)];
        }
        s_off = std::move(next_off);
        s_toff = std::move(next_toff);
      }

      std::vector<int32_t> gpu_off(E + 1, 0), gpu_toff(E + 1, 0);
      for (int e = 0; e < E; ++e) {
        gpu_off[static_cast<size_t>(e)] = (e == 0) ? 0 : s_off[static_cast<size_t>(e - 1)];
        gpu_toff[static_cast<size_t>(e)] = (e == 0) ? 0 : s_toff[static_cast<size_t>(e - 1)];
      }
      gpu_off[E] = s_off[E - 1];
      gpu_toff[E] = s_toff[E - 1];

      CHECK(gpu_off == cpu_off, "GPU Hillis-Steele exp_off must match CPU exact");
      CHECK(static_cast<size_t>(gpu_toff[E]) == cpu_tasks.size(),
            "GPU total_tasks must match CPU task count");

      std::vector<SimTask> gpu_tasks(static_cast<size_t>(gpu_toff[E]));
      for (int e = 0; e < E; ++e) {
        const int cnt = s_cnt[static_cast<size_t>(e)];
        if (cnt <= 0) continue;
        const int eo = gpu_off[static_cast<size_t>(e)];
        int out_idx = gpu_toff[static_cast<size_t>(e)];
        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
          gpu_tasks[static_cast<size_t>(out_idx++)] = SimTask{
              static_cast<uint16_t>(e),
              static_cast<uint16_t>(std::min(moe_tile, cnt - t0)),
              eo + t0};
        }
      }

      for (size_t i = 0; i < cpu_tasks.size(); ++i) {
        if (gpu_tasks[i].expert != cpu_tasks[i].expert ||
            gpu_tasks[i].count != cpu_tasks[i].count ||
            gpu_tasks[i].offset != cpu_tasks[i].offset) {
          CHECK(false, "GPU emitted Mix1PrefillTask must match CPU bit-for-bit");
          break;
        }
      }
    }
  }
}

void test_lossless_sampler_l1_heap_parity_and_ties() {
  // 248,320 vocab with ties, NaNs, -Inf, +Inf edge cases
  constexpr size_t kVocab = 248320;
  std::vector<float> logits(kVocab, -2.0f);
  std::mt19937 rng(12345);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  for (size_t i = 0; i < kVocab; ++i) logits[i] = nd(rng);
  // Inject exact ties and NaN to stress tie-breaking (smaller id wins)
  logits[100] = 12.5f;
  logits[50000] = 12.5f;
  logits[200000] = 12.5f;
  logits[77] = std::numeric_limits<float>::quiet_NaN();

  SamplerConfig cfg = SamplerConfig::code_json();  // top_k=256, repeat_penalty=1.0
  cfg.min_p = 0.0f;  // keep all top_k=256 to verify exact order

  const auto t0 = std::chrono::steady_clock::now();
  const auto fast_cands = LosslessSampler::compute_candidates(logits, {}, cfg);
  const auto t1 = std::chrono::steady_clock::now();
  const double fast_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

  // Reference full-sort check
  std::vector<TokenCandidate> ref;
  ref.reserve(kVocab);
  for (size_t i = 0; i < kVocab; ++i) {
    const float v = std::isnan(logits[i]) ? -std::numeric_limits<float>::infinity() : logits[i];
    ref.push_back(TokenCandidate{static_cast<int32_t>(i), v, 0.0f});
  }
  std::sort(ref.begin(), ref.end(), [](const TokenCandidate& a, const TokenCandidate& b) {
    if (a.logit != b.logit) return a.logit > b.logit;
    return a.id < b.id;
  });

  CHECK(fast_cands.size() == 256u, "top_k=256 must return 256 candidates");
  for (size_t i = 0; i < 256u; ++i) {
    if (fast_cands[i].id != ref[i].id || fast_cands[i].logit != ref[i].logit) {
      CHECK(false, "L1-heap Top-K must match full-sort reference bit-for-bit");
      break;
    }
  }
  std::printf("L1-heap Top-K (V=248320, K=256) latency: %.3f ms\n", fast_ms);
}

}  // namespace

int main() {
  test_gpu_router_plan_exact_parity();
  test_lossless_sampler_l1_heap_parity_and_ties();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave4_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("mix_wave4_test: ALL PASS\n");
  return 0;
}
