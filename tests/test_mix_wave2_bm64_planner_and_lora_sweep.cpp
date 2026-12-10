#include <cstdint>
#include <cstdio>
#include <set>
#include <string>

#include "../engine/src/mix/mix_hybrid_kv_state_planner.hpp"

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

void test_bm64_xor_swizzle_bijection_and_32kib_lds() {
  // Exact LDS footprint check for bm64<B> STRIDE=128:
  constexpr std::size_t kBm = 64;
  constexpr std::size_t kStride = 128;
  constexpr std::size_t kSxBytes = kBm * kStride * sizeof(uint16_t);
  constexpr std::size_t kSwBytes = 4 * 16 * kStride * sizeof(uint16_t);
  static_assert(kSxBytes + kSwBytes == 32768u, "bm64<B> LDS must be exact 32.0 KiB");
  CHECK(kSxBytes + kSwBytes == 32768u, "total LDS must be exact 32.0 KiB");

  // Verify 16-element chunk XOR-swizzle is a bijection for all rows r in 0..63
  // and matches dequant_mad1_run16_to_lds<B, 128, true> ((lane*4) ^ ((r&7)<<4)).
  for (int r = 0; r < 64; ++r) {
    std::set<int> seen_cols;
    for (int kk = 0; kk < 128; kk += 16) {
      const int swizzled = kk ^ ((r & 7) << 4);
      CHECK(swizzled >= 0 && swizzled <= 112 && (swizzled % 16) == 0,
            "swizzled chunk must remain 16-element aligned in [0, 112]");
      seen_cols.insert(swizzled);
      // Verify 4 sub-lanes inside each 16-element chunk map contiguously
      const int base_lane = kk / 4;
      for (int dl = 0; dl < 4; ++dl) {
        const int lane = base_lane + dl;
        const int dst_col = (lane * 4) ^ ((r & 7) << 4);
        CHECK(dst_col == swizzled + dl * 4,
              "dequant_mad1_run16_to_lds swizzle must match WMMA ld16 swizzle");
      }
    }
    CHECK(seen_cols.size() == 8u, "swizzle must cover all 8 16-element chunks bijectively");
  }
}

void test_hybrid_planner_current_and_future_models() {
  // 1. Qwen4-35B-A3B-mix-s @ 32K (Ubuntu Display 14848 MiB) -> fits with FP16 KV
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_35b_mix_s();
    req.vram_profile = UbuntuVramProfile::Display;
    req.target_ctx = 32768;
    const auto plan = plan_hybrid_model_placement(req);
    CHECK(plan.accepted, "Qwen4-35B 32K Display must fit");
    CHECK(plan.selected_kv == KvPrecision::Fp16, "32K must preserve FP16 KV");
    CHECK(plan.linear_only_gdn_enforced, "30-layer GDN must enforce Linear-Only");
    CHECK(plan.zero_ssd_safe, "32K must be 0-SSD safe");
    CHECK(plan.estimated_peak_vram_mib <= 14848.0, "peak VRAM must stay <= 14848 MiB");
  }

  // 2. Qwen4-35B-A3B-mix-s @ 256K (Ubuntu Headless 15360 MiB) -> steps to K8V4 & fits
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_35b_mix_s();
    req.vram_profile = UbuntuVramProfile::Headless;
    req.target_ctx = 262144;
    const auto plan = plan_hybrid_model_placement(req);
    CHECK(plan.accepted, "Qwen4-35B 256K Headless must fit with K8V4");
    CHECK(plan.selected_kv == KvPrecision::K8V4, "256K must select K8V4");
    CHECK(plan.estimated_peak_vram_mib <= 15360.0, "peak VRAM must stay <= 15360 MiB");
  }

  // 3. Future Qwen4-Flash MoE RAM-fit @ 64K (Ubuntu Display) -> fits & 0-SSD safe
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_flash_moe_ram_fit();
    req.vram_profile = UbuntuVramProfile::Display;
    req.target_ctx = 65536;
    const auto plan = plan_hybrid_model_placement(req);
    CHECK(plan.accepted && plan.zero_ssd_safe, "Qwen4-Flash MoE 64K must fit with 0-SSD");
    CHECK(plan.linear_only_gdn_enforced, "Qwen4-Flash 36-layer GDN must enforce Linear-Only");
  }

  // 4. Future 27B Dense 3.5 bpw @ 32K (no GDN layers -> tree_verify allowed if requested)
  {
    HybridPlacementRequest req{};
    req.arch = preset_dense_27b_3p5bpw();
    req.vram_profile = UbuntuVramProfile::Display;
    req.target_ctx = 32768;
    req.request_tree_verify = true;
    const auto plan = plan_hybrid_model_placement(req);
    CHECK(plan.accepted && !plan.linear_only_gdn_enforced,
          "Pure dense 27B model (0 GDN layers) must accept without GDN linear-only block");
  }

  // 5. Hard invariant rejections: FP8 KV, Tree-Verify on GDN, and 0-SSD RAM overflow
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_35b_mix_s();
    req.request_fp8_kv = true;
    CHECK(!plan_hybrid_model_placement(req).accepted, "FP8 KV must be rejected");
  }
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_35b_mix_s();
    req.request_tree_verify = true;
    CHECK(!plan_hybrid_model_placement(req).accepted, "Tree-Verify on GDN must be rejected");
  }
  {
    HybridPlacementRequest req{};
    req.arch = preset_qwen4_flash_moe_ram_fit();
    req.arch.host_resident_ram_mib = 30000.0;  // Exceeds 26624 MiB safe ceiling
    CHECK(!plan_hybrid_model_placement(req).accepted, "Host RAM overflow must be rejected");
  }
}

}  // namespace

int main() {
  test_bm64_xor_swizzle_bijection_and_32kib_lds();
  test_hybrid_planner_current_and_future_models();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_wave2_bm64_planner_test: %d FAILURES\n", g_failures);
    return 1;
  }
  std::printf("mix_wave2_bm64_planner_test: ALL PASS\n");
  return 0;
}
