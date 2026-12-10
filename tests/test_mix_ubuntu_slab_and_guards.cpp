#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../engine/src/mix/mix_layer_slab_loader.hpp"
#include "../engine/src/mix/mix_ubuntu_guards.hpp"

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

void test_layer_slab_loader_20480_to_40() {
  // Build 40 layers x 512 tensors = 20,480 tensors (matching Qwen4-35B-A3B layout)
  constexpr std::uint32_t kLayers = 40;
  constexpr std::uint32_t kTensorsPerLayer = 512;
  std::vector<TensorSliceDesc> descs;
  descs.reserve(static_cast<std::size_t>(kLayers) * kTensorsPerLayer);
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    for (std::uint32_t t = 0; t < kTensorsPerLayer; ++t) {
      // Mix unaligned and aligned tensor sizes (13 KiB..65 KiB)
      const std::size_t sz = 13312 + ((l * 31 + t * 17) % 511) * 100 + (t % 13);
      descs.push_back(TensorSliceDesc{l, t, sz});
    }
  }

  // Default OFF preserves 1:1 copy count
  SlabLoaderConfig off_cfg{};
  CHECK(!off_cfg.enabled, "slab loader must default to OFF");
  const auto off_plan = build_layer_slab_plan(descs, off_cfg);
  CHECK(off_plan.ok && !off_plan.coalesced &&
            off_plan.coalesced_copy_calls == 20480,
        "OFF plan must preserve 20,480 copy calls");

  // Opt-in ON coalesces 20,480 -> 40 layer slabs with 256B alignment
  SlabLoaderConfig on_cfg{};
  on_cfg.enabled = true;
  const auto on_plan = build_layer_slab_plan(descs, on_cfg);
  CHECK(on_plan.ok && on_plan.coalesced, "ON plan must succeed");
  CHECK(on_plan.original_copy_calls == 20480 && on_plan.coalesced_copy_calls == 40,
        "must coalesce 20,480 copy calls into 40 layer slabs");
  CHECK(on_plan.copy_call_reduction_factor() == 512.0,
        "reduction factor must be exactly 512x");
  CHECK(on_plan.padding_overhead_pct() < 1.0,
        "256B alignment padding overhead must stay < 1%");

  for (const auto& lp : on_plan.layers) {
    CHECK((lp.total_slab_bytes % kGpuSlabAlignment) == 0,
          "layer slab total size must be 256B aligned");
    for (const auto& p : lp.placements) {
      CHECK((p.slab_offset % kGpuSlabAlignment) == 0,
            "every tensor offset must be 256B aligned");
    }
  }

  // Byte-exact pack & verify round-trip on layer 0 (512 tensors)
  const auto& layer0 = on_plan.layers[0];
  std::vector<std::vector<std::uint8_t>> payloads(layer0.placements.size());
  std::vector<const std::uint8_t*> ptrs(layer0.placements.size(), nullptr);
  for (std::size_t i = 0; i < layer0.placements.size(); ++i) {
    payloads[i].resize(layer0.placements[i].byte_size);
    for (std::size_t b = 0; b < payloads[i].size(); ++b) {
      payloads[i][b] = static_cast<std::uint8_t>((i * 37 + b * 13) & 0xFFu);
    }
    ptrs[i] = payloads[i].data();
  }
  std::vector<std::uint8_t> slab;
  CHECK(pack_layer_slab(layer0, ptrs, slab), "pack_layer_slab succeeded");
  CHECK(verify_layer_slab_byte_exact(layer0, ptrs, slab),
        "packed slab must be 100% byte-exact");

  // Flipping 1 byte must fail verification
  slab[layer0.placements[7].slab_offset + 5] ^= 0x01u;
  CHECK(!verify_layer_slab_byte_exact(layer0, ptrs, slab),
        "1-byte corruption must be detected");

  // VRAM safe ceiling guard must reject oversized slab plans
  SlabLoaderConfig tight_cfg = on_cfg;
  tight_cfg.vram_safe_ceiling_bytes = on_plan.total_slab_bytes - 1;
  const auto over = build_layer_slab_plan(descs, tight_cfg);
  CHECK(!over.ok, "plan exceeding VRAM safe ceiling must be rejected");
}

void test_avalon_dynamic_ubatch_and_oom_fallback() {
  AvalonUbatchConfig default_cfg{};
  CHECK(!default_cfg.enabled, "Avalon dynamic ubatch must default to OFF");

  AvalonUbatchConfig cfg{};
  cfg.enabled = true;
  cfg.headless_igpu_swap = false;  // Ubuntu Display 14,848 MiB

  // 16K ctx -> large ubatch fast path
  const auto d16 = plan_avalon_dynamic_ubatch(16384, cfg);
  CHECK(d16.ok && !d16.fallback_used && d16.ubatch_tokens >= 2048,
        "16K ctx on Ubuntu Display must pick large ubatch (>=2048)");

  // 256K ctx on Display: fixed = 12738 + 1966.08 + 256 = 14960.08 > 14848 -> REJECT
  const auto d256_disp = plan_avalon_dynamic_ubatch(262144, cfg);
  CHECK(!d256_disp.ok && d256_disp.fallback_used,
        "256K ctx on Display exceeds 14,848 MiB safe ceiling and must reject");

  // 256K ctx on Headless (+512 MiB -> 15,360 MiB): avail ~399.9 MiB -> fits!
  AvalonUbatchConfig headless_cfg = cfg;
  headless_cfg.headless_igpu_swap = true;
  const auto d256_hl = plan_avalon_dynamic_ubatch(262144, headless_cfg);
  CHECK(d256_hl.ok && !d256_hl.fallback_used && d256_hl.ubatch_tokens >= 512,
        "256K ctx on Headless must succeed safely");

  // Red-Team P1 #8: headroom < ws(128) (=64 MiB) -> fallback to 64 (32 MiB)
  AvalonUbatchConfig tight64 = cfg;
  tight64.vram_lora_mib = 1800.0;  // leaves ~54 MiB at 0K, ~42 MiB at 1.5K
  const auto fb64 = plan_avalon_dynamic_ubatch(1024, tight64);
  CHECK(fb64.ok && fb64.fallback_used && fb64.ubatch_tokens == 64 &&
            !fb64.warning.empty(),
        "headroom between 32 and 64 MiB must fall back to ubatch=64 with warning");

  // Headroom between 16 and 32 MiB -> fallback to 32 (16 MiB)
  AvalonUbatchConfig tight32 = cfg;
  tight32.vram_lora_mib = 1825.0;  // leaves ~21 MiB
  const auto fb32 = plan_avalon_dynamic_ubatch(1024, tight32);
  CHECK(fb32.ok && fb32.fallback_used && fb32.ubatch_tokens == 32 &&
            !fb32.warning.empty(),
        "headroom between 16 and 32 MiB must fall back to ubatch=32 with warning");
}

void test_decode_vgpr_and_precision_guards() {
  // Item #4: Decode moe_dedup <= 128 VGPR (12 waves/SIMD) vs 152 VGPR (10 waves/SIMD)
  const auto ok128 = check_decode_moe_vgpr_budget(128);
  CHECK(ok128.ok && ok128.estimated_waves_per_simd == 12,
        "128 VGPR must pass for 12 waves/SIMD");
  const auto fail152 = check_decode_moe_vgpr_budget(152);
  CHECK(!fail152.ok && fail152.estimated_waves_per_simd == 10,
        "152 VGPR must fail 12 waves/SIMD gate");

  // Red-Team P1 #5: p_h/p_gu BF16 allowed, FP16 strictly forbidden
  CHECK(validate_prefill_activation_dtype(ActivationDtype::BF16, 90000.0f).allowed,
        "BF16 must be allowed even for outliers > 65504");
  CHECK(!validate_prefill_activation_dtype(ActivationDtype::FP16, 10.0f).allowed,
        "FP16 must be strictly forbidden for p_h/p_gu activations");

  // Red-Team P1 #9: Prefill LoRA FP16 z vs Decode FP32 z parity
  constexpr int kIn = 32, kRank = 8, kOut = 16;
  std::vector<float> x(kIn, 0.25f);
  std::vector<float> A(kRank * kIn, 0.05f);
  std::vector<float> B(kOut * kRank, 0.1f);
  const auto par_ok = check_lora_prefill_fp16_vs_decode_fp32_z(
      x, A, B, kIn, kRank, kOut, 0.5f, 1e-3);
  CHECK(par_ok.ok && !par_ok.fp16_overflowed && par_ok.rel_l2_err < 1e-3,
        "well-scaled LoRA FP16 z must match FP32 z within 1e-3 rel L2");

  // Overflow case: z > 65504 must be caught
  std::vector<float> x_huge(kIn, 50000.0f);
  const auto par_ovf = check_lora_prefill_fp16_vs_decode_fp32_z(
      x_huge, A, B, kIn, kRank, kOut, 0.5f, 1e-3);
  CHECK(!par_ovf.ok && par_ovf.fp16_overflowed,
        "LoRA FP16 z overflow (>65504) must be rejected");
}

}  // namespace

int main() {
  test_layer_slab_loader_20480_to_40();
  test_avalon_dynamic_ubatch_and_oom_fallback();
  test_decode_vgpr_and_precision_guards();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_ubuntu_slab_and_guards_test: %d FAILURES\n",
                 g_failures);
    return 1;
  }
  std::printf("mix_ubuntu_slab_and_guards_test: ALL PASS\n");
  return 0;
}
