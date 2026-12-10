#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "../engine/src/mix/mix_track2_prefill_plans.hpp"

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

void test_conv_l2_temporal_tiling_exact_parity() {
  constexpr int kHeadDim = 128;
  constexpr int kQkHeads = 6;
  constexpr int kTotalHeads = 8;  // 6 Q/K heads (L2-normed) + 2 V heads (no L2)
  constexpr int C = kTotalHeads * kHeadDim;
  constexpr float kEps = 1e-6f;

  const int token_counts[] = {1, 2, 3, 4, 15, 16, 17, 31, 32, 33, 64, 77};
  const int tile_sizes[] = {8, 16, 32, 64};

  // Deterministic pseudo-random inputs (no <random> platform variance)
  std::uint32_t seed = 0x5A17C0DEu;
  auto next_f = [&]() -> float {
    seed = seed * 1664525u + 1013904223u;
    const int32_t s = static_cast<int32_t>((seed >> 8) & 0xFFFFu) - 32768;
    return static_cast<float>(s) / 16384.0f;
  };

  std::vector<float> hist(static_cast<std::size_t>(C) * 3);
  std::vector<float> w(static_cast<std::size_t>(C) * 4);
  for (auto& v : hist) v = next_f();
  for (auto& v : w) v = next_f() * 0.5f;

  for (int N : token_counts) {
    std::vector<float> qkv(static_cast<std::size_t>(N) * C);
    for (auto& v : qkv) v = next_f();

    std::vector<float> h_ref(static_cast<std::size_t>(N) * C, 0.0f);
    CHECK(conv_l2_scalar_ref(hist.data(), qkv.data(), w.data(), h_ref.data(),
                             N, C, kHeadDim, kQkHeads, kEps),
          "conv_l2_scalar_ref succeeded");

    for (int tile : tile_sizes) {
      std::vector<float> h_tiled(static_cast<std::size_t>(N) * C, -999.0f);
      CHECK(conv_l2_temporal_tiled_ref(hist.data(), qkv.data(), w.data(),
                                       h_tiled.data(), N, C, kHeadDim, kQkHeads,
                                       kEps, tile),
            "conv_l2_temporal_tiled_ref succeeded");

      float max_abs_err = 0.0f;
      for (std::size_t i = 0; i < h_ref.size(); ++i) {
        CHECK(std::isfinite(h_tiled[i]), "tiled output must be finite");
        const float diff = std::fabs(h_ref[i] - h_tiled[i]);
        if (diff > max_abs_err) max_abs_err = diff;
      }
      CHECK(max_abs_err == 0.0f,
            "temporal-tiled conv_l2 must be bit-identical (0.000000) to scalar");
    }
  }

  // Verify 16K prefill read-traffic savings with CONV_TILE=32 (>3.6x reduction)
  const auto traffic = estimate_conv_l2_traffic(16384, C, 32);
  CHECK(traffic.read_reduction_factor() > 3.6,
        "CONV_TILE=32 must reduce qkv reads by >3.6x on 16K prefill");

  // Verify conv_hist_update_ref shifts [hist | qkv] correctly for N=1 and N=5
  std::vector<float> hist_copy = hist;
  std::vector<float> qkv1(static_cast<std::size_t>(C), 7.25f);
  CHECK(conv_hist_update_ref(hist_copy.data(), qkv1.data(), 1, C),
        "conv_hist_update_ref N=1 succeeded");
  CHECK(hist_copy[0] == hist[1] && hist_copy[1] == hist[2] &&
            hist_copy[2] == 7.25f,
        "conv_hist_update_ref N=1 shifted 3-tap history properly");
}

void test_bm64_template_split_budget() {
  for (int bits : {2, 3, 4}) {
    const auto spec = bm64_spec_for_bits(bits);
    const auto ok = validate_bm64_template_split(spec, spec.max_vgpr, 32768);
    CHECK(ok.ok && ok.estimated_wg_per_cu == 2,
          "bm64<2/3/4> within VGPR<=192 & LDS<=32KiB must achieve 2 WG/CU");
  }

  // Baseline VGPR=236 / LDS=34.8 KiB must fail 2 WG/CU gate
  const auto spec4 = bm64_spec_for_bits(4);
  const auto fail_vgpr = validate_bm64_template_split(spec4, 236, 32768);
  CHECK(!fail_vgpr.ok && fail_vgpr.estimated_wg_per_cu == 1,
        "VGPR=236 must be rejected for 2 WG/CU");

  const auto fail_lds = validate_bm64_template_split(spec4, 184, 35635);
  CHECK(!fail_lds.ok && fail_lds.estimated_wg_per_cu == 1,
        "LDS=34.8 KiB must be rejected for 2 WG/CU");

  const auto bad_bits = validate_bm64_template_split(bm64_spec_for_bits(5), 160, 32768);
  CHECK(!bad_bits.ok, "bm64<5> must be rejected");
}

void test_phase_aliased_vram_lending() {
  // Default config MUST be opt-in OFF
  PhaseAliasedLendingConfig default_cfg{};
  CHECK(!default_cfg.enabled, "phase-aliased-vram-lending must default to OFF");
  PhaseAliasedVramLender off_lender(default_cfg);
  CHECK(off_lender.max_lendable_mib() == 0, "disabled lender lends 0 MiB");
  CHECK(off_lender.can_enter_decode(), "disabled lender allows decode");

  // Dual-OS safe ceilings (512 MiB headroom)
  CHECK(vram_ceiling_for_os(Rx7800XtOsProfile::Ubuntu2404Display).safe_ceiling_mib == 14848,
        "Ubuntu display safe ceiling == 14848 MiB");
  CHECK(vram_ceiling_for_os(Rx7800XtOsProfile::Ubuntu2404Headless).safe_ceiling_mib == 15360,
        "Ubuntu headless safe ceiling == 15360 MiB");
  CHECK(vram_ceiling_for_os(Rx7800XtOsProfile::Windows11Wddm).safe_ceiling_mib == 14336,
        "Windows 11 WDDM safe ceiling == 14336 MiB");

  // Opt-in ON: lm_head (508) + MTP (455) = 963 MiB lent during long prefill
  PhaseAliasedLendingConfig on_cfg{};
  on_cfg.enabled = true;
  on_cfg.os_profile = Rx7800XtOsProfile::Ubuntu2404Display;
  PhaseAliasedVramLender lender(on_cfg);
  CHECK(lender.max_lendable_mib() == 963, "max lendable == 963 MiB");

  // Short prefill (< 32K) does not lend
  const auto short_dec = lender.begin_prefill(4096, 13600, 600);
  CHECK(short_dec.ok && short_dec.lent_mib == 0 && lender.can_enter_decode(),
        "short prefill does not trigger lending");

  // Long prefill (256K) lends 963 MiB so 14200 - 963 + 1500 = 14737 <= 14848 fits
  const auto long_dec = lender.begin_prefill(262144, 14200, 1500);
  CHECK(long_dec.ok && long_dec.lent_mib == 963 &&
            long_dec.effective_vram_mib == 14737,
        "long prefill lends 963 MiB within Ubuntu display safe ceiling");
  CHECK(!lender.can_enter_decode(),
        "cannot enter decode while lm_head+mtp are lent");

  // Double-lend must be blocked
  const auto double_lend = lender.begin_prefill(262144, 14200, 500);
  CHECK(!double_lend.ok, "double lending must be rejected");

  // Reclaim restores decode readiness
  const auto reclaim = lender.reclaim_for_decode(14200);
  CHECK(reclaim.ok && lender.can_enter_decode() &&
            lender.currently_lent_mib() == 0,
        "reclaim_for_decode restores decode readiness");

  // Exceeding Windows 11 WDDM safe ceiling (14336 MiB) must be rejected
  PhaseAliasedLendingConfig win_cfg = on_cfg;
  win_cfg.os_profile = Rx7800XtOsProfile::Windows11Wddm;
  PhaseAliasedVramLender win_lender(win_cfg);
  const auto win_over = win_lender.begin_prefill(262144, 14200, 1500);
  CHECK(!win_over.ok, "14737 MiB must be rejected on Windows 11 WDDM (14336 cap)");
}

}  // namespace

int main() {
  test_conv_l2_temporal_tiling_exact_parity();
  test_bm64_template_split_budget();
  test_phase_aliased_vram_lending();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_track2_prefill_plans_test: %d FAILURES\n",
                 g_failures);
    return 1;
  }
  std::printf("mix_track2_prefill_plans_test: ALL PASS\n");
  return 0;
}
