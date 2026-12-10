#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "../engine/src/mix/mix_track2_cli_options.hpp"
#include "../engine/src/mix/mix_zen5_ple_prefetch.hpp"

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

void test_track2_cli_options_default_off_and_parsing() {
  const auto empty = parse_track2_options({}, false);
  CHECK(empty.ok && empty.opts.is_baseline_off(),
        "Track 2 CLI options must default to baseline OFF");

  const auto on = parse_track2_options(
      {"--track2-conv-tile", "32", "--track2-vram-lending", "--track2-slab-load",
       "--track2-avalon-ubatch", "--track2-headless", "--track2-ple-ram-thp",
       "--track2-status"},
      false);
  CHECK(on.ok && !on.opts.is_baseline_off(), "valid Track 2 flags must parse");
  CHECK(on.opts.conv_tile == 32 && on.opts.enable_vram_lending &&
            on.opts.enable_slab_load && on.opts.enable_avalon_ubatch &&
            on.opts.headless_igpu_swap && on.opts.ple_ram_anon_thp,
        "all parsed Track 2 flags must be set");

  const auto lend_cfg = make_lending_config(on.opts);
  CHECK(lend_cfg.enabled &&
            lend_cfg.os_profile == Rx7800XtOsProfile::Ubuntu2404Headless,
        "headless flag must map lending ceiling to Ubuntu2404Headless (15,360 MiB)");

  const auto slab_cfg = make_slab_loader_config(on.opts);
  CHECK(slab_cfg.enabled &&
            slab_cfg.vram_safe_ceiling_bytes == 15360ULL * 1024ULL * 1024ULL,
        "headless flag must map slab ceiling to 15,360 MiB");

  const auto bad_tile = parse_track2_options({"--track2-conv-tile", "12"}, false);
  CHECK(!bad_tile.ok, "invalid conv_tile=12 must be rejected");
}

void test_zen5_ple_prefetch_bit_exact_and_thp_advice() {
  Zen5PlePrefetchConfig mmap_cfg{};
  const auto adv_mmap = evaluate_ubuntu_ple_thp_advice(mmap_cfg);
  CHECK(!adv_mmap.thp_effective,
        "ext4 file mmap without CONFIG_READ_ONLY_THP_FOR_FS must warn THP ineffective");

  Zen5PlePrefetchConfig ram_cfg{};
  ram_cfg.use_anonymous_ram_thp = true;
  const auto adv_ram = evaluate_ubuntu_ple_thp_advice(ram_cfg);
  CHECK(adv_ram.thp_effective,
        "anonymous RAM (--ple-io ram) must report 2 MiB THP effective");

  constexpr std::size_t kVocab = 512;
  constexpr std::size_t kBlocks = 8;
  constexpr std::size_t kDim = kBlocks * kPleQ51GroupSize;
  std::vector<PleQ51Block> table(kVocab * kBlocks);

  std::uint32_t seed = 0x9700BEEFu;
  auto next_u32 = [&]() -> std::uint32_t {
    seed = seed * 1664525u + 1013904223u;
    return seed;
  };
  for (auto& blk : table) {
    blk.scale = static_cast<float>((next_u32() & 0xFFu) + 1u) / 1024.0f;
    blk.min_val = -0.5f + static_cast<float>(next_u32() & 0xFFu) / 256.0f;
    blk.qh = next_u32();
    for (int j = 0; j < 16; ++j) {
      blk.qs[j] = static_cast<std::uint8_t>(next_u32() & 0xFFu);
    }
  }

  constexpr std::size_t kTokens = 257;
  std::vector<std::uint32_t> token_ids(kTokens);
  for (std::size_t t = 0; t < kTokens; ++t) {
    token_ids[t] = next_u32() % kVocab;
  }

  std::vector<float> ref_out(kTokens * kDim, 0.0f);
  std::vector<float> zen5_out(kTokens * kDim, -1.0f);

  CHECK(ple_gather_q51_scalar(table.data(), kVocab, kBlocks, token_ids.data(),
                              kTokens, ref_out.data()),
        "scalar PLE gather succeeded");

  Zen5PlePrefetchConfig zcfg{};
  zcfg.enabled = true;
  zcfg.num_threads = 16;
  zcfg.prefetch_ahead = 2;
  CHECK(ple_gather_q51_zen5_prefetched(table.data(), kVocab, kBlocks,
                                       token_ids.data(), kTokens,
                                       zen5_out.data(), zcfg),
        "Zen 5 prefetched 8-core PLE gather succeeded");

  float max_err = 0.0f;
  for (std::size_t i = 0; i < ref_out.size(); ++i) {
    const float d = std::fabs(ref_out[i] - zen5_out[i]);
    if (d > max_err) max_err = d;
  }
  CHECK(max_err == 0.0f,
        "Zen 5 prefetched 8-core PLE gather must be bit-identical (0.000000) to scalar");

  token_ids[10] = static_cast<std::uint32_t>(kVocab + 5);
  CHECK(!ple_gather_q51_zen5_prefetched(table.data(), kVocab, kBlocks,
                                        token_ids.data(), kTokens,
                                        zen5_out.data(), zcfg),
        "out-of-bounds token ID must be rejected");
}

}  // namespace

int main() {
  test_track2_cli_options_default_off_and_parsing();
  test_zen5_ple_prefetch_bit_exact_and_thp_advice();
  if (g_failures > 0) {
    std::fprintf(stderr, "mix_track2_cli_and_zen5_ple_test: %d FAILURES\n",
                 g_failures);
    return 1;
  }
  std::printf("mix_track2_cli_and_zen5_ple_test: ALL PASS\n");
  return 0;
}
