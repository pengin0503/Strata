#pragma once

#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#include "mix_layer_slab_loader.hpp"
#include "mix_track2_prefill_plans.hpp"
#include "mix_ubuntu_guards.hpp"

namespace strata::mix {

// ============================================================================
// Opt-In Track 2 / Slab Loader / Avalon / Zen 5 CLI & Env Options (Default OFF)
//
// Designed for zero-overhead integration into mix_main.cpp and serve adapters.
// All options default OFF so exact baseline (0.000000 drift) is preserved.
// ============================================================================

struct Track2RuntimeOptions {
  int conv_tile = 0;               // 0 = OFF; valid opt-in: 8, 16, 32, 64
  bool enable_vram_lending = false;
  bool enable_slab_load = false;
  bool enable_avalon_ubatch = false;
  bool headless_igpu_swap = false;  // Ubuntu: 14,848 MiB -> 15,360 MiB
  bool ple_ram_anon_thp = false;    // --ple-io ram (CONFIG_READ_ONLY_THP_FOR_FS=n)
  bool print_status = false;

  bool is_baseline_off() const noexcept {
    return conv_tile == 0 && !enable_vram_lending && !enable_slab_load &&
           !enable_avalon_ubatch && !headless_igpu_swap && !ple_ram_anon_thp;
  }
};

struct Track2CliParseResult {
  bool ok = true;
  Track2RuntimeOptions opts{};
  std::string error{};
};

inline bool parse_env_bool_flag(const char* name) noexcept {
  const char* v = std::getenv(name);
  if (!v || v[0] == '\0') return false;
  const std::string_view sv(v);
  return sv == "1" || sv == "true" || sv == "TRUE" || sv == "on" || sv == "ON";
}

inline Track2CliParseResult parse_track2_options(
    const std::vector<std::string>& args, bool read_process_env = false) {
  Track2CliParseResult res{};

  if (read_process_env) {
    if (const char* ct = std::getenv("STRATA_MIX_CONV_TILE")) {
      if (ct[0] != '\0') {
        const int v = std::atoi(ct);
        if (v != 0 && !is_valid_conv_tile(v)) {
          res.ok = false;
          res.error = "invalid STRATA_MIX_CONV_TILE (expected 0, 8, 16, 32, or 64)";
          return res;
        }
        res.opts.conv_tile = v;
      }
    }
    res.opts.enable_vram_lending = parse_env_bool_flag("STRATA_MIX_VRAM_LENDING");
    res.opts.enable_slab_load = parse_env_bool_flag("STRATA_MIX_SLAB_LOAD");
    res.opts.enable_avalon_ubatch = parse_env_bool_flag("STRATA_MIX_AVALON_UBATCH");
    res.opts.headless_igpu_swap = parse_env_bool_flag("STRATA_MIX_HEADLESS");
    res.opts.ple_ram_anon_thp = parse_env_bool_flag("STRATA_MIX_PLE_RAM_THP");
  }

  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string& a = args[i];
    if (a == "--track2-conv-tile") {
      if (i + 1 >= args.size()) {
        res.ok = false;
        res.error = "--track2-conv-tile requires an integer (8, 16, 32, or 64)";
        return res;
      }
      const int v = std::atoi(args[++i].c_str());
      if (!is_valid_conv_tile(v)) {
        res.ok = false;
        res.error = "invalid --track2-conv-tile value (expected 8, 16, 32, or 64)";
        return res;
      }
      res.opts.conv_tile = v;
    } else if (a == "--track2-vram-lending") {
      res.opts.enable_vram_lending = true;
    } else if (a == "--track2-slab-load") {
      res.opts.enable_slab_load = true;
    } else if (a == "--track2-avalon-ubatch") {
      res.opts.enable_avalon_ubatch = true;
    } else if (a == "--track2-headless") {
      res.opts.headless_igpu_swap = true;
    } else if (a == "--track2-ple-ram-thp") {
      res.opts.ple_ram_anon_thp = true;
    } else if (a == "--track2-status") {
      res.opts.print_status = true;
    }
  }

  return res;
}

inline PhaseAliasedLendingConfig make_lending_config(
    const Track2RuntimeOptions& opts) noexcept {
  PhaseAliasedLendingConfig cfg{};
  cfg.enabled = opts.enable_vram_lending;
  cfg.os_profile = opts.headless_igpu_swap
                       ? Rx7800XtOsProfile::Ubuntu2404Headless
                       : Rx7800XtOsProfile::Ubuntu2404Display;
  return cfg;
}

inline SlabLoaderConfig make_slab_loader_config(
    const Track2RuntimeOptions& opts) noexcept {
  SlabLoaderConfig cfg{};
  cfg.enabled = opts.enable_slab_load;
  const std::uint64_t ceil_mib = opts.headless_igpu_swap ? 15360ULL : 14848ULL;
  cfg.vram_safe_ceiling_bytes = ceil_mib * 1024ULL * 1024ULL;
  return cfg;
}

inline AvalonUbatchConfig make_avalon_config(
    const Track2RuntimeOptions& opts) noexcept {
  AvalonUbatchConfig cfg{};
  cfg.enabled = opts.enable_avalon_ubatch;
  cfg.headless_igpu_swap = opts.headless_igpu_swap;
  return cfg;
}

inline std::string format_track2_status(const Track2RuntimeOptions& opts) {
  return std::string("track2[baseline_off=") +
         (opts.is_baseline_off() ? "1" : "0") +
         " conv_tile=" + std::to_string(opts.conv_tile) +
         " vram_lending=" + (opts.enable_vram_lending ? "1" : "0") +
         " slab_load=" + (opts.enable_slab_load ? "1" : "0") +
         " avalon_ubatch=" + (opts.enable_avalon_ubatch ? "1" : "0") +
         " headless=" + (opts.headless_igpu_swap ? "1" : "0") +
         " ple_ram_thp=" + (opts.ple_ram_anon_thp ? "1" : "0") + "]";
}

}  // namespace strata::mix
