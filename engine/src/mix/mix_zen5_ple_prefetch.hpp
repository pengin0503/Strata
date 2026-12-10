#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace strata::mix {

// ============================================================================
// Zen 5 (Ryzen 7 9700X) PleTable Software-Prefetch & 8-Physical-Core Gather
// (Item #15: -march=znver5 + prefetch + taskset -c 0-7 + --ple-io ram)
//
// C++17 Header-Only, Zero External Dependencies, Opt-In (Default OFF).
//
// Key Ubuntu 24.04.5 LTS host findings:
//   - CONFIG_READ_ONLY_THP_FOR_FS=n => MADV_HUGEPAGE on ext4 file mmap is a
//     no-op; anonymous RAM copy (--ple-io ram) is required for 2 MiB THP.
//   - Ryzen 7 9700X has 8 physical Zen 5 cores (16 SMT threads). Capping PLE
//     gather threads to <= 8 physical cores avoids SMT cache thrashing on
//     random DDR5-5600 PLE lookups.
// ============================================================================

inline constexpr std::size_t kZen5PhysicalCores = 8;
inline constexpr std::size_t kPleQ51GroupSize = 32;

struct PleQ51Block {
  float scale = 0.0f;
  float min_val = 0.0f;
  std::uint32_t qh = 0;           // 32 high bits (1 bit per weight)
  std::uint8_t qs[16]{};          // 32 low nibbles (4 bits per weight)
};

struct Zen5PlePrefetchConfig {
  bool enabled = false;           // Opt-in (default OFF)
  std::size_t num_threads = 8;    // Clamped to [1, 8] physical Zen 5 cores
  std::size_t prefetch_ahead = 2; // Software prefetch distance in rows
  bool use_anonymous_ram_thp = false;
  bool kernel_ro_thp_for_fs = false;  // Ubuntu 24.04.5 LTS: CONFIG_READ_ONLY_THP_FOR_FS=n
};

struct PleThpAdvice {
  bool thp_effective = false;
  std::string mode{};
  std::string note{};
};

inline PleThpAdvice evaluate_ubuntu_ple_thp_advice(
    const Zen5PlePrefetchConfig& cfg) {
  PleThpAdvice adv{};
  if (cfg.use_anonymous_ram_thp) {
    adv.thp_effective = true;
    adv.mode = "anonymous_ram_thp (--ple-io ram)";
    adv.note = "2 MiB THP active on anonymous DDR5 RAM buffer";
    return adv;
  }
  if (cfg.kernel_ro_thp_for_fs) {
    adv.thp_effective = true;
    adv.mode = "file_mmap_thp";
    adv.note = "kernel supports read-only file THP";
    return adv;
  }
  adv.thp_effective = false;
  adv.mode = "file_mmap_4k_only";
  adv.note =
      "CONFIG_READ_ONLY_THP_FOR_FS=n: MADV_HUGEPAGE on ext4 mmap has no effect; pass --ple-io ram for 2 MiB THP";
  return adv;
}

inline void software_prefetch_ro(const void* addr) noexcept {
#if defined(__GNUC__) || defined(__clang__)
  __builtin_prefetch(addr, 0, 1);
#else
  (void) addr;
#endif
}

inline void dequantize_ple_q51_row_scalar(const PleQ51Block* row_blocks,
                                          std::size_t blocks_per_row,
                                          float* out_row) noexcept {
  for (std::size_t b = 0; b < blocks_per_row; ++b) {
    const auto& blk = row_blocks[b];
    const float d = blk.scale;
    const float m = blk.min_val;
    float* dst = out_row + b * kPleQ51GroupSize;
    for (std::size_t j = 0; j < 16; ++j) {
      const std::uint8_t packed = blk.qs[j];
      const std::uint32_t lo = (packed & 0x0Fu) | (((blk.qh >> j) & 1u) << 4u);
      const std::uint32_t hi =
          ((packed >> 4u) & 0x0Fu) | (((blk.qh >> (j + 16u)) & 1u) << 4u);
      dst[j] = static_cast<float>(lo) * d + m;
      dst[j + 16] = static_cast<float>(hi) * d + m;
    }
  }
}

// Baseline single-thread scalar PLE batch gather.
inline bool ple_gather_q51_scalar(const PleQ51Block* table,
                                  std::size_t vocab_rows,
                                  std::size_t blocks_per_row,
                                  const std::uint32_t* token_ids,
                                  std::size_t n_tokens,
                                  float* out_embeddings) noexcept {
  if (!table || !token_ids || !out_embeddings || vocab_rows == 0 ||
      blocks_per_row == 0) {
    return false;
  }
  const std::size_t dim = blocks_per_row * kPleQ51GroupSize;
  for (std::size_t t = 0; t < n_tokens; ++t) {
    const std::uint32_t id = token_ids[t];
    if (id >= vocab_rows) return false;
    dequantize_ple_q51_row_scalar(
        table + static_cast<std::size_t>(id) * blocks_per_row, blocks_per_row,
        out_embeddings + t * dim);
  }
  return true;
}

// Zen 5 software-prefetched & physical-core-partitioned PLE batch gather.
// Produces bit-identical (0.000000 max abs error) output to ple_gather_q51_scalar.
inline bool ple_gather_q51_zen5_prefetched(const PleQ51Block* table,
                                           std::size_t vocab_rows,
                                           std::size_t blocks_per_row,
                                           const std::uint32_t* token_ids,
                                           std::size_t n_tokens,
                                           float* out_embeddings,
                                           const Zen5PlePrefetchConfig& cfg = {}) {
  if (!table || !token_ids || !out_embeddings || vocab_rows == 0 ||
      blocks_per_row == 0) {
    return false;
  }
  for (std::size_t t = 0; t < n_tokens; ++t) {
    if (token_ids[t] >= vocab_rows) return false;
  }
  if (!cfg.enabled || n_tokens == 0) {
    return ple_gather_q51_scalar(table, vocab_rows, blocks_per_row, token_ids,
                                 n_tokens, out_embeddings);
  }

  const std::size_t dim = blocks_per_row * kPleQ51GroupSize;
  const std::size_t capped_threads =
      std::max<std::size_t>(1, std::min(cfg.num_threads, kZen5PhysicalCores));
  const std::size_t workers = std::min(capped_threads, n_tokens);
  const std::size_t ahead = cfg.prefetch_ahead;

  auto run_range = [&](std::size_t begin_t, std::size_t end_t) {
    for (std::size_t t = begin_t; t < end_t; ++t) {
      if (ahead > 0 && t + ahead < end_t) {
        const std::uint32_t next_id = token_ids[t + ahead];
        software_prefetch_ro(
            table + static_cast<std::size_t>(next_id) * blocks_per_row);
      }
      const std::uint32_t id = token_ids[t];
      dequantize_ple_q51_row_scalar(
          table + static_cast<std::size_t>(id) * blocks_per_row, blocks_per_row,
          out_embeddings + t * dim);
    }
  };

  if (workers == 1) {
    run_range(0, n_tokens);
    return true;
  }

  std::vector<std::thread> threads;
  threads.reserve(workers);
  const std::size_t chunk = (n_tokens + workers - 1) / workers;
  for (std::size_t w = 0; w < workers; ++w) {
    const std::size_t b = w * chunk;
    if (b >= n_tokens) break;
    const std::size_t e = std::min(n_tokens, b + chunk);
    threads.emplace_back(run_range, b, e);
  }
  for (auto& th : threads) th.join();
  return true;
}

}  // namespace strata::mix
