// engine/include/strata/core/nvme_expert_prefetch_plan.hpp
// Shared 32 GB DDR5 + NVMe 3-tier MoE expert prefetch & telemetry helper for
// Qwen4-35B-A3B (40L, 256E) and Qwen4-Flash (48L, 512E, 10 routed + 1 shared).
//
// Bridges unwired Strata primitives:
//   - core/mira_tier_policy.hpp   (mira_admission_score)
//   - core/router_lookahead_v2.hpp (LookaheadPrediction / LatestLookaheadMailbox)
//
// Design goals (for permanent 32 GB DDR5 + 14.50 GiB Safe HIP Cap + NVMe hosts):
//   1. Phase-split hit-rate tracking (prefill vs steady-state decode never conflated).
//   2. Router-lookahead priority queue: ranks predicted Layer L+1 misses by
//      mira_admission_score so coalesced single-blob NVMe reads maximize hit yield.
//   3. Zero heap allocation on the hot path; strictly opt-in (PR #11 Wave 2).
#pragma once

#include "strata/core/mira_tier_policy.hpp"
#include "strata/core/router_lookahead_v2.hpp"

#include <algorithm>
#include <array>
#include <cstdint>

namespace strata::core {

struct PhaseSplitHitStats {
    uint64_t prefill_hits = 0;
    uint64_t prefill_misses = 0;
    uint64_t decode_vram_hits = 0;
    uint64_t decode_ram_hits = 0;
    uint64_t decode_nvme_reads = 0;

    void record_prefill(bool hit) noexcept {
        if (hit) ++prefill_hits; else ++prefill_misses;
    }
    void record_decode(bool vram_hit, bool ram_hit) noexcept {
        if (vram_hit) ++decode_vram_hits;
        else if (ram_hit) ++decode_ram_hits;
        else ++decode_nvme_reads;
    }

    double decode_memory_hit_rate() const noexcept {
        const uint64_t tot = decode_vram_hits + decode_ram_hits + decode_nvme_reads;
        if (tot == 0) return 1.0;
        return static_cast<double>(decode_vram_hits + decode_ram_hits) / static_cast<double>(tot);
    }

    double prefill_hit_rate() const noexcept {
        const uint64_t tot = prefill_hits + prefill_misses;
        if (tot == 0) return 1.0;
        return static_cast<double>(prefill_hits) / static_cast<double>(tot);
    }
};

struct PrefetchJob {
    int32_t layer = -1;
    int32_t expert = -1;
    float priority = 0.0f;
};

struct PrefetchBatch {
    std::array<PrefetchJob, 16> jobs{};
    int count = 0;
};

/// Build a deduplicated, priority-sorted NVMe/RAM prefetch batch for Layer `next_layer`
/// from a `LookaheadPrediction`, filtering out experts already resident in VRAM.
/// `is_vram_resident(layer, expert)` and `ema_freq(layer, expert)` are caller callbacks.
template <typename ResidentFn, typename EmaFn>
inline PrefetchBatch build_lookahead_prefetch_batch(
    int32_t next_layer,
    const LookaheadPrediction& pred,
    int max_jobs,
    ResidentFn&& is_vram_resident,
    EmaFn&& ema_freq,
    float mira_alpha = 0.7f) noexcept {
    PrefetchBatch out{};
    const int k = static_cast<int>(std::min<size_t>({pred.experts.size(), pred.confidences.size(), 16}));
    const int cap = std::max(0, std::min(max_jobs, 16));
    if (next_layer < 0 || k <= 0 || cap == 0) return out;

    std::array<PrefetchJob, 16> tmp{};
    int n = 0;
    for (int i = 0; i < k; ++i) {
        const int32_t ex = static_cast<int32_t>(pred.experts[static_cast<size_t>(i)]);
        if (ex < 0) continue;
        if (is_vram_resident(next_layer, ex)) continue;
        // Deduplicate
        bool dup = false;
        for (int j = 0; j < n; ++j) {
            if (tmp[j].expert == ex) { dup = true; break; }
        }
        if (dup) continue;
        const float score = mira_admission_score(ema_freq(next_layer, ex), pred.confidences[static_cast<size_t>(i)], mira_alpha);
        tmp[n++] = PrefetchJob{next_layer, ex, score};
    }

    std::sort(tmp.begin(), tmp.begin() + n, [](const PrefetchJob& a, const PrefetchJob& b) {
        return a.priority > b.priority;
    });

    out.count = std::min(n, cap);
    for (int i = 0; i < out.count; ++i) out.jobs[i] = tmp[i];
    return out;
}

}  // namespace strata::core
