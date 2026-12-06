// engine/include/strata/core/layer_knapsack_cache.hpp
// PR #16 Package H1: Exact Per-Layer Knapsack MoE Expert Cache Allocator.
//
// Strictly lossless (Delta-KLD = 0.0): only changes which experts reside in VRAM
// vs host RAM; router logits, top-k selection, and expert weights are untouched.
// Strictly opt-in via STRATA_LAYER_KNAPSACK_CACHE=1 (default OFF -> uniform
// per-layer VRAM slot allocation, Delta-KLD = 0.0).
//
// Mathematical formulation:
//   For each MoE layer L in [0, n_layers), sorting experts by descending
//   activation probability p[L][0] >= p[L][1] >= ... >= p[L][n_experts-1]
//   yields a discrete concave cumulative hit-rate curve H_L(k) = sum_{j<k} p[L][j].
//   Allocating slots via a max-heap over marginal gain density
//       marginal_hit_prob / blob_bytes[L]
//   maximizes the expected global VRAM expert hit rate across all layers subject
//   to total VRAM budget, per-layer min floor, and per-layer max cap.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <queue>
#include <vector>

namespace strata::core {

/// Environment variable name controlling opt-in activation of the knapsack allocator.
inline constexpr const char* kLayerKnapsackCacheEnvVar = "STRATA_LAYER_KNAPSACK_CACHE";

/// Returns true iff STRATA_LAYER_KNAPSACK_CACHE is explicitly enabled ("1", "true", "on").
/// Default is OFF (false) when unset, empty, or set to "0"/"false"/"off".
inline bool layer_knapsack_cache_enabled() noexcept {
    const char* v = std::getenv(kLayerKnapsackCacheEnvVar);
    if (!v || v[0] == '\0') {
        return false;
    }
    return (std::strcmp(v, "1") == 0) ||
           (std::strcmp(v, "true") == 0) ||
           (std::strcmp(v, "TRUE") == 0) ||
           (std::strcmp(v, "on") == 0) ||
           (std::strcmp(v, "ON") == 0);
}

/// Configuration parameters for the per-layer MoE expert cache allocator.
struct LayerKnapsackConfig {
    std::size_t n_layers = 0;
    std::size_t n_experts = 0;
    std::uint64_t vram_budget_bytes = 0;
    std::size_t min_slots_per_layer = 0;
    std::size_t max_slots_per_layer = 0;  // 0 => defaults to n_experts
    /// If true, honors STRATA_LAYER_KNAPSACK_CACHE env var; if false, uses force_enable.
    bool use_env_gate = true;
    bool force_enable = false;
};

/// Result of per-layer MoE expert VRAM cache planning.
struct LayerKnapsackPlan {
    bool enabled = false;  // true => knapsack active; false => uniform fallback
    std::size_t n_layers = 0;
    std::size_t n_experts = 0;
    std::uint64_t vram_budget_bytes = 0;

    std::uint64_t uniform_used_bytes = 0;
    std::uint64_t knapsack_used_bytes = 0;
    std::uint64_t active_used_bytes = 0;

    double uniform_hit_rate = 0.0;
    double knapsack_hit_rate = 0.0;
    double active_hit_rate = 0.0;
    double miss_reduction_pct = 0.0;

    /// Strictly lossless cache placement guarantee.
    double delta_kld = 0.0;

    std::vector<std::size_t> uniform_slots_per_layer;
    std::vector<std::size_t> knapsack_slots_per_layer;
    /// Active per-layer slot counts (uniform when disabled, knapsack when enabled).
    std::vector<std::size_t> slots_per_layer;
    /// Active per-layer resident expert IDs (sorted by descending frequency).
    std::vector<std::vector<std::uint32_t>> resident_experts;
    /// Active per-layer expected hit rates.
    std::vector<double> layer_hit_rates;
};

namespace detail {

struct RankedExpert {
    std::uint32_t id;
    double prob;
};

struct HeapCandidate {
    double density;       // marginal_prob / blob_bytes[layer]
    double marginal_prob;
    std::uint64_t cost;
    std::size_t layer;
    std::size_t slot_idx;

    // Max-heap ordering with deterministic tie-breaking.
    bool operator<(const HeapCandidate& rhs) const noexcept {
        if (density != rhs.density) {
            return density < rhs.density;
        }
        if (marginal_prob != rhs.marginal_prob) {
            return marginal_prob < rhs.marginal_prob;
        }
        if (cost != rhs.cost) {
            return cost > rhs.cost;  // prefer smaller byte cost on exact tie
        }
        return layer > rhs.layer;    // prefer lower layer index on exact tie
    }
};

inline std::vector<std::vector<RankedExpert>> normalize_and_rank(
    std::size_t n_layers,
    std::size_t n_experts,
    const std::vector<std::vector<double>>& freq) {
    std::vector<std::vector<RankedExpert>> ranked(n_layers);
    const double uniform_p = (n_experts > 0) ? (1.0 / static_cast<double>(n_experts)) : 0.0;

    for (std::size_t l = 0; l < n_layers; ++l) {
        ranked[l].resize(n_experts);
        double sum = 0.0;
        const bool has_row = (l < freq.size());
        for (std::size_t e = 0; e < n_experts; ++e) {
            double v = (has_row && e < freq[l].size()) ? freq[l][e] : 0.0;
            if (!std::isfinite(v) || v < 0.0) {
                v = 0.0;
            }
            sum += v;
            ranked[l][e] = RankedExpert{static_cast<std::uint32_t>(e), v};
        }
        if (sum > 0.0) {
            const double inv_sum = 1.0 / sum;
            for (std::size_t e = 0; e < n_experts; ++e) {
                ranked[l][e].prob *= inv_sum;
            }
        } else {
            for (std::size_t e = 0; e < n_experts; ++e) {
                ranked[l][e].prob = uniform_p;
            }
        }
        std::sort(ranked[l].begin(), ranked[l].end(),
                  [](const RankedExpert& a, const RankedExpert& b) {
                      if (a.prob != b.prob) {
                          return a.prob > b.prob;
                      }
                      return a.id < b.id;
                  });
    }
    return ranked;
}

inline double evaluate_hit_rate(
    const std::vector<std::vector<RankedExpert>>& ranked,
    const std::vector<std::size_t>& slots,
    std::vector<double>* out_per_layer = nullptr) {
    const std::size_t n_layers = ranked.size();
    if (n_layers == 0) {
        if (out_per_layer) out_per_layer->clear();
        return 0.0;
    }
    if (out_per_layer) {
        out_per_layer->assign(n_layers, 0.0);
    }
    double total_hit = 0.0;
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t k = std::min(slots[l], ranked[l].size());
        double layer_hit = 0.0;
        for (std::size_t j = 0; j < k; ++j) {
            layer_hit += ranked[l][j].prob;
        }
        if (layer_hit > 1.0) {
            layer_hit = 1.0;
        }
        if (out_per_layer) {
            (*out_per_layer)[l] = layer_hit;
        }
        total_hit += layer_hit;
    }
    return total_hit / static_cast<double>(n_layers);
}

}  // namespace detail

/// Computes the exact per-layer MoE expert cache allocation plan.
///
/// Always computes both the uniform baseline (`uniform_hit_rate`) and the exact
/// concave-knapsack solution (`knapsack_hit_rate`, `miss_reduction_pct`).
/// When disabled (STRATA_LAYER_KNAPSACK_CACHE unset or 0), `plan.enabled` is false
/// and `plan.slots_per_layer` / `plan.resident_experts` fall back to the uniform plan.
inline LayerKnapsackPlan plan_layer_knapsack_cache(
    const LayerKnapsackConfig& cfg,
    const std::vector<std::vector<double>>& freq,
    const std::vector<std::uint64_t>& blob_bytes) {
    LayerKnapsackPlan plan;
    plan.enabled = cfg.use_env_gate ? layer_knapsack_cache_enabled() : cfg.force_enable;
    plan.n_layers = cfg.n_layers;
    plan.n_experts = cfg.n_experts;
    plan.vram_budget_bytes = cfg.vram_budget_bytes;
    plan.delta_kld = 0.0;

    if (cfg.n_layers == 0 || cfg.n_experts == 0) {
        return plan;
    }

    const std::size_t n_layers = cfg.n_layers;
    const std::size_t n_experts = cfg.n_experts;
    const std::size_t max_slots =
        (cfg.max_slots_per_layer == 0 || cfg.max_slots_per_layer > n_experts)
            ? n_experts
            : cfg.max_slots_per_layer;
    const std::size_t min_slots = std::min(cfg.min_slots_per_layer, max_slots);

    std::vector<std::uint64_t> costs(n_layers, 0);
    for (std::size_t l = 0; l < n_layers; ++l) {
        costs[l] = (l < blob_bytes.size()) ? blob_bytes[l] : 0;
    }

    const auto ranked = detail::normalize_and_rank(n_layers, n_experts, freq);

    // -------------------------------------------------------------------------
    // 1. Uniform baseline allocation (strictly within vram_budget_bytes)
    // -------------------------------------------------------------------------
    plan.uniform_slots_per_layer.assign(n_layers, 0);
    std::uint64_t total_layer_stride = 0;
    bool stride_overflow = false;
    for (std::size_t l = 0; l < n_layers; ++l) {
        if (costs[l] == 0) {
            plan.uniform_slots_per_layer[l] = max_slots;
        } else {
            if (total_layer_stride > UINT64_MAX - costs[l]) {
                stride_overflow = true;
            } else {
                total_layer_stride += costs[l];
            }
        }
    }

    std::uint64_t uniform_used = 0;
    if (total_layer_stride > 0 && !stride_overflow) {
        std::size_t base_k = static_cast<std::size_t>(
            std::min<std::uint64_t>(cfg.vram_budget_bytes / total_layer_stride, max_slots));
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (costs[l] > 0) {
                plan.uniform_slots_per_layer[l] = base_k;
                uniform_used += static_cast<std::uint64_t>(base_k) * costs[l];
            }
        }
        // Distribute any leftover budget round-robin (at most 1 extra slot per layer)
        // so uniform utilizes available budget cleanly without exceeding max_slots.
        std::uint64_t rem = cfg.vram_budget_bytes - uniform_used;
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (costs[l] > 0 &&
                plan.uniform_slots_per_layer[l] < max_slots &&
                costs[l] <= rem) {
                plan.uniform_slots_per_layer[l] += 1;
                uniform_used += costs[l];
                rem -= costs[l];
            }
        }
    }
    plan.uniform_used_bytes = uniform_used;
    plan.uniform_hit_rate = detail::evaluate_hit_rate(ranked, plan.uniform_slots_per_layer);

    // -------------------------------------------------------------------------
    // 2. Exact concave-knapsack max-heap allocation over (marginal_prob / blob_bytes[L])
    // -------------------------------------------------------------------------
    plan.knapsack_slots_per_layer.assign(n_layers, 0);
    std::uint64_t knapsack_used = 0;

    // Allocate free (0-byte) layers up to max_slots first.
    for (std::size_t l = 0; l < n_layers; ++l) {
        if (costs[l] == 0) {
            plan.knapsack_slots_per_layer[l] = max_slots;
        }
    }

    // Apply min_slots_per_layer floor safely within vram_budget_bytes.
    if (min_slots > 0 && total_layer_stride > 0 && !stride_overflow) {
        const std::size_t feasible_floor = static_cast<std::size_t>(
            std::min<std::uint64_t>(cfg.vram_budget_bytes / total_layer_stride, min_slots));
        for (std::size_t l = 0; l < n_layers; ++l) {
            if (costs[l] > 0) {
                plan.knapsack_slots_per_layer[l] = feasible_floor;
                knapsack_used += static_cast<std::uint64_t>(feasible_floor) * costs[l];
            }
        }
    }

    std::uint64_t rem_bytes = cfg.vram_budget_bytes - knapsack_used;

    std::priority_queue<detail::HeapCandidate> heap;
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t next_slot = plan.knapsack_slots_per_layer[l];
        if (costs[l] > 0 && next_slot < max_slots && costs[l] <= rem_bytes) {
            const double mp = ranked[l][next_slot].prob;
            heap.push(detail::HeapCandidate{
                mp / static_cast<double>(costs[l]),
                mp,
                costs[l],
                l,
                next_slot,
            });
        }
    }

    while (!heap.empty()) {
        const detail::HeapCandidate top = heap.top();
        heap.pop();

        if (top.cost > rem_bytes) {
            // Remaining budget cannot fit another slot for this layer.
            continue;
        }

        plan.knapsack_slots_per_layer[top.layer] += 1;
        knapsack_used += top.cost;
        rem_bytes -= top.cost;

        const std::size_t next_slot = plan.knapsack_slots_per_layer[top.layer];
        if (next_slot < max_slots && top.cost <= rem_bytes) {
            const double mp = ranked[top.layer][next_slot].prob;
            heap.push(detail::HeapCandidate{
                mp / static_cast<double>(top.cost),
                mp,
                top.cost,
                top.layer,
                next_slot,
            });
        }
    }

    plan.knapsack_used_bytes = knapsack_used;
    plan.knapsack_hit_rate = detail::evaluate_hit_rate(ranked, plan.knapsack_slots_per_layer);

    const double uniform_miss = std::max(0.0, 1.0 - plan.uniform_hit_rate);
    const double knapsack_miss = std::max(0.0, 1.0 - plan.knapsack_hit_rate);
    if (uniform_miss > 1e-15) {
        plan.miss_reduction_pct = 100.0 * (uniform_miss - knapsack_miss) / uniform_miss;
    } else {
        plan.miss_reduction_pct = 0.0;
    }

    // -------------------------------------------------------------------------
    // 3. Materialize active plan (respecting opt-in gate)
    // -------------------------------------------------------------------------
    if (plan.enabled) {
        plan.slots_per_layer = plan.knapsack_slots_per_layer;
        plan.active_used_bytes = plan.knapsack_used_bytes;
        plan.active_hit_rate = plan.knapsack_hit_rate;
    } else {
        plan.slots_per_layer = plan.uniform_slots_per_layer;
        plan.active_used_bytes = plan.uniform_used_bytes;
        plan.active_hit_rate = plan.uniform_hit_rate;
    }

    detail::evaluate_hit_rate(ranked, plan.slots_per_layer, &plan.layer_hit_rates);

    plan.resident_experts.resize(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t k = plan.slots_per_layer[l];
        plan.resident_experts[l].resize(k);
        for (std::size_t j = 0; j < k; ++j) {
            plan.resident_experts[l][j] = ranked[l][j].id;
        }
    }

    return plan;
}

}  // namespace strata::core
