// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/mallpin_speculative_moe.hpp
//
// MallPin-MoE: Infinity-Cache-Pinned Speculative MoE Co-Activation Router.
//
// Synthesizes AMD RDNA 3 64 MiB Infinity Cache (MALL) residency pinning with
// Pre-Gated MoE routing and EAGLE-3 / MTP speculative draft tree verification:
//   - Greedily clusters speculative draft tree nodes by highest expert-set
//     Jaccard co-activation overlap while bounding each micro-batch's unique
//     pinned expert working set strictly to <= mall_pin_budget_bytes
//     (default 52 MiB on RX 7800 XT's 64 MiB MALL).
//   - Optionally dispatches frequency==1 cold-tail experts that overflow the
//     MALL budget in parallel to RTX 3060 (sm_86) and/or Ryzen 7 9700X
//     (Zen 5 AVX-512, 0-SSD PASS) while hot shared experts stay MALL-pinned.
//   - Computes exact MALL Weight Reuse Ratio and Saved VRAM Bandwidth Bytes
//     against naive per-token expert loading.
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in namespace strata::core.
//   - Dynamic env toggle STRATA_MALLPIN_SPEC_MOE (default OFF, NEVER cached).
//   - Full empty-batch, duplicate-expert, oversized-expert, NaN/Inf, and
//     uint64 overflow safety.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kRx7800XtMallTotalBytes    = 64ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultMallPinBudgetBytes = 52ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDefaultMoeExpertBytes     = 6ULL * 1024ULL * 1024ULL;

// Overflow-safe uint64 addition.
inline constexpr uint64_t mallpin_saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    return (a > std::numeric_limits<uint64_t>::max() - b)
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

// Dynamic runtime environment toggle: reads STRATA_MALLPIN_SPEC_MOE on every
// call (NEVER static-const cached). Defaults to OFF (false).
inline bool mallpin_spec_moe_enabled() noexcept {
    const char* raw = std::getenv("STRATA_MALLPIN_SPEC_MOE");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes");
}

enum class MallPinExecTarget : uint8_t {
    Rx7800XtMallPinned = 0,  // Hot / shared expert pinned in RX 7800 XT 64 MiB MALL
    Rx7800XtDirectVram = 1,  // Oversized or overflow fallback streamed from RX 7800 XT VRAM
    Rtx3060Sm86Spill   = 2,  // Cold-tail (freq==1) parallel offload to RTX 3060 (sm_86)
    Zen5Avx512Spill    = 3,  // Cold-tail (freq==1) parallel offload to Ryzen 7 9700X Zen 5 AVX-512 (0-SSD PASS)
};

struct SpeculativeDraftNode {
    uint32_t node_id                  = 0U;
    int32_t parent_id                 = -1;
    uint32_t depth                    = 0U;
    std::vector<uint32_t> expert_ids;      // Pre-Gated MoE top-k expert IDs
    std::vector<float> expert_weights;     // Optional router weights (same length or empty)
};

struct MallPinConfig {
    // RX 7800 XT 64 MiB Infinity Cache (MALL) pinning budget (default 52 MiB).
    uint64_t mall_pin_budget_bytes       = kDefaultMallPinBudgetBytes;
    // Default per-expert byte size (e.g. IQ3_XXS / Q4_K ~4-8 MiB).
    uint64_t default_expert_bytes        = kDefaultMoeExpertBytes;
    // Optional heterogeneous cold-tail spillover targets.
    bool enable_rtx3060_spillover        = false;
    bool enable_zen5_cpu_spillover       = false;
    uint64_t rtx3060_spill_budget_bytes  = 256ULL * 1024ULL * 1024ULL;
    uint64_t zen5_cpu_spill_budget_bytes = 512ULL * 1024ULL * 1024ULL;
    // Experts with batch frequency <= cold_tail_max_freq (default 1) are cold-tail candidates.
    uint32_t cold_tail_max_freq          = 1U;
    // When both RTX 3060 and Zen 5 spillover are enabled, fill RTX 3060 first.
    bool prefer_rtx3060_over_zen5        = true;
    // Prefer shallower tree depth when breaking Jaccard ties.
    bool respect_tree_depth_tiebreak     = true;
};

struct MallPinSpillAssignment {
    uint32_t expert_id       = 0U;
    uint32_t node_id         = 0U;
    uint64_t expert_bytes    = 0ULL;
    MallPinExecTarget target = MallPinExecTarget::Rx7800XtMallPinned;
};

struct MallPinMicroBatch {
    uint32_t microbatch_index = 0U;
    std::vector<uint32_t> node_ids;             // Ordered draft node IDs in this micro-batch
    std::vector<uint32_t> mall_pinned_experts;  // Sorted unique experts pinned in RX 7800 XT MALL
    std::vector<uint32_t> direct_vram_experts;  // Sorted unique experts falling back to direct VRAM
    uint64_t mall_pinned_bytes        = 0ULL;   // Strictly <= mall_pin_budget_bytes
    uint64_t direct_vram_bytes        = 0ULL;   // Bytes loaded directly from RX 7800 XT VRAM
    uint64_t expert_invocations       = 0ULL;   // (node, expert) evaluations on RX 7800 XT in this batch
    uint64_t unique_vram_loads        = 0ULL;   // Unique expert weight loads on RX 7800 XT in this batch
    double mean_jaccard_overlap       = 0.0;    // Mean Jaccard overlap of appended nodes with working set
};

struct MallPinPlanStats {
    uint64_t total_nodes                  = 0ULL;
    uint64_t total_expert_invocations     = 0ULL;  // All deduplicated (node, expert) invocations
    uint64_t unique_vram_loads            = 0ULL;  // Total expert weight loads across micro-batches + spill
    uint64_t naive_vram_load_bytes        = 0ULL;  // Sum of expert bytes under naive per-token loading
    uint64_t rx7800xt_vram_load_bytes     = 0ULL;  // RX 7800 XT VRAM bytes loaded (MALL pinned + direct fallback)
    uint64_t rtx3060_spill_bytes          = 0ULL;  // Cold-tail bytes offloaded to RTX 3060 (sm_86)
    uint64_t zen5_cpu_spill_bytes         = 0ULL;  // Cold-tail bytes offloaded to Ryzen 7 9700X Zen 5 AVX-512
    uint64_t total_vram_load_bytes        = 0ULL;  // rx7800xt + rtx3060 + zen5
    uint64_t saved_vram_bandwidth_bytes   = 0ULL;  // naive_vram_load_bytes - rx7800xt_vram_load_bytes (clamped >= 0)
    uint64_t saved_total_bandwidth_bytes  = 0ULL;  // naive_vram_load_bytes - total_vram_load_bytes (clamped >= 0)
    uint64_t max_microbatch_mall_bytes    = 0ULL;  // Peak MALL footprint across all micro-batches
    uint64_t oversized_fallback_count     = 0ULL;  // Expert invocations exceeding MALL budget -> direct VRAM
    uint64_t rtx3060_spilled_experts      = 0ULL;  // Cold-tail experts routed to RTX 3060
    uint64_t zen5_spilled_experts         = 0ULL;  // Cold-tail experts routed to Zen 5 AVX-512
    uint64_t duplicate_expert_ids_removed = 0ULL;  // Duplicate expert IDs stripped per node
    double mall_weight_reuse_ratio        = 0.0;   // total_expert_invocations / unique_vram_loads
    double rx7800xt_invocation_ratio      = 0.0;   // Fraction of invocations executed on RX 7800 XT
};

struct MallPinExecutionPlan {
    std::vector<MallPinMicroBatch> micro_batches;
    std::vector<MallPinSpillAssignment> cold_tail_spills;
    std::unordered_map<uint32_t, MallPinExecTarget> expert_target_map;
    MallPinPlanStats stats{};
};

class MallPinSpeculativeMoePlanner {
public:
    explicit MallPinSpeculativeMoePlanner(MallPinConfig config = {}) noexcept
        : config_(config) {}

    [[nodiscard]] const MallPinConfig& config() const noexcept { return config_; }
    void set_config(const MallPinConfig& config) noexcept { config_ = config; }

    // Plan MALL-pinned micro-batches using uniform config_.default_expert_bytes.
    [[nodiscard]] MallPinExecutionPlan plan(
        const std::vector<SpeculativeDraftNode>& nodes) const {
        static const std::unordered_map<uint32_t, uint64_t> kEmptyOverrides;
        return plan(nodes, kEmptyOverrides);
    }

    // Plan MALL-pinned micro-batches with optional per-expert byte size overrides.
    [[nodiscard]] MallPinExecutionPlan plan(
        const std::vector<SpeculativeDraftNode>& nodes,
        const std::unordered_map<uint32_t, uint64_t>& expert_size_overrides) const {
        MallPinExecutionPlan result{};
        result.stats.total_nodes = static_cast<uint64_t>(nodes.size());
        if (nodes.empty()) {
            return result;
        }

        auto size_of = [&](uint32_t expert_id) -> uint64_t {
            const auto it = expert_size_overrides.find(expert_id);
            if (it != expert_size_overrides.end()) {
                return it->second;
            }
            return config_.default_expert_bytes;
        };

        // Step 1: Sanitize and deduplicate per-node expert IDs, compute batch
        // frequencies, naive VRAM load bytes, and oversized expert flags.
        struct CleanNode {
            uint32_t node_id = 0U;
            uint32_t depth   = 0U;
            std::vector<uint32_t> unique_experts;   // Sorted unique expert IDs
            std::vector<uint32_t> mall_candidates;  // Subset eligible for MALL pinning
            std::vector<uint32_t> direct_fallbacks; // Oversized (> budget) experts
        };

        std::vector<CleanNode> clean_nodes;
        clean_nodes.reserve(nodes.size());

        std::unordered_map<uint32_t, uint32_t> expert_freq;
        std::unordered_map<uint32_t, uint32_t> expert_last_node;
        std::unordered_map<uint32_t, float> expert_max_weight;

        for (const auto& node : nodes) {
            CleanNode cn{};
            cn.node_id = node.node_id;
            cn.depth   = node.depth;

            std::unordered_set<uint32_t> seen;
            seen.reserve(node.expert_ids.size());

            for (size_t idx = 0; idx < node.expert_ids.size(); ++idx) {
                const uint32_t eid = node.expert_ids[idx];
                if (!seen.insert(eid).second) {
                    ++result.stats.duplicate_expert_ids_removed;
                    continue;
                }
                cn.unique_experts.push_back(eid);
                ++expert_freq[eid];
                expert_last_node[eid] = node.node_id;

                float w = 0.0f;
                if (idx < node.expert_weights.size()) {
                    const float raw_w = node.expert_weights[idx];
                    if (std::isfinite(raw_w) && raw_w > 0.0f) {
                        w = raw_w;
                    }
                }
                auto wit = expert_max_weight.find(eid);
                if (wit == expert_max_weight.end() || w > wit->second) {
                    expert_max_weight[eid] = w;
                }

                const uint64_t ebytes = size_of(eid);
                result.stats.total_expert_invocations =
                    mallpin_saturating_add_u64(result.stats.total_expert_invocations, 1ULL);
                result.stats.naive_vram_load_bytes =
                    mallpin_saturating_add_u64(result.stats.naive_vram_load_bytes, ebytes);
            }

            std::sort(cn.unique_experts.begin(), cn.unique_experts.end());
            clean_nodes.push_back(std::move(cn));
        }

        // Compute total unique MALL-eligible expert bytes across the whole batch.
        uint64_t total_unique_mall_eligible_bytes = 0ULL;
        std::unordered_set<uint32_t> oversized_experts;
        for (const auto& [eid, freq] : expert_freq) {
            (void)freq;
            const uint64_t ebytes = size_of(eid);
            if (ebytes > config_.mall_pin_budget_bytes) {
                oversized_experts.insert(eid);
                result.expert_target_map[eid] = MallPinExecTarget::Rx7800XtDirectVram;
            } else {
                total_unique_mall_eligible_bytes =
                    mallpin_saturating_add_u64(total_unique_mall_eligible_bytes, ebytes);
            }
        }

        // Step 2: Heterogeneous Cold-Tail Spillover (RTX 3060 sm_86 / Ryzen 7 9700X Zen 5 AVX-512).
        // Only triggered when spillover is enabled AND the unique MALL-eligible
        // working set exceeds mall_pin_budget_bytes.
        std::unordered_set<uint32_t> spilled_experts;
        const bool spillover_enabled =
            config_.enable_rtx3060_spillover || config_.enable_zen5_cpu_spillover;

        if (spillover_enabled &&
            total_unique_mall_eligible_bytes > config_.mall_pin_budget_bytes) {
            struct ColdCandidate {
                uint32_t expert_id = 0U;
                uint32_t freq      = 0U;
                uint64_t bytes     = 0ULL;
                float weight       = 0.0f;
            };
            std::vector<ColdCandidate> cold_candidates;
            for (const auto& [eid, freq] : expert_freq) {
                const uint64_t ebytes = size_of(eid);
                if (ebytes > 0ULL &&
                    freq <= config_.cold_tail_max_freq &&
                    oversized_experts.find(eid) == oversized_experts.end()) {
                    cold_candidates.push_back(ColdCandidate{
                        eid, freq, ebytes, expert_max_weight[eid]});
                }
            }

            // Deterministic spillover order: lowest frequency first, then largest
            // byte footprint (frees most MALL space), then lowest router weight,
            // then ascending expert_id.
            std::sort(cold_candidates.begin(), cold_candidates.end(),
                      [](const ColdCandidate& a, const ColdCandidate& b) {
                          if (a.freq != b.freq) return a.freq < b.freq;
                          if (a.bytes != b.bytes) return a.bytes > b.bytes;
                          if (a.weight != b.weight) return a.weight < b.weight;
                          return a.expert_id < b.expert_id;
                      });

            uint64_t remaining_mall_bytes = total_unique_mall_eligible_bytes;
            uint64_t rtx3060_used_bytes   = 0ULL;
            uint64_t zen5_used_bytes      = 0ULL;

            auto try_assign_rtx3060 = [&](uint64_t ebytes) -> bool {
                if (!config_.enable_rtx3060_spillover) return false;
                if (ebytes > config_.rtx3060_spill_budget_bytes ||
                    rtx3060_used_bytes > config_.rtx3060_spill_budget_bytes - ebytes) {
                    return false;
                }
                rtx3060_used_bytes += ebytes;
                return true;
            };

            auto try_assign_zen5 = [&](uint64_t ebytes) -> bool {
                if (!config_.enable_zen5_cpu_spillover) return false;
                if (ebytes > config_.zen5_cpu_spill_budget_bytes ||
                    zen5_used_bytes > config_.zen5_cpu_spill_budget_bytes - ebytes) {
                    return false;
                }
                zen5_used_bytes += ebytes;
                return true;
            };

            for (const auto& cand : cold_candidates) {
                if (remaining_mall_bytes <= config_.mall_pin_budget_bytes) {
                    break;
                }
                bool assigned = false;
                MallPinExecTarget chosen = MallPinExecTarget::Rx7800XtMallPinned;

                if (config_.prefer_rtx3060_over_zen5) {
                    if (try_assign_rtx3060(cand.bytes)) {
                        chosen   = MallPinExecTarget::Rtx3060Sm86Spill;
                        assigned = true;
                    } else if (try_assign_zen5(cand.bytes)) {
                        chosen   = MallPinExecTarget::Zen5Avx512Spill;
                        assigned = true;
                    }
                } else {
                    if (try_assign_zen5(cand.bytes)) {
                        chosen   = MallPinExecTarget::Zen5Avx512Spill;
                        assigned = true;
                    } else if (try_assign_rtx3060(cand.bytes)) {
                        chosen   = MallPinExecTarget::Rtx3060Sm86Spill;
                        assigned = true;
                    }
                }

                if (!assigned) {
                    continue;
                }

                spilled_experts.insert(cand.expert_id);
                result.expert_target_map[cand.expert_id] = chosen;
                result.cold_tail_spills.push_back(MallPinSpillAssignment{
                    cand.expert_id,
                    expert_last_node[cand.expert_id],
                    cand.bytes,
                    chosen,
                });

                if (chosen == MallPinExecTarget::Rtx3060Sm86Spill) {
                    ++result.stats.rtx3060_spilled_experts;
                    result.stats.rtx3060_spill_bytes =
                        mallpin_saturating_add_u64(result.stats.rtx3060_spill_bytes, cand.bytes);
                } else {
                    ++result.stats.zen5_spilled_experts;
                    result.stats.zen5_cpu_spill_bytes =
                        mallpin_saturating_add_u64(result.stats.zen5_cpu_spill_bytes, cand.bytes);
                }

                // Each spilled expert is loaded once on its spillover device.
                result.stats.unique_vram_loads =
                    mallpin_saturating_add_u64(result.stats.unique_vram_loads, 1ULL);

                if (remaining_mall_bytes >= cand.bytes) {
                    remaining_mall_bytes -= cand.bytes;
                } else {
                    remaining_mall_bytes = 0ULL;
                }
            }
        }

        // Partition each clean node's experts into MALL-eligible vs direct-VRAM fallback.
        for (auto& cn : clean_nodes) {
            for (uint32_t eid : cn.unique_experts) {
                if (spilled_experts.find(eid) != spilled_experts.end()) {
                    continue;
                }
                if (oversized_experts.find(eid) != oversized_experts.end()) {
                    cn.direct_fallbacks.push_back(eid);
                } else {
                    cn.mall_candidates.push_back(eid);
                    if (result.expert_target_map.find(eid) == result.expert_target_map.end()) {
                        result.expert_target_map[eid] = MallPinExecTarget::Rx7800XtMallPinned;
                    }
                }
            }
        }

        // Step 3: Jaccard Co-Activation Clustering & MALL-Bounded Micro-Batching.
        std::vector<uint8_t> scheduled(clean_nodes.size(), 0U);
        size_t remaining_count = clean_nodes.size();

        auto compute_jaccard = [](const std::unordered_set<uint32_t>& working_set,
                                  const std::vector<uint32_t>& node_experts,
                                  size_t& out_intersection) -> double {
            if (working_set.empty() && node_experts.empty()) {
                out_intersection = 0U;
                return 1.0;
            }
            size_t inter = 0U;
            for (uint32_t eid : node_experts) {
                if (working_set.find(eid) != working_set.end()) {
                    ++inter;
                }
            }
            out_intersection = inter;
            const size_t uni = working_set.size() + node_experts.size() - inter;
            return (uni > 0U) ? (static_cast<double>(inter) / static_cast<double>(uni)) : 0.0;
        };

        auto compute_delta_bytes = [&](const std::unordered_set<uint32_t>& working_set,
                                       const std::vector<uint32_t>& node_experts) -> uint64_t {
            uint64_t delta = 0ULL;
            for (uint32_t eid : node_experts) {
                if (working_set.find(eid) == working_set.end()) {
                    delta = mallpin_saturating_add_u64(delta, size_of(eid));
                }
            }
            return delta;
        };

        std::unordered_set<uint32_t> ever_mall_pinned;
        std::unordered_set<uint32_t> ever_direct_vram;
        uint32_t batch_idx = 0U;
        while (remaining_count > 0U) {
            // Pick seed node among unscheduled nodes: highest hot-expert affinity
            // (sum of global frequencies of its MALL candidates), tie-broken by
            // shallower tree depth and smaller node_id.
            size_t seed_idx       = clean_nodes.size();
            uint64_t best_hotness = 0ULL;

            for (size_t i = 0; i < clean_nodes.size(); ++i) {
                if (scheduled[i] != 0U) continue;
                uint64_t hotness = 0ULL;
                for (uint32_t eid : clean_nodes[i].mall_candidates) {
                    hotness = mallpin_saturating_add_u64(
                        hotness, static_cast<uint64_t>(expert_freq[eid]));
                }

                bool better = (seed_idx == clean_nodes.size());
                if (!better) {
                    if (hotness != best_hotness) {
                        better = hotness > best_hotness;
                    } else if (config_.respect_tree_depth_tiebreak &&
                               clean_nodes[i].depth != clean_nodes[seed_idx].depth) {
                        better = clean_nodes[i].depth < clean_nodes[seed_idx].depth;
                    } else {
                        better = clean_nodes[i].node_id < clean_nodes[seed_idx].node_id;
                    }
                }
                if (better) {
                    seed_idx     = i;
                    best_hotness = hotness;
                }
            }

            // Guaranteed progress: seed_idx is always valid since remaining_count > 0.
            MallPinMicroBatch batch{};
            batch.microbatch_index = batch_idx++;

            std::unordered_set<uint32_t> working_set;
            std::unordered_set<uint32_t> batch_direct_set;
            uint64_t working_bytes = 0ULL;

            auto admit_node = [&](size_t idx) {
                scheduled[idx] = 1U;
                --remaining_count;
                const auto& cn = clean_nodes[idx];
                batch.node_ids.push_back(cn.node_id);

                // Direct VRAM fallbacks (oversized experts).
                for (uint32_t eid : cn.direct_fallbacks) {
                    const uint64_t ebytes = size_of(eid);
                    batch_direct_set.insert(eid);
                    batch.direct_vram_bytes =
                        mallpin_saturating_add_u64(batch.direct_vram_bytes, ebytes);
                    batch.expert_invocations =
                        mallpin_saturating_add_u64(batch.expert_invocations, 1ULL);
                    batch.unique_vram_loads =
                        mallpin_saturating_add_u64(batch.unique_vram_loads, 1ULL);
                    ++result.stats.oversized_fallback_count;
                }

                // Pin MALL-eligible experts strictly within mall_pin_budget_bytes.
                // Sort by descending frequency so if a single node's own experts
                // exceed the budget, hottest experts are pinned and excess demoted
                // to direct VRAM without ever violating the MALL cap.
                std::vector<uint32_t> ordered_cands = cn.mall_candidates;
                std::sort(ordered_cands.begin(), ordered_cands.end(),
                          [&](uint32_t a, uint32_t b) {
                              const uint32_t fa = expert_freq[a];
                              const uint32_t fb = expert_freq[b];
                              if (fa != fb) return fa > fb;
                              return a < b;
                          });

                for (uint32_t eid : ordered_cands) {
                    batch.expert_invocations =
                        mallpin_saturating_add_u64(batch.expert_invocations, 1ULL);
                    if (working_set.find(eid) != working_set.end()) {
                        continue;  // Already pinned in MALL! Zero additional VRAM load.
                    }
                    const uint64_t ebytes = size_of(eid);
                    if (ebytes <= config_.mall_pin_budget_bytes &&
                        working_bytes <= config_.mall_pin_budget_bytes - ebytes) {
                        working_set.insert(eid);
                        working_bytes += ebytes;
                    } else {
                        // Single-node aggregate overflow safety fallback.
                        batch_direct_set.insert(eid);
                        batch.direct_vram_bytes =
                            mallpin_saturating_add_u64(batch.direct_vram_bytes, ebytes);
                        batch.unique_vram_loads =
                            mallpin_saturating_add_u64(batch.unique_vram_loads, 1ULL);
                        ++result.stats.oversized_fallback_count;
                    }
                }
            };

            admit_node(seed_idx);

            double jaccard_sum     = 0.0;
            uint64_t jaccard_count = 0ULL;

            // Greedily append unscheduled nodes with highest Jaccard overlap
            // that fit strictly within mall_pin_budget_bytes.
            while (remaining_count > 0U) {
                size_t best_idx        = clean_nodes.size();
                double best_jaccard    = -1.0;
                uint64_t best_delta    = std::numeric_limits<uint64_t>::max();
                size_t best_inter      = 0U;

                for (size_t i = 0; i < clean_nodes.size(); ++i) {
                    if (scheduled[i] != 0U) continue;
                    const uint64_t delta =
                        compute_delta_bytes(working_set, clean_nodes[i].mall_candidates);
                    if (delta > config_.mall_pin_budget_bytes ||
                        working_bytes > config_.mall_pin_budget_bytes - delta) {
                        continue;  // Would thrash MALL; defer to a later micro-batch.
                    }

                    size_t inter = 0U;
                    const double jac =
                        compute_jaccard(working_set, clean_nodes[i].mall_candidates, inter);

                    bool better = (best_idx == clean_nodes.size());
                    if (!better) {
                        if (jac != best_jaccard) {
                            better = jac > best_jaccard;
                        } else if (delta != best_delta) {
                            better = delta < best_delta;
                        } else if (inter != best_inter) {
                            better = inter > best_inter;
                        } else if (config_.respect_tree_depth_tiebreak &&
                                   clean_nodes[i].depth != clean_nodes[best_idx].depth) {
                            better = clean_nodes[i].depth < clean_nodes[best_idx].depth;
                        } else {
                            better = clean_nodes[i].node_id < clean_nodes[best_idx].node_id;
                        }
                    }

                    if (better) {
                        best_idx     = i;
                        best_jaccard = jac;
                        best_delta   = delta;
                        best_inter   = inter;
                    }
                }

                if (best_idx == clean_nodes.size()) {
                    break;  // No more unscheduled nodes fit in remaining MALL budget.
                }

                jaccard_sum += best_jaccard;
                ++jaccard_count;
                admit_node(best_idx);
            }

            // Finalize micro-batch accounting.
            ever_mall_pinned.insert(working_set.begin(), working_set.end());
            ever_direct_vram.insert(batch_direct_set.begin(), batch_direct_set.end());

            batch.mall_pinned_experts.assign(working_set.begin(), working_set.end());
            std::sort(batch.mall_pinned_experts.begin(), batch.mall_pinned_experts.end());

            batch.direct_vram_experts.assign(batch_direct_set.begin(), batch_direct_set.end());
            std::sort(batch.direct_vram_experts.begin(), batch.direct_vram_experts.end());

            batch.mall_pinned_bytes = working_bytes;
            batch.unique_vram_loads = mallpin_saturating_add_u64(
                batch.unique_vram_loads, static_cast<uint64_t>(batch.mall_pinned_experts.size()));
            batch.mean_jaccard_overlap =
                (jaccard_count > 0ULL) ? (jaccard_sum / static_cast<double>(jaccard_count)) : 1.0;

            const uint64_t batch_rx7800xt_bytes =
                mallpin_saturating_add_u64(batch.mall_pinned_bytes, batch.direct_vram_bytes);
            result.stats.rx7800xt_vram_load_bytes = mallpin_saturating_add_u64(
                result.stats.rx7800xt_vram_load_bytes, batch_rx7800xt_bytes);
            result.stats.unique_vram_loads = mallpin_saturating_add_u64(
                result.stats.unique_vram_loads, batch.unique_vram_loads);
            if (batch.mall_pinned_bytes > result.stats.max_microbatch_mall_bytes) {
                result.stats.max_microbatch_mall_bytes = batch.mall_pinned_bytes;
            }

            result.micro_batches.push_back(std::move(batch));
        }

        // Reconcile expert_target_map for experts demoted via single-node overflow
        // that were never MALL-pinned in any micro-batch.
        for (uint32_t eid : ever_direct_vram) {
            if (ever_mall_pinned.find(eid) == ever_mall_pinned.end()) {
                result.expert_target_map[eid] = MallPinExecTarget::Rx7800XtDirectVram;
            }
        }

        // Step 4: Final aggregate metrics.
        result.stats.total_vram_load_bytes = mallpin_saturating_add_u64(
            result.stats.rx7800xt_vram_load_bytes,
            mallpin_saturating_add_u64(result.stats.rtx3060_spill_bytes,
                                       result.stats.zen5_cpu_spill_bytes));

        result.stats.saved_vram_bandwidth_bytes =
            (result.stats.naive_vram_load_bytes > result.stats.rx7800xt_vram_load_bytes)
                ? (result.stats.naive_vram_load_bytes - result.stats.rx7800xt_vram_load_bytes)
                : 0ULL;

        result.stats.saved_total_bandwidth_bytes =
            (result.stats.naive_vram_load_bytes > result.stats.total_vram_load_bytes)
                ? (result.stats.naive_vram_load_bytes - result.stats.total_vram_load_bytes)
                : 0ULL;

        if (result.stats.unique_vram_loads > 0ULL) {
            result.stats.mall_weight_reuse_ratio =
                static_cast<double>(result.stats.total_expert_invocations) /
                static_cast<double>(result.stats.unique_vram_loads);
        }

        if (result.stats.total_expert_invocations > 0ULL) {
            uint64_t rx_invocations = 0ULL;
            for (const auto& mb : result.micro_batches) {
                rx_invocations = mallpin_saturating_add_u64(rx_invocations, mb.expert_invocations);
            }
            result.stats.rx7800xt_invocation_ratio =
                static_cast<double>(rx_invocations) /
                static_cast<double>(result.stats.total_expert_invocations);
        }

        return result;
    }

private:
    MallPinConfig config_{};
};

}  // namespace strata::core
