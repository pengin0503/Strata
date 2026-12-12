#pragma once
// engine/include/strata/core/ple_mall_joint_prefetch.hpp
//
// Pack 23 Lane 6 (Track B: NOVEL ORIGINAL TECHNIQUE #11):
// PLE-MALL-Prefetch: Per-Layer Embedding (PLE Q5_1) + MoE Expert Joint
// Infinity Cache (MALL) Pinning & Asynchronous Overlap Prefetch Planner.
//
// Tailored to Strata's IQ3_XXS + PLE Q5_1 architecture on:
//   - AMD Radeon RX 7800 XT (gfx1101): 64 MiB Infinity Cache (MALL), 52 MiB
//     safe pin window + 32 GiB DDR5 host arena (strictly 0-SSD PASS).
//   - NVIDIA RTX 3060 (sm_86): 3 MiB L2 cache, 2.4 MiB safe pin fallback
//     (strictly 0-SSD PASS).
//
// Core innovations:
//   1. Dynamic runtime env toggle `ple_mall_prefetch_enabled()` reading
//      `STRATA_PLE_MALL_PREFETCH` on every call (NEVER static-const cached;
//      default OFF). Strictly 0-SSD PASS (zero NVMe/SSD I/O ever scheduled).
//   2. Speculative draft-tree token deduplication: repeated token IDs across
//      branching draft trees are collapsed so each unique PLE Q5_1 row is
//      fetched at most once into MALL/L2.
//   3. Joint PLE + MoE cache budgeter: co-budgets Layer L active PLE rows,
//      optional Layer L+1 staged PLE rows, and predicted Layer L+1 hot MoE
//      experts inside the 52 MiB RX 7800 XT MALL (or 2.4 MiB RTX 3060 L2)
//      safe pin window without thrashing.
//   4. Asynchronous Layer L+1 PLE prefetch overlap scheduler: overlaps Layer
//      L+1 PLE DMA transfer with Layer L GDN/Attention compute, computing
//      exact `prefetch_hidden_ratio` in [0, 1] and `exposed_ple_stall_us`.
//
// Design invariants:
//   - 100% host-safe header-only C++20 in namespace strata::core.
//   - Full uint64 overflow, zero-dim, empty-input, NaN/Inf, and 0-SSD safety.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPleMallPrefetch = "STRATA_PLE_MALL_PREFETCH";

// Hardware cache & host DDR5 invariants.
inline constexpr std::uint64_t kPleMallRx7800XtTotalBytes = 64ULL << 20;      // 64 MiB MALL
inline constexpr std::uint64_t kPleMallRx7800XtSafePinBytes = 52ULL << 20;    // 52 MiB safe pin window
inline constexpr std::uint64_t kPleMallRtx3060L2TotalBytes = 3ULL << 20;      // 3 MiB L2
inline constexpr std::uint64_t kPleMallRtx3060L2SafePinBytes = 2516582ULL;    // 2.4 MiB safe L2 pin window
inline constexpr std::uint64_t kPleMallDefaultHostDdr5Bytes = 32ULL << 30;    // 32 GiB DDR5 (0-SSD PASS)

// Default effective transfer bandwidths (GB/s, decimal 1e9 B/s -> B/us = GB/s * 1000).
inline constexpr double kPleMallRx7800XtDefaultPcieGbps = 24.0;  // PCIe 4.0 x16 effective DMA
inline constexpr double kPleMallRtx3060DefaultPcieGbps = 18.0;   // PCIe 4.0 x16 / secondary slot
inline constexpr double kPleMallDefaultAsyncLaunchUs = 2.5;      // SDMA / cudaMemcpyAsync launch overhead

// GGML Q5_1 block geometry: 32 elements -> 2B(d) + 2B(m) + 4B(qh) + 16B(qs) = 24 bytes.
inline constexpr std::uint32_t kPleQ51BlockElems = 32u;
inline constexpr std::uint32_t kPleQ51BlockBytes = 24u;

// Dynamic env toggle: reads STRATA_PLE_MALL_PREFETCH on every call (NEVER static-const cached).
// Default OFF; ONLY exact "1" enables.
inline bool ple_mall_prefetch_enabled() noexcept {
    return env_flag_enabled(kEnvPleMallPrefetch);
}

enum class PleMallTargetArch : std::uint8_t {
    Rx7800XtGfx1101 = 0,  // AMD RX 7800 XT: 64 MiB MALL, 52 MiB safe pin window
    Rtx3060Sm86 = 1,      // NVIDIA RTX 3060: 3 MiB L2, 2.4 MiB safe L2 fallback
    Custom = 2            // User-specified cache window (still 0-SSD PASS)
};

enum class PleQuantFormat : std::uint8_t {
    Q5_1 = 0,  // Strata default PLE format: 24 bytes / 32 elements (6.0 bpw)
    Q8_0 = 1,  // 34 bytes / 32 elements
    Q4_0 = 2,  // 18 bytes / 32 elements
    Fp16 = 3   // 2 bytes / element
};

enum class PleMallStorageTier : std::uint8_t {
    GpuMallOrL2 = 0,     // Pinned inside RX 7800 XT MALL or RTX 3060 L2
    GpuVram = 1,         // Resident in GPU HBM/GDDR6
    HostDdr5Pinned = 2,  // Pinned 32 GiB DDR5 host RAM (0-SSD PASS)
    ForbiddenSsd = 3     // Strictly forbidden under 0-SSD PASS policy
};

enum class PleMallPlanStatus : std::uint8_t {
    Ok = 0,
    ZeroDimOrEmpty = 1,
    CachePressureSpillToRam = 2,
    SsdOffloadBlocked = 3,
    SanitizedInvalidInputs = 4
};

// Overflow-safe uint64 arithmetic helpers.
inline constexpr std::uint64_t ple_mall_sat_add(std::uint64_t a, std::uint64_t b) noexcept {
    return (a > std::numeric_limits<std::uint64_t>::max() - b)
               ? std::numeric_limits<std::uint64_t>::max()
               : (a + b);
}

inline constexpr std::uint64_t ple_mall_sat_mul(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0u || b == 0u) {
        return 0u;
    }
    if (a > std::numeric_limits<std::uint64_t>::max() / b) {
        return std::numeric_limits<std::uint64_t>::max();
    }
    return a * b;
}

inline double ple_mall_sanitize_nonneg(double v, bool& sanitized) noexcept {
    if (!std::isfinite(v) || v < 0.0) {
        sanitized = true;
        return 0.0;
    }
    return v;
}

inline double ple_mall_clamp01(double v) noexcept {
    if (!std::isfinite(v) || v <= 0.0) {
        return 0.0;
    }
    if (v >= 1.0) {
        return 1.0;
    }
    return v;
}

// Computes exact byte size of a single PLE row for a given hidden dimension and quant format.
// Zero hidden dim returns 0 bytes; large dimensions saturate safely without overflow.
inline constexpr std::uint64_t ple_row_bytes_for_dim(std::uint64_t ple_hidden_dim,
                                                     PleQuantFormat fmt = PleQuantFormat::Q5_1) noexcept {
    if (ple_hidden_dim == 0u) {
        return 0u;
    }
    if (fmt == PleQuantFormat::Fp16) {
        return ple_mall_sat_mul(ple_hidden_dim, 2ULL);
    }
    const std::uint64_t block_elems = static_cast<std::uint64_t>(kPleQ51BlockElems);
    std::uint64_t block_bytes = static_cast<std::uint64_t>(kPleQ51BlockBytes);
    if (fmt == PleQuantFormat::Q8_0) {
        block_bytes = 34ULL;
    } else if (fmt == PleQuantFormat::Q4_0) {
        block_bytes = 18ULL;
    }
    // Overflow-safe ceil(ple_hidden_dim / 32).
    const std::uint64_t blocks = (ple_hidden_dim - 1ULL) / block_elems + 1ULL;
    return ple_mall_sat_mul(blocks, block_bytes);
}

struct PleTokenDedupResult {
    std::uint64_t raw_token_count = 0u;
    std::uint64_t unique_token_count = 0u;
    std::uint64_t duplicate_token_count = 0u;
    std::uint64_t raw_ple_bytes = 0u;
    std::uint64_t dedup_ple_bytes = 0u;
    std::uint64_t saved_ple_bytes = 0u;
    double dedup_savings_ratio = 0.0;  // in [0, 1]
    std::vector<std::uint32_t> unique_token_ids;
};

struct PredictedMoeExpert {
    std::uint32_t expert_id = 0u;
    std::uint64_t weight_bytes = 0u;
    double predicted_score = 0.0;  // Router confidence / activation frequency
    bool is_shared_expert = false;
};

struct PleMallPlannerConfig {
    PleMallTargetArch arch = PleMallTargetArch::Rx7800XtGfx1101;
    std::uint64_t safe_pin_budget_bytes = kPleMallRx7800XtSafePinBytes;
    std::uint64_t host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
    double pcie_effective_gbps = kPleMallRx7800XtDefaultPcieGbps;
    double async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
    bool stage_next_layer_ple_in_cache = true;
    bool enforce_zero_ssd_pass = true;  // Always enforced even if caller sets false
    PleMallStorageTier spill_tier = PleMallStorageTier::HostDdr5Pinned;

    static PleMallPlannerConfig for_rx7800xt() noexcept {
        PleMallPlannerConfig cfg;
        cfg.arch = PleMallTargetArch::Rx7800XtGfx1101;
        cfg.safe_pin_budget_bytes = kPleMallRx7800XtSafePinBytes;
        cfg.host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
        cfg.pcie_effective_gbps = kPleMallRx7800XtDefaultPcieGbps;
        cfg.async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
        cfg.stage_next_layer_ple_in_cache = true;
        cfg.enforce_zero_ssd_pass = true;
        cfg.spill_tier = PleMallStorageTier::HostDdr5Pinned;
        return cfg;
    }

    static PleMallPlannerConfig for_rtx3060() noexcept {
        PleMallPlannerConfig cfg;
        cfg.arch = PleMallTargetArch::Rtx3060Sm86;
        cfg.safe_pin_budget_bytes = kPleMallRtx3060L2SafePinBytes;
        cfg.host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
        cfg.pcie_effective_gbps = kPleMallRtx3060DefaultPcieGbps;
        cfg.async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
        cfg.stage_next_layer_ple_in_cache = true;
        cfg.enforce_zero_ssd_pass = true;
        cfg.spill_tier = PleMallStorageTier::HostDdr5Pinned;
        return cfg;
    }
};

struct PleMallLayerRequest {
    std::uint32_t layer_index = 0u;
    std::uint64_t ple_row_bytes = 0u;
    // Active token IDs for Layer L (may contain duplicates across speculative draft tree).
    std::vector<std::uint32_t> layer_l_tokens;
    // Predicted token IDs for Layer L+1 PLE prefetch (if empty, reuses deduplicated Layer L tokens).
    std::vector<std::uint32_t> layer_l1_prefetch_tokens;
    // Predicted Layer L+1 hot MoE experts to co-pin with PLE rows in MALL/L2.
    std::vector<PredictedMoeExpert> layer_l1_experts;
    // Layer L GDN / Attention compute window available to hide Layer L+1 PLE async transfer.
    double layer_l_compute_us = 0.0;
    // Caller-requested SSD offload (always blocked under 0-SSD PASS invariant).
    bool request_ssd_offload = false;
};

struct PleMallJointPlan {
    bool env_enabled = false;
    bool zero_ssd_pass_verified = true;
    bool ssd_offload_blocked = false;
    bool inputs_sanitized = false;
    bool fits_cache_budget = true;
    PleMallTargetArch arch = PleMallTargetArch::Rx7800XtGfx1101;
    PleMallPlanStatus status = PleMallPlanStatus::Ok;
    PleMallStorageTier effective_spill_tier = PleMallStorageTier::HostDdr5Pinned;

    std::uint32_t layer_index = 0u;
    std::uint64_t safe_pin_budget_bytes = 0u;

    // Speculative draft tree token deduplication metrics.
    PleTokenDedupResult layer_l_dedup;
    PleTokenDedupResult layer_l1_dedup;

    // Joint MALL / L2 cache residency breakdown.
    std::uint64_t pinned_layer_l_ple_bytes = 0u;
    std::uint64_t spilled_layer_l_ple_bytes = 0u;
    std::uint64_t pinned_layer_l1_ple_bytes = 0u;
    std::uint64_t spilled_layer_l1_ple_bytes = 0u;
    std::uint64_t pinned_layer_l1_moe_bytes = 0u;
    std::uint64_t spilled_layer_l1_moe_bytes = 0u;
    std::uint64_t total_pinned_bytes = 0u;
    std::uint64_t remaining_cache_bytes = 0u;
    std::uint64_t total_ram_spill_bytes = 0u;
    std::uint64_t ssd_io_bytes = 0u;  // Hard invariant: ALWAYS 0 (0-SSD PASS)
    double cache_utilization_ratio = 0.0;  // in [0, 1]

    // Expert pinning decisions (deduplicated by expert_id).
    std::vector<std::uint32_t> pinned_expert_ids;
    std::vector<std::uint32_t> spilled_expert_ids;

    // Asynchronous Layer L+1 PLE prefetch overlap schedule.
    bool async_ple_prefetch_scheduled = false;
    double ple_prefetch_transfer_us = 0.0;
    double compute_overlap_window_us = 0.0;
    double hidden_ple_transfer_us = 0.0;
    double exposed_ple_stall_us = 0.0;
    double prefetch_hidden_ratio = 1.0;  // in [0, 1]
    double prefetch_issue_offset_us = 0.0;
};

class PleMallJointPrefetchPlanner {
public:
    explicit PleMallJointPrefetchPlanner(PleMallPlannerConfig config = PleMallPlannerConfig::for_rx7800xt()) noexcept
        : config_(config) {
        sanitize_config_();
    }

    const PleMallPlannerConfig& config() const noexcept { return config_; }

    // Deduplicates repeated token IDs across speculative draft trees while preserving
    // deterministic first-seen order. Computes exact byte savings with overflow guards.
    static PleTokenDedupResult deduplicate_tree_tokens(const std::vector<std::uint32_t>& tokens,
                                                       std::uint64_t ple_row_bytes) {
        PleTokenDedupResult out;
        out.raw_token_count = static_cast<std::uint64_t>(tokens.size());
        if (tokens.empty()) {
            return out;
        }

        out.unique_token_ids.reserve(tokens.size());
        std::unordered_set<std::uint32_t> seen;
        seen.reserve(tokens.size());
        for (std::uint32_t tok : tokens) {
            if (seen.insert(tok).second) {
                out.unique_token_ids.push_back(tok);
            }
        }

        out.unique_token_count = static_cast<std::uint64_t>(out.unique_token_ids.size());
        out.duplicate_token_count = out.raw_token_count - out.unique_token_count;
        out.raw_ple_bytes = ple_mall_sat_mul(out.raw_token_count, ple_row_bytes);
        out.dedup_ple_bytes = ple_mall_sat_mul(out.unique_token_count, ple_row_bytes);
        // Compute saved bytes directly from duplicate_token_count so saturation of
        // raw_ple_bytes and dedup_ple_bytes to UINT64_MAX cannot collapse savings to 0.
        out.saved_ple_bytes = ple_mall_sat_mul(out.duplicate_token_count, ple_row_bytes);

        if (out.raw_token_count > 0u) {
            out.dedup_savings_ratio = ple_mall_clamp01(
                static_cast<double>(out.duplicate_token_count) / static_cast<double>(out.raw_token_count));
        }
        return out;
    }

    // Computes a joint PLE + MoE cache pinning and async overlap prefetch plan for Layer L -> L+1.
    PleMallJointPlan plan(const PleMallLayerRequest& req) const {
        PleMallJointPlan out;
        out.env_enabled = ple_mall_prefetch_enabled();
        out.arch = config_.arch;
        out.layer_index = req.layer_index;
        out.safe_pin_budget_bytes = config_.safe_pin_budget_bytes;
        out.zero_ssd_pass_verified = true;
        out.ssd_io_bytes = 0u;
        out.effective_spill_tier = (config_.spill_tier == PleMallStorageTier::ForbiddenSsd)
                                       ? PleMallStorageTier::HostDdr5Pinned
                                       : config_.spill_tier;

        bool sanitized = config_sanitized_;
        if (req.request_ssd_offload || !config_.enforce_zero_ssd_pass ||
            config_.spill_tier == PleMallStorageTier::ForbiddenSsd) {
            out.ssd_offload_blocked = true;
        }

        const double compute_us = ple_mall_sanitize_nonneg(req.layer_l_compute_us, sanitized);
        out.compute_overlap_window_us = compute_us;

        // Step 1: Deduplicate speculative draft tree tokens for Layer L and Layer L+1.
        out.layer_l_dedup = deduplicate_tree_tokens(req.layer_l_tokens, req.ple_row_bytes);
        if (req.layer_l1_prefetch_tokens.empty()) {
            // Default to prefetching Layer L+1 PLE rows for the same deduplicated active tokens.
            out.layer_l1_dedup = out.layer_l_dedup;
        } else {
            out.layer_l1_dedup = deduplicate_tree_tokens(req.layer_l1_prefetch_tokens, req.ple_row_bytes);
        }

        // Handle zero-dim or completely empty requests cleanly.
        if (req.ple_row_bytes == 0u && req.layer_l1_experts.empty()) {
            out.inputs_sanitized = sanitized;
            out.remaining_cache_bytes = out.safe_pin_budget_bytes;
            out.prefetch_hidden_ratio = 1.0;
            out.exposed_ple_stall_us = 0.0;
            out.status = out.ssd_offload_blocked
                             ? PleMallPlanStatus::SsdOffloadBlocked
                             : (sanitized ? PleMallPlanStatus::SanitizedInvalidInputs
                                          : PleMallPlanStatus::ZeroDimOrEmpty);
            return out;
        }

        // Step 2: Joint MALL / L2 pinning budget allocation.
        // Priority order:
        //   (a) Layer L active unique PLE rows (required immediately by Layer L).
        //   (b) Layer L+1 prefetched unique PLE rows (when cache staging is enabled).
        //   (c) Predicted Layer L+1 hot MoE experts (shared experts first, then highest score).
        std::uint64_t budget_left = out.safe_pin_budget_bytes;

        auto allocate_ple_slice = [&](std::uint64_t demand_bytes,
                                      std::uint64_t row_bytes,
                                      std::uint64_t& pinned_out,
                                      std::uint64_t& spilled_out) {
            if (demand_bytes == 0u || row_bytes == 0u) {
                pinned_out = 0u;
                spilled_out = 0u;
                return;
            }
            if (demand_bytes <= budget_left) {
                pinned_out = demand_bytes;
                spilled_out = 0u;
                budget_left -= demand_bytes;
            } else {
                // Pin as many whole PLE rows as fit inside the remaining cache window.
                const std::uint64_t fit_rows = budget_left / row_bytes;
                pinned_out = ple_mall_sat_mul(fit_rows, row_bytes);
                if (pinned_out > budget_left) {
                    pinned_out = budget_left;
                }
                spilled_out = (demand_bytes >= pinned_out) ? (demand_bytes - pinned_out) : 0u;
                budget_left -= pinned_out;
            }
        };

        allocate_ple_slice(out.layer_l_dedup.dedup_ple_bytes,
                           req.ple_row_bytes,
                           out.pinned_layer_l_ple_bytes,
                           out.spilled_layer_l_ple_bytes);

        if (config_.stage_next_layer_ple_in_cache) {
            allocate_ple_slice(out.layer_l1_dedup.dedup_ple_bytes,
                               req.ple_row_bytes,
                               out.pinned_layer_l1_ple_bytes,
                               out.spilled_layer_l1_ple_bytes);
        } else {
            out.pinned_layer_l1_ple_bytes = 0u;
            out.spilled_layer_l1_ple_bytes = out.layer_l1_dedup.dedup_ple_bytes;
        }

        // Deduplicate & rank Layer L+1 MoE experts deterministically.
        struct RankedExpert {
            std::uint32_t expert_id = 0u;
            std::uint64_t weight_bytes = 0u;
            double score = 0.0;
            bool is_shared = false;
            std::size_t order = 0u;
        };

        std::vector<RankedExpert> unique_experts;
        unique_experts.reserve(req.layer_l1_experts.size());
        std::unordered_set<std::uint32_t> seen_experts;
        seen_experts.reserve(req.layer_l1_experts.size());

        for (std::size_t i = 0; i < req.layer_l1_experts.size(); ++i) {
            const auto& e = req.layer_l1_experts[i];
            const double clean_score = ple_mall_sanitize_nonneg(e.predicted_score, sanitized);
            if (!seen_experts.insert(e.expert_id).second) {
                continue;
            }
            if (e.weight_bytes == 0u) {
                continue;
            }
            unique_experts.push_back(RankedExpert{
                e.expert_id,
                e.weight_bytes,
                clean_score,
                e.is_shared_expert,
                i,
            });
        }

        std::sort(unique_experts.begin(), unique_experts.end(), [](const RankedExpert& a, const RankedExpert& b) {
            if (a.is_shared != b.is_shared) {
                return a.is_shared > b.is_shared;
            }
            if (a.score != b.score) {
                return a.score > b.score;
            }
            if (a.weight_bytes != b.weight_bytes) {
                return a.weight_bytes < b.weight_bytes;
            }
            return a.order < b.order;
        });

        for (const auto& e : unique_experts) {
            if (e.weight_bytes <= budget_left) {
                budget_left -= e.weight_bytes;
                out.pinned_layer_l1_moe_bytes = ple_mall_sat_add(out.pinned_layer_l1_moe_bytes, e.weight_bytes);
                out.pinned_expert_ids.push_back(e.expert_id);
            } else {
                out.spilled_layer_l1_moe_bytes = ple_mall_sat_add(out.spilled_layer_l1_moe_bytes, e.weight_bytes);
                out.spilled_expert_ids.push_back(e.expert_id);
            }
        }

        out.total_pinned_bytes = ple_mall_sat_add(
            ple_mall_sat_add(out.pinned_layer_l_ple_bytes, out.pinned_layer_l1_ple_bytes),
            out.pinned_layer_l1_moe_bytes);
        out.remaining_cache_bytes = budget_left;
        out.total_ram_spill_bytes = ple_mall_sat_add(
            ple_mall_sat_add(out.spilled_layer_l_ple_bytes, out.spilled_layer_l1_ple_bytes),
            out.spilled_layer_l1_moe_bytes);
        out.fits_cache_budget = (out.total_pinned_bytes <= out.safe_pin_budget_bytes);

        if (out.safe_pin_budget_bytes > 0u) {
            out.cache_utilization_ratio = ple_mall_clamp01(
                static_cast<double>(out.total_pinned_bytes) / static_cast<double>(out.safe_pin_budget_bytes));
        }

        // Step 3: Asynchronous Layer L+1 PLE prefetch overlap against Layer L compute.
        // Transfer bytes are the deduplicated Layer L+1 PLE rows.
        const std::uint64_t prefetch_bytes = out.layer_l1_dedup.dedup_ple_bytes;
        if (prefetch_bytes > 0u) {
            out.async_ple_prefetch_scheduled = true;
            // GB/s (1e9 B/s) == 1000 B/us.
            const double bytes_per_us = config_.pcie_effective_gbps * 1000.0;
            if (bytes_per_us > 0.0 && std::isfinite(bytes_per_us)) {
                const double raw_transfer_us =
                    (static_cast<double>(prefetch_bytes) / bytes_per_us) + config_.async_launch_overhead_us;
                if (std::isfinite(raw_transfer_us)) {
                    out.ple_prefetch_transfer_us = raw_transfer_us;
                } else {
                    sanitized = true;
                    out.ple_prefetch_transfer_us = std::numeric_limits<double>::max();
                }
            } else {
                sanitized = true;
                out.ple_prefetch_transfer_us = config_.async_launch_overhead_us;
            }

            out.hidden_ple_transfer_us = std::min(out.ple_prefetch_transfer_us, compute_us);
            out.exposed_ple_stall_us = std::max(0.0, out.ple_prefetch_transfer_us - compute_us);
            if (out.ple_prefetch_transfer_us > 0.0) {
                out.prefetch_hidden_ratio =
                    ple_mall_clamp01(out.hidden_ple_transfer_us / out.ple_prefetch_transfer_us);
            } else {
                out.prefetch_hidden_ratio = 1.0;
            }
            // Schedule just-in-time inside Layer L compute window to minimize early MALL pressure.
            out.prefetch_issue_offset_us =
                (compute_us > out.ple_prefetch_transfer_us) ? (compute_us - out.ple_prefetch_transfer_us) : 0.0;
        } else {
            out.async_ple_prefetch_scheduled = false;
            out.ple_prefetch_transfer_us = 0.0;
            out.hidden_ple_transfer_us = 0.0;
            out.exposed_ple_stall_us = 0.0;
            out.prefetch_hidden_ratio = 1.0;
            out.prefetch_issue_offset_us = 0.0;
        }

        out.inputs_sanitized = sanitized;
        if (out.ssd_offload_blocked) {
            out.status = PleMallPlanStatus::SsdOffloadBlocked;
        } else if (sanitized) {
            out.status = PleMallPlanStatus::SanitizedInvalidInputs;
        } else if (out.total_ram_spill_bytes > 0u) {
            out.status = PleMallPlanStatus::CachePressureSpillToRam;
        } else {
            out.status = PleMallPlanStatus::Ok;
        }

        return out;
    }

private:
    PleMallPlannerConfig config_;
    bool config_sanitized_ = false;

    void sanitize_config_() noexcept {
        if (config_.arch == PleMallTargetArch::Rx7800XtGfx1101 &&
            config_.safe_pin_budget_bytes > kPleMallRx7800XtSafePinBytes) {
            config_.safe_pin_budget_bytes = kPleMallRx7800XtSafePinBytes;
            config_sanitized_ = true;
        } else if (config_.arch == PleMallTargetArch::Rtx3060Sm86 &&
                   config_.safe_pin_budget_bytes > kPleMallRtx3060L2SafePinBytes) {
            config_.safe_pin_budget_bytes = kPleMallRtx3060L2SafePinBytes;
            config_sanitized_ = true;
        }

        if (!std::isfinite(config_.pcie_effective_gbps) || config_.pcie_effective_gbps <= 0.0 ||
            !std::isfinite(config_.pcie_effective_gbps * 1000.0)) {
            config_.pcie_effective_gbps = (config_.arch == PleMallTargetArch::Rtx3060Sm86)
                                              ? kPleMallRtx3060DefaultPcieGbps
                                              : kPleMallRx7800XtDefaultPcieGbps;
            config_sanitized_ = true;
        }

        if (!std::isfinite(config_.async_launch_overhead_us) || config_.async_launch_overhead_us < 0.0) {
            config_.async_launch_overhead_us = kPleMallDefaultAsyncLaunchUs;
            config_sanitized_ = true;
        }

        if (config_.host_ddr5_budget_bytes == 0u) {
            config_.host_ddr5_budget_bytes = kPleMallDefaultHostDdr5Bytes;
            config_sanitized_ = true;
        }
    }
};

}  // namespace strata::core
