#pragma once
// engine/include/strata/core/pregated_moe_scheduler.hpp
//
// Pack 19 Lane 7 (Track B: SOTA Inference Harvest)
// KTransformers / Pre-Gated MoE / MoE-Infinity / SSD-LLaMA
// Dynamic Cross-Layer Expert Lookahead Prefetcher & Heterogeneous GPU+CPU Load Balancer.
//
// Target Hardware:
//   - Primary GPU : AMD Radeon RX 7800 XT (gfx1101, 16 GiB GDDR6, 14848 MiB Safe HIP Cap)
//   - Secondary GPU (optional): NVIDIA RTX 3060 (sm_86, 12 GiB GDDR6, 28 GiB dual-GPU mode)
//   - Host CPU    : AMD Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5-5600)
//   - Cold Tier   : Read-Only NVMe (O_DIRECT prefetch hint, strictly 0-SSD PASS / 0 writes)
//
// Header-only C++20 in namespace strata::core. Default OFF (STRATA_PREGATED_MOE_SCHED=1).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvPregatedMoeSched = "STRATA_PREGATED_MOE_SCHED";

// Dynamic environment toggle: reads STRATA_PREGATED_MOE_SCHED on every call
// (NEVER static const-cached; default OFF; only exact "1" enables).
inline bool pregated_moe_sched_enabled() noexcept {
    return env_flag_enabled(kEnvPregatedMoeSched);
}

enum class ExecTarget : std::uint8_t {
    PrimaryGpu = 0,          // Resident on RX 7800 XT (gfx1101) VRAM
    SecondaryGpu = 1,        // Resident on optional RTX 3060 (sm_86) VRAM (28 GiB dual-GPU mode)
    CpuZen5 = 2,             // Compute on Ryzen 7 9700X AVX-512 from DDR5 RAM (avoids PCIe stall)
    PcieStreamToGpu = 3,     // Async PCIe DMA stream to Primary GPU when batch T amortizes transfer
    NvmeReadOnlyStream = 4,  // Cold expert read-only O_DIRECT prefetch hint (strictly 0 SSD writes)
};

inline const char* exec_target_name(ExecTarget target) noexcept {
    switch (target) {
        case ExecTarget::PrimaryGpu:         return "PRIMARY_GPU_RX7800XT";
        case ExecTarget::SecondaryGpu:       return "SECONDARY_GPU_RTX3060";
        case ExecTarget::CpuZen5:            return "CPU_ZEN5_AVX512";
        case ExecTarget::PcieStreamToGpu:    return "PCIE_STREAM_TO_GPU";
        case ExecTarget::NvmeReadOnlyStream: return "NVME_READONLY_ODIRECT";
    }
    return "UNKNOWN";
}

enum class ExpertResidency : std::uint8_t {
    PrimaryGpuVram = 0,
    SecondaryGpuVram = 1,
    HostRamDdr5 = 2,
    NvmeColdReadOnly = 3,
};

namespace pregated_detail {

inline constexpr double kUnavailableLatencyUs = 1.0e12;
inline constexpr std::uint32_t kMaxSparseFanoutCap = 64u;

inline double clamp01(double v) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0, 1.0) : 0.0;
}

inline float clamp01f(float v) noexcept {
    return std::isfinite(v) ? std::clamp(v, 0.0f, 1.0f) : 0.0f;
}

inline double sanitize_nonneg(double v, double fallback = 0.0) noexcept {
    if (!std::isfinite(v) || v < 0.0) {
        return fallback;
    }
    return v;
}

inline double sanitize_positive(double v, double fallback) noexcept {
    if (!std::isfinite(v) || v <= 0.0) {
        return fallback;
    }
    return v;
}

// Transfer time in microseconds for `bytes` over `bw_gbps` (decimal GB/s = 1e9 B/s = 1e3 B/us).
inline double safe_transfer_us(std::uint64_t bytes, double bw_gbps) noexcept {
    if (bytes == 0u) {
        return 0.0;
    }
    if (!std::isfinite(bw_gbps) || bw_gbps <= 0.0) {
        return kUnavailableLatencyUs;
    }
    const double bytes_per_us = bw_gbps * 1.0e3;
    const double us = static_cast<double>(bytes) / bytes_per_us;
    return std::isfinite(us) ? us : kUnavailableLatencyUs;
}

// Compute time in microseconds for `total_flops` on `tflops` (1e12 FLOP/s = 1e6 FLOP/us).
inline double safe_compute_us(double total_flops, double tflops) noexcept {
    if (std::isinf(total_flops) && total_flops > 0.0) {
        return kUnavailableLatencyUs;
    }
    if (!std::isfinite(total_flops) || total_flops <= 0.0) {
        return 0.0;
    }
    if (!std::isfinite(tflops) || tflops <= 0.0) {
        return kUnavailableLatencyUs;
    }
    const double flops_per_us = tflops * 1.0e6;
    const double us = total_flops / flops_per_us;
    return std::isfinite(us) ? us : kUnavailableLatencyUs;
}

}  // namespace pregated_detail

// ============================================================================
// 1. CrossLayerCoactivationPredictor
//    Online sparse Markov table P(expert_next at L+1 | expert_cur at L)
//    with EMA decay and sequence-locality heat score.
//    Memory is strictly bounded to O(num_layers * num_experts * max_fanout).
//    Prediction runs in O(active_experts * max_fanout) with zero O(E) sweeps.
// ============================================================================

struct PredictorConfig {
    std::uint32_t num_layers = 40u;
    std::uint32_t num_experts = 128u;
    std::uint32_t max_fanout = 8u;       // Fixed sparse fanout per (layer, expert)
    float ema_alpha = 0.25f;             // Exponential moving average update rate in (0, 1]
    float locality_decay = 0.15f;        // Exponential decay per step for sequence-locality heat
    float locality_weight = 0.15f;       // Blend weight for sequence-locality heat in [0, 1]
};

struct PrefetchCandidate {
    std::uint32_t expert_id = 0u;
    float confidence = 0.0f;
    float markov_score = 0.0f;
    float locality_score = 0.0f;
};

class CrossLayerCoactivationPredictor {
public:
    struct SparseEdge {
        std::uint32_t next_expert = 0u;
        float score = 0.0f;
    };

    explicit CrossLayerCoactivationPredictor(PredictorConfig cfg = {})
        : num_layers_(cfg.num_layers),
          num_experts_(cfg.num_experts),
          max_fanout_(std::clamp(cfg.max_fanout == 0u ? 1u : cfg.max_fanout,
                                 1u,
                                 pregated_detail::kMaxSparseFanoutCap)),
          ema_alpha_(sanitize_alpha(cfg.ema_alpha, 0.25f)),
          locality_decay_(sanitize_alpha(cfg.locality_decay, 0.15f)),
          locality_weight_(pregated_detail::clamp01f(cfg.locality_weight)) {
        const std::size_t transition_layers = (num_layers_ > 1u) ? (num_layers_ - 1u) : 0u;
        const std::size_t total_rows = transition_layers * static_cast<std::size_t>(num_experts_);
        edges_.assign(total_rows * static_cast<std::size_t>(max_fanout_), SparseEdge{});
        row_counts_.assign(total_rows, 0u);

        const std::size_t total_layer_experts =
            static_cast<std::size_t>(num_layers_) * static_cast<std::size_t>(num_experts_);
        locality_heat_.assign(total_layer_experts, 0.0f);
        locality_last_step_.assign(total_layer_experts, 0u);
        layer_step_.assign(num_layers_, 0u);

        hot_ring_.assign(static_cast<std::size_t>(num_layers_) * static_cast<std::size_t>(max_fanout_),
                         SparseEdge{});
        hot_ring_counts_.assign(num_layers_, 0u);
    }

    std::uint32_t num_layers() const noexcept { return num_layers_; }
    std::uint32_t num_experts() const noexcept { return num_experts_; }
    std::uint32_t max_fanout() const noexcept { return max_fanout_; }
    float ema_alpha() const noexcept { return ema_alpha_; }
    float locality_weight() const noexcept { return locality_weight_; }

    // Exact bounded heap footprint of internal tables (O(L * E * F), never O(L * E^2)).
    std::size_t memory_bytes() const noexcept {
        return edges_.capacity() * sizeof(SparseEdge) +
               row_counts_.capacity() * sizeof(std::uint8_t) +
               locality_heat_.capacity() * sizeof(float) +
               locality_last_step_.capacity() * sizeof(std::uint64_t) +
               layer_step_.capacity() * sizeof(std::uint64_t) +
               hot_ring_.capacity() * sizeof(SparseEdge) +
               hot_ring_counts_.capacity() * sizeof(std::uint8_t);
    }

    void reset_sequence_locality() noexcept {
        std::fill(locality_heat_.begin(), locality_heat_.end(), 0.0f);
        std::fill(locality_last_step_.begin(), locality_last_step_.end(), 0u);
        std::fill(layer_step_.begin(), layer_step_.end(), 0u);
        std::fill(hot_ring_counts_.begin(), hot_ring_counts_.end(), 0u);
    }

    void reset() noexcept {
        std::fill(row_counts_.begin(), row_counts_.end(), 0u);
        reset_sequence_locality();
    }

    // Observe co-activation between `layer` (current_experts) and `layer + 1` (next_experts).
    void observe(std::uint32_t layer,
                 const std::vector<std::uint32_t>& current_experts,
                 const std::vector<std::uint32_t>& next_experts) {
        if (num_layers_ < 2u || num_experts_ == 0u || layer >= num_layers_ - 1u) {
            return;
        }
        if (current_experts.empty() || next_experts.empty()) {
            return;
        }

        // Filter & deduplicate valid current and next experts before mutating any state.
        std::vector<std::uint32_t> valid_cur;
        valid_cur.reserve(current_experts.size());
        for (std::uint32_t cur : current_experts) {
            if (cur < num_experts_ &&
                std::find(valid_cur.begin(), valid_cur.end(), cur) == valid_cur.end()) {
                valid_cur.push_back(cur);
            }
        }
        if (valid_cur.empty()) {
            return;
        }

        std::vector<std::uint32_t> valid_next;
        valid_next.reserve(next_experts.size());
        for (std::uint32_t nxt : next_experts) {
            if (nxt < num_experts_ &&
                std::find(valid_next.begin(), valid_next.end(), nxt) == valid_next.end()) {
                valid_next.push_back(nxt);
            }
        }
        if (valid_next.empty()) {
            return;
        }

        // Update sequence-locality heat at layer + 1 in O(|valid_next| * max_fanout).
        const std::uint32_t next_layer = layer + 1u;
        const std::uint64_t next_step = ++layer_step_[next_layer];
        for (std::uint32_t nxt : valid_next) {
            const float updated_heat = touch_locality_heat(next_layer, nxt, next_step);
            update_hot_ring(next_layer, nxt, updated_heat, next_step);
        }

        // Update sparse Markov rows for each unique valid current expert.
        const float keep = 1.0f - ema_alpha_;
        for (std::uint32_t cur : valid_cur) {
            const std::size_t row_idx = row_index(layer, cur);
            const std::size_t base = row_idx * static_cast<std::size_t>(max_fanout_);
            std::uint8_t count = row_counts_[row_idx];

            // Decay existing edges in this sparse row.
            for (std::uint8_t i = 0u; i < count; ++i) {
                edges_[base + i].score *= keep;
            }

            // Reinforce or insert each observed next expert.
            for (std::uint32_t nxt : valid_next) {
                bool found = false;
                for (std::uint8_t i = 0u; i < count; ++i) {
                    if (edges_[base + i].next_expert == nxt) {
                        edges_[base + i].score =
                            pregated_detail::clamp01f(edges_[base + i].score + ema_alpha_);
                        found = true;
                        break;
                    }
                }
                if (found) {
                    continue;
                }
                if (count < max_fanout_) {
                    edges_[base + count] = SparseEdge{nxt, ema_alpha_};
                    ++count;
                } else {
                    // Evict lowest-score edge when the new observation is at least as strong.
                    std::uint8_t min_idx = 0u;
                    float min_score = edges_[base].score;
                    for (std::uint8_t i = 1u; i < count; ++i) {
                        if (edges_[base + i].score < min_score) {
                            min_score = edges_[base + i].score;
                            min_idx = i;
                        }
                    }
                    if (ema_alpha_ >= min_score) {
                        edges_[base + min_idx] = SparseEdge{nxt, ema_alpha_};
                    }
                }
            }
            row_counts_[row_idx] = count;
        }
    }

    // Predict top-K lookahead prefetch candidates for `layer + 1` in O(|current_experts| * max_fanout).
    std::vector<PrefetchCandidate> predict_next_layer(
        std::uint32_t layer,
        const std::vector<std::uint32_t>& current_experts,
        std::uint32_t top_k) const {
        std::vector<PrefetchCandidate> out;
        if (top_k == 0u || num_layers_ < 2u || num_experts_ == 0u || layer >= num_layers_ - 1u) {
            return out;
        }

        const std::uint32_t next_layer = layer + 1u;
        const std::uint64_t next_step = layer_step_[next_layer];

        // Accumulate Markov transitions in a compact candidate list (size <= |cur| * max_fanout + max_fanout).
        struct Accum {
            std::uint32_t expert_id = 0u;
            float markov_sum = 0.0f;
        };
        std::vector<Accum> accums;
        accums.reserve(current_experts.size() * static_cast<std::size_t>(max_fanout_) +
                       static_cast<std::size_t>(max_fanout_));

        std::uint32_t valid_cur_count = 0u;
        std::vector<std::uint32_t> seen_cur;
        seen_cur.reserve(current_experts.size());

        for (std::uint32_t cur : current_experts) {
            if (cur >= num_experts_) {
                continue;
            }
            if (std::find(seen_cur.begin(), seen_cur.end(), cur) != seen_cur.end()) {
                continue;
            }
            seen_cur.push_back(cur);
            ++valid_cur_count;

            const std::size_t row_idx = row_index(layer, cur);
            const std::size_t base = row_idx * static_cast<std::size_t>(max_fanout_);
            const std::uint8_t count = row_counts_[row_idx];
            for (std::uint8_t i = 0u; i < count; ++i) {
                const SparseEdge& e = edges_[base + i];
                if (!std::isfinite(e.score) || e.score <= 0.0f) {
                    continue;
                }
                bool merged = false;
                for (auto& a : accums) {
                    if (a.expert_id == e.next_expert) {
                        a.markov_sum += e.score;
                        merged = true;
                        break;
                    }
                }
                if (!merged) {
                    accums.push_back(Accum{e.next_expert, e.score});
                }
            }
        }

        // Also consider hot-ring experts for sequence-locality fallback / cold-start.
        const std::size_t ring_base =
            static_cast<std::size_t>(next_layer) * static_cast<std::size_t>(max_fanout_);
        const std::uint8_t ring_count = hot_ring_counts_[next_layer];
        for (std::uint8_t i = 0u; i < ring_count; ++i) {
            const std::uint32_t eid = hot_ring_[ring_base + i].next_expert;
            bool exists = false;
            for (const auto& a : accums) {
                if (a.expert_id == eid) {
                    exists = true;
                    break;
                }
            }
            if (!exists) {
                accums.push_back(Accum{eid, 0.0f});
            }
        }

        if (accums.empty()) {
            return out;
        }

        const float inv_cur =
            (valid_cur_count > 0u) ? (1.0f / static_cast<float>(valid_cur_count)) : 0.0f;
        const float markov_weight = 1.0f - locality_weight_;

        out.reserve(accums.size());
        for (const auto& a : accums) {
            const float markov_norm = pregated_detail::clamp01f(a.markov_sum * inv_cur);
            const float loc_heat = read_locality_heat(next_layer, a.expert_id, next_step);
            const float conf = pregated_detail::clamp01f(
                markov_weight * markov_norm + locality_weight_ * loc_heat);
            if (conf > 0.0f) {
                out.push_back(PrefetchCandidate{a.expert_id, conf, markov_norm, loc_heat});
            }
        }

        const std::size_t k = std::min<std::size_t>(top_k, out.size());
        std::partial_sort(out.begin(),
                          out.begin() + static_cast<std::ptrdiff_t>(k),
                          out.end(),
                          [](const PrefetchCandidate& lhs, const PrefetchCandidate& rhs) {
                              if (lhs.confidence != rhs.confidence) {
                                  return lhs.confidence > rhs.confidence;
                              }
                              return lhs.expert_id < rhs.expert_id;
                          });
        out.resize(k);
        return out;
    }

    // Inspect sparse row count for testing bounded fanout invariants.
    std::uint8_t row_fanout(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        if (num_layers_ < 2u || layer >= num_layers_ - 1u || expert_id >= num_experts_) {
            return 0u;
        }
        return row_counts_[row_index(layer, expert_id)];
    }

private:
    static float sanitize_alpha(float v, float fallback) noexcept {
        if (!std::isfinite(v) || v <= 0.0f || v > 1.0f) {
            return fallback;
        }
        return v;
    }

    std::size_t row_index(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts_) +
               static_cast<std::size_t>(expert_id);
    }

    std::size_t heat_index(std::uint32_t layer, std::uint32_t expert_id) const noexcept {
        return static_cast<std::size_t>(layer) * static_cast<std::size_t>(num_experts_) +
               static_cast<std::size_t>(expert_id);
    }

    float read_locality_heat(std::uint32_t layer,
                             std::uint32_t expert_id,
                             std::uint64_t current_step) const noexcept {
        const std::size_t idx = heat_index(layer, expert_id);
        const float raw = locality_heat_[idx];
        if (!std::isfinite(raw) || raw <= 0.0f) {
            return 0.0f;
        }
        const std::uint64_t last = locality_last_step_[idx];
        if (current_step <= last) {
            return pregated_detail::clamp01f(raw);
        }
        const std::uint64_t delta = current_step - last;
        if (delta > 64u) {
            return 0.0f;
        }
        const float decayed = raw * std::pow(1.0f - locality_decay_, static_cast<float>(delta));
        return pregated_detail::clamp01f(decayed);
    }

    float touch_locality_heat(std::uint32_t layer,
                              std::uint32_t expert_id,
                              std::uint64_t current_step) noexcept {
        const float decayed = read_locality_heat(layer, expert_id, current_step);
        const float updated =
            pregated_detail::clamp01f(decayed * (1.0f - locality_decay_) + locality_decay_);
        const std::size_t idx = heat_index(layer, expert_id);
        locality_heat_[idx] = updated;
        locality_last_step_[idx] = current_step;
        return updated;
    }

    void update_hot_ring(std::uint32_t layer,
                         std::uint32_t expert_id,
                         float heat,
                         std::uint64_t current_step) noexcept {
        const std::size_t base =
            static_cast<std::size_t>(layer) * static_cast<std::size_t>(max_fanout_);
        std::uint8_t count = hot_ring_counts_[layer];
        for (std::uint8_t i = 0u; i < count; ++i) {
            if (hot_ring_[base + i].next_expert == expert_id) {
                hot_ring_[base + i].score = heat;
                return;
            }
        }
        if (count < max_fanout_) {
            hot_ring_[base + count] = SparseEdge{expert_id, heat};
            hot_ring_counts_[layer] = static_cast<std::uint8_t>(count + 1u);
            return;
        }
        std::uint8_t min_idx = 0u;
        float min_val = read_locality_heat(layer, hot_ring_[base].next_expert, current_step);
        hot_ring_[base].score = min_val;
        for (std::uint8_t i = 1u; i < count; ++i) {
            const float cur_val =
                read_locality_heat(layer, hot_ring_[base + i].next_expert, current_step);
            hot_ring_[base + i].score = cur_val;
            if (cur_val < min_val) {
                min_val = cur_val;
                min_idx = i;
            }
        }
        if (heat >= min_val) {
            hot_ring_[base + min_idx] = SparseEdge{expert_id, heat};
        }
    }

    std::uint32_t num_layers_ = 0u;
    std::uint32_t num_experts_ = 0u;
    std::uint32_t max_fanout_ = 8u;
    float ema_alpha_ = 0.25f;
    float locality_decay_ = 0.15f;
    float locality_weight_ = 0.15f;

    std::vector<SparseEdge> edges_;
    std::vector<std::uint8_t> row_counts_;
    std::vector<float> locality_heat_;
    std::vector<std::uint64_t> locality_last_step_;
    std::vector<std::uint64_t> layer_step_;
    std::vector<SparseEdge> hot_ring_;
    std::vector<std::uint8_t> hot_ring_counts_;
};

// ============================================================================
// 2. HeteroExpertPlacementPlanner
//    Cost-model placement per routed expert across:
//      - PrimaryGpu (RX 7800 XT gfx1101, 16 GiB / 14848 MiB safe HIP cap)
//      - SecondaryGpu (optional RTX 3060 sm_86, 12 GiB -> 28 GiB dual-GPU mode)
//      - CpuZen5 (Ryzen 7 9700X AVX-512, 32 GiB DDR5-5600)
//      - PcieStreamToGpu (async DMA prefetch when batch T makes GPU win)
//      - NvmeReadOnlyStream (cold expert read-only O_DIRECT, strictly 0 SSD writes)
// ============================================================================

struct HeteroHardwareProfile {
    // Primary GPU: AMD Radeon RX 7800 XT (gfx1101, 16 GiB)
    double primary_gpu_physical_gib = 16.0;
    double primary_gpu_safe_vram_mib = opt::kRx7800XtSafeHipCapMiB;  // 14848 MiB
    double primary_gpu_bw_gbps = 486.72;                             // 624 * 0.78 effective GDDR6
    double primary_gpu_tflops = 35.0;                                // effective FP16/BF16
    double primary_gpu_launch_us = 15.0;
    double pcie_primary_bw_gbps = 26.0;                              // PCIe 4.0 x16 effective DMA

    // Optional Secondary GPU: NVIDIA RTX 3060 (sm_86, 12 GiB)
    bool has_secondary_gpu = false;
    double secondary_gpu_physical_gib = 12.0;
    double secondary_gpu_safe_vram_mib = 11264.0;  // 11 GiB safe CUDA cap
    double secondary_gpu_bw_gbps = 280.8;          // 360 * 0.78 effective GDDR6
    double secondary_gpu_tflops = 24.0;            // effective FP16
    double secondary_gpu_launch_us = 18.0;
    double pcie_secondary_bw_gbps = 13.0;          // PCIe 4.0 x8 / 3.0 x16 effective

    // Host CPU: AMD Ryzen 7 9700X (Zen 5 AVX-512, 32 GiB DDR5-5600)
    double cpu_ram_gib = 32.0;
    double cpu_ddr_bw_gbps = 68.0;    // Effective dual-channel DDR5-5600
    double cpu_tflops = 1.0;          // Effective Zen 5 AVX-512 dequant + FMA throughput
    double cpu_dispatch_us = 12.0;

    // Cold Tier: Read-Only NVMe (0-SSD PASS: strictly 0 writes)
    double nvme_read_bw_gbps = 5.5;
    double nvme_read_overhead_us = 45.0;
    bool nvme_write_allowed = false;  // Invariant: planner always enforces read-only

    double total_physical_vram_gib() const noexcept {
        const double p = pregated_detail::sanitize_nonneg(primary_gpu_physical_gib);
        const double s =
            has_secondary_gpu ? pregated_detail::sanitize_nonneg(secondary_gpu_physical_gib) : 0.0;
        return p + s;
    }

    double total_safe_vram_mib() const noexcept {
        const double p = pregated_detail::sanitize_nonneg(primary_gpu_safe_vram_mib);
        const double s =
            has_secondary_gpu ? pregated_detail::sanitize_nonneg(secondary_gpu_safe_vram_mib) : 0.0;
        return p + s;
    }

    static HeteroHardwareProfile rx7800xt_single_gpu() noexcept {
        HeteroHardwareProfile p{};
        p.has_secondary_gpu = false;
        p.nvme_write_allowed = false;
        return p;
    }

    static HeteroHardwareProfile rx7800xt_plus_rtx3060_dual_gpu() noexcept {
        HeteroHardwareProfile p{};
        p.has_secondary_gpu = true;
        p.nvme_write_allowed = false;
        return p;
    }
};

struct ExpertPlacementRequest {
    std::uint32_t layer = 0u;
    std::uint32_t expert_id = 0u;
    ExpertResidency residency = ExpertResidency::HostRamDdr5;
    std::uint64_t expert_bytes = 16ULL << 20;  // 16 MiB quantized expert
    double bytes_per_param = 0.5625;           // Q4_K (~4.5 bits/param)
    double explicit_flops_per_token = 0.0;     // Optional override (>0 uses explicit value)
    std::uint32_t batch_tokens = 1u;           // T (tokens routed to this expert)
    double prefetch_overlap_ratio = 0.0;       // [0, 1] transfer fraction hidden by lookahead
    double lookahead_confidence = 0.0;         // [0, 1] confidence from CrossLayerCoactivationPredictor
};

struct ExpertPlacementDecision {
    std::uint32_t layer = 0u;
    std::uint32_t expert_id = 0u;
    ExecTarget target = ExecTarget::CpuZen5;

    double estimated_us = 0.0;
    double cpu_compute_us = 0.0;
    double pcie_transfer_us = 0.0;
    double gpu_compute_us = 0.0;
    double nvme_read_us = 0.0;

    bool ssd_write_issued = false;       // Strictly false (0-SSD PASS invariant)
    bool read_only_odirect_hint = false; // True only for NvmeReadOnlyStream
    bool used_secondary_gpu = false;
};

struct LayerSchedulePlan {
    std::vector<ExpertPlacementDecision> decisions;
    std::uint32_t primary_gpu_count = 0u;
    std::uint32_t secondary_gpu_count = 0u;
    std::uint32_t cpu_zen5_count = 0u;
    std::uint32_t pcie_stream_count = 0u;
    std::uint32_t nvme_readonly_count = 0u;
    std::uint32_t total_ssd_writes = 0u;  // Strictly 0 (0-SSD PASS)
    double sum_estimated_us = 0.0;
    double max_expert_us = 0.0;
};

class HeteroExpertPlacementPlanner {
public:
    explicit HeteroExpertPlacementPlanner(
        HeteroHardwareProfile profile = HeteroHardwareProfile::rx7800xt_single_gpu()) noexcept
        : profile_(profile) {
        // Enforce 0-SSD PASS read-only invariant regardless of caller struct mutation.
        profile_.nvme_write_allowed = false;
    }

    const HeteroHardwareProfile& profile() const noexcept { return profile_; }

    ExpertPlacementDecision plan_expert(const ExpertPlacementRequest& req) const noexcept {
        ExpertPlacementDecision d{};
        d.layer = req.layer;
        d.expert_id = req.expert_id;
        d.ssd_write_issued = false;

        if (req.batch_tokens == 0u) {
            if (req.residency == ExpertResidency::PrimaryGpuVram) {
                d.target = ExecTarget::PrimaryGpu;
            } else if (req.residency == ExpertResidency::SecondaryGpuVram &&
                       profile_.has_secondary_gpu) {
                d.target = ExecTarget::SecondaryGpu;
                d.used_secondary_gpu = true;
            } else if (req.residency == ExpertResidency::NvmeColdReadOnly) {
                d.target = ExecTarget::NvmeReadOnlyStream;
                d.read_only_odirect_hint = true;
            } else {
                d.target = ExecTarget::CpuZen5;
            }
            d.estimated_us = 0.0;
            return d;
        }

        const double flops_per_token = compute_flops_per_token(req);
        const double total_flops = flops_per_token * static_cast<double>(req.batch_tokens);
        const double overlap = pregated_detail::clamp01(req.prefetch_overlap_ratio);

        // Compute roofline latencies for Primary GPU, Secondary GPU, CPU Zen 5, and PCIe.
        const double primary_gpu_us = estimate_gpu_us(
            req.expert_bytes, total_flops,
            profile_.primary_gpu_bw_gbps, profile_.primary_gpu_tflops,
            profile_.primary_gpu_launch_us);

        const double secondary_gpu_us = profile_.has_secondary_gpu
            ? estimate_gpu_us(
                  req.expert_bytes, total_flops,
                  profile_.secondary_gpu_bw_gbps, profile_.secondary_gpu_tflops,
                  profile_.secondary_gpu_launch_us)
            : pregated_detail::kUnavailableLatencyUs;

        const double cpu_us = estimate_cpu_us(req.expert_bytes, total_flops);

        const double raw_pcie_us =
            pregated_detail::safe_transfer_us(req.expert_bytes, profile_.pcie_primary_bw_gbps);
        const double exposed_pcie_us =
            (raw_pcie_us >= pregated_detail::kUnavailableLatencyUs)
                ? pregated_detail::kUnavailableLatencyUs
                : raw_pcie_us * (1.0 - overlap);

        d.cpu_compute_us = cpu_us;
        d.gpu_compute_us = primary_gpu_us;
        d.pcie_transfer_us = exposed_pcie_us;

        switch (req.residency) {
            case ExpertResidency::PrimaryGpuVram: {
                d.target = ExecTarget::PrimaryGpu;
                d.pcie_transfer_us = 0.0;
                d.estimated_us = primary_gpu_us;
                return d;
            }

            case ExpertResidency::SecondaryGpuVram: {
                if (profile_.has_secondary_gpu &&
                    secondary_gpu_us < pregated_detail::kUnavailableLatencyUs) {
                    d.target = ExecTarget::SecondaryGpu;
                    d.gpu_compute_us = secondary_gpu_us;
                    d.pcie_transfer_us = 0.0;
                    d.estimated_us = secondary_gpu_us;
                    d.used_secondary_gpu = true;
                    return d;
                }
                // Secondary GPU disabled or unavailable -> fall through to Host CPU vs PCIe decision.
                break;
            }

            case ExpertResidency::NvmeColdReadOnly: {
                const double raw_nvme_us =
                    pregated_detail::safe_transfer_us(req.expert_bytes, profile_.nvme_read_bw_gbps);
                const double exposed_nvme_us =
                    (raw_nvme_us >= pregated_detail::kUnavailableLatencyUs)
                        ? pregated_detail::kUnavailableLatencyUs
                        : raw_nvme_us * (1.0 - overlap) +
                              pregated_detail::sanitize_nonneg(profile_.nvme_read_overhead_us);
                const double pcie_plus_gpu_us = safe_add_latency(exposed_pcie_us, primary_gpu_us);
                const double downstream_us = std::min(cpu_us, pcie_plus_gpu_us);

                d.target = ExecTarget::NvmeReadOnlyStream;
                d.nvme_read_us = exposed_nvme_us;
                d.read_only_odirect_hint = true;
                d.ssd_write_issued = false;
                d.estimated_us = safe_add_latency(exposed_nvme_us, downstream_us);
                return d;
            }

            case ExpertResidency::HostRamDdr5:
                break;
        }

        // Host DDR5 resident: compare CPU Zen 5 AVX-512 vs PCIe DMA + Primary GPU.
        const double pcie_plus_gpu_us = safe_add_latency(exposed_pcie_us, primary_gpu_us);
        if (cpu_us < pcie_plus_gpu_us) {
            d.target = ExecTarget::CpuZen5;
            d.estimated_us = cpu_us;
        } else if (pcie_plus_gpu_us < pregated_detail::kUnavailableLatencyUs) {
            d.target = ExecTarget::PcieStreamToGpu;
            d.estimated_us = pcie_plus_gpu_us;
        } else {
            // Both unavailable (e.g., zeroed bandwidth edge case): safe finite fallback.
            d.target = ExecTarget::CpuZen5;
            d.estimated_us = cpu_us;
        }
        return d;
    }

    LayerSchedulePlan plan_layer(const std::vector<ExpertPlacementRequest>& requests) const {
        LayerSchedulePlan plan{};
        plan.decisions.reserve(requests.size());
        for (const auto& req : requests) {
            const ExpertPlacementDecision d = plan_expert(req);
            switch (d.target) {
                case ExecTarget::PrimaryGpu:         ++plan.primary_gpu_count; break;
                case ExecTarget::SecondaryGpu:       ++plan.secondary_gpu_count; break;
                case ExecTarget::CpuZen5:            ++plan.cpu_zen5_count; break;
                case ExecTarget::PcieStreamToGpu:    ++plan.pcie_stream_count; break;
                case ExecTarget::NvmeReadOnlyStream: ++plan.nvme_readonly_count; break;
            }
            if (d.ssd_write_issued) {
                ++plan.total_ssd_writes;
            }
            plan.sum_estimated_us += d.estimated_us;
            plan.max_expert_us = std::max(plan.max_expert_us, d.estimated_us);
            plan.decisions.push_back(d);
        }
        return plan;
    }

private:
    static double compute_flops_per_token(const ExpertPlacementRequest& req) noexcept {
        if (std::isfinite(req.explicit_flops_per_token) && req.explicit_flops_per_token > 0.0) {
            return req.explicit_flops_per_token;
        }
        if (req.expert_bytes == 0u) {
            return 0.0;
        }
        const double bpp = pregated_detail::sanitize_positive(req.bytes_per_param, 0.5625);
        const double params = static_cast<double>(req.expert_bytes) / bpp;
        return 2.0 * params;  // 2 FLOPs (mul + add) per parameter per token
    }

    static double estimate_gpu_us(std::uint64_t expert_bytes,
                                  double total_flops,
                                  double bw_gbps,
                                  double tflops,
                                  double launch_us) noexcept {
        const double mem_us = pregated_detail::safe_transfer_us(expert_bytes, bw_gbps);
        const double cmp_us = pregated_detail::safe_compute_us(total_flops, tflops);
        if (mem_us >= pregated_detail::kUnavailableLatencyUs ||
            cmp_us >= pregated_detail::kUnavailableLatencyUs) {
            return pregated_detail::kUnavailableLatencyUs;
        }
        return std::max(mem_us, cmp_us) + pregated_detail::sanitize_nonneg(launch_us);
    }

    double estimate_cpu_us(std::uint64_t expert_bytes, double total_flops) const noexcept {
        const double mem_us =
            pregated_detail::safe_transfer_us(expert_bytes, profile_.cpu_ddr_bw_gbps);
        const double cmp_us = pregated_detail::safe_compute_us(total_flops, profile_.cpu_tflops);
        if (mem_us >= pregated_detail::kUnavailableLatencyUs ||
            cmp_us >= pregated_detail::kUnavailableLatencyUs) {
            return pregated_detail::kUnavailableLatencyUs;
        }
        return std::max(mem_us, cmp_us) + pregated_detail::sanitize_nonneg(profile_.cpu_dispatch_us);
    }

    static double safe_add_latency(double a, double b) noexcept {
        if (a >= pregated_detail::kUnavailableLatencyUs ||
            b >= pregated_detail::kUnavailableLatencyUs) {
            return pregated_detail::kUnavailableLatencyUs;
        }
        const double s = a + b;
        return std::isfinite(s) ? std::min(s, pregated_detail::kUnavailableLatencyUs)
                                : pregated_detail::kUnavailableLatencyUs;
    }

    HeteroHardwareProfile profile_;
};

// ============================================================================
// 3. PregatedMoeScheduler
//    Unified runtime facade combining CrossLayerCoactivationPredictor +
//    HeteroExpertPlacementPlanner gated dynamically by STRATA_PREGATED_MOE_SCHED.
// ============================================================================

class PregatedMoeScheduler {
public:
    explicit PregatedMoeScheduler(
        PredictorConfig predictor_cfg = {},
        HeteroHardwareProfile hw_profile = HeteroHardwareProfile::rx7800xt_single_gpu())
        : predictor_(predictor_cfg), planner_(hw_profile) {}

    bool is_enabled() const noexcept { return pregated_moe_sched_enabled(); }

    const CrossLayerCoactivationPredictor& predictor() const noexcept { return predictor_; }
    CrossLayerCoactivationPredictor& predictor() noexcept { return predictor_; }

    const HeteroExpertPlacementPlanner& planner() const noexcept { return planner_; }

    void observe_transition(std::uint32_t layer,
                            const std::vector<std::uint32_t>& current_experts,
                            const std::vector<std::uint32_t>& next_experts) {
        if (!is_enabled()) {
            return;
        }
        predictor_.observe(layer, current_experts, next_experts);
    }

    std::vector<PrefetchCandidate> predict_prefetch(
        std::uint32_t layer,
        const std::vector<std::uint32_t>& current_experts,
        std::uint32_t top_k) const {
        if (!is_enabled()) {
            return {};
        }
        return predictor_.predict_next_layer(layer, current_experts, top_k);
    }

    LayerSchedulePlan schedule_layer(const std::vector<ExpertPlacementRequest>& requests) const {
        if (!is_enabled()) {
            // Disabled baseline: no lookahead overlap, no speculative PCIe streaming.
            std::vector<ExpertPlacementRequest> baseline = requests;
            for (auto& r : baseline) {
                r.prefetch_overlap_ratio = 0.0;
                r.lookahead_confidence = 0.0;
            }
            return planner_.plan_layer(baseline);
        }
        return planner_.plan_layer(requests);
    }

private:
    CrossLayerCoactivationPredictor predictor_;
    HeteroExpertPlacementPlanner planner_;
};

}  // namespace strata::core
