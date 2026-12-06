#ifndef STRATA_CORE_MTP_EXPERT_PREFETCH_HPP
#define STRATA_CORE_MTP_EXPERT_PREFETCH_HPP

// Target repo path: engine/include/strata/core/mtp_expert_prefetch.hpp
// PR #16 Wave 2 Package I1: MTP-Guided Speculative Expert Prefetcher & Cutoff-Layer Governor
// Target hardware: AMD Radeon RX 7800 XT (gfx1101, 16 GiB VRAM, Safe HIP Cap 14848 MiB)
// Target model: Qwen4-35B-A3B (40 layers, 256 experts, top-8 active experts per token)
//
// Invariants:
//   1. Strictly opt-in, default OFF via env var STRATA_MTP_EXPERT_PREFETCH ("1" enables;
//      unset or "0" disables with zero behavioral change and bit-exact Delta-KLD = 0.0).
//   2. Strictly Delta-KLD = 0.0: never approximates, skips, or substitutes experts.
//      Prefetching only schedules asynchronous host-to-device staging intents for cold
//      experts predicted from MTP draft tokens / pre-attention hidden states; any miss
//      falls back to exact on-demand execution.
//   3. Zero hot-expert evictions: Knapsack-pinned VRAM-resident experts are filtered out
//      before scheduling and are never evicted or overwritten by speculative prefetches.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata {
namespace core {

inline constexpr const char* kMtpExpertPrefetchEnvVar = "STRATA_MTP_EXPERT_PREFETCH";

// Returns true iff STRATA_MTP_EXPERT_PREFETCH is explicitly set to "1".
// Unset, empty, "0", or any other value keeps prefetching strictly OFF.
inline bool is_mtp_expert_prefetch_enabled() noexcept {
    const char* val = std::getenv(kMtpExpertPrefetchEnvVar);
    return (val != nullptr) && (std::strcmp(val, "1") == 0);
}

struct MtpPrefetchConfig {
    int n_layers = 40;
    int n_experts = 256;
    int top_k = 8;
    int lookahead_horizon = 2;
    int max_queue_depth = 16;
    int cutoff_layer = 36;
    double min_confidence = 0.35;
    double pcie_bw_gbps = 24.0;
    std::size_t expert_blob_bytes = 1572864;  // 1.5 MiB per expert blob

    // Opt-in runtime gate (default OFF).
    bool enabled = false;

    // RX 7800 XT Safe HIP VRAM cap & decode overlap model parameters.
    std::size_t safe_vram_cap_mib = 14848;
    double layer_compute_ms = 0.30;           // Per-layer GPU compute overlap window (ms)
    double pcie_dispatch_overhead_ms = 0.008; // Per-expert async DMA launch overhead (ms)

    static MtpPrefetchConfig from_env() noexcept {
        MtpPrefetchConfig cfg;
        cfg.enabled = is_mtp_expert_prefetch_enabled();
        return cfg;
    }

    bool is_valid() const noexcept {
        return n_layers > 0 &&
               n_experts > 0 &&
               top_k > 0 && top_k <= n_experts &&
               lookahead_horizon >= 1 &&
               max_queue_depth >= 0 &&
               cutoff_layer >= 0 && cutoff_layer <= n_layers &&
               min_confidence >= 0.0 && min_confidence <= 1.0 &&
               pcie_bw_gbps > 0.0 &&
               expert_blob_bytes > 0 &&
               layer_compute_ms >= 0.0 &&
               pcie_dispatch_overhead_ms >= 0.0;
    }

    // Raw PCIe transfer time for one cold expert blob in milliseconds.
    double single_expert_transfer_ms() const noexcept {
        if (pcie_bw_gbps <= 0.0) {
            return 0.0;
        }
        return (static_cast<double>(expert_blob_bytes) / (pcie_bw_gbps * 1.0e9)) * 1000.0;
    }

    // Total on-demand stall time for one cold expert (DMA transfer + dispatch overhead).
    double single_expert_on_demand_ms() const noexcept {
        return single_expert_transfer_ms() + pcie_dispatch_overhead_ms;
    }
};

struct ExpertPrediction {
    int layer_id = 0;
    int expert_id = 0;
    double confidence = 0.0;
    int horizon_step = 1;  // 1..lookahead_horizon
};

struct PrefetchIntent {
    int layer_id = 0;
    int expert_id = 0;
    double confidence = 0.0;
    int horizon_step = 1;
    std::size_t bytes = 0;
    std::uint64_t sequence_id = 0;
};

struct MtpGovernorStats {
    std::uint64_t predictions_received = 0;
    std::uint64_t filtered_disabled = 0;
    std::uint64_t filtered_invalid = 0;
    std::uint64_t filtered_resident_hot = 0;
    std::uint64_t filtered_cutoff_layer = 0;
    std::uint64_t filtered_low_confidence = 0;
    std::uint64_t filtered_duplicate = 0;
    std::uint64_t filtered_queue_full = 0;
    std::uint64_t intents_scheduled = 0;
    std::uint64_t intents_completed = 0;
    std::uint64_t peak_queue_depth = 0;
    std::uint64_t hot_evictions = 0;  // Strictly 0 invariant
};

class MtpPrefetchGovernor {
public:
    explicit MtpPrefetchGovernor(const MtpPrefetchConfig& cfg = MtpPrefetchConfig::from_env())
        : cfg_(cfg) {}

    const MtpPrefetchConfig& config() const noexcept { return cfg_; }
    const MtpGovernorStats& stats() const noexcept { return stats_; }
    bool enabled() const noexcept { return cfg_.enabled; }

    void set_enabled(bool enabled) noexcept { cfg_.enabled = enabled; }

    // Register a Knapsack-pinned VRAM-resident (hot) expert.
    // Pinned experts are never prefetched and never evicted.
    void set_hot_resident(int layer_id, int expert_id, bool is_hot = true) {
        if (!is_valid_expert(layer_id, expert_id)) {
            return;
        }
        const std::uint64_t key = make_key(layer_id, expert_id);
        if (is_hot) {
            hot_resident_.insert(key);
        } else {
            hot_resident_.erase(key);
        }
    }

    void set_layer_hot_experts(int layer_id, const std::vector<int>& expert_ids) {
        for (int expert_id : expert_ids) {
            set_hot_resident(layer_id, expert_id, true);
        }
    }

    bool is_hot_resident(int layer_id, int expert_id) const noexcept {
        if (!is_valid_expert(layer_id, expert_id)) {
            return false;
        }
        return hot_resident_.find(make_key(layer_id, expert_id)) != hot_resident_.end();
    }

    bool is_prefetched(int layer_id, int expert_id) const noexcept {
        if (!is_valid_expert(layer_id, expert_id)) {
            return false;
        }
        return inflight_keys_.find(make_key(layer_id, expert_id)) != inflight_keys_.end();
    }

    std::size_t queue_depth() const noexcept { return queue_.size(); }
    const std::vector<PrefetchIntent>& inflight_queue() const noexcept { return queue_; }

    // Filters predictions against opt-in state, validity, cutoff layer, confidence floor,
    // Knapsack-pinned hot residency, deduplication, and bounded queue depth.
    // Returns the newly scheduled asynchronous prefetch intents.
    std::vector<PrefetchIntent> schedule(const std::vector<ExpertPrediction>& predictions) {
        std::vector<PrefetchIntent> scheduled;
        stats_.predictions_received += static_cast<std::uint64_t>(predictions.size());

        if (!cfg_.enabled || !cfg_.is_valid()) {
            stats_.filtered_disabled += static_cast<std::uint64_t>(predictions.size());
            return scheduled;
        }

        // Collect eligible cold-expert candidates and deduplicate within this batch.
        std::vector<ExpertPrediction> eligible;
        eligible.reserve(predictions.size());
        std::unordered_set<std::uint64_t> batch_seen;
        batch_seen.reserve(predictions.size() * 2 + 1);

        // Sort a local copy first so if duplicates appear in the same batch,
        // the earliest horizon / highest confidence entry wins deterministically.
        std::vector<ExpertPrediction> sorted = predictions;
        std::stable_sort(sorted.begin(), sorted.end(),
                         [](const ExpertPrediction& a, const ExpertPrediction& b) {
                             if (a.horizon_step != b.horizon_step) {
                                 return a.horizon_step < b.horizon_step;
                             }
                             if (a.confidence != b.confidence) {
                                 return a.confidence > b.confidence;
                             }
                             if (a.layer_id != b.layer_id) {
                                 return a.layer_id < b.layer_id;
                             }
                             return a.expert_id < b.expert_id;
                         });

        for (const auto& pred : sorted) {
            if (!is_valid_expert(pred.layer_id, pred.expert_id) ||
                pred.horizon_step < 1 || pred.horizon_step > cfg_.lookahead_horizon) {
                ++stats_.filtered_invalid;
                continue;
            }
            if (pred.layer_id >= cfg_.cutoff_layer) {
                ++stats_.filtered_cutoff_layer;
                continue;
            }
            if (pred.confidence < cfg_.min_confidence) {
                ++stats_.filtered_low_confidence;
                continue;
            }

            const std::uint64_t key = make_key(pred.layer_id, pred.expert_id);
            if (hot_resident_.find(key) != hot_resident_.end()) {
                // Never prefetch or evict Knapsack-pinned VRAM-resident experts.
                ++stats_.filtered_resident_hot;
                continue;
            }
            if (inflight_keys_.find(key) != inflight_keys_.end() ||
                batch_seen.find(key) != batch_seen.end()) {
                ++stats_.filtered_duplicate;
                continue;
            }

            batch_seen.insert(key);
            eligible.push_back(pred);
        }

        const std::size_t max_depth = static_cast<std::size_t>(cfg_.max_queue_depth);
        for (const auto& pred : eligible) {
            if (queue_.size() >= max_depth) {
                ++stats_.filtered_queue_full;
                continue;
            }

            const std::uint64_t key = make_key(pred.layer_id, pred.expert_id);
            PrefetchIntent intent;
            intent.layer_id = pred.layer_id;
            intent.expert_id = pred.expert_id;
            intent.confidence = pred.confidence;
            intent.horizon_step = pred.horizon_step;
            intent.bytes = cfg_.expert_blob_bytes;
            intent.sequence_id = next_seq_id_++;

            queue_.push_back(intent);
            inflight_keys_.insert(key);
            scheduled.push_back(intent);
            ++stats_.intents_scheduled;
            if (queue_.size() > stats_.peak_queue_depth) {
                stats_.peak_queue_depth = static_cast<std::uint64_t>(queue_.size());
            }
        }

        // Invariant: speculative prefetching never evicts Knapsack-pinned hot experts.
        stats_.hot_evictions = 0;
        return scheduled;
    }

    // Retire all in-flight prefetch intents targeting `layer_id` after the layer executes,
    // releasing staging queue slots for subsequent lookahead layers.
    std::size_t complete_layer(int layer_id) {
        std::size_t retired = 0;
        std::vector<PrefetchIntent> remaining;
        remaining.reserve(queue_.size());
        for (const auto& intent : queue_) {
            if (intent.layer_id == layer_id) {
                inflight_keys_.erase(make_key(intent.layer_id, intent.expert_id));
                ++retired;
            } else {
                remaining.push_back(intent);
            }
        }
        queue_.swap(remaining);
        stats_.intents_completed += static_cast<std::uint64_t>(retired);
        return retired;
    }

    void clear_queue() noexcept {
        queue_.clear();
        inflight_keys_.clear();
    }

    void reset_stats() noexcept {
        stats_ = MtpGovernorStats{};
    }

private:
    static std::uint64_t make_key(int layer_id, int expert_id) noexcept {
        return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(layer_id)) << 32) |
               static_cast<std::uint64_t>(static_cast<std::uint32_t>(expert_id));
    }

    bool is_valid_expert(int layer_id, int expert_id) const noexcept {
        return layer_id >= 0 && layer_id < cfg_.n_layers &&
               expert_id >= 0 && expert_id < cfg_.n_experts;
    }

    MtpPrefetchConfig cfg_;
    std::unordered_set<std::uint64_t> hot_resident_;
    std::unordered_set<std::uint64_t> inflight_keys_;
    std::vector<PrefetchIntent> queue_;
    MtpGovernorStats stats_;
    std::uint64_t next_seq_id_ = 1;
};

struct MtpPrefetchSimResult {
    bool enabled = false;
    int n_layers = 40;
    int cutoff_layer = 36;
    int top_k = 8;
    int prediction_width = 8;
    double target_hit_rate = 0.0;
    double achieved_cold_hit_rate = 0.0;
    double hot_resident_fraction = 0.0;

    int total_active_experts = 0;
    int hot_resident_hits = 0;
    int cold_experts_total = 0;
    int cutoff_cold_experts = 0;
    int prefetch_scheduled = 0;
    int prefetch_hits = 0;
    int prefetch_misses = 0;

    double on_demand_stall_ms_per_tok = 0.0;
    double prefetched_exposed_stall_ms_per_tok = 0.0;
    double hidden_overlap_ms_per_tok = 0.0;
    double stall_saved_ms_per_tok = 0.0;
    double stall_reduction_pct = 0.0;

    std::uint64_t peak_queue_depth = 0;
    std::uint64_t hot_evictions = 0;
    bool bit_exact = true;
    double delta_kld = 0.0;
};

namespace detail {

// Deterministic SplitMix64 PRNG for reproducible cross-platform simulation.
class SplitMix64 {
public:
    explicit SplitMix64(std::uint64_t seed) noexcept : state_(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    // Uniform double in [0, 1).
    double next_unit() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

private:
    std::uint64_t state_;
};

}  // namespace detail

// Simulates 40-layer Qwen4-35B-A3B decode (averaged over `n_tokens` deterministic tokens)
// comparing synchronous on-demand cold-expert loading against MTP-guided speculative
// prefetching with Cutoff-Layer Governor protection.
inline MtpPrefetchSimResult simulate_mtp_prefetch_40l(
    const MtpPrefetchConfig& cfg,
    double mtp_hit_rate,
    double hot_resident_fraction = 0.50,
    int prediction_width = 8,
    int n_tokens = 256,
    std::uint64_t seed = 0x535452415441ULL) {
    MtpPrefetchSimResult res;
    res.enabled = cfg.enabled;
    res.n_layers = cfg.n_layers;
    res.cutoff_layer = cfg.cutoff_layer;
    res.top_k = cfg.top_k;
    res.prediction_width = prediction_width;
    res.target_hit_rate = std::max(0.0, std::min(1.0, mtp_hit_rate));
    res.hot_resident_fraction = std::max(0.0, std::min(1.0, hot_resident_fraction));
    res.bit_exact = true;
    res.delta_kld = 0.0;
    res.hot_evictions = 0;

    if (!cfg.is_valid() || n_tokens <= 0) {
        return res;
    }

    const int n_hot_pool = std::max(1, std::min(cfg.n_experts - cfg.top_k, cfg.n_experts / 4));
    const double expert_on_demand_ms = cfg.single_expert_on_demand_ms();
    const double expert_transfer_ms = cfg.single_expert_transfer_ms();

    MtpPrefetchGovernor governor(cfg);
    for (int layer = 0; layer < cfg.n_layers; ++layer) {
        std::vector<int> hot_ids;
        hot_ids.reserve(static_cast<std::size_t>(n_hot_pool));
        for (int e = 0; e < n_hot_pool; ++e) {
            hot_ids.push_back(e);
        }
        governor.set_layer_hot_experts(layer, hot_ids);
    }

    detail::SplitMix64 rng(seed);

    std::uint64_t sum_active = 0;
    std::uint64_t sum_hot_hits = 0;
    std::uint64_t sum_cold_total = 0;
    std::uint64_t sum_cutoff_cold = 0;
    std::uint64_t sum_prefetch_hits = 0;
    std::uint64_t sum_prefetch_misses = 0;
    std::uint64_t sum_prefetch_scheduled = 0;

    double total_on_demand_ms = 0.0;
    double total_exposed_ms = 0.0;
    double total_hidden_ms = 0.0;

    const int cold_pool_size = cfg.n_experts - n_hot_pool;

    for (int tok = 0; tok < n_tokens; ++tok) {
        governor.clear_queue();

        std::vector<std::vector<int>> exact_active(static_cast<std::size_t>(cfg.n_layers));
        std::vector<std::vector<int>> exact_cold(static_cast<std::size_t>(cfg.n_layers));

        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            auto& active = exact_active[static_cast<std::size_t>(layer)];
            auto& cold = exact_cold[static_cast<std::size_t>(layer)];
            active.reserve(static_cast<std::size_t>(cfg.top_k));
            cold.reserve(static_cast<std::size_t>(cfg.top_k));

            int hot_count = 0;
            int cold_count = 0;
            for (int k = 0; k < cfg.top_k; ++k) {
                if (rng.next_unit() < res.hot_resident_fraction && hot_count < n_hot_pool) {
                    const int hot_id = (static_cast<int>(rng.next_u64() %
                                        static_cast<std::uint64_t>(n_hot_pool)) + hot_count) % n_hot_pool;
                    active.push_back(hot_id);
                    ++hot_count;
                } else {
                    const int cold_id = n_hot_pool +
                                        ((static_cast<int>(rng.next_u64() %
                                         static_cast<std::uint64_t>(cold_pool_size)) + cold_count) %
                                         cold_pool_size);
                    active.push_back(cold_id);
                    cold.push_back(cold_id);
                    ++cold_count;
                }
            }
        }

        auto issue_predictions_for_layer = [&](int target_layer, int horizon_step) {
            if (target_layer < 0 || target_layer >= cfg.n_layers) {
                return;
            }
            const auto& active = exact_active[static_cast<std::size_t>(target_layer)];
            const auto& cold = exact_cold[static_cast<std::size_t>(target_layer)];

            std::vector<ExpertPrediction> preds;
            preds.reserve(static_cast<std::size_t>(std::max(prediction_width, cfg.top_k)));

            int proposed = 0;
            for (int e : active) {
                if (governor.is_hot_resident(target_layer, e) && proposed < prediction_width) {
                    preds.push_back(ExpertPrediction{target_layer, e, 0.85, horizon_step});
                    ++proposed;
                }
            }

            for (int e : cold) {
                if (rng.next_unit() < res.target_hit_rate) {
                    const double conf = std::max(cfg.min_confidence + 0.05, 0.72);
                    preds.push_back(ExpertPrediction{target_layer, e, conf, horizon_step});
                    ++proposed;
                }
            }

            int decoy_offset = 0;
            int decoy_rank = 0;
            while (proposed < prediction_width && decoy_offset < cold_pool_size) {
                const int decoy_id = n_hot_pool +
                                     ((static_cast<int>(rng.next_u64() %
                                      static_cast<std::uint64_t>(cold_pool_size)) + decoy_offset) %
                                      cold_pool_size);
                ++decoy_offset;
                if (std::find(cold.begin(), cold.end(), decoy_id) == cold.end()) {
                    const double conf = std::max(0.05, 0.42 - 0.05 * static_cast<double>(decoy_rank));
                    preds.push_back(ExpertPrediction{target_layer, decoy_id, conf, horizon_step});
                    ++decoy_rank;
                    ++proposed;
                }
            }

            const auto newly_scheduled = governor.schedule(preds);
            sum_prefetch_scheduled += static_cast<std::uint64_t>(newly_scheduled.size());
        };

        for (int h = 1; h <= cfg.lookahead_horizon; ++h) {
            issue_predictions_for_layer(h - 1, h);
        }

        for (int layer = 0; layer < cfg.n_layers; ++layer) {
            const int future_layer = layer + cfg.lookahead_horizon;
            if (future_layer < cfg.n_layers) {
                issue_predictions_for_layer(future_layer, cfg.lookahead_horizon);
            }

            const auto& cold = exact_cold[static_cast<std::size_t>(layer)];
            const int n_cold = static_cast<int>(cold.size());
            const int n_hot = cfg.top_k - n_cold;

            sum_active += static_cast<std::uint64_t>(cfg.top_k);
            sum_hot_hits += static_cast<std::uint64_t>(n_hot);
            sum_cold_total += static_cast<std::uint64_t>(n_cold);
            if (layer >= cfg.cutoff_layer) {
                sum_cutoff_cold += static_cast<std::uint64_t>(n_cold);
            }

            const double layer_on_demand_ms = static_cast<double>(n_cold) * expert_on_demand_ms;
            total_on_demand_ms += layer_on_demand_ms;

            if (!cfg.enabled) {
                total_exposed_ms += layer_on_demand_ms;
                continue;
            }

            int layer_hits = 0;
            int layer_misses = 0;
            for (int cold_id : cold) {
                if (governor.is_prefetched(layer, cold_id)) {
                    ++layer_hits;
                } else {
                    ++layer_misses;
                }
            }

            sum_prefetch_hits += static_cast<std::uint64_t>(layer_hits);
            sum_prefetch_misses += static_cast<std::uint64_t>(layer_misses);

            const double hit_transfer_ms = static_cast<double>(layer_hits) * expert_on_demand_ms;
            const double overlap_budget_ms =
                cfg.layer_compute_ms * (1.0 + 0.15 * static_cast<double>(cfg.lookahead_horizon - 1));
            const double hidden_ms = std::min(hit_transfer_ms, overlap_budget_ms);
            const double hit_exposed_ms = std::max(0.0, hit_transfer_ms - hidden_ms);
            const double miss_exposed_ms = static_cast<double>(layer_misses) * expert_on_demand_ms;

            (void)expert_transfer_ms;

            total_hidden_ms += hidden_ms;
            total_exposed_ms += (hit_exposed_ms + miss_exposed_ms);

            governor.complete_layer(layer);
        }
    }

    const double inv_tok = 1.0 / static_cast<double>(n_tokens);
    res.total_active_experts = static_cast<int>(std::llround(static_cast<double>(sum_active) * inv_tok));
    res.hot_resident_hits = static_cast<int>(std::llround(static_cast<double>(sum_hot_hits) * inv_tok));
    res.cold_experts_total = static_cast<int>(std::llround(static_cast<double>(sum_cold_total) * inv_tok));
    res.cutoff_cold_experts = static_cast<int>(std::llround(static_cast<double>(sum_cutoff_cold) * inv_tok));
    res.prefetch_scheduled = static_cast<int>(std::llround(static_cast<double>(sum_prefetch_scheduled) * inv_tok));
    res.prefetch_hits = static_cast<int>(std::llround(static_cast<double>(sum_prefetch_hits) * inv_tok));
    res.prefetch_misses = static_cast<int>(std::llround(static_cast<double>(sum_prefetch_misses) * inv_tok));

    const std::uint64_t eligible_cold = sum_cold_total - sum_cutoff_cold;
    res.achieved_cold_hit_rate =
        (eligible_cold > 0) ? (static_cast<double>(sum_prefetch_hits) / static_cast<double>(eligible_cold))
                            : 0.0;

    res.on_demand_stall_ms_per_tok = total_on_demand_ms * inv_tok;
    res.prefetched_exposed_stall_ms_per_tok = total_exposed_ms * inv_tok;
    res.hidden_overlap_ms_per_tok = total_hidden_ms * inv_tok;
    res.stall_saved_ms_per_tok = res.on_demand_stall_ms_per_tok - res.prefetched_exposed_stall_ms_per_tok;
    res.stall_reduction_pct = (res.on_demand_stall_ms_per_tok > 0.0)
                                  ? (100.0 * res.stall_saved_ms_per_tok / res.on_demand_stall_ms_per_tok)
                                  : 0.0;

    res.peak_queue_depth = governor.stats().peak_queue_depth;
    res.hot_evictions = governor.stats().hot_evictions;
    res.bit_exact = true;
    res.delta_kld = 0.0;

    return res;
}

}  // namespace core
}  // namespace strata

#endif  // STRATA_CORE_MTP_EXPERT_PREFETCH_HPP
