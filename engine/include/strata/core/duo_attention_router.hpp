// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/duo_attention_router.hpp
//
// DuoAttention (ICLR 2025) Retrieval vs Streaming Head Router.
//
// Classifies each (layer, kv_head) into:
//   - Retrieval Head: full KV history retained for long-range recall.
//   - Streaming Head: constant-memory (sink_tokens + recent_window) ring buffer.
//
// Cuts long-context KV memory footprint and decode KV-read bandwidth by 40-65%
// on single-GPU RX 7800 XT (16 GiB) and dual-GPU (28 GiB) configurations.
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in namespace strata::core.
//   - Dynamic env toggle STRATA_DUO_ATTENTION (default OFF, NEVER static-cached).
//   - Full NaN / Inf / bounds / integer-overflow safety.
#pragma once

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr uint64_t kDuoRx7800XtVramBytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kDuoDualGpuVramBytes  = 28ULL * 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint32_t kDuoMaxTotalHeads     = 1U << 20;  // 1,048,576 heads safety cap

// Dynamic runtime environment toggle: reads STRATA_DUO_ATTENTION on every call
// (never static-const cached). Defaults to OFF (false).
inline bool duo_attention_enabled() noexcept {
    const char* raw = std::getenv("STRATA_DUO_ATTENTION");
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

enum class DuoHeadRole : uint8_t {
    Retrieval = 0,
    Streaming = 1,
};

enum class DuoClassificationMode : uint8_t {
    TopRatio  = 0,  // Keep top retrieval_head_ratio fraction globally as Retrieval
    Threshold = 1,  // Keep heads with gate_score >= retrieval_threshold as Retrieval
};

struct DuoAttentionConfig {
    uint32_t num_layers                    = 32U;
    uint32_t num_kv_heads                  = 8U;
    uint32_t sink_tokens                   = 128U;
    uint32_t recent_window                 = 1024U;
    DuoClassificationMode mode             = DuoClassificationMode::TopRatio;
    double retrieval_threshold             = 0.5;
    double retrieval_head_ratio            = 0.35;
    uint32_t min_retrieval_heads_per_layer = 1U;
    double ema_alpha                       = 0.1;
    bool default_retrieval_uncalibrated    = true;
};

struct DuoHeadState {
    double gate_score         = 1.0;  // Calibrated alpha_{l,h} in [0, 1]
    double ema_sink_mass      = 0.0;
    double ema_recent_mass    = 0.0;
    double ema_middle_mass    = 0.0;
    uint64_t observations     = 0U;
    bool calibrated           = false;
    DuoHeadRole role          = DuoHeadRole::Retrieval;
};

struct DuoSlotMapping {
    uint64_t physical_slot = 0U;
    DuoHeadRole role       = DuoHeadRole::Retrieval;
    bool is_sink           = false;
    bool evicted_previous  = false;
    bool valid             = false;
};

struct DuoKvMemoryRequest {
    uint64_t seq_len                    = 131072U;
    uint64_t bytes_per_token_per_head   = 512U;  // e.g., head_dim=128, FP16 K+V => 512 B
    uint64_t reserved_non_kv_bytes      = 0U;    // Model weights + workspace overhead
    uint64_t rx7800xt_vram_bytes        = kDuoRx7800XtVramBytes;
    uint64_t dual_gpu_vram_bytes        = kDuoDualGpuVramBytes;

    // Convenience factories (FP16 K+V, INT8 K+V, K8V4).
    static constexpr DuoKvMemoryRequest fp16(uint64_t seq_len_tokens,
                                             uint32_t head_dim,
                                             uint64_t reserved_bytes = 0U) noexcept {
        DuoKvMemoryRequest req{};
        req.seq_len                  = seq_len_tokens;
        req.bytes_per_token_per_head = static_cast<uint64_t>(head_dim) * 4ULL;
        req.reserved_non_kv_bytes    = reserved_bytes;
        return req;
    }

    static constexpr DuoKvMemoryRequest int8(uint64_t seq_len_tokens,
                                             uint32_t head_dim,
                                             uint64_t reserved_bytes = 0U) noexcept {
        DuoKvMemoryRequest req{};
        req.seq_len                  = seq_len_tokens;
        req.bytes_per_token_per_head = static_cast<uint64_t>(head_dim) * 2ULL;
        req.reserved_non_kv_bytes    = reserved_bytes;
        return req;
    }

    static constexpr DuoKvMemoryRequest k8v4(uint64_t seq_len_tokens,
                                             uint32_t head_dim,
                                             uint64_t reserved_bytes = 0U) noexcept {
        DuoKvMemoryRequest req{};
        req.seq_len = seq_len_tokens;
        // K=1 byte/dim, V=0.5 byte/dim => (3 * head_dim + 1) / 2 bytes/token/head.
        req.bytes_per_token_per_head = (static_cast<uint64_t>(head_dim) * 3ULL + 1ULL) / 2ULL;
        req.reserved_non_kv_bytes    = reserved_bytes;
        return req;
    }
};

struct DuoMemorySavings {
    uint64_t full_kv_bytes              = 0U;
    uint64_t duo_kv_bytes               = 0U;
    uint64_t saved_bytes                = 0U;
    double reduction_percent            = 0.0;
    double bandwidth_reduction_percent  = 0.0;
    uint32_t retrieval_head_count       = 0U;
    uint32_t streaming_head_count       = 0U;
    uint32_t total_head_count           = 0U;
    uint64_t max_context_rx7800xt_full  = 0U;
    uint64_t max_context_rx7800xt_duo   = 0U;
    uint64_t max_context_dual_gpu_full  = 0U;
    uint64_t max_context_dual_gpu_duo   = 0U;
    bool overflow_clamped               = false;
    bool valid                          = false;
};

namespace detail {

inline bool duo_mul_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a == 0U || b == 0U) {
        out = 0U;
        return true;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        out = std::numeric_limits<uint64_t>::max();
        return false;
    }
    out = a * b;
    return true;
}

inline bool duo_add_u64_checked(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        out = std::numeric_limits<uint64_t>::max();
        return false;
    }
    out = a + b;
    return true;
}

inline double duo_clamp_finite(double value, double lo, double hi, double fallback) noexcept {
    if (!std::isfinite(value)) {
        return fallback;
    }
    if (value < lo) {
        return lo;
    }
    if (value > hi) {
        return hi;
    }
    return value;
}

inline uint64_t duo_compute_max_context(uint64_t vram_bytes,
                                        uint64_t reserved_bytes,
                                        uint64_t bytes_per_token_per_head,
                                        uint32_t retrieval_heads,
                                        uint32_t streaming_heads,
                                        uint64_t streaming_cap_tokens) noexcept {
    if (bytes_per_token_per_head == 0U || reserved_bytes >= vram_bytes) {
        return 0U;
    }
    const uint64_t budget = vram_bytes - reserved_bytes;
    const uint64_t total_heads =
        static_cast<uint64_t>(retrieval_heads) + static_cast<uint64_t>(streaming_heads);
    if (total_heads == 0U) {
        return 0U;
    }

    uint64_t full_bytes_per_token = 0U;
    if (!duo_mul_u64_checked(total_heads, bytes_per_token_per_head, full_bytes_per_token) ||
        full_bytes_per_token == 0U) {
        return 0U;
    }

    // If streaming_heads == 0, every head is Retrieval (linear in seq_len).
    if (streaming_heads == 0U) {
        return budget / full_bytes_per_token;
    }

    // Check whether budget can even cover seq_len == streaming_cap_tokens for all heads.
    uint64_t threshold_bytes = 0U;
    const bool threshold_fits_u64 =
        duo_mul_u64_checked(full_bytes_per_token, streaming_cap_tokens, threshold_bytes);
    if (!threshold_fits_u64 || budget < threshold_bytes) {
        return budget / full_bytes_per_token;
    }

    // Past streaming_cap_tokens, streaming heads consume constant memory.
    uint64_t streaming_bytes_per_token = 0U;
    uint64_t streaming_fixed_bytes     = 0U;
    if (!duo_mul_u64_checked(static_cast<uint64_t>(streaming_heads),
                             bytes_per_token_per_head,
                             streaming_bytes_per_token) ||
        !duo_mul_u64_checked(streaming_bytes_per_token,
                             streaming_cap_tokens,
                             streaming_fixed_bytes) ||
        streaming_fixed_bytes > budget) {
        return budget / full_bytes_per_token;
    }

    if (retrieval_heads == 0U) {
        // Pure streaming: memory is bounded at streaming_fixed_bytes <= budget for any context.
        return std::numeric_limits<uint64_t>::max();
    }

    const uint64_t remaining_budget = budget - streaming_fixed_bytes;
    uint64_t retrieval_bytes_per_token = 0U;
    if (!duo_mul_u64_checked(static_cast<uint64_t>(retrieval_heads),
                             bytes_per_token_per_head,
                             retrieval_bytes_per_token) ||
        retrieval_bytes_per_token == 0U) {
        return 0U;
    }
    return remaining_budget / retrieval_bytes_per_token;
}

}  // namespace detail

class DuoAttentionRouter {
public:
    DuoAttentionRouter() = default;

    explicit DuoAttentionRouter(const DuoAttentionConfig& cfg) {
        configure(cfg);
    }

    bool configure(const DuoAttentionConfig& cfg) {
        if (cfg.num_layers == 0U || cfg.num_kv_heads == 0U) {
            reset_invalid_();
            return false;
        }
        const uint64_t total =
            static_cast<uint64_t>(cfg.num_layers) * static_cast<uint64_t>(cfg.num_kv_heads);
        if (total == 0U || total > kDuoMaxTotalHeads) {
            reset_invalid_();
            return false;
        }

        config_ = cfg;
        config_.retrieval_threshold =
            detail::duo_clamp_finite(cfg.retrieval_threshold, 0.0, 1.0, 0.5);
        config_.retrieval_head_ratio =
            detail::duo_clamp_finite(cfg.retrieval_head_ratio, 0.0, 1.0, 0.35);
        config_.ema_alpha = detail::duo_clamp_finite(cfg.ema_alpha, 1e-6, 1.0, 0.1);
        if (config_.min_retrieval_heads_per_layer > config_.num_kv_heads) {
            config_.min_retrieval_heads_per_layer = config_.num_kv_heads;
        }

        const double init_score = config_.default_retrieval_uncalibrated ? 1.0 : 0.0;
        const DuoHeadRole init_role =
            config_.default_retrieval_uncalibrated ? DuoHeadRole::Retrieval : DuoHeadRole::Streaming;

        heads_.assign(static_cast<size_t>(total), DuoHeadState{
            init_score, 0.0, 0.0, 0.0, 0U, false, init_role
        });
        valid_ = true;
        reclassify();
        return true;
    }

    bool valid() const noexcept { return valid_; }
    const DuoAttentionConfig& config() const noexcept { return config_; }
    uint32_t num_layers() const noexcept { return valid_ ? config_.num_layers : 0U; }
    uint32_t num_kv_heads() const noexcept { return valid_ ? config_.num_kv_heads : 0U; }
    uint32_t total_heads() const noexcept {
        return valid_ ? static_cast<uint32_t>(heads_.size()) : 0U;
    }

    uint64_t streaming_capacity_tokens() const noexcept {
        if (!valid_) {
            return 0U;
        }
        return static_cast<uint64_t>(config_.sink_tokens) +
               static_cast<uint64_t>(config_.recent_window);
    }

    // Set a single pre-calibrated retrieval gate score alpha_{l,h} in [0, 1].
    // Rejects NaN, Inf, and out-of-bounds indices without mutating state.
    bool set_gate_score(uint32_t layer, uint32_t head, double alpha) noexcept {
        if (!in_bounds_(layer, head) || !std::isfinite(alpha)) {
            return false;
        }
        DuoHeadState& st = heads_[index_(layer, head)];
        st.gate_score    = std::clamp(alpha, 0.0, 1.0);
        st.calibrated    = true;
        return true;
    }

    // Load a full flat table of calibrated gate scores (size == num_layers * num_kv_heads).
    // Validates ALL entries before mutating state (atomic on NaN/Inf/size error).
    bool load_gate_scores(const std::vector<double>& scores, bool auto_reclassify = true) {
        if (!valid_ || scores.size() != heads_.size()) {
            return false;
        }
        for (double v : scores) {
            if (!std::isfinite(v)) {
                return false;
            }
        }
        for (size_t i = 0; i < heads_.size(); ++i) {
            heads_[i].gate_score = std::clamp(scores[i], 0.0, 1.0);
            heads_[i].calibrated = true;
        }
        if (auto_reclassify) {
            reclassify();
        }
        return true;
    }

    // Online EMA attention-mass calibration for (layer, head).
    // Retrieval heads exhibit substantial middle_mass relative to total attention mass,
    // whereas Streaming heads concentrate mass on sink_mass and recent_mass.
    bool observe_head_attention(uint32_t layer,
                                uint32_t head,
                                double sink_mass,
                                double recent_mass,
                                double middle_mass) noexcept {
        if (!in_bounds_(layer, head)) {
            return false;
        }
        if (!std::isfinite(sink_mass) || !std::isfinite(recent_mass) ||
            !std::isfinite(middle_mass)) {
            return false;
        }
        if (sink_mass < 0.0 || recent_mass < 0.0 || middle_mass < 0.0) {
            return false;
        }
        const double total = sink_mass + recent_mass + middle_mass;
        if (!std::isfinite(total) || total <= 0.0) {
            return false;
        }

        const double norm_sink   = std::clamp(sink_mass / total, 0.0, 1.0);
        const double norm_recent = std::clamp(recent_mass / total, 0.0, 1.0);
        const double norm_middle = std::clamp(middle_mass / total, 0.0, 1.0);

        DuoHeadState& st = heads_[index_(layer, head)];
        if (st.observations == 0U) {
            st.ema_sink_mass   = norm_sink;
            st.ema_recent_mass = norm_recent;
            st.ema_middle_mass = norm_middle;
            st.gate_score      = norm_middle;
        } else {
            const double a   = config_.ema_alpha;
            const double oma = 1.0 - a;
            st.ema_sink_mass   = std::clamp(oma * st.ema_sink_mass + a * norm_sink, 0.0, 1.0);
            st.ema_recent_mass = std::clamp(oma * st.ema_recent_mass + a * norm_recent, 0.0, 1.0);
            st.ema_middle_mass = std::clamp(oma * st.ema_middle_mass + a * norm_middle, 0.0, 1.0);
            st.gate_score      = std::clamp(oma * st.gate_score + a * norm_middle, 0.0, 1.0);
        }
        if (st.observations < std::numeric_limits<uint64_t>::max()) {
            ++st.observations;
        }
        st.calibrated = true;
        return true;
    }

    // Reclassify all heads using the current config_.mode, then enforce per-layer floor.
    void reclassify() {
        if (!valid_ || heads_.empty()) {
            return;
        }

        if (config_.mode == DuoClassificationMode::Threshold) {
            for (DuoHeadState& st : heads_) {
                if (!st.calibrated && config_.default_retrieval_uncalibrated) {
                    st.role = DuoHeadRole::Retrieval;
                } else {
                    st.role = (st.gate_score >= config_.retrieval_threshold)
                                  ? DuoHeadRole::Retrieval
                                  : DuoHeadRole::Streaming;
                }
            }
        } else {
            // TopRatio: rank eligible heads globally by gate_score descending
            // (tie-break deterministically by flat index ascending).
            // When default_retrieval_uncalibrated is true, uncalibrated heads remain
            // Retrieval so they are never demoted prematurely and never crowd out
            // calibrated retrieval heads.
            const size_t total = heads_.size();
            std::vector<size_t> order;
            order.reserve(total);
            for (size_t i = 0; i < total; ++i) {
                if (!heads_[i].calibrated && config_.default_retrieval_uncalibrated) {
                    heads_[i].role = DuoHeadRole::Retrieval;
                } else {
                    order.push_back(i);
                }
            }

            const size_t eligible = order.size();
            size_t target_retrieval = 0U;
            if (config_.retrieval_head_ratio <= 0.0) {
                target_retrieval = 0U;
            } else if (config_.retrieval_head_ratio >= 1.0) {
                target_retrieval = eligible;
            } else {
                const double exact_keep =
                    std::ceil(static_cast<double>(eligible) * config_.retrieval_head_ratio);
                target_retrieval = std::min(eligible, static_cast<size_t>(exact_keep));
            }

            std::stable_sort(order.begin(), order.end(), [this](size_t lhs, size_t rhs) {
                const double sl = heads_[lhs].gate_score;
                const double sr = heads_[rhs].gate_score;
                if (sl != sr) {
                    return sl > sr;
                }
                return lhs < rhs;
            });

            for (size_t rank = 0; rank < eligible; ++rank) {
                heads_[order[rank]].role =
                    (rank < target_retrieval) ? DuoHeadRole::Retrieval : DuoHeadRole::Streaming;
            }
        }

        enforce_layer_safety_floor_();
        recount_roles_();
    }

    bool classify_by_threshold(double threshold) {
        if (!valid_ || !std::isfinite(threshold)) {
            return false;
        }
        config_.mode                = DuoClassificationMode::Threshold;
        config_.retrieval_threshold = std::clamp(threshold, 0.0, 1.0);
        reclassify();
        return true;
    }

    bool classify_by_ratio(double retrieval_ratio) {
        if (!valid_ || !std::isfinite(retrieval_ratio)) {
            return false;
        }
        config_.mode                 = DuoClassificationMode::TopRatio;
        config_.retrieval_head_ratio = std::clamp(retrieval_ratio, 0.0, 1.0);
        reclassify();
        return true;
    }

    DuoHeadRole head_role(uint32_t layer, uint32_t head) const noexcept {
        if (!in_bounds_(layer, head)) {
            return DuoHeadRole::Retrieval;
        }
        return heads_[index_(layer, head)].role;
    }

    bool is_retrieval_head(uint32_t layer, uint32_t head) const noexcept {
        return head_role(layer, head) == DuoHeadRole::Retrieval;
    }

    bool is_streaming_head(uint32_t layer, uint32_t head) const noexcept {
        return in_bounds_(layer, head) && heads_[index_(layer, head)].role == DuoHeadRole::Streaming;
    }

    double gate_score(uint32_t layer, uint32_t head) const noexcept {
        if (!in_bounds_(layer, head)) {
            return 0.0;
        }
        return heads_[index_(layer, head)].gate_score;
    }

    const DuoHeadState* head_state(uint32_t layer, uint32_t head) const noexcept {
        if (!in_bounds_(layer, head)) {
            return nullptr;
        }
        return &heads_[index_(layer, head)];
    }

    uint32_t retrieval_head_count() const noexcept { return valid_ ? retrieval_count_ : 0U; }
    uint32_t streaming_head_count() const noexcept { return valid_ ? streaming_count_ : 0U; }

    uint32_t layer_retrieval_count(uint32_t layer) const noexcept {
        if (!valid_ || layer >= config_.num_layers) {
            return 0U;
        }
        uint32_t count = 0U;
        const size_t base = static_cast<size_t>(layer) * static_cast<size_t>(config_.num_kv_heads);
        for (uint32_t h = 0U; h < config_.num_kv_heads; ++h) {
            if (heads_[base + h].role == DuoHeadRole::Retrieval) {
                ++count;
            }
        }
        return count;
    }

    // Maps logical sequence position `pos` to physical KV cache slot:
    //   - Retrieval head: physical_slot = pos
    //   - Streaming head:
    //       pos < sink_tokens  => physical_slot = pos  (sink region [0..sink-1])
    //       pos >= sink_tokens => physical_slot = sink_tokens + ((pos - sink_tokens) % recent_window)
    //                             (ring region [sink..sink+window-1])
    DuoSlotMapping map_kv_slot(uint32_t layer, uint32_t head, uint64_t pos) const noexcept {
        DuoSlotMapping out{};
        if (!in_bounds_(layer, head)) {
            return out;
        }
        const DuoHeadRole role = heads_[index_(layer, head)].role;
        out.role               = role;

        const uint64_t sink = static_cast<uint64_t>(config_.sink_tokens);
        const uint64_t win  = static_cast<uint64_t>(config_.recent_window);

        if (role == DuoHeadRole::Retrieval) {
            out.physical_slot    = pos;
            out.is_sink          = (pos < sink);
            out.evicted_previous = false;
            out.valid            = true;
            return out;
        }

        // Streaming head
        if (pos < sink) {
            out.physical_slot    = pos;
            out.is_sink          = true;
            out.evicted_previous = false;
            out.valid            = true;
            return out;
        }
        if (win == 0U) {
            out.valid = false;
            return out;
        }
        const uint64_t offset = pos - sink;
        out.physical_slot     = sink + (offset % win);
        out.is_sink           = false;
        out.evicted_previous  = (offset >= win);
        out.valid             = true;
        return out;
    }

    // Number of physical KV token slots required by (layer, head) for a sequence of length seq_len.
    uint64_t head_kv_tokens(uint32_t layer, uint32_t head, uint64_t seq_len) const noexcept {
        if (!in_bounds_(layer, head)) {
            return 0U;
        }
        if (heads_[index_(layer, head)].role == DuoHeadRole::Retrieval) {
            return seq_len;
        }
        return std::min(seq_len, streaming_capacity_tokens());
    }

    // Compute exact KV memory savings and max context fit on RX 7800 XT (16 GiB) & dual-GPU (28 GiB).
    DuoMemorySavings compute_memory_savings(const DuoKvMemoryRequest& req) const noexcept {
        DuoMemorySavings out{};
        if (!valid_ || req.bytes_per_token_per_head == 0U) {
            return out;
        }

        const uint32_t total_h = static_cast<uint32_t>(heads_.size());
        const uint64_t cap     = streaming_capacity_tokens();
        const uint64_t stream_tokens = std::min(req.seq_len, cap);

        out.retrieval_head_count = retrieval_count_;
        out.streaming_head_count = streaming_count_;
        out.total_head_count     = total_h;

        bool ok = true;
        uint64_t full_tokens_total = 0U;
        ok &= detail::duo_mul_u64_checked(static_cast<uint64_t>(total_h), req.seq_len, full_tokens_total);
        ok &= detail::duo_mul_u64_checked(full_tokens_total, req.bytes_per_token_per_head, out.full_kv_bytes);

        uint64_t retr_tokens_total = 0U;
        uint64_t strm_tokens_total = 0U;
        uint64_t duo_tokens_total  = 0U;
        ok &= detail::duo_mul_u64_checked(static_cast<uint64_t>(retrieval_count_), req.seq_len, retr_tokens_total);
        ok &= detail::duo_mul_u64_checked(static_cast<uint64_t>(streaming_count_), stream_tokens, strm_tokens_total);
        ok &= detail::duo_add_u64_checked(retr_tokens_total, strm_tokens_total, duo_tokens_total);
        ok &= detail::duo_mul_u64_checked(duo_tokens_total, req.bytes_per_token_per_head, out.duo_kv_bytes);

        out.overflow_clamped = !ok;
        out.saved_bytes =
            (out.full_kv_bytes >= out.duo_kv_bytes) ? (out.full_kv_bytes - out.duo_kv_bytes) : 0U;

        if (out.full_kv_bytes > 0U && !out.overflow_clamped) {
            const double pct =
                (static_cast<double>(out.saved_bytes) / static_cast<double>(out.full_kv_bytes)) * 100.0;
            out.reduction_percent           = detail::duo_clamp_finite(pct, 0.0, 100.0, 0.0);
            out.bandwidth_reduction_percent = out.reduction_percent;
        }

        out.max_context_rx7800xt_full = detail::duo_compute_max_context(
            req.rx7800xt_vram_bytes, req.reserved_non_kv_bytes,
            req.bytes_per_token_per_head, total_h, 0U, cap);
        out.max_context_rx7800xt_duo = detail::duo_compute_max_context(
            req.rx7800xt_vram_bytes, req.reserved_non_kv_bytes,
            req.bytes_per_token_per_head, retrieval_count_, streaming_count_, cap);
        out.max_context_dual_gpu_full = detail::duo_compute_max_context(
            req.dual_gpu_vram_bytes, req.reserved_non_kv_bytes,
            req.bytes_per_token_per_head, total_h, 0U, cap);
        out.max_context_dual_gpu_duo = detail::duo_compute_max_context(
            req.dual_gpu_vram_bytes, req.reserved_non_kv_bytes,
            req.bytes_per_token_per_head, retrieval_count_, streaming_count_, cap);

        out.valid = true;
        return out;
    }

private:
    bool in_bounds_(uint32_t layer, uint32_t head) const noexcept {
        return valid_ && layer < config_.num_layers && head < config_.num_kv_heads;
    }

    size_t index_(uint32_t layer, uint32_t head) const noexcept {
        return static_cast<size_t>(layer) * static_cast<size_t>(config_.num_kv_heads) +
               static_cast<size_t>(head);
    }

    void reset_invalid_() noexcept {
        valid_           = false;
        retrieval_count_ = 0U;
        streaming_count_ = 0U;
        heads_.clear();
    }

    void enforce_layer_safety_floor_() {
        const uint32_t floor_n =
            std::min(config_.min_retrieval_heads_per_layer, config_.num_kv_heads);
        if (floor_n == 0U) {
            return;
        }
        std::vector<uint32_t> streaming_candidates;
        streaming_candidates.reserve(config_.num_kv_heads);

        for (uint32_t l = 0U; l < config_.num_layers; ++l) {
            uint32_t retr = 0U;
            streaming_candidates.clear();
            const size_t base = static_cast<size_t>(l) * static_cast<size_t>(config_.num_kv_heads);
            for (uint32_t h = 0U; h < config_.num_kv_heads; ++h) {
                if (heads_[base + h].role == DuoHeadRole::Retrieval) {
                    ++retr;
                } else {
                    streaming_candidates.push_back(h);
                }
            }
            if (retr >= floor_n) {
                continue;
            }
            std::stable_sort(streaming_candidates.begin(),
                             streaming_candidates.end(),
                             [this, base](uint32_t a, uint32_t b) {
                                 const double sa = heads_[base + a].gate_score;
                                 const double sb = heads_[base + b].gate_score;
                                 if (sa != sb) {
                                     return sa > sb;
                                 }
                                 return a < b;
                             });
            const uint32_t needed = floor_n - retr;
            for (uint32_t i = 0U; i < needed && i < streaming_candidates.size(); ++i) {
                heads_[base + streaming_candidates[i]].role = DuoHeadRole::Retrieval;
            }
        }
    }

    void recount_roles_() noexcept {
        uint32_t retr = 0U;
        uint32_t strm = 0U;
        for (const DuoHeadState& st : heads_) {
            if (st.role == DuoHeadRole::Retrieval) {
                ++retr;
            } else {
                ++strm;
            }
        }
        retrieval_count_ = retr;
        streaming_count_ = strm;
    }

    DuoAttentionConfig config_{};
    std::vector<DuoHeadState> heads_{};
    uint32_t retrieval_count_ = 0U;
    uint32_t streaming_count_ = 0U;
    bool valid_               = false;
};

}  // namespace strata::core
