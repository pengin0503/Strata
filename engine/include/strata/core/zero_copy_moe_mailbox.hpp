#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace strata::core {

/// Opt-in environment variable gating the persistent coherent zero-copy MoE mailbox.
/// Default OFF: only exact value "1" enables; unset or "0" keeps the feature disabled (Delta-KLD = 0.0).
inline constexpr const char* kZeroCopyMoeMailboxEnvVar = "STRATA_ZERO_COPY_MOE_MAILBOX";

/// Hardware and model constants for Qwen4-35B-A3B on RX 7800 XT (gfx1101) + Ryzen 7 9700X (Windows 11 WDDM/HIP).
inline constexpr std::size_t kMailboxCacheLineBytes = 64;
inline constexpr std::size_t kQwen4HiddenDim = 2048;
inline constexpr std::size_t kQwen4TopK = 8;
inline constexpr uint32_t kQwen4NumLayers = 40;

/// Strictly opt-in environment gate. Returns true if and only if STRATA_ZERO_COPY_MOE_MAILBOX == "1".
inline bool is_zero_copy_moe_mailbox_enabled() noexcept {
    const char* env_val = std::getenv(kZeroCopyMoeMailboxEnvVar);
    return (env_val != nullptr) && (env_val[0] == '1') && (env_val[1] == '\0');
}

/// Low-power CPU spin pause helper for persistent SPSC doorbell polling.
inline void mailbox_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

/// Recommended HIP host-memory allocation flags on Windows 11 WDDM / ROCm HIP
/// for persistent coherent zero-copy mapped mailbox slots (hipHostMallocCoherent | hipHostMallocMapped).
struct HipCoherentMailboxSpec {
    static constexpr bool kRequiresCoherentHostMemory = true;
    static constexpr bool kRequiresMappedDevicePointer = true;
    static constexpr std::size_t kAlignmentBytes = kMailboxCacheLineBytes;
    static constexpr std::size_t kHiddenDim = kQwen4HiddenDim;
    static constexpr std::size_t kMaxColdExperts = kQwen4TopK;
};

/// Cacheline-aligned persistent coherent zero-copy SPSC mailbox slot for GPU <-> CPU MoE cold-expert offload.
struct alignas(kMailboxCacheLineBytes) ZeroCopyMoeMailboxSlot {
    alignas(kMailboxCacheLineBytes) std::atomic<uint64_t> gpu_req_seq{0};
    alignas(kMailboxCacheLineBytes) std::atomic<uint64_t> cpu_done_seq{0};

    alignas(kMailboxCacheLineBytes) uint32_t layer_id = 0;
    uint32_t n_cold_experts = 0;
    int32_t cold_expert_ids[kQwen4TopK]{};
    float cold_expert_weights[kQwen4TopK]{};

    alignas(kMailboxCacheLineBytes) float hidden_in[kQwen4HiddenDim]{};
    alignas(kMailboxCacheLineBytes) float cold_out[kQwen4HiddenDim]{};

    void reset() noexcept {
        gpu_req_seq.store(0, std::memory_order_relaxed);
        cpu_done_seq.store(0, std::memory_order_relaxed);
        layer_id = 0;
        n_cold_experts = 0;
        std::memset(cold_expert_ids, 0, sizeof(cold_expert_ids));
        std::memset(cold_expert_weights, 0, sizeof(cold_expert_weights));
        std::memset(hidden_in, 0, sizeof(hidden_in));
        std::memset(cold_out, 0, sizeof(cold_out));
    }

    uint64_t publish_request(
        uint32_t layer,
        uint32_t n_cold,
        const int32_t* expert_ids,
        const float* expert_weights,
        const float* hidden,
        std::size_t hidden_dim = kQwen4HiddenDim) noexcept {
        const uint32_t clamped_cold =
            (n_cold > static_cast<uint32_t>(kQwen4TopK)) ? static_cast<uint32_t>(kQwen4TopK) : n_cold;
        const std::size_t clamped_dim =
            (hidden_dim > kQwen4HiddenDim) ? kQwen4HiddenDim : hidden_dim;

        layer_id = layer;
        n_cold_experts = clamped_cold;

        for (uint32_t i = 0; i < clamped_cold; ++i) {
            cold_expert_ids[i] = (expert_ids != nullptr) ? expert_ids[i] : 0;
            cold_expert_weights[i] = (expert_weights != nullptr) ? expert_weights[i] : 0.0f;
        }
        for (uint32_t i = clamped_cold; i < static_cast<uint32_t>(kQwen4TopK); ++i) {
            cold_expert_ids[i] = -1;
            cold_expert_weights[i] = 0.0f;
        }

        if (hidden != nullptr && clamped_dim > 0) {
            std::memcpy(hidden_in, hidden, clamped_dim * sizeof(float));
        }
        if (clamped_dim < kQwen4HiddenDim) {
            std::memset(hidden_in + clamped_dim, 0, (kQwen4HiddenDim - clamped_dim) * sizeof(float));
        }

        const uint64_t next_seq = gpu_req_seq.load(std::memory_order_relaxed) + 1ULL;
        gpu_req_seq.store(next_seq, std::memory_order_release);
        return next_seq;
    }

    bool poll_completion(uint64_t expected_seq) const noexcept {
        return cpu_done_seq.load(std::memory_order_acquire) >= expected_seq;
    }

    void wait_completion(uint64_t expected_seq, uint32_t spin_before_yield = 256) const noexcept {
        uint32_t spins = 0;
        while (cpu_done_seq.load(std::memory_order_acquire) < expected_seq) {
            if (spins < spin_before_yield) {
                mailbox_cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

    bool try_acquire_request(uint64_t last_seen_seq, uint64_t& out_seq) const noexcept {
        const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
        if (seq > last_seen_seq) {
            out_seq = seq;
            return true;
        }
        return false;
    }

    uint64_t wait_request(uint64_t last_seen_seq, uint32_t spin_before_yield = 256) const noexcept {
        uint32_t spins = 0;
        for (;;) {
            const uint64_t seq = gpu_req_seq.load(std::memory_order_acquire);
            if (seq > last_seen_seq) {
                return seq;
            }
            if (spins < spin_before_yield) {
                mailbox_cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

    void publish_completion(uint64_t completed_seq) noexcept {
        cpu_done_seq.store(completed_seq, std::memory_order_release);
    }
};

static_assert(alignof(ZeroCopyMoeMailboxSlot) == kMailboxCacheLineBytes,
              "ZeroCopyMoeMailboxSlot must be 64-byte cacheline aligned");
static_assert(sizeof(ZeroCopyMoeMailboxSlot) % kMailboxCacheLineBytes == 0,
              "ZeroCopyMoeMailboxSlot size must be a multiple of 64 bytes");

inline void merge_shared_and_routed_deterministic(
    const float* shared_out,
    const float* const* gpu_hot_expert_outs,
    const float* gpu_hot_weights,
    std::size_t n_hot_experts,
    const float* cpu_cold_out,
    float* merged_out,
    std::size_t n_embd = kQwen4HiddenDim) noexcept {
    if (merged_out == nullptr || n_embd == 0) {
        return;
    }

    for (std::size_t d = 0; d < n_embd; ++d) {
        float acc = (shared_out != nullptr) ? shared_out[d] : 0.0f;

        if (gpu_hot_expert_outs != nullptr) {
            for (std::size_t h = 0; h < n_hot_experts; ++h) {
                const float* hot_vec = gpu_hot_expert_outs[h];
                if (hot_vec != nullptr) {
                    const float w = (gpu_hot_weights != nullptr) ? gpu_hot_weights[h] : 1.0f;
                    const float scaled = hot_vec[d] * w;
                    acc = acc + scaled;
                }
            }
        }

        if (cpu_cold_out != nullptr) {
            acc = acc + cpu_cold_out[d];
        }

        merged_out[d] = acc;
    }
}

inline void merge_shared_and_routed_deterministic(
    const float* shared_out,
    const float* gpu_hot_sum,
    const float* cpu_cold_out,
    float* merged_out,
    std::size_t n_embd = kQwen4HiddenDim) noexcept {
    if (merged_out == nullptr || n_embd == 0) {
        return;
    }

    for (std::size_t d = 0; d < n_embd; ++d) {
        float acc = (shared_out != nullptr) ? shared_out[d] : 0.0f;
        if (gpu_hot_sum != nullptr) {
            acc = acc + gpu_hot_sum[d];
        }
        if (cpu_cold_out != nullptr) {
            acc = acc + cpu_cold_out[d];
        }
        merged_out[d] = acc;
    }
}

struct OverlapLatencyConfig {
    uint32_t num_layers = kQwen4NumLayers;
    double wddm_sync_overhead_us = 35.0;
    double mailbox_doorbell_overhead_us = 1.5;
    double gpu_shared_expert_us = 45.0;
    double gpu_hot_experts_us = 65.0;
    double cpu_cold_experts_us = 55.0;
    double deterministic_merge_us = 2.0;
};

struct OverlapLatencyEstimate {
    uint32_t num_layers = 0;
    double wddm_per_layer_us = 0.0;
    double mailbox_overlap_per_layer_us = 0.0;
    double wddm_total_ms = 0.0;
    double mailbox_overlap_total_ms = 0.0;
    double wddm_sync_only_saved_ms = 0.0;
    double overlap_hidden_cpu_us_per_layer = 0.0;
    double residual_cpu_wait_us_per_layer = 0.0;
    double saved_per_layer_us = 0.0;
    double saved_total_ms = 0.0;
    double speedup_ratio = 1.0;
};

inline OverlapLatencyEstimate estimate_dual_stream_overlap_latency(
    const OverlapLatencyConfig& cfg = OverlapLatencyConfig{}) noexcept {
    OverlapLatencyEstimate out{};
    out.num_layers = cfg.num_layers;

    const double gpu_compute_us = cfg.gpu_shared_expert_us + cfg.gpu_hot_experts_us;
    const double cpu_mailbox_path_us = cfg.cpu_cold_experts_us + (2.0 * cfg.mailbox_doorbell_overhead_us);

    out.wddm_per_layer_us = gpu_compute_us + cfg.wddm_sync_overhead_us + cfg.cpu_cold_experts_us + cfg.deterministic_merge_us;

    const double overlapped_compute_us = std::max(gpu_compute_us, cpu_mailbox_path_us);
    out.mailbox_overlap_per_layer_us = overlapped_compute_us + cfg.deterministic_merge_us;

    out.overlap_hidden_cpu_us_per_layer = std::min(gpu_compute_us, cfg.cpu_cold_experts_us);
    out.residual_cpu_wait_us_per_layer = std::max(0.0, cpu_mailbox_path_us - gpu_compute_us);

    out.saved_per_layer_us = out.wddm_per_layer_us - out.mailbox_overlap_per_layer_us;
    out.wddm_total_ms = (out.wddm_per_layer_us * static_cast<double>(cfg.num_layers)) / 1000.0;
    out.mailbox_overlap_total_ms = (out.mailbox_overlap_per_layer_us * static_cast<double>(cfg.num_layers)) / 1000.0;
    out.wddm_sync_only_saved_ms =
        ((cfg.wddm_sync_overhead_us - 2.0 * cfg.mailbox_doorbell_overhead_us) * static_cast<double>(cfg.num_layers)) / 1000.0;
    out.saved_total_ms = out.wddm_total_ms - out.mailbox_overlap_total_ms;
    out.speedup_ratio = (out.mailbox_overlap_per_layer_us > 0.0)
                            ? (out.wddm_per_layer_us / out.mailbox_overlap_per_layer_us)
                            : 1.0;

    return out;
}

}  // namespace strata::core
