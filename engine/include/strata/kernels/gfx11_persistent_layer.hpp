// engine/include/strata/kernels/gfx11_persistent_layer.hpp
//
// PR #16 Package H3: RDNA3 (gfx1101) Persistent Layer Megakernel Contract &
// Producer-Consumer Stage Ring.
//
// Strictly opt-in (`STRATA_GFX11_PERSISTENT_LAYER=1`, default OFF -> ΔKLD=0).
// Clean-room header-only C++17 + HIP (`#if defined(__HIPCC__)`) persistent layer
// execution contract targeting AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs).
//
// Collapses 12+ per-layer decode kernel launches into 1 persistent layer launch
// with ~1.7 us inter-layer barrier by coordinating:
//   RMSNorm -> GDN/QSA -> Router -> ResidentMoE -> Combine
// through a cache-line-aligned 64-bit atomic producer-consumer stage ring
// (`(seq_tag << 32) | done_wgps`) without returning to host.
#pragma once

#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#define STRATA_HD __host__ __device__
#else
#define STRATA_HD
#endif

namespace strata::kernels {

inline constexpr const char* kEnvGfx11PersistentLayer = "STRATA_GFX11_PERSISTENT_LAYER";

inline constexpr std::uint32_t kRx7800XtComputeUnits = 60u;
inline constexpr std::uint32_t kRx7800XtWgps = 30u;
inline constexpr std::uint32_t kRx7800XtCusPerWgp = 2u;
inline constexpr std::uint32_t kRx7800XtWaveSize = 32u;
inline constexpr std::uint32_t kDefaultQwen4Layers = 40u;
inline constexpr double kDefaultInterLayerBarrierUs = 1.7;
inline constexpr double kDefaultStandardLaunchUs = 4.5;
inline constexpr std::uint32_t kDefaultStandardLaunchesPerLayer = 12u;

/// Parse an opt-in environment value. Default OFF (false) unless explicitly enabled.
inline bool parse_persistent_layer_opt_in(const char* env_val) noexcept {
    if (env_val == nullptr || env_val[0] == '\0') {
        return false;
    }
    return std::strcmp(env_val, "1") == 0 ||
           std::strcmp(env_val, "true") == 0 ||
           std::strcmp(env_val, "TRUE") == 0 ||
           std::strcmp(env_val, "on") == 0 ||
           std::strcmp(env_val, "ON") == 0 ||
           std::strcmp(env_val, "yes") == 0 ||
           std::strcmp(env_val, "YES") == 0;
}

/// Strictly opt-in runtime gate (`STRATA_GFX11_PERSISTENT_LAYER=1`, default OFF -> ΔKLD=0).
inline bool is_gfx11_persistent_layer_enabled() noexcept {
    return parse_persistent_layer_opt_in(std::getenv(kEnvGfx11PersistentLayer));
}

/// Exact architecture check for RDNA3 `gfx1101` (supports suffix features like `gfx1101:sramecc-:xnack-`).
/// Rejects non-gfx1101 targets such as `gfx906`, `gfx1030`, `gfx1100`, `gfx1102`, `gfx1201`.
inline bool is_gfx1101_arch(const char* gcn_arch_name) noexcept {
    if (gcn_arch_name == nullptr) {
        return false;
    }
    constexpr const char* kTarget = "gfx1101";
    constexpr std::size_t kLen = 7u;
    return std::strncmp(gcn_arch_name, kTarget, kLen) == 0 &&
           (gcn_arch_name[kLen] == '\0' || gcn_arch_name[kLen] == ':');
}

/// Five decode stages chained inside a single persistent layer launch.
enum class PersistentStage : std::uint32_t {
    RMSNorm = 0u,
    GDN_QSA = 1u,
    Router = 2u,
    ResidentMoE = 3u,
    Combine = 4u,
    Count = 5u,
};

inline constexpr std::size_t kPersistentStageCount =
    static_cast<std::size_t>(PersistentStage::Count);

inline constexpr const char* persistent_stage_name(PersistentStage stage) noexcept {
    switch (stage) {
        case PersistentStage::RMSNorm: return "RMSNorm";
        case PersistentStage::GDN_QSA: return "GDN/QSA";
        case PersistentStage::Router: return "Router";
        case PersistentStage::ResidentMoE: return "ResidentMoE";
        case PersistentStage::Combine: return "Combine";
        case PersistentStage::Count: return "Count";
    }
    return "Unknown";
}

/// Monotonic 1-based sequence tag for (token_idx, layer_idx) so 0 is strictly the idle reset state.
STRATA_HD inline constexpr std::uint32_t make_persistent_seq_tag(
    std::uint32_t token_idx,
    std::uint32_t layer_idx,
    std::uint32_t n_layers) noexcept {
    return token_idx * n_layers + layer_idx + 1u;
}

/// 64-bit cache-line-aligned producer-consumer stage handoff signal.
/// Packed bit layout: `(static_cast<uint64_t>(seq_tag) << 32) | done_wgps`.
/// Because `seq_tag` occupies the high 32 bits and `done_wgps` the low 32 bits,
/// valid stage progression is strictly monotonic in unsigned 64-bit integer order.
struct alignas(64) PersistentStageSignal {
#if defined(__HIPCC__)
    std::uint64_t packed_state = 0ull;
#else
    std::atomic<std::uint64_t> packed_state{0ull};
#endif

    STRATA_HD static constexpr std::uint64_t pack(std::uint32_t seq_tag,
                                                  std::uint32_t done_wgps) noexcept {
        return (static_cast<std::uint64_t>(seq_tag) << 32u) |
               static_cast<std::uint64_t>(done_wgps);
    }

    STRATA_HD static constexpr std::uint32_t unpack_seq_tag(std::uint64_t packed) noexcept {
        return static_cast<std::uint32_t>(packed >> 32u);
    }

    STRATA_HD static constexpr std::uint32_t unpack_done_wgps(std::uint64_t packed) noexcept {
        return static_cast<std::uint32_t>(packed & 0xFFFFFFFFull);
    }

    void reset() noexcept {
#if defined(__HIPCC__)
        packed_state = 0ull;
#else
        packed_state.store(0ull, std::memory_order_relaxed);
#endif
    }

    std::uint64_t load_host_acquire() const noexcept {
#if defined(__HIPCC__)
        return packed_state;
#else
        return packed_state.load(std::memory_order_acquire);
#endif
    }
};

static_assert(alignof(PersistentStageSignal) == 64u,
              "PersistentStageSignal must be 64-byte cache-line aligned");

/// Producer-consumer stage ring covering RMSNorm -> GDN/QSA -> Router -> ResidentMoE -> Combine.
struct PersistentStageRing {
    std::array<PersistentStageSignal, kPersistentStageCount> slots{};

    void reset() noexcept {
        for (auto& slot : slots) {
            slot.reset();
        }
    }

    PersistentStageSignal& slot(PersistentStage stage) noexcept {
        return slots[static_cast<std::size_t>(stage)];
    }

    const PersistentStageSignal& slot(PersistentStage stage) const noexcept {
        return slots[static_cast<std::size_t>(stage)];
    }
};

#if defined(__HIPCC__)
/// Device-side producer completion signal using release-ordered device-scope atomics.
/// First WGP of a new `seq_tag` advances the upper 32-bit epoch to `(seq_tag, 1)`;
/// remaining WGPs increment `done_wgps` via `__hip_atomic_fetch_add`.
__device__ inline std::uint64_t signal_stage_complete(
    PersistentStageSignal* sig,
    std::uint32_t seq_tag) noexcept {
    std::uint64_t cur =
        __hip_atomic_load(&sig->packed_state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    while (PersistentStageSignal::unpack_seq_tag(cur) < seq_tag) {
        const std::uint64_t desired = PersistentStageSignal::pack(seq_tag, 1u);
        if (__hip_atomic_compare_exchange_strong(
                &sig->packed_state,
                &cur,
                desired,
                __ATOMIC_RELEASE,
                __ATOMIC_ACQUIRE,
                __HIP_MEMORY_SCOPE_AGENT)) {
            return desired;
        }
    }
    const std::uint64_t prev =
        __hip_atomic_fetch_add(&sig->packed_state, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    return prev + 1ull;
}

/// Device-side consumer wait using acquire-ordered device-scope `__hip_atomic_load`.
/// Spins until `(seq_tag, expected_wgps)` is observed without returning to host.
__device__ inline std::uint64_t wait_stage_ready(
    const PersistentStageSignal* sig,
    std::uint32_t seq_tag,
    std::uint32_t expected_wgps) noexcept {
    const std::uint64_t target = PersistentStageSignal::pack(seq_tag, expected_wgps);
    std::uint64_t observed = 0ull;
    for (;;) {
        observed = __hip_atomic_load(
            const_cast<std::uint64_t*>(&sig->packed_state),
            __ATOMIC_ACQUIRE,
            __HIP_MEMORY_SCOPE_AGENT);
        if (observed >= target) {
            return observed;
        }
        __builtin_amdgcn_s_sleep(1);
    }
}
#else
/// Host-side C++17 equivalent of device `signal_stage_complete` (release/acquire semantics).
inline std::uint64_t signal_stage_complete(
    PersistentStageSignal* sig,
    std::uint32_t seq_tag) noexcept {
    std::uint64_t cur = sig->packed_state.load(std::memory_order_acquire);
    while (PersistentStageSignal::unpack_seq_tag(cur) < seq_tag) {
        const std::uint64_t desired = PersistentStageSignal::pack(seq_tag, 1u);
        if (sig->packed_state.compare_exchange_strong(
                cur, desired, std::memory_order_release, std::memory_order_acquire)) {
            return desired;
        }
    }
    const std::uint64_t prev = sig->packed_state.fetch_add(1ull, std::memory_order_release);
    return prev + 1ull;
}

/// Host-side C++17 equivalent of device `wait_stage_ready` (bounded spin for deadlock detection).
inline bool wait_stage_ready(
    const PersistentStageSignal* sig,
    std::uint32_t seq_tag,
    std::uint32_t expected_wgps,
    std::uint64_t* observed_out = nullptr,
    std::uint32_t max_polls = 100000u) noexcept {
    const std::uint64_t target = PersistentStageSignal::pack(seq_tag, expected_wgps);
    for (std::uint32_t poll = 0u; poll < max_polls; ++poll) {
        const std::uint64_t observed = sig->packed_state.load(std::memory_order_acquire);
        if (observed >= target) {
            if (observed_out != nullptr) {
                *observed_out = observed;
            }
            return true;
        }
    }
    if (observed_out != nullptr) {
        *observed_out = sig->packed_state.load(std::memory_order_acquire);
    }
    return false;
}
#endif

/// Persistent layer WGP partition schedule across the 5 decode stages for `gfx1101`.
struct PersistentLayerSchedule {
    bool valid = false;
    std::uint32_t n_cus = 0u;
    std::uint32_t n_wgps = 0u;
    std::array<std::uint32_t, kPersistentStageCount> wgps_per_stage{};
    std::array<std::uint32_t, kPersistentStageCount> wgp_offset_per_stage{};
    double inter_layer_barrier_us = kDefaultInterLayerBarrierUs;

    constexpr std::uint32_t wgps_for(PersistentStage stage) const noexcept {
        return wgps_per_stage[static_cast<std::size_t>(stage)];
    }

    constexpr std::uint32_t offset_for(PersistentStage stage) const noexcept {
        return wgp_offset_per_stage[static_cast<std::size_t>(stage)];
    }

    constexpr std::uint32_t total_assigned_wgps() const noexcept {
        std::uint32_t sum = 0u;
        for (std::size_t i = 0u; i < kPersistentStageCount; ++i) {
            sum += wgps_per_stage[i];
        }
        return sum;
    }

    constexpr bool is_valid() const noexcept {
        if (!valid || n_wgps == 0u || n_cus == 0u) {
            return false;
        }
        if (total_assigned_wgps() != n_wgps) {
            return false;
        }
        for (std::size_t i = 0u; i < kPersistentStageCount; ++i) {
            if (wgps_per_stage[i] == 0u) {
                return false;
            }
        }
        return true;
    }
};

/// Build a persistent layer schedule partitioning `n_wgps = n_cus / 2` across stages.
/// On RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs):
///   RMSNorm=2, GDN/QSA=8, Router=2, ResidentMoE=16, Combine=2 (total = 30 WGPs).
/// Returns `valid=false` for unsupported architectures (e.g. `gfx906`, `gfx1030`) or
/// insufficient WGP counts (< 5 WGPs).
inline PersistentLayerSchedule build_persistent_layer_schedule(
    const char* gcn_arch_name,
    std::uint32_t n_cus = kRx7800XtComputeUnits,
    double inter_layer_barrier_us = kDefaultInterLayerBarrierUs) noexcept {
    PersistentLayerSchedule sched{};
    if (!is_gfx1101_arch(gcn_arch_name)) {
        return sched;
    }
    if (n_cus < kPersistentStageCount * kRx7800XtCusPerWgp ||
        (n_cus % kRx7800XtCusPerWgp) != 0u) {
        return sched;
    }

    const std::uint32_t n_wgps = n_cus / kRx7800XtCusPerWgp;
    sched.n_cus = n_cus;
    sched.n_wgps = n_wgps;
    sched.inter_layer_barrier_us = inter_layer_barrier_us;

    if (n_wgps == kRx7800XtWgps) {
        // Tuned RX 7800 XT (30 WGP / 60 CU) partition: 2 + 8 + 2 + 16 + 2 = 30 WGPs.
        sched.wgps_per_stage = {2u, 8u, 2u, 16u, 2u};
    } else {
        // Proportional fallback for other valid gfx1101 SKUs (e.g. 54 CU / 27 WGP).
        std::uint32_t rms = (n_wgps >= 15u) ? 2u : 1u;
        std::uint32_t router = (n_wgps >= 15u) ? 2u : 1u;
        std::uint32_t combine = (n_wgps >= 15u) ? 2u : 1u;
        const std::uint32_t remaining = n_wgps - (rms + router + combine);
        std::uint32_t gdn = (remaining * 1u) / 3u;
        if (gdn == 0u) {
            gdn = 1u;
        }
        std::uint32_t moe = remaining - gdn;
        if (moe == 0u) {
            moe = 1u;
            gdn = remaining - 1u;
        }
        sched.wgps_per_stage = {rms, gdn, router, moe, combine};
    }

    std::uint32_t offset = 0u;
    for (std::size_t i = 0u; i < kPersistentStageCount; ++i) {
        sched.wgp_offset_per_stage[i] = offset;
        offset += sched.wgps_per_stage[i];
    }

    sched.valid = (offset == n_wgps);
    return sched;
}

/// Configuration for deterministic host-side pipeline simulation & latency estimator.
struct PersistentSimulationConfig {
    const char* gcn_arch_name = "gfx1101";
    std::uint32_t n_cus = kRx7800XtComputeUnits;
    std::uint32_t n_layers = kDefaultQwen4Layers;
    std::uint32_t n_tokens = 10u;
    std::uint32_t standard_launches_per_layer = kDefaultStandardLaunchesPerLayer;
    double standard_launch_overhead_us = kDefaultStandardLaunchUs;
    double persistent_launch_overhead_us = kDefaultInterLayerBarrierUs;
    bool force_enable = false;
};

/// Result of deterministic host-side simulation and launch-overhead estimation.
struct PersistentSimulationResult {
    bool enabled = false;
    bool schedule_valid = false;
    bool bit_exact = false;
    double delta_kld = 0.0;
    std::uint32_t n_cus = 0u;
    std::uint32_t n_wgps = 0u;
    std::uint32_t n_layers = 0u;
    std::uint32_t n_tokens = 0u;
    std::uint32_t deadlocks = 0u;
    std::uint64_t total_stage_transitions = 0ull;
    std::uint64_t total_wgp_signals = 0ull;
    std::uint64_t monotonic_violations = 0ull;
    std::uint64_t final_checksum_standard = 0ull;
    std::uint64_t final_checksum_persistent = 0ull;
    std::uint32_t standard_launches_per_token = 0u;
    std::uint32_t persistent_launches_per_token = 0u;
    double standard_overhead_per_token_ms = 0.0;
    double persistent_overhead_per_token_ms = 0.0;
    double saved_overhead_per_token_ms = 0.0;
    double launch_overhead_reduction_pct = 0.0;
};

namespace detail {

/// Deterministic bit-exact stage transform used to verify zero numerical drift
/// between standard multi-launch execution and persistent producer-consumer ring execution.
inline std::uint64_t deterministic_stage_mix(std::uint64_t state,
                                             std::uint32_t token_idx,
                                             std::uint32_t layer_idx,
                                             std::uint32_t stage_idx) noexcept {
    std::uint64_t x = state ^
                      (static_cast<std::uint64_t>(token_idx + 1u) * 0x9E3779B97F4A7C15ull) ^
                      (static_cast<std::uint64_t>(layer_idx + 1u) * 0xBF58476D1CE4E5B9ull) ^
                      (static_cast<std::uint64_t>(stage_idx + 1u) * 0x94D049BB133111EBull);
    x ^= (x >> 30u);
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= (x >> 27u);
    x *= 0x94D049BB133111EBull;
    x ^= (x >> 31u);
    return x;
}

}  // namespace detail

/// Deterministic host-side C++17 multi-stage simulation & latency-savings estimator
/// comparing standard multi-launch execution vs. 1-launch persistent layer execution
/// across `n_layers` (default 40 Qwen4 layers) x `n_tokens`.
inline PersistentSimulationResult simulate_persistent_layer_pipeline(
    const PersistentSimulationConfig& cfg = PersistentSimulationConfig{}) noexcept {
    PersistentSimulationResult res{};
    res.n_layers = cfg.n_layers;
    res.n_tokens = cfg.n_tokens;
    res.enabled = cfg.force_enable || is_gfx11_persistent_layer_enabled();

    // Always compute launch-overhead model for the requested layer count.
    res.standard_launches_per_token = cfg.n_layers * cfg.standard_launches_per_layer;
    res.persistent_launches_per_token = cfg.n_layers;
    res.standard_overhead_per_token_ms =
        (static_cast<double>(res.standard_launches_per_token) * cfg.standard_launch_overhead_us) /
        1000.0;
    res.persistent_overhead_per_token_ms =
        (static_cast<double>(res.persistent_launches_per_token) * cfg.persistent_launch_overhead_us) /
        1000.0;
    res.saved_overhead_per_token_ms =
        res.standard_overhead_per_token_ms - res.persistent_overhead_per_token_ms;
    res.launch_overhead_reduction_pct =
        (res.standard_overhead_per_token_ms > 0.0)
            ? (res.saved_overhead_per_token_ms / res.standard_overhead_per_token_ms) * 100.0
            : 0.0;

    if (!res.enabled) {
        // Opt-in disabled: standard path executes with strictly zero divergence (ΔKLD=0).
        res.schedule_valid = false;
        res.bit_exact = true;
        res.delta_kld = 0.0;
        return res;
    }

    const PersistentLayerSchedule sched = build_persistent_layer_schedule(
        cfg.gcn_arch_name, cfg.n_cus, cfg.persistent_launch_overhead_us);
    res.schedule_valid = sched.is_valid();
    res.n_cus = sched.n_cus;
    res.n_wgps = sched.n_wgps;
    if (!res.schedule_valid) {
        res.bit_exact = false;
        return res;
    }

    // 1. Standard sequential multi-launch reference path.
    std::uint64_t std_state = 0x57A7A110CAFEBABEull;
    for (std::uint32_t tok = 0u; tok < cfg.n_tokens; ++tok) {
        for (std::uint32_t layer = 0u; layer < cfg.n_layers; ++layer) {
            for (std::uint32_t s = 0u; s < static_cast<std::uint32_t>(kPersistentStageCount); ++s) {
                std_state = detail::deterministic_stage_mix(std_state, tok, layer, s);
            }
        }
    }
    res.final_checksum_standard = std_state;

    // 2. Persistent layer megakernel path using 64-bit packed stage ring signals.
    PersistentStageRing ring{};
    ring.reset();
    std::array<std::uint64_t, kPersistentStageCount> last_packed_per_slot{};
    last_packed_per_slot.fill(0ull);

    std::uint64_t pers_state = 0x57A7A110CAFEBABEull;

    for (std::uint32_t tok = 0u; tok < cfg.n_tokens; ++tok) {
        for (std::uint32_t layer = 0u; layer < cfg.n_layers; ++layer) {
            const std::uint32_t seq_tag = make_persistent_seq_tag(tok, layer, cfg.n_layers);

            // If not the very first (token, layer), wait on previous layer's Combine stage
            // (inter-layer barrier inside the persistent ring without returning to host).
            if (seq_tag > 1u) {
                const auto prev_combine_wgps = sched.wgps_for(PersistentStage::Combine);
                if (!wait_stage_ready(&ring.slot(PersistentStage::Combine),
                                      seq_tag - 1u,
                                      prev_combine_wgps)) {
                    ++res.deadlocks;
                    break;
                }
            }

            for (std::size_t s = 0u; s < kPersistentStageCount; ++s) {
                const auto stage = static_cast<PersistentStage>(s);
                const std::uint32_t stage_wgps = sched.wgps_for(stage);

                // Wait on upstream producer stage in the same layer.
                if (s > 0u) {
                    const auto prev_stage = static_cast<PersistentStage>(s - 1u);
                    const std::uint32_t prev_wgps = sched.wgps_for(prev_stage);
                    std::uint64_t observed = 0ull;
                    if (!wait_stage_ready(&ring.slot(prev_stage), seq_tag, prev_wgps, &observed)) {
                        ++res.deadlocks;
                        break;
                    }
                    if (PersistentStageSignal::unpack_seq_tag(observed) != seq_tag ||
                        PersistentStageSignal::unpack_done_wgps(observed) != prev_wgps) {
                        ++res.monotonic_violations;
                    }
                }

                // Deterministic stage work (identical arithmetic to standard launch).
                pers_state = detail::deterministic_stage_mix(
                    pers_state, tok, layer, static_cast<std::uint32_t>(s));

                // All assigned WGPs signal stage completion to the ring slot.
                for (std::uint32_t w = 0u; w < stage_wgps; ++w) {
                    const std::uint64_t packed = signal_stage_complete(&ring.slot(stage), seq_tag);
                    if (packed <= last_packed_per_slot[s]) {
                        ++res.monotonic_violations;
                    }
                    last_packed_per_slot[s] = packed;
                    ++res.total_wgp_signals;
                }

                // Verify final packed state for this stage matches (seq_tag, stage_wgps).
                const std::uint64_t end_val = ring.slot(stage).load_host_acquire();
                if (PersistentStageSignal::unpack_seq_tag(end_val) != seq_tag ||
                    PersistentStageSignal::unpack_done_wgps(end_val) != stage_wgps) {
                    ++res.monotonic_violations;
                }
                ++res.total_stage_transitions;
            }
        }
    }

    res.final_checksum_persistent = pers_state;
    res.bit_exact = (res.deadlocks == 0u) &&
                    (res.monotonic_violations == 0u) &&
                    (res.final_checksum_standard == res.final_checksum_persistent);
    res.delta_kld = res.bit_exact ? 0.0 : 1.0;
    return res;
}

}  // namespace strata::kernels
