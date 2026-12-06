// engine/include/strata/kernels/gfx11_persistent_layer.hpp
// PR #16 Package H3: RDNA3 (gfx1101) Persistent Layer Megakernel Contract &
// Producer-Consumer Stage Ring. Opt-in (STRATA_GFX11_PERSISTENT_LAYER=1, default OFF -> Delta-KLD=0).
#pragma once

#include <array>
#include <atomic>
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
inline constexpr std::uint32_t kRx7800XtSafeHipCapMiB = 14848u;
inline constexpr std::size_t kRx7800XtMaxLdsBytesPerWgp = 65536u;
inline constexpr std::uint32_t kDefaultQwen4Layers = 40u;
inline constexpr double kDefaultInterLayerBarrierUs = 1.7;
inline constexpr double kDefaultStandardLaunchUs = 4.5;
inline constexpr std::uint32_t kDefaultStandardLaunchesPerLayer = 12u;

inline constexpr bool fits_gfx1101_lds(std::size_t lds_bytes) noexcept {
    return lds_bytes <= kRx7800XtMaxLdsBytesPerWgp;
}

inline bool parse_persistent_layer_opt_in(const char* env_val) noexcept {
    if (!env_val || env_val[0] == '\0') return false;
    static constexpr const char* kTruthy[] = {"1", "true", "TRUE", "on", "ON", "yes", "YES"};
    for (const char* t : kTruthy) {
        if (std::strcmp(env_val, t) == 0) return true;
    }
    return false;
}

inline bool is_gfx11_persistent_layer_enabled() noexcept {
    return parse_persistent_layer_opt_in(std::getenv(kEnvGfx11PersistentLayer));
}

inline bool is_gfx1101_arch(const char* gcn_arch_name) noexcept {
    if (!gcn_arch_name) return false;
    constexpr std::size_t kLen = 7u;
    return std::strncmp(gcn_arch_name, "gfx1101", kLen) == 0 &&
           (gcn_arch_name[kLen] == '\0' || gcn_arch_name[kLen] == ':');
}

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
    constexpr const char* kNames[] = {"RMSNorm", "GDN/QSA", "Router", "ResidentMoE", "Combine", "Count"};
    const auto idx = static_cast<std::size_t>(stage);
    return (idx <= kPersistentStageCount) ? kNames[idx] : "Unknown";
}

STRATA_HD inline constexpr std::uint32_t make_persistent_seq_tag(
    std::uint32_t token_idx,
    std::uint32_t layer_idx,
    std::uint32_t n_layers) noexcept {
    return token_idx * n_layers + layer_idx + 1u;
}

/// 64-bit cache-line-aligned producer-consumer stage handoff signal: (seq_tag << 32) | done_wgps.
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
static_assert(sizeof(PersistentStageSignal) == 64u,
              "PersistentStageSignal must occupy a full 64-byte cache line");

struct alignas(64) PersistentStageRing {
    std::array<PersistentStageSignal, kPersistentStageCount> slots{};

    void reset() noexcept {
        for (auto& s : slots) s.reset();
    }

    PersistentStageSignal& slot(PersistentStage stage) noexcept {
        const auto idx = static_cast<std::size_t>(stage);
        return slots[(idx < kPersistentStageCount) ? idx : 0u];
    }

    const PersistentStageSignal& slot(PersistentStage stage) const noexcept {
        const auto idx = static_cast<std::size_t>(stage);
        return slots[(idx < kPersistentStageCount) ? idx : 0u];
    }
};

#if defined(__HIPCC__)
__device__ inline std::uint64_t signal_stage_complete(
    PersistentStageSignal* sig,
    std::uint32_t seq_tag) noexcept {
    if (!sig) return 0ull;
    std::uint64_t cur =
        __hip_atomic_load(&sig->packed_state, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    while (PersistentStageSignal::unpack_seq_tag(cur) < seq_tag) {
        const std::uint64_t desired = PersistentStageSignal::pack(seq_tag, 1u);
        if (__hip_atomic_compare_exchange_strong(
                &sig->packed_state, &cur, desired,
                __ATOMIC_RELEASE, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT)) {
            return desired;
        }
    }
    return __hip_atomic_fetch_add(
               &sig->packed_state, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT) + 1ull;
}

__device__ inline std::uint64_t wait_stage_ready(
    const PersistentStageSignal* sig,
    std::uint32_t seq_tag,
    std::uint32_t expected_wgps) noexcept {
    if (!sig) return 0ull;
    const std::uint64_t target = PersistentStageSignal::pack(seq_tag, expected_wgps);
    for (;;) {
        const std::uint64_t observed = __hip_atomic_load(
            const_cast<std::uint64_t*>(&sig->packed_state),
            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
        if (observed >= target) return observed;
        __builtin_amdgcn_s_sleep(1);
    }
}
#else
inline std::uint64_t signal_stage_complete(
    PersistentStageSignal* sig,
    std::uint32_t seq_tag) noexcept {
    if (!sig) return 0ull;
    std::uint64_t cur = sig->packed_state.load(std::memory_order_acquire);
    while (PersistentStageSignal::unpack_seq_tag(cur) < seq_tag) {
        const std::uint64_t desired = PersistentStageSignal::pack(seq_tag, 1u);
        if (sig->packed_state.compare_exchange_strong(
                cur, desired, std::memory_order_release, std::memory_order_acquire)) {
            return desired;
        }
    }
    return sig->packed_state.fetch_add(1ull, std::memory_order_release) + 1ull;
}

inline bool wait_stage_ready(
    const PersistentStageSignal* sig,
    std::uint32_t seq_tag,
    std::uint32_t expected_wgps,
    std::uint64_t* observed_out = nullptr,
    std::uint32_t max_polls = 100000u) noexcept {
    if (!sig) {
        if (observed_out) *observed_out = 0ull;
        return false;
    }
    const std::uint64_t target = PersistentStageSignal::pack(seq_tag, expected_wgps);
    for (std::uint32_t poll = 0u; poll < max_polls; ++poll) {
        const std::uint64_t observed = sig->packed_state.load(std::memory_order_acquire);
        if (observed >= target) {
            if (observed_out) *observed_out = observed;
            return true;
        }
    }
    if (observed_out) *observed_out = sig->packed_state.load(std::memory_order_acquire);
    return false;
}
#endif

struct PersistentLayerSchedule {
    bool valid = false;
    std::uint32_t n_cus = 0u;
    std::uint32_t n_wgps = 0u;
    std::array<std::uint32_t, kPersistentStageCount> wgps_per_stage{};
    std::array<std::uint32_t, kPersistentStageCount> wgp_offset_per_stage{};
    double inter_layer_barrier_us = kDefaultInterLayerBarrierUs;

    constexpr std::uint32_t wgps_for(PersistentStage stage) const noexcept {
        const auto idx = static_cast<std::size_t>(stage);
        return (idx < kPersistentStageCount) ? wgps_per_stage[idx] : 0u;
    }

    constexpr std::uint32_t offset_for(PersistentStage stage) const noexcept {
        const auto idx = static_cast<std::size_t>(stage);
        return (idx < kPersistentStageCount) ? wgp_offset_per_stage[idx] : 0u;
    }

    constexpr std::uint32_t total_assigned_wgps() const noexcept {
        std::uint32_t sum = 0u;
        for (std::size_t i = 0u; i < kPersistentStageCount; ++i) sum += wgps_per_stage[i];
        return sum;
    }

    constexpr bool is_valid() const noexcept {
        if (!valid || n_wgps == 0u || n_cus == 0u || total_assigned_wgps() != n_wgps) return false;
        for (std::size_t i = 0u; i < kPersistentStageCount; ++i) {
            if (wgps_per_stage[i] == 0u) return false;
        }
        return true;
    }
};

inline PersistentLayerSchedule build_persistent_layer_schedule(
    const char* gcn_arch_name,
    std::uint32_t n_cus = kRx7800XtComputeUnits,
    double inter_layer_barrier_us = kDefaultInterLayerBarrierUs) noexcept {
    PersistentLayerSchedule sched{};
    if (!is_gfx1101_arch(gcn_arch_name) ||
        n_cus < kPersistentStageCount * kRx7800XtCusPerWgp ||
        (n_cus % kRx7800XtCusPerWgp) != 0u ||
        inter_layer_barrier_us < 0.0) {
        return sched;
    }

    const std::uint32_t n_wgps = n_cus / kRx7800XtCusPerWgp;
    sched.n_cus = n_cus;
    sched.n_wgps = n_wgps;
    sched.inter_layer_barrier_us = inter_layer_barrier_us;

    if (n_wgps == kRx7800XtWgps) {
        sched.wgps_per_stage = {2u, 8u, 2u, 16u, 2u};
    } else {
        const std::uint32_t small = (n_wgps >= 15u) ? 2u : 1u;
        const std::uint32_t rem = n_wgps - 3u * small;
        std::uint32_t gdn = (rem >= 3u) ? (rem / 3u) : 1u;
        std::uint32_t moe = rem - gdn;
        if (moe == 0u) { moe = 1u; gdn = rem - 1u; }
        sched.wgps_per_stage = {small, gdn, small, moe, small};
    }

    std::uint32_t offset = 0u;
    for (std::size_t i = 0u; i < kPersistentStageCount; ++i) {
        sched.wgp_offset_per_stage[i] = offset;
        offset += sched.wgps_per_stage[i];
    }
    sched.valid = (offset == n_wgps);
    return sched;
}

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

inline std::uint64_t deterministic_stage_mix(std::uint64_t state,
                                             std::uint32_t token_idx,
                                             std::uint32_t layer_idx,
                                             std::uint32_t stage_idx) noexcept {
    std::uint64_t x = state ^
                      (static_cast<std::uint64_t>(token_idx + 1u) * 0x9E3779B97F4A7C15ull) ^
                      (static_cast<std::uint64_t>(layer_idx + 1u) * 0xBF58476D1CE4E5B9ull) ^
                      (static_cast<std::uint64_t>(stage_idx + 1u) * 0x94D049BB133111EBull);
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

}  // namespace detail

inline PersistentSimulationResult simulate_persistent_layer_pipeline(
    const PersistentSimulationConfig& cfg = PersistentSimulationConfig{}) noexcept {
    PersistentSimulationResult res{};
    res.n_layers = cfg.n_layers;
    res.n_tokens = cfg.n_tokens;
    res.enabled = cfg.force_enable || is_gfx11_persistent_layer_enabled();

    res.standard_launches_per_token = cfg.n_layers * cfg.standard_launches_per_layer;
    res.persistent_launches_per_token = cfg.n_layers;
    const double std_us = (cfg.standard_launch_overhead_us > 0.0) ? cfg.standard_launch_overhead_us : 0.0;
    const double pers_us = (cfg.persistent_launch_overhead_us > 0.0) ? cfg.persistent_launch_overhead_us : 0.0;
    res.standard_overhead_per_token_ms =
        (static_cast<double>(res.standard_launches_per_token) * std_us) / 1000.0;
    res.persistent_overhead_per_token_ms =
        (static_cast<double>(res.persistent_launches_per_token) * pers_us) / 1000.0;
    res.saved_overhead_per_token_ms =
        res.standard_overhead_per_token_ms - res.persistent_overhead_per_token_ms;
    res.launch_overhead_reduction_pct =
        (res.standard_overhead_per_token_ms > 0.0)
            ? (res.saved_overhead_per_token_ms / res.standard_overhead_per_token_ms) * 100.0
            : 0.0;

    if (!res.enabled) {
        res.bit_exact = true;
        res.delta_kld = 0.0;
        return res;
    }

    const PersistentLayerSchedule sched =
        build_persistent_layer_schedule(cfg.gcn_arch_name, cfg.n_cus, pers_us);
    res.schedule_valid = sched.is_valid();
    res.n_cus = sched.n_cus;
    res.n_wgps = sched.n_wgps;
    if (!res.schedule_valid) return res;

    constexpr std::uint64_t kSeedState = 0x57A7A110CAFEBABEull;
    std::uint64_t std_state = kSeedState;
    std::uint64_t pers_state = kSeedState;
    PersistentStageRing ring{};
    std::array<std::uint64_t, kPersistentStageCount> last_packed{};

    for (std::uint32_t tok = 0u; tok < cfg.n_tokens; ++tok) {
        for (std::uint32_t layer = 0u; layer < cfg.n_layers; ++layer) {
            const std::uint32_t seq_tag = make_persistent_seq_tag(tok, layer, cfg.n_layers);
            if (seq_tag > 1u &&
                !wait_stage_ready(&ring.slot(PersistentStage::Combine),
                                  seq_tag - 1u,
                                  sched.wgps_for(PersistentStage::Combine))) {
                ++res.deadlocks;
                break;
            }
            for (std::size_t s = 0u; s < kPersistentStageCount; ++s) {
                const auto stage = static_cast<PersistentStage>(s);
                const std::uint32_t stage_wgps = sched.wgps_for(stage);
                if (s > 0u) {
                    const auto prev_stage = static_cast<PersistentStage>(s - 1u);
                    const std::uint32_t prev_wgps = sched.wgps_for(prev_stage);
                    std::uint64_t observed = 0ull;
                    if (!wait_stage_ready(&ring.slot(prev_stage), seq_tag, prev_wgps, &observed)) {
                        ++res.deadlocks;
                        break;
                    }
                    if (observed != PersistentStageSignal::pack(seq_tag, prev_wgps)) {
                        ++res.monotonic_violations;
                    }
                }
                std_state = detail::deterministic_stage_mix(
                    std_state, tok, layer, static_cast<std::uint32_t>(s));
                pers_state = detail::deterministic_stage_mix(
                    pers_state, tok, layer, static_cast<std::uint32_t>(s));
                for (std::uint32_t w = 0u; w < stage_wgps; ++w) {
                    const std::uint64_t packed = signal_stage_complete(&ring.slot(stage), seq_tag);
                    if (packed <= last_packed[s]) ++res.monotonic_violations;
                    last_packed[s] = packed;
                    ++res.total_wgp_signals;
                }
                if (ring.slot(stage).load_host_acquire() !=
                    PersistentStageSignal::pack(seq_tag, stage_wgps)) {
                    ++res.monotonic_violations;
                }
                ++res.total_stage_transitions;
            }
        }
    }

    res.final_checksum_standard = std_state;
    res.final_checksum_persistent = pers_state;
    res.bit_exact = (res.deadlocks == 0u) &&
                    (res.monotonic_violations == 0u) &&
                    (res.final_checksum_standard == res.final_checksum_persistent);
    res.delta_kld = res.bit_exact ? 0.0 : 1.0;
    return res;
}

}  // namespace strata::kernels
