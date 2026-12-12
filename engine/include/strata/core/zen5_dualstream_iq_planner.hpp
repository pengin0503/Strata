#pragma once
// engine/include/strata/core/zen5_dualstream_iq_planner.hpp
//
// Pack 22 Lane 4 (Track B: NOVEL ORIGINAL TECHNIQUE #6 — Zen5-DualStream-IQ):
// Ryzen 7 9700X AVX-512 8-Core Zero-SMT Cold-Expert Co-Execution & O_DIRECT Prefetch Planner.
//
// Problem:
//   Offloading cold MoE experts (IQ3_XXS, Q4_K, PLE Q5_1) to Ryzen 7 9700X
//   (8C/16T single-CCD Zen 5, native 512-bit AVX-512/VNNI/VBMI2, 1 MiB L2/core,
//   32 MiB L3, ~75 GB/s DDR5-5600) with naive 16-thread SMT causes L2 thrashing,
//   AVX-512 execution port contention, and stalls RX 7800 XT at residual sync.
//
// Novel Solution (Zen5-DualStream-IQ):
//   1. Dynamic env toggle `zen5_dualstream_iq_enabled()` reading
//      `STRATA_ZEN5_DUALSTREAM_IQ` on every call (NEVER static-cached; default OFF).
//   2. Strict `0-SSD PASS` invariant: read-only `O_DIRECT` / RAM prefetch only,
//      zero SSD writes ever scheduled or permitted.
//   3. Zero-SMT 8-physical-core partitioning (single CCD):
//      - Stream A (7 physical cores, IDs 0..6): native 512-bit AVX-512/VNNI/VBMI2
//        dequant-GEMV on cold experts tiled into L2-resident micro-blocks (<= 512 KiB/core).
//      - Stream B (1 dedicated IO/prefetch core, ID 7): 4 KiB-aligned read-only
//        `O_DIRECT` / RAM prefetch for Layer L+1 predicted cold experts.
//   4. Exact GPU Overlap Slack cap (`zen5_time_us <= rx7800xt_layer_time_us`),
//      capping CPU cold-expert count so Zen 5 finishes BEFORE RX 7800 XT reaches
//      residual add (zero GPU stall).
//   5. Full overflow, zero-dim, NaN/Inf, and 0-SSD safety.

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvZen5DualStreamIq = "STRATA_ZEN5_DUALSTREAM_IQ";

// Dynamic env toggle: reads STRATA_ZEN5_DUALSTREAM_IQ on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool zen5_dualstream_iq_enabled() noexcept {
    return env_flag_enabled(kEnvZen5DualStreamIq);
}

enum class Zen5ColdQuantFormat : std::uint8_t {
    Iq3Xxs = 0,   // IQ3_XXS (~3.0625 bpw, 256 weights / 98B super-block, VBMI2 + VNNI)
    Q4K = 1,      // Q4_K    (~4.5000 bpw, 256 weights / 144B super-block, VNNI)
    PleQ5_1 = 2,  // PLE Q5_1 (~5.5000 bpw, 32 weights / 24B block, 512-bit AVX-512)
};

inline constexpr const char* zen5_cold_quant_name(Zen5ColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case Zen5ColdQuantFormat::Iq3Xxs:
            return "IQ3_XXS";
        case Zen5ColdQuantFormat::Q4K:
            return "Q4_K";
        case Zen5ColdQuantFormat::PleQ5_1:
            return "PLE_Q5_1";
    }
    return "UNKNOWN";
}

enum class Zen5IoAccessMode : std::uint8_t {
    Disabled = 0,
    ReadOnlyRamPrefetch = 1,
    ReadOnlyODirect = 2,
};

inline constexpr const char* zen5_io_access_mode_name(Zen5IoAccessMode mode) noexcept {
    switch (mode) {
        case Zen5IoAccessMode::Disabled:
            return "disabled";
        case Zen5IoAccessMode::ReadOnlyRamPrefetch:
            return "ro_ram_prefetch";
        case Zen5IoAccessMode::ReadOnlyODirect:
            return "ro_o_direct";
    }
    return "disabled";
}

struct Zen5QuantSpec {
    Zen5ColdQuantFormat format = Zen5ColdQuantFormat::Iq3Xxs;
    double bits_per_weight = 3.0625;
    std::uint32_t block_weights = 256u;
    std::uint32_t block_bytes = 98u;
    // LUT / dequant scratch bytes needed per core in L2 (e.g., IQ3_XXS grid tables).
    std::uint32_t lut_scratch_bytes = 4096u;
    // Effective Zen 5 single-core AVX-512/VNNI/VBMI2 dequant+FMA throughput (GFLOP/s).
    double zen5_core_effective_gflops = 110.0;
    bool uses_avx512_vnni = true;
    bool uses_avx512_vbmi2 = true;
};

inline constexpr Zen5QuantSpec zen5_quant_spec(Zen5ColdQuantFormat fmt) noexcept {
    switch (fmt) {
        case Zen5ColdQuantFormat::Iq3Xxs:
            return Zen5QuantSpec{
                Zen5ColdQuantFormat::Iq3Xxs,
                3.0625,
                256u,
                98u,
                4096u,  // 4 KiB grid/sign LUT resident in L1/L2
                105.0,  // VBMI2 table permute + VNNI dot-product
                true,
                true,
            };
        case Zen5ColdQuantFormat::Q4K:
            return Zen5QuantSpec{
                Zen5ColdQuantFormat::Q4K,
                4.5,
                256u,
                144u,
                1024u,  // 1 KiB nibble mask / scale scratch
                145.0,  // native 512-bit AVX-512 VNNI vpdpbusd
                true,
                false,
            };
        case Zen5ColdQuantFormat::PleQ5_1:
            return Zen5QuantSpec{
                Zen5ColdQuantFormat::PleQ5_1,
                5.5,
                32u,
                24u,
                1024u,  // 1 KiB high-bit unpack scratch
                130.0,  // native 512-bit AVX-512 unpack + FMA
                true,
                false,
            };
    }
    return Zen5QuantSpec{};
}

namespace zen5_iq_detail {

inline constexpr std::uint64_t saturating_add_u64(std::uint64_t a, std::uint64_t b) noexcept {
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    if (a > max_v - b) {
        return max_v;
    }
    return a + b;
}

inline constexpr std::uint64_t saturating_mul_u64(std::uint64_t a, std::uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    if (a > max_v / b) {
        return max_v;
    }
    return a * b;
}

inline constexpr std::uint64_t ceil_div_u64(std::uint64_t num, std::uint64_t den) noexcept {
    if (den == 0ULL || num == 0ULL) {
        return 0ULL;
    }
    return 1ULL + ((num - 1ULL) / den);
}

inline constexpr std::uint64_t align_up_u64(std::uint64_t bytes, std::uint64_t alignment) noexcept {
    if (bytes == 0ULL || alignment <= 1ULL) {
        return bytes;
    }
    const std::uint64_t rem = bytes % alignment;
    if (rem == 0ULL) {
        return bytes;
    }
    const std::uint64_t add = alignment - rem;
    const std::uint64_t max_v = std::numeric_limits<std::uint64_t>::max();
    if (bytes > max_v - add) {
        return max_v - (max_v % alignment);
    }
    return bytes + add;
}

inline constexpr bool is_power_of_two_u32(std::uint32_t v) noexcept {
    return v != 0u && (v & (v - 1u)) == 0u;
}

inline constexpr bool is_finite_positive(double v) noexcept {
    return v > 0.0 && v <= std::numeric_limits<double>::max();
}

inline constexpr bool is_finite_nonneg(double v) noexcept {
    return v >= 0.0 && v <= std::numeric_limits<double>::max();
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

}  // namespace zen5_iq_detail

// Hardware profile for Zen 5 CPU co-execution.
struct Zen5CpuProfile {
    std::uint32_t physical_cores = 8u;
    std::uint32_t logical_threads = 16u;
    std::uint32_t ccd_count = 1u;
    bool use_smt = false;  // Zero-SMT eliminates L2 thrashing & AVX-512 port contention.
    bool has_native_avx512 = true;
    bool has_avx512_vnni = true;
    bool has_avx512_vbmi2 = true;
    std::uint64_t l2_bytes_per_core = 1ULL << 20;           // 1 MiB L2 / core
    std::uint64_t safe_l2_micro_tile_bytes = 512ULL << 10;  // <= 512 KiB / core micro-tile cap
    std::uint64_t l3_bytes_total = 32ULL << 20;             // 32 MiB shared L3 (single CCD)
    double ddr5_bandwidth_gbps = 75.0;                      // ~75 GB/s DDR5-5600
    double odirect_read_bandwidth_gbps = 5.5;               // Conservative read-only NVMe O_DIRECT
    double pcie_transfer_bandwidth_gbps = 22.0;             // PCIe Gen4 x16 effective D2H/H2D
    double sync_overhead_us = 12.0;                         // Residual sync / launch overhead
    std::uint32_t cache_line_bytes = 64u;                   // 64-byte cache line alignment
    std::uint32_t odirect_alignment_bytes = 4096u;          // 4 KiB O_DIRECT alignment
    std::uint32_t avx512_row_granularity = 16u;             // 16 FP32 lanes per 512-bit ZMM reg

    static constexpr Zen5CpuProfile ryzen7_9700x() noexcept {
        return Zen5CpuProfile{};
    }

    constexpr bool is_valid() const noexcept {
        if (physical_cores == 0u || logical_threads < physical_cores || ccd_count == 0u) {
            return false;
        }
        if (l2_bytes_per_core == 0ULL || safe_l2_micro_tile_bytes == 0ULL ||
            safe_l2_micro_tile_bytes > l2_bytes_per_core) {
            return false;
        }
        if (l3_bytes_total == 0ULL) {
            return false;
        }
        if (!zen5_iq_detail::is_power_of_two_u32(cache_line_bytes) || cache_line_bytes < 64u) {
            return false;
        }
        if (!zen5_iq_detail::is_power_of_two_u32(odirect_alignment_bytes) ||
            odirect_alignment_bytes < cache_line_bytes) {
            return false;
        }
        if (avx512_row_granularity == 0u) {
            return false;
        }
        if (!zen5_iq_detail::is_finite_positive(ddr5_bandwidth_gbps) ||
            !zen5_iq_detail::is_finite_positive(odirect_read_bandwidth_gbps) ||
            !zen5_iq_detail::is_finite_positive(pcie_transfer_bandwidth_gbps) ||
            !zen5_iq_detail::is_finite_nonneg(sync_overhead_us)) {
            return false;
        }
        return true;
    }

    constexpr std::uint64_t align_to_cache_line(std::uint64_t bytes) const noexcept {
        return zen5_iq_detail::align_up_u64(bytes, static_cast<std::uint64_t>(cache_line_bytes));
    }

    constexpr std::uint64_t align_to_odirect(std::uint64_t bytes) const noexcept {
        return zen5_iq_detail::align_up_u64(
            bytes, static_cast<std::uint64_t>(odirect_alignment_bytes));
    }
};

// Dual-stream physical core partition (Zero-SMT: 7 compute + 1 IO/prefetch on 9700X).
struct Zen5ThreadPartition {
    std::uint32_t total_active_threads = 0u;
    std::uint32_t stream_a_compute_cores = 0u;
    std::uint32_t stream_b_prefetch_cores = 0u;
    bool smt_enabled = false;
    bool single_ccd = true;
    std::vector<std::uint32_t> stream_a_core_ids;
    std::vector<std::uint32_t> stream_b_core_ids;

    bool is_zero_smt_valid(const Zen5CpuProfile& profile) const noexcept {
        if (smt_enabled) {
            return false;
        }
        if (total_active_threads > profile.physical_cores) {
            return false;
        }
        if (stream_a_compute_cores + stream_b_prefetch_cores != total_active_threads) {
            return false;
        }
        if (stream_a_core_ids.size() != stream_a_compute_cores ||
            stream_b_core_ids.size() != stream_b_prefetch_cores) {
            return false;
        }
        return total_active_threads > 0u;
    }
};

// Per-core L2-resident micro-tile layout for AVX-512/VNNI cold-expert dequant-GEMV.
struct Zen5L2MicroTilePlan {
    bool valid = false;
    Zen5ColdQuantFormat quant_format = Zen5ColdQuantFormat::Iq3Xxs;
    std::uint32_t rows_per_micro_tile = 0u;
    std::uint32_t micro_tiles_per_projection = 0u;
    std::uint64_t weight_bytes_per_row = 0ULL;
    std::uint64_t tile_weight_bytes = 0ULL;
    std::uint64_t activation_bytes = 0ULL;
    std::uint64_t output_tile_bytes = 0ULL;
    std::uint64_t lut_scratch_bytes = 0ULL;
    std::uint64_t per_core_working_set_bytes = 0ULL;
    std::uint64_t safe_l2_budget_bytes = 0ULL;
    std::uint64_t expert_total_weight_bytes = 0ULL;
    bool fits_in_safe_l2 = false;
    bool fits_aggregate_in_l3 = false;
};

// Single read-only prefetch descriptor issued by Stream B (Core 7) for Layer L+1.
struct Zen5PrefetchDescriptor {
    std::uint32_t target_layer_index = 0u;
    std::uint32_t expert_slot_index = 0u;
    Zen5IoAccessMode access_mode = Zen5IoAccessMode::Disabled;
    std::uint64_t aligned_offset_bytes = 0ULL;
    std::uint64_t aligned_read_bytes = 0ULL;
    std::uint64_t write_bytes = 0ULL;  // MUST ALWAYS BE 0 (0-SSD PASS invariant).
    bool is_read_only = true;          // MUST ALWAYS BE true.
};

// Aggregate Stream B prefetch plan for Layer L+1 predicted cold experts.
struct Zen5PrefetchPlan {
    std::uint32_t prefetch_core_id = 0u;
    bool has_dedicated_prefetch_core = false;
    Zen5IoAccessMode access_mode = Zen5IoAccessMode::Disabled;
    std::uint32_t predicted_next_layer_experts = 0u;
    std::uint64_t total_aligned_read_bytes = 0ULL;
    std::uint64_t total_write_bytes = 0ULL;  // MUST ALWAYS BE 0.
    bool zero_ssd_writes = true;             // Strict 0-SSD PASS invariant.
    double estimated_prefetch_time_us = 0.0;
    bool hides_behind_gpu_layer = true;
    std::vector<Zen5PrefetchDescriptor> descriptors;

    bool is_zero_ssd_pass() const noexcept {
        if (!zero_ssd_writes || total_write_bytes != 0ULL) {
            return false;
        }
        for (const auto& d : descriptors) {
            if (!d.is_read_only || d.write_bytes != 0ULL) {
                return false;
            }
        }
        return true;
    }
};

// Workload specification for a single MoE layer L co-executed on RX 7800 XT + Ryzen 7 9700X.
struct Zen5LayerWorkload {
    std::uint32_t layer_index = 0u;
    std::uint32_t hidden_dim = 4096u;
    std::uint32_t intermediate_dim = 1536u;
    std::uint32_t num_projections = 3u;  // SwiGLU: gate, up, down
    std::uint32_t batch_tokens = 1u;     // Decode GEMV default = 1
    std::uint32_t requested_cold_experts = 2u;
    std::uint32_t predicted_next_layer_cold_experts = 2u;
    Zen5ColdQuantFormat quant_format = Zen5ColdQuantFormat::Iq3Xxs;
    // RX 7800 XT execution window for hot experts + attention in layer L before residual sync.
    double rx7800xt_layer_time_us = 450.0;
    // True if Layer L+1 cold weights are already resident in DDR5 RAM (RAM prefetch);
    // False if staged from NVMe via read-only O_DIRECT.
    bool next_layer_in_ram = false;
    // Optional slack safety factor in (0, 1]; default 1.0 enforces exact zen5_time_us <= gpu_time.
    double slack_safety_factor = 1.0;
    // Optional base file offset (bytes) for Layer L+1 cold expert weight region.
    std::uint64_t next_layer_base_offset_bytes = 0ULL;
};

// Complete Zen5-DualStream-IQ execution plan for Layer L.
struct Zen5DualStreamPlan {
    bool valid = false;
    bool feature_enabled = false;
    Zen5CpuProfile profile = Zen5CpuProfile::ryzen7_9700x();
    Zen5ThreadPartition threads{};
    Zen5L2MicroTilePlan l2_tile{};
    Zen5PrefetchPlan prefetch{};

    std::uint32_t requested_cold_experts = 0u;
    std::uint32_t scheduled_cold_experts = 0u;
    std::uint32_t capped_out_experts = 0u;

    double rx7800xt_layer_time_us = 0.0;
    double per_expert_mem_time_us = 0.0;
    double per_expert_compute_time_us = 0.0;
    double per_expert_time_us = 0.0;
    double pcie_xfer_time_us = 0.0;
    double zen5_compute_time_us = 0.0;
    double gpu_overlap_slack_us = 0.0;     // rx7800xt_layer_time_us - zen5_compute_time_us (>= 0)
    double gpu_stall_us = 0.0;             // Guaranteed 0.0 when slack-capped
    double uncapped_zen5_time_us = 0.0;    // What naive uncapped offload would take
    double uncapped_gpu_stall_us = 0.0;    // Stall prevented by GPU overlap slack cap

    bool zero_gpu_stall() const noexcept {
        return std::isfinite(gpu_stall_us) && gpu_stall_us == 0.0 &&
               std::isfinite(zen5_compute_time_us) && std::isfinite(rx7800xt_layer_time_us) &&
               zen5_compute_time_us <= rx7800xt_layer_time_us + 1e-9;
    }

    bool is_zero_ssd_pass() const noexcept {
        return prefetch.is_zero_ssd_pass();
    }
};

class Zen5DualStreamIqPlanner {
public:
    explicit Zen5DualStreamIqPlanner(Zen5CpuProfile profile = Zen5CpuProfile::ryzen7_9700x()) noexcept
        : profile_(sanitize_profile(profile)) {}

    const Zen5CpuProfile& profile() const noexcept {
        return profile_;
    }

    // Build zero-SMT dual-stream physical core partition:
    //   Ryzen 7 9700X (8C/16T, single CCD): 7 compute cores (0..6) + 1 IO/prefetch core (7).
    Zen5ThreadPartition build_thread_partition() const {
        Zen5ThreadPartition part{};
        part.smt_enabled = false;  // Strictly enforce Zero-SMT to prevent L2/AVX-512 contention.
        part.single_ccd = (profile_.ccd_count == 1u);

        const std::uint32_t phys = profile_.physical_cores;
        if (phys == 0u) {
            return part;
        }
        part.total_active_threads = phys;
        if (phys == 1u) {
            part.stream_a_compute_cores = 1u;
            part.stream_b_prefetch_cores = 0u;
            part.stream_a_core_ids.push_back(0u);
        } else {
            part.stream_b_prefetch_cores = 1u;
            part.stream_a_compute_cores = phys - 1u;
            part.stream_a_core_ids.reserve(part.stream_a_compute_cores);
            for (std::uint32_t c = 0u; c < part.stream_a_compute_cores; ++c) {
                part.stream_a_core_ids.push_back(c);
            }
            part.stream_b_core_ids.push_back(phys - 1u);
        }
        return part;
    }

    // Compute L2-resident micro-tiling plan (strictly <= safe_l2_micro_tile_bytes per core).
    Zen5L2MicroTilePlan plan_l2_micro_tiling(std::uint32_t hidden_dim,
                                             std::uint32_t intermediate_dim,
                                             std::uint32_t num_projections,
                                             std::uint32_t batch_tokens,
                                             Zen5ColdQuantFormat fmt) const noexcept {
        Zen5L2MicroTilePlan plan{};
        plan.quant_format = fmt;
        plan.safe_l2_budget_bytes = profile_.safe_l2_micro_tile_bytes;

        if (!profile_.is_valid() || hidden_dim == 0u || intermediate_dim == 0u ||
            num_projections == 0u || batch_tokens == 0u) {
            return plan;
        }

        const Zen5QuantSpec spec = zen5_quant_spec(fmt);
        const std::uint64_t k_dim = static_cast<std::uint64_t>(std::max(hidden_dim, intermediate_dim));
        const std::uint64_t blocks_per_row =
            zen5_iq_detail::ceil_div_u64(k_dim, static_cast<std::uint64_t>(spec.block_weights));
        const std::uint64_t raw_row_bytes =
            zen5_iq_detail::saturating_mul_u64(blocks_per_row, static_cast<std::uint64_t>(spec.block_bytes));
        const std::uint64_t aligned_row_bytes = profile_.align_to_cache_line(raw_row_bytes);

        // Activation vector (FP32 = 4B/elem) + LUT scratch aligned to 64B cache line.
        const std::uint64_t act_elems =
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(batch_tokens), k_dim);
        const std::uint64_t act_bytes =
            profile_.align_to_cache_line(zen5_iq_detail::saturating_mul_u64(act_elems, 4ULL));
        const std::uint64_t lut_bytes =
            profile_.align_to_cache_line(static_cast<std::uint64_t>(spec.lut_scratch_bytes));
        const std::uint64_t fixed_overhead =
            zen5_iq_detail::saturating_add_u64(act_bytes, lut_bytes);

        const std::uint64_t out_bytes_per_row =
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(batch_tokens), 4ULL);
        const std::uint64_t per_row_footprint =
            zen5_iq_detail::saturating_add_u64(aligned_row_bytes, out_bytes_per_row);

        if (per_row_footprint == 0ULL) {
            return plan;
        }

        std::uint32_t rows_tile = 1u;
        if (fixed_overhead < profile_.safe_l2_micro_tile_bytes) {
            const std::uint64_t avail_for_rows = profile_.safe_l2_micro_tile_bytes - fixed_overhead;
            const std::uint64_t max_rows_u64 = avail_for_rows / per_row_footprint;
            const std::uint64_t clamped_rows =
                std::min<std::uint64_t>(max_rows_u64, static_cast<std::uint64_t>(intermediate_dim));
            if (clamped_rows >= static_cast<std::uint64_t>(profile_.avx512_row_granularity)) {
                // Snap down to AVX-512 16-row lane granularity.
                const std::uint64_t gran = static_cast<std::uint64_t>(profile_.avx512_row_granularity);
                rows_tile = static_cast<std::uint32_t>((clamped_rows / gran) * gran);
            } else if (clamped_rows >= 1ULL) {
                rows_tile = static_cast<std::uint32_t>(clamped_rows);
            } else {
                rows_tile = 1u;
            }
        } else {
            // Even if activation alone is huge, keep minimal 1-row tile and mark fits_in_safe_l2 = false.
            rows_tile = 1u;
        }

        const std::uint64_t tile_w_bytes = profile_.align_to_cache_line(
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(rows_tile), aligned_row_bytes));
        const std::uint64_t tile_out_bytes = profile_.align_to_cache_line(
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(rows_tile), out_bytes_per_row));
        const std::uint64_t working_set = zen5_iq_detail::saturating_add_u64(
            fixed_overhead, zen5_iq_detail::saturating_add_u64(tile_w_bytes, tile_out_bytes));

        // If rounding tile_w_bytes/tile_out_bytes pushed working_set slightly over budget, step down.
        if (working_set > profile_.safe_l2_micro_tile_bytes && rows_tile > 1u) {
            const std::uint32_t step =
                (rows_tile > profile_.avx512_row_granularity) ? profile_.avx512_row_granularity : 1u;
            rows_tile = (rows_tile > step) ? (rows_tile - step) : 1u;
        }

        const std::uint64_t final_tile_w_bytes = profile_.align_to_cache_line(
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(rows_tile), aligned_row_bytes));
        const std::uint64_t final_tile_out_bytes = profile_.align_to_cache_line(
            zen5_iq_detail::saturating_mul_u64(static_cast<std::uint64_t>(rows_tile), out_bytes_per_row));
        const std::uint64_t final_working_set = zen5_iq_detail::saturating_add_u64(
            fixed_overhead,
            zen5_iq_detail::saturating_add_u64(final_tile_w_bytes, final_tile_out_bytes));

        // Total weight bytes for one complete cold expert across all projections.
        // For SwiGLU (3 projections): gate (I x H), up (I x H), down (H x I) -> 3 * I * H weights.
        const std::uint64_t weights_per_proj = zen5_iq_detail::saturating_mul_u64(
            static_cast<std::uint64_t>(hidden_dim), static_cast<std::uint64_t>(intermediate_dim));
        const std::uint64_t blocks_per_proj = zen5_iq_detail::ceil_div_u64(
            weights_per_proj, static_cast<std::uint64_t>(spec.block_weights));
        const std::uint64_t bytes_per_proj = profile_.align_to_cache_line(
            zen5_iq_detail::saturating_mul_u64(blocks_per_proj, static_cast<std::uint64_t>(spec.block_bytes)));
        const std::uint64_t expert_bytes = zen5_iq_detail::saturating_mul_u64(
            bytes_per_proj, static_cast<std::uint64_t>(num_projections));

        const std::uint64_t tiles_per_proj_u64 = zen5_iq_detail::ceil_div_u64(
            static_cast<std::uint64_t>(intermediate_dim), static_cast<std::uint64_t>(rows_tile));
        const std::uint32_t tiles_per_proj =
            (tiles_per_proj_u64 > std::numeric_limits<std::uint32_t>::max())
                ? std::numeric_limits<std::uint32_t>::max()
                : static_cast<std::uint32_t>(tiles_per_proj_u64);

        const std::uint32_t compute_cores =
            (profile_.physical_cores > 1u) ? (profile_.physical_cores - 1u) : 1u;
        const std::uint64_t agg_working_set = zen5_iq_detail::saturating_mul_u64(
            final_working_set, static_cast<std::uint64_t>(compute_cores));

        plan.valid = true;
        plan.rows_per_micro_tile = rows_tile;
        plan.micro_tiles_per_projection = tiles_per_proj;
        plan.weight_bytes_per_row = aligned_row_bytes;
        plan.tile_weight_bytes = final_tile_w_bytes;
        plan.activation_bytes = act_bytes;
        plan.output_tile_bytes = final_tile_out_bytes;
        plan.lut_scratch_bytes = lut_bytes;
        plan.per_core_working_set_bytes = final_working_set;
        plan.expert_total_weight_bytes = expert_bytes;
        plan.fits_in_safe_l2 = (final_working_set <= profile_.safe_l2_micro_tile_bytes);
        plan.fits_aggregate_in_l3 = (agg_working_set <= profile_.l3_bytes_total);
        return plan;
    }

    // Plan complete dual-stream execution + GPU overlap slack cap for Layer L.
    Zen5DualStreamPlan plan_layer(const Zen5LayerWorkload& workload) const {
        Zen5DualStreamPlan plan{};
        plan.feature_enabled = zen5_dualstream_iq_enabled();
        plan.profile = profile_;
        plan.threads = build_thread_partition();
        plan.requested_cold_experts = workload.requested_cold_experts;

        // Sanitize GPU layer budget (NaN/Inf/negative -> 0.0 -> zero CPU offload, zero stall).
        const double raw_gpu_us = workload.rx7800xt_layer_time_us;
        const bool gpu_time_valid = std::isfinite(raw_gpu_us) && raw_gpu_us >= 0.0;
        plan.rx7800xt_layer_time_us = gpu_time_valid ? raw_gpu_us : 0.0;

        // Validate dimensions and profile.
        if (!profile_.is_valid() || !gpu_time_valid ||
            workload.hidden_dim == 0u || workload.intermediate_dim == 0u ||
            workload.num_projections == 0u || workload.batch_tokens == 0u) {
            plan.valid = false;
            plan.scheduled_cold_experts = 0u;
            plan.capped_out_experts = workload.requested_cold_experts;
            plan.zen5_compute_time_us = 0.0;
            plan.gpu_overlap_slack_us = plan.rx7800xt_layer_time_us;
            plan.gpu_stall_us = 0.0;
            plan.prefetch.zero_ssd_writes = true;
            plan.prefetch.total_write_bytes = 0ULL;
            plan.prefetch.access_mode = Zen5IoAccessMode::Disabled;
            return plan;
        }

        plan.l2_tile = plan_l2_micro_tiling(
            workload.hidden_dim,
            workload.intermediate_dim,
            workload.num_projections,
            workload.batch_tokens,
            workload.quant_format);

        if (!plan.l2_tile.valid) {
            plan.valid = false;
            plan.capped_out_experts = workload.requested_cold_experts;
            return plan;
        }

        // Plan Stream B (Core 7) read-only prefetch for Layer L+1 predicted cold experts.
        plan.prefetch = build_prefetch_plan(workload, plan.threads, plan.l2_tile, plan.rx7800xt_layer_time_us);

        // Compute Stream A (7 physical cores) effective DDR5 bandwidth.
        // If Stream B is prefetching from RAM concurrently, reserve 1/8 of DDR5 BW for Stream B
        // so Stream A's latency estimate never under-predicts contention.
        double effective_ddr5_gbps = profile_.ddr5_bandwidth_gbps;
        if (plan.prefetch.predicted_next_layer_experts > 0u &&
            plan.prefetch.access_mode == Zen5IoAccessMode::ReadOnlyRamPrefetch) {
            effective_ddr5_gbps *= 0.875;
        }
        // If micro-tile exceeded safe L2 cap, apply an L2-spill penalty (0.65x effective BW).
        if (!plan.l2_tile.fits_in_safe_l2) {
            effective_ddr5_gbps *= 0.65;
        }

        // Roofline model for 1 cold expert on Stream A (7 physical cores, AVX-512/VNNI/VBMI2).
        // Units: GB/s == 1000 bytes/us; GFLOP/s == 1000 FLOPs/us.
        const double expert_bytes_d = static_cast<double>(plan.l2_tile.expert_total_weight_bytes);
        const double mem_time_us = expert_bytes_d / (effective_ddr5_gbps * 1000.0);

        const Zen5QuantSpec spec = zen5_quant_spec(workload.quant_format);
        // 2 FLOPs per MAC (multiply + add) across batch_tokens * num_projections * hidden * intermediate.
        const double total_flops = 2.0 *
            static_cast<double>(workload.batch_tokens) *
            static_cast<double>(workload.num_projections) *
            static_cast<double>(workload.hidden_dim) *
            static_cast<double>(workload.intermediate_dim);
        const double stream_a_gflops =
            static_cast<double>(plan.threads.stream_a_compute_cores) * spec.zen5_core_effective_gflops;
        const double compute_time_us =
            (stream_a_gflops > 0.0) ? (total_flops / (stream_a_gflops * 1000.0)) : 0.0;

        plan.per_expert_mem_time_us = zen5_iq_detail::sanitize_nonneg(mem_time_us);
        plan.per_expert_compute_time_us = zen5_iq_detail::sanitize_nonneg(compute_time_us);
        plan.per_expert_time_us = std::max(plan.per_expert_mem_time_us, plan.per_expert_compute_time_us);

        // Activation D2H + output H2D PCIe transfer (2 * batch_tokens * hidden_dim * 2B BF16/FP16).
        const std::uint64_t pcie_bytes = zen5_iq_detail::saturating_mul_u64(
            4ULL,
            zen5_iq_detail::saturating_mul_u64(
                static_cast<std::uint64_t>(workload.batch_tokens),
                static_cast<std::uint64_t>(workload.hidden_dim)));
        const double pcie_us = static_cast<double>(pcie_bytes) /
            (profile_.pcie_transfer_bandwidth_gbps * 1000.0);
        plan.pcie_xfer_time_us = zen5_iq_detail::sanitize_nonneg(pcie_us);

        // Slack safety factor clamped to (0.0, 1.0].
        const double safety_factor =
            (std::isfinite(workload.slack_safety_factor) &&
             workload.slack_safety_factor > 0.0 &&
             workload.slack_safety_factor <= 1.0)
                ? workload.slack_safety_factor
                : 1.0;
        const double effective_gpu_budget_us = plan.rx7800xt_layer_time_us * safety_factor;

        const auto estimate_zen5_us = [&](std::uint32_t k) -> double {
            if (k == 0u) {
                return 0.0;
            }
            return profile_.sync_overhead_us + plan.pcie_xfer_time_us +
                   static_cast<double>(k) * plan.per_expert_time_us;
        };

        // Uncapped telemetry (for comparison against naive offloading).
        plan.uncapped_zen5_time_us = estimate_zen5_us(workload.requested_cold_experts);
        plan.uncapped_gpu_stall_us =
            std::max(0.0, plan.uncapped_zen5_time_us - plan.rx7800xt_layer_time_us);

        // Exact GPU Overlap Slack Cap: choose largest k <= requested_cold_experts
        // such that estimate_zen5_us(k) <= effective_gpu_budget_us.
        std::uint32_t max_fitting = 0u;
        const double base_overhead_us = profile_.sync_overhead_us + plan.pcie_xfer_time_us;
        if (workload.requested_cold_experts > 0u && base_overhead_us <= effective_gpu_budget_us) {
            if (plan.per_expert_time_us <= 0.0) {
                max_fitting = workload.requested_cold_experts;
            } else {
                const double remaining_us = effective_gpu_budget_us - base_overhead_us;
                const double raw_k = std::floor(remaining_us / plan.per_expert_time_us);
                if (std::isfinite(raw_k) && raw_k >= 0.0) {
                    const double clamped_k = std::min<double>(
                        raw_k, static_cast<double>(workload.requested_cold_experts));
                    max_fitting = static_cast<std::uint32_t>(clamped_k);
                    // Guard against floating-point boundary overshoot.
                    while (max_fitting > 0u &&
                           estimate_zen5_us(max_fitting) > effective_gpu_budget_us) {
                        --max_fitting;
                    }
                }
            }
        }

        plan.scheduled_cold_experts = max_fitting;
        plan.capped_out_experts = workload.requested_cold_experts - max_fitting;
        plan.zen5_compute_time_us = estimate_zen5_us(plan.scheduled_cold_experts);
        plan.gpu_overlap_slack_us =
            std::max(0.0, plan.rx7800xt_layer_time_us - plan.zen5_compute_time_us);
        plan.gpu_stall_us = 0.0;
        plan.valid = true;
        return plan;
    }

    // Convenience helper: returns a valid inactive plan (0 CPU offload, 0 SSD writes)
    // when STRATA_ZEN5_DUALSTREAM_IQ is OFF, or the full DualStream plan when ON.
    Zen5DualStreamPlan plan_layer_if_enabled(const Zen5LayerWorkload& workload) const {
        if (!zen5_dualstream_iq_enabled()) {
            Zen5DualStreamPlan inactive{};
            inactive.valid = true;
            inactive.feature_enabled = false;
            inactive.profile = profile_;
            inactive.threads = build_thread_partition();
            inactive.requested_cold_experts = workload.requested_cold_experts;
            inactive.scheduled_cold_experts = 0u;
            inactive.capped_out_experts = workload.requested_cold_experts;
            inactive.rx7800xt_layer_time_us =
                zen5_iq_detail::sanitize_nonneg(workload.rx7800xt_layer_time_us);
            inactive.gpu_overlap_slack_us = inactive.rx7800xt_layer_time_us;
            inactive.gpu_stall_us = 0.0;
            inactive.prefetch.zero_ssd_writes = true;
            inactive.prefetch.total_write_bytes = 0ULL;
            inactive.prefetch.access_mode = Zen5IoAccessMode::Disabled;
            return inactive;
        }
        return plan_layer(workload);
    }

private:
    Zen5CpuProfile profile_;

    static Zen5CpuProfile sanitize_profile(Zen5CpuProfile p) noexcept {
        // Force Zero-SMT invariant on Zen 5 dual-stream planner.
        p.use_smt = false;
        if (!std::isfinite(p.ddr5_bandwidth_gbps) || p.ddr5_bandwidth_gbps <= 0.0) {
            p.ddr5_bandwidth_gbps = 75.0;
        }
        if (!std::isfinite(p.odirect_read_bandwidth_gbps) || p.odirect_read_bandwidth_gbps <= 0.0) {
            p.odirect_read_bandwidth_gbps = 5.5;
        }
        if (!std::isfinite(p.pcie_transfer_bandwidth_gbps) || p.pcie_transfer_bandwidth_gbps <= 0.0) {
            p.pcie_transfer_bandwidth_gbps = 22.0;
        }
        if (!std::isfinite(p.sync_overhead_us) || p.sync_overhead_us < 0.0) {
            p.sync_overhead_us = 12.0;
        }
        return p;
    }

    Zen5PrefetchPlan build_prefetch_plan(const Zen5LayerWorkload& workload,
                                         const Zen5ThreadPartition& threads,
                                         const Zen5L2MicroTilePlan& tile,
                                         double gpu_layer_time_us) const {
        Zen5PrefetchPlan pf{};
        pf.zero_ssd_writes = true;
        pf.total_write_bytes = 0ULL;
        pf.has_dedicated_prefetch_core = (threads.stream_b_prefetch_cores > 0u);
        pf.prefetch_core_id =
            pf.has_dedicated_prefetch_core ? threads.stream_b_core_ids[0] : 0u;
        pf.predicted_next_layer_experts = workload.predicted_next_layer_cold_experts;

        if (workload.predicted_next_layer_cold_experts == 0u ||
            tile.expert_total_weight_bytes == 0ULL) {
            pf.access_mode = Zen5IoAccessMode::Disabled;
            pf.estimated_prefetch_time_us = 0.0;
            pf.hides_behind_gpu_layer = true;
            return pf;
        }

        pf.access_mode = workload.next_layer_in_ram
                             ? Zen5IoAccessMode::ReadOnlyRamPrefetch
                             : Zen5IoAccessMode::ReadOnlyODirect;

        const std::uint64_t per_expert_aligned =
            (pf.access_mode == Zen5IoAccessMode::ReadOnlyODirect)
                ? profile_.align_to_odirect(tile.expert_total_weight_bytes)
                : profile_.align_to_cache_line(tile.expert_total_weight_bytes);

        const std::uint64_t base_offset =
            (pf.access_mode == Zen5IoAccessMode::ReadOnlyODirect)
                ? profile_.align_to_odirect(workload.next_layer_base_offset_bytes)
                : profile_.align_to_cache_line(workload.next_layer_base_offset_bytes);

        // Cap descriptor allocation for safety against absurdly huge counts.
        constexpr std::uint32_t kMaxDescriptorCount = 1024u;
        const std::uint32_t desc_count =
            std::min(workload.predicted_next_layer_cold_experts, kMaxDescriptorCount);
        pf.descriptors.reserve(desc_count);

        const std::uint32_t next_layer =
            (workload.layer_index < std::numeric_limits<std::uint32_t>::max())
                ? (workload.layer_index + 1u)
                : workload.layer_index;

        const std::uint64_t align_bytes =
            (pf.access_mode == Zen5IoAccessMode::ReadOnlyODirect)
                ? static_cast<std::uint64_t>(profile_.odirect_alignment_bytes)
                : static_cast<std::uint64_t>(profile_.cache_line_bytes);
        const std::uint64_t max_u64 = std::numeric_limits<std::uint64_t>::max();
        const std::uint64_t max_aligned_offset =
            (align_bytes > 1ULL) ? (max_u64 - (max_u64 % align_bytes)) : max_u64;

        std::uint64_t cursor = base_offset;
        for (std::uint32_t i = 0u; i < desc_count; ++i) {
            Zen5PrefetchDescriptor desc{};
            desc.target_layer_index = next_layer;
            desc.expert_slot_index = i;
            desc.access_mode = pf.access_mode;
            desc.aligned_offset_bytes = cursor;
            desc.aligned_read_bytes = per_expert_aligned;
            desc.write_bytes = 0ULL;
            desc.is_read_only = true;
            pf.descriptors.push_back(desc);
            if (cursor > max_aligned_offset - per_expert_aligned) {
                cursor = max_aligned_offset;
            } else {
                cursor += per_expert_aligned;
            }
        }

        pf.total_aligned_read_bytes = zen5_iq_detail::saturating_mul_u64(
            per_expert_aligned,
            static_cast<std::uint64_t>(workload.predicted_next_layer_cold_experts));

        const double bw_gbps = (pf.access_mode == Zen5IoAccessMode::ReadOnlyODirect)
                                   ? profile_.odirect_read_bandwidth_gbps
                                   : (profile_.ddr5_bandwidth_gbps * 0.125);
        pf.estimated_prefetch_time_us =
            static_cast<double>(pf.total_aligned_read_bytes) / (bw_gbps * 1000.0);
        pf.hides_behind_gpu_layer = (pf.estimated_prefetch_time_us <= gpu_layer_time_us);
        return pf;
    }
};

}  // namespace strata::core
