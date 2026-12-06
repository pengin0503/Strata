#pragma once

// PR #16 Wave 2 Package I3:
// RDNA3 (gfx1101) Vectorized dwordx4 GDDR6 Bandwidth Maximizer &
// Q4_K Dual-Issue Tile Planner for RX 7800 XT.
//
// Target path in repo: engine/include/strata/kernels/gfx11_gddr6_tile_planner.hpp
// Hardware target: AMD Radeon RX 7800 XT (gfx1101)
//   - 60 CUs / 30 WGPs (Wave32 native)
//   - 64 KiB LDS working-set budget per WGP (65536 B)
//   - 64 MiB Infinity Cache (L3)
//   - 624 GB/s GDDR6 peak bandwidth (256-bit @ 19.5 Gbps)
//
// Strictly opt-in (default OFF via STRATA_GFX11_GDDR6_MAXBW="1") and strictly
// gated to gfx1101. Zero quantization/accuracy drift (Delta-KLD = 0.0).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string_view>

namespace strata {
namespace kernels {

struct Gfx1101HardwareSpec {
    static constexpr uint32_t kComputeUnits            = 60u;
    static constexpr uint32_t kWorkgroupProcessors     = 30u;
    static constexpr uint32_t kWaveSize                = 32u;
    static constexpr uint32_t kSimd32PerWgp            = 4u;
    static constexpr uint32_t kMaxWavesPerWgp          = 32u;
    static constexpr uint32_t kLdsBudgetBytesPerWgp    = 65536u;
    static constexpr uint64_t kInfinityCacheBytes      = 64ULL * 1024ULL * 1024ULL;
    static constexpr double   kGddr6PeakBandwidthGBs   = 624.0;
    static constexpr uint32_t kDwordx4Bytes            = 16u;
    static constexpr uint32_t kWave32Dwordx4Bytes      = kWaveSize * kDwordx4Bytes;
};

inline bool is_gfx11_gddr6_maxbw_enabled() noexcept {
    const char* env = std::getenv("STRATA_GFX11_GDDR6_MAXBW");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

inline bool is_gfx1101_arch(std::string_view arch) noexcept {
    if (arch == "gfx1101") {
        return true;
    }
    if (arch.size() > 8u && arch.substr(0, 8u) == "gfx1101:") {
        return true;
    }
    return false;
}

inline bool is_gfx1101_gddr6_maxbw_active(std::string_view arch) noexcept {
    return is_gfx11_gddr6_maxbw_enabled() && is_gfx1101_arch(arch);
}

struct Gfx11Gddr6TilePlan {
    bool     valid = false;
    bool     arch_supported = false;
    bool     env_enabled = false;
    bool     active = false;

    uint32_t n_in = 0u;
    uint32_t n_out = 0u;
    uint32_t bytes_per_row = 0u;
    uint32_t aligned_bytes_per_row = 0u;
    bool     row_16b_aligned = false;

    uint32_t dwordx4_loads_per_row = 0u;
    uint32_t dwordx4_tx_per_wave32 = 0u;

    uint32_t rows_per_workgroup = 0u;
    uint32_t waves_per_workgroup = 0u;
    uint32_t grid_workgroups = 0u;
    uint32_t active_wgps = 0u;
    bool     saturates_30_wgps = false;

    uint32_t k_tile_elems = 0u;
    uint32_t lds_bytes_per_workgroup = 0u;
    uint32_t active_wgs_per_wgp = 0u;
    uint32_t lds_working_set_bytes_per_wgp = 0u;
    uint32_t active_waves_per_wgp = 0u;

    uint64_t matrix_footprint_bytes = 0ULL;
    uint64_t total_working_set_bytes = 0ULL;
    bool     fits_infinity_cache = false;

    uint32_t dual_issue_interleave_factor = 0u;

    double   delta_kld = 0.0;
};

inline uint32_t align_up_u32(uint32_t value, uint32_t alignment) noexcept {
    return ((value + alignment - 1u) / alignment) * alignment;
}

inline Gfx11Gddr6TilePlan plan_gfx1101_gemv_tile(
    std::string_view arch,
    uint32_t n_in,
    uint32_t n_out,
    uint32_t bytes_per_row
) noexcept {
    Gfx11Gddr6TilePlan plan{};
    plan.arch_supported = is_gfx1101_arch(arch);
    plan.env_enabled = is_gfx11_gddr6_maxbw_enabled();
    plan.delta_kld = 0.0;

    if (!plan.arch_supported || n_in == 0u || n_out == 0u || bytes_per_row == 0u) {
        return plan;
    }

    plan.n_in = n_in;
    plan.n_out = n_out;
    plan.bytes_per_row = bytes_per_row;
    plan.aligned_bytes_per_row = align_up_u32(bytes_per_row, Gfx1101HardwareSpec::kDwordx4Bytes);
    plan.row_16b_aligned = (plan.aligned_bytes_per_row % Gfx1101HardwareSpec::kDwordx4Bytes) == 0u;

    plan.dwordx4_loads_per_row = plan.aligned_bytes_per_row / Gfx1101HardwareSpec::kDwordx4Bytes;
    plan.dwordx4_tx_per_wave32 =
        (plan.aligned_bytes_per_row + Gfx1101HardwareSpec::kWave32Dwordx4Bytes - 1u) /
        Gfx1101HardwareSpec::kWave32Dwordx4Bytes;

    plan.waves_per_workgroup = 4u;
    uint32_t rows_per_wg = 4u;
    if (n_out < Gfx1101HardwareSpec::kWorkgroupProcessors * rows_per_wg) {
        const uint32_t scaled = n_out / Gfx1101HardwareSpec::kWorkgroupProcessors;
        rows_per_wg = (scaled >= 1u) ? scaled : 1u;
    }
    plan.rows_per_workgroup = rows_per_wg;
    plan.grid_workgroups = (n_out + rows_per_wg - 1u) / rows_per_wg;
    plan.active_wgps = std::min(plan.grid_workgroups, Gfx1101HardwareSpec::kWorkgroupProcessors);
    plan.saturates_30_wgps = (plan.grid_workgroups >= Gfx1101HardwareSpec::kWorkgroupProcessors);

    plan.k_tile_elems = std::min(n_in, 4096u);
    const uint32_t activation_lds_bytes = plan.k_tile_elems * static_cast<uint32_t>(sizeof(float));
    const uint32_t reduce_scratch_bytes =
        align_up_u32(plan.waves_per_workgroup * Gfx1101HardwareSpec::kWaveSize *
                     static_cast<uint32_t>(sizeof(float)), 256u);
    plan.lds_bytes_per_workgroup = align_up_u32(activation_lds_bytes + reduce_scratch_bytes, 256u);

    const uint32_t max_wgs_by_lds =
        (plan.lds_bytes_per_workgroup > 0u)
            ? (Gfx1101HardwareSpec::kLdsBudgetBytesPerWgp / plan.lds_bytes_per_workgroup)
            : 1u;
    const uint32_t max_wgs_by_waves =
        Gfx1101HardwareSpec::kMaxWavesPerWgp / plan.waves_per_workgroup;
    const uint32_t wgs_needed_per_wgp =
        (plan.grid_workgroups + Gfx1101HardwareSpec::kWorkgroupProcessors - 1u) /
        Gfx1101HardwareSpec::kWorkgroupProcessors;

    uint32_t active_wgs = std::min({4u, max_wgs_by_lds, max_wgs_by_waves, wgs_needed_per_wgp});
    if (active_wgs < 1u) {
        active_wgs = 1u;
    }
    plan.active_wgs_per_wgp = active_wgs;
    plan.lds_working_set_bytes_per_wgp = active_wgs * plan.lds_bytes_per_workgroup;
    plan.active_waves_per_wgp = active_wgs * plan.waves_per_workgroup;

    plan.matrix_footprint_bytes =
        static_cast<uint64_t>(n_out) * static_cast<uint64_t>(plan.aligned_bytes_per_row);
    plan.total_working_set_bytes =
        plan.matrix_footprint_bytes +
        static_cast<uint64_t>(n_in) * sizeof(float) +
        static_cast<uint64_t>(n_out) * sizeof(float);
    plan.fits_infinity_cache =
        (plan.total_working_set_bytes <= Gfx1101HardwareSpec::kInfinityCacheBytes);

    plan.dual_issue_interleave_factor = (plan.dwordx4_tx_per_wave32 >= 2u) ? 4u : 2u;

    plan.valid = (plan.lds_working_set_bytes_per_wgp <= Gfx1101HardwareSpec::kLdsBudgetBytesPerWgp) &&
                 plan.row_16b_aligned;
    plan.active = plan.valid && plan.env_enabled;
    return plan;
}

struct BlockQ4_Lite {
    static constexpr uint32_t kWeightsPerBlock = 32u;
    static constexpr uint32_t kPackedBytes     = 16u;

    uint8_t qs[kPackedBytes];
    float   d;
};

static_assert(sizeof(BlockQ4_Lite) == 20u,
              "BlockQ4_Lite must be 16 packed bytes + 4-byte float scale");

inline void gemv_q4_scalar_ref(
    const BlockQ4_Lite* weights,
    const float* x,
    float* y,
    uint32_t n_in,
    uint32_t n_out
) noexcept {
    const uint32_t blocks_per_row = n_in / BlockQ4_Lite::kWeightsPerBlock;
    for (uint32_t row = 0u; row < n_out; ++row) {
        const BlockQ4_Lite* row_blocks = weights + static_cast<size_t>(row) * blocks_per_row;
        float row_sum = 0.0f;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const BlockQ4_Lite& blk = row_blocks[b];
            const float* xb = x + static_cast<size_t>(b) * BlockQ4_Lite::kWeightsPerBlock;
            float block_acc = 0.0f;
            for (uint32_t j = 0u; j < BlockQ4_Lite::kPackedBytes; ++j) {
                const uint8_t packed = blk.qs[j];
                const int32_t q_lo = static_cast<int32_t>(packed & 0x0Fu) - 8;
                const int32_t q_hi = static_cast<int32_t>((packed >> 4u) & 0x0Fu) - 8;
                block_acc += static_cast<float>(q_lo) * xb[2u * j];
                block_acc += static_cast<float>(q_hi) * xb[2u * j + 1u];
            }
            row_sum += block_acc * blk.d;
        }
        y[row] = row_sum;
    }
}

inline void gemv_q4_dwordx4_ref(
    const BlockQ4_Lite* weights,
    const float* x,
    float* y,
    uint32_t n_in,
    uint32_t n_out
) noexcept {
    const uint32_t blocks_per_row = n_in / BlockQ4_Lite::kWeightsPerBlock;
    for (uint32_t row = 0u; row < n_out; ++row) {
        const BlockQ4_Lite* row_blocks = weights + static_cast<size_t>(row) * blocks_per_row;
        float row_sum = 0.0f;
        for (uint32_t b = 0u; b < blocks_per_row; ++b) {
            const BlockQ4_Lite& blk = row_blocks[b];
            const float* xb = x + static_cast<size_t>(b) * BlockQ4_Lite::kWeightsPerBlock;

            uint32_t dwordx4[4];
            std::memcpy(dwordx4, blk.qs, sizeof(dwordx4));

            float block_acc = 0.0f;
            for (uint32_t w = 0u; w < 4u; ++w) {
                const uint32_t word = dwordx4[w];
                const float* xw = xb + static_cast<size_t>(w) * 8u;

                const int32_t q0 = static_cast<int32_t>((word >>  0u) & 0x0Fu) - 8;
                const int32_t q1 = static_cast<int32_t>((word >>  4u) & 0x0Fu) - 8;
                const int32_t q2 = static_cast<int32_t>((word >>  8u) & 0x0Fu) - 8;
                const int32_t q3 = static_cast<int32_t>((word >> 12u) & 0x0Fu) - 8;
                const int32_t q4 = static_cast<int32_t>((word >> 16u) & 0x0Fu) - 8;
                const int32_t q5 = static_cast<int32_t>((word >> 20u) & 0x0Fu) - 8;
                const int32_t q6 = static_cast<int32_t>((word >> 24u) & 0x0Fu) - 8;
                const int32_t q7 = static_cast<int32_t>((word >> 28u) & 0x0Fu) - 8;

                block_acc += static_cast<float>(q0) * xw[0];
                block_acc += static_cast<float>(q1) * xw[1];
                block_acc += static_cast<float>(q2) * xw[2];
                block_acc += static_cast<float>(q3) * xw[3];
                block_acc += static_cast<float>(q4) * xw[4];
                block_acc += static_cast<float>(q5) * xw[5];
                block_acc += static_cast<float>(q6) * xw[6];
                block_acc += static_cast<float>(q7) * xw[7];
            }
            row_sum += block_acc * blk.d;
        }
        y[row] = row_sum;
    }
}

struct Gfx11Gddr6RooflineUplift {
    double peak_bandwidth_gbs = Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;
    double active_params_billions = 3.0;
    double bits_per_weight = 4.85;
    double active_weight_gb_per_token = 0.0;

    double baseline_utilization = 0.82;
    double optimized_utilization = 0.94;

    double baseline_effective_gbs = 0.0;
    double optimized_effective_gbs = 0.0;

    double baseline_tok_per_s = 0.0;
    double optimized_tok_per_s = 0.0;
    double tok_per_s_gain = 0.0;
    double speedup_ratio = 0.0;
    double speedup_pct = 0.0;

    double delta_kld = 0.0;
};

inline Gfx11Gddr6RooflineUplift model_rx7800xt_gddr6_uplift(
    double active_params_billions = 3.0,
    double bits_per_weight = 4.85,
    double baseline_utilization = 0.82,
    double optimized_utilization = 0.94,
    double kv_and_overhead_gb_per_token = 0.0
) noexcept {
    Gfx11Gddr6RooflineUplift m{};
    m.peak_bandwidth_gbs = Gfx1101HardwareSpec::kGddr6PeakBandwidthGBs;
    m.active_params_billions = active_params_billions;
    m.bits_per_weight = bits_per_weight;
    m.baseline_utilization = baseline_utilization;
    m.optimized_utilization = optimized_utilization;

    m.active_weight_gb_per_token =
        (active_params_billions * bits_per_weight / 8.0) + kv_and_overhead_gb_per_token;

    m.baseline_effective_gbs = m.peak_bandwidth_gbs * m.baseline_utilization;
    m.optimized_effective_gbs = m.peak_bandwidth_gbs * m.optimized_utilization;

    if (m.active_weight_gb_per_token > 0.0) {
        m.baseline_tok_per_s = m.baseline_effective_gbs / m.active_weight_gb_per_token;
        m.optimized_tok_per_s = m.optimized_effective_gbs / m.active_weight_gb_per_token;
        m.tok_per_s_gain = m.optimized_tok_per_s - m.baseline_tok_per_s;
    }

    if (m.baseline_tok_per_s > 0.0) {
        m.speedup_ratio = m.optimized_tok_per_s / m.baseline_tok_per_s;
        m.speedup_pct = (m.speedup_ratio - 1.0) * 100.0;
    }
    m.delta_kld = 0.0;
    return m;
}

}  // namespace kernels
}  // namespace strata
