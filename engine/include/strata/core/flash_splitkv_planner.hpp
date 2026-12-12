// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/flash_splitkv_planner.hpp
//
// FlashDecoding / FlashAttention-3 / FlashInfer dynamic Split-KV work
// partitioner with wave-quantization tail-effect avoidance and numerically
// stable log-sum-exp partial-result combiner.
//
// Dual-vendor host-side planner supporting both:
//   - AMD RX 7800 XT (gfx1101: 60 CUs, Wave32, 64 MiB Infinity Cache, 64 KiB LDS, 624 GB/s)
//   - NVIDIA RTX 3060 (sm_86: 28 SMs, Warp32, 3 MiB L2, 48/99 KiB smem, 360 GB/s)
//   - Generic runtime device-property fallback
//
// Hard invariants:
//   - 100% host-safe C++20 header-only (no device-only architecture macros).
//   - FP8 KV cache is strictly forbidden (STRATA_KV_FP8 == 0).
//   - Dynamic env toggle STRATA_FLASH_SPLITKV_PLANNER (default OFF, never cached).
#pragma once

#ifndef STRATA_KV_FP8
#define STRATA_KV_FP8 0
#endif
static_assert(STRATA_KV_FP8 == 0, "STRATA_KV_FP8 must be 0: FP8 KV cache is strictly forbidden.");

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace strata::core {

inline constexpr bool kFlashSplitKvFp8Supported = false;

// Dynamic runtime environment toggle: reads STRATA_FLASH_SPLITKV_PLANNER on
// every invocation (never static-const cached). Defaults to OFF (false).
inline bool flash_splitkv_planner_enabled() noexcept {
    const char* raw = std::getenv("STRATA_FLASH_SPLITKV_PLANNER");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    // Trim leading whitespace
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    // Case-insensitive match for truthy values: "1", "true", "on", "yes"
    auto ieq = [](const char* a, const char* b) noexcept {
        while (*a != '\0' && *b != '\0') {
            if (std::tolower(static_cast<unsigned char>(*a)) !=
                std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        // Allow trailing whitespace on `a`
        while (*a != '\0' && std::isspace(static_cast<unsigned char>(*a))) {
            ++a;
        }
        return *a == '\0' && *b == '\0';
    };
    return ieq(raw, "1") || ieq(raw, "true") || ieq(raw, "on") || ieq(raw, "yes");
}

enum class GpuVendor : uint8_t {
    Generic       = 0,
    AmdRdna3      = 1,
    NvidiaAmpere  = 2,
    AmdGeneric    = 3,
    NvidiaGeneric = 4,
};

enum class KvFormat : uint8_t {
    Fp16 = 0,
    Int8 = 1,
    K8V4 = 2,
    Q4_0 = 3,
    Fp8  = 4,  // Strictly forbidden; always rejected by plan_flash_splitkv.
};

enum class SplitKvRejectReason : uint8_t {
    None                  = 0,
    Fp8Forbidden          = 1,
    InvalidArch           = 2,
    InvalidQuery          = 3,
    ScratchBudgetExceeded = 4,
    SmemBudgetExceeded    = 5,
};

struct GpuArchProfile {
    GpuVendor vendor                 = GpuVendor::Generic;
    const char* arch_name            = "generic";
    uint32_t cu_or_sm_count          = 32;
    uint32_t wave_size               = 32;
    uint64_t l2_or_mall_bytes        = 4ULL * 1024ULL * 1024ULL;
    uint32_t lds_or_smem_bytes       = 48U * 1024U;
    uint32_t max_optin_smem_bytes    = 48U * 1024U;
    double peak_bw_gbs               = 300.0;
    uint32_t target_waves_per_cu     = 2;
    uint32_t max_blocks_per_cu       = 4;
    uint32_t preferred_block_threads = 128;

    static constexpr GpuArchProfile rx7800xt_gfx1101() noexcept {
        return GpuArchProfile{
            GpuVendor::AmdRdna3,
            "gfx1101",
            60U,
            32U,
            64ULL * 1024ULL * 1024ULL,  // 64 MiB Infinity Cache (MALL)
            64U * 1024U,                // 64 KiB LDS per CU
            64U * 1024U,                // 64 KiB max LDS
            624.0,                      // 624 GB/s GDDR6
            2U,                         // 2 waves/CU (120 blocks) baseline latency hiding
            4U,                         // up to 4 blocks/CU (240 blocks) for long context
            128U,                       // 4 x Wave32
        };
    }

    static constexpr GpuArchProfile rtx3060_sm86() noexcept {
        return GpuArchProfile{
            GpuVendor::NvidiaAmpere,
            "sm_86",
            28U,
            32U,
            3ULL * 1024ULL * 1024ULL,  // 3 MiB L2 cache
            48U * 1024U,               // 48 KiB default shared memory
            99U * 1024U,               // 99 KiB max opt-in shared memory on sm_86
            360.0,                     // 360 GB/s GDDR6
            2U,                        // 2 waves/SM (56 blocks) baseline latency hiding
            4U,                        // up to 4 blocks/SM (112 blocks) for long context
            128U,                      // 4 x Warp32
        };
    }

    static constexpr GpuArchProfile from_device_props(
        uint32_t cu_or_sm_count,
        uint32_t wave_size,
        uint64_t l2_or_mall_bytes,
        uint32_t lds_or_smem_bytes,
        double peak_bw_gbs,
        const char* arch_name = "generic",
        GpuVendor vendor = GpuVendor::Generic) noexcept {
        const uint32_t safe_wave = (wave_size == 32U || wave_size == 64U) ? wave_size : 32U;
        const uint32_t pref_threads = (safe_wave == 64U) ? 256U : 128U;
        return GpuArchProfile{
            vendor,
            (arch_name != nullptr) ? arch_name : "generic",
            cu_or_sm_count,
            safe_wave,
            l2_or_mall_bytes,
            lds_or_smem_bytes,
            lds_or_smem_bytes,
            peak_bw_gbs,
            2U,
            4U,
            pref_threads,
        };
    }
};

struct SplitKvQuery {
    uint32_t batch_size         = 1;
    uint32_t n_q_heads          = 32;
    uint32_t n_kv_heads         = 8;
    uint32_t head_dim           = 128;
    uint32_t kv_seq_len         = 4096;
    uint32_t q_seq_len          = 1;
    uint32_t page_block_tokens  = 16;   // KV page/block alignment granularity (e.g. 16 or 32)
    uint32_t min_chunk_tokens   = 128;  // Minimum tokens per split to amortize combine overhead
    uint32_t max_splits         = 0;    // 0 = auto
    uint64_t max_scratch_bytes  = 256ULL * 1024ULL * 1024ULL;  // 0 = unbounded
    KvFormat kv_format          = KvFormat::Fp16;
    bool enable_gqa_pack        = true;
};

struct SplitKvPlan {
    bool valid                          = false;
    SplitKvRejectReason reject_reason   = SplitKvRejectReason::None;
    uint32_t num_splits                 = 0;
    uint32_t tokens_per_split           = 0;
    uint32_t grid_x                     = 0;  // Split-KV partition axis
    uint32_t grid_y                     = 0;  // Head-group axis (n_kv_heads if GQA-packed, else n_q_heads)
    uint32_t grid_z                     = 0;  // Batch * q_seq axis
    uint32_t total_blocks               = 0;
    uint32_t block_threads              = 0;
    uint32_t dynamic_smem_bytes         = 0;
    uint64_t scratch_bytes              = 0;
    uint32_t gqa_group_size             = 1;
    uint32_t full_waves                 = 0;
    double wave_efficiency              = 0.0;
    bool uses_split_combine             = false;
    bool l2_kv_resident_hint            = false;
};

namespace detail {

constexpr uint32_t ceil_div_u32(uint32_t a, uint32_t b) noexcept {
    if (b == 0U || a == 0U) {
        return 0U;
    }
    return 1U + (a - 1U) / b;
}

constexpr uint32_t round_up_u32(uint32_t value, uint32_t align) noexcept {
    if (align <= 1U || value == 0U) {
        return value;
    }
    const uint64_t q = 1ULL + static_cast<uint64_t>(value - 1U) / static_cast<uint64_t>(align);
    const uint64_t prod = q * static_cast<uint64_t>(align);
    return (prod > 0xFFFFFFFFULL) ? 0xFFFFFFFFU : static_cast<uint32_t>(prod);
}

constexpr uint64_t add_u64_sat(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax - b) ? kMax : (a + b);
}

constexpr uint64_t mul_u64_sat(uint64_t a, uint64_t b) noexcept {
    if (a == 0ULL || b == 0ULL) {
        return 0ULL;
    }
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return (a > kMax / b) ? kMax : (a * b);
}

constexpr uint64_t round_up_u64(uint64_t value, uint64_t align) noexcept {
    if (align <= 1ULL || value == 0ULL) {
        return value;
    }
    const uint64_t q = 1ULL + (value - 1ULL) / align;
    return mul_u64_sat(q, align);
}

}  // namespace detail

// Approximate bytes per token for a single KV head (K + V combined, including
// block-32 scale overhead for quantized formats). Returns 0 for forbidden Fp8.
inline constexpr uint32_t kv_bytes_per_token_per_head(KvFormat fmt, uint32_t head_dim) noexcept {
    if (head_dim == 0U) {
        return 0U;
    }
    const uint32_t n_blocks_32 = detail::ceil_div_u32(head_dim, 32U);
    switch (fmt) {
        case KvFormat::Fp16:
            // K (2B) + V (2B) per dimension
            return 4U * head_dim;
        case KvFormat::Int8:
            // K (1B) + V (1B) + fp16 scale per 32 dims for K and V
            return 2U * head_dim + 4U * n_blocks_32;
        case KvFormat::K8V4:
            // K (1B) + V (0.5B) + fp16 scale per 32 dims for K and V
            return head_dim + detail::ceil_div_u32(head_dim, 2U) + 4U * n_blocks_32;
        case KvFormat::Q4_0:
            // GGML Q4_0: 18 bytes (2B scale + 16B nibbles) per 32 elements, for K and V
            return 2U * 18U * n_blocks_32;
        case KvFormat::Fp8:
        default:
            return 0U;
    }
}

// Compute scratch buffer bytes required for partial O (fp32) + partial (m, l) (fp32)
// for a given number of splits. Returns 0 when num_splits <= 1 (no combine pass).
inline constexpr uint64_t compute_splitkv_scratch_bytes(
    uint32_t batch_size,
    uint32_t q_seq_len,
    uint32_t n_q_heads,
    uint32_t head_dim,
    uint32_t num_splits) noexcept {
    if (num_splits <= 1U) {
        return 0ULL;
    }
    const uint64_t total_q_rows = detail::mul_u64_sat(
        detail::mul_u64_sat(static_cast<uint64_t>(batch_size), static_cast<uint64_t>(q_seq_len)),
        static_cast<uint64_t>(n_q_heads));
    const uint64_t row_splits = detail::mul_u64_sat(total_q_rows, static_cast<uint64_t>(num_splits));
    const uint64_t partial_o_bytes = detail::mul_u64_sat(
        detail::mul_u64_sat(row_splits, static_cast<uint64_t>(head_dim)),
        static_cast<uint64_t>(sizeof(float)));
    const uint64_t partial_ml_bytes = detail::mul_u64_sat(
        row_splits,
        2ULL * static_cast<uint64_t>(sizeof(float)));
    return detail::add_u64_sat(
        detail::round_up_u64(partial_o_bytes, 256ULL),
        detail::round_up_u64(partial_ml_bytes, 256ULL));
}

inline SplitKvPlan plan_flash_splitkv(
    const GpuArchProfile& arch,
    const SplitKvQuery& query) noexcept {
    SplitKvPlan plan{};

    // 1. Strict FP8 rejection invariant (STRATA_KV_FP8=0).
    if (query.kv_format == KvFormat::Fp8 || !kFlashSplitKvFp8Supported) {
        if (query.kv_format == KvFormat::Fp8) {
            plan.valid = false;
            plan.reject_reason = SplitKvRejectReason::Fp8Forbidden;
            return plan;
        }
    }

    // 2. Validate architecture profile.
    if (arch.cu_or_sm_count == 0U ||
        (arch.wave_size != 32U && arch.wave_size != 64U) ||
        arch.lds_or_smem_bytes == 0U ||
        !std::isfinite(arch.peak_bw_gbs) ||
        arch.peak_bw_gbs <= 0.0) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::InvalidArch;
        return plan;
    }

    // 3. Validate query geometry.
    if (query.batch_size == 0U ||
        query.n_q_heads == 0U ||
        query.n_kv_heads == 0U ||
        query.n_q_heads < query.n_kv_heads ||
        (query.n_q_heads % query.n_kv_heads) != 0U ||
        query.head_dim == 0U ||
        query.kv_seq_len == 0U ||
        query.q_seq_len == 0U ||
        query.page_block_tokens == 0U) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::InvalidQuery;
        return plan;
    }

    // Guard against uint32_t overflow in kv_bytes_per_token_per_head (4 * head_dim).
    if (query.head_dim > (0xFFFFFFFFU / 4U)) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::SmemBudgetExceeded;
        return plan;
    }
    const uint32_t kv_bytes_per_tok = kv_bytes_per_token_per_head(query.kv_format, query.head_dim);
    if (kv_bytes_per_tok == 0U) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::Fp8Forbidden;
        return plan;
    }

    // 4. Determine GQA packing and dynamic LDS/shared memory footprint.
    const uint32_t gqa_ratio = query.n_q_heads / query.n_kv_heads;
    const uint32_t smem_limit = std::max(arch.lds_or_smem_bytes, arch.max_optin_smem_bytes);
    const uint32_t wave = arch.wave_size;

    uint32_t block_threads = arch.preferred_block_threads;
    if (block_threads < wave) {
        block_threads = wave;
    }
    block_threads = detail::round_up_u32(block_threads, wave);
    if (block_threads > 256U) {
        block_threads = 256U;
    }
    const uint32_t waves_per_block = block_threads / wave;

    // Select gqa_group_size that divides gqa_ratio and fits cleanly in LDS/smem.
    uint32_t gqa_group = query.enable_gqa_pack ? gqa_ratio : 1U;
    auto calc_smem_u64 = [&](uint32_t group_sz) noexcept -> uint64_t {
        // Q tile (fp16) + K/V page staging (packed format) + warp-reduction (m, l) scratch
        const uint64_t q_tile_bytes = detail::mul_u64_sat(
            detail::mul_u64_sat(static_cast<uint64_t>(group_sz), static_cast<uint64_t>(query.head_dim)),
            2ULL);
        const uint64_t kv_tile_bytes = detail::mul_u64_sat(
            static_cast<uint64_t>(query.page_block_tokens),
            static_cast<uint64_t>(kv_bytes_per_tok));
        const uint64_t red_bytes = detail::mul_u64_sat(
            detail::mul_u64_sat(static_cast<uint64_t>(waves_per_block), static_cast<uint64_t>(group_sz)),
            2ULL * static_cast<uint64_t>(sizeof(float)));
        return detail::round_up_u64(
            detail::add_u64_sat(detail::add_u64_sat(q_tile_bytes, kv_tile_bytes), red_bytes),
            256ULL);
    };

    uint64_t smem_bytes_u64 = calc_smem_u64(gqa_group);
    while (gqa_group > 1U && smem_bytes_u64 > static_cast<uint64_t>(arch.lds_or_smem_bytes)) {
        // Halve if even, otherwise step down to largest divisor < gqa_group
        uint32_t next_group = 1U;
        for (uint32_t d = gqa_group - 1U; d >= 1U; --d) {
            if ((gqa_ratio % d) == 0U) {
                next_group = d;
                break;
            }
        }
        gqa_group = next_group;
        smem_bytes_u64 = calc_smem_u64(gqa_group);
    }

    if (smem_bytes_u64 > static_cast<uint64_t>(smem_limit)) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::SmemBudgetExceeded;
        return plan;
    }
    const uint32_t smem_bytes = static_cast<uint32_t>(smem_bytes_u64);

    const uint32_t head_groups = query.n_q_heads / gqa_group;
    const uint32_t grid_y = head_groups;
    const uint64_t grid_z_u64 =
        static_cast<uint64_t>(query.batch_size) * static_cast<uint64_t>(query.q_seq_len);
    if (grid_z_u64 > 0xFFFFFFFFULL) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::InvalidQuery;
        return plan;
    }
    const uint32_t grid_z = static_cast<uint32_t>(grid_z_u64);
    const uint64_t base_blocks_u64 =
        static_cast<uint64_t>(grid_y) * static_cast<uint64_t>(grid_z);
    if (base_blocks_u64 == 0ULL || base_blocks_u64 > 0xFFFFFFFFULL) {
        plan.valid = false;
        plan.reject_reason = SplitKvRejectReason::InvalidQuery;
        return plan;
    }
    const uint32_t base_blocks = static_cast<uint32_t>(base_blocks_u64);

    // 5. Compute alignment and upper bound on num_splits.
    const uint32_t page_align = query.page_block_tokens;
    const uint32_t min_chunk = detail::round_up_u32(
        std::max(1U, query.min_chunk_tokens), page_align);

    const uint32_t max_splits_by_chunk = std::max(1U, query.kv_seq_len / min_chunk);

    // Target GPU wave saturation: scale max blocks/CU slightly for long contexts
    // to keep per-split KV footprints cache-friendly while capping combine cost.
    const uint32_t cu = arch.cu_or_sm_count;
    const uint32_t target_waves = std::max(1U, arch.target_waves_per_cu);
    const uint32_t max_waves = std::max(target_waves, arch.max_blocks_per_cu);
    const uint32_t allowed_waves = (query.kv_seq_len >= 32768U) ? max_waves : target_waves;
    const uint64_t max_target_blocks =
        static_cast<uint64_t>(cu) * static_cast<uint64_t>(allowed_waves);

    uint32_t max_splits_by_arch = 1U;
    if (base_blocks < max_target_blocks) {
        max_splits_by_arch = static_cast<uint32_t>(
            std::max<uint64_t>(1ULL, max_target_blocks / base_blocks));
        // Allow checking slightly past exact floor so multiples of `cu` are reachable
        // when `base_blocks` does not divide `cu` evenly.
        const uint32_t ceil_arch = static_cast<uint32_t>(
            (max_target_blocks + base_blocks - 1ULL) / base_blocks);
        max_splits_by_arch = std::max(max_splits_by_arch, ceil_arch);
    }

    uint32_t upper_splits = std::min(max_splits_by_chunk, max_splits_by_arch);
    if (query.max_splits > 0U) {
        upper_splits = std::min(upper_splits, query.max_splits);
    }

    // Apply scratch memory budget cap (if max_scratch_bytes > 0).
    if (query.max_scratch_bytes > 0ULL && upper_splits > 1U) {
        uint32_t lo = 1U;
        uint32_t hi = upper_splits;
        while (lo < hi) {
            const uint32_t mid = lo + (hi - lo + 1U) / 2U;
            const uint64_t req = compute_splitkv_scratch_bytes(
                query.batch_size, query.q_seq_len, query.n_q_heads, query.head_dim, mid);
            if (req <= query.max_scratch_bytes) {
                lo = mid;
            } else {
                hi = mid - 1U;
            }
        }
        upper_splits = lo;
    }

    if (upper_splits < 1U) {
        upper_splits = 1U;
    }

    // 6. Cost-model search over candidate splits [1, upper_splits] to eliminate
    //    wave-quantization tail effects (e.g., avoiding 61..65 block grids on
    //    60-CU RX 7800 XT) while balancing parallelism vs combine overhead.
    //
    //    Model (in equivalent token-read units):
    //      Phase 1 (Split-KV): waves * (tokens_per_split + kBlockLaunchTokens) * occ_factor
    //      Phase 2 (Combine) : (s > 1) ? (kCombineFixedTokens + s * kCombinePerSplitTokens) : 0
    //      Tail penalty      : heavy penalty when waves > 1 and wave_efficiency < 0.75
    constexpr double kBlockLaunchTokens     = 24.0;
    constexpr double kCombineFixedTokens    = 64.0;
    constexpr double kCombinePerSplitTokens = 6.0;

    uint32_t best_splits = 1U;
    uint32_t best_tokens_per_split = detail::round_up_u32(query.kv_seq_len, page_align);
    double best_cost = std::numeric_limits<double>::infinity();

    for (uint32_t s = 1U; s <= upper_splits; ++s) {
        const uint32_t raw_tps = detail::ceil_div_u32(query.kv_seq_len, s);
        const uint32_t tps = detail::round_up_u32(raw_tps, page_align);

        // Enforce min_chunk_tokens for multi-split candidates and ensure no dead/empty splits.
        if (s > 1U) {
            if (tps < min_chunk) {
                continue;
            }
            if (static_cast<uint64_t>(s - 1U) * static_cast<uint64_t>(tps) >=
                static_cast<uint64_t>(query.kv_seq_len)) {
                continue;
            }
        }

        const uint64_t total_blocks_64 = static_cast<uint64_t>(base_blocks) * static_cast<uint64_t>(s);
        const uint64_t waves_64 = (total_blocks_64 + cu - 1ULL) / cu;
        const double wave_eff =
            static_cast<double>(total_blocks_64) / static_cast<double>(waves_64 * cu);

        // Mild latency-hiding penalty when GPU is under-subscribed (< target_waves_per_cu).
        const double occ_factor = (total_blocks_64 >= static_cast<uint64_t>(cu) * target_waves)
                                      ? 0.92
                                      : 1.00;

        double phase1_cost =
            static_cast<double>(waves_64) *
            (static_cast<double>(tps) + kBlockLaunchTokens) *
            occ_factor;

        // Explicit wave-quantization tail-effect penalty: if we spill just slightly
        // past a full wave boundary (e.g., 61..75 blocks on 60 CUs -> eff < 0.75),
        // penalize strongly so the planner snaps cleanly to the full-wave multiple
        // below or above.
        if (s > 1U && waves_64 > 1ULL && wave_eff < 0.75) {
            phase1_cost *= (1.0 + (0.75 - wave_eff) * 2.0);
        }

        const double phase2_cost =
            (s > 1U)
                ? (kCombineFixedTokens + static_cast<double>(s) * kCombinePerSplitTokens)
                : 0.0;

        const double total_cost = phase1_cost + phase2_cost;
        if (total_cost < best_cost) {
            best_cost = total_cost;
            best_splits = s;
            best_tokens_per_split = tps;
        }
    }

    const uint64_t final_total_blocks =
        static_cast<uint64_t>(base_blocks) * static_cast<uint64_t>(best_splits);
    const uint32_t final_waves = static_cast<uint32_t>(
        (final_total_blocks + cu - 1ULL) / cu);
    const double final_eff =
        static_cast<double>(final_total_blocks) /
        static_cast<double>(static_cast<uint64_t>(final_waves) * cu);

    const uint64_t scratch = compute_splitkv_scratch_bytes(
        query.batch_size, query.q_seq_len, query.n_q_heads, query.head_dim, best_splits);

    // Check if total KV working set fits within 80% of L2 / Infinity Cache (overflow-safe).
    const uint64_t total_kv_bytes = detail::mul_u64_sat(
        detail::mul_u64_sat(
            detail::mul_u64_sat(static_cast<uint64_t>(query.batch_size), static_cast<uint64_t>(query.n_kv_heads)),
            static_cast<uint64_t>(query.kv_seq_len)),
        static_cast<uint64_t>(kv_bytes_per_tok));
    const uint64_t l2_80pct =
        (arch.l2_or_mall_bytes / 5ULL) * 4ULL + ((arch.l2_or_mall_bytes % 5ULL) * 4ULL) / 5ULL;
    const bool l2_resident =
        (arch.l2_or_mall_bytes > 0ULL) &&
        (total_kv_bytes <= l2_80pct);

    plan.valid              = true;
    plan.reject_reason      = SplitKvRejectReason::None;
    plan.num_splits         = best_splits;
    plan.tokens_per_split   = best_tokens_per_split;
    plan.grid_x             = best_splits;
    plan.grid_y             = grid_y;
    plan.grid_z             = grid_z;
    plan.total_blocks       = static_cast<uint32_t>(final_total_blocks);
    plan.block_threads      = block_threads;
    plan.dynamic_smem_bytes = smem_bytes;
    plan.scratch_bytes      = scratch;
    plan.gqa_group_size     = gqa_group;
    plan.full_waves         = final_waves;
    plan.wave_efficiency    = final_eff;
    plan.uses_split_combine = (best_splits > 1U);
    plan.l2_kv_resident_hint = l2_resident;
    return plan;
}

// Numerically stable online-softmax log-sum-exp partial-result combiner for
// FlashDecoding / FlashInfer Split-KV parity verification.
struct SplitKvCombineReference {
    // Combines `num_splits` normalized partial outputs `partial_o` ([num_splits, head_dim])
    // with per-split max logits `partial_m` ([num_splits]) and sum-exp denominators
    // `partial_l` ([num_splits]) into `out_o` ([head_dim]).
    //
    // Empty splits (partial_l[s] == 0.0f or partial_m[s] == -inf) are skipped safely.
    // Returns false (and zero-fills `out_o`) if any active split contains NaN, +Inf,
    // or negative `partial_l`, or if pointers/dimensions are invalid.
    static bool combine_splitkv_f32(
        const float* partial_o,
        const float* partial_m,
        const float* partial_l,
        uint32_t num_splits,
        uint32_t head_dim,
        float* out_o,
        float* out_lse = nullptr) noexcept {
        if (out_o == nullptr || head_dim == 0U) {
            return false;
        }
        std::memset(out_o, 0, static_cast<size_t>(head_dim) * sizeof(float));
        if (out_lse != nullptr) {
            *out_lse = -std::numeric_limits<float>::infinity();
        }
        if (partial_o == nullptr || partial_m == nullptr || partial_l == nullptr ||
            num_splits == 0U) {
            return false;
        }

        // Pass 1: validate inputs and find global max logit across non-empty splits.
        double m_global = -std::numeric_limits<double>::infinity();
        uint32_t active_splits = 0U;

        for (uint32_t s = 0U; s < num_splits; ++s) {
            const float ms = partial_m[s];
            const float ls = partial_l[s];

            if (std::isnan(ms) || std::isnan(ls)) {
                return false;
            }
            if (ls < 0.0f || std::isinf(ls)) {
                return false;
            }
            if (std::isinf(ms)) {
                if (ms > 0.0f) {
                    return false;  // +Inf max logit is invalid
                }
                // -Inf max logit represents an empty/masked split; l must be 0.
                if (ls > 0.0f) {
                    return false;
                }
                continue;
            }
            if (ls == 0.0f) {
                continue;  // Empty split
            }

            // Validate partial_o values for this active split.
            const float* row = partial_o + static_cast<size_t>(s) * static_cast<size_t>(head_dim);
            for (uint32_t d = 0U; d < head_dim; ++d) {
                if (!std::isfinite(row[d])) {
                    return false;
                }
            }

            if (static_cast<double>(ms) > m_global) {
                m_global = static_cast<double>(ms);
            }
            ++active_splits;
        }

        if (active_splits == 0U) {
            // All splits were empty/masked; out_o is already zero-filled.
            return true;
        }

        // Pass 2: compute global sum-exp denominator in fp64 for exact stability.
        double l_global = 0.0;
        for (uint32_t s = 0U; s < num_splits; ++s) {
            const float ms = partial_m[s];
            const float ls = partial_l[s];
            if (ls == 0.0f || std::isinf(ms)) {
                continue;
            }
            const double weight = static_cast<double>(ls) *
                                  std::exp(static_cast<double>(ms) - m_global);
            if (!std::isfinite(weight)) {
                return false;
            }
            l_global += weight;
        }

        if (!(l_global > 0.0) || !std::isfinite(l_global)) {
            return false;
        }

        const double inv_l_global = 1.0 / l_global;

        // Pass 3: weighted combination of partial_o rows into out_o.
        for (uint32_t d = 0U; d < head_dim; ++d) {
            double acc = 0.0;
            for (uint32_t s = 0U; s < num_splits; ++s) {
                const float ms = partial_m[s];
                const float ls = partial_l[s];
                if (ls == 0.0f || std::isinf(ms)) {
                    continue;
                }
                const double w = static_cast<double>(ls) *
                                 std::exp(static_cast<double>(ms) - m_global);
                const float v = partial_o[static_cast<size_t>(s) * static_cast<size_t>(head_dim) + d];
                acc += w * static_cast<double>(v);
            }
            const double val = acc * inv_l_global;
            if (!std::isfinite(val)) {
                std::memset(out_o, 0, static_cast<size_t>(head_dim) * sizeof(float));
                return false;
            }
            out_o[d] = static_cast<float>(val);
        }

        if (out_lse != nullptr) {
            const double lse = m_global + std::log(l_global);
            *out_lse = static_cast<float>(lse);
        }
        return true;
    }

    // Batch helper combining `num_rows` independent (batch * q_seq * n_q_heads) rows.
    static bool combine_splitkv_batch_f32(
        const float* partial_o,
        const float* partial_m,
        const float* partial_l,
        uint32_t num_rows,
        uint32_t num_splits,
        uint32_t head_dim,
        float* out_o,
        float* out_lse = nullptr) noexcept {
        if (num_rows == 0U || num_splits == 0U || head_dim == 0U ||
            partial_o == nullptr || partial_m == nullptr || partial_l == nullptr || out_o == nullptr) {
            return false;
        }
        const size_t o_stride = static_cast<size_t>(num_splits) * static_cast<size_t>(head_dim);
        for (uint32_t r = 0U; r < num_rows; ++r) {
            const bool ok = combine_splitkv_f32(
                partial_o + static_cast<size_t>(r) * o_stride,
                partial_m + static_cast<size_t>(r) * static_cast<size_t>(num_splits),
                partial_l + static_cast<size_t>(r) * static_cast<size_t>(num_splits),
                num_splits,
                head_dim,
                out_o + static_cast<size_t>(r) * static_cast<size_t>(head_dim),
                (out_lse != nullptr) ? (out_lse + r) : nullptr);
            if (!ok) {
                return false;
            }
        }
        return true;
    }
};

}  // namespace strata::core
