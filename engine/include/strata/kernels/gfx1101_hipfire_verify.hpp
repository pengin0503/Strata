#pragma once

// Opt-in RDNA 3 (gfx1101, RX 7800 XT, 60 CUs = 30 WGPs, Wave32, 64 KB LDS/CU)
// Verify Kernel, Bounded Arena & Compact Draft-Vocab Planning Helpers
// Grounded in warpfront/hipfire PR #987, #989, #998, v0.4.8 (all default OFF).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata {
namespace kernels {
namespace gfx1101 {

inline bool is_q8x_verify_enabled() noexcept {
    const char* env = std::getenv("STRATA_GFX1101_Q8X_VERIFY");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

inline bool is_wmma_verify_attn_enabled() noexcept {
    const char* env = std::getenv("STRATA_GFX1101_WMMA_VERIFY_ATTN");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

inline bool is_draft_vocab_compact_enabled() noexcept {
    const char* env = std::getenv("STRATA_GFX1101_DRAFT_VOCAB_COMPACT");
    return env != nullptr && env[0] == '1' && env[1] == '\0';
}

struct Q8xVerifyConfig {
    static constexpr uint32_t kRx7800XtWgps = 30;
    static constexpr uint32_t kThreadsPerBlock = 256;

    static constexpr uint32_t psx_bytes(uint32_t batch) noexcept {
        return batch * 256u + 16u;
    }

    static constexpr uint32_t pdd_bytes(uint32_t batch) noexcept {
        return (((batch * 64u + 191u) / 256u) * 256u) + 64u;
    }

    static constexpr uint32_t step_lds_bytes(uint32_t batch) noexcept {
        return 4u * (psx_bytes(batch) + pdd_bytes(batch));
    }

    static constexpr bool use_persistent_v4(uint32_t k, uint32_t batch) noexcept {
        if (batch < 2u || batch > 4u) return false;
        const uint32_t nst = ((k / 256u) + 3u) / 4u;
        const uint32_t full_lds = nst * step_lds_bytes(batch);
        return (full_lds <= 65536u) && (batch <= 2u || k <= 5120u);
    }

    static constexpr uint32_t persistent_grid_blocks(
        uint32_t total_rows,
        uint32_t occupancy_per_wgp = 2u,
        uint32_t wgp_count = kRx7800XtWgps
    ) noexcept {
        const uint32_t per_wgp = (occupancy_per_wgp < 2u) ? 2u : occupancy_per_wgp;
        const uint32_t target = per_wgp * wgp_count;
        const uint32_t row_cap = total_rows / 8u;
        const uint32_t clamped = (target < row_cap) ? target : row_cap;
        return (clamped < 1u) ? 1u : clamped;
    }
};

struct WmmaVerifyAttnPlan {
    uint32_t qt;
    uint32_t n_blk;
    uint32_t reduce_unroll;
    uint32_t lds_bytes;
};

constexpr WmmaVerifyAttnPlan plan_wmma_verify_attn_gfx1101(
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t rows,
    uint32_t ctx_len
) noexcept {
    const uint32_t gqa = n_heads / n_kv_heads;
    const uint32_t qt_raw = (gqa * rows + 15u) / 16u;
    const uint32_t qt = (qt_raw < 1u) ? 1u : qt_raw;
    const uint32_t lds = 16896u + 16576u + 4096u * qt;

    const uint32_t blocks_per_wgp = (qt <= 2u && ctx_len >= 24576u) ? 3u : 2u;
    const uint32_t target_blocks = 30u * blocks_per_wgp;
    const uint32_t n_blk = (target_blocks / n_kv_heads > 0u) ? (target_blocks / n_kv_heads) : 1u;
    const uint32_t ru = (n_blk > 40u) ? 6u : 5u;
    return WmmaVerifyAttnPlan{qt, n_blk, ru, lds};
}

struct ArenaMemberReq {
    std::string name;
    uint64_t raw_bytes;
};

struct ArenaPlacement {
    std::string name;
    uint32_t root_index;
    uint64_t offset;
    uint64_t raw_bytes;
};

struct BoundedArenaPlan {
    std::vector<uint64_t> root_sizes;
    std::vector<ArenaPlacement> placements;
    uint64_t total_bytes = 0;
};

inline uint64_t align_up_256(uint64_t v) noexcept {
    return (v + 255ull) & ~255ull;
}

inline BoundedArenaPlan plan_bounded_arena(
    std::vector<ArenaMemberReq> reqs,
    uint64_t max_root_bytes = 256ull * 1024ull * 1024ull
) {
    std::sort(reqs.begin(), reqs.end(), [](const ArenaMemberReq& a, const ArenaMemberReq& b) {
        return a.name < b.name;
    });

    BoundedArenaPlan plan;
    for (const auto& r : reqs) {
        const uint64_t aligned = align_up_256(r.raw_bytes);
        if (plan.root_sizes.empty()) {
            plan.root_sizes.push_back(0);
        }
        uint32_t cur = static_cast<uint32_t>(plan.root_sizes.size() - 1);
        if (plan.root_sizes[cur] > 0 && plan.root_sizes[cur] + aligned > max_root_bytes) {
            plan.root_sizes.push_back(0);
            cur = static_cast<uint32_t>(plan.root_sizes.size() - 1);
        }
        plan.placements.push_back(ArenaPlacement{r.name, cur, plan.root_sizes[cur], r.raw_bytes});
        plan.root_sizes[cur] += aligned;
    }
    for (uint64_t sz : plan.root_sizes) {
        plan.total_bytes += sz;
    }
    return plan;
}

struct CompactDraftVocab {
    std::vector<int32_t> kept_ids;
    uint32_t pruned_zero_rows = 0;
    uint32_t padded_rows = 0;
};

inline CompactDraftVocab compact_draft_vocab_ids(
    const std::vector<int32_t>& candidate_ids,
    const std::vector<uint8_t>& is_zero_row_mask,
    uint32_t align_multiple = 64u
) {
    CompactDraftVocab res;
    res.kept_ids.reserve(candidate_ids.size());
    for (int32_t tid : candidate_ids) {
        if (tid >= 0 && static_cast<size_t>(tid) < is_zero_row_mask.size() && is_zero_row_mask[tid] != 0) {
            ++res.pruned_zero_rows;
            continue;
        }
        res.kept_ids.push_back(tid);
    }
    const uint32_t n = static_cast<uint32_t>(res.kept_ids.size());
    res.padded_rows = ((n + align_multiple - 1u) / align_multiple) * align_multiple;
    return res;
}

}  // namespace gfx1101
}  // namespace kernels
}  // namespace strata
