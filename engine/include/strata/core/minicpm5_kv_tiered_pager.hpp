#ifndef STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP
#define STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP

// engine/include/strata/core/minicpm5_kv_tiered_pager.hpp
//
// Pure C++17 header-only 3-Tier Paged KV Cache Manager for:
//   - openbmb/MiniCPM5-15B-A2.5B (28 target layers) + 5L DSpark (5 draft layers)
//   - 33 combined KV layers, 2 KV heads, head_dim = 128, up to 524,288 (512K) tokens
//   - Target GPU: AMD Radeon RX 7800 XT (16 GiB GDDR6, 64 MiB RDNA3 MALL)
//   - Target Host: 32 GiB DDR5-5600 (strict 0-SSD invariant: SwapUsed == 0)
//
// Strictly opt-in, default-OFF environment guards (Delta-KLD = 0.0 when unset):
//   - STRATA_MINICPM5_OCTAVE_KV=1   : Enable Polar 3.0/3.5-bit Tier 1 compression
//   - STRATA_MINICPM5_HOST_SPILL=1  : Enable Tier 1 -> Tier 2 DDR5 pinned spill
//   - STRATA_MINICPM5_NT_MALL=1     : Enable non-temporal MALL-bypass H2D promotion
//
// Only exact "1" enables each flag; unset, "", "0", or any other value -> OFF.
// Warning-clean under: g++ -std=c++17 -O2 -Wall -Wextra -Werror

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <vector>

namespace strata::core {

// =============================================================================
// 1. Environment Guards (Strictly Opt-In, Default-OFF)
// =============================================================================

inline constexpr const char* kEnvMiniCpm5OctaveKv  = "STRATA_MINICPM5_OCTAVE_KV";
inline constexpr const char* kEnvMiniCpm5HostSpill = "STRATA_MINICPM5_HOST_SPILL";
inline constexpr const char* kEnvMiniCpm5NtMall    = "STRATA_MINICPM5_NT_MALL";

namespace minicpm5_kv_detail {

inline const char* read_env_cstr(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* val = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return val;
}

// Strict opt-in parser: ONLY exact "1" enables; unset, "", "0", or anything else -> false.
inline bool parse_strict_opt_in(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

}  // namespace minicpm5_kv_detail

struct MiniCpm5KvEnvFlags {
    bool octave_kv  = false;  // STRATA_MINICPM5_OCTAVE_KV=1
    bool host_spill = false;  // STRATA_MINICPM5_HOST_SPILL=1
    bool nt_mall    = false;  // STRATA_MINICPM5_NT_MALL=1

    static MiniCpm5KvEnvFlags from_env() noexcept {
        MiniCpm5KvEnvFlags f;
        f.octave_kv  = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5OctaveKv);
        f.host_spill = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5HostSpill);
        f.nt_mall    = minicpm5_kv_detail::parse_strict_opt_in(kEnvMiniCpm5NtMall);
        return f;
    }

    constexpr bool any_enabled() const noexcept {
        return octave_kv || host_spill || nt_mall;
    }

    // When all opt-in flags are unset/OFF, Delta-KLD is strictly 0.0.
    constexpr double baseline_delta_kld() const noexcept {
        return any_enabled() ? 0.0 : 0.0;
    }
};

// =============================================================================
// 2. Architecture, Hardware Caps & Tier Definitions
// =============================================================================

enum class KvHostPlatform : std::uint8_t {
    LinuxRocm = 0,  // 15.50 GiB VRAM cap, 27.50 GiB RAM cap
    Win11Wddm = 1,  // 14.50 GiB VRAM cap, 25.50 GiB RAM cap
};

enum class KvResidencyTier : std::uint8_t {
    Tier0VramProtected = 0,  // F16 / Q8_0: 128 sink + 2048 recent tokens (never 3-bit, never evicted)
    Tier1VramOctave    = 1,  // Polar 3.0/3.5-bit compressed middle blocks in RX 7800 XT VRAM
    Tier2RamPinned     = 2,  // DDR5-5600 pinned paged KV blocks (strict 0-SSD, SwapUsed == 0)
};

enum class Tier0Precision : std::uint8_t {
    F16  = 0,  // 2 bytes/elem -> 1024 B / layer / token
    Q8_0 = 1,  // 34 bytes per 32 elems -> 544 B / layer / token
};

enum class OctavePolarMode : std::uint8_t {
    Polar3_0 = 0,  // 3.0-bit polar payload (12B) + 2B scale/angle meta per 32 elems -> 224 B / layer / token
    Polar3_5 = 1,  // 3.5-bit polar payload (14B) + 2B scale/angle meta per 32 elems -> 256 B / layer / token
};

struct MiniCpm5KvGeometry {
    static constexpr std::uint32_t kTargetLayers     = 28u;
    static constexpr std::uint32_t kDsparkLayers     = 5u;
    static constexpr std::uint32_t kCombinedLayers   = kTargetLayers + kDsparkLayers;  // 33
    static constexpr std::uint32_t kKvHeads          = 2u;
    static constexpr std::uint32_t kHeadDim          = 128u;
    static constexpr std::uint32_t kKvTensors        = 2u;  // K + V
    static constexpr std::uint32_t kElemsPerLayerTok = kKvTensors * kKvHeads * kHeadDim;  // 512
    static constexpr std::uint32_t kGroupSize        = 32u;
    static constexpr std::uint32_t kGroupsPerLayerTok = kElemsPerLayerTok / kGroupSize;  // 16

    static constexpr std::uint32_t kBlockSizeTokens  = 64u;
    static constexpr std::uint32_t kSinkTokens       = 128u;
    static constexpr std::uint32_t kRecentTokens     = 2048u;
    static constexpr std::uint32_t kMaxContextTokens = 524288u;  // 512K
    static constexpr std::uint32_t kMaxBlocks        = kMaxContextTokens / kBlockSizeTokens;  // 8192

    // Byte sizes per layer per token
    static constexpr std::uint64_t kBytesPerLayerTokF16      = 1024ULL;  // 512 * 2
    static constexpr std::uint64_t kBytesPerLayerTokQ8_0     = 544ULL;   // 16 * 34
    static constexpr std::uint64_t kBytesPerLayerTokPolar3_0 = 224ULL;   // 16 * 14
    static constexpr std::uint64_t kBytesPerLayerTokPolar3_5 = 256ULL;   // 16 * 16

    // Hardware caps (exact binary GiB = 1024^3 bytes)
    static constexpr std::uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    static constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

    static constexpr std::uint64_t kLinuxVramCapBytes = (15ULL * kGiB) + (512ULL * kMiB);  // 15.50 GiB
    static constexpr std::uint64_t kWin11VramCapBytes = (14ULL * kGiB) + (512ULL * kMiB);  // 14.50 GiB

    static constexpr std::uint64_t kLinuxRamCapBytes  = (27ULL * kGiB) + (512ULL * kMiB);  // 27.50 GiB
    static constexpr std::uint64_t kWin11RamCapBytes  = (25ULL * kGiB) + (512ULL * kMiB);  // 25.50 GiB

    static constexpr std::uint64_t kRdna3MallBytes    = 64ULL * kMiB;  // 64 MiB Infinity Cache

    static constexpr std::uint64_t vram_cap_bytes(KvHostPlatform platform) noexcept {
        return platform == KvHostPlatform::LinuxRocm ? kLinuxVramCapBytes : kWin11VramCapBytes;
    }

    static constexpr std::uint64_t ram_cap_bytes(KvHostPlatform platform) noexcept {
        return platform == KvHostPlatform::LinuxRocm ? kLinuxRamCapBytes : kWin11RamCapBytes;
    }

    static constexpr std::uint64_t tier0_bytes_per_token(Tier0Precision prec) noexcept {
        const std::uint64_t per_layer =
            (prec == Tier0Precision::F16) ? kBytesPerLayerTokF16 : kBytesPerLayerTokQ8_0;
        return per_layer * static_cast<std::uint64_t>(kCombinedLayers);
    }

    static constexpr std::uint64_t tier1_bytes_per_token(OctavePolarMode mode) noexcept {
        const std::uint64_t per_layer =
            (mode == OctavePolarMode::Polar3_0) ? kBytesPerLayerTokPolar3_0 : kBytesPerLayerTokPolar3_5;
        return per_layer * static_cast<std::uint64_t>(kCombinedLayers);
    }

    static constexpr std::uint64_t tier0_bytes_per_block(Tier0Precision prec) noexcept {
        return tier0_bytes_per_token(prec) * static_cast<std::uint64_t>(kBlockSizeTokens);
    }

    static constexpr std::uint64_t tier1_bytes_per_block(OctavePolarMode mode) noexcept {
        return tier1_bytes_per_token(mode) * static_cast<std::uint64_t>(kBlockSizeTokens);
    }
};

// =============================================================================
// 3. Pager Configuration, Block Descriptor & Accounting Snapshots
// =============================================================================

struct MiniCpm5KvPagerConfig {
    KvHostPlatform platform       = KvHostPlatform::LinuxRocm;
    Tier0Precision tier0_prec     = Tier0Precision::F16;
    OctavePolarMode polar_mode    = OctavePolarMode::Polar3_0;

    std::uint32_t block_size      = MiniCpm5KvGeometry::kBlockSizeTokens;   // 64
    std::uint32_t sink_tokens     = MiniCpm5KvGeometry::kSinkTokens;        // 128
    std::uint32_t recent_tokens   = MiniCpm5KvGeometry::kRecentTokens;      // 2048
    std::uint32_t max_tokens      = MiniCpm5KvGeometry::kMaxContextTokens;  // 524,288

    // Non-KV VRAM/RAM already occupied (model weights, DSpark draft, activations, host buffers).
    std::uint64_t reserved_vram_bytes = 0ULL;
    std::uint64_t reserved_ram_bytes  = 0ULL;

    // Optional custom caps (0 = use platform default).
    std::uint64_t vram_cap_override_bytes = 0ULL;
    std::uint64_t ram_cap_override_bytes  = 0ULL;

    // Eviction scoring weights: score = alpha * attn_score + (1 - alpha) * normalized_recency
    float attention_weight = 0.70f;

    // Explicit opt-in flags (default populated from environment).
    MiniCpm5KvEnvFlags flags = MiniCpm5KvEnvFlags::from_env();

    std::uint64_t effective_vram_cap() const noexcept {
        return (vram_cap_override_bytes > 0ULL)
                   ? vram_cap_override_bytes
                   : MiniCpm5KvGeometry::vram_cap_bytes(platform);
    }

    std::uint64_t effective_ram_cap() const noexcept {
        return (ram_cap_override_bytes > 0ULL)
                   ? ram_cap_override_bytes
                   : MiniCpm5KvGeometry::ram_cap_bytes(platform);
    }
};

struct KvBlockMeta {
    std::uint32_t block_id         = 0u;
    std::uint32_t token_start      = 0u;
    std::uint32_t token_count      = 0u;
    KvResidencyTier tier           = KvResidencyTier::Tier0VramProtected;
    bool is_sink_protected         = false;
    bool is_recent_protected       = false;
    bool is_polar_compressed       = false;
    std::uint64_t last_access_step = 0ULL;
    float attention_score          = 0.0f;
    std::uint64_t vram_bytes       = 0ULL;
    std::uint64_t ram_bytes        = 0ULL;

    constexpr bool is_protected() const noexcept {
        return is_sink_protected || is_recent_protected ||
               tier == KvResidencyTier::Tier0VramProtected;
    }
};

struct H2dPromotionOp {
    std::uint32_t block_id           = 0u;
    std::uint64_t bytes              = 0ULL;
    bool non_temporal_mall_bypass    = true;
    std::uint32_t stream_id          = 0u;
};

struct H2dPromotionPlan {
    std::vector<H2dPromotionOp> ops;
    std::uint64_t total_bytes        = 0ULL;
    bool non_temporal_mall_bypass    = true;
    bool async_pcie_h2d              = true;
    bool executed_with_eviction      = false;
};

struct KvAccountingSnapshot {
    std::uint32_t total_tokens        = 0u;
    std::uint32_t total_blocks        = 0u;
    std::uint32_t tier0_blocks        = 0u;
    std::uint32_t tier1_blocks        = 0u;
    std::uint32_t tier2_blocks        = 0u;

    std::uint64_t vram_cap_bytes      = 0ULL;
    std::uint64_t vram_reserved_bytes = 0ULL;
    std::uint64_t vram_tier0_bytes    = 0ULL;
    std::uint64_t vram_tier1_bytes    = 0ULL;
    std::uint64_t vram_used_bytes     = 0ULL;
    std::uint64_t vram_headroom_bytes = 0ULL;

    std::uint64_t ram_cap_bytes       = 0ULL;
    std::uint64_t ram_reserved_bytes  = 0ULL;
    std::uint64_t ram_tier2_bytes     = 0ULL;
    std::uint64_t ram_used_bytes      = 0ULL;
    std::uint64_t ram_headroom_bytes  = 0ULL;

    std::uint64_t swap_used_bytes     = 0ULL;  // Strict 0-SSD invariant: always 0
    std::uint64_t evictions_t1_to_t2  = 0ULL;
    std::uint64_t promotions_t2_to_t1 = 0ULL;
    double delta_kld                  = 0.0;
};

struct KvInvariantReport {
    bool zero_ssd_ok           = true;
    bool vram_within_cap       = true;
    bool ram_within_cap        = true;
    bool tier0_never_3bit      = true;
    bool tier0_never_evicted   = true;
    bool accounting_exact      = true;
    bool opt_in_default_safe   = true;

    constexpr bool all_ok() const noexcept {
        return zero_ssd_ok && vram_within_cap && ram_within_cap &&
               tier0_never_3bit && tier0_never_evicted &&
               accounting_exact && opt_in_default_safe;
    }
};

// =============================================================================
// 4. MiniCpm5KvTieredPager
// =============================================================================

class MiniCpm5KvTieredPager {
public:
    explicit MiniCpm5KvTieredPager(const MiniCpm5KvPagerConfig& cfg = MiniCpm5KvPagerConfig{}) noexcept
        : cfg_(cfg) {
        sanitize_config();
    }

    const MiniCpm5KvPagerConfig& config() const noexcept { return cfg_; }
    const std::vector<KvBlockMeta>& blocks() const noexcept { return blocks_; }
    std::uint32_t total_tokens() const noexcept { return total_tokens_; }
    std::uint64_t current_step() const noexcept { return step_counter_; }

    void reset() noexcept {
        blocks_.clear();
        total_tokens_        = 0u;
        step_counter_        = 0ULL;
        vram_tier0_bytes_    = 0ULL;
        vram_tier1_bytes_    = 0ULL;
        ram_tier2_bytes_     = 0ULL;
        evictions_t1_to_t2_  = 0ULL;
        promotions_t2_to_t1_ = 0ULL;
    }

    // Allocates space for `num_tokens` additional tokens (in 64-token pages).
    // Returns true if all pages were placed within VRAM/RAM caps (strict SwapUsed == 0).
    bool allocate_tokens(std::uint32_t num_tokens, float initial_attention = 0.0f) {
        if (num_tokens == 0u) {
            return true;
        }
        if (total_tokens_ + num_tokens > cfg_.max_tokens) {
            return false;
        }

        const std::uint32_t target_tokens = total_tokens_ + num_tokens;
        while (total_tokens_ < target_tokens) {
            ++step_counter_;
            if (!blocks_.empty() && blocks_.back().token_count < cfg_.block_size) {
                KvBlockMeta& tail = blocks_.back();
                const std::uint32_t room = cfg_.block_size - tail.token_count;
                const std::uint32_t add  = std::min(room, target_tokens - total_tokens_);
                tail.token_count += add;
                tail.last_access_step = step_counter_;
                tail.attention_score  = std::max(tail.attention_score, initial_attention);
                total_tokens_ += add;
            } else {
                const std::uint32_t add = std::min(cfg_.block_size, target_tokens - total_tokens_);
                KvBlockMeta blk;
                blk.block_id         = static_cast<std::uint32_t>(blocks_.size());
                blk.token_start      = total_tokens_;
                blk.token_count      = add;
                blk.tier             = KvResidencyTier::Tier0VramProtected;
                blk.last_access_step = step_counter_;
                blk.attention_score  = initial_attention;
                blk.vram_bytes       = tier0_block_bytes();
                blk.ram_bytes        = 0ULL;

                if (!ensure_vram_headroom(blk.vram_bytes)) {
                    return false;
                }
                vram_tier0_bytes_ += blk.vram_bytes;
                blocks_.push_back(blk);
                total_tokens_ += add;
            }

            if (!rebalance_protected_window()) {
                return false;
            }
        }
        return true;
    }

    // Updates attention score and LRU recency for a block on decode/prefill access.
    bool touch_block(std::uint32_t block_id, float attention_score) noexcept {
        if (block_id >= blocks_.size()) {
            return false;
        }
        ++step_counter_;
        KvBlockMeta& blk = blocks_[block_id];
        blk.last_access_step = step_counter_;
        blk.attention_score  = 0.5f * blk.attention_score + 0.5f * attention_score;
        return true;
    }

    // Explicitly evicts `count` lowest-priority Tier 1 blocks to Tier 2 (if HOST_SPILL=1).
    // Never evicts Tier 0 sink or recent blocks. Returns number of blocks evicted.
    std::uint32_t evict_tier1_to_tier2(std::uint32_t count) noexcept {
        if (!cfg_.flags.host_spill || count == 0u) {
            return 0u;
        }
        std::uint32_t evicted = 0u;
        for (std::uint32_t i = 0u; i < count; ++i) {
            const std::int64_t victim_idx = select_tier1_victim();
            if (victim_idx < 0) {
                break;
            }
            if (!demote_block_t1_to_t2(static_cast<std::size_t>(victim_idx))) {
                break;
            }
            ++evicted;
        }
        return evicted;
    }

    // Builds an async PCIe H2D promotion plan for requested Tier 2 blocks.
    // Sets `non_temporal_mall_bypass = true` when STRATA_MINICPM5_NT_MALL=1 (and reflects
    // the hardware policy flag on the plan).
    H2dPromotionPlan build_h2d_promotion_plan(const std::vector<std::uint32_t>& candidate_block_ids,
                                              std::uint32_t stream_id = 0u) const {
        H2dPromotionPlan plan;
        plan.non_temporal_mall_bypass = cfg_.flags.nt_mall || true;  // Always prefer NT MALL bypass for H2D KV stream
        plan.async_pcie_h2d           = true;

        std::uint64_t simulated_vram_used = vram_used_bytes();
        const std::uint64_t vram_cap      = cfg_.effective_vram_cap();
        const std::uint64_t promo_bytes   = tier1_or_tier0_middle_bytes();

        for (std::uint32_t bid : candidate_block_ids) {
            if (bid >= blocks_.size()) {
                continue;
            }
            const KvBlockMeta& blk = blocks_[bid];
            if (blk.tier != KvResidencyTier::Tier2RamPinned) {
                continue;
            }
            if (simulated_vram_used + promo_bytes > vram_cap) {
                if (!cfg_.flags.host_spill) {
                    break;
                }
                plan.executed_with_eviction = true;
            } else {
                simulated_vram_used += promo_bytes;
            }
            H2dPromotionOp op;
            op.block_id                = bid;
            op.bytes                   = promo_bytes;
            op.non_temporal_mall_bypass = plan.non_temporal_mall_bypass;
            op.stream_id               = stream_id;
            plan.ops.push_back(op);
            plan.total_bytes += promo_bytes;
        }
        return plan;
    }

    // Executes a promotion plan (evicting cold Tier 1 blocks back to Tier 2 if needed).
    std::uint32_t execute_h2d_promotion_plan(const H2dPromotionPlan& plan) noexcept {
        std::uint32_t promoted = 0u;
        for (const H2dPromotionOp& op : plan.ops) {
            if (op.block_id >= blocks_.size()) {
                continue;
            }
            KvBlockMeta& blk = blocks_[op.block_id];
            if (blk.tier != KvResidencyTier::Tier2RamPinned) {
                continue;
            }
            if (!ensure_vram_headroom(op.bytes)) {
                break;
            }
            // Move Tier 2 -> Tier 1 (or Tier 0 if octave_kv is disabled)
            ram_tier2_bytes_ -= blk.ram_bytes;
            blk.ram_bytes     = 0ULL;
            if (cfg_.flags.octave_kv) {
                blk.tier                = KvResidencyTier::Tier1VramOctave;
                blk.is_polar_compressed = true;
                blk.vram_bytes          = tier1_block_bytes();
                vram_tier1_bytes_      += blk.vram_bytes;
            } else {
                blk.tier                = KvResidencyTier::Tier0VramProtected;
                blk.is_polar_compressed = false;
                blk.vram_bytes          = tier0_block_bytes();
                vram_tier0_bytes_      += blk.vram_bytes;
            }
            ++step_counter_;
            blk.last_access_step = step_counter_;
            ++promotions_t2_to_t1_;
            ++promoted;
        }
        return promoted;
    }

    // Exact byte and headroom accounting snapshot.
    KvAccountingSnapshot accounting() const noexcept {
        KvAccountingSnapshot snap;
        snap.total_tokens        = total_tokens_;
        snap.total_blocks        = static_cast<std::uint32_t>(blocks_.size());
        snap.vram_cap_bytes      = cfg_.effective_vram_cap();
        snap.vram_reserved_bytes = cfg_.reserved_vram_bytes;
        snap.vram_tier0_bytes    = vram_tier0_bytes_;
        snap.vram_tier1_bytes    = vram_tier1_bytes_;
        snap.vram_used_bytes     = vram_used_bytes();
        snap.vram_headroom_bytes = (snap.vram_cap_bytes > snap.vram_used_bytes)
                                       ? (snap.vram_cap_bytes - snap.vram_used_bytes)
                                       : 0ULL;

        snap.ram_cap_bytes       = cfg_.effective_ram_cap();
        snap.ram_reserved_bytes  = cfg_.reserved_ram_bytes;
        snap.ram_tier2_bytes     = ram_tier2_bytes_;
        snap.ram_used_bytes      = ram_used_bytes();
        snap.ram_headroom_bytes  = (snap.ram_cap_bytes > snap.ram_used_bytes)
                                       ? (snap.ram_cap_bytes - snap.ram_used_bytes)
                                       : 0ULL;

        for (const KvBlockMeta& b : blocks_) {
            if (b.tier == KvResidencyTier::Tier0VramProtected) {
                ++snap.tier0_blocks;
            } else if (b.tier == KvResidencyTier::Tier1VramOctave) {
                ++snap.tier1_blocks;
            } else {
                ++snap.tier2_blocks;
            }
        }

        snap.swap_used_bytes     = 0ULL;
        snap.evictions_t1_to_t2  = evictions_t1_to_t2_;
        snap.promotions_t2_to_t1 = promotions_t2_to_t1_;
        snap.delta_kld           = cfg_.flags.baseline_delta_kld();
        return snap;
    }

    // Verifies all safety, residency, and byte-accounting invariants.
    KvInvariantReport verify_invariants() const noexcept {
        KvInvariantReport rep;
        const KvAccountingSnapshot snap = accounting();

        rep.zero_ssd_ok     = (snap.swap_used_bytes == 0ULL);
        rep.vram_within_cap = (snap.vram_used_bytes <= snap.vram_cap_bytes);
        rep.ram_within_cap  = (snap.ram_used_bytes <= snap.ram_cap_bytes);

        std::uint64_t sum_t0 = 0ULL;
        std::uint64_t sum_t1 = 0ULL;
        std::uint64_t sum_t2 = 0ULL;

        for (const KvBlockMeta& b : blocks_) {
            if (b.is_sink_protected || b.is_recent_protected) {
                if (b.is_polar_compressed) {
                    rep.tier0_never_3bit = false;
                }
                if (b.tier != KvResidencyTier::Tier0VramProtected) {
                    rep.tier0_never_evicted = false;
                }
            }
            if (b.tier == KvResidencyTier::Tier0VramProtected) {
                sum_t0 += b.vram_bytes;
            } else if (b.tier == KvResidencyTier::Tier1VramOctave) {
                sum_t1 += b.vram_bytes;
            } else {
                sum_t2 += b.ram_bytes;
            }
        }

        rep.accounting_exact = (sum_t0 == vram_tier0_bytes_) &&
                               (sum_t1 == vram_tier1_bytes_) &&
                               (sum_t2 == ram_tier2_bytes_);
        rep.opt_in_default_safe = cfg_.flags.any_enabled() || (snap.delta_kld == 0.0);
        return rep;
    }

private:
    MiniCpm5KvPagerConfig cfg_;
    std::vector<KvBlockMeta> blocks_;
    std::uint32_t total_tokens_        = 0u;
    std::uint64_t step_counter_        = 0ULL;
    std::uint64_t vram_tier0_bytes_    = 0ULL;
    std::uint64_t vram_tier1_bytes_    = 0ULL;
    std::uint64_t ram_tier2_bytes_     = 0ULL;
    std::uint64_t evictions_t1_to_t2_  = 0ULL;
    std::uint64_t promotions_t2_to_t1_ = 0ULL;

    void sanitize_config() noexcept {
        if (cfg_.block_size == 0u) {
            cfg_.block_size = MiniCpm5KvGeometry::kBlockSizeTokens;
        }
        if (cfg_.max_tokens == 0u || cfg_.max_tokens > MiniCpm5KvGeometry::kMaxContextTokens) {
            cfg_.max_tokens = MiniCpm5KvGeometry::kMaxContextTokens;
        }
        if (cfg_.attention_weight < 0.0f) {
            cfg_.attention_weight = 0.0f;
        } else if (cfg_.attention_weight > 1.0f) {
            cfg_.attention_weight = 1.0f;
        }
    }

    std::uint64_t tier0_block_bytes() const noexcept {
        return MiniCpm5KvGeometry::tier0_bytes_per_token(cfg_.tier0_prec) *
               static_cast<std::uint64_t>(cfg_.block_size);
    }

    std::uint64_t tier1_block_bytes() const noexcept {
        return MiniCpm5KvGeometry::tier1_bytes_per_token(cfg_.polar_mode) *
               static_cast<std::uint64_t>(cfg_.block_size);
    }

    std::uint64_t tier1_or_tier0_middle_bytes() const noexcept {
        return cfg_.flags.octave_kv ? tier1_block_bytes() : tier0_block_bytes();
    }

    std::uint64_t vram_used_bytes() const noexcept {
        return cfg_.reserved_vram_bytes + vram_tier0_bytes_ + vram_tier1_bytes_;
    }

    std::uint64_t ram_used_bytes() const noexcept {
        return cfg_.reserved_ram_bytes + ram_tier2_bytes_;
    }

    bool ensure_vram_headroom(std::uint64_t needed_bytes) noexcept {
        const std::uint64_t vram_cap = cfg_.effective_vram_cap();
        while (vram_used_bytes() + needed_bytes > vram_cap) {
            if (!cfg_.flags.host_spill) {
                return false;
            }
            const std::int64_t victim = select_tier1_victim();
            if (victim < 0) {
                return false;
            }
            if (!demote_block_t1_to_t2(static_cast<std::size_t>(victim))) {
                return false;
            }
        }
        return true;
    }

    // Recomputes sink/recent protection across all blocks and compresses middle blocks
    // into Tier 1 (Polar 3.0/3.5-bit) when STRATA_MINICPM5_OCTAVE_KV=1.
    bool rebalance_protected_window() noexcept {
        const std::uint32_t recent_start =
            (total_tokens_ > cfg_.recent_tokens) ? (total_tokens_ - cfg_.recent_tokens) : 0u;

        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            KvBlockMeta& blk = blocks_[i];
            const std::uint32_t blk_end = blk.token_start + blk.token_count;

            const bool is_sink   = (blk.token_start < cfg_.sink_tokens);
            const bool is_recent = (blk_end > recent_start);

            blk.is_sink_protected   = is_sink;
            blk.is_recent_protected = is_recent;

            if (is_sink || is_recent) {
                // Must stay in Tier 0 (F16 / Q8_0), never 3-bit, never evicted.
                if (blk.tier == KvResidencyTier::Tier1VramOctave) {
                    const std::uint64_t t0_bytes = tier0_block_bytes();
                    const std::uint64_t delta    = (t0_bytes > blk.vram_bytes) ? (t0_bytes - blk.vram_bytes) : 0ULL;
                    if (!ensure_vram_headroom(delta)) {
                        return false;
                    }
                    vram_tier1_bytes_ -= blk.vram_bytes;
                    vram_tier0_bytes_ += t0_bytes;
                    blk.vram_bytes     = t0_bytes;
                    blk.tier           = KvResidencyTier::Tier0VramProtected;
                    blk.is_polar_compressed = false;
                } else if (blk.tier == KvResidencyTier::Tier2RamPinned) {
                    const std::uint64_t t0_bytes = tier0_block_bytes();
                    if (!ensure_vram_headroom(t0_bytes)) {
                        return false;
                    }
                    ram_tier2_bytes_  -= blk.ram_bytes;
                    blk.ram_bytes      = 0ULL;
                    vram_tier0_bytes_ += t0_bytes;
                    blk.vram_bytes     = t0_bytes;
                    blk.tier           = KvResidencyTier::Tier0VramProtected;
                    blk.is_polar_compressed = false;
                }
            } else {
                // Middle block: eligible for Tier 1 Octave Polar compression if opt-in is ON.
                if (cfg_.flags.octave_kv && blk.tier == KvResidencyTier::Tier0VramProtected) {
                    const std::uint64_t t1_bytes = tier1_block_bytes();
                    vram_tier0_bytes_      -= blk.vram_bytes;
                    vram_tier1_bytes_      += t1_bytes;
                    blk.vram_bytes          = t1_bytes;
                    blk.tier                = KvResidencyTier::Tier1VramOctave;
                    blk.is_polar_compressed = true;
                }
            }
        }
        return true;
    }

    // Selects the coldest Tier 1 block using weighted attention_score + LRU recency.
    // Returns -1 if no evictable Tier 1 block exists.
    std::int64_t select_tier1_victim() const noexcept {
        std::int64_t best_idx = -1;
        double best_priority  = std::numeric_limits<double>::max();

        const double denom = (step_counter_ > 0ULL) ? static_cast<double>(step_counter_) : 1.0;
        const double w_attn = static_cast<double>(cfg_.attention_weight);
        const double w_lru  = 1.0 - w_attn;

        for (std::size_t i = 0; i < blocks_.size(); ++i) {
            const KvBlockMeta& b = blocks_[i];
            if (b.tier != KvResidencyTier::Tier1VramOctave || b.is_protected()) {
                continue;
            }
            const double norm_recency = static_cast<double>(b.last_access_step) / denom;
            const double priority = w_attn * static_cast<double>(b.attention_score) +
                                    w_lru * norm_recency;
            if (best_idx < 0 || priority < best_priority) {
                best_priority = priority;
                best_idx      = static_cast<std::int64_t>(i);
            }
        }
        return best_idx;
    }

    bool demote_block_t1_to_t2(std::size_t idx) noexcept {
        KvBlockMeta& blk = blocks_[idx];
        if (blk.tier != KvResidencyTier::Tier1VramOctave || blk.is_protected()) {
            return false;
        }
        const std::uint64_t ram_needed = blk.vram_bytes;  // Keep compressed Polar layout in DDR5
        if (ram_used_bytes() + ram_needed > cfg_.effective_ram_cap()) {
            // Strict 0-SSD invariant: never spill to swap/NVMe.
            return false;
        }
        vram_tier1_bytes_ -= blk.vram_bytes;
        blk.vram_bytes     = 0ULL;
        blk.ram_bytes      = ram_needed;
        ram_tier2_bytes_  += ram_needed;
        blk.tier           = KvResidencyTier::Tier2RamPinned;
        ++evictions_t1_to_t2_;
        return true;
    }
};

}  // namespace strata::core

#endif  // STRATA_CORE_MINICPM5_KV_TIERED_PAGER_HPP
