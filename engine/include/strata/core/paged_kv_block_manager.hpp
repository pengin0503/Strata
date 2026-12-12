// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/paged_kv_block_manager.hpp
//
// vLLM V1 PagedAttention physical KV block allocator with Copy-on-Write
// (fork_sequence / cow_on_write), content-hash prefix deduplication, O(1) LRU
// evictable prefix cache, and multi-tier placement across:
//   - PrimaryGpu   : AMD RX 7800 XT (gfx1101)
//   - SecondaryGpu : Optional NVIDIA RTX 3060 (sm_86; capacity 0 if single-GPU)
//   - PinnedRam    : Pinned DDR5 host RAM (strictly 0-SSD PASS; no disk tier)
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in `namespace strata::core`.
//   - Strictly 0-SSD PASS (`kPagedKvZeroSsdPass == true`).
//   - Dynamic env toggle `STRATA_PAGED_KV_MANAGER` (default OFF, never cached).
//   - Transactional OOM rollback with zero leaked blocks.
#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr bool kPagedKvZeroSsdPass = true;
inline constexpr uint32_t kPagedKvInvalidBlockId =
    std::numeric_limits<uint32_t>::max();
inline constexpr uint64_t kPagedKvInvalidSeqId =
    std::numeric_limits<uint64_t>::max();

// Dynamic runtime environment toggle: reads STRATA_PAGED_KV_MANAGER on every
// invocation (never static-const cached). Defaults to OFF (false).
inline bool paged_kv_manager_enabled() noexcept {
    const char* raw = std::getenv("STRATA_PAGED_KV_MANAGER");
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    while (*raw != '\0' && std::isspace(static_cast<unsigned char>(*raw))) {
        ++raw;
    }
    if (*raw == '\0') {
        return false;
    }
    auto ieq = [](const char* a, const char* b) noexcept -> bool {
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

// Physical KV placement tiers (strictly 0-SSD PASS; no SSD/NVMe tier).
enum class PagedKvTier : uint8_t {
    PrimaryGpu   = 0,  // RX 7800 XT (gfx1101)
    SecondaryGpu = 1,  // Optional RTX 3060 (sm_86; 0 blocks in single-GPU mode)
    PinnedRam    = 2,  // Pinned DDR5 host RAM
};

inline constexpr size_t kPagedKvTierCount = 3;

inline constexpr size_t paged_kv_tier_index(PagedKvTier tier) noexcept {
    return static_cast<size_t>(tier);
}

inline constexpr const char* paged_kv_tier_name(PagedKvTier tier) noexcept {
    switch (tier) {
        case PagedKvTier::PrimaryGpu:   return "PrimaryGpu";
        case PagedKvTier::SecondaryGpu: return "SecondaryGpu";
        case PagedKvTier::PinnedRam:    return "PinnedRam";
    }
    return "Unknown";
}

enum class PagedKvStatus : uint8_t {
    Ok                    = 0,
    InvalidConfig         = 1,
    InvalidSequenceId     = 2,
    SequenceAlreadyExists = 3,
    SequenceNotFound      = 4,
    InvalidBlockIndex     = 5,
    OutOfMemory           = 6,
    Overflow              = 7,
    InvalidArgument       = 8,
    CacheMiss             = 9,
};

struct PagedKvBlockConfig {
    uint32_t block_tokens         = 16;    // Fixed tokens per physical block (e.g., 16 or 32)
    uint32_t primary_gpu_blocks   = 0;     // RX 7800 XT physical block capacity
    uint32_t secondary_gpu_blocks = 0;     // Optional RTX 3060 capacity (0 if single-GPU)
    uint32_t pinned_ram_blocks    = 0;     // Pinned DDR5 RAM capacity (0-SSD PASS)
    double   watermark_ratio      = 0.05;  // Reserve fraction for can_allocate_without_eviction
    bool     enable_prefix_caching = true; // vLLM V1 content-hash prefix dedup & LRU reuse
    bool     allow_ram_spillover   = true; // Allow spillover into PinnedRam when GPU tiers fill
};

struct PagedKvBlockMeta {
    uint32_t    block_id          = kPagedKvInvalidBlockId;
    uint32_t    tier_local_id     = 0;
    PagedKvTier tier              = PagedKvTier::PrimaryGpu;
    uint32_t    ref_count         = 0;
    uint32_t    num_filled_tokens = 0;
    uint64_t    content_hash      = 0;
    bool        has_content_hash  = false;
};

struct PagedKvCowResult {
    bool        copied       = false;
    uint32_t    old_block_id = kPagedKvInvalidBlockId;
    uint32_t    new_block_id = kPagedKvInvalidBlockId;
    PagedKvTier old_tier     = PagedKvTier::PrimaryGpu;
    PagedKvTier new_tier     = PagedKvTier::PrimaryGpu;
};

struct PagedKvTierStats {
    uint32_t capacity_blocks         = 0;
    uint32_t used_blocks             = 0;
    uint32_t free_blocks             = 0;
    uint32_t uncached_free_blocks    = 0;
    uint32_t evictable_cached_blocks = 0;
};

struct PagedKvManagerStats {
    uint32_t total_blocks              = 0;
    uint32_t used_blocks               = 0;
    uint32_t free_blocks               = 0;
    uint32_t watermark_blocks          = 0;
    uint32_t active_sequences          = 0;
    uint32_t cached_hash_entries       = 0;
    uint64_t total_allocations         = 0;
    uint64_t total_frees               = 0;
    uint64_t total_forks               = 0;
    uint64_t total_cow_copies          = 0;
    uint64_t prefix_cache_hits         = 0;
    uint64_t prefix_cache_evictions    = 0;
    uint64_t oom_rollbacks             = 0;
    std::array<PagedKvTierStats, kPagedKvTierCount> tiers{};
};

// Deterministic 64-bit chained block hash (FNV-1a + SplitMix64 avalanche) for
// vLLM V1 prefix-tree block deduplication.
inline uint64_t paged_kv_hash_block(const int32_t* tokens,
                                    size_t count,
                                    uint64_t parent_hash = 0) noexcept {
    constexpr uint64_t kFnvOffset = 14695981039346656037ULL;
    constexpr uint64_t kFnvPrime  = 1099511628211ULL;
    if (tokens == nullptr) {
        count = 0;
    }
    uint64_t h = kFnvOffset ^ parent_hash;
    h *= kFnvPrime;
    for (size_t i = 0; i < count; ++i) {
        const uint64_t v = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i]));
        h ^= v;
        h *= kFnvPrime;
    }
    h ^= static_cast<uint64_t>(count);
    h *= kFnvPrime;
    // SplitMix64 finalizer for strong bit dispersion
    h ^= (h >> 30);
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= (h >> 27);
    h *= 0x94d049bb133111ebULL;
    h ^= (h >> 31);
    return h;
}

class PagedKvBlockManager {
public:
    explicit PagedKvBlockManager(const PagedKvBlockConfig& config)
        : config_(config) {
        init_pools();
    }

    bool valid() const noexcept { return valid_; }
    uint32_t block_tokens() const noexcept { return config_.block_tokens; }
    const PagedKvBlockConfig& config() const noexcept { return config_; }

    uint32_t total_blocks() const noexcept { return total_blocks_; }
    uint32_t used_blocks() const noexcept { return total_used_blocks_; }
    uint32_t free_blocks() const noexcept { return total_blocks_ - total_used_blocks_; }
    uint32_t watermark_blocks() const noexcept { return watermark_blocks_; }
    size_t active_sequence_count() const noexcept { return sequences_.size(); }

    PagedKvTierStats tier_stats(PagedKvTier tier) const noexcept {
        const size_t idx = paged_kv_tier_index(tier);
        if (idx >= kPagedKvTierCount) {
            return PagedKvTierStats{};
        }
        const auto& pool = tiers_[idx];
        PagedKvTierStats st{};
        st.capacity_blocks = pool.capacity;
        st.used_blocks = pool.used;
        st.free_blocks = pool.capacity - pool.used;
        st.uncached_free_blocks = static_cast<uint32_t>(pool.uncached_free.size());
        st.evictable_cached_blocks = static_cast<uint32_t>(pool.evictable_lru.size());
        return st;
    }

    PagedKvManagerStats stats() const noexcept {
        PagedKvManagerStats s{};
        s.total_blocks = total_blocks_;
        s.used_blocks = total_used_blocks_;
        s.free_blocks = total_blocks_ - total_used_blocks_;
        s.watermark_blocks = watermark_blocks_;
        s.active_sequences = static_cast<uint32_t>(sequences_.size());
        s.cached_hash_entries = static_cast<uint32_t>(hash_to_block_.size());
        s.total_allocations = total_allocations_;
        s.total_frees = total_frees_;
        s.total_forks = total_forks_;
        s.total_cow_copies = total_cow_copies_;
        s.prefix_cache_hits = prefix_cache_hits_;
        s.prefix_cache_evictions = prefix_cache_evictions_;
        s.oom_rollbacks = oom_rollbacks_;
        for (size_t i = 0; i < kPagedKvTierCount; ++i) {
            s.tiers[i] = tier_stats(static_cast<PagedKvTier>(i));
        }
        return s;
    }

    // Watermark check: returns true iff `num_blocks` can be allocated from
    // currently available blocks while keeping at least `watermark_blocks_`
    // free blocks remaining (no active sequence eviction required).
    bool can_allocate_without_eviction(uint32_t num_blocks) const noexcept {
        if (!valid_) {
            return false;
        }
        const uint32_t avail = available_blocks_for_allocation();
        if (num_blocks > avail) {
            return false;
        }
        return (avail - num_blocks) >= watermark_blocks_;
    }

    bool can_allocate_tokens_without_eviction(uint64_t num_tokens) const noexcept {
        if (!valid_) {
            return false;
        }
        uint32_t needed = 0;
        if (!tokens_to_blocks_checked(num_tokens, needed)) {
            return false;
        }
        return can_allocate_without_eviction(needed);
    }

    // Allocate a new sequence with `initial_tokens` (0 allowed).
    // Fully transactional: on OOM, rolls back cleanly with zero leaked blocks.
    PagedKvStatus allocate_sequence(uint64_t seq_id, uint64_t initial_tokens = 0) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        if (sequences_.find(seq_id) != sequences_.end()) {
            return PagedKvStatus::SequenceAlreadyExists;
        }

        uint32_t blocks_needed = 0;
        if (!tokens_to_blocks_checked(initial_tokens, blocks_needed)) {
            ++oom_rollbacks_;
            return PagedKvStatus::Overflow;
        }
        if (blocks_needed > available_blocks_for_allocation()) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        std::vector<uint32_t> allocated;
        allocated.reserve(blocks_needed);
        for (uint32_t i = 0; i < blocks_needed; ++i) {
            const uint32_t bid = acquire_block_any_tier();
            if (bid == kPagedKvInvalidBlockId) {
                rollback_acquired_blocks(allocated);
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
            const bool is_last = (i + 1 == blocks_needed);
            const uint32_t rem = static_cast<uint32_t>(initial_tokens % config_.block_tokens);
            blocks_[bid].meta.num_filled_tokens =
                (is_last && rem != 0) ? rem : config_.block_tokens;
            allocated.push_back(bid);
        }

        SequenceState state{};
        state.num_tokens = initial_tokens;
        state.block_table = std::move(allocated);
        sequences_.emplace(seq_id, std::move(state));
        return PagedKvStatus::Ok;
    }

    // Append `num_tokens` KV slots to an existing sequence.
    // Automatically performs Copy-on-Write if the tail logical block is
    // partially filled and shared (`ref_count > 1`). Fully transactional on OOM.
    PagedKvStatus append_slots(uint64_t seq_id, uint64_t num_tokens) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }
        if (num_tokens == 0) {
            return PagedKvStatus::Ok;
        }

        SequenceState& seq = it->second;
        if (seq.num_tokens > std::numeric_limits<uint64_t>::max() - num_tokens) {
            return PagedKvStatus::Overflow;
        }
        const uint64_t new_total_tokens = seq.num_tokens + num_tokens;

        uint32_t total_blocks_needed = 0;
        if (!tokens_to_blocks_checked(new_total_tokens, total_blocks_needed)) {
            ++oom_rollbacks_;
            return PagedKvStatus::Overflow;
        }

        const size_t current_block_count = seq.block_table.size();
        const uint32_t extra_blocks =
            (total_blocks_needed > current_block_count)
                ? static_cast<uint32_t>(total_blocks_needed - current_block_count)
                : 0;

        // Check whether a partial tail block needs CoW before mutating it.
        const uint32_t tail_used =
            static_cast<uint32_t>(seq.num_tokens % config_.block_tokens);
        const bool tail_is_partial = (tail_used != 0) && !seq.block_table.empty();
        bool need_tail_cow = false;
        if (tail_is_partial) {
            const uint32_t tail_bid = seq.block_table.back();
            if (blocks_[tail_bid].meta.ref_count > 1) {
                need_tail_cow = true;
            }
        }

        const uint64_t total_new_phys =
            static_cast<uint64_t>(extra_blocks) + (need_tail_cow ? 1ULL : 0ULL);
        if (total_new_phys > available_blocks_for_allocation()) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        // Acquire all needed physical blocks before mutating sequence state.
        uint32_t cow_tail_bid = kPagedKvInvalidBlockId;
        if (need_tail_cow) {
            cow_tail_bid = acquire_block_any_tier();
            if (cow_tail_bid == kPagedKvInvalidBlockId) {
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
        }

        std::vector<uint32_t> newly_acquired;
        newly_acquired.reserve(extra_blocks);
        for (uint32_t i = 0; i < extra_blocks; ++i) {
            const uint32_t bid = acquire_block_any_tier();
            if (bid == kPagedKvInvalidBlockId) {
                rollback_acquired_blocks(newly_acquired);
                if (cow_tail_bid != kPagedKvInvalidBlockId) {
                    release_block_ref(cow_tail_bid);
                }
                ++oom_rollbacks_;
                return PagedKvStatus::OutOfMemory;
            }
            newly_acquired.push_back(bid);
        }

        // Commit phase.
        if (need_tail_cow) {
            const uint32_t old_tail_bid = seq.block_table.back();
            blocks_[cow_tail_bid].meta.num_filled_tokens =
                blocks_[old_tail_bid].meta.num_filled_tokens;
            release_block_ref(old_tail_bid);
            seq.block_table.back() = cow_tail_bid;
            ++total_cow_copies_;
        } else if (tail_is_partial) {
            invalidate_block_hash(seq.block_table.back());
        }

        if (tail_is_partial) {
            const uint32_t tail_bid = seq.block_table.back();
            if (extra_blocks > 0) {
                blocks_[tail_bid].meta.num_filled_tokens = config_.block_tokens;
            } else {
                const uint32_t rem =
                    static_cast<uint32_t>(new_total_tokens % config_.block_tokens);
                blocks_[tail_bid].meta.num_filled_tokens =
                    (rem == 0) ? config_.block_tokens : rem;
            }
        }

        for (uint32_t i = 0; i < extra_blocks; ++i) {
            const uint32_t bid = newly_acquired[i];
            const bool is_last = (i + 1 == extra_blocks);
            const uint32_t rem =
                static_cast<uint32_t>(new_total_tokens % config_.block_tokens);
            blocks_[bid].meta.num_filled_tokens =
                (is_last && rem != 0) ? rem : config_.block_tokens;
            seq.block_table.push_back(bid);
        }

        seq.num_tokens = new_total_tokens;
        return PagedKvStatus::Ok;
    }

    // Zero-copy Copy-on-Write sequence fork: shares all physical blocks between
    // `src_seq_id` and `dst_seq_id` via reference counting.
    PagedKvStatus fork_sequence(uint64_t src_seq_id, uint64_t dst_seq_id) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (src_seq_id == kPagedKvInvalidSeqId || dst_seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        if (src_seq_id == dst_seq_id) {
            return PagedKvStatus::SequenceAlreadyExists;
        }
        auto src_it = sequences_.find(src_seq_id);
        if (src_it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }
        if (sequences_.find(dst_seq_id) != sequences_.end()) {
            return PagedKvStatus::SequenceAlreadyExists;
        }

        const SequenceState& src = src_it->second;
        for (uint32_t bid : src.block_table) {
            if (blocks_[bid].meta.ref_count == std::numeric_limits<uint32_t>::max()) {
                return PagedKvStatus::Overflow;
            }
        }

        SequenceState dst{};
        dst.num_tokens = src.num_tokens;
        dst.block_table = src.block_table;
        for (uint32_t bid : dst.block_table) {
            ++blocks_[bid].meta.ref_count;
        }

        sequences_.emplace(dst_seq_id, std::move(dst));
        ++total_forks_;
        return PagedKvStatus::Ok;
    }

    // Copy-on-Write trigger before mutating `logical_block_idx` of `seq_id`.
    // Allocates a private physical copy ONLY when `ref_count > 1`.
    // If `ref_count == 1`, keeps the existing block in-place (zero copy) and
    // invalidates any cached prefix hash on that block.
    PagedKvStatus cow_on_write(uint64_t seq_id,
                               size_t logical_block_idx,
                               PagedKvCowResult* out_result = nullptr) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }
        SequenceState& seq = it->second;
        if (logical_block_idx >= seq.block_table.size()) {
            return PagedKvStatus::InvalidBlockIndex;
        }

        const uint32_t old_bid = seq.block_table[logical_block_idx];
        BlockSlot& old_slot = blocks_[old_bid];

        if (old_slot.meta.ref_count <= 1) {
            invalidate_block_hash(old_bid);
            if (out_result != nullptr) {
                out_result->copied = false;
                out_result->old_block_id = old_bid;
                out_result->new_block_id = old_bid;
                out_result->old_tier = old_slot.meta.tier;
                out_result->new_tier = old_slot.meta.tier;
            }
            return PagedKvStatus::Ok;
        }

        const uint32_t new_bid = acquire_block_any_tier();
        if (new_bid == kPagedKvInvalidBlockId) {
            ++oom_rollbacks_;
            return PagedKvStatus::OutOfMemory;
        }

        blocks_[new_bid].meta.num_filled_tokens = old_slot.meta.num_filled_tokens;
        --old_slot.meta.ref_count;
        seq.block_table[logical_block_idx] = new_bid;
        ++total_cow_copies_;

        if (out_result != nullptr) {
            out_result->copied = true;
            out_result->old_block_id = old_bid;
            out_result->new_block_id = new_bid;
            out_result->old_tier = old_slot.meta.tier;
            out_result->new_tier = blocks_[new_bid].meta.tier;
        }
        return PagedKvStatus::Ok;
    }

    // Free a sequence and decrement ref-counts on all of its physical blocks.
    // Safe against double-free (returns SequenceNotFound without side effects).
    PagedKvStatus free_sequence(uint64_t seq_id) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }

        for (uint32_t bid : it->second.block_table) {
            release_block_ref(bid);
        }
        sequences_.erase(it);
        return PagedKvStatus::Ok;
    }

    // Register a content hash for a full logical block of `seq_id`.
    // If another physical block already holds the same content hash, deduplicates
    // `seq_id` onto the canonical cached block and releases the redundant copy.
    PagedKvStatus register_full_block_hash(uint64_t seq_id,
                                           size_t logical_block_idx,
                                           uint64_t content_hash) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }
        SequenceState& seq = it->second;
        if (logical_block_idx >= seq.block_table.size()) {
            return PagedKvStatus::InvalidBlockIndex;
        }

        const uint32_t cur_bid = seq.block_table[logical_block_idx];
        BlockSlot& cur_slot = blocks_[cur_bid];
        if (cur_slot.meta.num_filled_tokens < config_.block_tokens) {
            return PagedKvStatus::InvalidArgument;
        }
        if (!config_.enable_prefix_caching) {
            return PagedKvStatus::Ok;
        }

        auto hash_it = hash_to_block_.find(content_hash);
        if (hash_it != hash_to_block_.end()) {
            const uint32_t canonical_bid = hash_it->second;
            if (canonical_bid == cur_bid) {
                return PagedKvStatus::Ok;
            }
            BlockSlot& canon_slot = blocks_[canonical_bid];
            if (canon_slot.meta.ref_count == std::numeric_limits<uint32_t>::max()) {
                return PagedKvStatus::Overflow;
            }
            if (canon_slot.meta.ref_count == 0) {
                resurrect_evictable_block(canonical_bid);
            } else {
                ++canon_slot.meta.ref_count;
            }
            seq.block_table[logical_block_idx] = canonical_bid;
            release_block_ref(cur_bid);
            ++prefix_cache_hits_;
            return PagedKvStatus::Ok;
        }

        if (cur_slot.meta.has_content_hash && cur_slot.meta.content_hash != content_hash) {
            if (cur_slot.meta.ref_count > 1) {
                return PagedKvStatus::InvalidArgument;
            }
            invalidate_block_hash(cur_bid);
        }
        cur_slot.meta.content_hash = content_hash;
        cur_slot.meta.has_content_hash = true;
        hash_to_block_.emplace(content_hash, cur_bid);
        return PagedKvStatus::Ok;
    }

    // Lookup a cached physical block ID by content hash (does not mutate ref-counts).
    std::optional<uint32_t> lookup_cached_block(uint64_t content_hash) const noexcept {
        if (!valid_ || !config_.enable_prefix_caching) {
            return std::nullopt;
        }
        auto it = hash_to_block_.find(content_hash);
        if (it == hash_to_block_.end()) {
            return std::nullopt;
        }
        return it->second;
    }

    // Attach an existing cached prefix block directly onto a sequence whose
    // current token count is block-aligned, resurrecting it from the evictable
    // LRU pool if necessary.
    PagedKvStatus attach_cached_block(uint64_t seq_id, uint64_t content_hash) {
        if (!valid_) {
            return PagedKvStatus::InvalidConfig;
        }
        if (!config_.enable_prefix_caching) {
            return PagedKvStatus::CacheMiss;
        }
        if (seq_id == kPagedKvInvalidSeqId) {
            return PagedKvStatus::InvalidSequenceId;
        }
        auto seq_it = sequences_.find(seq_id);
        if (seq_it == sequences_.end()) {
            return PagedKvStatus::SequenceNotFound;
        }
        SequenceState& seq = seq_it->second;
        if (seq.num_tokens % config_.block_tokens != 0) {
            return PagedKvStatus::InvalidArgument;
        }
        if (seq.num_tokens > std::numeric_limits<uint64_t>::max() - config_.block_tokens) {
            return PagedKvStatus::Overflow;
        }

        auto hash_it = hash_to_block_.find(content_hash);
        if (hash_it == hash_to_block_.end()) {
            return PagedKvStatus::CacheMiss;
        }
        const uint32_t bid = hash_it->second;
        BlockSlot& slot = blocks_[bid];
        if (slot.meta.ref_count == std::numeric_limits<uint32_t>::max()) {
            return PagedKvStatus::Overflow;
        }
        if (slot.meta.ref_count == 0) {
            resurrect_evictable_block(bid);
        } else {
            ++slot.meta.ref_count;
        }
        seq.block_table.push_back(bid);
        seq.num_tokens += config_.block_tokens;
        ++prefix_cache_hits_;
        return PagedKvStatus::Ok;
    }

    // Read-only introspection helpers.
    std::optional<std::vector<uint32_t>> get_block_table(uint64_t seq_id) const {
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return std::nullopt;
        }
        return it->second.block_table;
    }

    std::optional<uint64_t> get_sequence_tokens(uint64_t seq_id) const noexcept {
        auto it = sequences_.find(seq_id);
        if (it == sequences_.end()) {
            return std::nullopt;
        }
        return it->second.num_tokens;
    }

    std::optional<PagedKvBlockMeta> get_block_meta(uint32_t block_id) const noexcept {
        if (!valid_ || block_id >= blocks_.size()) {
            return std::nullopt;
        }
        return blocks_[block_id].meta;
    }

    bool has_sequence(uint64_t seq_id) const noexcept {
        return sequences_.find(seq_id) != sequences_.end();
    }

private:
    struct BlockSlot {
        PagedKvBlockMeta meta{};
        bool in_evictable_lru = false;
        std::list<uint32_t>::iterator evictable_it{};
    };

    struct TierPool {
        uint32_t capacity = 0;
        uint32_t used = 0;
        std::vector<uint32_t> uncached_free;
        std::list<uint32_t> evictable_lru;
    };

    struct SequenceState {
        uint64_t num_tokens = 0;
        std::vector<uint32_t> block_table;
    };

    void init_pools() {
        valid_ = false;
        if (config_.block_tokens == 0) {
            return;
        }
        if (!std::isfinite(config_.watermark_ratio) ||
            config_.watermark_ratio < 0.0 ||
            config_.watermark_ratio >= 1.0) {
            return;
        }

        const uint64_t total_u64 =
            static_cast<uint64_t>(config_.primary_gpu_blocks) +
            static_cast<uint64_t>(config_.secondary_gpu_blocks) +
            static_cast<uint64_t>(config_.pinned_ram_blocks);
        if (total_u64 == 0 ||
            total_u64 >= static_cast<uint64_t>(kPagedKvInvalidBlockId)) {
            return;
        }

        const uint32_t allocatable = config_.primary_gpu_blocks +
                                     config_.secondary_gpu_blocks +
                                     (config_.allow_ram_spillover ? config_.pinned_ram_blocks : 0U);
        if (allocatable == 0) {
            return;
        }

        total_blocks_ = static_cast<uint32_t>(total_u64);
        watermark_blocks_ = static_cast<uint32_t>(
            std::ceil(static_cast<double>(allocatable) * config_.watermark_ratio));
        if (watermark_blocks_ > allocatable) {
            watermark_blocks_ = allocatable;
        }

        blocks_.resize(total_blocks_);
        const std::array<uint32_t, kPagedKvTierCount> caps = {
            config_.primary_gpu_blocks,
            config_.secondary_gpu_blocks,
            config_.pinned_ram_blocks,
        };

        uint32_t next_global_id = 0;
        for (size_t t = 0; t < kPagedKvTierCount; ++t) {
            TierPool& pool = tiers_[t];
            pool.capacity = caps[t];
            pool.used = 0;
            pool.uncached_free.reserve(caps[t]);
            const auto tier = static_cast<PagedKvTier>(t);
            for (uint32_t local = caps[t]; local > 0; --local) {
                const uint32_t local_idx = local - 1;
                const uint32_t gid = next_global_id + local_idx;
                BlockSlot& slot = blocks_[gid];
                slot.meta.block_id = gid;
                slot.meta.tier_local_id = local_idx;
                slot.meta.tier = tier;
                slot.meta.ref_count = 0;
                slot.meta.num_filled_tokens = 0;
                slot.meta.content_hash = 0;
                slot.meta.has_content_hash = false;
                slot.in_evictable_lru = false;
                pool.uncached_free.push_back(gid);
            }
            next_global_id += caps[t];
        }

        valid_ = true;
    }

    bool tokens_to_blocks_checked(uint64_t num_tokens, uint32_t& out_blocks) const noexcept {
        if (num_tokens == 0) {
            out_blocks = 0;
            return true;
        }
        const uint64_t b = (num_tokens - 1ULL) / static_cast<uint64_t>(config_.block_tokens) + 1ULL;
        if (b > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
            return false;
        }
        out_blocks = static_cast<uint32_t>(b);
        return true;
    }

    uint32_t available_blocks_for_allocation() const noexcept {
        uint32_t avail = (tiers_[0].capacity - tiers_[0].used) +
                         (tiers_[1].capacity - tiers_[1].used);
        if (config_.allow_ram_spillover) {
            avail += (tiers_[2].capacity - tiers_[2].used);
        }
        return avail;
    }

    // Acquires a single physical block following strict tier priority:
    // PrimaryGpu (RX 7800 XT) -> SecondaryGpu (RTX 3060) -> PinnedRam (DDR5).
    uint32_t acquire_block_any_tier() noexcept {
        const size_t max_tier = config_.allow_ram_spillover ? kPagedKvTierCount : 2;
        for (size_t t = 0; t < max_tier; ++t) {
            const uint32_t bid = acquire_block_from_tier(t);
            if (bid != kPagedKvInvalidBlockId) {
                return bid;
            }
        }
        return kPagedKvInvalidBlockId;
    }

    uint32_t acquire_block_from_tier(size_t tier_idx) noexcept {
        TierPool& pool = tiers_[tier_idx];
        uint32_t bid = kPagedKvInvalidBlockId;

        if (!pool.uncached_free.empty()) {
            bid = pool.uncached_free.back();
            pool.uncached_free.pop_back();
        } else if (!pool.evictable_lru.empty()) {
            bid = pool.evictable_lru.front();
            pool.evictable_lru.pop_front();
            blocks_[bid].in_evictable_lru = false;
            invalidate_block_hash(bid);
            ++prefix_cache_evictions_;
        } else {
            return kPagedKvInvalidBlockId;
        }

        BlockSlot& slot = blocks_[bid];
        slot.meta.ref_count = 1;
        slot.meta.num_filled_tokens = 0;
        ++pool.used;
        ++total_used_blocks_;
        ++total_allocations_;
        return bid;
    }

    void resurrect_evictable_block(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        TierPool& pool = tiers_[paged_kv_tier_index(slot.meta.tier)];
        if (slot.in_evictable_lru) {
            pool.evictable_lru.erase(slot.evictable_it);
            slot.in_evictable_lru = false;
        }
        slot.meta.ref_count = 1;
        ++pool.used;
        ++total_used_blocks_;
        ++total_allocations_;
    }

    void release_block_ref(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        if (slot.meta.ref_count == 0) {
            return;
        }
        --slot.meta.ref_count;
        if (slot.meta.ref_count > 0) {
            return;
        }

        TierPool& pool = tiers_[paged_kv_tier_index(slot.meta.tier)];
        --pool.used;
        --total_used_blocks_;
        ++total_frees_;

        if (config_.enable_prefix_caching && slot.meta.has_content_hash) {
            pool.evictable_lru.push_back(bid);
            slot.evictable_it = std::prev(pool.evictable_lru.end());
            slot.in_evictable_lru = true;
        } else {
            slot.meta.num_filled_tokens = 0;
            pool.uncached_free.push_back(bid);
        }
    }

    void rollback_acquired_blocks(const std::vector<uint32_t>& acquired) noexcept {
        for (auto it = acquired.rbegin(); it != acquired.rend(); ++it) {
            invalidate_block_hash(*it);
            release_block_ref(*it);
        }
    }

    void invalidate_block_hash(uint32_t bid) noexcept {
        BlockSlot& slot = blocks_[bid];
        if (!slot.meta.has_content_hash) {
            return;
        }
        auto it = hash_to_block_.find(slot.meta.content_hash);
        if (it != hash_to_block_.end() && it->second == bid) {
            hash_to_block_.erase(it);
        }
        slot.meta.content_hash = 0;
        slot.meta.has_content_hash = false;
    }

    PagedKvBlockConfig config_{};
    bool valid_ = false;
    uint32_t total_blocks_ = 0;
    uint32_t total_used_blocks_ = 0;
    uint32_t watermark_blocks_ = 0;

    std::vector<BlockSlot> blocks_;
    std::array<TierPool, kPagedKvTierCount> tiers_{};
    std::unordered_map<uint64_t, SequenceState> sequences_;
    std::unordered_map<uint64_t, uint32_t> hash_to_block_;

    uint64_t total_allocations_ = 0;
    uint64_t total_frees_ = 0;
    uint64_t total_forks_ = 0;
    uint64_t total_cow_copies_ = 0;
    uint64_t prefix_cache_hits_ = 0;
    uint64_t prefix_cache_evictions_ = 0;
    uint64_t oom_rollbacks_ = 0;
};

}  // namespace strata::core
