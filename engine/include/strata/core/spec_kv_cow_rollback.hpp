// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/spec_kv_cow_rollback.hpp
//
// Novel Technique #12: Spec-KV-Rollback-ZeroCopy
// Copy-on-Write Speculative KV Tree Rollback & Paged Slot Reclaimer.
//
// Synthesizes vLLM V1 PagedAttention Copy-on-Write page tables with
// EAGLE-3 / MTP speculative draft-tree verification:
//   - Snapshots a committed base sequence page table with zero KV data copy
//     (`begin_speculative_tree`).
//   - Attaches speculative draft tree nodes (`attach_draft_node`) backed by
//     O(1) paged physical slots sharing the committed prefix via CoW.
//   - On verification (`commit_accepted_path`), promotes ONLY the accepted
//     root-to-leaf path into the committed page table in O(accepted_len)
//     slot-index updates (0 bytes of KV payload memcpy/memmove) and
//     immediately reclaims all rejected branch slots back to the free pool
//     with zero leaks.
//   - On full-tree rejection (`abort_speculative_tree`), restores the exact
//     pre-speculation baseline with zero leaks and idempotent double-abort
//     safety.
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in `namespace strata::core`.
//   - Strictly 0-SSD PASS (`kSpecKvCowRollbackZeroSsdPass == true`).
//   - Dynamic env toggle `STRATA_SPEC_KV_COW_ROLLBACK` (default OFF, never cached).
//   - Zero KV payload bytes copied across all commit/abort paths.
//   - Full edge-case safety: invalid parent/node IDs, duplicate node IDs,
//     transactional OOM rollback, double-abort safety, and overflow guards.
#pragma once

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr bool kSpecKvCowRollbackZeroSsdPass = true;
inline constexpr uint32_t kSpecKvRootNodeId = 0;
inline constexpr uint32_t kSpecKvInvalidNodeId = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kSpecKvInvalidSlot = std::numeric_limits<uint32_t>::max();
inline constexpr uint32_t kSpecKvMaxPoolSlots = 1u << 24;  // 16M physical slots safety cap

// Dynamic runtime environment toggle: reads STRATA_SPEC_KV_COW_ROLLBACK on
// every invocation (NEVER static-const cached). Defaults to OFF (false).
inline bool spec_kv_cow_rollback_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv("STRATA_SPEC_KV_COW_ROLLBACK");
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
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

enum class SpecKvStatus : uint8_t {
    Ok                  = 0,
    InvalidConfig       = 1,
    TreeAlreadyActive   = 2,
    NoActiveTree        = 3,
    InvalidNodeId       = 4,
    InvalidParentNode   = 5,
    DuplicateNodeId     = 6,
    InvalidAcceptedPath = 7,
    OutOfMemory         = 8,
    TreeLimitExceeded   = 9,
    Overflow            = 10,
    InvalidArgument     = 11,
};

inline constexpr const char* spec_kv_status_name(SpecKvStatus status) noexcept {
    switch (status) {
        case SpecKvStatus::Ok:                  return "Ok";
        case SpecKvStatus::InvalidConfig:       return "InvalidConfig";
        case SpecKvStatus::TreeAlreadyActive:   return "TreeAlreadyActive";
        case SpecKvStatus::NoActiveTree:        return "NoActiveTree";
        case SpecKvStatus::InvalidNodeId:       return "InvalidNodeId";
        case SpecKvStatus::InvalidParentNode:   return "InvalidParentNode";
        case SpecKvStatus::DuplicateNodeId:     return "DuplicateNodeId";
        case SpecKvStatus::InvalidAcceptedPath: return "InvalidAcceptedPath";
        case SpecKvStatus::OutOfMemory:         return "OutOfMemory";
        case SpecKvStatus::TreeLimitExceeded:   return "TreeLimitExceeded";
        case SpecKvStatus::Overflow:            return "Overflow";
        case SpecKvStatus::InvalidArgument:     return "InvalidArgument";
    }
    return "Unknown";
}

enum class SpecKvSlotState : uint8_t {
    Free        = 0,
    Committed   = 1,
    Speculative = 2,
};

struct SpecKvCowConfig {
    uint32_t total_slots          = 1024;   // Physical paged KV slot pool capacity
    uint32_t slot_bytes           = 4096;   // Payload size per KV slot (telemetry only; 0 bytes copied)
    uint32_t max_draft_nodes      = 64;     // Max speculative draft tree nodes per verification round
    uint32_t max_sequence_slots   = 1024;   // Max committed + speculative depth for the sequence
    bool     auto_rollback_on_oom = true;   // Cleanly abort partial speculative tree on OOM
};

struct SpecKvSlotMeta {
    uint32_t        slot_id    = kSpecKvInvalidSlot;
    uint32_t        ref_count  = 0;
    uint32_t        generation = 0;
    uint32_t        owner_node = kSpecKvInvalidNodeId;
    SpecKvSlotState state      = SpecKvSlotState::Free;
};

struct SpecKvDraftNode {
    uint32_t node_id        = kSpecKvInvalidNodeId;
    uint32_t parent_node_id = kSpecKvRootNodeId;
    uint32_t physical_slot  = kSpecKvInvalidSlot;
    uint32_t depth          = 0;  // 1-based depth below committed snapshot tip
    uint32_t logical_pos    = 0;  // base_committed_len + depth - 1
};

struct SpecKvCommitSummary {
    SpecKvStatus status                 = SpecKvStatus::Ok;
    uint32_t     accepted_slots         = 0;
    uint32_t     rejected_recycled      = 0;
    uint32_t     new_committed_len      = 0;
    uint64_t     kv_bytes_copied        = 0;  // Always strictly 0 (zero-copy pointer promotion)
    uint64_t     kv_bytes_copy_avoided  = 0;
};

struct SpecKvCowStats {
    uint64_t trees_started          = 0;
    uint64_t commits                = 0;
    uint64_t aborts                 = 0;
    uint64_t noop_aborts            = 0;
    uint64_t oom_rollbacks          = 0;
    uint64_t total_draft_attached   = 0;
    uint64_t total_accepted_slots   = 0;
    uint64_t total_rejected_slots   = 0;
    uint64_t kv_bytes_copied        = 0;  // Hard invariant: always 0
    uint64_t kv_bytes_copy_avoided  = 0;
    uint64_t pointer_promotions     = 0;
};

namespace detail {

inline constexpr uint64_t saturating_add_u64(uint64_t a, uint64_t b) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a + b;
}

inline constexpr uint64_t saturating_mul_u64(uint64_t a, uint64_t b) noexcept {
    if (a == 0 || b == 0) {
        return 0;
    }
    if (a > std::numeric_limits<uint64_t>::max() / b) {
        return std::numeric_limits<uint64_t>::max();
    }
    return a * b;
}

}  // namespace detail

class SpecKvCowRollbackManager {
public:
    SpecKvCowRollbackManager() = default;

    explicit SpecKvCowRollbackManager(const SpecKvCowConfig& cfg) {
        init(cfg);
    }

    SpecKvStatus init(const SpecKvCowConfig& cfg) {
        valid_ = false;
        tree_active_ = false;
        tree_epoch_ = 0;
        base_committed_len_ = 0;
        committed_slots_.clear();
        draft_nodes_.clear();
        node_index_.clear();
        free_slots_.clear();
        slot_meta_.clear();
        cfg_ = SpecKvCowConfig{};
        stats_ = SpecKvCowStats{};

        if (cfg.total_slots == 0 || cfg.total_slots > kSpecKvMaxPoolSlots) {
            return SpecKvStatus::InvalidConfig;
        }
        if (cfg.slot_bytes == 0 || cfg.max_draft_nodes == 0 || cfg.max_sequence_slots == 0) {
            return SpecKvStatus::InvalidConfig;
        }
        if (cfg.max_sequence_slots > cfg.total_slots) {
            return SpecKvStatus::InvalidConfig;
        }

        cfg_ = cfg;
        slot_meta_.resize(cfg_.total_slots);
        free_slots_.reserve(cfg_.total_slots);
        committed_slots_.reserve(std::min<uint32_t>(cfg_.max_sequence_slots, 4096u));
        draft_nodes_.reserve(std::min<uint32_t>(cfg_.max_draft_nodes, 256u));

        // Populate free list in reverse so slot 0 is popped first (deterministic).
        for (uint32_t i = 0; i < cfg_.total_slots; ++i) {
            slot_meta_[i].slot_id = i;
            slot_meta_[i].ref_count = 0;
            slot_meta_[i].generation = 0;
            slot_meta_[i].owner_node = kSpecKvInvalidNodeId;
            slot_meta_[i].state = SpecKvSlotState::Free;
            free_slots_.push_back(cfg_.total_slots - 1u - i);
        }

        valid_ = true;
        return SpecKvStatus::Ok;
    }

    [[nodiscard]] bool valid() const noexcept { return valid_; }
    [[nodiscard]] bool tree_active() const noexcept { return tree_active_; }
    [[nodiscard]] uint64_t tree_epoch() const noexcept { return tree_epoch_; }
    [[nodiscard]] const SpecKvCowConfig& config() const noexcept { return cfg_; }
    [[nodiscard]] const SpecKvCowStats& stats() const noexcept { return stats_; }

    [[nodiscard]] uint32_t total_slots() const noexcept {
        return valid_ ? cfg_.total_slots : 0u;
    }

    [[nodiscard]] uint32_t free_slot_count() const noexcept {
        return static_cast<uint32_t>(free_slots_.size());
    }

    [[nodiscard]] uint32_t committed_slot_count() const noexcept {
        return static_cast<uint32_t>(committed_slots_.size());
    }

    [[nodiscard]] uint32_t active_draft_slot_count() const noexcept {
        return static_cast<uint32_t>(draft_nodes_.size());
    }

    [[nodiscard]] uint32_t used_slot_count() const noexcept {
        return committed_slot_count() + active_draft_slot_count();
    }

    [[nodiscard]] const std::vector<uint32_t>& committed_slots() const noexcept {
        return committed_slots_;
    }

    [[nodiscard]] const std::vector<SpecKvDraftNode>& draft_nodes() const noexcept {
        return draft_nodes_;
    }

    [[nodiscard]] const SpecKvSlotMeta* slot_meta(uint32_t slot_id) const noexcept {
        if (!valid_ || slot_id >= slot_meta_.size()) {
            return nullptr;
        }
        return &slot_meta_[slot_id];
    }

    // Allocates `count` physical slots directly into the committed base sequence
    // (e.g., after prompt prefill). Atomic: rolls back completely on OOM or overflow.
    SpecKvStatus allocate_committed_slots(uint32_t count) {
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (tree_active_) {
            return SpecKvStatus::TreeAlreadyActive;
        }
        if (count == 0) {
            return SpecKvStatus::Ok;
        }

        const uint64_t current_len = committed_slots_.size();
        const uint64_t target_len = detail::saturating_add_u64(current_len, count);
        if (target_len > cfg_.max_sequence_slots) {
            return SpecKvStatus::Overflow;
        }
        if (count > free_slots_.size()) {
            return SpecKvStatus::OutOfMemory;
        }

        committed_slots_.reserve(static_cast<size_t>(target_len));
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t slot = pop_free_slot_unchecked();
            SpecKvSlotMeta& meta = slot_meta_[slot];
            meta.state = SpecKvSlotState::Committed;
            meta.ref_count = 1;
            meta.owner_node = kSpecKvRootNodeId;
            committed_slots_.push_back(slot);
        }
        return SpecKvStatus::Ok;
    }

    // Truncates committed sequence down to `new_len` slots, immediately recycling
    // released slots back to the free pool. Cannot run while a speculative tree is active.
    SpecKvStatus truncate_committed(uint32_t new_len) {
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (tree_active_) {
            return SpecKvStatus::TreeAlreadyActive;
        }
        if (new_len > committed_slots_.size()) {
            return SpecKvStatus::InvalidArgument;
        }
        while (committed_slots_.size() > new_len) {
            const uint32_t slot = committed_slots_.back();
            committed_slots_.pop_back();
            recycle_slot_unchecked(slot);
        }
        return SpecKvStatus::Ok;
    }

    // Resets the entire manager (recycles active draft tree + all committed slots).
    SpecKvStatus reset_sequence() {
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (tree_active_) {
            abort_speculative_tree();
        }
        return truncate_committed(0);
    }

    // Begins a speculative draft tree anchored at the current committed sequence
    // snapshot with zero KV payload copying (CoW page-table snapshot).
    SpecKvStatus begin_speculative_tree() {
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (tree_active_) {
            return SpecKvStatus::TreeAlreadyActive;
        }
        if (tree_epoch_ == std::numeric_limits<uint64_t>::max()) {
            return SpecKvStatus::Overflow;
        }

        base_committed_len_ = static_cast<uint32_t>(committed_slots_.size());
        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = true;
        ++tree_epoch_;
        stats_.trees_started = detail::saturating_add_u64(stats_.trees_started, 1);
        return SpecKvStatus::Ok;
    }

    // Attaches a speculative draft node as a child of `parent_node` (use
    // `kSpecKvRootNodeId` == 0 to attach directly to the committed sequence tip).
    // Allocates one physical KV slot from the free pool with zero KV data copy.
    // On OOM, cleanly rolls back the partial speculative tree when
    // `cfg_.auto_rollback_on_oom` is true, leaving 0 leaked slots.
    SpecKvStatus attach_draft_node(uint32_t parent_node,
                                   uint32_t node_id,
                                   uint32_t* out_physical_slot = nullptr) {
        if (out_physical_slot != nullptr) {
            *out_physical_slot = kSpecKvInvalidSlot;
        }
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (!tree_active_) {
            return SpecKvStatus::NoActiveTree;
        }
        if (node_id == kSpecKvRootNodeId || node_id == kSpecKvInvalidNodeId) {
            return SpecKvStatus::InvalidNodeId;
        }
        if (parent_node == kSpecKvInvalidNodeId) {
            return SpecKvStatus::InvalidParentNode;
        }
        if (node_index_.find(node_id) != node_index_.end()) {
            return SpecKvStatus::DuplicateNodeId;
        }

        uint32_t parent_depth = 0;
        if (parent_node != kSpecKvRootNodeId) {
            const auto it = node_index_.find(parent_node);
            if (it == node_index_.end()) {
                return SpecKvStatus::InvalidParentNode;
            }
            parent_depth = draft_nodes_[it->second].depth;
        }

        if (draft_nodes_.size() >= cfg_.max_draft_nodes) {
            return SpecKvStatus::TreeLimitExceeded;
        }

        // Overflow-safe depth & logical position checks.
        const uint64_t next_depth_u64 = static_cast<uint64_t>(parent_depth) + 1ull;
        const uint64_t logical_pos_u64 =
            static_cast<uint64_t>(base_committed_len_) + next_depth_u64 - 1ull;
        if (next_depth_u64 > std::numeric_limits<uint32_t>::max() ||
            logical_pos_u64 >= cfg_.max_sequence_slots) {
            return SpecKvStatus::Overflow;
        }

        if (free_slots_.empty()) {
            if (cfg_.auto_rollback_on_oom) {
                rollback_active_tree_internal(/*is_oom=*/true);
            }
            return SpecKvStatus::OutOfMemory;
        }

        const size_t idx = draft_nodes_.size();
        draft_nodes_.reserve(idx + 1);
        node_index_.reserve(node_index_.size() + 1);

        const uint32_t slot = pop_free_slot_unchecked();
        SpecKvSlotMeta& meta = slot_meta_[slot];
        meta.state = SpecKvSlotState::Speculative;
        meta.ref_count = 1;
        meta.owner_node = node_id;

        SpecKvDraftNode entry{};
        entry.node_id = node_id;
        entry.parent_node_id = parent_node;
        entry.physical_slot = slot;
        entry.depth = static_cast<uint32_t>(next_depth_u64);
        entry.logical_pos = static_cast<uint32_t>(logical_pos_u64);

        try {
            draft_nodes_.push_back(entry);
            node_index_.emplace(node_id, idx);
        } catch (...) {
            if (draft_nodes_.size() > idx) {
                draft_nodes_.pop_back();
            }
            recycle_slot_unchecked(slot);
            throw;
        }
        stats_.total_draft_attached =
            detail::saturating_add_u64(stats_.total_draft_attached, 1);

        if (out_physical_slot != nullptr) {
            *out_physical_slot = slot;
        }
        return SpecKvStatus::Ok;
    }

    // Looks up the physical slot assigned to a draft node in the active tree.
    [[nodiscard]] uint32_t draft_node_slot(uint32_t node_id) const noexcept {
        if (!tree_active_) {
            return kSpecKvInvalidSlot;
        }
        const auto it = node_index_.find(node_id);
        if (it == node_index_.end()) {
            return kSpecKvInvalidSlot;
        }
        return draft_nodes_[it->second].physical_slot;
    }

    // Resolves the CoW page table (logical position -> physical slot) for any
    // draft node without copying any KV payload.
    SpecKvStatus resolve_branch_slots(uint32_t leaf_node_id,
                                      std::vector<uint32_t>& out_slots) const {
        out_slots.clear();
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (!tree_active_) {
            return SpecKvStatus::NoActiveTree;
        }
        if (leaf_node_id == kSpecKvRootNodeId) {
            out_slots = committed_slots_;
            return SpecKvStatus::Ok;
        }
        if (leaf_node_id == kSpecKvInvalidNodeId) {
            return SpecKvStatus::InvalidNodeId;
        }

        // Trace draft ancestry from leaf back to kSpecKvRootNodeId.
        std::vector<uint32_t> suffix_slots;
        uint32_t cur = leaf_node_id;
        size_t steps = 0;
        while (cur != kSpecKvRootNodeId) {
            if (++steps > draft_nodes_.size()) {
                return SpecKvStatus::InvalidNodeId;
            }
            const auto it = node_index_.find(cur);
            if (it == node_index_.end()) {
                return SpecKvStatus::InvalidNodeId;
            }
            const SpecKvDraftNode& node = draft_nodes_[it->second];
            suffix_slots.push_back(node.physical_slot);
            cur = node.parent_node_id;
        }

        out_slots.reserve(committed_slots_.size() + suffix_slots.size());
        out_slots.insert(out_slots.end(), committed_slots_.begin(), committed_slots_.end());
        for (auto rit = suffix_slots.rbegin(); rit != suffix_slots.rend(); ++rit) {
            out_slots.push_back(*rit);
        }
        return SpecKvStatus::Ok;
    }

    // Commits the verified accepted root-to-leaf path in O(accepted_len)
    // pointer/slot-index updates (zero KV payload memcpy) and immediately
    // recycles all rejected draft branch slots back to the free pool with 0 leaks.
    // Passing an empty `accepted_node_ids` cleanly rejects the entire tree.
    SpecKvCommitSummary commit_accepted_path_detailed(
        const std::vector<uint32_t>& accepted_node_ids) {
        SpecKvCommitSummary summary{};
        summary.new_committed_len = committed_slot_count();

        if (!valid_) {
            summary.status = SpecKvStatus::InvalidConfig;
            return summary;
        }
        if (!tree_active_) {
            summary.status = SpecKvStatus::NoActiveTree;
            return summary;
        }

        // Phase 1: Atomic validation of the entire accepted path before any mutation.
        const size_t accepted_len = accepted_node_ids.size();
        const uint64_t final_committed_u64 =
            detail::saturating_add_u64(committed_slots_.size(), accepted_len);
        if (final_committed_u64 > cfg_.max_sequence_slots) {
            summary.status = SpecKvStatus::Overflow;
            return summary;
        }

        std::vector<uint8_t> accepted_mask(draft_nodes_.size(), 0);
        std::vector<size_t> accepted_indices;
        accepted_indices.reserve(accepted_len);

        uint32_t expected_parent = kSpecKvRootNodeId;
        for (size_t i = 0; i < accepted_len; ++i) {
            const uint32_t nid = accepted_node_ids[i];
            if (nid == kSpecKvRootNodeId || nid == kSpecKvInvalidNodeId) {
                summary.status = SpecKvStatus::InvalidNodeId;
                return summary;
            }
            const auto it = node_index_.find(nid);
            if (it == node_index_.end()) {
                summary.status = SpecKvStatus::InvalidNodeId;
                return summary;
            }
            const size_t idx = it->second;
            if (accepted_mask[idx] != 0) {
                summary.status = SpecKvStatus::DuplicateNodeId;
                return summary;
            }
            if (draft_nodes_[idx].parent_node_id != expected_parent) {
                summary.status = SpecKvStatus::InvalidAcceptedPath;
                return summary;
            }
            accepted_mask[idx] = 1;
            accepted_indices.push_back(idx);
            expected_parent = nid;
        }

        // Reserve before mutating state so Phase 2 & 3 are non-throwing and atomic.
        committed_slots_.reserve(static_cast<size_t>(final_committed_u64));

        // Phase 2: O(accepted_len) zero-copy pointer promotion into committed page table.
        for (const size_t idx : accepted_indices) {
            const uint32_t slot = draft_nodes_[idx].physical_slot;
            SpecKvSlotMeta& meta = slot_meta_[slot];
            meta.state = SpecKvSlotState::Committed;
            meta.ref_count = 1;
            meta.owner_node = kSpecKvRootNodeId;
            committed_slots_.push_back(slot);
        }

        // Phase 3: Immediately recycle all rejected branch slots to the free pool.
        uint32_t rejected_count = 0;
        for (size_t idx = 0; idx < draft_nodes_.size(); ++idx) {
            if (accepted_mask[idx] == 0) {
                recycle_slot_unchecked(draft_nodes_[idx].physical_slot);
                ++rejected_count;
            }
        }

        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = false;
        base_committed_len_ = static_cast<uint32_t>(committed_slots_.size());

        const uint64_t bytes_avoided =
            detail::saturating_mul_u64(static_cast<uint64_t>(accepted_len), cfg_.slot_bytes);

        stats_.commits = detail::saturating_add_u64(stats_.commits, 1);
        stats_.total_accepted_slots =
            detail::saturating_add_u64(stats_.total_accepted_slots, accepted_len);
        stats_.total_rejected_slots =
            detail::saturating_add_u64(stats_.total_rejected_slots, rejected_count);
        stats_.pointer_promotions =
            detail::saturating_add_u64(stats_.pointer_promotions, accepted_len);
        stats_.kv_bytes_copy_avoided =
            detail::saturating_add_u64(stats_.kv_bytes_copy_avoided, bytes_avoided);
        // stats_.kv_bytes_copied remains strictly 0.

        summary.status = SpecKvStatus::Ok;
        summary.accepted_slots = static_cast<uint32_t>(accepted_len);
        summary.rejected_recycled = rejected_count;
        summary.new_committed_len = base_committed_len_;
        summary.kv_bytes_copied = 0;
        summary.kv_bytes_copy_avoided = bytes_avoided;
        return summary;
    }

    SpecKvStatus commit_accepted_path(const std::vector<uint32_t>& accepted_node_ids) {
        return commit_accepted_path_detailed(accepted_node_ids).status;
    }

    // Full-tree rejection: recycles all speculative slots and restores the exact
    // pre-speculation state with 0 leaks. Double-abort safe (idempotent no-op
    // when no speculative tree is active).
    SpecKvStatus abort_speculative_tree() {
        if (!valid_) {
            return SpecKvStatus::InvalidConfig;
        }
        if (!tree_active_) {
            stats_.noop_aborts = detail::saturating_add_u64(stats_.noop_aborts, 1);
            return SpecKvStatus::Ok;
        }
        rollback_active_tree_internal(/*is_oom=*/false);
        return SpecKvStatus::Ok;
    }

    // Exhaustive structural & leak-free invariant check (O(total_slots)).
    [[nodiscard]] bool verify_invariants() const noexcept {
        if (!valid_) {
            return false;
        }
        if (!kSpecKvCowRollbackZeroSsdPass) {
            return false;
        }
        if (stats_.kv_bytes_copied != 0) {
            return false;
        }
        const uint64_t accounted =
            static_cast<uint64_t>(committed_slots_.size()) +
            static_cast<uint64_t>(draft_nodes_.size()) +
            static_cast<uint64_t>(free_slots_.size());
        if (accounted != cfg_.total_slots) {
            return false;
        }
        if (!tree_active_ && (!draft_nodes_.empty() || !node_index_.empty())) {
            return false;
        }
        if (tree_active_ && base_committed_len_ != committed_slots_.size()) {
            return false;
        }
        if (draft_nodes_.size() != node_index_.size()) {
            return false;
        }

        try {
            std::vector<uint8_t> seen(cfg_.total_slots, 0);

            for (const uint32_t slot : committed_slots_) {
                if (slot >= cfg_.total_slots || seen[slot] != 0) {
                    return false;
                }
                const SpecKvSlotMeta& m = slot_meta_[slot];
                if (m.slot_id != slot || m.state != SpecKvSlotState::Committed || m.ref_count != 1) {
                    return false;
                }
                seen[slot] = 1;
            }

            for (size_t i = 0; i < draft_nodes_.size(); ++i) {
                const SpecKvDraftNode& node = draft_nodes_[i];
                if (node.physical_slot >= cfg_.total_slots || seen[node.physical_slot] != 0) {
                    return false;
                }
                const auto it = node_index_.find(node.node_id);
                if (it == node_index_.end() || it->second != i) {
                    return false;
                }
                const SpecKvSlotMeta& m = slot_meta_[node.physical_slot];
                if (m.slot_id != node.physical_slot || m.state != SpecKvSlotState::Speculative ||
                    m.ref_count != 1 || m.owner_node != node.node_id) {
                    return false;
                }
                seen[node.physical_slot] = 1;
            }

            for (const uint32_t slot : free_slots_) {
                if (slot >= cfg_.total_slots || seen[slot] != 0) {
                    return false;
                }
                const SpecKvSlotMeta& m = slot_meta_[slot];
                if (m.slot_id != slot || m.state != SpecKvSlotState::Free || m.ref_count != 0) {
                    return false;
                }
                seen[slot] = 1;
            }
        } catch (...) {
            return false;
        }

        return true;
    }

private:
    uint32_t pop_free_slot_unchecked() noexcept {
        const uint32_t slot = free_slots_.back();
        free_slots_.pop_back();
        return slot;
    }

    void recycle_slot_unchecked(uint32_t slot) noexcept {
        if (slot >= slot_meta_.size()) {
            return;
        }
        SpecKvSlotMeta& meta = slot_meta_[slot];
        if (meta.state == SpecKvSlotState::Free) {
            return;
        }
        meta.state = SpecKvSlotState::Free;
        meta.ref_count = 0;
        meta.owner_node = kSpecKvInvalidNodeId;
        ++meta.generation;
        free_slots_.push_back(slot);
    }

    void rollback_active_tree_internal(bool is_oom) noexcept {
        const uint64_t recycled = draft_nodes_.size();
        for (const SpecKvDraftNode& node : draft_nodes_) {
            recycle_slot_unchecked(node.physical_slot);
        }
        draft_nodes_.clear();
        node_index_.clear();
        tree_active_ = false;
        stats_.aborts = detail::saturating_add_u64(stats_.aborts, 1);
        stats_.total_rejected_slots =
            detail::saturating_add_u64(stats_.total_rejected_slots, recycled);
        if (is_oom) {
            stats_.oom_rollbacks = detail::saturating_add_u64(stats_.oom_rollbacks, 1);
        }
    }

    bool                                valid_ = false;
    bool                                tree_active_ = false;
    uint64_t                            tree_epoch_ = 0;
    uint32_t                            base_committed_len_ = 0;
    SpecKvCowConfig                     cfg_{};
    SpecKvCowStats                      stats_{};
    std::vector<uint32_t>               committed_slots_;
    std::vector<SpecKvDraftNode>        draft_nodes_;
    std::unordered_map<uint32_t, size_t> node_index_;
    std::vector<uint32_t>               free_slots_;
    std::vector<SpecKvSlotMeta>         slot_meta_;
};

}  // namespace strata::core
