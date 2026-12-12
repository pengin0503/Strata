#pragma once
// engine/include/strata/core/radix_prefix_cache.hpp
//
// Pack 19 Lane 4 (Track B: SOTA Inference Harvest):
// SGLang RadixAttention compressed token-sequence prefix tree +
// HiCache two-tier VRAM (gfx1101 16 GiB / dual-GPU 28 GiB) + Pinned DDR5 RAM
// hierarchical KV prefix cache.
//
// Strictly 0-SSD PASS: KV blocks exist only in GPU VRAM or Pinned DDR5 RAM;
// this component never performs disk/SSD I/O.
//
// C++20 header-only in namespace strata::core.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace strata::core {

// ---------------------------------------------------------------------------
// Hardware & Policy Constants (0-SSD PASS)
// ---------------------------------------------------------------------------
inline constexpr const char* kEnvRadixPrefixCache = "STRATA_RADIX_PREFIX_CACHE";
inline constexpr bool kRadixPrefixCacheZeroSsdPass = true;
inline constexpr std::uint32_t kRadixSingleGpuVramGiB = 16u;  // RX 7800 XT (gfx1101)
inline constexpr std::uint32_t kRadixDualGpuVramGiB = 28u;    // Dual-GPU (16 + 12 GiB)

using TokenId = std::int32_t;
using BlockId = std::uint64_t;
using NodeId = std::uint64_t;

inline constexpr NodeId kInvalidNodeId = 0u;
inline constexpr NodeId kRootNodeId = 1u;

// ---------------------------------------------------------------------------
// Dynamic Environment Toggle (NEVER static-const cached; default OFF)
// ---------------------------------------------------------------------------
inline bool radix_prefix_cache_enabled() noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* v = std::getenv(kEnvRadixPrefixCache);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if ((v[0] == '1' && v[1] == '\0') ||
        std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 ||
        std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0 ||
        std::strcmp(v, "yes") == 0 || std::strcmp(v, "YES") == 0) {
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Hierarchical Two-Tier Storage Enum (VRAM + Pinned DDR5 RAM only)
// ---------------------------------------------------------------------------
enum class CacheTier : std::uint8_t {
    Vram = 0,       // GPU HBM/GDDR6 VRAM (Tier 0 - hot)
    PinnedRam = 1,  // Host Pinned DDR5 RAM (Tier 1 - warm)
};

inline constexpr const char* cache_tier_name(CacheTier tier) noexcept {
    switch (tier) {
        case CacheTier::Vram:
            return "VRAM";
        case CacheTier::PinnedRam:
            return "PinnedDDR5RAM";
    }
    return "Unknown";
}

// ---------------------------------------------------------------------------
// Configuration, Results & Telemetry
// ---------------------------------------------------------------------------
struct RadixPrefixCacheConfig {
    std::size_t vram_block_capacity = 4096u;
    std::size_t ram_block_capacity = 16384u;
    // When true, insert/match_prefix dynamically check radix_prefix_cache_enabled().
    bool respect_env_toggle = false;

    static RadixPrefixCacheConfig from_env(
        std::size_t vram_cap = 4096u,
        std::size_t ram_cap = 16384u) noexcept {
        RadixPrefixCacheConfig cfg{};
        cfg.vram_block_capacity = vram_cap;
        cfg.ram_block_capacity = ram_cap;
        cfg.respect_env_toggle = true;
        return cfg;
    }
};

struct RadixInsertResult {
    bool ok = false;
    NodeId node_id = kInvalidNodeId;
    std::size_t already_present_tokens = 0u;
    std::size_t inserted_tokens = 0u;
    CacheTier inserted_tier = CacheTier::Vram;
};

struct RadixMatchResult {
    std::size_t matched_tokens = 0u;
    std::size_t vram_matched_tokens = 0u;
    std::size_t ram_matched_tokens = 0u;
    NodeId last_node_id = kRootNodeId;
    std::vector<BlockId> kv_blocks;
    std::vector<BlockId> vram_blocks;
    std::vector<BlockId> ram_blocks;
};

struct RadixPromoteResult {
    bool ok = false;
    std::size_t promoted_blocks = 0u;
    std::size_t promoted_nodes = 0u;
    std::size_t evicted_vram_blocks = 0u;
};

struct RadixCacheTelemetry {
    std::uint64_t total_lookups = 0u;
    std::uint64_t total_hits = 0u;
    std::uint64_t total_misses = 0u;
    std::uint64_t vram_hits = 0u;
    std::uint64_t ram_hits = 0u;
    std::uint64_t evictions_to_ram = 0u;
    std::uint64_t evictions_dropped = 0u;
    std::uint64_t promotions_to_vram = 0u;
    std::uint64_t prefix_tokens_reused = 0u;
    std::uint64_t vram_tokens_reused = 0u;
    std::uint64_t ram_tokens_reused = 0u;

    [[nodiscard]] double hit_rate() const noexcept {
        if (total_lookups == 0u) {
            return 0.0;
        }
        return static_cast<double>(total_hits) / static_cast<double>(total_lookups);
    }
};

// ---------------------------------------------------------------------------
// RadixPrefixCache: Compressed Radix Tree + Two-Tier HiCache (VRAM <-> RAM)
// ---------------------------------------------------------------------------
class RadixPrefixCache {
public:
    explicit RadixPrefixCache(RadixPrefixCacheConfig config = {})
        : config_(config) {
        init_root();
    }

    // Convenience constructor for explicit VRAM & Pinned RAM block capacities.
    RadixPrefixCache(std::size_t vram_block_capacity,
                     std::size_t ram_block_capacity,
                     bool respect_env_toggle = false)
        : config_{vram_block_capacity, ram_block_capacity, respect_env_toggle} {
        init_root();
    }

    [[nodiscard]] const RadixPrefixCacheConfig& config() const noexcept { return config_; }
    [[nodiscard]] const RadixCacheTelemetry& telemetry() const noexcept { return telemetry_; }
    [[nodiscard]] std::size_t vram_used_blocks() const noexcept { return vram_used_blocks_; }
    [[nodiscard]] std::size_t ram_used_blocks() const noexcept { return ram_used_blocks_; }
    [[nodiscard]] std::size_t total_used_blocks() const noexcept {
        return vram_used_blocks_ + ram_used_blocks_;
    }
    [[nodiscard]] std::size_t node_count() const noexcept { return nodes_.size(); }

    [[nodiscard]] bool is_active() const noexcept {
        return !config_.respect_env_toggle || radix_prefix_cache_enabled();
    }

    void clear() {
        nodes_.clear();
        vram_used_blocks_ = 0u;
        ram_used_blocks_ = 0u;
        next_node_id_ = kRootNodeId + 1u;
        access_tick_ = 0u;
        init_root();
    }

    void reset_telemetry() noexcept {
        telemetry_ = RadixCacheTelemetry{};
    }

    // -----------------------------------------------------------------------
    // Insert a token sequence and its 1:1 KV block IDs into the radix tree.
    // Performs edge splitting on partial prefix overlap and LRU eviction if
    // the target tier exceeds capacity.
    // -----------------------------------------------------------------------
    RadixInsertResult insert(std::span<const TokenId> tokens,
                             std::span<const BlockId> kv_blocks,
                             CacheTier tier = CacheTier::Vram) {
        RadixInsertResult res{};
        if (!is_active()) {
            return res;
        }
        if (tokens.size() != kv_blocks.size()) {
            return res;
        }
        if (tokens.empty()) {
            res.ok = true;
            res.node_id = kRootNodeId;
            res.inserted_tier = tier;
            return res;
        }

        // Walk the tree iteratively to find the deepest matching prefix.
        NodeId curr_id = kRootNodeId;
        NodeId split_mid_id = kInvalidNodeId;
        NodeId split_child_id = kInvalidNodeId;
        std::size_t pos = 0u;
        while (pos < tokens.size()) {
            auto& curr = nodes_.at(curr_id);
            auto child_it = curr.children.find(tokens[pos]);
            if (child_it == curr.children.end()) {
                break;
            }
            const NodeId child_id = child_it->second;
            auto& child = nodes_.at(child_id);
            const std::size_t lcp = common_prefix_len(
                tokens.subspan(pos), child.edge_tokens);
            child.last_access_tick = next_tick();

            if (lcp == child.edge_tokens.size()) {
                pos += lcp;
                curr_id = child_id;
            } else {
                // Before splitting, verify that the remaining suffix can
                // possibly fit in either tier (if capacity == 0 everywhere).
                const std::size_t remaining = tokens.size() - (pos + lcp);
                if (remaining > 0u && !can_ever_fit(remaining, tier)) {
                    res.ok = false;
                    res.node_id = curr_id;
                    res.already_present_tokens = pos;
                    return res;
                }
                const NodeId mid_id = split_node(child_id, lcp);
                if (mid_id == kInvalidNodeId) {
                    return res;
                }
                split_mid_id = mid_id;
                split_child_id = child_id;
                pos += lcp;
                curr_id = mid_id;
                break;
            }
        }

        res.already_present_tokens = pos;
        if (pos == tokens.size()) {
            // Exact duplicate or existing prefix already stored in tree.
            res.ok = true;
            res.node_id = curr_id;
            res.inserted_tokens = 0u;
            res.inserted_tier = (curr_id == kRootNodeId) ? tier : nodes_.at(curr_id).tier;
            return res;
        }

        const std::size_t rem = tokens.size() - pos;
        if (!can_ever_fit(rem, tier)) {
            rollback_split_if_possible(split_mid_id, split_child_id);
            res.ok = false;
            res.node_id = (split_mid_id != kInvalidNodeId && !has_node(split_mid_id))
                ? kInvalidNodeId : curr_id;
            return res;
        }

        // Protect curr_id and its ancestors so eviction cannot discard our attachment path.
        const std::unordered_set<NodeId> protected_path = collect_ancestor_set(curr_id);

        CacheTier actual_tier = tier;
        if (tier == CacheTier::Vram) {
            bool vram_ready = false;
            if (rem <= config_.vram_block_capacity) {
                const std::size_t headroom = config_.vram_block_capacity - vram_used_blocks_;
                if (rem > headroom) {
                    (void)evict_vram_to_ram_internal(rem - headroom, &protected_path);
                }
                if (vram_used_blocks_ <= config_.vram_block_capacity &&
                    rem <= (config_.vram_block_capacity - vram_used_blocks_)) {
                    vram_ready = true;
                }
            }
            if (!vram_ready) {
                // Fall back to Pinned DDR5 RAM when VRAM cannot accommodate the new leaf.
                actual_tier = CacheTier::PinnedRam;
            }
        }

        if (actual_tier == CacheTier::PinnedRam) {
            if (rem > config_.ram_block_capacity) {
                rollback_split_if_possible(split_mid_id, split_child_id);
                res.ok = false;
                res.node_id = (split_mid_id != kInvalidNodeId && !has_node(split_mid_id))
                    ? kInvalidNodeId : curr_id;
                return res;
            }
            const std::size_t headroom = config_.ram_block_capacity - ram_used_blocks_;
            if (rem > headroom) {
                (void)evict_ram_internal(rem - headroom, &protected_path);
            }
            if (ram_used_blocks_ > config_.ram_block_capacity ||
                rem > (config_.ram_block_capacity - ram_used_blocks_)) {
                rollback_split_if_possible(split_mid_id, split_child_id);
                res.ok = false;
                res.node_id = (split_mid_id != kInvalidNodeId && !has_node(split_mid_id))
                    ? kInvalidNodeId : curr_id;
                return res;
            }
        }

        const NodeId new_id = allocate_node_id();
        if (new_id == kInvalidNodeId) {
            rollback_split_if_possible(split_mid_id, split_child_id);
            return res;
        }

        Node leaf{};
        leaf.id = new_id;
        leaf.parent = curr_id;
        leaf.edge_tokens.assign(tokens.begin() + static_cast<std::ptrdiff_t>(pos), tokens.end());
        leaf.kv_blocks.assign(kv_blocks.begin() + static_cast<std::ptrdiff_t>(pos), kv_blocks.end());
        leaf.tier = actual_tier;
        leaf.last_access_tick = next_tick();

        const TokenId first_tok = leaf.edge_tokens.front();
        nodes_.emplace(new_id, std::move(leaf));
        nodes_.at(curr_id).children.emplace(first_tok, new_id);

        if (actual_tier == CacheTier::Vram) {
            vram_used_blocks_ += rem;
        } else {
            ram_used_blocks_ += rem;
        }

        res.ok = true;
        res.node_id = new_id;
        res.inserted_tokens = rem;
        res.inserted_tier = actual_tier;
        return res;
    }

    // Convenience overload for std::vector inputs.
    RadixInsertResult insert(const std::vector<TokenId>& tokens,
                             const std::vector<BlockId>& kv_blocks,
                             CacheTier tier = CacheTier::Vram) {
        return insert(std::span<const TokenId>(tokens),
                      std::span<const BlockId>(kv_blocks),
                      tier);
    }

    // -----------------------------------------------------------------------
    // Longest prefix match returning matched token count, KV block IDs,
    // tier breakdown, and the exact matched node ID (splitting an edge on
    // partial match so the caller can pin or promote the exact prefix).
    // -----------------------------------------------------------------------
    RadixMatchResult match_prefix(std::span<const TokenId> tokens,
                                  bool auto_promote_to_vram = false) {
        RadixMatchResult res{};
        ++telemetry_.total_lookups;

        if (!is_active() || tokens.empty()) {
            ++telemetry_.total_misses;
            return res;
        }

        NodeId curr_id = kRootNodeId;
        std::size_t pos = 0u;
        while (pos < tokens.size()) {
            auto& curr = nodes_.at(curr_id);
            auto child_it = curr.children.find(tokens[pos]);
            if (child_it == curr.children.end()) {
                break;
            }
            const NodeId child_id = child_it->second;
            auto& child = nodes_.at(child_id);
            const std::size_t lcp = common_prefix_len(
                tokens.subspan(pos), child.edge_tokens);
            child.last_access_tick = next_tick();

            const CacheTier matched_tier = child.tier;
            res.kv_blocks.insert(
                res.kv_blocks.end(),
                child.kv_blocks.begin(),
                child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(lcp));

            if (matched_tier == CacheTier::Vram) {
                res.vram_matched_tokens += lcp;
                res.vram_blocks.insert(
                    res.vram_blocks.end(),
                    child.kv_blocks.begin(),
                    child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(lcp));
            } else {
                res.ram_matched_tokens += lcp;
                res.ram_blocks.insert(
                    res.ram_blocks.end(),
                    child.kv_blocks.begin(),
                    child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(lcp));
            }

            res.matched_tokens += lcp;
            pos += lcp;

            if (lcp < child.edge_tokens.size()) {
                // Partial edge match: split so last_node_id represents the exact prefix.
                const NodeId mid_id = split_node(child_id, lcp);
                if (mid_id != kInvalidNodeId) {
                    res.last_node_id = mid_id;
                }
                break;
            }

            curr_id = child_id;
            res.last_node_id = child_id;
        }

        if (res.matched_tokens > 0u) {
            ++telemetry_.total_hits;
            if (res.vram_matched_tokens > 0u) {
                ++telemetry_.vram_hits;
            }
            if (res.ram_matched_tokens > 0u) {
                ++telemetry_.ram_hits;
            }
            telemetry_.vram_tokens_reused += res.vram_matched_tokens;
            telemetry_.ram_tokens_reused += res.ram_matched_tokens;
            telemetry_.prefix_tokens_reused += res.matched_tokens;

            if (auto_promote_to_vram && res.ram_matched_tokens > 0u &&
                res.last_node_id != kRootNodeId) {
                (void)promote_to_vram(res.last_node_id);
            }
        } else {
            ++telemetry_.total_misses;
        }

        return res;
    }

    RadixMatchResult match_prefix(const std::vector<TokenId>& tokens,
                                  bool auto_promote_to_vram = false) {
        return match_prefix(std::span<const TokenId>(tokens), auto_promote_to_vram);
    }

    // -----------------------------------------------------------------------
    // Reference-counted pinning (active-request protection).
    // Pinning a node protects it and all of its ancestors up to root.
    // Double-unpinning or unpinning an unpinned node safely returns false.
    // -----------------------------------------------------------------------
    bool pin(NodeId node_id) noexcept {
        if (node_id == kInvalidNodeId || node_id == kRootNodeId) {
            return false;
        }
        auto it = nodes_.find(node_id);
        if (it == nodes_.end()) {
            return false;
        }
        constexpr std::uint32_t kMaxPin = std::numeric_limits<std::uint32_t>::max();
        if (it->second.self_pin_count == kMaxPin) {
            return false;
        }

        // First pass: verify no ancestor would overflow subtree_pin_count.
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            const auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end() || cur_it->second.subtree_pin_count == kMaxPin) {
                return false;
            }
            cur = cur_it->second.parent;
        }

        // Second pass: commit pin counts atomically.
        ++it->second.self_pin_count;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end()) {
                break;
            }
            auto& n = cur_it->second;
            ++n.subtree_pin_count;
            n.last_access_tick = next_tick();
            cur = n.parent;
        }
        return true;
    }

    bool unpin(NodeId node_id) noexcept {
        if (node_id == kInvalidNodeId || node_id == kRootNodeId) {
            return false;
        }
        auto it = nodes_.find(node_id);
        if (it == nodes_.end() || it->second.self_pin_count == 0u) {
            return false;  // Double-unpin or never-pinned node guard.
        }

        --it->second.self_pin_count;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            auto cur_it = nodes_.find(cur);
            if (cur_it == nodes_.end()) {
                break;
            }
            auto& n = cur_it->second;
            if (n.subtree_pin_count > 0u) {
                --n.subtree_pin_count;
            }
            cur = n.parent;
        }
        return true;
    }

    [[nodiscard]] std::uint32_t pin_count(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? 0u : it->second.self_pin_count;
    }

    [[nodiscard]] std::uint32_t subtree_pin_count(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? 0u : it->second.subtree_pin_count;
    }

    [[nodiscard]] bool has_node(NodeId node_id) const noexcept {
        return nodes_.find(node_id) != nodes_.end();
    }

    [[nodiscard]] CacheTier node_tier(NodeId node_id) const noexcept {
        auto it = nodes_.find(node_id);
        return (it == nodes_.end()) ? CacheTier::Vram : it->second.tier;
    }

    // -----------------------------------------------------------------------
    // Hierarchical LRU Eviction:
    //   1. evict_vram_to_ram(needed_blocks): demotes coldest unpinned VRAM
    //      leaf blocks to Pinned DDR5 RAM (spilling coldest RAM leaves if
    //      RAM cap is exceeded; never writes to SSD).
    //   2. evict_ram(needed_blocks): discards coldest unpinned RAM leaf
    //      blocks from the tree.
    // -----------------------------------------------------------------------
    std::size_t evict_vram_to_ram(std::size_t needed_blocks) {
        return evict_vram_to_ram_internal(needed_blocks, nullptr);
    }

    std::size_t evict_ram(std::size_t needed_blocks) {
        return evict_ram_internal(needed_blocks, nullptr);
    }

    // -----------------------------------------------------------------------
    // Promotion: promotes any PinnedRam nodes along the prefix path to
    // node_id back into GPU VRAM (demoting colder unpinned VRAM leaves to
    // RAM if necessary to make room).
    // -----------------------------------------------------------------------
    RadixPromoteResult promote_to_vram(NodeId node_id) {
        RadixPromoteResult res{};
        if (node_id == kInvalidNodeId || node_id == kRootNodeId) {
            return res;
        }
        if (nodes_.find(node_id) == nodes_.end()) {
            return res;
        }

        // Collect path from root -> node_id (excluding root).
        std::vector<NodeId> path;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            path.push_back(cur);
            cur = nodes_.at(cur).parent;
        }
        std::reverse(path.begin(), path.end());

        std::vector<NodeId> ram_nodes;
        std::size_t blocks_needed = 0u;
        for (const NodeId id : path) {
            const auto& n = nodes_.at(id);
            if (n.tier == CacheTier::PinnedRam) {
                ram_nodes.push_back(id);
                if (blocks_needed > std::numeric_limits<std::size_t>::max() - n.kv_blocks.size()) {
                    return res;
                }
                blocks_needed += n.kv_blocks.size();
            }
        }

        if (ram_nodes.empty()) {
            res.ok = true;
            return res;
        }
        if (blocks_needed > config_.vram_block_capacity) {
            return res;
        }

        // Protect path nodes (and their ancestors) during VRAM eviction.
        const std::unordered_set<NodeId> protected_path(path.begin(), path.end());
        const std::size_t headroom = config_.vram_block_capacity - vram_used_blocks_;
        if (blocks_needed > headroom) {
            res.evicted_vram_blocks = evict_vram_to_ram_internal(
                blocks_needed - headroom, &protected_path);
        }

        if (vram_used_blocks_ > config_.vram_block_capacity ||
            blocks_needed > (config_.vram_block_capacity - vram_used_blocks_)) {
            return res;
        }

        for (const NodeId id : ram_nodes) {
            auto& n = nodes_.at(id);
            const std::size_t nb = n.kv_blocks.size();
            n.tier = CacheTier::Vram;
            n.last_access_tick = next_tick();
            ram_used_blocks_ -= nb;
            vram_used_blocks_ += nb;
            res.promoted_blocks += nb;
            ++res.promoted_nodes;
        }

        telemetry_.promotions_to_vram += res.promoted_blocks;
        res.ok = true;
        return res;
    }

private:
    struct Node {
        NodeId id = kInvalidNodeId;
        NodeId parent = kInvalidNodeId;
        std::vector<TokenId> edge_tokens;
        std::vector<BlockId> kv_blocks;
        CacheTier tier = CacheTier::Vram;
        std::uint32_t self_pin_count = 0u;
        std::uint32_t subtree_pin_count = 0u;
        std::uint64_t last_access_tick = 0u;
        std::map<TokenId, NodeId> children;
    };

    void init_root() {
        Node root{};
        root.id = kRootNodeId;
        root.parent = kInvalidNodeId;
        root.tier = CacheTier::Vram;
        nodes_.emplace(kRootNodeId, std::move(root));
    }

    [[nodiscard]] NodeId allocate_node_id() noexcept {
        if (next_node_id_ == std::numeric_limits<NodeId>::max()) {
            return kInvalidNodeId;
        }
        return next_node_id_++;
    }

    [[nodiscard]] std::uint64_t next_tick() noexcept {
        if (access_tick_ < std::numeric_limits<std::uint64_t>::max()) {
            ++access_tick_;
        }
        return access_tick_;
    }

    [[nodiscard]] static std::size_t common_prefix_len(
        std::span<const TokenId> a,
        const std::vector<TokenId>& b) noexcept {
        const std::size_t n = std::min(a.size(), b.size());
        std::size_t i = 0u;
        while (i < n && a[i] == b[i]) {
            ++i;
        }
        return i;
    }

    [[nodiscard]] bool can_ever_fit(std::size_t blocks, CacheTier tier) const noexcept {
        if (tier == CacheTier::Vram) {
            return blocks <= config_.vram_block_capacity ||
                   blocks <= config_.ram_block_capacity;
        }
        return blocks <= config_.ram_block_capacity;
    }

    [[nodiscard]] std::unordered_set<NodeId> collect_ancestor_set(NodeId node_id) const {
        std::unordered_set<NodeId> ancestors;
        for (NodeId cur = node_id; cur != kRootNodeId && cur != kInvalidNodeId;) {
            ancestors.insert(cur);
            auto it = nodes_.find(cur);
            if (it == nodes_.end()) {
                break;
            }
            cur = it->second.parent;
        }
        return ancestors;
    }

    // Split `child_id` at `split_offset` (0 < split_offset < edge_tokens.size()).
    // Creates a new internal parent `mid_id` holding [0..split_offset), while
    // `child_id` retains its NodeId and holds [split_offset..end) so existing
    // NodeId handles held by callers remain valid for the original prefix.
    NodeId split_node(NodeId child_id, std::size_t split_offset) {
        auto child_it = nodes_.find(child_id);
        if (child_it == nodes_.end()) {
            return kInvalidNodeId;
        }
        auto& child = child_it->second;
        if (split_offset == 0u || split_offset >= child.edge_tokens.size()) {
            return kInvalidNodeId;
        }

        const NodeId mid_id = allocate_node_id();
        if (mid_id == kInvalidNodeId) {
            return kInvalidNodeId;
        }

        const NodeId parent_id = child.parent;
        const TokenId first_tok = child.edge_tokens.front();
        const TokenId suffix_first_tok = child.edge_tokens[split_offset];

        Node mid{};
        mid.id = mid_id;
        mid.parent = parent_id;
        mid.edge_tokens.assign(
            child.edge_tokens.begin(),
            child.edge_tokens.begin() + static_cast<std::ptrdiff_t>(split_offset));
        mid.kv_blocks.assign(
            child.kv_blocks.begin(),
            child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(split_offset));
        mid.tier = child.tier;
        mid.self_pin_count = 0u;
        mid.subtree_pin_count = child.subtree_pin_count;
        mid.last_access_tick = child.last_access_tick;
        mid.children.emplace(suffix_first_tok, child_id);

        child.edge_tokens.erase(
            child.edge_tokens.begin(),
            child.edge_tokens.begin() + static_cast<std::ptrdiff_t>(split_offset));
        child.kv_blocks.erase(
            child.kv_blocks.begin(),
            child.kv_blocks.begin() + static_cast<std::ptrdiff_t>(split_offset));
        child.parent = mid_id;

        nodes_.emplace(mid_id, std::move(mid));
        nodes_.at(parent_id).children[first_tok] = mid_id;
        return mid_id;
    }

    // Re-merge a freshly split node if the subsequent insert failed before attaching a sibling.
    void rollback_split_if_possible(NodeId mid_id, NodeId child_id) {
        if (mid_id == kInvalidNodeId || child_id == kInvalidNodeId) {
            return;
        }
        auto mid_it = nodes_.find(mid_id);
        auto child_it = nodes_.find(child_id);
        if (mid_it == nodes_.end() || child_it == nodes_.end()) {
            return;
        }
        Node& mid = mid_it->second;
        Node& child = child_it->second;
        if (mid.self_pin_count != 0u || mid.children.size() != 1u ||
            child.parent != mid_id || mid.tier != child.tier) {
            return;
        }
        auto parent_it = nodes_.find(mid.parent);
        if (parent_it == nodes_.end()) {
            return;
        }
        const TokenId first_tok = mid.edge_tokens.front();
        std::vector<TokenId> merged_tokens = std::move(mid.edge_tokens);
        merged_tokens.insert(merged_tokens.end(), child.edge_tokens.begin(), child.edge_tokens.end());
        std::vector<BlockId> merged_blocks = std::move(mid.kv_blocks);
        merged_blocks.insert(merged_blocks.end(), child.kv_blocks.begin(), child.kv_blocks.end());

        child.edge_tokens = std::move(merged_tokens);
        child.kv_blocks = std::move(merged_blocks);
        child.parent = mid.parent;
        parent_it->second.children[first_tok] = child_id;
        nodes_.erase(mid_it);
    }

    [[nodiscard]] bool has_vram_child(const Node& node) const noexcept {
        for (const auto& kv : node.children) {
            auto it = nodes_.find(kv.second);
            if (it != nodes_.end() && it->second.tier == CacheTier::Vram) {
                return true;
            }
        }
        return false;
    }

    std::size_t evict_vram_to_ram_internal(
        std::size_t needed_blocks,
        const std::unordered_set<NodeId>* protected_nodes) {
        if (needed_blocks == 0u || vram_used_blocks_ == 0u) {
            return 0u;
        }

        std::size_t freed = 0u;
        std::unordered_set<NodeId> skipped_victims;
        while (freed < needed_blocks && vram_used_blocks_ > 0u) {
            // Find coldest unpinned VRAM leaf (deterministic: min (last_access_tick, id)).
            NodeId victim_id = kInvalidNodeId;
            std::uint64_t best_tick = std::numeric_limits<std::uint64_t>::max();

            for (const auto& kv : nodes_) {
                const Node& n = kv.second;
                if (n.id == kRootNodeId || n.tier != CacheTier::Vram) {
                    continue;
                }
                if (n.subtree_pin_count > 0u) {
                    continue;
                }
                if (protected_nodes != nullptr && protected_nodes->count(n.id) > 0u) {
                    continue;
                }
                if (skipped_victims.count(n.id) > 0u) {
                    continue;
                }
                if (has_vram_child(n)) {
                    continue;
                }
                if (victim_id == kInvalidNodeId ||
                    n.last_access_tick < best_tick ||
                    (n.last_access_tick == best_tick && n.id < victim_id)) {
                    victim_id = n.id;
                    best_tick = n.last_access_tick;
                }
            }

            if (victim_id == kInvalidNodeId) {
                break;  // All remaining VRAM leaves are pinned, protected, or non-evictable.
            }

            auto& victim = nodes_.at(victim_id);
            const std::size_t nb = victim.kv_blocks.size();

            // Check if Pinned DDR5 RAM can accept this demoted node.
            bool can_demote_to_ram = false;
            if (nb <= config_.ram_block_capacity) {
                const std::size_t ram_headroom = config_.ram_block_capacity - ram_used_blocks_;
                if (nb > ram_headroom) {
                    (void)evict_ram_internal(nb - ram_headroom, protected_nodes);
                }
                if (ram_used_blocks_ <= config_.ram_block_capacity &&
                    nb <= (config_.ram_block_capacity - ram_used_blocks_)) {
                    can_demote_to_ram = true;
                }
            }

            if (can_demote_to_ram) {
                victim.tier = CacheTier::PinnedRam;
                vram_used_blocks_ -= nb;
                ram_used_blocks_ += nb;
                telemetry_.evictions_to_ram += nb;
                freed += nb;
            } else {
                // Drop only if victim is a true tree leaf; otherwise skip this node
                // (cannot drop without orphaning RAM children) and keep searching.
                if (!victim.children.empty()) {
                    skipped_victims.insert(victim_id);
                    continue;
                }
                const NodeId parent_id = victim.parent;
                const TokenId first_tok = victim.edge_tokens.front();
                nodes_.at(parent_id).children.erase(first_tok);
                vram_used_blocks_ -= nb;
                telemetry_.evictions_dropped += nb;
                freed += nb;
                nodes_.erase(victim_id);
            }
        }

        return freed;
    }

    std::size_t evict_ram_internal(
        std::size_t needed_blocks,
        const std::unordered_set<NodeId>* protected_nodes) {
        if (needed_blocks == 0u || ram_used_blocks_ == 0u) {
            return 0u;
        }

        std::size_t freed = 0u;
        while (freed < needed_blocks && ram_used_blocks_ > 0u) {
            // Find coldest unpinned true-leaf node in PinnedRam.
            NodeId victim_id = kInvalidNodeId;
            std::uint64_t best_tick = std::numeric_limits<std::uint64_t>::max();

            for (const auto& kv : nodes_) {
                const Node& n = kv.second;
                if (n.id == kRootNodeId || n.tier != CacheTier::PinnedRam) {
                    continue;
                }
                if (n.subtree_pin_count > 0u) {
                    continue;
                }
                if (!n.children.empty()) {
                    continue;
                }
                if (protected_nodes != nullptr && protected_nodes->count(n.id) > 0u) {
                    continue;
                }
                if (victim_id == kInvalidNodeId ||
                    n.last_access_tick < best_tick ||
                    (n.last_access_tick == best_tick && n.id < victim_id)) {
                    victim_id = n.id;
                    best_tick = n.last_access_tick;
                }
            }

            if (victim_id == kInvalidNodeId) {
                break;  // All remaining RAM leaves are pinned or protected.
            }

            const auto& victim = nodes_.at(victim_id);
            const std::size_t nb = victim.kv_blocks.size();
            const NodeId parent_id = victim.parent;
            const TokenId first_tok = victim.edge_tokens.front();

            nodes_.at(parent_id).children.erase(first_tok);
            ram_used_blocks_ -= nb;
            telemetry_.evictions_dropped += nb;
            freed += nb;
            nodes_.erase(victim_id);
        }

        return freed;
    }

    RadixPrefixCacheConfig config_{};
    RadixCacheTelemetry telemetry_{};
    std::unordered_map<NodeId, Node> nodes_;
    std::size_t vram_used_blocks_ = 0u;
    std::size_t ram_used_blocks_ = 0u;
    NodeId next_node_id_ = kRootNodeId + 1u;
    std::uint64_t access_tick_ = 0u;
};

}  // namespace strata::core
