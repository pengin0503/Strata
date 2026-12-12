#pragma once
// engine/include/strata/core/eagle3_dynamic_tree.hpp
//
// Pack 19 Lane 5 (Track B: SOTA Inference Harvest):
// EAGLE-2 / EAGLE-3 Dynamic Confidence-Pruned Draft Tree, Compact 64-bit
// Tree-Attention Topology Builder, and Lossless Speculative Tree Verification.
//
// References:
//   - EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees
//   - EAGLE-3: Scaling up Inference Acceleration of Large Language Models
//   - SpecInfer / Leviathan et al. lossless speculative rejection sampling
//
// Design invariants:
//   - Header-only C++20 in namespace strata::core (zero external dependencies).
//   - Dynamic env toggle STRATA_EAGLE3_DYNAMIC_TREE (default OFF; never cached).
//   - Default max_nodes = 16 (tuned for RX 7800 XT Wave32 small-batch verify),
//     hard-capped at <= 64 for single-uint64_t ancestor attention masks.
//   - Exact lossless tree rejection sampling (mathematically Delta-KLD = 0.000).

#include "strata/core/strata_opt_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr const char* kEnvEagle3DynamicTree = "STRATA_EAGLE3_DYNAMIC_TREE";

inline constexpr std::size_t kEagle3MaxTreeNodes = 64u;
inline constexpr std::size_t kEagle3DefaultMaxNodes = 16u;  // RX 7800 XT Wave32 small-batch verify
inline constexpr std::size_t kEagle3DefaultMaxDepth = 5u;
inline constexpr std::size_t kEagle3DefaultTopBPerLevel = 4u;
inline constexpr float kEagle3DefaultMinCumProb = 0.01f;

// Dynamic env toggle: reads STRATA_EAGLE3_DYNAMIC_TREE on every call (NEVER static-cached).
// Default OFF; ONLY exact "1" enables.
inline bool eagle3_dynamic_tree_enabled() noexcept {
    return env_flag_enabled(kEnvEagle3DynamicTree);
}

struct Eagle3TreeConfig {
    std::size_t max_depth = kEagle3DefaultMaxDepth;
    std::size_t max_nodes = kEagle3DefaultMaxNodes;           // Capped at <= 64
    std::size_t top_b_per_level = kEagle3DefaultTopBPerLevel; // Top-B nodes kept per depth level
    float min_cum_prob = kEagle3DefaultMinCumProb;            // Prune branches with cum_prob < threshold
};

struct DraftCandidate {
    std::int32_t token_id = -1;
    float log_prob = -std::numeric_limits<float>::infinity();
};

struct DraftTreeNode {
    std::int32_t token_id = -1;
    std::int32_t parent_idx = -1;   // -1 for root (index 0)
    std::uint32_t depth = 0;        // 0 for root
    std::int32_t position_offset = 0;
    float token_log_prob = 0.0f;    // log q(token | parent), clamped to <= 0
    float cum_log_prob = 0.0f;      // cumulative log-probability from root
    float cum_prob = 1.0f;          // exp(cum_log_prob) in [0, 1]
};

struct DraftTreeBuildStats {
    std::size_t candidates_evaluated = 0;
    std::size_t pruned_invalid_logprob = 0;
    std::size_t pruned_low_confidence = 0;
    std::size_t pruned_level_beam = 0;
    std::size_t pruned_node_budget = 0;
    std::uint32_t max_reached_depth = 0;
};

struct DraftTree {
    std::vector<DraftTreeNode> nodes;
    DraftTreeBuildStats stats{};

    std::size_t num_nodes() const noexcept { return nodes.size(); }
    bool empty() const noexcept { return nodes.empty(); }
};

// Compact topological attention representation for single-pass parallel GPU tree verification.
// Bit j of ancestor_mask[i] is set iff node j is an ancestor of or equal to node i.
struct TreeAttentionTopology {
    std::vector<std::int32_t> parent_idx;
    std::vector<std::uint32_t> depth;
    std::vector<std::int32_t> position_offset;
    std::vector<std::uint64_t> ancestor_mask;
    std::vector<std::vector<std::int32_t>> children;

    std::size_t num_nodes() const noexcept { return parent_idx.size(); }
    bool empty() const noexcept { return parent_idx.empty(); }

    bool can_attend(std::size_t query_node, std::size_t key_node) const noexcept {
        if (query_node >= ancestor_mask.size() || key_node >= ancestor_mask.size() ||
            key_node >= kEagle3MaxTreeNodes) {
            return false;
        }
        return ((ancestor_mask[query_node] >> key_node) & 1ULL) != 0ULL;
    }

    // Row-major N x N causal tree attention mask (1 = attend, 0 = masked).
    std::vector<std::uint8_t> build_dense_mask() const {
        const std::size_t n = num_nodes();
        if (n == 0 || n > kEagle3MaxTreeNodes || ancestor_mask.size() != n) {
            return {};
        }
        std::vector<std::uint8_t> mask(n * n, 0u);
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row_bits = ancestor_mask[i];
            for (std::size_t j = 0; j < n; ++j) {
                mask[i * n + j] = static_cast<std::uint8_t>((row_bits >> j) & 1ULL);
            }
        }
        return mask;
    }

    // Returns node indices along the path from root (0) down to node_idx (inclusive).
    std::vector<std::int32_t> path_to_root(std::size_t node_idx) const {
        std::vector<std::int32_t> path;
        if (node_idx >= parent_idx.size()) {
            return path;
        }
        std::int32_t curr = static_cast<std::int32_t>(node_idx);
        std::size_t guard = 0;
        while (curr >= 0 && static_cast<std::size_t>(curr) < parent_idx.size() &&
               guard <= parent_idx.size()) {
            path.push_back(curr);
            if (curr == 0) {
                break;
            }
            curr = parent_idx[static_cast<std::size_t>(curr)];
            ++guard;
        }
        std::reverse(path.begin(), path.end());
        return path;
    }

    bool is_valid() const noexcept {
        const std::size_t n = parent_idx.size();
        if (n > kEagle3MaxTreeNodes) {
            return false;
        }
        if (depth.size() != n || position_offset.size() != n ||
            ancestor_mask.size() != n || children.size() != n) {
            return false;
        }
        if (n == 0) {
            return true;
        }
        if (parent_idx[0] != -1 || depth[0] != 0 || position_offset[0] != 0 ||
            ancestor_mask[0] != 1ULL) {
            return false;
        }
        for (std::size_t i = 1; i < n; ++i) {
            const std::int32_t p = parent_idx[i];
            if (p < 0 || static_cast<std::size_t>(p) >= i) {
                return false;
            }
            const std::size_t pu = static_cast<std::size_t>(p);
            if (depth[i] != depth[pu] + 1u) {
                return false;
            }
            if (position_offset[i] != static_cast<std::int32_t>(depth[i])) {
                return false;
            }
            const std::uint64_t expected_mask = ancestor_mask[pu] | (1ULL << i);
            if (ancestor_mask[i] != expected_mask) {
                return false;
            }
        }
        // Validate children adjacency lists match parent_idx exactly (no missing/duplicate/OOB entries).
        std::uint64_t seen_children_mask = 1ULL;  // root (0) has no parent
        std::size_t total_children = 0u;
        for (std::size_t p = 0; p < n; ++p) {
            for (const std::int32_t c : children[p]) {
                if (c <= 0 || static_cast<std::size_t>(c) >= n) {
                    return false;
                }
                const std::size_t cu = static_cast<std::size_t>(c);
                if (parent_idx[cu] != static_cast<std::int32_t>(p)) {
                    return false;
                }
                const std::uint64_t bit = 1ULL << cu;
                if ((seen_children_mask & bit) != 0ULL) {
                    return false;  // duplicate child entry
                }
                seen_children_mask |= bit;
                ++total_children;
            }
        }
        if (total_children != n - 1u) {
            return false;
        }
        return true;
    }

    static TreeAttentionTopology build(const DraftTree& tree) {
        TreeAttentionTopology topo;
        const std::size_t n = std::min(tree.nodes.size(), kEagle3MaxTreeNodes);
        if (n == 0) {
            return topo;
        }

        topo.parent_idx.resize(n, -1);
        topo.depth.resize(n, 0u);
        topo.position_offset.resize(n, 0);
        topo.ancestor_mask.resize(n, 0ULL);
        topo.children.resize(n);

        topo.parent_idx[0] = -1;
        topo.depth[0] = 0u;
        topo.position_offset[0] = 0;
        topo.ancestor_mask[0] = 1ULL;

        for (std::size_t i = 1; i < n; ++i) {
            const DraftTreeNode& node = tree.nodes[i];
            std::int32_t p = node.parent_idx;
            if (p < 0 || static_cast<std::size_t>(p) >= i) {
                // Defensive clamp to root if caller passed a non-topological parent.
                p = 0;
            }
            const std::size_t pu = static_cast<std::size_t>(p);
            topo.parent_idx[i] = p;
            topo.depth[i] = topo.depth[pu] + 1u;
            topo.position_offset[i] = static_cast<std::int32_t>(topo.depth[i]);
            topo.ancestor_mask[i] = topo.ancestor_mask[pu] | (1ULL << i);
            topo.children[pu].push_back(static_cast<std::int32_t>(i));
        }
        return topo;
    }
};

// EAGLE-2 / EAGLE-3 Dynamic Confidence-Pruned Draft Tree Builder.
class DynamicDraftTreeBuilder {
public:
    explicit DynamicDraftTreeBuilder(Eagle3TreeConfig config = {}) noexcept
        : config_(sanitize_config(config)) {}

    const Eagle3TreeConfig& config() const noexcept { return config_; }

    // Expands a dynamic draft tree from root_token_id up to max_depth and max_nodes (<= 64).
    // ProposerFn signature:
    //   std::vector<DraftCandidate>(const DraftTreeNode& parent, std::uint32_t next_depth)
    template <typename ProposerFn>
    DraftTree build(std::int32_t root_token_id, ProposerFn&& proposer) const {
        DraftTree result;
        if (config_.max_nodes == 0) {
            return result;
        }

        const std::size_t max_non_root = config_.max_nodes - 1u;
        const std::size_t effective_max_depth = std::min(config_.max_depth, max_non_root);
        const std::size_t effective_top_b = std::min(config_.top_b_per_level, max_non_root);

        std::vector<DraftTreeNode> all_nodes;
        all_nodes.reserve(std::min<std::size_t>(
            kEagle3MaxTreeNodes * 2u,
            1u + effective_max_depth * std::max<std::size_t>(1u, effective_top_b)));

        DraftTreeNode root{};
        root.token_id = root_token_id;
        root.parent_idx = -1;
        root.depth = 0u;
        root.position_offset = 0;
        root.token_log_prob = 0.0f;
        root.cum_log_prob = 0.0f;
        root.cum_prob = 1.0f;
        all_nodes.push_back(root);

        if (config_.max_nodes == 1u || effective_max_depth == 0u || effective_top_b == 0u) {
            result.nodes = std::move(all_nodes);
            return result;
        }

        const float min_prob = config_.min_cum_prob;
        const float min_log_prob = (min_prob > 0.0f)
            ? std::log(min_prob)
            : -std::numeric_limits<float>::infinity();

        std::vector<std::int32_t> frontier = {0};

        for (std::uint32_t next_depth = 1u; next_depth <= static_cast<std::uint32_t>(effective_max_depth); ++next_depth) {
            if (frontier.empty()) {
                break;
            }

            std::vector<DraftTreeNode> level_candidates;
            for (const std::int32_t p_idx : frontier) {
                const DraftTreeNode parent_copy = all_nodes[static_cast<std::size_t>(p_idx)];
                std::vector<DraftCandidate> raw = proposer(parent_copy, next_depth);
                if (raw.empty()) {
                    continue;
                }

                // Filter NaN/Inf log-probs and deduplicate duplicate token_ids under the same parent.
                std::vector<DraftCandidate> valid_dedup;
                valid_dedup.reserve(raw.size());
                for (const DraftCandidate& cand : raw) {
                    ++result.stats.candidates_evaluated;
                    if (!std::isfinite(cand.log_prob)) {
                        ++result.stats.pruned_invalid_logprob;
                        continue;
                    }
                    const float clamped_lp = std::min(cand.log_prob, 0.0f);
                    bool merged = false;
                    for (DraftCandidate& existing : valid_dedup) {
                        if (existing.token_id == cand.token_id) {
                            if (clamped_lp > existing.log_prob) {
                                existing.log_prob = clamped_lp;
                            }
                            merged = true;
                            break;
                        }
                    }
                    if (!merged) {
                        valid_dedup.push_back(DraftCandidate{cand.token_id, clamped_lp});
                    }
                }

                for (const DraftCandidate& cand : valid_dedup) {
                    const float cum_lp = parent_copy.cum_log_prob + cand.log_prob;
                    if (!std::isfinite(cum_lp) || cum_lp < min_log_prob) {
                        ++result.stats.pruned_low_confidence;
                        continue;
                    }
                    const float cum_p = std::exp(cum_lp);
                    if (!std::isfinite(cum_p) || cum_p < min_prob) {
                        ++result.stats.pruned_low_confidence;
                        continue;
                    }

                    DraftTreeNode child{};
                    child.token_id = cand.token_id;
                    child.parent_idx = p_idx;
                    child.depth = next_depth;
                    child.position_offset = static_cast<std::int32_t>(next_depth);
                    child.token_log_prob = cand.log_prob;
                    child.cum_log_prob = cum_lp;
                    child.cum_prob = cum_p;
                    level_candidates.push_back(child);
                }
            }

            if (level_candidates.empty()) {
                break;
            }

            // Rank level candidates by cumulative log-prob descending (deterministic tie-break).
            std::sort(level_candidates.begin(), level_candidates.end(),
                      [](const DraftTreeNode& a, const DraftTreeNode& b) {
                          if (a.cum_log_prob != b.cum_log_prob) {
                              return a.cum_log_prob > b.cum_log_prob;
                          }
                          if (a.parent_idx != b.parent_idx) {
                              return a.parent_idx < b.parent_idx;
                          }
                          return a.token_id < b.token_id;
                      });

            if (level_candidates.size() > effective_top_b) {
                result.stats.pruned_level_beam += (level_candidates.size() - effective_top_b);
                level_candidates.resize(effective_top_b);
            }

            std::vector<std::int32_t> next_frontier;
            next_frontier.reserve(level_candidates.size());
            for (const DraftTreeNode& child : level_candidates) {
                const std::int32_t new_idx = static_cast<std::int32_t>(all_nodes.size());
                all_nodes.push_back(child);
                next_frontier.push_back(new_idx);
            }
            frontier = std::move(next_frontier);
        }

        // Global EAGLE-2 reranking & budget cap to max_nodes (<= 64).
        // Because token_log_prob <= 0, cum_log_prob is non-increasing along any root-to-leaf path,
        // and tie-breaking by depth ascending guarantees the kept set is always parent-closed.
        if (all_nodes.size() <= config_.max_nodes) {
            for (const DraftTreeNode& node : all_nodes) {
                if (node.depth > result.stats.max_reached_depth) {
                    result.stats.max_reached_depth = node.depth;
                }
            }
            result.nodes = std::move(all_nodes);
            return result;
        }

        result.stats.pruned_node_budget = all_nodes.size() - config_.max_nodes;

        std::vector<std::size_t> non_root_indices;
        non_root_indices.reserve(all_nodes.size() - 1u);
        for (std::size_t i = 1u; i < all_nodes.size(); ++i) {
            non_root_indices.push_back(i);
        }

        std::sort(non_root_indices.begin(), non_root_indices.end(),
                  [&all_nodes](std::size_t a, std::size_t b) {
                      const DraftTreeNode& na = all_nodes[a];
                      const DraftTreeNode& nb = all_nodes[b];
                      if (na.cum_log_prob != nb.cum_log_prob) {
                          return na.cum_log_prob > nb.cum_log_prob;
                      }
                      if (na.depth != nb.depth) {
                          return na.depth < nb.depth;
                      }
                      if (na.parent_idx != nb.parent_idx) {
                          return na.parent_idx < nb.parent_idx;
                      }
                      return na.token_id < nb.token_id;
                  });

        non_root_indices.resize(config_.max_nodes - 1u);

        // Re-order kept nodes topologically (depth ascending, then original BFS index ascending).
        std::vector<std::size_t> kept_indices;
        kept_indices.reserve(config_.max_nodes);
        kept_indices.push_back(0u);
        kept_indices.insert(kept_indices.end(), non_root_indices.begin(), non_root_indices.end());

        std::sort(kept_indices.begin(), kept_indices.end(),
                  [&all_nodes](std::size_t a, std::size_t b) {
                      if (all_nodes[a].depth != all_nodes[b].depth) {
                          return all_nodes[a].depth < all_nodes[b].depth;
                      }
                      return a < b;
                  });

        std::vector<std::int32_t> old_to_new(all_nodes.size(), -1);
        result.nodes.reserve(kept_indices.size());
        for (std::size_t new_i = 0; new_i < kept_indices.size(); ++new_i) {
            const std::size_t old_i = kept_indices[new_i];
            old_to_new[old_i] = static_cast<std::int32_t>(new_i);
            DraftTreeNode node = all_nodes[old_i];
            if (new_i == 0) {
                node.parent_idx = -1;
            } else {
                node.parent_idx = old_to_new[static_cast<std::size_t>(node.parent_idx)];
            }
            if (node.depth > result.stats.max_reached_depth) {
                result.stats.max_reached_depth = node.depth;
            }
            result.nodes.push_back(node);
        }

        return result;
    }

private:
    static Eagle3TreeConfig sanitize_config(Eagle3TreeConfig cfg) noexcept {
        if (cfg.max_nodes > kEagle3MaxTreeNodes) {
            cfg.max_nodes = kEagle3MaxTreeNodes;
        }
        if (!std::isfinite(cfg.min_cum_prob) || cfg.min_cum_prob < 0.0f) {
            cfg.min_cum_prob = 0.0f;
        } else if (cfg.min_cum_prob > 1.0f) {
            cfg.min_cum_prob = 1.0f;
        }
        return cfg;
    }

    Eagle3TreeConfig config_{};
};

// Cross-platform deterministic 64-bit SplitMix64 PRNG for reproducible lossless sampling.
class Eagle3TreeRng {
public:
    explicit Eagle3TreeRng(std::uint64_t seed = 0x9E3779B97F4A7C15ULL) noexcept
        : state_(seed) {}

    std::uint64_t next_u64() noexcept {
        std::uint64_t z = (state_ += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31u);
    }

    // Uniform double in [0.0, 1.0) with exact 53-bit IEEE-754 mantissa resolution.
    double next_uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11u) * (1.0 / 9007199254740992.0);
    }

private:
    std::uint64_t state_;
};

struct TreeVerifyResult {
    std::vector<std::int32_t> accepted_tokens;        // Accepted draft tokens (excludes root & bonus)
    std::vector<std::int32_t> accepted_node_indices;  // [0, c1, c2, ...] for KV-cache compaction
    std::int32_t bonus_token = -1;                    // Next token from deepest accepted node
    bool has_bonus_token = false;

    std::size_t accepted_draft_count() const noexcept { return accepted_tokens.size(); }
    std::size_t total_emitted_tokens() const noexcept {
        return accepted_tokens.size() + (has_bonus_token ? 1u : 0u);
    }
};

// Greedy tree verification: walks from root to the deepest child matching the target model's
// argmax token at each step, returning the accepted draft tokens, KV compaction indices,
// and the bonus token predicted at the deepest accepted node.
inline TreeVerifyResult verify_tree_greedy(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::int32_t>& target_argmax_tokens) {
    TreeVerifyResult result;
    const std::size_t n = tree.num_nodes();
    if (n == 0 || topology.num_nodes() != n || topology.children.size() != n ||
        target_argmax_tokens.empty()) {
        return result;
    }

    std::size_t curr = 0;
    result.accepted_node_indices.push_back(0);

    std::size_t guard = 0;
    while (curr < n && curr < target_argmax_tokens.size() && guard <= n) {
        const std::int32_t target_tok = target_argmax_tokens[curr];
        std::int32_t matched_child = -1;
        for (const std::int32_t child_idx : topology.children[curr]) {
            if (child_idx > 0 && static_cast<std::size_t>(child_idx) < n &&
                tree.nodes[static_cast<std::size_t>(child_idx)].token_id == target_tok) {
                matched_child = child_idx;
                break;
            }
        }

        if (matched_child < 0) {
            result.bonus_token = target_tok;
            result.has_bonus_token = true;
            break;
        }

        const std::size_t next = static_cast<std::size_t>(matched_child);
        if (next >= target_argmax_tokens.size()) {
            // Target did not evaluate child node; accept the token as bonus and stop safely.
            result.bonus_token = target_tok;
            result.has_bonus_token = true;
            break;
        }

        result.accepted_tokens.push_back(target_tok);
        result.accepted_node_indices.push_back(matched_child);
        curr = next;
        ++guard;
    }

    return result;
}

// Greedy tree verification convenience overload taking per-node target logits or probabilities.
// Ignores NaN/Inf scores safely when computing argmax.
inline TreeVerifyResult verify_tree_greedy_from_scores(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_scores) {
    const std::size_t count = std::min(tree.num_nodes(), target_scores.size());
    std::vector<std::int32_t> argmax_tokens;
    argmax_tokens.reserve(count);

    for (std::size_t i = 0; i < count; ++i) {
        const auto& scores = target_scores[i];
        std::int32_t best_id = -1;
        float best_val = -std::numeric_limits<float>::infinity();
        for (std::size_t v = 0; v < scores.size(); ++v) {
            const float s = scores[v];
            if (std::isfinite(s) && (best_id < 0 || s > best_val)) {
                best_val = s;
                best_id = static_cast<std::int32_t>(v);
            }
        }
        if (best_id < 0 && !scores.empty()) {
            best_id = 0;
        }
        argmax_tokens.push_back(best_id);
    }

    return verify_tree_greedy(tree, topology, argmax_tokens);
}

// Lossless speculative tree verification via exact multi-branch rejection sampling.
//
// Mathematical guarantee (Delta-KLD = 0.000):
// At each node curr with normalized target distribution p(x) and distinct drafted children
// {c_k} with tokens t_k and draft probabilities q_k = exp(token_log_prob_k):
//   - Accept child c_k with probability alpha_k = min(p(t_k), q_k).
//   - Otherwise (with probability Z_res = 1 - sum_k alpha_k), stop and sample the bonus
//     token from the normalized residual distribution r(x) / Z_res, where
//       r(t_k) = max(0, p(t_k) - q_k), and r(x) = p(x) for x not in {t_k}.
// Because alpha_k + r(t_k) = p(t_k) for every child and r(x) = p(x) for every non-child,
// the marginal distribution of every emitted token equals p(x) exactly (Delta-KLD = 0.000).
inline TreeVerifyResult verify_tree_lossless(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_probs,
    Eagle3TreeRng& rng) {
    TreeVerifyResult result;
    const std::size_t n = tree.num_nodes();
    if (n == 0 || topology.num_nodes() != n || topology.children.size() != n ||
        target_probs.empty()) {
        return result;
    }

    std::size_t curr = 0;
    result.accepted_node_indices.push_back(0);

    std::vector<double> p_norm;
    std::vector<double> residual;

    std::size_t guard = 0;
    while (curr < n && curr < target_probs.size() && guard <= n) {
        const std::vector<float>& raw_p = target_probs[curr];
        const std::size_t vocab_size = raw_p.size();
        if (vocab_size == 0) {
            break;
        }

        // Sanitize & normalize target distribution p(x).
        p_norm.assign(vocab_size, 0.0);
        double p_sum = 0.0;
        for (std::size_t v = 0; v < vocab_size; ++v) {
            const float val = raw_p[v];
            if (std::isfinite(val) && val > 0.0f) {
                p_norm[v] = static_cast<double>(val);
                p_sum += p_norm[v];
            }
        }
        if (!(p_sum > 0.0) || !std::isfinite(p_sum)) {
            // Degenerate target distribution (all NaN/Inf/zero): fall back to uniform safely.
            const double inv_v = 1.0 / static_cast<double>(vocab_size);
            std::fill(p_norm.begin(), p_norm.end(), inv_v);
        } else {
            const double inv_sum = 1.0 / p_sum;
            for (std::size_t v = 0; v < vocab_size; ++v) {
                p_norm[v] *= inv_sum;
            }
        }

        // Compute per-child acceptance masses alpha_k = min(p(t_k), q_k) and residual r(x).
        residual = p_norm;
        std::vector<std::pair<std::int32_t, double>> child_alphas;
        child_alphas.reserve(topology.children[curr].size());
        double total_alpha = 0.0;

        for (const std::int32_t child_idx : topology.children[curr]) {
            if (child_idx <= 0 || static_cast<std::size_t>(child_idx) >= n) {
                continue;
            }
            const std::size_t cu = static_cast<std::size_t>(child_idx);
            if (cu >= target_probs.size() || target_probs[cu].empty()) {
                // Target did not evaluate this child; do not accept into an unevaluated node.
                continue;
            }
            const DraftTreeNode& child_node = tree.nodes[cu];
            if (child_node.token_id < 0 ||
                static_cast<std::size_t>(child_node.token_id) >= vocab_size) {
                continue;
            }
            const std::size_t tok = static_cast<std::size_t>(child_node.token_id);
            double q_k = 0.0;
            if (std::isfinite(child_node.token_log_prob)) {
                q_k = std::exp(static_cast<double>(std::min(child_node.token_log_prob, 0.0f)));
            }
            // Use residual[tok] (guards against any manually constructed duplicate child tokens).
            const double alpha_k = std::min(residual[tok], q_k);
            if (alpha_k > 0.0) {
                residual[tok] = std::max(0.0, residual[tok] - alpha_k);
                total_alpha += alpha_k;
                child_alphas.emplace_back(child_idx, alpha_k);
            }
        }

        const double u = rng.next_uniform01();
        if (u < total_alpha && !child_alphas.empty()) {
            double accum = 0.0;
            std::int32_t chosen_child = child_alphas.back().first;
            for (const auto& [child_idx, alpha_k] : child_alphas) {
                accum += alpha_k;
                if (u < accum) {
                    chosen_child = child_idx;
                    break;
                }
            }
            const std::size_t next = static_cast<std::size_t>(chosen_child);
            result.accepted_tokens.push_back(tree.nodes[next].token_id);
            result.accepted_node_indices.push_back(chosen_child);
            curr = next;
            ++guard;
            continue;
        }

        // Reject all children at curr (or curr is a leaf): sample bonus token from residual r(x).
        double res_sum = 0.0;
        for (const double r : residual) {
            res_sum += r;
        }

        const std::vector<double>& dist = (res_sum > 0.0 && std::isfinite(res_sum)) ? residual : p_norm;
        const double norm_total = (res_sum > 0.0 && std::isfinite(res_sum)) ? res_sum : 1.0;

        const double u_res = rng.next_uniform01() * norm_total;
        double cdf = 0.0;
        std::int32_t sampled_tok = static_cast<std::int32_t>(vocab_size - 1u);
        for (std::size_t v = 0; v < vocab_size; ++v) {
            cdf += dist[v];
            if (u_res < cdf) {
                sampled_tok = static_cast<std::int32_t>(v);
                break;
            }
        }

        result.bonus_token = sampled_tok;
        result.has_bonus_token = true;
        break;
    }

    return result;
}

inline TreeVerifyResult verify_tree_lossless(
    const DraftTree& tree,
    const TreeAttentionTopology& topology,
    const std::vector<std::vector<float>>& target_probs,
    std::uint64_t seed) {
    Eagle3TreeRng rng(seed);
    return verify_tree_lossless(tree, topology, target_probs, rng);
}

}  // namespace strata::core
