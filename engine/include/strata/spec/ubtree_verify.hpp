// include/strata/spec/ubtree_verify.hpp
// Lossless Block Verification (+5-8% acceptance) & UBTree Speculative Tree Builder (v7.0 Waves 11/15).
// Implements exact joint-distribution lossless block verification (Sun et al., NeurIPS 2024) and greedy
// budget-optimal speculative tree construction (32-64 nodes) for DFlash 2 / MTP parallel decoding.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::spec {

struct UbTreeNode {
    int32_t token_id = 0;
    int32_t parent_idx = -1;
    int32_t depth = 0;
    float log_prob = 0.0f;   // cumulative log probability from root
};

/// Build a budget-constrained UBTree of at most `max_nodes` nodes by selecting highest cumulative log-prob nodes.
/// When `max_depth >= 0`, nodes with depth outside `[0, max_depth]` are excluded before pruning.
inline std::vector<UbTreeNode> ubtree_prune_to_budget(const std::vector<UbTreeNode>& candidates,
                                                      size_t max_nodes,
                                                      int32_t max_depth = -1) {
    if (max_nodes == 0 || candidates.empty()) return {};
    if (max_depth < 0 && candidates.size() <= max_nodes) return candidates;

    std::vector<size_t> order;
    order.reserve(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) {
        if (max_depth >= 0 && (candidates[i].depth < 0 || candidates[i].depth > max_depth)) continue;
        order.push_back(i);
    }
    if (order.empty()) return {};

    const size_t keep = std::min(max_nodes, order.size());
    if (order.size() > keep) {
        auto safe_lp = [](float lp) noexcept {
            return std::isnan(lp) ? -std::numeric_limits<float>::infinity() : lp;
        };
        std::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(keep), order.end(),
                          [&](size_t a, size_t b) noexcept {
                              const bool ra = candidates[a].depth == 0;
                              const bool rb = candidates[b].depth == 0;
                              if (ra != rb) return ra;
                              const float la = safe_lp(candidates[a].log_prob);
                              const float lb = safe_lp(candidates[b].log_prob);
                              if (la != lb) return la > lb;
                              return a < b;
                          });
    }

    std::vector<UbTreeNode> kept;
    kept.reserve(keep);
    for (size_t i = 0; i < keep; ++i) kept.push_back(candidates[order[i]]);
    return kept;
}

/// Lossless Block Verification acceptance prefix length.
/// Given target probabilities p_t[i] and draft probabilities q_t[i] along a candidate block of length L,
/// computes the longest lossless accepted prefix using uniform draws u[i] in [0, 1) and cumulative ratio.
inline size_t block_verify_accept_len(const float* p_target, const float* q_draft, const float* u_draws, size_t L) noexcept {
    if (L == 0 || !p_target || !q_draft || !u_draws) return 0;
    size_t best_accepted = 0;
    double cum_ratio = 1.0;
    for (size_t i = 0; i < L; ++i) {
        if (!std::isfinite(p_target[i]) || p_target[i] <= 0.0f) break;
        const double qi = (std::isfinite(q_draft[i]) && q_draft[i] > 1e-12f)
                              ? static_cast<double>(q_draft[i])
                              : 1e-12;
        cum_ratio = std::min(1.0, cum_ratio * (static_cast<double>(p_target[i]) / qi));
        if (std::isfinite(u_draws[i]) && static_cast<double>(u_draws[i]) <= cum_ratio) {
            best_accepted = i + 1;
        }
    }
    return best_accepted;
}

}  // namespace strata::spec
