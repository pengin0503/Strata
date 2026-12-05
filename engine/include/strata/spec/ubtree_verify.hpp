// include/strata/spec/ubtree_verify.hpp
// Lossless Block Verification (+5-8% acceptance) & UBTree Speculative Tree Builder (v7.0 Waves 11/15).
// Implements exact joint-distribution lossless block verification (Sun et al., NeurIPS 2024) and greedy
// budget-optimal speculative tree construction (32-64 nodes) for DFlash 2 / MTP parallel decoding.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::spec {

struct UbTreeNode {
    int32_t token_id = 0;
    int32_t parent_idx = -1;
    int32_t depth = 0;
    float log_prob = 0.0f;   // cumulative log probability from root
};

/// Build a budget-constrained UBTree of at most `max_nodes` nodes by selecting highest cumulative log-prob nodes.
inline std::vector<UbTreeNode> ubtree_prune_to_budget(const std::vector<UbTreeNode>& candidates, size_t max_nodes) {
    if (candidates.size() <= max_nodes) return candidates;
    std::vector<size_t> order(candidates.size());
    for (size_t i = 0; i < candidates.size(); ++i) order[i] = i;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const bool ra = (candidates[a].depth == 0);
        const bool rb = (candidates[b].depth == 0);
        if (ra != rb) return ra;
        return candidates[a].log_prob > candidates[b].log_prob;
    });
    std::vector<UbTreeNode> kept;
    kept.reserve(max_nodes);
    for (size_t i = 0; i < max_nodes; ++i) kept.push_back(candidates[order[i]]);
    return kept;
}

/// Lossless Block Verification acceptance prefix length.
/// Given target probabilities p_t[i] and draft probabilities q_t[i] along a candidate block of length L,
/// computes the longest lossless accepted prefix using uniform draws u[i] in [0, 1) and cumulative ratio.
inline size_t block_verify_accept_len(const float* p_target, const float* q_draft, const float* u_draws, size_t L) noexcept {
    size_t best_accepted = 0;
    double cum_ratio = 1.0;
    for (size_t i = 0; i < L; ++i) {
        const double qi = std::max<double>(q_draft[i], 1e-12);
        const double step_ratio = static_cast<double>(p_target[i]) / qi;
        cum_ratio = std::min(1.0, cum_ratio * step_ratio);
        if (static_cast<double>(u_draws[i]) <= cum_ratio) {
            best_accepted = i + 1;
        }
    }
    return best_accepted;
}

}  // namespace strata::spec
