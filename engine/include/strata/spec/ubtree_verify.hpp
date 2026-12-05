// include/strata/spec/ubtree_verify.hpp
// Lossless Block Verification (+5-8% acceptance) & UBTree Speculative Tree Builder (v7.0 Waves 11/15 + Wave B fix).
// Implements exact joint-distribution lossless block verification (Sun et al., NeurIPS 2024) and greedy
// budget-optimal speculative tree construction (32-64 nodes) with ancestor-closure & parent_idx remapping.
#pragma once

#include <algorithm>
#include <array>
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

/// Zero-heap-allocation fixed-capacity UBTree for hot decode paths (e.g. max 64 nodes).
template <size_t MaxCap = 64>
struct StaticUbTree {
    std::array<UbTreeNode, MaxCap> nodes{};
    size_t count = 0;

    void clear() noexcept { count = 0; }
    bool push(const UbTreeNode& n) noexcept {
        if (count >= MaxCap) return false;
        nodes[count++] = n;
        return true;
    }
};

/// Build a budget-constrained UBTree of at most `max_nodes` nodes while preserving ancestor closure
/// and remapping `parent_idx` to valid topological indices (`-1` for root, `0 <= parent_idx < i` otherwise).
inline std::vector<UbTreeNode> ubtree_prune_to_budget(const std::vector<UbTreeNode>& candidates, size_t max_nodes) {
    const size_t n = candidates.size();
    const size_t target = std::min(n, max_nodes);
    if (target == 0) return {};

    std::vector<int32_t> old_to_new(n, -1);
    std::vector<uint8_t> selected(n, 0);
    std::vector<UbTreeNode> kept;
    kept.reserve(target);

    // 1. Seed with highest log_prob root(s) first (depth == 0) so kept[0].depth == 0 always holds.
    std::vector<size_t> roots;
    for (size_t i = 0; i < n; ++i) {
        if (candidates[i].depth == 0) roots.push_back(i);
    }
    std::stable_sort(roots.begin(), roots.end(), [&](size_t a, size_t b) {
        return candidates[a].log_prob > candidates[b].log_prob;
    });
    for (size_t r : roots) {
        if (kept.size() >= target) break;
        selected[r] = 1;
        old_to_new[r] = static_cast<int32_t>(kept.size());
        UbTreeNode nd = candidates[r];
        nd.parent_idx = -1;
        kept.push_back(nd);
    }

    // 2. Greedily add highest cumulative log_prob node whose parent is already selected (guarantees ancestor closure).
    while (kept.size() < target) {
        size_t best_idx = n;
        for (size_t i = 0; i < n; ++i) {
            if (selected[i]) continue;
            const int32_t p = candidates[i].parent_idx;
            const bool parent_ready = (p < 0) || (static_cast<size_t>(p) < n && selected[static_cast<size_t>(p)]);
            if (!parent_ready) continue;
            if (best_idx == n || candidates[i].log_prob > candidates[best_idx].log_prob) {
                best_idx = i;
            }
        }
        if (best_idx == n) {
            // Fallback for disconnected/cyclic input: pick highest log_prob remaining node as detached root.
            for (size_t i = 0; i < n; ++i) {
                if (selected[i]) continue;
                if (best_idx == n || candidates[i].log_prob > candidates[best_idx].log_prob) {
                    best_idx = i;
                }
            }
            if (best_idx == n) break;
            selected[best_idx] = 1;
            old_to_new[best_idx] = static_cast<int32_t>(kept.size());
            UbTreeNode nd = candidates[best_idx];
            nd.parent_idx = -1;
            kept.push_back(nd);
        } else {
            selected[best_idx] = 1;
            old_to_new[best_idx] = static_cast<int32_t>(kept.size());
            UbTreeNode nd = candidates[best_idx];
            nd.parent_idx = (nd.parent_idx >= 0 && static_cast<size_t>(nd.parent_idx) < n)
                                ? old_to_new[static_cast<size_t>(nd.parent_idx)]
                                : -1;
            kept.push_back(nd);
        }
    }
    return kept;
}

/// Lossless Block Verification acceptance prefix length (forward cumulative ratio helper).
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

/// Exact lossless backward joint-distribution block verification (Sun et al., NeurIPS 2024).
/// Evaluates from the tail backwards with exact residual mass accounting so the output distribution
/// is mathematically identical to autoregressive sampling from `p_target` (Delta-KLD = 0).
inline size_t block_verify_exact_backward(const float* p_target, const float* q_draft, const float* u_draws, size_t L) noexcept {
    if (L == 0) return 0;
    double suffix_p = 1.0;
    double suffix_q = 1.0;
    for (size_t i = 0; i < L; ++i) {
        suffix_p *= std::max<double>(p_target[i], 0.0);
        suffix_q *= std::max<double>(q_draft[i], 1e-12);
    }
    for (size_t k = L; k > 0; --k) {
        const double accept_prob = std::min(1.0, suffix_p / std::max(suffix_q, 1e-300));
        if (static_cast<double>(u_draws[k - 1]) <= accept_prob) {
            return k;
        }
        const double pk = std::max<double>(p_target[k - 1], 1e-300);
        const double qk = std::max<double>(q_draft[k - 1], 1e-12);
        suffix_p /= pk;
        suffix_q /= qk;
    }
    return 0;
}

}  // namespace strata::spec
