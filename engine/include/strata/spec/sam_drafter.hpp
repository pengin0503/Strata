// include/strata/spec/sam_drafter.hpp
// Lossless (Delta KLD = 0.0000) O(1) Suffix Automaton Drafter (SamDrafter), CascadeRouter,
// and AdaptiveSpecController (STRATA_ADAPTIVE_SPEC=1 with EMA + hysteresis) for Wave 11B.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::spec {

/// Online O(1)-amortized Suffix Automaton over token IDs (scales cleanly to 256K-512K without hash eviction).
class SamDrafter {
public:
    struct State {
        int link = -1;
        int len = 0;
        int last_pos = -1;
        std::unordered_map<int32_t, int> next;
    };

    explicit SamDrafter(size_t reserve_tokens = 4096) {
        states_.reserve(reserve_tokens * 2 + 1);
        tokens_.reserve(reserve_tokens);
        states_.push_back(State{});
    }

    void reset() {
        states_.clear();
        tokens_.clear();
        states_.push_back(State{});
        last_state_ = 0;
        match_state_ = 0;
        match_len_ = 0;
    }

    /// Extend the automaton with one committed token (amortized O(1)).
    void extend(int32_t tok) {
        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(tok);
        const int cur = static_cast<int>(states_.size());
        states_.push_back(State{-1, states_[last_state_].len + 1, pos, {}});
        int p = last_state_;
        while (p != -1 && states_[p].next.find(tok) == states_[p].next.end()) {
            states_[p].next[tok] = cur;
            p = states_[p].link;
        }
        if (p == -1) {
            states_[cur].link = 0;
        } else {
            const int q = states_[p].next[tok];
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                const int clone = static_cast<int>(states_.size());
                states_.push_back(states_[q]);
                states_[clone].len = states_[p].len + 1;
                while (p != -1) {
                    auto it = states_[p].next.find(tok);
                    if (it == states_[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[cur].link = clone;
            }
        }
        last_state_ = cur;
        advance_match(tok);
    }

    /// Propose up to `k` draft tokens from the longest matching suffix occurrence in O(k).
    std::vector<int32_t> draft(size_t k) const {
        std::vector<int32_t> out;
        if (match_len_ <= 0 || match_state_ <= 0) return out;
        const int end_pos = states_[match_state_].last_pos;
        if (end_pos < 0 || static_cast<size_t>(end_pos + 1) >= tokens_.size()) return out;
        out.reserve(k);
        for (size_t i = 1; i <= k && static_cast<size_t>(end_pos + i) < tokens_.size(); ++i) {
            out.push_back(tokens_[static_cast<size_t>(end_pos + i)]);
        }
        return out;
    }

    int match_len() const noexcept { return match_len_; }

private:
    void advance_match(int32_t tok) {
        int s = match_state_;
        int l = match_len_;
        while (s > 0 && states_[s].next.find(tok) == states_[s].next.end()) {
            s = states_[s].link;
            l = (s >= 0) ? states_[s].len : 0;
        }
        auto it = (s >= 0) ? states_[s].next.find(tok) : states_[0].next.end();
        if (s >= 0 && it != states_[s].next.end() && it->second != last_state_) {
            match_state_ = it->second;
            match_len_ = l + 1;
        } else {
            match_state_ = 0;
            match_len_ = 0;
        }
    }

    std::vector<State> states_;
    std::vector<int32_t> tokens_;
    int last_state_ = 0;
    int match_state_ = 0;
    int match_len_ = 0;
};

/// CascadeRouter: skips neural drafter (DFlash 2 / MTP) forward pass on strong SAM matches (L_skip: MTP=4, DFlash2=6).
inline bool cascade_should_skip_neural_draft(int sam_match_len, bool is_dflash2) noexcept {
    const int l_skip = is_dflash2 ? 6 : 4;
    return sam_match_len >= l_skip;
}

/// STRATA_ADAPTIVE_SPEC=1: EMA acceptance & cache-hit controller with hysteresis (min_dwell=8, margin=4%)
/// to prevent HIP Graph thrashing across varying prompt lengths (32K ja/code vs 256K ja/code).
struct AdaptiveSpecController {
    int current_k = 3;
    int min_k = 1;
    int max_k = 7;
    int min_dwell = 8;
    int steps_since_switch = 0;
    float margin = 0.04f;
    float ema_accept = 0.70f;
    float ema_decay = 0.85f;

    int update(float step_accept_rate, bool sam_strong_match) noexcept {
        ema_accept = ema_decay * ema_accept + (1.0f - ema_decay) * step_accept_rate;
        ++steps_since_switch;
        if (steps_since_switch < min_dwell) return current_k;

        int target_k = current_k;
        if (sam_strong_match && ema_accept > 0.75f + margin) {
            target_k = std::min(max_k, current_k + 1);
        } else if (ema_accept > 0.80f + margin) {
            target_k = std::min(max_k, current_k + 1);
        } else if (ema_accept < 0.45f - margin) {
            target_k = std::max(min_k, current_k - 1);
        }
        if (target_k != current_k) {
            current_k = target_k;
            steps_since_switch = 0;
        }
        return current_k;
    }
};

}  // namespace strata::spec
