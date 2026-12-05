// include/strata/spec/sam_drafter.hpp
// Lossless (Delta KLD = 0.0000) O(1) Suffix Automaton Drafter (SamDrafter), SamLookupSource,
// CascadeRouter, AdaptiveSpecController, and Wave 25 UnbiasedAdaptiveSpecController.
#pragma once

#include "strata/spec/draft_source.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <unordered_map>
#include <vector>

namespace strata::spec {

/// Online O(1)-amortized Suffix Automaton over token IDs (no hash eviction; bounded sliding rebuild for 32GB RAM safety).
class SamDrafter {
public:
    struct State {
        int link = -1;
        int len = 0;
        int last_pos = -1;
        int prev_pos = -1;
        std::unordered_map<int32_t, int> next;
    };

    explicit SamDrafter(size_t reserve_tokens = 4096, size_t max_tokens = 65536)
        : max_tokens_(max_tokens >= 1024 ? max_tokens : 65536) {
        states_.reserve(std::min(reserve_tokens, max_tokens_) * 2 + 1);
        tokens_.reserve(std::min(reserve_tokens, max_tokens_));
        states_.push_back(State{});
    }

    static size_t env_max_tokens() noexcept {
        const char* e = std::getenv("STRATA_SAM_MAX_TOKENS");
        if (e != nullptr && e[0] != '\0') {
            const long long v = std::atoll(e);
            if (v >= 1024 && v <= 524288) return static_cast<size_t>(v);
        }
        return 65536;
    }

    void reset() {
        states_.clear();
        tokens_.clear();
        states_.push_back(State{});
        last_state_ = 0;
        match_state_ = 0;
        match_len_ = 0;
    }

    void append(const int32_t* toks, size_t n) {
        if (!toks || n == 0) return;
        for (size_t i = 0; i < n; ++i) extend(toks[i]);
    }

    /// Extend the automaton with one committed token (amortized O(1)).
    /// Per SAM-Decoding (arXiv:2411.10666): advance_match runs BEFORE extending the automaton so
    /// match_state_ strictly references prior history (states_[match_state_].last_pos < pos).
    void extend(int32_t tok) {
        if (tokens_.size() >= max_tokens_) {
            rebuild_sliding_half();
        }
        advance_match(tok);

        const int pos = static_cast<int>(tokens_.size());
        tokens_.push_back(tok);
        const int cur = static_cast<int>(states_.size());
        states_.push_back(State{-1, states_[last_state_].len + 1, pos, -1, {}});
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
        int up = states_[cur].link;
        for (int hop = 0; hop < 4 && up > 0; ++hop) {
            if (states_[up].last_pos != pos) {
                states_[up].prev_pos = states_[up].last_pos;
                states_[up].last_pos = pos;
            }
            up = states_[up].link;
        }
        last_state_ = cur;
    }

    /// Propose up to `k` draft tokens from the longest matching suffix occurrence in O(k).
    std::vector<int32_t> draft(size_t k) const {
        std::vector<int32_t> out;
        if (k == 0 || match_len_ <= 0 || match_state_ <= 0) return out;
        const int raw_end = states_[match_state_].last_pos;
        const int end_pos = (raw_end >= 0 && static_cast<size_t>(raw_end + 1) >= tokens_.size())
            ? states_[match_state_].prev_pos : raw_end;
        if (end_pos < 0 || static_cast<size_t>(end_pos + 1) >= tokens_.size()) return out;
        out.reserve(k);
        for (size_t i = 1; i <= k && static_cast<size_t>(end_pos + i) < tokens_.size(); ++i) {
            out.push_back(tokens_[static_cast<size_t>(end_pos + i)]);
        }
        return out;
    }

    /// Non-destructive virtual continuation after `extra[0..n_extra-1]` (DraftSource / --lookup-chain compatible).
    int propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out, int* out_match = nullptr) const {
        if (out_match) *out_match = 0;
        if (max_k <= 0 || !out || tokens_.empty()) return 0;
        int s = match_state_;
        int l = match_len_;
        if (extra && n_extra > 0) {
            for (int i = 0; i < n_extra; ++i) {
                const int32_t tok = extra[i];
                while (s > 0 && states_[s].next.find(tok) == states_[s].next.end()) {
                    s = states_[s].link;
                    l = (s >= 0) ? states_[s].len : 0;
                }
                if (s >= 0) {
                    auto it = states_[s].next.find(tok);
                    if (it != states_[s].next.end()) {
                        s = it->second;
                        ++l;
                    } else {
                        s = 0;
                        l = 0;
                    }
                } else {
                    s = 0;
                    l = 0;
                }
            }
        }
        if (l <= 0 || s <= 0) return 0;
        const int raw_end = states_[s].last_pos;
        const int end_pos = (raw_end >= 0 && static_cast<size_t>(raw_end + 1) >= tokens_.size() && n_extra == 0)
            ? states_[s].prev_pos : raw_end;
        if (end_pos < 0) return 0;
        int produced = 0;
        const size_t n_tok = tokens_.size();
        for (int i = 1; i <= max_k; ++i) {
            const size_t idx = static_cast<size_t>(end_pos + i);
            if (idx < n_tok) {
                out[produced++] = tokens_[idx];
            } else if (extra && n_extra > 0 && (idx - n_tok) < static_cast<size_t>(n_extra)) {
                out[produced++] = extra[idx - n_tok];
            } else {
                break;
            }
        }
        if (produced > 0 && out_match) *out_match = l;
        return produced;
    }

    int match_len() const noexcept { return match_len_; }
    size_t size() const noexcept { return tokens_.size(); }
    const std::vector<int32_t>& history() const noexcept { return tokens_; }

private:
    void advance_match(int32_t tok) {
        int s = match_state_;
        int l = match_len_;
        while (s > 0 && states_[s].next.find(tok) == states_[s].next.end()) {
            s = states_[s].link;
            l = (s >= 0) ? states_[s].len : 0;
        }
        if (s >= 0) {
            auto it = states_[s].next.find(tok);
            if (it != states_[s].next.end()) {
                match_state_ = it->second;
                match_len_ = l + 1;
                return;
            }
        }
        match_state_ = 0;
        match_len_ = 0;
    }

    void rebuild_sliding_half() {
        const size_t keep = max_tokens_ / 2;
        std::vector<int32_t> tail(tokens_.end() - static_cast<std::ptrdiff_t>(keep), tokens_.end());
        reset();
        for (int32_t t : tail) extend(t);
    }

    size_t max_tokens_ = 65536;
    std::vector<State> states_;
    std::vector<int32_t> tokens_;
    int last_state_ = 0;
    int match_state_ = 0;
    int match_len_ = 0;
};

/// DraftSource adapter for SamDrafter (enables seamless opt-in wiring into propose_from_sources / --lookup-chain).
class SamLookupSource final : public DraftSource {
public:
    explicit SamLookupSource(SamDrafter& sam) : sam_(sam) {}
    const char* name() const override { return "sam-lookup"; }
    void reset() override { sam_.reset(); }
    void append(const int32_t* tokens, size_t n) override { sam_.append(tokens, n); }
    int propose(const int32_t* tail, int n_tail, int n_pending, int max_k, int32_t* out, int* match) override {
        const int pending = (n_pending < n_tail) ? n_pending : n_tail;
        const int32_t* extra = (tail && pending > 0) ? (tail + (n_tail - pending)) : nullptr;
        return sam_.propose_after(extra, pending, max_k, out, match);
    }

private:
    SamDrafter& sam_;
};

/// CascadeRouter: skips neural drafter (DFlash 2 / MTP) forward pass on strong SAM matches (L_skip: MTP=4, DFlash2=6).
inline bool cascade_should_skip_neural_draft(int sam_match_len, bool is_dflash2) noexcept {
    const int l_skip = is_dflash2 ? 6 : 4;
    return sam_match_len >= l_skip;
}

/// Legacy Wave 11B AdaptiveSpecController (kept intact for backwards compatibility with v7_all_optimizations_test).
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

/// Wave 25 STRATA_ADAPTIVE_SPEC_LEN=1 (opt-in, default OFF):
/// Unbiased per-token acceptance ratio EMA (ema_acc / ema_eval) with staged hysteresis tuned for
/// RX 7800 XT ja (~49.2% -> k=1..2) vs code (~76.4% -> k=4) without HIP Graph thrashing (min_dwell=8).
struct UnbiasedAdaptiveSpecController {
    int current_k = 3;
    int initial_k = 3;
    int min_k = 1;
    int max_k = 6;
    int min_dwell = 8;
    int steps_since_switch = 0;
    float gamma = 0.90f;
    float prior_w = 4.0f;
    float prior_p = 0.65f;
    float ema_acc = 2.60f;
    float ema_eval = 4.00f;

    void configure(int start_k, int lo_k, int hi_k) noexcept {
        min_k = std::max(1, lo_k);
        max_k = std::max(min_k, hi_k);
        initial_k = std::clamp(start_k, min_k, max_k);
        reset_for_request();
    }

    void reset_for_request() noexcept {
        current_k = initial_k;
        steps_since_switch = 0;
        ema_acc = prior_w * prior_p;
        ema_eval = prior_w;
    }

    float estimated_p() const noexcept {
        return ema_eval > 1e-6f ? (ema_acc / ema_eval) : prior_p;
    }

    int observe(int drafts_offered, int accepted, bool sam_strong_match = false) noexcept {
        if (drafts_offered <= 0) return current_k;
        const int a = std::clamp(accepted, 0, drafts_offered);
        const int n_eval = std::min(drafts_offered, a + 1);
        ema_acc = gamma * ema_acc + static_cast<float>(a);
        ema_eval = gamma * ema_eval + static_cast<float>(n_eval);
        ++steps_since_switch;
        if (steps_since_switch < min_dwell) return current_k;

        const float p = estimated_p();
        const float sam_boost = sam_strong_match ? 0.04f : 0.0f;
        const float up = up_threshold(current_k) - sam_boost;
        const float dn = down_threshold(current_k);

        int target_k = current_k;
        if (current_k < max_k && p > up) {
            target_k = current_k + 1;
        } else if (current_k > min_k && p < dn) {
            target_k = current_k - 1;
        }
        if (target_k != current_k) {
            current_k = target_k;
            steps_since_switch = 0;
        }
        return current_k;
    }

    static float up_threshold(int k) noexcept {
        switch (k) {
            case 1: return 0.59f;
            case 2: return 0.69f;
            case 3: return 0.76f;
            case 4: return 0.84f;
            default: return 0.90f;
        }
    }

    static float down_threshold(int k) noexcept {
        switch (k) {
            case 2: return 0.51f;
            case 3: return 0.61f;
            case 4: return 0.68f;
            default: return (k >= 5) ? 0.76f : 0.0f;
        }
    }
};

}  // namespace strata::spec
