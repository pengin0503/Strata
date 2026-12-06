// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

namespace strata::spec {

namespace {
uint64_t mix(uint64_t x) noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

uint64_t trigram_key(int32_t t0, int32_t t1, int32_t t2) noexcept {
    const uint64_t a = static_cast<uint32_t>(t0);
    const uint64_t b = static_cast<uint32_t>(t1);
    const uint64_t c = static_cast<uint32_t>(t2);
    return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;  // never 0
}
}  // namespace

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    constexpr size_t kMaxPow2 = size_t(1) << (sizeof(size_t) * 8 - 1);
    const size_t target = (capacity_tokens >= (kMaxPow2 >> 1)) ? kMaxPow2 : std::max<size_t>(1, capacity_tokens * 2);
    size_t cap = 1;
    while (cap < target && cap < kMaxPow2) cap <<= 1;  // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    if (capacity_tokens > 0) hist_.reserve(capacity_tokens);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return trigram_key(hist_[end - 2], hist_[end - 1], hist_[end]);
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    if (table_.empty()) return nullptr;
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;  // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (!tokens || n == 0) return;
    const size_t base = hist_.size();
    hist_.insert(hist_.end(), tokens, tokens + n);
    const size_t total = hist_.size();
    const size_t max_pos = static_cast<size_t>(std::numeric_limits<uint32_t>::max());
    for (size_t end = std::max<size_t>(2, base); end < total && end <= max_pos; ++end) {
        Slot* s = find_slot(key_at(end), true);
        if (!s) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = static_cast<uint32_t>(end);
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    return propose_after(nullptr, 0, max_k, out);
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n0 = hist_.size();
    const size_t n_ext = (extra && n_extra > 0) ? static_cast<size_t>(n_extra) : 0;
    const size_t total = n0 + n_ext;
    if (total < 4 || max_k <= 0 || !out || table_.empty()) return 0;

    auto at = [&](size_t idx) noexcept -> int32_t {
        return idx < n0 ? hist_[idx] : extra[idx - n0];
    };

    const size_t cur = total - 1;
    const Slot* s = find_slot(trigram_key(at(cur - 2), at(cur - 1), at(cur)), false);
    if (!s) return 0;

    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < s->n; ++w) {
        const size_t p = s->pos[w];
        if (p >= cur || p >= n0) continue;  // current suffix itself or out-of-range
        int len = 0;
        while (len < max_match_ && static_cast<size_t>(len) <= p &&
               hist_[p - static_cast<size_t>(len)] == at(cur - static_cast<size_t>(len))) {
            ++len;
        }
        if (len > best_len) { best_len = len; best_end = p; }  // most recent first, so ties keep the newer
    }
    if (best_len < min_match_) return 0;
    last_match_ = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = at(q);
    return k;
}

}  // namespace strata::spec
