// src/spec/suffix_drafter.cpp - see include/strata/spec/suffix_drafter.hpp.
#include "strata/spec/suffix_drafter.hpp"
#include "strata/spec/sam_drafter.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>

namespace strata::spec {

struct SuffixDrafter::SamHolder {
    SamDrafter sam;
    SamHolder() : sam(4096, SamDrafter::env_max_tokens()) {}
};

namespace {
uint64_t mix(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

struct Seg {
    int s, e;
    bool num;
};

// a column of numbers that is a polynomial (degree 0..3) of the row: the backward difference table at the last known sample, advanced one sample at a time
struct ColFit {
    bool ok = false;
    int deg = 0;
    int at = -1;   // number index of the sample the table is at
    long long tab[4] = {0, 0, 0, 0};
    long long advance() {
        for (int k = deg - 1; k >= 0; --k) tab[k] += tab[k + 1];
        return tab[0];
    }
};

bool fit_column(const std::vector<long long>& v, ColFit& f) {
    const int t = static_cast<int>(v.size());
    if (t < 3) return false;
    long long lvl[4][8];
    int len[4];
    for (int i = 0; i < t; ++i) lvl[0][i] = v[i];
    len[0] = t;
    for (int k = 1; k < 4; ++k) {
        len[k] = std::max(0, len[k - 1] - 1);
        for (int i = 0; i < len[k]; ++i) lvl[k][i] = lvl[k - 1][i + 1] - lvl[k - 1][i];
    }
    for (int deg = 0; deg < 4; ++deg) {
        const int need = deg == 0 ? 3 : deg + 2;   // samples needed so that the deg-th difference is confirmed twice
        if (t < need || len[deg] < 2) continue;
        bool constant = true;
        for (int i = 1; i < len[deg]; ++i) constant = constant && lvl[deg][i] == lvl[deg][0];
        if (!constant) continue;
        f.ok = true;
        f.deg = deg;
        for (int k = 0; k <= deg; ++k) f.tab[k] = lvl[k][len[k] - 1];
        return true;
    }
    return false;
}

uint64_t trigram_key(int32_t a, int32_t b, int32_t c) {
    const uint64_t ua = static_cast<uint32_t>(a);
    const uint64_t ub = static_cast<uint32_t>(b);
    const uint64_t uc = static_cast<uint32_t>(c);
    return mix(ua * 0x9E3779B97F4A7C15ull ^ mix(ub + 0x632BE59BD9B4E019ull) ^ (uc << 1)) | 1ull;   // never 0
}

template <typename TokAt>
int match_plain(const uint32_t* pos, int n_pos, const TokAt& tok_at, size_t cur,
                int min_match, int max_match, int max_k, int32_t* out, int& last_match) {
    last_match = 0;
    size_t best_end = 0;
    int best_len = 0;
    for (int w = 0; w < n_pos; ++w) {
        const size_t p = pos[w];
        if (p >= cur) continue;                             // the current suffix itself
        int len = 0;
        while (len < max_match && len <= static_cast<int>(p) &&
               tok_at(p - static_cast<size_t>(len)) == tok_at(cur - static_cast<size_t>(len))) {
            ++len;
        }
        if (len > best_len) { best_len = len; best_end = p; }   // most recent first, so ties keep the newer
    }
    if (best_len < min_match) return 0;
    last_match = best_len;
    int k = 0;
    // The continuation may run into the current suffix (periodic text); reading history up to `cur` is valid.
    for (size_t q = best_end + 1; q <= cur && k < max_k; ++q) out[k++] = tok_at(q);
    return k;
}

template <typename TokAt>
int match_consensus(const uint32_t* pos, int n_pos, const TokAt& tok_at, size_t cur,
                    int min_match, int max_match, int cons_single, int max_k, int32_t* out, int& last_match) {
    last_match = 0;
    size_t ends[SuffixDrafter::WAYS];
    int lens[SuffixDrafter::WAYS];
    int m = 0;
    for (int w = 0; w < n_pos; ++w) {
        const size_t p = pos[w];
        if (p >= cur) continue;
        int len = 0;
        while (len < max_match && len <= static_cast<int>(p) &&
               tok_at(p - static_cast<size_t>(len)) == tok_at(cur - static_cast<size_t>(len))) {
            ++len;
        }
        if (len >= min_match) { ends[m] = p; lens[m] = len; ++m; }
    }
    if (m == 0) return 0;
    int k = 0;
    if (m >= 2) {
        for (; k < max_k; ++k) {
            const size_t a = ends[0] + 1 + static_cast<size_t>(k);
            const size_t b = ends[1] + 1 + static_cast<size_t>(k);
            if (a > cur || b > cur || tok_at(a) != tok_at(b)) break;
            bool ok = true;
            for (int j = 2; j < m && ok; ++j) {
                const size_t c2 = ends[j] + 1 + static_cast<size_t>(k);
                ok = c2 <= cur && tok_at(c2) == tok_at(a);
            }
            if (!ok) break;
            out[k] = tok_at(a);
        }
        if (k > 0) { last_match = std::min(lens[0], lens[1]); return k; }
    }
    int best = 0;
    for (int j = 1; j < m; ++j) if (lens[j] > lens[best]) best = j;
    if (lens[best] < cons_single) return 0;
    for (size_t q = ends[best] + 1; q <= cur && k < max_k; ++q) out[k++] = tok_at(q);
    last_match = lens[best];
    return k;
}
}  // namespace

int numeric_progression_draft(const std::vector<int32_t>& h, int d0, int max_k, int32_t* out) {
    const int n = static_cast<int>(h.size());
    if (d0 < 0 || n < 8 || max_k <= 0) return 0;
    auto isd = [&](int t) { return t >= d0 && t < d0 + 10; };
    const int W = std::min(n, 400);
    std::vector<Seg> segs;
    segs.reserve(96);
    for (int i = n - W; i < n;) {
        const bool d = isd(h[i]);
        int j = i + 1;
        while (j < n && isd(h[j]) == d) ++j;
        segs.push_back({i, j, d});
        i = j;
    }
    if (segs.size() > 1) segs.erase(segs.begin());   // the first one may be cut by the window
    std::vector<int> ns;                             // segment index of every number
    for (size_t k = 0; k < segs.size(); ++k)
        if (segs[k].num) ns.push_back(static_cast<int>(k));
    const int m = static_cast<int>(ns.size());
    if (m < 4) return 0;
    const bool ends_num = segs.back().num;
    const int kn = ends_num ? m - 1 : m;   // complete numbers: 0 .. kn-1
    std::vector<long long> val(kn, -1);
    for (int i = 0; i < kn; ++i) {
        const Seg& g = segs[ns[i]];
        if (g.e - g.s > 12) continue;
        long long x = 0;
        for (int j = g.s; j < g.e; ++j) x = x * 10 + (h[j] - d0);
        val[i] = x;
    }
    // separator after number i (a full one for i <= m-2): the segment that follows it
    auto sep_len = [&](int i) { const Seg& g = segs[ns[i] + 1]; return g.e - g.s; };
    auto sep_tok = [&](int i, int j) { return h[segs[ns[i] + 1].s + j]; };
    auto sep_eq = [&](int a, int b) {
        if (sep_len(a) != sep_len(b)) return false;
        for (int j = 0; j < sep_len(a); ++j)
            if (sep_tok(a, j) != sep_tok(b, j)) return false;
        return true;
    };
    for (int p = 1; p <= 8; ++p) {
        if (m < 3 * p + 1) break;
        bool same = true;
        for (int i = m - 1 - 2 * p; i <= m - 2 && same; ++i) same = sep_eq(i, i - p);
        if (!same) continue;
        auto tsep = [&](int c) {   // number index whose separator is the template of column c
            int j = m - 2;
            while (j >= 0 && j % p != c) --j;
            return j;
        };
        ColFit fits[8];
        bool fitted[8] = {false, false, false, false, false, false, false, false};
        for (int c = 0; c < p; ++c) {
            std::vector<long long> v;
            int last = -1;
            for (int i = kn - 1; i >= 0 && static_cast<int>(v.size()) < 6; --i)
                if (i % p == c) {
                    if (val[i] < 0) { v.clear(); break; }
                    if (last < 0) last = i;
                    v.push_back(val[i]);
                }
            std::reverse(v.begin(), v.end());
            if (last >= 0 && fit_column(v, fits[c])) {
                fits[c].at = last;
                fitted[c] = true;
            }
        }
        auto number_at = [&](int idx, long long& x) {   // the predicted value of number idx (idx >= kn), advancing its column's table
            const int c = idx % p;
            if (!fitted[c]) return false;
            ColFit& f = fits[c];
            while (f.at < idx) { x = f.advance(); f.at += p; }
            return x >= 0;
        };
        std::vector<int32_t> toks;
        int idx = m - 1;
        if (ends_num) {
            long long x = 0;
            if (!number_at(idx, x)) continue;
            const std::string d = std::to_string(x);
            const Seg& g = segs.back();
            const int lp = g.e - g.s;
            if (static_cast<int>(d.size()) < lp) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = (d[j] - '0') == h[g.s + j] - d0;
            if (!pre) continue;
            for (size_t j = lp; j < d.size(); ++j) toks.push_back(d0 + (d[j] - '0'));
            const int t = tsep(idx % p);
            if (t < 0) continue;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        } else {
            const int t = tsep(idx % p);
            if (t < 0) continue;
            const Seg& g = segs.back();   // the partial separator after number m-1
            const int lp = g.e - g.s;
            if (lp > sep_len(t)) continue;
            bool pre = true;
            for (int j = 0; j < lp && pre; ++j) pre = h[g.s + j] == sep_tok(t, j);
            if (!pre) continue;
            for (int j = lp; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        while (static_cast<int>(toks.size()) < max_k) {
            ++idx;
            long long x = 0;
            if (!number_at(idx, x)) break;
            const std::string d = std::to_string(x);
            for (char ch : d) toks.push_back(d0 + (ch - '0'));
            const int t = tsep(idx % p);
            if (t < 0) break;
            for (int j = 0; j < sep_len(t); ++j) toks.push_back(sep_tok(t, j));
        }
        const int k = std::min<int>(max_k, static_cast<int>(toks.size()));
        if (k <= 0) continue;
        for (int i = 0; i < k; ++i) out[i] = toks[i];
        return k;
    }
    return 0;
}

SuffixDrafter::SuffixDrafter(int min_match, int max_match, size_t capacity_tokens)
    : min_match_(std::max(3, min_match)), max_match_(std::max(min_match_, max_match)) {
    const size_t min_cap = std::max<size_t>(capacity_tokens, 16);
    size_t cap = 1;
    while (cap < min_cap * 2) cap <<= 1;                  // load factor <= 0.5 at the nominal capacity
    table_.assign(cap, Slot{});
    mask_ = cap - 1;
    hist_.reserve(capacity_tokens);
}

void SuffixDrafter::set_shadow_sam(bool on) {
    shadow_sam_on_ = on;
    if (!on) {
        sam_holder_.reset();
        sam_synced_ = 0;
    }
}

void SuffixDrafter::configure_from_env() {
    if (const char* c = std::getenv("STRATA_SUFFIX_CONS"); c != nullptr && c[0] != '\0') cons_single_ = std::max(0, std::atoi(c));
    if (const char* d = std::getenv("STRATA_SUFFIX_DIGIT0"); d != nullptr && d[0] != '\0') digit0_ = std::atoi(d);
    if (const char* s = std::getenv("STRATA_SHADOW_SAM"); s != nullptr && s[0] == '1') set_shadow_sam(true);
}

void SuffixDrafter::reset() {
    hist_.clear();
    std::fill(table_.begin(), table_.end(), Slot{});
    last_match_ = 0;
    last_source_ = 0;
    sam_synced_ = 0;
    if (sam_holder_) sam_holder_->sam.reset();
}

uint64_t SuffixDrafter::key_at(size_t end) const {
    return trigram_key(hist_[end - 2], hist_[end - 1], hist_[end]);
}

SuffixDrafter::Slot* SuffixDrafter::find_slot(uint64_t key, bool insert) {
    for (size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
        Slot& s = table_[i];
        if (s.key == key) return &s;
        if (s.key == 0) {
            if (!insert) return nullptr;
            s.key = key;
            return &s;
        }
    }
    return nullptr;                                         // table full: the history outgrew its capacity
}

void SuffixDrafter::append(const int32_t* tokens, size_t n) {
    if (tokens == nullptr || n == 0) return;
    for (size_t i = 0; i < n; ++i) {
        hist_.push_back(tokens[i]);
        const size_t end = hist_.size() - 1;
        if (end < 2) continue;
        Slot* s = find_slot(key_at(end), true);
        if (s == nullptr) continue;
        for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
        s->pos[0] = (uint32_t) end;
        if (s->n < WAYS) ++s->n;
    }
}

int SuffixDrafter::propose_plain(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (out == nullptr || n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    auto tok_at = [this](size_t idx) { return hist_[idx]; };
    return match_plain(s->pos, s->n, tok_at, cur, min_match_, max_match_, max_k, out, last_match_);
}

// the continuation the latest earlier occurrences of the current suffix agree on, or a single long match
int SuffixDrafter::propose_consensus(int max_k, int32_t* out) {
    last_match_ = 0;
    const size_t n = hist_.size();
    if (out == nullptr || n < 4 || max_k <= 0) return 0;
    const size_t cur = n - 1;
    const Slot* s = find_slot(key_at(cur), false);
    if (s == nullptr) return 0;
    auto tok_at = [this](size_t idx) { return hist_[idx]; };
    return match_consensus(s->pos, s->n, tok_at, cur, min_match_, max_match_, cons_single_, max_k, out, last_match_);
}

int SuffixDrafter::propose(int max_k, int32_t* out) {
    last_source_ = 0;
    if (out == nullptr || max_k <= 0) { last_match_ = 0; return 0; }
    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0) nn = numeric_progression_draft(hist_, digit0_, std::min(max_k, 16), nb);
    const int nl = cons_single_ > 0 ? propose_consensus(max_k, out) : propose_plain(max_k, out);
    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) last_source_ = 1;
    // Phase H: opt-in lazy ShadowSam (default OFF). Only syncs/queries on demand when trigram match is short or absent.
    if (shadow_sam_on_ && hist_.size() >= static_cast<size_t>(min_match_ + 1) && !(nl >= max_k && last_match_ >= 12)) {
        if (!sam_holder_) sam_holder_ = std::make_shared<SamHolder>();
        if (sam_synced_ > hist_.size()) {
            sam_holder_->sam.reset();
            sam_synced_ = 0;
        }
        if (sam_synced_ < hist_.size()) {
            sam_holder_->sam.append(hist_.data() + sam_synced_, hist_.size() - sam_synced_);
            sam_synced_ = hist_.size();
        }
        const int sm = sam_holder_->sam.match_len();
        if (sm >= min_match_) {
            const auto sv = sam_holder_->sam.draft(static_cast<size_t>(std::min(max_k, 32)));
            const int ns = static_cast<int>(sv.size());
            if (ns > 0 && (nl == 0 || sm > last_match_ || (sm == last_match_ && ns > nl))) {
                std::copy(sv.begin(), sv.end(), out);
                last_match_ = sm;
                last_source_ = 3;
                return ns;
            }
        }
    }
    return nl;
}

int SuffixDrafter::propose_after(const int32_t* extra, int n_extra, int max_k, int32_t* out) {
    last_source_ = 0;
    if (out == nullptr || max_k <= 0) { last_match_ = 0; return 0; }
    if (extra == nullptr || n_extra <= 0) return propose(max_k, out);
    // Non-mutating virtual view over hist_ ++ extra[0..n_extra-1]: never resizes or reallocates hist_.
    const size_t n0 = hist_.size();
    const size_t total = n0 + static_cast<size_t>(n_extra);
    auto tok_at = [this, n0, extra](size_t idx) -> int32_t {
        return idx < n0 ? hist_[idx] : extra[idx - n0];
    };

    int nn = 0;
    int32_t nb[16];
    if (digit0_ >= 0 && total >= 8) {
        const size_t w = std::min<size_t>(total, 400);
        const size_t start = total - w;
        std::vector<int32_t> tail;
        tail.reserve(w);
        for (size_t i = start; i < total; ++i) tail.push_back(tok_at(i));
        nn = numeric_progression_draft(tail, digit0_, std::min(max_k, 16), nb);
    }

    last_match_ = 0;
    int nl = 0;
    if (total >= 4) {
        const size_t cur = total - 1;
        const Slot* s = find_slot(trigram_key(tok_at(cur - 2), tok_at(cur - 1), tok_at(cur)), false);
        if (s != nullptr) {
            nl = cons_single_ > 0
                     ? match_consensus(s->pos, s->n, tok_at, cur, min_match_, max_match_, cons_single_, max_k, out, last_match_)
                     : match_plain(s->pos, s->n, tok_at, cur, min_match_, max_match_, max_k, out, last_match_);
        }
    }

    if (nn > 0 && nn >= nl) {
        std::copy(nb, nb + nn, out);
        last_match_ = max_match_;
        last_source_ = 2;
        return nn;
    }
    if (nl > 0) last_source_ = 1;

    if (shadow_sam_on_ && total >= static_cast<size_t>(min_match_ + 1) && !(nl >= max_k && last_match_ >= 12)) {
        if (!sam_holder_) sam_holder_ = std::make_shared<SamHolder>();
        if (sam_synced_ > n0) {
            sam_holder_->sam.reset();
            sam_synced_ = 0;
        }
        if (sam_synced_ < n0) {
            sam_holder_->sam.append(hist_.data() + sam_synced_, n0 - sam_synced_);
            sam_synced_ = n0;
        }
        int32_t sb[32];
        int sm = 0;
        const int ns = sam_holder_->sam.propose_after(extra, n_extra, std::min(max_k, 32), sb, &sm);
        if (sm >= min_match_ && ns > 0 && (nl == 0 || sm > last_match_ || (sm == last_match_ && ns > nl))) {
            std::copy(sb, sb + ns, out);
            last_match_ = sm;
            last_source_ = 3;
            return ns;
        }
    }
    return nl;
}

}  // namespace strata::spec
