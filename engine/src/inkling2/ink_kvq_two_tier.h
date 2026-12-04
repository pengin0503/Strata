// engine/src/inkling2/ink_kvq_two_tier.h - kvq Stage 2 host-side two-tier logic
// MIT License - Copyright (c) 2026 Strata contributors
//
// Host-only (no HIP/CUDA include) Stage 2 pieces that must be identical on the
// device path and in the VM-side unit tests:
//
//   * the residency geometry and bytes/token accounting of the code tier;
//   * the deterministic LRU resident-set planner (4,096 slots per
//     (visit, kv_head), first 4 rows pinned as attention sinks, 1,024
//     code-domain candidates before LRU dedup);
//   * the fit/tail/truncation boundary rules (fit a chunk only when it is a
//     whole chunk behind the frontier, i.e. outside the last 8,192-row exact
//     tail; never fit during decode; truncation invalidates a chunk whose rows
//     are no longer all behind the tail);
//   * a host reference implementation of fused two-tier attention
//     (code-domain coarse pass with one inverse transform per chunk and query,
//     exact precise pass on resident + tail rows, fixed-order LSE merge).
//
// The reference attention is the arithmetic the HIP kernels must reproduce; it
// is used by tools/kvq-stage2-test and by the PC A/B comparison, and it is the
// fallback definition used in docs/research/kvq-stage2-results.md.  It is NOT
// used on the decode hot path.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "ink_kvq_codec.h"

namespace ink2 {
namespace kvq2 {

// ---- geometry --------------------------------------------------------------
constexpr int kChunkRows = 8192;              // reference chunk = last 8,192-row tail
constexpr int kTailRows = 8192;               // last chunk always exact/unfitted
constexpr int kSinkRows = 4;                  // first 4 tokens pinned in every resident set
constexpr int kResidentSlots = 4096;          // exact LRU slots per (visit, kv_head)
constexpr int kCandidateCap = 1024;           // code-domain candidates per (visit, kv_head)
constexpr int kKvHeads = 8;                   // Inkling-2 Mini: kv_dim 1024 / head_dim 128
constexpr int kHeadDim = ::kvq::kHeadDim;
constexpr int kMaxChunks = 256;               // 2,097,152 positions; > max_ctx 256K

// Code bytes per row per (visit, kv_head): K 2 bit/dim (32 B) + V 1 bit/dim (16 B).
constexpr size_t kCodeRowBytes = 48;
constexpr int kResidentRowBytes = 272;        // 2*128 codes + 2 f32 scales + 8 pad
constexpr int kPartialStride = 130;           // o[128] + max + sum
constexpr int kResmapWords = kChunkRows / 32; // 256 u32 = 8,192 bits
// Exact bytes per row per (visit, kv_head): K 128 + V 128 + K scale 4 + V scale 4.
constexpr size_t kExactRowBytes = 2 * kHeadDim + 2 * sizeof(float);
// One f16 table per (visit, kv_head, chunk).
constexpr size_t kTableBytes = ::kvq::kTableBytes;

// Actual residency bytes per token over all global visits (arithmetic, not a
// measurement).  Codes are the design target (~3 KiB/token); tables add ~0.26
// KiB/token; the resmap adds 8 B/token.  The exact tail and the resident exact
// rows are separate fixed buffers, not per-token growth.
inline double code_bytes_per_token(int n_visits) {
    return static_cast<double>(n_visits) * kKvHeads * kCodeRowBytes;
}
inline double table_bytes_per_token(int n_visits) {
    return static_cast<double>(n_visits) * kKvHeads * static_cast<double>(kTableBytes) / kChunkRows;
}
inline double resmap_bytes_per_token(int n_visits) {
    // 8192 bits per (visit, kv_head, chunk) / 8192 rows.
    return static_cast<double>(n_visits) * kKvHeads / 8.0;
}
inline double resident_buffer_bytes(int n_visits) {
    return static_cast<double>(n_visits) * kKvHeads * kResidentSlots * kExactRowBytes;
}

// ---- fit boundary rules ----------------------------------------------------
// A chunk may be fitted only when all of its rows are outside the exact tail:
//   (chunk + 1) * kChunkRows <= rows - kTailRows
inline bool chunk_fit_eligible(int chunk, int rows) {
    return chunk >= 0 && (static_cast<int64_t>(chunk) + 1) * kChunkRows + kTailRows <= rows;
}
inline int fitted_rows_for(int rows) {
    if (rows < kChunkRows + kTailRows) return 0;
    const int complete = (rows - kTailRows) / kChunkRows;
    return complete * kChunkRows;
}
// Truncation (rollback / speculative rejection): a fitted chunk stays valid only
// if all of its rows are still behind the new tail; otherwise it is invalidated
// and must be refitted from the exact rows.
inline bool chunk_valid_after_truncate(int chunk, int new_rows) {
    return chunk_fit_eligible(chunk, new_rows);
}

// ---- deterministic LRU resident set ---------------------------------------
// One set per (visit, kv_head).  Explicit LRU list (head = most recent) so a
// plan costs O(candidates) instead of O(slots * candidates).  Every decision
// depends only on (candidate list, step number) -- never on timing.
class ResidentSet {
public:
    struct Fetch {
        int32_t row = -1;
        int32_t slot = -1;
    };

    void init(int kv_heads, int slots = kResidentSlots, int sinks = kSinkRows) {
        n_kv_ = kv_heads;
        n_slots_ = slots;
        n_sinks_ = sinks;
        sets_.assign(static_cast<size_t>(kv_heads), Set{});
        for (auto& s : sets_) {
            s.row.assign(static_cast<size_t>(n_slots_), -1);
            s.stamp.assign(static_cast<size_t>(n_slots_), 0);
            s.prev.assign(static_cast<size_t>(n_slots_), -1);
            s.next.assign(static_cast<size_t>(n_slots_), -1);
            s.index.clear();
            s.head = -1;
            s.tail = -1;
            s.used = 0;
            s.sinks_pinned = false;
            s.free_hint = 0;
        }
        step_ = 0;
    }

    void reset() {
        for (auto& s : sets_) {
            std::fill(s.row.begin(), s.row.end(), -1);
            std::fill(s.stamp.begin(), s.stamp.end(), 0);
            std::fill(s.prev.begin(), s.prev.end(), -1);
            std::fill(s.next.begin(), s.next.end(), -1);
            s.index.clear();
            s.head = -1;
            s.tail = -1;
            s.used = 0;
            s.sinks_pinned = false;
            s.free_hint = 0;
        }
        step_ = 0;
    }

    int kv_heads() const { return n_kv_; }
    int slots() const { return n_slots_; }

    bool resident(int kh, int32_t row) const {
        return slot_of(kh, row) >= 0;
    }
    int slot_of(int kh, int32_t row) const {
        if (kh < 0 || kh >= n_kv_) return -1;
        const auto& s = sets_[static_cast<size_t>(kh)];
        const auto it = s.index.find(row);
        return it == s.index.end() ? -1 : it->second;
    }
    int32_t row_at(int kh, int slot) const {
        if (kh < 0 || kh >= n_kv_ || slot < 0 || slot >= n_slots_) return -1;
        return sets_[static_cast<size_t>(kh)].row[static_cast<size_t>(slot)];
    }
    int resident_count(int kh) const {
        if (kh < 0 || kh >= n_kv_) return 0;
        return sets_[static_cast<size_t>(kh)].used;
    }

    // Plan one step.  `cand_rows` must be ordered by descending code-domain
    // score, ties by ascending row (the device candidate kernel emits that
    // order); the sinks are admitted before the candidates.  Rows already
    // resident are touched (moved to MRU); missing rows are admitted, evicting
    // the LRU non-sink slot.  The returned fetch list names the newly admitted
    // rows and their slots, in admission order.  `resident_rows_out` (optional)
    // receives every resident row in slot order (the resmap source).
    void plan(int kh, const int32_t* cand_rows, int n_cand, std::vector<Fetch>& fetch,
              std::vector<int32_t>* resident_rows_out = nullptr) {
        fetch.clear();
        if (kh < 0 || kh >= n_kv_) return;
        Set& s = sets_[static_cast<size_t>(kh)];
        ++step_;
        // Sinks are pinned before any candidate: rows 0..n_sinks-1.
        if (!s.sinks_pinned) {
            s.sinks_pinned = true;
            for (int32_t r = 0; r < n_sinks_ && r < n_slots_; ++r) admit(s, r, fetch);
        }
        for (int i = 0; i < n_cand; ++i) {
            const int32_t r = cand_rows[i];
            if (r < 0) continue;
            const int slot = slot_of(kh, r);
            if (slot >= 0) {
                touch(s, slot);
            } else {
                admit(s, r, fetch);
            }
        }
        if (resident_rows_out) {
            resident_rows_out->assign(static_cast<size_t>(s.used), -1);
            int n = 0;
            for (int slot = 0; slot < n_slots_ && n < s.used; ++slot) {
                if (s.row[static_cast<size_t>(slot)] >= 0) {
                    (*resident_rows_out)[static_cast<size_t>(n++)] = s.row[static_cast<size_t>(slot)];
                }
            }
            // Slot order is ascending slot index; duplicates impossible.
            resident_rows_out->resize(static_cast<size_t>(n));
        }
    }

    // Mirror of the device residency for a JSON/log dump / tests.
    struct SlotView {
        int32_t row;
        uint32_t last_use;
    };
    std::vector<SlotView> snapshot(int kh) const {
        std::vector<SlotView> out;
        if (kh < 0 || kh >= n_kv_) return out;
        const Set& s = sets_[static_cast<size_t>(kh)];
        out.reserve(static_cast<size_t>(s.used));
        for (int slot = 0; slot < n_slots_; ++slot) {
            if (s.row[static_cast<size_t>(slot)] >= 0) {
                out.push_back(SlotView{s.row[static_cast<size_t>(slot)], s.stamp[static_cast<size_t>(slot)]});
            }
        }
        return out;
    }

private:
    struct Set {
        std::vector<int32_t> row;
        std::vector<uint32_t> stamp;
        std::vector<int32_t> prev, next;
        std::unordered_map<int32_t, int32_t> index;
        int32_t head = -1, tail = -1;
        int used = 0;
        bool sinks_pinned = false;
        int free_hint = 0;  // first possibly-free slot; monotone while filling
    };

    int find_slot(Set& s, int32_t row) const {
        const auto it = s.index.find(row);
        return it == s.index.end() ? -1 : it->second;
    }

    void list_remove(Set& s, int slot) {
        const int32_t p = s.prev[static_cast<size_t>(slot)];
        const int32_t n = s.next[static_cast<size_t>(slot)];
        if (p >= 0) s.next[static_cast<size_t>(p)] = n; else s.head = n;
        if (n >= 0) s.prev[static_cast<size_t>(n)] = p; else s.tail = p;
        s.prev[static_cast<size_t>(slot)] = -1;
        s.next[static_cast<size_t>(slot)] = -1;
    }

    void list_push_front(Set& s, int slot) {
        s.prev[static_cast<size_t>(slot)] = -1;
        s.next[static_cast<size_t>(slot)] = s.head;
        if (s.head >= 0) s.prev[static_cast<size_t>(s.head)] = slot;
        s.head = slot;
        if (s.tail < 0) s.tail = slot;
    }

    void touch(Set& s, int slot) {
        if (slot < 0) return;
        if (s.head == slot) {
            s.stamp[static_cast<size_t>(slot)] = step_;
            return;
        }
        list_remove(s, slot);
        list_push_front(s, slot);
        s.stamp[static_cast<size_t>(slot)] = step_;
    }

    int victim(const Set& s) const {
        // LRU tail, skipping pinned sinks.  The list is ordered by use, so the
        // first non-sink from the tail is the least recently used evictable
        // slot; scanning is bounded by the number of pinned sinks.
        for (int slot = s.tail; slot >= 0; slot = s.prev[static_cast<size_t>(slot)]) {
            if (s.row[static_cast<size_t>(slot)] >= n_sinks_) return slot;
        }
        return -1;
    }

    void admit(Set& s, int32_t row, std::vector<Fetch>& fetch) {
        int slot = -1;
        if (s.used < n_slots_) {
            // First free slot in ascending order: deterministic.  `free_hint`
            // is monotone while the set fills, so admission stays O(1) amortised.
            int i = s.free_hint;
            while (i < n_slots_ && s.row[static_cast<size_t>(i)] >= 0) ++i;
            s.free_hint = i;
            if (i >= n_slots_) return;
            slot = i;
            ++s.used;
        } else {
            slot = victim(s);
            if (slot < 0) return;  // every slot is a pinned sink (impossible here)
            s.index.erase(s.row[static_cast<size_t>(slot)]);
            list_remove(s, slot);
        }
        s.row[static_cast<size_t>(slot)] = row;
        s.stamp[static_cast<size_t>(slot)] = step_;
        s.index[row] = slot;
        list_push_front(s, slot);
        fetch.push_back(Fetch{row, slot});
    }

    int n_kv_ = 0;
    int n_slots_ = kResidentSlots;
    int n_sinks_ = kSinkRows;
    uint32_t step_ = 0;
    std::vector<Set> sets_;
};

// ---- host reference of fused two-tier attention ---------------------------
// One fitted chunk of one kv head: the f16 tables + the bit-packed codes.
struct ChunkCodec {
    ::kvq::DeviceTable k;
    ::kvq::DeviceTable v;
    size_t k_row_bytes = 0;
    size_t v_row_bytes = 0;
    std::vector<uint8_t> k_packed;  // [n_rows][k_row_bytes]
    std::vector<uint8_t> v_packed;  // [n_rows][v_row_bytes]
    int n_rows = 0;
    int chunk_index = -1;
};

// Exact rows for the precise pass: dequantised fp32 (the engine feeds the same
// values the fp8 decode path uses: e4m3 code * exact fp32 row scale).
struct ExactRows {
    int n_rows = 0;
    int n_kv = kKvHeads;
    // [row][head][128] and the per-row per-head scales are already folded in.
    std::vector<float> k;  // [n_rows * n_kv * 128]
    std::vector<float> v;  // [n_rows * n_kv * 128]
};

struct RefResult {
    std::vector<float> out;  // [n_q_heads][128], after the sigmoid gate
    // Diagnostics for tests: every (row, kv_head) pair the coarse / precise
    // pass touched, keyed row * n_kv + kv_head, in visit order.  A row may be
    // logged once per kv head because residency is per (visit, kv_head); the
    // disjointness property is that each (row, head) key appears exactly once.
    std::vector<int64_t> coarse_rows;
    std::vector<int64_t> precise_rows;
};

// Two-tier attention for one global visit, B = 1 query position `cur_pos`.
//  * coarse: fitted chunks, code domain, resident rows masked out (resmap),
//    one inverse transform per (chunk, query), fixed chunk order;
//  * precise: resident rows (slot order) + tail rows [tail_start, cur_pos],
//    exact values, fixed order;
//  * merge: fixed order coarse chunks ascending, then precise; LSE weights;
//  * sinks: per-query sink logit initial state (exactly once, in the precise
//    partial, wave 0);
//  * rel bias: rel_bias[q][dist] added when dist < max_rel.
// `codes_int8` are unpacked per-row codes: caller passes a lambda-free explicit
// buffer through ChunkCodec packing helpers below.
inline void unpack_chunk_rows(const ChunkCodec& c, std::vector<int8_t>& k_out, std::vector<int8_t>& v_out) {
    k_out.assign(static_cast<size_t>(c.n_rows) * kHeadDim, 0);
    v_out.assign(static_cast<size_t>(c.n_rows) * kHeadDim, 0);
    // Codes are packed independently per row; the codec's pack format is
    // per-row, so unpack row by row.
    ::kvq::Table tk;
    tk.n = kHeadDim;
    tk.bits.resize(kHeadDim);
    tk.step.assign(kHeadDim, 0.0f);
    ::kvq::Table tv = tk;
    // Recover the bit widths from the device tables.
    std::memcpy(tk.bits.data(), c.k.bits.data(), kHeadDim);
    std::memcpy(tv.bits.data(), c.v.bits.data(), kHeadDim);
    // unpack_codes works per row with the same bits: loop rows.
    for (int r = 0; r < c.n_rows; ++r) {
        ::kvq::unpack_codes(tk, c.k_packed.data() + static_cast<size_t>(r) * c.k_row_bytes, 1,
                          k_out.data() + static_cast<size_t>(r) * kHeadDim);
        ::kvq::unpack_codes(tv, c.v_packed.data() + static_cast<size_t>(r) * c.v_row_bytes, 1,
                          v_out.data() + static_cast<size_t>(r) * kHeadDim);
    }
}

inline void two_tier_ref_attention(int n_q_heads, int n_kv_heads, int cur_pos,
                                   const std::vector<const float*>& q, const float* rel_bias, int max_rel,
                                   const float* sink_logit, const std::vector<ChunkCodec>& codecs,
                                   int n_fitted_chunks, const ExactRows& exact,
                                   const ResidentSet& res, int tail_start, float qscale,
                                   RefResult& out) {
    const int nq = n_q_heads;
    const int rep = std::max(1, nq / std::max(1, n_kv_heads));
    out.out.assign(static_cast<size_t>(nq) * kHeadDim, 0.0f);
    out.coarse_rows.clear();
    out.precise_rows.clear();

    // Per query head state: online max, sum, and the output accumulator.
    std::vector<float> gmax(static_cast<size_t>(nq), -1e30f), gsum(static_cast<size_t>(nq), 0.0f);
    std::vector<double> gout(static_cast<size_t>(nq) * kHeadDim, 0.0);
    for (int h = 0; h < nq; ++h) {
        if (sink_logit) {
            gmax[static_cast<size_t>(h)] = sink_logit[h];
            gsum[static_cast<size_t>(h)] = 1.0f;
        }
    }

    // ---- coarse pass: chunk order ascending, resident rows masked out ----
    std::vector<int8_t> ck, cv;
    std::vector<float> qt(static_cast<size_t>(nq) * kHeadDim);
    std::vector<float> qoff(static_cast<size_t>(nq)), qmu(static_cast<size_t>(nq));
    std::vector<double> acc(static_cast<size_t>(kHeadDim));
    std::vector<float> chunk_out(static_cast<size_t>(kHeadDim));

    for (int ch = 0; ch < n_fitted_chunks; ++ch) {
        const int row0 = ch * kChunkRows;
        // Per-query local state for this chunk.
        std::vector<float> lmax(static_cast<size_t>(nq), -1e30f), lsum(static_cast<size_t>(nq), 0.0f);
        std::vector<std::vector<double>> lacc(static_cast<size_t>(nq), std::vector<double>(kHeadDim, 0.0));
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            const ChunkCodec& cc = codecs[static_cast<size_t>(ch) * n_kv_heads + kh];
            if (cc.n_rows <= 0) continue;
            unpack_chunk_rows(cc, ck, cv);
            for (int g = 0; g < rep; ++g) {
                const int h = kh * rep + g;
                if (h >= nq) break;
                ::kvq::code_query_f16(cc.k, q[static_cast<size_t>(h)], qt.data() + static_cast<size_t>(h) * kHeadDim,
                                    qoff[static_cast<size_t>(h)], qmu[static_cast<size_t>(h)]);
            }
            for (int r = 0; r < cc.n_rows; ++r) {
                const int32_t row = row0 + r;
                if (res.resident(kh, row)) continue;  // resmap disjointness
                if (row > cur_pos) break;
                out.coarse_rows.push_back(static_cast<int64_t>(row) * n_kv_heads + kh);
                for (int g = 0; g < rep; ++g) {
                    const int h = kh * rep + g;
                    if (h >= nq) break;
                    const int8_t* code = ck.data() + static_cast<size_t>(r) * kHeadDim;
                    const float* qth = qt.data() + static_cast<size_t>(h) * kHeadDim;
                    double s = 0.0;
                    for (int c = 0; c < kHeadDim; ++c) s += static_cast<double>(code[c]) * qth[c];
                    float sc = static_cast<float>(s) + qoff[static_cast<size_t>(h)] + qmu[static_cast<size_t>(h)];
                    sc *= qscale;
                    const int dist = cur_pos - row;
                    if (rel_bias && dist < max_rel) sc += rel_bias[static_cast<size_t>(h) * max_rel + dist];
                    const float nm = std::max(lmax[static_cast<size_t>(h)], sc);
                    const float alpha = std::exp(lmax[static_cast<size_t>(h)] - nm);
                    const float beta = std::exp(sc - nm);
                    lmax[static_cast<size_t>(h)] = nm;
                    lsum[static_cast<size_t>(h)] = lsum[static_cast<size_t>(h)] * alpha + beta;
                    const int8_t* vcode = cv.data() + static_cast<size_t>(r) * kHeadDim;
                    const auto& st = cc.v;
                    std::vector<double>& a = lacc[static_cast<size_t>(h)];
                    // The f16 table folds step[c] into mt, so the accumulator is
                    // in code units: acc[c] += p * (code + 0.5).
                    for (int c = 0; c < kHeadDim; ++c) {
                        if (st.bits[static_cast<size_t>(c)] == 0) continue;
                        a[static_cast<size_t>(c)] = a[static_cast<size_t>(c)] * alpha +
                                                    static_cast<double>(beta) * (vcode[c] + 0.5f);
                    }
                }
            }
            // Fold this chunk's code accumulator to output space ONCE.
            for (int g = 0; g < rep; ++g) {
                const int h = kh * rep + g;
                if (h >= nq) break;
                if (lsum[static_cast<size_t>(h)] <= 0.0f) continue;
                decode_from_code_acc_f16(cc.v, lacc[static_cast<size_t>(h)].data(),
                                          static_cast<double>(lsum[static_cast<size_t>(h)]),
                                          chunk_out.data());
                // Merge this (chunk, kv head) contribution into the global state.
                const float nm = std::max(gmax[static_cast<size_t>(h)], lmax[static_cast<size_t>(h)]);
                const float w_old = (gsum[static_cast<size_t>(h)] > 0.0f) ? std::exp(gmax[static_cast<size_t>(h)] - nm) : 0.0f;
                const float w_new = std::exp(lmax[static_cast<size_t>(h)] - nm);
                for (int d = 0; d < kHeadDim; ++d) {
                    gout[static_cast<size_t>(h) * kHeadDim + d] = gout[static_cast<size_t>(h) * kHeadDim + d] * w_old +
                                                                  static_cast<double>(chunk_out[static_cast<size_t>(d)]) * w_new;
                }
                gsum[static_cast<size_t>(h)] = gsum[static_cast<size_t>(h)] * w_old + lsum[static_cast<size_t>(h)] * w_new;
                gmax[static_cast<size_t>(h)] = nm;
            }
        }
    }

    // ---- precise pass: resident rows in slot order, then the exact tail ----
    std::vector<uint8_t> precise_seen(static_cast<size_t>(cur_pos + 1) * n_kv_heads, 0);
    std::vector<float> pmax(static_cast<size_t>(nq), -1e30f), psum(static_cast<size_t>(nq), 0.0f);
    std::vector<std::vector<double>> pacc(static_cast<size_t>(nq), std::vector<double>(kHeadDim, 0.0));
    for (int h = 0; h < nq; ++h) {
        if (sink_logit) {
            pmax[static_cast<size_t>(h)] = sink_logit[h];
            psum[static_cast<size_t>(h)] = 1.0f;
        }
    }
    for (int kh = 0; kh < n_kv_heads; ++kh) {
        for (int slot = 0; slot < res.slots(); ++slot) {
            const int32_t row = res.row_at(kh, slot);
            if (row < 0 || row > cur_pos) continue;
            if (!precise_seen[static_cast<size_t>(row) * n_kv_heads + kh]) {
                precise_seen[static_cast<size_t>(row) * n_kv_heads + kh] = 1;
                out.precise_rows.push_back(static_cast<int64_t>(row) * n_kv_heads + kh);
            }
            const float* krow = exact.k.data() + (static_cast<size_t>(row) * n_kv_heads + kh) * kHeadDim;
            const float* vrow = exact.v.data() + (static_cast<size_t>(row) * n_kv_heads + kh) * kHeadDim;
            for (int g = 0; g < rep; ++g) {
                const int h = kh * rep + g;
                if (h >= nq) break;
                const float* qh = q[static_cast<size_t>(h)];
                float s = 0.0f;
                for (int c = 0; c < kHeadDim; ++c) s += qh[c] * krow[c];
                float sc = s * qscale;
                const int dist = cur_pos - row;
                if (rel_bias && dist < max_rel) sc += rel_bias[static_cast<size_t>(h) * max_rel + dist];
                const float nm = std::max(pmax[static_cast<size_t>(h)], sc);
                const float alpha = std::exp(pmax[static_cast<size_t>(h)] - nm);
                const float beta = std::exp(sc - nm);
                pmax[static_cast<size_t>(h)] = nm;
                psum[static_cast<size_t>(h)] = psum[static_cast<size_t>(h)] * alpha + beta;
                std::vector<double>& a = pacc[static_cast<size_t>(h)];
                for (int c = 0; c < kHeadDim; ++c) {
                    a[static_cast<size_t>(c)] = a[static_cast<size_t>(c)] * alpha + static_cast<double>(beta) * vrow[c];
                }
            }
        }
    }
    for (int32_t row = tail_start; row <= cur_pos; ++row) {
        if (row < 0) continue;
        for (int kh = 0; kh < n_kv_heads; ++kh) {
            // A resident row is disjoint from the tail by construction
            // (tail rows are unfitted), but guard anyway.
            if (res.resident(kh, row)) continue;
            if (!precise_seen[static_cast<size_t>(row) * n_kv_heads + kh]) {
                precise_seen[static_cast<size_t>(row) * n_kv_heads + kh] = 1;
                out.precise_rows.push_back(static_cast<int64_t>(row) * n_kv_heads + kh);
            }
            const float* krow = exact.k.data() + (static_cast<size_t>(row) * n_kv_heads + kh) * kHeadDim;
            const float* vrow = exact.v.data() + (static_cast<size_t>(row) * n_kv_heads + kh) * kHeadDim;
            for (int g = 0; g < rep; ++g) {
                const int h = kh * rep + g;
                if (h >= nq) break;
                const float* qh = q[static_cast<size_t>(h)];
                float s = 0.0f;
                for (int c = 0; c < kHeadDim; ++c) s += qh[c] * krow[c];
                float sc = s * qscale;
                const int dist = cur_pos - row;
                if (rel_bias && dist < max_rel) sc += rel_bias[static_cast<size_t>(h) * max_rel + dist];
                const float nm = std::max(pmax[static_cast<size_t>(h)], sc);
                const float alpha = std::exp(pmax[static_cast<size_t>(h)] - nm);
                const float beta = std::exp(sc - nm);
                pmax[static_cast<size_t>(h)] = nm;
                psum[static_cast<size_t>(h)] = psum[static_cast<size_t>(h)] * alpha + beta;
                std::vector<double>& a = pacc[static_cast<size_t>(h)];
                for (int c = 0; c < kHeadDim; ++c) {
                    a[static_cast<size_t>(c)] = a[static_cast<size_t>(c)] * alpha + static_cast<double>(beta) * vrow[c];
                }
            }
        }
    }
    // Merge the precise partial into the global state (fixed: after the coarse
    // chunks, always the same order).
    for (int h = 0; h < nq; ++h) {
        if (psum[static_cast<size_t>(h)] <= 0.0f) continue;
        const float nm = std::max(gmax[static_cast<size_t>(h)], pmax[static_cast<size_t>(h)]);
        const float w_old = (gsum[static_cast<size_t>(h)] > 0.0f) ? std::exp(gmax[static_cast<size_t>(h)] - nm) : 0.0f;
        const float w_new = std::exp(pmax[static_cast<size_t>(h)] - nm);
        for (int d = 0; d < kHeadDim; ++d) {
            gout[static_cast<size_t>(h) * kHeadDim + d] =
                gout[static_cast<size_t>(h) * kHeadDim + d] * w_old +
                pacc[static_cast<size_t>(h)][static_cast<size_t>(d)] * w_new;
        }
        gsum[static_cast<size_t>(h)] = gsum[static_cast<size_t>(h)] * w_old + psum[static_cast<size_t>(h)] * w_new;
        gmax[static_cast<size_t>(h)] = nm;
    }
    for (int h = 0; h < nq; ++h) {
        const double inv = 1.0 / std::max<double>(gsum[static_cast<size_t>(h)], 1e-30);
        for (int d = 0; d < kHeadDim; ++d) {
            out.out[static_cast<size_t>(h) * kHeadDim + d] =
                static_cast<float>(gout[static_cast<size_t>(h) * kHeadDim + d] * inv);
        }
    }
}

}  // namespace kvq2
}  // namespace ink2
