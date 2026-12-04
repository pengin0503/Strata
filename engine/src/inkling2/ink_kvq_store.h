// engine/src/inkling2/ink_kvq_store.h - Two-tier KV (kvq) Stage 1 exact-tier host store
// MIT License - Copyright (c) 2026 Strata contributors
//
// A chunked pinned-host store for the 8 global visits' exact KV of Inkling-2
// Mini, plus the Stage 1 env gates.  This header is deliberately free of any
// HIP/CUDA include: the page table / chunk map is plain host C++ and is
// exercised by tools/kvq-store-test with the system compiler.
//
// Gate (both required):
//   STRATA_INK_KVQ=1
//   STRATA_INK_KVQ_STAGE>=1
// Any other value (or either unset) leaves the feature fully inert: the
// backend never constructs a store, never allocates pinned memory, never
// copies and never logs from this file.
//
// ---------------------------------------------------------------------------
// Layout (one chunk = 8,192 positions of one global visit):
//
//   Chunk base (64-byte aligned, one pinned allocation)
//     +0                      K codes   [rows][1024]   8-bit codes
//     +rows*1024              V codes   [rows][1024]   8-bit codes
//     +rows*2048              K scale   [rows]         f32, one per row
//     +rows*2048+rows*4       V scale   [rows]         f32, one per row
//
// Production rows = 8,192 (the reference chunk size).  A position maps to
// (chunk = pos / chunk_rows, row = pos % chunk_rows).  Every chunk is allocated
// at full chunk_rows so a later reserve can grow a prompt without reallocating
// earlier chunks.
//
// Row bytes: 1024 (K code) + 1024 (V code) + 4 (K scale) + 4 (V scale) =
// 2,056 B per visit per token; 8 global visits = 16,448 B/token, the same
// bytes/token as the incumbent FP8 pool.  The programme brief's 2,048 B figure
// counts the two 8-bit code planes only; the exact FP32 scales are kept
// because Stage 1 is bit-lossless by construction (see
// docs/research/kvq-stage1-results.md).
//
// The 8-bit codes are the SAME bytes `k3_kv_paged_store<true>` writes into the
// VRAM pool (`f32_to_fp8_e4m3(src * 448/amax)` + `amax/448` per row).  The
// store is therefore a byte-for-byte host mirror of the incumbent exact
// representation, and Stage 2's codec fit can read the same rows.
// ---------------------------------------------------------------------------

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace ink2 {
namespace kvq {

// Reference chunk size: 8,192 rows.
constexpr int kChunkRows = 8192;
// Inkling-2 Mini geometry: n_kv * head_dim = 8 * 128.
constexpr int kKvDim = 1024;
constexpr size_t kCodeBytesPerPlane = static_cast<size_t>(kKvDim);       // K or V
constexpr size_t kRowBytes = 2u * kCodeBytesPerPlane + 2u * sizeof(float);  // 2,056 B
constexpr size_t kChunkAlign = 64;

// Gate parsing.  Deliberately accepts only an explicit enable: "1", "true",
// "on", "yes" (case-insensitive).  Everything else, including "0", an empty
// string, or an unset variable, is OFF.
inline bool env_enabled(const char* name) noexcept {
    const char* e = std::getenv(name);
    if (!e || !*e) return false;
    char b[8] = {0};
    size_t n = 0;
    for (; e[n] && n + 1 < sizeof(b); ++n) {
        char c = e[n];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        b[n] = c;
    }
    if (e[n] != '\0') return false;
    return std::strcmp(b, "1") == 0 || std::strcmp(b, "true") == 0 ||
           std::strcmp(b, "on") == 0 || std::strcmp(b, "yes") == 0;
}

// Stage sub-gate: enabled iff STRATA_INK_KVQ is on and STRATA_INK_KVQ_STAGE >= 1.
inline bool stage1_gate() noexcept {
    if (!env_enabled("STRATA_INK_KVQ")) return false;
    const char* s = std::getenv("STRATA_INK_KVQ_STAGE");
    if (!s || !*s) return false;
    char* end = nullptr;
    const long stage = std::strtol(s, &end, 10);
    if (end == s || (end && *end != '\0')) return false;
    return stage >= 1;
}

// Stage 2 sub-gate: enabled iff STRATA_INK_KVQ is on and STRATA_INK_KVQ_STAGE >= 2.
inline bool stage2_gate() noexcept {
    if (!env_enabled("STRATA_INK_KVQ")) return false;
    const char* s = std::getenv("STRATA_INK_KVQ_STAGE");
    if (!s || !*s) return false;
    char* end = nullptr;
    const long stage = std::strtol(s, &end, 10);
    if (end == s || (end && *end != '\0')) return false;
    return stage >= 2;
}

inline size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

// One chunk of one global visit.  `base` is the pinned allocation; the plane
// pointers point inside it.  Allocation/free are injected so the exact same
// bookkeeping runs in the backend (hipHostMalloc) and in the unit test
// (aligned_alloc).
struct Chunk {
    uint8_t* base = nullptr;
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    float* k_scale = nullptr;
    float* v_scale = nullptr;
    int rows = 0;
};

// Chunked pinned store for every global visit.  All methods are host-only.
//
// Allocation discipline: `reserve_rows` is the only allocating call.  It
// refuses while `alloc_locked_` is set (the backend locks it around decode),
// so the hard rule "never allocate pinned host memory on the decode thread"
// is enforced by construction, not by convention.
class HostStore {
public:
    using AllocFn = void* (*)(size_t bytes, void* ctx);
    using FreeFn = void (*)(void* ptr, void* ctx);

    HostStore() = default;
    HostStore(const HostStore&) = delete;
    HostStore& operator=(const HostStore&) = delete;
    ~HostStore() { release(); }

    // n_visits is the 8 global visits; max_rows is the context ceiling.
    // Does not allocate any chunk (chunks are reserved at request/prefill
    // time, never on the decode thread).
    bool init(int n_visits, int max_rows, int chunk_rows, AllocFn alloc, FreeFn free, void* ctx,
              std::string& err) {
        release();
        if (!alloc || !free) {
            err = "kvq store: no allocator";
            return false;
        }
        if (n_visits <= 0 || max_rows <= 0 || chunk_rows <= 0) {
            err = "kvq store: bad geometry";
            return false;
        }
        n_visits_ = n_visits;
        max_rows_ = max_rows;
        chunk_rows_ = chunk_rows;
        alloc_ = alloc;
        free_ = free;
        ctx_ = ctx;
        chunks_.assign(static_cast<size_t>(n_visits_), {});
        reserved_rows_.assign(static_cast<size_t>(n_visits_), 0);
        failed_ = false;
        alloc_locked_ = false;
        return true;
    }

    // Reserve `rows` positions of one global visit.  On the first call for a
    // visit this allocates every needed 8,192-row chunk (one pinned block per
    // chunk); calls are idempotent and can grow a prompt.  Refuses when locked.
    bool reserve_rows(int visit, int rows, std::string& err) {
        if (failed_) {
            err = "kvq store: failed";
            return false;
        }
        if (visit < 0 || visit >= n_visits_ || rows < 0 || rows > max_rows_) {
            err = "kvq store: reserve out of range";
            return false;
        }
        if (rows <= reserved_rows_[visit]) return true;
        if (alloc_locked_) {
            err = "kvq store: pinned allocation refused on the decode thread";
            return false;
        }
        const int need = (rows + chunk_rows_ - 1) / chunk_rows_;
        auto& vec = chunks_[visit];
        for (int idx = static_cast<int>(vec.size()); idx < need; ++idx) {
            Chunk c;
            if (!alloc_chunk(&c, idx, err)) {
                failed_ = true;
                return false;
            }
            vec.push_back(c);
        }
        reserved_rows_[visit] = rows;
        return true;
    }

    // True when every position < rows has a chunk allocated (reservation, not
    // a guarantee that the backend already copied the bytes).
    bool has_rows(int visit, int rows) const noexcept {
        if (visit < 0 || visit >= n_visits_ || rows < 0) return false;
        if (rows == 0) return true;
        if (rows > reserved_rows_[visit]) return false;
        return static_cast<int>(chunks_[visit].size()) >= (rows + chunk_rows_ - 1) / chunk_rows_;
    }

    // Chunk containing `pos`, or nullptr when not reserved.
    const Chunk* chunk_at(int visit, int pos) const noexcept {
        if (visit < 0 || visit >= n_visits_ || pos < 0) return nullptr;
        const int idx = pos / chunk_rows_;
        if (idx < 0 || idx >= static_cast<int>(chunks_[visit].size())) return nullptr;
        return &chunks_[visit][static_cast<size_t>(idx)];
    }

    Chunk* chunk_mut(int visit, int pos) noexcept {
        return const_cast<Chunk*>(chunk_at(visit, pos));
    }

    int to_chunk_idx(int pos) const noexcept { return pos / chunk_rows_; }
    int to_row_in_chunk(int pos) const noexcept { return pos % chunk_rows_; }
    int chunk_rows() const noexcept { return chunk_rows_; }
    int n_visits() const noexcept { return n_visits_; }
    int max_rows() const noexcept { return max_rows_; }
    bool failed() const noexcept { return failed_; }
    bool alloc_locked() const noexcept { return alloc_locked_; }
    void set_alloc_locked(bool locked) noexcept { alloc_locked_ = locked; }

    int chunk_count() const noexcept {
        int n = 0;
        for (const auto& v : chunks_) n += static_cast<int>(v.size());
        return n;
    }
    size_t pinned_bytes() const noexcept {
        return static_cast<size_t>(chunk_count()) * chunk_block_bytes(chunk_rows_);
    }

    void release() {
        for (auto& v : chunks_) {
            for (auto& c : v) free_chunk(&c);
            v.clear();
        }
        chunks_.clear();
        reserved_rows_.clear();
        n_visits_ = 0;
        max_rows_ = 0;
        chunk_rows_ = 0;
        alloc_ = nullptr;
        free_ = nullptr;
        ctx_ = nullptr;
        failed_ = false;
        alloc_locked_ = false;
    }

    static size_t chunk_block_bytes(int rows) noexcept {
        const size_t codes = static_cast<size_t>(rows) * kCodeBytesPerPlane;
        const size_t scales = static_cast<size_t>(rows) * sizeof(float);
        size_t off = 0;
        off = align_up(off + codes, kChunkAlign);   // K
        off = align_up(off + codes, kChunkAlign);   // V
        off = align_up(off + scales, kChunkAlign);  // K scale
        off = align_up(off + scales, kChunkAlign);  // V scale
        return off;
    }

private:
    bool alloc_chunk(Chunk* out, int idx, std::string& err) {
        const size_t bytes = chunk_block_bytes(chunk_rows_);
        void* p = alloc_(bytes, ctx_);
        if (!p) {
            err = "kvq store: pinned allocation failed (" + std::to_string(bytes) + " B)";
            return false;
        }
        Chunk c;
        c.base = static_cast<uint8_t*>(p);
        c.rows = chunk_rows_;
        const size_t codes = static_cast<size_t>(chunk_rows_) * kCodeBytesPerPlane;
        const size_t scales = static_cast<size_t>(chunk_rows_) * sizeof(float);
        size_t off = 0;
        c.k = c.base + off;
        off = align_up(off + codes, kChunkAlign);
        c.v = c.base + off;
        off = align_up(off + codes, kChunkAlign);
        c.k_scale = reinterpret_cast<float*>(c.base + off);
        off = align_up(off + scales, kChunkAlign);
        c.v_scale = reinterpret_cast<float*>(c.base + off);
        // Zero so a partially written chunk never exposes stale heap bytes.
        std::memset(c.base, 0, bytes);
        *out = c;
        (void)idx;
        return true;
    }

    void free_chunk(Chunk* c) noexcept {
        if (c->base && free_) free_(c->base, ctx_);
        *c = Chunk{};
    }

    int n_visits_ = 0;
    int max_rows_ = 0;
    int chunk_rows_ = 0;
    AllocFn alloc_ = nullptr;
    FreeFn free_ = nullptr;
    void* ctx_ = nullptr;
    std::vector<std::vector<Chunk>> chunks_;
    std::vector<int> reserved_rows_;
    bool failed_ = false;
    bool alloc_locked_ = false;
};

}  // namespace kvq
}  // namespace ink2
