// tools/kvq-store-test/test_store.cpp - host-side unit test for
// engine/src/inkling2/ink_kvq_store.h (Stage 1 kvq host store bookkeeping).
//
// Standalone, system C++ compiler only.  It does not include, build or run the
// engine, and it touches no GPU.  MIT License - Copyright (c) 2026 Strata
// contributors.
#include "ink_kvq_store.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace ink2::kvq;

static int g_fail = 0;
#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_fail;                                                        \
        }                                                                    \
    } while (0)

struct AllocCtx {
    int allocs = 0;
    int frees = 0;
    int fail_after = -1;  // -1 = never fail
    size_t last_bytes = 0;
};

static void* test_alloc(size_t bytes, void* ctx) {
    AllocCtx* a = static_cast<AllocCtx*>(ctx);
    if (a->fail_after >= 0 && a->allocs >= a->fail_after) return nullptr;
    void* p = nullptr;
    if (posix_memalign(&p, 64, bytes) != 0) return nullptr;
    a->last_bytes = bytes;
    ++a->allocs;
    return p;
}

static void test_free(void* p, void* ctx) {
    AllocCtx* a = static_cast<AllocCtx*>(ctx);
    ++a->frees;
    std::free(p);
}

static void test_gate_parsing() {
    unsetenv("STRATA_INK_KVQ");
    unsetenv("STRATA_INK_KVQ_STAGE");
    CHECK(!env_enabled("STRATA_INK_KVQ"));
    CHECK(!stage1_gate());

    setenv("STRATA_INK_KVQ", "1", 1);
    CHECK(env_enabled("STRATA_INK_KVQ"));
    CHECK(!stage1_gate());  // no stage
    setenv("STRATA_INK_KVQ_STAGE", "1", 1);
    CHECK(stage1_gate());
    setenv("STRATA_INK_KVQ_STAGE", "2", 1);
    CHECK(stage1_gate());
    setenv("STRATA_INK_KVQ_STAGE", "0", 1);
    CHECK(!stage1_gate());
    setenv("STRATA_INK_KVQ_STAGE", "1x", 1);
    CHECK(!stage1_gate());
    setenv("STRATA_INK_KVQ", "0", 1);
    setenv("STRATA_INK_KVQ_STAGE", "1", 1);
    CHECK(!stage1_gate());
    unsetenv("STRATA_INK_KVQ");
    unsetenv("STRATA_INK_KVQ_STAGE");
}

static void test_layout_and_mapping() {
    AllocCtx a;
    HostStore s;
    std::string err;
    CHECK(s.init(8, 262144, kChunkRows, test_alloc, test_free, &a, err));
    CHECK(err.empty());
    CHECK(s.chunk_count() == 0);
    CHECK(s.pinned_bytes() == 0);

    // 8 visits x 2,056 B/row = the incumbent 16,448 B/token.
    CHECK(kRowBytes == 2056);
    CHECK(8 * kRowBytes == 16448);
    CHECK(HostStore::chunk_block_bytes(kChunkRows) >=
          static_cast<size_t>(kChunkRows) * kRowBytes);

    // Reserve 0 rows: no allocation.
    CHECK(s.reserve_rows(0, 0, err));
    CHECK(s.chunk_count() == 0);
    CHECK(s.has_rows(0, 0));

    // One row -> one full chunk (allocation at full chunk granularity).
    CHECK(s.reserve_rows(0, 1, err));
    CHECK(s.chunk_count() == 1);
    CHECK(a.allocs == 1);
    CHECK(s.has_rows(0, 1));
    CHECK(!s.has_rows(0, kChunkRows + 1));
    const Chunk* c0 = s.chunk_at(0, 0);
    CHECK(c0 != nullptr);
    CHECK(c0->k != nullptr && c0->v != nullptr && c0->k_scale != nullptr && c0->v_scale != nullptr);
    CHECK(c0->rows == kChunkRows);
    CHECK((reinterpret_cast<uintptr_t>(c0->base) & 63u) == 0);
    CHECK((reinterpret_cast<uintptr_t>(c0->v) & 63u) == 0);
    CHECK(c0->v == c0->k + kChunkRows * kKvDim);
    CHECK(c0->k_scale == reinterpret_cast<const float*>(c0->v + kChunkRows * kKvDim));

    // Idempotent reserve.
    CHECK(s.reserve_rows(0, 4096, err));
    CHECK(s.chunk_count() == 1);
    CHECK(a.allocs == 1);

    // Grow past the first chunk boundary.
    CHECK(s.reserve_rows(0, kChunkRows + 5, err));
    CHECK(s.chunk_count() == 2);
    CHECK(s.chunk_at(0, kChunkRows) != s.chunk_at(0, kChunkRows - 1));
    CHECK(s.to_chunk_idx(kChunkRows) == 1);
    CHECK(s.to_row_in_chunk(kChunkRows + 5) == 5);

    // Second visit is independent.
    CHECK(s.reserve_rows(7, 100, err));
    CHECK(s.chunk_count() == 3);
    CHECK(s.chunk_at(7, 0) != nullptr);
    CHECK(s.chunk_at(6, 0) == nullptr);

    // Every global visit at 128K = 2.0 GiB of pinned exact tier.
    for (int v = 0; v < 8; ++v) CHECK(s.reserve_rows(v, 131072, err));
    CHECK(s.chunk_count() == 8 * 16);
    CHECK(s.pinned_bytes() == 8ull * 16ull * HostStore::chunk_block_bytes(kChunkRows));

    s.release();
    CHECK(a.frees == a.allocs);
    CHECK(s.chunk_count() == 0);
}

static void test_row_roundtrip() {
    AllocCtx a;
    HostStore s;
    std::string err;
    CHECK(s.init(1, 4 * 16, 16, test_alloc, test_free, &a, err));
    CHECK(s.reserve_rows(0, 4 * 16, err));  // exactly 4 small chunks
    CHECK(s.chunk_count() == 4);
    for (int pos = 0; pos < 64; ++pos) {
        Chunk* c = s.chunk_mut(0, pos);
        CHECK(c != nullptr);
        const int r = s.to_row_in_chunk(pos);
        for (int i = 0; i < kKvDim; ++i) {
            c->k[static_cast<size_t>(r) * kKvDim + i] = static_cast<uint8_t>(pos + i);
            c->v[static_cast<size_t>(r) * kKvDim + i] = static_cast<uint8_t>(pos * 3 + i);
        }
        c->k_scale[r] = static_cast<float>(pos) + 0.5f;
        c->v_scale[r] = static_cast<float>(pos) + 0.25f;
    }
    for (int pos = 0; pos < 64; ++pos) {
        const Chunk* c = s.chunk_at(0, pos);
        const int r = s.to_row_in_chunk(pos);
        CHECK(c->k[static_cast<size_t>(r) * kKvDim] == static_cast<uint8_t>(pos));
        CHECK(c->v[static_cast<size_t>(r) * kKvDim] == static_cast<uint8_t>(pos * 3));
        CHECK(c->k_scale[r] == static_cast<float>(pos) + 0.5f);
        CHECK(c->v_scale[r] == static_cast<float>(pos) + 0.25f);
    }
}

static void test_decode_lock_and_failure() {
    AllocCtx a;
    HostStore s;
    std::string err;
    CHECK(s.init(1, 64, 16, test_alloc, test_free, &a, err));
    s.set_alloc_locked(true);
    CHECK(!s.reserve_rows(0, 16, err));
    CHECK(!err.empty());
    CHECK(s.chunk_count() == 0);
    CHECK(!s.failed());  // a refused allocation is not a store failure
    s.set_alloc_locked(false);
    CHECK(s.reserve_rows(0, 16, err));
    CHECK(s.chunk_count() == 1);

    // Allocation failure is sticky and reports false.
    AllocCtx b;
    HostStore t;
    b.fail_after = 0;
    CHECK(t.init(1, 64, 16, test_alloc, test_free, &b, err));
    CHECK(!t.reserve_rows(0, 16, err));
    CHECK(t.failed());
    CHECK(!t.reserve_rows(0, 16, err));
    CHECK(b.allocs == 0);
}

static void test_bounds() {
    AllocCtx a;
    HostStore s;
    std::string err;
    CHECK(s.init(2, 8192, kChunkRows, test_alloc, test_free, &a, err));
    CHECK(!s.reserve_rows(-1, 1, err));
    CHECK(!s.reserve_rows(2, 1, err));
    CHECK(!s.reserve_rows(0, 8193, err));
    CHECK(!s.reserve_rows(0, -1, err));
    CHECK(s.chunk_at(0, 0) == nullptr);
    CHECK(s.chunk_at(-1, 0) == nullptr);
    CHECK(s.has_rows(0, 1) == false);
}

int main() {
    test_gate_parsing();
    test_layout_and_mapping();
    test_row_roundtrip();
    test_decode_lock_and_failure();
    test_bounds();
    if (g_fail != 0) {
        std::fprintf(stderr, "kvq-store-test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("kvq-store-test: all checks passed\n");
    return 0;
}
