// tools/kvq-stage2-test/test_two_tier.cpp - VM-side host tests for kvq Stage 2
//
// Builds with the system C++ compiler only (no engine/HIP build, no GPU, no
// model pack).  It exercises the code Stage 2 adds on the host side:
//
//   * the shared K2V1 codec (engine/src/inkling2/ink_kvq_codec.h), which the
//     Stage 0 tool now also compiles -- the equivalence check is by shared
//     source, and the Makefile's `tool-equivalence` target re-runs the tool's
//     recorded self-test against this header;
//   * the f16 device table layout (query transform, per-chunk V inverse);
//   * bit-packed code storage (K 32 B/row, V 16 B/row at 2/1 bit per dim);
//   * the deterministic LRU resident-set planner (capacity, sinks, LRU order,
//     fetch list, bitwise determinism);
//   * the fit/tail/truncation boundary rules;
//   * the host reference of fused two-tier attention: row coverage (every row
//     exactly once), coarse/resident disjointness, fixed-order merge and
//     determinism, and a SYNTHETIC quality comparison against exact attention.
//
// Every number printed here is SYNTHETIC and is not gate evidence.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../engine/src/inkling2/ink_kvq_codec.h"
#include "../../engine/src/inkling2/ink_kvq_two_tier.h"

namespace {

int g_fail = 0;
int g_checks = 0;

#define CHECK(cond, what)                                                        \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::printf("FAIL: %s (%s:%d)\n", (what), __FILE__, __LINE__);        \
            ++g_fail;                                                            \
        }                                                                        \
    } while (0)

// Deterministic xorshift64* RNG, independent of the C library.
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }
    double uniform() { return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {  // Box-Muller
        const double u1 = std::max(uniform(), 1e-12);
        const double u2 = uniform();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

constexpr int kHeads = ink2::kvq2::kKvHeads;
constexpr int kDim = ink2::kvq2::kHeadDim;
constexpr int kChunk = ink2::kvq2::kChunkRows;

// ---- 1. the tool and the engine compile the same codec ---------------------
void test_shared_codec_source(const char* repo_root) {
    const std::string path = std::string(repo_root) + "/tools/kvq-codec-eval/src/kvq_codec.h";
    std::FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f != nullptr, "tool codec header exists");
    if (!f) return;
    std::string text;
    char buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
    std::fclose(f);
    CHECK(text.find("engine/src/inkling2/ink_kvq_codec.h") != std::string::npos,
          "Stage 0 tool includes the engine host reference codec");
    CHECK(text.find("namespace kvq {") == std::string::npos,
          "tool header defines no second codec copy");
}

// ---- 2. f16 device table vs the f32 fitting table --------------------------
void test_device_table() {
    const int n = kDim;
    kvq::Table t;
    t.n = n;
    t.inv.assign(static_cast<size_t>(n) * n, 0.0f);
    t.fwd.assign(static_cast<size_t>(n) * n, 0.0f);
    t.mu.assign(static_cast<size_t>(n), 0.0f);
    t.step.assign(static_cast<size_t>(n), 0.0f);
    t.sigma.assign(static_cast<size_t>(n), 1.0f);
    t.bits.assign(static_cast<size_t>(n), 2);
    Rng rng(7);
    for (int i = 0; i < n; ++i) {
        t.mu[static_cast<size_t>(i)] = static_cast<float>(rng.normal());
        t.step[static_cast<size_t>(i)] = 0.05f + 0.01f * static_cast<float>(i % 7);
        for (int j = 0; j < n; ++j) {
            const double v = rng.normal() * 0.02;
            t.inv[static_cast<size_t>(j) * n + i] += static_cast<float>(v);  // invertible-ish, not important
        }
        t.inv[static_cast<size_t>(i) * n + i] += 1.0f;
    }
    kvq::DeviceTable dt;
    CHECK(kvq::make_device_table(t, dt), "device table built");
    CHECK(dt.mt.size() == static_cast<size_t>(n) * n, "device table mt size");
    CHECK(kvq::kTableBytes == 2u * static_cast<size_t>(n) * n * 2 + n * 2 + n * 2 + n + n * 2, "table byte layout");
    std::vector<float> q(static_cast<size_t>(n)), qt32(static_cast<size_t>(n)), qt16(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) q[static_cast<size_t>(i)] = static_cast<float>(rng.normal());
    float off32 = 0.0f, qmu32 = 0.0f, off16 = 0.0f, qmu16 = 0.0f;
    kvq::code_query(t, q.data(), qt32.data(), off32, qmu32);
    kvq::code_query_f16(dt, q.data(), qt16.data(), off16, qmu16);
    double num = 0.0, den = 0.0;
    for (int c = 0; c < n; ++c) {
        const double d = static_cast<double>(qt32[static_cast<size_t>(c)]) - qt16[static_cast<size_t>(c)];
        num += d * d;
        den += static_cast<double>(qt32[static_cast<size_t>(c)]) * qt32[static_cast<size_t>(c)];
    }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    std::printf("SYNTHETIC - f16 query transform vs f32: rel_l2=%.6f\n", rel);
    CHECK(rel < 2e-3, "f16 table query transform within 2e-3 of the f32 fit table");
    CHECK(std::fabs(off32 - off16) < 1e-2f * std::max(1.0f, std::fabs(off32)), "query offset agrees");
    CHECK(std::fabs(qmu32 - qmu16) < 1e-2f * std::max(1.0f, std::fabs(qmu32)), "query . mu agrees");

    // Per-chunk V inverse through the f16 table vs the f32 table.
    // The f16 table folds step into mt and expects a code-unit accumulator;
    // the f32 path keeps step separate (code_accum_v).
    std::vector<double> acc_code(static_cast<size_t>(n)), acc32(static_cast<size_t>(n));
    for (int c = 0; c < n; ++c) {
        acc_code[static_cast<size_t>(c)] = rng.normal();
        acc32[static_cast<size_t>(c)] = acc_code[static_cast<size_t>(c)] * t.step[static_cast<size_t>(c)];
    }
    std::vector<float> x32(static_cast<size_t>(n)), x16(static_cast<size_t>(n));
    kvq::decode_from_code_acc(t, acc32.data(), 0.0, x32.data());
    kvq::decode_from_code_acc_f16(dt, acc_code.data(), 0.0, x16.data());
    double n2 = 0.0, d2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = static_cast<double>(x32[static_cast<size_t>(i)]) - x16[static_cast<size_t>(i)];
        n2 += d * d;
        d2 += static_cast<double>(x32[static_cast<size_t>(i)]) * x32[static_cast<size_t>(i)];
    }
    const double rel2 = d2 > 0 ? std::sqrt(n2 / d2) : 0.0;
    std::printf("SYNTHETIC - f16 chunk V inverse vs f32: rel_l2=%.6f\n", rel2);
    CHECK(rel2 < 2e-3, "f16 table V inverse within 2e-3 of the f32 fit table");
}

// ---- 3. packed code layout -------------------------------------------------
void test_pack_layout() {
    kvq::Table t;
    t.n = kDim;
    t.bits.assign(static_cast<size_t>(kDim), 2);
    CHECK(kvq::packed_row_bytes(t) == 32, "K 2 bit/dim -> 32 B/row");
    kvq::Table tv;
    tv.n = kDim;
    tv.bits.assign(static_cast<size_t>(kDim), 1);
    CHECK(kvq::packed_row_bytes(tv) == 16, "V 1 bit/dim -> 16 B/row");
    // Measure the design code cost per (visit, kv head, row).
    kvq::Table all2;
    all2.n = kDim;
    all2.bits.assign(static_cast<size_t>(kDim), 2);
    const size_t k_row = kvq::packed_row_bytes(all2);
    const size_t v_row = kvq::packed_row_bytes(tv);
    CHECK(k_row == 32 && v_row == 16, "design code bytes K=32 V=16");
    CHECK(k_row + v_row == ink2::kvq2::kCodeRowBytes, "code row bytes constant agrees");
    Rng rng(11);
    std::vector<int8_t> codes(static_cast<size_t>(kDim)), back(static_cast<size_t>(kDim));
    std::vector<uint8_t> packed(32);
    for (int c = 0; c < kDim; ++c) {
        const int b = all2.bits[static_cast<size_t>(c)];
        codes[static_cast<size_t>(c)] = static_cast<int8_t>(b ? (static_cast<int>(rng.next_u64() % 4) - 2) : 0);
    }
    kvq::pack_codes(all2, codes.data(), 1, packed.data());
    kvq::unpack_codes(all2, packed.data(), 1, back.data());
    CHECK(std::memcmp(codes.data(), back.data(), static_cast<size_t>(kDim)) == 0, "bit-pack roundtrip exact");

    // The water-filling allocation is per dimension (not uniform); the device
    // reads a packed row only through bits[]+offsets[].  Validate that contract
    // against the codec's own packer on a mixed-width row.
    kvq::Table mixed;
    mixed.n = kDim;
    mixed.bits.assign(static_cast<size_t>(kDim), 0);
    int total_bits = 0;
    for (int c = 0; c < kDim; ++c) {
        mixed.bits[static_cast<size_t>(c)] = static_cast<uint8_t>(c % 4);  // 0..3 bits
        total_bits += mixed.bits[static_cast<size_t>(c)];
    }
    const size_t mixed_row = kvq::packed_row_bytes(mixed);
    CHECK(mixed_row == static_cast<size_t>((total_bits + 7) / 8), "mixed-width row bytes = ceil(bits/8)");
    std::vector<int8_t> mc(static_cast<size_t>(kDim));
    Rng mrng(77);
    for (int c = 0; c < kDim; ++c) {
        const int b = mixed.bits[static_cast<size_t>(c)];
        const int lim = b ? (1 << (b - 1)) : 0;
        mc[static_cast<size_t>(c)] = static_cast<int8_t>(b ? (static_cast<int>(mrng.next_u64() % (2 * lim)) - lim) : 0);
    }
    std::vector<uint8_t> mp(mixed_row, 0);
    kvq::pack_codes(mixed, mc.data(), 1, mp.data());
    int off = 0;
    bool layout_ok = true;
    for (int c = 0; c < kDim; ++c) {
        const int b = mixed.bits[static_cast<size_t>(c)];
        if (b == 0) continue;
        int v = 0;
        for (int k = 0; k < b; ++k) v |= ((mp[static_cast<size_t>((off + k) >> 3)] >> ((off + k) & 7)) & 1) << k;
        if (v - (1 << (b - 1)) != mc[static_cast<size_t>(c)]) layout_ok = false;
        off += b;
    }
    CHECK(layout_ok, "per-dimension offsets convention matches pack_codes (mixed widths)");
    CHECK(off == total_bits, "offsets cover exactly the row's bits");
}

// ---- 4. deterministic LRU planner -----------------------------------------
void test_resident_plan() {
    ink2::kvq2::ResidentSet res;
    res.init(kHeads, 64, 4);  // small capacity for a fast, inspectable test
    std::vector<int32_t> cand;
    std::vector<ink2::kvq2::ResidentSet::Fetch> fetch;
    // Step 1: rows 100..109 per head (descending score order = ascending row here).
    for (int kh = 0; kh < kHeads; ++kh) {
        cand.clear();
        for (int r = 0; r < 10; ++r) cand.push_back(100 + r);
        res.plan(kh, cand.data(), static_cast<int>(cand.size()), fetch);
        CHECK(fetch.size() == static_cast<size_t>(10 + 4), "first plan admits 4 sinks + 10 candidates");
        CHECK(res.resident(kh, 0) && res.resident(kh, 3), "sinks admitted");
        CHECK(res.resident(kh, 109) && !res.resident(kh, 110), "candidates admitted exactly");
        CHECK(res.resident_count(kh) == 14, "resident count");
    }
    // Fill to capacity (64) then evict: touch rows 100..103 (MRU), then add 5
    // new rows; the LRU rows among 104..109 must go first.
    for (int kh = 0; kh < kHeads; ++kh) {
        cand.clear();
        for (int r = 100; r <= 103; ++r) cand.push_back(r);
        for (int r = 200; r < 255; ++r) cand.push_back(r);  // 55 more: 69 total -> 5 evictions
        res.plan(kh, cand.data(), static_cast<int>(cand.size()), fetch);
        CHECK(res.resident_count(kh) == 64, "capacity reached exactly");
        CHECK(res.resident(kh, 100) && res.resident(kh, 103), "touched rows still resident");
        CHECK(!res.resident(kh, 104) && !res.resident(kh, 108), "the 5 least recently used rows evicted");
        CHECK(res.resident(kh, 109), "the 6th LRU row stays resident (sinks are skipped, never evicted)");
        CHECK(res.resident(kh, 254), "newest candidate resident");
        CHECK(res.resident(kh, 0), "sink never evicted");
    }
    // Determinism: the same plan on two fresh sets gives identical snapshots.
    for (int kh = 0; kh < kHeads; ++kh) {
        cand.clear();
        for (int i = 0; i < 200; ++i) cand.push_back(300 + ((i * 37) % 500));
        ink2::kvq2::ResidentSet a, b;
        a.init(kHeads, 64, 4);
        b.init(kHeads, 64, 4);
        std::vector<ink2::kvq2::ResidentSet::Fetch> fa, fb;
        a.plan(kh, cand.data(), static_cast<int>(cand.size()), fa);
        b.plan(kh, cand.data(), static_cast<int>(cand.size()), fb);
        CHECK(fa.size() == fb.size(), "two planners fetch the same count");
        bool same = fa.size() == fb.size();
        for (size_t i = 0; same && i < fa.size(); ++i) same = fa[i].row == fb[i].row && fa[i].slot == fb[i].slot;
        CHECK(same, "fetch list is bitwise deterministic");
        const auto sa = a.snapshot(kh), sb = b.snapshot(kh);
        CHECK(sa.size() == sb.size(), "snapshot sizes agree");
        bool same_slots = sa.size() == sb.size();
        for (size_t i = 0; same_slots && i < sa.size(); ++i) {
            same_slots = sa[i].row == sb[i].row && sa[i].last_use == sb[i].last_use;
        }
        CHECK(same_slots, "resident set is bitwise deterministic");
    }
    // Candidate order changes the resident set (order is an input, not timing).
    {
        ink2::kvq2::ResidentSet a, b;
        a.init(kHeads, 8, 4);
        b.init(kHeads, 8, 4);
        std::vector<int32_t> ca = {10, 11, 12, 13, 14};
        std::vector<int32_t> cb = {14, 13, 12, 11, 10};
        std::vector<ink2::kvq2::ResidentSet::Fetch> f;
        a.plan(0, ca.data(), 5, f);
        b.plan(0, cb.data(), 5, f);
        // First 4 admissions fill the 4 non-sink slots; the last is the MRU.
        CHECK(a.snapshot(0).size() == 8 && b.snapshot(0).size() == 8, "both plans fill capacity");
        CHECK(a.resident(0, 10) != b.resident(0, 10) || a.resident(0, 14) != b.resident(0, 14),
              "candidate order is honoured (no timing dependence)");
    }
}

// ---- 5. fit / tail / truncation boundaries --------------------------------
void test_boundaries() {
    using namespace ink2::kvq2;
    CHECK(!chunk_fit_eligible(0, 1), "1 row: nothing eligible");
    CHECK(!chunk_fit_eligible(0, kChunkRows), "one chunk is all tail");
    CHECK(chunk_fit_eligible(0, kChunkRows + kTailRows), "two chunks: first chunk eligible");
    CHECK(fitted_rows_for(kChunkRows + kTailRows) == kChunkRows, "fitted rows at 2 chunks");
    CHECK(fitted_rows_for(2 * kChunkRows + kTailRows) == 2 * kChunkRows, "fitted rows at 3 chunks");
    CHECK(fitted_rows_for(3 * kChunkRows) == 2 * kChunkRows, "fitted rows at 3 chunks exactly (last is tail)");
    CHECK(fitted_rows_for(4 * kChunkRows) == 3 * kChunkRows, "fitted rows at 4 chunks");
    CHECK(!chunk_valid_after_truncate(1, kChunkRows), "truncation to one chunk invalidates chunk 1");
    CHECK(chunk_valid_after_truncate(0, kChunkRows + kTailRows), "chunk 0 stays valid while behind the tail");
    CHECK(!chunk_valid_after_truncate(1, kChunkRows + kTailRows), "chunk 1 becomes the tail -> invalidated");
}

// ---- 5b. engine fit path (raw moments -> centering -> fit_cov) vs the tool's
//          fit_rows on the same rows ------------------------------------------
void test_fit_path_equivalence() {
    const int rows = 4096;
    const int n = kDim;
    Rng rng(20261204);
    std::vector<float> x(static_cast<size_t>(rows) * n);
    // Correlated, non-zero-mean data (the centering step must matter).
    std::vector<float> basis(static_cast<size_t>(n) * 4);
    for (auto& b : basis) b = static_cast<float>(rng.normal());
    for (int r = 0; r < rows; ++r) {
        float coef[4];
        for (int c = 0; c < 4; ++c) coef[c] = static_cast<float>(rng.normal());
        for (int d = 0; d < n; ++d) {
            double a = 0.5;
            for (int c = 0; c < 4; ++c) a += coef[c] * basis[static_cast<size_t>(c) * n + d];
            x[static_cast<size_t>(r) * n + d] = static_cast<float>(a + 0.2 * rng.normal());
        }
    }
    std::vector<double> metric(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) metric[static_cast<size_t>(i) * n + i] = 1.0;

    // Path A: the offine tool's fit_rows (centres internally).
    kvq::Table ta;
    CHECK(kvq::fit_rows(ta, x.data(), rows, n, metric.data(), 2.0f, false, false, 1), "tool fit_rows ok");

    // Path B: the engine's GPU moments (raw second moments + mean) centreed on
    // the host, then the shared fit_cov.
    std::vector<double> mean(static_cast<size_t>(n), 0.0);
    std::vector<double> cov(static_cast<size_t>(n) * n, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) mean[static_cast<size_t>(i)] += x[static_cast<size_t>(r) * n + i];
    }
    for (int i = 0; i < n; ++i) mean[static_cast<size_t>(i)] /= rows;
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < n; ++i) {
            const double xi = x[static_cast<size_t>(r) * n + i];
            for (int j = 0; j < n; ++j) cov[static_cast<size_t>(i) * n + j] += xi * x[static_cast<size_t>(r) * n + j];
        }
    }
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) cov[static_cast<size_t>(i) * n + j] -= static_cast<double>(rows) * mean[i] * mean[j];
    // fit_cov takes a float mean; convert.
    std::vector<float> meanf(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) meanf[static_cast<size_t>(i)] = static_cast<float>(mean[static_cast<size_t>(i)]);
    kvq::Table tc;
    CHECK(kvq::fit_cov(tc, meanf.data(), cov.data(), rows, n, metric.data(), false, false), "engine fit_cov ok");
    kvq::fit_bits(ta, 2.0f);
    kvq::fit_bits(tc, 2.0f);
    CHECK(ta.bits == tc.bits, "engine fit allocates the same bit widths as the tool path");
    std::vector<int8_t> ca(static_cast<size_t>(rows) * n), cc(static_cast<size_t>(rows) * n);
    kvq::encode(ta, x.data(), rows, ca.data(), nullptr, 1);
    kvq::encode(tc, x.data(), rows, cc.data(), nullptr, 1);
    long mism = 0;
    for (size_t i = 0; i < ca.size(); ++i) mism += (ca[i] != cc[i]);
    const double rate = static_cast<double>(mism) / static_cast<double>(ca.size());
    std::printf("SYNTHETIC - engine fit path (raw moments centreed -> fit_cov) vs fit_rows: code mismatch %.6f "
                "(bits equal=%d)\n",
                rate, static_cast<int>(ta.bits == tc.bits));
    CHECK(rate < 0.02, "engine fit path codes agree with the tool path within 2% on the same rows");
}

// ---- 6. synthetic visit fit + two-tier reference attention ----------------
struct Visit {
    std::vector<float> k, v;         // [rows][kHeads][kDim] exact (dequantised) rows
    std::vector<uint8_t> k8, v8;     // the same rows as e4m3-code stand-ins (unused here)
    int rows = 0;
};

void gen_visit(int rows, uint64_t seed, Visit& out) {
    Rng rng(seed);
    out.rows = rows;
    out.k.assign(static_cast<size_t>(rows) * kHeads * kDim, 0.0f);
    out.v.assign(static_cast<size_t>(rows) * kHeads * kDim, 0.0f);
    // A low-rank + noise process so 2/1-bit codes have something to fit.
    std::vector<float> basis(static_cast<size_t>(kDim) * 8);
    for (auto& b : basis) b = static_cast<float>(rng.normal());
    for (int r = 0; r < rows; ++r) {
        float coef[8];
        for (int c = 0; c < 8; ++c) coef[c] = static_cast<float>(rng.normal());
        for (int h = 0; h < kHeads; ++h) {
            for (int d = 0; d < kDim; ++d) {
                double a = 0.0;
                for (int c = 0; c < 8; ++c) a += coef[c] * basis[static_cast<size_t>(c) * kDim + d];
                out.k[(static_cast<size_t>(r) * kHeads + h) * kDim + d] =
                    static_cast<float>(a + 0.35 * rng.normal());
                out.v[(static_cast<size_t>(r) * kHeads + h) * kDim + d] =
                    static_cast<float>(0.7 * a + 0.5 * rng.normal());
            }
        }
    }
}

void fit_visit(const Visit& vi, int n_chunks, int tail_start, int avg_k_bits, int avg_v_bits,
               std::vector<ink2::kvq2::ChunkCodec>& codecs) {
    using namespace ink2::kvq2;
    codecs.assign(static_cast<size_t>(n_chunks) * kHeads, ChunkCodec{});
    // Metrics: K = sampled query Gram; V = identity (the engine builds the real
    // o_proj x gate metric on device; the codec consumes whatever metric it is
    // given, which is the property under test here).
    std::vector<double> mk(static_cast<size_t>(kDim) * kDim, 0.0);
    std::vector<double> mv(static_cast<size_t>(kDim) * kDim, 0.0);
    Rng qrng(99);
    for (int i = 0; i < 512; ++i) {
        std::vector<float> q(static_cast<size_t>(kDim));
        for (auto& x : q) x = static_cast<float>(qrng.normal());
        for (int a = 0; a < kDim; ++a)
            for (int b = a; b < kDim; ++b) mk[static_cast<size_t>(a) * kDim + b] += static_cast<double>(q[a]) * q[b];
    }
    for (int a = 0; a < kDim; ++a) {
        for (int b = a; b < kDim; ++b) {
            mk[static_cast<size_t>(b) * kDim + a] = mk[static_cast<size_t>(a) * kDim + b];
            mv[static_cast<size_t>(a) * kDim + b] = (a == b) ? 1.0 : 0.0;
            mv[static_cast<size_t>(b) * kDim + a] = mv[static_cast<size_t>(a) * kDim + b];
        }
        mk[static_cast<size_t>(a) * kDim + a] += 1e-6;
        mv[static_cast<size_t>(a) * kDim + a] += 1e-6;
    }
    for (int ch = 0; ch < n_chunks; ++ch) {
        const int r0 = ch * kChunkRows;
        const int nrows = std::min(kChunkRows, tail_start - r0);
        for (int h = 0; h < kHeads; ++h) {
            std::vector<float> xk(static_cast<size_t>(nrows) * kDim), xv(static_cast<size_t>(nrows) * kDim);
            for (int r = 0; r < nrows; ++r) {
                std::memcpy(&xk[static_cast<size_t>(r) * kDim],
                            &vi.k[(static_cast<size_t>(r0 + r) * kHeads + h) * kDim], kDim * sizeof(float));
                std::memcpy(&xv[static_cast<size_t>(r) * kDim],
                            &vi.v[(static_cast<size_t>(r0 + r) * kHeads + h) * kDim], kDim * sizeof(float));
            }
            kvq::Table tk, tv;
            const bool ok = kvq::fit_rows(tk, xk.data(), nrows, kDim, mk.data(), static_cast<float>(avg_k_bits),
                                          false, false, 1) &&
                            kvq::fit_rows(tv, xv.data(), nrows, kDim, mv.data(), static_cast<float>(avg_v_bits),
                                          true, false, 1);
            CHECK(ok, "synthetic chunk fit succeeded");
            if (!ok) return;
            ChunkCodec& cc = codecs[static_cast<size_t>(ch) * kHeads + h];
            cc.n_rows = nrows;
            cc.chunk_index = ch;
            cc.k_row_bytes = kvq::packed_row_bytes(tk);
            cc.v_row_bytes = kvq::packed_row_bytes(tv);
            std::vector<int8_t> ck(static_cast<size_t>(nrows) * kDim), cv(static_cast<size_t>(nrows) * kDim);
            kvq::encode(tk, xk.data(), nrows, ck.data(), nullptr, 1);
            kvq::encode(tv, xv.data(), nrows, cv.data(), nullptr, 1);
            cc.k_packed.assign(static_cast<size_t>(nrows) * cc.k_row_bytes, 0);
            cc.v_packed.assign(static_cast<size_t>(nrows) * cc.v_row_bytes, 0);
            for (int r = 0; r < nrows; ++r) {
                kvq::pack_codes(tk, ck.data() + static_cast<size_t>(r) * kDim, 1,
                                cc.k_packed.data() + static_cast<size_t>(r) * cc.k_row_bytes);
                kvq::pack_codes(tv, cv.data() + static_cast<size_t>(r) * kDim, 1,
                                cc.v_packed.data() + static_cast<size_t>(r) * cc.v_row_bytes);
            }
            if (!kvq::make_device_table(tk, cc.k) || !kvq::make_device_table(tv, cc.v)) {
                CHECK(false, "device table build");
            }
        }
    }
}

void exact_attention(int n_q_heads, int cur_pos, const std::vector<const float*>& q,
                     const std::vector<float>& rel_bias, int max_rel, const std::vector<float>& sink,
                     const Visit& vi, float qscale, std::vector<float>& out) {
    const int rep = n_q_heads / kHeads;
    out.assign(static_cast<size_t>(n_q_heads) * kDim, 0.0f);
    for (int h = 0; h < n_q_heads; ++h) {
        const int kh = h / rep;
        std::vector<double> o(static_cast<size_t>(kDim), 0.0);
        double m = sink.empty() ? -1e30 : sink[static_cast<size_t>(h)];
        double z = sink.empty() ? 0.0 : 1.0;
        for (int r = 0; r <= cur_pos; ++r) {
            double s = 0.0;
            const float* krow = &vi.k[(static_cast<size_t>(r) * kHeads + kh) * kDim];
            for (int d = 0; d < kDim; ++d) s += static_cast<double>(q[static_cast<size_t>(h)][d]) * krow[d];
            s *= qscale;
            const int dist = cur_pos - r;
            if (!rel_bias.empty() && dist < max_rel) s += rel_bias[static_cast<size_t>(h) * max_rel + dist];
            const double nm = std::max(m, s);
            const double alpha = std::exp(m - nm), beta = std::exp(s - nm);
            z = z * alpha + beta;
            const float* vrow = &vi.v[(static_cast<size_t>(r) * kHeads + kh) * kDim];
            for (int d = 0; d < kDim; ++d) o[static_cast<size_t>(d)] = o[static_cast<size_t>(d)] * alpha + beta * vrow[d];
            m = nm;
        }
        for (int d = 0; d < kDim; ++d) out[static_cast<size_t>(h) * kDim + d] = static_cast<float>(o[static_cast<size_t>(d)] / z);
    }
}

void test_two_tier_reference() {
    using namespace ink2::kvq2;
    const int n_chunks = 2;
    const int tail_start = n_chunks * kChunkRows;   // 16,384
    const int cur_pos = tail_start + 2048 - 1;      // 18,431 (2,048-row tail here)
    const int total_rows = cur_pos + 1;
    Visit vi;
    gen_visit(total_rows, 4242, vi);
    std::vector<ChunkCodec> codecs;
    fit_visit(vi, n_chunks, tail_start, 2, 1, codecs);

    ExactRows exact;
    exact.n_rows = total_rows;
    exact.n_kv = kHeads;
    exact.k = vi.k;
    exact.v = vi.v;

    const int nq = 3 * kHeads;
    const int max_rel = 32;
    std::vector<float> rel_bias(static_cast<size_t>(nq) * max_rel);
    std::vector<float> sink(static_cast<size_t>(nq));
    std::vector<std::vector<float>> qs(static_cast<size_t>(nq), std::vector<float>(kDim));
    std::vector<const float*> qp(static_cast<size_t>(nq));
    Rng rng(31337);
    for (int h = 0; h < nq; ++h) {
        for (int d = 0; d < kDim; ++d) qs[static_cast<size_t>(h)][static_cast<size_t>(d)] = static_cast<float>(rng.normal());
        qp[static_cast<size_t>(h)] = qs[static_cast<size_t>(h)].data();
        sink[static_cast<size_t>(h)] = static_cast<float>(rng.normal());
        for (int d = 0; d < max_rel; ++d) rel_bias[static_cast<size_t>(h) * max_rel + d] = static_cast<float>(0.1 * rng.normal());
    }
    const float qscale = 1.0f / std::sqrt(static_cast<float>(kDim));

    // Resident set: the top 16 rows of each chunk per kv head (by code-domain
    // score with the current query, like the synchronous Stage 2 selection).
    ResidentSet res;
    res.init(kHeads, 4096, kSinkRows);
    {
        std::vector<int8_t> ck, cv;
        std::vector<int32_t> cand;
        std::vector<ResidentSet::Fetch> fetch;
        for (int kh = 0; kh < kHeads; ++kh) {
            cand.clear();
            for (int ch = 0; ch < n_chunks; ++ch) {
                const ChunkCodec& cc = codecs[static_cast<size_t>(ch) * kHeads + kh];
                unpack_chunk_rows(cc, ck, cv);
                const int h = kh * 3;  // first query head of the group (residency is per kv head)
                std::vector<float> qt(static_cast<size_t>(kDim));
                float off = 0.0f, qmu = 0.0f;
                kvq::code_query_f16(cc.k, qp[static_cast<size_t>(h)], qt.data(), off, qmu);
                // Top 16 of this chunk (simple selection sort on a copy; a test
                // helper, not the device path).
                std::vector<std::pair<float, int>> sc;
                sc.reserve(static_cast<size_t>(cc.n_rows));
                for (int r = 0; r < cc.n_rows; ++r) {
                    const int8_t* code = ck.data() + static_cast<size_t>(r) * kDim;
                    double s = 0.0;
                    for (int c = 0; c < kDim; ++c) s += static_cast<double>(code[c]) * qt[static_cast<size_t>(c)];
                    sc.push_back({static_cast<float>(s) + off + qmu, ch * kChunkRows + r});
                }
                std::partial_sort(sc.begin(), sc.begin() + 16, sc.end(),
                                  [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
                                      if (a.first != b.first) return a.first > b.first;
                                      return a.second < b.second;
                                  });
                for (int i = 0; i < 16; ++i) cand.push_back(sc[static_cast<size_t>(i)].second);
            }
            res.plan(kh, cand.data(), static_cast<int>(cand.size()), fetch);
            CHECK(fetch.size() >= static_cast<size_t>(kSinkRows), "sinks + candidates fetched");
        }
    }

    RefResult a, b;
    two_tier_ref_attention(nq, kHeads, cur_pos, qp, rel_bias.data(), max_rel, sink.data(), codecs,
                           n_chunks, exact, res, tail_start, qscale, a);
    two_tier_ref_attention(nq, kHeads, cur_pos, qp, rel_bias.data(), max_rel, sink.data(), codecs,
                           n_chunks, exact, res, tail_start, qscale, b);
    CHECK(a.out.size() == b.out.size() && std::memcmp(a.out.data(), b.out.data(), a.out.size() * sizeof(float)) == 0,
          "two-tier reference output is bitwise deterministic");

    // Row coverage: every (row, kv head) pair 0..cur_pos exactly once.
    const size_t n_keys = static_cast<size_t>(total_rows) * kHeads;
    std::vector<int> count(n_keys, 0);
    for (int64_t key : a.coarse_rows) {
        CHECK(key >= 0 && key < static_cast<int64_t>(n_keys), "coarse (row, head) key in range");
        if (key >= 0 && key < static_cast<int64_t>(n_keys)) ++count[static_cast<size_t>(key)];
    }
    for (int64_t key : a.precise_rows) {
        CHECK(key >= 0 && key < static_cast<int64_t>(n_keys), "precise (row, head) key in range");
        if (key >= 0 && key < static_cast<int64_t>(n_keys)) ++count[static_cast<size_t>(key)];
    }
    int missing = 0, dup = 0;
    for (size_t k = 0; k < n_keys; ++k) {
        if (count[k] == 0) ++missing;
        if (count[k] > 1) ++dup;
    }
    std::printf("SYNTHETIC - two-tier row coverage: %d rows, %d coarse, %d precise, missing=%d dup=%d\n",
                total_rows, static_cast<int>(a.coarse_rows.size()), static_cast<int>(a.precise_rows.size()),
                missing, dup);
    CHECK(missing == 0, "every row is attended (coarse + precise)");
    CHECK(dup == 0, "no row is computed twice (resmap disjointness)");
    // The tail is exactly the unfitted suffix.
    int tail_logged = 0;
    for (int64_t key : a.precise_rows) if (key / kHeads >= tail_start) ++tail_logged;
    CHECK(tail_logged == (total_rows - tail_start) * kHeads, "the whole exact tail is in the precise pass");

    // Fixed merge order: per kv head, the coarse (row, head) keys must ascend.
    bool ascending = true;
    for (int kh = 0; kh < kHeads; ++kh) {
        int64_t prev = -1;
        for (int64_t key : a.coarse_rows) {
            if (key % kHeads != kh) continue;
            if (key / kHeads < prev) ascending = false;
            prev = key / kHeads;
        }
    }
    CHECK(ascending, "coarse pass walks chunks in a fixed ascending order");

    // SYNTHETIC quality vs exact attention: exact rows everywhere.
    std::vector<float> ref;
    exact_attention(nq, cur_pos, qp, rel_bias, max_rel, sink, vi, qscale, ref);
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = static_cast<double>(ref[i]) - a.out[i];
        num += d * d;
        den += static_cast<double>(ref[i]) * ref[i];
    }
    const double rel = den > 0 ? std::sqrt(num / den) : 0.0;
    std::printf("SYNTHETIC - two-tier output vs exact attention: rel_l2=%.6f (resident 16/head/chunk + tail)\n", rel);
    CHECK(rel < 0.6, "synthetic two-tier output within 0.6 relative L2 of exact attention");

    // Bytes/token accounting (arithmetic, not a measurement).
    const double codes = code_bytes_per_token(kHeads);
    const double tables = table_bytes_per_token(kHeads);
    const double resmap = resmap_bytes_per_token(kHeads);
    std::printf("SYNTHETIC - code tier bytes/token over %d global visits: codes=%.0f f16 tables=%.1f resmap=%.1f "
                "total=%.1f (resident buffer %.2f MiB)\n",
                kHeads, codes, tables, resmap, codes + tables + resmap,
                resident_buffer_bytes(kHeads) / 1048576.0);
    CHECK(codes == 3072.0, "codes are 3,072 B/token over 8 visits");
    CHECK(resident_buffer_bytes(kHeads) == static_cast<double>(kHeads) * kHeads * 4096 * 264, "resident buffer bytes");
}

}  // namespace

int main(int argc, char** argv) {
    const char* root = (argc > 1) ? argv[1] : "../..";
    std::printf("kvq-stage2-test: SYNTHETIC host checks (no engine build, no GPU)\n");
    test_shared_codec_source(root);
    test_device_table();
    test_pack_layout();
    test_resident_plan();
    test_boundaries();
    test_fit_path_equivalence();
    test_two_tier_reference();
    std::printf("kvq-stage2-test: %d checks, %d failed\n", g_checks, g_fail);
    if (g_fail == 0) std::printf("kvq-stage2-test: all checks passed\n");
    return g_fail == 0 ? 0 : 1;
}
