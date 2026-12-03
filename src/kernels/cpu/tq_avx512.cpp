// src/kernels/cpu/tq_avx512.cpp - the trellis expert rows (TQ2_T / TQK6 / TQK7) on AVX-512 F/BW/VL/VNNI
// (tq_cpu.hpp).  Reached behind cpu_avx512_ok() only.
//
// Per 128-weight block: the AVX2 kernel's decode (scalar states, scalar 8-byte state-table loads, one ZMM of 32
// int16 weights per Q8_0 sub-block); per token four VPDPWSSD against the unpacked int16 activations, an unpack/add
// tree to the four exact sub-block sums S[k] in one XMM, and the scalar kernel's float steps lane for lane.  The
// weights are decoded once per block for all the tokens of the group.
//
// Measured on Zen 5 (cycles per block): the decode bounds it, so one token is no faster than AVX2 (~48); each extra
// token of a group costs ~10% less than on AVX2.  ggml-cpu's AVX-512 decode for these types - all states from two
// VPERMB and the table rows by VPGATHERQQ - was 20-30% slower here: Zen gathers are slow, and so are Intel ones
// under the Gather Data Sampling microcode mitigation.
#include "strata/kernels/cpu/tq_cpu.hpp"

#include "tq_states.hpp"

#include <immintrin.h>

#include <cstdlib>

namespace strata::kernels::cpu::tq_detail {
namespace {

// four ZMM of 16 int32 partial sums -> [S0, S1, S2, S3] (exact integer adds)
inline __m128i reduce4(__m512i p0, __m512i p1, __m512i p2, __m512i p3) {
    const __m512i a = _mm512_add_epi32(_mm512_unpacklo_epi32(p0, p1), _mm512_unpackhi_epi32(p0, p1));
    const __m512i b = _mm512_add_epi32(_mm512_unpacklo_epi32(p2, p3), _mm512_unpackhi_epi32(p2, p3));
    const __m512i c = _mm512_add_epi32(_mm512_unpacklo_epi64(a, b), _mm512_unpackhi_epi64(a, b));
    // c: per 128-bit lane [p0, p1, p2, p3] partial sums; add the four lanes
    const __m256i d = _mm256_add_epi32(_mm512_castsi512_si256(c), _mm512_extracti64x4_epi64(c, 1));
    return _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
}

// four state-table rows (8 bytes each) into one YMM: scalar loads, broadcast and blended in; two make a ZMM
inline __m256i rows4(const long long* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i*) (tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
}

template <int KB>
inline __m512i rows8(const long long* tab, const uint8_t* qs, uint64_t wr, int t0) {
    const __m256i lo = rows4(tab, tq_state<KB>(qs, wr, t0), tq_state<KB>(qs, wr, t0 + 1), tq_state<KB>(qs, wr, t0 + 2),
                             tq_state<KB>(qs, wr, t0 + 3));
    const __m256i hi = rows4(tab, tq_state<KB>(qs, wr, t0 + 4), tq_state<KB>(qs, wr, t0 + 5),
                             tq_state<KB>(qs, wr, t0 + 6), tq_state<KB>(qs, wr, t0 + 7));
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}

template <int KB>
void rows_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
            int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    const long long* tab = (const long long*) table;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t) i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<KB>(qs);
            // states 8k .. 8k+7 -> weights 32k .. 32k+31 = Q8_0 sub-block k
            const __m512i w0 = rows8<KB>(tab, qs, wr, 0), w1 = rows8<KB>(tab, qs, wr, 8);
            const __m512i w2 = rows8<KB>(tab, qs, wr, 16), w3 = rows8<KB>(tab, qs, wr, 24);
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m512i* q = (const __m512i*) (a[t]->q + 128 * i);
                const __m512i z = _mm512_setzero_si512();
                const __m128i s = reduce4(_mm512_dpwssd_epi32(z, w0, _mm512_load_si512(q + 0)),
                                          _mm512_dpwssd_epi32(z, w1, _mm512_load_si512(q + 1)),
                                          _mm512_dpwssd_epi32(z, w2, _mm512_load_si512(q + 2)),
                                          _mm512_dpwssd_epi32(z, w3, _mm512_load_si512(q + 3)));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

// QuantLab (10/31): rows_t for R1Q2 blocks (4K code bytes; the block scale colscale[b] * p2[q], rowbase at the end)
template <int KB>
void rows_r1_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
               float* const* out, int r0, int r1, const TqScales& sc) {
    const int nb = n / 128;
    constexpr size_t bsz = 4 * KB;
    const long long* tab = (const long long*) table;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const uint8_t* qr = sc.q + (size_t) r * sc.qbytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* qs = x + (size_t) i * bsz;
            const uint64_t wr = tq_wrap<KB>(qs);
            const __m512i w0 = rows8<KB>(tab, qs, wr, 0), w1 = rows8<KB>(tab, qs, wr, 8);
            const __m512i w2 = rows8<KB>(tab, qs, wr, 16), w3 = rows8<KB>(tab, qs, wr, 24);
            const __m128 dx = _mm_set1_ps(tq_half_to_float(sc.colscale[i]) * sc.p2[(qr[i >> 2] >> (2 * (i & 3))) & 3]);
            for (int t = 0; t < nt; ++t) {
                const __m512i* q = (const __m512i*) (a[t]->q + 128 * i);
                const __m512i z = _mm512_setzero_si512();
                const __m128i s = reduce4(_mm512_dpwssd_epi32(z, w0, _mm512_load_si512(q + 0)),
                                          _mm512_dpwssd_epi32(z, w1, _mm512_load_si512(q + 1)),
                                          _mm512_dpwssd_epi32(z, w2, _mm512_load_si512(q + 2)),
                                          _mm512_dpwssd_epi32(z, w3, _mm512_load_si512(q + 3)));
                const __m128 scl = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), scl, acc[t]);
            }
        }
        const float rb = tq_half_to_float(sc.rowbase[r]);
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = (((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f)) * rb;
        }
    }
}

// QuantLab (11/12): the bih3 R1Q2 rows (types 180 + K), the points computed instead of looked up (bench_decode's SM 6,
// measured ~2x the table rows on Zen 5 for K 8).  Per block: the 32 states (scalar, as rows8), 16 a ZMM; x_i = s * C_i
// (VPMULLD); the planes T0 = [x0.b1 x0.b2 x0.b3 x1.b1], T1 = [x1.b2 x1.b3 x2.b1 x2.b2], T2 = [x2.b3 x3.b1 x3.b2 x3.b3]
// (unsigned bytes) by VPTERNLOG; per token VPDPBUSD of each plane against the int8 activations, the lanes summed per
// Q8_0 sub-block, minus 384 * the sub-block's sum: S'[k] = sum (b0 + b1 + b2 - 384) * q, exact.  The table rows' S[k]
// is 64 * S'[k] exactly (their weights are (sum - 384) * 64), so after the shift the float steps are the scalar
// kernel's lane for lane: bitwise equal.
// the per-sub-block sums of A (states 0..15) and B (16..31): [A lanes 0-7, A 8-15, B 0-7, B 8-15]
inline __m128i reduce_halves(__m512i A, __m512i B) {
    const __m256i x = _mm256_hadd_epi32(_mm512_castsi512_si256(A), _mm512_extracti64x4_epi64(A, 1));
    const __m256i y = _mm256_hadd_epi32(_mm512_castsi512_si256(B), _mm512_extracti64x4_epi64(B, 1));
    const __m256i z = _mm256_hadd_epi32(x, y);
    return _mm_add_epi32(_mm256_castsi256_si128(z), _mm256_extracti128_si256(z, 1));
}
// The 32 states of a block in two ZMM without a trip through memory: the block's 4K bytes in one ZMM (masked load),
// per lane t one VPERMB of the 4 bytes from byte (31 - t) K / 8 on (circular over the 4K bytes, as the stream is), a
// VPSRLVD by ((31 - t) K) & 7, the 15-bit mask - tq_state's bits.  K 8 (TQ2_T's byte states): bytes t and t - 1.
template <int KB>
struct Bih3States {
    alignas(64) uint8_t idx[2][64];
    alignas(64) uint32_t sh[2][16];
    Bih3States() {
        constexpr int NB = 4 * KB;
        for (int g = 0; g < 2; ++g)
            for (int l = 0; l < 16; ++l) {
                const int t = 16 * g + l;
                if (KB == 8) {
                    idx[g][4 * l + 0] = (uint8_t) t;
                    idx[g][4 * l + 1] = (uint8_t) ((t + 31) & 31);
                    idx[g][4 * l + 2] = idx[g][4 * l + 3] = 0;
                    sh[g][l] = 0;
                } else {
                    const int off = (31 - t) * KB, b = off >> 3;
                    for (int j = 0; j < 4; ++j) idx[g][4 * l + j] = (uint8_t) ((b + j) % NB);
                    sh[g][l] = (uint32_t) (off & 7);
                }
            }
    }
};
template <int KB>
void rows_r1_bih3_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                    int r1, const TqScales& sc) {
    const int nb = n / 128;
    constexpr size_t bsz = 4 * KB;
    static const Bih3States<KB> S;
    const __m512i ix0 = _mm512_load_si512(S.idx[0]), ix1 = _mm512_load_si512(S.idx[1]);
    const __m512i sh0 = _mm512_load_si512(S.sh[0]), sh1 = _mm512_load_si512(S.sh[1]);
    const __m512i m15 = _mm512_set1_epi32(0x7FFF);
    const __mmask64 lm = (__mmask64) (bsz >= 64 ? ~0ull : (1ull << bsz) - 1);
    const __m512i c0 = _mm512_set1_epi32((int) 0x9E3779B1u), c1 = _mm512_set1_epi32((int) 0x85EBCA6Bu);
    const __m512i c2 = _mm512_set1_epi32((int) 0xC2B2AE35u), c3 = _mm512_set1_epi32((int) 0x27D4EB2Fu);
    const __m512i m24 = _mm512_set1_epi32((int) 0xFF000000u), m16 = _mm512_set1_epi32((int) 0xFFFF0000u);
    const __m512i m8 = _mm512_set1_epi32((int) 0xFFFFFF00u);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const uint8_t* qr = sc.q + (size_t) r * sc.qbytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* qs = x + (size_t) i * bsz;
            const __m512i blk = _mm512_maskz_loadu_epi8(lm, qs);
            __m512i u[6];
            for (int g = 0; g < 2; ++g) {
                const __m512i s = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi8(g ? ix1 : ix0, blk), g ? sh1 : sh0), m15);
                const __m512i x0 = _mm512_mullo_epi32(s, c0), x1 = _mm512_mullo_epi32(s, c1);
                const __m512i x2 = _mm512_mullo_epi32(s, c2), x3 = _mm512_mullo_epi32(s, c3);
                // VPTERNLOG 0xEA = (a & b) | c
                u[3 * g] = _mm512_ternarylogic_epi32(m24, _mm512_slli_epi32(x1, 16), _mm512_srli_epi32(x0, 8), 0xEA);
                u[3 * g + 1] = _mm512_ternarylogic_epi32(m16, _mm512_slli_epi32(x2, 8), _mm512_srli_epi32(x1, 16), 0xEA);
                u[3 * g + 2] = _mm512_ternarylogic_epi32(m8, x3, _mm512_srli_epi32(x2, 24), 0xEA);
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(sc.colscale[i]) * sc.p2[(qr[i >> 2] >> (2 * (i & 3))) & 3]);
            for (int t = 0; t < nt; ++t) {
                const int8_t* a8 = a[t]->q8 + 128 * i;
                const __m512i qa = _mm512_load_si512(a8), qb = _mm512_load_si512(a8 + 64);
                const __m512i z = _mm512_setzero_si512();
                __m512i A = _mm512_dpbusd_epi32(z, u[0], qa);
                A = _mm512_dpbusd_epi32(A, u[1], qa);
                A = _mm512_dpbusd_epi32(A, u[2], qa);
                __m512i B = _mm512_dpbusd_epi32(z, u[3], qb);
                B = _mm512_dpbusd_epi32(B, u[4], qb);
                B = _mm512_dpbusd_epi32(B, u[5], qb);
                const __m128i s1 = _mm_sub_epi32(reduce_halves(A, B), _mm_load_si128((const __m128i*) (a[t]->bsum + 4 * i)));
                const __m128i s = _mm_slli_epi32(s1, 6);   // the table rows' S[k] (weights x 2^13)
                const __m128 scl = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), scl, acc[t]);
            }
        }
        const float rb = tq_half_to_float(sc.rowbase[r]);
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = (((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f)) * rb;
        }
    }
}

// QuantLab (11/13) STRATA_QL_CPU_NTFOLD=1 (nt >= 2 only; tq-probe): rows_r1_bih3_t with the per-token tail folded across
// tokens.  rows_r1_bih3_t reduces each token's two ZMM of VPDPBUSD sums to its four sub-block sums with its own extract /
// hadd tree and then does the float steps in an XMM per token; here each token's two ZMM are first added pairwise to one
// (unpack lo + hi), tokens are paired by 64-bit unpacks, and four tokens (or a last pair) end in one ZMM (YMM) of their
// sub-block sums - token j's [A 0-7, A 8-15, B 0-7, B 8-15] at lanes 4j..4j+3: the same exact integer sums, another
// association - and the subtraction, shift, conversion, scale product and FMA run once for the four (two) tokens, lane
// for lane the XMM steps (the same floats).  A last odd token takes rows_r1_bih3_t's own steps.  The tokens' bsum and d
// per block are packed once per call.  Bitwise the same rows.
template <int KB>
void rows_r1_bih3_fold_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out,
                         int r0, int r1, const TqScales& sc) {
    const int nb = n / 128;
    constexpr size_t bsz = 4 * KB;
    static const Bih3States<KB> S;
    const __m512i ix0 = _mm512_load_si512(S.idx[0]), ix1 = _mm512_load_si512(S.idx[1]);
    const __m512i sh0 = _mm512_load_si512(S.sh[0]), sh1 = _mm512_load_si512(S.sh[1]);
    const __m512i m15 = _mm512_set1_epi32(0x7FFF);
    const __mmask64 lm = (__mmask64) (bsz >= 64 ? ~0ull : (1ull << bsz) - 1);
    const __m512i c0 = _mm512_set1_epi32((int) 0x9E3779B1u), c1 = _mm512_set1_epi32((int) 0x85EBCA6Bu);
    const __m512i c2 = _mm512_set1_epi32((int) 0xC2B2AE35u), c3 = _mm512_set1_epi32((int) 0x27D4EB2Fu);
    const __m512i m24 = _mm512_set1_epi32((int) 0xFF000000u), m16 = _mm512_set1_epi32((int) 0xFFFF0000u);
    const __m512i m8 = _mm512_set1_epi32((int) 0xFFFFFF00u);
    const __m512i p16 = _mm512_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15);
    const __m256i p8 = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    // groups of four (a last three padded to four: the absent token's sums are zero and never read back), then a last
    // pair or a last single token
    const int rem = nt & 3, n4 = nt / 4 + (rem == 3), two = rem == 2, one = rem == 1;
    const int t2 = 4 * (nt / 4), t1 = t2 + 2 * two;   // the pair's first token, the odd token
    // per block, token t's four bsum and d at [i][t][0..3]
    alignas(64) int32_t bs[kTqMaxN / 128][kTqMaxTokens][4];
    alignas(64) float dd[kTqMaxN / 128][kTqMaxTokens][4];
    for (int i = 0; i < nb; ++i)
        for (int t = 0; t < kTqMaxTokens; ++t)
            for (int k = 0; k < 4; ++k) {
                bs[i][t][k] = t < nt ? a[t]->bsum[4 * i + k] : 0;
                dd[i][t][k] = t < nt ? a[t]->d[4 * i + k] : 0.0f;
            }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const uint8_t* qr = sc.q + (size_t) r * sc.qbytes;
        __m512 acc4[(kTqMaxTokens + 3) / 4];
        for (int c = 0; c < n4; ++c) acc4[c] = _mm512_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* qs = x + (size_t) i * bsz;
            const __m512i blk = _mm512_maskz_loadu_epi8(lm, qs);
            __m512i u[6];
            for (int g = 0; g < 2; ++g) {
                const __m512i s = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi8(g ? ix1 : ix0, blk), g ? sh1 : sh0), m15);
                const __m512i x0 = _mm512_mullo_epi32(s, c0), x1 = _mm512_mullo_epi32(s, c1);
                const __m512i x2 = _mm512_mullo_epi32(s, c2), x3 = _mm512_mullo_epi32(s, c3);
                u[3 * g] = _mm512_ternarylogic_epi32(m24, _mm512_slli_epi32(x1, 16), _mm512_srli_epi32(x0, 8), 0xEA);
                u[3 * g + 1] = _mm512_ternarylogic_epi32(m16, _mm512_slli_epi32(x2, 8), _mm512_srli_epi32(x1, 16), 0xEA);
                u[3 * g + 2] = _mm512_ternarylogic_epi32(m8, x3, _mm512_srli_epi32(x2, 24), 0xEA);
            }
            const float dxs = tq_half_to_float(sc.colscale[i]) * sc.p2[(qr[i >> 2] >> (2 * (i & 3))) & 3];
            // token t's VPDPBUSD sums, A and B added lane-pairwise: per 128-bit lane k [A, B, A, B] partial sums
            auto tok = [&](int t, __m512i& A, __m512i& B) {
                const int8_t* a8 = a[t]->q8 + 128 * i;
                const __m512i qa = _mm512_load_si512(a8), qb = _mm512_load_si512(a8 + 64);
                const __m512i z = _mm512_setzero_si512();
                A = _mm512_dpbusd_epi32(z, u[0], qa);
                A = _mm512_dpbusd_epi32(A, u[1], qa);
                A = _mm512_dpbusd_epi32(A, u[2], qa);
                B = _mm512_dpbusd_epi32(z, u[3], qb);
                B = _mm512_dpbusd_epi32(B, u[4], qb);
                B = _mm512_dpbusd_epi32(B, u[5], qb);
            };
            auto half = [&](int t) {
                __m512i A, B;
                tok(t, A, B);
                return _mm512_add_epi32(_mm512_unpacklo_epi32(A, B), _mm512_unpackhi_epi32(A, B));
            };
            auto pair = [&](int t) {   // per 128-bit lane k: [A_t, B_t, A_t+1, B_t+1] summed over the lane's 4 int32
                const __m512i h0 = half(t), h1 = half(t + 1);
                return _mm512_add_epi32(_mm512_unpacklo_epi64(h0, h1), _mm512_unpackhi_epi64(h0, h1));
            };
            for (int c = 0; c < n4; ++c) {
                const __m512i q01 = pair(4 * c);
                __m512i q23;
                if (4 * c + 3 < nt) q23 = pair(4 * c + 2);
                else {   // three tokens: the fourth's sums zero
                    const __m512i h2 = half(4 * c + 2), z = _mm512_setzero_si512();
                    q23 = _mm512_add_epi32(_mm512_unpacklo_epi64(h2, z), _mm512_unpackhi_epi64(h2, z));
                }
                const __m512i sum = _mm512_permutexvar_epi32(
                    p16, _mm512_add_epi32(_mm512_shuffle_i32x4(q01, q23, _MM_SHUFFLE(2, 0, 2, 0)),
                                          _mm512_shuffle_i32x4(q01, q23, _MM_SHUFFLE(3, 1, 3, 1))));
                const __m512i s = _mm512_slli_epi32(_mm512_sub_epi32(sum, _mm512_load_si512(&bs[i][4 * c][0])), 6);
                const __m512 scl = _mm512_mul_ps(_mm512_set1_ps(dxs), _mm512_load_ps(&dd[i][4 * c][0]));
                acc4[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), scl, acc4[c]);
            }
            if (two) {
                const __m512i q01 = pair(t2);
                const __m512i f = _mm512_add_epi32(_mm512_shuffle_i32x4(q01, q01, _MM_SHUFFLE(2, 0, 2, 0)),
                                                   _mm512_shuffle_i32x4(q01, q01, _MM_SHUFFLE(3, 1, 3, 1)));
                const __m256i sum = _mm256_permutexvar_epi32(p8, _mm512_castsi512_si256(f));
                const __m256i s = _mm256_slli_epi32(_mm256_sub_epi32(sum, _mm256_load_si256((const __m256i*) &bs[i][t2][0])), 6);
                const __m256 scl = _mm256_mul_ps(_mm256_set1_ps(dxs), _mm256_load_ps(&dd[i][t2][0]));
                acc2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s), scl, acc2);
            }
            if (one) {   // rows_r1_bih3_t's steps
                __m512i A, B;
                tok(t1, A, B);
                const __m128i s1 = _mm_sub_epi32(reduce_halves(A, B), _mm_load_si128((const __m128i*) (a[t1]->bsum + 4 * i)));
                const __m128i s = _mm_slli_epi32(s1, 6);
                const __m128 scl = _mm_mul_ps(_mm_set1_ps(dxs), _mm_loadu_ps(a[t1]->d + 4 * i));
                acc1 = _mm_fmadd_ps(_mm_cvtepi32_ps(s), scl, acc1);
            }
        }
        const float rb = tq_half_to_float(sc.rowbase[r]);
        alignas(64) float v[4 * kTqMaxTokens + 16];
        for (int c = 0; c < n4; ++c) _mm512_store_ps(v + 16 * c, acc4[c]);
        if (two) _mm256_store_ps(v + 4 * t2, acc2);
        if (one) _mm_store_ps(v + 4 * t1, acc1);
        for (int t = 0; t < nt; ++t)
            out[t][r] = (((v[4 * t] + v[4 * t + 1]) + (v[4 * t + 2] + v[4 * t + 3])) * (1.0f / 8192.0f)) * rb;
    }
}

// QuantLab (11/12, strata-desktop's lane-wise form, bench_decode's SM 7; STRATA_TQ_BIH3_LANES=1): the same points and
// VPDPBUSD, but the 16 int32 lanes (a state's 4 weights each) are not folded per block: each lane starts at -384 * its 4
// activations' sum (TqAct::c4), goes to float times its sub-block's activation scale (TqAct::d4), and the block's
// d / 128 accumulates into a ZMM of floats folded once per row.  Another float summation order: not bitwise the
// scalar kernel's (the float rounding only).
template <int KB>
void rows_r1_bih3_lanes_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out,
                          int r0, int r1, const TqScales& sc) {
    const int nb = n / 128;
    constexpr size_t bsz = 4 * KB;
    static const Bih3States<KB> S;
    const __m512i ix0 = _mm512_load_si512(S.idx[0]), ix1 = _mm512_load_si512(S.idx[1]);
    const __m512i sh0 = _mm512_load_si512(S.sh[0]), sh1 = _mm512_load_si512(S.sh[1]);
    const __m512i m15 = _mm512_set1_epi32(0x7FFF);
    const __mmask64 lm = (__mmask64) (bsz >= 64 ? ~0ull : (1ull << bsz) - 1);
    const __m512i c0 = _mm512_set1_epi32((int) 0x9E3779B1u), c1 = _mm512_set1_epi32((int) 0x85EBCA6Bu);
    const __m512i c2 = _mm512_set1_epi32((int) 0xC2B2AE35u), c3 = _mm512_set1_epi32((int) 0x27D4EB2Fu);
    const __m512i m24 = _mm512_set1_epi32((int) 0xFF000000u), m16 = _mm512_set1_epi32((int) 0xFFFF0000u);
    const __m512i m8 = _mm512_set1_epi32((int) 0xFFFFFF00u);
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const uint8_t* qr = sc.q + (size_t) r * sc.qbytes;
        __m512 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t) acc[t] = _mm512_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const __m512i blk = _mm512_maskz_loadu_epi8(lm, x + (size_t) i * bsz);
            __m512i u[6];
            for (int g = 0; g < 2; ++g) {
                const __m512i s = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi8(g ? ix1 : ix0, blk), g ? sh1 : sh0), m15);
                const __m512i x0 = _mm512_mullo_epi32(s, c0), x1 = _mm512_mullo_epi32(s, c1);
                const __m512i x2 = _mm512_mullo_epi32(s, c2), x3 = _mm512_mullo_epi32(s, c3);
                u[3 * g] = _mm512_ternarylogic_epi32(m24, _mm512_slli_epi32(x1, 16), _mm512_srli_epi32(x0, 8), 0xEA);
                u[3 * g + 1] = _mm512_ternarylogic_epi32(m16, _mm512_slli_epi32(x2, 8), _mm512_srli_epi32(x1, 16), 0xEA);
                u[3 * g + 2] = _mm512_ternarylogic_epi32(m8, x3, _mm512_srli_epi32(x2, 24), 0xEA);
            }
            const __m512 dw = _mm512_set1_ps(tq_half_to_float(sc.colscale[i]) * sc.p2[(qr[i >> 2] >> (2 * (i & 3))) & 3] *
                                             (1.0f / 128.0f));
            for (int t = 0; t < nt; ++t) {
                const int8_t* a8 = a[t]->q8 + 128 * i;
                const int32_t* cz = a[t]->c4 + 32 * i;
                const float* dz = a[t]->d4 + 32 * i;
                const __m512i qa = _mm512_load_si512(a8), qb = _mm512_load_si512(a8 + 64);
                __m512i A = _mm512_dpbusd_epi32(_mm512_load_si512(cz), u[0], qa);
                A = _mm512_dpbusd_epi32(A, u[1], qa);
                A = _mm512_dpbusd_epi32(A, u[2], qa);
                __m512i B = _mm512_dpbusd_epi32(_mm512_load_si512(cz + 16), u[3], qb);
                B = _mm512_dpbusd_epi32(B, u[4], qb);
                B = _mm512_dpbusd_epi32(B, u[5], qb);
                __m512 f = _mm512_mul_ps(_mm512_cvtepi32_ps(A), _mm512_load_ps(dz));
                f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(B), _mm512_load_ps(dz + 16), f);
                acc[t] = _mm512_fmadd_ps(f, dw, acc[t]);
            }
        }
        const float rb = tq_half_to_float(sc.rowbase[r]);
        for (int t = 0; t < nt; ++t) out[t][r] = _mm512_reduce_add_ps(acc[t]) * rb;
    }
}

// ================================ Zen 5 microkernel (STRATA_CPU_ZEN5_KERNEL) ================================
//
// `rows_r1_bih3_t` above is the generic AVX-512 form of the bih3 R1Q2 rows.  This variant computes the same
// values in the same per-token accumulation order, re-tiled for Zen 5 (Ryzen 7 9700X, EPYC 9005):
//
//  * byte planes: T0/T1/T2 were five shifts and three VPTERNLOG per 16-state half; each plane is now one
//    VPERMI2B, three uops for the same three bytes of the same four state lanes (the plane index table
//    below is the shift/ternlog selection written out: b1,b2,b3 of x_i and b1 of x_i+1, etc.).  Zen 5's
//    VPERMB / VPERMI2B run at full rate, and the decode dominates at the ~1.4 tokens a window's expert
//    group holds (native_expert.cpp's STRATA_KQ256 note).
//  * token tail: whole groups of four tokens are reduced into one ZMM and take ONE sub / shift / convert /
//    multiply / FMA instead of four XMM chains, so up to two groups (eight tokens) can use Zen 5's two
//    512-bit FMA pipes in the same block.  On Zen 4 every 512-bit operation is split into two 256-bit uops,
//    so the gain there is smaller; on Zen 5 the 512-bit FMA is one uop.  Each lane is one token's k = 0..3
//    chain, built from the same exact int32 `reduce_halves` the generic kernel uses, so every token sees its
//    own operations in its own order.
//  * prefetch: the rows stream from DRAM through 4 KiB pages, where the hardware prefetchers stop at every
//    page boundary; each block asks for the line STRATA_CPU_ZEN5_PREFETCH bytes ahead (default 2048, the
//    E-2 default of iq_avx512.cpp / nvfp4_avx512.cpp, 0 = off) - the same distance the pool's IQ and NVFP4
//    row kernels use.
//  * the state table, the block bytes, the exact int32 sums, the float accumulation chain and the final
//    ((v0 + v1) + (v2 + v3)) * 2^-13 * rb fold are `rows_r1_bih3_t`'s, character for character.
//
// Reached only from tq_rows_avx512_r1q2_bih3 with STRATA_CPU_ZEN5_KERNEL set to a nonzero value: the
// default path stays the generic kernel above, unchanged.

// VPERMI2B byte indices of one plane.  For each 32-bit state lane l, output byte j is byte OFF[j] of `a`
// (SEL[j] == 0) or of `b` (SEL[j] == 1): index (SEL[j] << 6) + 4 * l + OFF[j] in the concatenation of a and b.
template <int O0, int O1, int O2, int O3, int S0, int S1, int S2, int S3>
struct Bih3PlaneIdx {
    alignas(64) uint8_t v[64];
    constexpr Bih3PlaneIdx() : v() {
        constexpr int off[4] = {O0, O1, O2, O3};
        constexpr int sel[4] = {S0, S1, S2, S3};
        for (int l = 0; l < 16; ++l)
            for (int j = 0; j < 4; ++j) v[4 * l + j] = (uint8_t) (4 * l + off[j] + (sel[j] ? 64 : 0));
    }
};
// T0 = [x0.b1 x0.b2 x0.b3 x1.b1], T1 = [x1.b2 x1.b3 x2.b1 x2.b2], T2 = [x2.b3 x3.b1 x3.b2 x3.b3]
using Bih3IdxT0 = Bih3PlaneIdx<1, 2, 3, 1, 0, 0, 0, 1>;
using Bih3IdxT1 = Bih3PlaneIdx<2, 3, 1, 2, 0, 0, 1, 1>;
using Bih3IdxT2 = Bih3PlaneIdx<3, 1, 2, 3, 0, 1, 1, 1>;

inline int zen5_prefetch_distance() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_CPU_ZEN5_PREFETCH");
        return e != nullptr ? std::atoi(e) : 2048;
    }();
    return v;
}

template <int KB>
void rows_r1_bih3_zen5_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out,
                         int r0, int r1, const TqScales& sc) {
    const int nb = n / 128;
    constexpr size_t bsz = 4 * KB;
    static const Bih3States<KB> S;
    const __m512i ix0 = _mm512_load_si512(S.idx[0]), ix1 = _mm512_load_si512(S.idx[1]);
    const __m512i sh0 = _mm512_load_si512(S.sh[0]), sh1 = _mm512_load_si512(S.sh[1]);
    const __m512i m15 = _mm512_set1_epi32(0x7FFF);
    const __m512i c0 = _mm512_set1_epi32((int) 0x9E3779B1u), c1 = _mm512_set1_epi32((int) 0x85EBCA6Bu);
    const __m512i c2 = _mm512_set1_epi32((int) 0xC2B2AE35u), c3 = _mm512_set1_epi32((int) 0x27D4EB2Fu);
    constexpr Bih3IdxT0 P0;
    constexpr Bih3IdxT1 P1;
    constexpr Bih3IdxT2 P2;
    const __m512i pi0 = _mm512_load_si512((const void*) P0.v);
    const __m512i pi1 = _mm512_load_si512((const void*) P1.v);
    const __m512i pi2 = _mm512_load_si512((const void*) P2.v);
    const __mmask64 lm = (__mmask64) (bsz >= 64 ? ~0ull : (1ull << bsz) - 1);
    const int pf = zen5_prefetch_distance();
    const int n4 = nt / 4;   // whole groups of four tokens: one packed ZMM tail each
    // per block and token, its four bsum / d values in one ZMM per group (an aligned load in the block loop)
    alignas(64) int32_t bs[kTqMaxN / 128][kTqMaxTokens][4];
    alignas(64) float dd[kTqMaxN / 128][kTqMaxTokens][4];
    for (int i = 0; i < nb; ++i)
        for (int t = 0; t < 4 * n4; ++t)
            for (int k = 0; k < 4; ++k) {
                bs[i][t][k] = a[t]->bsum[4 * i + k];
                dd[i][t][k] = a[t]->d[4 * i + k];
            }
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t) r * row_bytes;
        const uint8_t* qr = sc.q + (size_t) r * sc.qbytes;
        __m512 acc4[(kTqMaxTokens + 3) / 4];
        for (int c = 0; c < n4; ++c) acc4[c] = _mm512_setzero_ps();
        __m128 acc[kTqMaxTokens];
        for (int t = 4 * n4; t < nt; ++t) acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* qs = x + (size_t) i * bsz;
            if (pf > 0) _mm_prefetch((const char*) qs + pf, _MM_HINT_T0);
            const __m512i blk = _mm512_maskz_loadu_epi8(lm, qs);
            __m512i u[6];
            for (int g = 0; g < 2; ++g) {
                const __m512i s = _mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_permutexvar_epi8(g ? ix1 : ix0, blk), g ? sh1 : sh0), m15);
                const __m512i x0 = _mm512_mullo_epi32(s, c0), x1 = _mm512_mullo_epi32(s, c1);
                const __m512i x2 = _mm512_mullo_epi32(s, c2), x3 = _mm512_mullo_epi32(s, c3);
                u[3 * g] = _mm512_permutex2var_epi8(x0, pi0, x1);
                u[3 * g + 1] = _mm512_permutex2var_epi8(x1, pi1, x2);
                u[3 * g + 2] = _mm512_permutex2var_epi8(x2, pi2, x3);
            }
            const float dxs = tq_half_to_float(sc.colscale[i]) * sc.p2[(qr[i >> 2] >> (2 * (i & 3))) & 3];
            // one token's four exact sub-block sums (the generic kernel's reduce_halves)
            auto sub4 = [&](int tt) -> __m128i {
                const int8_t* a8 = a[tt]->q8 + 128 * i;
                const __m512i qa = _mm512_load_si512(a8), qb = _mm512_load_si512(a8 + 64);
                const __m512i z = _mm512_setzero_si512();
                __m512i A = _mm512_dpbusd_epi32(z, u[0], qa);
                A = _mm512_dpbusd_epi32(A, u[1], qa);
                A = _mm512_dpbusd_epi32(A, u[2], qa);
                __m512i B = _mm512_dpbusd_epi32(z, u[3], qb);
                B = _mm512_dpbusd_epi32(B, u[4], qb);
                B = _mm512_dpbusd_epi32(B, u[5], qb);
                return reduce_halves(A, B);
            };
            int t = 0;
            for (int c = 0; c < n4; ++c, t += 4) {
                // four tokens' sums in one ZMM (token 4c+j at lanes 4j..4j+3), one sub / shift / cvt / mul / fma
                __m512i sum4 = _mm512_setzero_si512();
                sum4 = _mm512_inserti32x4(sum4, sub4(t + 0), 0);
                sum4 = _mm512_inserti32x4(sum4, sub4(t + 1), 1);
                sum4 = _mm512_inserti32x4(sum4, sub4(t + 2), 2);
                sum4 = _mm512_inserti32x4(sum4, sub4(t + 3), 3);
                const __m512i s = _mm512_slli_epi32(_mm512_sub_epi32(sum4, _mm512_load_si512(&bs[i][t][0])), 6);
                const __m512 scl = _mm512_mul_ps(_mm512_set1_ps(dxs), _mm512_load_ps(&dd[i][t][0]));
                acc4[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(s), scl, acc4[c]);
            }
            for (; t < nt; ++t) {   // the remaining 0..3 tokens: the generic kernel's steps, unchanged
                const int8_t* a8 = a[t]->q8 + 128 * i;
                const __m512i qa = _mm512_load_si512(a8), qb = _mm512_load_si512(a8 + 64);
                const __m512i z = _mm512_setzero_si512();
                __m512i A = _mm512_dpbusd_epi32(z, u[0], qa);
                A = _mm512_dpbusd_epi32(A, u[1], qa);
                A = _mm512_dpbusd_epi32(A, u[2], qa);
                __m512i B = _mm512_dpbusd_epi32(z, u[3], qb);
                B = _mm512_dpbusd_epi32(B, u[4], qb);
                B = _mm512_dpbusd_epi32(B, u[5], qb);
                const __m128i s1 =
                    _mm_sub_epi32(reduce_halves(A, B), _mm_load_si128((const __m128i*) (a[t]->bsum + 4 * i)));
                const __m128i s = _mm_slli_epi32(s1, 6);
                const __m128 scl = _mm_mul_ps(_mm_set1_ps(dxs), _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), scl, acc[t]);
            }
        }
        const float rb = tq_half_to_float(sc.rowbase[r]);
        alignas(64) float v[4 * kTqMaxTokens];
        for (int c = 0; c < n4; ++c) _mm512_store_ps(v + 16 * c, acc4[c]);
        for (int t = 4 * n4; t < nt; ++t) _mm_store_ps(v + 4 * t, acc[t]);
        for (int t = 0; t < nt; ++t)
            out[t][r] = (((v[4 * t] + v[4 * t + 1]) + (v[4 * t + 2] + v[4 * t + 3])) * (1.0f / 8192.0f)) * rb;
    }
}

void rows_r1_bih3_zen5(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                       float* const* out, int r0, int r1, const TqScales& sc) {
    STRATA_TQ_DISPATCH_K(kb, rows_r1_bih3_zen5_t, w, row_bytes, n, a, nt, out, r0, r1, sc)
}

// QuantLab (11/4): the AVX2 rows' VNNI copy with the EVEX VPDPWSSD ymm (AVX512-VL/VNNI), so this CPU class tests
// the AVX-VNNI code of tq_avx2_rows.inl (STRATA_TQ_ISA=avx2e; never chosen by default)
namespace evex {
#define STRATA_TQ_VNNI 2
#define STRATA_TQ_ROWS_FN
#include "tq_avx2_rows.inl"
}  // namespace evex

}  // namespace

void tq_rows_avx512(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                    float* const* out, int r0, int r1) {
    STRATA_TQ_DISPATCH_K(kb, rows_t, table, w, row_bytes, n, a, nt, out, r0, r1)
}
void tq_rows_avx512_r1q2(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a,
                         int nt, float* const* out, int r0, int r1, const TqScales& sc) {
    STRATA_TQ_DISPATCH_K(kb, rows_r1_t, table, w, row_bytes, n, a, nt, out, r0, r1, sc)
}
void tq_rows_avx512_r1q2_bih3(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                              float* const* out, int r0, int r1, const TqScales& sc) {
    // QuantLab: STRATA_CPU_ZEN5_KERNEL=1 (default off, every CPU): the Zen 5 re-tiled variant of this kernel -
    // the same block bytes, the same exact int32 sums and the same per-token float chain (see rows_r1_bih3_zen5_t).
    // Read once, and the branch below is the generic kernel unchanged.
    static const bool zen5 = [] { const char* v = std::getenv("STRATA_CPU_ZEN5_KERNEL"); return v && std::atoi(v) != 0; }();
    if (zen5) {
        rows_r1_bih3_zen5(kb, w, row_bytes, n, a, nt, out, r0, r1, sc);
        return;
    }
    // QuantLab (11/13) STRATA_QL_CPU_NTFOLD=1: two or more tokens through the folded tail (the same bits)
    static const bool ntfold = [] { const char* v = std::getenv("STRATA_QL_CPU_NTFOLD"); return v && v[0] == '1'; }();
    if (ntfold && nt >= 2) {
        STRATA_TQ_DISPATCH_K(kb, rows_r1_bih3_fold_t, w, row_bytes, n, a, nt, out, r0, r1, sc)
        return;
    }
    STRATA_TQ_DISPATCH_K(kb, rows_r1_bih3_t, w, row_bytes, n, a, nt, out, r0, r1, sc)
}
void tq_rows_avx512_r1q2_bih3_lanes(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                                    float* const* out, int r0, int r1, const TqScales& sc) {
    STRATA_TQ_DISPATCH_K(kb, rows_r1_bih3_lanes_t, w, row_bytes, n, a, nt, out, r0, r1, sc)
}

void tq_rows_avx2e(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                   float* const* out, int r0, int r1) {
    STRATA_TQ_DISPATCH_K(kb, evex::rows_t, table, w, row_bytes, n, a, nt, out, r0, r1)
}
void tq_rows_avx2e_r1q2(int kb, const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a,
                        int nt, float* const* out, int r0, int r1, const TqScales& sc) {
    STRATA_TQ_DISPATCH_K(kb, evex::rows_r1_t, table, w, row_bytes, n, a, nt, out, r0, r1, sc)
}
void tq_rows_avx2e_r1q2_bih3(int kb, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
                             float* const* out, int r0, int r1, const TqScales& sc) {
    STRATA_TQ_DISPATCH_K(kb, evex::rows_r1_bih3_t, w, row_bytes, n, a, nt, out, r0, r1, sc)
}

}  // namespace strata::kernels::cpu::tq_detail
