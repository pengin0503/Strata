// Copyright (c) 2026 Niko1221 and the Strata contributors
// SPDX-License-Identifier: MIT
//
// engine/tests/pr19_w3_cpu_hadamard_native_test.cpp - PR #19 Wave 3 Lane W3-06 verification:
// Hadamard FWHT involution/orthogonality/Sylvester-matrix parity, parser & null/zero guards,
// and portable vs AVX2 numerical parity (BF16 router dot, Q8_K quantizer, KQ/IQ multi-token
// kernels, IQ gather vs scalar bit-exactness, and null/zero-length guards).
// Win11 MSVC/Clang-CL + Linux GCC portable.

#include "strata/kernels/cpu/hadamard.hpp"
#include "strata/kernels/cpu/iq_avx2.hpp"
#include "strata/kernels/cpu/kq_avx2.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#if defined(__AVX2__)
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#endif

namespace cpu = strata::kernels::cpu;

// Lightweight stubs when linked standalone without expert_layout.cpp.
#if defined(STRATA_TEST_STANDALONE_STUBS)
namespace strata::kernels::cpu {
bool cpu_avxvnni_ok() { return false; }
int iq256_gather_setting() { return 0; }
bool cpu_gather_fast_here() { return false; }
}  // namespace strata::kernels::cpu
#endif

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, ...)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            ++g_fail;                                                 \
            std::printf("FAIL %s:%d: ", __FILE__, __LINE__);          \
            std::printf(__VA_ARGS__);                                 \
            std::printf("\n");                                        \
        } else {                                                      \
            ++g_pass;                                                 \
        }                                                             \
    } while (0)

inline int portable_popcount(uint32_t v) {
    int c = 0;
    while (v) {
        v &= v - 1u;
        ++c;
    }
    return c;
}

inline bool same_f32_bits(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, sizeof(ua));
    std::memcpy(&ub, &b, sizeof(ub));
    return ua == ub;
}

inline float bf16_to_f32_ref(uint16_t h) {
    const uint32_t b = (uint32_t) h << 16;
    float f = 0.f;
    std::memcpy(&f, &b, sizeof(f));
    return f;
}

inline uint16_t f32_to_bf16_trunc(float f) {
    uint32_t b = 0;
    std::memcpy(&b, &f, sizeof(b));
    return (uint16_t) (b >> 16);
}

void test_hadamard_involution_and_orthogonality() {
    std::mt19937 rng(20261206u);
    std::normal_distribution<float> nd(0.f, 1.5f);
    std::uniform_int_distribution<int> coin(0, 1);

    // 1. Involution FWHT(FWHT(x)) == x and L2 norm preservation across block sizes.
    for (const int block : {2, 8, 16, 64, 128, 256, 512}) {
        const int n = block * 5;
        std::vector<float> orig((size_t) n), x((size_t) n), y((size_t) n), ry((size_t) n);
        for (int i = 0; i < n; ++i) {
            orig[(size_t) i] = nd(rng);
            y[(size_t) i] = nd(rng);
        }
        orig[0] = 42.0f;  // massive outlier channel
        x = orig;
        ry = y;

        cpu::hadamard_rotate(x.data(), n, block, nullptr);
        cpu::hadamard_rotate(ry.data(), n, block, nullptr);

        // Orthogonality: ||Hx|| == ||x|| and <Hx, Hy> == <x, y>
        double norm_orig = 0.0, norm_rot = 0.0, dot_orig = 0.0, dot_rot = 0.0;
        for (int i = 0; i < n; ++i) {
            norm_orig += (double) orig[(size_t) i] * orig[(size_t) i];
            norm_rot += (double) x[(size_t) i] * x[(size_t) i];
            dot_orig += (double) orig[(size_t) i] * y[(size_t) i];
            dot_rot += (double) x[(size_t) i] * ry[(size_t) i];
        }
        const double norm_rel = std::fabs(std::sqrt(norm_rot) - std::sqrt(norm_orig)) / std::sqrt(norm_orig);
        const double dot_err = std::fabs(dot_rot - dot_orig) / (std::sqrt(norm_orig) + 1.0);
        CHECK(norm_rel < 1e-5, "FWHT block=%d norm preservation rel=%.3e", block, norm_rel);
        CHECK(dot_err < 1e-5, "FWHT block=%d inner-product preservation err=%.3e", block, dot_err);

        // Involution: FWHT(FWHT(x)) == x
        cpu::hadamard_rotate(x.data(), n, block, nullptr);
        double max_inv_err = 0.0;
        for (int i = 0; i < n; ++i) {
            max_inv_err = std::max(max_inv_err, (double) std::fabs(x[(size_t) i] - orig[(size_t) i]));
        }
        CHECK(max_inv_err < 1e-4, "FWHT block=%d involution max_err=%.3e", block, max_inv_err);
    }

    // 2. Exact Sylvester matrix comparison with +/-1 signs (block = 128).
    {
        constexpr int B = 128;
        std::vector<float> x(B), y(B), signs(B);
        for (int i = 0; i < B; ++i) {
            x[(size_t) i] = nd(rng);
            signs[(size_t) i] = coin(rng) ? 1.f : -1.f;
        }
        y = x;
        cpu::hadamard_rotate(y.data(), B, B, signs.data());
        double max_diff = 0.0;
        const double inv_sqrt = 1.0 / std::sqrt((double) B);
        for (int r = 0; r < B; ++r) {
            double acc = 0.0;
            for (int c = 0; c < B; ++c) {
                const double h = (portable_popcount((uint32_t) (r & c)) & 1) ? -1.0 : 1.0;
                acc += h * (double) signs[(size_t) c] * (double) x[(size_t) c];
            }
            max_diff = std::max(max_diff, std::fabs(acc * inv_sqrt - (double) y[(size_t) r]));
        }
        CHECK(max_diff < 1e-5, "FWHT vs dense Sylvester matrix max_diff=%.3e", max_diff);

        // Signed involution: apply FWHT again then multiply by signs -> recovers x.
        cpu::hadamard_rotate(y.data(), B, B, nullptr);
        double max_signed_inv = 0.0;
        for (int i = 0; i < B; ++i) {
            max_signed_inv = std::max(max_signed_inv, (double) std::fabs(y[(size_t) i] * signs[(size_t) i] - x[(size_t) i]));
        }
        CHECK(max_signed_inv < 1e-4, "Signed FWHT involution max_err=%.3e", max_signed_inv);
    }

    // 3. Guard hardening: null pointer, zero/negative n, non-power-of-two block, non-divisible n.
    {
        float sentinel[4] = {1.5f, -2.5f, 3.5f, -4.5f};
        float copy[4] = {1.5f, -2.5f, 3.5f, -4.5f};
        cpu::hadamard_rotate(nullptr, 128, 128, nullptr);
        cpu::hadamard_rotate(sentinel, 0, 4, nullptr);
        cpu::hadamard_rotate(sentinel, -4, 4, nullptr);
        cpu::hadamard_rotate(sentinel, 4, 0, nullptr);
        cpu::hadamard_rotate(sentinel, 4, 3, nullptr);
        cpu::hadamard_rotate(sentinel, 4, 8, nullptr);
        CHECK(std::memcmp(sentinel, copy, sizeof(sentinel)) == 0, "hadamard_rotate invalid args must be no-op");
    }

    // 4. Parser negative layer count guard.
    {
        cpu::HadamardSpec spec;
        std::string err;
        const bool ok = cpu::hadamard_parse("nonexistent_hadamard.txt", -1, spec, err);
        CHECK(!ok && !err.empty(), "hadamard_parse rejects negative n_layers");
    }
}

#if defined(__AVX2__)
// Exact scalar reference for ggml quantize_row_q8_K_ref.
void quantize_row_q8_K_scalar_ref(const float* x, block_q8_K* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int64_t i = 0; i < nb; ++i, x += QK_K) {
        float max_v = 0.f;
        float amax = 0.f;
        for (int j = 0; j < QK_K; ++j) {
            const float ax = std::fabs(x[j]);
            if (ax > amax) {
                amax = ax;
                max_v = x[j];
            }
        }
        if (amax == 0.f) {
            y[i].d = 0.f;
            std::memset(y[i].qs, 0, QK_K);
            continue;
        }
        const float iscale = -127.f / max_v;
        for (int j = 0; j < QK_K; ++j) {
            const int v = (int) std::nearbyintf(iscale * x[j]);
            y[i].qs[j] = (int8_t) std::min(127, v);
        }
        for (int j = 0; j < QK_K / 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) sum += y[i].qs[j * 16 + ii];
            y[i].bsums[j] = (int16_t) sum;
        }
        y[i].d = 1.f / iscale;
    }
}

void test_bf16_router_dot_parity() {
    std::mt19937 rng(1337u);
    std::normal_distribution<float> nd(0.f, 1.f);

    for (const int cols : {8, 13, 64, 131}) {
        const int rows = 12;
        const int nt = 5;
        std::vector<uint16_t> w((size_t) rows * (size_t) cols);
        std::vector<float> x((size_t) nt * (size_t) cols);
        for (auto& v : w) v = f32_to_bf16_trunc(nd(rng));
        for (auto& v : x) v = nd(rng);

        std::vector<float> out_multi((size_t) nt * (size_t) rows, -999.f);
        std::vector<float> out_single((size_t) rows, -999.f);
        std::vector<float> out_ref((size_t) nt * (size_t) rows, 0.f);

        cpu::bf16_rows_dot_multi(w.data(), rows, cols, x.data(), nt, out_multi.data());
        cpu::bf16_rows_dot(w.data(), rows, cols, x.data(), out_single.data());

        for (int t = 0; t < nt; ++t) {
            for (int r = 0; r < rows; ++r) {
                double acc = 0.0;
                for (int c = 0; c < cols; ++c) {
                    acc += (double) bf16_to_f32_ref(w[(size_t) r * (size_t) cols + (size_t) c]) *
                           (double) x[(size_t) t * (size_t) cols + (size_t) c];
                }
                out_ref[(size_t) t * (size_t) rows + (size_t) r] = (float) acc;
            }
        }

        double max_err = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_err = std::max(max_err, (double) std::fabs(out_multi[i] - out_ref[i]));
        }
        CHECK(max_err < 1e-4, "bf16_rows_dot_multi cols=%d vs scalar ref max_err=%.3e", cols, max_err);

        // Token 0 of multi must be bit-identical to single-token bf16_rows_dot.
        bool exact = true;
        for (int r = 0; r < rows; ++r) {
            if (!same_f32_bits(out_multi[(size_t) r], out_single[(size_t) r])) exact = false;
        }
        CHECK(exact, "bf16_rows_dot_multi[t=0] bit-exact with bf16_rows_dot (cols=%d)", cols);
    }

    // Null / zero-length guards.
    float sentinel = 7.25f;
    cpu::bf16_rows_dot(nullptr, 4, 8, &sentinel, &sentinel);
    cpu::bf16_rows_dot_multi(nullptr, 4, 8, &sentinel, 2, &sentinel);
    cpu::bf16_rows_dot((const uint16_t*) &sentinel, 0, 8, &sentinel, &sentinel);
    cpu::bf16_rows_dot_multi((const uint16_t*) &sentinel, 4, 0, &sentinel, 2, &sentinel);
    CHECK(same_f32_bits(sentinel, 7.25f), "bf16_rows_dot* null/zero guards no-op");
}

void test_q8k_quant_avx2_bit_exact() {
    std::mt19937 rng(98765u);
    std::normal_distribution<float> nd(0.f, 2.f);
    constexpr int64_t n = QK_K * 6;
    std::vector<float> x((size_t) n);
    for (auto& v : x) v = nd(rng);
    // Block 1: all zeros; Block 2: negative max; Block 3: exact tie.
    std::fill(x.begin() + QK_K, x.begin() + 2 * QK_K, 0.f);
    x[2 * QK_K + 17] = -33.5f;
    x[3 * QK_K + 5] = 19.25f;
    x[3 * QK_K + 99] = -19.25f;

    std::vector<block_q8_K> got((size_t) (n / QK_K)), want((size_t) (n / QK_K));
    std::memset(got.data(), 0x5A, got.size() * sizeof(block_q8_K));
    std::memset(want.data(), 0x5A, want.size() * sizeof(block_q8_K));

    cpu::q8k_quant_avx2(x.data(), got.data(), n);
    quantize_row_q8_K_scalar_ref(x.data(), want.data(), n);

    bool exact = true;
    for (size_t b = 0; b < got.size(); ++b) {
        if (!same_f32_bits(got[b].d, want[b].d) ||
            std::memcmp(got[b].qs, want[b].qs, QK_K) != 0 ||
            (want[b].d != 0.f && std::memcmp(got[b].bsums, want[b].bsums, sizeof(want[b].bsums)) != 0)) {
            exact = false;
        }
    }
    CHECK(exact, "q8k_quant_avx2 bit-exact vs scalar reference (zero/neg-max/tie blocks)");

    // Null / zero-length guard.
    cpu::q8k_quant_avx2(nullptr, got.data(), n);
    cpu::q8k_quant_avx2(x.data(), nullptr, n);
    cpu::q8k_quant_avx2(x.data(), got.data(), 0);
    CHECK(true, "q8k_quant_avx2 null/zero guards safe");
}

void test_kq256_and_iq256_parity() {
    std::mt19937 rng(54321u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::normal_distribution<float> nd(0.f, 0.5f);

    // 1. KQ256 Q8_0 multi-token invariance: nt=1 vs nt=5 bit-exact.
    {
        constexpr int n = 256, rows = 8, nt = 5, nb = n / QK8_0;
        const size_t rb = (size_t) nb * sizeof(block_q8_0);
        std::vector<uint8_t> w((size_t) rows * rb);
        for (auto& b : w) b = (uint8_t) byte_dist(rng);
        for (int r = 0; r < rows; ++r) {
            auto* blks = (block_q8_0*) (w.data() + (size_t) r * rb);
            for (int k = 0; k < nb; ++k) {
                uint16_t d = 0x2e66;
                std::memcpy(&blks[k].d, &d, 2);
            }
        }
        std::vector<std::vector<block_q8_0>> acts((size_t) nt, std::vector<block_q8_0>((size_t) nb));
        const void* ap[nt];
        for (int t = 0; t < nt; ++t) {
            for (int k = 0; k < nb; ++k) {
                uint16_t d = (uint16_t) (0x2c00 + t * 0x100);
                std::memcpy(&acts[(size_t) t][(size_t) k].d, &d, 2);
                for (int j = 0; j < QK8_0; ++j) acts[(size_t) t][(size_t) k].qs[j] = (int8_t) ((byte_dist(rng) % 121) - 60);
            }
            ap[t] = acts[(size_t) t].data();
        }
        std::vector<float> out_mt((size_t) nt * rows, 0.f), out_1t((size_t) nt * rows, 0.f);
        float* op_mt[nt];
        for (int t = 0; t < nt; ++t) op_mt[t] = &out_mt[(size_t) t * rows];
        cpu::kq256_rows(8, w.data(), rb, n, ap, nt, op_mt, 0, rows);
        for (int t = 0; t < nt; ++t) {
            const void* a1[1] = {ap[t]};
            float* o1[1] = {&out_1t[(size_t) t * rows]};
            cpu::kq256_rows(8, w.data(), rb, n, a1, 1, o1, 0, rows);
        }
        CHECK(std::memcmp(out_mt.data(), out_1t.data(), out_mt.size() * sizeof(float)) == 0,
              "kq256_rows Q8_0 bit-exact invariance nt=5 vs nt=1");
    }

    // 2. IQ256 scalar vs gather variant bit-exactness (types 18=IQ3_XXS, 21=IQ3_S, 22=IQ2_S).
    {
        constexpr int n = 512, rows = 6, nt = 3, nb = n / QK_K;
        std::vector<std::vector<block_q8_K>> acts((size_t) nt, std::vector<block_q8_K>((size_t) nb));
        const void* ap[nt];
        for (int t = 0; t < nt; ++t) {
            std::vector<float> xf((size_t) n);
            for (auto& v : xf) v = nd(rng);
            cpu::q8k_quant_avx2(xf.data(), acts[(size_t) t].data(), n);
            ap[t] = acts[(size_t) t].data();
        }
        const struct { int ty; size_t bb; } fmts[] = {{18, 98}, {21, 110}, {22, 82}};
        for (const auto& fm : fmts) {
            const size_t rb = (size_t) nb * fm.bb;
            std::vector<uint8_t> w((size_t) rows * rb);
            for (auto& b : w) b = (uint8_t) byte_dist(rng);
            for (int r = 0; r < rows; ++r) {
                for (int k = 0; k < nb; ++k) {
                    uint8_t* blk = &w[(size_t) r * rb + (size_t) k * fm.bb];
                    blk[0] = 0x66;
                    blk[1] = 0x2e;
                }
            }
            std::vector<float> o_scalar((size_t) nt * rows, 0.f), o_gather((size_t) nt * rows, 0.f);
            float* ps[nt];
            float* pg[nt];
            for (int t = 0; t < nt; ++t) {
                ps[t] = &o_scalar[(size_t) t * rows];
                pg[t] = &o_gather[(size_t) t * rows];
            }
            cpu::iq256_rows_v(0, fm.ty, w.data(), rb, n, ap, nt, ps, 0, rows);
            cpu::iq256_rows_v(cpu::kIq256Gather, fm.ty, w.data(), rb, n, ap, nt, pg, 0, rows);
            CHECK(std::memcmp(o_scalar.data(), o_gather.data(), o_scalar.size() * sizeof(float)) == 0,
                  "iq256_rows_v type=%d scalar vs gather bit-exact", fm.ty);
        }
    }

    // 3. IQ4_NL reference_rows bit-exact invariance across nt=1 vs nt=5 (odd block count n=96)
    //    and iq4nl256_down_rows_v with nt=10 (> 8 chunking guard).
    {
        constexpr int n = 96, rows = 4, nt = 10, nb = n / QK4_NL;
        const size_t rb = (size_t) nb * sizeof(block_iq4_nl);
        std::vector<uint8_t> w((size_t) rows * rb);
        for (auto& b : w) b = (uint8_t) byte_dist(rng);
        for (int r = 0; r < rows; ++r) {
            auto* blks = (block_iq4_nl*) (w.data() + (size_t) r * rb);
            for (int k = 0; k < nb; ++k) {
                uint16_t d = 0x2e66;
                std::memcpy(&blks[k].d, &d, 2);
            }
        }
        std::vector<std::vector<block_q8_0>> acts((size_t) nt, std::vector<block_q8_0>((size_t) nb));
        const void* hp[nt];
        for (int t = 0; t < nt; ++t) {
            for (int k = 0; k < nb; ++k) {
                uint16_t d = (uint16_t) (0x2c00 + (t % 5) * 0x80);
                std::memcpy(&acts[(size_t) t][(size_t) k].d, &d, 2);
                for (int j = 0; j < QK8_0; ++j) acts[(size_t) t][(size_t) k].qs[j] = (int8_t) ((byte_dist(rng) % 101) - 50);
            }
            hp[t] = acts[(size_t) t].data();
        }
        std::vector<float> ref5((size_t) 5 * rows, 0.f), ref1((size_t) 5 * rows, 0.f);
        float* p5[5];
        for (int t = 0; t < 5; ++t) p5[t] = &ref5[(size_t) t * rows];
        cpu::iq4nl_reference_rows(w.data(), rb, n, hp, 5, p5, 0, rows);
        for (int t = 0; t < 5; ++t) {
            const void* h1[1] = {hp[t]};
            float* o1[1] = {&ref1[(size_t) t * rows]};
            cpu::iq4nl_reference_rows(w.data(), rb, n, h1, 1, o1, 0, rows);
        }
        CHECK(std::memcmp(ref5.data(), ref1.data(), ref5.size() * sizeof(float)) == 0,
              "iq4nl_reference_rows bit-exact invariance nt=5 vs nt=1 (odd nb=3)");

        std::vector<float> down10((size_t) nt * rows, 0.f);
        float* p10[nt];
        for (int t = 0; t < nt; ++t) p10[t] = &down10[(size_t) t * rows];
        cpu::iq4nl256_down_rows_v(0, w.data(), rb, n, hp, nt, p10, 0, rows);
        bool all_finite = true;
        for (float v : down10) {
            if (!std::isfinite(v)) all_finite = false;
        }
        CHECK(all_finite, "iq4nl256_down_rows_v nt=10 (>8 chunking) finite and safe");
    }

    // 4. Null / zero-length guards across KQ/IQ entry points.
    cpu::kq256_gu_rows(12, nullptr, 0, 0, 256, nullptr, 1, nullptr, 0, 1);
    cpu::kq256_rows(8, nullptr, 0, 256, nullptr, 1, nullptr, 0, 1);
    cpu::iq256_gu_rows_exact_one(21, nullptr, 0, 0, 256, nullptr, nullptr, 0, 1);
    cpu::iq256_gu_rows_v(0, 21, nullptr, 0, 0, 256, nullptr, 1, nullptr, 0, 1);
    cpu::iq256_rows_v(0, 21, nullptr, 0, 256, nullptr, 1, nullptr, 0, 1);
    cpu::iq256x_rows(21, nullptr, 0, 256, nullptr, 1, nullptr, 0, 1);
    cpu::iq4nl256_down_rows_v(0, nullptr, 0, 64, nullptr, 1, nullptr, 0, 1);
    cpu::iq4nl_reference_rows(nullptr, 0, 64, nullptr, 1, nullptr, 0, 1);
    CHECK(true, "KQ256/IQ256 null/zero guards safe");
}
#endif

}  // namespace

int main() {
    test_hadamard_involution_and_orthogonality();
#if defined(__AVX2__)
    test_bf16_router_dot_parity();
    test_q8k_quant_avx2_bit_exact();
    test_kq256_and_iq256_parity();
#endif
    std::printf("pr19_w3_cpu_hadamard_native_test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
