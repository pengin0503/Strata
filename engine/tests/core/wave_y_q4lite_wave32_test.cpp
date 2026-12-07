// SPDX-License-Identifier: MIT
// engine/tests/core/wave_y_q4lite_wave32_test.cpp
//
// Wave Y: Standalone zero-GPU-runtime host C++17 unit test verifying the
// mathematical invariants of Wave X8/X9/X10 Q4-Lite gfx1101 Wave32 kernels:
//   1. q4_hc.cu       : XOR LDS swizzle bijectivity, involution, and 0 bank
//                       conflicts across all 32 LDS banks (FWHT-128 4-elem
//                       writes/reads and S8_K GEMV 8-elem reads).
//   2. q4_mixers_fn.cu: Wave32 FWHT-128 orthogonality (H^T H = I, H^2 = I,
//                       Parseval L2/inner-product preservation) and exact
//                       bit-for-bit parity with reference FWHT-128.
//   3. q4_mtp.cu      : Fused Wave32 hc_up_mix numerical equivalence vs
//                       separate hc_down_act + w_up GEMV + hc_mix
//                       (max_abs_err < 1e-5 across production & edge shapes).
//   4. Opt-in flags   : Default-OFF env flag checks for
//                       STRATA_Q4_HC_WAVE32_FUSE, STRATA_Q4_MIXERS_WAVE32,
//                       STRATA_Q4_MTP_WAVE32, STRATA_RDNA3_Q6K_HEAD_W32,
//                       STRATA_Q4_SPEC_WAVE32.

#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s\n", line, expr);
    }
}

void check_near_impl(double a, double b, double tol, const char* expr, int line) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol)) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] line %d: %s (got %.9g, expected %.9g, tol %.3g)\n",
                     line, expr, a, b, tol);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_NEAR(a, b, tol) check_near_impl((a), (b), (tol), #a " ~= " #b, __LINE__)

// Deterministic xorshift32 PRNG for reproducible tests.
struct XorShift32 {
    uint32_t state = 0x2468ACE1u;
    explicit XorShift32(uint32_t seed) : state(seed ? seed : 1u) {}

    uint32_t next_u32() noexcept {
        uint32_t x = state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        state = x;
        return x;
    }

    // Uniform float in [-1.0f, 1.0f]
    float next_sym() noexcept {
        const float u = static_cast<float>(next_u32() & 0x00FFFFFFu) /
                        static_cast<float>(0x00800000u);
        return u - 1.0f;
    }
};

// ===========================================================================
// 1. q4_hc.cu: XOR LDS swizzle bijectivity and 0 bank conflicts (32 banks)
// ===========================================================================

// Exact host mirror of q4_hc.cu::hc_lds_swiz(int idx).
inline int hc_lds_swiz(int idx) noexcept {
    return idx ^ ((idx >> 5) & 7);
}

// Counts maximum number of lanes in a Wave32 hitting the same 4B LDS bank (0..31).
// A value of 1 means 0 bank conflicts (all 32 lanes hit 32 distinct banks).
inline int max_bank_multiplicity(const std::array<int, 32>& addrs) noexcept {
    std::array<int, 32> counts{};
    int mx = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int bank = addrs[static_cast<size_t>(lane)] & 31;
        const int c = ++counts[static_cast<size_t>(bank)];
        if (c > mx) mx = c;
    }
    return mx;
}

void test_q4_hc_lds_swizzle() {
    // 1a. Bijectivity and involution over all LDS tile sizes used in q4_hc.cu:
    //     - 128 (single FWHT-128 slice)
    //     - 256 (trot[256] in k_hc_up_mix_w32 / k_hc_up_mix_r_w32, and S8_K superblock)
    //     - 2048 (mine[D] per warp in k_hc_nd_w32)
    //     - 8192 (full rot[K] 32 KiB LDS in k_hc_nd_w32)
    const int sizes[] = {128, 256, 2048, 8192};
    for (int n : sizes) {
        std::vector<uint8_t> seen(static_cast<size_t>(n), 0);
        for (int idx = 0; idx < n; ++idx) {
            const int sw = hc_lds_swiz(idx);
            CHECK(sw >= 0 && sw < n);
            CHECK(hc_lds_swiz(sw) == idx);  // self-inverse (involution)
            if (sw >= 0 && sw < n) {
                CHECK(seen[static_cast<size_t>(sw)] == 0);
                seen[static_cast<size_t>(sw)] = 1;
            }
        }
        for (int idx = 0; idx < n; ++idx) {
            CHECK(seen[static_cast<size_t>(idx)] == 1);
        }
    }

    // 1b. Exact 32 KiB LDS footprint for rot[8192] (fits 2 blocks/CU in 64 KiB RDNA3 LDS).
    CHECK(8192u * sizeof(float) == 32768u);

    // 1c. FWHT-128 slice access pattern (k_hc_nd_w32, k_hc_up_mix_w32, k_hc_up_mix_r_w32):
    //     base = sl * 128 + lane * 4 + i, for all 64 slices across rot[8192] and i in 0..3.
    //     Verify 0 bank conflicts (max multiplicity == 1) with swizzle vs 4-way without.
    for (int sl = 0; sl < 64; ++sl) {
        for (int i = 0; i < 4; ++i) {
            std::array<int, 32> sw_addrs{};
            std::array<int, 32> raw_addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int idx = sl * 128 + lane * 4 + i;
                raw_addrs[static_cast<size_t>(lane)] = idx;
                sw_addrs[static_cast<size_t>(lane)]  = hc_lds_swiz(idx);
            }
            CHECK(max_bank_multiplicity(sw_addrs) == 1);
            CHECK(max_bank_multiplicity(raw_addrs) == 4);
        }
    }

    // 1d. S8_K GEMV 8-element read pattern (k_hc_nd_w32, k_hc_up_mix_w32, k_hc_up_mix_r_w32):
    //     g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8, access sb * 256 + idx0 + j.
    //     Verify 0 bank conflicts (max multiplicity == 1) across all 32 superblocks and j in 0..7,
    //     vs 8-way conflicts without swizzle.
    for (int sb = 0; sb < 32; ++sb) {
        for (int j = 0; j < 8; ++j) {
            std::array<int, 32> sw_addrs{};
            std::array<int, 32> raw_addrs{};
            for (int lane = 0; lane < 32; ++lane) {
                const int g = lane >> 3;
                const int idx0 = g * 64 + (lane & 7) * 8;
                const int idx = sb * 256 + idx0 + j;
                raw_addrs[static_cast<size_t>(lane)] = idx;
                sw_addrs[static_cast<size_t>(lane)]  = hc_lds_swiz(idx);
            }
            CHECK(max_bank_multiplicity(sw_addrs) == 1);
            CHECK(max_bank_multiplicity(raw_addrs) == 8);
        }
    }

    // 1e. End-to-end round-trip through swizzled rot[8192]:
    //     Write all 4 warps x 16 slices x 32 lanes x 4 floats via hc_lds_swiz,
    //     then read back via GEMV superblock pattern (32 superblocks x 32 lanes x 8 floats)
    //     and confirm bit-identical values.
    std::vector<float> rot_lds(8192, 0.0f);
    std::vector<float> expected(8192, 0.0f);
    XorShift32 rng(0xC0FFEE01u);
    for (int k = 0; k < 8192; ++k) expected[static_cast<size_t>(k)] = rng.next_sym();

    for (int warp = 0; warp < 4; ++warp) {
        float* mine = rot_lds.data() + warp * 2048;
        for (int sl = 0; sl < 16; ++sl) {
            for (int lane = 0; lane < 32; ++lane) {
                const int base = sl * 128 + lane * 4;
                for (int i = 0; i < 4; ++i) {
                    mine[hc_lds_swiz(base + i)] =
                        expected[static_cast<size_t>(warp * 2048 + base + i)];
                }
            }
        }
    }
    for (int sb = 0; sb < 32; ++sb) {
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 3;
            const int idx0 = g * 64 + (lane & 7) * 8;
            for (int j = 0; j < 8; ++j) {
                const int logical = sb * 256 + idx0 + j;
                const float got = rot_lds[static_cast<size_t>(hc_lds_swiz(logical))];
                CHECK(got == expected[static_cast<size_t>(logical)]);
            }
        }
    }

    std::printf("[PASS] 1. q4_hc.cu XOR LDS swizzle bijectivity & 0 bank conflicts (32 banks)\n");
}

// ===========================================================================
// 2. q4_mixers_fn.cu: Wave32 FWHT-128 orthogonality & exact parity vs ref
// ===========================================================================

constexpr float kMixerFwhtNorm128 = 0.08838834764831845f;  // 1 / sqrt(128)

// Exact host simulation of q4_mixers_fn.cu::fwht128_wave32_kernel (1 Wave32 per 128-block).
void fwht128_wave32_sim(const float* x, float* y, int n128) {
    for (int blk = 0; blk < n128; ++blk) {
        const size_t blk_off = static_cast<size_t>(blk) * 128;
        std::array<std::array<float, 4>, 32> v{};
        for (int lane = 0; lane < 32; ++lane) {
            const size_t off = blk_off + static_cast<size_t>(lane) * 4;
            const float v0 = x[off + 0];
            const float v1 = x[off + 1];
            const float v2 = x[off + 2];
            const float v3 = x[off + 3];
            const float a0 = v0 + v1;
            const float a1 = v0 - v1;
            const float a2 = v2 + v3;
            const float a3 = v2 - v3;
            v[static_cast<size_t>(lane)][0] = a0 + a2;
            v[static_cast<size_t>(lane)][1] = a1 + a3;
            v[static_cast<size_t>(lane)][2] = a0 - a2;
            v[static_cast<size_t>(lane)][3] = a1 - a3;
        }
        for (int mask = 1; mask <= 16; mask <<= 1) {
            std::array<std::array<float, 4>, 32> next_v{};
            for (int lane = 0; lane < 32; ++lane) {
                const bool upper = (lane & mask) != 0;
                const int peer = lane ^ mask;
                for (int i = 0; i < 4; ++i) {
                    const float self_val = v[static_cast<size_t>(lane)][static_cast<size_t>(i)];
                    const float peer_val = v[static_cast<size_t>(peer)][static_cast<size_t>(i)];
                    next_v[static_cast<size_t>(lane)][static_cast<size_t>(i)] =
                        upper ? (peer_val - self_val) : (self_val + peer_val);
                }
            }
            v = next_v;
        }
        for (int lane = 0; lane < 32; ++lane) {
            const size_t off = blk_off + static_cast<size_t>(lane) * 4;
            for (int i = 0; i < 4; ++i) {
                y[off + static_cast<size_t>(i)] =
                    v[static_cast<size_t>(lane)][static_cast<size_t>(i)] * kMixerFwhtNorm128;
            }
        }
    }
}

// Reference iterative radix-2 FWHT-128 (standard CPU algorithm).
void fwht128_reference(const float* x, float* y, int n128) {
    for (int blk = 0; blk < n128; ++blk) {
        const size_t blk_off = static_cast<size_t>(blk) * 128;
        std::array<float, 128> buf{};
        std::memcpy(buf.data(), x + blk_off, 128 * sizeof(float));
        for (int len = 1; len < 128; len <<= 1) {
            for (int i = 0; i < 128; i += len * 2) {
                for (int j = 0; j < len; ++j) {
                    const float u = buf[static_cast<size_t>(i + j)];
                    const float w = buf[static_cast<size_t>(i + j + len)];
                    buf[static_cast<size_t>(i + j)]       = u + w;
                    buf[static_cast<size_t>(i + j + len)] = u - w;
                }
            }
        }
        for (int i = 0; i < 128; ++i) {
            y[blk_off + static_cast<size_t>(i)] = buf[static_cast<size_t>(i)] * kMixerFwhtNorm128;
        }
    }
}

void test_q4_mixers_fwht128_wave32() {
    // 2a. Verify normalization constant 1 / sqrt(128).
    CHECK_NEAR(static_cast<double>(kMixerFwhtNorm128), 1.0 / std::sqrt(128.0), 1e-8);

    // 2b. Build full 128x128 transform matrix H by transforming all 128 basis vectors e_k.
    std::vector<float> eye(128 * 128, 0.0f);
    for (int k = 0; k < 128; ++k) eye[static_cast<size_t>(k * 128 + k)] = 1.0f;

    std::vector<float> h_w32(128 * 128, 0.0f);
    std::vector<float> h_ref(128 * 128, 0.0f);
    fwht128_wave32_sim(eye.data(), h_w32.data(), 128);
    fwht128_reference(eye.data(), h_ref.data(), 128);

    // Bit-for-bit parity on all 128 basis vectors.
    CHECK(std::memcmp(h_w32.data(), h_ref.data(), h_w32.size() * sizeof(float)) == 0);

    // Symmetry (H == H^T) and orthogonality (H^T * H == I_128).
    double max_sym_err = 0.0;
    double max_ortho_err = 0.0;
    for (int i = 0; i < 128; ++i) {
        for (int j = 0; j < 128; ++j) {
            const double sym_diff = std::fabs(
                static_cast<double>(h_w32[static_cast<size_t>(i * 128 + j)]) -
                static_cast<double>(h_w32[static_cast<size_t>(j * 128 + i)]));
            if (sym_diff > max_sym_err) max_sym_err = sym_diff;

            double dot = 0.0;
            for (int k = 0; k < 128; ++k) {
                dot += static_cast<double>(h_w32[static_cast<size_t>(k * 128 + i)]) *
                       static_cast<double>(h_w32[static_cast<size_t>(k * 128 + j)]);
            }
            const double target = (i == j) ? 1.0 : 0.0;
            const double err = std::fabs(dot - target);
            if (err > max_ortho_err) max_ortho_err = err;
        }
    }
    CHECK(max_sym_err == 0.0);
    CHECK(max_ortho_err < 1e-6);

    // 2c. Multi-block exact parity, involution (H(H(x)) == x), and Parseval / inner-product
    //     preservation across mixer block counts (including n128 == 256 Wave32 boundary).
    XorShift32 rng(0xF1171280u);
    const int block_counts[] = {1, 16, 32, 64, 256};
    for (int n128 : block_counts) {
        const size_t total = static_cast<size_t>(n128) * 128;
        std::vector<float> a(total), b(total);
        for (size_t i = 0; i < total; ++i) {
            a[i] = rng.next_sym() * 3.5f;
            b[i] = rng.next_sym() * 2.25f;
        }
        std::vector<float> ya_w32(total), ya_ref(total), yb_w32(total), roundtrip(total);
        fwht128_wave32_sim(a.data(), ya_w32.data(), n128);
        fwht128_reference(a.data(), ya_ref.data(), n128);
        fwht128_wave32_sim(b.data(), yb_w32.data(), n128);
        fwht128_wave32_sim(ya_w32.data(), roundtrip.data(), n128);

        // Exact bit-for-bit parity vs reference FWHT-128.
        CHECK(std::memcmp(ya_w32.data(), ya_ref.data(), total * sizeof(float)) == 0);

        // Involution & Parseval energy / inner-product preservation per 128-element block.
        double max_inv_err = 0.0;
        double max_norm_err = 0.0;
        double max_ip_err = 0.0;
        for (int blk = 0; blk < n128; ++blk) {
            const size_t off = static_cast<size_t>(blk) * 128;
            double e_in = 0.0, e_out = 0.0, ip_in = 0.0, ip_out = 0.0;
            for (int i = 0; i < 128; ++i) {
                const double ai = static_cast<double>(a[off + static_cast<size_t>(i)]);
                const double bi = static_cast<double>(b[off + static_cast<size_t>(i)]);
                const double yai = static_cast<double>(ya_w32[off + static_cast<size_t>(i)]);
                const double ybi = static_cast<double>(yb_w32[off + static_cast<size_t>(i)]);
                const double rti = static_cast<double>(roundtrip[off + static_cast<size_t>(i)]);
                const double inv_err = std::fabs(rti - ai);
                if (inv_err > max_inv_err) max_inv_err = inv_err;
                e_in += ai * ai;
                e_out += yai * yai;
                ip_in += ai * bi;
                ip_out += yai * ybi;
            }
            const double norm_err = std::fabs(e_out - e_in) / std::max(1.0, e_in);
            const double ip_err = std::fabs(ip_out - ip_in) / std::max(1.0, std::sqrt(e_in));
            if (norm_err > max_norm_err) max_norm_err = norm_err;
            if (ip_err > max_ip_err) max_ip_err = ip_err;
        }
        CHECK(max_inv_err < 5e-6);
        CHECK(max_norm_err < 5e-6);
        CHECK(max_ip_err < 5e-6);
    }

    // 2d. Edge cases: 0-length block count no-op & NaN propagation parity
    {
        float dummy = 42.0f;
        fwht128_wave32_sim(nullptr, &dummy, 0);
        CHECK(dummy == 42.0f);

        std::vector<float> nan_in(128, 0.5f), nan_w32(128, 0.0f), nan_ref(128, 0.0f);
        nan_in[13] = std::numeric_limits<float>::quiet_NaN();
        fwht128_wave32_sim(nan_in.data(), nan_w32.data(), 1);
        fwht128_reference(nan_in.data(), nan_ref.data(), 1);
        for (size_t i = 0; i < 128; ++i) {
            CHECK(std::isnan(nan_w32[i]) && std::isnan(nan_ref[i]));
        }
    }

    std::printf("[PASS] 2. q4_mixers_fn.cu Wave32 FWHT-128 orthogonality & exact parity\n");
}

// ===========================================================================
// 3. q4_mtp.cu: fused hc_up_mix equivalence vs separate hc_down_act + w_up + hc_mix
// ===========================================================================

inline float silu_f32(float x) noexcept {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Reference separate pipeline from q4_mtp.cu (when STRATA_Q4_MTP_WAVE32 is OFF):
//   gpu::hc_down_act(t) -> L::gemv_f32(w_up, t) -> gpu::hc_mix(u, hn, xout)
void hc_up_mix_separate_ref(
    const float* w_up, const float* t_in, const float* hn,
    int n, int hc, int D, int hc_rank, float* xout) {
    const float inv_hc = 1.0f / static_cast<float>(hc);
    std::vector<float> t_act(static_cast<size_t>(n) * static_cast<size_t>(hc_rank));
    for (size_t i = 0; i < t_act.size(); ++i) {
        t_act[i] = silu_f32(t_in[i] * inv_hc);
    }
    const size_t hd = static_cast<size_t>(hc) * static_cast<size_t>(D);
    std::vector<float> u(static_cast<size_t>(n) * hd);
    for (int tok = 0; tok < n; ++tok) {
        const float* t_row = t_act.data() + static_cast<size_t>(tok) * static_cast<size_t>(hc_rank);
        float* u_row = u.data() + static_cast<size_t>(tok) * hd;
        for (size_t row = 0; row < hd; ++row) {
            const float* w_row = w_up + row * static_cast<size_t>(hc_rank);
            float acc = 0.0f;
            for (int r = 0; r < hc_rank; ++r) {
                acc += w_row[r] * t_row[r];
            }
            u_row[row] = acc;
        }
    }
    for (int tok = 0; tok < n; ++tok) {
        for (int d = 0; d < D; ++d) {
            float s = 0.0f;
            for (int c = 0; c < hc; ++c) {
                const size_t at = (static_cast<size_t>(tok) * static_cast<size_t>(hc) +
                                   static_cast<size_t>(c)) * static_cast<size_t>(D) +
                                  static_cast<size_t>(d);
                s += sigmoid_f32(u[at]) * hn[at];
            }
            xout[static_cast<size_t>(tok) * static_cast<size_t>(D) + static_cast<size_t>(d)] =
                s / static_cast<float>(hc);
        }
    }
}

// Exact host simulation of q4_mtp.cu::hc_up_mix_f32_w32_kernel (STRATA_Q4_MTP_WAVE32=1):
//   - Shared st[hc_rank] = silu(t_row[r] * inv_hc)
//   - 1 Wave32 per output feature d (8 Wave32s per 256-thread block)
//   - Lane-strided dot product (r = lane; r < hc_rank; r += 32)
//   - 5-stage Wave32 shfl_xor reduction (off = 16, 8, 4, 2, 1)
//   - Lane 0 accumulates mix += sigmoid(uv) * hn[tok_hd + row], writes mix * inv_hc
void hc_up_mix_fused_w32_sim(
    const float* w_up, const float* t_in, const float* hn,
    int n, int hc, int D, int hc_rank, float* xout) {
    if (n <= 0 || D <= 0) return;
    CHECK(hc > 0 && hc_rank > 0 && hc_rank <= 256);
    if (hc <= 0 || hc_rank <= 0 || hc_rank > 256) return;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int blocks_x = (D + 7) / 8;
    for (int tok = 0; tok < n; ++tok) {
        std::array<float, 256> st{};
        const float* t_row = t_in + static_cast<size_t>(tok) * static_cast<size_t>(hc_rank);
        for (int r = 0; r < hc_rank; ++r) {
            const float v = t_row[r] * inv_hc;
            st[static_cast<size_t>(r)] = v / (1.0f + std::exp(-v));
        }
        const size_t tok_hd = static_cast<size_t>(tok) * static_cast<size_t>(hc) *
                              static_cast<size_t>(D);
        for (int bx = 0; bx < blocks_x; ++bx) {
            for (int wid = 0; wid < 8; ++wid) {
                const int d = bx * 8 + wid;
                if (d >= D) continue;
                float mix = 0.0f;
                for (int c = 0; c < hc; ++c) {
                    const size_t row = static_cast<size_t>(c) * static_cast<size_t>(D) +
                                       static_cast<size_t>(d);
                    const float* w_row = w_up + row * static_cast<size_t>(hc_rank);
                    std::array<float, 32> uv{};
                    for (int lane = 0; lane < 32; ++lane) {
                        float acc = 0.0f;
                        for (int r = lane; r < hc_rank; r += 32) {
                            acc += w_row[r] * st[static_cast<size_t>(r)];
                        }
                        uv[static_cast<size_t>(lane)] = acc;
                    }
                    // mtp_warp32_reduce_sum (off = 16, 8, 4, 2, 1)
                    for (int off = 16; off >= 1; off >>= 1) {
                        std::array<float, 32> next_uv{};
                        for (int lane = 0; lane < 32; ++lane) {
                            next_uv[static_cast<size_t>(lane)] =
                                uv[static_cast<size_t>(lane)] +
                                uv[static_cast<size_t>(lane ^ off)];
                        }
                        uv = next_uv;
                    }
                    const float sig = 1.0f / (1.0f + std::exp(-uv[0]));
                    mix += sig * hn[tok_hd + row];
                }
                xout[static_cast<size_t>(tok) * static_cast<size_t>(D) +
                     static_cast<size_t>(d)] = mix * inv_hc;
            }
        }
    }
}

void test_q4_mtp_fused_hc_up_mix() {
    struct Case {
        int n;
        int hc;
        int D;
        int hc_rank;
        float scale;
    };
    const Case cases[] = {
        {1, 4, 2048, 256, 1.0f},   // Production Qwen4 MTP decode (N=1)
        {4, 4, 2048, 256, 1.0f},   // Production Qwen4 MTP speculative window (N=4)
        {2, 4,   37, 100, 1.5f},   // Non-multiple-of-8 D and non-power-of-two hc_rank
        {3, 2,   64,  64, 4.0f},   // High-magnitude activations (saturating silu/sigmoid)
        {2, 4,  128, 256, 0.0f},   // Exact zero inputs
    };

    // Also confirm 0 LDS bank conflicts on st[r] reads (r = lane + 32*k -> bank == lane).
    for (int iter = 0; iter < 8; ++iter) {
        std::array<int, 32> addrs{};
        for (int lane = 0; lane < 32; ++lane) {
            addrs[static_cast<size_t>(lane)] = iter * 32 + lane;
        }
        CHECK(max_bank_multiplicity(addrs) == 1);
    }

    XorShift32 rng(0x37B02048u);
    double global_max_err = 0.0;
    for (const Case& tc : cases) {
        const size_t hd = static_cast<size_t>(tc.hc) * static_cast<size_t>(tc.D);
        std::vector<float> w_up(hd * static_cast<size_t>(tc.hc_rank));
        std::vector<float> t_in(static_cast<size_t>(tc.n) * static_cast<size_t>(tc.hc_rank));
        std::vector<float> hn(static_cast<size_t>(tc.n) * hd);

        const float w_scale = 1.0f / std::sqrt(static_cast<float>(tc.hc_rank));
        for (float& v : w_up) v = rng.next_sym() * w_scale;
        for (float& v : t_in) v = rng.next_sym() * tc.scale * 2.0f;
        for (float& v : hn)   v = rng.next_sym() * 2.0f;

        std::vector<float> out_ref(static_cast<size_t>(tc.n) * static_cast<size_t>(tc.D), 0.0f);
        std::vector<float> out_w32(static_cast<size_t>(tc.n) * static_cast<size_t>(tc.D), 0.0f);

        hc_up_mix_separate_ref(w_up.data(), t_in.data(), hn.data(),
                               tc.n, tc.hc, tc.D, tc.hc_rank, out_ref.data());
        hc_up_mix_fused_w32_sim(w_up.data(), t_in.data(), hn.data(),
                                tc.n, tc.hc, tc.D, tc.hc_rank, out_w32.data());

        double max_abs_err = 0.0;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            CHECK(std::isfinite(out_ref[i]));
            CHECK(std::isfinite(out_w32[i]));
            const double err = std::fabs(static_cast<double>(out_w32[i]) -
                                         static_cast<double>(out_ref[i]));
            if (err > max_abs_err) max_abs_err = err;
        }
        if (max_abs_err > global_max_err) global_max_err = max_abs_err;
        CHECK(max_abs_err < 1e-5);
    }

    // 0-length edge case: n == 0 and D == 0 must be safe no-ops
    {
        float sentinel = -123.0f;
        hc_up_mix_fused_w32_sim(nullptr, nullptr, nullptr, 0, 4, 2048, 256, &sentinel);
        hc_up_mix_fused_w32_sim(nullptr, nullptr, nullptr, 1, 4, 0, 256, &sentinel);
        CHECK(sentinel == -123.0f);
    }

    std::printf("[PASS] 3. q4_mtp.cu fused hc_up_mix equivalence (max_abs_err=%.3e < 1e-5)\n",
                global_max_err);
}

// ===========================================================================
// 4. Default-OFF opt-in env flag checks (Wave X8/X9/X10)
// ===========================================================================

// Exact parser matching q4_hc.cu / q4_mixers_fn.cu / q4_mtp.cu:
//   e != nullptr && e[0] == '1' && e[1] == '\0'
inline bool wave32_opt_in_parse(const char* e) noexcept {
    return e != nullptr && e[0] == '1' && e[1] == '\0';
}

inline bool wave32_env_enabled(const char* name) noexcept {
    return wave32_opt_in_parse(std::getenv(name));
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void test_wave32_env_flags_default_off() {
    const char* kFlags[] = {
        "STRATA_Q4_HC_WAVE32_FUSE",
        "STRATA_Q4_MIXERS_WAVE32",
        "STRATA_Q4_MTP_WAVE32",
        "STRATA_RDNA3_Q6K_HEAD_W32",
        "STRATA_Q4_SPEC_WAVE32",
    };

    // Strict value parser truth table.
    CHECK(!wave32_opt_in_parse(nullptr));
    CHECK(!wave32_opt_in_parse(""));
    CHECK(!wave32_opt_in_parse("0"));
    CHECK(!wave32_opt_in_parse("false"));
    CHECK(!wave32_opt_in_parse("true"));
    CHECK(!wave32_opt_in_parse("yes"));
    CHECK(!wave32_opt_in_parse("10"));
    CHECK(!wave32_opt_in_parse("1 "));
    CHECK(!wave32_opt_in_parse(" 1"));
    CHECK(wave32_opt_in_parse("1"));

    for (const char* flag : kFlags) {
        const char* orig_ptr = std::getenv(flag);
        const bool had_orig = (orig_ptr != nullptr);
        const std::string orig_val = had_orig ? std::string(orig_ptr) : std::string();

        // Always unset before asserting default-OFF so running inside a --tuned shell never flakes.
        set_env_var(flag, nullptr);
        CHECK(!wave32_env_enabled(flag));

        // Non-"1" values -> OFF.
        set_env_var(flag, "");
        CHECK(!wave32_env_enabled(flag));
        set_env_var(flag, "0");
        CHECK(!wave32_env_enabled(flag));
        set_env_var(flag, "true");
        CHECK(!wave32_env_enabled(flag));
        set_env_var(flag, "11");
        CHECK(!wave32_env_enabled(flag));

        // Exact "1" -> ON.
        set_env_var(flag, "1");
        CHECK(wave32_env_enabled(flag));

        // Restore original environment and verify restoration matches original state.
        set_env_var(flag, had_orig ? orig_val.c_str() : nullptr);
        const bool expected_restored = had_orig && wave32_opt_in_parse(orig_val.c_str());
        CHECK(wave32_env_enabled(flag) == expected_restored);
    }

    std::printf("[PASS] 4. Default-OFF env flag checks (all 5 Wave X8/X9/X10 flags)\n");
}

}  // namespace

int main() {
    test_q4_hc_lds_swizzle();
    test_q4_mixers_fwht128_wave32();
    test_q4_mtp_fused_hc_up_mix();
    test_wave32_env_flags_default_off();

    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d / %d checks failed\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL PASS (%d checks, 0 failures)\n", g_checks);
    return 0;
}
