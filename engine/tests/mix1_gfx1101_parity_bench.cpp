// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/tests/mix1_gfx1101_parity_bench.cpp
// Real-hardware RX 7800 XT (gfx1101) parity + bandwidth benchmark for MIX1 v1 (Qwen4-35B-A3B-mix-s.mix).
#include "strata/artifact/mix1_reader.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::artifact;
using namespace strata::kernels;

static float bf16_to_f32_host(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static void fwht128_ref_f64(const float* x, std::vector<double>& out, int K) {
    out.resize(K);
    for (int i = 0; i < K; ++i) out[i] = static_cast<double>(x[i]);
    for (int blk = 0; blk < K; blk += 128) {
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += 2 * h) {
                for (int j = 0; j < h; ++j) {
                    double a = out[blk + i + j];
                    double b = out[blk + i + j + h];
                    out[blk + i + j] = a + b;
                    out[blk + i + j + h] = a - b;
                }
            }
        }
    }
}

static void cpu_ref_mix_mad1(
    const uint8_t* codes,
    const void* scale_ptr,
    const float* x,
    std::vector<double>& y_ref,
    int N,
    int K,
    int bits,
    bool group_bf16,
    uint32_t mad_a,
    uint32_t mad_b) {
    std::vector<double> x_rot;
    fwht128_ref_f64(x, x_rot, K);

    const size_t row_bytes = (static_cast<size_t>(K) * bits + 7u) / 8u;
    const int span = (12 + bits - 1) / bits;
    const uint32_t cmask = (1u << bits) - 1u;

    auto get_code = [&](int r, int k) -> uint32_t {
        const size_t bit_pos = static_cast<size_t>(k) * bits;
        const size_t bo = bit_pos >> 3;
        const uint32_t bs = static_cast<uint32_t>(bit_pos & 7u);
        const uint8_t* rp = codes + static_cast<size_t>(r) * row_bytes;
        uint32_t w = static_cast<uint32_t>(rp[bo]);
        if (bo + 1 < row_bytes) w |= static_cast<uint32_t>(rp[bo + 1]) << 8;
        return (w >> bs) & cmask;
    };

    y_ref.assign(N, 0.0);
    const int nkb = K / 128;
    const float* f32s = group_bf16 ? nullptr : static_cast<const float*>(scale_ptr);
    const uint16_t* bf16s = group_bf16 ? static_cast<const uint16_t*>(scale_ptr) : nullptr;

    for (int run = 0; run < N; run += 256) {
        for (int r = 0; r < 256; ++r) {
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                uint32_t st = 0;
                for (int m = 0; m < span; ++m) {
                    const int src_r = run + ((r - m + 256) & 255);
                    st |= get_code(src_r, k) << (m * bits);
                }
                st &= 0xFFFu;
                const uint32_t p = (st & 0xFFFFFFu) * (mad_a & 0xFFFFFFu) + mad_b;
                const uint32_t mm = p & 0x3F3F3F3Fu;
                const int q = static_cast<int>((mm & 0xFFu) + ((mm >> 8) & 0xFFu) + ((mm >> 16) & 0xFFu) + (mm >> 24)) - 126;
                const double sc = group_bf16
                                      ? static_cast<double>(bf16_to_f32_host(bf16s[static_cast<size_t>(run + r) * nkb + (k / 128)]))
                                      : static_cast<double>(f32s[run + r]);
                acc += static_cast<double>(q) * sc * x_rot[k];
            }
            y_ref[run + r] = acc;
        }
    }
}

static bool test_and_bench_entry(const Mix1Reader& reader, const Mix1Entry& e) {
    const auto& enc = reader.encodings()[e.enc_index];
    const int N = static_cast<int>(e.rows());
    const int K = static_cast<int>(e.cols());
    const int bits = enc.planes[0].code_bits();
    const int sc_idx = enc.find_plane("scale");
    const bool group_bf16 = enc.planes[sc_idx].is_bf16();

    uint64_t code_bytes = 0, sc_bytes = 0, ab_bytes = 0;
    const uint8_t* h_codes = reader.plane_ptr(e, "codes", &code_bytes);
    const uint8_t* h_scale = reader.plane_ptr(e, "scale", &sc_bytes);
    const uint8_t* h_ab = reader.plane_ptr(e, "trellis.madg", &ab_bytes);

    uint32_t mad_a = kMix1MadADefault, mad_b = kMix1MadBDefault;
    if (h_ab && ab_bytes >= 8) {
        std::memcpy(&mad_a, h_ab, 4);
        std::memcpy(&mad_b, h_ab + 4, 4);
    }

    // Deterministic pseudo-random input vector x[K]
    std::vector<float> h_x(K);
    for (int i = 0; i < K; ++i) {
        h_x[i] = std::sin(static_cast<float>(i) * 0.137f + 0.5f) * 0.25f;
    }

    // CPU f64 reference
    std::vector<double> y_ref;
    cpu_ref_mix_mad1(h_codes, h_scale, h_x.data(), y_ref, N, K, bits, group_bf16, mad_a, mad_b);

    // GPU buffers
    uint8_t *d_codes = nullptr, *d_scale = nullptr;
    float *d_x = nullptr, *d_x_rot = nullptr, *d_y = nullptr;
    (void)hipMalloc(&d_codes, code_bytes);
    (void)hipMalloc(&d_scale, sc_bytes);
    (void)hipMalloc(&d_x, K * sizeof(float));
    (void)hipMalloc(&d_x_rot, K * sizeof(float));
    (void)hipMalloc(&d_y, N * sizeof(float));

    (void)hipMemcpy(d_codes, h_codes, code_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_scale, h_scale, sc_bytes, hipMemcpyHostToDevice);
    (void)hipMemcpy(d_x, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemset(d_y, 0, N * sizeof(float));

    mix_fwht128_f32(d_x, d_x_rot, K, nullptr);
    mix_mad1_gemv_f32(d_codes, d_scale, d_x_rot, d_y, N, K, bits, group_bf16, mad_a, mad_b, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<float> h_y(N);
    (void)hipMemcpy(h_y.data(), d_y, N * sizeof(float), hipMemcpyDeviceToHost);

    double max_abs = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < N; ++i) {
        double a = static_cast<double>(h_y[i]);
        double b = y_ref[i];
        double diff = std::fabs(a - b);
        if (diff > max_abs) max_abs = diff;
        dot += a * b;
        n1 += a * a;
        n2 += b * b;
    }
    const double cos_sim = (n1 > 0 && n2 > 0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;

    // Benchmark 200 iterations on RX 7800 XT (v2 writes y[row] directly; no hipMemset needed)
    for (int w = 0; w < 20; ++w) {
        mix_mad1_gemv_f32(d_codes, d_scale, d_x_rot, d_y, N, K, bits, group_bf16, mad_a, mad_b, nullptr);
    }
    (void)hipDeviceSynchronize();

    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    constexpr int kIters = 200;
    (void)hipEventRecord(ev0, nullptr);
    for (int it = 0; it < kIters; ++it) {
        mix_mad1_gemv_f32(d_codes, d_scale, d_x_rot, d_y, N, K, bits, group_bf16, mad_a, mad_b, nullptr);
    }
    (void)hipEventRecord(ev1, nullptr);
    (void)hipEventSynchronize(ev1);

    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    const double us = (ms * 1000.0) / kIters;
    const double bytes_moved = static_cast<double>(code_bytes + sc_bytes + K * 4 + N * 4);
    const double gbps = (bytes_moved / (us * 1e-6)) / 1e9;

    const bool ok = (cos_sim > 0.99999) && (max_abs < 1e-3);
    std::printf("[%s] %-38s u%d %-6s %4dx%-4d | cos=%.8f max_err=%.2e | %6.2f us | %6.1f GB/s\n",
                ok ? "PASS" : "FAIL", e.name.c_str(), bits, group_bf16 ? "bf16g" : "rowf32",
                N, K, cos_sim, max_abs, us, gbps);

    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipFree(d_codes);
    (void)hipFree(d_scale);
    (void)hipFree(d_x);
    (void)hipFree(d_x_rot);
    (void)hipFree(d_y);
    return ok;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix";
    Mix1Reader reader(path);
    std::printf("MIX1 Loaded: arch=%s model=%s quant=%s entries=%zu encodings=%zu profile=%zu size=%.3f GiB\n",
                reader.arch_id().c_str(), reader.model_name().c_str(), reader.quant().c_str(),
                reader.entries().size(), reader.encodings().size(), reader.profile().size(),
                static_cast<double>(reader.file_size()) / (1024.0 * 1024.0 * 1024.0));

    // Find one representative tensor for each mix.mad1 bit-width: u2, u3, u4 (MoE gate_up & down), u5 (dense)
    bool seen_u[6][2] = {};
    bool all_ok = true;
    for (const auto& e : reader.entries()) {
        const auto& enc = reader.encodings()[e.enc_index];
        if (enc.scheme != "mix.mad1" || enc.transform != "fwht128") continue;
        const int bits = enc.planes[0].code_bits();
        const int slot_kind = (e.slot == 1) ? 1 : 0;  // 0=gate_up or dense, 1=down
        if (bits >= 2 && bits <= 5 && !seen_u[bits][slot_kind]) {
            seen_u[bits][slot_kind] = true;
            if (!test_and_bench_entry(reader, e)) all_ok = false;
        }
    }
    return all_ok ? 0 : 1;
}
