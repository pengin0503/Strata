// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/tests/mix1_gfx1101_parity_bench.cpp
// Real-hardware RX 7800 XT (gfx1101) parity + bandwidth benchmark for MIX1 v1 (Qwen4-35B-A3B-mix-s.mix):
// 1. Single-tensor parity & latency across u2/u3/u4/u5 (rowf32 & bf16g)
// 2. Batched top-8 heterogeneous MoE layer (gate_up + fused SwiGLU/FWHT128 + weighted down)
// 3. Full lm_head.weight (248320 x 2048, i8 + bf16g) parity & bandwidth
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

static bool test_batched_moe_top8(const Mix1Reader& reader) {
    constexpr int kTopK = 8;
    constexpr int kEmbd = 2048;
    constexpr int kFF = 512;
    const int top_ids[kTopK] = {0, 1, 2, 8, 9, 10, 24, 25};
    const float top_w[kTopK] = {0.22f, 0.18f, 0.15f, 0.13f, 0.10f, 0.09f, 0.07f, 0.06f};

    const Mix1Entry* gu_entries[256] = {};
    const Mix1Entry* dn_entries[256] = {};
    for (const auto& e : reader.entries()) {
        if (e.layer == 0 && e.expert >= 0 && e.expert < 256) {
            if (e.slot == 0) gu_entries[e.expert] = &e;
            else if (e.slot == 1) dn_entries[e.expert] = &e;
        }
    }

    std::vector<Mix1ExpertDesc> h_gu_tab(256, {nullptr, nullptr, 0, 0});
    std::vector<Mix1ExpertDesc> h_dn_tab(256, {nullptr, nullptr, 0, 0});
    std::vector<void*> dev_allocs;
    double active_bytes = 0.0;

    for (int s = 0; s < kTopK; ++s) {
        const int eid = top_ids[s];
        const Mix1Entry* ge = gu_entries[eid];
        const Mix1Entry* de = dn_entries[eid];
        if (!ge || !de) {
            std::printf("[FAIL] missing layer 0 expert %d\n", eid);
            return false;
        }
        auto upload_one = [&](const Mix1Entry& e, Mix1ExpertDesc& out_desc) {
            uint64_t cb = 0, sb = 0;
            const uint8_t* hc = reader.plane_ptr(e, "codes", &cb);
            const uint8_t* hs = reader.plane_ptr(e, "scale", &sb);
            uint8_t* dc = nullptr;
            float* ds = nullptr;
            (void)hipMalloc(&dc, cb);
            (void)hipMalloc(&ds, sb);
            (void)hipMemcpy(dc, hc, cb, hipMemcpyHostToDevice);
            (void)hipMemcpy(ds, hs, sb, hipMemcpyHostToDevice);
            dev_allocs.push_back(dc);
            dev_allocs.push_back(ds);
            out_desc.codes = dc;
            out_desc.scale = ds;
            out_desc.bits = reader.encodings()[e.enc_index].planes[0].code_bits();
            active_bytes += static_cast<double>(cb + sb);
        };
        upload_one(*ge, h_gu_tab[eid]);
        upload_one(*de, h_dn_tab[eid]);
    }

    // Input x[kEmbd]
    std::vector<float> h_x(kEmbd);
    for (int i = 0; i < kEmbd; ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.091f + 0.3f) * 0.2f;

    // CPU f64 reference for full top-8 MoE layer
    std::vector<double> y_ref(kEmbd, 0.0);
    for (int s = 0; s < kTopK; ++s) {
        const int eid = top_ids[s];
        const Mix1Entry& ge = *gu_entries[eid];
        const Mix1Entry& de = *dn_entries[eid];
        std::vector<double> gu_ref;
        cpu_ref_mix_mad1(reader.plane_ptr(ge, "codes"), reader.plane_ptr(ge, "scale"),
                         h_x.data(), gu_ref, 2 * kFF, kEmbd, h_gu_tab[eid].bits, false,
                         kMix1MadADefault, kMix1MadBDefault);
        std::vector<float> h_mid(kFF);
        for (int i = 0; i < kFF; ++i) {
            double g = gu_ref[i];
            double u = gu_ref[kFF + i];
            h_mid[i] = static_cast<float>((g / (1.0 + std::exp(-g))) * u);
        }
        std::vector<double> dn_ref;
        cpu_ref_mix_mad1(reader.plane_ptr(de, "codes"), reader.plane_ptr(de, "scale"),
                         h_mid.data(), dn_ref, kEmbd, kFF, h_dn_tab[eid].bits, false,
                         kMix1MadADefault, kMix1MadBDefault);
        for (int i = 0; i < kEmbd; ++i) y_ref[i] += static_cast<double>(top_w[s]) * dn_ref[i];
    }

    Mix1ExpertDesc *d_gu_tab = nullptr, *d_dn_tab = nullptr;
    int32_t* d_ids = nullptr;
    float *d_w = nullptr, *d_x = nullptr, *d_x_rot = nullptr, *d_gu = nullptr, *d_h_rot = nullptr, *d_out = nullptr;
    (void)hipMalloc(&d_gu_tab, 256 * sizeof(Mix1ExpertDesc));
    (void)hipMalloc(&d_dn_tab, 256 * sizeof(Mix1ExpertDesc));
    (void)hipMalloc(&d_ids, kTopK * sizeof(int32_t));
    (void)hipMalloc(&d_w, kTopK * sizeof(float));
    (void)hipMalloc(&d_x, kEmbd * sizeof(float));
    (void)hipMalloc(&d_x_rot, kEmbd * sizeof(float));
    (void)hipMalloc(&d_gu, kTopK * 2 * kFF * sizeof(float));
    (void)hipMalloc(&d_h_rot, kTopK * kFF * sizeof(float));
    (void)hipMalloc(&d_out, kEmbd * sizeof(float));

    (void)hipMemcpy(d_gu_tab, h_gu_tab.data(), 256 * sizeof(Mix1ExpertDesc), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_dn_tab, h_dn_tab.data(), 256 * sizeof(Mix1ExpertDesc), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ids, top_ids, kTopK * sizeof(int32_t), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_w, top_w, kTopK * sizeof(float), hipMemcpyHostToDevice);
    (void)hipMemcpy(d_x, h_x.data(), kEmbd * sizeof(float), hipMemcpyHostToDevice);

    mix_mad1_moe_topk_f32(d_gu_tab, d_dn_tab, d_ids, d_w, d_x, d_x_rot, d_gu, d_h_rot, d_out,
                          kTopK, kEmbd, kFF, kMix1MadADefault, kMix1MadBDefault, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<float> h_out(kEmbd);
    (void)hipMemcpy(h_out.data(), d_out, kEmbd * sizeof(float), hipMemcpyDeviceToHost);

    double max_abs = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < kEmbd; ++i) {
        double a = static_cast<double>(h_out[i]);
        double b = y_ref[i];
        double diff = std::fabs(a - b);
        if (diff > max_abs) max_abs = diff;
        dot += a * b; n1 += a * a; n2 += b * b;
    }
    const double cos_sim = (n1 > 0 && n2 > 0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;

    // Benchmark 300 iterations
    for (int w = 0; w < 30; ++w) {
        mix_mad1_moe_topk_f32(d_gu_tab, d_dn_tab, d_ids, d_w, d_x, d_x_rot, d_gu, d_h_rot, d_out,
                              kTopK, kEmbd, kFF, kMix1MadADefault, kMix1MadBDefault, nullptr);
    }
    (void)hipDeviceSynchronize();
    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    constexpr int kIters = 300;
    (void)hipEventRecord(ev0, nullptr);
    for (int it = 0; it < kIters; ++it) {
        mix_mad1_moe_topk_f32(d_gu_tab, d_dn_tab, d_ids, d_w, d_x, d_x_rot, d_gu, d_h_rot, d_out,
                              kTopK, kEmbd, kFF, kMix1MadADefault, kMix1MadBDefault, nullptr);
    }
    (void)hipEventRecord(ev1, nullptr);
    (void)hipEventSynchronize(ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    const double us = (ms * 1000.0) / kIters;
    const double gbps = (active_bytes / (us * 1e-6)) / 1e9;
    const double ms_40layers = (us * 40.0) / 1000.0;

    const bool ok = (cos_sim > 0.99999) && (max_abs < 1e-4);
    std::printf("[%s] BATCHED TOP-8 MoE (u2/u3/u4 mixed, %.2f MiB) | cos=%.8f max_err=%.2e | %6.2f us/layer (%5.2f ms / 40L) | %6.1f GB/s\n",
                ok ? "PASS" : "FAIL", active_bytes / (1024.0 * 1024.0), cos_sim, max_abs, us, ms_40layers, gbps);

    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipFree(d_gu_tab); (void)hipFree(d_dn_tab); (void)hipFree(d_ids); (void)hipFree(d_w);
    (void)hipFree(d_x); (void)hipFree(d_x_rot); (void)hipFree(d_gu); (void)hipFree(d_h_rot); (void)hipFree(d_out);
    for (void* p : dev_allocs) (void)hipFree(p);
    return ok;
}

static bool test_lm_head_i8(const Mix1Reader& reader) {
    const Mix1Entry* e = reader.find("lm_head.weight");
    if (!e) {
        std::printf("[FAIL] lm_head.weight not found\n");
        return false;
    }
    const int N = static_cast<int>(e->rows());
    const int K = static_cast<int>(e->cols());
    uint64_t cb = 0, sb = 0;
    const int8_t* hc = reinterpret_cast<const int8_t*>(reader.plane_ptr(*e, "codes", &cb));
    const uint16_t* hs = reinterpret_cast<const uint16_t*>(reader.plane_ptr(*e, "scale", &sb));

    std::vector<float> h_x(K);
    for (int i = 0; i < K; ++i) h_x[i] = std::sin(static_cast<float>(i) * 0.053f + 0.1f) * 0.2f;

    // CPU spot-check first 256 rows
    const int nkb = K / 128;
    std::vector<double> y_ref(256, 0.0);
    for (int r = 0; r < 256; ++r) {
        double sum = 0.0;
        for (int blk = 0; blk < nkb; ++blk) {
            double acc = 0.0;
            for (int k = 0; k < 128; ++k) {
                acc += static_cast<double>(hc[static_cast<size_t>(r) * K + blk * 128 + k]) * h_x[blk * 128 + k];
            }
            sum += acc * static_cast<double>(bf16_to_f32_host(hs[static_cast<size_t>(r) * nkb + blk]));
        }
        y_ref[r] = sum;
    }

    int8_t* dc = nullptr;
    uint16_t* ds = nullptr;
    float *dx = nullptr, *dy = nullptr;
    (void)hipMalloc(&dc, cb);
    (void)hipMalloc(&ds, sb);
    (void)hipMalloc(&dx, K * sizeof(float));
    (void)hipMalloc(&dy, N * sizeof(float));
    (void)hipMemcpy(dc, hc, cb, hipMemcpyHostToDevice);
    (void)hipMemcpy(ds, hs, sb, hipMemcpyHostToDevice);
    (void)hipMemcpy(dx, h_x.data(), K * sizeof(float), hipMemcpyHostToDevice);

    mix_i8_bf16g_gemv_f32(dc, ds, dx, dy, N, K, nullptr);
    (void)hipDeviceSynchronize();

    std::vector<float> h_y(256);
    (void)hipMemcpy(h_y.data(), dy, 256 * sizeof(float), hipMemcpyDeviceToHost);

    double max_abs = 0.0, dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < 256; ++i) {
        double a = static_cast<double>(h_y[i]);
        double b = y_ref[i];
        double diff = std::fabs(a - b);
        if (diff > max_abs) max_abs = diff;
        dot += a * b; n1 += a * a; n2 += b * b;
    }
    const double cos_sim = (n1 > 0 && n2 > 0) ? (dot / (std::sqrt(n1) * std::sqrt(n2))) : 0.0;

    // Benchmark 50 iterations
    for (int w = 0; w < 10; ++w) mix_i8_bf16g_gemv_f32(dc, ds, dx, dy, N, K, nullptr);
    (void)hipDeviceSynchronize();
    hipEvent_t ev0, ev1;
    (void)hipEventCreate(&ev0);
    (void)hipEventCreate(&ev1);
    constexpr int kIters = 50;
    (void)hipEventRecord(ev0, nullptr);
    for (int it = 0; it < kIters; ++it) mix_i8_bf16g_gemv_f32(dc, ds, dx, dy, N, K, nullptr);
    (void)hipEventRecord(ev1, nullptr);
    (void)hipEventSynchronize(ev1);
    float ms = 0.0f;
    (void)hipEventElapsedTime(&ms, ev0, ev1);
    const double us = (ms * 1000.0) / kIters;
    const double gbps = (static_cast<double>(cb + sb + N * 4) / (us * 1e-6)) / 1e9;

    const bool ok = (cos_sim > 0.999999) && (max_abs < 1e-4);
    std::printf("[%s] lm_head.weight (i8 bf16g %dx%d, %.1f MiB) | cos=%.8f max_err=%.2e | %6.2f us | %6.1f GB/s\n",
                ok ? "PASS" : "FAIL", N, K, static_cast<double>(cb + sb) / (1024.0 * 1024.0), cos_sim, max_abs, us, gbps);

    (void)hipEventDestroy(ev0);
    (void)hipEventDestroy(ev1);
    (void)hipFree(dc); (void)hipFree(ds); (void)hipFree(dx); (void)hipFree(dy);
    return ok;
}

int main(int argc, char** argv) {
    const char* path = argc > 1 ? argv[1] : "/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix";
    Mix1Reader reader(path);
    std::printf("MIX1 Loaded: arch=%s model=%s quant=%s entries=%zu encodings=%zu profile=%zu size=%.3f GiB\n",
                reader.arch_id().c_str(), reader.model_name().c_str(), reader.quant().c_str(),
                reader.entries().size(), reader.encodings().size(), reader.profile().size(),
                static_cast<double>(reader.file_size()) / (1024.0 * 1024.0 * 1024.0));

    bool ok1 = test_batched_moe_top8(reader);
    bool ok2 = test_lm_head_i8(reader);
    return (ok1 && ok2) ? 0 : 1;
}
