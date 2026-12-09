// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_main.cpp
// End-to-end native RX 7800 XT (gfx1101) text generator for MIX1 v1 Qwen4-35B-A3B-mix-s.mix
// + Qwen4-35B-A3B-PLE-IQ4_NL.gguf, reusing q4lite's compiled GDN/QSA/HC/Router/PLE kernels.

#include "strata/core/mix1_gpu_model.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_glue.hpp"
#include "q4_router.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

void read_vmstat_swap(uint64_t& pswpin, uint64_t& pswpout) {
    pswpin = 0;
    pswpout = 0;
    std::ifstream f("/proc/vmstat");
    std::string k;
    uint64_t v = 0;
    while (f >> k >> v) {
        if (k == "pswpin") pswpin = v;
        else if (k == "pswpout") pswpout = v;
    }
}

// GPT-2 / Qwen byte-level BPE unicode codepoint -> raw byte decoder.
struct BpeByteDecoder {
    std::unordered_map<uint32_t, uint8_t> u2b;
    BpeByteDecoder() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            u2b[static_cast<uint32_t>(cs[i])] = static_cast<uint8_t>(bs[i]);
        }
    }

    std::string decode_token(const std::string& tok) const {
        std::string out;
        out.reserve(tok.size());
        size_t i = 0;
        while (i < tok.size()) {
            uint32_t cp = 0;
            const uint8_t c0 = static_cast<uint8_t>(tok[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < tok.size()) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < tok.size()) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < tok.size()) {
                cp = ((c0 & 0x07u) << 18) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 2]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 3]) & 0x3Fu);
                i += 4;
            } else {
                out.push_back(static_cast<char>(c0));
                i += 1;
                continue;
            }
            auto it = u2b.find(cp);
            if (it != u2b.end()) {
                out.push_back(static_cast<char>(it->second));
            } else {
                // Pass through literal UTF-8 bytes
                out.append(tok.substr(i - 1, 1));
            }
        }
        return out;
    }
};

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<int32_t>(std::stoi(tok)));
    }
    return out;
}

struct MixRuntime {
    static constexpr int kLayers = 40;
    static constexpr int kD = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHD = kHc * kD;  // 8192
    static constexpr int kHcRank = 256;
    static constexpr int kNExp = 256;
    static constexpr int kTopK = 8;
    static constexpr int kIMoe = 512;
    static constexpr int kIShared = 512;
    static constexpr int kV = 248320;
    static constexpr int kPleDim = 2048;
    static constexpr int kPleConvK = 4;
    static constexpr int kNgram = 3;
    static constexpr float kEps = 1e-6f;

    strata::core::Mix1GpuModel model;
    std::unique_ptr<strata::kernels::PleTable> ple_table;
    strata::q4lite::PleHash ple_hash;
    int32_t ple_ctx[2] = {248044, 248044};
    bool has_ple = false;

    strata::q4lite::GdnShape gdn_shape{};
    strata::q4lite::AttnShape attn_shape{};
    int max_ctx = 4096;

    // Mixer states & scratch
    uint8_t* d_gdn_state_buf = nullptr;
    uint8_t* d_gdn_scratch_buf = nullptr;
    uint8_t* d_attn_state_buf = nullptr;
    uint8_t* d_attn_scratch_buf = nullptr;
    strata::q4lite::GdnState gdn_states[kLayers];
    strata::q4lite::GdnScratch gdn_scratch{};
    strata::q4lite::AttnState attn_states[kLayers];
    strata::q4lite::AttnScratch attn_scratch{};

    // Per-step activations (N = 1)
    float* d_embed = nullptr;    // [D]
    float* d_h = nullptr;        // [HD]
    float* d_hn = nullptr;       // [HD]
    float* d_t = nullptr;        // [hc_rank]
    float* d_u = nullptr;        // [HD]
    float* d_raw = nullptr;      // [hc]
    float* d_x = nullptr;        // [D]
    float* d_xr = nullptr;       // [D]
    float* d_y = nullptr;        // [D]
    float* d_qkv = nullptr;      // [8192]
    float* d_z = nullptr;        // [4096]
    float* d_a = nullptr;        // [32]
    float* d_b = nullptr;        // [32]
    float* d_mix_out = nullptr;  // [4096]
    float* d_mix_rot = nullptr;  // [4096]
    float* d_k = nullptr;        // [512]
    float* d_v = nullptr;        // [512]
    float* d_ixqk = nullptr;     // [640]
    float* d_rlog = nullptr;     // [256]
    float* d_rw = nullptr;       // [8]
    float* d_sg = nullptr;       // [1]
    int* d_ridx = nullptr;       // [8]
    unsigned int* d_rctr = nullptr;  // [1]
    float* d_gu = nullptr;       // [8 * 1024]
    float* d_hrot = nullptr;     // [8 * 512]
    float* d_moe_out = nullptr;  // [D]
    float* d_sh_g = nullptr;     // [512]
    float* d_sh_u = nullptr;     // [512]
    float* d_sh_a = nullptr;     // [512]
    float* d_sh_ar = nullptr;    // [512]
    float* d_sh_y = nullptr;     // [D]
    float* d_logits = nullptr;   // [V]
    int* d_argmax = nullptr;     // [1]

    // PLE device buffers
    float* d_ple_emb = nullptr;  // [2048]
    float* d_ple_key = nullptr;  // [8192]
    float* d_ple_kn = nullptr;   // [8192]
    float* d_ple_qn = nullptr;   // [8192]
    float* d_ple_val = nullptr;  // [2048]
    float* d_ple_gv = nullptr;   // [8192]
    float* d_ple_gvn = nullptr;  // [8192]
    float* d_ple_hist = nullptr; // [8192 * 9]
    float* d_ple_tmp = nullptr;  // [8192 * 9]

    float* h_embed_pinned = nullptr;
    float* h_ple_pinned = nullptr;
    int* h_argmax_pinned = nullptr;

    hipStream_t stream = nullptr;
    int pos = 0;

    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib) {
        max_ctx = ((ctx_len + 3) / 4) * 4;
        check_hip(hipStreamCreate(&stream), "hipStreamCreate");

        // Reserve enough VRAM for GDN/QSA states + KV cache + activations
        model.load(mix_path, cap_mib, /*kv_reserve_mib=*/1024);

        if (!ple_path.empty()) {
            std::string err;
            ple_table = std::make_unique<strata::kernels::PleTable>();
            if (!ple_table->open(ple_path, err)) {
                std::fprintf(stderr, "ERROR: PleTable::open(%s): %s\n", ple_path.c_str(), err.c_str());
                std::exit(1);
            }
            if (model.ple_mult().size() == 3 && model.ple_offsets().size() == 16 && model.ple_vocabs().size() == 16) {
                ple_hash.ngram = 3;
                ple_hash.heads_per = 8;
                ple_hash.n_heads = 16;
                ple_hash.eos = 248044;
                ple_hash.mult = model.ple_mult();
                ple_hash.offset = model.ple_offsets();
                ple_hash.vocab = model.ple_vocabs();
                ple_hash.total_rows = 0;
                for (uint64_t v : ple_hash.vocab) ple_hash.total_rows += v;
            } else {
                ple_hash.init(3, 8, 10000000, kV, 1234, 0, 248044);
            }
            has_ple = true;
            std::printf("PLE LOADED: %s (format=%s, total_rows=%llu)\n",
                        ple_path.c_str(), ple_table->format(),
                        static_cast<unsigned long long>(ple_hash.total_rows));
        }

        // Init RoPE global table
        std::string err;
        if (!strata::q4lite::attn_global_init(attn_shape, max_ctx, err)) {
            std::fprintf(stderr, "ERROR: attn_global_init: %s\n", err.c_str());
            std::exit(1);
        }

        // Allocate GDN states (30 layers) and scratch
        const size_t g_sb = strata::q4lite::gdn_state_bytes(gdn_shape);
        const size_t g_hb = strata::q4lite::gdn_hist_bytes(gdn_shape);
        const size_t g_stride = ((g_sb + g_hb + 255) / 256) * 256;
        check_hip(hipMalloc(&d_gdn_state_buf, g_stride * 30), "gdn_states");
        check_hip(hipMemset(d_gdn_state_buf, 0, g_stride * 30), "gdn_states memset");
        int g_idx = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (!model.layers()[l].is_qsa) {
                uint8_t* base = d_gdn_state_buf + static_cast<size_t>(g_idx++) * g_stride;
                gdn_states[l].S = reinterpret_cast<float*>(base);
                gdn_states[l].hist = reinterpret_cast<float*>(base + g_sb);
                strata::q4lite::gdn_state_reset(gdn_shape, gdn_states[l], stream);
            }
        }
        const size_t g_scb = strata::q4lite::gdn_scratch_bytes(gdn_shape, 1);
        check_hip(hipMalloc(&d_gdn_scratch_buf, g_scb), "gdn_scratch");
        strata::q4lite::gdn_scratch_assign(gdn_shape, 1, d_gdn_scratch_buf, gdn_scratch);

        // Allocate QSA attention states (10 layers) and scratch
        const size_t a_sb = ((strata::q4lite::attn_state_bytes(attn_shape, max_ctx) + 255) / 256) * 256;
        check_hip(hipMalloc(&d_attn_state_buf, a_sb * 10), "attn_states");
        int a_idx = 0;
        for (int l = 0; l < kLayers; ++l) {
            if (model.layers()[l].is_qsa) {
                uint8_t* base = d_attn_state_buf + static_cast<size_t>(a_idx++) * a_sb;
                strata::q4lite::attn_state_assign(attn_shape, max_ctx, base, attn_states[l]);
                strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
            }
        }
        const size_t a_scb = strata::q4lite::attn_scratch_bytes(attn_shape, 1, max_ctx);
        check_hip(hipMalloc(&d_attn_scratch_buf, a_scb), "attn_scratch");
        strata::q4lite::attn_scratch_assign(attn_shape, 1, max_ctx, d_attn_scratch_buf, attn_scratch);

        // Allocate activation buffers
        auto alloc_f = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
        alloc_f(&d_embed, kD, "d_embed");
        alloc_f(&d_h, kHD, "d_h");
        alloc_f(&d_hn, kHD, "d_hn");
        alloc_f(&d_t, kHcRank, "d_t");
        alloc_f(&d_u, kHD, "d_u");
        alloc_f(&d_raw, kHc, "d_raw");
        alloc_f(&d_x, kD, "d_x");
        alloc_f(&d_xr, kD, "d_xr");
        alloc_f(&d_y, kD, "d_y");
        alloc_f(&d_qkv, 8192, "d_qkv");
        alloc_f(&d_z, 4096, "d_z");
        alloc_f(&d_a, 32, "d_a");
        alloc_f(&d_b, 32, "d_b");
        alloc_f(&d_mix_out, 4096, "d_mix_out");
        alloc_f(&d_mix_rot, 4096, "d_mix_rot");
        alloc_f(&d_k, 512, "d_k");
        alloc_f(&d_v, 512, "d_v");
        alloc_f(&d_ixqk, 640, "d_ixqk");
        alloc_f(&d_rlog, kNExp, "d_rlog");
        alloc_f(&d_rw, kTopK, "d_rw");
        alloc_f(&d_sg, 1, "d_sg");
        check_hip(hipMalloc(&d_ridx, kTopK * sizeof(int)), "d_ridx");
        check_hip(hipMalloc(&d_rctr, sizeof(unsigned int)), "d_rctr");
        check_hip(hipMemset(d_rctr, 0, sizeof(unsigned int)), "d_rctr memset");
        alloc_f(&d_gu, kTopK * 2 * kIMoe, "d_gu");
        alloc_f(&d_hrot, kTopK * kIMoe, "d_hrot");
        alloc_f(&d_moe_out, kD, "d_moe_out");
        alloc_f(&d_sh_g, kIShared, "d_sh_g");
        alloc_f(&d_sh_u, kIShared, "d_sh_u");
        alloc_f(&d_sh_a, kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, kD, "d_sh_y");
        alloc_f(&d_logits, kV, "d_logits");
        check_hip(hipMalloc(&d_argmax, sizeof(int)), "d_argmax");

        alloc_f(&d_ple_emb, kPleDim, "d_ple_emb");
        alloc_f(&d_ple_key, kHD, "d_ple_key");
        alloc_f(&d_ple_kn, kHD, "d_ple_kn");
        alloc_f(&d_ple_qn, kHD, "d_ple_qn");
        alloc_f(&d_ple_val, kD, "d_ple_val");
        alloc_f(&d_ple_gv, kHD, "d_ple_gv");
        alloc_f(&d_ple_gvn, kHD, "d_ple_gvn");
        alloc_f(&d_ple_hist, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_hist");
        alloc_f(&d_ple_tmp, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_tmp");
        check_hip(hipMemset(d_ple_hist, 0, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram * sizeof(float)), "ple_hist");

        check_hip(hipHostMalloc(&h_embed_pinned, kD * sizeof(float)), "h_embed_pinned");
        check_hip(hipHostMalloc(&h_ple_pinned, kPleDim * sizeof(float)), "h_ple_pinned");
        check_hip(hipHostMalloc(&h_argmax_pinned, sizeof(int)), "h_argmax_pinned");
        check_hip(hipStreamSynchronize(stream), "init sync");
    }

    void hc_read(const strata::core::Mix1HcWeights& hw) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, 1, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_bf16_gemv_f32(hw.down.d_w, d_hn, d_t, hw.down.N, hw.down.K, stream);
        strata::q4lite::gpu::hc_down_act(d_t, 1, kHcRank, kHc, stream);
        strata::kernels::mix_bf16_gemv_f32(hw.up.d_w, d_t, d_u, hw.up.N, hw.up.K, stream);
        strata::q4lite::gpu::hc_mix(d_u, d_hn, 1, kHc, kD, d_x, stream);
        if (hw.inject.d_w) {
            strata::kernels::mix_bf16_gemv_f32(hw.inject.d_w, d_hn, d_raw, hw.inject.N, hw.inject.K, stream);
        }
    }

    int step(int32_t token_id, bool want_next, bool debug = false) {
        std::string err;
        auto dbg = [&](const char* tag, const float* d_ptr, int n) {
            if (!debug) return;
            check_hip(hipStreamSynchronize(stream), "dbg sync");
            std::vector<float> h(n);
            check_hip(hipMemcpy(h.data(), d_ptr, n * sizeof(float), hipMemcpyDeviceToHost), "dbg D2H");
            double s2 = 0.0;
            float mn = h[0], mx = h[0];
            int nans = 0;
            for (int i = 0; i < n; ++i) {
                if (!std::isfinite(h[i])) { ++nans; continue; }
                s2 += static_cast<double>(h[i]) * h[i];
                if (h[i] < mn) mn = h[i];
                if (h[i] > mx) mx = h[i];
            }
            std::printf("  [DBG] %-18s rms=%.5f min=%.4f max=%.4f nans=%d first3=(%.4f, %.4f, %.4f)\n",
                        tag, std::sqrt(s2 / std::max(1, n - nans)), mn, mx, nans,
                        n > 0 ? h[0] : 0.f, n > 1 ? h[1] : 0.f, n > 2 ? h[2] : 0.f);
        };
        // 1. Host embed dequant + H2D (plain domain) -> hc_repeat
        model.embed_row_f32(token_id, h_embed_pinned);
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, kD * sizeof(float), hipMemcpyHostToDevice, stream), "embed H2D");
        strata::q4lite::gpu::hc_repeat(d_embed, 1, kHc, kD, d_h, stream);
        dbg("embed", d_embed, kD);

        // 2. Host PLE gather (if enabled)
        if (has_ple) {
            uint32_t rows16[16];
            ple_hash.rows(&token_id, 1, ple_ctx, rows16);
            if (!ple_table->gather_batch(rows16, 1, h_ple_pinned, err)) {
                std::fprintf(stderr, "ERROR: PLE gather: %s\n", err.c_str());
                std::exit(1);
            }
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = token_id;
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "ple H2D");
        }

        // 3. 40 transformer layers
        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            // PLE (layer 1)
            if (L.ple.present && has_ple) {
                strata::kernels::mix_bf16_gemv_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, 1, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, L.ple.value.N, L.ple.value.K, stream);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, 1, kHc, kD, kEps, d_ple_qn, stream);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, 1, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, 1, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_add(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                  1, kHD, kPleConvK, kNgram, stream);
            }

            // Attention / GDN hyper-connection read
            hc_read(L.hc_attn);
            if (debug && il == 0) { dbg("L0.hn_attn", d_hn, kHD); dbg("L0.x_attn", d_x, kD); dbg("L0.raw_attn", d_raw, kHc); }
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            if (!L.is_qsa) {
                // GDN layer
                strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                   L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                   L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);
                if (debug && il == 0) { dbg("L0.qkv", d_qkv, 8192); dbg("L0.z", d_z, 4096); dbg("L0.b", d_b, 32); }

                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                             d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                if (debug && il == 0) { dbg("L0.gdn_mix", d_mix_out, 4096); }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
                if (debug && il == 0) { dbg("L0.y_gdn", d_y, kD); }
            } else {
                // QSA full attention layer
                strata::kernels::mix_mad1_gemv_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                   L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                   L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                   L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_bf16_gemv_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_run(attn_shape, aw, attn_states[il], attn_scratch,
                                              d_qkv, d_k, d_v, d_ixqk, 1, pos, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: attn_run L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                if (debug && il == 3) {
                    dbg("L3.q", d_qkv, 8192);
                    dbg("L3.k", d_k, 512);
                    dbg("L3.v", d_v, 512);
                    dbg("L3.ixqk", d_ixqk, 640);
                    dbg("L3.attn_out", d_mix_out, 4096);
                    int sel_h[24];
                    check_hip(hipMemcpy(sel_h, attn_scratch.sel_ids, 24 * sizeof(int), hipMemcpyDeviceToHost), "sel D2H");
                    std::printf("  [DBG] L3.sel_ids(pos=%d) =", pos);
                    for (int k = 0; k < std::min(20, pos + 1); ++k) std::printf(" %d", sel_h[k]);
                    std::printf("\n");
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                   L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                   kMadA, kMadB, stream);
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);

            // MLP hyper-connection read
            hc_read(L.hc_mlp);

            // Router + shared expert gate dot in 1 launch
            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, 1,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);
            if (debug && il == 0) {
                dbg("L0.x_mlp", d_x, kD);
                dbg("L0.raw_mlp", d_raw, kHc);
                dbg("L0.rlog", d_rlog, kNExp);
                dbg("L0.rw", d_rw, kTopK);
                dbg("L0.sg", d_sg, 1);
                int ridx_h[8];
                check_hip(hipMemcpy(ridx_h, d_ridx, 8 * sizeof(int), hipMemcpyDeviceToHost), "ridx D2H");
                std::printf("  [DBG] L0.ridx            = (%d, %d, %d, %d, %d, %d, %d, %d)\n",
                            ridx_h[0], ridx_h[1], ridx_h[2], ridx_h[3], ridx_h[4], ridx_h[5], ridx_h[6], ridx_h[7]);
            }

            // Routed top-8 MoE (also writes d_xr = fwht128(d_x))
            strata::kernels::mix_mad1_moe_topk_f32(L.d_gate_up_table, L.d_down_table,
                                                   d_ridx, d_rw, d_x, d_xr, d_gu, d_hrot, d_moe_out,
                                                   kTopK, kD, kIMoe, kMadA, kMadB, stream);

            // Shared expert (uses d_xr already computed by mix_mad1_moe_topk_f32)
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                               L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                               L.moe.sh_gate.group_bf16, kMadA, kMadB, stream);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                               L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                               L.moe.sh_up.group_bf16, kMadA, kMadB, stream);
            strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream);
            strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                               L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                               L.moe.sh_down.group_bf16, kMadA, kMadB, stream);

            // Merge routed + gated shared expert -> hc_inject
            strata::kernels::mix_moe_add_shared_f32(d_moe_out, d_sh_y, d_sg, d_y, kD, stream);
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);
            if (debug && (il == 0 || il == 1 || il == 3 || il == 39)) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "L%d.moe_out", il); dbg(buf, d_moe_out, kD);
                std::snprintf(buf, sizeof(buf), "L%d.sh_y", il); dbg(buf, d_sh_y, kD);
                std::snprintf(buf, sizeof(buf), "L%d.h_post", il); dbg(buf, d_h, kHD);
            }
        }

        ++pos;

        if (!want_next) {
            check_hip(hipStreamSynchronize(stream), "prefill step sync");
            return -1;
        }

        // 4. Final hyper-connection mixer -> lm_head (i8 + bf16g, plain domain) -> argmax
        hc_read(model.mixer());
        dbg("final_x", d_x, kD);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, head.N, head.K, stream);
        dbg("logits", d_logits, kV);
        strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        check_hip(hipStreamSynchronize(stream), "step sync");
        return *h_argmax_pinned;
    }

    ~MixRuntime() {
        if (stream) (void)hipStreamDestroy(stream);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(d_gdn_state_buf); freep(d_gdn_scratch_buf);
        freep(d_attn_state_buf); freep(d_attn_scratch_buf);
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_u); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_y);
        freep(d_qkv); freep(d_z); freep(d_a); freep(d_b); freep(d_mix_out); freep(d_mix_rot);
        freep(d_k); freep(d_v); freep(d_ixqk);
        freep(d_rlog); freep(d_rw); freep(d_sg); freep(d_ridx); freep(d_rctr);
        freep(d_gu); freep(d_hrot); freep(d_moe_out);
        freep(d_sh_g); freep(d_sh_u); freep(d_sh_a); freep(d_sh_ar); freep(d_sh_y);
        freep(d_logits); freep(d_argmax);
        freep(d_ple_emb); freep(d_ple_key); freep(d_ple_kn); freep(d_ple_qn);
        freep(d_ple_val); freep(d_ple_gv); freep(d_ple_gvn); freep(d_ple_hist); freep(d_ple_tmp);
        if (h_embed_pinned) (void)hipHostFree(h_embed_pinned);
        if (h_ple_pinned) (void)hipHostFree(h_ple_pinned);
        if (h_argmax_pinned) (void)hipHostFree(h_argmax_pinned);
        strata::q4lite::attn_global_release();
    }
};

}  // namespace

int main(int argc, char** argv) {
    std::string mix_path;
    std::string ple_path;
    std::string ids_csv;
    int max_tokens = 64;
    int max_ctx = 4096;
    uint64_t cap_mib = 0;
    bool debug = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mix" && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--ids" && i + 1 < argc) ids_csv = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--cap-mib" && i + 1 < argc) cap_mib = std::stoull(argv[++i]);
        else if (a == "--debug") debug = true;
    }
    if (mix_path.empty() || ids_csv.empty()) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] --ids <id1,id2,...> [--max-tokens 64] [--max-ctx 4096]\n");
        return 2;
    }

    const auto prompt_ids = parse_csv_ids(ids_csv);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "ERROR: empty --ids\n");
        return 2;
    }

    uint64_t sw_in0 = 0, sw_out0 = 0, sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(sw_in0, sw_out0);

    size_t free0 = 0, total0 = 0;
    (void)hipMemGetInfo(&free0, &total0);
    std::printf("PRE-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total0 - free0) / 1048576.0, free0 / 1048576.0, total0 / 1048576.0);

    MixRuntime rt;
    rt.init(mix_path, ple_path, max_ctx, cap_mib);

    size_t free1 = 0, total1 = 0;
    (void)hipMemGetInfo(&free1, &total1);
    std::printf("MIX1 LOADED: %.3f GiB VRAM + %.3f GiB pinned-RAM (%d/%d experts in VRAM = %.1f%%) in %.2f s\n",
                rt.model.arena_bytes() / 1073741824.0,
                rt.model.host_arena_bytes() / 1073741824.0,
                rt.model.vram_experts(),
                rt.model.vram_experts() + rt.model.host_experts(),
                100.0 * rt.model.vram_experts() / std::max(1, rt.model.vram_experts() + rt.model.host_experts()),
                rt.model.load_sec());
    std::printf("POST-INIT VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total1 - free1) / 1048576.0, free1 / 1048576.0, total1 / 1048576.0);

    const auto& vocab = rt.model.reader().vocab_tokens();
    const int32_t eos_id = rt.model.reader().vocab_eos();
    const int32_t eot_id = rt.model.reader().vocab_eot();
    const int32_t pad_id = rt.model.reader().vocab_pad();
    BpeByteDecoder bpe;

    std::printf("PROMPT (%zu tokens): ", prompt_ids.size());
    for (int32_t id : prompt_ids) {
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[id]).c_str());
        }
    }
    std::printf("\n--- GENERATION ---\n");
    std::fflush(stdout);

    // Prefill token-by-token
    const auto tp0 = std::chrono::steady_clock::now();
    int next_tok = -1;
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        next_tok = rt.step(prompt_ids[i], i + 1 == prompt_ids.size(), debug && i + 1 == prompt_ids.size());
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    // Decode loop
    std::vector<int32_t> gen_ids;
    const auto td0 = std::chrono::steady_clock::now();
    for (int g = 0; g < max_tokens; ++g) {
        gen_ids.push_back(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
            std::fflush(stdout);
        }
        if (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id) break;
        if (g + 1 < max_tokens) {
            next_tok = rt.step(next_tok, true);
        }
    }
    const auto td1 = std::chrono::steady_clock::now();
    const double decode_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
    const int decode_steps = std::max(1, static_cast<int>(gen_ids.size()) - 1);

    read_vmstat_swap(sw_in1, sw_out1);

    std::printf("\n--- METRICS ---\n");
    std::printf("Prefill : %zu toks in %.1f ms (%.2f ms/tok, %.1f tok/s)\n",
                prompt_ids.size(), prefill_ms, prefill_ms / prompt_ids.size(),
                1000.0 * prompt_ids.size() / std::max(1e-6, prefill_ms));
    std::printf("Decode  : %zu toks (%d steps) in %.1f ms (%.2f ms/tok, %.2f tok/s)\n",
                gen_ids.size(), decode_steps, decode_ms, decode_ms / decode_steps,
                1000.0 * decode_steps / std::max(1e-6, decode_ms));
    std::printf("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)\n",
                static_cast<unsigned long long>(sw_in1 - sw_in0),
                static_cast<unsigned long long>(sw_out1 - sw_out0),
                (sw_in1 == sw_in0 && sw_out1 == sw_out0) ? "PASS" : "FAIL");
    return 0;
}
