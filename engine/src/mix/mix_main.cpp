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
#include "q4_spec.hpp"
#include "mix_mtp_drafter.hpp"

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
    static constexpr int kMaxN = 4;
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
    uint8_t* d_attn_dec_buf = nullptr;
    strata::q4lite::AttnDecodeDev attn_dec_dev{};

    // Speculative verify buffers (allocated when enable_spec == true)
    uint8_t* d_gdn_vb_buf = nullptr;
    uint8_t* d_attn_vb_buf = nullptr;
    uint8_t* d_attn_win_buf = nullptr;
    strata::q4lite::GdnVerifyBuf gdn_vb[kLayers];
    strata::q4lite::AttnVerifyBuf attn_vb[kLayers];
    strata::q4lite::AttnWinDev attn_win_dev{};
    int32_t* d_win_ids = nullptr;
    int32_t* d_keep = nullptr;
    int32_t* h_win_ids_pinned = nullptr;
    int32_t* h_keep_pinned = nullptr;
    bool spec_enabled = false;
    hipGraphExec_t verify_graph_exec[kMaxN + 1] = {};
    bool verify_warmed[kMaxN + 1] = {};

    bool use_graph = false;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_warmed = false;

    // Per-step activations (N = 1)
    float* d_embed = nullptr;    // [D]
    float* d_h = nullptr;        // [HD]
    float* d_hn = nullptr;       // [HD]
    float* d_t = nullptr;        // [hc_rank]
    float* d_u = nullptr;        // [HD]
    float* d_raw = nullptr;      // [hc]
    float* d_x = nullptr;        // [D]
    float* d_xr = nullptr;       // [D]
    float* d_xr_moe = nullptr;   // [D]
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
    float* d_down_tmp = nullptr; // [N * 8 * D] for deduplicated batched MoE
    strata::kernels::Mix1DedupPlan* d_dedup_plan = nullptr;
    bool use_dedup_moe = false;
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
    hipStream_t stream2 = nullptr;
    hipEvent_t ev_fork = nullptr;
    hipEvent_t ev_join = nullptr;
    int pos = 0;

    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib, bool enable_spec = false) {
        spec_enabled = enable_spec;
        max_ctx = ((ctx_len + 3) / 4) * 4;
        const int alloc_n = enable_spec ? kMaxN : 1;
        check_hip(hipStreamCreate(&stream), "hipStreamCreate");
        check_hip(hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking), "hipStreamCreate2");
        check_hip(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "ev_fork");
        check_hip(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "ev_join");

        // Reserve enough VRAM for GDN/QSA states + KV cache + activations (+ MTP if enabled)
        model.load(mix_path, cap_mib, /*kv_reserve_mib=*/enable_spec ? 1600 : 1024);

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
        const size_t g_scb = strata::q4lite::gdn_scratch_bytes(gdn_shape, alloc_n);
        check_hip(hipMalloc(&d_gdn_scratch_buf, g_scb), "gdn_scratch");
        strata::q4lite::gdn_scratch_assign(gdn_shape, alloc_n, d_gdn_scratch_buf, gdn_scratch);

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
        const size_t a_scb = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
        check_hip(hipMalloc(&d_attn_scratch_buf, a_scb), "attn_scratch");
        strata::q4lite::attn_scratch_assign(attn_shape, alloc_n, max_ctx, d_attn_scratch_buf, attn_scratch);
        check_hip(hipMalloc(&d_attn_dec_buf, strata::q4lite::attn_decode_dev_bytes()), "attn_dec_dev");
        strata::q4lite::attn_decode_dev_assign(d_attn_dec_buf, attn_dec_dev);

        if (enable_spec) {
            const size_t g_vbb = ((strata::q4lite::gdn_verify_bytes(gdn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_gdn_vb_buf, g_vbb * 30), "gdn_vb");
            int gv_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (!model.layers()[l].is_qsa) {
                    strata::q4lite::gdn_verify_assign(gdn_shape, d_gdn_vb_buf + static_cast<size_t>(gv_idx++) * g_vbb, gdn_vb[l]);
                }
            }
            const size_t a_vbb = ((strata::q4lite::attn_verify_bytes(attn_shape) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_vb_buf, a_vbb * 10), "attn_vb");
            int av_idx = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    strata::q4lite::attn_verify_assign(attn_shape, d_attn_vb_buf + static_cast<size_t>(av_idx++) * a_vbb, attn_vb[l]);
                }
            }
            check_hip(hipMalloc(&d_attn_win_buf, strata::q4lite::attn_win_dev_bytes(attn_shape)), "attn_win_dev");
            strata::q4lite::attn_win_dev_assign(attn_shape, d_attn_win_buf, attn_win_dev);
            check_hip(hipMalloc(&d_win_ids, kMaxN * sizeof(int32_t)), "d_win_ids");
            check_hip(hipMalloc(&d_keep, sizeof(int32_t)), "d_keep");
            check_hip(hipHostMalloc(&h_win_ids_pinned, kMaxN * sizeof(int32_t)), "h_win_ids_pinned");
            check_hip(hipHostMalloc(&h_keep_pinned, sizeof(int32_t)), "h_keep_pinned");
        }

        // Allocate activation buffers (sized for alloc_n = 1 or kMaxN)
        const size_t N = static_cast<size_t>(alloc_n);
        auto alloc_f = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
        alloc_f(&d_embed, N * kD, "d_embed");
        alloc_f(&d_h, N * kHD, "d_h");
        alloc_f(&d_hn, N * kHD, "d_hn");
        alloc_f(&d_t, N * kHcRank, "d_t");
        alloc_f(&d_u, N * kHD, "d_u");
        alloc_f(&d_raw, N * kHc, "d_raw");
        alloc_f(&d_x, N * kD, "d_x");
        alloc_f(&d_xr, N * kD, "d_xr");
        alloc_f(&d_xr_moe, N * kD, "d_xr_moe");
        alloc_f(&d_y, N * kD, "d_y");
        alloc_f(&d_qkv, N * 8192, "d_qkv");
        alloc_f(&d_z, N * 4096, "d_z");
        alloc_f(&d_a, N * 32, "d_a");
        alloc_f(&d_b, N * 32, "d_b");
        alloc_f(&d_mix_out, N * 4096, "d_mix_out");
        alloc_f(&d_mix_rot, N * 4096, "d_mix_rot");
        alloc_f(&d_k, N * 512, "d_k");
        alloc_f(&d_v, N * 512, "d_v");
        alloc_f(&d_ixqk, N * 640, "d_ixqk");
        alloc_f(&d_rlog, N * kNExp, "d_rlog");
        alloc_f(&d_rw, N * kTopK, "d_rw");
        alloc_f(&d_sg, N, "d_sg");
        check_hip(hipMalloc(&d_ridx, N * kTopK * sizeof(int)), "d_ridx");
        check_hip(hipMalloc(&d_rctr, N * sizeof(unsigned int)), "d_rctr");
        check_hip(hipMemset(d_rctr, 0, N * sizeof(unsigned int)), "d_rctr memset");
        alloc_f(&d_gu, N * kTopK * 2 * kIMoe, "d_gu");
        alloc_f(&d_hrot, N * kTopK * kIMoe, "d_hrot");
        alloc_f(&d_moe_out, N * kD, "d_moe_out");
        if (enable_spec) {
            alloc_f(&d_down_tmp, N * kTopK * kD, "d_down_tmp");
            check_hip(hipMalloc(&d_dedup_plan, sizeof(strata::kernels::Mix1DedupPlan)), "d_dedup_plan");
            const char* env_dedup = std::getenv("STRATA_MIX_DEDUP_MOE");
            use_dedup_moe = (env_dedup && std::atoi(env_dedup) != 0);
        }
        alloc_f(&d_sh_g, N * kIShared, "d_sh_g");
        alloc_f(&d_sh_u, N * kIShared, "d_sh_u");
        alloc_f(&d_sh_a, N * kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, N * kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, N * kD, "d_sh_y");
        alloc_f(&d_logits, N * kV, "d_logits");
        check_hip(hipMalloc(&d_argmax, N * sizeof(int)), "d_argmax");

        alloc_f(&d_ple_emb, N * kPleDim, "d_ple_emb");
        alloc_f(&d_ple_key, N * kHD, "d_ple_key");
        alloc_f(&d_ple_kn, N * kHD, "d_ple_kn");
        alloc_f(&d_ple_qn, N * kHD, "d_ple_qn");
        alloc_f(&d_ple_val, N * kD, "d_ple_val");
        alloc_f(&d_ple_gv, N * kHD, "d_ple_gv");
        alloc_f(&d_ple_gvn, N * kHD, "d_ple_gvn");
        alloc_f(&d_ple_hist, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_hist");
        alloc_f(&d_ple_tmp, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram, "d_ple_tmp");
        check_hip(hipMemset(d_ple_hist, 0, static_cast<size_t>(kHD) * (kPleConvK - 1) * kNgram * sizeof(float)), "ple_hist");

        check_hip(hipHostMalloc(&h_embed_pinned, N * kD * sizeof(float)), "h_embed_pinned");
        check_hip(hipHostMalloc(&h_ple_pinned, N * kPleDim * sizeof(float)), "h_ple_pinned");
        check_hip(hipHostMalloc(&h_argmax_pinned, N * sizeof(int)), "h_argmax_pinned");
        check_hip(hipStreamSynchronize(stream), "init sync");
    }

    void hc_read(const strata::core::Mix1HcWeights& hw) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, 1, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_f32(
            hw.up.d_w, d_t, d_hn, d_x, kHc, kD, kHcRank, stream);
    }

    void hc_read_batch(const strata::core::Mix1HcWeights& hw, int N) {
        strata::q4lite::gpu::hc_norm(d_h, hw.norm, N, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_batch_f32(
            hw.down.d_w, hw.inject.d_w, d_hn, d_t, d_raw, N, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_batch_f32(
            hw.up.d_w, d_t, d_hn, d_x, N, kHc, kD, kHcRank, stream);
    }

    void enqueue_40l_verify_commit(int N) {
        std::string err;
        strata::q4lite::gpu::hc_repeat(d_embed, N, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

            if (L.ple.present && has_ple) {
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.key.d_w, d_ple_emb, d_ple_key, N, L.ple.key.N, L.ple.key.K, stream);
                strata::q4lite::gpu::hc_norm(d_ple_key, L.ple.norm_key, N, kHc, kD, kEps, d_ple_kn, stream);
                strata::kernels::mix_bf16_gemv_batch_f32(L.ple.value.d_w, d_ple_emb, d_ple_val, N, L.ple.value.N, L.ple.value.K, stream);
                strata::q4lite::gpu::hc_norm(d_h, L.ple.norm_query, N, kHc, kD, kEps, d_ple_qn, stream);
                strata::q4lite::gpu::ple_gate(d_ple_kn, d_ple_qn, d_ple_val, N, kHc, kD, d_ple_gv, stream);
                strata::q4lite::gpu::hc_norm(d_ple_gv, L.ple.norm_conv, N, kHc, kD, kEps, d_ple_gvn, stream);
                strata::q4lite::gpu::ple_conv_only(d_h, d_ple_gv, d_ple_gvn, L.ple.conv, d_ple_hist,
                                                   N, kHD, kPleConvK, kNgram, stream);
            }

            hc_read_batch(L.hc_attn, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            if (!L.is_qsa) {
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                         N, L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                         kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                         N, L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                         kMadA, kMadB, stream);
                strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, N, d_a, d_b, stream);

                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_verify(gdn_shape, gw, gdn_states[il], gdn_scratch, gdn_vb[il],
                                                d_qkv, d_z, d_a, d_b, N, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_verify L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                         N, L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                         kMadA, kMadB, stream);
            } else {
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.q.d_codes, L.attn.q.d_scale, d_xr, d_qkv,
                                                         N, L.attn.q.N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16,
                                                         kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.k.d_codes, L.attn.k.d_scale, d_xr, d_k,
                                                         N, L.attn.k.N, L.attn.k.K, L.attn.k.bits, L.attn.k.group_bf16,
                                                         kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.v.d_codes, L.attn.v.d_scale, d_xr, d_v,
                                                         N, L.attn.v.N, L.attn.v.K, L.attn.v.bits, L.attn.v.group_bf16,
                                                         kMadA, kMadB, stream);
                strata::kernels::mix_bf16_gemv_batch_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, N, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_win_dev, attn_vb[il],
                                                     N, d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: attn_window_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                         N, L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                         kMadA, kMadB, stream);
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, N, kHc, kD, stream);

            hc_read_batch(L.hc_mlp, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                     N, L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                     L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                     N, L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                     L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, N * kIShared, stream2);
            strata::kernels::mix_fwht128_batch_f32(d_sh_a, d_sh_ar, N, kIShared, stream2);
            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                                     N, L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                                     L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            (void)hipEventRecord(ev_join, stream2);

            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, N,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);

            if (use_dedup_moe && N >= 2 && N <= 4) {
                strata::kernels::mix_mad1_moe_topk_dedup_batch_f32(
                    L.d_gate_up_table, L.d_down_table, d_ridx, /*d_x=*/nullptr, d_xr,
                    d_gu, d_hrot, d_down_tmp, d_dedup_plan, N, kTopK, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_combine_shared_hc_inject_batch_f32(
                    d_h, d_down_tmp, d_rw, d_sh_y, d_sg, d_raw, N, kTopK, kHc, kD, stream);
            } else {
                strata::kernels::mix_mad1_moe_topk_batch_f32(L.d_gate_up_table, L.d_down_table,
                                                             d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                             N, kTopK, kD, kIMoe, kMadA, kMadB, stream);

                (void)hipStreamWaitEvent(stream, ev_join, 0);
                strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, N, kHc, kD, stream);
            }
        }

        // Final mixer + lm_head + argmax + greedy accept on device
        hc_read_batch(model.mixer(), N);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_batch_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, N, head.N, head.K, stream);
        strata::q4lite::gpu::argmax_rows_q4(d_logits, N, kV, d_argmax, 0, stream);
        strata::q4lite::gpu::spec_accept(d_argmax, d_win_ids, N, d_keep, stream);

        // Commit accepted prefix (1..N) across PLE + 30 GDN + 10 QSA layers inside the same graph
        if (has_ple) {
            strata::q4lite::gpu::ple_hist_commit(d_ple_gvn, d_ple_hist, d_ple_tmp, d_keep, kHD, kPleConvK, kNgram, stream);
        }
        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];
            if (!L.is_qsa) {
                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_commit_dev(gdn_shape, gw, gdn_states[il], gdn_scratch, gdn_vb[il], N, d_keep, stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_commit_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
            } else {
                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_commit_dev(attn_shape, aw, attn_states[il], attn_win_dev, attn_vb[il], N, d_keep, stream, err)) {
                    std::fprintf(stderr, "ERROR: attn_window_commit_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
            }
        }
    }

    void verify_step(const int32_t* win_ids, int N, int32_t* out_am, int& out_keep) {
        std::string err;
        for (int i = 0; i < N; ++i) {
            model.embed_row_f32(win_ids[i], h_embed_pinned + static_cast<size_t>(i) * kD);
            h_win_ids_pinned[i] = win_ids[i];
        }
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, static_cast<size_t>(N) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "verify emb H2D");
        check_hip(hipMemcpyAsync(d_win_ids, h_win_ids_pinned, static_cast<size_t>(N) * sizeof(int32_t), hipMemcpyHostToDevice, stream), "verify ids H2D");

        if (has_ple) {
            int32_t tmp_ctx[2] = {ple_ctx[0], ple_ctx[1]};
            uint32_t rows[kMaxN * 16];
            ple_hash.rows(win_ids, N, tmp_ctx, rows);
            if (!ple_table->gather_batch(rows, N, h_ple_pinned, err)) {
                std::fprintf(stderr, "ERROR: PLE verify gather: %s\n", err.c_str());
                std::exit(1);
            }
            check_hip(hipMemcpyAsync(d_ple_emb, h_ple_pinned, static_cast<size_t>(N) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "verify ple H2D");
        }

        strata::q4lite::attn_win_set_pos(attn_shape, attn_win_dev, pos, N, stream);
        if (use_graph) {
            if (!verify_warmed[N]) {
                enqueue_40l_verify_commit(N);
                verify_warmed[N] = true;
            } else {
                if (!verify_graph_exec[N]) {
                    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "vgraph begin");
                    enqueue_40l_verify_commit(N);
                    hipGraph_t g = nullptr;
                    check_hip(hipStreamEndCapture(stream, &g), "vgraph end");
                    check_hip(hipGraphInstantiate(&verify_graph_exec[N], g, nullptr, nullptr, 0), "vgraph inst");
                    (void)hipGraphDestroy(g);
                }
                check_hip(hipGraphLaunch(verify_graph_exec[N], stream), "vgraph launch");
            }
        } else {
            enqueue_40l_verify_commit(N);
        }

        check_hip(hipMemcpyAsync(h_keep_pinned, d_keep, sizeof(int32_t), hipMemcpyDeviceToHost, stream), "keep D2H");
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, static_cast<size_t>(N) * sizeof(int), hipMemcpyDeviceToHost, stream), "am D2H");
        check_hip(hipStreamSynchronize(stream), "verify sync");

        out_keep = *h_keep_pinned;
        for (int i = 0; i < N; ++i) out_am[i] = h_argmax_pinned[i];
        // Advance ple_ctx & pos by the exact accepted prefix (win_ids[0..out_keep-1])
        for (int i = 0; i < out_keep; ++i) {
            ple_ctx[0] = ple_ctx[1];
            ple_ctx[1] = win_ids[i];
        }
        pos += out_keep;
    }

    void enqueue_40l_body(bool use_dev_pos, bool want_next) {
        std::string err;
        strata::q4lite::gpu::hc_repeat(d_embed, 1, kHc, kD, d_h, stream);

        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        for (int il = 0; il < kLayers; ++il) {
            const auto& L = model.layers()[il];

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

            hc_read(L.hc_attn);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            if (!L.is_qsa) {
                strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                   L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                   L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                   kMadA, kMadB, stream);
                strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);

                strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                             d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, err)) {
                    std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
            } else {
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
                const bool ok = use_dev_pos
                    ? strata::q4lite::attn_decode_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_dec_dev,
                                                      d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, err)
                    : strata::q4lite::attn_run(attn_shape, aw, attn_states[il], attn_scratch,
                                               d_qkv, d_k, d_v, d_ixqk, 1, pos, d_mix_out, stream, err);
                if (!ok) {
                    std::fprintf(stderr, "ERROR: attn L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                   L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                   kMadA, kMadB, stream);
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, 1, kHc, kD, stream);

            hc_read(L.hc_mlp);
            strata::kernels::mix_fwht128_f32(d_x, d_xr, kD, stream);

            // Fork shared expert onto stream2 in parallel with router + routed top-8 MoE on stream
            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                               L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                               L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                               L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                               L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream2);
            strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream2);
            strata::kernels::mix_mad1_gemv_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                               L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                               L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            (void)hipEventRecord(ev_join, stream2);

            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, 1,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);

            strata::kernels::mix_mad1_moe_topk_f32(L.d_gate_up_table, L.d_down_table,
                                                   d_ridx, d_rw, /*d_x=*/nullptr, d_xr, d_gu, d_hrot, d_moe_out,
                                                   kTopK, kD, kIMoe, kMadA, kMadB, stream);

            (void)hipStreamWaitEvent(stream, ev_join, 0);
            strata::kernels::mix_moe_add_shared_hc_inject_f32(d_h, d_moe_out, d_sh_y, d_sg, d_raw, kHc, kD, stream);
        }

        if (want_next) {
            hc_read(model.mixer());
            const auto& head = model.lm_head();
            strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, head.N, head.K, stream);
            strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        }
    }

    int step(int32_t token_id, bool want_next, bool debug = false) {
        std::string err;
        // 1. Host embed dequant + H2D
        model.embed_row_f32(token_id, h_embed_pinned);
        check_hip(hipMemcpyAsync(d_embed, h_embed_pinned, kD * sizeof(float), hipMemcpyHostToDevice, stream), "embed H2D");

        // 2. Host PLE gather + H2D (if enabled)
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

        // Fast HIP Graph decode path (opt-in --graph 1, want_next == true, !debug)
        if (use_graph && want_next && !debug) {
            strata::q4lite::attn_decode_set_pos(attn_shape, attn_dec_dev, pos, stream);
            if (!decode_warmed) {
                enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true);
                decode_warmed = true;
            } else {
                if (!decode_graph_exec) {
                    check_hip(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "graph begin");
                    enqueue_40l_body(/*use_dev_pos=*/true, /*want_next=*/true);
                    hipGraph_t g = nullptr;
                    check_hip(hipStreamEndCapture(stream, &g), "graph end");
                    check_hip(hipGraphInstantiate(&decode_graph_exec, g, nullptr, nullptr, 0), "graph inst");
                    (void)hipGraphDestroy(g);
                }
                check_hip(hipGraphLaunch(decode_graph_exec, stream), "graph launch");
            }
            ++pos;
            check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
            check_hip(hipStreamSynchronize(stream), "graph step sync");
            return *h_argmax_pinned;
        }

        // Eager path (prefill or --graph 0)
        (void)debug;
        enqueue_40l_body(/*use_dev_pos=*/false, want_next);
        ++pos;
        if (!want_next) {
            check_hip(hipStreamSynchronize(stream), "prefill step sync");
            return -1;
        }
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        check_hip(hipStreamSynchronize(stream), "step sync");
        return *h_argmax_pinned;
    }

    ~MixRuntime() {
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) (void)hipGraphExecDestroy(verify_graph_exec[i]);
        }
        if (decode_graph_exec) (void)hipGraphExecDestroy(decode_graph_exec);
        if (ev_fork) (void)hipEventDestroy(ev_fork);
        if (ev_join) (void)hipEventDestroy(ev_join);
        if (stream2) (void)hipStreamDestroy(stream2);
        if (stream) (void)hipStreamDestroy(stream);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(d_gdn_state_buf); freep(d_gdn_scratch_buf);
        freep(d_attn_state_buf); freep(d_attn_scratch_buf); freep(d_attn_dec_buf);
        freep(d_gdn_vb_buf); freep(d_attn_vb_buf); freep(d_attn_win_buf);
        freep(d_win_ids); freep(d_keep);
        if (h_win_ids_pinned) (void)hipHostFree(h_win_ids_pinned);
        if (h_keep_pinned) (void)hipHostFree(h_keep_pinned);
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_u); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_xr_moe); freep(d_y);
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
    std::string mtp_path;
    std::string ids_csv;
    int max_tokens = 64;
    int max_ctx = 4096;
    int spec_k = 0;
    bool spec_auto = false;
    uint64_t cap_mib = 0;
    bool debug = false;
    bool use_graph = false;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mix" && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--spec" && i + 1 < argc) {
            const std::string sv = argv[++i];
            if (sv == "auto") {
                spec_auto = true;
                spec_k = 2;
            } else {
                spec_k = std::stoi(sv);
            }
        }
        else if (a == "--ids" && i + 1 < argc) ids_csv = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--cap-mib" && i + 1 < argc) cap_mib = std::stoull(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) use_graph = (std::stoi(argv[++i]) != 0);
        else if (a == "--debug") debug = true;
    }
    if (mix_path.empty() || ids_csv.empty()) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] [--mtp <mtp.strata> --spec 1..3|auto] --ids <id1,id2,...> [--max-tokens 64] [--max-ctx 4096] [--graph 1]\n");
        return 2;
    }
    if (!spec_auto && (spec_k < 0 || spec_k > 3)) {
        std::fprintf(stderr, "ERROR: --spec must be 0..3 or auto\n");
        return 2;
    }
    const bool enable_spec = ((spec_k > 0 || spec_auto) && !mtp_path.empty());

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
    rt.use_graph = use_graph;
    rt.init(mix_path, ple_path, max_ctx, cap_mib, enable_spec);

    strata::mix::MixMtpDrafter mtp;
    if (enable_spec) {
        mtp.use_graph = use_graph;
        std::string err;
        if (!mtp.init(mtp_path, rt.model, max_ctx, rt.stream, err)) {
            std::fprintf(stderr, "ERROR: MTP init failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("MTP LOADED: %s (%.1f MiB VRAM, BF16 trunk + 256 experts) in %.2f s\n",
                    mtp_path.c_str(), mtp.total_mib(), mtp.load_sec);
    }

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
    int32_t draft[4] = {};
    for (size_t i = 0; i < prompt_ids.size(); ++i) {
        const bool is_last = (i + 1 == prompt_ids.size());
        next_tok = rt.step(prompt_ids[i], is_last, debug && is_last);
        if (enable_spec) {
            const int32_t mtp_tok = is_last ? next_tok : prompt_ids[i + 1];
            const int d0 = mtp.step(rt.d_h, &mtp_tok, 1, static_cast<int>(i), /*commit_kv=*/true, /*want_next=*/is_last);
            if (is_last) draft[0] = d0;
        }
    }
    if (enable_spec) {
        for (int j = 1; j < spec_k; ++j) {
            draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                static_cast<int>(prompt_ids.size()) + j - 1,
                                /*commit_kv=*/false, /*want_next=*/true);
        }
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

    // Decode loop
    std::vector<int32_t> gen_ids;
    long spec_rounds = 0;
    long spec_drafted = 0;
    long spec_accepted = 0;
    long spec_k_hist[4] = {};
    int cur_k = spec_k;
    float ema_acc = 0.65f;
    const auto td0 = std::chrono::steady_clock::now();
    if (!enable_spec) {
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
    } else {
        // Emit first token from prefill
        gen_ids.push_back(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
            std::fflush(stdout);
        }
        bool stopped = (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id);
        while (!stopped && static_cast<int>(gen_ids.size()) < max_tokens) {
            const int N = cur_k + 1;
            int32_t win[4] = {next_tok, draft[0], draft[1], draft[2]};
            int32_t am[4] = {};
            int keep = 1;
            const int pos_before = rt.pos;
            rt.verify_step(win, N, am, keep);
            ++spec_rounds;
            ++spec_k_hist[cur_k];
            spec_drafted += cur_k;
            spec_accepted += (keep - 1);

            for (int j = 0; j < keep; ++j) {
                const int32_t tok = am[j];
                gen_ids.push_back(tok);
                if (tok >= 0 && static_cast<size_t>(tok) < vocab.size()) {
                    std::printf("%s", bpe.decode_token(vocab[tok]).c_str());
                    std::fflush(stdout);
                }
                if (tok == eos_id || tok == eot_id || tok == pad_id || static_cast<int>(gen_ids.size()) >= max_tokens) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;

            if (spec_auto) {
                const float r = static_cast<float>(keep - 1) / static_cast<float>(cur_k);
                ema_acc = 0.78f * ema_acc + 0.22f * r;
                if (cur_k == 1 && ema_acc > 0.74f) {
                    cur_k = 2;
                } else if (cur_k == 2 && ema_acc > 0.78f) {
                    cur_k = 3;
                } else if (cur_k == 2 && ema_acc < 0.56f) {
                    cur_k = 1;
                } else if (cur_k == 3 && ema_acc < 0.66f) {
                    cur_k = 2;
                }
            }

            next_tok = am[keep - 1];
            draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
            for (int j = 1; j < cur_k; ++j) {
                draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                    pos_before + keep + j - 1,
                                    /*commit_kv=*/false, /*want_next=*/true);
            }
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
    if (enable_spec && spec_rounds > 0) {
        if (spec_auto) {
            std::printf("Spec    : K=auto(k1=%ld,k2=%ld,k3=%ld), rounds=%ld, avg_tok/round=%.2f, accept=%.1f%% (%ld/%ld)\n",
                        spec_k_hist[1], spec_k_hist[2], spec_k_hist[3], spec_rounds,
                        static_cast<double>(spec_rounds + spec_accepted) / spec_rounds,
                        100.0 * spec_accepted / std::max(1L, spec_drafted),
                        spec_accepted, spec_drafted);
        } else {
            std::printf("Spec    : K=%d, rounds=%ld, avg_tok/round=%.2f, accept=%.1f%% (%ld/%ld)\n",
                        spec_k, spec_rounds,
                        static_cast<double>(spec_rounds + spec_accepted) / spec_rounds,
                        100.0 * spec_accepted / std::max(1L, spec_drafted),
                        spec_accepted, spec_drafted);
        }
    }
    std::printf("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)\n",
                static_cast<unsigned long long>(sw_in1 - sw_in0),
                static_cast<unsigned long long>(sw_out1 - sw_out0),
                (sw_in1 == sw_in0 && sw_out1 == sw_out0) ? "PASS" : "FAIL");
    return 0;
}
