// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_main.cpp
// End-to-end native RX 7800 XT (gfx1101) text generator for MIX1 v1 Qwen4-35B-A3B-mix-s.mix
// + Qwen4-35B-A3B-PLE-IQ4_NL.gguf, reusing q4lite's compiled GDN/QSA/HC/Router/PLE kernels.

#include "strata/core/mix1_gpu_model.hpp"
#include "strata/kernels/fused_gdn.hpp"
#include "strata/kernels/lm_head_lora.hpp"
#include "mix_gguf_lora.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/q4lite/q4_ple.hpp"

#include "q4_attn.hpp"
#include "q4_gdn.hpp"
#include "q4_glue.hpp"
#include "q4_router.hpp"
#include "q4_spec.hpp"
#include "mix_auto_sam.hpp"
#include "mix_mtp_drafter.hpp"
#include "mix_track1_4_runtime_facade.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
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
    static constexpr int kMaxN = 5;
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
    std::vector<uint8_t*> d_kv_vram_bufs;
    std::vector<uint8_t*> h_kv_pinned_bufs;
    bool kv_hybrid_enabled = false;
    bool kv_cold_q4_enabled = false;
    int kv_hybrid_vram_layers = -1; // -1 = auto by safe cap, 0..10 = explicit override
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
    int32_t* d_spec_out = nullptr;         // [kMaxN + 1] coalesced {d_argmax[0..kMaxN-1], d_keep}
    int32_t* d_keep = nullptr;             // alias to d_spec_out + kMaxN when enable_spec
    int32_t* h_win_ids_pinned = nullptr;
    int32_t* h_spec_out_pinned = nullptr;  // [kMaxN + 1] coalesced pinned D2H buffer
    int32_t* h_keep_pinned = nullptr;      // alias to h_spec_out_pinned + kMaxN when enable_spec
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
    bool use_fuse_dense_proj = false;
    bool use_micro_fuse = false;
    bool use_pf_fuse = false;
    float* d_sh_g = nullptr;     // [512]
    float* d_sh_u = nullptr;     // [512]
    float* d_sh_a = nullptr;     // [512]
    float* d_sh_ar = nullptr;    // [512]
    float* d_sh_y = nullptr;     // [D]
    float* d_logits = nullptr;   // [V]
    int* d_argmax = nullptr;     // [1]

    // Optional GPU lm_head LoRA (.lhl or .gguf FP16, default OFF)
    uint16_t* d_lora_A = nullptr;
    uint16_t* d_lora_B = nullptr;
    float* d_lora_z = nullptr;
    int lora_rank = 0;
    float lora_eff_scale = 0.0f;
    double lora_mib = 0.0;

    // Optional multi-layer GGUF LoRA (OS-Software Heretic-v2 Japanese-Fix, default OFF)
    struct LayerLoraGpu {
        uint16_t* attn_A = nullptr;
        uint16_t* attn_B = nullptr;
        int attn_r = 0;
        uint16_t* sh_A = nullptr;
        uint16_t* sh_B = nullptr;
        int sh_r = 0;
        uint16_t* moe_A = nullptr;
        uint16_t* moe_B = nullptr;
        int moe_r = 0;
    };
    std::vector<LayerLoraGpu> layer_loras;
    float* d_layer_lora_z = nullptr;   // [kMaxN * 512] on stream
    float* d_layer_lora_z2 = nullptr;  // [kMaxN * 512] on stream2 (no stream race)
    float layer_lora_scale = 0.0f;
    bool has_layer_lora = false;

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
    hipEvent_t ev_step_h2d = nullptr;
    bool step_h2d_inflight = false;
    int pos = 0;

    void init(const std::string& mix_path, const std::string& ple_path, int ctx_len, uint64_t cap_mib, bool enable_spec = false) {
        spec_enabled = enable_spec;
        max_ctx = ((ctx_len + 3) / 4) * 4;
        const int alloc_n = enable_spec ? kMaxN : 1;
        check_hip(hipStreamCreate(&stream), "hipStreamCreate");
        check_hip(hipStreamCreateWithFlags(&stream2, hipStreamNonBlocking), "hipStreamCreate2");
        check_hip(hipEventCreateWithFlags(&ev_fork, hipEventDisableTiming), "ev_fork");
        check_hip(hipEventCreateWithFlags(&ev_join, hipEventDisableTiming), "ev_join");
        check_hip(hipEventCreateWithFlags(&ev_step_h2d, hipEventDisableTiming), "ev_step_h2d");

        // Reserve enough VRAM for GDN/QSA states + KV cache + prefill scratch (+ MTP if enabled).
        // Scales dynamically with both max_ctx and KV format (fp16=20, int8=11, k8v4=8 MiB/1K)
        // so 96K (int8) and 192K (k8v4) keep 100% of all 10,240 mix-s experts resident in VRAM.
        const bool use_kv_hybrid_res = kv_hybrid_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_HYBRID");
            return v && std::atoi(v) != 0;
        }();
        const int cur_kv_fmt = strata::q4lite::attn_kv_format();
        const uint64_t kv_mib_per_1k =
            use_kv_hybrid_res ? 2ULL :
            (cur_kv_fmt == strata::q4lite::kKvInt8) ? 11ULL :
            (cur_kv_fmt == strata::q4lite::kKvK8V4 || cur_kv_fmt == strata::q4lite::kKvQ4) ? 8ULL :
            20ULL;
        const uint64_t kv_res_mib = static_cast<uint64_t>(enable_spec ? (use_kv_hybrid_res ? 950 : 1200) : (use_kv_hybrid_res ? 500 : 700)) +
                                    static_cast<uint64_t>((max_ctx + 1023) / 1024) * kv_mib_per_1k;
        std::printf("KV FORMAT: %s (kv_mib_per_1k=%llu, kv_res_mib=%llu MiB, max_ctx=%d)\n",
                    strata::q4lite::attn_kv_format_name(cur_kv_fmt),
                    static_cast<unsigned long long>(kv_mib_per_1k),
                    static_cast<unsigned long long>(kv_res_mib),
                    max_ctx);
        model.load(mix_path, cap_mib, kv_res_mib);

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
        const bool use_kv_hybrid = kv_hybrid_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_HYBRID");
            return v && std::atoi(v) != 0;
        }();
        const bool use_kv_cold_q4 = kv_cold_q4_enabled || []() {
            const char* v = std::getenv("STRATA_MIX_KV_COLD_Q4");
            return v && std::atoi(v) != 0;
        }();
        if (use_kv_hybrid) {
            const int hot_fmt = strata::q4lite::attn_kv_format();
            const int cold_fmt = (use_kv_cold_q4 && hot_fmt == strata::q4lite::kKvK8V4)
                                     ? strata::q4lite::kKvQ4
                                     : hot_fmt;
            const size_t ext_sb = ((strata::q4lite::attn_state_bytes_ext(attn_shape, max_ctx) + 255) / 256) * 256;
            check_hip(hipMalloc(&d_attn_state_buf, ext_sb * 10), "attn_states_ext");
            strata::q4lite::KvPoolSpec hot_specs[4], cold_specs[4];
            const int n_hot_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, hot_specs);
            size_t hot_layer_bytes = 0, hot_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_hot_pools; ++p) {
                hot_offs[p] = hot_layer_bytes;
                hot_layer_bytes += ((static_cast<size_t>(hot_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(cold_fmt);
            const int n_cold_pools = strata::q4lite::attn_kv_pool_specs(attn_shape, max_ctx, cold_specs);
            size_t cold_layer_bytes = 0, cold_offs[4] = {0, 0, 0, 0};
            for (int p = 0; p < n_cold_pools; ++p) {
                cold_offs[p] = cold_layer_bytes;
                cold_layer_bytes += ((static_cast<size_t>(cold_specs[p].full) + 255) / 256) * 256;
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            // Determine how many QSA layers' KV pools fit in VRAM below OS safe cap (leaving reserve for scratch + prefill)
            int max_vram_layers = 0;
            if (kv_hybrid_vram_layers >= 0) {
                max_vram_layers = std::min(10, kv_hybrid_vram_layers);
            } else {
                size_t free_b = 0, total_b = 0;
                if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                    const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                    size_t cap_mib = 15360;
                    if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                        const long long v = std::atoll(cap_env);
                        if (v >= 4096) cap_mib = static_cast<size_t>(v);
                    }
                    const size_t a_scb_est = strata::q4lite::attn_scratch_bytes(attn_shape, alloc_n, max_ctx);
                    // Reserve decode scratch + prefill workspace + 640 MiB safety margin
                    const size_t reserve_b = a_scb_est + 640ULL * 1024ULL * 1024ULL;
                    const size_t cap_b = cap_mib * 1024ULL * 1024ULL;
                    const size_t avail_b = (cap_b > used_b + reserve_b) ? (cap_b - used_b - reserve_b) : 0;
                    if (hot_layer_bytes > 0) {
                        max_vram_layers = static_cast<int>(std::min<size_t>(10, avail_b / hot_layer_bytes));
                    }
                }
            }
            int a_idx = 0;
            int n_vram = 0, n_ram = 0;
            for (int l = 0; l < kLayers; ++l) {
                if (model.layers()[l].is_qsa) {
                    uint8_t* ext_base = d_attn_state_buf + static_cast<size_t>(a_idx) * ext_sb;
                    uint8_t* kv_base_dev = nullptr;
                    const bool is_vram = (a_idx < max_vram_layers);
                    const int layer_fmt = is_vram ? hot_fmt : cold_fmt;
                    const int n_pools = is_vram ? n_hot_pools : n_cold_pools;
                    const size_t* offs = is_vram ? hot_offs : cold_offs;
                    if (is_vram) {
                        check_hip(hipMalloc(&kv_base_dev, hot_layer_bytes), "hybrid kv vram");
                        d_kv_vram_bufs.push_back(kv_base_dev);
                        ++n_vram;
                    } else {
                        uint8_t* h_ptr = nullptr;
                        check_hip(hipHostMalloc(&h_ptr, cold_layer_bytes, hipHostMallocMapped), "hybrid kv pinned ram");
                        std::memset(h_ptr, 0, cold_layer_bytes);
                        void* d_ptr = nullptr;
                        check_hip(hipHostGetDevicePointer(&d_ptr, h_ptr, 0), "hybrid kv devptr");
                        kv_base_dev = static_cast<uint8_t*>(d_ptr);
                        h_kv_pinned_bufs.push_back(h_ptr);
                        ++n_ram;
                    }
                    uint8_t* pool_ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
                    for (int p = 0; p < n_pools; ++p) pool_ptrs[p] = kv_base_dev + offs[p];
                    strata::q4lite::attn_set_kv_format(layer_fmt);
                    if (!strata::q4lite::attn_state_assign_ext(attn_shape, max_ctx, ext_base, pool_ptrs, n_pools, attn_states[l])) {
                        std::fprintf(stderr, "ERROR: attn_state_assign_ext failed L%d\n", l);
                        std::exit(1);
                    }
                    strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
                    ++a_idx;
                }
            }
            strata::q4lite::attn_set_kv_format(hot_fmt);
            std::fprintf(stderr,
                         "[mix] hybrid KV (%s): hot=%s cold=%s max_ctx=%d | %d/10 QSA layers VRAM (%.1f MiB), %d/10 pinned DDR5 RAM (%.1f MiB), ix_vram=%.1f MiB\n",
                         (cold_fmt != hot_fmt) ? "Step 2" : "Step 1",
                         strata::q4lite::attn_kv_format_name(hot_fmt),
                         strata::q4lite::attn_kv_format_name(cold_fmt),
                         max_ctx,
                         n_vram, static_cast<double>(n_vram) * static_cast<double>(hot_layer_bytes) / 1048576.0,
                         n_ram, static_cast<double>(n_ram) * static_cast<double>(cold_layer_bytes) / 1048576.0,
                         static_cast<double>(ext_sb * 10) / 1048576.0);
        } else {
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
            // Wave 13a: coalesce d_argmax[0..kMaxN-1] + d_keep into one contiguous [kMaxN + 1] buffer
            // so verify_step() reads both in a single 24-byte pinned D2H DMA instead of two transfers.
            static_assert(sizeof(int) == sizeof(int32_t), "int must be 32-bit");
            check_hip(hipMalloc(&d_spec_out, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "d_spec_out");
            d_argmax = d_spec_out;
            d_keep = d_spec_out + kMaxN;
            check_hip(hipHostMalloc(&h_win_ids_pinned, kMaxN * sizeof(int32_t)), "h_win_ids_pinned");
            check_hip(hipHostMalloc(&h_spec_out_pinned, static_cast<size_t>(kMaxN + 1) * sizeof(int32_t)), "h_spec_out_pinned");
            h_argmax_pinned = h_spec_out_pinned;
            h_keep_pinned = h_spec_out_pinned + kMaxN;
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
        // Wave 13a: parse fusion flags unconditionally so prefill_chunks() and N=1 decode
        // honor STRATA_MIX_PF_FUSE / STRATA_MIX_FUSE_DENSE_PROJ / STRATA_MIX_MICRO_FUSE
        // even when speculative decoding is disabled.
        {
            const char* env_fuse_dense = std::getenv("STRATA_MIX_FUSE_DENSE_PROJ");
            use_fuse_dense_proj = (env_fuse_dense && std::atoi(env_fuse_dense) != 0);
            const char* env_micro = std::getenv("STRATA_MIX_MICRO_FUSE");
            use_micro_fuse = (env_micro && std::atoi(env_micro) != 0);
            const char* env_pf = std::getenv("STRATA_MIX_PF_FUSE");
            use_pf_fuse = (env_pf && std::atoi(env_pf) != 0);
        }
        alloc_f(&d_sh_g, N * kIShared, "d_sh_g");
        alloc_f(&d_sh_u, N * kIShared, "d_sh_u");
        alloc_f(&d_sh_a, N * kIShared, "d_sh_a");
        alloc_f(&d_sh_ar, N * kIShared, "d_sh_ar");
        alloc_f(&d_sh_y, N * kD, "d_sh_y");
        alloc_f(&d_logits, N * kV, "d_logits");
        if (!d_argmax) check_hip(hipMalloc(&d_argmax, N * sizeof(int)), "d_argmax");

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
        if (!h_argmax_pinned) check_hip(hipHostMalloc(&h_argmax_pinned, N * sizeof(int)), "h_argmax_pinned");
        check_hip(hipStreamSynchronize(stream), "init sync");
    }

    bool load_lora(const std::string& lhl_path, float user_scale, std::string& err) {
        if (strata::mix::GgufLoraHost::is_gguf_file(lhl_path)) {
            strata::mix::GgufLoraHost g;
            if (!g.load_from_file(lhl_path, kLayers, err)) return false;
            size_t total_bytes = 0;
            auto upload_u16 = [&](const std::vector<uint16_t>& v, uint16_t*& dst, const char* tag) {
                if (v.empty()) return;
                const size_t nb = v.size() * sizeof(uint16_t);
                check_hip(hipMalloc(&dst, nb), tag);
                check_hip(hipMemcpy(dst, v.data(), nb, hipMemcpyHostToDevice), tag);
                total_bytes += nb;
            };
            if (g.lm_head.rank > 0 && !g.lm_head.a_f16.empty() && !g.lm_head.b_f16.empty()) {
                upload_u16(g.lm_head.a_f16, d_lora_A, "gguf lm_head A");
                upload_u16(g.lm_head.b_f16, d_lora_B, "gguf lm_head B");
                const size_t z_bytes = static_cast<size_t>(kMaxN) * g.lm_head.rank * sizeof(float);
                check_hip(hipMalloc(&d_lora_z, z_bytes), "gguf lm_head z");
                total_bytes += z_bytes;
                lora_rank = g.lm_head.rank;
                lora_eff_scale = (g.alpha_default > 0.0f) ? (user_scale * g.alpha_default / static_cast<float>(g.lm_head.rank)) : user_scale;
            }
            layer_loras.assign(static_cast<size_t>(kLayers), LayerLoraGpu{});
            int n_active_layers = 0;
            for (int il = 0; il < kLayers; ++il) {
                const auto& src = g.layers[il];
                auto& dst = layer_loras[il];
                bool any = false;
                if (src.attn_out.rank > 0) {
                    upload_u16(src.attn_out.a_f16, dst.attn_A, "gguf attn A");
                    upload_u16(src.attn_out.b_f16, dst.attn_B, "gguf attn B");
                    dst.attn_r = src.attn_out.rank;
                    any = true;
                }
                if (src.sh_down.rank > 0) {
                    upload_u16(src.sh_down.a_f16, dst.sh_A, "gguf sh A");
                    upload_u16(src.sh_down.b_f16, dst.sh_B, "gguf sh B");
                    dst.sh_r = src.sh_down.rank;
                    any = true;
                }
                if (src.moe_down.rank > 0) {
                    upload_u16(src.moe_down.a_f16, dst.moe_A, "gguf moe A");
                    upload_u16(src.moe_down.b_f16, dst.moe_B, "gguf moe B");
                    dst.moe_r = src.moe_down.rank;
                    any = true;
                }
                if (any) ++n_active_layers;
            }
            if (n_active_layers > 0) {
                const size_t lz_bytes = static_cast<size_t>(kMaxN) * 512 * sizeof(float);
                check_hip(hipMalloc(&d_layer_lora_z, lz_bytes), "d_layer_lora_z");
                check_hip(hipMalloc(&d_layer_lora_z2, lz_bytes), "d_layer_lora_z2");
                total_bytes += 2 * lz_bytes;
                layer_lora_scale = user_scale;
                has_layer_lora = true;
            }
            lora_mib = static_cast<double>(total_bytes) / 1048576.0;
            std::fprintf(stderr, "GGUF LORA LOADED: %s (layers=%d, lm_head_r=%d, %.2f MiB FP16 VRAM, scale=%.3f)\n",
                         lhl_path.c_str(), n_active_layers, lora_rank, lora_mib, user_scale);
            return true;
        }
        strata::kernels::lm_head_lora::LmHeadLora lora;
        if (!lora.load_from_file(lhl_path, &err)) return false;
        if (lora.n_embd != static_cast<uint32_t>(kD) || lora.n_vocab != static_cast<uint32_t>(kV)) {
            err = "lhl shape mismatch: expected (" + std::to_string(kD) + "," + std::to_string(kV) +
                  "), got (" + std::to_string(lora.n_embd) + "," + std::to_string(lora.n_vocab) + ")";
            return false;
        }
        if (lora.rank == 0 || lora.rank > 64) {
            err = "lhl rank out of supported GPU range (1..64): " + std::to_string(lora.rank);
            return false;
        }
        std::vector<uint16_t> a_f16, b_f16;
        const uint16_t* a_ptr = nullptr;
        const uint16_t* b_ptr = nullptr;
        if (lora.dtype == strata::kernels::lm_head_lora::LhlDtype::F16) {
            a_ptr = lora.a_f16.data();
            b_ptr = lora.b_f16.data();
        } else {
            a_f16.resize(lora.a_f32.size());
            b_f16.resize(lora.b_f32.size());
            for (size_t i = 0; i < lora.a_f32.size(); ++i) a_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.a_f32[i]);
            for (size_t i = 0; i < lora.b_f32.size(); ++i) b_f16[i] = strata::kernels::lm_head_lora::f16_bits_from_f32(lora.b_f32[i]);
            a_ptr = a_f16.data();
            b_ptr = b_f16.data();
        }
        const size_t a_bytes = static_cast<size_t>(lora.rank) * kD * sizeof(uint16_t);
        const size_t b_bytes = static_cast<size_t>(kV) * lora.rank * sizeof(uint16_t);
        const size_t z_bytes = static_cast<size_t>(kMaxN) * lora.rank * sizeof(float);
        check_hip(hipMalloc(&d_lora_A, a_bytes), "d_lora_A");
        check_hip(hipMalloc(&d_lora_B, b_bytes), "d_lora_B");
        check_hip(hipMalloc(&d_lora_z, z_bytes), "d_lora_z");
        check_hip(hipMemcpy(d_lora_A, a_ptr, a_bytes, hipMemcpyHostToDevice), "lora A h2d");
        check_hip(hipMemcpy(d_lora_B, b_ptr, b_bytes, hipMemcpyHostToDevice), "lora B h2d");
        lora_rank = static_cast<int>(lora.rank);
        lora_eff_scale = lora.effective_scale(user_scale);
        lora_mib = static_cast<double>(a_bytes + b_bytes + z_bytes) / 1048576.0;
        return true;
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
                // Zero-copy GDN verify: write QKV and Z directly into gdn_vb[il], eliminating 60 D2D memcpys/round.
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_pair_batch_f32(
                        L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, gdn_vb[il].qkv, L.gdn.qkv.N,
                        L.gdn.z.d_codes, L.gdn.z.d_scale, gdn_vb[il].z, L.gdn.z.N,
                        d_xr, N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, gdn_vb[il].qkv,
                                                             N, L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                             kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, gdn_vb[il].z,
                                                             N, L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                             kMadA, kMadB, stream);
                }
                if (use_micro_fuse) {
                    strata::kernels::mix_gdn_ab_gates_batch_f32(
                        L.gdn.a, L.gdn.b, d_x, L.gdn.dt_bias, L.gdn.ssm_a,
                        gdn_vb[il].gate, gdn_vb[il].beta, N, gdn_shape.hv, kD, stream);
                } else {
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, N, d_a, d_b, stream);
                    strata::kernels::mix_gdn_gates_f32(d_a, d_b, L.gdn.dt_bias, L.gdn.ssm_a,
                                                       gdn_vb[il].gate, gdn_vb[il].beta, gdn_shape.hv, N, stream);
                }
                strata::kernels::gdn_conv_l2_multi(gdn_states[il].hist, gdn_vb[il].qkv, L.gdn.conv, gdn_vb[il].h,
                                                   gdn_shape.conv_dim(), 2 * gdn_shape.hk, kEps, N, stream);
                strata::kernels::gdn_step_norm_multi(gdn_states[il].S, gdn_vb[il].h, gdn_shape.conv_dim(),
                                                     gdn_vb[il].gate, gdn_vb[il].beta, gdn_vb[il].z, L.gdn.norm,
                                                     kEps, d_mix_out, gdn_shape.hk, gdn_shape.hv, N, nullptr, stream);
                gdn_vb[il].n = N;
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                         N, L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && layer_loras[il].attn_r > 0) {
                    strata::kernels::mix_dense_lora_add_f16_f32(
                        layer_loras[il].attn_A, layer_loras[il].attn_B, d_mix_out, d_layer_lora_z, d_y,
                        N, kD, layer_loras[il].attn_r, 4096, layer_lora_scale, stream);
                }
            } else {
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_triple_batch_f32(
                        L.attn.q.d_codes, L.attn.q.d_scale, d_qkv, L.attn.q.N,
                        L.attn.k.d_codes, L.attn.k.d_scale, d_k, L.attn.k.N,
                        L.attn.v.d_codes, L.attn.v.d_scale, d_v, L.attn.v.N,
                        d_xr, N, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16, kMadA, kMadB, stream);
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
                }
                strata::kernels::mix_bf16_gemv_batch_f32(L.attn.ix_qk.d_w, d_x, d_ixqk, N, L.attn.ix_qk.N, L.attn.ix_qk.K, stream);

                strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                if (!strata::q4lite::attn_window_dev(attn_shape, aw, attn_states[il], attn_scratch, attn_win_dev, attn_vb[il],
                                                     N, d_qkv, d_k, d_v, d_ixqk, d_mix_out, stream, err, /*preserve_tail=*/true)) {
                    std::fprintf(stderr, "ERROR: attn_window_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
                strata::kernels::mix_fwht128_batch_f32(d_mix_out, d_mix_rot, N, 4096, stream);
                strata::kernels::mix_mad1_gemv_batch_f32(L.attn.o.d_codes, L.attn.o.d_scale, d_mix_rot, d_y,
                                                         N, L.attn.o.N, L.attn.o.K, L.attn.o.bits, L.attn.o.group_bf16,
                                                         kMadA, kMadB, stream);
                if (has_layer_lora && layer_loras[il].attn_r > 0) {
                    strata::kernels::mix_dense_lora_add_f16_f32(
                        layer_loras[il].attn_A, layer_loras[il].attn_B, d_mix_out, d_layer_lora_z, d_y,
                        N, kD, layer_loras[il].attn_r, 4096, layer_lora_scale, stream);
                }
            }
            strata::q4lite::gpu::hc_inject(d_h, d_y, d_raw, N, kHc, kD, stream);

            hc_read_batch(L.hc_mlp, N);
            strata::kernels::mix_fwht128_batch_f32(d_x, d_xr, N, kD, stream);

            (void)hipEventRecord(ev_fork, stream);
            (void)hipStreamWaitEvent(stream2, ev_fork, 0);

            if (use_fuse_dense_proj) {
                strata::kernels::mix_mad1_gemv_pair_batch_f32(
                    L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_sh_g, L.moe.sh_gate.N,
                    L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_sh_u, L.moe.sh_up.N,
                    d_xr, N, L.moe.sh_gate.K, L.moe.sh_gate.bits, L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            } else {
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                         N, L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                         L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
                strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                         N, L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                         L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            }
            const bool need_sh_lora = (has_layer_lora && layer_loras[il].sh_r > 0);
            if (use_micro_fuse && !need_sh_lora) {
                strata::kernels::mix_swiglu_fwht128_batch_f32(d_sh_g, d_sh_u, d_sh_ar, N, kIShared, stream2);
            } else {
                strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, N * kIShared, stream2);
                strata::kernels::mix_fwht128_batch_f32(d_sh_a, d_sh_ar, N, kIShared, stream2);
            }
            strata::kernels::mix_mad1_gemv_batch_f32(L.moe.sh_down.d_codes, L.moe.sh_down.d_scale, d_sh_ar, d_sh_y,
                                                     N, L.moe.sh_down.N, L.moe.sh_down.K, L.moe.sh_down.bits,
                                                     L.moe.sh_down.group_bf16, kMadA, kMadB, stream2);
            if (need_sh_lora) {
                strata::kernels::mix_dense_lora_add_f16_f32(
                    layer_loras[il].sh_A, layer_loras[il].sh_B, d_sh_a, d_layer_lora_z2, d_sh_y,
                    N, kD, layer_loras[il].sh_r, kIShared, layer_lora_scale, stream2);
            }
            (void)hipEventRecord(ev_join, stream2);

            strata::q4lite::gpu::router_fused(L.moe.gate, d_x, L.moe.sh_gate_w,
                                              kNExp, kD, kTopK, /*norm_topk=*/true, N,
                                              d_rlog, d_sg, d_ridx, d_rw, d_rctr, stream);

            if (use_dedup_moe && N >= 2 && N <= 4) {
                strata::kernels::mix_mad1_moe_topk_dedup_batch_f32(
                    L.d_gate_up_table, L.d_down_table, d_ridx, /*d_x=*/nullptr, d_xr,
                    d_gu, d_hrot, d_down_tmp, d_dedup_plan, N, kTopK, kD, kIMoe, kMadA, kMadB, stream);
                if (has_layer_lora && layer_loras[il].moe_r == 2) {
                    strata::kernels::mix_moe_lora_down_r2_add_f16_f32(
                        layer_loras[il].moe_A, layer_loras[il].moe_B, d_gu, d_ridx, d_down_tmp,
                        N, kTopK, kIMoe, kD, layer_lora_scale, stream);
                }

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

        // Final mixer + lm_head (+ optional GPU LoRA) + argmax + greedy accept on device
        hc_read_batch(model.mixer(), N);
        const auto& head = model.lm_head();
        strata::kernels::mix_i8_bf16g_gemv_batch_f32(head.d_codes, head.d_scale_bf16, d_x, d_logits, N, head.N, head.K, stream);
        if (d_lora_A && d_lora_B && lora_rank > 0) {
            strata::kernels::mix_lm_head_lora_add_f16_f32(
                d_lora_A, d_lora_B, d_x, d_lora_z, d_logits, N, head.N, lora_rank, head.K, lora_eff_scale, stream);
        }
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
                if (!strata::q4lite::attn_window_commit_dev(attn_shape, aw, attn_states[il], attn_win_dev, attn_vb[il], N, d_keep, stream, err, /*tail_preserved=*/true)) {
                    std::fprintf(stderr, "ERROR: attn_window_commit_dev L%d: %s\n", il, err.c_str());
                    std::exit(1);
                }
            }
        }
    }

    void verify_step(const int32_t* win_ids, int N, int32_t* out_am, int& out_keep) {
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "verify wait step h2d");
            step_h2d_inflight = false;
        }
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

        // Wave 13a: single coalesced D2H DMA for d_argmax[0..kMaxN-1] + d_keep (24 bytes).
        check_hip(hipMemcpyAsync(h_spec_out_pinned, d_spec_out,
                                 static_cast<size_t>(kMaxN + 1) * sizeof(int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  "spec_out D2H");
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
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_pair_batch_f32(
                        L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_qkv, L.gdn.qkv.N,
                        L.gdn.z.d_codes, L.gdn.z.d_scale, d_z, L.gdn.z.N,
                        d_xr, 1, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_gemv_f32(L.gdn.qkv.d_codes, L.gdn.qkv.d_scale, d_xr, d_qkv,
                                                       L.gdn.qkv.N, L.gdn.qkv.K, L.gdn.qkv.bits, L.gdn.qkv.group_bf16,
                                                       kMadA, kMadB, stream);
                    strata::kernels::mix_mad1_gemv_f32(L.gdn.z.d_codes, L.gdn.z.d_scale, d_xr, d_z,
                                                       L.gdn.z.N, L.gdn.z.K, L.gdn.z.bits, L.gdn.z.group_bf16,
                                                       kMadA, kMadB, stream);
                }
                if (use_micro_fuse) {
                    strata::kernels::mix_gdn_ab_gates_batch_f32(
                        L.gdn.a, L.gdn.b, d_x, L.gdn.dt_bias, L.gdn.ssm_a,
                        gdn_scratch.gate, gdn_scratch.beta, 1, gdn_shape.hv, kD, stream);
                    strata::kernels::fused_gdn_conv_l2(
                        gdn_states[il].hist, d_qkv, L.gdn.conv, gdn_scratch.h,
                        gdn_shape.conv_dim(), 2 * gdn_shape.hk, kEps, stream);
                    strata::kernels::fused_gdn_step_norm(
                        gdn_states[il].S, gdn_scratch.h,
                        gdn_scratch.h + static_cast<size_t>(gdn_shape.hk) * gdn_shape.S,
                        gdn_scratch.h + static_cast<size_t>(2 * gdn_shape.hk) * gdn_shape.S,
                        gdn_scratch.gate, gdn_scratch.beta, d_z, L.gdn.norm, kEps,
                        d_mix_out, gdn_shape.hk, gdn_shape.hv, stream);
                } else {
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, d_x, 1, d_a, d_b, stream);

                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], gdn_scratch,
                                                 d_qkv, d_z, d_a, d_b, 1, d_mix_out, stream, err)) {
                        std::fprintf(stderr, "ERROR: gdn_run L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                }
                strata::kernels::mix_fwht128_f32(d_mix_out, d_mix_rot, 4096, stream);
                strata::kernels::mix_mad1_gemv_f32(L.gdn.out.d_codes, L.gdn.out.d_scale, d_mix_rot, d_y,
                                                   L.gdn.out.N, L.gdn.out.K, L.gdn.out.bits, L.gdn.out.group_bf16,
                                                   kMadA, kMadB, stream);
            } else {
                if (use_fuse_dense_proj) {
                    strata::kernels::mix_mad1_gemv_triple_batch_f32(
                        L.attn.q.d_codes, L.attn.q.d_scale, d_qkv, L.attn.q.N,
                        L.attn.k.d_codes, L.attn.k.d_scale, d_k, L.attn.k.N,
                        L.attn.v.d_codes, L.attn.v.d_scale, d_v, L.attn.v.N,
                        d_xr, 1, L.attn.q.K, L.attn.q.bits, L.attn.q.group_bf16, kMadA, kMadB, stream);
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
                }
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

            if (use_fuse_dense_proj) {
                strata::kernels::mix_mad1_gemv_pair_batch_f32(
                    L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_sh_g, L.moe.sh_gate.N,
                    L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_sh_u, L.moe.sh_up.N,
                    d_xr, 1, L.moe.sh_gate.K, L.moe.sh_gate.bits, L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
            } else {
                strata::kernels::mix_mad1_gemv_f32(L.moe.sh_gate.d_codes, L.moe.sh_gate.d_scale, d_xr, d_sh_g,
                                                   L.moe.sh_gate.N, L.moe.sh_gate.K, L.moe.sh_gate.bits,
                                                   L.moe.sh_gate.group_bf16, kMadA, kMadB, stream2);
                strata::kernels::mix_mad1_gemv_f32(L.moe.sh_up.d_codes, L.moe.sh_up.d_scale, d_xr, d_sh_u,
                                                   L.moe.sh_up.N, L.moe.sh_up.K, L.moe.sh_up.bits,
                                                   L.moe.sh_up.group_bf16, kMadA, kMadB, stream2);
            }
            if (use_micro_fuse) {
                strata::kernels::mix_swiglu_fwht128_batch_f32(d_sh_g, d_sh_u, d_sh_ar, 1, kIShared, stream2);
            } else {
                strata::kernels::mix_swiglu_mul_f32(d_sh_g, d_sh_u, d_sh_a, kIShared, stream2);
                strata::kernels::mix_fwht128_f32(d_sh_a, d_sh_ar, kIShared, stream2);
            }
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
            if (d_lora_A && d_lora_B && lora_rank > 0) {
                strata::kernels::mix_lm_head_lora_add_f16_f32(
                    d_lora_A, d_lora_B, d_x, d_lora_z, d_logits, 1, head.N, lora_rank, head.K, lora_eff_scale, stream);
            }
            strata::q4lite::gpu::argmax_rows_q4(d_logits, 1, kV, d_argmax, 0, stream);
        }
    }

    int step(int32_t token_id, bool want_next, bool debug = false) {
        if (step_h2d_inflight) {
            check_hip(hipEventSynchronize(ev_step_h2d), "step wait prev h2d");
            step_h2d_inflight = false;
        }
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

        // Wave 15a: For want_next==false (eager prefill), guard pinned H2D buffers with a
        // lightweight event instead of stalling the entire GPU stream on every token.
        static const bool eager_step_sync = []() {
            const char* v = std::getenv("STRATA_MIX_EAGER_STEP_SYNC");
            return v && std::atoi(v) != 0;
        }();
        if (!want_next && !eager_step_sync && ev_step_h2d) {
            check_hip(hipEventRecord(ev_step_h2d, stream), "step record h2d");
            step_h2d_inflight = true;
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
            if (eager_step_sync || !ev_step_h2d) {
                check_hip(hipStreamSynchronize(stream), "prefill step sync");
            }
            return -1;
        }
        check_hip(hipMemcpyAsync(h_argmax_pinned, d_argmax, sizeof(int), hipMemcpyDeviceToHost, stream), "argmax D2H");
        check_hip(hipStreamSynchronize(stream), "step sync");
        return *h_argmax_pinned;
    }

    // Batched Prefill (Wave 4E): chunked C<=2048 tokens using mix.mad1 -> FP16 dequant + RDNA3 WMMA GEMM.
    // Allocates temporary workspace on entry and frees it immediately on exit so decode VRAM is untouched.
    // Supports Avalon dynamic ubatch (STRATA_MIX_DYNAMIC_UBATCH=1 or max_chunk == -1) clamped to OS safe cap.
    void prefill_chunks(const int32_t* ids, int total_n, int max_chunk) {
        if (total_n <= 0) return;
        static const bool env_dyn_ubatch = []() {
            const char* v = std::getenv("STRATA_MIX_DYNAMIC_UBATCH");
            return v && std::atoi(v) != 0;
        }();
        const bool use_dyn_ubatch = (max_chunk < 0) || env_dyn_ubatch;
        int eff_chunk = (max_chunk > 0) ? max_chunk : 2048;
        if (use_dyn_ubatch) {
            size_t free_b = 0, total_b = 0;
            if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                static const size_t cap_mib = []() -> size_t {
                    size_t cap = 15360;
                    if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                        const long long v = std::atoll(cap_env);
                        if (v >= 4096) cap = static_cast<size_t>(v);
                    }
                    return cap;
                }();
                // Keep 512 MiB safety margin below OS safe cap (zero GTT spill / 0-SSD invariant)
                const size_t safe_ceiling_b = (cap_mib > 512 ? (cap_mib - 512) : cap_mib) * 1024ULL * 1024ULL;
                const size_t headroom_b = (safe_ceiling_b > used_b) ? (safe_ceiling_b - used_b) : 0;
                const size_t fixed_b = 32ULL * 1024ULL * 1024ULL + 16ULL * 1024ULL * 1024ULL; // p_w_bf16 + hipBLAS/alloc pad
                int best_c = 128;
                const int candidates[] = {2048, 1536, 1024, 768, 512, 384, 256, 128};
                for (int cand : candidates) {
                    if (cand > total_n && cand > 128) continue;
                    const size_t cc = static_cast<size_t>(cand);
                    // Exact prefill workspace bytes for cand tokens
                    size_t ws = fixed_b;
                    ws += std::max(cc * kHD, cc * kTopK * kD) * 2ULL; // p_x_bf16
                    ws += cc * (kD + kHD + kHD + kHcRank + kHD + kHc + 3ULL * kD + 8192 + 4096 + 32 + 32
                                + 4096 + 4096 + 512 + 512 + 640 + kNExp + kTopK + 1 + 2ULL * kTopK
                                + 4ULL * kIShared + kD + kTopK * (kD + 2ULL * kIMoe + kIMoe + kD) + kD) * 4ULL;
                    ws += cc * (2ULL * kTopK + 1ULL) * 4ULL + (cc * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
                    if (has_ple) ws += cc * (kPleDim + 5ULL * kHD + kD) * 4ULL;
                    ws += strata::q4lite::gdn_scratch_bytes(gdn_shape, cand);
                    ws += strata::q4lite::attn_scratch_bytes(attn_shape, cand, max_ctx);
                    if (ws <= headroom_b) {
                        best_c = cand;
                        break;
                    }
                }
                eff_chunk = best_c;
                std::fprintf(stderr, "[mix] dynamic ubatch: used=%.0f MiB cap=%zu MiB headroom=%.0f MiB -> chunk=%d\n",
                             static_cast<double>(used_b) / (1024.0 * 1024.0), cap_mib,
                             static_cast<double>(headroom_b) / (1024.0 * 1024.0), eff_chunk);
            }
        }
        const int Cmax = std::min(total_n, std::max(1, eff_chunk));

        hipblasHandle_t blas = nullptr;
        if (hipblasCreate(&blas) != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "ERROR: hipblasCreate failed\n");
            std::exit(1);
        }
        (void)hipblasSetStream(blas, stream);

        // Temporary prefill buffers (freed at end of prefill_chunks)
        const size_t C = static_cast<size_t>(Cmax);
        auto af = [](float** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(float)), w); };
        auto ab = [](uint16_t** p, size_t n, const char* w) { check_hip(hipMalloc(p, n * sizeof(uint16_t)), w); };

        uint16_t *p_w_bf16 = nullptr, *p_x_bf16 = nullptr;
        ab(&p_w_bf16, 8192ULL * 2048ULL, "pf w_bf16");        // 32 MiB reusable weight tile
        ab(&p_x_bf16, std::max(C * kHD, C * kTopK * kD), "pf x_bf16");

        float *p_emb = nullptr, *p_h = nullptr, *p_hn = nullptr, *p_t = nullptr, *p_u = nullptr, *p_raw = nullptr;
        float *p_x = nullptr, *p_xr = nullptr, *p_y = nullptr;
        float *p_qkv = nullptr, *p_z = nullptr, *p_a = nullptr, *p_b = nullptr, *p_mout = nullptr, *p_mrot = nullptr;
        float *p_k = nullptr, *p_v = nullptr, *p_ix = nullptr;
        float *p_rlog = nullptr, *p_sg = nullptr;
        float *p_shg = nullptr, *p_shu = nullptr, *p_sha = nullptr, *p_shar = nullptr, *p_shy = nullptr;
        float *p_moe_in = nullptr, *p_gu = nullptr, *p_hrot = nullptr, *p_dn_out = nullptr, *p_moe_out = nullptr;
        float *p_ple_emb = nullptr, *p_ple_key = nullptr, *p_ple_kn = nullptr, *p_ple_qn = nullptr;
        float *p_ple_val = nullptr, *p_ple_gv = nullptr, *p_ple_gvn = nullptr;
        uint32_t* p_route_d2h = nullptr;
        uint8_t* p_moe_meta = nullptr;
        int32_t* p_gpu_route_plan = nullptr;
        unsigned int *p_rctr = nullptr;
        float *p_lora_z = nullptr;
        uint16_t *p_lora_z16 = nullptr;

        af(&p_emb, C * kD, "pf emb"); af(&p_h, C * kHD, "pf h"); af(&p_hn, C * kHD, "pf hn");
        af(&p_t, C * kHcRank, "pf t"); af(&p_u, C * kHD, "pf u"); af(&p_raw, C * kHc, "pf raw");
        af(&p_x, C * kD, "pf x"); af(&p_xr, C * kD, "pf xr"); af(&p_y, C * kD, "pf y");
        af(&p_qkv, C * 8192, "pf qkv"); af(&p_z, C * 4096, "pf z"); af(&p_a, C * 32, "pf a"); af(&p_b, C * 32, "pf b");
        af(&p_mout, C * 4096, "pf mout"); af(&p_mrot, C * 4096, "pf mrot");
        af(&p_k, C * 512, "pf k"); af(&p_v, C * 512, "pf v"); af(&p_ix, C * 640, "pf ix");
        auto align8 = [](size_t x) -> size_t { return (x + 7u) & ~size_t(7u); };
        const size_t moe_meta_max_bytes =
            align8(static_cast<size_t>(has_layer_lora ? 3 : 2) * C * kTopK * sizeof(int32_t)) +
            (C * kTopK + kNExp) * sizeof(strata::kernels::Mix1PrefillTask);
        af(&p_rlog, C * kNExp, "pf rlog"); af(&p_sg, C, "pf sg");
        check_hip(hipMalloc(&p_route_d2h, 2 * C * kTopK * sizeof(uint32_t)), "pf route_d2h");
        check_hip(hipMalloc(&p_rctr, C * sizeof(unsigned int)), "pf rctr");
        check_hip(hipMemsetAsync(p_rctr, 0, C * sizeof(unsigned int), stream), "pf rctr 0");
        check_hip(hipMalloc(&p_moe_meta, moe_meta_max_bytes), "pf moe_meta");
        af(&p_shg, C * kIShared, "pf shg"); af(&p_shu, C * kIShared, "pf shu");
        af(&p_sha, C * kIShared, "pf sha"); af(&p_shar, C * kIShared, "pf shar"); af(&p_shy, C * kD, "pf shy");
        af(&p_moe_in, C * kTopK * kD, "pf moe_in");
        af(&p_gu, C * kTopK * 2 * kIMoe, "pf gu");
        af(&p_hrot, C * kTopK * kIMoe, "pf hrot");
        af(&p_dn_out, C * kTopK * kD, "pf dn_out");
        af(&p_moe_out, C * kD, "pf moe_out");
        if (has_ple) {
            af(&p_ple_emb, C * kPleDim, "pf ple_emb");
            af(&p_ple_key, C * kHD, "pf ple_key"); af(&p_ple_kn, C * kHD, "pf ple_kn");
            af(&p_ple_qn, C * kHD, "pf ple_qn"); af(&p_ple_val, C * kD, "pf ple_val");
            af(&p_ple_gv, C * kHD, "pf ple_gv"); af(&p_ple_gvn, C * kHD, "pf ple_gvn");
        }
        if (has_layer_lora) {
            af(&p_lora_z, C * 512ULL, "pf lora_z");
            ab(&p_lora_z16, C * 512ULL, "pf lora_z16");
        }

        // GDN & Attn chunk scratch for Cmax
        uint8_t *p_gdn_sc_buf = nullptr, *p_attn_sc_buf = nullptr;
        strata::q4lite::GdnScratch pf_gdn_sc{};
        strata::q4lite::AttnScratch pf_attn_sc{};
        check_hip(hipMalloc(&p_gdn_sc_buf, strata::q4lite::gdn_scratch_bytes(gdn_shape, Cmax)), "pf gdn_sc");
        strata::q4lite::gdn_scratch_assign(gdn_shape, Cmax, p_gdn_sc_buf, pf_gdn_sc);
        check_hip(hipMalloc(&p_attn_sc_buf, strata::q4lite::attn_scratch_bytes(attn_shape, Cmax, max_ctx)), "pf attn_sc");
        strata::q4lite::attn_scratch_assign(attn_shape, Cmax, max_ctx, p_attn_sc_buf, pf_attn_sc);

        static const bool use_pf_combine = []() {
            const char* v = std::getenv("STRATA_MIX_PF_COMBINE");
            return v && std::atoi(v) != 0;
        }();
        static const bool use_pf_async_ple = []() {
            const char* v = std::getenv("STRATA_MIX_PF_ASYNC_PLE");
            return v && std::atoi(v) != 0;
        }();
        static const bool use_pf_gpu_route_plan = []() {
            const char* v = std::getenv("STRATA_MIX_PF_GPU_ROUTE_PLAN");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (use_pf_gpu_route_plan) {
            check_hip(hipMalloc(&p_gpu_route_plan, static_cast<size_t>(4 * kNExp + 3) * sizeof(int32_t)), "pf gpu_route_plan");
        }
        float *h_emb_p[2] = {nullptr, nullptr}, *h_ple_p[2] = {nullptr, nullptr};
        check_hip(hipHostMalloc(&h_emb_p[0], C * kD * sizeof(float)), "pf h_emb0");
        if (use_pf_async_ple) check_hip(hipHostMalloc(&h_emb_p[1], C * kD * sizeof(float)), "pf h_emb1");
        if (has_ple) {
            check_hip(hipHostMalloc(&h_ple_p[0], C * kPleDim * sizeof(float)), "pf h_ple0");
            if (use_pf_async_ple) check_hip(hipHostMalloc(&h_ple_p[1], C * kPleDim * sizeof(float)), "pf h_ple1");
        }

        uint32_t* h_route_d2h_p = nullptr;
        uint8_t* h_moe_meta_p = nullptr;
        check_hip(hipHostMalloc(&h_route_d2h_p, 2 * C * kTopK * sizeof(uint32_t)), "pf h_route_d2h");
        check_hip(hipHostMalloc(&h_moe_meta_p, moe_meta_max_bytes), "pf h_moe_meta");
        std::vector<uint32_t> h_ple_rows_buf[2];
        h_ple_rows_buf[0].resize(C * 16);
        if (use_pf_async_ple) h_ple_rows_buf[1].resize(C * 16);
        int exp_cnt[kNExp];
        int exp_off[kNExp + 1];
        int exp_cur[kNExp];

        static const bool use_wmma_64x32 = []() {
            const char* v = std::getenv("STRATA_MIX_WMMA_64X32");
            return v && std::atoi(v) != 0;
        }();
        static const bool use_pf_hc_fuse = []() {
            const char* v = std::getenv("STRATA_MIX_PF_HC_FUSE");
            return v && std::atoi(v) != 0;
        }();
        const float alpha = 1.0f, beta = 0.0f;
        auto f16_gemm_pre = [&](const uint16_t* d_w_f16, const uint16_t* d_in_f16, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (((N_out >= 64 && (N_out & 63) == 0) || (use_wmma_64x32 && N_out >= 32 && (N_out & 31) == 0)) && (K_in & 31) == 0) {
                strata::kernels::mix_f16_wmma_gemm_f32(d_in_f16, d_w_f16, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            hipblasStatus_t st = hipblasGemmEx(
                blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                N_out, M_rows, K_in, &alpha,
                d_w_f16, HIP_R_16F, K_in,
                d_in_f16, HIP_R_16F, K_in, &beta,
                d_out_f32, HIP_R_32F, N_out,
                HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            if (st != HIPBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "ERROR: hipblasGemmEx(FP16) failed (%d)\n", static_cast<int>(st));
                std::exit(1);
            }
        };
        auto f16_gemm = [&](const uint16_t* d_w_f16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            f16_gemm_pre(d_w_f16, p_x_bf16, d_out_f32, M_rows, N_out, K_in);
        };
        auto bf16_gemm = [&](const uint16_t* d_w_bf16, const float* d_in_f32, float* d_out_f32, int M_rows, int N_out, int K_in) {
            if (N_out <= 16 && (K_in & 3) == 0) {
                strata::kernels::mix_bf16_gemm_small_n_f32(d_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in, stream);
                return;
            }
            strata::kernels::mix_bf16_to_f16_f32(d_w_bf16, p_w_bf16, N_out * K_in, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, N_out, K_in);
        };
        auto mad1_gemm = [&](const strata::core::Mix1Mad1Matrix& m, const float* d_in_f32, float* d_out_f32, int M_rows) {
            constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
            constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm(p_w_bf16, d_in_f32, d_out_f32, M_rows, m.N, m.K);
        };
        auto mad1_gemm_pre = [&](const strata::core::Mix1Mad1Matrix& m, const uint16_t* d_in_f16, float* d_out_f32, int M_rows) {
            constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
            constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;
            strata::kernels::mix_mad1_dequant_to_f16_f32(
                m.d_codes, m.d_scale, p_w_bf16, m.N, m.K, m.bits, m.group_bf16, kMadA, kMadB, stream);
            f16_gemm_pre(p_w_bf16, d_in_f16, d_out_f32, M_rows, m.N, m.K);
        };
        auto pf_dense_lora_add = [&](const uint16_t* d_A_f16, const uint16_t* d_B_f16,
                                     const float* d_in_f32, float* d_out_f32,
                                     int M_rows, int N_out, int R, int K_in, float scale) {
            if (!d_A_f16 || !d_B_f16 || R <= 0 || scale == 0.0f) return;
            strata::kernels::mix_f32_to_f16_f32(d_in_f32, p_x_bf16, M_rows * K_in, stream);
            const float a1 = 1.0f, b0 = 0.0f, b1 = 1.0f;
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          R, M_rows, K_in, &a1,
                          d_A_f16, HIP_R_16F, K_in,
                          p_x_bf16, HIP_R_16F, K_in, &b0,
                          p_lora_z, HIP_R_32F, R,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
            strata::kernels::mix_f32_to_f16_f32(p_lora_z, p_lora_z16, M_rows * R, stream);
            hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
                          N_out, M_rows, R, &scale,
                          d_B_f16, HIP_R_16F, R,
                          p_lora_z16, HIP_R_16F, R, &b1,
                          d_out_f32, HIP_R_32F, N_out,
                          HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT);
        };
        auto hc_read_pf = [&](const strata::core::Mix1HcWeights& hw, int M_rows) {
            if (use_pf_hc_fuse) {
                strata::kernels::mix_hc_norm_f32_f16(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, p_x_bf16, stream);
                strata::kernels::mix_bf16_to_f16_f32(hw.down.d_w, p_w_bf16, kHcRank * kHD, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_t, M_rows, kHcRank, kHD);
                strata::kernels::mix_hc_down_act_f16(p_t, p_x_bf16, M_rows, kHcRank, kHc, stream);
                if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
                strata::kernels::mix_bf16_to_f16_f32(hw.up.d_w, p_w_bf16, kHD * kHcRank, stream);
                f16_gemm_pre(p_w_bf16, p_x_bf16, p_u, M_rows, kHD, kHcRank);
                strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
                return;
            }
            strata::q4lite::gpu::hc_norm(p_h, hw.norm, M_rows, kHc, kD, kEps, p_hn, stream);
            bf16_gemm(hw.down.d_w, p_hn, p_t, M_rows, kHcRank, kHD);
            strata::q4lite::gpu::hc_down_act(p_t, M_rows, kHcRank, kHc, stream);
            if (hw.inject.d_w) bf16_gemm(hw.inject.d_w, p_hn, p_raw, M_rows, kHc, kHD);
            bf16_gemm(hw.up.d_w, p_t, p_u, M_rows, kHD, kHcRank);
            strata::q4lite::gpu::hc_mix(p_u, p_hn, M_rows, kHc, kD, p_x, stream);
        };

        static const bool use_pf_wmma_v2 = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_V2");
            return v && std::atoi(v) != 0;
        }();
        static const bool use_pf_wmma_router = []() {
            const char* v = std::getenv("STRATA_MIX_PF_WMMA_ROUTER");
            return v && std::atoi(v) != 0;
        }();
        const int moe_tile = use_pf_wmma_v2 ? 64 : 32;
        std::string err;
        constexpr uint32_t kMadA = strata::artifact::kMix1MadADefault;
        constexpr uint32_t kMadB = strata::artifact::kMix1MadBDefault;

        auto prep_chunk_host = [&](int c_off, int c_n, int buf_idx) {
            for (int i = 0; i < c_n; ++i) {
                model.embed_row_f32(ids[c_off + i], h_emb_p[buf_idx] + static_cast<size_t>(i) * kD);
            }
            if (has_ple) {
                std::string perr;
                ple_hash.rows(ids + c_off, c_n, ple_ctx, h_ple_rows_buf[buf_idx].data());
                if (!ple_table->gather_batch(h_ple_rows_buf[buf_idx].data(), c_n, h_ple_p[buf_idx], perr)) {
                    std::fprintf(stderr, "ERROR: PLE prefill gather: %s\n", perr.c_str());
                    std::exit(1);
                }
            }
        };

        std::thread prefetch_thr;
        int cur_buf = 0;
        if (use_pf_async_ple && total_n > 0) {
            prep_chunk_host(0, std::min(Cmax, total_n), 0);
        }

        for (int off0 = 0; off0 < total_n; off0 += Cmax) {
            const int n = std::min(Cmax, total_n - off0);
            if (use_pf_async_ple) {
                if (prefetch_thr.joinable()) prefetch_thr.join();
            } else {
                prep_chunk_host(off0, n, 0);
                cur_buf = 0;
            }
            check_hip(hipMemcpyAsync(p_emb, h_emb_p[cur_buf], static_cast<size_t>(n) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "pf emb H2D");
            if (has_ple) {
                check_hip(hipMemcpyAsync(p_ple_emb, h_ple_p[cur_buf], static_cast<size_t>(n) * kPleDim * sizeof(float), hipMemcpyHostToDevice, stream), "pf ple H2D");
            }
            const int next_off = off0 + Cmax;
            if (use_pf_async_ple && next_off < total_n) {
                const int next_n = std::min(Cmax, total_n - next_off);
                const int next_buf = cur_buf ^ 1;
                prefetch_thr = std::thread(prep_chunk_host, next_off, next_n, next_buf);
            }

            strata::q4lite::gpu::hc_repeat(p_emb, n, kHc, kD, p_h, stream);
            const int M_slots = n * kTopK;
            int* const p_ridx = reinterpret_cast<int*>(p_route_d2h);
            float* const p_rw = reinterpret_cast<float*>(p_route_d2h + M_slots);
            int32_t* const h_ridx_p = reinterpret_cast<int32_t*>(h_route_d2h_p);
            float* const h_rw_p = reinterpret_cast<float*>(h_route_d2h_p + M_slots);

            for (int il = 0; il < kLayers; ++il) {
                const auto& L = model.layers()[il];
                if (L.ple.present && has_ple) {
                    if (use_pf_fuse) {
                        strata::kernels::mix_f32_to_f16_f32(p_ple_emb, p_x_bf16, n * L.ple.key.K, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.key.d_w, p_w_bf16, L.ple.key.N * L.ple.key.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        strata::kernels::mix_bf16_to_f16_f32(L.ple.value.d_w, p_w_bf16, L.ple.value.N * L.ple.value.K, stream);
                        f16_gemm_pre(p_w_bf16, p_x_bf16, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    } else {
                        bf16_gemm(L.ple.key.d_w, p_ple_emb, p_ple_key, n, L.ple.key.N, L.ple.key.K);
                        strata::q4lite::gpu::hc_norm(p_ple_key, L.ple.norm_key, n, kHc, kD, kEps, p_ple_kn, stream);
                        bf16_gemm(L.ple.value.d_w, p_ple_emb, p_ple_val, n, L.ple.value.N, L.ple.value.K);
                    }
                    strata::q4lite::gpu::hc_norm(p_h, L.ple.norm_query, n, kHc, kD, kEps, p_ple_qn, stream);
                    strata::q4lite::gpu::ple_gate(p_ple_kn, p_ple_qn, p_ple_val, n, kHc, kD, p_ple_gv, stream);
                    strata::q4lite::gpu::hc_norm(p_ple_gv, L.ple.norm_conv, n, kHc, kD, kEps, p_ple_gvn, stream);
                    strata::q4lite::gpu::ple_conv_add(p_h, p_ple_gv, p_ple_gvn, L.ple.conv, d_ple_hist, d_ple_tmp,
                                                      n, kHD, kPleConvK, kNgram, stream);
                }

                hc_read_pf(L.hc_attn, n);
                if (use_pf_fuse) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, nullptr, p_x_bf16, n, kD, stream);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                }

                if (!L.is_qsa) {
                    if (use_pf_fuse) {
                        mad1_gemm_pre(L.gdn.qkv, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.gdn.z, p_x_bf16, p_z, n);
                    } else {
                        mad1_gemm(L.gdn.qkv, p_xr, p_qkv, n);
                        mad1_gemm(L.gdn.z, p_xr, p_z, n);
                    }
                    strata::q4lite::gpu::gemv_f32_pair(L.gdn.a, L.gdn.b, 32, kD, p_x, n, p_a, p_b, stream);
                    strata::q4lite::GdnWeights gw{L.gdn.conv, L.gdn.ssm_a, L.gdn.dt_bias, L.gdn.norm};
                    if (!strata::q4lite::gdn_run(gdn_shape, gw, gdn_states[il], pf_gdn_sc, p_qkv, p_z, p_a, p_b, n, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: gdn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (use_pf_fuse) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.gdn.out, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.gdn.out, p_mrot, p_y, n);
                    }
                    if (has_layer_lora && layer_loras[il].attn_r > 0) {
                        pf_dense_lora_add(layer_loras[il].attn_A, layer_loras[il].attn_B,
                                          p_mout, p_y, n, kD, layer_loras[il].attn_r, 4096, layer_lora_scale);
                    }
                } else {
                    if (use_pf_fuse) {
                        mad1_gemm_pre(L.attn.q, p_x_bf16, p_qkv, n);
                        mad1_gemm_pre(L.attn.k, p_x_bf16, p_k, n);
                        mad1_gemm_pre(L.attn.v, p_x_bf16, p_v, n);
                    } else {
                        mad1_gemm(L.attn.q, p_xr, p_qkv, n);
                        mad1_gemm(L.attn.k, p_xr, p_k, n);
                        mad1_gemm(L.attn.v, p_xr, p_v, n);
                    }
                    bf16_gemm(L.attn.ix_qk.d_w, p_x, p_ix, n, L.attn.ix_qk.N, L.attn.ix_qk.K);
                    strata::q4lite::AttnWeights aw{L.attn.q_g, L.attn.k_g, L.attn.ixq_g, L.attn.ixk_g};
                    if (!strata::q4lite::attn_run(attn_shape, aw, attn_states[il], pf_attn_sc, p_qkv, p_k, p_v, p_ix, n, pos, p_mout, stream, err)) {
                        std::fprintf(stderr, "ERROR: attn_run pf L%d: %s\n", il, err.c_str());
                        std::exit(1);
                    }
                    if (use_pf_fuse) {
                        strata::kernels::mix_fwht128_batch_to_f16(p_mout, nullptr, p_x_bf16, n, 4096, stream);
                        mad1_gemm_pre(L.attn.o, p_x_bf16, p_y, n);
                    } else {
                        strata::kernels::mix_fwht128_batch_f32(p_mout, p_mrot, n, 4096, stream);
                        mad1_gemm(L.attn.o, p_mrot, p_y, n);
                    }
                    if (has_layer_lora && layer_loras[il].attn_r > 0) {
                        pf_dense_lora_add(layer_loras[il].attn_A, layer_loras[il].attn_B,
                                          p_mout, p_y, n, kD, layer_loras[il].attn_r, 4096, layer_lora_scale);
                    }
                }
                strata::q4lite::gpu::hc_inject(p_h, p_y, p_raw, n, kHc, kD, stream);

                hc_read_pf(L.hc_mlp, n);
                const bool pf_need_sh_lora = (has_layer_lora && layer_loras[il].sh_r > 0);
                if (use_pf_fuse && !pf_need_sh_lora) {
                    strata::kernels::mix_fwht128_batch_to_f16(p_x, p_xr, p_x_bf16, n, kD, stream);
                    mad1_gemm_pre(L.moe.sh_gate, p_x_bf16, p_shg, n);
                    mad1_gemm_pre(L.moe.sh_up, p_x_bf16, p_shu, n);
                    strata::kernels::mix_swiglu_fwht128_batch_f16(p_shg, p_shu, p_x_bf16, n, kIShared, stream);
                    mad1_gemm_pre(L.moe.sh_down, p_x_bf16, p_shy, n);
                } else {
                    strata::kernels::mix_fwht128_batch_f32(p_x, p_xr, n, kD, stream);
                    mad1_gemm(L.moe.sh_gate, p_xr, p_shg, n);
                    mad1_gemm(L.moe.sh_up, p_xr, p_shu, n);
                    strata::kernels::mix_swiglu_mul_f32(p_shg, p_shu, p_sha, n * kIShared, stream);
                    strata::kernels::mix_fwht128_batch_f32(p_sha, p_shar, n, kIShared, stream);
                    mad1_gemm(L.moe.sh_down, p_shar, p_shy, n);
                    if (pf_need_sh_lora) {
                        pf_dense_lora_add(layer_loras[il].sh_A, layer_loras[il].sh_B,
                                          p_sha, p_shy, n, kD, layer_loras[il].sh_r, kIShared, layer_lora_scale);
                    }
                }

                // Router + grouped WMMA MoE
                if (use_pf_wmma_router && n >= 64) {
                    strata::kernels::mix_f32_to_f16_f32(L.moe.gate, p_w_bf16, kNExp * kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_x, p_x_bf16, n * kD, stream);
                    f16_gemm_pre(p_w_bf16, p_x_bf16, p_rlog, n, kNExp, kD);
                    strata::kernels::mix_router_topk_sg_f32(
                        p_rlog, p_x, L.moe.sh_gate_w, p_sg, p_ridx, p_rw, n, kNExp, kD, kTopK, /*norm_topk=*/true, stream);
                } else {
                    strata::q4lite::gpu::router_fused(L.moe.gate, p_x, L.moe.sh_gate_w,
                                                      kNExp, kD, kTopK, /*norm_topk=*/true, n,
                                                      p_rlog, p_sg, p_ridx, p_rw, p_rctr, stream);
                }
                const bool need_slot_eid = (has_layer_lora && layer_loras[il].moe_r == 2);
                const size_t slot_bytes = static_cast<size_t>(M_slots) * sizeof(int32_t);
                const size_t off_gather = 0;
                const size_t off_second = slot_bytes;
                const size_t off_slot_eid = 2 * slot_bytes;
                const size_t off_tasks = align8(off_slot_eid + (need_slot_eid ? slot_bytes : 0));

                int* const p_gather = reinterpret_cast<int*>(p_moe_meta + off_gather);
                int* const p_tok_slots = reinterpret_cast<int*>(p_moe_meta + off_second);
                float* const p_scatter_w = reinterpret_cast<float*>(p_moe_meta + off_second);
                int* const p_slot_eid = reinterpret_cast<int*>(p_moe_meta + off_slot_eid);
                auto* const p_tasks = reinterpret_cast<strata::kernels::Mix1PrefillTask*>(p_moe_meta + off_tasks);

                int n_tasks = 0;
                const int max_tasks_gpu = std::min(M_slots, kNExp + M_slots / moe_tile);
                if (use_pf_gpu_route_plan) {
                    // Wave 16: 100% GPU-side router histogram + prefix-sum + scatter + task emission
                    // (eliminates 40x/chunk hipStreamSynchronize + 80x/chunk D2H/H2D DMAs).
                    strata::kernels::mix_pf_router_build_plan_gpu(
                        p_ridx,
                        use_pf_combine ? nullptr : p_rw,
                        p_gpu_route_plan,
                        p_gather,
                        use_pf_combine ? p_tok_slots : nullptr,
                        use_pf_combine ? nullptr : p_scatter_w,
                        need_slot_eid ? p_slot_eid : nullptr,
                        p_tasks,
                        M_slots,
                        kNExp,
                        kTopK,
                        moe_tile,
                        stream);
                } else {
                    // Wave 14a: coalesce routing D2H (ridx + optional rw) into a single contiguous DMA.
                    const size_t route_d2h_bytes = static_cast<size_t>(use_pf_combine ? M_slots : (2 * M_slots)) * sizeof(uint32_t);
                    check_hip(hipMemcpyAsync(h_route_d2h_p, p_route_d2h, route_d2h_bytes, hipMemcpyDeviceToHost, stream), "pf route D2H");
                    check_hip(hipStreamSynchronize(stream), "pf route sync");

                    int32_t* const h_gather_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_gather);
                    int32_t* const h_tok_slots_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_second);
                    float* const h_scatter_w_p = reinterpret_cast<float*>(h_moe_meta_p + off_second);
                    int32_t* const h_slot_eid_p = reinterpret_cast<int32_t*>(h_moe_meta_p + off_slot_eid);
                    auto* const h_tasks_p = reinterpret_cast<strata::kernels::Mix1PrefillTask*>(h_moe_meta_p + off_tasks);

                    std::memset(exp_cnt, 0, sizeof(exp_cnt));
                    for (int s = 0; s < M_slots; ++s) ++exp_cnt[h_ridx_p[s]];
                    exp_off[0] = 0;
                    for (int e = 0; e < kNExp; ++e) {
                        exp_off[e + 1] = exp_off[e] + exp_cnt[e];
                        exp_cur[e] = exp_off[e];
                    }
                    if (use_pf_combine) {
                        if (need_slot_eid) {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_tok_slots_p[s] = dst;
                                    h_slot_eid_p[dst] = e;
                                }
                            }
                        } else {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_tok_slots_p[s] = dst;
                                }
                            }
                        }
                    } else {
                        if (need_slot_eid) {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_scatter_w_p[dst] = h_rw_p[s];
                                    h_slot_eid_p[dst] = e;
                                }
                            }
                        } else {
                            for (int tok = 0, s = 0; tok < n; ++tok) {
                                for (int k = 0; k < kTopK; ++k, ++s) {
                                    const int e = h_ridx_p[s];
                                    const int dst = exp_cur[e]++;
                                    h_gather_p[dst] = tok;
                                    h_scatter_w_p[dst] = h_rw_p[s];
                                }
                            }
                        }
                    }
                    for (int e = 0; e < kNExp; ++e) {
                        const int cnt = exp_cnt[e];
                        if (cnt == 0) continue;
                        const int eo = exp_off[e];
                        for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
                            strata::kernels::Mix1PrefillTask tk{};
                            tk.expert = static_cast<uint16_t>(e);
                            tk.count = static_cast<uint16_t>(std::min(moe_tile, cnt - t0));
                            tk.offset = eo + t0;
                            h_tasks_p[n_tasks++] = tk;
                        }
                    }
                    // Wave 14a: coalesce gather + tok_slots/scatter_w + optional slot_eid + tasks into a single H2D DMA.
                    const size_t meta_bytes = off_tasks + static_cast<size_t>(n_tasks) * sizeof(strata::kernels::Mix1PrefillTask);
                    check_hip(hipMemcpyAsync(p_moe_meta, h_moe_meta_p, meta_bytes, hipMemcpyHostToDevice, stream), "pf moe_meta H2D");
                }

                // Single-launch Fused MAD1-to-LDS + RDNA3 WMMA FP16 Grouped MoE (all 256 experts, 0 rocBLAS)
                if (use_pf_fuse) {
                    strata::kernels::mix_gather_rows_f32_to_f16(p_xr, p_gather, p_x_bf16, M_slots, kD, stream);
                } else {
                    strata::kernels::mix_gather_rows_f32(p_xr, p_gather, p_moe_in, M_slots, kD, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_moe_in, p_x_bf16, M_slots * kD, stream);
                }
                if (use_pf_gpu_route_plan) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_gate_up_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_gate_up_table, p_tasks, n_tasks, p_x_bf16, p_gu, 2 * kIMoe, kD, kMadA, kMadB, stream);
                }

                if (!use_pf_combine) {
                    check_hip(hipMemsetAsync(p_moe_out, 0, static_cast<size_t>(n) * kD * sizeof(float), stream), "pf moe_out 0");
                }
                if (use_pf_fuse) {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f16(p_gu, p_x_bf16, M_slots, kIMoe, stream);
                } else {
                    strata::kernels::mix_moe_swiglu_fwht128_batch_f32(p_gu, p_hrot, M_slots, kIMoe, stream);
                    strata::kernels::mix_f32_to_f16_f32(p_hrot, p_x_bf16, M_slots * kIMoe, stream);
                }
                if (use_pf_gpu_route_plan) {
                    if (use_pf_wmma_v2) {
                        strata::kernels::mix_mad1_moe_prefill_wmma_bm64_dev_f32(
                            L.d_down_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    } else {
                        strata::kernels::mix_mad1_moe_prefill_wmma_dev_f32(
                            L.d_down_table, p_tasks, max_tasks_gpu, p_gpu_route_plan, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                    }
                } else if (use_pf_wmma_v2) {
                    strata::kernels::mix_mad1_moe_prefill_wmma_bm64_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                } else {
                    strata::kernels::mix_mad1_moe_prefill_wmma_f32(
                        L.d_down_table, p_tasks, n_tasks, p_x_bf16, p_dn_out, kD, kIMoe, kMadA, kMadB, stream);
                }
                if (has_layer_lora && layer_loras[il].moe_r == 2) {
                    strata::kernels::mix_moe_lora_down_r2_add_f16_f32(
                        layer_loras[il].moe_A, layer_loras[il].moe_B, p_gu, p_slot_eid, p_dn_out,
                        n, kTopK, kIMoe, kD, layer_lora_scale, stream);
                }
                if (use_pf_combine) {
                    strata::kernels::mix_pf_moe_combine_hc_inject_f32(
                        p_h, p_dn_out, p_tok_slots, p_rw, p_shy, p_sg, p_raw, n, kTopK, kHc, kD, stream);
                } else {
                    strata::kernels::mix_scatter_add_weighted_f32(p_dn_out, p_gather, p_scatter_w, p_moe_out, M_slots, kD, stream);
                    strata::kernels::mix_moe_add_shared_hc_inject_batch_f32(p_h, p_moe_out, p_shy, p_sg, p_raw, n, kHc, kD, stream);
                }
            }
            pos += n;
            if (use_pf_async_ple) cur_buf ^= 1;
        }
        if (prefetch_thr.joinable()) prefetch_thr.join();
        check_hip(hipStreamSynchronize(stream), "pf final sync");

        // Free temporary prefill workspace
        (void)hipblasDestroy(blas);
        auto freeh = [](auto*& p) { if (p) { (void)hipHostFree(p); p = nullptr; } };
        freeh(h_emb_p[0]); freeh(h_emb_p[1]); freeh(h_ple_p[0]); freeh(h_ple_p[1]);
        freeh(h_route_d2h_p); freeh(h_moe_meta_p);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(p_w_bf16); freep(p_x_bf16);
        freep(p_emb); freep(p_h); freep(p_hn); freep(p_t); freep(p_u); freep(p_raw);
        freep(p_x); freep(p_xr); freep(p_y);
        freep(p_qkv); freep(p_z); freep(p_a); freep(p_b); freep(p_mout); freep(p_mrot);
        freep(p_k); freep(p_v); freep(p_ix);
        freep(p_rlog); freep(p_sg); freep(p_route_d2h); freep(p_rctr);
        freep(p_moe_meta); freep(p_gpu_route_plan);
        freep(p_lora_z); freep(p_lora_z16);
        freep(p_shg); freep(p_shu); freep(p_sha); freep(p_shar); freep(p_shy);
        freep(p_moe_in); freep(p_gu); freep(p_hrot); freep(p_dn_out); freep(p_moe_out);
        freep(p_ple_emb); freep(p_ple_key); freep(p_ple_kn); freep(p_ple_qn);
        freep(p_ple_val); freep(p_ple_gv); freep(p_ple_gvn);
        freep(p_gdn_sc_buf); freep(p_attn_sc_buf);
    }

    ~MixRuntime() {
        if (step_h2d_inflight && stream) {
            (void)hipStreamSynchronize(stream);
            step_h2d_inflight = false;
        }
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) (void)hipGraphExecDestroy(verify_graph_exec[i]);
        }
        if (decode_graph_exec) (void)hipGraphExecDestroy(decode_graph_exec);
        if (ev_step_h2d) (void)hipEventDestroy(ev_step_h2d);
        if (ev_fork) (void)hipEventDestroy(ev_fork);
        if (ev_join) (void)hipEventDestroy(ev_join);
        if (stream2) (void)hipStreamDestroy(stream2);
        if (stream) (void)hipStreamDestroy(stream);
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(d_gdn_state_buf); freep(d_gdn_scratch_buf);
        freep(d_attn_state_buf); freep(d_attn_scratch_buf); freep(d_attn_dec_buf);
        for (auto* p : d_kv_vram_bufs) { if (p) (void)hipFree(p); }
        for (auto* p : h_kv_pinned_bufs) { if (p) (void)hipHostFree(p); }
        freep(d_gdn_vb_buf); freep(d_attn_vb_buf); freep(d_attn_win_buf);
        freep(d_win_ids);
        if (d_spec_out) {
            freep(d_spec_out);
            d_argmax = nullptr;
            d_keep = nullptr;
        } else {
            freep(d_keep);
        }
        if (h_win_ids_pinned) (void)hipHostFree(h_win_ids_pinned);
        if (h_spec_out_pinned) {
            (void)hipHostFree(h_spec_out_pinned);
            h_spec_out_pinned = nullptr;
            h_argmax_pinned = nullptr;
            h_keep_pinned = nullptr;
        } else if (h_keep_pinned) {
            (void)hipHostFree(h_keep_pinned);
        }
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_u); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_xr_moe); freep(d_y);
        freep(d_qkv); freep(d_z); freep(d_a); freep(d_b); freep(d_mix_out); freep(d_mix_rot);
        freep(d_k); freep(d_v); freep(d_ixqk);
        freep(d_rlog); freep(d_rw); freep(d_sg); freep(d_ridx); freep(d_rctr);
        freep(d_gu); freep(d_hrot); freep(d_moe_out); freep(d_down_tmp); freep(d_dedup_plan);
        freep(d_sh_g); freep(d_sh_u); freep(d_sh_a); freep(d_sh_ar); freep(d_sh_y);
        freep(d_logits); freep(d_argmax);
        freep(d_lora_A); freep(d_lora_B); freep(d_lora_z);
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
    std::string lora_path;
    float lora_scale = 1.0f;
    std::string ids_csv;
    std::string ids_file;
    int max_tokens = 64;
    int max_ctx = 4096;
    int prefill_chunk = 128;
    bool prefill_chunk_explicit = false;
    int prefill_repeat = 0;
    int spec_k = 0;
    bool spec_auto = false;
    uint64_t cap_mib = 0;
    bool debug = false;
    bool use_graph = false;
    std::string kv_name = "fp16";
    bool kv_hybrid = false;
    bool kv_cold_q4 = false;
    int kv_hybrid_vram_layers = -1;
    std::string dump_logits_path;

    // Track 1-4 opt-in runtime facade config (strictly default OFF -> exact baseline).
    const auto track14_env = strata::mix::parse_config_from_process_env();
    strata::mix::Track14RuntimeConfig track14_cfg = track14_env.config;
    bool track14_print_status = false;
    uint64_t track14_seed = 42ULL;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mix" && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--mtp" && i + 1 < argc) mtp_path = argv[++i];
        else if (a == "--lora" && i + 1 < argc) lora_path = argv[++i];
        else if (a == "--lora-scale" && i + 1 < argc) lora_scale = std::stof(argv[++i]);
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
        else if (a == "--ids-file" && i + 1 < argc) ids_file = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--max-ctx" && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
        else if (a == "--prefill-chunk" && i + 1 < argc) {
            std::string cv = argv[++i];
            if (cv == "auto") { prefill_chunk = -1; prefill_chunk_explicit = true; }
            else { prefill_chunk = std::stoi(cv); prefill_chunk_explicit = true; }
        }
        else if (a == "--prefill-len" && i + 1 < argc) prefill_repeat = std::stoi(argv[++i]);
        else if (a == "--cap-mib" && i + 1 < argc) cap_mib = std::stoull(argv[++i]);
        else if (a == "--graph" && i + 1 < argc) use_graph = (std::stoi(argv[++i]) != 0);
        else if (a == "--kv" && i + 1 < argc) kv_name = argv[++i];
        else if (a == "--kv-hybrid") kv_hybrid = true;
        else if (a == "--kv-cold-q4") { kv_hybrid = true; kv_cold_q4 = true; }
        else if (a == "--kv-hybrid-vram-layers" && i + 1 < argc) { kv_hybrid = true; kv_hybrid_vram_layers = std::stoi(argv[++i]); }
        else if (a == "--dump-logits" && i + 1 < argc) dump_logits_path = argv[++i];
        else if (a == "--debug") debug = true;
        else if (a == "--track14-lossless-sampler") track14_cfg.enable_lossless_sampler = true;
        else if (a == "--track14-sampler-preset" && i + 1 < argc) {
            const std::string pv = argv[++i];
            if (!strata::mix::detail::parse_sampler_preset_str(pv, track14_cfg.sampler_preset)) {
                std::fprintf(stderr, "ERROR: unknown --track14-sampler-preset '%s' (expected: exact_greedy, code_json, ja_chat, think_reasoning)\n", pv.c_str());
                return 2;
            }
        }
        else if (a == "--track14-composite-drafter") track14_cfg.enable_composite_drafter = true;
        else if (a == "--track14-quality-guards") track14_cfg.enable_quality_guards = true;
        else if (a == "--track14-json-mask") track14_cfg.enable_json_grammar_mask = true;
        else if (a == "--track14-serve-session") track14_cfg.enable_serve_session = true;
        else if (a == "--track14-yarn-leansparse") track14_cfg.enable_yarn_leansparse = true;
        else if (a == "--track14-yarn-target-ctx" && i + 1 < argc) {
            const std::string yv = argv[++i];
            if (!strata::mix::detail::parse_yarn_target_ctx_str(yv, track14_cfg.yarn_target_ctx)) {
                std::fprintf(stderr, "ERROR: unknown --track14-yarn-target-ctx '%s' (expected: 262144, 524288, 1048576)\n", yv.c_str());
                return 2;
            }
        }
        else if (a == "--track14-seed" && i + 1 < argc) track14_seed = std::stoull(argv[++i]);
        else if (a == "--track14-status") track14_print_status = true;
    }
    if (!prefill_chunk_explicit) {
        if (const char* env_chunk = std::getenv("STRATA_MIX_PREFILL_CHUNK")) {
            const int v = std::atoi(env_chunk);
            if (v > 0) prefill_chunk = v;
        }
    }
    int kv_fmt = strata::q4lite::kKvFp16;
    if (!strata::q4lite::attn_parse_kv_format(kv_name.c_str(), kv_fmt)) {
        std::fprintf(stderr, "ERROR: unknown --kv format '%s' (supported: fp16, int8, k8v4)\n", kv_name.c_str());
        return 2;
    }
    if (kv_fmt == strata::q4lite::kKvFp8) {
        track14_cfg.kv_fp8_requested = true;
        std::fprintf(stderr, "ERROR: --kv fp8 is forbidden (STRATA_KV_FP8=0 invariant). Use fp16, int8, or k8v4.\n");
        return 2;
    }
    if (!track14_env.validation.ok) {
        std::fprintf(stderr, "ERROR: Track 1-4 config/hard-lock validation failed: %s\n",
                     track14_env.validation.summary().c_str());
        return 2;
    }
    const auto track14_val = strata::mix::validate_config(track14_cfg);
    if (!track14_val.ok) {
        std::fprintf(stderr, "ERROR: Track 1-4 hard-lock validation failed: %s\n",
                     track14_val.summary().c_str());
        return 2;
    }
    if (track14_cfg.lora_adapters.size() > 1) {
        std::fprintf(stderr, "ERROR: single LoRA only invariant violated (got %zu adapters in STRATA_LORA_ADAPTERS)\n",
                     track14_cfg.lora_adapters.size());
        return 2;
    }
    strata::q4lite::attn_set_kv_format(kv_fmt);
    if (!ids_file.empty()) {
        std::ifstream ifs(ids_file);
        if (!ifs) {
            std::fprintf(stderr, "ERROR: cannot open --ids-file %s\n", ids_file.c_str());
            return 2;
        }
        std::string content((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        ids_csv = std::move(content);
    }
    if (mix_path.empty() || ids_csv.empty()) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] [--mtp <mtp.strata> --spec 1..3|auto] --ids <id1,id2,...> [--max-tokens 64] [--max-ctx 4096] [--graph 1]\n");
        return 2;
    }
    if (!spec_auto && (spec_k < 0 || spec_k > 4)) {
        std::fprintf(stderr, "ERROR: --spec must be 0..4 or auto\n");
        return 2;
    }
    const bool enable_spec = ((spec_k > 0 || spec_auto) && !mtp_path.empty());

    auto prompt_ids = parse_csv_ids(ids_csv);
    if (prompt_ids.empty()) {
        std::fprintf(stderr, "ERROR: empty --ids\n");
        return 2;
    }
    if (prefill_repeat > static_cast<int>(prompt_ids.size())) {
        const auto base = prompt_ids;
        prompt_ids.reserve(static_cast<size_t>(prefill_repeat));
        while (static_cast<int>(prompt_ids.size()) < prefill_repeat) {
            prompt_ids.push_back(base[prompt_ids.size() % base.size()]);
        }
    }
    if (max_ctx < static_cast<int>(prompt_ids.size()) + max_tokens + 16) {
        max_ctx = static_cast<int>(prompt_ids.size()) + max_tokens + 64;
    }

    uint64_t sw_in0 = 0, sw_out0 = 0, sw_in1 = 0, sw_out1 = 0;
    read_vmstat_swap(sw_in0, sw_out0);

    size_t free0 = 0, total0 = 0;
    (void)hipMemGetInfo(&free0, &total0);
    std::printf("PRE-LOAD VRAM: used=%.1f MiB, free=%.1f MiB / total=%.1f MiB\n",
                (total0 - free0) / 1048576.0, free0 / 1048576.0, total0 / 1048576.0);

    if (lora_path.empty()) {
        const auto lcfg = strata::kernels::lm_head_lora::config_from_env();
        if (lcfg.enabled) {
            lora_path = lcfg.path;
            lora_scale = lcfg.scale;
        }
    }

    const bool track14_active = !track14_cfg.is_exact_baseline_mode();
    std::unique_ptr<strata::mix::Track14RuntimeFacade> track14_facade;
    if (track14_active) {
        track14_facade = std::make_unique<strata::mix::Track14RuntimeFacade>(track14_cfg);
    }
    std::mt19937_64 track14_rng(track14_seed);

    MixRuntime rt;
    rt.use_graph = use_graph;
    rt.kv_hybrid_enabled = kv_hybrid;
    rt.kv_cold_q4_enabled = kv_cold_q4;
    rt.kv_hybrid_vram_layers = kv_hybrid_vram_layers;
    rt.init(mix_path, ple_path, max_ctx, cap_mib, enable_spec);

    if (!lora_path.empty()) {
        std::string lerr;
        if (!rt.load_lora(lora_path, lora_scale, lerr)) {
            std::fprintf(stderr, "ERROR: LoRA init failed: %s\n", lerr.c_str());
            return 1;
        }
        std::printf("LORA LOADED: %s (rank=%d, eff_scale=%.4f, %.2f MiB VRAM)\n",
                    lora_path.c_str(), rt.lora_rank, rt.lora_eff_scale, rt.lora_mib);
    }

    strata::mix::MixMtpDrafter mtp;
    if (enable_spec) {
        mtp.use_graph = use_graph;
        mtp.kv_hybrid = kv_hybrid;
        mtp.kv_cold_q4 = kv_cold_q4;
        std::string err;
        if (!mtp.init(mtp_path, rt.model, max_ctx, rt.stream, err)) {
            std::fprintf(stderr, "ERROR: MTP init failed: %s\n", err.c_str());
            return 1;
        }
        if (rt.d_lora_A && rt.d_lora_B && rt.lora_rank > 0) {
            mtp.attach_lora(rt.d_lora_A, rt.d_lora_B, rt.lora_rank, rt.lora_eff_scale);
        }
        std::printf("MTP LOADED: %s (%.1f MiB VRAM, BF16 trunk + 256 experts%s) in %.2f s\n",
                    mtp_path.c_str(), mtp.total_mib(),
                    (mtp.d_lora_A ? " + GPU LoRA" : ""), mtp.load_sec);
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
    const size_t print_lim = std::min<size_t>(prompt_ids.size(), 64);
    for (size_t i = 0; i < print_lim; ++i) {
        const int32_t id = prompt_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[id]).c_str());
        }
    }
    if (prompt_ids.size() > print_lim) std::printf(" ... [+%zu tokens]", prompt_ids.size() - print_lim);
    if (track14_facade) {
        std::string prompt_text;
        for (int32_t id : prompt_ids) {
            if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
                prompt_text += bpe.decode_token(vocab[id]);
            }
        }
        const auto tb = track14_facade->begin_turn(prompt_text, prompt_ids);
        if (track14_cfg.enable_quality_guards) {
            if (rt.lora_rank > 0) {
                rt.lora_eff_scale *= tb.active_lora_scale;
                if (enable_spec && rt.d_lora_A && rt.d_lora_B && rt.lora_rank > 0) {
                    mtp.attach_lora(rt.d_lora_A, rt.d_lora_B, rt.lora_rank, rt.lora_eff_scale);
                }
            }
            if (rt.has_layer_lora) rt.layer_lora_scale *= tb.active_lora_scale;
        }
        const auto pname = strata::mix::sampler_preset_name(tb.active_preset);
        std::printf("\nTRACK14 : opt-in active (preset=%.*s, lora_scale=%.2f, yarn_scale=%.4f, think_guard=%d, json_mask=%d)",
                    static_cast<int>(pname.size()), pname.data(),
                    tb.active_lora_scale, tb.active_yarn_scale,
                    tb.think_guard_active ? 1 : 0, tb.json_mask_active ? 1 : 0);
    }
    std::printf("\n--- GENERATION ---\n");
    std::fflush(stdout);

    // Prefill: batched WMMA chunked prefill when prompt is large (or --prefill-chunk > 0 without MTP)
    const auto tp0 = std::chrono::steady_clock::now();
    int next_tok = -1;
    int32_t draft[5] = {};
    const bool use_batch_prefill =
        (prefill_chunk != 0) &&
        (prompt_ids.size() > 1) &&
        (!enable_spec || prompt_ids.size() > 64);
    if (use_batch_prefill) {
        const int batch_n = static_cast<int>(prompt_ids.size()) - 1;
        rt.prefill_chunks(prompt_ids.data(), batch_n, prefill_chunk);
        next_tok = rt.step(prompt_ids.back(), /*want_next=*/true, debug);
        if (enable_spec) {
            const int32_t mtp_tok = next_tok;
            draft[0] = mtp.step(rt.d_h, &mtp_tok, 1, batch_n, /*commit_kv=*/true, /*want_next=*/true);
            for (int j = 1; j < spec_k; ++j) {
                draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                    batch_n + j,
                                    /*commit_kv=*/false, /*want_next=*/true);
            }
        }
    } else {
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
    }
    const auto tp1 = std::chrono::steady_clock::now();
    const double prefill_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    if (!dump_logits_path.empty()) {
        std::vector<float> h_logits(static_cast<size_t>(rt.kV));
        check_hip(hipMemcpy(h_logits.data(), rt.d_logits, static_cast<size_t>(rt.kV) * sizeof(float), hipMemcpyDeviceToHost), "dump_logits");
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        std::printf("DUMPED LOGITS: %s (%d floats)\n", dump_logits_path.c_str(), rt.kV);
    }

    // Decode loop
    std::vector<int32_t> gen_ids;
    long spec_rounds = 0;
    long spec_drafted = 0;
    long spec_accepted = 0;
    long spec_k_hist[5] = {};
    int cur_k = spec_k;
    float ema_acc = 0.65f;

    const char* env_sam = std::getenv("STRATA_MTP_AUTOSAM");
    const bool use_autosam = (enable_spec && env_sam && std::atoi(env_sam) != 0);
    strata::mix::AutoSamMatcher autosam;
    long sam_overrides = 0;
    if (use_autosam) {
        const char* env_sm = std::getenv("STRATA_MTP_AUTOSAM_MIN_MATCH");
        const int min_m = (env_sm && std::atoi(env_sm) >= 3) ? std::atoi(env_sm) : 3;
        autosam.init(min_m);
        autosam.push_batch_2way(prompt_ids.data(), prompt_ids.size());
    }
    const auto td0 = std::chrono::steady_clock::now();
    if (!enable_spec) {
        const bool use_track14_sampler =
            (track14_facade && track14_cfg.enable_lossless_sampler &&
             track14_cfg.sampler_preset != strata::mix::SamplerPreset::ExactGreedy);
        struct ScopedHostPin {
            void* ptr = nullptr;
            bool pinned = false;
            ScopedHostPin(void* p, size_t bytes) : ptr(p) {
                if (ptr && bytes > 0) {
                    pinned = (hipHostRegister(ptr, bytes, hipHostRegisterDefault) == hipSuccess);
                }
            }
            ~ScopedHostPin() {
                if (pinned && ptr) (void)hipHostUnregister(ptr);
            }
            ScopedHostPin(const ScopedHostPin&) = delete;
            ScopedHostPin& operator=(const ScopedHostPin&) = delete;
        };
        std::vector<float> track14_h_logits;
        std::vector<int32_t> track14_history;
        if (max_tokens > 0 && use_track14_sampler) {
            track14_h_logits.resize(static_cast<size_t>(rt.kV));
            track14_history.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens));
            track14_history.assign(prompt_ids.begin(), prompt_ids.end());
        }
        // Wave 13a: pin logits host buffer once and use stream-async D2H DMA + stream sync
        // instead of default-stream synchronous hipMemcpy on every sampled token.
        ScopedHostPin track14_logits_pin(
            (max_tokens > 0 && use_track14_sampler) ? track14_h_logits.data() : nullptr,
            track14_h_logits.size() * sizeof(float));
        auto copy_track14_logits = [&]() {
            check_hip(hipMemcpyAsync(track14_h_logits.data(), rt.d_logits,
                                     static_cast<size_t>(rt.kV) * sizeof(float),
                                     hipMemcpyDeviceToHost, rt.stream),
                      "track14 logits D2H");
            check_hip(hipStreamSynchronize(rt.stream), "track14 logits sync");
        };
        if (max_tokens > 0 && use_track14_sampler) {
            copy_track14_logits();
            next_tok = strata::mix::LosslessSampler::sample(
                track14_h_logits, track14_history, track14_facade->active_sampler_config(), track14_rng);
        }
        for (int g = 0; g < max_tokens; ++g) {
            gen_ids.push_back(next_tok);
            if (use_track14_sampler) track14_history.push_back(next_tok);
            if (track14_facade) track14_facade->append_emitted_token(next_tok);
            if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
                std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
                std::fflush(stdout);
            }
            if (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id) break;
            if (g + 1 < max_tokens) {
                next_tok = rt.step(next_tok, true);
                if (use_track14_sampler) {
                    copy_track14_logits();
                    next_tok = strata::mix::LosslessSampler::sample(
                        track14_h_logits, track14_history, track14_facade->active_sampler_config(), track14_rng);
                }
            }
        }
    } else {
        // Emit first token from prefill
        gen_ids.push_back(next_tok);
        if (track14_facade) track14_facade->append_emitted_token(next_tok);
        if (use_autosam) autosam.push_2way(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            std::printf("%s", bpe.decode_token(vocab[next_tok]).c_str());
            std::fflush(stdout);
        }
        bool stopped = (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id);
        int active_k = cur_k;
        strata::mix::DrafterKind active_drafter = strata::mix::DrafterKind::MTP;
        while (!stopped && static_cast<int>(gen_ids.size()) < max_tokens) {
            const int N = active_k + 1;
            int32_t win[5] = {next_tok, draft[0], draft[1], draft[2], draft[3]};
            int32_t am[5] = {};
            int keep = 1;
            const int pos_before = rt.pos;
            rt.verify_step(win, N, am, keep);
            ++spec_rounds;
            ++spec_k_hist[active_k];
            spec_drafted += active_k;
            spec_accepted += (keep - 1);
            if (track14_facade && track14_cfg.enable_composite_drafter) {
                track14_facade->record_drafter_observation(active_drafter, active_k, keep - 1);
            }

            for (int j = 0; j < keep; ++j) {
                const int32_t tok = am[j];
                gen_ids.push_back(tok);
                if (track14_facade) track14_facade->append_emitted_token(tok);
                if (use_autosam) autosam.push_2way(tok);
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
                const float r = static_cast<float>(keep - 1) / static_cast<float>(std::max(1, active_k));
                ema_acc = 0.78f * ema_acc + 0.22f * r;
                if (cur_k == 1 && ema_acc > 0.74f) {
                    cur_k = 2;
                } else if (cur_k == 2 && ema_acc > 0.78f) {
                    cur_k = 3;
                } else if (cur_k == 3 && ema_acc > 0.92f) {
                    cur_k = 4;
                } else if (cur_k == 2 && ema_acc < 0.56f) {
                    cur_k = 1;
                } else if (cur_k == 3 && ema_acc < 0.66f) {
                    cur_k = 2;
                } else if (cur_k == 4 && ema_acc < 0.84f) {
                    cur_k = 3;
                }
            }

            next_tok = am[keep - 1];
            bool track14_drafted = false;
            if (track14_facade && track14_cfg.enable_composite_drafter) {
                const auto prop = track14_facade->propose_speculative_step(cur_k);
                if (prop.decision.drafter == strata::mix::DrafterKind::SuffixV3 &&
                    !prop.proposed_tokens.empty()) {
                    const int take = std::min(cur_k, static_cast<int>(prop.proposed_tokens.size()));
                    if (take > 0) {
                        for (int j = 0; j < take; ++j) {
                            draft[j] = prop.proposed_tokens[static_cast<size_t>(j)];
                        }
                        (void)mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/false);
                        active_k = take;
                        active_drafter = strata::mix::DrafterKind::SuffixV3;
                        track14_drafted = true;
                    }
                }
            }
            int sam_k = 0, sam_mlen = 0;
            if (track14_drafted) {
                // Draft supplied by Track 1-4 CompositeDrafter (SuffixV3).
            } else if (use_autosam && autosam.query_2way(cur_k, draft, sam_k, sam_mlen)) {
                ++sam_overrides;
                // Commit MTP KV via graph without running MTP lm_head or chain steps!
                (void)mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/false);
                active_k = cur_k;
                active_drafter = strata::mix::DrafterKind::None;
            } else {
                draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
                for (int j = 1; j < cur_k; ++j) {
                    draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                        pos_before + keep + j - 1,
                                        /*commit_kv=*/false, /*want_next=*/true);
                }
                active_k = cur_k;
                active_drafter = strata::mix::DrafterKind::MTP;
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
            std::printf("Spec    : K=auto(k1=%ld,k2=%ld,k3=%ld,k4=%ld), rounds=%ld, avg_tok/round=%.2f, accept=%.1f%% (%ld/%ld)\n",
                        spec_k_hist[1], spec_k_hist[2], spec_k_hist[3], spec_k_hist[4], spec_rounds,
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
        if (use_autosam) {
            std::printf("AutoSAM : overrides=%ld/%ld (%.1f%%), min_match=%d\n",
                        sam_overrides, spec_rounds,
                        100.0 * sam_overrides / std::max(1L, spec_rounds), autosam.min_match);
        }
    }
    if (track14_facade) {
        if (track14_cfg.enable_serve_session) {
            std::vector<int32_t> full_tokens = prompt_ids;
            full_tokens.insert(full_tokens.end(), gen_ids.begin(), gen_ids.end());
            (void)track14_facade->commit_turn(1ULL, std::move(full_tokens), {});
        }
        if (track14_print_status || track14_active) {
            const auto st = track14_facade->status_summary();
            const auto sname = strata::mix::sampler_preset_name(st.sampler_preset);
            std::printf("Track14 : baseline=%d, sampler=%.*s, lora_scale=%.2f, yarn_ctx=%u, saved_ckpts=%zu\n",
                        st.exact_baseline_mode ? 1 : 0,
                        static_cast<int>(sname.size()), sname.data(),
                        st.lora_scale, st.yarn_target_ctx, st.saved_checkpoints);
        }
    } else if (track14_print_status) {
        std::printf("Track14 : baseline=1 (exact 0.000000, opt-in OFF)\n");
    }
    std::printf("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)\n",
                static_cast<unsigned long long>(sw_in1 - sw_in0),
                static_cast<unsigned long long>(sw_out1 - sw_out0),
                (sw_in1 == sw_in0 && sw_out1 == sw_out0) ? "PASS" : "FAIL");
    return 0;
}
