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
#include "strata/core/entropy_adaptive_spec_depth.hpp"
#include "mix_pr27_sota_bridge.hpp"
#include "mix_spec_prob.hpp"
#include "mix_l2_pf.hpp"

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

void check_hip(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

// POSIX-safe std::getenv wrappers: copy/parse immediately so returned pointers
// are never held across subsequent std::getenv / setenv calls.
std::string getenv_copy(const char* name) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : std::string();
}

int getenv_int(const char* name, int fallback = 0) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : fallback;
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
// Flat 512-entry LUT fits in 1 KiB of Zen 5 L1d (zero hash/heap overhead).
struct BpeByteDecoder {
    std::array<int16_t, 512> u2b{};
    BpeByteDecoder() {
        u2b.fill(-1);
        std::array<bool, 256> direct{};
        for (int b = '!'; b <= '~'; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[static_cast<size_t>(b)] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[static_cast<size_t>(b)] = true;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[static_cast<size_t>(b)]) {
                u2b[static_cast<size_t>(b)] = static_cast<int16_t>(b);
            } else {
                u2b[static_cast<size_t>(256 + n)] = static_cast<int16_t>(b);
                ++n;
            }
        }
    }

    void decode_token_into(std::string_view tok, std::string& out) const {
        out.clear();
        const size_t n = tok.size();
        if (out.capacity() < n) out.reserve(n);
        size_t i = 0;
        while (i < n) {
            const size_t start = i;
            uint32_t cp = 0;
            const uint8_t c0 = static_cast<uint8_t>(tok[i]);
            if (c0 < 0x80) {
                cp = c0;
                i += 1;
            } else if ((c0 & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((c0 & 0x1Fu) << 6) | (static_cast<uint8_t>(tok[i + 1]) & 0x3Fu);
                i += 2;
            } else if ((c0 & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((c0 & 0x0Fu) << 12) |
                     ((static_cast<uint8_t>(tok[i + 1]) & 0x3Fu) << 6) |
                     (static_cast<uint8_t>(tok[i + 2]) & 0x3Fu);
                i += 3;
            } else if ((c0 & 0xF8) == 0xF0 && i + 3 < n) {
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
            if (cp < u2b.size() && u2b[cp] >= 0) {
                out.push_back(static_cast<char>(u2b[cp]));
            } else {
                // Pass through literal UTF-8 bytes without temporary std::string allocation.
                out.append(tok.data() + start, i - start);
            }
        }
    }

    std::string decode_token(std::string_view tok) const {
        std::string out;
        decode_token_into(tok, out);
        return out;
    }
};

std::vector<int32_t> parse_csv_ids(std::string_view s) {
    std::vector<int32_t> out;
    if (s.empty()) return out;
    size_t est = 1;
    for (char c : s) {
        if (c == ',') ++est;
    }
    out.reserve(est);
    const char* p = s.data();
    const char* const end = p + s.size();
    while (p < end) {
        while (p < end && (*p == ',' || *p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
        if (p >= end) break;
        char* next = nullptr;
        const long val = std::strtol(p, &next, 10);
        if (next == p) {
            while (p < end && *p != ',') ++p;
            continue;
        }
        out.push_back(static_cast<int32_t>(val));
        p = next;
    }
    return out;
}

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
    hipGraphExec_t verify_graph_exec[kMaxN + 1] = {};
    bool verify_warmed[kMaxN + 1] = {};
    hipGraphExec_t verify_body_graph_exec[kMaxN + 1] = {};
    bool verify_body_warmed[kMaxN + 1] = {};
    hipGraphExec_t commit_graph_exec[kMaxN + 1] = {};
    bool commit_warmed[kMaxN + 1] = {};

    bool use_graph = false;
    hipGraphExec_t decode_graph_exec = nullptr;
    bool decode_warmed = false;

    // Per-step activations (N = 1)
    float* d_embed = nullptr;    // [D]
    float* d_h = nullptr;        // [HD]
    float* d_hn = nullptr;       // [HD]
    float* d_t = nullptr;        // [hc_rank]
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
    std::string runtime_err_;
    // Wave 18 (Muse #12 L2_PF): opt-in next-layer dense-weight Infinity Cache prefetch sets.
    strata::mix::MixL2PfConfig l2pf_cfg{};
    strata::kernels::L2PrefetchSet l2pf_sets[kLayers]{};

    void reset() {
        for (int l = 0; l < 40; ++l) {
            if (!model.layers()[l].is_qsa) {
                strata::q4lite::gdn_state_reset(gdn_shape, gdn_states[l], stream);
            } else {
                strata::q4lite::attn_state_reset(attn_shape, attn_states[l], stream);
            }
        }
        if (d_ple_hist) {
            check_hip(hipMemsetAsync(d_ple_hist, 0, sizeof(float) * 8192 * 9, stream), "reset ple_hist");
        }
        pos = 0;
        step_h2d_inflight = false;
        check_hip(hipStreamSynchronize(stream), "reset sync");
    }

#include "mix_runtime_init.inl"

#include "mix_runtime_decode.inl"

#include "mix_runtime_prefill.inl"

    ~MixRuntime() {
        if (step_h2d_inflight && stream) {
            (void)hipStreamSynchronize(stream);
            step_h2d_inflight = false;
        }
        for (int i = 0; i <= kMaxN; ++i) {
            if (verify_graph_exec[i]) (void)hipGraphExecDestroy(verify_graph_exec[i]);
            if (verify_body_graph_exec[i]) (void)hipGraphExecDestroy(verify_body_graph_exec[i]);
            if (commit_graph_exec[i]) (void)hipGraphExecDestroy(commit_graph_exec[i]);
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
        }
        if (h_win_ids_pinned) (void)hipHostFree(h_win_ids_pinned);
        if (h_spec_out_pinned) {
            (void)hipHostFree(h_spec_out_pinned);
            h_spec_out_pinned = nullptr;
            h_argmax_pinned = nullptr;
            h_keep_pinned = nullptr;
        }
        freep(d_embed); freep(d_h); freep(d_hn); freep(d_t); freep(d_raw);
        freep(d_x); freep(d_xr); freep(d_y);
        freep(d_qkv); freep(d_z); freep(d_a); freep(d_b); freep(d_mix_out); freep(d_mix_rot);
        freep(d_k); freep(d_v); freep(d_ixqk);
        freep(d_rlog); freep(d_rw); freep(d_sg); freep(d_ridx); freep(d_rctr);
        freep(d_gu); freep(d_hrot); freep(d_moe_out); freep(d_down_tmp); freep(d_dedup_plan);
        freep(d_sh_g); freep(d_sh_u); freep(d_sh_a); freep(d_sh_ar); freep(d_sh_y);
        freep(d_logits); freep(d_argmax);
        freep(d_lora_A); freep(d_lora_B); freep(d_lora_z);
        freep(d_layer_lora_z); freep(d_layer_lora_z2);
        for (auto& ll : layer_loras) {
            freep(ll.attn_A); freep(ll.attn_B);
            freep(ll.sh_A); freep(ll.sh_B);
            freep(ll.moe_A); freep(ll.moe_B);
        }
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
    bool serve_mode = false;
    std::string ple_io_mode = "direct";
    bool ple_io_explicit = false;
    uint64_t ple_row_cache = 16777216ULL;  // 16M rows (~2.19 GiB for Q8_0)
    bool ple_row_cache_explicit = false;
    uint32_t ple_inflight = 256;
    double ple_keepalive_ms = 0.0;

    // Track 1-4 opt-in runtime facade config (strictly default OFF -> exact baseline).
    const auto track14_env = strata::mix::parse_config_from_process_env();
    strata::mix::Track14RuntimeConfig track14_cfg = track14_env.config;
    bool track14_print_status = false;
    uint64_t track14_seed = 42ULL;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if ((a == "--mix" || a == "--model") && i + 1 < argc) mix_path = argv[++i];
        else if (a == "--serve") serve_mode = true;
        else if (a == "--ple" && i + 1 < argc) ple_path = argv[++i];
        else if (a == "--ple-io" && i + 1 < argc) { ple_io_mode = argv[++i]; ple_io_explicit = true; }
        else if (a == "--ple-row-cache" && i + 1 < argc) { ple_row_cache = std::stoull(argv[++i]); ple_row_cache_explicit = true; }
        else if (a == "--ple-inflight" && i + 1 < argc) { ple_inflight = static_cast<uint32_t>(std::stoul(argv[++i])); }
        else if (a == "--ple-keepalive-ms" && i + 1 < argc) { ple_keepalive_ms = std::stod(argv[++i]); }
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
        else if ((a == "--max-ctx" || a == "--ctx") && i + 1 < argc) max_ctx = std::stoi(argv[++i]);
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
        const int v = getenv_int("STRATA_MIX_PREFILL_CHUNK", 0);
        if (v > 0) prefill_chunk = v;
    }
    if (!ple_io_explicit) {
        std::string env_pio = getenv_copy("STRATA_MIX_PLE_IO");
        if (!env_pio.empty()) ple_io_mode = std::move(env_pio);
    }
    if (!ple_row_cache_explicit) {
        const std::string env_prc = getenv_copy("STRATA_MIX_PLE_ROW_CACHE");
        if (!env_prc.empty()) ple_row_cache = std::strtoull(env_prc.c_str(), nullptr, 10);
    }
    if (ple_io_mode != "direct" && ple_io_mode != "mmap" && ple_io_mode != "ram") {
        std::fprintf(stderr, "ERROR: unknown --ple-io '%s' (expected: direct, mmap, ram)\n", ple_io_mode.c_str());
        return 2;
    }
    if (ple_inflight < 1) {
        std::fprintf(stderr, "ERROR: --ple-inflight must be >= 1\n");
        return 2;
    }
    strata::kernels::PleIoOptions ple_io{};
    ple_io.mode = (ple_io_mode == "mmap" || ple_io_mode == "ram")
                      ? strata::kernels::PleIo::Mmap
                      : strata::kernels::PleIo::Direct;
    ple_io.lock = (ple_io_mode == "ram");
    ple_io.cache_rows = ple_row_cache;
    ple_io.max_inflight = ple_inflight;
    ple_io.keepalive_ms = ple_keepalive_ms;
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
    if (mix_path.empty() || (!serve_mode && ids_csv.empty())) {
        std::fprintf(stderr, "Usage: strata-mix --mix <file.mix> [--ple <ple.gguf>] [--mtp <mtp.strata> --spec 1..3|auto] (--serve | --ids <id1,id2,...>) [--max-tokens 64] [--max-ctx 4096] [--graph 1]\n");
        return 2;
    }
    if (!spec_auto && (spec_k < 0 || spec_k > 4)) {
        std::fprintf(stderr, "ERROR: --spec must be 0..4 or auto\n");
        return 2;
    }
    const bool enable_spec = ((spec_k > 0 || spec_auto) && !mtp_path.empty());

    FILE* proto_out = stdout;
    if (serve_mode) {
#ifndef _WIN32
        int dup_fd = dup(STDOUT_FILENO);
        if (dup_fd >= 0) {
            proto_out = fdopen(dup_fd, "w");
            dup2(STDERR_FILENO, STDOUT_FILENO);
        }
#endif
    }

    std::vector<int32_t> prompt_ids;
    if (!serve_mode) {
        prompt_ids = parse_csv_ids(ids_csv);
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
    rt.init(mix_path, ple_path, max_ctx, cap_mib, enable_spec, ple_io);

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

    if (serve_mode) {
#include "mix_main_serve.inl"
    }

    BpeByteDecoder bpe;
    std::string tok_decode_buf;
    tok_decode_buf.reserve(256);

    std::printf("PROMPT (%zu tokens): ", prompt_ids.size());
    const size_t print_lim = std::min<size_t>(prompt_ids.size(), 64);
    for (size_t i = 0; i < print_lim; ++i) {
        const int32_t id = prompt_ids[i];
        if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
            bpe.decode_token_into(vocab[id], tok_decode_buf);
            std::fwrite(tok_decode_buf.data(), 1, tok_decode_buf.size(), stdout);
        }
    }
    if (prompt_ids.size() > print_lim) std::printf(" ... [+%zu tokens]", prompt_ids.size() - print_lim);
    if (track14_facade) {
        std::string prompt_text;
        prompt_text.reserve(prompt_ids.size() * 4);
        for (int32_t id : prompt_ids) {
            if (id >= 0 && static_cast<size_t>(id) < vocab.size()) {
                bpe.decode_token_into(vocab[id], tok_decode_buf);
                prompt_text.append(tok_decode_buf);
            }
        }
        const auto tb = track14_facade->begin_turn(prompt_text, prompt_ids);
        if (track14_cfg.enable_quality_guards) {
            if (rt.lora_rank > 0) {
                rt.lora_eff_scale *= tb.active_lora_scale;
                if (enable_spec && rt.d_lora_A && rt.d_lora_B && rt.lora_rank > 0) {
                    if (mtp.d_lora_A) {
                        mtp.lora_eff_scale = rt.lora_eff_scale;
                    } else {
                        mtp.attach_lora(rt.d_lora_A, rt.d_lora_B, rt.lora_rank, rt.lora_eff_scale);
                    }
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
        check_hip(hipMemcpyAsync(h_logits.data(), rt.d_logits, static_cast<size_t>(rt.kV) * sizeof(float), hipMemcpyDeviceToHost, rt.stream), "dump_logits");
        check_hip(hipStreamSynchronize(rt.stream), "dump_logits sync");
        std::ofstream ofs(dump_logits_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(h_logits.data()), static_cast<std::streamsize>(h_logits.size() * sizeof(float)));
        std::printf("DUMPED LOGITS: %s (%d floats)\n", dump_logits_path.c_str(), rt.kV);
    }

    // Decode loop
    std::vector<int32_t> gen_ids;
    gen_ids.reserve(static_cast<size_t>(std::max(0, max_tokens)));
    long spec_rounds = 0;
    long spec_drafted = 0;
    long spec_accepted = 0;
    long spec_k_hist[5] = {};
    int cur_k = spec_k;
    float ema_acc = 0.65f;
    const bool use_entropy_spec = (spec_auto && strata::core::entropy_spec_depth_enabled());
    strata::core::EntropyAdaptiveSpecConfig entropy_spec_cfg{};
    entropy_spec_cfg.min_depth = 1u;
    entropy_spec_cfg.max_depth = 4u;
    entropy_spec_cfg.min_beam_width = 1u;
    entropy_spec_cfg.max_beam_width = 1u;
    entropy_spec_cfg.verify_base_latency_us = 15500.0;
    entropy_spec_cfg.draft_step_latency_us = 1800.0;
    entropy_spec_cfg.verify_node_latency_us = 1400.0;
    strata::core::EntropyAdaptiveSpecController entropy_spec_ctrl(entropy_spec_cfg);
    strata::mix::Pr27SotaMixBridge pr27_sota_bridge;
    pr27_sota_bridge.init(max_ctx, vocab.size());

    const bool use_autosam = (enable_spec && getenv_int("STRATA_MTP_AUTOSAM", 0) != 0);
    strata::mix::AutoSamMatcher autosam;
    long sam_overrides = 0;
    if (use_autosam) {
        const int raw_min_m = getenv_int("STRATA_MTP_AUTOSAM_MIN_MATCH", 3);
        const int min_m = (raw_min_m >= 3) ? raw_min_m : 3;
        autosam.init(min_m);
        autosam.push_batch_2way(prompt_ids.data(), prompt_ids.size());
    }
    const auto td0 = std::chrono::steady_clock::now();
    if (!enable_spec) {
        const bool use_track14_sampler =
            (track14_facade && track14_cfg.enable_lossless_sampler &&
             track14_cfg.sampler_preset != strata::mix::SamplerPreset::ExactGreedy);
        std::vector<float> track14_h_logits;
        std::vector<int32_t> track14_history;
        if (max_tokens > 0 && use_track14_sampler) {
            track14_h_logits.resize(static_cast<size_t>(rt.kV));
            track14_history.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens));
            track14_history.assign(prompt_ids.begin(), prompt_ids.end());
        }
        // Wave 13a/19: pin logits host buffer once and fuse step + logits D2H into one sync.
        ScopedHostPin track14_logits_pin(
            (max_tokens > 0 && use_track14_sampler) ? track14_h_logits.data() : nullptr,
            track14_h_logits.size() * sizeof(float));
        if (max_tokens > 0 && use_track14_sampler) {
            check_hip(hipMemcpyAsync(track14_h_logits.data(), rt.d_logits,
                                     static_cast<size_t>(rt.kV) * sizeof(float),
                                     hipMemcpyDeviceToHost, rt.stream),
                      "track14 logits D2H");
            check_hip(hipStreamSynchronize(rt.stream), "track14 logits sync");
            next_tok = strata::mix::LosslessSampler::sample(
                track14_h_logits, track14_history, track14_facade->active_sampler_config(), track14_rng);
        }
        for (int g = 0; g < max_tokens; ++g) {
            gen_ids.push_back(next_tok);
            if (use_track14_sampler) track14_history.push_back(next_tok);
            if (track14_facade) track14_facade->append_emitted_token(next_tok);
            if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
                bpe.decode_token_into(vocab[next_tok], tok_decode_buf);
                std::fwrite(tok_decode_buf.data(), 1, tok_decode_buf.size(), stdout);
                std::fflush(stdout);
            }
            if (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id) break;
            if (g + 1 < max_tokens) {
                if (use_track14_sampler) {
                    rt.step_logits(next_tok, track14_h_logits.data());
                    next_tok = strata::mix::LosslessSampler::sample(
                        track14_h_logits, track14_history, track14_facade->active_sampler_config(), track14_rng);
                } else {
                    next_tok = rt.step(next_tok, true);
                }
            }
        }
    } else {
        // Emit first token from prefill
        gen_ids.push_back(next_tok);
        if (track14_facade) track14_facade->append_emitted_token(next_tok);
        if (use_autosam) autosam.push_2way(next_tok);
        if (next_tok >= 0 && static_cast<size_t>(next_tok) < vocab.size()) {
            bpe.decode_token_into(vocab[next_tok], tok_decode_buf);
            std::fwrite(tok_decode_buf.data(), 1, tok_decode_buf.size(), stdout);
            std::fflush(stdout);
        }
        bool stopped = (next_tok == eos_id || next_tok == eot_id || next_tok == pad_id);
        int active_k = cur_k;
        strata::mix::DrafterKind active_drafter = strata::mix::DrafterKind::MTP;

        // Wave 18 (Muse #8 SPEC_PROB): opt-in probabilistic speculative verification when sampling is active.
        const auto spec_prob_cfg = strata::mix::SpecProbConfig::from_env();
        const bool spec_prob_eligible =
            (track14_facade && track14_cfg.enable_lossless_sampler &&
             spec_prob_cfg.active_for(track14_facade->active_sampler_config()));
        strata::mix::SpecProbGate spec_prob_gate{};
        strata::mix::SpecProbScratch sp_scratch{};
        std::vector<float> sp_target_logits;
        std::vector<float> sp_draft_logits;
        std::vector<int32_t> sp_history;
        bool sp_has_draft_q = false;
        if (spec_prob_eligible) {
            sp_target_logits.resize(static_cast<size_t>(rt.kMaxN) * static_cast<size_t>(rt.kV));
            sp_draft_logits.resize(static_cast<size_t>(rt.kV));
            sp_scratch.init(rt.kV, 4);
            sp_history.reserve(prompt_ids.size() + static_cast<size_t>(max_tokens) + 8);
            sp_history.assign(prompt_ids.begin(), prompt_ids.end());
            sp_history.push_back(next_tok);
        }
        ScopedHostPin sp_target_pin(
            spec_prob_eligible ? sp_target_logits.data() : nullptr,
            sp_target_logits.size() * sizeof(float));
        ScopedHostPin sp_draft_pin(
            spec_prob_eligible ? sp_draft_logits.data() : nullptr,
            sp_draft_logits.size() * sizeof(float));

        while (!stopped && static_cast<int>(gen_ids.size()) < max_tokens) {
            const int N = active_k + 1;
            int32_t win[5] = {next_tok, draft[0], draft[1], draft[2], draft[3]};
            int32_t am[5] = {};
            int keep = 1;
            const int pos_before = rt.pos;
            const bool run_spec_prob = spec_prob_eligible && !spec_prob_gate.tripped && sp_has_draft_q;
            if (run_spec_prob) {
                rt.verify_logits_step(win, N, sp_target_logits.data());
                const auto sp_res = strata::mix::verify_spec_prob_round(
                    draft, active_k, sp_scratch, sp_target_logits.data(), rt.kV,
                    sp_history, track14_facade->active_sampler_config(), track14_rng);
                keep = std::max(1, std::min(N, static_cast<int>(sp_res.tokens.size())));
                for (int j = 0; j < keep; ++j) am[j] = sp_res.tokens[static_cast<size_t>(j)];
                rt.commit_accepted(win, N, keep);
                spec_prob_gate.record(active_k, keep - 1, spec_prob_cfg);
            } else {
                rt.verify_step(win, N, am, keep);
            }
            ++spec_rounds;
            if (active_k >= 0 && active_k < 5) ++spec_k_hist[active_k];
            spec_drafted += active_k;
            spec_accepted += (keep - 1);
            if (track14_facade && track14_cfg.enable_composite_drafter) {
                track14_facade->record_drafter_observation(active_drafter, active_k, keep - 1);
            }

            for (int j = 0; j < keep; ++j) {
                const int32_t tok = am[j];
                gen_ids.push_back(tok);
                if (spec_prob_eligible) sp_history.push_back(tok);
                if (track14_facade) track14_facade->append_emitted_token(tok);
                if (use_autosam) autosam.push_2way(tok);
                if (tok >= 0 && static_cast<size_t>(tok) < vocab.size()) {
                    bpe.decode_token_into(vocab[tok], tok_decode_buf);
                    std::fwrite(tok_decode_buf.data(), 1, tok_decode_buf.size(), stdout);
                    std::fflush(stdout);
                }
                if (tok == eos_id || tok == eot_id || tok == pad_id || static_cast<int>(gen_ids.size()) >= max_tokens) {
                    stopped = true;
                    break;
                }
            }
            if (stopped) break;

            if (spec_auto) {
                if (use_entropy_spec) {
                    const std::uint32_t d_cnt = static_cast<std::uint32_t>(std::max(1, active_k));
                    const std::uint32_t a_cnt = static_cast<std::uint32_t>(std::max(0, keep - 1));
                    entropy_spec_ctrl.record_verify_outcome(d_cnt, a_cnt);
                    const double ema_p = entropy_spec_ctrl.ema_acceptance_rate();
                    strata::core::DraftLogitEntropyMetrics m{};
                    m.valid = true;
                    m.status = strata::core::EntropySpecNumericStatus::Ok;
                    m.normalized_entropy = std::clamp(1.0 - ema_p, 0.01, 0.99);
                    m.shannon_entropy = m.normalized_entropy * 3.0;
                    m.top1_prob = std::clamp(ema_p, 0.05, 0.99);
                    m.top2_prob = std::clamp((1.0 - ema_p) * 0.5, 0.0, 0.45);
                    m.top1_top2_margin = std::max(0.0, m.top1_prob - m.top2_prob);
                    const auto plan = entropy_spec_ctrl.plan_step(m);
                    cur_k = std::clamp(static_cast<int>(plan.target_depth), 1, 4);
                } else {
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
                        sp_has_draft_q = false;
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
                sp_has_draft_q = false;
                active_drafter = strata::mix::DrafterKind::None;
            } else {
                const bool sample_q = spec_prob_eligible && !spec_prob_gate.tripped;
                const float d_temp = sample_q ? spec_prob_cfg.effective_draft_temp(track14_facade->active_sampler_config()) : 0.0f;
                if (sample_q) {
                    mtp.step_logits(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, sp_draft_logits.data());
                    draft[0] = strata::mix::sample_spec_prob_draft(
                        sp_draft_logits.data(), mtp.logits_vocab_size(), mtp.frspec_ids_host(),
                        rt.kV, d_temp, track14_rng, sp_scratch.draft_q[0], sp_scratch.draft_q_touched[0]);
                    for (int j = 1; j < cur_k; ++j) {
                        mtp.step_logits(mtp.last_stream(), &draft[j - 1], 1,
                                        pos_before + keep + j - 1,
                                        /*commit_kv=*/false, sp_draft_logits.data());
                        draft[j] = strata::mix::sample_spec_prob_draft(
                            sp_draft_logits.data(), mtp.logits_vocab_size(), mtp.frspec_ids_host(),
                            rt.kV, d_temp, track14_rng,
                            sp_scratch.draft_q[static_cast<size_t>(j)],
                            sp_scratch.draft_q_touched[static_cast<size_t>(j)]);
                    }
                } else {
                    draft[0] = mtp.step(rt.d_h, am, keep, pos_before, /*commit_kv=*/true, /*want_next=*/true);
                    for (int j = 1; j < cur_k; ++j) {
                        draft[j] = mtp.step(mtp.last_stream(), &draft[j - 1], 1,
                                            pos_before + keep + j - 1,
                                            /*commit_kv=*/false, /*want_next=*/true);
                    }
                }
                sp_has_draft_q = sample_q;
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
    const double safe_prompt_n = static_cast<double>(std::max<size_t>(1, prompt_ids.size()));
    const double safe_decode_n = static_cast<double>(std::max(1, decode_steps));
    std::printf("Prefill : %zu toks in %.1f ms (%.2f ms/tok, %.1f tok/s)\n",
                prompt_ids.size(), prefill_ms, prefill_ms / safe_prompt_n,
                1000.0 * prompt_ids.size() / std::max(1e-6, prefill_ms));
    std::printf("Decode  : %zu toks (%d steps) in %.1f ms (%.2f ms/tok, %.2f tok/s)\n",
                gen_ids.size(), decode_steps, decode_ms, decode_ms / safe_decode_n,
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
    if (rt.ple_table) {
        const std::string ple_rep = rt.ple_table->io_report();
        if (!ple_rep.empty()) {
            std::printf("PLE IO  : %s\n", ple_rep.c_str());
        } else {
            std::printf("PLE IO  : mode=%s, bytes_read=%llu\n",
                        (rt.ple_table->mode() == strata::kernels::PleIo::Direct) ? "direct" : (rt.ple_table->locked() ? "ram" : "mmap"),
                        static_cast<unsigned long long>(rt.ple_table->bytes_read()));
        }
    }
    std::printf("0-SSD   : pswpin_delta=%llu, pswpout_delta=%llu (%s)\n",
                static_cast<unsigned long long>(sw_in1 - sw_in0),
                static_cast<unsigned long long>(sw_out1 - sw_out0),
                (sw_in1 == sw_in0 && sw_out1 == sw_out0) ? "PASS" : "FAIL");
    return 0;
}
