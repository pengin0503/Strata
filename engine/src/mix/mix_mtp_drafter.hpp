// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_mtp_drafter.hpp
// Lightweight native gfx1101 MTP drafter for strata-mix using Qwen4-35B-A3B-MTP.strata.
// Keeps trunk dense weights in BF16 (2x less bandwidth than FP32) and shares target
// Mix1GpuModel's embed_row_f32 + i8 lm_head.
#pragma once

#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/mix1_gpu_model.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"
#include "strata/q4lite/q4_file.hpp"

#include "q4_attn.hpp"
#include "q4_glue.hpp"
#include "q4_moe.hpp"
#include "q4_spec.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::mix {

struct MixMtpDrafter {
    static constexpr int kD = 2048;
    static constexpr int kHc = 4;
    static constexpr int kHD = kHc * kD;
    static constexpr int kHcRank = 256;
    static constexpr int kNExp = 256;
    static constexpr int kTopK = 8;
    static constexpr int kIMoe = 512;
    static constexpr int kIShared = 512;
    static constexpr int kV = 248320;
    static constexpr int kMaxN = 8;
    static constexpr float kEps = 1e-6f;

    struct HcBf16 {
        const float* norm = nullptr;      // [HD] raw (hc_norm adds +1)
        const uint16_t* down = nullptr;   // [hc_rank, HD] BF16
        const uint16_t* up = nullptr;     // [HD, hc_rank] BF16
        const uint16_t* inject = nullptr; // [hc, HD] BF16 (nullptr for final mixer)
    };

    strata::q4lite::Q4Cfg c{};
    strata::q4lite::AttnShape as{};
    strata::q4lite::AttnWeights aw{};
    strata::q4lite::AttnState ast{};
    strata::q4lite::AttnScratch asc{};
    strata::q4lite::AttnWinDev win{};
    strata::q4lite::AttnVerifyBuf vb{};

    // Device weight arenas
    void* w_f32_arena = nullptr;
    void* w_bf16_arena = nullptr;
    size_t w_bytes = 0;

    const float* emb_n = nullptr;
    const float* hid_n = nullptr;
    float* gamma = nullptr;
    const uint16_t* fc_emb = nullptr;
    const uint16_t* fc_hid = nullptr;
    HcBf16 ahc{}, mhc{}, fhc{};
    const uint16_t *wq = nullptr, *wk = nullptr, *wv = nullptr, *wo = nullptr, *w_ix = nullptr;
    const uint16_t *router = nullptr, *sh_g = nullptr, *sh_u = nullptr, *sh_d = nullptr, *sh_gate = nullptr;

    // 256 routed experts (Section 4 of MTP.strata; Wave 22: optional pinned DDR5 RAM tier)
    uint8_t* sec4 = nullptr;
    uint8_t* h_sec4_ram_pinned = nullptr;
    const uint8_t* sec4_dev_base = nullptr;
    strata::q4lite::ExpertDesc* d_experts = nullptr;
    const uint8_t** slab_tab = nullptr;
    size_t expert_bytes = 0;
    size_t expert_ram_bytes = 0;
    int expert_ram_count = 0;

    // Scratch & KV arena
    void* arena = nullptr;
    size_t arena_bytes = 0;
    float *d_E = nullptr, *d_en = nullptr, *d_e2 = nullptr, *d_HN = nullptr, *d_H2 = nullptr;
    float *d_Rm = nullptr, *d_Rsel = nullptr, *d_R_in = nullptr, *d_hn = nullptr, *d_t = nullptr, *d_raw = nullptr;
    float *d_x = nullptr, *d_y = nullptr, *d_xr = nullptr;
    float *d_pq = nullptr, *d_pk = nullptr, *d_pv = nullptr, *d_pix = nullptr, *d_po = nullptr;
    float *d_rlog = nullptr, *d_rw = nullptr, *d_shg = nullptr, *d_shu = nullptr, *d_sha = nullptr;
    float *d_shy = nullptr, *d_sg = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_ye = nullptr;
    float* d_lg = nullptr;
    float* d_ix_tail_saved = nullptr;
    bool has_saved_tail = false;
    bool use_graph = false;
    bool kv_hybrid = false;
    bool kv_cold_q4 = false;
    uint8_t* h_mtp_kv_pinned = nullptr;
    bool use_q4_lmhead = false;
    bool use_frspec_48k = false;
    int frspec_rows = 0;
    int32_t* d_fr_ids = nullptr;
    std::vector<int32_t> h_fr_ids;
    uint8_t* d_lm_q4 = nullptr;
    uint16_t* d_lm_s4 = nullptr;
    size_t q4_lm_bytes = 0;
    hipGraphExec_t chain_graph = nullptr;
    bool chain_warmed = false;
    hipGraphExec_t ref_graph[kMaxN + 1] = {};
    bool ref_warmed[kMaxN + 1] = {};
    hipGraphExec_t ref_nohead_graph[kMaxN + 1] = {};
    bool ref_nohead_warmed[kMaxN + 1] = {};
    const float* ref_R_ptr[kMaxN + 1] = {};
    const float* ref_nohead_R_ptr[kMaxN + 1] = {};
    bool use_fused_moe = false;
    bool legacy_r_copy = false;
    int *d_ridx = nullptr, *d_arg = nullptr, *d_moe_ctr = nullptr;

    // Optional shared GPU lm_head LoRA (non-owning d_lora_A / d_lora_B, owning d_lora_B_fr / d_lora_z)
    const uint16_t* d_lora_A = nullptr;
    const uint16_t* d_lora_B = nullptr;
    uint16_t* d_lora_B_fr = nullptr;
    size_t lora_b_fr_bytes = 0;
    float* d_lora_z = nullptr;
    int lora_rank = 0;
    float lora_eff_scale = 0.0f;

    float* h_embed_pinned = nullptr;
    int* h_arg_pinned = nullptr;

    hipStream_t stream = nullptr;
    hipEvent_t ev_emb_h2d = nullptr;
    bool emb_h2d_inflight = false;
    const strata::core::Mix1GpuModel* target = nullptr;
    int max_ctx = 4096;
    double load_sec = 0.0;
    bool loaded = false;

    static uint16_t f32_to_bf16(float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(uint32_t));
        if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN, avoid Inf overflow
        }
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    }

    static void check(hipError_t e, const char* what) {
        if (e != hipSuccess) {
            std::fprintf(stderr, "MTP HIP error at %s: %s\n", what, hipGetErrorString(e));
            std::exit(1);
        }
    }

    bool init(const std::string& mtp_path,
              const strata::core::Mix1GpuModel& tgt,
              int ctx_len,
              hipStream_t s,
              std::string& err) {
        const auto t0 = std::chrono::steady_clock::now();
        target = &tgt;
        stream = s;
        max_ctx = ((ctx_len + 3) / 4) * 4;

        strata::q4lite::Q4File f;
        if (!f.open(mtp_path, err)) return false;
        if (f.man().shard_role.rfind("mtp", 0) != 0) {
            err = "not an MTP sidecar (shard_role '" + f.man().shard_role + "')";
            return false;
        }
        c = f.cfg();

        auto al = [](size_t x) { return (x + 255u) & ~size_t(255u); };
        auto read_vec = [&](const std::string& name, int64_t numel, float add, std::vector<float>& v) -> bool {
            const strata::q4lite::TensorInfo* ti = f.man().find(name);
            if (!ti) { err = "MTP missing tensor: " + name; return false; }
            if (ti->numel() != numel) { err = "MTP shape mismatch: " + name; return false; }
            if (!f.read_float(*ti, 1, v, err)) return false;
            if (add != 0.0f) for (float& x : v) x += add;
            return true;
        };

        const std::string a = "mtp.layers.0.attn_hyper_connection.";
        const std::string m = "mtp.layers.0.mlp_hyper_connection.";
        const std::string fh = "mtp.hyper_connection_mixer.";
        const std::string sa = "mtp.layers.0.self_attn.";
        const std::string ml = "mtp.layers.0.mlp.";
        const int64_t D = c.D, HD = c.hcD(), R = c.hc_rank;

        // 1. FP32 norm weights (raw for hc_norm, +1 for AttnWeights)
        struct F32Item { std::string name; int64_t numel; float add; const float** dst; };
        std::vector<F32Item> f32_items = {
            {"mtp.pre_fc_norm_embedding.weight", D, 0.0f, &emb_n},
            {"mtp.pre_fc_norm_hidden.weight", HD, 0.0f, &hid_n},
            {a + "hc_norm.weight", HD, 0.0f, &ahc.norm},
            {m + "hc_norm.weight", HD, 0.0f, &mhc.norm},
            {fh + "hc_norm.weight", HD, 0.0f, &fhc.norm},
        };
        const size_t gam_n = static_cast<size_t>(2 * c.head_dim + 2 * c.ix_dim);
        size_t f32_tot = al(gam_n * 4);
        for (const auto& it : f32_items) f32_tot += al(static_cast<size_t>(it.numel) * 4);
        check(hipMalloc(&w_f32_arena, f32_tot), "mtp f32 malloc");
        size_t at = 0;
        std::vector<float> tmp;
        for (const auto& it : f32_items) {
            if (!read_vec(it.name, it.numel, it.add, tmp)) return false;
            check(hipMemcpy(static_cast<uint8_t*>(w_f32_arena) + at, tmp.data(), tmp.size() * 4, hipMemcpyHostToDevice), "mtp f32 h2d");
            *it.dst = reinterpret_cast<const float*>(static_cast<uint8_t*>(w_f32_arena) + at);
            at += al(tmp.size() * 4);
        }
        {
            std::vector<float> g;
            const char* names[4] = {"q_norm.weight", "k_norm.weight", "indexer.q_layernorm.weight", "indexer.k_layernorm.weight"};
            const int64_t lens[4] = {c.head_dim, c.head_dim, c.ix_dim, c.ix_dim};
            for (int i = 0; i < 4; ++i) {
                if (!read_vec(sa + names[i], lens[i], 1.0f, tmp)) return false;
                g.insert(g.end(), tmp.begin(), tmp.end());
            }
            gamma = reinterpret_cast<float*>(static_cast<uint8_t*>(w_f32_arena) + at);
            check(hipMemcpy(gamma, g.data(), g.size() * 4, hipMemcpyHostToDevice), "mtp gamma h2d");
            aw = strata::q4lite::AttnWeights{gamma, gamma + c.head_dim, gamma + 2 * c.head_dim, gamma + 2 * c.head_dim + c.ix_dim};
        }

        // 2. BF16 dense matrices (2x less VRAM & 2x faster GEMV on gfx1101)
        struct Bf16Item { std::string name; int64_t numel; const uint16_t** dst; };
        std::vector<Bf16Item> bf16_items = {
            {"mtp.fc_embedding.weight", D * D, &fc_emb},
            {"mtp.fc_hidden.weight", D * D, &fc_hid},
            {a + "input_mix_weight_down.weight", R * HD, &ahc.down},
            {a + "input_mix_weight_up.weight", R * HD, &ahc.up},
            {a + "block_inject_weight.weight", c.hc * HD, &ahc.inject},
            {m + "input_mix_weight_down.weight", R * HD, &mhc.down},
            {m + "input_mix_weight_up.weight", R * HD, &mhc.up},
            {m + "block_inject_weight.weight", c.hc * HD, &mhc.inject},
            {fh + "input_mix_weight_down.weight", R * HD, &fhc.down},
            {fh + "input_mix_weight_up.weight", R * HD, &fhc.up},
            {sa + "q_proj.weight", int64_t(c.n_head) * 2 * c.head_dim * D, &wq},
            {sa + "k_proj.weight", int64_t(c.kv_dim()) * D, &wk},
            {sa + "v_proj.weight", int64_t(c.kv_dim()) * D, &wv},
            {sa + "o_proj.weight", D * c.q_dim(), &wo},
            {sa + "indexer.index_qk_proj.weight", int64_t(c.ix_heads + c.ix_kv_heads) * c.ix_dim * D, &w_ix},
            {ml + "gate.weight", int64_t(c.n_exp) * D, &router},
            {ml + "shared_expert.gate_proj.weight", int64_t(c.I_shared) * D, &sh_g},
            {ml + "shared_expert.up_proj.weight", int64_t(c.I_shared) * D, &sh_u},
            {ml + "shared_expert.down_proj.weight", D * c.I_shared, &sh_d},
            {ml + "shared_expert_gate.weight", D, &sh_gate},
        };
        size_t bf16_tot = 0;
        for (const auto& it : bf16_items) bf16_tot += al(static_cast<size_t>(it.numel) * 2);
        check(hipMalloc(&w_bf16_arena, bf16_tot), "mtp bf16 malloc");
        at = 0;
        std::vector<uint16_t> btmp;
        for (const auto& it : bf16_items) {
            if (!read_vec(it.name, it.numel, 0.0f, tmp)) return false;
            btmp.resize(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) btmp[i] = f32_to_bf16(tmp[i]);
            check(hipMemcpy(static_cast<uint8_t*>(w_bf16_arena) + at, btmp.data(), btmp.size() * 2, hipMemcpyHostToDevice), "mtp bf16 h2d");
            *it.dst = reinterpret_cast<const uint16_t*>(static_cast<uint8_t*>(w_bf16_arena) + at);
            at += al(btmp.size() * 2);
        }
        w_bytes = f32_tot + bf16_tot;

        // 3. Section 4 experts (repack with fp16 S_xd = 1.0 prefix, identical to Q4Mtp::load)
        // Wave 22: Optional / auto-budgeted cold MTP MoE expert DDR5 RAM tiering via slab_tab
        // (zero kernel changes, 0 B SSD writes; default off to preserve --baseline/--tuned).
        {
            const uint64_t tot = f.section_bytes(4), base = f.section_offset(4);
            const size_t sx = static_cast<size_t>(c.I_moe) * 2;
            std::vector<uint8_t> raw(static_cast<size_t>(tot));
            constexpr size_t kStage = 64ull << 20;
            for (uint64_t done = 0; done < tot; done += kStage) {
                const size_t n = static_cast<size_t>(std::min<uint64_t>(kStage, tot - done));
                if (!f.reader().read_at(base + done, raw.data() + done, n, err)) return false;
            }
            std::vector<strata::q4lite::ExpertDesc> desc(c.n_exp);
            size_t total_packed = 0;
            for (int e = 0; e < c.n_exp; ++e) {
                const auto& en = f.expert(0, e);
                const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * strata::q4lite::sk_bytes(en.dn_code_id);
                strata::q4lite::ExpertDesc d{};
                d.gu_code = en.gu_code_id;
                d.dn_code = en.dn_code_id;
                d.dn_off = static_cast<int>(sx + en.dn_offset);
                d.body_bytes = static_cast<int>((sx + en.dn_offset + dn_b + 255) / 256 * 256);
                total_packed += static_cast<size_t>(d.body_bytes);
                desc[e] = d;
            }

            // Decide how many hot experts stay in VRAM vs cold experts tiered to pinned DDR5 RAM.
            int vram_keep = c.n_exp;
            if (const char* env_tier = std::getenv("STRATA_MIX_MTP_EXPERT_RAM_TIER")) {
                if (std::strcmp(env_tier, "0") == 0 || std::strcmp(env_tier, "off") == 0 ||
                    std::strcmp(env_tier, "false") == 0) {
                    vram_keep = c.n_exp;
                } else if (std::strcmp(env_tier, "auto") == 0) {
                    size_t free_b = 0, total_b = 0;
                    if (hipMemGetInfo(&free_b, &total_b) == hipSuccess && total_b > 0) {
                        size_t eff_free_b = free_b;
                        if (const char* cap_env = std::getenv("STRATA_HIP_SAFE_CAP_MIB")) {
                            const long long cap_v = std::atoll(cap_env);
                            if (cap_v >= 4096) {
                                const size_t cap_b = static_cast<size_t>(cap_v) << 20;
                                const size_t used_b = (total_b > free_b) ? (total_b - free_b) : 0;
                                const size_t cap_avail = (cap_b > used_b) ? (cap_b - used_b) : 0;
                                eff_free_b = std::min(eff_free_b, cap_avail);
                            }
                        }
                        size_t reserve_mib = 1024;
                        if (const char* env_res = std::getenv("STRATA_MIX_MTP_EXPERT_VRAM_RESERVE_MIB")) {
                            const long r = std::strtol(env_res, nullptr, 10);
                            if (r >= 0 && r <= 16384) reserve_mib = static_cast<size_t>(r);
                        }
                        const size_t reserve_b = reserve_mib << 20;
                        if (eff_free_b < reserve_b + total_packed) {
                            const size_t budget = (eff_free_b > reserve_b) ? (eff_free_b - reserve_b) : 0;
                            size_t used = 0;
                            vram_keep = 0;
                            for (int e = 0; e < c.n_exp; ++e) {
                                const size_t eb = static_cast<size_t>(desc[e].body_bytes);
                                if (used + eb > budget) break;
                                used += eb;
                                ++vram_keep;
                            }
                        }
                    }
                } else if (std::strcmp(env_tier, "1") == 0 || std::strcmp(env_tier, "on") == 0 ||
                           std::strcmp(env_tier, "true") == 0 || std::strcmp(env_tier, "all") == 0) {
                    vram_keep = 0;
                    if (const char* env_keep = std::getenv("STRATA_MIX_MTP_EXPERT_VRAM_COUNT")) {
                        char* endp = nullptr;
                        const long k = std::strtol(env_keep, &endp, 10);
                        if (endp != env_keep) {
                            vram_keep = static_cast<int>(std::max<long>(0, std::min<long>(k, c.n_exp)));
                        }
                    }
                } else {
                    char* endp = nullptr;
                    const long offload = std::strtol(env_tier, &endp, 10);
                    if (endp != env_tier && offload > 0) {
                        const int off_clamped = static_cast<int>(std::min<long>(offload, c.n_exp));
                        vram_keep = c.n_exp - off_clamped;
                    }
                }
            }

            std::vector<uint8_t> in_vram(static_cast<size_t>(c.n_exp), 1);
            std::vector<size_t> pool_offs(static_cast<size_t>(c.n_exp), 0);
            size_t vram_cur = 0, ram_cur = 0;
            for (int e = 0; e < c.n_exp; ++e) {
                const size_t eb = static_cast<size_t>(desc[e].body_bytes);
                if (e < vram_keep) {
                    in_vram[e] = 1;
                    pool_offs[e] = vram_cur;
                    desc[e].off = vram_cur;
                    vram_cur += eb;
                } else {
                    in_vram[e] = 0;
                    pool_offs[e] = ram_cur;
                    desc[e].off = ram_cur;
                    ram_cur += eb;
                }
            }

            const uint8_t* d_sec4_ram = nullptr;
            if (ram_cur > 0) {
                check(hipHostMalloc(&h_sec4_ram_pinned, ram_cur, hipHostMallocMapped), "mtp sec4 ram pinned");
                void* d_ram_ptr = nullptr;
                check(hipHostGetDevicePointer(&d_ram_ptr, h_sec4_ram_pinned, 0), "mtp sec4 ram devptr");
                d_sec4_ram = static_cast<const uint8_t*>(d_ram_ptr);
            }

            // Avoid full-buffer zero-fill on DDR5; zero only each expert's 0..255B alignment tail.
            std::unique_ptr<uint8_t[]> packed_vram(vram_cur > 0 ? new uint8_t[vram_cur] : nullptr);
            for (int e = 0; e < c.n_exp; ++e) {
                const auto& en = f.expert(0, e);
                uint8_t* dst = in_vram[e] ? (packed_vram.get() + pool_offs[e]) : (h_sec4_ram_pinned + pool_offs[e]);
                uint16_t* sxd = reinterpret_cast<uint16_t*>(dst);
                for (int i = 0; i < c.I_moe; ++i) sxd[i] = 0x3C00;  // fp16 1.0
                const size_t dn_b = static_cast<size_t>(c.D) * c.I_moe / 256 * strata::q4lite::sk_bytes(en.dn_code_id);
                const size_t body_len = static_cast<size_t>(en.dn_offset) + dn_b;
                if (en.body_offset > raw.size() || body_len > raw.size() - en.body_offset ||
                    sx + body_len > static_cast<size_t>(desc[e].body_bytes)) {
                    err = "MTP expert body_offset/body_len out of bounds";
                    return false;
                }
                std::memcpy(dst + sx, raw.data() + en.body_offset, body_len);
                const size_t payload_b = sx + body_len;
                const size_t pad_b = static_cast<size_t>(desc[e].body_bytes) - payload_b;
                if (pad_b > 0) std::memset(dst + payload_b, 0, pad_b);
            }
            // Release raw staging buffer before VRAM allocation/upload to cut peak DDR5 RSS in half.
            raw.clear();
            raw.shrink_to_fit();

            if (vram_cur > 0) {
                check(hipMalloc(&sec4, vram_cur), "mtp sec4");
                check(hipMemcpy(sec4, packed_vram.get(), vram_cur, hipMemcpyHostToDevice), "mtp sec4 h2d");
            }
            sec4_dev_base = sec4 ? sec4 : d_sec4_ram;
            expert_bytes = vram_cur;
            expert_ram_bytes = ram_cur;
            expert_ram_count = c.n_exp - vram_keep;
            if (expert_ram_count > 0) {
                std::fprintf(stderr,
                             "MTP expert RAM tier: %d/%d cold experts in pinned DDR5 RAM (%.1f MiB RAM, %.1f MiB VRAM, 0 B SSD)\n",
                             expert_ram_count, c.n_exp, ram_cur / 1048576.0, vram_cur / 1048576.0);
            }

            std::vector<const uint8_t*> slabs(c.n_exp);
            for (int e = 0; e < c.n_exp; ++e) {
                slabs[e] = in_vram[e] ? (sec4 + pool_offs[e]) : (d_sec4_ram + pool_offs[e]);
            }
            check(hipMalloc(&d_experts, desc.size() * sizeof(strata::q4lite::ExpertDesc)), "mtp d_experts");
            check(hipMemcpy(d_experts, desc.data(), desc.size() * sizeof(strata::q4lite::ExpertDesc), hipMemcpyHostToDevice), "mtp d_experts h2d");
            check(hipMalloc(&slab_tab, slabs.size() * sizeof(void*)), "mtp slab_tab");
            check(hipMemcpy(slab_tab, slabs.data(), slabs.size() * sizeof(void*), hipMemcpyHostToDevice), "mtp slab_tab h2d");
        }

        // 4. Scratch + own KV cache
        as.nh = c.n_head; as.nkv = c.n_kv; as.hd = c.head_dim; as.n_rot = c.rope_dim;
        as.ixh = c.ix_heads; as.ixd = c.ix_dim; as.ixb = c.ix_group; as.ix_budget = c.ix_budget;
        const size_t M = kMaxN;
        const size_t fl[] = {
            M * D, M * D, M * D, M * HD, M * HD,
            M * HD, static_cast<size_t>(HD), M * HD, M * HD, M * c.hc_rank, M * c.hc,
            M * D, M * D, M * D,
            M * 2 * c.q_dim(), M * c.kv_dim(), M * c.kv_dim(), M * as.ix_width(), M * c.q_dim(),
            M * c.n_exp, M * c.top_k, M * c.I_shared, M * c.I_shared, M * c.I_shared,
            M * D, M, M * c.top_k * 2 * c.I_moe, M * c.top_k * c.I_moe, M * c.top_k * D,
            static_cast<size_t>(kV)
        };
        float** fp[] = {
            &d_E, &d_en, &d_e2, &d_HN, &d_H2,
            &d_Rm, &d_Rsel, &d_R_in, &d_hn, &d_t, &d_raw,
            &d_x, &d_y, &d_xr,
            &d_pq, &d_pk, &d_pv, &d_pix, &d_po,
            &d_rlog, &d_rw, &d_shg, &d_shu, &d_sha,
            &d_shy, &d_sg, &d_gu, &d_act, &d_ye,
            &d_lg
        };
        const size_t asc_b = al(strata::q4lite::attn_scratch_bytes(as, kMaxN, max_ctx));
        int mtp_kv_ram_min_ctx = 65536;
        if (const char* env_kv_min = std::getenv("STRATA_MIX_MTP_KV_RAM_MIN_CTX")) {
            char* endp = nullptr;
            const long v = std::strtol(env_kv_min, &endp, 10);
            if (endp != env_kv_min && v >= 0 && v <= (1L << 24)) {
                mtp_kv_ram_min_ctx = static_cast<int>(v);
            }
        }
        const bool mtp_kv_ram = kv_hybrid && (max_ctx >= mtp_kv_ram_min_ctx);
        const size_t ast_b = al(mtp_kv_ram ? strata::q4lite::attn_state_bytes_ext(as, max_ctx)
                                           : strata::q4lite::attn_state_bytes(as, max_ctx));
        const size_t win_b = al(strata::q4lite::attn_win_dev_bytes(as));
        const size_t vb_b = al(strata::q4lite::attn_verify_bytes(as));
        const size_t tail_b = al(static_cast<size_t>(3) * as.ixd * sizeof(float));
        size_t total = al(M * c.top_k * 4) + al(16 * 4) + al(32 * sizeof(int)) + asc_b + ast_b + win_b + vb_b + tail_b;
        for (size_t n : fl) total += al(n * 4);
        check(hipMalloc(&arena, total), "mtp arena");
        arena_bytes = total;

        uint8_t* p = static_cast<uint8_t*>(arena);
        auto take = [&](size_t b) { uint8_t* r = p; p += al(b); return static_cast<void*>(r); };
        d_ridx = static_cast<int*>(take(M * c.top_k * 4));
        d_arg = static_cast<int*>(take(16 * 4));
        d_moe_ctr = static_cast<int*>(take(32 * sizeof(int)));
        d_ix_tail_saved = static_cast<float*>(take(tail_b));
        for (size_t i = 0; i < sizeof(fl) / sizeof(fl[0]); ++i) *fp[i] = static_cast<float*>(take(fl[i] * 4));
        bool ast_ok = false;
        if (mtp_kv_ram) {
            const int prev_fmt = strata::q4lite::attn_kv_format();
            const int mtp_fmt = (kv_cold_q4 && prev_fmt == strata::q4lite::kKvK8V4) ? strata::q4lite::kKvQ4 : prev_fmt;
            strata::q4lite::attn_set_kv_format(mtp_fmt);
            strata::q4lite::KvPoolSpec specs[4];
            const int n_pools = strata::q4lite::attn_kv_pool_specs(as, max_ctx, specs);
            size_t kv_tot = 0, offs[4] = {0, 0, 0, 0};
            for (int i = 0; i < n_pools; ++i) { offs[i] = kv_tot; kv_tot += al(static_cast<size_t>(specs[i].full)); }
            check(hipHostMalloc(&h_mtp_kv_pinned, kv_tot, hipHostMallocMapped), "mtp kv pinned");
            std::memset(h_mtp_kv_pinned, 0, kv_tot);
            void* d_kv = nullptr;
            check(hipHostGetDevicePointer(&d_kv, h_mtp_kv_pinned, 0), "mtp kv devptr");
            uint8_t* ptrs[4] = {nullptr, nullptr, nullptr, nullptr};
            for (int i = 0; i < n_pools; ++i) ptrs[i] = static_cast<uint8_t*>(d_kv) + offs[i];
            ast_ok = strata::q4lite::attn_state_assign_ext(as, max_ctx, take(ast_b), ptrs, n_pools, ast);
            strata::q4lite::attn_set_kv_format(prev_fmt);
        } else {
            ast_ok = strata::q4lite::attn_state_assign(as, max_ctx, take(ast_b), ast);
        }
        if (!strata::q4lite::attn_scratch_assign(as, kMaxN, max_ctx, take(asc_b), asc) ||
            !ast_ok ||
            !strata::q4lite::attn_win_dev_assign(as, take(win_b), win) ||
            !strata::q4lite::attn_verify_assign(as, take(vb_b), vb)) {
            err = "MTP attn assign failed";
            return false;
        }
        check(hipMemsetAsync(d_moe_ctr, 0, 32 * sizeof(int), stream), "mtp moe_ctr zero");
        strata::q4lite::attn_state_reset(as, ast, stream);
        if (!strata::q4lite::gpu::moe_init(0)) {
            err = "MTP moe_init failed";
            return false;
        }
        check(hipHostMalloc(&h_embed_pinned, static_cast<size_t>(kMaxN) * kD * sizeof(float)), "mtp h_embed");
        check(hipHostMalloc(&h_arg_pinned, sizeof(int)), "mtp h_arg");
        check(hipEventCreateWithFlags(&ev_emb_h2d, hipEventDisableTiming), "mtp ev_emb_h2d");

        const char* env_fr = std::getenv("STRATA_MTP_FRSPEC_48K");
        const char* env_fr_prof = std::getenv("STRATA_MTP_FRSPEC_PROFILE");
        const std::string fr_profile = env_fr_prof ? std::string(env_fr_prof) : std::string("default");
        use_frspec_48k = (env_fr && std::atoi(env_fr) != 0) ||
                         (fr_profile == "ja" || fr_profile == "48k-ja" || fr_profile == "balanced");
        const char* env_q4 = std::getenv("STRATA_MTP_LMHEAD_Q4");
        use_q4_lmhead = (env_q4 && std::atoi(env_q4) != 0);
        use_fused_moe = strata::core::resolve_fusion_flag("STRATA_MTP_MOE_FUSED", /*fallback_mega_fuse=*/true);
        const char* env_legacy_r = std::getenv("STRATA_MTP_LEGACY_R_COPY");
        legacy_r_copy = (env_legacy_r && std::atoi(env_legacy_r) != 0);

        if (use_frspec_48k) {
            const auto& head = target->lm_head();
            const auto& vocab = target->reader().vocab_tokens();
            // Stage 2 JA-focused MALL profiles:
            //   "default"  : 48K (49,152 rows = 49.5 MiB), 36K EN/Code + 100% Kana + ~6.7K Kanji
            //   "48k-ja"   : 48K (49,152 rows = 49.5 MiB), 20K EN/Code + 100% Kana + ~23.1K Kanji (3.4x)
            //   "ja"       : 56K (57,344 rows = 57.8 MiB < 64 MiB MALL), 20K EN/Code + 100% Kana + ~31.2K Kanji (4.6x)
            const int kFrRows = (fr_profile == "ja") ? 57344 : 49152;
            const int kBaseEnLimit = (fr_profile == "ja" || fr_profile == "48k-ja") ? 20480 : 36864;
            std::vector<int32_t> fr_ids;
            fr_ids.reserve(static_cast<size_t>(kFrRows));
            std::vector<uint8_t> picked(static_cast<size_t>(head.N), 0);
            auto add_id = [&](int32_t id) {
                if (id >= 0 && id < head.N && !picked[id] && static_cast<int>(fr_ids.size()) < kFrRows) {
                    picked[id] = 1;
                    fr_ids.push_back(id);
                }
            };
            // 1. Top BPE IDs (English, code, multi-space indents, punctuation, single bytes — BPE merge order = frequency)
            for (int32_t id = 0; id < std::min(kBaseEnLimit, head.N); ++id) add_id(id);
            // 2. Chat / thinking special tokens
            for (int32_t id = 248040; id < std::min(248080, head.N); ++id) add_id(id);
            // 3. Japanese Kana (UTF-8 0xE3, raw or byte-level BPE 0xC3 0xA3) prioritized first so particles/inflections get 100% coverage
            auto has_byte_range = [](const std::string& tok, uint8_t lo, uint8_t hi) {
                for (size_t i = 0; i < tok.size(); ++i) {
                    const uint8_t b0 = static_cast<uint8_t>(tok[i]);
                    if (b0 >= lo && b0 <= hi) return true;
                    if (b0 == 0xC3 && i + 1 < tok.size()) {
                        const uint8_t b1 = static_cast<uint8_t>(tok[i + 1]);
                        if (b1 >= (lo - 0x40u) && b1 <= (hi - 0x40u)) return true;
                    }
                }
                return false;
            };
            for (int32_t id = kBaseEnLimit; id < static_cast<int32_t>(vocab.size()) && static_cast<int>(fr_ids.size()) < kFrRows; ++id) {
                if (has_byte_range(vocab[id], 0xE3, 0xE3)) add_id(id);
            }
            // 4. Frequent CJK Kanji (UTF-8 0xE4..0xE9) in BPE frequency order
            for (int32_t id = kBaseEnLimit; id < static_cast<int32_t>(vocab.size()) && static_cast<int>(fr_ids.size()) < kFrRows; ++id) {
                if (has_byte_range(vocab[id], 0xE4, 0xE9)) add_id(id);
            }
            for (int32_t id = kBaseEnLimit; id < head.N && static_cast<int>(fr_ids.size()) < kFrRows; ++id) add_id(id);

            frspec_rows = static_cast<int>(fr_ids.size());
            const size_t ids_b = static_cast<size_t>(frspec_rows) * sizeof(int32_t);
            const size_t q4_b = static_cast<size_t>(frspec_rows) * (head.K / 2);
            const size_t s4_b = static_cast<size_t>(frspec_rows) * (head.K / 128) * sizeof(uint16_t);
            check(hipMalloc(&d_fr_ids, ids_b), "mtp d_fr_ids");
            h_fr_ids = std::move(fr_ids);
            check(hipMemcpyAsync(d_fr_ids, h_fr_ids.data(), ids_b, hipMemcpyHostToDevice, stream), "mtp fr_ids h2d");
            check(hipMalloc(&d_lm_q4, q4_b), "mtp d_fr_q4");
            check(hipMalloc(&d_lm_s4, s4_b), "mtp d_fr_s4");
            q4_lm_bytes = ids_b + q4_b + s4_b;
            strata::kernels::mix_quantize_i8_to_q4_indexed_f32(
                head.d_codes, head.d_scale_bf16, d_fr_ids, d_lm_q4, d_lm_s4, frspec_rows, head.K, stream);
        } else if (use_q4_lmhead) {
            const auto& head = target->lm_head();
            const size_t q4_b = static_cast<size_t>(head.N) * (head.K / 2);
            const size_t s4_b = static_cast<size_t>(head.N) * (head.K / 128) * sizeof(uint16_t);
            check(hipMalloc(&d_lm_q4, q4_b), "mtp d_lm_q4");
            check(hipMalloc(&d_lm_s4, s4_b), "mtp d_lm_s4");
            q4_lm_bytes = q4_b + s4_b;
            strata::kernels::mix_quantize_i8_to_q4_f32(
                head.d_codes, head.d_scale_bf16, d_lm_q4, d_lm_s4, head.N, head.K, stream);
        }
        check(hipStreamSynchronize(stream), "mtp init sync");

        load_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        loaded = true;
        return true;
    }

    void attach_lora(const uint16_t* d_A, const uint16_t* d_B, int rank, float eff_scale) {
        if (!d_A || !d_B || rank <= 0 || rank > 64 || !std::isfinite(eff_scale) || eff_scale == 0.0f) return;
        const char* env_ml = std::getenv("STRATA_MTP_LORA");
        if (env_ml && std::atoi(env_ml) == 0) return;
        if (d_lora_z) {
            (void)hipFree(d_lora_z);
            d_lora_z = nullptr;
        }
        if (d_lora_B_fr) {
            (void)hipFree(d_lora_B_fr);
            d_lora_B_fr = nullptr;
            if (q4_lm_bytes >= lora_b_fr_bytes) q4_lm_bytes -= lora_b_fr_bytes;
            lora_b_fr_bytes = 0;
        }
        d_lora_A = d_A;
        d_lora_B = d_B;
        lora_rank = rank;
        lora_eff_scale = eff_scale;
        check(hipMalloc(&d_lora_z, static_cast<size_t>(rank) * sizeof(float)), "mtp d_lora_z");
        if (use_frspec_48k && d_fr_ids && frspec_rows > 0) {
            const size_t b_fr_bytes = static_cast<size_t>(frspec_rows) * static_cast<size_t>(rank) * sizeof(uint16_t);
            check(hipMalloc(&d_lora_B_fr, b_fr_bytes), "mtp d_lora_B_fr");
            strata::kernels::mix_gather_f16_rows_f32(d_B, d_fr_ids, d_lora_B_fr, frspec_rows, rank, stream);
            lora_b_fr_bytes = b_fr_bytes;
            q4_lm_bytes += b_fr_bytes;
            check(hipStreamSynchronize(stream), "mtp lora gather sync");
        }
    }

    void hc_read(const HcBf16& hw, const float* R, int n) {
        strata::q4lite::gpu::hc_norm(R, hw.norm, n, kHc, kD, kEps, d_hn, stream);
        strata::kernels::mix_hc_down_inject_bf16_batch_f32(
            hw.down, hw.inject, d_hn, d_t, hw.inject ? d_raw : nullptr, n, kHcRank, kHc, kD, stream);
        strata::kernels::mix_hc_up_mix_bf16_batch_f32(
            hw.up, d_t, d_hn, d_x, n, kHc, kD, kHcRank, stream);
    }

    void enqueue_body(const float* d_R_ptr, int n, bool commit_kv, bool use_dev_pos, int pos0, bool want_next) {
        std::string err;
        // e2 = fc_emb @ RMSNorm(E; 1 + emb_n)
        strata::q4lite::gpu::hc_norm(d_E, emb_n, n, 1, kD, kEps, d_en, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(fc_emb, d_en, d_e2, n, kD, kD, stream);

        // h2 = fc_hid @ RMSNorm_flat(R; 1 + hid_n) per stream; Rm = h2 + e2
        strata::q4lite::gpu::hc_norm(d_R_ptr, hid_n, n, 1, kHD, kEps, d_HN, stream);
        for (int i = 0; i < n; ++i) {
            strata::kernels::mix_bf16_gemv_batch_f32(
                fc_hid,
                d_HN + static_cast<size_t>(i) * kHD,
                d_H2 + static_cast<size_t>(i) * kHD,
                kHc, kD, kD, stream);
        }
        strata::kernels::mix_add_bcast_f32(d_H2, d_e2, d_Rm, n, kHc, kD, stream);

        // Attention half
        hc_read(ahc, d_Rm, n);
        strata::kernels::mix_bf16_gemv_batch_f32(wq, d_x, d_pq, n, 2 * c.q_dim(), kD, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(wk, d_x, d_pk, n, c.kv_dim(), kD, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(wv, d_x, d_pv, n, c.kv_dim(), kD, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(w_ix, d_x, d_pix, n, as.ix_width(), kD, stream);

        if (use_dev_pos) {
            if (commit_kv) {
                check(hipMemcpyAsync(ast.ix_tail, d_ix_tail_saved, static_cast<size_t>(3) * as.ixd * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp restore ix_tail");
            }
            if (!strata::q4lite::attn_window_dev(as, aw, ast, asc, win, vb, n, d_pq, d_pk, d_pv, d_pix, d_po, stream, err)) {
                std::fprintf(stderr, "MTP attn_window_dev error: %s\n", err.c_str());
                std::exit(1);
            }
            if (commit_kv) {
                check(hipMemcpyAsync(d_ix_tail_saved, ast.ix_tail, static_cast<size_t>(3) * as.ixd * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp save ix_tail");
            }
        } else {
            if (has_saved_tail) {
                check(hipMemcpyAsync(ast.ix_tail, d_ix_tail_saved, static_cast<size_t>(3) * as.ixd * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp restore ix_tail");
            }
            if (!strata::q4lite::attn_run(as, aw, ast, asc, d_pq, d_pk, d_pv, d_pix, n, pos0, d_po, stream, err)) {
                std::fprintf(stderr, "MTP attn_run error: %s\n", err.c_str());
                std::exit(1);
            }
            check(hipMemcpyAsync(d_ix_tail_saved, ast.ix_tail, static_cast<size_t>(3) * as.ixd * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp save ix_tail");
            has_saved_tail = true;
        }
        strata::kernels::mix_bf16_gemv_batch_f32(wo, d_po, d_y, n, kD, c.q_dim(), stream);
        strata::q4lite::gpu::hc_inject(d_Rm, d_y, d_raw, n, kHc, kD, stream);

        // MoE half
        hc_read(mhc, d_Rm, n);
        strata::kernels::mix_bf16_gemv_batch_f32(router, d_x, d_rlog, n, kNExp, kD, stream);
        strata::q4lite::gpu::route_topk(d_rlog, n, kNExp, kTopK, true, d_ridx, d_rw, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(sh_g, d_x, d_shg, n, kIShared, kD, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(sh_u, d_x, d_shu, n, kIShared, kD, stream);
        strata::kernels::mix_swiglu_mul_f32(d_shg, d_shu, d_sha, n * kIShared, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(sh_d, d_sha, d_shy, n, kD, kIShared, stream);
        strata::kernels::mix_bf16_gemv_batch_f32(sh_gate, d_x, d_sg, n, 1, kD, stream);

        strata::q4lite::gpu::fwht128(d_x, d_xr, n, kD, stream);
        const uint8_t* moe_base = sec4_dev_base ? sec4_dev_base : sec4;
        if (use_fused_moe && n == 1 && d_moe_ctr &&
            strata::q4lite::gpu::moe_experts_fused_ok(kTopK, kD, kIMoe)) {
            strata::q4lite::gpu::moe_experts_fused(
                moe_base, d_experts, 0, d_ridx, kTopK, kD, kIMoe, d_xr, 0.0f, false, d_gu, d_ye, d_moe_ctr, slab_tab, stream);
        } else {
            strata::q4lite::gpu::moe_gu(moe_base, d_experts, 0, d_ridx, n, kTopK, kNExp, kD, kIMoe, d_xr, false, d_gu, stream, slab_tab);
            strata::q4lite::gpu::moe_act(moe_base, d_experts, 0, d_ridx, d_gu, n, kTopK, kIMoe, 0.0f, false, d_act, false, stream, slab_tab);
            strata::q4lite::gpu::moe_dn(moe_base, d_experts, 0, d_ridx, n, kTopK, kNExp, kD, kIMoe, d_act, false, d_ye, stream, slab_tab);
        }
        strata::q4lite::gpu::moe_merge_inject(d_ye, d_rw, d_shy, d_sg, d_raw, n, kTopK, kD, kHc, d_Rm, stream);

        if (want_next) {
            // Save last row into d_Rsel for next draft step (only read by last_stream() after want_next == true)
            check(hipMemcpyAsync(d_Rsel, d_Rm + static_cast<size_t>(n - 1) * kHD, kHD * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp Rsel");
            hc_read(fhc, d_Rsel, 1);
            const auto& head = target->lm_head();
            if (use_frspec_48k && d_lm_q4 && d_fr_ids) {
                strata::kernels::mix_q4_bf16g_gemv_f32(d_lm_q4, d_lm_s4, d_x, d_lg, frspec_rows, head.K, stream);
                if (d_lora_A && d_lora_B_fr && lora_rank > 0) {
                    strata::kernels::mix_lm_head_lora_add_f16_f32(
                        d_lora_A, d_lora_B_fr, d_x, d_lora_z, d_lg, 1, frspec_rows, lora_rank, head.K, lora_eff_scale, stream);
                }
                strata::q4lite::gpu::argmax_rows_q4(d_lg, 1, frspec_rows, d_arg, 16, stream);
                strata::kernels::mix_remap_token_id_f32(d_arg, d_fr_ids, stream);
            } else if (use_q4_lmhead && d_lm_q4) {
                strata::kernels::mix_q4_bf16g_gemv_f32(d_lm_q4, d_lm_s4, d_x, d_lg, head.N, head.K, stream);
                if (d_lora_A && d_lora_B && lora_rank > 0) {
                    strata::kernels::mix_lm_head_lora_add_f16_f32(
                        d_lora_A, d_lora_B, d_x, d_lora_z, d_lg, 1, head.N, lora_rank, head.K, lora_eff_scale, stream);
                }
                strata::q4lite::gpu::argmax_rows_q4(d_lg, 1, kV, d_arg, 16, stream);
            } else {
                strata::kernels::mix_i8_bf16g_gemv_f32(head.d_codes, head.d_scale_bf16, d_x, d_lg, head.N, head.K, stream);
                if (d_lora_A && d_lora_B && lora_rank > 0) {
                    strata::kernels::mix_lm_head_lora_add_f16_f32(
                        d_lora_A, d_lora_B, d_x, d_lora_z, d_lg, 1, head.N, lora_rank, head.K, lora_eff_scale, stream);
                }
                strata::q4lite::gpu::argmax_rows_q4(d_lg, 1, kV, d_arg, 16, stream);
            }
        }
    }

    // Run n rows (1 <= n <= kMaxN) of (R_i, tok_i) at positions pos0..pos0+n-1.
    // commit_kv = true  : advances MTP KV + indexer state (prefill / refresh of kept rows).
    // commit_kv = false : speculative chain step (writes KV at pos0 without advancing indexer tail).
    // If want_next: runs final mixer + target lm_head on the last row and returns its greedy token.
    void enqueue_step_common(const float* d_R, const int32_t* host_toks, int n, int pos0,
                             bool commit_kv, bool want_next, bool& out_nohead_force_sync) {
        if (emb_h2d_inflight) {
            check(hipEventSynchronize(ev_emb_h2d), "mtp wait prev emb h2d");
            emb_h2d_inflight = false;
        }
        for (int i = 0; i < n; ++i) {
            target->embed_row_f32(host_toks[i], h_embed_pinned + static_cast<size_t>(i) * kD);
        }
        check(hipMemcpyAsync(d_E, h_embed_pinned, static_cast<size_t>(n) * kD * sizeof(float), hipMemcpyHostToDevice, stream), "mtp emb h2d");
        // Wave 15a: For want_next==false (AutoSAM/SuffixV3 KV commit & eager prefill),
        // guard h_embed_pinned with an event instead of stalling stream before verify_step.
        static const bool nohead_force_sync = []() {
            const char* v = std::getenv("STRATA_MTP_NOHEAD_SYNC");
            return v && std::atoi(v) != 0;
        }();
        out_nohead_force_sync = nohead_force_sync;
        if (!want_next && !nohead_force_sync && ev_emb_h2d) {
            check(hipEventRecord(ev_emb_h2d, stream), "mtp record emb h2d");
            emb_h2d_inflight = true;
        }

        if (use_graph && want_next && has_saved_tail && !commit_kv && n == 1 && d_R == d_Rsel) {
            strata::q4lite::attn_win_set_pos(as, win, pos0, 1, stream);
            if (!chain_warmed) {
                enqueue_body(d_Rsel, 1, false, true, pos0, true);
                chain_warmed = true;
            } else {
                if (!chain_graph) {
                    check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp cgraph begin");
                    enqueue_body(d_Rsel, 1, false, true, pos0, true);
                    hipGraph_t g = nullptr;
                    check(hipStreamEndCapture(stream, &g), "mtp cgraph end");
                    check(hipGraphInstantiate(&chain_graph, g, nullptr, nullptr, 0), "mtp cgraph inst");
                    (void)hipGraphDestroy(g);
                }
                check(hipGraphLaunch(chain_graph, stream), "mtp cgraph launch");
            }
        } else if (use_graph && want_next && has_saved_tail && commit_kv && n >= 1 && n <= kMaxN) {
            strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
            if (legacy_r_copy) {
                check(hipMemcpyAsync(d_R_in, d_R, static_cast<size_t>(n) * kHD * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp R_in");
                if (!ref_warmed[n]) {
                    enqueue_body(d_R_in, n, true, true, pos0, true);
                    ref_warmed[n] = true;
                } else {
                    if (!ref_graph[n]) {
                        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp rgraph begin");
                        enqueue_body(d_R_in, n, true, true, pos0, true);
                        hipGraph_t g = nullptr;
                        check(hipStreamEndCapture(stream, &g), "mtp rgraph end");
                        check(hipGraphInstantiate(&ref_graph[n], g, nullptr, nullptr, 0), "mtp rgraph inst");
                        (void)hipGraphDestroy(g);
                    }
                    check(hipGraphLaunch(ref_graph[n], stream), "mtp rgraph launch");
                }
            } else if (!ref_warmed[n]) {
                enqueue_body(d_R, n, true, true, pos0, true);
                ref_warmed[n] = true;
            } else if (!ref_graph[n]) {
                check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp rgraph begin");
                enqueue_body(d_R, n, true, true, pos0, true);
                hipGraph_t g = nullptr;
                check(hipStreamEndCapture(stream, &g), "mtp rgraph end");
                check(hipGraphInstantiate(&ref_graph[n], g, nullptr, nullptr, 0), "mtp rgraph inst");
                (void)hipGraphDestroy(g);
                ref_R_ptr[n] = d_R;
                check(hipGraphLaunch(ref_graph[n], stream), "mtp rgraph launch");
            } else if (d_R == ref_R_ptr[n]) {
                check(hipGraphLaunch(ref_graph[n], stream), "mtp rgraph launch");
            } else {
                enqueue_body(d_R, n, true, true, pos0, true);
            }
        } else if (use_graph && !want_next && has_saved_tail && commit_kv && n >= 1 && n <= kMaxN) {
            strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
            if (legacy_r_copy) {
                check(hipMemcpyAsync(d_R_in, d_R, static_cast<size_t>(n) * kHD * sizeof(float), hipMemcpyDeviceToDevice, stream), "mtp R_in");
                if (!ref_nohead_warmed[n]) {
                    enqueue_body(d_R_in, n, true, true, pos0, false);
                    ref_nohead_warmed[n] = true;
                } else {
                    if (!ref_nohead_graph[n]) {
                        check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp rnhgraph begin");
                        enqueue_body(d_R_in, n, true, true, pos0, false);
                        hipGraph_t g = nullptr;
                        check(hipStreamEndCapture(stream, &g), "mtp rnhgraph end");
                        check(hipGraphInstantiate(&ref_nohead_graph[n], g, nullptr, nullptr, 0), "mtp rnhgraph inst");
                        (void)hipGraphDestroy(g);
                    }
                    check(hipGraphLaunch(ref_nohead_graph[n], stream), "mtp rnhgraph launch");
                }
            } else if (!ref_nohead_warmed[n]) {
                enqueue_body(d_R, n, true, true, pos0, false);
                ref_nohead_warmed[n] = true;
            } else if (!ref_nohead_graph[n]) {
                check(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal), "mtp rnhgraph begin");
                enqueue_body(d_R, n, true, true, pos0, false);
                hipGraph_t g = nullptr;
                check(hipStreamEndCapture(stream, &g), "mtp rnhgraph end");
                check(hipGraphInstantiate(&ref_nohead_graph[n], g, nullptr, nullptr, 0), "mtp rnhgraph inst");
                (void)hipGraphDestroy(g);
                ref_nohead_R_ptr[n] = d_R;
                check(hipGraphLaunch(ref_nohead_graph[n], stream), "mtp rnhgraph launch");
            } else if (d_R == ref_nohead_R_ptr[n]) {
                check(hipGraphLaunch(ref_nohead_graph[n], stream), "mtp rnhgraph launch");
            } else {
                enqueue_body(d_R, n, true, true, pos0, false);
            }
        } else {
            if (!commit_kv) {
                strata::q4lite::attn_win_set_pos(as, win, pos0, n, stream);
                enqueue_body(d_R, n, false, true, pos0, want_next);
            } else {
                enqueue_body(d_R, n, true, false, pos0, want_next);
            }
        }

    }

    int step(const float* d_R, const int32_t* host_toks, int n, int pos0, bool commit_kv, bool want_next) {
        if (!loaded || !target || !d_R || !host_toks || n <= 0 || n > kMaxN) return -1;
        bool nohead_force_sync = false;
        enqueue_step_common(d_R, host_toks, n, pos0, commit_kv, want_next, nohead_force_sync);
        if (!want_next) {
            if (nohead_force_sync || !ev_emb_h2d) {
                check(hipStreamSynchronize(stream), "mtp step sync");
            }
            return -1;
        }
        check(hipMemcpyAsync(h_arg_pinned, d_arg, sizeof(int), hipMemcpyDeviceToHost, stream), "mtp arg d2h");
        check(hipStreamSynchronize(stream), "mtp step sync");
        return *h_arg_pinned;
    }

    // Wave 19: Fused draft step + single logits D2H + single stream sync (eliminates argmax D2H + double sync).
    void step_logits(const float* d_R, const int32_t* host_toks, int n, int pos0, bool commit_kv, float* h_logits_out) {
        if (!loaded || !target || !d_R || !host_toks || !h_logits_out || n <= 0 || n > kMaxN) return;
        bool nohead_force_sync = false;
        enqueue_step_common(d_R, host_toks, n, pos0, commit_kv, /*want_next=*/true, nohead_force_sync);
        const int rows = logits_vocab_size();
        check(hipMemcpyAsync(h_logits_out, d_lg, static_cast<size_t>(rows) * sizeof(float), hipMemcpyDeviceToHost, stream),
              "mtp step_logits d2h");
        check(hipStreamSynchronize(stream), "mtp step_logits sync");
    }

    const float* last_stream() const { return d_Rsel; }

    // Wave 18 (Muse #8 SPEC_PROB): expose draft logits and FR-Spec ID map for probabilistic sampling.
    int logits_vocab_size() const noexcept { return (use_frspec_48k && d_lm_q4 && d_fr_ids) ? frspec_rows : kV; }
    const int32_t* frspec_ids_host() const noexcept {
        return (use_frspec_48k && !h_fr_ids.empty()) ? h_fr_ids.data() : nullptr;
    }
    void copy_logits_sync(float* h_out) const {
        if (!h_out || !d_lg) return;
        const int rows = logits_vocab_size();
        check(hipMemcpyAsync(h_out, d_lg, static_cast<size_t>(rows) * sizeof(float), hipMemcpyDeviceToHost, stream),
              "mtp logits d2h");
        check(hipStreamSynchronize(stream), "mtp logits sync");
    }

    double total_mib() const { return (w_bytes + expert_bytes + arena_bytes + q4_lm_bytes) / 1048576.0; }
    double expert_ram_mib() const { return expert_ram_bytes / 1048576.0; }

    ~MixMtpDrafter() {
        if (emb_h2d_inflight && stream) {
            (void)hipStreamSynchronize(stream);
            emb_h2d_inflight = false;
        }
        if (ev_emb_h2d) (void)hipEventDestroy(ev_emb_h2d);
        if (chain_graph) (void)hipGraphExecDestroy(chain_graph);
        for (int i = 0; i <= kMaxN; ++i) {
            if (ref_graph[i]) (void)hipGraphExecDestroy(ref_graph[i]);
            if (ref_nohead_graph[i]) (void)hipGraphExecDestroy(ref_nohead_graph[i]);
        }
        auto freep = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        freep(d_lora_B_fr); freep(d_lora_z);
        freep(d_fr_ids); freep(d_lm_q4); freep(d_lm_s4);
        freep(w_f32_arena); freep(w_bf16_arena);
        freep(sec4); freep(d_experts); freep(slab_tab);
        freep(arena);
        if (h_embed_pinned) (void)hipHostFree(h_embed_pinned);
        if (h_arg_pinned) (void)hipHostFree(h_arg_pinned);
        if (h_mtp_kv_pinned) (void)hipHostFree(h_mtp_kv_pinned);
        if (h_sec4_ram_pinned) (void)hipHostFree(h_sec4_ram_pinned);
    }
};

}  // namespace strata::mix
