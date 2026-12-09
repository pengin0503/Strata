// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/include/strata/core/mix1_gpu_model.hpp
// Full 40-layer elastic VRAM loader for MIX1 v1 (Qwen4-35B-A3B-mix-s.mix).
// - Keeps embed_tokens in mmap host memory (0.48 GiB).
// - Places all non-expert weights (dense u5, norms/routers, i8 lm_head = 2.07 GiB) in VRAM.
// - Ranks all 10,240 MoE experts using MIX1's built-in profile and places as many as fit
//   within STRATA_HIP_SAFE_CAP_MIB (up to 100% = 9.87 GiB) in VRAM; any coldest tail experts
//   overflowing a constrained VRAM budget live in zero-copy pinned host RAM (0-SSD).
#pragma once

#include "strata/artifact/mix1_reader.hpp"
#include "strata/kernels/mix_mad1_gfx1101.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::core {

struct Mix1Mad1Matrix {
    const uint8_t* d_codes = nullptr;
    const void* d_scale = nullptr;
    int N = 0;
    int K = 0;
    int bits = 0;
    bool group_bf16 = false;
};

struct Mix1I8Matrix {
    const int8_t* d_codes = nullptr;
    const uint16_t* d_scale_bf16 = nullptr;
    int N = 0;
    int K = 0;
};

struct Mix1LayerWeights {
    bool is_qsa = false;
    std::vector<Mix1Mad1Matrix> dense_mad1;
    strata::kernels::Mix1ExpertDesc* d_gate_up_table = nullptr;
    strata::kernels::Mix1ExpertDesc* d_down_table = nullptr;
};

class Mix1GpuModel {
public:
    static constexpr int kNumLayers = 40;
    static constexpr int kNumExperts = 256;

    Mix1GpuModel() = default;
    ~Mix1GpuModel() { release(); }

    Mix1GpuModel(const Mix1GpuModel&) = delete;
    Mix1GpuModel& operator=(const Mix1GpuModel&) = delete;

    void load(const std::string& mix_path, uint64_t safe_cap_mib = 0, uint64_t kv_reserve_mib = 768) {
        release();
        const auto t0 = std::chrono::steady_clock::now();

        if (safe_cap_mib == 0) {
            const char* env_cap = std::getenv("STRATA_HIP_SAFE_CAP_MIB");
            if (env_cap && env_cap[0] != '\0') {
                safe_cap_mib = static_cast<uint64_t>(std::strtoull(env_cap, nullptr, 10));
            } else {
#ifdef _WIN32
                safe_cap_mib = 14848;  // Win11 WDDM cap
#else
                safe_cap_mib = 15360;  // Ubuntu Linux display cap (15872 headless)
#endif
            }
        }

        reader_.open(mix_path);

        constexpr uint64_t kAlign = 256u;
        auto align_up = [](uint64_t v) { return (v + kAlign - 1u) & ~(kAlign - 1u); };

        // Compute non-expert VRAM requirement + per-(layer, expert) byte size
        uint64_t non_expert_bytes = 0;
        std::vector<uint64_t> exp_bytes(kNumLayers * kNumExperts, 0);
        for (const auto& e : reader_.entries()) {
            if (e.name == "model.language_model.embed_tokens.weight") continue;
            const auto& enc = reader_.encodings()[e.enc_index];
            uint64_t eb = 0;
            for (int p = 0; p < enc.n_planes; ++p) {
                if (enc.planes[p].role == "trellis.madg") continue;
                eb = align_up(eb) + align_up(e.planes[p].nbytes);
            }
            if (e.layer >= 0 && e.layer < kNumLayers && e.expert >= 0 && e.expert < kNumExperts) {
                exp_bytes[e.layer * kNumExperts + e.expert] += eb;
            } else {
                non_expert_bytes += eb;
            }
        }
        const uint64_t desc_bytes =
            align_up(static_cast<uint64_t>(kNumLayers) * 2u * kNumExperts * sizeof(strata::kernels::Mix1ExpertDesc));
        non_expert_bytes = align_up(non_expert_bytes) + desc_bytes;

        // Query live VRAM and determine how many profile-ranked experts fit in VRAM
        size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            throw std::runtime_error("Mix1GpuModel: hipMemGetInfo failed");
        }
        const uint64_t used_b = static_cast<uint64_t>(total_b - free_b);
        const uint64_t cap_b = safe_cap_mib << 20;
        const uint64_t reserve_b = kv_reserve_mib << 20;
        const uint64_t avail_for_model = (cap_b > used_b + reserve_b) ? (cap_b - used_b - reserve_b) : 0;
        if (avail_for_model < non_expert_bytes) {
            throw std::runtime_error(
                "Mix1GpuModel: insufficient VRAM for non-expert weights (" +
                std::to_string(non_expert_bytes >> 20) + " MiB needed, " +
                std::to_string(avail_for_model >> 20) + " MiB available under cap " +
                std::to_string(safe_cap_mib) + " MiB)");
        }

        // Rank (layer, expert) pairs by MIX1 built-in profile (fallback to index order if empty)
        std::vector<int> order;
        order.reserve(kNumLayers * kNumExperts);
        std::vector<uint8_t> seen(kNumLayers * kNumExperts, 0);
        for (const auto& pe : reader_.profile()) {
            if (pe.layer >= 0 && pe.layer < kNumLayers && pe.expert >= 0 && pe.expert < kNumExperts) {
                const int idx = pe.layer * kNumExperts + pe.expert;
                if (!seen[idx]) {
                    seen[idx] = 1;
                    order.push_back(idx);
                }
            }
        }
        for (int idx = 0; idx < kNumLayers * kNumExperts; ++idx) {
            if (!seen[idx]) order.push_back(idx);
        }

        std::vector<uint8_t> in_vram(kNumLayers * kNumExperts, 0);
        uint64_t vram_bytes = non_expert_bytes;
        uint64_t host_bytes = 0;
        vram_experts_ = 0;
        host_experts_ = 0;
        for (int idx : order) {
            const uint64_t eb = exp_bytes[idx];
            if (vram_bytes + eb <= avail_for_model) {
                in_vram[idx] = 1;
                vram_bytes += eb;
                ++vram_experts_;
            } else {
                host_bytes += eb;
                ++host_experts_;
            }
        }

        if (hipMalloc(&d_arena_, vram_bytes) != hipSuccess) {
            throw std::runtime_error("Mix1GpuModel: hipMalloc failed for " + std::to_string(vram_bytes >> 20) + " MiB");
        }
        arena_bytes_ = vram_bytes;

        if (host_bytes > 0) {
            if (hipHostMalloc(reinterpret_cast<void**>(&h_host_arena_), host_bytes, hipHostMallocMapped) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipHostMalloc failed for " + std::to_string(host_bytes >> 20) + " MiB");
            }
            if (hipHostGetDevicePointer(reinterpret_cast<void**>(&d_host_arena_), h_host_arena_, 0) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipHostGetDevicePointer failed");
            }
            host_arena_bytes_ = host_bytes;
        }

        layers_.assign(kNumLayers, Mix1LayerWeights{});
        for (int l = 0; l < kNumLayers; ++l) layers_[l].is_qsa = ((l % 4) == 3);

        std::vector<std::vector<strata::kernels::Mix1ExpertDesc>> h_gu_tabs(
            kNumLayers, std::vector<strata::kernels::Mix1ExpertDesc>(kNumExperts, {nullptr, nullptr, 0, 0}));
        std::vector<std::vector<strata::kernels::Mix1ExpertDesc>> h_dn_tabs(
            kNumLayers, std::vector<strata::kernels::Mix1ExpertDesc>(kNumExperts, {nullptr, nullptr, 0, 0}));

        uint64_t vram_cur = 0;
        uint64_t host_cur = 0;
        auto upload_vram = [&](const strata::artifact::Mix1Entry& e, const char* role) -> const uint8_t* {
            uint64_t nb = 0;
            const uint8_t* src = reader_.plane_ptr(e, role, &nb);
            if (!src || nb == 0) return nullptr;
            vram_cur = align_up(vram_cur);
            uint8_t* dst = d_arena_ + vram_cur;
            if (hipMemcpy(dst, src, nb, hipMemcpyHostToDevice) != hipSuccess) {
                throw std::runtime_error("Mix1GpuModel: hipMemcpy failed for " + e.name);
            }
            vram_cur += nb;
            return dst;
        };
        auto upload_host = [&](const strata::artifact::Mix1Entry& e, const char* role) -> const uint8_t* {
            uint64_t nb = 0;
            const uint8_t* src = reader_.plane_ptr(e, role, &nb);
            if (!src || nb == 0) return nullptr;
            host_cur = align_up(host_cur);
            std::memcpy(h_host_arena_ + host_cur, src, nb);
            const uint8_t* dev_ptr = d_host_arena_ + host_cur;
            host_cur += nb;
            return dev_ptr;
        };

        for (const auto& e : reader_.entries()) {
            if (e.name == "model.language_model.embed_tokens.weight") continue;
            const auto& enc = reader_.encodings()[e.enc_index];
            if (e.name == "lm_head.weight") {
                lm_head_.d_codes = reinterpret_cast<const int8_t*>(upload_vram(e, "codes"));
                lm_head_.d_scale_bf16 = reinterpret_cast<const uint16_t*>(upload_vram(e, "scale"));
                lm_head_.N = static_cast<int>(e.rows());
                lm_head_.K = static_cast<int>(e.cols());
            } else if (e.layer >= 0 && e.layer < kNumLayers && e.expert >= 0 && e.expert < kNumExperts) {
                const bool to_vram = in_vram[e.layer * kNumExperts + e.expert] != 0;
                strata::kernels::Mix1ExpertDesc desc{};
                desc.codes = to_vram ? upload_vram(e, "codes") : upload_host(e, "codes");
                desc.scale = reinterpret_cast<const float*>(to_vram ? upload_vram(e, "scale") : upload_host(e, "scale"));
                desc.bits = enc.planes[0].code_bits();
                if (e.slot == 0) h_gu_tabs[e.layer][e.expert] = desc;
                else if (e.slot == 1) h_dn_tabs[e.layer][e.expert] = desc;
            } else if (e.layer >= 0 && e.layer < kNumLayers && enc.scheme == "mix.mad1") {
                Mix1Mad1Matrix m{};
                m.d_codes = upload_vram(e, "codes");
                m.d_scale = upload_vram(e, "scale");
                m.N = static_cast<int>(e.rows());
                m.K = static_cast<int>(e.cols());
                m.bits = enc.planes[0].code_bits();
                const int si = enc.find_plane("scale");
                m.group_bf16 = (si >= 0) && enc.planes[si].is_bf16();
                layers_[e.layer].dense_mad1.push_back(m);
            } else {
                (void)upload_vram(e, "codes");
            }
        }

        vram_cur = align_up(vram_cur);
        for (int l = 0; l < kNumLayers; ++l) {
            const size_t tb = kNumExperts * sizeof(strata::kernels::Mix1ExpertDesc);
            auto* d_gu = reinterpret_cast<strata::kernels::Mix1ExpertDesc*>(d_arena_ + vram_cur);
            (void)hipMemcpy(d_gu, h_gu_tabs[l].data(), tb, hipMemcpyHostToDevice);
            layers_[l].d_gate_up_table = d_gu;
            vram_cur += tb;

            auto* d_dn = reinterpret_cast<strata::kernels::Mix1ExpertDesc*>(d_arena_ + vram_cur);
            (void)hipMemcpy(d_dn, h_dn_tabs[l].data(), tb, hipMemcpyHostToDevice);
            layers_[l].d_down_table = d_dn;
            vram_cur += tb;
        }
        (void)hipDeviceSynchronize();

        const auto t1 = std::chrono::steady_clock::now();
        load_sec_ = std::chrono::duration<double>(t1 - t0).count();
    }

    void release() {
        if (d_arena_) { (void)hipFree(d_arena_); d_arena_ = nullptr; }
        if (h_host_arena_) { (void)hipHostFree(h_host_arena_); h_host_arena_ = nullptr; d_host_arena_ = nullptr; }
        arena_bytes_ = 0;
        host_arena_bytes_ = 0;
        vram_experts_ = 0;
        host_experts_ = 0;
        layers_.clear();
        reader_.close();
    }

    uint64_t arena_bytes() const { return arena_bytes_; }
    uint64_t host_arena_bytes() const { return host_arena_bytes_; }
    int vram_experts() const { return vram_experts_; }
    int host_experts() const { return host_experts_; }
    double load_sec() const { return load_sec_; }
    const Mix1I8Matrix& lm_head() const { return lm_head_; }
    const std::vector<Mix1LayerWeights>& layers() const { return layers_; }
    const strata::artifact::Mix1Reader& reader() const { return reader_; }

private:
    strata::artifact::Mix1Reader reader_;
    uint8_t* d_arena_ = nullptr;
    uint8_t* h_host_arena_ = nullptr;
    uint8_t* d_host_arena_ = nullptr;
    uint64_t arena_bytes_ = 0;
    uint64_t host_arena_bytes_ = 0;
    int vram_experts_ = 0;
    int host_experts_ = 0;
    double load_sec_ = 0.0;
    Mix1I8Matrix lm_head_{};
    std::vector<Mix1LayerWeights> layers_;
};

}  // namespace strata::core
