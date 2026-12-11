#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/kernels/lm_head_lora.hpp"

namespace strata::mix {

struct GgufLoraSpec {
    std::string path;
    float scale = 1.0f;
};

// Parse STRATA_MIX_LORAS env string: semicolon-separated "path" or "path@scale".
inline std::vector<GgufLoraSpec> parse_lora_env_specs(const char* env_val) {
    std::vector<GgufLoraSpec> specs;
    if (!env_val || !*env_val) return specs;
    std::string s(env_val);
    size_t start = 0;
    while (start <= s.size()) {
        size_t sep = s.find(';', start);
        std::string item = (sep == std::string::npos) ? s.substr(start) : s.substr(start, sep - start);
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
        if (!item.empty()) {
            GgufLoraSpec spec;
            size_t at = item.rfind('@');
            if (at != std::string::npos && at > 0 && at + 1 < item.size()) {
                char* endp = nullptr;
                float parsed = std::strtof(item.c_str() + at + 1, &endp);
                if (endp && *endp == '\0' && std::isfinite(parsed)) {
                    spec.path = item.substr(0, at);
                    spec.scale = parsed;
                } else {
                    spec.path = item;
                    spec.scale = 1.0f;
                }
            } else {
                spec.path = item;
                spec.scale = 1.0f;
            }
            if (!spec.path.empty()) specs.push_back(std::move(spec));
        }
        if (sep == std::string::npos) break;
        start = sep + 1;
    }
    return specs;
}

inline uint16_t f16_bits_from_bf16_bits(uint16_t bf16) {
    uint32_t bits = static_cast<uint32_t>(bf16) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return strata::kernels::lm_head_lora::f16_bits_from_f32(f);
}

struct GgufLoraPairHost {
    int rank = 0;
    int k_in = 0;
    int n_out = 0;
    int n_exp = 0;          // 0 for dense 2D, >0 for 3D MoE experts
    float eff_scale = 1.0f; // effective multiplier applied to B(A x)
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_f16;

    bool valid() const {
        return rank > 0 && k_in > 0 && n_out > 0 && !a_f16.empty() && !b_f16.empty();
    }
};

struct GgufLoraLayerHost {
    GgufLoraPairHost attn_q;     // blk.L.attn_q.weight       (QSA: 2048 -> 8192)
    GgufLoraPairHost attn_k;     // blk.L.attn_k.weight       (QSA: 2048 -> 512)
    GgufLoraPairHost attn_v;     // blk.L.attn_v.weight       (QSA: 2048 -> 512)
    GgufLoraPairHost gdn_qkv;    // blk.L.attn_qkv.weight     (GDN: 2048 -> 8192, or split from attn_qkv_gate)
    GgufLoraPairHost gdn_z;      // blk.L.attn_gate.weight    (GDN: 2048 -> 4096, or split from attn_qkv_gate)
    GgufLoraPairHost attn_out;   // blk.L.attn_output / ssm_out (4096 -> 2048)
    GgufLoraPairHost sh_gate;    // blk.L.ffn_gate_shexp.weight (2048 -> 512)
    GgufLoraPairHost sh_up;      // blk.L.ffn_up_shexp.weight   (2048 -> 512)
    GgufLoraPairHost sh_down;    // blk.L.ffn_down_shexp.weight (512 -> 2048)
    GgufLoraPairHost moe_down;   // blk.L.ffn_down_exps.weight  (512 -> 2048, n_exp=256)
};

struct GgufLoraHost {
    static constexpr int kQwen4GdnQkvRows = 8192;
    static constexpr int kQwen4GdnZRows = 4096;
    static constexpr int kQwen4GdnQkvGateRows = kQwen4GdnQkvRows + kQwen4GdnZRows;  // 12288

    float alpha_default = 0.0f;  // 0 means pre-baked into lora_b (eff_scale = user_scale)
    float user_scale = 1.0f;
    GgufLoraPairHost lm_head;    // output.weight
    std::vector<GgufLoraLayerHost> layers;  // sized to max_layers (40)
    int loaded_pair_count = 0;
    int split_fused_count = 0;
    std::vector<std::string> skipped_tensors;

    static bool is_gguf_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4] = {};
        f.read(magic, 4);
        return f.gcount() == 4 && std::memcmp(magic, "GGUF", 4) == 0;
    }

    static float compute_effective_scale(float alpha, int rank, float u_scale) {
        if (rank <= 0) return 0.0f;
        return (alpha > 0.0f) ? (u_scale * alpha / static_cast<float>(rank)) : u_scale;
    }

    bool load_from_file(const std::string& path, int max_layers, std::string& err, float scale = 1.0f) {
        alpha_default = 0.0f;
        user_scale = scale;
        lm_head = GgufLoraPairHost{};
        layers.clear();
        loaded_pair_count = 0;
        split_fused_count = 0;
        skipped_tensors.clear();

        if (!std::isfinite(scale)) {
            err = "LoRA scale must be finite for " + path;
            return false;
        }

        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open GGUF LoRA: " + path; return false; }

        auto read_u32 = [&]() -> uint32_t { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        auto read_f32 = [&]() -> float    { float v = 0.f;  f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_f64 = [&]() -> double   { double v = 0.0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        auto read_str = [&]() -> std::string {
            uint64_t n = read_u64();
            std::string s(static_cast<size_t>(n), '\0');
            if (n > 0) f.read(s.data(), static_cast<std::streamsize>(n));
            return s;
        };
        auto skip_val = [&](uint32_t t, auto& self) -> void {
            if (t == 0 || t == 1 || t == 7) f.seekg(1, std::ios::cur);
            else if (t == 2 || t == 3) f.seekg(2, std::ios::cur);
            else if (t == 4 || t == 5 || t == 6) f.seekg(4, std::ios::cur);
            else if (t == 8) { (void)read_str(); }
            else if (t == 10 || t == 11 || t == 12) f.seekg(8, std::ios::cur);
            else if (t == 9) {
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                for (uint64_t i = 0; i < cnt; ++i) self(et, self);
            }
        };

        char magic[4] = {};
        f.read(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file: " + path; return false; }
        uint32_t ver = read_u32();
        if (ver < 2 || ver > 3) { err = "unsupported GGUF version " + std::to_string(ver); return false; }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            if (k == "general.alignment" && vt == 4) { alignment = read_u32(); }
            else if (k == "adapter.lora.alpha" && vt == 6) { alpha_default = read_f32(); }
            else if (k == "adapter.lora.alpha" && vt == 12) { alpha_default = static_cast<float>(read_f64()); }
            else { skip_val(vt, skip_val); }
        }
        if (!std::isfinite(alpha_default)) {
            err = "non-finite adapter.lora.alpha in " + path;
            return false;
        }

        struct TInfo {
            std::string name;
            uint32_t ndim;
            uint64_t dims[4];
            uint32_t ttype;
            uint64_t offset;
        };
        std::vector<TInfo> infos(static_cast<size_t>(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            auto& ti = infos[static_cast<size_t>(i)];
            ti.name = read_str();
            ti.ndim = read_u32();
            for (uint32_t d = 0; d < 4; ++d) ti.dims[d] = 1;
            for (uint32_t d = 0; d < ti.ndim && d < 4; ++d) ti.dims[d] = read_u64();
            ti.ttype = read_u32();
            ti.offset = read_u64();
        }
        if (!f.good()) {
            err = "truncated GGUF header in " + path;
            return false;
        }
        uint64_t cur = static_cast<uint64_t>(f.tellg());
        uint64_t data_base = ((cur + alignment - 1) / alignment) * alignment;

        layers.assign(static_cast<size_t>(max_layers), GgufLoraLayerHost{});
        std::vector<float> tmp_f32;
        std::vector<uint16_t> tmp_bf16;

        // Pending fused blk.L.attn_qkv_gate.weight pairs (split into gdn_qkv [0..8192) + gdn_z [8192..12288))
        std::unordered_map<int, GgufLoraPairHost> pending_qkv_gate;

        auto load_tensor_f16 = [&](const TInfo& ti, std::vector<uint16_t>& dst) -> bool {
            uint64_t elems = 1;
            for (uint32_t d = 0; d < ti.ndim; ++d) elems *= ti.dims[d];
            f.seekg(static_cast<std::streamoff>(data_base + ti.offset), std::ios::beg);
            dst.resize(static_cast<size_t>(elems));
            if (ti.ttype == 0) {  // F32 -> F16
                tmp_f32.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(elems * 4));
                if (!f.good()) { err = "truncated F32 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_f32.size(); ++j) {
                    dst[j] = strata::kernels::lm_head_lora::f16_bits_from_f32(tmp_f32[j]);
                }
                return true;
            } else if (ti.ttype == 1) {  // F16
                f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(elems * 2));
                if (!f.good()) { err = "truncated F16 tensor " + ti.name; return false; }
                return true;
            } else if (ti.ttype == 30) {  // BF16 -> F16
                tmp_bf16.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_bf16.data()), static_cast<std::streamsize>(elems * 2));
                if (!f.good()) { err = "truncated BF16 tensor " + ti.name; return false; }
                for (size_t j = 0; j < tmp_bf16.size(); ++j) {
                    dst[j] = f16_bits_from_bf16_bits(tmp_bf16[j]);
                }
                return true;
            }
            err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) +
                  " for " + ti.name + " (expected F32, F16, or BF16)";
            return false;
        };

        for (const auto& ti : infos) {
            bool is_a = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_a") == 0);
            bool is_b = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_b") == 0);
            if (!is_a && !is_b) {
                skipped_tensors.push_back(ti.name);
                continue;
            }
            std::string base = ti.name.substr(0, ti.name.size() - 7);

            GgufLoraPairHost* slot = nullptr;
            bool is_3d = false;
            if (base == "output.weight") {
                slot = &lm_head;
            } else if (base.rfind("blk.", 0) == 0) {
                size_t dot2 = base.find('.', 4);
                if (dot2 == std::string::npos) {
                    skipped_tensors.push_back(ti.name);
                    continue;
                }
                int il = std::atoi(base.substr(4, dot2 - 4).c_str());
                if (il < 0 || il >= max_layers) {
                    skipped_tensors.push_back(ti.name);
                    continue;
                }
                std::string suffix = base.substr(dot2 + 1);
                if (suffix == "attn_q.weight") {
                    slot = &layers[il].attn_q;
                } else if (suffix == "attn_k.weight") {
                    slot = &layers[il].attn_k;
                } else if (suffix == "attn_v.weight") {
                    slot = &layers[il].attn_v;
                } else if (suffix == "attn_qkv.weight") {
                    slot = &layers[il].gdn_qkv;
                } else if (suffix == "attn_gate.weight") {
                    slot = &layers[il].gdn_z;
                } else if (suffix == "attn_qkv_gate.weight") {
                    slot = &pending_qkv_gate[il];
                } else if (suffix == "attn_output.weight" || suffix == "ssm_out.weight") {
                    slot = &layers[il].attn_out;
                } else if (suffix == "ffn_gate_shexp.weight") {
                    slot = &layers[il].sh_gate;
                } else if (suffix == "ffn_up_shexp.weight") {
                    slot = &layers[il].sh_up;
                } else if (suffix == "ffn_down_shexp.weight") {
                    slot = &layers[il].sh_down;
                } else if (suffix == "ffn_down_exps.weight") {
                    slot = &layers[il].moe_down;
                    is_3d = true;
                }
            }
            if (!slot) {
                skipped_tensors.push_back(ti.name);
                continue;
            }

            if (is_a) {
                if (!load_tensor_f16(ti, slot->a_f16)) return false;
                slot->k_in = static_cast<int>(ti.dims[0]);
                int r_a = static_cast<int>(ti.dims[1]);
                if (slot->rank > 0 && slot->rank != r_a) {
                    err = "LoRA rank mismatch for " + base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_a);
                    return false;
                }
                slot->rank = r_a;
                if (is_3d) slot->n_exp = static_cast<int>(ti.dims[2]);
            } else {
                if (!load_tensor_f16(ti, slot->b_f16)) return false;
                int r_b = static_cast<int>(ti.dims[0]);
                if (slot->rank > 0 && slot->rank != r_b) {
                    err = "LoRA rank mismatch for " + base + ": " + std::to_string(slot->rank) + " vs " + std::to_string(r_b);
                    return false;
                }
                slot->rank = r_b;
                slot->n_out = static_cast<int>(ti.dims[1]);
                if (is_3d) slot->n_exp = static_cast<int>(ti.dims[2]);
            }
        }

        // Split fused blk.L.attn_qkv_gate.weight (2048 -> 12288) into gdn_qkv (8192) + gdn_z (4096),
        // preserving the fused rank so alpha / rank matches omp-lora / llama.cpp scaling exactly.
        for (auto& kv : pending_qkv_gate) {
            const int il = kv.first;
            auto& fused = kv.second;
            if (!fused.valid()) {
                err = "incomplete attn_qkv_gate pair at layer " + std::to_string(il);
                return false;
            }
            if (fused.n_out != kQwen4GdnQkvGateRows) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight has n_out=" +
                      std::to_string(fused.n_out) + ", expected " + std::to_string(kQwen4GdnQkvGateRows);
                return false;
            }
            const size_t qkv_elems = static_cast<size_t>(kQwen4GdnQkvRows) * static_cast<size_t>(fused.rank);
            const size_t z_elems = static_cast<size_t>(kQwen4GdnZRows) * static_cast<size_t>(fused.rank);
            if (fused.b_f16.size() < qkv_elems + z_elems) {
                err = "blk." + std::to_string(il) + ".attn_qkv_gate.weight lora_b size too small";
                return false;
            }
            const float eff = compute_effective_scale(alpha_default, fused.rank, scale);

            auto& qkv = layers[il].gdn_qkv;
            qkv.rank = fused.rank;
            qkv.k_in = fused.k_in;
            qkv.n_out = kQwen4GdnQkvRows;
            qkv.n_exp = 0;
            qkv.eff_scale = eff;
            qkv.a_f16 = fused.a_f16;
            qkv.b_f16.assign(fused.b_f16.begin(), fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems));

            auto& z = layers[il].gdn_z;
            z.rank = fused.rank;
            z.k_in = fused.k_in;
            z.n_out = kQwen4GdnZRows;
            z.n_exp = 0;
            z.eff_scale = eff;
            z.a_f16 = std::move(fused.a_f16);
            z.b_f16.assign(fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems),
                           fused.b_f16.begin() + static_cast<std::ptrdiff_t>(qkv_elems + z_elems));
            ++split_fused_count;
        }

        // Finalize eff_scale for all loaded pairs and count them.
        auto finalize_pair = [&](GgufLoraPairHost& p) {
            if (!p.valid()) return;
            p.eff_scale = compute_effective_scale(alpha_default, p.rank, scale);
            ++loaded_pair_count;
        };
        finalize_pair(lm_head);
        for (auto& L : layers) {
            finalize_pair(L.attn_q);
            finalize_pair(L.attn_k);
            finalize_pair(L.attn_v);
            finalize_pair(L.gdn_qkv);
            finalize_pair(L.gdn_z);
            finalize_pair(L.attn_out);
            finalize_pair(L.sh_gate);
            finalize_pair(L.sh_up);
            finalize_pair(L.sh_down);
            finalize_pair(L.moe_down);
        }

        if (loaded_pair_count == 0) {
            err = "no supported Qwen4 mix-s LoRA tensor pairs found in " + path;
            return false;
        }
        return true;
    }
};

}  // namespace strata::mix
