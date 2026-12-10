#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "strata/kernels/lm_head_lora.hpp"

namespace strata::mix {

struct GgufLoraPairHost {
    int rank = 0;
    int k_in = 0;
    int n_out = 0;
    int n_exp = 0;  // 0 for dense 2D, >0 for 3D MoE experts
    std::vector<uint16_t> a_f16;
    std::vector<uint16_t> b_f16;
};

struct GgufLoraLayerHost {
    GgufLoraPairHost attn_out;   // blk.L.attn_output or blk.L.ssm_out (4096 -> 2048)
    GgufLoraPairHost sh_down;    // blk.L.ffn_down_shexp (512 -> 2048)
    GgufLoraPairHost moe_down;   // blk.L.ffn_down_exps (512 -> 2048, n_exp=256)
};

struct GgufLoraHost {
    float alpha_default = 0.0f;  // 0 means pre-baked into lora_b (scale = user_scale)
    GgufLoraPairHost lm_head;    // output.weight
    std::vector<GgufLoraLayerHost> layers;  // sized to max_layers (40)

    static bool is_gguf_file(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[4] = {};
        f.read(magic, 4);
        return f.gcount() == 4 && std::memcmp(magic, "GGUF", 4) == 0;
    }

    bool load_from_file(const std::string& path, int max_layers, std::string& err) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { err = "cannot open GGUF LoRA: " + path; return false; }

        auto read_u32 = [&]() -> uint32_t { uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
        auto read_u64 = [&]() -> uint64_t { uint64_t v = 0; f.read(reinterpret_cast<char*>(&v), 8); return v; };
        auto read_f32 = [&]() -> float    { float v = 0.f;  f.read(reinterpret_cast<char*>(&v), 4); return v; };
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
        if (std::memcmp(magic, "GGUF", 4) != 0) { err = "not a GGUF file"; return false; }
        uint32_t ver = read_u32();
        if (ver < 2 || ver > 3) { err = "unsupported GGUF version"; return false; }
        uint64_t n_tensors = read_u64();
        uint64_t n_kv = read_u64();
        uint64_t alignment = 32;

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k = read_str();
            uint32_t vt = read_u32();
            if (k == "general.alignment" && vt == 4) { alignment = read_u32(); }
            else if (k == "adapter.lora.alpha" && vt == 6) { alpha_default = read_f32(); }
            else { skip_val(vt, skip_val); }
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
        uint64_t cur = static_cast<uint64_t>(f.tellg());
        uint64_t data_base = ((cur + alignment - 1) / alignment) * alignment;

        layers.assign(static_cast<size_t>(max_layers), GgufLoraLayerHost{});
        std::vector<float> tmp_f32;

        auto load_tensor_f16 = [&](const TInfo& ti, std::vector<uint16_t>& dst) -> bool {
            uint64_t elems = 1;
            for (uint32_t d = 0; d < ti.ndim; ++d) elems *= ti.dims[d];
            f.seekg(static_cast<std::streamoff>(data_base + ti.offset), std::ios::beg);
            dst.resize(static_cast<size_t>(elems));
            if (ti.ttype == 0) {  // F32 -> F16
                tmp_f32.resize(static_cast<size_t>(elems));
                f.read(reinterpret_cast<char*>(tmp_f32.data()), static_cast<std::streamsize>(elems * 4));
                for (size_t j = 0; j < tmp_f32.size(); ++j) {
                    dst[j] = strata::kernels::lm_head_lora::f16_bits_from_f32(tmp_f32[j]);
                }
                return true;
            } else if (ti.ttype == 1) {  // F16
                f.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(elems * 2));
                return true;
            }
            err = "unsupported GGUF LoRA tensor type " + std::to_string(ti.ttype) + " for " + ti.name;
            return false;
        };

        for (const auto& ti : infos) {
            bool is_a = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_a") == 0);
            bool is_b = (ti.name.size() > 7 && ti.name.compare(ti.name.size() - 7, 7, ".lora_b") == 0);
            if (!is_a && !is_b) continue;
            std::string base = ti.name.substr(0, ti.name.size() - 7);

            GgufLoraPairHost* slot = nullptr;
            bool is_3d = false;
            if (base == "output.weight") {
                slot = &lm_head;
            } else if (base.rfind("blk.", 0) == 0) {
                size_t dot2 = base.find('.', 4);
                if (dot2 == std::string::npos) continue;
                int il = std::atoi(base.substr(4, dot2 - 4).c_str());
                if (il < 0 || il >= max_layers) continue;
                std::string suffix = base.substr(dot2 + 1);
                if (suffix == "attn_output.weight" || suffix == "ssm_out.weight") {
                    slot = &layers[il].attn_out;
                } else if (suffix == "ffn_down_shexp.weight") {
                    slot = &layers[il].sh_down;
                } else if (suffix == "ffn_down_exps.weight") {
                    slot = &layers[il].moe_down;
                    is_3d = true;
                }
            }
            if (!slot) continue;

            if (is_a) {
                if (!load_tensor_f16(ti, slot->a_f16)) return false;
                slot->k_in = static_cast<int>(ti.dims[0]);
                slot->rank = static_cast<int>(ti.dims[1]);
                if (is_3d) slot->n_exp = static_cast<int>(ti.dims[2]);
            } else {
                if (!load_tensor_f16(ti, slot->b_f16)) return false;
                slot->rank = static_cast<int>(ti.dims[0]);
                slot->n_out = static_cast<int>(ti.dims[1]);
                if (is_3d) slot->n_exp = static_cast<int>(ti.dims[2]);
            }
        }
        return true;
    }
};

}  // namespace strata::mix
