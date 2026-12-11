// Comprehensive C++17 edge-case & numerical stress tests for multi-LoRA GGUF
// loading, 3-way & 4-way additive stacking, fused attn_qkv_gate vs unfused
// attn_qkv + attn_gate equivalence, parse_lora_env_specs edge cases, and
// graceful error handling.

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "mix_gguf_lora.hpp"

namespace {

float f32_from_f16_bits(uint16_t h) {
    uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

uint16_t bf16_bits_from_f32(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(float));
    return static_cast<uint16_t>(bits >> 16);
}

struct SynthTensor {
    std::string name;
    std::vector<uint64_t> dims;
    uint32_t ttype;  // 0=F32, 1=F16, 30=BF16
    std::vector<uint8_t> raw;
};

void write_u32(std::ofstream& f, uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_u64(std::ofstream& f, uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_f32(std::ofstream& f, float v)    { f.write(reinterpret_cast<const char*>(&v), 4); }
void write_f64(std::ofstream& f, double v)   { f.write(reinterpret_cast<const char*>(&v), 8); }
void write_str(std::ofstream& f, const std::string& s) {
    write_u64(f, s.size());
    if (!s.empty()) f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

void write_synth_gguf(const std::string& path, double alpha, bool include_alpha,
                      const std::vector<SynthTensor>& tensors, bool alpha_as_f64 = false) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    assert(f.good());
    f.write("GGUF", 4);
    write_u32(f, 3);
    write_u64(f, tensors.size());
    write_u64(f, include_alpha ? 2 : 1);

    // KV 1: general.alignment = 32
    write_str(f, "general.alignment");
    write_u32(f, 4);
    write_u32(f, 32);

    if (include_alpha) {
        write_str(f, "adapter.lora.alpha");
        if (alpha_as_f64) {
            write_u32(f, 12);  // F64
            write_f64(f, alpha);
        } else {
            write_u32(f, 6);   // F32
            write_f32(f, static_cast<float>(alpha));
        }
    }

    uint64_t offset = 0;
    std::vector<uint64_t> offsets;
    offsets.reserve(tensors.size());
    for (const auto& t : tensors) {
        offsets.push_back(offset);
        write_str(f, t.name);
        write_u32(f, static_cast<uint32_t>(t.dims.size()));
        for (uint64_t d : t.dims) write_u64(f, d);
        write_u32(f, t.ttype);
        write_u64(f, offset);
        offset = ((offset + t.raw.size() + 31) / 32) * 32;
    }

    uint64_t cur = static_cast<uint64_t>(f.tellp());
    uint64_t pad = (((cur + 31) / 32) * 32) - cur;
    for (uint64_t i = 0; i < pad; ++i) f.put('\0');

    uint64_t written = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        while (written < offsets[i]) { f.put('\0'); ++written; }
        f.write(reinterpret_cast<const char*>(tensors[i].raw.data()),
                static_cast<std::streamsize>(tensors[i].raw.size()));
        written += tensors[i].raw.size();
    }
    f.flush();
    assert(f.good());
}

std::vector<uint8_t> pack_f16(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t h = strata::kernels::lm_head_lora::f16_bits_from_f32(vals[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

std::vector<uint8_t> pack_bf16(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint16_t h = bf16_bits_from_f32(vals[i]);
        std::memcpy(out.data() + i * 2, &h, 2);
    }
    return out;
}

std::vector<uint8_t> pack_f32(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

std::vector<uint8_t> pack_by_dtype(const std::vector<float>& vals, uint32_t ttype) {
    if (ttype == 0) return pack_f32(vals);
    if (ttype == 1) return pack_f16(vals);
    if (ttype == 30) return pack_bf16(vals);
    assert(false && "unsupported test dtype");
    return {};
}

std::vector<float> make_random_vec(size_t n, std::mt19937& rng, float bound = 0.25f) {
    std::uniform_real_distribution<float> dist(-bound, bound);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

// Compute y += eff_scale * B(A x) using FP16-stored GgufLoraPairHost
void apply_pair_cpu(const strata::mix::GgufLoraPairHost& p,
                    const std::vector<float>& x,
                    std::vector<float>& y) {
    assert(static_cast<int>(x.size()) == p.k_in);
    assert(static_cast<int>(y.size()) == p.n_out);
    std::vector<double> z(static_cast<size_t>(p.rank), 0.0);
    for (int r = 0; r < p.rank; ++r) {
        double acc = 0.0;
        for (int k = 0; k < p.k_in; ++k) {
            acc += static_cast<double>(f32_from_f16_bits(p.a_f16[static_cast<size_t>(r) * p.k_in + k])) *
                   static_cast<double>(x[static_cast<size_t>(k)]);
        }
        z[static_cast<size_t>(r)] = acc;
    }
    for (int o = 0; o < p.n_out; ++o) {
        double acc = 0.0;
        for (int r = 0; r < p.rank; ++r) {
            acc += static_cast<double>(f32_from_f16_bits(p.b_f16[static_cast<size_t>(o) * p.rank + r])) *
                   z[static_cast<size_t>(r)];
        }
        y[static_cast<size_t>(o)] += static_cast<float>(static_cast<double>(p.eff_scale) * acc);
    }
}

// Exact FP64 reference delta from unquantized FP32 source weights A (rank x k_in), B (n_out x rank)
std::vector<double> compute_ref_delta_f64(const std::vector<float>& a_f32,
                                          const std::vector<float>& b_f32,
                                          int k_in, int rank, int n_out,
                                          double eff_scale,
                                          const std::vector<float>& x) {
    std::vector<double> z(static_cast<size_t>(rank), 0.0);
    for (int r = 0; r < rank; ++r) {
        double acc = 0.0;
        for (int k = 0; k < k_in; ++k) {
            acc += static_cast<double>(a_f32[static_cast<size_t>(r) * k_in + k]) *
                   static_cast<double>(x[static_cast<size_t>(k)]);
        }
        z[static_cast<size_t>(r)] = acc;
    }
    std::vector<double> dy(static_cast<size_t>(n_out), 0.0);
    for (int o = 0; o < n_out; ++o) {
        double acc = 0.0;
        for (int r = 0; r < rank; ++r) {
            acc += static_cast<double>(b_f32[static_cast<size_t>(o) * rank + r]) *
                   z[static_cast<size_t>(r)];
        }
        dy[static_cast<size_t>(o)] = eff_scale * acc;
    }
    return dy;
}

// ============================================================================
// Test 1: 3-way & 4-way additive LoRA stacking (mixed ranks, dtypes, scales)
// ============================================================================
void test_multi_way_additive_stacking(const std::string& dir) {
    std::mt19937 rng(20261211u);
    constexpr int K = 64;
    constexpr int N = 48;

    struct AdapterCfg {
        std::string name;
        int rank;
        uint32_t a_dtype;
        uint32_t b_dtype;
        double alpha;
        bool include_alpha;
        bool alpha_f64;
        float user_scale;
    };

    // 4 adapters spanning r={2, 16, 32, 16}, dtypes={F16, BF16, F32}, scales={+1.25, +0.35, -0.60, 0.0}
    const std::vector<AdapterCfg> cfgs = {
        {"stack_a0_r2_f16",   2,  1,  1,  4.0,  true,  false,  1.25f},   // eff = 1.25 * 4 / 2 = 2.5
        {"stack_a1_r16_bf16", 16, 30, 30, 16.0, true,  true,   0.35f},   // eff = 0.35 * 16 / 16 = 0.35 (F64 alpha)
        {"stack_a2_r32_f32",  32, 0,  1,  32.0, true,  false, -0.60f},   // eff = -0.60 * 32 / 32 = -0.60 (mixed F32/F16)
        {"stack_a3_r16_zero", 16, 30, 0,  0.0,  false, false,  0.00f},   // eff = 0.0 (zero scale, pre-baked)
    };

    std::vector<std::vector<float>> a_orig(cfgs.size());
    std::vector<std::vector<float>> b_orig(cfgs.size());
    std::vector<strata::mix::GgufLoraHost> hosts(cfgs.size());

    for (size_t i = 0; i < cfgs.size(); ++i) {
        const auto& c = cfgs[i];
        // Scale down random weights slightly for higher ranks so values stay well within FP16 normal range
        const float bound = 0.15f / std::sqrt(static_cast<float>(c.rank));
        a_orig[i] = make_random_vec(static_cast<size_t>(c.rank) * K, rng, bound);
        b_orig[i] = make_random_vec(static_cast<size_t>(N) * c.rank, rng, bound);

        const std::string path = dir + "/" + c.name + ".gguf";
        std::vector<SynthTensor> tensors = {
            {"blk.0.ssm_out.weight.lora_a", {K, static_cast<uint64_t>(c.rank)}, c.a_dtype, pack_by_dtype(a_orig[i], c.a_dtype)},
            {"blk.0.ssm_out.weight.lora_b", {static_cast<uint64_t>(c.rank), N}, c.b_dtype, pack_by_dtype(b_orig[i], c.b_dtype)},
            {"output.weight.lora_a",        {K, static_cast<uint64_t>(c.rank)}, c.a_dtype, pack_by_dtype(a_orig[i], c.a_dtype)},
            {"output.weight.lora_b",        {static_cast<uint64_t>(c.rank), N}, c.b_dtype, pack_by_dtype(b_orig[i], c.b_dtype)},
        };
        write_synth_gguf(path, c.alpha, c.include_alpha, tensors, c.alpha_f64);

        std::string err;
        bool ok = hosts[i].load_from_file(path, 40, err, c.user_scale);
        assert(ok && err.empty());
        assert(hosts[i].layers[0].attn_out.valid());
        assert(hosts[i].lm_head.valid());

        const float expected_eff = strata::mix::GgufLoraHost::compute_effective_scale(
            c.include_alpha ? static_cast<float>(c.alpha) : 0.0f, c.rank, c.user_scale);
        assert(std::fabs(hosts[i].layers[0].attn_out.eff_scale - expected_eff) < 1e-6f);
        assert(std::fabs(hosts[i].lm_head.eff_scale - expected_eff) < 1e-6f);
    }

    const std::vector<float> x = make_random_vec(K, rng, 0.5f);
    const std::vector<float> y_base = make_random_vec(N, rng, 1.0f);

    // Individual deltas from loaded pairs and exact FP64 references
    std::vector<std::vector<float>> dy_loaded(cfgs.size(), std::vector<float>(N, 0.0f));
    std::vector<std::vector<double>> dy_ref(cfgs.size());
    for (size_t i = 0; i < cfgs.size(); ++i) {
        apply_pair_cpu(hosts[i].layers[0].attn_out, x, dy_loaded[i]);
        dy_ref[i] = compute_ref_delta_f64(
            a_orig[i], b_orig[i], K, cfgs[i].rank, N,
            static_cast<double>(hosts[i].layers[0].attn_out.eff_scale), x);
    }

    // Verify zero-scale adapter contributes exact 0.0
    for (int o = 0; o < N; ++o) {
        assert(dy_loaded[3][static_cast<size_t>(o)] == 0.0f);
    }

    // --- 3-way stacking (adapters 0, 1, 2: positive, fractional, negative scales; r=2, 16, 32; F16, BF16, F32) ---
    std::vector<float> y_3way = y_base;
    for (size_t i = 0; i < 3; ++i) {
        apply_pair_cpu(hosts[i].layers[0].attn_out, x, y_3way);
    }
    double max_err_3way_superpos = 0.0;
    double max_err_3way_f64ref = 0.0;
    for (int o = 0; o < N; ++o) {
        const size_t idx = static_cast<size_t>(o);
        const double dy_total = static_cast<double>(y_3way[idx]) - static_cast<double>(y_base[idx]);
        const double sum_dy = static_cast<double>(dy_loaded[0][idx]) +
                              static_cast<double>(dy_loaded[1][idx]) +
                              static_cast<double>(dy_loaded[2][idx]);
        const double sum_ref = dy_ref[0][idx] + dy_ref[1][idx] + dy_ref[2][idx];
        max_err_3way_superpos = std::max(max_err_3way_superpos, std::fabs(dy_total - sum_dy));
        max_err_3way_f64ref = std::max(max_err_3way_f64ref, std::fabs(dy_total - sum_ref));
    }
    assert(max_err_3way_superpos < 1e-5);
    assert(max_err_3way_f64ref < 5e-3);

    // --- 4-way stacking (adapters 0, 1, 2, 3 including zero-scale adapter) on lm_head ---
    std::vector<float> y_4way = y_base;
    for (size_t i = 0; i < 4; ++i) {
        apply_pair_cpu(hosts[i].lm_head, x, y_4way);
    }
    double max_err_4way_superpos = 0.0;
    double max_err_4way_f64ref = 0.0;
    for (int o = 0; o < N; ++o) {
        const size_t idx = static_cast<size_t>(o);
        const double dy_total = static_cast<double>(y_4way[idx]) - static_cast<double>(y_base[idx]);
        const double sum_dy = static_cast<double>(dy_loaded[0][idx]) +
                              static_cast<double>(dy_loaded[1][idx]) +
                              static_cast<double>(dy_loaded[2][idx]) +
                              static_cast<double>(dy_loaded[3][idx]);
        const double sum_ref = dy_ref[0][idx] + dy_ref[1][idx] + dy_ref[2][idx] + dy_ref[3][idx];
        max_err_4way_superpos = std::max(max_err_4way_superpos, std::fabs(dy_total - sum_dy));
        max_err_4way_f64ref = std::max(max_err_4way_f64ref, std::fabs(dy_total - sum_ref));
        // 4-way with zero-scale 4th adapter must match 3-way exactly
        assert(y_4way[idx] == y_3way[idx]);
    }
    assert(max_err_4way_superpos < 1e-5);
    assert(max_err_4way_f64ref < 5e-3);

    // --- Opposite-sign cancellation check (+0.60 and -0.60 of adapter 2 cancel to ~0) ---
    strata::mix::GgufLoraHost pos_a2;
    std::string err;
    assert(pos_a2.load_from_file(dir + "/" + cfgs[2].name + ".gguf", 40, err, +0.60f));
    std::vector<float> y_cancel = y_base;
    apply_pair_cpu(hosts[2].layers[0].attn_out, x, y_cancel);
    apply_pair_cpu(pos_a2.layers[0].attn_out, x, y_cancel);
    double max_cancel_err = 0.0;
    for (int o = 0; o < N; ++o) {
        max_cancel_err = std::max(max_cancel_err, std::fabs(static_cast<double>(y_cancel[o]) - static_cast<double>(y_base[o])));
    }
    assert(max_cancel_err < 1e-5);

    std::printf("[PASS] test_multi_way_additive_stacking (3-way f64_err=%.2e, 4-way f64_err=%.2e, cancel_err=%.2e)\n",
                max_err_3way_f64ref, max_err_4way_f64ref, max_cancel_err);
}

// ============================================================================
// Test 2: Fused attn_qkv_gate vs unfused attn_qkv + attn_gate equivalence
// ============================================================================
void test_fused_vs_unfused_qkv_gate_equivalence(const std::string& dir) {
    std::mt19937 rng(987654321u);
    constexpr int K = 32;
    constexpr int QKV_OUT = strata::mix::GgufLoraHost::kQwen4GdnQkvRows;     // 8192
    constexpr int Z_OUT = strata::mix::GgufLoraHost::kQwen4GdnZRows;         // 4096
    constexpr int FUSED_OUT = strata::mix::GgufLoraHost::kQwen4GdnQkvGateRows; // 12288

    struct LayerSpec {
        int layer_idx;
        int rank;
        uint32_t dtype;
    };
    const std::vector<LayerSpec> layer_specs = {
        {0,  8,  1},   // F16
        {5,  16, 30},  // BF16
        {17, 32, 0},   // F32
        {39, 16, 1},   // last layer in 40-layer model
    };

    std::vector<SynthTensor> fused_tensors;
    std::vector<SynthTensor> unfused_tensors;

    for (const auto& ls : layer_specs) {
        const std::string prefix = "blk." + std::to_string(ls.layer_idx) + ".";
        const float bound = 0.1f / std::sqrt(static_cast<float>(ls.rank));
        const std::vector<float> a_vals = make_random_vec(static_cast<size_t>(ls.rank) * K, rng, bound);
        const std::vector<float> b_fused = make_random_vec(static_cast<size_t>(FUSED_OUT) * ls.rank, rng, bound);

        // Slice B into [0..8192) for attn_qkv and [8192..12288) for attn_gate
        const size_t qkv_elems = static_cast<size_t>(QKV_OUT) * ls.rank;
        const size_t z_elems = static_cast<size_t>(Z_OUT) * ls.rank;
        std::vector<float> b_qkv(b_fused.begin(), b_fused.begin() + static_cast<std::ptrdiff_t>(qkv_elems));
        std::vector<float> b_z(b_fused.begin() + static_cast<std::ptrdiff_t>(qkv_elems),
                               b_fused.begin() + static_cast<std::ptrdiff_t>(qkv_elems + z_elems));

        auto a_raw = pack_by_dtype(a_vals, ls.dtype);
        fused_tensors.push_back({prefix + "attn_qkv_gate.weight.lora_a",
                                 {K, static_cast<uint64_t>(ls.rank)}, ls.dtype, a_raw});
        fused_tensors.push_back({prefix + "attn_qkv_gate.weight.lora_b",
                                 {static_cast<uint64_t>(ls.rank), FUSED_OUT}, ls.dtype, pack_by_dtype(b_fused, ls.dtype)});

        unfused_tensors.push_back({prefix + "attn_qkv.weight.lora_a",
                                   {K, static_cast<uint64_t>(ls.rank)}, ls.dtype, a_raw});
        unfused_tensors.push_back({prefix + "attn_qkv.weight.lora_b",
                                   {static_cast<uint64_t>(ls.rank), QKV_OUT}, ls.dtype, pack_by_dtype(b_qkv, ls.dtype)});
        unfused_tensors.push_back({prefix + "attn_gate.weight.lora_a",
                                   {K, static_cast<uint64_t>(ls.rank)}, ls.dtype, a_raw});
        unfused_tensors.push_back({prefix + "attn_gate.weight.lora_b",
                                   {static_cast<uint64_t>(ls.rank), Z_OUT}, ls.dtype, pack_by_dtype(b_z, ls.dtype)});
    }

    const std::string fused_path = dir + "/fused_qkv_gate.gguf";
    const std::string unfused_path = dir + "/unfused_qkv_gate.gguf";
    write_synth_gguf(fused_path, 32.0, true, fused_tensors);
    write_synth_gguf(unfused_path, 32.0, true, unfused_tensors);

    strata::mix::GgufLoraHost fused_host, unfused_host;
    std::string err;
    assert(fused_host.load_from_file(fused_path, 40, err, 0.75f) && err.empty());
    assert(unfused_host.load_from_file(unfused_path, 40, err, 0.75f) && err.empty());

    assert(fused_host.split_fused_count == static_cast<int>(layer_specs.size()));
    assert(unfused_host.split_fused_count == 0);
    assert(fused_host.loaded_pair_count == static_cast<int>(layer_specs.size()) * 2);
    assert(unfused_host.loaded_pair_count == static_cast<int>(layer_specs.size()) * 2);

    const std::vector<float> x = make_random_vec(K, rng, 0.5f);
    double max_qkv_diff = 0.0;
    double max_z_diff = 0.0;

    for (const auto& ls : layer_specs) {
        const auto& fl = fused_host.layers[static_cast<size_t>(ls.layer_idx)];
        const auto& ul = unfused_host.layers[static_cast<size_t>(ls.layer_idx)];

        assert(fl.gdn_qkv.valid() && ul.gdn_qkv.valid());
        assert(fl.gdn_z.valid() && ul.gdn_z.valid());
        assert(fl.gdn_qkv.rank == ls.rank && ul.gdn_qkv.rank == ls.rank);
        assert(fl.gdn_z.rank == ls.rank && ul.gdn_z.rank == ls.rank);
        assert(fl.gdn_qkv.n_out == QKV_OUT && ul.gdn_qkv.n_out == QKV_OUT);
        assert(fl.gdn_z.n_out == Z_OUT && ul.gdn_z.n_out == Z_OUT);
        assert(std::fabs(fl.gdn_qkv.eff_scale - ul.gdn_qkv.eff_scale) < 1e-7f);
        assert(std::fabs(fl.gdn_z.eff_scale - ul.gdn_z.eff_scale) < 1e-7f);

        // Bit-for-bit equality of sliced FP16 tensors
        assert(fl.gdn_qkv.a_f16 == ul.gdn_qkv.a_f16);
        assert(fl.gdn_qkv.b_f16 == ul.gdn_qkv.b_f16);
        assert(fl.gdn_z.a_f16 == ul.gdn_z.a_f16);
        assert(fl.gdn_z.b_f16 == ul.gdn_z.b_f16);

        // Numerical equivalence across all 8192 qkv outputs and 4096 gate outputs
        std::vector<float> y_qkv_f(QKV_OUT, 0.0f), y_qkv_u(QKV_OUT, 0.0f);
        std::vector<float> y_z_f(Z_OUT, 0.0f), y_z_u(Z_OUT, 0.0f);
        apply_pair_cpu(fl.gdn_qkv, x, y_qkv_f);
        apply_pair_cpu(ul.gdn_qkv, x, y_qkv_u);
        apply_pair_cpu(fl.gdn_z, x, y_z_f);
        apply_pair_cpu(ul.gdn_z, x, y_z_u);

        for (int o = 0; o < QKV_OUT; ++o) {
            max_qkv_diff = std::max(max_qkv_diff, std::fabs(static_cast<double>(y_qkv_f[o]) - static_cast<double>(y_qkv_u[o])));
        }
        for (int o = 0; o < Z_OUT; ++o) {
            max_z_diff = std::max(max_z_diff, std::fabs(static_cast<double>(y_z_f[o]) - static_cast<double>(y_z_u[o])));
        }
    }

    assert(max_qkv_diff == 0.0);
    assert(max_z_diff == 0.0);
    std::printf("[PASS] test_fused_vs_unfused_qkv_gate_equivalence (4 layers, max_qkv_diff=%.1e, max_z_diff=%.1e)\n",
                max_qkv_diff, max_z_diff);
}

// ============================================================================
// Test 3: parse_lora_env_specs edge cases
// ============================================================================
void test_parse_lora_env_specs_edge_cases() {
    using strata::mix::parse_lora_env_specs;

    // 1. nullptr, empty, whitespace-only, semicolons-only
    assert(parse_lora_env_specs(nullptr).empty());
    assert(parse_lora_env_specs("").empty());
    assert(parse_lora_env_specs("   \t  ").empty());
    assert(parse_lora_env_specs(";;;;").empty());
    assert(parse_lora_env_specs(" ; \t ;  ; ").empty());

    // 2. Windows drive paths (with scale, bare, and negative scale)
    {
        auto specs = parse_lora_env_specs(R"(C:\Models\omp-v3.gguf@0.85;D:\LoRA\bare.gguf;E:\Neg\adj.gguf@-0.25)");
        assert(specs.size() == 3);
        assert(specs[0].path == R"(C:\Models\omp-v3.gguf)");
        assert(std::fabs(specs[0].scale - 0.85f) < 1e-6f);
        assert(specs[1].path == R"(D:\LoRA\bare.gguf)");
        assert(std::fabs(specs[1].scale - 1.0f) < 1e-6f);
        assert(specs[2].path == R"(E:\Neg\adj.gguf)");
        assert(std::fabs(specs[2].scale - (-0.25f)) < 1e-6f);
    }

    // 3. Paths with spaces and leading/trailing semicolons & tabs
    {
        auto specs = parse_lora_env_specs(
            " ; ; \t /mnt/my models/qwen 4 lora.gguf@0.5 ; C:\\My Models\\sub folder\\v3 lora.gguf@1.25 ; ; ");
        assert(specs.size() == 2);
        assert(specs[0].path == "/mnt/my models/qwen 4 lora.gguf");
        assert(std::fabs(specs[0].scale - 0.5f) < 1e-6f);
        assert(specs[1].path == R"(C:\My Models\sub folder\v3 lora.gguf)");
        assert(std::fabs(specs[1].scale - 1.25f) < 1e-6f);
    }

    // 4. Invalid scale fallback (non-numeric, trailing junk, nan, inf, empty after @)
    {
        auto specs = parse_lora_env_specs(
            "path@notanumber;path@1.5abc;path@nan;path@inf;path@-inf;path@;@0.5");
        assert(specs.size() == 7);
        assert(specs[0].path == "path@notanumber" && std::fabs(specs[0].scale - 1.0f) < 1e-6f);
        assert(specs[1].path == "path@1.5abc"     && std::fabs(specs[1].scale - 1.0f) < 1e-6f);
        assert(specs[2].path == "path@nan"        && std::fabs(specs[2].scale - 1.0f) < 1e-6f);
        assert(specs[3].path == "path@inf"        && std::fabs(specs[3].scale - 1.0f) < 1e-6f);
        assert(specs[4].path == "path@-inf"       && std::fabs(specs[4].scale - 1.0f) < 1e-6f);
        assert(specs[5].path == "path@"           && std::fabs(specs[5].scale - 1.0f) < 1e-6f);
        assert(specs[6].path == "@0.5"            && std::fabs(specs[6].scale - 1.0f) < 1e-6f);
    }

    // 5. Paths containing '@' in directory name + valid or missing @scale + zero scale
    {
        auto specs = parse_lora_env_specs(
            "/models/user@org/lora.gguf@0.75;/models/user@org/lora.gguf;/models/zero.gguf@0");
        assert(specs.size() == 3);
        assert(specs[0].path == "/models/user@org/lora.gguf" && std::fabs(specs[0].scale - 0.75f) < 1e-6f);
        assert(specs[1].path == "/models/user@org/lora.gguf" && std::fabs(specs[1].scale - 1.0f) < 1e-6f);
        assert(specs[2].path == "/models/zero.gguf"          && std::fabs(specs[2].scale - 0.0f) < 1e-6f);
    }

    std::printf("[PASS] test_parse_lora_env_specs_edge_cases\n");
}

// ============================================================================
// Test 4: Graceful error handling (no crash / UB, returns false + non-empty err)
// ============================================================================
void test_graceful_error_handling(const std::string& dir) {
    using strata::mix::GgufLoraHost;

    // 4a. Non-existent file
    {
        const std::string missing = dir + "/does_not_exist_12345.gguf";
        assert(!GgufLoraHost::is_gguf_file(missing));
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(missing, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4b. Bad GGUF magic (wrong 4 bytes, and 2-byte short file)
    {
        const std::string bad_magic = dir + "/bad_magic.gguf";
        {
            std::ofstream f(bad_magic, std::ios::binary | std::ios::trunc);
            f.write("NOPE\x03\x00\x00\x00", 8);
        }
        assert(!GgufLoraHost::is_gguf_file(bad_magic));
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(bad_magic, 40, err, 1.0f));
        assert(!err.empty());

        const std::string tiny_file = dir + "/tiny.gguf";
        {
            std::ofstream f(tiny_file, std::ios::binary | std::ios::trunc);
            f.write("GG", 2);
        }
        assert(!GgufLoraHost::is_gguf_file(tiny_file));
        err.clear();
        assert(!host.load_from_file(tiny_file, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4c. Unsupported GGUF version (v1 and v99)
    for (uint32_t bad_ver : {1u, 99u}) {
        const std::string p = dir + "/bad_ver_" + std::to_string(bad_ver) + ".gguf";
        {
            std::ofstream f(p, std::ios::binary | std::ios::trunc);
            f.write("GGUF", 4);
            write_u32(f, bad_ver);
            write_u64(f, 0);
            write_u64(f, 0);
        }
        assert(GgufLoraHost::is_gguf_file(p));
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(p, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4d. Truncated header (valid magic + v3, claims 2 tensors, EOF before tensor descriptors finish)
    {
        const std::string trunc_hdr = dir + "/trunc_header.gguf";
        {
            std::ofstream f(trunc_hdr, std::ios::binary | std::ios::trunc);
            f.write("GGUF", 4);
            write_u32(f, 3);
            write_u64(f, 2);  // n_tensors = 2
            write_u64(f, 0);  // n_kv = 0
            // Write partial first tensor name and stop abruptly
            write_u64(f, 20);
            f.write("blk.0.attn_q", 12);
        }
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(trunc_hdr, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4e. Truncated tensor data payload (F16, BF16, F32)
    for (uint32_t dtype : {0u, 1u, 30u}) {
        const std::string trunc_data = dir + "/trunc_data_" + std::to_string(dtype) + ".gguf";
        {
            std::ofstream f(trunc_data, std::ios::binary | std::ios::trunc);
            f.write("GGUF", 4);
            write_u32(f, 3);
            write_u64(f, 1);  // n_tensors = 1
            write_u64(f, 0);  // n_kv = 0
            write_str(f, "blk.0.attn_q.weight.lora_a");
            write_u32(f, 2);
            write_u64(f, 16);
            write_u64(f, 8);
            write_u32(f, dtype);
            write_u64(f, 0);
            // Pad to 32-byte alignment, then write only 4 bytes (far fewer than 16*8 elements)
            uint64_t cur = static_cast<uint64_t>(f.tellp());
            uint64_t pad = (((cur + 31) / 32) * 32) - cur;
            for (uint64_t i = 0; i < pad; ++i) f.put('\0');
            f.write("\x00\x00\x00\x00", 4);
        }
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(trunc_data, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4f. Mismatched tensor dimensions: rank mismatch (A-then-B and B-then-A)
    {
        const std::string rank_ab = dir + "/rank_mismatch_ab.gguf";
        std::vector<SynthTensor> t_ab = {
            {"blk.0.attn_q.weight.lora_a", {16, 8},  1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
            {"blk.0.attn_q.weight.lora_b", {16, 32}, 1, pack_f16(std::vector<float>(16 * 32, 0.1f))},
        };
        write_synth_gguf(rank_ab, 16.0, true, t_ab);
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(rank_ab, 40, err, 1.0f));
        assert(!err.empty());

        const std::string rank_ba = dir + "/rank_mismatch_ba.gguf";
        std::vector<SynthTensor> t_ba = {
            {"blk.0.attn_q.weight.lora_b", {16, 32}, 1, pack_f16(std::vector<float>(16 * 32, 0.1f))},
            {"blk.0.attn_q.weight.lora_a", {16, 8},  1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
        };
        write_synth_gguf(rank_ba, 16.0, true, t_ba);
        err.clear();
        assert(!host.load_from_file(rank_ba, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4g. Fused attn_qkv_gate wrong n_out (4096 instead of 12288) & incomplete pair (missing lora_b)
    {
        const std::string bad_fused_rows = dir + "/bad_fused_rows.gguf";
        std::vector<SynthTensor> t_rows = {
            {"blk.0.attn_qkv_gate.weight.lora_a", {16, 8},   1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
            {"blk.0.attn_qkv_gate.weight.lora_b", {8, 4096}, 1, pack_f16(std::vector<float>(8 * 4096, 0.1f))},
        };
        write_synth_gguf(bad_fused_rows, 16.0, true, t_rows);
        GgufLoraHost host;
        std::string err;
        assert(!host.load_from_file(bad_fused_rows, 40, err, 1.0f));
        assert(!err.empty());

        const std::string incomplete_fused = dir + "/incomplete_fused.gguf";
        std::vector<SynthTensor> t_inc = {
            {"blk.0.attn_qkv_gate.weight.lora_a", {16, 8}, 1, pack_f16(std::vector<float>(16 * 8, 0.1f))},
        };
        write_synth_gguf(incomplete_fused, 16.0, true, t_inc);
        err.clear();
        assert(!host.load_from_file(incomplete_fused, 40, err, 1.0f));
        assert(!err.empty());
    }

    // 4h. Non-finite scale, non-finite alpha, unsupported tensor dtype, and zero supported pairs
    {
        const std::string valid_small = dir + "/valid_small.gguf";
        std::vector<SynthTensor> t_ok = {
            {"blk.0.attn_q.weight.lora_a", {8, 4}, 1, pack_f16(std::vector<float>(8 * 4, 0.1f))},
            {"blk.0.attn_q.weight.lora_b", {4, 8}, 1, pack_f16(std::vector<float>(4 * 8, 0.1f))},
        };
        write_synth_gguf(valid_small, 8.0, true, t_ok);

        for (float bad_scale : {std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
            GgufLoraHost host;
            std::string err;
            assert(!host.load_from_file(valid_small, 40, err, bad_scale));
            assert(!err.empty());
        }

        const std::string bad_alpha = dir + "/bad_alpha.gguf";
        write_synth_gguf(bad_alpha, std::numeric_limits<double>::quiet_NaN(), true, t_ok);
        {
            GgufLoraHost host;
            std::string err;
            assert(!host.load_from_file(bad_alpha, 40, err, 1.0f));
            assert(!err.empty());
        }

        const std::string bad_dtype = dir + "/bad_dtype.gguf";
        std::vector<SynthTensor> t_bad_dtype = {
            {"blk.0.attn_q.weight.lora_a", {8, 4}, 2, std::vector<uint8_t>(64, 0)},  // ttype=2 (unsupported)
        };
        write_synth_gguf(bad_dtype, 8.0, true, t_bad_dtype);
        {
            GgufLoraHost host;
            std::string err;
            assert(!host.load_from_file(bad_dtype, 40, err, 1.0f));
            assert(!err.empty());
        }

        const std::string no_pairs = dir + "/no_supported_pairs.gguf";
        std::vector<SynthTensor> t_unknown = {
            {"blk.0.unknown_proj.weight.lora_a", {8, 4}, 1, pack_f16(std::vector<float>(8 * 4, 0.1f))},
            {"blk.0.unknown_proj.weight.lora_b", {4, 8}, 1, pack_f16(std::vector<float>(4 * 8, 0.1f))},
        };
        write_synth_gguf(no_pairs, 8.0, true, t_unknown);
        {
            GgufLoraHost host;
            std::string err;
            assert(!host.load_from_file(no_pairs, 40, err, 1.0f));
            assert(!err.empty());
        }
    }

    std::printf("[PASS] test_graceful_error_handling\n");
}

}  // namespace

int main() {
    namespace fs = std::filesystem;
    const std::string dir = (fs::temp_directory_path() / "strata_mix_lora_edge_cases_test").string();
    fs::remove_all(dir);
    fs::create_directories(dir);

    test_multi_way_additive_stacking(dir);
    test_fused_vs_unfused_qkv_gate_equivalence(dir);
    test_parse_lora_env_specs_edge_cases();
    test_graceful_error_handling(dir);

    fs::remove_all(dir);
    std::printf("ALL C++ LORA EDGE-CASE TESTS PASSED\n");
    return 0;
}
