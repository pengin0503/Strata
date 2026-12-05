#include "strata/core/alesha_v3_loop.hpp"
#include "strata/kernels/alesha_v3_kernels.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::loop::alesha_v3;

struct SyntheticTensor {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

float det_val(uint32_t seed) {
    uint32_t x = seed * 1664525u + 1013904223u;
    x ^= (x >> 16);
    x *= 0x7feb352du;
    x ^= (x >> 15);
    return (static_cast<float>(x & 0xFFFFu) / 32768.0f - 1.0f) * 0.05f;
}

std::vector<float> make_vec(size_t n, uint32_t seed_base, float bias = 0.0f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = bias + det_val(seed_base + static_cast<uint32_t>(i));
    return v;
}

std::vector<SyntheticTensor> build_valid_alesha_v3_tensors() {
    std::vector<SyntheticTensor> ts;
    uint32_t s = 100;
    ts.push_back({"workspace_entry.entry_a",       {kRank, kEntryInDim},         make_vec(size_t(kRank) * kEntryInDim, s++)});
    ts.push_back({"workspace_entry.entry_b",       {kStateDim, kRank},           make_vec(size_t(kStateDim) * kRank, s++)});
    ts.push_back({"workspace_entry.g_mix_base",    {kStateDim},                  make_vec(kStateDim, s++)});
    ts.push_back({"workspace_entry.g_mix_pass",    {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
    ts.push_back({"workspace_entry.g_mix_rem",     {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
    ts.push_back({"workspace_entry.g_state_base",  {kStateDim},                  make_vec(kStateDim, s++)});
    ts.push_back({"workspace_entry.g_state_pass",  {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
    ts.push_back({"workspace_entry.g_state_rem",   {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
    ts.push_back({"workspace_entry.norm_a.weight", {kStateDim},                  make_vec(kStateDim, s++, 1.0f)});
    ts.push_back({"workspace_entry.norm_s.weight", {kStateDim},                  make_vec(kStateDim, s++, 1.0f)});

    for (int m = 0; m < kNumMixers; ++m) {
        const std::string pfx = "core_steps." + std::to_string(kMixerLocalSteps[m]) + ".mixer.";
        ts.push_back({pfx + "delta_kappa", {kStateDim},                  make_vec(kStateDim, s++)});
        ts.push_back({pfx + "dkappa_pass", {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
        ts.push_back({pfx + "dkappa_rem",  {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
        ts.push_back({pfx + "gamma",       {kStateDim},                  make_vec(kStateDim, s++)});
        ts.push_back({pfx + "gamma_pass",  {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
        ts.push_back({pfx + "gamma_rem",   {kMaxExtraPasses, kStateDim}, make_vec(size_t(kMaxExtraPasses) * kStateDim, s++)});
        ts.push_back({pfx + "mix_a",       {kRank, kStateDim},           make_vec(size_t(kRank) * kStateDim, s++)});
        ts.push_back({pfx + "mix_b",       {kStateDim, kRank},           make_vec(size_t(kStateDim) * kRank, s++)});
        ts.push_back({pfx + "norm.weight", {kStateDim},                  make_vec(kStateDim, s++, 1.0f)});
    }

    for (int i = 0; i < 4; ++i) {
        ts.push_back({"core_steps." + std::to_string(i) + ".q_proj.lora_a", {16, 64}, make_vec(16 * 64, s++)});
        ts.push_back({"core_steps." + std::to_string(i) + ".q_proj.lora_b", {64, 16}, std::vector<float>(64 * 16, 0.0f)});
    }
    return ts;
}

bool write_safetensors(const std::string& path, const std::vector<SyntheticTensor>& tensors) {
    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"alesha-v3\"}";
    uint64_t offset = 0;
    for (const auto& t : tensors) {
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * 4ull;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) { if (i) hdr << ","; hdr << t.shape[i]; }
        hdr << "],\"data_offsets\":[" << offset << "," << (offset + bytes) << "]}";
        offset += bytes;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    for (const auto& t : tensors) {
        ofs.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
    return ofs.good();
}

bool write_text(const std::string& path, const std::string& content) {
    std::ofstream ofs(path);
    if (!ofs.is_open()) return false;
    ofs << content;
    return ofs.good();
}

bool toy_layer_step(int global_layer, int pass_idx, int state_slot, float* R, std::string& /*err*/) {
    const float scale = 0.002f * static_cast<float>((global_layer % 7) + 1);
    const float bias  = 0.0005f * static_cast<float>(state_slot + 1) + 0.0001f * static_cast<float>(pass_idx);
    for (int i = 0; i < kStateDim; ++i) {
        const float x = R[i];
        R[i] = x + scale * std::sin(x + bias) + 0.0001f * static_cast<float>((i + global_layer) % 13 - 6);
    }
    return true;
}

void ref_workspace_entry(const AleshaV3Adapter& ad, const float* s_prev, const float* a,
                         int pass_idx, int total_passes, bool delta_rms_match, SHatMode s_hat_mode,
                         std::vector<float>& out) {
    out.assign(kStateDim, 0.0f);
    const auto& e = ad.entry();
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, ad.config().max_trained_slot());

    std::vector<double> ns(kStateDim), na(kStateDim);
    for (int h = 0; h < kNumStreams; ++h) {
        double ss = 0.0, sa = 0.0;
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            ss += double(s_prev[i]) * double(s_prev[i]);
            sa += double(a[i]) * double(a[i]);
        }
        const double rs = std::sqrt(ss / kHiddenDim + 1e-6);
        const double ra = std::sqrt(sa / kHiddenDim + 1e-6);
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            ns[i] = (double(s_prev[i]) / rs) * double(e.norm_s_weight[i]);
            na[i] = (double(a[i]) / ra) * double(e.norm_a_weight[i]);
        }
    }
    std::vector<double> mid(kRank, 0.0);
    for (int r = 0; r < kRank; ++r) {
        for (int i = 0; i < kStateDim; ++i) {
            mid[r] += ns[i] * double(e.entry_a[size_t(r) * kEntryInDim + i]);
            mid[r] += na[i] * double(e.entry_a[size_t(r) * kEntryInDim + kStateDim + i]);
        }
    }
    std::vector<double> delta(kStateDim, 0.0);
    for (int i = 0; i < kStateDim; ++i) {
        for (int r = 0; r < kRank; ++r) delta[i] += mid[r] * double(e.entry_b[size_t(i) * kRank + r]);
    }
    for (int h = 0; h < kNumStreams; ++h) {
        double sa = 0.0, sns = 0.0, sd = 0.0;
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            sa  += double(a[i]) * double(a[i]);
            sns += ns[i] * ns[i];
            sd  += delta[i] * delta[i];
        }
        const double ra  = std::sqrt(sa / kHiddenDim + 1e-6);
        const double rns = std::sqrt(sns / kHiddenDim + 1e-6);
        const double rd  = std::sqrt(sd / kHiddenDim + 1e-6);
        const double s_sc = (s_hat_mode == SHatMode::RmsMatch) ? (ra / rns) : ra;
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            const double s_hat = ns[i] * s_sc;
            const double gs = double(e.g_state_base[i]) +
                              double(e.g_state_pass[size_t(sl.p_eff) * kStateDim + i]) +
                              double(e.g_state_rem[size_t(sl.r_eff) * kStateDim + i]);
            const double gm = double(e.g_mix_base[i]) +
                              double(e.g_mix_pass[size_t(sl.p_eff) * kStateDim + i]) +
                              double(e.g_mix_rem[size_t(sl.r_eff) * kStateDim + i]);
            const double mixed = double(a[i]) + std::tanh(gs) * (s_hat - double(a[i]));
            out[i] = delta_rms_match ? static_cast<float>(mixed + std::tanh(gm) * (delta[i] * (ra / rd)))
                                     : static_cast<float>(mixed + gm * delta[i]);
        }
    }
}

void ref_cross_pass_mixer(const AleshaV3Adapter& ad, int mixer_idx, const float* x, const float* m_prev,
                          int pass_idx, int total_passes, bool delta_rms_match, std::vector<float>& out) {
    out.assign(kStateDim, 0.0f);
    const auto& mw = ad.mixer(mixer_idx);
    const PassSlot sl = compute_pass_slot(pass_idx, total_passes, ad.config().max_trained_slot());

    std::vector<double> u(kStateDim);
    for (int h = 0; h < kNumStreams; ++h) {
        double sm = 0.0;
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            sm += double(m_prev[i]) * double(m_prev[i]);
        }
        const double rm = std::sqrt(sm / kHiddenDim + 1e-6);
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            u[i] = (double(m_prev[i]) / rm) * double(mw.norm_weight[i]);
        }
    }
    std::vector<double> mid(kRank, 0.0);
    for (int r = 0; r < kRank; ++r) {
        for (int i = 0; i < kStateDim; ++i) mid[r] += u[i] * double(mw.mix_a[size_t(r) * kStateDim + i]);
    }
    std::vector<double> delta(kStateDim, 0.0);
    for (int i = 0; i < kStateDim; ++i) {
        for (int r = 0; r < kRank; ++r) delta[i] += mid[r] * double(mw.mix_b[size_t(i) * kRank + r]);
    }
    for (int h = 0; h < kNumStreams; ++h) {
        double sx = 0.0, sd = 0.0;
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            sx += double(x[i]) * double(x[i]);
            sd += delta[i] * delta[i];
        }
        const double rx = std::sqrt(sx / kHiddenDim + 1e-6);
        const double rd = std::sqrt(sd / kHiddenDim + 1e-6);
        for (int d = 0; d < kHiddenDim; ++d) {
            const int i = h * kHiddenDim + d;
            const double dk = double(mw.delta_kappa[i]) +
                              double(mw.dkappa_pass[size_t(sl.p_eff) * kStateDim + i]) +
                              double(mw.dkappa_rem[size_t(sl.r_eff) * kStateDim + i]);
            const double gm = double(mw.gamma[i]) +
                              double(mw.gamma_pass[size_t(sl.p_eff) * kStateDim + i]) +
                              double(mw.gamma_rem[size_t(sl.r_eff) * kStateDim + i]);
            out[i] = delta_rms_match
                         ? static_cast<float>((1.0 + std::tanh(dk)) * double(x[i]) + std::tanh(gm) * (delta[i] * (rx / rd)))
                         : static_cast<float>((1.0 + dk) * double(x[i]) + gm * delta[i]);
        }
    }
}

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);   \
            return 1;                                                         \
        }                                                                     \
    } while (0)

}  // namespace

int main() {
    const std::string base = "./tmp_alesha_v3_test";
    const std::string valid_st   = base + "_valid.safetensors";
    const std::string valid_json = base + "_valid.json";

    auto tensors = build_valid_alesha_v3_tensors();
    CHECK(write_safetensors(valid_st, tensors), "write valid safetensors");
    CHECK(write_text(valid_json,
                     "{\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true,"
                     "\"max_trained_passes\":3,\"mixer_source\":\"core_exit\",\"loop_cd_omega\":0.0}"),
          "write valid sidecar JSON");

    {
        AleshaV3Adapter ad;
        LoadReport rep;
        std::string err;
        CHECK(ad.load(valid_st, valid_json, err, &rep), ("valid load failed: " + err).c_str());
        CHECK(rep.active_tensors_loaded == 46, "expected 46 active tensors");
        CHECK(rep.zero_lora_b_verified == 4, "expected 4 zero-LoRA lora_b tensors verified");
        CHECK(rep.header_format == "alesha-v3", "expected header format alesha-v3");
        std::printf("[PASS] 1. Valid alesha-v3 safetensors load (46 active + 4 zero-LoRA verified)\n");
    }
    {
        auto missing = tensors;
        missing.erase(missing.begin() + 12);
        const std::string p = base + "_missing.safetensors";
        CHECK(write_safetensors(p, missing), "write missing-tensor safetensors");
        AleshaV3Adapter ad;
        std::string err;
        CHECK(!ad.load(p, valid_json, err), "missing tensor must fail load");
        CHECK(err.find("missing required alesha-v3 tensor") != std::string::npos, "unexpected missing error");
        std::remove(p.c_str());
        std::printf("[PASS] 2. Missing tensor rejected: %s\n", err.c_str());
    }
    {
        auto bad_shape = tensors;
        bad_shape[0].shape = {64, kEntryInDim};
        bad_shape[0].data.resize(64 * kEntryInDim, 0.0f);
        const std::string p = base + "_badshape.safetensors";
        CHECK(write_safetensors(p, bad_shape), "write bad-shape safetensors");
        AleshaV3Adapter ad;
        std::string err;
        CHECK(!ad.load(p, valid_json, err), "wrong shape must fail load");
        CHECK(err.find("shape mismatch") != std::string::npos, "unexpected shape error");
        std::remove(p.c_str());
        std::printf("[PASS] 3. Wrong shape rejected: %s\n", err.c_str());
    }
    {
        auto nonzero_lora = tensors;
        nonzero_lora.back().data[7] = 1e-4f;
        const std::string p = base + "_nonzerolora.safetensors";
        CHECK(write_safetensors(p, nonzero_lora), "write nonzero-lora safetensors");
        AleshaV3Adapter ad;
        std::string err;
        CHECK(!ad.load(p, valid_json, err), "non-zero lora_b must fail load");
        CHECK(err.find("zero-LoRA check failed") != std::string::npos, "unexpected lora error");
        std::remove(p.c_str());
        std::printf("[PASS] 4. Non-zero lora_b rejected: %s\n", err.c_str());
    }
    {
        const std::string bad_json = base + "_badomega.json";
        CHECK(write_text(bad_json, "{\"loop_cd_omega\":0.25}"), "write bad omega json");
        AleshaV3Adapter ad;
        std::string err;
        CHECK(!ad.load(valid_st, bad_json, err), "loop_cd_omega != 0 must fail");
        std::remove(bad_json.c_str());

        RuntimeSwitches sw;
        sw.enabled = true;
        sw.loop_passes = 2;
        sw.adapter_path = valid_st;
        AleshaV3LoopRuntime rt;
        CHECK(!rt.init(sw, /*mtp_enabled=*/true, err), "MTP + T=2 must be mutually exclusive");
        CHECK(err.find("mutually exclusive with MTP") != std::string::npos, "unexpected MTP error");
        std::printf("[PASS] 5. loop_cd_omega!=0 rejected & MTP mutual exclusion enforced\n");
    }

    const std::vector<float> R_init = make_vec(kStateDim, 777, 0.25f);
    std::vector<float> R_stock = R_init;
    {
        std::string err;
        for (int l = 0; l < kNumLayers; ++l) CHECK(toy_layer_step(l, 0, l, R_stock.data(), err), "stock step");

        RuntimeSwitches sw_off;
        AleshaV3LoopRuntime rt_off;
        CHECK(rt_off.init(sw_off, true, err), "OFF + MTP allowed");
        std::vector<float> R_off = R_init;
        CHECK(rt_off.execute_40_layers(R_off.data(), toy_layer_step, err), "OFF execute");
        CHECK(std::memcmp(R_off.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "OFF byte-identical");

        RuntimeSwitches sw_t1;
        sw_t1.enabled = true;
        sw_t1.loop_passes = 1;
        sw_t1.adapter_path = valid_st;
        AleshaV3LoopRuntime rt_t1;
        CHECK(rt_t1.init(sw_t1, false, err), "ON T=1 init");
        std::vector<float> R_t1 = R_init;
        CHECK(rt_t1.execute_40_layers(R_t1.data(), toy_layer_step, err), "T=1 execute");
        CHECK(std::memcmp(R_t1.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "T=1 byte-identical");
        std::printf("[PASS] 6. OFF and T=1 byte-identical to stock (memcmp == 0 across all 8192 floats)\n");
    }
    {
        AleshaV3Adapter ad;
        std::string err;
        CHECK(ad.load(valid_st, valid_json, err), "reload for math parity");
        const std::vector<float> a_vec = make_vec(kStateDim, 2026, 0.1f);
        const std::vector<float> s_vec = make_vec(kStateDim, 3037, -0.1f);
        std::vector<float> got(kStateDim), ref;
        for (bool drm : {true, false}) {
            for (SHatMode shm : {SHatMode::RmsMatch, SHatMode::MulRefRms}) {
                ad.mutable_config().delta_rms_match = drm;
                ad.mutable_config().s_hat_mode = shm;
                ad.apply_workspace_entry(s_vec.data(), a_vec.data(), 1, 3, got.data());
                ref_workspace_entry(ad, s_vec.data(), a_vec.data(), 1, 3, drm, shm, ref);
                float max_err = 0.0f;
                for (int i = 0; i < kStateDim; ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
                CHECK(max_err < 1e-5f, "HCWorkspaceEntry parity exceeded 1e-5");
            }
        }
        std::printf("[PASS] 7. HCWorkspaceEntry FP32 parity verified (<1e-5)\n");
    }
    {
        RuntimeSwitches sw;
        sw.enabled = true;
        sw.loop_passes = 2;
        sw.adapter_path = valid_st;
        AleshaV3LoopRuntime rt;
        std::string err;
        CHECK(rt.init(sw, false, err), "init T=2");

        int calls_t2 = 0;
        std::vector<float> R_t2 = R_init;
        auto rec_t2 = [&](int l, int p, int slot, float* R, std::string& e) {
            ++calls_t2;
            return toy_layer_step(l, p, slot, R, e);
        };
        CHECK(rt.execute_40_layers(R_t2.data(), rec_t2, err), "T=2 exec");
        CHECK(calls_t2 == 56, "T=2 must execute 56 layer steps");

        CHECK(rt.set_passes(3, false, err), "runtime switch T=3");
        int calls_t3 = 0;
        std::vector<float> R_t3 = R_init;
        auto rec_t3 = [&](int l, int p, int slot, float* R, std::string& e) {
            ++calls_t3;
            return toy_layer_step(l, p, slot, R, e);
        };
        CHECK(rt.execute_40_layers(R_t3.data(), rec_t3, err), "T=3 exec");
        CHECK(calls_t3 == 72, "T=3 must execute 72 layer steps");

        CHECK(rt.set_passes(1, false, err), "runtime switch T=1");
        std::vector<float> R_back = R_init;
        CHECK(rt.execute_40_layers(R_back.data(), toy_layer_step, err), "T=1 after switch");
        CHECK(std::memcmp(R_back.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "restore byte-identity");
        std::printf("[PASS] 8. T=2 (56 steps) & T=3 (72 steps) smoke test + runtime 1<->2<->3 switch verified\n");
    }
    {
        AleshaV3Adapter ad;
        std::string err;
        CHECK(ad.load(valid_st, valid_json, err), "reload for mixer parity");
        const std::vector<float> x_vec = make_vec(kStateDim, 4049, 0.05f);
        const std::vector<float> m_vec = make_vec(kStateDim, 5051, -0.08f);
        std::vector<float> got(kStateDim), ref;
        for (int m = 0; m < kNumMixers; ++m) {
            for (bool drm : {true, false}) {
                ad.mutable_config().delta_rms_match = drm;
                ad.apply_cross_pass_mixer(m, x_vec.data(), m_vec.data(), 2, 3, got.data());
                ref_cross_pass_mixer(ad, m, x_vec.data(), m_vec.data(), 2, 3, drm, ref);
                float max_err = 0.0f;
                for (int i = 0; i < kStateDim; ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
                CHECK(max_err < 1e-5f, "HCCrossPassMixer parity exceeded 1e-5");
            }
        }
        std::printf("[PASS] 9. HCCrossPassMixer FP32 parity verified (<1e-5) across all 4 layers (L15,19,23,27)\n");
    }
    {
        const size_t w_bytes = strata::kernels::alesha_v3_gpu_weight_bytes();
        const size_t s_bytes = strata::kernels::alesha_v3_gpu_scratch_bytes();
        CHECK((w_bytes % 256u) == 0u && (s_bytes % 256u) == 0u, "256B alignment");
        CHECK(s_bytes == 164352u, "scratch bytes");
        std::printf("[PASS] 10. GPU VRAM arena verified: weights=%.2f MiB, scratch=%.1f KiB\n",
                    double(w_bytes) / (1024.0 * 1024.0), double(s_bytes) / 1024.0);
    }
    {
        constexpr int kSeq = 4;
        std::vector<float> R_batch(size_t(kSeq) * kStateDim);
        for (int tok = 0; tok < kSeq; ++tok) {
            auto tv = make_vec(kStateDim, 9000u + uint32_t(tok * 100), 0.1f * float(tok + 1));
            std::memcpy(R_batch.data() + size_t(tok) * kStateDim, tv.data(), kStateDim * sizeof(float));
        }
        auto batched_step = [](int l, int p, int slot, int n_tok, float* R_all, std::string& e) {
            for (int tok = 0; tok < n_tok; ++tok) {
                if (!toy_layer_step(l, p, slot, R_all + size_t(tok) * kStateDim, e)) return false;
            }
            return true;
        };
        RuntimeSwitches sw;
        sw.enabled = true;
        sw.loop_passes = 3;
        sw.adapter_path = valid_st;
        AleshaV3LoopRuntime rt;
        std::string err;
        CHECK(rt.init(sw, false, err), "init batched T=3");
        std::vector<float> R_got = R_batch;
        CHECK(rt.execute_40_layers_batched(kSeq, R_got.data(), batched_step, err), "batched T=3 exec");
        for (int tok = 0; tok < kSeq; ++tok) {
            std::vector<float> R_single(R_batch.begin() + size_t(tok) * kStateDim,
                                        R_batch.begin() + size_t(tok + 1) * kStateDim);
            CHECK(rt.execute_40_layers(R_single.data(), toy_layer_step, err), "single T=3 ref");
            CHECK(std::memcmp(R_got.data() + size_t(tok) * kStateDim, R_single.data(), kStateDim * sizeof(float)) == 0,
                  "batched prefill must match single-token decode byte-for-byte");
        }
        std::printf("[PASS] 11. Batched prefill [4, 8192] matches single-token T=3 byte-for-byte\n");
    }
    {
        const auto lay = AleshaV3StateLayout::for_max_passes(3);
        CHECK(lay.total_gdn_slots == 54 && lay.total_qsa_pools == 18, "54 GDN + 18 QSA pools");
        CHECK(lay.qsa_pool(15, 0) == 3 && lay.qsa_pool(15, 1) == 10 && lay.qsa_pool(15, 2) == 14, "L15 QSA pools");
        CHECK(lay.qsa_pool(27, 0) == 6 && lay.qsa_pool(27, 1) == 13 && lay.qsa_pool(27, 2) == 17, "L27 QSA pools");
        CHECK(lay.gdn_slot(12, 0) == 9 && lay.gdn_slot(12, 1) == 30 && lay.gdn_slot(12, 2) == 42, "L12 GDN slots");
        std::printf("[PASS] 12. Multi-pass state layout verified (T=3: 54 GDN slots + 18 QSA pools)\n");
    }
    {
        const char* argv_ok[] = {"strata-generate", "--alesha-v3-adapter", valid_st.c_str(), "--alesha-v3-passes", "3", "--alesha-v3-delta-rms-match", "1"};
        RuntimeSwitches sw;
        bool mtp = false;
        std::string err;
        CHECK(parse_cli_args(7, argv_ok, sw, mtp, err), "CLI ok");
        CHECK(sw.enabled && sw.loop_passes == 3 && sw.delta_rms_override == 1 && !mtp, "CLI ok values");

        const char* argv_bad[] = {"strata-generate", "--alesha-v3-adapter", valid_st.c_str(), "--alesha-v3-passes", "2", "--mtp", "MTP.strata"};
        RuntimeSwitches sw2;
        bool mtp2 = false;
        CHECK(!parse_cli_args(7, argv_bad, sw2, mtp2, err), "CLI --mtp + T=2 must fail");
        CHECK(err.find("mutually exclusive with MTP") != std::string::npos, "CLI MTP error");
        std::printf("[PASS] 13. CLI arg parser & --mtp mutual exclusion verified\n");
    }

    std::remove(valid_st.c_str());
    std::remove(valid_json.c_str());
    std::printf("ALL ALESHA-V3 ENGINE SELF-TESTS PASSED.\n");
    return 0;
}
