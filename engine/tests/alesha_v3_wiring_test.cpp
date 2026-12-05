#include "strata/core/alesha_v3_loop.hpp"
#include "strata/kernels/alesha_v3_kernels.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace strata::loop::alesha_v3;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__);   \
            return 1;                                                         \
        }                                                                     \
    } while (0)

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

bool write_fixture(const std::string& st_path, const std::string& json_path) {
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

    std::ostringstream hdr;
    hdr << "{\"__metadata__\":{\"format\":\"alesha-v3\"}";
    uint64_t off = 0;
    for (const auto& t : ts) {
        const uint64_t bytes = static_cast<uint64_t>(t.data.size()) * 4ull;
        hdr << ",\"" << t.name << "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t i = 0; i < t.shape.size(); ++i) { if (i) hdr << ","; hdr << t.shape[i]; }
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes) << "]}";
        off += bytes;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = static_cast<uint64_t>(hdr_str.size());

    std::ofstream ofs(st_path, std::ios::binary);
    if (!ofs.is_open()) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr_len), 8);
    ofs.write(hdr_str.data(), static_cast<std::streamsize>(hdr_len));
    for (const auto& t : ts) {
        ofs.write(reinterpret_cast<const char*>(t.data.data()),
                  static_cast<std::streamsize>(t.data.size() * sizeof(float)));
    }
    std::ofstream jfs(json_path);
    jfs << "{\"s_hat_mode\":\"rms_match\",\"delta_rms_match\":true,"
           "\"max_trained_passes\":3,\"mixer_source\":\"core_exit\",\"loop_cd_omega\":0.0}";
    return ofs.good() && jfs.good();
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

int test_a_firing_counter_and_layer_range(const std::string& st_path) {
    const std::vector<float> R_init = make_vec(kStateDim, 1001, 0.2f);
    for (int T : {2, 3}) {
        RuntimeSwitches sw;
        sw.enabled      = true;
        sw.loop_passes  = T;
        sw.adapter_path = st_path;

        AleshaV3LoopRuntime rt;
        std::string err;
        CHECK(rt.init(sw, /*mtp_enabled=*/false, err), "init T=2/3 failed");
        CHECK(rt.is_active(), "T>1 must be active");
        rt.reset_firing_counters();

        std::array<int, kNumLayers> per_layer_count{};
        std::vector<std::pair<int, int>> extra_pass_trace;

        constexpr int kTokens = 3;
        for (int tok = 0; tok < kTokens; ++tok) {
            std::vector<float> R = R_init;
            per_layer_count.fill(0);
            extra_pass_trace.clear();

            auto trace_step = [&](int l, int pass, int slot, float* buf, std::string& e) -> bool {
                if (l < 0 || l >= kNumLayers) { e = "layer out of range"; return false; }
                per_layer_count[l]++;
                if (pass > 0) {
                    if (l < kCoreStartLayer || l >= kCoreEndLayer) { e = "extra pass outside L12..27"; return false; }
                    if (slot != state_slot_for(l, pass)) { e = "unexpected state slot"; return false; }
                    extra_pass_trace.push_back({l, pass});
                } else {
                    if (slot != l) { e = "pass 0 must use stock layer slot"; return false; }
                }
                return toy_layer_step(l, pass, slot, buf, e);
            };

            CHECK(rt.execute_40_layers(R.data(), trace_step, err), "execute_40_layers T=2/3");
            for (int l = 0; l < kNumLayers; ++l) {
                const int want = (l >= kCoreStartLayer && l < kCoreEndLayer) ? T : 1;
                CHECK(per_layer_count[l] == want, "per-layer execution count mismatch");
            }
            CHECK(static_cast<int>(extra_pass_trace.size()) == kCoreNumLayers * (T - 1),
                  "extra pass step count mismatch");
            std::vector<float> R_stock = R_init;
            for (int l = 0; l < kNumLayers; ++l) CHECK(toy_layer_step(l, 0, l, R_stock.data(), err), "stock");
            CHECK(std::memcmp(R.data(), R_stock.data(), kStateDim * sizeof(float)) != 0,
                  "active T>1 run must differ from stock output");
        }

        const auto c = rt.firing_counters();
        CHECK(c.tokens_fired == static_cast<uint64_t>(kTokens), "tokens_fired mismatch");
        CHECK(c.entry_calls == static_cast<uint64_t>(kTokens * (T - 1)), "entry_calls mismatch");
        CHECK(c.mixer_calls == static_cast<uint64_t>(kTokens * kNumMixers * (T - 1)), "mixer_calls mismatch");
        CHECK(c.extra_core_layers == static_cast<uint64_t>(kTokens * kCoreNumLayers * (T - 1)),
              "extra_core_layers mismatch");

        const std::string log_line = rt.format_firing_log();
        CHECK(log_line.find("[alesha-v3]") == 0, "log prefix must start with [alesha-v3]");
        CHECK(log_line.find("L12..27") != std::string::npos, "log line must name L12..27");
        CHECK(log_line.find("tokens_fired=3") != std::string::npos, "log line must report tokens_fired");
    }
    std::printf("[PASS] (a) Firing counters & exact L12..27 range verified for T=2 and T=3\n");
    return 0;
}

int test_b_off_and_t1_zero_fires_byte_identical(const std::string& st_path) {
    const std::vector<float> R_init = make_vec(kStateDim, 2002, -0.15f);
    std::string err;
    std::vector<float> R_stock = R_init;
    for (int l = 0; l < kNumLayers; ++l) CHECK(toy_layer_step(l, 0, l, R_stock.data(), err), "stock");

    {
        RuntimeSwitches sw_off;
        AleshaV3LoopRuntime rt_off;
        CHECK(rt_off.init(sw_off, /*mtp_enabled=*/true, err), "OFF init");
        CHECK(!rt_off.is_active(), "OFF must not be active");
        std::vector<float> R_off = R_init;
        CHECK(rt_off.execute_40_layers(R_off.data(), toy_layer_step, err), "OFF exec");
        CHECK(std::memcmp(R_off.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "OFF byte-identical");
        CHECK(rt_off.firing_counters().tokens_fired == 0, "OFF firing count must be 0");
    }

    {
        RuntimeSwitches sw_t1;
        sw_t1.enabled      = true;
        sw_t1.loop_passes  = 1;
        sw_t1.adapter_path = st_path;
        AleshaV3LoopRuntime rt_t1;
        CHECK(rt_t1.init(sw_t1, /*mtp_enabled=*/false, err), "T=1 init");
        CHECK(!rt_t1.is_active(), "T=1 must not be active");

        std::vector<float> R_t1 = R_init;
        CHECK(rt_t1.execute_40_layers(R_t1.data(), toy_layer_step, err), "T=1 exec");
        CHECK(std::memcmp(R_t1.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "T=1 byte-identical");
        CHECK(rt_t1.firing_counters().tokens_fired == 0, "T=1 firing count must be 0");

        CHECK(rt_t1.set_passes(3, false, err), "switch to T=3");
        std::vector<float> R_t3 = R_init;
        CHECK(rt_t1.execute_40_layers(R_t3.data(), toy_layer_step, err), "T=3 exec");
        CHECK(rt_t1.firing_counters().tokens_fired == 1, "expected 1 fire during T=3");

        CHECK(rt_t1.set_passes(1, false, err), "switch back to T=1");
        std::vector<float> R_back = R_init;
        CHECK(rt_t1.execute_40_layers(R_back.data(), toy_layer_step, err), "T=1 after switch");
        CHECK(std::memcmp(R_back.data(), R_stock.data(), kStateDim * sizeof(float)) == 0, "restored byte-identity");
        CHECK(rt_t1.firing_counters().tokens_fired == 1, "T=1 must not increment firing counter");
    }

    std::printf("[PASS] (b) OFF and T=1 have firing count == 0 and byte-identical output\n");
    return 0;
}

int test_c_mtp_loop_mutual_exclusion(const std::string& st_path) {
    std::string err;
    for (int T : {2, 3}) {
        CHECK(!AleshaV3LoopRuntime::check_mtp_exclusivity(true, T, true, err), "guard must reject T>1 + MTP");
        RuntimeSwitches sw;
        sw.enabled      = true;
        sw.loop_passes  = T;
        sw.adapter_path = st_path;
        AleshaV3LoopRuntime rt;
        CHECK(!rt.init(sw, /*mtp_enabled=*/true, err), "init must reject MTP + T>1");
    }
    const char* argv_alias[] = {
        "strata-generate", "--loop-adapter", st_path.c_str(), "--loop-passes", "2", "--mtp", "MTP.strata"
    };
    RuntimeSwitches sw;
    bool mtp_req = false;
    CHECK(!parse_cli_args(7, argv_alias, sw, mtp_req, err), "CLI alias must reject --loop-passes 2 + --mtp");
    CHECK(mtp_req, "mtp_requested must be true");
    std::printf("[PASS] (c) MTP + Loop mutual exclusion & CLI aliases verified\n");
    return 0;
}

int test_d_multi_token_window_scratch_isolation(const std::string& st_path) {
    auto batched_step = [](int l, int p, int slot, int n_tok, float* R_all, std::string& e) {
        for (int tok = 0; tok < n_tok; ++tok) {
            if (!toy_layer_step(l, p, slot, R_all + size_t(tok) * kStateDim, e)) return false;
        }
        return true;
    };

    for (int T : {2, 3}) {
        RuntimeSwitches sw;
        sw.enabled      = true;
        sw.loop_passes  = T;
        sw.adapter_path = st_path;
        AleshaV3LoopRuntime rt;
        std::string err;
        CHECK(rt.init(sw, /*mtp_enabled=*/false, err), "init multi-token T=2/3");

        for (int T_win : {2, 3, 4}) {
            std::vector<float> R_base(size_t(T_win) * kStateDim);
            for (int tok = 0; tok < T_win; ++tok) {
                auto tv = make_vec(kStateDim, 5000u + uint32_t(tok * 313), 0.12f * float(tok + 1));
                std::memcpy(R_base.data() + size_t(tok) * kStateDim, tv.data(), kStateDim * sizeof(float));
            }
            rt.reset_firing_counters();
            std::vector<float> R_got = R_base;
            CHECK(rt.execute_40_layers_batched(T_win, R_got.data(), batched_step, err), "batched exec");
            CHECK(rt.firing_counters().tokens_fired == static_cast<uint64_t>(T_win), "batched tokens_fired");

            for (int tok = 0; tok < T_win; ++tok) {
                std::vector<float> R_ref(R_base.begin() + size_t(tok) * kStateDim,
                                         R_base.begin() + size_t(tok + 1) * kStateDim);
                CHECK(rt.execute_40_layers(R_ref.data(), toy_layer_step, err), "single-token ref");
                CHECK(std::memcmp(R_got.data() + size_t(tok) * kStateDim, R_ref.data(),
                                  kStateDim * sizeof(float)) == 0,
                      "batched token row diverged from single-token reference");
            }
            const size_t s1 = strata::kernels::alesha_v3_gpu_scratch_bytes(1);
            const size_t sn = strata::kernels::alesha_v3_gpu_scratch_bytes(T_win);
            CHECK(s1 == 164352u && sn == static_cast<size_t>(T_win) * s1 && (sn % 256u) == 0u,
                  "multi-token GPU scratch alignment/sizing mismatch");
        }
    }
    std::printf("[PASS] (d) Multi-token window (T_win=2, 3, 4) scratch isolation & parity verified\n");
    return 0;
}

}  // namespace

int main() {
    const std::string st_path   = "./tmp_alesha_v3_wiring_test.safetensors";
    const std::string json_path = "./tmp_alesha_v3_wiring_test.json";
    CHECK(write_fixture(st_path, json_path), "write synthetic fixture");

    int rc = 0;
    if (rc == 0) rc = test_a_firing_counter_and_layer_range(st_path);
    if (rc == 0) rc = test_b_off_and_t1_zero_fires_byte_identical(st_path);
    if (rc == 0) rc = test_c_mtp_loop_mutual_exclusion(st_path);
    if (rc == 0) rc = test_d_multi_token_window_scratch_isolation(st_path);

    std::remove(st_path.c_str());
    std::remove(json_path.c_str());
    if (rc == 0) std::printf("ALL ALESHA-V3 WIRING UNIT TESTS PASSED.\n");
    return rc;
}
