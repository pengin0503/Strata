// pr14_pkg_f2_lmhead_lora_test.cpp
// C++17 unit & Python-cross-validation test for PR #14 Package F2 (`lm_head_lora.hpp`).
#include "strata/kernels/lm_head_lora.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace strata::kernels::lm_head_lora;

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void test_default_off_bit_exact() {
    // Unset env override => strictly disabled, scale defaults to 1.0
    const LmHeadLoraConfig cfg_off = config_from_env("", "");
    check(!cfg_off.enabled, "default config must be disabled when path is empty");
    check(cfg_off.scale == 1.0f, "default scale must be 1.0");

    // Enabled config parsing
    const LmHeadLoraConfig cfg_on = config_from_env("/tmp/test.lhl", "0.75");
    check(cfg_on.enabled, "config must be enabled when path is non-empty");
    check(cfg_on.path == "/tmp/test.lhl", "config path mismatch");
    check(std::fabs(cfg_on.scale - 0.75f) < 1e-6f, "config scale mismatch");

    // Unloaded LoRA or disabled config must produce exact bit-for-bit identical logits (ΔKLD=0)
    LmHeadLora empty_lora;
    std::vector<float> h = {0.25f, -0.5f, 1.0f, 2.0f};
    std::vector<float> logits = {1.234567f, -0.987654f, 0.0f, 3.1415926f};
    const std::vector<float> logits_orig = logits;

    apply_lm_head_lora_cpu(empty_lora, h.data(), logits.data(), 1.0f);
    check(std::memcmp(logits.data(), logits_orig.data(), logits.size() * sizeof(float)) == 0,
          "unloaded LoRA must not modify logits (bit-exact ΔKLD=0)");

    apply_lm_head_lora_cpu(cfg_off, empty_lora, h.data(), logits.data());
    check(std::memcmp(logits.data(), logits_orig.data(), logits.size() * sizeof(float)) == 0,
          "disabled config must not modify logits (bit-exact ΔKLD=0)");

    std::cout << "[PASS] test_default_off_bit_exact (ΔKLD=0)\n";
}

void test_qwen4_footprint_and_macs() {
    // LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA: rank=29, n_embd=2048, n_vocab=248320, FP16
    const LmHeadLoraFootprint fp16 = compute_footprint(29u, 2048u, 248320u, LhlDtype::F16);
    check(fp16.stage1_macs == 59392ULL, "stage1 MACs must be 29 * 2048 = 59,392");
    check(fp16.stage2_macs == 7201280ULL, "stage2 MACs must be 248,320 * 29 = 7,201,280");
    check(fp16.payload_bytes == 14521344ULL, "FP16 payload bytes must be 14,521,344");
    check(fp16.payload_mib >= 13.84 && fp16.payload_mib <= 13.86,
          "FP16 payload MiB must be ~13.85 MiB");

    const LmHeadLoraFootprint fp32 = compute_footprint(29u, 2048u, 248320u, LhlDtype::F32);
    check(fp32.payload_bytes == fp16.payload_bytes * 2ULL, "FP32 payload must be 2x FP16");

    std::printf(
        "[PASS] test_qwen4_footprint_and_macs (payload=%.4f MiB, file=%.4f MiB, "
        "stage1_macs=%llu, stage2_macs=%llu)\n",
        fp16.payload_mib,
        fp16.file_mib,
        static_cast<unsigned long long>(fp16.stage1_macs),
        static_cast<unsigned long long>(fp16.stage2_macs));
}

void test_f16_bit_conversions() {
    const float vals[] = {0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.125f, 3.5f, 65504.0f, 1e-5f};
    for (float v : vals) {
        const uint16_t bits = f16_bits_from_f32(v);
        const float back = f32_from_f16_bits(bits);
        const float tol = (std::fabs(v) > 1.0f) ? (std::fabs(v) * 1e-3f) : 1e-5f;
        check(std::fabs(back - v) <= tol, "f16 roundtrip accuracy check failed");
    }
    // Overflow saturates to +/-inf, not NaN
    const float ovf = f32_from_f16_bits(f16_bits_from_f32(1e30f));
    check(std::isinf(ovf) && ovf > 0.0f, "f16 overflow must saturate to +inf");
    std::cout << "[PASS] test_f16_bit_conversions\n";
}

void test_loader_error_handling() {
    LmHeadLora lora;
    std::string err;

    // Too small
    const uint8_t tiny[4] = {'L', 'H', 'L', 'R'};
    check(!lora.load_from_memory(tiny, sizeof(tiny), &err), "tiny buffer must fail");

    // Bad magic
    LhlHeader bad_magic;
    std::memcpy(bad_magic.magic, "NOPE", 4);
    bad_magic.rank = 1;
    bad_magic.n_embd = 2;
    bad_magic.n_vocab = 2;
    bad_magic.alpha = 1.0f;
    bad_magic.dtype = static_cast<uint32_t>(LhlDtype::F32);
    check(!lora.load_from_memory(reinterpret_cast<const uint8_t*>(&bad_magic), sizeof(bad_magic),
                                 &err),
          "bad magic must fail");

    // Bad version
    LhlHeader bad_ver;
    bad_ver.version = 99u;
    bad_ver.rank = 1;
    bad_ver.n_embd = 2;
    bad_ver.n_vocab = 2;
    bad_ver.alpha = 1.0f;
    bad_ver.dtype = static_cast<uint32_t>(LhlDtype::F32);
    check(!lora.load_from_memory(reinterpret_cast<const uint8_t*>(&bad_ver), sizeof(bad_ver),
                                 &err),
          "bad version must fail");

    std::cout << "[PASS] test_loader_error_handling\n";
}

void test_python_cross_validation_and_mtp_batch(const std::string& fixture_dir) {
    const std::string io_path = fixture_dir + "/fixture_io.bin";
    std::ifstream ifs(io_path, std::ios::binary);
    check(ifs.is_open(), "failed to open fixture_io.bin");
    if (!ifs.is_open()) return;

    uint32_t n_embd = 0, n_vocab = 0;
    float scale = 1.0f;
    ifs.read(reinterpret_cast<char*>(&n_embd), sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(&n_vocab), sizeof(uint32_t));
    ifs.read(reinterpret_cast<char*>(&scale), sizeof(float));

    std::vector<float> h(n_embd);
    std::vector<float> base_logits(n_vocab);
    std::vector<float> ref_logits(n_vocab);
    ifs.read(reinterpret_cast<char*>(h.data()), static_cast<std::streamsize>(n_embd * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(base_logits.data()),
             static_cast<std::streamsize>(n_vocab * sizeof(float)));
    ifs.read(reinterpret_cast<char*>(ref_logits.data()),
             static_cast<std::streamsize>(n_vocab * sizeof(float)));
    check(static_cast<bool>(ifs), "failed reading fixture_io.bin payload");

    auto run_case = [&](const std::string& filename, float max_tol, const char* label) {
        LmHeadLora lora;
        std::string err;
        const bool ok = lora.load_from_file(fixture_dir + "/" + filename, &err);
        if (!ok) {
            std::cerr << "[FAIL] load " << filename << ": " << err << "\n";
            ++g_failures;
            return;
        }
        check(lora.n_embd == n_embd && lora.n_vocab == n_vocab, "fixture dimensions mismatch");

        // Scale = 0.0 must be bit-exact no-op even when loaded
        std::vector<float> logits_zero = base_logits;
        apply_lm_head_lora_cpu(lora, h.data(), logits_zero.data(), 0.0f);
        check(std::memcmp(logits_zero.data(), base_logits.data(),
                          base_logits.size() * sizeof(float)) == 0,
              "scale=0 must be bit-exact no-op");

        // Active LoRA comparison vs Python FP32 reference
        std::vector<float> logits = base_logits;
        apply_lm_head_lora_cpu(lora, h.data(), logits.data(), scale);

        float max_abs_diff = 0.0f;
        for (uint32_t v = 0; v < n_vocab; ++v) {
            const float diff = std::fabs(logits[v] - ref_logits[v]);
            if (diff > max_abs_diff) max_abs_diff = diff;
        }
        std::printf("[PASS] cross-val %-22s max_abs_diff=%.3e (tol=%.1e)\n", label, max_abs_diff,
                    max_tol);
        check(max_abs_diff < max_tol, "cross-validation max_abs_diff exceeded tolerance");

        // MTP shared output.weight batch check (4 tokens: 1 main + 3 MTP draft heads)
        constexpr uint32_t kTokens = 4u;
        std::vector<float> h_batch(kTokens * n_embd);
        std::vector<float> logits_batch(kTokens * n_vocab);
        for (uint32_t t = 0; t < kTokens; ++t) {
            for (uint32_t i = 0; i < n_embd; ++i) {
                h_batch[t * n_embd + i] = h[i] * (1.0f + 0.1f * static_cast<float>(t));
            }
            std::memcpy(logits_batch.data() + t * n_vocab, base_logits.data(),
                        n_vocab * sizeof(float));
        }
        apply_lm_head_lora_cpu_batch(lora, h_batch.data(), logits_batch.data(), kTokens, scale);

        for (uint32_t t = 0; t < kTokens; ++t) {
            std::vector<float> single = base_logits;
            apply_lm_head_lora_cpu(lora, h_batch.data() + t * n_embd, single.data(), scale);
            check(std::memcmp(single.data(), logits_batch.data() + t * n_vocab,
                              n_vocab * sizeof(float)) == 0,
                  "MTP batch output must match single-token call bit-for-bit");
        }
    };

    run_case("lora_fp32.lhl", 1e-6f, "safetensors->FP32");
    run_case("lora_fp16.lhl", 1e-3f, "safetensors->FP16");
    run_case("lora_from_gguf_fp16.lhl", 1e-3f, "gguf->FP16");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <fixture_dir>\n";
        return 2;
    }
    test_default_off_bit_exact();
    test_qwen4_footprint_and_macs();
    test_f16_bit_conversions();
    test_loader_error_handling();
    test_python_cross_validation_and_mtp_batch(argv[1]);

    if (g_failures > 0) {
        std::cerr << "[FAIL] " << g_failures << " check(s) failed.\n";
        return 1;
    }
    std::cout << "[ALL PASS] pr14_pkg_f2_lmhead_lora_test completed with 0 failures.\n";
    return 0;
}
