#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "strata/core/v8_multimodel_geometry.hpp"

using namespace strata::core::v8;

static bool approx_eq(double a, double b, double eps = 0.05) {
    return std::fabs(a - b) <= eps;
}

int main() {
    // 1. Default opt-in must be OFF
    assert(!multimodel_v8_enabled());

    // 2. Qwen4-27B Dense KV math (16 QSA layers, 4 KV heads, head_dim=256)
    const auto q27 = get_model_profile(ModelProfileId::QWEN4_27B_DENSE);
    assert(q27.ffn.is_dense());
    assert(q27.ffn.safe_split_k_slots() == 48);  // Strata #4843 guard: max(0+1, 48)
    assert(approx_eq(q27.total_kv_gib(131072, KvQuantFormat::FP16), 8.00, 0.01));
    assert(approx_eq(q27.total_kv_gib(131072, KvQuantFormat::INT4_Q4_0), 2.25, 0.01));
    assert(approx_eq(q27.total_kv_gib(131072, KvQuantFormat::OCTAVE_K3V3_COMPACT), 1.531, 0.02));
    assert(approx_eq(q27.total_kv_gib(262144, KvQuantFormat::OCTAVE_K3V3_COMPACT), 3.063, 0.02));
    assert(approx_eq(q27.total_kv_gib(524288, KvQuantFormat::OCTAVE_K3V3_COMPACT), 6.125, 0.02));

    // Verify NariQ 3.0 bpw (9.43 GiB) + Octave k3v3 (3.38 GiB) + overhead (0.85 GiB) fits 14.50 GiB @ 256K
    const double q27_256k_total = 9.43 + q27.total_kv_gib(262144, KvQuantFormat::OCTAVE_K3V3)
                                + q27.gdn_state_gib + q27.runtime_scratch_gib;
    assert(q27_256k_total < Rx7800XtHardwareLimits::kSafeHipCapGib);

    // 3. Qwen4-4B standalone & co-resident math
    const auto q4 = get_model_profile(ModelProfileId::QWEN4_4B);
    assert(approx_eq(q4.total_kv_gib(131072, KvQuantFormat::FP16), 4.00, 0.01));
    assert(approx_eq(q4.total_kv_gib(262144, KvQuantFormat::Q8_0), 4.25, 0.01));
    assert(approx_eq(q4.total_kv_gib(524288, KvQuantFormat::Q8_0), 8.50, 0.01));

    // 4. Qwen4-35B-A3B & Flash-Next PLE NGQ2 compression math
    auto q35 = get_model_profile(ModelProfileId::QWEN4_35B_A3B);
    assert(approx_eq(q35.ple.ram_gib(), 9.546, 0.1));  // 20.5B * 4 bits in GiB
    q35.ple.bits_per_param = 2.10;                     // NGQ2 2-bit CP/Trellis
    assert(approx_eq(q35.ple.ram_gib(), 5.012, 0.1));  // ~5.01 GiB!

    const auto qflash = get_model_profile(ModelProfileId::QWEN4_FLASH_NEXT_125B);
    assert(approx_eq(qflash.ple.ram_gib(), 12.517, 0.1));  // 51.2B * 2.10 bpp -> ~12.52 GiB

    // 5. Gemma 4 K=V halving, SWA ring-buffer cap, and final_logit_softcapping = 30.0
    const auto g12 = get_model_profile(ModelProfileId::GEMMA4_12B_UNIFIED);
    assert(g12.global_kv.k_eq_v);
    assert(g12.logit_op.final_logit_softcapping == 30.0f);
    assert(g12.total_kv_gib(262144, KvQuantFormat::Q8_0) < 1.50);

    std::vector<float> logits = {0.0f, 30.0f, -60.0f, 300.0f};
    g12.logit_op.apply_inplace(logits.data(), logits.size());
    assert(approx_eq(logits[0], 0.0, 1e-5));
    assert(approx_eq(logits[1], 30.0 * std::tanh(1.0), 1e-4));
    assert(approx_eq(logits[2], 30.0 * std::tanh(-2.0), 1e-4));
    assert(logits[3] <= 30.0f && logits[3] > 29.99f);

    // Gemma 4 E4B PLE floor check (>= 5 bits even if caller requests 2 bits)
    auto ge4 = get_model_profile(ModelProfileId::GEMMA4_E4B);
    ge4.ple.bits_per_param = 2.0;
    assert(ge4.ple.ram_gib() > 1.5);

    // 6. gfx1101 kernel guardrails & <1s VMM swap
    Gfx1101KernelPlan kplan{};
    assert(kplan.folded_verify_tokens_per_tile() == 2);
    assert(!Gfx1101KernelPlan::is_quant_recommended_on_gfx1101("FP8"));
    assert(Gfx1101KernelPlan::is_quant_recommended_on_gfx1101("Q8_0"));
    assert(MultiModelProfile::estimate_vmm_swap_seconds(5.5) < 0.30);

    std::cout << "v8_multimodel_geometry_test: ALL PASSED\n";
    return 0;
}
