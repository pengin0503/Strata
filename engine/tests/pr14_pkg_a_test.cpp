// pr14_pkg_a_test.cpp - C++17 unit tests for PR #14 Package A:
//   (1) Qwen4 native 1M RoPE orig_ctx resolution & YaRN warning suppression (q4_lite / 1M context)
//   (2) Opt-in STRATA_NATIVE_ROPE_AUTO=1 analytic RoPE auto-enable & 256 MiB table savings (Delta KLD = 0)
//   (3) Opt-in STRATA_SAM_CASCADE=1 (SamLookupSource + CascadeRouter + SamCascadeHelper)
//   (4) Opt-in STRATA_ADAPTIVE_SPEC_LEN=1 (UnbiasedAdaptiveSpecController + AdaptiveSpecHelper)

#include "strata/kernels/rope_scaling.hpp"
#include "strata/spec/draft_source.hpp"
#include "strata/spec/sam_drafter.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

int g_fails = 0;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);              \
            ++g_fails;                                                                        \
        }                                                                                     \
    } while (0)

int sim_accept(std::mt19937& rng, int k, float p) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    int a = 0;
    for (int i = 0; i < k; ++i) {
        if (u(rng) < p) ++a;
        else break;
    }
    return a;
}

void test_qwen4_native_1m_rope_orig_ctx() {
    using namespace strata::kernels;

    // 1. q4_lite defaults to native 1M (1048576) when CLI and GGUF orig_ctx/context_length are absent
    const double q4_orig = resolve_rope_orig_ctx(0.0, 0.0, 0.0, "q4_lite");
    CHECK(q4_orig == 1048576.0);
    CHECK(!should_warn_unscaled_context(262144, q4_orig, RopeScalingType::None));
    CHECK(!should_warn_unscaled_context(524288, q4_orig, RopeScalingType::None));
    CHECK(!should_warn_unscaled_context(1048576, q4_orig, RopeScalingType::None));
    CHECK(should_warn_unscaled_context(1048577, q4_orig, RopeScalingType::None));

    // 2. Non-q4_lite (e.g. flash_next) keeps legacy 262144 default when GGUF omits context_length
    const double fn_orig = resolve_rope_orig_ctx(0.0, 0.0, 0.0, "flash_next");
    CHECK(fn_orig == 262144.0);
    CHECK(!should_warn_unscaled_context(262144, fn_orig, RopeScalingType::None));
    CHECK(should_warn_unscaled_context(524288, fn_orig, RopeScalingType::None));

    // 3. GGUF <arch>.context_length = 1048576 suppresses spurious 262144 warning on any geometry
    const double gguf_1m = resolve_rope_orig_ctx(0.0, 0.0, 1048576.0, "flash_next");
    CHECK(gguf_1m == 1048576.0);
    CHECK(!should_warn_unscaled_context(1048576, gguf_1m, RopeScalingType::None));

    // 4. Precedence: CLI --yarn-orig-ctx > GGUF rope.scaling.original_context_length > GGUF context_length > geometry
    CHECK(resolve_rope_orig_ctx(131072.0, 262144.0, 1048576.0, "q4_lite") == 131072.0);
    CHECK(resolve_rope_orig_ctx(0.0, 262144.0, 1048576.0, "q4_lite") == 262144.0);
    CHECK(!should_warn_unscaled_context(2097152, 1048576.0, RopeScalingType::YaRN));

    // 5. Delta KLD = 0 contract: RopeScalingType::None yields identity kernel_args regardless of orig_ctx
    RopeScaling sc{};
    sc.type = RopeScalingType::None;
    sc.orig_ctx = 1048576.0;
    const RopeKernelArgs args = sc.kernel_args(64);
    CHECK(args.freq_scale == 1.0f);
    CHECK(args.ext_factor == 0.0f);
    CHECK(args.attn_factor == 1.0f);
    CHECK(rope_scaling_invalid(sc) == nullptr);
}

void test_native_rope_auto_opt_in_and_vram() {
    using namespace strata::kernels;

    // Default OFF when env is unset
    unsetenv("STRATA_NATIVE_ROPE_AUTO");
    CHECK(!native_rope_auto_env_enabled());
    CHECK(!native_rope_auto_env_enabled("0"));
    CHECK(!native_rope_auto_env_enabled(""));
    CHECK(!native_rope_auto_env_enabled("true"));
    CHECK(native_rope_auto_env_enabled("1"));

    // Threshold: max_context >= 524288
    CHECK(!should_auto_enable_native_rope(1048576, false, false));
    CHECK(!should_auto_enable_native_rope(524287, false, true));
    CHECK(should_auto_enable_native_rope(524288, false, true));
    CHECK(should_auto_enable_native_rope(1048576, false, true));
    CHECK(should_auto_enable_native_rope(4096, true, false));  // explicit --native-rope stays ON

    // Exact VRAM savings: 1,048,576 * 32 pairs * 2 (cos+sin) * 4 bytes = 268,435,456 bytes = 256 MiB
    CHECK(rope_table_vram_bytes(1048576, 64) == 256ULL * 1024ULL * 1024ULL);
    CHECK(rope_table_vram_bytes(524288, 64) == 128ULL * 1024ULL * 1024ULL);
    CHECK(rope_table_vram_bytes(0, 64) == 0ULL);

    // Safe table-skip gating: opt-in only, requires analytic rope + indexer, text-only, no STRATA_ROPE_TABLE
    CHECK(!should_skip_rope_table_alloc(true, true, false, false, false));   // default OFF
    CHECK(!should_skip_rope_table_alloc(false, true, false, false, true));   // native_rope OFF
    CHECK(!should_skip_rope_table_alloc(true, false, false, false, true));   // native_indexer OFF
    CHECK(!should_skip_rope_table_alloc(true, true, true, false, true));     // vision/mrope active
    CHECK(!should_skip_rope_table_alloc(true, true, false, true, true));     // STRATA_ROPE_TABLE=1
    CHECK(should_skip_rope_table_alloc(true, true, false, false, true));     // safe to skip 256 MiB

    // Analytic RoPE numerical parity (Delta KLD = 0)
    float c = 0.0f, s = 0.0f;
    const float theta = 123.456f;
    rope_scaled_angle(theta, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0, c, s);
    CHECK(std::fabs(c - std::cos(theta)) < 1e-6f);
    CHECK(std::fabs(s - std::sin(theta)) < 1e-6f);

    setenv("STRATA_NATIVE_ROPE_AUTO", "1", 1);
    CHECK(native_rope_auto_env_enabled());
    unsetenv("STRATA_NATIVE_ROPE_AUTO");
}

void test_sam_cascade_opt_in_and_wiring() {
    using namespace strata::spec;

    // Default OFF
    unsetenv("STRATA_SAM_CASCADE");
    CHECK(!sam_cascade_env_enabled());
    CHECK(!sam_cascade_env_enabled("0"));
    CHECK(sam_cascade_env_enabled("1"));

    // Disabled helper must be completely inert
    {
        SamCascadeHelper off_helper(false);
        const std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 7, 8, 9, 99, 1, 2, 3, 4, 5, 6};
        off_helper.append_tokens(seq.data(), seq.size());
        int32_t out[4] = {};
        int k = -1, m = -1;
        CHECK(!off_helper.has_strong_match(false));
        CHECK(!off_helper.has_strong_match(true));
        CHECK(!off_helper.try_cascade_draft(false, 4, out, &k, &m));
        CHECK(k == 0 && m == 0 && off_helper.cascade_skips() == 0);
        CHECK(off_helper.propose_chain(seq.data(), 6, 2, 4, 3, out, &m) == 0);
    }

    // Enabled helper: CascadeRouter thresholds (MTP L_skip=4, DFlash2 L_skip=6)
    {
        setenv("STRATA_SAM_CASCADE", "1", 1);
        CHECK(sam_cascade_env_enabled());
        SamCascadeHelper h(sam_cascade_env_enabled());
        const std::vector<int32_t> prefix = {10, 20, 30, 40, 50, 60, 70, 80, 90, 999, 10, 20, 30};
        h.append_tokens(prefix.data(), prefix.size());
        CHECK(h.match_len() == 3);
        CHECK(!h.has_strong_match(false));
        CHECK(!h.has_strong_match(true));

        int32_t out[4] = {};
        int k = 0, m = 0;
        CHECK(!h.try_cascade_draft(false, 3, out, &k, &m));

        // Extend to match_len = 4 -> triggers MTP skip (L_skip=4), not DFlash2 (L_skip=6)
        h.append_token(40);
        CHECK(h.match_len() == 4);
        CHECK(h.has_strong_match(false));
        CHECK(!h.has_strong_match(true));
        CHECK(h.try_cascade_draft(false, 3, out, &k, &m));
        CHECK(k == 3 && m == 4 && out[0] == 50 && out[1] == 60 && out[2] == 70);
        CHECK(h.cascade_skips() == 1);
        CHECK(!h.try_cascade_draft(true, 3, out, &k, &m));

        // Extend to match_len = 6 -> triggers DFlash2 skip (L_skip=6)
        h.append_token(50);
        h.append_token(60);
        CHECK(h.match_len() == 6);
        CHECK(h.has_strong_match(true));
        CHECK(h.try_cascade_draft(true, 3, out, &k, &m));
        CHECK(k == 3 && m == 6 && out[0] == 70 && out[1] == 80 && out[2] == 90);
        CHECK(h.cascade_skips() == 2);

        // Non-destructive SamLookupSource / propose_chain continuation
        const int32_t tail[] = {50, 60, 70, 80};
        int cm = 0;
        const int cn = h.propose_chain(tail, 4, 2, 2, 3, out, &cm);
        CHECK(cn == 2 && cm == 8 && out[0] == 90 && out[1] == 999);

        // Compatible with propose_from_sources()
        int32_t out2[4] = {};
        int m2 = 0, src_idx = -1;
        const int k2 = propose_from_sources(h.lookup_source(), tail, 4, 2, 2, 3, out2, &m2, &src_idx);
        CHECK(k2 == 2 && m2 == 8 && src_idx == 0 && out2[0] == 90 && out2[1] == 999);

        h.reset_for_request();
        CHECK(h.match_len() == 0);
        unsetenv("STRATA_SAM_CASCADE");
    }
}

void test_adaptive_spec_len_opt_in_and_wiring() {
    using namespace strata::spec;

    // Default OFF
    unsetenv("STRATA_ADAPTIVE_SPEC_LEN");
    CHECK(!adaptive_spec_len_env_enabled());
    CHECK(!adaptive_spec_len_env_enabled("0"));
    CHECK(adaptive_spec_len_env_enabled("1"));

    // Disabled helper leaves window width untouched
    {
        AdaptiveSpecHelper off_h;
        off_h.configure(false, 3, 1, 6);
        CHECK(!off_h.enabled());
        CHECK(off_h.clamp_window_rows(5, 8) == 5);
        CHECK(off_h.clamp_window_rows(1, 8) == 1);
    }

    // Enabled helper: low acceptance (ja ~49%) shrinks window; high acceptance (code ~78%) expands
    {
        setenv("STRATA_ADAPTIVE_SPEC_LEN", "1", 1);
        CHECK(adaptive_spec_len_env_enabled());

        std::mt19937 rng_lo(101);
        AdaptiveSpecHelper lo_h;
        lo_h.configure(adaptive_spec_len_env_enabled(), 3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = lo_h.current_k();
            lo_h.observe_round(k, sim_accept(rng_lo, k, 0.492f), false);
        }
        CHECK(lo_h.current_k() <= 2);
        CHECK(lo_h.clamp_window_rows(7, 8) == lo_h.current_k() + 1);
        CHECK(lo_h.clamp_window_rows(7, 2) == 2);  // respects context room

        std::mt19937 rng_hi(202);
        AdaptiveSpecHelper hi_h;
        hi_h.configure(true, 3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = hi_h.current_k();
            hi_h.observe_round(k, sim_accept(rng_hi, k, 0.78f), false);
        }
        CHECK(hi_h.current_k() >= 4);

        // Dwell hysteresis (min_dwell = 8) prevents HIP Graph thrashing
        AdaptiveSpecHelper dwell_h;
        dwell_h.configure(true, 3, 1, 5);
        for (int i = 0; i < 7; ++i) {
            dwell_h.observe_round(3, 3, false);
            CHECK(dwell_h.current_k() == 3);
        }
        dwell_h.observe_round(3, 3, false);
        CHECK(dwell_h.current_k() == 4);

        dwell_h.reset_for_request();
        CHECK(dwell_h.current_k() == 3);
        unsetenv("STRATA_ADAPTIVE_SPEC_LEN");
    }
}

}  // namespace

int main() {
    test_qwen4_native_1m_rope_orig_ctx();
    test_native_rope_auto_opt_in_and_vram();
    test_sam_cascade_opt_in_and_wiring();
    test_adaptive_spec_len_opt_in_and_wiring();

    if (g_fails == 0) {
        std::printf("pr14_pkg_a_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "pr14_pkg_a_test: %d FAILURE(S)\n", g_fails);
    return 1;
}
