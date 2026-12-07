// engine/tests/rx7800xt_phase_ef_test.cpp
// CPU unit tests for RX 7800 XT Breakthrough Phase E (0-SSD hardening) & Phase F
// (Phase-Aware Sampling, ThinkingLoopDetector, Zen 5 Fast Pool / Adaptive Expert flags).

#include "strata/core/format_agnostic_opt.hpp"
#include "strata/core/phase_sampling.hpp"
#include "strata/core/resident_ram_copy.hpp"
#include "strata/core/zero_copy_moe_mailbox.hpp"
#include "strata/platform/large_pages_win32.hpp"
#include "strata/spec/mtp_cum_window.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, val, 1);
    }
#endif
}

void test_phase_e_strict_zero_ssd_matrix() {
    using namespace strata::core;

    // Only exact "1" enables STRATA_STRICT_ZERO_SSD
    for (const char* bad : {static_cast<const char*>(nullptr), "", "0", "false", "1trailing", "2"}) {
        set_env_var("STRATA_STRICT_ZERO_SSD", bad);
        check(!strict_zero_ssd_from_env(), "Non-exact STRATA_STRICT_ZERO_SSD must stay OFF");
    }
    set_env_var("STRATA_STRICT_ZERO_SSD", "1");
    check(strict_zero_ssd_from_env(), "STRATA_STRICT_ZERO_SSD=1 must enable strict 0-SSD");

    // auto_ram_copy_mode matrix
    const auto m_pin_strict = auto_ram_copy_mode(nullptr, true);
    check(m_pin_strict.resident_cpu_experts && m_pin_strict.pin && !m_pin_strict.soft,
          "strict_zero_ssd=true + default pin must yield pin=true, soft=false");
    const auto m_nopin_strict = auto_ram_copy_mode("0", true);
    check(m_nopin_strict.resident_cpu_experts && !m_nopin_strict.pin && !m_nopin_strict.soft,
          "strict_zero_ssd=true + STRATA_RESIDENT_PIN=0 must yield pin=false, soft=false");
    const auto m_default = auto_ram_copy_mode(nullptr, false);
    check(m_default.soft, "Default auto_ram_copy_mode remains soft=true");

    set_env_var("STRATA_STRICT_ZERO_SSD", nullptr);
    check(sizeof(ZeroCopyDoorbellSlab) == 256u, "ZeroCopyDoorbellSlab must remain 4x64B = 256B");
}

void test_phase_f_phase_aware_sampling_env_and_state() {
    using namespace strata::core;

    // 1. Default OFF invariant: even if STRATA_THINK_TEMP is set, unset STRATA_PHASE_AWARE_SAMPLING keeps it OFF
    set_env_var("STRATA_PHASE_AWARE_SAMPLING", nullptr);
    set_env_var("STRATA_THINK_TEMP", "0.9");
    set_env_var("STRATA_ANSWER_TEMP", "0.6");
    {
        const auto off = PhaseSamplingState::from_env();
        check(!off.enabled, "PhaseSamplingState must stay OFF when STRATA_PHASE_AWARE_SAMPLING is unset");
        check(off.effective_temp(0.0f) == 0.0f, "Disabled PhaseSamplingState must preserve temp=0.0 (Delta-KLD = 0)");
        check(!off.may_sample_stochastic(0.0f), "Disabled PhaseSamplingState must not trigger stochastic path on temp=0");
    }

    // 2. Opt-in enabled with defaults (0.9 / 0.6) and strict garbage rejection
    set_env_var("STRATA_PHASE_AWARE_SAMPLING", "1");
    set_env_var("STRATA_THINK_TEMP", "0.9garbage");
    set_env_var("STRATA_ANSWER_TEMP", "-0.5");
    {
        const auto st = PhaseSamplingState::from_env();
        check(st.enabled, "STRATA_PHASE_AWARE_SAMPLING=1 enables phase sampling");
        check(std::fabs(st.think_temp - 0.9f) < 1e-6f, "Invalid STRATA_THINK_TEMP falls back to default 0.9f");
        check(std::fabs(st.answer_temp - 0.6f) < 1e-6f, "Negative STRATA_ANSWER_TEMP falls back to default 0.6f");
    }

    // 3. Explicit custom values
    set_env_var("STRATA_THINK_TEMP", "0.95");
    set_env_var("STRATA_ANSWER_TEMP", "0.55");
    {
        auto st = PhaseSamplingState::from_env();
        check(std::fabs(st.think_temp - 0.95f) < 1e-6f, "Valid STRATA_THINK_TEMP=0.95 parsed");
        check(std::fabs(st.answer_temp - 0.55f) < 1e-6f, "Valid STRATA_ANSWER_TEMP=0.55 parsed");

        // Multi-turn prompt with prior closed <think>...</think> and new open <think>
        const std::vector<int32_t> prompt_open = {10, kQwen4ThinkStartId, 11, kQwen4ThinkEndId, 12, kQwen4ThinkStartId, 13};
        st.init_from_prompt(prompt_open);
        check(st.in_think, "Prompt ending with open <think> starts in think phase");
        check(std::fabs(st.effective_temp(0.6f) - 0.95f) < 1e-6f, "Think phase uses think_temp");

        // Speculative verify window clamping at </think>
        const int32_t win[4] = {100, kQwen4ThinkEndId, 200, 201};
        check(st.bound_accepted(4, win) == 2, "bound_accepted must clamp verify window right after </think>");

        // Observe tokens through </think>
        check(!st.observe_token(100), "Normal token inside think does not flip phase");
        check(st.observe_token(kQwen4ThinkEndId), "Emitting </think> flips phase to answer");
        check(!st.in_think && st.transitions == 1, "Phase is now answer with 1 transition");
        check(std::fabs(st.effective_temp(0.95f) - 0.55f) < 1e-6f, "Answer phase uses answer_temp");

        // Non-thinking prompt ending with <think>\n\n</think>\n\n
        const std::vector<int32_t> prompt_closed = {10, kQwen4ThinkStartId, 198, kQwen4ThinkEndId, 198};
        st.init_from_prompt(prompt_closed);
        check(!st.in_think, "Prompt ending with closed </think> starts in answer phase");
        check(std::fabs(st.effective_temp(0.95f) - 0.55f) < 1e-6f, "Closed prompt uses answer_temp");
    }

    set_env_var("STRATA_PHASE_AWARE_SAMPLING", nullptr);
    set_env_var("STRATA_THINK_TEMP", nullptr);
    set_env_var("STRATA_ANSWER_TEMP", nullptr);
}

void test_thinking_loop_detector() {
    using namespace strata::core;

    ThinkingLoopDetector det;
    // Non-looping trace
    for (int32_t i = 0; i < 200; ++i) {
        check(!det.push(1000 + i), "Non-repeating token trace must not trigger loop detector");
    }

    // Synthetic repeating 12-token cycle (4 repeats -> triggers on 4th completion)
    det.reset();
    bool triggered = false;
    for (int rep = 0; rep < 4; ++rep) {
        for (int32_t k = 0; k < 12; ++k) {
            if (det.push(500 + k)) triggered = true;
        }
    }
    check(triggered && det.loop_detected, "4 repeats of a 12-token cycle must trigger loop detector");

    // 3 repeats only -> must NOT false-positive
    det.reset();
    for (int rep = 0; rep < 3; ++rep) {
        for (int32_t k = 0; k < 12; ++k) {
            check(!det.push(500 + k), "3 repeats (< threshold 4) must not trigger loop detector");
        }
    }
}


void test_phase_g_web_breakthroughs() {
    using namespace strata::spec;
    using namespace strata::platform;

    // 1. AdaptiveDraftWidth default OFF + EMA adaptation
    set_env_var("STRATA_ADAPTIVE_DRAFT_WIDTH", nullptr);
    {
        auto w = AdaptiveDraftWidth::from_env(3, 7);
        check(!w.enabled, "STRATA_ADAPTIVE_DRAFT_WIDTH must default OFF");
        check(w.next_draft_len(7) == 7, "Disabled AdaptiveDraftWidth returns fallback cap unchanged");
    }
    set_env_var("STRATA_ADAPTIVE_DRAFT_WIDTH", "1");
    {
        auto w = AdaptiveDraftWidth::from_env(3, 7);
        check(w.enabled, "STRATA_ADAPTIVE_DRAFT_WIDTH=1 enables EMA draft width");
        for (int i = 0; i < 15; ++i) w.observe_accepted(1);  // low-acceptance prose
        check(w.next_draft_len(7) == 3, "Low-acceptance prose clamps draft width down to 3");
        for (int i = 0; i < 30; ++i) w.observe_accepted(6);  // high-acceptance code
        check(w.next_draft_len(7) == 7, "High-acceptance code expands draft width up to 7");
    }
    set_env_var("STRATA_ADAPTIVE_DRAFT_WIDTH", nullptr);

    // 2. AdaptiveDraftVocabGuard (Japanese/CJK safety)
    set_env_var("STRATA_ADAPTIVE_DRAFT_VOCAB", nullptr);
    check(!AdaptiveDraftVocabGuard::from_env().use_subset_vocab(), "STRATA_ADAPTIVE_DRAFT_VOCAB must default OFF");
    set_env_var("STRATA_ADAPTIVE_DRAFT_VOCAB", "1");
    {
        auto g = AdaptiveDraftVocabGuard::from_env(98304, 4);
        check(g.use_subset_vocab(), "English/code starts in fast subset vocab");
        g.observe_token(248069);  // </think> control token must NOT disable subset
        check(g.use_subset_vocab(), "Control token </think> preserves subset vocab");
        g.observe_token(150000);  // Japanese/CJK token outside subset -> immediately switch to full vocab
        check(!g.use_subset_vocab(), "Out-of-subset Japanese/CJK token switches to full vocab immediately");
        for (int i = 0; i < 4; ++i) g.observe_token(1000);
        check(g.use_subset_vocab(), "Subset vocab resumes after cooldown window of in-subset tokens");
    }
    set_env_var("STRATA_ADAPTIVE_DRAFT_VOCAB", nullptr);

    // 3. Win32 Large Pages alignment & default OFF
    set_env_var("STRATA_WIN32_LARGE_PAGES", nullptr);
    check(!win32_large_pages_env_enabled(), "STRATA_WIN32_LARGE_PAGES must default OFF");
    check(align_up_large_page(1, 2ULL << 20) == (2ULL << 20), "align_up_large_page rounds 1B up to 2 MiB");
    check(align_up_large_page(4ULL << 20, 2ULL << 20) == (4ULL << 20), "align_up_large_page preserves exact 2 MiB multiple");
}

}  // namespace

int main() {
    test_phase_e_strict_zero_ssd_matrix();
    test_phase_f_phase_aware_sampling_env_and_state();
    test_thinking_loop_detector();
    test_phase_g_web_breakthroughs();
    if (g_failures == 0) {
        std::cout << "rx7800xt_phase_ef_test: ALL PASS\n";
        return 0;
    }
    std::cerr << "rx7800xt_phase_ef_test: " << g_failures << " FAILURES\n";
    return 1;
}
