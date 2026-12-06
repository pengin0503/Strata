// Wave O Package O2 Unit Test: ReMoE Trust-KL Router Adaptation & Temporal Locality Booster
// Target repo path: engine/tests/wave_o_pkg_o2_remoe_test.cpp

#include "strata/core/remoe_trustkl_router.hpp"

#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

using strata::core::Qwen4SimComparison;
using strata::core::Qwen4SimMetrics;
using strata::core::Qwen4SimParams;
using strata::core::RemoeTrustKlConfig;
using strata::core::RemoeTrustKlRouter;
using strata::core::RouterStepResult;
using strata::core::TrustKlTier;
using strata::core::classify_kld_tier;
using strata::core::is_remoe_trustkl_enabled_from_env;

int g_failures = 0;

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::cerr << "[FAIL] " << msg << "\n";
    ++g_failures;
  } else {
    std::cout << "[PASS] " << msg << "\n";
  }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
  _putenv_s(name, value ? value : "");
#else
  if (value == nullptr) {
    unsetenv(name);
  } else {
    setenv(name, value, 1);
  }
#endif
}

void test_default_off_gate() {
  // 1. Unset -> OFF
  set_env_var(strata::core::kRemoeTrustKlEnvVar, nullptr);
  check(!is_remoe_trustkl_enabled_from_env(), "Env unset -> default OFF");
  {
    RemoeTrustKlRouter router(RemoeTrustKlConfig::from_env());
    check(!router.is_enabled(), "Router created from unset env is disabled");
    check(RemoeTrustKlRouter::extra_vram_mib() == 0.0, "Extra VRAM overhead == 0.0 MiB");

    std::vector<float> logits(128, 0.0f);
    for (std::size_t i = 0; i < 128; ++i) {
      logits[i] = static_cast<float>(128 - i) * 0.05f;
    }
    const std::vector<float> original = logits;
    std::vector<uint8_t> hot(128, 1);

    const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), hot.data(), 8);
    check(res.delta_kld_vs_fixed_baseline == 0.0, "Default OFF -> Delta-KLD == 0.0");
    check(res.applied_alpha == 0.0f, "Default OFF -> applied_alpha == 0.0");
    check(!res.topk_changed, "Default OFF -> 0% router Top-8 change");
    check(logits == original, "Default OFF -> bit-identical unmodified logits");
  }

  // 2. "0" and non-"1" strings -> OFF
  set_env_var(strata::core::kRemoeTrustKlEnvVar, "0");
  check(!is_remoe_trustkl_enabled_from_env(), "Env=\"0\" -> OFF");

  set_env_var(strata::core::kRemoeTrustKlEnvVar, "true");
  check(!is_remoe_trustkl_enabled_from_env(), "Env=\"true\" -> OFF (only \"1\" enables)");

  // 3. "1" -> ON
  set_env_var(strata::core::kRemoeTrustKlEnvVar, "1");
  check(is_remoe_trustkl_enabled_from_env(), "Env=\"1\" -> ON");
  {
    RemoeTrustKlRouter router(RemoeTrustKlConfig::from_env(TrustKlTier::GoldAutoAccept));
    check(router.is_enabled(), "Router created from env=\"1\" is enabled");
  }

  // Restore unset state
  set_env_var(strata::core::kRemoeTrustKlEnvVar, nullptr);
}

void test_kld_tier_classification() {
  check(classify_kld_tier(0.0) == TrustKlTier::GoldAutoAccept, "KLD 0.0 -> GoldAutoAccept");
  check(classify_kld_tier(0.001) == TrustKlTier::GoldAutoAccept, "KLD 0.001 -> GoldAutoAccept");
  check(classify_kld_tier(0.001001) == TrustKlTier::SilverAcceptable,
        "KLD 0.001001 -> SilverAcceptable");
  check(classify_kld_tier(0.005) == TrustKlTier::SilverAcceptable, "KLD 0.005 -> SilverAcceptable");
  check(classify_kld_tier(0.005001) == TrustKlTier::Reject, "KLD 0.005001 -> Reject");
}

void test_trust_kl_safety_clamp() {
  // Feed extreme raw bonus (alpha = 10.0 and 50.0) to verify automatic Trust-KL damping
  // NEVER breaches 0.005 Reject (or 0.001 Gold when in Gold mode).
  std::vector<float> base_logits(128, 0.0f);
  std::vector<uint8_t> hot(128, 0);
  for (std::size_t e = 0; e < 128; ++e) {
    base_logits[e] = -0.02f * static_cast<float>(e);
    hot[e] = (e % 2 == 0) ? 1 : 0;  // 50% hotset -> near-maximal KLD sensitivity
  }

  // Extreme Gold test
  {
    RemoeTrustKlConfig cfg = RemoeTrustKlConfig::gold_preset(true);
    cfg.raw_alpha_reuse = 10.0f;  // Massive raw bonus
    RemoeTrustKlRouter router(cfg);

    std::vector<float> logits = base_logits;
    const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), hot.data(), 8);
    check(res.damped, "Extreme Gold raw alpha=10.0 triggers Trust-KL damping");
    check(res.delta_kld_vs_fixed_baseline <= strata::core::kRemoeGoldKldCap,
          "Extreme Gold damped Delta-KLD <= 0.001");
    check(res.observed_tier == TrustKlTier::GoldAutoAccept,
          "Extreme Gold remains strictly GoldAutoAccept");
    check(res.applied_alpha > 0.0f && res.applied_alpha < 10.0f,
          "Extreme Gold applies strictly damped positive alpha");
  }

  // Extreme Silver test
  {
    RemoeTrustKlConfig cfg = RemoeTrustKlConfig::silver_preset(true);
    cfg.raw_alpha_reuse = 50.0f;  // Pathologically large raw bonus
    RemoeTrustKlRouter router(cfg);

    std::vector<float> logits = base_logits;
    const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), hot.data(), 8);
    check(res.damped, "Extreme Silver raw alpha=50.0 triggers Trust-KL damping");
    check(res.delta_kld_vs_fixed_baseline <= strata::core::kRemoeSilverKldCap,
          "Extreme Silver damped Delta-KLD <= 0.005 (never breaches Reject)");
    check(res.observed_tier != TrustKlTier::Reject, "Extreme Silver NEVER reaches Reject tier");
  }

  // Hard Reject Backoff test: force kld_cap > 0.005 & disable bisection iterations to verify
  // the final hard-reject safety guard restores unmodified baseline logits (Delta-KLD == 0.0).
  {
    RemoeTrustKlConfig cfg = RemoeTrustKlConfig::silver_preset(true);
    cfg.raw_alpha_reuse = 5.0f;
    cfg.kld_cap = 0.05;          // Attempting to request above hard cap (clamped to 0.005)
    cfg.allow_damping = false;   // Bypass damping to test Hard Reject Backoff guard directly
    RemoeTrustKlRouter router(cfg);

    std::vector<float> logits = base_logits;
    const RouterStepResult res = router.apply_in_place(logits.data(), logits.size(), hot.data(), 8);
    check(res.rejected_and_backed_off, "Unbounded perturbation triggers hard-reject backoff");
    check(res.delta_kld_vs_fixed_baseline == 0.0, "Hard-reject backoff resets Delta-KLD to 0.0");
    check(logits == base_logits, "Hard-reject backoff restores exact baseline logits");
  }
}

void print_sim_row(const Qwen4SimMetrics& m) {
  std::cout << std::left << std::setw(24) << m.mode_name << " | "
            << std::setw(16) << strata::core::trust_kl_tier_name(m.observed_tier) << " | "
            << std::right << std::fixed << std::setprecision(2)
            << std::setw(6) << m.step_expert_reuse_rate_pct << "% ("
            << std::showpos << std::setw(5) << m.reuse_uplift_pp << "pp / "
            << std::setw(5) << m.reuse_uplift_rel_pct << "%) | "
            << std::noshowpos << std::setw(6) << m.vram_hit_rate_pct << "% ("
            << std::showpos << std::setw(5) << m.vram_hit_uplift_pp << "pp) | "
            << std::noshowpos << std::setprecision(6)
            << std::setw(8) << m.mean_delta_kld << " (max "
            << std::setw(8) << m.max_delta_kld << ") | "
            << std::setprecision(2) << std::setw(6) << m.projected_decode_tok_s << " tok/s ("
            << std::setprecision(3) << m.projected_speedup_x << "x)\n";
}

void test_qwen4_simulation() {
  Qwen4SimParams params;  // 40 layers x 128 experts x 128 tokens, Top-8, RX 7800 XT 14848 MiB cap
  const Qwen4SimComparison cmp = strata::core::run_qwen4_remoe_comparison(params);

  std::cout << "\n=== Qwen4-35B-A3B (40L x 128E x 128T, Top-8) RX 7800 XT (14848 MiB Cap) Simulation ===\n";
  std::cout << "Mode                     | Tier             | Step Reuse (+pp / +%)      | VRAM Hit (+pp)     | Mean Delta-KLD (Max)        | MTP-off Decode (Speedup)\n";
  std::cout << "--------------------------------------------------------------------------------------------------------------------------------------------------------\n";
  print_sim_row(cmp.baseline);
  print_sim_row(cmp.gold);
  print_sim_row(cmp.silver);
  std::cout << "Extra VRAM Overhead: Baseline=" << cmp.baseline.extra_vram_mib
            << " MiB, Gold=" << cmp.gold.extra_vram_mib
            << " MiB, Silver=" << cmp.silver.extra_vram_mib << " MiB\n\n";

  // Baseline checks
  check(cmp.baseline.mean_delta_kld == 0.0 && cmp.baseline.max_delta_kld == 0.0,
        "Baseline simulation Delta-KLD == 0.0");

  // Gold mode checks
  check(cmp.gold.extra_vram_mib == 0.0, "Gold mode uses 0 MiB extra VRAM");
  check(cmp.gold.mean_delta_kld <= strata::core::kRemoeGoldKldCap &&
            cmp.gold.max_delta_kld <= strata::core::kRemoeGoldKldCap,
        "Gold mode Delta-KLD strictly <= 0.001 (mean & max)");
  check(cmp.gold.observed_tier == TrustKlTier::GoldAutoAccept,
        "Gold mode classified as GoldAutoAccept");
  check(cmp.gold.reuse_uplift_pp > 0.0 && cmp.gold.reuse_uplift_rel_pct > 0.0,
        "Gold mode achieves positive step-to-step expert reuse uplift");
  check(cmp.gold.vram_hit_uplift_pp > 0.0,
        "Gold mode achieves positive VRAM hit-rate uplift");
  check(cmp.gold.projected_speedup_x > 1.0,
        "Gold mode achieves positive MTP-off decode speedup (>1.0x)");

  // Silver mode checks
  check(cmp.silver.extra_vram_mib == 0.0, "Silver mode uses 0 MiB extra VRAM");
  check(cmp.silver.mean_delta_kld <= strata::core::kRemoeSilverKldCap &&
            cmp.silver.max_delta_kld <= strata::core::kRemoeSilverKldCap,
        "Silver mode Delta-KLD strictly <= 0.005 (mean & max)");
  check(cmp.silver.observed_tier == TrustKlTier::SilverAcceptable ||
            cmp.silver.observed_tier == TrustKlTier::GoldAutoAccept,
        "Silver mode stays within SilverAcceptable (never Reject)");
  check(cmp.silver.reuse_uplift_pp > cmp.gold.reuse_uplift_pp,
        "Silver mode achieves higher expert reuse uplift than Gold mode");
  check(cmp.silver.vram_hit_uplift_pp > cmp.gold.vram_hit_uplift_pp,
        "Silver mode achieves higher VRAM hit-rate uplift than Gold mode");
  check(cmp.silver.projected_speedup_x > cmp.gold.projected_speedup_x,
        "Silver mode achieves higher MTP-off decode speedup than Gold mode");
}

}  // namespace

int main() {
  std::cout << "Running Wave O Package O2 (ReMoE Trust-KL Router) Verification Suite...\n";
  test_default_off_gate();
  test_kld_tier_classification();
  test_trust_kl_safety_clamp();
  test_qwen4_simulation();

  if (g_failures == 0) {
    std::cout << "\nALL WAVE O PACKAGE O2 TESTS PASSED (0 failures).\n";
    return 0;
  }
  std::cerr << "\nWAVE O PACKAGE O2 TESTS FAILED (" << g_failures << " failures).\n";
  return 1;
}
