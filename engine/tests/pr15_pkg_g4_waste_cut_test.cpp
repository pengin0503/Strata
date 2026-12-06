// engine/tests/pr15_pkg_g4_waste_cut_test.cpp - Unit tests for PR #15 Package G4 (Zero-Waste Latency & Startup Cutter).
#include "strata/spec/mtp_cum_window.hpp"
#include "strata/core/rx7800xt_waste_cut.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <map>
#include <string>
#include <vector>

namespace {

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void unset_env_var(const char* name) {
#if defined(_WIN32)
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        ++g_failures;
    }
}

void clear_all_bundle_envs() {
    unset_env_var("STRATA_RX7800XT_WASTE_CUT");
    unset_env_var("GPU_MAX_HW_QUEUES");
    for (const auto& sw : strata::core::kRx7800XtWasteCutSwitches) {
        unset_env_var(sw.name);
    }
}

void test_default_off() {
    clear_all_bundle_envs();

    check(strata::spec::mtp_cum_p() == 0.0, "Default OFF: mtp_cum_p() must be 0.0");
    check(!strata::spec::mtp_cum_enabled(), "Default OFF: mtp_cum_enabled() must be false");

    const auto env_vec = strata::core::rx7800xt_waste_cut_env("gfx1101");
    check(env_vec.empty(), "Default OFF: rx7800xt_waste_cut_env(\"gfx1101\") must be empty (Delta-KLD=0)");
    check(strata::core::gpu_max_hw_queues_warning().empty(),
          "Default OFF: gpu_max_hw_queues_warning() empty when GPU_MAX_HW_QUEUES unset");

    std::cout << "[PASS] (a) Default OFF: mtp_cum_p()==0.0, rx7800xt_waste_cut_env(\"gfx1101\") empty (Delta-KLD=0)\n";
}

void test_cumulative_mtp_window_and_chain() {
    clear_all_bundle_envs();

    // 1. High-confidence: [0.95, 0.92, 0.90, 0.88] @ P=0.25 -> keeps all (window = 5)
    {
        const std::vector<float> dprob = {0.95f, 0.92f, 0.90f, 0.88f};
        const int w = strata::spec::choose_cum_mtp_window(dprob.data(), 5, 0.25, 0.0);
        check(w == 5, "High-confidence [0.95,0.92,0.90,0.88] @ P=0.25 must keep all (window=5)");

        strata::spec::MtpCumChain chain(0.25);
        for (float p : dprob) {
            check(chain.step(p), "High-confidence chain must keep every draft");
        }
        check(chain.verify_window() == 5, "High-confidence chain verify_window() must be 5");
    }

    // 2. Decaying: [0.8, 0.5, 0.4, 0.4] @ P=0.25 -> 0.8*0.5=0.40 >= 0.25, 3rd=0.16 < 0.25 -> window = 3
    {
        const std::vector<float> dprob = {0.8f, 0.5f, 0.4f, 0.4f};
        const int w = strata::spec::choose_cum_mtp_window(dprob.data(), 5, 0.25, 0.0);
        check(w == 3, "Decaying [0.8,0.5,0.4,0.4] @ P=0.25 must stop at window=3");

        strata::spec::MtpCumChain chain(0.25);
        check(chain.step(0.8f), "Decaying draft 0 (0.80 >= 0.25) kept");
        check(chain.step(0.5f), "Decaying draft 1 (0.40 >= 0.25) kept");
        check(!chain.step(0.4f), "Decaying draft 2 (0.16 < 0.25) stopped");
        check(!chain.step(0.4f), "Decaying draft 3 remains stopped");
        check(chain.verify_window() == 3, "Decaying chain verify_window() must be 3");
    }

    // 3. Low-confidence: [0.2, 0.9] @ P=0.25 -> window = 1
    {
        const std::vector<float> dprob = {0.2f, 0.9f};
        const int w = strata::spec::choose_cum_mtp_window(dprob.data(), 3, 0.25, 0.0);
        check(w == 1, "Low-confidence [0.2,0.9] @ P=0.25 must return window=1");

        strata::spec::MtpCumChain chain(0.25);
        check(!chain.step(0.2f), "Low-confidence draft 0 (0.20 < 0.25) stopped");
        check(chain.verify_window() == 1, "Low-confidence chain verify_window() must be 1");
    }

    // 4. Env var parsing & cost-aware marginal-gain cutoff
    {
        set_env_var("STRATA_MTP_CUM_P", "0.25");
        check(std::fabs(strata::spec::mtp_cum_p() - 0.25) < 1e-9, "STRATA_MTP_CUM_P=0.25 parsed");

        // With row_cost_ms = 2.0, base_step_ms = 18.0:
        // dprob = [0.8, 0.3, 0.3, 0.3] -> surv = [0.8, 0.24, 0.072, ...]
        // Even with min_cum_p=0.0, draft 0: marginal 0.8/2.0=0.40 >= 1.0/18.0=0.0556 (keep, exp=1.8, t=20ms, tps=0.09)
        // draft 1: marginal 0.24/2.0=0.12 >= 0.09 (keep, exp=2.04, t=22ms, tps=0.0927)
        // draft 2: marginal 0.072/2.0=0.036 < 0.0927 (stop -> window=3)
        const std::vector<float> dprob = {0.8f, 0.3f, 0.3f, 0.3f};
        const int w_cost = strata::spec::choose_cum_mtp_window(dprob.data(), 5, 0.0, 2.0, 18.0);
        check(w_cost == 3, "Cost-aware marginal-gain cutoff must stop at window=3");
    }

    std::cout << "[PASS] (b) Cumulative MTP chain & window rule: high=5, decaying=3, low=1, cost-aware=3\n";
}

void test_rx7800xt_waste_cut_bundle() {
    clear_all_bundle_envs();
    set_env_var("STRATA_RX7800XT_WASTE_CUT", "1");

    // 1. Enabled on gfx1101 -> all 9 bit-exact switches, never GPU_MAX_HW_QUEUES
    const auto env_vec = strata::core::rx7800xt_waste_cut_env("gfx1101");
    check(env_vec.size() == 9, "gfx1101 bundle must return all 9 bit-exact switches");

    std::map<std::string, std::string> kv;
    for (const auto& p : env_vec) {
        check(p.first != "GPU_MAX_HW_QUEUES", "Bundle must never emit GPU_MAX_HW_QUEUES");
        kv[p.first] = p.second;
    }
    check(kv["STRATA_SKIP_EMPTY_PCIE_KERNELS"] == "1", "STRATA_SKIP_EMPTY_PCIE_KERNELS=1");
    check(kv["STRATA_FUSE_ROUTE_PUBLISH"] == "1", "STRATA_FUSE_ROUTE_PUBLISH=1");
    check(kv["STRATA_ROUTE_V4_STORES"] == "1", "STRATA_ROUTE_V4_STORES=1");
    check(kv["STRATA_SHFUSE_PARTIAL"] == "1", "STRATA_SHFUSE_PARTIAL=1");
    check(kv["STRATA_SHQ_REUSE"] == "1", "STRATA_SHQ_REUSE=1");
    check(kv["STRATA_GR_Q32_TSUM"] == "1", "STRATA_GR_Q32_TSUM=1");
    check(kv["STRATA_TOPK_BATCH"] == "4", "STRATA_TOPK_BATCH=4");
    check(kv["STRATA_TOPK_GMAX"] == "1", "STRATA_TOPK_GMAX=1");
    check(kv["STRATA_MTP_CUM_P"] == "0.25", "STRATA_MTP_CUM_P=0.25");

    // Feature-suffixed gfx1101 and gfx1201 also accepted
    check(strata::core::rx7800xt_waste_cut_env("gfx1101:xnack-").size() == 9,
          "gfx1101:xnack- must return 9 switches");
    check(strata::core::rx7800xt_waste_cut_env("gfx1201").size() == 9,
          "gfx1201 must return 9 switches");

    // 2. Non-gfx11/12 architectures -> empty
    check(strata::core::rx7800xt_waste_cut_env("gfx906").empty(), "gfx906 must return empty");
    check(strata::core::rx7800xt_waste_cut_env("gfx1030").empty(), "gfx1030 must return empty");
    check(strata::core::rx7800xt_waste_cut_env(nullptr).empty(), "nullptr arch must return empty");

    // 3. Explicit user override preserved (STRATA_TOPK_BATCH=0)
    set_env_var("STRATA_TOPK_BATCH", "0");
    const auto overridden = strata::core::rx7800xt_waste_cut_env("gfx1101");
    check(overridden.size() == 8, "User override STRATA_TOPK_BATCH=0 must reduce emitted switches to 8");
    bool found_topk_batch = false;
    for (const auto& p : overridden) {
        if (p.first == "STRATA_TOPK_BATCH") found_topk_batch = true;
    }
    check(!found_topk_batch, "STRATA_TOPK_BATCH must not be emitted when already set by user");

    // apply_rx7800xt_waste_cut_env preserves user override in process env
    strata::core::apply_rx7800xt_waste_cut_env("gfx1101");
    const char* kept = std::getenv("STRATA_TOPK_BATCH");
    check(kept != nullptr && std::string(kept) == "0", "Applied bundle must keep user override STRATA_TOPK_BATCH=0");
    const char* applied_mtp = std::getenv("STRATA_MTP_CUM_P");
    check(applied_mtp != nullptr && std::string(applied_mtp) == "0.25",
          "Applied bundle must set unset STRATA_MTP_CUM_P=0.25");

    // 4. GPU_MAX_HW_QUEUES explicit guard & warning
    set_env_var("GPU_MAX_HW_QUEUES", "2");
    const std::string warn = strata::core::gpu_max_hw_queues_warning();
    check(!warn.empty() && warn.find("GPU_MAX_HW_QUEUES") != std::string::npos,
          "gpu_max_hw_queues_warning() must warn when GPU_MAX_HW_QUEUES is set");

    clear_all_bundle_envs();
    std::cout << "[PASS] (c) rx7800xt_waste_cut_env: 9 switches on gfx1101/gfx1201, "
                 "0 on gfx906/gfx1030, override STRATA_TOPK_BATCH=0 kept, GPU_MAX_HW_QUEUES guarded\n";
}

}  // namespace

int main() {
    test_default_off();
    test_cumulative_mtp_window_and_chain();
    test_rx7800xt_waste_cut_bundle();

    if (g_failures != 0) {
        std::cerr << "FAILED: " << g_failures << " check(s) failed\n";
        return 1;
    }
    std::cout << "ALL PR #15 PACKAGE G4 C++ TESTS PASSED (0 failures)\n";
    return 0;
}
