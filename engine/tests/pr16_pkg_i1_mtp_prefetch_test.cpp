// PR #16 Wave 2 Package I1 verification test:
// MTP-Guided Speculative Expert Prefetcher & Cutoff-Layer Governor
// Target: RX 7800 XT (gfx1101, 16GB VRAM, Safe HIP Cap 14848 MiB) + Qwen4-35B-A3B (40L, 256E, top-8)

#include "strata/core/mtp_expert_prefetch.hpp"

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <vector>

namespace {

using strata::core::ExpertPrediction;
using strata::core::MtpPrefetchConfig;
using strata::core::MtpPrefetchGovernor;
using strata::core::MtpPrefetchSimResult;
using strata::core::is_mtp_expert_prefetch_enabled;
using strata::core::kMtpExpertPrefetchEnvVar;
using strata::core::simulate_mtp_prefetch_40l;

void set_env_var(const char* name, const char* value) {
    if (value == nullptr) {
        const int rc = ::unsetenv(name);
        assert(rc == 0);
    } else {
        const int rc = ::setenv(name, value, 1);
        assert(rc == 0);
    }
}

void test_env_gating_default_off() {
    std::cout << "[TEST 1] Default OFF env gating (STRATA_MTP_EXPERT_PREFETCH)...\n";

    set_env_var(kMtpExpertPrefetchEnvVar, nullptr);
    assert(!is_mtp_expert_prefetch_enabled());
    {
        MtpPrefetchConfig cfg = MtpPrefetchConfig::from_env();
        assert(!cfg.enabled);
        assert(cfg.n_layers == 40);
        assert(cfg.n_experts == 256);
        assert(cfg.top_k == 8);
        assert(cfg.lookahead_horizon == 2);
        assert(cfg.max_queue_depth == 16);
        assert(cfg.cutoff_layer == 36);
        assert(std::fabs(cfg.min_confidence - 0.35) < 1e-12);
        assert(std::fabs(cfg.pcie_bw_gbps - 24.0) < 1e-12);
        assert(cfg.expert_blob_bytes == 1572864);

        MtpPrefetchGovernor gov(cfg);
        std::vector<ExpertPrediction> preds = {
            {4, 100, 0.90, 1},
            {5, 101, 0.85, 2},
        };
        auto intents = gov.schedule(preds);
        assert(intents.empty());
        assert(gov.queue_depth() == 0);
        assert(gov.stats().filtered_disabled == 2);
        assert(gov.stats().hot_evictions == 0);

        auto sim_off = simulate_mtp_prefetch_40l(cfg, 0.78);
        assert(!sim_off.enabled);
        assert(sim_off.bit_exact);
        assert(sim_off.delta_kld == 0.0);
        assert(sim_off.hot_evictions == 0);
        assert(sim_off.prefetch_scheduled == 0);
        assert(std::fabs(sim_off.stall_saved_ms_per_tok) < 1e-12);
    }

    set_env_var(kMtpExpertPrefetchEnvVar, "0");
    assert(!is_mtp_expert_prefetch_enabled());
    {
        MtpPrefetchConfig cfg = MtpPrefetchConfig::from_env();
        assert(!cfg.enabled);
        MtpPrefetchGovernor gov(cfg);
        auto intents = gov.schedule({{2, 200, 0.95, 1}});
        assert(intents.empty());
        assert(gov.stats().filtered_disabled == 1);
    }

    set_env_var(kMtpExpertPrefetchEnvVar, "true");
    assert(!is_mtp_expert_prefetch_enabled());

    set_env_var(kMtpExpertPrefetchEnvVar, "1");
    assert(is_mtp_expert_prefetch_enabled());
    {
        MtpPrefetchConfig cfg = MtpPrefetchConfig::from_env();
        assert(cfg.enabled);
        MtpPrefetchGovernor gov(cfg);
        auto intents = gov.schedule({{2, 200, 0.95, 1}});
        assert(intents.size() == 1);
        assert(intents[0].layer_id == 2);
        assert(intents[0].expert_id == 200);
        assert(intents[0].bytes == 1572864);
    }

    set_env_var(kMtpExpertPrefetchEnvVar, nullptr);
    std::cout << "  PASS: unset=OFF, \"0\"=OFF, \"true\"=OFF, \"1\"=ON (Delta-KLD=0.0)\n";
}

void test_hot_protection_queue_bound_and_cutoff() {
    std::cout << "[TEST 2] Hot-expert protection, bounded queue depth, confidence & cutoff gating...\n";

    MtpPrefetchConfig cfg;
    cfg.enabled = true;
    cfg.cutoff_layer = 36;
    cfg.max_queue_depth = 16;
    cfg.min_confidence = 0.35;
    cfg.lookahead_horizon = 2;

    MtpPrefetchGovernor gov(cfg);

    for (int l = 0; l < cfg.n_layers; ++l) {
        std::vector<int> hot;
        hot.reserve(64);
        for (int e = 0; e < 64; ++e) {
            hot.push_back(e);
        }
        gov.set_layer_hot_experts(l, hot);
    }

    std::vector<ExpertPrediction> preds;
    preds.push_back({10, 0, 0.99, 1});
    preds.push_back({10, 15, 0.95, 1});
    preds.push_back({10, 63, 0.92, 2});

    preds.push_back({36, 120, 0.98, 1});
    preds.push_back({37, 121, 0.97, 1});
    preds.push_back({39, 122, 0.96, 2});

    preds.push_back({10, 130, 0.34, 1});
    preds.push_back({10, 131, 0.10, 2});

    preds.push_back({10, 132, 0.90, 3});

    preds.push_back({10, 140, 0.88, 1});
    preds.push_back({10, 140, 0.70, 2});

    for (int i = 0; i < 20; ++i) {
        preds.push_back({11, 150 + i, 0.50 + 0.02 * static_cast<double>(i), 2});
    }

    auto intents = gov.schedule(preds);

    assert(intents.size() == 16);
    assert(gov.queue_depth() == 16);
    assert(gov.stats().peak_queue_depth == 16);
    assert(gov.stats().hot_evictions == 0);
    assert(gov.stats().filtered_resident_hot == 3);
    assert(gov.stats().filtered_cutoff_layer == 3);
    assert(gov.stats().filtered_low_confidence == 2);
    assert(gov.stats().filtered_invalid == 1);
    assert(gov.stats().filtered_duplicate == 1);
    assert(gov.stats().filtered_queue_full == 5);

    for (const auto& intent : intents) {
        assert(!gov.is_hot_resident(intent.layer_id, intent.expert_id));
        assert(intent.layer_id < cfg.cutoff_layer);
        assert(intent.confidence >= cfg.min_confidence);
    }

    const std::size_t retired_l10 = gov.complete_layer(10);
    assert(retired_l10 == 1);
    assert(gov.queue_depth() == 15);
    assert(!gov.is_prefetched(10, 140));
    assert(gov.is_prefetched(11, 169));

    std::cout << "  PASS: hot_evictions=0, filtered_hot=" << gov.stats().filtered_resident_hot
              << ", filtered_cutoff=" << gov.stats().filtered_cutoff_layer
              << ", filtered_conf=" << gov.stats().filtered_low_confidence
              << ", peak_queue_depth=" << gov.stats().peak_queue_depth
              << "/" << cfg.max_queue_depth << "\n";
}

void print_sim_summary(const char* label, const MtpPrefetchSimResult& r) {
    std::cout << std::fixed << std::setprecision(3)
              << "  " << label << ":\n"
              << "    active_experts/tok=" << r.total_active_experts
              << " (hot=" << r.hot_resident_hits
              << ", cold=" << r.cold_experts_total
              << ", cutoff_cold=" << r.cutoff_cold_experts << ")\n"
              << "    prefetch_scheduled/tok=" << r.prefetch_scheduled
              << ", hits/tok=" << r.prefetch_hits
              << ", misses/tok=" << r.prefetch_misses
              << ", cold_hit_rate=" << (r.achieved_cold_hit_rate * 100.0) << "%\n"
              << "    on_demand_stall=" << r.on_demand_stall_ms_per_tok << " ms/tok"
              << ", exposed_stall=" << r.prefetched_exposed_stall_ms_per_tok << " ms/tok"
              << ", hidden_overlap=" << r.hidden_overlap_ms_per_tok << " ms/tok\n"
              << "    stall_saved=" << r.stall_saved_ms_per_tok << " ms/tok"
              << " (" << r.stall_reduction_pct << "% reduction)"
              << ", peak_queue=" << r.peak_queue_depth
              << ", hot_evictions=" << r.hot_evictions
              << ", bit_exact=" << (r.bit_exact ? "true" : "false")
              << ", delta_kld=" << r.delta_kld << "\n";
}

void test_qwen4_40l_simulation() {
    std::cout << "[TEST 3] 40-layer Qwen4-35B-A3B decode simulation (RX 7800 XT, 24 GB/s PCIe, 1.5 MiB/expert)...\n";

    MtpPrefetchConfig cfg;
    cfg.enabled = true;
    assert(cfg.n_layers == 40);
    assert(cfg.n_experts == 256);
    assert(cfg.top_k == 8);
    assert(cfg.cutoff_layer == 36);
    assert(cfg.max_queue_depth == 16);

    const auto sim_78 = simulate_mtp_prefetch_40l(cfg, 0.78, 0.50, 8, 256, 0x535452415441ULL);
    const auto sim_90 = simulate_mtp_prefetch_40l(cfg, 0.90, 0.50, 16, 256, 0x535452415441ULL);

    print_sim_summary("MTP Top-8 (78% target hit rate)", sim_78);
    print_sim_summary("MTP Top-16 (90% target hit rate)", sim_90);

    assert(sim_78.enabled);
    assert(sim_78.bit_exact);
    assert(sim_78.delta_kld == 0.0);
    assert(sim_78.hot_evictions == 0);
    assert(sim_78.peak_queue_depth <= static_cast<std::uint64_t>(cfg.max_queue_depth));
    assert(sim_78.stall_saved_ms_per_tok > 5.0);
    assert(sim_78.hidden_overlap_ms_per_tok > 5.0);
    assert(std::fabs((sim_78.prefetched_exposed_stall_ms_per_tok + sim_78.hidden_overlap_ms_per_tok) -
                     sim_78.on_demand_stall_ms_per_tok) < 1e-9);
    assert(sim_78.achieved_cold_hit_rate > 0.72 && sim_78.achieved_cold_hit_rate < 0.84);

    assert(sim_90.enabled);
    assert(sim_90.bit_exact);
    assert(sim_90.delta_kld == 0.0);
    assert(sim_90.hot_evictions == 0);
    assert(sim_90.peak_queue_depth <= static_cast<std::uint64_t>(cfg.max_queue_depth));
    assert(sim_90.stall_saved_ms_per_tok > sim_78.stall_saved_ms_per_tok);
    assert(sim_90.prefetched_exposed_stall_ms_per_tok < sim_78.prefetched_exposed_stall_ms_per_tok);
    assert(std::fabs((sim_90.prefetched_exposed_stall_ms_per_tok + sim_90.hidden_overlap_ms_per_tok) -
                     sim_90.on_demand_stall_ms_per_tok) < 1e-9);
    assert(sim_90.achieved_cold_hit_rate > 0.84 && sim_90.achieved_cold_hit_rate <= 0.96);

    std::cout << "  PASS: 40L Qwen4 stall reduction verified at 78% and 90% accuracy (Delta-KLD=0.0, hot_evictions=0)\n";
}

}  // namespace

int main() {
    test_env_gating_default_off();
    test_hot_protection_queue_bound_and_cutoff();
    test_qwen4_40l_simulation();
    std::cout << "ALL PR #16 WAVE 2 PACKAGE I1 TESTS PASSED.\n";
    return 0;
}
