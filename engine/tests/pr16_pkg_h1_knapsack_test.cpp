// engine/tests/pr16_pkg_h1_knapsack_test.cpp
// Unit and optimality verification for PR #16 Package H1:
// Exact Per-Layer Knapsack MoE Expert Cache Allocator (STRATA_LAYER_KNAPSACK_CACHE=1).

#include "strata/core/layer_knapsack_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <set>
#include <vector>

namespace {

using namespace strata::core;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

std::vector<double> make_zipf_histogram(std::size_t n_experts, double s, std::size_t perm_shift) {
    std::vector<double> hist(n_experts, 0.0);
    for (std::size_t rank = 0; rank < n_experts; ++rank) {
        const std::size_t expert_id = (rank * 37u + perm_shift) % n_experts;
        hist[expert_id] = 1.0 / std::pow(static_cast<double>(rank + 1), s);
    }
    return hist;
}

void test_default_off_and_env_gating() {
    ::unsetenv(kLayerKnapsackCacheEnvVar);
    CHECK(!layer_knapsack_cache_enabled(), "Env var unset must default to OFF");

    const std::size_t n_layers = 8;
    const std::size_t n_experts = 32;
    const std::uint64_t blob_sz = 1024ull * 1024ull;  // 1 MiB
    std::vector<std::vector<double>> freq(n_layers);
    std::vector<std::uint64_t> blobs(n_layers, blob_sz);
    for (std::size_t l = 0; l < n_layers; ++l) {
        const double s = (l < 4) ? 1.5 : 0.4;
        freq[l] = make_zipf_histogram(n_experts, s, l * 3u);
    }

    LayerKnapsackConfig cfg;
    cfg.n_layers = n_layers;
    cfg.n_experts = n_experts;
    cfg.vram_budget_bytes = (n_layers * n_experts * blob_sz * 50ull) / 100ull;  // 50% budget
    cfg.min_slots_per_layer = 2;
    cfg.max_slots_per_layer = n_experts;
    cfg.use_env_gate = true;

    const LayerKnapsackPlan off_plan = plan_layer_knapsack_cache(cfg, freq, blobs);
    CHECK(!off_plan.enabled, "Plan must be disabled when env var is unset");
    CHECK(off_plan.delta_kld == 0.0, "Delta-KLD must be strictly 0.0");
    CHECK(off_plan.slots_per_layer == off_plan.uniform_slots_per_layer,
          "Disabled plan must fall back to uniform slot allocation");
    CHECK(off_plan.active_used_bytes == off_plan.uniform_used_bytes,
          "Disabled active_used_bytes must equal uniform_used_bytes");
    CHECK(std::fabs(off_plan.active_hit_rate - off_plan.uniform_hit_rate) < 1e-12,
          "Disabled active_hit_rate must equal uniform_hit_rate");
    CHECK(off_plan.active_used_bytes <= cfg.vram_budget_bytes,
          "Uniform allocation must stay within VRAM budget");

    // Explicit "0" must also keep it OFF.
    ::setenv(kLayerKnapsackCacheEnvVar, "0", 1);
    CHECK(!layer_knapsack_cache_enabled(), "STRATA_LAYER_KNAPSACK_CACHE=0 must be OFF");
    const LayerKnapsackPlan zero_plan = plan_layer_knapsack_cache(cfg, freq, blobs);
    CHECK(!zero_plan.enabled, "Plan must be disabled when env var is 0");
    CHECK(zero_plan.slots_per_layer == zero_plan.uniform_slots_per_layer,
          "Env=0 plan must fall back to uniform allocation");

    // Explicit "1" enables knapsack.
    ::setenv(kLayerKnapsackCacheEnvVar, "1", 1);
    CHECK(layer_knapsack_cache_enabled(), "STRATA_LAYER_KNAPSACK_CACHE=1 must be ON");
    const LayerKnapsackPlan on_plan = plan_layer_knapsack_cache(cfg, freq, blobs);
    CHECK(on_plan.enabled, "Plan must be enabled when env var is 1");
    CHECK(on_plan.delta_kld == 0.0, "Enabled plan Delta-KLD must remain strictly 0.0");
    CHECK(on_plan.slots_per_layer == on_plan.knapsack_slots_per_layer,
          "Enabled plan must use knapsack slot allocation");
    CHECK(on_plan.knapsack_hit_rate > on_plan.uniform_hit_rate,
          "Knapsack hit rate must beat uniform on skewed/flat mix");
    ::unsetenv(kLayerKnapsackCacheEnvVar);

    std::printf("[PASS] test_default_off_and_env_gating: unset=OFF, 0=OFF, 1=ON, delta_kld=%.1f\n",
                off_plan.delta_kld);
}

void test_qwen4_40x256_heterogeneous_zipf() {
    ::setenv(kLayerKnapsackCacheEnvVar, "1", 1);

    const std::size_t n_layers = 40;
    const std::size_t n_experts = 256;
    // Realistic Qwen4-35B-A3B Q4_K expert blob size (~1.5 MiB per expert)
    const std::uint64_t blob_sz = 1572864ull;
    const std::uint64_t full_bytes = static_cast<std::uint64_t>(n_layers) * n_experts * blob_sz;
    const std::uint64_t budget_bytes = (full_bytes * 60ull) / 100ull;  // 60% total VRAM budget

    std::vector<std::vector<double>> freq(n_layers);
    std::vector<std::uint64_t> blobs(n_layers, blob_sz);

    // Early (0..9) and late (30..39) layers: highly skewed Zipf s=1.4
    // Middle (10..29) layers: flatter Zipf s=0.6
    for (std::size_t l = 0; l < n_layers; ++l) {
        const bool skewed = (l < 10 || l >= 30);
        const double s = skewed ? 1.4 : 0.6;
        freq[l] = make_zipf_histogram(n_experts, s, l * 7u);
    }

    LayerKnapsackConfig cfg;
    cfg.n_layers = n_layers;
    cfg.n_experts = n_experts;
    cfg.vram_budget_bytes = budget_bytes;
    cfg.min_slots_per_layer = 16;
    cfg.max_slots_per_layer = 240;
    cfg.use_env_gate = true;

    const LayerKnapsackPlan plan = plan_layer_knapsack_cache(cfg, freq, blobs);

    CHECK(plan.enabled, "Knapsack must be enabled");
    CHECK(plan.delta_kld == 0.0, "Delta-KLD must be strictly 0.0");
    CHECK(plan.uniform_used_bytes <= budget_bytes, "Uniform bytes must stay within budget");
    CHECK(plan.knapsack_used_bytes <= budget_bytes, "Knapsack bytes must stay within budget");
    CHECK(plan.knapsack_hit_rate > plan.uniform_hit_rate,
          "Knapsack hit rate must strictly beat uniform hit rate");
    CHECK(plan.miss_reduction_pct > 0.0, "Miss reduction must be strictly positive");
    CHECK(plan.slots_per_layer.size() == n_layers, "slots_per_layer size mismatch");
    CHECK(plan.resident_experts.size() == n_layers, "resident_experts size mismatch");

    std::size_t skewed_slots_sum = 0;
    std::size_t flat_slots_sum = 0;
    std::size_t min_assigned = n_experts;
    std::size_t max_assigned = 0;
    std::uint64_t recomputed_bytes = 0;

    for (std::size_t l = 0; l < n_layers; ++l) {
        const std::size_t k = plan.slots_per_layer[l];
        CHECK(k >= cfg.min_slots_per_layer, "Layer violated min_slots_per_layer floor");
        CHECK(k <= cfg.max_slots_per_layer, "Layer violated max_slots_per_layer cap");
        CHECK(plan.resident_experts[l].size() == k, "resident_experts[l] size mismatch");

        std::set<std::uint32_t> uniq(plan.resident_experts[l].begin(),
                                     plan.resident_experts[l].end());
        CHECK(uniq.size() == k, "Duplicate expert IDs in resident_experts");
        for (std::uint32_t eid : plan.resident_experts[l]) {
            CHECK(eid < n_experts, "Expert ID out of range");
        }

        recomputed_bytes += static_cast<std::uint64_t>(k) * blobs[l];
        min_assigned = std::min(min_assigned, k);
        max_assigned = std::max(max_assigned, k);
        if (l < 10 || l >= 30) {
            skewed_slots_sum += k;
        } else {
            flat_slots_sum += k;
        }
    }

    CHECK(recomputed_bytes == plan.knapsack_used_bytes, "Used bytes accounting mismatch");
    CHECK(recomputed_bytes <= budget_bytes, "Recomputed bytes exceed budget");
    // Flatter middle layers have heavier tails -> knapsack should allocate MORE slots to middle layers
    // and fewer slots to highly skewed early/late layers (which saturate quickly with fewer experts).
    const double avg_skewed_slots = static_cast<double>(skewed_slots_sum) / 20.0;
    const double avg_flat_slots = static_cast<double>(flat_slots_sum) / 20.0;
    CHECK(avg_flat_slots > avg_skewed_slots,
          "Knapsack should reallocate tail slots from skewed early/late layers to flatter middle layers");

    ::unsetenv(kLayerKnapsackCacheEnvVar);

    std::printf(
        "[PASS] test_qwen4_40x256_heterogeneous_zipf:\n"
        "  budget_bytes       = %llu (60%% of %llu)\n"
        "  uniform_used_bytes = %llu\n"
        "  knapsack_used_bytes= %llu\n"
        "  uniform_hit_rate   = %.6f (%.4f%%)\n"
        "  knapsack_hit_rate  = %.6f (%.4f%%)\n"
        "  hit_rate_gain_pp   = +%.4f pp\n"
        "  miss_reduction_pct = %.4f%%\n"
        "  slots_range        = [%zu, %zu] (avg skewed=%.2f, avg flat=%.2f)\n"
        "  delta_kld          = %.1f\n",
        static_cast<unsigned long long>(budget_bytes),
        static_cast<unsigned long long>(full_bytes),
        static_cast<unsigned long long>(plan.uniform_used_bytes),
        static_cast<unsigned long long>(plan.knapsack_used_bytes),
        plan.uniform_hit_rate,
        plan.uniform_hit_rate * 100.0,
        plan.knapsack_hit_rate,
        plan.knapsack_hit_rate * 100.0,
        (plan.knapsack_hit_rate - plan.uniform_hit_rate) * 100.0,
        plan.miss_reduction_pct,
        min_assigned,
        max_assigned,
        avg_skewed_slots,
        avg_flat_slots,
        plan.delta_kld);
}

void test_small_3layer_bruteforce_exact_optimality() {
    const std::size_t n_layers = 3;
    const std::size_t n_experts = 16;
    const std::uint64_t blob_sz = 1024ull;  // equal per-layer blob size -> concave greedy is globally exact
    const std::size_t min_s = 2;
    const std::size_t max_s = 12;
    const std::size_t total_slots_budget = 21;  // 7 slots/layer uniform average
    const std::uint64_t budget_bytes = total_slots_budget * blob_sz;

    std::vector<std::vector<double>> freq(n_layers);
    freq[0] = make_zipf_histogram(n_experts, 1.6, 1u);
    freq[1] = make_zipf_histogram(n_experts, 0.4, 5u);
    freq[2] = make_zipf_histogram(n_experts, 1.0, 9u);
    std::vector<std::uint64_t> blobs(n_layers, blob_sz);

    LayerKnapsackConfig cfg;
    cfg.n_layers = n_layers;
    cfg.n_experts = n_experts;
    cfg.vram_budget_bytes = budget_bytes;
    cfg.min_slots_per_layer = min_s;
    cfg.max_slots_per_layer = max_s;
    cfg.use_env_gate = false;
    cfg.force_enable = true;

    const LayerKnapsackPlan plan = plan_layer_knapsack_cache(cfg, freq, blobs);

    // Exhaustive brute-force search over all valid (k0, k1, k2)
    const auto ranked = detail::normalize_and_rank(n_layers, n_experts, freq);
    double brute_best_hit = -1.0;
    std::vector<std::size_t> brute_best_slots(3, 0);

    for (std::size_t k0 = min_s; k0 <= max_s; ++k0) {
        for (std::size_t k1 = min_s; k1 <= max_s; ++k1) {
            for (std::size_t k2 = min_s; k2 <= max_s; ++k2) {
                const std::uint64_t cost = (k0 + k1 + k2) * blob_sz;
                if (cost > budget_bytes) {
                    continue;
                }
                const std::vector<std::size_t> s = {k0, k1, k2};
                const double hr = detail::evaluate_hit_rate(ranked, s);
                if (hr > brute_best_hit) {
                    brute_best_hit = hr;
                    brute_best_slots = s;
                }
            }
        }
    }

    CHECK(plan.knapsack_used_bytes <= budget_bytes, "3-layer knapsack exceeded budget");
    CHECK(std::fabs(plan.knapsack_hit_rate - brute_best_hit) < 1e-12,
          "3-layer knapsack did not match exact brute-force optimum");
    CHECK(plan.knapsack_hit_rate > plan.uniform_hit_rate,
          "3-layer knapsack must beat uniform");

    std::printf(
        "[PASS] test_small_3layer_bruteforce_exact_optimality:\n"
        "  uniform_hit_rate  = %.6f (slots=[%zu,%zu,%zu])\n"
        "  knapsack_hit_rate = %.6f (slots=[%zu,%zu,%zu])\n"
        "  brute_best_hit    = %.6f (slots=[%zu,%zu,%zu])\n"
        "  abs_error         = %.3e\n"
        "  miss_reduction    = %.4f%%\n",
        plan.uniform_hit_rate,
        plan.uniform_slots_per_layer[0],
        plan.uniform_slots_per_layer[1],
        plan.uniform_slots_per_layer[2],
        plan.knapsack_hit_rate,
        plan.knapsack_slots_per_layer[0],
        plan.knapsack_slots_per_layer[1],
        plan.knapsack_slots_per_layer[2],
        brute_best_hit,
        brute_best_slots[0],
        brute_best_slots[1],
        brute_best_slots[2],
        std::fabs(plan.knapsack_hit_rate - brute_best_hit),
        plan.miss_reduction_pct);
}

void test_heterogeneous_blob_bytes() {
    // Mixed-precision layers: layer 0 has smaller blobs (Q3), layer 1 has larger blobs (Q6), layer 2 (Q4).
    const std::size_t n_layers = 3;
    const std::size_t n_experts = 16;
    std::vector<std::vector<double>> freq(n_layers);
    for (std::size_t l = 0; l < n_layers; ++l) {
        freq[l] = make_zipf_histogram(n_experts, 0.9, l * 2u);
    }
    std::vector<std::uint64_t> blobs = {512ull, 2048ull, 1024ull};
    const std::uint64_t budget_bytes = 24576ull;

    LayerKnapsackConfig cfg;
    cfg.n_layers = n_layers;
    cfg.n_experts = n_experts;
    cfg.vram_budget_bytes = budget_bytes;
    cfg.min_slots_per_layer = 1;
    cfg.max_slots_per_layer = n_experts;
    cfg.use_env_gate = false;
    cfg.force_enable = true;

    const LayerKnapsackPlan plan = plan_layer_knapsack_cache(cfg, freq, blobs);
    CHECK(plan.knapsack_used_bytes <= budget_bytes, "Heterogeneous knapsack exceeded budget");
    CHECK(plan.knapsack_hit_rate > plan.uniform_hit_rate,
          "Heterogeneous knapsack must beat uniform by favoring higher prob/byte layers");
    CHECK(plan.knapsack_slots_per_layer[0] > plan.knapsack_slots_per_layer[1],
          "Smaller blob layer with identical skew should receive more slots");

    std::printf(
        "[PASS] test_heterogeneous_blob_bytes:\n"
        "  uniform_hit_rate  = %.6f (used=%llu/%llu)\n"
        "  knapsack_hit_rate = %.6f (used=%llu/%llu, slots=[%zu,%zu,%zu])\n"
        "  miss_reduction    = %.4f%%\n",
        plan.uniform_hit_rate,
        static_cast<unsigned long long>(plan.uniform_used_bytes),
        static_cast<unsigned long long>(budget_bytes),
        plan.knapsack_hit_rate,
        static_cast<unsigned long long>(plan.knapsack_used_bytes),
        static_cast<unsigned long long>(budget_bytes),
        plan.knapsack_slots_per_layer[0],
        plan.knapsack_slots_per_layer[1],
        plan.knapsack_slots_per_layer[2],
        plan.miss_reduction_pct);
}

}  // namespace

int main() {
    test_default_off_and_env_gating();
    test_qwen4_40x256_heterogeneous_zipf();
    test_small_3layer_bruteforce_exact_optimality();
    test_heterogeneous_blob_bytes();
    std::printf("ALL PR16 PKG H1 KNAPSACK TESTS PASSED.\n");
    return 0;
}
