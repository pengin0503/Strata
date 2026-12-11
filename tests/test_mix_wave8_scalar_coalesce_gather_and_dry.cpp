#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "engine/src/mix/mix_lossless_sampler.hpp"

using strata::mix::LosslessSampler;

namespace {

// Reference implementation matching the pre-Wave-8 unordered_set / unordered_map DRY penalty
void apply_dry_penalty_ref(
    std::vector<float>& logits,
    const std::vector<int32_t>& history,
    float dry_multiplier,
    float dry_base = 1.75f,
    int dry_allowed_length = 2,
    int dry_penalty_last_n = 256,
    const std::vector<int32_t>& sequence_breakers = {}) {
    if (logits.empty() || !std::isfinite(dry_multiplier) || dry_multiplier <= 0.0f ||
        !std::isfinite(dry_base) || dry_base <= 0.0f || history.size() < 2) {
        return;
    }
    const int eff_allowed = std::max(1, dry_allowed_length);
    static constexpr size_t kMaxDryWindow = 4096;
    const size_t eff_window = (dry_penalty_last_n > 0)
                                  ? std::min(static_cast<size_t>(dry_penalty_last_n), kMaxDryWindow)
                                  : kMaxDryWindow;
    const size_t vocab_size = logits.size();
    const size_t window_start =
        (history.size() > eff_window) ? (history.size() - eff_window) : 0;
    const size_t end_idx = history.size() - 1;
    const int32_t last_token = history[end_idx];

    std::unordered_set<int32_t> breakers(sequence_breakers.begin(), sequence_breakers.end());
    if (breakers.find(last_token) != breakers.end()) {
        return;
    }

    std::unordered_map<int32_t, int> max_match_len;
    for (size_t idx = window_start; idx < end_idx; ++idx) {
        if (history[idx] != last_token) {
            continue;
        }
        const int32_t next_tok = history[idx + 1];
        if (next_tok < 0 || static_cast<size_t>(next_tok) >= vocab_size) {
            continue;
        }
        if (breakers.find(next_tok) != breakers.end()) {
            continue;
        }
        int match_len = 1;
        size_t back_a = idx;
        size_t back_b = end_idx;
        while (back_a > window_start && back_b > window_start) {
            --back_a;
            --back_b;
            if (history[back_a] != history[back_b]) break;
            if (breakers.find(history[back_a]) != breakers.end()) break;
            ++match_len;
        }
        if (match_len >= eff_allowed) {
            auto it = max_match_len.find(next_tok);
            if (it == max_match_len.end() || match_len > it->second) {
                max_match_len[next_tok] = match_len;
            }
        }
    }

    constexpr double kMaxPenalty = 1e30;
    for (const auto& kv : max_match_len) {
        const int32_t tid = kv.first;
        const int exponent = kv.second - eff_allowed;
        const double raw_penalty =
            static_cast<double>(dry_multiplier) *
            std::pow(static_cast<double>(dry_base), static_cast<double>(exponent));
        const float penalty = (!std::isfinite(raw_penalty) || raw_penalty > kMaxPenalty)
                                  ? static_cast<float>(kMaxPenalty)
                                  : static_cast<float>(raw_penalty);
        float& score = logits[static_cast<size_t>(tid)];
        if (std::isfinite(score)) {
            score -= penalty;
        }
    }
}

void assert_bit_identical(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(uint32_t));
        std::memcpy(&ub, &b[i], sizeof(uint32_t));
        if (std::isnan(a[i]) && std::isnan(b[i])) continue;
        assert(ua == ub);
    }
}

// Host simulation of Wave 8 gather_rows_f32 (chunked 32 rows per kernarg packet)
void simulate_gather_rows_f32(
    const float* src, float* dst, const int* h_row_idx, int n_rows, int D) {
    for (int base = 0; base < n_rows; base += 32) {
        const int chunk = std::min(32, n_rows - base);
        int idx[32]{};
        for (int j = 0; j < chunk; ++j) idx[j] = h_row_idx[base + j];
        for (int r = 0; r < chunk; ++r) {
            const float* sr = src + static_cast<size_t>(idx[r]) * D;
            float* dr = dst + static_cast<size_t>(base + r) * D;
            std::memcpy(dr, sr, static_cast<size_t>(D) * sizeof(float));
        }
    }
}

void test_dry_parity() {
    std::mt19937 rng(20261211);
    std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
    const size_t V = 4096;
    std::vector<float> base_logits(V);
    for (size_t i = 0; i < V; ++i) base_logits[i] = dist(rng);
    base_logits[11] = std::numeric_limits<float>::quiet_NaN();
    base_logits[12] = std::numeric_limits<float>::infinity();
    base_logits[13] = -std::numeric_limits<float>::infinity();

    // Case 1: empty breakers + repeated n-grams
    {
        std::vector<int32_t> hist = {5, 6, 7, 10, 5, 6, 7, 11, 5, 6, 7, 12, 1, 2, 5, 6, 7};
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 0.8f, 1.75f, 2, 256, {});
        apply_dry_penalty_ref(b, hist, 0.8f, 1.75f, 2, 256, {});
        assert_bit_identical(a, b);
    }

    // Case 2: small breakers (<=32), including breaker mid-match and at next_tok
    {
        std::vector<int32_t> hist = {99, 5, 6, 7, 10, 42, 6, 7, 20, 99, 5, 6, 7, 42, 99, 5, 6, 7};
        std::vector<int32_t> breakers = {42, 100, 101, 102};
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 0.8f, 1.75f, 2, 256, breakers);
        apply_dry_penalty_ref(b, hist, 0.8f, 1.75f, 2, 256, breakers);
        assert_bit_identical(a, b);
    }

    // Case 3: breaker at last_token -> early exit
    {
        std::vector<int32_t> hist = {1, 2, 42, 3, 1, 2, 42};
        std::vector<int32_t> breakers = {42};
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 0.8f, 1.75f, 2, 256, breakers);
        apply_dry_penalty_ref(b, hist, 0.8f, 1.75f, 2, 256, breakers);
        assert_bit_identical(a, b);
        assert_bit_identical(a, base_logits);
    }

    // Case 4: large breakers (>32, with duplicates) -> sorted binary_search path
    {
        std::vector<int32_t> breakers;
        for (int i = 0; i < 64; ++i) breakers.push_back(500 + (i % 45));
        std::vector<int32_t> hist;
        for (int r = 0; r < 10; ++r) {
            hist.push_back(505);
            hist.push_back(10);
            hist.push_back(20);
            hist.push_back(30 + r);
        }
        hist.push_back(505);
        hist.push_back(10);
        hist.push_back(20);
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 1.1f, 1.75f, 2, 256, breakers);
        apply_dry_penalty_ref(b, hist, 1.1f, 1.75f, 2, 256, breakers);
        assert_bit_identical(a, b);
    }

    // Case 5: >32 distinct matched next_tok values (overflow from stack array to thread_local vector)
    {
        std::vector<int32_t> hist;
        for (int k = 0; k < 50; ++k) {
            hist.push_back(7);
            hist.push_back(8);
            hist.push_back(100 + k);
        }
        // Repeat a few with longer match to test max update on overflow path
        hist.push_back(6);
        hist.push_back(7);
        hist.push_back(8);
        hist.push_back(145);
        hist.push_back(6);
        hist.push_back(7);
        hist.push_back(8);
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 0.8f, 1.75f, 2, 512, {999});
        apply_dry_penalty_ref(b, hist, 0.8f, 1.75f, 2, 512, {999});
        assert_bit_identical(a, b);
    }

    // Case 6: huge exponent clamped to kMaxPenalty (1e30)
    {
        std::vector<int32_t> hist(400, 77);
        hist[200] = 88;
        auto a = base_logits, b = base_logits;
        LosslessSampler::apply_dry_penalty(a, hist, 1.0f, 10.0f, 1, 512, {});
        apply_dry_penalty_ref(b, hist, 1.0f, 10.0f, 1, 512, {});
        assert_bit_identical(a, b);
    }
}

void test_dry_perf() {
    std::mt19937 rng(99);
    const size_t V = 248320;
    std::vector<float> logits(V, 1.0f);
    std::vector<int32_t> hist(256);
    for (size_t i = 0; i < 256; ++i) hist[i] = static_cast<int32_t>((i * 13) % 64);
    std::vector<int32_t> breakers = {10, 13, 32, 46, 58, 59, 60, 61};

    constexpr int kIters = 4000;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        LosslessSampler::apply_dry_penalty(logits, hist, 0.8f, 1.75f, 2, 256, breakers);
    }
    auto t1 = std::chrono::steady_clock::now();

    std::vector<float> logits_ref(V, 1.0f);
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < kIters; ++i) {
        apply_dry_penalty_ref(logits_ref, hist, 0.8f, 1.75f, 2, 256, breakers);
    }
    auto t3 = std::chrono::steady_clock::now();

    assert_bit_identical(logits, logits_ref);
    const double us_new = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
    const double us_old = std::chrono::duration<double, std::micro>(t3 - t2).count() / kIters;
    std::cout << "DRY penalty avg: old=" << us_old << " us -> new=" << us_new
              << " us (" << (us_old / std::max(1e-9, us_new)) << "x faster)\n";
    assert(us_new < us_old);
}

void test_gather_rows_parity() {
    const int total_rows = 128;
    const int D = 2048;
    std::vector<float> src(static_cast<size_t>(total_rows) * D);
    for (size_t i = 0; i < src.size(); ++i) src[i] = static_cast<float>(i % 997) * 0.125f;

    // Non-contiguous >32 rows (45 rows -> 2 chunks: 32 + 13)
    std::vector<int> row_idx;
    for (int i = 0; i < 45; ++i) row_idx.push_back((i * 7 + 3) % total_rows);

    std::vector<float> dst(row_idx.size() * D, -1.0f);
    simulate_gather_rows_f32(src.data(), dst.data(), row_idx.data(), static_cast<int>(row_idx.size()), D);

    for (size_t j = 0; j < row_idx.size(); ++j) {
        const float* expected = src.data() + static_cast<size_t>(row_idx[j]) * D;
        const float* actual = dst.data() + j * D;
        assert(std::memcmp(expected, actual, static_cast<size_t>(D) * sizeof(float)) == 0);
    }
}

}  // namespace

int main() {
    test_dry_parity();
    test_dry_perf();
    test_gather_rows_parity();
    std::cout << "Wave 8 C++ tests PASS\n";
    return 0;
}
