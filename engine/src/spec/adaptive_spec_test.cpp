// src/spec/adaptive_spec_test.cpp - Unit tests for UnbiasedAdaptiveSpecController & AdaptiveSpecController.
#include "strata/spec/sam_drafter.hpp"

#include <cmath>
#include <cstdio>
#include <random>

namespace {
int g_fails = 0;
#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        ++g_fails; \
    } \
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
}  // namespace

int main() {
    using namespace strata::spec;

    {
        std::mt19937 rng1(42), rng2(42);
        UnbiasedAdaptiveSpecController c2, c6;
        c2.configure(2, 2, 2);
        c6.configure(6, 6, 6);
        double sum2 = 0.0, sum6 = 0.0;
        for (int i = 0; i < 400; ++i) {
            c2.observe(2, sim_accept(rng1, 2, 0.70f));
            c6.observe(6, sim_accept(rng2, 6, 0.70f));
            if (i >= 50) {
                sum2 += c2.estimated_p();
                sum6 += c6.estimated_p();
            }
        }
        const double avg2 = sum2 / 350.0, avg6 = sum6 / 350.0;
        CHECK(std::fabs(avg2 - 0.70) < 0.04);
        CHECK(std::fabs(avg6 - 0.70) < 0.04);
        CHECK(std::fabs(avg2 - avg6) < 0.04);
    }

    {
        std::mt19937 rng(100);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = ctl.current_k;
            ctl.observe(k, sim_accept(rng, k, 0.492f));
        }
        CHECK(ctl.current_k <= 2);
    }

    {
        std::mt19937 rng(200);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        for (int i = 0; i < 80; ++i) {
            const int k = ctl.current_k;
            ctl.observe(k, sim_accept(rng, k, 0.78f));
        }
        CHECK(ctl.current_k >= 4);
    }

    {
        std::mt19937 rng(300);
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 6);
        int switches = 0;
        int prev = ctl.current_k;
        auto run_phase = [&](int steps, float p) {
            for (int i = 0; i < steps; ++i) {
                const int k = ctl.current_k;
                ctl.observe(k, sim_accept(rng, k, p));
                if (ctl.current_k != prev) { ++switches; prev = ctl.current_k; }
            }
        };
        run_phase(64, 0.45f);
        CHECK(ctl.current_k <= 2);
        run_phase(64, 0.80f);
        CHECK(ctl.current_k >= 4);
        run_phase(64, 0.45f);
        CHECK(ctl.current_k <= 2);
        CHECK(switches <= 16);
    }

    {
        UnbiasedAdaptiveSpecController ctl;
        ctl.configure(3, 1, 5);
        for (int i = 0; i < 7; ++i) {
            ctl.observe(3, 3);
            CHECK(ctl.current_k == 3);
        }
        ctl.observe(3, 3);
        CHECK(ctl.current_k == 4);
        ctl.observe(0, 0);
        ctl.observe(4, 99);
        CHECK(ctl.current_k <= 5);
        ctl.reset_for_request();
        CHECK(ctl.current_k == 3 && ctl.steps_since_switch == 0);
    }

    if (g_fails == 0) std::printf("adaptive_spec_test: OK\n");
    return g_fails == 0 ? 0 : 1;
}
