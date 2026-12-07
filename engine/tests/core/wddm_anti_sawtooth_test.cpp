// tests/core/wddm_anti_sawtooth_test.cpp - Unit tests for STRATA_WDDM_ANTI_SAWTOOTH=1 rules & WddmDxgiReclaimTracker.
#include "strata/core/wddm_anti_sawtooth.hpp"

#include <cstdlib>
#include <limits>
#include <cstdint>
#include <cstdio>

#define STRATA_TEST_CHECK(cond)                                                              \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            std::fprintf(stderr, "%s:%d: FAILED: %s\n", __FILE__, __LINE__, #cond);         \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)

int main() {
    using namespace strata::core;

    // 1. Default-OFF opt-in gate
    STRATA_TEST_CHECK(!wddm_anti_sawtooth_enabled("0"));
    STRATA_TEST_CHECK(!wddm_anti_sawtooth_enabled(""));
    STRATA_TEST_CHECK(!wddm_anti_sawtooth_enabled("10"));
    STRATA_TEST_CHECK(wddm_anti_sawtooth_enabled("1"));

    // 2. Single-margin reserve rules
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "") == 768);
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 2100, "") == 2100);  // never lowers larger vision reserve
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(true, 512, "") == 512);    // explicit --vram-reserve-mib respected
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "512") == 512);
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "100") == kWddmAntiSawtoothMinReserveMib);
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "9999") == kWddmAntiSawtoothMaxReserveMib);

    // 3. WddmDxgiReclaimTracker stale-DXGI anti-sawtooth scenario (RX 7800 XT 16 GiB)
    constexpr uint64_t GiB = 1ULL << 30;
    WddmDxgiReclaimTracker tr;
    tr.reset();

    // Steady state: 15 GiB budget, 13 GiB usage -> 2 GiB free
    STRATA_TEST_CHECK(tr.observe_dxgi_free(15 * GiB, 13 * GiB, 16 * GiB) == 2 * GiB);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == 0);

    // ExpertCache::close() frees 10 GiB, but DXGI CurrentUsage lags at 13 GiB
    tr.on_free(10 * GiB);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == 10 * GiB);
    // Effective usage = 13 - 10 = 3 GiB -> free = 12 GiB (prevents sawtooth shrink spiral!)
    STRATA_TEST_CHECK(tr.observe_dxgi_free(15 * GiB, 13 * GiB, 16 * GiB) == 12 * GiB);

    // WDDM reclaims 4 GiB (usage drops 13 -> 9 GiB): pending shrinks 10 -> 6 GiB, effective usage stays 3 GiB
    STRATA_TEST_CHECK(tr.observe_dxgi_free(15 * GiB, 9 * GiB, 16 * GiB) == 12 * GiB);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == 6 * GiB);

    // ExpertCache::open() re-allocates 9 GiB: consumes remaining 6 GiB pending credit
    tr.on_alloc(9 * GiB);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == 0);

    // Clamping: pending cannot exceed current_usage_bytes
    tr.on_free(20 * GiB);
    STRATA_TEST_CHECK(tr.observe_dxgi_free(15 * GiB, 4 * GiB, 16 * GiB) == 15 * GiB);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == 4 * GiB);

    // 4. Edge cases: invalid/negative reserve env, usage > budget underflow guard, budget == 0, uint64 overflow saturation
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "abc") == kWddmAntiSawtoothDefaultReserveMib);
    STRATA_TEST_CHECK(wddm_anti_sawtooth_reserve_mib(false, 256, "-100") == kWddmAntiSawtoothMinReserveMib);

    tr.reset();
    STRATA_TEST_CHECK(tr.observe_dxgi_free(10 * GiB, 14 * GiB, 16 * GiB) == 0ULL);
    STRATA_TEST_CHECK(tr.observe_dxgi_free(0ULL, 4 * GiB, 16 * GiB) == 0ULL);
    tr.on_free(std::numeric_limits<uint64_t>::max());
    tr.on_free(4096ULL);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == std::numeric_limits<uint64_t>::max());
    tr.on_alloc(0ULL);
    STRATA_TEST_CHECK(tr.pending_reclaim_bytes() == std::numeric_limits<uint64_t>::max());

    std::printf("wddm_anti_sawtooth_test: ok\n");
    return 0;
}
