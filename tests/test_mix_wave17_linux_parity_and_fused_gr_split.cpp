// Wave 17 C++20 verification:
//   1. gfx11_extra.hpp Linux ROCm 10.2 STRATA_GFX1101_V7=1 parity (omits Windows PAL & GPU_MAX_HW_QUEUES=1).
//   2. Linux SYS_futex zero-mutex fast_wake_ Dekker handshake stress test (matching pool.cpp exact protocol).
#include "strata/core/gfx11_extra.hpp"

#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <linux/futex.h>
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace {

int g_fails = 0;
#define CHECK(c)                                                              \
    do {                                                                      \
        if (!(c)) {                                                           \
            std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #c);         \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

bool has_kv(const std::vector<std::pair<std::string, std::string>>& t, const char* k, const char* v) {
    for (const auto& kv : t) {
        if (kv.first == k && kv.second == v) return true;
    }
    return false;
}

bool has_key(const std::vector<std::pair<std::string, std::string>>& t, const char* k) {
    for (const auto& kv : t) {
        if (kv.first == k) return true;
    }
    return false;
}

void test_gfx1101_v7_linux_parity() {
    using namespace strata::core;
    unsetenv("STRATA_GFX11_DEFAULTS");
    unsetenv("STRATA_DEFAULTS");
    unsetenv("STRATA_GFX1101_V7");

    // Unset: Linux stays at exact 24 switches, Windows at 26.
    const auto lin_def = gfx11_discrete_exact_env("gfx1101", false, false);
    const auto win_def = gfx11_discrete_exact_env("gfx1101", false, true);
    CHECK(lin_def.size() == 24);
    CHECK(win_def.size() == 26);
    CHECK(!has_key(lin_def, "STRATA_PLE_RAM_NOPIN"));
    CHECK(!has_key(lin_def, "GPU_MAX_HW_QUEUES"));

    // Opt-in STRATA_GFX1101_V7=1: Linux gets the 6 Linux-valid ROCm 10.2 flags (total 30),
    // explicitly omitting GPU_MAX_HW_QUEUES=1, PAL_ALWAYS_RESIDENT, GPU_ENABLE_PAL_SDMA.
    setenv("STRATA_GFX1101_V7", "1", 1);
    const auto lin_v7 = gfx11_discrete_exact_env("gfx1101", false, false);
    const auto win_v7 = gfx11_discrete_exact_env("gfx1101", false, true);
    CHECK(lin_v7.size() == 30);
    CHECK(win_v7.size() == 34);

    CHECK(has_kv(lin_v7, "STRATA_PLE_RAM_NOPIN", "1"));
    CHECK(has_kv(lin_v7, "STRATA_PCIE_MIN1", "1"));
    CHECK(has_kv(lin_v7, "GPU_STREAMOPS_CP_WAIT", "1"));
    CHECK(has_kv(lin_v7, "HSA_ENABLE_SDMA_GPU_POLL", "1"));
    CHECK(has_kv(lin_v7, "HIP_FORCE_DEV_KERNARG", "1"));
    CHECK(has_kv(lin_v7, "HSA_ENABLE_MWAITX", "0"));

    CHECK(!has_key(lin_v7, "GPU_MAX_HW_QUEUES"));
    CHECK(!has_key(lin_v7, "PAL_ALWAYS_RESIDENT"));
    CHECK(!has_key(lin_v7, "GPU_ENABLE_PAL_SDMA"));
    CHECK(!has_key(lin_v7, "STRATA_VERIFY_ASYNC_LAUNCH"));

    unsetenv("STRATA_GFX1101_V7");
}

#if defined(__linux__)
inline void linux_futex_wait(std::atomic<uint32_t>* addr, uint32_t expected) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) >= 4,
                  "Linux SYS_futex requires a 4-byte aligned 32-bit atomic word");
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAIT_PRIVATE, expected, nullptr, nullptr, 0);
}

inline void linux_futex_wake_all(std::atomic<uint32_t>* addr) noexcept {
    static_assert(sizeof(std::atomic<uint32_t>) == sizeof(uint32_t) && alignof(std::atomic<uint32_t>) >= 4,
                  "Linux SYS_futex requires a 4-byte aligned 32-bit atomic word");
    ::syscall(SYS_futex, reinterpret_cast<uint32_t*>(addr), FUTEX_WAKE_PRIVATE, INT_MAX, nullptr, nullptr, 0);
}

void test_linux_futex_fast_wake_dekker() {
    constexpr int kWorkers = 6;
    constexpr int kEpochs = 150;
    std::atomic<uint32_t> epoch{0};
    std::atomic<int> sleepers{0};
    std::atomic<bool> stop{false};
    std::atomic<int> done_in_epoch{0};
    std::atomic<int> total_runs{0};

    auto publish = [&]() {
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleepers.load(std::memory_order_seq_cst) != 0) {
            linux_futex_wake_all(&epoch);
        }
    };

    std::vector<std::thread> threads;
    threads.reserve(kWorkers);
    for (int id = 0; id < kWorkers; ++id) {
        threads.emplace_back([&]() {
            uint32_t seen = 0;
            for (;;) {
                while (epoch.load(std::memory_order_acquire) == seen) {
                    if (stop.load(std::memory_order_relaxed)) return;
                    ::sched_yield();
                    sleepers.fetch_add(1, std::memory_order_seq_cst);
                    if (epoch.load(std::memory_order_seq_cst) == seen && !stop.load(std::memory_order_acquire)) {
                        linux_futex_wait(&epoch, seen);
                    }
                    sleepers.fetch_sub(1, std::memory_order_relaxed);
                }
                if (stop.load(std::memory_order_acquire)) return;
                seen = epoch.load(std::memory_order_acquire);
                total_runs.fetch_add(1, std::memory_order_relaxed);
                done_in_epoch.fetch_add(1, std::memory_order_release);
            }
        });
    }

    for (int e = 0; e < kEpochs; ++e) {
        done_in_epoch.store(0, std::memory_order_release);
        publish();
        while (done_in_epoch.load(std::memory_order_acquire) < kWorkers) {
            ::sched_yield();
        }
    }

    stop.store(true, std::memory_order_release);
    publish();
    for (auto& t : threads) t.join();

    CHECK(total_runs.load() == kWorkers * kEpochs);
    CHECK(sleepers.load() == 0);
}
#endif

}  // namespace

int main() {
    test_gfx1101_v7_linux_parity();
#if defined(__linux__)
    test_linux_futex_fast_wake_dekker();
#endif
    if (g_fails != 0) {
        std::fprintf(stderr, "test_mix_wave17_linux_parity_and_fused_gr_split: %d FAIL(s)\n", g_fails);
        return 1;
    }
    std::printf("test_mix_wave17_linux_parity_and_fused_gr_split: OK\n");
    return 0;
}
