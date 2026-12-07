// SPDX-License-Identifier: MIT
// engine/tests/core/linux_mem_tune_test.cpp
//
// Wave U8 unit tests for STRATA_LINUX_PLE_MLOCK=1 bare-metal Linux memory tuning:
//   - Default-OFF env gate
//   - /proc/meminfo (MemAvailable:, MemTotal:) parser + synthetic fixture file
//   - /sys/kernel/mm/transparent_hugepage/enabled parser ([always] / [madvise] / [never])
//   - 2.5 GiB headroom floor enforcement on 32 GB RAM for the 14.31 GiB Q5_1 PLE table
//   - RLIMIT_MEMLOCK gating (unlimited vs sufficient vs insufficient -> MADV_WILLNEED-only)
//   - Page-range alignment helper
//   - Live Linux mmap madvise(MADV_WILLNEED) / mlock() / munlock() smoke test

#include "strata/platform/linux_mem_tune.hpp"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;
namespace lmt = strata::platform::linux_mem_tune;

void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    assert(static_cast<bool>(f));
    f << s;
}

fs::path make_temp_dir() {
    const long pid =
#if defined(__linux__)
        static_cast<long>(::getpid());
#else
        12345L;
#endif
    fs::path dir = fs::temp_directory_path() / ("strata_linux_mem_tune_test_" + std::to_string(pid));
    fs::remove_all(dir);
    fs::create_directories(dir);
    return dir;
}

void test_env_gate_default_off() {
    assert(!lmt::ple_mlock_env_enabled(""));
    assert(!lmt::ple_mlock_env_enabled("0"));
    assert(!lmt::ple_mlock_env_enabled("true"));
    assert(!lmt::ple_mlock_env_enabled("10"));
    assert(lmt::ple_mlock_env_enabled("1"));

#if defined(__linux__)
    ::unsetenv("STRATA_LINUX_PLE_MLOCK");
    assert(!lmt::ple_mlock_env_enabled());
    assert(!lmt::LinuxMemTuneConfig::from_env().enabled);

    ::setenv("STRATA_LINUX_PLE_MLOCK", "0", 1);
    assert(!lmt::ple_mlock_env_enabled());

    ::setenv("STRATA_LINUX_PLE_MLOCK", "1", 1);
    assert(lmt::ple_mlock_env_enabled());
    assert(lmt::LinuxMemTuneConfig::from_env().enabled);

    ::unsetenv("STRATA_LINUX_PLE_MLOCK");
    assert(!lmt::ple_mlock_env_enabled());
#endif
}

void test_meminfo_and_thp_parsing() {
    // 32 GiB total (33554432 kB), 20.5 GiB available (21495808 kB)
    const std::string sample_meminfo =
        "MemTotal:       33554432 kB\n"
        "MemFree:         4194304 kB\n"
        "MemAvailable:   21495808 kB\n"
        "Buffers:          524288 kB\n";
    uint64_t avail = 0, total = 0;
    assert(lmt::parse_meminfo_text(sample_meminfo, avail, total));
    assert(total == 32ULL * lmt::kGiB);
    assert(avail == 20ULL * lmt::kGiB + 512ULL * lmt::kMiB);

    // Missing MemAvailable must return false
    uint64_t bad_avail = 123, bad_total = 456;
    assert(!lmt::parse_meminfo_text("MemTotal: 33554432 kB\nMemFree: 1024 kB\n", bad_avail, bad_total));
    assert(bad_avail == 0);
    assert(bad_total == 32ULL * lmt::kGiB);

    // THP enabled modes
    assert(lmt::parse_thp_enabled_text("[always] madvise never\n") == lmt::ThpMode::Always);
    assert(lmt::parse_thp_enabled_text("always [madvise] never\n") == lmt::ThpMode::Madvise);
    assert(lmt::parse_thp_enabled_text("always madvise [never]\n") == lmt::ThpMode::Never);
    assert(lmt::parse_thp_enabled_text("always madvise never\n") == lmt::ThpMode::Unknown);
    assert(lmt::parse_thp_enabled_text("") == lmt::ThpMode::Unknown);
}

void test_synthetic_fixture_probe() {
    const fs::path tmp = make_temp_dir();
    lmt::ProbePaths paths;
    paths.proc_meminfo = (tmp / "meminfo").string();
    paths.thp_enabled = (tmp / "thp_enabled").string();

    write_text(paths.proc_meminfo,
               "MemTotal:       33554432 kB\n"
               "MemAvailable:   19922944 kB\n");  // 19.0 GiB
    write_text(paths.thp_enabled, "always [madvise] never\n");

    const lmt::LinuxMemEnv env = lmt::probe_linux_mem_env(paths);
    assert(env.meminfo_ok);
    assert(env.mem_total_bytes == 32ULL * lmt::kGiB);
    assert(env.mem_available_bytes == 19ULL * lmt::kGiB);
    assert(env.thp_mode == lmt::ThpMode::Madvise);
    assert(env.page_size >= 4096ULL);

    fs::remove_all(tmp);
}

void test_headroom_floor_and_rlimit_policy_32gb() {
    // Verify exact 2.5 GiB floor and ~14.31 GiB Q5_1 PLE table constants
    assert(lmt::kDefaultHeadroomFloorBytes == 2560ULL * lmt::kMiB);
    assert(lmt::kQ51PleTableBytes == 15365245501ULL);

    lmt::LinuxMemEnv env;
    env.meminfo_ok = true;
    env.mem_total_bytes = 32ULL * lmt::kGiB;
    env.rlimit_ok = true;
    env.rlimit_memlock_soft = lmt::kUnlimited;
    env.rlimit_memlock_hard = lmt::kUnlimited;
    env.thp_mode = lmt::ThpMode::Madvise;

    // 1. Default OFF -> refused even with plenty of RAM
    {
        lmt::LinuxMemTuneConfig cfg;
        cfg.enabled = false;
        env.mem_available_bytes = 24ULL * lmt::kGiB;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::DisabledByEnv);
        assert(!plan.should_madvise_willneed);
        assert(!plan.should_madvise_hugepage);
        assert(!plan.should_mlock);
    }

    lmt::LinuxMemTuneConfig cfg;
    cfg.enabled = true;

    // 2. 32 GB RAM with 20.0 GiB MemAvailable -> 20.0 - 2.5 = 17.5 GiB >= 14.31 GiB -> approve both + THP MADV_HUGEPAGE
    {
        env.mem_available_bytes = 20ULL * lmt::kGiB;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::ApplyWillneedAndMlock);
        assert(plan.should_madvise_willneed);
        assert(plan.should_madvise_hugepage);
        assert(plan.should_mlock);
        assert(plan.max_safe_lock_bytes == 20ULL * lmt::kGiB - lmt::kDefaultHeadroomFloorBytes);
    }

    // 3. Exact 2.5 GiB boundary: MemAvailable == 14.31 GiB + 2.5 GiB -> allowed
    {
        env.mem_available_bytes = lmt::kQ51PleTableBytes + lmt::kDefaultHeadroomFloorBytes;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::ApplyWillneedAndMlock);
        assert(plan.should_madvise_willneed);
        assert(plan.should_mlock);
    }

    // 4. 1 byte below the 2.5 GiB headroom floor -> refused (neither madvise nor mlock)
    {
        env.mem_available_bytes = lmt::kQ51PleTableBytes + lmt::kDefaultHeadroomFloorBytes - 1ULL;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::RefusedInsufficientHeadroom);
        assert(!plan.should_madvise_willneed);
        assert(!plan.should_madvise_hugepage);
        assert(!plan.should_mlock);
    }

    // 5. Tight 32 GB host with 16.0 GiB MemAvailable (< 16.81 GiB needed) -> refused
    {
        env.mem_available_bytes = 16ULL * lmt::kGiB;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::RefusedInsufficientHeadroom);
        assert(!plan.should_madvise_willneed);
        assert(!plan.should_mlock);
    }

    // 6. MemAvailable < 2.5 GiB floor -> saturates max_safe_lock_bytes at 0 (no underflow)
    {
        env.mem_available_bytes = 1ULL * lmt::kGiB;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::RefusedInsufficientHeadroom);
        assert(plan.max_safe_lock_bytes == 0ULL);
        assert(!plan.should_madvise_willneed);
        assert(!plan.should_mlock);
    }

    // 7. Headroom OK (22 GiB), but RLIMIT_MEMLOCK is default 64 KiB -> MADV_WILLNEED only, skip mlock
    {
        env.mem_available_bytes = 22ULL * lmt::kGiB;
        env.rlimit_memlock_soft = 64ULL * lmt::kKiB;
        env.thp_mode = lmt::ThpMode::Always;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::ApplyWillneedOnlyRlimitLow);
        assert(plan.should_madvise_willneed);
        assert(!plan.should_madvise_hugepage);  // THP already [always]
        assert(!plan.should_mlock);
    }

    // 8. Finite RLIMIT_MEMLOCK == 16 GiB (>= 14.31 GiB) with THP [never] -> both MADV_WILLNEED & mlock, no MADV_HUGEPAGE
    {
        env.mem_available_bytes = 22ULL * lmt::kGiB;
        env.rlimit_memlock_soft = 16ULL * lmt::kGiB;
        env.thp_mode = lmt::ThpMode::Never;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, env, cfg);
        assert(plan.decision == lmt::TuneDecision::ApplyWillneedAndMlock);
        assert(plan.should_madvise_willneed);
        assert(!plan.should_madvise_hugepage);
        assert(plan.should_mlock);
    }

    // 9. Unreadable /proc/meminfo -> refused
    {
        lmt::LinuxMemEnv bad_env = env;
        bad_env.meminfo_ok = false;
        const auto plan = lmt::plan_ple_mem_tune(lmt::kQ51PleTableBytes, bad_env, cfg);
        assert(plan.decision == lmt::TuneDecision::RefusedMeminfoUnavailable);
        assert(!plan.should_madvise_willneed);
        assert(!plan.should_mlock);
    }
}

void test_page_alignment() {
    void* unaligned = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x10000123ULL));
    const auto r = lmt::align_range_to_page(unaligned, 5000ULL, 4096ULL);
    assert(reinterpret_cast<std::uintptr_t>(r.addr) == 0x10000000ULL);
    // 0x123 + 5000 = 291 + 5000 = 5291 -> rounds up to 2 * 4096 = 8192
    assert(r.length == 8192ULL);

    void* aligned = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x20000000ULL));
    const auto r2 = lmt::align_range_to_page(aligned, 4096ULL, 4096ULL);
    assert(r2.addr == aligned);
    assert(r2.length == 4096ULL);

    const auto r3 = lmt::align_range_to_page(nullptr, 4096ULL, 4096ULL);
    assert(r3.addr == nullptr && r3.length == 0ULL);
}

void test_live_linux_mmap_apply() {
#if defined(__linux__)
    const uint64_t ps = lmt::host_page_size();
    const uint64_t sz = ps * 4ULL;  // 16 KiB on 4 KiB pages
    void* buf = ::mmap(nullptr, static_cast<std::size_t>(sz), PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(buf != MAP_FAILED);

    // Probe real host /proc/meminfo & RLIMIT_MEMLOCK
    const lmt::LinuxMemEnv live_env = lmt::probe_linux_mem_env();
    assert(live_env.meminfo_ok);
    assert(live_env.mem_available_bytes > 0);
    assert(live_env.rlimit_ok);

    // With enabled=false, nothing is called
    {
        lmt::LinuxMemTuneConfig cfg;
        cfg.enabled = false;
        const auto res = lmt::apply_ple_mem_tune_with_env(buf, sz, live_env, cfg);
        assert(res.plan.decision == lmt::TuneDecision::DisabledByEnv);
        assert(!res.madvise_willneed_called);
        assert(!res.mlock_called);
    }

    // With enabled=true and synthetic headroom OK, exercise real madvise(MADV_WILLNEED) + optional mlock()
    {
        lmt::LinuxMemEnv test_env = live_env;
        test_env.mem_available_bytes = lmt::kDefaultHeadroomFloorBytes + sz + lmt::kGiB;
        lmt::LinuxMemTuneConfig cfg;
        cfg.enabled = true;

        const auto res = lmt::apply_ple_mem_tune_with_env(buf, sz, test_env, cfg);
        assert(res.madvise_willneed_called);
        assert(res.madvise_willneed_ok);

        if (res.plan.should_mlock) {
            assert(res.mlock_called);
            if (res.mlock_ok) {
                assert(res.locked_bytes == sz);
                assert(lmt::unlock_ple_region(buf, sz, ps));
            }
        } else {
            assert(res.plan.decision == lmt::TuneDecision::ApplyWillneedOnlyRlimitLow);
            assert(!res.mlock_called);
        }
    }

    // Null pointer guard
    {
        lmt::LinuxMemTuneConfig cfg;
        cfg.enabled = true;
        const auto res = lmt::apply_ple_mem_tune_with_env(nullptr, sz, live_env, cfg);
        assert(res.plan.decision == lmt::TuneDecision::InvalidRange);
        assert(!res.madvise_willneed_called);
        assert(!res.mlock_called);
    }

    assert(::munmap(buf, static_cast<std::size_t>(sz)) == 0);
#endif
}

}  // namespace

int main() {
    test_env_gate_default_off();
    test_meminfo_and_thp_parsing();
    test_synthetic_fixture_probe();
    test_headroom_floor_and_rlimit_policy_32gb();
    test_page_alignment();
    test_live_linux_mmap_apply();
    std::printf("linux_mem_tune_test: ALL 6 SUITES PASSED\n");
    return 0;
}
