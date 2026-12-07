// SPDX-License-Identifier: MIT
// engine/include/strata/platform/linux_mem_tune.hpp
//
// Wave U8: Opt-in bare-metal Linux memory-tuning helper for the 14.31 GiB Q5_1 PLE table
// (STRATA_LINUX_PLE_MLOCK=1, default OFF).
//
// Inspects:
//   1. RLIMIT_MEMLOCK (via getrlimit)
//   2. /proc/meminfo (MemAvailable:, MemTotal:)
//   3. /sys/kernel/mm/transparent_hugepage/enabled ([always] / [madvise] / [never])
//
// Enforces a safe 2.5 GiB headroom floor on 32 GB RAM before applying madvise(MADV_WILLNEED)
// and mlock() on the PLE mapping. Header-only C++17; portable across OSes for unit testing.
#pragma once

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>

#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

namespace strata::platform::linux_mem_tune {

inline constexpr uint64_t kKiB = 1024ULL;
inline constexpr uint64_t kMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kUnlimited = ~uint64_t{0};

/// Safe RAM headroom floor on 32 GB bare-metal Linux hosts: 2.5 GiB (2,684,354,560 bytes).
inline constexpr uint64_t kDefaultHeadroomFloorBytes = 2560ULL * kMiB;

/// Reference footprint of the Q5_1 Per-Layer Embedding (PLE) table (~14.31 GiB).
inline constexpr uint64_t kQ51PleTableBytes = 15365245501ULL;

/// Opt-in environment gate: STRATA_LINUX_PLE_MLOCK=1 (default OFF).
inline bool ple_mlock_env_enabled(const char* env_override = nullptr) noexcept {
    const char* v = env_override != nullptr ? env_override : std::getenv("STRATA_LINUX_PLE_MLOCK");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

enum class ThpMode {
    Unknown = 0,
    Always,
    Madvise,
    Never,
};

inline const char* thp_mode_name(ThpMode m) noexcept {
    switch (m) {
        case ThpMode::Always:  return "always";
        case ThpMode::Madvise: return "madvise";
        case ThpMode::Never:   return "never";
        case ThpMode::Unknown:
        default:               return "unknown";
    }
}

enum class TuneDecision {
    DisabledByEnv = 0,
    UnsupportedPlatform,
    InvalidRange,
    RefusedMeminfoUnavailable,
    RefusedInsufficientHeadroom,
    ApplyWillneedOnlyRlimitLow,
    ApplyWillneedAndMlock,
};

inline const char* tune_decision_name(TuneDecision d) noexcept {
    switch (d) {
        case TuneDecision::DisabledByEnv:               return "disabled_by_env";
        case TuneDecision::UnsupportedPlatform:         return "unsupported_platform";
        case TuneDecision::InvalidRange:                return "invalid_range";
        case TuneDecision::RefusedMeminfoUnavailable:   return "refused_meminfo_unavailable";
        case TuneDecision::RefusedInsufficientHeadroom: return "refused_insufficient_headroom";
        case TuneDecision::ApplyWillneedOnlyRlimitLow:  return "apply_willneed_only_rlimit_low";
        case TuneDecision::ApplyWillneedAndMlock:       return "apply_willneed_and_mlock";
        default:                                        return "unknown";
    }
}

struct ProbePaths {
    std::string proc_meminfo = "/proc/meminfo";
    std::string thp_enabled = "/sys/kernel/mm/transparent_hugepage/enabled";
};

struct LinuxMemEnv {
    bool meminfo_ok = false;
    uint64_t mem_total_bytes = 0;
    uint64_t mem_available_bytes = 0;

    bool rlimit_ok = false;
    uint64_t rlimit_memlock_soft = 0;   ///< kUnlimited when RLIM_INFINITY
    uint64_t rlimit_memlock_hard = 0;   ///< kUnlimited when RLIM_INFINITY

    ThpMode thp_mode = ThpMode::Unknown;
    uint64_t page_size = 4096ULL;
};

struct LinuxMemTuneConfig {
    bool enabled = false;                                      ///< caller sets from ple_mlock_env_enabled()
    uint64_t headroom_floor_bytes = kDefaultHeadroomFloorBytes;///< 2.5 GiB default floor
    bool allow_thp_madvise = true;                             ///< issue MADV_HUGEPAGE when THP is [madvise]

    static LinuxMemTuneConfig from_env() noexcept {
        LinuxMemTuneConfig cfg;
        cfg.enabled = ple_mlock_env_enabled();
        return cfg;
    }
};

struct PleTunePlan {
    TuneDecision decision = TuneDecision::DisabledByEnv;
    bool should_madvise_willneed = false;
    bool should_madvise_hugepage = false;
    bool should_mlock = false;

    uint64_t requested_bytes = 0;
    uint64_t headroom_floor_bytes = kDefaultHeadroomFloorBytes;
    uint64_t mem_available_bytes = 0;
    uint64_t max_safe_lock_bytes = 0;      ///< max(0, mem_available_bytes - headroom_floor_bytes)
    uint64_t rlimit_memlock_soft = 0;
    ThpMode thp_mode = ThpMode::Unknown;
    std::string note;
};

struct PleTuneResult {
    PleTunePlan plan;
    bool madvise_willneed_called = false;
    bool madvise_willneed_ok = false;
    int madvise_willneed_errno = 0;

    bool madvise_hugepage_called = false;
    bool madvise_hugepage_ok = false;
    int madvise_hugepage_errno = 0;

    bool mlock_called = false;
    bool mlock_ok = false;
    int mlock_errno = 0;

    uint64_t locked_bytes = 0;
    std::string note;
};

struct AlignedRange {
    void* addr = nullptr;
    uint64_t length = 0;
};

/// Parses `/proc/meminfo` text for `MemAvailable:` and `MemTotal:` (values in kB -> bytes).
inline bool parse_meminfo_text(const std::string& text,
                               uint64_t& mem_available_bytes,
                               uint64_t& mem_total_bytes) noexcept {
    mem_available_bytes = 0;
    mem_total_bytes = 0;
    bool saw_avail = false;

    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1) {
            mem_available_bytes = static_cast<uint64_t>(kb) * kKiB;
            saw_avail = true;
        } else if (std::sscanf(line.c_str(), "MemTotal: %llu kB", &kb) == 1) {
            mem_total_bytes = static_cast<uint64_t>(kb) * kKiB;
        }
    }
    return saw_avail;
}

/// Reads `/proc/meminfo` (or a synthetic fixture path) for `MemAvailable:` and `MemTotal:`.
inline bool read_meminfo(uint64_t& mem_available_bytes,
                         uint64_t& mem_total_bytes,
                         const std::string& path = "/proc/meminfo") {
    std::ifstream f(path);
    if (!f) {
        mem_available_bytes = 0;
        mem_total_bytes = 0;
        return false;
    }
    std::ostringstream oss;
    oss << f.rdbuf();
    return parse_meminfo_text(oss.str(), mem_available_bytes, mem_total_bytes);
}

/// Parses `/sys/kernel/mm/transparent_hugepage/enabled` text (e.g. `always [madvise] never`).
inline ThpMode parse_thp_enabled_text(const std::string& text) noexcept {
    const auto lb = text.find('[');
    if (lb == std::string::npos) return ThpMode::Unknown;
    const auto rb = text.find(']', lb + 1);
    if (rb == std::string::npos || rb <= lb + 1) return ThpMode::Unknown;
    const std::string active = text.substr(lb + 1, rb - lb - 1);
    if (active == "always")  return ThpMode::Always;
    if (active == "madvise") return ThpMode::Madvise;
    if (active == "never")   return ThpMode::Never;
    return ThpMode::Unknown;
}

/// Reads `/sys/kernel/mm/transparent_hugepage/enabled` (or a synthetic fixture path).
inline ThpMode read_thp_enabled(const std::string& path = "/sys/kernel/mm/transparent_hugepage/enabled") {
    std::ifstream f(path);
    if (!f) return ThpMode::Unknown;
    std::ostringstream oss;
    oss << f.rdbuf();
    return parse_thp_enabled_text(oss.str());
}

/// Queries `RLIMIT_MEMLOCK` on Linux. Returns false on non-Linux or syscall error.
inline bool query_rlimit_memlock(uint64_t& soft_bytes, uint64_t& hard_bytes) noexcept {
    soft_bytes = 0;
    hard_bytes = 0;
#if defined(__linux__)
    struct rlimit rl{};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) {
        return false;
    }
    soft_bytes = (rl.rlim_cur == RLIM_INFINITY) ? kUnlimited : static_cast<uint64_t>(rl.rlim_cur);
    hard_bytes = (rl.rlim_max == RLIM_INFINITY) ? kUnlimited : static_cast<uint64_t>(rl.rlim_max);
    return true;
#else
    return false;
#endif
}

/// Returns host page size in bytes (4096 fallback).
inline uint64_t host_page_size() noexcept {
#if defined(__linux__)
    const long ps = ::sysconf(_SC_PAGESIZE);
    return (ps > 0) ? static_cast<uint64_t>(ps) : 4096ULL;
#else
    return 4096ULL;
#endif
}

/// Probes `/proc/meminfo`, `RLIMIT_MEMLOCK`, and `/sys/kernel/mm/transparent_hugepage/enabled`.
inline LinuxMemEnv probe_linux_mem_env(const ProbePaths& paths = {}) {
    LinuxMemEnv env;
    env.meminfo_ok = read_meminfo(env.mem_available_bytes, env.mem_total_bytes, paths.proc_meminfo);
    env.rlimit_ok = query_rlimit_memlock(env.rlimit_memlock_soft, env.rlimit_memlock_hard);
    env.thp_mode = read_thp_enabled(paths.thp_enabled);
    env.page_size = host_page_size();
    return env;
}

/// Aligns `[ptr, ptr + bytes)` outward to `page_size` boundaries for `madvise`/`mlock`.
inline AlignedRange align_range_to_page(void* ptr, uint64_t bytes, uint64_t page_size) noexcept {
    AlignedRange out;
    if (ptr == nullptr || bytes == 0) return out;
    if (page_size == 0 || (page_size & (page_size - 1)) != 0) {
        page_size = 4096ULL;
    }
    const auto raw_addr = reinterpret_cast<std::uintptr_t>(ptr);
    const std::uintptr_t mask = static_cast<std::uintptr_t>(page_size - 1);
    const std::uintptr_t start = raw_addr & ~mask;
    const uint64_t prefix = static_cast<uint64_t>(raw_addr - start);
    if (bytes > (UINT64_MAX - prefix)) return out;
    const uint64_t span = prefix + bytes;
    const uint64_t rem = span & (page_size - 1);
    if (rem != 0 && span > (UINT64_MAX - (page_size - rem))) return out;
    const uint64_t aligned_len = (rem == 0) ? span : (span + (page_size - rem));

    out.addr = reinterpret_cast<void*>(start);
    out.length = aligned_len;
    return out;
}

/// Pure policy planner: evaluates env gate, 2.5 GiB headroom floor, RLIMIT_MEMLOCK, and THP mode.
inline PleTunePlan plan_ple_mem_tune(uint64_t table_bytes,
                                     const LinuxMemEnv& env,
                                     const LinuxMemTuneConfig& cfg) {
    PleTunePlan plan;
    plan.requested_bytes = table_bytes;
    plan.headroom_floor_bytes = cfg.headroom_floor_bytes;
    plan.mem_available_bytes = env.mem_available_bytes;
    plan.rlimit_memlock_soft = env.rlimit_memlock_soft;
    plan.thp_mode = env.thp_mode;

    if (!cfg.enabled) {
        plan.decision = TuneDecision::DisabledByEnv;
        plan.note = "STRATA_LINUX_PLE_MLOCK is OFF (default); skipping madvise/mlock";
        return plan;
    }

    if (table_bytes == 0) {
        plan.decision = TuneDecision::InvalidRange;
        plan.note = "PLE table size is 0 bytes; nothing to tune";
        return plan;
    }

    if (!env.meminfo_ok) {
        plan.decision = TuneDecision::RefusedMeminfoUnavailable;
        plan.note = "cannot read MemAvailable from /proc/meminfo; refusing madvise/mlock";
        return plan;
    }

    plan.max_safe_lock_bytes =
        (env.mem_available_bytes > cfg.headroom_floor_bytes)
            ? (env.mem_available_bytes - cfg.headroom_floor_bytes)
            : 0ULL;

    if (table_bytes > plan.max_safe_lock_bytes) {
        plan.decision = TuneDecision::RefusedInsufficientHeadroom;
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "refused PLE tune: need %.2f GiB + %.2f GiB headroom floor, but MemAvailable is %.2f GiB (THP=%s)",
            static_cast<double>(table_bytes) / static_cast<double>(kGiB),
            static_cast<double>(cfg.headroom_floor_bytes) / static_cast<double>(kGiB),
            static_cast<double>(env.mem_available_bytes) / static_cast<double>(kGiB),
            thp_mode_name(env.thp_mode));
        plan.note = buf;
        return plan;
    }

    // Headroom floor satisfied: MADV_WILLNEED (and optional MADV_HUGEPAGE when THP is [madvise]) is safe.
    plan.should_madvise_willneed = true;
    plan.should_madvise_hugepage = cfg.allow_thp_madvise && (env.thp_mode == ThpMode::Madvise);

    const bool rlimit_allows =
        env.rlimit_ok &&
        (env.rlimit_memlock_soft == kUnlimited || env.rlimit_memlock_soft >= table_bytes);

    if (!rlimit_allows) {
        plan.decision = TuneDecision::ApplyWillneedOnlyRlimitLow;
        plan.should_mlock = false;
        char buf[256];
        std::snprintf(
            buf, sizeof(buf),
            "headroom OK (MemAvailable=%.2f GiB, floor=%.2f GiB, THP=%s), but RLIMIT_MEMLOCK (%llu B) < %.2f GiB; "
            "applying MADV_WILLNEED only (raise ulimit -l / LimitMEMLOCK=infinity for mlock)",
            static_cast<double>(env.mem_available_bytes) / static_cast<double>(kGiB),
            static_cast<double>(cfg.headroom_floor_bytes) / static_cast<double>(kGiB),
            thp_mode_name(env.thp_mode),
            static_cast<unsigned long long>(env.rlimit_memlock_soft),
            static_cast<double>(table_bytes) / static_cast<double>(kGiB));
        plan.note = buf;
        return plan;
    }

    plan.decision = TuneDecision::ApplyWillneedAndMlock;
    plan.should_mlock = true;
    char buf[256];
    std::snprintf(
        buf, sizeof(buf),
        "approved MADV_WILLNEED + mlock for %.2f GiB (MemAvailable=%.2f GiB, floor=%.2f GiB, THP=%s)",
        static_cast<double>(table_bytes) / static_cast<double>(kGiB),
        static_cast<double>(env.mem_available_bytes) / static_cast<double>(kGiB),
        static_cast<double>(cfg.headroom_floor_bytes) / static_cast<double>(kGiB),
        thp_mode_name(env.thp_mode));
    plan.note = buf;
    return plan;
}

/// Applies the planned Linux memory tuning (`MADV_HUGEPAGE`, `MADV_WILLNEED`, `mlock`) using a supplied `LinuxMemEnv`.
inline PleTuneResult apply_ple_mem_tune_with_env(void* ptr,
                                                 uint64_t table_bytes,
                                                 const LinuxMemEnv& env,
                                                 const LinuxMemTuneConfig& cfg = LinuxMemTuneConfig::from_env()) {
    PleTuneResult res;
    res.plan = plan_ple_mem_tune(table_bytes, env, cfg);
    res.note = res.plan.note;

    if (ptr == nullptr && cfg.enabled && table_bytes > 0) {
        res.plan.decision = TuneDecision::InvalidRange;
        res.plan.should_madvise_willneed = false;
        res.plan.should_madvise_hugepage = false;
        res.plan.should_mlock = false;
        res.note = "PLE mapping pointer is null; skipping madvise/mlock";
        return res;
    }

    if (!res.plan.should_madvise_willneed && !res.plan.should_mlock) {
        return res;
    }

#if !defined(__linux__)
    res.plan.decision = TuneDecision::UnsupportedPlatform;
    res.plan.should_madvise_willneed = false;
    res.plan.should_madvise_hugepage = false;
    res.plan.should_mlock = false;
    res.note = "linux_mem_tune is only active on Linux hosts";
    return res;
#else
    const AlignedRange range = align_range_to_page(ptr, table_bytes, env.page_size);
    if (range.addr == nullptr || range.length == 0) {
        res.plan.decision = TuneDecision::InvalidRange;
        res.note = "failed to page-align PLE mapping range";
        return res;
    }

#if defined(MADV_HUGEPAGE)
    if (res.plan.should_madvise_hugepage) {
        res.madvise_hugepage_called = true;
        if (::madvise(range.addr, static_cast<std::size_t>(range.length), MADV_HUGEPAGE) == 0) {
            res.madvise_hugepage_ok = true;
        } else {
            res.madvise_hugepage_errno = errno;
        }
    }
#endif

    if (res.plan.should_madvise_willneed) {
        res.madvise_willneed_called = true;
        if (::madvise(range.addr, static_cast<std::size_t>(range.length), MADV_WILLNEED) == 0) {
            res.madvise_willneed_ok = true;
        } else {
            res.madvise_willneed_errno = errno;
        }
    }

    if (res.plan.should_mlock) {
        res.mlock_called = true;
        if (::mlock(range.addr, static_cast<std::size_t>(range.length)) == 0) {
            res.mlock_ok = true;
            res.locked_bytes = range.length;
        } else {
            res.mlock_errno = errno;
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s (mlock failed: errno=%d %s)",
                          res.plan.note.c_str(), res.mlock_errno, std::strerror(res.mlock_errno));
            res.note = buf;
        }
    }

    return res;
#endif
}

/// Probes the live Linux host and applies PLE memory tuning when `STRATA_LINUX_PLE_MLOCK=1`.
inline PleTuneResult apply_ple_mem_tune(void* ptr,
                                        uint64_t table_bytes,
                                        const LinuxMemTuneConfig& cfg = LinuxMemTuneConfig::from_env(),
                                        const ProbePaths& paths = {}) {
    if (!cfg.enabled) {
        LinuxMemEnv empty_env;
        return apply_ple_mem_tune_with_env(ptr, table_bytes, empty_env, cfg);
    }
    const LinuxMemEnv env = probe_linux_mem_env(paths);
    return apply_ple_mem_tune_with_env(ptr, table_bytes, env, cfg);
}

/// Best-effort `munlock` for a previously locked PLE range.
inline bool unlock_ple_region(void* ptr, uint64_t table_bytes, uint64_t page_size = host_page_size()) noexcept {
#if defined(__linux__)
    const AlignedRange range = align_range_to_page(ptr, table_bytes, page_size);
    if (range.addr == nullptr || range.length == 0) return false;
    return ::munlock(range.addr, static_cast<std::size_t>(range.length)) == 0;
#else
    (void)ptr;
    (void)table_bytes;
    (void)page_size;
    return false;
#endif
}

}  // namespace strata::platform::linux_mem_tune
