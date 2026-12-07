#ifndef STRATA_CORE_MINICPM5_RUNTIME_FLAGS_HPP
#define STRATA_CORE_MINICPM5_RUNTIME_FLAGS_HPP

// engine/include/strata/core/minicpm5_runtime_flags.hpp
//
// PR #22: MiniCPM5-15B-A2.5B + DSpark on RX 7800 XT 16GB (gfx1101)
// Header-only C++17 runtime opt-in flags utility.
//
// All 12 optimization flags are strictly default-OFF (false / 0 when unset, "", "0",
// or any value other than exact "1"). Cached once on first access via std::call_once
// and synchronized with std::atomic<bool> so hot-path checks are lock-free.

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::minicpm5 {

inline constexpr const char* kEnvRdna3Fa          = "STRATA_MINICPM5_RDNA3_FA";
inline constexpr const char* kEnvMoeRdna3         = "STRATA_MINICPM5_MOE_RDNA3";
inline constexpr const char* kEnvDualStream       = "STRATA_MINICPM5_DUAL_STREAM";
inline constexpr const char* kEnvNtMall           = "STRATA_MINICPM5_NT_MALL";
inline constexpr const char* kEnvPrefetchRoute    = "STRATA_MINICPM5_PREFETCH_ROUTE";
inline constexpr const char* kEnvDspark           = "STRATA_MINICPM5_DSPARK";
inline constexpr const char* kEnvOctaveKv         = "STRATA_MINICPM5_OCTAVE_KV";
inline constexpr const char* kEnvHotsetRebalance  = "STRATA_MINICPM5_HOTSET_REBALANCE";
inline constexpr const char* kEnvZen5ColdExpert   = "STRATA_MINICPM5_ZEN5_COLD_EXPERT";
inline constexpr const char* kEnvTrustKlTopk      = "STRATA_MINICPM5_TRUSTKL_TOPK";
inline constexpr const char* kEnvMonomoe          = "STRATA_MINICPM5_MONOMOE";
inline constexpr const char* kEnvOsTune           = "STRATA_MINICPM5_OS_TUNE";

inline constexpr const char* kEnvTrustKlKMin      = "STRATA_MINICPM5_TRUSTKL_K_MIN";
inline constexpr const char* kEnvDsparkQuantMode  = "STRATA_MINICPM5_DSPARK_QUANT";

inline constexpr int   kBaseTopK                  = 16;
inline constexpr int   kDefaultTrustKlKMin        = 12;
inline constexpr float kDefaultExpertWeightsScale = 3.66f;

enum class DSparkQuantMode : std::uint8_t {
    Bf16  = 0,
    Q4_K_M = 1,
};

struct RuntimeFlags {
    bool rdna3_fa          = false;
    bool moe_rdna3         = false;
    bool dual_stream       = false;
    bool nt_mall           = false;
    bool prefetch_route    = false;
    bool dspark            = false;
    bool octave_kv         = false;
    bool hotset_rebalance  = false;
    bool zen5_cold_expert  = false;
    bool trustkl_topk      = false;
    bool monomoe           = false;
    bool os_tune           = false;

    int             trustkl_k_min_val = kDefaultTrustKlKMin;
    DSparkQuantMode dspark_quant      = DSparkQuantMode::Bf16;

    bool any_enabled() const noexcept {
        return rdna3_fa || moe_rdna3 || dual_stream || nt_mall ||
               prefetch_route || dspark || octave_kv || hotset_rebalance ||
               zen5_cold_expert || trustkl_topk || monomoe || os_tune;
    }
};

namespace detail {

inline const char* read_env_cstr(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* val = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return val;
}

// Strict opt-in parser: ONLY exact "1" enables; unset, "", "0", or anything else -> false.
inline bool parse_opt_in_flag(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline int parse_trustkl_k_min() noexcept {
    const char* v = read_env_cstr(kEnvTrustKlKMin);
    if (v == nullptr || v[0] == '\0') {
        return kDefaultTrustKlKMin;
    }
    char* end = nullptr;
    const long parsed = std::strtol(v, &end, 10);
    if (end == v || *end != '\0') {
        return kDefaultTrustKlKMin;
    }
    if (parsed < kDefaultTrustKlKMin) {
        return kDefaultTrustKlKMin;
    }
    if (parsed > kBaseTopK) {
        return kBaseTopK;
    }
    return static_cast<int>(parsed);
}

inline DSparkQuantMode parse_dspark_quant_mode() noexcept {
    const char* v = read_env_cstr(kEnvDsparkQuantMode);
    if (v == nullptr || v[0] == '\0') {
        return DSparkQuantMode::Bf16;
    }
    if (std::strcmp(v, "q4_k_m") == 0 || std::strcmp(v, "Q4_K_M") == 0) {
        return DSparkQuantMode::Q4_K_M;
    }
    return DSparkQuantMode::Bf16;
}

struct FlagCache {
    std::once_flag once;
    std::atomic<bool> initialized{false};
    RuntimeFlags cached{};
};

inline FlagCache& cache() noexcept {
    static FlagCache instance;
    return instance;
}

inline void init_cache() noexcept {
    FlagCache& c = cache();
    std::call_once(c.once, [&c]() noexcept {
        RuntimeFlags f{};
        f.rdna3_fa         = parse_opt_in_flag(kEnvRdna3Fa);
        f.moe_rdna3        = parse_opt_in_flag(kEnvMoeRdna3);
        f.dual_stream      = parse_opt_in_flag(kEnvDualStream);
        f.nt_mall          = parse_opt_in_flag(kEnvNtMall);
        f.prefetch_route   = parse_opt_in_flag(kEnvPrefetchRoute);
        f.dspark           = parse_opt_in_flag(kEnvDspark);
        f.octave_kv        = parse_opt_in_flag(kEnvOctaveKv);
        f.hotset_rebalance = parse_opt_in_flag(kEnvHotsetRebalance);
        f.zen5_cold_expert = parse_opt_in_flag(kEnvZen5ColdExpert);
        f.trustkl_topk     = parse_opt_in_flag(kEnvTrustKlTopk);
        f.monomoe          = parse_opt_in_flag(kEnvMonomoe);
        f.os_tune          = parse_opt_in_flag(kEnvOsTune);
        f.trustkl_k_min_val = parse_trustkl_k_min();
        f.dspark_quant      = parse_dspark_quant_mode();
        c.cached = f;
        c.initialized.store(true, std::memory_order_release);
    });
}

}  // namespace detail

inline const RuntimeFlags& flags() noexcept {
    detail::FlagCache& c = detail::cache();
    if (!c.initialized.load(std::memory_order_acquire)) {
        detail::init_cache();
    }
    return c.cached;
}

inline bool rdna3_fa() noexcept         { return flags().rdna3_fa; }
inline bool moe_rdna3() noexcept        { return flags().moe_rdna3; }
inline bool dual_stream() noexcept      { return flags().dual_stream; }
inline bool nt_mall() noexcept          { return flags().nt_mall; }
inline bool prefetch_route() noexcept   { return flags().prefetch_route; }
inline bool dspark() noexcept           { return flags().dspark; }
inline bool octave_kv() noexcept        { return flags().octave_kv; }
inline bool hotset_rebalance() noexcept { return flags().hotset_rebalance; }
inline bool zen5_cold_expert() noexcept { return flags().zen5_cold_expert; }
inline bool trustkl_topk() noexcept     { return flags().trustkl_topk; }
inline bool monomoe() noexcept          { return flags().monomoe; }
inline bool os_tune() noexcept          { return flags().os_tune; }

inline int trustkl_k_min() noexcept {
    return flags().trustkl_k_min_val;
}

inline const char* dspark_quant_mode() noexcept {
    return flags().dspark_quant == DSparkQuantMode::Q4_K_M ? "q4_k_m" : "bf16";
}

inline bool any_opt_enabled() noexcept {
    return flags().any_enabled();
}

}  // namespace strata::minicpm5

#endif  // STRATA_CORE_MINICPM5_RUNTIME_FLAGS_HPP
