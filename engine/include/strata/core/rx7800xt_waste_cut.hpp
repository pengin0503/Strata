// include/strata/core/rx7800xt_waste_cut.hpp - Unified opt-in bit-exact (Delta-KLD=0) waste-elimination bundle
// for single stock-clocked RX 7800 XT (gfx1101) and gfx11*/gfx12* on Windows 11 & Linux.
//
// Opt-in via STRATA_RX7800XT_WASTE_CUT=1 (default OFF -> returns empty vector, zero behavioral change).
// Guarantees:
//   - Strictly bit-exact / lossless (Delta-KLD = 0) switches only.
//   - Safe on Windows 11 + gfx1101: NEVER emits GPU_MAX_HW_QUEUES, and provides an explicit guard/warning
//     if the user or environment has GPU_MAX_HW_QUEUES set.
//   - Respects explicit user overrides: any env var already set to a non-empty value is never overwritten.
//   - Scoped to RDNA 3 / RDNA 4 (gfx11* / gfx12*); returns empty on gfx9xx, gfx10xx, or unknown targets.
//
// Header-only, standard C++17.
#pragma once

#include <cctype>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace strata::core {

struct WasteCutSwitch {
    const char* name;
    const char* value;
    const char* rationale;
};

/// The 9 strictly bit-exact (Delta-KLD=0) waste-elimination switches for gfx11*/gfx12*.
inline constexpr WasteCutSwitch kRx7800XtWasteCutSwitches[] = {
    {"STRATA_SKIP_EMPTY_PCIE_KERNELS", "1", "Skip 5 empty PCIe share launches/layer when --pcie-frac 0"},
    {"STRATA_FUSE_ROUTE_PUBLISH", "1", "Fuse MoE route publish kernel"},
    {"STRATA_ROUTE_V4_STORES", "1", "Use 16-byte float4 mapped stores in route publish"},
    {"STRATA_SHFUSE_PARTIAL", "1", "Fuse router + shared-gate + combine"},
    {"STRATA_SHQ_REUSE", "1", "Reuse hot-cache q8_1 quantized input image"},
    {"STRATA_GR_Q32_TSUM", "1", "Transposed butterfly sum in q32 reduction"},
    {"STRATA_TOPK_BATCH", "4", "Batch top-k selection (4 rows)"},
    {"STRATA_TOPK_GMAX", "1", "Global-max fast path in top-k selection"},
    {"STRATA_MTP_CUM_P", "0.25", "Lossless cumulative survival-probability MTP window cutoff"},
};

/// Case-insensitive check for opt-in truthy env values ("1", "on", "true", "yes").
inline bool waste_cut_env_truthy(const char* v) {
    if (v == nullptr || v[0] == '\0') return false;
    std::string s;
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(v); *p != '\0'; ++p) {
        s.push_back(static_cast<char>(std::tolower(*p)));
    }
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

/// True when STRATA_RX7800XT_WASTE_CUT is explicitly enabled (default OFF).
inline bool rx7800xt_waste_cut_enabled() {
    return waste_cut_env_truthy(std::getenv("STRATA_RX7800XT_WASTE_CUT"));
}

/// True for gfx11* (RDNA 3, including RX 7800 XT gfx1101) and gfx12* (RDNA 4).
/// Tolerates ROCm target feature suffixes such as "gfx1101:xnack-".
inline bool is_gfx11_or_gfx12_arch(const char* gcn_arch) {
    if (gcn_arch == nullptr || gcn_arch[0] == '\0') return false;
    std::string a(gcn_arch);
    if (const auto colon = a.find(':'); colon != std::string::npos) {
        a.resize(colon);
    }
    for (char& c : a) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return (a.size() >= 6 && (a.rfind("gfx11", 0) == 0 || a.rfind("gfx12", 0) == 0));
}

/// Explicit guard for GPU_MAX_HW_QUEUES: returns a non-empty warning message if GPU_MAX_HW_QUEUES
/// is set in the environment, because overriding hardware queues is unsafe on Windows 11 + gfx1101.
inline std::string gpu_max_hw_queues_warning() {
    const char* v = std::getenv("GPU_MAX_HW_QUEUES");
    if (v == nullptr || v[0] == '\0') return {};
    return std::string("strata: WARNING: GPU_MAX_HW_QUEUES=") + v +
           " is set in the environment; rx7800xt_waste_cut never sets GPU_MAX_HW_QUEUES "
           "because it can cause queue starvation or TDR instability on Windows 11 + gfx1101.";
}

/// Returns the list of (ENV_NAME, ENV_VALUE) pairs to apply for `gcn_arch`.
/// - Default OFF (STRATA_RX7800XT_WASTE_CUT unset/0): returns empty vector (Delta-KLD = 0).
/// - Non-gfx11/12 architectures (e.g. gfx906, gfx1030): returns empty vector.
/// - Never emits GPU_MAX_HW_QUEUES.
/// - Respects explicit user overrides: omits any switch already set to a non-empty value.
inline std::vector<std::pair<std::string, std::string>> rx7800xt_waste_cut_env(const char* gcn_arch) {
    std::vector<std::pair<std::string, std::string>> out;
    if (!rx7800xt_waste_cut_enabled() || !is_gfx11_or_gfx12_arch(gcn_arch)) {
        return out;
    }
    out.reserve(sizeof(kRx7800XtWasteCutSwitches) / sizeof(kRx7800XtWasteCutSwitches[0]));
    for (const auto& sw : kRx7800XtWasteCutSwitches) {
        // Explicit safety guard: never emit GPU_MAX_HW_QUEUES under any circumstance.
        if (std::strcmp(sw.name, "GPU_MAX_HW_QUEUES") == 0) continue;
        const char* existing = std::getenv(sw.name);
        if (existing != nullptr && existing[0] != '\0') continue;
        out.emplace_back(sw.name, sw.value);
    }
    return out;
}

/// Applies the bundle to the current process environment without overwriting existing user overrides.
/// Returns the list of switches that were actually applied.
inline std::vector<std::pair<std::string, std::string>> apply_rx7800xt_waste_cut_env(const char* gcn_arch) {
    auto switches = rx7800xt_waste_cut_env(gcn_arch);
    for (const auto& kv : switches) {
#if defined(_WIN32)
        _putenv_s(kv.first.c_str(), kv.second.c_str());
#else
        setenv(kv.first.c_str(), kv.second.c_str(), /*overwrite=*/0);
#endif
    }
    return switches;
}

}  // namespace strata::core
