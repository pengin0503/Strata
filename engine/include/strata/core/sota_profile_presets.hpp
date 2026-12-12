// SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
// SPDX-License-Identifier: LGPL-3.0-or-later
// engine/include/strata/core/sota_profile_presets.hpp
//
// Hardware-Tuned One-Click SOTA Profile Presets & Env Spec Generator
// (Pack 22 Lane 10 — Track C: Runtime Wiring Bridge #2; upgraded in Pack 25
// Lane 8 to integrate Wave 5 & Wave 6 SOTA/Novel modules).
//
// Makes all 39 SOTA & Novel techniques (Waves 1-6) dead-simple to activate on
// real hardware via a single environment variable (STRATA_SOTA_PROFILE=<name>)
// or CLI/host integration, while strictly upholding hard RX 7800 XT / RTX 3060
// / Zen 5 safety invariants on every preset:
//   - STRATA_HC_Q8=0        (no HC Q8 quantization degradation)
//   - STRATA_KV_FP8=0       (no FP8 KV cache on RDNA3 / sm_86)
//   - 0-SSD PASS            (zero SSD spill/swap on hot path)
//   - GDN Linear-Only       (preserve GDN linear recurrence invariant)
//
// Hard invariants:
//   - 100% host-safe C++20 header-only in namespace strata::core.
//   - Dynamic env reader active_sota_profile_from_env() reads
//     STRATA_SOTA_PROFILE on every call (NEVER static-const cached).
//   - Unknown / empty profile names safely fall back to BaselineOff.
#pragma once

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)

#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::core {

inline constexpr std::size_t kSotaProfileCount = 8u;
inline constexpr std::uint32_t kSotaProfileTotalModules = 39u;
inline constexpr std::string_view kSotaProfileEnvVar = "STRATA_SOTA_PROFILE";

enum class SotaProfileId : std::uint8_t {
    BaselineOff = 0,
    Rx7800XtLowLatency = 1,
    Rx7800Xt1MContext = 2,
    Rx7800XtLoraBoost = 3,
    DualGpuDreamTeam28G = 4,
    AgenticToolCallJson = 5,
    Rx7800XtWave6Max = 6,
    Rx7800Xt1MWave6Ultra = 7,
};

using SotaProfilePreset = SotaProfileId;

inline constexpr std::array<SotaProfileId, kSotaProfileCount> all_sota_profile_ids() noexcept {
    return {
        SotaProfileId::BaselineOff,
        SotaProfileId::Rx7800XtLowLatency,
        SotaProfileId::Rx7800Xt1MContext,
        SotaProfileId::Rx7800XtLoraBoost,
        SotaProfileId::DualGpuDreamTeam28G,
        SotaProfileId::AgenticToolCallJson,
        SotaProfileId::Rx7800XtWave6Max,
        SotaProfileId::Rx7800Xt1MWave6Ultra,
    };
}

// Non-negotiable hardware & accuracy invariants enforced across all presets.
struct SotaProfileSafetyInvariants {
    bool hc_q8_enabled = false;            // MUST be false (STRATA_HC_Q8=0)
    bool kv_fp8_enabled = false;           // MUST be false (STRATA_KV_FP8=0)
    bool zero_ssd_pass_enforced = true;    // MUST be true  (STRATA_ZERO_SSD_PASS=1)
    bool gdn_linear_only_enforced = true;  // MUST be true  (STRATA_GDN_LINEAR_ONLY=1)

    constexpr bool operator==(const SotaProfileSafetyInvariants&) const noexcept = default;
};

// Unified 39-module opt-in flag matrix covering Waves 1-6 (Packs 19-24).
struct SotaProfileModuleFlags {
    // Wave 1 (Pack 19 — 7 modules)
    bool radix_prefix_cache = false;       // STRATA_RADIX_PREFIX_CACHE
    bool eagle3_dynamic_tree = false;      // STRATA_EAGLE3_DYNAMIC_TREE
    bool turboquant_kv = false;            // STRATA_TURBOQUANT_KV
    bool pregated_moe_sched = false;       // STRATA_PREGATED_MOE_SCHED
    bool chunked_prefill_sched = false;    // STRATA_CHUNKED_PREFILL_SCHED
    bool advanced_sampler = false;         // STRATA_ADV_SAMPLER
    bool flash_splitkv_planner = false;    // STRATA_FLASH_SPLITKV_PLANNER

    // Wave 2 (Pack 20 — 8 modules)
    bool shadowkv_quest = false;           // STRATA_SHADOWKV_QUEST
    bool duo_attention = false;            // STRATA_DUO_ATTENTION
    bool cacheblend_rag = false;           // STRATA_CACHEBLEND_RAG
    bool xgrammar_bitmask = false;         // STRATA_XGRAMMAR_BITMASK
    bool overlap_scheduler = false;        // STRATA_OVERLAP_SCHEDULER
    bool paged_kv_manager = false;         // STRATA_PAGED_KV_MANAGER
    bool rope_aware_kv_quant = false;      // STRATA_ROPE_AWARE_KV_QUANT
    bool lookahead_decoding = false;       // STRATA_LOOKAHEAD_DECODING

    // Wave 3 (Pack 21 — 8 modules: RDNA3 Specialized + Novel Hybrids)
    bool rdna3_wmma_planner = false;       // STRATA_RDNA3_WMMA_PLANNER
    bool infinity_cache_tiler = false;     // STRATA_INFINITY_CACHE_TILER
    bool wave32_dpp_reduce = false;        // STRATA_WAVE32_DPP_REDUCE
    bool deepseek_nsa = false;             // STRATA_DEEPSEEK_NSA
    bool mallpin_spec_moe = false;         // STRATA_MALLPIN_SPEC_MOE
    bool duo_turbo_quest = false;          // STRATA_DUO_TURBO_QUEST
    bool grammar_spec_tree = false;        // STRATA_GRAMMAR_SPEC_TREE
    bool hetero_zerobubble = false;        // STRATA_HETERO_ZEROBUBBLE

    // Wave 4 (Pack 22 — 6 Novel Hardware-Co-Designed Techniques)
    bool entropy_spec_depth = false;       // STRATA_ENTROPY_SPEC_DEPTH
    bool gdn_hybrid_compactor = false;     // STRATA_GDN_HYBRID_COMPACTOR
    bool mall_kv_lora_fuser = false;       // STRATA_MALL_KV_LORA_FUSER
    bool zen5_dualstream_iq = false;       // STRATA_ZEN5_DUALSTREAM_IQ
    bool thermal_sustain_gov = false;      // STRATA_THERMAL_SUSTAIN_GOV
    bool causal_radix_cacheblend = false;  // STRATA_CAUSAL_RADIX_CACHEBLEND

    // Wave 5 (Pack 23 — 5 modules: 3 SOTA Imports + Novel Hybrids #11-#12)
    bool sink_softcap_attn = false;        // STRATA_SINK_SOFTCAP_ATTN
    bool spec_cascade_router = false;      // STRATA_SPEC_CASCADE_ROUTER
    bool incoherence_dequant = false;      // STRATA_INCOHERENCE_DEQUANT
    bool ple_mall_prefetch = false;        // STRATA_PLE_MALL_PREFETCH
    bool spec_kv_cow_rollback = false;     // STRATA_SPEC_KV_COW_ROLLBACK

    // Wave 6 (Pack 24 — 5 modules: 3 SOTA Imports + Novel Hybrids #13-#14)
    bool cascade_prefix_attn = false;      // STRATA_CASCADE_PREFIX_ATTN
    bool snapkv_heavy_hitter = false;      // STRATA_SNAPKV_HEAVY_HITTER
    bool parallel_tree_verify = false;     // STRATA_PARALLEL_TREE_VERIFY
    bool zen5_mall_shadow_cache = false;   // STRATA_ZEN5_MALL_SHADOW_CACHE
    bool adaptive_softcap_kv = false;      // STRATA_ADAPTIVE_SOFTCAP_KV

    constexpr bool operator==(const SotaProfileModuleFlags&) const noexcept = default;

    constexpr std::uint32_t enabled_count() const noexcept {
        return static_cast<std::uint32_t>(radix_prefix_cache) +
               static_cast<std::uint32_t>(eagle3_dynamic_tree) +
               static_cast<std::uint32_t>(turboquant_kv) +
               static_cast<std::uint32_t>(pregated_moe_sched) +
               static_cast<std::uint32_t>(chunked_prefill_sched) +
               static_cast<std::uint32_t>(advanced_sampler) +
               static_cast<std::uint32_t>(flash_splitkv_planner) +
               static_cast<std::uint32_t>(shadowkv_quest) +
               static_cast<std::uint32_t>(duo_attention) +
               static_cast<std::uint32_t>(cacheblend_rag) +
               static_cast<std::uint32_t>(xgrammar_bitmask) +
               static_cast<std::uint32_t>(overlap_scheduler) +
               static_cast<std::uint32_t>(paged_kv_manager) +
               static_cast<std::uint32_t>(rope_aware_kv_quant) +
               static_cast<std::uint32_t>(lookahead_decoding) +
               static_cast<std::uint32_t>(rdna3_wmma_planner) +
               static_cast<std::uint32_t>(infinity_cache_tiler) +
               static_cast<std::uint32_t>(wave32_dpp_reduce) +
               static_cast<std::uint32_t>(deepseek_nsa) +
               static_cast<std::uint32_t>(mallpin_spec_moe) +
               static_cast<std::uint32_t>(duo_turbo_quest) +
               static_cast<std::uint32_t>(grammar_spec_tree) +
               static_cast<std::uint32_t>(hetero_zerobubble) +
               static_cast<std::uint32_t>(entropy_spec_depth) +
               static_cast<std::uint32_t>(gdn_hybrid_compactor) +
               static_cast<std::uint32_t>(mall_kv_lora_fuser) +
               static_cast<std::uint32_t>(zen5_dualstream_iq) +
               static_cast<std::uint32_t>(thermal_sustain_gov) +
               static_cast<std::uint32_t>(causal_radix_cacheblend) +
               static_cast<std::uint32_t>(sink_softcap_attn) +
               static_cast<std::uint32_t>(spec_cascade_router) +
               static_cast<std::uint32_t>(incoherence_dequant) +
               static_cast<std::uint32_t>(ple_mall_prefetch) +
               static_cast<std::uint32_t>(spec_kv_cow_rollback) +
               static_cast<std::uint32_t>(cascade_prefix_attn) +
               static_cast<std::uint32_t>(snapkv_heavy_hitter) +
               static_cast<std::uint32_t>(parallel_tree_verify) +
               static_cast<std::uint32_t>(zen5_mall_shadow_cache) +
               static_cast<std::uint32_t>(adaptive_softcap_kv);
    }

    constexpr bool any_dual_gpu_module_enabled() const noexcept {
        return hetero_zerobubble;
    }
};

struct SotaProfileSpec {
    SotaProfileId id = SotaProfileId::BaselineOff;
    std::string_view canonical_name = "baseline_off";
    std::string_view display_name = "BaselineOff";
    std::string_view target_hardware = "Any (Bit-Exact Baseline)";
    std::string_view summary = "All 39 SOTA/Novel modules disabled for bit-exact baseline.";
    bool requires_dual_gpu = false;
    std::uint64_t min_vram_mib = 0u;
    std::uint64_t min_ram_mib = 0u;
    SotaProfileSafetyInvariants invariants{};
    SotaProfileModuleFlags modules{};
};

struct SotaProfileValidationResult {
    bool ok = true;
    std::vector<std::string> violations;

    explicit operator bool() const noexcept { return ok; }
};

namespace detail_sota_profile_presets {

inline std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
        sv.remove_prefix(1);
    }
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        sv.remove_suffix(1);
    }
    return sv;
}

// Lowercases ASCII letters and strips separators ('_', '-', ' ') so
// "Rx7800XtLowLatency", "rx7800xt_low_latency", and "rx7800xt-low-latency"
// all normalize to the same canonical key.
inline std::string normalize_profile_key(std::string_view sv) {
    sv = trim_ascii(sv);
    std::string out;
    out.reserve(sv.size());
    for (const char ch : sv) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (ch == '_' || ch == '-' || std::isspace(uch)) {
            continue;
        }
        out.push_back(static_cast<char>(std::tolower(uch)));
    }
    return out;
}

inline constexpr bool is_valid_profile_id(SotaProfileId id) noexcept {
    const auto raw = static_cast<std::uint8_t>(id);
    return raw < static_cast<std::uint8_t>(kSotaProfileCount);
}

inline const char* read_env_cstr(const char* name) noexcept {
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4996)
#endif
    const char* raw = std::getenv(name);
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
    return raw;
}

inline bool is_env_zero_or_unset(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

inline bool is_env_one_or_unset(const char* name) noexcept {
    const char* v = read_env_cstr(name);
    return v == nullptr || v[0] == '\0' || (v[0] == '1' && v[1] == '\0');
}

inline bool hard_safety_envs_ok() noexcept {
    return is_env_zero_or_unset("STRATA_HC_Q8") &&
           is_env_zero_or_unset("STRATA_KV_FP8") &&
           is_env_zero_or_unset("STRATA_ALLOW_SSD_KV_SPILL") &&
           is_env_zero_or_unset("STRATA_GDN_QUANT_UNSAFE") &&
           is_env_one_or_unset("STRATA_ZERO_SSD_PASS") &&
           is_env_one_or_unset("STRATA_GDN_LINEAR_ONLY");
}

}  // namespace detail_sota_profile_presets

inline constexpr std::string_view sota_profile_name(SotaProfileId id) noexcept {
    switch (id) {
        case SotaProfileId::BaselineOff:
            return "baseline_off";
        case SotaProfileId::Rx7800XtLowLatency:
            return "rx7800xt_low_latency";
        case SotaProfileId::Rx7800Xt1MContext:
            return "rx7800xt_1m_context";
        case SotaProfileId::Rx7800XtLoraBoost:
            return "rx7800xt_lora_boost";
        case SotaProfileId::DualGpuDreamTeam28G:
            return "dual_gpu_dream_team_28g";
        case SotaProfileId::AgenticToolCallJson:
            return "agentic_tool_call_json";
        case SotaProfileId::Rx7800XtWave6Max:
            return "rx7800xt_wave6_max";
        case SotaProfileId::Rx7800Xt1MWave6Ultra:
            return "rx7800xt_1m_wave6_ultra";
    }
    return "baseline_off";
}

// Strict parser returning std::nullopt on empty or unrecognized profile names.
inline std::optional<SotaProfileId> try_parse_sota_profile_name(std::string_view raw) {
    const std::string key = detail_sota_profile_presets::normalize_profile_key(raw);
    if (key.empty()) {
        return std::nullopt;
    }

    if (key == "baselineoff" || key == "baseline" || key == "off" || key == "none" || key == "0") {
        return SotaProfileId::BaselineOff;
    }
    if (key == "rx7800xtlowlatency" || key == "lowlatency" || key == "7800xtlowlatency") {
        return SotaProfileId::Rx7800XtLowLatency;
    }
    if (key == "rx7800xt1mcontext" || key == "1mcontext" || key == "7800xt1mcontext" ||
        key == "longcontext") {
        return SotaProfileId::Rx7800Xt1MContext;
    }
    if (key == "rx7800xtloraboost" || key == "loraboost" || key == "7800xtloraboost") {
        return SotaProfileId::Rx7800XtLoraBoost;
    }
    if (key == "dualgpudreamteam28g" || key == "dualgpu" || key == "dreamteam28g" ||
        key == "dreamteam") {
        return SotaProfileId::DualGpuDreamTeam28G;
    }
    if (key == "agentictoolcalljson" || key == "agentic" || key == "toolcalljson" ||
        key == "agenticjson") {
        return SotaProfileId::AgenticToolCallJson;
    }
    if (key == "rx7800xtwave6max" || key == "wave6max" || key == "7800xtwave6max") {
        return SotaProfileId::Rx7800XtWave6Max;
    }
    if (key == "rx7800xt1mwave6ultra" || key == "1mwave6ultra" || key == "7800xt1mwave6ultra" ||
        key == "wave6ultra") {
        return SotaProfileId::Rx7800Xt1MWave6Ultra;
    }

    return std::nullopt;
}

// Case-insensitive, trimmed profile parser. Unknown or empty names safely fall
// back to SotaProfileId::BaselineOff.
inline SotaProfileId parse_sota_profile_name(std::string_view raw) {
    return try_parse_sota_profile_name(raw).value_or(SotaProfileId::BaselineOff);
}

// Dynamic runtime environment reader: reads STRATA_SOTA_PROFILE on EVERY call
// (NEVER static-const cached). Defaults to SotaProfileId::BaselineOff.
inline SotaProfileId active_sota_profile_from_env() {
    if (!detail_sota_profile_presets::hard_safety_envs_ok()) {
        return SotaProfileId::BaselineOff;
    }
    const char* raw = detail_sota_profile_presets::read_env_cstr("STRATA_SOTA_PROFILE");
    if (raw == nullptr || raw[0] == '\0') {
        return SotaProfileId::BaselineOff;
    }
    return parse_sota_profile_name(std::string_view(raw));
}

// Returns the curated hardware-tuned specification for a profile ID.
// Invalid enum values safely fall back to BaselineOff.
inline SotaProfileSpec get_sota_profile_spec(SotaProfileId id) noexcept {
    SotaProfileSpec spec{};
    spec.invariants.hc_q8_enabled = false;
    spec.invariants.kv_fp8_enabled = false;
    spec.invariants.zero_ssd_pass_enforced = true;
    spec.invariants.gdn_linear_only_enforced = true;

    switch (id) {
        case SotaProfileId::BaselineOff: {
            spec.id = SotaProfileId::BaselineOff;
            spec.canonical_name = "baseline_off";
            spec.display_name = "BaselineOff";
            spec.target_hardware = "Any (Bit-Exact Baseline)";
            spec.summary = "All 39 SOTA/Novel modules OFF for bit-exact baseline verification.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 0u;
            spec.min_ram_mib = 0u;
            return spec;
        }
        case SotaProfileId::Rx7800XtLowLatency: {
            spec.id = SotaProfileId::Rx7800XtLowLatency;
            spec.canonical_name = "rx7800xt_low_latency";
            spec.display_name = "Rx7800XtLowLatency";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) single-GPU";
            spec.summary =
                "Max single-GPU decode tok/s: RDNA3 WMMA + Infinity Cache Tiler + Wave32 DPP + "
                "MallPin-MoE + Overlap Scheduler + Entropy-Spec + Pre-Gated MoE.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.rdna3_wmma_planner = true;
            spec.modules.infinity_cache_tiler = true;
            spec.modules.wave32_dpp_reduce = true;
            spec.modules.mallpin_spec_moe = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.entropy_spec_depth = true;
            spec.modules.pregated_moe_sched = true;
            return spec;
        }
        case SotaProfileId::Rx7800Xt1MContext: {
            spec.id = SotaProfileId::Rx7800Xt1MContext;
            spec.canonical_name = "rx7800xt_1m_context";
            spec.display_name = "Rx7800Xt1MContext";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) + 32 GiB DDR5 (0-SSD PASS)";
            spec.summary =
                "192K-1M long context without SSD spill: Duo-Turbo-Quest + GDN-Hybrid-Compactor + "
                "DeepSeek NSA + ShadowKV/QUEST + Flash-SplitKV + Chunked Prefill.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 32768u;
            spec.modules.duo_turbo_quest = true;
            spec.modules.gdn_hybrid_compactor = true;
            spec.modules.deepseek_nsa = true;
            spec.modules.shadowkv_quest = true;
            spec.modules.flash_splitkv_planner = true;
            spec.modules.chunked_prefill_sched = true;
            return spec;
        }
        case SotaProfileId::Rx7800XtLoraBoost: {
            spec.id = SotaProfileId::Rx7800XtLoraBoost;
            spec.canonical_name = "rx7800xt_lora_boost";
            spec.display_name = "Rx7800XtLoraBoost";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) with active LoRA adapters";
            spec.summary =
                "Recovers measured -20% LoRA penalty: MALL-KV-LoRA-Fuser + RDNA3 WMMA + "
                "Infinity Cache Tiler + Overlap Scheduler + MallPin-MoE.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.mall_kv_lora_fuser = true;
            spec.modules.rdna3_wmma_planner = true;
            spec.modules.infinity_cache_tiler = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.mallpin_spec_moe = true;
            return spec;
        }
        case SotaProfileId::DualGpuDreamTeam28G: {
            spec.id = SotaProfileId::DualGpuDreamTeam28G;
            spec.canonical_name = "dual_gpu_dream_team_28g";
            spec.display_name = "DualGpuDreamTeam28G";
            spec.target_hardware =
                "RX 7800 XT (16 GiB, gfx1101) + RTX 3060 (12 GiB, sm_86) + Ryzen 7 9700X (Zen 5)";
            spec.summary =
                "28 GiB heterogeneous dual-GPU + Zen 5 stack: Hetero-ZeroBubble + PagedKV 3-Tier + "
                "Zen5-DualStream-IQ + Duo-Turbo-Quest + MallPin-MoE + Thermal-Sustain.";
            spec.requires_dual_gpu = true;
            spec.min_vram_mib = 28672u;
            spec.min_ram_mib = 32768u;
            spec.modules.hetero_zerobubble = true;
            spec.modules.paged_kv_manager = true;
            spec.modules.zen5_dualstream_iq = true;
            spec.modules.duo_turbo_quest = true;
            spec.modules.mallpin_spec_moe = true;
            spec.modules.thermal_sustain_gov = true;
            return spec;
        }
        case SotaProfileId::AgenticToolCallJson: {
            spec.id = SotaProfileId::AgenticToolCallJson;
            spec.canonical_name = "agentic_tool_call_json";
            spec.display_name = "AgenticToolCallJson";
            spec.target_hardware = "AMD RX 7800 XT (16 GiB, gfx1101) / Host Agentic Coding";
            spec.summary =
                "Multi-turn agentic coding & JSON tool calls: Causal-Radix-CacheBlend + "
                "Grammar-Guided SpecTree + XGrammar Bitmask + Lookahead + Advanced Sampler + "
                "Overlap Scheduler.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 16384u;
            spec.modules.causal_radix_cacheblend = true;
            spec.modules.grammar_spec_tree = true;
            spec.modules.xgrammar_bitmask = true;
            spec.modules.lookahead_decoding = true;
            spec.modules.advanced_sampler = true;
            spec.modules.overlap_scheduler = true;
            return spec;
        }
        case SotaProfileId::Rx7800XtWave6Max: {
            spec.id = SotaProfileId::Rx7800XtWave6Max;
            spec.canonical_name = "rx7800xt_wave6_max";
            spec.display_name = "Rx7800XtWave6Max";
            spec.target_hardware =
                "AMD RX 7800 XT (16 GiB, gfx1101) + Ryzen 7 9700X (Zen 5) single-GPU";
            spec.summary =
                "Full Wave 5-6 RX 7800 XT low-latency stack: Sink-Softcap Attn + Spec-Cascade + "
                "PLE-MALL Prefetch + Spec-KV-CoW Rollback + Cascade-Prefix Attn + Parallel-Tree "
                "Verify + Zen5-MALL Shadow Cache + core Wave 1-4 latency toggles.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 32768u;
            // Core Wave 1-4 latency toggles
            spec.modules.rdna3_wmma_planner = true;
            spec.modules.infinity_cache_tiler = true;
            spec.modules.wave32_dpp_reduce = true;
            spec.modules.mallpin_spec_moe = true;
            spec.modules.overlap_scheduler = true;
            spec.modules.entropy_spec_depth = true;
            spec.modules.pregated_moe_sched = true;
            // Wave 5-6 low-latency stack
            spec.modules.sink_softcap_attn = true;
            spec.modules.spec_cascade_router = true;
            spec.modules.ple_mall_prefetch = true;
            spec.modules.spec_kv_cow_rollback = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.parallel_tree_verify = true;
            spec.modules.zen5_mall_shadow_cache = true;
            return spec;
        }
        case SotaProfileId::Rx7800Xt1MWave6Ultra: {
            spec.id = SotaProfileId::Rx7800Xt1MWave6Ultra;
            spec.canonical_name = "rx7800xt_1m_wave6_ultra";
            spec.display_name = "Rx7800Xt1MWave6Ultra";
            spec.target_hardware =
                "AMD RX 7800 XT (16 GiB, gfx1101) + Ryzen 7 9700X (Zen 5) + 32 GiB DDR5 "
                "(0-SSD PASS)";
            spec.summary =
                "192K-1M ultra-long-context Wave 5-6 stack: SnapKV Heavy-Hitter + "
                "Adaptive-Softcap KV + Cascade-Prefix Attn + Zen5-MALL Shadow Cache + "
                "Sink-Softcap Attn + core 1M KV toggles.";
            spec.requires_dual_gpu = false;
            spec.min_vram_mib = 16384u;
            spec.min_ram_mib = 32768u;
            // Core 1M KV toggles
            spec.modules.duo_turbo_quest = true;
            spec.modules.gdn_hybrid_compactor = true;
            spec.modules.deepseek_nsa = true;
            spec.modules.shadowkv_quest = true;
            spec.modules.flash_splitkv_planner = true;
            spec.modules.chunked_prefill_sched = true;
            // Wave 5-6 ultra-long-context stack
            spec.modules.snapkv_heavy_hitter = true;
            spec.modules.adaptive_softcap_kv = true;
            spec.modules.cascade_prefix_attn = true;
            spec.modules.zen5_mall_shadow_cache = true;
            spec.modules.sink_softcap_attn = true;
            return spec;
        }
    }

    // Defensive fallback for out-of-range enum casts.
    return get_sota_profile_spec(SotaProfileId::BaselineOff);
}

inline SotaProfileSpec active_sota_profile_spec_from_env() {
    return get_sota_profile_spec(active_sota_profile_from_env());
}

// Validates all hard safety, hardware, and structural invariants for a spec.
inline SotaProfileValidationResult validate_profile_invariants(const SotaProfileSpec& spec) {
    SotaProfileValidationResult result{};

    auto fail = [&](std::string msg) {
        result.ok = false;
        result.violations.push_back(std::move(msg));
    };

    if (!detail_sota_profile_presets::is_valid_profile_id(spec.id)) {
        fail("Profile id is out of valid SotaProfileId range.");
    }
    if (spec.canonical_name.empty()) {
        fail("Profile canonical_name must not be empty.");
    } else if (detail_sota_profile_presets::is_valid_profile_id(spec.id) &&
               spec.canonical_name != sota_profile_name(spec.id)) {
        fail("Profile canonical_name must equal the exact canonical sota_profile_name(spec.id).");
    } else if (try_parse_sota_profile_name(spec.canonical_name) != spec.id) {
        fail("Profile canonical_name does not round-trip to spec.id.");
    }

    // Hard accuracy & hardware safety invariants
    if (spec.invariants.hc_q8_enabled) {
        fail("Invariant violation: STRATA_HC_Q8 must be 0 (hc_q8_enabled == false).");
    }
    if (spec.invariants.kv_fp8_enabled) {
        fail("Invariant violation: STRATA_KV_FP8 must be 0 (kv_fp8_enabled == false).");
    }
    if (!spec.invariants.zero_ssd_pass_enforced) {
        fail("Invariant violation: 0-SSD PASS must be enforced (zero_ssd_pass_enforced == true).");
    }
    if (!spec.invariants.gdn_linear_only_enforced) {
        fail("Invariant violation: GDN Linear-Only must be enforced "
             "(gdn_linear_only_enforced == true).");
    }

    // Profile structural invariants
    const std::uint32_t enabled = spec.modules.enabled_count();
    if (spec.id == SotaProfileId::BaselineOff && enabled != 0u) {
        fail("Invariant violation: BaselineOff must enable 0 SOTA modules.");
    }
    if (spec.id != SotaProfileId::BaselineOff &&
        detail_sota_profile_presets::is_valid_profile_id(spec.id) && enabled == 0u) {
        fail("Invariant violation: Non-baseline profile must enable at least 1 SOTA module.");
    }

    // Dual-GPU consistency invariants
    if (spec.modules.any_dual_gpu_module_enabled() && !spec.requires_dual_gpu) {
        fail("Invariant violation: Dual-GPU module enabled on a single-GPU profile.");
    }
    if (spec.requires_dual_gpu) {
        if (!spec.modules.any_dual_gpu_module_enabled()) {
            fail("Invariant violation: Dual-GPU profile must enable at least one dual-GPU module.");
        }
        if (spec.min_vram_mib < 28672u) {
            fail("Invariant violation: Dual-GPU 28G profile requires min_vram_mib >= 28672.");
        }
    }

    return result;
}

// Emits deterministic (KEY, VALUE) pairs for host/CLI launchers.
// Always enforces STRATA_HC_Q8=0, STRATA_KV_FP8=0, STRATA_ZERO_SSD_PASS=1,
// and STRATA_GDN_LINEAR_ONLY=1 regardless of caller state.
inline std::vector<std::pair<std::string_view, std::string_view>> to_env_pairs(
    const SotaProfileSpec& spec) {
    auto flag_val = [](bool on) noexcept -> std::string_view { return on ? "1" : "0"; };

    std::vector<std::pair<std::string_view, std::string_view>> pairs;
    pairs.reserve(5u + kSotaProfileTotalModules);

    // Profile selector & hard safety invariants (always emitted first)
    pairs.emplace_back(kSotaProfileEnvVar, sota_profile_name(spec.id));
    pairs.emplace_back("STRATA_HC_Q8", "0");
    pairs.emplace_back("STRATA_KV_FP8", "0");
    pairs.emplace_back("STRATA_ZERO_SSD_PASS", "1");
    pairs.emplace_back("STRATA_GDN_LINEAR_ONLY", "1");

    // Wave 1 (Pack 19 — 7 modules)
    pairs.emplace_back("STRATA_RADIX_PREFIX_CACHE", flag_val(spec.modules.radix_prefix_cache));
    pairs.emplace_back("STRATA_EAGLE3_DYNAMIC_TREE", flag_val(spec.modules.eagle3_dynamic_tree));
    pairs.emplace_back("STRATA_TURBOQUANT_KV", flag_val(spec.modules.turboquant_kv));
    pairs.emplace_back("STRATA_PREGATED_MOE_SCHED", flag_val(spec.modules.pregated_moe_sched));
    pairs.emplace_back("STRATA_CHUNKED_PREFILL_SCHED",
                       flag_val(spec.modules.chunked_prefill_sched));
    pairs.emplace_back("STRATA_ADV_SAMPLER", flag_val(spec.modules.advanced_sampler));
    pairs.emplace_back("STRATA_FLASH_SPLITKV_PLANNER",
                       flag_val(spec.modules.flash_splitkv_planner));

    // Wave 2 (Pack 20 — 8 modules)
    pairs.emplace_back("STRATA_SHADOWKV_QUEST", flag_val(spec.modules.shadowkv_quest));
    pairs.emplace_back("STRATA_DUO_ATTENTION", flag_val(spec.modules.duo_attention));
    pairs.emplace_back("STRATA_CACHEBLEND_RAG", flag_val(spec.modules.cacheblend_rag));
    pairs.emplace_back("STRATA_XGRAMMAR_BITMASK", flag_val(spec.modules.xgrammar_bitmask));
    pairs.emplace_back("STRATA_OVERLAP_SCHEDULER", flag_val(spec.modules.overlap_scheduler));
    pairs.emplace_back("STRATA_PAGED_KV_MANAGER", flag_val(spec.modules.paged_kv_manager));
    pairs.emplace_back("STRATA_ROPE_AWARE_KV_QUANT", flag_val(spec.modules.rope_aware_kv_quant));
    pairs.emplace_back("STRATA_LOOKAHEAD_DECODING", flag_val(spec.modules.lookahead_decoding));

    // Wave 3 (Pack 21 — 8 modules)
    pairs.emplace_back("STRATA_RDNA3_WMMA_PLANNER", flag_val(spec.modules.rdna3_wmma_planner));
    pairs.emplace_back("STRATA_INFINITY_CACHE_TILER", flag_val(spec.modules.infinity_cache_tiler));
    pairs.emplace_back("STRATA_WAVE32_DPP_REDUCE", flag_val(spec.modules.wave32_dpp_reduce));
    pairs.emplace_back("STRATA_DEEPSEEK_NSA", flag_val(spec.modules.deepseek_nsa));
    pairs.emplace_back("STRATA_MALLPIN_SPEC_MOE", flag_val(spec.modules.mallpin_spec_moe));
    pairs.emplace_back("STRATA_DUO_TURBO_QUEST", flag_val(spec.modules.duo_turbo_quest));
    pairs.emplace_back("STRATA_GRAMMAR_SPEC_TREE", flag_val(spec.modules.grammar_spec_tree));
    pairs.emplace_back("STRATA_HETERO_ZEROBUBBLE", flag_val(spec.modules.hetero_zerobubble));

    // Wave 4 (Pack 22 — 6 novel modules)
    pairs.emplace_back("STRATA_ENTROPY_SPEC_DEPTH", flag_val(spec.modules.entropy_spec_depth));
    pairs.emplace_back("STRATA_GDN_HYBRID_COMPACTOR", flag_val(spec.modules.gdn_hybrid_compactor));
    pairs.emplace_back("STRATA_MALL_KV_LORA_FUSER", flag_val(spec.modules.mall_kv_lora_fuser));
    pairs.emplace_back("STRATA_ZEN5_DUALSTREAM_IQ", flag_val(spec.modules.zen5_dualstream_iq));
    pairs.emplace_back("STRATA_THERMAL_SUSTAIN_GOV", flag_val(spec.modules.thermal_sustain_gov));
    pairs.emplace_back("STRATA_CAUSAL_RADIX_CACHEBLEND",
                       flag_val(spec.modules.causal_radix_cacheblend));

    // Wave 5 (Pack 23 — 5 modules)
    pairs.emplace_back("STRATA_SINK_SOFTCAP_ATTN", flag_val(spec.modules.sink_softcap_attn));
    pairs.emplace_back("STRATA_SPEC_CASCADE_ROUTER", flag_val(spec.modules.spec_cascade_router));
    pairs.emplace_back("STRATA_INCOHERENCE_DEQUANT", flag_val(spec.modules.incoherence_dequant));
    pairs.emplace_back("STRATA_PLE_MALL_PREFETCH", flag_val(spec.modules.ple_mall_prefetch));
    pairs.emplace_back("STRATA_SPEC_KV_COW_ROLLBACK", flag_val(spec.modules.spec_kv_cow_rollback));

    // Wave 6 (Pack 24 — 5 modules)
    pairs.emplace_back("STRATA_CASCADE_PREFIX_ATTN", flag_val(spec.modules.cascade_prefix_attn));
    pairs.emplace_back("STRATA_SNAPKV_HEAVY_HITTER", flag_val(spec.modules.snapkv_heavy_hitter));
    pairs.emplace_back("STRATA_PARALLEL_TREE_VERIFY", flag_val(spec.modules.parallel_tree_verify));
    pairs.emplace_back("STRATA_ZEN5_MALL_SHADOW_CACHE",
                       flag_val(spec.modules.zen5_mall_shadow_cache));
    pairs.emplace_back("STRATA_ADAPTIVE_SOFTCAP_KV", flag_val(spec.modules.adaptive_softcap_kv));

    return pairs;
}

// Emits exact "KEY=VALUE" assignment strings (always including STRATA_HC_Q8=0
// and STRATA_KV_FP8=0, plus STRATA_ZERO_SSD_PASS=1, STRATA_GDN_LINEAR_ONLY=1,
// STRATA_SOTA_PROFILE=<name>, and all 39 module toggles).
inline std::vector<std::string> to_env_assignments(const SotaProfileSpec& spec) {
    const auto pairs = to_env_pairs(spec);
    std::vector<std::string> out;
    out.reserve(pairs.size());
    for (const auto& [key, val] : pairs) {
        std::string line;
        line.reserve(key.size() + 1u + val.size());
        line.append(key);
        line.push_back('=');
        line.append(val);
        out.push_back(std::move(line));
    }
    return out;
}

// Formats a POSIX shell export block for one-click terminal or script use.
inline std::string format_env_shell_exports(const SotaProfileSpec& spec) {
    const auto assignments = to_env_assignments(spec);
    std::string script;
    script.reserve(assignments.size() * 40u);
    for (const auto& kv : assignments) {
        script.append("export ");
        script.append(kv);
        script.push_back('\n');
    }
    return script;
}

}  // namespace strata::core

#endif  // !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
