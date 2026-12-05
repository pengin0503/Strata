// include/strata/core/mira_tier_policy.hpp
// Mira Small-VRAM Tiering Policy (95-98% HOT + 2-5% STAGE) for 16 GB RX 7800 XT WDDM budget (v7.0 Wave 13).
// Prevents cache thrashing when 256-MoE routed experts spill to DDR5 RAM by isolating cold bursts in a small
// staging ring before promoting recurring experts into the HOT resident pool.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::core {

struct MiraTierConfig {
    bool enabled = false;
    float hot_fraction = 0.96f;       // 95-98% HOT resident slots
    uint32_t promote_hits = 2;        // hits in STAGE required to promote to HOT
    float decay_factor = 0.95f;       // exponential frequency decay per window
};

inline MiraTierConfig mira_tier_from_env() noexcept {
    MiraTierConfig cfg;
    if (const char* v = std::getenv("STRATA_MIRA_TIER"); v != nullptr && v[0] == '1') {
        cfg.enabled = true;
    }
    if (const char* v = std::getenv("STRATA_MIRA_HOT_FRAC"); v != nullptr && v[0] != '\0') {
        const float f = std::strtof(v, nullptr);
        if (f >= 0.80f && f <= 0.99f) cfg.hot_fraction = f;
    }
    return cfg;
}

struct MiraSlotSplit {
    uint32_t hot_slots = 0;
    uint32_t stage_slots = 0;
};

inline MiraSlotSplit mira_compute_split(uint32_t total_slots, const MiraTierConfig& cfg) noexcept {
    if (total_slots < 4) return {total_slots, 0};
    uint32_t hot = static_cast<uint32_t>(static_cast<float>(total_slots) * cfg.hot_fraction);
    hot = std::min(hot, total_slots - 1u);
    hot = std::max(hot, 1u);
    return {hot, total_slots - hot};
}

/// MoE-CORE / FreeToken q* admission score: combines exponential frequency with routing probability weight.
inline float mira_admission_score(float ema_freq, float routing_weight, float alpha = 0.7f) noexcept {
    return alpha * ema_freq + (1.0f - alpha) * routing_weight;
}

}  // namespace strata::core
