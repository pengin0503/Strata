// engine/include/strata/common/rx7800xt_kv_tiered_pager.hpp
//
// Pure C++17 header-only standalone 3-Tier Paged KV Cache Manager &
// Phase-D Distributed Quota Water-Filler for AMD RX 7800 XT (gfx1101)
// across MiniCPM5 33L, Qwen4 10L QSA, and Gemma4 SWA+Global.
//
// Activation: Opt-in, default OFF.
//   Primary env guard : STRATA_RX7800XT_KV_PAGER=1
//   Alias env guards  : STRATA_MINICPM5_OCTAVE_KV=1
//                       STRATA_GEMMA4_KV_RING=1
//                       STRATA_QSA_HOST_KV_OFFLOAD=1
#ifndef STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP
#define STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata {
namespace common {

// ---------------------------------------------------------------------------
// 1. Opt-in Default-OFF Environment Guards
// ---------------------------------------------------------------------------

inline constexpr const char* kEnvPrimaryKvPager = "STRATA_RX7800XT_KV_PAGER";
inline constexpr const char* kEnvAliasMiniCpm5Octave = "STRATA_MINICPM5_OCTAVE_KV";
inline constexpr const char* kEnvAliasGemma4Ring = "STRATA_GEMMA4_KV_RING";
inline constexpr const char* kEnvAliasQsaHostOffload = "STRATA_QSA_HOST_KV_OFFLOAD";

namespace kv_pager_detail {

inline bool ascii_iequals_truthy(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    std::string s(raw);
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s == "1" || s == "on" || s == "true" || s == "yes";
}

inline bool ascii_iequals_falsy(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    std::string s(raw);
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    return s == "0" || s == "off" || s == "false" || s == "no";
}

inline const char* read_env_cstr(const char* name) noexcept {
    if (name == nullptr || name[0] == '\0') {
        return nullptr;
    }
    return std::getenv(name);
}

}  // namespace kv_pager_detail

struct KvPagerEnvState {
    bool enabled = false;
    bool primary_set = false;
    bool minicpm5_octave_kv = false;
    bool gemma4_kv_ring = false;
    bool qsa_host_kv_offload = false;
};

inline KvPagerEnvState query_rx7800xt_kv_pager_env() noexcept {
    KvPagerEnvState state{};
    const char* primary = kv_pager_detail::read_env_cstr(kEnvPrimaryKvPager);
    if (kv_pager_detail::ascii_iequals_falsy(primary)) {
        // Explicit primary override to OFF keeps the pager disabled.
        return state;
    }
    state.primary_set = kv_pager_detail::ascii_iequals_truthy(primary);
    state.minicpm5_octave_kv =
        kv_pager_detail::ascii_iequals_truthy(kv_pager_detail::read_env_cstr(kEnvAliasMiniCpm5Octave));
    state.gemma4_kv_ring =
        kv_pager_detail::ascii_iequals_truthy(kv_pager_detail::read_env_cstr(kEnvAliasGemma4Ring));
    state.qsa_host_kv_offload =
        kv_pager_detail::ascii_iequals_truthy(kv_pager_detail::read_env_cstr(kEnvAliasQsaHostOffload));
    state.enabled = state.primary_set || state.minicpm5_octave_kv ||
                    state.gemma4_kv_ring || state.qsa_host_kv_offload;
    return state;
}

inline bool is_rx7800xt_kv_pager_enabled() noexcept {
    return query_rx7800xt_kv_pager_env().enabled;
}

// ---------------------------------------------------------------------------
// 2. ModelKvConstraintPolicy
// ---------------------------------------------------------------------------

enum class KvPrecision : uint8_t {
    F16 = 0,
    Q8_0 = 1,
    K8V4 = 2,
    Q4_0 = 3,
    OctavePolar3_0 = 4,
    OctavePolar3_5 = 5,
    HierarchicalSemigroup = 6
};

enum class ModelFamilyKind : uint8_t {
    Custom = 0,
    MiniCPM5_33L = 1,
    Qwen4_10L_QSA = 2,
    Gemma4_Swa = 3,
    Gemma4_Global_D512 = 4
};

struct ModelKvConstraintPolicy {
    ModelFamilyKind family = ModelFamilyKind::Custom;
    uint32_t n_kv_layers = 0;
    uint32_t n_kv_heads = 0;
    uint32_t head_dim = 0;
    uint32_t compact_kv_stride = 0;   // 640 for Gemma4 K=V global; 0 => 2 * head_dim
    uint32_t swa_window_tokens = 0;   // 1024 for Gemma4 SWA; 0 => full/QSA

    bool allow_f16_kv = true;
    bool allow_q8_kv = true;
    bool allow_q4_kv = false;  // Explicitly false for Gemma4 global D=512
    bool allow_k8v4_kv = false;
    bool allow_octave_polar_3_0 = false;
    bool allow_octave_polar_3_5 = false;
    bool allow_hierarchical_semigroup = false;

    KvPrecision default_tier0_precision = KvPrecision::F16;
    KvPrecision default_tier1_precision = KvPrecision::Q8_0;

    constexpr uint32_t effective_kv_values_per_head_token() const noexcept {
        return (compact_kv_stride > 0u) ? compact_kv_stride : (2u * head_dim);
    }

    constexpr bool is_precision_allowed(KvPrecision p) const noexcept {
        switch (p) {
            case KvPrecision::F16:
                return allow_f16_kv;
            case KvPrecision::Q8_0:
                return allow_q8_kv;
            case KvPrecision::K8V4:
                // Disallow K8V4 on Gemma4 global D=512 where Q4_0/K8V4 degrades KL.
                if (family == ModelFamilyKind::Gemma4_Global_D512) {
                    return false;
                }
                return allow_k8v4_kv;
            case KvPrecision::Q4_0:
                return allow_q4_kv;
            case KvPrecision::OctavePolar3_0:
                return allow_octave_polar_3_0;
            case KvPrecision::OctavePolar3_5:
                return allow_octave_polar_3_5;
            case KvPrecision::HierarchicalSemigroup:
                return allow_hierarchical_semigroup;
        }
        return false;
    }

    constexpr KvPrecision sanitize_precision(KvPrecision requested) const noexcept {
        if (is_precision_allowed(requested)) {
            return requested;
        }
        if (is_precision_allowed(default_tier1_precision)) {
            return default_tier1_precision;
        }
        if (allow_q8_kv) {
            return KvPrecision::Q8_0;
        }
        return KvPrecision::F16;
    }

    static constexpr double bits_per_value(KvPrecision p) noexcept {
        switch (p) {
            case KvPrecision::F16:
                return 16.0;
            case KvPrecision::Q8_0:
                return 8.5;  // 8-bit payload + block scale overhead
            case KvPrecision::K8V4:
                return 6.5;  // 8-bit K + 4-bit V + block metadata
            case KvPrecision::Q4_0:
                return 4.5;  // 4-bit payload + block scale overhead
            case KvPrecision::OctavePolar3_0:
                return 3.25;
            case KvPrecision::OctavePolar3_5:
                return 3.75;
            case KvPrecision::HierarchicalSemigroup:
                return 4.0;
        }
        return 16.0;
    }

    constexpr uint64_t page_bytes_per_layer(uint32_t page_tokens,
                                            KvPrecision p) const noexcept {
        const KvPrecision eff = sanitize_precision(p);
        const uint64_t values =
            static_cast<uint64_t>(page_tokens) *
            static_cast<uint64_t>(n_kv_heads) *
            static_cast<uint64_t>(effective_kv_values_per_head_token());
        const double total_bits = static_cast<double>(values) * bits_per_value(eff);
        return static_cast<uint64_t>((total_bits + 7.0) / 8.0);
    }

    static constexpr ModelKvConstraintPolicy for_minicpm5_33l(
        uint32_t n_kv_heads_in = 2u,
        uint32_t head_dim_in = 128u) noexcept {
        ModelKvConstraintPolicy p{};
        p.family = ModelFamilyKind::MiniCPM5_33L;
        p.n_kv_layers = 33u;
        p.n_kv_heads = n_kv_heads_in;
        p.head_dim = head_dim_in;
        p.compact_kv_stride = 0u;
        p.swa_window_tokens = 0u;
        p.allow_f16_kv = true;
        p.allow_q8_kv = true;
        p.allow_q4_kv = false;
        p.allow_k8v4_kv = true;
        p.allow_octave_polar_3_0 = true;
        p.allow_octave_polar_3_5 = true;
        p.allow_hierarchical_semigroup = true;
        p.default_tier0_precision = KvPrecision::F16;
        p.default_tier1_precision = KvPrecision::OctavePolar3_5;
        return p;
    }

    static constexpr ModelKvConstraintPolicy for_qwen4_10l_qsa(
        uint32_t n_kv_heads_in = 4u,
        uint32_t head_dim_in = 256u) noexcept {
        ModelKvConstraintPolicy p{};
        p.family = ModelFamilyKind::Qwen4_10L_QSA;
        p.n_kv_layers = 10u;
        p.n_kv_heads = n_kv_heads_in;
        p.head_dim = head_dim_in;
        p.compact_kv_stride = 0u;
        p.swa_window_tokens = 0u;
        p.allow_f16_kv = true;
        p.allow_q8_kv = true;
        p.allow_q4_kv = false;
        p.allow_k8v4_kv = true;
        p.allow_octave_polar_3_0 = false;
        p.allow_octave_polar_3_5 = false;
        p.allow_hierarchical_semigroup = true;
        p.default_tier0_precision = KvPrecision::Q8_0;
        p.default_tier1_precision = KvPrecision::K8V4;
        return p;
    }

    static constexpr ModelKvConstraintPolicy for_gemma4_global_d512(
        uint32_t n_global_layers = 5u,
        uint32_t n_kv_heads_in = 2u,
        uint32_t compact_stride = 640u) noexcept {
        ModelKvConstraintPolicy p{};
        p.family = ModelFamilyKind::Gemma4_Global_D512;
        p.n_kv_layers = n_global_layers;
        p.n_kv_heads = n_kv_heads_in;
        p.head_dim = 512u;
        p.compact_kv_stride = compact_stride;
        p.swa_window_tokens = 0u;
        p.allow_f16_kv = true;
        p.allow_q8_kv = true;
        p.allow_q4_kv = false;   // Enforced: Q4_0/K8V4 degrades KL on D=512 global
        p.allow_k8v4_kv = false;
        p.allow_octave_polar_3_0 = false;
        p.allow_octave_polar_3_5 = false;
        p.allow_hierarchical_semigroup = false;
        p.default_tier0_precision = KvPrecision::F16;
        p.default_tier1_precision = KvPrecision::Q8_0;
        return p;
    }

    static constexpr ModelKvConstraintPolicy for_gemma4_swa(
        uint32_t n_swa_layers = 25u,
        uint32_t n_kv_heads_in = 8u,
        uint32_t head_dim_in = 256u,
        uint32_t swa_window = 1024u) noexcept {
        ModelKvConstraintPolicy p{};
        p.family = ModelFamilyKind::Gemma4_Swa;
        p.n_kv_layers = n_swa_layers;
        p.n_kv_heads = n_kv_heads_in;
        p.head_dim = head_dim_in;
        p.compact_kv_stride = 0u;
        p.swa_window_tokens = swa_window;
        p.allow_f16_kv = true;
        p.allow_q8_kv = true;
        p.allow_q4_kv = false;
        p.allow_k8v4_kv = true;
        p.allow_octave_polar_3_0 = false;
        p.allow_octave_polar_3_5 = false;
        p.allow_hierarchical_semigroup = false;
        p.default_tier0_precision = KvPrecision::F16;
        p.default_tier1_precision = KvPrecision::Q8_0;
        return p;
    }
};

// ---------------------------------------------------------------------------
// 3. 3-Tier Paged KV Architecture (kPageTokens = 16)
// ---------------------------------------------------------------------------

inline constexpr uint32_t kPageTokens = 16u;
inline constexpr uint32_t kTier0SinkTokens = 128u;
inline constexpr uint32_t kTier0RecentTokens = 2048u;

inline constexpr uint64_t kKvPagerMiB = 1024ULL * 1024ULL;
inline constexpr uint64_t kTier2CapLinuxBytes = 28160ULL * kKvPagerMiB;  // 27.50 GiB
inline constexpr uint64_t kTier2CapWin11Bytes = 26112ULL * kKvPagerMiB;  // 25.50 GiB

enum class KvTier : uint8_t {
    Tier0_VramProtected = 0,
    Tier1_VramCompressed = 1,
    Tier2_HostPinned = 2
};

enum class HostPlatform : uint8_t {
    Linux = 0,
    Windows11 = 1
};

constexpr HostPlatform default_host_platform() noexcept {
#if defined(_WIN32)
    return HostPlatform::Windows11;
#else
    return HostPlatform::Linux;
#endif
}

struct TieredKvBudget {
    uint32_t page_tokens = kPageTokens;
    uint32_t tier0_sink_tokens = kTier0SinkTokens;
    uint32_t tier0_recent_tokens = kTier0RecentTokens;
    uint64_t tier1_vram_budget_bytes = 0ULL;
    uint64_t tier2_host_pinned_cap_bytes = kTier2CapLinuxBytes;
    bool require_zero_swap = true;

    static constexpr uint64_t tier2_cap_for_platform(HostPlatform plat) noexcept {
        return (plat == HostPlatform::Windows11) ? kTier2CapWin11Bytes
                                                 : kTier2CapLinuxBytes;
    }

    static constexpr TieredKvBudget for_platform(
        uint64_t tier1_vram_bytes,
        HostPlatform plat = default_host_platform()) noexcept {
        TieredKvBudget b{};
        b.tier1_vram_budget_bytes = tier1_vram_bytes;
        b.tier2_host_pinned_cap_bytes = tier2_cap_for_platform(plat);
        b.require_zero_swap = true;
        return b;
    }
};

struct KvPageDescriptor {
    uint32_t page_id = 0;
    uint32_t layer_id = 0;
    uint32_t token_start = 0;
    uint32_t token_count = kPageTokens;
    KvTier tier = KvTier::Tier2_HostPinned;
    KvPrecision precision = KvPrecision::Q8_0;
    uint64_t host_offset_bytes = 0;
    uint64_t vram_offset_bytes = 0;
    uint32_t byte_size = 0;
    float attention_salience = 0.0f;
    uint64_t last_access_step = 0;
    bool pinned_tier0 = false;
};

constexpr bool is_tier0_protected(
    uint32_t token_start,
    uint32_t token_count,
    uint32_t seq_len,
    uint32_t sink_tokens = kTier0SinkTokens,
    uint32_t recent_tokens = kTier0RecentTokens) noexcept {
    if (token_start < sink_tokens) {
        return true;
    }
    if (seq_len <= recent_tokens) {
        return true;
    }
    const uint32_t recent_floor = seq_len - recent_tokens;
    const uint32_t token_end = token_start + token_count;
    return token_end > recent_floor;
}

class TieredKvPageTable {
public:
    TieredKvPageTable(ModelKvConstraintPolicy policy, TieredKvBudget budget) noexcept
        : policy_(policy), budget_(budget) {}

    const ModelKvConstraintPolicy& policy() const noexcept { return policy_; }
    const TieredKvBudget& budget() const noexcept { return budget_; }

    KvPrecision assign_precision(KvTier tier, KvPrecision requested) const noexcept {
        if (tier == KvTier::Tier0_VramProtected) {
            if (requested == KvPrecision::F16 || requested == KvPrecision::Q8_0) {
                return policy_.sanitize_precision(requested);
            }
            return policy_.sanitize_precision(policy_.default_tier0_precision);
        }
        return policy_.sanitize_precision(requested);
    }

    bool can_admit_tier2(uint64_t additional_bytes,
                         uint64_t swap_used_bytes = 0ULL) const noexcept {
        if (budget_.require_zero_swap && swap_used_bytes != 0ULL) {
            return false;
        }
        return (tier2_host_bytes_ + additional_bytes) <= budget_.tier2_host_pinned_cap_bytes;
    }

    bool register_page(KvPageDescriptor page, uint64_t swap_used_bytes = 0ULL) {
        page.precision = assign_precision(page.tier, page.precision);
        if (page.byte_size == 0u) {
            const uint64_t calc =
                policy_.page_bytes_per_layer(page.token_count, page.precision);
            page.byte_size = static_cast<uint32_t>(calc);
        }
        if (page.tier == KvTier::Tier2_HostPinned &&
            !can_admit_tier2(page.byte_size, swap_used_bytes)) {
            return false;
        }
        accumulate_bytes(page.tier, page.byte_size, /*add=*/true);
        pages_.push_back(page);
        return true;
    }

    void reclassify_tier0(uint32_t seq_len) noexcept {
        for (auto& p : pages_) {
            const bool protect = is_tier0_protected(
                p.token_start,
                p.token_count,
                seq_len,
                budget_.tier0_sink_tokens,
                budget_.tier0_recent_tokens);
            p.pinned_tier0 = protect;
            if (protect && p.tier != KvTier::Tier0_VramProtected) {
                accumulate_bytes(p.tier, p.byte_size, /*add=*/false);
                p.tier = KvTier::Tier0_VramProtected;
                p.precision = assign_precision(p.tier, policy_.default_tier0_precision);
                p.byte_size = static_cast<uint32_t>(
                    policy_.page_bytes_per_layer(p.token_count, p.precision));
                accumulate_bytes(p.tier, p.byte_size, /*add=*/true);
            }
        }
    }

    uint64_t tier0_vram_bytes() const noexcept { return tier0_vram_bytes_; }
    uint64_t tier1_vram_bytes() const noexcept { return tier1_vram_bytes_; }
    uint64_t tier2_host_bytes() const noexcept { return tier2_host_bytes_; }
    const std::vector<KvPageDescriptor>& pages() const noexcept { return pages_; }
    std::vector<KvPageDescriptor>& mutable_pages() noexcept { return pages_; }

private:
    void accumulate_bytes(KvTier tier, uint32_t bytes, bool add) noexcept {
        const uint64_t b = static_cast<uint64_t>(bytes);
        switch (tier) {
            case KvTier::Tier0_VramProtected:
                tier0_vram_bytes_ = add ? (tier0_vram_bytes_ + b)
                                        : (tier0_vram_bytes_ >= b ? tier0_vram_bytes_ - b : 0ULL);
                break;
            case KvTier::Tier1_VramCompressed:
                tier1_vram_bytes_ = add ? (tier1_vram_bytes_ + b)
                                        : (tier1_vram_bytes_ >= b ? tier1_vram_bytes_ - b : 0ULL);
                break;
            case KvTier::Tier2_HostPinned:
                tier2_host_bytes_ = add ? (tier2_host_bytes_ + b)
                                        : (tier2_host_bytes_ >= b ? tier2_host_bytes_ - b : 0ULL);
                break;
        }
    }

    ModelKvConstraintPolicy policy_{};
    TieredKvBudget budget_{};
    uint64_t tier0_vram_bytes_ = 0ULL;
    uint64_t tier1_vram_bytes_ = 0ULL;
    uint64_t tier2_host_bytes_ = 0ULL;
    std::vector<KvPageDescriptor> pages_{};
};

// ---------------------------------------------------------------------------
// 4. DistributedQuotaWaterFiller (Greedy NMS + Distributed Water-Filling)
// ---------------------------------------------------------------------------

struct DmaPromotionRun {
    uint32_t layer_id = 0;
    uint32_t start_page_id = 0;
    uint32_t page_count = 0;
    uint64_t host_src_offset_bytes = 0;
    uint64_t vram_dst_offset_bytes = 0;
    uint64_t total_bytes = 0;
    std::vector<uint32_t> page_ids{};
};

struct WaterFillerConfig {
    float nms_distance_sigma_pages = 4.0f;  // Gaussian distance decay in page units
    float nms_penalty_weight = 0.50f;       // Max suppression per neighbor hit
    float nms_max_penalty = 0.90f;          // Cap on cumulative NMS suppression
    uint64_t min_layer_quota_bytes = 0ULL;  // Per-layer floor before water-fill surplus
    bool coalesce_h2d_dma_runs = true;
};

struct WaterFillPlanResult {
    std::vector<uint32_t> promoted_page_ids{};
    std::vector<DmaPromotionRun> coalesced_h2d_runs{};
    std::vector<uint32_t> evicted_tier1_page_ids{};
    uint64_t promoted_bytes = 0ULL;
    uint64_t evicted_bytes = 0ULL;
};

class DistributedQuotaWaterFiller {
public:
    explicit DistributedQuotaWaterFiller(WaterFillerConfig cfg = {}) noexcept
        : cfg_(cfg) {}

    const WaterFillerConfig& config() const noexcept { return cfg_; }

    WaterFillPlanResult plan(
        const std::vector<KvPageDescriptor>& all_pages,
        uint64_t vram_promotion_budget_bytes,
        uint64_t tier1_capacity_bytes,
        uint64_t current_tier1_used_bytes) const {
        WaterFillPlanResult result{};
        if (vram_promotion_budget_bytes == 0ULL || all_pages.empty()) {
            return result;
        }

        // Partition Tier 2 promotion candidates by layer and collect Tier 1 evictables.
        std::unordered_map<uint32_t, std::vector<const KvPageDescriptor*>> tier2_by_layer;
        std::vector<const KvPageDescriptor*> tier1_evictable;
        std::vector<uint32_t> layers;

        for (const auto& p : all_pages) {
            if (p.tier == KvTier::Tier2_HostPinned && p.byte_size > 0u) {
                auto it = tier2_by_layer.find(p.layer_id);
                if (it == tier2_by_layer.end()) {
                    layers.push_back(p.layer_id);
                    tier2_by_layer.emplace(p.layer_id, std::vector<const KvPageDescriptor*>{&p});
                } else {
                    it->second.push_back(&p);
                }
            } else if (p.tier == KvTier::Tier1_VramCompressed && !p.pinned_tier0 &&
                       p.byte_size > 0u) {
                tier1_evictable.push_back(&p);
            }
        }

        if (layers.empty()) {
            return result;
        }
        std::sort(layers.begin(), layers.end());

        // Step 1: Distributed water-filling quota allocation across layers.
        std::unordered_map<uint32_t, uint64_t> layer_demand_bytes;
        std::unordered_map<uint32_t, double> layer_salience_sum;
        double total_salience = 0.0;

        for (uint32_t lid : layers) {
            uint64_t demand = 0ULL;
            double s_sum = 0.0;
            for (const KvPageDescriptor* p : tier2_by_layer[lid]) {
                demand += static_cast<uint64_t>(p->byte_size);
                s_sum += static_cast<double>(std::max(0.0f, p->attention_salience));
            }
            layer_demand_bytes[lid] = demand;
            layer_salience_sum[lid] = s_sum;
            total_salience += s_sum;
        }

        std::unordered_map<uint32_t, uint64_t> layer_quota_bytes;
        uint64_t allocated_bytes = 0ULL;

        // Pass 1a: Guaranteed minimum floor per layer (clamped to demand and budget).
        for (uint32_t lid : layers) {
            const uint64_t floor_req = std::min(cfg_.min_layer_quota_bytes, layer_demand_bytes[lid]);
            const uint64_t grant = std::min(floor_req, vram_promotion_budget_bytes - allocated_bytes);
            layer_quota_bytes[lid] = grant;
            allocated_bytes += grant;
        }

        // Pass 1b: Water-fill remaining budget proportional to layer salience.
        for (int iter = 0; iter < 4 && allocated_bytes < vram_promotion_budget_bytes; ++iter) {
            const uint64_t remaining = vram_promotion_budget_bytes - allocated_bytes;
            double active_weight = 0.0;
            for (uint32_t lid : layers) {
                if (layer_quota_bytes[lid] < layer_demand_bytes[lid]) {
                    const double w = (total_salience > 0.0) ? layer_salience_sum[lid] : 1.0;
                    active_weight += (w > 0.0) ? w : 1e-6;
                }
            }
            if (active_weight <= 0.0) {
                break;
            }
            uint64_t newly_added = 0ULL;
            for (uint32_t lid : layers) {
                const uint64_t headroom = layer_demand_bytes[lid] - layer_quota_bytes[lid];
                if (headroom == 0ULL) {
                    continue;
                }
                const double w = (total_salience > 0.0)
                                     ? std::max(layer_salience_sum[lid], 1e-6)
                                     : 1.0;
                const uint64_t share = static_cast<uint64_t>(
                    static_cast<double>(remaining) * (w / active_weight));
                const uint64_t grant = std::min(headroom, std::min(share, remaining - newly_added));
                layer_quota_bytes[lid] += grant;
                newly_added += grant;
            }
            allocated_bytes += newly_added;
            if (newly_added == 0ULL) {
                // Distribute remainder 1 page-worth / byte-wise to first layer with headroom.
                for (uint32_t lid : layers) {
                    const uint64_t headroom = layer_demand_bytes[lid] - layer_quota_bytes[lid];
                    if (headroom > 0ULL && allocated_bytes < vram_promotion_budget_bytes) {
                        const uint64_t extra = std::min(
                            headroom, vram_promotion_budget_bytes - allocated_bytes);
                        layer_quota_bytes[lid] += extra;
                        allocated_bytes += extra;
                    }
                }
                break;
            }
        }

        // Step 2: Greedy NMS selection per layer within its water-filled quota.
        std::vector<const KvPageDescriptor*> promoted_ptrs;
        uint64_t total_promoted_bytes = 0ULL;

        for (uint32_t lid : layers) {
            const uint64_t quota = layer_quota_bytes[lid];
            if (quota == 0ULL) {
                continue;
            }
            const auto& candidates = tier2_by_layer[lid];
            const size_t n = candidates.size();
            std::vector<bool> selected(n, false);
            std::vector<float> penalty(n, 0.0f);
            uint64_t layer_used = 0ULL;

            while (layer_used < quota) {
                size_t best_idx = n;
                float best_score = -1.0f;
                for (size_t i = 0; i < n; ++i) {
                    if (selected[i]) {
                        continue;
                    }
                    const uint64_t sz = static_cast<uint64_t>(candidates[i]->byte_size);
                    if (layer_used + sz > quota) {
                        continue;
                    }
                    const float eff = candidates[i]->attention_salience *
                                      (1.0f - std::min(cfg_.nms_max_penalty, penalty[i]));
                    if (eff > best_score) {
                        best_score = eff;
                        best_idx = i;
                    }
                }
                if (best_idx == n) {
                    break;
                }
                selected[best_idx] = true;
                promoted_ptrs.push_back(candidates[best_idx]);
                layer_used += static_cast<uint64_t>(candidates[best_idx]->byte_size);
                total_promoted_bytes += static_cast<uint64_t>(candidates[best_idx]->byte_size);

                // Apply Greedy NMS distance penalty to nearby pages in the same layer.
                const float sigma = std::max(0.5f, cfg_.nms_distance_sigma_pages);
                const float inv_2sigma2 = 1.0f / (2.0f * sigma * sigma);
                const int64_t chosen_page_pos =
                    static_cast<int64_t>(candidates[best_idx]->token_start / kPageTokens);

                for (size_t j = 0; j < n; ++j) {
                    if (selected[j]) {
                        continue;
                    }
                    const int64_t j_pos =
                        static_cast<int64_t>(candidates[j]->token_start / kPageTokens);
                    const float dist = static_cast<float>(std::abs(j_pos - chosen_page_pos));
                    const float decay = std::exp(-dist * dist * inv_2sigma2);
                    penalty[j] = std::min(cfg_.nms_max_penalty,
                                          penalty[j] + cfg_.nms_penalty_weight * decay);
                }
            }
        }

        // Step 3: Coalesce promoted pages into contiguous H2D DMA runs.
        std::sort(promoted_ptrs.begin(), promoted_ptrs.end(),
                  [](const KvPageDescriptor* a, const KvPageDescriptor* b) {
                      if (a->layer_id != b->layer_id) return a->layer_id < b->layer_id;
                      if (a->page_id != b->page_id) return a->page_id < b->page_id;
                      return a->host_offset_bytes < b->host_offset_bytes;
                  });

        result.promoted_page_ids.reserve(promoted_ptrs.size());
        for (const KvPageDescriptor* p : promoted_ptrs) {
            result.promoted_page_ids.push_back(p->page_id);
        }
        result.promoted_bytes = total_promoted_bytes;

        if (cfg_.coalesce_h2d_dma_runs) {
            for (const KvPageDescriptor* p : promoted_ptrs) {
                if (!result.coalesced_h2d_runs.empty()) {
                    DmaPromotionRun& back = result.coalesced_h2d_runs.back();
                    const bool same_layer = (back.layer_id == p->layer_id);
                    const bool contiguous_id =
                        (back.start_page_id + back.page_count == p->page_id);
                    const bool contiguous_host =
                        (back.host_src_offset_bytes + back.total_bytes == p->host_offset_bytes);
                    if (same_layer && contiguous_id && contiguous_host) {
                        back.page_count += 1u;
                        back.total_bytes += static_cast<uint64_t>(p->byte_size);
                        back.page_ids.push_back(p->page_id);
                        continue;
                    }
                }
                DmaPromotionRun run{};
                run.layer_id = p->layer_id;
                run.start_page_id = p->page_id;
                run.page_count = 1u;
                run.host_src_offset_bytes = p->host_offset_bytes;
                run.vram_dst_offset_bytes = p->vram_offset_bytes;
                run.total_bytes = static_cast<uint64_t>(p->byte_size);
                run.page_ids.push_back(p->page_id);
                result.coalesced_h2d_runs.push_back(std::move(run));
            }
        } else {
            for (const KvPageDescriptor* p : promoted_ptrs) {
                DmaPromotionRun run{};
                run.layer_id = p->layer_id;
                run.start_page_id = p->page_id;
                run.page_count = 1u;
                run.host_src_offset_bytes = p->host_offset_bytes;
                run.vram_dst_offset_bytes = p->vram_offset_bytes;
                run.total_bytes = static_cast<uint64_t>(p->byte_size);
                run.page_ids.push_back(p->page_id);
                result.coalesced_h2d_runs.push_back(std::move(run));
            }
        }

        // Step 4: Select lowest-salience Tier 1 pages for eviction if VRAM exceeds capacity.
        const uint64_t projected_tier1 = current_tier1_used_bytes + total_promoted_bytes;
        if (projected_tier1 > tier1_capacity_bytes) {
            const uint64_t deficit = projected_tier1 - tier1_capacity_bytes;
            std::sort(tier1_evictable.begin(), tier1_evictable.end(),
                      [](const KvPageDescriptor* a, const KvPageDescriptor* b) {
                          if (a->attention_salience != b->attention_salience) {
                              return a->attention_salience < b->attention_salience;
                          }
                          if (a->last_access_step != b->last_access_step) {
                              return a->last_access_step < b->last_access_step;
                          }
                          return a->page_id < b->page_id;
                      });
            uint64_t freed = 0ULL;
            for (const KvPageDescriptor* p : tier1_evictable) {
                if (freed >= deficit) {
                    break;
                }
                result.evicted_tier1_page_ids.push_back(p->page_id);
                freed += static_cast<uint64_t>(p->byte_size);
            }
            result.evicted_bytes = freed;
        }

        return result;
    }

private:
    WaterFillerConfig cfg_{};
};

}  // namespace common
}  // namespace strata

#endif  // STRATA_COMMON_RX7800XT_KV_TIERED_PAGER_HPP
