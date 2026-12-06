#pragma once
// engine/include/strata/core/bottleneck_budget_v2.hpp
//
// PR #16 Wave 2 — Package I4:
// Unified End-to-End Bottleneck Eliminator & Cumulative Roofline Ledger
// Target: AMD Radeon RX 7800 XT (gfx1101, 624 GB/s GDDR6) + Qwen4-35B-A3B
//
// Opt-in telemetry & roofline accounting:
//   - Env var STRATA_BOTTLENECK_TELEMETRY: strictly opt-in, default OFF.
//     Only "1" enables telemetry; unset, "", "0", or any other value -> disabled.
//   - Pure observation / modeling: Delta-KLD = 0.0 (zero quality degradation).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace strata::core {

enum class BottleneckKind : std::uint8_t {
    Gddr6Bandwidth = 0,
    CpuMissStall = 1,
    PciePrefetchExposed = 2,
    WddmMailboxSync = 3,
    LaunchOverhead = 4,
};

inline const char* bottleneck_kind_name(BottleneckKind kind) noexcept {
    switch (kind) {
        case BottleneckKind::Gddr6Bandwidth:
            return "GDDR6_BW";
        case BottleneckKind::CpuMissStall:
            return "CPU_MISS_STALL";
        case BottleneckKind::PciePrefetchExposed:
            return "PCIE_PREFETCH_EXPOSED";
        case BottleneckKind::WddmMailboxSync:
            return "WDDM_MAILBOX_SYNC";
        case BottleneckKind::LaunchOverhead:
            return "LAUNCH_OVERHEAD";
    }
    return "UNKNOWN";
}

enum class WorkloadKind : std::uint8_t {
    Japanese = 0,
    Code = 1,
};

inline const char* workload_kind_name(WorkloadKind workload) noexcept {
    switch (workload) {
        case WorkloadKind::Japanese:
            return "Japanese";
        case WorkloadKind::Code:
            return "Code";
    }
    return "Unknown";
}

inline bool bottleneck_telemetry_enabled() noexcept {
    const char* raw = std::getenv("STRATA_BOTTLENECK_TELEMETRY");
    if (raw == nullptr) {
        return false;
    }
    return std::strcmp(raw, "1") == 0;
}

struct BottleneckTelemetryConfig {
    bool enabled = false;
    double delta_kld = 0.0;

    static BottleneckTelemetryConfig from_env() noexcept {
        BottleneckTelemetryConfig cfg;
        cfg.enabled = bottleneck_telemetry_enabled();
        cfg.delta_kld = 0.0;
        return cfg;
    }
};

struct StageBudgetV2Input {
    std::string stage_id;
    std::string stage_label;
    std::string workload;

    double gddr6_peak_gbps = 624.0;
    double gddr6_efficiency = 0.78;
    double active_bytes_per_token_gb = 1.81875;
    double dense_and_shared_fraction = 0.30;

    double vram_hit_rate = 0.35;
    double cpu_miss_effective_gbps = 53.75;
    double cpu_miss_overlap_ratio = 0.0;

    double pcie_prefetch_fraction = 0.0;
    double pcie_effective_gbps = 26.0;
    double pcie_prefetch_overlap_ratio = 0.0;

    double wddm_mailbox_sync_ms = 1.80;
    double launch_overhead_ms = 1.60;

    double mtp_speedup = 2.45;

    double delta_kld = 0.0;
};

struct StageBudgetV2Report {
    std::string stage_id;
    std::string stage_label;
    std::string workload;

    double gddr6_read_ms = 0.0;
    double cpu_miss_stall_ms = 0.0;
    double pcie_prefetch_exposed_ms = 0.0;
    double wddm_mailbox_sync_ms = 0.0;
    double launch_overhead_ms = 0.0;
    double total_ms = 0.0;

    double mtp_off_tok_s = 0.0;
    double mtp_on_tok_s = 0.0;
    double ceiling_pct = 0.0;

    BottleneckKind dominant_bottleneck = BottleneckKind::Gddr6Bandwidth;
    double delta_kld = 0.0;

    double component_sum_ms() const noexcept {
        return gddr6_read_ms + cpu_miss_stall_ms + pcie_prefetch_exposed_ms +
               wddm_mailbox_sync_ms + launch_overhead_ms;
    }
};

namespace detail {

inline double clamp01(double v) noexcept {
    if (!std::isfinite(v)) return 0.0;
    return std::max(0.0, std::min(1.0, v));
}

inline double positive_or_floor(double v, double floor_val) noexcept {
    if (!std::isfinite(v) || v < floor_val) return floor_val;
    return v;
}

inline double non_negative(double v) noexcept {
    if (!std::isfinite(v) || v < 0.0) return 0.0;
    return v;
}

inline BottleneckKind classify_dominant_bottleneck(double gddr6_ms,
                                                   double cpu_miss_ms,
                                                   double pcie_exposed_ms,
                                                   double wddm_sync_ms,
                                                   double launch_ms) noexcept {
    const std::array<std::pair<BottleneckKind, double>, 5> components = {{
        {BottleneckKind::Gddr6Bandwidth, gddr6_ms},
        {BottleneckKind::CpuMissStall, cpu_miss_ms},
        {BottleneckKind::PciePrefetchExposed, pcie_exposed_ms},
        {BottleneckKind::WddmMailboxSync, wddm_sync_ms},
        {BottleneckKind::LaunchOverhead, launch_ms},
    }};

    BottleneckKind best_kind = components[0].first;
    double best_val = components[0].second;
    for (std::size_t i = 1; i < components.size(); ++i) {
        if (components[i].second > best_val) {
            best_val = components[i].second;
            best_kind = components[i].first;
        }
    }
    return best_kind;
}

}  // namespace detail

inline StageBudgetV2Report evaluate_stage_budget_v2(const StageBudgetV2Input& in) {
    StageBudgetV2Report out;
    out.stage_id = in.stage_id;
    out.stage_label = in.stage_label;
    out.workload = in.workload;
    out.delta_kld = 0.0;

    const double peak_gbps = detail::positive_or_floor(in.gddr6_peak_gbps, 1e-6);
    const double gddr6_eff = detail::positive_or_floor(detail::clamp01(in.gddr6_efficiency), 1e-6);
    const double active_gb = detail::non_negative(in.active_bytes_per_token_gb);
    const double dense_frac = detail::clamp01(in.dense_and_shared_fraction);
    const double routed_frac = 1.0 - dense_frac;

    const double hit_rate = detail::clamp01(in.vram_hit_rate);
    const double miss_rate = 1.0 - hit_rate;

    const double prefetch_frac = detail::clamp01(in.pcie_prefetch_fraction);
    const double prefetch_overlap = detail::clamp01(in.pcie_prefetch_overlap_ratio);
    const double cpu_overlap = detail::clamp01(in.cpu_miss_overlap_ratio);

    const double cpu_gbps = detail::positive_or_floor(in.cpu_miss_effective_gbps, 1e-6);
    const double pcie_gbps = detail::positive_or_floor(in.pcie_effective_gbps, 1e-6);

    const double cold_miss_gb = active_gb * routed_frac * miss_rate;
    const double prefetched_gb = cold_miss_gb * prefetch_frac;
    const double cpu_cold_gb = cold_miss_gb * (1.0 - prefetch_frac);
    const double gddr6_read_gb = active_gb * (dense_frac + routed_frac * hit_rate) + prefetched_gb;

    const double effective_gddr6_gbps = peak_gbps * gddr6_eff;
    out.gddr6_read_ms = (gddr6_read_gb / effective_gddr6_gbps) * 1000.0;
    out.cpu_miss_stall_ms = (cpu_cold_gb / cpu_gbps) * (1.0 - cpu_overlap) * 1000.0;
    out.pcie_prefetch_exposed_ms = (prefetched_gb / pcie_gbps) * (1.0 - prefetch_overlap) * 1000.0;
    out.wddm_mailbox_sync_ms = detail::non_negative(in.wddm_mailbox_sync_ms);
    out.launch_overhead_ms = detail::non_negative(in.launch_overhead_ms);

    out.total_ms = out.gddr6_read_ms + out.cpu_miss_stall_ms + out.pcie_prefetch_exposed_ms +
                   out.wddm_mailbox_sync_ms + out.launch_overhead_ms;

    if (out.total_ms > 0.0) {
        out.mtp_off_tok_s = 1000.0 / out.total_ms;
        const double mtp_mult = detail::positive_or_floor(in.mtp_speedup, 1.0);
        out.mtp_on_tok_s = out.mtp_off_tok_s * mtp_mult;

        const double ideal_gddr6_ms = (active_gb / peak_gbps) * 1000.0;
        out.ceiling_pct = (ideal_gddr6_ms / out.total_ms) * 100.0;
    }

    out.dominant_bottleneck = detail::classify_dominant_bottleneck(
        out.gddr6_read_ms,
        out.cpu_miss_stall_ms,
        out.pcie_prefetch_exposed_ms,
        out.wddm_mailbox_sync_ms,
        out.launch_overhead_ms);

    return out;
}

inline std::vector<StageBudgetV2Report> evaluate_cumulative_attack_ladder(WorkloadKind workload) {
    const bool is_ja = (workload == WorkloadKind::Japanese);
    const std::string wl_name = workload_kind_name(workload);

    const double base_hit = is_ja ? 0.35 : 0.45;
    const double base_mtp_mult = is_ja ? 2.45 : 2.6776;
    const double base_cpu_gbps = 53.75;
    const double base_wddm_ms = 1.80;
    const double base_launch_ms = 1.60;

    std::vector<StageBudgetV2Report> ladder;
    ladder.reserve(7);

    StageBudgetV2Input s0;
    s0.stage_id = "Stage 0";
    s0.stage_label = "Measured rx7800xt-opt baseline";
    s0.workload = wl_name;
    s0.gddr6_peak_gbps = 624.0;
    s0.gddr6_efficiency = 0.78;
    s0.active_bytes_per_token_gb = 1.81875;
    s0.dense_and_shared_fraction = 0.30;
    s0.vram_hit_rate = base_hit;
    s0.cpu_miss_effective_gbps = base_cpu_gbps;
    s0.cpu_miss_overlap_ratio = 0.0;
    s0.pcie_prefetch_fraction = 0.0;
    s0.pcie_effective_gbps = 26.0;
    s0.pcie_prefetch_overlap_ratio = 0.0;
    s0.wddm_mailbox_sync_ms = base_wddm_ms;
    s0.launch_overhead_ms = base_launch_ms;
    s0.mtp_speedup = base_mtp_mult;
    ladder.push_back(evaluate_stage_budget_v2(s0));

    StageBudgetV2Input s1 = s0;
    s1.stage_id = "Stage 1";
    s1.stage_label = "+ H1 (Knapsack Cache, -57% misses)";
    s1.vram_hit_rate = 1.0 - (1.0 - base_hit) * 0.43;
    ladder.push_back(evaluate_stage_budget_v2(s1));

    StageBudgetV2Input s2 = s1;
    s2.stage_id = "Stage 2";
    s2.stage_label = "+ H2 (Zen 5 Q8_0 GEMV, 1.55x cold)";
    s2.cpu_miss_effective_gbps = base_cpu_gbps * 1.55;
    ladder.push_back(evaluate_stage_budget_v2(s2));

    StageBudgetV2Input s3 = s2;
    s3.stage_id = "Stage 3";
    s3.stage_label = "+ H3 + H4 (Persistent + Zero-Sync, -96.8%)";
    s3.wddm_mailbox_sync_ms = base_wddm_ms * (1.0 - 0.968);
    s3.launch_overhead_ms = base_launch_ms * (1.0 - 0.968);
    ladder.push_back(evaluate_stage_budget_v2(s3));

    StageBudgetV2Input s4 = s3;
    s4.stage_id = "Stage 4";
    s4.stage_label = "+ I1 + I2 (MTP Prefetch + Coherent Overlap)";
    s4.pcie_prefetch_fraction = 0.65;
    s4.pcie_prefetch_overlap_ratio = 0.88;
    s4.cpu_miss_overlap_ratio = 0.55;
    s4.wddm_mailbox_sync_ms = s3.wddm_mailbox_sync_ms * 0.40;
    ladder.push_back(evaluate_stage_budget_v2(s4));

    StageBudgetV2Input s5_partial = s4;
    s5_partial.stage_id = "Stage 5a";
    s5_partial.stage_label = "+ I3 (dwordx4 94% BW, Partial VRAM)";
    s5_partial.gddr6_efficiency = 0.94;
    ladder.push_back(evaluate_stage_budget_v2(s5_partial));

    StageBudgetV2Input s5_full = s5_partial;
    s5_full.stage_id = "Stage 5b";
    s5_full.stage_label = "+ I3 (dwordx4 94% BW, 100% VRAM)";
    s5_full.vram_hit_rate = 1.0;
    ladder.push_back(evaluate_stage_budget_v2(s5_full));

    return ladder;
}

struct CumulativeAttackLadder {
    std::vector<StageBudgetV2Report> japanese;
    std::vector<StageBudgetV2Report> code;
};

inline CumulativeAttackLadder evaluate_cumulative_attack_ladder() {
    CumulativeAttackLadder all;
    all.japanese = evaluate_cumulative_attack_ladder(WorkloadKind::Japanese);
    all.code = evaluate_cumulative_attack_ladder(WorkloadKind::Code);
    return all;
}

}  // namespace strata::core
