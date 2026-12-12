// SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
// SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later
//
// engine/src/mix/mix_pr27_sota_bridge.hpp
// Opt-in runtime bridge wiring PR #27 model-agnostic SOTA planner headers into strata-mix:
//   - STRATA_HIP_GRAPH_BUCKET=1     (hip_graph_bucket_planner.hpp)
//   - STRATA_ADVANCED_SAMPLER=1     (advanced_sampler_pipeline.hpp)
//   - STRATA_DYNAMIC_ROPE_YARN=1    (dynamic_rope_ntk_yarn_planner.hpp)
//   - STRATA_THERMAL_SUSTAIN_GOV=1  (thermal_sustain_governor.hpp)
//   - STRATA_CHUNKED_PREFILL_SCHED=1 (chunked_prefill_scheduler.hpp)
// All flags default OFF and are dynamically evaluated; zero runtime overhead when OFF.

#pragma once

#include "strata/core/advanced_sampler_pipeline.hpp"
#include "strata/core/chunked_prefill_scheduler.hpp"
#include "strata/core/dynamic_rope_ntk_yarn_planner.hpp"
#include "strata/core/hip_graph_bucket_planner.hpp"
#include "strata/core/thermal_sustain_governor.hpp"

#include <cstdio>
#include <cstdint>
#include <fstream>
#include <string>

namespace strata::mix {

struct Pr27SotaMixBridge {
    bool use_hip_graph_bucket = false;
    bool use_advanced_sampler = false;
    bool use_dynamic_rope_yarn = false;
    bool use_thermal_gov = false;
    bool use_chunked_prefill = false;

    strata::core::HipGraphBucketPlanner graph_bucket_planner;
    strata::core::AdvancedSamplerPipeline sampler_pipeline;
    strata::core::ThermalSustainGovernor thermal_gov;
    strata::core::DynamicRopePlanResult rope_plan{};

    void init(int max_ctx, size_t vocab_size) {
        use_hip_graph_bucket = strata::core::hip_graph_bucket_enabled();
        use_advanced_sampler = strata::core::advanced_sampler_enabled();
        use_dynamic_rope_yarn = strata::core::dynamic_rope_planner_enabled();
        use_thermal_gov = strata::core::thermal_sustain_gov_enabled();
        use_chunked_prefill = strata::core::chunked_prefill_sched_enabled();

        if (use_advanced_sampler && vocab_size > 0) {
            sampler_pipeline.reserve(vocab_size);
        }

        if (use_dynamic_rope_yarn && max_ctx > 0) {
            strata::core::DynamicRopePlanModelSpec m{};
            m.num_layers = 10u;  // 10 QSA attention layers in Qwen4-35B-A3B
            m.num_kv_heads = 2u;
            m.head_dim = 256u;
            m.rotary_dim = 64u;
            m.original_ctx = 262144u;
            m.base_freq = 10000000.0;
            m.kv_format = strata::core::DynamicRopePlanKvFormat::Q8_0;

            strata::core::DynamicRopePlanScalingSpec s{};
            s.mode = strata::core::DynamicRopePlanMode::Yarn;
            s.target_ctx = static_cast<std::uint32_t>(max_ctx);

            strata::core::DynamicRopePlanBudgetSpec b{};
            b.hw_profile = strata::core::DynamicRopePlanHwProfile::Rx7800Xt16G;
            b.allow_ssd_spill = false;

            rope_plan = strata::core::dynamic_rope_plan_compute(m, s, b);
            std::fprintf(stderr,
                "[pr27-sota] DynamicRoPE/YaRN: target_ctx=%llu scale=%.3f attn_factor=%.4f status=%u\n",
                static_cast<unsigned long long>(rope_plan.requested_target_ctx), rope_plan.scale_factor,
                rope_plan.attn_factor, static_cast<unsigned>(rope_plan.status));
        }

        if (use_hip_graph_bucket) {
            const auto st = graph_bucket_planner.stats();
            std::fprintf(stderr,
                "[pr27-sota] HipGraphBucketPlanner active (max_entries=%zu, vram_budget=%llu B, ssd_spill=%llu B)\n",
                st.max_entries,
                static_cast<unsigned long long>(st.vram_budget_bytes),
                static_cast<unsigned long long>(st.ssd_spill_bytes));
        }

        if (use_thermal_gov) {
            const auto act = poll_thermal_once();
            std::fprintf(stderr,
                "[pr27-sota] ThermalSustainGovernor active (band=%u, governor_active=%d)\n",
                static_cast<unsigned>(act.system_band), act.governor_active ? 1 : 0);
        }

        if (use_chunked_prefill) {
            std::fprintf(stderr, "[pr27-sota] ChunkedPrefillScheduler active (0-SSD guarded)\n");
        }
    }

    strata::core::ThermalSustainAction poll_thermal_once() noexcept {
        strata::core::SystemThermalTelemetry tel{};
        // Best-effort lightweight sysfs read (non-blocking)
        double temp_c = 55.0;
        for (int hw = 0; hw < 8; ++hw) {
            std::string p = "/sys/class/hwmon/hwmon" + std::to_string(hw) + "/name";
            std::ifstream nf(p);
            std::string nm;
            if (nf && std::getline(nf, nm) && nm == "amdgpu") {
                std::ifstream tf("/sys/class/hwmon/hwmon" + std::to_string(hw) + "/temp1_input");
                long milli = 0;
                if (tf >> milli && milli > 0) {
                    temp_c = static_cast<double>(milli) / 1000.0;
                }
                break;
            }
        }
        tel.amd_gpu.edge_temp_c = temp_c;
        tel.amd_gpu.hotspot_temp_c = temp_c + 8.0;
        tel.amd_gpu.vram_temp_c = temp_c + 6.0;
        tel.amd_gpu.power_w = 180.0;
        tel.amd_gpu.fan_rpm_pct = 45.0;
        return thermal_gov.update(tel);
    }
};

}  // namespace strata::mix
