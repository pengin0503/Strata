#!/usr/bin/env python3
"""
RX 7800 XT (gfx1101, 16 GB VRAM / 15,408 MiB WDDM / 14.50 GiB safe HIP cap)
+ Ryzen 7 9700X + 32 GB DDR5 Zero-SSD-I/O Multi-Model VRAM/RAM Planner.

Supports:
  - Qwen4-4B, Qwen4-9B (3.5-9B / Surgery), Qwen4-27B Dense,
    Qwen4-35B-A3B MoE, Qwen4-Flash (3.8-Flash-Next 125B MoE)
  - Gemma 4 E4B, 12B Unified, 26B-A4B MoE, 31B Dense (future-proof for Gemma 5)

Enforces strict hardware guardrails:
  - Zero SSD I/O (combined resident VRAM + RAM <= 40.0 GiB)
  - Windows HIP safe cap <= 14.50 GiB (pinned <= 13.42 GiB)
  - Rejects FP8 on gfx1101 (no native FP8 WMMA -> Q8_0 strictly faster)
  - Never emits GPU_MAX_HW_QUEUES=6 (TheRock #9306) or GGML_HIP_ROCWMMA_FATTN=ON (#24437)
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

WDDM_BUDGET_GIB = 15.046875     # 15,408 MiB
SAFE_HIP_CAP_GIB = 14.50        # Prevents WDDM shared-memory eviction
PARTIAL_PIN_CAP_GIB = 13.42     # STRATA_PARTIAL_PIN_GIB
USABLE_RAM_GIB = 25.50          # 31.19 GiB usable minus Windows 11
EFFECTIVE_BW_GBS = 510.0        # ~82% of 624 GB/s GDDR6

KV_BYTES_PER_TOK_HEAD_D256: Dict[str, float] = {
    "fp16": 1024.0,
    "q8_0": 544.0,
    "k8v4": 416.0,
    "q4_0": 288.0,
    "octave_k3v4": 248.0,
    "octave_k3v3": 216.0,
    "octave_k3v3_compact": 196.0,
}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    family: str
    is_moe: bool
    n_layers: int
    global_kv_layers: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool
    swa_kv_layers: int
    swa_window: int
    swa_kv_heads: int
    swa_head_dim: int
    gdn_state_gib: float
    runtime_scratch_gib: float
    ple_params_b: float
    ple_min_bits: float
    non_expert_core_gib: float
    quant_weights_gib: Dict[str, float]


MODELS: Dict[str, ModelSpec] = {
    "qwen4-4b": ModelSpec(
        key="qwen4-4b", name="Qwen4-4B (3.5-4B proxy)", family="qwen4exp",
        is_moe=False, n_layers=32, global_kv_layers=8, global_kv_heads=4,
        global_head_dim=256, global_k_eq_v=False, swa_kv_layers=0, swa_window=0,
        swa_kv_heads=0, swa_head_dim=256, gdn_state_gib=0.051, runtime_scratch_gib=0.70,
        ple_params_b=0.0, ple_min_bits=2.0, non_expert_core_gib=0.0,
        quant_weights_gib={"Q4_K_M": 2.51, "Q6_K": 3.26, "Q8_0": 4.19, "FP8": 4.25},
    ),
    "qwen4-9b": ModelSpec(
        key="qwen4-9b", name="Qwen4-9B (3.5-9B / Surgery proxy)", family="qwen4exp",
        is_moe=False, n_layers=32, global_kv_layers=8, global_kv_heads=4,
        global_head_dim=256, global_k_eq_v=False, swa_kv_layers=0, swa_window=0,
        swa_kv_heads=0, swa_head_dim=256, gdn_state_gib=0.051, runtime_scratch_gib=0.70,
        ple_params_b=0.0, ple_min_bits=2.0, non_expert_core_gib=0.0,
        quant_weights_gib={"Surgery-GGUF": 3.05, "Q4_K_M": 5.29, "Q6_K": 6.95, "Q8_0": 8.88, "FP8": 8.94},
    ),
    "qwen4-27b": ModelSpec(
        key="qwen4-27b", name="Qwen4-27B Dense", family="qwen4exp",
        is_moe=False, n_layers=64, global_kv_layers=16, global_kv_heads=4,
        global_head_dim=256, global_k_eq_v=False, swa_kv_layers=0, swa_window=0,
        swa_kv_heads=0, swa_head_dim=256, gdn_state_gib=0.146, runtime_scratch_gib=0.70,
        ple_params_b=0.0, ple_min_bits=2.0, non_expert_core_gib=0.0,
        quant_weights_gib={
            "NariQ-2.5bpw": 7.86, "UD-Q2_K_XL": 9.15, "NariQ-3.0bpw": 9.43,
            "IQ3_XXS": 10.15, "IQ3_S-GSQ": 10.96, "IQ3_S": 11.27,
            "IQ4_XS": 13.41, "Q4_K_M": 15.46,
        },
    ),
    "qwen4-35b-a3b": ModelSpec(
        key="qwen4-35b-a3b", name="Qwen4-35B-A3B MoE", family="qwen4exp",
        is_moe=True, n_layers=40, global_kv_layers=10, global_kv_heads=2,
        global_head_dim=256, global_k_eq_v=False, swa_kv_layers=0, swa_window=0,
        swa_kv_heads=0, swa_head_dim=256, gdn_state_gib=0.065, runtime_scratch_gib=1.00,
        ple_params_b=20.5, ple_min_bits=2.10, non_expert_core_gib=2.85,
        quant_weights_gib={"UD-IQ2_XXS": 12.80, "UD-IQ3_XXS": 16.20, "UD-IQ4_XS": 19.07, "UD-Q4_K_M": 22.05},
    ),
    "qwen4-flash-125b": ModelSpec(
        key="qwen4-flash-125b", name="Qwen4-Flash / 3.8-Flash-Next 125B MoE", family="qwen4exp",
        is_moe=True, n_layers=48, global_kv_layers=12, global_kv_heads=2,
        global_head_dim=256, global_k_eq_v=False, swa_kv_layers=0, swa_window=0,
        swa_kv_heads=0, swa_head_dim=256, gdn_state_gib=0.120, runtime_scratch_gib=1.20,
        ple_params_b=51.2, ple_min_bits=2.10, non_expert_core_gib=3.40,
        quant_weights_gib={"REAP256-IQ3_S": 24.50, "Gyro-S-TQ1_0": 27.64, "Gyro-M-TQ2_0": 34.98},
    ),
    "gemma4-12b": ModelSpec(
        key="gemma4-12b", name="Gemma 4 12B Unified", family="gemma4",
        is_moe=False, n_layers=48, global_kv_layers=8, global_kv_heads=1,
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=40, swa_window=1024,
        swa_kv_heads=8, swa_head_dim=256, gdn_state_gib=0.0, runtime_scratch_gib=0.70,
        ple_params_b=0.0, ple_min_bits=5.0, non_expert_core_gib=0.0,
        quant_weights_gib={"Q4_0": 7.12, "Q6_K": 9.80, "Q8_0": 12.60},
    ),
    "gemma4-26b-a4b": ModelSpec(
        key="gemma4-26b-a4b", name="Gemma 4 26B-A4B MoE", family="gemma4",
        is_moe=True, n_layers=30, global_kv_layers=5, global_kv_heads=2,
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=25, swa_window=1024,
        swa_kv_heads=8, swa_head_dim=256, gdn_state_gib=0.0, runtime_scratch_gib=0.90,
        ple_params_b=0.0, ple_min_bits=5.0, non_expert_core_gib=2.60,
        quant_weights_gib={"Q4_0": 15.09, "IQ4_XS": 13.80},
    ),
    "gemma4-31b": ModelSpec(
        key="gemma4-31b", name="Gemma 4 31B Dense", family="gemma4",
        is_moe=False, n_layers=60, global_kv_layers=10, global_kv_heads=4,
        global_head_dim=512, global_k_eq_v=True, swa_kv_layers=50, swa_window=1024,
        swa_kv_heads=16, swa_head_dim=256, gdn_state_gib=0.0, runtime_scratch_gib=0.80,
        ple_params_b=0.0, ple_min_bits=5.0, non_expert_core_gib=0.0,
        quant_weights_gib={"IQ3_S": 13.10, "Q4_0": 17.88},
    ),
}


def compute_kv_gib(spec: ModelSpec, ctx_tokens: int, kv_fmt: str) -> float:
    b_d256 = KV_BYTES_PER_TOK_HEAD_D256[kv_fmt]
    g_bytes_per_tok = b_d256 * (spec.global_head_dim / 256.0) * spec.global_kv_heads
    if spec.global_k_eq_v:
        g_bytes_per_tok *= 0.5
    global_bytes = spec.global_kv_layers * ctx_tokens * g_bytes_per_tok

    swa_eff_ctx = min(ctx_tokens, spec.swa_window) if spec.swa_window > 0 else 0
    s_bytes_per_tok = b_d256 * (spec.swa_head_dim / 256.0) * spec.swa_kv_heads
    swa_bytes = spec.swa_kv_layers * swa_eff_ctx * s_bytes_per_tok

    return (global_bytes + swa_bytes) / (1024.0 ** 3)


def compute_ple_gib(spec: ModelSpec, ple_bits: float) -> float:
    if spec.ple_params_b <= 0.0:
        return 0.0
    eff_bits = max(ple_bits, spec.ple_min_bits)
    return (spec.ple_params_b * 1e9 * (eff_bits / 8.0)) / (1024.0 ** 3)


def plan_deployment(
    model_key: str,
    quant: str,
    ctx_tokens: int,
    kv_fmt: str,
    ple_bits: float = 4.0,
    co_resident_4b: bool = False,
) -> Dict[str, object]:
    spec = MODELS[model_key]
    if quant not in spec.quant_weights_gib:
        raise ValueError(f"Unknown quant '{quant}' for {model_key}. Available: {list(spec.quant_weights_gib)}")

    weights_gib = spec.quant_weights_gib[quant]
    if ctx_tokens < 0:
        raise ValueError(f"ctx_tokens must be >= 0 (got {ctx_tokens})")
    if not math.isfinite(ple_bits) or ple_bits <= 0.0:
        ple_bits = spec.ple_min_bits
    kv_gib = compute_kv_gib(spec, ctx_tokens, kv_fmt)
    ple_gib = compute_ple_gib(spec, ple_bits)
    sidecar_vram_gib = 3.04 if co_resident_4b else 0.0
    fixed_vram = spec.gdn_state_gib + spec.runtime_scratch_gib + sidecar_vram_gib

    warnings: List[str] = []
    if "FP8" in quant.upper():
        warnings.append("REJECTED_ON_GFX1101: RDNA 3 lacks native FP8 WMMA; use Q8_0 instead.")

    vram_used = 0.0
    ram_used = 0.0
    mode = ""

    if not spec.is_moe:
        if weights_gib + kv_gib + fixed_vram <= SAFE_HIP_CAP_GIB:
            vram_used = weights_gib + kv_gib + fixed_vram
            ram_used = ple_gib
            mode = "100%_VRAM_ALL_RESIDENT"
        elif weights_gib + fixed_vram <= SAFE_HIP_CAP_GIB and (kv_gib + ple_gib) <= USABLE_RAM_GIB:
            vram_used = weights_gib + fixed_vram
            ram_used = kv_gib + ple_gib
            mode = "WEIGHTS_IN_VRAM_PINNED_DDR5_KV"
        elif (weights_gib + kv_gib + fixed_vram + ple_gib) <= (PARTIAL_PIN_CAP_GIB + USABLE_RAM_GIB):
            vram_used = PARTIAL_PIN_CAP_GIB
            ram_used = (weights_gib + kv_gib + fixed_vram + ple_gib) - vram_used
            mode = "PARTIAL_LAYER_SPLIT_DDR5_ZERO_SSD"
            warnings.append("Dense layer spill to DDR5 reduces decode speed; prefer IQ3_S/NariQ-3.0bpw.")
        else:
            vram_used = SAFE_HIP_CAP_GIB
            ram_used = (weights_gib + kv_gib + fixed_vram + ple_gib) - vram_used
            mode = "EXCEEDS_ZERO_SSD_BUDGET"
            warnings.append("Exceeds 16 GB VRAM + 32 GB RAM zero-SSD envelope!")
    else:
        min_vram = spec.non_expert_core_gib + kv_gib + fixed_vram
        routed_experts_gib = max(0.0, weights_gib - spec.non_expert_core_gib)
        if min_vram <= SAFE_HIP_CAP_GIB:
            hot_expert_vram = min(routed_experts_gib, max(0.0, SAFE_HIP_CAP_GIB - min_vram))
            cold_expert_ram = max(0.0, routed_experts_gib - hot_expert_vram)
            vram_used = min_vram + hot_expert_vram
            ram_used = cold_expert_ram + ple_gib
            if ram_used <= USABLE_RAM_GIB:
                mode = "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD"
            else:
                mode = "MOE_RAM_OVERFLOW_ENABLE_NGQ2_PLE"
                warnings.append("Host RAM > 25.5 GiB; enable NGQ2 2.10-bpp PLE or smaller quant to keep 0 B SSD I/O.")
        else:
            vram_used = SAFE_HIP_CAP_GIB
            ram_used = (min_vram - SAFE_HIP_CAP_GIB) + routed_experts_gib + ple_gib
            mode = "VRAM_EXCEEDED_REDUCE_KV_OR_SIDECAR"
            warnings.append("Non-expert core + KV exceeds 14.50 GiB cap; shrink KV quant or disable sidecar.")

    zero_ssd_ok = (vram_used <= SAFE_HIP_CAP_GIB + 1e-6) and (ram_used <= USABLE_RAM_GIB + 1e-6)
    est_decode_tps: Optional[float] = None
    if mode == "100%_VRAM_ALL_RESIDENT":
        active_gb = (weights_gib + min(kv_gib, 0.5 if spec.family == "qwen4exp" else kv_gib)) * 1.073741824
        est_decode_tps = round(EFFECTIVE_BW_GBS / max(active_gb, 0.1), 1)

    return {
        "model": spec.name,
        "quant": quant,
        "context_tokens": ctx_tokens,
        "kv_format": kv_fmt,
        "ple_bits": ple_bits if spec.ple_params_b > 0 else None,
        "co_resident_4b_sidecar": co_resident_4b,
        "weights_gib": round(weights_gib, 3),
        "kv_gib": round(kv_gib, 3),
        "ple_ram_gib": round(ple_gib, 3),
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "mode": mode,
        "zero_ssd_io_verified": zero_ssd_ok,
        "est_base_decode_tps": est_decode_tps,
        "warnings": warnings,
        "recommended_env": {
            "HIP_VISIBLE_DEVICES": "0",
            "GPU_MAX_HW_QUEUES": "1",
            "STRATA_PARTIAL_PIN_GIB": str(PARTIAL_PIN_CAP_GIB),
            "STRATA_PLE_RAM_NOPIN": "1" if spec.ple_params_b > 0 else "0",
            "STRATA_V8_MULTIMODEL": "1",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="RX 7800 XT Zero-SSD Multi-Model Planner")
    parser.add_argument("--model", choices=sorted(MODELS.keys()), default="qwen4-27b")
    parser.add_argument("--quant", default="IQ3_S-GSQ")
    parser.add_argument("--ctx", type=int, default=131072)
    parser.add_argument("--kv", choices=sorted(KV_BYTES_PER_TOK_HEAD_D256.keys()), default="octave_k3v3_compact")
    parser.add_argument("--ple-bits", type=float, default=4.0)
    parser.add_argument("--co-resident-4b", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        r1 = plan_deployment("qwen4-27b", "IQ3_S-GSQ", 131072, "octave_k3v3_compact")
        assert r1["mode"] == "100%_VRAM_ALL_RESIDENT" and r1["zero_ssd_io_verified"]
        r2 = plan_deployment("qwen4-27b", "IQ3_S-GSQ", 524288, "octave_k3v3_compact")
        assert r2["mode"] == "WEIGHTS_IN_VRAM_PINNED_DDR5_KV" and r2["zero_ssd_io_verified"]
        r3 = plan_deployment("qwen4-35b-a3b", "UD-Q4_K_M", 131072, "q8_0", ple_bits=2.10, co_resident_4b=True)
        assert r3["mode"] == "MOE_HYBRID_VRAM_HOT_EXPERTS_ZERO_SSD" and r3["zero_ssd_io_verified"]
        r4 = plan_deployment("qwen4-4b", "FP8", 131072, "q8_0")
        assert any("REJECTED_ON_GFX1101" in w for w in r4["warnings"])
        r5 = plan_deployment("gemma4-12b", "Q4_0", 262144, "q8_0")
        assert r5["mode"] == "100%_VRAM_ALL_RESIDENT" and r5["zero_ssd_io_verified"]
        print("vram_planner_rx7800xt: SELF-TEST PASSED")
        return

    result = plan_deployment(
        args.model, args.quant, args.ctx, args.kv, args.ple_bits, args.co_resident_4b
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
