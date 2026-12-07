#!/usr/bin/env python3
"""
Gemma 4 + Gemma-Next (Gemma 5 Preview) RX 7800 XT (16 GB VRAM) + 32 GB DDR5-5600
Zero-SSD Budget Planner & Launcher Command Generator (Linux ROCm 10.2.0 + Windows 11).

Defaults target the highest-quality native-max-context roster:
  - 26B-A4B MoE (256K): unsloth Q8_0 (26.9 GB) / UD-Q6_K_XL (23.3 GB) + MTP Q8_0 (Hybrid 0-SSD)
  - 12B Unified (256K): dahara1 Q8_0 (12.7 GB) / UD-Q6_K_XL (10.7 GB) + MTP (~500 MB) + Compact K=V (100% VRAM)
  - E4B (128K):         unsloth UD-Q8_K_XL (8.71 GB) + MTP Q8_0 (98.7 MB) (100% VRAM, FP16 KV)
  - E2B (128K):         unsloth BF16 (9.31 GB) / UD-Q8_K_XL (5.28 GB) + MTP BF16 (170 MB) (100% VRAM, FP16 KV)
  - gemma5-preview:     Generic Hybrid Linear(GDN)+SWA+Global (O(1) linear state + Compact K=V)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

GB_TO_GIB = 1_000_000_000.0 / float(1024 ** 3)

PLATFORM_CAPS: Dict[str, Tuple[float, float, float]] = {
    "linux-rocm10.2": (15.50, 14.42, 27.50),
    "win11":          (14.50, 13.42, 25.50),
}


@dataclass(frozen=True)
class QuantSpec:
    key: str
    label: str
    file_gb: float
    includes_ple: bool
    filename_tag: str

    @property
    def weights_gib(self) -> float:
        return self.file_gb * GB_TO_GIB


@dataclass(frozen=True)
class LinearStateSpec:
    n_linear_act: int = 0
    linear_heads: int = 0
    linear_key_dim: int = 0
    linear_val_dim: int = 0
    conv_kernel: int = 4
    conv_channels: int = 0
    state_bytes_per_elem: int = 4


@dataclass(frozen=True)
class Gemma4Profile:
    name: str
    n_layers: int
    n_swa: int
    n_global: int
    n_swa_act: int
    n_global_act: int
    swa_window: int
    local_kv_heads: int
    local_head_dim: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool
    native_ctx: int
    default_quant: str
    quants: Dict[str, QuantSpec]
    ple_q5k_gib: float
    mtp_q8_gib: float
    is_moe: bool
    linear: LinearStateSpec = LinearStateSpec()

    @property
    def q4_weights_gib(self) -> float:
        return self.quants["q4"].weights_gib

    @property
    def q8_weights_gib(self) -> float:
        return self.quants["q8"].weights_gib


GEMMA4_PROFILES: Dict[str, Gemma4Profile] = {
    "26b-a4b": Gemma4Profile(
        name="Gemma 4 26B-A4B MoE (128E top-8)",
        n_layers=30, n_swa=25, n_global=5, n_swa_act=25, n_global_act=5,
        swa_window=1024, local_kv_heads=8, local_head_dim=256,
        global_kv_heads=2, global_head_dim=512, global_k_eq_v=True,
        native_ctx=262144, default_quant="q8_0",
        quants={
            "q8_0":       QuantSpec("q8_0",       "Unsloth Q8_0 (26.9 GB)",       26.90, False, "Q8_0"),
            "ud-q6-k-xl": QuantSpec("ud-q6-k-xl", "Unsloth UD-Q6_K_XL (23.3 GB)", 23.30, False, "UD-Q6_K_XL"),
            "q8":         QuantSpec("q8",         "Unsloth Q8_0 (26.9 GB)",       26.90, False, "Q8_0"),
            "q4":         QuantSpec("q4",         "Unsloth UD-Q4_K_XL (16.9 GB)", 16.90, False, "UD-Q4_K_XL"),
        },
        ple_q5k_gib=0.0, mtp_q8_gib=0.43, is_moe=True,
    ),
    "12b-unified": Gemma4Profile(
        name="Gemma 4 12B Unified (Encoder-Free)",
        n_layers=48, n_swa=40, n_global=8, n_swa_act=40, n_global_act=8,
        swa_window=1024, local_kv_heads=8, local_head_dim=256,
        global_kv_heads=1, global_head_dim=512, global_k_eq_v=True,
        native_ctx=262144, default_quant="q8_0",
        quants={
            "q8_0":       QuantSpec("q8_0",       "dahara1 Q8_0 (12.7 GB)",       12.70, False, "Q8_0"),
            "ud-q6-k-xl": QuantSpec("ud-q6-k-xl", "dahara1 UD-Q6_K_XL (10.7 GB)", 10.70, False, "UD-Q6_K_XL"),
            "q8":         QuantSpec("q8",         "dahara1 Q8_0 (12.7 GB)",       12.70, False, "Q8_0"),
            "q4":         QuantSpec("q4",         "dahara1 UD-Q4_K_XL (7.37 GB)",  7.37, False, "UD-Q4_K_XL"),
        },
        ple_q5k_gib=0.0, mtp_q8_gib=0.44, is_moe=False,
    ),
    "e4b": Gemma4Profile(
        name="Gemma 4 E4B (8B total / ~4.5B active, PLE)",
        n_layers=42, n_swa=35, n_global=7, n_swa_act=20, n_global_act=4,
        swa_window=512, local_kv_heads=2, local_head_dim=256,
        global_kv_heads=2, global_head_dim=512, global_k_eq_v=False,
        native_ctx=131072, default_quant="ud-q8-k-xl",
        quants={
            "ud-q8-k-xl": QuantSpec("ud-q8-k-xl", "Unsloth UD-Q8_K_XL (8.71 GB)", 8.71, True, "UD-Q8_K_XL"),
            "q8_0":       QuantSpec("q8_0",       "Unsloth Q8_0 (8.19 GB)",       8.19, True, "Q8_0"),
            "q8":         QuantSpec("q8",         "Unsloth Q8_0 (8.19 GB)",       8.19, True, "Q8_0"),
            "q4":         QuantSpec("q4",         "Unsloth UD-Q4_K_XL (5.10 GB)", 5.10, True, "UD-Q4_K_XL"),
        },
        ple_q5k_gib=1.81, mtp_q8_gib=0.10, is_moe=False,
    ),
    "e2b": Gemma4Profile(
        name="Gemma 4 E2B (5.1B total / ~2.3B active, PLE)",
        n_layers=35, n_swa=28, n_global=7, n_swa_act=12, n_global_act=3,
        swa_window=512, local_kv_heads=1, local_head_dim=256,
        global_kv_heads=1, global_head_dim=512, global_k_eq_v=False,
        native_ctx=131072, default_quant="bf16",
        quants={
            "bf16":       QuantSpec("bf16",       "Unsloth BF16 (9.31 GB)",       9.31, True, "BF16"),
            "ud-q8-k-xl": QuantSpec("ud-q8-k-xl", "Unsloth UD-Q8_K_XL (5.28 GB)", 5.28, True, "UD-Q8_K_XL"),
            "q8_0":       QuantSpec("q8_0",       "Unsloth Q8_0 (5.05 GB)",       5.05, True, "Q8_0"),
            "q8":         QuantSpec("q8",         "Unsloth Q8_0 (5.05 GB)",       5.05, True, "Q8_0"),
            "q4":         QuantSpec("q4",         "Unsloth UD-Q4_K_XL (3.10 GB)", 3.10, True, "UD-Q4_K_XL"),
        },
        ple_q5k_gib=1.50, mtp_q8_gib=0.17, is_moe=False,
    ),
    "gemma5-preview": Gemma4Profile(
        name="Gemma-Next Preview (Hybrid Linear-GDN + SWA + Global, 256K)",
        n_layers=48, n_swa=8, n_global=8, n_swa_act=8, n_global_act=8,
        swa_window=1024, local_kv_heads=4, local_head_dim=256,
        global_kv_heads=2, global_head_dim=512, global_k_eq_v=True,
        native_ctx=262144, default_quant="ud-q6-k-xl",
        quants={
            "q8_0":       QuantSpec("q8_0",       "Gemma-Next Q8_0 (12.7 GB)",       12.70, False, "Q8_0"),
            "ud-q6-k-xl": QuantSpec("ud-q6-k-xl", "Gemma-Next UD-Q6_K_XL (10.7 GB)", 10.70, False, "UD-Q6_K_XL"),
            "q8":         QuantSpec("q8",         "Gemma-Next Q8_0 (12.7 GB)",       12.70, False, "Q8_0"),
            "q4":         QuantSpec("q4",         "Gemma-Next UD-Q4_K_XL (7.5 GB)",   7.50, False, "UD-Q4_K_XL"),
        },
        ple_q5k_gib=0.0, mtp_q8_gib=0.44, is_moe=False,
        linear=LinearStateSpec(
            n_linear_act=32, linear_heads=16, linear_key_dim=128, linear_val_dim=128,
            conv_kernel=4, conv_channels=2048, state_bytes_per_elem=4,
        ),
    ),
    "31b-dense": Gemma4Profile(
        name="Gemma 4 31B Dense (Out of Scope / Reference Only)",
        n_layers=60, n_swa=50, n_global=10, n_swa_act=50, n_global_act=10,
        swa_window=1024, local_kv_heads=16, local_head_dim=256,
        global_kv_heads=4, global_head_dim=512, global_k_eq_v=True,
        native_ctx=262144, default_quant="q4",
        quants={
            "q4": QuantSpec("q4", "UD-Q4_K_XL (18.6 GB)", 18.60, False, "UD-Q4_K_XL"),
            "q8": QuantSpec("q8", "Q8_0 (33.0 GB)",       33.00, False, "Q8_0"),
        },
        ple_q5k_gib=0.0, mtp_q8_gib=0.50, is_moe=False,
    ),
}

KV_BYTES_PER_ELEM: Dict[str, Tuple[float, float]] = {
    "fp16": (2.0, 2.0),
    "q8_0": (1.0625, 1.0625),
    "k8v4": (1.0625, 0.5625),
    "q4_0": (0.5625, 0.5625),
}


def compute_kv_gib(p: Gemma4Profile, ctx_tokens: int, kv_fmt: str, compact_kv: bool = False) -> Dict[str, float]:
    bk, bv = KV_BYTES_PER_ELEM[kv_fmt]
    swa_eff = min(ctx_tokens, p.swa_window)
    swa_bytes = p.n_swa_act * swa_eff * p.local_kv_heads * p.local_head_dim * (bk + bv)
    global_factor = 0.625 if (compact_kv and p.global_k_eq_v) else 1.0
    global_bytes = p.n_global_act * ctx_tokens * p.global_kv_heads * p.global_head_dim * (bk + bv) * global_factor
    lin = p.linear
    linear_elems = lin.n_linear_act * (
        lin.linear_heads * lin.linear_key_dim * lin.linear_val_dim
        + max(0, lin.conv_kernel - 1) * lin.conv_channels
    )
    linear_bytes = linear_elems * lin.state_bytes_per_elem
    return {
        "swa_kv_gib": round(swa_bytes / (1024 ** 3), 4),
        "global_kv_gib": round(global_bytes / (1024 ** 3), 4),
        "linear_state_gib": round(linear_bytes / (1024 ** 3), 4),
        "total_kv_gib": round((swa_bytes + global_bytes + linear_bytes) / (1024 ** 3), 4),
        "compact_kv_active": bool(compact_kv and p.global_k_eq_v),
    }


def plan_rx7800xt(
    model_key: str,
    quant: str = "auto",
    ctx_tokens: Optional[int] = None,
    kv_fmt: Optional[str] = None,
    platform: str = "linux-rocm10.2",
    compact_kv: Optional[bool] = None,
    use_mtp: bool = True,
) -> Dict[str, object]:
    p = GEMMA4_PROFILES[model_key]
    safe_cap, partial_pin, usable_ram = PLATFORM_CAPS[platform]
    eff_ctx = p.native_ctx if (ctx_tokens is None or ctx_tokens <= 0) else ctx_tokens
    q_key = p.default_quant if quant == "auto" else quant
    if q_key not in p.quants:
        raise ValueError(f"Unsupported quant '{q_key}' for model '{model_key}' (available: {sorted(p.quants)})")
    qspec = p.quants[q_key]

    eff_compact = (p.global_k_eq_v and eff_ctx >= 262144) if compact_kv is None else compact_kv
    if kv_fmt is None:
        eff_kv = "q8_0" if (p.is_moe or (p.global_k_eq_v and eff_ctx >= 262144 and qspec.weights_gib >= 11.0)) else "fp16"
    else:
        eff_kv = kv_fmt

    kv = compute_kv_gib(p, eff_ctx, eff_kv, compact_kv=eff_compact)
    w_gib = qspec.weights_gib
    mtp_gib = p.mtp_q8_gib if use_mtp else 0.0
    scratch_gib = 0.85
    total_gpu_need = w_gib + kv["total_kv_gib"] + mtp_gib + scratch_gib
    ple_ram_gib = 0.0 if (qspec.includes_ple and total_gpu_need <= safe_cap) else (0.0 if qspec.includes_ple else p.ple_q5k_gib)

    advisory: Optional[str] = None
    moe_cache_mib = 0
    n_cpu_moe = 0

    if total_gpu_need <= safe_cap:
        mode = "100%_VRAM_ALL_RESIDENT"
        vram_used = total_gpu_need
        ram_used = ple_ram_gib
        zero_ssd_ok = ram_used <= usable_ram
    elif p.is_moe:
        mode = "MOE_HYBRID_ZERO_SSD"
        vram_used = partial_pin
        ram_used = max(0.0, total_gpu_need - partial_pin)
        zero_ssd_ok = ram_used <= usable_ram
        non_weight = kv["total_kv_gib"] + mtp_gib + scratch_gib
        avail_for_weights = max(1.0, partial_pin - non_weight)
        moe_cache_mib = max(1024, int(avail_for_weights * 1024))
        n_cpu_moe = min(p.n_layers, max(1, math.ceil((w_gib - avail_for_weights) / (0.92 * w_gib / p.n_layers))))
    else:
        mode = "DENSE_SPLIT"
        vram_used = partial_pin
        ram_used = max(0.0, total_gpu_need - partial_pin) + ple_ram_gib
        zero_ssd_ok = ram_used <= usable_ram
        if model_key == "12b-unified" and platform == "win11" and use_mtp:
            advisory = "Win11 14.50 GiB cap: use --no-mtp (14.17 GiB 100% VRAM) or --quant ud-q6-k-xl (12.75 GiB 100% VRAM + MTP)."

    ctk = {"fp16": "f16", "q8_0": "q8_0", "k8v4": "q8_0", "q4_0": "q4_0"}[eff_kv]
    ctv = {"fp16": "f16", "q8_0": "q8_0", "k8v4": "q4_0", "q4_0": "q4_0"}[eff_kv]

    env_map: Dict[str, str] = {"ROCBLAS_USE_HIPBLASLT": "1"}
    if eff_compact and p.global_k_eq_v:
        env_map["STRATA_GEMMA4_KV_RING"] = "1"
    if mode == "MOE_HYBRID_ZERO_SSD":
        env_map["GGML_CUDA_DISABLE_GRAPHS"] = "1"
    if ple_ram_gib > 0.0 and platform == "linux-rocm10.2":
        env_map["STRATA_LINUX_PLE_MLOCK"] = "1"

    args_list = [
        "llama-server",
        f"-m gemma-4-{model_key}-it-{qspec.filename_tag}.gguf",
        f"-c {eff_ctx}", "-np 1", "--no-swa-full", "-ub 512", "-fa on", "--jinja",
        f"-ctk {ctk}", f"-ctv {ctv}", "--no-mmap",
        "--temp 0.8", "--top-p 0.95", "--top-k 64", "--dry-multiplier 0",
    ]
    if use_mtp:
        spec_n = 2 if mode == "MOE_HYBRID_ZERO_SSD" else 3
        args_list.append(f"--model-draft mtp-gemma-4-{model_key}-it-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max {spec_n}")
    if mode == "100%_VRAM_ALL_RESIDENT":
        args_list.append("-ngl 99")
    elif mode == "MOE_HYBRID_ZERO_SSD":
        args_list.append(f"-ngl 99 --n-cpu-moe {n_cpu_moe} --fit off")

    linux_env_prefix = "env -u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES " + " ".join(f"{k}={v}" for k, v in env_map.items())
    ps1_env_prefix = "; ".join(f'$env:{k}="{v}"' for k, v in env_map.items())
    core_cmd = " ".join(args_list)

    return {
        "model": p.name,
        "platform": platform,
        "safe_hip_cap_gib": safe_cap,
        "quant": q_key,
        "quant_label": qspec.label,
        "ctx_tokens": eff_ctx,
        "native_ctx_ok": eff_ctx <= p.native_ctx,
        "kv_fmt": eff_kv,
        "compact_kv": bool(eff_compact and p.global_k_eq_v),
        "use_mtp": use_mtp,
        "mode": mode,
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "ple_ram_gib": round(ple_ram_gib, 3),
        "moe_cache_mib": moe_cache_mib,
        "n_cpu_moe": n_cpu_moe,
        "zero_ssd_ok": zero_ssd_ok,
        "advisory": advisory,
        "kv_breakdown": kv,
        "launch_env": env_map,
        "launch_cmd": f"{linux_env_prefix} {core_cmd}",
        "launch_ps1": f"{ps1_env_prefix}; & {core_cmd}",
    }


def self_test() -> None:
    for plat in ("linux-rocm10.2", "win11"):
        r = plan_rx7800xt("e4b", "ud-q8-k-xl", 131072, "fp16", platform=plat)
        assert r["mode"] == "100%_VRAM_ALL_RESIDENT" and r["zero_ssd_ok"], r
        assert abs(r["kv_breakdown"]["global_kv_gib"] - 2.0) < 0.01, r

    for plat in ("linux-rocm10.2", "win11"):
        r = plan_rx7800xt("e2b", "bf16", 131072, "fp16", platform=plat)
        assert r["mode"] == "100%_VRAM_ALL_RESIDENT" and r["zero_ssd_ok"], r
        assert abs(r["kv_breakdown"]["global_kv_gib"] - 0.75) < 0.01, r

    r_12b_lin = plan_rx7800xt("12b-unified", "q8_0", 262144, "q8_0", platform="linux-rocm10.2", compact_kv=True)
    assert r_12b_lin["mode"] == "100%_VRAM_ALL_RESIDENT" and r_12b_lin["vram_used_gib"] <= 15.50, r_12b_lin
    r_12b_q6_win = plan_rx7800xt("12b-unified", "ud-q6-k-xl", 262144, "fp16", platform="win11", compact_kv=True)
    assert r_12b_q6_win["mode"] == "100%_VRAM_ALL_RESIDENT" and r_12b_q6_win["vram_used_gib"] <= 14.50, r_12b_q6_win

    for q in ("q8_0", "ud-q6-k-xl"):
        for plat in ("linux-rocm10.2", "win11"):
            r = plan_rx7800xt("26b-a4b", q, 262144, "q8_0", platform=plat, compact_kv=True)
            assert r["mode"] == "MOE_HYBRID_ZERO_SSD" and r["zero_ssd_ok"], r
            assert r["n_cpu_moe"] >= 15 and "GGML_CUDA_DISABLE_GRAPHS=1" in r["launch_cmd"], r

    r_g5_32k = plan_rx7800xt("gemma5-preview", "ud-q6-k-xl", 32768, "q8_0", platform="linux-rocm10.2", compact_kv=True)
    r_g5_256k = plan_rx7800xt("gemma5-preview", "ud-q6-k-xl", 262144, "q8_0", platform="linux-rocm10.2", compact_kv=True)
    assert r_g5_32k["kv_breakdown"]["linear_state_gib"] > 0.0
    assert r_g5_32k["kv_breakdown"]["linear_state_gib"] == r_g5_256k["kv_breakdown"]["linear_state_gib"]
    assert r_g5_256k["zero_ssd_ok"], r_g5_256k

    print("strata_gemma4_profile.py --self-test: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="Gemma 4 + Gemma-Next RX 7800 XT 0-SSD Budget Planner")
    ap.add_argument("--model", choices=list(GEMMA4_PROFILES.keys()), default="26b-a4b")
    ap.add_argument("--quant", choices=["auto", "q8_0", "ud-q6-k-xl", "ud-q8-k-xl", "bf16", "q4", "q8"], default="auto")
    ap.add_argument("--ctx", type=int, default=0, help="Context tokens (0 = native max context)")
    ap.add_argument("--kv", choices=["fp16", "q8_0", "k8v4", "q4_0"], default=None)
    ap.add_argument("--platform", choices=list(PLATFORM_CAPS.keys()), default="linux-rocm10.2")
    ap.add_argument("--compact-kv", action="store_true", default=None, help="Enable -37.5% Compact Global K=V")
    ap.add_argument("--no-compact-kv", action="store_true", help="Disable Compact Global K=V")
    ap.add_argument("--no-mtp", action="store_true", help="Disable 4-layer G-MTP drafter")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    compact = False if args.no_compact_kv else args.compact_kv
    res = plan_rx7800xt(
        args.model,
        args.quant,
        args.ctx if args.ctx > 0 else None,
        args.kv,
        args.platform,
        compact_kv=compact,
        use_mtp=not args.no_mtp,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
