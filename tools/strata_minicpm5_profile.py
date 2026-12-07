#!/usr/bin/env python3
"""
MiniCPM5-15B-A2.5B + DSpark RX 7800 XT (16 GB VRAM) + 32 GB DDR5-5600
Zero-SSD Budget Planner & Dual-OS Launcher Generator (Linux ROCm 10.2.0 + Windows 11).

Verified primary sweet spot (128K-256K 100% VRAM + DSpark):
  - Target: bartowski/MiniCPM5-15B-A2.5B-GGUF Q5_K_M (10.8355 GiB, 6.20 bpw, imatrix, Q8_0 attn/shared)
  - Draft:  openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF (0.8032 GiB BF16, 5L, block_size=7, 4.12-5.77 tok/step)
  - Combined KV: 33 layers (28 target + 5 DSpark) x 2 KV heads x 128 head_dim
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

B_TO_GIB = 1.0 / float(1024 ** 3)

PLATFORM_CAPS: Dict[str, Tuple[float, float, float]] = {
    "linux-rocm10.2": (15.50, 14.42, 27.50),  # (safe_vram_gib, partial_pin_gib, usable_ram_gib)
    "win11":          (14.50, 13.42, 25.50),  # 14,848 MiB WDDM safe cap
}

TARGET_LAYERS = 28
DSPARK_LAYERS = 5
KV_HEADS = 2
HEAD_DIM = 128
DSPARK_BF16_BYTES = 862_445_472  # 0.8032 GiB exact


@dataclass(frozen=True)
class QuantSpec:
    key: str
    repo: str
    filename: str
    exact_bytes: int
    bpw: float

    @property
    def gib(self) -> float:
        return self.exact_bytes * B_TO_GIB


QUANTS: Dict[str, QuantSpec] = {
    "q5_k_m": QuantSpec("q5_k_m", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q5_K_M.gguf", 11_634_537_760, 6.20),
    "q5_k_s": QuantSpec("q5_k_s", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q5_K_S.gguf", 10_875_630_880, 5.80),
    "q6_k_s": QuantSpec("q6_k_s", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q6_K_S.gguf", 12_721_124_640, 6.78),
    "q6_k":   QuantSpec("q6_k",   "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q6_K.gguf",   13_330_609_440, 7.11),
    "q4_k_m": QuantSpec("q4_k_m", "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",  9_775_936_800, 5.21),
    "q8_0":   QuantSpec("q8_0",   "bartowski/MiniCPM5-15B-A2.5B-GGUF", "MiniCPM5-15B-A2.5B-Q8_0.gguf",   15_971_710_240, 8.52),
}

KV_BYTES_PER_ELEM: Dict[str, Tuple[float, float]] = {
    "f16":  (2.0, 2.0),
    "q8_0": (34.0 / 32.0, 34.0 / 32.0),
    "k8v4": (34.0 / 32.0, 18.0 / 32.0),
    "q4_0": (18.0 / 32.0, 18.0 / 32.0),
}


def compute_kv_gib(ctx_tokens: int, kv_fmt: str, use_dspark: bool) -> Dict[str, float]:
    bk, bv = KV_BYTES_PER_ELEM[kv_fmt]
    per_layer_per_tok = KV_HEADS * HEAD_DIM * (bk + bv)
    target_kv = TARGET_LAYERS * ctx_tokens * per_layer_per_tok * B_TO_GIB
    draft_kv = (DSPARK_LAYERS * ctx_tokens * per_layer_per_tok * B_TO_GIB) if use_dspark else 0.0
    return {
        "target_28l_kv_gib": round(target_kv, 4),
        "dspark_5l_kv_gib": round(draft_kv, 4),
        "total_kv_gib": round(target_kv + draft_kv, 4),
    }


def plan_minicpm5(
    quant: str = "q5_k_m",
    ctx_tokens: int = 131072,
    kv_fmt: Optional[str] = None,
    platform: str = "linux-rocm10.2",
    use_dspark: bool = True,
) -> Dict[str, object]:
    qspec = QUANTS[quant]
    safe_cap, partial_pin, usable_ram = PLATFORM_CAPS[platform]
    if kv_fmt is None:
        if ctx_tokens <= 131072:
            kv_fmt = "q8_0" if platform == "linux-rocm10.2" else "k8v4"
        else:
            kv_fmt = "q4_0"

    kv = compute_kv_gib(ctx_tokens, kv_fmt, use_dspark)
    dspark_gib = (DSPARK_BF16_BYTES * B_TO_GIB) if use_dspark else 0.0
    scratch_gib = 0.70
    total_need = qspec.gib + dspark_gib + kv["total_kv_gib"] + scratch_gib

    if total_need <= safe_cap:
        mode = "100%_VRAM_ALL_RESIDENT"
        vram_used = total_need
        ram_used = 0.0
        dspark_block = 7
    else:
        mode = "MOE_HYBRID_ZERO_SSD"
        vram_used = partial_pin
        ram_used = max(0.0, total_need - partial_pin)
        dspark_block = 5 if (ram_used / qspec.gib) <= 0.25 else 4

    zero_ssd_ok = ram_used <= usable_ram
    ctk, ctv = {
        "f16":  ("f16", "f16"),
        "q8_0": ("q8_0", "q8_0"),
        "k8v4": ("q8_0", "q4_0"),
        "q4_0": ("q4_0", "q4_0"),
    }[kv_fmt]

    env_map: Dict[str, str] = {
        "ROCBLAS_USE_HIPBLASLT": "1",
    }
    if mode == "MOE_HYBRID_ZERO_SSD":
        env_map["GGML_CUDA_DISABLE_GRAPHS"] = "1"

    args = [
        "llama-server",
        f"-m {qspec.filename}",
        f"-c {ctx_tokens}", "-np 1", "-b 2048", "-ub 512", "-fa on", "--jinja",
        f"-ctk {ctk}", f"-ctv {ctv}", "--no-mmap", "-ngl 99",
        "--temp 0.7", "--top-p 0.95", "--min-p 0",
    ]
    if use_dspark:
        args.append(
            f"-md MiniCPM5-15B-A2.5B-DSpark.gguf --spec-type draft-dspark "
            f"--spec-draft-n-max {dspark_block} --n-gpu-layers-draft 99 "
            f"--spec-draft-type-k {ctk} --spec-draft-type-v {ctv}"
        )
    if mode == "MOE_HYBRID_ZERO_SSD":
        args.append("--fit off")

    core = " ".join(args)
    lin_env = "env -u HSA_OVERRIDE_GFX_VERSION -u GPU_MAX_HW_QUEUES " + " ".join(f"{k}={v}" for k, v in env_map.items())
    ps1_env = "; ".join(f'$env:{k}="{v}"' for k, v in env_map.items())

    return {
        "model": "MiniCPM5-15B-A2.5B (28L, 160E top-16 + 1 shared, Gated GQA 32Q/2KV D=128)",
        "repo": qspec.repo,
        "filename": qspec.filename,
        "quant": quant,
        "weights_gib": round(qspec.gib, 4),
        "dspark_gib": round(dspark_gib, 4),
        "platform": platform,
        "safe_vram_cap_gib": safe_cap,
        "ctx_tokens": ctx_tokens,
        "kv_fmt": kv_fmt,
        "use_dspark": use_dspark,
        "dspark_block_size": dspark_block if use_dspark else 0,
        "mode": mode,
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "headroom_gib": round(safe_cap - vram_used, 3),
        "zero_ssd_ok": zero_ssd_ok,
        "kv_breakdown": kv,
        "launch_cmd": f"{lin_env} {core}",
        "launch_ps1": f"{ps1_env}; & {core}",
    }


def self_test() -> None:
    # 1. Primary winner: bartowski Q5_K_M + DSpark @ 128K fits 100% VRAM on Linux (q8_0) & Win11 (k8v4)
    r_lin_128 = plan_minicpm5("q5_k_m", 131072, "q8_0", "linux-rocm10.2", True)
    assert r_lin_128["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_128["dspark_block_size"] == 7, r_lin_128
    r_win_128 = plan_minicpm5("q5_k_m", 131072, "k8v4", "win11", True)
    assert r_win_128["mode"] == "100%_VRAM_ALL_RESIDENT" and r_win_128["dspark_block_size"] == 7, r_win_128

    # 2. Q5_K_M + DSpark @ 256K Linux (q4_0 KV) fits 100% VRAM
    r_lin_256 = plan_minicpm5("q5_k_m", 262144, "q4_0", "linux-rocm10.2", True)
    assert r_lin_256["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_256["vram_used_gib"] <= 15.50, r_lin_256

    # 3. Q4_K_M + DSpark @ 512K Linux (q4_0 KV) fits 100% VRAM
    r_lin_512 = plan_minicpm5("q4_k_m", 524288, "q4_0", "linux-rocm10.2", True)
    assert r_lin_512["mode"] == "100%_VRAM_ALL_RESIDENT" and r_lin_512["vram_used_gib"] <= 15.50, r_lin_512

    # 4. Q8_0 @ 256K falls back cleanly to 0-SSD Hybrid with adaptive block size
    r_q8_hyb = plan_minicpm5("q8_0", 262144, "k8v4", "linux-rocm10.2", True)
    assert r_q8_hyb["mode"] == "MOE_HYBRID_ZERO_SSD" and r_q8_hyb["zero_ssd_ok"] and r_q8_hyb["dspark_block_size"] in (4, 5), r_q8_hyb
    print("strata_minicpm5_profile.py --self-test: PASS")


def main() -> int:
    ap = argparse.ArgumentParser(description="MiniCPM5-15B-A2.5B + DSpark RX 7800 XT 0-SSD Budget Planner")
    ap.add_argument("--quant", choices=list(QUANTS.keys()), default="q5_k_m")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--kv", choices=list(KV_BYTES_PER_ELEM.keys()), default=None)
    ap.add_argument("--platform", choices=list(PLATFORM_CAPS.keys()), default="linux-rocm10.2")
    ap.add_argument("--no-dspark", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return 0
    print(json.dumps(plan_minicpm5(args.quant, args.ctx, args.kv, args.platform, not args.no_dspark), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
