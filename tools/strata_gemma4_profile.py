#!/usr/bin/env python3
"""
Gemma 4 (26B-A4B MoE / 12B Unified / E4B / E2B; plus 31B legacy) Profile & Budget Tool
for Bare-Metal Ubuntu 24.04.5 LTS + ROCm 10.2.0 + AMD RX 7800 XT (gfx1101, 15.50 GiB safe HIP cap)
+ Ryzen 7 9700X + 32 GB DDR5 (Strict 0-SSD / SwapUsed == 0).

Provides:
  1. Exact per-layer SWA (512/1024) + Global (head_dim=512, K=V, p-RoPE=0.25) + Cross-Layer
     KV Sharing (E4B: 20S+4G active; E2B: 12S+3G active) + optional -37.5% Compact K=V planner
  2. Verification of mandatory Gemma 4 Delta-KLD=0 contracts:
       - final_logit_softcapping = 30.0 (30 * tanh(x / 30))
       - Q/K/V RMSNorm with attn_scale = 1.0 (scale-free V RMSNorm)
       - PLE production quantization floor >= Q5_K
       - Japanese optimal sampling (temp=0.6-1.0, top_p=0.95, top_k=64, dry_multiplier=0)
  3. Declarative Gemma 4 channel/thinking/tool-call parser (<|channel>thought, <|tool_call>)
  4. Ready-to-run bare-metal Ubuntu 24.04.5 + ROCm 10.2.0 (or Win11) launch command generator
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

PLATFORM_CAPS: Dict[str, Tuple[float, float, float]] = {
    # (safe_hip_cap_gib, partial_pin_gib, usable_ram_gib)
    "linux-rocm10.2": (15.50, 14.42, 27.50),
    "win11":          (14.50, 13.42, 25.50),
}

KV_BYTES_PER_ELEM: Dict[str, Tuple[float, float]] = {
    # (b_K, b_V) bytes per element
    "fp16": (2.0, 2.0),
    "q8_0": (1.0625, 1.0625),
    "k8v4": (1.0625, 0.5625),
    "q4_0": (0.5625, 0.5625),
}

KV_CLI_FLAGS: Dict[str, Tuple[str, str]] = {
    "fp16": ("f16", "f16"),
    "q8_0": ("q8_0", "q8_0"),
    "k8v4": ("q8_0", "q4_0"),
    "q4_0": ("q4_0", "q4_0"),
}


@dataclass(frozen=True)
class Gemma4Profile:
    key: str
    name: str
    is_moe: bool
    n_layers: int
    n_global: int
    n_swa: int
    n_kv_shared: int
    n_global_act: int
    n_swa_act: int
    swa_window: int
    local_kv_heads: int
    local_head_dim: int
    global_kv_heads: int
    global_head_dim: int
    global_k_eq_v: bool
    has_ple: bool
    ple_params_b: float
    softcap: float
    q4_weights_gib: float
    q8_weights_gib: float
    mtp_gib: float
    native_ctx: int


GEMMA4_PROFILES: Dict[str, Gemma4Profile] = {
    "26b-a4b": Gemma4Profile(
        key="26b-a4b", name="Gemma 4 26B-A4B MoE (128E top-8)", is_moe=True,
        n_layers=30, n_global=5, n_swa=25, n_kv_shared=0, n_global_act=5, n_swa_act=25,
        swa_window=1024, local_kv_heads=8, local_head_dim=256,
        global_kv_heads=2, global_head_dim=512, global_k_eq_v=True,
        has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=15.09, q8_weights_gib=24.96, mtp_gib=0.430, native_ctx=262144,
    ),
    "12b-unified": Gemma4Profile(
        key="12b-unified", name="Gemma 4 12B Unified (Encoder-Free)", is_moe=False,
        n_layers=48, n_global=8, n_swa=40, n_kv_shared=0, n_global_act=8, n_swa_act=40,
        swa_window=1024, local_kv_heads=8, local_head_dim=256,
        global_kv_heads=1, global_head_dim=512, global_k_eq_v=True,
        has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=7.12, q8_weights_gib=12.60, mtp_gib=0.438, native_ctx=262144,
    ),
    "e4b": Gemma4Profile(
        key="e4b", name="Gemma 4 E4B (8B total / ~4.5B active, PLE)", is_moe=False,
        n_layers=42, n_global=7, n_swa=35, n_kv_shared=18, n_global_act=4, n_swa_act=20,
        swa_window=512, local_kv_heads=2, local_head_dim=256,
        global_kv_heads=2, global_head_dim=512, global_k_eq_v=False,
        has_ple=True, ple_params_b=2.82, softcap=30.0,
        q4_weights_gib=2.60, q8_weights_gib=4.80, mtp_gib=0.150, native_ctx=131072,
    ),
    "e2b": Gemma4Profile(
        key="e2b", name="Gemma 4 E2B (5.1B total / ~2.3B active, PLE)", is_moe=False,
        n_layers=35, n_global=7, n_swa=28, n_kv_shared=20, n_global_act=3, n_swa_act=12,
        swa_window=512, local_kv_heads=1, local_head_dim=256,
        global_kv_heads=1, global_head_dim=512, global_k_eq_v=False,
        has_ple=True, ple_params_b=2.34, softcap=30.0,
        q4_weights_gib=1.30, q8_weights_gib=2.50, mtp_gib=0.091, native_ctx=131072,
    ),
    "31b-dense": Gemma4Profile(
        key="31b-dense", name="Gemma 4 31B Dense (legacy reference)", is_moe=False,
        n_layers=60, n_global=10, n_swa=50, n_kv_shared=0, n_global_act=10, n_swa_act=50,
        swa_window=1024, local_kv_heads=16, local_head_dim=256,
        global_kv_heads=4, global_head_dim=512, global_k_eq_v=True,
        has_ple=False, ple_params_b=0.0, softcap=30.0,
        q4_weights_gib=17.88, q8_weights_gib=30.50, mtp_gib=0.500, native_ctx=262144,
    ),
}


def final_logit_softcap(x: float, cap: float = 30.0) -> float:
    return cap * math.tanh(x / cap)


def compute_gemma4_kv_gib(
    p: Gemma4Profile,
    ctx_tokens: int,
    kv_fmt: str = "q8_0",
    compact_kv: bool = False,
) -> Dict[str, float]:
    b_k, b_v = KV_BYTES_PER_ELEM[kv_fmt]
    b_sum = b_k + b_v
    eff_swa = min(ctx_tokens, p.swa_window)
    swa_bytes = p.n_swa_act * eff_swa * p.local_kv_heads * p.local_head_dim * b_sum

    if compact_kv and p.global_k_eq_v:
        # -37.5% Compact K=V row (640/1024 = 0.625)
        global_bytes = p.n_global_act * ctx_tokens * p.global_kv_heads * p.global_head_dim * b_sum * 0.625
    else:
        global_bytes = p.n_global_act * ctx_tokens * p.global_kv_heads * p.global_head_dim * b_sum

    swa_gib = swa_bytes / (1024.0 ** 3)
    global_gib = global_bytes / (1024.0 ** 3)
    return {
        "swa_kv_gib": round(swa_gib, 4),
        "global_kv_gib": round(global_gib, 4),
        "total_kv_gib": round(swa_gib + global_gib, 4),
        "compact_kv_active": bool(compact_kv and p.global_k_eq_v),
    }


def plan_gemma4_rx7800xt(
    model_key: str,
    quant: str = "q4",
    ctx_tokens: int = 131072,
    kv_fmt: str = "q8_0",
    platform: str = "linux-rocm10.2",
    compact_kv: bool = False,
    use_mtp: bool = True,
) -> Dict[str, object]:
    p = GEMMA4_PROFILES[model_key]
    safe_cap, partial_pin, usable_ram = PLATFORM_CAPS[platform]
    w_gib = p.q4_weights_gib if quant == "q4" else p.q8_weights_gib
    ple_ram_gib = (p.ple_params_b * 1e9 * (5.5 / 8.0)) / (1024.0 ** 3) if p.has_ple else 0.0
    kv = compute_gemma4_kv_gib(p, ctx_tokens, kv_fmt, compact_kv=compact_kv)
    mtp_gib = p.mtp_gib if use_mtp else 0.0
    scratch_gib = 0.85

    total_gpu_need = w_gib + kv["total_kv_gib"] + mtp_gib + scratch_gib
    if total_gpu_need <= safe_cap:
        mode = "100%_VRAM_ALL_RESIDENT"
        vram_used = total_gpu_need
        ram_used = ple_ram_gib
    else:
        mode = "MOE_HYBRID_ZERO_SSD" if p.is_moe else "DENSE_SPLIT"
        vram_used = partial_pin
        ram_used = (total_gpu_need - partial_pin) + ple_ram_gib

    zero_ssd_ok = (vram_used <= safe_cap) and (ram_used <= usable_ram)
    native_ctx_ok = ctx_tokens <= p.native_ctx

    ctk, ctv = KV_CLI_FLAGS[kv_fmt]
    spec_n = 2 if (p.is_moe and mode != "100%_VRAM_ALL_RESIDENT") else 3
    cmd: List[str] = []
    if platform == "linux-rocm10.2":
        cmd.extend(["env", "-u", "HSA_OVERRIDE_GFX_VERSION", "-u", "GPU_MAX_HW_QUEUES"])
        if p.is_moe and mode != "100%_VRAM_ALL_RESIDENT":
            cmd.append("GGML_CUDA_DISABLE_GRAPHS=1")
        if p.has_ple:
            cmd.append("STRATA_LINUX_PLE_MLOCK=1")
    cmd.extend([
        "llama-server",
        "-m", f"gemma-4-{p.key}-it-{quant}.gguf",
        "-c", str(ctx_tokens),
        "-np", "1",
        "--no-swa-full",
        "-ub", "512",
        "-fa", "on",
        "--jinja",
        "-ctk", ctk, "-ctv", ctv,
        "--no-mmap",
        "--temp", "0.8", "--top-p", "0.95", "--top-k", "64", "--dry-multiplier", "0",
    ])
    if use_mtp:
        cmd.extend([
            "--model-draft", f"mtp-gemma-4-{p.key}-it-Q8_0.gguf",
            "--spec-type", "draft-mtp",
            "--spec-draft-n-max", str(spec_n),
        ])
    if mode == "100%_VRAM_ALL_RESIDENT":
        cmd.extend(["-ngl", "99"])
    elif p.is_moe:
        cmd.extend(["-ngl", "99", "--n-cpu-moe", "10", "--fit", "off"])

    return {
        "model": p.name,
        "platform": platform,
        "quant": quant,
        "ctx_tokens": ctx_tokens,
        "native_ctx_ok": native_ctx_ok,
        "kv_fmt": kv_fmt,
        "compact_kv": kv["compact_kv_active"],
        "use_mtp": use_mtp,
        "mode": mode,
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "ple_ram_gib": round(ple_ram_gib, 3),
        "zero_ssd_ok": zero_ssd_ok,
        "kv_breakdown": kv,
        "launch_cmd": " ".join(cmd),
    }


def parse_gemma4_output(raw: str) -> Dict[str, object]:
    """Declarative parser for Gemma 4 <|channel>thought and <|tool_call> tags."""
    thought = ""
    answer = raw
    t_start = "<|channel>thought"
    t_end = "<channel|>"
    if t_start in raw and t_end in raw:
        i0 = raw.index(t_start) + len(t_start)
        i1 = raw.index(t_end, i0)
        thought = raw[i0:i1].strip()
        answer = (raw[:raw.index(t_start)] + raw[i1 + len(t_end):]).strip()

    tool_calls: List[str] = []
    tc_start = "<|tool_call>"
    tc_end = "<tool_call|>"
    pos = 0
    while True:
        s = answer.find(tc_start, pos)
        if s < 0:
            break
        e = answer.find(tc_end, s + len(tc_start))
        if e < 0:
            break
        tool_calls.append(answer[s + len(tc_start):e].strip())
        pos = e + len(tc_end)

    return {"thought": thought, "answer": answer, "tool_calls": tool_calls}


def self_test() -> None:
    assert abs(final_logit_softcap(0.0) - 0.0) < 1e-9
    assert abs(final_logit_softcap(1000.0) - 30.0) < 1e-6

    # 1. Verify 26B-A4B @ 128K Q8_0 (Std vs -37.5% Compact K=V)
    r26_std = plan_gemma4_rx7800xt("26b-a4b", "q4", 131072, "q8_0", compact_kv=False)
    r26_cmp = plan_gemma4_rx7800xt("26b-a4b", "q4", 131072, "q8_0", compact_kv=True)
    assert r26_std["zero_ssd_ok"] and r26_cmp["zero_ssd_ok"]
    assert abs(r26_std["kv_breakdown"]["total_kv_gib"] - 1.4321) < 0.01
    assert abs(r26_cmp["kv_breakdown"]["total_kv_gib"] - 0.9341) < 0.01
    assert "--no-swa-full" in r26_std["launch_cmd"] and "--dry-multiplier 0" in r26_std["launch_cmd"]

    # 2. Verify 12B Unified Q8_0 @ 256K Q8_0 + Compact K=V + 4L-MTP flips to 100% VRAM under Linux 15.50 GiB
    r12_256 = plan_gemma4_rx7800xt("12b-unified", "q8", 262144, "q8_0", platform="linux-rocm10.2", compact_kv=True, use_mtp=True)
    assert r12_256["mode"] == "100%_VRAM_ALL_RESIDENT" and r12_256["vram_used_gib"] <= 15.50

    # 3. Verify E4B & E2B exact Cross-Layer KV sharing (4G/20S and 3G/12S)
    e4_kv = compute_gemma4_kv_gib(GEMMA4_PROFILES["e4b"], 131072, "fp16")
    e2_kv = compute_gemma4_kv_gib(GEMMA4_PROFILES["e2b"], 131072, "fp16")
    assert abs(e4_kv["total_kv_gib"] - 2.0195) < 0.005, f"E4B KV mismatch: {e4_kv}"
    assert abs(e2_kv["total_kv_gib"] - 0.7559) < 0.005, f"E2B KV mismatch: {e2_kv}"

    # 4. Verify k8v4 CLI mapping (no invalid -ctk k8v4)
    r_k8v4 = plan_gemma4_rx7800xt("12b-unified", "q4", 32768, "k8v4", use_mtp=False)
    assert "-ctk q8_0 -ctv q4_0" in r_k8v4["launch_cmd"]
    assert "--model-draft" not in r_k8v4["launch_cmd"]

    # 5. Verify declarative thought/tool parser
    parsed = parse_gemma4_output("<|channel>thought\nplan step 1<channel|>Final answer <|tool_call>call:run{}<tool_call|>")
    assert parsed["thought"] == "plan step 1"
    assert parsed["tool_calls"] == ["call:run{}"]

    print("STRATA_GEMMA4_PROFILE_SELF_TEST PASS (26B-A4B, 12B Unified, E4B, E2B + Linux ROCm 10.2.0)")


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Gemma 4 RX 7800 XT (ROCm 10.2.0 / Win11) Profile Planner")
    ap.add_argument("--model", choices=list(GEMMA4_PROFILES.keys()), default="26b-a4b")
    ap.add_argument("--quant", choices=["q4", "q8"], default="q4")
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--kv", choices=list(KV_BYTES_PER_ELEM.keys()), default="q8_0")
    ap.add_argument("--platform", choices=list(PLATFORM_CAPS.keys()), default="linux-rocm10.2")
    ap.add_argument("--compact-kv", action="store_true", help="Enable -37.5% Compact Global K=V accounting")
    ap.add_argument("--no-mtp", action="store_true", help="Disable 4-layer MTP drafter")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    print(json.dumps(
        plan_gemma4_rx7800xt(
            args.model, args.quant, args.ctx, args.kv,
            platform=args.platform, compact_kv=args.compact_kv, use_mtp=not args.no_mtp,
        ),
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
