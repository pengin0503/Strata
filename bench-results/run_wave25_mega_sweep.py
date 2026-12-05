#!/usr/bin/env python3
"""Wave 25 RX 7800 XT (gfx1101) A/B Mega Sweep & Automated Quality Gate Runner."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STRATA = REPO_ROOT / "build-gfx1101-verify" / "strata.exe"
DEFAULT_OUT = REPO_ROOT / "bench-results" / "wave25_mega_sweep"

ARMS: dict[str, dict[str, Any]] = {
    "base_mtp": {"env": {}, "extra_args": [], "exact_only": False, "min_accept": 0.35},
    "dflash2_s6": {
        "env": {},
        "extra_args": [
            "--draft", "dflash2",
            "--draft-model", r"K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack",
            "--mtp-draft-vocab", r"K:\Qwen4-35B-A3B\draft_vocab_qwen4_full.bin",
            "--draft-tap", "block-input",
            "--spec", "6",
        ],
        "exact_only": False,
        "min_accept": 0.40,
    },
    "decode_bundle": {"env": {"STRATA_GFX1101_DECODE_BUNDLE": "1"}, "extra_args": [], "exact_only": True},
    "mmvf_wave": {"env": {"STRATA_MMVF_WAVE": "1"}, "extra_args": [], "exact_only": True},
    "q8_wave": {"env": {"STRATA_Q8_WAVE": "1"}, "extra_args": [], "exact_only": True},
    "attn_rdna3_dpp": {"env": {"STRATA_ATTN_RDNA3_DPP": "1"}, "extra_args": [], "exact_only": True},
    "kv_q8_wide": {"env": {"STRATA_KV_Q8_RDNA3_WIDE": "1"}, "extra_args": [], "exact_only": True},
    "dp4a_r2": {"env": {"STRATA_DP4A_R2": "1"}, "extra_args": [], "exact_only": True},
    "dp4a_dsy": {"env": {"STRATA_DP4A_K_USE_DSY": "1"}, "extra_args": [], "exact_only": False},
    "ple_hot_256m": {"env": {"STRATA_PLE_HOT_CACHE_MB": "256", "STRATA_PLE_HOT_SCAN_GUARD": "1"}, "extra_args": [], "exact_only": True},
    "wave25_exact_combo": {
        "env": {
            "STRATA_GFX1101_DECODE_BUNDLE": "1",
            "STRATA_MMVF_WAVE": "1",
            "STRATA_Q8_WAVE": "1",
            "STRATA_ATTN_RDNA3_DPP": "1",
            "STRATA_KV_Q8_RDNA3_WIDE": "1",
            "STRATA_DP4A_R2": "1",
            "STRATA_PLE_HOT_CACHE_MB": "256",
            "STRATA_PLE_HOT_SCAN_GUARD": "1",
        },
        "extra_args": [],
        "exact_only": True,
    },
}


def parse_metrics(log: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m_pf = re.search(r"prefill[:\s]+([\d.]+)\s*tok/s", log, re.IGNORECASE)
    m_dc = re.search(r"decode[:\s]+([\d.]+)\s*tok/s", log, re.IGNORECASE)
    m_sp = re.search(r"drafts accepted\s+(\d+)\s+of\s+(\d+)\s*\(([\d.]+)\)", log, re.IGNORECASE)
    if m_pf:
        out["prefill_tps"] = float(m_pf.group(1))
    if m_dc:
        out["decode_tps"] = float(m_dc.group(1))
    if m_sp:
        out["drafts_accepted"] = int(m_sp.group(1))
        out["drafts_offered"] = int(m_sp.group(2))
        out["accept_rate"] = float(m_sp.group(3))
    return out


def evaluate_gate(arm_cfg: dict[str, Any], metrics: dict[str, Any]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if metrics.get("rc", 1) != 0:
        reasons.append(f"non-zero rc={metrics.get('rc')}")
    if metrics.get("top1") is False:
        reasons.append("top1 mismatch")
    kld = metrics.get("kld")
    if arm_cfg.get("exact_only"):
        if kld is not None and kld > 0.0:
            reasons.append(f"exact violation: kld={kld}")
    else:
        if kld is not None and kld > 0.006:
            reasons.append(f"hard KLD cap exceeded: {kld} > 0.006")
        elif kld is not None and kld > 0.004:
            reasons.append(f"soft KLD threshold exceeded: {kld} > 0.004")
    min_acc = arm_cfg.get("min_accept")
    if min_acc is not None and metrics.get("accept_rate") is not None:
        if metrics["accept_rate"] < min_acc:
            reasons.append(f"low accept_rate={metrics['accept_rate']:.3f} < {min_acc:.2f}")
    return (len(reasons) == 0), reasons


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave 25 RX 7800 XT A/B Mega Sweep")
    ap.add_argument("--strata", type=Path, default=DEFAULT_STRATA)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--arms", default="base_mtp,dflash2_s6,decode_bundle,mmvf_wave,q8_wave,attn_rdna3_dpp,kv_q8_wide,dp4a_r2,dp4a_dsy,ple_hot_256m,wave25_exact_combo")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    selected = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in selected:
        if a not in ARMS:
            print(f"Unknown arm: {a}", file=sys.stderr)
            return 2

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        print(json.dumps({"selected_arms": selected, "strata": str(args.strata), "gpu_max_hw_queues": "UNSET"}, indent=2))
        return 0

    if not args.strata.exists():
        print(f"strata binary not found: {args.strata}", file=sys.stderr)
        return 1

    summary: dict[str, Any] = {"arms": {}}
    all_ok = True
    for arm in selected:
        cfg = ARMS[arm]
        env = os.environ.copy()
        env.pop("GPU_MAX_HW_QUEUES", None)
        env["HIP_VISIBLE_DEVICES"] = "0"
        env.update(cfg["env"])

        cmd = [
            str(args.strata),
            "--pack", r"K:\Qwen4-35B-A3B\pack-trunk40",
            "--native", r"K:\Qwen4-35B-A3B\qwen4-35b-a3b-trunk40.gguf",
            "--native-dense-gguf", r"K:\Qwen4-35B-A3B\qwen4-35b-a3b-trunk40.gguf",
            "--ple-gguf", r"K:\Qwen4-35B-A3B\Qwen4-35B-A3B-PLE-Q4.gguf",
            "--expert-profile", r"K:\Qwen4-35B-A3B\expert-profile.bin",
            "--expert-cache", "auto",
            "--kv", "int8",
            "--max-context", "32768",
            "--prefill", "8192",
            "--vram-reserve-mib", "512",
            "--max-new", "256",
            "--greedy",
            "--mtp", r"K:\Qwen4-35B-A3B\mtp-rt-q4",
            "--spec", "3",
        ] + cfg["extra_args"]

        t0 = time.perf_counter()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=240)
        wall = round(time.perf_counter() - t0, 2)
        log = proc.stdout + "\n" + proc.stderr
        (args.out_dir / f"{arm}.log").write_text(log, encoding="utf-8")
        metrics = parse_metrics(log)
        metrics["rc"] = proc.returncode
        metrics["wall_s"] = wall
        ok, reasons = evaluate_gate(cfg, metrics)
        metrics["gate_pass"] = ok
        metrics["gate_reasons"] = reasons
        summary["arms"][arm] = metrics
        if not ok:
            all_ok = False
        print(f"[{arm:18s}] rc={proc.returncode} pf={metrics.get('prefill_tps')} dec={metrics.get('decode_tps')} acc={metrics.get('accept_rate')} gate={'PASS' if ok else 'FAIL'} {reasons}")

    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
