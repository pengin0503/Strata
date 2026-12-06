#!/usr/bin/env python3
"""
agy_kld_gate_ledger.py — Wave N Package N1: AGY (Neon) JSON-First Fixed-Baseline KLD Gate & Ledger.

Target repo path: tools/agy_kld_gate_ledger.py
Python 3.11+ stdlib-only.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import io
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

GOLD_MAX_DELTA_KLD: float = 0.001
SILVER_MAX_DELTA_KLD: float = 0.005
VRAM_SAFE_CAP_MIB: float = 14848.0
FORBIDDEN_ENV_VAR: str = "GPU_MAX_HW_QUEUES"

TIER_GOLD: str = "GOLD_AUTO_ACCEPT"
TIER_SILVER: str = "SILVER_ACCEPTABLE"
TIER_REJECT: str = "REJECT"
VERDICT_REJECT_HW_SAFETY: str = "REJECT_HW_SAFETY"

PR12_PR18_SWITCH_CATALOG: Tuple[Dict[str, str], ...] = (
    {"pr": "PR #12", "switch": "STRATA_GFX1101_V7", "category": "Baseline/RDNA3"},
    {"pr": "PR #12", "switch": "STRATA_RESIDENT_PIN", "category": "VRAM Residency"},
    {"pr": "PR #12", "switch": "STRATA_PARTIAL_PIN", "category": "VRAM Residency"},
    {"pr": "PR #13", "switch": "STRATA_HIP_SAFE_CAP_MIB", "category": "VRAM Safety Cap"},
    {"pr": "PR #14", "switch": "STRATA_RDNA_MMVQ_NT", "category": "RDNA3 Memory"},
    {"pr": "PR #15", "switch": "STRATA_GFX1101_MOE_VEC4", "category": "RDNA3 MoE"},
    {"pr": "PR #16", "switch": "STRATA_LAYER_KNAPSACK_CACHE", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZEN5_LARGE_PAGES", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_GFX11_PERSISTENT_LAYER", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZERO_SYNC_DECODE", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_MTP_EXPERT_PREFETCH", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_ZERO_COPY_MOE_MAILBOX", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #16", "switch": "STRATA_GFX11_GDDR6_MAXBW", "category": "Zero-KLD Attack Pack"},
    {"pr": "PR #17", "switch": "STRATA_RLHF_AB_ALL_TURNS", "category": "Desktop RLHF A/B"},
    {"pr": "PR #18", "switch": "STRATA_COLD_DYNAMIC_TOPK", "category": "KLD-Gated Speed Pack"},
    {"pr": "PR #18", "switch": "STRATA_MIXED_COLD_QUANT", "category": "KLD-Gated Speed Pack"},
    {"pr": "PR #18 (Wave L1)", "switch": "STRATA_ELASTIC_VRAM_REBALANCE", "category": "Elastic VRAM Rebalance"},
    {"pr": "PR #18 (Wave L2)", "switch": "STRATA_QWEN4_27B_DENSE_PLANNER", "category": "Qwen4-27B Dense Planner"},
    {"pr": "PR #18 (Wave M1)", "switch": "STRATA_RDNA3_MALL_PIN", "category": "RDNA3 64MB MALL Pin"},
    {"pr": "PR #18 (Wave M2)", "switch": "STRATA_ONLINE_HOTSET_TRACKER", "category": "Online Hot-Set Tracker"},
    {"pr": "PR #18 (Wave N2)", "switch": "STRATA_PR18_PACK", "category": "Unified Preset (off|zero_kld|gold|silver)"},
)

PR12_PR18_SWITCH_NAMES: Tuple[str, ...] = tuple(item["switch"] for item in PR12_PR18_SWITCH_CATALOG)

AGY_SUMMARY_REQUIRED_KEYS: Tuple[str, ...] = (
    "ok",
    "best_verdict",
    "best_profile",
    "best_gold_profile",
    "best_overall_passing_profile",
    "best_tok_per_s",
    "best_speedup_vs_fixed",
    "best_delta_kld",
    "recommended_env",
    "all_hardware_safe",
    "failed_checks",
    "next_action",
    "next_command",
)


@dataclass(frozen=True)
class RunRecord:
    name: str
    wave: int
    tok_per_s: float
    kld: float
    peak_vram_mib: float
    pr_tag: str = ""
    switches: Dict[str, str] = field(default_factory=dict)
    env: Dict[str, str] = field(default_factory=dict)
    notes: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "RunRecord":
        switches_raw = raw.get("switches") or {}
        env_raw = raw.get("env") or {}
        env_norm: Dict[str, str] = {str(k): str(v) for k, v in env_raw.items() if v is not None}
        if "gpu_max_hw_queues" in raw and raw["gpu_max_hw_queues"] is not None:
            val = str(raw["gpu_max_hw_queues"]).strip()
            if val != "":
                env_norm[FORBIDDEN_ENV_VAR] = val
        return cls(
            name=str(raw["name"]),
            wave=int(raw.get("wave", 0)),
            tok_per_s=float(raw["tok_per_s"]),
            kld=float(raw["kld"]),
            peak_vram_mib=float(raw.get("peak_vram_mib", 0.0)),
            pr_tag=str(raw.get("pr_tag", "")),
            switches={str(k): str(v) for k, v in switches_raw.items()},
            env=env_norm,
            notes=str(raw.get("notes", "")),
        )


@dataclass(frozen=True)
class GateEvaluation:
    name: str
    wave: int
    pr_tag: str
    fixed_baseline_name: str
    fixed_baseline_kld: float
    fixed_baseline_tok_per_s: float
    candidate_kld: float
    delta_kld: float
    tok_per_s: float
    speedup_vs_fixed_baseline: float
    speedup_pct_vs_fixed_baseline: float
    peak_vram_mib: float
    kld_tier: str
    safety_ok: bool
    safety_violations: Tuple[str, ...]
    verdict: str
    switches: Dict[str, str]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["safety_violations"] = list(self.safety_violations)
        return d


def compute_fixed_baseline_delta_kld(candidate_kld: float, fixed_baseline_kld: float) -> float:
    return round(float(candidate_kld) - float(fixed_baseline_kld), 9)


def classify_kld_tier(delta_kld: float) -> str:
    d = round(float(delta_kld), 9)
    if d <= GOLD_MAX_DELTA_KLD:
        return TIER_GOLD
    if d <= SILVER_MAX_DELTA_KLD:
        return TIER_SILVER
    return TIER_REJECT


def validate_hardware_safety(
    peak_vram_mib: float,
    env: Optional[Mapping[str, Any]] = None,
    *,
    check_process_env: bool = False,
) -> Tuple[bool, List[str]]:
    violations: List[str] = []
    if env:
        for k, v in env.items():
            if k.upper() == FORBIDDEN_ENV_VAR and v is not None and str(v).strip() != "":
                violations.append(f"{FORBIDDEN_ENV_VAR} is set to {str(v)!r} in run environment (MUST be unset)")
    if check_process_env:
        live_val = os.environ.get(FORBIDDEN_ENV_VAR)
        if live_val is not None and live_val.strip() != "":
            violations.append(f"{FORBIDDEN_ENV_VAR} is set to {live_val!r} in process environment (MUST be unset)")
    vram = float(peak_vram_mib)
    if vram < 0.0:
        violations.append(f"peak_vram_mib={vram:.2f} MiB is negative (invalid measurement)")
    elif vram > VRAM_SAFE_CAP_MIB:
        violations.append(f"peak_vram_mib={vram:.2f} MiB exceeds safe cap of {VRAM_SAFE_CAP_MIB:.0f} MiB (14.50 GiB)")
    return (len(violations) == 0), violations


def evaluate_against_fixed_baseline(
    fixed_baseline: RunRecord,
    candidates: Sequence[RunRecord],
    *,
    check_process_env: bool = False,
) -> Tuple[GateEvaluation, List[GateEvaluation]]:
    base_tok = float(fixed_baseline.tok_per_s)
    base_kld = float(fixed_baseline.kld)

    def _eval_one(rec: RunRecord) -> GateEvaluation:
        delta_kld = compute_fixed_baseline_delta_kld(rec.kld, base_kld)
        kld_tier = classify_kld_tier(delta_kld)
        safety_ok, violations = validate_hardware_safety(rec.peak_vram_mib, rec.env, check_process_env=check_process_env)
        verdict = kld_tier if safety_ok else VERDICT_REJECT_HW_SAFETY
        speedup = (rec.tok_per_s / base_tok) if base_tok > 0.0 else 0.0
        speedup_pct = (speedup - 1.0) * 100.0 if base_tok > 0.0 else 0.0
        return GateEvaluation(
            name=rec.name,
            wave=rec.wave,
            pr_tag=rec.pr_tag,
            fixed_baseline_name=fixed_baseline.name,
            fixed_baseline_kld=base_kld,
            fixed_baseline_tok_per_s=base_tok,
            candidate_kld=rec.kld,
            delta_kld=delta_kld,
            tok_per_s=rec.tok_per_s,
            speedup_vs_fixed_baseline=round(speedup, 4),
            speedup_pct_vs_fixed_baseline=round(speedup_pct, 2),
            peak_vram_mib=round(rec.peak_vram_mib, 2),
            kld_tier=kld_tier,
            safety_ok=safety_ok,
            safety_violations=tuple(violations),
            verdict=verdict,
            switches=dict(rec.switches),
            notes=rec.notes,
        )

    return _eval_one(fixed_baseline), [_eval_one(c) for c in candidates]


def _is_switch_active(val: Any) -> bool:
    return str(val).strip() not in ("", "0", "false", "False", "off", "OFF")


def build_agy_summary(
    baseline_eval: GateEvaluation,
    candidate_evals: Sequence[GateEvaluation],
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    ts = generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    all_evals = [baseline_eval, *candidate_evals]
    all_hardware_safe = all(e.safety_ok for e in all_evals)

    failed_checks: List[str] = []
    for ev in all_evals:
        if not ev.safety_ok:
            for violation in ev.safety_violations:
                failed_checks.append(f"{ev.name}:HW_SAFETY:{violation}")
        elif ev.verdict == TIER_REJECT:
            failed_checks.append(f"{ev.name}:KLD_REJECT:delta_kld={ev.delta_kld:+.6f}>{SILVER_MAX_DELTA_KLD}")

    gold_candidates = [e for e in candidate_evals if e.verdict == TIER_GOLD]
    passing_candidates = [e for e in candidate_evals if e.verdict in (TIER_GOLD, TIER_SILVER)]

    best_gold = max(gold_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld)) if gold_candidates else None
    best_overall = max(passing_candidates, key=lambda e: (e.tok_per_s, -e.delta_kld)) if passing_candidates else None

    if best_overall is not None:
        rec_env: Dict[str, str] = {"STRATA_HIP_SAFE_CAP_MIB": str(int(VRAM_SAFE_CAP_MIB))}
        for k, v in best_overall.switches.items():
            if k.upper() != FORBIDDEN_ENV_VAR and _is_switch_active(v):
                rec_env[k] = str(v)
        best_tok_per_s = best_overall.tok_per_s
        best_speedup_vs_fixed = best_overall.speedup_vs_fixed_baseline
        best_delta_kld = best_overall.delta_kld
        best_verdict = best_overall.verdict
    else:
        rec_env = {"STRATA_HIP_SAFE_CAP_MIB": str(int(VRAM_SAFE_CAP_MIB))}
        best_tok_per_s = baseline_eval.tok_per_s
        best_speedup_vs_fixed = 1.0
        best_delta_kld = 0.0
        best_verdict = VERDICT_REJECT_HW_SAFETY if not all_hardware_safe else TIER_REJECT

    ok = bool(all_hardware_safe and best_overall is not None)

    if not all_hardware_safe:
        next_action = f"FIX HARDWARE SAFETY FIRST (unset {FORBIDDEN_ENV_VAR} and keep peak VRAM <= {int(VRAM_SAFE_CAP_MIB)} MiB), then re-run benchmark."
        next_command = "Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue; $env:STRATA_HIP_SAFE_CAP_MIB='14848'; .\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"
    elif best_gold is not None and best_overall is not None and best_gold.name == best_overall.name:
        next_action = f"SHIP {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s, {best_gold.speedup_vs_fixed_baseline:.3f}x vs fixed, delta_kld={best_gold.delta_kld:+.6f} {TIER_GOLD})."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    elif best_overall is not None and best_gold is not None:
        next_action = f"PROMOTE {best_overall.name} ({best_overall.verdict}, {best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x) or keep strict GOLD {best_gold.name} ({best_gold.tok_per_s:.2f} tok/s)."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    elif best_overall is not None:
        next_action = f"ACCEPT {best_overall.name} ({best_overall.verdict}, {best_overall.tok_per_s:.2f} tok/s, {best_overall.speedup_vs_fixed_baseline:.3f}x, delta_kld={best_overall.delta_kld:+.6f}); tune for GOLD (<=0.001)."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Full -JsonOnly"
    else:
        next_action = "HOLD: All candidates rejected vs Fixed Baseline; keep Fixed Baseline OFF and reduce KLD drift."
        next_command = ".\\tools\\AGY-BENCH-PR12-PR18-WIN11.ps1 -Preset Quick -JsonOnly"

    best_profile_name = best_overall.name if best_overall else None
    return {
        "schema_version": "strata.agy_summary.v1",
        "generated_at_utc": ts,
        "ok": ok,
        "best_verdict": best_verdict,
        "best_profile": best_profile_name,
        "best_gold_profile": best_gold.name if best_gold else None,
        "best_overall_passing_profile": best_profile_name,
        "best_tok_per_s": best_tok_per_s,
        "best_speedup_vs_fixed": best_speedup_vs_fixed,
        "best_delta_kld": best_delta_kld,
        "recommended_env": rec_env,
        "all_hardware_safe": all_hardware_safe,
        "failed_checks": failed_checks,
        "next_action": next_action,
        "next_command": next_command,
    }


def build_ledger_payload(
    fixed_baseline: RunRecord,
    baseline_eval: GateEvaluation,
    candidate_evals: Sequence[GateEvaluation],
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    ts = generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    all_evals = [baseline_eval, *candidate_evals]

    switch_summary: List[Dict[str, Any]] = []
    seen_switches = set()
    for entry in PR12_PR18_SWITCH_CATALOG:
        sw = entry["switch"]
        seen_switches.add(sw)
        enabled_in = [ev.name for ev in candidate_evals if _is_switch_active(ev.switches.get(sw, ""))]
        best_ev: Optional[GateEvaluation] = None
        for ev in candidate_evals:
            if ev.name in enabled_in and ev.verdict in (TIER_GOLD, TIER_SILVER):
                if best_ev is None or ev.tok_per_s > best_ev.tok_per_s:
                    best_ev = ev
        switch_summary.append({
            "pr": entry["pr"],
            "switch": sw,
            "category": entry["category"],
            "enabled_in_profiles": enabled_in,
            "best_passing_profile": best_ev.name if best_ev else None,
            "best_tok_per_s": best_ev.tok_per_s if best_ev else None,
            "best_speedup_vs_fixed_baseline": best_ev.speedup_vs_fixed_baseline if best_ev else None,
            "best_fixed_baseline_delta_kld": best_ev.delta_kld if best_ev else None,
            "best_tier_verdict": best_ev.verdict if best_ev else "NOT_TESTED",
        })

    for ev in candidate_evals:
        for sw, val in ev.switches.items():
            if sw not in seen_switches and _is_switch_active(val):
                seen_switches.add(sw)
                switch_summary.append({
                    "pr": ev.pr_tag or "Custom",
                    "switch": sw,
                    "category": "Additional Switch",
                    "enabled_in_profiles": [ev.name],
                    "best_passing_profile": ev.name if ev.verdict in (TIER_GOLD, TIER_SILVER) else None,
                    "best_tok_per_s": ev.tok_per_s,
                    "best_speedup_vs_fixed_baseline": ev.speedup_vs_fixed_baseline,
                    "best_fixed_baseline_delta_kld": ev.delta_kld,
                    "best_tier_verdict": ev.verdict,
                })

    counts = {
        TIER_GOLD: sum(1 for e in candidate_evals if e.verdict == TIER_GOLD),
        TIER_SILVER: sum(1 for e in candidate_evals if e.verdict == TIER_SILVER),
        TIER_REJECT: sum(1 for e in candidate_evals if e.verdict == TIER_REJECT),
        VERDICT_REJECT_HW_SAFETY: sum(1 for e in candidate_evals if e.verdict == VERDICT_REJECT_HW_SAFETY),
    }

    return {
        "schema_version": "strata.agy_kld_gate_ledger.v1",
        "generated_at_utc": ts,
        "policy": {
            "fixed_baseline_non_rebasing": True,
            "formula": "delta_kld = candidate_kld - fixed_baseline_kld",
            "tiers": {
                TIER_GOLD: f"delta_kld <= {GOLD_MAX_DELTA_KLD}",
                TIER_SILVER: f"{GOLD_MAX_DELTA_KLD} < delta_kld <= {SILVER_MAX_DELTA_KLD}",
                TIER_REJECT: f"delta_kld > {SILVER_MAX_DELTA_KLD}",
            },
            "hardware_safety": {
                "forbidden_env": FORBIDDEN_ENV_VAR,
                "max_vram_mib": VRAM_SAFE_CAP_MIB,
                "max_vram_gib": 14.50,
            },
        },
        "fixed_baseline": baseline_eval.to_dict(),
        "candidates": [e.to_dict() for e in candidate_evals],
        "pr12_pr18_switch_ledger": switch_summary,
        "summary": {
            "total_profiles": len(all_evals),
            "total_candidates": len(candidate_evals),
            "verdict_counts": counts,
            "all_hardware_safe": all(e.safety_ok for e in all_evals),
        },
    }


def render_markdown_ledger(payload: Mapping[str, Any]) -> str:
    base = payload["fixed_baseline"]
    candidates = payload["candidates"]
    switches = payload["pr12_pr18_switch_ledger"]
    summary = payload["summary"]

    lines: List[str] = [
        "# Strata PR #12-#18 Fixed-Baseline KLD Gate Ledger (Windows 11 RX 7800 XT)",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Fixed Baseline:** `{base['name']}` (Speed: `{base['tok_per_s']:.2f} tok/s`, KLD: `{base['candidate_kld']:.6f}`, Peak VRAM: `{base['peak_vram_mib']:.1f} MiB`)",
        "- **Policy:** `delta_kld = candidate_kld - fixed_baseline_kld` (NEVER rebased onto Wave N-1)",
        f"- **Tiers:** `{TIER_GOLD}` (<= {GOLD_MAX_DELTA_KLD}) | `{TIER_SILVER}` (<= {SILVER_MAX_DELTA_KLD}) | `{TIER_REJECT}` (> {SILVER_MAX_DELTA_KLD})",
        f"- **Hardware Safety:** `{FORBIDDEN_ENV_VAR}` MUST be unset | Peak VRAM <= `{VRAM_SAFE_CAP_MIB:.0f} MiB` (`14.50 GiB`)",
        "",
        "## Wave / Profile Evaluation (vs Fixed Baseline)",
        "",
        "| Wave | Profile | PR | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Peak VRAM (MiB) | HW Safety | Verdict |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for row in [base, *candidates]:
        safety_str = "PASS" if row["safety_ok"] else "FAIL: " + "; ".join(row["safety_violations"])
        speedup_str = (
            "1.000x (+0.00%)"
            if row["name"] == base["name"] and row["wave"] == base["wave"]
            else f"{row['speedup_vs_fixed_baseline']:.3f}x ({row['speedup_pct_vs_fixed_baseline']:+.2f}%)"
        )
        lines.append(
            f"| {row['wave']} | `{row['name']}` | {row['pr_tag'] or '-'} "
            f"| {row['tok_per_s']:.2f} | {speedup_str} "
            f"| {row['delta_kld']:+.6f} | {row['peak_vram_mib']:.1f} "
            f"| {safety_str} | **{row['verdict']}** |"
        )

    lines.extend(["", "## PR #12-#18 Switch Summary", "", "| PR | Switch | Category | Best Passing Profile | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Tier Verdict |", "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |"])
    for sw in switches:
        prof = f"`{sw['best_passing_profile']}`" if sw["best_passing_profile"] else "-"
        tok = f"{sw['best_tok_per_s']:.2f}" if sw["best_tok_per_s"] is not None else "-"
        spd = f"{sw['best_speedup_vs_fixed_baseline']:.3f}x" if sw["best_speedup_vs_fixed_baseline"] is not None else "-"
        dkld = f"{sw['best_fixed_baseline_delta_kld']:+.6f}" if sw["best_fixed_baseline_delta_kld"] is not None else "-"
        lines.append(f"| {sw['pr']} | `{sw['switch']}` | {sw['category']} | {prof} | {tok} | {spd} | {dkld} | `{sw['best_tier_verdict']}` |")

    vc = summary["verdict_counts"]
    lines.extend([
        "",
        "## Summary Counts",
        "",
        f"- Candidates evaluated: **{summary['total_candidates']}**",
        f"- `{TIER_GOLD}`: **{vc[TIER_GOLD]}** | `{TIER_SILVER}`: **{vc[TIER_SILVER]}** | `{TIER_REJECT}`: **{vc[TIER_REJECT]}** | `{VERDICT_REJECT_HW_SAFETY}`: **{vc[VERDICT_REJECT_HW_SAFETY]}**",
        f"- All hardware safety invariants passed: **{summary['all_hardware_safe']}**",
        "",
    ])
    return "\n".join(lines)


def load_run_record(path: Path) -> RunRecord:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "fixed_baseline" in data and isinstance(data["fixed_baseline"], dict):
        data = data["fixed_baseline"]
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return RunRecord.from_dict(data)


def load_candidate_records(paths: Iterable[Path]) -> List[RunRecord]:
    records: List[RunRecord] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                records.append(RunRecord.from_dict(item))
        elif isinstance(data, dict):
            if "candidates" in data and isinstance(data["candidates"], list):
                for item in data["candidates"]:
                    records.append(RunRecord.from_dict(item))
            else:
                records.append(RunRecord.from_dict(data))
        else:
            raise ValueError(f"Unsupported candidate JSON structure in {p}")
    return records


def run_self_test() -> int:
    checks_passed = 0

    def _assert(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(msg)
        checks_passed += 1

    for delta, expected in [(-0.0005, TIER_GOLD), (0.0, TIER_GOLD), (0.001, TIER_GOLD), (0.001001, TIER_SILVER), (0.005, TIER_SILVER), (0.005001, TIER_REJECT)]:
        _assert(classify_kld_tier(delta) == expected, f"Boundary mismatch for {delta}")
    for base_kld, cand_kld, expected in [(0.010, 0.011, TIER_GOLD), (0.010, 0.011001, TIER_SILVER), (0.010, 0.015, TIER_SILVER), (0.010, 0.015001, TIER_REJECT)]:
        _assert(classify_kld_tier(compute_fixed_baseline_delta_kld(cand_kld, base_kld)) == expected, f"Sub mismatch {cand_kld}-{base_kld}")

    fixed_base = RunRecord("Fixed_Baseline_OFF", 0, 40.0, 0.010000, 13800.0, "Baseline", {}, {})
    five_waves = [
        RunRecord("Wave1_PR16_Knapsack", 1, 42.0, 0.010900, 13950.0, "PR #16", {"STRATA_LAYER_KNAPSACK_CACHE": "1"}),
        RunRecord("Wave2_PR16_ZeroSync", 2, 44.0, 0.011800, 14100.0, "PR #16", {"STRATA_ZERO_SYNC_DECODE": "1"}),
        RunRecord("Wave3_PR16_FullAttack", 3, 46.0, 0.012700, 14300.0, "PR #16", {"STRATA_GFX11_GDDR6_MAXBW": "1"}),
        RunRecord("Wave4_PR18_ColdTopK", 4, 48.0, 0.014900, 14600.0, "PR #18", {"STRATA_COLD_DYNAMIC_TOPK": "1"}),
        RunRecord("Wave5_PR18_MixedColdQuant", 5, 50.0, 0.015600, 14848.0, "PR #18", {"STRATA_MIXED_COLD_QUANT": "1"}),
    ]
    base_ev, wave_evals = evaluate_against_fixed_baseline(fixed_base, five_waves)
    _assert(base_ev.verdict == TIER_GOLD, "Baseline must be GOLD")
    for ev, (exp_dk, exp_tier) in zip(wave_evals, [(0.0009, TIER_GOLD), (0.0018, TIER_SILVER), (0.0027, TIER_SILVER), (0.0049, TIER_SILVER), (0.0056, TIER_REJECT)]):
        _assert(ev.delta_kld == exp_dk and ev.verdict == exp_tier, f"Wave {ev.name} mismatch")

    for sw in ("STRATA_ELASTIC_VRAM_REBALANCE", "STRATA_QWEN4_27B_DENSE_PLANNER", "STRATA_RDNA3_MALL_PIN", "STRATA_ONLINE_HOTSET_TRACKER", "STRATA_PR18_PACK"):
        _assert(sw in PR12_PR18_SWITCH_NAMES, f"Missing switch {sw}")

    wave_lmn_cand = RunRecord("WaveLMN_GoldPack", 1, 49.5, 0.010800, 14200.0, "PR #18", {"STRATA_PR18_PACK": "gold", "STRATA_RDNA3_MALL_PIN": "1"})
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        b_path, c_path, s_path = tmp / "baseline.json", tmp / "candidates.json", tmp / "agy_summary.json"
        b_path.write_text(json.dumps(asdict(fixed_base)), encoding="utf-8")
        c_path.write_text(json.dumps([asdict(wave_lmn_cand)]), encoding="utf-8")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = main(["--baseline", str(b_path), "--candidates", str(c_path), "--out-agy-summary", str(s_path), "--json-only"])
        lines_out = [ln for ln in buf.getvalue().splitlines() if ln.strip() != ""]
        _assert(rc == 0 and len(lines_out) == 1, "--json-only 1-line check failed")
        parsed = json.loads(lines_out[0])
        for req_key in AGY_SUMMARY_REQUIRED_KEYS:
            _assert(req_key in parsed, f"Missing required key {req_key}")
        _assert(parsed["ok"] is True and parsed["best_profile"] == "WaveLMN_GoldPack", "Summary payload mismatch")

    print(f"[SELF-TEST PASS] All {checks_passed} checks passed (Fixed-Baseline KLD, HW safety, Wave L/M/N2 catalog, --out-agy-summary & --json-only).")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Strata Wave N Package N1: AGY (Neon) JSON-First Fixed-Baseline KLD Gate & Ledger")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--baseline", type=Path)
    ap.add_argument("--candidates", type=Path, nargs="+")
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--out-agy-summary", type=Path)
    ap.add_argument("--json-only", action="store_true")
    ap.add_argument("--check-live-env", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.baseline or not args.candidates:
        ap.error("--baseline and --candidates are required unless --self-test is specified.")

    fixed_baseline = load_run_record(args.baseline)
    candidates = load_candidate_records(args.candidates)
    baseline_eval, candidate_evals = evaluate_against_fixed_baseline(fixed_baseline, candidates, check_process_env=args.check_live_env)
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    payload = build_ledger_payload(fixed_baseline, baseline_eval, candidate_evals, generated_at=ts)
    agy_summary = build_agy_summary(baseline_eval, candidate_evals, generated_at=ts)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(render_markdown_ledger(payload), encoding="utf-8")
    if args.out_agy_summary:
        args.out_agy_summary.parent.mkdir(parents=True, exist_ok=True)
        args.out_agy_summary.write_text(json.dumps(agy_summary, indent=2) + "\n", encoding="utf-8")

    if args.json_only:
        print(json.dumps(agy_summary, separators=(",", ":"), ensure_ascii=False))
    elif not args.quiet:
        print(render_markdown_ledger(payload))

    if args.strict:
        if any(ev.verdict in (TIER_REJECT, VERDICT_REJECT_HW_SAFETY) for ev in (baseline_eval, *candidate_evals)):
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
