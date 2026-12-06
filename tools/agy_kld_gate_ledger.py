#!/usr/bin/env python3
"""
agy_kld_gate_ledger.py — PR #18 Package K3: AGY-Friendly Fixed-Baseline KLD Gate & Ledger.

Target repo path: tools/agy_kld_gate_ledger.py
Python 3.11+ stdlib-only.

Enforces pengin0503/Strata's Fixed-Baseline KLD Policy for stock-clocked
AMD Radeon RX 7800 XT (gfx1101, 16 GiB) + Ryzen 7 9700X on Windows 11:
  - Fixed-Baseline Non-Rebasing Rule:
      delta_kld = candidate_kld - fixed_baseline_kld
    NEVER rebases Wave N onto Wave N-1, preventing cumulative KLD drift.
  - Tier Classification:
      delta_kld <= 0.001               -> "GOLD_AUTO_ACCEPT"
      0.001 < delta_kld <= 0.005       -> "SILVER_ACCEPTABLE"
      delta_kld > 0.005                -> "REJECT"
  - Hardware Safety Invariants:
      1. GPU_MAX_HW_QUEUES MUST be unset (setting it degrades 16K prefill by -38.1%).
      2. Peak VRAM MUST be <= 14848 MiB (14.50 GiB safe ceiling on 16 GiB RX 7800 XT).

Usage:
  python tools/agy_kld_gate_ledger.py --self-test
  python tools/agy_kld_gate_ledger.py \
      --baseline bench-results/fixed_baseline.json \
      --candidates bench-results/candidates.json \
      --out-json bench-results/agy_kld_ledger.json \
      --out-md bench-results/agy_kld_ledger.md
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Policy Constants
# ---------------------------------------------------------------------------

GOLD_MAX_DELTA_KLD: float = 0.001
SILVER_MAX_DELTA_KLD: float = 0.005
VRAM_SAFE_CAP_MIB: float = 14848.0  # 14.50 GiB (14.5 * 1024)
FORBIDDEN_ENV_VAR: str = "GPU_MAX_HW_QUEUES"

TIER_GOLD: str = "GOLD_AUTO_ACCEPT"
TIER_SILVER: str = "SILVER_ACCEPTABLE"
TIER_REJECT: str = "REJECT"
VERDICT_REJECT_HW_SAFETY: str = "REJECT_HW_SAFETY"

# Canonical PR #12-#18 optimization switch catalog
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
)

PR12_PR18_SWITCH_NAMES: Tuple[str, ...] = tuple(
    item["switch"] for item in PR12_PR18_SWITCH_CATALOG
)


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RunRecord:
    """Single benchmark / quality-gate measurement record."""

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
        env_norm: Dict[str, str] = {
            str(k): str(v) for k, v in env_raw.items() if v is not None
        }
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
    """Fixed-baseline KLD + hardware safety evaluation for one candidate."""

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


# ---------------------------------------------------------------------------
# Core Policy Functions
# ---------------------------------------------------------------------------

def compute_fixed_baseline_delta_kld(
    candidate_kld: float, fixed_baseline_kld: float
) -> float:
    """Compute delta_kld strictly against the immutable fixed baseline."""
    return round(float(candidate_kld) - float(fixed_baseline_kld), 9)


def classify_kld_tier(delta_kld: float) -> str:
    """Classify fixed-baseline delta_kld into Gold / Silver / Reject."""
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
    """Validate RX 7800 XT Windows 11 hardware safety invariants."""
    violations: List[str] = []

    if env:
        for k, v in env.items():
            if k.upper() == FORBIDDEN_ENV_VAR and v is not None and str(v).strip() != "":
                violations.append(
                    f"{FORBIDDEN_ENV_VAR} is set to {str(v)!r} in run environment "
                    f"(MUST be unset)"
                )

    if check_process_env:
        live_val = os.environ.get(FORBIDDEN_ENV_VAR)
        if live_val is not None and live_val.strip() != "":
            violations.append(
                f"{FORBIDDEN_ENV_VAR} is set to {live_val!r} in process environment "
                f"(MUST be unset)"
            )

    vram = float(peak_vram_mib)
    if vram < 0.0:
        violations.append(f"peak_vram_mib={vram:.2f} MiB is negative (invalid measurement)")
    elif vram > VRAM_SAFE_CAP_MIB:
        violations.append(
            f"peak_vram_mib={vram:.2f} MiB exceeds safe cap of "
            f"{VRAM_SAFE_CAP_MIB:.0f} MiB (14.50 GiB)"
        )

    return (len(violations) == 0), violations


def evaluate_against_fixed_baseline(
    fixed_baseline: RunRecord,
    candidates: Sequence[RunRecord],
    *,
    check_process_env: bool = False,
) -> Tuple[GateEvaluation, List[GateEvaluation]]:
    """Evaluate baseline + all candidate waves strictly against `fixed_baseline`."""
    base_tok = float(fixed_baseline.tok_per_s)
    base_kld = float(fixed_baseline.kld)

    def _eval_one(rec: RunRecord) -> GateEvaluation:
        delta_kld = compute_fixed_baseline_delta_kld(rec.kld, base_kld)
        kld_tier = classify_kld_tier(delta_kld)
        safety_ok, violations = validate_hardware_safety(
            rec.peak_vram_mib,
            rec.env,
            check_process_env=check_process_env,
        )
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

    baseline_eval = _eval_one(fixed_baseline)
    candidate_evals = [_eval_one(c) for c in candidates]
    return baseline_eval, candidate_evals


# ---------------------------------------------------------------------------
# Ledger Rendering (JSON + Markdown)
# ---------------------------------------------------------------------------

def build_ledger_payload(
    fixed_baseline: RunRecord,
    baseline_eval: GateEvaluation,
    candidate_evals: Sequence[GateEvaluation],
    *,
    generated_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the structured JSON ledger payload."""
    ts = generated_at or dt.datetime.now(dt.timezone.utc).isoformat()
    all_evals = [baseline_eval, *candidate_evals]

    switch_summary: List[Dict[str, Any]] = []
    seen_switches = set()
    for entry in PR12_PR18_SWITCH_CATALOG:
        sw = entry["switch"]
        seen_switches.add(sw)
        enabled_in = [
            ev.name
            for ev in candidate_evals
            if str(ev.switches.get(sw, "")).strip() not in ("", "0", "false", "False", "off", "OFF")
        ]
        best_ev: Optional[GateEvaluation] = None
        for ev in candidate_evals:
            if ev.name in enabled_in and ev.verdict in (TIER_GOLD, TIER_SILVER):
                if best_ev is None or ev.tok_per_s > best_ev.tok_per_s:
                    best_ev = ev
        switch_summary.append(
            {
                "pr": entry["pr"],
                "switch": sw,
                "category": entry["category"],
                "enabled_in_profiles": enabled_in,
                "best_passing_profile": best_ev.name if best_ev else None,
                "best_tok_per_s": best_ev.tok_per_s if best_ev else None,
                "best_speedup_vs_fixed_baseline": (
                    best_ev.speedup_vs_fixed_baseline if best_ev else None
                ),
                "best_fixed_baseline_delta_kld": (
                    best_ev.delta_kld if best_ev else None
                ),
                "best_tier_verdict": best_ev.verdict if best_ev else "NOT_TESTED",
            }
        )

    for ev in candidate_evals:
        for sw, val in ev.switches.items():
            if sw not in seen_switches and str(val).strip() not in ("", "0", "false", "False", "off", "OFF"):
                seen_switches.add(sw)
                switch_summary.append(
                    {
                        "pr": ev.pr_tag or "Custom",
                        "switch": sw,
                        "category": "Additional Switch",
                        "enabled_in_profiles": [ev.name],
                        "best_passing_profile": (
                            ev.name if ev.verdict in (TIER_GOLD, TIER_SILVER) else None
                        ),
                        "best_tok_per_s": ev.tok_per_s,
                        "best_speedup_vs_fixed_baseline": ev.speedup_vs_fixed_baseline,
                        "best_fixed_baseline_delta_kld": ev.delta_kld,
                        "best_tier_verdict": ev.verdict,
                    }
                )

    counts = {
        TIER_GOLD: sum(1 for e in candidate_evals if e.verdict == TIER_GOLD),
        TIER_SILVER: sum(1 for e in candidate_evals if e.verdict == TIER_SILVER),
        TIER_REJECT: sum(1 for e in candidate_evals if e.verdict == TIER_REJECT),
        VERDICT_REJECT_HW_SAFETY: sum(
            1 for e in candidate_evals if e.verdict == VERDICT_REJECT_HW_SAFETY
        ),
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
    """Render a clean Markdown ledger from the structured JSON payload."""
    base = payload["fixed_baseline"]
    candidates = payload["candidates"]
    switches = payload["pr12_pr18_switch_ledger"]
    summary = payload["summary"]

    lines: List[str] = [
        "# Strata PR #12-#18 Fixed-Baseline KLD Gate Ledger (Windows 11 RX 7800 XT)",
        "",
        f"- **Generated (UTC):** `{payload['generated_at_utc']}`",
        f"- **Fixed Baseline:** `{base['name']}` "
        f"(Speed: `{base['tok_per_s']:.2f} tok/s`, KLD: `{base['candidate_kld']:.6f}`, "
        f"Peak VRAM: `{base['peak_vram_mib']:.1f} MiB`)",
        "- **Policy:** `delta_kld = candidate_kld - fixed_baseline_kld` (NEVER rebased onto Wave N-1)",
        f"- **Tiers:** `{TIER_GOLD}` (<= {GOLD_MAX_DELTA_KLD}) | "
        f"`{TIER_SILVER}` (<= {SILVER_MAX_DELTA_KLD}) | `{TIER_REJECT}` (> {SILVER_MAX_DELTA_KLD})",
        f"- **Hardware Safety:** `{FORBIDDEN_ENV_VAR}` MUST be unset | "
        f"Peak VRAM <= `{VRAM_SAFE_CAP_MIB:.0f} MiB` (`14.50 GiB`)",
        "",
        "## Wave / Profile Evaluation (vs Fixed Baseline)",
        "",
        "| Wave | Profile | PR | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Peak VRAM (MiB) | HW Safety | Verdict |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    all_rows = [base, *candidates]
    for row in all_rows:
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

    lines.extend(
        [
            "",
            "## PR #12-#18 Switch Summary",
            "",
            "| PR | Switch | Category | Best Passing Profile | Speed (tok/s) | Speedup vs Fixed | Fixed-Baseline delta_kld | Tier Verdict |",
            "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
        ]
    )

    for sw in switches:
        prof = f"`{sw['best_passing_profile']}`" if sw["best_passing_profile"] else "-"
        tok = f"{sw['best_tok_per_s']:.2f}" if sw["best_tok_per_s"] is not None else "-"
        spd = (
            f"{sw['best_speedup_vs_fixed_baseline']:.3f}x"
            if sw["best_speedup_vs_fixed_baseline"] is not None
            else "-"
        )
        dkld = (
            f"{sw['best_fixed_baseline_delta_kld']:+.6f}"
            if sw["best_fixed_baseline_delta_kld"] is not None
            else "-"
        )
        lines.append(
            f"| {sw['pr']} | `{sw['switch']}` | {sw['category']} | {prof} "
            f"| {tok} | {spd} | {dkld} | `{sw['best_tier_verdict']}` |"
        )

    vc = summary["verdict_counts"]
    lines.extend(
        [
            "",
            "## Summary Counts",
            "",
            f"- Candidates evaluated: **{summary['total_candidates']}**",
            f"- `{TIER_GOLD}`: **{vc[TIER_GOLD]}**",
            f"- `{TIER_SILVER}`: **{vc[TIER_SILVER]}**",
            f"- `{TIER_REJECT}`: **{vc[TIER_REJECT]}**",
            f"- `{VERDICT_REJECT_HW_SAFETY}`: **{vc[VERDICT_REJECT_HW_SAFETY]}**",
            f"- All hardware safety invariants passed: **{summary['all_hardware_safe']}**",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# I/O Helpers
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Self-Test Suite
# ---------------------------------------------------------------------------

def run_self_test() -> int:
    """Verify fixed-baseline non-rebasing, exact tier boundaries, and safety guards."""
    checks_passed = 0

    def _assert(cond: bool, msg: str) -> None:
        nonlocal checks_passed
        if not cond:
            raise AssertionError(msg)
        checks_passed += 1

    boundary_cases = [
        (-0.0005, TIER_GOLD),
        (0.0, TIER_GOLD),
        (0.001, TIER_GOLD),
        (0.001001, TIER_SILVER),
        (0.005, TIER_SILVER),
        (0.005001, TIER_REJECT),
    ]
    for delta, expected in boundary_cases:
        got = classify_kld_tier(delta)
        _assert(
            got == expected,
            f"Boundary mismatch for delta_kld={delta}: expected {expected}, got {got}",
        )
    for base_kld, cand_kld, expected in [
        (0.010, 0.011, TIER_GOLD),
        (0.010, 0.011001, TIER_SILVER),
        (0.010, 0.015, TIER_SILVER),
        (0.010, 0.015001, TIER_REJECT),
    ]:
        dk = compute_fixed_baseline_delta_kld(cand_kld, base_kld)
        got = classify_kld_tier(dk)
        _assert(
            got == expected,
            f"Subtraction boundary mismatch ({cand_kld} - {base_kld} = {dk}): "
            f"expected {expected}, got {got}",
        )

    fixed_base = RunRecord(
        name="Fixed_Baseline_OFF",
        wave=0,
        pr_tag="Baseline",
        tok_per_s=40.0,
        kld=0.010000,
        peak_vram_mib=13800.0,
        switches={},
        env={},
    )
    five_waves = [
        RunRecord(
            name="Wave1_PR16_Knapsack",
            wave=1,
            pr_tag="PR #16",
            tok_per_s=42.0,
            kld=0.010900,
            peak_vram_mib=13950.0,
            switches={"STRATA_LAYER_KNAPSACK_CACHE": "1", "STRATA_ZEN5_LARGE_PAGES": "1"},
        ),
        RunRecord(
            name="Wave2_PR16_ZeroSync",
            wave=2,
            pr_tag="PR #16",
            tok_per_s=44.0,
            kld=0.011800,
            peak_vram_mib=14100.0,
            switches={"STRATA_GFX11_PERSISTENT_LAYER": "1", "STRATA_ZERO_SYNC_DECODE": "1"},
        ),
        RunRecord(
            name="Wave3_PR16_FullAttack",
            wave=3,
            pr_tag="PR #16",
            tok_per_s=46.0,
            kld=0.012700,
            peak_vram_mib=14300.0,
            switches={
                "STRATA_MTP_EXPERT_PREFETCH": "1",
                "STRATA_ZERO_COPY_MOE_MAILBOX": "1",
                "STRATA_GFX11_GDDR6_MAXBW": "1",
            },
        ),
        RunRecord(
            name="Wave4_PR18_ColdTopK",
            wave=4,
            pr_tag="PR #18",
            tok_per_s=48.0,
            kld=0.014900,
            peak_vram_mib=14600.0,
            switches={"STRATA_COLD_DYNAMIC_TOPK": "1"},
        ),
        RunRecord(
            name="Wave5_PR18_MixedColdQuant",
            wave=5,
            pr_tag="PR #18",
            tok_per_s=50.0,
            kld=0.015600,
            peak_vram_mib=14848.0,
            switches={"STRATA_COLD_DYNAMIC_TOPK": "1", "STRATA_MIXED_COLD_QUANT": "1"},
        ),
    ]
    base_ev, wave_evals = evaluate_against_fixed_baseline(fixed_base, five_waves)
    _assert(base_ev.delta_kld == 0.0 and base_ev.verdict == TIER_GOLD, "Baseline must be GOLD")
    expected_wave_tiers = [
        (0.0009, TIER_GOLD),
        (0.0018, TIER_SILVER),
        (0.0027, TIER_SILVER),
        (0.0049, TIER_SILVER),
        (0.0056, TIER_REJECT),
    ]
    for idx, (ev, (exp_dk, exp_tier)) in enumerate(zip(wave_evals, expected_wave_tiers), start=1):
        _assert(
            ev.fixed_baseline_kld == fixed_base.kld,
            f"Wave {idx} rebased baseline KLD unexpectedly",
        )
        _assert(
            ev.delta_kld == exp_dk,
            f"Wave {idx} delta_kld expected {exp_dk}, got {ev.delta_kld}",
        )
        _assert(
            ev.verdict == exp_tier,
            f"Wave {idx} verdict expected {exp_tier}, got {ev.verdict}",
        )

    ok_unset, v_unset = validate_hardware_safety(14000.0, env={})
    _assert(ok_unset and not v_unset, "Unset GPU_MAX_HW_QUEUES should pass")

    ok_set, v_set = validate_hardware_safety(14000.0, env={"GPU_MAX_HW_QUEUES": "1"})
    _assert(not ok_set and any(FORBIDDEN_ENV_VAR in m for m in v_set), "Set GPU_MAX_HW_QUEUES must fail")

    saved_env = os.environ.get(FORBIDDEN_ENV_VAR)
    try:
        os.environ[FORBIDDEN_ENV_VAR] = "1"
        ok_proc, v_proc = validate_hardware_safety(14000.0, env={}, check_process_env=True)
        _assert(
            not ok_proc and any("process environment" in m for m in v_proc),
            "Process-level GPU_MAX_HW_QUEUES must fail when check_process_env=True",
        )
    finally:
        if saved_env is None:
            os.environ.pop(FORBIDDEN_ENV_VAR, None)
        else:
            os.environ[FORBIDDEN_ENV_VAR] = saved_env

    ok_vram_exact, _ = validate_hardware_safety(14848.0, env={})
    _assert(ok_vram_exact, "Exact 14848.0 MiB VRAM cap must pass")

    ok_vram_over, v_over = validate_hardware_safety(14848.1, env={})
    _assert(
        not ok_vram_over and any("14848" in m for m in v_over),
        "14848.1 MiB VRAM must fail cap guard",
    )

    unsafe_cand = RunRecord(
        name="Unsafe_HW_Cand",
        wave=6,
        pr_tag="PR #18",
        tok_per_s=52.0,
        kld=0.010000,
        peak_vram_mib=15000.0,
        env={"GPU_MAX_HW_QUEUES": "1"},
    )
    _, [unsafe_ev] = evaluate_against_fixed_baseline(fixed_base, [unsafe_cand])
    _assert(unsafe_ev.kld_tier == TIER_GOLD, "KLD tier should still record GOLD")
    _assert(not unsafe_ev.safety_ok, "Unsafe candidate must fail safety_ok")
    _assert(len(unsafe_ev.safety_violations) == 2, "Should record both VRAM and GPU_MAX_HW_QUEUES violations")
    _assert(
        unsafe_ev.verdict == VERDICT_REJECT_HW_SAFETY,
        f"Expected {VERDICT_REJECT_HW_SAFETY}, got {unsafe_ev.verdict}",
    )

    payload = build_ledger_payload(fixed_base, base_ev, wave_evals)
    md = render_markdown_ledger(payload)
    _assert("Wave5_PR18_MixedColdQuant" in md and TIER_REJECT in md, "Markdown missing Wave5 REJECT")
    _assert("STRATA_LAYER_KNAPSACK_CACHE" in md and "STRATA_MIXED_COLD_QUANT" in md, "Markdown missing PR16/PR18 switches")
    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = Path(tmpdir) / "ledger.json"
        mpath = Path(tmpdir) / "ledger.md"
        jpath.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        mpath.write_text(md, encoding="utf-8")
        reloaded = json.loads(jpath.read_text(encoding="utf-8"))
        _assert(reloaded["summary"]["total_candidates"] == 5, "Reloaded JSON candidate count mismatch")

    print(
        f"[SELF-TEST PASS] All {checks_passed} checks passed: "
        "5-wave fixed-baseline non-rebasing, exact Gold/Silver/Reject boundaries "
        "(0.001 / 0.001001 / 0.005 / 0.005001), GPU_MAX_HW_QUEUES guard, "
        "14848 MiB VRAM cap guard, and Markdown/JSON ledger emission."
    )
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Strata PR #18 Package K3: Fixed-Baseline KLD Gate & Ledger"
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in policy, boundary, and safety guard self-tests.",
    )
    ap.add_argument(
        "--baseline",
        type=Path,
        help="Path to the immutable Fixed Baseline JSON record.",
    )
    ap.add_argument(
        "--candidates",
        type=Path,
        nargs="+",
        help="One or more JSON files containing candidate run records (object or list).",
    )
    ap.add_argument(
        "--out-json",
        type=Path,
        help="Output path for structured JSON ledger.",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        help="Output path for Markdown ledger.",
    )
    ap.add_argument(
        "--check-live-env",
        action="store_true",
        help="Also verify GPU_MAX_HW_QUEUES is unset in the current process environment.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 2 if any candidate is REJECT or REJECT_HW_SAFETY.",
    )
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if not args.baseline or not args.candidates:
        ap.error("--baseline and --candidates are required unless --self-test is specified.")

    fixed_baseline = load_run_record(args.baseline)
    candidates = load_candidate_records(args.candidates)
    baseline_eval, candidate_evals = evaluate_against_fixed_baseline(
        fixed_baseline,
        candidates,
        check_process_env=args.check_live_env,
    )
    payload = build_ledger_payload(fixed_baseline, baseline_eval, candidate_evals)
    md = render_markdown_ledger(payload)

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")

    print(md)

    if args.strict:
        any_reject = any(
            ev.verdict in (TIER_REJECT, VERDICT_REJECT_HW_SAFETY)
            for ev in (baseline_eval, *candidate_evals)
        )
        if any_reject:
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
