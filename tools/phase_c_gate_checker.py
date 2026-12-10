#!/usr/bin/env python3
"""Hardware-free Phase C (Wave 8-11) gate evaluator for RX 7800 XT mix-s runs.

Checks all invariants from docs/MIX1_WAVE8_10_DESIGN.md and
docs/research/phase-c-wave8-11-review-and-candidates-2026-12-10.md:
- Strict 0-SSD (pswpin_delta == 0, pswpout_delta == 0, pgmajfault_delta == 0, STRATA_DRIVE_TEMP unset)
- Precision locks (STRATA_HC_Q8 == 0, STRATA_KV_FP8 == 0)
- Quality budget (stage-specific ΔKLD thresholds, combined hard cap <= 0.005)
- ISA register-spill gate (vgpr_spill == 0)
- Peak VRAM ceiling (<= safe_cap_mib - 512 MiB recommended, <= safe_cap_mib hard)
- Needle pass gate (needle_passed == needle_total)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

OS_VRAM_CAPS_MIB: Dict[str, int] = {
    "win11-wddm": 14848,
    "linux-display": 15360,
    "linux-headless": 15872,
}

OS_PROFILE_ALIASES: Dict[str, str] = {
    "windows_11_wddm": "win11-wddm",
    "ubuntu_2404_display": "linux-display",
    "ubuntu_2404_headless": "linux-headless",
}

STAGE_KLD_CAPS: Dict[str, float] = {
    "default": 0.005,
    "bit-exact": 1e-6,
    "kv-int8": 0.0005,
    "kv-k8v4": 0.002,
    "qsa-wmma-fa": 0.001,
}

PEAK_MARGIN_MIB = 512.0


def evaluate_phase_c_run(
    record: Mapping[str, Any],
    *,
    stage: str = "default",
    strict_peak_margin: bool = True,
) -> Tuple[bool, List[str], List[str]]:
    """Return (passed, failures, warnings) for a single Phase C measurement record."""
    failures: List[str] = []
    warnings: List[str] = []

    if stage not in STAGE_KLD_CAPS:
        failures.append(f"Unknown stage '{stage}' (expected one of {sorted(STAGE_KLD_CAPS)}).")
        return False, failures, warnings

    # 1. 0-SSD invariant
    pswpin = int(record.get("pswpin_delta", 0))
    pswpout = int(record.get("pswpout_delta", 0))
    pgmajfault = int(record.get("pgmajfault_delta", 0))
    if pswpin != 0 or pswpout != 0 or pgmajfault != 0:
        failures.append(
            f"0-SSD violation: pswpin_delta={pswpin}, pswpout_delta={pswpout}, pgmajfault_delta={pgmajfault}."
        )

    env = record.get("env", {}) or {}
    if env.get("STRATA_DRIVE_TEMP"):
        failures.append("0-SSD violation: STRATA_DRIVE_TEMP must be unset.")

    # 2. Precision locks
    if str(env.get("STRATA_HC_Q8", "0")) != "0":
        failures.append("Precision lock violation: STRATA_HC_Q8 must be 0.")
    if str(env.get("STRATA_KV_FP8", "0")) != "0":
        failures.append("Precision lock violation: STRATA_KV_FP8 must be 0.")

    # 3. Quality gate (ΔKLD)
    kld_cap = STAGE_KLD_CAPS[stage]
    if "delta_kld" in record and record["delta_kld"] is not None:
        delta_kld = float(record["delta_kld"])
        if delta_kld < 0.0:
            failures.append(f"Invalid negative delta_kld={delta_kld}.")
        elif delta_kld > kld_cap:
            failures.append(f"Quality gate failed ({stage}): delta_kld={delta_kld} > {kld_cap}.")
        if delta_kld > STAGE_KLD_CAPS["default"]:
            failures.append(
                f"Combined quality budget exceeded: delta_kld={delta_kld} > {STAGE_KLD_CAPS['default']}."
            )

    # 4. ISA spill gate
    if "vgpr_spill" in record and record["vgpr_spill"] is not None:
        spill = int(record["vgpr_spill"])
        if spill != 0:
            failures.append(f"ISA gate failed: vgpr_spill={spill} (must be 0).")

    # 5. Peak VRAM ceiling
    raw_os_profile = str(record.get("os_profile", "linux-display"))
    os_profile = OS_PROFILE_ALIASES.get(raw_os_profile, raw_os_profile)
    safe_cap = float(OS_VRAM_CAPS_MIB.get(os_profile, OS_VRAM_CAPS_MIB["win11-wddm"]))
    if "peak_vram_mib" in record and record["peak_vram_mib"] is not None:
        peak = float(record["peak_vram_mib"])
        if peak > safe_cap:
            failures.append(
                f"Peak VRAM {peak:.1f} MiB exceeds {os_profile} cap {safe_cap:.0f} MiB."
            )
        elif peak > (safe_cap - PEAK_MARGIN_MIB):
            msg = (
                f"Peak VRAM {peak:.1f} MiB enters 512 MiB safety margin "
                f"({safe_cap - PEAK_MARGIN_MIB:.0f}..{safe_cap:.0f} MiB)."
            )
            if strict_peak_margin:
                failures.append(msg)
            else:
                warnings.append(msg)

    # 6. Needle gate
    if "needle_passed" in record and "needle_total" in record:
        passed_n = int(record["needle_passed"])
        total_n = int(record["needle_total"])
        if total_n <= 0 or passed_n < total_n:
            failures.append(f"Needle gate failed: {passed_n}/{total_n}.")

    return len(failures) == 0, failures, warnings


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Phase C Wave 8-11 run gates.")
    parser.add_argument("--input", type=Path, help="Path to JSON measurement record.")
    parser.add_argument(
        "--stage",
        default="default",
        choices=sorted(STAGE_KLD_CAPS.keys()),
        help="Quality gate stage profile.",
    )
    parser.add_argument(
        "--warn-only-margin",
        action="store_true",
        help="Treat entering the 512 MiB peak VRAM margin as a warning instead of failure.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run built-in sanity check.")
    args = parser.parse_args(argv)

    if args.self_test:
        sample = {
            "os_profile": "linux-display",
            "pswpin_delta": 0,
            "pswpout_delta": 0,
            "pgmajfault_delta": 0,
            "delta_kld": 0.0,
            "vgpr_spill": 0,
            "peak_vram_mib": 14650.0,
            "needle_passed": 3,
            "needle_total": 3,
            "env": {"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
        }
        ok, fails, warns = evaluate_phase_c_run(sample, stage="bit-exact")
        print(json.dumps({"ok": ok, "failures": fails, "warnings": warns}))
        return 0 if ok else 1

    if not args.input:
        parser.error("--input is required unless --self-test is passed.")

    data = json.loads(args.input.read_text(encoding="utf-8"))
    ok, fails, warns = evaluate_phase_c_run(
        data,
        stage=args.stage,
        strict_peak_margin=not args.warn_only_margin,
    )
    print(json.dumps({"ok": ok, "stage": args.stage, "failures": fails, "warnings": warns}, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
