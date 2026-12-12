#!/usr/bin/env python3
"""Ubuntu 24.04.5 LTS + ROCm 10.2 (RX 7800 XT) 1-Variable A/B Auto-Judge CLI.

Evaluates JSONL output from tools/UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh (or any
matching benchmark JSONL) against RX 7800 XT hard invariants:
  - Strict 0-SSD (pswpin_delta == pswpout_delta == pgmajfault_delta == 0)
  - Quality gate (single delta_kld <= 0.005, cumulative <= 0.01, needle == 3/3)
  - Power-efficiency gate (Red-Team P2 #10: tok/J guard for interrupt_off)
  - Speedup ranking vs baseline
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import sys
from typing import Any

SINGLE_KLD_LIMIT = 0.005
CUMULATIVE_KLD_LIMIT = 0.010


@dataclasses.dataclass
class AbCaseJudgment:
    case: str
    verdict: str  # "BASELINE" | "ADOPT" | "HOLD" | "REJECT"
    decode_tok_s: float | None
    prefill_tok_s: float | None
    avg_power_w: float | None
    tok_per_joule: float | None
    decode_gain_pct: float | None
    prefill_gain_pct: float | None
    tok_per_joule_delta_pct: float | None
    zero_ssd_ok: bool
    quality_ok: bool
    reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _safe_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None or isinstance(val, bool):
        return default
    try:
        if isinstance(val, float):
            return int(val) if math.isfinite(val) else default
        return int(val)
    except (TypeError, ValueError):
        return default


def _safe_bool(val: Any, default: bool = True) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"false", "0", "no", "off", ""}:
            return False
        if low in {"true", "1", "yes", "on"}:
            return True
    return bool(val)


def _total_gpu_power(rec: dict[str, Any]) -> float | None:
    primary = _safe_float(rec.get("avg_power_w"))
    secondary = _safe_float(rec.get("secondary_gpu_power_w"))
    if primary is not None and secondary is not None and secondary > 0.0:
        return round(primary + secondary, 4)
    return primary


def _pct_delta(cur: float | None, base: float | None) -> float | None:
    if cur is None or base is None or not math.isfinite(cur) or not math.isfinite(base) or base <= 0.0:
        return None
    return round(100.0 * (cur - base) / base, 2)


def judge_records(
    records: list[dict[str, Any]],
    *,
    min_adopt_gain_pct: float = 1.0,
    max_tok_j_drop_pct: float = 5.0,
) -> list[AbCaseJudgment]:
    if not math.isfinite(min_adopt_gain_pct) or not math.isfinite(max_tok_j_drop_pct):
        raise ValueError("min_adopt_gain_pct and max_tok_j_drop_pct must be finite.")
    if not records:
        return []

    base_rec = next((r for r in records if r.get("case") == "baseline"), records[0])
    base_dec = _safe_float(base_rec.get("decode_tok_s"))
    base_pre = _safe_float(base_rec.get("prefill_tok_s"))
    base_pwr = _total_gpu_power(base_rec)
    base_tpj = (
        round(base_dec / base_pwr, 4)
        if (base_dec is not None and base_pwr is not None and base_pwr > 0.0)
        else None
    )

    out: list[AbCaseJudgment] = []
    for rec in records:
        name = str(rec.get("case", "unknown"))
        dec = _safe_float(rec.get("decode_tok_s"))
        pre = _safe_float(rec.get("prefill_tok_s"))
        pwr = _total_gpu_power(rec)
        tpj = (
            round(dec / pwr, 4)
            if (dec is not None and pwr is not None and pwr > 0.0)
            else None
        )

        d_in = _safe_int(rec.get("pswpin_delta", 0))
        d_out = _safe_int(rec.get("pswpout_delta", 0))
        d_maj = _safe_int(rec.get("pgmajfault_delta", 0))
        zero_ssd_ok = (d_in == 0 and d_out == 0 and d_maj == 0) and _safe_bool(
            rec.get("zero_ssd_ok", True), default=True
        )

        delta_kld = _safe_float(rec.get("delta_kld"))
        cum_kld = _safe_float(rec.get("cumulative_delta_kld"))
        needle = rec.get("needle_pass")

        reasons: list[str] = []
        quality_ok = True

        if not zero_ssd_ok:
            reasons.append(
                f"0-SSD_VIOLATION (pswpin={d_in}, pswpout={d_out}, pgmajfault={d_maj})"
            )
        if delta_kld is not None and delta_kld > SINGLE_KLD_LIMIT:
            quality_ok = False
            reasons.append(f"SINGLE_KLD_EXCEEDED ({delta_kld:.6f} > {SINGLE_KLD_LIMIT})")
        if cum_kld is not None and cum_kld > CUMULATIVE_KLD_LIMIT:
            quality_ok = False
            reasons.append(
                f"CUMULATIVE_KLD_EXCEEDED ({cum_kld:.6f} > {CUMULATIVE_KLD_LIMIT})"
            )
        if needle is not None and str(needle) != "3/3":
            quality_ok = False
            reasons.append(f"NEEDLE_REGRESSION ({needle} != 3/3)")

        dec_gain = _pct_delta(dec, base_dec)
        pre_gain = _pct_delta(pre, base_pre)
        tpj_delta = _pct_delta(tpj, base_tpj)

        if name == "baseline":
            verdict = "BASELINE"
            if not zero_ssd_ok or not quality_ok:
                verdict = "REJECT"
            else:
                reasons.append("reference exact baseline")
        elif not zero_ssd_ok or not quality_ok:
            verdict = "REJECT"
        else:
            best_gain = max(
                g for g in (dec_gain, pre_gain) if g is not None
            ) if (dec_gain is not None or pre_gain is not None) else None

            if (
                tpj_delta is not None
                and tpj_delta < -max_tok_j_drop_pct
                and (best_gain is None or best_gain < 2.0)
            ):
                verdict = "REJECT"
                reasons.append(
                    f"POWER_REGRESSION (tok/J {tpj_delta:+.2f}%, gain {best_gain if best_gain is not None else 0.0:+.2f}%)"
                )
            elif best_gain is not None and best_gain >= min_adopt_gain_pct:
                verdict = "ADOPT"
                reasons.append(f"speedup +{best_gain:.2f}% with 0-SSD & quality intact")
            else:
                verdict = "HOLD"
                reasons.append("within noise floor (< adopt threshold) or telemetry pending")

        out.append(
            AbCaseJudgment(
                case=name,
                verdict=verdict,
                decode_tok_s=dec,
                prefill_tok_s=pre,
                avg_power_w=pwr,
                tok_per_joule=tpj,
                decode_gain_pct=dec_gain,
                prefill_gain_pct=pre_gain,
                tok_per_joule_delta_pct=tpj_delta,
                zero_ssd_ok=zero_ssd_ok,
                quality_ok=quality_ok,
                reasons=reasons,
            )
        )
    return out


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, raw_line in enumerate(fh, 1):
            s = raw_line.strip()
            if not s:
                continue
            try:
                item = json.loads(s)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{lineno}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"Expected JSON object at {path}:{lineno}, got {type(item).__name__}")
            rows.append(item)
    return rows


def format_markdown(judgments: list[AbCaseJudgment]) -> str:
    lines = [
        "| Case | Verdict | Decode tok/s (Δ%) | Prefill tok/s (Δ%) | tok/J (Δ%) | 0-SSD | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for j in judgments:
        dec_s = (
            f"{j.decode_tok_s:.1f} ({j.decode_gain_pct:+.2f}%)"
            if j.decode_tok_s is not None and j.decode_gain_pct is not None
            else (f"{j.decode_tok_s:.1f}" if j.decode_tok_s is not None else "-")
        )
        pre_s = (
            f"{j.prefill_tok_s:.1f} ({j.prefill_gain_pct:+.2f}%)"
            if j.prefill_tok_s is not None and j.prefill_gain_pct is not None
            else (f"{j.prefill_tok_s:.1f}" if j.prefill_tok_s is not None else "-")
        )
        tpj_s = (
            f"{j.tok_per_joule:.3f} ({j.tok_per_joule_delta_pct:+.2f}%)"
            if j.tok_per_joule is not None and j.tok_per_joule_delta_pct is not None
            else (f"{j.tok_per_joule:.3f}" if j.tok_per_joule is not None else "-")
        )
        lines.append(
            f"| `{j.case}` | **{j.verdict}** | {dec_s} | {pre_s} | {tpj_s} | "
            f"{'OK' if j.zero_ssd_ok else 'FAIL'} | {'; '.join(j.reasons)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Auto-judge Ubuntu ROCm 10.2 1-variable A/B JSONL results"
    )
    p.add_argument("jsonl_path", type=pathlib.Path, help="Path to summary.jsonl")
    p.add_argument("--json", action="store_true", help="Emit JSON output")
    p.add_argument("--min-gain-pct", type=float, default=1.0)
    args = p.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass

    records = load_jsonl(args.jsonl_path)
    judgments = judge_records(records, min_adopt_gain_pct=args.min_gain_pct)

    if args.json:
        print(json.dumps([j.to_dict() for j in judgments], indent=2, ensure_ascii=False, allow_nan=False))
    else:
        print(format_markdown(judgments))

    has_baseline_fail = any(j.case == "baseline" and j.verdict == "REJECT" for j in judgments)
    return 2 if has_baseline_fail else 0


if __name__ == "__main__":
    sys.exit(main())
