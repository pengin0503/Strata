#!/usr/bin/env python3
"""Fixed-baseline KLD, Needle 3/3, and 0-SSD regression guard for Strata PR #24."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class GuardResult:
    verdict: str  # PASS | WARN_PASS | REJECT
    reasons: list[str]
    kld: float | None
    needle_passed: int
    needle_total: int
    ppl_delta_pct: float | None
    swap_in_delta: int
    swap_out_delta: int
    os_tag: str
    context_len: str


def evaluate_record(
    *,
    kld: float | None,
    needle_passed: int,
    needle_total: int = 3,
    ppl_delta_pct: float | None = None,
    swap_in_delta: int = 0,
    swap_out_delta: int = 0,
    max_kld: float = 0.006,
    warn_kld: float = 0.004,
    max_ppl_delta_pct: float = 1.5,
    os_tag: str = "[Linux-ROCm10.2-headless]",
    context_len: str = "32k",
) -> GuardResult:
    reasons: list[str] = []
    rejected = False
    warned = False

    if kld is not None:
        if kld > max_kld:
            rejected = True
            reasons.append(f"KLD {kld:.6f} exceeds hard cap {max_kld:.6f}")
        elif kld > warn_kld:
            warned = True
            reasons.append(f"KLD {kld:.6f} in warn zone ({warn_kld:.6f}..{max_kld:.6f})")

    if needle_passed < needle_total:
        rejected = True
        reasons.append(f"Needle parity failed: {needle_passed}/{needle_total}")

    if ppl_delta_pct is not None and ppl_delta_pct > max_ppl_delta_pct:
        rejected = True
        reasons.append(f"PPL delta {ppl_delta_pct:.2f}% exceeds {max_ppl_delta_pct:.2f}%")

    if swap_in_delta > 0 or swap_out_delta > 0:
        rejected = True
        reasons.append(f"0-SSD violated: swap_in={swap_in_delta}, swap_out={swap_out_delta}")

    if rejected:
        verdict = "REJECT"
    elif warned:
        verdict = "WARN_PASS"
    else:
        verdict = "PASS"
        reasons.append("All KLD, Needle, and 0-SSD gates passed")

    return GuardResult(
        verdict=verdict,
        reasons=reasons,
        kld=kld,
        needle_passed=needle_passed,
        needle_total=needle_total,
        ppl_delta_pct=ppl_delta_pct,
        swap_in_delta=swap_in_delta,
        swap_out_delta=swap_out_delta,
        os_tag=os_tag,
        context_len=context_len,
    )


def load_batch(path: Path) -> list[dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    data = json.loads(text)
    return data if isinstance(data, list) else [data]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Strata KLD + Needle 3/3 + 0-SSD regression guard.")
    p.add_argument("--input", type=Path, help="JSON or JSONL batch of records to evaluate")
    p.add_argument("--kld", type=float, default=None)
    p.add_argument("--needle-passed", type=int, default=3)
    p.add_argument("--needle-total", type=int, default=3)
    p.add_argument("--ppl-delta-pct", type=float, default=None)
    p.add_argument("--swap-in-delta", type=int, default=0)
    p.add_argument("--swap-out-delta", type=int, default=0)
    p.add_argument("--max-kld", type=float, default=0.006)
    p.add_argument("--warn-kld", type=float, default=0.004)
    p.add_argument("--max-ppl-delta-pct", type=float, default=1.5)
    p.add_argument("--os-tag", default="[Linux-ROCm10.2-headless]")
    p.add_argument("--context-len", default="32k")
    p.add_argument("--format", choices=("markdown", "json"), default="markdown")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    results: list[GuardResult] = []

    if args.input:
        for rec in load_batch(args.input):
            results.append(
                evaluate_record(
                    kld=rec.get("kld"),
                    needle_passed=int(rec.get("needle_passed", 3)),
                    needle_total=int(rec.get("needle_total", 3)),
                    ppl_delta_pct=rec.get("ppl_delta_pct"),
                    swap_in_delta=int(rec.get("swap_in_delta", 0)),
                    swap_out_delta=int(rec.get("swap_out_delta", 0)),
                    max_kld=args.max_kld,
                    warn_kld=args.warn_kld,
                    max_ppl_delta_pct=args.max_ppl_delta_pct,
                    os_tag=str(rec.get("os_tag", args.os_tag)),
                    context_len=str(rec.get("context_len", args.context_len)),
                )
            )
    else:
        results.append(
            evaluate_record(
                kld=args.kld,
                needle_passed=args.needle_passed,
                needle_total=args.needle_total,
                ppl_delta_pct=args.ppl_delta_pct,
                swap_in_delta=args.swap_in_delta,
                swap_out_delta=args.swap_out_delta,
                max_kld=args.max_kld,
                warn_kld=args.warn_kld,
                max_ppl_delta_pct=args.max_ppl_delta_pct,
                os_tag=args.os_tag,
                context_len=args.context_len,
            )
        )

    if any(r.verdict == "REJECT" for r in results):
        overall = "REJECT"
    elif any(r.verdict == "WARN_PASS" for r in results):
        overall = "WARN_PASS"
    else:
        overall = "PASS"

    if args.format == "json":
        payload = {"verdict": overall, "records": [asdict(r) for r in results]}
        sys.stdout.write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    else:
        lines = [f"# Strata Quality Parity Guard — Verdict: {overall}", ""]
        lines.append("| OS Tag | Context | KLD | Needle | Swap Delta | Verdict | Reasons |")
        lines.append("| --- | --- | ---: | --- | ---: | --- | --- |")
        for r in results:
            kld_s = f"{r.kld:.6f}" if r.kld is not None else "N/A"
            lines.append(
                f"| `{r.os_tag}` | {r.context_len} | {kld_s} | {r.needle_passed}/{r.needle_total} | "
                f"{r.swap_in_delta + r.swap_out_delta} | **{r.verdict}** | {'; '.join(r.reasons)} |"
            )
        sys.stdout.write("\n".join(lines) + "\n")

    return 2 if overall == "REJECT" else 0


if __name__ == "__main__":
    raise SystemExit(main())
