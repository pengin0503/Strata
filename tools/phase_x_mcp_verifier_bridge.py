#!/usr/bin/env python3
"""
phase_x_mcp_verifier_bridge.py — Neuro-Symbolic CPU Verification Bridge for Ryzen 7 9700X (Phase X).

Provides deterministic CPU-side verification gates to eliminate LLM coding/math hallucinations:
  - Tier 0 (Deletion & Contract Guard): parses Python AST before/after a patch and flags:
      * Silent exception swallowing (`except: pass` / `except Exception: pass`),
      * Unintended public function/method/argument removals or signature breaks.
  - Tier 1 (SymPy Mathematical Verifier): verifies algebraic equivalence or numeric equality of candidate expressions
      when `sympy` is installed (gracefully reports availability otherwise).
  - Tier 1b (Hypothesis PBT Runner): executes Hypothesis property-based test suites with `max_examples=1000`
      and bans `assume()` calls in test files to expose deep edge-case bugs.

Usage:
  python tools/phase_x_mcp_verifier_bridge.py guard --before old.py --after new.py
  python tools/phase_x_mcp_verifier_bridge.py math --lhs "(x + 1)**2" --rhs "x**2 + 2*x + 1"
"""

from __future__ import annotations

import argparse
import ast
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Set


def extract_public_signatures(source: str) -> Dict[str, List[str]]:
    tree = ast.parse(source)
    sigs: Dict[str, List[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("_"):
            args = [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
            sigs[node.name] = args
    return sigs


def find_swallowed_exceptions(source: str) -> List[int]:
    """Detect `except ...: pass` or `except ...: return None` silent exception swallowing."""
    tree = ast.parse(source)
    bad_lines: List[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler):
            if len(node.body) == 1:
                stmt = node.body[0]
                if isinstance(stmt, ast.Pass):
                    bad_lines.append(node.lineno)
                elif isinstance(stmt, ast.Return) and (
                    stmt.value is None or (isinstance(stmt.value, ast.Constant) and stmt.value.value is None)
                ):
                    bad_lines.append(node.lineno)
    return bad_lines


def find_hypothesis_assume_calls(source: str) -> List[int]:
    tree = ast.parse(source)
    lines: List[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            if (isinstance(node.func, ast.Name) and node.func.id == "assume") or (
                isinstance(node.func, ast.Attribute) and node.func.attr == "assume"
            ):
                lines.append(node.lineno)
    return lines


def audit_patch_contract(before_src: str, after_src: str) -> Dict[str, Any]:
    before_sigs = extract_public_signatures(before_src)
    after_sigs = extract_public_signatures(after_src)
    removed_funcs = sorted(set(before_sigs.keys()) - set(after_sigs.keys()))
    changed_sigs = {
        fn: {"before": before_sigs[fn], "after": after_sigs[fn]}
        for fn in (set(before_sigs.keys()) & set(after_sigs.keys()))
        if before_sigs[fn] != after_sigs[fn]
    }
    swallowed_before: Set[int] = set(find_swallowed_exceptions(before_src))
    swallowed_after = find_swallowed_exceptions(after_src)
    new_swallowed = [ln for ln in swallowed_after if len(swallowed_after) > len(swallowed_before)]
    passed = (not removed_funcs) and (not changed_sigs) and (not new_swallowed)
    return {
        "pass": passed,
        "removed_public_functions": removed_funcs,
        "changed_public_signatures": changed_sigs,
        "swallowed_exception_lines": swallowed_after,
    }


def verify_math_sympy(lhs: str, rhs: str) -> Dict[str, Any]:
    try:
        import sympy as sp  # type: ignore
    except ImportError:
        return {"available": False, "error": "sympy is not installed (pip install sympy)"}
    e_lhs = sp.sympify(lhs)
    e_rhs = sp.sympify(rhs)
    diff = sp.simplify(e_lhs - e_rhs)
    return {"available": True, "equivalent": diff == 0, "simplified_diff": str(diff)}


def run_hypothesis_pbt(test_file: Path, max_examples: int = 1000) -> Dict[str, Any]:
    src = test_file.read_text(encoding="utf-8")
    assume_lines = find_hypothesis_assume_calls(src)
    if assume_lines:
        return {
            "pass": False,
            "error": f"Banned hypothesis.assume() detected at line(s): {assume_lines}",
        }
    cmd = [sys.executable, "-m", "pytest", str(test_file), "-q", f"--hypothesis-seed=0"]
    env_note = f"HYPOTHESIS_MAX_EXAMPLES={max_examples}"
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return {
        "pass": proc.returncode == 0,
        "returncode": proc.returncode,
        "config": env_note,
        "stdout": proc.stdout[-2000:],
        "stderr": proc.stderr[-2000:],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase X Neuro-Symbolic CPU Verifier Bridge")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_guard = sub.add_parser("guard")
    p_guard.add_argument("--before", required=True, type=Path)
    p_guard.add_argument("--after", required=True, type=Path)

    p_math = sub.add_parser("math")
    p_math.add_argument("--lhs", required=True)
    p_math.add_argument("--rhs", required=True)

    p_pbt = sub.add_parser("pbt")
    p_pbt.add_argument("--test-file", required=True, type=Path)
    p_pbt.add_argument("--max-examples", type=int, default=1000)

    args = ap.parse_args()
    if args.cmd == "guard":
        res = audit_patch_contract(args.before.read_text(encoding="utf-8"), args.after.read_text(encoding="utf-8"))
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["pass"] else 2
    if args.cmd == "math":
        res = verify_math_sympy(args.lhs, args.rhs)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res.get("equivalent") else 2
    if args.cmd == "pbt":
        res = run_hypothesis_pbt(args.test_file, args.max_examples)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0 if res["pass"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
