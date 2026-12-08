#!/usr/bin/env python3
"""Unified hardware-free HIP prototype verification gate for RX 7800 XT (gfx1101).

Verifies all Round 31 `.cuh` HIP kernel prototypes under a target directory
(default: `tools/patches/hip_prototypes`) without requiring AMD GPU hardware:

1. Runs `audit_rdna3_roofline.py` static gfx1101 hazard audit and enforces
   **0 P0 findings** (catching `STRATA_KV_FP8=1`, `__builtin_nontemporal_load`
   / `slc=1`, unaligned `__shared__` arrays with 16B vectors, `hipGraph`
   mis-activation, `v_dot8_i32_i4`, `global_load_lds`, `-mwavefrontsize64`,
   `STRATA_HC_Q8=1`, and VGPR > 128 / spill reports).
2. Enforces `#pragma once` header hygiene on every `.cuh` file.
3. Enforces an opt-in default-OFF `#define STRATA_RX7800XT_* 0` compile guard
   on every `.cuh` file (and rejects default-ON `1` definitions).
4. Optionally runs `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on each
   `.cuh` file (`--check-syntax`).

Exit codes:
  0 - All `.cuh` files passed every enabled gate.
  1 - One or more violations detected (or missing/empty target directory).

Pure Python 3.11+ standard library only.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
from types import ModuleType
from typing import Any, Mapping, Sequence

# Canonical Round 31 RX 7800 XT (gfx1101) HIP prototypes and opt-in guard macros
ROUND31_PROTOTYPES: dict[str, str] = {
    "octave_k3v4_gfx1101.cuh": "STRATA_RX7800XT_OCTAVE_K3V4",
    "pooled_qsa_indexer_gfx1101.cuh": "STRATA_RX7800XT_POOLED_QSA_INDEXER",
    "qsa_udot8_fa_gfx1101.cuh": "STRATA_RX7800XT_QSA_UDOT8_FA",
    "d256_wmma_fa_gfx1101.cuh": "STRATA_RX7800XT_D256_WMMA_FA",
    "gdn_specla_bole_gfx1101.cuh": "STRATA_RX7800XT_GDN_SPECLA_BOLE",
    "mall_dlc_moe_gfx1101.cuh": "STRATA_RX7800XT_MALL_DLC_MOE",
    "grouped_wmma_prefill_gfx1101.cuh": "STRATA_RX7800XT_GROUPED_WMMA_PREFILL",
    "hc_fusion_wave32_sample_gfx1101.cuh": "STRATA_RX7800XT_HC_FUSION_SAMPLE",
    "frspec48k_mtp_gfx1101.cuh": "STRATA_RX7800XT_FRSPEC48K_MTP",
}

DEFAULT_PROTOTYPES_DIR = Path("tools/patches/hip_prototypes")
DEFAULT_CXX = "g++"

_RE_BLOCK_COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
_RE_LINE_COMMENT = re.compile(r"//[^\n]*")
_RE_PRAGMA_ONCE = re.compile(r"^\s*#\s*pragma\s+once\b", re.MULTILINE)
_RE_OPT_IN_OFF = re.compile(
    r"^\s*#\s*define\s+(STRATA_RX7800XT_[A-Z0-9_]+)\s+0(?:\s|$)",
    re.MULTILINE,
)
_RE_OPT_IN_ON = re.compile(
    r"^\s*#\s*define\s+(STRATA_RX7800XT_[A-Z0-9_]+)\s+([1-9][0-9]*)\b",
    re.MULTILINE,
)


@dataclass(frozen=True)
class GateViolation:
    code: str
    file: str
    message: str
    line: int = 0
    remediation: str = ""


@dataclass(frozen=True)
class SyntaxCheckResult:
    ran: bool
    passed: bool
    compiler: str
    command: tuple[str, ...]
    returncode: int
    stderr: str


def _strip_c_comments(src: str) -> str:
    """Strip C/C++ comments while preserving line structure."""
    def _repl(match: re.Match[str]) -> str:
        return "\n" * match.group(0).count("\n")

    no_block = _RE_BLOCK_COMMENT.sub(_repl, src)
    return _RE_LINE_COMMENT.sub("", no_block)


def load_roofline_auditor(auditor_path: Path | None = None) -> ModuleType:
    """Load `audit_rdna3_roofline.py` from sibling tools/ directory or sys.path."""
    if auditor_path is None:
        sibling = Path(__file__).resolve().parent / "audit_rdna3_roofline.py"
        if sibling.is_file():
            auditor_path = sibling
        else:
            try:
                import audit_rdna3_roofline  # type: ignore[import-not-found]
                return audit_rdna3_roofline
            except ImportError as exc:
                raise FileNotFoundError(
                    f"Could not locate audit_rdna3_roofline.py next to {__file__} or on sys.path"
                ) from exc

    spec = importlib.util.spec_from_file_location("audit_rdna3_roofline", auditor_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to create module spec for {auditor_path}")
    module = importlib.util.module_from_spec(spec)
    # Register in sys.modules before exec_module (required by Python 3.11+ dataclasses)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_pragma_once(source_text: str) -> bool:
    """Return True if `#pragma once` appears outside comments."""
    cleaned = _strip_c_comments(source_text)
    return bool(_RE_PRAGMA_ONCE.search(cleaned))


def find_opt_in_guards(source_text: str) -> tuple[list[str], list[tuple[str, str]]]:
    """Return `(default_off_macros, default_on_macros)` for `STRATA_RX7800XT_*`."""
    cleaned = _strip_c_comments(source_text)
    off_guards = list(dict.fromkeys(_RE_OPT_IN_OFF.findall(cleaned)))
    on_guards = [(m.group(1), m.group(2)) for m in _RE_OPT_IN_ON.finditer(cleaned)]
    return off_guards, on_guards


def run_syntax_check(
    cuh_path: Path,
    *,
    cxx: str = DEFAULT_CXX,
    timeout_sec: int = 30,
) -> SyntaxCheckResult:
    """Run `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on a `.cuh` file."""
    cmd = (cxx, "-std=c++20", "-x", "c++", "-fsyntax-only", "-Wall", "-Wextra", str(cuh_path))
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except FileNotFoundError:
        return SyntaxCheckResult(
            ran=False,
            passed=False,
            compiler=cxx,
            command=cmd,
            returncode=127,
            stderr=f"Compiler not found: {cxx}",
        )
    except subprocess.TimeoutExpired:
        return SyntaxCheckResult(
            ran=True,
            passed=False,
            compiler=cxx,
            command=cmd,
            returncode=124,
            stderr=f"Syntax check timed out after {timeout_sec}s",
        )

    return SyntaxCheckResult(
        ran=True,
        passed=(proc.returncode == 0),
        compiler=cxx,
        command=cmd,
        returncode=proc.returncode,
        stderr=(proc.stderr or "").strip(),
    )


def verify_file(
    cuh_path: Path,
    *,
    auditor: ModuleType,
    check_syntax: bool = False,
    cxx: str = DEFAULT_CXX,
) -> dict[str, Any]:
    """Run all verification checks on a single `.cuh` prototype header."""
    file_str = str(cuh_path)
    text = cuh_path.read_text(encoding="utf-8", errors="replace")
    violations: list[GateViolation] = []

    # 1. `#pragma once` check
    has_pragma = check_pragma_once(text)
    if not has_pragma:
        violations.append(
            GateViolation(
                code="MISSING_PRAGMA_ONCE",
                file=file_str,
                message="Missing `#pragma once` header guard",
                remediation="Add `#pragma once` at the top of the `.cuh` prototype header.",
            )
        )

    # 2. Opt-in default-OFF `#define STRATA_RX7800XT_* 0` guard check
    off_guards, on_guards = find_opt_in_guards(text)
    if not off_guards:
        violations.append(
            GateViolation(
                code="MISSING_OPT_IN_GUARD",
                file=file_str,
                message="Missing opt-in default-OFF `#define STRATA_RX7800XT_* 0` guard",
                remediation="Add `#ifndef STRATA_RX7800XT_<NAME>` / `#define STRATA_RX7800XT_<NAME> 0` / `#endif`.",
            )
        )
    for macro_name, macro_val in on_guards:
        violations.append(
            GateViolation(
                code="OPT_IN_GUARD_DEFAULT_ON",
                file=file_str,
                message=f"Prototype guard `{macro_name}` defaults to non-zero (`{macro_val}`); must default to `0`",
                remediation=f"Change `#define {macro_name} {macro_val}` to `#define {macro_name} 0`.",
            )
        )

    # 3. `audit_rdna3_roofline.py` static gfx1101 hazard audit (0 P0 required)
    raw_findings = auditor.audit_source_text(text, filename=file_str)
    findings_dicts = [asdict(f) for f in raw_findings]
    audit_counts = {"P0": 0, "P1": 0, "P2": 0}
    p0_findings: list[dict[str, Any]] = []
    for item in findings_dicts:
        sev = item.get("severity", "P2")
        if sev in audit_counts:
            audit_counts[sev] += 1
        if sev == "P0":
            p0_findings.append(item)
            violations.append(
                GateViolation(
                    code=str(item.get("rule_id", "GFX1101_P0")),
                    file=file_str,
                    line=int(item.get("line", 0)),
                    message=str(item.get("message", "P0 gfx1101 hazard detected")),
                    remediation=str(item.get("remediation", "")),
                )
            )

    # 4. Optional host C++20 syntax check (`g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra`)
    syntax_result: dict[str, Any] | None = None
    if check_syntax:
        syn = run_syntax_check(cuh_path, cxx=cxx)
        syntax_result = {
            "ran": syn.ran,
            "passed": syn.passed,
            "compiler": syn.compiler,
            "command": list(syn.command),
            "returncode": syn.returncode,
            "stderr": syn.stderr,
        }
        if not syn.passed:
            first_err = syn.stderr.splitlines()[0] if syn.stderr else f"exit code {syn.returncode}"
            violations.append(
                GateViolation(
                    code="SYNTAX_CHECK_FAILED",
                    file=file_str,
                    message=f"{cxx} -std=c++20 -fsyntax-only failed: {first_err}",
                    remediation="Ensure host-compilable C++20 declarations and guard HIP-only device code under `#if STRATA_RX7800XT_*` or `#ifdef __HIPCC__`.",
                )
            )

    return {
        "file": file_str,
        "name": cuh_path.name,
        "passed": len(violations) == 0,
        "has_pragma_once": has_pragma,
        "opt_in_guards": off_guards,
        "audit_counts": audit_counts,
        "p0_findings": p0_findings,
        "all_findings": findings_dicts,
        "syntax_check": syntax_result,
        "violations": [asdict(v) for v in violations],
    }


def verify_directory(
    target_dir: Path,
    *,
    check_syntax: bool = False,
    cxx: str = DEFAULT_CXX,
    auditor_path: Path | None = None,
    require_all_9: bool = False,
) -> dict[str, Any]:
    """Verify all `.cuh` files under `target_dir` and return a structured report."""
    dir_violations: list[dict[str, Any]] = []
    if not target_dir.exists() or not target_dir.is_dir():
        dir_violations.append(
            asdict(
                GateViolation(
                    code="DIRECTORY_NOT_FOUND",
                    file=str(target_dir),
                    message=f"Target directory does not exist: {target_dir}",
                    remediation="Pass a valid directory with `--dir`.",
                )
            )
        )
        return {
            "status": "FAIL",
            "directory": str(target_dir),
            "check_syntax": check_syntax,
            "files_checked": 0,
            "passed_files": 0,
            "failed_files": 0,
            "p0_findings": 0,
            "p1_findings": 0,
            "p2_findings": 0,
            "directory_violations": dir_violations,
            "results": [],
        }

    cuh_files = sorted(p for p in target_dir.rglob("*.cuh") if p.is_file())
    if not cuh_files:
        dir_violations.append(
            asdict(
                GateViolation(
                    code="NO_CUH_FILES",
                    file=str(target_dir),
                    message=f"No `.cuh` files found in {target_dir}",
                    remediation="Verify `--dir` points to the HIP prototype headers directory.",
                )
            )
        )

    if require_all_9:
        found_names = {p.name for p in cuh_files}
        missing = sorted(set(ROUND31_PROTOTYPES) - found_names)
        if missing:
            dir_violations.append(
                asdict(
                    GateViolation(
                        code="MISSING_ROUND31_PROTOTYPES",
                        file=str(target_dir),
                        message=f"Missing {len(missing)} Round 31 prototype(s): {', '.join(missing)}",
                        remediation="Ensure all 9 Round 31 `.cuh` files are present.",
                    )
                )
            )

    auditor = load_roofline_auditor(auditor_path)
    results = [
        verify_file(cuh, auditor=auditor, check_syntax=check_syntax, cxx=cxx)
        for cuh in cuh_files
    ]

    passed_files = sum(1 for r in results if r["passed"])
    failed_files = len(results) - passed_files
    p0_total = sum(r["audit_counts"]["P0"] for r in results)
    p1_total = sum(r["audit_counts"]["P1"] for r in results)
    p2_total = sum(r["audit_counts"]["P2"] for r in results)

    overall_pass = (len(dir_violations) == 0) and (failed_files == 0)
    return {
        "status": "PASS" if overall_pass else "FAIL",
        "directory": str(target_dir),
        "check_syntax": check_syntax,
        "files_checked": len(results),
        "passed_files": passed_files,
        "failed_files": failed_files,
        "p0_findings": p0_total,
        "p1_findings": p1_total,
        "p2_findings": p2_total,
        "directory_violations": dir_violations,
        "results": results,
    }


def _format_human_report(report: Mapping[str, Any]) -> str:
    lines = [
        "=== RX 7800 XT (gfx1101) HIP Prototype Verification Gate ===",
        (
            f"Directory: {report['directory']} | Status: {report['status']} | "
            f"Files: {report['passed_files']}/{report['files_checked']} PASS | "
            f"Audit: P0={report['p0_findings']} P1={report['p1_findings']} P2={report['p2_findings']} | "
            f"Syntax Check: {'ON' if report['check_syntax'] else 'OFF'}"
        ),
    ]
    for dv in report.get("directory_violations", []):
        lines.append(f"  [FAIL] {dv['code']}: {dv['message']}")

    for res in report.get("results", []):
        tag = "PASS" if res["passed"] else "FAIL"
        guards = ", ".join(res["opt_in_guards"]) if res["opt_in_guards"] else "<none>"
        cnt = res["audit_counts"]
        syn_str = ""
        if res["syntax_check"] is not None:
            syn_str = f" | g++={'PASS' if res['syntax_check']['passed'] else 'FAIL'}"
        lines.append(
            f"  [{tag}] {res['name']} | pragma_once={res['has_pragma_once']} | "
            f"guard={guards} | P0={cnt['P0']} P1={cnt['P1']} P2={cnt['P2']}{syn_str}"
        )
        for v in res["violations"]:
            loc = f":{v['line']}" if v.get("line") else ""
            lines.append(f"         -> {v['code']}{loc}: {v['message']}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="verify_hip_prototypes.py",
        description="Unified hardware-free verification gate for RX 7800 XT (gfx1101) HIP `.cuh` prototypes",
    )
    parser.add_argument(
        "--dir",
        type=Path,
        default=DEFAULT_PROTOTYPES_DIR,
        dest="target_dir",
        help=f"Directory containing `.cuh` prototypes (default: {DEFAULT_PROTOTYPES_DIR})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output",
    )
    parser.add_argument(
        "--check-syntax",
        action="store_true",
        help="Run `g++ -std=c++20 -x c++ -fsyntax-only -Wall -Wextra` on each `.cuh` file",
    )
    parser.add_argument(
        "--cxx",
        default=DEFAULT_CXX,
        help=f"C++ compiler executable for `--check-syntax` (default: {DEFAULT_CXX})",
    )
    parser.add_argument(
        "--require-all-9",
        action="store_true",
        help="Fail unless all 9 canonical Round 31 `.cuh` prototype files are present",
    )
    args = parser.parse_args(argv)

    try:
        report = verify_directory(
            args.target_dir,
            check_syntax=args.check_syntax,
            cxx=args.cxx,
            require_all_9=args.require_all_9,
        )
    except (FileNotFoundError, ImportError) as exc:
        err = {"status": "ERROR", "error": str(exc)}
        if args.as_json:
            print(json.dumps(err, indent=2))
        else:
            print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
