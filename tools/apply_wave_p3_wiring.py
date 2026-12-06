#!/usr/bin/env python3
"""
Idempotent JSON-first applier for Wave P3 live wiring hooks
(engine/src/program/generate.cpp, engine/src/core/layer.cpp,
 engine/CMakeLists.txt, app/host/server/index.mjs).

Usage (for AGY / Neon on Windows 11 or Linux):
  python tools/apply_wave_p3_wiring.py --check --json-only
  python tools/apply_wave_p3_wiring.py --apply --json-only
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


PATCH_REL_PATH = Path("patches") / "wave_p3_live_wiring.patch"
SENTINEL_FILES = {
    "engine/src/program/generate.cpp": "strata::core::Pr18RuntimeHooks pr18_hooks;",
    "engine/src/core/layer.cpp": "Pr18RuntimeHooks& pr18_layer_hooks()",
    "engine/CMakeLists.txt": "wave_p_pr18_umbrella_test",
    "app/host/server/index.mjs": "mountLocalRlhfMiddleware",
}


def run_git(repo_root: Path, args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )


def inspect_sentinels(repo_root: Path) -> dict[str, bool]:
    status: dict[str, bool] = {}
    for rel, needle in SENTINEL_FILES.items():
        target = repo_root / rel
        if not target.is_file():
            status[rel] = False
            continue
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
            status[rel] = needle in text
        except OSError:
            status[rel] = False
    return status


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Idempotently check or apply patches/wave_p3_live_wiring.patch."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Strata repo root")
    parser.add_argument("--apply", action="store_true", help="Apply patch if not already wired")
    parser.add_argument("--check", action="store_true", help="Check status and git apply --check")
    parser.add_argument("--json-only", action="store_true", help="Emit single-line JSON only")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    patch_path = repo_root / PATCH_REL_PATH
    sentinels = inspect_sentinels(repo_root)
    already_wired = all(sentinels.values())

    result: dict[str, object] = {
        "schema": "strata.wave_p3_wiring.v1",
        "repo_root": str(repo_root),
        "patch": str(PATCH_REL_PATH).replace("\\", "/"),
        "patch_exists": patch_path.is_file(),
        "already_wired": already_wired,
        "sentinels": sentinels,
        "action": "apply" if args.apply else "check",
        "applied": False,
        "ok": False,
    }

    if already_wired:
        result["ok"] = True
        result["status"] = "already_wired"
    elif not patch_path.is_file():
        result["status"] = "patch_missing"
        result["error"] = f"Patch not found: {patch_path}"
    else:
        chk = run_git(repo_root, ["apply", "--check", str(patch_path)])
        if chk.returncode != 0:
            result["status"] = "apply_check_failed"
            result["error"] = (chk.stderr or chk.stdout).strip()
        elif args.apply:
            ap = run_git(repo_root, ["apply", str(patch_path)])
            if ap.returncode != 0:
                result["status"] = "apply_failed"
                result["error"] = (ap.stderr or ap.stdout).strip()
            else:
                after = inspect_sentinels(repo_root)
                result["sentinels"] = after
                result["already_wired"] = all(after.values())
                result["applied"] = True
                result["ok"] = all(after.values())
                result["status"] = "applied" if result["ok"] else "partial_apply"
        else:
            result["ok"] = True
            result["status"] = "ready_to_apply"

    if args.json_only:
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
