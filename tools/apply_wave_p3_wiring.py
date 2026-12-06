#!/usr/bin/env python3
"""
Idempotent JSON-first applier for Wave P3 + PR #19 Wave 2 live wiring patches:
  1. patches/wave_p3_live_wiring.patch (per-file hunk skip for already-wired files
     such as engine/src/core/layer.cpp & engine/CMakeLists.txt in PR #19, and
     superseded hunks such as app/host/server/index.mjs)
  2. patches/pr19_w2_lane06_spec_dflash2_mtp.patch
     (engine/src/spec/draft_policy.cpp, engine/src/core/dflash2.cpp, engine/src/core/mtp.cpp)
  3. patches/pr19_w2_desktop_index_live_wiring.patch
     (app/host/server/index.mjs: WDDM VRAM supervisor + Local RLHF middleware + shutdown)

Usage (Windows 11 or Linux):
  python3 tools/apply_wave_p3_wiring.py --check --json-only
  python3 tools/apply_wave_p3_wiring.py --apply --json-only
  python3 tools/apply_wave_p3_wiring.py --self-test --json-only
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PATCH_WAVE_P3 = Path("patches") / "wave_p3_live_wiring.patch"
PATCH_W2_LANE06 = Path("patches") / "pr19_w2_lane06_spec_dflash2_mtp.patch"
PATCH_W2_DESKTOP = Path("patches") / "pr19_w2_desktop_index_live_wiring.patch"

PATCH_SPECS: list[dict[str, object]] = [
    {
        "id": "wave_p3_live_wiring",
        "path": PATCH_WAVE_P3,
        "required": True,
        "sentinels": {
            "engine/src/program/generate.cpp": [
                "strata::core::Pr18RuntimeHooks pr18_hooks;",
            ],
            "engine/src/core/layer.cpp": [
                "Pr18RuntimeHooks& pr18_layer_hooks()",
            ],
            "engine/CMakeLists.txt": [
                "wave_p_pr18_umbrella_test",
            ],
            "app/host/server/index.mjs": [
                "mountLocalRlhfMiddleware",
            ],
        },
        "superseded_by": {
            "app/host/server/index.mjs": PATCH_W2_DESKTOP,
        },
    },
    {
        "id": "pr19_w2_lane06_spec_dflash2_mtp",
        "path": PATCH_W2_LANE06,
        "required": True,
        "sentinels": {
            "engine/src/spec/draft_policy.cpp": [
                "STRATA_SPEC_EWMA_FAST_THROTTLE",
                "__cpp_char8_t",
                "valid_round_ms",
            ],
            "engine/src/core/dflash2.cpp": [
                "STRATA_DF2_HIP_GRAPH",
                "STRATA_DF2_VRAM_CAP_MIB",
                "df2_vram_within_cap",
                "for (cudaEvent_t e : ev_hs_)",
            ],
            "engine/src/core/mtp.cpp": [
                "STRATA_MTP_EOS_TOKEN",
                "draft_first arguments out of range",
                "chain_base + n_out > st_.max_cells",
            ],
        },
        "superseded_by": {},
    },
    {
        "id": "pr19_w2_desktop_index_live_wiring",
        "path": PATCH_W2_DESKTOP,
        "required": True,
        "sentinels": {
            "app/host/server/index.mjs": [
                "createWddmVramSupervisor",
                "mountLocalRlhfMiddleware({ dataDir: store.DATA_DIR, vramSupervisor })",
                "localRlhf.handler(req, res)",
                "localRlhf.shutdown()",
            ],
        },
        "superseded_by": {},
    },
]

# Legacy single-map view of all target files and their authoritative sentinels
SENTINEL_FILES: dict[str, list[str]] = {
    "engine/src/program/generate.cpp": ["strata::core::Pr18RuntimeHooks pr18_hooks;"],
    "engine/src/core/layer.cpp": ["Pr18RuntimeHooks& pr18_layer_hooks()"],
    "engine/CMakeLists.txt": ["wave_p_pr18_umbrella_test"],
    "engine/src/spec/draft_policy.cpp": [
        "STRATA_SPEC_EWMA_FAST_THROTTLE",
        "__cpp_char8_t",
        "valid_round_ms",
    ],
    "engine/src/core/dflash2.cpp": [
        "STRATA_DF2_HIP_GRAPH",
        "STRATA_DF2_VRAM_CAP_MIB",
        "df2_vram_within_cap",
        "for (cudaEvent_t e : ev_hs_)",
    ],
    "engine/src/core/mtp.cpp": [
        "STRATA_MTP_EOS_TOKEN",
        "draft_first arguments out of range",
        "chain_base + n_out > st_.max_cells",
    ],
    "app/host/server/index.mjs": [
        "createWddmVramSupervisor",
        "mountLocalRlhfMiddleware({ dataDir: store.DATA_DIR, vramSupervisor })",
        "localRlhf.handler(req, res)",
        "localRlhf.shutdown()",
    ],
}


def run_git(
    repo_root: Path, args: list[str], stdin_text: str | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        input=stdin_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def split_unified_diff(patch_text: str) -> list[tuple[str, str]]:
    """Split a unified diff (with or without `diff --git` headers) into (rel_path, diff_text) pairs."""
    lines = patch_text.splitlines(keepends=True)
    sections: list[list[str]] = []
    current: list[str] = []

    i = 0
    while i < len(lines):
        line = lines[i]
        is_git_hdr = line.startswith("diff --git ")
        is_plain_hdr = (
            line.startswith("--- ")
            and (not current or not any(l.startswith("diff --git ") for l in current[:2]))
            and (i + 1 < len(lines) and lines[i + 1].startswith("+++ "))
        )
        if (is_git_hdr or is_plain_hdr) and current:
            sections.append(current)
            current = []
        current.append(line)
        i += 1
    if current:
        sections.append(current)

    result: list[tuple[str, str]] = []
    for sec in sections:
        rel_path = ""
        for ln in sec:
            if ln.startswith("+++ "):
                raw = ln[4:].strip().split("\t")[0]
                raw = re.sub(r"^[ab]/", "", raw)
                rel_path = raw
                break
        if not rel_path:
            for ln in sec:
                if ln.startswith("diff --git "):
                    parts = ln.strip().split()
                    if len(parts) >= 4:
                        rel_path = re.sub(r"^[ab]/", "", parts[3])
                    break
        if rel_path:
            result.append((rel_path, "".join(sec)))
    return result


def check_file_sentinels(repo_root: Path, rel_path: str, needles: list[str]) -> bool:
    target = repo_root / rel_path
    if not target.is_file():
        return False
    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return False
    return all(needle in text for needle in needles)


def inspect_all_sentinels(repo_root: Path) -> dict[str, bool]:
    return {
        rel: check_file_sentinels(repo_root, rel, needles)
        for rel, needles in SENTINEL_FILES.items()
    }


def process_bundle(repo_root: Path, apply_mode: bool) -> dict[str, object]:
    patch_reports: list[dict[str, object]] = []
    any_applied = False
    any_ready = False
    all_ok = True

    for spec in PATCH_SPECS:
        patch_id = str(spec["id"])
        patch_rel: Path = spec["path"]  # type: ignore[assignment]
        patch_abs = repo_root / patch_rel
        sentinels_map: dict[str, list[str]] = spec["sentinels"]  # type: ignore[assignment]
        superseded_by: dict[str, Path] = spec["superseded_by"]  # type: ignore[assignment]

        p_report: dict[str, object] = {
            "id": patch_id,
            "patch": str(patch_rel).replace("\\", "/"),
            "exists": patch_abs.is_file(),
            "files": {},
            "applied": False,
            "ok": True,
            "status": "already_wired",
        }

        if not patch_abs.is_file():
            p_report["ok"] = False
            p_report["status"] = "patch_missing"
            p_report["error"] = f"Patch not found: {patch_abs}"
            all_ok = False
            patch_reports.append(p_report)
            continue

        patch_text = patch_abs.read_text(encoding="utf-8")
        file_diffs = split_unified_diff(patch_text)
        file_statuses: dict[str, dict[str, object]] = {}
        patch_applied_any = False
        patch_ready_any = False
        patch_failed = False

        for rel_path, single_diff in file_diffs:
            superseding_patch = superseded_by.get(rel_path)
            if superseding_patch is not None and (repo_root / superseding_patch).is_file():
                file_statuses[rel_path] = {
                    "status": "superseded_by_wave2",
                    "superseded_by": str(superseding_patch).replace("\\", "/"),
                    "ok": True,
                }
                continue

            needles = sentinels_map.get(rel_path, [])
            if needles and check_file_sentinels(repo_root, rel_path, needles):
                file_statuses[rel_path] = {
                    "status": "already_wired",
                    "ok": True,
                }
                continue

            chk = run_git(repo_root, ["apply", "--check", "-"], stdin_text=single_diff)
            if chk.returncode != 0:
                # Fallback: check if reverse-apply succeeds (meaning hunk is already applied verbatim)
                rev = run_git(
                    repo_root, ["apply", "--reverse", "--check", "-"], stdin_text=single_diff
                )
                if rev.returncode == 0:
                    file_statuses[rel_path] = {
                        "status": "already_wired",
                        "ok": True,
                    }
                    continue
                file_statuses[rel_path] = {
                    "status": "apply_check_failed",
                    "ok": False,
                    "error": (chk.stderr or chk.stdout).strip(),
                }
                patch_failed = True
                all_ok = False
                continue

            if apply_mode:
                ap = run_git(repo_root, ["apply", "-"], stdin_text=single_diff)
                if ap.returncode != 0:
                    file_statuses[rel_path] = {
                        "status": "apply_failed",
                        "ok": False,
                        "error": (ap.stderr or ap.stdout).strip(),
                    }
                    patch_failed = True
                    all_ok = False
                else:
                    wired_now = (
                        check_file_sentinels(repo_root, rel_path, needles) if needles else True
                    )
                    file_statuses[rel_path] = {
                        "status": "applied" if wired_now else "partial_apply",
                        "ok": wired_now,
                    }
                    if wired_now:
                        patch_applied_any = True
                        any_applied = True
                    else:
                        patch_failed = True
                        all_ok = False
            else:
                file_statuses[rel_path] = {
                    "status": "ready_to_apply",
                    "ok": True,
                }
                patch_ready_any = True
                any_ready = True

        p_report["files"] = file_statuses
        p_report["applied"] = patch_applied_any
        p_report["ok"] = not patch_failed
        if patch_failed:
            p_report["status"] = "failed"
        elif patch_applied_any:
            p_report["status"] = "applied"
        elif patch_ready_any:
            p_report["status"] = "ready_to_apply"
        else:
            p_report["status"] = "already_wired"
        patch_reports.append(p_report)

    sentinels = inspect_all_sentinels(repo_root)
    already_wired = all(sentinels.values())

    if not all_ok:
        overall_status = "failed"
    elif any_applied and already_wired:
        overall_status = "applied"
    elif already_wired:
        overall_status = "already_wired"
    elif any_ready:
        overall_status = "ready_to_apply"
    else:
        overall_status = "partial"

    return {
        "schema": "strata.wave_p3_wiring.v2",
        "repo_root": str(repo_root),
        "patch": str(PATCH_WAVE_P3).replace("\\", "/"),
        "patches": patch_reports,
        "patch_exists": all(bool(p["exists"]) for p in patch_reports),
        "already_wired": already_wired,
        "sentinels": sentinels,
        "action": "apply" if apply_mode else "check",
        "applied": any_applied,
        "ok": all_ok and (already_wired if apply_mode else True),
        "status": overall_status,
    }


def run_self_test(repo_root: Path) -> dict[str, object]:
    """Run an isolated end-to-end idempotency self-test in a temporary directory (zero repo mutations)."""
    steps: dict[str, object] = {}
    with tempfile.TemporaryDirectory(prefix="strata_w2_applier_selftest_") as tmp:
        tmp_root = Path(tmp)
        init = run_git(tmp_root, ["init", "-q"])
        if init.returncode != 0:
            return {
                "schema": "strata.wave_p3_wiring.self_test.v2",
                "ok": False,
                "error": f"git init failed: {init.stderr.strip()}",
            }

        # Populate target files from clean HEAD (if available) or working tree
        for rel in SENTINEL_FILES:
            dest = tmp_root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            show = run_git(repo_root, ["show", f"HEAD:{rel}"])
            if show.returncode == 0:
                dest.write_text(show.stdout, encoding="utf-8")
            else:
                src = repo_root / rel
                if not src.is_file():
                    return {
                        "schema": "strata.wave_p3_wiring.self_test.v2",
                        "ok": False,
                        "error": f"Missing source file for self-test: {rel}",
                    }
                shutil.copy2(src, dest)

        # Copy the 3 patch files from the working tree
        for spec in PATCH_SPECS:
            patch_rel: Path = spec["path"]  # type: ignore[assignment]
            src_patch = repo_root / patch_rel
            if not src_patch.is_file():
                return {
                    "schema": "strata.wave_p3_wiring.self_test.v2",
                    "ok": False,
                    "error": f"Missing patch file for self-test: {patch_rel}",
                }
            dst_patch = tmp_root / patch_rel
            dst_patch.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_patch, dst_patch)

        check_before = process_bundle(tmp_root, apply_mode=False)
        apply_first = process_bundle(tmp_root, apply_mode=True)
        apply_second = process_bundle(tmp_root, apply_mode=True)
        check_after = process_bundle(tmp_root, apply_mode=False)

        checks = {
            "check_before_ok": bool(check_before["ok"]) and check_before["status"] == "ready_to_apply",
            "apply_first_ok": (
                bool(apply_first["ok"])
                and bool(apply_first["applied"])
                and bool(apply_first["already_wired"])
                and apply_first["status"] == "applied"
            ),
            "apply_second_idempotent_ok": (
                bool(apply_second["ok"])
                and (not bool(apply_second["applied"]))
                and bool(apply_second["already_wired"])
                and apply_second["status"] == "already_wired"
            ),
            "check_after_ok": (
                bool(check_after["ok"])
                and bool(check_after["already_wired"])
                and check_after["status"] == "already_wired"
            ),
        }
        steps = {
            "check_before": {
                "ok": check_before["ok"],
                "status": check_before["status"],
                "already_wired": check_before["already_wired"],
            },
            "apply_first": {
                "ok": apply_first["ok"],
                "status": apply_first["status"],
                "applied": apply_first["applied"],
                "already_wired": apply_first["already_wired"],
            },
            "apply_second": {
                "ok": apply_second["ok"],
                "status": apply_second["status"],
                "applied": apply_second["applied"],
                "already_wired": apply_second["already_wired"],
            },
            "check_after": {
                "ok": check_after["ok"],
                "status": check_after["status"],
                "already_wired": check_after["already_wired"],
            },
        }
        ok = all(checks.values())
        return {
            "schema": "strata.wave_p3_wiring.self_test.v2",
            "repo_root": str(repo_root),
            "ok": ok,
            "checks": checks,
            "steps": steps,
        }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Idempotently check, apply, or self-test Wave P3 + PR #19 Wave 2 live wiring patches."
        )
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd(), help="Strata repo root")
    parser.add_argument("--apply", action="store_true", help="Apply unapplied patches idempotently")
    parser.add_argument("--check", action="store_true", help="Check status and git apply --check")
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run isolated temporary-repo idempotency self-test (no working tree mutations)",
    )
    parser.add_argument("--json-only", action="store_true", help="Emit single-line JSON only")
    args = parser.parse_args()

    repo_root = args.repo_root.resolve()
    if args.self_test:
        result = run_self_test(repo_root)
    else:
        result = process_bundle(repo_root, apply_mode=bool(args.apply))

    if args.json_only:
        print(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
