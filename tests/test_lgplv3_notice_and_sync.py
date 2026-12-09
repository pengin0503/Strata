"""Verify LGPL-3.0-or-later NOTICE and official GNU license sync script for strata-RX7800XT."""

from __future__ import annotations

import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_notice_declares_lgplv3_and_preserves_upstream_mit() -> None:
    notice = (REPO_ROOT / "NOTICE").read_text(encoding="utf-8")
    assert "LGPL-3.0-or-later" in notice
    assert "COPYING.LESSER" in notice
    assert "COPYING" in notice
    assert "MIT License" in notice
    assert "Section 7" in notice
    assert "ROCm" in notice
    assert "mix-s" in notice


def test_sync_lgplv3_script_targets_official_gnu_urls() -> None:
    script = (REPO_ROOT / "tools" / "sync_lgplv3_licenses.py").read_text(encoding="utf-8")
    assert "https://www.gnu.org/licenses/lgpl-3.0.txt" in script
    assert "https://www.gnu.org/licenses/gpl-3.0.txt" in script
    assert "COPYING.LESSER" in script
    assert "COPYING" in script


def test_mix_s_ab_benchmark_script_exists_and_checks_vram() -> None:
    bench = (REPO_ROOT / "tools" / "BENCH-XESTRATA-MIX-S-AB.sh").read_text(encoding="utf-8")
    assert "rocm-smi" in bench
    assert "mix-s" in bench
    assert "STRATA_MODEL" in bench
    assert "MIX_S_MODEL" in bench
