"""Verify LGPL-3.0-or-later NOTICE, GNU sync script, Tauri scripts, and TS declarations."""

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


def test_sync_lgplv3_script_validates_headers_atomic_write_and_verify_only() -> None:
    script = (REPO_ROOT / "tools" / "sync_lgplv3_licenses.py").read_text(encoding="utf-8")
    assert "https://www.gnu.org/licenses/lgpl-3.0.txt" in script
    assert "https://www.gnu.org/licenses/gpl-3.0.txt" in script
    assert "expected_header" in script
    assert "tmp.replace(dest)" in script
    assert "--verify-only" in script


def test_mix_s_ab_benchmark_checks_vram_and_vmstat_zero_ssd() -> None:
    bench = (REPO_ROOT / "tools" / "BENCH-XESTRATA-MIX-S-AB.sh").read_text(encoding="utf-8")
    assert "rocm-smi" in bench
    assert "/proc/vmstat" in bench
    assert "pgmajfault" in bench
    assert "mix-s" in bench


def test_tauri_scripts_and_ts_declaration_hardening() -> None:
    dmts = REPO_ROOT / "app" / "host" / "src" / "lib" / "zeroConfigAutoTuner.d.mts"
    assert dmts.is_file()
    assert "applyManualAutoTuneOverrides" in dmts.read_text(encoding="utf-8")

    launcher = (REPO_ROOT / "tools" / "LAUNCH-TAURI-DESKTOP-LINUX.sh").read_text(encoding="utf-8")
    assert "WEBKIT_DISABLE_DMABUF_RENDERER" in launcher
    assert "--dry-run" in launcher

    win_build = (REPO_ROOT / "tools" / "BUILD-TAURI-DESKTOP-WIN11.ps1").read_text(encoding="utf-8")
    assert "CheckOnly" in win_build
    assert "vswhere.exe" in win_build

    lin_build = (REPO_ROOT / "tools" / "BUILD-TAURI-DESKTOP-LINUX.sh").read_text(encoding="utf-8")
    assert "--check-only" in lin_build
