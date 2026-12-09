#!/usr/bin/env python3
"""Unit tests for tools/agy_session_logger.py.

Stdlib only (unittest), 100% hardware-free and CI-safe.
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import agy_session_logger as logger  # noqa: E402


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = logger.main(argv)
    return rc, stdout_buf.getvalue(), stderr_buf.getvalue()


class TestAgySessionLogger(unittest.TestCase):
    """Comprehensive CI-safe tests for agy_session_logger."""

    def test_valid_linux_headless_win_append_and_readback(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "nested" / "agy_experiment_log.jsonl"
            rc, out, err = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "hip-graph-ab-qwen4-iq3xxs",
                    "--verdict",
                    "WIN",
                    "--vram-cap-mib",
                    "15872",
                    "--peak-vram-mib",
                    "15120.5",
                    "--decode-tok-s",
                    "42.75",
                    "--prefill-tok-s",
                    "810.20",
                    "--delta-kld",
                    "0.0008",
                    "--swap-bytes",
                    "0",
                    "--scope",
                    "os-specific",
                    "--notes",
                    "HIP graph capture reduced launch overhead",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertEqual(err, "")
            self.assertTrue(log_path.exists())

            lines = log_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 1)
            payload = json.loads(lines[0])
            self.assertEqual(payload["os"], "linux-headless")
            self.assertEqual(payload["ledger_tag"], "[Linux-ROCm10.2-headless]")
            self.assertEqual(payload["experiment"], "hip-graph-ab-qwen4-iq3xxs")
            self.assertEqual(payload["verdict"], "WIN")
            self.assertEqual(payload["vram_cap_mib"], 15872)
            self.assertEqual(payload["peak_vram_mib"], 15120.5)
            self.assertEqual(payload["decode_tok_s"], 42.75)
            self.assertEqual(payload["prefill_tok_s"], 810.20)
            self.assertEqual(payload["delta_kld"], 0.0008)
            self.assertEqual(payload["kld_tier"], "GOLD")
            self.assertEqual(payload["swap_bytes"], 0)
            self.assertEqual(payload["scope"], "os-specific")

            self.assertIn("[Linux-ROCm10.2-headless]", out)
            self.assertIn("`hip-graph-ab-qwen4-iq3xxs`", out)
            self.assertIn("**WIN**", out)
            self.assertIn("GOLD", out)

    def test_valid_win11_record(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "win11_log.jsonl"
            rc, out, err = _run_cli(
                [
                    "--os",
                    "win11",
                    "--experiment",
                    "wddm-flash-attn-qwen4",
                    "--verdict",
                    "WIN",
                    "--vram-cap-mib",
                    "14848",
                    "--peak-vram-mib",
                    "14400.0",
                    "--decode-tok-s",
                    "38.10",
                    "--delta-kld",
                    "0.0",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertTrue(log_path.exists())
            payload = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(payload["os"], "win11")
            self.assertEqual(payload["ledger_tag"], "[Win11-WDDM-ROCm10.2]")
            self.assertEqual(payload["vram_cap_mib"], 14848)
            self.assertEqual(payload["kld_tier"], "EXACT")
            self.assertIn("[Win11-WDDM-ROCm10.2]", out)

    def test_reject_win11_cap_15872_and_15360(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "should_not_exist.jsonl"
            for bad_cap in ("15872", "15360"):
                rc, _out, err = _run_cli(
                    [
                        "--os",
                        "win11",
                        "--experiment",
                        "bad-win11-cap",
                        "--verdict",
                        "NEUTRAL",
                        "--vram-cap-mib",
                        bad_cap,
                        "--log-path",
                        str(log_path),
                    ]
                )
                self.assertNotEqual(rc, 0)
                self.assertIn("OS-to-VRAM-Cap violation", err)
                self.assertFalse(log_path.exists())

    def test_linux_cross_os_cap_guard_and_override(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "linux_cap.jsonl"
            rc, _out, err = _run_cli(
                [
                    "--os",
                    "linux-display",
                    "--experiment",
                    "cross-os-ab",
                    "--verdict",
                    "NEUTRAL",
                    "--vram-cap-mib",
                    "14848",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertNotEqual(rc, 0)
            self.assertIn("--allow-cross-os-cap", err)
            self.assertFalse(log_path.exists())

            rc2, out2, err2 = _run_cli(
                [
                    "--os",
                    "linux-display",
                    "--experiment",
                    "cross-os-ab",
                    "--verdict",
                    "NEUTRAL",
                    "--vram-cap-mib",
                    "14848",
                    "--allow-cross-os-cap",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            self.assertIn("[Linux-ROCm10.2-display]", out2)
            self.assertTrue(log_path.exists())

    def test_reject_linux_cap_above_os_ceiling(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "ceiling.jsonl"
            for os_profile, bad_cap in (("linux-display", "15872"), ("linux-headless", "16384")):
                rc, _out, err = _run_cli(
                    [
                        "--os",
                        os_profile,
                        "--experiment",
                        "over-ceiling",
                        "--verdict",
                        "NEUTRAL",
                        "--vram-cap-mib",
                        bad_cap,
                        "--log-path",
                        str(log_path),
                    ]
                )
                self.assertNotEqual(rc, 0)
                self.assertIn("OS-to-VRAM-Cap violation", err)
                self.assertFalse(log_path.exists())

    def test_reject_peak_vram_exceeding_cap_on_win(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "peak_vram.jsonl"
            rc, _out, err = _run_cli(
                [
                    "--os",
                    "linux-display",
                    "--experiment",
                    "oom-over-cap",
                    "--verdict",
                    "WIN",
                    "--vram-cap-mib",
                    "15360",
                    "--peak-vram-mib",
                    "15400.1",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertNotEqual(rc, 0)
            self.assertIn("Peak VRAM violation", err)
            self.assertFalse(log_path.exists())

            rc2, _out2, err2 = _run_cli(
                [
                    "--os",
                    "linux-display",
                    "--experiment",
                    "oom-over-cap",
                    "--verdict",
                    "REGRESSION",
                    "--vram-cap-mib",
                    "15360",
                    "--peak-vram-mib",
                    "15400.1",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            self.assertTrue(log_path.exists())

    def test_reject_swap_bytes_positive_on_win(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "swap.jsonl"
            rc, _out, err = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "swap-leak-test",
                    "--verdict",
                    "WIN",
                    "--vram-cap-mib",
                    "15872",
                    "--swap-bytes",
                    "4096",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertNotEqual(rc, 0)
            self.assertIn("0-SSD guard violation", err)
            self.assertFalse(log_path.exists())

            rc2, _out2, err2 = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "swap-leak-test",
                    "--verdict",
                    "DEAD-END",
                    "--vram-cap-mib",
                    "15872",
                    "--swap-bytes",
                    "4096",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            self.assertTrue(log_path.exists())

    def test_reject_delta_kld_above_0006_on_win(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "kld.jsonl"
            rc, _out, err = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "aggressive-quant-prune",
                    "--verdict",
                    "WIN",
                    "--vram-cap-mib",
                    "15872",
                    "--delta-kld",
                    "0.0061",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertNotEqual(rc, 0)
            self.assertIn("KLD gate violation", err)
            self.assertFalse(log_path.exists())

            rc2, _out2, err2 = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "aggressive-quant-prune",
                    "--verdict",
                    "REGRESSION",
                    "--vram-cap-mib",
                    "15872",
                    "--delta-kld",
                    "0.0061",
                    "--log-path",
                    str(log_path),
                ]
            )
            self.assertEqual(rc2, 0, msg=err2)
            payload = json.loads(log_path.read_text(encoding="utf-8").strip())
            self.assertEqual(payload["kld_tier"], "REJECT")

    def test_kld_tier_classification(self) -> None:
        self.assertEqual(logger.classify_kld(None), "N/A")
        self.assertEqual(logger.classify_kld(0.0), "EXACT")
        self.assertEqual(logger.classify_kld(0.0005), "GOLD")
        self.assertEqual(logger.classify_kld(0.001), "GOLD")
        self.assertEqual(logger.classify_kld(0.0025), "SILVER")
        self.assertEqual(logger.classify_kld(0.005), "SILVER")
        self.assertEqual(logger.classify_kld(0.0055), "BORDERLINE")
        self.assertEqual(logger.classify_kld(0.006), "BORDERLINE")
        self.assertEqual(logger.classify_kld(0.0061), "REJECT")

    def test_dry_run_does_not_create_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "dry_run_only.jsonl"
            rc, out, err = _run_cli(
                [
                    "--os",
                    "linux-headless",
                    "--experiment",
                    "dry-run-smoke",
                    "--verdict",
                    "NEUTRAL",
                    "--vram-cap-mib",
                    "15872",
                    "--delta-kld",
                    "0.0002",
                    "--log-path",
                    str(log_path),
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0, msg=err)
            self.assertFalse(log_path.exists())
            lines = out.strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertIn("[Linux-ROCm10.2-headless]", lines[0])
            payload = json.loads(lines[1])
            self.assertEqual(payload["experiment"], "dry-run-smoke")
            self.assertEqual(payload["kld_tier"], "GOLD")


if __name__ == "__main__":
    unittest.main()
