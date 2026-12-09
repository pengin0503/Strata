"""Hardware-free end-to-end smoke test chaining the entire Wave 3 toolchain."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave3EndToEndSmoke(unittest.TestCase):
    def test_full_wave3_toolchain_dry_run_chain(self) -> None:
        r1 = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "ROCM-ENV-DOCTOR-LINUX.sh"), "--simulate-healthy", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r1.returncode, 0, r1.stderr)
        self.assertEqual(json.loads(r1.stdout)["status"], "HEALTHY")

        r2 = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "LINUX-DAY1-FULL-SUITE.sh"), "--dry-run", "--stage", "all"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r2.returncode, 0, r2.stderr)

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "longctx.json"
            r3 = subprocess.run(
                ["bash", str(REPO_ROOT / "tools" / "LINUX-LONGCTX-NEEDLE-BENCH.sh"), "--dry-run", "--json-out", str(out_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            d3 = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(d3["vram_cap_mib"], 15872)
            self.assertEqual(d3["swap_delta"], 0)

        r4 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "rocm_power_thermal_cost.py"), "--dry-run", "--tok-s", "125.0", "--jpy-per-kwh", "31.0", "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r4.returncode, 0, r4.stderr)
        d4 = json.loads(r4.stdout)
        self.assertTrue(d4["thermal_gate_passed"])
        self.assertGreater(d4["cost"]["jpy_per_hour"], 0.0)
        self.assertGreater(d4["cost"]["jpy_per_1m_tok"], 0.0)

        r5 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_kld_regression_guard.py"), "--kld", "0.0018", "--needle-passed", "3", "--needle-total", "3", "--swap-in-delta", "0", "--swap-out-delta", "0", "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r5.returncode, 0, r5.stderr)
        self.assertEqual(json.loads(r5.stdout)["verdict"], "PASS")

        r6 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "linux_vs_win11_ab_reporter.py"), "--dry-run", "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r6.returncode, 0, r6.stderr)
        d6 = json.loads(r6.stdout)
        self.assertEqual(d6["win11_provenance"]["date"], "2026-12-07")
        self.assertEqual(len(d6["comparisons"]), 11)

        r7 = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_pr24_readiness_report.py"), "--format", "json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r7.returncode, 0, r7.stdout + r7.stderr)
        self.assertTrue(json.loads(r7.stdout)["ready"])


if __name__ == "__main__":
    unittest.main()
