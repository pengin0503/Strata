"""Hardware-free end-to-end smoke test chaining all Wave 4 Linux deliverables."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave4EndToEndSmoke(unittest.TestCase):
    def test_wave4_shell_scripts_dry_run(self) -> None:
        scripts = (
            ("tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh", ["--dry-run"]),
            ("tools/BENCH-MULTITURN-20T-LINUX.sh", ["--dry-run"]),
            ("tools/ZERO-SPILL-AUDIT-LINUX.sh", ["--simulate-clean", "--json"]),
            ("tools/TUNE-HIPBLASLT-SAFE-LINUX.sh", ["--dry-run"]),
        )
        for rel, args in scripts:
            with self.subTest(script=rel):
                res = subprocess.run(
                    ["bash", str(REPO_ROOT / rel), *args],
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_bottleneck_hunter_and_pr24_readiness_chain(self) -> None:
        hunter = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_bottleneck_hunter.py"), "--dry-run", "--format", "json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(hunter.returncode, 0, hunter.stdout + hunter.stderr)
        hdata = json.loads(hunter.stdout)
        self.assertIn("buckets", hdata)
        self.assertIn("top_optimization_keys", hdata)
        self.assertIn("excluded_permanent_dead_ends", hdata)
        self.assertGreaterEqual(len(hdata["top_optimization_keys"]), 1)

        ready = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_pr24_readiness_report.py"), "--format", "json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(ready.returncode, 0, ready.stdout + ready.stderr)
        rdata = json.loads(ready.stdout)
        self.assertTrue(rdata["ready"])
        self.assertEqual(rdata["checks_passed"], 6)
        self.assertEqual(rdata["checks_total"], 6)


if __name__ == "__main__":
    unittest.main()
