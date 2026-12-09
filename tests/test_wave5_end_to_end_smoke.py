"""Hardware-free end-to-end smoke test chaining all Wave 5 Ubuntu automation deliverables."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave5EndToEndSmoke(unittest.TestCase):
    def test_wave5_end_to_end_chain(self) -> None:
        r_sysctl = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "SETUP-LINUX-ZERO-SSD-SYSCTL.sh"), "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_sysctl.returncode, 0, r_sysctl.stdout + r_sysctl.stderr)

        r_qs = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "LINUX-QUICKSTART-CLONE-AND-RUN.sh"), "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_qs.returncode, 0, r_qs.stdout + r_qs.stderr)

        r_pipe = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_priority_pipeline_runner.py"), "--dry-run", "--format", "json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_pipe.returncode, 0, r_pipe.stdout + r_pipe.stderr)
        pdata = json.loads(r_pipe.stdout)
        self.assertTrue(pdata["passed"])
        self.assertEqual(pdata["stages_passed"], pdata["stages_total"])

        r_ready = subprocess.run(
            [sys.executable, str(REPO_ROOT / "tools" / "agy_pr24_readiness_report.py"), "--format", "json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_ready.returncode, 0, r_ready.stdout + r_ready.stderr)
        rdata = json.loads(r_ready.stdout)
        self.assertTrue(rdata["ready"])
        self.assertEqual(rdata["checks_passed"], 6)
        self.assertEqual(rdata["checks_total"], 6)


if __name__ == "__main__":
    unittest.main()
