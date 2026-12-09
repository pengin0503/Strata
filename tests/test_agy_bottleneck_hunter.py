"""Hardware-free unit tests for tools/agy_bottleneck_hunter.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "agy_bottleneck_hunter.py"


class TestAgyBottleneckHunter(unittest.TestCase):
    def test_dry_run_json_and_markdown(self) -> None:
        rj = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--format", "json"], capture_output=True, text=True)
        self.assertEqual(rj.returncode, 0, rj.stderr)
        data = json.loads(rj.stdout)
        self.assertAlmostEqual(data["total_ms_per_round"], 11.05, places=2)
        self.assertEqual(data["buckets"][0]["bucket"], "moe")
        self.assertEqual(len(data["top_optimization_keys"]), 3)
        self.assertIn("STRATA_HC_Q8=1", data["excluded_permanent_dead_ends"])

        rm = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--format", "markdown"], capture_output=True, text=True)
        self.assertEqual(rm.returncode, 0, rm.stderr)
        self.assertIn("Top 3 Actionable Optimization Keys", rm.stdout)


if __name__ == "__main__":
    unittest.main()
