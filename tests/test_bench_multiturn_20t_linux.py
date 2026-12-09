"""Hardware-free unit tests for tools/BENCH-MULTITURN-20T-LINUX.sh."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "BENCH-MULTITURN-20T-LINUX.sh"


class TestBenchMultiturn20tLinux(unittest.TestCase):
    def test_syntax_help_and_dry_run(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--turns", "20"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("bench_multiturn_20t.py", r.stdout)
        self.assertIn("15872", r.stdout)


if __name__ == "__main__":
    unittest.main()
