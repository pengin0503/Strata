"""Hardware-free unit tests for tools/TUNE-HIPBLASLT-SAFE-LINUX.sh."""

from __future__ import annotations

import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "TUNE-HIPBLASLT-SAFE-LINUX.sh"


class TestTuneHipblasltSafeLinux(unittest.TestCase):
    def test_syntax_and_dry_run(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--workspace-mib", "128"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HC_Q8=0", r.stdout)
        self.assertIn("KV_FP8=0", r.stdout)
        self.assertIn("15872", r.stdout)


if __name__ == "__main__":
    unittest.main()
