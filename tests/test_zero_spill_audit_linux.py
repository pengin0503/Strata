"""Hardware-free unit tests for tools/ZERO-SPILL-AUDIT-LINUX.sh."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "ZERO-SPILL-AUDIT-LINUX.sh"


class TestZeroSpillAuditLinux(unittest.TestCase):
    def test_syntax_and_simulations(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        rc = subprocess.run(["bash", str(SCRIPT), "--simulate-clean", "--json"], capture_output=True, text=True)
        self.assertEqual(rc.returncode, 0, rc.stderr)
        self.assertTrue(json.loads(rc.stdout)["zero_ssd_passed"])

        rs = subprocess.run(["bash", str(SCRIPT), "--simulate-spill", "--json"], capture_output=True, text=True)
        self.assertEqual(rs.returncode, 2)
        self.assertFalse(json.loads(rs.stdout)["zero_ssd_passed"])


if __name__ == "__main__":
    unittest.main()
