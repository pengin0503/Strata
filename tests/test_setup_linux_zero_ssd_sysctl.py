"""Hardware-free unit tests for tools/SETUP-LINUX-ZERO-SSD-SYSCTL.sh."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "SETUP-LINUX-ZERO-SSD-SYSCTL.sh"


class TestSetupLinuxZeroSsdSysctl(unittest.TestCase):
    def test_syntax_help_and_dry_run(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        h = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("2048", h.stdout)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sysctl.json"
            r = subprocess.run(
                ["bash", str(SCRIPT), "--dry-run", "--hugepages", "2048", "--json-out", str(out)],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(d["vm_swappiness"], 0)
            self.assertEqual(d["hugepages_2m"], 2048)
            self.assertEqual(d["hugepages_mib"], 4096)
            self.assertEqual(d["memlock"], "unlimited")
            self.assertTrue(d["dry_run"])


if __name__ == "__main__":
    unittest.main()
