"""Hardware-free unit tests for tools/ROCM-ENV-DOCTOR-LINUX.sh."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "ROCM-ENV-DOCTOR-LINUX.sh"


class TestRocmEnvDoctor(unittest.TestCase):
    def test_syntax_and_help(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        h = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("--simulate-healthy", h.stdout)

    def test_simulate_healthy(self) -> None:
        r = subprocess.run(["bash", str(SCRIPT), "--simulate-healthy"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("HEALTHY", r.stdout)

        rj = subprocess.run(["bash", str(SCRIPT), "--simulate-healthy", "--json"], capture_output=True, text=True)
        self.assertEqual(rj.returncode, 0, rj.stderr)
        data = json.loads(rj.stdout)
        self.assertEqual(data["status"], "HEALTHY")
        self.assertEqual(data["failed"], 0)
        self.assertEqual(data["passed"], 7)

    def test_simulate_broken(self) -> None:
        r = subprocess.run(["bash", str(SCRIPT), "--simulate-broken"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)
        self.assertIn("UNHEALTHY", r.stdout)

        rj = subprocess.run(["bash", str(SCRIPT), "--simulate-broken", "--json"], capture_output=True, text=True)
        self.assertEqual(rj.returncode, 2)
        data = json.loads(rj.stdout)
        self.assertEqual(data["status"], "UNHEALTHY")
        self.assertGreaterEqual(data["failed"], 3)


if __name__ == "__main__":
    unittest.main()
