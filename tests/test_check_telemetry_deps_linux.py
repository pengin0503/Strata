"""Hardware-free unit tests for tools/CHECK-TELEMETRY-DEPS-LINUX.sh."""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "CHECK-TELEMETRY-DEPS-LINUX.sh"


class TestCheckTelemetryDepsLinux(unittest.TestCase):
    def test_syntax_help_and_simulated_json(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        self.assertEqual(subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True).returncode, 0)
        r = subprocess.run(
            ["bash", str(SCRIPT), "--simulate-all-present", "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        data = json.loads(r.stdout)
        self.assertTrue(data["all_present"])
        self.assertEqual(len(data["dependencies"]), 6)
        cmds = {d["command"] for d in data["dependencies"]}
        self.assertTrue({"amd-smi", "sensors", "rocprofv3", "cmake", "ninja", "ccache"}.issubset(cmds))


if __name__ == "__main__":
    unittest.main()
