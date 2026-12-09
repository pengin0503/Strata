#!/usr/bin/env python3
"""Unit tests for tools/DETECT-GFX1101-HEADLESS-LINUX.sh.

Uses Python standard library only and runs 100% hardware-free on CI.
"""

from __future__ import annotations

import json
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "tools" / "DETECT-GFX1101-HEADLESS-LINUX.sh"

EXPECTED_JSON_KEYS = {
    "profile",
    "safe_cap_mib",
    "gfx1101_index",
    "hip_visible_devices",
    "rocr_visible_devices",
    "headless",
    "simulated",
    "igpu_detected",
}


class TestDetectGfx1101HeadlessLinux(unittest.TestCase):
    """Hardware-free CI test suite for DETECT-GFX1101-HEADLESS-LINUX.sh."""

    def _run_script(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT_PATH), *args],
            capture_output=True,
            text=True,
            check=False,
        )

    def test_bash_syntax_check(self) -> None:
        """Test 1: bash -n syntax check passes cleanly."""
        self.assertTrue(SCRIPT_PATH.is_file(), f"Missing script: {SCRIPT_PATH}")
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"bash -n failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_help_flag(self) -> None:
        """Test 2: --help exits 0 and documents --eval, --json, --simulate-topology."""
        result = self._run_script("--help")
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        self.assertIn("--eval", result.stdout)
        self.assertIn("--json", result.stdout)
        self.assertIn("--simulate-topology", result.stdout)

    def test_simulate_headless_json(self) -> None:
        """Test 3: --simulate-topology headless --json emits linux-headless / 15872."""
        result = self._run_script("--simulate-topology", "headless", "--json")
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        data = json.loads(result.stdout)
        self.assertEqual(set(data.keys()), EXPECTED_JSON_KEYS)
        self.assertEqual(data["profile"], "linux-headless")
        self.assertEqual(data["safe_cap_mib"], 15872)
        self.assertIs(data["headless"], True)
        self.assertIs(data["simulated"], True)
        self.assertIs(data["igpu_detected"], True)
        self.assertEqual(data["gfx1101_index"], 0)
        self.assertEqual(data["hip_visible_devices"], "0")
        self.assertEqual(data["rocr_visible_devices"], "0")

    def test_simulate_display_json(self) -> None:
        """Test 4: --simulate-topology display --json emits linux-display / 15360."""
        result = self._run_script("--simulate-topology", "display", "--json")
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        data = json.loads(result.stdout)
        self.assertEqual(set(data.keys()), EXPECTED_JSON_KEYS)
        self.assertEqual(data["profile"], "linux-display")
        self.assertEqual(data["safe_cap_mib"], 15360)
        self.assertIs(data["headless"], False)
        self.assertIs(data["simulated"], True)
        self.assertEqual(data["gfx1101_index"], 0)
        self.assertEqual(data["hip_visible_devices"], "0")
        self.assertEqual(data["rocr_visible_devices"], "0")

    def test_simulate_headless_eval_invariants(self) -> None:
        """Test 5: --simulate-topology headless --eval enforces all Linux invariants."""
        result = self._run_script("--simulate-topology", "headless", "--eval")
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        out = result.stdout
        self.assertIn("export STRATA_HIP_SAFE_CAP_MIB=15872", out)
        self.assertIn("export STRATA_OS_PROFILE=linux-headless", out)
        self.assertIn("export HIP_VISIBLE_DEVICES=0", out)
        self.assertIn("export ROCR_VISIBLE_DEVICES=0", out)
        self.assertIn("export STRATA_HC_Q8=0", out)
        self.assertIn("export STRATA_KV_FP8=0", out)
        self.assertIn(
            "unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP",
            out,
        )
        self.assertNotIn("14848", out)

        eval_check = subprocess.run(
            [
                "bash",
                "-c",
                (
                    "export GPU_MAX_HW_QUEUES=8 HSA_OVERRIDE_GFX_VERSION=11.0.1 "
                    "STRATA_DRIVE_TEMP=1; "
                    f'eval "$(bash "{SCRIPT_PATH}" --simulate-topology headless --eval)" && '
                    'printf "%s|%s|%s|%s|%s|%s|%s|%s|%s" '
                    '"${STRATA_HIP_SAFE_CAP_MIB:-}" '
                    '"${STRATA_OS_PROFILE:-}" '
                    '"${HIP_VISIBLE_DEVICES:-}" '
                    '"${ROCR_VISIBLE_DEVICES:-}" '
                    '"${STRATA_HC_Q8:-}" '
                    '"${STRATA_KV_FP8:-}" '
                    '"${GPU_MAX_HW_QUEUES:-UNSET}" '
                    '"${HSA_OVERRIDE_GFX_VERSION:-UNSET}" '
                    '"${STRATA_DRIVE_TEMP:-UNSET}"'
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(eval_check.returncode, 0, f"stderr: {eval_check.stderr}")
        self.assertEqual(
            eval_check.stdout,
            "15872|linux-headless|0|0|0|0|UNSET|UNSET|UNSET",
        )

    def test_simulate_auto_json_ci_safe(self) -> None:
        """Test 6: --simulate-topology auto --json exits 0 cleanly on hardware-free CI."""
        result = self._run_script("--simulate-topology", "auto", "--json")
        self.assertEqual(result.returncode, 0, f"stderr: {result.stderr}")
        data = json.loads(result.stdout)
        self.assertEqual(set(data.keys()), EXPECTED_JSON_KEYS)
        self.assertIn(data["profile"], ("linux-headless", "linux-display"))
        self.assertIn(data["safe_cap_mib"], (15872, 15360))
        self.assertNotEqual(data["safe_cap_mib"], 14848)
        self.assertIsInstance(data["headless"], bool)
        self.assertIs(data["simulated"], False)
        self.assertIsInstance(data["igpu_detected"], bool)

    def test_invalid_simulate_topology_rejected(self) -> None:
        """Invalid --simulate-topology values exit non-zero."""
        result = self._run_script("--simulate-topology", "win11")
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stderr.strip())


if __name__ == "__main__":
    unittest.main()
