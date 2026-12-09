import os
import subprocess
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SUITE_SCRIPT = REPO_ROOT / "tools" / "LINUX-DAY1-FULL-SUITE.sh"


class TestLinuxDay1FullSuite(unittest.TestCase):
    def _run_suite(self, *args: str, env_overrides: dict | None = None) -> subprocess.CompletedProcess:
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
        if env_overrides:
            env.update(env_overrides)
        return subprocess.run(
            ["bash", str(SUITE_SCRIPT), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_script_exists_and_bash_syntax_valid(self) -> None:
        self.assertTrue(SUITE_SCRIPT.is_file())
        res = subprocess.run(["bash", "-n", str(SUITE_SCRIPT)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, res.stderr)

    def test_static_hygiene_no_amdgpu_install_and_unsets_vars(self) -> None:
        content = SUITE_SCRIPT.read_text(encoding="utf-8")
        self.assertTrue(content.startswith("#!/usr/bin/env bash"))
        self.assertIn("set -euo pipefail", content)
        self.assertNotIn("amdgpu-install", content)
        self.assertIn("unset HSA_OVERRIDE_GFX_VERSION", content)
        self.assertIn("unset GPU_MAX_HW_QUEUES", content)

    def test_help_and_dry_run_stages(self) -> None:
        self.assertEqual(self._run_suite("--help").returncode, 0)
        res = self._run_suite("--dry-run", "--stage", "all")
        self.assertEqual(res.returncode, 0, res.stderr)
        for token in (
            "DETECT-GFX1101-HEADLESS-LINUX.sh",
            "ROCM-ENV-DOCTOR-LINUX.sh",
            "ROCM-HIPGRAPH-AB-LINUX.sh",
            "rocm_verify_window_profiler.py",
            "rocm_power_thermal_cost.py",
            "linux_vs_win11_ab_reporter.py",
            "agy_session_logger.py",
        ):
            self.assertIn(token, res.stdout)

        for st in ("1", "2", "3", "4"):
            r = self._run_suite("--dry-run", "--stage", st)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_profile_headless_vs_display(self) -> None:
        h = self._run_suite("--dry-run", "--stage", "1", "--profile", "headless")
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("15872", h.stdout)
        self.assertIn("[Linux-ROCm10.2-headless]", h.stdout)

        d = self._run_suite("--dry-run", "--stage", "1", "--profile", "display")
        self.assertEqual(d.returncode, 0, d.stderr)
        self.assertIn("15360", d.stdout)
        self.assertIn("[Linux-ROCm10.2-display]", d.stdout)


if __name__ == "__main__":
    unittest.main()
