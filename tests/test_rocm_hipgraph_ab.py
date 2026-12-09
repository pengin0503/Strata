#!/usr/bin/env python3
"""Hardware-free, CI-safe unittest suite for tools/ROCM-HIPGRAPH-AB-LINUX.sh."""

from pathlib import Path
import subprocess
import unittest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "tools" / "ROCM-HIPGRAPH-AB-LINUX.sh"


class TestRocmHipGraphABLinux(unittest.TestCase):
    """Validate syntax, CLI contract, topology caps, and hard invariants."""

    def _run_script(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", str(SCRIPT_PATH), *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )

    def test_bash_syntax_valid(self) -> None:
        self.assertTrue(SCRIPT_PATH.is_file(), f"Missing script: {SCRIPT_PATH}")
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT_PATH)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"bash -n failed:\nstdout:\n{result.stdout}\nstderr:\n{result.stderr}",
        )

    def test_help_lists_required_options(self) -> None:
        result = self._run_script("--help")
        self.assertEqual(
            result.returncode,
            0,
            f"--help exited {result.returncode}: {result.stderr}",
        )
        for option in ("--dry-run", "--rounds", "--topology"):
            self.assertIn(option, result.stdout)

    def test_dry_run_headless_two_rounds_interleaved_and_invariants(self) -> None:
        result = self._run_script(
            "--dry-run", "--topology", "headless", "--rounds", "2"
        )
        self.assertEqual(
            result.returncode,
            0,
            f"--dry-run headless exited {result.returncode}: {result.stderr}",
        )
        out = result.stdout

        self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15872", out)
        self.assertNotIn("14848", out)

        idx_a1 = out.find("A1")
        idx_b1 = out.find("B1")
        idx_a2 = out.find("A2")
        idx_b2 = out.find("B2")
        self.assertGreaterEqual(idx_a1, 0, "Missing A1 in dry-run plan")
        self.assertGreater(idx_b1, idx_a1, "B1 must follow A1")
        self.assertGreater(idx_a2, idx_b1, "A2 must follow B1")
        self.assertGreater(idx_b2, idx_a2, "B2 must follow A2")

        self.assertIn("STRATA_HIP_GRAPH=0", out)
        self.assertIn("STRATA_HIP_GRAPH=1", out)

        for required in (
            "unset GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION STRATA_DRIVE_TEMP",
            "STRATA_HC_Q8=0",
            "STRATA_KV_FP8=0",
            "STRATA_EXP_MODE_DEC=7",
            "STRATA_DECODE_MEGA_FUSE=1",
            "STRATA_QSA_DECODE_PERMLANE=1",
            "STRATA_GDN_STATE_VEC2=1",
            "STRATA_PF_HC_FUSE=1",
            "STRATA_GDN_CHUNKED=1",
            "STRATA_GDN_FUSE_GFX11=1",
            "/proc/vmstat",
            "pswpin",
            "pswpout",
        ):
            self.assertIn(required, out)

    def test_dry_run_display_one_round(self) -> None:
        result = self._run_script(
            "--dry-run", "--topology", "display", "--rounds", "1"
        )
        self.assertEqual(
            result.returncode,
            0,
            f"--dry-run display exited {result.returncode}: {result.stderr}",
        )
        out = result.stdout
        self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15360", out)
        self.assertNotIn("14848", out)
        self.assertIn("A1", out)
        self.assertIn("B1", out)
        self.assertNotIn("Step A2", out)

    def test_invalid_arguments_rejected(self) -> None:
        bad_topo = self._run_script("--dry-run", "--topology", "win11")
        self.assertNotEqual(bad_topo.returncode, 0)

        bad_rounds = self._run_script("--dry-run", "--rounds", "0")
        self.assertNotEqual(bad_rounds.returncode, 0)


if __name__ == "__main__":
    unittest.main()
