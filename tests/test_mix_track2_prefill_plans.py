"""Track 2 pre-hardware prototype parity & invariant tests (hardware-free).

Compiles and executes tests/test_mix_track2_prefill_plans.cpp when g++/clang++
is available, and verifies header invariants statically on all platforms.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
HEADER_PATH = REPO_ROOT / "engine" / "src" / "mix" / "mix_track2_prefill_plans.hpp"
CPP_TEST_PATH = REPO_ROOT / "tests" / "test_mix_track2_prefill_plans.cpp"


class TestMixTrack2PrefillPlans(unittest.TestCase):
    def test_header_invariants_and_opt_in_default_off(self) -> None:
        text = HEADER_PATH.read_text(encoding="utf-8")
        self.assertIn("bool enabled = false;", text)
        self.assertIn("lm_head_mib = 508", text)
        self.assertIn("mtp_head_mib = 455", text)
        self.assertIn("14848", text)
        self.assertIn("15360", text)
        self.assertIn("14336", text)
        self.assertIn("conv_l2_temporal_tiled_ref", text)
        self.assertIn("validate_bm64_template_split", text)
        self.assertIn("PhaseAliasedVramLender", text)

    def test_cpp17_reference_parity_suite_passes(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_track2_prefill_plans"
            compile_cmd = [
                compiler,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                str(CPP_TEST_PATH),
                "-o",
                str(binary),
            ]
            comp = subprocess.run(
                compile_cmd,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                comp.returncode,
                0,
                f"C++ compile failed:\nSTDOUT:\n{comp.stdout}\nSTDERR:\n{comp.stderr}",
            )

            run = subprocess.run(
                [str(binary)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(
                run.returncode,
                0,
                f"C++ test failed:\nSTDOUT:\n{run.stdout}\nSTDERR:\n{run.stderr}",
            )
            self.assertIn("ALL PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
