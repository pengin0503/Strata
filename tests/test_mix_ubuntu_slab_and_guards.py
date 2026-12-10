"""Ubuntu RX 7800 XT Slab Loader, Red-Team P1 Guards & ROCm 10.2 Build/A-B Tests."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SLAB_HEADER = REPO_ROOT / "engine" / "src" / "mix" / "mix_layer_slab_loader.hpp"
GUARDS_HEADER = REPO_ROOT / "engine" / "src" / "mix" / "mix_ubuntu_guards.hpp"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_ubuntu_slab_and_guards.cpp"
BUILD_SCRIPT = REPO_ROOT / "tools" / "BUILD-STRATA-LINUX-ROCM102.sh"
AB_RUNNER = REPO_ROOT / "tools" / "UBUNTU-ROCM102-AB-MATRIX-RUNNER.sh"


class TestUbuntuSlabAndGuards(unittest.TestCase):
    def test_headers_default_off_and_invariants(self) -> None:
        slab_txt = SLAB_HEADER.read_text(encoding="utf-8")
        self.assertIn("bool enabled = false;", slab_txt)
        self.assertIn("kGpuSlabAlignment = 256", slab_txt)
        self.assertIn("14848", slab_txt)

        guard_txt = GUARDS_HEADER.read_text(encoding="utf-8")
        self.assertIn("bool enabled = false;", guard_txt)
        self.assertIn("14848.0", guard_txt)
        self.assertIn("15360.0", guard_txt)
        self.assertIn("65504.0f", guard_txt)

    def test_cpp17_suite_passes(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_ubuntu_slab_and_guards"
            comp = subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    str(CPP_TEST),
                    "-o",
                    str(binary),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run(
                [str(binary)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("ALL PASS", run.stdout)

    def test_ubuntu_rocm102_build_script_znver5_and_new_dtags_opt_in(self) -> None:
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")

        syn = subprocess.run(
            [bash, "-n", str(BUILD_SCRIPT)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(syn.returncode, 0, syn.stderr)

        default_run = subprocess.run(
            [bash, str(BUILD_SCRIPT), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(default_run.returncode, 0, default_run.stderr)
        self.assertIn("-DAMDGPU_TARGETS=gfx1101", default_run.stdout)
        self.assertNotIn("-march=znver5", default_run.stdout)
        self.assertNotIn("--enable-new-dtags", default_run.stdout)

        opt_run = subprocess.run(
            [bash, str(BUILD_SCRIPT), "--dry-run", "--znver5", "--enable-new-dtags"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(opt_run.returncode, 0, opt_run.stderr)
        self.assertIn("-march=znver5", opt_run.stdout)
        self.assertIn("--enable-new-dtags", opt_run.stdout)

    def test_ubuntu_rocm102_ab_matrix_runner_dry_run(self) -> None:
        bash = shutil.which("bash")
        if not bash:
            self.skipTest("bash not available")

        syn = subprocess.run(
            [bash, "-n", str(AB_RUNNER)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(syn.returncode, 0, syn.stderr)

        run = subprocess.run(
            [bash, str(AB_RUNNER), "--dry-run"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        for expected in (
            "HIP_FORCE_DEV_KERNARG=1",
            "HSA_NO_SCRATCH_RECLAIM=1",
            "HSA_ENABLE_SDMA=0",
            "HSA_ENABLE_INTERRUPT=0",
            "taskset -c 0-7",
            "--ple-io ram",
            "LD_LIBRARY_PATH=",
        ):
            self.assertIn(expected, run.stdout)


if __name__ == "__main__":
    unittest.main()
