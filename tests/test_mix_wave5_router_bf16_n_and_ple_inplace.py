"""Wave 5 tests: multi-token BF16 router/GDN pair GEMV & in-place PLE hist shift."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ROUTER_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_router.cu"
SPEC_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_spec.cu"
GLUE_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_glue.cu"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave5_router_bf16_n_and_ple_inplace.cpp"


class TestWave5RouterBf16NAndPleInplace(unittest.TestCase):
    def test_router_bf16_n_and_gemv_pair_n_contracts(self) -> None:
        src = ROUTER_CU.read_text(encoding="utf-8")
        self.assertIn("k_router_bf16_n", src)
        self.assertIn("k_gemv_pair_n", src)
        self.assertIn("k_gemv_pair_bf16_n", src)
        self.assertIn('env_is_one("STRATA_Q4_ROUTER_N")', src)

    def test_ple_hist_inplace_and_kill_switch_contracts(self) -> None:
        spec_src = SPEC_CU.read_text(encoding="utf-8")
        glue_src = GLUE_CU.read_text(encoding="utf-8")
        self.assertIn("ple_hist_keep_inplace_kernel", spec_src)
        self.assertIn("STRATA_Q4_PLE_HIST_LEGACY_COPY", spec_src)
        self.assertIn("ple_hist_inplace_kernel", glue_src)
        self.assertIn("STRATA_Q4_PLE_HIST_LEGACY_COPY", glue_src)

    def test_cpp17_wave5_bit_exact_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave5"
            comp = subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    str(CPP_TEST),
                    "-o",
                    str(binary),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run(
                [str(binary)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("ALL PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
