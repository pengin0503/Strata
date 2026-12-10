"""Wave 1 kernel (q4_gdn.cu CONV_TILE) contract & quality/long-ctx optimization tests."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
Q4_GDN_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_gdn.cu"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave1_kernel_and_quality_opt.cpp"


class TestWave1KernelAndQualityOpt(unittest.TestCase):
    def test_q4_gdn_cu_conv_l2_temporal_tiled_kernel_contract(self) -> None:
        src = Q4_GDN_CU.read_text(encoding="utf-8")
        # Opt-in default OFF (0)
        self.assertIn('env_int("STRATA_Q4_CONV_TILE", 0)', src)
        # Template kernel & supported tile sizes
        self.assertIn("conv_l2_temporal_tiled_kernel", src)
        for tile in ("<64>", "<32>", "<16>", "<8>"):
            self.assertIn(f"conv_l2_temporal_tiled_kernel{tile}", src)
        # Double __syncthreads() inside tiled kernel to prevent part[] WAR hazard
        idx = src.index("conv_l2_temporal_tiled_kernel(")
        end_idx = src.index("conv_hist_kernel(", idx)
        kernel_body = src[idx:end_idx]
        self.assertGreaterEqual(
            kernel_body.count("__syncthreads()"),
            2,
            "tiled kernel must use 2 __syncthreads() barriers around shared part[] reuse",
        )
        # Baseline fallback preserved
        self.assertIn("conv_l2_kernel<<<dim3(N, C / S), S, 0, stream>>>", src)

    def test_cpp17_wave1_quality_spec_20turn_yarn_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave1_kernel_and_quality_opt"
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


if __name__ == "__main__":
    unittest.main()
