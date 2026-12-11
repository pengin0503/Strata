"""Wave 4 tests: GPU prefill router plan contract & L1-heap LosslessSampler parity/perf."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
GPU_ROUTER_CUH = (
    REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "mix_prefill_router_gpu_plan.cuh"
)
SAMPLER_HPP = REPO_ROOT / "engine" / "src" / "mix" / "mix_lossless_sampler.hpp"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave4_gpu_router_and_sampler_perf.cpp"


class TestWave4GpuRouterAndSamplerPerf(unittest.TestCase):
    def test_gpu_router_plan_cuh_contract(self) -> None:
        src = GPU_ROUTER_CUH.read_text(encoding="utf-8")
        self.assertIn("STRATA_MIX_PF_GPU_ROUTE_PLAN", src)
        self.assertIn("mix_pf_router_hist_scan_kernel", src)
        self.assertIn("mix_pf_router_scatter_slots_kernel", src)
        self.assertIn("mix_pf_router_emit_tasks_kernel", src)

    def test_lossless_sampler_l1_heap_and_zero_copy_contract(self) -> None:
        src = SAMPLER_HPP.read_text(encoding="utf-8")
        self.assertIn("std::make_heap", src)
        self.assertIn("std::sort_heap", src)
        self.assertIn("const bool need_repeat", src)
        self.assertIn("const bool need_dry", src)

    def test_cpp17_wave4_gpu_router_and_sampler_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave4"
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
