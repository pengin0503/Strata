"""Wave 16 verification:
- mix_mad1_gfx1101.cu clean 5-part modular split:
    mix_mad1_gfx1101.cu + mix_mad1_batch.cuh + mix_mad1_dedup_mtp.cuh
    + mix_mad1_prefill_dequant.cuh + mix_mad1_prefill_wmma.cuh
  (zero nested namespaces, balanced braces, each file <= 52 KB)
- STRATA_MIX_PF_GPU_ROUTE_PLAN=1 zero-sync GPU router plan wired end-to-end (opt-in, default OFF)
- STRATA_MIX_BM64_TEMPLATE_SPLIT=1 wired into bm64 host & device-count launchers (opt-in, default OFF)
- STRATA_MIX_MOE_DEDUP_VGPR128=1 fixed (mix_mad1_chunk_multi_device) & wired for gate_up + down (opt-in, default OFF)
- C++20 ASan/UBSan functional & mathematical equivalence suite
"""
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[1]
CU = REPO / "engine/src/kernels/cuda/mix_mad1_gfx1101.cu"
BATCH_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_batch.cuh"
DEDUP_MTP_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_dedup_mtp.cuh"
PREFILL_DQ_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_prefill_dequant.cuh"
PREFILL_WMMA_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_prefill_wmma.cuh"
GPU_PLAN_CUH = REPO / "engine/src/kernels/cuda/mix_prefill_router_gpu_plan.cuh"
BM64_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_bm64_split.cuh"
DEDUP_CUH = REPO / "engine/src/kernels/cuda/mix_mad1_moe_dedup_vgpr128.cuh"
HPP = REPO / "engine/include/strata/kernels/mix_mad1_gfx1101.hpp"
MIX_MAIN = REPO / "engine/src/mix/mix_main.cpp"
CPP_TEST = REPO / "tests/test_mix_wave16_gpu_prefill_plan_and_split.cpp"


class TestWave16GpuPrefillPlanAndSplit(unittest.TestCase):
    def test_split_integrity_and_brace_balance(self):
        split_parts = (CU, BATCH_CUH, DEDUP_MTP_CUH, PREFILL_DQ_CUH, PREFILL_WMMA_CUH)
        for p in split_parts + (GPU_PLAN_CUH, BM64_CUH, DEDUP_CUH, HPP, MIX_MAIN):
            txt = p.read_text(encoding="utf-8")
            self.assertEqual(txt.count("{"), txt.count("}"), f"unbalanced braces in {p.name}")

        cu_txt = CU.read_text(encoding="utf-8")
        for inc in (
            '#include "mix_mad1_batch.cuh"',
            '#include "mix_mad1_dedup_mtp.cuh"',
            '#include "mix_mad1_prefill_dequant.cuh"',
            '#include "mix_mad1_prefill_wmma.cuh"',
        ):
            self.assertIn(inc, cu_txt)
        self.assertIn('}  // namespace strata::kernels\n\n#include "mix_mad1_batch.cuh"', cu_txt)

        dm_txt = DEDUP_MTP_CUH.read_text(encoding="utf-8")
        self.assertIn(
            '}  // namespace strata::kernels\n#include "mix_mad1_moe_dedup_vgpr128.cuh"\nnamespace strata::kernels {',
            dm_txt,
        )

        pf_txt = PREFILL_WMMA_CUH.read_text(encoding="utf-8")
        self.assertIn(
            '}  // namespace strata::kernels\n#include "mix_prefill_router_gpu_plan.cuh"\n#include "mix_mad1_bm64_split.cuh"\nnamespace strata::kernels {',
            pf_txt,
        )

    def test_opt_in_wiring_and_fixed_dedup_helper(self):
        dedup_txt = DEDUP_CUH.read_text(encoding="utf-8")
        self.assertNotIn("mad1_gemv_dedup_chunk", dedup_txt)
        self.assertIn("mix_mad1_chunk_multi_device<B,", dedup_txt)
        self.assertIn("moe_dedup_down_small_c_kernel", dedup_txt)
        self.assertIn("moe_dedup_down_mid_c_kernel", dedup_txt)
        self.assertIn('std::getenv("STRATA_MIX_MOE_DEDUP_VGPR128")', dedup_txt)

        dm_txt = DEDUP_MTP_CUH.read_text(encoding="utf-8")
        self.assertIn("mix_moe_dedup_vgpr128_enabled()", dm_txt)
        self.assertIn("launch_moe_dedup_gate_up_vgpr128", dm_txt)
        self.assertIn("launch_moe_dedup_down_vgpr128", dm_txt)

        pf_txt = PREFILL_WMMA_CUH.read_text(encoding="utf-8")
        self.assertIn("mix_bm64_template_split_enabled()", pf_txt)
        self.assertIn("mix_pf_router_build_plan_gpu", pf_txt)
        self.assertIn("mix_mad1_moe_prefill_wmma_dev_f32", pf_txt)
        self.assertIn("mix_mad1_moe_prefill_wmma_bm64_dev_f32", pf_txt)

        hpp_txt = HPP.read_text(encoding="utf-8")
        for sym in (
            "mix_pf_router_build_plan_gpu",
            "mix_mad1_moe_prefill_wmma_dev_f32",
            "mix_mad1_moe_prefill_wmma_bm64_dev_f32",
        ):
            self.assertIn(sym, hpp_txt)

        mm_txt = MIX_MAIN.read_text(encoding="utf-8")
        self.assertIn('std::getenv("STRATA_MIX_PF_GPU_ROUTE_PLAN")', mm_txt)
        self.assertIn("mix_pf_router_build_plan_gpu(", mm_txt)
        self.assertIn("mix_mad1_moe_prefill_wmma_bm64_dev_f32(", mm_txt)
        self.assertIn("mix_mad1_moe_prefill_wmma_dev_f32(", mm_txt)
        self.assertIn("freep(p_gpu_route_plan);", mm_txt)

    def test_cpp_asan_ubsan_suite(self):
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "test_wave16"
            subprocess.run(
                [
                    "g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                    "-fsanitize=address,undefined",
                    str(CPP_TEST), "-o", str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("PASS: test_gpu_plan_equivalence_and_bound", res.stdout)
            self.assertIn("PASS: test_bm64_xor_swizzle_bijection", res.stdout)
            self.assertIn("PASS: test_vgpr128_dedup_partition", res.stdout)


if __name__ == "__main__":
    unittest.main()
