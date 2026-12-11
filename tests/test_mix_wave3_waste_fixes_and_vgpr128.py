"""Wave 3 tests: q4_gdn.cu waste-elimination fixes, moe_dedup <=128 VGPR split, and C++17 zero-waste helpers."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
Q4_GDN_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_gdn.cu"
MOE_DEDUP_CUH = (
    REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "mix_mad1_moe_dedup_vgpr128.cuh"
)
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave3_waste_fixes_and_vgpr128.cpp"


class TestWave3WasteFixesAndVgpr128(unittest.TestCase):
    def test_q4_gdn_cu_single_pass_tail_and_state_only_commit_contract(self) -> None:
        src = Q4_GDN_CU.read_text(encoding="utf-8")
        # 1. Single-pass tail recurrence by default (with legacy A/B kill-switch)
        self.assertIn('env_int("STRATA_Q4_GDN_LEGACY_DOUBLE_TAIL", 0)', src)
        self.assertIn("if (legacy_double_tail)", src)
        # 2. State-only commit (t_out_begin = n / vb.n) & skip unused vb.z D2D copy
        self.assertIn('env_int("STRATA_Q4_GDN_COMMIT_STATE_ONLY", 1)', src)
        self.assertIn("if (!commit_state_only)", src)
        self.assertIn("commit_state_only ? n : 0", src)
        self.assertIn("commit_state_only ? vb.n : 0", src)

    def test_moe_dedup_vgpr128_split_contract(self) -> None:
        src = MOE_DEDUP_CUH.read_text(encoding="utf-8")
        self.assertIn("STRATA_MIX_MOE_DEDUP_VGPR128", src)
        self.assertIn("union MoeDedupSharedUnion", src)
        self.assertIn("moe_dedup_gate_up_small_c_kernel", src)
        self.assertIn("moe_dedup_gate_up_mid_c_kernel", src)
        self.assertIn("__launch_bounds__(128, 4)", src)

    def test_cpp17_wave3_zero_waste_helpers_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave3"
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
