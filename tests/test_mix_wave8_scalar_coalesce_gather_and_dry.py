import os
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestMixWave8ScalarCoalesceGatherAndDry(unittest.TestCase):
    def test_cpp_dry_parity_perf_and_gather(self):
        src = REPO_ROOT / "tests" / "test_mix_wave8_scalar_coalesce_gather_and_dry.cpp"
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "wave8_test"
            cmd = [
                "g++",
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                f"-I{REPO_ROOT}",
                str(src),
                "-o",
                str(exe),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"compile failed:\n{res.stderr}")
            run = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, msg=f"test failed:\n{run.stdout}\n{run.stderr}")
            self.assertIn("Wave 8 C++ tests PASS", run.stdout)

    def test_q4_spec_and_callers_wave8_contracts(self):
        spec_hpp = (REPO_ROOT / "engine/src/q4lite/q4_spec.hpp").read_text(encoding="utf-8")
        spec_cu = (REPO_ROOT / "engine/src/q4lite/q4_spec.cu").read_text(encoding="utf-8")
        mtp_cu = (REPO_ROOT / "engine/src/q4lite/q4_mtp.cu").read_text(encoding="utf-8")
        eng_cu = (REPO_ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        sampler_hpp = (REPO_ROOT / "engine/src/mix/mix_lossless_sampler.hpp").read_text(encoding="utf-8")

        # 1. q4_spec declarations & implementations
        for sym in ("spec_prime_init", "spec_commit_init", "gather_rows_f32"):
            self.assertIn(sym, spec_hpp)
            self.assertIn(sym, spec_cu)
        self.assertIn("gather_rows_f32_vec4_kernel", spec_cu)
        self.assertIn("GatherRowIdx32", spec_cu)

        # 2. q4_mtp.cu coalesced scalar init + kill-switch
        self.assertIn("gpu::spec_prime_init", mtp_cu)
        self.assertIn("STRATA_Q4_SPEC_SCALAR_LEGACY_H2D", mtp_cu)

        # 3. q4_engine.cu coalesced spec_commit_keep + zero-copy/batched f_final + kill-switches
        self.assertIn("gpu::spec_commit_init", eng_cu)
        self.assertIn("STRATA_Q4_SPEC_SCALAR_LEGACY_H2D", eng_cu)
        self.assertIn("gpu::gather_rows_f32", eng_cu)
        self.assertIn("STRATA_Q4_SEG_GATHER_LEGACY_COPY", eng_cu)

        # 4. mix_lossless_sampler.hpp has zero unordered_map / unordered_set
        self.assertNotIn("<unordered_map>", sampler_hpp)
        self.assertNotIn("<unordered_set>", sampler_hpp)
        self.assertNotIn("std::unordered_map", sampler_hpp)
        self.assertNotIn("std::unordered_set", sampler_hpp)


if __name__ == "__main__":
    unittest.main()
