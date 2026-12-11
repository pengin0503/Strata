"""Wave 6 tests: q4_attn coalescing, deferred NaN ballot, O(1) BucketRing & 16B JsonGrammarMask."""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ATTN_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_attn.cu"
SPEC_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_spec.cu"
DRAFTER_HPP = REPO_ROOT / "engine" / "src" / "mix" / "mix_composite_drafter.hpp"
GUARDS_HPP = REPO_ROOT / "engine" / "src" / "mix" / "mix_quality_guards.hpp"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave6_hotpath_trim_and_attn_coalesce.cpp"


class TestWave6HotpathTrimAndAttnCoalesce(unittest.TestCase):
    def test_q4_attn_and_spec_contracts(self) -> None:
        asrc = ATTN_CU.read_text(encoding="utf-8")
        self.assertIn("tail_sz + dead_sz + pooled_sz + 4", asrc)
        self.assertIn("bool steps_uploaded = false;", asrc)
        self.assertNotIn("std::vector<int32_t> nbid(N);", asrc)

        ssrc = SPEC_CU.read_text(encoding="utf-8")
        self.assertIn("__ballot_sync(0xffffffffu, has_nan)", ssrc)

    def test_cpu_hotpath_ring_and_bitset_contracts(self) -> None:
        dsrc = DRAFTER_HPP.read_text(encoding="utf-8")
        self.assertIn("struct BucketRing", dsrc)
        self.assertNotIn("bucket.erase(bucket.begin())", dsrc)

        qsrc = GUARDS_HPP.read_text(encoding="utf-8")
        self.assertIn("uint64_t stack_bits = 0;", qsrc)

    def test_cpp17_wave6_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave6"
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
