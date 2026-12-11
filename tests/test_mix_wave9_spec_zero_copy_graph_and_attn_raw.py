import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


class TestMixWave9SpecZeroCopyGraphAndAttnRaw(unittest.TestCase):
    def test_q4_mtp_zero_copy_spec_sampling_contract(self):
        src = (REPO_ROOT / "engine/src/q4lite/q4_mtp.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_Q4_SPEC_SAMPLE_LEGACY", src)
        self.assertIn("apply_pen_window(", src)
        self.assertIn("make_dist_inplace(", src)
        self.assertIn("make_dist_from_logits(", src)
        self.assertIn("float thresh = val[K - 1];", src)
        self.assertIn("if (phase.enabled && !legacy_spec_sample)", src)
        self.assertIn("phase.observe_token(next_tok);", src)
        # Ensure STRATA_Q4_LOGITS_FILTER_GPU is cached via static const bool
        self.assertIn("static const bool lf_env_on", src)

    def test_q4_engine_graph_segment_zero_alloc_contract(self):
        src = (REPO_ROOT / "engine/src/q4lite/q4_engine.cu").read_text(encoding="utf-8")
        self.assertNotIn("std::vector<int> layers_here;", src)
        self.assertIn("int il_end = il0;", src)
        self.assertIn("for (int l = il0; l <= il_end; ++l)", src)
        self.assertIn("if (stop_attn < 0 && il_end + 1 == c.n_layers) f_final(st);", src)

    def test_q4_attn_direct_vb_raw_contract(self):
        src = (REPO_ROOT / "engine/src/q4lite/q4_attn.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_Q4_ATTN_RAW_LEGACY_COPY", src)
        self.assertIn("float* const raw_dst = direct_raw ? vb->raw : sc.raw;", src)
        self.assertIn("float* const raw_dst = direct_raw ? vb.raw : sc.raw;", src)
        self.assertIn("split_idx_kernel<<<(unsigned) (((size_t) N * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, raw_dst, N, qw, s.ixd);", src)
        self.assertIn("split_idx_kernel<<<(unsigned) (((size_t) n * (qw + s.ixd) + 255) / 256), 256, 0, stream>>>(idx_qk, sc.qi, raw_dst, n, qw, s.ixd);", src)

    def test_cpp_wave9_parity_and_bench(self):
        cxx = shutil.which("g++") or shutil.which("clang++")
        if not cxx:
            self.skipTest("No C++ compiler available")
        cpp_src = REPO_ROOT / "tests/test_mix_wave9_spec_zero_copy_graph_and_attn_raw.cpp"
        with tempfile.TemporaryDirectory() as tmpdir:
            exe = pathlib.Path(tmpdir) / ("wave9_test.exe" if os.name == "nt" else "wave9_test")
            cmd = [
                cxx,
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                f"-I{REPO_ROOT / 'engine/include'}",
                str(cpp_src),
                "-o",
                str(exe),
            ]
            if sys.platform.startswith("linux"):
                cmd.insert(3, "-fsanitize=address,undefined")
            res_build = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual(res_build.returncode, 0, f"Build failed:\n{res_build.stderr}")
            res_run = subprocess.run([str(exe)], capture_output=True, text=True, encoding="utf-8", errors="replace")
            self.assertEqual(res_run.returncode, 0, f"Run failed:\n{res_run.stdout}\n{res_run.stderr}")
            self.assertIn("[PASS] test_spec_zero_copy_parity", res_run.stdout)
            self.assertIn("[PASS] test_incremental_phase_sampling_parity", res_run.stdout)
            self.assertIn("[PASS] test_graph_segment_range_parity", res_run.stdout)


if __name__ == "__main__":
    unittest.main()
