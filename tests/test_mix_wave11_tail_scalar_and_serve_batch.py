import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestMixWave11TailScalarAndServeBatch(unittest.TestCase):
    def test_cpp_wave11_parity(self):
        src = ROOT / "tests" / "test_mix_wave11_tail_scalar_and_serve_batch.cpp"
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "wave11_test"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    str(src),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("[PASS] qsa_tail_preserve_parity", res.stdout)
            self.assertIn("[PASS] nt_buf_reuse_parity", res.stdout)
            self.assertIn("[PASS] serve_batch_zero_copy_admission", res.stdout)

    def test_q4_attn_tail_preserve_contract(self):
        hpp = (ROOT / "engine" / "src" / "q4lite" / "q4_attn.hpp").read_text(encoding="utf-8")
        cu = (ROOT / "engine" / "src" / "q4lite" / "q4_attn.cu").read_text(encoding="utf-8")
        mixers = (ROOT / "engine" / "src" / "q4lite" / "q4_mixers_fn.cu").read_text(encoding="utf-8")
        mtp = (ROOT / "engine" / "src" / "q4lite" / "q4_mtp.cu").read_text(encoding="utf-8")
        mix_main = (ROOT / "engine" / "src" / "mix" / "mix_main.cpp").read_text(encoding="utf-8")

        self.assertIn("bool preserve_tail = false", hpp)
        self.assertIn("bool tail_preserved = false", hpp)
        self.assertIn("STRATA_Q4_ATTN_TAIL_LEGACY_COPY", cu)
        self.assertIn("use_scratch_tail ? vb.tail_save : st.ix_tail", cu)
        self.assertIn("if (!tail_preserved || attn_tail_legacy_copy_enabled())", cu)
        self.assertIn("if (attn_tail_legacy_copy_enabled())", cu)

        # Callers passing preserve_tail / tail_preserved on verify+commit pairs
        self.assertGreaterEqual(mixers.count("/*preserve_tail=*/true"), 2)
        self.assertGreaterEqual(mixers.count("/*tail_preserved=*/true"), 2)
        self.assertIn("/*preserve_tail=*/is_commit", mtp)
        self.assertIn("/*tail_preserved=*/true", mtp)
        self.assertIn("/*preserve_tail=*/true", mix_main)
        self.assertIn("/*tail_preserved=*/true", mix_main)

    def test_spec_nt_buf_and_scalar_p0_contract(self):
        mtp_hpp = (ROOT / "engine" / "src" / "q4lite" / "q4_mtp.hpp").read_text(encoding="utf-8")
        mtp_cu = (ROOT / "engine" / "src" / "q4lite" / "q4_mtp.cu").read_text(encoding="utf-8")
        spec_hpp = (ROOT / "engine" / "src" / "q4lite" / "q4_spec.hpp").read_text(encoding="utf-8")
        spec_cu = (ROOT / "engine" / "src" / "q4lite" / "q4_spec.cu").read_text(encoding="utf-8")
        eng_cu = (ROOT / "engine" / "src" / "q4lite" / "q4_engine.cu").read_text(encoding="utf-8")

        self.assertIn("std::vector<int> nt_buf_;", mtp_hpp)
        self.assertNotIn("std::vector<int> nt(n);", mtp_cu)
        self.assertGreaterEqual(mtp_cu.count("nt_buf_.resize("), 2)

        self.assertIn("void write_scalar_i32(int* dst, int val, cudaStream_t s);", spec_hpp)
        self.assertIn("write_scalar_i32_kernel<<<1, 1, 0, s>>>(dst, val);", spec_cu)
        self.assertIn("gpu::write_scalar_i32(I.d_p0, pos_, s);", eng_cu)

    def test_mix_main_cached_getenv_and_serve_batch_zero_copy_contract(self):
        mix_main = (ROOT / "engine" / "src" / "mix" / "mix_main.cpp").read_text(encoding="utf-8")
        serve_batch = (ROOT / "engine" / "src" / "q4lite" / "q4_serve_batch.hpp").read_text(encoding="utf-8")

        # Cached static const env flags inside prefill_chunks
        for sym in (
            "static const bool env_dyn_ubatch",
            "static const size_t cap_mib",
            "static const bool use_pf_combine",
            "static const bool use_pf_async_ple",
            "static const bool use_wmma_64x32",
            "static const bool use_pf_hc_fuse",
            "static const bool use_pf_wmma_v2",
            "static const bool use_pf_wmma_router",
        ):
            self.assertIn(sym, mix_main)

        # Zero-copy batch serve contracts
        self.assertIn("std::vector<int> rows, ids, am, jk, jn, jw, jids, order;", serve_batch)
        self.assertNotIn("std::vector<int> order(adm.begin(), adm.end());", serve_batch)
        self.assertIn("order.assign(adm.begin(), adm.end());", serve_batch)
        self.assertNotIn("s.lg.assign(row, row + V);", serve_batch)
        self.assertIn("finish_admission(k, false, row);", serve_batch)
        self.assertNotIn("am.assign(B, -1);", serve_batch)
        self.assertIn("am.resize(B);", serve_batch)
        self.assertIn("s.q = std::move(q);", serve_batch)


if __name__ == "__main__":
    unittest.main()
