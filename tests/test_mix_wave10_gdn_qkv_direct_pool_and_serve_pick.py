import pathlib
import subprocess
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]


class TestMixWave10GdnQkvDirectPoolAndServePick(unittest.TestCase):
    def test_cpp_wave10_parity_and_pool(self):
        src = ROOT / "tests" / "test_mix_wave10_gdn_qkv_direct_pool_and_serve_pick.cpp"
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "wave10_test"
            subprocess.run(
                [
                    "g++",
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    "-pthread",
                    str(src),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("[PASS] pick_parity", res.stdout)
            self.assertIn("[PASS] zero_alloc_pool", res.stdout)
            self.assertIn("[PASS] gdn_qkv_direct_guard", res.stdout)

    def test_q4_gdn_direct_qkv_contract(self):
        text = (ROOT / "engine" / "src" / "q4lite" / "q4_gdn.cu").read_text()
        self.assertIn("if (qkv != vb.qkv)", text)
        self.assertIn("if (!commit_state_only && z != vb.z)", text)

    def test_q4_mixers_fn_direct_qkv_and_zero_alloc_pool_contract(self):
        text = (ROOT / "engine" / "src" / "q4lite" / "q4_mixers_fn.cu").read_text()
        self.assertGreaterEqual(text.count("STRATA_Q4_GDN_QKV_LEGACY_COPY"), 2)
        self.assertIn("gemv_dense(W.qkv, xr, N, qkv_dst, c.conv_dim(), s);", text)
        self.assertIn("gemv_dense(W.qkv, xr, n, qkv_dst, c.conv_dim(), s);", text)
        self.assertIn("gdn_verify(gs_, g.w, g.st, gsc_, g.vb, qkv_dst", text)
        # Zero-alloc worker pool contract
        self.assertIn("std::vector<std::string> werrs_;", text)
        self.assertIn("std::vector<char> wok_;", text)
        self.assertIn("void (*pjob_fn_)(void*, int) = nullptr;", text)
        self.assertNotIn("std::vector<std::string> errs(K);", text)
        self.assertNotIn("std::function<void(int)> pjob_;", text)

    def test_q4_serve_pick_contract(self):
        text = (ROOT / "engine" / "src" / "q4lite" / "q4_serve.hpp").read_text()
        self.assertIn("float best_v = lg[0];", text)
        self.assertIn("const int init_n = std::min(K, V);", text)
        self.assertIn("float thresh = val[K - 1];", text)


if __name__ == "__main__":
    unittest.main()
