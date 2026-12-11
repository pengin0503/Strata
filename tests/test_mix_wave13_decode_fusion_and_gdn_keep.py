# SPDX-FileCopyrightText: 2026 Strata RX 7800 XT contributors
# SPDX-License-Identifier: 0BSD AND LGPL-3.0-or-later

import os
import pathlib
import subprocess
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
MIX_MAIN = REPO_ROOT / "engine" / "src" / "mix" / "mix_main.cpp"
Q4_GDN_HPP = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_gdn.hpp"
Q4_GDN_CU = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_gdn.cu"
Q4_MIXERS_FN = REPO_ROOT / "engine" / "src" / "q4lite" / "q4_mixers_fn.cu"
MIX_AUTO_SAM = REPO_ROOT / "engine" / "src" / "mix" / "mix_auto_sam.hpp"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave13_decode_fusion_and_gdn_keep.cpp"


class TestMixWave13DecodeFusionAndGdnKeep(unittest.TestCase):
    def test_wave13a_fusion_flags_hoisted_and_n1_decode_fused(self):
        src = MIX_MAIN.read_text(encoding="utf-8")
        self.assertIn('#include "strata/kernels/fused_gdn.hpp"', src)

        # Fusion flags must be parsed outside if (enable_spec)
        init_idx = src.index("if (enable_spec) {\n            alloc_f(&d_down_tmp")
        end_spec_idx = src.index("}", init_idx)
        spec_block = src[init_idx:end_spec_idx]
        self.assertNotIn("STRATA_MIX_PF_FUSE", spec_block)
        self.assertNotIn("STRATA_MIX_FUSE_DENSE_PROJ", spec_block)
        self.assertNotIn("STRATA_MIX_MICRO_FUSE", spec_block)

        after_spec = src[end_spec_idx : end_spec_idx + 900]
        self.assertIn("STRATA_MIX_FUSE_DENSE_PROJ", after_spec)
        self.assertIn("STRATA_MIX_MICRO_FUSE", after_spec)
        self.assertIn("STRATA_MIX_PF_FUSE", after_spec)

        # enqueue_40l_body must wire all 4 fused kernels for N=1 decode
        body_start = src.index("void enqueue_40l_body(")
        body_end = src.index("int step(int32_t token_id", body_start)
        body = src[body_start:body_end]
        self.assertIn("mix_mad1_gemv_pair_batch_f32(", body)
        self.assertIn("mix_mad1_gemv_triple_batch_f32(", body)
        self.assertIn("mix_gdn_ab_gates_batch_f32(", body)
        self.assertIn("fused_gdn_conv_l2(", body)
        self.assertIn("fused_gdn_step_norm(", body)
        self.assertIn("mix_swiglu_fwht128_batch_f32(", body)

    def test_wave13a_coalesced_spec_verify_d2h(self):
        src = MIX_MAIN.read_text(encoding="utf-8")
        self.assertIn("int32_t* d_spec_out = nullptr;", src)
        self.assertIn("int32_t* h_spec_out_pinned = nullptr;", src)
        self.assertIn("d_argmax = d_spec_out;", src)
        self.assertIn("d_keep = d_spec_out + kMaxN;", src)
        self.assertIn("h_argmax_pinned = h_spec_out_pinned;", src)
        self.assertIn("h_keep_pinned = h_spec_out_pinned + kMaxN;", src)

        vstart = src.index("void verify_step(")
        vend = src.index("void enqueue_40l_body(", vstart)
        vbody = src[vstart:vend]
        self.assertIn("hipMemcpyAsync(h_spec_out_pinned, d_spec_out,", vbody)
        self.assertNotIn('"keep D2H"', vbody)
        self.assertNotIn('"am D2H"', vbody)

    def test_wave13a_track14_logits_stream_async_pinned_dma(self):
        src = MIX_MAIN.read_text(encoding="utf-8")
        self.assertIn("struct ScopedHostPin", src)
        self.assertIn("hipHostRegister(ptr, bytes, hipHostRegisterDefault)", src)
        self.assertIn("hipHostUnregister(ptr)", src)
        self.assertIn("hipMemcpyAsync(track14_h_logits.data(), rt.d_logits,", src)
        self.assertNotIn("hipMemcpy(track14_h_logits.data(), rt.d_logits,", src)

    def test_wave13b_gdn_commit_single_write_keep(self):
        hpp = Q4_GDN_HPP.read_text(encoding="utf-8")
        cu = Q4_GDN_CU.read_text(encoding="utf-8")
        mixers = Q4_MIXERS_FN.read_text(encoding="utf-8")

        self.assertIn("bool write_keep = true);", hpp)
        self.assertIn("if (write_keep) set_keep(sc, n_keep, stream);", cu)

        rb_start = mixers.index("bool rollback(int pos0, int n_keep, std::string& err) override")
        rb_end = mixers.index("size_t state_bytes() const override", rb_start)
        rb_block = mixers[rb_start:rb_end]
        self.assertEqual(rb_block.count("bool gdn_keep_written = false;"), 2)
        self.assertEqual(rb_block.count("/*write_keep=*/!gdn_keep_written"), 2)
        self.assertEqual(rb_block.count("if (n_keep > 0) gdn_keep_written = true;"), 2)

    def test_wave13c_autosam_reserve_and_hp_cache(self):
        src = MIX_AUTO_SAM.read_text(encoding="utf-8")
        self.assertEqual(
            src.count("hist_.reserve(std::min(kMaxHistory, hist_.size() + n));"), 2
        )
        self.assertIn("const int32_t* const hp = hist_.data();", src)

    def test_wave13_cpp_behavioral_suite_asan_ubsan(self):
        with tempfile.TemporaryDirectory() as td:
            bin_path = os.path.join(td, "test_wave13")
            cmd = [
                "g++",
                "-std=c++20",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-fsanitize=address,undefined",
                f"-I{REPO_ROOT / 'engine' / 'src' / 'mix'}",
                str(CPP_TEST),
                "-o",
                bin_path,
            ]
            subprocess.run(cmd, check=True)
            res = subprocess.run([bin_path], check=True, capture_output=True, text=True)
            self.assertIn("PASS: test_mix_wave13_decode_fusion_and_gdn_keep", res.stdout)


if __name__ == "__main__":
    unittest.main()
