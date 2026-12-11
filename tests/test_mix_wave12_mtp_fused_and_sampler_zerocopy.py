#!/usr/bin/env python3
"""Wave 12 regression & behavioral tests:
1. MixMtpDrafter: fused MoE (n==1) via STRATA_MTP_MOE_FUSED / STRATA_DECODE_MEGA_FUSE,
   conditional d_Rsel copy (want_next only), and zero-copy d_R in ref_graph/ref_nohead_graph
   with STRATA_MTP_LEGACY_R_COPY kill-switch.
2. Q4Mtp: fused MoE (n==1) via STRATA_Q4_FUSED / STRATA_DECODE_MEGA_FUSE + zeroed moe_ctr.
3. mix_main.cpp: hoisted track14_h_logits & incremental track14_history in non-spec loop.
4. mix_lossless_sampler.hpp: thread_local scratch reuse for seen, logits_copy, probs_d.
5. C++ behavioral test compiled with ASan/UBSan.
"""

import pathlib
import subprocess
import tempfile
import unittest

REPO = pathlib.Path(__file__).resolve().parent.parent


class TestWave12MtpFusedAndSamplerZeroCopy(unittest.TestCase):
    def test_mix_mtp_drafter_wave12_wiring(self):
        src = (REPO / "engine/src/mix/mix_mtp_drafter.hpp").read_text(encoding="utf-8")
        # 12a-1: fused MoE at n == 1 with zeroed d_moe_ctr and resolve_fusion_flag
        self.assertIn('#include "strata/core/format_agnostic_opt.hpp"', src)
        self.assertIn('resolve_fusion_flag("STRATA_MTP_MOE_FUSED"', src)
        self.assertIn("d_moe_ctr = static_cast<int*>(take(32 * sizeof(int)))", src)
        self.assertIn("hipMemsetAsync(d_moe_ctr, 0, 32 * sizeof(int), stream)", src)
        self.assertIn("moe_experts_fused_ok(kTopK, kD, kIMoe)", src)
        self.assertIn("moe_experts_fused(", src)

        # 12a-2: d_Rsel copy guarded inside if (want_next)
        idx_want = src.index("if (want_next) {")
        idx_rsel = src.index('"mtp Rsel"')
        self.assertGreater(idx_rsel, idx_want, "d_Rsel D2D copy must be inside if (want_next)")

        # 12a-3: zero-copy d_R in ref_graph & ref_nohead_graph with legacy kill-switch
        self.assertIn('std::getenv("STRATA_MTP_LEGACY_R_COPY")', src)
        self.assertIn("const float* ref_R_ptr[kMaxN + 1] = {};", src)
        self.assertIn("const float* ref_nohead_R_ptr[kMaxN + 1] = {};", src)
        self.assertIn("ref_R_ptr[n] = d_R;", src)
        self.assertIn("ref_nohead_R_ptr[n] = d_R;", src)
        self.assertIn("d_R == ref_R_ptr[n]", src)
        self.assertIn("d_R == ref_nohead_R_ptr[n]", src)

    def test_q4_mtp_fused_moe_wiring(self):
        src = (REPO / "engine/src/q4lite/q4_mtp.cu").read_text(encoding="utf-8")
        self.assertIn('#include "strata/core/format_agnostic_opt.hpp"', src)
        self.assertIn("int* moe_ctr = nullptr;", src)
        self.assertIn('resolve_fusion_flag("STRATA_Q4_FUSED"', src)
        self.assertIn("gpu::moe_experts_fused_ok(c.top_k, c.D, c.I_moe)", src)
        self.assertIn("gpu::moe_experts_fused(sec4, d_experts, 0, ridx", src)
        self.assertIn("I.moe_ctr = static_cast<int*>(take(32 * sizeof(int)));", src)
        self.assertIn("cudaMemsetAsync(I.moe_ctr, 0, 32 * sizeof(int), I.s)", src)

    def test_mix_main_track14_hoisted_buffers(self):
        src = (REPO / "engine/src/mix/mix_main.cpp").read_text(encoding="utf-8")
        self.assertIn("std::vector<float> track14_h_logits;", src)
        self.assertIn("std::vector<int32_t> track14_history;", src)
        self.assertIn("if (use_track14_sampler) track14_history.push_back(next_tok);", src)
        # Ensure per-token O(L^2) history copy in the non-spec loop is gone
        self.assertNotIn("history.insert(history.end(), gen_ids.begin(), gen_ids.end());", src)

    def test_lossless_sampler_thread_local_scratch(self):
        src = (REPO / "engine/src/mix/mix_lossless_sampler.hpp").read_text(encoding="utf-8")
        self.assertIn("thread_local std::vector<int32_t> seen;", src)
        self.assertIn("thread_local std::vector<float> logits_copy;", src)
        self.assertIn("logits_copy.assign(raw_logits.begin(), raw_logits.end());", src)
        self.assertIn("thread_local std::vector<double> probs_d;", src)
        self.assertIn("probs_d.assign(candidates.size(), 0.0);", src)

    def test_cpp_behavioral_asan_ubsan(self):
        cpp = REPO / "tests/test_mix_wave12_mtp_fused_and_sampler_zerocopy.cpp"
        with tempfile.TemporaryDirectory() as td:
            exe = pathlib.Path(td) / "test_wave12"
            cmd = [
                "g++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
                "-fsanitize=address,undefined",
                f"-I{REPO / 'engine/src/mix'}",
                f"-I{REPO / 'engine/include'}",
                str(cpp), "-o", str(exe),
            ]
            subprocess.run(cmd, check=True)
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("PASS", res.stdout)


if __name__ == "__main__":
    unittest.main()
