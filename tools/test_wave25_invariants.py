#!/usr/bin/env python3
"""Wave 25+ structural and mathematical invariant tests for pengin0503/Strata (rx7800xt-opt)."""

import json
import math
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave25Invariants(unittest.TestCase):
    def test_dflash2_qwen4_parity_fixes_present(self):
        cu = (REPO_ROOT / "engine/src/kernels/cuda/dflash2.cu").read_text(encoding="utf-8")
        self.assertIn("(k - nctx) * nkv + kvh", cu)
        self.assertGreaterEqual(cu.count("(k - nctx) * nkv + kvh"), 2)

        cpp = (REPO_ROOT / "engine/src/core/dflash2.cpp").read_text(encoding="utf-8")
        self.assertIn("const int dyn_cols = 4 * (N_ / group_);", cpp)
        self.assertIn("const int dyn_half = dyn_cols / 2;", cpp)
        self.assertNotIn("df2_conv_quant(xn_, dyn_, 640,", cpp)
        self.assertNotIn("df2_conv_rms_quant(o_, dyn_ + 320, 640,", cpp)

        tap_hdr = (REPO_ROOT / "engine/include/strata/core/tap_plan.hpp").read_text(encoding="utf-8")
        self.assertIn("BlockInput", tap_hdr)
        self.assertIn("parse_style", tap_hdr)

        conv = (REPO_ROOT / "tools/q4_dflash2_convert.py").read_text(encoding="utf-8")
        self.assertIn('or "base_kernel" in name', conv)
        self.assertNotIn('or "conv" in name', conv)

        bench = (REPO_ROOT / "bench-results/run_wave24_dflash2.py").read_text(encoding="utf-8")
        self.assertIn("--draft-tap", bench)
        self.assertIn("block-input", bench)

    def test_wave32_gemv_and_rdna3_kernels_opt_in_and_guarded(self):
        bf16 = (REPO_ROOT / "engine/src/kernels/cuda/native_bf16.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_MMVF_WAVE", bf16)
        self.assertIn("STRATA_HIP_GFX906", bf16)

        mmvq = (REPO_ROOT / "engine/src/kernels/cuda/native_mmvq.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_Q8_WAVE", mmvq)
        self.assertIn("STRATA_HIP_GFX906", mmvq)

        attn = (REPO_ROOT / "engine/src/kernels/cuda/qsa_decode_attn.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_ATTN_RDNA3_DPP", attn)
        self.assertIn("attn_chunk_kernel_pre75<M, 4, true>", attn)

        kvq8 = (REPO_ROOT / "engine/src/kernels/cuda/kv_q8.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_KV_Q8_RDNA3_WIDE", kvq8)

        dp4a = (REPO_ROOT / "engine/src/kernels/hip/hip_unsloth_dp4a.cu").read_text(encoding="utf-8")
        self.assertIn("STRATA_DP4A_R2", dp4a)
        self.assertIn("STRATA_DP4A_K_USE_DSY", dp4a)

    def test_wave32_butterfly_reduction_math(self):
        for k in (32, 64, 96, 256, 288, 2048):
            x = [math.sin(i * 0.13) for i in range(k)]
            w = [math.cos(i * 0.07) for i in range(k)]
            lanes = [0.0] * 32
            for i in range(k):
                lanes[i & 31] += x[i] * w[i]
            for off in (16, 8, 4, 2, 1):
                lanes = [lanes[i] + lanes[i ^ off] for i in range(32)]
            ref = sum(a * b for a, b in zip(x, w))
            self.assertLess(abs(lanes[0] - ref), 1e-11)

    def test_all_wave25_switches_registered_as_opt_in_off(self):
        reg = json.loads((REPO_ROOT / "terminal/data/settings-register.json").read_text(encoding="utf-8"))
        by_name = {s["name"]: s for s in reg["settings"]}
        required = [
            "STRATA_GFX1101_DECODE_BUNDLE",
            "STRATA_MMVF_WAVE",
            "STRATA_Q8_WAVE",
            "STRATA_ATTN_RDNA3_DPP",
            "STRATA_KV_Q8_RDNA3_WIDE",
            "STRATA_DP4A_R2",
            "STRATA_DP4A_K_USE_DSY",
            "STRATA_SAM_DRAFTER",
            "STRATA_SAM_MAX_TOKENS",
            "STRATA_ADAPTIVE_SPEC_LEN",
            "STRATA_PLE_HOT_CACHE_MB",
            "STRATA_PLE_HOT_SCAN_GUARD",
            "STRATA_Q4_27B_DAY0",
        ]
        for name in required:
            self.assertIn(name, by_name, f"Missing from settings-register.json: {name}")
            self.assertEqual(by_name[name]["status"], "opt-in")
            self.assertEqual(by_name[name]["default_state"], "off")

    def test_templates_omit_gpu_max_hw_queues_and_keep_prefill_8192(self):
        for rel in ("strata-qwen4-balanced.template.json", "strata-qwen4-27b-day0.template.json"):
            cfg = json.loads((REPO_ROOT / rel).read_text(encoding="utf-8"))
            self.assertNotIn("GPU_MAX_HW_QUEUES", cfg["env"], f"{rel} must not set GPU_MAX_HW_QUEUES")
            self.assertIn("--prefill", cfg["args"])
            idx = cfg["args"].index("--prefill")
            self.assertEqual(cfg["args"][idx + 1], "8192")

    def test_ple_hot_cache_hard_cap_and_default_off(self):
        ple = (REPO_ROOT / "engine/src/ngram/ple_reader.cpp").read_text(encoding="utf-8")
        self.assertIn("STRATA_PLE_HOT_CACHE_MB", ple)
        self.assertIn("mb > 512 ? 512 : mb", ple)
        self.assertIn("STRATA_PLE_HOT_SCAN_GUARD", ple)


if __name__ == "__main__":
    unittest.main()
