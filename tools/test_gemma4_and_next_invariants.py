#!/usr/bin/env python3
"""Comprehensive invariant test suite for Gemma 4 (4 HQ models @ native max ctx) + Gemma-Next."""
import re
import unittest
from pathlib import Path

import strata_gemma4_profile as prof

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestFourHQModelsDualOsZeroSsd(unittest.TestCase):
    def test_26b_a4b_hq_256k_both_os(self) -> None:
        for quant in ("q8_0", "ud-q6-k-xl"):
            for plat, (cap, _, ram_cap) in prof.PLATFORM_CAPS.items():
                r = prof.plan_rx7800xt("26b-a4b", quant, 262144, "q8_0", platform=plat, compact_kv=True)
                self.assertEqual(r["mode"], "MOE_HYBRID_ZERO_SSD")
                self.assertTrue(r["zero_ssd_ok"], r)
                self.assertLessEqual(r["vram_used_gib"], cap)
                self.assertLessEqual(r["ram_used_gib"], ram_cap)
                self.assertGreaterEqual(r["n_cpu_moe"], 15)
                self.assertIn("GGML_CUDA_DISABLE_GRAPHS=1", r["launch_cmd"])
                self.assertIn("GGML_CUDA_DISABLE_GRAPHS", r["launch_ps1"])

    def test_12b_unified_256k_compact_kv_boundary(self) -> None:
        r_lin = prof.plan_rx7800xt("12b-unified", "q8_0", 262144, "q8_0", platform="linux-rocm10.2", compact_kv=True)
        self.assertEqual(r_lin["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertLessEqual(r_lin["vram_used_gib"], 15.50)

        r_win_no_mtp = prof.plan_rx7800xt("12b-unified", "q8_0", 262144, "q8_0", platform="win11", compact_kv=True, use_mtp=False)
        self.assertEqual(r_win_no_mtp["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertLessEqual(r_win_no_mtp["vram_used_gib"], 14.50)

        r_win_q6_f16 = prof.plan_rx7800xt("12b-unified", "ud-q6-k-xl", 262144, "fp16", platform="win11", compact_kv=True, use_mtp=True)
        self.assertEqual(r_win_q6_f16["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertLessEqual(r_win_q6_f16["vram_used_gib"], 14.50)

    def test_e4b_and_e2b_hq_128k_full_vram_both_os(self) -> None:
        for plat, (cap, _, _) in prof.PLATFORM_CAPS.items():
            r_e4b = prof.plan_rx7800xt("e4b", "ud-q8-k-xl", 131072, "fp16", platform=plat)
            self.assertEqual(r_e4b["mode"], "100%_VRAM_ALL_RESIDENT")
            self.assertLessEqual(r_e4b["vram_used_gib"], cap)

            r_e2b = prof.plan_rx7800xt("e2b", "bf16", 131072, "fp16", platform=plat)
            self.assertEqual(r_e2b["mode"], "100%_VRAM_ALL_RESIDENT")
            self.assertLessEqual(r_e2b["vram_used_gib"], cap)


class TestGemmaNextHybridSchema(unittest.TestCase):
    def test_linear_state_o1_with_context(self) -> None:
        r32 = prof.plan_rx7800xt("gemma5-preview", "ud-q6-k-xl", 32768, "q8_0", platform="linux-rocm10.2", compact_kv=True)
        r256 = prof.plan_rx7800xt("gemma5-preview", "ud-q6-k-xl", 262144, "q8_0", platform="linux-rocm10.2", compact_kv=True)
        self.assertGreater(r32["kv_breakdown"]["linear_state_gib"], 0.0)
        self.assertEqual(r32["kv_breakdown"]["linear_state_gib"], r256["kv_breakdown"]["linear_state_gib"])
        self.assertTrue(r256["zero_ssd_ok"])


class TestStaticRepoDefaultOffInvariants(unittest.TestCase):
    def test_all_gemma4_flags_zeroed_in_serve_baseline(self) -> None:
        headers = list((REPO_ROOT / "engine/include/strata/kernels").glob("gemma4_*.hpp"))
        flags = set()
        for h in headers:
            flags.update(re.findall(r'"(STRATA_GEMMA4_[A-Z0-9_]+)"', h.read_text()))
        self.assertGreaterEqual(len(flags), 7)
        serve_sh = (REPO_ROOT / "tools/SERVE-GEMMA4-RX7800XT-LINUX.sh").read_text()
        for f in sorted(flags):
            self.assertIn(f"{f}=0", serve_sh, f"Missing {f}=0 in SERVE baseline preset")


if __name__ == "__main__":
    unittest.main()
