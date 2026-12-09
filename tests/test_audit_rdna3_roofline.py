"""Unit tests for tools/audit_rdna3_roofline.py (RX 7800 XT / gfx1101)."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import audit_rdna3_roofline as ARR  # noqa: E402


class TestGfx1101HardwareAndIsaModels(unittest.TestCase):
    def test_hardware_constants(self) -> None:
        hw = ARR.GFX1101
        self.assertEqual(hw.arch, "gfx1101")
        self.assertEqual(hw.cu_count, 60)
        self.assertEqual(hw.wgp_count, 30)
        self.assertEqual(hw.wave_size, 32)
        self.assertEqual(hw.mall_bytes, 64 * 1024 * 1024)
        self.assertAlmostEqual(hw.peak_bw_gb_s, 624.0)
        self.assertAlmostEqual(hw.sustained_bw_gb_s, 510.0)
        self.assertAlmostEqual(hw.fp16_wmma_peak_tflops, 74.6)
        self.assertAlmostEqual(hw.ppt_watts, 212.0)
        self.assertEqual(hw.vgpr_occupancy_cliffs, (96, 120, 144, 192))

    def test_24_vgpr_occupancy_cliffs_and_lds_limit(self) -> None:
        # 96 VGPR -> 1536 // 96 = 16 waves/SIMD (100%)
        r96 = ARR.compute_vgpr_occupancy(96)
        self.assertEqual(r96.vgprs_allocated, 96)
        self.assertEqual(r96.active_waves_per_simd, 16)
        self.assertAlmostEqual(r96.occupancy_pct, 100.0)
        self.assertFalse(r96.spill_risk)

        # 97 VGPR crosses 96 cliff -> allocated 120 -> 12 waves/SIMD
        r97 = ARR.compute_vgpr_occupancy(97)
        self.assertEqual(r97.vgprs_allocated, 120)
        self.assertEqual(r97.active_waves_per_simd, 12)
        self.assertEqual(r97.crossed_cliffs, (96,))

        # 121 VGPR -> allocated 144 -> 10 waves/SIMD
        r121 = ARR.compute_vgpr_occupancy(121)
        self.assertEqual(r121.vgprs_allocated, 144)
        self.assertEqual(r121.active_waves_per_simd, 10)
        self.assertEqual(r121.crossed_cliffs, (96, 120))

        # 145 VGPR -> allocated 168 -> 9 waves/SIMD, spill_risk True (>128)
        r145 = ARR.compute_vgpr_occupancy(145)
        self.assertEqual(r145.vgprs_allocated, 168)
        self.assertEqual(r145.active_waves_per_simd, 9)
        self.assertTrue(r145.spill_risk)

        # 192 VGPR -> 1536 // 192 = 8 waves/SIMD (50%)
        r192 = ARR.compute_vgpr_occupancy(192)
        self.assertEqual(r192.vgprs_allocated, 192)
        self.assertEqual(r192.active_waves_per_simd, 8)

        # 32 KiB LDS with 256 threads (8 waves/WG): 2 WGs/CU -> 16 waves/CU -> 8 waves/SIMD
        r_lds = ARR.compute_vgpr_occupancy(64, lds_bytes_per_wg=32768, threads_per_wg=256)
        self.assertEqual(r_lds.limiter, "lds")
        self.assertEqual(r_lds.active_waves_per_simd, 8)

    def test_lds_bank_conflicts_mall_dlc_and_isa_primitives(self) -> None:
        raw_lds = ARR.estimate_lds_bank_conflict(128, xor_swizzled=False)
        swz_lds = ARR.estimate_lds_bank_conflict(128, xor_swizzled=True)
        self.assertEqual(raw_lds["bank_conflict_ways"], 32)
        self.assertEqual(swz_lds["bank_conflict_ways"], 1)
        self.assertAlmostEqual(swz_lds["effective_lds_efficiency"], 1.0)

        mall_no_dlc = ARR.model_mall_residency(56.6, 396.4, use_dlc_bypass=False)
        mall_dlc = ARR.model_mall_residency(56.6, 396.4, use_dlc_bypass=True)
        self.assertGreater(mall_dlc["hot_residency_pct"], mall_no_dlc["hot_residency_pct"])
        self.assertAlmostEqual(mall_dlc["hot_residency_pct"], 100.0)

        dpp = ARR.compare_wave32_dpp_vs_lds_reduction(2)
        self.assertGreater(dpp["cycle_speedup"], 2.0)
        self.assertEqual(dpp["dpp_lds_bytes"], 0)
        self.assertEqual(dpp["dpp_barriers"], 0)
        self.assertEqual(dpp["delta_kld"], 0.0)

        bole = ARR.model_specla_bole_rollback()
        self.assertGreaterEqual(bole["vram_freed_mib"], 110.0)
        self.assertGreaterEqual(bole["rollback_speedup_x"], 2.74)
        self.assertEqual(bole["delta_kld"], 0.0)

        udot8 = ARR.model_v_dot8_u32_u4_qsa(1.0)
        self.assertEqual(udot8["isa_instruction"], "v_dot8_u32_u4")
        self.assertAlmostEqual(udot8["latency_reduction_pct"], 32.2)
        self.assertAlmostEqual(udot8["optimized_qsa_ms"], 0.678, places=3)

        wmma = ARR.model_wmma_prefill_tiers()
        self.assertAlmostEqual(wmma["ceiling_212w_tok_s"], 11751.3, places=0)
        self.assertGreater(wmma["tiers"]["rmtile"]["tok_s"], wmma["tiers"]["baseline"]["tok_s"])
        self.assertGreater(
            wmma["tiers"]["persistent_grouped_wmma"]["tok_s"],
            wmma["tiers"]["rmtile"]["tok_s"],
        )


class TestQwen4RooflineAndCumulativeStack(unittest.TestCase):
    def test_context_normalization_and_traffic_scaling(self) -> None:
        self.assertEqual(ARR.normalize_ctx_k("32"), 32)
        self.assertEqual(ARR.normalize_ctx_k("256k"), 256)
        self.assertEqual(ARR.normalize_ctx_k(524288), 512)
        with self.assertRaises(ValueError):
            ARR.normalize_ctx_k("999")

        t32 = ARR.compute_decode_traffic_mb(32)
        t256 = ARR.compute_decode_traffic_mb(256)
        t512 = ARR.compute_decode_traffic_mb(512)
        self.assertAlmostEqual(t32["total_mb"], 2298.2, delta=0.5)
        self.assertAlmostEqual(t256["qsa_int8_blk4_indexer"], 83.9, delta=0.2)
        self.assertAlmostEqual(t512["qsa_int8_blk4_indexer"], 167.8, delta=0.3)
        self.assertLess(t32["total_mb"], t256["total_mb"])
        self.assertLess(t256["total_mb"], t512["total_mb"])

    def test_cumulative_a1_b8_stack_all_contexts(self) -> None:
        expected_steps = [
            "BASELINE",
            "A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8",
            "B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8",
        ]
        for ctx_k in (32, 256, 512):
            res = ARR.analyze_context_roofline(ctx_k)
            stack = res["cumulative_stack"]
            self.assertEqual([s["step"] for s in stack], expected_steps)

            # Verify non-decreasing progression and physical roofline bounds
            ja_ceil = res["ceilings"]["decode_mtp_ja_ceiling_tok_s"]
            code_ceil = res["ceilings"]["decode_mtp_code_ceiling_tok_s"]
            pf_ceil = res["ceilings"]["prefill_212w_wmma_ceiling_tok_s"]
            for prev, curr in zip(stack, stack[1:]):
                self.assertGreaterEqual(curr["decode_ja_tok_s"], prev["decode_ja_tok_s"])
                self.assertGreaterEqual(curr["decode_code_tok_s"], prev["decode_code_tok_s"])
                self.assertGreaterEqual(curr["prefill_tok_s"], prev["prefill_tok_s"])
                self.assertLessEqual(curr["decode_ja_tok_s"], ja_ceil)
                self.assertLessEqual(curr["decode_code_tok_s"], code_ceil)
                self.assertLessEqual(curr["prefill_tok_s"], pf_ceil)

            # B5 is explicitly cut (0% gain)
            b4 = next(s for s in stack if s["step"] == "B4")
            b5 = next(s for s in stack if s["step"] == "B5")
            self.assertEqual(b5["status"], "cut_or_deferred")
            self.assertEqual(b5["decode_ja_tok_s"], b4["decode_ja_tok_s"])
            self.assertEqual(b5["prefill_tok_s"], b4["prefill_tok_s"])

        # Physical monotonicity across context lengths: 32K > 256K > 512K
        r32 = ARR.analyze_context_roofline(32)["summary"]
        r256 = ARR.analyze_context_roofline(256)["summary"]
        r512 = ARR.analyze_context_roofline(512)["summary"]
        self.assertGreater(r32["final_decode_ja_tok_s"], r256["final_decode_ja_tok_s"])
        self.assertGreater(r256["final_decode_ja_tok_s"], r512["final_decode_ja_tok_s"])
        self.assertGreater(r32["final_decode_code_tok_s"], r256["final_decode_code_tok_s"])
        self.assertGreater(r256["final_decode_code_tok_s"], r512["final_decode_code_tok_s"])
        self.assertGreater(r32["final_prefill_tok_s"], r256["final_prefill_tok_s"])
        self.assertGreater(r256["final_prefill_tok_s"], r512["final_prefill_tok_s"])


class TestStaticHazardAuditor(unittest.TestCase):
    def test_detects_all_five_required_gfx1101_hazards(self) -> None:
        bad_src = """
        #define STRATA_KV_FP8 1
        #define STRATA_HIP_GRAPH 1
        __global__ void bad_kernel(const float* p) {
            __shared__ float unaligned_smem[256];
            float4 v = reinterpret_cast<float4*>(unaligned_smem)[0];
            float x = __builtin_nontemporal_load(p);
            // inline asm slc=1 misuse
            asm volatile("buffer_load_dwordx4 v[0:3], off, s[0:3], 0 slc=1");
            // vgprs: 144
            hipGraphLaunch(nullptr, nullptr);
        }
        """
        findings = ARR.audit_source_text(bad_src, filename="bad_kernel.cu")
        rules = {f.rule_id for f in findings}
        self.assertIn("GFX1101_STRATA_KV_FP8", rules)
        self.assertIn("GFX1101_NONTEMPORAL_SLC_MISUSE", rules)
        self.assertIn("GFX1101_SHARED_UNALIGNED_16B", rules)
        self.assertIn("GFX1101_HIP_GRAPH_MISENABLED", rules)

        # Separate check for inline metadata VGPR > 128 and NT_AMDGPU_METADATA YAML
        yaml_meta = """
        amdhsa.kernels:
          - .name: attn_chunk_kernel
            .vgpr_count: 256
            .vgpr_spill_count: 571
            .private_segment_fixed_size: 2048
          - .name: high_vgpr_no_spill
            .vgpr_count: 144
            .vgpr_spill_count: 0
          - .name: cliff_kernel
            .vgpr_count: 108
            .vgpr_spill_count: 0
          - .name: clean_kernel
            .vgpr_count: 88
            .vgpr_spill_count: 0
        """
        meta_findings = ARR.audit_source_text(yaml_meta, filename="attn.yaml")
        by_sym = {f.symbol: f for f in meta_findings}
        self.assertEqual(by_sym["attn_chunk_kernel"].rule_id, "GFX1101_VGPR_SPILL")
        self.assertEqual(by_sym["attn_chunk_kernel"].severity, "P0")
        self.assertEqual(by_sym["high_vgpr_no_spill"].rule_id, "GFX1101_VGPR_OVER_128")
        self.assertEqual(by_sym["high_vgpr_no_spill"].severity, "P0")
        self.assertEqual(by_sym["cliff_kernel"].rule_id, "GFX1101_VGPR_CLIFF_96")
        self.assertEqual(by_sym["cliff_kernel"].severity, "P1")
        self.assertNotIn("clean_kernel", by_sym)

    def test_clean_code_and_permitted_dlc_carveout_have_zero_false_positives(self) -> None:
        clean_src = """
        // STRATA_KV_FP8=1 in comment must be ignored
        /*
         * __builtin_nontemporal_load(p);
         * hipGraphLaunch(g, s);
         * __shared__ float commented_buf[64];
         */
        // Permitted MALL-only bypass on cold routed IQ3_XXS MoE weights (glc=0 slc=0 dlc=1)
        // STRATA_L2_PF=3 is non-volatile MALL-allocating
        __global__ void clean_kernel() {
            __shared__ __align__(16) float smem[256];
            alignas(16) __shared__ int idx[64];
            __shared__ STRATA_SHARED_ALIGN16 half hbuf[128];
            __shared__ float4 vec_buf[32];
            float4 v = reinterpret_cast<float4*>(smem)[0];
            asm volatile("buffer_load_b128 v[0:3], off, s[0:3], 0 dlc");
            (void)v; (void)idx; (void)hbuf; (void)vec_buf;
        }
        """
        findings = ARR.audit_source_text(clean_src, filename="clean_kernel.cu")
        self.assertEqual(findings, [])

    def test_extra_gfx1101_isa_hazards(self) -> None:
        src = """
        // cmake / hip hazards
        set(FLAGS "-mwavefrontsize64")
        STRATA_HC_Q8=1
        int x = __builtin_amdgcn_sdot8(a, b, c, false);
        asm volatile("global_load_lds v0, s[0:1]");
        """
        rules = {f.rule_id for f in ARR.audit_source_text(src, filename="isa_bad.cu")}
        self.assertIn("GFX1101_FORBIDDEN_WAVE64", rules)
        self.assertIn("GFX1101_FORBIDDEN_HC_Q8", rules)
        self.assertIn("GFX1101_FORBIDDEN_CDNA_SDOT8", rules)
        self.assertIn("GFX1101_NO_GLOBAL_LOAD_LDS", rules)


class TestCliExecution(unittest.TestCase):
    def test_cli_ctx_512_json_and_all(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = ARR.main(["--ctx", "512", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["hardware"]["arch"], "gfx1101")
        self.assertIn("512K", payload["contexts"])
        self.assertNotIn("32K", payload["contexts"])
        self.assertEqual(len(payload["contexts"]["512K"]["cumulative_stack"]), 17)

        buf_all = io.StringIO()
        with contextlib.redirect_stdout(buf_all):
            rc_all = ARR.main(["--ctx", "all", "--json"])
        self.assertEqual(rc_all, 0)
        payload_all = json.loads(buf_all.getvalue())
        self.assertEqual(sorted(payload_all["contexts"].keys()), ["256K", "32K", "512K"])

    def test_cli_audit_fail_on_and_human_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bad_file = Path(td) / "bad.cu"
            bad_file.write_text(
                "__shared__ float s[64];\nfloat4 x;\n#define STRATA_KV_FP8 1\n",
                encoding="utf-8",
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc_fail = ARR.main(["--ctx", "512", "--audit", str(bad_file), "--fail-on", "P0", "--json"])
            self.assertEqual(rc_fail, 1)
            rep = json.loads(buf.getvalue())
            self.assertEqual(rep["static_audit"]["files_scanned"], 1)
            self.assertGreaterEqual(rep["static_audit"]["counts"]["P0"], 2)

            buf_human = io.StringIO()
            with contextlib.redirect_stdout(buf_human):
                rc_ok = ARR.main(["--ctx", "32", "--audit", str(bad_file), "--fail-on", "none"])
            self.assertEqual(rc_ok, 0)
            self.assertIn("RX 7800 XT (gfx1101)", buf_human.getvalue())
            self.assertIn("[Static Audit]", buf_human.getvalue())

    def test_cli_invalid_ctx_returns_2(self) -> None:
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = ARR.main(["--ctx", "invalid"])
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
