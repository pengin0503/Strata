#!/usr/bin/env python3
"""Comprehensive unittest suite for tools/spec_vocab_optimizer.py."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

# Ensure /tmp/r32_t8/tools is importable
_R32_TOOLS = Path(__file__).resolve().parents[1] / "tools"
if str(_R32_TOOLS) not in sys.path:
    sys.path.insert(0, str(_R32_TOOLS))

import spec_vocab_optimizer as svo  # noqa: E402


class TestConstantsAndMallCap(unittest.TestCase):
    """Verify exact Qwen4-35B-A3B constants and hard < 64 MiB MALL enforcement."""

    def test_qwen4_exact_constants(self) -> None:
        self.assertEqual(svo.QWEN4_VOCAB_SIZE, 248_320)
        self.assertEqual(svo.FR_SPEC_VOCAB_SIZE, 49_152)
        self.assertEqual(svo.Q4_K_DRAFT_ROW_BYTES, 1_208)
        self.assertEqual(svo.RX7800XT_MALL_BYTES, 64 * 1024 * 1024)
        self.assertEqual(svo.draft_head_bytes(49_152), 59_375_616)
        self.assertAlmostEqual(svo.draft_head_mib(49_152), 56.625, places=6)
        self.assertLess(svo.draft_head_mib(49_152), 64.0)
        self.assertEqual(len(svo.DEFAULT_VERIFY_LUT_MS), 4)
        for row in svo.DEFAULT_VERIFY_LUT_MS:
            self.assertEqual(len(row), 7)

    def test_mall_hard_cap_enforcement(self) -> None:
        self.assertTrue(svo.is_mall_resident(svo.FR_SPEC_VOCAB_SIZE))
        self.assertTrue(svo.is_mall_resident(svo.MAX_MALL_RESIDENT_VOCAB))
        self.assertFalse(svo.is_mall_resident(svo.MAX_MALL_RESIDENT_VOCAB + 1))
        self.assertFalse(svo.is_mall_resident(65_536))
        self.assertFalse(svo.is_mall_resident(svo.UPSTREAM_DRAFT_VOCAB_SIZE))
        self.assertFalse(svo.is_mall_resident(svo.QWEN4_VOCAB_SIZE))

        # Target budget >= MALL budget must be rejected immediately
        with self.assertRaises(ValueError):
            svo.VerificationCostOptimizer(target_budget_bytes=svo.RX7800XT_MALL_BYTES)

        # Global optimization must reject spilled sizes even when given high-vocab candidates
        opt = svo.VerificationCostOptimizer()
        res = opt.optimize_global(
            candidate_vocab_sizes=(32_768, 49_152, 65_536, 106_299, 248_320),
            enforce_target_budget=True,
        )
        self.assertTrue(res.mall_resident)
        self.assertLess(res.optimal_draft_head_bytes, svo.RX7800XT_MALL_BYTES)
        self.assertLessEqual(res.optimal_draft_head_mib, 56.625 + 1e-9)

        # If ONLY spilled candidates exist, optimizer must raise ValueError
        with self.assertRaises(ValueError):
            opt.optimize_global(candidate_vocab_sizes=(65_536, 106_299, 248_320))


class TestVerificationCostMonotonicity(unittest.TestCase):
    """Verify verify_lut_ms[4][7] monotonicity validation and PAV projection."""

    def test_default_lut_is_monotonic(self) -> None:
        ok, errs = svo.validate_verify_lut_monotonicity(svo.DEFAULT_VERIFY_LUT_MS)
        self.assertTrue(ok, f"Unexpected LUT errors: {errs}")
        self.assertEqual(errs, [])

    def test_non_monotonic_lut_detected_and_repaired(self) -> None:
        broken_lut = [list(row) for row in svo.DEFAULT_VERIFY_LUT_MS]
        # Introduce a non-monotonic dip at bucket 1, T=4 < T=3
        broken_lut[1][4] = broken_lut[1][3] - 0.80

        ok, errs = svo.validate_verify_lut_monotonicity(broken_lut)
        self.assertFalse(ok)
        self.assertTrue(any("non-monotonic" in e for e in errs))

        repaired = svo.enforce_verify_lut_monotonicity(broken_lut)
        ok_rep, errs_rep = svo.validate_verify_lut_monotonicity(
            repaired, check_across_buckets=False
        )
        self.assertTrue(ok_rep, f"Repaired LUT failed monotonicity: {errs_rep}")
        for row in repaired:
            self.assertEqual(row[0], 0.0)
            for i in range(1, len(row) - 1):
                self.assertLessEqual(row[i], row[i + 1] + 1e-12)


class TestAcceptanceLengthIllusion(unittest.TestCase):
    """Verify MLSys 2026 scenario where higher k raises E[L(k)] but lowers tok/s."""

    def test_calibrated_qwen4_ja_think_catches_illusion(self) -> None:
        opt = svo.VerificationCostOptimizer()
        an = opt.analyze_k_curve(
            phase=svo.DecodePhase.JA_THINK,
            ctx_bucket=0,
            draft_vocab_size=svo.FR_SPEC_VOCAB_SIZE,
        )
        # Acceptance length is maximized at k=5, but tok/s peaks much earlier (k=2)
        self.assertEqual(an.acceptance_optimal_k, 5)
        self.assertLess(an.throughput_optimal_k, an.acceptance_optimal_k)
        self.assertGreater(an.acceptance_max_expected_accepted, an.optimal_expected_accepted)
        self.assertGreater(an.optimal_tok_per_s, an.acceptance_max_tok_per_s)
        self.assertTrue(an.illusion_detected)
        self.assertGreater(an.illusion_penalty_tok_s, 0.0)
        self.assertGreater(an.illusion_penalty_pct, 0.0)

        # Verify that verification cost dominates step latency (> 85% share)
        for pt in an.curve:
            self.assertGreater(pt.verify_cost_share, 0.85)

    def test_steep_verify_cost_illusion_rejected_by_optimizer(self) -> None:
        # Construct a steep T_verify(k) curve where k=5 yields strictly higher acceptance
        # length than k=2, yet strictly lower tok/s; optimizer must select k=2 and reject k=5.
        steep_lut = [
            [0.0, 5.00, 5.20, 5.50, 7.80, 10.50, 14.00],
            [0.0, 5.50, 5.75, 6.10, 8.60, 11.40, 15.20],
            [0.0, 6.20, 6.50, 6.95, 9.80, 12.90, 17.00],
            [0.0, 7.50, 7.90, 8.50, 11.80, 15.50, 20.50],
        ]
        opt = svo.VerificationCostOptimizer(verify_lut_ms=steep_lut)
        an = opt.analyze_k_curve(
            phase=svo.DecodePhase.CODE_ANSWER,
            ctx_bucket=0,
            draft_vocab_size=svo.FR_SPEC_VOCAB_SIZE,
            vocab_coverage=0.99,
            override_accept_probs=(0.90, 0.85, 0.65, 0.55, 0.45),
        )
        pt_opt = an.curve[an.throughput_optimal_k]
        pt_max_acc = an.curve[an.acceptance_optimal_k]

        self.assertEqual(an.throughput_optimal_k, 2)
        self.assertEqual(an.acceptance_optimal_k, 5)
        self.assertGreater(pt_max_acc.expected_accepted, pt_opt.expected_accepted)
        self.assertLess(pt_max_acc.tok_per_s, pt_opt.tok_per_s)
        self.assertTrue(an.illusion_detected)


class TestSpecVocabDomainAllocator(unittest.TestCase):
    """Verify SpecVocab JA 40% / Code 40% / LCR 20% domain-mixture allocator."""

    def test_domain_mixture_coverage_and_budget(self) -> None:
        dists = svo.build_synthetic_domain_distributions()
        allocator = svo.SpecVocabDomainAllocator(
            domain_weights={"ja": 0.40, "code": 0.40, "long_context_reasoning": 0.20},
        )
        report = allocator.allocate(dists, target_vocab_size=svo.FR_SPEC_VOCAB_SIZE)

        # Budget & MALL invariants
        self.assertEqual(report.draft_vocab_size, svo.FR_SPEC_VOCAB_SIZE)
        self.assertAlmostEqual(report.draft_head_mib, 56.625, places=6)
        self.assertTrue(report.mall_resident)
        self.assertTrue(report.within_target_budget)
        self.assertLess(report.draft_head_mib, 64.0)

        # Coverage bounds: JA >= 97.5%, Code >= 99.0%, Long-Context+Reasoning >= 96.0%
        self.assertGreaterEqual(report.domain_coverages["ja"], 0.975)
        self.assertGreaterEqual(report.domain_coverages["code"], 0.990)
        self.assertGreaterEqual(report.domain_coverages["long_context_reasoning"], 0.960)
        self.assertTrue(report.passed)
        self.assertGreater(report.coverage_per_mib, 0.017)

        # Mandatory IDs + strictly ascending unique invariants
        ids = report.selected_ids
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(list(ids), sorted(ids))
        for mand_tid in svo.default_qwen4_mandatory_ids():
            self.assertIn(mand_tid, set(ids))

    def test_mixture_beats_single_domain_allocation(self) -> None:
        dists = svo.build_synthetic_domain_distributions()
        mix_alloc = svo.SpecVocabDomainAllocator(
            domain_weights={"ja": 0.40, "code": 0.40, "long_context_reasoning": 0.20},
        )
        ja_only_alloc = svo.SpecVocabDomainAllocator(
            domain_weights={"ja": 1.0, "code": 0.0, "long_context_reasoning": 0.0},
        )
        # Constrained budget (16K tokens) where domain trade-off is sharp
        mix_rep = mix_alloc.allocate(dists, target_vocab_size=16_384)
        ja_only_rep = ja_only_alloc.allocate(dists, target_vocab_size=16_384)

        # Evaluate both vocabularies under the true 40/40/20 mixture objective
        ja_only_set = set(ja_only_rep.selected_ids)
        ja_only_mix_cov = (
            0.40 * sum(p for t, p in dists["ja"].items() if t in ja_only_set)
            + 0.40 * sum(p for t, p in dists["code"].items() if t in ja_only_set)
            + 0.20
            * sum(
                p for t, p in dists["long_context_reasoning"].items() if t in ja_only_set
            )
        )
        self.assertGreater(mix_rep.weighted_coverage, ja_only_mix_cov)
        self.assertGreater(mix_rep.coverage_per_mib, ja_only_mix_cov / ja_only_rep.draft_head_mib)

    def test_allocator_rejects_oversized_vocab_and_writes_pr8282_bin(self) -> None:
        dists = svo.build_synthetic_domain_distributions()
        allocator = svo.SpecVocabDomainAllocator()

        with self.assertRaises(ValueError):
            allocator.allocate(dists, target_vocab_size=svo.FR_SPEC_VOCAB_SIZE + 1)
        with self.assertRaises(ValueError):
            allocator.allocate(dists, target_vocab_size=65_536)

        rep = allocator.allocate(dists, target_vocab_size=4_096)
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "draft_vocab.bin"
            nbytes = allocator.write_draft_vocab_bin(out_path, rep.selected_ids)
            self.assertEqual(nbytes, 4_096 * 4)
            raw = out_path.read_bytes()
            unpacked = struct.unpack(f"<{4_096}I", raw)
            self.assertEqual(unpacked, rep.selected_ids)


class TestCurveKIntegrationAndCLI(unittest.TestCase):
    """Verify integration with CurveKEvictController and CLI --json output."""

    def test_curvek_controller_integration(self) -> None:
        stage_tools = Path("/tmp/strata_r31_stage/tools")
        if str(stage_tools) not in sys.path:
            sys.path.insert(0, str(stage_tools))
        import spec_curvek_sam as scs  # type: ignore

        opt = svo.VerificationCostOptimizer()
        global_res = opt.optimize_global()
        ceilings = svo.export_curvek_k_ceilings(global_res)

        controller = scs.CurveKEvictController()
        adapter = svo.apply_k_ceilings_to_controller(controller, ceilings)

        self.assertAlmostEqual(
            controller.draft_step_ms, global_res.optimal_draft_step_ms, places=5
        )
        for phase in scs.DecodePhase:
            for ctx_len in (1024, 8192, 32768, 98304):
                decision = adapter.select_optimal_k(phase, ctx_len, max_k=5)
                expected_cap = adapter.ceiling_for(phase, ctx_len)
                self.assertLessEqual(decision.k_opt, expected_cap)
                self.assertEqual(decision.verify_width, decision.k_opt + 1)

    def test_cli_json_output(self) -> None:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = svo.main(["--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())

        self.assertEqual(payload["model"], "Qwen4-35B-A3B")
        self.assertEqual(payload["constants"]["full_vocab_size"], 248_320)
        self.assertEqual(payload["constants"]["fr_spec_vocab_size"], 49_152)
        self.assertEqual(payload["constants"]["q4_k_row_bytes"], 1_208)

        g = payload["global_optimization"]
        self.assertTrue(g["mall_resident"])
        self.assertLessEqual(g["optimal_draft_head_mib"], 56.625)
        self.assertLess(g["optimal_draft_head_mib"], 64.0)

        self.assertGreater(len(payload["acceptance_illusion_cases"]), 0)
        alloc = payload["specvocab_domain_allocation"]
        self.assertTrue(alloc["passed"])
        self.assertTrue(alloc["mall_resident"])
        self.assertIn("k_ceilings", payload["curvek_k_ceilings"])


if __name__ == "__main__":
    unittest.main()
