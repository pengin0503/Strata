"""Unit tests for tools/frontier_200b_benchmark_gate.py."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import frontier_200b_benchmark_gate as FBG  # noqa: E402


class TestSixAxisMetrics(unittest.TestCase):
    def test_effective_intelligence_throughput(self) -> None:
        # 0.90 * 150.0 / 1.5 = 90.0
        eit = FBG.compute_effective_intelligence_throughput(0.90, 150.0, 1.5)
        self.assertAlmostEqual(eit, 90.0, places=6)
        # Halving thinking multiplier doubles effective intelligence throughput
        eit_fast = FBG.compute_effective_intelligence_throughput(0.90, 150.0, 0.75)
        self.assertAlmostEqual(eit_fast, 180.0, places=6)

        with self.assertRaises(ValueError):
            FBG.compute_effective_intelligence_throughput(1.2, 100.0, 1.0)
        with self.assertRaises(ValueError):
            FBG.compute_effective_intelligence_throughput(0.9, 0.0, 1.0)
        with self.assertRaises(ValueError):
            FBG.compute_effective_intelligence_throughput(0.9, 100.0, 0.0)

    def test_long_context_512k_retention(self) -> None:
        self.assertAlmostEqual(FBG.compute_long_context_512k_retention(0.94, 0.86), 0.90, places=6)
        self.assertAlmostEqual(
            FBG.compute_long_context_512k_retention(0.90, 0.80, ruler_weight=0.7, nolima_weight=0.3),
            0.87,
            places=6,
        )
        with self.assertRaises(ValueError):
            FBG.compute_long_context_512k_retention(1.1, 0.8)

    def test_agent_turn_64k_cache99999_time(self) -> None:
        # 65536 * (1 - 0.99999) = 0.65536 -> clamped to 1.0 uncached token
        t_s = FBG.compute_agent_turn_64k_time_s(
            decode_tok_s=155.0,
            prefill_tok_s=4400.0,
            output_tokens=256,
            cache_hit_rate=0.99999,
            cache_restore_ms=8.0,
            tool_overhead_s=0.04,
        )
        expected = 0.008 + (1.0 / 4400.0) + (256.0 / 155.0) + 0.04
        self.assertAlmostEqual(t_s, expected, places=6)

        # Lower cache hit rate increases latency
        t_cold = FBG.compute_agent_turn_64k_time_s(
            decode_tok_s=155.0,
            prefill_tok_s=4400.0,
            output_tokens=256,
            cache_hit_rate=0.50,
            cache_restore_ms=8.0,
            tool_overhead_s=0.04,
        )
        self.assertGreater(t_cold, t_s + 5.0)

    def test_zero_ssd_compliance_16gb_vram_32gb_ram(self) -> None:
        ok, score = FBG.compute_zero_ssd_compliance(13.80, 21.20, 0)
        self.assertTrue(ok)
        self.assertGreater(score, 0.5)
        self.assertLessEqual(score, 1.0)

        # VRAM cap exceeded (> 14.50 GiB)
        ok_vram, score_vram = FBG.compute_zero_ssd_compliance(14.80, 20.00, 0)
        self.assertFalse(ok_vram)
        self.assertEqual(score_vram, 0.0)

        # RAM cap exceeded (> 25.50 GiB)
        ok_ram, score_ram = FBG.compute_zero_ssd_compliance(13.00, 26.00, 0)
        self.assertFalse(ok_ram)
        self.assertEqual(score_ram, 0.0)

        # SSD spill > 0
        ok_ssd, score_ssd = FBG.compute_zero_ssd_compliance(13.00, 20.00, 4096)
        self.assertFalse(ok_ssd)
        self.assertEqual(score_ssd, 0.0)

    def test_electricity_cost_at_31_jpy_per_kwh(self) -> None:
        wall_w = FBG.compute_wall_power_w(180.0, 20.0)
        self.assertAlmostEqual(wall_w, (180.0 + 20.0 + 35.0) / 0.90, places=4)
        jpy_1m = FBG.compute_jpy_per_1m_tokens(wall_w, 100.0, jpy_per_kwh=31.0)
        expected = (wall_w / (100.0 * 3.6)) * 31.0
        self.assertAlmostEqual(jpy_1m, expected, places=6)

    def test_base_w9_gold_kld_gate(self) -> None:
        ok, reasons = FBG.validate_base_w9_gold_kld(0.0008, baseline="base_w9", kld_p999=0.05, top1_match=0.998)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

        ok_edge, _ = FBG.validate_base_w9_gold_kld(0.001, baseline="v000_golden_base_w9")
        self.assertTrue(ok_edge)

        bad_mean, reasons_mean = FBG.validate_base_w9_gold_kld(0.0011, baseline="base_w9")
        self.assertFalse(bad_mean)
        self.assertTrue(any("exceeds Gold limit" in r for r in reasons_mean))

        bad_base, reasons_base = FBG.validate_base_w9_gold_kld(0.0002, baseline="custom_ref")
        self.assertFalse(bad_base)
        self.assertTrue(any("Invalid KLD baseline" in r for r in reasons_base))

        bad_tail, reasons_tail = FBG.validate_base_w9_gold_kld(0.0005, kld_p999=0.20, top1_match=0.990)
        self.assertFalse(bad_tail)
        self.assertEqual(len(reasons_tail), 2)


class TestParetoSuperiorityEngine(unittest.TestCase):
    def test_default_sub200b_cohort_passes_and_dominates_all(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()
        res = FBG.evaluate_pareto_superiority(candidate, competitors, require_dominate_all=True)
        self.assertTrue(res.passed, msg=f"Unexpected failures: {res.hard_gate_failures}")
        self.assertTrue(res.candidate_on_pareto_frontier)
        self.assertEqual(res.dominated_by, ())
        self.assertEqual(len(res.strictly_dominates), len(competitors))
        self.assertEqual(res.pareto_frontier, (candidate.name,))

    def test_out_of_class_models_filtered_and_candidate_enforced(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()
        small_model = replace(candidate, name="Tiny-14B", total_params_b=14.0)
        giant_model = replace(candidate, name="Giant-235B", total_params_b=235.0, accuracy=0.99, effective_answer_tok_s=500.0)

        res = FBG.evaluate_pareto_superiority(candidate, [*competitors, small_model, giant_model])
        self.assertTrue(res.passed)
        self.assertIn("Tiny-14B", res.excluded_out_of_class)
        self.assertIn("Giant-235B", res.excluded_out_of_class)

        # Candidate >= 200B fails hard gate
        bad_cand = replace(candidate, name="OverClass-200B", total_params_b=200.0)
        res_bad = FBG.evaluate_pareto_superiority(bad_cand, competitors)
        self.assertFalse(res_bad.passed)
        self.assertTrue(any("outside 30B-199B class" in f for f in res_bad.hard_gate_failures))

    def test_candidate_dominated_by_stronger_competitor_fails(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()
        superior = replace(
            candidate,
            name="Future-128B-MoE-Killer",
            total_params_b=128.0,
            accuracy=0.95,
            effective_answer_tok_s=210.0,
            thinking_token_multiplier=1.10,
            ruler_512k_retention=0.98,
            nolima_512k_retention=0.95,
            vram_gib=12.0,
            ram_gib=18.0,
            gpu_power_w=150.0,
            base_w9_kld_mean=0.0001,
        )
        res = FBG.evaluate_pareto_superiority(candidate, [*competitors, superior])
        self.assertFalse(res.passed)
        self.assertFalse(res.candidate_on_pareto_frontier)
        self.assertIn("Future-128B-MoE-Killer", res.dominated_by)

    def test_nondominated_tradeoff_peer_passes_frontier_but_fails_dominate_all(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()
        # Better 512K retention, worse speed & power -> mutually non-dominated
        tradeoff_peer = replace(
            candidate,
            name="LongCtx-Specialist-90B",
            total_params_b=90.0,
            ruler_512k_retention=0.99,
            nolima_512k_retention=0.96,
            effective_answer_tok_s=70.0,
            gpu_power_w=220.0,
            base_w9_kld_mean=0.0008,
        )
        res_frontier = FBG.evaluate_pareto_superiority(candidate, [*competitors, tradeoff_peer])
        self.assertTrue(res_frontier.passed)
        self.assertIn(candidate.name, res_frontier.pareto_frontier)
        self.assertIn(tradeoff_peer.name, res_frontier.pareto_frontier)

        res_strict = FBG.evaluate_pareto_superiority(
            candidate, [*competitors, tradeoff_peer], require_dominate_all=True
        )
        self.assertFalse(res_strict.passed)
        self.assertTrue(any("does not strictly dominate all" in f for f in res_strict.hard_gate_failures))

    def test_hard_gate_failures_for_ssd_spill_and_kld(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()

        spilled = replace(candidate, ssd_spill_bytes=1_048_576)
        res_ssd = FBG.evaluate_pareto_superiority(spilled, competitors)
        self.assertFalse(res_ssd.passed)
        self.assertTrue(any("0-SSD compliance" in f for f in res_ssd.hard_gate_failures))

        kld_fail = replace(candidate, base_w9_kld_mean=0.0015)
        res_kld = FBG.evaluate_pareto_superiority(kld_fail, competitors)
        self.assertFalse(res_kld.passed)
        self.assertTrue(any("exceeds Gold limit" in f for f in res_kld.hard_gate_failures))

    def test_duplicate_model_name_raises(self) -> None:
        candidate, competitors = FBG.default_sub200b_cohort()
        with self.assertRaises(ValueError):
            FBG.evaluate_pareto_superiority(candidate, [*competitors, candidate])


class TestThinkingTokenHalvingRegressionGate(unittest.TestCase):
    def test_thinking_halving_pass_and_speedup(self) -> None:
        base, cand = FBG.default_thinking_snapshots()
        res = FBG.evaluate_thinking_reduction_gate(base, cand)
        self.assertTrue(res.passed, msg=f"Unexpected failures: {res.failure_reasons}")
        self.assertGreaterEqual(res.thinking_reduction_ratio, 0.50)
        self.assertGreaterEqual(res.accuracy_delta, 0.0)
        self.assertLessEqual(res.ja_leak_rate_delta, 0.0)
        self.assertLessEqual(res.tool_call_failure_rate_delta, 0.0)
        self.assertGreater(res.effective_intelligence_speedup, 1.4)

    def test_thinking_reduction_below_50_percent_fails(self) -> None:
        base, cand = FBG.default_thinking_snapshots()
        insufficient = replace(cand, avg_thinking_tokens=400.0)  # 37.5% reduction
        res = FBG.evaluate_thinking_reduction_gate(base, insufficient)
        self.assertFalse(res.passed)
        self.assertTrue(any("below required 0.5000" in r for r in res.failure_reasons))

    def test_accuracy_drop_fails_gate(self) -> None:
        base, cand = FBG.default_thinking_snapshots()
        regressed = replace(cand, accuracy=base.accuracy - 0.005)
        res = FBG.evaluate_thinking_reduction_gate(base, regressed)
        self.assertFalse(res.passed)
        self.assertTrue(any("Accuracy regressed" in r for r in res.failure_reasons))

    def test_ja_leak_increase_fails_gate(self) -> None:
        base, cand = FBG.default_thinking_snapshots()
        leaked = replace(cand, ja_leak_rate=0.01, ja_leak_count=2)
        res = FBG.evaluate_thinking_reduction_gate(base, leaked)
        self.assertFalse(res.passed)
        self.assertTrue(any("JA leak rate increased" in r for r in res.failure_reasons))
        self.assertTrue(any("JA leak count increased" in r for r in res.failure_reasons))

    def test_tool_call_breakage_increase_fails_gate(self) -> None:
        base, cand = FBG.default_thinking_snapshots()
        broken = replace(cand, tool_call_failure_rate=0.005, tool_call_breakages=1)
        res = FBG.evaluate_thinking_reduction_gate(base, broken)
        self.assertFalse(res.passed)
        self.assertTrue(any("Tool-call failure rate increased" in r for r in res.failure_reasons))
        self.assertTrue(any("Tool-call breakages increased" in r for r in res.failure_reasons))

    def test_sample_level_ja_leak_and_tool_call_inspection(self) -> None:
        base_samples = [
            {
                "thinking_tokens": 600,
                "answer_tokens": 200,
                "correct": True,
                "tool_call_valid": True,
                "text": "RX 7800 XT の 0-SSD 構成では安定した推論が可能です。",
            },
            {
                "thinking_tokens": 640,
                "answer_tokens": 220,
                "correct": True,
                "tool_call_valid": True,
                "text": "キャッシュヒット率 99.999% で高速に応答します。\n```zh\n没有问题\n```",
            },
        ]
        good_cand_samples = [
            {
                "thinking_tokens": 280,
                "answer_tokens": 200,
                "correct": True,
                "tool_call_valid": True,
                "text": "思考トークンを半減しても精度は維持されます。",
            },
            {
                "thinking_tokens": 300,
                "answer_tokens": 220,
                "correct": True,
                "tool_call_valid": True,
                "text": "ツールコール形式も正常に維持されています。",
            },
        ]
        res_ok = FBG.evaluate_thinking_samples(base_samples, good_cand_samples)
        self.assertTrue(res_ok.passed, msg=f"Unexpected failures: {res_ok.failure_reasons}")
        self.assertGreaterEqual(res_ok.thinking_reduction_ratio, 0.50)

        # Introduce a ZH function-word leak in candidate sample
        leaked_cand_samples = [
            good_cand_samples[0],
            {
                "thinking_tokens": 300,
                "answer_tokens": 220,
                "correct": True,
                "tool_call_valid": True,
                "text": "この設定は非常に高速ですが、没有エラーです。",
            },
        ]
        res_leak = FBG.evaluate_thinking_samples(base_samples, leaked_cand_samples)
        self.assertFalse(res_leak.passed)
        self.assertTrue(any("JA leak" in r for r in res_leak.failure_reasons))


class TestCLI(unittest.TestCase):
    def test_cli_full_mode_default_pass_and_json_output(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "report.json"
            rc = FBG.main(["--mode", "full", "--require-dominate-all", "--out", str(out)])
            self.assertEqual(rc, 0)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["passed"])
            self.assertTrue(report["pareto"]["passed"])
            self.assertTrue(report["thinking_reduction_gate"]["passed"])

    def test_cli_custom_json_fail_exit_code(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "input.json"
            out = Path(td) / "report.json"
            payload = {
                "thinking_baseline": {
                    "avg_thinking_tokens": 600,
                    "accuracy": 0.92,
                    "ja_leak_rate": 0.0,
                    "tool_call_failure_rate": 0.0,
                },
                "thinking_candidate": {
                    "avg_thinking_tokens": 250,
                    "accuracy": 0.89,
                    "ja_leak_rate": 0.02,
                    "tool_call_failure_rate": 0.01,
                },
            }
            inp.write_text(json.dumps(payload), encoding="utf-8")
            rc = FBG.main(["--mode", "thinking-gate", "--input", str(inp), "--out", str(out)])
            self.assertEqual(rc, 1)
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertFalse(report["passed"])
            self.assertEqual(len(report["thinking_reduction_gate"]["failure_reasons"]), 3)


if __name__ == "__main__":
    unittest.main()
