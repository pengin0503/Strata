"""Unit tests for tools/spec_curvek_sam.py (CurveK/EVICT + Auto-SAM + FR-Spec 48K + 8-step Breaker)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import spec_curvek_sam as SCS  # noqa: E402


class TestCurveKEvict(unittest.TestCase):
    def test_phase_optimal_k_targets(self) -> None:
        ck = SCS.CurveKEvictController()
        self.assertEqual(ck.select_optimal_k(SCS.DecodePhase.JA_THINK, 2048).k_opt, 2)
        self.assertEqual(ck.select_optimal_k(SCS.DecodePhase.JA_ANSWER, 2048).k_opt, 3)
        self.assertEqual(ck.select_optimal_k(SCS.DecodePhase.CODE_THINK, 2048).k_opt, 3)
        self.assertEqual(ck.select_optimal_k(SCS.DecodePhase.CODE_ANSWER, 2048).k_opt, 4)
        self.assertEqual(ck.select_optimal_k(SCS.DecodePhase.JSON_TOOL, 2048).k_opt, 5)

        for phase in SCS.DecodePhase:
            dec = ck.select_optimal_k(phase, 8192)
            self.assertIn(dec.k_opt, range(0, 6))
            self.assertEqual(dec.verify_width, dec.k_opt + 1)
            self.assertGreater(dec.tokens_per_ms, 0.0)

    def test_huber_ema_clip_25pct_and_pav_monotonicity(self) -> None:
        ck = SCS.CurveKEvictController(
            ema_alpha=0.20,
            clip_fraction=0.25,
            huber_delta_fraction=0.10,
        )
        before = ck.verify_lut_ms[1][4]
        # Extreme spike (+1000%) must be bounded by ±25% clip + Huber delta
        after_spike = ck.update_verify_lut(1, 4, before * 10.0)
        max_delta = before * 0.10 * 0.20 + 1e-9
        self.assertGreater(after_spike, before)
        self.assertLessEqual(after_spike - before, max_delta)

        # Extreme downward drop must also be bounded and keep row monotonically non-decreasing
        ck.update_verify_lut(1, 6, 0.01)
        row = ck.verify_lut_ms[1]
        self.assertEqual(row[0], 0.0)
        for i in range(1, len(row) - 1):
            self.assertLessEqual(row[i], row[i + 1] + 1e-12)

    def test_online_acceptance_adaptation_and_warm_state_448b(self) -> None:
        ck = SCS.CurveKEvictController()
        # Drive JA_THINK acceptance down -> k* should collapse to 0
        for _ in range(30):
            ck.update_acceptance(SCS.DecodePhase.JA_THINK, drafted_k=2, accepted_draft_tokens=0)
        dec_low = ck.select_optimal_k(SCS.DecodePhase.JA_THINK, 2048)
        self.assertEqual(dec_low.k_opt, 0)

        # Roundtrip 448 B warm_state.bin payload
        ck.update_verify_lut(2, 3, 7.50)
        blob = ck.to_warm_state_bytes()
        self.assertEqual(len(blob), SCS.WARM_STATE_LUT_BYTES)
        self.assertEqual(len(blob), 448)

        restored = SCS.CurveKEvictController()
        restored.load_warm_state_bytes(blob)
        self.assertEqual(restored.verify_lut_ms, ck.verify_lut_ms)
        self.assertEqual(restored.lut_samples, ck.lut_samples)


class TestAutoSAM(unittest.TestCase):
    def test_phase_thresholds_code_4_ja_3_and_zero_cost_override(self) -> None:
        sam = SCS.AutoSAM()
        # Prompt contains a 3-token JA phrase and a 4-token Code pattern
        ja_phrase = [1001, 1002, 1003, 1004, 1005, 1006, 1007]
        code_snippet = [2001, 2002, 2003, 2004, 2005, 2006, 2007, 2008]
        sam.feed(ja_phrase + [9999] + code_snippet)

        # 2-token JA match -> below threshold 3 -> no override
        d_ja2 = sam.propose_draft([1001, 1002], SCS.DecodePhase.JA_ANSWER)
        self.assertFalse(d_ja2.override_mtp)

        # 3-token JA match -> meets threshold 3 -> zero-cost override
        d_ja3 = sam.propose_draft([1001, 1002, 1003], SCS.DecodePhase.JA_ANSWER)
        self.assertTrue(d_ja3.override_mtp)
        self.assertGreaterEqual(d_ja3.match_len, 3)
        self.assertEqual(d_ja3.draft_tokens[:3], (1004, 1005, 1006))
        self.assertEqual(d_ja3.draft_cost_ms, 0.0)

        # 3-token Code match -> below threshold 4 -> no override
        d_code3 = sam.propose_draft([2001, 2002, 2003], SCS.DecodePhase.CODE_ANSWER)
        self.assertFalse(d_code3.override_mtp)

        # 4-token Code match -> meets threshold 4 -> zero-cost override
        d_code4 = sam.propose_draft([2001, 2002, 2003, 2004], SCS.DecodePhase.CODE_ANSWER)
        self.assertTrue(d_code4.override_mtp)
        self.assertGreaterEqual(d_code4.match_len, 4)
        self.assertEqual(d_code4.draft_tokens[:4], (2005, 2006, 2007, 2008))
        self.assertEqual(d_code4.draft_cost_ms, 0.0)

    def test_strict_16mib_ram_budget_under_compaction_and_ring_wrap(self) -> None:
        # Use smaller budgets to trigger both dynamic SAM compaction and ring index eviction fast
        sam = SCS.AutoSAM(
            total_budget_bytes=256 * 1024,
            dynamic_budget_bytes=64 * 1024,
            ring_budget_bytes=192 * 1024,
            ring_capacity=4096,
        )
        # Feed 10,000 unique tokens (exceeds both dynamic SAM and ring buffer capacity)
        sam.feed(range(10_000, 20_000))
        self.assertLessEqual(sam.dynamic_memory_bytes(), 64 * 1024)
        self.assertLessEqual(sam.ring_memory_bytes(), 192 * 1024)
        self.assertLessEqual(sam.total_memory_bytes(), 256 * 1024)

        # Default 16 MiB configuration must never exceed 16 MiB
        default_sam = SCS.AutoSAM()
        default_sam.feed(range(100, 12_000))
        self.assertLessEqual(default_sam.total_memory_bytes(), SCS.AUTO_SAM_TOTAL_BUDGET_BYTES)
        self.assertLessEqual(default_sam.dynamic_memory_bytes(), SCS.AUTO_SAM_DYNAMIC_BUDGET_BYTES)
        self.assertLessEqual(default_sam.ring_memory_bytes(), SCS.AUTO_SAM_RING_BUDGET_BYTES)

    def test_ring_buffer_fallback_and_edit_task_speedup(self) -> None:
        # Simulate a code-editing task where the model re-emits an existing function with small edits
        engine = SCS.SpecCurveKSamEngine()
        base_code = [3000 + i for i in range(120)]
        engine.ingest_prompt(base_code)

        # Compare simulated throughput on re-emitting base_code[4:104]:
        # Baseline MTP-only (k=4, ~3.4 accepted/step, 4*0.14 + 7.20 = 7.76 ms/step)
        mtp_tokens_per_ms = 3.40 / (4 * 0.14 + 7.20)

        # With Auto-SAM zero-cost override (k=5, 6 tokens/step accepted at 0.0 ms draft + 8.35 ms verify)
        total_emitted = 0
        total_ms = 0.0
        idx = 4
        while idx < 104:
            tail = base_code[:idx]
            plan = engine.plan_step(tail, SCS.DecodePhase.CODE_ANSWER, context_len=2048)
            self.assertEqual(plan.source, "auto_sam")
            self.assertEqual(plan.sam_draft.draft_cost_ms, 0.0)
            target_slice = tuple(base_code[idx : idx + plan.k_draft])
            accepted = 0
            for a, b in zip(plan.sam_draft.draft_tokens, target_slice):
                if a == b:
                    accepted += 1
                else:
                    break
            step_emitted = accepted + 1
            total_emitted += step_emitted
            total_ms += engine.curvek.verify_lut_ms[0][plan.verify_width]
            idx += step_emitted

        sam_tokens_per_ms = total_emitted / total_ms
        speedup_pct = (sam_tokens_per_ms / mtp_tokens_per_ms - 1.0) * 100.0
        # Spec requires +25-60%+ acceleration on repetitive/edit tasks
        self.assertGreaterEqual(speedup_pct, 25.0)


class TestFRSpec48KAndCircuitBreaker(unittest.TestCase):
    def test_fr_spec_48k_mall_residency_histogram_and_coverage(self) -> None:
        builder = SCS.FRSpec48KBuilder()
        # Construct Zipf-like histogram covering JA (1000..30000) and Code (30001..48000)
        hist = [0] * SCS.QWEN4_VOCAB_SIZE
        ja_eval: dict[int, int] = {}
        code_eval: dict[int, int] = {}

        for tid in range(1_000, 29_000):
            w = max(1, 30_000 - tid)
            hist[tid] += w
            ja_eval[tid] = w
        # Small long-tail outside 48K (< 1% of JA)
        for tid in range(180_000, 180_200):
            hist[tid] = 1
            ja_eval[tid] = 1

        for tid in range(30_000, 46_000):
            w = max(2, 47_000 - tid)
            hist[tid] += w
            code_eval[tid] = w
        # Tiny long-tail outside 48K (< 0.2% of Code)
        for tid in range(190_000, 190_050):
            hist[tid] = 1
            code_eval[tid] = 1

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hist_path = root / "assistant_tok_hist.bin"
            n_hist_bytes = builder.write_histogram_bin(hist_path, hist)
            # 248,320 * 4 = 993,280 B (~0.947 MiB)
            self.assertEqual(n_hist_bytes, SCS.QWEN4_VOCAB_SIZE * 4)
            loaded_hist = builder.read_histogram_bin(hist_path)

            vocab_ids = builder.build_vocab_ids(loaded_hist)
            self.assertEqual(len(vocab_ids), SCS.FR_SPEC_VOCAB_SIZE)
            self.assertEqual(vocab_ids, sorted(set(vocab_ids)))

            bin_path = root / "draft_vocab_48k.bin"
            n_bin_bytes = builder.write_draft_vocab_bin(bin_path, vocab_ids)
            self.assertEqual(n_bin_bytes, SCS.FR_SPEC_VOCAB_SIZE * 4)
            unpacked = struct.unpack(f"<{SCS.FR_SPEC_VOCAB_SIZE}I", bin_path.read_bytes())
            self.assertEqual(list(unpacked), vocab_ids)

        report = builder.verify_vocab(vocab_ids, ja_eval=ja_eval, code_eval=code_eval)
        self.assertTrue(report.mall_resident)
        self.assertLess(report.draft_head_mib, 64.0)
        self.assertAlmostEqual(report.draft_head_mib, 56.625, places=2)
        self.assertGreater(report.dram_traffic_reduction_pct, 50.0)
        self.assertGreaterEqual(report.cov_ja, SCS.FR_SPEC_MIN_COV_JA)
        self.assertGreaterEqual(report.cov_code, SCS.FR_SPEC_MIN_COV_CODE)
        self.assertTrue(report.passed)

        # Failure path: low JA coverage must fail verification
        bad_ja = {200_000 + i: 100 for i in range(100)}
        fail_report = builder.verify_vocab(vocab_ids, ja_eval=bad_ja, code_eval=code_eval)
        self.assertFalse(fail_report.cov_ja_pass)
        self.assertFalse(fail_report.passed)

    def test_circuit_breaker_8step_trip_exponential_backoff_and_recovery(self) -> None:
        breaker = SCS.DegenerateCircuitBreaker()

        # 7 failures + 1 success = 1/8 = 0.125 < 0.25 -> must trip on step 8
        for i in range(7):
            st = breaker.record_step(drafted_k=3, pos1_accepted=(i == 0))
            self.assertFalse(st.tripped)
        st = breaker.record_step(drafted_k=3, pos1_accepted=False)
        self.assertTrue(st.tripped)
        self.assertEqual(st.backoff_remaining, 16)
        self.assertEqual(breaker.trip_count, 1)

        # Drain 16 backoff tokens (forcing AR k*=0)
        for _ in range(16):
            self.assertTrue(breaker.should_force_ar())
            breaker.record_step(drafted_k=0, pos1_accepted=True, emitted_tokens=1)
        self.assertFalse(breaker.should_force_ar())

        # Second consecutive bad 8-step window -> backoff doubles to 32
        for _ in range(8):
            st = breaker.record_step(drafted_k=3, pos1_accepted=False)
        self.assertTrue(st.tripped)
        self.assertEqual(st.backoff_remaining, 32)
        for _ in range(32):
            breaker.record_step(drafted_k=0, pos1_accepted=True, emitted_tokens=1)

        # Third consecutive bad 8-step window -> backoff doubles to 64 (cap)
        for _ in range(8):
            st = breaker.record_step(drafted_k=3, pos1_accepted=False)
        self.assertTrue(st.tripped)
        self.assertEqual(st.backoff_remaining, 64)
        for _ in range(64):
            breaker.record_step(drafted_k=0, pos1_accepted=True, emitted_tokens=1)

        # Fourth consecutive bad window -> stays capped at 64
        for _ in range(8):
            st = breaker.record_step(drafted_k=3, pos1_accepted=False)
        self.assertEqual(st.backoff_remaining, 64)
        for _ in range(64):
            breaker.record_step(drafted_k=0, pos1_accepted=True, emitted_tokens=1)

        # Healthy recovery (>= 0.25 pos-1 accept over 8 steps) resets backoff ladder to 16
        for i in range(8):
            st = breaker.record_step(drafted_k=3, pos1_accepted=(i < 4))
        self.assertFalse(st.tripped)
        self.assertEqual(st.current_backoff_len, 16)

    def test_integrated_engine_breaker_forces_k0_and_cli_runs(self) -> None:
        engine = SCS.SpecCurveKSamEngine()
        # Trigger 8 consecutive pos-1 rejections
        for step in range(8):
            plan = engine.plan_step([5000 + step], SCS.DecodePhase.JA_ANSWER, context_len=2048)
            self.assertEqual(plan.source, "mtp_frspec")
            self.assertGreater(plan.k_draft, 0)
            engine.observe_step(
                plan,
                context_len=2048,
                verify_ms=6.40,
                accepted_draft_tokens=0,
                emitted_tokens=[6000 + step],
            )

        # Next plan must be forced to k*=0 by circuit breaker
        tripped_plan = engine.plan_step([7001], SCS.DecodePhase.JA_ANSWER, context_len=2048)
        self.assertEqual(tripped_plan.source, "circuit_breaker")
        self.assertEqual(tripped_plan.k_draft, 0)
        self.assertEqual(tripped_plan.verify_width, 1)

        # CLI self-diagnostic exits cleanly
        self.assertEqual(SCS.main(["--context-len", "4096"]), 0)


if __name__ == "__main__":
    unittest.main()
