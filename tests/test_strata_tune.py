"""Unit tests for tools/strata_tune.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import strata_tune as TUNE  # noqa: E402


class TestStrataTune(unittest.TestCase):
    def test_resume_stop_flag_and_reboot_sentinel(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            layout = TUNE.StateLayout(Path(td) / "state", Path(td) / "LEDGER.md")
            cands = [{"STRATA_Q8_WAVE": "1"}, {"STRATA_L2_PF": "3"}, {"STRATA_ATTN_RDNA3_DPP": "1"}]

            def eval_fn(c):
                if c.get("STRATA_L2_PF") == "3":
                    layout.stop_flag.write_text("stop", encoding="utf-8")
                    return {"ja_toks": 110.0, "code_toks": 140.0, "p16k_toks": 3500.0}  # futile
                return {"ja_toks": 145.0, "code_toks": 185.0, "p16k_toks": 4300.0}

            r1 = TUNE.run_tuning_session(layout, minutes=1, candidates=cands, evaluator=eval_fn)
            self.assertTrue(r1["stopped_early"])
            self.assertEqual(r1["completed"], 1)
            self.assertEqual(r1["pruned"], 1)

            layout.stop_flag.unlink()
            r2 = TUNE.run_tuning_session(layout, minutes=1, candidates=cands, evaluator=eval_fn)
            self.assertFalse(r2["stopped_early"])
            self.assertEqual(r2["completed"], 1)

            layout.reboot_sentinel.write_text("SDMA degraded", encoding="utf-8")
            with self.assertRaises(TUNE.RebootRequiredError):
                TUNE.run_tuning_session(layout, minutes=1, candidates=cands, evaluator=eval_fn)

    def test_concave_knapsack_and_ema_and_one_lever_promotion(self) -> None:
        scores = [[10.0 - 0.5 * e for e in range(8)] if l == 0 else [1.0 - 0.1 * e for e in range(8)] for l in range(4)]
        slots, val = TUNE.solve_moe_pin_concave_knapsack(scores, total_slots=12)
        self.assertEqual(sum(slots), 12)
        self.assertGreater(slots[0], slots[3])
        self.assertGreater(val, 0.0)

        slots_r, val_r, ranked = TUNE.solve_moe_pin_ranked(scores, total_slots=12)
        self.assertEqual(slots_r, slots)
        self.assertAlmostEqual(val_r, val, places=6)
        self.assertEqual(len(ranked), 32)
        self.assertEqual(ranked[0][0], 0)
        self.assertEqual(ranked[0][1], 0)

        ema, ok_low = TUNE.update_moe_ema(None, [[1.0, 2.0]], rc=0, tok=200)
        self.assertFalse(ok_low)
        ema1, ok1 = TUNE.update_moe_ema(None, [[1.0, 2.0]], rc=0, tok=600)
        self.assertTrue(ok1)
        ema2, ok2 = TUNE.update_moe_ema(ema1, [[11.0, 2.0]], rc=0, tok=600)
        self.assertTrue(ok2)
        self.assertAlmostEqual(ema2[0][0], 2.0, places=5)

        with tempfile.TemporaryDirectory() as td:
            layout = TUNE.StateLayout(Path(td) / "state", Path(td) / "LEDGER.md")
            p = TUNE.promote_lever(layout, lever="spec_stack", new_lever_value={"draft_vocab_size": 49152, "spec_max_k": 5}, note="FR-Spec 48K")
            self.assertEqual(p["version"], "v001")
            active = json.loads(layout.active_json.read_text(encoding="utf-8"))
            self.assertEqual(active["levers"]["spec_stack"]["spec_max_k"], 5)
            self.assertTrue(layout.lkg_json.exists())
            self.assertIn("FR-Spec 48K", layout.ledger_path.read_text(encoding="utf-8"))

            with self.assertRaises(TUNE.OneLeverViolationError):
                TUNE.promote_lever(layout, lever="invalid_lever", new_lever_value={})

    def test_strp_v1_roundtrip_qwen4_size_and_p0_defaults(self) -> None:
        self.assertEqual(TUNE.STRP_QWEN4_BYTES, 81944)
        self.assertIn("210w", TUNE.POWER_PRESETS)
        self.assertIn("180w", TUNE.POWER_PRESETS)

        prof = TUNE.default_active_profile()
        rf = prof["levers"]["runtime_flags"]
        self.assertEqual(rf["STRATA_HIP_VMM"], "0")
        self.assertEqual(rf["STRATA_VERIFY_ASYNC_LAUNCH"], "0")
        self.assertEqual(rf["PAL_DISABLE_SDMA"], "1")

        # Full 40x256 Qwen4 STRP v1 binary write & read
        entries = [(l, e, float(1000 - e)) for l in range(40) for e in range(256)]
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "moe_pin.strp"
            nbytes = TUNE.write_strp_v1(sp, ranked_entries=entries)
            self.assertEqual(nbytes, TUNE.STRP_QWEN4_BYTES)
            parsed = TUNE.read_strp_v1(sp)
            self.assertEqual(parsed["version"], 1)
            self.assertEqual(parsed["num_layers"], 40)
            self.assertEqual(parsed["num_experts_per_layer"], 256)
            self.assertEqual(parsed["ranked_entries"][0], (0, 0, 1000.0))

            # Corrupt 1 byte -> CRC failure
            corrupted = bytearray(sp.read_bytes())
            corrupted[-1] ^= 0xFF
            sp.write_bytes(bytes(corrupted))
            with self.assertRaises(ValueError):
                TUNE.read_strp_v1(sp)

    def test_bisect_exit_codes_and_warm_state(self) -> None:
        self.assertEqual(TUNE.evaluate_bisect_health(sdma_mbs=4000, t_mem_c=75, whea_errors=0, display_4101_errors=0, regression_detected=True), 125)
        self.assertEqual(TUNE.evaluate_bisect_health(sdma_mbs=8000, t_mem_c=95, whea_errors=0, display_4101_errors=0, regression_detected=False), 125)
        self.assertEqual(TUNE.evaluate_bisect_health(sdma_mbs=8000, t_mem_c=78, whea_errors=1, display_4101_errors=0, regression_detected=False), 125)
        self.assertEqual(TUNE.evaluate_bisect_health(sdma_mbs=8000, t_mem_c=78, whea_errors=0, display_4101_errors=0, regression_detected=True), 1)
        self.assertEqual(TUNE.evaluate_bisect_health(sdma_mbs=8000, t_mem_c=78, whea_errors=0, display_4101_errors=0, regression_detected=False), 0)

        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "warm_state.bin"
            TUNE.write_warm_state(wp, {"k": [1, 2, 3]})
            self.assertEqual(TUNE.read_warm_state(wp), {"k": [1, 2, 3]})


if __name__ == "__main__":
    unittest.main()
