"""Unit tests for tools/strata_gate.py."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import strata_gate as GATE  # noqa: E402


class TestStrataGate(unittest.TestCase):
    def test_composite_score_and_jpy_cost(self) -> None:
        self.assertAlmostEqual(GATE.compute_composite_score(126.42, 161.03, 3904.19), 1.0, places=6)
        self.assertGreater(GATE.compute_composite_score(188.0, 240.0, 6200.0), 1.45)
        p_wall, jpy = GATE.compute_jpy_per_1m_out(145.0, 20.0, 143.7)
        self.assertAlmostEqual(p_wall, 222.2222, places=3)
        self.assertAlmostEqual(jpy, 13.316, places=2)

        eff = GATE.compute_energy_efficiency(145.0, 20.0, 143.7)
        self.assertAlmostEqual(eff.wall_power_w, 222.2222, places=3)
        self.assertAlmostEqual(eff.jpy_per_1m_tok, 13.316, places=2)
        self.assertAlmostEqual(eff.jpy_per_kwh, 31.0, places=4)
        self.assertAlmostEqual(eff.tok_per_kwh, (143.7 * 3_600_000.0) / 222.2222222, places=1)

    def test_power_presets_210w_and_180w(self) -> None:
        pw210, jpy210 = GATE.compute_preset_jpy_per_1m_out("210w", 150.0)
        pw180, jpy180 = GATE.compute_preset_jpy_per_1m_out("180w", 150.0)
        self.assertAlmostEqual(pw210, 294.4444, places=2)
        self.assertAlmostEqual(pw180, 261.1111, places=2)
        self.assertLess(jpy180, jpy210)

        eff180 = GATE.compute_preset_energy_efficiency("180w", 150.0)
        eff210 = GATE.compute_preset_energy_efficiency("210w", 150.0)
        self.assertGreater(eff180.tok_per_kwh, eff210.tok_per_kwh)

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "bench.json"
            rc = GATE.main(["--mode", "bench", "--power-preset", "180w", "--ja", "150", "--code", "180", "--p16k", "4200", "--out", str(out)])
            self.assertEqual(rc, 0)
            data = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(data["power_preset"], "180w")
            self.assertAlmostEqual(data["wall_power_w"], 261.11, places=2)
            self.assertIn("tok_per_kwh", data)
            self.assertIn("jpy_per_1m_tok", data)
            self.assertEqual(data["jpy_per_kwh"], 31.0)

    def test_interleaved_ababab_pass_and_reject(self) -> None:
        win_pairs = [(100.0, 99.0), (100.0, 106.0), (100.0, 107.0), (100.0, 106.5), (100.0, 107.2), (100.0, 106.8)]
        res = GATE.evaluate_interleaved_ababab(win_pairs, n_boot=500)
        self.assertTrue(res.passed)
        self.assertEqual(res.sprt_decision, "ACCEPT")

        flat_pairs = [(100.0, 100.0), (100.0, 99.8), (100.0, 100.1), (100.0, 99.9), (100.0, 100.0), (100.0, 100.1)]
        res_f = GATE.evaluate_interleaved_ababab(flat_pairs, n_boot=500)
        self.assertFalse(res_f.passed)

    def test_kld_gold_and_fail_and_deterministic_bundle(self) -> None:
        ref = [[4.0, 1.0, 0.2, -1.0]] * 20
        same = [[4.0, 1.0, 0.2, -1.0]] * 20
        g = GATE.evaluate_kld_pairs(ref, same)
        self.assertTrue(g.passed)
        self.assertEqual(g.tier, "GOLD")
        self.assertEqual(g.baseline, "base_w9")
        self.assertAlmostEqual(g.mean_kld, 0.0, places=8)

        bad = [[0.2, 4.0, 1.0, -1.0]] * 20
        f = GATE.evaluate_kld_pairs(ref, bad)
        self.assertFalse(f.passed)
        self.assertEqual(f.tier, "FAIL")

        s_ok = GATE.evaluate_kld_summary(0.0008, p99_9_kld=0.05, top1_match=0.998, baseline="base_w9")
        self.assertTrue(s_ok.passed)
        self.assertEqual(s_ok.tier, "GOLD")

        s_silver = GATE.evaluate_kld_summary(0.002, p99_9_kld=0.05, top1_match=0.998, baseline="base_w9")
        self.assertFalse(s_silver.passed)
        self.assertEqual(s_silver.tier, "SILVER")

        with self.assertRaises(ValueError):
            GATE.evaluate_kld_summary(0.0, baseline="other_baseline")

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "kld.json"
            self.assertEqual(GATE.main(["--mode", "kld", "--kld-mean", "0.0005", "--out", str(out)]), 0)
            self.assertTrue(json.loads(out.read_text(encoding="utf-8"))["passed"])
            self.assertEqual(GATE.main(["--mode", "kld", "--kld-mean", "0.002", "--out", str(out)]), 1)
            self.assertFalse(json.loads(out.read_text(encoding="utf-8"))["passed"])

        b = GATE.kld_deterministic_bundle()
        self.assertEqual(b["env"]["STRATA_HC_Q8"], "0")
        self.assertEqual(b["env"]["STRATA_HIP_VMM"], "0")
        self.assertEqual(b["env"]["PAL_DISABLE_SDMA"], "1")
        self.assertIn("--pipeline-windows", b["cli_args"])

    def test_v0229_dec7_mtp_sidecar_and_wddm_invariants_and_full_mode(self) -> None:
        ok_mtp = GATE.validate_mtp_sidecar(
            f"K:/Strata/models/{GATE.MTP_SIDECAR_FILENAME}",
            sha256=GATE.MTP_SIDECAR_DEC7_SHA256,
        )
        self.assertTrue(ok_mtp.passed)
        self.assertTrue(ok_mtp.is_dec7)
        self.assertFalse(ok_mtp.is_superseded_dec4)

        dec4_mtp = GATE.validate_mtp_sidecar(
            GATE.MTP_SIDECAR_FILENAME,
            sha256=GATE.MTP_SIDECAR_DEC4_SHA256,
        )
        self.assertFalse(dec4_mtp.passed)
        self.assertTrue(dec4_mtp.is_superseded_dec4)

        wrong_name = GATE.validate_mtp_sidecar("old-mtp.strata", sha256=GATE.MTP_SIDECAR_DEC7_SHA256)
        self.assertFalse(wrong_name.passed)

        with tempfile.TemporaryDirectory() as td:
            # Verify on-disk file hash mismatch is caught even with matching filename
            fake_sidecar = Path(td) / GATE.MTP_SIDECAR_FILENAME
            fake_sidecar.write_bytes(b"not-dec7-payload")
            self.assertNotEqual(hashlib.sha256(b"not-dec7-payload").hexdigest(), GATE.MTP_SIDECAR_DEC7_SHA256)
            self.assertFalse(GATE.validate_mtp_sidecar(fake_sidecar, require_exists=True).passed)

            wddm_ok = GATE.validate_wddm_invariants(
                vram_mib=14848.0,
                ram_mib=26112.0,
                shared_vram_mib=0.0,
                pagefile_bytes=0,
                io_read_bytes=0,
                gfx="gfx1101",
            )
            self.assertTrue(wddm_ok.passed)

            wddm_bad = GATE.validate_wddm_invariants(
                vram_mib=14849.0,
                ram_mib=26113.0,
                shared_vram_mib=128.0,
                pagefile_bytes=4096,
                io_read_bytes=1024,
                gfx="gfx1100",
            )
            self.assertFalse(wddm_bad.passed)
            self.assertGreaterEqual(len(wddm_bad.violations), 5)

            full_in = Path(td) / "full_in.json"
            full_out = Path(td) / "full_out.json"
            full_in.write_text(json.dumps({
                "bench": {"ja_toks": 150.0, "code_toks": 190.0, "p16k_toks": 4200.0, "power_preset": "180w"},
                "kld": {"mean_kld": 0.0004, "p99_9_kld": 0.04, "top1_match": 0.999, "baseline": "base_w9"},
                "wddm": {"vram_mib": 14100.0, "ram_mib": 21500.0, "shared_vram_mib": 0.0, "pagefile_bytes": 0, "io_read_bytes": 0, "gfx": "gfx1101"},
                "mtp_sidecar": {"filename": GATE.MTP_SIDECAR_FILENAME, "sha256": GATE.MTP_SIDECAR_DEC7_SHA256},
                "fast_gate_records": [{"id": "0", "text": "これは自然な日本語の回答です。"}],
            }), encoding="utf-8")
            self.assertEqual(GATE.main(["--mode", "full", "--input", str(full_in), "--out", str(full_out)]), 0)
            rep = json.loads(full_out.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertIn("tok_per_kwh", rep["bench"])

    def test_ja_watchdog_clean_and_violations(self) -> None:
        clean = "これは自然な日本語の回答です。速度と品質のバランスを維持しています。"
        r_ok = GATE.evaluate_ja_watchdog(clean)
        self.assertTrue(r_ok.passed)

        r_zh = GATE.evaluate_ja_watchdog("这是一个测试，我们应该使用这个方法。")
        self.assertFalse(r_zh.passed)
        self.assertTrue(len(r_zh.non_jis_hanzi) > 0 or len(r_zh.zh_func_word_matches) > 0)

        r_kr = GATE.evaluate_ja_watchdog("テスト中に안녕하세요が混入しました。")
        self.assertFalse(r_kr.passed)
        self.assertGreater(r_kr.hangul_count, 0)

        loop = "このテスト文字列はちょうど三十二文字以上の繰り返しループを検出します。" * 4
        r_loop = GATE.evaluate_ja_watchdog(loop)
        self.assertFalse(r_loop.passed)
        self.assertTrue(r_loop.loop_detected)

        r_ot = GATE.evaluate_ja_watchdog("Wait, let me check. しかし別の方法もあります。Alternatively we try X.")
        self.assertGreater(r_ot.overthink_marker_rate, 0.5)


if __name__ == "__main__":
    unittest.main()
