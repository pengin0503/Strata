"""Unit tests for tools/strata_gate.py."""
from __future__ import annotations

from pathlib import Path
import sys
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
        self.assertAlmostEqual(g.mean_kld, 0.0, places=8)

        bad = [[0.2, 4.0, 1.0, -1.0]] * 20
        f = GATE.evaluate_kld_pairs(ref, bad)
        self.assertFalse(f.passed)
        self.assertEqual(f.tier, "FAIL")

        b = GATE.kld_deterministic_bundle()
        self.assertEqual(b["env"]["STRATA_HC_Q8"], "0")
        self.assertIn("--pipeline-windows", b["cli_args"])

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
