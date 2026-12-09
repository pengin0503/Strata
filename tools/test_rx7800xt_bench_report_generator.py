#!/usr/bin/env python3
"""Unit tests for tools/rx7800xt_bench_report_generator.py (stdlib unittest)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, Optional

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import rx7800xt_bench_report_generator as gen


def _make_day0_payload(
    *,
    run_id: str = "run_a",
    platform: str = "win11",
    model_name: str = "Qwen4-35B-A3B (IQ3_XXS + k8v4)",
    ctx_len: int = 262144,
    kl_max: Optional[float] = 0.00045,
    kld_grade: str = "GOLD",
    kld_passed: bool = True,
    decode_tok_s: float = 150.0,
    prefill_tok_s: float = 5500.0,
    achieved_bw_gb_s: float = 312.0,
    ddr5_bw_gb_s: Optional[float] = 27.5,
    achieved_tflops: float = 37.3,
    peak_vram_gib: float = 13.8,
    peak_ram_gib: float = 20.0,
    shared_spill_mib: float = 0.0,
    ssd_read_mb: float = 0.0,
    hard_faults: int = 0,
    pagefile_delta_pct: float = 0.1,
    sys_tok_per_j: float = 0.48,
    sys_yen_per_1m: float = 18.0,
    wddm_passed: bool = True,
    gate_passed: bool = True,
    verdict_status: str = "PASS_GOLD",
) -> Dict[str, Any]:
    zero_ssd_ok = shared_spill_mib == 0.0 and ssd_read_mb == 0.0 and hard_faults == 0 and pagefile_delta_pct <= 0.5
    violations = []
    if peak_vram_gib > 14.50:
        violations.append(f"VRAM_EXCEEDED: {peak_vram_gib:.3f} GiB > 14.50 GiB")
    if ssd_read_mb > 0.0:
        violations.append(f"WDDM_SSD_DECODE_READ: {ssd_read_mb:.2f} MB > 0.00 MB")
    payload: Dict[str, Any] = {
        "schema_version": "1.0.0",
        "generated_at": "2026-12-09T01:00:00+00:00",
        "run_id": run_id,
        "platform": platform,
        "verdict": {
            "status": verdict_status,
            "gate_passed": gate_passed,
            "kld_grade": kld_grade,
            "wddm_compliant": wddm_passed,
            "failure_reasons": list(violations),
        },
        "model": {
            "name": model_name,
            "arch": "hybrid_gdn_moe",
            "total_params_b": 35.0,
            "active_params_b": 3.0,
            "weight_bpw": 3.06,
            "ctx_len": ctx_len,
        },
        "measurement": {
            "decode_tok_s": decode_tok_s,
            "prefill_tok_s": prefill_tok_s,
            "tokens_out": 512,
        },
        "kld_gate": {
            "status": "EVALUATED" if kl_max is not None else "SKIPPED",
            "grade": kld_grade,
            "gate_passed": kld_passed,
            "thresholds": {"gold_max_kl": 0.001, "silver_max_kl": 0.005},
            "summary": {"kl_max": kl_max, "overall_grade": kld_grade, "gate_passed": kld_passed},
            "arms": [],
        },
        "roofline": {
            "hardware": {
                "gpu_name": "AMD Radeon RX 7800 XT",
                "arch": "gfx1101",
                "peak_bw_gb_s": 624.0,
                "sustained_bw_gb_s": 510.0,
                "fp16_wmma_peak_tflops": 74.6,
                "fp16_wmma_212w_tflops": 67.1,
            },
            "model_workload": {"decode_regime": "memory_bandwidth_bound"},
            "decode": {
                "measured_tok_s": decode_tok_s,
                "achieved_bw_gb_s": achieved_bw_gb_s,
                "peak_bw_util_pct": round((achieved_bw_gb_s / 624.0) * 100.0, 2),
                "sustained_bw_util_pct": round((achieved_bw_gb_s / 510.0) * 100.0, 2),
            },
            "prefill": {
                "measured_tok_s": prefill_tok_s,
                "achieved_tflops": achieved_tflops,
                "peak_tflops_util_pct": round((achieved_tflops / 74.6) * 100.0, 2),
                "sustained_212w_util_pct": round((achieved_tflops / 67.1) * 100.0, 2),
            },
        },
        "power_telemetry": {
            "source": "hwinfo64_sm2_live" if platform == "win11" else "rocm_smi",
            "yen_per_kwh": 31.0,
            "efficiency": {
                "gpu_tok_per_j": 0.72,
                "sys_ac_tok_per_j": sys_tok_per_j,
                "gpu_yen_per_1m_out_tok": 12.0,
                "sys_ac_yen_per_1m_out_tok": sys_yen_per_1m,
            },
        },
        "wddm_compliance": {
            "passed": wddm_passed,
            "limits": {"max_vram_gib": 14.5, "max_ram_gib": 25.5},
            "observed": {
                "peak_vram_gib": peak_vram_gib,
                "peak_ram_gib": peak_ram_gib,
                "shared_vram_spill_mib": shared_spill_mib,
                "ssd_read_mb_decode": ssd_read_mb,
                "hard_page_faults": hard_faults,
                "pagefile_delta_pct": pagefile_delta_pct,
            },
            "checks": {"zero_ssd_compliant": zero_ssd_ok},
            "violations": violations,
        },
    }
    if ddr5_bw_gb_s is not None:
        payload["measurement"]["ddr5_bw_gb_s"] = ddr5_bw_gb_s
    return payload


class TestKldClassificationAndRooflineMath(unittest.TestCase):
    def test_kld_thresholds_exact_boundaries(self) -> None:
        self.assertEqual(gen.classify_kld_grade(0.0), gen.GRADE_GOLD)
        self.assertEqual(gen.classify_kld_grade(0.001), gen.GRADE_GOLD)
        self.assertEqual(gen.classify_kld_grade(0.001001), gen.GRADE_SILVER)
        self.assertEqual(gen.classify_kld_grade(0.005), gen.GRADE_SILVER)
        self.assertEqual(gen.classify_kld_grade(0.005001), gen.GRADE_REJECT)
        self.assertEqual(gen.classify_kld_grade(None), gen.GRADE_SKIPPED)

    def test_roofline_efficiency_624_55_74_6(self) -> None:
        # 312.0 / 624.0 == 50.0%, 27.5 / 55.0 == 50.0%, 37.3 / 74.6 == 50.0%
        run = gen.parse_day0_report(
            _make_day0_payload(achieved_bw_gb_s=312.0, ddr5_bw_gb_s=27.5, achieved_tflops=37.3),
            source_path="win11_qwen4.json",
        )
        self.assertAlmostEqual(run.vram_peak_util_pct, 50.0, places=2)
        self.assertAlmostEqual(run.ddr5_peak_util_pct or 0.0, 50.0, places=2)
        self.assertAlmostEqual(run.wmma_peak_util_pct, 50.0, places=2)
        self.assertEqual(run.baseline_name, "base_w9")
        self.assertTrue(run.zero_ssd_passed)


class TestWin11VsLinuxDeltasAndRendering(unittest.TestCase):
    def test_os_delta_pairing_and_math(self) -> None:
        win = gen.parse_day0_report(
            _make_day0_payload(
                run_id="q4_win11",
                platform="win11",
                decode_tok_s=150.0,
                prefill_tok_s=5000.0,
                achieved_bw_gb_s=300.0,
                peak_vram_gib=14.10,
                sys_tok_per_j=0.45,
                sys_yen_per_1m=19.0,
                kl_max=0.00050,
            ),
            source_path="win11.json",
        )
        lin = gen.parse_day0_report(
            _make_day0_payload(
                run_id="q4_linux",
                platform="linux_rocm",
                decode_tok_s=165.0,
                prefill_tok_s=5500.0,
                achieved_bw_gb_s=330.0,
                peak_vram_gib=13.70,
                sys_tok_per_j=0.50,
                sys_yen_per_1m=17.0,
                kl_max=0.00048,
            ),
            source_path="linux_rocm.json",
        )
        deltas = gen.compute_os_deltas([win, lin])
        self.assertEqual(len(deltas), 1)
        d = deltas[0]
        self.assertAlmostEqual(d.decode_delta_tok_s, 15.0, places=2)
        self.assertAlmostEqual(d.decode_delta_pct or 0.0, 10.0, places=2)
        self.assertAlmostEqual(d.prefill_delta_tok_s, 500.0, places=2)
        self.assertAlmostEqual(d.prefill_delta_pct or 0.0, 10.0, places=2)
        self.assertAlmostEqual(d.vram_bw_delta_gb_s, 30.0, places=2)
        self.assertAlmostEqual(d.peak_vram_delta_gib or 0.0, -0.40, places=3)
        self.assertAlmostEqual(d.sys_yen_per_1m_delta, -2.0, places=2)
        self.assertAlmostEqual(d.kld_max_delta or 0.0, -0.00002, places=6)

    def test_markdown_and_static_html_badges_and_xss_escape(self) -> None:
        gold = gen.parse_day0_report(
            _make_day0_payload(run_id="gold_win11", platform="win11", model_name="Qwen4<script>alert(1)</script>", kl_max=0.0004),
            source_path="gold.json",
        )
        silver = gen.parse_day0_report(
            _make_day0_payload(run_id="silver_linux", platform="linux_rocm", model_name="Qwen4<script>alert(1)</script>", kl_max=0.0032, kld_grade="SILVER", verdict_status="PASS_SILVER"),
            source_path="silver.json",
        )
        reject = gen.parse_day0_report(
            _make_day0_payload(
                run_id="reject_ssd",
                platform="win11",
                model_name="Gemma5-MoE",
                kl_max=0.0091,
                kld_grade="REJECT",
                kld_passed=False,
                ssd_read_mb=12.5,
                wddm_passed=False,
                gate_passed=False,
                verdict_status="FAIL",
            ),
            source_path="reject.json",
        )

        md = gen.render_markdown_report([gold, silver, reject])
        self.assertIn("**GOLD** (`<= 0.001` vs `base_w9`)", md)
        self.assertIn("**SILVER** (`<= 0.005` vs `base_w9`)", md)
        self.assertIn("**REJECT** (`> 0.005` vs `base_w9`)", md)
        self.assertIn("624 GB/s", md)
        self.assertIn("55 GB/s", md)
        self.assertIn("74.6 TFLOPS", md)
        self.assertIn("Win11 vs Native Linux ROCm", md)
        self.assertIn("WDDM_SSD_DECODE_READ", md)

        doc = gen.render_html_report([gold, silver, reject])
        self.assertTrue(doc.startswith("<!DOCTYPE html>"))
        self.assertNotIn("<script>", doc.lower())
        self.assertIn("Qwen4&lt;script&gt;alert(1)&lt;/script&gt;", doc)
        self.assertIn("badge-gold", doc)
        self.assertIn("badge-silver", doc)
        self.assertIn("badge-reject", doc)
        self.assertIn("0-SSD PASS", doc)
        self.assertIn("0-SSD FAIL", doc)

    def test_cli_end_to_end_and_fail_on_reject(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w_file = root / "win11_run.json"
            l_file = root / "linux_run.json"
            bad_file = root / "bad_run.json"
            out_md = root / "out.md"
            out_html = root / "out.html"

            w_file.write_text(json.dumps(_make_day0_payload(run_id="w1", platform="win11")), encoding="utf-8")
            l_file.write_text(json.dumps(_make_day0_payload(run_id="l1", platform="linux_rocm", decode_tok_s=162.0)), encoding="utf-8")
            bad_file.write_text(
                json.dumps(_make_day0_payload(run_id="b1", kl_max=0.012, kld_grade="REJECT", kld_passed=False, gate_passed=False, verdict_status="FAIL")),
                encoding="utf-8",
            )

            rc_ok = gen.main(["--win11", str(w_file), "--linux", str(l_file), "--out-md", str(out_md), "--out-html", str(out_html), "--fail-on-reject", "--quiet"])
            self.assertEqual(rc_ok, 0)
            self.assertTrue(out_md.is_file())
            self.assertTrue(out_html.is_file())

            rc_fail = gen.main(["--input", str(bad_file), "--fail-on-reject", "--quiet"])
            self.assertEqual(rc_fail, 1)

            rc_self = gen.main(["--self-test"])
            self.assertEqual(rc_self, 0)


if __name__ == "__main__":
    unittest.main()
