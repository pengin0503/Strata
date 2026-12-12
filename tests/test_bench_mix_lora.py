#!/usr/bin/env python3
"""Unit tests for scripts/bench_mix_lora.py (RX 7800 XT LoRA A/B/C benchmark & KLD verifier)."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import bench_mix_lora as bml  # noqa: E402
from terminal.serve.mix_serve_adapter import (  # noqa: E402
    OS_VRAM_CAPS_MIB,
    PEAK_VRAM_SAFETY_MARGIN_MIB,
    estimate_lora_vram_mib,
)


def _write_fp32_bin(path: Path, values: list[float]) -> None:
    path.write_bytes(struct.pack(f"<{len(values)}f", *values))


class TestCommandAndEnvGeneration(unittest.TestCase):
    def test_rx7800xt_invariants_and_dual_os_caps(self) -> None:
        poisoned_env = {
            "PATH": "/usr/bin:/bin",
            "STRATA_DRIVE_TEMP": "/mnt/nvme/swap_bad",
            "STRATA_HC_Q8": "1",
            "STRATA_KV_FP8": "1",
        }
        expected_caps = {
            "win11-wddm": 14848,
            "linux-display": 15360,
            "linux-headless": 15872,
        }
        self.assertEqual(OS_VRAM_CAPS_MIB, expected_caps)

        for profile, expected_cap in expected_caps.items():
            plan = bml.build_bench_command(
                bml.BenchCase(name="base", loras=()),
                binary_path="./build/strata-mix",
                model_path="/models/Qwen4-35B-A3B-mix-s.strata",
                os_profile=profile,
                n_ctx=32768,
                kv_format="auto",
                n_gen=64,
                base_env=poisoned_env,
            )
            self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
            self.assertIn("STRATA_DRIVE_TEMP", plan.unset_env)
            self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
            self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
            self.assertEqual(plan.env["STRATA_HIP_SAFE_CAP_MIB"], str(expected_cap))
            self.assertEqual(plan.budget.safe_cap_mib, expected_cap)
            # Peak VRAM must stay below safe_cap - 512 MiB when fits_with_margin is True
            if plan.budget.fits_with_margin:
                self.assertLessEqual(
                    plan.budget.estimated_peak_mib,
                    expected_cap - PEAK_VRAM_SAFETY_MARGIN_MIB,
                )

    def test_fp8_kv_strictly_rejected(self) -> None:
        with self.assertRaises(ValueError):
            bml.build_bench_command(
                bml.BenchCase(name="base", loras=()),
                binary_path="./build/strata-mix",
                model_path="/models/mix.strata",
                kv_format="fp8",
            )

    def test_multi_lora_ordering_and_flags(self) -> None:
        case = bml.parse_case_spec(
            "stacked=/loras/japanese-fix-f16.gguf@1.0;/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf@0.8;/loras/style.lhl@0.5"
        )
        plan = bml.build_bench_command(
            case,
            binary_path="./build/strata-mix",
            model_path="/models/mix.strata",
            ple_path="/models/mix.ple",
            n_ctx=32768,
            kv_format="int8",
            os_profile="linux-display",
            n_gen=32,
            dump_logits_path="/tmp/stacked.logits.bin",
            base_env={"STRATA_DRIVE_TEMP": "/tmp/bad"},
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
        self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
        self.assertEqual(plan.env["STRATA_KV_FP8"], "0")

        # Verify exact LoRA flag sequence in argv
        lora_slice_idx = plan.argv.index("--lora")
        self.assertEqual(
            plan.argv[lora_slice_idx : lora_slice_idx + 8],
            [
                "--lora",
                "/loras/japanese-fix-f16.gguf",
                "--lora-scaled",
                "/loras/Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
                "0.8",
                "--lora-scaled",
                "/loras/style.lhl",
                "0.5",
            ],
        )
        self.assertIn("--dump-logits", plan.argv)
        self.assertEqual(plan.argv[plan.argv.index("--dump-logits") + 1], "/tmp/stacked.logits.bin")

        # Verify estimate_lora_vram_mib reuse (32 + 48 + 64 = 144 MiB heuristic)
        expected_lora_mib = estimate_lora_vram_mib(case.loras)
        self.assertEqual(plan.budget.lora_vram_mib, expected_lora_mib)
        self.assertAlmostEqual(expected_lora_mib, 144.0, places=2)

    def test_build_case_list_always_prepends_base(self) -> None:
        cases = bml.build_case_list(
            ["ja=/loras/ja.gguf@1.0", "dual=/loras/ja.gguf@1.0;/loras/omp-v3.gguf@0.8"]
        )
        self.assertEqual([c.name for c in cases], ["base", "ja", "dual"])
        self.assertEqual(cases[0].loras, ())

        with self.assertRaises(ValueError):
            bml.build_case_list(["base=/loras/illegal.gguf@1.0"])


class TestComputeLogitsKld(unittest.TestCase):
    def test_identical_logits_zero_kld_and_large_magnitude_stability(self) -> None:
        logits = [1000.0, 1002.5, 999.25, -500.0, 1001.0]
        res = bml.compute_logits_kld(logits, list(logits))
        self.assertEqual(res.vocab_size, 5)
        self.assertEqual(res.kld, 0.0)
        self.assertEqual(res.base_top1, 1)
        self.assertEqual(res.cand_top1, 1)
        self.assertTrue(res.top1_match)
        self.assertEqual(res.max_logit_diff, 0.0)
        self.assertEqual(res.mean_abs_logit_diff, 0.0)

    def test_shifted_logits_positive_finite_kld_and_analytical_match(self) -> None:
        base = [2.0, 1.0, 0.0, -1.0]
        cand = [1.5, 1.2, 0.3, -1.0]
        res = bml.compute_logits_kld(base, cand)

        # Analytical reference
        zb = sum(math.exp(x) for x in base)
        zc = sum(math.exp(x) for x in cand)
        p = [math.exp(x) / zb for x in base]
        q = [math.exp(x) / zc for x in cand]
        expected_kld = sum(pi * math.log(pi / qi) for pi, qi in zip(p, q))

        self.assertGreater(res.kld, 0.0)
        self.assertTrue(math.isfinite(res.kld))
        self.assertAlmostEqual(res.kld, expected_kld, places=10)
        self.assertTrue(res.top1_match)
        self.assertEqual(res.base_top1, 0)
        self.assertEqual(res.cand_top1, 0)
        self.assertAlmostEqual(res.max_logit_diff, 0.5, places=10)

    def test_top1_mismatch_detected(self) -> None:
        base = [3.0, 1.0, 0.5]
        cand = [0.5, 4.0, 0.2]
        res = bml.compute_logits_kld(base, cand)
        self.assertGreater(res.kld, 0.0)
        self.assertFalse(res.top1_match)
        self.assertEqual(res.base_top1, 0)
        self.assertEqual(res.cand_top1, 1)
        self.assertAlmostEqual(res.max_logit_diff, 3.0, places=6)

    def test_compare_logits_files_binary_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_bin = Path(tmp) / "base.bin"
            cand_bin = Path(tmp) / "cand.bin"
            _write_fp32_bin(base_bin, [1.0, 4.0, -2.0, 0.5])
            _write_fp32_bin(cand_bin, [1.0, 3.8, -1.9, 0.5])
            res = bml.compare_logits_files(str(base_bin), str(cand_bin))
            self.assertEqual(res.vocab_size, 4)
            self.assertTrue(res.top1_match)
            self.assertGreater(res.kld, 0.0)
            self.assertAlmostEqual(res.max_logit_diff, 0.2, places=5)

    def test_invalid_logits_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            bml.compute_logits_kld([], [])
        with self.assertRaises(ValueError):
            bml.compute_logits_kld([1.0, 2.0], [1.0])
        with self.assertRaises(ValueError):
            bml.compute_logits_kld([1.0, float("nan")], [1.0, 2.0])


class TestStdoutParserAndReports(unittest.TestCase):
    SAMPLE_STDOUT = """
PRE-LOAD VRAM: used=1024.5 MiB, free=15343.5 MiB / total=16368.0 MiB
GGUF LORA LOADED [1]: /loras/ja.gguf (pairs=80, split_qkv_gate=0, layers=40, lm_head_r=0, alpha=32.00, scale=1.000, +240.00 MiB FP16 VRAM)
GGUF LORA LOADED [2]: /loras/omp-v3.gguf (pairs=60, split_qkv_gate=30, layers=30, lm_head_r=0, alpha=16.00, scale=0.800, +48.12 MiB FP16 VRAM)
LORA LOADED: /loras/omp-v3.gguf (scale=0.8000, total_vram=288.12 MiB)
POST-INIT VRAM: used=13640.5 MiB, free=2727.5 MiB / total=16368.0 MiB
[mix] dynamic ubatch: used=14112 MiB cap=15360 MiB headroom=1248 MiB -> chunk=1536
--- METRICS ---
Prefill : 512 toks in 245.0 ms (0.48 ms/tok, 2089.8 tok/s)
Decode  : 128 toks (40 steps) in 1120.0 ms (8.75 ms/tok, 114.29 tok/s)
Spec    : K=auto(k1=10,k2=15,k3=10,k4=5), rounds=40, avg_tok/round=3.20, accept=73.3% (88/120)
0-SSD   : pswpin_delta=0, pswpout_delta=0 (OK)
"""

    def test_parse_strata_mix_stdout(self) -> None:
        m = bml.parse_strata_mix_stdout(self.SAMPLE_STDOUT)
        self.assertEqual(m.pp_tokens, 512)
        self.assertAlmostEqual(m.pp_ms or 0.0, 245.0, places=2)
        self.assertAlmostEqual(m.pp_tok_s or 0.0, 2089.8, places=2)
        self.assertEqual(m.tg_tokens, 128)
        self.assertAlmostEqual(m.tg_ms or 0.0, 1120.0, places=2)
        self.assertAlmostEqual(m.tg_tok_s or 0.0, 114.29, places=2)
        self.assertAlmostEqual(m.peak_vram_mib or 0.0, 14112.0, places=2)
        self.assertAlmostEqual(m.lora_vram_mib or 0.0, 288.12, places=2)
        self.assertAlmostEqual(m.mtp_accept_pct or 0.0, 73.3, places=2)
        self.assertAlmostEqual(m.mtp_avg_tok_round or 0.0, 3.20, places=2)
        self.assertEqual(m.pswpin_delta, 0)
        self.assertEqual(m.pswpout_delta, 0)

    def test_deltas_and_markdown_rendering(self) -> None:
        base_res = bml.BenchCaseResult(
            name="base",
            loras=[],
            budget={"estimated_peak_mib": 14000.0, "fits_with_margin": True},
            argv=["./build/strata-mix"],
            env_overrides={"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            unset_env=["STRATA_DRIVE_TEMP"],
            dry_run=False,
            metrics=bml.ParsedMetrics(
                pp_tok_s=2200.0, tg_tok_s=120.0, peak_vram_mib=13800.0, mtp_accept_pct=75.0
            ),
            logits_comparison=bml.LogitsComparison(
                vocab_size=100, kld=0.0, base_top1=5, cand_top1=5,
                top1_match=True, max_logit_diff=0.0, mean_abs_logit_diff=0.0,
            ),
        )
        cand_res = bml.BenchCaseResult(
            name="dual",
            loras=[{"path": "/loras/ja.gguf", "scale": 1.0}, {"path": "/loras/omp-v3.gguf", "scale": 0.8}],
            budget={"estimated_peak_mib": 14288.0, "fits_with_margin": True},
            argv=["./build/strata-mix", "--lora", "/loras/ja.gguf"],
            env_overrides={"STRATA_HC_Q8": "0", "STRATA_KV_FP8": "0"},
            unset_env=["STRATA_DRIVE_TEMP"],
            dry_run=False,
            metrics=bml.ParsedMetrics(
                pp_tok_s=2090.0, tg_tok_s=114.0, peak_vram_mib=14088.0, mtp_accept_pct=73.5
            ),
            logits_comparison=bml.LogitsComparison(
                vocab_size=100, kld=0.012345, base_top1=5, cand_top1=5,
                top1_match=True, max_logit_diff=0.42, mean_abs_logit_diff=0.03,
            ),
        )
        deltas = bml.compute_deltas_vs_base(base_res, cand_res)
        self.assertAlmostEqual(deltas["pp_tok_s_pct"] or 0.0, -5.0, places=2)
        self.assertAlmostEqual(deltas["tg_tok_s_pct"] or 0.0, -5.0, places=2)
        self.assertAlmostEqual(deltas["peak_vram_delta_mib"] or 0.0, 288.0, places=2)
        self.assertAlmostEqual(deltas["mtp_accept_rel_pct"] or 0.0, -2.0, places=2)

        report = {
            "meta": {
                "os_profile": "linux-display",
                "safe_cap_mib": 15360,
                "safety_margin_mib": 512.0,
                "ctx": 32768,
                "kv": "fp16",
                "n_gen": 64,
                "dry_run": False,
            },
            "cases": [
                {
                    "name": base_res.name,
                    "loras": base_res.loras,
                    "budget": base_res.budget,
                    "metrics": {
                        "pp_tok_s": 2200.0,
                        "tg_tok_s": 120.0,
                        "peak_vram_mib": 13800.0,
                        "mtp_accept_pct": 75.0,
                    },
                    "deltas_vs_base": bml.compute_deltas_vs_base(base_res, base_res),
                    "logits_comparison": {
                        "kld": 0.0,
                        "top1_match": True,
                        "base_top1": 5,
                        "cand_top1": 5,
                        "max_logit_diff": 0.0,
                    },
                },
                {
                    "name": cand_res.name,
                    "loras": cand_res.loras,
                    "budget": cand_res.budget,
                    "metrics": {
                        "pp_tok_s": 2090.0,
                        "tg_tok_s": 114.0,
                        "peak_vram_mib": 14088.0,
                        "mtp_accept_pct": 73.5,
                    },
                    "deltas_vs_base": deltas,
                    "logits_comparison": {
                        "kld": 0.012345,
                        "top1_match": True,
                        "base_top1": 5,
                        "cand_top1": 5,
                        "max_logit_diff": 0.42,
                    },
                },
            ],
        }
        md = bml.render_markdown_report(report)
        self.assertIn("| `base` |", md)
        self.assertIn("| `dual` |", md)
        self.assertIn("Q8_0 Savings (MiB)", md)
        self.assertIn("0-SSD", md)
        self.assertIn("(-5.00%)", md)
        self.assertIn("0.012345", md)
        self.assertIn("MATCH", md)


class TestCliEndToEnd(unittest.TestCase):
    def test_dry_run_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "out" / "report.json"
            md_out = Path(tmp) / "out" / "report.md"

            env = dict(os.environ)
            env["STRATA_DRIVE_TEMP"] = "/tmp/should_be_removed"
            env["STRATA_HC_Q8"] = "1"
            env["STRATA_KV_FP8"] = "1"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "bench_mix_lora.py"),
                    "--dry-run",
                    "--os-profile",
                    "linux-headless",
                    "--ctx",
                    "98304",
                    "--kv",
                    "int8",
                    "--n-gen",
                    "48",
                    "--prompt",
                    "151644,872,198",
                    "--case",
                    "ja=/models/loras/japanese-fix.gguf@1.0",
                    "--case",
                    "dual=/models/loras/japanese-fix.gguf@1.0;/models/loras/omp-v3-lora.gguf@0.8",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(data["meta"]["os_profile"], "linux-headless")
            self.assertEqual(data["meta"]["safe_cap_mib"], 15872)
            self.assertEqual(data["meta"]["kv"], "int8")
            self.assertTrue(data["meta"]["dry_run"])

            cases = data["cases"]
            self.assertEqual([c["name"] for c in cases], ["base", "ja", "dual"])
            self.assertEqual(cases[0]["logits_comparison"]["kld"], 0.0)

            for c in cases:
                self.assertNotIn("STRATA_DRIVE_TEMP", c["env_overrides"])
                self.assertIn("STRATA_DRIVE_TEMP", c["unset_env"])
                self.assertEqual(c["env_overrides"]["STRATA_HC_Q8"], "0")
                self.assertEqual(c["env_overrides"]["STRATA_KV_FP8"], "0")
                self.assertEqual(c["env_overrides"]["STRATA_HIP_SAFE_CAP_MIB"], "15872")

            dual_argv = cases[2]["argv"]
            idx = dual_argv.index("--lora")
            self.assertEqual(
                dual_argv[idx : idx + 5],
                [
                    "--lora",
                    "/models/loras/japanese-fix.gguf",
                    "--lora-scaled",
                    "/models/loras/omp-v3-lora.gguf",
                    "0.8",
                ],
            )
            self.assertGreater(
                cases[2]["budget"]["lora_vram_mib"],
                cases[1]["budget"]["lora_vram_mib"],
            )

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Dry-Run Sanitized Commands & Environment", md_text)
            self.assertIn("-u STRATA_DRIVE_TEMP", md_text)
            self.assertIn("STRATA_HC_Q8=0", md_text)
            self.assertIn("STRATA_KV_FP8=0", md_text)

    def test_compare_logits_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_bin = Path(tmp) / "base.bin"
            cand_bin = Path(tmp) / "cand.bin"
            json_out = Path(tmp) / "kld.json"
            _write_fp32_bin(base_bin, [0.1, 2.5, -0.4, 1.2])
            _write_fp32_bin(cand_bin, [0.1, 2.5, -0.4, 1.2])

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "bench_mix_lora.py"),
                    "--compare-logits",
                    str(base_bin),
                    str(cand_bin),
                    "--json-out",
                    str(json_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            payload = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertEqual(payload["kld"], 0.0)
            self.assertTrue(payload["top1_match"])
            self.assertEqual(payload["max_logit_diff"], 0.0)


class TestStackBenchProfilesAndInterference(unittest.TestCase):
    EXPECTED_PROFILES = (
        "base",
        "ja_fix_omp",
        "ja_lite_omp_antislop",
        "ja_fix_omp_swiftfly_stem",
        "ja_fix_omp_coding_max",
        "ja_fix_omp_all_alpha",
        "alpha-compounding-1000x",
    )

    def test_stack_bench_profiles_catalog_and_expansion(self) -> None:
        for name in self.EXPECTED_PROFILES:
            self.assertIn(name, bml.STACK_BENCH_PROFILES)

        cases = bml.build_cases_from_stack_profiles(["all"], lora_dir="/custom/loras")
        self.assertEqual([c.name for c in cases], list(self.EXPECTED_PROFILES))
        self.assertEqual(len(cases[0].loras), 0)
        self.assertEqual(len(cases[1].loras), 2)
        self.assertEqual(len(cases[2].loras), 5)
        self.assertEqual(len(cases[3].loras), 5)
        self.assertEqual(len(cases[4].loras), 4)
        self.assertEqual(len(cases[5].loras), 7)
        self.assertEqual(len(cases[6].loras), 7)

        for case in cases[1:]:
            for spec in case.loras:
                self.assertTrue(spec.path.startswith("/custom/loras/"))
                self.assertGreater(spec.scale, 0.0)
                self.assertIsNotNone(spec.vram_mib)

        # Subset selection always prepends base and supports comma-separated names
        subset = bml.build_cases_from_stack_profiles(
            ["ja_fix_omp_coding_max,ja_fix_omp"], lora_dir="/loras"
        )
        self.assertEqual([c.name for c in subset], ["base", "ja_fix_omp_coding_max", "ja_fix_omp"])

        with self.assertRaises(ValueError):
            bml.build_cases_from_stack_profiles(["nonexistent_profile"])

    def test_evaluate_stack_interference_pass_and_kld_warn(self) -> None:
        base_res = bml.BenchCaseResult(
            name="base",
            loras=[],
            budget={"estimated_peak_mib": 14000.0, "fits_with_margin": True},
            argv=["./build/strata-mix"],
            env_overrides={},
            unset_env=["STRATA_DRIVE_TEMP"],
            dry_run=False,
            metrics=bml.ParsedMetrics(
                pp_tok_s=2000.0, tg_tok_s=120.0, tg_tokens=200, peak_vram_mib=13800.0
            ),
            logits_comparison=bml.LogitsComparison(
                vocab_size=100, kld=0.0, base_top1=1, cand_top1=1,
                top1_match=True, max_logit_diff=0.0, mean_abs_logit_diff=0.0,
            ),
        )
        good_stack = bml.BenchCaseResult(
            name="ja_fix_omp_coding_max",
            loras=[{"path": f"/loras/a{i}.gguf", "scale": 0.8} for i in range(4)],
            budget={"estimated_peak_mib": 14338.0, "fits_with_margin": True},
            argv=["./build/strata-mix"],
            env_overrides={},
            unset_env=["STRATA_DRIVE_TEMP"],
            dry_run=False,
            metrics=bml.ParsedMetrics(
                pp_tok_s=1900.0, tg_tok_s=114.0, tg_tokens=150, peak_vram_mib=14138.0
            ),
            logits_comparison=bml.LogitsComparison(
                vocab_size=100, kld=0.08, base_top1=1, cand_top1=1,
                top1_match=True, max_logit_diff=0.35, mean_abs_logit_diff=0.02,
            ),
        )
        rep_ok = bml.evaluate_stack_interference(base_res, good_stack)
        self.assertEqual(rep_ok.case_name, "ja_fix_omp_coding_max")
        self.assertEqual(rep_ok.adapter_count, 4)
        self.assertFalse(rep_ok.kld_drift_flagged)
        self.assertEqual(rep_ok.status, "PASS")
        self.assertEqual(rep_ok.warnings, ())
        self.assertAlmostEqual(rep_ok.token_reduction_ratio or 0.0, 0.25, places=4)
        self.assertAlmostEqual(rep_ok.token_reduction_pct or 0.0, 25.0, places=2)
        self.assertAlmostEqual(rep_ok.pp_tok_s_overhead_pct or 0.0, 5.0, places=2)
        self.assertAlmostEqual(rep_ok.tg_tok_s_overhead_pct or 0.0, 5.0, places=2)

        # Excessive ΔKLD drift (> 0.15 nats) must flag WARN
        drifted_stack = {
            "name": "ja_fix_omp_all_alpha",
            "loras": [{"path": f"/loras/a{i}.gguf", "scale": 0.7} for i in range(7)],
            "metrics": {"pp_tok_s": 1760.0, "tg_tok_s": 102.0, "tg_tokens": 220},
            "logits_comparison": {"kld": 0.23, "top1_match": False},
        }
        rep_warn = bml.evaluate_stack_interference(base_res, drifted_stack)
        self.assertEqual(rep_warn.adapter_count, 7)
        self.assertTrue(rep_warn.kld_drift_flagged)
        self.assertEqual(rep_warn.status, "WARN")
        self.assertEqual(len(rep_warn.warnings), 1)
        self.assertIn("ΔKLD", rep_warn.warnings[0])
        self.assertAlmostEqual(rep_warn.token_reduction_ratio or 0.0, -0.1, places=4)
        self.assertAlmostEqual(rep_warn.pp_tok_s_overhead_pct or 0.0, 12.0, places=2)
        self.assertAlmostEqual(rep_warn.tg_tok_s_overhead_pct or 0.0, 15.0, places=2)

        # Missing metrics/KLD (e.g. dry-run non-base case) returns N/A without flagging
        empty_cand = {"name": "ja_fix_omp", "loras": [{}, {}], "metrics": {}, "logits_comparison": None}
        rep_na = bml.evaluate_stack_interference(base_res, empty_cand)
        self.assertEqual(rep_na.status, "N/A")
        self.assertFalse(rep_na.kld_drift_flagged)
        self.assertIsNone(rep_na.token_reduction_ratio)
        self.assertIsNone(rep_na.tg_tok_s_overhead_pct)

        with self.assertRaises(ValueError):
            bml.evaluate_stack_interference(base_res, good_stack, kld_warn_threshold=-0.01)

    def test_stack_profiles_dry_run_cli_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "stack_report.json"
            md_out = Path(tmp) / "stack_report.md"

            env = dict(os.environ)
            env["STRATA_DRIVE_TEMP"] = "/tmp/poison_swap"
            env["STRATA_HC_Q8"] = "1"
            env["STRATA_KV_FP8"] = "1"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "bench_mix_lora.py"),
                    "--dry-run",
                    "--stack-profile",
                    "all",
                    "--lora-dir",
                    "/models/alpha_loras",
                    "--os-profile",
                    "linux-headless",
                    "--ctx",
                    "32768",
                    "--kv",
                    "int8",
                    "--kld-warn-threshold",
                    "0.15",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertTrue(json_out.is_file())
            self.assertTrue(md_out.is_file())

            data = json.loads(json_out.read_text(encoding="utf-8"))
            self.assertTrue(data["meta"]["dry_run"])
            self.assertAlmostEqual(data["meta"]["kld_warn_threshold"], 0.15, places=4)

            cases = data["cases"]
            self.assertEqual([c["name"] for c in cases], list(self.EXPECTED_PROFILES))

            for c in cases:
                self.assertNotIn("STRATA_DRIVE_TEMP", c["env_overrides"])
                self.assertIn("STRATA_DRIVE_TEMP", c["unset_env"])
                self.assertEqual(c["env_overrides"]["STRATA_HC_Q8"], "0")
                self.assertEqual(c["env_overrides"]["STRATA_KV_FP8"], "0")
                self.assertIsNotNone(c["interference"])
                self.assertEqual(c["interference"]["kld_warn_threshold"], 0.15)
                self.assertFalse(c["interference"]["kld_drift_flagged"])

            # Verify VRAM estimates match profile stack progression
            vram_by_name = {c["name"]: c["budget"]["lora_vram_mib"] for c in cases}
            self.assertEqual(vram_by_name["base"], 0.0)
            self.assertAlmostEqual(vram_by_name["ja_fix_omp"], 288.0, places=2)
            self.assertAlmostEqual(vram_by_name["ja_lite_omp_antislop"], 109.0, places=2)
            self.assertAlmostEqual(vram_by_name["ja_fix_omp_swiftfly_stem"], 334.0, places=2)
            self.assertAlmostEqual(vram_by_name["ja_fix_omp_coding_max"], 338.0, places=2)
            self.assertAlmostEqual(vram_by_name["ja_fix_omp_all_alpha"], 520.0, places=2)
            self.assertAlmostEqual(vram_by_name["alpha-compounding-1000x"], 280.0, places=2)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("Multi-LoRA Stack Interference & Overhead", md_text)
            for name in self.EXPECTED_PROFILES:
                self.assertIn(f"`{name}`", md_text)




class TestKldParetoFrontierAndSweep(unittest.TestCase):
    def test_compute_kld_pareto_frontier_filters_dominated_and_infeasible(self) -> None:
        candidates = [
            ((0.0, 0.0), 0.00, 0.50),   # Pareto optimal (lowest KLD)
            ((0.5, 0.5), 0.04, 0.78),   # Pareto optimal
            ((0.6, 0.5), 0.06, 0.72),   # Dominated by (0.5, 0.5)
            ((1.0, 0.8), 0.11, 0.91),   # Pareto optimal & best under max_kld=0.15
            ((1.2, 1.0), 0.22, 0.96),   # Infeasible (> 0.15 nats)
        ]
        res = bml.compute_kld_pareto_frontier(
            candidates,
            max_kld=0.15,
            adapter_names=("ja_fix", "omp_v3"),
        )
        self.assertEqual(res.evaluated_count, 5)
        self.assertEqual(res.feasible_count, 4)
        self.assertEqual(res.adapter_names, ("ja_fix", "omp_v3"))
        self.assertEqual([p.scales for p in res.frontier], [(0.0, 0.0), (0.5, 0.5), (1.0, 0.8)])
        self.assertIsNotNone(res.optimal)
        assert res.optimal is not None
        self.assertEqual(res.optimal.scales, (1.0, 0.8))
        self.assertAlmostEqual(res.optimal.kld, 0.11, places=6)
        self.assertAlmostEqual(res.optimal.capability_score, 0.91, places=6)

        # Tighter max_kld=0.05 must exclude (1.0, 0.8) and select (0.5, 0.5)
        tight = bml.compute_kld_pareto_frontier(candidates, max_kld=0.05)
        self.assertEqual(tight.feasible_count, 2)
        assert tight.optimal is not None
        self.assertEqual(tight.optimal.scales, (0.5, 0.5))

    def test_compute_kld_pareto_frontier_with_grid_and_evaluator(self) -> None:
        grid = bml.generate_scale_grid(2, (0.0, 0.5, 1.0))
        self.assertEqual(len(grid), 9)

        def evaluator(scales: tuple[float, ...]) -> tuple[float, float]:
            s0, s1 = scales
            kld = 0.08 * (s0 ** 2) + 0.10 * (s1 ** 2)
            cap = 0.50 + 0.30 * s0 + 0.25 * s1
            return (round(kld, 6), round(cap, 6))

        res = bml.compute_kld_pareto_frontier(
            scale_grid=grid,
            evaluator=evaluator,
            max_kld=0.15,
        )
        self.assertEqual(res.evaluated_count, 9)
        # (1.0, 1.0) has kld=0.18 > 0.15, so feasible_count=8
        self.assertEqual(res.feasible_count, 8)
        assert res.optimal is not None
        # Among feasible points, (1.0, 0.5) has kld=0.105, cap=0.925 (best)
        self.assertEqual(res.optimal.scales, (1.0, 0.5))
        self.assertLessEqual(res.optimal.kld, 0.15)
        # Frontier must be strictly increasing in capability as KLD increases
        for a, b in zip(res.frontier, res.frontier[1:]):
            self.assertLessEqual(a.kld, b.kld)
            self.assertLess(a.capability_score, b.capability_score)

    def test_compute_kld_pareto_frontier_infeasible_and_validation(self) -> None:
        res = bml.compute_kld_pareto_frontier(
            [((1.0,), 0.25, 0.9), ((1.2,), 0.40, 0.95)],
            max_kld=0.15,
        )
        self.assertEqual(res.feasible_count, 0)
        self.assertEqual(res.frontier, ())
        self.assertIsNone(res.optimal)

        with self.assertRaises(ValueError):
            bml.compute_kld_pareto_frontier([], max_kld=-0.01)
        with self.assertRaises(ValueError):
            bml.compute_kld_pareto_frontier([((1.0,), -0.05, 0.5)], max_kld=0.15)
        with self.assertRaises(ValueError):
            bml.compute_kld_pareto_frontier()

    def test_parse_sweep_scales_spec_modes(self) -> None:
        # Per-adapter semicolon grid
        per_adapter = bml.parse_sweep_scales_spec("0.8,1.0;0.4,0.8", [1.0, 0.8])
        self.assertEqual(per_adapter, [(0.8, 0.4), (0.8, 0.8), (1.0, 0.4), (1.0, 0.8)])

        # Uniform multiplier mode for 7-LoRA stack
        base_7 = [1.0, 0.8, 0.7, 0.5, 0.8, 0.5, 0.5]
        uni = bml.parse_sweep_scales_spec("uniform:0.5,1.0", base_7)
        self.assertEqual(
            uni,
            [
                (0.5, 0.4, 0.35, 0.25, 0.4, 0.25, 0.25),
                (1.0, 0.8, 0.7, 0.5, 0.8, 0.5, 0.5),
            ],
        )

        # Default on 7-LoRA stack avoids 3^7 combinatorial blowup via uniform factors
        default_7 = bml.parse_sweep_scales_spec("default", base_7)
        self.assertEqual(len(default_7), 5)
        self.assertEqual(default_7[0], (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(default_7[-1], tuple(base_7))

    def test_sweep_scales_cli_dry_run_preserves_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_out = Path(tmp) / "sweep.json"
            md_out = Path(tmp) / "sweep.md"

            env = dict(os.environ)
            env["STRATA_DRIVE_TEMP"] = "/tmp/bad_ssd_swap"
            env["STRATA_HC_Q8"] = "1"
            env["STRATA_KV_FP8"] = "1"

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "bench_mix_lora.py"),
                    "--dry-run",
                    "--stack-profile",
                    "ja_fix_omp",
                    "--sweep-scales",
                    "0.5,1.0;0.4,0.8",
                    "--max-kld",
                    "0.15",
                    "--os-profile",
                    "win11-wddm",
                    "--json-out",
                    str(json_out),
                    "--md-out",
                    str(md_out),
                ],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(json_out.read_text(encoding="utf-8"))
            # base + 4 sweep combinations
            self.assertEqual(len(data["cases"]), 5)
            self.assertEqual(data["cases"][0]["name"], "base")
            self.assertIn("pareto_sweep", data)
            self.assertAlmostEqual(data["pareto_sweep"]["max_kld"], 0.15, places=4)

            for c in data["cases"]:
                self.assertNotIn("STRATA_DRIVE_TEMP", c["env_overrides"])
                self.assertIn("STRATA_DRIVE_TEMP", c["unset_env"])
                self.assertEqual(c["env_overrides"]["STRATA_HC_Q8"], "0")
                self.assertEqual(c["env_overrides"]["STRATA_KV_FP8"], "0")
                self.assertEqual(c["env_overrides"]["STRATA_HIP_SAFE_CAP_MIB"], "14848")

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("KLD-Pareto Scale Sweep Frontier", md_text)


class TestAlphaCompounding1000xAndReport(unittest.TestCase):
    def test_alpha_compounding_1000x_profile_and_hard_invariants(self) -> None:
        self.assertIn("alpha-compounding-1000x", bml.STACK_BENCH_PROFILES)
        profile = bml.STACK_BENCH_PROFILES["alpha-compounding-1000x"]
        settings = profile["settings"]
        assert isinstance(settings, dict)
        self.assertTrue(settings["orthogonalized"])
        self.assertEqual(settings["quantization"], "Q8_0")
        self.assertTrue(settings["fused_kernel"])
        self.assertAlmostEqual(float(settings["max_kld_nats"]), 0.15, places=4)

        cases = bml.build_cases_from_stack_profiles(["alpha-compounding-1000x"], lora_dir="/loras")
        self.assertEqual([c.name for c in cases], ["base", "alpha-compounding-1000x"])
        comp_case = cases[1]
        self.assertEqual(len(comp_case.loras), 7)

        poisoned_env = {
            "STRATA_DRIVE_TEMP": "/mnt/ssd/forbidden",
            "STRATA_HC_Q8": "1",
            "STRATA_KV_FP8": "1",
        }
        for os_profile, expected_cap in OS_VRAM_CAPS_MIB.items():
            plan = bml.build_bench_command(
                comp_case,
                binary_path="./build/strata-mix",
                model_path="/models/Qwen4-35B-A3B-mix-s.strata",
                os_profile=os_profile,
                n_ctx=32768,
                kv_format="int8",
                base_env=poisoned_env,
            )
            # Hard invariants preserved
            self.assertNotIn("STRATA_DRIVE_TEMP", plan.env)
            self.assertIn("STRATA_DRIVE_TEMP", plan.unset_env)
            self.assertEqual(plan.env["STRATA_HC_Q8"], "0")
            self.assertEqual(plan.env["STRATA_KV_FP8"], "0")
            self.assertEqual(plan.env["STRATA_HIP_SAFE_CAP_MIB"], str(expected_cap))
            # Compounding LoRA optimization flags applied
            self.assertEqual(plan.env["STRATA_LORA_ORTHO"], "1")
            self.assertEqual(plan.env["STRATA_LORA_Q8_0"], "1")
            self.assertEqual(plan.env["STRATA_LORA_FUSED"], "1")
            self.assertAlmostEqual(plan.budget.lora_vram_mib, 280.0, places=2)

        # Even if a case tries to override hard invariants via extra_env, they are blocked
        rogue_case = bml.BenchCase(
            name="rogue",
            loras=comp_case.loras,
            extra_env=(
                ("STRATA_DRIVE_TEMP", "/tmp/evil"),
                ("STRATA_HC_Q8", "1"),
                ("STRATA_KV_FP8", "1"),
                ("STRATA_HIP_SAFE_CAP_MIB", "99999"),
                ("STRATA_LORA_FUSED", "1"),
            ),
        )
        rogue_plan = bml.build_bench_command(
            rogue_case,
            binary_path="./build/strata-mix",
            model_path="/models/mix.strata",
            os_profile="linux-display",
        )
        self.assertNotIn("STRATA_DRIVE_TEMP", rogue_plan.env)
        self.assertEqual(rogue_plan.env["STRATA_HC_Q8"], "0")
        self.assertEqual(rogue_plan.env["STRATA_KV_FP8"], "0")
        self.assertEqual(rogue_plan.env["STRATA_HIP_SAFE_CAP_MIB"], "15360")
        self.assertEqual(rogue_plan.env["STRATA_LORA_FUSED"], "1")

    def test_render_compounding_report_throughput_headroom_and_kld(self) -> None:
        report = {
            "meta": {
                "os_profile": "linux-headless",
                "safe_cap_mib": 15872,
                "safety_margin_mib": 512.0,
                "ctx": 32768,
                "kv": "int8",
                "n_gen": 64,
                "dry_run": False,
                "kld_warn_threshold": 0.15,
            },
            "cases": [
                {
                    "name": "base",
                    "loras": [],
                    "budget": {"estimated_peak_mib": 13600.0, "fits_with_margin": True},
                    "metrics": {"pp_tok_s": 2200.0, "tg_tok_s": 120.0, "peak_vram_mib": 13500.0},
                    "deltas_vs_base": {"pp_tok_s_pct": 0.0, "tg_tok_s_pct": 0.0},
                    "logits_comparison": {"kld": 0.0, "top1_match": True},
                    "profile_settings": {},
                },
                {
                    "name": "alpha-compounding-1000x",
                    "loras": [{"path": f"/loras/a{i}.gguf", "scale": 0.8} for i in range(7)],
                    "budget": {"estimated_peak_mib": 13880.0, "fits_with_margin": True},
                    "metrics": {"pp_tok_s": 2156.0, "tg_tok_s": 117.6, "peak_vram_mib": 13780.0},
                    "deltas_vs_base": {"pp_tok_s_pct": -2.0, "tg_tok_s_pct": -2.0},
                    "logits_comparison": {"kld": 0.0625, "top1_match": True},
                    "profile_settings": {
                        "orthogonalized": True,
                        "quantization": "Q8_0",
                        "fused_kernel": True,
                        "max_kld_nats": 0.15,
                    },
                },
            ],
        }
        pareto = bml.compute_kld_pareto_frontier(
            [
                ((0.5, 0.5), 0.03, 0.80),
                ((1.0, 0.8), 0.0625, 0.94),
                ((1.2, 1.0), 0.19, 0.97),
            ],
            max_kld=0.15,
        )
        md = bml.render_compounding_report(report, pareto=pareto)
        self.assertIn("# RX 7800 XT Multi-LoRA Stack Benchmark Report", md)
        self.assertIn("Q8_0 Savings (MiB)", md)
        self.assertIn("0-SSD", md)
        self.assertIn("`0-SSD (unset STRATA_DRIVE_TEMP)`", md)
        self.assertIn("`STRATA_HC_Q8=0`", md)
        self.assertIn("`STRATA_KV_FP8=0`", md)
        self.assertIn("`orthogonalized=True`", md)
        self.assertIn("`quantization=Q8_0`", md)
        self.assertIn("`fused_kernel=True`", md)
        self.assertIn("`alpha-compounding-1000x`", md)
        # Headroom = 15872 - 13780 = +2092.0 MiB (>= 512 -> PASS)
        self.assertIn("+2092.0", md)
        self.assertIn("0.062500", md)
        self.assertIn("(-2.00%)", md)
        self.assertIn("KLD-Pareto Scale Sweep Frontier", md)
        self.assertIn("OPTIMAL", md)

    def test_compounding_report_cli_flag_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md_out = Path(tmp) / "compounding.md"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "bench_mix_lora.py"),
                    "--dry-run",
                    "--stack-profile",
                    "alpha-compounding-1000x",
                    "--compounding-report",
                    "--os-profile",
                    "linux-headless",
                    "--md-out",
                    str(md_out),
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("# RX 7800 XT Multi-LoRA Stack Benchmark Report", md_text)
            self.assertIn("`alpha-compounding-1000x`", md_text)
            self.assertIn("`quantization=Q8_0`", md_text)
            self.assertIn("ENFORCED", md_text)
            self.assertIn("(active)", md_text)


if __name__ == "__main__":
    unittest.main()
