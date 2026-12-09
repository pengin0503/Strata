#!/usr/bin/env python3
"""Comprehensive unittest suite for RX 7800 XT First-Boot A/B Gate Runner (R33-T9)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS_DIR = Path(__file__).resolve().parent.parent / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_first_boot_ab as ab  # noqa: E402


def _make_baseline(**overrides) -> ab.RunMetrics:
    defaults = dict(
        effective_answer_tok_s=50.0,
        avg_power_w=200.0,
        kld=0.0,
        kld_p99_9=0.0,
        top1=1.0,
        vgpr_count=96,
        vgpr_spill_count=0,
        vram_mib=14100.0,
        ram_gib=20.0,
        pagefile_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=76.0,
        tdr_count=0,
        active_flags=(),
        env_vars={"STRATA_HIP_GRAPH": "0", "STRATA_KV_FP8": "0", "STRATA_HC_Q8": "0"},
    )
    defaults.update(overrides)
    return ab.RunMetrics(**defaults)


def _make_clean_candidate(flag_id: str = "W32_FUSED_GATE_PREFETCH", **overrides) -> ab.RunMetrics:
    defaults = dict(
        effective_answer_tok_s=54.0,  # +8.0% gain
        avg_power_w=195.0,
        kld=0.0002,
        kld_p99_9=0.05,
        top1=0.999,
        vgpr_count=112,
        vgpr_spill_count=0,
        vram_mib=14200.0,
        ram_gib=20.5,
        pagefile_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=78.0,
        tdr_count=0,
        active_flags=(flag_id,),
        env_vars={
            "STRATA_HIP_GRAPH": "0",
            "STRATA_KV_FP8": "0",
            "STRATA_HC_Q8": "0",
            f"STRATA_{flag_id}": "1",
        },
    )
    defaults.update(overrides)
    return ab.RunMetrics(**defaults)


class TestPromoteAndHoldVerdicts(unittest.TestCase):
    def test_promote_on_clean_gain_passing_all_gates(self) -> None:
        base = _make_baseline()
        cand = _make_clean_candidate("W32_FUSED_GATE_PREFETCH")
        report = ab.evaluate_ab_run("W32_FUSED_GATE_PREFETCH", base, cand)

        self.assertEqual(report.verdict, ab.VERDICT_PROMOTE)
        self.assertEqual(len(report.hard_violations), 0)
        self.assertEqual(len(report.soft_violations), 0)
        self.assertAlmostEqual(report.economics.effective_answer_tok_s_delta, 4.0, places=4)
        self.assertAlmostEqual(report.economics.effective_answer_tok_s_delta_pct, 8.0, places=4)
        self.assertGreater(report.economics.tok_per_s_per_w_delta, 0.0)
        self.assertLess(report.economics.jpy_per_20_turn_task_delta, 0.0)
        self.assertEqual(report.economics.electricity_rate_jpy_per_kwh, 31.0)
        self.assertIn("pwsh", report.powershell_commands["candidate"])
        self.assertIn("STRATA_W32_FUSED_GATE_PREFETCH", report.powershell_commands["candidate"])

    def test_hold_on_neutral_gain(self) -> None:
        base = _make_baseline(effective_answer_tok_s=50.0)
        cand = _make_clean_candidate(effective_answer_tok_s=50.1)  # +0.2% < +0.5% threshold
        report = ab.evaluate_ab_run("W32_FUSED_GATE_PREFETCH", base, cand)
        self.assertEqual(report.verdict, ab.VERDICT_HOLD)
        self.assertEqual(len(report.hard_violations), 0)

    def test_hold_on_ram_soft_cap_only(self) -> None:
        base = _make_baseline()
        cand = _make_clean_candidate(ram_gib=25.0)  # > 24.50 soft, <= 25.50 hard
        report = ab.evaluate_ab_run("W32_FUSED_GATE_PREFETCH", base, cand)
        self.assertEqual(report.verdict, ab.VERDICT_HOLD)
        self.assertEqual(len(report.hard_violations), 0)
        self.assertEqual([v.code for v in report.soft_violations], ["RAM_SOFT_CAP_EXCEEDED"])


class TestHardGateRollbackViolations(unittest.TestCase):
    def _assert_rollback(self, cand: ab.RunMetrics, expected_code: str) -> None:
        base = _make_baseline()
        report = ab.evaluate_ab_run("W32_FUSED_GATE_PREFETCH", base, cand)
        self.assertEqual(report.verdict, ab.VERDICT_ROLLBACK)
        codes = [v.code for v in report.hard_violations]
        self.assertIn(expected_code, codes)

    def test_rollback_on_kld_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(kld=0.0011), "KLD_GOLD_EXCEEDED")

    def test_rollback_on_kld_p999_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(kld_p99_9=0.16), "KLD_P999_EXCEEDED")

    def test_rollback_on_top1_below_floor(self) -> None:
        self._assert_rollback(_make_clean_candidate(top1=0.994), "TOP1_ACCURACY_BELOW_FLOOR")

    def test_rollback_on_vgpr_count_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(vgpr_count=121), "VGPR_COUNT_EXCEEDED")

    def test_rollback_on_vgpr_spill_nonzero(self) -> None:
        self._assert_rollback(_make_clean_candidate(vgpr_spill_count=1), "VGPR_SPILL_NONZERO")

    def test_rollback_on_vram_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(vram_mib=14849.0), "VRAM_CAP_EXCEEDED")

    def test_rollback_on_ram_hard_cap_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(ram_gib=25.51), "RAM_HARD_CAP_EXCEEDED")

    def test_rollback_on_pagefile_nonzero(self) -> None:
        self._assert_rollback(_make_clean_candidate(pagefile_mib=0.5), "PAGEFILE_NONZERO")

    def test_rollback_on_io_read_nonzero(self) -> None:
        self._assert_rollback(_make_clean_candidate(io_read_mib=1.0), "IO_READ_NONZERO")

    def test_rollback_on_t_mem_exceeded(self) -> None:
        self._assert_rollback(_make_clean_candidate(t_mem_c=84.1), "T_MEM_EXCEEDED")

    def test_rollback_on_tdr_nonzero(self) -> None:
        self._assert_rollback(_make_clean_candidate(tdr_count=1), "TDR_DETECTED")

    def test_rollback_on_forbidden_flags(self) -> None:
        for flag, val in [
            ("STRATA_KV_FP8", "1"),
            ("STRATA_HC_Q8", "1"),
            ("STRATA_HIP_GRAPH", "1"),
            ("STRATA_DRIVE_TEMP", "C:\\temp"),
            ("STRATA_DRIVE_TEMP", "0"),
        ]:
            with self.subTest(flag=flag, val=val):
                env = {
                    "STRATA_HIP_GRAPH": "0",
                    "STRATA_KV_FP8": "0",
                    "STRATA_HC_Q8": "0",
                    flag: val,
                }
                self._assert_rollback(
                    _make_clean_candidate(env_vars=env),
                    "FORBIDDEN_FLAG_ACTIVE",
                )

    def test_rollback_on_throughput_regression(self) -> None:
        self._assert_rollback(
            _make_clean_candidate(effective_answer_tok_s=49.0),  # -2.0% regression
            "THROUGHPUT_REGRESSION",
        )


class TestPhase2LadderAndMutualExclusion(unittest.TestCase):
    def test_exact_15_hip_prototypes_and_2_runtime_optin(self) -> None:
        valid, errors = ab.validate_ladder_order(ab.PHASE2_LADDER)
        self.assertTrue(valid, f"Ladder validation errors: {errors}")

        hip_steps = [s for s in ab.PHASE2_LADDER if s.layer == "hip"]
        runtime_steps = [s for s in ab.PHASE2_LADDER if s.layer == "runtime_optin"]
        self.assertEqual(len(hip_steps), 15)
        self.assertEqual(len(runtime_steps), 2)

        by_round = {}
        for s in hip_steps:
            by_round[s.round_id] = by_round.get(s.round_id, 0) + 1
        self.assertEqual(by_round, {"R31": 9, "R32": 2, "R33": 4})

        all_ids = {s.flag_id for s in ab.PHASE2_LADDER}
        for required in (
            "MRCS_COUPLED_SPEC",
            "ZRGDN_RADIX_STATETIER",
            "SBKV_SPECTRAL_TURBO",
            "W32_FUSED_GATE_PREFETCH",
            "STRATA_THINKING_BUDGET_V2",
            "STRATA_EG_STCS",
            "OCTAVE_K3V4",
            "TURBOQUANT_POLAR_QJL",
        ):
            self.assertIn(required, all_ids)

    def test_exact_tier_ordering_foundation_then_mall_spec_then_kv_quant(self) -> None:
        tier_indices = [ab.TIER_RANK[s.tier] for s in ab.PHASE2_LADDER]
        self.assertEqual(tier_indices, sorted(tier_indices))

        foundation_steps = [s for s in ab.PHASE2_LADDER if s.tier == ab.TIER_FOUNDATION_ZERO_KLD]
        mall_spec_steps = [s for s in ab.PHASE2_LADDER if s.tier == ab.TIER_MALL_SPEC]
        kv_quant_steps = [s for s in ab.PHASE2_LADDER if s.tier == ab.TIER_KV_QUANT]

        self.assertTrue(all(s.expected_delta_kld == 0.0 for s in foundation_steps))
        self.assertLess(max(s.step_index for s in foundation_steps), min(s.step_index for s in mall_spec_steps))
        self.assertLess(max(s.step_index for s in mall_spec_steps), min(s.step_index for s in kv_quant_steps))

    def test_mutual_exclusion_conflict_octave_and_turboquant(self) -> None:
        base = _make_baseline()
        cand = _make_clean_candidate(
            flag_id="OCTAVE_K3V4",
            active_flags=("OCTAVE_K3V4", "TURBOQUANT_POLAR_QJL"),
            env_vars={
                "STRATA_HIP_GRAPH": "0",
                "STRATA_KV_FP8": "0",
                "STRATA_HC_Q8": "0",
                "STRATA_OCTAVE_K3V4": "1",
                "STRATA_TURBOQUANT_POLAR_QJL": "1",
            },
        )
        report = ab.evaluate_ab_run("OCTAVE_K3V4", base, cand)
        self.assertEqual(report.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("MUTUAL_EXCLUSION_CONFLICT", [v.code for v in report.hard_violations])

    def test_mutual_exclusion_detected_via_env_vars_alone(self) -> None:
        base = _make_baseline()
        cand = _make_clean_candidate(
            flag_id="SBKV_SPECTRAL_TURBO",
            active_flags=(),
            env_vars={
                "STRATA_HIP_GRAPH": "0",
                "STRATA_KV_FP8": "0",
                "STRATA_HC_Q8": "0",
                "STRATA_SBKV_SPECTRAL_TURBO": "1",
                "STRATA_TURBOQUANT_POLAR_QJL": "1",
            },
        )
        report = ab.evaluate_ab_run("SBKV_SPECTRAL_TURBO", base, cand)
        self.assertEqual(report.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("MUTUAL_EXCLUSION_CONFLICT", [v.code for v in report.hard_violations])


class TestCLIHardwareFreeAndJsonSchema(unittest.TestCase):
    SCRIPT_PATH = TOOLS_DIR / "rx7800xt_first_boot_ab.py"

    def test_cli_hardware_free_json_exit_zero_and_valid_schema(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(self.SCRIPT_PATH), "--hardware-free", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        data = json.loads(proc.stdout)

        self.assertEqual(data["schema_version"], ab.SCHEMA_VERSION)
        self.assertEqual(data["task_id"], "R33-T9")
        self.assertEqual(data["mode"], "hardware_free")
        self.assertEqual(data["status"], "PASS")
        self.assertEqual(data["hardware_target"]["arch"], "gfx1101")
        self.assertEqual(data["hardware_target"]["vram_wddm_cap_mib"], 14848)
        self.assertEqual(data["hardware_target"]["electricity_rate_jpy_per_kwh"], 31.0)
        self.assertEqual(data["ladder_summary"]["hip_prototypes"], 15)
        self.assertEqual(data["ladder_summary"]["runtime_optin"], 2)
        self.assertEqual(data["ladder_summary"]["total_steps"], 17)
        self.assertEqual(len(data["ab_results"]), 17)
        self.assertTrue(all(r["verdict"] == "PROMOTE" for r in data["ab_results"]))
        self.assertIn("baseline_command", data["powershell_plan"])
        self.assertEqual(len(data["powershell_plan"]["step_commands"]), 17)

    def test_cli_dry_run_single_step_json(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(self.SCRIPT_PATH),
                "--dry-run",
                "--step",
                "MRCS_COUPLED_SPEC",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
        data = json.loads(proc.stdout)
        self.assertEqual(data["mode"], "dry_run")
        self.assertEqual(len(data["ab_results"]), 1)
        self.assertEqual(data["ab_results"][0]["flag_id"], "MRCS_COUPLED_SPEC")

    def test_cli_evaluate_json_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "base.json"
            cand_path = Path(tmpdir) / "cand.json"
            base_path.write_text(json.dumps(_make_baseline().to_dict()), encoding="utf-8")
            cand_path.write_text(
                json.dumps(_make_clean_candidate("ZRGDN_RADIX_STATETIER").to_dict()),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.SCRIPT_PATH),
                    "--baseline-json",
                    str(base_path),
                    "--candidate-json",
                    str(cand_path),
                    "--step",
                    "ZRGDN_RADIX_STATETIER",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["mode"], "evaluate")
            self.assertEqual(data["result"]["verdict"], "PROMOTE")


if __name__ == "__main__":
    unittest.main()
