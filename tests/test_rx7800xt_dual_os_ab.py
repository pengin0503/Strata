#!/usr/bin/env python3
"""Comprehensive unittest suite for Dual-OS RX 7800 XT A/B Gate Runner (R34-T2)."""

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

import rx7800xt_dual_os_ab as ab  # noqa: E402


def _make_baseline(profile_id: str = ab.PROFILE_WIN11_WDDM, **overrides) -> ab.RunMetrics:
    env = {"STRATA_HIP_GRAPH": "0", "STRATA_KV_FP8": "0", "STRATA_HC_Q8": "0"}
    if profile_id in ab.LINUX_OS_PROFILES:
        env["ROCR_VISIBLE_DEVICES"] = "0"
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
        swap_used_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=76.0,
        tdr_count=0,
        active_flags=(),
        env_vars=env,
    )
    defaults.update(overrides)
    return ab.RunMetrics(**defaults)


def _make_clean_candidate(
    flag_id: str = "W32_FUSED_GATE_PREFETCH",
    profile_id: str = ab.PROFILE_WIN11_WDDM,
    **overrides,
) -> ab.RunMetrics:
    step = ab.STEP_BY_FLAG.get(flag_id)
    env_var = step.env_var if step is not None else flag_id
    env = {
        "STRATA_HIP_GRAPH": "0",
        "STRATA_KV_FP8": "0",
        "STRATA_HC_Q8": "0",
        env_var: "1",
    }
    if profile_id in ab.LINUX_OS_PROFILES:
        env["ROCR_VISIBLE_DEVICES"] = "0"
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
        swap_used_mib=0.0,
        io_read_mib=0.0,
        t_mem_c=78.0,
        tdr_count=0,
        active_flags=(flag_id,),
        env_vars=env,
    )
    defaults.update(overrides)
    return ab.RunMetrics(**defaults)


class TestOSProfilesAndAutoDetection(unittest.TestCase):
    def test_strictly_separated_os_numeric_profiles(self) -> None:
        valid, errors = ab.validate_os_profiles(ab.OS_PROFILES)
        self.assertTrue(valid, f"OS profile validation failed: {errors}")

        win = ab.OS_PROFILES[ab.PROFILE_WIN11_WDDM]
        ldisp = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_DISPLAY]
        lhead = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_HEADLESS]

        # Strictly separated VRAM caps (never unified)
        self.assertEqual((win.vram_cap_mib, win.vram_cap_gib), (14848, 14.50))
        self.assertEqual((ldisp.vram_cap_mib, ldisp.vram_cap_gib), (15360, 15.00))
        self.assertEqual((lhead.vram_cap_mib, lhead.vram_cap_gib), (15872, 15.50))

        # Strictly separated RAM caps
        self.assertEqual((win.ram_soft_cap_gib, win.ram_hard_cap_gib), (24.50, 25.50))
        self.assertEqual((ldisp.ram_soft_cap_gib, ldisp.ram_hard_cap_gib), (25.50, 26.50))
        self.assertEqual((lhead.ram_soft_cap_gib, lhead.ram_hard_cap_gib), (25.50, 26.50))

        # HIP Graph policy separation
        self.assertFalse(win.hip_graph_allowed)
        self.assertTrue(ldisp.hip_graph_allowed)
        self.assertTrue(lhead.hip_graph_allowed)

    def test_auto_detection_windows_and_linux_variants(self) -> None:
        p_win = ab.detect_os_profile(platform_system="Windows", env={})
        self.assertEqual(p_win.profile_id, ab.PROFILE_WIN11_WDDM)

        p_ldisp_x11 = ab.detect_os_profile(platform_system="Linux", env={"DISPLAY": ":0"})
        self.assertEqual(p_ldisp_x11.profile_id, ab.PROFILE_LINUX_ROCM_DISPLAY)

        p_ldisp_wayland = ab.detect_os_profile(
            platform_system="Linux", env={"WAYLAND_DISPLAY": "wayland-0"}
        )
        self.assertEqual(p_ldisp_wayland.profile_id, ab.PROFILE_LINUX_ROCM_DISPLAY)

        p_lhead = ab.detect_os_profile(
            platform_system="Linux", env={}, display_attached=False
        )
        self.assertEqual(p_lhead.profile_id, ab.PROFILE_LINUX_ROCM_HEADLESS)

        p_ldisp_explicit = ab.detect_os_profile(
            platform_system="Linux", env={}, display_attached=True
        )
        self.assertEqual(p_ldisp_explicit.profile_id, ab.PROFILE_LINUX_ROCM_DISPLAY)

    def test_command_generation_pwsh_vs_bash(self) -> None:
        win_cmds = ab.build_os_commands(
            "W32_FUSED_GATE_PREFETCH", ab.OS_PROFILES[ab.PROFILE_WIN11_WDDM]
        )
        self.assertEqual(win_cmds["shell"], "pwsh")
        self.assertIn("pwsh -NoProfile", win_cmds["candidate"])
        self.assertIn(r"K:\Strata", win_cmds["candidate"])
        self.assertIn(r"K:\Models", win_cmds["candidate"])
        self.assertIn("--telemetry-hwinfo", win_cmds["candidate"])
        self.assertIn("$env:STRATA_HIP_GRAPH='0'", win_cmds["candidate"])

        for lid in ab.LINUX_OS_PROFILES:
            lcmds = ab.build_os_commands("STRATA_HIP_GRAPH", ab.OS_PROFILES[lid])
            self.assertEqual(lcmds["shell"], "bash")
            self.assertIn("bash -lc", lcmds["candidate"])
            self.assertIn("~/Strata", lcmds["candidate"])
            self.assertIn("/mnt/win_k/Models/", lcmds["candidate"])
            self.assertIn("--telemetry-sysfs", lcmds["candidate"])
            self.assertIn("ROCR_VISIBLE_DEVICES=0", lcmds["candidate"])
            self.assertIn("export STRATA_HIP_GRAPH=1", lcmds["candidate"])
            self.assertIn(
                "unset STRATA_DRIVE_TEMP GPU_MAX_HW_QUEUES HSA_OVERRIDE_GFX_VERSION",
                lcmds["candidate"],
            )


class TestOSSpecificCapsAndHipGraphPolicy(unittest.TestCase):
    def test_vram_boundary_separation_across_three_profiles(self) -> None:
        # 15,000 MiB: ROLLBACK on win11_wddm (>14,848), PROMOTE on linux_rocm_display (<=15,360)
        win = ab.OS_PROFILES[ab.PROFILE_WIN11_WDDM]
        ldisp = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_DISPLAY]
        lhead = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_HEADLESS]

        r_win = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(win.profile_id),
            _make_clean_candidate(profile_id=win.profile_id, vram_mib=15000.0),
            profile=win,
        )
        self.assertEqual(r_win.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("VRAM_CAP_EXCEEDED", [v.code for v in r_win.hard_violations])

        r_ldisp_ok = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(ldisp.profile_id),
            _make_clean_candidate(profile_id=ldisp.profile_id, vram_mib=15000.0),
            profile=ldisp,
        )
        self.assertEqual(r_ldisp_ok.verdict, ab.VERDICT_PROMOTE)

        # 15,600 MiB: ROLLBACK on linux_rocm_display (>15,360), PROMOTE on linux_rocm_headless (<=15,872)
        r_ldisp_fail = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(ldisp.profile_id),
            _make_clean_candidate(profile_id=ldisp.profile_id, vram_mib=15600.0),
            profile=ldisp,
        )
        self.assertEqual(r_ldisp_fail.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("VRAM_CAP_EXCEEDED", [v.code for v in r_ldisp_fail.hard_violations])

        r_lhead_ok = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(lhead.profile_id),
            _make_clean_candidate(profile_id=lhead.profile_id, vram_mib=15600.0),
            profile=lhead,
        )
        self.assertEqual(r_lhead_ok.verdict, ab.VERDICT_PROMOTE)

        # 15,873 MiB: ROLLBACK on linux_rocm_headless
        r_lhead_fail = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(lhead.profile_id),
            _make_clean_candidate(profile_id=lhead.profile_id, vram_mib=15873.0),
            profile=lhead,
        )
        self.assertEqual(r_lhead_fail.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("VRAM_CAP_EXCEEDED", [v.code for v in r_lhead_fail.hard_violations])

    def test_ram_soft_and_hard_cap_separation(self) -> None:
        win = ab.OS_PROFILES[ab.PROFILE_WIN11_WDDM]
        ldisp = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_DISPLAY]

        # 25.00 GiB: HOLD on win11_wddm (>24.50 soft), PROMOTE on linux_rocm_display (<=25.50 soft)
        r_win = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(win.profile_id),
            _make_clean_candidate(profile_id=win.profile_id, ram_gib=25.0),
            profile=win,
        )
        self.assertEqual(r_win.verdict, ab.VERDICT_HOLD)
        self.assertEqual([v.code for v in r_win.soft_violations], ["RAM_SOFT_CAP_EXCEEDED"])

        r_lin = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(ldisp.profile_id),
            _make_clean_candidate(profile_id=ldisp.profile_id, ram_gib=25.0),
            profile=ldisp,
        )
        self.assertEqual(r_lin.verdict, ab.VERDICT_PROMOTE)

        # 26.00 GiB: ROLLBACK on win11_wddm (>25.50 hard), HOLD on linux_rocm_display (>25.50 soft, <=26.50 hard)
        r_win_hard = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(win.profile_id),
            _make_clean_candidate(profile_id=win.profile_id, ram_gib=26.0),
            profile=win,
        )
        self.assertEqual(r_win_hard.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("RAM_HARD_CAP_EXCEEDED", [v.code for v in r_win_hard.hard_violations])

        r_lin_soft = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(ldisp.profile_id),
            _make_clean_candidate(profile_id=ldisp.profile_id, ram_gib=26.0),
            profile=ldisp,
        )
        self.assertEqual(r_lin_soft.verdict, ab.VERDICT_HOLD)
        self.assertEqual([v.code for v in r_lin_soft.soft_violations], ["RAM_SOFT_CAP_EXCEEDED"])

    def test_hip_graph_hard_rollback_on_win11_but_allowed_on_linux(self) -> None:
        win = ab.OS_PROFILES[ab.PROFILE_WIN11_WDDM]
        r_win = ab.evaluate_ab_run(
            "STRATA_HIP_GRAPH",
            _make_baseline(win.profile_id),
            _make_clean_candidate("STRATA_HIP_GRAPH", profile_id=win.profile_id),
            profile=win,
        )
        self.assertEqual(r_win.verdict, ab.VERDICT_ROLLBACK)
        codes = [v.code for v in r_win.hard_violations]
        self.assertIn("OS_FORBIDDEN_FLAG_ACTIVE", codes)
        self.assertIn("OS_UNSUPPORTED_STEP", codes)

        for lid in ab.LINUX_OS_PROFILES:
            prof = ab.OS_PROFILES[lid]
            r_lin = ab.evaluate_ab_run(
                "STRATA_HIP_GRAPH",
                _make_baseline(lid),
                _make_clean_candidate("STRATA_HIP_GRAPH", profile_id=lid),
                profile=prof,
            )
            self.assertEqual(r_lin.verdict, ab.VERDICT_PROMOTE)
            self.assertEqual(len(r_lin.hard_violations), 0)


class TestCommonHardGatesAndForbiddenFlags(unittest.TestCase):
    def _assert_rollback(
        self,
        cand: ab.RunMetrics,
        expected_code: str,
        profile_id: str = ab.PROFILE_WIN11_WDDM,
    ) -> None:
        prof = ab.OS_PROFILES[profile_id]
        report = ab.evaluate_ab_run(
            "W32_FUSED_GATE_PREFETCH",
            _make_baseline(profile_id),
            cand,
            profile=prof,
        )
        self.assertEqual(report.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn(expected_code, [v.code for v in report.hard_violations])

    def test_kld_vgpr_thermal_power_zero_ssd_and_tdr_gates(self) -> None:
        self._assert_rollback(_make_clean_candidate(kld=0.0011), "KLD_GOLD_EXCEEDED")
        self._assert_rollback(_make_clean_candidate(kld_p99_9=0.16), "KLD_P999_EXCEEDED")
        self._assert_rollback(_make_clean_candidate(top1=0.994), "TOP1_ACCURACY_BELOW_FLOOR")
        self._assert_rollback(_make_clean_candidate(vgpr_count=121), "VGPR_COUNT_EXCEEDED")
        self._assert_rollback(_make_clean_candidate(vgpr_spill_count=1), "VGPR_SPILL_NONZERO")
        self._assert_rollback(_make_clean_candidate(pagefile_mib=0.5), "PAGEFILE_NONZERO")
        self._assert_rollback(_make_clean_candidate(swap_used_mib=1.0), "SWAP_USED_NONZERO")
        self._assert_rollback(
            _make_clean_candidate(profile_id=ab.PROFILE_LINUX_ROCM_HEADLESS, swap_used_mib=0.25),
            "SWAP_USED_NONZERO",
            profile_id=ab.PROFILE_LINUX_ROCM_HEADLESS,
        )
        self._assert_rollback(_make_clean_candidate(io_read_mib=1.0), "IO_READ_NONZERO")
        self._assert_rollback(_make_clean_candidate(t_mem_c=84.1), "T_MEM_EXCEEDED")
        self._assert_rollback(_make_clean_candidate(avg_power_w=212.5), "POWER_CAP_EXCEEDED")
        self._assert_rollback(
            _make_clean_candidate(profile_id=ab.PROFILE_LINUX_ROCM_DISPLAY, avg_power_w=213.0),
            "POWER_CAP_EXCEEDED",
            profile_id=ab.PROFILE_LINUX_ROCM_DISPLAY,
        )
        self._assert_rollback(_make_clean_candidate(tdr_count=1), "TDR_DETECTED")

    def test_all_os_forbidden_flags_trigger_rollback_on_every_profile(self) -> None:
        forbidden_cases = [
            ("STRATA_KV_FP8", "1"),
            ("STRATA_HC_Q8", "1"),
            ("STRATA_DRIVE_TEMP", "/tmp/cache"),
            ("GPU_MAX_HW_QUEUES", "8"),
            ("HSA_OVERRIDE_GFX_VERSION", "11.0.1"),
        ]
        for pid in ab.SUPPORTED_OS_PROFILES:
            for flag, val in forbidden_cases:
                with self.subTest(profile=pid, flag=flag, val=val):
                    env = {
                        "STRATA_HIP_GRAPH": "0",
                        "STRATA_KV_FP8": "0",
                        "STRATA_HC_Q8": "0",
                        "STRATA_W32_FUSED_GATE_PREFETCH": "1",
                        flag: val,
                    }
                    self._assert_rollback(
                        _make_clean_candidate(profile_id=pid, env_vars=env),
                        "FORBIDDEN_FLAG_ACTIVE",
                        profile_id=pid,
                    )

    def test_economics_at_31_jpy_per_kwh(self) -> None:
        base = _make_baseline(effective_answer_tok_s=50.0, avg_power_w=200.0)
        cand = _make_clean_candidate(effective_answer_tok_s=55.0, avg_power_w=190.0)
        econ = ab.compute_economics(base, cand)
        self.assertEqual(econ.electricity_rate_jpy_per_kwh, 31.0)
        self.assertAlmostEqual(econ.tok_per_s_per_w_baseline, 0.25, places=6)
        self.assertAlmostEqual(econ.tok_per_s_per_w_candidate, 55.0 / 190.0, places=6)
        self.assertLess(econ.jpy_per_20_turn_task_candidate, econ.jpy_per_20_turn_task_baseline)
        self.assertLess(econ.jpy_per_20_turn_task_delta, 0.0)


class TestDualOSPhase2Ladder(unittest.TestCase):
    def test_master_ladder_16_hip_2_runtime_1_linux_hip_graph(self) -> None:
        valid, errors = ab.validate_ladder_order(ab.PHASE2_LADDER)
        self.assertTrue(valid, f"Ladder errors: {errors}")

        hip_steps = [s for s in ab.PHASE2_LADDER if s.layer == "hip"]
        runtime_steps = [s for s in ab.PHASE2_LADDER if s.layer == "runtime_optin"]
        linux_optin_steps = [s for s in ab.PHASE2_LADDER if s.layer == "linux_optin"]

        self.assertEqual(len(hip_steps), 16)
        self.assertEqual(len(runtime_steps), 2)
        self.assertEqual(len(linux_optin_steps), 1)
        self.assertEqual(len(ab.PHASE2_LADDER), 19)

        by_round = {}
        for s in hip_steps:
            by_round[s.round_id] = by_round.get(s.round_id, 0) + 1
        self.assertEqual(by_round, {"R31": 9, "R32": 2, "R33": 4, "R34": 1})

        # Windows excludes Linux-only steps; Linux includes all 19
        win_ladder = ab.get_ladder_for_os(ab.PROFILE_WIN11_WDDM)
        win_ids = {s.flag_id for s in win_ladder}
        self.assertNotIn("STRATA_HIP_GRAPH", win_ids)
        self.assertNotIn("LINUX_KFD_FASTPATH", win_ids)
        self.assertEqual(len(win_ladder), 17)

        for lid in ab.LINUX_OS_PROFILES:
            lin_ladder = ab.get_ladder_for_os(lid)
            lin_ids = {s.flag_id for s in lin_ladder}
            self.assertIn("STRATA_HIP_GRAPH", lin_ids)
            self.assertIn("LINUX_KFD_FASTPATH", lin_ids)
            self.assertEqual(len(lin_ladder), 19)

    def test_mutual_exclusion_kv_quant_codecs(self) -> None:
        prof = ab.OS_PROFILES[ab.PROFILE_LINUX_ROCM_HEADLESS]
        cand = _make_clean_candidate(
            flag_id="OCTAVE_K3V4",
            profile_id=prof.profile_id,
            active_flags=("OCTAVE_K3V4", "SBKV_SPECTRAL_TURBO"),
            env_vars={
                "STRATA_HIP_GRAPH": "0",
                "STRATA_KV_FP8": "0",
                "STRATA_HC_Q8": "0",
                "STRATA_OCTAVE_K3V4": "1",
                "STRATA_SBKV_SPECTRAL_TURBO": "1",
            },
        )
        report = ab.evaluate_ab_run(
            "OCTAVE_K3V4", _make_baseline(prof.profile_id), cand, profile=prof
        )
        self.assertEqual(report.verdict, ab.VERDICT_ROLLBACK)
        self.assertIn("MUTUAL_EXCLUSION_CONFLICT", [v.code for v in report.hard_violations])


class TestCLIDualOSExecution(unittest.TestCase):
    SCRIPT_PATH = TOOLS_DIR / "rx7800xt_dual_os_ab.py"

    def test_cli_hardware_free_json_passes_for_all_os_options(self) -> None:
        expected_vram = {
            ab.PROFILE_WIN11_WDDM: 14848,
            ab.PROFILE_LINUX_ROCM_DISPLAY: 15360,
            ab.PROFILE_LINUX_ROCM_HEADLESS: 15872,
        }
        expected_steps = {
            ab.PROFILE_WIN11_WDDM: 17,
            ab.PROFILE_LINUX_ROCM_DISPLAY: 19,
            ab.PROFILE_LINUX_ROCM_HEADLESS: 19,
        }

        for os_arg in ab.CLI_OS_CHOICES:
            with self.subTest(os_arg=os_arg):
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(self.SCRIPT_PATH),
                        "--os",
                        os_arg,
                        "--hardware-free",
                        "--json",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"os={os_arg} stderr: {proc.stderr}")
                data = json.loads(proc.stdout)
                self.assertEqual(data["task_id"], "R34-T2")
                self.assertEqual(data["status"], "PASS")
                self.assertTrue(data["os_profiles_valid"])
                self.assertEqual(data["ladder_summary"]["master_hip_prototypes"], 16)
                self.assertEqual(data["ladder_summary"]["master_runtime_optin"], 2)
                self.assertEqual(data["ladder_summary"]["master_linux_optin"], 1)

                resolved_id = data["os_profile"]["profile_id"]
                self.assertIn(resolved_id, ab.SUPPORTED_OS_PROFILES)
                self.assertEqual(data["hardware_target"]["vram_cap_mib"], expected_vram[resolved_id])
                self.assertEqual(len(data["ab_results"]), expected_steps[resolved_id])
                self.assertTrue(all(r["verdict"] == "PROMOTE" for r in data["ab_results"]))

    def test_cli_evaluate_json_files_linux_hip_graph(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            base_path = Path(tmpdir) / "base.json"
            cand_path = Path(tmpdir) / "cand.json"
            base_path.write_text(
                json.dumps(_make_baseline(ab.PROFILE_LINUX_ROCM_HEADLESS).to_dict()),
                encoding="utf-8",
            )
            cand_path.write_text(
                json.dumps(
                    _make_clean_candidate(
                        "STRATA_HIP_GRAPH", profile_id=ab.PROFILE_LINUX_ROCM_HEADLESS
                    ).to_dict()
                ),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [
                    sys.executable,
                    str(self.SCRIPT_PATH),
                    "--os",
                    "linux_rocm_headless",
                    "--baseline-json",
                    str(base_path),
                    "--candidate-json",
                    str(cand_path),
                    "--step",
                    "STRATA_HIP_GRAPH",
                    "--json",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            data = json.loads(proc.stdout)
            self.assertEqual(data["mode"], "evaluate")
            self.assertEqual(data["os_profile"], "linux_rocm_headless")
            self.assertEqual(data["result"]["verdict"], "PROMOTE")


if __name__ == "__main__":
    unittest.main()
