#!/usr/bin/env python3
"""Hardware-free unit tests for tools/rx7800xt_dual_os_vram_packer.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import rx7800xt_dual_os_vram_packer as packer  # noqa: E402


class TestDualOsVramPacker(unittest.TestCase):
    def test_strict_os_profile_separation(self) -> None:
        sep = packer.assert_strict_profile_separation()
        self.assertTrue(sep["strictly_separated"])
        self.assertEqual(sep["distinct_vram_caps_mib"], [14_848.0, 15_360.0, 15_872.0])
        self.assertEqual(sep["win11_to_linux_display_delta_mib"], 512.0)
        self.assertEqual(sep["win11_to_linux_headless_delta_mib"], 1_024.0)

        self.assertEqual(packer.WIN11_WDDM_PROFILE.ram_soft_cap_gib, 24.50)
        self.assertEqual(packer.WIN11_WDDM_PROFILE.ram_hard_cap_gib, 25.50)
        self.assertEqual(packer.LINUX_ROCM_DISPLAY_PROFILE.ram_soft_cap_gib, 25.50)
        self.assertEqual(packer.LINUX_ROCM_DISPLAY_PROFILE.ram_hard_cap_gib, 26.50)
        self.assertEqual(packer.LINUX_ROCM_HEADLESS_PROFILE.ram_soft_cap_gib, 25.50)
        self.assertEqual(packer.LINUX_ROCM_HEADLESS_PROFILE.ram_hard_cap_gib, 26.50)

    def test_qwen4_mrcs_and_kv_budget(self) -> None:
        self.assertAlmostEqual(packer.QWEN4_SPEC.mall.total_mrcs_mib, 62.625, places=6)
        self.assertLessEqual(packer.QWEN4_SPEC.mall.total_mrcs_mib, packer.MALL_CAPACITY_MIB)
        self.assertEqual(packer.QWEN4_SPEC.kv_bytes_per_token, 3_520)
        self.assertAlmostEqual(packer.QWEN4_SPEC.kv_cache_mib(256 * 1024), 880.0, places=6)
        self.assertAlmostEqual(packer.QWEN4_SPEC.kv_cache_mib(384 * 1024), 1_320.0, places=6)
        self.assertAlmostEqual(packer.QWEN4_SPEC.kv_cache_mib(512 * 1024), 1_760.0, places=6)

    def test_all_seven_configurations_satisfy_invariants(self) -> None:
        report = packer.build_report("all")
        self.assertTrue(report["all_invariants_passed"])
        total_strategies = 0
        for pid in packer.PROFILE_ORDER:
            pdata = report["profiles"][pid]
            self.assertTrue(pdata["all_strategies_passed"])
            for strat in pdata["strategies"]:
                total_strategies += 1
                proof = strat["proof"]
                self.assertTrue(proof["vram_within_cap"])
                self.assertTrue(proof["mall_within_cap"])
                self.assertTrue(proof["ram_within_soft_cap"])
                self.assertTrue(proof["ram_within_hard_cap"])
                self.assertTrue(proof["zero_ssd_strict"])
                self.assertTrue(proof["strata_kv_fp8_disabled"])
                self.assertTrue(proof["strata_hc_q8_disabled"])
                self.assertEqual(strat["ram"]["ssd_swap_bytes"], 0)
                self.assertEqual(strat["ram"]["ssd_pagefile_bytes"], 0)
        self.assertEqual(total_strategies, 7)

    def test_linux_strategies_quantify_pcie_and_kv_gains(self) -> None:
        disp = packer.simulate_profile("linux_rocm_display")
        disp_by_id = {s["strategy_id"]: s for s in disp["strategies"]}
        self.assertGreater(
            disp_by_id["hot_moe_pin_expansion"]["performance"]["pcie_moe_reduction_pct"], 5.0
        )
        self.assertEqual(
            disp_by_id["tier0_kv_context_expansion"]["performance"]["tier0_kv_context_label"],
            "384K",
        )
        self.assertAlmostEqual(
            disp_by_id["tier0_kv_context_expansion"]["performance"][
                "kv_spill_eliminated_mib_at_target_ctx"
            ],
            440.0,
            places=3,
        )

        headless = packer.simulate_profile("linux_rocm_headless")
        hl_by_id = {s["strategy_id"]: s for s in headless["strategies"]}
        self.assertGreater(
            hl_by_id["hot_moe_pin_expansion"]["performance"]["pcie_moe_reduction_pct"], 20.0
        )
        self.assertEqual(
            hl_by_id["tier0_kv_context_expansion"]["performance"]["tier0_kv_context_label"],
            "512K",
        )
        self.assertAlmostEqual(
            hl_by_id["tier0_kv_context_expansion"]["performance"][
                "kv_spill_eliminated_mib_at_target_ctx"
            ],
            880.0,
            places=3,
        )

    def test_win11_rejects_all_linux_expansions(self) -> None:
        guard = packer.verify_win11_rejects_linux_expansions()
        self.assertTrue(guard["all_linux_expansions_rejected_on_win11"])
        self.assertEqual(len(guard["checked_cases"]), 4)
        for case in guard["checked_cases"]:
            self.assertTrue(case["rejected_on_win11"])
            self.assertGreater(case["overflow_mib"], 0.0)

    def test_cli_json_output_all_and_single_profile(self) -> None:
        script = REPO_ROOT / "tools" / "rx7800xt_dual_os_vram_packer.py"
        for profile in ("all", "win11_wddm", "linux_rocm_display", "linux_rocm_headless"):
            proc = subprocess.run(
                [sys.executable, str(script), "--profile", profile, "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            payload = json.loads(proc.stdout)
            self.assertTrue(payload["all_invariants_passed"])
            if profile == "all":
                self.assertEqual(list(payload["profiles"].keys()), list(packer.PROFILE_ORDER))
            else:
                self.assertEqual(list(payload["profiles"].keys()), [profile])


if __name__ == "__main__":
    unittest.main()
