#!/usr/bin/env python3
"""Unit tests validating configs/rx7800xt_universal_presets.json against
tools/universal_rx7800xt_packer.py and Win11 WDDM / Linux ROCm Native invariants.

Standard library only (unittest); zero external dependencies.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.universal_rx7800xt_packer import (  # noqa: E402
    MODEL_CATALOG,
    UNSET_ENV_GUARDRAILS,
    HardwareBudget,
    build_gemma5_moe_spec,
    pack_model,
)

PRESETS_PATH = REPO_ROOT / "configs" / "rx7800xt_universal_presets.json"


def _load_presets_doc() -> dict:
    with PRESETS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _spec_for_preset(preset: dict):
    if preset["model_key"] == "gemma5-moe-template":
        params = preset.get("gemma5_template_params") or {}
        return build_gemma5_moe_spec(**params)
    return MODEL_CATALOG[preset["model_key"]]


def _hw_for_platform(platforms: dict, platform_key: str) -> HardwareBudget:
    p = platforms[platform_key]
    return HardwareBudget(
        vram_cap_gib=float(p["vram_cap_gib"]),
        ram_cap_gib=float(p["ram_cap_gib"]),
        total_system_ram_gib=float(p["total_system_ram_gib"]),
        os_baseline_ram_gib=float(p["os_baseline_ram_gib"]),
    )


class TestUniversalPresetsMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.doc = _load_presets_doc()
        cls.platforms = cls.doc["platforms"]
        cls.presets = cls.doc["presets"]

    def test_schema_and_unique_preset_ids(self) -> None:
        self.assertEqual(self.doc["schema_version"], "1.0.0")
        self.assertEqual(self.doc["delta_kld_invariant"], 0.0)
        self.assertIn("win11_wddm", self.platforms)
        self.assertIn("linux_rocm_native", self.platforms)
        self.assertGreaterEqual(len(self.presets), 14)

        ids = [p["preset_id"] for p in self.presets]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate preset_id detected")

    def test_platform_budget_invariants(self) -> None:
        win11 = self.platforms["win11_wddm"]
        self.assertAlmostEqual(win11["vram_cap_gib"], 14.50, places=2)
        self.assertAlmostEqual(win11["ram_cap_gib"], 25.50, places=2)
        self.assertTrue(win11["zero_ssd_required"])
        self.assertEqual(win11["required_env"]["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(win11["required_env"]["STRATA_HIP_VMM"], "0")
        self.assertEqual(win11["required_env"]["PAL_DISABLE_SDMA"], "1")

        linux = self.platforms["linux_rocm_native"]
        self.assertAlmostEqual(linux["vram_cap_gib"], 15.40, places=2)
        self.assertAlmostEqual(linux["ram_cap_gib"], 26.50, places=2)
        self.assertTrue(linux["zero_ssd_required"])
        self.assertEqual(linux["required_env"]["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(linux["required_env"]["STRATA_HIP_VMM"], "0")

    def test_required_model_and_quant_coverage_both_platforms(self) -> None:
        covered = {(p["model_key"], p["quant"], p["platform"]) for p in self.presets}
        required_pairs = [
            ("qwen4-35b-a3b", "IQ3_XXS"),
            ("qwen4-35b-a3b", "IQ2_S"),
            ("qwen4-35b-a3b", "Compact"),
            ("gemma4-26b-a4b", "IQ4_XS"),
            ("gemma4-12b-unified", "Q6_K"),
            ("gemma4-12b-unified", "Q8_0"),
            ("gemma4-31b-dense", "IQ3_S"),
            ("gemma5-moe-template", "IQ3_XXS"),
        ]
        for model_key, quant in required_pairs:
            for plat in ("win11_wddm", "linux_rocm_native"):
                self.assertIn(
                    (model_key, quant, plat),
                    covered,
                    f"Missing required preset for ({model_key}, {quant}) on {plat}",
                )

    def test_all_tier_s_a_opt_in_flags_default_off_and_zero_delta_kld(self) -> None:
        canonical_flags = self.doc["tier_s_a_opt_in_flags_default_off"]
        self.assertGreater(len(canonical_flags), 0)
        self.assertIn("STRATA_GFX1101_FUSED_GEMV", canonical_flags)
        for flag, val in canonical_flags.items():
            self.assertEqual(val, "0", f"Canonical opt-in flag {flag} must default OFF ('0')")

        for p in self.presets:
            with self.subTest(preset_id=p["preset_id"]):
                self.assertEqual(p["delta_kld"], 0.0)
                self.assertEqual(p["opt_in_flags"], canonical_flags)
                for flag in canonical_flags:
                    self.assertEqual(
                        p["env"].get(flag),
                        "0",
                        f"Preset {p['preset_id']} must keep {flag}='0' (opt-in default OFF)",
                    )

    def test_unset_guardrails_and_no_fp8_on_gfx1101(self) -> None:
        forbidden = set(UNSET_ENV_GUARDRAILS)
        for p in self.presets:
            with self.subTest(preset_id=p["preset_id"]):
                self.assertNotIn("FP8", p["quant"].upper(), "RDNA3 gfx1101 lacks native FP8 WMMA")
                env_keys = set(p["env"].keys())
                overlap = env_keys & forbidden
                self.assertFalse(
                    overlap,
                    f"Preset {p['preset_id']} sets forbidden guardrail env vars: {sorted(overlap)}",
                )
                self.assertEqual(set(p["unset_env_vars"]), forbidden)
                plat_req = self.platforms[p["platform"]]["required_env"]
                for k, expected_v in plat_req.items():
                    self.assertEqual(
                        p["env"].get(k),
                        expected_v,
                        f"Preset {p['preset_id']} missing required {p['platform']} env {k}={expected_v}",
                    )

    def test_every_preset_passes_universal_packer_and_matches_snapshot(self) -> None:
        for p in self.presets:
            with self.subTest(preset_id=p["preset_id"]):
                spec = _spec_for_preset(p)
                hw = _hw_for_platform(self.platforms, p["platform"])
                verdict = pack_model(
                    spec,
                    p["quant"],
                    int(p["ctx_tokens"]),
                    kv_format=p["kv_format"],
                    ple_quant=p["ple_quant"],
                    hw=hw,
                )
                exp = p["expected_packer"]

                # Strict 0-SSD & budget pass invariants
                self.assertEqual(verdict.verdict, "PASS", f"Violations: {verdict.violations}")
                self.assertTrue(verdict.zero_ssd_ok)
                self.assertTrue(verdict.vram_ok)
                self.assertTrue(verdict.ram_ok)
                self.assertEqual(verdict.ssd_spill_gib, 0.0)
                self.assertLessEqual(verdict.vram_used_gib, hw.vram_cap_gib + 1e-6)
                self.assertLessEqual(verdict.ram_used_gib, hw.ram_cap_gib + 1e-6)

                # Exact agreement with recorded JSON snapshot
                self.assertEqual(exp["verdict"], "PASS")
                self.assertTrue(exp["zero_ssd_ok"])
                self.assertEqual(exp["placement_mode"], verdict.placement_mode)
                self.assertEqual(exp["kv_placement"], verdict.kv.kv_placement)
                self.assertEqual(exp["moe_pinned_slots"], verdict.moe_pin.pinned_slots)
                self.assertEqual(exp["moe_total_experts"], verdict.moe_pin.total_experts)
                self.assertAlmostEqual(exp["vram_used_gib"], verdict.vram_used_gib, places=3)
                self.assertAlmostEqual(exp["vram_cap_gib"], hw.vram_cap_gib, places=2)
                self.assertAlmostEqual(exp["ram_used_gib"], verdict.ram_used_gib, places=3)
                self.assertAlmostEqual(exp["ram_cap_gib"], hw.ram_cap_gib, places=2)
                self.assertAlmostEqual(exp["ssd_spill_gib"], 0.0, places=4)
                self.assertAlmostEqual(
                    exp["decode_toks_sustained"], verdict.roofline.decode_toks_sustained, places=2
                )
                self.assertAlmostEqual(
                    exp["prefill_toks_sustained"], verdict.roofline.prefill_toks_sustained, places=1
                )

    def test_linux_rocm_native_monotonic_headroom_over_win11(self) -> None:
        by_base: dict[str, dict[str, dict]] = {}
        for p in self.presets:
            by_base.setdefault(p["base_id"], {})[p["platform"]] = p

        for base_id, pair in by_base.items():
            with self.subTest(base_id=base_id):
                self.assertIn("win11_wddm", pair)
                self.assertIn("linux_rocm_native", pair)
                w = pair["win11_wddm"]["expected_packer"]
                l = pair["linux_rocm_native"]["expected_packer"]
                self.assertGreater(l["vram_cap_gib"], w["vram_cap_gib"])
                self.assertGreater(l["ram_cap_gib"], w["ram_cap_gib"])
                self.assertGreaterEqual(l["decode_toks_sustained"], w["decode_toks_sustained"])
                self.assertGreaterEqual(l["moe_pinned_slots"], w["moe_pinned_slots"])


if __name__ == "__main__":
    unittest.main()
