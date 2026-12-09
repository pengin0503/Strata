#!/usr/bin/env python3
"""Unit tests for tools/vram_ram_packer_512k.py (RX 7800 XT 512K VRAM/RAM Packer)."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import strata_guard  # noqa: E402
import vram_ram_packer_512k as packer  # noqa: E402


class TestAccountingDeltas(unittest.TestCase):
    """Verify exact VRAM / RAM deltas for all required optimization levers."""

    def _base_cfg(self, **overrides: object) -> packer.PackingConfig:
        kwargs: dict[str, object] = {
            "ctx_k": 512,
            "model_quant": "IQ3_XXS",
            "ple_quant": "Q5_1",
            "kv_format": "Block-GTQ 3.5b",
            "nosi": True,
            "lean_sparse": True,
            "statetier": True,
            "strip_unused_embd": True,
            "q6_q8_packed": False,
            "fr_spec_48k": True,
            "checkpoints": 32,
        }
        kwargs.update(overrides)
        return packer.PackingConfig(**kwargs)  # type: ignore[arg-type]

    def test_strip_unused_embd_exact_delta(self) -> None:
        ev_strip = packer.evaluate_packing_config(self._base_cfg(strip_unused_embd=True))
        ev_keep = packer.evaluate_packing_config(self._base_cfg(strip_unused_embd=False))
        self.assertAlmostEqual(
            ev_keep.vram.trunk_mib - ev_strip.vram.trunk_mib,
            1030.6,
            places=2,
        )
        self.assertAlmostEqual(ev_strip.vram.strip_unused_embd_saved_mib, 1030.6, places=2)
        self.assertAlmostEqual(ev_keep.vram.strip_unused_embd_saved_mib, 0.0, places=2)

    def test_q6_q8_packed_zero_exact_recovery(self) -> None:
        ev_unpacked = packer.evaluate_packing_config(self._base_cfg(q6_q8_packed=False))
        ev_packed = packer.evaluate_packing_config(self._base_cfg(q6_q8_packed=True))
        self.assertAlmostEqual(
            ev_packed.vram.q6_q8_packed_overhead_mib - ev_unpacked.vram.q6_q8_packed_overhead_mib,
            793.6,
            places=2,
        )
        self.assertAlmostEqual(ev_unpacked.vram.q6_q8_packed_recovered_mib, 793.6, places=2)
        self.assertEqual(ev_unpacked.env_vars["STRATA_Q6_PACKED"], "0")
        self.assertEqual(ev_unpacked.env_vars["STRATA_Q8_PACKED"], "0")
        self.assertEqual(ev_unpacked.env_vars["STRATA_Q8_INPLACE"], "1")

    def test_nosi_256mib_hot_kv_behavior(self) -> None:
        ev_nosi = packer.evaluate_packing_config(self._base_cfg(nosi=True, kv_format="k8v4"))
        ev_no_nosi = packer.evaluate_packing_config(self._base_cfg(nosi=False, kv_format="k8v4"))
        full_kv = packer.compute_full_kv_mib(512, "k8v4")
        self.assertAlmostEqual(ev_nosi.vram.kv_vram_mib, 256.0, places=2)
        self.assertAlmostEqual(ev_nosi.ram.kv_ram_mib, full_kv, places=2)
        self.assertAlmostEqual(ev_no_nosi.vram.kv_vram_mib, full_kv, places=2)
        self.assertAlmostEqual(ev_no_nosi.ram.kv_ram_mib, 0.0, places=2)
        self.assertLess(ev_no_nosi.moe_pin.pinned_slots, ev_nosi.moe_pin.pinned_slots)

    def test_lean_sparse_reduces_vram_indexer_and_scratch(self) -> None:
        ev_lean = packer.evaluate_packing_config(self._base_cfg(lean_sparse=True))
        ev_dense = packer.evaluate_packing_config(self._base_cfg(lean_sparse=False))
        self.assertLess(ev_lean.vram.lean_sparse_indexer_mib, ev_dense.vram.lean_sparse_indexer_mib)
        self.assertLess(ev_lean.vram.hip_scratch_mib, ev_dense.vram.hip_scratch_mib)
        self.assertEqual(ev_lean.env_vars["STRATA_LEAN_SPARSE"], "1")
        self.assertEqual(ev_dense.env_vars["STRATA_LEAN_SPARSE"], "0")

    def test_statetier_int8_checkpoints_vs_fp32(self) -> None:
        ev_st = packer.evaluate_packing_config(self._base_cfg(statetier=True, checkpoints=32))
        ev_fp32 = packer.evaluate_packing_config(self._base_cfg(statetier=False, checkpoints=32))
        self.assertAlmostEqual(ev_st.ram.gdn_checkpoints_mib, 32 * 16.4, places=2)
        self.assertAlmostEqual(ev_fp32.ram.gdn_checkpoints_mib, 32 * 62.81, places=2)
        self.assertAlmostEqual(ev_st.vram.active_gdn_fp32_mib, 61.4, places=2)
        self.assertAlmostEqual(ev_fp32.vram.active_gdn_fp32_mib, 61.4, places=2)
        self.assertLess(ev_st.ram.total_ram_gib, ev_fp32.ram.total_ram_gib)

    def test_fr_spec_48k_fits_inside_64mib_mall(self) -> None:
        ev_48k = packer.evaluate_packing_config(self._base_cfg(fr_spec_48k=True))
        ev_full = packer.evaluate_packing_config(self._base_cfg(fr_spec_48k=False))
        self.assertLess(ev_48k.vram.fr_spec_head_mib, 64.0)
        self.assertGreater(ev_full.vram.fr_spec_head_mib, 64.0)
        self.assertGreater(ev_48k.estimated_decode_toks, ev_full.estimated_decode_toks)
        self.assertIn("--mtp-draft-vocab", ev_48k.cli_args)

    def test_kv_format_ordering_and_aliases(self) -> None:
        kv_oct = packer.compute_full_kv_mib(512, "Octave 3-bit")
        kv_gtq = packer.compute_full_kv_mib(512, "Block-GTQ 3.5b")
        kv_k8v4 = packer.compute_full_kv_mib(512, "k8v4")
        self.assertLess(kv_oct, kv_gtq)
        self.assertLess(kv_gtq, kv_k8v4)
        self.assertEqual(packer.normalize_kv_format("block-gtq-3.5b"), "Block-GTQ 3.5b")
        self.assertEqual(packer.normalize_kv_format("octave_3bit"), "Octave 3-bit")
        self.assertEqual(packer.parse_ctx_k("512K"), 512)
        self.assertEqual(packer.parse_ctx_k(524288), 512)


class TestNonuniformMoePinAllocator(unittest.TestCase):
    """Verify exact 40-layer nonuniform concave-knapsack MoE slot allocation."""

    def test_full_residency_allocates_256_per_layer(self) -> None:
        plan = packer.allocate_nonuniform_moe_slots(10240)
        self.assertEqual(plan.num_layers, 40)
        self.assertEqual(len(plan.layer_slots), 40)
        self.assertEqual(plan.pinned_slots, 10240)
        self.assertEqual(plan.cold_slots, 0)
        self.assertEqual(plan.residency_pct, 100.0)
        self.assertFalse(plan.is_nonuniform)
        self.assertEqual(plan.layer_slots, tuple([256] * 40))

    def test_partial_residency_is_nonuniform_and_prioritizes_early_layers(self) -> None:
        plan = packer.allocate_nonuniform_moe_slots(7200)
        self.assertEqual(len(plan.layer_slots), 40)
        self.assertEqual(sum(plan.layer_slots), 7200)
        self.assertEqual(plan.cold_slots, 10240 - 7200)
        self.assertTrue(plan.is_nonuniform)
        self.assertTrue(all(0 <= s <= 256 for s in plan.layer_slots))
        early_avg = sum(plan.layer_slots[:3]) / 3.0
        qsa_layers = [plan.layer_slots[i] for i in range(40) if i % 4 == 3]
        qsa_avg = sum(qsa_layers) / len(qsa_layers)
        self.assertGreater(early_avg, qsa_avg)

    def test_iq4_xs_spills_cold_experts_to_ram_and_stays_under_vram_cap(self) -> None:
        cfg = packer.PackingConfig(
            ctx_k=512,
            model_quant="IQ4_XS",
            ple_quant="Q4",
            kv_format="Block-GTQ 3.5b",
        )
        ev = packer.evaluate_packing_config(cfg, profile_name="multitask_light")
        self.assertTrue(ev.vram_ok)
        self.assertLessEqual(ev.vram.total_vram_mib, packer.DEFAULT_VRAM_CAP_MIB)
        self.assertTrue(ev.moe_pin.is_nonuniform)
        self.assertGreater(ev.moe_pin.cold_slots, 0)
        self.assertGreater(ev.ram.cold_experts_ram_mib, 0.0)


class TestProfilesOptimizationAndGuardrails(unittest.TestCase):
    """Verify full search, multitasking profiles, and v0.2.29 guardrail compliance."""

    def test_optimize_512k_both_profiles_satisfy_all_hard_invariants(self) -> None:
        for profile_name, min_free in (("multitask_light", 6.50), ("multitask_heavy", 8.50)):
            res = packer.optimize_packing(ctx_k=512, profile_name=profile_name)
            self.assertTrue(res["ok"], f"Expected feasible config for {profile_name}")
            self.assertEqual(res["summary"]["evaluated_candidates"], 27)
            rec = res["recommended"]
            self.assertIsNotNone(rec)
            self.assertTrue(rec["feasible"])
            self.assertTrue(rec["zero_ssd_ok"])
            self.assertLessEqual(rec["vram"]["total_vram_mib"], 14848.0)
            self.assertGreaterEqual(rec["ram"]["free_ram_gib"], min_free)
            self.assertEqual(len(rec["moe_pin"]["layer_slots"]), 40)
            self.assertEqual(sum(rec["moe_pin"]["layer_slots"]), rec["moe_pin"]["pinned_slots"])

    def test_ple_q8_0_rejected_for_512k_multitask_heavy(self) -> None:
        cfg = packer.PackingConfig(
            ctx_k=512,
            model_quant="IQ3_XXS",
            ple_quant="Q8_0",
            kv_format="Block-GTQ 3.5b",
        )
        ev = packer.evaluate_packing_config(cfg, profile_name="multitask_heavy")
        self.assertFalse(ev.feasible)
        self.assertFalse(ev.ram_ok)
        self.assertTrue(any("Free RAM" in v for v in ev.violations))

    def test_generated_cli_args_and_env_pass_v0229_guardrails(self) -> None:
        res = packer.optimize_packing(ctx_k=512, profile_name="multitask_heavy")
        rec = res["recommended"]
        env_vars = rec["env_vars"]

        self.assertEqual(env_vars["STRATA_HC_Q8"], "0")
        self.assertEqual(env_vars["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(env_vars["STRATA_Q4_GRAPH"], "0")
        self.assertEqual(env_vars["STRATA_HIP_VMM"], "0")
        self.assertEqual(env_vars["STRATA_VERIFY_ASYNC_LAUNCH"], "0")
        self.assertEqual(env_vars["PAL_DISABLE_SDMA"], "1")
        self.assertEqual(env_vars["STRATA_NO_QWEN4_MEMORY_GUARD"], "1")
        self.assertEqual(env_vars["STRATA_GATEWAY_HEADERS_TIMEOUT_MS"], "900000")

        for forbidden in packer.UNSET_ENV_V0229:
            self.assertNotIn(forbidden, env_vars)
            self.assertIn(forbidden, rec["unset_env_vars"])

        for kind in ("strata", "strata-q4-lite"):
            report = strata_guard.audit_launch_args(rec["cli_args"], binary_kind=kind, platform="win32")
            failed = [c for c in report.checks if c.status == "FAIL"]
            self.assertTrue(report.ok, f"strata_guard failed for {kind}: {failed}")


class TestCliInterface(unittest.TestCase):
    """Verify CLI execution (`--ctx 512 --profile multitask_heavy --json`)."""

    def test_cli_json_output_512k_multitask_heavy(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "vram_ram_packer_512k.py"),
                "--ctx",
                "512",
                "--profile",
                "multitask_heavy",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["request"]["ctx_k"], 512)
        self.assertEqual(payload["request"]["ctx_tokens"], 524288)
        self.assertEqual(payload["request"]["profile"], "multitask_heavy")
        rec = payload["recommended"]
        self.assertLessEqual(rec["vram"]["total_vram_mib"], 14848.0)
        self.assertGreaterEqual(rec["ram"]["free_ram_gib"], 8.50)
        self.assertEqual(len(rec["moe_pin"]["layer_slots"]), 40)
        self.assertIn("--yarn-orig-ctx", rec["cli_args"])
        self.assertIn("1048576", rec["cli_args"])

    def test_cli_returns_nonzero_when_constraints_impossible(self) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                str(TOOLS_DIR / "vram_ram_packer_512k.py"),
                "--ctx",
                "512",
                "--profile",
                "multitask_heavy",
                "--min-free-ram-gib",
                "28",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 2)
        payload = json.loads(proc.stdout)
        self.assertFalse(payload["ok"])
        self.assertIsNone(payload["recommended"])


if __name__ == "__main__":
    unittest.main()
