"""Wave 2 tests: bm64<B> split kernel contract, Track 2 serve wiring, M9 LoRA sweep CLI, and C++17 planner."""

from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from terminal.serve.mix_serve_adapter import (  # noqa: E402
    Track2OptInConfig,
    build_mix_serve_plan,
)
from tools.rx7800xt_lora_scale_sweep_eval import (  # noqa: E402
    LoraScaleCandidate,
    select_best_lora_scale,
)

BM64_CUH = REPO_ROOT / "engine" / "src" / "kernels" / "cuda" / "mix_mad1_bm64_split.cuh"
CPP_TEST = REPO_ROOT / "tests" / "test_mix_wave2_bm64_planner_and_lora_sweep.cpp"
LORA_CLI = REPO_ROOT / "tools" / "rx7800xt_lora_scale_sweep_eval.py"


class TestWave2Bm64PlannerAndLoraSweep(unittest.TestCase):
    def test_bm64_split_cuh_contract(self) -> None:
        src = BM64_CUH.read_text(encoding="utf-8")
        self.assertIn("STRATA_MIX_BM64_TEMPLATE_SPLIT", src)
        self.assertIn("constexpr int STRIDE = 128;", src)
        self.assertIn("dequant_mad1_run16_to_lds<B, STRIDE, true>", src)
        self.assertGreaterEqual(src.count("#pragma unroll 2"), 4)
        for b in ("<2>", "<3>", "<4>"):
            self.assertIn(f"mix_mad1_moe_prefill_wmma_bm64_split_kernel{b}", src)

    def test_mix_serve_adapter_track2_opt_in_default_off_and_validation(self) -> None:
        # Default OFF emits zero Track 2 env vars
        base_plan = build_mix_serve_plan(
            "/usr/local/bin/strata-mix", "/models/qwen4.mix", "/models/ple.bin"
        )
        for key in (
            "STRATA_Q4_CONV_TILE",
            "STRATA_MIX_BM64_TEMPLATE_SPLIT",
            "STRATA_MIX_VRAM_LENDING",
            "STRATA_MIX_LAYER_SLAB_LOAD",
            "STRATA_MIX_AVALON_UBATCH",
            "STRATA_MIX_ZEN5_PLE_PREFETCH",
            "STRATA_MIX_ADAPTIVE_SPEC_K",
        ):
            self.assertNotIn(key, base_plan.env)

        # Opt-in ON emits exact env vars
        t2 = Track2OptInConfig(
            conv_tile=32,
            bm64_template_split=True,
            vram_lending=True,
            layer_slab_load=True,
            avalon_ubatch=64,
            zen5_ple_prefetch=True,
            adaptive_spec_k=True,
        )
        opt_plan = build_mix_serve_plan(
            "/usr/local/bin/strata-mix",
            "/models/qwen4.mix",
            "/models/ple.bin",
            os_profile="ubuntu_2404_headless",
            track2=t2,
        )
        self.assertEqual(opt_plan.env["STRATA_Q4_CONV_TILE"], "32")
        self.assertEqual(opt_plan.env["STRATA_MIX_BM64_TEMPLATE_SPLIT"], "1")
        self.assertEqual(opt_plan.env["STRATA_MIX_VRAM_LENDING"], "1")
        self.assertEqual(opt_plan.env["STRATA_MIX_LAYER_SLAB_LOAD"], "1")
        self.assertEqual(opt_plan.env["STRATA_MIX_AVALON_UBATCH"], "64")
        self.assertEqual(opt_plan.env["STRATA_MIX_ZEN5_PLE_PREFETCH"], "1")
        self.assertEqual(opt_plan.env["STRATA_MIX_ADAPTIVE_SPEC_K"], "1")

        # Invalid conv_tile / avalon_ubatch must raise ValueError
        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "/usr/local/bin/strata-mix",
                "/models/qwen4.mix",
                "/models/ple.bin",
                track2=Track2OptInConfig(conv_tile=12),
            )
        with self.assertRaises(ValueError):
            build_mix_serve_plan(
                "/usr/local/bin/strata-mix",
                "/models/qwen4.mix",
                "/models/ple.bin",
                track2=Track2OptInConfig(avalon_ubatch=256),
            )

    def test_m9_lora_scale_sweep_pareto_selector_and_cli(self) -> None:
        candidates = [
            LoraScaleCandidate(0.0, 78.0, 75.0, 80.0, 0.000, 3, 0.0),
            LoraScaleCandidate(0.5, 86.0, 84.0, 85.0, 0.003, 3, 1.1),
            LoraScaleCandidate(0.75, 91.0, 90.0, 89.0, 0.006, 3, 1.4),
            LoraScaleCandidate(1.0, 93.0, 92.0, 90.0, 0.008, 3, 1.8),
            # 1.25 has highest JA score but violates EN regression KLD > 0.01 -> must reject
            LoraScaleCandidate(1.25, 95.0, 94.0, 92.0, 0.018, 3, 2.2),
        ]
        res = select_best_lora_scale(candidates)
        self.assertEqual(res["recommended_scale"], 1.0)
        self.assertFalse(res["all_failed_fallback_to_zero"])

        # CLI end-to-end JSON test
        with tempfile.TemporaryDirectory() as tmpdir:
            inp = pathlib.Path(tmpdir) / "sweep.json"
            inp.write_text(
                json.dumps([c.__dict__ for c in candidates]), encoding="utf-8"
            )
            proc = subprocess.run(
                [sys.executable, str(LORA_CLI), "--input", str(inp), "--json"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            parsed = json.loads(proc.stdout)
            self.assertEqual(parsed["recommended_scale"], 1.0)

    def test_cpp17_wave2_bm64_and_hybrid_planner_suite(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++")
        if not compiler:
            self.skipTest("No g++/clang++ compiler available in PATH")

        with tempfile.TemporaryDirectory() as tmpdir:
            binary = pathlib.Path(tmpdir) / "test_mix_wave2"
            comp = subprocess.run(
                [
                    compiler,
                    "-std=c++17",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-fsanitize=address,undefined",
                    str(CPP_TEST),
                    "-o",
                    str(binary),
                ],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run(
                [str(binary)],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("ALL PASS", run.stdout)


if __name__ == "__main__":
    unittest.main()
