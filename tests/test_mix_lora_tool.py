#!/usr/bin/env python3
"""Unit and CLI tests for scripts/mix_lora_tool.py."""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "mix_lora_tool.py"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mix_lora_tool as tool  # noqa: E402


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def write_synthetic_gguf(
    path: Path,
    *,
    version: int = 3,
    kv_entries: Sequence[Tuple[str, int, Any]] = (),
    tensors: Sequence[Tuple[str, Sequence[int], int]] = (),
) -> None:
    """Write a valid GGUF v2/v3 header + metadata + tensor infos (no payload needed)."""
    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", version, len(tensors), len(kv_entries))

    for key, vtype, val in kv_entries:
        buf += _pack_gguf_str(key)
        buf += struct.pack("<I", vtype)
        if vtype == 4:  # UINT32
            buf += struct.pack("<I", int(val))
        elif vtype == 6:  # FLOAT32
            buf += struct.pack("<f", float(val))
        elif vtype == 8:  # STRING
            buf += _pack_gguf_str(str(val))
        elif vtype == 9:  # ARRAY of (elem_type, items)
            elem_type, items = val
            buf += struct.pack("<IQ", elem_type, len(items))
            for item in items:
                if elem_type == 4:
                    buf += struct.pack("<I", int(item))
                elif elem_type == 8:
                    buf += _pack_gguf_str(str(item))
                else:
                    raise AssertionError(f"Unsupported test array elem_type {elem_type}")
        elif vtype == 12:  # FLOAT64
            buf += struct.pack("<d", float(val))
        else:
            raise AssertionError(f"Unsupported test kv vtype {vtype}")

    offset = 0
    for name, dims, ttype in tensors:
        buf += _pack_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", int(d))
        buf += struct.pack("<IQ", ttype, offset)
        offset += 64

    path.write_bytes(bytes(buf))


def write_synthetic_lhl(
    path: Path,
    *,
    version: int = 1,
    rank: int = 29,
    n_embd: int = 2048,
    n_vocab: int = 248320,
    alpha: float = 29.0,
    dtype_code: int = 1,
) -> None:
    """Write a valid 28-byte .lhl v1 header (no payload needed for header inspection)."""
    header = struct.pack("<4sIIIIfI", b"LHLR", version, rank, n_embd, n_vocab, alpha, dtype_code)
    path.write_bytes(header)


class MixLoraToolTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def _make_full_synthetic_gguf(self, filename: str = "adapter_full.gguf") -> Path:
        """Build a synthetic GGUF v3 LoRA with fused attn_qkv_gate, attn_q, ffn_down_shexp, output.weight, and skipped."""
        gguf_path = self.tmp_dir / filename
        tensors = [
            # Fused GDN layer 0: attn_qkv_gate (2048 -> 12288, rank=16, F16=1)
            ("blk.0.attn_qkv_gate.weight.lora_a", [2048, 16], 1),
            ("blk.0.attn_qkv_gate.weight.lora_b", [16, 12288], 1),
            # QSA layer 3 (3 % 4 == 3): attn_q (2048 -> 8192, rank=8, BF16=30)
            ("blk.3.attn_q.weight.lora_a", [2048, 8], 30),
            ("blk.3.attn_q.weight.lora_b", [8, 8192], 30),
            # GDN layer 1: ffn_down_shexp (512 -> 2048, rank=32, F32=0)
            ("blk.1.ffn_down_shexp.weight.lora_a", [512, 32], 0),
            ("blk.1.ffn_down_shexp.weight.lora_b", [32, 2048], 0),
            # Global LM head: output.weight (2048 -> 248320, rank=16, F16=1)
            ("output.weight.lora_a", [2048, 16], 1),
            ("output.weight.lora_b", [16, 248320], 1),
            # Unsupported / skipped tensors
            ("token_embd.weight.lora_a", [2048, 16], 1),
            ("blk.0.ffn_gate_inp.weight.lora_a", [2048, 4], 1),
            ("blk.40.attn_q.weight.lora_a", [2048, 8], 1),
            ("rope_freqs.weight", [64], 0),
        ]
        kv = [
            ("general.alignment", 4, 32),
            ("general.architecture", 8, "qwen4moe"),
            ("adapter.type", 8, "lora"),
            ("adapter.lora.alpha", 6, 32.0),
            ("custom.tags", 9, (8, ["rx7800xt", "strata-mix"])),
        ]
        write_synthetic_gguf(gguf_path, version=3, kv_entries=kv, tensors=tensors)
        return gguf_path

    def test_inspect_gguf_v3_full_classification_and_vram(self) -> None:
        gguf_path = self._make_full_synthetic_gguf()
        info = tool.inspect_lora(str(gguf_path))

        self.assertEqual(info["format"], "gguf")
        self.assertEqual(info["format_version"], 3)
        self.assertEqual(info["target_model"], "Qwen4-35B-A3B-mix-s.mix")
        self.assertAlmostEqual(info["alpha"], 32.0, places=5)
        self.assertEqual(info["tensor_count"], 12)
        self.assertEqual(info["supported_pair_count"], 4)
        # 4 pairs, with 1 fused attn_qkv_gate splitting into 2 effective pairs -> 5 total
        self.assertEqual(info["effective_pair_count"], 5)
        self.assertTrue(info["has_lm_head"])
        self.assertTrue(info["compatible"])

        # Layer classification: layer 3 is QSA (3 % 4 == 3); layers 0 and 1 are GDN
        self.assertEqual(info["layers_hit"]["qsa"], [3])
        self.assertEqual(info["layers_hit"]["gdn"], [0, 1])
        self.assertEqual(info["layers_hit"]["qsa_count"], 1)
        self.assertEqual(info["layers_hit"]["gdn_count"], 2)
        self.assertEqual(info["layers_hit"]["total_count"], 3)

        # Fused attn_qkv_gate detection & shared-A VRAM savings
        fused = info["fused_attn_qkv_gate"]
        self.assertTrue(fused["detected"])
        self.assertEqual(fused["fused_count"], 1)
        self.assertEqual(fused["split_pairs_count"], 2)
        self.assertEqual(fused["layers"], [0])
        expected_savings = 2048 * 16 * 2  # 65,536 bytes
        self.assertEqual(fused["shared_a_savings_bytes"], expected_savings)
        self.assertAlmostEqual(fused["shared_a_savings_mib"], expected_savings / (1024.0 * 1024.0), places=4)

        # Dtypes and ranks
        self.assertEqual(info["dtypes"], {"BF16": 2, "F16": 7, "F32": 3})
        self.assertEqual(info["unsupported_dtypes"], [])
        self.assertEqual(info["ranks"], [8, 16, 32])
        self.assertEqual(info["max_rank"], 32)

        # Skipped tensors
        self.assertEqual(info["skipped_tensor_count"], 4)
        self.assertEqual(
            set(info["skipped_tensors"]),
            {
                "token_embd.weight.lora_a",
                "blk.0.ffn_gate_inp.weight.lora_a",
                "blk.40.attn_q.weight.lora_a",
                "rope_freqs.weight",
            },
        )

        # Exact FP16 VRAM bytes:
        #   blk.0.attn_qkv_gate (shared A): (2048 + 12288) * 16 * 2 = 458,752
        #   blk.3.attn_q:                   (2048 + 8192)  * 8  * 2 = 163,840
        #   blk.1.ffn_down_shexp:           (512 + 2048)   * 32 * 2 = 163,840
        #   output.weight:                  (2048 + 248320)* 16 * 2 = 8,011,776
        expected_bytes = (
            (2048 + 12288) * 16 * 2
            + (2048 + 8192) * 8 * 2
            + (512 + 2048) * 32 * 2
            + (2048 + 248320) * 16 * 2
        )
        self.assertEqual(info["vram_fp16_bytes"], expected_bytes)
        self.assertAlmostEqual(info["vram_fp16_mib"], expected_bytes / (1024.0 * 1024.0), places=4)

    def test_inspect_gguf_v2_q8_0_and_moe_3d(self) -> None:
        gguf_path = self.tmp_dir / "adapter_v2_q8.gguf"
        tensors = [
            # 3D MoE down expert LoRA: (512 -> 2048, n_exp=256, rank=2, Q8_0=8)
            ("blk.2.ffn_down_exps.weight.lora_a", [512, 2, 256], 8),
            ("blk.2.ffn_down_exps.weight.lora_b", [2, 2048, 256], 8),
        ]
        kv = [
            ("adapter.lora.alpha", 12, 4.0),  # FLOAT64
        ]
        write_synthetic_gguf(gguf_path, version=2, kv_entries=kv, tensors=tensors)
        info = tool.inspect_lora(str(gguf_path))

        self.assertEqual(info["format_version"], 2)
        self.assertAlmostEqual(info["alpha"], 4.0, places=5)
        self.assertEqual(info["dtypes"], {"Q8_0": 2})
        self.assertEqual(info["unsupported_dtypes"], ["Q8_0"])
        self.assertFalse(info["compatible"])
        self.assertEqual(info["slot_counts"], {"moe_down": 1})
        expected_bytes = (512 + 2048) * 2 * 256 * 2  # 2,621,440 bytes = 2.5 MiB
        self.assertEqual(info["vram_fp16_bytes"], expected_bytes)
        self.assertAlmostEqual(info["vram_fp16_mib"], 2.5, places=4)

    def test_inspect_gguf_moe_gate_and_up_exps(self) -> None:
        gguf_path = self.tmp_dir / "adapter_moe_gate_up.gguf"
        tensors = [
            # 3D MoE gate expert LoRA: (2048 -> 512, n_exp=256, rank=4, F16=1)
            ("blk.0.ffn_gate_exps.weight.lora_a", [2048, 4, 256], 1),
            ("blk.0.ffn_gate_exps.weight.lora_b", [4, 512, 256], 1),
            # 3D MoE up expert LoRA: (2048 -> 512, n_exp=256, rank=4, F16=1)
            ("blk.3.ffn_up_exps.weight.lora_a", [2048, 4, 256], 1),
            ("blk.3.ffn_up_exps.weight.lora_b", [4, 512, 256], 1),
        ]
        kv = [("adapter.lora.alpha", 6, 8.0)]
        write_synthetic_gguf(gguf_path, version=3, kv_entries=kv, tensors=tensors)
        info = tool.inspect_lora(str(gguf_path))

        self.assertTrue(info["compatible"])
        self.assertEqual(info["supported_pair_count"], 2)
        self.assertEqual(info["effective_pair_count"], 2)
        self.assertEqual(info["skipped_tensor_count"], 0)
        self.assertEqual(info["slot_counts"], {"moe_gate": 1, "moe_up": 1})
        self.assertEqual(info["layers_hit"]["gdn"], [0])
        self.assertEqual(info["layers_hit"]["qsa"], [3])
        # Each pair: (2048 + 512) * 4 * 256 * 2 = 5,242,880 bytes = 5.0 MiB -> total 10.0 MiB
        expected_bytes = 2 * (2048 + 512) * 4 * 256 * 2
        self.assertEqual(info["vram_fp16_bytes"], expected_bytes)
        self.assertAlmostEqual(info["vram_fp16_mib"], 10.0, places=4)

    def test_inspect_lhl_v1(self) -> None:
        lhl_path = self.tmp_dir / "multilingual_fix.lhl"
        write_synthetic_lhl(lhl_path, rank=29, n_embd=2048, n_vocab=248320, alpha=29.0, dtype_code=1)
        info = tool.inspect_lora(str(lhl_path))

        self.assertEqual(info["format"], "lhl")
        self.assertEqual(info["format_version"], 1)
        self.assertTrue(info["has_lm_head"])
        self.assertTrue(info["compatible"])
        self.assertEqual(info["max_rank"], 29)
        self.assertAlmostEqual(info["alpha"], 29.0, places=5)
        self.assertEqual(info["dtypes"], {"F16": 2})
        expected_bytes = (2048 + 248320) * 29 * 2  # 14,521,344 bytes
        self.assertEqual(info["vram_fp16_bytes"], expected_bytes)
        self.assertAlmostEqual(info["vram_fp16_mib"], 14521344 / (1024.0 * 1024.0), places=4)

    def test_plan_multi_lora_budget_and_outputs(self) -> None:
        gguf_path = self._make_full_synthetic_gguf()
        lhl_path = self.tmp_dir / "lm_head.lhl"
        write_synthetic_lhl(lhl_path, rank=29, n_embd=2048, n_vocab=248320, alpha=29.0, dtype_code=1)

        plan = tool.plan_loras(
            [f"{gguf_path}@0.85", str(lhl_path)],
            os_profile="linux-display",
            ctx=32768,
            kv="auto",
        )

        self.assertEqual(plan["os_profile"], "linux-display")
        self.assertEqual(plan["kv_format"], "fp16")
        b = plan["vram_budget"]
        self.assertEqual(b["os_safe_cap_mib"], 15360)
        self.assertEqual(b["safety_margin_mib"], 512)
        self.assertEqual(b["effective_budget_mib"], 14848)
        self.assertAlmostEqual(b["base_model_mib"], 12.437 * 1024.0, places=3)
        self.assertAlmostEqual(b["runtime_mib"], 0.44 * 1024.0, places=3)
        self.assertAlmostEqual(b["kv_cache_mib"], 32.0 * 20.0, places=3)

        gguf_bytes = tool.inspect_lora(str(gguf_path))["vram_fp16_bytes"]
        lhl_bytes = tool.inspect_lora(str(lhl_path))["vram_fp16_bytes"]
        self.assertEqual(b["loras_total_bytes"], gguf_bytes + lhl_bytes)
        self.assertTrue(b["fits_with_margin"])
        self.assertGreater(b["headroom_mib"], 0.0)

        # CLI flags (--lora-scaled), STRATA_MIX_LORAS env, and serve config JSON
        self.assertEqual(
            plan["cli_flags"],
            ["--lora-scaled", str(gguf_path), "0.85", "--lora-scaled", str(lhl_path), "1"],
        )
        self.assertIn("--lora-scaled", plan["cli_flags_str"])
        self.assertEqual(plan["env_strata_mix_loras"], f"{gguf_path}@0.85;{lhl_path}@1")
        self.assertEqual(
            plan["serve_config"],
            {
                "loras": [
                    {"path": str(gguf_path), "scale": 0.85},
                    {"path": str(lhl_path), "scale": 1.0},
                ]
            },
        )

    def test_plan_os_caps_and_over_budget_detection(self) -> None:
        lhl_path = self.tmp_dir / "lm_head.lhl"
        write_synthetic_lhl(lhl_path, rank=29, n_embd=2048, n_vocab=248320, alpha=29.0, dtype_code=1)

        # win11-wddm cap=14848, effective budget=14336; at ctx=98304 with fp16 KV (1920 MiB) -> over budget!
        over_plan = tool.plan_loras(
            [str(lhl_path)],
            os_profile="win11-wddm",
            ctx=98304,
            kv="fp16",
        )
        self.assertEqual(over_plan["vram_budget"]["os_safe_cap_mib"], 14848)
        self.assertEqual(over_plan["vram_budget"]["effective_budget_mib"], 14336)
        self.assertFalse(over_plan["vram_budget"]["fits_with_margin"])
        self.assertLess(over_plan["vram_budget"]["headroom_mib"], 0.0)
        self.assertTrue(any("exceeds win11-wddm safe budget" in w for w in over_plan["warnings"]))

        # linux-headless cap=15872, effective budget=15360; at ctx=131072 auto -> k8v4 (983.04 MiB) -> fits!
        headless_plan = tool.plan_loras(
            [str(lhl_path)],
            os_profile="linux-headless",
            ctx=131072,
            kv="auto",
        )
        self.assertEqual(headless_plan["kv_format"], "k8v4")
        self.assertEqual(headless_plan["vram_budget"]["os_safe_cap_mib"], 15872)
        self.assertEqual(headless_plan["vram_budget"]["effective_budget_mib"], 15360)
        self.assertTrue(headless_plan["vram_budget"]["fits_with_margin"])

    def test_cli_inspect_and_plan_json_and_text(self) -> None:
        gguf_path = self._make_full_synthetic_gguf()
        lhl_path = self.tmp_dir / "lm_head.lhl"
        write_synthetic_lhl(lhl_path, rank=29, n_embd=2048, n_vocab=248320, alpha=29.0, dtype_code=1)

        # CLI inspect --json
        proc_ins = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "inspect", str(gguf_path), "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ins.returncode, 0, msg=proc_ins.stderr)
        ins_data = json.loads(proc_ins.stdout)
        self.assertEqual(ins_data["format"], "gguf")
        self.assertTrue(ins_data["fused_attn_qkv_gate"]["detected"])
        self.assertEqual(ins_data["fused_attn_qkv_gate"]["split_pairs_count"], 2)

        # CLI inspect text
        proc_ins_txt = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "inspect", str(lhl_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_ins_txt.returncode, 0, msg=proc_ins_txt.stderr)
        self.assertIn("LHL v1", proc_ins_txt.stdout)
        self.assertIn("13.85 MiB", proc_ins_txt.stdout)

        # CLI plan --json
        proc_plan = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "plan",
                f"{gguf_path}@0.75",
                f"{lhl_path}@1.0",
                "--os",
                "linux-headless",
                "--ctx",
                "65536",
                "--kv",
                "auto",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_plan.returncode, 0, msg=proc_plan.stderr)
        plan_data = json.loads(proc_plan.stdout)
        self.assertEqual(plan_data["kv_format"], "int8")
        self.assertEqual(plan_data["os_profile"], "linux-headless")
        self.assertTrue(plan_data["vram_budget"]["fits_with_margin"])
        self.assertEqual(len(plan_data["serve_config"]["loras"]), 2)
        self.assertIn("--lora-scaled", plan_data["cli_flags_str"])
        self.assertEqual(plan_data["env_strata_mix_loras"], f"{gguf_path}@0.75;{lhl_path}@1")

        # CLI plan text
        proc_plan_txt = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "plan", str(gguf_path), str(lhl_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_plan_txt.returncode, 0, msg=proc_plan_txt.stderr)
        self.assertIn("STRATA_MIX_LORAS=", proc_plan_txt.stdout)
        self.assertIn("--lora-scaled", proc_plan_txt.stdout)
        self.assertIn('"loras":', proc_plan_txt.stdout)

    def test_cli_error_on_invalid_file(self) -> None:
        bad_path = self.tmp_dir / "bad.bin"
        bad_path.write_bytes(b"NOPE12345678")
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "inspect", str(bad_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("error:", proc.stderr)

    def test_lora_alpha_catalog_and_list_alpha_presets(self) -> None:
        expected_entries = {
            "japanese_fix": (
                "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
                240,
                1.0,
                "OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
                "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
            ),
            "omp_v3": (
                "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
                48,
                0.8,
                "wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
                "https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
            ),
            "swiftfly_2_0": (
                "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
                43,
                0.7,
                "ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF",
                "https://huggingface.co/ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF",
            ),
            "stem_rft_v4": (
                "qwen4_stem_rft_v4.gguf",
                1,
                0.5,
                "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
                "https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA",
            ),
            "cot_compress_rft": (
                "qwen4_cot_compress_rft.gguf",
                2,
                0.8,
                "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
                "https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA",
            ),
            "uncensored_r2": (
                "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
                138,
                0.5,
                "OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA",
                "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA",
            ),
            "pi_coding_070": (
                "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
                48,
                0.5,
                "AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
                "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
            ),
            "japanese_fix_lite": (
                "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
                32,
                1.0,
                "OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
                "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
            ),
            "antislop_v2": (
                "Qwen4-35B-A3B-AntiSlop-v2.gguf",
                26,
                1.0,
                "Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA",
                "https://huggingface.co/Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA",
            ),
        }
        self.assertEqual(set(tool.LORA_ALPHA_CATALOG.keys()), set(expected_entries.keys()))
        for key, (filename, vram_mib, scale, repo, hf_url) in expected_entries.items():
            meta = tool.LORA_ALPHA_CATALOG[key]
            self.assertEqual(meta["filename"], filename)
            self.assertEqual(meta["estimated_vram_mib"], vram_mib)
            self.assertAlmostEqual(meta["recommended_scale"], scale, places=5)
            self.assertEqual(meta["repo"], repo)
            self.assertEqual(meta["hf_url"], hf_url)
            self.assertTrue(meta["hf_url"].startswith("https://huggingface.co/"))
            self.assertTrue(isinstance(meta["display_name"], str) and len(meta["display_name"]) > 0)
            self.assertTrue(isinstance(meta["hf_file_path"], str) and len(meta["hf_file_path"]) > 0)
            self.assertTrue(isinstance(meta["target_layers"], str) and len(meta["target_layers"]) > 0)
            self.assertTrue(isinstance(meta["description_ja"], str) and len(meta["description_ja"]) > 0)

        presets = tool.list_alpha_presets()
        self.assertEqual(presets["target_model"], "Qwen4-35B-A3B-mix-s.mix")
        self.assertEqual(presets["ctx"], 32768)
        self.assertEqual(presets["kv_format"], "fp16")
        self.assertEqual(
            presets["os_safe_caps_mib"],
            {"win11-wddm": 14848, "linux-display": 15360, "linux-headless": 15872},
        )
        self.assertEqual(len(presets["catalog"]), 9)
        stacks_by_id = {s["id"]: s for s in presets["recommended_stacks"]}
        self.assertIn("ja_omp_v3", stacks_by_id)
        self.assertIn("ja_lite_omp_antislop", stacks_by_id)
        self.assertIn("full_alpha_all", stacks_by_id)

        ja_omp = stacks_by_id["ja_omp_v3"]
        self.assertEqual(ja_omp["loras_total_mib"], 288)
        self.assertTrue(ja_omp["os_budgets"]["win11-wddm"]["fits_with_margin"])
        self.assertTrue(ja_omp["os_budgets"]["linux-display"]["fits_with_margin"])
        self.assertTrue(ja_omp["os_budgets"]["linux-headless"]["fits_with_margin"])

        ja_lite = stacks_by_id["ja_lite_omp_antislop"]
        self.assertEqual(ja_lite["loras_total_mib"], 109)
        self.assertEqual(
            [a["id"] for a in ja_lite["adapters"]],
            ["japanese_fix_lite", "omp_v3", "antislop_v2", "stem_rft_v4", "cot_compress_rft"],
        )
        self.assertTrue(ja_lite["os_budgets"]["win11-wddm"]["fits_with_margin"])
        self.assertTrue(ja_lite["os_budgets"]["linux-display"]["fits_with_margin"])
        self.assertTrue(ja_lite["os_budgets"]["linux-headless"]["fits_with_margin"])

        full_all = stacks_by_id["full_alpha_all"]
        self.assertEqual(full_all["loras_total_mib"], 578)
        self.assertFalse(full_all["os_budgets"]["win11-wddm"]["fits_with_margin"])
        self.assertTrue(full_all["os_budgets"]["win11-wddm"]["fits_hard_cap"])
        self.assertTrue(full_all["os_budgets"]["linux-display"]["fits_with_margin"])
        self.assertTrue(full_all["os_budgets"]["linux-headless"]["fits_with_margin"])

    def test_cli_presets_json_and_text(self) -> None:
        proc_json = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "presets", "--ctx", "65536", "--kv", "auto", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_json.returncode, 0, msg=proc_json.stderr)
        data = json.loads(proc_json.stdout)
        self.assertEqual(data["ctx"], 65536)
        self.assertEqual(data["kv_format"], "int8")
        self.assertEqual(len(data["catalog"]), 9)
        self.assertGreaterEqual(len(data["recommended_stacks"]), 3)

        proc_txt = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "presets"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_txt.returncode, 0, msg=proc_txt.stderr)
        self.assertIn("LORA_ALPHA_CATALOG", proc_txt.stdout)
        self.assertIn("japanese_fix", proc_txt.stdout)
        self.assertIn("omp_v3", proc_txt.stdout)
        self.assertIn("win11-wddm", proc_txt.stdout)
        self.assertIn("linux-display", proc_txt.stdout)
        self.assertIn("linux-headless", proc_txt.stdout)
        self.assertIn("14848", proc_txt.stdout)
        self.assertIn("15360", proc_txt.stdout)
        self.assertIn("15872", proc_txt.stdout)


    def test_optimize_preset_dual_os_and_recommendations(self) -> None:
        # 1) Full 7-adapter stack on win11-wddm (cap=14848, eff=14336):
        #    FP16 exceeds safe budget by ~10 MiB, Q8_0 restores +233.7 MiB headroom,
        #    and high dense-trunk + heretic overlap triggers --method orthogonal.
        opt_win = tool.optimize_loras(preset="full_alpha_all", os_profile="win11-wddm", ctx=32768, kv="auto")
        self.assertEqual(opt_win["os_profile"], "win11-wddm")
        self.assertEqual(opt_win["preset"], "full_alpha_all")
        self.assertEqual(len(opt_win["optimal_scales"]), 9)
        self.assertGreater(opt_win["objective"]["after"], opt_win["objective"]["before"])

        b_win = opt_win["vram_budget"]
        self.assertEqual(b_win["os_safe_cap_mib"], 14848)
        self.assertEqual(b_win["safety_margin_mib"], 512)
        self.assertEqual(b_win["effective_budget_mib"], 14336)
        self.assertFalse(b_win["fits_with_margin"])
        self.assertTrue(b_win["fits_with_margin_q8"])
        self.assertGreater(b_win["vram_saved_q8_mib"], 200.0)

        rec = opt_win["recommendations"]
        self.assertTrue(rec["out_dtype_q8_0"]["recommended"])
        self.assertTrue(rec["method_orthogonal"]["recommended"])
        self.assertIn("--out-dtype q8_0", rec["recommended_merge_command"])
        self.assertIn("--method orthogonal", rec["recommended_merge_command"])

        # High-interference adapters should attenuate more than sparse RFT adapters
        by_id = {a["id"]: a for a in opt_win["adapters"]}
        for a in opt_win["adapters"]:
            lo, hi = a["scale_bounds"]
            self.assertGreaterEqual(a["optimal_scale"], lo)
            self.assertLessEqual(a["optimal_scale"], hi)
        self.assertLess(by_id["uncensored_r2"]["scale_delta"], by_id["stem_rft_v4"]["scale_delta"])
        self.assertLess(by_id["swiftfly_2_0"]["scale_delta"], by_id["cot_compress_rft"]["scale_delta"])

        # 2) Low-interference 2-adapter stack on linux-headless (cap=15872, eff=15360)
        opt_hl = tool.optimize_loras(preset="ja_omp_v3", os_profile="linux-headless", ctx=32768, kv="auto")
        self.assertEqual(opt_hl["vram_budget"]["os_safe_cap_mib"], 15872)
        self.assertEqual(opt_hl["vram_budget"]["effective_budget_mib"], 15360)
        self.assertTrue(opt_hl["vram_budget"]["fits_with_margin"])
        self.assertFalse(opt_hl["recommendations"]["method_orthogonal"]["recommended"])

        # 3) linux-display cap check (cap=15360, eff=14848)
        opt_disp = tool.optimize_loras(preset="ja_omp_stem", os_profile="linux-display", ctx=32768, kv="auto")
        self.assertEqual(opt_disp["vram_budget"]["os_safe_cap_mib"], 15360)
        self.assertEqual(opt_disp["vram_budget"]["effective_budget_mib"], 14848)
        self.assertTrue(opt_disp["vram_budget"]["fits_with_margin"])

    def test_optimize_file_paths_structural_interference_and_errors(self) -> None:
        a_path = self._make_full_synthetic_gguf("adapter_a.gguf")
        b_path = self._make_full_synthetic_gguf("adapter_b.gguf")

        # Two identical-structure GGUF adapters -> high structural overlap -> --method orthogonal recommended
        opt_pair = tool.optimize_loras([f"{a_path}@0.9", f"{b_path}@0.9"], os_profile="linux-display")
        self.assertEqual(opt_pair["input_mode"], "files")
        self.assertGreaterEqual(opt_pair["objective"]["max_pairwise_interference"], 0.9)
        self.assertTrue(opt_pair["recommendations"]["method_orthogonal"]["recommended"])
        for a in opt_pair["adapters"]:
            self.assertLess(a["optimal_scale"], a["base_scale"])

        # Single adapter -> zero interference -> optimal scale == base scale
        opt_single = tool.optimize_loras([f"{a_path}@0.85"], os_profile="linux-display")
        self.assertEqual(opt_single["optimal_scales"], [0.85])
        self.assertFalse(opt_single["recommendations"]["method_orthogonal"]["recommended"])

        # Error handling: both paths and preset, or neither
        with self.assertRaises(ValueError):
            tool.optimize_loras([str(a_path)], preset="ja_omp_v3")
        with self.assertRaises(ValueError):
            tool.optimize_loras()

    def test_scorecard_1000x_and_baseline(self) -> None:
        sc = tool.compute_scorecard(preset="full_alpha_all", os_profile="linux-display", ctx=32768, kv="auto")
        self.assertTrue(sc["exceeds_1000x"])
        self.assertGreater(sc["compound_index"], 1000.0)
        self.assertEqual(sc["baseline_index"], 1.0)

        f = sc["factors"]
        expected_factors = (
            "capability_coverage",
            "orthogonality_gain",
            "vram_compression",
            "kernel_fusion_gain",
            "mtp_synergy",
        )
        prod = 1.0
        for key in expected_factors:
            self.assertIn(key, f)
            self.assertGreater(f[key]["value"], 1.0)
            prod *= f[key]["value"]
        self.assertAlmostEqual(sc["compound_index"], prod, delta=1.5)

        # Single unoptimized adapter baseline == 1.0x
        single_path = self._make_full_synthetic_gguf("single_baseline.gguf")
        sc_base = tool.compute_scorecard(
            [str(single_path)],
            os_profile="linux-display",
            ctx=32768,
            kv="fp16",
            enable_q8=False,
            enable_orthogonal=False,
            enable_fusion=False,
            enable_mtp=False,
        )
        self.assertAlmostEqual(sc_base["compound_index"], 1.0, places=4)
        self.assertFalse(sc_base["exceeds_1000x"])

    def test_cli_optimize_and_scorecard_json_and_markdown(self) -> None:
        # CLI optimize --json
        proc_opt = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "optimize",
                "--preset",
                "full_alpha_all",
                "--os",
                "win11-wddm",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_opt.returncode, 0, msg=proc_opt.stderr)
        opt_data = json.loads(proc_opt.stdout)
        self.assertEqual(opt_data["os_profile"], "win11-wddm")
        self.assertTrue(opt_data["recommendations"]["out_dtype_q8_0"]["recommended"])
        self.assertTrue(opt_data["recommendations"]["method_orthogonal"]["recommended"])

        # CLI optimize text
        proc_opt_txt = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "optimize", "--preset", "ja_omp_stem", "--os", "linux-display"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_opt_txt.returncode, 0, msg=proc_opt_txt.stderr)
        self.assertIn("Optimized Per-LoRA Scales:", proc_opt_txt.stdout)
        self.assertIn("--out-dtype q8_0", proc_opt_txt.stdout)
        self.assertIn("--method orthogonal", proc_opt_txt.stdout)

        # CLI scorecard --json
        proc_sc_json = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "scorecard",
                "--preset",
                "full_alpha_all",
                "--os",
                "linux-headless",
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_sc_json.returncode, 0, msg=proc_sc_json.stderr)
        sc_data = json.loads(proc_sc_json.stdout)
        self.assertTrue(sc_data["exceeds_1000x"])
        self.assertGreater(sc_data["compound_index"], 1000.0)

        # Verify grounded_metrics are populated alongside backward-compatible JSON keys
        self.assertIn("grounded_metrics", sc_data)
        gm = sc_data["grounded_metrics"]
        self.assertAlmostEqual(gm["vram_fp16_mib"], 578.0, places=2)
        self.assertGreater(gm["vram_saved_q8_mib"], 250.0)
        self.assertEqual(gm["unmerged_adapter_passes"], 9)
        self.assertEqual(gm["merged_adapter_passes"], 1)
        self.assertGreater(gm["kernel_launch_reduction_pct"], 80.0)

        # CLI scorecard --markdown (grounded metrics, no synthetic 1000x+ claims)
        proc_sc_md = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "scorecard", "--preset", "ja_lite_omp_antislop", "--markdown"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_sc_md.returncode, 0, msg=proc_sc_md.stderr)
        self.assertIn("# strata-mix LoRA Stack Scorecard (ja_lite_omp_antislop)", proc_sc_md.stdout)
        self.assertIn("FP16 vs Native Q8_0 VRAM", proc_sc_md.stdout)
        self.assertIn("VRAM Headroom (512 MiB margin)", proc_sc_md.stdout)
        self.assertIn("Cosine Interference Risk", proc_sc_md.stdout)
        self.assertIn("ΔKLD Invariance Gate", proc_sc_md.stdout)
        self.assertIn("Kernel Launch Reduction", proc_sc_md.stdout)
        self.assertIn("109.00 MiB", proc_sc_md.stdout)
        self.assertNotIn("1000x", proc_sc_md.stdout)


if __name__ == "__main__":
    unittest.main()
