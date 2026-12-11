#!/usr/bin/env python3
"""Unit and CLI tests for scripts/mix_lora_merge.py."""

from __future__ import annotations

from array import array
import json
import math
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "mix_lora_merge.py"
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import mix_lora_merge as merger  # noqa: E402
import mix_lora_tool as tool  # noqa: E402


def _matmul(b_flat: Sequence[float], a_flat: Sequence[float], n_out: int, rank: int, k_in: int) -> List[List[float]]:
    """Compute (B @ A) where B is row-major [n_out, rank] and A is row-major [rank, k_in]."""
    out: List[List[float]] = []
    for o in range(n_out):
        row: List[float] = []
        b_off = o * rank
        for k in range(k_in):
            acc = 0.0
            for r in range(rank):
                acc += b_flat[b_off + r] * a_flat[r * k_in + k]
            row.append(acc)
        out.append(row)
    return out


def _max_abs_diff(m1: Sequence[Sequence[float]], m2: Sequence[Sequence[float]]) -> float:
    max_d = 0.0
    for r1, r2 in zip(m1, m2):
        for v1, v2 in zip(r1, r2):
            d = abs(v1 - v2)
            if d > max_d:
                max_d = d
    return max_d


def _pack_f32(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _pack_f16(vals: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vals)}e", *vals)


def _pack_bf16(vals: Sequence[float]) -> bytes:
    u32 = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    return struct.pack(f"<{len(vals)}H", *((v >> 16) & 0xFFFF for v in u32))


def _pack_q8_0(vals: Sequence[float]) -> bytes:
    """Quantize float values into GGML Q8_0 blocks (2-byte f16 scale + 32 int8)."""
    assert len(vals) % 32 == 0
    out = bytearray()
    for i in range(0, len(vals), 32):
        block = vals[i:i + 32]
        amax = max(abs(x) for x in block)
        d = amax / 127.0 if amax > 0.0 else 0.0
        # Round scale through f16 so dequantization matches exact stored scale
        d_f16 = struct.unpack("<e", struct.pack("<e", d))[0]
        inv_d = (1.0 / d_f16) if d_f16 != 0.0 else 0.0
        qs = [max(-127, min(127, int(round(x * inv_d)))) for x in block]
        out += struct.pack("<e32b", d_f16, *qs)
    return bytes(out)


def _write_safetensors(path: Path, tensors: Dict[str, Tuple[str, Sequence[int], bytes]]) -> None:
    """Write a valid safetensors file from {name: (dtype, shape, raw_bytes)}."""
    header: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    chunks: List[bytes] = []
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)


class MixLoraMergeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_merge_algebraic_equivalence_ranks_alphas_weights_and_partial_overlap(self) -> None:
        """Verify B_merged @ A_merged == s1*(B1 @ A1) + s2*(B2 @ A2) across different ranks,
        alphas, weights, dtypes (F16/F32/Q8_0/BF16), and partial tensor overlap."""
        # Shared tensor: blk.3.attn_q.weight (k_in=32, n_out=16; r1=2, r2=3 -> r_merged=5)
        k_in, n_out = 32, 16
        r1, r2 = 2, 3
        alpha1, alpha2 = 8.0, 6.0
        w1, w2 = 0.75, 1.25

        a1 = [((i * 7 + 3) % 19 - 9) * 0.05 for i in range(r1 * k_in)]
        b1 = [((i * 11 + 5) % 17 - 8) * 0.04 for i in range(n_out * r1)]
        a2 = [((i * 13 + 1) % 23 - 11) * 0.03 for i in range(r2 * k_in)]
        b2 = [((i * 5 + 7) % 15 - 7) * 0.06 for i in range(n_out * r2)]

        # Adapter-1-only tensor: blk.0.attn_qkv_gate.weight (k_in=32, n_out=8, r1=2)
        only1_a = [((i * 3 + 2) % 13 - 6) * 0.05 for i in range(r1 * 32)]
        only1_b = [((i * 9 + 4) % 11 - 5) * 0.05 for i in range(8 * r1)]

        # Adapter-2-only tensor: blk.1.ffn_down_shexp.weight (k_in=16, n_out=12, r2=3)
        only2_a = [((i * 5 + 1) % 17 - 8) * 0.04 for i in range(r2 * 16)]
        only2_b = [((i * 7 + 2) % 19 - 9) * 0.04 for i in range(12 * r2)]

        # Adapter 1 uses F32 for shared A, Q8_0 for shared B, F16 for only1
        q8_b1_bytes = _pack_q8_0(b1)
        b1_dequant = list(merger.q8_0_bytes_to_f32_array(q8_b1_bytes, len(b1)))

        lora1_path = self.tmp_dir / "lora1.gguf"
        merger.write_gguf_v3(
            str(lora1_path),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("general.architecture", merger.GGUF_TYPE_STRING, "qwen4moe"),
                ("general.alignment", merger.GGUF_TYPE_UINT32, 32),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, alpha1),
            ],
            tensors=[
                ("blk.3.attn_q.weight.lora_a", [k_in, r1], merger.GGML_TYPE_F32, _pack_f32(a1)),
                ("blk.3.attn_q.weight.lora_b", [r1, n_out], merger.GGML_TYPE_Q8_0, q8_b1_bytes),
                ("blk.0.attn_qkv_gate.weight.lora_a", [32, r1], merger.GGML_TYPE_F16, _pack_f16(only1_a)),
                ("blk.0.attn_qkv_gate.weight.lora_b", [r1, 8], merger.GGML_TYPE_F16, _pack_f16(only1_b)),
            ],
        )

        # Adapter 2 uses F16 for shared A/B and BF16 for only2
        lora2_path = self.tmp_dir / "lora2.gguf"
        merger.write_gguf_v3(
            str(lora2_path),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("general.architecture", merger.GGUF_TYPE_STRING, "qwen4moe"),
                ("general.alignment", merger.GGUF_TYPE_UINT32, 32),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, alpha2),
            ],
            tensors=[
                ("blk.3.attn_q.weight.lora_a", [k_in, r2], merger.GGML_TYPE_F16, _pack_f16(a2)),
                ("blk.3.attn_q.weight.lora_b", [r2, n_out], merger.GGML_TYPE_F16, _pack_f16(b2)),
                ("blk.1.ffn_down_shexp.weight.lora_a", [16, r2], merger.GGML_TYPE_BF16, _pack_bf16(only2_a)),
                ("blk.1.ffn_down_shexp.weight.lora_b", [r2, 12], merger.GGML_TYPE_BF16, _pack_bf16(only2_b)),
            ],
        )

        merged_path = self.tmp_dir / "merged.gguf"
        summary = merger.merge_gguf_loras(
            [f"{lora1_path}@{w1}", f"{lora2_path}@{w2}"],
            str(merged_path),
        )

        self.assertEqual(summary["pair_count"], 3)
        self.assertEqual(summary["ranks"], [2, 3, 5])
        self.assertEqual(summary["alignment"], 32)
        self.assertAlmostEqual(summary["adapter_lora_alpha"], 5.0, places=5)
        self.assertIn("blk.0.attn_qkv_gate.weight.alpha", summary["per_tensor_alpha_overrides"])
        self.assertIn("blk.1.ffn_down_shexp.weight.alpha", summary["per_tensor_alpha_overrides"])

        loaded = merger.read_gguf_lora(str(merged_path))
        self.assertEqual(loaded["version"], 3)
        self.assertEqual(loaded["metadata"]["general.type"], "adapter")
        self.assertEqual(loaded["metadata"]["adapter.type"], "lora")
        self.assertEqual(loaded["metadata"]["general.architecture"], "qwen4moe")
        self.assertEqual(loaded["metadata"]["general.alignment"], 32)

        # Every merged pair must be FP16 and have exact effective scale == 1.0 at load time
        for base, pair in loaded["pairs"].items():
            self.assertEqual(pair["a_ttype"], merger.GGML_TYPE_F16, f"{base} lora_a not F16")
            self.assertEqual(pair["b_ttype"], merger.GGML_TYPE_F16, f"{base} lora_b not F16")
            eff = merger.compute_effective_scale(pair["alpha"], pair["rank"], 1.0)
            self.assertAlmostEqual(eff, 1.0, places=6, msg=f"effective scale mismatch for {base}")

        # 1. Shared tensor mathematical equivalence: B_m @ A_m == s1*(B1 @ A1) + s2*(B2 @ A2)
        p_shared = loaded["pairs"]["blk.3.attn_q.weight"]
        self.assertEqual((p_shared["k_in"], p_shared["rank"], p_shared["n_out"]), (k_in, r1 + r2, n_out))
        s1 = (alpha1 / r1) * w1
        s2 = (alpha2 / r2) * w2
        m1 = _matmul(b1_dequant, a1, n_out, r1, k_in)
        m2 = _matmul(b2, a2, n_out, r2, k_in)
        expected_shared = [
            [s1 * m1[o][k] + s2 * m2[o][k] for k in range(k_in)]
            for o in range(n_out)
        ]
        actual_shared = _matmul(p_shared["b"], p_shared["a"], n_out, r1 + r2, k_in)
        self.assertLess(_max_abs_diff(actual_shared, expected_shared), 1e-2)

        # 2. Adapter-1-only tensor equivalence
        p_only1 = loaded["pairs"]["blk.0.attn_qkv_gate.weight"]
        self.assertEqual((p_only1["k_in"], p_only1["rank"], p_only1["n_out"]), (32, r1, 8))
        m_only1 = _matmul(only1_b, only1_a, 8, r1, 32)
        expected_only1 = [[s1 * v for v in row] for row in m_only1]
        actual_only1 = _matmul(p_only1["b"], p_only1["a"], 8, r1, 32)
        self.assertLess(_max_abs_diff(actual_only1, expected_only1), 1e-2)

        # 3. Adapter-2-only tensor equivalence
        p_only2 = loaded["pairs"]["blk.1.ffn_down_shexp.weight"]
        self.assertEqual((p_only2["k_in"], p_only2["rank"], p_only2["n_out"]), (16, r2, 12))
        m_only2 = _matmul(only2_b, only2_a, 12, r2, 16)
        expected_only2 = [[s2 * v for v in row] for row in m_only2]
        actual_only2 = _matmul(p_only2["b"], p_only2["a"], 12, r2, 16)
        self.assertLess(_max_abs_diff(actual_only2, expected_only2), 1e-2)

    def test_merge_3d_moe_experts_equivalence(self) -> None:
        """Verify 3D MoE tensor merging preserves per-expert B_m[e] @ A_m[e]."""
        k_in, n_out, n_exp = 8, 6, 3
        r1, r2 = 2, 1
        a1 = [((i * 3 + 1) % 11 - 5) * 0.05 for i in range(n_exp * r1 * k_in)]
        b1 = [((i * 5 + 2) % 9 - 4) * 0.06 for i in range(n_exp * n_out * r1)]
        a2 = [((i * 7 + 3) % 13 - 6) * 0.04 for i in range(n_exp * r2 * k_in)]
        b2 = [((i * 2 + 5) % 11 - 5) * 0.05 for i in range(n_exp * n_out * r2)]

        p1 = self.tmp_dir / "moe1.gguf"
        p2 = self.tmp_dir / "moe2.gguf"
        out = self.tmp_dir / "moe_merged.gguf"

        merger.write_gguf_v3(
            str(p1),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, 4.0),
            ],
            tensors=[
                ("blk.2.ffn_down_exps.weight.lora_a", [k_in, r1, n_exp], merger.GGML_TYPE_F16, _pack_f16(a1)),
                ("blk.2.ffn_down_exps.weight.lora_b", [r1, n_out, n_exp], merger.GGML_TYPE_F16, _pack_f16(b1)),
            ],
        )
        merger.write_gguf_v3(
            str(p2),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, 2.0),
            ],
            tensors=[
                ("blk.2.ffn_down_exps.weight.lora_a", [k_in, r2, n_exp], merger.GGML_TYPE_F32, _pack_f32(a2)),
                ("blk.2.ffn_down_exps.weight.lora_b", [r2, n_out, n_exp], merger.GGML_TYPE_F32, _pack_f32(b2)),
            ],
        )

        merger.merge_gguf_loras([f"{p1}@0.5", f"{p2}@1.5"], str(out))
        loaded = merger.read_gguf_lora(str(out))
        pair = loaded["pairs"]["blk.2.ffn_down_exps.weight"]
        self.assertEqual((pair["k_in"], pair["rank"], pair["n_out"], pair["n_exp"]), (k_in, r1 + r2, n_out, n_exp))

        s1 = (4.0 / r1) * 0.5
        s2 = (2.0 / r2) * 1.5
        for e in range(n_exp):
            a1_e = a1[e * r1 * k_in:(e + 1) * r1 * k_in]
            b1_e = b1[e * n_out * r1:(e + 1) * n_out * r1]
            a2_e = a2[e * r2 * k_in:(e + 1) * r2 * k_in]
            b2_e = b2[e * n_out * r2:(e + 1) * n_out * r2]
            am_e = pair["a"][e * (r1 + r2) * k_in:(e + 1) * (r1 + r2) * k_in]
            bm_e = pair["b"][e * n_out * (r1 + r2):(e + 1) * n_out * (r1 + r2)]

            m1 = _matmul(b1_e, a1_e, n_out, r1, k_in)
            m2 = _matmul(b2_e, a2_e, n_out, r2, k_in)
            exp = [[s1 * m1[o][k] + s2 * m2[o][k] for k in range(k_in)] for o in range(n_out)]
            act = _matmul(bm_e, am_e, n_out, r1 + r2, k_in)
            self.assertLess(_max_abs_diff(act, exp), 1e-2)

    def test_from_safetensors_key_mapping_dtypes_and_tool_inspect(self) -> None:
        """Build synthetic adapter_config.json + adapter_model.safetensors with FP16, BF16,
        FP32 tensors (including GDN in_proj_qkvz and QSA q_proj with exact Qwen4 shapes),
        convert to GGUF, and verify both mix_lora_tool.inspect_lora and exact values."""
        adapter_dir = self.tmp_dir / "hf_peft_lora"
        adapter_dir.mkdir()

        config = {
            "peft_type": "LORA",
            "r": 4,
            "lora_alpha": 32,
            "target_modules": ["q_proj", "in_proj_qkvz", "out_proj", "down_proj"],
        }
        (adapter_dir / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")

        rank = 4
        # Exact Qwen4-35B-A3B-mix-s shapes so mix_lora_tool.inspect_lora reports compatible=True!
        # 1. Layer 0 (GDN): linear_attn.in_proj_qkvz -> blk.0.attn_qkv_gate.weight (2048 -> 12288), FP16
        gdn_a_vals = [((i % 17) - 8) * 0.02 for i in range(rank * 2048)]
        gdn_b_vals = [((i % 13) - 6) * 0.01 for i in range(12288 * rank)]

        # 2. Layer 3 (QSA): self_attn.q_proj -> blk.3.attn_q.weight (2048 -> 8192), BF16
        qsa_a_vals = [((i % 19) - 9) * 0.025 for i in range(rank * 2048)]
        qsa_b_vals = [((i % 11) - 5) * 0.015 for i in range(8192 * rank)]

        # 3. Layer 1 (GDN): linear_attn.out_proj -> blk.1.ssm_out.weight (4096 -> 2048), FP32
        ssm_a_vals = [((i % 23) - 11) * 0.01 for i in range(rank * 4096)]
        ssm_b_vals = [((i % 15) - 7) * 0.02 for i in range(2048 * rank)]

        # 4. Layer 1 (GDN): mlp.shared_expert.down_proj -> blk.1.ffn_down_shexp.weight (512 -> 2048), FP32
        sh_a_vals = [((i % 9) - 4) * 0.05 for i in range(rank * 512)]
        sh_b_vals = [((i % 7) - 3) * 0.05 for i in range(2048 * rank)]

        tensors = {
            "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight": (
                "F16", [rank, 2048], _pack_f16(gdn_a_vals),
            ),
            "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_B.weight": (
                "F16", [12288, rank], _pack_f16(gdn_b_vals),
            ),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": (
                "BF16", [rank, 2048], _pack_bf16(qsa_a_vals),
            ),
            "base_model.model.model.layers.3.self_attn.q_proj.lora_B.weight": (
                "BF16", [8192, rank], _pack_bf16(qsa_b_vals),
            ),
            "base_model.model.model.layers.1.linear_attn.out_proj.lora_A.weight": (
                "F32", [rank, 4096], _pack_f32(ssm_a_vals),
            ),
            "base_model.model.model.layers.1.linear_attn.out_proj.lora_B.weight": (
                "F32", [2048, rank], _pack_f32(ssm_b_vals),
            ),
            "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_A.weight": (
                "F32", [rank, 512], _pack_f32(sh_a_vals),
            ),
            "base_model.model.model.layers.1.mlp.shared_expert.down_proj.lora_B.weight": (
                "F32", [2048, rank], _pack_f32(sh_b_vals),
            ),
        }
        _write_safetensors(adapter_dir / "adapter_model.safetensors", tensors)

        out_gguf = self.tmp_dir / "converted.gguf"
        res = merger.convert_safetensors_to_gguf(adapter_dir=str(adapter_dir), output_path=str(out_gguf))

        self.assertEqual(res["pair_count"], 4)
        self.assertEqual(res["tensor_count"], 8)
        self.assertEqual(res["ranks"], [4])
        self.assertEqual(res["source_dtypes"], {"BF16": 2, "F16": 2, "F32": 4})
        self.assertAlmostEqual(res["adapter_lora_alpha"], 32.0, places=5)

        # Verify generated GGUF parses cleanly with scripts/mix_lora_tool.py
        info = tool.inspect_lora(str(out_gguf))
        self.assertEqual(info["format"], "gguf")
        self.assertEqual(info["format_version"], 3)
        self.assertAlmostEqual(info["alpha"], 32.0, places=5)
        self.assertEqual(info["supported_pair_count"], 4)
        self.assertEqual(info["effective_pair_count"], 5)  # 1 fused attn_qkv_gate splits into 2
        self.assertTrue(info["fused_attn_qkv_gate"]["detected"])
        self.assertEqual(info["fused_attn_qkv_gate"]["layers"], [0])
        self.assertEqual(info["dtypes"], {"F16": 8})
        self.assertEqual(info["ranks"], [4])
        self.assertEqual(info["shape_mismatches"], [])
        self.assertTrue(info["compatible"])

        # Verify metadata and tensor values match
        loaded = merger.read_gguf_lora(str(out_gguf))
        self.assertEqual(loaded["metadata"]["general.type"], "adapter")
        self.assertEqual(loaded["metadata"]["adapter.type"], "lora")
        self.assertEqual(loaded["metadata"]["general.architecture"], "qwen4moe")
        self.assertEqual(loaded["metadata"]["general.alignment"], 32)
        self.assertAlmostEqual(loaded["metadata"]["adapter.lora.alpha"], 32.0, places=5)

        # Spot-check decoded values across FP16, BF16, and FP32 sources
        p_gdn = loaded["pairs"]["blk.0.attn_qkv_gate.weight"]
        self.assertEqual((p_gdn["k_in"], p_gdn["rank"], p_gdn["n_out"]), (2048, rank, 12288))
        for i in range(0, len(gdn_a_vals), 97):
            self.assertAlmostEqual(p_gdn["a"][i], gdn_a_vals[i], delta=1e-3)

        p_qsa = loaded["pairs"]["blk.3.attn_q.weight"]
        self.assertEqual((p_qsa["k_in"], p_qsa["rank"], p_qsa["n_out"]), (2048, rank, 8192))
        for i in range(0, len(qsa_a_vals), 97):
            self.assertAlmostEqual(p_qsa["a"][i], qsa_a_vals[i], delta=2e-3)

        p_ssm = loaded["pairs"]["blk.1.ssm_out.weight"]
        self.assertEqual((p_ssm["k_in"], p_ssm["rank"], p_ssm["n_out"]), (4096, rank, 2048))
        for i in range(0, len(ssm_b_vals), 97):
            self.assertAlmostEqual(p_ssm["b"][i], ssm_b_vals[i], delta=1e-3)

    def test_hf_peft_key_mapping_table(self) -> None:
        cases = {
            "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight": "blk.3.attn_q.weight.lora_a",
            "base_model.model.model.layers.3.self_attn.k_proj.lora_B.weight": "blk.3.attn_k.weight.lora_b",
            "base_model.model.model.layers.3.self_attn.v_proj.lora_A.weight": "blk.3.attn_v.weight.lora_a",
            "base_model.model.model.layers.3.self_attn.o_proj.lora_B.weight": "blk.3.attn_output.weight.lora_b",
            "base_model.model.model.layers.0.linear_attn.in_proj_qkvz.lora_A.weight": "blk.0.attn_qkv_gate.weight.lora_a",
            "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": "blk.0.attn_qkv.weight.lora_a",
            "base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight": "blk.0.attn_gate.weight.lora_b",
            "base_model.model.model.layers.0.linear_attn.in_proj_ba.lora_A.weight": "blk.0.ssm_ba.weight.lora_a",
            "base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight": "blk.0.ssm_out.weight.lora_b",
            "base_model.model.model.layers.2.mlp.gate_proj.lora_A.weight": "blk.2.ffn_gate.weight.lora_a",
            "base_model.model.model.layers.2.mlp.up_proj.lora_B.weight": "blk.2.ffn_up.weight.lora_b",
            "base_model.model.model.layers.2.mlp.down_proj.lora_A.weight": "blk.2.ffn_down.weight.lora_a",
            "base_model.model.model.layers.2.mlp.shared_expert.gate_proj.lora_A.weight": "blk.2.ffn_gate_shexp.weight.lora_a",
            "base_model.model.model.layers.2.mlp.shared_expert.up_proj.lora_B.weight": "blk.2.ffn_up_shexp.weight.lora_b",
            "base_model.model.model.layers.2.mlp.shared_expert.down_proj.lora_A.weight": "blk.2.ffn_down_shexp.weight.lora_a",
            "base_model.model.lm_head.lora_A.weight": "output.weight.lora_a",
            "base_model.model.model.lm_head.lora_B.default.weight": "output.weight.lora_b",
            "model.language_model.layers.8.mlp.experts.down_proj.lora_A.weight": "blk.8.ffn_down_exps.weight.lora_a",
            "model.language_model.layers.8.mlp.experts.down_proj.lora_B.weight": "blk.8.ffn_down_exps.weight.lora_b",
            "model.language_model.layers.8.linear_attn.out_proj.lora_A.weight": "blk.8.ssm_out.weight.lora_a",
            "model.language_model.layers.11.self_attn.o_proj.lora_B.weight": "blk.11.attn_output.weight.lora_b",
            "model.language_model.layers.8.mlp.shared_expert.down_proj.lora_A.weight": "blk.8.ffn_down_shexp.weight.lora_a",
            "model.language_model.layers.8.linear_attn.in_proj_qkv.lora_A.weight": "blk.8.attn_qkv.weight.lora_a",
            "model.language_model.layers.8.linear_attn.in_proj_z.lora_B.weight": "blk.8.attn_gate.weight.lora_b",
            "base_model.model.model.language_model.layers.8.mlp.experts.down_proj.lora_A.weight": "blk.8.ffn_down_exps.weight.lora_a",
        }
        for hf_key, expected in cases.items():
            mapped = merger.map_hf_peft_key_to_gguf(hf_key)
            self.assertIsNotNone(mapped, f"failed to map {hf_key}")
            assert mapped is not None
            self.assertEqual(mapped[0], expected)

    def test_cli_merge_and_from_safetensors(self) -> None:
        """End-to-end CLI test for both subcommands using --safetensors/--config and merge."""
        st_path = self.tmp_dir / "custom_adapter.safetensors"
        cfg_path = self.tmp_dir / "custom_config.json"
        cfg_path.write_text(json.dumps({"r": 2, "lora_alpha": 16}), encoding="utf-8")

        _write_safetensors(
            st_path,
            {
                "base_model.model.lm_head.lora_A.weight": ("F16", [2, 8], _pack_f16([0.1] * 16)),
                "base_model.model.lm_head.lora_B.weight": ("F16", [12, 2], _pack_f16([0.2] * 24)),
            },
        )

        gguf_a = self.tmp_dir / "a.gguf"
        gguf_b = self.tmp_dir / "b.gguf"
        gguf_merged = self.tmp_dir / "ab_merged.gguf"

        proc_st = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "from-safetensors",
                "--safetensors", str(st_path),
                "--config", str(cfg_path),
                "-o", str(gguf_a),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_st.returncode, 0, proc_st.stderr)
        st_json = json.loads(proc_st.stdout)
        self.assertEqual(st_json["pair_count"], 1)

        # Create second GGUF for CLI merge
        merger.write_gguf_v3(
            str(gguf_b),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, 8.0),
            ],
            tensors=[
                ("output.weight.lora_a", [8, 2], merger.GGML_TYPE_F32, _pack_f32([0.3] * 16)),
                ("output.weight.lora_b", [2, 12], merger.GGML_TYPE_F32, _pack_f32([0.4] * 24)),
            ],
        )

        proc_merge = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "merge",
                f"{gguf_a}@1.0",
                f"{gguf_b}@0.5",
                "-o", str(gguf_merged),
                "--json",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_merge.returncode, 0, proc_merge.stderr)
        merge_json = json.loads(proc_merge.stdout)
        self.assertEqual(merge_json["pair_count"], 1)
        self.assertEqual(merge_json["ranks"], [4])
        self.assertAlmostEqual(merge_json["adapter_lora_alpha"], 4.0, places=5)

        # Error check: merge with only 1 input must return non-zero exit code
        proc_err = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "merge", str(gguf_a), "-o", str(gguf_merged)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc_err.returncode, 0)


    def test_from_safetensors_vlm_prefix_and_3d_routed_experts_rank2(self) -> None:
        """Convert VLM-prefixed (model.language_model.layers.8.*) rank-2 3D routed-expert LoRA
        (mlp.experts.down_proj, n_exp=256) + linear_attn.out_proj + self_attn.o_proj +
        mlp.shared_expert.down_proj and verify GGUF dims, values, and mix_lora_tool compatibility."""
        adapter_dir = self.tmp_dir / "vlm_qwen4_lora"
        adapter_dir.mkdir()

        rank = 2
        n_exp = 256
        config = {
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": 4,
            "target_modules": ["down_proj", "out_proj", "o_proj"],
        }
        (adapter_dir / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")

        # 1. 3D routed experts: [n_exp=256, rank=2, k_in=512] and [n_exp=256, n_out=2048, rank=2]
        exp_a_vals = [((i % 13) - 6) * 0.01 for i in range(n_exp * rank * 512)]
        exp_b_vals = [((i % 11) - 5) * 0.01 for i in range(n_exp * 2048 * rank)]

        # 2. linear_attn.out_proj -> blk.8.ssm_out.weight (4096 -> 2048)
        ssm_a_vals = [((i % 17) - 8) * 0.01 for i in range(rank * 4096)]
        ssm_b_vals = [((i % 15) - 7) * 0.01 for i in range(2048 * rank)]

        # 3. self_attn.o_proj -> blk.11.attn_output.weight (4096 -> 2048)
        o_a_vals = [((i % 19) - 9) * 0.01 for i in range(rank * 4096)]
        o_b_vals = [((i % 7) - 3) * 0.02 for i in range(2048 * rank)]

        # 4. mlp.shared_expert.down_proj -> blk.8.ffn_down_shexp.weight (512 -> 2048)
        sh_a_vals = [((i % 9) - 4) * 0.02 for i in range(rank * 512)]
        sh_b_vals = [((i % 5) - 2) * 0.02 for i in range(2048 * rank)]

        tensors = {
            "model.language_model.layers.8.mlp.experts.down_proj.lora_A.weight": (
                "BF16", [n_exp, rank, 512], _pack_bf16(exp_a_vals),
            ),
            "model.language_model.layers.8.mlp.experts.down_proj.lora_B.weight": (
                "BF16", [n_exp, 2048, rank], _pack_bf16(exp_b_vals),
            ),
            "model.language_model.layers.8.linear_attn.out_proj.lora_A.weight": (
                "F16", [rank, 4096], _pack_f16(ssm_a_vals),
            ),
            "model.language_model.layers.8.linear_attn.out_proj.lora_B.weight": (
                "F16", [2048, rank], _pack_f16(ssm_b_vals),
            ),
            "model.language_model.layers.11.self_attn.o_proj.lora_A.weight": (
                "F16", [rank, 4096], _pack_f16(o_a_vals),
            ),
            "model.language_model.layers.11.self_attn.o_proj.lora_B.weight": (
                "F16", [2048, rank], _pack_f16(o_b_vals),
            ),
            "model.language_model.layers.8.mlp.shared_expert.down_proj.lora_A.weight": (
                "F32", [rank, 512], _pack_f32(sh_a_vals),
            ),
            "model.language_model.layers.8.mlp.shared_expert.down_proj.lora_B.weight": (
                "F32", [2048, rank], _pack_f32(sh_b_vals),
            ),
        }
        _write_safetensors(adapter_dir / "adapter_model.safetensors", tensors)

        out_gguf = self.tmp_dir / "vlm_converted.gguf"
        res = merger.convert_safetensors_to_gguf(
            adapter_dir=str(adapter_dir),
            output_path=str(out_gguf),
            strict=True,
        )

        self.assertEqual(res["pair_count"], 4)
        self.assertEqual(res["tensor_count"], 8)
        self.assertEqual(res["ranks"], [2])
        self.assertEqual(res["skipped_keys"], [])

        info = tool.inspect_lora(str(out_gguf))
        self.assertTrue(info["compatible"], msg=f"warnings={info.get('warnings')}, mismatches={info.get('shape_mismatches')}")
        self.assertEqual(info["supported_pair_count"], 4)
        self.assertEqual(info["ranks"], [2])
        self.assertEqual(info["shape_mismatches"], [])

        loaded = merger.read_gguf_lora(str(out_gguf))
        p_exp = loaded["pairs"]["blk.8.ffn_down_exps.weight"]
        self.assertEqual((p_exp["k_in"], p_exp["rank"], p_exp["n_out"], p_exp["n_exp"]), (512, 2, 2048, 256))
        self.assertIn("blk.8.ssm_out.weight", loaded["pairs"])
        self.assertIn("blk.11.attn_output.weight", loaded["pairs"])
        self.assertIn("blk.8.ffn_down_shexp.weight", loaded["pairs"])
        for i in range(0, len(exp_a_vals), 1021):
            self.assertAlmostEqual(p_exp["a"][i], exp_a_vals[i], delta=2e-3)

    def test_merge_sparse_layers_with_dense_trunk_rank_preserving(self) -> None:
        """Verify rank-preserving merge of sparse-layer GGUF (blk.11/15/19, r=2) with
        dense-trunk GGUF (blk.0/1/2 + overlapping blk.11/19, r=6)."""
        r_sparse, alpha_sparse, w_sparse = 2, 4.0, 0.5
        r_dense, alpha_dense, w_dense = 6, 12.0, 1.0

        # Sparse adapter tensors (blk.11, blk.15, blk.19)
        sp_11_a = [((i * 3 + 1) % 13 - 6) * 0.04 for i in range(r_sparse * 16)]
        sp_11_b = [((i * 5 + 2) % 11 - 5) * 0.04 for i in range(12 * r_sparse)]
        sp_15_a = [((i * 7 + 3) % 15 - 7) * 0.03 for i in range(r_sparse * 16)]
        sp_15_b = [((i * 2 + 1) % 9 - 4) * 0.05 for i in range(8 * r_sparse)]
        n_exp = 4
        sp_19_a = [((i * 5 + 1) % 11 - 5) * 0.03 for i in range(n_exp * r_sparse * 8)]
        sp_19_b = [((i * 3 + 4) % 13 - 6) * 0.03 for i in range(n_exp * 6 * r_sparse)]

        sparse_path = self.tmp_dir / "sparse.gguf"
        merger.write_gguf_v3(
            str(sparse_path),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("general.architecture", merger.GGUF_TYPE_STRING, "qwen4moe"),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, alpha_sparse),
            ],
            tensors=[
                ("blk.11.attn_q.weight.lora_a", [16, r_sparse], merger.GGML_TYPE_F16, _pack_f16(sp_11_a)),
                ("blk.11.attn_q.weight.lora_b", [r_sparse, 12], merger.GGML_TYPE_F16, _pack_f16(sp_11_b)),
                ("blk.15.attn_output.weight.lora_a", [16, r_sparse], merger.GGML_TYPE_F16, _pack_f16(sp_15_a)),
                ("blk.15.attn_output.weight.lora_b", [r_sparse, 8], merger.GGML_TYPE_F16, _pack_f16(sp_15_b)),
                ("blk.19.ffn_down_exps.weight.lora_a", [8, r_sparse, n_exp], merger.GGML_TYPE_F16, _pack_f16(sp_19_a)),
                ("blk.19.ffn_down_exps.weight.lora_b", [r_sparse, 6, n_exp], merger.GGML_TYPE_F16, _pack_f16(sp_19_b)),
            ],
        )

        # Dense-trunk adapter tensors (blk.0, blk.1, blk.2 + overlapping blk.11, blk.19)
        dn_0_qkv_a = [((i * 7 + 2) % 17 - 8) * 0.02 for i in range(r_dense * 16)]
        dn_0_qkv_b = [((i * 3 + 5) % 13 - 6) * 0.02 for i in range(12 * r_dense)]
        dn_1_ssm_a = [((i * 5 + 3) % 11 - 5) * 0.02 for i in range(r_dense * 16)]
        dn_1_ssm_b = [((i * 7 + 1) % 15 - 7) * 0.02 for i in range(8 * r_dense)]
        dn_2_sh_a = [((i * 2 + 3) % 9 - 4) * 0.03 for i in range(r_dense * 8)]
        dn_2_sh_b = [((i * 5 + 4) % 11 - 5) * 0.03 for i in range(12 * r_dense)]
        dn_11_a = [((i * 11 + 1) % 19 - 9) * 0.02 for i in range(r_dense * 16)]
        dn_11_b = [((i * 3 + 7) % 13 - 6) * 0.02 for i in range(12 * r_dense)]
        dn_19_a = [((i * 9 + 2) % 17 - 8) * 0.02 for i in range(n_exp * r_dense * 8)]
        dn_19_b = [((i * 7 + 5) % 11 - 5) * 0.02 for i in range(n_exp * 6 * r_dense)]

        dense_path = self.tmp_dir / "dense_trunk.gguf"
        merger.write_gguf_v3(
            str(dense_path),
            kv_entries=[
                ("general.type", merger.GGUF_TYPE_STRING, "adapter"),
                ("general.architecture", merger.GGUF_TYPE_STRING, "qwen4moe"),
                ("adapter.type", merger.GGUF_TYPE_STRING, "lora"),
                ("adapter.lora.alpha", merger.GGUF_TYPE_FLOAT32, alpha_dense),
            ],
            tensors=[
                ("blk.0.attn_qkv.weight.lora_a", [16, r_dense], merger.GGML_TYPE_F16, _pack_f16(dn_0_qkv_a)),
                ("blk.0.attn_qkv.weight.lora_b", [r_dense, 12], merger.GGML_TYPE_F16, _pack_f16(dn_0_qkv_b)),
                ("blk.1.ssm_out.weight.lora_a", [16, r_dense], merger.GGML_TYPE_F16, _pack_f16(dn_1_ssm_a)),
                ("blk.1.ssm_out.weight.lora_b", [r_dense, 8], merger.GGML_TYPE_F16, _pack_f16(dn_1_ssm_b)),
                ("blk.2.ffn_down_shexp.weight.lora_a", [8, r_dense], merger.GGML_TYPE_F16, _pack_f16(dn_2_sh_a)),
                ("blk.2.ffn_down_shexp.weight.lora_b", [r_dense, 12], merger.GGML_TYPE_F16, _pack_f16(dn_2_sh_b)),
                ("blk.11.attn_q.weight.lora_a", [16, r_dense], merger.GGML_TYPE_F16, _pack_f16(dn_11_a)),
                ("blk.11.attn_q.weight.lora_b", [r_dense, 12], merger.GGML_TYPE_F16, _pack_f16(dn_11_b)),
                ("blk.19.ffn_down_exps.weight.lora_a", [8, r_dense, n_exp], merger.GGML_TYPE_F16, _pack_f16(dn_19_a)),
                ("blk.19.ffn_down_exps.weight.lora_b", [r_dense, 6, n_exp], merger.GGML_TYPE_F16, _pack_f16(dn_19_b)),
            ],
        )

        out_path = self.tmp_dir / "sparse_dense_merged.gguf"
        summary = merger.merge_gguf_loras(
            [f"{sparse_path}@{w_sparse}", f"{dense_path}@{w_dense}"],
            str(out_path),
        )

        self.assertEqual(summary["pair_count"], 6)
        self.assertEqual(summary["ranks"], [2, 6, 8])
        self.assertAlmostEqual(summary["adapter_lora_alpha"], 8.0, places=5)
        self.assertEqual(summary["per_tensor_alpha_overrides"]["blk.15.attn_output.weight.alpha"], 2.0)
        self.assertEqual(summary["per_tensor_alpha_overrides"]["blk.0.attn_qkv.weight.alpha"], 6.0)
        self.assertEqual(summary["per_tensor_alpha_overrides"]["blk.1.ssm_out.weight.alpha"], 6.0)
        self.assertEqual(summary["per_tensor_alpha_overrides"]["blk.2.ffn_down_shexp.weight.alpha"], 6.0)

        loaded = merger.read_gguf_lora(str(out_path))
        s_sp = (alpha_sparse / r_sparse) * w_sparse
        s_dn = (alpha_dense / r_dense) * w_dense

        # Sparse-only layer blk.15 preserves rank=2 and exact scaled matrix
        p15 = loaded["pairs"]["blk.15.attn_output.weight"]
        self.assertEqual(p15["rank"], r_sparse)
        m15_exp = [[s_sp * v for v in row] for row in _matmul(sp_15_b, sp_15_a, 8, r_sparse, 16)]
        m15_act = _matmul(p15["b"], p15["a"], 8, r_sparse, 16)
        self.assertLess(_max_abs_diff(m15_act, m15_exp), 1e-2)

        # Overlapping 2D layer blk.11 preserves combined rank=8 and algebraic sum
        p11 = loaded["pairs"]["blk.11.attn_q.weight"]
        self.assertEqual(p11["rank"], r_sparse + r_dense)
        m11_sp = _matmul(sp_11_b, sp_11_a, 12, r_sparse, 16)
        m11_dn = _matmul(dn_11_b, dn_11_a, 12, r_dense, 16)
        m11_exp = [[s_sp * m11_sp[o][k] + s_dn * m11_dn[o][k] for k in range(16)] for o in range(12)]
        m11_act = _matmul(p11["b"], p11["a"], 12, r_sparse + r_dense, 16)
        self.assertLess(_max_abs_diff(m11_act, m11_exp), 1e-2)

        # Overlapping 3D MoE layer blk.19 preserves combined rank=8 per expert
        p19 = loaded["pairs"]["blk.19.ffn_down_exps.weight"]
        self.assertEqual((p19["k_in"], p19["rank"], p19["n_out"], p19["n_exp"]), (8, r_sparse + r_dense, 6, n_exp))
        for e in range(n_exp):
            a1_e = sp_19_a[e * r_sparse * 8:(e + 1) * r_sparse * 8]
            b1_e = sp_19_b[e * 6 * r_sparse:(e + 1) * 6 * r_sparse]
            a2_e = dn_19_a[e * r_dense * 8:(e + 1) * r_dense * 8]
            b2_e = dn_19_b[e * 6 * r_dense:(e + 1) * 6 * r_dense]
            am_e = p19["a"][e * (r_sparse + r_dense) * 8:(e + 1) * (r_sparse + r_dense) * 8]
            bm_e = p19["b"][e * 6 * (r_sparse + r_dense):(e + 1) * 6 * (r_sparse + r_dense)]
            m_sp = _matmul(b1_e, a1_e, 6, r_sparse, 8)
            m_dn = _matmul(b2_e, a2_e, 6, r_dense, 8)
            exp = [[s_sp * m_sp[o][k] + s_dn * m_dn[o][k] for k in range(8)] for o in range(6)]
            act = _matmul(bm_e, am_e, 6, r_sparse + r_dense, 8)
            self.assertLess(_max_abs_diff(act, exp), 1e-2)


if __name__ == "__main__":
    unittest.main()
