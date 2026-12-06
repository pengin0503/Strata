#!/usr/bin/env python3
"""Unit tests for Qwen4-27B Day-0 GGUF inspector, Zero-Spill VRAM planner, and geometry invariants."""

import struct
import tempfile
import unittest
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools"))

import qwen4_27b_day0_setup as q27  # noqa: E402


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _build_synth_gguf(kv_pairs: dict, tensors: list[tuple[str, list[int], int]]) -> bytes:
    out = bytearray()
    out += b"GGUF"
    out += struct.pack("<IQQ", 3, len(tensors), len(kv_pairs))
    for k, (vtype, val) in kv_pairs.items():
        out += _pack_str(k)
        out += struct.pack("<I", vtype)
        if vtype == q27.GGUF_TYPE_STRING:
            out += _pack_str(val)
        else:
            out += struct.pack(q27.SCALAR_FMT[vtype], val)
    for name, dims, ttype in tensors:
        out += _pack_str(name)
        out += struct.pack("<I", len(dims))
        for d in dims:
            out += struct.pack("<Q", d)
        out += struct.pack("<IQ", ttype, 0)
    return bytes(out)


class TestQwen427BDay0(unittest.TestCase):
    def test_auto_detect_three_modes_and_guards(self):
        with tempfile.TemporaryDirectory() as td:
            p_qsa = Path(td) / "qwen4_27b_qsa.gguf"
            p_qsa.write_bytes(_build_synth_gguf(
                {
                    "general.architecture": (q27.GGUF_TYPE_STRING, "qwen4"),
                    "qwen4.block_count": (q27.GGUF_TYPE_UINT32, 64),
                    "qwen4.embedding_length": (q27.GGUF_TYPE_UINT32, 5120),
                    "qwen4.feed_forward_length": (q27.GGUF_TYPE_UINT32, 14336),
                    "qwen4.expert_count": (q27.GGUF_TYPE_UINT32, 0),
                    "qwen4.full_attention_interval": (q27.GGUF_TYPE_UINT32, 4),
                    "qwen4.attention.head_count": (q27.GGUF_TYPE_UINT32, 24),
                    "qwen4.attention.head_count_kv": (q27.GGUF_TYPE_UINT32, 4),
                    "qwen4.attention.key_length": (q27.GGUF_TYPE_UINT32, 256),
                    "qwen4.ssm.state_size": (q27.GGUF_TYPE_UINT32, 128),
                    "qwen4.attention.indexer.head_count": (q27.GGUF_TYPE_UINT32, 4),
                    "qwen4.hyper_connection.count": (q27.GGUF_TYPE_UINT32, 4),
                },
                [("blk.0.attn_q.weight", [12288, 5120], 8)],
            ))
            m1 = q27.inspect_gguf_header(p_qsa)
            self.assertEqual(m1["arch_mode"], "HYBRID_GDN_QSA")
            self.assertTrue(m1["has_attn_output_gate"])
            self.assertFalse(m1["has_fp8"])
            self.assertEqual(m1["warnings"], [])

            p_full = Path(td) / "qwen38_27b_proxy.gguf"
            p_full.write_bytes(_build_synth_gguf(
                {
                    "general.architecture": (q27.GGUF_TYPE_STRING, "qwen35"),
                    "qwen35.block_count": (q27.GGUF_TYPE_UINT32, 64),
                    "qwen35.embedding_length": (q27.GGUF_TYPE_UINT32, 5120),
                    "qwen35.feed_forward_length": (q27.GGUF_TYPE_UINT32, 17408),
                    "qwen35.expert_count": (q27.GGUF_TYPE_UINT32, 0),
                    "qwen35.full_attention_interval": (q27.GGUF_TYPE_UINT32, 4),
                    "qwen35.attention.head_count": (q27.GGUF_TYPE_UINT32, 24),
                    "qwen35.attention.head_count_kv": (q27.GGUF_TYPE_UINT32, 4),
                    "qwen35.attention.key_length": (q27.GGUF_TYPE_UINT32, 256),
                    "qwen35.ssm.state_size": (q27.GGUF_TYPE_UINT32, 128),
                },
                [("blk.0.attn_q.weight", [12288, 5120], 21)],
            ))
            m2 = q27.inspect_gguf_header(p_full)
            self.assertEqual(m2["arch_mode"], "HYBRID_GDN_FULL")
            self.assertTrue(any("attn_output_gate" in w for w in m2["warnings"]))

            p_dense = Path(td) / "qwen4_27b_pure_fp8.gguf"
            p_dense.write_bytes(_build_synth_gguf(
                {
                    "general.architecture": (q27.GGUF_TYPE_STRING, "qwen4dense"),
                    "qwen4dense.block_count": (q27.GGUF_TYPE_UINT32, 64),
                    "qwen4dense.embedding_length": (q27.GGUF_TYPE_UINT32, 5120),
                    "qwen4dense.full_attention_interval": (q27.GGUF_TYPE_UINT32, 1),
                    "qwen4dense.ssm.state_size": (q27.GGUF_TYPE_UINT32, 0),
                },
                [("blk.0.ffn_gate.weight", [14336, 5120], q27.GGML_TYPE_FP8_E4M3)],
            ))
            m3 = q27.inspect_gguf_header(p_dense)
            self.assertEqual(m3["arch_mode"], "PURE_DENSE_FULL")
            self.assertTrue(m3["has_fp8"])
            self.assertTrue(any("FP8_REJECTED_ON_GFX1101" in w for w in m3["warnings"]))

    def test_vram_zero_spill_matrix(self):
        for w in (9.43, 10.96, 11.35, 13.41, 15.46):
            for ctx in (32768, 65536, 131072, 262144):
                for spec in ("none", "mtp", "dflash2"):
                    res = q27.plan_qwen4_27b_vram(w, ctx, "auto", "HYBRID_GDN_QSA", spec)
                    self.assertLessEqual(res["vram_used_gib"], q27.SAFE_HIP_CAP_GIB)
                    self.assertTrue(res["zero_ssd_io_verified"])
                    self.assertNotIn("GPU_MAX_HW_QUEUES", res["recommended_env"])

        sweet = q27.plan_qwen4_27b_vram(10.96, 131072, "q4_0", "HYBRID_GDN_QSA", "none")
        self.assertEqual(sweet["mode"], "100%_VRAM_ALL_RESIDENT")
        self.assertTrue(sweet["zero_ssd_io_verified"])

    def test_geometry_header_invariants(self):
        hdr = (REPO_ROOT / "engine/include/strata/core/geometries/q4_27b_dense.hpp").read_text(encoding="utf-8")
        for token in ("n_embd = 5120", "n_layers = 64", "n_expert = 0", "n_head = 24", "n_head_kv = 4"):
            self.assertIn(token, hdr)


if __name__ == "__main__":
    unittest.main()
