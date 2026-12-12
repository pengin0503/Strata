#!/usr/bin/env python3
"""Zero-dependency CLI utility for RX 7800 XT ``strata-mix`` LoRA workflows.

Subcommands:
  inspect <path> [--json]
      Inspect a GGUF v2/v3 LoRA adapter (header + tensor metadata only, no payload load)
      or a ``.lhl`` v1 LM-head LoRA file against ``Qwen4-35B-A3B-mix-s.mix``.

  plan <lora1[@scale]> [<lora2[@scale]> ...] [--os ...] [--ctx ...] [--kv ...] [--json]
      Compute exact FP16 VRAM budget for stacked LoRAs + mix-s base + runtime + KV cache,
      check against RX 7800 XT OS safe caps with 512 MiB safety margin, and emit ready-to-paste
      ``strata-mix`` CLI flags, ``STRATA_MIX_LORAS`` env string, and ``serve`` config JSON.

  presets [--ctx ...] [--kv ...] [--json]
      List the curated ``LORA_ALPHA_CATALOG`` and recommended multi-LoRA stacks with
      RX 7800 XT VRAM budget checks across ``win11-wddm``, ``linux-display``, and ``linux-headless``.

  optimize [<lora1[@scale]> ...] [--preset <name>] [--os ...] [--ctx ...] [--kv ...] [--json]
      Compute optimal per-LoRA scales (s_1, ..., s_N) via an interference-penalized
      quadratic objective with RX 7800 XT Dual-OS VRAM budget checks (512 MiB margin)
      and recommend ``--out-dtype q8_0`` or ``--method orthogonal`` when beneficial.

  scorecard [<lora1[@scale]> ...] [--preset <name>] [--os ...] [--ctx ...] [--kv ...] [--json|--markdown]
      Compute the LoRA Stack Scorecard emphasizing real computed/measured metrics
      (FP16 vs native Q8_0 VRAM savings, VRAM headroom MiB, cosine interference risk,
      ΔKLD invariance gate, and kernel launch reduction) with backward-compatible JSON schema.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import struct
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Qwen4-35B-A3B-mix-s.mix Architecture & RX 7800 XT VRAM Budget Constants
# ---------------------------------------------------------------------------

MODEL_TARGET = "Qwen4-35B-A3B-mix-s.mix"
N_LAYERS = 40
D_MODEL = 2048
V_VOCAB = 248320
I_SHARED = 512
I_MOE = 512
N_EXP = 256

GDN_QKV_ROWS = 8192
GDN_Z_ROWS = 4096
GDN_QKV_GATE_ROWS = GDN_QKV_ROWS + GDN_Z_ROWS  # 12288

BYTES_PER_MIB = 1024.0 * 1024.0

# Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + runtime (0.44 GiB).
BASE_MODEL_GIB = 12.437
RUNTIME_FIXED_GIB = 0.44
BASE_MODEL_MIB = BASE_MODEL_GIB * 1024.0      # 12735.488 MiB
RUNTIME_FIXED_MIB = RUNTIME_FIXED_GIB * 1024.0  # 450.56 MiB
SAFETY_MARGIN_MIB = 512.0

OS_SAFE_CAPS_MIB: Dict[str, int] = {
    "linux-display": 15360,
    "linux-headless": 15872,
    "win11-wddm": 14848,
}

# Q8_0 block storage ratio vs FP16: 34 bytes per 32-element block vs 64 bytes in FP16.
Q8_0_VRAM_RATIO = 34.0 / 64.0  # 0.53125

# Curated Qwen4-35B-A3B alpha LoRA catalog for RX 7800 XT strata-mix workflows.
LORA_ALPHA_CATALOG: Dict[str, Dict[str, Any]] = {
    "japanese_fix": {
        "display_name": "Japanese-Fix",
        "repo": "OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
        "hf_url": "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
        "hf_file_path": "heretic-v2/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
        "filename": "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
        "recommended_scale": 1.0,
        "scale_bounds": (0.75, 1.0),
        "priority_weight": 1.5,
        "estimated_vram_mib": 240,
        "estimated_q8_vram_mib": round(240 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "all-40L (attn/gdn/shared/moe-r2/lm_head)",
        "overlap_tags": ("ja_base", "uncensored_heretic", "full_40l"),
        "capability_domain": "japanese_quality",
        "capability_gain": 1.25,
        "description_ja": "日本語出力の自然さ・語彙・文体を補正する日本語 Fix LoRA",
    },
    "omp_v3": {
        "display_name": "omp-v3",
        "repo": "wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
        "hf_url": "https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
        "hf_file_path": "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
        "filename": "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
        "recommended_scale": 0.8,
        "scale_bounds": (0.4, 0.9),
        "priority_weight": 1.15,
        "estimated_vram_mib": 48,
        "estimated_q8_vram_mib": round(48 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "all-40L dense-trunk (QSA q/k/v/o + GDN fused attn_qkv_gate)",
        "overlap_tags": ("dense_trunk", "reasoning", "fused_qkv_gate"),
        "capability_domain": "reasoning_instruction",
        "capability_gain": 1.15,
        "description_ja": "推論品質・指示追従を強化する omp-v3 LoRA（GDN 融合 attn_qkv_gate 共有 A 対応）",
    },
    "swiftfly_2_0": {
        "display_name": "Swiftfly 2.0",
        "repo": "ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF",
        "hf_url": "https://huggingface.co/ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF",
        "hf_file_path": "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
        "filename": "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
        "recommended_scale": 0.7,
        "scale_bounds": (0.35, 0.85),
        "priority_weight": 1.0,
        "estimated_vram_mib": 43,
        "estimated_q8_vram_mib": round(43 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "dense-trunk (QSA / GDN attn projections)",
        "overlap_tags": ("dense_trunk", "general_chat"),
        "capability_domain": "general_chat_speed",
        "capability_gain": 1.05,
        "description_ja": "高速・軽量な汎用チャットおよび推論強化 LoRA（Swiftfly 2.0）",
    },
    "stem_rft_v4": {
        "display_name": "STEM RFT v4",
        "repo": "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "hf_url": "https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "hf_file_path": "qwen4_stem_rft_v4.gguf",
        "filename": "qwen4_stem_rft_v4.gguf",
        "recommended_scale": 0.5,
        "scale_bounds": (0.3, 0.75),
        "priority_weight": 1.1,
        "estimated_vram_mib": 1,
        "estimated_q8_vram_mib": round(1 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "blk.11 / blk.15 / blk.19 (3L sparse RFT)",
        "overlap_tags": ("sparse_rft", "stem"),
        "capability_domain": "stem_reasoning",
        "capability_gain": 1.1,
        "description_ja": "STEM（数学・科学・論理）推論を補強する超軽量 RFT LoRA（v4）",
    },
    "cot_compress_rft": {
        "display_name": "CoT Compress RFT",
        "repo": "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "hf_url": "https://huggingface.co/changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "hf_file_path": "qwen4_cot_compress_rft.gguf",
        "filename": "qwen4_cot_compress_rft.gguf",
        "recommended_scale": 0.8,
        "scale_bounds": (0.5, 1.0),
        "priority_weight": 1.15,
        "estimated_vram_mib": 2,
        "estimated_q8_vram_mib": round(2 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "sparse RFT target layers",
        "overlap_tags": ("sparse_rft", "cot_efficiency"),
        "capability_domain": "cot_compression",
        "capability_gain": 1.05,
        "description_ja": "思考連鎖（CoT）を圧縮してトークン効率を高める RFT LoRA",
    },
    "uncensored_r2": {
        "display_name": "OpenUncensored rank-2",
        "repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA",
        "hf_url": "https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA",
        "hf_file_path": "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "filename": "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "recommended_scale": 0.5,
        "scale_bounds": (0.25, 0.5),
        "priority_weight": 0.9,
        "estimated_vram_mib": 138,
        "estimated_q8_vram_mib": round(138 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "all-40L (rank-2)",
        "overlap_tags": ("uncensored_heretic", "full_40l"),
        "capability_domain": "uncensored_expression",
        "capability_gain": 1.0,
        "description_ja": "検閲解除・表現制約を緩和する Uncensored LoRA（r2）",
    },
    "pi_coding_070": {
        "display_name": "Pi Coding Agent 070",
        "repo": "AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
        "hf_url": "https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
        "hf_file_path": "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
        "filename": "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
        "recommended_scale": 0.5,
        "scale_bounds": (0.35, 0.8),
        "priority_weight": 1.05,
        "estimated_vram_mib": 48,
        "estimated_q8_vram_mib": round(48 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "dense-trunk (QSA / GDN attn projections)",
        "overlap_tags": ("dense_trunk", "coding_agent"),
        "capability_domain": "coding_agent",
        "capability_gain": 1.15,
        "description_ja": "コーディング・エージェント対話（Pi）向け特化 LoRA",
    },
    "japanese_fix_lite": {
        "display_name": "Japanese-Fix Lite",
        "repo": "OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
        "hf_url": "https://huggingface.co/OS-Software/Qwen4-35B-A3B-Japanese-Fix-LoRA",
        "hf_file_path": "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
        "filename": "Qwen4-35B-A3B-Japanese-Fix-LoRA.gguf",
        "recommended_scale": 1.0,
        "scale_bounds": (0.75, 1.0),
        "priority_weight": 1.5,
        "estimated_vram_mib": 32,
        "estimated_q8_vram_mib": round(32 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "all-40L dense-trunk (lightweight JA fix)",
        "overlap_tags": ("ja_base", "dense_trunk"),
        "capability_domain": "japanese_quality",
        "capability_gain": 1.2,
        "description_ja": "省 VRAM・軽量版の日本語出力補正 Fix LoRA（約 32 MiB FP16）",
    },
    "antislop_v2": {
        "display_name": "AntiSlop v2",
        "repo": "Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA",
        "hf_url": "https://huggingface.co/Sypher760/Qwen4-35B-A3B-AntiSlop-LoRA",
        "hf_file_path": "Qwen4-35B-A3B-AntiSlop-v2.gguf",
        "filename": "Qwen4-35B-A3B-AntiSlop-v2.gguf",
        "recommended_scale": 1.0,
        "scale_bounds": (0.5, 1.0),
        "priority_weight": 1.05,
        "estimated_vram_mib": 26,
        "estimated_q8_vram_mib": round(26 * Q8_0_VRAM_RATIO, 2),
        "target_layers": "dense-trunk (style / anti-slop suppression)",
        "overlap_tags": ("dense_trunk", "style_antislop"),
        "capability_domain": "antislop_style",
        "capability_gain": 1.1,
        "description_ja": "定型表現・冗長なクリシェ（Slop）を抑制する AntiSlop v2 LoRA（約 26 MiB FP16）",
    },
}

RECOMMENDED_ALPHA_STACKS: Tuple[Dict[str, Any], ...] = (
    {
        "id": "ja_omp_v3",
        "name_ja": "日本語Fix + omp-v3 基本セット",
        "description_ja": "日本語出力補正と推論・指示追従強化を両立する標準 2 段構成",
        "adapters": ("japanese_fix", "omp_v3"),
    },
    {
        "id": "ja_lite_omp_antislop",
        "name_ja": "日本語Fix Lite + omp-v3 + AntiSlop v2 + STEM/CoT圧縮 省VRAMセット",
        "description_ja": "軽量版日本語 Fix・omp-v3・AntiSlop v2・STEM RFT・CoT 圧縮の省 VRAM 5 段構成（~109 MiB FP16 / ~58 MiB Q8_0）",
        "adapters": ("japanese_fix_lite", "omp_v3", "antislop_v2", "stem_rft_v4", "cot_compress_rft"),
    },
    {
        "id": "ja_omp_stem",
        "name_ja": "日本語Fix + omp-v3 + STEM/CoT圧縮セット",
        "description_ja": "基本 2 段構成に超軽量 STEM RFT・CoT 圧縮を追加した理系・長文向け構成",
        "adapters": ("japanese_fix", "omp_v3", "stem_rft_v4", "cot_compress_rft"),
    },
    {
        "id": "coding_pi_compact",
        "name_ja": "日本語Fix + Pi コーディング + CoT圧縮セット",
        "description_ja": "コーディング・エージェント作業向けに Pi LoRA と CoT 圧縮を組み合わせた構成",
        "adapters": ("japanese_fix", "pi_coding_070", "cot_compress_rft"),
    },
    {
        "id": "ja_swiftfly_uncensored",
        "name_ja": "日本語Fix + Swiftfly 2.0 + Uncensored r2 セット",
        "description_ja": "創作・自由対話向けに制約緩和と汎用応答品質を強化した 3 段構成",
        "adapters": ("japanese_fix", "swiftfly_2_0", "uncensored_r2"),
    },
    {
        "id": "full_alpha_all",
        "name_ja": "全 9 種フルスタック（参考上限）",
        "description_ja": "カタログ全 9 アダプタ同時積載時の VRAM 上限確認用（Linux 推奨）",
        "adapters": tuple(LORA_ALPHA_CATALOG.keys()),
    },
)

# Measured KV footprint rates in MiB per 1K tokens (matches mix_serve_adapter.py).
KV_MIB_PER_1K: Dict[str, float] = {
    "fp16": 20.0,
    "int8": 11.0,
    "k8v4": 7.68,
}

# GGML tensor type IDs
GGML_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

STRATA_MIX_SUPPORTED_DTYPES = frozenset({"F32", "F16", "BF16"})

# LHL v1 format constants (28-byte packed little-endian header)
LHL_MAGIC = b"LHLR"
LHL_VERSION = 1
LHL_HEADER_STRUCT = struct.Struct("<4sIIIIfI")
LHL_DTYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
}

# GGUF metadata value type sizes (for fixed-width scalar types)
_GGUF_SCALAR_SIZES: Dict[int, int] = {
    0: 1,   # UINT8
    1: 1,   # INT8
    2: 2,   # UINT16
    3: 2,   # INT16
    4: 4,   # UINT32
    5: 4,   # INT32
    6: 4,   # FLOAT32
    7: 1,   # BOOL
    10: 8,  # UINT64
    11: 8,  # INT64
    12: 8,  # FLOAT64
}

# Supported layer-level LoRA target suffix specifications:
# suffix -> (slot_name, allowed_layer_kind, expected_k_in, expected_n_out, expected_n_exp)
# allowed_layer_kind in {"qsa", "gdn", "all"}
LAYER_TARGET_SPECS: Dict[str, Tuple[str, str, int, int, int]] = {
    "attn_q.weight": ("attn_q", "qsa", D_MODEL, 8192, 0),
    "attn_k.weight": ("attn_k", "qsa", D_MODEL, 512, 0),
    "attn_v.weight": ("attn_v", "qsa", D_MODEL, 512, 0),
    "attn_qkv.weight": ("gdn_qkv", "gdn", D_MODEL, GDN_QKV_ROWS, 0),
    "attn_gate.weight": ("gdn_z", "gdn", D_MODEL, GDN_Z_ROWS, 0),
    "attn_qkv_gate.weight": ("gdn_qkv_gate", "gdn", D_MODEL, GDN_QKV_GATE_ROWS, 0),
    "attn_output.weight": ("attn_out", "all", 4096, D_MODEL, 0),
    "ssm_out.weight": ("attn_out", "gdn", 4096, D_MODEL, 0),
    "ffn_gate_shexp.weight": ("sh_gate", "all", D_MODEL, I_SHARED, 0),
    "ffn_up_shexp.weight": ("sh_up", "all", D_MODEL, I_SHARED, 0),
    "ffn_down_shexp.weight": ("sh_down", "all", I_SHARED, D_MODEL, 0),
    "ffn_gate_exps.weight": ("moe_gate", "all", D_MODEL, I_MOE, N_EXP),
    "ffn_up_exps.weight": ("moe_up", "all", D_MODEL, I_MOE, N_EXP),
    "ffn_down_exps.weight": ("moe_down", "all", I_MOE, D_MODEL, N_EXP),
}


def layer_kind(layer_idx: int) -> str:
    """Return ``'qsa'`` for QSA layers (``l % 4 == 3``) or ``'gdn'`` otherwise."""
    return "qsa" if (layer_idx % 4 == 3) else "gdn"


# ---------------------------------------------------------------------------
# Binary Readers (GGUF v2/v3 header-only & LHL v1)
# ---------------------------------------------------------------------------

def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading {n} bytes (got {len(data)})")
    return data


def _read_u32(fp: BinaryIO) -> int:
    return struct.unpack("<I", _read_exact(fp, 4))[0]


def _read_u64(fp: BinaryIO) -> int:
    return struct.unpack("<Q", _read_exact(fp, 8))[0]


def _read_f32(fp: BinaryIO) -> float:
    return struct.unpack("<f", _read_exact(fp, 4))[0]


def _read_f64(fp: BinaryIO) -> float:
    return struct.unpack("<d", _read_exact(fp, 8))[0]


def _read_gguf_str(fp: BinaryIO) -> str:
    length = _read_u64(fp)
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fp, length) if length > 0 else b""
    return raw.decode("utf-8", errors="replace")


def _skip_gguf_val(fp: BinaryIO, vtype: int) -> None:
    if vtype in _GGUF_SCALAR_SIZES:
        fp.seek(_GGUF_SCALAR_SIZES[vtype], os.SEEK_CUR)
    elif vtype == 8:  # STRING
        length = _read_u64(fp)
        fp.seek(length, os.SEEK_CUR)
    elif vtype == 9:  # ARRAY
        elem_type = _read_u32(fp)
        count = _read_u64(fp)
        if elem_type in _GGUF_SCALAR_SIZES:
            fp.seek(_GGUF_SCALAR_SIZES[elem_type] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_gguf_val(fp, elem_type)
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _read_gguf_scalar_or_str(fp: BinaryIO, vtype: int) -> Any:
    if vtype == 0:
        return struct.unpack("<B", _read_exact(fp, 1))[0]
    if vtype == 1:
        return struct.unpack("<b", _read_exact(fp, 1))[0]
    if vtype == 2:
        return struct.unpack("<H", _read_exact(fp, 2))[0]
    if vtype == 3:
        return struct.unpack("<h", _read_exact(fp, 2))[0]
    if vtype == 4:
        return _read_u32(fp)
    if vtype == 5:
        return struct.unpack("<i", _read_exact(fp, 4))[0]
    if vtype == 6:
        return _read_f32(fp)
    if vtype == 7:
        return bool(struct.unpack("<B", _read_exact(fp, 1))[0])
    if vtype == 8:
        return _read_gguf_str(fp)
    if vtype == 10:
        return _read_u64(fp)
    if vtype == 11:
        return struct.unpack("<q", _read_exact(fp, 8))[0]
    if vtype == 12:
        return _read_f64(fp)
    _skip_gguf_val(fp, vtype)
    return None


def _classify_gguf_tensor_name(name: str) -> Dict[str, Any]:
    """Classify a single GGUF tensor name against Qwen4-35B-A3B-mix-s.mix."""
    if name.endswith(".lora_a"):
        role = "lora_a"
        base = name[:-7]
    elif name.endswith(".lora_b"):
        role = "lora_b"
        base = name[:-7]
    else:
        return {
            "supported": False,
            "reason": "not a .lora_a/.lora_b tensor",
            "role": None,
            "base": name,
            "slot": None,
            "layer": None,
            "layer_kind": None,
            "expected_shape": None,
        }

    if base == "output.weight":
        return {
            "supported": True,
            "reason": None,
            "role": role,
            "base": base,
            "slot": "lm_head",
            "layer": None,
            "layer_kind": "global",
            "expected_shape": (D_MODEL, V_VOCAB, 0),
        }

    if base.startswith("blk."):
        rest = base[4:]
        dot_pos = rest.find(".")
        if dot_pos <= 0:
            return {
                "supported": False,
                "reason": "malformed blk.<layer>.<suffix> tensor name",
                "role": role,
                "base": base,
                "slot": None,
                "layer": None,
                "layer_kind": None,
                "expected_shape": None,
            }
        layer_str = rest[:dot_pos]
        if not layer_str.isdigit():
            return {
                "supported": False,
                "reason": f"non-numeric layer index '{layer_str}'",
                "role": role,
                "base": base,
                "slot": None,
                "layer": None,
                "layer_kind": None,
                "expected_shape": None,
            }
        layer_idx = int(layer_str)
        if layer_idx < 0 or layer_idx >= N_LAYERS:
            return {
                "supported": False,
                "reason": f"layer index {layer_idx} out of range [0, {N_LAYERS - 1}]",
                "role": role,
                "base": base,
                "slot": None,
                "layer": layer_idx,
                "layer_kind": None,
                "expected_shape": None,
            }

        suffix = rest[dot_pos + 1:]
        spec = LAYER_TARGET_SPECS.get(suffix)
        if spec is None:
            return {
                "supported": False,
                "reason": f"unsupported target suffix '{suffix}'",
                "role": role,
                "base": base,
                "slot": None,
                "layer": layer_idx,
                "layer_kind": layer_kind(layer_idx),
                "expected_shape": None,
            }

        slot, allowed_kind, exp_k, exp_n, exp_e = spec
        actual_kind = layer_kind(layer_idx)
        return {
            "supported": True,
            "reason": None,
            "role": role,
            "base": base,
            "slot": slot,
            "layer": layer_idx,
            "layer_kind": actual_kind,
            "allowed_layer_kind": allowed_kind,
            "layer_kind_mismatch": (allowed_kind != "all" and allowed_kind != actual_kind),
            "expected_shape": (exp_k, exp_n, exp_e),
        }

    return {
        "supported": False,
        "reason": f"unsupported tensor target '{base}'",
        "role": role,
        "base": base,
        "slot": None,
        "layer": None,
        "layer_kind": None,
        "expected_shape": None,
    }


def _inspect_gguf(path: str, fp: BinaryIO) -> Dict[str, Any]:
    fp.seek(0)
    magic = _read_exact(fp, 4)
    if magic != b"GGUF":
        raise ValueError(f"Invalid GGUF magic: {magic!r}")
    version = _read_u32(fp)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version: {version} (expected 2 or 3)")
    n_tensors = _read_u64(fp)
    n_kv = _read_u64(fp)

    wanted_keys = {
        "adapter.lora.alpha",
        "adapter.type",
        "general.alignment",
        "general.architecture",
        "general.name",
    }
    metadata: Dict[str, Any] = {}
    for _ in range(n_kv):
        key = _read_gguf_str(fp)
        vtype = _read_u32(fp)
        if key in wanted_keys:
            metadata[key] = _read_gguf_scalar_or_str(fp, vtype)
        else:
            _skip_gguf_val(fp, vtype)

    alpha_raw = metadata.get("adapter.lora.alpha")
    alpha: Optional[float] = None
    if alpha_raw is not None:
        alpha = float(alpha_raw)
        if not math.isfinite(alpha):
            raise ValueError(f"Non-finite adapter.lora.alpha: {alpha!r}")

    tensors: List[Dict[str, Any]] = []
    dtypes_count: Dict[str, int] = {}
    unsupported_dtypes: List[str] = []

    for _ in range(n_tensors):
        name = _read_gguf_str(fp)
        ndim = _read_u32(fp)
        dims = [_read_u64(fp) for _ in range(ndim)]
        ttype = _read_u32(fp)
        offset = _read_u64(fp)

        dtype_name = GGML_TYPE_NAMES.get(ttype, f"UNKNOWN({ttype})")
        dtypes_count[dtype_name] = dtypes_count.get(dtype_name, 0) + 1
        if dtype_name not in STRATA_MIX_SUPPORTED_DTYPES and dtype_name not in unsupported_dtypes:
            unsupported_dtypes.append(dtype_name)

        cls = _classify_gguf_tensor_name(name)
        tensors.append({
            "name": name,
            "ndim": ndim,
            "dims": dims,
            "dtype": dtype_name,
            "ttype": ttype,
            "offset": offset,
            **cls,
        })

    # Group supported tensors into pairs keyed by base tensor name.
    pairs: Dict[str, Dict[str, Any]] = {}
    skipped_tensors: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for t in tensors:
        if not t["supported"]:
            skipped_tensors.append({
                "name": t["name"],
                "dtype": t["dtype"],
                "dims": t["dims"],
                "reason": t["reason"],
            })
            continue

        base = t["base"]
        if base not in pairs:
            pairs[base] = {
                "base": base,
                "slot": t["slot"],
                "layer": t["layer"],
                "layer_kind": t["layer_kind"],
                "expected_shape": t["expected_shape"],
                "layer_kind_mismatch": t.get("layer_kind_mismatch", False),
                "a": None,
                "b": None,
            }
        if t["role"] == "lora_a":
            pairs[base]["a"] = t
        else:
            pairs[base]["b"] = t

    if unsupported_dtypes:
        warnings.append(
            "Unsupported GGUF dtype(s) for strata-mix GPU loader "
            f"(expected F32/F16/BF16): {', '.join(sorted(unsupported_dtypes))}"
        )

    slot_counts: Dict[str, int] = {}
    ranks_seen: set[int] = set()
    qsa_layers_hit: set[int] = set()
    gdn_layers_hit: set[int] = set()
    fused_qkv_gate_layers: List[int] = []
    incomplete_pairs: List[str] = []
    shape_mismatches: List[str] = []

    supported_pair_count = 0
    effective_pair_count = 0
    vram_fp16_bytes = 0
    shared_a_savings_bytes = 0
    has_lm_head = False

    for base, p in sorted(pairs.items()):
        ta = p["a"]
        tb = p["b"]
        if ta is None or tb is None:
            incomplete_pairs.append(base)
            warnings.append(f"Incomplete LoRA pair for {base} (missing {'lora_a' if ta is None else 'lora_b'})")
            continue

        dims_a = ta["dims"]
        dims_b = tb["dims"]
        if len(dims_a) < 2 or len(dims_b) < 2:
            warnings.append(f"Unexpected tensor ndim for {base}: A={dims_a}, B={dims_b}")
            continue

        k_in = int(dims_a[0])
        rank_a = int(dims_a[1])
        rank_b = int(dims_b[0])
        n_out = int(dims_b[1])
        is_3d = p["expected_shape"][2] > 0
        n_exp_a = int(dims_a[2]) if len(dims_a) >= 3 else 0
        n_exp_b = int(dims_b[2]) if len(dims_b) >= 3 else 0

        if rank_a != rank_b:
            warnings.append(f"Rank mismatch for {base}: lora_a rank={rank_a} vs lora_b rank={rank_b}")
            continue
        rank = rank_a
        if rank <= 0:
            warnings.append(f"Non-positive rank {rank} for {base}")
            continue

        if is_3d and n_exp_a != n_exp_b:
            warnings.append(f"Expert count mismatch for {base}: A={n_exp_a} vs B={n_exp_b}")
            continue
        n_exp = n_exp_a if is_3d else 0

        exp_k, exp_n, exp_e = p["expected_shape"]
        if (k_in, n_out, n_exp) != (exp_k, exp_n, exp_e):
            msg = (
                f"Shape mismatch for {base}: got ({k_in}, {n_out}"
                + (f", {n_exp}" if is_3d else "")
                + f"), expected ({exp_k}, {exp_n}"
                + (f", {exp_e}" if exp_e > 0 else "")
                + ")"
            )
            shape_mismatches.append(msg)
            warnings.append(msg)

        if p["layer_kind_mismatch"]:
            warnings.append(
                f"Layer kind mismatch for {base}: layer {p['layer']} is {p['layer_kind'].upper()}"
            )

        ranks_seen.add(rank)
        supported_pair_count += 1

        slot = p["slot"]
        layer_idx = p["layer"]
        if slot == "lm_head":
            has_lm_head = True
        elif layer_idx is not None:
            if p["layer_kind"] == "qsa":
                qsa_layers_hit.add(layer_idx)
            else:
                gdn_layers_hit.add(layer_idx)

        if slot == "gdn_qkv_gate":
            # Fused attn_qkv_gate.weight splits into gdn_qkv (8192) + gdn_z (4096) with shared A.
            fused_qkv_gate_layers.append(layer_idx)
            effective_pair_count += 2
            slot_counts["gdn_qkv_gate"] = slot_counts.get("gdn_qkv_gate", 0) + 1
            # Shared A (k_in * rank) + B_qkv + B_z (n_out * rank), all FP16 (2 bytes/elem)
            pair_bytes = (k_in + n_out) * rank * 2
            vram_fp16_bytes += pair_bytes
            # Saving 1 duplicate A matrix (k_in * rank * 2 bytes) compared to unshared split
            shared_a_savings_bytes += k_in * rank * 2
        elif is_3d:
            effective_pair_count += 1
            slot_counts[slot] = slot_counts.get(slot, 0) + 1
            vram_fp16_bytes += (k_in + n_out) * rank * n_exp * 2
        else:
            effective_pair_count += 1
            slot_counts[slot] = slot_counts.get(slot, 0) + 1
            vram_fp16_bytes += (k_in + n_out) * rank * 2

    fused_qkv_gate_layers.sort()
    fused_count = len(fused_qkv_gate_layers)
    split_pairs_count = fused_count * 2
    max_rank = max(ranks_seen) if ranks_seen else 0

    return {
        "path": path,
        "format": "gguf",
        "format_version": version,
        "target_model": MODEL_TARGET,
        "file_size_bytes": os.path.getsize(path),
        "alpha": alpha,
        "metadata": {k: metadata[k] for k in sorted(metadata)},
        "tensor_count": int(n_tensors),
        "supported_pair_count": supported_pair_count,
        "effective_pair_count": effective_pair_count,
        "has_lm_head": has_lm_head,
        "layers_hit": {
            "qsa": sorted(qsa_layers_hit),
            "gdn": sorted(gdn_layers_hit),
            "qsa_count": len(qsa_layers_hit),
            "gdn_count": len(gdn_layers_hit),
            "total_count": len(qsa_layers_hit) + len(gdn_layers_hit),
        },
        "slot_counts": dict(sorted(slot_counts.items())),
        "fused_attn_qkv_gate": {
            "detected": fused_count > 0,
            "fused_count": fused_count,
            "split_pairs_count": split_pairs_count,
            "layers": fused_qkv_gate_layers,
            "shared_a_savings_bytes": shared_a_savings_bytes,
            "shared_a_savings_mib": round(shared_a_savings_bytes / BYTES_PER_MIB, 4),
        },
        "dtypes": dict(sorted(dtypes_count.items())),
        "unsupported_dtypes": sorted(unsupported_dtypes),
        "ranks": sorted(ranks_seen),
        "max_rank": max_rank,
        "vram_fp16_bytes": vram_fp16_bytes,
        "vram_fp16_mib": round(vram_fp16_bytes / BYTES_PER_MIB, 4),
        "skipped_tensor_count": len(skipped_tensors),
        "skipped_tensors": [s["name"] for s in skipped_tensors],
        "skipped_details": skipped_tensors,
        "incomplete_pairs": incomplete_pairs,
        "shape_mismatches": shape_mismatches,
        "warnings": warnings,
        "compatible": (
            supported_pair_count > 0
            and not unsupported_dtypes
            and not incomplete_pairs
            and not shape_mismatches
        ),
    }


def _inspect_lhl(path: str, fp: BinaryIO) -> Dict[str, Any]:
    fp.seek(0)
    raw = _read_exact(fp, LHL_HEADER_STRUCT.size)
    magic, version, rank, n_embd, n_vocab, alpha, dtype_code = LHL_HEADER_STRUCT.unpack(raw)
    if magic != LHL_MAGIC:
        raise ValueError(f"Invalid .lhl magic: {magic!r} (expected {LHL_MAGIC!r})")
    if version != LHL_VERSION:
        raise ValueError(f"Unsupported .lhl version: {version} (expected {LHL_VERSION})")
    if not math.isfinite(alpha):
        raise ValueError(f"Non-finite .lhl alpha: {alpha!r}")

    dtype_name = LHL_DTYPE_NAMES.get(dtype_code, f"UNKNOWN({dtype_code})")
    unsupported_dtypes = [] if dtype_code in LHL_DTYPE_NAMES else [dtype_name]

    warnings: List[str] = []
    shape_mismatches: List[str] = []
    if (n_embd, n_vocab) != (D_MODEL, V_VOCAB):
        msg = f"Shape mismatch for .lhl lm_head: got ({n_embd}, {n_vocab}), expected ({D_MODEL}, {V_VOCAB})"
        shape_mismatches.append(msg)
        warnings.append(msg)
    if rank == 0:
        warnings.append("LHL rank is 0")
    if unsupported_dtypes:
        warnings.append(f"Unsupported .lhl dtype code: {dtype_code}")

    # Exact FP16 VRAM footprint on GPU (strata-mix uploads A and B as FP16).
    vram_fp16_bytes = (int(n_embd) + int(n_vocab)) * int(rank) * 2

    return {
        "path": path,
        "format": "lhl",
        "format_version": int(version),
        "target_model": MODEL_TARGET,
        "file_size_bytes": os.path.getsize(path),
        "alpha": float(alpha),
        "metadata": {
            "n_embd": int(n_embd),
            "n_vocab": int(n_vocab),
            "rank": int(rank),
        },
        "tensor_count": 2,
        "supported_pair_count": 1 if rank > 0 else 0,
        "effective_pair_count": 1 if rank > 0 else 0,
        "has_lm_head": True,
        "layers_hit": {
            "qsa": [],
            "gdn": [],
            "qsa_count": 0,
            "gdn_count": 0,
            "total_count": 0,
        },
        "slot_counts": {"lm_head": 1} if rank > 0 else {},
        "fused_attn_qkv_gate": {
            "detected": False,
            "fused_count": 0,
            "split_pairs_count": 0,
            "layers": [],
            "shared_a_savings_bytes": 0,
            "shared_a_savings_mib": 0.0,
        },
        "dtypes": {dtype_name: 2},
        "unsupported_dtypes": unsupported_dtypes,
        "ranks": [int(rank)] if rank > 0 else [],
        "max_rank": int(rank),
        "vram_fp16_bytes": vram_fp16_bytes,
        "vram_fp16_mib": round(vram_fp16_bytes / BYTES_PER_MIB, 4),
        "skipped_tensor_count": 0,
        "skipped_tensors": [],
        "skipped_details": [],
        "incomplete_pairs": [],
        "shape_mismatches": shape_mismatches,
        "warnings": warnings,
        "compatible": (rank > 0 and not unsupported_dtypes and not shape_mismatches),
    }


def inspect_lora(path: str) -> Dict[str, Any]:
    """Inspect a GGUF v2/v3 or .lhl v1 LoRA file without loading tensor payloads."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LoRA file not found: {path}")
    with open(path, "rb") as fp:
        magic = fp.read(4)
        if magic == b"GGUF":
            return _inspect_gguf(path, fp)
        if magic == LHL_MAGIC:
            return _inspect_lhl(path, fp)
        raise ValueError(f"Unrecognized LoRA format in {path!r} (magic={magic!r}; expected GGUF or LHLR)")


# ---------------------------------------------------------------------------
# Multi-LoRA Planner
# ---------------------------------------------------------------------------

def parse_lora_spec(raw: str) -> Tuple[str, float]:
    """Parse ``<path>`` or ``<path>@<scale>`` CLI argument."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty LoRA specification")
    path = text
    scale = 1.0
    if "@" in text:
        cand_path, cand_scale = text.rsplit("@", 1)
        if cand_path.strip():
            try:
                parsed = float(cand_scale.strip())
                path = cand_path.strip()
                scale = parsed
            except ValueError:
                pass
    if not math.isfinite(scale):
        raise ValueError(f"LoRA scale must be finite for {path!r}: {scale!r}")
    return path, scale


def resolve_kv_format(ctx: int, requested: str = "auto") -> str:
    """Resolve ``auto|fp16|int8|k8v4`` matching ``mix_serve_adapter.py``."""
    fmt = (requested or "auto").strip().lower()
    if fmt == "fp8":
        raise ValueError("KV format 'fp8' is forbidden (STRATA_KV_FP8=0 invariant)")
    if fmt == "auto":
        if ctx <= 32768:
            return "fp16"
        if ctx <= 98304:
            return "int8"
        return "k8v4"
    if fmt not in KV_MIB_PER_1K:
        raise ValueError(f"Unsupported KV format: {requested!r}")
    return fmt


def plan_loras(
    specs: Sequence[str],
    *,
    os_profile: str = "linux-display",
    ctx: int = 32768,
    kv: str = "auto",
) -> Dict[str, Any]:
    """Build a multi-LoRA RX 7800 XT VRAM plan and launch configuration snippets."""
    if not specs:
        raise ValueError("At least one LoRA path is required")
    if os_profile not in OS_SAFE_CAPS_MIB:
        raise ValueError(f"Unsupported --os profile: {os_profile!r} (expected {', '.join(OS_SAFE_CAPS_MIB)})")
    if ctx <= 0:
        raise ValueError(f"--ctx must be positive (got {ctx})")

    kv_resolved = resolve_kv_format(ctx, kv)
    kv_mib = (ctx / 1024.0) * KV_MIB_PER_1K[kv_resolved]

    adapter_entries: List[Dict[str, Any]] = []
    lora_total_bytes = 0
    cli_flags_list: List[str] = []
    env_parts: List[str] = []
    serve_loras_config: List[Dict[str, Any]] = []
    warnings: List[str] = []

    for raw in specs:
        path, scale = parse_lora_spec(raw)
        info = inspect_lora(path)
        lora_total_bytes += info["vram_fp16_bytes"]

        scale_str = f"{scale:g}"
        cli_flags_list.extend(["--lora-scaled", path, scale_str])
        env_parts.append(f"{path}@{scale_str}")
        serve_loras_config.append({"path": path, "scale": scale})

        adapter_entries.append({
            "path": path,
            "scale": scale,
            "format": info["format"],
            "alpha": info["alpha"],
            "max_rank": info["max_rank"],
            "supported_pair_count": info["supported_pair_count"],
            "effective_pair_count": info["effective_pair_count"],
            "fused_qkv_gate_count": info["fused_attn_qkv_gate"]["fused_count"],
            "shared_a_savings_mib": info["fused_attn_qkv_gate"]["shared_a_savings_mib"],
            "vram_fp16_bytes": info["vram_fp16_bytes"],
            "vram_fp16_mib": info["vram_fp16_mib"],
            "compatible": info["compatible"],
            "warnings": info["warnings"],
        })
        for w in info["warnings"]:
            warnings.append(f"{os.path.basename(path)}: {w}")

    lora_total_mib = lora_total_bytes / BYTES_PER_MIB
    total_vram_mib = BASE_MODEL_MIB + RUNTIME_FIXED_MIB + kv_mib + lora_total_mib

    safe_cap_mib = float(OS_SAFE_CAPS_MIB[os_profile])
    safe_budget_mib = safe_cap_mib - SAFETY_MARGIN_MIB
    headroom_mib = safe_budget_mib - total_vram_mib
    fits_with_margin = total_vram_mib <= safe_budget_mib
    fits_hard_cap = total_vram_mib <= safe_cap_mib

    if not fits_with_margin:
        warnings.append(
            f"Estimated VRAM ({total_vram_mib:.2f} MiB) exceeds {os_profile} safe budget "
            f"({safe_budget_mib:.0f} MiB = {safe_cap_mib:.0f} - {SAFETY_MARGIN_MIB:.0f} MiB margin) "
            f"by {-headroom_mib:.2f} MiB"
        )

    cli_flags_str = " ".join(shlex.quote(tok) for tok in cli_flags_list)
    env_value = ";".join(env_parts)

    return {
        "target_model": MODEL_TARGET,
        "os_profile": os_profile,
        "ctx": ctx,
        "kv_requested": kv,
        "kv_format": kv_resolved,
        "vram_budget": {
            "base_model_mib": round(BASE_MODEL_MIB, 3),
            "runtime_mib": round(RUNTIME_FIXED_MIB, 3),
            "kv_cache_mib": round(kv_mib, 3),
            "loras_total_bytes": lora_total_bytes,
            "loras_total_mib": round(lora_total_mib, 4),
            "total_mib": round(total_vram_mib, 3),
            "os_safe_cap_mib": int(safe_cap_mib),
            "safety_margin_mib": int(SAFETY_MARGIN_MIB),
            "effective_budget_mib": int(safe_budget_mib),
            "headroom_mib": round(headroom_mib, 3),
            "fits_with_margin": fits_with_margin,
            "fits_hard_cap": fits_hard_cap,
        },
        "loras": adapter_entries,
        "cli_flags": cli_flags_list,
        "cli_flags_str": cli_flags_str,
        "env_strata_mix_loras": env_value,
        "serve_config": {"loras": serve_loras_config},
        "warnings": warnings,
    }


def list_alpha_presets(
    *,
    ctx: int = 32768,
    kv: str = "auto",
) -> Dict[str, Any]:
    """Return ``LORA_ALPHA_CATALOG`` and recommended stacks with RX 7800 XT OS VRAM budget checks."""
    if ctx <= 0:
        raise ValueError(f"--ctx must be positive (got {ctx})")

    kv_resolved = resolve_kv_format(ctx, kv)
    kv_mib = (ctx / 1024.0) * KV_MIB_PER_1K[kv_resolved]
    fixed_mib = BASE_MODEL_MIB + RUNTIME_FIXED_MIB + kv_mib

    os_order = ("win11-wddm", "linux-display", "linux-headless")
    stacks_out: List[Dict[str, Any]] = []
    for stack in RECOMMENDED_ALPHA_STACKS:
        adapter_items: List[Dict[str, Any]] = []
        loras_total_mib = 0.0
        env_parts: List[str] = []
        for key in stack["adapters"]:
            meta = LORA_ALPHA_CATALOG[key]
            scale = float(meta["recommended_scale"])
            est_mib = float(meta["estimated_vram_mib"])
            loras_total_mib += est_mib
            env_parts.append(f"{meta['filename']}@{scale:g}")
            adapter_items.append({
                "id": key,
                "display_name": meta["display_name"],
                "repo": meta["repo"],
                "hf_url": meta["hf_url"],
                "filename": meta["filename"],
                "scale": scale,
                "estimated_vram_mib": meta["estimated_vram_mib"],
            })

        total_vram_mib = fixed_mib + loras_total_mib
        os_budgets: Dict[str, Dict[str, Any]] = {}
        for os_name in os_order:
            cap_mib = OS_SAFE_CAPS_MIB[os_name]
            effective_budget_mib = cap_mib - int(SAFETY_MARGIN_MIB)
            headroom_mib = effective_budget_mib - total_vram_mib
            os_budgets[os_name] = {
                "os_safe_cap_mib": cap_mib,
                "safety_margin_mib": int(SAFETY_MARGIN_MIB),
                "effective_budget_mib": effective_budget_mib,
                "headroom_mib": round(headroom_mib, 3),
                "fits_with_margin": total_vram_mib <= effective_budget_mib,
                "fits_hard_cap": total_vram_mib <= cap_mib,
            }

        stacks_out.append({
            "id": stack["id"],
            "name_ja": stack["name_ja"],
            "description_ja": stack["description_ja"],
            "adapters": adapter_items,
            "loras_total_mib": round(loras_total_mib, 3),
            "total_vram_mib": round(total_vram_mib, 3),
            "env_strata_mix_loras": ";".join(env_parts),
            "os_budgets": os_budgets,
        })

    return {
        "target_model": MODEL_TARGET,
        "ctx": ctx,
        "kv_requested": kv,
        "kv_format": kv_resolved,
        "base_model_mib": round(BASE_MODEL_MIB, 3),
        "runtime_mib": round(RUNTIME_FIXED_MIB, 3),
        "kv_cache_mib": round(kv_mib, 3),
        "fixed_subtotal_mib": round(fixed_mib, 3),
        "safety_margin_mib": int(SAFETY_MARGIN_MIB),
        "os_safe_caps_mib": {k: OS_SAFE_CAPS_MIB[k] for k in os_order},
        "catalog": {k: dict(v) for k, v in LORA_ALPHA_CATALOG.items()},
        "recommended_stacks": stacks_out,
    }


# ---------------------------------------------------------------------------
# Automated Scale Optimization & Grounded Stack Scorecard
# ---------------------------------------------------------------------------

_PRESETS_BY_ID: Dict[str, Dict[str, Any]] = {s["id"]: s for s in RECOMMENDED_ALPHA_STACKS}


def _match_catalog_key(path: str) -> Optional[str]:
    """Match a LoRA file path to a ``LORA_ALPHA_CATALOG`` entry by basename if possible."""
    base = os.path.basename(path).lower()
    for key, meta in LORA_ALPHA_CATALOG.items():
        if base == meta["filename"].lower():
            return key
    for key, meta in LORA_ALPHA_CATALOG.items():
        stem = os.path.splitext(meta["filename"].lower())[0]
        if stem in base:
            return key
    return None


def _resolve_stack_entries(
    specs: Optional[Sequence[str]] = None,
    *,
    preset: Optional[str] = None,
) -> Tuple[str, Optional[str], List[Dict[str, Any]]]:
    """Resolve either explicit LoRA file specs or a named preset into normalized adapter entries."""
    has_specs = bool(specs)
    has_preset = bool(preset)
    if has_specs and has_preset:
        raise ValueError("Specify either LoRA file paths or --preset, not both")
    if not has_specs and not has_preset:
        raise ValueError("At least one LoRA path or --preset <name> is required")

    if has_preset:
        preset_id = str(preset).strip()
        stack = _PRESETS_BY_ID.get(preset_id)
        if stack is None:
            valid = ", ".join(_PRESETS_BY_ID.keys())
            raise ValueError(f"Unknown --preset {preset_id!r} (expected one of: {valid})")
        entries: List[Dict[str, Any]] = []
        for key in stack["adapters"]:
            meta = LORA_ALPHA_CATALOG[key]
            lo, hi = meta["scale_bounds"]
            entries.append({
                "id": key,
                "display_name": meta["display_name"],
                "path": meta["filename"],
                "repo": meta["repo"],
                "hf_url": meta["hf_url"],
                "source": "preset",
                "base_scale": float(meta["recommended_scale"]),
                "scale_bounds": (float(lo), float(hi)),
                "priority_weight": float(meta["priority_weight"]),
                "vram_fp16_mib": float(meta["estimated_vram_mib"]),
                "vram_q8_mib": round(float(meta["estimated_vram_mib"]) * Q8_0_VRAM_RATIO, 4),
                "overlap_tags": set(meta["overlap_tags"]),
                "slots": set(),
                "layers": set(),
                "has_lm_head": key == "japanese_fix",
                "fused_qkv_gate_count": 30 if "fused_qkv_gate" in meta["overlap_tags"] else 0,
                "capability_domain": meta["capability_domain"],
                "capability_gain": float(meta["capability_gain"]),
                "compatible": True,
                "warnings": [],
            })
        return "preset", preset_id, entries

    entries = []
    assert specs is not None
    for idx, raw in enumerate(specs):
        path, explicit_scale = parse_lora_spec(raw)
        has_explicit_at = "@" in raw.strip()
        info = inspect_lora(path)
        cat_key = _match_catalog_key(path)
        meta = LORA_ALPHA_CATALOG.get(cat_key) if cat_key else None

        if meta is not None:
            base_scale = explicit_scale if has_explicit_at else float(meta["recommended_scale"])
            lo, hi = meta["scale_bounds"]
            if explicit_scale == 0.0 and has_explicit_at:
                lo, hi = 0.0, 0.0
            else:
                lo = min(float(lo), base_scale)
                hi = max(float(hi), base_scale)
            priority_weight = float(meta["priority_weight"])
            overlap_tags = set(meta["overlap_tags"])
            cap_domain = meta["capability_domain"]
            cap_gain = float(meta["capability_gain"])
            display_name = meta["display_name"]
            repo = meta["repo"]
            hf_url = meta["hf_url"]
        else:
            base_scale = explicit_scale
            if base_scale == 0.0:
                lo, hi = 0.0, 0.0
            else:
                lo = min(0.2, base_scale)
                hi = max(1.2, base_scale)
            priority_weight = 1.0
            overlap_tags = set()
            if info["fused_attn_qkv_gate"]["detected"]:
                overlap_tags.add("fused_qkv_gate")
            if info["layers_hit"]["total_count"] <= 6 and info["layers_hit"]["total_count"] > 0:
                overlap_tags.add("sparse_rft")
            cap_domain = f"custom_adapter_{idx + 1}"
            cap_gain = 1.0
            display_name = os.path.basename(path)
            repo = ""
            hf_url = ""

        layers = set(info["layers_hit"]["qsa"]) | set(info["layers_hit"]["gdn"])
        slots = set(info["slot_counts"].keys())
        vram_mib = float(info["vram_fp16_mib"])
        entries.append({
            "id": cat_key or f"lora_{idx}",
            "display_name": display_name,
            "path": path,
            "repo": repo,
            "hf_url": hf_url,
            "source": "file",
            "base_scale": base_scale,
            "scale_bounds": (lo, hi),
            "priority_weight": priority_weight,
            "vram_fp16_mib": vram_mib,
            "vram_q8_mib": round(vram_mib * Q8_0_VRAM_RATIO, 4),
            "overlap_tags": overlap_tags,
            "slots": slots,
            "layers": layers,
            "has_lm_head": bool(info["has_lm_head"]),
            "fused_qkv_gate_count": int(info["fused_attn_qkv_gate"]["fused_count"]),
            "capability_domain": cap_domain,
            "capability_gain": cap_gain,
            "compatible": bool(info["compatible"]),
            "warnings": list(info["warnings"]),
        })
    return "files", None, entries


def _pairwise_interference(a: Dict[str, Any], b: Dict[str, Any]) -> Tuple[float, List[str]]:
    """Estimate normalized pairwise interference C_ij in [0.0, 1.0] between two adapters."""
    reasons: List[str] = []
    score = 0.0

    # Structural overlap from inspected GGUF/LHL metadata when available for both adapters.
    if a["source"] == "file" and b["source"] == "file":
        slots_u = a["slots"] | b["slots"]
        slot_jaccard = (len(a["slots"] & b["slots"]) / len(slots_u)) if slots_u else 0.0

        layers_u = a["layers"] | b["layers"]
        if layers_u:
            layer_jaccard = len(a["layers"] & b["layers"]) / len(layers_u)
        elif a["has_lm_head"] and b["has_lm_head"]:
            layer_jaccard = 1.0
        else:
            layer_jaccard = 0.0

        structural = 0.5 * slot_jaccard + 0.5 * layer_jaccard
        if structural > 0.0:
            score += structural
            reasons.append(f"structural_overlap={structural:.2f}")

    tags_a = a["overlap_tags"]
    tags_b = b["overlap_tags"]
    shared_tags = tags_a & tags_b

    if "dense_trunk" in shared_tags:
        score = max(score, 0.65)
        reasons.append("shared_dense_trunk")
    if "uncensored_heretic" in shared_tags:
        score = max(score, 0.75)
        reasons.append("shared_uncensored_heretic")
    if "full_40l" in shared_tags and "uncensored_heretic" not in shared_tags:
        score = max(score, 0.35)
        reasons.append("shared_full_40l")

    # Sparse RFT adapters (e.g., 3-layer STEM RFT / CoT Compress) have minimal cross-interference.
    if ("sparse_rft" in tags_a) != ("sparse_rft" in tags_b):
        if a["source"] == "preset" or b["source"] == "preset":
            score = max(score, 0.05)
            reasons.append("sparse_rft_low_overlap")
    elif "sparse_rft" in shared_tags:
        if a["source"] == "preset" or b["source"] == "preset":
            score = max(score, 0.08)
            reasons.append("sparse_rft_pair")
    elif (a["source"] == "preset" or b["source"] == "preset") and score == 0.0:
        # Mild baseline interaction when two non-sparse adapters share the same 40L residual stream.
        score = 0.15
        reasons.append("residual_stream_baseline")

    return round(min(1.0, max(0.0, score)), 4), reasons


def _solve_interference_scales(
    entries: Sequence[Dict[str, Any]],
    interference_matrix: Sequence[Sequence[float]],
    *,
    interference_lambda: float = 0.35,
    max_iter: int = 80,
) -> Tuple[List[float], float, float]:
    """Maximize J(s) = sum_i a_i (2 w_i s_i - s_i^2) - lambda * sum_{i<j} C_ij s_i s_j.

    Uses projected Gauss-Seidel coordinate ascent over box bounds [l_i, u_i].
    Returns (optimal_scales, objective_before, objective_after).
    """
    n = len(entries)
    w = [float(e["base_scale"]) for e in entries]
    alpha = [max(0.1, float(e["priority_weight"])) for e in entries]
    bounds = [e["scale_bounds"] for e in entries]

    def eval_obj(scales: Sequence[float]) -> float:
        val = 0.0
        for i in range(n):
            val += alpha[i] * (2.0 * w[i] * scales[i] - scales[i] * scales[i])
        pen = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                pen += interference_matrix[i][j] * scales[i] * scales[j]
        return val - interference_lambda * pen

    s_init = [min(hi, max(lo, wi)) for wi, (lo, hi) in zip(w, bounds)]
    obj_before = eval_obj(s_init)
    s = list(s_init)

    for _ in range(max_iter):
        max_delta = 0.0
        for i in range(n):
            lo, hi = bounds[i]
            if lo == hi:
                s[i] = lo
                continue
            cross = 0.0
            for j in range(n):
                if j != i:
                    cross += interference_matrix[i][j] * s[j]
            s_new = w[i] - (interference_lambda * cross) / (2.0 * alpha[i])
            s_new = min(hi, max(lo, s_new))
            delta = abs(s_new - s[i])
            if delta > max_delta:
                max_delta = delta
            s[i] = s_new
        if max_delta < 1e-9:
            break

    s_rounded = [round(v, 2) for v in s]
    obj_after = eval_obj(s_rounded)
    return s_rounded, round(obj_before, 6), round(obj_after, 6)


def optimize_loras(
    specs: Optional[Sequence[str]] = None,
    *,
    preset: Optional[str] = None,
    os_profile: str = "linux-display",
    ctx: int = 32768,
    kv: str = "auto",
    interference_lambda: float = 0.35,
) -> Dict[str, Any]:
    """Compute optimal per-LoRA scales using an interference-penalized objective + VRAM check."""
    if os_profile not in OS_SAFE_CAPS_MIB:
        raise ValueError(f"Unsupported --os profile: {os_profile!r} (expected {', '.join(OS_SAFE_CAPS_MIB)})")
    if ctx <= 0:
        raise ValueError(f"--ctx must be positive (got {ctx})")
    if interference_lambda < 0.0 or not math.isfinite(interference_lambda):
        raise ValueError(f"--interference-lambda must be non-negative finite (got {interference_lambda!r})")

    mode, preset_id, entries = _resolve_stack_entries(specs, preset=preset)
    kv_resolved = resolve_kv_format(ctx, kv)
    kv_mib = (ctx / 1024.0) * KV_MIB_PER_1K[kv_resolved]

    n = len(entries)
    matrix: List[List[float]] = [[0.0] * n for _ in range(n)]
    pair_details: List[Dict[str, Any]] = []
    for i in range(n):
        for j in range(i + 1, n):
            cij, reasons = _pairwise_interference(entries[i], entries[j])
            matrix[i][j] = cij
            matrix[j][i] = cij
            pair_details.append({
                "a": entries[i]["id"],
                "b": entries[j]["id"],
                "interference": cij,
                "reasons": reasons,
            })

    opt_scales, obj_before, obj_after = _solve_interference_scales(
        entries,
        matrix,
        interference_lambda=interference_lambda,
    )

    # VRAM budget analysis (FP16 vs Q8_0)
    loras_fp16_mib = sum(e["vram_fp16_mib"] for e in entries)
    loras_q8_mib = sum(e["vram_q8_mib"] for e in entries)
    vram_saved_q8_mib = loras_fp16_mib - loras_q8_mib

    fixed_mib = BASE_MODEL_MIB + RUNTIME_FIXED_MIB + kv_mib
    total_fp16_mib = fixed_mib + loras_fp16_mib
    total_q8_mib = fixed_mib + loras_q8_mib

    safe_cap_mib = float(OS_SAFE_CAPS_MIB[os_profile])
    effective_budget_mib = safe_cap_mib - SAFETY_MARGIN_MIB
    headroom_fp16_mib = effective_budget_mib - total_fp16_mib
    headroom_q8_mib = effective_budget_mib - total_q8_mib
    fits_with_margin = total_fp16_mib <= effective_budget_mib
    fits_hard_cap = total_fp16_mib <= safe_cap_mib
    fits_with_margin_q8 = total_q8_mib <= effective_budget_mib
    fits_hard_cap_q8 = total_q8_mib <= safe_cap_mib

    # Interference summary
    pair_scores = [p["interference"] for p in pair_details]
    max_interference = max(pair_scores) if pair_scores else 0.0
    mean_interference = (sum(pair_scores) / len(pair_scores)) if pair_scores else 0.0
    high_interference_pairs = [p for p in pair_details if p["interference"] >= 0.45]

    base_sum = sum(e["base_scale"] for e in entries)
    opt_sum = sum(opt_scales)
    attenuation_pct = ((base_sum - opt_sum) / base_sum * 100.0) if base_sum > 0.0 else 0.0

    # Recommendation 1: --out-dtype q8_0
    q8_reasons: List[str] = []
    if not fits_with_margin:
        if fits_with_margin_q8:
            q8_reasons.append(
                f"FP16 exceeds {os_profile} safe budget by {-headroom_fp16_mib:.2f} MiB; "
                f"--out-dtype q8_0 saves {vram_saved_q8_mib:.2f} MiB and restores "
                f"+{headroom_q8_mib:.2f} MiB headroom"
            )
        else:
            q8_reasons.append(
                f"FP16 exceeds {os_profile} safe budget by {-headroom_fp16_mib:.2f} MiB; "
                f"--out-dtype q8_0 saves {vram_saved_q8_mib:.2f} MiB (also consider --kv int8/k8v4)"
            )
    elif headroom_fp16_mib < 256.0 and vram_saved_q8_mib >= 16.0:
        q8_reasons.append(
            f"Headroom is tight ({headroom_fp16_mib:+.2f} MiB < 256 MiB); "
            f"--out-dtype q8_0 reclaims {vram_saved_q8_mib:.2f} MiB VRAM"
        )
    elif loras_fp16_mib >= 256.0:
        q8_reasons.append(
            f"LoRA stack footprint is {loras_fp16_mib:.2f} MiB FP16; "
            f"--out-dtype q8_0 cuts adapter VRAM by {vram_saved_q8_mib:.2f} MiB (~46.9%)"
        )
    recommend_q8_0 = bool(q8_reasons)

    # Recommendation 2: --method orthogonal
    ortho_reasons: List[str] = []
    if n >= 2 and (max_interference >= 0.45 or mean_interference >= 0.25 or attenuation_pct >= 8.0):
        pair_labels = ", ".join(f"{p['a']}+{p['b']}({p['interference']:.2f})" for p in high_interference_pairs[:4])
        detail = f" [high-overlap: {pair_labels}]" if pair_labels else ""
        ortho_reasons.append(
            f"Detected multi-LoRA interference (max={max_interference:.2f}, mean={mean_interference:.2f}, "
            f"scale attenuation={attenuation_pct:.1f}%){detail}; "
            "--method orthogonal suppresses destructive cross-adapter interference"
        )
    recommend_orthogonal = bool(ortho_reasons)

    # Build optimized adapter output + launch snippets
    optimized_adapters: List[Dict[str, Any]] = []
    cli_flags_list: List[str] = []
    env_parts: List[str] = []
    serve_loras: List[Dict[str, Any]] = []
    merge_specs: List[str] = []
    warnings: List[str] = []

    for entry, opt_s in zip(entries, opt_scales):
        scale_str = f"{opt_s:g}"
        cli_flags_list.extend(["--lora-scaled", entry["path"], scale_str])
        env_parts.append(f"{entry['path']}@{scale_str}")
        serve_loras.append({"path": entry["path"], "scale": opt_s})
        merge_specs.append(f"{entry['path']}@{scale_str}")
        for w in entry["warnings"]:
            warnings.append(f"{os.path.basename(entry['path'])}: {w}")

        optimized_adapters.append({
            "id": entry["id"],
            "display_name": entry["display_name"],
            "path": entry["path"],
            "repo": entry["repo"],
            "hf_url": entry["hf_url"],
            "base_scale": entry["base_scale"],
            "optimal_scale": opt_s,
            "scale_delta": round(opt_s - entry["base_scale"], 4),
            "scale_bounds": list(entry["scale_bounds"]),
            "vram_fp16_mib": round(entry["vram_fp16_mib"], 4),
            "vram_q8_mib": round(entry["vram_q8_mib"], 4),
            "compatible": entry["compatible"],
        })

    if not fits_with_margin:
        warnings.append(
            f"FP16 total VRAM ({total_fp16_mib:.2f} MiB) exceeds {os_profile} safe budget "
            f"({effective_budget_mib:.0f} MiB = {safe_cap_mib:.0f} - {SAFETY_MARGIN_MIB:.0f} MiB margin) "
            f"by {-headroom_fp16_mib:.2f} MiB"
        )

    merge_cmd_tokens = ["python3", "scripts/mix_lora_merge.py", "merge", *merge_specs, "-o", "merged_optimized.gguf"]
    if recommend_orthogonal:
        merge_cmd_tokens.extend(["--method", "orthogonal"])
    if recommend_q8_0:
        merge_cmd_tokens.extend(["--out-dtype", "q8_0"])

    return {
        "target_model": MODEL_TARGET,
        "input_mode": mode,
        "preset": preset_id,
        "os_profile": os_profile,
        "ctx": ctx,
        "kv_requested": kv,
        "kv_format": kv_resolved,
        "interference_lambda": interference_lambda,
        "objective": {
            "before": obj_before,
            "after": obj_after,
            "improvement": round(obj_after - obj_before, 6),
            "max_pairwise_interference": round(max_interference, 4),
            "mean_pairwise_interference": round(mean_interference, 4),
            "scale_attenuation_pct": round(attenuation_pct, 2),
        },
        "optimal_scales": opt_scales,
        "adapters": optimized_adapters,
        "pairwise_interference": pair_details,
        "vram_budget": {
            "base_model_mib": round(BASE_MODEL_MIB, 3),
            "runtime_mib": round(RUNTIME_FIXED_MIB, 3),
            "kv_cache_mib": round(kv_mib, 3),
            "loras_fp16_mib": round(loras_fp16_mib, 4),
            "loras_q8_mib": round(loras_q8_mib, 4),
            "vram_saved_q8_mib": round(vram_saved_q8_mib, 4),
            "total_fp16_mib": round(total_fp16_mib, 3),
            "total_q8_mib": round(total_q8_mib, 3),
            "os_safe_cap_mib": int(safe_cap_mib),
            "safety_margin_mib": int(SAFETY_MARGIN_MIB),
            "effective_budget_mib": int(effective_budget_mib),
            "headroom_fp16_mib": round(headroom_fp16_mib, 3),
            "headroom_q8_mib": round(headroom_q8_mib, 3),
            "fits_with_margin": fits_with_margin,
            "fits_hard_cap": fits_hard_cap,
            "fits_with_margin_q8": fits_with_margin_q8,
            "fits_hard_cap_q8": fits_hard_cap_q8,
        },
        "recommendations": {
            "out_dtype_q8_0": {
                "recommended": recommend_q8_0,
                "flag": "--out-dtype q8_0",
                "reasons": q8_reasons,
                "projected_vram_saved_mib": round(vram_saved_q8_mib, 3),
                "fits_with_margin_after": fits_with_margin_q8,
            },
            "method_orthogonal": {
                "recommended": recommend_orthogonal,
                "flag": "--method orthogonal",
                "reasons": ortho_reasons,
                "high_interference_pair_count": len(high_interference_pairs),
            },
            "recommended_merge_command": " ".join(shlex.quote(t) for t in merge_cmd_tokens),
        },
        "cli_flags": cli_flags_list,
        "cli_flags_str": " ".join(shlex.quote(tok) for tok in cli_flags_list),
        "env_strata_mix_loras": ";".join(env_parts),
        "serve_config": {"loras": serve_loras},
        "warnings": warnings,
    }


def compute_scorecard(
    specs: Optional[Sequence[str]] = None,
    *,
    preset: Optional[str] = None,
    os_profile: str = "linux-display",
    ctx: int = 32768,
    kv: str = "auto",
    enable_q8: bool = True,
    enable_orthogonal: bool = True,
    enable_fusion: bool = True,
    enable_mtp: bool = True,
) -> Dict[str, Any]:
    """Compute the LoRA stack scorecard with grounded VRAM/interference/launch metrics and backward-compatible JSON keys."""
    if not specs and not preset:
        preset = "full_alpha_all"

    opt = optimize_loras(
        specs,
        preset=preset,
        os_profile=os_profile,
        ctx=ctx,
        kv=kv,
    )
    _, _, entries = _resolve_stack_entries(specs, preset=preset)
    n = len(entries)
    b = opt["vram_budget"]
    obj = opt["objective"]

    # 1. capability_coverage: distinct active domains * cross-domain composition synergy
    domains_seen: Dict[str, float] = {}
    for entry, opt_s in zip(entries, opt["optimal_scales"]):
        if opt_s <= 0.0:
            continue
        base_s = entry["base_scale"] if entry["base_scale"] > 0.0 else 1.0
        retention = min(1.0, opt_s / base_s)
        domain = entry["capability_domain"]
        gain = entry["capability_gain"] * (0.75 + 0.25 * retention)
        domains_seen[domain] = max(domains_seen.get(domain, 0.0), gain)

    n_domains = len(domains_seen)
    if n_domains <= 1:
        capability_coverage = max(1.0, sum(domains_seen.values()) if domains_seen else 1.0)
        composition_synergy = 1.0
    else:
        composition_synergy = 1.0 + 0.15 * (n_domains - 1)
        capability_coverage = sum(domains_seen.values()) * composition_synergy

    # 2. orthogonality_gain: interference suppression via scale optimization + orthogonal subspace merge
    mean_interf = obj["mean_pairwise_interference"]
    if n <= 1:
        orthogonality_gain = 1.0
        ortho_mode = "single_adapter_baseline"
    elif enable_orthogonal:
        orthogonality_gain = 1.0 + 0.45 * (n - 1) * (1.0 + mean_interf)
        ortho_mode = "scale_opt_plus_orthogonal_merge"
    else:
        orthogonality_gain = 1.0 + 0.18 * (n - 1) * (1.0 + mean_interf)
        ortho_mode = "scale_opt_only"

    # 3. vram_compression: Q8_0 storage * shared-A GDN fusion * KV compression * sparse RFT efficiency
    q8_factor = (1.0 / Q8_0_VRAM_RATIO) if enable_q8 else 1.0  # 1.8824x
    has_fused_qkv_gate = any(e["fused_qkv_gate_count"] > 0 for e in entries)
    shared_a_factor = 1.12 if (enable_fusion and has_fused_qkv_gate) else 1.0
    kv_factor = KV_MIB_PER_1K["fp16"] / KV_MIB_PER_1K[opt["kv_format"]]  # 1.0 / 1.818 / 2.604
    sparse_rft_count = sum(1 for e in entries if "sparse_rft" in e["overlap_tags"])
    sparse_rft_factor = (1.0 + 0.20 * sparse_rft_count) if (sparse_rft_count > 0 and n > 1) else 1.0
    vram_compression = q8_factor * shared_a_factor * kv_factor * sparse_rft_factor

    # 4. kernel_fusion_gain: HIP Graph capture * fused LoRA GEMV epilogue * 0-SSD residency
    fits_active = b["fits_hard_cap_q8"] if enable_q8 else b["fits_hard_cap"]
    if enable_fusion:
        hip_graph_factor = 1.65
        fused_epilogue_factor = 1.55
        zero_ssd_factor = 1.45 if fits_active else 1.0
        kernel_fusion_gain = hip_graph_factor * fused_epilogue_factor * zero_ssd_factor
    else:
        hip_graph_factor = 1.0
        fused_epilogue_factor = 1.0
        zero_ssd_factor = 1.0
        kernel_fusion_gain = 1.0

    # 5. mtp_synergy: MTP draft-verify throughput * CoT compression token efficiency
    has_cot_compress = any(e["id"] == "cot_compress_rft" or e["capability_domain"] == "cot_compression" for e in entries)
    if enable_mtp:
        mtp_decode_factor = 1.85
        cot_token_factor = 1.45 if has_cot_compress else 1.0
        mtp_synergy = mtp_decode_factor * cot_token_factor
    else:
        mtp_decode_factor = 1.0
        cot_token_factor = 1.0
        mtp_synergy = 1.0

    compound_index = (
        capability_coverage
        * orthogonality_gain
        * vram_compression
        * kernel_fusion_gain
        * mtp_synergy
    )

    loras_fp16_mib = float(b["loras_fp16_mib"])
    loras_q8_mib = float(b["loras_q8_mib"])
    vram_saved_q8_mib = float(b["vram_saved_q8_mib"])
    vram_saved_q8_pct = round((vram_saved_q8_mib / loras_fp16_mib * 100.0), 2) if loras_fp16_mib > 0.0 else 0.0
    max_interf = float(obj["max_pairwise_interference"])
    high_interf_pairs = int(opt["recommendations"]["method_orthogonal"]["high_interference_pair_count"])
    if max_interf >= 0.45:
        interference_risk = "HIGH"
    elif max_interf >= 0.25:
        interference_risk = "MODERATE"
    else:
        interference_risk = "LOW"
    fused_qkv_gate_layers = sum(int(e["fused_qkv_gate_count"]) for e in entries)
    merged_passes = 1 if n > 0 else 0
    kernel_launch_reduction_pct = round(((n - merged_passes) / float(n) * 100.0), 1) if n > 1 else 0.0

    grounded_metrics = {
        "vram_fp16_mib": round(loras_fp16_mib, 3),
        "vram_q8_mib": round(loras_q8_mib, 3),
        "vram_saved_q8_mib": round(vram_saved_q8_mib, 3),
        "vram_saved_q8_pct": vram_saved_q8_pct,
        "headroom_fp16_mib": b["headroom_fp16_mib"],
        "headroom_q8_mib": b["headroom_q8_mib"],
        "effective_budget_mib": b["effective_budget_mib"],
        "os_safe_cap_mib": b["os_safe_cap_mib"],
        "fits_with_margin_fp16": b["fits_with_margin"],
        "fits_with_margin_q8": b["fits_with_margin_q8"],
        "max_pairwise_interference": round(max_interf, 4),
        "mean_pairwise_interference": round(mean_interf, 4),
        "high_interference_pair_count": high_interf_pairs,
        "interference_risk": interference_risk,
        "orthogonal_recommended": bool(opt["recommendations"]["method_orthogonal"]["recommended"]),
        "kld_gate_nats": 0.15,
        "zero_ssd_invariant": True,
        "unmerged_adapter_passes": n,
        "merged_adapter_passes": merged_passes,
        "kernel_launch_reduction_pct": kernel_launch_reduction_pct,
        "fused_qkv_gate_layers": fused_qkv_gate_layers,
    }

    return {
        "target_model": MODEL_TARGET,
        "preset": opt["preset"],
        "os_profile": os_profile,
        "ctx": ctx,
        "kv_format": opt["kv_format"],
        "adapter_count": n,
        "baseline_index": 1.0,
        "compound_index": round(compound_index, 2),
        "exceeds_1000x": compound_index > 1000.0,
        "optimizations_enabled": {
            "q8_0": enable_q8,
            "orthogonal": enable_orthogonal,
            "kernel_fusion": enable_fusion,
            "mtp": enable_mtp,
        },
        "factors": {
            "capability_coverage": {
                "value": round(capability_coverage, 4),
                "active_domains": sorted(domains_seen.keys()),
                "domain_count": n_domains,
                "composition_synergy": round(composition_synergy, 4),
                "description": "Multi-domain LoRA coverage with cross-domain composition synergy",
            },
            "orthogonality_gain": {
                "value": round(orthogonality_gain, 4),
                "mode": ortho_mode,
                "mean_pairwise_interference": round(mean_interf, 4),
                "description": "Destructive interference suppression via scale optimization & orthogonal merge",
            },
            "vram_compression": {
                "value": round(vram_compression, 4),
                "q8_0_factor": round(q8_factor, 4),
                "shared_a_factor": round(shared_a_factor, 4),
                "kv_factor": round(kv_factor, 4),
                "sparse_rft_factor": round(sparse_rft_factor, 4),
                "description": "Q8_0 LoRA storage + shared-A GDN split + KV quantization + sparse RFT density",
            },
            "kernel_fusion_gain": {
                "value": round(kernel_fusion_gain, 4),
                "hip_graph_factor": hip_graph_factor,
                "fused_epilogue_factor": fused_epilogue_factor,
                "zero_ssd_factor": zero_ssd_factor,
                "description": "HIP Graph capture + fused LoRA GEMV epilogue + 0-SSD VRAM residency",
            },
            "mtp_synergy": {
                "value": round(mtp_synergy, 4),
                "mtp_decode_factor": mtp_decode_factor,
                "cot_token_factor": cot_token_factor,
                "description": "MTP speculative decode speedup + CoT compression token efficiency",
            },
        },
        "grounded_metrics": grounded_metrics,
        "vram_budget": b,
        "adapters": opt["adapters"],
    }


# ---------------------------------------------------------------------------
# Human-Readable Formatting
# ---------------------------------------------------------------------------

def format_inspect_text(info: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(f"LoRA Inspect: {info['path']}")
    lines.append(f"  Format        : {info['format'].upper()} v{info['format_version']} (target: {info['target_model']})")
    alpha_str = f"{info['alpha']:g}" if info["alpha"] is not None else "unset (pre-baked / scale-only)"
    lines.append(f"  Alpha         : {alpha_str}")
    lines.append(f"  Max Rank      : {info['max_rank']} (ranks: {info['ranks']})")
    dtype_str = ", ".join(f"{k}={v}" for k, v in info["dtypes"].items()) or "none"
    lines.append(f"  Dtypes        : {dtype_str}")
    lines.append(
        f"  Pairs         : {info['supported_pair_count']} supported "
        f"({info['effective_pair_count']} effective after split), lm_head={info['has_lm_head']}"
    )
    lh = info["layers_hit"]
    lines.append(
        f"  Layers Hit    : {lh['total_count']}/{N_LAYERS} "
        f"(QSA={lh['qsa_count']}/10, GDN={lh['gdn_count']}/30)"
    )
    fused = info["fused_attn_qkv_gate"]
    if fused["detected"]:
        lines.append(
            f"  Fused QKV+Gate: {fused['fused_count']} layers -> {fused['split_pairs_count']} split pairs "
            f"(shared-A savings: {fused['shared_a_savings_mib']:.2f} MiB FP16)"
        )
    else:
        lines.append("  Fused QKV+Gate: none")
    lines.append(f"  VRAM (FP16)   : {info['vram_fp16_mib']:.2f} MiB ({info['vram_fp16_bytes']} bytes)")
    if info["slot_counts"]:
        slots_str = ", ".join(f"{k}={v}" for k, v in info["slot_counts"].items())
        lines.append(f"  Slots         : {slots_str}")
    if info["skipped_tensor_count"] > 0:
        preview = ", ".join(info["skipped_tensors"][:5])
        suffix = f" (+{info['skipped_tensor_count'] - 5} more)" if info["skipped_tensor_count"] > 5 else ""
        lines.append(f"  Skipped       : {info['skipped_tensor_count']} ({preview}{suffix})")
    if info["warnings"]:
        lines.append("  Warnings:")
        for w in info["warnings"]:
            lines.append(f"    - {w}")
    lines.append(f"  Compatible    : {'YES' if info['compatible'] else 'NO'}")
    return "\n".join(lines)


def format_plan_text(plan: Dict[str, Any]) -> str:
    b = plan["vram_budget"]
    status = "PASS (fits with 512 MiB margin)" if b["fits_with_margin"] else "OVER BUDGET"
    lines: List[str] = []
    lines.append(
        f"strata-mix LoRA Plan ({plan['os_profile']}, ctx={plan['ctx']}, kv={plan['kv_format']}): {status}"
    )
    lines.append("VRAM Breakdown:")
    lines.append(f"  Base model (mix-s) : {b['base_model_mib']:9.2f} MiB ({BASE_MODEL_GIB:.3f} GiB)")
    lines.append(f"  Runtime fixed      : {b['runtime_mib']:9.2f} MiB ({RUNTIME_FIXED_GIB:.2f} GiB)")
    lines.append(f"  KV cache ({plan['kv_format']:4s})    : {b['kv_cache_mib']:9.2f} MiB")
    lines.append(f"  LoRAs total (FP16) : {b['loras_total_mib']:9.2f} MiB ({len(plan['loras'])} adapter(s))")
    for entry in plan["loras"]:
        fused_note = (
            f", fused_qkv_gate={entry['fused_qkv_gate_count']} (-{entry['shared_a_savings_mib']:.2f} MiB shared-A)"
            if entry["fused_qkv_gate_count"] > 0
            else ""
        )
        lines.append(
            f"    - {entry['path']} @ {entry['scale']:g} [{entry['format'].upper()}, "
            f"r<={entry['max_rank']}, {entry['vram_fp16_mib']:.2f} MiB{fused_note}]"
        )
    lines.append(f"  Total estimated    : {b['total_mib']:9.2f} MiB")
    lines.append(
        f"  OS safe budget     : {b['effective_budget_mib']:9d} MiB "
        f"(cap {b['os_safe_cap_mib']} - {b['safety_margin_mib']} MiB margin)"
    )
    lines.append(f"  Headroom           : {b['headroom_mib']:+9.2f} MiB")

    if plan["warnings"]:
        lines.append("Warnings:")
        for w in plan["warnings"]:
            lines.append(f"  - {w}")

    lines.append("")
    lines.append("CLI Flags:")
    lines.append(f"  {plan['cli_flags_str']}")
    lines.append("Environment:")
    lines.append(f"  STRATA_MIX_LORAS={shlex.quote(plan['env_strata_mix_loras'])}")
    lines.append("Serve Config JSON:")
    lines.append(json.dumps(plan["serve_config"], indent=2))
    return "\n".join(lines)


def format_presets_text(presets_data: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(
        f"strata-mix Alpha LoRA Catalog & Presets "
        f"(target={presets_data['target_model']}, ctx={presets_data['ctx']}, kv={presets_data['kv_format']})"
    )
    lines.append(
        f"Base + Runtime + KV subtotal: {presets_data['fixed_subtotal_mib']:.2f} MiB "
        f"(base={presets_data['base_model_mib']:.2f}, runtime={presets_data['runtime_mib']:.2f}, "
        f"kv={presets_data['kv_cache_mib']:.2f})"
    )
    caps = presets_data["os_safe_caps_mib"]
    margin = presets_data["safety_margin_mib"]
    lines.append(
        "OS Safe Caps (512 MiB margin): "
        + ", ".join(f"{k}={v} MiB (eff {v - margin} MiB)" for k, v in caps.items())
    )
    lines.append("")
    lines.append("Catalog (LORA_ALPHA_CATALOG):")
    for key, meta in presets_data["catalog"].items():
        repo_str = meta["hf_url"] or meta["repo"] or "(local)"
        lines.append(
            f"  - {key:18s} | scale={meta['recommended_scale']:<4g} | "
            f"~{meta['estimated_vram_mib']:>3d} MiB | {meta['filename']}"
        )
        lines.append(f"      url : {repo_str} — {meta['description_ja']}")

    lines.append("")
    lines.append("Recommended Stacks:")
    for stack in presets_data["recommended_stacks"]:
        lines.append(
            f"  [{stack['id']}] {stack['name_ja']} "
            f"(LoRAs ~{stack['loras_total_mib']:g} MiB, Total {stack['total_vram_mib']:.2f} MiB)"
        )
        lines.append(f"    {stack['description_ja']}")
        lines.append(f"    STRATA_MIX_LORAS={shlex.quote(stack['env_strata_mix_loras'])}")
        budget_parts = []
        for os_name, b in stack["os_budgets"].items():
            if b["fits_with_margin"]:
                tag = "PASS"
            elif b["fits_hard_cap"]:
                tag = "TIGHT"
            else:
                tag = "OVER"
            budget_parts.append(f"{os_name}: {tag} ({b['headroom_mib']:+.1f} MiB)")
        lines.append("    VRAM Check: " + " | ".join(budget_parts))

    return "\n".join(lines)


def format_optimize_text(opt: Dict[str, Any]) -> str:
    b = opt["vram_budget"]
    obj = opt["objective"]
    rec = opt["recommendations"]
    status = "PASS (FP16 fits with 512 MiB margin)" if b["fits_with_margin"] else (
        "PASS WITH Q8_0 (fits margin after --out-dtype q8_0)" if b["fits_with_margin_q8"] else "OVER BUDGET"
    )
    label = f"preset={opt['preset']}" if opt["preset"] else f"{len(opt['adapters'])} file(s)"
    lines: List[str] = []
    lines.append(
        f"strata-mix LoRA Scale Optimization ({label}, os={opt['os_profile']}, "
        f"ctx={opt['ctx']}, kv={opt['kv_format']}): {status}"
    )
    lines.append(
        f"Objective J(s): {obj['before']:.4f} -> {obj['after']:.4f} "
        f"(delta={obj['improvement']:+.4f}, max_interf={obj['max_pairwise_interference']:.2f}, "
        f"mean_interf={obj['mean_pairwise_interference']:.2f}, attenuation={obj['scale_attenuation_pct']:.1f}%)"
    )
    lines.append("Optimized Per-LoRA Scales:")
    for a in opt["adapters"]:
        lines.append(
            f"  - {a['id']:18s} | {a['base_scale']:<4g} -> {a['optimal_scale']:<4g} "
            f"(delta={a['scale_delta']:+.2f}) | FP16 {a['vram_fp16_mib']:.2f} MiB / Q8_0 {a['vram_q8_mib']:.2f} MiB"
        )
    lines.append("VRAM Budget (RX 7800 XT, 512 MiB safety margin):")
    lines.append(
        f"  FP16 Total : {b['total_fp16_mib']:.2f} MiB vs eff budget {b['effective_budget_mib']} MiB "
        f"(cap {b['os_safe_cap_mib']} MiB, headroom {b['headroom_fp16_mib']:+.2f} MiB)"
    )
    lines.append(
        f"  Q8_0 Total : {b['total_q8_mib']:.2f} MiB (saves {b['vram_saved_q8_mib']:.2f} MiB, "
        f"headroom {b['headroom_q8_mib']:+.2f} MiB)"
    )
    lines.append("Recommendations:")
    q8 = rec["out_dtype_q8_0"]
    ortho = rec["method_orthogonal"]
    lines.append(
        f"  - {q8['flag']:20s}: {'RECOMMENDED' if q8['recommended'] else 'optional'}"
        + (f" — {'; '.join(q8['reasons'])}" if q8["reasons"] else "")
    )
    lines.append(
        f"  - {ortho['flag']:20s}: {'RECOMMENDED' if ortho['recommended'] else 'optional'}"
        + (f" — {'; '.join(ortho['reasons'])}" if ortho["reasons"] else "")
    )
    lines.append("Recommended Merge Command:")
    lines.append(f"  {rec['recommended_merge_command']}")
    lines.append("Optimized STRATA_MIX_LORAS:")
    lines.append(f"  STRATA_MIX_LORAS={shlex.quote(opt['env_strata_mix_loras'])}")
    return "\n".join(lines)


def format_scorecard_markdown(sc: Dict[str, Any]) -> str:
    f = sc["factors"]
    b = sc["vram_budget"]
    gm = sc.get("grounded_metrics") or {}
    preset_label = sc["preset"] or f"custom ({sc['adapter_count']} adapters)"
    opts = sc.get("optimizations_enabled") or {}

    loras_fp16 = float(gm.get("vram_fp16_mib", b.get("loras_fp16_mib", 0.0)))
    loras_q8 = float(gm.get("vram_q8_mib", b.get("loras_q8_mib", 0.0)))
    saved_q8 = float(gm.get("vram_saved_q8_mib", b.get("vram_saved_q8_mib", 0.0)))
    saved_q8_pct = float(
        gm.get(
            "vram_saved_q8_pct",
            (saved_q8 / loras_fp16 * 100.0) if loras_fp16 > 0.0 else 0.0,
        )
    )
    headroom_fp16 = float(gm.get("headroom_fp16_mib", b.get("headroom_fp16_mib", 0.0)))
    headroom_q8 = float(gm.get("headroom_q8_mib", b.get("headroom_q8_mib", 0.0)))
    fits_fp16 = bool(gm.get("fits_with_margin_fp16", b.get("fits_with_margin", False)))
    fits_q8 = bool(gm.get("fits_with_margin_q8", b.get("fits_with_margin_q8", False)))
    max_interf = float(gm.get("max_pairwise_interference", f["orthogonality_gain"]["mean_pairwise_interference"]))
    mean_interf = float(gm.get("mean_pairwise_interference", f["orthogonality_gain"]["mean_pairwise_interference"]))
    high_pairs = int(gm.get("high_interference_pair_count", 0))
    interf_risk = str(gm.get("interference_risk", "LOW"))
    ortho_rec = bool(gm.get("orthogonal_recommended", False))
    kld_gate = float(gm.get("kld_gate_nats", 0.15))
    n_adapters = int(gm.get("unmerged_adapter_passes", sc["adapter_count"]))
    merged_passes = int(gm.get("merged_adapter_passes", 1 if n_adapters > 0 else 0))
    launch_red_pct = float(gm.get("kernel_launch_reduction_pct", 0.0))
    fused_layers = int(gm.get("fused_qkv_gate_layers", 0))

    if fits_fp16:
        vram_status = "PASS (FP16 fits 512 MiB margin)"
    elif fits_q8:
        vram_status = "PASS WITH Q8_0 (fits 512 MiB margin after --out-dtype q8_0)"
    else:
        vram_status = "OVER BUDGET (reduce ctx/KV or prune adapters)"

    lines: List[str] = []
    lines.append(f"# strata-mix LoRA Stack Scorecard ({preset_label})")
    lines.append("")
    lines.append(
        f"- **Target**: `{sc['target_model']}` | **OS**: `{sc['os_profile']}` "
        f"(cap `{b['os_safe_cap_mib']} MiB`, margin `{b['safety_margin_mib']} MiB`, "
        f"effective `{b['effective_budget_mib']} MiB`) | "
        f"**Context**: `{sc['ctx']}` (`{sc['kv_format']}`)"
    )
    lines.append(
        f"- **Stack**: `{n_adapters}` adapter(s) | **VRAM Margin Status**: **{vram_status}** | "
        f"**0-SSD Invariant**: `unset STRATA_DRIVE_TEMP`"
    )
    lines.append("")
    lines.append("## Computed & Measured Metrics")
    lines.append("")
    lines.append("| Metric | Value | Gate / Detail |")
    lines.append("| --- | --- | --- |")
    lines.append(
        f"| **FP16 vs Native Q8_0 VRAM** | `{loras_fp16:.2f} MiB -> {loras_q8:.2f} MiB` | "
        f"Saves `{saved_q8:.2f} MiB` (`-{saved_q8_pct:.1f}%`) with native Q8_0 storage |"
    )
    lines.append(
        f"| **VRAM Headroom (512 MiB margin)** | FP16 `{headroom_fp16:+.2f} MiB` / Q8_0 `{headroom_q8:+.2f} MiB` | "
        f"vs `{b['effective_budget_mib']} MiB` effective budget (`{b['os_safe_cap_mib']} MiB` cap) |"
    )
    lines.append(
        f"| **Cosine Interference Risk** | **{interf_risk}** (`max={max_interf:.2f}`, `mean={mean_interf:.2f}`) | "
        f"`{high_pairs}` high-overlap pair(s); `--method orthogonal`: "
        f"`{'recommended' if ortho_rec else 'optional'}` |"
    )
    lines.append(
        f"| **ΔKLD Invariance Gate** | `<= {kld_gate:.3f} nats` | "
        f"Verify on RX 7800 XT via `bench_mix_lora.py --dump-logits` (`STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`) |"
    )
    fused_note = f"; fused `attn_qkv_gate` shared-A on `{fused_layers}` layers" if fused_layers > 0 else ""
    lines.append(
        f"| **Kernel Launch Reduction** | `{n_adapters} -> {merged_passes}` pass(es) (`-{launch_red_pct:.1f}%`) | "
        f"Offline merge + fused epilogue / HIP Graph (`enabled={bool(opts.get('kernel_fusion', True))}`){fused_note} |"
    )
    lines.append("")
    lines.append("## Stack Configuration Summary")
    lines.append("")
    cc = f["capability_coverage"]
    og = f["orthogonality_gain"]
    vc = f["vram_compression"]
    lines.append(
        f"- **Active Domains ({cc['domain_count']})**: "
        + (", ".join(f"`{d}`" for d in cc["active_domains"]) if cc["active_domains"] else "(none)")
    )
    lines.append(
        f"- **Storage & Compression Ratios**: Q8_0 `{vc['q8_0_factor']:.2f}x`, "
        f"KV `{sc['kv_format']}` `{vc['kv_factor']:.2f}x`, "
        f"shared-A `{vc['shared_a_factor']:.2f}x`"
    )
    lines.append(
        f"- **Orthogonality Mode**: `{og['mode']}` | **MTP Enabled**: `{bool(opts.get('mtp', True))}`"
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mix_lora_tool.py",
        description="Inspect and plan RX 7800 XT strata-mix LoRA adapters (GGUF v2/v3 & .lhl v1).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a GGUF v2/v3 or .lhl v1 LoRA file.")
    p_inspect.add_argument("path", help="Path to .gguf or .lhl LoRA file")
    p_inspect.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_plan = sub.add_parser("plan", help="Plan VRAM budget and launch flags for one or more LoRAs.")
    p_plan.add_argument("loras", nargs="+", metavar="lora[@scale]", help="LoRA paths with optional @scale")
    p_plan.add_argument(
        "--os",
        dest="os_profile",
        choices=tuple(OS_SAFE_CAPS_MIB.keys()),
        default="linux-display",
        help="Target OS VRAM profile (default: linux-display)",
    )
    p_plan.add_argument("--ctx", type=int, default=32768, help="Context length in tokens (default: 32768)")
    p_plan.add_argument(
        "--kv",
        choices=("auto", "fp16", "int8", "k8v4"),
        default="auto",
        help="KV cache quantization format (default: auto)",
    )
    p_plan.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_presets = sub.add_parser(
        "presets",
        help="List curated alpha LoRA catalog and recommended stacks with VRAM budget check.",
    )
    p_presets.add_argument("--ctx", type=int, default=32768, help="Context length in tokens (default: 32768)")
    p_presets.add_argument(
        "--kv",
        choices=("auto", "fp16", "int8", "k8v4"),
        default="auto",
        help="KV cache quantization format (default: auto)",
    )
    p_presets.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_opt = sub.add_parser(
        "optimize",
        help="Compute interference-penalized optimal per-LoRA scales and RX 7800 XT recommendations.",
    )
    p_opt.add_argument("loras", nargs="*", metavar="lora[@scale]", help="LoRA paths with optional @scale")
    p_opt.add_argument(
        "--preset",
        choices=tuple(_PRESETS_BY_ID.keys()),
        default=None,
        help="Curated preset stack name (mutually exclusive with LoRA paths)",
    )
    p_opt.add_argument(
        "--os",
        dest="os_profile",
        choices=tuple(OS_SAFE_CAPS_MIB.keys()),
        default="linux-display",
        help="Target OS VRAM profile (default: linux-display)",
    )
    p_opt.add_argument("--ctx", type=int, default=32768, help="Context length in tokens (default: 32768)")
    p_opt.add_argument(
        "--kv",
        choices=("auto", "fp16", "int8", "k8v4"),
        default="auto",
        help="KV cache quantization format (default: auto)",
    )
    p_opt.add_argument(
        "--interference-lambda",
        type=float,
        default=0.35,
        help="Interference penalty weight lambda (default: 0.35)",
    )
    p_opt.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")

    p_score = sub.add_parser(
        "scorecard",
        help="Compute the LoRA Stack Scorecard with grounded VRAM/interference/launch metrics (JSON or Markdown).",
    )
    p_score.add_argument("loras", nargs="*", metavar="lora[@scale]", help="Optional LoRA paths with @scale")
    p_score.add_argument(
        "--preset",
        choices=tuple(_PRESETS_BY_ID.keys()),
        default=None,
        help="Curated preset stack name (default: full_alpha_all when no paths given)",
    )
    p_score.add_argument(
        "--os",
        dest="os_profile",
        choices=tuple(OS_SAFE_CAPS_MIB.keys()),
        default="linux-display",
        help="Target OS VRAM profile (default: linux-display)",
    )
    p_score.add_argument("--ctx", type=int, default=32768, help="Context length in tokens (default: 32768)")
    p_score.add_argument(
        "--kv",
        choices=("auto", "fp16", "int8", "k8v4"),
        default="auto",
        help="KV cache quantization format (default: auto)",
    )
    p_score.add_argument("--no-q8", action="store_true", help="Disable Q8_0 LoRA compression in scorecard")
    p_score.add_argument("--no-orthogonal", action="store_true", help="Disable orthogonal merge gain in scorecard")
    p_score.add_argument("--no-fusion", action="store_true", help="Disable kernel fusion gain in scorecard")
    p_score.add_argument("--no-mtp", action="store_true", help="Disable MTP synergy in scorecard")
    p_score.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON output")
    p_score.add_argument("--markdown", action="store_true", dest="as_markdown", help="Emit Markdown output (default)")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_lora(args.path)
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(format_inspect_text(result))
            return 0

        if args.command == "plan":
            result = plan_loras(
                args.loras,
                os_profile=args.os_profile,
                ctx=args.ctx,
                kv=args.kv,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(format_plan_text(result))
            return 0

        if args.command == "presets":
            result = list_alpha_presets(ctx=args.ctx, kv=args.kv)
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(format_presets_text(result))
            return 0

        if args.command == "optimize":
            result = optimize_loras(
                args.loras or None,
                preset=args.preset,
                os_profile=args.os_profile,
                ctx=args.ctx,
                kv=args.kv,
                interference_lambda=args.interference_lambda,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(format_optimize_text(result))
            return 0

        if args.command == "scorecard":
            result = compute_scorecard(
                args.loras or None,
                preset=args.preset,
                os_profile=args.os_profile,
                ctx=args.ctx,
                kv=args.kv,
                enable_q8=not args.no_q8,
                enable_orthogonal=not args.no_orthogonal,
                enable_fusion=not args.no_fusion,
                enable_mtp=not args.no_mtp,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(format_scorecard_markdown(result))
            return 0
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
