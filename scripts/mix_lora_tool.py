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

# Curated Qwen4-35B-A3B alpha LoRA catalog for RX 7800 XT strata-mix workflows.
LORA_ALPHA_CATALOG: Dict[str, Dict[str, Any]] = {
    "japanese_fix": {
        "repo": "",
        "filename": "Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf",
        "recommended_scale": 1.0,
        "estimated_vram_mib": 240,
        "description_ja": "日本語出力の自然さ・語彙・文体を補正する日本語 Fix LoRA",
    },
    "omp_v3": {
        "repo": "wolfiesch/Qwen4-35B-A3B-omp-v3-lora",
        "filename": "Qwen4-35B-A3B-omp-v3-lora-f16.gguf",
        "recommended_scale": 0.8,
        "estimated_vram_mib": 48,
        "description_ja": "推論品質・指示追従を強化する omp-v3 LoRA（GDN 融合 attn_qkv_gate 共有 A 対応）",
    },
    "swiftfly_2_0": {
        "repo": "ponzles/Swiftfly-2.0-Qwen4-35B-A3B-LoRA-GGUF",
        "filename": "Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf",
        "recommended_scale": 0.7,
        "estimated_vram_mib": 43,
        "description_ja": "高速・軽量な汎用チャットおよび推論強化 LoRA（Swiftfly 2.0）",
    },
    "stem_rft_v4": {
        "repo": "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "filename": "qwen4_stem_rft_v4.gguf",
        "recommended_scale": 0.5,
        "estimated_vram_mib": 1,
        "description_ja": "STEM（数学・科学・論理）推論を補強する超軽量 RFT LoRA（v4）",
    },
    "cot_compress_rft": {
        "repo": "changgunbao/Qwen4-35B-A3B-STEM-LoRA",
        "filename": "qwen4_cot_compress_rft.gguf",
        "recommended_scale": 0.8,
        "estimated_vram_mib": 2,
        "description_ja": "思考連鎖（CoT）を圧縮してトークン効率を高める RFT LoRA",
    },
    "uncensored_r2": {
        "repo": "OpenUncensored/Qwen4-35B-A3B-Uncensored-LoRA",
        "filename": "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "recommended_scale": 0.5,
        "estimated_vram_mib": 138,
        "description_ja": "検閲解除・表現制約を緩和する Uncensored LoRA（r2）",
    },
    "pi_coding_070": {
        "repo": "AtomicChat/Qwen4-35B-A3B-Pi-LoRA",
        "filename": "Qwen4-35B-A3B-Pi-LoRA-f16.gguf",
        "recommended_scale": 0.5,
        "estimated_vram_mib": 48,
        "description_ja": "コーディング・エージェント対話（Pi）向け特化 LoRA",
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
        "name_ja": "全 7 種フルスタック（参考上限）",
        "description_ja": "カタログ全 7 アダプタ同時積載時の VRAM 上限確認用（Linux 推奨）",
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
                "repo": meta["repo"],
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
        repo_str = meta["repo"] or "(local / OS-Software)"
        lines.append(
            f"  - {key:18s} | scale={meta['recommended_scale']:<4g} | "
            f"~{meta['estimated_vram_mib']:>3d} MiB | {meta['filename']}"
        )
        lines.append(f"      repo: {repo_str} — {meta['description_ja']}")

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
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
