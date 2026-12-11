#!/usr/bin/env python3
"""Zero-dependency GGUF LoRA algebraic merger and HuggingFace PEFT safetensors converter
for RX 7800 XT ``strata-mix`` workflows.

Subcommands:
  merge <lora1[@weight]> <lora2[@weight]> [...] -o <output.gguf>
      Algebraically merge 2+ GGUF v2/v3 LoRA adapters (F32, F16, BF16, Q8_0) without
      rank loss into a single FP16 GGUF v3 LoRA adapter.

  from-safetensors [adapter_dir] [--safetensors PATH] [--config PATH] -o <output.gguf>
      Convert a HuggingFace PEFT LoRA adapter (FP16/BF16/FP32 safetensors +
      adapter_config.json) for Qwen3.5/Qwen4 into a ``strata-mix`` FP16 GGUF v3 LoRA.
"""

from __future__ import annotations

import argparse
from array import array
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
from typing import Any, BinaryIO, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# GGUF v3 Constants
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION_3 = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value type IDs
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

_GGUF_SCALAR_STRUCTS: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<B",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

# GGML tensor type IDs
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30

GGML_TYPE_NAMES: Dict[int, str] = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_F16: "F16",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_BF16: "BF16",
}

Q8_0_BLOCK_ELEMS = 32
Q8_0_BLOCK_BYTES = 34  # 2-byte f16 scale + 32 int8 quants

FP16_MAX = 65504.0

# Qwen4 / Qwen3.5 GDN fused attn_qkv_gate split dimensions (matches mix_gguf_lora.hpp)
QWEN4_GDN_QKV_ROWS = 8192
QWEN4_GDN_Z_ROWS = 4096
QWEN4_GDN_QKV_GATE_ROWS = QWEN4_GDN_QKV_ROWS + QWEN4_GDN_Z_ROWS  # 12288

# HuggingFace Qwen3.5 / Qwen4 PEFT module -> strata-mix GGUF suffix mapping
HF_LAYER_MODULE_TO_GGUF: Dict[str, str] = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "linear_attn.in_proj_qkvz": "attn_qkv_gate.weight",
    "linear_attn.in_proj_qkv": "attn_qkv.weight",
    "linear_attn.in_proj_z": "attn_gate.weight",
    "linear_attn.in_proj_ba": "ssm_ba.weight",
    "linear_attn.out_proj": "ssm_out.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "ffn_down_shexp.weight",
    "mlp.experts.down_proj": "ffn_down_exps.weight",
}

_HF_LAYER_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:(?:model\.language_model|language_model\.model|model|language_model)\.)?layers\.(\d+)\.(.+?)\.lora_([AB])(?:\.[^.]+)?\.weight$"
)
_HF_LM_HEAD_KEY_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:(?:model\.language_model|language_model\.model|model|language_model)\.)?lm_head\.lora_([AB])(?:\.[^.]+)?\.weight$"
)


# ---------------------------------------------------------------------------
# Pure-Stdlib Numeric & Binary Helpers
# ---------------------------------------------------------------------------

def _align_up(value: int, alignment: int) -> int:
    if alignment <= 1:
        return value
    return ((value + alignment - 1) // alignment) * alignment


def _read_exact(fp: BinaryIO, n: int) -> bytes:
    data = fp.read(n)
    if len(data) != n:
        raise ValueError(f"Unexpected EOF while reading {n} bytes (got {len(data)})")
    return data


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _read_gguf_str(fp: BinaryIO) -> str:
    length = struct.unpack("<Q", _read_exact(fp, 8))[0]
    if length > 64 * 1024 * 1024:
        raise ValueError(f"Unreasonable GGUF string length: {length}")
    raw = _read_exact(fp, length) if length > 0 else b""
    return raw.decode("utf-8", errors="replace")


def _read_gguf_value(fp: BinaryIO, vtype: int) -> Any:
    if vtype == GGUF_TYPE_STRING:
        return _read_gguf_str(fp)
    if vtype == GGUF_TYPE_BOOL:
        return bool(struct.unpack("<B", _read_exact(fp, 1))[0])
    if vtype in _GGUF_SCALAR_STRUCTS:
        fmt = _GGUF_SCALAR_STRUCTS[vtype]
        return struct.unpack(fmt, _read_exact(fp, struct.calcsize(fmt)))[0]
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", _read_exact(fp, 12))
        if elem_type in _GGUF_SCALAR_STRUCTS and elem_type != GGUF_TYPE_BOOL:
            fmt = _GGUF_SCALAR_STRUCTS[elem_type]
            size = struct.calcsize(fmt)
            raw = _read_exact(fp, size * count)
            return list(struct.unpack(f"<{count}{fmt[1:]}", raw)) if count > 0 else []
        return [_read_gguf_value(fp, elem_type) for _ in range(count)]
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def _pack_gguf_kv(key: str, vtype: int, value: Any) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_STRING:
        out += _pack_gguf_str(str(value))
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if value else 0)
    elif vtype in _GGUF_SCALAR_STRUCTS:
        out += struct.pack(_GGUF_SCALAR_STRUCTS[vtype], value)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = value
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == GGUF_TYPE_STRING:
                out += _pack_gguf_str(str(item))
            elif elem_type == GGUF_TYPE_BOOL:
                out += struct.pack("<B", 1 if item else 0)
            elif elem_type in _GGUF_SCALAR_STRUCTS:
                out += struct.pack(_GGUF_SCALAR_STRUCTS[elem_type], item)
            else:
                raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")
    return bytes(out)


def _clamp_f16(v: float) -> float:
    if math.isnan(v):
        return 0.0
    if v > FP16_MAX:
        return FP16_MAX
    if v < -FP16_MAX:
        return -FP16_MAX
    return v


def f32_to_f16_bytes(values: Sequence[float]) -> bytes:
    """Pack float values into little-endian IEEE 754 binary16 bytes."""
    n = len(values)
    if n == 0:
        return b""
    try:
        return struct.pack(f"<{n}e", *values)
    except OverflowError:
        clamped = [_clamp_f16(v) for v in values]
        return struct.pack(f"<{n}e", *clamped)


def bf16_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian BF16 bytes into a float32 ``array('f')``."""
    expected = n_elems * 2
    if len(raw) != expected:
        raise ValueError(f"BF16 byte length mismatch: expected {expected}, got {len(raw)}")
    if n_elems == 0:
        return array("f")
    u16 = struct.unpack(f"<{n_elems}H", raw)
    u32_bytes = struct.pack(f"<{n_elems}I", *(v << 16 for v in u16))
    arr = array("f")
    arr.frombytes(u32_bytes)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def f16_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian FP16 bytes into a float32 ``array('f')``."""
    expected = n_elems * 2
    if len(raw) != expected:
        raise ValueError(f"F16 byte length mismatch: expected {expected}, got {len(raw)}")
    if n_elems == 0:
        return array("f")
    return array("f", struct.unpack(f"<{n_elems}e", raw))


def f32_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Decode little-endian FP32 bytes into a float32 ``array('f')``."""
    expected = n_elems * 4
    if len(raw) != expected:
        raise ValueError(f"F32 byte length mismatch: expected {expected}, got {len(raw)}")
    arr = array("f")
    arr.frombytes(raw)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr


def q8_0_bytes_to_f32_array(raw: bytes, n_elems: int) -> array:
    """Dequantize GGML Q8_0 blocks (2-byte f16 scale + 32 int8) into ``array('f')``."""
    if n_elems % Q8_0_BLOCK_ELEMS != 0:
        raise ValueError(f"Q8_0 element count ({n_elems}) must be divisible by {Q8_0_BLOCK_ELEMS}")
    n_blocks = n_elems // Q8_0_BLOCK_ELEMS
    expected = n_blocks * Q8_0_BLOCK_BYTES
    if len(raw) != expected:
        raise ValueError(f"Q8_0 byte length mismatch: expected {expected}, got {len(raw)}")
    out = array("f")
    block_struct = struct.Struct("<e32b")
    for b in range(n_blocks):
        unpacked = block_struct.unpack_from(raw, b * Q8_0_BLOCK_BYTES)
        d = unpacked[0]
        out.extend(d * q for q in unpacked[1:])
    return out


def ggml_tensor_byte_size(ttype: int, n_elems: int) -> int:
    if ttype == GGML_TYPE_F32:
        return n_elems * 4
    if ttype in (GGML_TYPE_F16, GGML_TYPE_BF16):
        return n_elems * 2
    if ttype == GGML_TYPE_Q8_0:
        if n_elems % Q8_0_BLOCK_ELEMS != 0:
            raise ValueError(f"Q8_0 element count ({n_elems}) not divisible by {Q8_0_BLOCK_ELEMS}")
        return (n_elems // Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
    raise ValueError(f"Unsupported GGML tensor type {ttype} (expected F32=0, F16=1, Q8_0=8, or BF16=30)")


def decode_ggml_tensor_f32(raw: bytes, ttype: int, n_elems: int) -> array:
    if ttype == GGML_TYPE_F32:
        return f32_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_F16:
        return f16_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_Q8_0:
        return q8_0_bytes_to_f32_array(raw, n_elems)
    if ttype == GGML_TYPE_BF16:
        return bf16_bytes_to_f32_array(raw, n_elems)
    raise ValueError(f"Unsupported GGML tensor type {ttype} (expected F32=0, F16=1, Q8_0=8, or BF16=30)")


# ---------------------------------------------------------------------------
# GGUF v2/v3 Reader & v3 Writer
# ---------------------------------------------------------------------------

def _strip_weight_suffix(s: str) -> str:
    return s[:-7] if s.endswith(".weight") else s


def _canonical_target_for_base(base: str) -> Tuple[int, str, str]:
    """Return ``(layer_idx, suffix, canonical_target)`` matching ``mix_gguf_lora.hpp``."""
    if base == "output.weight":
        return -1, "", "lm_head"
    if base.startswith("blk."):
        rest = base[4:]
        dot = rest.find(".")
        if dot > 0 and rest[:dot].isdigit():
            layer_idx = int(rest[:dot])
            suffix = rest[dot + 1:]
            canon_map = {
                "attn_q.weight": "attn_q",
                "attn_k.weight": "attn_k",
                "attn_v.weight": "attn_v",
                "attn_qkv.weight": "gdn_qkv",
                "attn_gate.weight": "gdn_z",
                "attn_qkv_gate.weight": "attn_qkv_gate",
                "attn_output.weight": "attn_out",
                "ssm_out.weight": "attn_out",
                "ffn_gate_shexp.weight": "sh_gate",
                "ffn_up_shexp.weight": "sh_up",
                "ffn_down_shexp.weight": "sh_down",
                "ffn_down_exps.weight": "moe_down",
            }
            return layer_idx, suffix, canon_map.get(suffix, "")
    return -1, "", ""


def _resolve_pair_alpha(
    alpha_default: float,
    alpha_overrides: Dict[str, float],
    base: str,
) -> float:
    """Resolve per-tensor alpha override using the exact precedence in ``mix_gguf_lora.hpp``."""
    if not alpha_overrides:
        return alpha_default

    base_nw = _strip_weight_suffix(base)
    candidates = [f"{base}.alpha"]
    if base_nw != base:
        candidates.append(f"{base_nw}.alpha")
    candidates.append(f"adapter.lora.alpha.{base}")
    if base_nw != base:
        candidates.append(f"adapter.lora.alpha.{base_nw}")

    layer_idx, suffix, canonical = _canonical_target_for_base(base)
    if layer_idx >= 0 and canonical:
        candidates.append(f"blk.{layer_idx}.{canonical}.alpha")
    if suffix:
        suffix_nw = _strip_weight_suffix(suffix)
        candidates.append(f"adapter.lora.alpha.{suffix}")
        if suffix_nw != suffix:
            candidates.append(f"adapter.lora.alpha.{suffix_nw}")
    if canonical:
        candidates.append(f"adapter.lora.alpha.{canonical}")

    for key in candidates:
        if key in alpha_overrides:
            return alpha_overrides[key]
    return alpha_default


def compute_effective_scale(alpha: float, rank: int, weight: float) -> float:
    """Compute effective LoRA multiplier matching ``GgufLoraHost::compute_effective_scale``."""
    if rank <= 0:
        return 0.0
    return (weight * alpha / float(rank)) if alpha > 0.0 else weight


def read_gguf_lora(path: str) -> Dict[str, Any]:
    """Read a GGUF v2/v3 LoRA file including metadata and decoded float32 tensor pairs."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"GGUF LoRA file not found: {path}")

    with open(path, "rb") as fp:
        magic = _read_exact(fp, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"Not a GGUF file: {path!r} (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", _read_exact(fp, 20))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version} in {path!r} (expected 2 or 3)")

        metadata: Dict[str, Any] = {}
        alpha_overrides: Dict[str, float] = {}
        for _ in range(n_kv):
            key = _read_gguf_str(fp)
            vtype = struct.unpack("<I", _read_exact(fp, 4))[0]
            val = _read_gguf_value(fp, vtype)
            metadata[key] = val
            if (key.endswith(".alpha") or key.startswith("adapter.lora.alpha.")) and isinstance(val, (int, float)):
                fval = float(val)
                if not math.isfinite(fval):
                    raise ValueError(f"Non-finite alpha override for {key!r} in {path!r}")
                alpha_overrides[key] = fval

        alignment = int(metadata.get("general.alignment", GGUF_DEFAULT_ALIGNMENT))
        if alignment <= 0:
            alignment = GGUF_DEFAULT_ALIGNMENT

        alpha_raw = metadata.get("adapter.lora.alpha", 0.0)
        alpha_default = float(alpha_raw) if isinstance(alpha_raw, (int, float)) else 0.0
        if not math.isfinite(alpha_default):
            raise ValueError(f"Non-finite adapter.lora.alpha in {path!r}")

        tensor_infos: List[Dict[str, Any]] = []
        for _ in range(n_tensors):
            name = _read_gguf_str(fp)
            ndim = struct.unpack("<I", _read_exact(fp, 4))[0]
            dims = list(struct.unpack(f"<{ndim}Q", _read_exact(fp, ndim * 8))) if ndim > 0 else []
            ttype, offset = struct.unpack("<IQ", _read_exact(fp, 12))
            tensor_infos.append({
                "name": name,
                "ndim": ndim,
                "dims": dims,
                "ttype": ttype,
                "offset": offset,
            })

        data_base = _align_up(fp.tell(), alignment)

        pairs_raw: Dict[str, Dict[str, Any]] = {}
        non_lora_tensors: List[str] = []

        for ti in tensor_infos:
            name = ti["name"]
            if name.endswith(".lora_a"):
                base = name[:-7]
                role = "a"
            elif name.endswith(".lora_b"):
                base = name[:-7]
                role = "b"
            else:
                non_lora_tensors.append(name)
                continue

            dims = ti["dims"]
            if len(dims) not in (2, 3):
                raise ValueError(f"Unsupported tensor ndim={len(dims)} for {name!r} in {path!r}")

            n_elems = 1
            for d in dims:
                n_elems *= d
            byte_size = ggml_tensor_byte_size(ti["ttype"], n_elems)
            fp.seek(data_base + ti["offset"])
            raw = _read_exact(fp, byte_size)
            data_f32 = decode_ggml_tensor_f32(raw, ti["ttype"], n_elems)

            slot = pairs_raw.setdefault(base, {"base": base, "a": None, "b": None})
            slot[role] = {
                "name": name,
                "dims": dims,
                "ttype": ti["ttype"],
                "data": data_f32,
            }

    pairs: Dict[str, Dict[str, Any]] = {}
    for base, entry in pairs_raw.items():
        ta = entry["a"]
        tb = entry["b"]
        if ta is None or tb is None:
            raise ValueError(
                f"Incomplete LoRA pair for {base!r} in {path!r} "
                f"(missing {'lora_a' if ta is None else 'lora_b'})"
            )
        dims_a = ta["dims"]
        dims_b = tb["dims"]
        if len(dims_a) != len(dims_b):
            raise ValueError(f"Dimension count mismatch for {base!r}: A={dims_a}, B={dims_b}")
        k_in, r_a = int(dims_a[0]), int(dims_a[1])
        r_b, n_out = int(dims_b[0]), int(dims_b[1])
        if r_a != r_b or r_a <= 0:
            raise ValueError(f"Rank mismatch or invalid rank for {base!r}: A={r_a}, B={r_b}")
        n_exp = 0
        if len(dims_a) == 3:
            if dims_a[2] != dims_b[2] or dims_a[2] <= 0:
                raise ValueError(f"3D expert count mismatch for {base!r}: A={dims_a[2]}, B={dims_b[2]}")
            n_exp = int(dims_a[2])

        resolved_alpha = _resolve_pair_alpha(alpha_default, alpha_overrides, base)
        pairs[base] = {
            "base": base,
            "k_in": k_in,
            "n_out": n_out,
            "rank": r_a,
            "n_exp": n_exp,
            "alpha": resolved_alpha,
            "a": ta["data"],
            "b": tb["data"],
            "a_ttype": ta["ttype"],
            "b_ttype": tb["ttype"],
        }

    return {
        "path": path,
        "version": version,
        "alignment": alignment,
        "metadata": metadata,
        "alpha_default": alpha_default,
        "alpha_overrides": alpha_overrides,
        "pairs": pairs,
        "non_lora_tensors": non_lora_tensors,
    }


def write_gguf_v3(
    output_path: str,
    kv_entries: Sequence[Tuple[str, int, Any]],
    tensors: Sequence[Tuple[str, Sequence[int], int, bytes]],
    *,
    alignment: int = GGUF_DEFAULT_ALIGNMENT,
) -> int:
    """Write a GGUF v3 file with 32-byte aligned tensor payloads.

    Each item in ``tensors`` is ``(name, dims, ggml_type, raw_bytes)``.
    Returns total bytes written.
    """
    if alignment <= 0:
        raise ValueError(f"Alignment must be positive (got {alignment})")

    header = bytearray()
    header += GGUF_MAGIC
    header += struct.pack("<IQQ", GGUF_VERSION_3, len(tensors), len(kv_entries))

    for key, vtype, val in kv_entries:
        header += _pack_gguf_kv(key, vtype, val)

    rel_offset = 0
    tensor_offsets: List[int] = []
    for name, dims, ttype, raw_bytes in tensors:
        tensor_offsets.append(rel_offset)
        header += _pack_gguf_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", int(d))
        header += struct.pack("<IQ", int(ttype), rel_offset)
        rel_offset = _align_up(rel_offset + len(raw_bytes), alignment)

    data_base = _align_up(len(header), alignment)
    pad_header = data_base - len(header)
    if pad_header > 0:
        header += b"\x00" * pad_header

    out_path = Path(output_path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)

    total_written = 0
    with open(out_path, "wb") as fp:
        fp.write(header)
        total_written += len(header)
        for idx, (_name, _dims, _ttype, raw_bytes) in enumerate(tensors):
            expected_pos = data_base + tensor_offsets[idx]
            if total_written < expected_pos:
                pad = b"\x00" * (expected_pos - total_written)
                fp.write(pad)
                total_written += len(pad)
            fp.write(raw_bytes)
            total_written += len(raw_bytes)

    return total_written


# ---------------------------------------------------------------------------
# Subcommand: merge
# ---------------------------------------------------------------------------

def parse_lora_spec(raw: str) -> Tuple[str, float]:
    """Parse ``<path>`` or ``<path>@<weight>`` CLI argument."""
    text = raw.strip()
    if not text:
        raise ValueError("Empty LoRA specification")
    path = text
    weight = 1.0
    if "@" in text:
        cand_path, cand_weight = text.rsplit("@", 1)
        if cand_path.strip():
            try:
                parsed = float(cand_weight.strip())
                path = cand_path.strip()
                weight = parsed
            except ValueError:
                pass
    if not math.isfinite(weight):
        raise ValueError(f"LoRA weight must be finite for {path!r}: {weight!r}")
    return path, weight


def _split_fused_qkv_gate_pair(pair: Dict[str, Any], layer_idx: int) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split a fused ``blk.<L>.attn_qkv_gate.weight`` pair into ``attn_qkv`` + ``attn_gate``."""
    if pair["n_exp"] != 0:
        raise ValueError(f"Cannot split 3D attn_qkv_gate at layer {layer_idx}")
    if pair["n_out"] != QWEN4_GDN_QKV_GATE_ROWS:
        raise ValueError(
            f"blk.{layer_idx}.attn_qkv_gate.weight has n_out={pair['n_out']}, "
            f"expected {QWEN4_GDN_QKV_GATE_ROWS}"
        )
    rank = pair["rank"]
    qkv_elems = QWEN4_GDN_QKV_ROWS * rank
    b_data = pair["b"]
    qkv_pair = {
        "base": f"blk.{layer_idx}.attn_qkv.weight",
        "k_in": pair["k_in"],
        "n_out": QWEN4_GDN_QKV_ROWS,
        "rank": rank,
        "n_exp": 0,
        "alpha": pair["alpha"],
        "a": array("f", pair["a"]),
        "b": array("f", b_data[:qkv_elems]),
    }
    z_pair = {
        "base": f"blk.{layer_idx}.attn_gate.weight",
        "k_in": pair["k_in"],
        "n_out": QWEN4_GDN_Z_ROWS,
        "rank": rank,
        "n_exp": 0,
        "alpha": pair["alpha"],
        "a": array("f", pair["a"]),
        "b": array("f", b_data[qkv_elems:qkv_elems + QWEN4_GDN_Z_ROWS * rank]),
    }
    return qkv_pair, z_pair


def _reconcile_fused_qkv_gate(adapters: List[Dict[str, Any]]) -> List[int]:
    """If one adapter has fused ``attn_qkv_gate`` and another has separate ``attn_qkv``/``attn_gate``
    at the same layer, split the fused one so both merge cleanly without conflict."""
    fused_layers: set[int] = set()
    separate_layers: set[int] = set()
    for ad in adapters:
        for base in ad["pairs"]:
            layer_idx, suffix, _ = _canonical_target_for_base(base)
            if layer_idx < 0:
                continue
            if suffix == "attn_qkv_gate.weight":
                fused_layers.add(layer_idx)
            elif suffix in ("attn_qkv.weight", "attn_gate.weight"):
                separate_layers.add(layer_idx)

    conflict_layers = sorted(fused_layers & separate_layers)
    for il in conflict_layers:
        fused_key = f"blk.{il}.attn_qkv_gate.weight"
        for ad in adapters:
            if fused_key in ad["pairs"]:
                fused_pair = ad["pairs"].pop(fused_key)
                qkv_pair, z_pair = _split_fused_qkv_gate_pair(fused_pair, il)
                ad["pairs"][qkv_pair["base"]] = qkv_pair
                ad["pairs"][z_pair["base"]] = z_pair
    return conflict_layers


def merge_gguf_loras(
    specs: Sequence[str],
    output_path: str,
    *,
    architecture: Optional[str] = None,
) -> Dict[str, Any]:
    """Algebraically merge 2+ GGUF LoRA adapters into a single FP16 GGUF v3 LoRA."""
    if len(specs) < 2:
        raise ValueError(f"merge requires at least 2 input LoRA adapters (got {len(specs)})")

    parsed_specs = [parse_lora_spec(s) for s in specs]
    adapters: List[Dict[str, Any]] = []
    for path, weight in parsed_specs:
        loaded = read_gguf_lora(path)
        loaded["weight"] = weight
        adapters.append(loaded)

    split_conflict_layers = _reconcile_fused_qkv_gate(adapters)

    # Determine output architecture metadata
    out_arch = architecture
    if not out_arch:
        for ad in adapters:
            arch = ad["metadata"].get("general.architecture")
            if isinstance(arch, str) and arch.strip():
                out_arch = arch.strip()
                break
    if not out_arch:
        out_arch = "qwen4moe"

    all_bases = sorted({base for ad in adapters for base in ad["pairs"]})
    if not all_bases:
        raise ValueError("No LoRA tensor pairs found across input adapters")

    merged_tensors: List[Tuple[str, List[int], int, bytes]] = []
    merged_ranks: Dict[str, int] = {}
    pair_summaries: Dict[str, Dict[str, Any]] = {}

    for base in all_bases:
        contributors = [
            (ad["pairs"][base], ad["weight"], ad["path"])
            for ad in adapters
            if base in ad["pairs"]
        ]
        ref = contributors[0][0]
        k_in = ref["k_in"]
        n_out = ref["n_out"]
        n_exp = ref["n_exp"]

        for pair, _w, src_path in contributors[1:]:
            if (pair["k_in"], pair["n_out"], pair["n_exp"]) != (k_in, n_out, n_exp):
                raise ValueError(
                    f"Shape mismatch for {base!r} in {src_path!r}: "
                    f"got ({pair['k_in']}, {pair['n_out']}, {pair['n_exp']}), "
                    f"expected ({k_in}, {n_out}, {n_exp})"
                )

        r_merged = sum(pair["rank"] for pair, _w, _p in contributors)
        eff_scales = [
            compute_effective_scale(pair["alpha"], pair["rank"], weight)
            for pair, weight, _p in contributors
        ]

        # Build A_merged:
        #   2D: row-major (r_merged, k_in) -> GGUF dims [k_in, r_merged]
        #   3D: row-major (n_exp, r_merged, k_in) -> GGUF dims [k_in, r_merged, n_exp]
        a_merged = array("f")
        if n_exp == 0:
            for pair, _w, _p in contributors:
                a_merged.extend(pair["a"])
            dims_a = [k_in, r_merged]
        else:
            for e in range(n_exp):
                for pair, _w, _p in contributors:
                    stride = pair["rank"] * k_in
                    start = e * stride
                    a_merged.extend(pair["a"][start:start + stride])
            dims_a = [k_in, r_merged, n_exp]

        # Build B_merged with effective scale s_i folded cleanly into B_i:
        #   2D: row-major (n_out, r_merged) -> GGUF dims [r_merged, n_out]
        #   3D: row-major (n_exp, n_out, r_merged) -> GGUF dims [r_merged, n_out, n_exp]
        b_merged = array("f")
        if n_exp == 0:
            for o in range(n_out):
                for (pair, _w, _p), scale_i in zip(contributors, eff_scales):
                    r_i = pair["rank"]
                    start = o * r_i
                    row = pair["b"][start:start + r_i]
                    if scale_i == 1.0:
                        b_merged.extend(row)
                    else:
                        b_merged.extend(v * scale_i for v in row)
            dims_b = [r_merged, n_out]
        else:
            for e in range(n_exp):
                for o in range(n_out):
                    for (pair, _w, _p), scale_i in zip(contributors, eff_scales):
                        r_i = pair["rank"]
                        start = (e * n_out + o) * r_i
                        row = pair["b"][start:start + r_i]
                        if scale_i == 1.0:
                            b_merged.extend(row)
                        else:
                            b_merged.extend(v * scale_i for v in row)
            dims_b = [r_merged, n_out, n_exp]

        merged_tensors.append((f"{base}.lora_a", dims_a, GGML_TYPE_F16, f32_to_f16_bytes(a_merged)))
        merged_tensors.append((f"{base}.lora_b", dims_b, GGML_TYPE_F16, f32_to_f16_bytes(b_merged)))
        merged_ranks[base] = r_merged
        pair_summaries[base] = {
            "k_in": k_in,
            "n_out": n_out,
            "n_exp": n_exp,
            "rank": r_merged,
            "source_count": len(contributors),
            "effective_alpha": float(r_merged),
        }

    unique_ranks = sorted(set(merged_ranks.values()))
    global_alpha = float(unique_ranks[0]) if len(unique_ranks) == 1 else float(max(unique_ranks))

    kv_entries: List[Tuple[str, int, Any]] = [
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", GGUF_TYPE_STRING, out_arch),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, global_alpha),
    ]

    per_tensor_alpha_overrides: Dict[str, float] = {}
    for base in all_bases:
        r_m = float(merged_ranks[base])
        if r_m != global_alpha:
            key = f"{base}.alpha"
            kv_entries.append((key, GGUF_TYPE_FLOAT32, r_m))
            per_tensor_alpha_overrides[key] = r_m

    bytes_written = write_gguf_v3(output_path, kv_entries, merged_tensors, alignment=GGUF_DEFAULT_ALIGNMENT)

    return {
        "command": "merge",
        "output_path": output_path,
        "bytes_written": bytes_written,
        "architecture": out_arch,
        "alignment": GGUF_DEFAULT_ALIGNMENT,
        "adapter_lora_alpha": global_alpha,
        "per_tensor_alpha_overrides": per_tensor_alpha_overrides,
        "input_count": len(adapters),
        "inputs": [{"path": p, "weight": w} for p, w in parsed_specs],
        "pair_count": len(all_bases),
        "tensor_count": len(merged_tensors),
        "ranks": unique_ranks,
        "split_conflict_layers": split_conflict_layers,
        "pairs": pair_summaries,
    }


# ---------------------------------------------------------------------------
# Subcommand: from-safetensors
# ---------------------------------------------------------------------------

def map_hf_peft_key_to_gguf(key: str) -> Optional[Tuple[str, str, str]]:
    """Map a HuggingFace Qwen3.5/Qwen4 PEFT safetensors key to ``(gguf_name, base, role)``.

    Returns ``None`` for unrecognized/unmapped keys.
    """
    m_lm = _HF_LM_HEAD_KEY_RE.match(key)
    if m_lm:
        role = "lora_a" if m_lm.group(1) == "A" else "lora_b"
        base = "output.weight"
        return f"{base}.{role}", base, role

    m_layer = _HF_LAYER_KEY_RE.match(key)
    if m_layer:
        layer_idx = int(m_layer.group(1))
        module_path = m_layer.group(2)
        role = "lora_a" if m_layer.group(3) == "A" else "lora_b"
        gguf_suffix = HF_LAYER_MODULE_TO_GGUF.get(module_path)
        if gguf_suffix is None:
            return None
        base = f"blk.{layer_idx}.{gguf_suffix}"
        return f"{base}.{role}", base, role

    return None


def read_safetensors_header(fp: BinaryIO) -> Tuple[int, Dict[str, Any]]:
    """Read a safetensors file header and return ``(data_base_offset, header_dict)``."""
    fp.seek(0)
    header_len = struct.unpack("<Q", _read_exact(fp, 8))[0]
    if header_len == 0 or header_len > 256 * 1024 * 1024:
        raise ValueError(f"Invalid safetensors header length: {header_len}")
    header_bytes = _read_exact(fp, header_len)
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ValueError("Safetensors header must be a JSON object")
    return 8 + header_len, header


def _safetensors_raw_to_f16_bytes(raw: bytes, dtype: str, n_elems: int) -> bytes:
    if dtype == "F16":
        expected = n_elems * 2
        if len(raw) != expected:
            raise ValueError(f"Safetensors F16 length mismatch: expected {expected}, got {len(raw)}")
        return raw
    if dtype == "BF16":
        return f32_to_f16_bytes(bf16_bytes_to_f32_array(raw, n_elems))
    if dtype == "F32":
        return f32_to_f16_bytes(f32_bytes_to_f32_array(raw, n_elems))
    raise ValueError(f"Unsupported safetensors dtype {dtype!r} (expected F16, BF16, or F32)")


def convert_safetensors_to_gguf(
    *,
    output_path: str,
    adapter_dir: Optional[str] = None,
    safetensors_path: Optional[str] = None,
    config_path: Optional[str] = None,
    architecture: str = "qwen4moe",
    alpha_override: Optional[float] = None,
    strict: bool = False,
) -> Dict[str, Any]:
    """Convert HuggingFace PEFT safetensors + adapter_config.json to FP16 GGUF v3 LoRA."""
    if adapter_dir:
        base_dir = Path(adapter_dir)
        if not safetensors_path:
            safetensors_path = str(base_dir / "adapter_model.safetensors")
        if not config_path:
            config_path = str(base_dir / "adapter_config.json")

    if not safetensors_path:
        raise ValueError("Provide an adapter directory or --safetensors path")
    if not os.path.isfile(safetensors_path):
        raise FileNotFoundError(f"Safetensors file not found: {safetensors_path}")

    config: Dict[str, Any] = {}
    if config_path:
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"adapter_config.json not found: {config_path}")
        with open(config_path, "r", encoding="utf-8") as cf:
            config = json.load(cf)

    if alpha_override is not None:
        lora_alpha = float(alpha_override)
    elif "lora_alpha" in config:
        lora_alpha = float(config["lora_alpha"])
        if config.get("use_rslora") and config.get("r"):
            # Convert rsLoRA scaling (alpha / sqrt(r)) to equivalent standard (alpha_eff / r)
            lora_alpha = lora_alpha * math.sqrt(float(config["r"]))
    elif "r" in config:
        lora_alpha = float(config["r"])
    else:
        raise ValueError("Could not determine lora_alpha (missing adapter_config.json 'lora_alpha' and --alpha)")

    if not math.isfinite(lora_alpha):
        raise ValueError(f"Non-finite lora_alpha: {lora_alpha!r}")

    mapped_pairs: Dict[str, Dict[str, Any]] = {}
    skipped_keys: List[str] = []
    source_dtypes: Dict[str, int] = {}

    with open(safetensors_path, "rb") as fp:
        data_base, header = read_safetensors_header(fp)
        for key in sorted(header.keys()):
            if key == "__metadata__":
                continue
            meta = header[key]
            mapped = map_hf_peft_key_to_gguf(key)
            if mapped is None:
                if strict:
                    raise ValueError(f"Unmapped HuggingFace PEFT key: {key!r}")
                skipped_keys.append(key)
                continue

            gguf_name, base, role = mapped
            dtype = str(meta["dtype"]).upper()
            shape = [int(d) for d in meta["shape"]]
            start, end = [int(x) for x in meta["data_offsets"]]
            if len(shape) not in (2, 3):
                raise ValueError(f"Unsupported tensor shape {shape} for {key!r}")
            n_elems = 1
            for d in shape:
                n_elems *= d

            fp.seek(data_base + start)
            raw = _read_exact(fp, end - start)
            f16_bytes = _safetensors_raw_to_f16_bytes(raw, dtype, n_elems)
            source_dtypes[dtype] = source_dtypes.get(dtype, 0) + 1

            # PyTorch row-major [rank, in_dim] -> GGUF dims [in_dim, rank]
            # PyTorch row-major [out_dim, rank] -> GGUF dims [rank, out_dim]
            # (Memory layout is identical because GGML ne[0] is the contiguous innermost axis.)
            gguf_dims = list(reversed(shape))

            slot = mapped_pairs.setdefault(base, {"a": None, "b": None})
            slot["a" if role == "lora_a" else "b"] = (gguf_name, gguf_dims, f16_bytes)

    if not mapped_pairs:
        raise ValueError(f"No supported Qwen3.5/Qwen4 LoRA tensors found in {safetensors_path!r}")

    output_tensors: List[Tuple[str, List[int], int, bytes]] = []
    ranks_seen: set[int] = set()
    for base in sorted(mapped_pairs.keys()):
        slot = mapped_pairs[base]
        if slot["a"] is None or slot["b"] is None:
            raise ValueError(
                f"Incomplete LoRA pair for {base!r} (missing {'lora_a' if slot['a'] is None else 'lora_b'})"
            )
        name_a, dims_a, bytes_a = slot["a"]
        name_b, dims_b, bytes_b = slot["b"]
        if len(dims_a) != len(dims_b):
            raise ValueError(f"Dimension count mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
        if dims_a[1] != dims_b[0] or dims_a[1] <= 0:
            raise ValueError(f"Rank mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
        if len(dims_a) == 3 and (dims_a[2] != dims_b[2] or dims_a[2] <= 0):
            raise ValueError(f"3D expert count mismatch for {base!r}: A dims={dims_a}, B dims={dims_b}")
        ranks_seen.add(dims_a[1])
        output_tensors.append((name_a, dims_a, GGML_TYPE_F16, bytes_a))
        output_tensors.append((name_b, dims_b, GGML_TYPE_F16, bytes_b))

    kv_entries: List[Tuple[str, int, Any]] = [
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", GGUF_TYPE_STRING, architecture),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, lora_alpha),
    ]

    # Optional per-module alpha_pattern from PEFT adapter_config.json
    alpha_pattern = config.get("alpha_pattern")
    if isinstance(alpha_pattern, dict):
        for pat_key, pat_val in sorted(alpha_pattern.items()):
            if not isinstance(pat_val, (int, float)) or not math.isfinite(float(pat_val)):
                continue
            for base in sorted(mapped_pairs.keys()):
                if pat_key in base:
                    kv_entries.append((f"{base}.alpha", GGUF_TYPE_FLOAT32, float(pat_val)))

    bytes_written = write_gguf_v3(output_path, kv_entries, output_tensors, alignment=GGUF_DEFAULT_ALIGNMENT)

    return {
        "command": "from-safetensors",
        "safetensors_path": safetensors_path,
        "config_path": config_path,
        "output_path": output_path,
        "bytes_written": bytes_written,
        "architecture": architecture,
        "alignment": GGUF_DEFAULT_ALIGNMENT,
        "adapter_lora_alpha": lora_alpha,
        "pair_count": len(mapped_pairs),
        "tensor_count": len(output_tensors),
        "ranks": sorted(ranks_seen),
        "source_dtypes": dict(sorted(source_dtypes.items())),
        "skipped_keys": skipped_keys,
    }


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mix_lora_merge.py",
        description="Merge GGUF LoRAs algebraically or convert HF PEFT safetensors to GGUF v3 FP16.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_merge = sub.add_parser(
        "merge",
        help="Algebraically merge 2+ GGUF LoRA adapters into a single FP16 GGUF v3 LoRA.",
    )
    p_merge.add_argument(
        "inputs",
        nargs="+",
        metavar="lora[@weight]",
        help="2+ input GGUF LoRA paths with optional @weight suffix (e.g. a.gguf@1.0 b.gguf@0.8)",
    )
    p_merge.add_argument("-o", "--output", required=True, help="Output FP16 GGUF v3 path")
    p_merge.add_argument(
        "--architecture",
        default=None,
        help="Override general.architecture metadata (default: inherited from first input or qwen4moe)",
    )
    p_merge.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")

    p_st = sub.add_parser(
        "from-safetensors",
        help="Convert a HuggingFace PEFT safetensors LoRA adapter into a strata-mix FP16 GGUF v3 LoRA.",
    )
    p_st.add_argument(
        "adapter_dir",
        nargs="?",
        default=None,
        help="Directory containing adapter_config.json and adapter_model.safetensors",
    )
    p_st.add_argument("--safetensors", default=None, help="Explicit path to adapter_model.safetensors")
    p_st.add_argument("--config", default=None, help="Explicit path to adapter_config.json")
    p_st.add_argument("-o", "--output", required=True, help="Output FP16 GGUF v3 path")
    p_st.add_argument(
        "--architecture",
        default="qwen4moe",
        help="general.architecture metadata value (default: qwen4moe)",
    )
    p_st.add_argument("--alpha", type=float, default=None, help="Override adapter.lora.alpha")
    p_st.add_argument(
        "--strict",
        action="store_true",
        help="Fail if any unmapped safetensors keys are encountered",
    )
    p_st.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON summary")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "merge":
            result = merge_gguf_loras(
                args.inputs,
                args.output,
                architecture=args.architecture,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"Merged {result['input_count']} LoRAs -> {result['output_path']} "
                    f"({result['pair_count']} pairs, ranks={result['ranks']}, "
                    f"alpha={result['adapter_lora_alpha']:g}, {result['bytes_written']} bytes)"
                )
            return 0

        if args.command == "from-safetensors":
            result = convert_safetensors_to_gguf(
                output_path=args.output,
                adapter_dir=args.adapter_dir,
                safetensors_path=args.safetensors,
                config_path=args.config,
                architecture=args.architecture,
                alpha_override=args.alpha,
                strict=args.strict,
            )
            if args.as_json:
                print(json.dumps(result, indent=2))
            else:
                print(
                    f"Converted {result['safetensors_path']} -> {result['output_path']} "
                    f"({result['pair_count']} pairs, ranks={result['ranks']}, "
                    f"alpha={result['adapter_lora_alpha']:g}, {result['bytes_written']} bytes)"
                )
            return 0
    except (FileNotFoundError, ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
