#!/usr/bin/env python3
"""Day-0 GGUF header inspector, Zero-Spill VRAM planner, and Strata config generator for Qwen4-27B on RX 7800 XT (gfx1101)."""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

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

SCALAR_FMT = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_FLOAT32: "<f",
    GGUF_TYPE_BOOL: "<?",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
    GGUF_TYPE_FLOAT64: "<d",
}

GGML_TYPE_FP8_E4M3 = 38
GGML_TYPE_FP8_E5M2 = 39
SAFE_HIP_CAP_GIB = 14.50
USABLE_RAM_GIB = 25.50
GDN_STATE_27B_GIB = 0.146
RUNTIME_SCRATCH_GIB = 0.700

KV_BYTES_PER_TOK_HEAD_D256 = {
    "int8": 544.0,
    "q8_0": 544.0,
    "k8v4": 416.0,
    "q4_0": 288.0,
    "octave_k3v3_compact": 196.0,
}

SPEC_OVERHEAD_GIB = {
    "none": 0.0,
    "mtp": 0.55,
    "dflash2": 0.92,
}


def _read_str(buf: memoryview, off: int) -> tuple[str, int]:
    (n,) = struct.unpack_from("<Q", buf, off)
    off += 8
    s = bytes(buf[off : off + n]).decode("utf-8", errors="replace")
    return s, off + n


def _read_val(buf: memoryview, off: int, vtype: int) -> tuple[Any, int]:
    if vtype == GGUF_TYPE_STRING:
        return _read_str(buf, off)
    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        items = []
        if elem_type in SCALAR_FMT:
            sz = struct.calcsize(SCALAR_FMT[elem_type])
            if count <= 64:
                for _ in range(count):
                    (v,) = struct.unpack_from(SCALAR_FMT[elem_type], buf, off)
                    items.append(v)
                    off += sz
            else:
                off += sz * count
        elif elem_type == GGUF_TYPE_STRING:
            for i in range(count):
                s, off = _read_str(buf, off)
                if i < 16:
                    items.append(s)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {elem_type}")
        return items, off
    if vtype in SCALAR_FMT:
        fmt = SCALAR_FMT[vtype]
        (v,) = struct.unpack_from(fmt, buf, off)
        return v, off + struct.calcsize(fmt)
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def inspect_gguf_header(path: Path, max_header_bytes: int = 16 * 1024 * 1024) -> dict[str, Any]:
    raw = path.read_bytes()[:max_header_bytes]
    buf = memoryview(raw)
    if len(buf) < 24 or bytes(buf[:4]) != b"GGUF":
        raise ValueError(f"{path}: invalid GGUF magic")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    off = 24
    kv: dict[str, Any] = {}
    for _ in range(n_kv):
        key, off = _read_str(buf, off)
        (vtype,) = struct.unpack_from("<I", buf, off)
        off += 4
        val, off = _read_val(buf, off, vtype)
        kv[key] = val

    tensors: list[dict[str, Any]] = []
    for _ in range(n_tensors):
        if off >= len(buf):
            break
        name, off = _read_str(buf, off)
        (n_dims,) = struct.unpack_from("<I", buf, off)
        off += 4
        dims = list(struct.unpack_from(f"<{n_dims}Q", buf, off))
        off += 8 * n_dims
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensors.append({"name": name, "dims": dims, "type": ttype, "offset": toff})

    arch = str(kv.get("general.architecture", "unknown"))
    def get_int(suffix: str, default: int = 0) -> int:
        for k in (f"{arch}.{suffix}", f"qwen4exp.{suffix}", f"qwen4.{suffix}", f"qwen35.{suffix}"):
            if k in kv and isinstance(kv[k], (int, float)):
                return int(kv[k])
        return default

    block_count = get_int("block_count", 64)
    n_embd = get_int("embedding_length", 5120)
    n_ff = get_int("feed_forward_length", 14336)
    n_expert = get_int("expert_count", 0)
    fa_interval = get_int("full_attention_interval", 4)
    n_head = get_int("attention.head_count", 24)
    n_kv_head = get_int("attention.head_count_kv", 4)
    head_dim = get_int("attention.key_length", 256)
    ssm_state = get_int("ssm.state_size", 128)
    idx_heads = get_int("attention.indexer.head_count", 0)
    hc_count = get_int("hyper_connection.count", 0)
    nextn = get_int("nextn_predict_layers", 0)

    has_fp8 = any(t["type"] in (GGML_TYPE_FP8_E4M3, GGML_TYPE_FP8_E5M2) for t in tensors)
    has_attn_output_gate = False
    low_bit_gate_warnings: list[str] = []
    has_mtp_tensor = nextn > 0
    for t in tensors:
        nm = t["name"]
        if nm.startswith(f"blk.{block_count}.") or "nextn" in nm:
            has_mtp_tensor = True
        if nm.endswith("attn_q.weight") and len(t["dims"]) >= 2:
            if max(t["dims"]) >= 2 * n_head * head_dim:
                has_attn_output_gate = True
                if t["type"] in (2, 3, 16, 17, 18, 19, 21, 22):
                    low_bit_gate_warnings.append(f"{nm} (type={t['type']}) has fused attn_output_gate quantized < Q8_0")
        if ("hc_down" in nm or "hc_up" in nm) and t["type"] in (2, 3, 16, 17, 18, 19, 21, 22):
            low_bit_gate_warnings.append(f"{nm} (type={t['type']}) quantized < Q8_0")

    if n_expert > 0:
        arch_mode = "MOE_NOT_27B_DENSE"
    elif fa_interval <= 1 or ssm_state == 0:
        arch_mode = "PURE_DENSE_FULL"
    elif idx_heads > 0:
        arch_mode = "HYBRID_GDN_QSA"
    else:
        arch_mode = "HYBRID_GDN_FULL"

    warnings: list[str] = []
    if has_fp8:
        warnings.append("FP8_REJECTED_ON_GFX1101: RDNA3 lacks native FP8 WMMA; use IQ3_S / IQ4_XS / Q8_0")
    if n_embd != 5120:
        warnings.append(f"UNEXPECTED_N_EMBD: got {n_embd}, expected 5120 for Qwen4-27B")
    warnings.extend(low_bit_gate_warnings)

    return {
        "gguf_version": version,
        "arch": arch,
        "arch_mode": arch_mode,
        "block_count": block_count,
        "embedding_length": n_embd,
        "feed_forward_length": n_ff,
        "expert_count": n_expert,
        "full_attention_interval": fa_interval,
        "head_count": n_head,
        "head_count_kv": n_kv_head,
        "head_dim": head_dim,
        "ssm_state_size": ssm_state,
        "indexer_head_count": idx_heads,
        "hc_count": hc_count,
        "has_attn_output_gate": has_attn_output_gate,
        "has_mtp": has_mtp_tensor,
        "has_fp8": has_fp8,
        "tensor_count": len(tensors),
        "warnings": warnings,
    }


def plan_qwen4_27b_vram(
    weights_gib: float,
    ctx: int,
    kv_format: str = "auto",
    arch_mode: str = "HYBRID_GDN_QSA",
    spec_mode: str = "none",
    with_plamo_sidecar: bool = False,
) -> dict[str, Any]:
    if spec_mode not in SPEC_OVERHEAD_GIB:
        raise ValueError(f"Unsupported spec_mode: {spec_mode}")
    kv_layers = 64 if arch_mode == "PURE_DENSE_FULL" else 16
    gdn_gib = 0.0 if arch_mode == "PURE_DENSE_FULL" else GDN_STATE_27B_GIB
    fixed_vram = gdn_gib + RUNTIME_SCRATCH_GIB + SPEC_OVERHEAD_GIB[spec_mode]

    def kv_gib(fmt: str) -> float:
        bpt = KV_BYTES_PER_TOK_HEAD_D256[fmt]
        return (ctx * kv_layers * 4 * bpt) / (1024.0 ** 3)

    selected_kv = kv_format
    if kv_format == "auto":
        for cand in ("int8", "k8v4", "q4_0", "octave_k3v3_compact"):
            if weights_gib + fixed_vram + kv_gib(cand) <= SAFE_HIP_CAP_GIB:
                selected_kv = cand
                break
        else:
            selected_kv = "octave_k3v3_compact"

    kv_size = kv_gib(selected_kv)
    plamo_ram = 2.20 if with_plamo_sidecar else 0.0
    total_all_vram = weights_gib + fixed_vram + kv_size

    if total_all_vram <= SAFE_HIP_CAP_GIB:
        mode = "100%_VRAM_ALL_RESIDENT"
        vram_used = total_all_vram
        ram_used = 1.50 + plamo_ram
    elif weights_gib + fixed_vram <= SAFE_HIP_CAP_GIB:
        mode = "WEIGHTS_IN_VRAM_PINNED_DDR5_KV"
        vram_used = weights_gib + fixed_vram
        ram_used = 1.50 + kv_size + plamo_ram
    else:
        mode = "PARTIAL_LAYER_SPLIT_DDR5_ZERO_SSD"
        vram_used = min(SAFE_HIP_CAP_GIB, 13.42)
        ram_used = 1.50 + (weights_gib + fixed_vram - vram_used) + kv_size + plamo_ram

    zero_ssd = (vram_used <= SAFE_HIP_CAP_GIB) and (ram_used <= USABLE_RAM_GIB)
    return {
        "arch_mode": arch_mode,
        "ctx": ctx,
        "kv_format": selected_kv,
        "spec_mode": spec_mode,
        "weights_gib": round(weights_gib, 3),
        "fixed_vram_gib": round(fixed_vram, 3),
        "kv_gib": round(kv_size, 3),
        "vram_used_gib": round(vram_used, 3),
        "ram_used_gib": round(ram_used, 3),
        "mode": mode,
        "zero_ssd_io_verified": zero_ssd,
        "recommended_env": {
            "HIP_VISIBLE_DEVICES": "0",
            "STRATA_V8_MULTIMODEL": "1",
            "STRATA_Q4_27B_DAY0": "1",
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Qwen4-27B Day-0 GGUF inspector & RX 7800 XT Zero-Spill planner")
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--weights-gib", type=float, default=10.96)
    ap.add_argument("--ctx", type=int, default=131072, choices=[32768, 65536, 131072, 262144])
    ap.add_argument("--kv", default="auto", choices=["auto", "int8", "k8v4", "q4_0", "octave_k3v3_compact"])
    ap.add_argument("--spec-mode", default="none", choices=["none", "mtp", "dflash2"])
    ap.add_argument("--with-plamo-sidecar", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    meta: dict[str, Any] = {"arch_mode": "HYBRID_GDN_QSA", "warnings": [], "has_fp8": False}
    weights_gib = args.weights_gib
    if args.gguf is not None:
        meta = inspect_gguf_header(args.gguf)
        weights_gib = args.gguf.stat().st_size / (1024.0 ** 3)

    plan = plan_qwen4_27b_vram(
        weights_gib=weights_gib,
        ctx=args.ctx,
        kv_format=args.kv,
        arch_mode=meta["arch_mode"] if meta["arch_mode"] != "MOE_NOT_27B_DENSE" else "HYBRID_GDN_QSA",
        spec_mode=args.spec_mode,
        with_plamo_sidecar=args.with_plamo_sidecar,
    )
    print(json.dumps({"meta": meta, "plan": plan}, indent=2, ensure_ascii=False))
    if args.verify_only:
        if meta.get("has_fp8") or not plan["zero_ssd_io_verified"] or plan["vram_used_gib"] > SAFE_HIP_CAP_GIB:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
