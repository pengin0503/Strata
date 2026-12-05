#!/usr/bin/env python3
"""
phase_z_rlvr_lora_config.py — Phase Z Offline RLVR (Dr. GRPO + DAPO + ShorterBetter SOL) Config Generator.

Generates the verified safe BF16 LoRA training configuration for Qwen4-35B-A3B (1x H200 / 2x H100, ~$45-$90):
  - Targets ONLY:
      * QSA:           self_attn.{q_proj, k_proj, v_proj, o_proj}
      * GDN:           linear_attn.{in_proj_qkv, in_proj_z, out_proj}
      * Shared Expert: mlp.shared_expert.{gate_proj, up_proj, down_proj}
  - Strictly FREEZES:
      * GDN decay/conv gates (in_proj_a, in_proj_b, conv1d),
      * MoE router & 256 routed experts,
      * 4-stream Hyper-Connection / GR parameters,
      * 20B PLE table & MTP heads.
  - Enforces BF16 LoRA (never 4-bit BnB QLoRA on MoE), `packing=False`, and `Dr. GRPO` (no std-div bias) +
    `DAPO Soft Overlong` penalty + `ShorterBetter SOL` reward shaping (target -40% to -50% thinking length).
  - Never merges directly into GGUF: exports BF16 merged checkpoint -> `<think>`-inclusive imatrix -> GGUF.

Usage:
  python tools/phase_z_rlvr_lora_config.py --out phase_z_qwen4_rlvr.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

SAFE_LORA_TARGETS: List[str] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z",
    "linear_attn.out_proj",
    "mlp.shared_expert.gate_proj",
    "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj",
]

FROZEN_FORBIDDEN_SUBSTRINGS: List[str] = [
    "in_proj_a",
    "in_proj_b",
    "conv1d",
    "mlp.gate",
    "mlp.experts",
    "per_layer_token_embd",
    "mtp",
    "hyper_conn",
]


def shorter_better_sol_reward(correct: bool, think_tokens: int, sample_optimal_len: int, max_len: int = 4096) -> float:
    """
    Combined RLVR reward:
      - Correctness binary outcome (Dr. GRPO)
      - ShorterBetter SOL length shaping around sample-optimal length (SOL)
      - DAPO Soft Overlong penalty approaching max_len
    """
    base = 1.0 if correct else 0.0
    if not correct:
        overlong = max(0.0, (think_tokens - int(0.85 * max_len)) / max(1, int(0.15 * max_len)))
        return base - 0.5 * min(1.0, overlong)
    excess = max(0, think_tokens - sample_optimal_len)
    sol_penalty = 0.25 * min(1.0, excess / max(1, sample_optimal_len))
    return max(0.2, base - sol_penalty)


def build_phase_z_config(base_model: str = "Qwen/Qwen4-35B-A3B") -> Dict[str, Any]:
    return {
        "schema_version": "qwen4-v7-phase-z-rlvr-1.0",
        "base_model": base_model,
        "precision": "bfloat16",
        "qlora_4bit_forbidden": True,
        "packing": False,
        "lora": {
            "r": 32,
            "lora_alpha": 64,
            "lora_dropout": 0.0,
            "target_modules": SAFE_LORA_TARGETS,
            "strictly_frozen_patterns": FROZEN_FORBIDDEN_SUBSTRINGS,
        },
        "optimizer": {
            "learning_rate": 1.5e-5,
            "lr_scheduler": "cosine",
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
        },
        "rlvr": {
            "algorithm": "dr_grpo_dapo_sol",
            "group_size": 8,
            "normalize_advantage_by_std": False,  # Dr. GRPO: removes length/difficulty bias
            "clip_eps_low": 0.20,
            "clip_eps_high": 0.28,                # DAPO Clip-Higher
            "soft_overlong_start_tokens": 3480,
            "max_completion_tokens": 4096,
            "target_thinking_compression": "40-50%",
        },
        "post_export_pipeline": [
            "1. Merge BF16 LoRA into BF16 base weights (never merge directly into quantized GGUF).",
            "2. Collect calibration imatrix INCLUDING `<think>` traces + Japanese + code samples.",
            "3. Re-quantize to UD-IQ4_XS / Strata Compact and apply `tools/patch_qwen4_ja_nozhleak.py`.",
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate Phase Z Qwen4-35B-A3B RLVR BF16 LoRA config")
    ap.add_argument("--base-model", default="Qwen/Qwen4-35B-A3B")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    cfg = build_phase_z_config(args.base_model)
    # Sanity invariant: no forbidden pattern in target_modules
    for t in cfg["lora"]["target_modules"]:
        for forb in FROZEN_FORBIDDEN_SUBSTRINGS:
            assert forb not in t, f"Forbidden target leaked into LoRA config: {t}"

    text = json.dumps(cfg, indent=2, ensure_ascii=False)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
        print(f"Wrote Phase Z RLVR config -> {args.out}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
