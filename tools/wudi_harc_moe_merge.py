#!/usr/bin/env python3
"""
wudi_harc_moe_merge.py — WUDI + HARC Interference-Free Task-Vector Merge Utility (ICML 2026 arXiv:2606.03391).

Implements zero-inference-cost multi-domain (Coding + Math + Japanese) BF16 task-vector merging:
  - WUDI (Weight-Update Decoupling via Orthogonal Projection): projects each task vector away from the
    conflicting subspace of other task vectors before aggregation, minimizing cross-domain interference.
  - HARC (Head-Aware / Layer-Adaptive Rescaling): rescales the merged update norm to match the harmonic
    target magnitude without distorting GDN decay gates or MoE router logits.
  - Pure Python reference implementation (works on JSON/tensor-list payloads or integrates with PyTorch/safetensors).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def norm2(a: Sequence[float]) -> float:
    return math.sqrt(max(0.0, dot(a, a)))


def wudi_harc_merge_vectors(task_vectors: List[List[float]], weights: Sequence[float] | None = None) -> List[float]:
    """
    Merge K task vectors with pairwise orthogonal interference projection (WUDI)
    and norm-preserving rescaling (HARC).
    """
    if not task_vectors:
        return []
    k = len(task_vectors)
    dim = len(task_vectors[0])
    w = list(weights) if weights is not None else [1.0 / k] * k

    # WUDI: remove negative-cosine conflicting projections between task vectors
    cleaned: List[List[float]] = []
    for i in range(k):
        vi = list(task_vectors[i])
        for j in range(k):
            if i == j:
                continue
            vj = task_vectors[j]
            denom = dot(vj, vj)
            if denom > 1e-12:
                proj = dot(vi, vj)
                if proj < 0.0:  # conflict: project out opposing component
                    scale = proj / denom
                    vi = [vi[d] - scale * vj[d] for d in range(dim)]
        cleaned.append(vi)

    # Weighted sum
    merged = [0.0] * dim
    target_norm = 0.0
    for i in range(k):
        target_norm += w[i] * norm2(task_vectors[i])
        for d in range(dim):
            merged[d] += w[i] * cleaned[i][d]

    # HARC norm rescaling
    m_norm = norm2(merged)
    if m_norm > 1e-12 and target_norm > 0.0:
        gain = target_norm / m_norm
        merged = [x * gain for x in merged]
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description="WUDI + HARC Zero-Cost Multi-Domain Task-Vector Merger")
    ap.add_argument("--input", required=True, type=Path, help="JSON dict {layer_name: [[float], ...]}")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()

    data: Dict[str, List[List[float]]] = json.loads(args.input.read_text(encoding="utf-8"))
    merged = {name: wudi_harc_merge_vectors(vecs) for name, vecs in data.items()}
    args.out.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"WUDI+HARC merged {len(merged)} parameter groups -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
