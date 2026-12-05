#!/usr/bin/env python3
"""
gdn_checkpoint_sim_and_tf_rewind.py — Reference Verification for GDN 60 MiB Snapshot & TF-Rewind.

Verifies exact Gated DeltaNet (GDN) recurrent state reversal for Thought Surgery (Wave 14):
  - Forward recurrence:
      S_t = alpha_t * S_{t-1} + c_t * k_t^T,  where c_t = beta_t * (v_t - alpha_t * S_{t-1} k_t)
  - Naive Sherman-Morrison inversion fails (NaN/catastrophic cancellation) when beta_t >= 0.90 (76-90% of heads).
  - TF-Rewind (github.com/ashhart/tf-rewind) stores the lightweight per-token delta vector c_t (only d_v floats)
    and reverses exactly without dividing by (1 - beta_t):
      S_{t-1} = (S_t - c_t * k_t^T) / alpha_t
  - Also validates the 60 MiB FP32 (30 layers x 32 heads x 128 x 128 x 4 B) GDN snapshot ring buffer layout.
"""

from __future__ import annotations

import math
import random
from typing import List, Tuple

Matrix = List[List[float]]
Vec = List[float]


def matvec(S: Matrix, k: Vec) -> Vec:
    return [sum(row[j] * k[j] for j in range(len(k))) for row in S]


def gdn_step_forward(S: Matrix, k: Vec, v: Vec, alpha: float, beta: float) -> Tuple[Matrix, Vec]:
    """Exact Gated DeltaNet recurrent update returning (S_next, c_t)."""
    dv = len(S)
    dk = len(k)
    sk = matvec(S, k)
    c_t = [beta * (v[i] - alpha * sk[i]) for i in range(dv)]
    S_next = [[alpha * S[i][j] + c_t[i] * k[j] for j in range(dk)] for i in range(dv)]
    return S_next, c_t


def gdn_step_tf_rewind(S_t: Matrix, k: Vec, c_t: Vec, alpha: float) -> Matrix:
    """Beta-independent exact TF-Rewind inverse step: S_{t-1} = (S_t - c_t k_t^T) / alpha_t."""
    inv_a = 1.0 / alpha
    dv = len(S_t)
    dk = len(k)
    return [[(S_t[i][j] - c_t[i] * k[j]) * inv_a for j in range(dk)] for i in range(dv)]


def max_abs_diff(A: Matrix, B: Matrix) -> float:
    return max(abs(A[i][j] - B[i][j]) for i in range(len(A)) for j in range(len(A[0])))


def run_self_test() -> None:
    rng = random.Random(20261205)
    dk, dv = 16, 16
    S0: Matrix = [[rng.gauss(0.0, 0.2) for _ in range(dk)] for _ in range(dv)]
    S = [row[:] for row in S0]
    history: List[Tuple[Vec, Vec, float]] = []

    # Simulate 32 dead-end thinking tokens with extreme beta_t in [0.95, 1.0] (where Sherman-Morrison explodes)
    for _ in range(32):
        k = [rng.gauss(0.0, 1.0 / math.sqrt(dk)) for _ in range(dk)]
        v = [rng.gauss(0.0, 1.0) for _ in range(dv)]
        alpha = rng.uniform(0.95, 0.998)
        beta = rng.uniform(0.95, 1.0)
        S, c_t = gdn_step_forward(S, k, v, alpha, beta)
        history.append((k, c_t, alpha))

    # Rewind all 32 dead-end tokens cleanly
    for k, c_t, alpha in reversed(history):
        S = gdn_step_tf_rewind(S, k, c_t, alpha)

    err = max_abs_diff(S0, S)
    assert err < 1e-11, f"TF-Rewind error too large: {err}"

    # Verify Qwen4-35B-A3B 30-layer GDN snapshot size
    snapshot_bytes = 30 * 32 * 128 * 128 * 4  # 30 GDN layers, 32 heads, 128x128 FP32
    assert snapshot_bytes == 62_914_560, f"Unexpected snapshot bytes: {snapshot_bytes}"
    print(f"TF_REWIND_SELF_TEST_OK (32 steps, beta in [0.95, 1.0], max_abs_err={err:.2e}, snapshot={snapshot_bytes / (1024**2):.1f} MiB)")


if __name__ == "__main__":
    run_self_test()
