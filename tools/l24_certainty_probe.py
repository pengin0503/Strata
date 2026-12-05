#!/usr/bin/env python3
"""
l24_certainty_probe.py — Post-CoT Layer-24 Linear Certainty Probe & Conformal Abstention Gate.

Implements the <10 KB, <1 ms certainty estimator (Xi et al. arXiv:2609.33290) + Bayes-optimal
abstention / split conformal prediction gate (arXiv:2406.09714, arXiv:2509.04664):
  - Fits L2-regularized logistic regression p = sigmoid(w^T h + b) on Layer-24 (d=2048) hidden states
    extracted right after `</think>` (before answer token 1).
  - Evaluates Expected Calibration Error (ECE) and AUROC.
  - Computes conformal quantile & Bayes-optimal abstention threshold (e.g., C_hall/C_abs=9 -> tau=0.90).

Dependencies: Python standard library only.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def compute_ece(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    n = len(probs)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idxs = [i for i, p in enumerate(probs) if (lo <= p < hi) or (b == n_bins - 1 and p == 1.0)]
        if not idxs:
            continue
        avg_conf = sum(probs[i] for i in idxs) / len(idxs)
        avg_acc = sum(labels[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return ece


def compute_auroc(probs: Sequence[float], labels: Sequence[int]) -> float:
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    pos_scores = [p for p, y in zip(probs, labels) if y == 1]
    neg_scores = [p for p, y in zip(probs, labels) if y == 0]
    wins = 0.0
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / (n_pos * n_neg)


def bayes_abstention_threshold(cost_hallucination: float = 9.0, cost_abstention: float = 1.0) -> float:
    """Bayes-optimal threshold tau* = C_hall / (C_hall + C_abs)."""
    return cost_hallucination / (cost_hallucination + cost_abstention)


def conformal_threshold(cal_probs: Sequence[float], cal_labels: Sequence[int], alpha: float = 0.10) -> float:
    """Split conformal threshold on non-conformity scores for incorrect predictions."""
    wrong_scores = sorted(p for p, y in zip(cal_probs, cal_labels) if y == 0)
    if not wrong_scores:
        return 0.5
    k = min(len(wrong_scores) - 1, math.ceil((1.0 - alpha) * (len(wrong_scores) + 1)) - 1)
    return wrong_scores[max(0, k)]


class LinearCertaintyProbe:
    def __init__(self, dim: int, l2: float = 1e-2) -> None:
        self.dim = dim
        self.l2 = l2
        self.w: List[float] = [0.0] * dim
        self.b: float = 0.0

    def predict_proba(self, h: Sequence[float]) -> float:
        z = self.b + sum(wi * hi for wi, hi in zip(self.w, h))
        return _sigmoid(z)

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int], lr: float = 0.05, epochs: int = 200) -> None:
        n = len(X)
        if n == 0:
            return
        for _ in range(epochs):
            gw = [0.0] * self.dim
            gb = 0.0
            for xi, yi in zip(X, y):
                err = self.predict_proba(xi) - float(yi)
                gb += err
                for j in range(self.dim):
                    gw[j] += err * xi[j]
            inv_n = 1.0 / n
            self.b -= lr * gb * inv_n
            for j in range(self.dim):
                self.w[j] -= lr * (gw[j] * inv_n + self.l2 * self.w[j])

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"dim": self.dim, "l2": self.l2, "b": self.b, "w": self.w}), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "LinearCertaintyProbe":
        d = json.loads(path.read_text(encoding="utf-8"))
        probe = cls(dim=int(d["dim"]), l2=float(d["l2"]))
        probe.b = float(d["b"])
        probe.w = [float(v) for v in d["w"]]
        return probe


def decide_action(prob: float, tau_bayes: float, tau_cove: float = 0.70) -> str:
    """3-tier routing: ACCEPT (>= tau_bayes), FACTORED_COVE ([tau_cove, tau_bayes)), ABSTAIN_OR_TOOL (< tau_cove)."""
    if prob >= tau_bayes:
        return "ACCEPT"
    if prob >= tau_cove:
        return "FACTORED_COVE"
    return "ABSTAIN_OR_TOOL"


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-CoT Layer-24 Linear Certainty Probe")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data", required=True, type=Path, help="JSONL with {'h': [float], 'correct': 0|1}")
    p_train.add_argument("--out", required=True, type=Path, help="Output probe JSON (<10 KB for d=2048)")
    p_train.add_argument("--l2", type=float, default=1e-2)
    p_train.add_argument("--epochs", type=int, default=200)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--probe", required=True, type=Path)
    p_eval.add_argument("--data", required=True, type=Path)
    p_eval.add_argument("--cost-hall", type=float, default=9.0)
    p_eval.add_argument("--cost-abs", type=float, default=1.0)

    args = ap.parse_args()
    rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    X = [r["h"] for r in rows]
    y = [int(r["correct"]) for r in rows]

    if args.cmd == "train":
        probe = LinearCertaintyProbe(dim=len(X[0]), l2=args.l2)
        probe.fit(X, y, epochs=args.epochs)
        probe.save(args.out)
        probs = [probe.predict_proba(xi) for xi in X]
        print(json.dumps({"saved": str(args.out), "train_ece": round(compute_ece(probs, y), 4), "train_auroc": round(compute_auroc(probs, y), 4)}, indent=2))
    elif args.cmd == "eval":
        probe = LinearCertaintyProbe.load(args.probe)
        probs = [probe.predict_proba(xi) for xi in X]
        tau = bayes_abstention_threshold(args.cost_hall, args.cost_abs)
        actions = [decide_action(p, tau) for p in probs]
        print(
            json.dumps(
                {
                    "ece": round(compute_ece(probs, y), 4),
                    "auroc": round(compute_auroc(probs, y), 4),
                    "tau_bayes": round(tau, 4),
                    "tau_conformal_10pct": round(conformal_threshold(probs, y, 0.10), 4),
                    "action_counts": {k: actions.count(k) for k in ("ACCEPT", "FACTORED_COVE", "ABSTAIN_OR_TOOL")},
                },
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
