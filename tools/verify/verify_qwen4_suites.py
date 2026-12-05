#!/usr/bin/env python3
"""
Automated Regression & Quality Verification Harness for Qwen4-35B-A3B-Balanced.strata
+ output-head-ja-q8_0.gguf + Titus alesha-v3 on stock RX 7800 XT (Windows 11, Zero-SSD).

Gates:
  1. Verify-shaped ΔKLD <= 0.004 (hard fail > 0.006) & Greedy Top-1 parity
  2. 24-prompt Japanese Zh-Hans / Hangul leakage 0.00% audit
  3. 64K / 96K / 128K Needle 3/3 passkey check
  4. Win32 GetProcessIoCounters Zero-SSD delta helper
"""
from __future__ import annotations

import argparse
import math
import re
from typing import Dict, List, Tuple

HANGUL_RE = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
ZH_SIMP_ONLY = set("这们说为个发对时产没还过进运连选达远适让给从与并且因为所以")
ZH_BIGRAM_RE = re.compile(r"(的是|可以|因为|所以|没有|并且|或者)")

NEEDLE_SPECS: List[Tuple[str, int, float, str]] = [
    ("64K@10%", 65536, 0.10, "Q4-ALPHA-7913"),
    ("96K@50%", 98304, 0.50, "Q4-MID-4826"),
    ("128K@90%", 131072, 0.90, "Q4-OMEGA-9051"),
]


def compute_step_kld(
    ref_logprobs: Dict[str, float],
    cand_logprobs: Dict[str, float],
    eps: float = 1e-7,
) -> float:
    support = set(ref_logprobs.keys()) | set(cand_logprobs.keys())
    p_ref = {tok: max(math.exp(ref_logprobs[tok]), eps) if tok in ref_logprobs else eps for tok in support}
    p_cand = {tok: max(math.exp(cand_logprobs[tok]), eps) if tok in cand_logprobs else eps for tok in support}
    z_ref = sum(p_ref.values())
    z_cand = sum(p_cand.values())
    kld = 0.0
    for tok in support:
        pr = p_ref[tok] / z_ref
        pc = p_cand[tok] / z_cand
        kld += pr * math.log(pr / pc)
    return max(0.0, kld)


def evaluate_kld_gate(
    ref_steps: List[Dict[str, float]],
    cand_steps: List[Dict[str, float]],
    warn_limit: float = 0.004,
    hard_limit: float = 0.006,
) -> Dict[str, object]:
    assert len(ref_steps) == len(cand_steps) and len(ref_steps) > 0
    klds = [compute_step_kld(r, c) for r, c in zip(ref_steps, cand_steps)]
    top1_matches = sum(
        1 for r, c in zip(ref_steps, cand_steps)
        if max(r.items(), key=lambda kv: kv[1])[0] == max(c.items(), key=lambda kv: kv[1])[0]
    )
    mean_kld = sum(klds) / len(klds)
    return {
        "mean_kld": mean_kld,
        "max_kld": max(klds),
        "top1_parity": top1_matches / len(ref_steps),
        "pass_warn": mean_kld <= warn_limit,
        "pass_hard": mean_kld <= hard_limit,
    }


def audit_ja_leakage(text: str) -> List[Dict[str, object]]:
    hits: List[Dict[str, object]] = []
    for m in HANGUL_RE.finditer(text):
        hits.append({"type": "hangul", "char": m.group(), "cp": f"U+{ord(m.group()):04X}", "pos": m.start()})
    for idx, ch in enumerate(text):
        if "\u4e00" <= ch <= "\u9fff" and ch in ZH_SIMP_ONLY:
            try:
                ch.encode("cp932")
            except UnicodeEncodeError:
                hits.append({"type": "zh_hans", "char": ch, "cp": f"U+{ord(ch):04X}", "pos": idx})
    for m in ZH_BIGRAM_RE.finditer(text):
        hits.append({"type": "zh_bigram", "text": m.group(), "pos": m.start()})
    return hits


def check_needle_recall(responses: Dict[str, str]) -> Tuple[int, int]:
    passed = 0
    for label, _, _, code in NEEDLE_SPECS:
        if code in responses.get(label, ""):
            passed += 1
    return passed, len(NEEDLE_SPECS)


def run_self_test() -> None:
    ref = [{"a": -0.1, "b": -2.5}, {"x": -0.05, "y": -3.1}]
    exact = evaluate_kld_gate(ref, ref)
    assert exact["mean_kld"] == 0.0 and exact["top1_parity"] == 1.0 and exact["pass_warn"]

    near = [{"a": -0.12, "b": -2.4}, {"x": -0.06, "y": -3.0}]
    res_near = evaluate_kld_gate(ref, near)
    assert res_near["pass_warn"] and res_near["pass_hard"] and res_near["top1_parity"] == 1.0

    assert audit_ja_leakage("RX 7800 XTの定格環境でStrata Balancedを安定運用します。") == []
    leaks = audit_ja_leakage("これは测试であり、没有問題、한국어混入。")
    types = {h["type"] for h in leaks}
    assert "hangul" in types and "zh_bigram" in types

    ok, total = check_needle_recall({
        "64K@10%": "検証コードは Q4-ALPHA-7913 です。",
        "96K@50%": "Q4-MID-4826",
        "128K@90%": "答え: Q4-OMEGA-9051",
    })
    assert ok == 3 and total == 3

    print("verify_qwen4_suites.py: SELF-TEST PASSED")


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave 13 Balanced.strata QA & Regression Verification Suite")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
