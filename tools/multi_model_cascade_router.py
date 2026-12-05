#!/usr/bin/env python3
"""
Multi-Model Collaborative Inference & Routing Orchestrator for Single 16 GB GPU + 32 GB RAM.

Implements Wave 8 collaborative patterns (zero extra VRAM overhead):
  1. RouterDC-style complexity/domain router across:
       4B (resident fast tier) -> 35B-A3B MoE (co-resident primary) -> 27B Dense / Flash (escalation)
  2. Speculative Thinking (arXiv:2504.12329) + EASD (arXiv:2512.23765) handoff detector:
       Detects structural delimiters + reflective cues ("Wait", "Alternatively", "しかし", "待って")
       and high-entropy uncertain agreement to trigger large-model reflection intervention.
  3. Factored CoVe (arXiv:2309.11495) verification question planner & PRM step segmenter.
  4. Declarative channel/thinking tag profiles for both Qwen4 (<think>) and Gemma 4/5 (<|think|>, <|channel>thought).
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple


@dataclass(frozen=True)
class ChannelProfile:
    family: str
    think_open: str
    think_close: str
    tool_call_open: str
    tool_call_close: str


CHANNEL_PROFILES: Dict[str, ChannelProfile] = {
    "qwen4": ChannelProfile(
        family="qwen4",
        think_open="<think>",
        think_close="</think>",
        tool_call_open="<tool_call>",
        tool_call_close="</tool_call>",
    ),
    "gemma4": ChannelProfile(
        family="gemma4",
        think_open="<|channel>thought",
        think_close="<channel|>",
        tool_call_open="<|tool_call>",
        tool_call_close="<tool_call|>",
    ),
}

REFLECTIVE_CUES = (
    "wait", "alternatively", "hold on", "let me double check", "actually",
    "待って", "しかし", "あるいは", "念のため", "本当に", "待てよ",
)

HARD_DOMAIN_PATTERNS = re.compile(
    r"(proof|theorem|kernel|hip|cuda|llvm|assembly|mutex|deadlock|formal|derive|benchmark|"
    r"証明|定理|カーネル|並列|競合|最適化|設計|アーキテクチャ|リファクタ|デバッグ)",
    re.IGNORECASE,
)


def route_query(prompt: str, context_tokens: int = 0, allow_cold_27b: bool = False) -> Dict[str, object]:
    """RouterDC-style multi-tier complexity router for RX 7800 XT + 32 GB RAM."""
    char_len = len(prompt)
    has_code_block = "```" in prompt or "def " in prompt or "class " in prompt or "#include" in prompt
    has_hard_domain = bool(HARD_DOMAIN_PATTERNS.search(prompt))
    score = 0.0
    if char_len > 600:
        score += 0.25
    if char_len > 2000:
        score += 0.20
    if context_tokens >= 32768:
        score += 0.25
    if context_tokens >= 131072:
        score += 0.20
    if has_code_block:
        score += 0.30
    if has_hard_domain:
        score += 0.35

    if score < 0.30 and context_tokens < 16384:
        tier = "qwen4-4b"
        reasoning_effort = "low"
        strategy = "direct_resident_4b"
    elif score < 0.85:
        tier = "qwen4-35b-a3b"
        reasoning_effort = "medium" if score >= 0.55 else "low"
        strategy = "speculative_thinking_4b_to_35b"
    else:
        tier = "qwen4-27b" if allow_cold_27b else "qwen4-35b-a3b"
        reasoning_effort = "high"
        strategy = "deep_reasoning_with_prm_and_factored_cove"

    return {
        "target_tier": tier,
        "complexity_score": round(min(score, 1.0), 3),
        "reasoning_effort": reasoning_effort,
        "strategy": strategy,
    }


def shannon_entropy(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def should_intervene_speculative_thinking(
    recent_text: str,
    draft_top_probs: Sequence[float],
    target_top_probs: Sequence[float] | None = None,
    entropy_threshold: float = 1.65,
) -> Tuple[bool, str]:
    """
    Combines Speculative Thinking (arXiv:2504.12329) structural/reflective cue detection
    with EASD (arXiv:2512.23765) high-entropy uncertain-agreement intervention.
    """
    tail = recent_text[-160:].lower()
    if "\n\n" in tail:
        after_break = tail.rsplit("\n\n", 1)[-1].strip()
        for cue in REFLECTIVE_CUES:
            if after_break.startswith(cue) or f" {cue}" in after_break[:40]:
                return True, f"reflective_cue:{cue}"

    h_draft = shannon_entropy(draft_top_probs)
    if target_top_probs is not None:
        h_target = shannon_entropy(target_top_probs)
        if h_draft >= entropy_threshold and h_target >= entropy_threshold:
            return True, f"easd_uncertain_agreement:H_d={h_draft:.2f},H_t={h_target:.2f}"
    elif h_draft >= entropy_threshold + 0.35:
        return True, f"draft_high_entropy:H_d={h_draft:.2f}"

    return False, "continue_draft"


def segment_prm_steps(cot_text: str) -> List[str]:
    """Segments CoT trace into \\n\\n-delimited steps for Qwen2.5-Math-PRM-7B / VersaPRM scoring."""
    return [s.strip() for s in cot_text.split("\n\n") if s.strip()]


def build_factored_cove_prompts(claims: Sequence[str], context_snippet: str = "") -> List[str]:
    """
    Builds isolated Step-3 Factored CoVe verification prompts (arXiv:2309.11495).
    Each prompt intentionally omits the original draft to prevent hallucination self-copying.
    """
    prompts: List[str] = []
    ctx_prefix = f"Reference context:\n{context_snippet}\n\n" if context_snippet else ""
    for i, claim in enumerate(claims, 1):
        prompts.append(
            f"{ctx_prefix}Verify claim #{i} independently without assuming it is true. "
            f"Respond with VERIFIED, CONTRADICTED, or UNVERIFIABLE plus a 1-sentence reason.\n"
            f"Claim: {claim}"
        )
    return prompts


def parse_thinking_block(text: str, family: str = "qwen4") -> Tuple[str, str]:
    """Extracts (thinking, answer) using declarative channel profiles (Qwen4 or Gemma 4/5)."""
    prof = CHANNEL_PROFILES[family]
    if prof.think_open in text and prof.think_close in text:
        pre, rest = text.split(prof.think_open, 1)
        thought, post = rest.split(prof.think_close, 1)
        return thought.strip(), (pre + post).strip()
    return "", text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Multi-Model Cascade & Speculative Thinking Router")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--ctx", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        r_easy = route_query("今日の夕飯におすすめの和食を3つ教えて。")
        assert r_easy["target_tier"] == "qwen4-4b"
        r_hard = route_query("gfx1101のHIPカーネルでWave32 Split-K最適化を実装して ```cpp\n__global__ void k(){}\n```", 65536)
        assert r_hard["target_tier"] == "qwen4-35b-a3b" and r_hard["reasoning_effort"] == "high"
        hit, reason = should_intervene_speculative_thinking("Step 1 done.\n\nWait, let me double check the sign.", [0.9, 0.1])
        assert hit and reason.startswith("reflective_cue:")
        hit2, reason2 = should_intervene_speculative_thinking("Normal token", [0.25, 0.25, 0.25, 0.25], [0.25, 0.25, 0.25, 0.25])
        assert hit2 and reason2.startswith("easd_uncertain_agreement:")
        th, ans = parse_thinking_block("<|channel>thought Check K=V.<channel|>Final answer.", family="gemma4")
        assert th == "Check K=V." and ans == "Final answer."
        cove = build_factored_cove_prompts(["RX 7800 XT has 60 CUs."])
        assert len(cove) == 1 and "independently" in cove[0]
        print("multi_model_cascade_router: SELF-TEST PASSED")
        return

    print(json.dumps(route_query(args.prompt, args.ctx), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
