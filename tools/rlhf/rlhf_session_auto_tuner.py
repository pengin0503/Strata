#!/usr/bin/env python3
"""Closed-Loop Auto-Tuner & Diagnostics for Strata Desktop Local RLHF + RLVR.

Target repo path: tools/rlhf/rlhf_session_auto_tuner.py
Pure Python 3.11+ standard-library-only (zero third-party deps, zero subprocess/eval/exec).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
from typing import Any, Mapping, Sequence

LENGTH_BIAS_RATIO_THRESHOLD: float = 1.35
ALPHA_MIN: float = 0.20
ALPHA_MAX: float = 0.85
ALPHA_DEFAULT: float = 0.50
KLD_GOLD_MAX: float = 0.001
KLD_SILVER_MAX: float = 0.005

_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_CODE_HINT_RE = re.compile(
    r"(```|\b(?:def|class|async\s+def|import|from\s+\w+\s+import|return|lambda|"
    r"function|const|let|var|interface|type\s+\w+\s*=|fn\s+\w+|struct\s+\w+|"
    r"impl\s+\w+|pub\s+fn|#include|std::|SELECT\s+.+\s+FROM|pytest|cargo\s+test|"
    r"npm\s+test|git\s+diff)\b)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class PreferencePair:
    prompt: str
    response_a: str
    response_b: str
    vote: str
    rlvr_score_a: float | None = None
    rlvr_score_b: float | None = None
    ja_score_a: float | None = None
    ja_score_b: float | None = None
    turn_id: str | None = None

    def __post_init__(self) -> None:
        normalized = self.vote.strip()
        if normalized.lower() == "tie":
            object.__setattr__(self, "vote", "tie")
        elif normalized.upper() in ("A", "B"):
            object.__setattr__(self, "vote", normalized.upper())
        else:
            raise ValueError(f"Invalid vote {self.vote!r}; expected 'A', 'B', or 'tie'.")

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> PreferencePair:
        def _opt_float(*keys: str) -> float | None:
            for key in keys:
                if key in raw and raw[key] is not None:
                    return float(raw[key])
            return None

        turn_id_raw = raw.get("turnId", raw.get("turn_id"))
        return cls(
            prompt=str(raw.get("prompt", "")),
            response_a=str(raw["responseA"] if "responseA" in raw else raw.get("response_a", "")),
            response_b=str(raw["responseB"] if "responseB" in raw else raw.get("response_b", "")),
            vote=str(raw.get("vote", "tie")),
            rlvr_score_a=_opt_float("rlvrScoreA", "rlvr_score_a"),
            rlvr_score_b=_opt_float("rlvrScoreB", "rlvr_score_b"),
            ja_score_a=_opt_float("jaScoreA", "ja_score_a"),
            ja_score_b=_opt_float("jaScoreB", "ja_score_b"),
            turn_id=str(turn_id_raw) if turn_id_raw is not None else None,
        )

    def is_code_turn(self) -> bool:
        if self.rlvr_score_a is not None or self.rlvr_score_b is not None:
            return True
        return bool(_CODE_HINT_RE.search(f"{self.prompt}\n{self.response_a}\n{self.response_b}"))

    def is_japanese_only_turn(self) -> bool:
        if self.is_code_turn():
            return False
        if self.ja_score_a is not None or self.ja_score_b is not None:
            return True
        return bool(_JA_CHAR_RE.search(f"{self.prompt}\n{self.response_a}\n{self.response_b}"))


@dataclass(frozen=True)
class VerbosityReport:
    non_tie_pairs: int
    mean_chosen_chars: float
    mean_rejected_chars: float
    len_ratio: float
    median_len_ratio: float
    longer_win_rate: float
    bias_detected: bool
    severity: str
    gamma_length_penalty: float
    recommendation_ja: str


@dataclass(frozen=True)
class AlphaTuningResult:
    recommended_alpha: float
    human_ja_weight: float
    total_pairs: int
    code_turns: int
    japanese_only_turns: int
    other_turns: int
    code_turn_ratio: float
    rlvr_comparable_turns: int
    rlvr_human_agreement: float | None
    ja_comparable_turns: int
    ja_human_agreement: float | None
    regime: str
    rationale_ja: str


@dataclass(frozen=True)
class FixedBaseline:
    baseline_id: str
    model_name: str
    created_at: str
    reference_probs: tuple[float, ...] | None = None
    fingerprint: str = field(init=False)

    def __post_init__(self) -> None:
        if not self.baseline_id.strip():
            raise ValueError("baseline_id must be non-empty.")
        if self.reference_probs is not None:
            if len(self.reference_probs) == 0:
                raise ValueError("reference_probs must be non-empty if provided.")
            if any(p < 0.0 or not math.isfinite(p) for p in self.reference_probs):
                raise ValueError("reference_probs must contain finite non-negative values.")
            total = sum(self.reference_probs)
            if total <= 0.0:
                raise ValueError("reference_probs sum must be positive.")
            object.__setattr__(self, "reference_probs", tuple(p / total for p in self.reference_probs))

        payload = json.dumps(
            {
                "baseline_id": self.baseline_id,
                "model_name": self.model_name,
                "created_at": self.created_at,
                "reference_probs": [round(p, 8) for p in self.reference_probs] if self.reference_probs is not None else None,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        object.__setattr__(self, "fingerprint", hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16])


@dataclass(frozen=True)
class CheckpointKldRecord:
    step: int
    checkpoint_id: str
    baseline_id: str
    baseline_fingerprint: str
    kld_vs_fixed_baseline: float
    tier: str
    accepted: bool
    note: str = ""


@dataclass(frozen=True)
class SessionDiagnostics:
    session_id: str
    generated_at: str
    total_pairs: int
    vote_counts: Mapping[str, int]
    verbosity: VerbosityReport
    alpha_tuning: AlphaTuningResult
    fixed_baseline: FixedBaseline | None
    kld_records: tuple[CheckpointKldRecord, ...]
    active_checkpoint_id: str | None


def analyze_verbosity_bias(pairs: Sequence[PreferencePair], threshold: float = LENGTH_BIAS_RATIO_THRESHOLD) -> VerbosityReport:
    chosen_lens: list[int] = []
    rejected_lens: list[int] = []
    per_pair_ratios: list[float] = []
    longer_wins = 0

    for pair in pairs:
        if pair.vote == "tie":
            continue
        len_a = max(len(pair.response_a.strip()), 1)
        len_b = max(len(pair.response_b.strip()), 1)
        c_len, r_len = (len_a, len_b) if pair.vote == "A" else (len_b, len_a)
        chosen_lens.append(c_len)
        rejected_lens.append(r_len)
        per_pair_ratios.append(c_len / r_len)
        if c_len > r_len:
            longer_wins += 1

    count = len(chosen_lens)
    if count == 0:
        return VerbosityReport(0, 0.0, 0.0, 1.0, 1.0, 0.0, False, "none", 0.0, "有効なA/B比較ペア（tie除外）が不足しているため、標準のSimPO長正規化のみを維持します。")

    mean_chosen = statistics.fmean(chosen_lens)
    mean_rejected = statistics.fmean(rejected_lens)
    len_ratio = mean_chosen / max(mean_rejected, 1.0)
    median_ratio = statistics.median(per_pair_ratios)
    longer_win_rate = longer_wins / count
    bias_detected = len_ratio > threshold

    if not bias_detected:
        if len_ratio > 1.15:
            severity = "mild"
            gamma_penalty = round(min(0.15, (len_ratio - 1.15) * 0.75), 4)
            rec_ja = "軽微な長文傾向がありますが閾値（1.35）以内です。標準のSimPO 1/|y| 正規化に軽度の長さペナルティを併用してください。"
        else:
            severity = "none"
            gamma_penalty = 0.0
            rec_ja = "顕著な冗長性バイアスは検出されませんでした。追加の長さペナルティなしでローカル lm_head LoRA 学習を継続できます。"
    else:
        excess = len_ratio - threshold
        win_factor = 0.75 + 0.50 * longer_win_rate
        gamma_penalty = round(min(1.50, max(0.25, (0.30 + 0.65 * excess) * win_factor)), 4)
        if len_ratio >= 1.85:
            severity = "severe"
            rec_ja = f"強い冗長性バイアスを検出しました（採用回答が大幅に長文）。SimPO 1/|y| 長正規化と gamma_length_penalty={gamma_penalty:.4f} を必ず適用してください。"
        else:
            severity = "moderate"
            rec_ja = f"冗長性バイアスを検出しました（len_ratio > 1.35）。gamma_length_penalty={gamma_penalty:.4f} を有効化し、簡潔な回答を保護してください。"

    return VerbosityReport(count, round(mean_chosen, 2), round(mean_rejected, 2), round(len_ratio, 4), round(median_ratio, 4), round(longer_win_rate, 4), bias_detected, severity, gamma_penalty, rec_ja)


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def tune_hybrid_alpha(pairs: Sequence[PreferencePair], base_alpha: float = ALPHA_DEFAULT) -> AlphaTuningResult:
    total = len(pairs)
    if total == 0:
        clamped = round(_clamp(base_alpha, ALPHA_MIN, ALPHA_MAX), 4)
        return AlphaTuningResult(clamped, round(1.0 - clamped, 4), 0, 0, 0, 0, 0.0, 0, None, 0, None, "balanced", "ペアデータが空のため、既定のハイブリッド重み alpha を維持します。")

    code_turns = ja_only_turns = other_turns = 0
    rlvr_comparable = rlvr_matches = ja_comparable = ja_matches = 0

    for pair in pairs:
        if pair.is_code_turn():
            code_turns += 1
        elif pair.is_japanese_only_turn():
            ja_only_turns += 1
        else:
            other_turns += 1

        if pair.vote in ("A", "B"):
            if pair.rlvr_score_a is not None and pair.rlvr_score_b is not None:
                diff = pair.rlvr_score_a - pair.rlvr_score_b
                if abs(diff) > 1e-9:
                    rlvr_comparable += 1
                    if ("A" if diff > 0.0 else "B") == pair.vote:
                        rlvr_matches += 1
            if pair.ja_score_a is not None and pair.ja_score_b is not None:
                diff = pair.ja_score_a - pair.ja_score_b
                if abs(diff) > 1e-9:
                    ja_comparable += 1
                    if ("A" if diff > 0.0 else "B") == pair.vote:
                        ja_matches += 1

    code_ratio = code_turns / total
    rlvr_agreement = rlvr_matches / rlvr_comparable if rlvr_comparable > 0 else None
    ja_agreement = ja_matches / ja_comparable if ja_comparable > 0 else None

    mix_target = 0.25 + 0.50 * code_ratio
    rlvr_delta = 0.24 * (rlvr_agreement - 0.5) * min(1.0, rlvr_comparable / 4.0) if rlvr_agreement is not None else 0.0
    ja_delta = -0.10 * (ja_agreement - 0.5) * min(1.0, ja_comparable / 4.0) * (1.0 - code_ratio) if ja_agreement is not None else 0.0

    recommended = round(_clamp(mix_target + rlvr_delta + ja_delta, ALPHA_MIN, ALPHA_MAX), 4)
    human_ja_weight = round(1.0 - recommended, 4)
    regime = "code-heavy" if code_ratio >= 0.60 else ("japanese-heavy" if code_ratio <= 0.35 else "balanced")

    if regime == "code-heavy":
        rationale_ja = f"コードターン比率が高く（{code_ratio:.0%}）、RLVR一致率を加味して Code RLVR 比重 alpha を調整しました。"
    elif regime == "japanese-heavy":
        rationale_ja = f"日本語対話ターンが中心（コード比率 {code_ratio:.0%}）のため、日本語品質・人間A/B評価の比重を高めました。"
    else:
        rationale_ja = f"コード（{code_ratio:.0%}）と日本語対話が混在するため、中庸なハイブリッド重みを設定しました。"

    return AlphaTuningResult(
        recommended, human_ja_weight, total, code_turns, ja_only_turns, other_turns, round(code_ratio, 4),
        rlvr_comparable, round(rlvr_agreement, 4) if rlvr_agreement is not None else None,
        ja_comparable, round(ja_agreement, 4) if ja_agreement is not None else None, regime, rationale_ja,
    )


def compute_kl_divergence(baseline_probs: Sequence[float], candidate_probs: Sequence[float], eps: float = 1e-12) -> float:
    if len(baseline_probs) != len(candidate_probs) or len(baseline_probs) == 0:
        raise ValueError("baseline_probs and candidate_probs must be non-empty and same length.")
    p_sum, q_sum = sum(baseline_probs), sum(candidate_probs)
    if p_sum <= 0.0 or q_sum <= 0.0:
        raise ValueError("Probability vectors must have positive sums.")
    kl = 0.0
    for p_raw, q_raw in zip(baseline_probs, candidate_probs):
        if p_raw < 0.0 or q_raw < 0.0:
            raise ValueError("Probability values must be non-negative.")
        p = p_raw / p_sum
        q = max(q_raw / q_sum, eps)
        if p > 0.0:
            kl += p * math.log(p / q)
    return max(0.0, kl)


def classify_kld_tier(kld_value: float) -> tuple[str, bool]:
    if not math.isfinite(kld_value) or kld_value < 0.0:
        raise ValueError(f"kld_value must be finite and >= 0, got {kld_value!r}.")
    if kld_value <= KLD_GOLD_MAX:
        return "Gold", True
    if kld_value <= KLD_SILVER_MAX:
        return "Silver", True
    return "Reject", False


class FixedBaselineKldTracker:
    def __init__(self, baseline: FixedBaseline) -> None:
        self._baseline = baseline
        self._records: list[CheckpointKldRecord] = []
        self._active_checkpoint_id: str | None = None

    @property
    def baseline(self) -> FixedBaseline:
        return self._baseline

    @property
    def records(self) -> tuple[CheckpointKldRecord, ...]:
        return tuple(self._records)

    @property
    def active_checkpoint_id(self) -> str | None:
        return self._active_checkpoint_id

    def record_checkpoint(
        self,
        checkpoint_id: str,
        *,
        kld_vs_fixed_baseline: float | None = None,
        candidate_probs: Sequence[float] | None = None,
        declared_baseline_id: str | None = None,
        note: str = "",
    ) -> CheckpointKldRecord:
        if not checkpoint_id.strip():
            raise ValueError("checkpoint_id must be non-empty.")
        if declared_baseline_id is not None and declared_baseline_id != self._baseline.baseline_id:
            raise ValueError(f"Fixed-baseline violation: attempted rebase to {declared_baseline_id!r}, locked baseline is {self._baseline.baseline_id!r}.")
        if candidate_probs is not None:
            if self._baseline.reference_probs is None:
                raise ValueError("FixedBaseline has no reference_probs for direct KLD calculation.")
            kld = compute_kl_divergence(self._baseline.reference_probs, candidate_probs)
        elif kld_vs_fixed_baseline is not None:
            kld = float(kld_vs_fixed_baseline)
        else:
            raise ValueError("Either kld_vs_fixed_baseline or candidate_probs must be provided.")

        tier, accepted = classify_kld_tier(kld)
        record = CheckpointKldRecord(len(self._records) + 1, checkpoint_id, self._baseline.baseline_id, self._baseline.fingerprint, round(kld, 6), tier, accepted, note)
        self._records.append(record)
        if accepted:
            self._active_checkpoint_id = checkpoint_id
        return record


def analyze_session(pairs: Sequence[PreferencePair], *, session_id: str = "strata-local-rlhf-session", tracker: FixedBaselineKldTracker | None = None, generated_at: str | None = None) -> SessionDiagnostics:
    vote_counts = {"A": 0, "B": 0, "tie": 0}
    for pair in pairs:
        vote_counts[pair.vote] += 1
    ts = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return SessionDiagnostics(session_id, ts, len(pairs), vote_counts, analyze_verbosity_bias(pairs), tune_hybrid_alpha(pairs), tracker.baseline if tracker else None, tracker.records if tracker else (), tracker.active_checkpoint_id if tracker else None)


def render_session_report_md(diag: SessionDiagnostics) -> str:
    v, a = diag.verbosity, diag.alpha_tuning
    bias_label = "検出あり (要制御)" if v.bias_detected else "検出なし (正常)"
    rlvr_str = f"{a.rlvr_human_agreement:.1%} ({a.rlvr_comparable_turns}件)" if a.rlvr_human_agreement is not None else "該当なし"
    ja_str = f"{a.ja_human_agreement:.1%} ({a.ja_comparable_turns}件)" if a.ja_human_agreement is not None else "該当なし"
    regime_ja = {"code-heavy": "コード重視", "japanese-heavy": "日本語重視", "balanced": "バランス型"}.get(a.regime, a.regime)

    lines = [
        f"# Strata Desktop RLHF セッション診断レポート (`{diag.session_id}`)",
        "",
        f"- 生成日時 (UTC): `{diag.generated_at}`",
        f"- 集計ペア数: **{diag.total_pairs}件** (A: {diag.vote_counts.get('A', 0)} / B: {diag.vote_counts.get('B', 0)} / tie: {diag.vote_counts.get('tie', 0)})",
        f"- ターン内訳: コード **{a.code_turns}件** ({a.code_turn_ratio:.1%}) / 日本語のみ **{a.japanese_only_turns}件** / その他 {a.other_turns}件",
        "",
        "## 1. 冗長性・長さバイアス診断 (SimPO Length-Control)",
        "",
        f"- 判定: **{bias_label}** (深刻度: `{v.severity}`)",
        f"- 平均文字数 (採用 / 不採用): **{v.mean_chosen_chars:.1f}** / **{v.mean_rejected_chars:.1f}** (長さ比 `len_ratio = {v.len_ratio:.3f}`)",
        f"- 推奨 `gamma_length_penalty`: **`{v.gamma_length_penalty:.4f}`**",
        f"- 所見: {v.recommendation_ja}",
        "",
        "## 2. 適応的ハイブリッド重み (`alpha`) 自動調整",
        "",
        f"- セッション傾向: **{regime_ja}**",
        f"- 推奨重み: **Code RLVR `alpha = {a.recommended_alpha:.4f}`** / **日本語品質・人間A/B `1 - alpha = {a.human_ja_weight:.4f}`**",
        f"- RLVR vs 人間投票一致率: **{rlvr_str}** | 日本語スコア一致率: **{ja_str}**",
        f"- 根拠: {a.rationale_ja}",
        "",
        "## 3. 固定ベースライン KLD トラッカー (リベース禁止)",
        "",
    ]

    if diag.fixed_baseline is None:
        lines.append("- チェックポイント履歴: 未登録（ペア診断のみ実行）")
    else:
        fb = diag.fixed_baseline
        lines.append(f"- 固定ベースライン (不変): **`{fb.baseline_id}`** (モデル: `{fb.model_name}`, fingerprint: `{fb.fingerprint}`)")
        lines.append(f"- 現在の採用アダプタ: **`{diag.active_checkpoint_id or fb.baseline_id}`**")
        lines.append("")
        if diag.kld_records:
            lines.append("| Step | Checkpoint | 基準ベースライン | KLD (対固定) | ティア | 採用 | 備考 |")
            lines.append("|---:|---|---|---:|---|---|---|")
            for rec in diag.kld_records:
                lines.append(f"| {rec.step} | `{rec.checkpoint_id}` | `{rec.baseline_id}` | `{rec.kld_vs_fixed_baseline:.6f}` | **{rec.tier}** | {'採用' if rec.accepted else '却下'} | {rec.note or '-'} |")

    lines.extend([
        "",
        "## 4. 次回 `lm_head` LoRA 学習向け推奨パラメータ",
        "",
        "```json",
        json.dumps({
            "simpo_length_normalization": True,
            "gamma_length_penalty": v.gamma_length_penalty,
            "hybrid_rlvr_alpha": a.recommended_alpha,
            "hybrid_ja_human_weight": a.human_ja_weight,
            "fixed_baseline_id": diag.fixed_baseline.baseline_id if diag.fixed_baseline else None,
            "kld_gold_threshold": KLD_GOLD_MAX,
            "kld_silver_threshold": KLD_SILVER_MAX,
            "allow_baseline_rebase": False,
        }, ensure_ascii=False, indent=2),
        "```",
        "",
    ])
    return "\n".join(lines)


def load_session_file(path: Path) -> tuple[list[PreferencePair], FixedBaselineKldTracker | None, str]:
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return [], None, path.stem
    raw_pairs: list[Mapping[str, Any]] = []
    tracker: FixedBaselineKldTracker | None = None
    session_id = path.stem

    if path.suffix.lower() == ".jsonl" or ("\n" in text and not text.startswith(("{", "["))):
        for line in text.splitlines():
            s = line.strip()
            if s:
                raw_pairs.append(json.loads(s))
    else:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            raw_pairs = [item for item in parsed if isinstance(item, Mapping)]
        elif isinstance(parsed, Mapping):
            session_id = str(parsed.get("sessionId", parsed.get("session_id", path.stem)))
            raw_pairs = [item for item in parsed.get("pairs", []) if isinstance(item, Mapping)]
            baseline_raw = parsed.get("baseline")
            if isinstance(baseline_raw, Mapping):
                ref_probs_raw = baseline_raw.get("referenceProbs", baseline_raw.get("reference_probs"))
                baseline = FixedBaseline(
                    baseline_id=str(baseline_raw.get("baselineId", baseline_raw.get("baseline_id", "base-v0"))),
                    model_name=str(baseline_raw.get("modelName", baseline_raw.get("model_name", "strata-base"))),
                    created_at=str(baseline_raw.get("createdAt", baseline_raw.get("created_at", "2026-12-06T00:00:00Z"))),
                    reference_probs=tuple(float(x) for x in ref_probs_raw) if isinstance(ref_probs_raw, list) else None,
                )
                tracker = FixedBaselineKldTracker(baseline)
                for ckpt in parsed.get("checkpoints", []):
                    if isinstance(ckpt, Mapping):
                        tracker.record_checkpoint(
                            checkpoint_id=str(ckpt.get("checkpointId", ckpt.get("checkpoint_id", "ckpt"))),
                            kld_vs_fixed_baseline=float(ckpt["kld"]) if "kld" in ckpt and ckpt["kld"] is not None else None,
                            candidate_probs=[float(x) for x in ckpt["candidateProbs"]] if isinstance(ckpt.get("candidateProbs"), list) else None,
                            declared_baseline_id=str(ckpt["baselineId"]) if ckpt.get("baselineId") is not None else None,
                            note=str(ckpt.get("note", "")),
                        )
    return [PreferencePair.from_dict(item) for item in raw_pairs], tracker, session_id


def run_self_test() -> int:
    print("[SELF-TEST] Starting Wave M Package M3 verification...")
    balanced = [
        PreferencePair("Pythonで辞書のキー一覧は？", "list(d.keys()) を使います。", "dict.keys() を list() で囲みます。", "A"),
        PreferencePair("Gitで直前のコミット取消", "git reset --soft HEAD~1 を使います。", "git reset --soft HEAD~1 を実行してください。", "B"),
    ]
    v_bal = analyze_verbosity_bias(balanced)
    assert not v_bal.bias_detected and v_bal.gamma_length_penalty == 0.0

    verbose = [
        PreferencePair("ソート方法", "Pythonでリストをソートするには sorted() 関数または list.sort() を使います。sorted() は新しいリストを返し元を変更しません。key や reverse も指定可能です。", "sorted(items) を使います。", "A"),
        PreferencePair("JSON読込", "json.loads(Path('a.json').read_text())", "標準ライブラリの json と pathlib.Path を組み合わせて読み込みます。UTF-8 明示と JSONDecodeError 捕捉が安全です。", "B"),
        PreferencePair("タイ", "短い", "長い" * 20, "tie"),
    ]
    v_verb = analyze_verbosity_bias(verbose)
    assert v_verb.bias_detected and v_verb.gamma_length_penalty >= 0.25

    code_pairs = [PreferencePair(f"```python\ndef solve_{i}(x): pass\n```", "return x + 1", "return x - 1", "A", 1.0, 0.0, 0.75, 0.70) for i in range(5)]
    ja_pairs = [PreferencePair("丁寧な結びの表現", "何卒よろしくお願い申し上げます。", "よろしく！", "A", None, None, 0.92, 0.45) for _ in range(5)]
    a_code = tune_hybrid_alpha(code_pairs)
    a_ja = tune_hybrid_alpha(ja_pairs)
    assert a_code.recommended_alpha >= 0.75 and a_ja.recommended_alpha <= 0.30

    fb = FixedBaseline("qwen4-35b-strata-fixed-v0", "Qwen4-35B-A3B", "2026-12-06T00:00:00Z", (0.40, 0.30, 0.20, 0.10))
    tracker = FixedBaselineKldTracker(fb)
    c1 = tracker.record_checkpoint("lora-step-100", candidate_probs=(0.402, 0.299, 0.199, 0.100), declared_baseline_id=fb.baseline_id)
    c2 = tracker.record_checkpoint("lora-step-200", kld_vs_fixed_baseline=0.0032, declared_baseline_id=fb.baseline_id)
    c3 = tracker.record_checkpoint("lora-step-300", kld_vs_fixed_baseline=0.0089, declared_baseline_id=fb.baseline_id)
    c4 = tracker.record_checkpoint("lora-step-400", kld_vs_fixed_baseline=0.00085, declared_baseline_id=fb.baseline_id)
    assert c1.tier == "Gold" and c2.tier == "Silver" and c3.tier == "Reject" and c4.tier == "Gold" and tracker.active_checkpoint_id == "lora-step-400"

    md = render_session_report_md(analyze_session(verbose + code_pairs[:2] + ja_pairs[:2], tracker=tracker))
    assert "**Gold**" in md and "**Silver**" in md and "**Reject**" in md and '"allow_baseline_rebase": false' in md
    print("[SELF-TEST] ALL CHECKS PASSED (exit=0).")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Strata Desktop Local RLHF + RLVR Closed-Loop Auto-Tuner")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pairs-json", type=Path, default=None)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.self_test:
        return run_self_test()
    if args.pairs_json is None:
        parser.error("Provide --self-test or --pairs-json <path>.")
    pairs, tracker, session_id = load_session_file(args.pairs_json)
    md = render_session_report_md(analyze_session(pairs, session_id=session_id, tracker=tracker))
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
