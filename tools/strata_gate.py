#!/usr/bin/env python3
"""Strata Gate — RX 7800 XT (Win11 25H2 / Qwen4-35B-A3B) Unified Evaluation Gate.

Modes (--mode bench|kld|fast-gate|full):
  - bench: S_40/40/20 composite score, JPY/1M out @ 31 JPY/kWh, interleaved ABABAB
           (drop pair 1, 20% trimmed median, seeded bootstrap 95% CI > 1.005, SPRT-z 4-look).
  - kld:   KLD vs base_w9 (Gold mean <= 0.001, p99.9 <= 0.15, top1 >= 0.995) +
           --kld-deterministic env/flag bundle generator.
  - fast-gate: <0.1 ms JA Quality Watchdog (non-JIS Hanzi / Hangul / Bopomofo,
               ZH function-word regex, O(N) 32-gram loop #1188, です・ます consistency,
               overthink_marker_rate).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any, Sequence

REF_JA_TOK_S: float = 126.42
REF_CODE_TOK_S: float = 161.03
REF_P16K_TOK_S: float = 3904.19
WEIGHT_JA: float = 0.40
WEIGHT_CODE: float = 0.40
WEIGHT_P16K: float = 0.20

SYSTEM_OVERHEAD_W: float = 35.0
PSU_EFFICIENCY: float = 0.90
DEFAULT_JPY_PER_KWH: float = 31.0
JPY_1M_OUT_FACTOR_AT_31: float = 8.6111

POWER_PRESETS: dict[str, dict[str, float]] = {
    "210w": {"gpu_w": 210.0, "cpu_w": 20.0, "wall_w": round((210.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2)},
    "180w": {"gpu_w": 180.0, "cpu_w": 20.0, "wall_w": round((180.0 + 20.0 + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY, 2)},
}

DEFAULT_MIN_GAIN: float = 1.005
DEFAULT_TRIM_FRACTION: float = 0.20
DEFAULT_BOOTSTRAP_SAMPLES: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 20261208

KLD_GOLD_MEAN_MAX: float = 0.001
KLD_SILVER_MEAN_MAX: float = 0.005
KLD_P999_MAX: float = 0.15
KLD_TOP1_MATCH_MIN: float = 0.995

KLD_DETERMINISTIC_ENV: dict[str, str] = {
    "STRATA_IQ_MT_MIN": "1",
    "STRATA_SPEC_FIXED": "1",
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
    "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
}
KLD_DETERMINISTIC_CLI_ARGS: tuple[str, ...] = (
    "--prompt-cache", "0",
    "--adapt-swaps", "0",
    "--pcie-frac", "0",
    "--pipeline-windows", "0",
)

_RE_HANGUL = re.compile(r"[\u1100-\u11FF\u3130-\u318F\uA960-\uA97F\uAC00-\uD7AF\uD7B0-\uD7FF]")
_RE_BOPOMOFO = re.compile(r"[\u3100-\u312F\u31A0-\u31BF]")
_RE_CJK_IDEOGRAPH = re.compile(r"[\u3400-\u4DBF\u4E00-\u9FFF]")
_RE_ZH_FUNC_WORDS = re.compile(
    r"(?:的是|不是|就是|还是|只是|都是|也是|没有|已经|应该|这个|那个|这些|那些|"
    r"我们|你们|他们|什么|怎么|为什么|哪里|这样|那样|非常|其实|当然|比如|例如|"
    r"可以|需要|因为|但是|而且|虽然|不过|或者|并且|因此|对于|关于|通过|进行|您好|谢谢|请问|"
    r"[\u4E00-\u9FFF](?:吗|呢|吧|啊)(?=[，。！？?!\s]|$))"
)
_RE_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_RE_POLITE_END = re.compile(r"(?:です|ます|でした|ました|ません|でしょう|ください|いたします|おります|ございます)(?=[。！？!?\n」』）)]|$)")
_RE_PLAIN_END = re.compile(r"(?:である|だった|であった|ではない|じゃない|(?<![んンっッ])だ)(?=[。！？!?\n」』）)]|$)")
_RE_OVERTHINK = re.compile(r"\b(?:Wait|But|Alternatively)\b|待って|しかし")
_RE_SENTENCE_SPLIT = re.compile(r"[。！？!?.\n]+")

_JIS_HANZI_CACHE: frozenset[str] | None = None


def _get_jis_hanzi_set() -> frozenset[str]:
    global _JIS_HANZI_CACHE
    if _JIS_HANZI_CACHE is None:
        jis: list[str] = []
        for start, end in ((0x3400, 0x4DC0), (0x4E00, 0xA000)):
            for cp in range(start, end):
                ch = chr(cp)
                try:
                    ch.encode("cp932")
                    jis.append(ch)
                except UnicodeEncodeError:
                    pass
        _JIS_HANZI_CACHE = frozenset(jis)
    return _JIS_HANZI_CACHE


def resolve_power_preset(name: str) -> dict[str, float]:
    key = name.strip().lower()
    if key not in POWER_PRESETS:
        raise ValueError(f"Unknown power preset {name!r}; expected one of {tuple(POWER_PRESETS.keys())}")
    return dict(POWER_PRESETS[key])


def compute_composite_score(ja_tok_s: float, code_tok_s: float, p16k_tok_s: float) -> float:
    if ja_tok_s <= 0 or code_tok_s <= 0 or p16k_tok_s <= 0:
        raise ValueError("All throughputs must be > 0")
    return ((ja_tok_s / REF_JA_TOK_S) ** WEIGHT_JA) * ((code_tok_s / REF_CODE_TOK_S) ** WEIGHT_CODE) * ((p16k_tok_s / REF_P16K_TOK_S) ** WEIGHT_P16K)


def compute_jpy_per_1m_out(p_gpu_w: float, p_cpu_w: float, tok_s: float, *, jpy_per_kwh: float = DEFAULT_JPY_PER_KWH) -> tuple[float, float]:
    if tok_s <= 0:
        raise ValueError("tok_s must be > 0")
    p_wall = (p_gpu_w + p_cpu_w + SYSTEM_OVERHEAD_W) / PSU_EFFICIENCY
    factor = JPY_1M_OUT_FACTOR_AT_31 * (jpy_per_kwh / DEFAULT_JPY_PER_KWH)
    return p_wall, factor * p_wall / tok_s


def compute_preset_jpy_per_1m_out(preset: str, tok_s: float, *, jpy_per_kwh: float = DEFAULT_JPY_PER_KWH) -> tuple[float, float]:
    cfg = resolve_power_preset(preset)
    return compute_jpy_per_1m_out(cfg["gpu_w"], cfg["cpu_w"], tok_s, jpy_per_kwh=jpy_per_kwh)


def trimmed_median(values: Sequence[float], trim_fraction: float = DEFAULT_TRIM_FRACTION) -> float:
    ordered = sorted(values)
    k = int(math.floor(len(ordered) * trim_fraction))
    if k > 0 and len(ordered) - 2 * k >= 1:
        ordered = ordered[k : len(ordered) - k]
    return float(statistics.median(ordered))


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * (n - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


@dataclass(frozen=True)
class InterleavedGateResult:
    total_pairs: int
    kept_pairs: int
    trimmed_median_ratio: float
    bootstrap_ci_low: float
    bootstrap_ci_high: float
    bootstrap_pass: bool
    sprt_decision: str
    passed: bool


def evaluate_interleaved_ababab(
    pairs: Sequence[tuple[float, float]],
    *,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    n_boot: int = DEFAULT_BOOTSTRAP_SAMPLES,
    min_gain: float = DEFAULT_MIN_GAIN,
    drop_first_pair: bool = True,
) -> InterleavedGateResult:
    dropped = 1 if (drop_first_pair and len(pairs) > 1) else 0
    kept = list(pairs[dropped:])
    ratios = [b / a for a, b in kept]
    tm = trimmed_median(ratios)
    rng = random.Random(seed)
    n = len(ratios)
    boots = sorted(trimmed_median([ratios[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    ci_low, ci_high = _percentile(boots, 0.025), _percentile(boots, 0.975)

    log_r = [math.log(r) for r in ratios]
    thresh = math.log(min_gain)
    sprt_decision = "CONTINUE"
    active_looks = min(4, len(log_r))
    for k in range(1, active_looks + 1):
        nk = max(1, int(math.ceil(len(log_r) * k / active_looks)))
        sub = log_r[:nk]
        excess = statistics.fmean(sub) - thresh
        upper = 2.024 / math.sqrt(k / 4.0)
        lower = -1.645 / math.sqrt(k / 4.0)
        if nk >= 2:
            sd = statistics.stdev(sub)
            z = (float("inf") if excess > 0 else (float("-inf") if excess < 0 else 0.0)) if sd == 0.0 else excess / (sd / math.sqrt(nk))
        else:
            z = 0.0
        if z >= upper:
            sprt_decision = "ACCEPT"
            break
        if z <= lower or k == 4:
            sprt_decision = "REJECT"
            break

    boot_pass = ci_low > min_gain
    return InterleavedGateResult(len(pairs), len(kept), tm, ci_low, ci_high, boot_pass, sprt_decision, boot_pass and sprt_decision == "ACCEPT")


@dataclass(frozen=True)
class KldGateResult:
    num_positions: int
    mean_kld: float
    p99_9_kld: float
    max_kld: float
    top1_match: float
    tier: str
    passed: bool


def _log_softmax(logits: Sequence[float]) -> tuple[list[float], int]:
    mx = max(logits)
    argmax = logits.index(mx)
    log_z = mx + math.log(sum(math.exp(v - mx) for v in logits))
    return [v - log_z for v in logits], argmax


def evaluate_kld_pairs(ref_seq: Sequence[Sequence[float]], cand_seq: Sequence[Sequence[float]]) -> KldGateResult:
    if len(ref_seq) != len(cand_seq) or not ref_seq:
        raise ValueError("Mismatched or empty logit sequences")
    klds: list[float] = []
    hits = 0
    for r, c in zip(ref_seq, cand_seq):
        lp, rt = _log_softmax(r)
        lq, ct = _log_softmax(c)
        kl = max(0.0, sum(math.exp(p) * (p - q) for p, q in zip(lp, lq)))
        klds.append(kl)
        if rt == ct:
            hits += 1
    sk = sorted(klds)
    mean_kl = statistics.fmean(klds)
    p999 = _percentile(sk, 0.999)
    top1 = hits / len(klds)
    tail_ok = p999 <= KLD_P999_MAX and top1 >= KLD_TOP1_MATCH_MIN
    if mean_kl <= KLD_GOLD_MEAN_MAX and tail_ok:
        tier, passed = "GOLD", True
    elif mean_kl <= KLD_SILVER_MEAN_MAX and tail_ok:
        tier, passed = "SILVER", False
    else:
        tier, passed = "FAIL", False
    return KldGateResult(len(klds), mean_kl, p999, sk[-1], top1, tier, passed)


def kld_deterministic_bundle() -> dict[str, Any]:
    return {"env": dict(KLD_DETERMINISTIC_ENV), "cli_args": list(KLD_DETERMINISTIC_CLI_ARGS)}


def _max_nonoverlapping_ngram_repeats(text: str, n: int = 32) -> int:
    if len(text) < n * 2:
        return 1
    counts: dict[str, int] = {}
    last_end: dict[str, int] = {}
    best = 1
    for i in range(0, len(text) - n + 1):
        gram = text[i : i + n]
        if i >= last_end.get(gram, 0):
            c = counts.get(gram, 0) + 1
            counts[gram] = c
            last_end[gram] = i + n
            if c > best:
                best = c
    return best


@dataclass(frozen=True)
class FastGateRecordResult:
    record_id: str
    non_jis_hanzi: list[str]
    hangul_count: int
    bopomofo_count: int
    zh_func_word_matches: list[str]
    max_32gram_repeats: int
    loop_detected: bool
    register_consistency: float
    overthink_marker_rate: float
    elapsed_ms: float
    passed: bool
    failure_reasons: list[str] = field(default_factory=list)


def evaluate_ja_watchdog(text: str, *, record_id: str = "0") -> FastGateRecordResult:
    t0 = time.perf_counter()
    hangul_n = len(_RE_HANGUL.findall(text))
    bopomofo_n = len(_RE_BOPOMOFO.findall(text))
    zh_matches = _RE_ZH_FUNC_WORDS.findall(text)

    non_jis: list[str] = []
    try:
        text.encode("cp932")
    except UnicodeEncodeError:
        jis_set = _get_jis_hanzi_set()
        seen: set[str] = set()
        for ch in _RE_CJK_IDEOGRAPH.findall(text):
            if ch not in jis_set and ch not in seen:
                seen.add(ch)
                non_jis.append(ch)

    max_rep = _max_nonoverlapping_ngram_repeats(text, 32)
    loop_det = max_rep >= 3

    prose = _RE_CODE_FENCE.sub("", text)
    polite = len(_RE_POLITE_END.findall(prose))
    plain = len(_RE_PLAIN_END.findall(prose))
    tot_end = polite + plain
    reg_cons = (max(polite, plain) / tot_end) if tot_end > 0 else 1.0

    sentences = max(1, len([s for s in _RE_SENTENCE_SPLIT.split(prose) if s.strip()]))
    overthink_n = len(_RE_OVERTHINK.findall(text))
    overthink_rate = overthink_n / sentences

    reasons: list[str] = []
    if non_jis:
        reasons.append(f"non_jis_hanzi={''.join(non_jis[:8])}")
    if hangul_n:
        reasons.append(f"hangul={hangul_n}")
    if bopomofo_n:
        reasons.append(f"bopomofo={bopomofo_n}")
    if zh_matches:
        reasons.append(f"zh_func_words={zh_matches[:4]}")
    if loop_det:
        reasons.append(f"32gram_loop={max_rep}")
    if tot_end >= 2 and reg_cons < 0.85:
        reasons.append(f"register_consistency={reg_cons:.2f}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return FastGateRecordResult(
        record_id=record_id,
        non_jis_hanzi=non_jis,
        hangul_count=hangul_n,
        bopomofo_count=bopomofo_n,
        zh_func_word_matches=zh_matches,
        max_32gram_repeats=max_rep,
        loop_detected=loop_det,
        register_consistency=round(reg_cons, 4),
        overthink_marker_rate=round(overthink_rate, 4),
        elapsed_ms=round(elapsed_ms, 4),
        passed=not reasons,
        failure_reasons=reasons,
    )


def _emit_json(payload: Any, out_path: Path | None) -> None:
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_gate.py")
    parser.add_argument("--mode", choices=("bench", "kld", "fast-gate", "full"), default="bench")
    parser.add_argument("--kld-deterministic", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--power-preset", choices=tuple(POWER_PRESETS.keys()), default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--ja", type=float)
    parser.add_argument("--code", type=float)
    parser.add_argument("--p16k", type=float)
    parser.add_argument("--gpu-w", type=float)
    parser.add_argument("--cpu-w", type=float)
    parser.add_argument("--input", type=Path)
    args = parser.parse_args(argv)

    if args.kld_deterministic:
        _emit_json(kld_deterministic_bundle(), args.out)
        return 0
    if args.baseline_only:
        ja = args.ja if args.ja is not None else REF_JA_TOK_S
        code = args.code if args.code is not None else REF_CODE_TOK_S
        p16k = args.p16k if args.p16k is not None else REF_P16K_TOK_S
        payload: dict[str, Any] = {
            "mode": "baseline_only",
            "baseline": {
                "ja_toks": ja,
                "code_toks": code,
                "p16k_toks": p16k,
                "s_40_40_20": round(compute_composite_score(ja, code, p16k), 5),
            },
            "kld_deterministic": kld_deterministic_bundle(),
        }
        if args.power_preset is not None:
            pw, jpy = compute_preset_jpy_per_1m_out(args.power_preset, ja)
            payload["baseline"]["power_preset"] = args.power_preset
            payload["baseline"]["wall_power_w"] = round(pw, 2)
            payload["baseline"]["jpy_per_1m_out"] = round(jpy, 3)
        elif args.gpu_w is not None and args.cpu_w is not None:
            pw, jpy = compute_jpy_per_1m_out(args.gpu_w, args.cpu_w, ja)
            payload["baseline"]["wall_power_w"] = round(pw, 2)
            payload["baseline"]["jpy_per_1m_out"] = round(jpy, 3)
        _emit_json(payload, args.out)
        return 0
    if args.mode == "bench":
        out: dict[str, Any] = {}
        if args.ja and args.code and args.p16k:
            out["s_40_40_20"] = round(compute_composite_score(args.ja, args.code, args.p16k), 5)
        if args.power_preset is not None and args.ja:
            pw, jpy = compute_preset_jpy_per_1m_out(args.power_preset, args.ja)
            out["power_preset"] = args.power_preset
            out["wall_power_w"] = round(pw, 2)
            out["jpy_per_1m_out"] = round(jpy, 3)
        elif args.gpu_w is not None and args.cpu_w is not None and args.ja:
            pw, jpy = compute_jpy_per_1m_out(args.gpu_w, args.cpu_w, args.ja)
            out["wall_power_w"] = round(pw, 2)
            out["jpy_per_1m_out"] = round(jpy, 3)
        _emit_json(out, args.out)
        return 0
    if args.mode == "fast-gate" and args.input:
        recs = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
        results = [evaluate_ja_watchdog(r.get("text", ""), record_id=str(r.get("id", i))) for i, r in enumerate(recs)]
        ok = all(r.passed for r in results)
        _emit_json({"passed": ok, "records": [asdict(r) for r in results]}, args.out)
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
