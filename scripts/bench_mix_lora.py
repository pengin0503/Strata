#!/usr/bin/env python3
"""RX 7800 XT A/B/C LoRA benchmark & KLD verification runner for ``strata-mix``.

Python 3 standard library only. Reuses the exact RX 7800 XT (16 GiB, ROCm 10.2)
invariants from ``terminal/serve/mix_serve_adapter.py``:
- ``STRATA_DRIVE_TEMP`` unset (0-SSD invariant)
- ``STRATA_HC_Q8=0`` and ``STRATA_KV_FP8=0``
- Dual-OS VRAM caps: ``14848`` (win11-wddm) / ``15360`` (linux-display) /
  ``15872`` (linux-headless) with 512 MiB safety margin
- ``estimate_lora_vram_mib`` and dynamic prefill chunk step-down
"""

from __future__ import annotations

import argparse
import array
import json
import math
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from terminal.serve.mix_serve_adapter import (  # noqa: E402
    OS_VRAM_CAPS_MIB,
    PEAK_VRAM_SAFETY_MARGIN_MIB,
    LoraAdapterSpec,
    MixServeBudget,
    build_mix_serve_plan,
    compute_mix_vram_budget,
    estimate_lora_vram_mib,
    format_lora_env_specs,
    get_safe_cap_mib,
    normalize_lora_specs,
    normalize_os_profile,
    select_kv_format,
)

DEFAULT_PROMPT_IDS = "151644,872,198,108386,151645,198,151644,77091,198"
_CSV_INT_RE = re.compile(r"^\s*\d+(?:\s*,\s*\d+)*\s*$")

DEFAULT_LORA_DIR = "models/loras"
DEFAULT_KLD_WARN_THRESHOLD = 0.15  # nats

# Built-in +α multi-LoRA stacking benchmark suite profiles for RX 7800 XT strata-mix.
# Each adapter entry is (filename, scale, estimated_vram_mib).
STACK_BENCH_PROFILES: Dict[str, Dict[str, object]] = {
    "base": {
        "description": "No-LoRA baseline (ΔKLD=0.0 reference)",
        "adapters": (),
    },
    "ja_fix_omp": {
        "description": "Japanese-Fix + omp-v3 standard 2-LoRA stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
        ),
    },
    "ja_fix_omp_swiftfly_stem": {
        "description": "Japanese-Fix + omp-v3 + Swiftfly 2.0 + STEM RFT v4 + CoT-Compress stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7, 43.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
    },
    "ja_fix_omp_coding_max": {
        "description": "Japanese-Fix + omp-v3 + Pi-Coding + CoT-Compress coding stack",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
        ),
    },
    "ja_fix_omp_all_alpha": {
        "description": "All 7 +α LoRAs full stack (upper-bound VRAM & interference stress test)",
        "adapters": (
            ("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0, 240.0),
            ("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8, 48.0),
            ("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7, 43.0),
            ("qwen4_stem_rft_v4.gguf", 0.5, 1.0),
            ("qwen4_cot_compress_rft.gguf", 0.8, 2.0),
            ("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.5, 138.0),
            ("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5, 48.0),
        ),
    },
}

# Regexes matching strata-mix stdout metrics (engine/src/mix/mix_main.cpp).
_RE_PREFILL_FULL = re.compile(
    r"Prefill\s*:\s*(\d+)\s+toks\s+in\s+([\d.]+)\s+ms\s+\([\d.]+\s+ms/tok,\s*([\d.]+)\s+tok/s\)",
    re.IGNORECASE,
)
_RE_PREFILL_SHORT = re.compile(
    r"(?:^|\b)(?:PP|Prefill)\s*[:=]\s*([\d.]+)\s*tok/s",
    re.IGNORECASE | re.MULTILINE,
)
_RE_DECODE_FULL = re.compile(
    r"Decode\s*:\s*(\d+)\s+toks(?:\s+\(\d+\s+steps\))?\s+in\s+([\d.]+)\s+ms\s+\([\d.]+\s+ms/tok,\s*([\d.]+)\s+tok/s\)",
    re.IGNORECASE,
)
_RE_DECODE_SHORT = re.compile(
    r"(?:^|\b)(?:TG|Decode)\s*[:=]\s*([\d.]+)\s*tok/s",
    re.IGNORECASE | re.MULTILINE,
)
_RE_SPEC = re.compile(
    r"Spec\s*:.*?avg_tok/round=([\d.]+).*?accept=([\d.]+)%",
    re.IGNORECASE,
)
_RE_SPEC_ACCEPT_ONLY = re.compile(
    r"(?:MTP\s+)?accept(?:ance)?(?:\s+rate)?\s*[:=]\s*([\d.]+)%",
    re.IGNORECASE,
)
_RE_VRAM_USED = re.compile(
    r"(?:PRE-LOAD VRAM|POST-INIT VRAM|dynamic ubatch|Peak VRAM|PEAK VRAM)[^:\n]*?[:=]?\s*(?:used=)?([\d.]+)\s*MiB",
    re.IGNORECASE,
)
_RE_PEAK_VRAM_KV = re.compile(
    r"peak_vram_mib\s*=\s*([\d.]+)",
    re.IGNORECASE,
)
_RE_LORA_TOTAL_VRAM = re.compile(
    r"LORA LOADED:.*?total_vram=([\d.]+)\s*MiB",
    re.IGNORECASE,
)
_RE_GGUF_LORA_VRAM = re.compile(
    r"GGUF LORA LOADED\s*\[\d+\]:.*?\+([\d.]+)\s*MiB\s+FP16\s+VRAM",
    re.IGNORECASE,
)
_RE_ZERO_SSD = re.compile(
    r"0-SSD\s*:\s*pswpin_delta=(\d+),\s*pswpout_delta=(\d+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class BenchCase:
    name: str
    loras: Tuple[LoraAdapterSpec, ...] = ()


@dataclass(frozen=True)
class BenchCommandPlan:
    case_name: str
    argv: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]
    budget: MixServeBudget
    loras: Tuple[LoraAdapterSpec, ...] = ()
    logits_path: Optional[str] = None


@dataclass(frozen=True)
class LogitsComparison:
    vocab_size: int
    kld: float
    base_top1: int
    cand_top1: int
    top1_match: bool
    max_logit_diff: float
    mean_abs_logit_diff: float


@dataclass(frozen=True)
class ParsedMetrics:
    pp_tok_s: Optional[float] = None
    pp_ms: Optional[float] = None
    pp_tokens: Optional[int] = None
    tg_tok_s: Optional[float] = None
    tg_ms: Optional[float] = None
    tg_tokens: Optional[int] = None
    peak_vram_mib: Optional[float] = None
    lora_vram_mib: Optional[float] = None
    mtp_accept_pct: Optional[float] = None
    mtp_avg_tok_round: Optional[float] = None
    pswpin_delta: Optional[int] = None
    pswpout_delta: Optional[int] = None


@dataclass(frozen=True)
class StackInterferenceReport:
    case_name: str
    adapter_count: int
    kld: Optional[float] = None
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD
    kld_drift_flagged: bool = False
    top1_match: Optional[bool] = None
    base_tg_tokens: Optional[int] = None
    cand_tg_tokens: Optional[int] = None
    token_reduction_ratio: Optional[float] = None
    token_reduction_pct: Optional[float] = None
    pp_tok_s_overhead_pct: Optional[float] = None
    tg_tok_s_overhead_pct: Optional[float] = None
    status: str = "N/A"
    warnings: Tuple[str, ...] = ()


@dataclass
class BenchCaseResult:
    name: str
    loras: List[Dict[str, object]]
    budget: Dict[str, object]
    argv: List[str]
    env_overrides: Dict[str, str]
    unset_env: List[str]
    dry_run: bool
    returncode: Optional[int] = None
    wall_time_s: Optional[float] = None
    metrics: ParsedMetrics = field(default_factory=ParsedMetrics)
    logits_comparison: Optional[LogitsComparison] = None
    deltas_vs_base: Dict[str, Optional[float]] = field(default_factory=dict)
    interference: Optional[StackInterferenceReport] = None
    error: Optional[str] = None


def parse_case_spec(raw: str) -> BenchCase:
    """Parse ``name=path@scale;path2@scale2`` into a ``BenchCase``."""
    text = (raw or "").strip()
    if "=" not in text:
        raise ValueError(
            f"Invalid --case spec {raw!r}: expected 'name=path@scale;path2@scale2'."
        )
    name, rhs = text.split("=", 1)
    name = name.strip()
    if not name:
        raise ValueError(f"Invalid --case spec {raw!r}: case name must be non-empty.")
    specs = normalize_lora_specs(rhs.strip()) if rhs.strip() else ()
    return BenchCase(name=name, loras=specs)


def build_cases_from_stack_profiles(
    profile_names: Optional[Sequence[str]] = None,
    *,
    lora_dir: str = DEFAULT_LORA_DIR,
) -> List[BenchCase]:
    """Expand built-in ``STACK_BENCH_PROFILES`` names into ordered ``BenchCase`` objects.

    Always ensures ``base`` is first. Passing ``None`` or ``["all"]`` expands all
    registered profiles in canonical order.
    """
    requested: List[str] = []
    if profile_names is None:
        requested = list(STACK_BENCH_PROFILES.keys())
    else:
        for item in profile_names:
            for token in str(item).split(","):
                name = token.strip()
                if not name:
                    continue
                if name.lower() == "all":
                    requested.extend(STACK_BENCH_PROFILES.keys())
                else:
                    requested.append(name)
        if not requested:
            requested = list(STACK_BENCH_PROFILES.keys())

    ordered_names: List[str] = ["base"]
    seen = {"base"}
    for name in requested:
        if name not in STACK_BENCH_PROFILES:
            valid = ", ".join(STACK_BENCH_PROFILES.keys())
            raise ValueError(
                f"Unknown stack benchmark profile {name!r}. Valid profiles: {valid}, all"
            )
        if name not in seen:
            seen.add(name)
            ordered_names.append(name)

    base_dir = Path(lora_dir) if lora_dir else Path(DEFAULT_LORA_DIR)
    cases: List[BenchCase] = []
    for name in ordered_names:
        profile = STACK_BENCH_PROFILES[name]
        raw_adapters = profile.get("adapters", ())
        specs: List[LoraAdapterSpec] = []
        for entry in raw_adapters:  # type: ignore[union-attr]
            fname, scale, vram_mib = entry
            specs.append(
                LoraAdapterSpec(
                    path=str(base_dir / str(fname)),
                    scale=float(scale),
                    vram_mib=float(vram_mib),
                )
            )
        cases.append(BenchCase(name=name, loras=tuple(specs)))
    return cases


def build_case_list(
    raw_cases: Optional[Sequence[str]],
    *,
    stack_profiles: Optional[Sequence[str]] = None,
    lora_dir: str = DEFAULT_LORA_DIR,
) -> List[BenchCase]:
    """Build ordered benchmark cases always starting with ``base`` (no LoRA)."""
    if stack_profiles:
        cases = build_cases_from_stack_profiles(stack_profiles, lora_dir=lora_dir)
        seen = {c.name for c in cases}
    else:
        cases = [BenchCase(name="base", loras=())]
        seen = {"base"}

    for raw in raw_cases or ():
        parsed = parse_case_spec(raw)
        if parsed.name == "base":
            if parsed.loras:
                raise ValueError(
                    "Case name 'base' is reserved for the no-LoRA baseline (ΔKLD=0.0)."
                )
            continue
        if parsed.name in seen:
            raise ValueError(f"Duplicate benchmark case name: {parsed.name!r}")
        seen.add(parsed.name)
        cases.append(parsed)
    return cases


def extract_strata_env_overrides(env: Mapping[str, str]) -> Dict[str, str]:
    """Return sorted ``STRATA_*`` environment variables for display/reporting."""
    return {k: env[k] for k in sorted(env) if k.startswith("STRATA_")}


def build_bench_command(
    case: BenchCase,
    *,
    binary_path: str,
    model_path: str,
    ple_path: str = "",
    mtp_path: str = "",
    spec_mode: str = "auto",
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    n_gen: int = 64,
    prompt: str = DEFAULT_PROMPT_IDS,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    dump_logits_path: Optional[str] = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> BenchCommandPlan:
    """Build sanitized ``strata-mix`` CLI command and env enforcing RX 7800 XT invariants."""
    if n_gen <= 0:
        raise ValueError(f"n_gen must be positive, got {n_gen!r}")

    # Reuse mix_serve_adapter.build_mix_serve_plan as the single source of truth
    # for RX 7800 XT invariants, LoRA VRAM estimation, and Dual-OS budget math.
    serve_plan = build_mix_serve_plan(
        binary_path=binary_path,
        model_path=model_path,
        ple_path=ple_path,
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        temperature=0.0,
        enable_mtp_rejection_sampling=False,
        requested_prefill_chunk=requested_prefill_chunk,
        use_hip_graph=use_hip_graph,
        loras=case.loras,
        base_env=base_env,
    )

    argv: List[str] = [
        binary_path,
        "--model",
        model_path,
    ]
    if ple_path:
        argv.extend(["--ple", ple_path])

    argv.extend(
        [
            "--ctx",
            str(n_ctx),
            "--kv",
            serve_plan.budget.kv_format,
            "--graph",
            "1" if use_hip_graph else "0",
            "--max-tokens",
            str(n_gen),
        ]
    )

    if mtp_path:
        argv.extend(["--mtp", mtp_path, "--spec", spec_mode])
    elif "--mtp" in serve_plan.argv:
        idx = serve_plan.argv.index("--mtp")
        if idx + 1 < len(serve_plan.argv):
            argv.extend(["--mtp", serve_plan.argv[idx + 1], "--spec", spec_mode])

    prompt_str = (prompt or DEFAULT_PROMPT_IDS).strip()
    if _CSV_INT_RE.match(prompt_str):
        normalized_ids = ",".join(tok.strip() for tok in prompt_str.split(",") if tok.strip())
        argv.extend(["--ids", normalized_ids])
    elif os.path.isfile(prompt_str):
        argv.extend(["--ids-file", prompt_str])
    else:
        argv.extend(["--prompt", prompt_str])

    for spec in serve_plan.loras:
        if abs(spec.scale - 1.0) < 1e-6:
            argv.extend(["--lora", spec.path])
        else:
            argv.extend(["--lora-scaled", spec.path, f"{spec.scale:g}"])

    if dump_logits_path:
        argv.extend(["--dump-logits", dump_logits_path])

    env = dict(serve_plan.env)
    env.pop("STRATA_DRIVE_TEMP", None)

    return BenchCommandPlan(
        case_name=case.name,
        argv=argv,
        env=env,
        unset_env=serve_plan.unset_env,
        budget=serve_plan.budget,
        loras=serve_plan.loras,
        logits_path=dump_logits_path,
    )


def load_fp32_logits(path: str) -> array.array:
    """Load raw little-endian FP32 logits dumped by ``strata-mix --dump-logits``."""
    raw = Path(path).read_bytes()
    if not raw:
        raise ValueError(f"Logits file is empty: {path}")
    if len(raw) % 4 != 0:
        raise ValueError(
            f"Logits file size ({len(raw)} bytes) is not a multiple of 4 (FP32): {path}"
        )
    vals = array.array("f")
    vals.frombytes(raw)
    if sys.byteorder != "little":
        vals.byteswap()
    return vals


def compute_logits_kld(
    base_logits: Sequence[float],
    cand_logits: Sequence[float],
) -> LogitsComparison:
    """Compute exact numerically-stable KL-divergence ``sum p * log(p / q)``.

    Uses log-softmax over ``base_logits`` (``p``) and ``cand_logits`` (``q``),
    plus top-1 token agreement and max/mean absolute logit differences.
    """
    n = len(base_logits)
    if n == 0:
        raise ValueError("Logits sequences must be non-empty.")
    if len(cand_logits) != n:
        raise ValueError(
            f"Logits length mismatch: base={n}, cand={len(cand_logits)}"
        )

    max_b = float("-inf")
    max_c = float("-inf")
    base_top1 = 0
    cand_top1 = 0
    max_diff = 0.0
    abs_diffs: List[float] = []

    for i in range(n):
        b = float(base_logits[i])
        c = float(cand_logits[i])
        if not (math.isfinite(b) and math.isfinite(c)):
            raise ValueError(f"Non-finite logit encountered at index {i}: base={b!r}, cand={c!r}")
        if b > max_b:
            max_b = b
            base_top1 = i
        if c > max_c:
            max_c = c
            cand_top1 = i
        d = abs(b - c)
        abs_diffs.append(d)
        if d > max_diff:
            max_diff = d

    mean_abs_diff = math.fsum(abs_diffs) / float(n)

    if max_diff == 0.0:
        return LogitsComparison(
            vocab_size=n,
            kld=0.0,
            base_top1=base_top1,
            cand_top1=cand_top1,
            top1_match=(base_top1 == cand_top1),
            max_logit_diff=0.0,
            mean_abs_logit_diff=0.0,
        )

    sum_exp_b = math.fsum(math.exp(float(b) - max_b) for b in base_logits)
    sum_exp_c = math.fsum(math.exp(float(c) - max_c) for c in cand_logits)
    lse_b = max_b + math.log(sum_exp_b)
    lse_c = max_c + math.log(sum_exp_c)

    kld_terms: List[float] = []
    for i in range(n):
        log_p = float(base_logits[i]) - lse_b
        log_q = float(cand_logits[i]) - lse_c
        p = math.exp(log_p)
        if p > 0.0:
            kld_terms.append(p * (log_p - log_q))

    kld = math.fsum(kld_terms)
    if kld < 0.0 and kld > -1e-12:
        kld = 0.0

    return LogitsComparison(
        vocab_size=n,
        kld=kld,
        base_top1=base_top1,
        cand_top1=cand_top1,
        top1_match=(base_top1 == cand_top1),
        max_logit_diff=max_diff,
        mean_abs_logit_diff=mean_abs_diff,
    )


def compare_logits_files(base_path: str, cand_path: str) -> LogitsComparison:
    """Load two raw FP32 logit dumps and compute ΔKLD + top-1 agreement."""
    base_logits = load_fp32_logits(base_path)
    cand_logits = load_fp32_logits(cand_path)
    return compute_logits_kld(base_logits, cand_logits)


def parse_strata_mix_stdout(output: str) -> ParsedMetrics:
    """Parse PP tok/s, TG tok/s, peak VRAM MiB, and MTP acceptance from stdout/stderr."""
    pp_tok_s: Optional[float] = None
    pp_ms: Optional[float] = None
    pp_tokens: Optional[int] = None
    tg_tok_s: Optional[float] = None
    tg_ms: Optional[float] = None
    tg_tokens: Optional[int] = None
    mtp_accept_pct: Optional[float] = None
    mtp_avg_tok_round: Optional[float] = None
    pswpin_delta: Optional[int] = None
    pswpout_delta: Optional[int] = None

    m_pp = _RE_PREFILL_FULL.search(output)
    if m_pp:
        pp_tokens = int(m_pp.group(1))
        pp_ms = float(m_pp.group(2))
        pp_tok_s = float(m_pp.group(3))
    else:
        m_pp_short = _RE_PREFILL_SHORT.search(output)
        if m_pp_short:
            pp_tok_s = float(m_pp_short.group(1))

    m_tg = _RE_DECODE_FULL.search(output)
    if m_tg:
        tg_tokens = int(m_tg.group(1))
        tg_ms = float(m_tg.group(2))
        tg_tok_s = float(m_tg.group(3))
    else:
        m_tg_short = _RE_DECODE_SHORT.search(output)
        if m_tg_short:
            tg_tok_s = float(m_tg_short.group(1))

    m_spec = _RE_SPEC.search(output)
    if m_spec:
        mtp_avg_tok_round = float(m_spec.group(1))
        mtp_accept_pct = float(m_spec.group(2))
    else:
        m_acc = _RE_SPEC_ACCEPT_ONLY.search(output)
        if m_acc:
            mtp_accept_pct = float(m_acc.group(1))

    vram_samples: List[float] = [float(m.group(1)) for m in _RE_VRAM_USED.finditer(output)]
    vram_samples.extend(float(m.group(1)) for m in _RE_PEAK_VRAM_KV.finditer(output))
    peak_vram_mib = max(vram_samples) if vram_samples else None

    lora_vram_mib: Optional[float] = None
    total_lora_matches = list(_RE_LORA_TOTAL_VRAM.finditer(output))
    if total_lora_matches:
        lora_vram_mib = float(total_lora_matches[-1].group(1))
    else:
        gguf_matches = [float(m.group(1)) for m in _RE_GGUF_LORA_VRAM.finditer(output)]
        if gguf_matches:
            lora_vram_mib = round(math.fsum(gguf_matches), 2)

    m_ssd = _RE_ZERO_SSD.search(output)
    if m_ssd:
        pswpin_delta = int(m_ssd.group(1))
        pswpout_delta = int(m_ssd.group(2))

    return ParsedMetrics(
        pp_tok_s=pp_tok_s,
        pp_ms=pp_ms,
        pp_tokens=pp_tokens,
        tg_tok_s=tg_tok_s,
        tg_ms=tg_ms,
        tg_tokens=tg_tokens,
        peak_vram_mib=peak_vram_mib,
        lora_vram_mib=lora_vram_mib,
        mtp_accept_pct=mtp_accept_pct,
        mtp_avg_tok_round=mtp_avg_tok_round,
        pswpin_delta=pswpin_delta,
        pswpout_delta=pswpout_delta,
    )


def _pct_delta(base_val: Optional[float], cand_val: Optional[float]) -> Optional[float]:
    if base_val is None or cand_val is None or base_val == 0.0:
        return None
    return round(((cand_val - base_val) / base_val) * 100.0, 2)


def compute_deltas_vs_base(
    base: BenchCaseResult,
    cand: BenchCaseResult,
) -> Dict[str, Optional[float]]:
    """Compute percentage deltas vs ``base`` for key throughput/VRAM/MTP metrics."""
    peak_delta_mib: Optional[float] = None
    if base.metrics.peak_vram_mib is not None and cand.metrics.peak_vram_mib is not None:
        peak_delta_mib = round(cand.metrics.peak_vram_mib - base.metrics.peak_vram_mib, 2)

    return {
        "pp_tok_s_pct": _pct_delta(base.metrics.pp_tok_s, cand.metrics.pp_tok_s),
        "tg_tok_s_pct": _pct_delta(base.metrics.tg_tok_s, cand.metrics.tg_tok_s),
        "peak_vram_mib_pct": _pct_delta(base.metrics.peak_vram_mib, cand.metrics.peak_vram_mib),
        "peak_vram_delta_mib": peak_delta_mib,
        "mtp_accept_pct_delta": (
            round(cand.metrics.mtp_accept_pct - base.metrics.mtp_accept_pct, 2)
            if (base.metrics.mtp_accept_pct is not None and cand.metrics.mtp_accept_pct is not None)
            else None
        ),
        "mtp_accept_rel_pct": _pct_delta(base.metrics.mtp_accept_pct, cand.metrics.mtp_accept_pct),
    }


def _extract_case_fields(
    entry: object,
) -> Tuple[str, int, Dict[str, object], Optional[Dict[str, object]]]:
    """Extract (name, adapter_count, metrics_dict, logits_comparison_dict) from BenchCaseResult or dict."""
    if isinstance(entry, BenchCaseResult):
        return (
            entry.name,
            len(entry.loras),
            asdict(entry.metrics),
            asdict(entry.logits_comparison) if entry.logits_comparison is not None else None,
        )
    if isinstance(entry, Mapping):
        name = str(entry.get("name", ""))
        loras = entry.get("loras") or []
        adapter_count = len(loras) if isinstance(loras, Sequence) else 0
        raw_metrics = entry.get("metrics")
        if isinstance(raw_metrics, ParsedMetrics):
            metrics_dict = asdict(raw_metrics)
        elif isinstance(raw_metrics, Mapping):
            metrics_dict = dict(raw_metrics)
        else:
            metrics_dict = {}
        raw_lc = entry.get("logits_comparison")
        if isinstance(raw_lc, LogitsComparison):
            lc_dict: Optional[Dict[str, object]] = asdict(raw_lc)
        elif isinstance(raw_lc, Mapping):
            lc_dict = dict(raw_lc)
        else:
            lc_dict = None
        return name, adapter_count, metrics_dict, lc_dict
    raise TypeError(f"Expected BenchCaseResult or Mapping, got {type(entry).__name__}")


def evaluate_stack_interference(
    base: object,
    cand: object,
    *,
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD,
) -> StackInterferenceReport:
    """Evaluate multi-LoRA stacking interference, ΔKLD drift, token reduction, and tok/s overhead.

    - Flags ``kld_drift_flagged=True`` when ``ΔKLD > kld_warn_threshold`` (default 0.15 nats).
    - Computes ``token_reduction_ratio = (base_tg_tokens - cand_tg_tokens) / base_tg_tokens``
      (positive means CoT/output token compression; negative means longer output).
    - Computes ``pp_tok_s_overhead_pct`` and ``tg_tok_s_overhead_pct`` as percentage throughput
      drop vs ``base`` (positive means slower / overhead; negative means faster).
    """
    if not math.isfinite(kld_warn_threshold) or kld_warn_threshold < 0.0:
        raise ValueError(
            f"kld_warn_threshold must be finite and non-negative, got {kld_warn_threshold!r}"
        )

    _base_name, _base_cnt, base_m, _base_lc = _extract_case_fields(base)
    cand_name, cand_cnt, cand_m, cand_lc = _extract_case_fields(cand)

    kld: Optional[float] = None
    top1_match: Optional[bool] = None
    if cand_lc is not None:
        if cand_lc.get("kld") is not None:
            kld = float(cand_lc["kld"])  # type: ignore[arg-type]
        if cand_lc.get("top1_match") is not None:
            top1_match = bool(cand_lc["top1_match"])

    kld_drift_flagged = kld is not None and kld > kld_warn_threshold

    base_tg_tokens = (
        int(base_m["tg_tokens"]) if base_m.get("tg_tokens") is not None else None  # type: ignore[arg-type]
    )
    cand_tg_tokens = (
        int(cand_m["tg_tokens"]) if cand_m.get("tg_tokens") is not None else None  # type: ignore[arg-type]
    )
    token_reduction_ratio: Optional[float] = None
    token_reduction_pct: Optional[float] = None
    if base_tg_tokens is not None and cand_tg_tokens is not None and base_tg_tokens > 0:
        raw_ratio = (base_tg_tokens - cand_tg_tokens) / float(base_tg_tokens)
        token_reduction_ratio = round(raw_ratio, 4)
        token_reduction_pct = round(raw_ratio * 100.0, 2)

    base_pp = float(base_m["pp_tok_s"]) if base_m.get("pp_tok_s") is not None else None  # type: ignore[arg-type]
    cand_pp = float(cand_m["pp_tok_s"]) if cand_m.get("pp_tok_s") is not None else None  # type: ignore[arg-type]
    pp_overhead_pct: Optional[float] = None
    if base_pp is not None and cand_pp is not None and base_pp > 0.0:
        pp_overhead_pct = round(((base_pp - cand_pp) / base_pp) * 100.0, 2)

    base_tg = float(base_m["tg_tok_s"]) if base_m.get("tg_tok_s") is not None else None  # type: ignore[arg-type]
    cand_tg = float(cand_m["tg_tok_s"]) if cand_m.get("tg_tok_s") is not None else None  # type: ignore[arg-type]
    tg_overhead_pct: Optional[float] = None
    if base_tg is not None and cand_tg is not None and base_tg > 0.0:
        tg_overhead_pct = round(((base_tg - cand_tg) / base_tg) * 100.0, 2)

    warnings: List[str] = []
    if kld_drift_flagged and kld is not None:
        warnings.append(
            f"Excessive ΔKLD drift: {kld:.6f} nats > threshold {kld_warn_threshold:.4f} nats"
        )

    if warnings:
        status = "WARN"
    elif (
        kld is not None
        or token_reduction_ratio is not None
        or pp_overhead_pct is not None
        or tg_overhead_pct is not None
    ):
        status = "PASS"
    else:
        status = "N/A"

    return StackInterferenceReport(
        case_name=cand_name,
        adapter_count=cand_cnt,
        kld=kld,
        kld_warn_threshold=kld_warn_threshold,
        kld_drift_flagged=kld_drift_flagged,
        top1_match=top1_match,
        base_tg_tokens=base_tg_tokens,
        cand_tg_tokens=cand_tg_tokens,
        token_reduction_ratio=token_reduction_ratio,
        token_reduction_pct=token_reduction_pct,
        pp_tok_s_overhead_pct=pp_overhead_pct,
        tg_tok_s_overhead_pct=tg_overhead_pct,
        status=status,
        warnings=tuple(warnings),
    )


def _fmt_metric_with_delta(
    val: Optional[float],
    delta_pct: Optional[float],
    *,
    decimals: int = 1,
    suffix: str = "",
    is_base: bool = False,
) -> str:
    if val is None:
        return "-"
    base_str = f"{val:.{decimals}f}{suffix}"
    if is_base or delta_pct is None:
        return base_str
    return f"{base_str} ({delta_pct:+.2f}%)"


def render_markdown_report(report: Mapping[str, object]) -> str:
    """Render a clean Markdown comparison table and optional dry-run command sheet."""
    meta = report.get("meta", {})
    assert isinstance(meta, Mapping)
    cases = report.get("cases", [])
    assert isinstance(cases, Sequence)

    lines: List[str] = [
        "# RX 7800 XT `strata-mix` LoRA A/B/C Benchmark Report",
        "",
        (
            f"- **OS Profile**: `{meta.get('os_profile')}` "
            f"(safe cap `{meta.get('safe_cap_mib')} MiB`, "
            f"safety margin `{meta.get('safety_margin_mib', PEAK_VRAM_SAFETY_MARGIN_MIB):.0f} MiB`)"
        ),
        (
            f"- **Config**: `ctx={meta.get('ctx')}`, `kv={meta.get('kv')}`, "
            f"`n_gen={meta.get('n_gen')}`, `dry_run={meta.get('dry_run')}`"
        ),
        (
            "- **Invariants**: `unset STRATA_DRIVE_TEMP`, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`"
        ),
        "",
        (
            "| Case | LoRAs | Est. Peak VRAM (MiB) | Fits | "
            "PP tok/s (Δ%) | TG tok/s (Δ%) | Peak VRAM MiB (Δ%) | "
            "MTP Accept (Δ%) | ΔKLD | Top-1 | Max |Δlogit| |"
        ),
        "|---|---|---:|:---:|---:|---:|---:|---:|---:|:---:|---:|",
    ]

    for entry in cases:
        assert isinstance(entry, Mapping)
        name = str(entry["name"])
        is_base = name == "base"
        loras = entry.get("loras") or []
        if loras:
            lora_desc = "; ".join(
                f"{os.path.basename(str(item['path']))}@{float(item['scale']):g}"
                for item in loras
            )
        else:
            lora_desc = "(none)"

        budget = entry.get("budget") or {}
        est_peak = f"{float(budget.get('estimated_peak_mib', 0.0)):.1f}"
        fits = "PASS" if budget.get("fits_with_margin") else "WARN"

        metrics = entry.get("metrics") or {}
        deltas = entry.get("deltas_vs_base") or {}
        pp_cell = _fmt_metric_with_delta(
            metrics.get("pp_tok_s"), deltas.get("pp_tok_s_pct"), decimals=1, is_base=is_base
        )
        tg_cell = _fmt_metric_with_delta(
            metrics.get("tg_tok_s"), deltas.get("tg_tok_s_pct"), decimals=2, is_base=is_base
        )
        vram_cell = _fmt_metric_with_delta(
            metrics.get("peak_vram_mib"),
            deltas.get("peak_vram_mib_pct"),
            decimals=1,
            is_base=is_base,
        )
        mtp_cell = _fmt_metric_with_delta(
            metrics.get("mtp_accept_pct"),
            deltas.get("mtp_accept_rel_pct"),
            decimals=1,
            suffix="%",
            is_base=is_base,
        )

        lc = entry.get("logits_comparison")
        if lc is not None:
            kld_cell = f"{float(lc['kld']):.6f}"
            top1_cell = "MATCH" if lc.get("top1_match") else f"DIFF ({lc.get('base_top1')}->{lc.get('cand_top1')})"
            max_diff_cell = f"{float(lc['max_logit_diff']):.5f}"
        elif is_base:
            kld_cell = "0.000000"
            top1_cell = "MATCH"
            max_diff_cell = "0.00000"
        else:
            kld_cell = "-"
            top1_cell = "-"
            max_diff_cell = "-"

        lines.append(
            f"| `{name}` | `{lora_desc}` | {est_peak} | {fits} | "
            f"{pp_cell} | {tg_cell} | {vram_cell} | {mtp_cell} | "
            f"{kld_cell} | {top1_cell} | {max_diff_cell} |"
        )

    has_interference = any(
        isinstance(entry, Mapping) and entry.get("interference") is not None
        for entry in cases
    )
    if has_interference:
        threshold = meta.get("kld_warn_threshold", DEFAULT_KLD_WARN_THRESHOLD)
        lines.extend(
            [
                "",
                f"## Multi-LoRA Stack Interference & Overhead (ΔKLD warn > {float(threshold):.2f} nats)",
                "",
                "| Case | Adapters | Status | ΔKLD (nats) | Token Reduction | PP Overhead | TG Overhead | Warnings |",
                "|---|---:|:---:|---:|---:|---:|---:|---|",
            ]
        )
        for entry in cases:
            assert isinstance(entry, Mapping)
            inf = entry.get("interference")
            if not isinstance(inf, Mapping):
                continue
            kld_val = inf.get("kld")
            kld_str = f"{float(kld_val):.6f}" if kld_val is not None else "-"
            tr_ratio = inf.get("token_reduction_ratio")
            tr_pct = inf.get("token_reduction_pct")
            tr_str = (
                f"{float(tr_ratio):.4f} ({float(tr_pct):+.2f}%)"
                if (tr_ratio is not None and tr_pct is not None)
                else "-"
            )
            pp_ov = inf.get("pp_tok_s_overhead_pct")
            pp_ov_str = f"{float(pp_ov):+.2f}%" if pp_ov is not None else "-"
            tg_ov = inf.get("tg_tok_s_overhead_pct")
            tg_ov_str = f"{float(tg_ov):+.2f}%" if tg_ov is not None else "-"
            warns = inf.get("warnings") or []
            warn_str = "; ".join(str(w) for w in warns) if warns else "-"
            lines.append(
                f"| `{inf.get('case_name', entry.get('name'))}` | {int(inf.get('adapter_count', 0))} | "
                f"{inf.get('status', 'N/A')} | {kld_str} | {tr_str} | {pp_ov_str} | {tg_ov_str} | {warn_str} |"
            )

    if meta.get("dry_run"):
        lines.extend(["", "## Dry-Run Sanitized Commands & Environment", ""])
        for entry in cases:
            assert isinstance(entry, Mapping)
            name = str(entry["name"])
            argv = [str(a) for a in entry.get("argv", [])]
            unset_vars = [str(u) for u in entry.get("unset_env", [])]
            env_ov = entry.get("env_overrides") or {}
            budget = entry.get("budget") or {}
            lines.append(f"### Case `{name}`")
            lines.append(
                f"- **VRAM Budget**: resident=`{budget.get('resident_mib')} MiB` "
                f"(LoRA=`+{budget.get('lora_vram_mib')} MiB`), "
                f"chunk=`{budget.get('prefill_chunk')}`, "
                f"est_peak=`{budget.get('estimated_peak_mib')} MiB` / "
                f"cap=`{budget.get('safe_cap_mib')} MiB` "
                f"(fits_with_512m_margin=`{budget.get('fits_with_margin')}`)"
            )
            unset_prefix = " ".join(f"-u {u}" for u in unset_vars)
            key_env_str = " ".join(
                f"{k}={shlex.quote(str(env_ov[k]))}"
                for k in (
                    "STRATA_HC_Q8",
                    "STRATA_KV_FP8",
                    "STRATA_HIP_SAFE_CAP_MIB",
                    "STRATA_MIX_PREFILL_CHUNK",
                )
                if k in env_ov
            )
            lines.append("```bash")
            lines.append(f"env {unset_prefix} {key_env_str} {shlex.join(argv)}".strip())
            lines.append("```")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def run_benchmark_suite(
    cases: Sequence[BenchCase],
    *,
    binary_path: str,
    model_path: str,
    ple_path: str = "",
    mtp_path: str = "",
    spec_mode: str = "auto",
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    n_gen: int = 64,
    prompt: str = DEFAULT_PROMPT_IDS,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    dry_run: bool = False,
    dump_logits: bool = True,
    logits_dir: Optional[str] = None,
    timeout_s: int = 600,
    kld_warn_threshold: float = DEFAULT_KLD_WARN_THRESHOLD,
    base_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, object]:
    """Execute (or dry-run) all A/B/C benchmark cases and return structured report."""
    canonical_profile = normalize_os_profile(os_profile)
    resolved_kv = select_kv_format(n_ctx, kv_format)
    safe_cap = get_safe_cap_mib(canonical_profile)

    temp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    active_logits_dir: Optional[Path] = None
    if dump_logits:
        if logits_dir:
            active_logits_dir = Path(logits_dir)
            if not dry_run:
                active_logits_dir.mkdir(parents=True, exist_ok=True)
        elif dry_run:
            active_logits_dir = Path("<logits_dir>")
        else:
            temp_ctx = tempfile.TemporaryDirectory(prefix="strata_lora_bench_")
            active_logits_dir = Path(temp_ctx.name)

    results: List[BenchCaseResult] = []
    base_logits_file: Optional[str] = None

    try:
        for case in cases:
            logits_path: Optional[str] = None
            if dump_logits and active_logits_dir is not None:
                safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", case.name)
                logits_path = str(active_logits_dir / f"{safe_name}.logits.bin")

            plan = build_bench_command(
                case,
                binary_path=binary_path,
                model_path=model_path,
                ple_path=ple_path,
                mtp_path=mtp_path,
                spec_mode=spec_mode,
                n_ctx=n_ctx,
                kv_format=resolved_kv,
                os_profile=canonical_profile,
                n_gen=n_gen,
                prompt=prompt,
                requested_prefill_chunk=requested_prefill_chunk,
                use_hip_graph=use_hip_graph,
                dump_logits_path=logits_path,
                base_env=base_env if base_env is not None else os.environ,
            )

            entry = BenchCaseResult(
                name=case.name,
                loras=[
                    {"path": sp.path, "scale": sp.scale, "vram_mib": sp.vram_mib}
                    for sp in plan.loras
                ],
                budget=asdict(plan.budget),
                argv=plan.argv,
                env_overrides=extract_strata_env_overrides(plan.env),
                unset_env=list(plan.unset_env),
                dry_run=dry_run,
            )

            if dry_run:
                if case.name == "base":
                    entry.logits_comparison = LogitsComparison(
                        vocab_size=0,
                        kld=0.0,
                        base_top1=0,
                        cand_top1=0,
                        top1_match=True,
                        max_logit_diff=0.0,
                        mean_abs_logit_diff=0.0,
                    )
                results.append(entry)
                continue

            t0 = time.monotonic()
            proc = subprocess.run(
                plan.argv,
                env=plan.env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            entry.wall_time_s = round(time.monotonic() - t0, 3)
            entry.returncode = proc.returncode
            entry.metrics = parse_strata_mix_stdout(proc.stdout or "")
            if proc.returncode != 0:
                tail = (proc.stdout or "").strip().splitlines()[-5:]
                entry.error = f"strata-mix exited with code {proc.returncode}: {' | '.join(tail)}"
            elif logits_path and os.path.isfile(logits_path):
                if case.name == "base":
                    base_logits_file = logits_path
                    base_arr = load_fp32_logits(base_logits_file)
                    entry.logits_comparison = compute_logits_kld(base_arr, base_arr)
                elif base_logits_file and os.path.isfile(base_logits_file):
                    entry.logits_comparison = compare_logits_files(base_logits_file, logits_path)

            results.append(entry)
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()

    if results:
        base_res = results[0]
        for res in results:
            res.deltas_vs_base = compute_deltas_vs_base(base_res, res)
            res.interference = evaluate_stack_interference(
                base_res, res, kld_warn_threshold=kld_warn_threshold
            )

    return {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "os_profile": canonical_profile,
            "safe_cap_mib": safe_cap,
            "safety_margin_mib": PEAK_VRAM_SAFETY_MARGIN_MIB,
            "ctx": n_ctx,
            "kv": resolved_kv,
            "n_gen": n_gen,
            "dry_run": dry_run,
            "kld_warn_threshold": kld_warn_threshold,
            "binary": binary_path,
            "model": model_path,
        },
        "cases": [
            {
                "name": r.name,
                "loras": r.loras,
                "budget": r.budget,
                "argv": r.argv,
                "env_overrides": r.env_overrides,
                "unset_env": r.unset_env,
                "dry_run": r.dry_run,
                "returncode": r.returncode,
                "wall_time_s": r.wall_time_s,
                "metrics": asdict(r.metrics),
                "logits_comparison": asdict(r.logits_comparison) if r.logits_comparison else None,
                "deltas_vs_base": r.deltas_vs_base,
                "interference": asdict(r.interference) if r.interference else None,
                "error": r.error,
            }
            for r in results
        ],
    }


def _write_text_file(path_str: str, content: str) -> None:
    p = Path(path_str)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "RX 7800 XT (16 GiB, ROCm 10.2) A/B/C LoRA benchmark & KLD verifier for strata-mix."
        )
    )
    parser.add_argument(
        "--binary",
        default="./build/strata-mix",
        help="Path to strata-mix binary (default: ./build/strata-mix).",
    )
    parser.add_argument(
        "--model",
        default="models/Qwen4-35B-A3B-mix-s.strata",
        help="Path to base .strata model file.",
    )
    parser.add_argument(
        "--ple",
        default="",
        help="Optional path to PLE file.",
    )
    parser.add_argument(
        "--mtp",
        default="",
        help="Optional path to MTP drafter .strata file.",
    )
    parser.add_argument(
        "--spec",
        default="auto",
        help="MTP speculative mode when --mtp is active (default: auto).",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help=(
            "LoRA benchmark case in 'name=path@scale;path2@scale2' format. "
            "Repeatable; 'base' (no LoRA) is always included automatically."
        ),
    )
    parser.add_argument(
        "--stack-profile",
        action="append",
        default=[],
        metavar="PROFILE",
        help=(
            "Built-in +α stack benchmark profile(s) from STACK_BENCH_PROFILES "
            f"({', '.join(STACK_BENCH_PROFILES.keys())}, or 'all'). "
            "Repeatable or comma-separated."
        ),
    )
    parser.add_argument(
        "--lora-dir",
        default=DEFAULT_LORA_DIR,
        help=f"Base directory for built-in --stack-profile LoRA files (default: {DEFAULT_LORA_DIR}).",
    )
    parser.add_argument(
        "--kld-warn-threshold",
        type=float,
        default=DEFAULT_KLD_WARN_THRESHOLD,
        help=(
            f"ΔKLD drift warning threshold in nats for stack interference checks "
            f"(default: {DEFAULT_KLD_WARN_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--os-profile",
        default="linux-display",
        help=(
            "Dual-OS VRAM cap profile: win11-wddm (14848), linux-display (15360), "
            "linux-headless (15872), or Desktop aliases."
        ),
    )
    parser.add_argument(
        "--ctx",
        type=int,
        default=32768,
        help="Context length (default: 32768).",
    )
    parser.add_argument(
        "--kv",
        default="auto",
        help="KV cache format: auto, fp16, int8, or k8v4 (fp8 is forbidden).",
    )
    parser.add_argument(
        "--n-gen",
        type=int,
        default=64,
        help="Number of generated tokens per benchmark case (default: 64).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT_IDS,
        help="Comma-separated token IDs, path to an IDs file, or prompt text.",
    )
    parser.add_argument(
        "--prefill-chunk",
        type=int,
        default=2048,
        help="Requested prefill chunk upper bound before 512 MiB safety step-down (default: 2048).",
    )
    parser.add_argument(
        "--no-graph",
        action="store_true",
        help="Disable HIP Graph capture (--graph 0).",
    )
    parser.add_argument(
        "--no-dump-logits",
        action="store_true",
        help="Skip --dump-logits during benchmark runs.",
    )
    parser.add_argument(
        "--logits-dir",
        default="",
        help="Optional directory to keep raw FP32 logit dumps instead of a temp dir.",
    )
    parser.add_argument(
        "--compare-logits",
        nargs=2,
        metavar=("BASE_LOGITS", "CAND_LOGITS"),
        help="Standalone mode: compare two raw FP32 logit dumps and print ΔKLD + top-1 agreement.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print sanitized commands, env vars, and VRAM budget predictions without executing strata-mix.",
    )
    parser.add_argument(
        "--json-out",
        default="",
        help="Optional output path for JSON benchmark report.",
    )
    parser.add_argument(
        "--md-out",
        default="",
        help="Optional output path for Markdown benchmark report.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Per-case subprocess timeout in seconds (default: 600).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.compare_logits:
        base_path, cand_path = args.compare_logits
        comp = compare_logits_files(base_path, cand_path)
        payload = {
            "base_logits": base_path,
            "cand_logits": cand_path,
            **asdict(comp),
        }
        if args.json_out:
            _write_text_file(args.json_out, json.dumps(payload, indent=2) + "\n")
        md_lines = [
            "# Logits Comparison",
            "",
            f"- **Base**: `{base_path}`",
            f"- **Candidate**: `{cand_path}`",
            f"- **Vocab Size**: `{comp.vocab_size}`",
            f"- **ΔKLD**: `{comp.kld:.8f}`",
            f"- **Top-1 Agreement**: `{'MATCH' if comp.top1_match else 'DIFF'}` (`base={comp.base_top1}`, `cand={comp.cand_top1}`)",
            f"- **Max |Δlogit|**: `{comp.max_logit_diff:.6f}`",
            f"- **Mean |Δlogit|**: `{comp.mean_abs_logit_diff:.6f}`",
            "",
        ]
        md_text = "\n".join(md_lines)
        if args.md_out:
            _write_text_file(args.md_out, md_text)
        print(md_text, end="")
        return 0

    cases = build_case_list(
        args.case,
        stack_profiles=args.stack_profile or None,
        lora_dir=args.lora_dir,
    )
    report = run_benchmark_suite(
        cases,
        binary_path=args.binary,
        model_path=args.model,
        ple_path=args.ple,
        mtp_path=args.mtp,
        spec_mode=args.spec,
        n_ctx=args.ctx,
        kv_format=args.kv,
        os_profile=args.os_profile,
        n_gen=args.n_gen,
        prompt=args.prompt,
        requested_prefill_chunk=args.prefill_chunk,
        use_hip_graph=not args.no_graph,
        dry_run=args.dry_run,
        dump_logits=not args.no_dump_logits,
        logits_dir=args.logits_dir or None,
        timeout_s=args.timeout,
        kld_warn_threshold=args.kld_warn_threshold,
    )

    md_text = render_markdown_report(report)
    if args.json_out:
        _write_text_file(args.json_out, json.dumps(report, indent=2) + "\n")
    if args.md_out:
        _write_text_file(args.md_out, md_text)

    print(md_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
