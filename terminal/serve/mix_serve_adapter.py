"""Phase C Stage 4 adapter and wire-protocol contract for ``strata-mix --serve``.

Hardware-free module that provides:
- Safe ``strata-mix --serve`` command/environment construction enforcing RX 7800 XT
  invariants (0-SSD, ``STRATA_HC_Q8=0``, ``STRATA_KV_FP8=0``, Dual-OS VRAM caps).
- Dynamic prefill chunk capping for long contexts (96K/192K/256K) so peak VRAM
  stays below ``STRATA_HIP_SAFE_CAP_MIB - 512 MiB``.
- ``q4_serve.hpp``-compatible line-protocol parser and deterministic mock session
  for multi-turn ``RESUME n`` prefix reuse and ``temperature > 0`` MTP validation.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

OS_VRAM_CAPS_MIB: Dict[str, int] = {
    "win11-wddm": 14848,
    "linux-display": 15360,
    "linux-headless": 15872,
}

OS_PROFILE_ALIASES: Dict[str, str] = {
    "windows_11_wddm": "win11-wddm",
    "ubuntu_2404_display": "linux-display",
    "ubuntu_2404_headless": "linux-headless",
}

# Measured KV footprint rates from docs/MIX1_WAVE8_10_DESIGN.md (Stage 1-1):
# fp16: 20.0 MiB/1K, int8: 11.0 MiB/1K (~1.05 GiB @ 96K), k8v4: 7.68 MiB/1K (1.44 GiB @ 192K, 1.92 GiB @ 256K).
KV_MIB_PER_1K: Dict[str, float] = {
    "fp16": 20.0,
    "int8": 11.0,
    "k8v4": 7.68,
}

VALID_FRSPEC_PROFILES = ("default", "48k-ja", "ja", "balanced")

# Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + fixed runtime/state (~0.44 GiB).
MIX_S_BASE_WEIGHTS_MIB: float = 12.437 * 1024.0
MIX_S_RUNTIME_FIXED_MIB: float = 0.44 * 1024.0
PEAK_VRAM_SAFETY_MARGIN_MIB: float = 512.0
PREFILL_SCRATCH_MIB_PER_TOKEN: float = 0.45
PREFILL_CHUNK_LADDER: Tuple[int, ...] = (2048, 1536, 1024, 512, 256)

# LoRA VRAM estimation bounds & filename heuristics (MiB).
LORA_VRAM_FILE_CAP_MIB: float = 2048.0
LORA_VRAM_DEFAULT_MIB: float = 64.0


@dataclass(frozen=True)
class MixServeBudget:
    os_profile: str
    safe_cap_mib: int
    n_ctx: int
    kv_format: str
    prefill_chunk: int
    resident_mib: float
    estimated_peak_mib: float
    fits_with_margin: bool
    lora_vram_mib: float = 0.0


MixVramBudget = MixServeBudget


@dataclass(frozen=True)
class LoraAdapterSpec:
    path: str
    scale: float = 1.0
    vram_mib: Optional[float] = None


# Curated +alpha LoRA stack presets for Qwen4-35B-A3B on RX 7800 XT (16 GiB).
LORA_ALPHA_STACK_PRESETS: Dict[str, Dict[str, object]] = {
    "ja_fix_plus_omp_v3": {
        "id": "ja_fix_plus_omp_v3",
        "estimated_vram_mib": 288.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 1.0),
        ),
    },
    "ja_fix_omp_swiftfly_stem": {
        "id": "ja_fix_omp_swiftfly_stem",
        "estimated_vram_mib": 333.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.8),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.7),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
        ),
    },
    "ja_fix_omp_coding_max": {
        "id": "ja_fix_omp_coding_max",
        "estimated_vram_mib": 381.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.7),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.6),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
        ),
    },
    "ja_fix_omp_all_alpha": {
        "id": "ja_fix_omp_all_alpha",
        "estimated_vram_mib": 521.0,
        "loras": (
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf", 1.0),
            LoraAdapterSpec("Qwen4-35B-A3B-omp-v3-lora-f16.gguf", 0.6),
            LoraAdapterSpec("Swiftfly-2.0-Qwen4-35B-A3B-LoRA.gguf", 0.5),
            LoraAdapterSpec("qwen4_stem_rft_v4.gguf", 0.5),
            LoraAdapterSpec("qwen4_cot_compress_rft.gguf", 0.5),
            LoraAdapterSpec("Qwen4-35B-A3B-Pi-LoRA-f16.gguf", 0.4),
            LoraAdapterSpec("Qwen4-35B-A3B-Uncensored-LoRA.gguf", 0.35),
        ),
    },
}


@dataclass(frozen=True)
class MixServeLaunchPlan:
    argv: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]
    budget: MixServeBudget
    loras: Tuple[LoraAdapterSpec, ...] = ()


def normalize_lora_specs(raw: object, default_scale: float = 1.0) -> Tuple[LoraAdapterSpec, ...]:
    """Normalize single or stacked LoRA specs (str, dict, LoraAdapterSpec, or list) for strata-mix."""
    if raw is None:
        return ()
    items: List[object]
    if isinstance(raw, (str, Mapping, LoraAdapterSpec)):
        items = [raw]
    elif isinstance(raw, Iterable):
        items = list(raw)
    else:
        raise ValueError(f"Unsupported loras value: {type(raw).__name__}")

    out: List[LoraAdapterSpec] = []
    for item in items:
        if item is None:
            continue
        vram_mib: Optional[float] = None
        if isinstance(item, LoraAdapterSpec):
            path = item.path.strip()
            scale = float(item.scale)
            vram_mib = item.vram_mib
            enabled = True
        elif isinstance(item, str):
            text = item.strip()
            if not text:
                continue
            # Support semicolon-delimited STRATA_MIX_LORAS strings as well as single paths.
            if ";" in text:
                out.extend(normalize_lora_specs(text.split(";"), default_scale=default_scale))
                continue
            path = text
            scale = float(default_scale)
            if "@" in text:
                cand_path, cand_scale = text.rsplit("@", 1)
                if cand_path.strip():
                    try:
                        parsed = float(cand_scale.strip())
                        path = cand_path.strip()
                        scale = parsed
                    except ValueError:
                        pass
            enabled = True
        elif isinstance(item, Mapping):
            enabled = bool(item.get("enabled", True))
            path = str(item.get("path") or "").strip()
            scale = float(item.get("scale", default_scale))
            if item.get("vram_mib") is not None:
                vram_mib = float(item["vram_mib"])
        else:
            raise ValueError(f"Unsupported LoRA entry type: {type(item).__name__}")

        if not enabled or not path:
            continue
        if not math.isfinite(scale):
            raise ValueError(f"LoRA scale must be finite for {path!r}: {scale!r}")
        if vram_mib is not None:
            vram_mib = float(vram_mib)
            if not math.isfinite(vram_mib) or vram_mib < 0.0:
                raise ValueError(f"LoRA vram_mib must be finite and non-negative for {path!r}: {vram_mib!r}")
        out.append(LoraAdapterSpec(path=path, scale=scale, vram_mib=vram_mib))
    return tuple(out)


def estimate_lora_vram_mib(loras: object) -> float:
    """Estimate total resident VRAM (MiB) for active LoRA adapters."""
    specs = normalize_lora_specs(loras)
    if not specs:
        return 0.0

    total_mib = 0.0
    for spec in specs:
        if spec.scale == 0.0:
            continue
        if spec.vram_mib is not None:
            mib = float(spec.vram_mib)
        elif os.path.isfile(spec.path):
            size_mib = os.path.getsize(spec.path) / 1048576.0
            mib = min(max(0.0, size_mib), LORA_VRAM_FILE_CAP_MIB)
        else:
            fname = os.path.basename(spec.path).lower()
            if "japanese-fix" in fname or "heretic" in fname:
                mib = 240.0
            elif "omp-v3" in fname:
                mib = 48.0
            elif "swiftfly" in fname:
                mib = 43.0
            elif (
                "stem_rft" in fname
                or "stem-rft" in fname
                or "cot_compress" in fname
                or "cot-compress" in fname
            ):
                mib = 2.0
            elif "uncensored-lora" in fname or "uncensored_lora" in fname:
                mib = 138.0
            elif "pi-lora" in fname or "pi_lora" in fname:
                mib = 48.0
            else:
                mib = LORA_VRAM_DEFAULT_MIB
        total_mib += mib
    return round(total_mib, 2)


def format_lora_env_specs(loras: Sequence[LoraAdapterSpec]) -> str:
    """Serialize LoRA specs to STRATA_MIX_LORAS format ('path@scale;...')."""
    return ";".join(f"{sp.path}@{sp.scale:g}" for sp in loras if sp.path)


def normalize_os_profile(os_profile: str) -> str:
    """Normalize Desktop/schema OS profile aliases to canonical adapter keys."""
    canonical = OS_PROFILE_ALIASES.get(os_profile, os_profile)
    return canonical if canonical in OS_VRAM_CAPS_MIB else "win11-wddm"


def get_safe_cap_mib(os_profile: str) -> int:
    """Return safe VRAM ceiling in MiB; fail-safe to strictest Win11 WDDM cap."""
    return OS_VRAM_CAPS_MIB[normalize_os_profile(os_profile)]


def select_kv_format(n_ctx: int, requested: str = "auto") -> str:
    """Select a valid KV format while strictly rejecting FP8."""
    fmt = (requested or "auto").strip().lower()
    if fmt == "fp8":
        raise ValueError("KV format 'fp8' is forbidden (STRATA_KV_FP8=0 invariant).")
    if fmt == "auto":
        if n_ctx <= 32768:
            return "fp16"
        if n_ctx <= 98304:
            return "int8"
        return "k8v4"
    if fmt not in KV_MIB_PER_1K:
        raise ValueError(f"Unsupported KV format: {requested!r}")
    return fmt


def compute_safe_prefill_chunk(
    n_ctx: int,
    kv_format: str,
    os_profile: str = "linux-display",
    requested_chunk: int = 2048,
    lora_vram_mib: float = 0.0,
) -> MixServeBudget:
    """Compute resident/peak VRAM and step down prefill chunk to preserve 512 MiB margin."""
    if n_ctx <= 0:
        raise ValueError("n_ctx must be positive.")
    lora_vram = float(lora_vram_mib)
    if not math.isfinite(lora_vram) or lora_vram < 0.0:
        raise ValueError(f"lora_vram_mib must be finite and non-negative: {lora_vram_mib!r}")
    fmt = select_kv_format(n_ctx, kv_format)
    canonical_profile = normalize_os_profile(os_profile)
    safe_cap = OS_VRAM_CAPS_MIB[canonical_profile]
    resident_mib = (
        MIX_S_BASE_WEIGHTS_MIB
        + MIX_S_RUNTIME_FIXED_MIB
        + (n_ctx / 1024.0) * KV_MIB_PER_1K[fmt]
        + lora_vram
    )
    ceiling_mib = float(safe_cap) - PEAK_VRAM_SAFETY_MARGIN_MIB

    candidates = [c for c in PREFILL_CHUNK_LADDER if c <= max(256, requested_chunk)]
    if not candidates:
        candidates = [PREFILL_CHUNK_LADDER[-1]]

    chosen_chunk = candidates[-1]
    chosen_peak = resident_mib + chosen_chunk * PREFILL_SCRATCH_MIB_PER_TOKEN
    fits = False
    for chunk in candidates:
        peak = resident_mib + chunk * PREFILL_SCRATCH_MIB_PER_TOKEN
        if peak <= ceiling_mib:
            chosen_chunk = chunk
            chosen_peak = peak
            fits = True
            break

    return MixServeBudget(
        os_profile=canonical_profile,
        safe_cap_mib=safe_cap,
        n_ctx=n_ctx,
        kv_format=fmt,
        prefill_chunk=chosen_chunk,
        resident_mib=round(resident_mib, 2),
        estimated_peak_mib=round(chosen_peak, 2),
        fits_with_margin=fits,
        lora_vram_mib=round(lora_vram, 2),
    )


compute_mix_vram_budget = compute_safe_prefill_chunk


def build_mix_serve_plan(
    binary_path: str,
    model_path: str,
    ple_path: str,
    *,
    n_ctx: int = 32768,
    kv_format: str = "auto",
    os_profile: str = "linux-display",
    frspec_profile: str = "default",
    temperature: float = 0.6,
    enable_mtp_rejection_sampling: bool = True,
    requested_prefill_chunk: int = 2048,
    use_hip_graph: bool = True,
    loras: object = None,
    base_env: Optional[Mapping[str, str]] = None,
) -> MixServeLaunchPlan:
    """Build ``strata-mix --serve`` argv and sanitized environment variables."""
    if frspec_profile not in VALID_FRSPEC_PROFILES:
        raise ValueError(f"Unsupported FR-Spec profile: {frspec_profile!r}")

    resolved_loras = normalize_lora_specs(loras)
    lora_vram_mib = estimate_lora_vram_mib(resolved_loras)

    budget = compute_mix_vram_budget(
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        requested_chunk=requested_prefill_chunk,
        lora_vram_mib=lora_vram_mib,
    )

    argv: List[str] = [
        binary_path,
        "--serve",
        "--model",
        model_path,
        "--ple",
        ple_path,
        "--ctx",
        str(n_ctx),
        "--kv",
        budget.kv_format,
        "--graph",
        "1" if use_hip_graph else "0",
    ]

    # Auto-attach sibling MTP drafter if present beside model_path for 2x+ decode speedup.
    if model_path:
        _mdir = os.path.dirname(model_path)
        if _mdir and os.path.isdir(_mdir):
            _mtp_cands = sorted(
                f for f in os.listdir(_mdir)
                if f.endswith(".strata") and "mtp" in f.lower()
            )
            if _mtp_cands:
                _ptq = [f for f in _mtp_cands if "ptq" in f.lower()]
                _mtp_file = os.path.join(_mdir, _ptq[0] if _ptq else _mtp_cands[0])
                argv.extend(["--mtp", _mtp_file, "--spec", "auto"])

    for spec in resolved_loras:
        if abs(spec.scale - 1.0) < 1e-6:
            argv.extend(["--lora", spec.path])
        else:
            argv.extend(["--lora-scaled", spec.path, f"{spec.scale:g}"])

    env: Dict[str, str] = {}
    if base_env:
        for k, v in base_env.items():
            if k != "STRATA_DRIVE_TEMP":
                env[k] = v

    # Hard safety & precision invariants.
    env["STRATA_HC_Q8"] = "0"
    env["STRATA_KV_FP8"] = "0"
    env["STRATA_HIP_SAFE_CAP_MIB"] = str(budget.safe_cap_mib)
    env["STRATA_MIX_PREFILL_CHUNK"] = str(budget.prefill_chunk)

    # Verified RX 7800 XT (gfx1101) fast decode & prefill flags (all ΔKLD=0 / <=0.005).
    for _k, _v in (
        ("STRATA_MIX_DEDUP_MOE", "1"),
        ("STRATA_MIX_FUSE_DENSE_PROJ", "1"),
        ("STRATA_Q4_SPEC_WAVE32", "1"),
        ("STRATA_GDN_CHUNK", "2"),
        ("STRATA_MIX_DPP_REDUCE", "1"),
        ("STRATA_MIX_MOE_DOWN_W2", "1"),
        ("STRATA_MIX_MICRO_FUSE", "1"),
        ("STRATA_GDN_STATE_VEC2", "1"),
        ("STRATA_QSA_DECODE_PERMLANE", "1"),
        ("STRATA_Q4_ROUTER_N", "1"),
        ("STRATA_MIX_PF_FUSE", "1"),
        ("STRATA_MIX_PF_WMMA_V2", "1"),
        ("STRATA_MIX_PF_WMMA_ROUTER", "1"),
        ("STRATA_MIX_PF_COMBINE", "1"),
        ("STRATA_QSA_PREFILL_FUSE_GFX11", "1"),
        ("STRATA_QSA_PATTN_W32", "1"),
        ("STRATA_QSA_ROWS", "1"),
        ("STRATA_GDN_FUSE_GFX11", "1"),
        ("STRATA_GDN_CHUNKED", "1"),
        ("STRATA_PA_FAST", "1"),
    ):
        env.setdefault(_k, _v)

    if frspec_profile == "default":
        env["STRATA_MTP_FRSPEC_48K"] = "1"
        env["STRATA_MTP_FRSPEC_PROFILE"] = "default"
    else:
        env["STRATA_MTP_FRSPEC_PROFILE"] = frspec_profile

    # Keep MTP active at temperature > 0 via rejection sampling instead of disabling MTP.
    if temperature > 0.0 and enable_mtp_rejection_sampling:
        env["STRATA_MTP_REJECTION_SAMPLING"] = "1"
    else:
        env["STRATA_MTP_REJECTION_SAMPLING"] = "0"

    return MixServeLaunchPlan(
        argv=argv,
        env=env,
        unset_env=("STRATA_DRIVE_TEMP",),
        budget=budget,
        loras=resolved_loras,
    )


def parse_mix_serve_line(line: str) -> Dict[str, object]:
    """Parse one stdout line from ``strata-mix --serve`` (q4_serve wire protocol)."""
    stripped = line.strip()
    if not stripped:
        return {"kind": "EMPTY"}
    parts = stripped.split()
    tag = parts[0]

    if tag == "INFO":
        kv: Dict[str, str] = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "INFO", "fields": kv}
    if tag == "READY" and len(parts) >= 2:
        return {
            "kind": "READY",
            "max_ctx": int(parts[1]),
            "supports_stop": "stop" in parts[2:],
        }
    if tag == "RESUME" and len(parts) >= 2:
        return {"kind": "RESUME", "reused_tokens": int(parts[1])}
    if tag == "PP" and len(parts) >= 5:
        return {
            "kind": "PP",
            "done": int(parts[1]),
            "total": int(parts[2]),
            "ms": float(parts[3]),
            "tok_s": float(parts[4]),
        }
    if tag == "T" and len(parts) >= 2:
        return {"kind": "T", "token_id": int(parts[1])}
    if tag in ("STAT", "DONE"):
        kv = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": tag, "fields": kv}
    if tag == "OK" and len(parts) >= 2:
        kv = {}
        for item in parts[2:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "OK", "command": parts[1], "fields": kv}
    if tag == "LORA" and len(parts) >= 2:
        try:
            idx = int(parts[1])
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
        kv = {}
        for item in parts[2:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": "LORA", "index": idx, "fields": kv}
    if tag == "ERR":
        return {"kind": "ERR", "message": stripped[3:].strip()}
    return {"kind": "UNKNOWN", "raw": stripped}


@dataclass
class MockMixServeSession:
    """Hardware-free mock of ``engine/src/mix/mix_serve.hpp`` wire protocol."""

    max_ctx: int = 196608
    kv_format: str = "k8v4"
    loras: List[LoraAdapterSpec] = field(default_factory=list)
    last_tokens: List[int] = field(default_factory=list)
    closed: bool = False

    def __post_init__(self) -> None:
        self.loras = list(self.loras)

    def startup_lines(self) -> List[str]:
        return [
            f"INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip kv={self.kv_format} loras={len(self.loras)}",
            f"READY {self.max_ctx} stop",
        ]

    def handle_command(self, cmd: str) -> List[str]:
        stripped = cmd.strip()
        if not stripped:
            return []
        if stripped == "STOP":
            return ["DONE reason=stop"]
        if stripped == "QUIT":
            self.closed = True
            return []

        parts = stripped.split()
        if parts[0] == "LORA_LIST":
            if len(parts) != 1:
                return ["ERR LORA_LIST takes no arguments"]
            lines = [
                f"LORA {idx} scale={spec.scale:g} path={spec.path}"
                for idx, spec in enumerate(self.loras)
            ]
            lines.append(f"OK LORA_LIST count={len(self.loras)}")
            return lines

        if parts[0] == "LORA_SCALE":
            if len(parts) != 3:
                return ["ERR LORA_SCALE requires <idx> <scale>"]
            try:
                idx = int(parts[1])
            except ValueError:
                return [f"ERR invalid lora index: {parts[1]}"]
            if idx < 0 or idx >= len(self.loras):
                return [f"ERR lora index out of range: {idx} (count={len(self.loras)})"]
            try:
                scale = float(parts[2])
            except ValueError:
                return [f"ERR invalid lora scale: {parts[2]}"]
            if not math.isfinite(scale):
                return [f"ERR lora scale must be finite: {parts[2]}"]
            old = self.loras[idx]
            self.loras[idx] = LoraAdapterSpec(
                path=old.path,
                scale=scale,
                vram_mib=old.vram_mib,
            )
            return [f"OK LORA_SCALE idx={idx} scale={scale:g}"]

        if not stripped.startswith("GEN "):
            raise ValueError(f"Unsupported command: {stripped!r}")
        if len(parts) < 3:
            raise ValueError("GEN requires <max_new> and comma-separated token IDs.")
        max_new = int(parts[1])
        token_str = parts[-1]
        prompt_tokens = [int(t) for t in token_str.split(",") if t]
        params: Dict[str, str] = {}
        for item in parts[2:-1]:
            if "=" in item:
                k, v = item.split("=", 1)
                params[k] = v

        temperature = float(params.get("temperature", "0.0"))
        can_resume = (
            len(self.last_tokens) > 0
            and len(prompt_tokens) >= len(self.last_tokens)
            and prompt_tokens[: len(self.last_tokens)] == self.last_tokens
        )
        reused = len(self.last_tokens) if can_resume else 0
        to_prefill = len(prompt_tokens) - reused

        out: List[str] = []
        if reused > 0:
            out.append(f"RESUME {reused}")
        out.append(f"PP {to_prefill} {len(prompt_tokens)} 12.50 1800.0")

        gen_count = min(max_new, 4)
        generated: List[int] = [1001 + i for i in range(gen_count)]
        for tok in generated:
            out.append(f"T {tok}")

        mtp_mode = "rejection" if temperature > 0.0 else "greedy"
        out.append(f"STAT gen={gen_count} reused={reused} mtp_mode={mtp_mode}")
        out.append("DONE reason=eos")
        self.last_tokens = list(prompt_tokens) + generated
        return out
