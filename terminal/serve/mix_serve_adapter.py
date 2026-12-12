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
from typing import Dict, List, Mapping, Optional, Tuple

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

VALID_TRACK14_SAMPLER_PRESETS: Tuple[str, ...] = (
    "exact_greedy",
    "code_json",
    "ja_chat",
    "think_reasoning",
)
VALID_TRACK14_YARN_TARGET_CTX: Tuple[int, ...] = (262144, 524288, 1048576)
VALID_TRACK2_CONV_TILES: Tuple[int, ...] = (8, 16, 32, 64)
VALID_TRACK2_AVALON_UBATCH: Tuple[int, ...] = (32, 64, 128)

# Measured Qwen4-35B-A3B-mix-s resident weights (12.437 GiB) + fixed runtime/state (~0.44 GiB).
MIX_S_BASE_WEIGHTS_MIB: float = 12.437 * 1024.0
MIX_S_RUNTIME_FIXED_MIB: float = 0.44 * 1024.0
PEAK_VRAM_SAFETY_MARGIN_MIB: float = 512.0
PREFILL_SCRATCH_MIB_PER_TOKEN: float = 0.45
PREFILL_CHUNK_LADDER: Tuple[int, ...] = (2048, 1536, 1024, 512, 256)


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


@dataclass(frozen=True)
class Track14OptInConfig:
    """Strictly opt-in (default OFF) Track 1-4 runtime flags matching mix_main.cpp."""

    enable_lossless_sampler: bool = False
    enable_composite_drafter: bool = False
    enable_quality_guards: bool = False
    enable_json_grammar_mask: bool = False
    enable_serve_session: bool = False
    enable_yarn_leansparse: bool = False
    sampler_preset: Optional[str] = None
    yarn_target_ctx: Optional[int] = None
    tree_verify: bool = False

    def any_enabled(self) -> bool:
        return any(
            (
                self.enable_lossless_sampler,
                self.enable_composite_drafter,
                self.enable_quality_guards,
                self.enable_json_grammar_mask,
                self.enable_serve_session,
                self.enable_yarn_leansparse,
            )
        )


@dataclass(frozen=True)
class Track2OptInConfig:
    """Strictly opt-in (default OFF) Track 2 / Ubuntu ROCm 10.2 optimization flags."""

    conv_tile: Optional[int] = None
    bm64_template_split: bool = False
    vram_lending: bool = False
    layer_slab_load: bool = False
    avalon_ubatch: Optional[int] = None
    zen5_ple_prefetch: bool = False
    adaptive_spec_k: bool = False


@dataclass(frozen=True)
class MixServeLaunchPlan:
    argv: List[str]
    env: Dict[str, str]
    unset_env: Tuple[str, ...]
    budget: MixServeBudget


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
) -> MixServeBudget:
    """Compute resident/peak VRAM and step down prefill chunk to preserve 512 MiB margin."""
    if type(n_ctx) is not int or n_ctx <= 0:
        raise ValueError("n_ctx must be positive.")
    if type(requested_chunk) is not int or requested_chunk <= 0:
        raise ValueError("requested_chunk must be a positive integer.")
    fmt = select_kv_format(n_ctx, kv_format)
    canonical_profile = normalize_os_profile(os_profile)
    safe_cap = OS_VRAM_CAPS_MIB[canonical_profile]
    resident_mib = (
        MIX_S_BASE_WEIGHTS_MIB
        + MIX_S_RUNTIME_FIXED_MIB
        + (n_ctx / 1024.0) * KV_MIB_PER_1K[fmt]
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
    )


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
    base_env: Optional[Mapping[str, str]] = None,
    track14: Optional[Track14OptInConfig] = None,
    track2: Optional[Track2OptInConfig] = None,
) -> MixServeLaunchPlan:
    """Build ``strata-mix --serve`` argv and sanitized environment variables."""
    if frspec_profile not in VALID_FRSPEC_PROFILES:
        raise ValueError(f"Unsupported FR-Spec profile: {frspec_profile!r}")
    if (not isinstance(temperature, (int, float)) or isinstance(temperature, bool)
            or not math.isfinite(temperature) or temperature < 0.0):
        raise ValueError(f"temperature must be a finite non-negative number, got {temperature!r}")

    budget = compute_safe_prefill_chunk(
        n_ctx=n_ctx,
        kv_format=kv_format,
        os_profile=os_profile,
        requested_chunk=requested_prefill_chunk,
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
            try:
                _entries = os.listdir(_mdir)
            except OSError:
                _entries = []
            _mtp_cands = sorted(
                f for f in _entries
                if f.endswith(".strata") and "mtp" in f.lower()
            )
            if _mtp_cands:
                _ptq = [f for f in _mtp_cands if "ptq" in f.lower()]
                _mtp_file = os.path.join(_mdir, _ptq[0] if _ptq else _mtp_cands[0])
                argv.extend(["--mtp", _mtp_file, "--spec", "auto"])

    env: Dict[str, str] = {}
    if base_env:
        for k, v in base_env.items():
            if k != "STRATA_DRIVE_TEMP":
                env[k] = v
    if str(env.get("STRATA_MIX_TREE_VERIFY", "")).strip().lower() in ("1", "true", "yes", "on"):
        raise ValueError(
            "Tree-Verify is strictly rejected for 30-layer GDN (61.4 MiB state; Linear-Only guard)."
        )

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

    # Track 1-4 strictly opt-in flags (default OFF -> zero extra argv/env emitted).
    if track14 is not None:
        if track14.tree_verify:
            raise ValueError(
                "Tree-Verify is strictly rejected for 30-layer GDN (61.4 MiB state; Linear-Only guard)."
            )
        if track14.sampler_preset is not None and track14.sampler_preset not in VALID_TRACK14_SAMPLER_PRESETS:
            raise ValueError(
                f"Unsupported Track 1-4 sampler preset: {track14.sampler_preset!r}"
            )
        if track14.yarn_target_ctx is not None and track14.yarn_target_ctx not in VALID_TRACK14_YARN_TARGET_CTX:
            raise ValueError(
                f"Unsupported Track 1-4 YaRN target context: {track14.yarn_target_ctx!r} "
                f"(expected one of {VALID_TRACK14_YARN_TARGET_CTX})"
            )
        if track14.any_enabled():
            env["STRATA_MIX_TREE_VERIFY"] = "0"
            if track14.enable_lossless_sampler:
                argv.append("--track14-lossless-sampler")
                env["STRATA_MIX_ENABLE_LOSSLESS_SAMPLER"] = "1"
            if track14.enable_composite_drafter:
                argv.append("--track14-composite-drafter")
                env["STRATA_MIX_ENABLE_COMPOSITE_DRAFTER"] = "1"
            if track14.enable_quality_guards:
                argv.append("--track14-quality-guards")
                env["STRATA_MIX_ENABLE_QUALITY_GUARDS"] = "1"
            if track14.enable_json_grammar_mask:
                argv.append("--track14-json-mask")
                env["STRATA_MIX_ENABLE_JSON_MASK"] = "1"
            if track14.enable_serve_session:
                argv.append("--track14-serve-session")
                env["STRATA_MIX_ENABLE_SERVE_SESSION"] = "1"
            if track14.enable_yarn_leansparse:
                argv.append("--track14-yarn-leansparse")
                env["STRATA_MIX_ENABLE_YARN_LEANSPARSE"] = "1"
                if track14.yarn_target_ctx is not None:
                    argv.extend(["--track14-yarn-target-ctx", str(track14.yarn_target_ctx)])
                    env["STRATA_MIX_YARN_TARGET_CTX"] = str(track14.yarn_target_ctx)
            if track14.sampler_preset is not None:
                env["STRATA_MIX_SAMPLER_PRESET"] = track14.sampler_preset

    # Track 2 / Ubuntu ROCm 10.2 strictly opt-in flags (default OFF -> zero extra env emitted).
    if track2 is not None:
        if track2.conv_tile is not None:
            if track2.conv_tile not in VALID_TRACK2_CONV_TILES:
                raise ValueError(
                    f"Unsupported conv_tile: {track2.conv_tile!r} "
                    f"(expected one of {VALID_TRACK2_CONV_TILES})"
                )
            env["STRATA_Q4_CONV_TILE"] = str(track2.conv_tile)
        if track2.bm64_template_split:
            env["STRATA_MIX_BM64_TEMPLATE_SPLIT"] = "1"
        if track2.vram_lending:
            env["STRATA_MIX_VRAM_LENDING"] = "1"
        if track2.layer_slab_load:
            env["STRATA_MIX_LAYER_SLAB_LOAD"] = "1"
        if track2.avalon_ubatch is not None:
            if track2.avalon_ubatch not in VALID_TRACK2_AVALON_UBATCH:
                raise ValueError(
                    f"Unsupported avalon_ubatch: {track2.avalon_ubatch!r} "
                    f"(expected one of {VALID_TRACK2_AVALON_UBATCH})"
                )
            env["STRATA_MIX_AVALON_UBATCH"] = str(track2.avalon_ubatch)
        if track2.zen5_ple_prefetch:
            env["STRATA_MIX_ZEN5_PLE_PREFETCH"] = "1"
        if track2.adaptive_spec_k:
            env["STRATA_MIX_ADAPTIVE_SPEC_K"] = "1"

    return MixServeLaunchPlan(
        argv=argv,
        env=env,
        unset_env=("STRATA_DRIVE_TEMP",),
        budget=budget,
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
        try:
            return {
                "kind": "READY",
                "max_ctx": int(parts[1]),
                "supports_stop": "stop" in parts[2:],
            }
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
    if tag == "RESUME" and len(parts) >= 2:
        try:
            return {"kind": "RESUME", "reused_tokens": int(parts[1])}
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
    if tag == "PP" and len(parts) >= 5:
        try:
            done, total = int(parts[1]), int(parts[2])
            ms, tok_s = float(parts[3]), float(parts[4])
            if not (math.isfinite(ms) and math.isfinite(tok_s)):
                return {"kind": "UNKNOWN", "raw": stripped}
            return {
                "kind": "PP",
                "done": done,
                "total": total,
                "ms": ms,
                "tok_s": tok_s,
            }
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
    if tag == "T" and len(parts) >= 2:
        try:
            return {"kind": "T", "token_id": int(parts[1])}
        except ValueError:
            return {"kind": "UNKNOWN", "raw": stripped}
    if tag in ("STAT", "DONE"):
        kv = {}
        for item in parts[1:]:
            if "=" in item:
                k, v = item.split("=", 1)
                kv[k] = v
        return {"kind": tag, "fields": kv}
    return {"kind": "UNKNOWN", "raw": stripped}


@dataclass
class MockMixServeSession:
    """Hardware-free mock of ``engine/src/mix/mix_serve.hpp`` wire protocol."""

    max_ctx: int = 196608
    kv_format: str = "k8v4"
    last_tokens: List[int] = field(default_factory=list)
    closed: bool = False

    def startup_lines(self) -> List[str]:
        return [
            f"INFO engine=strata-mix-serve-0 arch=qwen4exp_mix1 backend=hip kv={self.kv_format}",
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
        if not stripped.startswith("GEN "):
            raise ValueError(f"Unsupported command: {stripped!r}")

        parts = stripped.split()
        if len(parts) < 3:
            raise ValueError("GEN requires <max_new> and comma-separated token IDs.")
        max_new = int(parts[1])
        if max_new < 0:
            raise ValueError("max_new must be non-negative.")
        token_str = parts[-1]
        prompt_tokens = [int(t) for t in token_str.split(",") if t]
        params: Dict[str, str] = {}
        for item in parts[2:-1]:
            if "=" in item:
                k, v = item.split("=", 1)
                params[k] = v

        temperature = float(params.get("temperature", "0.0"))
        if not math.isfinite(temperature) or temperature < 0.0:
            raise ValueError("temperature must be a finite non-negative number.")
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
