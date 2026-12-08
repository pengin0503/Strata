#!/usr/bin/env python3
"""Strata Guard — RX 7800 XT (gfx1101) Win11 25H2 runtime & build safety guard.

Subcommands:
  preflight     Verify environment invariants, VRAM/RAM/Pagefile/IO/SDMA gates.
  audit-spills  Parse llvm-readelf --notes NT_AMDGPU_METADATA YAML for gfx1101 spills/VGPRs.
  watch         Evaluate HWiNFO64 CSV rows or JSON health snapshots against the 4-state ladder.
  rollback      Atomically swap ACTIVE.json from LAST_KNOWN_GOOD.json or v000_golden_base_w9.

Python 3.11+ standard library only; cross-platform testable on Linux and Windows 11.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import dataclasses
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import IntEnum
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

DEFAULT_VRAM_LIMIT_MIB: float = 14848.0   # 14.50 GiB hard WDDM ceiling
DEFAULT_RAM_LIMIT_MIB: float = 26112.0    # 25.50 GiB host RAM ceiling
DEFAULT_SDMA_MIN_MBPS: float = 6000.0
DEFAULT_MAX_VGPR: int = 128
DEFAULT_TARGET_ARCH: str = "gfx1101"

SHARED_YELLOW_MIB: float = 32.0
SHARED_ORANGE_MIB: float = 64.0
SHARED_RED_MIB: float = 128.0

TMEM_YELLOW_C: float = 86.0
TMEM_ORANGE_C: float = 90.0
TMEM_RED_C: float = 94.0
TMEM_EMERGENCY_C: float = 96.0

POWER_PRESETS: dict[str, dict[str, float]] = {
    "210w": {"tbp_w": 210.0, "tolerance_w": 5.0},
    "180w": {"tbp_w": 180.0, "tolerance_w": 5.0},
}

SENTINEL_FILENAME: str = "REBOOT_REQUIRED.sentinel"
ACTIVE_PROFILE_FILENAME: str = "ACTIVE.json"
LKG_PROFILE_FILENAME: str = "LAST_KNOWN_GOOD.json"
GOLDEN_PROFILE_FILENAME: str = "v000_golden_base_w9.json"

MOVEFILE_REPLACE_EXISTING: int = 0x1
MOVEFILE_WRITE_THROUGH: int = 0x8


class WatchState(IntEnum):
    S0_GREEN = 0
    S1_YELLOW = 1
    S2_ORANGE = 2
    S3_RED = 3

    @property
    def label(self) -> str:
        return {
            WatchState.S0_GREEN: "S0 GREEN",
            WatchState.S1_YELLOW: "S1 YELLOW",
            WatchState.S2_ORANGE: "S2 ORANGE",
            WatchState.S3_RED: "S3 RED",
        }[self]


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str  # "PASS" | "FAIL" | "SKIP"
    detail: str
    value: Any = None
    threshold: Any = None


@dataclass
class PreflightReport:
    ok: bool
    checks: list[CheckResult]
    sentinel_written: bool = False
    sentinel_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "sentinel_written": self.sentinel_written,
            "sentinel_path": self.sentinel_path,
            "checks": [dataclasses.asdict(c) for c in self.checks],
        }


@dataclass(frozen=True)
class KernelMetadata:
    name: str
    symbol: str
    target: str | None
    private_segment_fixed_size: int
    vgpr_count: int


@dataclass(frozen=True)
class SpillViolation:
    kernel: KernelMetadata
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.kernel.name,
            "symbol": self.kernel.symbol,
            "target": self.kernel.target,
            "private_segment_fixed_size": self.kernel.private_segment_fixed_size,
            "vgpr_count": self.kernel.vgpr_count,
            "reasons": list(self.reasons),
        }


@dataclass
class SpillAuditReport:
    ok: bool
    target: str
    max_vgpr: int
    total_kernels: int
    audited_kernels: int
    skipped_other_target: int
    violations: list[SpillViolation]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "target": self.target,
            "max_vgpr": self.max_vgpr,
            "total_kernels": self.total_kernels,
            "audited_kernels": self.audited_kernels,
            "skipped_other_target": self.skipped_other_target,
            "violations": [v.to_dict() for v in self.violations],
        }


@dataclass(frozen=True)
class HealthSnapshot:
    dedicated_vram_mib: float = 0.0
    shared_vram_mib: float = 0.0
    t_mem_c: float = 0.0
    pagefile_mib: float = 0.0
    io_read_mbps: float = 0.0
    timestamp: str | None = None
    row_index: int = 0
    gpu_power_w: float | None = None


@dataclass(frozen=True)
class WatchEvaluation:
    state: WatchState
    emergency: bool
    reasons: tuple[str, ...]
    snapshot: HealthSnapshot

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": self.state.label,
            "state_level": int(self.state),
            "emergency": self.emergency,
            "reasons": list(self.reasons),
            "snapshot": dataclasses.asdict(self.snapshot),
        }


@dataclass
class WatchReport:
    ok: bool
    worst_state: WatchState
    emergency: bool
    fail_on: WatchState
    total_samples: int
    state_counts: dict[str, int]
    evaluations: list[WatchEvaluation] = field(default_factory=list)
    power_preset: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "worst_state": self.worst_state.label,
            "worst_state_level": int(self.worst_state),
            "emergency": self.emergency,
            "fail_on": self.fail_on.label,
            "power_preset": self.power_preset,
            "total_samples": self.total_samples,
            "state_counts": dict(self.state_counts),
            "evaluations": [e.to_dict() for e in self.evaluations],
        }


@dataclass(frozen=True)
class RollbackResult:
    ok: bool
    source_kind: str
    source_path: str
    active_path: str
    sha256: str
    replace_method: str
    golden_preserved: bool

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def _win32_move_file_ex(src: Path, dst: Path) -> None:
    if not hasattr(ctypes, "WinDLL"):
        raise OSError("Win32 MoveFileExW unavailable")
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    move_fn = kernel32.MoveFileExW
    move_fn.argtypes = (ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32)
    move_fn.restype = ctypes.c_int
    if not move_fn(str(src), str(dst), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH):
        raise ctypes.WinError(ctypes.get_last_error())


def atomic_replace(
    src: Path,
    dst: Path,
    *,
    max_retries: int = 5,
    retry_delay_s: float = 0.05,
    replace_fn: Callable[[Path, Path], None] | None = None,
    win32_fallback_fn: Callable[[Path, Path], None] | None = None,
    is_windows: bool | None = None,
) -> str:
    do_replace = replace_fn or (lambda s, d: os.replace(s, d))
    win_platform = (os.name == "nt") if is_windows is None else is_windows
    fallback = win32_fallback_fn or (_win32_move_file_ex if win_platform else None)
    last_exc: BaseException | None = None
    for attempt in range(max(1, max_retries)):
        try:
            do_replace(src, dst)
            return "os.replace"
        except OSError as exc:
            last_exc = exc
            if fallback is not None:
                try:
                    fallback(src, dst)
                    return "MoveFileExW"
                except OSError as fb_exc:
                    last_exc = fb_exc
            if attempt + 1 < max_retries and retry_delay_s > 0:
                time.sleep(retry_delay_s)
    assert last_exc is not None
    raise last_exc


def atomic_write_bytes(dst: Path, data: bytes, **kwargs: Any) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        return atomic_replace(tmp_path, dst, **kwargs)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def run_preflight(
    *,
    env: Mapping[str, str] | None = None,
    vram_mib: float | None = None,
    ram_mib: float | None = None,
    pagefile_mib: float | None = None,
    io_read_mbps: float | None = None,
    sdma_mbps: float | None = None,
    vram_limit_mib: float = DEFAULT_VRAM_LIMIT_MIB,
    ram_limit_mib: float = DEFAULT_RAM_LIMIT_MIB,
    sdma_min_mbps: float = DEFAULT_SDMA_MIN_MBPS,
    sentinel_path: Path | None = None,
    require_metrics: bool = False,
) -> PreflightReport:
    env_map = os.environ if env is None else env
    checks: list[CheckResult] = []
    sentinel_written = False
    resolved_sentinel = sentinel_path or Path(SENTINEL_FILENAME)

    hw_queues = env_map.get("GPU_MAX_HW_QUEUES")
    if not hw_queues:
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "PASS", "Unset (nominal)", None, "unset"))
    elif hw_queues.strip() == "1":
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", "GPU_MAX_HW_QUEUES=1 degrades p16k -38%; unset it", hw_queues, "unset"))
    elif hw_queues.strip() == "6":
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", "GPU_MAX_HW_QUEUES=6 triggers TheRock #9306 hang; unset it", hw_queues, "unset"))
    else:
        checks.append(CheckResult("GPU_MAX_HW_QUEUES", "FAIL", f"GPU_MAX_HW_QUEUES={hw_queues!r} must be unset", hw_queues, "unset"))

    hc_q8 = env_map.get("STRATA_HC_Q8")
    checks.append(CheckResult("STRATA_HC_Q8", "PASS" if hc_q8 == "0" else "FAIL", f"STRATA_HC_Q8={hc_q8!r} (#8345 requires '0')", hc_q8, "0"))

    hip_graph = env_map.get("STRATA_HIP_GRAPH")
    checks.append(CheckResult("STRATA_HIP_GRAPH", "PASS" if hip_graph == "0" else "FAIL", f"STRATA_HIP_GRAPH={hip_graph!r} (requires '0')", hip_graph, "0"))

    hip_vmm = env_map.get("STRATA_HIP_VMM")
    checks.append(CheckResult("STRATA_HIP_VMM", "PASS" if hip_vmm == "0" else "FAIL", f"STRATA_HIP_VMM={hip_vmm!r} (#8720/#8666 requires '0' on Win11)", hip_vmm, "0"))

    verify_async = env_map.get("STRATA_VERIFY_ASYNC_LAUNCH")
    checks.append(CheckResult("STRATA_VERIFY_ASYNC_LAUNCH", "PASS" if verify_async == "0" else "FAIL", f"STRATA_VERIFY_ASYNC_LAUNCH={verify_async!r} (rocm-systems#17667 requires '0')", verify_async, "0"))

    pal_sdma = env_map.get("PAL_DISABLE_SDMA")
    checks.append(CheckResult("PAL_DISABLE_SDMA", "PASS" if pal_sdma == "1" else "FAIL", f"PAL_DISABLE_SDMA={pal_sdma!r} (#12571 requires '1' for CP-DMA)", pal_sdma, "1"))

    no_ple_mmap = env_map.get("STRATA_RDNA23_NO_PLE_MMAP")
    checks.append(CheckResult("STRATA_RDNA23_NO_PLE_MMAP", "PASS" if not no_ple_mmap else "FAIL", f"STRATA_RDNA23_NO_PLE_MMAP={no_ple_mmap!r} (must be unset to avoid SSD fallback)", no_ple_mmap, "unset"))

    hsa_ovr = env_map.get("HSA_OVERRIDE_GFX_VERSION")
    checks.append(CheckResult("HSA_OVERRIDE_GFX_VERSION", "PASS" if not hsa_ovr else "FAIL", f"HSA_OVERRIDE_GFX_VERSION={hsa_ovr!r} (must be unset)", hsa_ovr, "unset"))

    def _check_max(name: str, val: float | None, limit: float, unit: str) -> None:
        if val is None:
            checks.append(CheckResult(name, "FAIL" if require_metrics else "SKIP", f"{name} not provided", None, f"<= {limit} {unit}"))
        elif val <= limit:
            checks.append(CheckResult(name, "PASS", f"{val:.1f} {unit} <= {limit:.1f} {unit}", val, limit))
        else:
            checks.append(CheckResult(name, "FAIL", f"{val:.1f} {unit} > {limit:.1f} {unit}", val, limit))

    _check_max("vram_mib", vram_mib, vram_limit_mib, "MiB")
    _check_max("ram_mib", ram_mib, ram_limit_mib, "MiB")
    _check_max("pagefile_mib", pagefile_mib, 0.0, "MiB")
    _check_max("io_read_mbps", io_read_mbps, 0.0, "MB/s")

    if sdma_mbps is None:
        checks.append(CheckResult("sdma_mbps", "FAIL" if require_metrics else "SKIP", "SDMA not provided", None, f">= {sdma_min_mbps} MB/s"))
    elif sdma_mbps >= sdma_min_mbps:
        checks.append(CheckResult("sdma_mbps", "PASS", f"SDMA {sdma_mbps:.1f} MB/s >= {sdma_min_mbps:.1f} MB/s", sdma_mbps, sdma_min_mbps))
    else:
        payload = {"reason": "SDMA_DEGRADED", "sdma_mbps": sdma_mbps, "threshold_mbps": sdma_min_mbps, "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        atomic_write_bytes(resolved_sentinel, (json.dumps(payload, indent=2) + "\n").encode("utf-8"))
        sentinel_written = True
        checks.append(CheckResult("sdma_mbps", "FAIL", f"SDMA {sdma_mbps:.1f} MB/s < {sdma_min_mbps:.1f} MB/s; wrote {resolved_sentinel}", sdma_mbps, sdma_min_mbps))

    return PreflightReport(ok=all(c.status != "FAIL" for c in checks), checks=checks, sentinel_written=sentinel_written, sentinel_path=str(resolved_sentinel) if sentinel_written else None)


_GFX_RE = re.compile(r"\b(gfx[0-9a-z]+)\b", re.IGNORECASE)
_KV_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<dash>-\s+)?(?P<key>\.?[A-Za-z0-9_.-]+)\s*:\s*(?P<val>.*)$")


def _strip_yaml_scalar(raw: str) -> str:
    val = raw.strip()
    if val and val[0] not in ("'", '"') and " #" in val:
        val = val.split(" #", 1)[0].strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
        return val[1:-1]
    return val


def parse_amdgpu_metadata_yaml(text: str) -> list[KernelMetadata]:
    kernels: list[KernelMetadata] = []
    current_target: str | None = None
    in_kernels = False
    kernels_indent = -1
    entry_indent: int | None = None
    field_indent: int | None = None
    current: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current
        if current is None:
            return
        name = str(current.get("name") or current.get("symbol") or "<unnamed>")
        kernels.append(KernelMetadata(
            name=name,
            symbol=str(current.get("symbol") or name),
            target=current.get("target"),
            private_segment_fixed_size=int(current.get("private_segment_fixed_size", 0)),
            vgpr_count=int(current.get("vgpr_count", 0)),
        ))
        current = None

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped in ("---", "..."):
            flush()
            in_kernels = False
            kernels_indent = -1
            entry_indent = field_indent = None
            continue
        lower = stripped.lower()
        if any(tok in lower for tok in ("amdhsa.target", "ef_amdgpu_mach", "amdgcn-amd-amdhsa")) or lower.startswith(("file:", "target:")):
            m_gfx = _GFX_RE.search(stripped)
            if m_gfx:
                current_target = m_gfx.group(1).lower()
        m = _KV_RE.match(raw_line)
        if not m:
            continue
        indent = len(m.group("indent").expandtabs(2))
        has_dash = m.group("dash") is not None
        norm_key = m.group("key").lstrip(".").lower()
        val = m.group("val")
        if norm_key == "amdhsa.kernels":
            flush()
            in_kernels = True
            kernels_indent = indent
            entry_indent = field_indent = None
            continue
        if not in_kernels:
            continue
        if indent <= kernels_indent and not has_dash:
            flush()
            in_kernels = False
            continue
        if has_dash and (entry_indent is None or indent <= entry_indent):
            flush()
            entry_indent = indent
            field_indent = indent + len(m.group("dash").expandtabs(2))
            current = {"target": current_target}
        if current is None:
            continue
        if (has_dash and entry_indent is not None and indent > entry_indent) or (not has_dash and field_indent is not None and indent > field_indent):
            continue
        if norm_key == "name" and "name" not in current:
            current["name"] = _strip_yaml_scalar(val)
        elif norm_key == "symbol" and "symbol" not in current:
            current["symbol"] = _strip_yaml_scalar(val)
        elif norm_key in ("private_segment_fixed_size", "privatesegmentfixedsize"):
            try:
                current["private_segment_fixed_size"] = int(_strip_yaml_scalar(val), 0)
            except ValueError:
                pass
        elif norm_key in ("vgpr_count", "numvgprs"):
            try:
                current["vgpr_count"] = int(_strip_yaml_scalar(val), 0)
            except ValueError:
                pass
    flush()
    return kernels


def audit_spills_text(text: str, *, target: str = DEFAULT_TARGET_ARCH, max_vgpr: int = DEFAULT_MAX_VGPR) -> SpillAuditReport:
    kernels = parse_amdgpu_metadata_yaml(text)
    target_l = target.lower()
    audited = 0
    skipped = 0
    violations: list[SpillViolation] = []
    for k in kernels:
        if k.target is not None and k.target.lower() != target_l:
            skipped += 1
            continue
        audited += 1
        reasons: list[str] = []
        if k.private_segment_fixed_size > 0:
            reasons.append(f"private_segment_fixed_size={k.private_segment_fixed_size} > 0 (VGPR spill)")
        if k.vgpr_count > max_vgpr:
            reasons.append(f"vgpr_count={k.vgpr_count} > {max_vgpr}")
        if reasons:
            violations.append(SpillViolation(kernel=k, reasons=tuple(reasons)))
    return SpillAuditReport(ok=not violations, target=target_l, max_vgpr=max_vgpr, total_kernels=len(kernels), audited_kernels=audited, skipped_other_target=skipped, violations=violations)


def evaluate_health_snapshot(
    snap: HealthSnapshot,
    *,
    vram_limit_mib: float = DEFAULT_VRAM_LIMIT_MIB,
    power_preset: str | None = None,
) -> WatchEvaluation:
    state = WatchState.S0_GREEN
    emergency = False
    reasons: list[str] = []

    if snap.dedicated_vram_mib > vram_limit_mib:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Dedicated VRAM {snap.dedicated_vram_mib:.1f} > {vram_limit_mib:.1f} MiB")
    if snap.pagefile_mib > 0:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Pagefile {snap.pagefile_mib:.2f} MiB > 0 (0-SSD violated)")
    if snap.io_read_mbps > 0:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"IO Read {snap.io_read_mbps:.2f} MB/s > 0 (0-SSD violated)")

    if snap.shared_vram_mib > SHARED_RED_MIB:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_RED_MIB:.0f} MiB")
    elif snap.shared_vram_mib > SHARED_ORANGE_MIB:
        state = max(state, WatchState.S2_ORANGE)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_ORANGE_MIB:.0f} MiB")
    elif snap.shared_vram_mib > SHARED_YELLOW_MIB:
        state = max(state, WatchState.S1_YELLOW)
        reasons.append(f"Shared VRAM {snap.shared_vram_mib:.1f} > {SHARED_YELLOW_MIB:.0f} MiB")

    if snap.t_mem_c >= TMEM_EMERGENCY_C:
        state = max(state, WatchState.S3_RED)
        emergency = True
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_EMERGENCY_C:.0f}C INSTANT ABORT")
    elif snap.t_mem_c >= TMEM_RED_C:
        state = max(state, WatchState.S3_RED)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_RED_C:.0f}C")
    elif snap.t_mem_c >= TMEM_ORANGE_C:
        state = max(state, WatchState.S2_ORANGE)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_ORANGE_C:.0f}C (SUMMER_COOL)")
    elif snap.t_mem_c >= TMEM_YELLOW_C:
        state = max(state, WatchState.S1_YELLOW)
        reasons.append(f"T_mem {snap.t_mem_c:.1f}C >= {TMEM_YELLOW_C:.0f}C")

    if power_preset is not None:
        if power_preset not in POWER_PRESETS:
            raise ValueError(f"Unknown power_preset: {power_preset!r}")
        cfg = POWER_PRESETS[power_preset]
        cap = cfg["tbp_w"] + cfg["tolerance_w"]
        if snap.gpu_power_w is not None and snap.gpu_power_w > cap:
            state = max(state, WatchState.S1_YELLOW)
            reasons.append(f"GPU TBP {snap.gpu_power_w:.1f}W > {cap:.1f}W ({power_preset} preset)")

    return WatchEvaluation(state=state, emergency=emergency, reasons=tuple(reasons), snapshot=snap)


def parse_watch_text(text: str) -> list[HealthSnapshot]:
    stripped = text.strip()
    if not stripped:
        return []
    if stripped.startswith(("{", "[")):
        data = json.loads(stripped)
        items = data if isinstance(data, list) else [data]
        snaps_json: list[HealthSnapshot] = []
        for i, d in enumerate(items):
            raw_pwr = d.get("gpu_power_w", d.get("tbp_watts"))
            snaps_json.append(HealthSnapshot(
                dedicated_vram_mib=float(d.get("dedicated_vram_mib", d.get("vram_mib", 0.0))),
                shared_vram_mib=float(d.get("shared_vram_mib", 0.0)),
                t_mem_c=float(d.get("t_mem_c", 0.0)),
                pagefile_mib=float(d.get("pagefile_mib", 0.0)),
                io_read_mbps=float(d.get("io_read_mbps", 0.0)),
                timestamp=d.get("timestamp"),
                row_index=i,
                gpu_power_w=(float(raw_pwr) if raw_pwr is not None else None),
            ))
        return snaps_json

    reader = csv.DictReader(io.StringIO(stripped))
    snaps: list[HealthSnapshot] = []

    def _pick(row: dict[str, str], keys: Sequence[str], default: float | None = 0.0) -> float | None:
        for k, v in row.items():
            if not k or v is None or v == "":
                continue
            kl = k.lower()
            if any(tok in kl for tok in keys):
                try:
                    return float(str(v).replace(",", "").strip())
                except ValueError:
                    pass
        return default

    for idx, row in enumerate(reader):
        snaps.append(HealthSnapshot(
            dedicated_vram_mib=_pick(row, ("gpu memory allocated", "dedicated", "vram_mib"), 0.0) or 0.0,
            shared_vram_mib=_pick(row, ("shared", "dynamic"), 0.0) or 0.0,
            t_mem_c=_pick(row, ("memory junction", "t_mem", "vram temp"), 0.0) or 0.0,
            pagefile_mib=_pick(row, ("pagefile", "paging file"), 0.0) or 0.0,
            io_read_mbps=_pick(row, ("read rate", "io_read", "disk read"), 0.0) or 0.0,
            timestamp=row.get("Time") or row.get("Timestamp"),
            row_index=idx,
            gpu_power_w=_pick(row, ("total board power", "gpu power", "tbp_watts", "gpu_power_w"), None),
        ))
    return snaps


def run_watch(
    text: str,
    *,
    fail_on: WatchState = WatchState.S3_RED,
    power_preset: str | None = None,
) -> WatchReport:
    snaps = parse_watch_text(text)
    evals = [evaluate_health_snapshot(s, power_preset=power_preset) for s in snaps]
    counts = {st.label: 0 for st in WatchState}
    worst = WatchState.S0_GREEN
    emerg = False
    for ev in evals:
        counts[ev.state.label] += 1
        if ev.state > worst:
            worst = ev.state
        if ev.emergency:
            emerg = True
    return WatchReport(
        ok=(worst < fail_on),
        worst_state=worst,
        emergency=emerg,
        fail_on=fail_on,
        total_samples=len(evals),
        state_counts=counts,
        evaluations=evals,
        power_preset=power_preset,
    )


def run_rollback(profiles_dir: Path, *, target: str = "lkg") -> RollbackResult:
    active_path = profiles_dir / ACTIVE_PROFILE_FILENAME
    lkg_path = profiles_dir / LKG_PROFILE_FILENAME
    golden_path = profiles_dir / GOLDEN_PROFILE_FILENAME

    if target == "golden":
        src_path, kind = golden_path, "golden"
    elif target == "lkg":
        if lkg_path.exists():
            src_path, kind = lkg_path, "lkg"
        elif golden_path.exists():
            src_path, kind = golden_path, "golden"
        else:
            raise FileNotFoundError(f"Neither {lkg_path} nor {golden_path} exists")
    else:
        raise ValueError(f"Unknown rollback target: {target!r}")

    if not src_path.exists():
        raise FileNotFoundError(f"Rollback source missing: {src_path}")

    golden_before = golden_path.read_bytes() if golden_path.exists() else None
    data = src_path.read_bytes()
    json.loads(data.decode("utf-8"))
    method = atomic_write_bytes(active_path, data)
    golden_preserved = (golden_before is None) or (golden_path.exists() and golden_path.read_bytes() == golden_before)
    return RollbackResult(
        ok=True,
        source_kind=kind,
        source_path=str(src_path),
        active_path=str(active_path),
        sha256=hashlib.sha256(data).hexdigest(),
        replace_method=method,
        golden_preserved=golden_preserved,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="strata_guard.py", description="RX 7800 XT Win11 25H2 safety guard")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preflight")
    p_pre.add_argument("--vram-mib", type=float, default=None)
    p_pre.add_argument("--ram-mib", type=float, default=None)
    p_pre.add_argument("--pagefile-mib", type=float, default=None)
    p_pre.add_argument("--io-read-mbps", type=float, default=None)
    p_pre.add_argument("--sdma-mbps", type=float, default=None)
    p_pre.add_argument("--sentinel", type=Path, default=Path(SENTINEL_FILENAME))
    p_pre.add_argument("--require-metrics", action="store_true")

    p_sp = sub.add_parser("audit-spills")
    p_sp.add_argument("input", nargs="?", type=Path, default=None)
    p_sp.add_argument("--target", default=DEFAULT_TARGET_ARCH)
    p_sp.add_argument("--max-vgpr", type=int, default=DEFAULT_MAX_VGPR)

    p_wa = sub.add_parser("watch")
    p_wa.add_argument("input", nargs="?", type=Path, default=None)
    p_wa.add_argument("--power-preset", choices=tuple(POWER_PRESETS.keys()), default=None)

    p_rb = sub.add_parser("rollback")
    p_rb.add_argument("--profiles-dir", type=Path, required=True)
    p_rb.add_argument("--target", choices=("lkg", "golden"), default="lkg")

    args = parser.parse_args(argv)
    if args.cmd == "preflight":
        rep = run_preflight(vram_mib=args.vram_mib, ram_mib=args.ram_mib, pagefile_mib=args.pagefile_mib, io_read_mbps=args.io_read_mbps, sdma_mbps=args.sdma_mbps, sentinel_path=args.sentinel, require_metrics=args.require_metrics)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1
    if args.cmd == "audit-spills":
        raw = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
        rep = audit_spills_text(raw, target=args.target, max_vgpr=args.max_vgpr)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1
    if args.cmd == "watch":
        raw = args.input.read_text(encoding="utf-8") if args.input else sys.stdin.read()
        rep = run_watch(raw, power_preset=args.power_preset)
        print(json.dumps(rep.to_dict(), indent=2))
        return 0 if rep.ok else 1
    if args.cmd == "rollback":
        res = run_rollback(args.profiles_dir, target=args.target)
        print(json.dumps(res.to_dict(), indent=2))
        return 0 if res.ok else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
