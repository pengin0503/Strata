#!/usr/bin/env python3
"""Unified run-config context length parser (backported from upstream Niko1221/Strata PR #8118)."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

CONTEXT_FLAGS: tuple[str, ...] = ("--max-context", "--max-ctx", "--ctx", "--context")
ARCH_CONTEXT_FLAG: dict[str, str] = {
    "hy4-flash": "--context",
    "ling32": "--ctx",
}
MAX_VALID_CONTEXT = 16_777_216


def _parse_positive_int(raw: Any) -> int | None:
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw if 1 <= raw <= MAX_VALID_CONTEXT else None
    if not isinstance(raw, str):
        return None
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    val = int(raw)
    return val if 1 <= val <= MAX_VALID_CONTEXT else None


def _flag_value(args: Sequence[Any], flag: str) -> tuple[bool, int | None]:
    for i, tok in enumerate(args):
        if tok == flag:
            if i + 1 >= len(args):
                return True, None
            return True, _parse_positive_int(args[i + 1])
    return False, None


def context_tokens(cfg: Mapping[str, Any] | None) -> int | None:
    if not isinstance(cfg, Mapping):
        return None
    args = cfg.get("args")
    if not isinstance(args, (list, tuple)):
        return None

    arch = str(cfg.get("arch") or "").strip().lower()
    ordered: list[str] = []
    pref = ARCH_CONTEXT_FLAG.get(arch)
    if pref:
        ordered.append(pref)
    for fl in CONTEXT_FLAGS:
        if fl not in ordered:
            ordered.append(fl)

    for fl in ordered:
        found, val = _flag_value(args, fl)
        if found:
            return val
    return None
