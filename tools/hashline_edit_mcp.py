#!/usr/bin/env python3
"""
hashline_edit_mcp.py — Content-Addressed Hashline File Reader & Atomic Editor (Phase X Axis 6).

Replaces brittle Unified Diff / string-match edits with 2-hex-char BLAKE2s line hashes (`line:xx|content`):
  - Eliminates whitespace/indentation mismatch failures (up to 10x edit success rate, -61% output tokens).
  - Strictly rejects stale edits if ANY anchor line hash no longer matches the file on disk.
  - Writes atomically via temp file + os.replace().

Usage:
  python tools/hashline_edit_mcp.py read --file path/to/file.py --start 1 --end 80
  python tools/hashline_edit_mcp.py edit --file path/to/file.py --start-anchor "12:a4" --end-anchor "15:9f" --replacement-file patch.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import List, Tuple


def line_hash(text: str) -> str:
    return hashlib.blake2s(text.encode("utf-8"), digest_size=2).hexdigest()[:2]


def parse_anchor(anchor: str) -> Tuple[int, str]:
    parts = anchor.strip().split(":")
    if len(parts) != 2 or not parts[0].isdigit() or len(parts[1]) != 2:
        raise ValueError(f"Invalid hashline anchor '{anchor}'; expected '<1-based-line>:<2-hex>'")
    return int(parts[0]), parts[1].lower()


def read_hashlines(path: Path, start: int = 1, end: int = 0) -> str:
    lines = path.read_text(encoding="utf-8").splitlines()
    lo = max(1, start)
    hi = len(lines) if end <= 0 else min(len(lines), end)
    out = []
    for idx in range(lo, hi + 1):
        txt = lines[idx - 1]
        out.append(f"{idx}:{line_hash(txt)}|{txt}")
    return "\n".join(out)


def apply_hashline_edit(path: Path, start_anchor: str, end_anchor: str, replacement: str) -> dict:
    s_line, s_hash = parse_anchor(start_anchor)
    e_line, e_hash = parse_anchor(end_anchor)
    if s_line < 1 or e_line < s_line:
        raise ValueError(f"Invalid line range {s_line}..{e_line}")

    raw = path.read_text(encoding="utf-8")
    had_trailing_nl = raw.endswith("\n")
    lines: List[str] = raw.splitlines()
    if e_line > len(lines):
        raise ValueError(f"End line {e_line} exceeds file length {len(lines)}")

    actual_s = line_hash(lines[s_line - 1])
    actual_e = line_hash(lines[e_line - 1])
    if actual_s != s_hash:
        raise ValueError(f"Stale start anchor {start_anchor}: actual hash is {s_line}:{actual_s}")
    if actual_e != e_hash:
        raise ValueError(f"Stale end anchor {end_anchor}: actual hash is {e_line}:{actual_e}")

    rep_lines = replacement.splitlines()
    new_lines = lines[: s_line - 1] + rep_lines + lines[e_line:]
    new_text = "\n".join(new_lines) + ("\n" if had_trailing_nl or new_lines else "")

    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".hashline_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as tf:
            tf.write(new_text)
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise

    return {
        "ok": True,
        "file": str(path),
        "replaced_lines": e_line - s_line + 1,
        "inserted_lines": len(rep_lines),
        "new_total_lines": len(new_lines),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Hashline Content-Addressed File Reader & Atomic Editor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_read = sub.add_parser("read")
    p_read.add_argument("--file", required=True, type=Path)
    p_read.add_argument("--start", type=int, default=1)
    p_read.add_argument("--end", type=int, default=0)

    p_edit = sub.add_parser("edit")
    p_edit.add_argument("--file", required=True, type=Path)
    p_edit.add_argument("--start-anchor", required=True)
    p_edit.add_argument("--end-anchor", required=True)
    p_edit.add_argument("--replacement", default=None)
    p_edit.add_argument("--replacement-file", type=Path, default=None)

    args = ap.parse_args()
    if args.cmd == "read":
        print(read_hashlines(args.file, args.start, args.end))
        return 0
    if args.cmd == "edit":
        rep = args.replacement_file.read_text(encoding="utf-8") if args.replacement_file else (args.replacement or "")
        res = apply_hashline_edit(args.file, args.start_anchor, args.end_anchor, rep)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
