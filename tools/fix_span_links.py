#!/usr/bin/env python3
"""Remove leftover [span_N](start_span)[span_N](end_span) link artifacts from docs/*.md."""

from __future__ import annotations

import re
from pathlib import Path

SPAN_RE = re.compile(r"\[span_\d+\]\(start_span\)\[span_\d+\]\(end_span\)")


def main() -> int:
    docs_dir = Path(__file__).resolve().parent.parent / "docs"
    total = 0
    for md in sorted(docs_dir.glob("*.md")):
        text = md.read_text(encoding="utf-8", errors="ignore")
        matches = SPAN_RE.findall(text)
        if matches:
            md.write_text(SPAN_RE.sub("", text), encoding="utf-8")
            print(f"Cleaned {len(matches)} artifact(s) in {md.name}")
            total += len(matches)
    print(f"Total cleaned: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
