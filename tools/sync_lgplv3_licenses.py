#!/usr/bin/env python3
"""Fetch official verbatim GNU LGPL v3 (COPYING.LESSER) and GPL v3 (COPYING) texts from gnu.org."""

from __future__ import annotations

import pathlib
import sys
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGETS = (
    ("COPYING.LESSER", "https://www.gnu.org/licenses/lgpl-3.0.txt"),
    ("COPYING", "https://www.gnu.org/licenses/gpl-3.0.txt"),
)


def fetch_license(filename: str, url: str) -> pathlib.Path:
    dest = REPO_ROOT / filename
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "strata-RX7800XT-license-sync/1.0"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = resp.read()
    if len(data) < 4000:
        raise RuntimeError(f"Unexpectedly short response for {filename}: {len(data)} bytes")
    dest.write_bytes(data)
    return dest


def main() -> int:
    for filename, url in TARGETS:
        dest = fetch_license(filename, url)
        print(f"[sync-lgplv3] Wrote {dest.name} ({dest.stat().st_size} bytes) from {url}")
    print("[sync-lgplv3] Done. Both COPYING.LESSER and COPYING are ready for commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
