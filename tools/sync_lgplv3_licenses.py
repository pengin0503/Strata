#!/usr/bin/env python3
"""Fetch or verify official GNU LGPL v3 (COPYING.LESSER) and GPL v3 (COPYING) texts from gnu.org."""

from __future__ import annotations

import argparse
import pathlib
import sys
import urllib.request

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
TARGETS = (
    ("COPYING.LESSER", "https://www.gnu.org/licenses/lgpl-3.0.txt", "GNU LESSER GENERAL PUBLIC LICENSE"),
    ("COPYING", "https://www.gnu.org/licenses/gpl-3.0.txt", "GNU GENERAL PUBLIC LICENSE"),
)


def validate_payload(filename: str, data: bytes, expected_header: str) -> None:
    text = data.decode("utf-8", errors="strict")
    if len(data) < 4000 or expected_header not in text[:256]:
        raise RuntimeError(
            f"Validation failed for {filename}: header mismatch or truncated payload ({len(data)} bytes)"
        )


def fetch_license(filename: str, url: str, expected_header: str) -> pathlib.Path:
    dest = REPO_ROOT / filename
    tmp = REPO_ROOT / f".{filename}.tmp"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "strata-RX7800XT-license-sync/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read()
        validate_payload(filename, data, expected_header)
        tmp.write_bytes(data)
        tmp.replace(dest)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
    return dest


def verify_existing() -> int:
    missing_or_invalid = 0
    for filename, _, expected_header in TARGETS:
        dest = REPO_ROOT / filename
        if not dest.is_file():
            print(f"[sync-lgplv3] MISSING: {filename}", file=sys.stderr)
            missing_or_invalid += 1
            continue
        try:
            validate_payload(filename, dest.read_bytes(), expected_header)
        except (RuntimeError, UnicodeDecodeError) as exc:
            print(f"[sync-lgplv3] INVALID: {exc}", file=sys.stderr)
            missing_or_invalid += 1
            continue
        print(f"[sync-lgplv3] OK: {filename} ({dest.stat().st_size} bytes)")
    return 1 if missing_or_invalid else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify existing COPYING.LESSER and COPYING without network access.",
    )
    args = parser.parse_args(argv)
    if args.verify_only:
        return verify_existing()
    for filename, url, expected_header in TARGETS:
        dest = fetch_license(filename, url, expected_header)
        print(f"[sync-lgplv3] Wrote {dest.name} ({dest.stat().st_size} bytes) from {url}")
    print("[sync-lgplv3] Done. Both COPYING.LESSER and COPYING are ready for commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
