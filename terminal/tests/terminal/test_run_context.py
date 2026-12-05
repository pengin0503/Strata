#!/usr/bin/env python3
"""Unit tests for unified run_context.context_tokens (backported from upstream PR #8118)."""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / "terminal"))

from strata_control import run_context  # noqa: E402


class TestRunContext(unittest.TestCase):
    def test_all_four_flags(self):
        for flag in ("--max-context", "--max-ctx", "--ctx", "--context"):
            self.assertEqual(run_context.context_tokens({"args": [flag, "131072"]}), 131072)

    def test_arch_priority(self):
        cfg = {"arch": "hy4-flash", "args": ["--max-context", "32768", "--context", "262144"]}
        self.assertEqual(run_context.context_tokens(cfg), 262144)
        cfg2 = {"arch": "ling32", "args": ["--max-context", "32768", "--ctx", "65536"]}
        self.assertEqual(run_context.context_tokens(cfg2), 65536)
        cfg3 = {"arch": "qwen4exp", "args": ["--max-ctx", "131072"]}
        self.assertEqual(run_context.context_tokens(cfg3), 131072)

    def test_invalid_and_bounds(self):
        self.assertEqual(run_context.context_tokens({"args": ["--max-context", "16777216"]}), 16777216)
        for bad in ("0", "-1", "16777217", "32k", "１３１０７２", ""):
            self.assertIsNone(run_context.context_tokens({"args": ["--max-context", bad]}))
        self.assertIsNone(run_context.context_tokens({"args": ["--max-context"]}))
        self.assertIsNone(run_context.context_tokens({}))
        self.assertIsNone(run_context.context_tokens(None))


if __name__ == "__main__":
    unittest.main()
