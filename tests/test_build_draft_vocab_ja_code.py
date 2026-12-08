"""Unit tests for tools/build_draft_vocab_ja_code.py (PR #8282)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import build_draft_vocab_ja_code as BDV  # noqa: E402


class TestBuildDraftVocabJaCode(unittest.TestCase):
    def test_four_tier_selection_and_hangul_exclusion(self) -> None:
        vocab = {
            65: "A",
            1000: "def",
            2000: "こんにちは",
            3000: "日本語",
            4000: "안녕하세요",  # Hangul -> excluded
            5000: "这是一个",      # Non-JIS simplified Hanzi -> excluded
            151645: "<|im_end|>",
            248069: "</think>",
        }
        ids = BDV.select_ja_code_draft_vocab(vocab, target_size=6)
        self.assertEqual(ids, sorted(ids))
        self.assertIn(151645, ids)
        self.assertIn(248069, ids)
        self.assertIn(65, ids)
        self.assertIn(1000, ids)
        self.assertIn(2000, ids)
        self.assertIn(3000, ids)
        self.assertNotIn(4000, ids)
        self.assertNotIn(5000, ids)

    def test_binary_write_verify_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tok_json = root / "tokenizer.json"
            out_bin = root / "draft_vocab.bin"
            tok_json.write_text(json.dumps({
                "model": {"vocab": {"a": 10, "あ": 200, "漢": 300, "한": 400}},
                "added_tokens": [{"id": 248069, "content": "</think>"}],
            }), encoding="utf-8")

            rc = BDV.main(["--tokenizer-json", str(tok_json), "--out", str(out_bin), "--target-size", "16"])
            self.assertEqual(rc, 0)
            info = BDV.verify_draft_vocab_bin(out_bin)
            self.assertTrue(info["ok"])
            self.assertEqual(info["count"], 4)
            self.assertEqual(info["bytes"], 16)

            # Non-ascending binary must fail verification
            bad_bin = root / "bad.bin"
            bad_bin.write_bytes(struct.pack("<2I", 50, 10))
            with self.assertRaises(ValueError):
                BDV.verify_draft_vocab_bin(bad_bin)


if __name__ == "__main__":
    unittest.main()
