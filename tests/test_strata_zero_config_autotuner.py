"""Hardware-free unit tests for tools/strata_zero_config_autotuner.py."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "strata_zero_config_autotuner.py"


class TestStrataZeroConfigAutotuner(unittest.TestCase):
    def test_code_long_prompt_high_accept_headless(self) -> None:
        r = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--prompt",
                "Pythonで高速なキャッシュを実装して",
                "--prompt-tokens",
                "12000",
                "--conversation-tokens",
                "40000",
                "--accept-rate",
                "0.88",
                "--os-profile",
                "linux-headless",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["detected_intent"], "code_math")
        self.assertEqual(d["sampling"]["temperature"], 0.15)
        self.assertEqual(d["context"]["n_ctx"], 65536)
        self.assertTrue(d["context"]["zero_ssd_safe"])
        self.assertEqual(d["batch"]["n_batch"], 2048)
        self.assertEqual(d["drafter"]["draft_n"], 5)
        self.assertEqual(d["vram_cap_mib"], 15872)

    def test_creative_low_accept_pauses_drafter(self) -> None:
        r = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "--prompt",
                "SF小説のプロットを書いて",
                "--prompt-tokens",
                "200",
                "--conversation-tokens",
                "400",
                "--accept-rate",
                "0.20",
                "--os-profile",
                "win11-wddm",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        d = json.loads(r.stdout)
        self.assertEqual(d["detected_intent"], "creative_roleplay")
        self.assertEqual(d["sampling"]["temperature"], 0.85)
        self.assertEqual(d["context"]["n_ctx"], 8192)
        self.assertEqual(d["batch"]["n_batch"], 512)
        self.assertEqual(d["drafter"]["draft_n"], 0)
        self.assertFalse(d["drafter"]["enabled"])
        self.assertEqual(d["vram_cap_mib"], 14848)


if __name__ == "__main__":
    unittest.main()
