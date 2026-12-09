"""Hardware-free end-to-end smoke test chaining all Wave 6 deliverables."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestWave6EndToEndSmoke(unittest.TestCase):
    def test_wave6_end_to_end_chain(self) -> None:
        r_build = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "BUILD-STRATA-LINUX-ROCM102.sh"), "--dry-run"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_build.returncode, 0, r_build.stdout + r_build.stderr)

        r_deps = subprocess.run(
            ["bash", str(REPO_ROOT / "tools" / "CHECK-TELEMETRY-DEPS-LINUX.sh"), "--simulate-all-present", "--json"],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_deps.returncode, 0, r_deps.stdout + r_deps.stderr)
        self.assertTrue(json.loads(r_deps.stdout)["all_present"])

        r_auto = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "tools" / "strata_zero_config_autotuner.py"),
                "--prompt",
                "日本語に翻訳して",
                "--prompt-tokens",
                "1024",
                "--conversation-tokens",
                "2048",
                "--accept-rate",
                "0.72",
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_auto.returncode, 0, r_auto.stdout + r_auto.stderr)
        adata = json.loads(r_auto.stdout)
        self.assertEqual(adata["detected_intent"], "translation")
        self.assertEqual(adata["drafter"]["draft_n"], 3)

        with tempfile.TemporaryDirectory() as td:
            ledger_tmp = Path(td) / "LEDGER.md"
            ledger_tmp.write_text("# Measured Ledger\n\nWin11 2026-12-07 preserved.\n", encoding="utf-8")
            r_pipe = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "tools" / "agy_priority_pipeline_runner.py"),
                    "--dry-run",
                    "--append-ledger",
                    str(ledger_tmp),
                    "--format",
                    "json",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_pipe.returncode, 0, r_pipe.stdout + r_pipe.stderr)
            updated = ledger_tmp.read_text(encoding="utf-8")
            self.assertIn("Win11 2026-12-07 preserved.", updated)
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15872", updated)


if __name__ == "__main__":
    unittest.main()
