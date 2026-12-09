"""Hardware-free unit tests for tools/LINUX-LONGCTX-NEEDLE-BENCH.sh."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "LINUX-LONGCTX-NEEDLE-BENCH.sh"


class TestLinuxLongCtxNeedleBench(unittest.TestCase):
    def test_bash_syntax_and_help(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        h = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("15872", h.stdout)

    def test_dry_run_default_and_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "longctx.json"
            res = subprocess.run(
                ["bash", str(SCRIPT), "--dry-run", "--json-out", str(out_json)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertTrue(out_json.is_file())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["vram_cap_mib"], 15872)
            self.assertEqual(data["os_tag"], "[Linux-ROCm10.2-headless]")
            self.assertEqual(data["swap_delta"], 0)
            self.assertTrue(data["zero_ssd_passed"])
            self.assertEqual(data["contexts"], ["96k", "192k", "256k"])

    def test_custom_contexts(self) -> None:
        res = subprocess.run(
            ["bash", str(SCRIPT), "--dry-run", "--contexts", "96k,192k"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("context=96k", res.stdout)
        self.assertIn("context=192k", res.stdout)
        self.assertNotIn("context=256k", res.stdout)


if __name__ == "__main__":
    unittest.main()
