"""Hardware-free unit tests for tools/BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "BENCH-SUSTAINED-10M-RX7800XT-LINUX.sh"


class TestBenchSustained10mLinux(unittest.TestCase):
    def test_syntax_and_help(self) -> None:
        self.assertEqual(subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True).returncode, 0)
        h = subprocess.run(["bash", str(SCRIPT), "--help"], capture_output=True, text=True)
        self.assertEqual(h.returncode, 0, h.stderr)
        self.assertIn("600", h.stdout)

    def test_dry_run_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sustained.json"
            r = subprocess.run(["bash", str(SCRIPT), "--dry-run", "--json-out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            d = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(d["vram_cap_mib"], 15872)
            self.assertEqual(d["duration_sec"], 600)
            self.assertEqual(d["swap_delta"], 0)
            self.assertTrue(d["zero_ssd_passed"])


if __name__ == "__main__":
    unittest.main()
