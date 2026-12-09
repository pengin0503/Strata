"""Hardware-free unit tests for tools/agy_priority_pipeline_runner.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "tools" / "agy_priority_pipeline_runner.py"


class TestAgyPriorityPipelineRunner(unittest.TestCase):
    def test_dry_run_json_and_ledger_snippet(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            snippet_path = Path(td) / "ledger_snippet.md"
            r = subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT),
                    "--dry-run",
                    "--vram-cap-mib",
                    "15872",
                    "--format",
                    "json",
                    "--write-ledger-snippet",
                    str(snippet_path),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            data = json.loads(r.stdout)
            self.assertTrue(data["passed"])
            self.assertEqual(data["os_tag"], "[Linux-ROCm10.2-headless]")
            self.assertEqual(data["stages_passed"], data["stages_total"])
            self.assertTrue(snippet_path.is_file())
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15872", snippet_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
