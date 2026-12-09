"""Hardware-free unit tests for tools/linux_vs_win11_ab_reporter.py."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import linux_vs_win11_ab_reporter as rep  # noqa: E402

SCRIPT = REPO_ROOT / "tools" / "linux_vs_win11_ab_reporter.py"


class TestLinuxVsWin11AbReporter(unittest.TestCase):
    def test_delta_and_speedup_direction(self) -> None:
        d_up, s_up = rep.compute_delta_and_speedup(100.0, 120.0, higher_is_better=True)
        self.assertAlmostEqual(d_up, 20.0, places=4)
        self.assertAlmostEqual(s_up, 1.2, places=4)

        d_lat, s_lat = rep.compute_delta_and_speedup(12.0, 10.0, higher_is_better=False)
        self.assertGreater(d_lat, 0.0)
        self.assertAlmostEqual(s_lat, 1.2, places=4)

    def test_json_and_jsonl_loading(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jl = Path(td) / "runs.jsonl"
            jl.write_text(
                json.dumps({"os_tag": "[Linux-ROCm10.2-headless]", "metric": "iq3_xxs_ja_nolora", "value": 135.0}) + "\n"
                + json.dumps({"os_tag": "[Linux-ROCm10.2-headless]", "metric": "verify_window_ms", "value": 10.5}) + "\n",
                encoding="utf-8",
            )
            proc = subprocess.run([sys.executable, str(SCRIPT), "--input", str(jl), "--format", "json"], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["summary"]["matched_metrics"], 2)

            js = Path(td) / "batch.json"
            js.write_text(json.dumps({"os_tag": "[Linux-ROCm10.2-display]", "metrics": {"ud_iq3_s_ja": 125.0}}), encoding="utf-8")
            proc2 = subprocess.run([sys.executable, str(SCRIPT), "--input", str(js), "--format", "markdown"], capture_output=True, text=True, check=False)
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertIn("[Linux-ROCm10.2-display]", proc2.stdout)

    def test_dual_os_tag_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            win_bad = Path(td) / "win.json"
            win_bad.write_text(json.dumps({"os_tag": "[Win11-WDDM-ROCm10.2]", "metric": "ud_iq3_s_ja", "value": 118.0}), encoding="utf-8")
            p1 = subprocess.run([sys.executable, str(SCRIPT), "--input", str(win_bad)], capture_output=True, text=True, check=False)
            self.assertEqual(p1.returncode, 2)

            untagged = Path(td) / "untagged.json"
            untagged.write_text(json.dumps({"metric": "ud_iq3_s_ja", "value": 122.0}), encoding="utf-8")
            p2 = subprocess.run([sys.executable, str(SCRIPT), "--input", str(untagged)], capture_output=True, text=True, check=False)
            self.assertEqual(p2.returncode, 2)

            p3 = subprocess.run([sys.executable, str(SCRIPT), "--input", str(untagged), "--allow-untagged"], capture_output=True, text=True, check=False)
            self.assertEqual(p3.returncode, 0, p3.stderr)

    def test_dry_run_formats(self) -> None:
        r_md = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--format", "markdown"], capture_output=True, text=True, check=False)
        self.assertEqual(r_md.returncode, 0, r_md.stderr)
        self.assertIn("2026-12-07", r_md.stdout)
        self.assertIn("verify_window_ms", r_md.stdout)

        r_js = subprocess.run([sys.executable, str(SCRIPT), "--dry-run", "--format", "json"], capture_output=True, text=True, check=False)
        self.assertEqual(r_js.returncode, 0, r_js.stderr)
        payload = json.loads(r_js.stdout)
        self.assertEqual(payload["win11_provenance"]["date"], "2026-12-07")
        self.assertEqual(payload["summary"]["matched_metrics"], 11)


if __name__ == "__main__":
    unittest.main()
