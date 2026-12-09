"""Hardware-free unit tests for tools/rocm_verify_window_profiler.py."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools import rocm_verify_window_profiler as profiler  # noqa: E402


class TestRocmVerifyWindowProfiler(unittest.TestCase):
    """CI-safe tests covering --print-cmd, --parse-csv, and --scratch-csv."""

    def test_print_cmd_outputs_valid_rocprofv3_invocation(self) -> None:
        """--print-cmd emits rocprofv3 with --scratch-memory-trace, --stats, and cap check."""
        with tempfile.TemporaryDirectory() as tmpdir:
            stdout_buf = io.StringIO()
            stderr_buf = io.StringIO()
            with (
                mock.patch.dict(
                    "os.environ",
                    {"STRATA_HIP_SAFE_CAP_MIB": "15872"},
                    clear=True,
                ),
                redirect_stdout(stdout_buf),
                redirect_stderr(stderr_buf),
            ):
                rc = profiler.main(
                    [
                        "--print-cmd",
                        "--display-mode",
                        "headless",
                        "--out-dir",
                        tmpdir,
                        "--command",
                        "./build/strata_bench --verify-rounds 10",
                    ]
                )

            self.assertEqual(rc, 0)
            self.assertEqual(stderr_buf.getvalue(), "")
            out = stdout_buf.getvalue().strip()
            self.assertIn("STRATA_HIP_SAFE_CAP_MIB=15872", out)
            self.assertIn("rocprofv3", out)
            self.assertIn("--kernel-trace", out)
            self.assertIn("--hip-trace", out)
            self.assertIn("--scratch-memory-trace", out)
            self.assertIn("--stats", out)
            self.assertIn("--output-format csv pftrace", out)
            self.assertIn(tmpdir, out)
            self.assertIn("-- ./build/strata_bench --verify-rounds 10", out)

    def test_hip_safe_cap_checks_headless_and_display_limits(self) -> None:
        """STRATA_HIP_SAFE_CAP_MIB validates headless (15872) and display (15360) caps."""
        headless_ok = profiler.check_hip_safe_cap(
            mode="headless", env={"STRATA_HIP_SAFE_CAP_MIB": "15872"}
        )
        self.assertTrue(headless_ok.ok)
        self.assertEqual(headless_ok.effective_mib, 15872)

        display_ok = profiler.check_hip_safe_cap(
            mode="display", env={"STRATA_HIP_SAFE_CAP_MIB": "15360"}
        )
        self.assertTrue(display_ok.ok)
        self.assertEqual(display_ok.effective_mib, 15360)

        display_over = profiler.check_hip_safe_cap(
            mode="display", env={"STRATA_HIP_SAFE_CAP_MIB": "15872"}
        )
        self.assertFalse(display_over.ok)
        self.assertIsNotNone(display_over.warning)

    def test_parse_csv_buckets_and_json_output(self) -> None:
        """--parse-csv buckets GDN/QSA/MoE/lm_head_LoRA/MTP/Other and sums to 100%."""
        csv_content = "\n".join(
            [
                "Name,Calls,TotalDurationNs",
                "gdn_chunk_delta_kernel,30,30000000",
                "qsa_flash_attn_decode_kernel,10,20000000",
                "fused_moe_down_proj_kernel,40,35000000",
                "lm_head_lora_proj_b_kernel,10,10000000",
                "mtp_verify_draft_kernel,10,20000000",
                "rmsnorm_misc_kernel,20,5000000",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "run_kernel_stats.csv"
            csv_path.write_text(csv_content, encoding="utf-8")

            stdout_buf = io.StringIO()
            with redirect_stdout(stdout_buf):
                rc = profiler.main(
                    [
                        "--parse-csv",
                        str(csv_path),
                        "--rounds",
                        "10",
                        "--json",
                    ]
                )

            self.assertEqual(rc, 0)
            data = json.loads(stdout_buf.getvalue())
            self.assertEqual(data["rounds"], 10)
            self.assertAlmostEqual(data["total_ms_per_round"], 12.0, places=4)
            self.assertAlmostEqual(data["buckets"]["GDN"]["ms_per_round"], 3.0, places=4)
            self.assertAlmostEqual(data["buckets"]["QSA"]["ms_per_round"], 2.0, places=4)
            self.assertAlmostEqual(data["buckets"]["MoE"]["ms_per_round"], 3.5, places=4)
            self.assertAlmostEqual(data["buckets"]["lm_head_LoRA"]["ms_per_round"], 1.0, places=4)
            self.assertAlmostEqual(data["buckets"]["MTP"]["ms_per_round"], 2.0, places=4)
            self.assertAlmostEqual(data["buckets"]["Other"]["ms_per_round"], 0.5, places=4)
            self.assertTrue(data["mtp_pass"])

            pct_sum = sum(b["pct_of_round"] for b in data["buckets"].values())
            self.assertAlmostEqual(pct_sum, 100.0, places=2)

            md = profiler.format_markdown_report(data)
            self.assertIn("| Bucket | ms/round | % of round | Calls |", md)
            self.assertIn("11.86–12.01 ms/round", md)

    def test_scratch_csv_pass_and_fail(self) -> None:
        """--scratch-csv passes on 0 rows and fails on non-zero allocation."""
        kernel_csv_content = "KernelName,Calls,DurationNs\ngdn_state_vec2,1,1000000\n"
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            kcsv = tmp / "k_kernel_stats.csv"
            kcsv.write_text(kernel_csv_content, encoding="utf-8")

            clean_scratch = tmp / "clean_scratch_memory_trace.csv"
            clean_scratch.write_text("Operation,AllocationSize\n", encoding="utf-8")
            report_pass = profiler.parse_kernel_stats_csv(
                kcsv, rounds=1, scratch_csv=clean_scratch
            )
            self.assertIs(report_pass["scratch_spill_pass"], True)
            self.assertEqual(report_pass["scratch_total_bytes"], 0)

            spilled_scratch = tmp / "spilled_scratch_memory_trace.csv"
            spilled_scratch.write_text(
                "Operation,AllocationSize\nALLOC,65536\n", encoding="utf-8"
            )
            report_fail = profiler.parse_kernel_stats_csv(
                kcsv, rounds=1, scratch_csv=spilled_scratch
            )
            self.assertIs(report_fail["scratch_spill_pass"], False)
            self.assertEqual(report_fail["scratch_total_bytes"], 65536)


if __name__ == "__main__":
    unittest.main()
