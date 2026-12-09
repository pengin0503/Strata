"""Unit tests for tools/strata_guard.py."""
from __future__ import annotations

import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import strata_guard as SG  # noqa: E402

SAMPLE_YAML_CLEAN = """
amdhsa.target: amdgcn-amd-amdhsa--gfx1101
amdhsa.kernels:
  - .name: qsa_decode_ok
    .symbol: qsa_decode_ok.kd
    .private_segment_fixed_size: 0
    .vgpr_count: 96
"""

SAMPLE_YAML_SPILL = """
amdhsa.target: amdgcn-amd-amdhsa--gfx1101
amdhsa.kernels:
  - .name: attn_chunk_kernel_fp8
    .symbol: attn_chunk_kernel_fp8.kd
    .private_segment_fixed_size: 571
    .vgpr_count: 256
"""

GOOD_V0229_FULL_ENV = {
    "STRATA_HC_Q8": "0",
    "STRATA_HIP_GRAPH": "0",
    "STRATA_HIP_VMM": "0",
    "STRATA_VERIFY_ASYNC_LAUNCH": "0",
    "PAL_DISABLE_SDMA": "1",
    "STRATA_NO_QWEN4_MEMORY_GUARD": "1",
    "STRATA_GATEWAY_HEADERS_TIMEOUT_MS": "900000",
}

BASE_Q4_LITE_0SSD_ARGS = [
    "--conversation-spill-mib", "0",
    "--ple-io", "ram",
    "--conversation-cache-min-free-mib", "6656",
    "--mtp-vocab", "0",
    "--mtp-conf", "0.30",
]


class TestStrataGuard(unittest.TestCase):
    def test_preflight_env_and_sdma_sentinel(self) -> None:
        good_env = {
            "STRATA_HC_Q8": "0",
            "STRATA_HIP_GRAPH": "0",
            "STRATA_HIP_VMM": "0",
            "STRATA_VERIFY_ASYNC_LAUNCH": "0",
            "PAL_DISABLE_SDMA": "1",
        }
        with tempfile.TemporaryDirectory() as td:
            sent = Path(td) / "REBOOT_REQUIRED.sentinel"
            rep = SG.run_preflight(
                env=good_env,
                vram_mib=14000,
                ram_mib=20000,
                pagefile_mib=0,
                io_read_mbps=0,
                sdma_mbps=8200,
                sentinel_path=sent,
                require_metrics=True,
            )
            self.assertTrue(rep.ok)
            self.assertFalse(sent.exists())

            for bad_env in (
                {**good_env, "GPU_MAX_HW_QUEUES": "1"},
                {**good_env, "GPU_MAX_HW_QUEUES": "6"},
                {**good_env, "GPU_MAX_HW_QUEUES": "4"},
                {**good_env, "STRATA_HC_Q8": "1"},
                {**good_env, "STRATA_HIP_VMM": "1"},
                {**good_env, "STRATA_VERIFY_ASYNC_LAUNCH": "1"},
                {**good_env, "PAL_DISABLE_SDMA": "0"},
                {**good_env, "STRATA_RDNA23_NO_PLE_MMAP": "1"},
                {**good_env, "STRATA_RDNA23_SPEC": "1"},
                {**good_env, "STRATA_DRIVE_TEMP": "1"},
            ):
                self.assertFalse(SG.run_preflight(env=bad_env, sentinel_path=sent).ok)

            deg = SG.run_preflight(env=good_env, sdma_mbps=3200, sentinel_path=sent)
            self.assertFalse(deg.ok)
            self.assertTrue(deg.sentinel_written)
            self.assertTrue(sent.exists())

    def test_v0229_env_invariants_and_strict_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            sent = Path(td) / "REBOOT_REQUIRED.sentinel"
            # Full v0.2.29 env passes strict preflight
            rep_ok = SG.run_preflight(env=GOOD_V0229_FULL_ENV, sentinel_path=sent, require_v0229_env=True)
            self.assertTrue(rep_ok.ok)
            by_name = {c.name: c for c in rep_ok.checks}
            self.assertEqual(by_name["STRATA_DRIVE_TEMP"].status, "PASS")
            self.assertEqual(by_name["STRATA_RDNA23_SPEC"].status, "PASS")
            self.assertEqual(by_name["GPU_MAX_HW_QUEUES"].status, "PASS")
            self.assertEqual(by_name["PAL_DISABLE_SDMA"].status, "PASS")
            self.assertEqual(by_name["STRATA_VERIFY_ASYNC_LAUNCH"].status, "PASS")
            self.assertEqual(by_name["STRATA_NO_QWEN4_MEMORY_GUARD"].status, "PASS")
            self.assertEqual(by_name["STRATA_GATEWAY_HEADERS_TIMEOUT_MS"].status, "PASS")

            # Missing v0.2.29 env vars FAIL when require_v0229_env=True
            minimal = {k: v for k, v in GOOD_V0229_FULL_ENV.items() if k not in ("STRATA_NO_QWEN4_MEMORY_GUARD", "STRATA_GATEWAY_HEADERS_TIMEOUT_MS")}
            rep_missing = SG.run_preflight(env=minimal, sentinel_path=sent, require_v0229_env=True)
            self.assertFalse(rep_missing.ok)

            # Wrong values always FAIL even when require_v0229_env=False
            self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_NO_QWEN4_MEMORY_GUARD": "0"}, sentinel_path=sent).ok)
            self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_GATEWAY_HEADERS_TIMEOUT_MS": "300000"}, sentinel_path=sent).ok)
            self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_GATEWAY_HEADERS_TIMEOUT_MS": "invalid"}, sentinel_path=sent).ok)

            # PR #8737 blocked MTP flags and tau/gate rules
            for flag in ("STRATA_MTP_COND_GRAPH", "STRATA_MTP_DUAL_STREAM", "STRATA_MTP_FAST_PROB_SAMPLE"):
                self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, flag: "1"}, sentinel_path=sent).ok)
                self.assertTrue(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, flag: "0"}, sentinel_path=sent).ok)

            self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_SPEC_PROB": "1", "STRATA_MTP_STOCH_TAU": "0.15", "STRATA_SPEC_PROB_GATE": "pick"}, sentinel_path=sent).ok)
            self.assertTrue(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_SPEC_PROB": "1", "STRATA_MTP_STOCH_TAU": "0.15", "STRATA_SPEC_PROB_GATE": "top"}, sentinel_path=sent).ok)
            self.assertFalse(SG.run_preflight(env={**GOOD_V0229_FULL_ENV, "STRATA_MTP_2TIER_VOCAB": "1", "STRATA_MTP_Q8_SM60": "1"}, sentinel_path=sent).ok)

    def test_v0229_launch_args_0ssd_pr8282_and_yarn_orig_ctx_8373(self) -> None:
        # 0-SSD conversation cache flags
        self.assertTrue(SG.audit_launch_args(BASE_Q4_LITE_0SSD_ARGS, binary_kind="strata-q4-lite").ok)
        self.assertFalse(SG.audit_launch_args(["--ple-io", "ram", "--conversation-cache-min-free-mib", "6656"], binary_kind="strata").ok)
        self.assertFalse(SG.audit_launch_args(["--conversation-spill-mib", "0", "--ple-io", "ssd", "--conversation-cache-min-free-mib", "6656"], binary_kind="strata").ok)
        self.assertFalse(SG.audit_launch_args(["--conversation-spill-mib", "0", "--ple-io", "ram", "--conversation-cache-min-free-mib", "4096"], binary_kind="strata").ok)

        # PR #8282 --draft-vocab / --embed-host off
        base_no_vocab = ["--conversation-spill-mib", "0", "--ple-io", "ram", "--conversation-cache-min-free-mib", "6656", "--mtp-conf", "0.30"]
        self.assertFalse(SG.audit_launch_args(base_no_vocab + ["--draft-vocab", r"K:\Strata\vocab.bin"], binary_kind="strata-q4-lite", platform="win32").ok)
        self.assertFalse(SG.audit_launch_args(base_no_vocab + ["--draft-vocab", r"K:\Strata\vocab.bin", "--mtp-screen", "--embed-host", "off"], binary_kind="strata-q4-lite", platform="win32").ok)
        self.assertTrue(SG.audit_launch_args(base_no_vocab + ["--draft-vocab", r"K:\Strata\vocab.bin", "--embed-host", "off"], binary_kind="strata-q4-lite", platform="win32").ok)

        # #8373 --yarn-orig-ctx 1048576
        ok_yarn = SG.audit_launch_args(BASE_Q4_LITE_0SSD_ARGS + ["--ctx-size", "524288", "--yarn-orig-ctx", "1048576"], binary_kind="strata-q4-lite")
        self.assertTrue(ok_yarn.ok)
        yarn_chk = next(c for c in ok_yarn.checks if c.name == "--yarn-orig-ctx")
        self.assertEqual(yarn_chk.status, "PASS")

        bad_yarn_val = SG.audit_launch_args(BASE_Q4_LITE_0SSD_ARGS + ["--yarn-orig-ctx", "524288"], binary_kind="strata-q4-lite")
        self.assertFalse(bad_yarn_val.ok)
        bad_longctx_missing = SG.audit_launch_args(BASE_Q4_LITE_0SSD_ARGS + ["--ctx-size", "524288"], binary_kind="strata-q4-lite")
        self.assertFalse(bad_longctx_missing.ok)

    def test_doctor_and_preflight_json_cli(self) -> None:
        doc_ok = SG.run_doctor(
            env=GOOD_V0229_FULL_ENV,
            vram_mib=14000,
            ram_mib=20000,
            pagefile_mib=0,
            io_read_mbps=0,
            sdma_mbps=8200,
            require_metrics=True,
            require_v0229_env=True,
            launch_args=BASE_Q4_LITE_0SSD_ARGS + ["--yarn-orig-ctx", "1048576"],
            binary_kind="strata-q4-lite",
            ctx_k=256,
            kv_bits=4,
            batch_size=1,
        )
        self.assertTrue(doc_ok.ok)
        self.assertEqual(doc_ok.version, "v0.2.29")
        self.assertEqual(doc_ok.summary["fail"], 0)
        self.assertGreater(doc_ok.summary["pass"], 0)

        # CLI: preflight --json and doctor --json
        with patch.dict("os.environ", GOOD_V0229_FULL_ENV, clear=True):
            buf_pre = io.StringIO()
            with patch("sys.stdout", buf_pre):
                rc_pre = SG.main(["preflight", "--json", "--require-v0229-env"])
            self.assertEqual(rc_pre, 0)
            pre_json = json.loads(buf_pre.getvalue())
            self.assertTrue(pre_json["ok"])

            buf_doc = io.StringIO()
            with patch("sys.stdout", buf_doc):
                rc_doc = SG.main(["doctor", "--json", "--binary-kind", "strata-q4-lite", "--", *BASE_Q4_LITE_0SSD_ARGS, "--yarn-orig-ctx", "1048576"])
            self.assertEqual(rc_doc, 0)
            doc_json = json.loads(buf_doc.getvalue())
            self.assertTrue(doc_json["ok"])
            self.assertEqual(doc_json["version"], "v0.2.29")
            self.assertIn("summary", doc_json)
            self.assertIsNotNone(doc_json["launch_args"])

        # CLI: doctor fails cleanly with exit code 1 when v0.2.29 env is missing
        with patch.dict("os.environ", {"STRATA_HC_Q8": "0"}, clear=True):
            buf_fail = io.StringIO()
            with patch("sys.stdout", buf_fail):
                rc_fail = SG.main(["doctor", "--json"])
            self.assertEqual(rc_fail, 1)
            self.assertFalse(json.loads(buf_fail.getvalue())["ok"])

    def test_audit_spills(self) -> None:
        ok_rep = SG.audit_spills_text(SAMPLE_YAML_CLEAN)
        self.assertTrue(ok_rep.ok)
        self.assertEqual(ok_rep.audited_kernels, 1)

        bad_rep = SG.audit_spills_text(SAMPLE_YAML_SPILL)
        self.assertFalse(bad_rep.ok)
        self.assertEqual(len(bad_rep.violations), 1)
        self.assertEqual(bad_rep.violations[0].kernel.private_segment_fixed_size, 571)

    def test_watch_4state_ladder_csv_and_json(self) -> None:
        csv_text = "Time,GPU Memory Allocated [MB],GPU Shared [MB],GPU Memory Junction [C],Pagefile [MB],IO_Read [MB/s]\n10:00,13800,10,78,0,0\n10:01,14000,40,84,0,0\n10:02,14000,70,87,0,0\n"
        rep = SG.run_watch(csv_text)
        self.assertTrue(rep.ok)
        self.assertEqual(rep.worst_state, SG.WatchState.S2_ORANGE)

        red_json = json.dumps({"dedicated_vram_mib": 14900, "shared_vram_mib": 10, "t_mem_c": 96, "pagefile_mib": 0, "io_read_mbps": 0})
        rep_red = SG.run_watch(red_json)
        self.assertFalse(rep_red.ok)
        self.assertEqual(rep_red.worst_state, SG.WatchState.S3_RED)
        self.assertTrue(rep_red.emergency)

        # Power preset ceiling check (180W + 5W tolerance = 185W)
        pwr_json = json.dumps({"dedicated_vram_mib": 12000, "shared_vram_mib": 0, "t_mem_c": 75, "pagefile_mib": 0, "io_read_mbps": 0, "gpu_power_w": 195.0})
        rep_pwr = SG.run_watch(pwr_json, power_preset="180w")
        self.assertEqual(rep_pwr.worst_state, SG.WatchState.S1_YELLOW)
        self.assertTrue(any("180w preset" in r for r in rep_pwr.evaluations[0].reasons))

    def test_rollback_atomic_preserves_golden(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pdir = Path(td)
            (pdir / SG.GOLDEN_PROFILE_FILENAME).write_text('{"version":"v000"}\n', encoding="utf-8")
            (pdir / SG.LKG_PROFILE_FILENAME).write_text('{"version":"v002"}\n', encoding="utf-8")
            (pdir / SG.ACTIVE_PROFILE_FILENAME).write_text('{"version":"v003"}\n', encoding="utf-8")

            res = SG.run_rollback(pdir, target="lkg")
            self.assertTrue(res.ok)
            self.assertTrue(res.golden_preserved)
            self.assertEqual(json.loads((pdir / SG.ACTIVE_PROFILE_FILENAME).read_text())["version"], "v002")

            res_g = SG.run_rollback(pdir, target="golden")
            self.assertEqual(json.loads((pdir / SG.ACTIVE_PROFILE_FILENAME).read_text())["version"], "v000")
            self.assertTrue(res_g.golden_preserved)


if __name__ == "__main__":
    unittest.main()
