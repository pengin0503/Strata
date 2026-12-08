"""Unit tests for tools/strata_guard.py."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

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
            rep = SG.run_preflight(env=good_env, vram_mib=14000, ram_mib=20000, pagefile_mib=0, io_read_mbps=0, sdma_mbps=8200, sentinel_path=sent, require_metrics=True)
            self.assertTrue(rep.ok)
            self.assertFalse(sent.exists())

            bad1 = SG.run_preflight(env={**good_env, "GPU_MAX_HW_QUEUES": "1"}, sentinel_path=sent)
            self.assertFalse(bad1.ok)
            bad6 = SG.run_preflight(env={**good_env, "GPU_MAX_HW_QUEUES": "6"}, sentinel_path=sent)
            self.assertFalse(bad6.ok)
            bad_hc = SG.run_preflight(env={**good_env, "STRATA_HC_Q8": "1"}, sentinel_path=sent)
            self.assertFalse(bad_hc.ok)
            bad_vmm = SG.run_preflight(env={**good_env, "STRATA_HIP_VMM": "1"}, sentinel_path=sent)
            self.assertFalse(bad_vmm.ok)
            bad_async = SG.run_preflight(env={**good_env, "STRATA_VERIFY_ASYNC_LAUNCH": "1"}, sentinel_path=sent)
            self.assertFalse(bad_async.ok)
            bad_sdma_env = SG.run_preflight(env={**good_env, "PAL_DISABLE_SDMA": "0"}, sentinel_path=sent)
            self.assertFalse(bad_sdma_env.ok)
            bad_ple = SG.run_preflight(env={**good_env, "STRATA_RDNA23_NO_PLE_MMAP": "1"}, sentinel_path=sent)
            self.assertFalse(bad_ple.ok)

            deg = SG.run_preflight(env=good_env, sdma_mbps=3200, sentinel_path=sent)
            self.assertFalse(deg.ok)
            self.assertTrue(deg.sentinel_written)
            self.assertTrue(sent.exists())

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
