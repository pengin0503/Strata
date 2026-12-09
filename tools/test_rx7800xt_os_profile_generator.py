#!/usr/bin/env python3
"""Unit tests for tools/rx7800xt_os_profile_generator.py (stdlib unittest, CI-mockable)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import rx7800xt_os_profile_generator as gen


class TestWin11WddmProfile(unittest.TestCase):
    def test_win11_wddm_invariants_and_powershell_script(self) -> None:
        cfg = gen.build_os_profile_config(
            gen.PROFILE_WIN11_WDDM,
            model_key="qwen4-35b-a3b",
            quant="IQ3_XXS",
            ctx="256K",
            kv_format="k8v4",
            ple_quant="Q5_1",
        )
        self.assertTrue(cfg["verdict"]["compliant"])
        self.assertTrue(cfg["verdict"]["zero_ssd_ok"])
        self.assertEqual(cfg["profile"]["vram_cap_gib"], 14.50)
        self.assertEqual(cfg["profile"]["ram_cap_gib"], 25.50)
        self.assertLessEqual(cfg["packer"]["vram_used_gib"], 14.50)
        self.assertLessEqual(cfg["packer"]["ram_used_gib"], 25.50)

        env = cfg["launch"]["env_vars"]
        self.assertEqual(env["STRATA_HIP_GRAPH"], "0")
        self.assertEqual(env["STRATA_HIP_VMM"], "0")
        self.assertEqual(env["STRATA_HC_Q8"], "0")
        self.assertEqual(env["STRATA_VERIFY_ASYNC_LAUNCH"], "0")
        self.assertEqual(env["PAL_DISABLE_SDMA"], "1")
        self.assertEqual(env["STRATA_NO_QWEN4_MEMORY_GUARD"], "1")

        # Never set GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, or PR #8737 MTP flags
        for forbidden in (
            "GPU_MAX_HW_QUEUES",
            "HSA_OVERRIDE_GFX_VERSION",
            "STRATA_MTP_COND_GRAPH",
            "STRATA_MTP_DUAL_STREAM",
            "STRATA_MTP_FAST_PROB_SAMPLE",
            "STRATA_KV_FP8",
        ):
            self.assertNotIn(forbidden, env)
            self.assertIn(forbidden, cfg["launch"]["unset_env_vars"])

        script = cfg["launch"]["script"]
        self.assertEqual(cfg["launch"]["script_format"], ".ps1")
        self.assertIn("Remove-Item Env:GPU_MAX_HW_QUEUES", script)
        self.assertIn("Remove-Item Env:HSA_OVERRIDE_GFX_VERSION", script)
        self.assertIn("Remove-Item Env:STRATA_MTP_COND_GRAPH", script)
        self.assertIn("$env:PAL_DISABLE_SDMA = '1'", script)
        self.assertIn("$env:STRATA_NO_QWEN4_MEMORY_GUARD = '1'", script)

    def test_win11_blocks_forbidden_env_pr8737_and_hip_graph(self) -> None:
        cfg = gen.build_os_profile_config(
            gen.PROFILE_WIN11_WDDM,
            model_key="qwen4-35b-a3b",
            quant="IQ3_XXS",
            ctx="256K",
            enable_hip_graph=True,
            enable_hip_vmm=True,
            extra_cli_args=["--mtp-cond-graph", "--mtp-dual-stream"],
            existing_env={
                "GPU_MAX_HW_QUEUES": "4",
                "HSA_OVERRIDE_GFX_VERSION": "11.0.0",
                "STRATA_MTP_FAST_PROB_SAMPLE": "1",
                "STRATA_HC_Q8": "1",
                "STRATA_VERIFY_ASYNC_LAUNCH": "1",
            },
        )
        self.assertFalse(cfg["verdict"]["compliant"])
        vtext = "\n".join(cfg["verdict"]["violations"])
        self.assertIn("FORBIDDEN_ENV_GPU_MAX_HW_QUEUES", vtext)
        self.assertIn("FORBIDDEN_ENV_HSA_OVERRIDE_GFX_VERSION", vtext)
        self.assertIn("PR8737_MTP_ENV_BLOCKED", vtext)
        self.assertIn("PR8737_MTP_CLI_BLOCKED", vtext)
        self.assertIn("WIN11_HIP_GRAPH_BLOCKED", vtext)
        self.assertIn("FORBIDDEN_HIP_VMM", vtext)
        self.assertIn("FORBIDDEN_HC_Q8", vtext)
        self.assertIn("WIN11_VERIFY_ASYNC_BLOCKED", vtext)


class TestLinuxRocmNativeProfile(unittest.TestCase):
    def _clean_ubuntu2404_host(self) -> gen.LinuxHostState:
        return gen.LinuxHostState(
            proc_version="Linux version 6.8.0-51-generic (buildd@lcy02-amd64-001) (Ubuntu 13.3.0)",
            os_id="ubuntu",
            os_version_id="24.04",
            rocm_version="10.2.0-123",
            memlock_soft_kib=-1,
            memlock_hard_kib=-1,
            thp_enabled_raw="always [madvise] never",
            swappiness=1,
            has_dev_kfd=True,
        )

    def test_linux_rocm_native_clean_host_and_opt_in_hip_graph(self) -> None:
        cfg = gen.build_os_profile_config(
            gen.PROFILE_LINUX_ROCM_NATIVE,
            model_key="qwen4-35b-a3b",
            quant="IQ3_XXS",
            ctx="256K",
            kv_format="k8v4",
            ple_quant="Q5_1",
            enable_hip_graph=True,
            linux_host_state=self._clean_ubuntu2404_host(),
        )
        self.assertTrue(cfg["verdict"]["compliant"])
        self.assertTrue(cfg["verdict"]["zero_ssd_ok"])
        self.assertEqual(cfg["profile"]["vram_cap_gib"], 15.40)
        self.assertEqual(cfg["profile"]["ram_cap_gib"], 26.50)
        self.assertTrue(cfg["linux_host_audit"]["ready_for_bare_metal"])

        env = cfg["launch"]["env_vars"]
        self.assertEqual(env["STRATA_HIP_GRAPH"], "1")
        self.assertEqual(env["STRATA_HIP_VMM"], "0")
        self.assertEqual(env["STRATA_HC_Q8"], "0")
        self.assertEqual(env["STRATA_LINUX_PLE_MLOCK"], "1")
        self.assertNotIn("GPU_MAX_HW_QUEUES", env)
        self.assertNotIn("HSA_OVERRIDE_GFX_VERSION", env)
        self.assertNotIn("PAL_DISABLE_SDMA", env)

        script = cfg["launch"]["script"]
        self.assertEqual(cfg["launch"]["script_format"], ".sh")
        self.assertIn("unset GPU_MAX_HW_QUEUES", script)
        self.assertIn("unset HSA_OVERRIDE_GFX_VERSION", script)
        self.assertIn("export STRATA_HIP_GRAPH=1", script)
        self.assertIn("export STRATA_HIP_VMM=0", script)

    def test_linux_ubuntu_2604_supported(self) -> None:
        host_2604 = gen.LinuxHostState(
            proc_version="Linux version 6.14.0-10-generic (Ubuntu)",
            os_id="ubuntu",
            os_version_id="26.04",
            rocm_version="10.2.0",
            memlock_soft_kib=32 * 1024 * 1024,
            memlock_hard_kib=32 * 1024 * 1024,
            thp_enabled_raw="always [madvise] never",
            swappiness=1,
            has_dev_kfd=True,
        )
        audit = gen.audit_linux_host(host_2604)
        self.assertTrue(audit["checks"]["ubuntu_supported"])
        self.assertTrue(audit["ready_for_bare_metal"])
        self.assertEqual(audit["warnings"], [])

    def test_linux_warns_on_wsl2_ntfs_mnt_low_memlock_and_bad_thp(self) -> None:
        wsl_host = gen.LinuxHostState(
            proc_version="Linux version 5.15.167.4-microsoft-standard-WSL2 (root@build)",
            os_id="ubuntu",
            os_version_id="24.04",
            rocm_version="10.2.0",
            memlock_soft_kib=64,
            memlock_hard_kib=64,
            thp_enabled_raw="[always] madvise never",
            swappiness=60,
            has_dev_kfd=False,
        )
        cfg = gen.build_os_profile_config(
            gen.PROFILE_LINUX_ROCM_NATIVE,
            model_key="qwen4-35b-a3b",
            quant="IQ3_XXS",
            ctx="256K",
            model_path="/mnt/k/Strata/models/qwen4.gguf",
            ple_path="/mnt/c/models/ple.gguf",
            linux_host_state=wsl_host,
        )
        self.assertFalse(cfg["linux_host_audit"]["ready_for_bare_metal"])
        self.assertTrue(cfg["linux_host_audit"]["checks"]["wsl2_detected"])
        self.assertEqual(len(cfg["linux_host_audit"]["checks"]["ntfs_mnt_paths"]), 2)
        self.assertEqual(cfg["launch"]["env_vars"]["STRATA_LINUX_PLE_MLOCK"], "0")

        wtext = "\n".join(cfg["verdict"]["warnings"])
        self.assertIn("WSL2_DETECTED", wtext)
        self.assertIn("NTFS_MNT_PATH_DETECTED", wtext)
        self.assertIn("MEMLOCK_TOO_LOW", wtext)
        self.assertIn("THP_NOT_MADVISE", wtext)
        self.assertIn("SWAPPINESS_HIGH", wtext)


class TestCLIEndToEnd(unittest.TestCase):
    def test_cli_outputs_files_and_enforces_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out_json = root / "win11_profile.json"
            out_ps1 = root / "launch_win11.ps1"

            rc_ok = gen.main(
                [
                    "--profile", "win11_wddm",
                    "--model", "qwen4-35b-a3b",
                    "--quant", "IQ3_XXS",
                    "--ctx", "256K",
                    "--out-json", str(out_json),
                    "--out-script", str(out_ps1),
                    "--fail-on-violation",
                    "--quiet",
                ],
                env_override={},
            )
            self.assertEqual(rc_ok, 0)
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertTrue(parsed["verdict"]["compliant"])
            self.assertIn("Remove-Item Env:GPU_MAX_HW_QUEUES", out_ps1.read_text(encoding="utf-8"))

            # Fail when forbidden env var or --enable-hip-graph is passed on win11_wddm
            rc_fail = gen.main(
                [
                    "--profile", "win11_wddm",
                    "--enable-hip-graph",
                    "--fail-on-violation",
                    "--quiet",
                ],
                env_override={"GPU_MAX_HW_QUEUES": "2"},
            )
            self.assertEqual(rc_fail, 1)


if __name__ == "__main__":
    unittest.main()
