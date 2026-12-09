#!/usr/bin/env python3
"""Comprehensive unit tests for tools/rx7800xt_dual_os_profile.py."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout

# Allow running `python3 -m unittest` from repository root without installing package.
REPO_ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = REPO_ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import rx7800xt_dual_os_profile as mod  # noqa: E402


SAMPLE_ROCMINFO_DGPU_FIRST = """\
ROCk module is loaded
=====================
HSA Agents
=====================
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Marketing Name:          AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1101
  Uuid:                    GPU-1111111111111111
  Marketing Name:          AMD Radeon RX 7800 XT
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1036
  Uuid:                    GPU-2222222222222222
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
"""

SAMPLE_ROCMINFO_IGPU_FIRST = """\
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1036
  Uuid:                    GPU-2222222222222222
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
*******
Agent 3
*******
  Name:                    gfx1101
  Uuid:                    GPU-1111111111111111
  Marketing Name:          AMD Radeon RX 7800 XT
  Device Type:             GPU
"""

SAMPLE_ROCMINFO_IGPU_ONLY = """\
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Device Type:             CPU
*******
Agent 2
*******
  Name:                    gfx1036
  Marketing Name:          AMD Radeon Graphics
  Device Type:             GPU
"""

SAMPLE_PROC_MOUNTS = """\
/dev/nvme0n1p2 / ext4 rw,relatime 0 0
/dev/nvme1n1p1 /mnt/win_k ntfs3 ro,relatime,uid=1000,gid=1000 0 0
/dev/nvme2n1p1 /mnt/win_fuse fuseblk rw,nosuid,nodev,relatime 0 0
tmpfs /tmp tmpfs rw,nosuid,nodev 0 0
"""


class TestStrictProfileSeparation(unittest.TestCase):
    """Guarantee all 3 OS profiles are strictly separated with exact numeric values."""

    def test_exact_numeric_values_for_all_three_profiles(self) -> None:
        win = mod.get_profile(mod.PROFILE_WIN11_WDDM)
        lin_disp = mod.get_profile(mod.PROFILE_LINUX_ROCM_DISPLAY)
        lin_head = mod.get_profile(mod.PROFILE_LINUX_ROCM_HEADLESS)

        # 1. win11_wddm
        self.assertEqual(win.budget.vram_gib, 14.50)
        self.assertEqual(win.budget.vram_mib, 14848)
        self.assertEqual(win.budget.ram_soft_gib, 24.50)
        self.assertEqual(win.budget.ram_soft_mib, 25088)
        self.assertEqual(win.budget.ram_hard_gib, 25.50)
        self.assertEqual(win.budget.ram_hard_mib, 26112)
        self.assertEqual(win.hip_graph_default, 0)
        self.assertFalse(win.hip_graph_opt_in_allowed)
        self.assertTrue(win.pal_disable_sdma)
        self.assertEqual(win.telemetry_backend, "HWiNFO64")
        self.assertEqual(win.shell, "pwsh")

        # 2. linux_rocm_display
        self.assertEqual(lin_disp.budget.vram_gib, 15.00)
        self.assertEqual(lin_disp.budget.vram_mib, 15360)
        self.assertEqual(lin_disp.budget.ram_soft_gib, 25.50)
        self.assertEqual(lin_disp.budget.ram_soft_mib, 26112)
        self.assertEqual(lin_disp.budget.ram_hard_gib, 26.50)
        self.assertEqual(lin_disp.budget.ram_hard_mib, 27136)
        self.assertEqual(lin_disp.hip_graph_default, 0)
        self.assertTrue(lin_disp.hip_graph_opt_in_allowed)
        self.assertFalse(lin_disp.pal_disable_sdma)
        self.assertEqual(lin_disp.telemetry_backend, "sysfs_hwmon+amd-smi")
        self.assertEqual(lin_disp.shell, "bash")

        # 3. linux_rocm_headless
        self.assertEqual(lin_head.budget.vram_gib, 15.50)
        self.assertEqual(lin_head.budget.vram_mib, 15872)
        self.assertEqual(lin_head.budget.ram_soft_gib, 25.50)
        self.assertEqual(lin_head.budget.ram_soft_mib, 26112)
        self.assertEqual(lin_head.budget.ram_hard_gib, 26.50)
        self.assertEqual(lin_head.budget.ram_hard_mib, 27136)
        self.assertEqual(lin_head.hip_graph_default, 0)
        self.assertTrue(lin_head.hip_graph_opt_in_allowed)
        self.assertFalse(lin_head.pal_disable_sdma)
        self.assertEqual(lin_head.telemetry_backend, "sysfs_hwmon+amd-smi")
        self.assertEqual(lin_head.shell, "bash")

    def test_no_shared_budget_instances_and_immutable(self) -> None:
        win = mod.get_profile(mod.PROFILE_WIN11_WDDM)
        lin_disp = mod.get_profile(mod.PROFILE_LINUX_ROCM_DISPLAY)
        lin_head = mod.get_profile(mod.PROFILE_LINUX_ROCM_HEADLESS)

        # Distinct objects (no shared reference between profiles)
        self.assertIsNot(win.budget, lin_disp.budget)
        self.assertIsNot(lin_disp.budget, lin_head.budget)
        self.assertIsNot(win.budget, lin_head.budget)

        # Distinct VRAM ceilings across all 3 profiles
        self.assertEqual(
            len({win.budget.vram_mib, lin_disp.budget.vram_mib, lin_head.budget.vram_mib}),
            3,
        )
        # Strictly separated RAM ceilings between Windows and Linux
        self.assertNotEqual(win.budget.ram_soft_mib, lin_disp.budget.ram_soft_mib)
        self.assertNotEqual(win.budget.ram_hard_mib, lin_disp.budget.ram_hard_mib)

        # Immutable dataclasses prevent accidental mutation
        with self.assertRaises(FrozenInstanceError):
            win.budget.vram_mib = 16000  # type: ignore[misc]
        with self.assertRaises(FrozenInstanceError):
            lin_head.hip_graph_default = 1  # type: ignore[misc]

    def test_pal_disable_sdma_only_on_windows(self) -> None:
        win_env = mod.build_environment(mod.get_profile(mod.PROFILE_WIN11_WDDM))
        disp_env = mod.build_environment(mod.get_profile(mod.PROFILE_LINUX_ROCM_DISPLAY))
        head_env = mod.build_environment(mod.get_profile(mod.PROFILE_LINUX_ROCM_HEADLESS))

        self.assertEqual(win_env.get("PAL_DISABLE_SDMA"), "1")
        self.assertNotIn("PAL_DISABLE_SDMA", disp_env)
        self.assertNotIn("PAL_DISABLE_SDMA", head_env)


class TestOsAndDisplayAutoDetection(unittest.TestCase):
    """Verify automatic detection of Windows 11 and Linux display vs headless."""

    def _create_fake_drm_tree(
        self,
        root: Path,
        *,
        dgpu_connected: bool,
        igpu_connected: bool = False,
    ) -> None:
        # card0: Ryzen 7 9700X iGPU (non-0x747e)
        (root / "card0" / "device").mkdir(parents=True)
        (root / "card0" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
        (root / "card0" / "device" / "device").write_text("0x164e\n", encoding="utf-8")
        (root / "card0-HDMI-A-1").mkdir(parents=True)
        (root / "card0-HDMI-A-1" / "status").write_text(
            "connected\n" if igpu_connected else "disconnected\n",
            encoding="utf-8",
        )

        # card1: RX 7800 XT (0x1002:0x747e)
        (root / "card1" / "device").mkdir(parents=True)
        (root / "card1" / "device" / "vendor").write_text("0x1002\n", encoding="utf-8")
        (root / "card1" / "device" / "device").write_text("0x747e\n", encoding="utf-8")
        (root / "card1-DP-1").mkdir(parents=True)
        (root / "card1-DP-1" / "status").write_text(
            "connected\n" if dgpu_connected else "disconnected\n",
            encoding="utf-8",
        )
        (root / "card1-HDMI-A-1").mkdir(parents=True)
        (root / "card1-HDMI-A-1" / "status").write_text("disconnected\n", encoding="utf-8")

    def test_detect_windows_11(self) -> None:
        res = mod.detect_os_profile(platform_override="win32")
        self.assertEqual(res.profile_name, mod.PROFILE_WIN11_WDDM)

    def test_detect_linux_dgpu_display(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp) / "drm"
            self._create_fake_drm_tree(drm, dgpu_connected=True, igpu_connected=False)
            res = mod.detect_os_profile(platform_override="linux", drm_root=drm)
            self.assertEqual(res.profile_name, mod.PROFILE_LINUX_ROCM_DISPLAY)
            self.assertEqual(res.dgpu_drm_card, "card1")
            self.assertEqual(res.dgpu_connectors["card1-DP-1"], "connected")

    def test_detect_linux_igpu_display_dgpu_headless(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drm = Path(tmp) / "drm"
            self._create_fake_drm_tree(drm, dgpu_connected=False, igpu_connected=True)
            res = mod.detect_os_profile(platform_override="linux", drm_root=drm)
            self.assertEqual(res.profile_name, mod.PROFILE_LINUX_ROCM_HEADLESS)
            self.assertEqual(res.dgpu_drm_card, "card1")
            self.assertEqual(res.dgpu_connectors["card1-DP-1"], "disconnected")

    def test_detect_linux_missing_sysfs_falls_back_conservatively(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            res = mod.detect_os_profile(
                platform_override="linux",
                drm_root=Path(tmp) / "nonexistent_drm",
            )
            self.assertEqual(res.profile_name, mod.PROFILE_LINUX_ROCM_DISPLAY)


class TestDualGpuGfx1101Pinning(unittest.TestCase):
    """Verify gfx1101 isolation and strict refusal to select Ryzen 7 9700X iGPU."""

    def test_rocminfo_dgpu_agent2_pinned_as_gpu0(self) -> None:
        pin = mod.resolve_gfx1101_pinning(rocminfo_text=SAMPLE_ROCMINFO_DGPU_FIRST)
        self.assertTrue(pin.pinned)
        self.assertEqual(pin.source, "rocminfo")
        self.assertEqual(pin.agent_id, 2)
        self.assertEqual(pin.gpu_index, 0)

        env = mod.build_environment(
            mod.get_profile(mod.PROFILE_LINUX_ROCM_DISPLAY),
            gpu_pin=pin,
        )
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "0")
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "0")

    def test_rocminfo_igpu_first_pins_dgpu_as_gpu1_never_igpu(self) -> None:
        pin = mod.resolve_gfx1101_pinning(rocminfo_text=SAMPLE_ROCMINFO_IGPU_FIRST)
        self.assertTrue(pin.pinned)
        self.assertEqual(pin.agent_id, 3)
        self.assertEqual(pin.gpu_index, 1)

        env = mod.build_environment(
            mod.get_profile(mod.PROFILE_LINUX_ROCM_HEADLESS),
            gpu_pin=pin,
        )
        self.assertEqual(env["ROCR_VISIBLE_DEVICES"], "1")
        self.assertEqual(env["HIP_VISIBLE_DEVICES"], "1")

    def test_rocminfo_igpu_only_refuses_to_pin_igpu(self) -> None:
        with self.assertRaises(mod.GpuPinningError) as ctx:
            mod.resolve_gfx1101_pinning(rocminfo_text=SAMPLE_ROCMINFO_IGPU_ONLY)
        self.assertIn("gfx1036", str(ctx.exception))
        self.assertIn("gfx1101", str(ctx.exception))

    def test_kfd_sysfs_fallback_skips_cpu_and_igpu_pins_gfx1101(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            kfd_root = Path(tmp) / "nodes"
            # Node 0: CPU
            (kfd_root / "0").mkdir(parents=True)
            (kfd_root / "0" / "properties").write_text(
                "cpu_cores_count 16\nsimd_count 0\ngfx_target_version 0\n",
                encoding="utf-8",
            )
            # Node 1: Ryzen 7 9700X iGPU (gfx1036 -> 100306)
            (kfd_root / "1").mkdir(parents=True)
            (kfd_root / "1" / "properties").write_text(
                "simd_count 4\ngfx_target_version 100306\ndrm_render_minor 128\n",
                encoding="utf-8",
            )
            # Node 2: RX 7800 XT (gfx1101 -> 110001)
            (kfd_root / "2").mkdir(parents=True)
            (kfd_root / "2" / "properties").write_text(
                "simd_count 120\ngfx_target_version 110001\ndrm_render_minor 129\n",
                encoding="utf-8",
            )

            pin = mod.resolve_gfx1101_pinning(
                rocminfo_text="",
                kfd_nodes_root=kfd_root,
            )
            self.assertTrue(pin.pinned)
            self.assertEqual(pin.source, "sysfs_kfd")
            self.assertEqual(pin.agent_id, 2)
            self.assertEqual(pin.gpu_index, 1)


class TestNtfsPathPolicy(unittest.TestCase):
    """Verify read-only NTFS models are allowed silently while writable NTFS paths warn."""

    def test_readonly_ntfs_model_allowed_without_warning(self) -> None:
        prof = mod.get_profile(mod.PROFILE_LINUX_ROCM_DISPLAY)
        report = mod.evaluate_ntfs_paths(
            prof,
            model_path="/mnt/win_k/Models/Qwen4-14B.gguf",
            repo_path="/home/user/Strata",
            build_path="/home/user/Strata/build",
            cache_path="/home/user/.cache/strata",
            mounts_text=SAMPLE_PROC_MOUNTS,
        )
        self.assertEqual(report["warnings"], [])
        self.assertTrue(report["checked_paths"]["model_read_only"]["allowed"])
        self.assertEqual(report["checked_paths"]["model_read_only"]["fstype"], "ntfs3")
        self.assertIsNone(report["checked_paths"]["model_read_only"]["warning"])

    def test_writable_repo_build_cache_on_ntfs_emit_warnings(self) -> None:
        prof = mod.get_profile(mod.PROFILE_LINUX_ROCM_HEADLESS)
        report = mod.evaluate_ntfs_paths(
            prof,
            model_path="/mnt/win_k/Models/Qwen4-14B.gguf",
            repo_path="/mnt/win_k/Strata",
            build_path="/mnt/win_fuse/build",
            cache_path="/mnt/win_fuse/cache",
            mounts_text=SAMPLE_PROC_MOUNTS,
        )
        # Model path still allowed silently, while all 3 writable NTFS paths warn
        self.assertTrue(report["checked_paths"]["model_read_only"]["allowed"])
        self.assertFalse(report["checked_paths"]["repo_writable"]["allowed"])
        self.assertFalse(report["checked_paths"]["build_writable"]["allowed"])
        self.assertFalse(report["checked_paths"]["cache_writable"]["allowed"])
        self.assertEqual(len(report["warnings"]), 3)


class TestForbiddenFlagsRejection(unittest.TestCase):
    """Verify all globally forbidden flags and OS-specific restrictions are rejected."""

    def test_global_forbidden_flags_rejected_on_all_profiles(self) -> None:
        forbidden_cases = [
            {"STRATA_KV_FP8": "1"},
            {"STRATA_KV_FP8": "true"},
            {"STRATA_HC_Q8": "1"},
            {"STRATA_DRIVE_TEMP": "70"},
            {"STRATA_DRIVE_TEMP": ""},
            {"GPU_MAX_HW_QUEUES": "4"},
            {"HSA_OVERRIDE_GFX_VERSION": "11.0.1"},
        ]
        for profile_name in mod.VALID_PROFILES:
            prof = mod.get_profile(profile_name)
            for bad_env in forbidden_cases:
                with self.subTest(profile=profile_name, bad_env=bad_env):
                    with self.assertRaises(mod.ForbiddenConfigError):
                        mod.build_environment(prof, extra_env=bad_env)

    def test_hip_graph_policy_per_os(self) -> None:
        # Windows 11 WDDM: STRATA_HIP_GRAPH=0 mandatory; opt-in rejected
        win = mod.get_profile(mod.PROFILE_WIN11_WDDM)
        self.assertEqual(mod.build_environment(win)["STRATA_HIP_GRAPH"], "0")
        with self.assertRaises(mod.ForbiddenConfigError):
            mod.build_environment(win, hip_graph_opt_in=True)
        with self.assertRaises(mod.ForbiddenConfigError):
            mod.build_environment(win, extra_env={"STRATA_HIP_GRAPH": "1"})

        # Linux profiles: default 0, opt-in 1 allowed
        for lin_name in (mod.PROFILE_LINUX_ROCM_DISPLAY, mod.PROFILE_LINUX_ROCM_HEADLESS):
            lin = mod.get_profile(lin_name)
            self.assertEqual(mod.build_environment(lin)["STRATA_HIP_GRAPH"], "0")
            self.assertEqual(
                mod.build_environment(lin, hip_graph_opt_in=True)["STRATA_HIP_GRAPH"],
                "1",
            )


class TestLaunchScriptsAndCli(unittest.TestCase):
    """Verify PowerShell 7 / Bash script rendering and CLI --json behavior."""

    def test_powershell_and_bash_script_generation(self) -> None:
        win_bundle = mod.generate_profile_bundle(
            requested_profile=mod.PROFILE_WIN11_WDDM,
            command=["strata.exe", "--serve"],
        )
        ps_script = win_bundle["launch_script"]["content"]
        self.assertEqual(win_bundle["launch_script"]["shell"], "pwsh")
        self.assertIn("# Requires -Version 7.0", ps_script)
        self.assertIn("Remove-Item -Path Env:HSA_OVERRIDE_GFX_VERSION", ps_script)
        self.assertIn("$env:PAL_DISABLE_SDMA = '1'", ps_script)
        self.assertIn("$env:STRATA_HIP_GRAPH = '0'", ps_script)
        self.assertIn("$env:STRATA_VRAM_BUDGET_MIB = '14848'", ps_script)
        self.assertIn("& 'strata.exe' '--serve'", ps_script)

        lin_bundle = mod.generate_profile_bundle(
            requested_profile=mod.PROFILE_LINUX_ROCM_HEADLESS,
            rocminfo_text=SAMPLE_ROCMINFO_IGPU_FIRST,
            mounts_text=SAMPLE_PROC_MOUNTS,
            command=["./build/strata", "--serve"],
        )
        sh_script = lin_bundle["launch_script"]["content"]
        self.assertEqual(lin_bundle["launch_script"]["shell"], "bash")
        self.assertTrue(sh_script.startswith("#!/usr/bin/env bash\n"))
        self.assertIn("unset ", sh_script)
        self.assertIn("HSA_OVERRIDE_GFX_VERSION", sh_script)
        self.assertIn("export ROCR_VISIBLE_DEVICES=1", sh_script)
        self.assertIn("export HIP_VISIBLE_DEVICES=1", sh_script)
        self.assertIn("export STRATA_VRAM_BUDGET_MIB=15872", sh_script)
        self.assertNotIn("PAL_DISABLE_SDMA", sh_script)
        self.assertIn("exec ./build/strata --serve", sh_script)

    def test_cli_json_all_profiles_and_error_exit_codes(self) -> None:
        for profile_arg in ("auto",) + mod.VALID_PROFILES:
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = mod.main(["--profile", profile_arg, "--json"])
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["requested_profile"], profile_arg)
            self.assertIn(payload["profile"]["name"], mod.VALID_PROFILES)

        # CLI must reject forbidden flags with non-zero exit code
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            rc_bad_fp8 = mod.main(["--profile", "linux_rocm_display", "--env", "STRATA_KV_FP8=1"])
        self.assertEqual(rc_bad_fp8, 2)
        self.assertIn("STRATA_KV_FP8", err_buf.getvalue())

        err_buf2 = io.StringIO()
        with redirect_stderr(err_buf2):
            rc_bad_hip = mod.main(["--profile", "win11_wddm", "--hip-graph"])
        self.assertEqual(rc_bad_hip, 2)
        self.assertIn("STRATA_HIP_GRAPH", err_buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
