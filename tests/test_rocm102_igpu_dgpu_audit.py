#!/usr/bin/env python3
"""Unit tests for tools/rocm102_igpu_dgpu_audit.py (Python stdlib only)."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tools import rocm102_igpu_dgpu_audit as audit  # noqa: E402


ROCMINFO_IGPU_FIRST = """\
==========
HSA Agents
==========
*******
Agent 1
*******
  Name:                    AMD Ryzen 7 9700X 8-Core Processor
  Uuid:                    CPU-XX
  Marketing Name:          AMD Ryzen 7 9700X 8-Core Processor
  Feature:                 None specified
  Device Type:             CPU
  Compute Unit:            16
*******
Agent 2
*******
  Name:                    gfx1036
  Uuid:                    GPU-IGPU0001
  Marketing Name:          AMD Radeon Graphics
  Feature:                 KERNEL_DISPATCH
  Device Type:             GPU
  Compute Unit:            2
*******
Agent 3
*******
  Name:                    gfx1101
  Uuid:                    GPU-7800XT0002
  Marketing Name:          AMD Radeon RX 7800 XT
  Feature:                 KERNEL_DISPATCH
  Device Type:             GPU
  Compute Unit:            60
*** Done ***
"""


def _create_mock_drm_tree(
    root: Path,
    dgpu_connected: bool,
    igpu_connected: bool,
) -> Path:
    # card0 = RX 7800 XT (0x1002:0x747e)
    c0_dev = root / "card0" / "device"
    c0_dev.mkdir(parents=True)
    (c0_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
    (c0_dev / "device").write_text("0x747e\n", encoding="utf-8")
    (c0_dev / "mem_info_vram_total").write_text(f"{16 * audit.GIB}\n", encoding="utf-8")

    c0_dp = root / "card0-DP-1"
    c0_dp.mkdir(parents=True)
    (c0_dp / "status").write_text("connected\n" if dgpu_connected else "disconnected\n", encoding="utf-8")
    (c0_dp / "enabled").write_text("enabled\n" if dgpu_connected else "disabled\n", encoding="utf-8")

    # card1 = Ryzen 7 9700X iGPU (0x1002:0x164e)
    c1_dev = root / "card1" / "device"
    c1_dev.mkdir(parents=True)
    (c1_dev / "vendor").write_text("0x1002\n", encoding="utf-8")
    (c1_dev / "device").write_text("0x164e\n", encoding="utf-8")
    (c1_dev / "mem_info_vram_total").write_text(f"{512 * audit.MIB}\n", encoding="utf-8")

    c1_hdmi = root / "card1-HDMI-A-1"
    c1_hdmi.mkdir(parents=True)
    (c1_hdmi / "status").write_text("connected\n" if igpu_connected else "disconnected\n", encoding="utf-8")
    (c1_hdmi / "enabled").write_text("enabled\n" if igpu_connected else "disabled\n", encoding="utf-8")
    return root


class TestRocm102PreflightAudit(unittest.TestCase):
    def test_hardware_free_json_display_profile_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = audit.main(["--hardware-free", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "PASS")
        self.assertTrue(payload["hardware_free"])
        self.assertEqual(payload["summary"]["fail"], 0)
        self.assertEqual(payload["summary"]["warn"], 0)
        self.assertEqual(payload["strata_profile"]["profile_name"], "linux_rocm_display")
        self.assertEqual(payload["strata_profile"]["vram_cap_gib"], 15.0)
        self.assertEqual(payload["strata_profile"]["vram_cap_mib"], 15360)
        self.assertEqual(payload["recommended_env"]["ROCR_VISIBLE_DEVICES"], "0")
        self.assertEqual(payload["recommended_env"]["HIP_VISIBLE_DEVICES"], "0")

    def test_hardware_free_json_headless_profile_passes(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = audit.main(["--hardware-free", "--hardware-free-profile", "headless", "--json"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["status"], "PASS")
        self.assertEqual(payload["strata_profile"]["profile_name"], "linux_rocm_headless")
        self.assertEqual(payload["strata_profile"]["vram_cap_gib"], 15.5)
        self.assertEqual(payload["strata_profile"]["vram_cap_mib"], 15872)

    def test_dpkg_query_direct_apt_and_missing_packages(self) -> None:
        ok_res = audit.audit_rocm_packages(audit.HARDWARE_FREE_DPKG_OUTPUT)
        self.assertEqual(ok_res.status, "PASS")
        self.assertEqual(ok_res.details["missing"], [])

        partial = "amdrocm10.2-gfx1101\tinstall ok installed\t10.2.0-1\n"
        fail_res = audit.audit_rocm_packages(partial)
        self.assertEqual(fail_res.status, "FAIL")
        self.assertEqual(fail_res.details["missing"], ["amdrocm-core-sdk10.2-gfx1101"])
        self.assertTrue(any("amdgpu-install" in r for r in fail_res.remediation))

        with_legacy = (
            audit.HARDWARE_FREE_DPKG_OUTPUT
            + "amdgpu-install\tinstall ok installed\t6.3.60300-1\n"
        )
        warn_res = audit.audit_rocm_packages(with_legacy)
        self.assertEqual(warn_res.status, "WARN")
        self.assertTrue(warn_res.details["amdgpu_install_detected"])

    def test_rocminfo_parser_and_visibility_indices(self) -> None:
        agents = audit.parse_rocminfo(audit.HARDWARE_FREE_ROCMINFO_OUTPUT)
        self.assertEqual(len(agents), 3)
        self.assertEqual(agents[1].agent_id, 2)
        self.assertEqual(agents[1].name, "gfx1101")
        self.assertEqual(agents[1].marketing_name, "AMD Radeon RX 7800 XT")
        self.assertTrue(agents[1].has_kernel_dispatch)
        self.assertEqual(agents[1].gpu_ordinal, 0)
        self.assertEqual(agents[2].gpu_ordinal, 1)

        # When iGPU is Agent 2 and RX 7800 XT is Agent 3, recommended GPU ordinal must be "1"
        res, rec_env = audit.audit_rocminfo_and_visibility(
            ROCMINFO_IGPU_FIRST,
            {"ROCR_VISIBLE_DEVICES": "1", "HIP_VISIBLE_DEVICES": "1"},
        )
        self.assertEqual(rec_env["ROCR_VISIBLE_DEVICES"], "1")
        self.assertEqual(rec_env["HIP_VISIBLE_DEVICES"], "1")
        self.assertFalse(res.details["is_agent_2"])
        self.assertEqual(res.status, "WARN")

        # Unpinned env with iGPU coexistence + HSA_OVERRIDE_GFX_VERSION triggers WARN
        res_unpinned, _ = audit.audit_rocminfo_and_visibility(
            audit.HARDWARE_FREE_ROCMINFO_OUTPUT,
            {"HSA_OVERRIDE_GFX_VERSION": "11.0.1"},
        )
        self.assertEqual(res_unpinned.status, "WARN")
        self.assertTrue(any("export ROCR_VISIBLE_DEVICES=0" in r for r in res_unpinned.remediation))
        self.assertTrue(any("unset HSA_OVERRIDE_GFX_VERSION" in r for r in res_unpinned.remediation))

    def test_drm_sysfs_display_and_headless_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            drm_disp = _create_mock_drm_tree(Path(tmp) / "drm_disp", dgpu_connected=True, igpu_connected=False)
            cards_disp = audit.scan_drm_cards(drm_disp)
            chk_disp, prof_disp = audit.audit_drm_display_profile(cards_disp, str(drm_disp))
            self.assertEqual(chk_disp.status, "PASS")
            assert prof_disp is not None
            self.assertEqual(prof_disp["profile_name"], "linux_rocm_display")
            self.assertEqual(prof_disp["vram_cap_gib"], 15.0)

            drm_head = _create_mock_drm_tree(Path(tmp) / "drm_head", dgpu_connected=False, igpu_connected=True)
            cards_head = audit.scan_drm_cards(drm_head)
            chk_head, prof_head = audit.audit_drm_display_profile(cards_head, str(drm_head))
            self.assertEqual(chk_head.status, "PASS")
            assert prof_head is not None
            self.assertEqual(prof_head["profile_name"], "linux_rocm_headless")
            self.assertEqual(prof_head["vram_cap_gib"], 15.5)

    def test_ntfs_models_mount_ro_vs_rw_vs_missing(self) -> None:
        res_ro = audit.audit_models_ntfs_mount(audit.HARDWARE_FREE_PROC_MOUNTS)
        self.assertEqual(res_ro.status, "PASS")
        self.assertTrue(res_ro.details["read_only"])

        rw_mounts = "/dev/nvme1n1p2 /mnt/models ntfs3 rw,relatime 0 0\n"
        res_rw = audit.audit_models_ntfs_mount(rw_mounts)
        self.assertEqual(res_rw.status, "FAIL")
        self.assertFalse(res_rw.details["read_only"])

        empty_mounts = "/dev/nvme0n1p2 / ext4 rw,relatime 0 0\n"
        res_missing = audit.audit_models_ntfs_mount(empty_mounts)
        self.assertEqual(res_missing.status, "FAIL")

    def test_kernel_memlock_thp_swappiness_and_kfd_checks(self) -> None:
        self.assertEqual(audit.audit_swappiness(0).status, "PASS")
        self.assertEqual(audit.audit_swappiness(60).status, "FAIL")

        self.assertEqual(audit.audit_thp("always [madvise] never").status, "PASS")
        self.assertEqual(audit.audit_thp("[always] madvise never").status, "PASS")
        self.assertEqual(audit.audit_thp("always madvise [never]").status, "WARN")

        self.assertEqual(audit.audit_memlock(-1, -1).status, "PASS")
        self.assertEqual(audit.audit_memlock(16 * audit.GIB, 16 * audit.GIB).status, "PASS")
        self.assertEqual(audit.audit_memlock(8 * audit.GIB, 8 * audit.GIB).status, "FAIL")

        kfd_ok = {"exists": True, "is_char_device": True, "rw_accessible": True, "mode": "crw-rw----", "group": "render"}
        self.assertEqual(audit.audit_kfd_and_groups(kfd_ok, ["pengin", "render", "video"]).status, "PASS")
        self.assertEqual(audit.audit_kfd_and_groups(kfd_ok, ["pengin", "video"]).status, "FAIL")
        kfd_no_rw = dict(kfd_ok, rw_accessible=False)
        self.assertEqual(audit.audit_kfd_and_groups(kfd_no_rw, ["pengin", "render", "video"]).status, "FAIL")

    def test_cli_full_mock_flags_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            dpkg_f = base / "dpkg.txt"
            rocm_f = base / "rocminfo.txt"
            mounts_f = base / "mounts.txt"
            drm_dir = _create_mock_drm_tree(base / "drm", dgpu_connected=False, igpu_connected=True)

            dpkg_f.write_text(audit.HARDWARE_FREE_DPKG_OUTPUT, encoding="utf-8")
            rocm_f.write_text(audit.HARDWARE_FREE_ROCMINFO_OUTPUT, encoding="utf-8")
            mounts_f.write_text(audit.HARDWARE_FREE_PROC_MOUNTS, encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = audit.main(
                    [
                        "--json",
                        "--mock-dpkg-file",
                        str(dpkg_f),
                        "--mock-rocminfo-file",
                        str(rocm_f),
                        "--mock-drm-root",
                        str(drm_dir),
                        "--mock-proc-mounts-file",
                        str(mounts_f),
                        "--mock-swappiness",
                        "0",
                        "--mock-thp-enabled",
                        "always [madvise] never",
                        "--mock-memlock-soft",
                        str(16 * audit.GIB),
                        "--mock-memlock-hard",
                        "-1",
                        "--mock-kfd-exists",
                        "true",
                        "--mock-kfd-rw",
                        "true",
                        "--mock-groups",
                        "pengin,render,video",
                        "--mock-env",
                        "ROCR_VISIBLE_DEVICES=0",
                        "--mock-env",
                        "HIP_VISIBLE_DEVICES=0",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["status"], "PASS")
            self.assertFalse(payload["hardware_free"])
            self.assertEqual(payload["strata_profile"]["profile_name"], "linux_rocm_headless")
            self.assertEqual(payload["summary"]["total_checks"], 8)
            self.assertEqual(payload["summary"]["pass"], 8)


if __name__ == "__main__":
    unittest.main()
