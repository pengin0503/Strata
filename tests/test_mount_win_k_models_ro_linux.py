#!/usr/bin/env python3
"""Unit tests for tools/MOUNT-WIN-K-MODELS-RO-LINUX.sh (R34-T5)."""

import os
import pathlib
import subprocess
import tempfile
import unittest


REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "tools" / "MOUNT-WIN-K-MODELS-RO-LINUX.sh"


class TestMountWinKModelsRoLinux(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = pathlib.Path(self.tmpdir.name)
        self.kdrive = self.root / "mnt_win_k"
        self.strata_dir = self.root / "home_user" / "Strata"
        self.target_models = self.strata_dir / "models"
        self.proc_version = self.root / "proc_version"
        self.proc_mounts = self.root / "proc_mounts"
        self.dmesg_file = self.root / "dmesg.log"

        self.kdrive.mkdir(parents=True, exist_ok=True)
        self.strata_dir.mkdir(parents=True, exist_ok=True)

        # Default healthy bare-metal Ubuntu 24.04.5 LTS mocks
        self.proc_version.write_text(
            "Linux version 6.8.0-49-generic (buildd@lcy02-amd64-001) "
            "(x86_64-linux-gnu-gcc-13 (Ubuntu 13.2.0-23ubuntu4) 13.2.0)\n",
            encoding="utf-8",
        )
        self._write_mounts(kdrive_fstype="ntfs3", kdrive_opts="ro,nosuid,nodev,noexec,relatime")

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def _write_mounts(
        self,
        kdrive_fstype: str | None = "ntfs3",
        kdrive_opts: str = "ro,nosuid,nodev,noexec",
        root_fstype: str = "ext4",
        extra_lines: list[str] | None = None,
    ) -> None:
        lines = [
            f"/dev/nvme0n1p2 / {root_fstype} rw,relatime 0 0",
        ]
        if kdrive_fstype is not None:
            lines.append(f"/dev/nvme1n1p1 {self.kdrive} {kdrive_fstype} {kdrive_opts} 0 0")
        if extra_lines:
            lines.extend(extra_lines)
        self.proc_mounts.write_text("\n".join(lines) + "\n", encoding="utf-8")

    def _run_script(self, *extra_args: str) -> subprocess.CompletedProcess[str]:
        cmd = [
            "bash",
            str(SCRIPT_PATH),
            "--proc-version",
            str(self.proc_version),
            "--proc-mounts",
            str(self.proc_mounts),
            "--kdrive-mount",
            str(self.kdrive),
            "--strata-repo-dir",
            str(self.strata_dir),
            "--target-models-dir",
            str(self.target_models),
            *extra_args,
        ]
        return subprocess.run(cmd, capture_output=True, text=True, check=False)

    def test_bash_syntax_valid(self) -> None:
        res = subprocess.run(["bash", "-n", str(SCRIPT_PATH)], capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, msg=res.stderr)

    def test_default_dry_run_baremetal_ro_ntfs3_primary_models(self) -> None:
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        gguf = models_dir / "Qwen3-32B-Q4_K_M.gguf"
        gguf.write_bytes(b"GGUF-MOCK-HEADER")

        res = self._run_script()
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("Mode: dry-run", res.stdout)
        self.assertIn("Detected bare-metal Linux kernel.", res.stdout)
        self.assertIn("mounted strictly READ-ONLY (ro)", res.stdout)
        self.assertIn(f"Selected primary models directory: {models_dir}", res.stdout)
        self.assertIn("[DRY-RUN] Would create symlink (zero-copy)", res.stdout)
        # Dry-run must NOT create target directory or symlinks
        self.assertFalse(self.target_models.exists())

    def test_wsl2_detection_warns(self) -> None:
        self.proc_version.write_text(
            "Linux version 5.15.153.1-microsoft-standard-WSL2 (root@build) #1 SMP\n",
            encoding="utf-8",
        )
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "model.gguf").write_bytes(b"GGUF")

        res = self._run_script("--check-only")
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("Detected WSL2 kernel", res.stdout)
        self.assertIn("warnings=1", res.stdout)

    def test_rw_mount_warns_and_blocks_check_and_apply(self) -> None:
        self._write_mounts(kdrive_fstype="ntfs3", kdrive_opts="rw,relatime")
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "model.gguf").write_bytes(b"GGUF")

        res_check = self._run_script("--check-only")
        self.assertEqual(res_check.returncode, 2, msg=res_check.stdout + res_check.stderr)
        self.assertIn("READ-WRITE (rw)", res_check.stdout)
        self.assertIn("Refusing unsafe rw NTFS mount", res_check.stdout)

        res_apply = self._run_script("--apply-symlinks")
        self.assertEqual(res_apply.returncode, 2, msg=res_apply.stdout + res_apply.stderr)
        self.assertIn("Aborting --apply-symlinks", res_apply.stdout)
        self.assertFalse(self.target_models.exists())

    def test_fuseblk_ro_mount_accepted(self) -> None:
        self._write_mounts(kdrive_fstype="fuseblk", kdrive_opts="ro,nosuid,nodev,relatime")
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "model.gguf").write_bytes(b"GGUF")

        res = self._run_script("--check-only")
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("Mounted filesystem type", res.stdout)
        self.assertIn("fuseblk", res.stdout)

    def test_unmounted_prints_dirty_bit_guidance_and_fails(self) -> None:
        self._write_mounts(kdrive_fstype=None)

        res = self._run_script("--check-only")
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertIn("is NOT mounted", res.stdout)
        self.assertIn("powercfg /h off", res.stdout)
        self.assertIn("Do NOT run 'ntfsfix' automatically", res.stdout)

    def test_dirty_bit_in_dmesg_triggers_guidance_and_error(self) -> None:
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "model.gguf").write_bytes(b"GGUF")
        self.dmesg_file.write_text(
            '[  12.345678] ntfs3: nvme1n1p1: volume is dirty and "force" flag is not set!\n',
            encoding="utf-8",
        )

        res = self._run_script("--check-only", "--dmesg-file", str(self.dmesg_file))
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertIn("Detected NTFS dirty-bit", res.stdout)
        self.assertIn("powercfg /h off", res.stdout)
        self.assertIn("chkdsk K: /f", res.stdout)

    def test_fallback_order_models_then_strata_models_then_lowercase(self) -> None:
        # 1) Only lowercase 'models'
        lower_dir = self.kdrive / "models"
        lower_dir.mkdir()
        (lower_dir / "a.gguf").write_bytes(b"GGUF")
        res1 = self._run_script("--check-only")
        self.assertEqual(res1.returncode, 0, msg=res1.stdout + res1.stderr)
        self.assertIn(f"using fallback directory: {lower_dir}", res1.stdout)

        # 2) Add 'Strata/models' -> preferred over lowercase 'models'
        strata_models = self.kdrive / "Strata" / "models"
        strata_models.mkdir(parents=True)
        (strata_models / "b.gguf").write_bytes(b"GGUF")
        res2 = self._run_script("--check-only")
        self.assertEqual(res2.returncode, 0, msg=res2.stdout + res2.stderr)
        self.assertIn(f"using fallback directory: {strata_models}", res2.stdout)

        # 3) Add primary 'Models' -> highest priority
        primary_dir = self.kdrive / "Models"
        primary_dir.mkdir()
        (primary_dir / "c.gguf").write_bytes(b"GGUF")
        res3 = self._run_script("--check-only")
        self.assertEqual(res3.returncode, 0, msg=res3.stdout + res3.stderr)
        self.assertIn(f"Selected primary models directory: {primary_dir}", res3.stdout)

    def test_strata_repo_on_ntfs_rejected(self) -> None:
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "m.gguf").write_bytes(b"GGUF")

        # Point Strata repo inside K: NTFS mount
        bad_strata = self.kdrive / "Strata"
        res = self._run_script(
            "--check-only",
            "--strata-repo-dir",
            str(bad_strata),
            "--target-models-dir",
            str(bad_strata / "models"),
        )
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertIn("MUST reside on ext4", res.stdout)

    def test_strata_repo_on_other_ntfs_mount_rejected(self) -> None:
        models_dir = self.kdrive / "Models"
        models_dir.mkdir()
        (models_dir / "m.gguf").write_bytes(b"GGUF")

        self._write_mounts(
            kdrive_fstype="ntfs3",
            kdrive_opts="ro,noexec",
            extra_lines=[f"/dev/nvme1n1p2 {self.strata_dir} ntfs3 rw,relatime 0 0"],
        )

        res = self._run_script("--check-only")
        self.assertEqual(res.returncode, 2, msg=res.stdout + res.stderr)
        self.assertIn("resolves to non-Linux/NTFS filesystem 'ntfs3'", res.stdout)

    def test_print_fstab_works_even_when_unmounted(self) -> None:
        self._write_mounts(kdrive_fstype=None)

        res = self._run_script(
            "--print-fstab",
            "--uuid",
            "1234ABCD5678EF90",
            "--uid",
            "1000",
            "--gid",
            "1000",
        )
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn(
            f"UUID=1234ABCD5678EF90  {self.kdrive}  ntfs3  "
            "ro,nofail,noexec,nodev,nosuid,uid=1000,gid=1000,dmask=022,fmask=133,iocharset=utf8  0  0",
            res.stdout,
        )
        self.assertIn("powercfg /h off", res.stdout)
        self.assertFalse(self.target_models.exists())

    def test_apply_symlinks_creates_zero_copy_links_and_preserves_existing_real_files(self) -> None:
        models_dir = self.kdrive / "Models"
        sub_dir = models_dir / "qwen"
        sub_dir.mkdir(parents=True)
        gguf_root = models_dir / "base.gguf"
        gguf_sub = sub_dir / "qwen4-q4.GGUF"
        non_gguf = models_dir / "README.txt"
        gguf_root.write_bytes(b"GGUF-ROOT")
        gguf_sub.write_bytes(b"GGUF-SUB")
        non_gguf.write_text("ignore me", encoding="utf-8")

        # Pre-create a conflicting real file in target_models to ensure it is NOT overwritten
        self.target_models.mkdir(parents=True)
        existing_real = self.target_models / "base.gguf"
        existing_real.write_bytes(b"EXISTING-REAL-FILE")

        res = self._run_script("--apply-symlinks")
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)

        # Existing real file must be untouched
        self.assertFalse(existing_real.is_symlink())
        self.assertEqual(existing_real.read_bytes(), b"EXISTING-REAL-FILE")
        self.assertIn("Skipping existing non-symlink file", res.stdout)

        # Subdir GGUF must be symlinked (zero-copy)
        link_sub = self.target_models / "qwen" / "qwen4-q4.GGUF"
        self.assertTrue(link_sub.is_symlink())
        self.assertEqual(os.readlink(link_sub), str(gguf_sub))

        # Non-GGUF must not be linked
        self.assertFalse((self.target_models / "README.txt").exists())

        # Re-running --apply-symlinks is idempotent
        res_again = self._run_script("--apply-symlinks")
        self.assertEqual(res_again.returncode, 0, msg=res_again.stdout + res_again.stderr)
        self.assertIn("Symlink already up-to-date", res_again.stdout)

    def test_script_static_safety_invariants(self) -> None:
        content = SCRIPT_PATH.read_text(encoding="utf-8")
        non_comment_lines = [
            line.strip()
            for line in content.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        for line in non_comment_lines:
            self.assertNotRegex(line, r"^(sudo\s+)?ntfsfix\b")
            self.assertNotRegex(line, r"^(sudo\s+)?cp\s+")
            self.assertNotRegex(line, r">>\s*/etc/fstab\b")
            self.assertNotRegex(line, r">\s*/etc/fstab\b")
        self.assertRegex(content, r"powercfg\s+/h\s+off")


if __name__ == "__main__":
    unittest.main()
