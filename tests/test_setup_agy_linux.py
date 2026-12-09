"""Hardware-free, CI-safe unittest suite for tools/SETUP-AGY-LINUX.sh."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "tools" / "SETUP-AGY-LINUX.sh"

POINTER_START = "<!-- STRATA-RX7800XT-POINTER-START -->"
POINTER_END = "<!-- STRATA-RX7800XT-POINTER-END -->"


class TestSetupAgyLinux(unittest.TestCase):
    """Tests for tools/SETUP-AGY-LINUX.sh (stdlib-only, no GPU/ROCm required)."""

    def _run_script(
        self,
        *args: str,
        env: dict[str, str] | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", str(SCRIPT_PATH), *args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_bash_syntax_check(self) -> None:
        """1. `bash -n tools/SETUP-AGY-LINUX.sh` syntax check passes."""
        self.assertTrue(SCRIPT_PATH.is_file(), f"Missing script: {SCRIPT_PATH}")
        result = subprocess.run(
            ["bash", "-n", str(SCRIPT_PATH)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            f"bash -n failed:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )

    def test_help_lists_required_options(self) -> None:
        """2. `--help` exits 0 and lists core CLI flags."""
        result = self._run_script("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in (
            "--check-only",
            "--print-prompt",
            "--install-global-pointer",
            "--home-dir",
            "--repo-dir",
            "--strict",
        ):
            self.assertIn(flag, result.stdout, f"Missing {flag} in --help output")

    def test_print_prompt_outputs_japanese_cold_start_prompt(self) -> None:
        """3. `--print-prompt` exits 0 with Japanese prompt referencing /session-resume and AGENTS.md."""
        result = self._run_script("--print-prompt")
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout.strip()
        self.assertTrue(output, "--print-prompt produced empty output")
        self.assertIn("/session-resume", output)
        self.assertIn("AGENTS.md", output)
        has_japanese = any(
            "\u3040" <= ch <= "\u30ff" or "\u4e00" <= ch <= "\u9fff"
            for ch in output
        )
        self.assertTrue(has_japanese, "Expected Japanese text in --print-prompt output")

    def test_install_global_pointer_is_idempotent(self) -> None:
        """4. `--install-global-pointer --home-dir <tmp>` creates markers and is idempotent."""
        with tempfile.TemporaryDirectory() as tmpdir:
            first = self._run_script("--install-global-pointer", "--home-dir", tmpdir)
            self.assertEqual(first.returncode, 0, first.stderr)

            agents_md = Path(tmpdir) / ".gemini" / "AGENTS.md"
            self.assertTrue(agents_md.is_file(), f"Expected {agents_md} to be created")

            content_first = agents_md.read_text(encoding="utf-8")
            self.assertEqual(content_first.count(POINTER_START), 1)
            self.assertEqual(content_first.count(POINTER_END), 1)
            self.assertIn(str(REPO_ROOT), content_first)
            self.assertIn(".agents/rules/dual-os-invariants.md", content_first)

            second = self._run_script("--install-global-pointer", "--home-dir", tmpdir)
            self.assertEqual(second.returncode, 0, second.stderr)

            content_second = agents_md.read_text(encoding="utf-8")
            self.assertEqual(content_second.count(POINTER_START), 1)
            self.assertEqual(content_second.count(POINTER_END), 1)
            self.assertEqual(content_first, content_second)

    def test_install_global_pointer_preserves_existing_user_content(self) -> None:
        """Existing user notes in ~/.gemini/AGENTS.md are preserved across updates."""
        with tempfile.TemporaryDirectory() as tmpdir:
            gemini_dir = Path(tmpdir) / ".gemini"
            gemini_dir.mkdir(parents=True, exist_ok=True)
            agents_md = gemini_dir / "AGENTS.md"
            existing_header = "# My Personal Antigravity Notes\nKeep this line intact.\n"
            agents_md.write_text(existing_header, encoding="utf-8")

            first = self._run_script("--install-global-pointer", "--home-dir", tmpdir)
            self.assertEqual(first.returncode, 0, first.stderr)
            second = self._run_script("--install-global-pointer", "--home-dir", tmpdir)
            self.assertEqual(second.returncode, 0, second.stderr)

            content = agents_md.read_text(encoding="utf-8")
            self.assertIn("Keep this line intact.", content)
            self.assertEqual(content.count(POINTER_START), 1)
            self.assertEqual(content.count(POINTER_END), 1)

    def test_check_only_exits_zero_in_hardware_free_ci(self) -> None:
        """5. `--check-only` exits 0 on the repo even without ROCm/GPU/mount in CI."""
        env = os.environ.copy()
        env["PATH"] = "/usr/bin:/bin"
        result = self._run_script("--check-only", env=env)
        self.assertEqual(
            result.returncode,
            0,
            f"--check-only failed in CI simulation:\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}",
        )
        self.assertIn("[PASS]", result.stdout)
        self.assertIn("[INFO]", result.stdout)
        self.assertIn("amdgpu-install", result.stdout)

    def test_check_only_fails_when_repo_files_missing(self) -> None:
        """`--check-only` exits non-zero when required repo files are absent."""
        with tempfile.TemporaryDirectory() as empty_repo:
            result = self._run_script("--check-only", "--repo-dir", empty_repo)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("[FAIL]", result.stdout)


if __name__ == "__main__":
    unittest.main()
