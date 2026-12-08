"""RX 7800 XT 同期・ビルドスクリプトの静的検証テスト。"""
from pathlib import Path
import re
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
SYNC_PS1_PATH = REPO_ROOT / "tools" / "SYNC-UPSTREAM-RX7800XT.ps1"
BUILD_BAT_PATH = REPO_ROOT / "tools" / "BUILD-CUSTOM-APP.bat"


class TestSyncAndBuildScripts(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.ps1_text = SYNC_PS1_PATH.read_text(encoding="utf-8")
        cls.bat_text = BUILD_BAT_PATH.read_text(encoding="utf-8")

    def test_invariants_gpu_hw_queues_unset_and_hc_q8_hip_graph_zero(self) -> None:
        self.assertIsNone(re.search(r"\$env:GPU_MAX_HW_QUEUES\s*=\s*[^\s#]+", self.ps1_text, re.IGNORECASE))
        self.assertRegex(self.ps1_text, r"Remove-Item\s+Env:GPU_MAX_HW_QUEUES")
        self.assertRegex(self.ps1_text, r'\$env:STRATA_HC_Q8\s*=\s*"0"')
        self.assertRegex(self.ps1_text, r'\$env:STRATA_HIP_GRAPH\s*=\s*"0"')

        self.assertIsNone(re.search(r'^\s*set\s+"?GPU_MAX_HW_QUEUES=[^"\r\n\s]+', self.bat_text, re.IGNORECASE | re.MULTILINE))
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+GPU_MAX_HW_QUEUES=\s*$")
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+STRATA_HC_Q8=0\s*$")
        self.assertRegex(self.bat_text, r"(?im)^\s*set\s+STRATA_HIP_GRAPH=0\s*$")

    def test_sync_five_steps_and_build_commands(self) -> None:
        for marker in ("[1/5]", "[2/5]", "[3/5]", "[4/5]", "[5/5]", "backup/pre-sync-", "sync/upstream-", "audit-spills", "ci_phase0_invariants.ps1", "-AutoEnforceEnv"):
            self.assertIn(marker, self.ps1_text)
        for marker in ("node --version", "npm --version", "cargo --version", "rustc --version", "--dry-run", "--features rx7800xt-custom"):
            self.assertIn(marker, self.bat_text)


if __name__ == "__main__":
    unittest.main()
