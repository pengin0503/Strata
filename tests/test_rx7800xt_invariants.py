#!/usr/bin/env python3
"""Static & repository invariant tests for RX 7800 XT (gfx1101) Win11 Phase 0 + Round 24 gate."""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools"
BLUEPRINT_PATH = ROOT / "docs" / "RX7800XT_WORLD_BEST_OPTIMIZATION_BLUEPRINT.md"

_PS_BLOCK_COMMENT_RE = re.compile(r"<#.*?#>", re.DOTALL)


def _strip_ps1_comments(text: str) -> list[tuple[int, str]]:
    cleaned = _PS_BLOCK_COMMENT_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)
    rows: list[tuple[int, str]] = []
    for idx, line in enumerate(cleaned.splitlines(), start=1):
        in_s = in_d = False
        cut = len(line)
        for pos, ch in enumerate(line):
            if ch == "'" and not in_d:
                in_s = not in_s
            elif ch == '"' and not in_s:
                in_d = not in_d
            elif ch == "#" and not in_s and not in_d:
                cut = pos
                break
        rows.append((idx, line[:cut]))
    return rows


def _strip_bat_comments(text: str) -> list[tuple[int, str]]:
    rows: list[tuple[int, str]] = []
    for idx, line in enumerate(text.splitlines(), start=1):
        if re.match(r"(?i)^(?:@?rem(?:\s|$)|::)", line.lstrip()):
            rows.append((idx, ""))
        else:
            rows.append((idx, line))
    return rows


_PS_FORBIDDEN_HW_QUEUES = [
    re.compile(r"""(?i)\$env:GPU_MAX_HW_QUEUES\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""),
    re.compile(r"""(?i)(?:["'])GPU_MAX_HW_QUEUES(?:["'])\s*=\s*(?!\$null\b|""|''|\s*$)\S+"""),
    re.compile(r"""(?i)SetEnvironmentVariable\s*\(\s*["']GPU_MAX_HW_QUEUES["']\s*,\s*(?!\$null\b|""|'')[^,)]+"""),
    re.compile(r"""(?i)\[int\]\s*\$HwQueues\s*=\s*[1-9]\d*"""),
]
_BAT_FORBIDDEN_HW_QUEUES = re.compile(r"""(?i)\bset\s+"?GPU_MAX_HW_QUEUES=(?!")\S+""")
_PS_FORBIDDEN_HC_Q8 = re.compile(r"""(?i)(?:\$env:STRATA_HC_Q8|["']STRATA_HC_Q8["'])\s*=\s*["']?1["']?(?!\d)""")
_BAT_FORBIDDEN_HC_Q8 = re.compile(r"""(?i)\bset\s+"?STRATA_HC_Q8=1"?(?:\s|$)""")
_PS_FORBIDDEN_HIP_GRAPH = re.compile(r"""(?i)(?:\$env:STRATA_HIP_GRAPH|["']STRATA_HIP_GRAPH["'])\s*=\s*["']?1["']?(?!\d)""")
_BAT_FORBIDDEN_HIP_GRAPH = re.compile(r"""(?i)\bset\s+"?STRATA_HIP_GRAPH=1"?(?:\s|$)""")
_PS_FORBIDDEN_P0_ON = re.compile(
    r"""(?i)(?:\$env:|["'])(?:STRATA_HIP_VMM|STRATA_VERIFY_ASYNC_LAUNCH|STRATA_RDNA23_NO_PLE_MMAP)["']?\s*=\s*["']?1["']?(?!\d)"""
)
_BAT_FORBIDDEN_P0_ON = re.compile(
    r"""(?i)\bset\s+"?(?:STRATA_HIP_VMM|STRATA_VERIFY_ASYNC_LAUNCH|STRATA_RDNA23_NO_PLE_MMAP)=1"?(?:\s|$)"""
)


class TestRx7800XtInvariants(unittest.TestCase):
    def test_no_script_sets_gpu_max_hw_queues(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if any(p.search(code) for p in _PS_FORBIDDEN_HW_QUEUES):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_HW_QUEUES.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden GPU_MAX_HW_QUEUES assignment: {violations}")

    def test_no_script_enables_hc_q8_or_trunk_hip_graph(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _PS_FORBIDDEN_HC_Q8.search(code) or _PS_FORBIDDEN_HIP_GRAPH.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_HC_Q8.search(code) or _BAT_FORBIDDEN_HIP_GRAPH.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden HC_Q8=1 or HIP_GRAPH=1: {violations}")

    def test_no_script_enables_round24_forbidden_p0_flags(self) -> None:
        violations: list[str] = []
        for path in sorted(TOOLS_DIR.glob("*.ps1")):
            for ln, code in _strip_ps1_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _PS_FORBIDDEN_P0_ON.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        for path in sorted(TOOLS_DIR.glob("*.bat")):
            for ln, code in _strip_bat_comments(path.read_text(encoding="utf-8", errors="replace")):
                if _BAT_FORBIDDEN_P0_ON.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{ln}: {code.strip()}")
        self.assertEqual(violations, [], f"Forbidden Round 24 P0 flag enabled: {violations}")

    def test_core_launchers_enforce_hc_q8_and_hip_graph_off(self) -> None:
        for name in ("strata_win11_os_tune.ps1", "strata_launch_rx7800xt.ps1", "launch-strata-desktop-qwen4.bat"):
            text = (TOOLS_DIR / name).read_text(encoding="utf-8")
            self.assertIn("STRATA_HC_Q8", text, f"{name} missing STRATA_HC_Q8=0")
            self.assertIn("STRATA_HIP_GRAPH", text, f"{name} missing STRATA_HIP_GRAPH=0")

    def test_core_launchers_enforce_round24_p0_invariants(self) -> None:
        for name in ("strata_launch_rx7800xt.ps1", "strata_launch_qwen4_balanced.ps1", "launch-strata-desktop-qwen4.bat", "SYNC-UPSTREAM-RX7800XT.ps1", "ci_phase0_invariants.ps1"):
            text = (TOOLS_DIR / name).read_text(encoding="utf-8")
            for token in ("STRATA_HIP_VMM", "STRATA_VERIFY_ASYNC_LAUNCH", "PAL_DISABLE_SDMA", "STRATA_NO_QWEN4_MEMORY_GUARD"):
                self.assertIn(token, text, f"{name} missing Round 24 P0 invariant {token}")

    def test_blueprint_preserves_hard_invariants(self) -> None:
        text = BLUEPRINT_PATH.read_text(encoding="utf-8")
        for token in ("14,848 MiB", "25.50 GiB", "STRATA_HC_Q8=0", "STRATA_HIP_GRAPH=0", "31 JPY/kWh"):
            self.assertIn(token, text, f"Blueprint missing invariant: {token}")


if __name__ == "__main__":
    unittest.main()
