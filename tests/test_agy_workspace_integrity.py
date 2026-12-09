"""Hardware-free integrity tests for the Google Antigravity (`agy`) workspace contract.

Automatically discovered by `tools/ci_hardware_free_all.py` (stdlib only, no GPU/ROCm
required). Protects dual-OS invariants (Windows 11 WDDM vs. Ubuntu 24.04.5 LTS / ROCm
10.2 KFD), rule byte caps, skill frontmatter, Wave 1 + Wave 2 supporting tooling, and
local markdown links across core Antigravity docs so zero-history sessions can resume
RX 7800 XT (`gfx1101`) work cleanly.
"""

from __future__ import annotations

from pathlib import Path
import re
import unittest
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parent.parent

AGENTS_MD_MAX_BYTES = 12_000
RULE_MD_MAX_BYTES = 24_000
MIN_SKILL_DESCRIPTION_LEN = 20

REQUIRED_RULES = (
    ".agents/rules/dual-os-invariants.md",
    ".agents/rules/gfx1101-kernels.md",
)

REQUIRED_SKILLS = (
    "session-resume",
    "linux-build",
    "linux-bench",
    "linux-profile",
    "linux-igpu-headless",
    "dead-end-audit",
    "log-result",
    "win11-build",
    "win11-bench",
)

SUPPORTING_FILES = (
    "tools/agy_context_pack.py",
    "tools/SETUP-AGY-LINUX.sh",
    "tools/DETECT-GFX1101-HEADLESS-LINUX.sh",
    "tools/AGY-LINUX-ONECLICK-BOOTSTRAP.sh",
    "tools/ROCM-HIPGRAPH-AB-LINUX.sh",
    "tools/agy_session_logger.py",
    "tools/agy_dead_end_checker.py",
    "tools/rocm_verify_window_profiler.py",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
)

AGY_LINK_CHECK_DOCS = (
    "AGENTS.md",
    "docs/NEXT_ACTION.md",
    "docs/AGY_LINUX_COLDSTART_PLAYBOOK.md",
    "docs/RX7800XT_IGPU_HEADLESS_LINUX_GUIDE.md",
)

FRONTMATTER_RE = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)", re.DOTALL)
FENCED_CODE_RE = re.compile(r"```.*?```", re.DOTALL)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
EXTERNAL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*:")
PROHIBITION_LINE_RE = re.compile(
    r"\b(?:never|do\s+not|don't|forbid(?:den)?|must\s+not|not\s+use|avoid|prohibited|wrong)\b",
    re.IGNORECASE,
)


def _read_utf8_bytes_and_text(path: Path) -> tuple[bytes, str]:
    raw = path.read_bytes()
    text = raw.decode("utf-8")
    return raw, text


def _parse_frontmatter(text: str) -> str | None:
    match = FRONTMATTER_RE.match(text)
    if not match:
        return None
    return match.group(1)


def _strip_quotes(value: str) -> str:
    value = value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
        return value[1:-1].strip()
    return value


def _extract_yaml_scalar(frontmatter: str, key: str) -> str | None:
    """Extract a top-level YAML scalar (single-line or block/folded) with stdlib regex."""
    lines = frontmatter.splitlines()
    key_re = re.compile(rf"^{re.escape(key)}\s*:\s*(.*)$")

    for idx, line in enumerate(lines):
        match = key_re.match(line)
        if not match:
            continue

        raw_val = match.group(1).strip()
        block_indicator = raw_val in ("", ">", ">-", ">+", "|", "|-", "|+")

        collected: list[str] = []
        if not block_indicator:
            collected.append(raw_val)

        for cont in lines[idx + 1 :]:
            if cont.strip() == "":
                if block_indicator and collected:
                    collected.append("")
                continue
            if cont[0] in (" ", "\t"):
                collected.append(cont.strip())
            else:
                break

        joined = " ".join(part for part in collected if part).strip()
        return _strip_quotes(joined)

    return None


def _has_active_env_assignment(text: str, env_var: str, value: str) -> list[str]:
    """Return non-prohibitive lines that assign `env_var` to `value`."""
    assign_re = re.compile(
        rf"(?:\$env:)?{re.escape(env_var)}\s*=\s*['\"]?{re.escape(value)}\b"
    )
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        if assign_re.search(line) and not PROHIBITION_LINE_RE.search(line):
            violations.append(f"line {lineno}: {line.strip()}")
    return violations


def _find_broken_local_markdown_links(doc_path: Path, text: str) -> list[str]:
    """Return local markdown link targets in `doc_path` that fail to resolve inside REPO_ROOT."""
    scrubbed = FENCED_CODE_RE.sub("", text)
    missing_targets: list[str] = []

    for raw_target in MARKDOWN_LINK_RE.findall(scrubbed):
        target = raw_target.strip()
        if not target or target.startswith("#"):
            continue

        if target.startswith("<") and ">" in target:
            target = target[1 : target.index(">")].strip()
        else:
            target = target.split()[0]

        if not target or target.startswith("#") or EXTERNAL_SCHEME_RE.match(target):
            continue

        target = target.split("#", 1)[0].split("?", 1)[0].strip()
        if not target:
            continue

        decoded = unquote(target)
        if decoded.startswith("/"):
            resolved = (REPO_ROOT / decoded.lstrip("/")).resolve()
        else:
            resolved = (doc_path.parent / decoded).resolve()

        if not resolved.is_relative_to(REPO_ROOT) or not resolved.exists():
            missing_targets.append(target)

    return missing_targets


class TestAgyWorkspaceIntegrity(unittest.TestCase):
    """Validates the zero-history Antigravity (`agy`) workspace contract."""

    def test_agents_md_dual_os_and_size_budget(self) -> None:
        agents_md = REPO_ROOT / "AGENTS.md"
        self.assertTrue(agents_md.is_file(), f"Missing required file: {agents_md}")

        raw, text = _read_utf8_bytes_and_text(agents_md)
        self.assertLess(
            len(raw),
            AGENTS_MD_MAX_BYTES,
            f"AGENTS.md is {len(raw)} bytes; must be strictly < {AGENTS_MD_MAX_BYTES} bytes",
        )

        self.assertRegex(
            text,
            re.compile(r"windows\s*11|win11", re.IGNORECASE),
            "AGENTS.md must reference Windows 11",
        )
        self.assertIn("14848", text, "AGENTS.md must mention Win11 VRAM cap 14848")

        self.assertRegex(
            text,
            re.compile(r"ubuntu\s*24\.04", re.IGNORECASE),
            "AGENTS.md must reference Ubuntu 24.04.5 LTS",
        )
        self.assertRegex(
            text,
            re.compile(r"rocm\s*10\.2", re.IGNORECASE),
            "AGENTS.md must reference ROCm 10.2",
        )
        self.assertTrue(
            "15360" in text or "15872" in text,
            "AGENTS.md must mention Ubuntu/ROCm VRAM cap (15360 or 15872)",
        )
        self.assertIn(
            "amdrocm10.2-gfx1101",
            text,
            "AGENTS.md must mention ROCm 10.2 apt package amdrocm10.2-gfx1101",
        )

        for ref in (
            "docs/NEXT_ACTION.md",
            "docs/RX7800XT_MEASURED_LEDGER.md",
            "tools/agy_context_pack.py",
        ):
            self.assertIn(ref, text, f"AGENTS.md must reference {ref}")

    def test_rules_directory_valid_and_within_byte_cap(self) -> None:
        for rel_path in REQUIRED_RULES:
            rule_path = REPO_ROOT / rel_path
            self.assertTrue(rule_path.is_file(), f"Missing required rule: {rel_path}")

        rules_dir = REPO_ROOT / ".agents" / "rules"
        rule_files = sorted(rules_dir.glob("*.md"))
        self.assertGreaterEqual(
            len(rule_files),
            len(REQUIRED_RULES),
            "Expected at least the required rule files in .agents/rules/",
        )

        for rule_file in rule_files:
            with self.subTest(rule=rule_file.name):
                raw, text = _read_utf8_bytes_and_text(rule_file)
                self.assertLess(
                    len(raw),
                    RULE_MD_MAX_BYTES,
                    f"{rule_file.name} is {len(raw)} bytes; Antigravity hard cap is < {RULE_MD_MAX_BYTES}",
                )
                self.assertTrue(
                    text.startswith("---"),
                    f"{rule_file.name} must start with YAML frontmatter '---'",
                )
                self.assertIsNotNone(
                    _parse_frontmatter(text),
                    f"{rule_file.name} has unclosed or malformed YAML frontmatter",
                )

    def test_required_skills_exist_with_valid_frontmatter(self) -> None:
        skills_root = REPO_ROOT / ".agents" / "skills"
        for skill_name in REQUIRED_SKILLS:
            with self.subTest(skill=skill_name):
                folder = skills_root / skill_name
                skill_md = folder / "SKILL.md"
                self.assertTrue(
                    skill_md.is_file(),
                    f"Missing required skill file: {skill_md.relative_to(REPO_ROOT)}",
                )

                _, text = _read_utf8_bytes_and_text(skill_md)
                frontmatter = _parse_frontmatter(text)
                self.assertIsNotNone(
                    frontmatter,
                    f"{skill_md.relative_to(REPO_ROOT)} must begin with valid '---' YAML frontmatter",
                )
                assert frontmatter is not None

                parsed_name = _extract_yaml_scalar(frontmatter, "name")
                parsed_desc = _extract_yaml_scalar(frontmatter, "description")

                self.assertEqual(
                    parsed_name,
                    folder.name,
                    f"{skill_md.relative_to(REPO_ROOT)} frontmatter name {parsed_name!r} != folder {folder.name!r}",
                )
                self.assertIsNotNone(
                    parsed_desc,
                    f"{skill_md.relative_to(REPO_ROOT)} missing frontmatter 'description:'",
                )
                assert parsed_desc is not None
                self.assertGreaterEqual(
                    len(parsed_desc),
                    MIN_SKILL_DESCRIPTION_LEN,
                    f"{skill_md.relative_to(REPO_ROOT)} description too short ({len(parsed_desc)} < {MIN_SKILL_DESCRIPTION_LEN})",
                )

    def test_strict_dual_os_vram_cap_separation(self) -> None:
        invariants_path = REPO_ROOT / ".agents" / "rules" / "dual-os-invariants.md"
        self.assertTrue(invariants_path.is_file(), "Missing dual-os-invariants.md")
        _, invariants_text = _read_utf8_bytes_and_text(invariants_path)

        for cap in ("14848", "15360", "15872"):
            self.assertIn(
                cap,
                invariants_text,
                f"dual-os-invariants.md must document distinct OS VRAM cap {cap}",
            )

        self.assertRegex(
            invariants_text,
            re.compile(r"STRATA_HIP_GRAPH\s*=\s*0"),
            "dual-os-invariants.md must keep STRATA_HIP_GRAPH=0 for Win11 WDDM",
        )
        self.assertRegex(
            invariants_text,
            re.compile(r"\bwddm\b", re.IGNORECASE),
            "dual-os-invariants.md must specify Win11 WDDM constraint",
        )
        self.assertRegex(
            invariants_text,
            re.compile(r"\bkfd\b", re.IGNORECASE),
            "dual-os-invariants.md must specify Linux KFD behavior",
        )
        self.assertRegex(
            invariants_text,
            re.compile(r"STRATA_HIP_GRAPH\s*=\s*1|opt-in|a/b", re.IGNORECASE),
            "dual-os-invariants.md must allow Linux KFD opt-in A/B testing for HIP graphs",
        )

        win11_bench = REPO_ROOT / ".agents" / "skills" / "win11-bench" / "SKILL.md"
        self.assertTrue(win11_bench.is_file(), "Missing win11-bench/SKILL.md")
        _, win11_text = _read_utf8_bytes_and_text(win11_bench)
        win11_violations = _has_active_env_assignment(
            win11_text, "STRATA_HIP_SAFE_CAP_MIB", "15872"
        )
        self.assertEqual(
            win11_violations,
            [],
            f"win11-bench/SKILL.md must NOT set STRATA_HIP_SAFE_CAP_MIB to 15872: {win11_violations}",
        )

        linux_bench = REPO_ROOT / ".agents" / "skills" / "linux-bench" / "SKILL.md"
        self.assertTrue(linux_bench.is_file(), "Missing linux-bench/SKILL.md")
        _, linux_text = _read_utf8_bytes_and_text(linux_bench)
        linux_violations = _has_active_env_assignment(
            linux_text, "STRATA_HIP_SAFE_CAP_MIB", "14848"
        )
        self.assertEqual(
            linux_violations,
            [],
            f"linux-bench/SKILL.md must NOT force STRATA_HIP_SAFE_CAP_MIB=14848: {linux_violations}",
        )

    def test_supporting_tools_and_playbook_exist(self) -> None:
        for rel_path in SUPPORTING_FILES:
            with self.subTest(path=rel_path):
                file_path = REPO_ROOT / rel_path
                self.assertTrue(file_path.is_file(), f"Missing required file: {rel_path}")
                self.assertGreater(
                    file_path.stat().st_size,
                    0,
                    f"Required supporting file is empty: {rel_path}",
                )

    def test_all_agy_docs_local_markdown_links_resolve(self) -> None:
        for rel_path in AGY_LINK_CHECK_DOCS:
            with self.subTest(doc=rel_path):
                doc_path = REPO_ROOT / rel_path
                self.assertTrue(doc_path.is_file(), f"Missing required doc: {rel_path}")
                _, text = _read_utf8_bytes_and_text(doc_path)
                missing_targets = _find_broken_local_markdown_links(doc_path, text)
                self.assertEqual(
                    missing_targets,
                    [],
                    f"{rel_path} contains broken local markdown link(s): {missing_targets}",
                )


if __name__ == "__main__":
    unittest.main()
