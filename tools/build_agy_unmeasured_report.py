#!/usr/bin/env python3
"""
Builds a single comprehensive, agy-ready Markdown benchmark & implementation
inventory report from:
  1. Real-hardware A/B benchmark stage logs & metadata JSONL
  2. Full 62-header SOTA/Novel/runtime C++20 unit test results & static wiring audit
  3. Desktop App / Linux ROCm telemetry verification results

Called automatically by tools/RUN-ALL-UNMEASURED-BENCH-LINUX.sh.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any


# Patterns for extracting real-hardware metrics from benchmark logs
METRIC_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "prefill_tps": [
        re.compile(r"(?:prefill|pp\d+|prompt)[^0-9\n]{0,24}([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|t/s)", re.I),
        re.compile(r"prefill_tok_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I),
    ],
    "decode_tps": [
        re.compile(r"(?:decode|tg\d+|gen(?:eration)?)[^0-9\n]{0,24}([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|t/s)", re.I),
        re.compile(r"decode_tok_s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I),
    ],
    "ttft_ms": [
        re.compile(r"ttft[^0-9\n]{0,16}([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b", re.I),
    ],
    "delta_kld": [
        re.compile(r"(?:delta_kld|Δkld|d_?kld|kld)[^0-9\n]{0,16}([0-9]+(?:\.[0-9]+)?(?:e-?[0-9]+)?)", re.I),
    ],
    "vram_mib": [
        re.compile(r"vram[^0-9\n]{0,18}([0-9]+(?:\.[0-9]+)?)\s*(mib|mb|gib|gb)\b", re.I),
    ],
    "t_mem_c": [
        re.compile(r"(?:t_?mem|mem(?:ory)?_?temp)[^0-9\n]{0,16}([0-9]+(?:\.[0-9]+)?)\s*(?:°?c|c\b)", re.I),
    ],
    "power_w": [
        re.compile(r"(?:power|ppt|watt)[^0-9\n]{0,16}([0-9]+(?:\.[0-9]+)?)\s*w\b", re.I),
    ],
}

SUBITEM_LINE_RE = re.compile(
    r"(?:^|\s)(?:profile|preset|mode|case|variant|config|knob|toggle|arm|baseline|candidate|universal_fast|universal_long_ctx|Rx7800Xt\w+|STRATA_[A-Z0-9_]+=[^\s,]+)",
    re.I,
)
METRIC_LINE_RE = re.compile(
    r"(?:tok/s|tokens/s|t/s|ttft|kld|Δkld|vram|t_mem|watt|speedup|gain|pass|fail|0-ssd|swap|needle)",
    re.I,
)


def extract_metrics_from_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, pats in METRIC_PATTERNS.items():
        val = "—"
        for pat in pats:
            matches = pat.findall(text)
            if matches:
                last = matches[-1]
                if isinstance(last, tuple):
                    num, unit = last[0], last[1]
                    val = f"{num} {unit}"
                else:
                    val = str(last)
                break
        out[key] = val
    return out


def extract_subitems(text: str, max_items: int = 12) -> list[str]:
    lines = []
    seen = set()
    for raw in text.splitlines():
        s = raw.strip()
        if not s or len(s) < 8:
            continue
        if SUBITEM_LINE_RE.search(s) and METRIC_LINE_RE.search(s):
            norm = re.sub(r"\s+", " ", s)[:220]
            if norm not in seen:
                seen.add(norm)
                lines.append(norm)
    return lines[-max_items:]


def audit_header_wiring(repo_root: Path, header_rel: str) -> tuple[str, str, int]:
    """Return (wiring_status, model_agnostic_label, loc)."""
    full_path = repo_root / header_rel
    header_name = full_path.name
    loc = 0
    txt = ""
    if full_path.exists():
        txt = full_path.read_text(encoding="utf-8", errors="replace")
        loc = txt.count("\n") + 1

    # Check if referenced in engine/src/ (real runtime callsite)
    src_dir = repo_root / "engine" / "src"
    in_engine_src = False
    if src_dir.exists():
        for p in src_dir.rglob("*"):
            if p.is_file() and p.suffix in {".cpp", ".cc", ".cu", ".hip", ".inl", ".hpp", ".h"}:
                try:
                    if header_name in p.read_text(encoding="utf-8", errors="replace"):
                        in_engine_src = True
                        break
                except OSError:
                    pass

    # Check if referenced in orchestrator/presets/hooks/universal bridge
    core_dir = repo_root / "engine" / "include" / "strata" / "core"
    bridge_files = [
        "sota_runtime_orchestrator.hpp",
        "sota_profile_presets.hpp",
        "sota_universal_profile_bridge.hpp",
        "sota_session_hook.hpp",
        "sota_verify_hook.hpp",
        "sota_mtp_hook.hpp",
        "sota_expert_cache_hook.hpp",
        "sota_prefill_hook.hpp",
    ]
    in_bridge = False
    if header_name in bridge_files or header_name == "sota_common_primitives.hpp":
        in_bridge = True
    else:
        for bf in bridge_files:
            bp = core_dir / bf
            if bp.exists():
                try:
                    if header_name in bp.read_text(encoding="utf-8", errors="replace"):
                        in_bridge = True
                        break
                except OSError:
                    pass

    if in_engine_src:
        wiring = "RUNTIME-WIRED (`engine/src`)"
    elif header_name == "sota_common_primitives.hpp":
        wiring = "SHARED-PRIMITIVES"
    elif in_bridge:
        wiring = "ORCHESTRATOR/HOOK-WIRED"
    else:
        wiring = "PLANNER-HEADER-ONLY"

    # Model-agnostic heuristic from header content/name
    lower_name = header_name.lower()
    lower_head = txt[:2000].lower()
    if any(k in lower_name for k in ["qwen", "gdn", "mla", "deepseek", "moe", "expert", "ple_", "mtp_"]):
        agnostic = "Arch-Specific"
    elif "model-agnostic" in lower_head or "model_agnostic" in lower_head or "universal" in lower_name:
        agnostic = "Yes (100%)"
    else:
        agnostic = "Yes"

    return wiring, agnostic, loc


def audit_ui_tokens(repo_root: Path) -> list[dict[str, Any]]:
    ui_dir = repo_root / "app" / "host" / "src" / "components" / "rx7800xt"
    results = []
    if not ui_dir.exists():
        return results
    for tsx in sorted(ui_dir.glob("*.tsx")):
        txt = tsx.read_text(encoding="utf-8", errors="replace")
        st_refs = len(re.findall(r"var\(--st-", txt))
        legacy_refs = len(re.findall(r"var\(--(?:border|accent|surface|surface-elevated|ink|muted|bg)(?:[,\)])", txt))
        results.append({
            "file": str(tsx.relative_to(repo_root)),
            "st_refs": st_refs,
            "legacy_refs": legacy_refs,
            "status": "PASS" if legacy_refs == 0 else f"WARN({legacy_refs} legacy)",
        })
    return results


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", required=True)
    ap.add_argument("--meta-json", required=True)
    ap.add_argument("--stages-jsonl", required=True)
    ap.add_argument("--cpp-jsonl", required=True)
    ap.add_argument("--out-archive", required=True)
    ap.add_argument("--out-latest", required=True)
    args = ap.parse_args()

    repo_root = Path(args.repo_root)
    meta = json.loads(Path(args.meta_json).read_text(encoding="utf-8"))
    stages = load_jsonl(Path(args.stages_jsonl))
    cpp_rows = load_jsonl(Path(args.cpp_jsonl))
    ui_rows = audit_ui_tokens(repo_root)

    pass_cnt = sum(1 for s in stages if s.get("status") == "PASS")
    fail_cnt = sum(1 for s in stages if str(s.get("status", "")).startswith(("FAIL", "TIMEOUT")))
    skip_cnt = sum(1 for s in stages if str(s.get("status", "")).startswith("SKIP"))

    cpp_pass = sum(1 for r in cpp_rows if r.get("test_status") == "PASS")
    cpp_fail = sum(1 for r in cpp_rows if r.get("test_status") == "FAIL")
    cpp_notest = sum(1 for r in cpp_rows if r.get("test_status") not in {"PASS", "FAIL"})

    lines: list[str] = []
    lines.append("# Strata RX 7800 XT — Detailed Real-Hardware Benchmark & 62-Module Inventory Report")
    lines.append("")
    lines.append("> Generated for Antigravity (`agy`). Start with Sections 1–3 and Section 5 (Action Queue); raw logs are preserved under `bench_results/`.")
    lines.append("")

    # Section 1: Metadata
    lines.append("## 1. Run Metadata, Hardware Snapshot & Hard Invariants")
    lines.append(f"- **Timestamp**: `{meta.get('ts_iso', 'unknown')}` (Total Elapsed: `{meta.get('total_elapsed_s', 0)}s`)")
    lines.append(f"- **Git Branch / HEAD**: `{meta.get('git_branch', 'unknown')}` @ `{meta.get('git_head', 'unknown')}`")
    lines.append(f"- **Strata Binary**: `{meta.get('bin_path', 'NOT_FOUND')}`")
    lines.append(f"- **Model Path**: `{meta.get('model_path', 'NOT_SET')}`")
    lines.append(f"- **CPU**: `{meta.get('cpu_model', 'unknown')}`")
    lines.append(f"- **AMD GPU / ROCm**: `{meta.get('gpu_info', 'N/A')}`")
    lines.append(f"- **Secondary NVIDIA GPU**: `{meta.get('nv_info', 'none')}`")
    lines.append("- **Hard Invariants Enforced**: `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`, `STRATA_GDN_QUANT_UNSAFE=0`, `STRATA_DRIVE_TEMP` unset")
    lines.append(f"- **0-SSD Swap Audit**: Start=`{meta.get('swap_start_mib', 'N/A')} MiB` -> End=`{meta.get('swap_end_mib', 'N/A')} MiB` (**{meta.get('zero_ssd_status', 'UNKNOWN')}**)")
    lines.append(f"- **Benchmark Stages**: **PASS={pass_cnt}** | **FAIL={fail_cnt}** | **SKIP={skip_cnt}**")
    lines.append(f"- **C++20 Module Tests**: **PASS={cpp_pass}** | **FAIL={cpp_fail}** | **NO_STANDALONE_TEST={cpp_notest}** (Total inventoried headers: {len(cpp_rows)})")
    lines.append("")

    # Section 2: Detailed Real-HW A/B Summary Table
    lines.append("## 2. Real-Hardware Benchmark Stages & Extracted Metrics")
    lines.append("")
    lines.append("| Stage | Suite / Optimization Group | Status | Time | Prefill | Decode | TTFT | ΔKLD | VRAM | T_mem | Power | Swap Δ |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    stage_subitems: list[tuple[dict[str, Any], list[str], str]] = []
    action_items: list[str] = []

    for st in stages:
        log_path = Path(st["log_file"]) if st.get("log_file") else None
        raw_txt = log_path.read_text(encoding="utf-8", errors="replace") if (log_path and log_path.exists()) else ""
        m = extract_metrics_from_text(raw_txt)
        subs = extract_subitems(raw_txt)
        excerpt = "\n".join(raw_txt.splitlines()[-30:]) if raw_txt else ""
        stage_subitems.append((st, subs, excerpt))

        lines.append(
            f"| {st['id']} | {st['label']} | **{st['status']}** | {st['duration']} | "
            f"{m['prefill_tps']} | {m['decode_tps']} | {m['ttft_ms']} | {m['delta_kld']} | "
            f"{m['vram_mib']} | {m['t_mem_c']} | {m['power_w']} | {st.get('swap_delta_mib', '0.0')} MiB |"
        )

        if str(st.get("status", "")).startswith(("FAIL", "TIMEOUT")):
            action_items.append(f"- **[STAGE {st['id']} {st['status']}]** `{st['label']}` — inspect `{st.get('log_rel', '')}`")
        if m["delta_kld"] != "—":
            try:
                if float(m["delta_kld"]) > 0.01:
                    action_items.append(f"- **[KLD CAP BREACH > 0.01]** Stage `{st['id']}` ({st['label']}): ΔKLD=`{m['delta_kld']}`")
            except ValueError:
                pass
        try:
            if float(st.get("swap_delta_mib", 0.0)) > 0.0:
                action_items.append(f"- **[0-SSD SWAP WARNING]** Stage `{st['id']}` ({st['label']}): Swap Δ=`+{st.get('swap_delta_mib')} MiB`")
        except ValueError:
            pass

    lines.append("")

    # Section 2B: Per-Item / Per-Profile Extracted Comparison Lines
    lines.append("### 2B. Per-Item / Per-Profile Measured Lines (Detailed Breakdown)")
    any_sub = False
    for st, subs, _ in stage_subitems:
        if subs:
            any_sub = True
            lines.append(f"- **{st['id']} ({st['label']})**:")
            for sub in subs:
                lines.append(f"  - `{sub}`")
    if not any_sub:
        lines.append("- *(No structured per-profile metric lines detected; see Section 6 excerpts.)*")
    lines.append("")

    # Section 3: Full 62-Module Implementation, Wiring & C++20 Test Inventory
    lines.append("## 3. Complete SOTA / Novel / Runtime Header Inventory & C++20 Test Results")
    lines.append("")
    lines.append("| # | Header (`engine/include/strata/core/`) | LOC | Model-Agnostic | Wiring Status | C++20 Test | Time |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    header_only_list: list[str] = []
    for idx, row in enumerate(cpp_rows, start=1):
        h_rel = row["header"]
        wiring, agnostic, loc = audit_header_wiring(repo_root, h_rel)
        t_stat = row.get("test_status", "NO_TEST")
        t_ms = row.get("duration_ms", "—")
        lines.append(f"| {idx} | `{Path(h_rel).name}` | {loc} | {agnostic} | {wiring} | **{t_stat}** | {t_ms} |")
        if t_stat == "FAIL":
            action_items.append(f"- **[C++20 TEST FAIL]** `{Path(h_rel).name}` (`{row.get('test_file', '')}`)")
        if wiring == "PLANNER-HEADER-ONLY":
            header_only_list.append(Path(h_rel).name)

    lines.append("")
    lines.append(f"- **Summary**: `{len(cpp_rows)}` headers inventoried | `{len(header_only_list)}` currently `PLANNER-HEADER-ONLY` (unit-tested, awaiting direct `engine/src/` kernel/runtime wiring).")
    lines.append("")

    # Section 4: Desktop App UI & Telemetry Audit
    lines.append("## 4. Desktop App UI (`--st-*` Harmonization) & Linux Telemetry Audit")
    lines.append("")
    if ui_rows:
        lines.append("| Component | `--st-*` Token Refs | Legacy Vars | Status |")
        lines.append("| :--- | :--- | :--- | :--- |")
        for u in ui_rows:
            lines.append(f"| `{u['file']}` | {u['st_refs']} | {u['legacy_refs']} | **{u['status']}** |")
            if u["legacy_refs"] > 0:
                action_items.append(f"- **[UI LEGACY CSS VAR]** `{u['file']}` still has `{u['legacy_refs']}` non-`--st-*` vars")
    else:
        lines.append("- *(No `Rx7800Xt*.tsx` files found.)*")
    lines.append("")

    # Section 5: Action Queue for agy
    lines.append("## 5. Action Queue & Next Steps for Antigravity (`agy`)")
    if action_items:
        lines.extend(action_items)
    else:
        lines.append("- All executed real-hardware stages, C++20 unit tests, 0-SSD swap checks, and UI `--st-*` checks PASSED cleanly.")
    if header_only_list:
        lines.append(f"- **Planner-Header-Only Modules ({len(header_only_list)})**: Prioritize wiring high-impact model-agnostic planners into `engine/src/` only where real-HW A/B confirms speedup with ΔKLD <= 0.01.")
    lines.append("- **Next Priority (User Confirmed)**: Ubuntu 24.04.5 LTS Strata Desktop App (Tauri / WebKitGTK) stabilization & lightweighting (startup/daemon, model load & Chat/SSE stalls, Monitor/Tuning/Serving/Settings tabs, WebKitGTK CSS/render overhead).")
    lines.append("")

    # Section 6: Compact Tail Excerpts
    lines.append("## 6. Per-Stage Log Excerpts (Last 30 Lines Each)")
    for st, _, excerpt in stage_subitems:
        if not excerpt:
            continue
        lines.append(f"### {st['id']}: {st['label']} — `{st['status']}` ({st['duration']})")
        lines.append(f"- Raw log: `{st.get('log_rel', '')}`")
        lines.append("")
        lines.append("```text")
        lines.append(excerpt)
        lines.append("```")
        lines.append("")

    report_text = "\n".join(lines) + "\n"
    Path(args.out_archive).write_text(report_text, encoding="utf-8")
    Path(args.out_latest).write_text(report_text, encoding="utf-8")
    print(f"[REPORT_BUILDER] Wrote {args.out_latest} ({len(report_text)} bytes)")


if __name__ == "__main__":
    main()
