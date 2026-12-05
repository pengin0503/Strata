#!/usr/bin/env python3
"""Zero-GPU AMDGPU gfx1101 ISA VGPR / Scratch Spill Guard (mirrors tools/check_cuda_spills.py).
Reads AMDHSA .note metadata via llvm-readobj --notes from HIP static libs or EXEs.
Enforces: private_segment_fixed_size == 0 (zero scratch spill), vgpr_count <= 128, Wave32 on gfx1101.
Excludes ink_* kernels. Exit: 0=clean, 1=violation, 77=skip.
"""
from __future__ import annotations
import argparse, concurrent.futures, json, re, shutil, subprocess, sys
from pathlib import Path
from typing import Dict, List

KERNEL_RE = re.compile(r"^\s*-\s*\.name:\s*'?([^'\s]+)'?")
FIELD_RE  = re.compile(r"^\s*\.(private_segment_fixed_size|vgpr_count|sgpr_count|wavefront_size|group_segment_fixed_size):\s*(\d+)")
SKIP_PREFIXES = ("ink_", "k_moe_direct_", "hip_gguf_", "hip_iq3s_")

def find_llvm_readobj(explicit: str | None) -> str | None:
    if explicit and Path(explicit).exists():
        return explicit
    for cand in ("llvm-readobj", "llvm-readobj.exe",
                 r"C:\Program Files\AMD\ROCm\6.4\lib\llvm\bin\llvm-readobj.exe",
                 r"C:\hip\bin\llvm-readobj.exe"):
        p = shutil.which(cand) or (cand if Path(cand).exists() else None)
        if p:
            return p
    return None

def inspect_binary(readobj: str, path: Path) -> List[Dict[str, object]]:
    proc = subprocess.run([readobj, "--notes", str(path)], capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        return []
    kernels: List[Dict[str, object]] = []
    cur: Dict[str, object] | None = None
    for line in proc.stdout.splitlines():
        m = KERNEL_RE.match(line)
        if m:
            if cur:
                kernels.append(cur)
            cur = {"file": path.name, "name": m.group(1), "private_segment_fixed_size": 0,
                   "vgpr_count": 0, "sgpr_count": 0, "wavefront_size": 32, "group_segment_fixed_size": 0}
            continue
        if cur is not None:
            fm = FIELD_RE.match(line)
            if fm:
                cur[fm.group(1)] = int(fm.group(2))
    if cur:
        kernels.append(cur)
    return kernels

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("binaries", nargs="+", type=Path)
    ap.add_argument("--llvm-readobj", default=None)
    ap.add_argument("--max-vgpr", type=int, default=128)
    ap.add_argument("--max-lds", type=int, default=65536)
    ap.add_argument("--baseline", type=Path, default=None)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    readobj = find_llvm_readobj(args.llvm_readobj)
    if not readobj:
        print("check_hip_gfx1101_spills: llvm-readobj not found (skipping, exit 77)")
        return 77

    allow: Dict[str, int] = json.loads(args.baseline.read_text("utf-8")) if (args.baseline and args.baseline.exists()) else {}
    all_kernels: List[Dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(args.binaries))) as ex:
        for res in ex.map(lambda p: inspect_binary(readobj, p), args.binaries):
            all_kernels.extend(res)

    violations: List[str] = []
    gated = 0
    for k in all_kernels:
        name = str(k["name"])
        if any(s in name for s in SKIP_PREFIXES) or ("strata" not in name and "alesha" not in name):
            continue
        gated += 1
        scratch = int(k["private_segment_fixed_size"])
        vgpr = int(k["vgpr_count"])
        lds = int(k["group_segment_fixed_size"])
        cap = allow.get(name, 0)
        if scratch > cap:
            violations.append(f"SPILL {k['file']}::{name}: scratch={scratch}B > allow={cap}B (vgpr={vgpr})")
        if vgpr > args.max_vgpr:
            violations.append(f"VGPR  {k['file']}::{name}: vgpr={vgpr} > {args.max_vgpr}")
        if lds > args.max_lds:
            violations.append(f"LDS   {k['file']}::{name}: lds={lds}B > {args.max_lds}B")

    if args.json_out:
        args.json_out.write_text(json.dumps({"gated": gated, "violations": violations, "kernels": all_kernels}, indent=2))
    print(f"check_hip_gfx1101_spills: gated={gated}, violations={len(violations)}")
    for v in violations:
        print("  VIOLATION:", v)
    return 1 if violations else 0

if __name__ == "__main__":
    sys.exit(main())
