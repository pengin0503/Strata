import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

ADAPTER = r"K:\Models\Qwen4-35B-A3B-Balanced\ckpt_best_alesha_v3.safetensors"
OUT_ROOT = Path(r"K:\Strata\bench-results\step2_alesha_v3")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
REF_ROOT = Path(r"K:\Strata\bench-results\opt_sweep_phase2\base_w9")

def run_alesha(passes: int, case_name: str, tokens_arg, max_new: int):
    tag = f"t{passes}_{case_name}"
    logits_path = OUT_ROOT / f"{tag}.logits"
    log_path = OUT_ROOT / f"{tag}.log"
    if logits_path.exists():
        logits_path.unlink()

    extra = {
        "STRATA_DUMP_FIRST_LOGITS": str(logits_path),
        "STRATA_ALESHA_V3_LOOP": "1",
        "STRATA_ALESHA_V3_PASSES": str(passes),
        "STRATA_ALESHA_V3_ADAPTER": ADAPTER,
        "STRATA_ALESHA_V3_ALLOW_MTP": "1",
    }
    env = b.clean_env(extra)
    cmd = [
        str(b.STRATA),
        "--pack", str(b.PACK),
        "--native", str(b.TRUNK),
        "--native-dense-gguf", str(b.TRUNK),
        "--ple-gguf", str(b.PLE),
        "--expert-profile", str(b.PROF),
        "--expert-cache", "auto",
        "--kv", "int8",
        "--max-context", "32768",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--max-new", str(max_new),
        "--greedy",
        "--mtp", str(b.MTP),
        "--spec", "3",
    ] + tokens_arg

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = b.parse_log(full_log)
    fired_lines = [ln for ln in full_log.splitlines() if "alesha-v3 loop ACTIVE" in ln]
    kl, top1, exact = b.kld_vs_ref(REF_ROOT / f"{case_name}_r1.logits", logits_path)
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "kld": kl,
        "top1": top1,
        "exact": exact,
        "fired_lines": fired_lines,
    }
    print(f"[alesha/T={passes}/{case_name:4s}] rc={p.returncode} pf={res['prefill_tps']} dec={res['decode_tps']} kld={kl} top1={top1} fired={len(fired_lines)} wall={dt}s", flush=True)
    for ln in fired_lines[:3]:
        print("   LOG:", ln, flush=True)
    return res

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["code"])))], 256),
    ]
    results = {}
    for passes in (2, 3):
        results[f"T{passes}"] = {}
        for case_name, targ, mnew in cases:
            results[f"T{passes}"][case_name] = run_alesha(passes, case_name, targ, mnew)
    (OUT_ROOT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
