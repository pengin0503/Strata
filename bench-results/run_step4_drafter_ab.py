import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

OUT_ROOT = Path(r"K:\Strata\bench-results\step4_drafter_ab")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

def parse_spec(txt: str):
    out = b.parse_log(txt)
    for line in txt.splitlines():
        if line.startswith("speculation"):
            out["speculation_line"] = line.strip()
            m = re.search(r"drafts accepted\s+(\d+)\s+of\s+(\d+)\s+\(([\d.]+)\),\s+([\d.]+)\s+tokens per round", line)
            if m:
                out["accepted"] = int(m.group(1))
                out["drafted"] = int(m.group(2))
                out["accept_rate"] = float(m.group(3))
                out["tok_per_round"] = float(m.group(4))
        elif line.startswith("suffix drafts"):
            out["suffix_line"] = line.strip()
    return out

def run_arm(arm_name: str, extra_cli, case_name: str, tokens_arg, max_new: int):
    log_path = OUT_ROOT / f"{arm_name}_{case_name}.log"
    env = b.clean_env({})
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
    ] + extra_cli + tokens_arg

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = parse_spec(full_log)
    parsed["rc"] = p.returncode
    parsed["wall_s"] = dt
    print(f"[{arm_name:15s}/{case_name:4s}] rc={p.returncode} dec={parsed.get('decode_tps')} acc={parsed.get('accept_rate')} tpr={parsed.get('tok_per_round')} wall={dt}s", flush=True)
    if "speculation_line" in parsed:
        print("   ", parsed["speculation_line"], flush=True)
    if "suffix_line" in parsed:
        print("   ", parsed["suffix_line"], flush=True)
    return parsed

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["code"])))], 256),
    ]
    arms = [
        ("mtp_plus_suffix", ["--mtp", str(b.MTP), "--spec", "3"]),
        ("mtp_only", ["--mtp", str(b.MTP), "--spec", "3", "--suffix-draft", "0"]),
        ("suffix_only", ["--spec", "3", "--suffix-draft", "3"]),
    ]
    results = {}
    for arm_name, extra_cli in arms:
        results[arm_name] = {}
        for case_name, targ, mnew in cases:
            results[arm_name][case_name] = run_arm(arm_name, extra_cli, case_name, targ, mnew)
    (OUT_ROOT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
