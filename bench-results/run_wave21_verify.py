import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

N96 = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\wave7\longctx\needle_96k_tokens.txt")
OUT_ROOT = Path(r"K:\Strata\bench-results\wave21_default_pin")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

def run_case(name: str, max_ctx: int, max_new: int, tokens_arg):
    log_path = OUT_ROOT / f"{name}.log"
    env = b.clean_env({})
    env.pop("GPU_MAX_HW_QUEUES", None)
    cmd = [
        str(b.STRATA),
        "--pack", str(b.PACK),
        "--native", str(b.TRUNK),
        "--native-dense-gguf", str(b.TRUNK),
        "--ple-gguf", str(b.PLE),
        "--expert-profile", str(b.PROF),
        "--expert-cache", "auto",
        "--kv", "int8",
        "--max-context", str(max_ctx),
        "--prefill", "8192",
        "--vram-reserve-mib", "512",
        "--max-new", str(max_new),
        "--greedy",
        "--mtp", str(b.MTP),
        "--spec", "3",
    ] + tokens_arg

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = b.parse_log(full_log)
    arena_line = next((l for l in full_log.splitlines() if "expert arena:" in l), "")
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "arena_line": arena_line,
    }
    print(f"[wave21/{name}] rc={p.returncode} pf={res['prefill_tps']} dec={res['decode_tps']} wall={dt}s", flush=True)
    print("   ARENA:", arena_line, flush=True)
    return res

def main():
    results = {
        "p16k_32k": run_case("p16k_32k", 32768, 64, ["--tokens-file", str(b.P16)]),
        "needle_128k": run_case("needle_128k", 131072, 128, ["--tokens-file", str(N96)]),
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
