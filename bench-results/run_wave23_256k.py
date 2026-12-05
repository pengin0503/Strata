import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

N192 = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\wave8\step3_256k\needle_192k_tokens.txt")
OUT_ROOT = Path(r"K:\Strata\bench-results\wave23_256k")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

def parse_output_ids(txt: str):
    m = re.search(r"^output\s*:\s*(.+)$", txt, re.M)
    if not m:
        return []
    return [int(x) for x in re.findall(r"\d+", m.group(1))]

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    log_path = OUT_ROOT / "256k_needle.log"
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
        "--max-context", "262144",
        "--prefill", "8192",
        "--vram-reserve-mib", "512",
        "--max-new", "128",
        "--greedy",
        "--mtp", str(b.MTP),
        "--spec", "3",
        "--tokens-file", str(N192),
    ]

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=360)
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = b.parse_log(full_log)
    out_ids = parse_output_ids(full_log)
    dec = tok.decode(out_ids) if out_ids else ""
    hits = {"alpha": "AMBER-7419" in dec, "beta": "Morimoto" in dec, "gamma": "418.75" in dec}
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "needle_hits": hits,
        "needle_score": f"{sum(hits.values())}/3",
    }
    (OUT_ROOT / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("WAVE23 256K:", json.dumps(res, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
