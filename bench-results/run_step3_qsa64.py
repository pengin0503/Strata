import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

OUT_ROOT = Path(r"K:\Strata\bench-results\step3_qsa64_decode")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
REF_ROOT = Path(r"K:\Strata\bench-results\opt_sweep_phase2\base_w9")

def run_qsa64(case_name: str, run_idx: int, tokens_arg, max_new: int):
    logits_path = OUT_ROOT / f"{case_name}_r{run_idx}.logits"
    log_path = OUT_ROOT / f"{case_name}_r{run_idx}.log"
    if logits_path.exists():
        logits_path.unlink()

    env = b.clean_env({
        "STRATA_DUMP_FIRST_LOGITS": str(logits_path),
        "STRATA_QSA_SEL_BATCH": "64",
    })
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
    kl, top1, exact = b.kld_vs_ref(REF_ROOT / f"{case_name}_r1.logits", logits_path)
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "decode_tps": parsed.get("decode_tps"),
        "kld": kl,
        "top1": top1,
        "exact": exact,
    }
    print(f"[qsa64/r{run_idx}/{case_name:4s}] rc={p.returncode} dec={res['decode_tps']} kld={kl} top1={top1} wall={dt}s", flush=True)
    return res

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["code"])))], 256),
    ]
    summary = {}
    for case_name, targ, mnew in cases:
        runs = [run_qsa64(case_name, r_idx, targ, mnew) for r_idx in (1, 2)]
        decs = [x["decode_tps"] for x in runs if x["decode_tps"] is not None]
        summary[case_name] = {
            "runs": runs,
            "mean_dec": round(statistics.mean(decs), 2) if decs else None,
        }
    (OUT_ROOT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
