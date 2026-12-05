import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

DF2_PACK = Path(r"K:\Qwen4-35B-A3B\dflash2-qwen4-q4.pack")
OUT_ROOT = Path(r"K:\Strata\bench-results\wave24_dflash2")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
REF_ROOT = Path(r"K:\Strata\bench-results\opt_sweep_phase2\base_w9")

def run_one(spec: int, case_name: str, tokens_arg, max_new: int):
    tag = f"spec{spec}_{case_name}"
    logits_path = OUT_ROOT / f"{tag}.logits"
    log_path = OUT_ROOT / f"{tag}.log"
    if logits_path.exists():
        logits_path.unlink()

    env = b.clean_env({"STRATA_DUMP_FIRST_LOGITS": str(logits_path)})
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
        "--max-context", "32768",
        "--prefill", "8192",
        "--vram-reserve-mib", "512",
        "--max-new", str(max_new),
        "--greedy",
        "--mtp", str(b.MTP),
        "--mtp-draft-vocab", r"K:\Qwen4-35B-A3B\draft_vocab_qwen4_full.bin",
        "--draft", "dflash2",
        "--draft-model", str(DF2_PACK),
        "--spec", str(spec),
    ] + tokens_arg

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = b.parse_log(full_log)
    spec_line = next((l.strip() for l in full_log.splitlines() if l.startswith("speculation")), "")
    err_lines = [l.strip() for l in full_log.splitlines() if "dflash2" in l.lower() or "error" in l.lower()][-3:]
    kl, top1, exact = b.kld_vs_ref(REF_ROOT / f"{case_name}_r1.logits", logits_path)
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "kld": kl,
        "top1": top1,
        "spec_line": spec_line,
        "tail": err_lines,
    }
    print(f"[dflash2/spec{spec}/{case_name:4s}] rc={p.returncode} pf={res['prefill_tps']} dec={res['decode_tps']} kld={kl} top1={top1} wall={dt}s", flush=True)
    if spec_line:
        print("   ", spec_line, flush=True)
    if p.returncode != 0:
        for l in err_lines:
            print("   ERR:", l, flush=True)
    return res

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    ja_arg = ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["ja"])))]
    code_arg = ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["code"])))]

    results = {}
    for spec in (6, 8):
        results[f"spec{spec}"] = {
            "ja": run_one(spec, "ja", ja_arg, 256),
            "code": run_one(spec, "code", code_arg, 256),
        }
    (OUT_ROOT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
