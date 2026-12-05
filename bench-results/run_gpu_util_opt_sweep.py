import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, r"K:\Strata\bench-results")
import run_step1_baseline as b

OUT_ROOT = Path(r"K:\Strata\bench-results\gpu_util_decode_sweep")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
REF_ROOT = Path(r"K:\Strata\bench-results\opt_sweep_phase2\base_w9")

def parse_extra(txt: str):
    out = b.parse_log(txt)
    for line in txt.splitlines():
        if line.startswith("verify window"):
            out["verify_line"] = line.strip()
            m = re.search(r"CPU experts\s+([\d.]+)\s+distinct\s*/\s*([\d.]+)\s+routed", line)
            if m:
                out["cpu_distinct"] = float(m.group(1))
                out["cpu_routed"] = float(m.group(2))
    return out

def run_arm(arm_name: str, extra_env: dict, case_name: str, tokens_arg, max_new: int):
    logits_path = OUT_ROOT / f"{arm_name}_{case_name}.logits"
    log_path = OUT_ROOT / f"{arm_name}_{case_name}.log"
    if logits_path.exists():
        logits_path.unlink()

    env_vars = dict(extra_env)
    env_vars["STRATA_DUMP_FIRST_LOGITS"] = str(logits_path)
    env = b.clean_env(env_vars)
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
    parsed = parse_extra(full_log)
    kl, top1, exact = b.kld_vs_ref(REF_ROOT / f"{case_name}_r1.logits", logits_path)
    parsed.update({"rc": p.returncode, "wall_s": dt, "kld": kl, "top1": top1, "exact": exact})
    print(f"[{arm_name:18s}/{case_name:4s}] dec={parsed.get('decode_tps')} cpu={parsed.get('cpu_distinct')}/{parsed.get('cpu_routed')} kld={kl} top1={top1} wall={dt}s", flush=True)
    return parsed

def main():
    tok = b.st.Tokenizer.from_gguf(b.TRUNK)
    cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(b.PROMPTS["code"])))], 256),
    ]
    arms = [
        ("tail_skip_1", {"STRATA_TAIL_SKIP_RANK": "1"}),
        ("tail_skip_2", {"STRATA_TAIL_SKIP_RANK": "2"}),
        ("route_resident", {"STRATA_ROUTE_RESIDENT": "1"}),
        ("tail1_plus_res", {"STRATA_TAIL_SKIP_RANK": "1", "STRATA_ROUTE_RESIDENT": "1"}),
    ]
    results = {}
    for arm_name, extra_env in arms:
        results[arm_name] = {}
        for case_name, targ, mnew in cases:
            results[arm_name][case_name] = run_arm(arm_name, extra_env, case_name, targ, mnew)
    (OUT_ROOT / "summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSUMMARY:", json.dumps(results, indent=2, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
