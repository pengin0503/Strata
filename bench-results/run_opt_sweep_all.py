"""Qwen4 one-shot sweep of all unmeasured Neon/Wave10-15 arms.

Baseline = the new default at 9d0838d1f (verify/wave10-to-wave15-rx7800xt):
no STRATA_* env beyond the 3 strict ones. Expected baseline reproduction:
JA 115.25 / code 140.32 / p16k prefill 2285.85 (within +-3%). If Stage 1
base_default is off by more than that, STOP and check the environment
before trusting any arm result.

Stage 1: screening, ja/code x 128 new x 1 run for every arm.
Stage 2: survivors (avg decode >= +0.5% vs base, max KLD <= 0.006)
         get ja/code x 256 new x 2 runs + p16k x 64 new x 2 runs.
Stage 3: greedy combo - add winning arms one at a time in gain order,
         keep an addition only if avg decode improves and KLD stays
         <= 0.006 (measured with the Stage 2 case set, 1 run each).

Every arm runs as an isolated subprocess with a timeout; a crash or a
timeout is recorded and the sweep continues. Results are written to
sweep_all_summary.json after every arm, and rerunning this script
resumes where it stopped (finished arms are skipped).
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, r"K:\Strata\terminal\tools")
import strata_tokenizer as st

STRATA = Path(r"K:\Strata\build-gfx1101-verify\strata.exe")
PACK = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\pack-trunk40")
TRUNK = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\qwen4-35b-a3b-iq3s-trunk40.gguf")
PLE = Path(r"K:\Qwen4-35B-A3B\UD-IQ3_S\Qwen4-35B-A3B-UD-IQ3_S-00002-of-00002.gguf")
PROF = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin")
MTP = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4")
P16 = Path(r"K:\Qwen4-35B-A3B\strata-iq3s\wave7\prompt_16k.txt")

ROCM_CORE = r"K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin"
ROCM_DEVEL = r"K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin"
ROCM_LIBS = r"K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_libraries\bin"

OUT_ROOT = Path(r"K:\Strata\bench-results\sweep_all")
OUT_ROOT.mkdir(parents=True, exist_ok=True)
SUMMARY = OUT_ROOT / "sweep_all_summary.json"

TIMEOUT_S = 420
KLD_ADOPT = 0.006
KLD_JUDGE = 0.010
SCREEN_MIN_GAIN = 0.005   # +0.5% avg decode to reach Stage 2
ADOPT_MIN_GAIN = 0.01     # +1% avg decode (Stage 2) to count as a win

# Only the strict environment from the Wave 10-15 report. The 4 adopted
# switches and all w9 winners are defaults in the 9d0838d1f build; do NOT
# re-add the old W9_BASE_ENV here, it would mask the true default state.
STRICT_ENV = {
    "HIP_VISIBLE_DEVICES": "0",
    "GPU_MAX_HW_QUEUES": "1",
    "STRATA_PARTIAL_PIN_GIB": "13.42",
}

PROMPTS = {
    "ja": "<|im_start|>user\n大規模言語モデルの仕組みを800字程度で説明してください。<|im_end|>\n<|im_start|>assistant\n",
    "code": "<|im_start|>user\nWrite a Python function to merge two sorted linked lists.<|im_end|>\n<|im_start|>assistant\n",
}

# Arms: env = extra env vars, args = extra CLI args, kv = --kv override,
# gate = "auto" (KLD gates apply) or "manual" (always pen judgment).
ARMS = [
    {"name": "base_default", "env": {}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "qsa64", "env": {"STRATA_QSA_SEL_BATCH": "64"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "dp4a_single", "env": {"STRATA_DP4A_LDS_PAD": "1"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "resident", "env": {"STRATA_SSD_KEEPALIVE": "0"}, "args": ["--resident-experts"], "kv": "int8", "gate": "auto"},
    {"name": "resident_rowcache", "env": {"STRATA_SSD_KEEPALIVE": "0"}, "args": ["--resident-experts", "--ple-row-cache", "4194304"], "kv": "int8", "gate": "auto"},
    {"name": "fuse_graph", "env": {"STRATA_FUSE_WAIT": "1", "STRATA_FUSE_HITS": "1", "STRATA_HEAD_MIX_MULTI": "1"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "pf_hc_region", "env": {"STRATA_PF_HC_REGION": "1", "STRATA_EMB_REUSE_ACCOUNT": "1"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "wmma_v2_only", "env": {"STRATA_WMMA_UNSLOTH": "0", "STRATA_WMMA_GEMM_V2": "1"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "ssd_keepalive_off", "env": {"STRATA_SSD_KEEPALIVE": "0"}, "args": [], "kv": "int8", "gate": "auto"},
    {"name": "kv_k8v4", "env": {}, "args": [], "kv": "k8v4", "gate": "manual"},
]


def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["PATH"] = f"{ROCM_CORE};{ROCM_DEVEL};{ROCM_LIBS};" + env.get("PATH", "")
    env.update(STRICT_ENV)
    if extra:
        env.update(extra)
    return env


def kld_vs_ref(ref_path, arm_path):
    if not ref_path.exists() or not arm_path.exists():
        return None, None, None
    if ref_path.stat().st_size == 0 or arm_path.stat().st_size == 0:
        return None, None, None
    a_raw = ref_path.read_bytes()
    b_raw = arm_path.read_bytes()
    exact = (a_raw == b_raw)
    a = np.frombuffer(a_raw, dtype="<f4").astype(np.float64)
    b = np.frombuffer(b_raw, dtype="<f4").astype(np.float64)
    if a.shape != b.shape:
        return None, None, exact
    la = a - a.max(); la -= np.log(np.exp(la).sum())
    lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
    kl = float((np.exp(la) * (la - lb)).sum())
    return round(max(0.0, kl), 6), bool(int(a.argmax()) == int(b.argmax())), exact


def parse_log(txt):
    out = {}
    for line in txt.splitlines():
        m = re.search(r"^prefill\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+) tok/s", line)
        if m:
            out["prefill_tps"] = float(m.group(1))
        m = re.search(r"^decode\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+) tok/s", line)
        if m:
            out["decode_tps"] = float(m.group(1))
    return out


def run_one(stage, arm, run_idx, case_name, tokens_arg, max_new, tok):
    arm_dir = OUT_ROOT / stage / arm["name"]
    arm_dir.mkdir(parents=True, exist_ok=True)
    logits_path = arm_dir / f"{case_name}_r{run_idx}.logits"
    log_path = arm_dir / f"{case_name}_r{run_idx}.log"
    if logits_path.exists():
        logits_path.unlink()

    env_vars = dict(arm["env"])
    env_vars["STRATA_DUMP_FIRST_LOGITS"] = str(logits_path)
    env = clean_env(env_vars)

    cmd = [
        str(STRATA),
        "--pack", str(PACK),
        "--native", str(TRUNK),
        "--native-dense-gguf", str(TRUNK),
        "--ple-gguf", str(PLE),
        "--expert-profile", str(PROF),
        "--expert-cache", "auto",
        "--kv", arm["kv"],
        "--max-context", "32768",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--max-new", str(max_new),
        "--greedy",
        "--mtp", str(MTP),
        "--spec", "3",
    ] + list(arm["args"]) + tokens_arg

    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=TIMEOUT_S)
        rc, out = p.returncode, (p.stdout or "") + "\n" + (p.stderr or "")
    except subprocess.TimeoutExpired as e:
        rc = -99
        out = ((e.stdout or "") if isinstance(e.stdout, str) else "") + "\nTIMEOUT after %ds" % TIMEOUT_S
    dt = round(time.perf_counter() - t0, 2)
    log_path.write_text(out, encoding="utf-8")
    parsed = parse_log(out)
    res = {
        "rc": rc,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "logits_path": str(logits_path),
    }
    print(f"[{stage}/{arm['name']:18s}/r{run_idx}/{case_name:4s}] pf={res['prefill_tps']} dec={res['decode_tps']} wall={dt}s rc={rc}", flush=True)
    return res


def measure_arm(stage, arm, cases, runs, summary, tok):
    """cases: list of (case_name, tokens_arg, max_new). Returns arm result dict."""
    result = {"env": arm["env"], "args": arm["args"], "kv": arm["kv"], "gate": arm["gate"], "cases": {}}
    for case_name, targ, mnew in cases:
        run_list = []
        for r_idx in range(1, runs + 1):
            r = run_one(stage, arm, r_idx, case_name, targ, mnew, tok)
            ref = OUT_ROOT / stage / "base_default" / f"{case_name}_r1.logits"
            if stage == "stage2":
                ref = OUT_ROOT / "stage2" / "base_default" / f"{case_name}_r1.logits"
            if arm["name"] == "base_default" and r_idx == 1:
                r["kld"], r["top1"], r["exact"] = 0.0, True, True
            else:
                kl, top1, exact = kld_vs_ref(ref, Path(r["logits_path"]))
                r["kld"], r["top1"], r["exact"] = kl, top1, exact
            run_list.append(r)
        decs = [x["decode_tps"] for x in run_list if x["decode_tps"] is not None]
        pfs = [x["prefill_tps"] for x in run_list if x["prefill_tps"] is not None]
        result["cases"][case_name] = {
            "runs": run_list,
            "mean_dec": round(statistics.mean(decs), 2) if decs else None,
            "mean_pf": round(statistics.mean(pfs), 2) if pfs else None,
            "max_kld": max((x["kld"] or 0.0) for x in run_list),
            "all_top1": all(x["top1"] for x in run_list),
            "ok": all(x["rc"] == 0 and x["decode_tps"] is not None for x in run_list),
        }
    decs = [c["mean_dec"] for c in result["cases"].values() if c["mean_dec"] is not None]
    result["avg_dec"] = round(statistics.mean(decs), 2) if decs else None
    result["max_kld"] = max((c["max_kld"] for c in result["cases"].values()), default=None)
    return result


def load_summary():
    if SUMMARY.exists():
        return json.loads(SUMMARY.read_text(encoding="utf-8"))
    return {"stage1": {}, "stage2": {}, "stage3": {}}


def save_summary(summary):
    SUMMARY.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def avg_gain(summary, stage, name):
    base = summary[stage].get("base_default", {}).get("avg_dec")
    val = summary[stage].get(name, {}).get("avg_dec")
    if base and val:
        return val / base - 1.0
    return None


def main():
    tok = st.Tokenizer.from_gguf(TRUNK)
    summary = load_summary()

    screen_cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["ja"])))], 128),
        ("code", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["code"])))], 128),
    ]
    full_cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["code"])))], 256),
        ("p16k", ["--tokens-file", str(P16)], 64),
    ]

    # ---- Stage 1: screening ----
    for arm in ARMS:
        if arm["name"] in summary["stage1"]:
            print(f"[stage1] skip (done): {arm['name']}", flush=True)
            continue
        summary["stage1"][arm["name"]] = measure_arm("stage1", arm, screen_cases, 1, summary, tok)
        save_summary(summary)
    base1 = summary["stage1"]["base_default"]
    print(f"\nStage 1 base avg decode: {base1['avg_dec']} (expected ~115/140 class at 256 new; 128-new screening values differ)", flush=True)
    for arm in ARMS:
        g = avg_gain(summary, "stage1", arm["name"])
        if g is not None:
            print(f"  {arm['name']:18s} gain {g:+.2%}  maxKLD {summary['stage1'][arm['name']]['max_kld']}", flush=True)

    # ---- Stage 2: full measurement for survivors ----
    survivors = []
    for arm in ARMS:
        if arm["name"] == "base_default":
            continue
        r = summary["stage1"][arm["name"]]
        g = avg_gain(summary, "stage1", arm["name"])
        if g is not None and g >= SCREEN_MIN_GAIN and (r["max_kld"] or 0.0) <= KLD_ADOPT and r["cases"]["ja"]["ok"]:
            survivors.append(arm)
    print(f"\nStage 2 survivors: {[a['name'] for a in survivors]}", flush=True)
    if "base_default" not in summary["stage2"]:
        base_arm = ARMS[0]
        summary["stage2"]["base_default"] = measure_arm("stage2", base_arm, full_cases, 2, summary, tok)
        save_summary(summary)
    for arm in survivors:
        if arm["name"] in summary["stage2"]:
            continue
        summary["stage2"][arm["name"]] = measure_arm("stage2", arm, full_cases, 2, summary, tok)
        save_summary(summary)

    # ---- Stage 3: greedy combo of Stage 2 winners ----
    winners = []
    for arm in survivors:
        g = avg_gain(summary, "stage2", arm["name"])
        r = summary["stage2"][arm["name"]]
        if g is not None and g >= ADOPT_MIN_GAIN and (r["max_kld"] or 0.0) <= KLD_ADOPT and arm["gate"] == "auto":
            winners.append((g, arm))
    winners.sort(key=lambda x: -x[0])
    print(f"\nStage 2 winners: {[(a['name'], round(g, 4)) for g, a in winners]}", flush=True)

    combo_env, combo_args, combo_names = {}, [], []
    current = summary["stage2"]["base_default"]["avg_dec"]
    for g, arm in winners:
        trial_env = dict(combo_env); trial_env.update(arm["env"])
        trial_args = combo_args + [a for a in arm["args"] if a not in combo_args]
        trial = {"name": "combo_" + "+".join(combo_names + [arm["name"]]),
                 "env": trial_env, "args": trial_args, "kv": "int8", "gate": "auto"}
        if trial["name"] in summary["stage3"]:
            res = summary["stage3"][trial["name"]]
        else:
            res = measure_arm("stage3", trial, full_cases, 1, summary, tok)
            summary["stage3"][trial["name"]] = res
            save_summary(summary)
        if res["avg_dec"] and res["avg_dec"] > current and (res["max_kld"] or 0.0) <= KLD_ADOPT:
            combo_env, combo_args = trial_env, trial_args
            combo_names.append(arm["name"])
            current = res["avg_dec"]
            print(f"  combo KEEP {arm['name']}: avg decode now {current}", flush=True)
        else:
            print(f"  combo DROP {arm['name']}: avg {res['avg_dec']} maxKLD {res['max_kld']}", flush=True)

    # ---- Verdict table ----
    lines = ["", "=" * 70, "SWEEP_ALL VERDICTS (base = stage2 base_default)", "=" * 70]
    base2 = summary["stage2"]["base_default"]["avg_dec"]
    lines.append(f"base_default avg decode (stage2): {base2}")
    for arm in ARMS[1:]:
        name = arm["name"]
        r2 = summary["stage2"].get(name)
        if r2:
            g = (r2["avg_dec"] / base2 - 1.0) if (r2["avg_dec"] and base2) else None
            if arm["gate"] == "manual":
                verdict = "PEN JUDGMENT (manual gate)"
            elif g is not None and g >= ADOPT_MIN_GAIN and (r2["max_kld"] or 0.0) <= KLD_ADOPT:
                verdict = "ADOPT candidate"
            elif (r2["max_kld"] or 0.0) > KLD_JUDGE:
                verdict = "REJECT (KLD)"
            elif (r2["max_kld"] or 0.0) > KLD_ADOPT:
                verdict = "PEN JUDGMENT (KLD band)"
            else:
                verdict = "REJECT (gain)"
            lines.append(f"{name:18s} stage2 gain {g:+.2%}  maxKLD {r2['max_kld']}  -> {verdict}" if g is not None else f"{name:18s} stage2 incomplete")
        else:
            g = avg_gain(summary, "stage1", name)
            r1 = summary["stage1"][name]
            lines.append(f"{name:18s} stage1 gain {g:+.2%}  maxKLD {r1['max_kld']}  -> screened out" if g is not None else f"{name:18s} stage1 failed/timeout (see logs)")
    lines.append(f"final combo: {' + '.join(combo_names) if combo_names else '(none)'}  avg decode {current}")
    report = "\n".join(lines)
    print(report, flush=True)
    (OUT_ROOT / "sweep_all_verdicts.txt").write_text(report, encoding="utf-8")
    save_summary(summary)
    print(f"\nSAVED: {SUMMARY}", flush=True)


if __name__ == "__main__":
    main()
