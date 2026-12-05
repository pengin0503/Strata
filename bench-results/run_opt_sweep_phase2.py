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

OUT_ROOT = Path(r"K:\Strata\bench-results\opt_sweep_phase2")
OUT_ROOT.mkdir(parents=True, exist_ok=True)

W9_BASE_ENV = {
    "HIP_VISIBLE_DEVICES": "0",
    "GPU_MAX_HW_QUEUES": "1",
    "STRATA_PARTIAL_PIN_GIB": "13.42",
    "STRATA_WMMA_GEMM": "1",
    "STRATA_GDN_CHUNKED": "1",
    "STRATA_VERIFY_DEVICE_HITS": "1",
    "STRATA_GDN_FUSE_GFX11": "1",
    "STRATA_WMMA_GEMM_V2": "1",
    "STRATA_QSA_PREFILL_FUSE_GFX11": "1",
    "STRATA_GR_Q8_DOWN_MODE": "2",
    "STRATA_GR_Q8_UP_MODE": "2",
    "STRATA_VERIFY_QDEDUP": "1",
    "STRATA_WMMA_UNSLOTH": "1",
    "STRATA_L2_PF": "1",
    "STRATA_PF_MOE_FUSED_DEQUANT": "1",
}

PROMPTS = {
    "ja": "<|im_start|>user\n大規模言語モデルの仕組みを800字程度で説明してください。<|im_end|>\n<|im_start|>assistant\n",
    "code": "<|im_start|>user\nWrite a Python function to merge two sorted linked lists.<|im_end|>\n<|im_start|>assistant\n",
}

def clean_env(extra=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith("STRATA_")}
    env["PATH"] = f"{ROCM_CORE};{ROCM_DEVEL};{ROCM_LIBS};" + env.get("PATH", "")
    env.update(W9_BASE_ENV)
    if extra:
        env.update(extra)
    return env

def kld_vs_ref(ref_path: Path, arm_path: Path):
    if not ref_path.exists() or not arm_path.exists():
        return None, None, None
    if ref_path.stat().st_size == 0 or arm_path.stat().st_size == 0:
        return None, None, None
    a_raw = ref_path.read_bytes()
    b_raw = arm_path.read_bytes()
    exact = (a_raw == b_raw)
    a = np.frombuffer(a_raw, dtype="<f4").astype(np.float64)
    b = np.frombuffer(b_raw, dtype="<f4").astype(np.float64)
    la = a - a.max(); la -= np.log(np.exp(la).sum())
    lb = b - b.max(); lb -= np.log(np.exp(lb).sum())
    kl = float((np.exp(la) * (la - lb)).sum())
    return round(max(0.0, kl), 6), bool(int(a.argmax()) == int(b.argmax())), exact

def parse_log(txt: str):
    out = {}
    for line in txt.splitlines():
        m = re.search(r"^prefill\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+) tok/s", line)
        if m:
            out["prefill_tps"] = float(m.group(1))
        m = re.search(r"^decode\s+\d+ tokens in [\d.]+ ms\s+->\s+([\d.]+) tok/s", line)
        if m:
            out["decode_tps"] = float(m.group(1))
    return out

def run_one(arm_name: str, run_idx: int, case_name: str, tokens_arg, max_new: int, extra_env=None):
    arm_dir = OUT_ROOT / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    logits_path = arm_dir / f"{case_name}_r{run_idx}.logits"
    log_path = arm_dir / f"{case_name}_r{run_idx}.log"
    if logits_path.exists():
        logits_path.unlink()

    env_vars = dict(extra_env or {})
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
        "--kv", "int8",
        "--max-context", "32768",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--max-new", str(max_new),
        "--greedy",
        "--mtp", str(MTP),
        "--spec", "3",
    ] + tokens_arg

    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = round(time.perf_counter() - t0, 2)
    full_log = p.stdout + "\n" + p.stderr
    log_path.write_text(full_log, encoding="utf-8")
    parsed = parse_log(full_log)
    res = {
        "rc": p.returncode,
        "wall_s": dt,
        "prefill_tps": parsed.get("prefill_tps"),
        "decode_tps": parsed.get("decode_tps"),
        "logits_path": str(logits_path),
    }
    print(f"[{arm_name:18s}/r{run_idx}/{case_name:4s}] pf={res['prefill_tps']} dec={res['decode_tps']} wall={dt}s", flush=True)
    return res

def main():
    tok = st.Tokenizer.from_gguf(TRUNK)
    cases = [
        ("ja", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["ja"])))], 256),
        ("code", ["--tokens", ",".join(map(str, tok.encode(PROMPTS["code"])))], 256),
        ("p16k", ["--tokens-file", str(P16)], 64),
    ]

    core3 = {
        "STRATA_GDN_CHUNK": "2",
        "STRATA_GGUF_HEADER_CACHE": "1",
        "STRATA_GDN_NAN_GUARD": "1",
    }

    arms = [
        ("base_w9", {}),
        ("combo_core3", dict(core3)),
        ("combo_core3_zen5", {**core3, "STRATA_ZEN5_6WORKERS": "1"}),
        ("combo_core3_qsa64", {**core3, "STRATA_QSA_SEL_BATCH": "64"}),
        ("combo_core3_dp4a", {**core3, "STRATA_DP4A_LDS_PAD": "1"}),
        ("combo_all6", {
            **core3,
            "STRATA_ZEN5_6WORKERS": "1",
            "STRATA_QSA_SEL_BATCH": "64",
            "STRATA_DP4A_LDS_PAD": "1",
        }),
    ]

    results = {}
    for arm_name, extra_env in arms:
        results[arm_name] = {"env": extra_env, "cases": {}}
        for case_name, targ, mnew in cases:
            runs = []
            for r_idx in (1, 2):
                r = run_one(arm_name, r_idx, case_name, targ, mnew, extra_env=extra_env)
                ref_logits = OUT_ROOT / "base_w9" / f"{case_name}_r1.logits"
                if arm_name == "base_w9" and r_idx == 1:
                    r["kld"], r["top1"], r["exact"] = 0.0, True, True
                else:
                    kl, top1, exact = kld_vs_ref(ref_logits, Path(r["logits_path"]))
                    r["kld"], r["top1"], r["exact"] = kl, top1, exact
                runs.append(r)
            pfs = [x["prefill_tps"] for x in runs if x["prefill_tps"] is not None]
            decs = [x["decode_tps"] for x in runs if x["decode_tps"] is not None]
            walls = [x["wall_s"] for x in runs]
            results[arm_name]["cases"][case_name] = {
                "runs": runs,
                "mean_pf": round(statistics.mean(pfs), 2) if pfs else None,
                "mean_dec": round(statistics.mean(decs), 2) if decs else None,
                "mean_wall": round(statistics.mean(walls), 2) if walls else None,
                "all_top1": all(x["top1"] for x in runs),
                "max_kld": max(x["kld"] or 0.0 for x in runs),
                "all_exact": all(x["exact"] for x in runs),
            }

    out_json = OUT_ROOT / "phase2_summary.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSAVED: {out_json}", flush=True)

if __name__ == "__main__":
    main()
