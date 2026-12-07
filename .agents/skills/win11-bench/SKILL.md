---
name: win11-bench
description: Run reproducible A/B benchmarks on RX 7800 XT (Windows 11, ROCm 10.2) for Qwen4-35B-A3B IQ3_XXS and verify speed, VRAM cap, and accuracy gates.
---

# RX 7800 XT Windows 11 A/B Benchmark Procedure

Use this when benchmarking a kernel or runtime change on `K:\Strata`.

## 1. Mandatory Environment Invariants
```powershell
Remove-Item Env:GPU_MAX_HW_QUEUES -ErrorAction SilentlyContinue
Remove-Item Env:HSA_OVERRIDE_GFX_VERSION -ErrorAction SilentlyContinue
$env:STRATA_HIP_GRAPH = "0"
$env:STRATA_HIP_SAFE_CAP_MIB = "14848"

$rocmDevel = "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_devel\bin"
$rocmCore  = "K:\Strata\.rocm-win\Lib\site-packages\_rocm_sdk_core\bin"
$env:PATH = "$rocmDevel;$rocmCore;$env:PATH"
```

> **WDDM Safety:** Never force-kill `strata.exe` mid-run (degrades WDDM SDMA bandwidth until PC reboot). Let runs finish cleanly.

## 2. Recommended Opt-In Flag Set (Baseline for New Comparisons)
```powershell
# Decode opt-ins
$env:STRATA_EXP_MODE_DEC = "7"
$env:STRATA_DECODE_MEGA_FUSE = "1"
$env:STRATA_QSA_DECODE_PERMLANE = "1"
$env:STRATA_GDN_STATE_VEC2 = "1"

# Prefill opt-ins
$env:STRATA_PF_HC_FUSE = "1"
$env:STRATA_GDN_CHUNKED = "1"
$env:STRATA_GDN_FUSE_GFX11 = "1"

# GPU lm_head LoRA (LPFchan multilingual fix)
$env:STRATA_LM_HEAD_LORA_PATH = "D:\Models\Qwen4-35B-A3B-PR20\qwen4-35b-a3b-multilingual-fix.lhl"
```

## 3. Primary Model Arguments (`IQ3_XXS + PLE Q5_1`, `8,768 slots`)
```powershell
K:\Strata\build-gfx1101-verify\strata.exe `
  --pack D:\Models\Qwen4-35B-A3B-PR20\pack-iq3xxs `
  --native D:\Models\Qwen4-35B-A3B-PR20\qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf `
  --ple-gguf D:\Models\Qwen4-35B-A3B-PR20\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf `
  --mtp K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4 --spec 3 --kv int8 --expert-cache 7650 `
  --expert-profile K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin
```

## 4. Acceptance Criteria
- **A/B fairness:** Compare same-day runs with identical model, prompt, context length, and seed.
- **VRAM / SSD:** Peak VRAM under `14848 MiB` (`14.50 GiB`), `0 B` SSD spill.
- **Accuracy:** Exact paths `ΔKLD = 0` (bit-identical greedy tokens); approximate paths `ΔKLD ≤ 0.004` (hard cap `0.006`).
- Check `docs/NEXT_ACTION.md` for current best numbers to beat.
