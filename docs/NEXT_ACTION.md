# NEXT_ACTION.md — RX 7800 XT (`gfx1101`) Next Session Runbook

> Updated: 2026-12-07 (after PR #20 merged into `origin/rx7800xt-opt` at `2d17683a8`).
> Full 2026-12-07 session summary: `docs/RX7800XT_2026-12-07_SUMMARY.md`.

## Current Best Configuration (RX 7800 XT 16GB Stock / Win11 / ROCm 10.2)
- **Invariants:** `GPU_MAX_HW_QUEUES` UNSET, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`
- **Primary Model Stack (`SC117 GSQ-RCO IQ3_XXS + PLE Q5_1 + LPFchan GPU LoRA`):**
  - `--pack D:\Models\Qwen4-35B-A3B-PR20\pack-iq3xxs`
  - `--native D:\Models\Qwen4-35B-A3B-PR20\qwen4-35b-a3b-gsq-rco-iq3xxs-trunk40.gguf`
  - `--ple-gguf D:\Models\Qwen4-35B-A3B-PR20\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-abliterated-00002-of-00002.gguf`
  - `--mtp K:\Qwen4-35B-A3B\strata-iq3s\mtp-rt-q4 --spec 3 --kv int8 --expert-cache 7650` (`8,768 slots` / 85.6% VRAM)
  - `--expert-profile K:\Qwen4-35B-A3B\strata-iq3s\expert-profile-q4lite-freq.bin`
  - `STRATA_LM_HEAD_LORA_PATH=D:\Models\Qwen4-35B-A3B-PR20\qwen4-35b-a3b-multilingual-fix.lhl`
- **Recommended Opt-In Flags:**
  - `STRATA_EXP_MODE_DEC=7` `STRATA_DECODE_MEGA_FUSE=1` `STRATA_QSA_DECODE_PERMLANE=1` `STRATA_GDN_STATE_VEC2=1`
  - Prefill: `STRATA_PF_HC_FUSE=1` `STRATA_GDN_CHUNKED=1` `STRATA_GDN_FUSE_GFX11=1`
- **Current Records (2026-12-07):**
  - 32K decode (`IQ3_XXS`): `ja` **`126.42 tok/s`** (no LoRA) / **`109.73 tok/s`** (GPU LoRA) | `code` **`161.03 tok/s`** (GPU LoRA)
  - 16K prefill (`IQ3_XXS` + LoRA): **`3,904.19 tok/s`** (chunk **`4,092.4`**), decode **`87.21 tok/s`**
  - 32K/96K/192K (`UD-IQ3_S`): `ja 118.00 / code 143.47`, `p16k 4,152`, `96K 3,732 (needle 3/3)`, `192K 3,271 (needle 3/3)`

---

## Next Action Queue (in priority order)

### 1. Long-Context Verification on `IQ3_XXS + PLE Q5_1 + GPU LoRA`
- Measure 96K (`--max-context 131072`) and 192K (`--max-context 262144`) prefill, decode, and needle recall (3/3) with `STRATA_EXP_MODE_DEC=7` under `14848 MiB` safe cap.

### 2. Further Decode & Prefill Bottleneck Optimization
- **Decode (`wait for rings ~11.86–12.01 ms/round`):** Profile remaining time inside the 40-layer verify window (GDN / QSA / `lm_head` / `mtp 3.0 ms/round`).
- **Prefill (`p16k`):** Investigate `STRATA_EXP_MODE_DEC=7` + `p16k` prefill path (`3,566` vs `3,904 tok/s` — check whether `STRATA_PF_HC_FUSE=1` + `GDN_CHUNKED=1` + `GDN_FUSE_GFX11=1` interaction caused the delta on `IQ3_XXS`).

### 3. Additional Local Model Verification
- `D:\Models\Gemma4` and `D:\Models\MiniCPM5-15B-A2.5B` (both already downloaded locally, untested).
