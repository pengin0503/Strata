# NEXT_ACTION.md — RX 7800 XT (`gfx1101`) Next Session Runbook

> Updated: 2026-12-06 (after Step 17 on `rx7800xt-opt`).
> All existing PRs (PR #10–#19, Wave 25, Track 1–4) are now audited, integrated, and measured on `origin/rx7800xt-opt`.

## Current Best Configuration (RX 7800 XT 16GB Stock / Win11 / ROCm 10.2)
- **Invariants**: `GPU_MAX_HW_QUEUES` UNSET, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`, Fixed-Baseline KLD vs `K:\Strata\bench-results\opt_sweep_phase2\base_w9`
- **Recommended opt-in combo**: `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1`
  - Add `STRATA_PF_KQ_OCC=1` for `--prefill 16384` (+1.4%, `kld=0.0`)
  - Add `STRATA_WIN32_PVM_BLOB=1` for faster cold start (-2.75s on p16k, `kld=0.0`)
  - Optional decode opt-ins: `STRATA_DP4A_K_USE_DSY=1` (+7.5% ja, `kld=0.000222` Gold), `STRATA_Q8_WAVE=1`, `STRATA_ATTN_RDNA3_DPP=1`
- **Current Records (`UD-IQ3_S`, `--mtp mtp-rt-q4 --spec 3 --kv int8`)**:
  - 32K decode: `ja` **118.00** (peak **121.50**) / `code` **143.47** (peak **144.99**)
  - 16K prefill: **3,989 tok/s** (`--prefill 8192`) / **4,152 tok/s** (peak **4,163**, `--prefill 16384`)
  - 96K prefill (128K ctx): **3,732 tok/s** (dec **111.35**, needle **3/3**)
  - 192K prefill (256K ctx): **3,271 tok/s** (dec **96.39**, needle **3/3**)
- **Win11 Operational Note**: Never kill `strata.exe` mid-run; if a crash/kill halves `pre-filled` bandwidth (~8,000 → ~4,000 MB/s), reboot the PC (`Win+Ctrl+Shift+B` does not reset KFD/Compute state).

---

## Tomorrow's Action Queue (in order)

### 1. New Optimization: Prefill Hyper-Connection (21.0% = 854 ms of 16K Prefill)
- Latest Step 17 `STRATA_PREFILL_TIMING=1` breakdown (`4,060 ms` GPU timeline):
  - `hc write` 264 ms (6.5%) + `hc read: down+silu` 257 ms (6.3%) + `hc read: up` 228 ms (5.6%) + `hc read: inject` 105 ms (2.6%) = **854 ms (21.0%)**
- Target: Profile and implement RDNA3 (`gfx1101`) opt-in fusion/WMMA optimization for Prefill HC kernels in `engine/src/prefill/` → build `build-gfx1101-verify\strata.exe` → 1-var A/B vs `SPLITK + IQ3S_MT1`.

### 2. New Optimization: Decode `mtp` (19.6% = 3.13 ms/round) & `wait for rings` (70.7% = 11.31 ms/round)
- Target: Reduce MTP draft overhead (1-layer × 2 drafts = 3.13 ms/round) and GPU 40-layer decode latency (`wait for rings` 11.31 ms/round) with opt-in RDNA3 kernels → 1-var A/B.

### 3. Additional Local Model Verification (`D:\Models`)
After #1 and #2 are complete, benchmark both local models:
1. **`D:\Models\Qwen4-Balanced-Abliterated\Qwen4-35B-A3B-Balanced-abliterated.strata`** (21.08 GB):
   - Build PR #13 side-by-side `strata-q4-lite.exe` in a dedicated build dir (e.g. `build-pr13-q4lite` from `engine/src/q4lite/CMakeLists.txt`, already integrated in `rx7800xt-opt`) and run `tools/BENCH-Q4LITE-VS-GGUF-WIN11.ps1`.
2. **`D:\Models\Qwen4-SC117-UD-IQ4_XS\UD-IQ4_XS\Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf`** (19.11 + 10.73 GB):
   - Split/pack or run with `strata.exe` to measure `UD-IQ4_XS` speed and quality on RX 7800 XT.
