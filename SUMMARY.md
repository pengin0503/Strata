# SUMMARY.md — Qwen4-35B-A3B Wave 5 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 0 (MTP window/cost sweep), Step 1 (17-arm switch sweep), and Step 2 (3 remaining hardcoded-geometry fixes), documented all raw numbers & ΔKLD in `docs/research/qwen4-wave5-results.md`, and pushed to `rx7800xt-opt`. (Step 3 & Step 4 deferred as 未着手.)

## Key Highlights (`docs/research/qwen4-wave5-results.md`)
- **Step 0 (MTP Mainline)**: `--mtp mtp-rt-q4 --spec 3` (**d=2**) achieves **98.89 tok/s JA / 122.81 tok/s code** (`ΔKLD ≤ 0.002041`, **3.01x** vs `llama.cpp` MTP ON).
- **Step 1 (Switch Sweep on d=2)**:
  - **ADOPT**: `STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2` → **97.69 JA (+2.9%) / 119.48 code (+1.3%)**, `ΔKLD ≤ 0.001797`.
  - **HOLD FOR PEN REVIEW**: `STRATA_VERIFY_QDEDUP=1` → **109.41 JA (+15.2%) / 129.86 code (+10.1%)** (`ja ΔKLD=0.000437`, `code ΔKLD=0.007212` in 0.006–0.010 review band).
  - **PERMANENTLY OFF**: `STRATA_QFUSE_HC=1` (crash).
- **Step 2 (Hardcoded Geometry Fixes)**: Fixed `fused_gr.cu` (`LR=256`), `native_flash_attn.cu` (`kCompiledGeometry.n_head`), and `wmma_gemm.cu` (`kernel_hcd_exact<256, 128, 8192>`).

## Deliverables
- `docs/research/qwen4-wave5-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
