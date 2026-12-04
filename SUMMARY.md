# SUMMARY.md — Qwen4-35B-A3B Wave 6 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 0 (`w6_base` baseline), Step 1 (`STRATA_SPEC_PROB=1` + `--coupled-draft` sampling evaluation), Step 2 (`STRATA_WMMA_UNSLOTH=1` 128×128 BK=64 prefill GEMM), Step 3 (`STRATA_L2_PF=1` HIP / RDNA3 Infinity Cache port), and the final integrated benchmark suite. (Step 4 optional GDN small fusions recorded as 未着手.)

## Key Highlights (`docs/research/qwen4-wave6-results.md`)
- **Step 0 (`w6_base` Mainline)**: **104.03 tok/s JA / 134.88 tok/s code / 2,302.49 tok/s 16K prefill** (`ΔKLD ≤ 0.004375` vs Wave 5 `s0_d2`, `top1=2/2`).
- **Step 1 (`STRATA_SPEC_PROB=1 --coupled-draft`)**:
  - **Non-thinking (`temp=0.7 / top_p=0.80`)**: **109.88 tok/s JA (+0.6%) / 156.25 tok/s code (+18.8%, 93.1% accept, 3.66 tok/round)** → **Recommended ON**.
  - **Thinking (`temp=1.0 / top_p=0.95`)**: 104.90 JA (-6.5%) / 116.91 code (-7.4%) → **Recommended OFF**.
- **Step 2 (`STRATA_WMMA_UNSLOTH=1`, default OFF)**: **2,594.03 tok/s 16K prefill (+12.7%)**, `ja ΔKLD=0.000000`, `top1=True` → **ADOPT (opt-in)**.
- **Step 3 (`STRATA_L2_PF=1`, default OFF)**: **107.29 tok/s JA (+3.1%, bit-exact 256/256 IDs) / 136.02 tok/s code (+0.8%)** → **ADOPT (opt-in)**.
- **Final Integrated Combo (`w6_base + STRATA_WMMA_UNSLOTH=1 + STRATA_L2_PF=1`)**: **113.46 tok/s JA (+9.1%) / 135.82 tok/s code (+0.7%) / 2,579.90 tok/s 16K prefill (+12.1%)**, `ΔKLD ≤ 0.005586`, `top1=2/2`.

## Deliverables
- `docs/research/qwen4-wave6-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
