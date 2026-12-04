# SUMMARY.md — Qwen4-35B-A3B Wave 8 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 0 (`w8_base` 32K + 128K needle baseline lock), Step 1 (96K prefill breakdown profiling & QSA Phase 2 permanent closure), and Step 3 (256K decode + 192K 3-point needle recall & prefill benchmark). Engine binary is unchanged from `w7_base`.

## Key Highlights (`docs/research/qwen4-wave8-results.md`)
- **Step 0 (`w8_base` Baseline Lock)**:
  - 32K: **111.43 tok/s JA / 139.87 tok/s code / 2,673.71 tok/s 16K prefill / 130.26 tok/s 16K decode** (`ΔKLD ≤ 0.002232` vs `w7_base`, `top1=2/2`).
  - 128K needle (96,137 tok): **2,009.00 tok/s** prefill, **105.09 tok/s** decode, **3/3 exact recall**.
- **Step 1 (96K Prefill Profile & QSA Phase 2 Go/No-Go)**:
  - `STRATA_PREFILL_TIMING=1` (`56,142 ms` GPU timeline): **QSA indexer + select = 2,325 ms (4.14%)** (`qsa select` 4.0%, `indexer gemms` 0.1%, `qsa indexer` 0.0%).
  - Dominant cost is **MoE at 67.0%** (`gemm gate/up` 24.8%, `gemm down` 18.9%, `dequant` 14.6%).
  - Since `4.14% < 10%`, **QSA Phase 2 (`qsa_block_scores_topk_fused_gfx11`) is permanently closed** (Step 2 skipped).
- **Step 3 (256K Long-Context Finish)**:
  - `256k_ja` / `256k_code`: **97.90 / 115.20 tok/s** decode (`4,999–5,000` slots, `7.02 GiB` expert VRAM, `24.51–24.53 GB` RAM).
  - `256k_needle` (**192,120 tokens**, 3 needles at ~15% / ~50% / ~85%): **1,883.07 tok/s** prefill, **87.83 tok/s** decode, **3/3 exact recall (100%)**, `24.61 GB` peak RAM.

## Deliverables
- `docs/research/qwen4-wave8-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
