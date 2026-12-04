# SUMMARY.md — Qwen4-35B-A3B Wave 2 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 0 (T9 runtime bug fix), W2-1 (GDN split & gfx11 FP16-h fuse), W2-2 (`gemm_wmma_v2_64x128x32`), and W2-3 Phase 1 (`STRATA_QSA_PREFILL_FUSE_GFX11=1`), verified via full A/B & ΔKLD suite, and pushed to `rx7800xt-opt`. (W2-3 Phase 2 deferred as `Phase 2 未着手`.)

## Key Results (`docs/research/qwen4-wave2-results.md`)
- **Step 0 (T9 Fix — `engine/src/core/expert_source.cpp`)**: Fixed Windows ROCm/WDDM handle exhaustion from 4,511 fragmented `hipHostRegister` ranges by falling back to prefix pinning when `need_ranges.size() > 512`. `expert-profile-q4lite-freq.bin` now loads cleanly out of the box: **JA +3.5% (63.78 tok/s)**, **code +9.5% (63.22 tok/s)**, `greedy32 = 32/32`, `ΔKLD ≤ 0.004399`.
- **W2-1 (GDN — `engine/src/prefill/kernels.cu`)**: Added `STRATA_GDN_CHUNKED_SPLIT=1` and `STRATA_GDN_FUSE_GFX11=1` (both default OFF). `STRATA_GDN_FUSE_GFX11=1` delivers **+1.7% at 4K (2,125.47 tok/s)** and **+1.7% at 16K (2,320.63 tok/s)** with `ΔKLD ≤ 0.000246`.
- **W2-2 (WMMA v2 — `engine/src/prefill/wmma_gemm.cu`, `gemm.cu`)**: Added `gemm_wmma_v2_64x128x32` (`STRATA_WMMA_GEMM_V2=0|1|2`, default 0, 30 KB double-buffered A/B LDS): **+1.0% at 16K (2,306.28 tok/s)**, `ΔKLD ≤ 0.000005`.
- **W2-3 Phase 1 (QSA — `engine/src/kernels/cuda/qsa_prompt_attn.cu`)**: Added `STRATA_QSA_PREFILL_FUSE_GFX11=1` (default 0, `n_q >= 64`): **+1.6% at 4K (2,122.22 tok/s)**, `ΔKLD = 0.000000`.
- **Combined `w2_combo`**: **65.83 tok/s JA** (+87% vs `llama.cpp`), **61.83 tok/s code** (+71% vs `llama.cpp`), **2,351.39 tok/s 16K prefill** (+3.0% vs Phase 0 winner combo), all `ΔKLD ≤ 0.003038`, 4/4 top-1 match.

## Deliverables
- `docs/research/qwen4-wave2-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
