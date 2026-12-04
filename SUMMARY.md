# SUMMARY.md — Qwen4-35B-A3B Wave 4 (`qwen4exp` MTP Drafter) on `rx7800xt-opt`

## Status
**TASK_DONE**: `qwen4exp` MTP speculative decoding is live on RX 7800 XT (`gfx1101`) via canonical tensor mapping in `terminal/tools/mtp_rt.py`, achieving **97.5–105.8 tok/s (JA)** and **105.2–117.5 tok/s (code)** at 32K context (**2.6x–2.9x faster than `llama.cpp` MTP ON**), with **32/32 greedy exact match** (`d=1`) and `ΔKLD ≤ 0.003422`.

## Key Results (`docs/research/qwen4-wave4-results.md`)
- **`mtp_rt.py` Canonical Mapping**: Maps all 26 `qwen4exp` dense tensors to `MtpDrafter` (splitting `nextn.eh_proj.weight` and `hc_*_down_inject.weight`), yielding a **544 MiB VRAM** Q4_0 drafter (`experts` 432 MiB + `dense` 65 MiB + KV) with zero changes to Flash-Next.
- **32K Natural Decode (`w2_combo` + `freq_prof`)**:
  - Lookup (`--spec 2`): **64.21 tok/s JA** / **62.77 tok/s code**
  - **MTP `d=1` (`--mtp --spec 2`)**: **97.47–105.79 tok/s JA** (+52%–+66%, 84.1% accept, `ΔKLD=0.000679`, `greedy32=32/32`) / **105.19–105.59 tok/s code** (+68%, 91.0% accept, `ΔKLD=0.003422`, `greedy32=32/32`)
  - **MTP `d=2` (`--mtp --spec 3`)**: **97.96 tok/s JA** / **117.54 tok/s code** (+87%, `ΔKLD=0.005560`, `greedy32=32/32`)
- **Deferred**: Step 4 (W2-3 Phase 2) and Step 5 (GDN small fusions) recorded as 未着手.

## Deliverables
- `docs/research/qwen4-wave4-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
