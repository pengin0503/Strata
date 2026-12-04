# SUMMARY.md — Qwen4-35B-A3B Wave 3 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 1 (MTP sidecar 32-tensor dump), Step 2 (`mtp_rt.py` `qwen4exp` generalization + `--experts-q4` 500 MiB runtime pack), Step 3 (`STRATA_EXPERT_CACHE_MIB` budget mode + A/B), and Step 4 (`mtp.cpp` `reserve_mib` geometry fix). Full 27-tensor `qwen4exp` MTP forward pass (Step 4/6), W2-3 Phase 2 (Step 7), and GDN small fusions (Step 8) are kept OFF / deferred (fail-closed) and documented in `docs/research/qwen4-wave3-results.md`.

## Key Highlights
- **MTP Sidecar & Runtime Pack**: Verified `mtp-Qwen4-35B-A3B-Q8_0.gguf` (`qwen4exp`, 32 tensors) converts cleanly via `terminal/tools/mtp_rt.py --experts-q4` into `experts.bin` (**432.0 MiB** Q4_0) + `dense.bin` (**68.1 MiB**, 27 tensors) = **500.1 MiB** total.
- **Expert Cache Mode (`STRATA_EXPERT_CACHE_MIB`)**: Implemented opt-in VRAM budget cap in `engine/src/program/generate.cpp`; A/B confirms `--expert-cache auto` + `expert-profile-q4lite-freq.bin` (**63.86 tok/s JA / 63.53 tok/s code**) remains the recommended default.
- **`mtp.cpp` Geometry Fix**: Replaced hardcoded `512ull * BLOB` in `MtpDrafter::reserve_mib` with `kCompiledGeometry.n_expert * BLOB`.

## Deliverables
- `docs/research/qwen4-wave3-results.md`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
