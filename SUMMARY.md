# SUMMARY.md — Qwen4-35B-A3B Wave 7 on `rx7800xt-opt`

## Status
**TASK_DONE**: Completed Step 0 (`w7_base` mainline baseline), Step 1 (Strata Desktop Qwen4 registration + launch script + config/env validation), Step 2 (GDN small fusions audited and permanently closed), Step 3 (128K & 256K long-context scope + 96K needle recall measurements), and final verification suite.

## Key Highlights (`docs/research/qwen4-wave7-results.md`)
- **Step 0 (`w7_base` Mainline, 32K)**: **114.19 tok/s JA / 136.57 tok/s code / 2,661.37 tok/s 16K prefill / 130.36 tok/s 16K decode** (`7,005` expert slots, `9.85 GiB` VRAM, `ΔKLD ≤ 0.000057` vs `w6_final`, `top1=2/2`).
- **Step 1 (Desktop App Qwen4 Setup)**:
  - Registered `%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-ud-iq3_s.json` (`args` + `user_args` + embedded 11 `w7_base` `env` switches + ROCm `lib_dirs`), validated `ok: true, issues: []` via `run-config-check.mjs`.
  - Added [`tools/launch-strata-desktop-qwen4.bat`](tools/launch-strata-desktop-qwen4.bat) and confirmed env propagation through `control-runtime.mjs` and `terminal/serve/server.py`.
- **Step 2 (GDN Small Fusions)**: Audited `verify_kernels.cu`, `prefill.cpp`, and `arch_defaults.cpp`; all three items are already covered on `w7_base` (`STRATA_GDN_CONVL2=1`, `STRATA_GDN_FUSE_GFX11=1`, `STRATA_GDN_SPLIT=1`, `gdn_step_commit_layers_kernel`, `gdn_out_norm_kernel<Q>`). **Permanently closed**.
- **Step 3 (Long-Context Scope)**:
  - **128K**: Loads cleanly (`6,153` slots, `8.65 GiB` expert VRAM, `24.50 GB` RAM); `101.92 tok/s` JA / `130.26 tok/s` code.
  - **96K Needle-in-a-Haystack (128K ctx)**: **1,994.97 tok/s** prefill, **104.77 tok/s** decode (MTP 84.5% accept, 3.02 tok/round), **3/3 exact recall** (15% / 50% / 85%) under QSA 2,048-token sparse budget.
  - **256K**: Loads & generates cleanly with `--kv int8` (`4,998` slots, `7.02 GiB` expert VRAM, `24.46 GB` RAM, `87.40 tok/s` decode).

## Deliverables
- `docs/research/qwen4-wave7-results.md`
- `tools/launch-strata-desktop-qwen4.bat`
- `implementation.patch`
- `PROGRESS.md`
- `SUMMARY.md`
