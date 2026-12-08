# RX 7800 XT (`gfx1101`) Research Ledger — Round 27 (Strata v0.2.29 Assimilation)

- **Date**: 2026-12-08
- **Upstream Baseline**: `Niko1221/Strata@v0.2.29` (`3f72fa282604d2405e00a73c928c5076bc0c0df0`, App `0.2.29` / Control `0.1.77` / AMD engine `0.1.76` held / NVIDIA engine `0.1.77`)
- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM / `14.50 GiB` hard cap) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5 (`25.50 GiB` hard cap, strict 0-SSD) + Windows 11 25H2 (WDDM 3.2, Adrenalin 26.11.2, ROCm 10.2.0)

## 1. Strata v0.2.29 Release Matrix & Why RX 7800 XT Benefits Immediately

Although AMD Qwen4 engines remain on `0.1.76` in `v0.2.29` (because opt-in DFlash2 requires NVIDIA `sm_75+`), **App `0.2.29` + Control `0.1.77` + the 2026-12-07 Qwen4 MTP refresh** deliver immediate, verified gains for RX 7800 XT:

| Component / Fix | Upstream Reference | RX 7800 XT Impact & Status |
|---|---|---|
| **2026-12-07 Qwen4 MTP Refresh** | [`7b0dae06`](https://github.com/Niko1221/Strata/commit/7b0dae064f50cf961ef6f9e88cd96083fe59c9ca), [`bd36db2e`](https://github.com/Niko1221/Strata/commit/bd36db2e13f0fcd6cde660c51549c269910819a9) | Sidecar `Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (SHA `33251c4b...`, replacing Dec-4 `a88c15d2...`). Upstream AMD decode uplift: R9700 GSQ-RCO `IQ3_XXS` `145 → 157 tok/s (+8.4%)`, `IQ3_S` `143 → 157 (+9.8%)`, RX 7900 XT Ultra `98 → 111 (+13%)` with `0` output diffs. Integrated `strata drafting refresh --check` hook & SHA verification into our launchers and `SYNC-UPSTREAM-RX7800XT.ps1`. |
| **Empty-Answer `</think>` Fence Fix (`EMPTY-0229`)** | [`a16119da`](https://github.com/Niko1221/Strata/commit/a16119dac5d873608e97770f6486cd8e250b9e4c), [`4a99b32f`](https://github.com/Niko1221/Strata/commit/4a99b32f11a3a3fa9fe3b092a23148a9f866ba91) | Fixes `"```</think>```python"` swallowing answers into reasoning (`GSQ-RCO-IQ3_XXS` `16/60 → 0/220`, `IQ3_S` `6/100 → 0/100`). Packaged as surgical patch `tools/patches/rx7800xt_empty0229_think_fence.patch` + verified across every 2-way split. |
| **GSQ-RCO `IQ3_S` Config Parity** | [`65edd19e`](https://github.com/Niko1221/Strata/commit/65edd19ec775dc4c6e8fdbc958c702b015de0ef2) | Recognizes `IQ2_S`, `IQ3_XXS`, and `IQ3_S` by `model_name`, `trunk40-*.gguf`, and shard filename. Added `app/host/server/rx7800xt/gsq-rco-parity.mjs` + wired into `router.mjs` and `Rx7800XtDrawer.tsx`. |
| **AMD `.strata` Vision Kept OFF** | [`455f5497`](https://github.com/Niko1221/Strata/commit/455f54978fb3cfd0ea583cafc348fe661c21b86d), [`6ea47f11`](https://github.com/Niko1221/Strata/commit/6ea47f11ad238e8d47ca63b1ac23f8a0b5c85942) | Control lacks `--vision-reserve-mib 0` on HIP; RX 7900 XT Ultra lost 18.5 pp card experts (`97.3% → 78.8%`) and dropped `70.3 → 22.9 tok/s`. Hardened `vision-router.mjs` with default-OFF `amd_hip_vision_reserve_eviction` guardrail while keeping 0-VRAM CPU Vision/OCR intact. |
| **Win11 Monitor `#7682` & `#7198`** | [`47e6609e`](https://github.com/Niko1221/Strata/commit/47e6609e336167776c7d21dace61962eb6745f17), [`d570eaad`](https://github.com/Niko1221/Strata/commit/d570eaad2b3e7fe9c7add84c7fdb4d41c3fc96c3) | Windows drive-temperature polling is now OFF unless `STRATA_DRIVE_TEMP=1` (eliminates `0xEF` BSOD / NVMe wakeups). Enforced `STRATA_DRIVE_TEMP` unset across `boot_check.rs`, `router.mjs`, `strata_guard.py`, `strata_tune.py`, and launchers. Added `#7198` junction-first temperature helpers (`100°C` warn / `110°C` throttle) keeping GDDR6 `T_mem` strictly separate. |
| **Loopback Probe, Tuner Ports & Profile Guards** | [`43e971d6`](https://github.com/Niko1221/Strata/commit/43e971d620c0fc9c9b502540fe2fd07c5849f56e), [`789db597`](https://github.com/Niko1221/Strata/commit/789db5979d4936b7f2ac1453eceb12787945e318), [`9c29bc71`](https://github.com/Niko1221/Strata/commit/9c29bc71d16151cf405c749b5d5fe0a24aec81e2), [`f272a235`](https://github.com/Niko1221/Strata/commit/f272a235fceaa6af488f730de320b3d35643db5b) | Added Windows non-ephemeral tuner port range `20000–29999`, `loopback_urlopen_safe()` (`BadStatusLine` → `URLError`), `#8489` `hand_set` preservation, and `#7911` cross-model run-config collision guard to `tools/strata_tune.py`. |

## 2. Patch Compatibility Audit on `Niko1221/Strata@v0.2.29`

Full `git apply --check` audit of our patch stack against `Niko1221/Strata@v0.2.29` (`3f72fa28`):

- **CLEAN on `v0.2.29` (6/9 existing + 1 new)**:
  - `rx7800xt_win11_p0_vmm_gateway.patch`, `rx7800xt_k8v4_unstage_dma.patch`, `rx7800xt_tier0_shared_align.patch`, `rx7800xt_rdna_gr_wddm_opts.patch`, `rx7800xt_agent_harness_wiring.patch`
  - `rx7800xt_tauri_wiring.patch` — **REBASED in Commit 17** for `29bd9826` (`mod modulecache;` +3-line shift in `app/desktop/src-tauri/src/main.rs`)
  - `rx7800xt_empty0229_think_fence.patch` — **NEW in Commit 17** (`EMPTY-0229` `</think>` fence surgical patch for `terminal/serve/frontend.py`)
- **DRIFT detected on `v0.2.29` (3/9 queued for follow-up rebase)**:
  - `rx7800xt_hip_dpp_wave32.patch` — `engine/src/gpu/kernels/iq_kernels.cu` hunks shifted (`6791→6848`, `6843→6901`, `7125→7126`) due to new `pass8` and `if constexpr (kSplit<TD>)` indentation
  - `phase0_rx7800xt_desktop_wiring.patch` — `app/host/server/run-config-check.mjs` line 29 expanded `KNOWN_KEYS` (`#8588`)
  - `phase0_rx7800xt_surgical.patch` — `engine/scripts/strata_tokenizer.py` line 176 added `normalizer: str | None = None`

## 3. Post-0.2.29 High-ROI PR & Issue Audit

| Item | Verdict for RX 7800 XT (Win11 `gfx1101`) | Enforced Guardrail / Action |
|---|---|---|
| [PR #8737](https://github.com/Niko1221/Strata/pull/8737) (Opt-in MTP Speedups) | **Split**: `STRATA_MTP_2TIER_VOCAB=1` (`0 MiB` VRAM, `+2.5–8%` Code), `STRATA_MTP_CONF_TAU` / `STRATA_MTP_STOCH_TAU` (requires `STRATA_SPEC_PROB_GATE=top` for `ΔKLD=0.0`), `--mtp-sidecar` (`q4_0` saves `384 MiB` VRAM / `+291` resident experts), and `mtp_fetch --family` are **SAFE**. `STRATA_MTP_COND_GRAPH`, `STRATA_MTP_DUAL_STREAM`, and `STRATA_MTP_FAST_PROB_SAMPLE` are **BLOCKED** on Win11 HIP. | Enforced in `strata_guard.py` (`preflight`) and `strata_tune.py` (`validate_runtime_flags`). |
| [PR #8282](https://github.com/Niko1221/Strata/pull/8282) (Sparse `--draft-vocab` on `q4lite`) | **Conditional Yes** (Wave32 `128`-thread kernels, `ΔKLD=0.0`, needs `hipcc` + `audit-spills`; `<20 GiB` auto-enables `--embed-host` clamping `id>=65536` in drafter). | Test both default and `--embed-host off` if Dedicated VRAM `<= 14.50 GiB`. |
| [PR #8754](https://github.com/Niko1221/Strata/pull/8754) / [Issue #8752](https://github.com/Niko1221/Strata/issues/8752) | **Track**: `strata serve` drops hand-set `--mtp-draft-vocab` when `"drafting": "off"`. Direct `strata.exe` launch is unaffected. | Added pre-launch warning in `strata_launch_rx7800xt.ps1` and check in `SYNC-UPSTREAM-RX7800XT.ps1`. |
| [PR #8071](https://github.com/Niko1221/Strata/pull/8071) (Zero-Copy Shard 1) | **High-ROI Watch**: eliminates 24.1 GB `trunk40.gguf` copy (`q4_lite`), bit-exact on ROCm `gfx1201`. | Monitor for merge; keep `--data-dir` isolation for `--custom-label`. |
| [Issue #8132](https://github.com/Niko1221/Strata/issues/8132) (Win Non-ASCII PLE Path) & [Issue #8719](https://github.com/Niko1221/Strata/issues/8719) (`--custom-label` `prepared/` collision) | **Hard Guardrails Enforced**: Japanese/Chinese paths outside ANSI code page still fail; `--custom-label` collides on `prepared/<quant>/trunk40.gguf`. | Added `check_windows_ascii_paths()` and `check_custom_label_prepared_isolation()` to `strata_guard.py` (`audit_launch_args`). |
| [Issue #8373](https://github.com/Niko1221/Strata/issues/8373) (False 512K RoPE Warning) | **Fixed in launcher**: stamped `--yarn-orig-ctx 1048576` in `longctx512k` mode; never enable YaRN on native-1M Qwen4. | Applied in `tools/strata_launch_rx7800xt.ps1`. |
| [Issue #8589](https://github.com/Niko1221/Strata/issues/8589), [#8750](https://github.com/Niko1221/Strata/issues/8750), [#8347](https://github.com/Niko1221/Strata/issues/8347), [#8413](https://github.com/Niko1221/Strata/issues/8413) | Avoid Desktop Direct Chat until PR `#8595` merges; keep `--kv-grow` OFF on `256K VRAM-Fast`; defer Loop4-HC v3.0 (`#8347`, 10 GB RAM spike); keep `14.50 GiB` VRAM / `25.50 GiB` RAM caps (`#8413`). | Documented in Windows 11 runbook. |
