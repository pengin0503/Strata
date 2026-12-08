# RX 7800 XT (`gfx1101`) Qwen4-35B-A3B Primary-Source Research Ledger (Rounds 20–22)

- **Date**: 2026-12-08
- **Target Hardware & Stack**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 1,536 VGPR/SIMD32, 64 MiB MALL, 624 GB/s GDDR6) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5 + Windows 11 25H2 (WDDM 3.2, Adrenalin 26.11.2 WHQL, ROCm 10.2.0 / LLVM 24 / hipBLASLt 1.4.1)
- **Upstream Anchor**: `Niko1221/Strata@7f7dda38` (`v0.2.29`)
- **Hard Invariants**:
  - VRAM cap `<= 14.50 GiB` (`14,848 MiB`), Host RAM cap `<= 25.50 GiB` (`26,112 MiB`), strict **0-SSD** (`Pagefile == 0`, `IO Read == 0`)
  - `GPU_MAX_HW_QUEUES` unset (never `1`, `6`, or `16`), `HSA_OVERRIDE_GFX_VERSION` unset
  - `STRATA_HC_Q8=0` (`#8345`), `STRATA_HIP_GRAPH=0`, `STRATA_Q4_GRAPH=0`, **`STRATA_VERIFY_ASYNC_LAUNCH=0`** (ROCm/rocm-systems#17667), **`PAL_DISABLE_SDMA=1`** when `--kv-resident` is active (ROCm/rocm-systems#12571)
  - All new optimizations opt-in default OFF (`ΔKLD = 0.0`); Gold KLD `<= 0.001` vs `base_w9`; electricity rate `31 JPY/kWh`
  - Never touch `engine/src/split/` or `engine/src/inkling2/`

## 1. Round 20 Summary (Kernels, Memory Tiering, Japanese Head, Voice & Drivers)

- **FA/QSA & `ROCm/TheRock#10272`**: Windows ROCm 10.2.0 clang drops unannotated FP16 `__shared__` alignment to 2B (`ds_load_b128` 4–5× regression `65.08 -> 12.98 TFLOPS`); adding `__shared__ __align__(16)` restores `68.46 TFLOPS` (`https://github.com/ROCm/TheRock/issues/10272`). Unlocking `prompt_attn_wmma_halo_kv_kernel` on `gfx1101` (`STRATA_HIP_WMMA_KV=1`, `<= 124 VGPR`, 0 spill, LDS `13.56 KiB`) yields Prefill `+15–45%` (`k8v4`), Split-KV WMMA Decode `+5–14%`.
- **DPP / HC / MMVQ Porting**: Upstream `llama.cpp` `#32215/#32867/#33707` and `ik_llama.cpp` `#3108/#3109` are already largely fused in Strata; real remaining gaps are `hip_dpp.cuh` (`iq_kernels.cu` 27 sites + `qsa_select.cu` 23 sites), `rdna_gr_fused_bf16` for `STRATA_HC_Q8=0` (`-80` launches/tok), and Wave32 short-row MMVQ for `IQ3_XXS` (`+4.5–11.0%` decode).
- **WDDM / SDMA Ring**: Consolidate duplicate `WddmDxgiReclaimTracker` into `strata::core`, fix Windows RAM cap `28160 -> 26112 MiB`, wire `DeviceArena`, and use `PleStagingRing` (4×16–32 MiB pinned) with single-thread HIP submission (`ROCm/rocm-systems#17667`) and top-level `T_POINTER` kernel args (`#12571`).
- **NVFP4 KV & STATETIER**:
  - `NVFP4` KV (`1.41 GiB` @ 256K / `5.62 GiB` @ 1M, `ΔKLD <= 0.0008`, `https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b`, `https://github.com/ggml-org/llama.cpp/issues/33826`): `v_perm_b32` 5 VALU/2 elems, 0 LDS, `G_wave=4` = `82–86 VGPR` (0 spill).
  - `STATETIER` (`https://arxiv.org/html/2612.07603v1`): FP32 running + value-axis INT8 resting (`62.81 -> 18.28 MiB`, ShortConv FP32), `< 0.3 ms` VRAM / `1.0–1.5 ms` RAM restore.
- **Japanese Head & Eval & 0-VRAM Voice**:
  - `executionakata/Qwen4-35B-A3B-ja-kit` + FR-Spec (`https://huggingface.co/papers/2502.14856`): single zero-stripped permuted head (`197,522` active rows, 48Ki/64Ki prefix) saves `-80.2 MiB` VRAM (`397.85 -> 317.60 MiB`), `3.79–5.05×` LM-head (`+5.4–9.9%` e2e), keeping 100% of `6,179` tech tokens.
  - 15-min single-pass composite eval (`RULER-Lite` + `RepoQA-JP-Lite`, `0->64K->256K->1M`, 100 queries + `3×512` KLD = `855 s`).
  - 0-VRAM Voice: `sherpa-onnx` v2.0.3 + `smart-turn-v3.2-cpu.onnx` (`8.68 MB`) + `voicevox_core` v0.17.1 Streaming Talk on Zen 5 C6–C7 (`L12, L14`, `allow_spinning=0`), `~660–740 MiB` RAM / `0 MiB` VRAM, barge-in `~80–110 ms`.
- **Drivers**: Adrenalin **26.11.2 WHQL + ROCm 10.2.0** is current (26.12.1 is Polaris/Vega-only; ROCm 10.3.0 delayed to early 2027).

## 2. Round 21 Summary (`Niko1221/Strata@7f7dda38` Deep Audit)

- **T1 (`#8359`/`#8286` Eager Verify)**: `STRATA_HIP_GRAPH` does not exist upstream; `strata-q4-lite` uses `STRATA_Q4_GRAPH` + `STRATA_Q4_ONE_STREAM`. Removing `!p_->graphs` from `window_ok(N)` (`q4_engine.cu:2316`) + `STRATA_Q4_NOFUSE=1` fixes `#8359` (`KLD = 0.000000`, 0 `hipGraph`).
- **T2 (`STRATA_RDNA23` Unlock)**: `gfx1101` is excluded only by allowlist (`rdna23_opt.hpp:74-99`, `q4_rdna23.cu:66-126`). 3-file patch unlocks RX 7800 XT (`30/60 MP`, `14–18 GiB`, PCI `0x747e`). Safe Win11 flags: `STRATA_RDNA23=1`, `EXACT=1`, `THREADS=8`, `PF_STAGE_MB=64`, `PF_HEADROOM_MB=512`, `NO_PLE_MMAP=1`, `NO_MTP_SUB=1`, `STRATA_MTP_HIP_PRIO=0`.
- **T3 (Open PRs)**: Cherry-pick `fdcc6ff93` (`--strip-unused-embd`, `-1,030.6 MiB` VRAM on MTP `dense.bin`) + `#8281` E2E test; skip `#8397` and `#4859` (`--kv oct3`, `KL=0.01851`).
- **T4 (`GSQ-RCO` Quant Selection)**: Best overall is **`IQ3_XXS`** (`13.07 GiB` GPU, 99.6% BF16 recovery) + `--kv k8v4` + `--kv-resident 32768` + `blk.40` MTP (`576 MiB`) + `STRATA_SPEC_COST=1` (`~14.70 GiB` total, ~100% expert residency at 256K). Skip `IQ3_S`.
- **T5 (`DFlash2`)**: Upstream Strata already ships native HIP DFlash2 (PRs `#7774/#7782/#7797` → `#8211`, `405 MB` Q4_0 pack). `Q8_0` (`411.2 MiB`) fits cleanly with `IQ2_S` (`3.03 GiB` left) but is tight with `IQ3_XXS` (`1.02 GiB` left).
- **T6 (`TheRock#10272` Full Audit)**: 694 `__shared__` sites across 74 files: 203 protected (`qsa_prompt_attn.cu` clean), **406 unaligned `gfx1101` sites**. Tier 0 targets: `rdna_mmvq.cu:294`, `iq_kernels.cu` (`block_q8_1` ×4), `s_gemv.cu` (`s_iq4nl` ×4), `qsa_select.cu:829`, `hip_unsloth_wmma.cu:368,611`.
- **T7 (LLVM 24 Flags)**: Use **`-Xclang -target-feature -Xclang -real-true16`** (`ROCm/TheRock#9990`) + **`-fno-offload-lto`** (`ROCm/llvm-project#4434`) + `-Rpass-analysis=kernel-resource-usage`. Avoid `-mattr` (rejected by `clang++`), `max-ilp` (`-14%`), `max-memory-clause` (`-4.5%`), and HIP `/Zi` (`ld.lld` crash).
- **T8 (`fused_gdn.cu` Layout)**: Head-interleaved `[d_k=128, h_v=32, d_v=128]` (`v` stride-1, `stride_k=4096`); ShortConv is `[8192, 3]` FP32. Value-axis Wave32 kernel fixes `v` per lane and reduces across `k=0..127` (`36–44 VGPR`, 0 spill, NaN/Inf scrub).
- **T9 (`#8413` Memory Guard Reconciliation)**: `STRATA_NO_QWEN4_MEMORY_GUARD=1` (prevents `STRATA_RAM_KEEP_GIB=7` SSD fallback) + `--vram-reserve-mib 1536` + `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB=0` + `--conversation-cache-min-free-mib 7168` (GGUF) / `--ram-reserve-mib 6656` (`.strata`) + `--expert-profile`.
- **T10 (`v0.2.29` Merge Boundary)**: Zone-A 100% conflict-free; `Cargo.toml` unchanged since v0.2.16. Only conflict: `phase0_rx7800xt_desktop_wiring.patch` `run-config-check.mjs` (`d8087782` changed `KNOWN_KEYS` tail). Isolate future voice deps in `app/desktop/src-tauri/rx7800xt-voice/`.

## 3. Round 22 Summary (Kernel Roofline, Guardrails, Telemetry & Coding-Agent Serve Audit)

- **T1 (DFlash2 HIP Audit — `#7774/#7782/#7797 -> #8211`)**:
  - `dflash2.cu` hot FP16 WMMA LDS (`Qs/KV/Ps`, 25.53 KiB) already carries `__shared__ __align__(16)` (TheRock#10272 clean).
  - **Blocker**: `Dflash2Drafter` unconditionally requires `hipGraphCapture`/`hipGraphLaunch` (`dflash2.cpp:952-953, 1420-1447`), so it does **not** run in eager mode under `STRATA_Q4_GRAPH=0` / `STRATA_HIP_GRAPH=0`.
  - `--draft-conf 0.35–0.7` (`window_rule.hpp:81-85`) mitigates Japanese prose acceptance drops via cumulative probability cutoff; keep CJK `draft_vocab.bin` or `STRATA_DF2_HEAD=native`.
- **T2 (Open PRs `#8376 / #8500 / #8214`)**:
  - **`#8500` (CHERRY-PICK for `q4lite --mtp`)**: 2-line fix restoring prefix reuse after `STOP` in MTP window (`0/1035 -> 1018/1037`, `ΔKLD = 0.0`).
  - **`#8376` (SELECTIVE CHERRY-PICK for `q4lite` only)**: Keep `k_grouped<4/8>` (`144 -> 88` VGPRs, `0.000000` KL) & prefill fusions; **drop `qsa_prompt_attn.cu`** (mean KL `0.00161–0.003033` fails Gold `<= 0.001`) and **hold `k_i8_dir<4,2>`** (`232` VGPRs `> 128`).
  - **`#8214` (SKIP)**: Zero speed gain, large `generate.cpp` conflict surface, missing `<thread>` include on Win11, auto-writes temp JSON.
- **T3 (`--kv-resident 32768` / `kv_stream.cu` WDDM Audit)**:
  - QSA 10-layer K8V4 VRAM / Pinned RAM: **64K** `353.2 / 510.0 MiB`, **256K** `643.1 MiB / 1.992 GiB` (`-1.742 GiB` VRAM saved), **1M** `1.760 / 7.969 GiB` (tight against `25.50 GiB` RAM cap with `14.31 GiB` PLE).
  - Decode overhead vs 100% VRAM KV: only **`-1.5% to -3.5%`** steady-state (16× headroom over QSA's 2,048-tok window); net tok/s gain at 256K when freed VRAM increases MoE residency.
  - **CRITICAL DEFAULT EXPOSURE**: `gfx11_extra.hpp:74-79` enables both `STRATA_VERIFY_ASYNC_LAUNCH=1` and `GPU_ENABLE_PAL_SDMA=1` by default on Windows `gfx1101`, arming `ROCm/rocm-systems#17667` and `#12571`. Enforce **`STRATA_VERIFY_ASYNC_LAUNCH=0`** + **`PAL_DISABLE_SDMA=1`**.
- **T4 (`native_mmvq.cu` & `iq_kernels.cu` Roofline Audit)**:
  - On `gfx1101` (1,536 VGPR/SIMD32), `__launch_bounds__(..., 4)` / `MINB=5` (`native_mmvq.cu:1271, 1591, 2206`) is a **complete no-op** (256 VGPRs already yields 6 waves/SIMD). Set `gfx11` 2nd arg to **`8..10`** (`<= 144–192` VGPRs).
  - Zero-KLD surgical wins in `iq_kernels.cu`: widen `get_int_b2` (`7 -> 3` VMEM ops on `IQ3_XXS`) + `__builtin_nontemporal_load` on streaming weights; split `Split<18>::apply` 8-deep serial `dp4a` into `sumi0`/`sumi1` + interleave `row_dot2_sub16` FMAs for VOPD `v_dual_fmac_f32`; extend `iq_sync_lds()` LDS-only barrier to `gfx11`.
- **T5 (GDN 30-Layer Chunked WY Prefill Audit)**:
  - Prefill share (16K / 64K / 256K): MoE ~43–46%, GDN dense proj ~25–28%, GDN recurrence ~8–9%, QSA core `6.1% -> 7.9% -> 13.8%` (1.37 TB $O(L^2)$ `sel_scores` at 256K).
  - Unlocking `q4_gdn_halo.cuh` (`k_halo_gdn_wmma_*_h16`, currently gated to `gfx1151`) cuts 12 live VGPRs (`0 B` spill) and `-59%` GDN DRAM traffic (`+4–6%` total prefill); splitting `gdn_wmma_scan_kernel` to `64` CTAs saturates all 60 CUs (`ΔKLD = 0.0`, `+1.5–2.5%`); enabling 2-pass QSA selection adds `+7–9%` at 256K.
- **T6 (MoE Cache, `s2_expert_grouped.cu` & `strata_tune.py` STRP Bridge)**:
  - Cross-token decode streams `270 MiB` of MoE weights (`4.22×` the 64 MiB MALL) without non-temporal hints; `down_pair_kernel` has 50% lane idle.
  - **CLI Bridge**: Never use `--expert-cache-per-layer` (forces uniform layer quotas and destroys concave-knapsack allocations). Add `write_strp_v1()` (`81,944` B `STRP` v1) to `tools/strata_tune.py` and pass `--expert-profile <path>` with `--expert-cache-per-layer` OFF.
- **T7 (Japanese Quality Fixes — Dec 8, 2026)**:
  - Strata has no generic `--lora` loader (`Niko1221/Strata#2820`).
  - **`executionakata/Qwen4-35B-A3B-ja-kit` v0.4.1 `output-head-ja-cond-a20-q6_k.gguf` solo** (`loop_passes=1`, no CVEC, `top_k <= 64`) is the dual-use winner: `code` KL **`0.00097`**, `agent` KL **`0.00065`**, 0 MiB net VRAM, 0% tok/s loss, 0/5,994 foreign leaks. (Beats `LPFchan v3.1` `KL_general=0.006504` / JA KL `0.0742`; for `llama.cpp`, `utautako` Dec 8 rank-1 LoRA is best.)
- **T8 (Power, Undervolt & Telemetry — Win11 25H2 + Adrenalin 26.11.2)**:
  - **210 W Sweet Spot** (`PL -10%`, `2100 MHz` max GCD, `1060 mV`, VRAM stock 2438 MHz, min fan 35–40%): TG `0% to -1%`, PP `-3% to -5%`, **24.8–25.1 JPY / 1M tok** @ 73 tok/s (`-20%` vs 263 W's 31.0 JPY), `T_mem` 74–82°C. **180 W Eco** for overnight batches (`22.1 JPY`).
  - **Telemetry**: HWiNFO64 free edition shuts off Shared Memory after 12h. Use **AMD ADLX Rust FFI** (`amdadlx64.dll` `GetCurrentGPUMetrics`, `IADLXGPUMetrics` + `IADLXGPUMetrics1`) + **DXGI** (`IDXGIAdapter3::QueryVideoMemoryInfo`) at 1 Hz active / paused idle (zero Admin, zero idle GPU wake).
- **T9 (`terminal/serve/` Coding Agent API Audit)**:
  - PR #24's `terminal/serve/agent_harness.py` is currently unwired.
  - Upstream gaps on Qwen4: `effort_end` bypassed (`server.py:5942-5943`), 85% auto-compaction flips `enable_thinking=False` and busts 223K KV cache (`server.py:9249-9255`), `frozenset` tool-order reshuffling (`frontend.py:584-606`), partial tool-call deltas streamed before `finish=="length"`, and HTTP/1.0 + no `TCP_NODELAY` + per-token `wfile.flush()`.
- **T10 (ROCm 10.2.0 Windows `hipBLASLt` vs `rocBLAS` vs `wmma_gemm.cu`)**:
  - ROCm 10.2.0 ships `hipBLASLt 1.4.1` (`Kernels.so-000-gfx1101.hsaco`), but explicit tuning tables regress prefill **-25%** (`Strata#6378`), and `STRATA_WMMA_GEMM=1` is **2.45–2.6× slower** (`Strata#3861`).
  - Keep `STRATA_HIPBLASLT_TUNING` unset and `STRATA_WMMA_GEMM=0`; crossover is `M=1..16` (custom MMVQ / `moe_fused_iq.cu`) vs `M >= 64` (default `hipBLASLt` / `rocBLAS`, 32 MiB workspace). Only bypass via `STRATA_HIPBLASLT=0` if WDDM `hipModuleLoad` / HIP 719 (`Strata#1709/#3555`) occurs.
