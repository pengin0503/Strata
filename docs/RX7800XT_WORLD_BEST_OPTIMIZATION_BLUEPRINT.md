# RX 7800 XT (`gfx1101`) World-Best Optimization Blueprint (Consolidated Master — Batch A → B → C)

> **Master Implementation & Architecture Blueprint** (`pengin0503/Strata`, branch `docs/reorganize-rx7800xt-blueprint` / PR #24 → `rx7800xt-opt`, **Qwen4-35B-A3B exclusive focus**)
> **Target Environment:** Windows 11 25H2 (WDDM 3.2) · ROCm 10.2.0 (LLVM 24, HIP 7.17.0, hipBLASLt 1.5.0) · AMD Radeon RX 7800 XT 16 GB (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL, 624 GB/s peak / ~510 GB/s sustained, 37.3 TFLOPS FP16/FP32 VALU, **74.6 TFLOPS FP16 WMMA**, 212W PPT) · AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) · 32 GB DDR5-5600 · HWiNFO64 telemetry (`31 JPY/kWh`).
> **Baseline (`SC117 GSQ-RCO IQ3_XXS + PLE Q5_1`, `8,768 slots`, `14,848 MiB` cap):** `ja` **`126.42 tok/s`** (no LoRA) / **`109.73 tok/s`** (GPU LoRA) · `code` **`161.03 tok/s`** · `p16k` **`3,904.19 tok/s`** · Cold startup **`14.63 s`**.
> **Post-Optimization Targets (Roofline-Verified, 212W PPT):** Batch A alone: `ja` **`146–162 tok/s`**, `code` **`195–218 tok/s`**, `p16k` **`4,760–5,380 tok/s`**, startup **`2.45–3.20 s`** · Full Batch A+B+C: `ja` **`185–215 tok/s`** (ceiling `363`) · `code` **`235–275 tok/s`** (ceiling `467`) · `p16k` **`5,500–6,400 tok/s`** (212W WMMA ceiling `11,762`).
> **Hard Invariants:** VRAM cap `14.50 GiB` (`14,848 MiB`) · Host RAM cap `25.50 GiB` (`26,112 MiB`) · strict **0-SSD** (`Pagefile/Swap == 0`) · `STRATA_HIP_GRAPH=0` · `GPU_MAX_HW_QUEUES` unset · `HSA_OVERRIDE_GFX_VERSION` unset · all new optimizations opt-in default OFF · KLD gates vs `base_w9` (Gold `<= 0.001`, Silver `<= 0.004–0.005`) · preserve `engine/src/split/` · never re-test confirmed dead ends in `docs/RX7800XT_MEASURED_LEDGER.md`.

---

## 0. Master Precedence Rules, Negative Ablations & Unified 32K–1M Memory Budget

### 0.1 Conflict-Free Exclusion & Precedence Matrix
1. **Upstream `#8089` First (`STRATA_KV_FP8=1` HIP Spill Bug):** Strip/isolate `add_compile_definitions(STRATA_KV_FP8=1)` on HIP `q4_lite` *before* profiling QSA attention — it blows up `attn_chunk_kernel<1|3, LANE_CELL=true>` from 109 → 256 VGPR / **571 spills** (**-24–28% decode + 490–690 MiB invisible scratch VRAM**; [Niko1221/Strata#8089](https://github.com/Niko1221/Strata/issues/8089)).
2. **MoE Decode (`iq_kernels.cu`):** Fix `iq_kernels.cu:7615` (`bool is_decode = false`) first → use `STRATA_EXP_MODE_DEC=7` as interim champ vs `e3d06977` fix + True `mode 8` (mutually exclusive A/B). **Never re-enable `STRATA_QWEN4_SUBWARP=1`.**
3. **Dense & LM Head (`gfx11_extra.hpp` + `#8604`):** Cherry-pick [#8604](https://github.com/Niko1221/Strata/pull/8604) (`STRATA_Q8_INPLACE=1` on HIP = **0 MiB extra VRAM** + `STRATA_Q8_PACKED_BUDGET_MIB`) and set `STRATA_Q6_PACKED=0` + `STRATA_Q8_PACKED=0` as mandatory prerequisite for `HEAD_W32`/`Q6K_V2`, `Q8_WAVE`, `mmvq2`, and `+793.6 MiB` VRAM recovery.
4. **LoRA / JA Quality:** **0.00 ms offline merge** (`tools/merge_lmhead_lora_to_gguf.py` or `ja-kit cond_a20` / `NoZhLeak`) supersedes runtime GPU LoRA for daily use; keep in-graph `<= 24 VGPR` GPU LoRA (B5) only for dynamic LoRA swapping.
5. **4-Stream HC (`fused_gr.cu` / `rdna3_monomoe_contract.hpp`):** Strict order: `SelfResetParityCounter` L0/L1 TDR fix → `HC_PERSIST` (56-CTA) → `STRATA_QFUSE` (`q8_cnt` zero-init) → `STRATA_HC_REQ8` (W8A32 in `fused_gr.cu`, `STRATA_GR_RDNA=0`, L0–1/L38–39/MTP BF16). Gate `STRATA_PF_HC_FUSE=1` strictly to prefill (`T >= 64`).
6. **KV / QSA:** `Octave K3V4` / `Block-GTQ` (`n_kv_heads=2`) and `STRATA_KV_V_TQ4` share the V4 slot (unify one). Keep `STRATA_COLD_DYNAMIC_TOPK=0` whenever residency `>= 88%`; enable adaptive routing (B9) only when `< 88%` with `STRATA_ROUTE_TAIL_SKIP=0`.
7. **Speculative Decoding:** `MTP --spec 3` (`Q4_0` + `draft_vocab_ja_code.bin` + `EVICT` + `index_share_for_mtp_iteration`) vs `DFlash-2` (`#8605`) are mutually exclusive. **`ja` stays MTP** (`T=2` JA-think, `T=3` JA-answer); `code` uses `T=4..5` (`T=6` w/ SAM) or `DFlash-2` only if `--spec 6 + EM7 + AL >= 3.44`. Phase-gate `STRATA_SPEC_PROB=1 --coupled-draft` to Answer-only (`temp=0.6`, OFF in `<think>`).
8. **Thinking / Serve / Control Vector:** Strict rollout: `DecodePhaseTracker` + `Pareto-v1` → `ThinkingBudget` + `--serve`/`BSlot` cache safety → EN/Symbolic `SoT` → `Control Vector` (calibrated *post-SoT*, `KL_tok <= 0.08`).
9. **Codebase Split & Hardware Isolation:** Maintain **85% GGUF (`strata.exe`) / 15% `q4lite`** (avoid `.strata` Balanced on Win HIP per [#8136](https://github.com/Niko1221/Strata/issues/8136)). Run `Batch-HW` clock/UV/FCLK tuning strictly *after* freezing kernel PRs.

### 0.2 Verified Negative Ablations (Do Not Port / Do Not Re-Test)
- **No `global_load_lds` / direct-to-LDS DMA on `gfx1101`:** RDNA 3 lacks it; loader-wave warp specialization regressed RDNA 3 quantized matmul by **+37%**.
- **No `__builtin_nontemporal_load` (`slc=1`) on shared MMVQ weights or `STRATA_L2_PF=2` (`volatile`):** Regressed `IQ3_XXS` `tg128` **-10% to -13%** ([nocthoughts.com](https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html)); `STRATA_L2_PF=2` failed KLD (`0.006608`).
- **No `-mcumode` on memory-bound decode GEMV (`+6%` regression):** Compile WMMA prefill TUs only.
- **No Gate+Up MMVQ fusion above `B=1`:** `FUSE_MAX_NCOLS=8` blew VGPR `101 → 175` (**-30–37%**).
- **No signed `sdot8` clamping or per-block `udot8` in MMVQ/MMQ:** Restrict lossless `v_dot8_u32_u4` strictly to O(1)-prologue FlashAttention.
- **No reversed `SSM_CONV` summation order:** Breaks Gold KLD (`0.001784` vs `0.000000`).
- **No `STRATA_KV_FP8=1` on HIP `q4_lite` (`#8089`), no `STRATA_Q4_D_WIN=0 + STRATA_Q4_TC_MIN_N=8` (`#8513` fault), no `STRATA_ADAPT_OVERLAP=1` without sliced `hipHostRegister` (`#5738` TDR 4101).**
- **No SW-emulated MXFP4/NVFP4 (`#8454` UE8M0 KL `0.744`), QuIP#/E8P/AQLM, or closed Gyro `TQ2_T` on `gfx1101`.**
- **No `Q2 → IQ3` draft, LayerSkip (`0.22–0.52×`), lossy `S²-MoE` reuse-gating (`KL=0.026`), or `PSR` on 35B-A3B.**
- **No uniform 3-bit K quantization without RoPE-64 protection** (MRCR drops `45.8% → 31.2%`).
- **No CPU-driven ReBAR WC writes for bulk `1.3 MiB` experts** (`<64 KB` metadata/return vectors only).
- **No `--resident-experts` on `IQ3_XXS` (`13.07 GiB` fits 100% in `14.50 GiB` VRAM):** Strictly harmful when `>= 90%` fits in VRAM.
- **No `Looped Qwen4-35B-A3B` v1.0 in daily/agent use:** Multi-seed audit (`n=454` LCB `+0.80 pp`, `n=1,066` `p=1.000`, AIME `-3.33 pp`) + `+80%` pass-isolated KV/GDN tax + `-35–43%` decode = **`~0.71×` Solved Tasks/min**. Hold until v2 proves `>= +10 pp` or `>= 35%` token cut at `T=2`.

### 0.3 Unified 32K–1M VRAM & Host RAM Simulator (`14,848 MiB` VRAM / `25.50 GiB` RAM, Strict 0-SSD)
Combining **WDDM double-deduction fix**, **`Q6/Q8_PACKED=0` / `#8604`**, **`draft_vocab_ja_code`**, and **RoPE-64 `Block-GTQ 3.5b` / `Octave K3V4` + `NOSI` (`256 MiB` hot KV) + `LeanSparse` (4-bit VRAM indexer + ping-pong prefill) + `STATETIER` (32 INT8 GDN ckpts = `0.51 GiB` RAM)**:

| Context | Mode | VRAM Total (`<= 14.50 GiB`) | Host RAM (`PLE Q5_1`, `<= 25.50 GiB`) | Est. Decode Speed | 0-SSD Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **32K–96K** | 4-Fix All-VRAM (`k8v4`) | `13.6–14.0 GiB` (**100% experts**) | `16.8 GiB` | `160–240+ tok/s` | **PASS** |
| **256K** | 4-Fix VRAM-Fast (`Octave K3V4`) | `14.50 GiB` (`92–100%` experts) | `15.5–16.0 GiB` | `155–215 tok/s` | **PASS** |
| **256K** | `NOSI` + `LeanSparse` + `STATETIER` (`k8v4`) | **`13.97 GiB`** (**100% experts**) | `19.46 GiB` (`18.52` w/ `Block-GTQ`) | **~175 tok/s** | **PASS** |
| **512K** | `NOSI` + `LeanSparse` + `STATETIER` (`k8v4`) | **`14.01 GiB`** (**100% experts**) | `21.64 GiB` (`19.77` w/ `Block-GTQ`) | **~133–154 tok/s** | **PASS** |
| **940K** | `NOSI` + `LeanSparse` + `STATETIER` (`k8v4`) | **`14.08 GiB`** (**100% experts**) | `25.50 GiB` *(ceiling)* | **~108 tok/s** | **PASS (Max `k8v4`)** |
| **1M (1,048K)** | `NOSI` + `LeanSparse` + `STATETIER` (**`Block-GTQ 3.5b`**) | **`14.09 GiB`** (**100% experts**) | **`22.28 GiB`** *(3.22 GiB margin)* | **~102–115 tok/s** | **PASS (Gold KLD)** |

*(Note: `k8v4` + `PLE Q5_1` at 1M hits `26.03 GiB > 25.50 GiB` — swap cliff! Use `Block-GTQ 3.5b` to keep `PLE Q5_1` untouched and stay `3.22 GiB` under cap; at 1M, the `O(N)` QSA indexer scan `~3.5 ms/tok` is the primary `>100 tok/s` bottleneck.)*

### 0.4 Phase 0 Measurement-First & Master Observability Matrix (Win11 25H2 / RX 7800 XT / 9700X) *(Round 10)*
Real-hardware measurement on Windows 11 25H2 (`gfx1101` + 9700X) classifies all 15 Blueprint metrics into **6 `[A]` Measurable Today**, **3 `[B]` External Win11 Tool**, and **6 `[C]` Blind Spots** requiring minimal Phase 0 opt-in hooks (`<0.5%` overhead, default OFF, `ΔKLD = 0.0`) *before* Batch A implementation:

| Metric | Status | Win11 Measurement Path / Phase 0 Minimal Hook | Key Win11 / Hardware Caveat |
| :--- | :--- | :--- | :--- |
| **WDDM Dedicated/Shared VRAM** | **[A] Today** | `IDXGIAdapter3::QueryVideoMemoryInfo` ([MS Learn](https://learn.microsoft.com/en-us/windows/win32/api/dxgi1_4/nf-dxgi1_4-idxgiadapter3-queryvideomemoryinfo)) + PDH `\GPU Process Memory` | 1 Hz PDH misses transient `VidMmEvict` → use `wpr -start GPU` ETW (`DxgKrnl`) & post-256K-warmup `DXGI` diff (`>200 MiB` = `#8089` scratch) |
| **0-SSD / Pagefile / Large Pages** | **[A] Today** | `tools/zero_spill_audit.ps1`, PDH `\Paging File(_Total)\% Usage == 0`, `\Memory\Page Reads/Writes/sec == 0`, `QueryWorkingSetEx` (`LargePage==1`) | File-backed `mmap` faults bypass Pagefile → also assert `\Process(strata)\IO Read Bytes/sec == 0` & `\LogicalDisk(K:)\Disk Read Bytes/sec == 0` |
| **Power / `T_mem` / `JPY/1M tok`** | **[A] Today** | `tools/win11_hwinfo_telemetry.py` + HWiNFO64 CSV Logging (`TBP`, `T_mem`, `Hot Spot`, `CPU Package`, `FCLK/UCLK/MCLK`) | **HWiNFO64 Free cuts off `HWiNFO_SENS_SM2` after 12h** ([TechPowerUp](https://www.techpowerup.com/355134/hwinfo-can-now-serve-sensor-readings-to-phones-and-tablets-over-your-network)) → use CSV Logging or `VSB` registry; assert `now - poll_time < 5 s` |
| **`base_w9` KLD Gate** | **[A] Today** *(1-pos)* | `tools/verify_kld_gate.py`, `tools/agy_kld_gate_ledger.py` + `STRATA_DUMP_FIRST_LOGITS` (`--pipeline-windows 0`) | **`#6945` bug:** `--dump-logits` skips `--native` IQ packs → add ~30-LOC teacher-forced dump for 1-pass `p99.9` (`N>=1,000`); lock `STRATA_IQ_MT_MIN=1 --prompt-cache 0 --adapt-swaps 0 --pcie-frac 0` |
| **JA Quality & Needle (128K–1M)** | **[A] Today** | `tools/quality_gate_runner.py`, `tools/task_quality_harness.py`, `tools/verify/verify_qwen4_suites.py`, `tools/needle_bench.py` | Use binary power-of-2 contexts (`131072/262144/524288`) + `>=256`-tok free-gen repetition check (`#1188`); score JA leaks on `message.content` only |
| **E2E Turn / TTFT / Multi-Turn** | **[A] Today** | `tools/ttft_harness_rx7800xt.py`, `tools/bench_multiturn_20t.py` | Pre-TTFT hops & UI lag blind → add `W3C Server-Timing`, `STRATA_TRACE_JSONL` (`nagle_suspect` `>15 ms`, `cache_bust_reason`), `store.ts` `ui_ttft_ms` |
| **GPU Kernel ms & `~1.71 ms` Tail** | **[B] Win11 Tool** | **RGP CLI**: `RadeonDeveloperServiceCLI.exe --port 27300` + `RadeonDeveloperPanelCLI.exe --mode rgp -a dispatch:5000:1600` ([RGP](https://gpuopen.com/manuals/rgp_manual/), [RDP CLI](https://gpuopen.com/manuals/rdp_manual/radeon_developer_panel_cli/)) | Never time with `STRATA_VERIFY_PROFILE=1` (WDDM PAL distortion); add `STRATA_TAIL_PROFILE=1` (8 deferred `hipEventRecord`/round + `WDDM_bubble_ms`) & `STRATA_LAUNCH_STATS=1` |
| **Static ISA / VGPR / Spills** | **[B] Win11 Tool** | `llvm-readelf --notes <hsaco>` (`NT_AMDGPU_METADATA` YAML) + `llvm-objdump -d --mcpu=gfx1101` ([LLVM AMDGPU](https://llvm.org/docs/AMDGPUUsage.html)) → `tools/check_hip_gfx1101_spills.py` | `rocprofv3 --pmc` is Linux-only ([ROCm 10.2.0](https://rocm.docs.amd.com/en/latest/about/release-notes.html)); LLVM 24 lacks `--amdgpu-kernel-metadata`; extract per-TU `*.cu.obj` `.hip_fatbin`; pass `-Rpass-analysis=kernel-resource-usage` via `CMAKE_CXX_FLAGS` |
| **SDMA MB/s & Zen 5 Bus** | **[B] Win11 Tool** | 64–256 MiB pinned `hipMemcpyAsync` canary (`>=6,000 MB/s`) + `engtype_Copy` + `AMDuProfCLI.exe collect --config memory` (Core/L3/IBS) | **`AMDuProfPcm -m umc,io` is EPYC-only** ([uProf 6.0](https://docs.amd.com/r/en-US/57368-uProf-user-guide/4.5.-AMDuProfPcm-Command-Line-Options)) → measure UMC contention causally via `sdma_inflight`-tagged `QPC` delta |
| **Per-Layer MoE Hit & PLE ms** | **[C] Blind Spot** | **`STRATA_MOE_TRACE=1`** (`<0.15%`): `120 KiB` `hits/misses/score_sum[40][256]` in `expert_source.cpp` + `QPC` Layer-2 PLE / AVX-512 brackets | Required before B8/B9 (`Fate` prefetch, `<88%` adaptive routing, Layer 0–2 SDMA blackout validation) |
| **MTP Per-Pos / SAM / EVICT** | **[C] Blind Spot** | **`--telemetry-spec` / `--telemetry-jsonl` / `--profile-verify-lut`** (`DONE`/`BDONE EXT`): `draft[0..5]`, `verify_k_ms[1..6]`, `gdn_rollback_ms`, `sam_accepted` | `BDONE` currently omits cache/spec stats ([Niko1221/Strata#4724](https://github.com/Niko1221/Strata/issues/4724)) |
| **Think vs. Answer Split** | **[C] Blind Spot** | Fix **`server_parts/core.py:393`** (`decode_tok_s`, `think_tok_s`, `answer_tok_s`, `effective_answer_tok_s`, `ttfa_ms`) | Currently `<think>` contaminates `answer_tok_s`, hiding real user-visible throughput |
| **QSA Indexer ms & Block Churn** | **[C] Blind Spot** | **`STRATA_PROF_BREAKDOWN=1`** (batched `hipEventRecord`) + **`STRATA_PROF_QSA_CHURN=1`** (`20 KiB/step` `prev_blocks` diff + `256 MiB` shadow-LRU) | Required to validate `<20%` NOSI churn assumption and 1M `O(N)` indexer bottleneck before B7 |
| **Prefix-Cache Hit / LCP / Miss** | **[C] Blind Spot** | Fix Anthropic `cache_creation_input_tokens` ([Niko1221/Strata#2289](https://github.com/Niko1221/Strata/issues/2289) / `#1013`) + `/metrics` `prefix_lcp_tokens`, `prefix_miss_reason`, `STRATA_PROF_GDN_CKPT=1` | Required before C2/C4 multi-turn coding-agent cache optimization |
| **GDDR6 Silent ECC & Wall AC** | **[C] HW Limit** | 3-layer ECC proxy (`>5%/10%` decode drift @ flat `2580 MHz` + hot-soak `base_w9` `ΔKLD<=0.001` + `memtest_vulkan` + `WHEA-Logger` `17,18,19,47` / `Display` `4101`) + 1-time 2-pt AC wattmeter (`~1,500–2,500 JPY`) | Consumer RX 7800 XT does not expose GDDR6 ECC retry counters; non-ECC DDR5 validated via TestMem5/Karhu + WHEA teardown check |

- **Phase 0 Execution Order (1–2 Days, Zero Risk, Default OFF):** (1) `tools/check_hip_gfx1101_spills.py` + RGP CLI baseline capture + HWiNFO64 CSV switch; (2) `server_parts/core.py:393` Think/Answer split + `#1013` prefix metrics + `STRATA_TAIL_PROFILE=1` / `STRATA_LAUNCH_STATS=1`; (3) `STRATA_MOE_TRACE=1` + `--telemetry-spec` + `STRATA_PROF_BREAKDOWN/QSA_CHURN=1` + ~30-LOC `#6945` `--native` multi-position logit dump + `W3C Server-Timing` / `STRATA_TRACE_JSONL`.

---

## Batch A — Immediate Foundation, Upstream Cherry-Picks & Zero-Risk Wins (`ΔKLD = 0.0`, Wave 1–2)

### A1. CMake / ROCm 10.2.0 Build, Upstream `#8089` Strip, Clang LDS-Wait & Fatbin Scratch Audit
- **Must-Fix `#8089`:** Strip/isolate `STRATA_KV_FP8=1` in `engine/cmake/strata_geometry.cmake` on HIP `q4_lite` (`attn_chunk_kernel<1|3, true>`: 256 VGPR / 571 spills → **109 VGPR / 0 spills**, **+24–28% decode**, **-490–690 MiB VRAM**; verify via `llvm-readelf --notes`).
- **Silent Flag-Drop Bugs:** `SHELL:` wrapper for `-mllvm` (`engine/cmake/hip_backend.cmake:159-163`) and `-Xarch_host` (`engine/CMakeLists.txt:65`); link `strata_hip_runtime` into `strata_pf_own` (`engine/cmake/backends/hip.cmake:38-42`).
- **ROCm 10.2.0 Compiler Safety:** Audit FP16/BF16 prompt kernels for elided `s_waitcnt lgkmcnt(0)` before `s_barrier` ([Avalon#93](https://github.com/freriadoc/Avalon/issues/93)); audit `.hip_fatbin` for `Scratch_Size > 0` and replace `abort()`/`NO_DEVICE_CODE` with `__builtin_trap()` (**-200–700 MiB VRAM**).
- **Preset & Occupancy:** `STRATA_HIP_NO_OFFLOAD_LTO=ON`, `-DSTRATA_HOST_ZEN5=ON`, `-mno-wavefrontsize64`, `--offload-arch=gfx1101`, `--offload-compress`, `-amdgpu-unroll-threshold-local=600`, `-amdgpu-use-aa-in-codegen=true`, **`-mcumode` on WMMA prefill TUs only**, `CMAKE_JOB_POOLS` (`6–8` compile / `1` link), stub `dense_i8_tc.cu`, `STRATA_VERIFY_MAX_T`, `STRATA_LAUNCH_BOUNDS_CU(MAX_T, MIN_B_CU)`, fix `q8_wave32_kernel` 144–288 VGPR spill (`native_mmvq.cu:3708`).

### A2. WDDM DXGI Double-Deduction Fix, RHAC + Nonuniform Pinning, Upstream Stability & Single-Stream Discipline
- **WDDM Double-Deduction (`expert_cache.cpp:749`, `device.cu:296-319`):** `query_wddm_effective_usage()` recovers **0.8–1.2 GiB** (85.6% → 91–94% residency); wire `DeviceArena` (`device.cu:432-464`) into `WddmDxgiReclaimTracker::for_device(ordinal)`; fix `expert_cache.cpp:1033`; lower `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB` `768 → 384–512`.
- **75–80% Static Nonuniform Pin + 20–25% Dynamic RHAC (`MoE-CORE`, `ΔKLD=0.0`):** Blend 50% Code / 35% JA / 15% Tool profile with donor→trough layer reallocation + router-score-weighted decay (`score × decay_freq`) + **`>= 3` MTP verify step admission hysteresis** (`>= 1.25×` margin). Pushes hit rate **91–94% → 96–98%** (**+5–10% decode**).
- **Upstream Stability Cherry-Picks:** `a97fe55c` (dynamic MTP VRAM reserve), `ecd2427a` (clean serve exit), [#7884](https://github.com/Niko1221/Strata/issues/7884) (HIP VMM elastic KV >16K fix), [#5738](https://github.com/Niko1221/Strata/issues/5738) (`STRATA_ADAPT_OVERLAP=0` guard), [#8617](https://github.com/Niko1221/Strata/pull/8617) (`STRATA_Q4_TEXT_BATCH=1`), [#7807](https://github.com/Niko1221/Strata/pull/7807) (zero-copy `attn_qkv_gate` Q8_0 split).
- **Single-Stream Eager Discipline:** Single `hipStreamNonBlocking` stream, zero idle side-stream `hipStreamWaitEvent` (`+10–17 µs/kernel` in [TheRock#9297](https://github.com/ROCm/TheRock/issues/9297)), zero mid-round syncs, `HIP_FORCE_DEV_KERNARG=1`, A/B `HIP_HIDDEN_FREE_MEM=1536` ([#16035](https://github.com/ROCm/rocm-systems/issues/16035)) & `PAL_PREPINNED_MEMORY_SIZE=256..512`.

### A3. Dense MMVQ (`#8604` `STRATA_Q8_INPLACE` + `PACKED=0`), `hipBLASLt 1.5.0` Cache & Dormant Flags
- **Zero-VRAM Q8_0 + `PACKED=0` (`gfx11_extra.hpp:56-57` + [#8604](https://github.com/Niko1221/Strata/pull/8604)):** Cherry-pick `#8604` (`STRATA_Q8_INPLACE=1` on HIP + `STRATA_Q8_PACKED_BUDGET_MIB`), test `STRATA_Q8_PACKED=0 STRATA_Q8_WAVE=1` + `STRATA_Q6_PACKED=0 STRATA_RDNA_Q6K_V2=1` / `HEAD_W32=1` (**+550 MiB–1.0 GiB VRAM freed**), fix `STRATA_RDNA_KQ_ALL` (`rdna_mmvq.cu:710`).
- **`hipBLASLt 1.5.0` Offline Cache:** Capture `K=2048, N∈{512,640,1024,2048,248320}` via `HIPBLASLT_LOG_MASK=32`, tune with `hipblaslt-bench.exe` (**Windows: `--use_gpu_timer` OFF**, workspace cap `32 MiB`, `TENSILE_SOLUTION_SELECTION_METHOD=2` + `TENSILE_PERSISTENT_DYNAMIC_GRID=5`), replay via `HIPBLASLT_TUNING_MODE=cache` (**+3–12% prefill & LM-head, +2–6% decode `T=2..8`**). Route `M >= 64` `fp16→fp32` prefill to `hipBLASLt` FP16-out + widen (**up to 2.3×**).
- **Dormant Bit-Exact A/B:** `STRATA_VERIFY_DEVICE_HITS=1`, `STRATA_DF_PLE=1`, `STRATA_ATTN_RDNA3_DPP=1` + `MERGE_V2=1`, `STRATA_SCORES_THREAD/DX=1`, `STRATA_TOPK_MULTI/SAMPLE=1`, `STRATA_KV_V_TQ4=1`, `STRATA_L2_PF=3`.

### A4. `p16k` Bimodal Stall, `STRATA_EXP_MODE_DEC=7` `is_decode` & Prefill Phase-Gating
- **Strict Decode/Prefill Gating:** Fix `iq_kernels.cu:7615` (`bool is_decode = false` — recovers `3,566 → 4,092+ tok/s` `p16k`); gate `STRATA_PF_HC_FUSE=1` (**+28.6% `p16k`**, `854 ms` bucket!) strictly to `T >= 64`; auto-gate `STRATA_PF_KQ_OCC=1` (`#8280`) to `chunk >= 16384`.
- **4 `p16k` Stall Fixes:** `fill_slot_queued` (`expert_cache.cpp:1103`) pinned staging ring + non-blocking stream; `Prefill::release_transient()` (`prefill.cpp:6636, 7601`); post-prefill `adapt()` cooldown (`generate.cpp:646, 24213`); keep `STRATA_MTP_HIP_PRIO=0`.

### A5. Step 17 → PR #20 `+1.6–2.7 ms` Regression Fix (`e3d06977`) & `~1.71 ms` Tail Audit
- Restore compile-time `LDS_NT` / split `qwen4_subwarp` out of `native_gu_fused_kernel<TG>` (`iq_kernels.cu:6973-7075`) & `native_down_lds_kernel<TD>` (`6693-6785`) (target **`ja 126.42 → 142–145`**, **`code 161.03 → 180+`**); resolve `~1.71 ms` tail (`post(39) + output_hc + lm_head`, post-sync LoRA/sample, `launch_o` gap, `ms_host`/`ms_commit`).

### A6. 0.00 ms Offline `lm_head` LoRA Merge & 0%-Slowdown JA Quality Recipe *(Restored `86114ca7` + Sec 8.8)*
- `tools/merge_lmhead_lora_to_gguf.py` (`4096`-row streaming, `<150 MiB` RAM, `2–5 s` on 9700X, `Q8_0` 515.32 MiB or `Q6_K` 397.85 MiB freeing `-135 MiB`, `--mask-mode nozhleak_28428` post-merge) eliminates Head Skew (+18 rounds/256 tok = ~85–90% of `-13.2%` LoRA penalty). Daily JA config: `--native-head-gguf output-head-ja-q8_0.gguf` (code) / `output-head-ja-cond-a20-q6_k.gguf` (chat, no CVEC) + `temp=0.7, top_p=0.80, top_k=20, min_p=0.05`.

### A7. MTP `FR-Spec` 48K–64K + `index_share_for_mtp_iteration` + Phase-Aware `EVICT` Depth + `SAM` Cascade
- **48K–64K `draft_vocab_ja_code.bin` (`#8282` / `FR-Spec`):** Drops 3-step Draft Head GEMV **`3.24 ms → 0.33–0.44 ms`** (`-1.0 GB/step`, `-88–121 MiB` VRAM, **+18–25% decode**).
- **vLLM Day-0 `index_share_for_mtp_iteration` *(Round 9)*:** Reuse draft step 1's QSA indexer selection in-place for MTP steps 2–3 (+5–10% decode, `ΔKLD=0.0`).
- **Phase-Aware MTP Depth + `EVICT` LUT (`<2 µs` CPU, `ΔKLD=0.0`):** `JA <think>` (`temp=0.9`) → **`T=2` (`d=1`)**; `JA Answer` (`0.6`) → **`T=3` (`d=2`)**; `Code <think>` → **`T=4` (`d=3`)**; `Code Answer/JSON` → **`T=4..5`** (`T=6` w/ CPU `SAM-Decoding` + `--draft-hybrid-agree N` + decoupled 8/16-row verify = **+25–60% on file edits/rework**). Phase-gate `STRATA_SPEC_PROB=1 --coupled-draft` to Answer-only (`+18.8%` non-thinking `code`). Wire `STRATA_MTP_WINDOW=2048/4096` + `skip_tail_sync`.

### A8. Real Zen 5 CPU Pool (`pool.cpp`) & Win11 Cold Startup (`14.63 s → 2.45–3.20 s`)
- Production `pool.cpp` + `iq_avx512.cpp`: `STRATA_HOST_CORE=last` (reserve Core 0 for WDDM, pin workers to physical cores 1–7), `THREAD_PRIORITY_ABOVE_NORMAL` + EcoQoS off (`SetProcessInformation`), `STRATA_ZEN5_FAST_POOL=1` (`ADAPTIVE_SPIN=0`), remove `wait_parked("after")`, `done_.fetch_add` batch, `STRATA_IQ3XXS_TIER1_FAST=1` + `STRATA_KQ512_MIN=1`, `MEM_LARGE_PAGES` (`expert_source.cpp:4520`).
- Win11 `<3s` Startup: `STRATA_GGUF_HEADER_CACHE_DISK=1` + `STRATA_SKIP_LOAD_HASH=1`, `STRATA_WIN32_ASYNC_IO=1` (IOCP QD=24–64 + 32–128 MiB staging ring), `STRATA_WIN32_LARGEPAGE_PREFAULT=1` + `STRATA_WIN32_PVM_BLOB=1`, `STRATA_LAZY_COLD_EXPERTS=1`.

### A9. Win11 25H2 / ROCm 10.2.0 Baseline & Zero-Drift `AGY-FULL-SUITE-WIN11.ps1` *(Enhanced Round 9)*
- **OS/BIOS:** HAGS OFF (`HwSchMode=1`), TDR `TdrLevel=3` + 60s, ReBAR ON, VBS/HVCI OFF for benching, iGPU display (`OverlayMinFPS=0`), ASPM/ULPS off, 1 ms timer, `tools/strata_win11_os_tune.ps1`, fix `rx7800xt_os_mem_guard.hpp` (`26,112 MiB`). **SDMA Degradation:** force-kill halves `pre-filled` → **full PC reboot required**.
- **Zero-Drift Harness:** Direct `Global\HWiNFO_SENS_SM2` polling (500–1000 ms), EcoQoS clear, PDH pre-flight (`<64 MiB` non-Strata VRAM), live abort (`Dedicated > 14.50 GiB`, `Shared > 32 MiB`, `Pagefile > 0`, `T_mem >= 92°C` 10s / `96°C` inst, `T_hotspot >= 96°C` 10s, `Delta >= 32°C` 30s, `Decode drift > 10%` 60s), Stage 3 SDMA canary (`>= 6,000 MB/s`), 3-min thermal pre-soak, **interleaved ABABAB (`N=7`, drop pair 1, 20% trimmed median + 10k bootstrap 95% CI > 1.005)**, peak-hot-soak `base_w9` KLD JSON gate (`Mean <= 0.001`, `p99.9 <= 0.15`, `top1 >= 0.995`), and WHEA ID 19 / TDR ID 4101 event-log sweep.

### A10. Batch A Wave-1 Zero-Conflict 10-Subagent Execution Plan *(Round 9)*
- **3-Phase Lockstep on PR #24 (`engine/src/split/` & `ink_*` read-only):**
  - **P0 (SA-10):** Commit shared read-only flag header `engine/src/config/strata_batch_a_flags.h` (all flags default `0` / `ΔKLD == 0.0`).
  - **P1 (SA-01..SA-09 in parallel, disjoint files):** SA-01 (`A1`), SA-02 (`A2`), SA-03 (`A3`), SA-04 (`A4`), SA-05 (`A5`), SA-06 (`A6`), SA-07 (`A7`), SA-08 (`A8`), SA-09 (`A9`).
  - **P2 (SA-10 sequential attribution merge):** `A9 → A1 → A2 → A5 → A4 → A3 → A6 → A8 → A7`, gating every step on `ABABAB 95% CI > 1.005`, `SDMA >= 6,000 MB/s`, `VRAM <= 14.50 GiB`, `Pagefile == 0`, and `base_w9` KLD Gold.

---

## Batch B — Core Kernel, Launch-Floor, Bus Co-Design & Long-Context Breakthroughs (Wave 3–6)

### B1. True `mode 8` `IQ3_XXS` MoE Decode (`iq_kernels.cu`, `<= 72–96 VGPR`), RDNA 3 VOPD & MTP `Q4_0`
- `iq3_swar_neg` (`__umul24`, `dp4a` `16→8`) + `v_xad_u32`/`v_perm_b32`/`v_sad_u8` + 2×–4× accumulator unroll (VOPD bank masks `DST:1, SRC0:3, SRC1:3, SRC2:1`) + `raw_buffer_load` (`0x31004000`) 4-stage VGPR prefetch ring + `sched_barrier(0)` + `iq_ld64w`/`iq_ld32w` + descending DPP + 3-plane SoA LDS + split `NTC==1` (`<= 72–96 VGPR`, `FUSE_MAX_NCOLS=1`). Cherry-pick [#8603](https://github.com/Niko1221/Strata/pull/8603) (`STRATA_Q4_GU_RPW=1|2|4` + dead SwiGLU store removal).
- MTP `Q4_0` (`type 2`): Phase A (`Split<2>`, `STRATA_MTP_Q40_EXP8=1`); Phase B (`STRATA_MTP_Q40_SUBWARP=1`, optional `BLK32`).

### B2. Prefill MoE `5,500–6,400 tok/s` (`moe_fused_iq_q36.cu`, `rmtile`) & `+166.4 ms` Gap Recovery
- Unlock `g11_wmma && !d.w12 && h11p_wanted()` (`moe_fused_iq_q36.cu:121,138,150`, `q36_engine.cu:2053`); raise MoE prefill micro-batch `ubatch=1024..2048` (`M=32..64`/expert, lifts WMMA util 33% → 50–55%); single-buffered LDS (`TP=96`, `HLD=64` XOR swizzle = `31.00 KiB <= 32 KiB`, 4 waves/SIMD, VGPR `252→205`, +25% over hipBLASLt), `GroupSize=8` 2D MALL swizzle (+64%), SRD branchless loads, `s_setprio(1/0)` (+27%), and AMD Day-0 4-launch HC prefill tile (`<= 256` rows).
- Recover `+166.4 ms` PR #20 prefill gap (`gdn +98`, `ple +96`, `router+shared +64`, `qsa idx +57`): `wmma_gemm.cu:545` `64x128x64` + `N=1` `wgi` DPP + `wsg+wsu`/`wik+wiq` fusion + thin-matmul `mmvf` routing + unmeasured Wave 15 fusions (`STRATA_QSA_IDX_PAIR=1`, `STRATA_GDN_PAIR_GROUPED=1`) + `#8283` (`<64 SM` `k_hc_nd` gate) + Wave 25 `STRATA_PLE_HOT_CACHE_MB`.

### B3. Dense/Shared 4-Stage Fusion, Wave 15 Greedy-Add Sweep & Verify Launch Cuts (`-210 to -240+ launches/tok`)
- Keep Shared Expert `Q8_0` (`127.5 MiB`), GDN proj `Q6_K`/`Q5_K`. 4-stage fusion: S1 `rdna_q80/q6k/kq_mmvq2` (`-80`), S2 `rdna_mmvq_multi3` (`-20`), S3 `rdna_sh_gu_swiglu_q8` (`n_in=2048`) + router row 257 + `moe_combine` (`-120`), S4 `project_bf16_pair` (`-40`).
- Verify loop: producer-side `STRATA_QIL` (inline Wave32 DPP `Q8_1` cuts `quantize_q8_1` -75%), partial-residency `STRATA_LFUSE`, 1-kernel `route_top10_hits_plan_doorbell_kernel`, `SSM_CONV + state scatter + SiLU + Q/K L2` fusion (chronological sum order!). Run clean greedy-add sweep on `EXP_MODE_DEC=7 + GDN_STATE_VEC2=1` testing Wave 15 (`QSA_IDX_PAIR`, `QSA_GATE_Q8`, `RDNA_PAIR`, `QSA_KV_PAIR`, `GDN_PAIR_GROUPED`) + `DP4A_K_USE_DSY` (+7.5%), `Q8_WAVE` (+6.6%), `ATTN_RDNA3_DPP` (+5.3%), `RDNA_Q6K_V2`, `HC_PERSIST`.

### B4. 78-Site Fused HC (2 Launches), Persistent HC (`fused_gr.cu`) & 10–12 Block Super-Kernels
- **78-Site 2-Launch HC (`<= 16` rows, width `2048` / rank `256`):** Cuts `~234` WDDM launches/round (**-1.0 to -1.8 ms/round**, AMD Day-0 / `radiance`).
- **TDR Fix + `HC_PERSIST` (`rdna3_monomoe_contract.hpp`, `fused_gr.cu:4843-5338`):** Fix `SelfResetParityCounter` with `__HIP_MEMORY_SCOPE_AGENT` atomics + `arrive_intra_kernel()` + `s_sleep(1)` + 50 ms `wall_clock64()` watchdog; 56-CTA work-stealing + Phase-A `R_out` + `STRATA_QFUSE` + `STRATA_HC_REQ8` (W8A32, `647.5 → 367.5 MiB/step`, KLD `<= 0.004`).
- **10–12 Per-Block Wave32 Persistent Super-Kernels (`gridDim == 60`, `<1.5 ms`/launch):** Adapts AMD's `--monokernel` (12 launches for 40 layers) safely to WDDM 3.2 (**-2.0 to -3.5 ms/round**, **-20–30% decode**).

### B5. Dynamic GPU LoRA (`<= 24 VGPR`) & Wave32 Non-Greedy Sampling (`sampler.cu`)
- In-graph GPU LoRA (`verify.cpp:3375`, 1 WDDM sync, `<= 24 VGPR` Warp-per-Token LDS `proj_b`, 2-pass `proj_b + argmax_pass1`).
- Non-greedy sampling (`verify_kernels.cu:1321-1350` `gfx11` fix, graph-captured `m_params_`, `STRATA_SPEC_TOPK20_FUSED=1` with resident `30.31 KiB` 1-bit `ja_soft_guard` bitmap cutting `0.070–0.108 → 0.035–0.048 ms` and killing `+0.30 ms` fence H2D spikes).

### B6. GDN 30-Layer Prefill/Decode, Zero-Copy Spec Rollback (`SpecLA`/`ReplaySSM`) & `STATETIER` Checkpoints
- Decode (`fused_gdn.cu`): `uint4×4-RG` Wave32 DPP + `Split-2` (LDS `5,392 → 1,072 B`, barriers `4→2`, single R+W across all `T=4` verify tokens).
- Zero-copy rollback: **`SpecLA`** (`(k,v,α,β)` factor buffer `~1–4 MiB` vs 118 MB, lazy fused commit, `2.74–4.28×` faster, `ΔKLD=0.0`) + **`ReplaySSM`** (O(1) pointer rollback).
- Prefill (`kernels.cu`): `rdna3_swizzle_tile_id<8>` in `scan_split`, `gw_load` double-buffer + `gdn_out_norm` fusion, `OUT_BF16=true` fix for `STRATA_GDN_MMA=1`, FlashQLA + Stable GDN-2.
- Turn checkpoints (`conversation_state.cpp`): Lift HIP `ckpt_async`/`ckpt_gather` blockade; **`STATETIER`** (exact FP32 running `61.4 MiB` + resting INT8 `16.4 MiB`/ckpt = ~62 turns/GiB, `~0.000` KLD) + **`FrontierReplay`** (turn/tool-boundary checkpoints) + **`Tail-Replay`** (5–10% suffix mid-turn fallback).

### B7. QSA Wave32 (`v_dot8_u32_u4`), In-Place Paged Decode, RoPE-64 `Block-GTQ` & `NOSI`/`LeanSparse` (256K–1M)
- Prefill & Decode: Lift `v_q4 == nullptr` (`KV_MODE=3/4`, +15–17%), `ds_read_b128` + `v_perm_b32`, `QsaRowUnion`, `fwht256 + kv_append_q4` fusion (`-7.86 GB` @ 192K), **lossless `v_dot8_u32_u4` Wave32 Q4 FlashAttention (-32.2%, `ΔKLD=0.0`)**, in-place paged QSA decode (0 gather copy, `-0.3–0.8 ms/round`), CU-multiple Split-K `nsp=30/60` (`60/120` blocks), `sp[G][CHUNK+1]`, `reduce8_wave32_dpp` (`<= 56 VGPR`).
- RoPE-64 KV + `NOSI`/`LeanSparse`: Pin `64 sink + 256 local` FP16 (`+5 MiB`); `Block-GTQ 3.5b` (RoPE 64d @ 5b, NoPE 192d @ 3b) / `Octave K3V4`; **`256 MiB` GPU hot-cache** (`<20%` churn = `~3.2 MiB/tok` PCIe = `0.13 ms/tok`, `ΔKLD=0.0000`) + `40–160 MiB` 4-bit VRAM Indexer + ping-pong prefill buffers (**unlocks full 1M 0-SSD at `22.28 GiB` RAM & `~102–115 tok/s`**).

### B8. DDR5-FCLK-PCIe Bus Co-Design, Async MoE Prefetch (`Fate`), PLE `+96 ms` & `q4lite` Backports *(Enhanced Round 9)*
- **5 Bus-Contention Rules (9700X Single-CCD `64–68.3 GB/s` FCLK vs `25 GB/s` PCIe SDMA):**
  1. **Layer 0–2 Hard SDMA Blackout:** Suppress all SDMA promotions/KV offloads during Layers 0–2 so Layer-2 PLE `64–96` random `Q5_1` lookups stay at `25–45 µs` (prevents `2.5–4×` UMC spike).
  2. **CPU-Idle-Layer SDMA Gate:** Never overlap SDMA promotions with AVX-512 cold-pool layers (1 cold `IQ3_XXS` expert = `~20–25 µs` on 9700X vs `~54 µs` PCIe SDMA); dispatch `<= 2` experts/step (`2.6 MiB`) only during zero-miss or QSA layers via **256–512 MiB sliced `hipHostRegister`** (`#5738`).
  3. **2-Pass `_mm_prefetch` PLE Gather + `MEM_LARGE_PAGES`:** Pass 1 prefetches 24 cache lines 6–8 rows ahead; Pass 2 AVX-512 dequantizes `Q5_1` (or `gather_raw_rows()` `160 → 30 MiB` H2D + GPU dequant) + `ZipfHotTable` (`256–512 MiB`, 60–75% hit) + Layer-2 PostOps `7–8 → 2` kernels.
  4. **`_MM_HINT_NTA` Streaming for AVX-512 Cold Experts:** Protects 9700X `32 MiB` L3 from cold-expert thrash; return `16–32 KiB` cold outputs via ReBAR/pinned ring.
  5. **Same-Layer Miss Overlap (`Specter`) + Cross-Layer Gate Lookahead (`Fate`, 97.15% acc, `ΔKLD=0.0`)** + **`#4516` Live WDDM Free-VRAM Watchdog**.
- **`q4lite` → GGUF Backports (85/15 Split):** P0 `#8285` `Q4Mtp KvElastic` (`-240/-496 MiB` @ 128K/256K), `#8284` native BF16 router/GDN `a/b` (`-47.7 MiB`); P1 `STRATA_PLE_EAGER_OVERLAP=1` + `STRATA_VERIFY_EAGER_OPT=1` (`rollback_async`), `q4_mtp` Wave32.

### B9. `<88%` Adaptive MoE Routing & Multi-Objective `Optuna` Auto-Tuner
- `route_qwen4_adaptive_k` (`STRATA_Q4_ADAPT_ROUTE=1`, strictly `<88%` residency, `+12–26%` at 60–78%, `ΔKLD <= 0.003`).
- `tools/optuna_tune.py` (TPE/NSGA-II, 3-way prompt/ctx split, `0.7*geomean + 0.3*min` across `T=1,2,4,8`, Pareto `(decode, prefill, JPY/1M tok)` → **+4–10% tok/s, -5–12% JPY/1M tok**).

---

## Batch C — E2E Agent Serving, Token Efficiency, Batching, Grammar, EXL3 & Frontier Packs (Wave 7+)

### C1. Desktop App & `--serve` E2E Latency Tax Audit (`-140–1,200 ms+`) *(Restored `86114ca7` 7.6)*
- P0: `store.ts:2415-2419` (`queueText` 90 ms → leading-edge + rAF); `TCP_NODELAY` (`server.py:7365`, `index.mjs:1139`, `llm-shape.mjs:301`, `main.rs:488`); 3× → 1× Jinja2 + incremental delta tokenization + binary `GENB` pipe. P1: `probeStrata()` 20s cache, `res.flushHeaders()`, proxy pass-through, urgent status, preflight RPC cache. P2: `STRATA_AGENT_IDLE_MS=60m` + focus pre-warm.

### C2. Coding Agent E2E Wall-Clock Optimization, Multi-Turn `--serve` Cache Safety & Continuous Batching (`B=2–4`) *(Enhanced Round 9)*
- **64K Coding-Agent Turn Waterfall (`31.62 s` miss → `15.01 s` hit → `5.71 s` optimized = `5.54× / 2.63×`):**
  - **Client Prefix-Cache Hardening (`terminal/serve/`):** Map Claude Code `cache_control` & OpenCode 4-breakpoints directly to pinned DDR5-5600 GDN checkpoints (`60 MiB` FP32 / `16.4 MiB` STATETIER INT8, `2.5 ms` PCIe restore); route Codex CLI by `prompt_cache_key` + deterministic `sorted(tools)`; add `--agent-cache-normalize` for Roo Code/Cline (strip volatile `# Current Time`/`# Current Cost` from history + snapshot pre-`<environment_details>`); default `preserve_thinking=true` + automatic **pre-`<think>` GDN checkpoint** fallback when clients strip `<think>`; pin **Tier-0 Repo-Map Checkpoint** (`[system + sorted tools + CLAUDE.md/repo map]`).
  - **2026 Agent Serving (`PASTE`, [arXiv:2603.18897](https://arxiv.org/pdf/2603.18897)):** Early-trigger SSE streaming (emit first complete `<tool_call>` immediately while generating tools #2–#4) + speculative read-only tool-output prefill (`-43.5%` E2E task time).
  - **Agent `max_tokens` & `reasoning_effort` Guards:** Add `--min-think-max-tokens 32768` (never truncate Qwen4's 13K–29K `<think>` at 16K!) + soft `</think>` close at `max_tokens - 2048`. Policy: `high` default for multi-turn agentic coding (avoids `low`'s failed-turn retry tax), `xhigh` on retry `>= 2`, `low` for single-turn JA/routine grep/read (`-43%` latency), `off` (`temp=0.7, top_p=0.80, presence_penalty=1.5`) strictly for extraction/formatting.
- **0-Code `--serve` Flags & `BSlot` Continuous Batching (`B=2–4`):** `--conversation-cache-rewind-keep 4096`, `--prompt-cache-tail/spread/root`, `--conversation-cache-min-tokens 2048`, `--adapt-async 1`, `STRATA_PARK_HOST_MEMCPY=1`. With `--batch-mtp` + `BSlot` (`generate.cpp:16266`): `ja` `~180–245 tok/s` (`~7.5–8.5 JPY/1M tok`), `code` `~250–290 tok/s`; safe 0-SSD KV = 4-tab 32K, 2-tab 128K/256K (`--kv-resident 32768`).

### C3. Zero-Overhead Telemetry, Thinking Reduction (`30–60%`), SoT, `Control Vector` & `Pareto-v1` Gate
- `DecodePhaseTracker` (`<1 µs`, `DONE`/`BDONE`, `Server-Timing`, `STRATA_TELEMETRY_LOG`); verified Qwen4 IDs (`248058/248059/248068/248069`); 3-tier zero-rollback `ThinkingBudgetController` (4 B ramp + 12 B confidence/loop exit + `force_close_ids`); safe multi-char hesitation suppression + EN/Symbolic SoT inside `<think>` (**~75% token cut**, **1/7–1/12 thinking time**); 0 ms `Control Vector` × `StratEdit` (`layers 28–38`, `project`, `0.70–0.90`, `KL_tok <= 0.08`); `strata-qwen4-pareto-v1` (18 deterministic cases, hard gates).

### C4. Prefix-Safe Coding Agent Input Compression (`40–70%` Token Cut)
- Never rewrite past turns mid-session (98–99%+ hit). Layer 0 immutable lock (`STRATA_PREFIX_STRICT=1`, tail `call_mcp_tool`); Layer 1 pre-insertion (`STRATA_AST_OUTLINE_TOOLS=1`, `STRATA_TOOL_COMPRESS=1` Delta Read / failure-only logs / `>12 KB` spill, CPU ONNX Int8 on raw NL docs only); Layer 2 deferred batch observation masking + `<think>` batch-strip + `strata_prefix` re-pin.

### C5. Zero-Idle-Cost Triggered Grammar (`XGrammar-2` + `GaaD` via `kSrcGrammar = 3`)
- `30.31 KiB` bitmask (`485 × AVX-512`), `IDLE` (`nullptr`, 0 cost in normal text/`<think>`) → `ACTIVE` on `<tool_call>`/`</think>`, 10–40 µs Zen 5 overlap, `GaaD` on `kSrcGrammar = 3` (`q4_draft.hpp:31`), CoW rollback + Jump-Forward (**1.8–2.5× tool-call speedup**, unlocks `stream_buffered: False`).

### C6. Speculative Frontier: `DFlash-2` (`#8605`), LoRA-Aligned MTP Distillation & Shallow Tree
- Cherry-pick [#8605](https://github.com/Niko1221/Strata/pull/8605) (DFlash2 `q4_lite` HIP Wave32 WMMA) and test on `code` only (`--spec 6 + EM7 + --q4_0-selector`, breakeven `AL >= 3.44`) with `STRATA_DF2_HIP_GRAPH` split. Offline LoRA-aligned HASS/Top-20 MTP-3 distillation lifts JA acceptance `0.50 → ~0.70+` (**+20–35% JA**, `0 MiB` VRAM). Cap tree verification at Shallow Binary Tree (`<= 6–8` nodes) via SpecLA V-tiled LDS.

### C7. Definitive Quantization × PLE 0-SSD Presets, RDNA 3 `EXL3` HIP & Local SimPO+RLVR *(Enhanced Round 9)*
- **3 Concrete RX 7800 XT 0-SSD Presets (`<= 14.50 GiB` VRAM / `<= 25.50 GiB` RAM):**
  - **(a) Max Quality 256K:** Today = `ISTA GSQ-RCO IQ3_XXS` (`13.07 GiB`, `100.2%` 5-bench) + `PLE Q5_1` (`14.31 GiB`, `+0.0006` ΔKLD). Post-EXL3 = `Mia-AiLab EXL3-2.5bpw` (`12.37 GiB`, **`0.04569` BF16 KLD**) + `PLE Q8_0` (`20.27 GiB`, BF16-identical).
  - **(b) Max Speed 100% VRAM 256K:** Today = `ISTA GSQ-RCO IQ2_S` (`11.06 GiB`, **100% VRAM**, **~155–170 ja / ~195–215 code**) + `PLE Q8_0` (`20.27 GiB`, or `Q5_1` for IDE headroom). Post-EXL3 = `Mia-AiLab EXL3-2.0bpw` (**`10.46 GiB`**, `0.07526` KLD = matches `UD-IQ3_XXS`!) + `PLE Q8_0`.
  - **(c) 512K–1M Zero-SSD:** `IQ3_XXS` (`13.07 GiB`) + `PLE Q5_1` (`14.31 GiB`) + `Block-GTQ 3.5b` + `NOSI`/`LeanSparse`/`STATETIER` (**Full 1M @ `14.09 GiB` VRAM / `22.28 GiB` RAM, `~102–115 tok/s`**, Gold KLD); or `IQ2_S` + `IQ4_NL` PLE (`10.73 GiB`) + `k8v4` (`21.22 GiB` RAM).
- **EXL3 RDNA 3 HIP Port & SimPO+RLVR:** Clean-room MIT port of `exl3_rdna3*` ([exllamav3#543/#547/#548](https://github.com/turboderp-org/exllamav3/issues/543), kernel ΔKLD `3.8e-5–8.4e-5`) + `CarouselAether/rocm_exl3` fused `moe_decode`; opt-in `--qsa-indexer 4096` (NIAH `92% → 100%`) & `OCTOPUS` 2.5b KV; local frozen-backbone `lm_head` SimPO+RLVR re-baked via `merge_lmhead_lora_to_gguf.py`.

### C8. Qwen4 Vision Tower (`0.45B`) Zero-Idle-Cost On-Demand Design
- Remove 4 permanent/idle leaks (`q4_main.cpp:375`, `q4_vision.hpp`, `server.py` 120s, prefill overlap). **Mode A (Default):** Zen 5 AVX-512 CPU on-demand (`HIP_VISIBLE_DEVICES=-1`, `T=768`, `+1.02 GiB` RAM, 0 MiB VRAM, immediate unload). **Mode B (Opt-In):** Phase-exclusive GPU `Q8_0 mmproj` (`~460 MiB`, shrink → encode → reclaim → restore).

### C9. Evolutionary Kernel Synthesis (`ShinkaEvolve`) & Custom `TensileLite` (`gfx1101`)
- `ShinkaEvolve` (`EVOLVE-BLOCK` constrained to schedule/LDS swizzle inside fixed RDNA 3 WMMA/dot skeleton per `K-Search`, **+5–18%**); custom `TensileLite` YAML (`16x64`/`16x128` + `GSU=4..16`) only if skinny `M=1..8` saturates `<65%` BW post-A3.

---

## Batch-HW — Post-Kernel Hardware Power-Efficiency, Sustained Thermals & Local vs. API Economics (`31 JPY/kWh`) *(Enhanced Round 9)*

*Execute strictly **after** freezing kernel PRs so clock/FCLK changes never confound A/B kernel deltas.*

- **RX 7800 XT (`gfx1101`) Windows 11 Profile:** Classic MPT is blocked on RDNA 3. Apply **per-app Adrenalin profile** bound to `strata.exe` (keep Global VRAM at stock to prevent Win11 cold-boot freeze): **`-10%` PL + Max Core Clock Cap `1950 MHz` + `1065–1070 mV` + VRAM `2580 MHz + Fast Timing`**.
- **Sustained Thermal & GDDR6 ECC Guard (10m–1h Agent Sessions):** Silent GDDR6 ECC retries under `2580 MHz FT` begin at **`88–94°C`** (Hynix) / **`84–90°C`** (Samsung) — keep **`T_mem <= 84°C`** (drop VRAM to `2514 MHz FT` if `>86°C`). **Disable Zero-RPM** in Strata's per-app profile: `28–30%` flat floor (`30–55°C` hotspot, `<30 dBA`) cuts sustained `T_mem` by `10–14°C`; `45%` @ `70°C`, `62%` @ `82°C`, `85%` @ `90°C`.
- **Ryzen 7 9700X + 32 GB DDR5-5600:** Raise **`FCLK 2000 → 2133–2200 MHz`** (`UCLK=MCLK 1:1`, `vSOC <= 1.15–1.20 V`, `tREFI 50000`, `tWR 48`, `tRTP 12`, `tRRDS/L/tFAW 8/12/32`) for `+6.7–10%` real CPU streaming BW; **`PPT = 65 W`** (Optimal Efficiency) or **`50 W`** (Silent/Night) + All-Core **`CO -15..-20`**.
- **Local vs. Qwen Cloud API Economics (`31 JPY/kWh`, `155 JPY/USD`, 20-Turn Coding Task = 45K new in / 255K cache hit / 12K out):**
  - **Qwen Cloud API (`qwen4-35b-a3b`):** **`1.430 JPY/task`** (`119.2 JPY / 1M out-equiv`) + idle PC.
  - **Local Optimal Efficiency `B=1` (30–50% tool/read idle):** **`0.673–0.813 JPY/task`** wall (**43% cheaper**), or **`0.321 JPY/task` marginal (`4.5×` cheaper)** (`4.61 JPY/hr` total / `2.02 JPY/hr` marginal vs `11.59 JPY/hr` API+idle PC).
  - **Local `B=4` Continuous Batching:** **`0.459–0.535 JPY/task`** wall, or **`0.269 JPY/task` marginal (`5.3×` cheaper)** (`5.72 JPY/hr` vs `19.25 JPY/hr` API+idle PC).

---

## Appendix — Qwen4-35B-A3B Roofline Summary & Investigation Provenance Log

### Qwen4-35B-A3B Exact `T=1` Traffic (`2,298 MB` @ 32K) & Targets (`gfx1101`, 212W PPT)
- **Traffic Split (`T=1`, 32K, `IQ3_XXS` + `--kv k8v4`):** GDN Proj `694.8 MB` (30.2%) · `lm_head` `413.2 MB` (18.0%) · MoE Routed `396.4 MB` (17.2%) · 4-Stream HC `336.5 MB` (14.6%) · QSA+Idx Proj `196.4 MB` (8.5%) · GDN State R+W `125.8 MB` (5.5%) · Shared+Router `107.6 MB` (4.7%) · QSA Sparse KV `17.0 MB` (0.7%) · QSA INT8 Blk-4 Indexer `10.5 MB` (0.5%; `83.9 MB` @ 256K = `-3.1%`).
- **Prefill `p16k`:** `5.71 GFLOPs/tok` → baseline `3,904 tok/s` = `22.3 TFLOPS` (33.2% of 212W WMMA `67.1 TFLOPS`).

### Investigation Provenance Log
- **2026-12-07 (Rounds 1–7 + Restored `86114ca7`, 80 subagents):** Initial ledger/SOTA (`eb8d43a3`), deep-dive specs (`7c20d23b`), forensics (`e610baa7`), root-cause & token-efficiency (`a4efeae1`), integration/VRAM (`b6a0d943`), restored System-Side Section 7 (`86114ca7`), QSA/GDN/Engram/Master Matrix (`8cab60a5`), Round 7 (`6e9ade0a`).
- **2026-12-08 (Master Consolidation, `b3ad7c77`):** Restored `86114ca7`, deduplicated Rounds 1–7, reorganized into Batch A → B → C on PR #24.
- **2026-12-08 (Round 8, `2312b6bb` — 10 parallel frontier subagents):** Dec 2026 RDNA engines (`Strata EXL3`, `SmallTide`, `radiance`, `Avalon #93`, `nocthoughts.com`), RDNA 3 ISA/VOPD/SRD/LDS/MALL, Win11 `hipGraph` PAL root causes, 2026 MoE quant (`GSQ-RCO IQ2_S` / `EXL3`), `Fate`/`MoE-CORE`/`Specter`, `SpecLA`/`ReplaySSM`/`EVICT`, `STATETIER`/`NOSI`/`LeanSparse`/`Block-GTQ`, `Batch-HW` `JPY/1M tok`, Qwen4 Roofline, `hipBLASLt 1.5.0` & zero-drift CI.
- **2026-12-08 (Round 9 — 10 parallel measured-data + ultra-wide subagents, Qwen4-35B-A3B exclusive):** Integrated upstream `Niko1221/Strata` critical `#8089` (`STRATA_KV_FP8=1` 571-spill HIP bug) & `#8604`/`#8603`/`#8605`/`#8617`/`#7807` cherry-picks; mined `pengin0503/Strata` Wave 2–9 measured ledger & dormant Wave 15/25 assets; mapped AMD Day-0 FlyDSL 12-block `--monokernel` & 78-site 2-launch HC; built exact 3-preset Quant×PLE 0-SSD Pareto & reconciled full 1M 0-SSD budget (`22.28 GiB` RAM, `~102–115 tok/s`); formalized 5 DDR5-FCLK-PCIe bus-contention rules (Layer 0–2 SDMA blackout, CPU-idle-layer gate, `_MM_HINT_NTA`); debunked `Looped Qwen4` v1.0 (`~0.71×` Tasks/min) & locked phase-aware MTP depth + `index_share_for_mtp_iteration`; quantified 10m–1h GDDR6 `T_mem` ECC cliff (`<= 84°C`, Zero-RPM OFF) & 4.5–5.3× local vs Qwen Cloud API OpEx advantage; mapped 64K coding-agent E2E waterfall (`31.62 → 5.71 s/turn`) & client cache normalizers; and finalized the zero-conflict 10-subagent **Batch A Wave-1 execution plan** (`ja 146–162`, `code 195–218`, `p16k 4,760–5,380`, `startup 2.45–3.20 s`).
- **2026-12-08 (Round 10 — 10 parallel Win11 Observability & Real-Measurement Audit subagents):** Audited every Blueprint metric on Win11 25H2 + RX 7800 XT + 9700X into 6 `[A]` Measurable Today / 3 `[B]` External Win11 Tool / 6 `[C]` Blind Spots; added Section `0.4` Master Observability Matrix & Phase 0 Measurement-First plan (`<0.5%` opt-in hooks, default OFF, `ΔKLD=0.0`); documented 5 critical Win11/HW traps (HWiNFO64 Free 12h SM2 cutoff → CSV Logging, `AMDuProfPcm` EPYC-only UMC → `AMDuProfCLI` + `sdma_inflight` QPC delta, LLVM 24 `llvm-readelf --notes` & per-TU `.hip_fatbin`, `#6945` `--native` `--dump-logits` bug, and consumer RX 7800 XT 3-layer GDDR6 ECC proxy + `mmap` `IO Read Bytes/sec == 0` 0-SSD guard).
