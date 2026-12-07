# RX 7800 XT (`gfx1101`) World-Best Optimization Blueprint (Consolidated Master — Batch A → B → C)

> **Master Implementation & Architecture Blueprint** (`pengin0503/Strata`, branch `docs/reorganize-rx7800xt-blueprint` / PR #24 → `rx7800xt-opt`, **Qwen4-35B-A3B exclusive focus**)
> **Target Environment:** Windows 11 25H2 (WDDM 3.2) · ROCm 10.2.0 (LLVM 24, HIP 7.17.0, hipBLASLt 1.5.0) · AMD Radeon RX 7800 XT 16 GB (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL, 624 GB/s peak / ~510 GB/s sustained, 37.3 TFLOPS FP16/FP32 VALU, **74.6 TFLOPS FP16 WMMA**, 212W PPT) · AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) · 32 GB DDR5-5600 · HWiNFO64 telemetry (`31 JPY/kWh`).
> **Baseline (`SC117 GSQ-RCO IQ3_XXS + PLE Q5_1`, `8,768 slots`, `14,848 MiB` cap):** `ja` **`126.42 tok/s`** (no LoRA) / **`109.73 tok/s`** (GPU LoRA) · `code` **`161.03 tok/s`** · `p16k` **`3,904.19 tok/s`** · Cold startup **`14.63 s`**.
> **Post-Optimization Targets (Roofline-Verified, 212W PPT):** `ja` **`185–215 tok/s`** (physical `T=4` opt-LMH ceiling `363`) · `code` **`235–275 tok/s`** (physical `T=6` ceiling `467`) · `p16k` **`5,500–6,400 tok/s`** (212W WMMA ceiling `11,762`).
> **Hard Invariants:** VRAM cap `14.50 GiB` (`14,848 MiB`) · Host RAM cap `25.50 GiB` (`26,112 MiB`) · strict **0-SSD** (`Pagefile/Swap == 0`) · `STRATA_HIP_GRAPH=0` · `GPU_MAX_HW_QUEUES` unset · `HSA_OVERRIDE_GFX_VERSION` unset · all new optimizations opt-in default OFF · KLD gates vs `base_w9` (Gold `<= 0.001`, Silver `<= 0.004–0.005`) · preserve `engine/src/split/` · never re-test confirmed dead ends in `docs/RX7800XT_MEASURED_LEDGER.md`.

---

## 0. Master Precedence Rules, Negative Ablations & Unified 32K–256K Memory Budget

### 0.1 Conflict-Free Exclusion & Precedence Matrix
1. **MoE Decode (`iq_kernels.cu`):** Fix `iq_kernels.cu:7615` (`bool is_decode = false`) first → use `STRATA_EXP_MODE_DEC=7` as interim champ vs `e3d06977` fix + True `mode 8` (mutually exclusive A/B). **Never re-enable `STRATA_QWEN4_SUBWARP=1`.**
2. **Dense & LM Head (`gfx11_extra.hpp`):** `STRATA_Q6_PACKED=0` + `STRATA_Q8_PACKED=0` is the **mandatory prerequisite** for `HEAD_W32`/`Q6K_V2`, `Q8_WAVE`, `mmvq2`, GPU LoRA in-graph, and `+793.6 MiB` VRAM recovery.
3. **LoRA / JA Quality:** **0.00 ms offline merge** (`tools/merge_lmhead_lora_to_gguf.py` or `ja-kit cond_a20` / `NoZhLeak`) supersedes runtime GPU LoRA for daily use; keep in-graph `<= 24 VGPR` GPU LoRA (B5) only for dynamic LoRA swapping.
4. **4-Stream HC (`fused_gr.cu` / `rdna3_monomoe_contract.hpp`):** Strict dependency order: `SelfResetParityCounter` L0/L1 TDR fix → `HC_PERSIST` (56-CTA) → `STRATA_QFUSE` (`q8_cnt` zero-init) → `STRATA_HC_REQ8` (W8A32 in `fused_gr.cu`, `STRATA_GR_RDNA=0`, L0–1/L38–39/MTP kept BF16).
5. **KV / QSA:** `Octave K3V4` / `Block-GTQ` (`n_kv_heads=2`) and `STRATA_KV_V_TQ4` share the V4 slot (select/unify one). Keep `STRATA_COLD_DYNAMIC_TOPK=0` whenever residency `>= 88%`; enable adaptive routing (B9) only when `< 88%` with `STRATA_ROUTE_TAIL_SKIP=0`.
6. **Speculative Decoding:** `MTP --spec 3` (`Q4_0` + `draft_vocab_ja_code.bin` + EVICT cutoff) vs `DFlash-2` are mutually exclusive. **`ja` stays MTP-3**; re-test `DFlash-2` on `code` only at `--spec 6 + EM7 + --q4_0-selector` (breakeven `AL >= 3.44`). Keep `STRATA_MTP_HIP_PRIO=0` unless `p16k` stall persists after A4.
7. **Thinking / Serve / Control Vector:** Strict rollout order: `DecodePhaseTracker` + `Pareto-v1` → `ThinkingBudget` + `--serve`/`BSlot` cache safety → EN/Symbolic `SoT` → `Control Vector` (calibrated *post-SoT*, `KL_tok <= 0.08`).
8. **Codebase Split:** Maintain **85% GGUF (`strata.exe`) / 15% `q4lite` (`.strata`)** investment split (GGUF `IQ3_XXS` hits `126.42 / 161.03 tok/s` vs `Balanced.strata` `64.79 / 68.54 tok/s`).
9. **Hardware Tuning Isolation (`Batch-HW`):** Never change GPU clocks/UV/FCLK mid-kernel-batch; run hardware efficiency tuning strictly *after* locking kernel flags against `base_w9`.

### 0.2 Verified Negative Ablations (Do Not Port / Do Not Re-Test)
- **No `global_load_lds` / direct-to-LDS DMA on `gfx1101`:** RDNA 3 hardware lacks CDNA/RDNA2 async direct-to-LDS; dedicated loader-wave warp specialization regressed RDNA 3 quantized matmul by **+37%**.
- **No `__builtin_nontemporal_load` (`slc=1`) on shared MMVQ weights:** Breaks multi-warp weight reuse and regressed `IQ3_XXS` `tg128` by **-10% to -13%** ([nocthoughts.com](https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html)). Only test `dlc=1` selectively on strictly streaming cold weights with zero reuse.
- **No `-mcumode` on memory-bound decode GEMV:** Regresses decode GEMV by **+6%**; compile prefill WMMA TUs only with `-mcumode`.
- **No Gate+Up MMVQ fusion above `B=1`:** Raising `FUSE_MAX_NCOLS` from 1 to 8 blew VGPRs `101 → 175` and crushed `pp=8` by **-30% to -37%**.
- **No signed `sdot8` clamping or per-block `udot8` inside MMVQ/MMQ:** Clamping `Q` to `[-119, +119]` failed Gold KLD (`0.001653`), and per-loop `udot8` spilled `J=64` (**-13.3% to -17.5%**). Restrict lossless `v_dot8_u32_u4` strictly to O(1)-prologue FlashAttention.
- **No reversed `SSM_CONV` summation order:** Reversing chronological order (`hist[0..k1-1]` before `x_new * w[k1]`) broke Gold KLD (`0.001784` vs `0.000000`).
- **No `STRATA_KV_FP8` on `q4_lite` HIP `gfx11`:** Upstream [Niko1221/Strata#8089](https://github.com/Niko1221/Strata/issues/8089) measured **~25% decode slowdown + ~690 MiB VRAM penalty** on `gfx1100`.
- **No SW-emulated MXFP4/NVFP4, QuIP#/E8P/AQLM, or closed Gyro `TQ2_T` on `gfx1101`:** MXFP4 needs ~17–18 GiB, has no FP4 TC on `gfx1101`, and uncalibrated UE8M0 blows up Qwen4 long-context KLD to `0.744` ([Strata#8454](https://github.com/Niko1221/Strata/issues/8454)).
- **No `Q2 → IQ3` separate draft, LayerSkip (`0.22–0.52×` regression in `S²-MoE`), lossy `S²-MoE` reuse-gating (`Mean KL=0.026`), or `PSR` cache-steered routing on 35B-A3B:** All fail KLD or lose speed on 35B-A3B class models.
- **No uniform 3-bit K quantization without RoPE-64 protection:** vLLM's 2026 TurboQuant replication showed uniform 3-bit K drops multi-needle MRCR `45.8% → 31.2%`.
- **No CPU-driven ReBAR WC writes for bulk `1.3 MiB` experts:** Reserve SAM/ReBAR WC writes strictly for `<64 KB` metadata/return vectors; keep SDMA `hipMemcpyAsync` for bulk experts.

### 0.3 Unified 32K–256K VRAM & Host RAM Simulator (`14,848 MiB` Cap, 0-SSD)
Combining **WDDM double-deduction fix (`+1,024 MiB` median)**, **`Q6/Q8_PACKED=0` (`+793.6 MiB`)**, **`draft_vocab_ja_code` (`+102.4 MiB`)**, and **Tier-2 RoPE-64 Octave K3V4 + INT8 Indexer** (`1,482.3 MiB < 1,536 MiB` autostream threshold at 256K):

| Context | Config | Fixed VRAM (Dense+WS+GDN+MTP) | KV + Indexer | Expert Budget | Resident Experts (Median / Range) | Host RAM Spill |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **32K** | 4-Fix Integrated | `2,768.0 MiB` | `186.2 MiB` | `11,893.8 MiB` | **10,240 (100.0%)** *(99.3–100%)* | **0.00 GiB** |
| **96K** | 4-Fix Integrated | `2,768.0 MiB` | `556.5 MiB` | `11,523.5 MiB` | **10,240 (100.0%)** *(96.1–100%)* | **0.00 GiB** |
| **192K** | 4-Fix Integrated | `2,768.0 MiB` | `1,111.9 MiB` | `10,968.1 MiB` | **9,749 (95.2%)** *(91.3–100%)* | **0.54 GiB** |
| **256K** | 4-Fix Integrated | `2,768.0 MiB` | `1,482.3 MiB` | `10,597.8 MiB` | **9,420 (92.0%)** *(88.1–97.3%)* | **0.90 GiB** |

*(Host RAM total at 256K including `14.31 GiB` PLE `Q5_1` + `64 MiB` staging + `256 MiB` runtime = `15.52–15.96 GiB <= 25.50 GiB`, strict **0-SSD**; `PHOTON ResidualOnly` adds net `+2.50 MiB`. Adding NOSI/3-Tier KV Offload [B7] caps QSA VRAM at `256 MiB` and frees `+1.25 / +1.76 / +3.80–3.91 GiB` at 192K/256K/512K, restoring **~100% MoE residency even at 512K** at `17.0–18.6 GiB` Host RAM.)*

---

## Batch A — Immediate Foundation, Bug Fixes & Zero-Risk Quick Wins (`ΔKLD = 0.0`, Wave 1–2)

### A1. CMake / ROCm 10.2.0 Build, Clang LDS-Wait Audit, Fatbin Scratch & AMDGPU Occupancy
- **Silent Flag-Drop Bugs:**
  - `engine/cmake/hip_backend.cmake:159-163`: Wrap `-mllvm;-amdgpu-...` in `SHELL:` so CMake stops deduplicating `-mllvm`.
  - `engine/CMakeLists.txt:65`: Add `SHELL:` to fix identical `-Xarch_host` deduplication bug.
  - `engine/cmake/backends/hip.cmake:38-42`: Link `strata_hip_runtime` into `strata_pf_own` so `gfx1101` flags & `STRATA_WMMA_GFX11=1` reach prefill MoE kernels.
- **ROCm 10.2.0 Compiler Safety & Scratch Audits *(Round 8)*:**
  - **Missing-LDS-Wait Bug ([Avalon#93](https://github.com/freriadoc/Avalon/issues/93) / `32e1250dd`):** ROCm 10.2 clang silently drops `s_waitcnt lgkmcnt(0)` before `s_barrier` in FP16 prompt kernels, causing non-deterministic outputs. Audit all Strata FP16/BF16 prompt/attention kernels with `llvm-objdump` and insert explicit waits where elided.
  - **`.hip_fatbin` Zero-Spill & `__builtin_trap()` Audit ([nocthoughts.com](https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html)):** Audit `gfx1101` HSACO for `Scratch_Size > 0` and replace `abort()`/`NO_DEVICE_CODE` stubs with `__builtin_trap()` to eliminate hostcall scratch buffers (**-200 to -700 MiB peak VRAM**, `ΔKLD = 0.0`).
- **Preset & Build-Speed Fixes (`engine/CMakePresets.json` `hip-win11-gfx1101-zen5`):**
  - Enable `STRATA_HIP_NO_OFFLOAD_LTO=ON` (`-fno-offload-lto`), `-DSTRATA_HOST_ZEN5=ON`, `-mno-wavefrontsize64`, `--offload-compress` ON, `SHELL:-mllvm -amdgpu-unroll-threshold-local=600`, `SHELL:-mllvm -amdgpu-use-aa-in-codegen=true`, file-scoped `-fgpu-approx-transcendentals -fno-math-errno` on the 14 `native_*.cu` files (keep `-ffp-contract=off` on `elementwise.cu` & `quantize_act.cu`).
  - Selective A/B: **`-mcumode` on WMMA prefill GEMM TUs ONLY** (`wmma_gemm.cu`, `hip_unsloth_wmma.cu`, `strata_pf_own` — never decode!); `iterative-minreg` only where `-Rpass-analysis=kernel-resource-usage` reports `VGPRs Spill > 0`; `CMAKE_JOB_POOLS` (`6–8` compile / `1` link); stub `dense_i8_tc.cu`; `STRATA_VERIFY_MAX_T`; `/opt:lldltojobs=8` + `/lldltocache` + `sccache`.
- **`__launch_bounds__` & Register-Spill Audit:** Introduce `STRATA_LAUNCH_BOUNDS_CU(MAX_T, MIN_B_CU)` (`ceil(MIN_B_CU * MAX_T / 64)`). Fix confirmed spills: `q8_wave32_kernel` (`native_mmvq.cu:3708`, 144–288 VGPR → 2-stage sliding buffer), `gdn_step_norm_vec2_kernel` (`fused_gdn.cu:339`), `gr_norm_fast_kernel` (`fused_gr.cu:1966`, `NQ_CHUNK=5`), `native_gu_fused_kernel` (`iq_kernels.cu:7025`, `c0 > e0` barrier guard), keep wave64 `lane & 63` gated off.

### A2. WDDM DXGI Budget Double-Deduction Fix, RHAC + Nonuniform Pinning & Zero-Copy MIRA (`+0.8–1.2 GiB` VRAM)
- **WDDM Double-Deduction Fix (`expert_cache.cpp:749`, `device.cu:296-319`):** Add `query_wddm_effective_usage(used_out, budget_out)` returning `U_eff = U_dxgi - P`; clamp `usable_free = max(0, min(B, safe_cap_b) - U_eff)`. Recovers **0.8–1.2 GiB** (~600–900 experts), lifting residency **85.6% → 91–94%**. Wire `DeviceArena` (`device.cu:432-464`) into `WddmDxgiReclaimTracker::for_device(ordinal)`; lower `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB` `768 → 384–512`; fix `expert_cache.cpp:1033` truncation; wire per-layer `MiraHotStageCache` + `K=4` Pinned Staging Ring.
- **RHAC + Nonuniform Layer-Wise Pinning *(Round 8, [MoE-CORE arXiv:2610.01950](https://arxiv.org/pdf/2610.01950), [Fate arXiv:2502.12224](https://arxiv.org/html/2502.12224v2))*:** Reallocate VRAM expert slots from high-hit donor layers to low-hit trough layers (7.6–12.1 pp variance across layers) and replace plain LRU with router-score-weighted decay (`score × decay_freq`). Pushes effective hit rate **91–94% → 96–98%** (**+5–10% decode**, `ΔKLD = 0.0`).
- **WDDM Single-Stream Discipline & PAL Guardrails *(Round 8)*:** Keep decode on one `hipStreamNonBlocking` stream with **zero** idle side-stream `hipStreamWaitEvent` (`+10–17 µs/kernel` bug in [TheRock#9297](https://github.com/ROCm/TheRock/issues/9297)) and zero mid-round syncs ([rocm-systems#12535](https://github.com/ROCm/rocm-systems/issues/12535)). Verify `HIP_FORCE_DEV_KERNARG=1`; A/B `HIP_HIDDEN_FREE_MEM=1536` (guards against PAL's per-process `hipMemGetInfo` blind spot in [rocm-systems#16035](https://github.com/ROCm/rocm-systems/issues/16035)) and `PAL_PREPINNED_MEMORY_SIZE=256..512`.

### A3. Dense MMVQ Interception Fix (`PACKED=0`, `+550 MiB–1.0 GiB` VRAM), `hipBLASLt 1.5.0` Cache & Dormant Flags
- **Interception Bug (`gfx11_extra.hpp:56-57`):** `STRATA_Q8_PACKED=0 STRATA_Q8_WAVE=1` + `STRATA_Q6_PACKED=0 STRATA_RDNA_Q6K_V2=1` (vs `STRATA_RDNA3_Q6K_HEAD_W32=1`). Frees **397.85–497.31 MiB** (`lm_head`) + **150–450 MiB** (Q8_0 dense) = **~550 MiB–1.0 GiB VRAM**! Fix `STRATA_RDNA_KQ_ALL` env parse (`rdna_mmvq.cu:710`) + `Q81::ds.y` reuse.
- **`hipBLASLt 1.5.0` Offline Tuning Cache *(Round 8, [AMD Docs](https://rocm.docs.amd.com/projects/hipBLASLt/en/latest/reference/env-variables.html))*:** Capture exact Qwen4 shapes (`K=2048, N∈{512, 640, 1024, 2048, 248320}`) via `HIPBLASLT_LOG_MASK=32`, tune via `hipblaslt-bench.exe` (**Windows rule: NEVER pass `--use_gpu_timer`**, `HIPBLASLT_TUNING_USER_MAX_WORKSPACE=33554432`, test `TENSILE_SOLUTION_SELECTION_METHOD=2` Origami Stream-K + `TENSILE_PERSISTENT_DYNAMIC_GRID=5`), and replay via `HIPBLASLT_TUNING_MODE=cache` + `HIPBLASLT_TUNING_CACHE_PATH`. Also route `M >= 64` `fp16×fp16→fp32` prefill matmuls to `hipBLASLt` FP16-out + widen (**up to 2.3× faster** than `rocBLAS` on `gfx11`). Expected: **+3–12% prefill & LM-head, +2–6% decode `T=2..8`**.
- **Dormant Bit-Exact 1-Var A/B (32K/96K/192K):** `STRATA_VERIFY_DEVICE_HITS=1` · `STRATA_DF_PLE=1` · `STRATA_ATTN_RDNA3_DPP=1` + `STRATA_ATTN_MERGE_V2=1` · `STRATA_SCORES_THREAD=1` + `STRATA_SCORES_DX=1` + `STRATA_TOPK_MULTI=1` + `STRATA_TOPK_SAMPLE=1` · `STRATA_KV_V_TQ4=1`.

### A4. `p16k` Bimodal Stall (`141–148 ↔ 41–64 tok/s`) & `STRATA_EXP_MODE_DEC=7` Fix
- **`iq_kernels.cu:7615`:** Replace `cap_entries <= 64` with explicit `bool is_decode = false` (fixes `3,904 → 3,566 tok/s` prefill drop).
- **4 Stall Root Causes** *(never judge `p16k decode` on 1 run)*: (1) `fill_slot_queued` (`expert_cache.cpp:1103`) pinned staging ring + non-blocking stream; (2) `Prefill::release_transient()` for `m.fr_xq`/`m.i8_rec` (`prefill.cpp:6636, 7601`); (3) post-prefill `adapt()` cooldown + `STRATA_HIP_ADAPT_KERNEL_COPY=1` (`generate.cpp:646, 24213`); (4) keep `STRATA_MTP_HIP_PRIO=0` unless stall remains after 1–3.

### A5. Step 17 → PR #20 `+1.6–2.7 ms` Regression Fix (`e3d06977`) & `~1.71 ms` Tail Audit
- Restore compile-time `LDS_NT` / split `qwen4_subwarp` out of `native_gu_fused_kernel<TG>` (`iq_kernels.cu:6973-7075`) & `native_down_lds_kernel<TD>` (`6693-6785`) (target **`ja 126.42 → 142–145 tok/s`**, **`code 161.03 → 180+ tok/s`**).
- Resolve `~1.71 ms/round` unaccounted tail (`post(39) + output_hc + lm_head`, post-sync LoRA/sample, `launch_o` gap, `ms_host`/`ms_commit`/`adapt_thr`).

### A6. 0.00 ms Offline `lm_head` LoRA Merge & 0%-Slowdown JA Quality Recipe *(Restored `86114ca7` + Sec 8.8)*
- **Root Cause (`126.42 → 109.73 tok/s`, `-13.2%`):** `verify.cpp` applies GPU LoRA while `mtp.cpp` drafts with unpatched `output.weight` (**Head Skew**: `+18 rounds / 256 tok` on JA = ~85–90% of penalty).
- **0.00 ms Offline Merge (`tools/merge_lmhead_lora_to_gguf.py`):** Pre-bake $W' = W_{\text{base}} + (\text{scale}\cdot\alpha/r) B A$ (`4096`-row streaming, `<150 MiB` RAM, `2–5 s` on 9700X): `Q8_0` (`515.32 MiB`) for Gold validation, `Q6_K` (`397.85 MiB`) freeing `-117.47 MiB` + `-17.67 MiB` LoRA buffer, `--mask-mode nozhleak_28428` strictly post-merge.
- **Optimal Daily JA Config (0% Slowdown):** `--native-head-gguf output-head-ja-q8_0.gguf` (coding/agent) or `output-head-ja-cond-a20-q6_k.gguf` (chat/translate, no CVEC, `loop_passes=1`) + sampler `temp=0.7, top_p=0.80, top_k=20, min_p=0.05` + fixed `id_slot` system prompt (`ja_quality_scorer.py >= 0.90`).

### A7. MTP `draft_vocab_ja_code.bin` (`FR-Spec` 48K–64K) + `EVICT` Cutoff + `SAM` Cascade + `STRATA_MTP_WINDOW`
- **48K–64K Bilingual `FR-Spec` Draft Head ([arXiv:2502.14856](https://arxiv.org/abs/2502.14856)):** Trim `draft_vocab.bin` (`106,299` → `48K–64K`: byte/special + top 12K–16K JA/CJK + top 32K Code/EN, stripping 21,601 non-JIS CN + 6,807 Hangul). With `--mtp-q4 all`, 3-step Draft Head GEMV drops **`3.24 ms (515.3 MiB/step)` → `0.33–0.44 ms (52.7–70.3 MiB/step)`**, freeing **`88–121 MiB` VRAM** and removing the #1 decode Roofline blocker (`-1.0 GB/step`, **+18–25% decode**).
- **`EVICT` Adaptive Verify Cutoff *(Round 8, [arXiv:2605.00342v2](https://arxiv.org/html/2605.00342v2))*:** Offline-profile MoE verify latency `C(k)` (`k=1..6`) on RX 7800 XT; pick $k^\star = \arg\max \widehat{\mathbb{E}}[A(\mathcal{T}_k)]/C(k)$ (`<2 µs` CPU, `0 MiB` VRAM, `ΔKLD=0.0`). Automatically collapses JA (`accept ~0.50`) to `k*=1–2` while expanding Code (`0.76–0.90`) to `k*=3–6` (**+8–15% JA, +12–20% Code**).
- **`SAM-Decoding` + MTP-3 Cascade & `--draft-hybrid-agree N` *(Round 8, [ACL 2025](https://aclanthology.org/2025.acl-long.595.pdf), [Spizzerp](https://github.com/Spizzerp/qwen4-35b-a3b-r9700-radiance))*:** O(1) CPU Suffix Automaton on Zen 5 (`0 MiB` VRAM, `~30 MiB` RAM) + first-`N` token agreement gate with drafter + decoupled 8/16-row verify (**+25–60% on file edits & 29K rework**, `ΔKLD=0.0`).
- **Window & Sync:** Wire `STRATA_MTP_WINDOW=2048/4096` (`generate.cpp:3424`, `-0.25–0.40 ms/round`) + `skip_tail_sync` (`mtp.cpp:2089-2118`).

### A8. Real Zen 5 CPU Pool (`pool.cpp`) & Win11 Cold Startup (`14.63 s → 2.5–3.7 s`) *(Consolidated + Restored `86114ca7` 7.8)*
- **Production Zen 5 Pool (`pool.cpp`, `iq_avx512.cpp`, `expert_source.cpp`):** Do NOT wire `zen5_hybrid_scheduler.hpp` or SSE2 `zen5_expert_fastpath.hpp`. Apply: `STRATA_HOST_CORE=last` + `THREAD_PRIORITY_ABOVE_NORMAL` + EcoQoS off (`pool.cpp:1062`), `STRATA_ZEN5_FAST_POOL=1` (`ADAPTIVE_SPIN=0`), remove `wait_parked("after")` (`pool.cpp:1617`), batch `done_.fetch_add` (48 → 8 RMWs), `STRATA_IQ3XXS_TIER1_FAST=1` + `STRATA_KQ512_MIN=1`, and `MEM_LARGE_PAGES` in `expert_source.cpp:4520` (fixes `VirtualAlloc error 1314`).
- **Win11 Cold Startup (`14.63 s → 2.5–3.7 s`, 0-SSD):** `STRATA_GGUF_HEADER_CACHE_DISK=1` (`%LOCALAPPDATA%\Strata\gguf_header_cache_v1\`) + `STRATA_SKIP_LOAD_HASH=1` + close `MapViewOfFile` before `NO_BUFFERING | OVERLAPPED`; `STRATA_WIN32_ASYNC_IO=1` (`Win32AsyncBulkReader` IOCP QD=24–64 + 32–128 MiB Pinned Staging Ring skipping 37-slice `hipHostRegister` when `--pcie-frac 0`); `STRATA_WIN32_LARGEPAGE_PREFAULT=1` + `STRATA_WIN32_PVM_BLOB=1`; `STRATA_LAZY_COLD_EXPERTS=1` (`ColdSlotState`, `<0.3 ms` on-demand fallback).

### A9. Win11 25H2 / ROCm 10.2.0 Baseline, Zero-Drift Harness (`AGY-FULL-SUITE-WIN11.ps1`) & KLD Gate *(Enhanced Round 8)*
- **OS & BIOS:** HAGS OFF (`HwSchMode=1`), TDR `TdrLevel=3` + 60s, ReBAR (SAM) ON, VBS/HVCI OFF for benching, display on Ryzen iGPU (`OverlayMinFPS=0` if dGPU attached), ASPM/ULPS off, `GlobalTimerResolutionRequests=1` + 1 ms timer, `tools/strata_win11_os_tune.ps1` (`Disable-MMAgent -mc`, SysMain off, `0x5554`), fix `rx7800xt_os_mem_guard.hpp` (`26,112 MiB`). **SDMA Degradation:** force-kill leaves orphaned SDMA rings (`pre-filled` halves `8,000 → 3,600–5,250 MB/s`) → **full PC reboot required**; always allow `wddm_quiet_exit`.
- **Zero-Drift Win11 Suite (`tools/AGY-FULL-SUITE-WIN11.ps1` + `tools/agy_full_suite_ledger.py`):**
  - Clear `PROCESS_POWER_THROTTLING_EXECUTION_SPEED` & `IGNORE_TIMER_RESOLUTION` via `SetProcessInformation`; `PriorityClass=High` (never Realtime); unset `GPU_MAX_HW_QUEUES`.
  - Pre-flight PDH check (`<64 MiB` non-Strata VRAM, `0%` 3D/Copy) + live 500 ms abort if `Shared Usage > 32 MiB`, `Dedicated > 14.50 GiB`, or `Pagefile > 0`; Stage 3 SDMA canary (`pre-filled >= 6,000 MB/s`).
  - 90s thermal soak (`|ΔT_hotspot| <= 1.5°C`), direct `Global\HWiNFO_SENS_SM2` polling (500 ms) computing exact trapezoidal `J/tok` & `JPY/1M tok` (`31 JPY/kWh`), **interleaved ABABAB (`N=7`, discard pair 1, 20% trimmed median + 10,000-resample paired bootstrap 95% CI > 1.005)**.
  - Automated `base_w9` KLD JSON gate (`K:\Strata\kld\base_w9_logits.bin`): Default-OFF `ΔKLD == 0.0`, Gold `Mean <= 0.001` + `p99.9 <= 0.15` + `top1 >= 0.995`, Silver `Mean <= 0.005` + `p99.9 <= 0.40`.
  - Low-distortion kernel profiling: disable `VERIFY_PROFILE`/`MTP_PROFILE`/`DECODE_TIMING`, capture `.rgp` via `RadeonDeveloperServiceCLI.exe` + `RadeonDeveloperPanelCLI.exe`.

---

## Batch B — Core Kernel, Launch-Floor & Long-Context Breakthroughs (Wave 3–6)

### B1. True `mode 8` `IQ3_XXS` MoE Decode (`iq_kernels.cu`, `<= 72–96 VGPR`), RDNA 3 VOPD & MTP `Q4_0`
- **True `mode 8` + RDNA 3 ISA Tuning (`iq_kernels.cu`, `ΔKLD = 0.0`):**
  - `iq3_swar_neg` + `__umul24` (`v_mul_u32_u24`, halves `dp4a` `16 → 8`, `sgrid` `2 KB → 1 KB`) + carry-free `v_xad_u32` + `v_perm_b32` + `v_sad_u8`/`v_sad_hi_u8` (replaces 1/5-rate `v_mul_lo_u32`) + 2×–4× accumulator unroll (`acc0..acc3` honoring VOPD VGPR bank masks `DST:1, SRC0:3, SRC1:3, SRC2:1` for ~80% `v_dual_dot2acc_f32_f16` dual-issue).
  - `raw_buffer_load` (`__builtin_amdgcn_make_buffer_rsrc(..., 0x31004000)`) + 4-stage VGPR prefetch ring pinned with `__builtin_amdgcn_sched_barrier(0)` (70–90% peak GDDR6 BW) + `iq_ld64w`/`iq_ld32w` (VMEM `7 → 3`) + descending bit-exact DPP (`16→8→4→2→1`) + 0-bank-conflict 3-plane SoA LDS (`s_qs_lo`, `s_qs_hi`, `s_ds`).
  - Split `NTC == 1` `native_gu_fused_iq3xxs_nt1_kernel` (45 core VGPR → **72-VGPR bucket `<= 96 VGPR` = 16 waves/SIMD32**, `FUSE_MAX_NCOLS = 1` strictly).
- **MTP `Q4_0` Fallback Fix (`type 2`, `n_embd=2048, n_ff=512`):** Phase A (`Split<2>`, `STRATA_MTP_Q40_EXP8=1`); Phase B (`row_dot2_128_sub16<2>` + `row_dot_32_sub8<2>`, `STRATA_MTP_Q40_SUBWARP=1`, optional `STRATA_MTP_Q40_BLK32=1`).

### B2. Prefill MoE `5,500–6,400 tok/s` (`moe_fused_iq_q36.cu`, `rmtile` Patterns) & `+166.4 ms` BF16 GEMM Recovery
- **Unlock `gfx1101` Fused WMMA MoE & Raise `ubatch >= 1024..2048` (`+12–40%+`):**
  - Unlock `g11_wmma && !d.w12 && h11p_wanted()` (`moe_fused_iq_q36.cu:121, 138, 150`, `q36_engine.cu:2053`, `FQ::p1a_input`, `FQ::want_dm_f16`, `k_moe_out<bool D16>`). Raise MoE prefill micro-batch `ubatch=1024..2048` (`M=32..64`/expert vs `M=16` at 512) within `STRATA_PF_VRAM_CAP_MIB=2048` to lift WMMA utilization from 33% → 50–55%.
  - **RDNA 3 Single-Buffered LDS + `rmtile` Pattern (`STRATA_PF_NH_OPT=1`):** `TP=96`, `HLD=64` XOR swizzle (`31.00 KiB <= 32 KiB` = 4 waves/SIMD, 2× occupancy vs double-buffered 63 KiB → **+25% over hipBLASLt**, VGPR `252 → 205`), `GroupSize=8` 2D MALL swizzle (**+64%** on `gfx1100`), hardware SRD branchless tile loads, interleaved VGPR prefetch + `__builtin_amdgcn_s_setprio(1/0)` around WMMA bursts (**+27%**), 128 B nibble `ssign` LUT, and `nrows < 16` `STRATA_I8_IQ_DOWN` + Split-K.
- **Recover `+166.4 ms` `p16k` BF16 GEMM Gap (`~200–280 ms` potential):** `wmma_gemm.cu:545` → `gemm_wmma_rdna3_sb_64x128x64<__bf16>` + `N=1` (`wgi`) Wave32 DPP dot + `wsg+wsu` (`N=1024`) & `wik+wiq` (`N=640`) 2-output fusion + route thin matmuls (`ne11 <= 64, src0_ne[1] <= 128`) to `mmvf` instead of rocBLAS (+10–35%).

### B3. Dense/Shared 4-Stage Fusion, Inline `Q8_1` Epilogues & Verify Launch Cuts (`-210 to -240+ launches/tok`)
- **Bandwidth Profile:** Mandatory dense/shared = `1,405.09M` elems/tok (GDN 71.6%, QSA 19.4%, Shared 9.0%). Keep Shared Expert at **`Q8_0`** (`127.5 MiB`), GDN projections at **`Q6_K` (`-232.5 MiB`) / `Q5_K` (`-360.0 MiB`)**.
- **4-Stage Dense/Shared Fusion (`-1.2 to -1.8 ms/tok`, `ΔKLD = 0.0`):** S1 `rdna_mmvq.cu:704,710,752` + `rdna_q80_mmvq2`/`rdna_q6k_mmvq2`/`rdna_kq_mmvq2` (`-80`); S2 `rdna_mmvq_multi3` (`-20`); S3 `rdna_sh_gu_swiglu_q8` (`n_in=2048`) + router row 257 + `moe_combine` (`-120`); S4 `project_bf16_pair` (`-40`).
- **Verify Loop & Inline `Q8_1` Epilogues (`verify.cpp` + [nocthoughts.com](https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html)):** Producer-side `STRATA_QIL` (inline 8-lane Wave32 DPP `Q8_1` from RMSNorm/SwiGLU/`fused_gr_read_multi`/`gdn_step_norm_multi`, cuts standalone `quantize_q8_1` by -75%, `-84..133` launches); partial-residency `STRATA_LFUSE` (`-96..144`); 1-kernel `route_top10_hits_plan_doorbell_kernel` (`-96`); QSA `native_qsa_rms_norm_rope` HIP parity (`-40`); fuse `mm_alpha + dt_bias + softplus*ssm_a + mm_beta + sigmoid` and `SSM_CONV + state scatter + SiLU + Q/K L2 norm` (strict chronological summation order!).

### B4. Qwen4 Width-2048 Persistent HC (`fused_gr.cu`) & 60-CU Partial Megakernels (`rdna3_monomoe_contract.hpp`)
- **Mandatory RDNA 3 TDR Fix (`rdna3_monomoe_contract.hpp`):** Fix `SelfResetParityCounter` with `__hip_atomic_load/store/fetch_add(..., __HIP_MEMORY_SCOPE_AGENT)`, `arrive_intra_kernel()` (`expected + 1` anti-ABA), `tid==0` + `s_sleep(1)` + runtime occupancy clamp + 50 ms `wall_clock64()` watchdog.
- **Qwen4 `width=2048 / rank=256` Specialized HC + `HC_PERSIST` ([Spizzerp](https://github.com/Spizzerp/qwen4-35b-a3b-r9700-radiance), `fused_gr.cu:4843-5338`):** Verify/instantiate dedicated `2048/256` 1–16 row HC kernels (+4–8% decode). Replace `s_memrealtime` abort with `wall_clock64()`, 56-CTA work-stealing, Phase-A `R_out`, `STRATA_QFUSE` (`q8_cnt` zero-init), and **`STRATA_HC_REQ8`** (W8A32 in `fused_gr.cu`, `STRATA_GR_RDNA=0`, L0–1/L38–39/MTP BF16, `647.5 → 367.5 MiB/step`, KLD `<= 0.004`).
- **3 Layer-Level Megakernels (`-2.8 to -4.1 ms/round`):** `k_persistent_moe/gdn/qsa_layer` (`~450–560 → ~90–100 launches/round`, `<1.2 ms` each).

### B5. Dynamic GPU LoRA Fallback (`<= 24 VGPR`) & Wave32 Non-Greedy Sampling (`sampler.cu`)
- In-graph GPU LoRA (`verify.cpp:3375`, 1 WDDM sync), `B_T[R, V_pad]` Warp-per-Token LDS `proj_b` (`<= 24 VGPR`, ~58 µs at `T=8`), 2-pass `proj_b + argmax_pass1` + NaN-guard fusion (`-15.16 MiB` DRAM read).
- Non-greedy sampling: add `gfx11` to `verify_kernels.cu:1321-1350`, graph-captured `m_params_`, `STRATA_SPEC_PROB=1` + `STRATA_SPEC_MIN_TEMP=0.7`, and **Fused Wave32 Top-20 Bitonic + 1-Bit `ja_soft_guard` (`STRATA_SPEC_TOPK20_FUSED=1`)** (`30.31 KiB` resident vs `970 KiB` H2D spike, `0.070–0.108 → 0.035–0.048 ms`, MTP `dvocab_` sync + code-fence clamp).

### B6. GDN 30-Layer Prefill, Decode (`uint4×4-RG` DPP), Zero-Copy Spec Rollback (`SpecLA`/`ReplaySSM`) & `STATETIER` Checkpoints *(Enhanced Round 8)*
- **GDN Decode (`fused_gdn.cu`):** `uint4×4-RG` Wave32 DPP + `Split-2` (LDS `5,392 → 1,072 B`, barriers `4 → 2`, fuse `out_norm` `-30..60` launches, single R+W across all `T=4` MTP verify tokens).
- **Zero-Copy Speculative GDN Rollback *(Round 8 — kills 118 MB state copy!)*:**
  - **`SpecLA`** ([arXiv:2607.16673v1](https://arxiv.org/html/2607.16673v1)): Cache compact `(k_t, v_t, α_t, β_t)` update factors (`~1–4 MiB` total vs `118 MB`, **128× smaller**) and apply accepted path lazily at next verify while state slice is in LDS (`2.74–4.28×` faster recovery, `ΔKLD=0.0`).
  - **`ReplaySSM`** ([arXiv:2610.13778](https://arxiv.org/abs/2610.13778)): Periodic FP32 checkpoint + input ring buffer → **O(1) pointer rollback**, halves steady-state GDN HBM writes.
- **GDN Prefill (`kernels.cu`):** Wire `rdna3_swizzle_tile_id<8>` in `gdn_wmma_scan_split_kernel` (`L2377/2391`), `gw_load` double-buffer + `GW_AHEAD=3` + `gdn_out_norm` fusion, fix `STRATA_GDN_MMA=1` via `gdn_conv_l2_h16_kernel<OUT_BF16=true>`, **FlashQLA** ([arXiv:2611.32039](https://arxiv.org/abs/2611.32039)) + **Stable GDN-2** ([arXiv:2611.34051](https://arxiv.org/html/2611.34051v1)).
- **Turn-Boundary Checkpoints (`conversation_state.cpp`) *(Round 8)*:** Lift HIP `ckpt_async`/`ckpt_gather` blockade (`L237-260`). Adopt **`STATETIER` ("Run Exact FP32, Rest Compressed INT8")** ([arXiv:2612.07603](https://arxiv.org/abs/2612.07603)): keep 1 exact FP32 running state (`61.4 MiB` VRAM), compress resting checkpoints along value axis to INT8 (`16.4 MiB` RAM = `3.74×` smaller, ~62 turns/GiB, `~0.000` KLD drift). Pair with **`FrontierReplay`** ([arXiv:2611.26020v1](https://arxiv.org/html/2611.26020v1), exact turn/tool-boundary checkpoints, `1.42–7.69×` lower TTFT) and **`Tail-Replay`** ([NeurIPS 2026W](https://openreview.net/attachment?id=9bodvMSCwD&name=pdf), 5–10% suffix replay fallback for mid-turn edits, 0 MiB extra RAM).

### B7. QSA Wave32 (`v_dot8_u32_u4`), Zero-Sync INT8 Indexer, RoPE-64 KV & `NOSI`/`LeanSparse` Offload *(Enhanced Round 8)*
- **QSA Prefill & Decode (`qsa_prompt_attn.cu`, `qsa_pattn.cu`, `qsa_decode_attn.cu`, `kv_q4.cu`):**
  - Lift `v_q4 == nullptr` (`qsa_pattn.cu:503`, `qsa_prompt_attn.cu:2549, 2601`), `KV_MODE=3/4` WMMA + `ps_value_d4_kernel` (+15–17%), `ds_read_b128` + `v_perm_b32`, `QsaRowUnion` (`M=16`), `53 → ~37 VGPR` + `__launch_bounds__(128, 4)`, zero-LDS `fwht256 + kv_append_q4` fusion (`-7.86 GB` at 192K).
  - **Lossless `v_dot8_u32_u4` Wave32 Q4 FlashAttention *(Round 8, [nocthoughts.com](https://nocthoughts.com/2026/12/04/navi21-gfx1030-rocm-hip-optimizations-for-llama-cpp.html))*:** Pack `Q` into nibble planes once in O(1) prologue, compute `((uhi<<4)+ulo) - (sw<<7)` directly on raw `Q4_0` V tiles with zero FP16 staging (**-32.2% FA time**, `ΔKLD=0.0`).
  - Decode Split-K: `sp[G][CHUNK+1]`, `reduce8_wave32_dpp` (`<= 56 VGPR`), CU-multiple `nsp=30/60` (`60/120` blocks vs 66-block 55% CU util) + `attn_merge_splitd_v2`, `load8_q8` hoist, `n_q >= 4` Small-M WMMA. *(Note: [Niko1221/Strata#8288](https://github.com/Niko1221/Strata/issues/8288) confirmed QSA decode attention takes 27% of a step even at `<1K` ctx on `gfx1100` — huge leverage here!)*
- **RoPE-Aware KV Compression + Sink/Local Guard:** Pin `64 sink + 256 local` tokens in FP16/Q8 (`+5 MiB`, [BreadthKV](https://arxiv.org/html/2610.05685v1)). Exploit Qwen4's `partial_rotary_factor=0.25` (**64 RoPE / 192 NoPE**): keep RoPE `d=0..63` in INT8/4–6 bit and NoPE `d=64..255` + V in 3–4 bit (`Octave K3V4` / [Block-GTQ](https://arxiv.org/html/2606.24033v1), 256K KV **`2,040 → 1,250–1,401 MiB`**, needle 3/3).
- **`NOSI` + `LeanSparse` + 3-Tier Offload (256K–1M, `ΔKLD = 0.0000`) *(Round 8, [EMNLP 2026](https://aclanthology.org/2026.emnlp-main.279.pdf), [arXiv:2611.04671](https://arxiv.org/pdf/2611.04671))*:** QSA exhibits `<20%` step-to-step block churn (`16 MiB` active/step). Pin a **`256 MiB` GPU hot-cache** (`32K` tokens) + `80–160 MiB` 4-bit/INT8 VRAM Indexer (`QsaIdxBlockInt8Fp16`, 1-WMMA Coarse `17.4 KiB` LDS + GPU Radix `d_t_lb` + FP32 re-rank on 1–3%, 0 host syncs) + ping-pong dual-buffer prefill streaming; keep cold KV in Large-Page RAM (`~3.2 MiB/tok` PCIe = **`0.13 ms/tok`** hidden behind MoE/GDN). Frees `+1.25 / +1.76 / +3.80–3.91 GiB` at 192K/256K/512K.

### B8. Async MoE Prefetch (`Fate` + Sliced `hipHostRegister`), PLE `+96 ms` Fix & `q4lite` Backports *(Enhanced Round 8)*
- **Zero-KLD Cross-Layer Prefetch & Same-Layer Miss Overlap *(Round 8)*:**
  - Fix Windows HIP `STRATA_ADAPT_OVERLAP=1` via **256–512 MiB sliced `hipHostRegister`** ([Strata#5738](https://github.com/Niko1221/Strata/issues/5738), respecting `STRATA_ARENA_PIN_GIB=8`).
  - **Same-Layer Miss Overlap ([Specter](https://arxiv.org/html/2511.14102v3)):** Fire `hipMemcpyAsync` for cold misses on SDMA stream *before* launching Shared Expert MLP + hit experts (`100–180 µs` hides 1–2 cold misses/layer).
  - **Cross-Layer Gate Lookahead ([Fate](https://arxiv.org/html/2502.12224v2)):** Project layer $L$ hidden state through layer $L+1$ gate weights (`~1–2 µs`, 97.15% accuracy, `ΔKLD=0.0`) into a fixed `32–64 MiB` staging ring during layer $L+1$ GDN/QSA (`200–400 µs` hides 4–6 misses).
  - **Ryzen 7 9700X AVX-512 Burst-Miss Fallback ([FreeToken](https://www.biton.co.jp/blog_77.html), `llama.cpp #30966`):** Compute `>= 3` burst misses on 9700X AVX-512 in parallel with GPU hits and push `8–16 KB` outputs back via ReBAR/pinned staging.
- **20.5B Engram (`PLE Q5_1`, `14.31 GiB`) & `ZipfHotTable`:** Keep `Q5_1` (`+0.0006` KLD Gold) for 256K; reserve `PLE-CP2` (`5.01–5.07 GiB` 8-head/Trellis) for 512K/1M. Fix single-threaded `PleIo::Direct` (`ngram.cpp:801-848`, `+96 ms`) via 8-thread zero-copy `ram_table` + AVX-512 + `MEM_LARGE_PAGES` or `gather_raw_rows()` (`Q5_1` H2D `160 → 30 MiB`) + GPU dequant; add `ZipfHotTable` (`256–512 MiB`, 60–75% hit) and fuse Layer-2 (`blk.1`) PostOps `7–8 → 2` kernels.
- **`q4lite` → GGUF Backports (85/15 Split):** P0 `Q4Mtp KvElastic` (`-496 MiB` @ 256K), `q4_router` 1-kernel fused + native BF16 router/GDN `a/b` (`-47.7 MiB`); P1 `STRATA_PLE_EAGER_OVERLAP=1` + `STRATA_VERIFY_EAGER_OPT=1` (`rollback_async`), `q4_mtp` Wave32 & `k_i8_dir`.

### B9. Training-Free Adaptive MoE Routing (`< 88%` Residency) & Multi-Objective `Optuna` Auto-Tuner *(Enhanced Round 8)*
- **Adaptive Routing (`route_qwen4_adaptive_k`, `STRATA_Q4_ADAPT_ROUTE=1`):** Keep `OFF` at `>= 88%` residency. Below `88%`, fix `NE==512` & `eid==-1` bugs (`verify_kernels.cu:1741`), bypass L0–1/L38–39 & $H_{\text{norm}} > 0.95$, Stage 1 SMoE $S_9$ substitution ($\alpha=0.20$) + Stage 2 `8→6` drop with original $Z_8$ renorm (`+12–26%` at 60–78% residency, `ΔKLD <= 0.003`).
- **Multi-Objective `Optuna` Search (`tools/optuna_tune.py`) *(Round 8)*:** TPE/NSGA-II over `STRATA_PF_VRAM_CAP_MIB`, `TENSILE_SOLUTION_SELECTION_METHOD`, `TENSILE_PERSISTENT_*`, `n_ubatch`, and kernel tile macros. Use 3-way prompt/ctx split (search 4K/32K, validate 64K/128K, judge 256K + `base_w9`), worst-case-weighted objective `0.7*geomean + 0.3*min` across `T=1,2,4,8`, and Pareto front `(decode tok/s, prefill tok/s, JPY/1M tok)` (**+4–10% tok/s, -5–12% JPY/1M tok**).

---

## Batch C — E2E System, Token Efficiency, Multi-Agent Batching, Grammar, EXL3 & Frontier Packs (Wave 7+)

### C1. Desktop App & `--serve` E2E Latency Tax Audit (`-140–350 ms` Short / `-350–1,200 ms+` Long) *(Restored `86114ca7` 7.6)*
1. **P0:** `app/host/src/lib/store.ts:2415-2419` (`queueText` 90 ms leading-edge flush + rAF); `TCP_NODELAY` (`server.py:7365`, `index.mjs:1139`, `llm-shape.mjs:301`, `main.rs:488`, `-40–200 ms`); 3× → 1× Jinja2 render + binary `GENB` pipe (`server.py:2791, 5721-5728`, `-150–800 ms+` @ 128K–256K).
2. **P1:** `probeStrata()` 20s cache (`inference.mjs:68-100, 210`, up to `-1,800 ms`); `res.flushHeaders()` + proxy pass-through + urgent status (`index.mjs:2632`, `llm-shape.mjs:292`, `status.mjs:75`); cache `applyMode()` & skip redundant `/v1/messages/count_tokens` (`agent-bridge.mjs:494, 678`, `context-fit.mjs:46`).
3. **P2:** `STRATA_AGENT_IDLE_MS` `15m → 60m` + focus pre-warm; defer WebView2 `LOW` memory (`shell.rs:260`).

### C2. Multi-Turn `--serve` Cache Safety, `BSlot` & Continuous Batching (`B=2–4`) *(Consolidated + Restored `86114ca7` 7.10)*
- **0-Code `--serve` Flags:** `--conversation-cache-rewind-keep 4096`, `--prompt-cache-tail/spread/root`, `--conversation-cache-min-tokens 2048`, `--adapt-async 1`, `STRATA_PARK_HOST_MEMCPY=1`, `STRATA_PARK_COPY_THREADS=8`.
- **Cache-Safe Alignment:** Empty-think guard (`chat_template.jinja:119`), unified `ToolMarkupHold` retry, `Service.reasoning_budget()` mapping with fixed prefix + `HOLD_KEY`, deterministic `sorted(tools)` (`frontend.py:554-576`), `#1013` fix, append-only `<think>` during tool loops (batch-strip at `>=85%`).
- **`BSlot` (`generate.cpp:16266`) & Continuous Batching (`B=2–4`):** POD `think_budget`/`phase_tracker`/`slot_sp` (0 graph recaptures). With `--batch-mtp` + `STRATA_COALESCE_PREFILL=4` + `STRATA_BATCH_GDN_GROUPS=1` + `STRATA_QSA_SLOTS=1`: **`ja`** `109.7/126.4 → ~180 (B=2) / ~225 (B=3) / ~210–245 tok/s (B=4)` (**halves electricity `16.64 → ~7.5–8.5 JPY/1M tok`**); **`code`** `161.0 → ~250–290 tok/s`. Safe 0-SSD KV: 4-tab 32K, 2-tab 128K/256K (`--kv-resident 32768`).

### C3. Zero-Overhead Telemetry, Thinking Reduction (`30–60%`), SoT, `Control Vector` & `Pareto-v1` Gate
- **`DecodePhaseTracker` (`phase_sampling.hpp`, `generate.cpp`, `server.py`):** Exclusive `Think > ToolCall > Answer` (`<1 µs`), fixes `server_parts/core.py:393`, adds `--telemetry-json`, `DONE`/`BDONE`, `Server-Timing`, `STRATA_TELEMETRY_LOG`.
- **Verified Qwen4 IDs (`248,320`):** `<tool_call>=248058`, `</tool_call>=248059`, `<think>=248068`, `</think>=248069` (trigger strictly on generated IDs; PUA sanitization in `frontend.py`; clamp via `bound_accepted()`).
- **3-Tier Zero-Rollback `ThinkingBudgetController`:** Tier 1 4 B `d_logit_bias[248069]` quadratic ramp + hierarchical `boundary_ids`; Tier 2 12 B confidence/loop exit (`ngram=8, rep=3`); Tier 3 pre-tokenized `force_close_ids`.
- **Safe Hesitation Suppression + EN/Symbolic SoT + 0 ms `Control Vector`:** Soft penalty `-1.5f..-3.5f` on multi-char tokens only (never single kanji); EN/Symbolic SoT inside `<think>` + JIS Japanese answer (**~75% thinking token cut**, `0.863–0.906` MTP accept = **1/7–1/12 thinking time**); 0 ms `Control Vector` × `StratEdit` ([arXiv:2612.04220](https://arxiv.org/abs/2612.04220), layers `28–38`, `project`, scale `0.70–0.90`, `KL_tok <= 0.08`).
- **`strata-qwen4-pareto-v1` (`tools/bench_pareto_qwen4.py`):** 18 deterministic cases (6 JA, 5 Code `python -I`, 5 Reasoning/Tool, 2 Multi-turn), hard non-regression gates (`ΔQ >= -2.0 pt`, 0 new CN leaks, `VRAM <= 14.50 GiB`, `pagefile == 0`).

### C4. Prefix-Safe Coding Agent Input Compression (`40–70%` Token Cut) *(Restored `86114ca7` 7.5)*
- Never rewrite past turns mid-session (98–99%+ prefix hit). Layer 0 immutable lock (`STRATA_PREFIX_STRICT=1`, tail `call_mcp_tool`); Layer 1 pre-insertion (`STRATA_AST_OUTLINE_TOOLS=1`, `STRATA_TOOL_COMPRESS=1` Delta Read / failure-only logs / `>12 KB` spill, CPU ONNX Int8 on raw NL docs only — never LLMLingua-2 on code/multi-turn); Layer 2 deferred batch observation masking + `<think>` batch-strip (`>=12K–16K`) + `strata_prefix` re-pin.

### C5. Zero-Idle-Cost Triggered Grammar (`XGrammar-2` + `GaaD` via `kSrcGrammar = 3`) *(Consolidated + Restored `86114ca7` 7.7)*
- `30.31 KiB` bitmask (`485 × AVX-512`), `IDLE` (`nullptr`, 0 cost in normal text/`<think>`) → `ACTIVE` on `<tool_call>`/`</think>`, 10–40 µs Zen 5 overlap, `GaaD` on `kSrcGrammar = 3` (`q4_draft.hpp:31`), CoW rollback + Jump-Forward (**1.8–2.5× tool-call speedup**, unlocks `stream_buffered: False`).

### C6. Speculative Frontier: `CascadeRouter`, `DFlash-2`, LoRA-Aligned MTP Distillation & Shallow Tree *(Enhanced Round 8)*
- **`CascadeRouter` + `UnbiasedAdaptiveSpecController` (`sam_drafter.hpp:256-331`):** `STRATA_ADAPTIVE_SPEC_LEN=1` + `STRATA_SAM_CASCADE=1` (`numeric → Suffix → ShadowSam`, `mtp_deferred`/`df2_deferred`).
- **LoRA-Aligned HASS / Top-20 MTP-3 Distillation *(Round 8, [arXiv:2408.15766](https://arxiv.org/abs/2408.15766), [arXiv:2605.30580v2](https://arxiv.org/html/2605.30580v2))*:** Offline distillation of MTP-3 head against the LoRA-merged target lifts JA acceptance from `0.50 → ~0.70+` (**+20–35% JA decode**, `0 MiB` VRAM).
- **`DFlash-2` (`RadixArk`) & Shallow Tree:** `ja` stays MTP-3; test `DFlash-2` on `code` only at `--spec 6 + EM7 + --q4_0-selector` (`AL >= 3.44`), fixing `draft_tap="block-input"` (`generate_cli.hpp:459`), `STRATA_DF2_HIP_GRAPH`, `host_alloc_guarded`, `N_=2048` (`dflash2.cpp:803-804`). Tree verification capped at Shallow Binary Tree (`<= 6–8` nodes) using SpecLA chain-decomposed V-tiled LDS kernel.

### C7. 100% VRAM Residency Quantization (`GSQ-RCO IQ2_S`, `EXL3 2.0–2.2 bpw` RDNA3 HIP, `SQ-RX7800XT`) & Local SimPO+RLVR *(Enhanced Round 8)*
- **Immediate GGUF 100% Residency Test:** Benchmark `ISTA-DASLab GSQ-RCO IQ2_S` (`11.06 GiB` GPU, **100% resident in 14.50 GiB WDDM**, `+15–25%` decode, `95.3%` 5-bench avg) or custom `2.45 bpw` RCO (`<= 10.4 GiB`, `down >= 1 tier above gate/up`, `ΔKLD=0.0` kernel parity), or Dual-GGUF Cold-Tail (`10.477 GiB`, 84.19% mass in `IQ3_XXS`, `ΔKLD <= 0.00286`).
- **Highest Quality-per-GiB (`<= 10.5 GiB`) — Native RDNA 3 HIP `EXL3` *(Round 8)*:** `Mia-AiLab/Qwen4-35B-A3B-EXL3-2.0bpw` (`10.46 GiB` VRAM) achieves **`0.07526` BF16 KLD / `91.79%` Top-1** — matching `UD-IQ3_XXS` (`0.0760` at `14.4 GB`) at 100% residency! Clean-room MIT port of `exl3_rdna3*` ([exllamav3#543/#547/#548](https://github.com/turboderp-org/exllamav3/issues/543): `v_sad_u8` + `v_dot2_f32_f16`, kernel ΔKLD `3.8e-5–8.4e-5`) + `CarouselAether/rocm_exl3` fused `moe_decode` (+5–15% net decode vs 85.6%-resident `IQ3_XXS`).
- **Custom `.strata` (`SQ-RX7800XT` Profile B/A) & Local `lm_head` SimPO+RLVR:** Frozen 35B backbone, cached $h_t$, fixed-baseline KL vs `base_w9`, re-bake via `merge_lmhead_lora_to_gguf.py`.
- **Opt-In 4096-Token QSA Indexer (`--qsa-indexer 4096`) & `OCTOPUS` 2.5–3 bit KV Codec *(Round 8)*:** `--qsa-indexer 4096` pushes Q3 long-context NIAH `~92% → 100%` at ~5% speed cost; `OCTOPUS` ([arXiv:2605.21226](https://arxiv.org/abs/2605.21226)) shrinks 512K KV to `~1.57 GiB`.

### C8. Qwen4 Vision Tower (`0.45B`) Zero-Idle-Cost On-Demand Design
- Remove 4 permanent/idle leaks (`q4_main.cpp:375`, `q4_vision.hpp`, `server.py` 120s, prefill overlap). **Mode A (Default):** Zen 5 AVX-512 CPU on-demand (`HIP_VISIBLE_DEVICES=-1`, `T=768`, `+1.02 GiB` RAM, 0 MiB VRAM, immediate unload). **Mode B (Opt-In):** Phase-exclusive GPU `Q8_0 mmproj` (`~460 MiB`, shrink → encode → reclaim → restore).

### C9. Evolutionary Kernel Synthesis (`ShinkaEvolve`) & Custom `TensileLite` (`gfx1101`) *(Round 8)*
- **`ShinkaEvolve` (`tools/shinka_hip_evolve/`):** Constrain `EVOLVE-BLOCK` strictly to schedule, LDS swizzle, prefetch distance, and Wave32 reductions inside a fixed RDNA 3 WMMA/dot skeleton (prevents naive-loop collapse per [K-Search](https://arxiv.org/html/2602.19128v2)), with compile + `max_abs_err <= 1e-3` + `base_w9` KLD gate (**+5–18%** on custom kernels).
- **Custom `TensileLite` YAML (`gfx1101`):** Only if `M=1..8, N=248320/512/640, K=2048` saturates `<65%` BW after A3 offline tuning — synthesize `16x64`/`16x128` + `GSU=4..16` assembly kernels into opt-in `K:\Strata\tuning\custom_hipblaslt\`.

---

## Batch-HW — Post-Kernel Hardware Power-Efficiency & `JPY/1M tok` Profiles (`31 JPY/kWh`) *(Round 8)*

*Execute strictly **after** freezing kernel PRs so clock/FCLK changes never confound A/B kernel deltas.*

- **RX 7800 XT (`gfx1101`) Windows 11 Tuning:** Classic MPT is blocked on RDNA 3 (SPPT signature lock). Combine Adrenalin **`-10%` Power Limit + Manual Max Core Clock Cap (`1950 MHz`) + `1065–1070 mV` + VRAM `2580 MHz + Fast Timing`**. **Critical Win11 Caveat:** Leave Global Adrenalin VRAM at stock (prevents Win11 RDNA 3 cold-boot freeze) and apply VRAM OC strictly via a **per-app Adrenalin profile** bound to `strata.exe`. Validate every profile against `ΔKLD <= 0.001` to catch silent GDDR6 ECC retries or FP16 SDC before TDR.
- **Ryzen 7 9700X + 32 GB DDR5-5600:** Single-CCD Zen 5 has one `32 B/cycle` GMI3 read link — stock `FCLK 2000` bottlenecks cold-MoE/PLE reads at `64.0 GB/s` (below DDR5-5600's `89.6 GB/s`). Raise **`FCLK 2000 → 2133–2200 MHz`** (`UCLK=MCLK 1:1`, `vSOC <= 1.15–1.20 V`, `tREFI 50000`, `tWR 48`, `tRTP 12`, `tRRDS/L/tFAW 8/12/32`) for **`+6.7–10%` real CPU streaming BW**. Set **`PPT = 65 W`** (Optimal Efficiency) or **`50 W`** (Silent/Night) + All-Core **`CO -15..-20`** (avoid `105W` cTDP's `+40%` power for `+6%` gain).
- **Quantitative Sweet-Spot Profiles (`31 JPY/kWh`, HWiNFO64 `GPU TBP + CPU Pkg + 35W Platform / 0.90 PSU`):**
  - **Optimal Efficiency (Recommended Daily — `1950 MHz` GPU / `2580 FT` VRAM / `65W` CPU / `FCLK 2133`):** Strict Pareto win over `212W` stock baseline — **`+6.0%` faster** in both blended hybrid (`42.0 → 44.5 tok/s`) and pure MoE decode (`58.0 → 61.5 tok/s`) while cutting electricity cost **`-13.7% to -19.7%`** (`53.53 → 43.00 JPY/1M` hybrid; `25.07 → 21.63 JPY/1M` pure decode; `4.37 → 3.95 JPY/1M` prefill).
  - **Silent / Night (`1750 MHz` GPU / `2514 FT` VRAM / `50W` CPU):** Cuts cost **`-19.1% to -25.9%`** (`39.69 JPY/1M` hybrid / `20.28 JPY/1M` decode) at `138–187 W` wall power.
  - Ship versioned opt-in `.xml` profiles (`strata_max.xml`, `strata_eff.xml`, `strata_night.xml`) + HWiNFO64 SM2/CSV cost verifier.

---

## Appendix — Qwen4-35B-A3B Roofline Summary & Investigation Provenance Log

### Qwen4-35B-A3B Exact `T=1` Traffic (`2,298 MB` @ 32K) & Targets (`gfx1101`, 212W PPT)
- **Traffic Split (`T=1`, 32K, `IQ3_XXS` + `--kv k8v4`):** GDN Proj `694.8 MB` (30.2%) · `lm_head` `413.2 MB` (18.0%) · MoE Routed `396.4 MB` (17.2%) · 4-Stream HC `336.5 MB` (14.6%) · QSA+Idx Proj `196.4 MB` (8.5%) · GDN State R+W `125.8 MB` (5.5%) · Shared+Router `107.6 MB` (4.7%) · QSA Sparse KV `17.0 MB` (0.7%) · QSA INT8 Blk-4 Indexer `10.5 MB` (0.5%; `83.9 MB` @ 256K = only `-3.1%` scaling impact).
- **Prefill `p16k`:** `5.71 GFLOPs/tok` → baseline `3,904 tok/s` = `22.3 TFLOPS` (only **33.2%** of 212W WMMA `67.1 TFLOPS`).

### Investigation Provenance Log
- **2026-12-07 (Rounds 1–7 + Restored `86114ca7`, 80 subagents):** Initial ledger/SOTA audit (`eb8d43a3`), deep-dive specs (`7c20d23b`), measured-data forensics (`e610baa7`), root-cause & token-efficiency (`a4efeae1`), integration/VRAM simulator (`b6a0d943`), restored System-Side Section 7 (`86114ca7`), QSA/GDN/Engram/Master Matrix (`8cab60a5`), and Round 7 GDN/QSA/AMDGPU/Win11 DMA/AGY Suite (`6e9ade0a`).
- **2026-12-08 (Master Consolidation, `b3ad7c77`):** Restored `86114ca7`, deduplicated Rounds 1–7, and reorganized into Batch A → B → C on PR #24 (`docs/reorganize-rx7800xt-blueprint`).
- **2026-12-08 (Round 8 — 10 parallel frontier subagents, Qwen4-35B-A3B exclusive):** Integrated Dec 2026 competing AMD RDNA breakthroughs (`Strata EXL3 AMD`, `SmallTide v0.3.1`, `radiance 2.5.0 + 6 patches`, `Avalon #93` ROCm 10.2 LDS-wait bug, `nocthoughts.com` 14 HIP patches + 5 negative ablations), RDNA 3 ISA/VOPD/SRD/single-buffered LDS/MALL (`dlc` vs `slc`), Win11 WDDM 3.2 `hipGraph` PAL root causes (`#13246`, `#16277`, `#12535`, `#16035`, `TheRock#9297`), 2026 MoE quantization (`GSQ-RCO IQ2_S` + `EXL3 2.0 bpw` `0.075` KLD @ `10.46 GiB`), `Fate`/`MoE-CORE RHAC`/`Specter`/`FreeToken` prefetch & sliced `hipHostRegister`, `SpecLA`/`ReplaySSM` zero-copy GDN rollback + `EVICT` + `SAM-Decoding` + LoRA-aligned MTP distillation, `STATETIER`/`FrontierReplay`/`Tail-Replay`/`NOSI`/`LeanSparse`/`Block-GTQ`, `Batch-HW` RX 7800 XT + 9700X `FCLK 2133` `JPY/1M tok` Pareto profiles, Qwen4-35B-A3B exact Roofline (`185–215 ja / 235–275 code / 5,500–6,400 p16k`), and `hipBLASLt 1.5.0` cache + zero-drift ABABAB/`HWiNFO_SENS_SM2`/`Optuna`/`ShinkaEvolve` CI.
