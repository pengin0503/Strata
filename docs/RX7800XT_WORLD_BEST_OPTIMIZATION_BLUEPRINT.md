# RX 7800 XT (`gfx1101`) World-Best Optimization Blueprint (2026-12-07)

> **Living Investigation & Architecture Document** (`pengin0503/Strata`, branch `rx7800xt-opt`)
> Baseline: `SC117 GSQ-RCO IQ3_XXS + PLE Q5_1` (`8,768 slots`, `14848 MiB` WDDM cap) — `ja` **`126.42 tok/s`** (no LoRA) / **`109.73 tok/s`** (GPU LoRA), `code` **`161.03 tok/s`**, `p16k` **`3,904.19 tok/s`**.
> This document collects **verified bottlenecks, untested/dormant assets, and concrete next-generation optimization designs** across all subsystems. Append future research findings here.
> **Rule:** Never re-test confirmed dead ends in `docs/RX7800XT_MEASURED_LEDGER.md`. Keep all new optimizations opt-in (`ΔKLD = 0.0` or `≤ 0.004`).

---

## 1. Stage 1 — Quick Wins & Dormant Assets (Zero/Minimal Code Risk, `ΔKLD = 0.0`)

### 1.1 Fix Critical CMake / ROCm 10.2 HIP Build Bugs (Free Speedup + Spill Visibility)
- **Bug 1 (`engine/cmake/hip_backend.cmake:159-163`):** `STRATA_HIP_GFX1101_FAST_CODEGEN` passes multiple `-mllvm;-amdgpu-...` entries without `SHELL:` prefix. CMake deduplicates `-mllvm`, silently dropping/corrupting `-amdgpu-function-calls=false`, `-amdgpu-kernarg-preload-count=16`, and `-amdgpu-dpp-combine=true`. Fix by wrapping each pair in `"$<$<COMPILE_LANGUAGE:HIP>:SHELL:-mllvm -amdgpu-...>"`.
- **Bug 2 (`engine/cmake/backends/hip.cmake:38-42`):** `strata_pf_own` (6 prefill MoE `.cu` files: `moe_fused.cu`, `moe_fused_iq.cu`, `moe_fused_iq_q36.cu`, `moe_f16_kq.cu`, `moe_p1a.cu`, `moe_helpers.cu`) does **not** link `strata_hip_runtime`, so zero `gfx1101` codegen flags or `STRATA_WMMA_GFX11=1` reach prefill MoE kernels! Fix by linking `strata_hip_runtime`.
- **Bug 3 (`engine/CMakePresets.json` `hip-win11-gfx1101-zen5`):**
  - Enable `STRATA_HIP_NO_OFFLOAD_LTO=ON` (`-fno-offload-lto`, prevents ROCm 10.1/10.2 Full LTO VGPR bloat).
  - Enable `-DSTRATA_HOST_ZEN5=ON` (`/arch:AVX512 /clang:-march=znver5`, currently OFF by default!).
  - Add free `gfx1101` flags: `SHELL:-mllvm -amdgpu-unroll-threshold-local=600`, `SHELL:-mllvm -amdgpu-use-aa-in-codegen=true`, and file-scoped `-fgpu-approx-transcendentals -fno-math-errno` on the 14 `native_*.cu` files that already get `--use_fast_math` on CUDA (keep `-ffp-contract=off` on `elementwise.cu` & `quantize_act.cu`).
  - Selective A/B: `-mcumode` on GEMM TUs (`wmma_gemm.cu`, `hip_unsloth_wmma.cu`, `strata_pf_own`); `SHELL:-mllvm -amdgpu-sched-strategy=iterative-minreg` only on TUs where `-Rpass-analysis=kernel-resource-usage` reports `VGPRs Spill > 0`.
  - Add diagnostic option `STRATA_HIP_REPORT_RESOURCES` (`-Rpass-analysis=kernel-resource-usage`) + `llvm-objdump --amdgpu-kernel-metadata` spill checker.

### 1.2 Fix WDDM DXGI Budget Double-Deduction (`expert_cache.cpp:749`, `device.cu:296-319`)
- **2 Root Causes:**
  1. `expert_cache.cpp:749` computes `used_b = total_b - free_b = U_eff + (T - B)` and compares against `safe_cap_b` (`14848 MiB`), double-counting DWM/WDDM reserve `(T - B)` (~0.8–1.2 GiB).
  2. `device.cu:310-318` (default `STRATA_WDDM_ANTI_SAWTOOTH=0`) subtracts `withheld = T - B` from `hipMemGetInfo`, double-counting PAL/desktop usage.
- **Exact Formula:** Add `query_wddm_effective_usage(used_out, budget_out)` in `device.cu` returning `U_eff = U_dxgi - P`. Clamp default free to `min(F_hip, max(0, B - U_dxgi))` and compute `usable_free = max(0, min(B, safe_cap_b) - U_eff)`.
- **Expected Gain:** Recovers **0.8–1.2 GiB** (~600–900 experts), lifting physical residency **85.6% (8,768) → 91–94% (~9,350–9,650 / 10,240)**.
- **DeviceArena Wiring (`device.cu:432-464`):** Extend `WddmDxgiReclaimTracker` to `for_device(int ordinal)` (16-device array); call `on_alloc(capacity_)` after exception-safe `poison_` init and `on_free(capacity_)` when `cudaFree == cudaSuccess`.
- **Per-Layer `MiraHotStageCache` + Pinned Staging Ring:** Partition slots per layer `[global_lo[l], global_hi[l])` (100% size-safe for `open_sized`), use **zero-copy logical `kHot`/`kStage` tag swap** on promotion, fix silent truncation at `expert_cache.cpp:1033` (`bytes > cap` returns `false`), and use a `K=4` Pinned Staging Ring (~10 MiB RAM) + `copy_stream_` + deferred publication after `cudaEventQuery(dma_done)` with active-step WAR protection.

### 1.3 Test Dormant Bit-Exact Flags Already in Tree
Validate via 1-var A/B on `IQ3_XXS` (32K / 96K / 192K):
- `STRATA_VERIFY_DEVICE_HITS=1` (eliminates 40-layer `flagA`/`flagB`/empty PCIe `grouped` nodes when `--pcie-frac 0`)
- `STRATA_DF_PLE=1` (single-pass Layer-1 PLE post-processing, currently unlinked from `MEGA_FUSE`)
- `STRATA_ATTN_RDNA3_DPP=1` + `STRATA_ATTN_MERGE_V2=1` (`NC=4`, `reduce12` permlane 60→16, 4-cell V load)
- `STRATA_SCORES_THREAD=1` + `STRATA_SCORES_DX=1` + `STRATA_TOPK_MULTI=1` + `STRATA_TOPK_SAMPLE=1` (long-context prefill/select)
- `STRATA_KV_V_TQ4=1` (norm-preserving 4-bit Gaussian Lloyd-Max V at identical 18 B/32-elem footprint for 192K needle 3/3)
- Profile exact breakdown first with `STRATA_VERIFY_NODES=1`, `STRATA_VERIFY_PROFILE=1`, `STRATA_MTP_PROFILE=1`.

### 1.4 Optimize Real Production Zen 5 CPU Pool (`pool.cpp`, `iq_avx512.cpp`, `expert_source.cpp`)
- **Architecture Clarification:** Real production CPU execution runs through `pool.cpp` (`mode 7` `dep_task`, physical-core affinity via `GetLogicalProcessorInformationEx`) + `iq_avx512.cpp` (already uses Zen 5 `AVX512_VPOPCNTDQ` + `_mm512_maddubs_epi16` + `_mm512_dpwssd_epi32`) + `kq_avx512.cpp`. **Do NOT wire** `zen5_hybrid_scheduler.hpp` (competing mutex pool + broken `0x7F` SMT mask) or `zen5_expert_fastpath.hpp::zen5_gemv_q8_0_multicol` (SSE2 + incompatible 36B struct).
- **Real Wins on `0.22–0.28 ms/round` CPU Pool:**
  1. **`STRATA_HOST_CORE=last`:** Moves Host off LP 0 where Win11 WDDM GPU ISR/DPC (~13 µs) fires. Add `THREAD_PRIORITY_ABOVE_NORMAL` + EcoQoS disable on workers (`pool.cpp:1062`).
  2. **`STRATA_ZEN5_FAST_POOL=1` with `ADAPTIVE_SPIN=0`:** Eliminates 14× `LOCK XADD` contention on `parked_` via per-worker `wstate_[id].parked` + `WaitOnAddress`/`WakeByAddressAll` without the `2 ms` `SwitchToThread` wake jitter.
  3. **Remove `wait_parked("after")` from critical path (`pool.cpp:1617`)** and accumulate `done_.fetch_add(local_done)` once per worker per drain (48 → 8 RMWs).
  4. **Enable `STRATA_IQ3XXS_TIER1_FAST=1` + `STRATA_KQ512_MIN=1`:** Unlocks 1-pass fused `gu_fused<18, NT>` for `nt=1..4` and Q8_0 AVX-512 for `nt<8`. Extend `gu_fused` with 2-row unroll + `zen5_l2_tile`, and upgrade `native_quant_h` from AVX2 to AVX-512.
  5. **Wire 2 MiB Large Pages into `expert_source.cpp:4520`:** Replace `std::malloc` (4 KiB pages overflowing Zen 5 STLB) with `strata::platform::alloc_expert_arena_win32` (`large_pages_win32.hpp`, which properly enables `SE_LOCK_MEMORY_NAME`, 0-SSD compliant).

---

## 2. Stage 2 — High-Leverage Architectural Breakthroughs (Kernel & Runtime)

### 2.1 Eliminate GPU LoRA Penalty (`ja 109.73 → ~124–125 tok/s`, VGPR ≤ 24)
- **Move LoRA inside graph (`verify.cpp:3375`):** Pre-allocate `d_z` (`max_t_ × rank`) outside capture, set `lora_in_graph_`, guard `head_->is_split()` (`L3357`), and skip post-sync `L4481`/`L5968`/`L6475`. Cuts Greedy from 2 WDDM syncs → **1 sync**, removes redundant `argmax_rows`, and fixes `logits_nonfinite_rows` inspecting pre-LoRA logits.
- **Load-time `B_T[R, V_pad]` transpose + Warp-per-Token LDS `proj_b` (`verify_kernels.cu:2478`):** `V_pad = ((V+63)/64)*64` = `248,320`, `blockDim = (T * 32, 1)`, `s_z[8][64]` + `s_B[8][32]` = 3–4 KB LDS, 14–22 VGPR (**≤ 24 VGPR** = 16 waves/SIMD32), ~58 µs at `T=8`.
- **Zero-Atomic 2-Pass `proj_b + argmax_pass1` + NaN-Guard Fusion:** Reuse `arg_scratch_` (≤ 23 VGPR), eliminates `argmax_rows`/`sample_tokens(greedy)` + `logits_nonfinite_rows` (**-15.16 MiB DRAM read**, -2 launches + 1 tiny Pass 2).

### 2.2 Cut MTP `3.0 ms/round → <1.5 ms/round` + Suffix Hybrid (`mtp.cpp`, `generate.cpp`)
- **Generate `terminal/data/draft_vocab_ja_code.bin` (48K–64K):** Existing `draft_vocab.bin` (106,299) is bloated by 21,601 non-JIS Simplified Chinese + 6,807 Hangul. Run `python terminal/tools/draft_vocab.py --gguf <Qwen4-00001.gguf> --base terminal/data/draft_vocab_en.bin --add kana,cjk_punct --corpus ... --coverage 0.992`. With `--mtp-q4 all`, 3-step Head GEMV drops **3.24 ms → 0.33–0.44 ms** and saves **88–121 MiB VRAM**.
- **Wire `STRATA_MTP_WINDOW=2048/4096` (`generate.cpp:3424`)** + **zero-sync batch `skip_tail_sync` (`mtp.cpp:2089-2118`)** + **inter-round `AdaptiveDraftWidthController` + `STRATA_SHADOW_SAM=1` + `--lookup-chain`**.

### 2.3 Upgrade `IQ3_XXS` MoE Kernels (`iq_kernels.cu`) — Bit-Exact True `mode 8` (≤ 72–96 VGPR)
- **`iq3_swar_neg` with `__umul24`** (halves `dp4a` 16→8, `ΔKLD=0.0`, `sgrid` 2 KB→1 KB) + **`iq_ld64w`/`iq_ld32w`** (VMEM 7→3) + **descending DPP (`16→8→4→2→1`)** + **0-bank-conflict 3-plane SoA LDS** (`s_qs_lo`, `s_qs_hi`, `s_ds`, 0 B padding) + **split `NTC == 1` `native_gu_fused_iq3xxs_nt1_kernel`** (**45 core VGPR → 72-VGPR bucket ≤ 96 VGPR = 16 waves/SIMD32**).

### 2.4 Slash Verify Loop WDDM Launch Floor (`verify.cpp` — 192–240 HIP / 276–373 CUDA Launches Saved)
- **Producer-side `STRATA_QIL` (84–133)** + **partial-residency `STRATA_LFUSE` (96–144)** + **1-kernel `route_top10_hits_plan_doorbell_kernel` (96)**.

### 2.5 GDN Decode `uint4×4-RG` DPP + `p16k` `+166.4 ms` Gap & `EXP_MODE_DEC=7` Fix
- **GDN Decode `uint4×4-RG` DPP (`fused_gdn.cu`):** LDS `5,392 → 1,072 B` (-80.1%), barriers 4→2, `Split-2` 60-CU saturation, opt-in BF16 state packing.
- **Fix `STRATA_EXP_MODE_DEC=7` `p16k` drop (`iq_kernels.cu:7615`):** Replace `cap_entries <= 64` with explicit `bool is_decode = false`.
- **Recover `+166.4 ms` `p16k` gap:** Upgrade BF16 GEMM (`wmma_gemm.cu:545`) to `64x128x64` + dedicated `N=1` (`wgi`) DPP dot + `wsg+wsu` (`N=1024`) & `wik+wiq` (`N=640`) 2-output fusion + `gw_load<H16=true>` roundtrip removal.

### 2.6 PLE `+96 ms` Elimination & `q4lite` Eager-Verify Backport (`ngram.cpp`, `ple_reader.cpp`, `verify.cpp`)
- Fix single-threaded `PleIo::Direct` (`ngram.cpp:801-848`) via 8-thread zero-copy `ram_table` dequant + AVX-512 + `MEM_LARGE_PAGES`, or `gather_raw_rows()` (`Q5_1` H2D **160 → 30 MiB**, 5.33×) + GPU dequant. Backport `STRATA_PLE_EAGER_OVERLAP=1` and `STRATA_VERIFY_EAGER_OPT=1`.

### 2.7 QSA `k8v4` `qsa_pattn` + `fwht256/q4` Fusion + Zero-Sync INT8 Indexer + Octave K3V4
- `ps_value_d4_kernel<KV_MODE=3/4>` (+15–17% prefill), `fwht256 + kv_append_q4` fusion (**7.86 GB** saved at 192K), 7-compare symmetric `quantize_lut4_code`, 4-stage zero-sync GPU `qsa_block_scores_int8_hip`, and Tier-2 RoPE-64 INT8 Octave K3V4 (256K KV **2,040 → 1,401 MiB**).

---

## 3. Stage 3 — Gemma 4 (PR #21) & MiniCPM5 (PR #22) Day-1 Targets
- **`D:\Models\Gemma4` (PR #21):** Unsloth/QAT GGUF only (no raw Google `Q4_0`); `f16` or `q8_0 + STRATA_GEMMA4_KV_RING=1` on `head_dim=512`; `--dry-multiplier 0`.
- **`D:\Models\MiniCPM5-15B-A2.5B` (PR #22):** `Profile 1C` (`bartowski Q5_K_M` + DSpark BF16 + `OctaveKV 3-bit` = **13.864 GiB** peak, 256K 100% VRAM, 0-SSD).

---

## 4. Round 3 Deep Audit — Qwen4-35B-A3B Forensics & Untouched Breakthroughs
- **Measured-Data Forensics (`bench-results/`):** Step 17 → PR #20 `+1.6–2.7 ms` `wait for rings` bloat; `~1.71 ms/round` unaccounted tail; MTP `Q4_0` fallback logged; `p16k` bimodal stall; `error 1314` 4 KB page fallback.
- **Dense MMVQ (`gfx11_extra.hpp:56-57`):** `STRATA_Q8_PACKED=1` / `STRATA_Q6_PACKED=1` intercept `Q8_WAVE` / `rdna_q6k_v2` / `head_w32` (test `=0` + free ~520 MiB VRAM); wire `rdna_q6k_mmvq2` / `rdna_kq_mmvq2` (-80 launches); fix `STRATA_RDNA_KQ_ALL` env check.
- **4-Stream HC:** `STRATA_HC_PERSIST=1` is currently a no-op on `gfx1101` (`fused_gr.cu:5190`).
- **60-CU Partial Megakernels:** 3 layer-level megakernels (-2.8–4.1 ms/round); fix `SelfResetParityCounter` L0/L1 TDR bug.
- **100% VRAM Residency:** Dual-GGUF `IQ2_S` cold-tail overlay (bottom 30–37% L4–38, `ΔKLD ≤ 0.003`).
- **Multi-Turn `--serve`:** `--conversation-cache-rewind-keep 4096` + `--prompt-cache-tail/spread/root` + lift HIP blockades on `CKPT_ASYNC`/`PARK_ASYNC`.
- **DFlash-2:** Fix `generate_cli.hpp:459` (`draft_tap="block-input"`) + `dflash2.cpp:627` (`STRATA_DF2_HIP_GRAPH`) + EVICT/SpecRouter.
- **Non-Greedy Sampling:** Fix `verify_kernels.cu:1321` (`gfx11` missing), graph-capture sampling, sync `ja_soft_guard` into MTP `dvocab_`.
- **Win11 25H2 / ROCm 10.2.0:** `OverlayMinFPS=0`, ASPM/ULPS off, `GlobalTimerResolutionRequests=1` + 1 ms timer, `hipDeviceScheduleSpin`, fix `rx7800xt_os_mem_guard.hpp` RAM cap.
- **Prefill MoE `5,000+ tok/s`:** Unlock `moe_fused_iq_q36.cu` `gfx1101` WMMA bypass (+12–20%+) + 2D MALL swizzle + `s_setprio` + XOR LDS.

---

## 5. Round 4 Deep Dive — Exact Root Causes, Low-Level Specs & Token-Efficiency / Thinking-Reduction Architecture

### 5.1 Step 17 → PR #20 `+1.6–2.7 ms` Bloat & `~1.71 ms` Unaccounted Tail Solved
- **Exact Cause of `+1.6–2.7 ms` Bloat (`e3d06977`):** Commit `e3d06977` converted compile-time `LDS_NT` (`4`) into runtime `int lds_nt` and added runtime `bool qwen4_subwarp` inside `native_gu_fused_kernel<TG>` (`iq_kernels.cu:6973–7075`) and `native_down_lds_kernel<TD>` (`6693–6785`). This forces all 8 `NTC=1..4` × `is80/is64` instantiations into one `__global__`, bloating VGPRs and dropping occupancy on default `em0 == 8` (while `STRATA_EXP_MODE=7`'s `native_gu_lds_kernel` was untouched and immediately recovered `13.99 → 11.48 ms`).
- **Exact Contents of `~1.71 ms` Unaccounted Tail:** `ms_wait` ends when Layer 39 raises `*flag = steps`. Unaccounted outside `wait+mtp+pool`:
  1. `launch_o->finish()` + `cudaStreamSynchronize(cs_)` (`verify.cpp:4447–4451`) waiting on **Layer 39 `post(39)` + `output_hc` + `lm_head` (`~1.0–1.4 ms`, hit by `STRATA_Q6_PACKED=1` / `STRATA_Q8_PACKED=1` interception)**;
  2. Post-sync LoRA + `sample_tokens` + 2nd `cudaStreamSynchronize(cs_)` (`4479–4530`);
  3. `launch_o` graph dispatch gap (`4208–4224`);
  4. `ver.ms_host` + `ver.ms_commit` + `adapt_thr` join (`generate.cpp:24727–24765`).

### 5.2 `p16k` 64-tok Decode Bimodal Stall (`141–148 ↔ 41–64 tok/s`, `+400–600 ms`) Root Causes & Fixes
1. **`ExpertCache::fill_slot_queued` (`expert_cache.cpp:1103`) un-staged pageable H2D on `stream 0`:** Unlike `fill_slot_blocking` (`1069–1078`), `fill_slot_queued` lacks HIP `blocking_staging_` and fires hundreds of pageable `hipMemcpyAsync` calls onto legacy `stream 0` during loan refill, triggering delayed WDDM/ROCclr pinning teardown during early decode. **Fix:** Add 2–4 slot pinned staging ring + dedicated non-blocking stream (test with `STRATA_REFILL_BLOCKING=1`).
2. **Unfreed `Prefill` dynamic VRAM (`prefill.cpp:6636, 7601`):** `m.fr_xq` (~75–94 MiB at `T=16384`) + `m.i8_rec`/`m.fr_rec`/`m.fr_scr` remain `cudaMalloc`'d outside the borrowed loan during decode, pushing WDDM `Local.Budget` into stochastic eviction. **Fix:** Allocate inside `m.region` or add `Prefill::release_transient()` at end of `run_impl` (test by lowering `STRATA_HIP_SAFE_CAP_MIB` by 256–512 MiB).
3. **Decode-window `adapt()` pageable SDMA + `apply_pending(true)` (`generate.cpp:646, 24213`):** `pin_blobs` is `#if !defined(_WIN32)` disabled on Windows; firing `adapt` right after 16K prefill stalls on `cudaEventSynchronize(adapt_ev)`. **Fix:** Post-prefill `adapt` cooldown + `STRATA_HIP_ADAPT_KERNEL_COPY=1` / pinned bounce (verify with `STRATA_DECODE_TIMING=1 STRATA_TRACE_ADAPT=1` or `--adapt-swaps 0`).
4. **MTP `gfx1101` stream priority (`mtp.cpp:712–721`) + `prefetch_ple` (`2055–2064`):** `STRATA_MTP_HIP_PRIO` defaults OFF on `gfx1101`, sharing HW queue with `stream 0`/`adapt_stream` while `draft_first()` uses synchronous `cudaMemcpy(D2D)`.

### 5.3 Exact Kernel & Dispatch Specs (MTP `Q4_0`, `PACKED=0`, `mmvq2`, `moe_fused_iq_q36`, `HC_PERSIST`)
- **MTP `Q4_0` (`type 2`, `n_embd=2048, n_ff=512`, `iq_kernels.cu`):** Currently misses `expdec_*`, `fused_gu`, `lds_down`, and `Split<2>`, falling all the way to legacy `native_gu_kernel<2>`/`native_down_kernel<2>`. **Phase A (`ΔKLD=0`):** Add `Split<2>` (`int2 v[2]; float dw;`, 5 VGPR) + wire `type 2` into `native_gu_fused_kernel<2>` (10.0 KiB LDS) & `native_down_lds_kernel<2>` (2.25 KiB LDS) via `STRATA_MTP_Q40_EXP8=1`. **Phase B (`STRATA_MTP_Q40_SUBWARP=1`):** `row_dot2_128_sub16<2>` + `row_dot_32_sub8<2>` (`ΔKLD=0`), plus optional `ipb=1` Block32 (`STRATA_MTP_Q40_BLK32=1`, halves `d`/`ds` loads).
- **`STRATA_Q6_PACKED=0` + `STRATA_Q8_PACKED=0` VRAM Freed:** Frees **397.85 MiB** (`n_embd=2048` Q6_K `lm_head`) or **497.31 MiB** (`2560`) + **150–450 MiB** (Q8_0 dense layers) = **~550 MiB – 1.0 GiB VRAM freed**! Pair with `STRATA_RDNA3_Q6K_HEAD_W32=1` (or `STRATA_RDNA_Q6K_V2=1`) + `STRATA_Q8_WAVE=1` to match/beat packed speed.
- **`native_mmvq_pair2` (`rdna_q6k_mmvq2` / `rdna_kq_mmvq2`):** Lift `n_out % 8 == 0` via `blocks1 = (n_out + 7) / 8`, allow `ncols >= 1` when `w2v != nullptr`, and wire `Shared gate+up`, `GDN wqkv+wg`, `QSA wk+wv` (**-40 to -96 launches/step**, `ΔKLD=0.0`).
- **Prefill MoE `gfx1101` Line-Exact Spec (`moe_fused_iq_q36.cu`, `moe_fused_iq.cu`, `q36_engine.cu`):**
  - Declare `h11p_wanted`, `h11p_takes_pair`, `p1a_input`, `want_dm_f16`, `dm_f16_used` in `moe_fused_q36.hpp`; unlock `g11_wmma && !d.w12 && h11p_wanted()` in `moe_fused_iq_q36.cu:121, 138, 150`.
  - In `q36_engine.cu:2053`, size `f_ha_bytes = max(act_bytes, ne * n_ff * 2)`, call `k_to_f16` before experts, pass `FQ::p1a_input(x16, f_ha_bytes)` + `FQ::want_dm_f16(pf_dm16)`, and template `k_moe_out<bool D16>` (`L212`).
  - In `moe_fused_iq.cu`, add `bool OPT` (`STRATA_PF_NH_OPT=1`): `TP=96` (`tb.off` chunking), `HLD=64` XOR swizzle `c4 ^ (r & 7)` (0 bank conflicts), 128 B nibble `ssign` LUT (`__popc(bb)&1` parity) → **31,748 B LDS (31.00 KiB ≤ 32 KiB) = 4 blocks/WGP**, `SWIZ_P=4` 2D Expert-Major MALL swizzle, `__builtin_amdgcn_s_setprio(1/0)` around WMMA bursts, and `b_in = (!OPT) || (ur < TP)` guard.
- **Persistent HC (`fused_gr.cu:4843–5338`) & `SelfResetParityCounter` (`rdna3_monomoe_contract.hpp`):**
  - Replace `s_memrealtime` abort with `wall_clock64()` + `hipDeviceAttributeWallClockRate` (50 ms Watchdog).
  - Decouple logical `NB=80` from `grid_ctas = min({NB, 56, max_active_blocks_per_mp * mp_count})` via `for (b = blockIdx.x; b < NB; b += gridDim.x)`, integrate `ldw<Q8>`/`dotw<Q8>` (`STRATA_HC_REQ8`) and `mixed_s[warp][lane]` Zero-Atomic `q8_1` (`STRATA_QFUSE`).
  - In `SelfResetParityCounter`: use `__hip_atomic_load/store/fetch_add(..., __HIP_MEMORY_SCOPE_AGENT)`, add `arrive_intra_kernel()` (`expected + 1` threshold to prevent `opp=0` ABA race), single-thread `tid==0` polling with `__builtin_amdgcn_s_sleep(1)` + 50 ms `wall_clock64()` abort propagation.

### 5.4 Token Telemetry (`CLI` + `--serve`) & End-to-End Token Reduction Architecture
- **1. Zero-Overhead Telemetry (`DecodePhaseTracker` in `phase_sampling.hpp` + `generate.cpp` + `terminal/serve/server.py`):**
  - Currently `thinking_tokens`, `answer_tokens`, `tool_tokens`, `think_ms`, `answer_ms`, `effective_answer_tok_s` are missing in CLI/Engine/Anthropic/Telemetry (`rates.answer_tok_s` in `server_parts/core.py:393` actually divides total tokens including `<think>` by `decode_ms`, and `server.py:6476` counts `thinking_n` before `detok.push`, risking boundary drift).
  - **Design:** Always-on integer `DecodePhaseTracker` (`Think > ToolCall > Answer` exclusive state, `steady_clock` only on 3–5 boundary flips/request = `<1 µs` total, proportional split if speculative window spans `</think>`), CLI `--telemetry-json` JSONL output, backward-compatible `DONE`/`BDONE` `key=value` extension (`think_tok=`, `ans_tok=`, `tool_tok=`, `think_ms=`, `ans_ms=`, `ttft_ms=`, `ttfa_ms=`), `Server-Timing` header, and non-blocking `SimpleQueue` JSONL logger (`STRATA_TELEMETRY_LOG`).
- **2. Thinking Token Reduction (`30–60%` target, Zero-Rollback `ThinkingBudgetController`):**
  - Avoid DEER/EAT-style speculative `</think>` rollouts that require rewinding 36 GDN layers (~118 MB).
  - **3-Tier In-Loop Design:**
    - *Tier 1 (Boundary-Synced Soft Ramp):* `min_think` (`-inf` on `248069`), then quadratic ramp on **single element `d_logit_bias[248069]` (4 B)** from `soft_ramp_start` (0.75) + `boundary_bonus` (+2.5) only on `\n\n`/`。`/`.` tokens.
    - *Tier 2 (Zero-Rollback Confidence/Loop Exit):* Read back only **12 B** (`H_topk`, `z_max`, `z_end`) from `sampler.cu` + hook `ThinkingLoopDetector` (`ngram=8, rep=3`, `think_loop_exit=1`) to trigger early close without extra forward passes.
    - *Tier 3 (In-Loop Force Close):* Inject pre-tokenized `force_close_ids` + `248069` via `short_read` batch window; clamp speculative verify windows via `bound_accepted()`.
- **3. Decoding-Time Verbosity Compression (No Training, JA + Code Safe):**
  - **Phase-Scoped Soft Reflection Suppression:** Apply `-λ` (`0.8–1.2`, **never `-100`**) *only* when `in_think == true`, after `warmup` (256–512 tok), and only on multi-char complete tokens (`Wait`, `Alternatively`, `念のため`, `もう一度` — never single kanji like `確`/`認`, never `But`/`ただし`). Guard against EDT over-amplification (`STRATA_SAMPLER_EDT_T_MIN >= 0.40`).
  - **Prompt + Decode Hybrid:** Pair Qwen4 native `reasoning_effort` (`off`/`low`/`high`/`xhigh`) with **Sketch-of-Thought (SoT)** inside `<think>` (symbols/arrows `→`, identifiers, zero Japanese polite filler) + **TALE-EP** budget hints; keep `presence_penalty` at `0.0–0.3` (never `1.5` on code).
- **4. Input & Agent Token Reduction (`30–50%` without Breaking Prefix Cache):**
  - **Ingress Pruning (0% cache loss):** Offload tool outputs >2,000 tok / 120 lines to temp files with head/tail excerpt; filter test logs to failures; outline/range-read files.
  - **Synchronized Batch Compaction:** Keep `<think>` append-only during tool loops, omit empty `<think></think>` wrappers, and batch-strip old `<think>` (keep recent 1–2 user turns, trigger only when ≥12K–16K recoverable) **together with** Deferred Batch Observation Masking (older than 4–6 turns). Use `--conversation-cache-rewind-keep 4096` + `--prompt-cache-tail/spread/root` for zero-cost rewind on dead-end paths.
  - **Do NOT use LLMLingua-2 on multi-turn/code histories** (breaks prefix cache & code patches; ingress-only on raw natural-language docs at most). Keep Layer 0 (`system + sorted 5–8 core tools`) 100% immutable; inject extra MCP schemas at tail via `call_mcp_tool` wrapper.
- **5. Pareto Evaluation Suite (`strata-qwen4-pareto-v1` / `tools/bench_pareto_qwen4.py`, ~3.5–5 min):**
  - **18 deterministic cases** (`6 JA` with simplified-Chinese/style/JSON checks, `5 Code` with isolated `python -I` unit tests, `5 Reasoning/Tool`, `2 Multi-turn Cache`), zero LLM judge, zero external deps.
  - **Metrics:** `eu_tps = p_i * answer_tokens / total_s`, `Solved Tasks / min`, Thinking Overhead Ratio (`tor`), `OckScore`, and Win11 WDDM 0-SSD telemetry.
  - **Hard Non-Regression Gates:** `ΔQ >= -2.0 pt`, no single category `<-5.0 pt`, `0` new JA simplified-Chinese leaks, `0` failures, `VRAM <= 14.50 GiB`, `pagefile == 0`. Ranks `ADOPT-DOMINANT` (`ΔQ >= 0, ΔT_wall >= +15%`) vs `ADOPT-PARETO` (`ΔQ >= -0.02, ΔT_wall >= +25%`).

---

## 6. Round 5 Deep Dive — Integration, Quality Gates, Startup, Profiling & 32K–256K Simulator

### 6.1 Qwen4-35B-A3B Special Token IDs, Safe JA/EN Markers & `force_close_ids`
- **Verified IDs (`n_vocab = 248,320`, `pre = "qwen35"` / `"qwen4"`):**
  - *Control (type 3):* `<|endoftext|>=248044`, `<|im_start|>=248045`, `<|im_end|>=248046`, `<|image_pad|>=248056` (`vision_start=248053`, `vision_end=248054`).
  - *User-defined (type 4, always single-token even with `parse_special=False`):* `<tool_call>=248058`, `</tool_call>=248059`, `<tool_response>=248066`, `</tool_response>=248067`, `<think>=248068` (`kQwen4ThinkStartId`), `</think>=248069` (`kQwen4ThinkEndId`).
  - *Sanitization & MTP Clamp:* `terminal/serve/frontend.py` escapes literal user/tool `<think>`/`<tool_call>` to PUA `\U000F0E01`–`\U000F0E0A`; phase transitions must trigger strictly on generated IDs (`248068`/`248069`) and clamp speculative windows via `PhaseSamplingState::bound_accepted()`.
- **Safe JA/EN Hesitation Markers (`in_think == true` only, soft penalty `-1.5f` to `-3.5f`, never `-100`):**
  - *EN (both paragraph-start & space-prefixed `len(encode)==1` only):* `"Wait"`, `" Wait"`, `"Actually"`, `"Alternatively"`, `"Maybe"`, `" maybe"`, `"Perhaps"`, `" perhaps"`, `"Hmm"`, `" hmm"` (exclude/limit `" but"`/`" however"` to `<= -1.0`).
  - *JA (multi-char single-token only, 0 single-kanji tokens):* `"うーん"`, `"んー"`, `"えーと"`, `"ちょっと待"`, `"待って"`, `"待てよ"`, `"あれ？"`, `"おかしいな"`, `"いや、"` — **never** single kanji (`待`, `確`, `違`, `別`, `考`).
- **Hierarchical `boundary_ids` & Pre-tokenized `force_close_ids`:**
  - *Tier 1 (immediate close):* `\n\n`, `\n`, `。\n\n`, `。\n`, `.\n\n`, `.\n`. *Tier 2 (outside code fences):* `。`, `。」`, `。）`. *Tier 3:* `.` (soft boost only, never solo hard-close).
  - *`force_close_ids`:* Prepend pre-tokenized ```` ```\n ```` if `CodeFenceTracker::in_fenced_code()`, then `[248069, id("\n\n")]`, followed immediately by `PhaseSamplingState::observe_token(248069)`.

### 6.2 HC REQ8 (`int8`) & `STRATA_COLD_DYNAMIC_TOPK` Quality Gates
- **4-Stream HC REQ8 (`rdna_gr.cu` / `fused_gr.cu`, `647.5 -> 367.5 MiB/step`, `-43.2%`):**
  - `fused_gr.cu` uses **W8A32** (per-32 FP32 scales, FP32 activations), whereas `rdna_gr.cu` uses **W8A8** (`quant4` + `sudot4`, non-bit-exact; `STRATA_GR_RDNA=1` already regressed). `w_inject` (`[4, 10240]`) stays BF16 in both, and `rdna_gr.cu` clamps `FLT_MIN`.
  - *Safety Gates:* Validate `fused_gr.cu` (W8A32, `STRATA_GR_RDNA=0`) first; keep Layer `0–1`, Layer `38–39`, and MTP draft layer in BF16 (`s_down=s_up=nullptr`); keep per-32 FP32 scale granularity; gate at `ΔKLD <= 0.004`, `top1=True`, `128K/256K needle 3/3`, and `ja` MTP acceptance non-regression.
  - *Phase-A `R_out` Compatibility:* **100% compatible** (computed in FP32 without quantization), though `STRATA_QFUSE_HC` falls back to `gr_up_multi_kernel` + `gr_q8_tail` (requires zero-init `q8_cnt`).
- **`STRATA_COLD_DYNAMIC_TOPK` (`K=8 -> 6`) at 91–94% Residency:**
  - `verify.cpp:2827–2838` executes `route_tail_renorm` before `route_cold_dynamic_topk`, risking double-drop; `route_cold_dynamic_topk_kernel` lacks `TrustKlDynamicPruner`'s high-entropy ($H(p)/\ln K > 0.98$) and cumulative KLD guards.
  - Post-WDDM-fix (`91–94%` residency), `K=8->6` saves only `~0.02–0.04 ms/tok` (`<0.5%`) while risking `ΔKLD > 0.003` on `ja` and 256K multi-hop. **Policy:** keep `STRATA_COLD_DYNAMIC_TOPK=0` at 91–94%; opt-in only if 256K pushes residency `<88%`, with `STRATA_ROUTE_TAIL_SKIP=0`, `STRATA_COLD_TOPK_MIN_WEIGHT=0.015`, and `ΔKLD <= 0.003`.

### 6.3 `--batch` (`BSlot`), `--serve` Cache Safety & 0 ms `Control Vector` Steering
- **`BSlot` Integration (`generate.cpp:16266`):** Add fixed-size POD `think_budget`, `phase_tracker`, and `slot_sp` to `BSlot`; wire both `admit_slot` (`23174`) and `STRATA_SLOT_READ` (`18970`). Because `Verifier` `hipGraph` keys only on `rows` (`verify.hpp:306–320`), updating `set_slot_sampling(b, sl.slot_sp)` on phase-flips and slot-local `soft_budget` bias triggers **0 graph recaptures**. Clamp `keep[b]` in `batch_step` (`16791`) & `pump` (`17322`), disable global `STRATA_PHASE_ADAPT` during `--batch`, and append `think_tok=`/`answer_tok=`/`think_ms=`/`answer_ms=`/`phase_flips=` to `BDONE` only when enabled.
- **`terminal/serve/` Cache-Safe Client Alignment (`server.py`, `frontend.py`, `chat_template.jinja`):**
  - *Empty `<think></think>` Guard:* Add `and reasoning_content != ''` at `chat_template.jinja:119`; unify `ToolMarkupHold` retry (`server.py:6680–6682`).
  - *`reasoning_effort` Mapping:* Extend `Service.reasoning_budget()` (`server.py:4851–4882`) beyond `self.inkling` (`none=0`, `low=1024–2048`, `medium=4096–8192`, `high=16384`, `xhigh=None`), keeping template prefix fixed (`xhigh` / `effort_position="end"`) and enforcing via `HOLD_KEY`.
  - *Deterministic `tools` Sort:* Replace First-Seen `_TOOL_ORDERS` (`frontend.py:554–576`, LRU 64) with lexicographical `sorted(tools, key=name)` + recursive JSON schema key sorting.
  - *`#1013` & Batch Strip:* Fix `whole = max(1, ...)` in `server.py:7333–7340` (`cache_creation_input_tokens >= 0`); keep `<think>` append-only during tool loops and batch-strip only at compaction boundaries (`>=85%` ctx).
- **`--control-vector-scaled` × `StratEdit` (`arXiv:2612.04220`, 0 ms Overhead):**
  - `cvec.cu` fuses residual write + steering in `block_layer_post` (`layer.cpp:1681, 1816–1828`), toggled per-request via `cvec=0|1` with **<0.2% overhead** and **0 graph recapture**.
  - Extract via answer-free length stratification (512×4 rollouts) + `+Q85` Huber clipping + $\gamma_L \ge 0.20$ (**disable `+Prot`**) + `AutoKL` ($\mathrm{KL}^*=0.05$). Deploy `--control-vector-layer-range 28 38 --cvec-mode project --cvec-dir per-layer` at scale `0.70–0.90` (hard cap `1.00`; `add` cap `0.45`; $\mathrm{KL}_{\mathrm{tok}} \le 0.08$, PPL drift `< +0.5%`, Easy acc `>= 90%`).

### 6.4 Bilingual Thinking Efficiency (JA vs EN/Symbolic SoT)
- Under `LPFchan Multilingual-Fix LoRA v3.1`, JA CoT pays a `1.3–1.9x` token fertility tax and `0.488–0.524` MTP acceptance (`103.85–109.73 tok/s`), whereas EN/Symbolic **Sketch-of-Thought (SoT)** inside `<think>` cuts thinking tokens by **~75%** (`1/5–1/8` of JA CoT) and runs at `0.863–0.906` MTP acceptance (`153.44–161.03 tok/s`, **~1/7–1/12 thinking time**) with **0.0 LoRA interference** on EN/code anchors.
- Enforce via system prompt (`<think>` strictly EN + symbolic notation `->` / `var=val`; final answer in natural JIS Japanese) with `presence_penalty=0.0`, `--think-temp 0.9 --answer-temp 0.6`, and automated JIS/Simplified-Chinese + `ΔKLD` gating.

### 6.5 Win11 Startup (`~14.6s -> <3s`) & ROCm 10.2.0 Low-Distortion Profiling
- **Startup Latency (`~14.6s -> ~2.5–2.7s`, 0-SSD):**
  - Breakdown: HIP/probe (`~1.2s`) + 4 KB fallback / 37-slice `hipHostRegister` / `claim_alias` / `VirtualLock` (`~4.0s`) + 15.5 GB serial read + `fnv1a64` (`~4.2s`) + blocking `pre-fill` (`~1.4s`) + Dense/MTP/verify (`~3.8s`).
  - *5-Pillar Design:* (1) Wire `large_pages_win32.hpp` into `pinned.cu::reserve()` with 512 MiB–1 GiB chunked `MEM_LARGE_PAGES` (`SeLockMemoryPrivilege`) & skip `VirtualLock`; (2) skip 37-slice `hipHostRegister`/`claim_alias` when `--pcie-frac 0` using a single 64–128 MiB pinned staging ring; (3) layer-pipelined `OVERLAPPED` I/O (`QD=32–64`) + Lazy Cold load + `STRATA_SKIP_LOAD_HASH=1` (`size+mtime`); (4) batched `hipMemcpyAsync` pre-fill; (5) parallel HIP/BLAS warm + unlocked `STRATA_WIN32_PVM_BLOB=1` for `14.31 GiB` PLE `Q5_1`.
- **ROCm 10.2.0 Win11 Profiling:** `rocsys`, `rocprofiler-sdk`/`rocprofv3` (WSL2 only, DWM time-slicing distortion), and `rocprofiler-compute` (Linux Instinct/gfx1153 only) do not support native Win11 + `gfx1101`. Set `STRATA_VERIFY_PROFILE=0`, `STRATA_MTP_PROFILE=0`, `STRATA_DECODE_TIMING=0`, and capture `.rgp` hardware traces in 1 PowerShell command via `RadeonDeveloperServiceCLI.exe` + `RadeonDeveloperPanelCLI.exe` to measure exact single-kernel ms (`iq_kernels`, `fused_gdn`, `qsa_decode_attn`, `rdna_mmvq`, `lm_head`).

### 6.6 Unified 32K–256K VRAM Budget Simulator (`14,848 MiB` WDDM Cap, 0-SSD)
Combining **WDDM double-deduction fix (`+1,024 MiB` median)**, **`Q6/Q8_PACKED=0` (`+793.6 MiB`)**, **`draft_vocab_ja_code` (`+102.4 MiB`)**, and **Tier-2 RoPE-64 Octave K3V4 + INT8 Indexer** (`1,482.3 MiB < 1,536 MiB` autostream threshold at 256K; note `for_qwen4_10l_qsa()` requires `n_kv_heads=2` and `allow_octave_polar_3_0/3_5=true`):

| Context | Config | Fixed VRAM (Dense+WS+GDN+MTP) | KV + Indexer | Expert Budget | Resident Experts (Median / Range) | Host RAM Spill |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **32K** | 4-Fix Integrated | `2,768.0 MiB` | `186.2 MiB` | `11,893.8 MiB` | **10,240 (100.0%)** *(99.3–100%)* | **0.00 GiB** |
| **96K** | 4-Fix Integrated | `2,768.0 MiB` | `556.5 MiB` | `11,523.5 MiB` | **10,240 (100.0%)** *(96.1–100%)* | **0.00 GiB** |
| **192K** | 4-Fix Integrated | `2,768.0 MiB` | `1,111.9 MiB` | `10,968.1 MiB` | **9,749 (95.2%)** *(91.3–100%)* | **0.54 GiB** |
| **256K** | 4-Fix Integrated | `2,768.0 MiB` | `1,482.3 MiB` | `10,597.8 MiB` | **9,420 (92.0%)** *(88.1–97.3%)* | **0.90 GiB** |

*(Host RAM total at 256K including `14.31 GiB` PLE `Q5_1` + `64 MiB` staging + `256 MiB` runtime = `15.52–15.96 GiB <= 25.50 GiB`, strict **0-SSD**; adding `PHOTON ResidualOnly` adds net `+2.50 MiB` over INT8 Indexer savings.)*

---

## 7. System, Algorithm, Quantization, I/O & Multi-Agent Architecture (Round 5 System-Side — 10 Subagents)

### 7.1 Zero-Cost LPFchan LoRA Elimination (`109.73 → ~125–126 tok/s`) & Local RLVR Loop
- **Root Cause of `-13.2%` LoRA Penalty:** `verify.cpp` applies `lm_head_lora_apply_gpu`, while `mtp.cpp` uses unpatched `NativeHead` (`output.weight`) for drafting. This causes **Head Skew** on Japanese tokens (+18 rounds/256 tok), accounting for ~85–90% of the `+307.9 ms` penalty, alongside non-coalesced `B[V, 37]` loads and 2 WDDM kernel launches.
- **0.00 ms Offline Merge (`tools/merge_lmhead_lora_to_gguf.py`):** Pre-bake $W' = W_{\text{base}} + (\text{scale}\cdot\alpha/r) B A$ into `--native-head-gguf` (`4096`-row streaming chunking, `<150 MiB` peak RAM, `2–5 s` on 9700X).
  - `Q8_0` (`515.32 MiB`) for quality-first KLD Gold validation; `Q6_K` (`397.85 MiB`) frees **`-117.47 MiB` VRAM** (`+107` expert slots) + `-17.67 MiB` LoRA buffer. Supports `--mask-mode {none, nozhleak_28428}` (applied strictly *after* merge).
- **Local `lm_head` SimPO + RLVR Loop:** Freeze 35B backbone, cache final normalized hidden states $h_t \in \mathbb{R}^{2048}$ (`4 MiB / 1K tok`), update low-rank residual $\Delta W_{\text{res}}$ via Sampled-Softmax SimPO + fixed-baseline KL regularization (`FixedBaselineKldTracker` vs `base_w9`), re-bake via `merge_lmhead_lora_to_gguf.py`, and gate on `verify_kld_gate.py` + 18-task `task_quality_harness.py` (`GOLD`).

### 7.2 100% VRAM-Resident Custom Mixed-Precision Recipe (`SQ-RX7800XT`, `.strata` v1.0 `q4lite`)
- **Why `IQ3_XXS` Leaves Performance on the Table:** `IQ3_XXS` (`13.07 GiB` GPU weights) spills 22–35% of experts to Host RAM at `256k_vram_fast` (`Mean KL 0.202`, `Top-1 84.46%`), forcing PCIe 4.0 x16 fetches on misses.
- **2-Profile Custom Recipe (`q4_codec.hpp` / `tools/squant/`):** Keep Trunk in `F32` (routers/norms/HC) + `S8_K` (Shared Expert absorbing MACaQ-R residual, GDN/QSA proj) + `Q6_K` (`lm_head`) + `S4_K` (MTP). Never use scalar `S2_K`; enforce `dn_code >= gu_code` (MxMoE asymmetry).
  - **Profile B (`SQ-RX7800XT-QMax`, Primary):** `0% S1.5`, 100% VRAM resident (`9.891 GiB` experts: `800 (S4_K,S4_K) + 800 (S3_K,S4_K) + 768 (S3_K,S3_K) + 2880 (S2_E8P,S3_K) + 4992 (S2_E8P,S2_E8P)`), Decode **`13.65 GiB`** / Prefill **`14.25 GiB` <= `14.50 GiB`** (with `octave_k3v3_compact` 256K or `K8V4` 128K, `STRATA_PF_VRAM_CAP_MIB=1024`). Traffic-weighted precision reaches **`3.20 bpw`** with **0.00 GiB expert spill**.
  - **Profile A (`SQ-RX7800XT-256K`):** `8.989 GiB` experts (isolates `1,728` coldest mid-GDN experts to `S1.5` + MACaQ-R; Anchor/QSA layers `0% S1.5`) for full `256K K8V4` (`13.78 GiB` Decode / `14.38 GiB` Prefill).
- **5-Stage `tools/squant/` Adaptation:** (1) EAQuant balanced calibration + shrinkage for rare experts (`n < 64`), (2) GEMQ Global Binary LP across all 10,240 experts, (3) `FWHT-128` + Block-LDL + MACaQ 64-Flip + `S2_E8P` lattice quant, (4) MACaQ-R into Shared Expert + EAQuant Router KL Scale-QAT, (5) 16 KiB-aligned `.strata` packing.

### 7.3 Training-Free MoE Dynamic Top-K (`8→6`) & Cache-Aware Substitution (`256×8`)
- **4 Gaps Found in Existing Tree:** `STRATA_ROUTE_PRIOR` / `STRATA_ROUTE_RESIDENT` guard on `NE==512 && K==10` (bypassed on Qwen4 `256×8`); `resident_plan_kernel` (`verify_kernels.cu:1741`) treats `eid == -1` as `s_bad = 1` miss; `DECOUPLED_K1` zeros weights without invalidating `ids`; `route_cold_dynamic_topk` lacks entropy guard.
- **Single Wave32 Zero-LDS Kernel (`route_qwen4_adaptive_k`, `STRATA_Q4_ADAPT_ROUTE=1`):**
  1. Extract Top-9 ($S_9$ baseline) + normalized entropy $H_{\text{norm}}$; bypass Layer `0–1`, `38–39`, and $H_{\text{norm}} > 0.95$.
  2. *Stage 1 (SMoE $S_9$ Band Substitution):* On ranks `5..7` only, swap non-resident $E_l \in (S_9, (1+\alpha)S_9)$ with resident $E_s \in ((1-\alpha)S_9, S_9]$ ($\alpha=0.20$) using deterministic step-start `hits_.d_res` snapshot (PSR-compliant, `ΔKLD`-reproducible).
  3. *Stage 2 (Dynamic Top-K `8→6`):* Drop up to 2 tail experts (`min_k=6`, `w < 0.035`, `Δm <= 0.065`), setting `ids[r] = -1` (with `resident_plan_kernel` fix for `eid == -1`).
  4. *Decoupled Renorm (LDA-compliant):* Normalize by original $Z_8$ to prevent MoE RMS/variance inflation.
  - **Expected Gain:** **`+3.5–6.8%`** at 85.6% residency (`ja 126.4 → 131–135`, `code 161.0 → 166–172 tok/s`), **`+12–26%`** when long-context KV pushes residency to 60–78%.

### 7.4 Non-Destructive 3-Tier Long-Context KV Offload & Chunked Prefill Compression (192K–512K)
- **Hybrid Invariant:** Keep 30 GDN layers (`62.8 MiB` $O(1)$) and periodic GDN checkpoints untouched; compress only the 10 QSA layers without physically deleting Tier-2 Host RAM KV (`conversation_snapshot.cpp` identity layout preserved for 100% multi-turn prefix reuse).
- **Architecture (`STRATA_QSA_TIERED_KV=1` + `qsa_host_kv_offload.hpp`):**
  - *Tier-0 (Pinned VRAM):* `128` sink + `2,048` local tokens (`17.0 MiB` `K8V4`).
  - *Tier-1 (Active VRAM, `B_vram = 32K` = `255 MiB` `K8V4` / `155 MiB` `Octave K3V4`):* Managed during chunked prefill via **TAKE** delayed demotion (QSA `0..4` follow QSA `5` mask) + **Lifetime** 4-bin temporal trajectory scoring, then re-pinned at decode $t=16$ via **Draft-Guided Eviction (DGE)**.
  - *Tier-2 (Host RAM Archive) + VRAM INT8 Indexer (`81–162 MiB`):* Eliminates `prefill.cpp:5525` $O(N^2)$ full-prefix staging (`kv_stage_from_host`), transferring only Tier-0/1 misses via `3.19 MiB` double buffer.
  - **Budget Impact:** Frees **`+1.25 GiB`** at 192K, **`+1.76 GiB`** at 256K, and **`+3.80–3.91 GiB`** at 512K, restoring **~100% MoE expert residency** even at 512K under strict 0-SSD (`17.0–18.6 GiB` Host RAM).

### 7.5 Prefix-Safe Coding Agent Input Compression (`40–70%` Token & Prefill Cut)
- **Core Rule:** Never rewrite past turns mid-session (protects GDN + QSA prefix cache at **98–99%+** hit rate). Perform deterministic **Pre-Insertion Compression** before appending tool outputs:
  1. *Layer 0 (Immutable Lock):* Sort tools/MCP schemas deterministically; move `time-context` & working-memory notices to the tail right before latest `user` message (`STRATA_PREFIX_STRICT=1`).
  2. *Layer 1 (Pre-Insertion):* Expose `workspace_outline` & `workspace_read_symbol` in `strata-memory-mcp.mjs` (`STRATA_AST_OUTLINE_TOOLS=1`); add `strata-tool-compress.mjs` (`STRATA_TOOL_COMPRESS=1`) for **Delta Read** (unchanged 1-line stub or Unified Diff), structured build/test log summarization (failures lossless, passes aggregated), and `>12 KB` file spill. Run CPU ONNX Int8 extraction (`STRATA_DOC_COMPRESS_CPU=1` on 9700X) *strictly* on natural-language web/docs (never code/diffs).
  3. *Layer 2 (Deferred Batch Compaction):* Batched observation masking every 8–12 steps + anchor-preserving rollup + automatic `strata_prefix` re-pinning on compaction epoch advance.

### 7.6 Desktop App & `--serve` E2E Latency Tax Audit (`140–350 ms` Short / `350–1,200 ms+` Long)
1. **P0 — `app/host/src/lib/store.ts:2415-2419` (`queueText`):** Trailing-only `90ms` timer delays *every* first token by **90–106 ms**. Fix with leading-edge flush (`>= 32ms` since last flush) + `requestAnimationFrame` batching.
2. **P0 — Missing `TCP_NODELAY` (`server.py:7365`, `index.mjs:1139`, `llm-shape.mjs:301`, `main.rs:488`):** Add `disable_nagle_algorithm = True` in `server.py` `Handler`, `noDelay: true` + Keep-Alive `http.Agent` in Node, and `set_nodelay(true)` in Rust (**-40 to -200 ms** Nagle×Delayed-ACK stalls).
3. **P0 — 3× Jinja2 Render + Pure-Python BPE + ASCII Pipe (`server.py:2791, 5721-5728`):** Extract suffix on last message only (3× → 1× render, **-30 to -150 ms**), `",".join(map(str, ids))`, and plan binary `GENB` pipe command (**-150 to -800 ms+** at 128K–256K).
4. **P1 — `probeStrata()` Unconditional Dual-Probe (`inference.mjs:68-100, 210`):** Move 20s cache check above `probeStrata()` (**-5 to -40 ms**, up to **-1,800 ms** under load).
5. **P1 — `flushHeaders()` + Proxy Pass-Through + Status Gap (`index.mjs:2632`, `llm-shape.mjs:292`, `status.mjs:75`):** Add `res.flushHeaders()`, bypass `JSON.parse/stringify` when no shaping needed, and mark `thinking`/`answering` transitions `urgent` (**-10 to -120 ms**, **-300 ms** UI state lag).
6. **P1 — Serial Preflight RPCs (`agent-bridge.mjs:494, 678`, `context-fit.mjs:46`):** Cache `applyMode()` state and skip `/v1/messages/count_tokens` when `chars/2.2` is safely below 80% window (**-5 to -300 ms**).
7. **P2 — Idle Wake Taxes:** Extend `STRATA_AGENT_IDLE_MS` (15m → 60m) + pre-warm on window focus; defer WebView2 `LOW` memory transition (`shell.rs:260`).

### 7.7 Fast Structured Output & Tool-Calling (`XGrammar-2` + `GaaD` via `kSrcGrammar = 3`)
- **Dormant Hook Discovered:** `engine/src/q4lite/q4_draft.hpp:31` already defines `enum DraftSrc { kSrcMtp = 0, kSrcLookup = 1, kSrcNumeric = 2, kSrcGrammar = 3 };` with `SpecStats` tracking.
- **Design:** Embed C++ **XGrammar-2** (`TagDispatch` + `Cross-Grammar Cache`) inside engine (`engine/include/strata/grammar/`) with 1-time `GEN grammar_b64=...` registration (`<think>` completely unconstrained). Overlap 31.04 KB bitmask generation on Zen 5 with GPU 40-layer execution, apply bitmask *before* `FilteredLogitsRow` Top-256 D2H filtering (`q4_spec.cu`/`sampler.cu`), and implement **Grammar-as-a-Drafter (GaaD)** on `kSrcGrammar = 3` (with `llguidance` boundary token hold, `lossless` vs `fast` LM-head skip modes, and strict matcher rollback) to unlock `server.py` `stream_buffered: False` and **`1.8–2.5×` speedup** on agent JSON/XML tool calls.

### 7.8 Win11 Cold Startup (`14.63 s → 2.6–3.7 s`)
- **4 Bottlenecks:** In-memory-only `STRATA_GGUF_HEADER_CACHE`, QD=1 synchronous `ReadFile`/`fopen` (`weights.cpp`, `pinned.cu`, `expert_source.cpp`), NTFS serialization when `MapViewOfFile` stays open alongside `NO_BUFFERING`, 4 KiB demand faults in `pin_cache_complement`, and `READY` blocked until 100% cold RAM experts finish loading.
- **4-Pillar Pipeline (`STRATA_WIN32_ASYNC_IO=1`, `STRATA_GGUF_HEADER_CACHE_DISK=1`, `STRATA_WIN32_LARGEPAGE_PREFAULT=1`, `STRATA_LAZY_COLD_EXPERTS=1`):**
  1. Persist GGUF header/tensor index to `%LOCALAPPDATA%\Strata\gguf_header_cache_v1\` (`size + mtime_ns`) and close all mappings before opening `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED`.
  2. Shared `Win32AsyncBulkReader` (IOCP, 4 MiB chunks, QD=24) + 32 MiB Pinned Staging Ring overlapping NVMe read with `hipMemcpyAsync` (`fill_slot_async`).
  3. Early async `MEM_LARGE_PAGES` allocation for `pin_cache_complement` (with 6-thread 4 KiB Zero-Touch prefault fallback).
  4. Split `pin_cache_complement` to emit `READY` immediately after offset/arena init, loading cold experts in frequency-descending order via atomic `ColdSlotState` (`Unloaded/Loading/Ready`) with lock-free on-demand fallback (`< 0.3 ms` on rare cold hit, `ΔKLD = 0.0`).

### 7.9 Multi-Model Cascade Feasibility (`Gemma 4` / `MiniCPM5` vs Single `Qwen4`)
- **Quantitative Verdict (Win11 14.50 GiB VRAM / 25.50 GiB RAM / 0-SSD / 31 JPY/kWh):**
  - **Disqualified:** Gemma 4 12B (`~85 tok/s`, `30.95 JPY/1M`) and CPU-resident Qwen4-4B (`~24 tok/s`, `45.85 JPY/1M`) are *slower and more expensive* than single Qwen4-35B-A3B (`112–143 tok/s`, `19.07–23.92 JPY/1M`). Simultaneous VRAM co-residency at 256K starves Qwen4's expert cache by 38–49%.
  - **Viable Fast Pair:** **MiniCPM5-15B-A2.5B `Q4_K_M` + DSpark (`220–300 tok/s`, `8.1–11.1 JPY/1M`)** or **Gemma 4 E2B `Q8_0` (`~280 tok/s`, `7.35 JPY/1M`)** staged in Host RAM after switching Qwen4 PLE from `Q5_1` (`14.31 GiB`) to **`PLE-CP2` (`5.01 GiB`, frees `+9.30 GiB` RAM)**, using exclusive VRAM warm-swap (`~1.5–2.5 s`) + 60s/5-query hysteresis. For single-query interactive use, dynamic `reasoning_effort` on single Qwen4 (`0 s` switch) remains optimal.

### 7.10 Multi-Agent Continuous Batching (`B=2–4` Concurrent IDE/Agent Tabs)
- **Scaling Reality on RX 7800 XT:** Dense/HC/Shared/`lm_head` weights amortize `1/B`, while routed MoE fan-out grows sublinearly (`8 → ~14.8 → ~20.5 → ~25.0` unique experts/layer at `B=1..4`). With `--batch-mtp` (`T=8` verify rows at `B=4`, fitting `STRATA_EXP_MODE_DEC=7` `cap_entries <= 64`) + `STRATA_COALESCE_PREFILL=4` + `STRATA_BATCH_GDN_GROUPS=1` + `STRATA_QSA_SLOTS=1`:
  - **`ja` (32K, `--batch-mtp`):** `109.7 tok/s` (GPU LoRA) / `126.4 tok/s` (no LoRA) → **`~180 tok/s` (`B=2`) → `~225 tok/s` (`B=3`) → `~210–245 tok/s` (`B=4`)**; GPU-only electricity cost drops **`16.64 → ~7.5–8.5 JPY/1M tok`** (**halved** at ~212W PPT, 31 JPY/kWh).
  - **`code` (32K, `--batch-mtp`):** `161.0 → ~250–290 tok/s` (`11.34 → ~6.3–7.3 JPY/1M tok`, `-35–44%`).
- **Safe KV Slot Allocation (`14.50 GiB` WDDM / 0-SSD):**
  - *4-Agent Coding (`B=4`, `32K k8v4`, `--batch-mtp`):* `+1.71 GiB` VRAM → keeps `~70.5%` expert residency, 0-SSD safe.
  - *2-Tab Mid-Context (`B=2`, `128K k8v4`, `--kv-resident 32768`, `--batch-mtp`):* `+1.18 GiB` VRAM / `+1.95 GiB` Pinned RAM → keeps `~75.4%` residency.
  - *2-Tab 256K (`B=2`, `256K k8v4`, `--kv-resident 32768`, `QSA_INDEXER_INT8=1`):* `+1.08 GiB` VRAM / `+3.90 GiB` RAM (avoid `B>=3` at 256K to protect 32 GB 0-SSD).

## Appendix — Ongoing Investigation Log
- *2026-12-07 (Round 1 — 10 subagents):* Full ledger, subsystem, and 2025–2026 RDNA 3 SOTA audit archived.
- *2026-12-07 (Round 2 — 10 subagents):* Deep-dive specs added for CMake, WDDM double-deduction/MIRA, `<=24 VGPR` GPU LoRA, 48K–64K `draft_vocab_ja_code.bin`, `<=72–96 VGPR` MoE `mode 8`, verify launch cuts, GDN `uint4×4-RG` DPP + `p16k` gap, QSA/FWHT/Octave K3V4, real `pool.cpp` Zen 5 audit, and PLE `+96 ms` + `q4lite` Eager-Verify backport.
- *2026-12-07 (Round 3 — 10 subagents, Qwen4-35B-A3B exclusive):* Measured-data forensics, Dense MMVQ `Q8_PACKED`/`Q6_PACKED`, `STRATA_HC_PERSIST` no-op, 60-CU partial megakernels & `SelfResetParityCounter` TDR bug, 100% VRAM `IQ2_S` overlay, multi-turn `--serve` HIP blockades, DFlash-2 bugs + EVICT/SpecRouter, non-greedy `gfx11` sampling, Win11 25H2 / ROCm 10.2.0 tuning, and `moe_fused_iq_q36.cu` `gfx11` WMMA bypass.
- *2026-12-07 (Round 4 — 10 subagents, Qwen4-35B-A3B deep-dive + token efficiency):* Root-caused Step 17 → PR #20 `+1.6–2.7 ms` bloat (`e3d06977` runtime `lds_nt`/`qwen4_subwarp`), `~1.71 ms` unaccounted tail, and `p16k` bimodal stall (`fill_slot_queued` un-staged H2D + unfreed `m.fr_xq` + Win32 `adapt`); finalized exact specs for MTP `Q4_0`, `PACKED=0` (~550M–1G freed), `mmvq2`, `moe_fused_iq_q36` `gfx1101` (`TP=96` XOR LDS 4 blocks/WGP), `HC_PERSIST` (`wall_clock64` + 56-CTA + `AGENT` atomics); and added full Section 5.4 covering zero-overhead `DecodePhaseTracker` telemetry, `30–60%` `ThinkingBudgetController` + SoT/TALE-EP, cache-safe `30–50%` input/agent pruning, and `strata-qwen4-pareto-v1` benchmark gate.
- *2026-12-07 (Round 5 — 10 subagents, Qwen4-35B-A3B integration & quality/startup/VRAM):* Added Section 6 covering Qwen4 special IDs & JA/EN markers, HC REQ8 & `STRATA_COLD_DYNAMIC_TOPK` KLD gates, `--batch` (`BSlot`) & `--serve` zero-cache-break integration, 0 ms `Control Vector` × `StratEdit`, JA vs EN/Symbolic SoT thinking efficiency, Win11 `<3s` startup design, ROCm 10.2.0 Win11 RGP 1-command profiling, and unified 32K–256K VRAM budget simulator.
- *2026-12-07 (Round 5 System-Side — 10 subagents, System/Algo/Quant/I/O/Multi-Agent):* Added Section 7 covering 0.00 ms offline `lm_head` LoRA merge + local SimPO RLVR loop, 100% VRAM `SQ-RX7800XT` mixed-precision `.strata` recipe (`Profile B/A`), training-free SMoE substitution + dynamic `8→6` pruning (`route_qwen4_adaptive_k`), non-destructive 3-tier TAKE+Lifetime+DGE KV offload (192K–512K), 4-layer prefix-safe agent input compression (`40–70%` cut), Desktop/Serve E2E latency tax audit (`store.ts` 90ms / `TCP_NODELAY` / 3× Jinja2 / `probeStrata`), XGrammar-2 + GaaD (`kSrcGrammar=3`), Win11 `14.63s → 2.6–3.7s` Overlapped I/O + Lazy Cold startup, MiniCPM5/Gemma4 cascade break-even (`PLE-CP2` warm-swap), and `B=2–4` continuous batching (`~7.5–8.5 JPY/1M tok` @ 31 JPY/kWh).
