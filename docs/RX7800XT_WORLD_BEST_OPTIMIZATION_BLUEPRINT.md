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

## 7. Round 6 Deep Dive — QSA/GDN/PLE/DFlash-2/Cold-Tail/Sampling/Grammar/Vision/Build & Master Integration Matrix

### 7.1 QSA Sparse Attention Wave32 (`qsa_decode_attn.cu`, `qsa_pattn.cu`, `qsa_prompt_attn.cu`, `qsa_select.cu`)
- **Zero-Bank-Conflict & `VGPR <= 64` (`G=8`, `ΔKLD=0.0`):** Pad `sp[G][CHUNK]` -> `sp[G][CHUNK+1]` (eliminates 8-way LDS conflict), pad/XOR-swizzle `spt[CHUNK][G]`, replace `S.v` 1B `ds_read_i8` (128 insns/chunk) with `ds_read_b32` + `v_perm_b32`, and replace `reduce12` with `G=8`-dedicated `reduce8_wave32_dpp` (`NC=2`, `<=56 VGPR`, 100% occupancy).
- **60-CU Decode Saturation & Prefill Row-Union:** Upgrade `n_q=1` (`66 CTAs`, Merge `16 CTAs`) to `120-split` (60 CUs × 2, `~960 KiB` partials in MALL) + `attn_merge_splitd_v2` (`64 CTAs`). In Prefill WMMA (`prompt_attn_wmma_kernel`), fetch `nt=0/1` sequentially (halving `kx` VGPR `32 -> 16`) and batch `M=16` adjacent queries via `QsaRowUnion` (2–3× K/V bandwidth cut).
- **256K Indexer 3.88× Cut (`ΔKLD=0.0`) & Octave K3V4 (`ΔKLD <= 0.002`):** Persist `QsaIdxBlockInt8Fp16` (`132 B/block`, `82.5 MiB` vs `320 MiB` FP32 `pooled` at 256K) on append and run a zero-sync 2-pass device selector (`sdot4` bounds -> on-device Radix `T_lb` -> FP32 exact verify on ~1–3% candidates). For `KV_MODE=5` (`Octave K3V4`, `9.70 MiB/10L`), apply 64-dim FWHT once on `Q` (6 cycles, 0 LDS) and inverse FWHT once in `attn_merge_splitd_v2`, keeping `4 sink + 64 local` tokens in FP16.

### 7.2 GDN Prefill Chunked WMMA & 30-Layer State Checkpoint Optimization
- **Chunked WY WMMA (`engine/src/prefill/kernels.cu:1874–2689`):** `gdn_wmma_scan_split_kernel` (`grid=(32, 2)=64` blocks saturating 60 CUs, `kGdnSplitTileT=2048` capping `tp` at `6 MiB`) currently lacks `rdna3_swizzle_tile_id` MALL swizzling and the `gw_load` double-buffer + `GW_AHEAD=3` prefetch present in `gdn_wmma_scan_kernel`. Add `split`-side swizzle/prefetch + fuse `gdn_out_norm_kernel`.
- **30-Layer GDN State Rewind (`conversation_state.cpp`, `~62.8 MiB` FP32 / `31.4 MiB` BF16):** Currently `#if defined(STRATA_USE_HIP)` hard-disables `ckpt_async_on()` and `ckpt_gather_on()` (`L237–260`). Enable HIP `STRATA_CKPT_VRAM_SLOTS` (1–2 D2D VRAM slots = `0.1–0.2 ms`), `CkptAsync` + `CkptGather` + `CheckpointPool`, BF16 recurrence packing (`60 -> 30 MiB`, keeping conv history FP32, `ΔKLD <= 0.001`), and hybrid **TF-Rewind** ($S_{t-1}=(S_t - c_t k_t^\top)/\alpha_t$ in-place for small `live_n - resume`).

### 7.3 20.5B Engram (`PLE Q5_1 = 14.31 GiB`) Compression, Zipf Hot Cache & Layer-2 Fusion
- **`Q5_1` Retention:** At 256K, Host RAM is `15.52–15.96 GiB <= 25.50 GiB` (~9.5 GiB headroom). Keep **`Q5_1`** (`3.78%` row error, `+0.0006` KLD vs `base_w9`); avoid full `Q4_0` (`8.55%` row error, Gold gate risk); use `Q4_1` (`-2.39 GiB`, needs impl) or `ple_cp2`/`ngq2_ple_avx512` only if RAM-starved.
- **`ZipfHotTable` (256–512 MiB raw `Q5_1` -> 60–75% Hit):** Store top `1.6–3.2%` (`2.5M–5.2M` rows at `96 B/row`) with 2-bit Clock + TinyLFU admission (65–70% bigram quota); pass `4 B` slot IDs for hits and transfer raw `Q5_1` only on misses for GPU dequant (60–75% H2D & CPU dequant cut).
- **Layer 2 (`blk.1`) PostOps 7–8 Kernels -> 2 Kernels (`ΔKLD=0.0`):** `Stage A` (`Fused Norm-Gate`, 4 WG) + `Stage B` (`Fused Broadcast-Norm-Conv1D-Residual-History`, 4 WG, register-resident `n_embd=2048`), cutting `-5 to -6` launches/tok and `~160–224 KiB/tok` intermediate VRAM traffic.

### 7.4 DFlash-2 (`RadixArk/Qwen4-35B-A3B-Dflash2`) vs MTP-3 (`blk.40`) Breakeven on RX 7800 XT
- **Specs & WDDM Footprint:** `395M` params (`Q4_0` pack `386.6 MiB`, total VRAM **`816 MiB`** vs MTP-3 **`545 MiB`**, `+271 MiB` or `+97 MiB` with `--q4_0-selector`; `STRATA_HIP_GRAPH=0` forces Eager dispatch at `2.47–2.56 ms/round` vs MTP HIP Graph `2.97–3.31 ms/round`).
- **Breakeven AL vs MTP-3 (`IQ3_XXS`, `8,768 slots`):**
  - `ja` (`109.73–126.42 tok/s`): MTP-3 wins decisively (DFlash-2 measured AL `1.72–1.73` -> `74.14–83.12 tok/s`, below breakeven `2.05–3.67`).
  - `code` (`161.03 tok/s`): `block-8` (`T=8`, ~`29–31 ms/round`) requires **AL ≥ 4.67** (unprofitable even at published SPEED-Bench AL `3.91`). DFlash-2 only beats MTP-3 on `code` if **`--spec 6` (`T=7`) + `STRATA_EXP_MODE_DEC=7` (`21.33 ms/round`) + `--q4_0-selector` sustains AL ≥ 3.44** under `Q4_0`/`IQ3_XXS`.

### 7.5 Dual-GGUF Cold-Tail 100% VRAM Residency (`<= 10.50 GiB`, CPU Pool = `0.00 ms`)
- **3-Tier Capacity Allocation (`10,240/10,240 experts`, `10,728 MiB = 10.477 GiB <= 10.50 GiB`, `2.7938 bpw`):**
  - *Zone A (Anchor `L0–3, L36–39`, 8L):* `256 / 0 / 0` (`100% IQ3_XXS`, `2,352 MiB`).
  - *Zone B (Mid-QSA 8L):* `192 / 64 / 0` (`IQ3_XXS / IQ2_S`, `IQ2_XXS` forbidden, `2,256 MiB`).
  - *Zone C (Mid-GDN 24L):* `120 / 64 / 72` (`IQ3_XXS / IQ2_S / IQ2_XXS`, `6,120 MiB`; `IQ2_XXS` gated to $p_{l,e} < 0.0020$).
  - Preserves **84.19% routing mass in `IQ3_XXS`** (`ΔKLD_est = 0.00228`, conservative upper bound `0.00286 <= 0.003`), shares single **`Q8_K`** activation quant across all 3 types (0 overhead), packs with 0 B padding via `native_experts.txt` v6 + `expert_tiers.bin` (`160 KiB`) + `d.cache_slot_off[slot]`, and eliminates `complement_arena_` (`0 MiB` RAM, **`0.00 ms` CPU pool**).

### 7.6 Wave32 Speculative Rejection Sampling (`sampler.cu` + `ja_soft_guard.hpp`)
- **Current Cost (`T=4..8`):** Steady-state **`0.070–0.108 ms`** (Stage 1 `O(k)` scan + Stage 2 `1:32` FP64 `double` softmax/div on `T` CUs + 32 KiB LDS) plus **`+0.25–0.30 ms` spike** on code-fence flips (`make_dense_bias(248320)` `970 KiB` sync H2D).
- **Fused Wave32 Top-20 Bitonic + 1-bit Guard (`STRATA_SPEC_TOPK20_FUSED=1`):** Replace `970 KiB` dense bias with resident **`30.31 KiB` 1-bit bitmap** + `uint8_t guard_row_mask` (per-token fence mask, **0 ms spike**, `-940 KiB` VRAM). Stage 1 uses `31 blocks` (`8,192 logits/block`, 1-pass threshold prune + 5-stage register Bitonic Sort/Merge); Stage 2 uses FP32 Hillis-Steele `__shfl_up_sync` scan + `__ballot_sync` for `top_p=0.95`/`min_p=0.05`/rejection sampling, cutting steady latency to **`0.035–0.048 ms` (2.0–2.3×)**.

### 7.7 Zero-Idle-Cost `<tool_call>` & JSON Schema Constrained Decoding (`V = 248,320`)
- **32× Compact Bitmask:** `248,320` bits = **`30.31 KiB`** (`7,760 × uint32_t` = `485 × 512-bit` AVX-512 exact, `<0.5 MiB` VRAM for `N=16` rows).
- **Triggered Grammar (`STRATA_CONSTRAINED_DECODE=1`, 0 cost in normal text/`<think>`):** `IDLE` keeps `grammar_mask == nullptr` (1-int token trigger check only); switches to `ACTIVE` (`HasMask=true` fused before `max_logit` in `sampler.cu`/`q4_spec.cu`) only on `<tool_call>` or `</think>` for `json_schema`/`tool_choice=required|named`. Overlaps CPU CI/CD bitmask generation (`10–40 µs`) behind the 40-layer GPU forward, supports Copy-on-Write FSM rollback + Jump-Forward (`kSrcExt`) for deterministic JSON/XML skeletons, and removes `structured_chunks` full-response buffering.

### 7.8 Qwen4 Vision Tower (`0.45B`) Zero-Idle-Cost & 0-SSD On-Demand Design
- **4 Current Gaps Fixed:** Remove `q4_main.cpp:375` permanent `1,140 MiB` startup VRAM reservation, `q4_vision.hpp` `idle_s=0` indefinite residency (`~852 MiB`), `server.py` 120s idle retention, and prefill-overlap eviction risk (`d_mrope` `3.0 MiB` is the only negligible fixed cost).
- **Mode A (Default Recommended — Zen 5 AVX-512 CPU On-Demand + Immediate Unload):** `HIP_VISIBLE_DEVICES=-1`, `--threads 8`, cap screenshots at `T=768` (`max_pixels=786,432`; max `1024`). Peak `+1.02 GiB` Host RAM (`16.98 GiB <= 25.50 GiB` at 256K), `1.5–3.5s` encode, **0 MiB VRAM touched**, immediate unload before LLM Prefill (`mp.emb` = `6–8 MiB` only).
- **Mode B (Opt-In High-Frequency UI — `STRATA_VISION_GPU_ON_DEMAND=1`):** Prefer `Q8_0 mmproj` (`~460 MiB`), strictly phase-exclusive (`VRAM` shrink `-1,024 MiB` -> GPU Encode -> `QUIT`/unload + DXGI reclaim wait -> `100%` Expert Cache restore -> LLM Prefill), auto-falling back to Mode A if WDDM headroom `< need_bytes`.

### 7.9 HIP / ROCm 10.2.0 Build Time & Binary Bloat Audit (Win11, 9700X 8C16T, 32GB)
- **Immediate Fixes:** Add `SHELL:` to `engine/CMakeLists.txt:65` (`-Xarch_host` dedup bug, alongside `hip_backend.cmake:161–164` `-mllvm` bug) and cap Ninja HIP parallel jobs via `CMAKE_JOB_POOLS` (`6–8` compile / `1` link instead of `jobs: 0` = 16 parallel OOM/thrash on 32GB).
- **TU & Template Reduction:** Stub `dense_i8_tc.cu` (NVIDIA PTX-only) on HIP; guard `iq_kernels.cu` with `STRATA_VERIFY_MAX_T` (eliminates 28 `case 9..16` instantiations); add `STRATA_BUILD_QWEN35` / `STRATA_ENABLE_TRELLIS_KERNELS` options (note: keep `moe_fused_iq_q36.cu` enabled on `gfx1101` once Batch B2 unlocks `gfx1101` WMMA, or gate only when unused).
- **Safe ROCm 10.2.0 Flags:** Split `--offload-compress` as standalone ON; enable `STRATA_HIP_NO_OFFLOAD_LTO=ON`; scope `-amdgpu-early-inline-all=true` per hot decode TU (not global); tune Host ThinLTO to `/opt:lldltojobs=8` + `/lldltocache`; keep `sccache` ON (skip PCH; Unity Build C++-only if needed).

### 7.10 Conflict-Free Master Integration Matrix & Staged Rollout (Batch A -> B -> C)
- **Strict Cluster Exclusion & Precedence Rules:**
  1. *MoE Decode:* Fix `iq_kernels.cu:7615` `is_decode` first -> `EXP_MODE_DEC=7` (interim champ) vs `e3d06977` fix + True `mode 8` (mutually exclusive A/B); never re-enable `QWEN4_SUBWARP=1`.
  2. *Dense/Head:* `Q6/Q8_PACKED=0` is mandatory prerequisite for `HEAD_W32`/`Q6K_V2`, `Q8_WAVE`, `mmvq2`, GPU LoRA in-graph, and `+793.6 MiB` VRAM recovery.
  3. *4-Stream HC:* Strict order: `SelfResetParityCounter` TDR fix -> `HC_PERSIST` (56-CTA) -> `QFUSE` (`q8_cnt` zero-init) -> `HC_REQ8` (W8A32, `GR_RDNA=0`, L0–1/L38–39/MTP BF16).
  4. *KV / QSA:* `Octave K3V4` (`n_kv_heads=2`) and `KV_V_TQ4` share V4 slot (unify/select one); keep `STRATA_COLD_DYNAMIC_TOPK=0` at `>=88%` residency (emergency `<88%` only with `ROUTE_TAIL_SKIP=0`).
  5. *Speculative:* `MTP --spec 3` (`Q4_0` + `draft_vocab_ja_code.bin`) vs `DFlash-2` (mutually exclusive; `ja` stays MTP, `DFlash-2` re-tested on `code` only at `--spec 6 + EM7`); keep `STRATA_MTP_HIP_PRIO=0` unless `p16k` stall persists after main fixes.
  6. *Thinking / Serve:* Roll out strictly as `DecodePhaseTracker` + `Pareto-v1` -> `ThinkingBudget` + `--serve`/`BSlot` cache safety -> `SoT` -> `Control Vector` (calibrated post-SoT, `KL_tok <= 0.08`).
- **Staged Rollout:** **Batch A** (CMake fixes + WDDM fix + `p16k` stall fixes + `PACKED=0` + `draft_vocab_ja_code` + `is_decode` fix + Zen 5 pool + `<3s` startup) -> **Batch B** (True `mode 8` vs `DEC=7` + GPU LoRA + `mmvq2`/launch cuts + `MTP Q4_0` + Prefill WMMA + `Octave K3V4`/INT8 Indexer/QSA Wave32 + `HC_PERSIST`/`QFUSE`/`REQ8`) -> **Batch C** (`BSlot`/`--serve` + `ThinkingBudget` + `SoT` + `Control Vector` + optional `DFlash-2`/Vision Mode A/Triggered Grammar/Dual-GGUF `IQ2_S` emergency pack).

---

## 8. Round 7 Deep Dive — GDN, Speculative Frontier, QSA, Dense/Shared, PLE, AMDGPU Audit, Win11 DMA, JA Quality, q4lite Parity & AGY Suite

### 8.1 GDN 30-Layer Prefill, Decode & State Compression (`engine/src/prefill/kernels.cu`, `fused_gdn.cu`, `conversation_state.cpp`)
- **Prefill (`engine/src/prefill/kernels.cu`):**
  - `gdn_wmma_scan_split_kernel` (`L2377`) ignores passed `Swizzle=true` (`L2391` reads raw `blockIdx.x/y`): wire `rdna3_swizzle_tile_id<8>`.
  - Fuse `gw_load` double-buffering + `gdn_out_norm_kernel` (`512 KiB` scratch avoids `256 MiB` `y_out` roundtrip at `T=16K`).
  - Fix `STRATA_GDN_MMA=1` `-130 tok/s` regression (`L2104–2111, L2414–2421`) via `gdn_conv_l2_h16_kernel<OUT_BF16=true>`, removing `_Float16 -> float -> __bf16` scalar conversion.
  - Add **FlashQLA** ([arXiv:2611.32039](https://arxiv.org/abs/2611.32039)) Decay-Aware Intra-Card CP ($L_{\text{seg}}=4096/8192$, skip boundary merge when $G_p < -16.0$, `ΔKLD=0.0`) + **Stable GDN-2** ([arXiv:2611.34051](https://arxiv.org/html/2611.34051v1)) `[-80, 20]` clamp & `isfinite` guards.
- **Decode (`fused_gdn.cu`):** `uint4×4-RG` + Wave32 DPP + `Split-2` 60-CU saturation cuts LDS `5,392 -> 1,072 B` (-80.1%), barriers `4 -> 2`, and fuses `out_norm` (`-30..60` launches/tok, `ΔKLD=0.0`).
- **State Compression (LeapQuant, [arXiv:2609.38166](https://arxiv.org/html/2609.38166v3)):** Per-step BF16 collapses reasoning; use **Boundary BF16 Checkpoint** (`conversation_state.cpp` HIP async unlock, `62.81 -> 32.81 MiB`, `ΔKLD<=0.001` Gold) + **Per-Window `p=16` BF16** (`30.0 MiB`, 2.0× BW, Gold) or **INT8 + r=4 Compensator** (`17.85 MiB`, 3.4× BW, `ΔKLD<=0.002`).

### 8.2 MTP, DFlash2, Tree Speculation & `CascadeRouter` (`sam_drafter.hpp`, `generate.cpp`, `ubtree_verify.hpp`, `dflash2.cpp`)
- **Adaptive Speculation & `CascadeRouter`:**
  - Wire `UnbiasedAdaptiveSpecController` (`sam_drafter.hpp:256–331`, `STRATA_ADAPTIVE_SPEC_LEN=1`) into `generate.cpp`: MTP caps `T_cap = current_k + 1` (`2..6`, skipping ~1.56 ms/step wasted drafts on JA `p=0.49` -> `spec 2..3`, Code `p=0.76` -> `spec 5..6`); DFlash2 fixes `ndraft_=5/6` and caps Verify window `T`.
  - Hybrid `CascadeRouter` (`STRATA_SAM_CASCADE=1`): small-array `SamDrafter::State::next` (`STRATA_SAM_MAX_TOKENS=32768`), 3-tier `numeric -> Suffix -> ShadowSam` lookup, and `mtp_deferred` / `df2_deferred` neural-draft skip (`L_skip=4` MTP / `6` DF2) + early PLE prefetch.
- **Tree Speculation (`ubtree_verify.hpp`):** Large `N=32..64` UBTree is **unprofitable** on RX 7800 XT MoE due to the union of routed experts across 40 layers (`+64–120%` round cost). Only **Shallow Binary Tree (`max_nodes=8, max_depth=4`)** on `T>0` chat/think (when `p1<0.70, p2>0.20`, snapping to `T=8` WMMA/DF2 width, `+7–12%` cost vs `+0.25–0.40` accept needed) breaks even.
- **DFlash2 Win11 Fixes (`dflash2.cpp`, `q4_dflash2_convert.py`):** Replace raw `cudaHostAlloc` (`L30, 112, 714, 843`) with `host_alloc_guarded` + FP16 `defer_rows` (`80 -> 40 MiB`); fix hardcoded `N_=2560` at `L803–804` (`25%` RAM waste on Qwen4 `N_=2048`); split `STRATA_DF2_HIP_GRAPH` from `STRATA_HIP_GRAPH=0` with context+5-block graph capture + `h_out_` spin-wait (`-0.2–0.5 ms`); normalize Safetensors `model.`/`dflash.` prefixes & `base_kernel` 1D layout + Win32 safe replace in `q4_dflash2_convert.py`.

### 8.3 QSA Attention RDNA 3 Optimization (`qsa_prompt_attn.cu`, `qsa_decode_attn.cu`, `qsa_select.cu`)
- **Prefill (`qsa_prompt_attn.cu`):** Lift `pools.v_q4 == nullptr` check (`L2549, 2601`) to enable `KV_MODE=3/4` (`k8v4`/`Octave`) WMMA with compressed 4-bit LDS (`5,120 B` vs `10,240 B` INT8); replace 1B `S.v` scalar loops (`L2217`) with `ds_read_b128` + `__builtin_amdgcn_perm`; add 2-Query packing (`G=12` wastes 25% of M=16); cut `Chunk` (`L2088`) `53 -> ~37 VGPR` + alias `S.p` onto `S.part[0]` + add `__launch_bounds__(128, 4)` (8 waves/SIMD32).
- **Decode Split-K (`qsa_decode_attn.cu`):** Replace fixed `CHUNK=64` (`66 blocks` = 6-CU tail imbalance = **55% CU util**) with CU-multiple `nsp=30` (`60 blocks`) or `nsp=60` (`120 blocks`, `35 cells <= 64`) and expand `attn_merge_v2_kernel` (`24 -> 48/96 blocks`) in 64 MiB MALL; add `load_v4_q4`, widen `load_v4_tq4` beyond `pre75`, hoist `load8_q8` `k_scale` out of 8-elem inner loop (`28 fewer v_mul_f32/cell`), wire `KV_MODE=5/6` (`Octave K3V4/K3V3`), and route `n_q >= 4` verify to Small-M WMMA.
- **Indexer (`qsa_select.cu`):** Replace 6-WMMA `split3` (`51.0 KiB` LDS = 1 block/CU) with 1-WMMA Coarse + GPU Band Filter (`17.4 KiB` LDS = 3× occupancy, zero `cudaStreamSynchronize`/D2H stalls).

### 8.4 Shared Expert (`40×3`) + Dense Projections (`rdna_mmvq.cu`, `q36_engine.cu`)
- **Bandwidth Profile:** Total mandatory dense/shared projections = **1,405.09M elems/tok** (GDN 71.6%, QSA 19.4%, Shared Expert 9.0%) + 17.17M BF16 = `786.4 MiB` (`Q4_K`) / `953.9 MiB` (`Q5_K`) / `1,131.9 MiB` (`Q6_K`) / `1,456.4 MiB` (`Q8_0`). Keep Shared Expert at **`Q8_0`** (`127.5 MiB` total, critical precision); quantize GDN projections to **`Q6_K` (`-232.5 MiB`) / `Q5_K` (`-360.0 MiB`)**.
- **Launch Tax & 4-Stage Fusion (`-210 to -240 launches/token`, `-1.2 to -1.8 ms/token`, `ΔKLD=0.0`):** Currently **450–520 launches/token** (~1.5–2.4 ms WDDM eager overhead), plus `n_out=512` (`64 blocks`) under-occupies 60 CUs and `q36_engine.cu:2533` blocks `k_sh_gu` on `n_in=2048` (`<=1024` guard).
  - *S1:* Relax `rdna_mmvq.cu:704,710,752` + add `rdna_q80_mmvq2` (`-80`: Shared `gate+up`, GDN `qkv+gate`, QSA `k+v`).
  - *S2:* `rdna_mmvq_multi3` mixed-quant `q+k+v` (`-20`).
  - *S3:* Generalize `rdna_sh_gu_swiglu_q8` (`n_in=2048`, all K-quants) + merge `sh_gate_inp` into router row 257 & `sigmoid_scale` into `moe_combine` (`-120`).
  - *S4:* Enable `project_bf16_pair` for GDN `alpha+beta` & QSA `idx_k+idx_q` (`-40`).

### 8.5 PLE `Q5_1` (14.31 GiB) vs `PLE-CP2` (5.01 GiB) & Zen 5 AVX-512 Fixes (`ple_reader.cpp`, `ngram.cpp`)
- **Format Trade-off:** `tools/convert_ple_to_cp2.py` lacks `Q5_1` (type 7) support and outputs `48 B/row` (`7.15 GiB` at `dim=128`); reaching `5.01–5.07 GiB` requires 8-head grouping (`dim=1024`, `272 B/row`) or `ngq2_ple_avx512.hpp` Trellis. **`Q5_1` (`ΔKLD=+0.0006` Gold, ~9.5 GiB RAM headroom at 256K)** beats `PLE-CP2` (`mean_cos≈0.942`) for 256K primary use; reserve `PLE-CP2` for 512K/1M or RAM-sharing with mini-models.
- **Zen 5 AVX-512 CP2 Fixes:** Wire `STRATA_PLE_CP2_PATH` into `--ple-io ram`, add Win32 `GlobalMemoryStatusEx` OOM guard, drop `lk.lock()` in `cp2_table` issue (`L772–787`), align multi-head rows to 64 B + `MEM_LARGE_PAGES`, replace scalar loop with non-gather `_mm512_permutevar_ps` register LUT + `_mm_prefetch(_MM_HINT_T0)` lookahead=8 + 6–7 worker threads.

### 8.6 ROCm 10.2.0 LLVM AMDGPU Static Register & Occupancy Audit
- **Critical `__launch_bounds__` Mismatch:** HIP treats `__launch_bounds__(MAX_T, MIN_B)` `MIN_B` as `amdgpu-waves-per-eu` (waves/SIMD32), *not* CUDA `minBlocksPerSM`. Passing `MIN_B=2` on `256`-thread blocks (`4 waves/SIMD32`) is silently ignored by LLVM (`2 < 4`). Introduce `STRATA_LAUNCH_BOUNDS_CU(MAX_T, MIN_B_CU)` (`ceil(MIN_B_CU * MAX_T / 64)`).
- **Confirmed Spills & Stalls:**
  - `q8_wave32_kernel` (`native_mmvq.cu:3708`): preloads all `NIT` arrays -> **144–288 VGPRs (>256 HW limit = guaranteed scratch spill)** -> refactor to 2-stage sliding buffer.
  - `gdn_step_norm_vec2_kernel` (`fused_gdn.cu:339`): `s0[32], s1[32]` = 64+ VGPR.
  - `gr_norm_fast_kernel` (`fused_gr.cu:1966`): `r[10], g[10]` = 80 VGPR -> split `NQ_CHUNK=5`.
  - `native_gu_fused_kernel` (`iq_kernels.cu:7025`): missing `if (c0 > e0)` barrier guard under `STRATA_LDS_OCC_BARRIER=1`; wave64 `lane & 63` paths (`iq_kernels.cu:6301`, `native_mmvq.cu:2508`) must stay gated off on Wave32.

### 8.7 Win11 HAGS / VBS-HVCI / ReBAR / PCIe 4.0 DMA / SDMA Degradation
- **OS & BIOS Baseline:** Keep **HAGS OFF** (`HwSchMode=1`, avoids WDDM/DWM TDR & stalls on RDNA 3); **TDR** `TdrLevel=3` + 60s delay (never `TdrLevel=0`); **VBS/HVCI** OFF for dedicated inference benching (or measure delta first on daily-driver PC); **Resizable BAR (SAM)** **ON** in BIOS (Above 4G Decoding) or >256 MB VRAM mappings spill to RAM.
- **PCIe 4.0 x16 DMA & `strata_win11_os_tune.ps1`:** Pinned practical ceiling ~24–27 GB/s (vs 31.5 GB/s theoretical); pageable halves throughput; disable PCIe ASPM; `tools/strata_win11_os_tune.ps1` disables memory compression (`Disable-MMAgent -mc`), SysMain, and uses `0x5554` Core 0 exclusion.
- **SDMA Degradation Recovery:** Force-killing `strata.exe` with 13 GiB pinned arena leaves orphaned WDDM/ROCm SDMA rings/fences (`pre-filled` halves `~8,000 -> 3,600–5,250 MB/s`, `ja -> 58–60 tok/s`). `Win+Ctrl+Shift+B` only resets DWM, *not* compute/SDMA — **full PC reboot required**; always allow `wddm_quiet_exit` (`device.cu`) graceful drain.

### 8.8 Japanese Quality 4-Method Comparison & 0%-Slowdown Recipe
- **4-Method Comparison:** `LPFchan LoRA` (runtime `-13.2%` unless baked via `merge_lmhead_lora_to_gguf.py`), `executionakata ja-kit` (`cond_a20` `0%` penalty + `-56.3%` EN intrusion vs `CVEC` `-5%`), `NoZhLeak` (`build_qwen4_ja_head_q8_0.py` `28,428` zeroed rows, `0%` penalty, `ΔKLD=0.0` on valid tokens), and `soft_bias` (`JaSoftGuard`, tiny CPU scan cost).
- **Optimal 0%-Slowdown Recipe:** `--native-head-gguf output-head-ja-q8_0.gguf` (coding/agent) or `output-head-ja-cond-a20-q6_k.gguf` (**without CVEC**, `loop_passes=1` for chat/translate) + mandatory sampler `temp=0.7, top_p=0.80, top_k=20, min_p=0.05` (clips zeroed `0.0` logits) + fixed `id_slot` system prompt enforcing register/anti-translationese/no-filler (`ja_quality_scorer.py >= 0.90`).

### 8.9 `q4lite` (`.strata`) vs GGUF Parity & Backport Priority (85% / 15% Split)
- **Recommended Investment Split:** **85% GGUF (`strata.exe`) / 15% `q4lite`** (RX 7800 XT GGUF `IQ3_XXS` hits `126.42 / 161.03 tok/s` vs `Balanced.strata` `64.79 / 68.54 tok/s`).
- **`q4lite` -> GGUF Backports:** **P0:** `Q4Mtp` `KvElastic` (`-496 MiB` at 256K), `q4_router` 1-kernel fused + native BF16 router & GDN `a/b` (`-47.7 MiB`, `ΔKLD=0`); **P1:** Eager verify `rollback_async` (cuts 2× `cudaDeviceSynchronize` under `STRATA_HIP_GRAPH=0`), `q4_mtp` Wave32 vectorization & `k_i8_dir`.
- **GGUF -> `q4lite` (minimal):** **P2:** WDDM anti-sawtooth/DXGI tracker, `STRATA_KV_ROT=1`; skip CPU hybrid MoE & multi-GPU in `q4lite`.

### 8.10 AGY Full-Suite Runner (`tools/AGY-FULL-SUITE-WIN11.ps1` + `tools/agy_full_suite_ledger.py`)
- Unified 1-command orchestrator (`Smoke` / `Quick` / `Full` presets, `-ResumeFrom`, `-Strict`, `-JsonOnly`) enforcing Win11 safety gates:
  - `GPU_MAX_HW_QUEUES` unset before `strata.exe` (isolated from `shinkaevolve_gfx1101_eval.py`), `PriorityClass=Normal`.
  - HWiNFO64 SM2 `--probe` + CSV fallback (`31 JPY/kWh` cost accounting).
  - Stage 3 canary check (`pre-filled >= 6,000 MB/s`, abort before 10m sustained run if SDMA-throttled).
  - 62°C / 60s thermal cooldown between 10m sustained and 20T/TTFT.
  - Graceful shutdown (`wddm_context_tainted=false`) + auto-`fold` into `refold_ledger_manager.py`.

## Appendix — Ongoing Investigation Log
- *2026-12-07 (Round 1 — 10 subagents):* Full ledger, subsystem, and 2025–2026 RDNA 3 SOTA audit archived.
- *2026-12-07 (Round 2 — 10 subagents):* Deep-dive specs added for CMake, WDDM double-deduction/MIRA, `<=24 VGPR` GPU LoRA, 48K–64K `draft_vocab_ja_code.bin`, `<=72–96 VGPR` MoE `mode 8`, verify launch cuts, GDN `uint4×4-RG` DPP + `p16k` gap, QSA/FWHT/Octave K3V4, real `pool.cpp` Zen 5 audit, and PLE `+96 ms` + `q4lite` Eager-Verify backport.
- *2026-12-07 (Round 3 — 10 subagents, Qwen4-35B-A3B exclusive):* Measured-data forensics, Dense MMVQ `Q8_PACKED`/`Q6_PACKED`, `STRATA_HC_PERSIST` no-op, 60-CU partial megakernels & `SelfResetParityCounter` TDR bug, 100% VRAM `IQ2_S` overlay, multi-turn `--serve` HIP blockades, DFlash-2 bugs + EVICT/SpecRouter, non-greedy `gfx11` sampling, Win11 25H2 / ROCm 10.2.0 tuning, and `moe_fused_iq_q36.cu` `gfx11` WMMA bypass.
- *2026-12-07 (Round 4 — 10 subagents, Qwen4-35B-A3B deep-dive + token efficiency):* Root-caused Step 17 → PR #20 `+1.6–2.7 ms` bloat (`e3d06977` runtime `lds_nt`/`qwen4_subwarp`), `~1.71 ms` unaccounted tail, and `p16k` bimodal stall (`fill_slot_queued` un-staged H2D + unfreed `m.fr_xq` + Win32 `adapt`); finalized exact specs for MTP `Q4_0`, `PACKED=0` (~550M–1G freed), `mmvq2`, `moe_fused_iq_q36` `gfx1101` (`TP=96` XOR LDS 4 blocks/WGP), `HC_PERSIST` (`wall_clock64` + 56-CTA + `AGENT` atomics); and added full Section 5.4 covering zero-overhead `DecodePhaseTracker` telemetry, `30–60%` `ThinkingBudgetController` + SoT/TALE-EP, cache-safe `30–50%` input/agent pruning, and `strata-qwen4-pareto-v1` benchmark gate.
- *2026-12-07 (Round 5 — 10 subagents, Qwen4-35B-A3B integration & quality/startup/VRAM):* Added Section 6 covering Qwen4 special IDs & JA/EN markers, HC REQ8 & `STRATA_COLD_DYNAMIC_TOPK` KLD gates, `--batch` (`BSlot`) & `--serve` zero-cache-break integration, 0 ms `Control Vector` × `StratEdit`, JA vs EN/Symbolic SoT thinking efficiency, Win11 `<3s` startup design, ROCm 10.2.0 Win11 RGP 1-command profiling, and unified 32K–256K VRAM budget simulator.
- *2026-12-07 (Round 6 — 10 subagents, Qwen4-35B-A3B deep architecture & master matrix):* Added Section 7 covering QSA Wave32 (`120-split`, zero-sync INT8 Indexer, Octave K3V4 FWHT), GDN Prefill `scan_split` & 30-layer checkpoint/TF-Rewind, 20.5B Engram `ZipfHotTable` & Layer-2 2-kernel fusion, DFlash-2 vs MTP-3 exact breakeven (`AL >= 3.44` at `--spec 6`), Dual-GGUF `IQ2_S`/`IQ2_XXS` `10.477 GiB` 100% VRAM residency, Wave32 Top-20 Bitonic + 1-bit `ja_soft_guard`, zero-idle-cost Triggered Grammar (`30.31 KiB`), Vision Tower Mode A/B on-demand 0-SSD design, HIP/ROCm 10.2.0 build audit (`SHELL:-Xarch_host` bug & `CMAKE_JOB_POOLS`), and Conflict-Free Master Integration Matrix (Batch A -> B -> C).
- *2026-12-07 (Round 7 — 10 subagents, GDN/Speculation/QSA/Shared+Dense/PLE/AMDGPU/Win11 DMA/JA Quality/q4lite/AGY Suite):* Added Section 8 covering GDN Prefill `Swizzle` & FlashQLA/LeapQuant state compression, `UnbiasedAdaptiveSpecController` + `CascadeRouter` + shallow binary tree breakeven + DFlash2 Win11 fixes, QSA `KV_MODE=3/4/5/6` & `nsp=30/60` CU-multiple Split-K & 1-WMMA Indexer, Shared Expert `Q8_0` + 4-stage `-210..240` launch fusion, `PLE Q5_1` vs `PLE-CP2` + Zen 5 AVX-512 LUT fixes, ROCm 10.2.0 `STRATA_LAUNCH_BOUNDS_CU` & `q8_wave32_kernel` 144–288 VGPR spill fix, Win11 HAGS/ReBAR/PCIe DMA/SDMA reboot recovery, 0%-slowdown JA quality recipe, 85/15 GGUF vs `q4lite` backport priority, and `AGY-FULL-SUITE-WIN11.ps1` orchestrator spec.
