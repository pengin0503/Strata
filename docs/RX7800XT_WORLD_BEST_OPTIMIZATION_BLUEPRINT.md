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

## Appendix — Ongoing Investigation Log
- *2026-12-07 (Round 1 — 10 subagents):* Full ledger, subsystem, and 2025–2026 RDNA 3 SOTA audit archived.
- *2026-12-07 (Round 2 — 10 subagents):* Deep-dive specs added for CMake, WDDM double-deduction/MIRA, `<=24 VGPR` GPU LoRA, 48K–64K `draft_vocab_ja_code.bin`, `<=72–96 VGPR` MoE `mode 8`, verify launch cuts, GDN `uint4×4-RG` DPP + `p16k` gap, QSA/FWHT/Octave K3V4, real `pool.cpp` Zen 5 audit, and PLE `+96 ms` + `q4lite` Eager-Verify backport.
- *2026-12-07 (Round 3 — 10 subagents, Qwen4-35B-A3B exclusive):* Measured-data forensics, Dense MMVQ `Q8_PACKED`/`Q6_PACKED`, `STRATA_HC_PERSIST` no-op, 60-CU partial megakernels & `SelfResetParityCounter` TDR bug, 100% VRAM `IQ2_S` overlay, multi-turn `--serve` HIP blockades, DFlash-2 bugs + EVICT/SpecRouter, non-greedy `gfx11` sampling, Win11 25H2 / ROCm 10.2.0 tuning, and `moe_fused_iq_q36.cu` `gfx11` WMMA bypass.
- *2026-12-07 (Round 4 — 10 subagents, Qwen4-35B-A3B deep-dive + token efficiency):* Root-caused Step 17 → PR #20 `+1.6–2.7 ms` bloat (`e3d06977` runtime `lds_nt`/`qwen4_subwarp`), `~1.71 ms` unaccounted tail, and `p16k` bimodal stall (`fill_slot_queued` un-staged H2D + unfreed `m.fr_xq` + Win32 `adapt`); finalized exact specs for MTP `Q4_0`, `PACKED=0` (~550M–1G freed), `mmvq2`, `moe_fused_iq_q36` `gfx1101` (`TP=96` XOR LDS 4 blocks/WGP), `HC_PERSIST` (`wall_clock64` + 56-CTA + `AGENT` atomics); and added full Section 5.4 covering zero-overhead `DecodePhaseTracker` telemetry, `30–60%` `ThinkingBudgetController` + SoT/TALE-EP, cache-safe `30–50%` input/agent pruning, and `strata-qwen4-pareto-v1` benchmark gate.
