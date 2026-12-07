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
  - Add free `gfx1101` flags: `SHELL:-mllvm -amdgpu-unroll-threshold-local=600` (prevents LDS loop over-unroll VGPR spills), `SHELL:-mllvm -amdgpu-use-aa-in-codegen=true`, and file-scoped `-fgpu-approx-transcendentals -fno-math-errno` on the 14 `native_*.cu` files that already get `--use_fast_math` on CUDA (keep `-ffp-contract=off` on `elementwise.cu` & `quantize_act.cu`).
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

## 2. Stage 2 — 7 High-Leverage Architectural Breakthroughs

### 2.1 Eliminate GPU LoRA Penalty (`ja 109.73 → ~124–125 tok/s`, VGPR ≤ 24)
- **Move LoRA inside graph (`verify.cpp:3375`):** Pre-allocate `d_z` (`max_t_ × rank`) outside capture, set `lora_in_graph_`, guard `head_->is_split()` (`L3357`), and skip post-sync `L4481`/`L5968`/`L6475`. Cuts Greedy from 2 WDDM syncs → **1 sync**, removes redundant `argmax_rows`, and fixes `logits_nonfinite_rows` inspecting pre-LoRA logits.
- **Load-time `B_T[R, V_pad]` transpose + Warp-per-Token LDS `proj_b` (`verify_kernels.cu:2478`):**
  - `V_pad = ((V+63)/64)*64` = `248,320` (0 padding, 13.735 MiB for `R=29`). Wave32 `half2` reads = 100% coalesced 128B cacheline.
  - `blockDim = (T * 32, 1)` (`W = min(T, 8)` warps, 1 warp = 1 token, `V_BLK = 64`), `BK = 8`, `s_z[8][64]` (2 KB) + `s_B[8][32]` (1 KB) = **3–4 KB LDS** (0 bank conflicts via broadcast + 1:1 lane mapping).
  - **VGPR budget:** 14–16 core VGPRs (`acc0, acc1` only, max 18–22 VGPRs **≤ 24 VGPR** = 100% 16 waves/SIMD32 on `gfx1101` with `__launch_bounds__(256, 8)` + `#pragma unroll 4`). Total kernel time **~58 µs** at `T=8`.
- **Zero-Atomic 2-Pass `proj_b + argmax_pass1` + NaN-Guard Fusion:** Reuse `arg_scratch_` (`nb=64` blocks, 5-stage `__shfl_xor_sync`, 0 `atomicAdd`/`__threadfence`). Adds +3 VGPRs (total ≤ 23 VGPR), eliminates `argmax_rows`/`sample_tokens(greedy)` + `logits_nonfinite_rows` (**-15.16 MiB DRAM read**, -2 launches + 1 tiny Pass 2).
- **`use_bitplane` note (`verify.cpp:3272`):** `vhead_bitplane.cu` is CUDA `sm_80+` PTX-only (always `false` on RX 7800 XT), so RX 7800 XT achieves full zero-penalty LoRA from the 3 items above alone.

### 2.2 Cut MTP `3.0 ms/round → <1.5 ms/round` + Suffix Hybrid (`mtp.cpp`, `generate.cpp`)
- **Generate `terminal/data/draft_vocab_ja_code.bin` (48K–64K):** Existing `terminal/data/draft_vocab.bin` (106,299 tokens) is bloated by `--add cjk` pulling 21,601 non-JIS Simplified Chinese + 6,807 Hangul tokens. Run:
  ```bash
  python terminal/tools/draft_vocab.py --gguf <Qwen4-00001.gguf> --base terminal/data/draft_vocab_en.bin --add kana,cjk_punct --corpus ja_tech.txt ja_chat.txt ja_code.txt --coverage 0.992 --stats --out terminal/data/draft_vocab_ja_code.bin
  ```
  With `--mtp-q4 all`, 3-step Draft Head GEMV drops from **3.24 ms (515.3 MiB/step)** → **0.33–0.44 ms (52.7–70.3 MiB/step)** and saves **88–121 MiB VRAM**.
- **Wire `STRATA_MTP_WINDOW=2048/4096` (`generate.cpp:3424`):** Resolve env fallback into `o.mtp_window` before `L7703` / `L7802` / `L13573` so KV ring, attention scratch, and `prefill_floor()` shrink consistently (cuts MTP attention 8–16×).
- **Zero-sync batch path (`mtp.cpp:2089-2118`):** Spin-wait all `max_steps` including `last`, and replace unconditional `cudaStreamSynchronize(cs_)` at `L2110` with `skip_tail_sync` + `mtp_tail_record()`.
- **Inter-round `AdaptiveDraftWidthController` + `STRATA_SHADOW_SAM=1` + `--lookup-chain`:** Register `SamLookupSource` into `extra_draft_sources()` for ~0 ms `T=4..6` suffix chaining; wire `AdaptiveDraftWidthController` strictly **between rounds** (with `step_down_patience=3, step_up_patience=4` to prevent JA/code chattering) so `mtp.cpp:2089` batch launch never hits intra-round WDDM sync bubbles.

### 2.3 Upgrade `IQ3_XXS` MoE Kernels (`iq_kernels.cu`) — Bit-Exact True `mode 8` (≤ 72–96 VGPR)
- **`iq3_swar_neg` with `__umul24` (`v_mul_u32_u24` 1-cycle):** Replace `DotG<18,1>` legacy `gfx906` `dp4a(g^m,u)-dp4a(m,u)` (halves `dp4a` **16 → 8** per 32 weights, `ΔKLD=0.0`), default `kUseIq3Swar` ON for `gfx1101` (`sgrid` 2 KB → 1 KB, removes 8× random sign-mask LDS loads).
- **64-bit / 32-bit `__builtin_memcpy` (`iq_ld64w` / `iq_ld32w`):** Replaces 6× `u16` loads + 6 shifts/ORs with **1× `global_load_b64` + 1× `global_load_b32`** (weight VMEM ops **7 → 3**).
- **Descending Bit-Exact DPP (`16 → 8 → 4 → 2 → 1`):** `permlanex16` + `update_dpp` (`0x168/0x164/0x162/0x161`) in `warp_sum`, `sub16_sum_dpp`, `sub8_sum_dpp`, and `q8_1` epilogue (`warp_max_dpp`).
- **Zero-Bank-Conflict 3-Plane SoA LDS (0 B padding, identical 36×N B footprint):** Split `block_q8_1` into `uint4 s_qs_lo[N]` (`qs[0..15]`), `uint4 s_qs_hi[N]` (`qs[16..31]`), and `float s_ds[N]` (pre-converted `__low2float(ds)`). Proven bijective 32-bank access per 8-lane quarter (**strictly 0 bank conflicts** across `full32`, `sub16`, `sub8`, and staging writes).
- **Split `NTC == 1` `native_gu_fused_iq3xxs_nt1_kernel`:** Decouple T=1 from `switch(cn)` (`NTC=4` VGPR ceiling) + on-the-fly unpack-dot (2-row raw weight prefetch = 8 VGPR vs `Split<18>::W×2` = 20 VGPR). Total **45 core VGPRs → 72-VGPR bucket (≤ 96 VGPR = 16 waves/SIMD32)** with `__launch_bounds__(256, 4)` + outer `#pragma unroll 1`.

### 2.4 Slash Verify Loop WDDM Launch Floor (`verify.cpp` — 192–240 HIP / 276–373 CUDA Launches Saved)
- **Producer-side `STRATA_QIL` (84–133 launches):** Add `q8_1_il_store_warp` (writing `__low2float(ds)` to preserve FP16 rounding bit-parity) inside `fused_gr_read_multi` (`fused_gr.cu`, `rdna_gr.cu`) and `gdn_step_norm_multi` (`verify_kernels.cu`).
- **Partial-residency `STRATA_LFUSE` (96–144 launches):** Unlock `lfuse_on(n)` for `dev_hits && !remote_opt_`, lift `!sg_gated_[grp]` exclusion on `hits_in_combine` (`verify.cpp:3010`), and templatize `combine_k10_vec4_hits<GATED, SKIP_ZERO>` with `#pragma clang fp contract(off)` for bit-exact `sum += sh * g`.
- **1-Kernel Fused `route_top10_hits_plan_doorbell_kernel` (96 launches):** `<<<1, 256>>>`, 1,364 B LDS, 4 barriers (`route_warp_impl<512,10>` → `resident_hits_plan` + `m_ids_` → conditional `float4` `m_x_` copy → `__threadfence_system()` → `__syncthreads()` → `doorbell_signal_seq`).

### 2.5 GDN Decode `uint4×4-RG` DPP + `p16k` `+166.4 ms` Gap & `EXP_MODE_DEC=7` Fix
- **GDN Decode `uint4×4-RG` Wave32 DPP (`fused_gdn.cu`):** `blockDim=128` (4 Wave32), `rg = lane & 3`, `c4_w = lane >> 2`.
  - 2-instruction `ROW_XMASK` DPP (`0x161`, `0x162`) eliminates `red_kv`/`red_o` LDS and 2 barriers (**LDS 5,392 B → 1,072 B, -80.1%**; barriers 4 → 2).
  - 100% coalesced 128B cachelines; identity `c4*4+rg == tid` gives 0-idle bit-exact RMSNorm epilogue; `sk[4][33]`/`sq[4][33]` prevents 4-way LDS bank conflicts.
  - Combine with `Split-2` (`dim3(h_v, 2)`, 64 threads/block) for 60-CU saturation, plus `[h_v, S, S]` layout & opt-in BF16 state packing (fits 64 MiB MALL, KLD-gated).
- **Exact Cause of `STRATA_EXP_MODE_DEC=7` `p16k` Drop (`3,904 → 3,566 tok/s`):** `iq_kernels.cu:7615` uses `cap_entries <= 64`, which accidentally triggers inside prefill `fewrows` (`prefill.cpp:7624`, `fne <= 12`) and `i8grp` tail groups (`prefill.cpp:7322`), disabling `fused_gu` and dropping `IQ2_XS (17)` to fallback `0`. Fix with explicit `bool is_decode = false` parameter.
- **Recovering the `+166.4 ms` `p16k` Gap (Potential ~200–280 ms Recovery):**
  1. **Unified BF16 GEMM upgrade (`wmma_gemm.cu:545`):** Currently `ple`, `router`, `qsa indexer`, and `gdn α/β` fall back to `gemm_wmma_64x64_4w` (and `ffn_gate_inp_shexp` `N=1` falls to `gemm_wmma_16x16_1w`, wasting 93.75% of WMMA columns!). Auto-dispatch `gemm_wmma_rdna3_sb_64x128x64<__bf16>` for `T>=64, N>=64, K%64==0` + dedicated Wave32 DPP dot kernel for `N=1` (`wgi`).
  2. **2-output fusion:** Merge `wsg + wsu` (`N=512+512 → 1024`, unlocking `pfg::kernel_bk64`) and `wik + wiq` (`N=128+512 → 640`, halving 640 MB `m.mixed_bf` reads across 10 QSA layers).
  3. **GDN prefill (`kernels.cu`):** Remove FP16→FP32→FP16 roundtrip in `gw_load<H16=true>`, enable `gw_touch_h16`, port prefetching to 60-CU `gdn_wmma_scan_split_kernel`, and replace `gdn_conv_l2_h16_kernel` with barrier-free `gdn_conv_w_h16_kernel`.

### 2.6 PLE `+96 ms` Elimination & `q4lite` Eager-Verify Backport (`ngram.cpp`, `ple_reader.cpp`, `verify.cpp`)
- **Why PLE loses `+96 ms` on `p16k`:** Under Win11 `STRATA_PLE_RAM_NOPIN=1`, `PleIo::Direct` (`ngram.cpp:801-848`) runs **100% single-threaded**, allocates/zeros a 31.5 MB `raw` buffer per chunk, performs scalar `dequantize_q5_1`, and uses 4 KiB pages across 14.31 GiB (ignoring already-implemented `PleReader::has_ram_table()`).
- **Fixes (`ΔKLD = 0.0`):**
  1. **Zero-copy 8-thread `ram_table` dequant** with `_mm_prefetch` + AVX-512 `q5_1_dequant_row_simd` + `MEM_LARGE_PAGES` in `alloc_nopin_ram`.
  2. **Generalize `gather_raw_iq4nl` → `gather_raw_rows()` for `Q5_1`:** Cuts H2D **5.33×** (`160 MiB → 30 MiB` on `p16k`) on `m.ple_copy` + GPU `ple_q5_1_dequant_gpu` fused with `to_bf16`.
  3. **Hide Chunk 0:** Parallelize `ngram_rows()`, enable `STRATA_PLE_PREISSUE=1` + `STRATA_PLE_WARM_CHUNK=1024`.
- **`q4lite` Backport (`STRATA_PLE_EAGER_OVERLAP=1`, `STRATA_VERIFY_EAGER_OPT=1`):** Under `STRATA_HIP_GRAPH=0`, kick `embed + Layer 0` (`cudaStreamQuery`), run `ram_table` PLE gather on host in parallel, submit `Layer 1+`, and unify `T=2..16` Eager fusion (HC Read/Write, Router, Batched PLE post-ops, MoE Merge+Inject) with non-destructive `hist_snap_` + async commit.

### 2.7 QSA `k8v4` `qsa_pattn` + `fwht256/q4` Fusion + Zero-Sync INT8 Indexer + Octave K3V4
- **`qsa_pattn.cu` (`KV_MODE=3/4` + `permlanex16`/DPP):** Reuse `ps_score_x_kernel` unchanged (with `v_permlanex16_b32` + `mov_dpp row_xmask` replacing `ds_bpermute_b32`), templatize `ps_value_d4_kernel<KV_MODE=3/4>` (Align-2 safe load + 2-instruction `unpack_lut4_4x` for `TQ4`, `ΔKLD=0.0`, +15–17% long-ctx prefill).
- **Zero-LDS `fwht256 + kv_append_q4` fusion (`kv_q4.cu`):** `reg[b]` (`b=0..7`) after FWHT already matches `block_q4_0` block `b` lane-for-lane; eliminates **7.86 GB** (`k8v4`) / **15.73 GB** (`q4_0`) FP32 VRAM roundtrip at 192K. Add bit-exact 7-comparison symmetric `quantize_lut4_code` (with 1-ULP negative-boundary adjustment `u += (!pos && u != 0u)`).
- **Zero-Sync 4-Stage GPU `qsa_block_scores_int8_hip` (`qsa_select.cu`):** Per-layer `d_quantized_blocks` watermark (incremental O(1) decode quant) + GPU query quant + GPU 4-pass Radix threshold `d_t_lb` + fixed-grid `(120, nq)` fused rescore+scatter (**0 host syncs**, down from `30+/tok`).
- **Tier-2 Partial-RoPE-64 Octave K3V4 (`280 B/head`, -31.4% vs K8V4):** Keep RoPE `d=0..63` in unrotated INT8, NoPE `d=64..255` in 3-bit Octave, V in 4-bit Octave, plus 68-tok FP16 sink/local protection. Shrinks Qwen4-35B-A3B 256K KV from **2,040 MiB → 1,401 MiB** while preserving needle 3/3.

---

## 3. Stage 3 — Gemma 4 (PR #21) & MiniCPM5 (PR #22) Day-1 Targets

- **`D:\Models\Gemma4` (PR #21):** Avoid raw Google `Q4_0` (use Unsloth/QAT GGUF); never use 4-bit/FP8 KV on `head_dim=512` (use `f16` when VRAM allows, or `q8_0 + STRATA_GEMMA4_KV_RING=1`); keep `--dry-multiplier 0`.
- **`D:\Models\MiniCPM5-15B-A2.5B` (PR #22):** `Profile 1C` (`bartowski Q5_K_M` + DSpark BF16 + `OctaveKV 3-bit` = **13.864 GiB** peak, 256K 100% VRAM, 0-SSD) with lossless core flags (`RDNA3_FA`, `MOE_RDNA3`, `DUAL_STREAM`, `NT_MALL`, `PREFETCH_ROUTE`, `DSPARK`, `MONOMOE`, `OS_TUNE`).

---

## 4. Round 3 Deep Audit — Qwen4-35B-A3B Measured-Data Forensics & Untouched Breakthroughs

### 4.1 Measured-Data Forensics (Hidden Multi-ms Goldmines in `bench-results/`)
1. **Unexplained PR #20 `wait for rings` Baseline Bloat (+1.6–2.7 ms/round):** On identical `UD-IQ3_S` (`~6,809–6,937 slots`), Step 17 measured `wait for rings = 10.72–11.31 ms/round`, whereas PR #20 sits at `12.95–14.01 ms/round`. Plus `IQ3_XXS` has **`~1.71 ms/round` (10%) unaccounted outside `wait+mtp+pool`** (vs Step 17's `0.12 ms`). Bisecting Step 17 → PR #20 alone targets **`ja 126.42 → 142–145 tok/s`**, **`code 161.03 → 180+ tok/s`**.
2. **MTP `Q4_0` Fallback Logged in `wave20_expdec_q4lite/summary.json`:** `strata expdec: CUDA0 gate/up type 2 (n_embd 2048, n_ff 512) not covered: the default kernel runs` — MTP's `Q4_0` MoE layer bypasses optimized kernels, explaining why 1 MTP layer costs `~1.5 ms/step` (~5× per layer vs main model).
3. **`p16k` 64-tok Decode Bimodal Stall (75–80% variance):** Drops stochastically from `141–148 tok/s` to `41–64 tok/s` (`+400–600 ms` transient stall right after 16K prefill, synchronized with `MTP prompt` `76.7 → 111.6 ms`). Never evaluate `p16k decode` on 1 run.
4. **Windows `VirtualAlloc error 1314` (`wave21_default_pin/summary.json`):** `large pages refused for 15.5 GB; using 4 KB pages` (~3.8M 4KB pages) drives the 14-second startup tax and TLB pressure.

### 4.2 Dense Projections & MMVQ Interception Bug (`rdna_mmvq.cu`, `native_mmvq.cu`, `shared_expert.cu`)
- **40-Layer Dense Weight Budget:** `3.02B` params (`3.21 GB` Q8_0 / `2.48 GB` Q6_K = **4.9–5.1 ms** theoretical floor @ 624 GB/s; >60% of GPU decode time).
- **Critical Interception Bug (`gfx11_extra.hpp:56-57`):** Default-ON `STRATA_Q8_PACKED=1` & `STRATA_Q6_PACKED=1` (4-warp/row + LDS + `__syncthreads()`) intercept `native_q8_0_mmvq` and `native_q6_k_mmvq` **before** `STRATA_Q8_WAVE=1` and `rdna_q6k_v2` / `rdna_q6k_head_w32`! Thus `lm_head` NEVER reaches RDNA3 Wave32 kernels, and `wqkv`/`wg`/`wq` NEVER reach `Q8_WAVE`.
  - **0-Code A/B Test:** `STRATA_Q8_PACKED=0 STRATA_Q8_WAVE=1` and `STRATA_Q6_PACKED=0 STRATA_RDNA_Q6K_V2=1` (vs `STRATA_RDNA3_Q6K_HEAD_W32=1`). Also frees **~520 MiB+ VRAM**!
- **Unwired 2-Matrix Fused Kernels:** `rdna_q6k_mmvq2` and `rdna_kq_mmvq2` already exist in `rdna_mmvq.cu` but are called nowhere. Wiring them + Q8_0 pair to `shared gate+up` (-40), `GDN wqkv+wg` (-30), and `QSA wk+wv` (-10) cuts **-80 launches/window** (`ΔKLD=0.0`).
- **`STRATA_RDNA_KQ_ALL` Bug (`rdna_mmvq.cu:710`):** Uses `getenv(...) == nullptr` (so `=0` enables it!), and when unset, `Q4_K`/`Q5_K` at `ncols=1..3` (`DRAFT_HEAD2=1`, `T=3`) fall back to slow 4-warp+LDS! Fix env parse, wire `Q3_K` (`native_mmvq_il` + `STRATA_QIL` or `rdna_kq`), and reuse `Q81::ds.y` in `rdna_kq_kernel` to halve `sdot4` ops.

### 4.3 4-Stream Gated Residual (`fused_gr.cu`, `rdna_gr.cu`) — `STRATA_HC_PERSIST=1` Is Currently a No-Op on `gfx1101`!
- **Shocking Code Finding (`fused_gr.cu:5190, L4883`):** `fused_gr_persist_init()` unconditionally rejects `gfx1101` (`st.max_t = 0`, device `return false` because RDNA3 lacks `s_memrealtime`), and also rejects REQ8 and `STRATA_QFUSE`. True 1-kernel persistent HC (**240 → 80 launches/tok**, `-0.5–0.9 ms`) is **100% untouched**!
- **Why `STRATA_GR_RDNA=1` Regressed:** `136` and `128` blocks create 3rd-wave tails on 60 CUs (`16/60` and `8/60` CUs active), `wv4[2][4]`/`w[8]` preload inflates VGPRs to ~64–96, and `rg==0` double-loads `R` & `bo_prev`.
- **Untouched HC Blueprint:**
  1. Replace `s_memrealtime` with `wall_clock64()` + **56-CTA WDDM-safe work-stealing** + local LDS `q8_1` (`STRATA_QFUSE` compatible).
  2. Write `R_out` in Phase (A) to eliminate duplicate residual load/sigmoid in Phase (C).
  3. Integrate **`STRATA_HC_REQ8` (`sudot4`)** into persistent HC: cuts 80-call HC weight traffic **647.5 → 367.5 MiB/step (-43.2%)** in 1 launch/call (KLD Gold-gated).

### 4.4 60-CU Partial Persistent Megakernels (`rdna3_monomoe_contract.hpp`)
- **Strategy:** 3 layer-level megakernels (`k_persistent_moe_layer` → `k_persistent_gdn_layer` → `k_persistent_qsa_layer`) cut Eager WDDM launches from **~450–560 → ~90–100 launches/round (-2.8 to -4.1 ms/round)** while keeping each kernel `<1.2 ms` (1,500× under 2s TDR) and preserving layer-boundary Rescue Ring H2D / PLE overlap.
- **Critical RDNA3 TDR Bug in Existing `rdna3_monomoe_contract.hpp`:** `SelfResetParityCounter` uses non-atomic `done[opp]=0u` & `done[slot]` reads — on `gfx1101` L0/L1 caches are NOT cross-CU coherent, causing guaranteed infinite spin → 2s WDDM TDR!
  - **Mandatory Fixes:** `__hip_atomic_load/store(..., __HIP_MEMORY_SCOPE_AGENT)` + `__builtin_amdgcn_s_sleep(1)` + runtime `hipOccupancyMaxActiveBlocksPerMultiprocessor` clamp + 50 ms `wall_clock64()` watchdog.

### 4.5 98–100% VRAM Residency via Dual-GGUF `IQ2_S` Cold-Tail Overlay (`mixed_cold_quant_planner.hpp`, `iq_pack.py`)
- **Math:** After WDDM double-deduction fix (~94% residency, ~705 MiB short), overlaying **bottom 30–37% ultra-cold experts** (Layer 4–38 only; protect L0–3, L39, and top-10% high-variance specialists) from already-published `ISTA-DASLab IQ2_S` GGUF (`0.9609 MiB/expert`, 2.5625 bpw) achieves **100% VRAM residency (`CPU pool = 0.00 ms`)** at estimated **`ΔKLD ≈ 0.0010–0.0026 ≤ 0.003`**! (Never use `IQ1_M` — 10× worse KLD per byte saved.)
- **Zero-Tag Dispatch:** Place `IQ3_XXS` in `[0, N_hot)` and `IQ2_S` in `[N_hot, 10240)` via `open_sized()` + `seal()`, dispatching with a single `slot < hot_slot_boundary` check. Must calibrate `profile.bin` on mixed JA+Code prompts and validate on ≥8 prompts.

### 4.6 Multi-Turn `--serve` & GDN Prefix Cache (`conversation_state.cpp`, `conversation_snapshot.cpp`)
- **0-Code Instant Wins:** `--conversation-cache-rewind-keep 4096` (prevents `<think>` stripping from nuking KV!), `--prompt-cache-tail` + `--prompt-cache-spread` + `--prompt-cache-root`, `--conversation-cache-min-tokens 2048`, `--adapt-async 1`, `STRATA_PARK_HOST_MEMCPY=1` + `STRATA_PARK_COPY_THREADS=8`.
- **HIP Blockades to Lift:** `STRATA_CKPT_ASYNC`, `STRATA_CKPT_GATHER`, `STRATA_PARK_ASYNC`, and `conversation_kv_swap_prepare` (`--conversation-cache-swap-block-mib`) are all `#if defined(STRATA_USE_HIP)` disabled! Lift them with WDDM budget coupling (`STRATA_CKPT_VRAM_SLOTS=1..2` for ~1 ms D2D GDN restore) + Windows heap return in `release_free_heap()`.
- **Flide / ReplaySSM:** Add non-chunk-splitting GDN boundary hooks (`ΔKLD=0`) + `t-1` fallback protection (`t-2` FIFO eviction). Apply ReplaySSM ring rollback **only to MTP verify**, never B=1 normal decode (-3–7% penalty).

### 4.7 DFlash-2 Root Cause Solved + EVICT / SpecRouter (`dflash2.cpp`, `generate_cli.hpp`)
- **Why `ja` Collapsed (`0.148–0.242`):** `draft[0]` hit ~72% while `draft[1..4]` collapsed to ~0%. Two exact bugs:
  1. **`generate_cli.hpp:459` still defaults `draft_tap = "output"`** instead of `"block-input"` for `q4_lite` (breaks layer `r+1` mixed tap!).
  2. **`dflash2.cpp:627-635` still inherits `STRATA_HIP_GRAPH=0`** (unlike `mtp.cpp` fixed in `fd5bdb94`), forcing ~50+ eager WDDM launches (~2.5 ms/round vs ~1.0–1.5 ms with `STRATA_DF2_HIP_GRAPH`).
- **Path to `ja 2.4–2.8+` / `code 4.0–4.8+ tok/round`:** Fix `STRATA_DF2_HIP_GRAPH` + auto `block-input` + `STRATA_DF2_HEAD=native` + `Q8_0` pack (BF16 codebook) + GPU LoRA head sync; combine with **single-request EVICT** (`CostLearner`-coupled dynamic prefix truncation) and **SpecRouter** block-level routing (`MTP + STRATA_SHADOW_SAM=1 + --lookup-chain 5` + persistent repo SAM).

### 4.8 Non-Greedy Sampling (`--think-temp 0.9 --answer-temp 0.6`) & JA Quality (`verify_kernels.cu`, `sampler.cu`, `ja_soft_guard.hpp`)
- **Hidden `gfx11` Bug (`verify_kernels.cu:1321-1350`):** `multi_block_head_ops()` and `argmax_rows_wanted()` check `gfx_arch_is_gfx12()` ONLY — RX 7800 XT (`gfx1101`) falls back to slow 1-block sampling! Add `gfx11` Wave32 support.
- **Graph-Captured Non-Greedy Sampling:** Pass `pos0` / `temperature` via mapped host memory (`m_params_`) into graph-captured `sample_tokens` / `sample_tokens_spec` (eliminates redundant greedy `argmax` + 2nd WDDM `cudaStreamSynchronize`).
- **`ja_soft_guard` MTP Sync & Code-Fence Clamp:** Currently MTP ignores `logit_bias` (`sampler.cu:926`), causing MTP to draft penalized tokens that Verifier rejects! Apply sparse `ja_soft_guard` to MTP `dvocab_` + clamp speculative accept window on `in_code()` toggles. Use `STRATA_SPEC_PROB=1` + `STRATA_SPEC_MIN_TEMP=0.7` (Thinking `0.9` = lossless rejection sampling; Answer `0.6` = fast argmax draft) + GPU-integrated EDT/EES inside `sampled_probs_warp`.

### 4.9 Windows 11 25H2 / WDDM 3.2 / ROCm 10.2.0 System Tuning
- **OS/Driver (Stock-Clocked):** Keep display on Ryzen iGPU (if dGPU connected on Win11 25H2, `OverlayTestMode=5` is deprecated — use `OverlayMinFPS=0`); disable PCIe ASPM (`powercfg ... ASPM 0`) and ULPS (`EnableUlps=0`, stops iGPU-display dGPU deep-sleep TTFT spikes); set `GlobalTimerResolutionRequests=1` + 1 ms timer (eliminates 15.625 ms `os::uSleep` overshoot).
- **ROCm 10.2.0 Specifics:** `hipStreamCreateWithPriority` is disabled in HIP 7.17.0; `hipBLASLt 1.5.0` decompresses `.dat.zlib` on first run (warm up once); watch for `AsyncEventsLoop` idle 100% CPU bug; A/B test `PAL_ALWAYS_RESIDENT=1`, `PAL_PREPINNED_MEMORY_SIZE`, `HSA_ENABLE_SDMA_GPU_POLL=1`, `HSA_ENABLE_MWAITX=0`, and `hipDeviceScheduleSpin`.
- **Header Gap:** Fix `rx7800xt_os_mem_guard.hpp` (`ram_zero_ssd_mib` is still Linux `28,160 MiB` instead of Win11 `26,112 MiB`).

### 4.10 Prefill MoE `4,500–5,000+ tok/s` Breakthrough (`moe_fused_iq_q36.cu`, `moe_fused_iq.cu`, `q36_engine.cu`)
- **Huge Discovery (`moe_fused_iq_q36.cu:130-139`, `q36_engine.cu:2007-2011`):** `native_layer_ext()` ONLY permits `q36_takes_gfx12`, so **`gfx1101` bypasses Fused WMMA MoE on ALL layers** and falls back to scalar `v_dot4`!
- **5-Step `5,000+ tok/s` Path:**
  1. **Unlock `native_h11p_kernel<T_IQ3_XXS>` for `gfx1101`** + pass `FQ::p1a_input` + `FQ::want_dm_f16(true)` (**+12–20%**, KLD Gold).
  2. **2D Expert-Major MALL Swizzle** (`G_p=2..4 × G_fb=4`) + Buffer Resource Descriptors (**+6–12%**, `ΔKLD=0.0`; AMD ROCm Oct 2026 blog measured +64% on `gfx1100`).
  3. **WMMA Instruction Interleaving + `s_setprio(1/0)` + 128 B `ssign` LUT** (**+8–15%**, `ΔKLD=0.0`; AMD blog measured +27% & VGPR 252→205).
  4. **XOR LDS (`HLD=64`) + `TP=96` (28.8 KiB < 32 KiB = 2 WG/CU)** vs `wt` double-buffer A/B (**+5–10%**, `ΔKLD=0.0`).
  5. **Hybrid `nrows < 16` `STRATA_I8_IQ_DOWN` switch + deterministic Gate/Up Split-K (`split_k=2|4`)** (**+3–7%** on small/192K chunks).

---

## Appendix — Ongoing Investigation Log
- *2026-12-07 (Round 1 — 10 subagents):* Full ledger, subsystem, and 2025–2026 RDNA 3 SOTA audit archived.
- *2026-12-07 (Round 2 — 10 subagents):* Deep-dive specs added for CMake, WDDM double-deduction/MIRA, `<=24 VGPR` GPU LoRA, 48K–64K `draft_vocab_ja_code.bin`, `<=72–96 VGPR` MoE `mode 8`, verify launch cuts, GDN `uint4×4-RG` DPP + `p16k` gap, QSA/FWHT/Octave K3V4, real `pool.cpp` Zen 5 audit, and PLE `+96 ms` + `q4lite` Eager-Verify backport.
- *2026-12-07 (Round 3 — 10 subagents, Qwen4-35B-A3B exclusive):* Measured-data forensics (PR #20 `+1.6–2.7 ms` bloat, MTP `Q4_0` fallback, `p16k` bimodal stall, `error 1314`); Dense MMVQ `Q8_PACKED`/`Q6_PACKED` interception bug & unwired `mmvq2`; `STRATA_HC_PERSIST` `gfx1101` no-op & REQ8 persistent HC; 60-CU partial megakernels & `SelfResetParityCounter` L0/L1 TDR bug; 100% VRAM Dual-GGUF `IQ2_S` cold-tail overlay; multi-turn `--serve` HIP blockades & Flide/ReplaySSM; DFlash-2 `draft_tap`/`STRATA_DF2_HIP_GRAPH` bugs + EVICT/SpecRouter; non-greedy `gfx11` sampling bug & `ja_soft_guard` MTP sync; Win11 25H2 MPO/ASPM/ULPS/timer/ROCm 10.2.0 tuning; and `moe_fused_iq_q36.cu` `gfx11` WMMA MoE bypass (**+12–20%+** to `4,500–5,000+ tok/s`).
