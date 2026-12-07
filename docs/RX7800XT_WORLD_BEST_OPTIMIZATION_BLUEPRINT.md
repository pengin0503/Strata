# RX 7800 XT (`gfx1101`) World-Best Optimization Blueprint (2026-12-07)

> **Living Investigation & Architecture Document** (`pengin0503/Strata`, branch `rx7800xt-opt`)
> Baseline: `SC117 GSQ-RCO IQ3_XXS + PLE Q5_1` (`8,768 slots`, `14848 MiB` WDDM cap) — `ja` **`126.42 tok/s`** (no LoRA) / **`109.73 tok/s`** (GPU LoRA), `code` **`161.03 tok/s`**, `p16k` **`3,904.19 tok/s`**.
> This document collects **verified bottlenecks, untested/dormant assets, and concrete next-generation optimization designs** across all subsystems. Append future research findings here.
> **Rule:** Never re-test confirmed dead ends in `docs/RX7800XT_MEASURED_LEDGER.md`. Keep all new optimizations opt-in (`ΔKLD = 0.0` or `≤ 0.004`).

---

## 1. Stage 1 — Quick Wins & Dormant Assets (Zero/Minimal Code Risk, `ΔKLD = 0.0`)

### 1.1 Fix WDDM DXGI Budget Double-Deduction (`expert_cache.cpp:749`, `device.cu:296`)
- **Root Cause:** `device.cu` returns `free_bytes = local.Budget - effective_usage` while keeping `total_bytes = 16,384 MiB`. `ExpertCache::open()` computes `used_b = total_b - free_b`, which adds `(total_b - local.Budget)` (DWM/WDDM reserve) onto the process's own usage before comparing against `safe_cap_b` (`14848 MiB`).
- **Fix:** Compute `allowed = min(dxgi_free, safe_cap_b - process_used_b)` and wire `DeviceArena` allocations into `WddmDxgiReclaimTracker` alongside `ExpertCache`.
- **Expected Gain:** Recovers **~0.8–1.2 GiB** (~600–900 experts), raising physical residency from **85.6% (8,768) → 91–94% (~9,350–9,650 / 10,240)**.
- **Follow-up:** Lower `STRATA_WDDM_ANTI_SAWTOOTH_RESERVE_MIB` from `768` to `384–512` under `STRATA_HIP_GRAPH=0` (+256–384 MiB), and wire per-layer `MiraHotStageCache` + Pinned Staging Ring for **95–97%+ effective hit rate**.

### 1.2 Test Dormant Bit-Exact Flags Already in Tree
Validate via 1-var A/B on `IQ3_XXS` (32K / 96K / 192K):
- `STRATA_VERIFY_DEVICE_HITS=1` (eliminates 40-layer `flagA`/`flagB`/empty PCIe `grouped` nodes when `--pcie-frac 0`)
- `STRATA_DF_PLE=1` (single-pass Layer-1 PLE post-processing, currently unlinked from `MEGA_FUSE`)
- `STRATA_ATTN_RDNA3_DPP=1` + `STRATA_ATTN_MERGE_V2=1` (`NC=4`, `reduce12` permlane 60→16, 4-cell V load)
- `STRATA_SCORES_THREAD=1` + `STRATA_SCORES_DX=1` + `STRATA_TOPK_MULTI=1` + `STRATA_TOPK_SAMPLE=1` (long-context prefill/select)
- `STRATA_KV_V_TQ4=1` (norm-preserving 4-bit Gaussian Lloyd-Max V at identical 18 B/32-elem footprint for 192K needle 3/3)
- Profile exact node/kernel breakdown first with `STRATA_VERIFY_NODES=1`, `STRATA_VERIFY_PROFILE=1`, `STRATA_MTP_PROFILE=1`.

### 1.3 Fix CPU Cold Pool Synchronization & Win11 Core Affinity (`zen5_hybrid_scheduler.hpp`, `zen5_expert_fastpath.hpp`)
- **Fast-path `cold_count == 0`:** Skip `slot.clear_outputs()` and CPU mailbox/PCIe sync completely on all-hit layers (~29%+ of layers).
- **Eliminate `consumer_mutex_` contention:** Replace 7-worker mutex spinning around `LockFreeSpscRing` with lockless generation-counter broadcast + parallel row-splitting (`zen5_thread_row_range`).
- **Fix Windows 11 Ryzen 7 9700X SMT mask:** `0x7F` packs 7 threads onto 4 physical cores (even=physical, odd=SMT sibling on Win11). Dynamically query `GetLogicalProcessorInformationEx` for 7 physical cores + 1 WDDM/GPU core, and call `SetThreadAffinityMask`.
- **MSVC `_mm_pause()` + `SeLockMemoryPrivilege`:** Add `_MSC_VER` branch for `_mm_pause()` in `cpu_relax_pause()`, and call `OpenProcessToken` + `AdjustTokenPrivileges(SE_LOCK_MEMORY_NAME)` at startup for true 2 MiB Large Pages.
- **Zen 5 AVX-512 VNNI:** Upgrade SSE2-only Q8_0 GEMV (`zen5_expert_fastpath.hpp:438`) to AVX-512 FMA / VNNI (`_mm512_dpbusd_epi32`) with multi-column `M=1..4` reuse.

---

## 2. Stage 2 — 5 High-Leverage Architectural Breakthroughs

### 2.1 Eliminate GPU LoRA Penalty (`ja 109.73 → ~124–125 tok/s`)
- **Move LoRA inside verify window (`verify.cpp:3375`):** Remove the post-`cudaStreamSynchronize` LoRA apply (`4484`) that forces a redundant `argmax_rows`, a second `sample_tokens`, and a second WDDM `cudaStreamSynchronize` (`4525`).
- **Load-time `B_T[R, V_pad]` transpose + Warp-per-Token LDS `proj_b` (`verify_kernels.cu:2478`):**
  - Fixes ~19-cacheline strided non-coalesced reads on odd `rank` (`29/37`) and `T`-times redundant `B` reads.
  - Use `blockDim=(32, T_tile)` where each warp handles 1 token and shares `s_B[16][32]` in LDS, keeping **`float acc` to 1 VGPR** (avoids the `MAX_T=8` VGPR spill that regressed `+0.4 ms/round`).
- **Vectorize `proj_a` (`uint4` + Wave32 shuffle)** and fuse **`proj_b + argmax_pass1`** for greedy decoding.
- **Isolate `use_bitplane` impact (`verify.cpp:3272`):** Measure LoRA-OFF with `use_bitplane=0`; if large, add `||B[v]||_2 * ||z||_2` upper-bound pruning so bitplane stays active (`ΔKLD = 0.0`).

### 2.2 Cut MTP `3.0 ms/round → <1.5 ms/round` + Suffix Hybrid (`mtp.cpp`)
- **Why `3.0 ms`:** `dhead_ == nullptr` forces MTP to scan all **248,320 vocab rows** (~417–540 MB) twice per round, while MTP Attention scans the full **32K dense window**.
- **JA+EN+Code `draft_vocab_ja_code.bin` (48K–64K) + `--mtp-q4 all`:** Shrinks Head GEMV 6–7× (~55–74 MB/step) and `dense.bin` into the 64 MiB MALL (**-1.2 to -1.6 ms/round**).
- **`STRATA_MTP_WINDOW=2048` (or `4096`):** Cuts MTP dense KV scan 8–16× (**-0.25 to -0.40 ms/round**).
- **Zero-bubble `MTP + SuffixDrafter`:** Keep `mtp.cpp:2089` batch launch intact (avoid `STRATA_MTP_CUM_P` intra-round `wait_step(0)` bubble); enable `STRATA_SHADOW_SAM=1` + `--lookup-chain` to extend `T=4..6` at ~0 ms cost, and wire `AdaptiveDraftWidthController` **between rounds** once MTP is `<1.5 ms`.

### 2.3 Upgrade `IQ3_XXS` MoE Kernels (`iq_kernels.cu`) — Raise `mode 7` & Unlock True `mode 8`
- **Fix `native_gu_lds_kernel<18, 1, true>` (`SG==1`):** Replace legacy `gfx906` `dp4a(g^m,u) - dp4a(m,u)` with `iq3_swar_neg` (halves `v_dot4_i32_iu8` from 16 → 8 per 32 weights) and hoist `Split<18>::load` out of the `NTC` loop for `NTC > 1`.
- **Replace 16-bit `get_int_b2` with `__builtin_memcpy`:** Load `q3_packed` as `uint64_t` (`global_load_dwordx2`) + `uint32_t` (`2` VMEM ops instead of `6` + `3` VALU).
- **Halve random LDS gathers & bank conflicts:** Enable `STRATA_IQ3_SWAR_NEG=1` (16 → 8 random LDS lookups, `sgrid` 2 KB → 1 KB), convert LDS activations to 16B-aligned SoA for `ds_load_b128`, and replace `__shfl_xor_sync` (`ds_bpermute`) with `rdna_mmvq.cu`'s `__builtin_amdgcn_update_dpp` + `permlanex16`.
- **Split `NTC == 1` kernel:** Decouple `T=1` decode from `switch(cn)` (`NTC=4` VGPR ceiling) with on-the-fly unpack-dot fusion (targets ≤96 VGPR = 16 waves/SIMD32 on `gfx1101`'s 24-VGPR granularity) so `native_gu_fused_kernel` (true `mode 8`) beats `mode 7`.

### 2.4 Slash WDDM Kernel-Launch Floor in `verify.cpp` (~1,000–1,400 nodes/round)
- **Producer-side `STRATA_QIL` (`q8_1` interleave) fusion (~81 launches saved):** Unlock HIP `native_quantize_q8_1_il` and emit `xil_` directly from `fused_gr_read_multi` and `gdn_step_norm_multi`.
- **Partial-residency `STRATA_LFUSE` (80–120 launches saved):** Lift the `ar_on()` restriction on `lfuse_on()` via `hits_in_combine` + `bf16_gemv_fp32_mmvf_multi_aux`.
- **Fuse `top10 + resident_hits_plan + doorbell_publish_res` (~80 launches saved):** Single kernel per layer, advancing CPU doorbell wakeup latency.
- **HIP parity for QSA `native_qsa_rms_norm_rope` (~40 launches saved)** and benchmark `STRATA_VERIFY_ASYNC_LAUNCH=1`.

### 2.5 GDN & QSA Long-Context (96K–192K) Optimizations
- **GDN Decode (`fused_gdn.cu`):** Move `gdn_step_norm_vec2_kernel` to `uint4` (128-bit) with 4 row-groups per Wave32 using DPP (eliminates `red_kv`/`red_o` LDS + 2 barriers), single-launch `split2` via 2-slot atomic completion, `[h_v, S, S]` layout, and opt-in **BF16 state packing** (halves 60–108 MiB → 30–54 MiB to fit 64 MiB MALL; requires KLD gate).
- **GDN Prefill `p16k` (`kernels.cu`, `wmma_gemm.cu`):** Keep `STRATA_GDN_MMA=0` (FP16 WMMA avoids `bf(float)` software emulation), remove redundant FP16→FP32→FP16 roundtrips in `gw_load<H16=true>`, enable `gw_touch_h16`, port prefetching to `gdn_wmma_scan_split_kernel` (60-CU saturation), explore `GW_CK=32`, replace `gdn_conv_l2_h16_kernel` with barrier-free `gdn_conv_w_h16_kernel`, and tile `kernel_hcdown_silu` (`BN=64`) + `gr_upmix_kernel` (`UM_D=32`, 2 WG/CU).
- **QSA / 192K (`qsa_pattn.cu`, `qsa_select.cu`, `kv_q4.cu`):**
  - Remove `v_q4 != nullptr` block in `qsa_pattn.cu:503` and template `ps_value_d4_kernel` for `k8v4` (+15–17% prefill).
  - Fuse `fwht256_kernel` + `kv_append_q4_batch_kernel` (saves ~7.68 GB FP32 VRAM traffic at 192K).
  - Fix `STRATA_QSA_INDEXER_INT8=1` (incremental block quantization + GPU Radix threshold instead of 2× `cudaStreamSynchronize` per query).
  - If 192K squeezes `14848 MiB`, wire **partial-RoPE-64 protected Octave K3V4** (~35–39% KV savings, preserves needle 3/3).

---

## 3. Stage 3 — `q4lite` Cross-Pollination & Gemma 4 / MiniCPM5 Day-1 Targets

- **`q4lite` → `strata.exe`:** Port Eager verify fusion (`STRATA_Q4_EAGER_VERIFY_OPT`, up to 514 launches saved at `N=5..8`), `k_gemv2_swiglu_fwht128_s8` (1-kernel Shared Expert + FWHT), GPU-side `steps_kernel` (zero H2D sync), and 2-stage `PleTable::issue()/collect()` overlap.
- **`strata.exe` → `q4lite`:** Port `WddmDxgiReclaimTracker`, `STRATA_QSA_INDEXER_INT8`, `OctaveKV`, MIRA 2-stage hot cache, and Zen 5 AVX-512 cold pool.
- **`D:\Models\Gemma4` (PR #21) Day-1:** Avoid raw Google `Q4_0` (use Unsloth/QAT GGUF); never use 4-bit/FP8 KV on `head_dim=512` (use `f16` when VRAM allows, or `q8_0 + STRATA_GEMMA4_KV_RING=1`); keep `--dry-multiplier 0`.
- **`D:\Models\MiniCPM5-15B-A2.5B` (PR #22) Day-1:** `Profile 1C` (`bartowski Q5_K_M` + DSpark BF16 + `OctaveKV 3-bit` = **13.864 GiB** peak, 256K 100% VRAM, 0-SSD) with lossless core flags (`RDNA3_FA`, `MOE_RDNA3`, `DUAL_STREAM`, `NT_MALL`, `PREFETCH_ROUTE`, `DSPARK`, `MONOMOE`, `OS_TUNE`).

---

## Appendix — Ongoing Investigation Log (Append New Findings Below)
- *2026-12-07:* Initial 10-agent audit completed and archived here.
