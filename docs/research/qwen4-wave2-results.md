# Qwen4-35B-A3B Wave 2 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `d8665b7bf` (Phase 0 + Wave 1 + complete Wave 2 brief)  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf`, `--max-context 32768 --kv int8 --spec 2 --prefill 2048 --vram-reserve-mib 512`)  
Winner-Combo Baseline (`w2_base`): `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1`

---

## Step 0 — T9 Runtime Bug Root Cause & Fix (`engine/src/core/expert_source.cpp`)

- **Root Cause**: With uniform layer-major `expert-profile.bin`, `pin by need` merges non-resident experts into 40 contiguous `hipHostRegister` ranges. With frequency-ordered `expert-profile-q4lite-freq.bin`, non-resident experts fragment into **4,511 separate `hipHostRegister` ranges**, exhausting the Windows ROCm/WDDM driver handle table (`4511 ranges registered, the driver refused the next one`) and causing the next `hipStreamCreateWithFlags` (`prefill: copy stream`) or `cublasCreate` to fail.
- **Fix**: Added a `#if defined(_WIN32) && defined(STRATA_USE_HIP)` safeguard in `engine/src/core/expert_source.cpp` (`if (need_ranges.size() > 512) need_ranges.clear();`) to automatically fall back to prefix/per-layer pinning when a non-uniform profile fragments beyond 512 ranges.
- **Verification (32K, winner combo)**:
  - `ja`: **61.64 → 63.78 tok/s (+3.5%)**, `ΔKLD = 0.003828`, `top1_same = True`, **`greedy32 = 32/32`**
  - `code`: **57.73 → 63.22 tok/s (+9.5%)**, `ΔKLD = 0.004399`, `top1_same = True`, **`greedy32 = 32/32`**
  - Verified in `w2_combo` below that `expert-profile-q4lite-freq.bin` loads cleanly **without** setting `STRATA_PIN_BY_NEED=0`.

---

## Wave 2 A/B Matrix (vs `w2_base` Winner Combo)

| Arm | Opt-in Switches (on top of `w2_base`) | 4K Prefill (tok/s) | 16K Prefill (tok/s) | `ja` Decode (tok/s) | `code` Decode (tok/s) | ΔKLD vs Ref | Top-1 Same | Verdict |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| **`w2_base`** | *(Phase 0 winner combo)* | 2,089.11 | 2,282.49 | 61.64 | 57.73 | 0.000000 | True | Baseline |
| **`w2_1_split`** | `STRATA_GDN_CHUNKED_SPLIT=1` | 2,097.51 (+0.4%) | 2,287.93 (+0.2%) | — | — | 0.000083 / 0.000024 | 2/2 | **PASS** (opt-in, ΔKLD ≤ 0.006) |
| **`w2_1_fuse`** | `STRATA_GDN_FUSE_GFX11=1` | **2,125.47** (+1.7%) | **2,320.63** (+1.7%) | — | — | 0.000021 / 0.000246 | 2/2 | **ADOPT** (clean win, ΔKLD ≤ 0.006) |
| **`w2_1_both`** | `STRATA_GDN_CHUNKED_SPLIT=1` + `STRATA_GDN_FUSE_GFX11=1` | 2,108.94 (+0.9%) | 2,273.77 (-0.4%) | — | — | 0.000065 / 0.000024 | 2/2 | Prefer `FUSE` alone |
| **`w2_2_v2`** | `STRATA_WMMA_GEMM_V2=1` (`gemm_wmma_v2_64x128x32`, 30 KB LDS) | 2,092.04 (+0.1%) | **2,306.28** (+1.0%) | — | — | 0.000000 / 0.000005 | 2/2 | **ADOPT** (ΔKLD ≤ 0.000005) |
| **`w2_3_qsa`** | `STRATA_QSA_PREFILL_FUSE_GFX11=1` (`n_q >= 64` gfx11 WMMA auto-pick) | **2,122.22** (+1.6%) | 2,281.84 (0.0%) | — | — | **0.000000 / 0.000000** | 2/2 | **ADOPT** (bit-exact Δ=0) |
| **`w2_combo`** | `FUSE_GFX11=1` + `WMMA_GEMM_V2=1` + `QSA_PREFILL_FUSE_GFX11=1` + `freq_prof` | 2,061.40 | **2,351.39** (+3.0%) | **65.83** (+6.8%) | **61.83** (+7.1%) | 0.003038 (`ja`) / 0.002371 (`code`) / 0.000063 (`4K`) / 0.000026 (`16K`) | **4/4** | **PASS** (all ΔKLD ≤ 0.006, 4/4 top-1) |

## Summary vs `llama.cpp` `b12973` Vulkan
- **Japanese 32K decode**: **65.83 tok/s** vs `llama.cpp` 35.2 tok/s (**+87.0%**; +81.3% vs MTP ON 36.3 tok/s).
- **Code 32K decode**: **61.83 tok/s** vs `llama.cpp` 36.1 tok/s (**+71.3%**; +51.5% vs MTP ON 40.8 tok/s).
- **16K prefill**: **2,351.39 tok/s** (**3.31x** over Strata default 709.74 tok/s).
- **W2-3 Phase 2** (`qsa_block_scores_topk_fused_gfx11` for 128K/256K): Deferred to next brief (`Phase 2 未着手`).
