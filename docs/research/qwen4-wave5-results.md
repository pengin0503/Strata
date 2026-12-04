# Qwen4-35B-A3B Wave 5 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `ec1d61b30`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin` + `mtp-rt-q4`)  
Base Env (`w4_base`): `STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1 STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1`

---

## Step 0 — MTP Tuning Sweep (Checkpoint 1, 256 tokens, 32K context)

| Arm | Config | `ja` Decode (tok/s) | `code` Decode (tok/s) | `ja` Accept / tok-per-round | `code` Accept / tok-per-round | ΔKLD vs `d=1` (`ja` / `code`) | Top-1 Same | Verdict |
|---|---|---:|---:|---|---|---:|:---:|---|
| **`s0_d1`** | `--mtp --spec 2` (d=1) | 97.80 | 107.08 | 70.7% / 1.71 | 89.1% / 1.90 | 0.000000 / 0.000000 | 2/2 | Baseline |
| **`s0_d2`** | `--mtp --spec 3` (d=2) | **98.89** (+1.1%) | **122.81** (+14.7%) | 47.0% / 1.93 | 78.1% / **2.55** | **0.002041 / 0.000000** | **2/2** | **ADOPT (Mainline)** |
| **`s0_d3`** | `--mtp --spec 4` (d=3) | 91.47 (-6.5%) | 123.52 (+15.4%) | 30.3% / 1.90 | 57.7% / 2.71 | 0.003106 / 0.000748 | 2/2 | Skip (JA regresses) |
| **`s0_d2_cost`** | `--mtp --spec 3 --spec-min-p 0.5` + `STRATA_SPEC_COST=1` | **99.98** (+2.2%) | 119.92 (+12.0%) | 61.6% / 1.84 | 81.4% / 2.47 | 0.003106 / 0.002682 | 2/2 | Strong JA option |
| **`s0_d3_cost`** | `--mtp --spec 4 --spec-min-p 0.6` + `STRATA_SPEC_COST=1` | 98.97 | 128.93 | 54.9% / 1.93 | 66.3% / 2.86 | 0.003106 / **0.010514** | 2/2 | **OFF** (code ΔKLD > 0.010) |
| **`s0_prob_*`** | `STRATA_SPEC_PROB=1 --coupled-draft --temp ...` | — (rc=2) | — (rc=2) | — | — | — | — | CLI flag mismatch on `strata.exe` (`--top-p` syntax); deferred |

**Recommended Mainline**: `--mtp mtp-rt-q4 --spec 3` (**d=2**): **98.89 tok/s JA / 122.81 tok/s code** (`ΔKLD ≤ 0.002041`, 3.01x vs `llama.cpp` MTP ON).

---

## Step 1 — One-Variable Switch Sweep (on `s0_d2` Mainline, 128 tokens, 32K)

| Arm | Env Switch(es) | `ja` (tok/s) | `code` (tok/s) | ΔKLD (`ja` / `code`) | Top-1 | Verdict |
|---|---|---:|---:|---:|:---:|---|
| **`s1_base`** | *(mainline `s0_d2`)* | 94.95 | 117.92 | 0.000000 / 0.000000 | 2/2 | Baseline |
| **`s1_verify_qdedup`** | `STRATA_VERIFY_QDEDUP=1` | **109.41** (+15.2%) | **129.86** (+10.1%) | **0.000437 / 0.007212*** | **2/2** | **HOLD FOR PEN REVIEW** (huge +10–15% win; `code` ΔKLD=0.007212 in 0.006–0.010 band) |
| **`s1_gr_q8_mode2`** | `STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2` | **97.69** (+2.9%) | **119.48** (+1.3%) | **0.001338 / 0.001797** | **2/2** | **ADOPT** (both ΔKLD ≤ 0.006, wins JA & code) |
| **`s1_exp8`** | `STRATA_EXP_MODE=8 STRATA_GFX11_EXP8=1` | 93.61 | 119.09 | 0.000388 / 0.002670 | 2/2 | OFF (JA -1.4%) |
| **`s1_q80_rows1`** | `STRATA_Q80_ROWS1=1` | 93.36 | 119.00 | 0.000388 / 0.001918 | 2/2 | OFF (JA -1.7%) |
| **`s1_one_tok_commit`** | `STRATA_ONE_TOKEN_COMMIT=1` | 90.52 | 115.31 | 0.000457 / 0.007212 | 2/2 | OFF (slower) |
| **`s1_gr_norm_fast`** | `STRATA_GR_NORM_FAST=1` | 93.39 | 119.44 | 0.000632 / 0.001918 | 2/2 | OFF (JA -1.6%) |
| **`s1_qfuse_hc`** | `STRATA_QFUSE_HC=1` | FAIL | FAIL | — | — | **PERMANENTLY OFF** (crash) |
| **`s1_gr_v3_pf133`** | `STRATA_GR_V3_PF=133` | 92.98 | 118.66 | 0.000632 / 0.003081 | 2/2 | OFF |
| **`s1_qsa_rows`** | `STRATA_QSA_ROWS=1` | 97.44 | 116.18 | 0.001338 / 0.007212 | 2/2 | OFF (code slower + ΔKLD 0.0072) |
| **`s1_iq512_fused`** | `STRATA_IQ512_FUSED_MAX=3` | 97.38 | 116.18 | 0.000737 / 0.006454 | 2/2 | OFF (code slower + ΔKLD 0.0065) |
| **`s1_kq512_min2`** | `STRATA_KQ512_MIN=2` | 92.99 | 115.70 | 0.000632 / 0.007212 | 2/2 | OFF |
| **`s1_iq_pf4096`** | `STRATA_IQ_PREFETCH=4096` | 93.13 | 117.98 | 0.000632 / 0.003081 | 2/2 | OFF |
| **`s1_l3_pf4`** | `STRATA_L3_PF=1 STRATA_L3_PF_TOP=4` | 94.24 | 114.47 | 0.000940 / 0.000000 | 2/2 | OFF |
| **`s1_fs_slots2`** | `STRATA_FS_SLOTS=2 STRATA_FS_AHEAD=1` | 95.97 | 110.69 | 0.000645 / 0.005531 | 2/2 | OFF (code -6.1%) |
| **`s1_df_branch`** | `STRATA_DF_BRANCH=1` | 76.69 | 91.09 | 0.001744 / 0.007212 | 2/2 | OFF (-20% regression) |
| **`s1_def_reg`** | `STRATA_DEFERRED_REGISTER=1` | 95.93 | 114.46 | 0.002171 / 0.007212 | 2/2 | OFF |

---

## Step 2 — Hardcoded Geometry Fixes (Completed & Built)
1. `engine/src/kernels/cuda/fused_gr.cu:1561`: unblocked `LR == 256` (`if (LR != 320 && LR != 256) return false;`).
2. `engine/src/kernels/cuda/native_flash_attn.cu:196`: generalized hardcoded `24` → `kCompiledGeometry.n_head`.
3. `engine/src/prefill/wmma_gemm.cu:735`: templated `kernel_hcd_exact<HX_N, HX_BN, HX_K>` and added `q4_lite` instantiation `<256, 128, 8192>` alongside Flash-Next `<320, 160, 10240>`.

## Step 3 & Step 4 — Deferred Items
- **Step 3 (`hip_unsloth_wmma` 128×128 / `STRATA_L2_PF` HIP port)** & **Step 4 (GDN small fusions)**: 未着手 (deferred).
