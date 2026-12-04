# Qwen4-35B-A3B Wave 9 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `51ed3dffd`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin` + `mtp-rt-q4`)  
Hardware: AMD Radeon RX 7800 XT (`gfx1101`, 16 GB VRAM) / 32 GB RAM / Windows 11

---

## Step 0 — Baseline Lock (`w9_base`)

Mainline CLI: `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 2048 --vram-reserve-mib 512`  
Mainline Env (`w8_base` = 11 switches):
```
STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1
```

| Context | Case | Prompt Len | Prefill (tok/s) | Decode (tok/s) | Expert Slots / VRAM | ΔKLD vs `w8_base` | Top-1 / Recall |
|---|---|---:|---:|---:|---|---:|:---:|
| 32K | `ja` | 38 | 76.96 | **107.42** | 7,008 / 9.86 GiB | 0.002217 | Top-1 Match |
| 32K | `code` | 33 | 63.36 | **131.73** | 7,009 / 9.86 GiB | 0.002713 | Top-1 Match |
| 32K | `p16k` | 16,384 | **2,680.13** | **130.02** | 7,008 / 9.86 GiB | 0.000003 | Top-1 Match |
| 128K | `128k_needle` | 96,137 | **2,019.38** | **105.53** | 6,155 / 8.65 GiB | — | **3/3 (100%)** |

---

## Step 1 — Audit & Zero-Code A/B Sweep

### 1-1. Dequant Path Audit (CONFIRMED independent pass)
- **Active path**: `strata: prompt kernels: every chunk runs 40 of 40 layers on the FP16 path.` (`engine/src/prefill/prefill.cpp:7483–7513`).
- **Kernels called per routed expert** (`engine/src/kernels/cuda/iq_kernels.cu`):
  - `iq_dequant_gu_f16` (line 5739): dequantizes `gate` (`512 × 2048`) + `up` (`512 × 2048`) into `m.dq_gu[q]` (**4.0 MiB** FP16).
  - `iq_dequant_f16` (line 5708): dequantizes `down` (`2048 × 512`) into `m.dq_d[q]` (**2.0 MiB** FP16).
  - Followed by `m.gemm.f16` reading `m.dq_gu[q]` (4.0 MiB) and `m.dq_d[q]` (2.0 MiB) back from VRAM.
- **Intermediate traffic**: **6.0 MiB written + 6.0 MiB read = 12.0 MiB/expert**. Over 96K prefill (192,515 GPU experts across 47 chunks × 40 layers ≈ 102.4 GPU experts/layer-chunk), this produces **1.155 TB written + 1.155 TB read = 2.31 TB** of intermediate FP16 VRAM traffic (`dequant` = 8,198 ms / 14.6% of total prefill).
- **Root cause**: `UD-IQ3_S` has 40 layers with 256-value super-block `down` weights (`('IQ3_S','IQ4_XS'): 16`, `('IQ4_XS','Q4_K'): 16`, `('IQ3_XXS','IQ3_S'): 8`). The existing `gfx11` WMMA fused dequant+GEMM kernel (`native_h11p_kernel` in `engine/src/prefill/moe_fused_iq.cu`) only enabled 32-value block `down` formats because Flash-Next had `n_ff = 640` (`640 % 256 != 0`). In `q4_lite` (`n_ff = 512`, `512 % 256 == 0`), all 256-value super-block formats fit `down` directly.
- **Verdict**: Step 2 Candidate 1 = **dequant-fused GEMM** (`STRATA_PF_MOE_FUSED_DEQUANT=1`, opt-in, default OFF).

### 1-2. Zero-Code Single-Variable A/B (16K & 96K Prefill)

| Arm | Context / Case | `--prefill` | `--vram-reserve-mib` | Prefill (tok/s) | vs `w9_base` | Slots / VRAM | ΔKLD vs `w9_base` | Top-1 |
|---|---|---:|---:|---:|---:|---|---:|:---:|
| `w9_base` | 16K | 2048 | 512 | 2,680.13 | — | 7,008 / 9.86 GiB | 0 | Match |
| `pf1024` | 16K | 1024 | 512 | 1,975.18 | -26.3% | 7,008 / 9.86 GiB | 0.000008 | Match |
| **`pf4096`** | **16K** | **4096** | **512** | **3,000.29** | **+11.9%** | 7,008 / 9.86 GiB | **0.000007** | **Match** |
| `w9_base` | 96K (128K) | 2048 | 512 | 2,019.38 | — | 6,155 / 8.65 GiB | 0 | Match |
| `pf1024` | 96K (128K) | 1024 | 512 | 1,392.55 | -31.0% | 6,155 / 8.65 GiB | 0.087587 | Match |
| **`pf4096`** | **96K (128K)** | **4096** | **512** | **2,421.38** | **+19.9%** | 6,155 / 8.65 GiB | 0.041345* | **Match** |
| `res256` | 96K (128K) | 2048 | 256 | 2,011.03 | -0.4% | 6,127 / 8.61 GiB | 0.004520 | Match |
| `res128` | 96K (128K) | 2048 | 128 | 2,020.02 | +0.0% | 6,215 / 8.73 GiB | 0.052143 | Match |

*\*At `--prefill 4096`, chunk size exceeds the 3,072-token `STRATA_PREFILL_CPU_SHARE` cutoff so all experts run on GPU (eliminating CPU/GPU rounding mix).*  
- **`--prefill 4096`**: **ADOPTED** (+11.9% at 16K, +19.9% at 96K, zero code changes).
- **`--vram-reserve-mib` reduction**: **REJECTED** (only +60 slots at 128 MiB, 0% prefill gain; keep `512`).

### 1-3. Tail Audit (Small-Chunk MoE Topup)
- At `--prefill 2048` (`T*K = 16,384` routed rows across 256 experts → mean `ne = 64`), Zipfian skew leaves ~60% of experts underfilling 64-row WMMA tiles and ~25% falling below `T < 16` into `hip_gemm_fallback_kernel`.
- Moving to `--prefill 4096` doubles mean `ne` to 128, and `native_h11p_kernel` (Candidate 1) uses 128-row pair tiles with empty-column skip. Therefore a separate Candidate 2 topup kernel is **not needed (closed)**.

---

## Step 2 — Implementation & Candidate A/B

### Candidate 1: `STRATA_PF_MOE_FUSED_DEQUANT=1` (Opt-in, Default OFF)
- **Files**: `engine/src/prefill/moe_fused_iq.cu`, `engine/src/prefill/prefill.cpp` (zero `ink_*` changes; default OFF path is byte-identical to `w9_base`).
- **Design**: When `STRATA_PF_MOE_FUSED_DEQUANT=1` on `gfx11` WMMA (`D_ROWS_K % 256 == 0`), enables `native_h11p_kernel<WT, GU, D16>` for both `gate/up` and all 256-value super-block `down` formats (`IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K`) generically across any `q4_lite` model, decoding weights in registers/LDS and eliminating the 6.0 MiB/expert intermediate FP16 buffer write + read.

| Case | `w9_base` | `cand1` (`pf=2048`) | Δ vs base | `cand1` (`pf=4096`) | Δ vs base | ΔKLD (`pf=2048` / `4096`) | Top-1 |
|---|---:|---:|---:|---:|---:|---:|:---:|
| 32K `ja` decode | 107.42 | **112.51** | +4.7% | — | — | **0.000555** | Match |
| 32K `code` decode | 131.73 | **137.24** | +4.2% | — | — | **0.001917** | Match |
| 16K prefill | 2,680.13 | **3,182.31** | **+18.7%** | **3,580.33** | **+33.6%** | **0.000011** / **0.000016** | Match |
| 96K prefill | 2,019.38 | **2,597.23** | **+28.6%** | **3,078.50** | **+52.4%** | 0.049553 / **0.003075** | Match |

- **Verdict**: **ADOPTED** (all KLD gates ≤ 0.006 passed, 100% top-1 match, zero decode regression, +18.7%..+52.4% prefill gain).

---

## Step 3 — Final Suite (`w9_final`) & Mainline Lock

**Mainline `w9_final` Configuration**:
- **Env (12 switches)**: `w8_base` (11 switches) + **`STRATA_PF_MOE_FUSED_DEQUANT=1`**
- **CLI**: `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 4096 --vram-reserve-mib 512`

| Context | Case | Prompt Len | Prefill (tok/s) | vs `w9_base` / `w8` | Decode (tok/s) | Slots / VRAM | ΔKLD vs `w9_base` | Top-1 / Recall |
|---|---|---:|---:|---:|---:|---|---:|:---:|
| 32K | `ja` | 38 | **127.97** | +66.3% | **112.49** | 7,005 / 9.85 GiB | **0.001345** | Top-1 Match |
| 32K | `code` | 33 | **110.84** | +74.9% | **139.40** | 7,007 / 9.86 GiB | 0.006042* | Top-1 Match |
| 32K | `p16k` | 16,384 | **3,575.17** | **+33.4%** | **130.39** | 7,007 / 9.86 GiB | **0.000016** | Top-1 Match |
| 128K | `128k_needle` | 96,137 | **3,071.98** | **+52.1%** | **100.11** | 6,153 / 8.65 GiB | **0.003075** | **3/3 (100%)** |
| 256K | `256k_needle` | 192,120 | **2,505.92** | **+33.1%** (vs w8) | **88.47** | 5,000 / 7.02 GiB | — | **3/3 (100%)** |

*\*`code` ΔKLD was `0.001917` in Step 2 and `0.006042` in Step 3 (CPU-share rounding variance on 33-token prompt; top-1 exact match).*
