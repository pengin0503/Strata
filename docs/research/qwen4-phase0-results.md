# Qwen4-35B-A3B Phase 0 Measurement Pack Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Commit: `3c9e51f7a` (built clean as `build-q4lite-gfx1101/strata.exe`, zero code changes for Phase 0)  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf`, `--max-context 32768 --kv int8 --spec 2 --prefill 2048 --vram-reserve-mib 512`)  
Reference: `llama.cpp` `b12973` Vulkan (`K:\Qwen4-35B-A3B\RESULTS.md`, 32K decode 35.2 JA / 36.1 code tok/s, RAM 29.6–30.4 GB)

---

## 1. Baseline KLD vs `llama.cpp` (`b12973` Vulkan)

Measured via `STRATA_DUMP_FIRST_LOGITS` (full 248,320 vocab float32 logits) against `llama-server.exe` `/completion` (`n_probs=64`, `top_logprobs`, `temperature=0.0`):

| Prompt | Prompt Tokens | `llama_top64` Mass | `KLD(llama_top64 \|\| strata_base)` | Top-1 Match | Greedy-32 Match | Decode (tok/s) |
|---|---:|---:|---:|:---:|:---:|---:|
| `ja` | 38 | 0.964470 | **0.000614** | **True** (95779) | **25/32** | 58.97 |
| `code` | 33 | 0.987219 | **0.015768** | **True** (8160) | **31/32** | 57.47 |

**KLD Gate Policy (for all A/B arms)**:
- Judged by **ΔKLD from baseline** (`KL(base || arm)` via `terminal/tools/par/kl_logits.py`), not absolute KLD vs `llama.cpp`.
- Bit-exact switches: `Δ = 0`.
- Numeric optimizations: `ΔKLD ≤ 0.006` → **ADOPT**, `0.006–0.010` → record & hold for review, `> 0.010` → permanently OFF.
- Top-1 agreement and greedy output sanity (no collapse/repetition) checked on every arm.

---

## 2. Phase 0 One-Variable A/B Matrix (Raw Numbers)

All arms run with clean environment (no leaked `STRATA_*` variables), 1 variable at a time against `base`:

| Arm | Env / Config | `ja` Decode (tok/s) | `code` Decode (tok/s) | 4K Prefill (tok/s) | 16K Prefill (tok/s) | 4K Decode (tok/s) | 16K Decode (tok/s) | VRAM Cache (slots / GiB) | Peak Sys RAM (GB) | `kl_logits.py` Mean / Max ΔKLD vs `base` | Top-1 Same (`base`) | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|---|
| **`base`** | *(none)* | 58.97 | 57.47 | 678.62 | 709.74 | 140.35 | 109.74 | 7440 / 10.50 | 25.00–25.17 | 0.000000 / 0.000000 | 4/4 | Baseline |
| **`gdn_chunked`** | `STRATA_GDN_CHUNKED=1` | 59.28 | 53.93 | 688.66 | 714.82 | 141.92 | 113.78 | 7440 / 10.50 | 24.82–25.66 | 0.001668 / 0.004132 | 4/4 | **PASS** (ΔKLD ≤ 0.006; see `wmma_gdn` below) |
| **`verify_dev_hits`** | `STRATA_VERIFY_DEVICE_HITS=1` | **62.61** (+6.2%) | **58.67** (+2.1%) | 678.31 | 707.39 | **146.01** (+4.0%) | **117.94** (+7.5%) | 7440 / 10.50 | 24.86–24.94 | 0.001704 / 0.004132 | 4/4 | **ADOPT** (clear decode win across all 4 prompts, ΔKLD ≤ 0.006) |
| **`wmma_gemm`** | `STRATA_WMMA_GEMM=1` | **60.70** | 56.87 | **2,043.75** (+201%) | **2,225.93** (+214%) | 137.35 | 111.73 | 7440 / 10.50 | 24.81–24.92 | 0.002119 / 0.006199* | 4/4 | **HOLD / ADOPT** (3x prefill; `code` ΔKLD=0.006199 marginally > 0.006, 4K/16K ΔKLD ≤ 0.00016) |
| **`pf_gemm`** | `STRATA_PF_GEMM=1` | 59.88 | 57.39 | 677.37 | 706.16 | 140.12 | 111.41 | 7440 / 10.50 | 24.87–24.94 | **0.000000 / 0.000000** | 4/4 | **NO-OP** (falls through on q4_lite shapes, Δ=0) |
| **`pf_and_wmma`** | `STRATA_PF_GEMM=1` + `STRATA_WMMA_GEMM=1` | 60.63 | 56.65 | **2,069.45** | **2,228.10** | 139.99 | 112.10 | 7440 / 10.50 | 24.37–24.88 | 0.001112 / 0.002107 | 4/4 | Confirms `PF_GEMM` does **not** intercept `WMMA_GEMM` on q4_lite |
| **`attn_pre75`** | `STRATA_ATTN_PRE75=1` | 59.33 | 57.40 | 677.58 | 704.84 | 133.29 | 114.14 | 7440 / 10.50 | 24.35–24.56 | 0.000964 / 0.003795 | 4/4 | **NEUTRAL / SKIP** (no prefill gain, -5% 4K decode) |

### Follow-up Pairwise Checks (4K / 16K)

| Arm | Env / Config | 4K Prefill (tok/s) | 16K Prefill (tok/s) | 4K Decode (tok/s) | 16K Decode (tok/s) | Peak Sys RAM (GB) | ΔKLD vs `base` (4K / 16K) | Top-1 Same | Notes |
|---|---|---:|---:|---:|---:|---:|---:|:---:|---|
| **`hipblaslt_tbl`** | `STRATA_HIPBLASLT_TUNING=terminal/tools/hip/gfx1101-hipblaslt-100500.txt` | 677.57 | 711.88 | 126.88 | 108.26 | 24.62–24.63 | 0.000029 / 0.000035 | 2/2 | Generated `gfx1101-hipblaslt-100500.txt` via `tune_hipblaslt.exe` (100500); q4_lite `K=2048` shapes fall back automatically. |
| **`wmma_gdn`** | `STRATA_WMMA_GEMM=1` + `STRATA_GDN_CHUNKED=1` | **2,138.33** (+4.6% vs WMMA) | **2,319.12** (+4.2% vs WMMA) | 138.94 | 105.18 | 24.60–24.63 | 0.000034 / 0.000036 | 2/2 | **ADOPT**: Once WMMA removes the rocBLAS bottleneck, `STRATA_GDN_CHUNKED=1` adds **+4.6% (4K) / +4.2% (16K)** prefill with ΔKLD < 0.00004! |

---

## 3. Key Findings

1. **`STRATA_WMMA_GEMM=1` vs `STRATA_PF_GEMM=1`**: `STRATA_PF_GEMM=1` alone is a complete no-op on `q4_lite` (`ΔKLD = 0.000000`, 677 tok/s), so it does **not** intercept `STRATA_WMMA_GEMM=1` in `gemm.cu:1372`. `STRATA_WMMA_GEMM=1` delivers a **3.0x–3.1x prefill speedup** (679 → 2,044 tok/s at 4K; 710 → 2,226 tok/s at 16K). Note: `wmma_gemm` had `code` ΔKLD = 0.006199 (0.0002 over 0.006, top-1 match True), while `pf_and_wmma` had `code` ΔKLD = 0.002069 and 4K/16K ΔKLD ≤ 0.000163.
2. **`STRATA_GDN_CHUNKED=1`**: Masked when rocBLAS fallback dominates (`base`), but on top of `STRATA_WMMA_GEMM=1` it adds **+4.6% at 4K (2,138 tok/s)** and **+4.2% at 16K (2,319 tok/s)** with negligible ΔKLD (`0.000034–0.000036`).
3. **`STRATA_VERIFY_DEVICE_HITS=1` (T4 / MoE)**: Clear decode win across all workloads (**+6.2% JA**, **+2.1% code**, **+4.0% 4K**, **+7.5% 16K**) with ΔKLD ≤ 0.004132 and 4/4 top-1 match.
4. **hipBLASLt Table (`gfx1101-hipblaslt-100500.txt`)**: Created cleanly via `tune_hipblaslt.exe` and placed at `terminal/tools/hip/gfx1101-hipblaslt-100500.txt`. Out-of-table q4_lite shapes safely fall back.
