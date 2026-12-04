# Qwen4-35B-A3B Wave 8 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `a2ef6bd37`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin` + `mtp-rt-q4`)  
Mainline CLI: `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 2048 --vram-reserve-mib 512`  
Mainline Env (`w7_base`, 11 switches):
```
STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
STRATA_WMMA_UNSLOTH=1 STRATA_L2_PF=1
```

---

## Step 0 — Baseline Lock (`w8_base`, 32K & 128K Needle)

| Context | Case | Prompt Len | Prefill (tok/s) | Decode (tok/s) | Expert Slots / VRAM | ΔKLD vs `w7_base` | Top-1 / Recall |
|---|---|---:|---:|---:|---|---:|:---:|
| 32K | `ja` | 38 | 76.82 | **111.43** | 7,005 / 9.85 GiB | **0.002232** | Top-1 Match |
| 32K | `code` | 33 | 65.82 | **139.87** | 7,007 / 9.86 GiB | **0.000907** | Top-1 Match |
| 32K | `p16k` | 16,384 | **2,673.71** | **130.26** | 7,007 / 9.86 GiB | — | — |
| 128K | `128k_needle` | 96,137 | **2,009.00** | **105.09** | 6,153 / 8.65 GiB | — | **3/3 (100%)** |

All metrics cleanly reproduce Wave 7 (`w7_base`), with `ΔKLD ≤ 0.002232` (`≤ 0.006` gate) and 3/3 needle recall at 96K filled context.

---

## Step 1 — 128K (96K-token) Prefill Breakdown & QSA Phase 2 Go/No-Go

Measured on `needle_96k_tokens.txt` (96,136 prefill tokens across 47 chunks, `--max-context 131072 --max-new 1`) with `STRATA_PREFILL_TIMING=1` (`GPU timeline 56,142 ms`, `wall 56,147 ms`, `host staging 10,374 ms`):

| Category | Phase (`PfTimer`) | GPU Time (ms) | Share (%) |
|---|---|---:|---:|
| **QSA Indexer + Select (Phase 2 target)** | `qsa select` | 2,271 | 4.0% |
| | `qsa: indexer gemms` | 53 | 0.1% |
| | `qsa indexer` | 1 | 0.0% |
| | **Subtotal (QSA indexer path)** | **2,325** | **4.14%** |
| **QSA Other** | `qsa attn` | 3,093 | 5.5% |
| | `qsa proj` | 2,339 | 4.2% |
| | `qsa: norm/rope/kv append/q prep` | 206 | 0.4% |
| **MoE (GEMM + Dequant + Routing/Staging)** | `gemm gate/up` | 13,917 | 24.8% |
| | `gemm down` | 10,607 | 18.9% |
| | `dequant` | 8,198 | 14.6% |
| | `wait copy` | 1,448 | 2.6% |
| | `router+shared` | 1,435 | 2.6% |
| | `combine` | 977 | 1.7% |
| | `gather` | 622 | 1.1% |
| | `host grouping` | 392 | 0.7% |
| | **Subtotal (MoE)** | **37,596** | **67.0%** |
| **Hyper-Connection (HC)** | `hc read` (up / down+silu / inject / mix / base) + `hc write` | 5,209 | 9.3% |
| **GDN** | `gdn` + `gdn conv+gates` + `gdn out proj` + `gdn recurrence` | 5,018 | 8.9% |
| **Other** | `embed+steps` + `ple` | 354 | 0.6% |

### Go/No-Go Verdict (Step 2)
- **Criterion**: Implement QSA Phase 2 (`qsa_block_scores_topk_fused_gfx11`) only if the QSA indexer path accounts for **≥ 10%** of total prefill time.
- **Measured**: **4.14%** (`2,325 ms / 56,142 ms`), well below the 10% threshold.
- **Verdict**: **NO-GO — QSA Phase 2 is permanently closed ("費用対効果なし")**. Step 2 was skipped; engine binary remains unchanged from `w7_base`.
- **Insight**: The 25% prefill throughput drop from 16K (2,674 tok/s) to 96K (2,009 tok/s) is dominated by MoE (`67.0%`, amplified by fewer resident expert slots at 128K: `6,153` vs `7,005`) plus `qsa attn` (5.5%) and `qsa select` (4.0%).

---

## Step 3 — 256K Long-Context Finish (Needle 3-Point & Speed)

Measured with `w7_base` env + `--max-context 262144 --kv int8 --prefill 2048 --vram-reserve-mib 512`:

| Context | Case | Prompt Len | Load / RC | Prefill (tok/s) | Decode (tok/s) | Expert Slots | Expert VRAM | Peak RAM | Result / Notes |
|---|---|---:|:---:|---:|---:|---:|---:|---:|---|
| 32K (ref) | `ja` / `code` / `p16k` | 38 / 33 / 16,384 | OK (0) | 2,673.71 (16K) | 111.43 / 139.87 | 7,005–7,007 | 9.85 GiB | ~24.0 GB | Baseline |
| 128K (ref) | `128k_needle` | 96,137 | OK (0) | 2,009.00 | 105.09 | 6,153 | 8.65 GiB | ~24.5 GB | **3/3 needles hit** |
| **256K** | `256k_ja` | 38 | **OK (0)** | 77.63 | **97.90** | **4,999** | **7.02 GiB** | **24.51 GB** | -12.1% vs 32K `ja` |
| **256K** | `256k_code` | 33 | **OK (0)** | 68.71 | **115.20** | **5,000** | **7.02 GiB** | **24.53 GB** | -17.6% vs 32K `code` |
| **256K** | `256k_needle` | **192,120** | **OK (0)** | **1,883.07** | **87.83** | **5,000** | **7.02 GiB** | **24.61 GB** | **3/3 needles hit (100%)** |

### 256K Needle-in-a-Haystack (192,120 tokens, ~73% of 256K)
Three needles placed at ~15% (~29K), ~50% (~96K), and ~85% (~163K) depth:
- **Alpha (~15%)**: `AMBER-7419` → **HIT**
- **Beta (~50%)**: `Dr. Kenji Morimoto` → **HIT**
- **Gamma (~85%)**: `418.75 MHz` → **HIT**
- **Result**: **3/3 exact recall** (`1,883.07 tok/s` prefill in ~102 s, `87.83 tok/s` decode, `24.61 GB` peak RAM). QSA's 2,048-token sparse budget scales cleanly to 192K filled context (~94× the sparse budget) with zero recall loss and bounded decode latency.

---

## Summary & Final Status
- **Engine binary**: Unchanged from `w7_base` (Step 2 closed as No-Go based on 4.14% < 10% profile evidence).
- **Long-context closure**: Both **128K** (96K needle, 2,009 tok/s prefill, 105 tok/s decode, 3/3) and **256K** (192K needle, 1,883 tok/s prefill, 87.8 tok/s decode, 3/3, 24.6 GB RAM) are verified and production-ready on RX 7800 XT 16 GB VRAM / 32 GB RAM.
