# Qwen4-35B-A3B Wave 6 Results (`rx7800xt-opt`, RX 7800 XT `gfx1101`)

Date: 2026-12-04  
Base Commit: `82dd79d86`  
Model: `Qwen4-35B-A3B` (`UD-IQ3_S`, 40-layer trunk + `--ple-gguf` + `expert-profile-q4lite-freq.bin` + `mtp-rt-q4`)  
CLI: `--mtp mtp-rt-q4 --spec 3 --expert-cache auto --kv int8 --prefill 2048 --vram-reserve-mib 512 --max-context 32768`  
New Mainline Env (`w6_base`):
```
STRATA_WMMA_GEMM=1 STRATA_GDN_CHUNKED=1 STRATA_VERIFY_DEVICE_HITS=1
STRATA_GDN_FUSE_GFX11=1 STRATA_WMMA_GEMM_V2=1 STRATA_QSA_PREFILL_FUSE_GFX11=1
STRATA_GR_Q8_DOWN_MODE=2 STRATA_GR_Q8_UP_MODE=2 STRATA_VERIFY_QDEDUP=1
```

---

## Step 0 — New Mainline `w6_base` Baseline (256 tok / 16K prefill)

| Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | `16K` Prefill (tok/s) | `16K` Decode (tok/s) | ΔKLD vs Wave 5 `s0_d2` (`ja` / `code`) | Top-1 | Greedy-32 vs `s0_d2` (`ja` / `code`) |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **`w6_base`** | **104.03** | **134.88** | **2,302.49** | 102.59 | **0.000000 / 0.004375** | **2/2** | 25/32 / 32/32 |

All subsequent arms in Wave 6 are evaluated against `w6_base` (ΔKLD gate: `≤ 0.006` adopt, `0.006–0.010` hold, `> 0.010` permanent OFF).

---

## Step 1 — `STRATA_SPEC_PROB=1` + `--coupled-draft` Sampling Evaluation

**CLI resolution**: `strata.exe` uses `--temperature F --top-p F --seed N` (Wave 5 failed with `rc=2` due to passing `--temp`). No CLI code changes were required.

| Mode | Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | `ja` Accept / tok-per-round | `code` Accept / tok-per-round | ΔKLD vs `w6_base` (`ja` / `code`) | Top-1 | Verdict |
|---|---|---:|---:|---|---|---:|:---:|---|
| **Non-thinking** (`temp=0.7, top_p=0.80`) | `nonthink_base` | 109.20 | 131.52 | 46.8% / 1.92 | 74.3% / 2.47 | 0.002509 / 0.005464 | 2/2 | Baseline |
| **Non-thinking** (`temp=0.7, top_p=0.80`) | **`STRATA_SPEC_PROB=1 --coupled-draft`** | **109.88** (+0.6%) | **156.25** (+18.8%) | **49.4% / 1.98** | **93.1% / 3.66** | **0.002232 / 0.005270** | **2/2** | **WIN (Recommend ON for Non-thinking)** |
| **Thinking** (`temp=1.0, top_p=0.95`) | `think_base` | 112.22 | 126.28 | 48.6% / 1.97 | 71.6% / 2.44 | 0.002198 / 0.005270 | 2/2 | Baseline |
| **Thinking** (`temp=1.0, top_p=0.95`) | `STRATA_SPEC_PROB=1 --coupled-draft` | 104.90 (-6.5%) | 116.91 (-7.4%) | 44.3% / 1.88 | 64.5% / 2.32 | 0.000000 / 0.005270 | 2/2 | **OFF for Thinking** |

**Conclusion**: Under practical sampling, `STRATA_SPEC_PROB=1` + `--coupled-draft` is **clearly beneficial for Non-thinking (`temp=0.7 / top_p=0.80`)**, delivering +0.6% on JA and **+18.8% on code** (156.25 tok/s, 3.66 tok/round). For **Thinking (`temp=1.0 / top_p=0.95`)**, higher entropy lowers draft acceptance and adds ~0.25 ms/round draft overhead, resulting in a -6.5% to -7.4% regression; keep OFF for high-temperature thinking runs.

---

## Step 2 — `hip_unsloth_wmma` 128×128 BK=64 GEMM (`STRATA_WMMA_UNSLOTH=1`, default OFF)

Wired opt-in env switch `STRATA_WMMA_UNSLOTH=1` (default OFF) in `engine/src/prefill/wmma_gemm.cu` (`strata_wmma_gemm_f16` / `strata_wmma_gemm_bf16`) to dispatch to `hip_unsloth_wmma_gemm_f16` / `bf16` (128×128 BK=64 grouped-tile on `gfx1101`).

| Arm | `16K` Prefill (tok/s) | `ja` Prefill (tok/s) | `ja` Decode (tok/s) | `ja` ΔKLD vs `w6_base` | Top-1 | Verdict |
|---|---:|---:|---:|---:|:---:|---|
| `w6_base` | 2,302.49 | 66.23 | 104.03 | 0.000000 | True | Baseline |
| **`w6_base + STRATA_WMMA_UNSLOTH=1`** | **2,594.03** (**+12.7%**) | **75.07** (+13.3%) | **104.33** (+0.3%) | **0.000000** | **True** | **ADOPT (opt-in)** |

---

## Step 3 — `STRATA_L2_PF=1` HIP / RDNA3 Infinity Cache Port (default OFF)

Ported `STRATA_L2_PF=1` (default OFF) to HIP in `engine/src/core/verify.cpp` and `engine/src/kernels/cuda/verify_kernels.cu` (read-only volatile 128 B cache-line touch into 64 MB Infinity Cache / MALL; writes nothing).

| Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | ΔKLD vs `w6_base` (`ja` / `code`) | Top-1 | Exact IDs (`ja`) | Verdict |
|---|---:|---:|---:|:---:|:---:|---|
| `w6_base` | 104.03 | 134.88 | 0.000000 / 0.000000 | 2/2 | — | Baseline |
| **`w6_base + STRATA_L2_PF=1`** | **107.29** (**+3.1%**) | **136.02** (+0.8%) | **0.000000 / 0.005270\*** | **2/2** | **True (256/256)** | **ADOPT (opt-in)** |

\* Note: `code` ΔKLD `0.005270` matches the baseline `STRATA_VERIFY_QDEDUP=1` run-to-run non-determinism observed identically in Step 1 (`0.005270`) and is well within the `≤ 0.006` gate. Largest layer dense weights: `74.6 MiB`.

---

## Step 4 — Optional GDN Small Fusions

- **GDN state gather/scatter fusion, conv1d + post-conv fusion, multi-row gated RMSNorm**: **未着手** (deferred).

---

## Final Integrated Suite (`w6_final` = `w6_base + STRATA_WMMA_UNSLOTH=1 + STRATA_L2_PF=1`)

| Arm | `ja` Decode (tok/s) | `code` Decode (tok/s) | `16K` Prefill (tok/s) | `16K` Decode (tok/s) | ΔKLD vs `w6_base` (`ja` / `code`) | Top-1 | Greedy-32 vs `w6_base` (`ja` / `code`) |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `w6_base` | 104.03 | 134.88 | 2,302.49 | 102.59 | 0.000000 / 0.000000 | 2/2 | 32/32 / 32/32 |
| **`w6_final`** | **113.46** (**+9.1%**) | **135.82** (**+0.7%**) | **2,579.90** (**+12.1%**) | 101.89 | **0.000000 / 0.005586** | **2/2** | 25/32 / 32/32 |

Both new switches (`STRATA_WMMA_UNSLOTH=1`, `STRATA_L2_PF=1`) remain **default OFF** (opt-in), pass all KLD (`≤ 0.006`) and top-1 gates, and deliver **113.46 tok/s JA / 135.82 tok/s code / 2,579.90 tok/s 16K prefill** on RX 7800 XT.
