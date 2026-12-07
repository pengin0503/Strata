# MiniCPM5-15B-A2.5B + DSpark Optimization for AMD Radeon RX 7800 XT (16 GB, `gfx1101`)

> **Branch / Scope**: Dedicated branch `feat/rx7800xt-minicpm5-opt` (base: `rx7800xt-opt`), completely isolated from PR #20 (Qwen4) and PR #21 (Gemma 4 + Gemma-Next).
> **Hard Invariants**: All 6 `STRATA_MINICPM5_*` optimization flags are **opt-in default-OFF** (`ΔKLD = 0.0` when unset), **strict 0-SSD** (`SwapUsed == 0`), and `ink_*` files are completely untouched.

## Target Model Stack (Premise for Antigravity / Verification)

| Role | Model / Quant | Exact Size | Context / KV | Notes |
| --- | --- | --- | --- | --- |
| **Primary (128K–256K 100% VRAM)** | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) — **`Q5_K_M`** ([file](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF/blob/main/MiniCPM5-15B-A2.5B-Q5_K_M.gguf)) | `11,634,537,760` B (**`10.8355 GiB`**) | 128K `Q8_0/Q8_0` (Linux), 128K `Q8_0/Q4_0` (Win11), 256K `Q4_0/Q4_0` (Linux) | `auto_quant_v2` + `calibration-v6` imatrix; keeps all 28 attention layers, Layer 0 dense FFN, all 27 shared experts, `token_embd`, and `output.weight` at **`Q8_0`** |
| **Speculative Draft (DSpark)** | [`openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF) — **`BF16`** ([file](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/blob/main/MiniCPM5-15B-A2.5B-DSpark.gguf)) | `862,445,472` B (**`0.8032 GiB`**) | Shared embeddings & LM head, 5 layers tapping `[1, 7, 13, 19, 25]` | Official block-diffusion speculative draft (`block_size=7`, lossless target distribution, mean acceptance 4.12–5.77 tok/step) |
| **512K Full-Context Option (Linux)** | [`bartowski/MiniCPM5-15B-A2.5B-GGUF`](https://huggingface.co/bartowski/MiniCPM5-15B-A2.5B-GGUF) — **`Q4_K_M`** | `9,775,936,800` B (**`9.1046 GiB`**) | 512K `Q4_0/Q4_0` (Linux 100% VRAM + DSpark) | Leaves `+0.952 GiB` headroom under `15.50 GiB` ROCm cap |

## Exact 33-Layer Combined VRAM Budget (28L Target + 5L DSpark)

- **128K Linux (`15.50 GiB` ROCm 10.2.0 cap)**: `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) + 33L `Q8_0/Q8_0` KV (`2.191`) = **`13.830 GiB`** (`+1.670 GiB` headroom, **100% VRAM**).
- **128K Windows 11 (`14.50 GiB` / `14,848 MiB` cap)**: `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) + 33L `Q8_0/Q4_0` KV (`1.676`) = **`13.315 GiB`** (`+1.185 GiB` headroom, **100% VRAM**).
- **256K Linux (`15.50 GiB` cap)**: `Q5_K_M` (`10.8355`) + DSpark (`0.8032`) + 33L `Q4_0/Q4_0` KV (`2.320`) = **`13.959 GiB`** (`+1.541 GiB` headroom, **100% VRAM**).
- **512K Linux (`15.50 GiB` cap)**: `Q4_K_M` (`9.1046`) + DSpark (`0.8032`) + 33L `Q4_0/Q4_0` KV (`4.641`) = **`14.548 GiB`** (`+0.952 GiB` headroom, **100% VRAM**).

## Opt-In Default-OFF Flags (`ΔKLD = 0.0` When Unset)

| Environment Variable | Default | Purpose |
| --- | --- | --- |
| `STRATA_MINICPM5_RDNA3_FA` | `0` | `head_dim=128` RDNA 3 WMMA FlashAttention + fused Gated Attention (`σ(gate) ⊙ attn_out`) |
| `STRATA_MINICPM5_MOE_RDNA3` | `0` | 160E top-16 sigmoid router (`bias`, `norm_topk_prob`, `3.66` scaling) + Wave32 `n_ff_exp=512` SiLU-GLU |
| `STRATA_MINICPM5_DUAL_STREAM` | `0` | Dual-Stream Shared + Routed MoE overlap (without setting `GPU_MAX_HW_QUEUES`) |
| `STRATA_MINICPM5_NT_MALL` | `0` | GFX11 MALL policy: `NT_STREAMING` for cold routed experts, `L2_PINNED` for L0 dense + 27 shared experts + 5L DSpark |
| `STRATA_MINICPM5_PREFETCH_ROUTE` | `0` | LES 1.0 prefetch-routing (`attn_norm` → `exp_probs_b.bias` overlap) |
| `STRATA_MINICPM5_DSPARK` | `0` | Lossless DSpark block-7 speculative verification + adaptive 7/5/4 block sizing & short-output (`<=16`) guard |

## Quick Start (Ubuntu 24.04.5 LTS + ROCm 10.2.0 / Windows 11)

```bash
# 1. Apply minicpm5_moe arch patch, build for gfx1101, and tune hipBLASLt 1.5.0
bash tools/BUILD-AND-TUNE-MINICPM5-ROCM102-LINUX.sh

# 2. Serve 128K coding-agent (Q5_K_M + DSpark, Q8_0/Q8_0 KV, 100% VRAM)
bash tools/SERVE-MINICPM5-RX7800XT-LINUX.sh \
  --model /path/to/MiniCPM5-15B-A2.5B-Q5_K_M.gguf \
  --draft-model /path/to/MiniCPM5-15B-A2.5B-DSpark.gguf \
  --preset coding-agent

# 3. Run 4-gate verification (Throughput / KLD<=0.005 / SwapUsed==0 / Quality)
bash tools/BENCH-MINICPM5-RX7800XT-LINUX.sh --self-test
```

```powershell
# Windows 11 (14,848 MiB VRAM cap, 128K Q8_0/Q4_0 KV)
.\tools\SERVE-MINICPM5-RX7800XT-WIN11.ps1 -Quant q5_k_m -Ctx 131072 -Kv k8v4
```
