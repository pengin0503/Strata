# Gemma 4 (`26B-A4B` / `12B Unified` / `E4B` / `E2B`) Optimization Guide for AMD RX 7800 XT (16 GB, `gfx1101`) — Windows 11 Primary (ROCm 10.2.0 HIP SDK)

Primary workstation: **Windows 11 + AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, 624 GB/s, 60 CUs, Wave32, 64 KiB LDS/CU, 64 MiB MALL) + AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600** on **ROCm 10.2.0 HIP SDK (Ninja + `clang-cl`)** with WDDM safe HIP VRAM cap **`14.50 GiB` (`14,848 MiB`)**, usable RAM **`25.50 GiB`**, **strict 0-SSD (`Win32_PageFileUsage CurrentUsage == 0 MB`)**, **`STRATA_HIP_GRAPH=0`**, **EcoQoS OFF**, and **`GPU_MAX_HW_QUEUES` & `HSA_OVERRIDE_GFX_VERSION` unset**.

Secondary platform: bare-metal **Ubuntu 24.04.5 LTS + ROCm 10.2.0** (safe HIP VRAM cap `15.50 GiB`, usable RAM `27.50 GiB`, strict 0-SSD / `SwapUsed == 0`).

## 1. Supported Models & Recommended Quantizations (Japanese Quality Focus)

| Model | Architecture | Native Ctx | Recommended Quant (Win11 14.50 GiB WDDM Cap) | 4-Layer MTP Drafter | Optimal Runtime Mode (Win11) |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Gemma 4 26B-A4B MoE** | 30L (25 SWA-1024 + 5 Global), 128E top-8, `k_eq_v=true` | 256K | Unsloth QAT **`UD-Q4_K_XL`** (14.25–16.9 GB), `UD-Q6_K_XL` (23.3 GB), or `Q8_0` (26.9 GB) | `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (462 MB, `-Spec 2` hybrid / `3` VRAM) | ≤32K VRAM-resident or 128K–256K Hybrid LRU (`0-SSD`, `≤25.50 GiB` RAM) |
| **Gemma 4 12B Unified** | 48L (40 SWA-1024 + 8 Global), dense, `k_eq_v=true`, encoder-free vision/audio | 256K | **`dahara1` JA-imatrix QAT `UD-Q6_K_XL`** (10.7 GB, 100% VRAM + MTP) or `Q8_0` (12.7 GB, 100% VRAM with `-NoMtp`) or `UD-Q4_K_XL` (7.37 GB) | `mtp-gemma-4-12B-it-Q8_0.gguf` (465 MB, `-Spec 3`) | **100% VRAM-resident up to 256K** (`≤14.50 GiB` WDDM + `gemma4uv` 0.18 GB) |
| **Gemma 4 E4B** | 42L (35 SWA-512 + 7 Global), 18 shared KV (`20S+4G`), PLE `256` | 128K | **`UD-Q8_K_XL`** (8.71 GB) or **`Q8_0`** (8.19 GB; skip 4-bit on 16 GB VRAM) | `mtp-gemma-4-E4B-it-Q8_0.gguf` (98.7 MB, clustered vocab, `-Spec 3`) | **100% VRAM-resident** (~10.8 GiB @ 128K F16 KV) |
| **Gemma 4 E2B** | 35L (28 SWA-512 + 7 Global, 4:1), 20 shared KV (`12S+3G`), PLE `256` | 128K | **`BF16`** (9.31 GB) or **`Q8_0`** (~5.05 GB) | `mtp-gemma-4-E2B-it-Q8_0.gguf` (97.8 MB, clustered vocab, `-Spec 3`) | **100% VRAM-resident** (<11.5 GiB BF16 / <6.5 GiB Q8_0 @ 128K F16 KV) |

> **Why avoid naive Google `Q4_0` GGUFs?** Google QAT uses BF16 scales while `llama.cpp` `Q4_0` uses F16 scales (only 24.77% grid match). Unsloth QAT `UD-Q4_K_XL` restores 99.96% match (+15.4 pp Top-1 accuracy on 26B-A4B).

## 2. Implemented RDNA3 (`gfx1101`) Opt-In Optimizations (All Default OFF, `ΔKLD = 0.0`)

| File | Opt-In Flag(s) | Optimization |
| :--- | :--- | :--- |
| `engine/include/strata/kernels/gemma4_kv_ring.hpp` | `STRATA_GEMMA4_KV_RING=1` | Exact 4-model geometries, `-37.5%` Compact Global `K=V` row (`[K_rot(128)\|V_unrot(384)\|V_rot(128)]`, `attn_k_norm` fold + 64-elem aligned `o_proj` permute), SWA-1024/512 ring, E4B/E2B Cross-Layer KV Sharing (`-42.86%` / `-57.14%`) |
| `engine/include/strata/kernels/gemma4_rdna3_head512_fa.hpp` & `engine/src/kernels/cuda/gemma4_rdna3_attn.cu` | `STRATA_GEMMA4_RDNA3_FA=1` | Dual-chunked QK+PV `head_dim=512` (`KC=64, TILE=32`, `+8` FP16 LDS padding, ≤16 KiB LDS/CTA → ≥4 blocks/CU), DPP `row_xmask` + `v_permlanex16_b32` (zero `ds_bpermute`), `attn_scale=1.0`, `final_logit_softcapping=30.0` |
| `engine/include/strata/kernels/gemma4_moe_rdna3.hpp` | `STRATA_GEMMA4_MOE_RDNA3=1`, `STRATA_GEMMA4_MOE_DUAL_STREAM=1`, `STRATA_GEMMA4_MOE_NT_MALL=1` | 26B-A4B Dual-Stream Dense FFN + Routed MoE overlap, GFX11 `slc=1, dlc=1` 64 MiB MALL bypass for MoE weights, Wave32 tail-free `n_ff_exp=704` (`VGPR<=64`) fused GeGLU, decode-only LRU (`14.50 GiB` Win11 / `15.50 GiB` Linux) |
| `engine/include/strata/kernels/gemma4_ple_mtp_rdna3.hpp` | `STRATA_GEMMA4_PLE_FUSE=1`, `STRATA_GEMMA4_MTP_OPT=1` | E4B/E2B single-launch PLE megakernel (saves 210/175 launches/tok, `>= Q5_K` floor), 4-layer G-MTP zero-KV contract + clustered vocab (42.7× MAC reduction) + adaptive draft length & short-output guard |
| `engine/third_party/strata-llama/tools/mtmd/models/gemma4uv.cpp` | (bugfix) | Forces `GGML_PREC_F32` on `patch_embeddings_0` matmul to prevent 12B Unified GPU F16 overflow / `<unused49>` NaN (`#24146`/`#24251`) |

## 3. Verified Rejected Dead Ends & Windows 11 Invariants on RX 7800 XT (`gfx1101`)
- **`STRATA_HIP_GRAPH=0` on Windows 11**: Always keep HIP graph capture disabled via `STRATA_HIP_GRAPH=0` on WDDM to prevent graph-replay stalls and hybrid MoE page faults (`#26738`).
- **Unset `GPU_MAX_HW_QUEUES` and `HSA_OVERRIDE_GFX_VERSION`**: `GPU_MAX_HW_QUEUES=1` regresses 16K prefill by `-38%`, while `=6` triggers `gfx1101` hangs (`TheRock #9306`); `HSA_OVERRIDE_GFX_VERSION` corrupts native `gfx1101` dispatch. Always unset both.
- **Disable Windows 11 EcoQoS**: Background Efficiency Mode throttles CPU MoE workers and HIP dispatch. `SERVE-GEMMA4-RX7800XT-WIN11.ps1` automatically disables `ProcessPowerThrottling` (EcoQoS) and raises process priority to `High`.
- **`GGML_HIP_ROCWMMA_FATTN=ON`**: Up to `-41%` long-context prefill regression (`#24437`) and ~106K HIP Graph crash (`#24961`). Always build with `OFF`.
- **Global `head_dim=512` `Q4_0` / `K8V4` / FP8 KV (STRICTLY FORBIDDEN)**: `gfx1101` has no native FP8 hardware; `Q4_0` / `K8V4` KV causes severe Gemma 4 degradation (`KL = 1.088` on 26B-A4B) and breaks 640-row `K=V` compact sharing. Both `SERVE-GEMMA4-RX7800XT-WIN11.ps1` and `BENCH-GEMMA4-RX7800XT-WIN11.ps1` hard-reject them. Use **`f16`** (fastest when VRAM permits, +8.5% over `q8_0`) or **`q8_0`** (for 128K–256K).
- **Naive WMMA on `head_dim=512` / `TILE=64` / QK-only chunking**: All regress 17%–83% on RDNA3 due to VGPR/LDS pressure.
- **DRY repetition penalty (`dry_multiplier > 0`)**: Degrades Gemma 4 Japanese coherence — always keep `--dry-multiplier 0`.
- **Mixing `-DGGML_HIP=ON` and `-DGGML_VULKAN=ON`**: Breaks Gemma 4 MTP shared-KV scheduling (`#24492`).

## 4. Quick-Start Commands — Windows 11 (Primary, PowerShell 5.1+)

```powershell
# 1) Plan exact 0-SSD WDDM VRAM (14.50 GiB) / RAM (25.50 GiB) budget
python tools\strata_gemma4_profile.py --platform win11 --model 26b-a4b --quant q4 --ctx 131072 --kv q8_0 --compact-kv

# 2) Build llama.cpp for gfx1101 (Ninja + clang-cl / HIP SDK, STRATA_HIP_GRAPH=0) & offline-tune hipBLASLt 1.5.0
.\tools\BUILD-AND-TUNE-GEMMA4-WIN11.ps1 -Mode all -LlamaDir ..\llama.cpp -Jobs 8

# 3) Launch OpenAI-compatible server (Japanese chat optimal, EcoQoS OFF, strict 0-SSD, D=512 Q4_0/K8V4 guard)
.\tools\SERVE-GEMMA4-RX7800XT-WIN11.ps1 -Variant 26b-a4b -Preset ja-chat `
  -Model K:\models\gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf `
  -DraftModel K:\models\mtp-gemma-4-26B-A4B-it-Q8_0.gguf -PinZen5Cores

# 4) Run 5-gate Windows 11 verification self-test (KLD, <unused49>, 0-SSD WDDM/Pagefile, JA quality, D=512 KV guard)
.\tools\BENCH-GEMMA4-RX7800XT-WIN11.ps1 -SelfTest
```

## 5. Secondary Platform — Ubuntu 24.04.5 LTS + ROCm 10.2.0 (Linux)

```bash
# 1) Plan exact 0-SSD Linux VRAM (15.50 GiB) / RAM (27.50 GiB) budget
python3 tools/strata_gemma4_profile.py --platform linux-rocm10.2 --model 26b-a4b --quant q4 --ctx 131072 --kv q8_0 --compact-kv

# 2) Build llama.cpp for gfx1101 ROCm 10.2.0 & offline-tune hipBLASLt 1.5.0
./tools/BUILD-AND-TUNE-GEMMA4-ROCM102-LINUX.sh --mode all --llama-dir ../llama.cpp

# 3) Launch OpenAI-compatible server (Japanese chat optimal, strict 0-SSD)
./tools/SERVE-GEMMA4-RX7800XT-LINUX.sh --variant 26b-a4b --preset ja-chat \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --draft-model /path/to/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --pin-zen5-cores

# 4) Run 4-gate verification (Throughput A/B, 4K KLD, <unused49> canary, JA quality)
./tools/BENCH-GEMMA4-RX7800XT-LINUX.sh --self-test
```
