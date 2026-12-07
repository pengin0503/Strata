# Gemma 4 (`26B-A4B` / `12B Unified` / `E4B` / `E2B`) Optimization Guide for AMD RX 7800 XT (16 GB, `gfx1101`) + Ubuntu 24.04.5 LTS + ROCm 10.2.0

Target workstation: **AMD Radeon RX 7800 XT (`gfx1101`, 16 GB GDDR6, 624 GB/s, 60 CUs, Wave32, 64 KiB LDS/CU, 64 MiB MALL)** + **AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512)** + **32 GB DDR5-5600** on bare-metal **Ubuntu 24.04.5 LTS + ROCm 10.2.0** (safe HIP VRAM cap `15.50 GiB`, usable RAM `27.50 GiB`, **strict 0-SSD / `SwapUsed == 0`**).

## 1. Supported Models & Recommended Quantizations (Japanese Quality Focus)

| Model | Architecture | Native Ctx | Recommended Quant (16 GB VRAM) | 4-Layer MTP Drafter | Optimal Runtime Mode |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Gemma 4 26B-A4B MoE** | 30L (25 SWA-1024 + 5 Global), 128E top-8, `k_eq_v=true` | 256K | Unsloth QAT **`UD-Q4_K_XL`** (14.25 GB) or `UD-IQ4_XS` (13.6 GB) | `mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (462 MB, `--spec 2` hybrid / `3` VRAM) | ≤32K VRAM-resident or 128K–256K Hybrid LRU (`0-SSD`) |
| **Gemma 4 12B Unified** | 48L (40 SWA-1024 + 8 Global), dense, `k_eq_v=true`, encoder-free vision/audio | 256K | **`dahara1` JA-imatrix QAT `UD-Q4_K_XL`** (6.9 GB) or Unsloth `Q5_K_M` (8.41 GB) | `mtp-gemma-4-12B-it-Q8_0.gguf` (465 MB, `--spec 3`) | **100% VRAM-resident up to 256K** (+ `gemma4uv` 0.18 GB) |
| **Gemma 4 E4B** | 42L (35 SWA-512 + 7 Global), 18 shared KV (`20S+4G`), PLE `256` | 128K | **`Q8_0`** (7.48–8.03 GB; skip 4-bit on 16 GB VRAM) | `mtp-gemma-4-E4B-it-Q8_0.gguf` (98.7 MB, clustered vocab, `--spec 3`) | **100% VRAM-resident** (~10.8 GiB @ 128K F16 KV) |
| **Gemma 4 E2B** | 35L (28 SWA-512 + 7 Global, 4:1), 20 shared KV (`12S+3G`), PLE `256` | 128K | **`Q8_0`** (~4.5–5.0 GB) | `mtp-gemma-4-E2B-it-Q8_0.gguf` (97.8 MB, clustered vocab, `--spec 3`) | **100% VRAM-resident** (<6.5 GiB @ 128K F16 KV) |

> **Why avoid naive Google `Q4_0` GGUFs?** Google QAT uses BF16 scales while `llama.cpp` `Q4_0` uses F16 scales (only 24.77% grid match). Unsloth QAT `UD-Q4_K_XL` restores 99.96% match (+15.4 pp Top-1 accuracy on 26B-A4B).

## 2. Implemented RDNA3 (`gfx1101`) Opt-In Optimizations (All Default OFF, `ΔKLD = 0.0`)

| File | Opt-In Flag(s) | Optimization |
| :--- | :--- | :--- |
| `engine/include/strata/kernels/gemma4_kv_ring.hpp` | `STRATA_GEMMA4_KV_RING=1` | Exact 4-model geometries, `-37.5%` Compact Global `K=V` row (`[K_rot(128)\|V_unrot(384)\|V_rot(128)]`, `attn_k_norm` fold + 64-elem aligned `o_proj` permute), SWA-1024/512 ring, E4B/E2B Cross-Layer KV Sharing (`-42.86%` / `-57.14%`) |
| `engine/include/strata/kernels/gemma4_rdna3_head512_fa.hpp` & `engine/src/kernels/cuda/gemma4_rdna3_attn.cu` | `STRATA_GEMMA4_RDNA3_FA=1` | Dual-chunked QK+PV `head_dim=512` (`KC=64, TILE=32`, `+8` FP16 LDS padding, ≤16 KiB LDS/CTA → ≥4 blocks/CU), DPP `row_xmask` + `v_permlanex16_b32` (zero `ds_bpermute`), `attn_scale=1.0`, `final_logit_softcapping=30.0` |
| `engine/include/strata/kernels/gemma4_moe_rdna3.hpp` | `STRATA_GEMMA4_MOE_RDNA3=1`, `STRATA_GEMMA4_MOE_DUAL_STREAM=1`, `STRATA_GEMMA4_MOE_NT_MALL=1` | 26B-A4B Dual-Stream Dense FFN + Routed MoE overlap, GFX11 `slc=1, dlc=1` 64 MiB MALL bypass for MoE weights, Wave32 tail-free `n_ff_exp=704` (`VGPR<=64`) fused GeGLU, decode-only LRU 15.50 GiB budget |
| `engine/include/strata/kernels/gemma4_ple_mtp_rdna3.hpp` | `STRATA_GEMMA4_PLE_FUSE=1`, `STRATA_GEMMA4_MTP_OPT=1` | E4B/E2B single-launch PLE megakernel (saves 210/175 launches/tok, `>= Q5_K` floor), 4-layer G-MTP zero-KV contract + clustered vocab (42.7× MAC reduction) + adaptive draft length & short-output guard |
| `engine/third_party/strata-llama/tools/mtmd/models/gemma4uv.cpp` | (bugfix) | Forces `GGML_PREC_F32` on `patch_embeddings_0` matmul to prevent 12B Unified GPU F16 overflow / `<unused49>` NaN (`#24146`/`#24251`) |

## 3. Verified Rejected Dead Ends on RX 7800 XT (`gfx1101`)
- **`GGML_HIP_ROCWMMA_FATTN=ON`**: Up to `-41%` long-context prefill regression (`#24437`) and ~106K HIP Graph crash (`#24961`). Always build with `OFF`.
- **FP8 / `Q4_0` / `K8V4` KV on Gemma 4 Global Layers**: `gfx1101` has no native FP8 hardware; `Q4_0` KV causes severe Gemma 4 degradation (`KL = 1.088` on 26B-A4B) and breaks 640-row `K=V` sharing. Use **`f16`** (fastest when VRAM permits, +8.5% over `q8_0`) or **`q8_0`** (for 128K–256K).
- **Naive WMMA on `head_dim=512` / `TILE=64` / QK-only chunking**: All regress 17%–83% on RDNA3 due to VGPR/LDS pressure.
- **DRY repetition penalty (`dry_multiplier > 0`)**: Degrades Gemma 4 Japanese coherence — always keep `--dry-multiplier 0`.
- **Mixing `-DGGML_HIP=ON` and `-DGGML_VULKAN=ON`**: Breaks Gemma 4 MTP shared-KV scheduling (`#24492`).

## 4. Quick-Start Commands (Ubuntu 24.04.5 + ROCm 10.2.0)

```bash
# 1) Plan exact 0-SSD VRAM/RAM budget
python3 tools/strata_gemma4_profile.py --model 26b-a4b --quant q4 --ctx 131072 --kv q8_0 --compact-kv

# 2) Build llama.cpp for gfx1101 ROCm 10.2.0 & offline-tune hipBLASLt 1.5.0
./tools/BUILD-AND-TUNE-GEMMA4-ROCM102-LINUX.sh --mode all --llama-dir ../llama.cpp

# 3) Launch OpenAI-compatible server (Japanese chat optimal, strict 0-SSD)
./tools/SERVE-GEMMA4-RX7800XT-LINUX.sh --variant 26b-a4b --preset ja-chat \
  --model /path/to/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  --draft-model /path/to/mtp-gemma-4-26B-A4B-it-Q8_0.gguf --pin-zen5-cores

# 4) Run 4-gate verification (Throughput A/B, 4K KLD, <unused49> canary, JA quality)
./tools/BENCH-GEMMA4-RX7800XT-LINUX.sh --self-test
```
