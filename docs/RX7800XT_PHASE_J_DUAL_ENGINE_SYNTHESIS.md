# RX 7800 XT (gfx1101) Phase J: Dual-Engine Zero-KLD Breakthroughs & Wave K Roadmap

Target hardware: **AMD Radeon RX 7800 XT 16 GB (`gfx1101`, 60 CUs, 4 MiB L2, 64 MiB MALL, Safe HIP Cap `14,848 MiB`) + AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 32 GB DDR5-5600 RAM** on **Windows 11 + ROCm 10.2**.
Target model: **Qwen4-35B-A3B** across both **GGUF (`strata.exe`)** and **`.strata` (`strata-q4-lite.exe`)** equally.

## 1. Hard Invariants Preserved (All New Switches Opt-In Default OFF, `ΔKLD = 0.0`)

- `GPU_MAX_HW_QUEUES` strictly UNSET; `STRATA_HIP_GRAPH=0`; `STRATA_HIP_SAFE_CAP_MIB=14848`
- `STRATA_PREFILL_CPU_SHARE=0` (Win11 ROCm 10.2 `HIP 719` guard, `Strata#8387`)
- `STRATA_WDDM_MARGIN_MIB=1024` (Win11 WDDM Shrink↔Grow sawtooth guard, `PolyStrata#509`)
- Strict 0-SSD (VRAM `14,848 MiB` + `32 GB` RAM only); IQ2 forbidden; `ink_*` untouched

## 2. Implemented in Wave I + Wave J

### A. ROCm 10.2 Clang WGP LDS-Wait Safety (Both Engines / Prefill)
- **`engine/src/prefill/wmma_gemm.cu`** (18 sites across 7 multi-wave WMMA kernels) and **`engine/src/kernels/cuda/qsa_prompt_attn.cu`** (3 sites in `prompt_attn_wmma_body`) plus **`engine/include/strata/kernels/rdna3_bf16_wmma_fa.hpp`**:
  Replaced bare `__syncthreads()` with WGP-safe `hip_lds_barrier()` (`__builtin_amdgcn_fence(RELEASE)` + `lgkmcnt(0)` / `s_wait_dscnt 0x0` + `s_barrier` + `fence(ACQUIRE)`), eliminating ROCm 10.2 clang LDS wait-drop non-determinism on `gfx1101`.

### B. `.strata` (`strata-q4-lite.exe`) Latent Bugfix, Eager Verify Fusion & Serve KV Reuse
- **Latent `ple_collected` Bugfix (`engine/src/q4lite/q4_engine.cu`)**:
  Guarded `if (!ple_collected)` in eager `run_layer()` so `STRATA_DECODE_MEGA_FUSE=1` + `STRATA_HIP_GRAPH=0` never reads stale `I.ple_emb` (`ΔKLD > 0`) on PLE models.
- **Opt-In Eager Verify Optimization (`STRATA_Q4_EAGER_VERIFY_OPT=1`, default OFF, `ΔKLD = 0`)**:
  - `q4_engine.cu` (`forward_spec`, `spec_commit`) + `q4_mixers.hpp` + `q4_mixers_fn.cu` (`rollback_async`, `gdn`):
    - Enables `I.win_mode` & `g_win_gemv` during eager `forward_spec()` (`N = 2..16`), unlocking fused `hc_read_fused`, `router_fused`, `gemv_f32_pair`, and `gemv_s8_split` — saving up to **514 kernel launches per verify window** at `N = 5..8`.
    - Stream-ordered `rollback_async(..., I.s)` eliminates **2× `cudaDeviceSynchronize()`** host stalls per verify round.
- **Port `Niko1221/Strata#8500` (`engine/src/q4lite/q4_serve.hpp`, `q4_serve_batch.hpp`)**:
  `STOP` inside an MTP verify window finishes after emitting already-committed tokens, keeping the KV prefix cache reusable across turns (`20/20` vs `4/20` on RDNA3 HIP).
- **Wave I `.strata` Kernels**:
  - `q4_elastic.{hpp,cu}`: `STRATA_HIP_SAFE_CAP_MIB=14848` cap + SmallTide 48-slot Inline GPU Rescue Ring (`STRATA_Q4_RESCUE_RING=1`, 0-SSD).
  - `q4_gemv.cu`: `#8376` HIP `NT=2..4` `k_s8_nt`.
  - `q4_moe_i8_direct.inc`: `#8376` zero-spill `k_i8_dir` + 2D L2 swizzle.
  - `q4_spec.{hpp,cu}`, `q4_engine.{hpp,cu}`, `q4_mtp.cu`: SmallTide Wave32 GPU `logits_filter_rows` (`STRATA_Q4_LOGITS_FILTER_GPU=1`, `8 MiB → 16.5 KiB` pinned D2H).

### C. GGUF (`strata.exe`) 30-Layer GDN & QSA RDNA3 `gfx1101` Zero-KLD Wins
- **`engine/src/kernels/cuda/fused_gdn.cu`**:
  - Vectorized `float4` weight load in `gdn_conv_l2_kernel` (bit-exact).
  - Opt-in `STRATA_GDN_AB_SMALLBLK=1`: 1 Wave32/block (`64` blocks for Qwen4 `hv = 32`), saturating all **60 CUs** instead of 8 blocks (86.7% CU idle).
- **`engine/src/kernels/cuda/verify_kernels.cu`**:
  - Opt-in `STRATA_GDN_VERIFY_RDNA3=1`: `gdn_out_norm_128_kernel` (`128` threads = 4 Wave32s instead of 512 threads), eliminating **75% idle waves** with bit-exact `__fmaf_rn` / `__fadd_rn` reduction.
- **`engine/src/prefill/kernels.cu`**:
  - `gdn_out_norm_loop_kernel`: hoists loop-invariant `gamma[col]` and double-buffers `wsum[2][4]` (`2 → 1` `__syncthreads()` per row, 100% bit-exact).
- **`engine/src/kernels/cuda/qsa_pattn.cu`**:
  - Ported `#8397` `G=8` butterfly + HIP Wave32 (`STRATA_PATTN_SM60=1`, `+15–17%` prefill).
- **`engine/src/kernels/cpu/pool.cpp`**:
  - Opt-in `STRATA_ZEN5_PHYS_CAP=1` (`<= 8` physical Zen 5 cores on Ryzen 7 9700X).

## 3. Wave K Queue (Overnight Upstream PRs & Audited Kernels Ready to Port)

1. **Tier 1 RDNA3 Win11 HIP Trio (`Niko1221/Strata`)**:
   - `#8430`: `dequant_bf16.cu` `dequant_wide` on HIP + vectorized `Q8_0→FP16` (`-65 ms` @ 33K prefill, lossless)
   - `#8432`: `native_mmvq.{hpp,cu}` `STRATA_Q8_INPLACE=1` on HIP (`+0 MiB`) + bitwise-exact RDNA3 Wave32 `native_mmvq_triple` / `pair_diff` (`+2.7 tok/s` T=1 on `gfx1100`)
   - `#8433`: Direct-to-WMMA `Q8_0` packed prefill GEMM (`+400.8 tok/s` / `-254 ms` @ 33K prefill)
2. **Tier 1 Win11 VRAM / HIP Safety**:
   - `#8435`: Elastic `--kv-grow` prompt-loan boundary (`-886..-1,367 MiB` peak VRAM, eliminates WDDM paging stalls)
   - `#8471`: Win11 HIP `STRATA_PF_STREAM_PAD=1` (`~30%` faster prefill with `--mtp`)
3. **Tier 2 Dual-Engine Qwen4 / MTP / DFlash2 / Zen 5**:
   - `#8376` `q4_mtp.cu` (row-wise INT8 MTP + fused `k_gemv_i8_swiglu_w4` + GPU `Q4_0` 64K draft head: `-42%` MTP latency, `-84 MiB` VRAM)
   - `#8416` (`c17b420a8`): 6-file DFlash2 Qwen4 16H/2KV geometry port + `#8480` (`--prefill-head-alias` with DFlash2, `+21.7%` resident slots)
   - `#8282` (sparse `--draft-vocab` + 16 GB `--mtp-vocab` file-form fix) & `#8284` (native BF16 router & GDN `a/b`, `-47.7 MiB` VRAM, `+1.39%` decode, `ΔKLD = 0`)
   - `#8428` (Zen 5 AVX-512 VNNI bit-exact `IQ3_S`/`IQ3_XXS` validated on Ryzen 7 9700X Win11 MSVC 19.44) & `#8505` (preserve `ignore_merges` in Qwen4 pack tokenizers)
   - `PolyStrata` `a5063ce` (8-head register QSA prefill + 9-shuffle transposed warp reduction) & `nicejunjie/Strata-rdna3` `78abe49` (`rdna_gr` `lds_barrier()` + `readfirstlane`)
   - Remaining 30-layer GDN RDNA3 kernels (`D1` 60-CU split `gdn_step_norm`, `P1` 3× less global traffic `gdn_conv_l2_reg16`, `P2` zero-LDS DPP `gdn_rec_quad*`, `P4` 2× occupancy `gdn_chunk.cu`)
