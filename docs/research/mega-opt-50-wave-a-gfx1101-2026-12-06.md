# 50-Agent Mega-Optimization Sprint — Wave A (#01–#10 / 50): RDNA3 `gfx1101` GPU Kernel Audit

- **Target Hardware**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 KiB LDS/CU, 128 KiB LDS/WGP, 1,536 VGPRs/SIMD32 in 24-VGPR granules, 64 MiB Infinity Cache) + Ryzen 7 9700X + 32 GB DDR5-5600 + Windows 11 WDDM.
- **Target Models**: Qwen4-27B (`N=5120`, 40 layers, `alesha-v3` looped L12..27) and Qwen4-35B-A3B (`N=2048, LR=256, HC=4, 256 experts, k=8+1, FF=512, vocab=248,320`).
- **Policy**: All new optimizations strictly default-OFF (opt-in env flags), `ΔKLD = 0` (or explicitly marked `<= 0.004`), `ink_*` untouched.

## High-Priority Bugs & Hard Launch Blockers Found

| # | File & Lines | Severity | Finding | Concrete Fix |
|---|---|---|---|---|
| #08 | `fused_gr.cu:575–661` | **CRITICAL OOB** | `gr_up75_kernel` assumes `LR=320` (tail chunks `32..39`), reading past `w_up` and `lo[k][256..319]` OOB when `LR=256` (Qwen4-35B-A3B). | Guard tail block with `if constexpr (LR == 320)` + allow opt-in `STRATA_GR_UP75=1` on HIP (`lines 1560–1566`). |
| #09 | `moe_fused_iq.cu:3474, 3786–3831, 3927` | **HIGH (Wrong Kernel)** | `STRATA_PF_MOE_FUSED_DEQUANT=1` alone rejects `Q4_K`/`Q5_K`/`Q2_0` at `gu_covered()` (`line 3474`), and skipping `h11p` falls through to `T_IQ4_NL` (`line 3927`) on `Q4_K`/`IQ4_XS` bytes. | Wire `fused_dequant_wanted()` into `gu_covered()` and abort instead of silent `IQ4_NL` fallthrough. |
| #05 | `gdn_chunk.cu:80–83, 570–572` | **HARD BLOCKER** | `gdn_chunk_kkt_kernel` allocates `SP = S + 1 = 129` -> **66,048 B (64.5 KiB)** LDS, exceeding RDNA3's 64 KiB ceiling by 512 B. | Drop `kKktSp = 128` (**65,536 B exact**) with `float4` XOR swizzle `j4 ^ (row & 7)` (0 bank conflicts). |
| #06 | `rdna_gr.cu:531–549` & `rdna3_wddm_guard.hpp:42` | **DEAD PATH (WDDM)** | `STRATA_GR_FUSED=1` unconditionally disabled on Windows WDDM and non-unioned LDS (27,080 B) caps to 2 CTAs/CU (`112 < 168`). | Union `down` + `up` LDS (**15,304 B** -> 4 CTAs/CU) + persistent grid-stride loop over `plan.safe_blocks`. |

## Top Exact `gfx1101` Throughput & Occupancy Wins (#01–#10)

1. **`#01` `qsa_decode_attn.cu`**:
   - Collapse `a[HPT][32]` (96 VGPRs) -> 5-level bit-reversed stack `stk[HPT][5]` (15 VGPRs, **-81 VGPRs**) + preload 4 `k_scale`s (`lines 225–246`, `STRATA_ATTN_LC_LOWREG=1`).
   - Bypass 12 KiB `sq[G][HD]` via wave-uniform SMEM `float4` loads (`lines 180, 197–201`, `STRATA_ATTN_LC_NO_SQ=1`).
   - Template `attn_chunk_rows_kernel<KV_MODE, LANE_CELL>` (`lines 359–370, 1247–1271`) to stop `n_q` serial launches on `gfx1101`.
   - Split `attn_merge_v2_kernel` across 2–4 blocks (`dim3(n_head*S, n_q)`, `lines 838–866`) to saturate 60 CUs at `n_q=1` (currently 24 blocks).
   - Lift `#if !defined(__HIPCC__)` around `STRATA_ATTN_V3` (`lines 372–490`) + Wave32 DPP `warp_sum`/`warp_max` (`lines 31–40`).
2. **`#02` `qsa_prompt_attn.cu` & `qsa_select.cu`**:
   - Alias `S.p` onto `S.part[0]` + `S.qmax` onto `S.valid` (`lines 1924–1936`): **17,984 B -> 16,384 B exact** (+33% LDS occupancy, 4 blocks/CU).
   - Half-wave K load + `__shfl_xor(..., 16)` (`lines 2041–2106`): cuts global K loads 2× and saves 17 VGPRs.
   - Configurable `STRATA_SCORES_THREAD_MIN_BLOCKS` (currently hardcoded `>= 16385` at `line 2239`), 2-block/CU VGPR-trimmed `block_scores_thread_occ2_kernel`, coalesced warp-blocked `block_topk_reg_kernel` (`lines 759–763`), and HIP enablement for one-read `block_topk_sample_kernel` (`lines 2800–3014`).
3. **`#03` `hip_unsloth_wmma.cu`**:
   - `hip_wmma_gemm_128x128_bk64` (`lines 188–314`): `LDK = BK + 8` (36 KB -> 1 WG/CU) -> XOR-swizzled `LDK = 64` (**32 KB exact -> 2 WG/CU**) + stream `a` over `b0, b1` (-24 VGPRs) + `__launch_bounds__(256, 2)`.
   - Drop dummy `s_grid[1]` in `hip_wmma_dequant_prefill_kernel` (`line 611`) to hit 16 KB (4 WG/CU) + stage `dequant32_to_f16` via 4× `ds_write_b128`.
4. **`#04` `hip_unsloth_dp4a.cu` & `hip_unsloth_dp4a.hpp`**:
   - Extend `hip_ld_b2` (`hip_unsloth_dp4a.hpp:115–125`) to `gfx11*` (currently splits 32-bit loads into 2× `global_load_u16` on `gfx1101`, doubling VMEM load instructions for Q6_K/Q8_0/IQ3_XXS).
   - Replace 50% redundant `v_dot4_i32_iu8` `min`-term dots in Q4_K/Q5_K (`lines 89–93, 141–145`) with `0.25f * __high2float(bi->ds) * r.m[i]`.
   - Remove no-op `STRATA_DP4A_LDS_PAD` (`lines 403, 701–723`, `res` has 0 bank conflicts), add register-only DPP `hip_wsum8` (`line 586`), and pack 4× `int8` via DPP into `uint32_t` stores in fused SwiGLU+Q8_1 epilogue (`lines 493–504`).
5. **`#05` `native_gdn.cu` & `gdn_chunk.cu`**:
   - Remap `native_gdn.cu` (`lines 55–140`) so `lane` owns contiguous `col` (eliminates 24 KiB cross-lane stride / 32× cache-line amplification) + optional BF16 state (36-layer state **108 MiB -> 54 MiB**, fitting entirely inside RX 7800 XT's 64 MiB Infinity Cache).
   - 1-barrier Wave32 `__shfl_up` `gdn_chunk_cumsum_kernel` (`lines 51–66`, down from 13 barriers).
6. **`#06` `megakernel_gdn.cu` & `rdna_gr.cu`**:
   - Fix `wave0()` 32× L2/PCIe atomic amplification (`megakernel_gdn.cu:357, 366–387`) -> `threadIdx.x == 0`, skip `items_done` when `n == 0`, remove double agent fences (`line 380`), add progressive `s_sleep(1 -> 4 -> 15)` backoff.
   - Fuse HC residual `R += gw * bo` into Phase 4 epilogue (`megakernel_gdn.cu:162–169`) and register-tile `inject_slice` (`rdna_gr.cu:211–241`, 4× fewer `R`/`bo_prev`/`w_norm` loads).
7. **`#07` `rdna_mmvq.cu` & `native_mmvq.cu`**:
   - Extend `load_int_b2` (`native_mmvq.cu:374`) to `gfx11*`; wire `STRATA_Q8_WAVE` Wave32 Q8_0 fast path for `ncols=1..7` (`native_mmvq.cu:3704`).
   - 3-op `v_perm_b32` `iq4_lut4` (`rdna_mmvq.cu:133`), 3-op `neg_by_signbits4` (`line 141`), `ld128u` + `permlanex16` in Q8_0 WMMA (`lines 314–323`), and relax `native_mmvq_multi_kernel` `__launch_bounds__` at `NCOLS=5..8` (`native_mmvq.cu:1261`) to avoid forced VGPR spills.
8. **`#08` `native_bf16.cu` & `fused_gr.cu`**:
   - Add `STRATA_MMVF_WAVE=1` Wave32-per-row 128-bit `uint4` nontemporal BF16 GEMV (`native_bf16.cu`, zero LDS/barriers for `N=2048`) + DPP `mmvf_warp_sum` (`lines 42–47`).
   - Add `__builtin_nontemporal_load` `ldg_v4` (`fused_gr.cu:143, 757–765`) and `float4` `xn` scaling (`lines 196, 335`).
9. **`#09` `moe_fused_iq.cu` & `native_moe.cu`**:
   - Add `float4` `combine_ku_vec4_hip<ZADD, GATED, SKIP_ZERO>` for Qwen4-35B-A3B's `+1` gated shared expert (`native_moe.cu:271–299`), add `SKIP_ZERO` + wave32 `hit_mask` reduction to `combine_k10_vec4_hits` (`lines 144–174`), and add `TP=64` specialization for `native_h11p_kernel` when `avg < 64` (`moe_fused_iq.cu:2284`).
10. **`#10` `vhead_bitplane.cu` & `sampler.cu`**:
    - Port `vhead_stage1_tc_kernel` to `STRATA_VHEAD_HIP_DP4A` (`lines 67–71, 449–463, 648–662`) + 60-CTA Stage-2 grid (`line 792`).
    - Replace 1-CU `sampler_greedy_kernel` on HIP (`sampler.cu:120–187`) with 60-CTA `float4` split-argmax (~60–100 µs -> ~5–8 µs/token).
    - Exact `min_p` early-exit in `sampler_split_part_kernel` (`lines 749–767`), eliminate 31.2 KB wasted LDS copy in `sampler_split_merge_kernel` (`lines 780–797`), fix 61-block tail on 60 CUs (`lines 640–644`), and allow pre-warmed `split_scratch` inside HIP Graph capture (`lines 1188, 1299`).
