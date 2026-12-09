# Strata `MIX1 v1` (`Qwen4-35B-A3B-mix-s.mix`) RX 7800 XT Optimization Log

Persistent local scratchpad for `strata-mix` (`engine/src/mix/mix_main.cpp` + `engine/src/kernels/cuda/mix_mad1_gfx1101.cu`). Read on demand only.

## Hardware & Fixed Target
- **GPU**: RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM)
- **OS**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`)
- **Models**:
  - `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` (12.437 GiB, 100% VRAM resident = 11.988 GiB, 1.50 s load)
  - `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-PLE-IQ4_NL.gguf` (10.73 GiB, host mmap, 0-SSD)
  - `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-MTP.strata` (358 MiB -> 386.3 MiB VRAM with BF16 trunk + 256 experts, 0.18 s load; total VRAM 13,228 MiB, 3,140 MiB free)
- **Build**: `build-linux-q4lite-hip/strata-mix` (links `libq4lite_gpu.a` + `libq4lite_core.a` read-only)
- **Hard Invariant**: `pswpin_delta == 0 && pswpout_delta == 0` (0-SSD PASS), exact output parity.

## Progress Timeline (`160 tok`, `linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`)
| Stage | Key Changes | Code (`160 tok`) | JA (`160 tok`) | Notes |
| --- | --- | --- | --- | --- |
| Baseline (`7362254f7`) | First E2E eager `strata-mix` + `fused_gdn.cu` `STRATA_GDN_QH` fix | `42.47 tok/s` (`23.55 ms`) | `42.10 tok/s` (`23.75 ms`) | 100% VRAM, 0-SSD PASS |
| Wave 1 (`43f8df4c5`) | `STRATA_Q4_SPEC_WAVE32=1` + fused BF16 HC (`down_inject`, `up_mix`) + 40L HIP Graph (`--graph 1`) | `50.40 tok/s` (`19.84 ms`, +18.7%) | `50.02 tok/s` (`19.99 ms`, +18.8%) | Bit-identical, 0-SSD PASS |
| Wave 2 (`cf89d56bc`) | Coalesced 20-lane `u5`/12-lane `u3` + `alignbit`, deferred Wave32 shuffles (`mix.mad1` + `lm_head` 548 GB/s!), full-rate `v_mad_u32_u24` + `v_sad_u8(..., -126)`, 8-row `N<=1024`, dual-stream `stream2` shared/MoE overlap, fused `moe_add_shared_hc_inject`, skip duplicate FWHT | `62.54 tok/s` (`15.99 ms`, +47.3%) | `63.09 tok/s` (`15.85 ms`, +49.9%) | Bit-identical, 0-SSD PASS |
| Wave 3 (MTP Speculative) | `verify_kernels.cu` `STRATA_GDN_QH` fix (4 sites), `T=1..4` weight-reusing batched kernels (0 VGPR spills), `MixMtpDrafter` (BF16 trunk + `q4lite::gpu::fwht128` + shared `i8 lm_head` + Refresh/Chain HIP Graph), `moe_down_combine` 8-row (`16 waves/SIMD`), 40L Verify+Accept+Commit single HIP Graph | **`101.10 tok/s`** (`--spec 2`, `9.89 ms/tok`, `2.50 tok/rnd`, `75.0%` acc, **2.38×**) | **`89.56 tok/s`** (`--spec 1`, `11.17 ms/tok`, `1.77 tok/rnd`, `76.7%` acc, **2.13×**) | **EXACT MATCH** vs `--spec 0`, 0-SSD PASS |
| Wave 4A+4B (`PLE-Q5_1` + MTP-1207 + Dedup MoE + Q4 Draft `lm_head` + `--spec auto`) | Official 1207 MTP (`33251c4b...`), high-quality `PLE-Q5_1` (`+0.03 ms/rnd` overhead vs `IQ4_NL`), opt-in `STRATA_MIX_DEDUP_MOE=1` (Wave32 `__ballot` + 128-bit `Mix1DedupGroup` + dedup `gate_up`/`down` + fused bit-exact combine), opt-in `STRATA_MTP_LMHEAD_Q4=1` (128B/wave `uint32` 2-group Q4 draft `lm_head`, 262 MiB VRAM, target verify stays full `i8`), `--spec auto` EMA controller | **`110.16 tok/s`** (`--spec 3`, `9.08 ms/tok`, `3.14 tok/rnd`, `71.2%` acc, **2.59×**; `--spec auto` `108.34`) | **`90.81 tok/s`** (`--spec 1`, MTP-OLD, `11.01 ms/tok`, **2.16×**; MTP-1207 `--spec 1` `82.99`, `--spec auto` `81.85`) | **EXACT MATCH** (`ΔKLD=0`), `13,500 MiB` VRAM (`2,868 MiB` free), 0-SSD PASS |
| Wave 4C+4D+4E + PR #24 FR-Spec 48K (`PLE-Q5_1` + MTP-1207) | Wave 4C `NUM_WAVES=4` for `T>=4, N>=2048` (`+2.31 tok/s`); Wave 4D zero-copy GDN verify (`-60` D2D memcpys/round); Wave 4E batched FP16 prefill (`--prefill-chunk 512`, `575.2 tok/s` @ 16K = **10.2×**, **32K Needle 3/3 PASS**, `97.86 tok/s` post-32K decode); PR #24 opt-in `STRATA_MTP_FRSPEC_48K=1` (49,152 IDs = **49.5 MiB < 64 MiB MALL**, 36K BPE + Kana-prioritized JA + CJK, `-212 MiB` VRAM vs full Q4) | **`116.45 tok/s`** (`--spec 3`, `8.59 ms/tok`, `3.08 tok/rnd`, `69.2%` acc, **2.74×**; `--spec auto` `112.80`) | **`83.67 tok/s`** (`--spec 1`, MTP-1207, `11.95 ms/tok`, `55.3%` acc; `--spec auto` `81.69`) | **EXACT MATCH** (`ΔKLD=0`), `13,280 MiB` VRAM (`3,088 MiB` free), **32K Needle 3/3 PASS**, 0-SSD PASS |
| Wave 5A — Native RDNA 3 WMMA Prefill + 96K Needle 3/3 + Live Power/Thermal Telemetry | Native `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32` (`64×64×32` tile) replacing rocBLAS non-WMMA fallback + hybrid WMMA (`cnt>=16`) / task-kernel (`cnt<16`) MoE prefill + dynamic `kv_reserve_mib` scaling for long-ctx elastic VRAM | 16K Prefill **`926.2 tok/s`** (**16.5×** vs 1-tok); 32K Prefill **`891.7 tok/s`** (**Needle 3/3**, `97.36 tok/s` decode); **96K Prefill `700.1 tok/s`** (**Needle 3/3**, `63.23 tok/s` decode, `84.2%` VRAM + `1.51 GiB` pinned RAM) | Live `rocm_power_thermal_cost.py`: Thermal **PASS** (`edge 57°C`, `junc 71°C`, `mem 60°C`, `9700X 50°C`) | `GPU 169 W` (`234 W` wall), **`7.25 JPY/h`**, **`17.30 JPY/1M tok`** (`0.4976 tok/J`), **0-SSD PASS** |
| Wave 5B+5C — PR #24 Auto-SAM + GPU `lm_head` LoRA + Single-Launch Fused MAD1-to-WMMA MoE Prefill (`BM=32`) + 4-Deep Software-Pipelined MAD1 Decode (`PLE-Q5_1` + MTP-1207) | Opt-in `STRATA_MTP_AUTOSAM=1` (`mix_auto_sam.hpp`, 2.8 MiB 2-way 3-gram ring + zero-head MTP KV graph); opt-in `--lora` / `STRATA_LM_HEAD_LORA_PATH` (`qwen4-35b-a3b-multilingual-fix.lhl`, `rank=37`, `17.67 MiB`, shared with FR-Spec 48K); single-launch `mix_mad1_moe_prefill_wmma_f32` (`BM=32, BN=64, BK=128`, on-the-fly MAD1 dequant to LDS) + `mix_bf16_gemm_small_n_f32` (kills `271 ms` rocBLAS `hc.inject`); 4-deep `load_raw_word` software pipelining in `mix_mad1_gemv_batch_kernel` + `dedup_chunk_body` + `dequant_mad1_run16_to_lds` | **`131.43 tok/s`** (`--spec 3`, `7.61 ms/tok`, `3.08 tok/rnd`, `69.2%` acc, **3.09×**; `--spec auto` **`126.15`**); 16K Prefill **`1,576.7 tok/s`** (`chunk=1024`, **+70.2%**); 32K Prefill **`1,305.9 tok/s`** (**Needle 3/3**, `105.81 tok/s` decode); 96K Prefill **`846.8 tok/s`** (**Needle 3/3**, `66.53 tok/s` decode) | **`94.33 tok/s`** (`--spec 1`, `10.60 ms/tok`, `55.3%` acc, **2.24×**); JA + GPU LoRA **`85.75 tok/s`** (`--spec 1`, clean JA prose) | **EXACT MATCH** (`ΔKLD=0` without LoRA & with Auto-SAM), Thermal **PASS (9/9)**, **0-SSD PASS**, CI **8/8 PASS**, PR #24 **READY (6/6)** |

## Confirmed Dead Ends in `strata-mix` (Do Not Retry)
- `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` for `T=2,3`: regressed Code `--spec 2` `96.47 -> 86.91 tok/s` (VGPR pressure dropped occupancy). Keep `CHUNK_ROWS=8`.
- `NUM_WAVES=4` for `K >= 1024` (1-tok): regressed `56.28 -> 55.17 tok/s`.
- `NUM_WAVES=16` for `K >= 2048` (1-tok): regressed `58.52 -> 57.86 tok/s`.

## Win11 Reference Target to Beat (`2026-12-07`, Strictly Separated from Ubuntu Profile)
> **OS Separation Note**: The numbers below are Windows 11 (`STRATA_HIP_SAFE_CAP_MIB=14848`, TheRock ROCm 10.2, `rx7800xt-opt` Wave 21–25 + PR #20, `--mtp mtp-rt-q4 --spec 3 --kv int8`) reference records to beat on Ubuntu 24.04.5 LTS `strata-mix` (`mix-s`). Never merge or cross-apply Win11 caps/flags to Ubuntu.

| Metric (Win11 `rx7800xt-opt`, `2026-12-07`) | Win11 Record (`rx7800xt-opt`) | `llama.cpp b12973` (Vulkan) | Delta |
| --- | --- | --- | --- |
| Decode 32K — `IQ3_XXS` (`STRATA_EXP_MODE_DEC=7`, no LoRA / GPU LoRA) | **`126.42` (ja) / `109.73` (ja + LoRA) / `161.03 tok/s` (code + LoRA)** | `36.26 / 40.85 tok/s` (MTP on) | `3.49x / 3.94x` |
| Decode 32K — `UD-IQ3_S` (Japanese / code) | **`118.00 / 143.47 tok/s`** (peak `121.50 / 144.99`) | `36.26 / 40.85 tok/s` (MTP on) | `3.25x / 3.51x` |
| Prefill 16K | **`3,989 tok/s`** (`--prefill 16384`: **`4,152 tok/s`**, peak `4,163`; `IQ3_XXS + LoRA`: `3,904 / 4,092`) | — | — |
| Prefill 96K (128K ctx) | **`3,732 tok/s`**, needle `3/3` (decode `111.35`) | does not fit | — |
| Prefill 192K (256K ctx) | **`3,271 tok/s`**, needle `3/3` (decode `96.39`) | does not fit | — |
| System RAM | **`~24 GB`** | `29.6–30.4 GB` | `-5 to -6 GB` |

### Gap to Beat on Ubuntu `strata-mix` (`mix-s`)
- **Code**: Current `101.10 tok/s` (`--spec 2`) → Target `> 161.03 tok/s` (`+59.3%` needed)
- **Japanese**: Current `89.56 tok/s` (`--spec 1`) → Target `> 126.42 tok/s` (`+41.2%` needed)
- **Wave 4 Next Targets**:
  1. Grouped/deduplicated MoE across verify tokens (`T=2..4`) so duplicate experts across tokens are loaded & decoded once.
  2. Acceptance-rate-adaptive `--spec K` controller (auto `K=1` on JA, `K=2..3` on Code).
  3. Batched prefill (`N=64..512`) + long-context 32K/96K/192K Needle 3/3 verification.

## `rocprofv3` Breakdown at Wave 1 (`19.84 ms/tok`, 84 steps)
1. `mix_mad1_gemv_v2_kernel<5, true, 8>` + `<5, true, 4>`: **`8.51 ms/tok` (47%)** — `838 MiB` at only `103 GB/s` (4.3x below roofline!). Root causes: divergent `load_4codes<5>`, 32-block under-occupancy for `N=512`, serial shared expert.
2. `moe_batched_gate_up` + `moe_batched_down_combine`: `2.73 ms/tok` (13.9%)
3. `mix_hc_down_inject` + `mix_hc_up_mix`: `2.11 ms/tok` (10.7%, down from `4.99 ms/tok`!)
4. `mix_i8_bf16g_gemv_kernel` (`lm_head`): `1.46 ms/tok` (`337 GB/s`)
5. `k_router` (`0.48 ms`), `attn_chunk` (`0.24 ms`), `gdn_step_norm` (`0.22 ms`), glue (`~1.0 ms`)

## Roadmap (User-Approved Order: 2 -> 1)
1. **Wave 2 (Single-Token Core Opt)**:
   - Coalesced 20-lane `uint32_t` + `__shfl` + `__builtin_amdgcn_alignbit` for `u5` (and 12-lane for `u3`) -> zero branch divergence, 100% coalesced cache-line loads.
   - `kChunkRows = 8` path for `N <= 1024` (64 blocks on `N=512` -> all 60 CUs saturated).
   - Dual-stream (`stream2`) overlap of `shared_expert` with `router + moe_topk` inside HIP Graph.
   - Fused `sh_gate + sh_up` launch.
   - Target: **60–70+ tok/s single-token**.
2. **Wave 3 (MTP Speculative Decoding `--spec 3`)**:
   - Load `Qwen4-35B-A3B-MTP.strata` (358 MiB) + add `T=4` batched `mix.mad1` verify kernel.
   - Target: **130–170+ tok/s** on RX 7800 XT!
