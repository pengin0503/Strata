# Strata `MIX1 v1` (`Qwen4-35B-A3B-mix-s.mix`) RX 7800 XT Optimization Log

Persistent local scratchpad for `strata-mix` (`engine/src/mix/mix_main.cpp` + `engine/src/kernels/cuda/mix_mad1_gfx1101.cu`). Read on demand only.

## Hardware & Fixed Target
- **GPU**: RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM)
- **OS**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`)
- **Models**:
  - `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` (12.437 GiB, 100% VRAM resident = 11.988 GiB, 1.50 s load, 3,574 MiB free)
  - `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-PLE-IQ4_NL.gguf` (10.73 GiB)
  - MTP (Stage 2): `/mnt/k-drive/Models/Qwen4-35B-A3B-Balanced/Qwen4-35B-A3B-MTP.strata` (358 MiB)
- **Build**: `build-linux-q4lite-hip/strata-mix` (links `libq4lite_gpu.a` + `libq4lite_core.a` read-only)
- **Hard Invariant**: `pswpin_delta == 0 && pswpout_delta == 0` (0-SSD PASS), exact output parity.

## Progress Timeline (Single-Token, No MTP)
| Stage | Key Changes | Code (`160 tok`) | JA (`160 tok`) | Notes |
| --- | --- | --- | --- | --- |
| Baseline (`7362254f7`) | First E2E eager `strata-mix` + `fused_gdn.cu` `STRATA_GDN_QH` fix | `42.47 tok/s` (`23.55 ms`) | `42.10 tok/s` (`23.75 ms`) | 100% VRAM, 0-SSD PASS |
| Wave 1 (`43f8df4c5`) | `STRATA_Q4_SPEC_WAVE32=1` + fused BF16 HC (`down_inject`, `up_mix`) + 40L HIP Graph (`--graph 1`) | `50.40 tok/s` (`19.84 ms`, +18.7%) | `50.02 tok/s` (`19.99 ms`, +18.8%) | Bit-identical, 0-SSD PASS |
| Wave 2 (RDNA 3 microarch) | Coalesced 20-lane `u5`/12-lane `u3` + `alignbit`, deferred Wave32 shuffles (`mix.mad1` + `lm_head` 548 GB/s!), full-rate `v_mad_u32_u24` + `v_sad_u8(..., -126)`, 8-row `N<=1024`, dual-stream `stream2` shared/MoE overlap, fused `moe_add_shared_hc_inject`, skip duplicate FWHT | **`62.54 tok/s`** (`15.99 ms`, **+47.3%**) | **`63.09 tok/s`** (`15.85 ms`, **+49.9%**) | Bit-identical, 0-SSD PASS |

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
