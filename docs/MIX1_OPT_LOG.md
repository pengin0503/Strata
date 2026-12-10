# Strata `MIX1 v1` (`Qwen4-35B-A3B-mix-s.mix`) RX 7800 XT Optimization Log

> On-demand external context for `strata-mix` (`engine/src/mix/mix_main.cpp` + `engine/src/kernels/cuda/mix_mad1_gfx1101.cu`).
> **Maintenance Rule**: Always **overwrite** Sections 1–4 with the latest verified state; **append** compact 1-line summaries to Section 5 and dead ends to Section 6. Keep total size <= 15 KB.

---

## 1. Latest Verified State (Always Overwrite — Updated `2026-12-10`, Wave 9C + 192K Needle 3/3 + M9 GGUF LoRA)

### Hardware, OS & Locked Model Stack
- **GPU / CPU / RAM**: AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 16 GB VRAM) + Ryzen 7 9700X + 32 GB DDR5-5600
- **Active OS Profile**: Ubuntu 24.04.5 LTS + apt ROCm 10.2 (`linux-display`, `STRATA_HIP_SAFE_CAP_MIB=15360`). Strictly separated from Win11 WDDM (`14848`).
- **Locked Model Stack (User-Approved)**:
  - Model: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix` (`12.437 GiB`, 40L, 10,240 experts; 100% VRAM up to 32K, elastic pinned-RAM at 96K/192K)
  - PLE: `/home/pengin0503/models/Qwen4-35B-A3B-PR20/PLE-Q5_1/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf` (`15 GiB`, `Q5_1`, mmap 0-SSD)
  - MTP: `/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata` (official 1207 weights, `358 MiB`, SHA-256 `33251c4b...`, `436.2 MiB` VRAM with FR-Spec 48K)
  - Primary JA LoRA (M9 PASS): `/home/pengin0503/models/qwen4-mix-s/lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf` (22L dense+MoE r2 + `lm_head` r5, `114.56 MiB` FP16 VRAM, replaces `LPFchan`)
- **Post-Init VRAM (4K ctx, `--spec 3`)**: `13,280–13,300 MiB` used / **`3,068–3,088 MiB` free** (`0-SSD PASS`).
- **Hard Invariants**: `pswpin_delta == 0 && pswpout_delta == 0` (`0-SSD PASS`), `STRATA_DRIVE_TEMP` UNSET, `STRATA_HC_Q8=0`, `STRATA_KV_FP8=0`. Combined quality budget: user `< 0.01`, repo gate `<= 0.006` (current combined **`ΔKLD = 0.000`**).

### Current Best vs. Win11 Reference Targets (`2026-12-07`, Strictly OS-Separated)
| Workload | Ubuntu `strata-mix` (`mix-s`, Latest) | Win11 `q4lite` Reference (`IQ3_XXS` / `UD-IQ3_S`) | Gap to Beat | Quality / 0-SSD |
| --- | ---: | ---: | ---: | :---: |
| **Code Decode (`160 tok`)** | **`145.97 tok/s`** (`--spec 3`, `default` 48K, `6.85 ms/tok`) / **`139.29`** (`+GGUF LoRA`) | `161.03 tok/s` (`IQ3_XXS+LoRA`) / `143.47` (`UD-IQ3_S`) | **`BEATS UD-IQ3_S (+1.7%)`** / `+10.3%` vs `IQ3_XXS` | `ΔKLD=0.000`, `0-SSD PASS` |
| **JA Decode (`160 tok`)** | **`103.67 tok/s`** (`--spec 1`, `48k-ja`) / **`103.47`** (`+GGUF LoRA`, `accept 65.6%`) | `126.42 tok/s` (no LoRA) / `109.73` (`+LoRA`) | `+21.9%` / `+6.1%` (`+LoRA`) | **`>= 100 tok/s` GATE PASS**, `0-SSD PASS` |
| **16K Prefill** | **`2,419.3 tok/s`** (`2,416.7` avg, `chunk=2048`, `--kv int8`, `6.77 s`) | `4,152 tok/s` (`UD-IQ3_S`) / `3,904` (`IQ3_XXS+LoRA`) | `1.72×` | `ΔKLD=0.00471 <= 0.005`, `0-SSD PASS` |
| **32K Prefill + Needle** | **`1,707.8 tok/s`** (`19.2 s`), decode **`115.66`** | — | — | **Needle 3/3 PASS**, `0-SSD PASS` |
| **96K Prefill (`--kv int8`)** | **`1,559.3 tok/s`** (`61.6 s`, `chunk=1024`, `100%` VRAM) | `3,732 tok/s`, decode `111.35` | `2.39×` | `mean ΔKLD=0.0027`, `0-SSD PASS` |
| **192K Prefill + Needle (`k8v4`)** | **`1,196.3 tok/s`** (`164.3 s`, `chunk=256`, `100%` VRAM), 1-tok dec **`57.63`** | `3,271 tok/s`, decode `96.39` | `2.73×` / `1.67×` | **Needle 3/3 PASS**, **`2.57×`** vs `fp16`, `0-SSD PASS` |

---

## 2. Latest Best Repro Commands & Flags

```bash
MIX=/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-mix-s.mix
PLE=/home/pengin0503/models/Qwen4-35B-A3B-PR20/PLE-Q5_1/UD-Q5_K_M/Qwen4-35B-A3B-UD-Q5_K_M-00002-of-00002.gguf
MTP=/home/pengin0503/models/qwen4-mix-s/Qwen4-35B-A3B-MTP-ptq-e45bb9529f2e.strata
LORA=/home/pengin0503/models/qwen4-mix-s/lora/Qwen4-35B-A3B-Uncensored-Heretic-v2-Japanese-Fix-LoRA.gguf
ENV="STRATA_HIP_SAFE_CAP_MIB=15360 STRATA_Q4_SPEC_WAVE32=1 STRATA_HC_Q8=0 STRATA_KV_FP8=0 STRATA_GDN_CHUNK=2 STRATA_MIX_DEDUP_MOE=1 STRATA_MIX_FUSE_DENSE_PROJ=1 STRATA_MIX_DPP_REDUCE=1 STRATA_MIX_MOE_DOWN_W2=1 STRATA_MIX_MICRO_FUSE=1 STRATA_MTP_FRSPEC_48K=1 STRATA_GDN_STATE_VEC2=1 STRATA_QSA_DECODE_PERMLANE=1 STRATA_Q4_ROUTER_N=1"
PF_ENV="$ENV STRATA_MIX_PF_FUSE=1 STRATA_MIX_PF_WMMA_V2=1 STRATA_MIX_PF_WMMA_ROUTER=1 STRATA_QSA_PREFILL_FUSE_GFX11=1 STRATA_QSA_PATTN_W32=1 STRATA_QSA_ROWS=1 STRATA_GDN_FUSE_GFX11=1 STRATA_GDN_CHUNKED=1 STRATA_PA_FAST=1"

# Code Decode Best (145.97 tok/s, Exact Match, beats Win11 UD-IQ3_S 143.47):
env $ENV ./build-linux-q4lite-hip/strata-mix --mix "$MIX" --ple "$PLE" --mtp "$MTP" --spec 3 --ids "248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,248046,198,248045,74455,198,248068,248069" --max-tokens 160 --max-ctx 4096 --graph 1

# JA Decode Best (103.67 tok/s no LoRA; 103.47 tok/s with --lora "$LORA" OS-Software Heretic-v2):
env $ENV STRATA_MTP_FRSPEC_PROFILE=48k-ja ./build-linux-q4lite-hip/strata-mix --mix "$MIX" --ple "$PLE" --mtp "$MTP" --lora "$LORA" --spec 1 --ids "248045,846,198,95779,113652,247443,174635,15303,195946,28452,23,15,15,96356,98020,15685,247206,172808,1710,248046,198,248045,74455,198,248068,248069" --max-tokens 160 --max-ctx 4096 --graph 1

# 16K Prefill Best (2,419.3 tok/s peak / 2,416.7 avg, ΔKLD=0.00471 <= 0.005):
env $PF_ENV ./build-linux-q4lite-hip/strata-mix --mix "$MIX" --ple "$PLE" --ids "248045,846,198,7734,264,12654,709,310,10562,1330,10300,10278,11140,13,248046,198,248045,74455,198,248068,248069" --prefill-len 16384 --prefill-chunk 2048 --kv int8 --max-tokens 16 --max-ctx 16640

# 192K Long-Ctx + Needle 3/3 Best (1,196.3 tok/s, 100% experts in VRAM, 0 GTT / 0-SSD):
env $PF_ENV ./build-linux-q4lite-hip/strata-mix --mix "$MIX" --ple "$PLE" --ids-file /tmp/needle_192k.ids --prefill-chunk 256 --kv k8v4 --max-tokens 96 --max-ctx 196864 --graph 1
```

---

## 3. Current `rocprofv3` M13 Bottleneck Breakdown (2026-12-10, Post-Wave 8B / Pre-Wave 9B)

- **Decode (`Code 160 tok --spec 3 --graph 1`, 55 rounds)**:
  1. `mix_mad1_gemv_multi_batch` + `mix_mad1_gemv_batch` (Dense 5-bit): **`247.4 ms`** (`~4.50 ms/rnd`)
  2. `moe_dedup_gate_up` (`147.6 ms`) + `moe_dedup_down` (`100.3 ms`): **`247.9 ms`** (`~4.51 ms/rnd`)
  3. `mix_hc_up_mix` (`74.9 ms`) + `mix_hc_down_inject` (`51.3 ms`) + `mix_bf16_gemv` (`87.5 ms`) + `mix_i8_bf16g_gemv` (`59.5 ms`): **`273.2 ms`** → upgraded to RDNA 3 DPP in **Wave 8C** (`+1.2 tok/s` Code, `+0.9 tok/s` JA)
  4. `k_router` (`37.8 ms` decode)
- **16K Prefill (`chunk=2048 --kv int8`, `8,915 ms` GPU kernel / `9,192 ms` wall = `97.0%` GPU busy, `hipStreamSynchronize` only `72.4 ms` = `0.8%`)**:
  1. `mix_f16_wmma_gemm_128x128_kernel` (Dense WMMA): **`1,966.8 ms` (`22.1%`)** → pipelined in **Wave 9B**
  2. `attn_chunk_kernel` + `attn_merge` + `block_scores` (10L QSA attention): **`2,207.7 ms` (`24.8%`)**
  3. `mix_mad1_moe_prefill_wmma_kernel` (MoE WMMA): **`1,707.9 ms` (`19.2%`)** → `BM=64` in **Wave 9B**
  4. `k_router` (`441.1 ms`, `5.0%`), `mix_f32_to_f16` (`378.0 ms`, `4.2%`), `conv_l2` (`374.4 ms`, `4.2%`), `hc_*` (`454.7 ms`, `5.1%`), `mix_scatter_add_weighted` (`213.4 ms`, `2.4%`)

---

## 4. Blueprint PR #24 Optimization Adopt / Reject Audit (`gfx1101`)
> Note: GitHub PR #24 (`docs/reorganize-rx7800xt-blueprint`) is the Blueprint & optimization tracking PR. Items below are evaluated on real RX 7800 XT hardware (`STRATA_HIP_SAFE_CAP_MIB=15360`).

| Blueprint PR #24 Item | Verdict | Measured `gfx1101` Impact | `ΔKLD` | Notes |
| --- | :---: | --- | :---: | --- |
| **Native KFD 40L HIP Graph (`--graph 1`)** | **ADOPT** | `+18.7%` (1-tok), core enabler for `132.72 tok/s` | `0.000` | Eliminates ~700 launches/round |
| **RDNA 3 `v_mad_u32_u24` + `v_sad_u8` + Coalesced `u5/u3` + Deferred Shuffle** | **ADOPT** | `+24.1%` 1-tok (`lm_head` 548 GB/s) | `0.000` | Zero spills |
| **4-Deep Software Pipelining (`load_raw_word` + `unpack_4codes`)** | **ADOPT** | **`+12.9%` Decode** (`116.5 → 131.4 tok/s`) | `0.000` | Dense 5-bit 1.61× faster |
| **Deduplicated Batched MoE (`STRATA_MIX_DEDUP_MOE=1`)** | **ADOPT (opt-in)** | `+8.9%` Decode | `0.000` | Bit-exact combine + HC inject |
| **`NUM_WAVES=4` (`T>=4, N>=2048`) + Zero-Copy GDN Verify** | **ADOPT** | `+2.95 tok/s` (`-60` D2D copies/rnd) | `0.000` | Even 5 WG/CU packing |
| **HC Tail-Effect Fix (`260`-block `hc_down` + 4-col `hc_up`)** | **ADOPT** | `+1.29 tok/s` (`131.4 → 132.7 tok/s`) | `0.000` | Kills 65-block / 60-CU tail |
| **MTP-1207 (`e45bb952`) + FR-Spec 48K MALL (`STRATA_MTP_FRSPEC_48K=1`)** | **ADOPT (opt-in)** | `49.5 MiB < 64 MiB MALL` (`-212 MiB` VRAM), `+2.5 tok/s` | `0.000` | Draft-only; target stays `i8` |
| **Fused Dense Projections (`STRATA_MIX_FUSE_DENSE_PROJ=1`)** | **ADOPT (opt-in)** | Code `+2.3%` (`133.1 → 136.15`), JA `+1.3%` (`94.6 → 95.88`) | `0.000` | `-90` launches/rnd (`qkv+z`, `q+k+v`, `sh_g+u`) |
| **Native RDNA 3 WMMA FP16 (`128×128` Dense + Fused `BM=32` MoE `191`-VGPR)** | **ADOPT** | **16K `575 → 1,788.6 tok/s` (+211%), 32K `1,707.8` (3/3)** | `0.000` | Bypasses rocBLAS non-WMMA |
| **Dynamic Long-Ctx `kv_res_mib` (`20 MiB/1K`)** | **ADOPT** | **96K Prefill `+29.5%`, Decode `+40.5%`** | `0.000` | `95.9%` VRAM @ 96K; 192K 3/3 PASS |
| **GPU `lm_head` LoRA (`--lora *.lhl`)** | **OPT-IN** | `17.67 MiB` VRAM, JA `85.75 tok/s` | Adapter | Clean JA prose |
| **Auto-SAM (`STRATA_MTP_AUTOSAM=1`)** | **OPT-IN (repetitive)** | `2.8 MiB` RAM; short Code `-8.2%` @ `min_match=3` | `0.000` | Use `min_match>=4` on JSON/copy-edit |
| **CurveK `K=4` (`--spec 4`, `N=5`)** | **OPT-IN / Cap `auto` `K=3`** | Code `--spec 4` `116.95` vs `--spec 3` `131.95` (`-11.4%`) | `0.000` | `T=5` cost > `+0.25 tok/rnd` |
| **Full-Vocab Q4 MTP Draft (`STRATA_MTP_LMHEAD_Q4=1`)** | **SUPERSEDED** | `262 MiB` vs `49.5 MiB` (FR-Spec 48K) | `0.000` | Fallback only |
| **`STRATA_HC_Q8=1` / `STRATA_KV_FP8=1`** | **REJECT (Invariant)** | Locked `0` by `dual-os-invariants.md` | — | Precision lock |
| **9700X iGPU Headless (`15872 MiB`)** | **DEFERRED** | User hold | `0.000` | Pending user go-ahead |

---

## 5. Compact Milestone History (`linux-display`, `15360 MiB`)

### Decode Timeline (`160 tok`)
| Wave | Commit | Code (`tok/s`) | JA (`tok/s`) | Summary |
| --- | --- | ---: | ---: | --- |
| Baseline | `7362254f7` | `42.47` | `42.10` | Eager 1-tok `strata-mix` (`IQ4_NL` PLE) |
| Wave 1 | `43f8df4c5` | `50.40` | `50.02` | Fused BF16 HC + 40L HIP Graph |
| Wave 2 | `cf89d56bc` | `62.54` | `63.09` | RDNA 3 `v_mad_u32_u24`+`v_sad_u8`, coalesced `u5/u3`, dual-stream MoE |
| Wave 3 | `ab9dd9f1d` | `101.10` | `89.56` | MTP speculative (`T=1..4` batched kernels + Verify/Commit HIP Graph) |
| Wave 4A–4B | `6fc4436a9` | `110.16` | `90.81` | `PLE-Q5_1` + MTP-1207 + Dedup MoE + Q4 draft `lm_head` + `--spec auto` |
| Wave 4C–4E | `122d982f3` | `116.45` | `83.67` | `NUM_WAVES=4`, zero-copy GDN verify, FR-Spec 48K MALL (`49.5 MiB`) |
| Wave 5B–5C | `8b552efb5` | `131.43` | `94.33` | Auto-SAM + GPU LoRA + 4-deep pipelined MAD1/MoE decode |
| **Wave 5D** | `bf11261c9` | **`132.72`** | `94.88` | HC 260-block tail fix + 4-col `hc_up` + CurveK `K=4` audit |
| Wave 6E | `2073fd823` | `132.44` | `95.02` | `moe_dedup` `CHUNK_ROWS=16` (`C=1,2`, 1/2 warmup) + Win11 `VEC2`/`PERMLANE` (`ΔKLD=0`) |
| Wave 7A | `6a0f7bc28` | **`136.15`** | `95.88` | Bit-exact dense projection fusion (`STRATA_MIX_FUSE_DENSE_PROJ=1`, `-90` launches/rnd, `ΔKLD=0`) |
| Wave 7B–7C | `e2d843df3` | `135.44` | `97.41` | `moe_dedup<MAX_C>` VGPR `145→112` (+1.6% JA) + MoE prefill WMMA VGPR `230→191` (`ΔKLD=0`) |
| Wave 8A–8B + St2 | `9c91b0917` | `144.32` | `102.73` | RDNA 3 DPP (`+3.9%`), `moe_dedup_down` W2 (`+4.6%`), `MICRO_FUSE` (`-70` launches), `FRSPEC=48k-ja` (`+2.1%` JA, `ΔKLD=0`, `SPILL=0`) |
| Wave 8C | `3aa946d75` | `145.52` | `103.62` | Extended RDNA 3 DPP to `hc_up_mix`/`hc_down_inject`/`bf16_gemv`/`i8_bf16g_gemv` (`SPILL=0`, `ΔKLD=0`) |
| **Wave 9C + M9** | `HEAD` | **`145.97`** | **`103.67`** | `STRATA_Q4_ROUTER_N=1` + 22L GGUF LoRA (`OS-Software`: JA **`103.47`**, Code `139.29`, `114.6 MiB` FP16) |

### Prefill & Long-Context Needle Timeline (`0-SSD PASS`)
| Wave | Commit | 16K (`tok/s`) | 32K + Needle | 96K + Needle | 192K + Needle |
| --- | --- | ---: | --- | --- | --- |
| Wave 4E | `122d982f3` | `575.2` | `575` (3/3) | — | — |
| Wave 5A | `12c4bf62a` | `926.2` | `891.7` (3/3, dec `97.4`) | `700.1` (3/3, dec `63.2`) | — |
| Wave 5C | `8b552efb5` | `1,576.7` | `1,305.9` (3/3, dec `105.8`) | `846.8` (3/3, dec `66.5`) | — |
| Wave 5E | `bf11261c9` | `1,666.4` | `1,572.2` (3/3, dec `103.9`) | `1,096.6` (3/3, dec `93.45`) | `465.4` (3/3, dec `34.89`) |
| Wave 7C | `e2d843df3` | `1,788.6` | **`1,707.8`** (3/3, dec **`115.66`**) | — | — |
| Wave 9A + St1-1 | `9c91b0917` | `1,813.0` | — | **`1,559.3`** (`--kv int8`, `100%` VRAM, `+42.2%`) | — |
| Wave 9B | `3aa946d75` | `1,855.3` | — | `1,234.8` (`chunk=2048`; use `1024`) | `1,128.8` (`k8v4`, `chunk=256`, `100%` VRAM) |
| **Wave 9C** | `HEAD` | **`2,419.3`** | — | — | **`1,196.3`** (**3/3 PASS**, `k8v4`, `2.57×`, dec **`57.63`**) |

---

## 6. Confirmed Dead Ends (Do Not Retry)
- `mix_mad1_gemv_batch_kernel` `CHUNK_ROWS=16` (`T=2,3`): regressed `96.47 → 86.91 tok/s` (VGPR pressure). Keep `CHUNK_ROWS=8`.
- `__attribute__((amdgpu_waves_per_eu(12,16)))` on `mix_mad1_gemv_batch_kernel<5, T=4>`: `40 B/lane` spill, regressed `110.16 → 101.28 tok/s`.
- Zero-`row_acc` LDS-accumulating `CHUNK_ROWS=16` (`T=4`): regressed `110.16 → 94.56 tok/s` (per-row shuffle + LDS RMW).
- `NUM_WAVES=4` (`K>=1024`, 1-tok) / `NUM_WAVES=16` (`K>=2048`, 1-tok): regressed `-2%`.
- `hipblasGemmEx` per-expert MoE prefill loop (`20,480` launches): bottlenecked 16K prefill to `359.4 tok/s`.
- `CurveK K=4` (`--spec 4`) as default on `mix-s`: regressed `131.95 → 116.95 tok/s` (`T=5` VGPR + chain cost).
- **Re-quantizing 5-bit MAD1 dense weights or `i8` target `lm_head` on GPU (Wave 6A/6B/6D)**: compounding quantization noise across 40L failed the `< 0.01` KLD gate on full `V=248,320` teacher-forced logits — `dense_i8` (`mean_ΔKLD=0.041`, `113.55 tok/s`), `dense_q5_g32` (`mean_ΔKLD=0.072–0.089`, `116.18 tok/s`), `dense_q4` (`mean_ΔKLD=0.117–0.173`, `141.87 tok/s`), `lmhead_q4` (`+0.019 ΔKLD`). Reverted; never re-quantize `mix.mad1` dense weights.
- **8-col `mix_hc_up_mix_bf16_batch_kernel` (`256` blocks, Wave 7B-2)**: regressed Code `135.44 → 133.00 tok/s` and JA `97.41 → 94.22 tok/s` (doubled `s_acc` LDS, cut `w_up` wave latency hiding). Reverted to 4-col (`512` blocks).
