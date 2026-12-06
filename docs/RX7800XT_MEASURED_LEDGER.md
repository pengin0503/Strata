# RX 7800 XT (`gfx1101`) Measured Optimization Ledger (Wins, Failures & Traps)

**Last Updated:** 2026-12-06  
**Active Consolidated Branch:** `feat/pr12-rx7800xt-consolidation-ledger-and-upstream-p0` (base: `rx7800xt-opt` @ Wave 24 `6c0b1bb`)  
**Target Machine (Stock-Clocked, No OC):** Windows 11 · Ryzen 7 9700X (8C/16T Zen 5 AVX-512, iGPU display) · 32 GB DDR5-5600 · Radeon RX 7800 XT (`gfx1101`, 60 CUs, 16 GB VRAM, **Safe HIP Cap `14848 MiB` / `14.50 GiB`**)

> **Purpose:** Single source of truth for `agy` and future optimization sessions. Every entry below is backed by real silicon measurements on the target PC or verified upstream data. **Update this ledger after every real-hardware run (both wins and failures).**

---

## 1. Confirmed Mainline Baseline (`rx7800xt-opt`, Wave 21–24)

Measured on Qwen4-35B-A3B (`UD-IQ3_S`, `--mtp mtp-rt-q4 --spec 3 --kv int8 --prefill 8192`, frequency expert profile, **`GPU_MAX_HW_QUEUES` UNSET**):

| Metric | `rx7800xt-opt` (Wave 21–23) | `llama.cpp b12973` (Vulkan) | Delta |
|---|---:|---:|---:|
| Decode 32K (`ja` / `code`) | **117.60 / 142.99 tok/s** | 36.26 / 40.85 tok/s | **3.24x / 3.50x** |
| Prefill 16K (`--prefill 8192` / `16384`) | **3,953 / 4,086 tok/s** | — | Byte-exact |
| Prefill 96K (128K ctx, needle 3/3) | **3,639 tok/s** (decode 111.30) | Does not fit | +17.2% vs W9 |
| Prefill 192K (256K ctx, needle 3/3) | **3,119 tok/s** | Does not fit | +24.5% vs W9 |
| System RAM | **~24 GB** | 29.6–30.4 GB | **-5 to -6 GB** |

### Confirmed Wins (Already Default-ON in `rx7800xt-opt`)

| Wave | Switch / Change | Measured Gain on RX 7800 XT | Quality / Parity |
|---|---|---|---|
| Wave 9 | `STRATA_PF_MOE_FUSED_DEQUANT=1` + `--prefill 4096` | 16K prefill **+33.4%**, 96K **+52.1%**, 192K **+33.1%** | `ΔKLD ≤ 0.0031`, 3/3 needle |
| Wave 10–15 | `STRATA_GDN_CHUNK=2` (64 KiB XOR-swizzled GDN) | Decode **+1.53%** (`137.94 -> 140.05`) | **`ΔKLD = 0`** (bit-exact) |
| Wave 10–15 | `STRATA_ZEN5_6WORKERS=1` (Core 7 free for WDDM/SDMA) | `code` decode **+1.45%** (`137.66 -> 139.65`) | `ΔKLD = 0.0024`, Top-1 exact |
| Wave 10–15 | `STRATA_GGUF_HEADER_CACHE=1` + `STRATA_GDN_NAN_GUARD=1` | Startup `15.91s -> 14.63s`, GDN NaN safety | Pass (`mtime_ns` fix in PR #12) |
| Wave 16–17 | `--prefill 8192` / `16384` + `STRATA_PIN_BY_NEED=0` | 16K prefill **3,953 -> 4,086 tok/s**, decode **148.7** | Byte-exact |
| Wave 21 | Windows HIP sliced prefix pinning (13 GiB ≤64K, auto 11 GiB ≥128K) | 96K **3,639 tok/s**, 192K **3,119 tok/s** | 3/3 needle recall |

---

## 2. Confirmed Failures & Do-Not-Repeat Traps (CRITICAL)

**Agents MUST NOT re-enable or re-benchmark these as candidates unless the underlying architecture changes:**

| Item / Switch | Measured Result on RX 7800 XT | Root Cause / Rule |
|---|---|---|
| **`GPU_MAX_HW_QUEUES=1`** | **16K prefill -38.1% regression** | **MUST BE UNSET** for Qwen4-35B-A3B. (PR #10's `BENCH-PR9-PR10-WIN11.ps1` had accidentally re-added it — fixed in PR #12.) |
| **`GPU_MAX_HW_QUEUES=6`** | Instability / hang risk | **FORBIDDEN** per ROCm/TheRock #9306. |
| **`STRATA_QSA_SEL_BATCH=64`** | `ja` decode **-8.04%**, `code` **-3.19%** | **REJECTED** (Wave 15 followup). Keep default OFF. |
| **`STRATA_L2_PF=2`** | `+0.26 tok/s` (noise), `KLD = 0.006608` (> 0.004) | **REJECTED** (Wave 15). Also `const volatile` bypasses RDNA3 MALL (`glc=1 dlc=1`); test `STRATA_L2_PF=3` instead. |
| **`alesha-v3` post-hoc looping on Qwen4-35B-A3B** | T=2 **0.72x** speed, T=3 **0.55x** speed, no quality lift | **CONFIRMED INEFFECTIVE** on non-loop-pretrained Qwen4 (~98.5% residual bypass at L12; also mutually exclusive with MTP/DFlash2). Keep `AdaptiveLoopController` dormant for future natively looped models only. |
| **`--spec 5`** | Slower than `--spec 3` / `--spec 4` | Regression starts by `--spec 4` on `UD-IQ3_S`; sweep `--spec 0..4` only. |
| **`--vram-reserve-mib` reduction (Wave 9)** | **0% gain** | Bottleneck was intermediate FP16 dequant traffic, not reserve margin. |
| **`expdec_gu` R/MINB sweep (Wave 19)** | Defaults (`R=1 / MINB=2`) fastest | Do not override. |
| **`expdec_gu_64` (Wave 20)** | No-op | Main 40 layers already run on `EXPERT_V2 / WMMA_UNSLOTH`. |
| **7-worker CPU pool & adaptive tier sweep (Wave 22)** | 6 workers (`STRATA_ZEN5_6WORKERS`) fastest | Core 7 must remain free for Windows WDDM/SDMA. |

---

## 3. Windows 11 + ROCm/HIP Build & Measurement Traps

1. **`.cu` files do NOT see `CMAKE_HIP_FLAGS` on Windows** (confirmed in upstream `Niko1221/Strata` #8010): Windows compiles `.cu` via the C++ compiler with `-x hip`, so pass `--rocm-device-lib-path` in `CMAKE_C_FLAGS` / `CMAKE_CXX_FLAGS` and explicitly pass `-DHIP_PLATFORM=amd` to CMake.
2. **Empty `CMAKE_HIP_FLAGS_RELEASE` (`-O0`) trap**: Always verify `-O3` is active in Release builds (`APPLY-PR12-WIN11.ps1` checks this).
3. **MSVC UCRT `-Werror` trap**: Add `-D_CRT_SECURE_NO_WARNINGS` when compiling C++17 host tests on Windows (`std::getenv`).
4. **Target binary name**: Real CMake target is `strata` (`strata.exe`), NOT `strata-generate`.
5. **Cold-start vs Warm measurement**: Always separate cold-start measurements (process launch -> load -> first TTFT) when testing `STRATA_WIN32_PVM_BLOB=1` / `STRATA_IO_PF_SORT_CONF=1`; OS page cache hides I/O effects after warmup.
6. **WDDM VRAM ceiling**: Always enforce `STRATA_HIP_SAFE_CAP_MIB=14848` (`14.50 GiB`) across all runs to prevent silent WDDM system-RAM paging cliffs.

---

## 4. Active Unmeasured Queue (Consolidated in PR #12 — 22 Patches)

All switches below are **opt-in (default OFF)** and ready for single-pass Windows 11 A/B ablation via `docs/NEXT_ACTION.md`:

### Track 1 — PR #8 (Wave 25) + Upstream #7927 (DFlash2 Qwen4 Complete)
- `patches/wave25_dflash2_qwen4_parity.patch` + `patches/pr12_upstream_7927_dflash2_causal_and_sync.patch`:
  - Fixes Qwen4 DFlash2 `0/1275` acceptance, adds `block-input` taps, adds **Causal Block Attention (`STRATA_DF2_ATTN_MODE=causal` default for `q4_lite`)** and `cudaMemsetAsync` rebuild fix.
  - Upstream RTX 4090D reference: **+9.3% to +41.0% vs MTP** and **+700–1,350 MiB more free VRAM** than MTP.
- `STRATA_GFX1101_DECODE_BUNDLE=1` (upstream #8139), `STRATA_MMVF_WAVE=1` (#8123), `STRATA_Q8_WAVE=1` (#8122)
- `STRATA_ATTN_RDNA3_DPP=1`, `STRATA_KV_Q8_RDNA3_WIDE=1`, `STRATA_DP4A_R2=1`, `STRATA_DP4A_K_USE_DSY=1`
- `STRATA_PLE_HOT_CACHE_MB` (<=512 MiB cap) + `STRATA_PLE_HOT_SCAN_GUARD=1`

### Track 2 — PR #9–#11 (Batch=1 `gfx1101` + Zen 5 + Win11 I/O + Thinking)
- `STRATA_ROUTER_W32_NOSPILL=1`, `STRATA_L2_PF=3` (true MALL prefetch), `STRATA_HIP_SPLIT_GREEDY=1`, `STRATA_HIP_WARP_Q8K=1`
- `STRATA_GFX1101_EW_FUSE=1`, `STRATA_RDNA3_SCOPED_DOORBELL=1`, `STRATA_GFX1101_MOE_VEC4=1`, `STRATA_ROPE_WAVE32_FAST=1`, `STRATA_QSA_SEL_NT=1`, `STRATA_RDNA_MMVQ_NT=1`
- `STRATA_HIP_FAST_EVENTS=1`, `STRATA_KV_Q8_DEDUP=1`, `STRATA_GFX1101_KV_IC=1`, `STRATA_HIP_DEQUANT_WIDE=1`, `STRATA_GR_UP75=1`, `STRATA_ROPE_FAST_BUILD=1`, `STRATA_PLE_SIMD_FIX=1`
- `STRATA_WIN32_PVM_BLOB=1` + `STRATA_IO_PF_SORT_CONF=1` (cold-start + Qwen4-Flash 125B)
- `STRATA_SSE_FAST=1` + `STRATA_SSE_COALESCE_FIRST=1` (serve TTFT)
- `STRATA_THINK_HESITATION_PENALTY=-2.0` + `STRATA_THINK_DEFAULT_BUDGET=4096` (thinking efficiency)

### Track 3 — Upstream #8212 (`kvg_trim` +19.8% Post-Peak Recovery)
- `patches/pr12_upstream_8212_kvg_trim_refill.patch`: Fixes permanent -19.8% decode drop after long-context `--kv-grow` spikes on heterogeneous-layer models.

### Track 4 — Upstream #8213 (Knapsack `hits/MiB` MoE Profiles) + #8280 (`STRATA_PF_KQ_OCC=1` K-Quant Extension)
- `patches/pr12_upstream_8213_knapsack_profiles.patch`:
  - Runtime `--expert-profile-save` knapsack ranking (`STRATA_PROFILE_KNAPSACK=1`, **opt-in default-OFF** on this fork; bit-exact on uniform-layer models).
  - Offline `terminal/tools/make_profile.py --audit` / `--gguf` / `--layer-bytes` support for mixed-quantization MoE models (Qwen4-35B-A3B `UD-IQ3_S` / `UD-IQ2_S` and Qwen4-Flash 125B).
  - Upstream 16 GiB GPU reference: **+40.0% / +42.0%** at 75% partial VRAM residency (`113.12 -> 158.41/160.68 tok/s`) and **+14.5%** at 128K `--kv-grow` (`123.85 -> 141.79 tok/s`).
- `patches/pr12_upstream_8280_pf_kq_occ_extend.patch`:
  - Extends opt-in `STRATA_PF_KQ_OCC=1` (default OFF) to `T_Q6_K` gate/up and `T_Q5_K`/`T_Q6_K`/`T_Q4_K` down in `engine/src/prefill/moe_fused_iq.cu` (upstream gfx1201 reference: +2.7% on 30K prefill).

---

## 5. Next Roadmap Backlog (PR #13+)

1. **PR #13 — Non-Destructive Side-by-Side Port of Upstream `0.1.75.2` `engine/src/q4lite/` (`strata-q4-lite.exe`):**
   - Separate CMake subproject (zero impact on `strata.exe`) with `q4_gdn_wmma_g11.inc` (RDNA3 WMMA GDN), plus upstream PRs:
     - `#8285`: Elastic `KvElastic` in `Q4Mtp::init` (**-240 / -496 MiB** upfront VRAM at 128K/256K)
     - `#8284`: Native BF16 router & GDN a/b (**-47.7 MiB VRAM**, +0.8–1.4% decode)
     - `#8282`: `--draft-vocab` zero-repack indexed MTP head (**+4.2%–12.0%** on multilingual/code)
     - `#8283`: `<64 SM` `k_hc_nd` gate (test on 60-CU RX 7800 XT)
     - `#8237` / `#8236` / `#8238`: `q4-lite` HIP WMMA / shared-mem scales / pipelined GDN
   - Enables direct head-to-head benchmark on the target PC: **`strata-q4-lite.exe` (`.strata` Balanced)** vs **`strata.exe` (GGUF `UD-IQ3_S`)**.
2. **PR #14 — Qwen4-Flash (125B-A6B + 51B PLE) 32 GB DDR5 + NVMe Runtime Wiring:**
   - Wire `router_lookahead_v2.hpp` + `nvme_expert_prefetch_plan.hpp` into `FileExpertSource::warm_scored`
   - Wire `ngq2_ple_avx512.hpp` (51B PLE -> 11.92 GiB in DDR5 with Zen 5 AVX-512 4KB TLUT) and `octave_kv_gfx1101.hpp`.

---

## 6. PR #19 & PR #10 Real-Hardware Ledger Update (2026-12-06, Steps 6–12)

- **ADOPTED (opt-in recommended combo on RX 7800 XT, `GPU_MAX_HW_QUEUES` unset, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_SAFE_CAP_MIB=14848`):**
  - `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1`:
    - 32K decode (`--prefill 8192`): `ja` **118.00** (peak **121.50**), `code` **143.47** (peak **144.99**), `p16k` pf **3,988.62** / dec **147.80** (`p16k kld=0.0` Gold)
    - 16K max chunk (`--prefill 16384`): **4,152.44 tok/s** (peak **4,163.37**, +1.6% vs 4,086, `kld=0.000002` Gold)
    - 96K (128K ctx): **3,731.60 tok/s** (+2.5% vs 3,639), decode **111.35**, **needle 3/3**
    - 192K (256K ctx): **3,270.79 tok/s** (+4.9% vs 3,119), decode **96.39**, **needle 3/3**
- **CONFIRMED REJECTED / DO-NOT-RETRY (measured slower on RX 7800 XT):**
  - `STRATA_PR18_PACK=zero_kld` / `gold` (all metrics regressed)
  - `STRATA_DOT_X4=1`, `STRATA_NORM_ROPE=1`, `STRATA_SPEC_EWMA_FAST_THROTTLE=1`, `STRATA_ELASTIC_VRAM_REBALANCE=1`
  - `STRATA_MTP_HIP_PRIO=1`, `STRATA_QSA_ROWS=1`, `STRATA_ROUTE_WIN=1`, `STRATA_ZERO_SSD_SPILL=1` (neutral or regressed at full speed)
  - PR #10 Wave 3: `STRATA_GFX1101_EW_FUSE=1` (-13.5% ja / -5.4% code), `STRATA_RDNA3_SCOPED_DOORBELL=1` (-10.4% ja / -3.6% code) — reverted
  - PR #10 Wave 4: `qsa_decode_attn.cu` -81 VGPR bit-reversed carry-stack (-11.1% ja / -5.3% 128K dec), `STRATA_QSA_SEL_NT=1` (-5.6% 128K dec) — reverted
- **Windows ROCm/WDDM operational note:** Killing `strata.exe` mid-run degrades kernel Compute/SDMA state (`pre-filled` drops ~8,000 → ~4,000 MB/s, decode halves); `Win+Ctrl+Shift+B` does not clear it — **PC reboot** restores full speed.
