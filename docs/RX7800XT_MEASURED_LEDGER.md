# RX 7800 XT (`gfx1101`) Measured Optimization Ledger (Wins, Failures & Traps)

**Last Updated:** 2026-12-06 (through Step 17)  
**Active Consolidated Branch:** `rx7800xt-opt` (PR #10–#19, Wave 25, Track 1–4 audited, integrated & measured)  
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

## 4. Active Unmeasured Queue (Consolidated in PR #12 — 22 Patches; Status as of Step 17)

All Track 1–4 patches have been audited/integrated into `rx7800xt-opt` and measured through Step 17 (see Sections 6–7 for measured verdicts). Remaining unmeasured runtime items:

### Track 1 — PR #8 (Wave 25) + Upstream #7927 (DFlash2 Qwen4 Complete)
- `patches/wave25_dflash2_qwen4_parity.patch` + `patches/pr12_upstream_7927_dflash2_causal_and_sync.patch`:
  - **Integrated & build-verified (Step 15)**; real-hardware **DFlash2 (`--draft dflash2 --draft-tap block-input --spec 6`) vs MTP `--spec 3` A/B** still pending with a DFlash2 draft pack.
  - Upstream RTX 4090D reference: **+9.3% to +41.0% vs MTP** and **+700–1,350 MiB more free VRAM** than MTP.
- Wave 25 RDNA3 kernels (`STRATA_DP4A_K_USE_DSY=1`, `STRATA_Q8_WAVE=1`, `STRATA_ATTN_RDNA3_DPP=1`, `STRATA_KV_Q8_RDNA3_WIDE=1`, `STRATA_MMVF_WAVE=1`, `STRATA_DP4A_R2=1`): **Measured in Step 16** (see Section 7).

### Track 2 — PR #9–#11 (Batch=1 `gfx1101` + Zen 5 + Win11 I/O + Thinking)
- PR #10 Wave 3–4 kernels: **Measured & rejected/reverted in Steps 11–12** (see Section 6).
- `STRATA_WIN32_PVM_BLOB=1`: **Measured & adopted opt-in in Step 15** (see Section 7).

### Track 3 — Upstream #8212 (`kvg_trim` +19.8% Post-Peak Recovery)
- `patches/pr12_upstream_8212_kvg_trim_refill.patch`: **Integrated & unit/build-verified in Step 15** (`kv_grow_rules_test` PASS).

### Track 4 — Upstream #8213 (Knapsack `hits/MiB` MoE Profiles) + #8280 (`STRATA_PF_KQ_OCC=1` K-Quant Extension)
- `patches/pr12_upstream_8213_knapsack_profiles.patch`: **Measured in Step 14** (see Section 7).
- `patches/pr12_upstream_8280_pf_kq_occ_extend.patch`: **Measured & kept opt-in in Step 13** (see Section 7).

---

## 5. Next Roadmap Backlog (PR #13+)

1. **PR #13 — Non-Destructive Side-by-Side Port of Upstream `0.1.75.2` `engine/src/q4lite/` (`strata-q4-lite.exe`):**
   - Separate CMake subproject (zero impact on `strata.exe`) with `q4_gdn_wmma_g11.inc` (RDNA3 WMMA GDN), plus upstream PRs:
     - `#8285`: Elastic `KvElastic` in `Q4Mtp::init` (**-240 / -496 MiB** upfront VRAM at 128K/256K)
     - `#8284`: Native BF16 router & GDN a/b (**-47.7 MiB VRAM**, +0.8–1.4% decode)
     - `#8282`: `--draft-vocab` zero-repack indexed MTP head (**+4.2%–12.0%** on multilingual/code)
     - `#8283`: `<64 SM` `k_hc_nd` gate (test on 60-CU RX 7800 XT)
     - `#8237` / `#8236` / `#8238`: `q4-lite` HIP WMMA / shared-mem scales / pipelined GDN
   - **Code integrated in `rx7800xt-opt`; build & head-to-head benchmark still pending** (`strata-q4-lite.exe` `.strata` Balanced vs `strata.exe` GGUF `UD-IQ3_S`, plus `UD-IQ4_XS`).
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

---

## 7. Track 1–4, Wave 25 & Bottleneck Profile Update (2026-12-06, Steps 13–17)

### Step 13 — Upstream #8280 (`STRATA_PF_KQ_OCC=1`, `engine/src/prefill/moe_fused_iq.cu`)
- Evidence: `K:\Strata\bench-results\step13_pf_kq_occ.log` (10/10 `rc=0`, `p16k kld=0.0` bit-exact, `128k needle 3/3`)
- `p16k` (`--prefill 16384`): OFF `4,076.69` → ON **`4,135.60 tok/s` (+1.4%, peak `4,154.02` / dec `147.29`, `kld=0.0` Gold)**
- `128k_needle` (`--prefill 8192`): OFF `3,670.46` → ON **`3,677.86 tok/s` (+0.2%, needle `3/3`)**
- `p16k` (`--prefill 8192`): OFF `3,880.84` → ON `3,834.60` (-1.2%)
- **Verdict:** **KEEP OPT-IN (default OFF)** — enable alongside `--prefill 16384`.

### Step 14 — Upstream #8213 (`make_profile.py` Knapsack `hits/byte` Profile)
- Evidence: `K:\Strata\bench-results\step14_knapsack.log` (16/16 `rc=0`, `top1=True`, 128K/256K `needle 3/3`, 46 traces)
- `freq` vs `knapsack`:
  - 32K: `ja` `112.28` vs `105.12` (-6.4%), `code` `139.31` vs `132.56` (-4.8%), `p16k` pf `3,930.57` vs `3,817.36` / dec `144.42` vs `126.32`
  - 128K `needle_96k`: pf `3,693.89` vs `3,598.76` / dec `101.18` vs `98.87` (`3/3`)
  - 256K `needle_192k`: pf `3,180.90` vs `3,152.66` / dec **`89.61` → `92.75 tok/s` (+3.5%, `3/3`)**
- **Verdict:** Keep **`expert-profile-q4lite-freq.bin`** as default recommendation (fixed-slot `strata.exe` favors `freq` at 32K/128K); retain `knapsack` as opt-in for 256K decode (+3.5%).

### Step 15 — 4-Patch Integration (Wave 25 DFlash2 + #7927 Causal + #8212 `kvg_trim` + PR #11 `WIN32_PVM_BLOB`)
- Evidence: `K:\Strata\bench-results\step15_4patch_verify.log` (6/6 `rc=0`, `p16k kld=0.0` bit-exact, `BUILD_RC=0`)
- **`STRATA_WIN32_PVM_BLOB=1` (ADOPT opt-in):** Reduced wall time across all 3 cases: `ja` `18.81 -> 18.14s`, `code` `18.12 -> 17.11s` (dec **`149.29`**), `p16k` `21.52 -> 18.77s` (**`-2.75s`**, pf `3,898.12` / dec `143.76`, `kld=0.0` Gold).
- Note: DFlash2 (`--draft dflash2 --draft-tap block-input`) is integrated and builds cleanly, but real-hardware DFlash2 vs MTP `--spec 3` A/B with a draft pack has not yet been measured.

### Step 16 — Wave 25 RDNA3 Kernels (`wave25_rdna3_wave32_and_kernels.patch`, 1-Var A/B)
- Evidence: `K:\Strata\bench-results\step16_wave25_rdna3.log` (21/21 `rc=0`, `top1=True`, all `p16k kld=0.0` Gold; base: `ja 106.18 / code 140.65 / p16k pf 3,954.56 / dec 142.96`)
- **`STRATA_DP4A_K_USE_DSY=1` (ADOPT opt-in):** `ja` **`114.12` (+7.5%, `kld=0.000222` Gold)** / `code` **`141.00` (+0.2%, `kld=0.002734`)** / `p16k` pf `3,937.22` / dec `142.74` (`kld=0.0`)
- **`STRATA_Q8_WAVE=1` (KEEP OPT-IN):** `ja` **`113.23` (+6.6%)** / `code` **`142.04` (+1.0%)** / `p16k` pf **`3,964.22`** / dec `142.00` (`kld=0.0`)
- **`STRATA_ATTN_RDNA3_DPP=1` (KEEP OPT-IN):** `ja` **`111.82` (+5.3%, `kld=0.000171` Gold)** / `code` `136.34` / `p16k` pf **`3,961.36`** / dec **`145.09` (+1.5%, `kld=0.0`)**
- `STRATA_KV_Q8_RDNA3_WIDE=1` (`ja 111.29 / p16k 3,963.88`), `STRATA_MMVF_WAVE=1` (`ja 108.24`), `STRATA_DP4A_R2=1` (`ja 109.51`): keep opt-in default OFF.

### Step 17 — Full-Combo Check & Latest Bottleneck Profile
- Evidence: `K:\Strata\bench-results\step17_combo_profile.log`, `K:\Strata\bench-results\step17_combo_profile\p16k_timing.log`
- **6-switch all-on combo:** `ja 110.08 / code 132.75 / p16k 3,831` (regressed vs `STRATA_WMMA_SPLITK_HINTS=1 STRATA_IQ3S_MT1=1` alone → **keep `SPLITK + IQ3S_MT1` as recommended base**).
- **16K Prefill GPU Timeline (`4,060 ms`, `3,999.2 tok/s`):**
  1. MoE `gemm gate/up` (+ fused down): **1,000 ms (24.6%)**
  2. Hyper-Connection total (`hc write` 264 + `down+silu` 257 + `up` 228 + `inject` 105): **854 ms (21.0%)** ← largest untapped prefill bottleneck
  3. QSA total (`attn` 494 + `proj` 213 + `select` 130): **837 ms (20.6%)**
  4. GDN (`gdn` 461): **461 ms (11.4%)**
  5. `wait copy` (PCIe DMA wait): **26 ms (0.6%)** (fully hidden)
- **32K Decode Breakdown (`ja_r1`, `16.0 ms/round`):**
  1. `wait for rings` (GPU 40-layer compute): **11.31 ms (70.7%)**
  2. `mtp` (draft 1-layer × 2): **3.13 ms (19.6%)**
  3. `pool` (CPU MoE): **1.44 ms (9.0%)**
