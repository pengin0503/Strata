# AGY Execution Runbook (Wave 13): `Balanced.strata` + Strata Desktop App + Gemma 4 on Stock RX 7800 XT

**Date:** 2026-12-05  
**Target Repo:** `pengin0503/Strata` (`K:\Strata`, branch `rx7800xt-opt` / consolidated PR #6)  
**Hardware (Stock Clocks — NO Overclocking):** Windows 11, Adrenalin 26.11.2, ROCm 10.2.0 (`HIP 7.17.0`), Ryzen 7 9700X (8C/16T Zen 5 AVX-512, iGPU display), 32 GB DDR5-5600, Radeon RX 7800 XT (`gfx1101`, 60 CUs = 30 WGPs, 16 GB GDDR6 / WDDM `15,408 MiB`, safe HIP pinned cap `14.50 GiB`).  
**Adopted Primary Qwen4 Stack:** `Qwen4-35B-A3B-Balanced.strata` (`22.64 GB` = `21.085 GiB`, 4.85 bpw QAT) + `Qwen4-35B-A3B-PLE-Q4.gguf` (`11.52 GB` = `10.729 GiB`) + `output-head-ja-q8_0.gguf` (`515.32 MiB`) + optional Titus `alesha-v3` Loop (`104.6 MB`) + optional **Qwen4-only** PLaMo 3 Translate 2B CPU sidecar (`~2.15 GiB` RAM, **100% bypassed for Gemma 4**).  
**Hard Invariants:** `ink_*` strictly untouched, all new switches **default OFF**, Zero-SSD (`0 B`), `GPU_MAX_HW_QUEUES=1`, `STRATA_PARTIAL_PIN_GIB=13.42`, `ΔKLD = 0` (exact) / `≤ 0.004` (non-exact, hard cap `0.006`).

---

## Batch 1: `Balanced.strata` Zero-SSD Packing & Titus `alesha-v3` (`Core=256`)

- **Why Zero-SSD fits comfortably on 32 GB DDR5**: Always combine `--resident-experts --ple-io ram --kv-streaming off` (never full expert arena!). Binary GiB conversion reclaims `2.35 GiB`:
  - **128K `int8` (No Loop)**: Engine RAM `21.42 GiB` → Total w/ OS `25.92 GiB` (**`+5.38 GiB` free**), w/ PLaMo 3 `28.07 GiB` (**`+3.23 GiB` free**).
  - **128K `int8` + Titus `alesha-v3`**: Engine RAM `21.55 GiB` → Total w/ OS `26.05 GiB` (**`+5.25 GiB` free**), w/ PLaMo 3 `28.20 GiB` (**`+3.10 GiB` free**).
  - **Pinned HIP quota check**: RAM-resident experts (`8.66–9.57 GiB`) sit **3.85–4.76 GiB below** `STRATA_PARTIAL_PIN_GIB=13.42`, while `PLE-Q4` (`10.73 GiB`) and PLaMo 3 (`2.15 GiB`) live in pageable RAM (`0 B` pinned).
- **Titus `alesha-v3` `--loop-expert-weight` (`Core=256` Pinning)**:
  - Pinning all 16 Core layers (`L12..27`, `4,096` experts = `7.275 GiB`) into RX 7800 XT VRAM eliminates 100% of Core PCIe misses across 48 of 72 effective layers at `T=3`:
    - **`T=2` daily sweet spot** (`--loop-passes 2 --loop-expert-weight 3.5`, `--kv k8v4`, KV streaming OFF): captures **96.8%** of total NLL improvement at **~54–55 tok/s decode** and **~985–1,040 tok/s prefill**.
    - **`T=3` max reasoning** (`--loop-passes 3 --loop-expert-weight 4.2`, `--kv k8v4`, KV streaming OFF): **+17–20% decode (~47–48.5 tok/s)** and **+55–71% prefill (~1,000–1,140 tok/s)** vs uniform `w=1`.
  - Ready-to-use config & launcher: `strata-qwen4-balanced.template.json` + `tools/LAUNCH-QWEN4-BALANCED.ps1`.

---

## Batch 2: Strata `0.1.74.1` AMD Hardening Patches (All Default OFF, `ΔKLD = 0`)

1. **`#7884` (`STRATA_Q4_KV_KEEP_MAPPED=1`)**: In `engine/src/q4lite/q4_kv_elastic.cu` (`KvElastic::shrink_to_initial`, L103), early-return when enabled so grown HIP VMM KV chunks stay mapped across `Q4Engine::reset()`, preventing >16K GPU page faults on `gfx1101`. Also allow `--elastic` and `--kv-init-cells` in `terminal/serve/qwen4_kind.py:181`.
2. **`#3692/#3695` (`STRATA_Q4_WDDM_DXGI_BUDGET=1`)**: In `engine/src/q4lite/q4_tier.cu:179`, replace raw `hipMemGetInfo` inside `strata::hip_compat::mem_get_info` with dynamic `dxgi.dll` `IDXGIAdapter3::QueryVideoMemoryInfo(DXGI_MEMORY_SEGMENT_GROUP_LOCAL)` (`local.Budget - local.CurrentUsage`) + `hipFree(nullptr)` warm-up/retry, eliminating the ~30% WDDM expert-cache shrink.
3. **`#8045` (`STRATA_Q4_STRICT_VISION_GATE=1` / `STRATA_Q4_VISION_COMPAT=1`)**: Fail closed on `--vision*` (including `--vision=*`) in `qwen4_kind.py:82-112,184-204` when `--info` lacks `images=1`, and emit `arch=qwen4exp_q4_lite images=0 mtp=1 serve=1` in `q4_main.cpp:227`.
4. **`#8069` (`STRATA_Q4_PRESERVE_USER_SPEC=1`)**: In `qwen4_kind.py:225-230`, strip `--spec` from `mtp_engine_args()` when `--spec` is already present in `out` (or honor `cfg[MTP_SPEC_CONFIG_KEY]`).

---

## Batch 3: Strata Desktop App (`v0.2.27`) UI & VRAM Mutual-Exclusion Supervisor

1. **Desktop App Composer & Settings (`types.ts`, `store.ts`, `Chat.tsx`, `native-settings.mjs`, `index.mjs`)**:
   - Add `plamo3Proxy?: boolean` (default `false`, strictly visible only when `isQwen4Active && !isGemma4Active`) and `loopPasses?: 1 | 2 | 3` (default `1` = Off) to `Chat.tsx` composer bar and `store.ts`.
   - Add `native_head_gguf` (`.gguf` validation) and `q4_loop_adapter` (`.safetensors` validation) to `native-settings.mjs` (`APP_OWNED_FIELDS`).
   - Add `POST /api/native/gemma4/toggle` in `index.mjs` (returns `409` if active requests exist; unloads all active models before loading Gemma 4).
2. **WDDM Mutual-Exclusion Supervisor (`supervisor.mjs` + `native-control.mjs`)**:
   - Single-flight `switchMutex` + monotonic `switchEpoch` (`DRAINING → STOPPING_SIDECARS → UNLOADING_ENGINE → AWAITING_WDDM_QUIESCENCE → PREFLIGHT_VRAM_GATE → STARTING_ENGINE`).
   - Stops PLaMo 3 CPU `llama-server` immediately on any switch to Gemma 4 (`proxyPolicy: 'forbidden'`).
   - Wraps child trees in a Win32 Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`) and waits for 2 consecutive WDDM samples with RX 7800 XT `dedicatedUsedMiB <= 512` & `sharedUsedMiB <= 128` before spawning the next model, clamping `HIP_HIDDEN_FREE_MEM` inside `14,848 MiB`.

---

## Batch 4: `gfx1101` Kernel Ports (GDN/QSA + `hipfire #987/#989`)

1. **GDN 64 KiB XOR-Swizzle + `STRATA_GDN_PAIR_GROUPED` + Exact Decode Fusions**:
   - **Do NOT modify `qsa_select.cu`** (already byte-identical to upstream `Niko1221/Strata` `main`).
   - Port `Niko1221/Strata` `252100fd2c` (`KKT_SMEM_BYTES = 65536`, `KKT_AT(row, col) = row*128 + (col ^ (row & 31))`) to `engine/src/prefill/gdn_chunk.cu`, and open `engine/src/prefill/kernels.cu:3361` to `#if defined(STRATA_EXPERIMENTAL_SM60) || defined(__HIPCC__)` (default OFF).
   - Wire `engine/include/strata/kernels/gdn_pairing.hpp` (`STRATA_GDN_QH`) across `fused_gdn.cu`, `gdn.cu`, `native_gdn.cu`, `verify_kernels.cu`, `gdn_chunk.cu`, and `prefill/kernels.cu`.
   - Port `toreanjoel/rdna3-moe-tuning` bitwise-exact (`ΔKLD = 0`) decode fusions (`STRATA_QSA_IDX_PAIR=1`, `STRATA_QSA_GATE_Q8=1`, `STRATA_RDNA_PAIR=1`, `STRATA_QSA_KV_PAIR=1`, and `STRATA_RDNA_MIX=1` flipped to **default OFF** with `ncols < 4` guard on `Q4_K`/`Q5_K`).
2. **`hipfire #987` & `#989` (30-WGP `gfx1101`, Graph-Capturable, Default OFF)**:
   - `STRATA_GFX1101_Q8X_VERIFY=1`: Add `rdna_q8x_verify_mmvq_multi` (`v3`/`v4` LDS-staged `Q8_1`, 60 resident WGs on 30 WGPs, 4-matrix `_multi`, template-recursive `q8x_reduce<LVP>`) hooked into `verify.cpp`.
   - `STRATA_GFX1101_MTP_WMMA_ATTN=1`: Add `rdna_wmma_verify_attn_dense` (30-WGP span policy `15/22` for `KV4`, `30/45` for `KV2`, paged FP16 & INT8-g64 loaders, `VW_BAR()` LDS-only barrier) hooked into `mtp.cpp:1348` for MTP's dense draft attention.

---

## Batch 5: Native Gemma 4 `26B-A4B-it` (`strata-poly` Default-OFF Slice)

- Copy the 31-file Gemma 4-only `engine/src/poly/` set + `engine/cmake/strata_poly.cmake` + `engine/include/strata/hip_compat/cuda.h` + `tmac` (`avx512_vbmi`) from [`simplexai-labs/PolyStrata@df2c3ff`](https://github.com/simplexai-labs/PolyStrata).
- Gate behind `option(STRATA_BUILD_POLY OFF)` and `option(STRATA_POLY_GEMMA4_ONLY ON)` in `engine/CMakeLists.txt` (with `_ENABLE_EXTENDED_ALIGNED_STORAGE` on `WIN32`).
- Build with Ninja + ROCm 10.2 `clang++` (`-DCMAKE_HIP_ARCHITECTURES=gfx1101`) and run all 8 `ctest` suites (`poly_workers_test`, `poly_cpu_x4_test`, `poly_vram_budget_test`, `poly_cold_budget_test`, `poly_bell_test`, `poly_kv_q8_test`, `poly_hip_split_attend_test`, `poly_hip_prefill_fp32_test`) plus `tools/verify/verify_qwen4_suites.py` for Qwen4 QA gates.

---

## Primary Source URLs
- `https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata`
- `https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B`
- `https://huggingface.co/mattyatea/Qwen4-35B-A3B-UD-IQ4_XS-JA-NoZhLeak-GGUF`
- `https://huggingface.co/pfnet/plamo-3-translate-2b-GGUF`
- `https://github.com/Niko1221/Strata/issues/7884` · `#3692` · `#3695` · `#8045` · `#8066` · `#8069`
- `https://github.com/simplexai-labs/PolyStrata`
- `https://github.com/warpfront/hipfire/pull/987` · `#989`
- `https://github.com/toreanjoel/rdna3-moe-tuning`
- `https://github.com/ROCm/rocm-systems/issues/16035` · `https://github.com/ggml-org/llama.cpp/issues/30250`
