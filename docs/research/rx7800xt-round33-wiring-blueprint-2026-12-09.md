# Round 33: Non-Destructive Tier S/A Engine Wiring Blueprint (2026-12-09)

> **Lane:** Round 33 Lane 8 (Documentation Only — zero edits to `engine/src/q4lite/*.cu` or `*.cpp` in this commit)  
> **Repository / Branch:** `pengin0503/Strata` @ `docs/reorganize-rx7800xt-blueprint`  
> **Target Platform:** AMD Radeon RX 7800 XT (`gfx1101`, 60 CUs, Wave32, 64 MiB MALL, 624 GB/s) + AMD Ryzen 7 9700X (Zen 5 AVX-512) + Windows 11 25H2 WDDM 3.2 (32 GiB DDR5-5600)  
> **Hard Invariants:** `VRAM <= 14.50 GiB`, `RAM <= 25.50 GiB`, strict `0-SSD` (`Pagefile/IO Read == 0`), `ΔKLD = 0.0` (default OFF parity) / `Base_W9` Gold `KLD <= 0.001`, `STRATA_HIP_GRAPH=0`, `STRATA_HIP_VMM=0`, `PAL_DISABLE_SDMA=1`.

---

## 1. Purpose & Non-Destructive Wiring Contract

Round 32 landed 7 self-contained, model-agnostic **Tier S** and **Tier A** headers across `engine/src/kernels/hip/`, `engine/src/platform/`, and `engine/src/ngram/`. None of them are currently wired into the `q4lite` runtime path.

This blueprint specifies the **exact, non-destructive hook points**, **default-OFF opt-in environment variables**, **CMake/HIP build flags**, and **promotion/rollback gates** required when engine wiring is later authorized:

1. **Default-OFF Zero-Regression Rule:** With all new `STRATA_*` opt-in variables unset (or `=0`), every `q4lite` translation unit must execute its existing baseline path unchanged (`ΔKLD = 0.0`, identical token IDs, zero extra VRAM/RAM allocations).
2. **No Tier B Expansion:** Consistent with `docs/research/rx7800xt-round32-tier-sab-universal-core-2026-12-09.md`, wiring must pass geometry (`rows`, `K`, `head_dim`, `top_k`, `n_heads`) through model-agnostic trait/descriptor structs — never hardcoding Qwen4 layer indices, vocab sizes, or 4-stream HC assumptions inside Tier S/A headers.
3. **One-Lane-Per-PR Rollout:** Each hook group below is independently toggleable and must clear its KLD + 0-SSD + ISA register gate before enabling the next.

---

## 2. Inventory of Round 32 Headers & Opt-In Environment Matrix

Every opt-in switch below is **default OFF** (`ΔKLD = 0.0` when unset).

| # | Tier / Lane | Header Path | Namespace & Primary Entry Points | Opt-In Env Flag(s) (Default OFF) | Companion / Safety Env Flags |
| :-: | :---: | :--- | :--- | :--- | :--- |
| 1 | **Tier S (L1)** | `engine/src/kernels/hip/gfx1101_fused_dequant_gemv.cuh` | `strata::kernels::gfx1101`<br>`launch_s8_gemv_nt(...)`, `launch_moe_sk_gemv(...)`, `launch_ggml_gemv(...)` | `STRATA_GFX1101_FUSED_GEMV=1` | `STRATA_Q4_GEMV_NT_HIP=0` (avoid double-dispatch) |
| 2 | **Tier S (L2)** | `engine/src/kernels/hip/gfx1101_universal_wmma_prefill.cuh` | `strata::kernels::gfx1101_wmma`<br>`universal_wmma_prefill_enabled()`, `launch_universal_wmma_prefill(UniversalPrefillArgs)` | `STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL=1` | `STRATA_GFX1101_UNIVERSAL_WMMA_SPLITK_MAX` (cap Split-K), `STRATA_PF_VRAM_CAP_MIB` (default 2048 MiB; Split-K capped at 1/16) |
| 3 | **Tier S (L3)** | `engine/src/kernels/hip/gfx1101_kv_k8v4_hadamard.cuh` | `strata::kernels::hip_k8v4`<br>`launch_pack_k8v4(...)`, `launch_split_kv_decode(...)` | `STRATA_KV_K8V4_HIP=1`<br>`STRATA_KV_SPLIT_HIP=1`<br>`STRATA_KV_ROT=1` | `--kv-format k8v4` (`attn_set_kv_format(kKvK8V4)`) |
| 4 | **Tier S (L4)** | `engine/src/kernels/hip/gfx1101_spec_verify_smallbatch.cuh` | `strata::kernels::hip_gfx1101_verify`<br>`launch_quantize_q8_1_smallbatch(...)`, `launch_verify_mmvq_smallbatch(...)`, `launch_verify_rejection_sampler(...)` | `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` | PR #8737 guardrails enforced inside header: `STRATA_MTP_COND_GRAPH=0`, `STRATA_MTP_DUAL_STREAM=0`, `STRATA_MTP_FAST_PROB_SAMPLE=0`, `STRATA_VERIFY_ASYNC_LAUNCH=0`, `STRATA_SPEC_PROB_GATE=top` (when `tau > 0`) |
| 5 | **Tier S (L5)** | `engine/src/platform/win11_wddm_fixed_arena.hpp` | `strata::platform`<br>`Win11WddmFixedArena` (`init`, `alloc_vram_permanent`, `alloc_host_permanent`, `freeze`, `reset_scratch`, `alloc_vram_scratch`, `verify_no_wddm_spillover`, `unregister_arena_ranges`, `shutdown_gracefully`) | `STRATA_WIN11_FIXED_ARENA=1` *(new wiring toggle to add in `q4_engine.cu`)* | `STRATA_HIP_GRAPH=0`, `STRATA_HIP_VMM=0`, `PAL_DISABLE_SDMA=1`, `STRATA_Q4_ONE_STREAM=1`, `STRATA_Q4_GRAPH=0`, `STRATA_HOST_PIN_CAP_ENFORCE=1` |
| 6 | **Tier A (L7)** | `engine/src/ngram/zen5_avx512_table_lookup.hpp` | `strata::ngram::zen5`<br>`zen5_avx512_pipeline_active()`, `gather_dequant_ram_table(...)`, `LargePageTableBuffer`, `PinnedCpDmaRing::gather_dequant_and_upload_async(...)` | `STRATA_ZEN5_AVX512_TABLE=1`<br>`STRATA_ZEN5_TABLE_LARGE_PAGES=1` | `STRATA_ZEN5_TABLE_PREFETCH_AHEAD=16` (clamped `1..64`), `STRATA_RDNA23_NO_PLE_MMAP` **unset** |
| 7 | **Tier A (L8)** | `engine/src/kernels/hip/gfx1101_hybrid_attn_traits.cuh` | `strata::kernels::hip::hybrid_attn`<br>`should_dispatch_gfx1101_traits(...)`, `Gfx1101LinearStateTraits`, `Gfx1101BlockIndexerTraits` | `STRATA_GFX1101_HYBRID_TRAITS=1` | Hardware-gated via `arch_supports_gfx11_wmma` / `arch_supports_gfx1101_dot4` |

### Mandatory Win11 WDDM 3.2 Baseline Environment (Enforced by `boot_check.rs` + `win11_wddm_fixed_arena.hpp`)

```text
STRATA_HIP_GRAPH=0
STRATA_HIP_VMM=0
PAL_DISABLE_SDMA=1
STRATA_HC_Q8=0
STRATA_VERIFY_ASYNC_LAUNCH=0
STRATA_NO_QWEN4_MEMORY_GUARD=1
STRATA_Q4_ONE_STREAM=1
STRATA_Q4_GRAPH=0
STRATA_HOST_PIN_CAP_ENFORCE=1
# Must remain UNSET: GPU_MAX_HW_QUEUES, HSA_OVERRIDE_GFX_VERSION, STRATA_RDNA23_NO_PLE_MMAP, STRATA_RDNA23_SPEC, STRATA_DRIVE_TEMP
```

---

## 3. Target Engine Hook Points (Exact File, Function & Line Map)

> **Reminder:** All line numbers below were verified directly against `pengin0503/Strata` @ `docs/reorganize-rx7800xt-blueprint`. Do **not** remove existing fallback paths; every hook must sit behind an `if (opt_in_flag)` guard with automatic fallback on unsupported shapes or non-`gfx1101` devices.

### 3.1 `engine/src/q4lite/q4_gemv.cu` — Tier S L1 (`gfx1101_fused_dequant_gemv.cuh`) & L4 (`gfx1101_spec_verify_smallbatch.cuh`)

- **Current Dispatch Points:**
  - `launch_f<NT>(...)` (`q4_gemv.cu:259-288`): file-form S8_K GEMV (`gemv_s8f`, `q4_gemv.cu:462-482`). Currently checks `gemv_nt_hip_enabled()` (`STRATA_Q4_GEMV_NT_HIP`) for `NT in 2..4` at lines `269-283`, else falls through to `k_s8f_split`.
  - `launch<NT>(...)` (`q4_gemv.cu:291-320`): split/packed S8_K GEMV (`gemv_s8_split`, `q4_gemv.cu:484-504`). Currently checks `gemv_nt_hip_enabled()` for `NT in 2..4` at lines `301-315`.
- **Non-Destructive Wiring Plan:**
  1. **Decode (`NT == 1`):** Inside `#if defined(STRATA_USE_HIP)` at the top of `launch_f<1>` (`q4_gemv.cu:268`) and `launch<1>` (`q4_gemv.cu:300`), gate on `strata::kernels::gfx1101::fused_gemv_enabled()` (`STRATA_GFX1101_FUSED_GEMV=1`) + `(K & 255) == 0` -> call `launch_s8_gemv_nt(...)` (MALL-bypassing `__builtin_nontemporal_load`, Wave32 DPP, `<= 48 VGPRs`, `ΔKLD = 0.0`).
  2. **Small-Batch Speculative Verify (`NT in 2..5`):** Before the existing `gemv_nt_hip_enabled()` branch at `q4_gemv.cu:270` and `q4_gemv.cu:302`, gate on `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` (via `hip_gfx1101_verify::check_guardrails(...)`) -> dispatch `launch_verify_mmvq_smallbatch(VerifyQuantType::S8_K_PACKED, ...)` for 16x LDS activation reuse (`2 rows/wave`, `__builtin_amdgcn_sudot4`).
  3. **Fallback:** Any shape failing `(K & 255) == 0`, `NT > 5`, or guardrail failure falls through untouched to `k_s8f_split` / `k_s8_nt`.

### 3.2 `engine/src/q4lite/q4_moe.cu` — Tier S L1 (`gfx1101_fused_dequant_gemv.cuh`) & L2 (`gfx1101_universal_wmma_prefill.cuh`)

- **Current Dispatch Points:**
  - Single/small-token routed experts: `moe_gu(...)` (`q4_moe.cu:1005-1011`), `moe_dn(...)` (`q4_moe.cu:1019-1025`), and fused decode `moe_experts_fused(...)` (`q4_moe.cu:1029-1044`).
  - Grouped prefill routed experts: `grouped_gu(...)` (`q4_moe.cu:1072-1077`), `grouped_dn(...)` (`q4_moe.cu:1079-1084`), and Wave32 WMMA tensor-core host dispatch `tc_run<DN, MODE, TN, C>(...)` (`q4_moe.cu:1100-1120`).
- **Non-Destructive Wiring Plan:**
  1. **Decode MoE (`N == 1`, `moe_gu` / `moe_dn` at `q4_moe.cu:1005, 1019`):** Under `#if defined(STRATA_USE_HIP)`, when `STRATA_GFX1101_FUSED_GEMV=1` and `!act_q8`, dispatch `strata::kernels::gfx1101::launch_moe_sk_gemv(...)` with `SUBWARP` auto-selected (`SUBWARP=8` for `K=512` down-proj -> `0%` idle lanes, `SUBWARP=16/32` for wider `K`, `dlc` NT weight loads).
  2. **Prefill MoE / Dense WMMA (`tc_run` at `q4_moe.cu:1101` & dense GEMM caller):** When `STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL=1` and `N >= 32`, route supported formats (`S4_K`, `S8_K`, `F16`, `BF16`, `GGUF Q4_K`, `GGUF Q8_0`) to `strata::kernels::gfx1101_wmma::launch_universal_wmma_prefill(UniversalPrefillArgs)` (double-buffered 16 KiB XOR-swizzled LDS, 2 blocks/CU = 120 blocks on 60 CUs, deterministic Split-K bounded by `STRATA_PF_VRAM_CAP_MIB / 16`).
  3. **Fallback:** Unsupported expert codes (e.g., code 2 / E8P) or `launch_universal_wmma_prefill(...) == false` cleanly fall back to existing `k_gemv` / `k_tc`.

### 3.3 `engine/src/q4lite/q4_attn.cu` — Tier S L3 (`gfx1101_kv_k8v4_hadamard.cuh`) & Tier A L8 (`gfx1101_hybrid_attn_traits.cuh`)

- **Current Dispatch Points:**
  - KV pool sizing & format parsing: `kv_pool_bytes(...)` (`q4_attn.cu:146-152`, already defines `kKvK8V4` at line `150`) and `attn_parse_kv_format(...)` (`q4_attn.cu:204-213`).
  - KV append: `kv_append_fmt(...)` (`q4_attn.cu:156-179`), specifically the `kKvK8V4` branch at `q4_attn.cu:168-178` (currently runs 3 separate launches: `kv_append_q8_step` + `fwht256_cuda` + `kv_append_q4_step`).
  - Decode attention: `attn_decode_dev(...)` (`q4_attn.cu:482-511`), calling `kv_append_fmt` (`494`), `qsa_block_scores` (`497`), `qsa_decode_attn_batch` (`500`), and post-attention `fwht256_inplace_cuda` (`501`).
  - Prefill / verify attention & block-sparse scoring: `attn_run(...)` (`q4_attn.cu:388-435`), specifically `indexer_append(...)` (`182-193, 419`) and `qsa_block_scores` (`429-430`).
- **Non-Destructive Wiring Plan:**
  1. **Fused K8V4 Hadamard KV Pack (`q4_attn.cu:168-178`):** When `st.kv_fmt == kKvK8V4` and `STRATA_KV_K8V4_HIP=1`, replace the 3-launch sequence with a single fused `strata::kernels::hip_k8v4::launch_pack_k8v4(pools, k, v, ...)` (in-register Wave32 FWHT for V, optional K rotation gated by `STRATA_KV_ROT=1`, clamping scales to `kQ8ScaleMaxFinite=515.5f` / `kQ4ScaleMaxFinite=8188.0f` for zero FP16 overflow).
  2. **Split-KV Flash-Decoding (`q4_attn.cu:500`):** When `st.kv_fmt == kKvK8V4` and `STRATA_KV_SPLIT_HIP=1`, dispatch `strata::kernels::hip_k8v4::launch_split_kv_decode(cfg, sc.q, pools, ...)` (bounded by `kMaxKvSplits=128`, `< 2 MiB` scratch even at 512K context, 60-CU saturation at `N=1`).
  3. **INT8 Block-Indexer Trait Hook (`q4_attn.cu:429-430, 497`):** When `STRATA_GFX1101_HYBRID_TRAITS=1` and `should_dispatch_gfx1101_traits(cfg, gcn_arch)` is true, wire `Gfx1101BlockIndexerTraits` (`__builtin_amdgcn_sudot4`, `AlignedBlockInt8Fp16`, `ScoreEnclosure` rigorous error-bound check) as an opt-in replacement for `qsa_block_scores` (and `Gfx1101LinearStateTraits` in `q4_gdn_wmma.cu` for chunk-parallel GDN/Mamba-2/GLA updates).

### 3.4 `engine/src/q4lite/q4_mtp.cu` — Tier S L4 (`gfx1101_spec_verify_smallbatch.cuh`)

- **Current Dispatch Points:**
  - `Q4Mtp::init(...)` (`q4_mtp.cu:439-552`): allocates drafter arenas and optional elastic KV (`p_->use_kv_el`).
  - `Q4Mtp::Impl::body(...)` (`q4_mtp.cu:633-734`): drafter forward pass (already has opt-in `STRATA_Q4_MTP_WAVE32` at lines `39-165`).
  - `Q4Mtp::spec_enqueue_wait(...)` (`q4_mtp.cu:863-918`): enqueues drafter refresh after target verification.
  - `SpecDecoder::decode(...)` (`q4_mtp.cu:1095+`) + host rejection sampling helpers `make_dist(...)` (`940-980`) and `make_dist_filtered(...)` (`981-1028`): currently pulls target logits/filtered rows back to host for greedy/stochastic acceptance.
- **Non-Destructive Wiring Plan:**
  1. **Boot-Time Guardrail Validation (`Q4Mtp::init`, `q4_mtp.cu:439`):** Call `hip_gfx1101_verify::check_guardrails(tau_active)` and disable `p_->use_kv_el` whenever `STRATA_HIP_VMM=0` (pre-allocating drafter KV inside the fixed arena).
  2. **Single-Stream On-Device Exact Rejection Sampler (`SpecDecoder::decode` / `Q4Mtp::spec_enqueue_wait`, `q4_mtp.cu:863, 1095`):** When `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` and `K in 1..4` (`N = K + 1 in 2..5`), invoke `launch_verify_rejection_sampler(target_logits, ...)` on the single primary stream `I.s` — performing greedy float4 argmax + prefix accept OR exact FP64 softmax/top-K/min-P/top-P stochastic rejection + bonus draw on-device with **zero full-vocab D2H logits transfer** (`SpecVerifyResult` is 64 bytes, `ΔKLD = 0.0`).
  3. **PR #8737 Enforcement:** Any attempt to combine `STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1` with `STRATA_MTP_COND_GRAPH=1`, `STRATA_MTP_DUAL_STREAM=1`, `STRATA_MTP_FAST_PROB_SAMPLE=1`, `STRATA_VERIFY_ASYNC_LAUNCH!=0`, or `tau > 0` without `STRATA_SPEC_PROB_GATE=top` is deterministically rejected before kernel launch.

### 3.5 `engine/src/q4lite/q4_engine.cu` — Tier S L5 (`win11_wddm_fixed_arena.hpp`) & WDDM Zero-Realloc Stabilization

- **Current Hazard & Hook Points (from Lane 5 Audit):**
  - `Q4Engine::init(...)` (`q4_engine.cu:160-318`): issues 35+ separate `cudaMalloc` calls (`238-280`), creates dual stream `I.s2` (`234`), and sets `I.graphs` from `STRATA_Q4_GRAPH` without checking `STRATA_HIP_GRAPH=0` (`257-262`).
  - `Q4Engine::forward(...)` (`q4_engine.cu:475-1008`): calls `I.mix->ensure_ctx(...)` when `opt.kv_elastic` (`480`, also `1025` in `forward_batch` and `1075` in `forward_segments`), forks `I.s2` in `f_moe` (`564-566, 589, 601`), and performs pageable `cudaMemcpyAsync` on `ids` (`504`), `I.ple_host` (`642, 797, 885`), `&I.h_p0` (`695`), `logits->data()` (`855, 978`), and `argmax_out` (`859, 982`).
  - Lazy mid-inference allocations: `enable_mm` (`q4_engine.cu:427`), `spec_logits_filtered` (`1117-1118`), and `spec_commit_keep` (`1136`).
  - `Q4Engine::destroy()` (`q4_engine.cu:349-400`): frees device/host memory and destroys streams without draining GPU queues first.
- **Non-Destructive Wiring Plan (gated by `STRATA_WIN11_FIXED_ARENA=1`, default OFF):**
  1. **Single Static VRAM + Pinned-RAM Slab (`Q4Engine::init`):** Instantiate `strata::platform::Win11WddmFixedArena` inside `Q4Engine::Impl`; compute exact upfront bytes for all permanent activation/KV/speculative buffers (`d_filt`, `h_filt`, `h_commit_stage`, `d_mrope`, pinned `ids`/`ple_host`/`logits`/`argmax` staging), enforce `VRAM <= 14.50 GiB` (live DXGI `LOCAL`) and `RAM <= 25.50 GiB` (`SeLockMemoryPrivilege` 2 MiB Large Pages + `EcoQoS` disabled), slice with `alloc_vram_permanent()` / `alloc_host_permanent()`, call `track_stream(I.s)`, and call `freeze()`.
  2. **Force Single-Queue & No-Graph / No-VMM on WDDM:** When `STRATA_HIP_GRAPH=0`, force `I.graphs = false` regardless of `STRATA_Q4_GRAPH`. When `STRATA_HIP_VMM=0`, disallow `opt.kv_elastic` mid-run remaps (use static pre-allocated `max_ctx` KV slice). When `PAL_DISABLE_SDMA=1` or `STRATA_Q4_ONE_STREAM=1`, bypass `I.s2` fork/join in `f_moe()`.
  3. **Zero-Realloc Phase Switches (`Q4Engine::forward`):** Call `arena.reset_scratch()` at entry to `forward()` so Prefill, Decode, and SpecVerify share the frozen scratch tail with `realloc_count() == 0`; optionally run `arena.verify_no_wddm_spillover()` on phase boundaries in debug/CI builds.
  4. **Graceful Drain Shutdown (`Q4Engine::destroy`):** Invoke `arena.shutdown_gracefully()` (which calls `unregister_arena_ranges()`: drains `I.s` + `hipDeviceSynchronize()`, unregisters all `hipHostRegister` ranges in reverse order, unlocks/releases host slab, frees VRAM slab) **before** destroying streams/events.

### 3.6 `engine/src/q4lite/q4_ple.cpp` & Host PLE Gather — Tier A L7 (`zen5_avx512_table_lookup.hpp`)

- **Current Dispatch Points:**
  - `PleHash::init(...)` (`q4_ple.cpp:35-59`) and `PleHash::rows(...)` (`q4_ple.cpp:61-84`): computes per-token n-gram row indices (`uint32_t* out`). Note line `63` allocates a temporary `std::vector<int32_t> hist` per call (can be replaced by a small stack buffer for `n <= 512` to avoid heap churn on decode).
  - Host gather & H2D upload in `q4_engine.cu`: `e_ple_gather` (`618-643`), split-PLE `I.ple->issue(...)` (`681`) / `I.ple->collect(...)` (`796, 884`), and next-chunk pre-gather (`959-973`).
- **Non-Destructive Wiring Plan:**
  1. **Zero-SSD RAM Table Residency:** Back the RAM-resident PLE / Engram table with `strata::ngram::zen5::LargePageTableBuffer` when `STRATA_ZEN5_TABLE_LARGE_PAGES=1` (2 MiB `MEM_LARGE_PAGES` on Win11 with safe fallback; `STRATA_RDNA23_NO_PLE_MMAP` remains unset).
  2. **AVX-512 Direct-From-RAM Gather + CP-DMA Upload:** Inside `PleTable::gather_batch` / `e_ple_gather` (`q4_engine.cu:639-642`), when `strata::ngram::zen5::zen5_avx512_pipeline_active()` (`STRATA_ZEN5_AVX512_TABLE=1` + runtime CPUID AVX-512F/BW/VL/F16C check), dispatch `PinnedCpDmaRing::gather_dequant_and_upload_async(...)` using `TableDesc` (`IQ4_NL`, `Q4_0`, `Q5_0`, `Q5_1`, `Q8_0`, `F8_E4M3`, `BF16`, `EngramI8`) with `STRATA_ZEN5_TABLE_PREFETCH_AHEAD=16` software prefetching and pinned CP-DMA ring upload (`16 GB/s` under `PAL_DISABLE_SDMA=1`, `0-ULP` bit-exact IEEE-754 parity verified via `compare_bit_exact()`).

---

## 4. CMake & HIP / Zen 5 Compile Flags

Verified against `engine/CMakeLists.txt` and `engine/src/q4lite/CMakeLists.txt`:

### 4.1 Required Configure & Compiler Flags (RX 7800 XT + Ryzen 7 9700X, Windows 11)

| Layer | CMake / Compiler Flag | Source / Rationale |
| :--- | :--- | :--- |
| **Target Arch** | `-DSTRATA_ENABLE_HIP=ON -DAMDGPU_TARGETS=gfx1101 -DQ4LITE_HIP_ARCH=gfx1101` | Native RDNA 3 `gfx1101` codegen (`engine/src/q4lite/CMakeLists.txt:32, 94-95` sets `STRATA_USE_HIP=1` and `STRATA_WMMA_GFX11=1`). |
| **Wave32 & FP16 ISA** | `-mno-wavefrontsize64 -Xclang -target-feature -Xclang -real-true16` | Enforces Wave32 execution and avoids ROCm `real-true16` codegen regressions on `gfx1101`. |
| **VGPR & Occupancy Audit** | `-Rpass-analysis=kernel-resource-usage` *(audit builds)* | Emits per-kernel VGPR/SGPR/spill counts for the `<= 120 VGPR`, `0 spill` gate. |
| **Zen 5 Host Codegen** | `-march=znver5 -mtune=znver5 -mprefer-vector-width=512` (C/CXX) and `-Xarch_host -march=znver5 -Xarch_host -mtune=znver5 -Xarch_host -mprefer-vector-width=512` (HIP) | Already wired in `engine/CMakeLists.txt:59-65`; enables full-width 512-bit AVX-512F/BW/VL/VBMI for `zen5_avx512_table_lookup.hpp`. |
| **Include Path Wiring** | Add `${engine_root}/src/kernels/hip`, `${engine_root}/src/platform`, `${engine_root}/src/ngram` as `PRIVATE` include dirs on `q4lite_gpu` / `strata-q4-lite` | Header-only inclusion; zero new `.cpp`/`.cu` targets or link libraries required (`dxgi.dll` is loaded dynamically via `LoadLibraryA` inside `win11_wddm_fixed_arena.hpp`). |
| **Compile-Time Kill Switch** | `-DSTRATA_ENABLE_R32_UNIVERSAL_CORE=OFF` *(default OFF until Phase 2 authorization)* | Guarantees zero binary/code-size delta on baseline builds until explicitly enabled at configure time. |

---

## 5. Verification, KLD & `0-SSD` Promotion Gates

Before any single hook in §3 may be flipped from `default OFF` to `default ON` (or merged into `main`), it must pass **all 5 gates**:

| Gate | Command / Harness | Hard Pass Criteria |
| :--- | :--- | :--- |
| **1. Static Hygiene & Tier Governance** | `python3 tools/verify_hip_prototypes.py --dir tools/patches/hip_prototypes --include-hpp --check-syntax --enforce-tiers --forbid-new-tier-b --json` | `0` P0 errors; every new header carries `@strata-tier: S` or `A`; zero forbidden `slc=1`/`glc=1` or raw `v_dot4_i32_i8` inline asm (`ROCm#6126`). |
| **2. Mathematical & Structural Invariants** | `python3 -m unittest tools/test_rx7800xt_invariants.py` + `cargo test --features rx7800xt-custom` (`boot_check.rs`) | 100% pass: DXGI budget arithmetic never underflows/overflows, `realloc_count == 0` across phase switches, graceful drain ordering (`sync -> host_unregister -> free`), and all PR #8737 / Win11 boot guardrails enforced. |
| **3. ROCm `gfx1101` ISA & Register Gate** | Compile `q4lite_gpu` with `-DAMDGPU_TARGETS=gfx1101 -mno-wavefrontsize64 -Xclang -target-feature -Xclang -real-true16` | `vgpr_count <= 120` (Tier S L1 GEMV `<= 48` VGPRs), `vgpr_spill_count == 0`, `lds_bytes <= 65536` (`<= 16 KiB` for L2 WMMA prefill). |
| **4. Accuracy & Parity Gate** | `python3 tools/day0_universal_eval_harness.py` + `zen5::compare_bit_exact()` | Non-quantized Tier S/A paths (L1, L2, L4, L5, L7, L8): **`ΔKLD = 0.0`** (`0-ULP` for L7 AVX-512 table lookup). Lossy KV path (L3 `k8v4` + Hadamard): **`Base_W9` Gold `Mean KLD <= 0.001`** (Silver `<= 0.005`). |
| **5. Win11 WDDM `0-SSD`, Stability & Power Gate** | 256K context Prefill <-> Decode <-> SpecVerify soak on RX 7800 XT (Win11 25H2 WDDM 3.2) + HWiNFO telemetry | `DXGI LOCAL <= 14.50 GiB`, `NON_LOCAL delta <= 64 MiB`, `Process Private/Pinned RAM <= 25.50 GiB`, **`Pagefile / SSD IO Read == 0 B`**, **`TDR 4101 == 0`**, clean exit without force-kill, and `JPY / 1M tok` verified at `31 JPY/kWh`. |

---

## 6. Recommended Phased Wiring Order (When Authorized)

1. **Wave 33.1 — Stability First (L5):** Wire `win11_wddm_fixed_arena.hpp` into `q4_engine.cu` (`STRATA_WIN11_FIXED_ARENA=1`) + add `STRATA_Q4_ONE_STREAM=1`, `STRATA_Q4_GRAPH=0`, `STRATA_HOST_PIN_CAP_ENFORCE=1` to `boot_check.rs`. Establishes `0-SSD` and `realloc_count == 0` baseline.
2. **Wave 33.2 — Decode & Prefill Compute (L1 + L2):** Wire `gfx1101_fused_dequant_gemv.cuh` into `q4_gemv.cu` / `q4_moe.cu` (`STRATA_GFX1101_FUSED_GEMV=1`) and `gfx1101_universal_wmma_prefill.cuh` into `q4_moe.cu` (`STRATA_GFX1101_UNIVERSAL_WMMA_PREFILL=1`). Verify `ΔKLD = 0.0`.
3. **Wave 33.3 — 256K KV & Speculative Verify (L3 + L4):** Wire `gfx1101_kv_k8v4_hadamard.cuh` into `q4_attn.cu` (`STRATA_KV_K8V4_HIP=1`, `STRATA_KV_SPLIT_HIP=1`) and `gfx1101_spec_verify_smallbatch.cuh` into `q4_gemv.cu` / `q4_mtp.cu` (`STRATA_HIP_GFX1101_SPEC_VERIFY_SB=1`). Verify `Base_W9` Gold `KLD <= 0.001` and PR #8737 guardrails.
4. **Wave 33.4 — Tier A Traits & Zen 5 Table DMA (L7 + L8):** Wire `zen5_avx512_table_lookup.hpp` into `q4_ple.cpp` / `PleTable` (`STRATA_ZEN5_AVX512_TABLE=1`) and `gfx1101_hybrid_attn_traits.cuh` into `q4_attn.cu` / `q4_gdn_wmma.cu` (`STRATA_GFX1101_HYBRID_TRAITS=1`). Verify `0-ULP` parity and `0-SSD` under 256K load.
