# RX 7800 XT (`gfx1101`) Qwen4-35B-A3B Primary-Source Research Ledger (Round 23)

- **Date**: 2026-12-08
- **Upstream Anchor**: `Niko1221/Strata@7f7dda38` (verified still exact HEAD of `main` on 2026-12-08)
- **Target**: RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, 1,536 VGPR/SIMD32, 64 MiB MALL) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5 + Windows 11 25H2 (ROCm 10.2.0 / LLVM 24, Adrenalin 26.11.2 WHQL)

## Track 1: `engine/src/prefill/moe_fused_iq.cu` (`IQ3_XXS` / `IQ2_S` Prefill)
- **LLVM 24 `__launch_bounds__` Trap**: `nw_capped(WT)` (`moe_fused_iq.cu:2123-2133`) disables VGPR capping for `__clang_major__ >= 22` everywhere except `__gfx1151__`, emitting `amdgpu_waves_per_eu(1)` on `gfx1101`, while `occ_blocks()` (`L3521-3534`) still launches a hardcoded 4 blocks/WGP (`120` blocks) grid—causing a lopsided 30-block trailing wave if LLVM 24 allocates `193-240` VGPRs. Fix: use `hipFuncGetAttributes` (`nh_blocks_wgp()` formula, `L3191-3203`).
- **`ROCm/TheRock#10272`**: Hot LDS buffers (`wtbuf`, `ws`, `sgrid`, `ssign`, `smem`, `lds`) in `moe_fused_iq.cu` already carry `__align__(16)` / `__align__(32)` (immune).
- **M-Routing**: On RX 7800 XT, `moe_fused_iq.cu` beats dequant + `hipBLASLt` across the entire practical prefill range (`T >= 64`, `M_expert >= 2`) because dequant amplifies `IQ3_XXS` traffic `5.2×` (`1.15 -> 6.0 MiB/expert`). Needs `STRATA_PF_FUSED=1` opt-in on `gfx1101`.
- **5 Zero-KLD (`ΔKLD = 0.0`) Surgical Wins**:
  1. Replace 16-bit `ld32()` splits (`L458, 543`) with `__builtin_memcpy(&v, p, 4)` (`global_load_b32`, halves weight loads).
  2. Coalesce `gfx11` down-projection epilogue (`L2442-2444`) via dead `wtbuf` LDS transpose + `float4` stores.
  3. Gate dead `nt = 1` half-tiles (`L2261, 2276, 2321`) with `has_nt1 = 32 * wn + 16 < nrows` (up to `-50%` work on partial tiles).
  4. Dynamic `occ_blocks()` via `hipFuncGetAttributes` + opt-in `STRATA_W_G1101_CAP=1` (192 VGPRs for `IQ3_XXS`).
  5. Compact `ssign` LUT to 16-entry `uint2` nibble table (frees `1,920 B` LDS on `IQ3_XXS`, `3,968 B` on `IQ2_S`).

## Track 2: `STRATA_RDNA23=1` Minimal Unlock Diff for `gfx1101`
- **2-File Minimal Diff (`q4_engine.cu` needs 0 lines)**:
  - `engine/src/q4lite/q4_rdna23.cu` (`L83-115`): add `arch_1101`, `multiProcessorCount == 30 || 60`, `14..18 GiB`, `"7800 XT"` name match + Linux PCI `0x747eu`, setting `cfg.active = true; cfg.is_rdna3 = true;`.
  - `engine/include/strata/core/rdna23_opt.hpp` (`L24-235`): add `Rdna23Card::Rx7800Xt = 3` and `rdna23_rx7800xt()` (keeps 84-CU RX 7900 XT branches separate).
- **Critical 0-SSD Correction**: The actual env var is `STRATA_RDNA23_NO_PLE_MMAP` (`q4_main.cpp:653`). Setting it **forces direct SSD fallback (`PleIoOptions dio`) if `VirtualLock` fails**, violating 0-SSD! Leave `STRATA_RDNA23_NO_PLE_MMAP` **unset** (or pass `--ple-io mmap`).
- **Bit-Exactness & VRAM**: Require **`STRATA_RDNA23=1` + `STRATA_RDNA23_EXACT=1` + `STRATA_Q4_GRAPH=0` + `STRATA_Q4_NOFUSE=1`** (`ΔKLD = 0.0`). Account for `+161 MiB` auto `vram_reserve_mb` when `rdna23_pf_stage_on()` is active (or set `STRATA_RDNA23_PF_STAGE_MB=64`).

## Track 3: `q4_attn.cu` Two-Pass QSA Indexer (`256K` `sel_scores` Elimination)
- **Root Cause**: `halo_two_pass_on()` is triple-gated to `gfx1151` + `20/40 MP` + `integrated == 1` (`q4_halo.hpp:50`). Fallback `block_topk_wide_kernel` reads `sel_scores` (`64.002 MiB > 64 MiB MALL`) **6 times** above 90K tokens (`2.667 TB` raw / `~1.37 TB` net GDDR6 traffic at 256K).
- **Spill & Alignment Audit**: `q4_qsa_two_pass.cuh` has `0/9` `__align__` annotations (TheRock#10272 risk) and dynamic `cnt` spills `keys[32]` (`128 B`) + `bids[32]` (`256 B` scratch).
- **Zero-Spill Wave32 Design (`VGPR <= 56`, 0 B scratch, `ΔKLD <= 0.001`)**: Opt-in `STRATA_QSA_TWO_PASS_RDNA3=1` (`119.7 MiB` total, net `+55.7 MiB` when skipping `sel_scores`); branchless `__dp4a` Pass 1 (`q_pos4/k_max4 + q_neg4/k_min4`); compile-time templated `PER = 8/16` with `#pragma unroll` and `s_cand_sb[256]` (eliminates `fine_bids` & `bids[32]`); Wave32 `__shfl_up_sync` prefix scan; `__shared__ __align__(16)`. Per-layer working set drops to **17.52 MiB** (3.65× inside 64 MiB MALL; `1.37 TB -> 0 GB` `sel_scores`).

## Track 4: `Dflash2Drafter` Clean Eager Mode (`STRATA_HIP_GRAPH=0`)
- **Minimal Patch (~20 lines in `engine/src/core/dflash2.cpp` only)**: Add `df2_use_graph()` checking `STRATA_HIP_GRAPH=0`, early-return in `prepare()` (`L948`), skip lazy capture (`L1420`), and add clean `else if (!df2_use_graph())` eager dispatch (`L1446`) with fused `df2_rope_table_inv(..., /*rope=*/false)`. Zero `hipGraph`, zero `prof_` `cudaStreamSynchronize` stalls, zero `cudaEvent` churn.
- **`verify.cpp`**: Already honors `STRATA_VERIFY_ASYNC_LAUNCH=0` with zero edits (`L4997-5000`), though `Verifier` itself has no eager non-graph path.
- **Per-Round Kernel Count & Overhead**: **95 kernels + 2 D2H copies** (`15 + 16L`, `L=5`; 98 with UBTree). Net wall-clock overhead vs `hipGraph` on RX 7800 XT WDDM: **`+0.15 to +0.55 ms/round`** (saves `1.5–4.0+ ms/round` vs `STRATA_DF2_PROFILE=1`).

## Track 5: `PAL_DISABLE_SDMA=1` + `STRATA_VERIFY_ASYNC_LAUNCH=0` KV Staging Audit
- **Bug Closure**: `PAL_DISABLE_SDMA=1` closes `ROCm/rocm-systems#12571` (`KvHostPools`/`Runs` by-value structs); `STRATA_VERIFY_ASYNC_LAUNCH=0` closes `#17667` (overriding `gfx11_extra.hpp:74-79` Win11 defaults).
- **Decode Impact**: **0.0% penalty** (`kv_append_q8_step`, `kv_append_q4_step`, and `kv_stream_resolve` `copy_kernel` are 100% compute-shader zero-copy PCIe ops, never calling SDMA; decode mirror write traffic is only `1.58 MB/s` @ 100 tok/s).
- **Prefill Impact (12 QSA layers, K8V4)**: `kv_stage_from_host` H2D adds only **`+69 ms` at 64K** (`0.138 -> 0.207 s`) and **`+1.13 s` at 256K** (`2.264 -> 3.395 s`). Note: `prefill.cpp:5769-5781` bypasses `kv_unstage_to_host` for K8V4 (`STRATA_KV_HOST_DMA=0` on HIP).
- **0-SSD Pinned-RAM Warning**: Windows `kv_host_alloc` fails closed (never swaps to SSD), **but** WDDM caps total pinned RAM at ~50% (`~16.0 GiB` on 32 GiB DDR5) while default `pin_budget.hpp:92-93` reserves only `800 MiB`. Cap `STRATA_ARENA_PIN_GIB` to leave `>= 3.0 GiB` WDDM pinned headroom for 256K K8V4 KV (`2.391 GiB`).

## Track 6: Windows 11 Host Build (`clang++` MSVC ABI, `mimalloc`, Zen 5, ThinLTO/PGO)
- **Toolchain Fact**: Windows HIP uses ROCm 10.2.0 GNU-style `clang++.exe` for **both** host C++ and HIP device code (`if(MSVC)` is FALSE). Use `-march=znver5 -mtune=znver5`, `-flto=thin`, `-fuse-ld=lld`, `-Wl,/STACK:8388608` (never MSVC `/arch:AVX512` or `/GL`).
- **`mimalloc` (`MI_OVERRIDE=ON`) Verdict — UNSAFE**: `mimalloc` initializes below `1 TiB` before `main()` runs `reserve_low_address_space(1ull << 40)` (`generate.cpp:27384-27444`, `#3431`), causing `claim_alias()` (`pinned.cu:719-729`) to reject pinned ranges and silently drop to unpinned PCIe, plus Win11 24H2/25H2 `mimalloc-redirect.dll` `0xc0000142` crashes. Use `mimalloc-static` (`MI_OVERRIDE=OFF`) only if explicitly scoped to BPE post-reservation.
- **LTO/PGO Split**: Keep `-flto=thin` & `-fprofile-instr-*` strictly on `CMAKE_C/CXX_FLAGS_RELEASE` and **`-fno-offload-lto`** strictly on `CMAKE_HIP_FLAGS`. Set `-DCMAKE_HIP_ARCHITECTURES=gfx1101 -DSTRATA_PORTABLE=OFF -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_TESTS=OFF`.

## Track 7: Zero-Admin, Zero-Idle-Wake Rust ADLX + DXGI Telemetry (`app/desktop/src-tauri/src/rx7800xt/`)
- **Reject `adlx 0.0.0-alpha.1` crate**: Known refcount over-release bug crashes on 2nd sample (`hongfaqiu/strata-manager`).
- **Recommended Design**: Hand-rolled `#[repr(C)]` ADLX vtable (`~180 LOC`, `offset_of!` unit tests, `LoadLibraryExW(..., LOAD_LIBRARY_SEARCH_SYSTEM32)` for `amdadlx64.dll`, strict RAII `Release()` before `ADLXTerminate()` before `FreeLibrary`) + Microsoft `windows` crate `IDXGIAdapter3::QueryVideoMemoryInfo`.
- **Key Slots**: `IADLXGPUMetrics` slot 10 (`GPUTotalBoardPower` — do NOT gate on `IsSupportedGPUPower`) & slot 12 (`GPUVRAM` global MB); `QueryInterface(L"IADLXGPUMetrics1")` slot 15 (`GPUMemoryTemperature` GDDR6 `T_mem`).
- **Adaptive Polling & Thermal/Cost**: Single OS thread parked on `Condvar::wait` at **0 Hz idle** (zero GPU wake); **1 Hz active** with 60 s cooldown hysteresis (`T_mem < 78°C`); 4-state ladder (`84/86/90/94°C`, 2-tick debounce up, immediate at `>= 94°C` graceful `CTRL_BREAK_EVENT`); gap-safe `Instant` trapezoidal 31 JPY/kWh integrator (`6.57 JPY/h` @ 212 W).

## Track 8: Upstream `Niko1221/Strata` Dec 7–8 Delta Sweep & New P0 Guards
- **Git Merge Conflicts with PR #24**: **0 / 50 files**. Only watch `tools/patches/phase0_rx7800xt_desktop_wiring.patch` (`KNOWN_KEYS` in `run-config-check.mjs`) if upstream merges PR `#8599`.
- **New P0 Invariants / Regressions to Add**:
  - **`STRATA_HIP_VMM=0`** (**PR `#8720`** + **Issue `#8666`**): WDDM corrupts HIP VMM-mapped elastic expert/KV ranges (token 0 NaN / pos `21,845` crash).
  - **Issue `#8676` (`97ef5ded8bfe`)**: Control `0.1.76` silently overrides `--vram-reserve-mib 512 -> 1280` and clips `--prefill 8192 -> 4096` on 16 GB Windows cards; pass non-`512` value via `user_args`.
  - **Issue `#8700`**: Set `STRATA_BATCH_MTP=1` explicitly for Batch C `B=2..4`.
  - **Issue `#8721`**: Updated Qwen4 MTP weights (`+21%` decode, mean accept `2.51 -> 3.07` with `--spec 4 --spec-min-p 0.5`).
  - **High-Value Open PRs**: `#8720` (Win HIP VMM off), `#8605` (RDNA3 `q4_lite` DFlash2 `188 tok/s`), `#8604` (`STRATA_Q8_INPLACE=1`), `#8603` (`STRATA_Q4_GU_RPW`), `#8282` (`--draft-vocab` `+11–20.8%` JA), `#8281` (`-1,030.6 MiB` MTP VRAM).

## Track 9: Qwen4 `Loop.safetensors` (`--loop-passes 2`) + `ja-kit v0.4.1 strict`
- **Architecture & HIP Support**: `strata_dual_coda_loop_v1` (`140.53 MiB` BF16 -> `169.03 MiB` FP32 GPU), compiled natively for `gfx1101` Wave32 (`STRATA_WITH_LOOP=1`).
- **Exact VRAM Cost (`T=2`, `q4_lite`)**: `213.16 MiB` fixed + 4 extra QSA KV slots -> **`315.41 MiB` @ 32K**, **`622.16 MiB` @ 128K**, **`1,031.16 MiB` @ 256K** (exceeds `14.50 GiB` resident budget alongside `IQ3_XXS` + 256K KV).
- **Speed vs Quality**: `-30% to -38%` decode tok/s, `-30% to -40%` prefill tok/s. General 36-prompt quality is roughly flat, **but** hard agentic coding Gauntlet jumped `4/9 -> 7/9` (`6.03 -> 7.50`) while cutting thinking tokens `-35.1%` (`276K -> 179K`), keeping wall-clock time ~neutral.
- **Verdict**: Worth adding as an opt-in default-OFF **`deep_reasoning` preset capped at 32K–64K** (`--loop-passes 2 --loop-coda universal --loop-direct-t1 --native-head-gguf output-head-ja-strict-q6_k.gguf` — `ja-strict` has zero probe drift vs looped coda hidden states).

## Track 10: `<600 ms` Zero-VRAM Japanese Voice Mode Minimal Wiring
- **Architecture Constraints**: Upstream Tauri uses `withGlobalTauri: false` + Windows Job Object (`JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`), so **0 lines** are needed in `app/desktop/src-tauri/`! Only **1 line** is needed in `app/host/server/index.mjs` (`L1206` mounting `/api/rx7800xt/`).
- **Why Native WASAPI (Not WebView2 WebAudio)**: Chromium WebAudio AEC bug (`crbug#40504498`) fails to cancel TTS echo in `getUserMedia`. Putting `IAudioClient3` shared event-driven capture + render + in-process WebRTC AEC3 inside an isolated standalone crate **`rx7800xt-voice/`** solves full-duplex barge-in (`<= 18 ms` local audio stop, `<= 25 ms` `stream-abort.mjs` LLM cancel).
- **Latency Waterfall**: `12 ms` WASAPI+AEC3 + `40–80 ms` `sherpa-onnx` v2.0.3 + `15–30 ms` `smart-turn-v3.2-cpu.onnx` + `180–260 ms` Qwen4 `mode:'chat', thinking:'off'` first clause + `85–115 ms` `voicevox_core` v0.17.1 Streaming Talk (28 frames) + `10 ms` render = **`342–507 ms`** (`< 600 ms`).
- **Hardware Guards**: `0 MiB` VRAM, `0.68 GiB` RAM (`<= 24.50 GiB` via `ram-guard.mjs`, idle exit `120 s`), Ryzen 7 9700X C6–C7 affinity (`SetProcessAffinityMask(0xF000)`), `enable_cpu_mem_arena=false`, and `ORT_DYLIB_PATH` isolation (`voicevox_onnxruntime.dll` vs `onnxruntime.dll`).
