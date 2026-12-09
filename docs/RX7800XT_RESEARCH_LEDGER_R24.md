# RX 7800 XT (`gfx1101`) Qwen4-35B-A3B Primary-Source Research Ledger (Round 24)

- **Date**: 2026-12-08
- **Upstream Anchor**: `Niko1221/Strata@7f7dda38`
- **Target**: RX 7800 XT (`gfx1101`, 60 CUs / 30 WGPs, Wave32, 64 MiB MALL) + Ryzen 7 9700X (Zen 5) + 32 GB DDR5 + Windows 11 25H2 (ROCm 10.2.0 / LLVM 24, Adrenalin 26.11.2)

## Track 1: Open PRs `#8605` / `#8604` / `#8603` Audit
- **`#8605` (HOLD — Superseded)**: 100% superseded by upstream `61c21fece` (which also adds causal block masking). `Dflash2Drafter` remains incompatible with `STRATA_HIP_GRAPH=0` without R23-T4's eager patch.
- **`#8604` (HOLD — 2 Bugs)**: `STRATA_Q8_INPLACE=1` has silent planar-weight corruption on HIP when `ncols > 1 && !g_multi_exact` (falls through to raw `Q80Block` kernels) and a static `pack_used` reload leak. Fix both before porting.
- **`#8603` (CHERRY-PICK)**: `S27<23>` (`IQ4_XS`), `STRATA_Q4_GU_RPW=1` (drops tile VGPRs ~72 -> 17, boosts grid X 32 -> 128 on 60 CUs), and dead SwiGLU `h` store skip. Graph-neutral, `ΔKLD = 0.0`, add `__align__(16)` to `s_x` at `iq_kernels.cu:4475`.

## Track 2: PR `#8282` (`--draft-vocab`) & Issue `#8721` (Updated MTP Weights `+21%`)
- **Binary format (`--draft-vocab`)**: Headerless contiguous little-endian `uint32_t[]` (`<I`), strictly unique IDs in `[0, 248320)`, ascending sorted for MALL locality (`48K = 192 KiB`, `64K = 256 KiB` VRAM).
- **16 GB `--embed-host` trap**: On `< 20 GiB` GPUs (`q4_main.cpp:510`), `--embed-host` defaults ON and clamps drafter IDs `>= 65,536` to 0; test `--embed-host off` (`~520 MiB`) if Japanese acceptance drops.
- **Issue `#8721`**: Updated Qwen4 MTP `blk.40` (`GGUF_REVISION` `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`, Q8_0 sidecar sha256 `09ee7bbe...`) raises mean accepted length `2.51 -> 3.07` (`+21%` decode with `--spec 4 --spec-min-p 0.5`; `strata-q4-lite` uses `--mtp-conf 0.5`). `blk.0..39` and PLE are byte-identical (zero redownload of trunk/PLE).

## Track 3: P0 Win11 Fixes — PR `#8720`, Issue `#8676`, Issue `#8711`
- **PR `#8720` (`engine/src/core/vmm.cpp:225-226` in PR #24)**: Disable HIP VMM by default on `_WIN32` unless `STRATA_HIP_VMM=1` (prevents WDDM silent token-0 NaN / K/V corruption, `ΔKLD = 0.0`).
- **Issue `#8676` (`97ef5ded8bfe`)**: Control `0.1.76` rewrites `--vram-reserve-mib 512 -> 1280` (clipping `--prefill 8192 -> 4096`) and sets `STRATA_RAM_KEEP_GIB=7` (0-SSD hazard). Enforce `STRATA_NO_QWEN4_MEMORY_GUARD=1` + explicit non-`512` reserve (`1536`).
- **Issue `#8711` (`app/host/server/native-gateway.mjs`)**: Node built-in `fetch` (`undici`) hard-caps `headersTimeout = 300s`, causing HTTP 502 on >5 min 256K prefill/thinking. Replace default `fetcher` with zero-dep `node:http` `loopbackHttpFetch` honoring `STRATA_GATEWAY_HEADERS_TIMEOUT_MS` (default `900_000` ms, `0` = unlimited).

## Track 4: Wave32 `hip_dpp.cuh` & `STRATA_HC_Q8=0` BF16 GR Path
- **`hip_dpp.cuh` (`ΔKLD = 0.0`)**: Descending `permlanex16` (`M=16`) + `row_xmask:8,4,2,1` (`0x160 | M`) matches `__shfl_xor_sync(0xffffffffu, v, M)` bit-for-bit across 26 sites in `iq_kernels.cu` and 31 sites in `qsa_select.cu` (unlike `rdna_gr.cu`'s ascending `wsum`, which drifts 1–2 ULP). Constant-lane broadcasts use `__builtin_amdgcn_readlane`; inclusive integer prefix scans use `row_shr:1,2,4,8` + `readlane(15)`.
- **GR (`STRATA_HC_Q8=0`)**: Enabling `rdna_gr_enabled()` (`STRATA_GR_RDNA=1`) already cuts 3 -> 2 launches/GR read (`240 -> 160`, `-80 launches/tok`). Single-launch `rdna_gr_fused` is intentionally blocked on Win11 WDDM (`rdna3_wddm_guard.hpp:42`) to prevent `grid_barrier_bounded` preemption deadlocks.

## Track 5: `terminal/serve/agent_harness.py` Opt-In Wiring (`STRATA_AGENT_HARNESS=1`)
- Strictly default OFF (`0` overhead when unset).
- Fixes Qwen4 85% auto-compaction cache bust (`server.py:9249-9255`) by appending `THINK_END_ID` (`248069`) at the tail instead of rewriting token 0 (`Reasoning effort is set to off.`).
- Unlocks Qwen4 `effort_end` (`server.py:3869, 5942-5943`) so `low`/`xhigh`/`off` toggles preserve the `high` KV prefix.
- Wires `sanitize_tool_schema`, `compact_tool_output`, `guard_tool_calls` (`stream_tools=False`), `ThinkingBudgetController`, `recover_unclosed_think_stop`, `StuckDetector`, `TCP_NODELAY` (`http_api.py`), and compact JSON `separators=(",", ":")`.

## Track 6: `tools/strata_{tune,guard,gate}.py` Hardware-Free Upgrades
- `strata_tune.py`: Add `write_strp_v1()` / `read_strp_v1()` (`81,944` B exact match to `expert_cache.cpp:read_expert_profile`) and `solve_moe_pin_ranked()` preserving `(layer, expert_id)`.
- `strata_guard.py`: Add `STRATA_HIP_VMM=0`, `STRATA_VERIFY_ASYNC_LAUNCH=0`, `PAL_DISABLE_SDMA=1`, and `STRATA_RDNA23_NO_PLE_MMAP` unset checks to `preflight()`; add `210w`/`180w` `POWER_PRESETS` and `gpu_power_w` monitoring to `watch()`.
- `strata_gate.py`: Add `210w`/`180w` `POWER_PRESETS` (`294.44 W` / `261.11 W` wall), `compute_preset_jpy_per_1m_out()`, and `--power-preset` CLI flag.

## Track 7: `ROCm/TheRock#10272` Static Auditor & Tier-0 Patch
- Specified pure-stdlib `tools/audit_shared_align.py` (P0/P1/P2 classification, comment-preserving line numbers, `--tier0`, `--json`, `--fail-on`).
- Verified exact Tier-0 `__align__(16)` hunks across `rdna_mmvq.cu`, `s_gemv.cu`, `qsa_select.cu`, `hip_unsloth_wmma.cu`, `iq_kernels.cu`, `q4_qsa_two_pass.cuh`, `q4_attn.cu` (`ΔKLD = 0.0`).

## Track 8: `K8V4` `kv_unstage_to_host` D2H CP-DMA Unlock
- `kv_stream.cu` (`runs_of` `kKvHybrid`, 3 runs) and `m.stage` already support K8V4; `prefill.cpp` (`L5776, 5794` and `L10237, 10255`) simply omitted `!host_by_dma` and trapped `kv_unstage_to_host` inside `else`.
- Minimal 4-line move unlocks `STRATA_KV_HOST_DMA=1` + `PAL_DISABLE_SDMA=1` (`~16 GB/s` CP-DMA vs `~0.24 GB/s` zero-copy stores, **66.7× faster host-write phase**, saving `2.63–5.31 s` @ 64K and `10.54–21.23 s` @ 256K = **`+6% to +40%`** end-to-end prefill speedup, `ΔKLD = 0.0`).

## Track 9: Zone-A Voice Routes & Unified ADLX+DXGI Telemetry Schema
- Add `POST /api/rx7800xt/voice/{start,stop,barge-in,speak}` and `GET /api/rx7800xt/voice/events` (SSE) to `app/host/server/rx7800xt/router.mjs`.
- Unify 6-field telemetry contract (`tbp_watts`, `t_mem_c`, `vram_global_used_mib`, `dxgi_budget_mib`, `ladder_state`, `session_jpy`) across `hwinfo-vsb.mjs`, `router.mjs`, and `health_tray.rs` (`TelemetrySnapshot` + `TelemetrySource`, preserving existing 7-field `HealthSnapshot` and `if t_mem >= 94.0/90.0/86.0` tests).

## Track 10: `B=2` Concurrent Batching (`Issue #8700`) + `STATETIER` + `NVFP4 KV`
- `strata.exe` (GGUF) works immediately with `STRATA_BATCH_MTP=1` (bypassing `qwen4_kind.py` argv strip); `strata-q4-lite` currently has single-slot MTP only.
- `B=2` @ 256K with **NVFP4 KV (`1.41 GiB/slot`) + `--kv-resident 32768` + `STRATA_QSA_INDEXER_INT8=1` + STATETIER (`18.28 MiB` resting)** reduces `B=2` VRAM state from `3.653 GiB` to **`0.685 GiB`** (~99% VRAM expert residency inside `14.50 GiB`) and total RAM to **`~19.0 GiB`** (`6.5 GiB` below `25.50 GiB` cap, strict 0-SSD).
