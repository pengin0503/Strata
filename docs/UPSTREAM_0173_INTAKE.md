# INTAKE — upstream Inkling engine 0.1.73 (Niko1221/Strata tip `781d7d55`)

Program A, Stage A0. Desk + code reading only. No code, build, test, or git write was made in
`repo/` or in the upstream clone. Every claim below carries a `file:line`, a commit id, or both.
Anything that depends on pen's PC runtime (WDDM support, actual VRAM headroom, the exact launch
environment) is marked **unconfirmed**.

Trees:

| | Pen's fork | Upstream |
|---|---|---|
| Repo / tip | `pengin0503/Strata` `rx7800xt-opt`, tip `8cc7f663` | `Niko1221/Strata`, tip `781d7d55` |
| App version | `0.2.24` (`app/desktop/package.json:4`, `app/host/package.json:4`) | `0.2.25` (`app/desktop/package.json:4`, `app/host/package.json:4`) |
| Engine version | `0.1.70` | `0.1.73` |

Citation convention: an unqualified `engine/...`, `app/...` or `docs/...` path is pen's
`repo/` tree. Upstream paths are prefixed with `781d7d55` or the commit id, except in the
version table where the column already says which tree it is.

Engine version declarations (the four sites that carry the Inkling shape):

| Site | Pen (`8cc7f663`) | Upstream (`781d7d55`) |
|---|---|---|
| `engine/CMakeLists.txt` | `project(strata VERSION 0.1.70)` at `:13` | `project(strata VERSION 0.1.73)` at `:13` |
| `engine/src/inkling2/CMakeLists.txt` | `project(strata_inkling VERSION 0.1.70)` at `:5` | `project(strata_inkling VERSION 0.1.73)` at `:5` |
| `engine/src/inkling2/ink_main.cpp` | `#define INKLING_VERSION "0.1.70"` at `:31` | `"0.1.73"` at `:31` |
| `engine/src/inkling2/ink_serve.h` | `std::string version = "0.1.70"` at `:519` | `"0.1.73"` at `:534` |

## Method / fork-base anchor

- The upstream clone is a `blob:none` partial clone on a read-only mount. `git show` cannot
  write fetched blobs into its `.git/objects/pack` (observed once: `Read-only file system`).
  All upstream reads were done with `GIT_OBJECT_DIRECTORY` pointed at a writable workspace
  cache and `GIT_ALTERNATE_OBJECT_DIRECTORIES` at the clone's objects, i.e. the clone itself
  was not modified. `git -c gc.auto=0 -c maintenance.auto=false` was used because a plain
  `git grep` triggered an auto-gc against the same read-only `.git` and hung; it was killed.
- Pen's tree contains the upstream 0.1.70 release-prep commit `4560d037` (app 0.2.23, engine
  0.1.70) but not the 0.1.71 bump `8db8753d` or anything later. The exact last-0.1.70 engine
  commit `90577e65` (parent of `8db8753d`) is not in pen. The nine upstream commits between
  `4560d037` and `90577e65` are CUDA/terminal only (`90577e65`, `5c1c5905`, `93e5e393`,
  `ca536f2b`, `6cbe48e0`, `e473dc98`, `5e8fc53d`, `8170ffb0`, `d6d0e90f`) and touch no
  `engine/src/inkling2/hip/**` file. So the HIP intake window is
  `4560d037..781d7d55`; using `4560d037` is conservative (it may over-list a few commits that
  are already in pen's base, which were checked individually below).
- This is a desk verdict. No HIP toolchain and no RX 7800 XT are present in this run; no
  build, parity or benchmark was run. PC-dependent statements are explicitly **unconfirmed**.

## Verdict summary

| # | Commit | Verdict | One-line reason |
|---|---|---|---|
| 1 | `dd3ff7d9` | **not-applicable** (design) | Elastic VMM K/V + expert pool conflicts with pen's pre-sized, all-resident design; 0 tok/s class for pen. Runtime caveat: gfx1101/WDDM VMM support unconfirmed — it would be blocked-Windows if the PC log says VMM is unavailable. |
| 2 | `47c22697` | **not-applicable** (depends on #1) | VRAM-guard-driven shedding needs the elastic pool to exist; no independent speed value. |
| 3 | `71860308` | **not-applicable** (depends on #1) | Prompt-batch cold-expert multipass only exists if experts can leave the card. |
| — | `6c7455df` (same group, not named in the brief) | **not-applicable** (log-only) | Off-reason log line; useful as the PC diagnostic if #1 is ever tried, otherwise dead code. |
| 4 | `ec28264f` | **not-applicable** (trigger absent) | The failing `VramGuard::report_applied` reference does not exist in pen; pen has the same core-before-hip order but nothing from hip into core; MSVC/Windows link order is irrelevant. |

**Recommended Stage A1 scope: nothing portable — A1 should be skipped** (see `SUMMARY.md`).
The only cheap follow-up worth keeping is a one-line log check on the PC, not a port.

---

## 1. `dd3ff7d9` + `47c22697` + `71860308` — HIP elastic K/V + expert pool

### What the upstream change actually is

`dd3ff7d9` (2026-12-02, +659/−19) adds two elastic mechanisms to the Inkling HIP backend:

1. **Elastic global K/V.** `VisitKvPool` gains a VMM mode: the whole address range for the
   global pools is reserved once, and 2 MiB chunks are mapped as pages are needed; the base
   never moves, so there is no realloc/copy and no graph rebuild. The chunk source is free
   memory above a floor, then the coldest experts. (`dd3ff7d9` adds `KvChunkSource` at
   `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:234`, `vmm`/`r_k` etc. at `:272`,
   `init` VMM reservation at `:304-329`, `map_pages_vmm` at `:333`, `grow_vmm` at `:381`,
   `spill_vmm` at `:391`, and the `grow_pool` branch at `:461-467`.)
2. **Elastic expert arena.** When every expert fits, the single `expert_gpu_arena_` becomes
   an `InkElasticSec4Pool` VMM range; an expert that leaves is copied to a pinned host arena,
   its table entry becomes `body == nullptr`, and the layer leaves `layer_all_gpu_`. A B==1
   decode visit keeps the fast path by staging the router's cold picks into 8 staging slots
   inside the graph; a prompt-sized batch gets extra passes of the same MoE kernels.
   (`dd3ff7d9` adds `ElasticColdEnt` at `:686`, `k_elastic_stage_plan` at `:692`,
   `k_elastic_stage_copy` at `:713`, arena setup at `:2192-2221`, `kv_vmm_on_` at `:2616-2628`,
   `reset_slot`/`free_slot` trim hooks at `:3167,3195`, graph eligibility at `:8167`, the
   `lgpu` fast-path substitution at `:8384`, `moe_exps_table` use at `:10082`, and the
   reclaim/shed/regrow/trim block at `:14843,14893,14932,14967`.)

`47c22697` (2026-12-02, +61/−3) adds a live `VramGuard` loop: once per batch (when
`max_slots_ == 1`) it samples headroom and sheds idle chunks / cold experts when another
program takes VRAM, then reclaims when memory returns. It also lets K/V growth ask the guard
for `spare_for_growth()`. (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp:7915` poll,
`:14768` spare-for-growth, `:15027-15069` guard init/poll/report.)

`71860308` (2026-12-02, +59/−4) adds the prompt-batch cold-expert multipass and test hooks
(`STRATA_INK_ELASTIC_TEST_EVICT_MIB`, `_MULTI`, `_STAGE`, `_GUARD_DEBUG`):
`:7916-7921`, `:8403`, `:10387-10414`, `:15383-15397`.

`6c7455df` (2026-12-02, +7) adds the one-line "why off" log at `:2630-2637`. It is not in the
brief's named list but belongs to this group and is the diagnostic the brief asks for.

Design doc: `781d7d55:docs/INKLING_KV.md:37-66`; it claims the feature "On an NVIDIA card
with virtual memory" (`:54`), gives only NVIDIA measurements (`:59-60`), and says
"RTX 50 16 GB COMPACT, several slots, layer split, AMD and Intel keep their earlier behaviour"
(`:66`). The settings register, by contrast, lists `STRATA_INK_ELASTIC_EXPERTS` as
"NVIDIA and AMD" (`4b6c028f`, `docs/SETTINGS.md` hunk). That documentation disagreement is
part of the unconfirmed status below.

### a. Does the elastic design conflict with pen's KV pre-sizing / all-resident design?

**Yes.** The two designs are alternative owners of the same VRAM and cannot both be active
without an explicit reconciliation. There are five exact collision points:

**(1) Slot allocation / pool initialisation.** Pen pre-sizes the pools once at the first slot
allocation, to the full page count, with a plain `hipMalloc` and no later growth:

- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:2579-2595` — `presize_kv()` computes the
  target pages and calls `presize_pool_group()`;
- `:2597-2611` — `alloc_slot()` makes the one-shot call (`:2608-2610`);
- `:2555-2577` — `presize_pool_group()` checks `need + reserve` against free VRAM and refuses
  the whole group if it does not fit;
- `:423-438` — `try_presize()` allocates new `GpuBuffer`s with `try_alloc_pool_buffers()` and
  assigns `k_pool = nk` (`:435`), then bumps `pool_gen` (`:437`).

Upstream 0.1.73 has **no** `try_presize`/`presize_kv` at all (a `grep` for both in the 0.1.73
backend returns nothing; `alloc_slot` at `:3117` has no pre-size call). Its `VisitKvPool::init`
under VMM leaves `cap_pages = 0` and points `k_pool.dev_ptr` at the reserved base
(`781d7d55`, `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:304-329`); pages are mapped
later through `grow_vmm` (`:463-467`). Therefore, if pen's `presize_kv()` is kept and VMM is
enabled, one of two bad things happens:

- VMM init first, then pre-size: `try_presize()` sees `cap_pages == 0`, `hipMalloc`s fresh
  buffers, and overwrites `k_pool.dev_ptr` (`:433-436`). Worse, line 433 calls
  `free_gpu_buffer(k_pool)` on what is now a reserved VMM base: `free_gpu_buffer()` does
  `hipFree(buf.dev_ptr)` (`engine/include/strata/hip_uma_guard.hpp:322-328`), which is not a
  `hipMalloc` allocation. Pen's `VisitKvPool::release()` has the same `free_gpu_buffer(k_pool)`
  (`:261-273`), so teardown would hit it too; upstream's `drop_pool_buffers()`
  (`dd3ff7d9:280-292`) is the required replacement.
- Or, if pre-size runs first, `VisitKvPool::init` calls `release()` (`:295-304`) and frees the
  pre-sized buffers, then reserves a fresh range.

Either ordering destroys one of the two mechanisms. A correct port must make `presize_kv()`
return immediately when VMM is on, and make `try_presize()`/`grow_pool()` VMM-aware.

**(2) Pool growth.** Pen's growth allocates a larger buffer, copies the old K/V, frees the old
one, and bumps `pool_gen` (`:321-415`, bump at `:414`). That is exactly the 3× peak the
pre-size was introduced to avoid; the fork's comment says so at `:2523-2548`. Upstream
replaces it with `grow_vmm()` mapping chunks at a fixed base (`:463-467`) and only
`spill_vmm()` bumps `pool_gen` when it has to fall back to host memory. Keeping both code
paths without a branch is a bug; the port must add the `if (vmm)` branch at `:461` and keep
the non-VMM path byte-for-byte for the default-OFF case.

**(3) Graph capture keying.** Pen keys captured decode graphs on `kv_gen_sum` (the sum of
`pool_gen` over all pools) and stores the per-visit `k_pool.dev_ptr` in `KvVisitDesc`:

- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:6175-6187` — graph eligibility requires
  **all** `layer_all_gpu_` true (`:6177`), then `kv_gen_sum` is built (`:6182-6184`) and used
  in `use_graph` (`:6187`);
- `:6240-6245` — graph cache hit compares `vgraph_kv_gen_`/`graph_kv_gen_` with `kv_gen_sum`;
- `:8113-8118` — the new graph's key is stored;
- `:4046-4058`, `:4804-4809`, `:9668-9680` — `KvVisitDesc` is filled with
  `kvp.k_pool.dev_ptr`/`v_pool.dev_ptr` and copied to the device.

VMM actually *helps* here: the base is fixed (`dd3ff7d9:272-273`), so a mapped-chunk growth
does not change the captured pointers. The conflict is different: pen's graph eligibility is
"every layer all-GPU-resident" (`:6177`), while elastic deliberately sets
`layer_all_gpu_[il] = false` when an expert leaves (`dd3ff7d9:14883`) and compensates with
`elastic_stageable()`/`lgpu` (`:8167`, `:8384`, `:15280-15291`). A port must change the
eligibility test and every fast-path gate that currently reads `layer_all_gpu_` (examples:
`:7178`, `:7257`, `:7325`, `:7371`) to the upstream `lgpu` form, or the graph will be refused
whenever one expert is shed and the feature will be much slower than upstream's design.
That is not a trivial patch.

**(4) Reset/free hooks.** Pen's `free_slot()`/`reset_slot()` only free pages and clear slot
state (`:2619-2632`, `:2634-2656`); they do not trim mapped KV chunks or ask experts to
return. Upstream adds `elastic_trim_kv_and_regrow()` on `free_slot` (`:3167`) and on
`reset_slot` when experts were evicted (`:3195`). Without those hooks, chunks stay mapped
after a conversation ends and expert residency never comes back; the next request starts
from a degraded pool.

**(5) Budgeting / all-resident assumption.** Pen's expert planner uses one contiguous
`hipMalloc` arena and, if it does not fit, drops the coldest 5% to the RAM/SSD tier
(`:1741-1765`); `layer_all_gpu_` is then false for those layers (`:1958`, `:1990-1993`).
Elastic's expert pool only engages when all experts are resident
(`gpu_plan.size() == n_dir && ram_plan.empty()` — `dd3ff7d9:2192-2196`). Pen's daily config is
described as all-resident, so it would engage; but the 128K pre-size "trades expert-arena
residency for KV capacity" per the fork's own README (`README.md:85-88`). Whether the daily
128K launch actually leaves every expert on the card is **unconfirmed** (see assumptions);
if it does not, elastic never activates and the point is moot.

**Bottom line for (a):** the elastic K/V and pen's pre-sizing are mutually exclusive in the
current code, and the elastic expert pool additionally requires reworking the
all-resident/graph-eligibility gates. It is not a drop-in `git cherry-pick`.

### b. Is the elastic code path reachable on Windows/WDDM?

**Code-wise: there is no Windows refusal in the Inkling path. Runtime-wise: unconfirmed,
and upstream's own docs do not claim AMD coverage for the expert pool.**

What the elastic path depends on:

- **HIP VMM, not `hipMalloc`, and not the stream-ordered allocator.** The K/V and expert
  chunks use `hipMemAddressReserve` / `hipMemCreate` / `hipMemMap` / `hipMemSetAccess` /
  `hipMemUnmap` / `hipMemRelease` / `hipMemAddressFree`, plus
  `hipMemGetAllocationGranularity` and `hipDeviceAttributeVirtualMemoryManagementSupported`
  (`781d7d55:engine/src/core/vmm.cpp:155-300`). There is no `hipMallocAsync` or
  stream-ordered allocator in this path; staging buffers and pinned host memory still use
  `hipMalloc`/`hipHostMalloc` (`dd3ff7d9:14753-14782`).
- **Compile-time gate:** the HIP branch is selected only for
  `STRATA_USE_HIP && !STRATA_HIP_GFX906 && HIP_VERSION_MAJOR >= 6`
  (`781d7d55:engine/src/core/vmm.cpp:158,167`). `core/vmm.cpp` is force-included at the end of the
  Inkling HIP backend with `#define STRATA_USE_HIP 1` (`dd3ff7d9:15436`) and listed as a
  CMake dependency (`781d7d55:engine/src/inkling2/hip/CMakeLists.txt:107-109`). On Windows the HIP
  CMake block only adds `_CRT_SECURE_NO_WARNINGS`, `WIN32_LEAN_AND_MEAN`, `NOMINMAX` and CRT
  flags (`781d7d55:engine/src/inkling2/hip/CMakeLists.txt:64-68`); it does **not** exclude VMM or the elastic files.
- **Runtime gate:** `vmm_available()` is true only if
  `hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev)`
  succeeds and returns non-zero, `hipMemGetAllocationGranularity` returns non-zero, and
  `STRATA_HIP_VMM` is not `0` (`781d7d55:engine/src/core/vmm.cpp:191-215`). If false,
  `kv_vmm_on_` is false (`dd3ff7d9:2616-2618`), `VisitKvPool::init` falls back to the plain
  `hipMalloc` path (`:304-329`), and `InkElasticSec4Pool::init_vmm` returns false
  (`781d7d55:engine/src/inkling2/ink_elastic_sec4.hpp:180-186`), after which the arena falls back to
  `alloc_gpu_buffer` (`dd3ff7d9:2222-2224`). So the code **fails soft**, it does not refuse
  Windows.
- **No `_WIN32` refusal in Inkling.** The only Windows-specific code in this area is
  supportive: `host_mem_available_bytes()` uses `GlobalMemoryStatusEx` (`dd3ff7d9:14730-14745`)
  and the `47c22697` guard uses the DXGI/WDDM `QueryVideoMemoryInfo` + adapter counters
  (`781d7d55:engine/src/platform/vram_guard.cpp:10-17,61-70,221-225`). The off-reason log line lists
  only "UMA / EP2 / virtual memory is not available here (ROCm older than 6, gfx906, or
  STRATA_HIP_VMM=0)" (`781d7d55`, `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:2630-2637`);
  Windows is not one of the listed reasons.

**Why it is still unconfirmed on pen's machine:**

- The deciding call is the per-device attribute `hipDeviceAttributeVirtualMemoryManagementSupported`
  and the actual `hipMemCreate`/`hipMemMap` behaviour under the Windows HIP SDK/WDDM driver.
  Neither can be evaluated without the PC. Upstream's own docs only claim the elastic expert
  pool "On an NVIDIA card with virtual memory" (`781d7d55:docs/INKLING_KV.md:54`) and say "AMD and
  Intel keep their earlier behaviour" (`:66`); the settings register lists the switch for AMD
  too, so the docs and the register disagree. The one measured HIP granularity note is
  "gfx1201 reports a 4 KiB minimum granularity" (`781d7d55:engine/src/core/vmm.cpp:206`) — gfx1201
  (R9700), not gfx1101 (RX 7800 XT). A Windows HIP 6.4.x header set that lacks the VMM entry
  points would be a compile-time blocker rather than a runtime fallback; that was not checked
  here because there is no HIP toolchain in this run.
- The **Qwen** HIP VMM refusal (`STRATA_EC_NO_VMM`) does **not** apply here: it is a
  compile-time define in `engine/src/core/expert_cache.cpp:5-10`, and that file is not part of
  `strata_inkling_core` (`engine/src/inkling2/CMakeLists.txt:112-119`). Inkling's VMM is a
  separate `core/vmm.cpp` HIP branch. So the audit's F6 statement cannot be transferred.
- The one-line PC gate (the commit `6c7455df` log) is:
  - active K/V: `[ink-hip] elastic K/V: the 8 global pools reserve ...` (`781d7d55`,
    backend `:2624`);
  - active expert pool: `[ink-hip] elastic expert pool: ...` (`:2215`);
  - off: `[ink-hip] elastic K/V and expert pool: off (...)` (`:2634`);
  - guard: `[ink-hip] VRAM guard on: ...` (`:15032`).
  If the off line says "virtual memory is not available here", the path is not reachable on
  this PC; that is **blocked-Windows** for practical purposes. If it says active, the path is
  reachable and the adoption check below decides. Either result is a one-line log read, not a
  port.

**Verdict for (b):** reachable in principle on Windows (no source-level refusal), but
**unconfirmed** on gfx1101/WDDM; upstream does not claim the expert pool on AMD. Treat as
blocked-Windows until the log line says otherwise.

### c. If portable: smallest env-gated default-OFF port shape

This is recorded for completeness only; it is **not** recommended (see (d)). The smallest
honest shape keeps the upstream flags but makes them opt-in (`=1`), because upstream defaults
them **on**:

- `STRATA_INK_ELASTIC_EXPERTS` — upstream default on via `!(e && e[0]=='0')`
  (`781d7d55:engine/src/inkling2/ink_elastic_sec4.hpp:145-148`); a default-OFF port should require
  `e && e[0]=='1'`.
- `STRATA_INK_KV_VMM` — upstream default on via `!(env && env[0]=='0')`
  (`781d7d55`, backend `:2616-2618`); default-OFF port should require `=1`.
- `STRATA_HIP_VMM` stays the master kill switch (`781d7d55:engine/src/core/vmm.cpp:191-193`).

Files / rough size:

| Piece | Source | New lines / notes |
|---|---|---|
| Elastic expert pool + heat tracker | new `781d7d55:engine/src/inkling2/ink_elastic_sec4.hpp` | 417 lines (upstream file) |
| Elastic K/V + expert staging + reclaim/regrow/trim | `engine/src/inkling2/hip/ink_hip_backend.hip.cpp` | ~675 added by `dd3ff7d9`; plus 64 (`47c22697`), 63 (`71860308`), 7 (`6c7455df`) |
| VMM range/chunk API | pen already has `engine/src/core/vmm.cpp:155-300` and `engine/include/strata/core/vmm.hpp`; add `core/vmm.cpp` to the HIP object include/deps | 1 CMake hunk, 3 dependency paths (`dd3ff7d9` adds `hip/CMakeLists.txt:107-109`) |
| VRAM guard (only if coexistence behavior is wanted) | new `781d7d55:engine/include/strata/platform/vram_guard.hpp` (186), `781d7d55:engine/include/strata/platform/vram_guard_driver.hpp` (83), `781d7d55:engine/src/platform/vram_guard.cpp` (368) | ~637 new lines |
| Linux link line (only if the port will be built on Linux) | `engine/src/inkling2/hip/CMakeLists.txt` | 1 line (`ec28264f`, `:135`) |

Total: **~1,100 lines for the minimal K/V + expert pool (no guard, no prompt multipass)** or
**~1,900 lines for the whole group** (guard + prompt multipass + log), plus the pre-size
reconciliation described in (a). This is not a small env-arm patch.

Two mandatory reconciliation edits if it is ever attempted:

1. `presize_kv()` early-return when VMM is on (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp:2579-2595`);
   `try_presize()`/`grow_pool()` must not run on a VMM pool (`:423-438`, `:321-415`).
2. Replace the all-resident graph/fast-path tests (`:6177`, `:7178`, `:7257`, `:7325`,
   `:7371`) with upstream's `layer_all_gpu_ || elastic_stageable(...)` / `lgpu` form
   (`dd3ff7d9:8167`, `:8384`), and add the reset/free trim hooks (`:2634-2656` →
   `dd3ff7d9:3167,3195`).

**PC-side adoption gate (in order):**

1. Start the PC engine with `STRATA_INK_ELASTIC_EXPERTS=1 STRATA_INK_KV_VMM=1` and the normal
   128K pre-size/launch environment; grep stderr for the four lines in (b). If the off line
   appears, stop: blocked on this PC.
2. If active, run a fixed 64-token greedy prompt and compare ids with the baseline. The
   elastic expert path is intended to be bit-identical when the exact lane is used
   (`781d7d55:docs/INKLING_KV.md:57`; `dd3ff7d9:15280-15291`), but the host-copy path is explicitly
   **not** bit-identical (`dd3ff7d9:14924` warning and docs `:57-58`). Reject if that warning appears.
3. Run the 128K bench A/B. The pass condition is not a speed win (see (d)); it is
   "no regression and no graph rebuild". This is the adoption gate.
4. If the guard is included, open a second GPU-heavy program and check for
   `VRAM pressure ... went back to the OS` / `memory is free again ... back on the card`
   (`47c22697`, backend `:15061-15069`) without WDDM paging or a decode failure.
5. Re-check `781d7d55:docs/INKLING_KV.md:66`'s AMD caveat: if the PC log is active but upstream still
   lists AMD as "earlier behaviour", the port is running an unclaimed configuration and the
   risk is pen's, not upstream's.

### d. What does elastic actually buy pen? (confirm/refute "0 tok/s class")

**Confirm: 0 tok/s class for pen's daily configuration, and plausibly a tiny regression.**

- Upstream's own measurements are deep-context rescues where 0.2.24 spilled K/V to host RAM
  or stopped short: RTX 4060 Ti 16 GB 200K deep 8.3 → 27.0 tok/s; RTX 5070 12 GB 128K deep
  8.1 → 42.7; 262K deep 4.1 → 27.8; "short contexts are unchanged"
  (`781d7d55:docs/INKLING_KV.md:59-60`). The gain is not kernel throughput; it is replacing host-mapped
  K/V with card memory by evicting experts.
- For the full 128K pre-size the fork verified, pen already removes the trigger: the pools
  are pre-sized at slot allocation to the max page count
  (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp:2579-2611`; README `:74-88`), so the
  global pools neither realloc nor spill during the session, and `pool_gen` does not move
  after the first allocation (`:423-438`). The fork's own comment states the pre-size exists
  precisely so "the decode graph ... is not re-created at 1K, 2K, ... 128K" (`:2536-2537`).
  With nothing to grow, the elastic K/V never asks for a chunk and the expert pool never
  sheds in normal operation.
- If the daily launch really uses the app-host default `STRATA_INK_KV_PRESIZE_MAX_CTX=32768`
  (`app/host/server/control-runtime.mjs:85,101`) rather than a full 128K pre-size, the
  analysis changes at the margin: beyond 32K the pool would grow and elastic could avoid the
  copy/recapture. But that is a *different* configuration from the brief's "pools
  pre-allocated to max pages"; the exact PC env is **unconfirmed**. If pen actually runs 32K
  pre-size by default, the honest statement is "0 tok/s at ≤32K; unknown at >32K, but the
  fork already verified 128K full pre-size and chose it for the daily context".
- The code adds work even when idle: the heat tracker records routed picks
  (`781d7d55:engine/src/inkling2/ink_elastic_sec4.hpp:74-108`), the guard polls once per batch when active
  (`47c22697`, backend `:7915`), and the stage-plan/copy kernels add launches only when an
  expert is cold (`dd3ff7d9:15285-15291`). At best neutral; no hot-kernel improvement is in
  the diff.
- The real benefit is **coexistence / robustness**, not speed: under external VRAM pressure
  the guard can shed experts instead of letting WDDM page the whole process (the docs say the
  guard sees other programs' memory on Windows: `781d7d55:docs/INKLING_KV.md:63-65`), and when a
  pre-size fails the elastic path can grow without the 3× copy peak. That is a stability
  feature for a 16 GB card, not a tok/s feature.

**Verdict (d):** the survey's "0 tok/s class — VRAM elasticity/coexistence" is correct. There
is no decode/prefill speed case for pen's verified 128K pre-sized all-resident setup.

**Per-commit verdicts for this group:**

- `dd3ff7d9` — **not-applicable** to pen's pre-sized, all-resident design, and 0 tok/s class.
  The code is portable in principle but requires the pre-size/graph/eligibility reconciliation
  in (a). Runtime caveat: gfx1101/WDDM VMM support is unconfirmed (b); if the PC log says the
  path is off, the practical verdict is blocked-Windows.
- `47c22697` — **not-applicable**: it only drives the elastic pool added by `dd3ff7d9`; no
  independent speed value, and it is the commit that creates the `VramGuard::report_applied`
  link dependency fixed by `ec28264f`.
- `71860308` — **not-applicable**: prompt-batch cold-expert multipass only exists if experts
  can leave the card; dependent on `dd3ff7d9`.
- `6c7455df` — **not-applicable** as a standalone port (log-only). It is useful as the PC
  diagnostic line, not as a change.

---

## 2. `ec28264f` — Inkling HIP link fix

**What it fixes.** `ec28264f` (2026-12-03, +1) adds
`target_link_libraries(strata_inkling_hip PUBLIC strata_inkling_core)` at
`781d7d55:engine/src/inkling2/hip/CMakeLists.txt:135`. The commit message says
`vram_guard.cpp` is compiled into `strata_inkling_core`; the HIP backend added a call to
`VramGuard::report_applied` in `47c22697`, the static library was not linked, and GNU ld read
`core` before `hip` on the link line, so the Linux HIP build of `strata-inkling` failed with
an undefined reference. MSVC never showed it because it does not care about archive order.

**Does the issue exist in pen's tree?**

No:

- The failing symbol is absent. `grep -rn "report_applied"` over pen's `engine/` returns
  nothing, and pen has no `VramGuard` / `vram_guard.cpp` at all
  (`engine/include/strata/platform/vram_guard.hpp` and `engine/src/platform/vram_guard.cpp`
  do not exist in pen).
- Pen has the **same risky link order** as the pre-fix upstream tree, not the fixed one:
  `engine/src/inkling2/CMakeLists.txt:178-181` creates `strata-inkling` and links
  `strata_inkling_core`; `:241-242` then adds the HIP subdirectory; `hip/CMakeLists.txt:111,131`
  builds `strata_inkling_hip` and links it into `strata-inkling`. That is core before hip, the
  order that broke upstream's GNU ld. Pen does not fail only because there is no symbol from
  `hip` into `core` to resolve. A future port of `47c22697` would introduce exactly that
  reference and would need this one-line fix on Linux.
- Pen's equivalent WDDM budget check is inline in the HIP backend using DXGI
  (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp:1453-1484`), not `VramGuard`, so it does
  not create the dependency.

**Windows relevance:** none. The failure is a Linux/GNU-ld archive-order issue; MSVC does not
care about link order (commit message, `ec28264f`). Pen's Windows build is unaffected both
because the symbol is absent and because MSVC would not report it.

**Verdict: not-applicable (trigger absent), Windows unaffected.** It becomes relevant only *after* a port of
`47c22697` that introduces `VramGuard::report_applied`; a future port should apply this one
line at the same time, but it is not an independent intake item.

---

## 3. Other upstream commits touching `engine/src/inkling2/hip/**`

Query used: `git log --oneline --name-only 4560d037..781d7d55 -- engine/src/inkling2`,
filtered to paths under `hip/` (31 non-merge commits). The named four are above; the other 27
are listed here with one-line verdicts. For the R9700 rows, the changed code is either in
`ink_hip_r9700_*.hpp` or inside the opt-in `r9700_`/`r9700_v2()` paths
(`781d7d55`, backend `:1042-1047`: "Opt-in ... R9700 32GB (gfx1201) ... STRICTLY OFF by
default"), so it does not run on gfx1101.

| Commit | Date | Subject (abridged) | Verdict / relevance |
|---|---|---|---|
| `6c7455df` | 12-02 | one log line says why elastic K/V + expert pool are off | **not-applicable alone**; part of the elastic group, valuable only as the PC diagnostic (`:2630-2637`). |
| `cb6470cb` | 12-01 | print expert codec class counts at start-up | **already-have**: pen has the identical block at `ink_hip_backend.hip.cpp:2013-2017`. |
| `4ce01c3f` | 12-01 | `--kv auto` final rule (NVIDIA FP8; AMD/Mac/Intel FP16) | **not-applicable/informational**: cross-backend KV policy, no kernel change; pen 0.1.70 has its own auto path (`:2038-2058`); no gfx1101 perf case. |
| `ff17a139` | 12-01 | `--kv auto` FP8 on every card | **superseded by `4ce01c3f`**; not a separate intake. |
| `939410fb` | 12-01 | R9700 default prefill chunk 8192/2048/512 | **not-applicable** — gfx1201 config only (`r9700_` block). |
| `7f7055c9` | 12-01 | R9700 default batched drafter step / candidate rows | **not-applicable** — gfx1201 config only. |
| `ccefbe96` | 12-01 | R9700 candidate rows above 4 slots | **not-applicable** — gfx1201 config only. |
| `3d066819` | 11-30 | R9700 candidate rows off, memory-safe chunk rule | **not-applicable** — gfx1201 config only. |
| `1ec1a412` | 11-30 | R9700 cfg header comment | **not-applicable** — comment only. |
| `63cf9f9f` | 11-30 | Revert "R9700 fast set: 128-CTA MoE default" | **not-applicable** — revert of gfx1201-only change. |
| `8066cec0` | 11-30 | R9700 default gives 0.2.23 tokens with DFlash 2 | **not-applicable** — gfx1201 config only. |
| `63e83c76` | 11-30 | R9700 fast set: 128-CTA MoE default | **not-applicable** — gfx1201-only; reverted by `63cf9f9f`. |
| `318ff6b8` | 11-30 | R9700 default = 0.2.23; fast set opt-in | **not-applicable** — gfx1201 config only. |
| `24691f9e` | 11-30 | R9700 spill fix + cfg header | **not-applicable** — gfx1201 kernels. |
| `7805d0a2` | 11-30 | R9700 FAST keeps OS reserve at `--parallel>=16` | **not-applicable** — gfx1201 config. |
| `556bbf93` | 11-30 | R9700 cfg header accuracy | **not-applicable** — comment only. |
| `c3b13a05` | 11-30 | R9700 FAST 2048-token cap / scratch retry | **not-applicable** — gfx1201 config. |
| `640131c4` | 11-30 | R9700 sampling uses exact full-vocab rows | **not-applicable** — gfx1201 path. |
| `e67e74f5` | 11-30 | R9700 FAST multi-slot prompt garbage fix | **not-applicable** — gfx1201 path. |
| `2ed18660` | 11-30 | R9700 batch_token_cap bypass | **not-applicable** — gfx1201 config. |
| `79c7bbb4` | 11-30 | R9700 EXACT never uses fixed SWA ring | **not-applicable** — gfx1201 config. |
| `15955de8` | 11-28 | R9700 SQ-20 Q8 trunk / GQA4 / hybrid MoE / C64 | **not-applicable** — gfx1201 kernels. |
| `92a0bf60` | 11-28 | R9700 gfx1201 DFlash 2 / C64 batch hooks | **not-applicable** — gfx1201 kernels. |
| `8b0a7f4c` | 11-25 | `STRATA_INK_MAX_PREFILL_CHUNK` + dispatch log | **already-have**: pen ports it at `ink_hip_backend.hip.cpp:910-915` (commit `5b36653a9`). |
| `f039a851` | 11-25 | FP8 K/V decode with RDNA4 hardware converts | **not-applicable**: the added paths are `#if defined(__gfx1200__) || defined(__gfx1201__)` only; gfx1101 uses the existing bit-decode fallback. |
| `b2fb693b` | 11-24 | tiled ViT full attention | **already-have**: pen ports it at `ink_hip_backend.hip.cpp:5165` (commit `65f0fdd1c`). |
| `252324e3` | 11-24 | 8-wave grouped-MoE kernels for small prefill | **already-have**: pen includes `ink_hip_moe_topup.hip.h` (`:20`) and gates it at `:917-923,7540,7572` (commit `5b36653a9`). |

Cross-check on the survey's other upstream items: `2754fa02` (packed S8 trunk GEMM) is gfx12
only per the survey; it does not appear in the `engine/src/inkling2/hip/**` list above.
`523e9b4c` is Ling-engine only. `d5026839` (`--kv-prealloc` / CUDA virtual K/V) is the CUDA
lane, not the HIP elastic line (the HIP implementation is `dd3ff7d9`).

---

## 4. Addendum (2026-12-04) — 0.2.25 "fast mode" for Qwen IQ2_XS / IQ3_S on Intel Arc

Question: the 0.2.25 release notes say Qwen IQ2_XS and IQ3_S on Intel Arc / B-series now
start in fast mode (the DFlash2 draft layer, ~2× faster, long-answer wording can differ
run to run, exact mode = drafting Off; IQ3_S fast mode wants ~32 GB system RAM with a
setup warning below that). Where is it implemented, does it conflict with pen's fork,
and would a gfx1101 equivalent be settings-only?

**(1) Where implemented: app/Terminal-side Python only — no engine change.** The change
is commit `f875ea08` (2026-12-03, merge `05361524`), touching only `terminal/` files:

- `terminal/strata_control/drafting.py` — one constant flipped: `INTEL_PLAIN_BY_DEFAULT`
  `True` → `False`. The constant's own comment defines the scope: Intel Arc (the SYCL
  engine), **Qwen3.8-Flash-Next** IQ2_XS and IQ3_S packs, Windows only
  (`INTEL_PLAIN_PLATFORMS = ("win",)`). With it False, "Auto" drafting follows the
  engine's own rule on those packs again, which picks DFlash2 with `--spec 6`.
- `terminal/strata_cli/launch/adopt.py` — the plain mode survives as an install-time
  plan: a Windows Intel install with drafting Off is written with `--suffix-draft 0`
  (a 2-token window, no draft proposed).
- `terminal/setup.py` — the RAM warning: `INTEL_FAST_MIN_RAM_GB = 32`; setup warns
  (does not refuse) when an Intel IQ2_XS/IQ3_S install has < 32 GB, because the
  drafter keeps host RAM busy (QFN-B70 measurements: free RAM down to 6.2 GiB for
  IQ3_S, commit 44 GiB).
- The route itself was enabled earlier the same day by `677027ff`
  (`QWEN_SYCL_WINDOWS_SHIPPED = True` for Coder IQ1_M / IQ2_XS / IQ3_S).

So the gating to Intel Arc is: SYCL engine route + Windows + (qwen|coder family) +
(IQ2_XS|IQ3_S pack), evaluated in the Terminal's drafting plan — the engine binary is
not involved, and the same commit notes the honesty caveat pen's rules care about:
with these packs, speculative decode is **not bit-equal** to plain decode (near-tie
flips from token 56), which is exactly the release notes' "wording can differ".

**(2) Conflict with pen's fork: none.** Three reasons:

- It is the **Qwen** engine's Intel/SYCL route. Pen runs no Intel GPU and no SYCL;
  pen's AMD/HIP path never evaluates that constant (pen's 0.2.24 tree does not even
  contain `INTEL_PLAIN_BY_DEFAULT` — `grep` over pen's
  `terminal/strata_control/drafting.py` is empty).
- Pen's HIP **Inkling** already has the equivalent machinery engine-side and measured:
  the serve interface takes `--draft auto|dspark|off`
  (`engine/src/inkling2/ink_main.cpp:1118`, `--draft` family at `:1029-1039`), the
  DFlash2 draft layer is implemented in the HIP backend
  (`engine/src/inkling2/ink_dflash2_mix.h`), and the fork's own Stage-3 record
  measures DFlash 2 decode at **75.9 / 51.7 tok/s** (probe / chat) against the
  64.6 tok/s plain band (`docs/RX7800XT_STAGE3_PLAN.md:16`). Acceptance was
  separately found healthy on pen's setup (see §2 table, A3 row).
- The RAM warning's premise does not transfer either: the 32 GB figure is the
  Qwen-on-Arc host-RAM footprint (experts/drafter staged through system RAM);
  pen's Inkling is all-GPU-resident at 128K by design (§1).

**(3) A gfx1101 equivalent default-on drafting preset: settings-only, yes — but it is
a pen decision, not an intake item.** Upstream's change is itself just a default
flip in a Python constant plus install-plan text; the pen-side equivalent needs no
engine work either, because the Inkling engine already exposes drafting as a launch
choice (`--draft auto`, above). Making DFlash2 the default for pen's daily gfx1101
launch would be a launch-preset / app-host default change only. Two caveats keep it
out of this intake program: (i) it changes a **default**, which is pen-gated under
the fork's rules (upstream made it as an explicit owner decision, `f875ea08`); and
(ii) it trades exactness for speed — DFlash2 output is not bit-equal to plain decode
(the same near-tie caveat upstream documents for the Qwen packs), so pen's
correctness-first daily configuration should only flip after the PC A/B that the
fork's DSpark/KV brief already scopes. **Recorded as an optional A-stage for pen's
decision; not implemented here.**

---

## Assumptions and unconfirmed items

1. **Daily launch environment.** The brief says 128K daily with KV pre-sized to max pages.
   The fork's README says 128K pre-size is clean and 192K is the highest fully pre-sized
   context (`README.md:74-88`), but the desktop app host defaults
   `STRATA_INK_KV_PRESIZE_MAX_CTX=32768` (`app/host/server/control-runtime.mjs:85,101`), and
   the README says full 128K pre-size "trades expert-arena residency for KV capacity".
   The exact PC env and whether every expert stays resident at 128K are **unconfirmed**. The
   32K-default case is called out in §1(d); the main verdict is unchanged because the fork's
   design is pre-sizing, not lazy growth.
2. **Windows/WDDM VMM capability on gfx1101.** Not testable here. The source has no Windows
   refusal, but upstream's docs claim the expert pool only on NVIDIA and say AMD keeps its
   earlier behaviour (`781d7d55:docs/INKLING_KV.md:54,66`). The first PC check is the `6c7455df` log
   line; do not assume the Qwen `STRATA_EC_NO_VMM` refusal applies.
3. **All-resident at 128K.** The brief states it; the arena planner can drop experts to
   RAM/SSD if the contiguous `hipMalloc` does not fit (`ink_hip_backend.hip.cpp:1741-1765`).
   If the daily 128K pre-size leaves any layer short, the elastic expert pool would not
   engage (`dd3ff7d9:2192-2196`).
4. **Upstream clone write workaround.** Read-only mount means blobs were fetched into a
   workspace object cache, not into the clone. No refs, config, worktree or objects of the
   upstream clone were changed.
5. **No tests/builds.** This stage explicitly has no HIP toolchain; no parity, KLD, or A/B
   was run. Nothing in this report should be read as a measured PC result.
