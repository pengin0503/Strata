# kvq Stage 1 — exact tier in pinned host RAM + prefill layer streaming

Branch `ink-opt/twotier-kv`, base `f0e45b0b` (programme brief as amended
2026-12-04 09:38). Stage 0 (`04819239`) is treated as landed.

**Status: code complete, compile/runtime verification PENDING ON THE PC.**
No engine target was built or run on this VM (the brief forbids it and the VM
has no GPU and no model pack). Every number below is either a VM-side host unit
result (labelled) or part of the PC protocol (labelled **NOT MEASURED HERE**).
Nothing was committed or pushed.

---

## 1. Step 1.1 — code survey (design basis)

### (a) Global KV write at prefill and read at decode

Inkling-2 Mini has 48 visits = 40 SWA + 8 global; each visit has its own pool
(`engine/src/inkling2/ink_manifest.h:96-162`, `visit_kv_slot`). A page is 64
tokens, `kv_dim = n_kv * head_dim = 8 * 128 = 1024`
(`engine/src/inkling2/ink_batch.h:14`, `206-230`).

- **Prefill write (FP8 path, the one this stage targets):**
  `k3_kv_paged_store<true>` in
  `engine/src/inkling2/hip/ink_hip_backend.hip.cpp:7421` (and the halo/global
  variant at `7333`). It quantises each row to E4M3 with one `float` scale
  (`k_pool`, `v_pool`, `k_scales`, `v_scales`), addressing the pool through the
  visit's page table: `phys = page_table[slot * max_pages + pos/64]`,
  `tok_base = phys*64 + pos%64` (`ink_hip_ops.hip.h:1578-1648`).
- **Decode read:** the one-token split-KV kernels
  `launch_flash_splitkv_1tok<true,8>` / `<true,4>` at
  `ink_hip_backend.hip.cpp:7520-7525`, and `k3_flash_swa_gqa_splitkv<true>` /
  `k3_flash_swa_gqa<true>` at `7557` / `7571` for larger B. Every read goes
  through the same page table and pool pointers. Stage 1 does not change this
  path.

### (b) Paged pool API and pre-sizing call sites

`struct VisitKvPool` at `ink_hip_backend.hip.cpp:240-474` is the paged pool:
host page table `h_pt`, device page table `d_pt`, `k_pool` / `v_pool` /
`k_scales` / `v_scales`, `ensure_page`, `sync_pt`, `grow_pool`, `try_presize`,
and `allocated_bytes`.

Pre-sizing is `presize_kv` (`2588`) + `presize_pool_group` (`2559`), called once
at the first `alloc_slot` (`3019-3021`). Gate OFF keeps that code byte-for-byte.
Under the gate, the global pools reserve only `kKvqGlobalPresizeCapPages = 128`
pages (one 8,192-row reference chunk) instead of the whole context; SWA
pre-sizing is unchanged.

### (c) Pinned spill fallback in `ink_hip_backend.hip.cpp`

`VisitKvPool::grow_pool` (`322-416`) already tries VRAM, then falls back to
`hipHostMalloc`-backed mapped KV (`alloc_gpu_buffer(..., use_host_mapped=true)`),
with the log line “spilled to host-mapped pinned KV” (`378-380`). The buffers
stay at the same device pointers, so no kernel changes are needed. Stage 1
reuses this allocation primitive (`hipHostMallocMapped` +
`hipHostGetDevicePointer`) for the store, but **not** the `host_offload` pool
path itself: the store is a separate, chunked, host-authoritative tier.

### (d) Does prefill FA materialise an attention mask?

**No.** `k3_flash_swa_gqa_prefill_wmma` computes the causal/SWA mask in
registers from positions:
`k_begin = max(0, q_min_pos - swa_window + 1)` (`ink_hip_ops.hip.h:2610-2613`),
`blk_full_causal = (kb + BK - 1 <= q_min_pos) && ...` (`2678`), and
`if (gm < M && kp <= qp && (swa_window <= 0 || dist < swa_window))` (`2698`).
No `[M, N]` mask tensor is built. Per the brief, Step 1.3 therefore changes no
mask code; the exact causal logic is untouched.

### (e) Expert arena size and its interaction with global KV pre-sizing

`plan_expert_vram_budget` (`engine/src/inkling2/ink_batch.h:198-202`) subtracts
the runtime reserve, the already-resident weights, the per-slot KV estimate
(`kv_est`) and the batch scratch from the card. `kv_est` is built from
`estimate_slot_bytes(min(max_ctx,4096), ...)` at
`ink_hip_backend.hip.cpp:1424-1429`, then the arena is allocated during
`init` (before any request). `presize_kv` runs later, at the first `alloc_slot`.
So pre-sizing does not literally resize an already-created arena; it consumes
the free VRAM at long context, and lazy `grow_pool` then spills the global KV to
host-mapped memory. The collapse hypothesis is therefore about **free VRAM /
spill**, not about re-sizing the arena after the fact. Stage 1 tests it by
keeping the exact global history in pinned RAM during prefill and never
allocating its full-context VRAM pages until the prompt-end hydration.

Rejected alternative: change `kv_est` to exclude global KV under the gate. That
would hand more VRAM to the arena but make the prompt-end hydration spill on a
16 GB card, changing the decode memory tier for no Stage 1 gate. It is left as
a PC A/B decision, not silently enabled.

---

## 2. Step 1.2 — chunked pinned host store

New host-only module: `engine/src/inkling2/ink_kvq_store.h`.

- Gate: `STRATA_INK_KVQ=1` **and** `STRATA_INK_KVQ_STAGE>=1` (both required;
  `0`, empty, unset or a non-numeric stage is OFF). With the gate OFF the
  backend constructs no store, allocates no pinned byte, issues no copy and
  prints no line from this module.
- Chunk = `kChunkRows = 8192` positions of one global visit. The page table is
  `(visit, chunk) -> pinned allocation` (`std::vector<std::vector<Chunk>>`),
  with `chunk_at`, `to_chunk_idx`, `to_row_in_chunk`, `reserve_rows`,
  `has_rows`, `pinned_bytes`, `chunk_count`.
- On-demand allocation: `reserve_rows(visit, prompt_len)` is the only
  allocating call. The backend calls it from `hint_prompt_len` (before prefill,
  on the request thread, never on the decode thread). The store also refuses to
  allocate while `set_alloc_locked(true)` is set, so the rule is enforced by
  construction; the unit test covers it.
- Fail closed: an allocation failure makes the store sticky-failed, logs once
  and sets `kvq_stage1_ = false`; the session continues on the exact fp8 path.
- Layout (one chunk, 64-byte-aligned planes inside one pinned block):

```
K codes   [8192][1024]  8-bit codes          (the engine's E4M3 byte)
V codes   [8192][1024]  8-bit codes
K scale   [8192]        f32, one per row
V scale   [8192]        f32, one per row
```

Row bytes = 1024 + 1024 + 4 + 4 = **2,056 B/visit/token**; 8 global visits =
**16,448 B/token**, the incumbent fp8 cost. Field order matches
`tools/kvq-codec-eval/CAPTURE_FORMAT.md` `REC_ROW` (k_raw, v_raw, k_scale,
v_scale); the only difference is that the store keeps the codes as chunk planes
instead of per-row records. Stage 2's codec fit can consume the same rows.

### Q8 interpretation (recorded deviation)

The programme brief budgets 2,048 B/visit/token for “Q8”. Stage 1 stores the
incumbent 8-bit codes **plus their exact FP32 scale** (2,056 B). A scale-free
re-quantisation would change the values and break the hard Stage 1 parity gate
(the gate-ON compute would no longer be byte-identical to gate-OFF). The
programme's 2,048 B figure counts the two code planes only; the exact scale is
required. A true int8 Q8 re-quantisation of the global tier is a Stage 2 change
with its own parity/A-B measurement, not a silent Stage 1 change.

---

## 3. Step 1.3 — prefill streaming + pre-sizing replacement

### Gate-ON prefill

The backend keeps one shared device scratch for **one global visit's whole exact
history** (`pages*64` rows; 64.3 MiB at 32K, 257 MiB at 128K, 324 MiB at 153K,
514 MiB at 256K) plus an identity page table. It is allocated once at `init`,
before the expert arena is sized, and is counted by `vram_used_bytes()`.

For a contiguous single-slot prefill batch with `B >= 64`:

1. `kvq_stream_history_to_scratch(visit, base_pos)` copies the visit's exact
   rows `[0, base_pos)` from pinned RAM to the scratch on a dedicated
   non-blocking copy stream (host-to-device, pinned source). The first global
   visit's copy is issued before the prelude and overlaps the early SWA visits;
   the copy for visit `g+1` is issued after visit `g`'s attention and overlaps
   visit `g`'s O-proj / ShortConv / MoE.
2. A synthetic `VisitKvPool` view aliases the scratch and the identity page
   table. `k3_kv_paged_store<true>` writes the new rows `[base_pos,
   base_pos+B)` straight into the scratch, and the unchanged prefill FA kernel
   reads the whole sequence through the identity page table. No new attention
   kernel is introduced: the same kernel, same template, same inputs, same
   arithmetic; only the addresses move.
3. After attention (an event on the compute stream), the same bytes are copied
   back to the pinned store on the copy stream. The next global visit waits on
   a ready event that covers both that D2H and its own history H2D, so the next
   store cannot overwrite rows the D2H is still reading.
4. The global VRAM pools are not touched by this path: `ensure_page` and
   `sync_pt` are skipped for the 8 global visits on a fast batch. This is the
   allocation that used to consume free VRAM at long context.

Smaller or non-contiguous batches fall back to the current pool write path for
that batch, mirror their rows into the store afterwards, and hydrate the pool
from the store before the batch if earlier fast chunks left history only in
RAM. This keeps the two paths mixable and keeps decode exact.

### Presizing

Under the gate, `presize_kv` reserves `min(context_pages, 128)` pages per global
visit (8,192 rows = one chunk) instead of the whole context. SWA pre-sizing and
the gate-OFF path are unchanged. The full global pools are materialised only at
prompt-end hydration, i.e. after the prefill the Stage 1 gate measures.

### Mask

Step 1.1(d) found no materialised prefill mask; no mask code was added.

---

## 4. Decode semantics under the gate — stated loudly

**Gate-ON decode executes the current VRAM fp8 decode path, unchanged.**
At prompt end the store is copied back into the global VRAM pools
(`kvq_hydrate_slot`) and `kvq_hydrated_` is set; from the first decode step the
engine reads the same pool rows through the same page table with the same
kernels. The gate does not change decode arithmetic, decode kernel selection,
slot/position layout, or the maximum decodable context.

What gate-ON changes at decode time:

- **Timing/memory tier only.** The global pool is filled at prompt end by
  hydration instead of incrementally during prefill. If the pool does not fit in
  VRAM at very long context, the existing `grow_pool` spill to host-mapped
  pinned memory still applies, exactly as gate-OFF. So at ~153K the Stage 1
  decode may be as slow as the gate-OFF collapsed baseline; Stage 1 does not
  claim to fix decode. It must not be worse in *output* or *context ceiling*.
- **No context ceiling reduction.** `pages = ceil(max_ctx/64)` is the same for
  the pool, the store and the identity table. If scratch allocation fails, the
  gate turns itself OFF at init and the engine runs the full gate-OFF path.
- **No output change.** See the parity walk in §5.

If a caller reaches a decode batch before the prompt-end hook, the backend
hydrates on the spot and logs one line rather than reading an un-hydrated pool.
If hydration cannot complete, the request errors; it never returns different
values.

---

## 5. Step 1.4 — parity by construction

Data flow, gate-OFF vs gate-ON, for one global visit `g` and prefill chunk
`[base_pos, base_pos+B)`:

1. **K/V row production.** Both paths run the same `k2_qrkv_norm_clip_fused`
   and `k3_kv_paged_store<true>` with the same `k_cv` / `v_cv` floats. The store
   kernel's quantisation (`amax`, `amax/448`, `f32_to_e4m3fn`) and its scale
   write do not depend on the destination address. Gate-OFF writes the row to
   `k_pool[phys*64+off]`; gate-ON writes the same row to `scratch[pos]`.
   Byte-for-byte identical row content.
2. **Prefill attention.** The same `k3_flash_swa_gqa_prefill_wmma<true>` kernel
   is launched with the same Q, gate, rel_bias, sinks, `base_pos`, `M`, and the
   same logical rows. Gate-OFF finds row `pos` through
   `pt[slot*max_pages + pos/64]` in the pool; gate-ON finds it through the
   identity table at `scratch[pos]`. The kernel's address calculation is linear
   and its reduction order is fixed; no arithmetic term depends on the physical
   page or the pointer value. The causal/SWA mask is derived from `kp`/`qp`
   (`ink_hip_ops.hip.h:2686-2706`) and is identical.
3. **History.** Gate-ON's history rows are the bytes copied D2H from the same
   store kernel output on earlier chunks (or mirrored from the same pool rows on
   fallback batches). Gate-ON does not re-quantise, rescale or round them.
4. **Logits / hidden state.** The rest of the layer (O-proj, ShortConv, MoE,
   final norm, unembed) is untouched and sees the same attention output.

Therefore gate-ON prefill output is bit-identical to gate-OFF **provided** the
same prefill kernel branch is selected. That is why the gate refuses
`r9700_`, `halo_`, `prompt780_`, non-fp8 KV, `parallel > 1`, or an unexpected
geometry at init; on those paths the 3-head/halo/R9700 kernels could differ and
are not covered by this stage's argument.

Places where parity rests on an assumption that was **not** statically
verified here (PC verification items, not asserted):

- That `hipMemcpyAsync` of the E4M3 code/scale planes is bit-preserving on the
  target driver (it is a byte copy; no conversion in the API).
- That the prompt-end hydration fully precedes the first decode launch. The
  code synchronises both streams before marking the slot hydrated, but this was
  not run.
- That the prefill chunk schedule always produces a `B >= 64` contiguous batch
  for the bulk of a long prompt, so the fallback path (which hydrates) is rare.
  If it is not rare, output is still exact but the Stage 1 prefill win shrinks;
  the PC protocol measures it.
- That a request writes its store prefix in order. The backend tracks the
  number of rows written by the current request; a restored checkpoint, a
  prefix-reuse start (`pos > 0` with no rows written) disables the gate for that
  request, and a gap/replay after rows were diverted stops the request rather
  than streaming stale bytes.

---

## 6. Files changed

| File | Change |
| --- | --- |
| `engine/src/inkling2/ink_kvq_store.h` | **new** host store: gate, chunk/page table, pinned allocator seam, layout |
| `engine/src/inkling2/hip/ink_hip_backend.hip.cpp` | gate decision at init, scratch + identity table, store wiring, streamed prefill view, D2H/mirror/hydration, presize cap, fail-closed paths |
| `tools/kvq-store-test/{Makefile,test_store.cpp,test-output.txt}` | **new** standalone host unit test and its output |
| `docs/research/kvq-stage1-results.md` | this file |
| `PROGRESS.md`, `SUMMARY.md` | Stage 1 sections appended (Stage 0 kept) |

The wiring is in the HIP backend only; the CPU, Metal and SYCL backends are
unchanged and ignore the gate. No existing test, assertion, linter rule, gate
or CI configuration was changed, weakened, skipped or removed. No test count was reduced. The engine was not
built or run on this VM, per the brief.

---

## 7. VM-side checks actually run

**Host store unit test** (`tools/kvq-store-test`, system `g++`, no engine, no
GPU):

```
$ make -C tools/kvq-store-test
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I../../engine/src/inkling2 test_store.cpp -o build/kvq-store-test
./build/kvq-store-test | tee test-output.txt
kvq-store-test: all checks passed
```

The test covers gate parsing (`STRATA_INK_KVQ` × `STRATA_INK_KVQ_STAGE`),
2,056 B/row and 16,448 B/token over 8 visits, chunk allocation at 8,192-row
boundaries, idempotent growth, independent visits, plane alignment and
round-trip, the decode-thread allocation refusal, sticky allocation failure, and
bounds. Output is in `tools/kvq-store-test/test-output.txt`.

**Static checks:** `git diff --check` clean; the patch is generated with
`git diff --binary` and applied to a clean worktree at `f0e45b0b` with
`git apply --check` (see PROGRESS). The HIP integration was reviewed by code
inspection only; **it has not been compiled**.

**Not run, by design:** any engine build, any server, any capture, any timing.
The VM has no GPU and no model pack.

---

## 8. PC measurement protocol — NOT MEASURED HERE

Prerequisites: build the normal HIP engine from this patch on the PC
(`--kv fp8`, the default), one Inkling-2 Mini pack, one model per run. Keep the
gate fully OFF for the baseline run and fully ON for the test run; change no
other flag. The gate requires `parallel == 1`, fp8 KV, default (non-R9700 /
non-Strix-Halo) attention, and context ≤ 256K; the engine logs one line and
stays OFF otherwise.

```
# OFF
env -u STRATA_INK_KVQ -u STRATA_INK_KVQ_STAGE ./strata ... --kv fp8 --ctx 131072 --chunk 2048
# ON
STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=1 ./strata ... --kv fp8 --ctx 131072 --chunk 2048
```

Use `--chunk 2048` for both runs: the streaming bandwidth model in the survey
assumes a 2,048-token ubatch. Record the raw logs next to this file.

### (i) Greedy parity probe set, ON vs OFF — must be exact

- Greedy, temperature 0, fixed seed irrelevant.
- At 8K, 32K, 128K and 153K: at least 3 prompts (prose, code,
  needle/long-range), generate 128 tokens, and compare the **full token-id
  sequence** between ON and OFF.
- Logits: at 8K/32K compare the next-token fp32 logits at every step with the
  existing `--dump-ref` / `--kld-eval` path (the full dump at 32K is about
  26 GiB, so use the existing windowed/streaming mode if available). At
  128K/153K a full `n_tok × vocab` dump is about 105 GiB and is not feasible on
  a 32 GB machine; compare token sequences there and, if the engine can emit
  only the last-window logits, compare those too. If it cannot, record
  “logit parity not measured at 128K/153K” rather than claiming it.
- Pass: token sequences identical; where measured, max |Δlogit| = 0. Any
  nonzero delta fails the hard Stage 1 parity gate; capture the first differing
  position and the gate-ON/off logs.

### (ii) Prefill tok/s at 32K and 128K, ON vs OFF

- Cold prompt processing, same prompt, same pack; report tok/s from the
  engine's prompt timing, 3 runs each, median and all raw values.
- Adoption band (programme brief): regression ≤ 5% is adoptable; > 10% means
  the Stage 1 recommendation stays OFF. Record TTFT as well, because prompt-end
  hydration is inside TTFT.
- Report host RSS delta and the `[ink-kvq] … reserved … MiB` line so the pinned
  tier size is visible.

### (iii) At ~153K — the collapse-hypothesis test

- Prefill tok/s ON vs OFF.
- **Expert-arena MiB actually allocated** (the engine's own residency line or a
  `hipMemGetInfo`-based measurement at the end of `init`), ON vs OFF. The gate
  is expected to change free VRAM / spill, not the planner formula; report what
  actually happened.
- Global VRAM KV pages committed during prefill ON vs OFF (the
  `[ink-hip] Global KV pools …` line and the count of `ensure_page` growth), and
  whether the ON run avoided the “spilled to host-mapped pinned KV” line during
  prefill.
- Decode tok/s at 153K ON vs OFF is **diagnostic, not a Stage 1 gate**: Stage 1
  hydrates the pool and keeps the current decode path, so a collapse there is
  the known baseline, not a Stage 1 regression. It must not be worse in output
  or context ceiling.

### (iv) Peak VRAM and host RAM at 128K and 153K

- Peak VRAM: the engine's residency log plus `rocm-smi`/`hipMemGetInfo` before,
  at the end of prefill, and during decode.
- Host RAM: process RSS and the pinned store size (`pinned_bytes`); report both
  the 8×chunk store and the shared scratch (VRAM).
- Expected bookkeeping, to check against the measurement: store =
  ceil(ctx/8192) chunks × 8 visits × 16.06 MiB; scratch = ctx × 2,056 B
  (rounded to 64-token pages). These are arithmetic, not measurements.

### (v) Failure-path checks (cheap, on the PC)

- Set `STRATA_INK_KVQ=1` with `STRATA_INK_KVQ_STAGE=0`: verify no `[ink-kvq]`
  line and bit-identical output to the OFF run.
- Set `STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=1` with `--parallel 2`: verify one
  `[ink-kvq] Stage 1 requested but not used` line and the gate-OFF path.
- Force a pinned-store allocation failure (e.g. a low `RLIMIT_MEMLOCK` or a
  huge prompt) and verify one fail-closed line, no crash, and gate-OFF output.

---

## 9. Assumptions and limits

1. Stage 1 is single-sequence (`parallel == 1`). The store is per-visit, not
   per-slot; multi-slot would multiply pinned RAM and is deferred.
2. The gate covers the default FP8 paged path. R9700, Strix Halo and the
   3-head prompt kernel are refused, because their paths would need their own
   streaming/parity verification.
3. “Q8” is read as the incumbent 8-bit code + exact FP32 scale (2,056 B/visit/
   token). See §2.
4. The fast path requires contiguous single-slot prefill with `B >= 64`.
   Smaller/non-contiguous batches fall back and hydrate; they stay exact but
   lose the streaming benefit for that chunk.
5. Prompt-end hydration re-materialises the global pools for the unchanged
   decode path. Stage 1 therefore does **not** claim a decode speedup; Stage 2
   changes the decode tier.
6. The store retains its pinned chunks across requests on the same session
   (reserved idempotently, overwritten per prompt) and frees them in
   `cleanup`. This avoids per-request pinned alloc/free churn (WDDM).
7. Multimodal prompts or any prefill that runs past the hinted prompt length
   are out of this stage's fast path; the gate stops rather than stream stale
   rows (the text protocol is what is measured).
8. Engine compile and every runtime number on the PC are **NOT VERIFIED HERE**.

## Verdict

`VERDICT: STAGE1 CODE COMPLETE — PC COMPILE + PARITY/PREFILL PROTOCOL PENDING`
