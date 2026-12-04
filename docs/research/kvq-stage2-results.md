# kvq Stage 2 — K2V1 code residency + fused two-tier attention (synchronous)

Branch `ink-opt/twotier-kv`, base `5b177d98` (Stage 1 landed). Programme brief
`docs/AGY_BRIEF_TWOTIER_KV.md` as amended 2026-12-04 09:38: the KLD bands are
**adoption criteria for the final PC A/B session**, not preconditions for this
run.

**Status: code complete on the VM, compile/runtime verification PENDING ON THE
PC.** No engine target was built or run here (the brief forbids it; the VM has
no GPU and no model pack). Everything in §7 is a VM-side host result and is
labelled; everything in §8 is a PC protocol item and is labelled **NOT MEASURED
HERE**. Nothing was committed or pushed.

---

## 1. Step 2.1 — design survey

### (a) The current global-visit decode attention path (default gfx1101 HIP backend)

The default decode path is the one-token split-KV FlashDecoding pair in
`engine/src/inkling2/hip/ink_hip_ops.hip.h`, launched from `run_visit` in
`forward_batch` (`engine/src/inkling2/hip/ink_hip_backend.hip.cpp`):

- `k3_flash_splitkv_part<FP8_KV, KSPLITS>` (line 1955) or, for the 3:1 GQA
  model, `k3_flash_splitkv_part_gqa<FP8_KV, KSPLITS, G=3>` (line 2086) — one
  block per `(kv_head, token, split)`, 8 waves per block walking keys
  `sp_beg + wave, + 8, ...`, each lane owning 4 of the 128 head dims;
- `k3_flash_splitkv_reduce<KSPLITS>` (line 2388) — one 32-lane block per
  `(query head, token)` merging the `KSPLITS` partials in split order and
  applying `sigmoid(gate_attn)`;
- launcher `launch_flash_splitkv_1tok[_gqa]` (lines 2431 / 2446).

Call site: the `} else if (B <= 4 || exact_rows_) {` branch at
`ink_hip_backend.hip.cpp:8435`; on the default gfx1101 path `split8` is true
(`halo_ && halo_->cfg.splitkv8 && B == 1 && !is_swa`, line 8443) so B=1 global
rows use `KSPLITS=8` and the GQA kernel
`launch_flash_splitkv_1tok_gqa<true, 8, 3>`. Under the kvq gate `halo_` is null
(Stage 1 refuses it), so the Stage 2 fail-closed fallback uses `KSPLITS=4`
(`launch_flash_splitkv_1tok_gqa<true, 4, 3>`), the same kernel and arithmetic
contract.

Small-prefill / verify paths (`k3_flash_swa_gqa_splitkv`, `k3_flash_swa_gqa`)
and the WMMA prefill kernel `k3_flash_swa_gqa_prefill_wmma` are unchanged by
Stage 2; SWA visits never enter the Stage 2 path.

### (b) Where qacc / gacc are accumulated, and the exact statistics

The Stage 0 capture definition lives in `engine/src/inkling2/ink_kvq_dump.h`
`acc_stats()`: per `(visit, chunk)` it adds, for every token, the lower
triangle of `q_h q_h^T` per kv head (summed over the G query heads of the
group) into `qacc[kv_head][128][128]` in **double**, and
`sigmoid(gate[j])` into `gsum[q_dim]` in double, then flushes the chunk after
8,192 rows. The Stage 0 tool consumes `qacc` as the K metric and
`gsum/n` as `gbar` in `build_v_metric()`
(`tools/kvq-codec-eval/src/main.cpp:345-379`).

Stage 2 accumulates the same quantities on the device, in the same order, at
the same points:

| statistic | where | kernel | definition |
| --- | --- | --- | --- |
| `qacc` | after `k2_qrkv_norm_clip_fused` made Q final (post L2 clip), for every global visit, prefill **and** decode | `k_kvq_qacc` | per `(visit, kv_head, chunk)`: `sum_rows sum_{h in kv group} q_h q_h^T`, symmetric, double, rows ascending, one block per kv head, no atomics |
| `gacc` | after the gate projection (`gatea`, pre-sigmoid), same visits and points | `k_kvq_gacc` | per `(visit, chunk)`: `sum_rows sigmoid(gate[j])`, double, `j` over `q_dim = n_head*128` |
| K metric | fit time | host | `qacc` used raw (the tool's definition; `fit_cov`'s Cholesky ridge handles near-singularity) |
| V metric | fit time | `k_kvq_vmetric` | `b[d][c] = sum_{h in group} wo[d][h*128+c] * (gacc[h*128+c]/n_rows)`, `metric[c][c2] = sum_d b[d][c] b[d][c2]`, double; `+1e-6` diagonal as the tool does |

The only timing difference from the tool: the tool derives `qacc` from a CPU
capture of the whole prompt; the engine accumulates it in the live prefill and
decode. Both see every row of a chunk before that chunk can be fitted (fit
lag is two chunks), so the statistic is the same; the GPU reduction order is
the same row order, so a refit is reproducible. Approximations are listed in
§6.

### (c) KSPLITS on this branch: reuse, conflict, or supersede?

**This branch already has split-K for global attention and Stage 2 reuses its
contract rather than superseding it.** Evidence: `k3_flash_splitkv_part`
(`ink_hip_ops.hip.h:1955`), the GQA variant `k3_flash_splitkv_part_gqa`
(2086), the multi-row verify variant `_gqa_rows` (2228), `k3_flash_splitkv_reduce`
(2388), and the comment at 2496-2500 ("a B=1 global-attention row gets
KSPLITS=8 instead of 4"); the launchers at 2431/2446. The Stage 2 kernel set
keeps the same output contract — partials of 130 floats (o[128], max, sum) per
`(query head, split)` merged in fixed index order — but splits by **chunk**
instead of by equal token ranges, because the per-chunk inverse transform must
be applied per chunk. The merge kernel `k_kvq_merge` is a fixed-order extension
of `k3_flash_splitkv_reduce` (coarse chunk partials ascending, then the precise
partial). No KSPLITS buffer or kernel is modified, so the fp8 path and the
Stage 2 fallback are bit-identical to today.

### (d) How Stage 2 replaces Stage 1's prompt-end hydration

`kvq_finish_prefill()` (line 3009) keeps doing the Stage 1 work (mirror
fallback rows, drain the copy stream) and then, when `kvq_stage2_` is live,
calls `kvq2_prepare_decode()` (line 3586) instead of `kvq_hydrate_slot()`:

- the last eligible chunks are fitted (`kvq2_fit_due_chunks`), then **only** the
  exact tail rows `[fitted_rows, rows)` are copied from the pinned store into
  the global VRAM pools (`kvq2_hydrate_range`, tail ≤ 8,192 rows/visit);
- the resident exact buffer is initialised with the 4 pinned sinks per
  `(visit, kv_head)` and the resmap is rebuilt;
- the slot is marked two-tier-ready (`kvq2_ready_[slot]`) and
  `kvq_hydrated_[slot]` stays 0.

**STAGE=1 is unchanged**: `kvq_hydrate_slot()` still materialises every exact
global row and decode still runs the unchanged fp8 kernels. The same fallback
runs under STAGE≥2 when the prompt is shorter than two chunks, when any fit
step fails, or when `kvq2_prepare_decode` fails; in those cases the log line
says so and output is exact.

### (e) HIP graph capture interaction

`use_graph` is computed in `forward_batch` (line 7566). Stage 2 adds
`!kvq2_uncaptured` where `kvq2_uncaptured = kvq2_decode`, and `kvq2_decode`
is true only for a B=1, single-slot, non-prefill batch whose slot is
two-tier-ready. **The Stage 2 decode path cannot run inside the captured B=1
graph**: it does a candidate D2H, a host LRU decision, a second H2D of the
fetch plan and a synchronous gather per global visit, and graph capture cannot
contain host decisions or a mid-graph stream sync. So the kvq decode batch runs
**uncaptured** on the same env gate while gate-OFF (and every SWA-only or
non-kvq batch) keeps graph capture exactly as today; `use_graph` is only
cleared for that batch. Expected cost: the whole token's graph launch
amortisation is lost while kvq decode is active (per-kernel launch overhead for
the ~48 visits, not just the 8 global ones), plus the per-visit host round
trip. This is the item Stage 3 must revisit (graph segmentation around global
visits or a device-side planner); it is called out in §8 (iii) so the PC
measures it rather than assuming it is free.

---

## 2. Step 2.2 — statistic hooks

- Gate: `STRATA_INK_KVQ=1` **and** `STRATA_INK_KVQ_STAGE>=2` (the Stage 1 gate
  is also required because the exact store is the fit input). With the gate
  off, no buffer exists and no hook is reached: `kvq2_live` is false at the
  first `if`, so not even a buffer read happens.
- Both hooks are inside `run_visit`, after the final Q (post-clip) and the gate
  projection, for `!is_swa` only; they are launched for prefill and decode.
- The qacc/gacc rings have one slot per chunk of the 256K ceiling (32), so a
  chunk's statistic is never overwritten before it is fitted. Slots are zeroed
  when a prefill batch first enters a chunk; they are zeroed again on a new
  request.
- Cost: one 128-thread block per kv head for qacc (8 blocks/visit) and one
  256-thread block for gacc. Arithmetic only, no allocation, no copy, no
  synchronisation.

Definition deviations vs the tool: none in the sum; §6 lists the `exp` /
precision items.

---

## 3. Step 2.3 — chunk fit + code residency

### Choice: GPU covariance / V-metric / packing, host eigensolver

The reference runs "fit between prefill ubatches" with the table build on the
device (their eigensolver is latency-bound, ~10 ms/table on a 4090). This port
keeps the same structure but splits it where the work naturally lives:

- **device**: K covariance + mean from the exact rows (`k_kvq_kcov`), the V
  metric from `o_proj × gbar` (`k_kvq_vmetric`), and the encode + bit-pack of
  the chunk's codes into the VRAM residency (`k_kvq_pack`);
- **host**: the shared reference codec's `fit_cov` + `fit_bits`
  (`engine/src/inkling2/ink_kvq_codec.h`) on the 128×128 eigensystem, then
  `make_device_table` + upload.

Justification: the 128×128 symmetric eigenproblem is a serial latency problem
(that is why the reference's own `tql2/tred2` is the bottleneck), the rest is
bandwidth/bandwidth-like; this split also makes the PC A/B
"GPU fit vs reference fit" comparison meaningful, because the reference codec
runs on the PC unchanged and the device path is compared against it. The
divergence list is in §6.

### Residency layout and bytes/token (actual, arithmetic not measurement)

Per `(visit, kv_head, 8,192-row chunk)`, in one 64-byte-aligned VRAM block:

| plane | bytes/row/head | what |
| --- | --- | --- |
| K codes | 32 | 2 bit/dim × 128 dims, LSB-first per row |
| V codes | 16 | 1 bit/dim × 128 dims |
| **codes** | **48** | |

plus one f16 table per head: `fwd[128][128]` (encode) + `mt[128][128]`
(step-folded inverse) + `step[128]` + `mu[128]` + `bits[128]` = **66,432 B**,
two tables per `(visit, head, chunk)` (K and V).

Actual code-tier cost over the 8 global visits:

| item | B/token | note |
| --- | --- | --- |
| K+V codes | **3,072** | 8 visits × 8 heads × 48 B (the design target is ≈3.1 KiB) |
| f16 tables | 519.0 | 8 × 8 × 66,432 / 8,192 |
| resmap | 8.0 | 8,192 bits per (visit, head, chunk) |
| prepped queries | 6.0 | G=3 × 128 f16 per (visit, head, chunk) |
| coarse partials | 12.2 | G × 130 f32 per (visit, head, chunk) |
| **total growth** | **≈3,617** | vs 16,448 B/token for the incumbent fp8 global KV (0.50 GiB → 0.11 GiB at 32K, 2.01 → 0.44 GiB at 128K) |

Fixed buffers (not per-token): resident exact LRU = 8 visits × 8 heads × 4,096
slots × 272 B = **66.0 MiB**; exact tail in the existing global pools =
≤ 128.5 MiB (8 × 8,192 rows × 2,056 B) plus whatever decode appends until the
next prompt boundary; prep/candidate/partial scratch < 3 MiB per 8K-token
chunk. Pinned host additions: the Stage 1 exact store unchanged, plus a
96 KiB staging block for candidates and the fetch plan.

### Fit scheduling, tail, rollback

- Fit runs **only at prefill ubatch boundaries and at prompt end** (the
  reference's `fit_wait` point); never on the decode thread, never during
  decode. `chunk_fit_eligible(c, rows)` requires
  `(c+1)*8,192 + 8,192 <= rows`, i.e. the chunk is entirely outside the last
  8,192-row exact tail. Fitted rows are tracked per request.
- Every row beyond the fitted boundary — the tail chunk and every row appended
  during decode — stays exact in the VRAM fp8 pool; no code is served for it.
- Rollback/truncation: `kvq2_truncate(slot, rows)` moves the fitted boundary to
  `fitted_rows_for(rows)` and invalidates every chunk that is no longer
  entirely behind the tail (flags cleared, so no stale code is served); the
  next prefill-boundary fit refits from the exact store. Stage 2's B=1 scope
  has no rollback event, so the hook is exercised by the host unit test and is
  ready for Stage 4's speculative rejection.
- A failed fit (allocation, Cholesky, bit allocation not exactly 2/1 bit)
  logs one line and disables Stage 2 for the session; Stage 1 then hydrates
  the exact pools at prompt end. No partial code set is ever used.

---

## 4. Step 2.4 — fused two-tier decode attention (synchronous)

One global visit's decode (B=1) runs, per batch:

1. **prep** (`k_kvq_prep_q`): per `(chunk, kv head, query head)` compute
   `qt[c] = qscale * sum_i mt[i][c] q[i]`, `offset = 0.5 sum_c qt[c]`,
   `qmu = qscale * q·mu`. `qscale = 1/sqrt(128)` is folded here (the exact path
   scales Q instead; §6).
2. **candidates** (`k_kvq_candidates`): per `(chunk, kv head)` the top-quota
   rows by the max code-domain score over the group's G query heads, quota =
   `floor(1,024 / n_fitted_chunks)`, so the union is ≤ 1,024 candidates before
   LRU dedup (the reference's top-1,024). Per-thread top-4 over 32-row
   stripes + an in-block bitonic sort by (score desc, row asc); deterministic.
   The stripe design can miss a row when one stripe owns 5+ of the true top
   quota (expected < 1 row at the reference's sizes; reported as a margin, not
   a guarantee).
3. **host plan** (deterministic LRU, `ink_kvq_two_tier.h` `ResidentSet`): merge
   the per-chunk lists by (score desc, row asc), then admit in exactly that
   order into 4,096 slots per `(visit, kv_head)`; the first 4 rows are pinned
   sinks and are never evicted. The fetch list is "newly admitted row → slot".
   Every decision depends only on the candidate sets and the step number.
4. **synchronous fetch** (`k_kvq_gather_resident`): one launch per kv head
   copies the missing exact rows from the pinned store's mapped planes into the
   resident exact buffer and publishes the slot→row map; the per-chunk device
   pointer table is uploaded once at reserve.
5. **resmap** (`k_kvq_resmap_set`): clears and re-sets one bit per resident
   row per `(chunk, kv head)`; the OR is commutative so order cannot change it.
6. **coarse** (`k_kvq_coarse`, one block per `(chunk, kv head)`): 64 K-code rows
   per iteration dequantised to f16 (codes are exact in f16), WMMA f16
   `code_rows × qt` (the inverse transform is **not** applied per row), the
   resmap masks resident rows out, the rel bias and the chunk's
   `offset+qmu` are added, per-query online softmax and code-domain V
   accumulation (`acc += p*(code+0.5)`), and at the end **one inverse matvec
   per (chunk, query)** through the V table's `mt` plus `sum_p*mu`, written as
   one 130-float partial per `(chunk, kv head, query)`.
7. **precise** (`k_kvq_precise`, one block per `(visit, kv head)`, 8 waves):
   exact fp8 attention over the resident rows (slot order) and the exact tail
   `[fitted_rows, cur_pos]` from the VRAM pool; sinks initialise wave 0; the 8
   waves are merged in wave order into one 130-float partial per
   `(kv head, query)`.
8. **merge** (`k_kvq_merge`): fixed order — coarse chunks ascending, then the
   precise partial — LSE weights, normalise, apply `sigmoid(gate_attn)`, write
   the visit output.

Properties: no row is computed twice (resident rows are resmap-masked from the
coarse pass; tail rows are never fitted); no atomics in any ordering decision;
the only atomics are the resmap OR bits (commutative); the coarse merge order is
chunk index, so it cannot depend on timing. The load is one cuda-style
"wave per query" walk with GQA sharing: each exact row is read once per wave
set, and each code row is read once per visit.

**Synchronous selection** is deliberate: the candidate D2H + host LRU + gather
happen once per global visit per token, and the stream is synchronised for the
candidate copy (candidates: 32 KiB per visit; fetch plan ≤ 32 KiB). Expected
costs at 128K (arithmetic, not measurements): candidate D2H ≈ 8 × 32 KiB,
gather ≈ up to 1024 rows × 264 B × 8 heads = 2.2 MiB per visit worst case
(usually far less because the candidate sets overlap the resident set), and the
coarse/precise passes read ≈ 0.55 GiB of codes + tails per token instead of the
fp8 path's ≈ 2.0 GiB. Stage 3 replaces the synchronous plan with lookahead.

---

## 5. Step 2.5 — integration and graph capture

- Gate decision is made once at init (`kvq_enable` → `kvq2_enable`); Stage 2
  requires Stage 1 and refuses RDNA2/unknown (no f16 WMMA), non-Inkling
  geometry, a GQA ratio outside 1..4, and the already-refused Stage 1 cases
  (parallel > 1, R9700/Strix Halo/3-head prompt kernel, non-fp8, >256K).
- STAGE=1 keeps Stage 1 behaviour byte-for-byte: the Stage 2 code only runs
  when `kvq_stage2_`, which `stage2_gate()` controls.
- STAGE≥2: prefill is unchanged (Stage 1 streaming + statistics + boundary
  fits); prompt end replaces the full hydration with the tail hydration and the
  two-tier plan; decode uses the two-tier path for global visits at B=1 and the
  unchanged fp8 path for SWA visits and every other batch shape.
- OFF: no store, no buffer, no hook, no copy, no log line from Stage 1/2 code;
  the `use_graph` expression only gains a term that is constant false.
- Graph capture: see §1(e). Gate-OFF capture is untouched; the kvq decode batch
  is uncaptured by design.
- A batch shape Stage 2 does not serve (B≥2 verify rows, multi-slot) on a
  two-tier-ready slot first restores the fitted region exactly and stays on the
  exact fp8 path for the rest of that request (one log line). Stage 4 owns
  speculative verification; Stage 2 never reads a partially hydrated pool.
- Fail closed: any fit/prepare failure → one log line, Stage 1 hydration;
  any decode-time failure → `kvq2_fail_closed_decode` hydrates the fitted
  region from the store (the tail is already in the pool), marks the slot
  hydrated and re-runs the unchanged fp8 split-KV launch for that visit in the
  same call. In the very worst case the request returns an error; it never
  returns silently different values and never crashes.

---

## 6. Math equivalence with the Stage 0 tool, and every divergence

The Stage 0 tool now **compiles the engine's host codec**
(`tools/kvq-codec-eval/src/kvq_codec.h` includes
`engine/src/inkling2/ink_kvq_codec.h`), so the reference fit is one source and
cannot drift. The tool's recorded self-test reproduces bit-identically
(`tools/kvq-stage2-test/tool-equivalence-output.txt`).

Divergences of the **device** path from that reference, each with its reason
(no silent divergence):

1. **Eigensolver runs on the host, not in a GPU kernel.** Reason: 128×128
   symmetric eigenproblem is latency-bound and the reference's own solver is
   its bottleneck; the host codec is the PC A/B reference. Divergence is
   none — it *is* the reference arithmetic; only placement differs.
2. **K covariance / V metric accumulate on the device in a different reduction
   order than the CPU tool's `gram()`** (one block per kv head, rows ascending,
   `i<=j` double accumulation vs the tool's 256-row block partials summed per
   thread). Reason: the rows are in pinned host RAM and the GPU is the only
   place with the bandwidth to read them at fit time. Effect: last-bit
   difference in the moments; the PC A/B's "GPU fit vs reference fit" item
   measures the resulting code equality rate.
3. **f16 tables** (`fwd`, `mt`, `step`, `mu`) with `step` folded into `mt`, vs
   the tool's f32 tables with `step` separate. Reason: the reference coarse
   kernel is f16 tensor-core MMA and the f16 table is the residency format. The
   host unit test bounds the table's own error: query transform 6.5e-4 rel-L2,
   per-chunk V inverse 5.5e-4 rel-L2 vs the f32 table (SYNTHETIC).
4. **The device encode uses the f16 `fwd` table**; the tool encodes with the
   f32 forward transform. Reason: same table residency; this is the largest
   single f16 item and is exactly what PC item (iv) compares (codes produced
   by the device pack vs the host reference fit on a real capture).
   The VM-side host emulation of the engine's moment path (raw `sum(x x^T)` and
   mean, subtractive centering, then the shared `fit_cov`) vs the tool's
   `fit_rows` on the same synthetic rows gives **identical bit widths and a
   1.65 % packed-code mismatch** (`tools/kvq-stage2-test/test-output.txt`); that
   number is the numerical baseline PC item (iv) should be compared against —
   the f16 table and the GPU reduction order add to it, not the centering
   formula alone.
5. **`qscale` is folded into `qt`/`qmu`** in the coarse path instead of scaling
   Q. Reason: one fewer tensor pass; a float multiply order difference only.
6. **`gacc` uses double `exp` on the device** (`exp(-(double)gate)`); the dump
   used `std::exp` in double. Same function, same precision target; no
   intentional divergence.
7. **The coarse V accumulator is float on the device** (the host reference uses
   double), and the per-chunk inverse matvec is float with f16 `mt`. Reason:
   the reference kernel accumulates in fp32/f16 tensor-core; the decode error
   budget is the adoption A/B, not bit parity.
8. **Candidate selection is a stripe-top-4 + bitonic approximation of the exact
   top quota** (design margin in §4), and residency is per `(visit, kv_head)`
   with 4,096 LRU slots/4 sinks/1,024 candidates, while the tool's eval uses a
   simpler resident emulation. Reason: the synchronous Stage 2 policy; quality
   is judged by the PC KLD/needle gates.
9. **Table/statistics timing**: the device accumulates statistics live; the
   tool from a capture. Same sums for a completed chunk (the fit lag guarantees
   completeness); §2.
10. **The coarse pass uses WMMA f16 with a 16-column query tile of which only
    G=3 columns are used (B=1)** — a 16/3 compute waste that the reference also
    has at one token. It changes no value, only cost.

**Equivalence that is exact (not a divergence):** the integer bit allocation
(`alloc_bits`), the mid-rise quantiser, the bit-packed row layout and therefore
the code-plane bytes (K 32 B, V 16 B per row per head) are the tool's own code.
The allocation is per dimension (only its total is fixed at 2·128 / 1·128
bits), so every kernel reads a packed row through the residency table's
`bits[]` + `offsets[]`; `tools/kvq-stage2-test` validates that convention
against the codec's packer on a mixed-width row. A fixed 2-bit/1-bit kernel
would silently decode wrong values — this was caught in review and is called
out so the PC review can check it.

**What is NOT claimed:** the two-tier output is approximate by design; it is
not, and must not be presented as, bit-identical to the exact fp8 path. The
only bit-identical guarantee in this stage is gate-OFF vs branch base and
STAGE=1 vs Stage 1.

---

## 7. VM-side checks actually run (SYNTHETIC; no engine build, no GPU)

All of these use the system C++ compiler on the host and **no engine target**:

```
$ make -C tools/kvq-codec-eval                     # builds the shared codec (5 TUs)
$ make -C tools/kvq-stage2-test && ./build/kvq-stage2-test ../..
kvq-stage2-test: SYNTHETIC host checks (no engine build, no GPU)
SYNTHETIC - f16 query transform vs f32: rel_l2=0.000652
SYNTHETIC - f16 chunk V inverse vs f32: rel_l2=0.000549
SYNTHETIC - two-tier row coverage: 18432 rows, 130784 coarse, 16672 precise, missing=0 dup=0
SYNTHETIC - two-tier output vs exact attention: rel_l2=0.033084 (resident 16/head/chunk + tail)
SYNTHETIC - code tier bytes/token over 8 global visits: codes=3072 f16 tables=519.0 resmap=8.0 total=3599.0
kvq-stage2-test: 147634 checks, 0 failed
kvq-stage2-test: all checks passed
```

- checks: the Stage 0 tool's header includes the engine codec (single source,
  no second copy); f16 table vs f32 fit table; bit-pack layout (K 32 B/row,
  V 16 B/row) and roundtrip; the engine moment path (raw second moments +
  subtractive centering) vs the tool's `fit_rows` (identical bits, 1.65 %
  code mismatch, SYNTHETIC); the deterministic LRU planner (4 sinks pinned,
  capacity, LRU eviction order, fetch list, two independent planners give
  bit-identical snapshots); fit/tail/truncation boundary rules; the reference
  two-tier attention (every `(row, kv head)` attended exactly once, coarse and
  precise disjoint, fixed chunk order, bitwise determinism twice); a SYNTHETIC
  quality comparison against exact attention.
- `make -C tools/kvq-stage2-test tool-equivalence`: rebuilds the Stage 0 tool
  and re-runs its recorded self-test on the shared engine codec — the output is
  **bit-identical** to `tools/kvq-codec-eval/selftest-output.txt`
  (`tools/kvq-stage2-test/tool-equivalence-output.txt`).
- `git diff --check` clean.
- **Not run, by design:** any engine compile, any HIP kernel, any server, any
  capture, any timing, any GPU number. The HIP kernel set
  (`engine/src/inkling2/hip/ink_hip_kvq_ops.hip.h`) and the backend wiring are
  statically reviewed only; **the engine has not been compiled**. Every
  runtime number is a PC protocol item below.

---

## 8. PC measurement protocol — **NOT MEASURED HERE**

Prerequisites: build the normal HIP engine from this patch on the PC
(`--kv fp8`, the default), one Inkling-2 Mini pack, one model per run,
`STRATA_INK_KVQ=1`, `STRATA_INK_KVQ_STAGE=2`; keep `parallel == 1` (the gate
refuses more). The engine logs one `[ink-kvq] Stage 2 ON …` line at init and
one line per fitted chunk; a refusal logs the reason and stays on Stage 1.

```
# OFF (baseline, unchanged graph-captured decode)
env -u STRATA_INK_KVQ -u STRATA_INK_KVQ_STAGE ./strata ... --kv fp8 --ctx 131072 --chunk 2048
# ON (Stage 2)
STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=2 ./strata ... --kv fp8 --ctx 131072 --chunk 2048
# STAGE=1 control (must be byte-identical to Stage 1, not to OFF at decode)
STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=1 ./strata ... --kv fp8 --ctx 131072 --chunk 2048
```

### (i) Marginal KLD vs the binding gate — 32K / 128K / 256K — NOT MEASURED HERE

Use the existing `--dump-ref` + `--kld-eval` procedure (`ink_tail_kl.h`) with
the reference captured from the **OFF** run and the candidate from the **ON**
run, same weights, same prompts (prose + code + needle, per Stage 0 §8). Report
KLD(`b‖a`) and top-1 agreement per prompt and aggregate, raw. Adoption bands:
**≤ 0.006 at 32K and 128K, ≤ 0.010 at 256K; top-1 ≥ 98 %**. The full
`n_tok × vocab` dump is ≈ 26 GiB at 32K and ≈ 105 GiB at 128K; use the same
windowed/streaming reference mode Stage 1's protocol calls for, and if it does
not exist at 256K record "logit KLD not measured at 256K" rather than claiming
it.

### (ii) Needle recall — 128K / 192K / 256K — NOT MEASURED HERE

Zero misses required. At each length run ≥ 3 needles at different depths
(head/middle/tail) with the ON gate; report the exact prompt, expected answer,
and the decoded answer. A miss fails the gate regardless of KLD.

### (iii) Decode tok/s at 128K ON vs OFF — NOT MEASURED HERE

Same prompt, same pack, 3 runs each, median + raw. Stage 2's adoption gate is
"≥ the gate-OFF decode at the same context". This is the item most at risk
from the uncaptured decode path (§1e) and the synchronous per-visit plan;
record the `[HIP-PROF]` line (or an equivalent per-phase timer) and the number
of `hipStreamSynchronize` stops per token so the cost can be attributed. Also
report 32K decode ON/OFF (short-context regression is a Stage 3 gate, but the
number is needed there) and whether the ON run avoided the gate-OFF
"spilled to host-mapped pinned KV" line.

### (iv) GPU-fit vs reference-fit code equality rate on a real capture — NOT MEASURED HERE

Fit the same real capture twice: (a) the engine's device path (covariance /
V metric / pack) with the host reference eigensolver, (b) the host reference
codec on the same rows and statistics. Compare, per `(visit, kv head, chunk)`:
mean bits, `step`, and the packed code stream. Report the fraction of rows with
identical packed bytes and the per-coordinate mismatch rate; a low rate with
equal bits is the expected f16-table effect (§6 items 3/4), while unequal bits
means the metric or the fit diverged and must be investigated before adoption.
The comparison tool is `tools/kvq-codec-eval` (it compiles the engine codec) on
a capture written by `STRATA_INK_KVQ_DUMP=1`, plus the engine's own fit log.

### (v) Greedy spot checks (agreement expected, NOT parity) — NOT MEASURED HERE

Greedy, temperature 0, at 8K/32K/128K, ≥ 3 prompts each, 128 tokens: report the
fraction of generated tokens that agree with OFF and the first divergence
position. **This stage is approximate by design; do not claim bit parity.**
A high agreement rate is the expected outcome; a low one is a quality signal
for (i).

### Failure-path checks (cheap, on the PC) — NOT MEASURED HERE

- `STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=1`: no Stage 2 line, byte-identical
  to the Stage 1 patch's behaviour (which is exact).
- A prompt shorter than 16,384 tokens (nothing fit): one "not used for this
  prompt" line, Stage 1 hydration, exact output.
- Force a fit failure (e.g. patch `+1e-6` off the V metric or run with a
  deliberately truncated store): one fail-closed line, Stage 1 hydration.
- At decode, force a `kvq2_decode_visit` failure (e.g. poison the resmap
  buffer): one line, the fitted region is hydrated and the same visit re-runs
  the fp8 split-KV kernel; token output must equal the OFF run from that step
  on.
- `STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=0`: no `[ink-kvq]` line, OFF output.

Log files go next to this MD. Do not report any of these numbers as measured
until they are in that log.

---

## 9. Assumptions and limits

1. **Scope**: single sequence (`parallel == 1`), B=1 decode, default FP8 HIP
   path, ≤256K. B=2..4 verify rows, DSpark/DFlash2 verification, R9700/Strix
   Halo and the 3-head prompt kernel keep the exact fp8 path (Stage 4).
2. The exact tier is the Stage 1 store's 8-bit codes + exact FP32 scales; the
   fit consumes DEQUANTISED rows. No re-quantisation is introduced.
3. Tables are per `(visit, kv_head, chunk)` with `n = head_dim = 128`, as the
   Stage 0 tool's eval; the code planes use the tool's mid-rise codec and
   bit packing (K 2 bit, V 1 bit), so the code bytes are exactly 3,072 B/token.
4. Candidate selection is synchronous and approximate (stripe top-4 + bitonic
   quota, §4); residency is LRU with pinned sinks. Stage 3 replaces the plan
   with lookahead and async prefetch.
5. Decode-appended rows stay exact in the VRAM pool tail until the next prompt
   boundary; they are never fitted during decode. Memory for a very long
   generation therefore grows in the tail, not in the code tier.
6. `kvq2_truncate` is wired and tested but no Stage 2 code path triggers it
   (no rollback event at B=1); Stage 4's rejection path is the caller.
7. Graph capture is intentionally not used for a kvq decode batch (§1e).
8. The o_proj matrix for the V metric is read from `trunk_bf16_`/`trunk_f32_`
   on the host; a model whose o_proj is not host-readable fails closed (the
   tool's identity fallback is **not** silently used).
9. **Mapped pinned-host reads**: the fit kernels (`k_kvq_kcov`), the pack kernel
   and the exact-row gather read the pinned store through its mapped device
   pointer (`hipHostMallocMapped` + `hipHostGetDevicePointer`, the same
   primitive the existing host-mapped KV spill uses). The PC must verify this
   works and is fast enough on its driver/OS (Windows WDDM especially); it was
   not run here. The gather/pack/fit reads are one-time per chunk or per
   admitted row, not part of the steady-state attention pass.
10. **Engine compile and every runtime number are NOT VERIFIED HERE.**

## Verdict

`VERDICT: STAGE2 CODE COMPLETE — PC COMPILE + STAGE 2 KLD/NEEDLE/DECODE PROTOCOL PENDING`
