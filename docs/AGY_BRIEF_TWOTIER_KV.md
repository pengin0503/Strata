# AGY BRIEF — Two-tier KV cache (kvq) port for the Inkling engine

> Issued by pen 2026-12-04 (programme approved; stages proceed
> automatically while their gates pass — the gates in this brief are
> the stop conditions). Design source survey:
> `~/workspace/twotier-kv-survey/REPORT.md` (Muse VM path; the survey
> summary is reproduced in "Established facts" below so this brief is
> self-contained).
>
> **AMENDMENT — pen, 2026-12-04 09:38 (overrides the Stage 0
> sequencing below).** Pen overrode the gate sequencing: implementation
> proceeds NOW, stage to stage, behind the default-OFF env toggles,
> and PC-side A/B measurement is the judge. Concretely:
> - The Stage 0 offline KLD verdict is **no longer a precondition**
>   for Stages 1–4. The Stage 0 capture/eval protocol moves into the
>   final PC A/B session brief and is executed there.
> - The KLD bands in this brief (≤ 0.006 adoptable; 0.006–0.010 pen
>   decides; > 0.010 stays OFF permanently) are **ADOPTION criteria**,
>   evaluated on PC measurements — not implementation preconditions.
> - Per-stage stop conditions that remain in force during
>   implementation: code-side verification failure (patch does not
>   apply/reverse cleanly, gate-OFF not bit-identical by construction,
>   an existing test weakened), and any stage whose design cannot
>   fail closed to the current exact fp8 path.
> - Adoption itself (ever enabling kvq by default, or pen using it
>   daily) remains pen's call after the A/B results. The default
>   stays OFF regardless of A/B outcome.

Read this whole file first. Reference design (open source, MIT —
llama.cpp): JetBrains-Hardware/llama.cpp, branch `erokhins/inkling`,
`docs/development/kvq-algorithm.md` + `docs/development/kvq-two-tier-cache.md`,
implementation in `src/llama-kvq-*.{h,cpp}` and
`ggml/src/ggml-cuda/kvq-{attn,fit}.cu`. Clone it read-only for
reference; port the design, do not vendor the repo.
Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB VRAM,
PCIe 4.0 x16), Windows 11. Engine: this repo's Strata Inkling engine,
working branch `ink-opt/all` — check it out and work there; it
already contains Stages 0–2 (do NOT create a new branch).

Budget: per-stage budgets in each stage header. When a stage budget is
exhausted, stop, bring PROGRESS.md and SUMMARY.md up to date, and end
with `TASK_BLOCKED: budget exhausted`.

## HANDOVER — resume point (2026-12-04, pen's instruction)

**The VM (DSH) side of this programme is DONE. The continuation is
a PC agy session working from this brief alone.** Read this section
first; it is the current state of the programme.

### Landed on `ink-opt/twotier-kv` (verified, contents-API readback; merged into `ink-opt/all` on 2026-12-04 — the `ink-opt/twotier-kv` branch is deleted, and all SHAs below are ancestors of `ink-opt/all`)

| Commit | Content |
|---|---|
| `8bb4bed1` | This programme brief (original issue) |
| `04819239` | Stage 0: offline K2V1 codec eval tool + default-OFF K/V capture instrumentation. Gate verdict: `PENDING-PC-CAPTURE` (see `docs/research/kvq-stage0-results.md`) |
| `f0e45b0b` | Brief amendment: pen's 09:38 gate-sequencing override |
| `5b177d98` | Stage 1: exact tier in pinned host RAM + prefill layer streaming (`docs/research/kvq-stage1-results.md`) |
| `cf0c297f` | Stage 2: K2V1 code residency + fused two-tier attention, synchronous fetch (`docs/research/kvq-stage2-results.md`) |

Branch base: `rx7800xt-opt` tip `8cc7f663`. **Nothing on this
branch has ever been compiled** (the VM has no GPU): the PC build
in the A/B session below is the first compile gate for Stages 1–2.

### Stage 3 — NOT landed; resume here

A VM-side Stage 3 run was stopped by pen mid-Step 3.2 (24:45 of its
480-min budget). Its partial code is **unverified and was NOT
landed** (an uncommitted diff in the VM workdir, preserved in this
repo as `docs/research/kvq-stage3-partial.patch` — unverified,
reference only; the findings below are the resumable asset and are
sufficient to redo the step cleanly). Step status:

- **Step 3.1 (design survey): findings recorded** (below). The
  write-up into `docs/research/kvq-stage3-results.md` is still owed.
- **Step 3.2 (lookahead + async prefetch): partially implemented,
  unverified.** Resume here.
- **Steps 3.3 / 3.4: not started.** For 3.3 the verdict path is
  already chosen (finding 3 below).

Stage 3 design findings (from the stopped run's PROGRESS.md,
file/line evidence against `cf0c297f`):

1. Stage 2's synchronous sequence is `kvq2_decode_visit`
   (`ink_hip_backend.hip.cpp:3701`): prep → candidates → candidate
   D2H + `hipStreamSynchronize` (3744) → host merge/LRU plan
   (3750–3771) → fetch-plan H2D + gather kernel (3773–3797) →
   resmap (3800) → coarse (3802) → precise (3813) → merge (3822),
   once per global visit, all on the main stream. Stage 3 replaces
   the D2H/sync/host-plan/gather block with the lookahead pipeline.
2. **Lookahead source:** the only model-derived query available at
   global visit v−2 is that visit's final post-L2-clip Q
   (`k2_qrkv_norm_clip_fused` output, backend line ~8287). Strata
   has no trained N−2 lookahead projection and none may be invented:
   the lookahead query for visit v is the final Q of global visit
   v−2, scored against visit v's fitted tables with the unchanged
   Stage 2 `k_kvq_prep_q` + `k_kvq_candidates` kernels. The first
   two global visits of a token have no v−2 → Stage 2 synchronous
   selection. Assumptions recorded by the run: (A1) async and sync
   therefore choose different resident sets BY DESIGN; the
   timing-never-changes-contents rule is enforced per plan row (a
   prefetched row and the same row fetched synchronously at the
   join produce the byte-identical 264 B resident image), plus a
   diagnostic `STRATA_INK_KVQ_PF_FORCE_MISS=1` whose output must be
   bit-identical to the ordinary async run. (A2) the worker is
   created at init, owns no pinned allocation (all buffers
   preallocated at enable), only the worker touches visit v's LRU
   during decode, bounded condition-variable wait at the join, then
   fail closed to Stage 2 sync. (A3) single plan in flight (lead 2),
   single-buffered staging, generation re-check before staging so a
   stale job can never write live slots. (A4) STAGE=2 stays
   byte-for-byte Stage 2; STAGE>=3 + `STRATA_INK_KVQ_PREFETCH=sync`
   is exactly Stage 2; only `PREFETCH=async` (the STAGE>=3 default)
   uses the worker.
3. **Graph verdict path:** decode capture is one region
   (`hipStreamBeginCapture` 7643 → `hipStreamEndCapture` 9586), one
   cached `graph_exec_`. Positions are uploaded before capture and
   read from device memory; the kvq kernels instead take
   token-varying host scalars and the host LRU/D2H is not
   capturable. Segmentation would need ~16 graph execs/token, a new
   capture/launch path, and every kvq kernel ABI changed to read
   positions from device memory. Chosen resolution (brief Step 3.3
   permits it): ship `STRATA_INK_KVQ_GRAPH=auto|segment|uncaptured`
   with `segment` degrading to uncaptured with one log line, and
   document this evidence in the Stage 3 results MD.
4. Copy primitives to reuse: Stage 1's `kvq_copy_stream_`
   (hipStreamNonBlocking) + `kvq_ev_attn_/kvq_ev_ready_`, the
   mapped pinned store planes, ColdStore's pinned-ring + worker
   pattern (`ink_cold_store.hpp`). No new framework.

### Remaining work, in order

1. **Stage 3** (this brief's Stage 3 section): finish Step 3.2,
   then 3.3 (selector + evidenced graph write-up), then 3.4
   (results MD with the PC protocol). Default-OFF rules unchanged.
2. **Stage 4** (this brief's Stage 4 section): speculative
   integration + prefix sharing. Note the Stage 2 assumption that
   `kvq2_truncate` currently refuses after two-tier decode started
   — Stage 4 owns rollback. **Prefix-cache rule (hard): the prefix
   cache must never serve entries across different kvq modes — key
   the cache by kvq mode/stage, or disable prefix reuse while kvq
   is ON.**
3. **PC A/B session** (below).

### PC A/B session protocol (the programme's final deliverable)

One PC session, in this order; record ALL raw numbers in
`docs/research/kvq-ab-results.md`:

1. **Build** the branch (HIP, gfx1101). Fix compile errors
   minimally; every fix is part of the session's report. If a stage
   cannot be made to compile without redesign, STOP and report —
   do not redesign silently.
2. **Stage 0 codec verdict**: run the capture protocol in
   `docs/research/kvq-stage0-results.md` (CPU-backend captures at
   32K + 128K, prose + code; proxy eval; the documented
   `--dump-ref`/`--kld-eval` binding-gate procedure).
3. **Stage 1 A/B** (protocol in `kvq-stage1-results.md`): greedy
   parity ON vs OFF (must be exact), prefill at 32K/128K, and at
   ~153K prefill tok/s + expert-arena MiB ON vs OFF.
4. **Stage 2 A/B** (protocol in `kvq-stage2-results.md` §8):
   marginal KLD at 32K/128K/256K, top-1, needle at 128K/192K/256K,
   decode at 128K ON vs OFF, GPU-fit vs reference-fit code equality
   on a real capture, greedy agreement rate.
5. **Stage 3/4 A/B** (protocols in their results MDs, once landed):
   short-context decode for OFF vs GRAPH=uncaptured vs
   GRAPH=segment; 128K sync vs async; 153K decode; sync-vs-async
   output equivalence; speculative acceptance regression check.
6. **Adoption recommendation** against the bands: marginal KLD
   ≤ 0.006 adoptable / 0.006–0.010 pen decides / > 0.010 stays OFF
   permanently; short-context decode regression ≤ 5%; needle zero
   misses. **Adoption itself is pen's call; the default stays OFF
   regardless of the outcome.**

## What this is — and is not

A staged port of JetBrains' two-tier KV cache to the 8 global-attention
visits of Inkling-2 Mini: exact Q8 KV lives in pinned host RAM, VRAM
holds a metric-weighted ~1.5-bit compressed index (K2V1, ~3.1 KiB/token
total growth vs the current 16,448 B/token fp8), decode scores the
index, prefetches only the hot exact rows (~300 KiB/layer, constant),
and computes hybrid attention (exact on resident + tail, compressed
code-domain on the coarse region — nothing is evicted).

- SWA visits (40) are out of scope: window-capped, untouched.
- Every stage is behind a default-OFF env gate (`STRATA_INK_KVQ=1`,
  plus per-stage sub-gates). With the gate OFF, behaviour must be
  bit-identical to the branch base.
- NO releases/tags, NO default changes. Each stage ends with a
  results report; the next stage starts automatically once the
  previous stage is landed and code-side verified. STOP (and report,
  without proceeding) on any code-side verification failure or any
  design that cannot fail closed. Quality/speed KLD bands are
  adoption criteria judged by the final PC A/B session (see the
  AMENDMENT at the top), not stage preconditions.
- The RotG4 microbench brief is superseded by this programme; do not
  run it as part of this brief.

## Established facts (do not rediscover)

- Inkling KV layout: `n_kv=8, head_dim=128` → `kv_dim=1024`, page =
  64 tokens (`engine/src/inkling2/ink_batch.h`). 48 visits = SWA 40 +
  global 8, each visit its own pool (`ink_manifest.h`).
- Current fp8 KV cost: 2,056 B/visit/token → global 16,448 B/token
  (0.50 GiB @32K, 2.01 GiB @128K, 4.03 GiB @256K). Measured baseline:
  decode 64.6 tok/s at normal context, prefill 2,237 tok/s; at ~153K
  decode collapses to ~13.2 tok/s and prefill to ~640 because the KV
  pool starves the expert arena. 128K daily / 192K verified ceiling.
- Strata already has: paged KV pools, a host-mapped pinned-KV spill
  fallback (VRAM-tight path in `ink_hip_backend.hip.cpp`), the
  ColdStore pinned-ring + LRU + async-prefetch pattern
  (`ink_cold_store.hpp`, for experts), HIP graph capture for B=1
  decode, DSpark + DFlash2 speculative paths, `--kld-eval` /
  `--dump-ref` quality tooling (`ink_tail_kl.h`).
- JetBrains design parameters (Inkling doc): chunk = 8,192 rows;
  per-chunk affine transform fitted from the query Gram matrix (K)
  and o_proj Gram × mean sigmoid(gate) (V); reverse water-filling bit
  allocation, avg 2 bit/dim K, 1 bit/dim V; first 4 tokens are pinned
  attention sinks; resident exact LRU default 4,096 slots per
  (layer, kv_head); lookahead lead = 2 layers, candidate top-1,024;
  per-layer table fit ≈ 10 ms on an RTX 4090 (latency-bound eigensolver).
- JetBrains' published quality (their weights, their harness): the
  two-tier configuration's TOTAL KL vs a Q8+BF16-KV reference is
  0.0082 with top-1 97.8%, and a BF16-KV configuration with the same
  weights scores the same top-1 — i.e. the marginal cost of the KV
  tier itself is small. Pen's gates below are on the MARGINAL delta
  (kvq ON vs OFF, same weights), which is the honest measure here.
- Exact-tier format decision: use **Q8** for the global visits' exact
  tier (16,384 B/token), matching the reference design's fit inputs.
  SWA stays fp8. Record any deviation in PROGRESS.md.
- gfx1101 has f16 WMMA (no fp8 WMMA); the reference coarse kernel is
  f16 tensor-core MMA in the code domain — that maps to WMMA here.

## Rules (non-negotiable)

- If `PROGRESS.md` exists in the working directory, read it before
  doing anything and resume from the first incomplete step of the
  CURRENT stage. Do not redo completed steps.
- Maintain `PROGRESS.md`: after each completed step, append the step
  name, what was done, files changed, and any test results. Update it
  before starting a long step, not only at the end.
- All deliverables are files. The final chat message is not a
  deliverable.
- Do not ask questions. Where this brief is ambiguous, take the most
  conservative reasonable interpretation and record the assumption in
  `PROGRESS.md`.
- Subagents allowed for independent subtasks inside ONE session;
  integrate their results yourself. Never use custom agents.
- Two-failure stop: if a tool call or command fails twice with the
  same error, stop that step, record what failed in `PROGRESS.md`,
  and report it in the stage results MD. Do not keep retrying.
- Do not weaken, delete, skip, or loosen any existing test,
  assertion, or gate to make checks pass.
- Baseline first, one variable at a time. Record raw numbers
  verbatim — no rounding away, no "about".
- Never allocate or free pinned host memory on the decode thread
  (WDDM stalls); follow the reference design's background-thread /
  shared-region discipline and record how you handled it.

## Stage 0 — Offline codec KLD evaluation (NO engine changes)

Budget: max 3 fix rounds per step, max 180 minutes.

Goal: prove the K2V1 codec is good enough on THIS model's real K/V
before any engine surgery.

### Step 0.1 — Standalone codec tool (new files only)

- Create `tools/kvq-codec-eval/` with its own build that does NOT
  touch the engine build. Port the CPU codec from
  `src/llama-kvq-codec.cpp` (MIT; keep the licence notice): chunk fit
  (covariance → Cholesky/eigh whitening → reverse water-filling →
  mid-rise steps), encode, and code-domain attention scoring.
- Statistics: the reference fit needs query second moments (K metric)
  and o_proj×gate moments (V metric). For this offline stage, derive
  them from the dumped data of Step 0.2 (queries are in the dump);
  document exactly how in the results MD.

### Step 0.2 — Capture real K/V

- Using the UNMODIFIED engine with `--dump-ref`, capture global-visit
  K/V (and queries) for at least: one prose prompt and one code
  prompt, each at 32K and 128K context. Record capture commands and
  file hashes in the results MD.

### Step 0.3 — Marginal KLD measurement

- For each capture: run attention + next-token distribution twice —
  (a) exact (dumped fp8 values dequantised, the incumbent), (b) K2V1
  two-tier emulation (coarse code-domain + exact resident/tail with
  resident cap 4,096, sinks 4, tail = last 8,192 rows unfitted).
- Report per capture: KL(b‖a), top-1 agreement %, and needle-style
  recall on any long-range dependency probes present in the prompts.

### Stage 0 gate (SUPERSEDED for sequencing by the 09:38 amendment)

- Original hard gate: marginal KL > 0.010 at either 32K or 128K
  would kill the programme; PASS ≤ 0.006 with top-1 ≥ 98%;
  0.006–0.010 = MARGINAL, pen decides.
- **Status after Stage 0 ran:** the tooling and capture
  instrumentation landed (commit `04819239`), but the gate was
  **NOT EVALUATED** — this VM has no GPU and no model pack, and the
  unmodified engine cannot emit K/V (see
  `docs/research/kvq-stage0-results.md`, verdict
  `PENDING-PC-CAPTURE`).
- Per pen's amendment, these bands now apply as **adoption
  criteria** inside the final PC A/B session. They no longer block
  Stages 1–4.

Deliverable: `docs/research/kvq-stage0-results.md` (captures, hashes,
raw KL/top-1 table, verdict line `VERDICT: PASS / MARGINAL / KILL`).

## Stage 1 — Exact tier in RAM + prefill layer streaming

Budget: max 3 fix rounds per step, max 300 minutes. Gate:
`STRATA_INK_KVQ=1` (+ `STRATA_INK_KVQ_STAGE=1`).

- Move the global visits' exact KV (Q8) into a chunked pinned host
  store (8,192-row chunks, page table), reusing the existing paged
  pool and pinned-spill machinery where it fits.
- Prefill: stream one global layer's exact rows from the host store
  into a shared device scratch (async copy stream, overlapped),
  freeing it after the layer. Check whether the current prefill FA
  materialises a mask; if it does, add the position-derived mask
  (posmask equivalent) behind the same gate.
- Decode in this stage keeps the current VRAM fp8 path; the stage's
  purpose is to verify the arena/prefill hypothesis, not decode.
- Replace KV pre-sizing for global visits with page-cap reservation
  under the gate.

### Stage 1 gates

- Output parity (code-side, stays hard): this stage is lossless by
  construction — the gate-ON path must produce bit-identical results
  to gate-OFF by design (same Q8 values, same math, only the storage
  tier and prefill streaming change). The PC A/B session verifies
  this empirically (greedy parity spot checks, KLD = 0); a design
  that cannot guarantee it by construction = STOP and report.
- Prefill regression ≤ 5% at 32K/128K (adoption criterion, PC A/B);
  > 10% = recommendation stays OFF.
- Report at 153K: prefill tok/s and expert-arena MiB actually
  allocated, gate ON vs OFF (this tests the collapse hypothesis;
  measured in the PC A/B session).

Deliverable: `docs/research/kvq-stage1-results.md` + raw logs.

## Stage 2 — Codes in VRAM + fused two-tier attention (synchronous)

Budget: max 3 fix rounds per step, max 480 minutes. Sub-gate:
`STRATA_INK_KVQ_STAGE=2`. Requires Stage 1 landed and code-side
verified (per the 09:38 amendment, NOT a Stage 0 KLD verdict). The
numeric gates below are adoption criteria, measured in the final
PC A/B session.

- GPU chunk-fit kernels (HIP port of `kvq-fit`): covariance
  accumulation, bit/step fit, packing; qacc/gacc statistic hooks in
  the prefill and decode paths (global visits only).
- Fused two-tier attention kernel set (prep / coarse WMMA in code
  domain / precise on resident+tail / merge / final LSE), with the
  resmap disjointness rule. Resident selection is SYNCHRONOUS in this
  stage (score with the current layer's query, fetch, then attend) —
  correctness first; lookahead is Stage 3.
- Note for design: check interaction with the KSPLITS work on the
  ink-opt line (split-K for global attention) and record in
  PROGRESS.md whether the coarse kernel reuses or supersedes it.

### Stage 2 gates (hard)

- Marginal KLD ≤ 0.006 (32K/128K), ≤ 0.010 (256K); top-1 ≥ 98%;
  needle recall: zero misses at 128K/192K/256K.
- Decode at 128K must be ≥ the gate-OFF decode at the same context
  (non-collapsed baseline); if slower, STOP and report (do not tune
  past the gate).
- Gate OFF remains bit-identical to branch base on the probe set.

Deliverable: `docs/research/kvq-stage2-results.md` + raw logs.

## Stage 3 — Lookahead prefetch + LRU async (performance stage)

Budget: max 3 fix rounds per step, max 480 minutes. Sub-gate:
`STRATA_INK_KVQ_STAGE=3`. Requires Stage 2 landed and code-side
verified. The numeric gates below are adoption criteria, measured
in the final PC A/B session.

- N−2 lookahead scoring (striped top-k in code domain), CPU worker
  thread for LRU slot planning + gather (deterministic: slot contents
  must depend only on the request sets, never on thread timing),
  copy-stream prefetch with event joins.
- Resolve the HIP graph-capture conflict explicitly: either segment
  the captured graph around global visits or document a non-graph
  kvq decode path. Measure short-context decode both ways.

### Stage 3 gates (hard)

- Decode at 128K ≥ Stage 2 + 15%; decode at 153K ≥ 50 tok/s.
- Short-context (~32K) decode regression vs gate-OFF ≤ 5%; if the
  graph resolution forces more, STOP and report.
- All Stage 2 quality gates re-run and still passing.

Deliverable: `docs/research/kvq-stage3-results.md` + raw logs.

## Stage 4 — Speculative integration + prefix sharing

Budget: max 3 fix rounds per step, max 300 minutes. Sub-gate:
`STRATA_INK_KVQ_STAGE=4`. Requires Stage 3 landed and code-side
verified. The numeric gates below are adoption criteria, measured
in the final PC A/B session.

- Packed two-tier attention for DSpark / DFlash2 verification
  ubatches (union of per-position candidate sets, resident-cap
  truncation by max score, counted and logged like the reference's
  `pf_cut` / `pf_lost`).
- Chunk-page sharing for the serve prefix cache (single-user scope:
  shared-prefix reads only; no multi-sequence work).
- **Prefix-cache safety (hard): the prefix cache must never serve
  entries across different kvq modes. Key the cache by kvq
  mode/stage, or disable prefix reuse while kvq is ON —
  correctness first.**

### Stage 4 gates (hard)

- Speculative acceptance rate: no regression beyond run-to-run
  variance vs gate-OFF on the standard probe set.
- Stage 2 quality gates re-run and still passing; prefix-hit outputs
  identical to no-prefix outputs under the gate.

Deliverable: `docs/research/kvq-stage4-results.md` + raw logs.

## Programme deliverables (every stage)

1. The stage results MD under `docs/research/` (raw numbers verbatim).
2. Raw timing/KLD logs next to each results MD.
3. `PROGRESS.md` / `SUMMARY.md` in the working directory per the rules.
4. Commits on `ink-opt/all` only; nothing pushed to
   `rx7800xt-opt` or main.

End your final message with exactly `TASK_DONE` — or
`TASK_BLOCKED: <one-line reason>` if you cannot finish.
