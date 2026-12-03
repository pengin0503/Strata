# AGY BRIEF — RotG4 KV reader: standalone HIP microbench (kill-gated)

Read this whole file first. Background research:
`docs/research/` in this repo plus the YASAKANI borrowability report
(summary: RotG4 for the 8 global visits only is the one borrowable
candidate; its value is mainly VRAM, speed is unproven on gfx1101).
Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB VRAM),
Windows 11. Model/engine: this repo's Strata Inkling engine
(`rx7800xt-opt`), Inkling-2 Mini, KV fp8, as daily.

Budget: max 3 fix rounds per step, max 240 minutes for this run. When
the budget is exhausted, stop, bring PROGRESS.md and SUMMARY.md up to
date, and end with `TASK_BLOCKED: budget exhausted`.

## What this brief is — and is not

This is a **standalone microbench only**. It answers one question:
on gfx1101, is a RotG4-128 KV reader actually faster than the current
fp8 KV reader for the global-attention visits, once the dequant cost
is paid? It does **not** integrate RotG4 into the engine.

- NO engine integration. Do not wire the RotG4 reader into
  `ink_hip_backend`, the graph capture, pools, prefill, or serve.
- NO default changes, NO settings changes, NO releases/tags.
- If the microbench PASSES the gate below, you still STOP and report.
  Engine integration + the `--kld-eval` gate (KLD floor 0.004 at
  4K/32K/128K, prose + code) is a separate later brief that pen will
  issue only after seeing these results.

## Established facts (do not rediscover)

- Inkling KV layout: `n_kv=8, head_dim=128` → `kv_dim=1024`, page =
  64 tokens (`engine/src/inkling2/ink_batch.h`). 48 visits = SWA 40 +
  global 8, each visit its own pool (`ink_manifest.h`).
- fp8 KV cost: 2,056 B/visit/token (K 1,024 B + V 1,024 B + 8 B
  scales). SWA is window-capped (~84 MB total, context-independent).
  Global = 8 × 2,056 = 16,448 B/token → 0.50 GiB @32K, 2.01 GiB @128K.
- RotG4-128 (YASAKANI design, Apache-2.0, cite the source if you copy
  code): Walsh–Hadamard rotation (RHT-128) → zero-calibration 4-bit
  Lloyd–Max (Gauss4) table + per-head FP16 scales, 72 B/head/(K or V)
  → global = 9,216 B/token (−44%). Sink tokens + recent window stay
  in rotated BF16. YASAKANI's codec: `src/inkling2/ink2_kv_rotg4.inc`
  in yasakani-dev/yasakani (clone it read-only for reference if
  needed; do not vendor the whole repo).
- Rotation is inner-product invariant: QK^T is unchanged; V output
  gets the inverse rotation. Strata's K/V pass ShortConv → norm+L2
  clip before store; L2 clip is rotation-invariant.

## Rules (non-negotiable)

- If `PROGRESS.md` exists in the working directory, read it before
  doing anything and resume from the first incomplete step. Do not
  redo completed steps.
- Maintain `PROGRESS.md`: after each completed step, append the step
  name, what was done, files changed, and any test results. Update it
  before starting a long step, not only at the end.
- All deliverables are files (the results MD below + raw log). The
  final chat message is not a deliverable.
- Do not ask questions. Where this brief is ambiguous, take the most
  conservative reasonable interpretation and record the assumption in
  `PROGRESS.md`.
- Subagents allowed for independent subtasks inside ONE session;
  integrate their results yourself. Never use custom agents.
- Two-failure stop: if a tool call or command fails twice with the
  same error, stop that step, record what failed in `PROGRESS.md`,
  and report it in the results MD. Do not keep retrying.
- Do not weaken, delete, skip, or loosen any existing test,
  assertion, or gate to make checks pass. This brief adds new files
  only; existing engine files are read-only for you.
- Baseline first, one variable at a time. Record raw numbers
  verbatim — no rounding away, no "about".

## Steps

### Step 0 — Extract the two readers (new files only)

Create a standalone microbench directory (suggested:
`tools/rotg4-microbench/` in this repo) with its own build that does
NOT touch the engine build:

1. `reader_fp8` — a faithful copy of the current global-visit fp8 KV
   read path (the split-KV attention reader used for global visits),
   reduced to: given Q for one query token and a KV buffer in the
   current fp8 pool format (2,056 B/visit/token), compute the
   attention output for one global visit. Copy the kernel code; do
   not "improve" it.
2. `reader_rotg4` — the same computation against a RotG4-128 buffer
   (9,216 B/token for 8 visits; per-visit share 1,152 B/token):
   dequant via the Gauss4 Lloyd–Max table + per-head FP16 scales,
   inverse rotation on the V side. Include the store-side encoder
   (rotate → quantise) ONLY as a host/test utility to build test
   buffers; it is not benchmarked.
3. A host harness that fills both buffers from the SAME synthetic
   K/V data (fixed seed, values drawn to resemble post-clip K/V:
   state the distribution you used in the results MD), runs both
   readers, and checks them against each other (Step 1).

### Step 1 — Correctness sanity (before any timing)

- Compare `reader_rotg4` output vs an fp32 reference computed on the
  host from the unquantised synthetic K/V: report max abs error and
  mean abs error, per context size.
- Compare `reader_fp8` output vs the same fp32 reference the same
  way (this is the incumbent's error bar — RotG4 only needs to be in
  a comparable band, and the real quality gate is the later KLD
  brief; record both numbers verbatim).
- If the RotG4 reader's error is >5× the fp8 reader's error on the
  same data, stop: record it in the results MD and end with
  `TASK_BLOCKED: rotg4 error out of band`. Do not tune the table to
  force a pass — zero-calibration is the design under test.

### Step 2 — Timing (the actual question)

- Context sizes: **32K-equivalent and 128K-equivalent** global KV
  buffers (i.e. 8 visits × ctx × per-visit bytes, fp8 and RotG4
  formats respectively).
- Simulate the B=1 decode read pattern: one query token, all 8
  global visits, full-context read per visit — the same access shape
  the engine's global attention performs per generated token.
- Protocol per size per reader: warmup 20 iterations, then **median
  of 101 timed iterations**; also record mean and min. Report
  ms/iteration and effective GB/s for both readers, and the ratio.
- One variable at a time: same GPU clocks state (record the power /
  clock settings you used), same buffer residency (VRAM), nothing
  else running on the GPU.

### Step 3 — Verdict (hard gate)

- **KILL condition: if the RotG4 reader is < 1.3× the fp8 reader at
  the 128K-equivalent size, the verdict is KILL.** Record the raw
  numbers and the verdict in the results MD and STOP. Do not proceed
  to any integration work, do not re-run with tweaked parameters to
  chase the gate.
- If it is ≥ 1.3× at 128K: verdict is PASS — and you still STOP and
  report. Integration is a separate brief (see header).

## Deliverables (commit back to this same branch, `rx7800xt-opt`)

1. `docs/research/rotg4-microbench-results.md` — filled by you:
   machine + build info, synthetic-data distribution, Step 1 error
   numbers (verbatim), Step 2 raw timing table (median/mean/min,
   ms + GB/s, both readers, both sizes), the ratio at 128K, and the
   verdict line: `VERDICT: PASS` or `VERDICT: KILL` (or BLOCKED with
   the reason).
2. The microbench sources under `tools/rotg4-microbench/` (new files
   only).
3. The raw timing log as a file next to the results MD
   (`docs/research/rotg4-microbench-raw.log`).
4. `PROGRESS.md` / `SUMMARY.md` in the microbench directory per the
   rules above.

End your final message with exactly `TASK_DONE` — or
`TASK_BLOCKED: <one-line reason>` if you cannot finish.
