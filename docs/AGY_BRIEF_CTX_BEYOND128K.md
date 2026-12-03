# AGY BRIEF — Inkling context extension beyond 128K (RX 7800 XT / gfx1101)

Repo: pengin0503/Strata, branch `rx7800xt-opt`. Model: Abiray Inkling 2 Mini
GSQ-RCO IQ3_S (pen's daily custom load), KV fp8, DFlash 2 on.
Goal: find out, with measurements, how far the context can be raised past
131072 on this one machine — and stop at the first hard wall.

## Settled facts (do not re-derive, do not re-litigate)

- KV cost, from the engine's own budget code (`ink_batch.h`,
  `estimate_slot_bytes`): global KV = 8 global visits × max_ctx × 2 (K+V) ×
  1024 dims × 1 byte (fp8) = **16 KiB per token**. SWA KV is capped by the
  1024-token window and does not grow with ctx.
  → 128K ≈ 2 GiB, 192K ≈ 3 GiB, 256K ≈ 4 GiB of global KV.
  → Rule of thumb: **each 1 GiB of free VRAM ≈ +64K tokens of ctx.**
- Fixed costs: model 11.64 GB on disk (IQ3_S), trunk VRAM 551 MiB on the
  final build. Current best numbers (README): plain 61.2 tok/s,
  DFlash 2 86.5 tok/s, bench decode 53.2 at 4K.
- The engine takes `max_ctx` as a parameter; no 131072 hardcode was found in
  the Inkling engine. The app catalog is generic
  (`CONTEXT_TOKENS` runs to 1024k in `app/host/server/catalog.mjs`), but pen's
  custom Inkling load may be capped by whichever selector his install uses —
  Step 0 identifies it.
- KV pre-sizing (`c093f0d3`) already allocates the pools for the requested
  ctx in one shot and falls back to lazy growth if VRAM is short. A failed
  raise should degrade, not corrupt — verify that it does.
- There is NO sub-fp8 KV mode on the HIP path (settled 2026-12-03). Do not
  attempt KV dtype changes. Do not touch DFlash 2 settings (settled).

## Step 0 — Baseline and headroom (no changes)

1. Launch at 131072 as usual. From the startup log capture verbatim:
   the `[ink-hip] Global KV pools pre-sized:` or `left lazy` line, the
   free-VRAM / granted-budget lines, and total VRAM in use once loaded.
2. Compute headroom H (GiB) = 16 GiB − VRAM in use at 128K, and the
   predicted VRAM-only ceiling = 131072 + H × 65536 tokens. Record both.
3. Identify where ctx is selected for the custom Inkling load (UI list,
   catalog entry, launch flag) and what the largest selectable value is
   without code changes. Record the file/setting.

## Step 1 — 192K attempt (196608)

1. Set ctx to 196608 by the least invasive route found in Step 0
   (selector if possible; a catalog/contextMax edit only if that is the cap).
2. Launch and capture the same startup lines + VRAM in use.
3. Correctness gates (all must pass):
   - Short-prompt parity: one fixed short prompt, greedy, at 128K and at
     192K — generated token ids must match exactly.
   - Long smoke: one prompt of ~150K tokens (filler text is fine) with a
     needle fact buried near the start and a question at the end; the model
     must answer with the needle. Record decode tok/s during this run and
     prompt-processing time.
   - `--selfcheck --kv fp8` clean, no NaN/garbage in a short chat reply.
4. Record: bench decode (4096) and probe plain / DFlash 2 at 192K.

## Step 2 — 256K probe (262144), only if Step 1 fully passed AND
## post-192K headroom is still ≥ 1 GiB

Repeat Step 1 at 262144 with a ~200K-token needle smoke instead.
Expected outcome is an allocation wall — if slot allocation fails, the app
errors, or output corrupts, that is a valid result: record exactly where it
stopped and revert to the last working ctx. Do not force it (no VRAM-reserve
tricks, no KV dtype changes, no disabling of the pre-size fallback).

## Step 3 — RAM-resident KV (authorised by pen 2026-12-03, conditional)

Only if Step 2 hit the VRAM wall and the blocker is KV capacity alone.
Pen has authorised RAM-resident KV and quality-neutral quantisation
(see the quantisation note below). Design and estimate BEFORE implementing:

- Bandwidth reality check, recorded in SUMMARY before any code: at ctx N,
  the global-attention visits re-read N × 16 KiB of KV per generated token.
  At 256K that is ~4 GiB/token; over PCIe (~25–30 GB/s effective) that alone
  is ~70 ms/token, i.e. a ~14 tok/s ceiling for that portion, vs ~3 ms from
  VRAM. RAM-resident KV is therefore a *long-context mode* with a large
  decode-speed cost, never a free upgrade. State the estimate for the
  target ctx explicitly.
- Prefer a hybrid split if the pool code allows it (as much global KV in
  VRAM as fits, the remainder in pinned host RAM) over an all-RAM pool.
- Implementation, if the estimate is recorded and the split is feasible:
  same gates as Step 1 (short-prompt parity vs the VRAM build, needle
  smoke at the target ctx, selfcheck clean), plus decode tok/s measured
  and reported raw — a working-but-slow result is a valid result.
- If the pool code cannot address host memory without a rewrite of the
  decode attention path, stop at the design stage and report that as the
  finding. Do not rewrite the attention path under this brief.

## Quantisation note (pen, 2026-12-03)

- Quantisation changes are allowed ONLY where quality is demonstrably
  preserved. The gate is the same style as prior work: KLD / top-1
  agreement against the current build, reported with numbers.
- Pen's own expectation, shared by the desk record: the next step down is
  expected to hurt. Weight requantisation below the current IQ3_S and KV
  below fp8 both start as presumed-harmful. KV below fp8 additionally has
  no HIP dtype today (k8v4 is CUDA/CPU-only, KL ~10× fp8 in prior desk
  work), so treat it as a research item, not part of the ctx ladder.
- Do not ship a ctx gain bought with a silent quality loss. If a quant
  candidate fails the gate, record the numbers and drop it.

## Stop rules and reporting

- Two-failure stop: if the same step fails twice for the same reason, stop
  the whole brief and report.
- One variable at a time: ctx is the only thing that changes in this brief.
- Write PROGRESS.md as you go and a final SUMMARY.md with: the Step 0
  headroom math, every startup line quoted verbatim, the parity result, the
  needle result, all bench numbers raw, and the highest ctx that passed
  every gate. Mark anything estimated as ESTIMATE.
- No releases, no tags. Code changes, if any were needed, stay on
  `rx7800xt-opt` with the ctx value and measured numbers in the commit title,
  matching the style of `2f3de354`.
- End SUMMARY.md with TASK_DONE.
