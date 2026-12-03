# AGY BRIEF — Inkling 2 Mini: KV residency + prefix-cache diagnosis

Read this whole file first. Research: `docs/research/inkling-ceiling.md`
and `docs/research/inkling-reconciliation.md` in this repo (the
reconciliation supersedes the ceiling report's §2.1, §2.5, §3 stack and
§4 ranking — read it before acting on the ceiling report).
Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101, 16 GB),
Windows 11. Model: Abiray Inkling-2-Mini-Unbound v3.1 GSQ-RCO IQ3_S.

## What is established

- Single-stream PLAIN decode ceiling is ~215-250 tok/s at short
  context (~125-135 at 128K). The 51.6 tok/s baseline is the engine
  bench's plain decode row (bench 4096); current plain decode runs at
  ~22% of DRAM peak. 100x decode is physically impossible; honest
  remaining headroom is in residency, caching and prefill behaviour,
  not in a new speculative technique.
- Speculative decoding is SETTLED: the only drafter is DFlash 2,
  already measured on this fork (final build 85b1bacb): probe code
  79.91 tok/s, chat 56.47 tok/s. See Step 1.
- hipBLASLt tuning tables are CLOSED for Inkling: the tuning env is
  read only by the Qwen strata.exe, strata-inkling.exe does not
  reference it, forcing STRATA_HIPBLASLT=1 measured -28%, and the
  engine defaults hipBLASLt OFF on RDNA3. Do not revisit.
- Pen's priority is VRAM/RAM reduction over raw tok/s.

## Rules (non-negotiable)

- Two-failure stop per step; PROGRESS.md as you go; SUMMARY.md at the
  end with every measured number and log line verbatim.
- Baseline first, one variable at a time, no releases/tags.
- Quality gate: any change that alters output must pass the existing
  KLD / greedy-id checks before it counts as a result.

## Steps

### Step 1 — Settled drafter state (desk only — do NOT rediscover this)
The speculative-decoding question on this stack is already settled.
Record these facts in PROGRESS.md and move on:
- The only drafter is DFlash 2. DSpark is dormant code: it runs only
  when STRATA_INK_DRAFTER=dspark is set explicitly, which we do not do.
  The pack's dspark-Inkling-2-Mini-Q8_0.gguf is parsed by the loader
  but its weights are never loaded in the default configuration.
- The DFlash 2 sidecar (dflash2.safetensors, from
  Inkling-2-Mini-DFlash2-mix.safetensors, 0.55 GB) is placed beside the
  model and recognised. Measured on this fork (final build 85b1bacb,
  IQ3_S / KV fp8): probe DFlash 2 code 79.91 tok/s, chat 56.47 tok/s.
- STRATA_INK_DFLASH2_MARGIN was already swept (1.00-1.20, Phase 2 A3):
  default 1.0 was best. Do NOT re-sweep it.
- The 51.6 tok/s baseline is the engine bench's PLAIN decode row
  (bench 4096, final score table); the DFlash 2 numbers above are the
  separate probe rows. Do not treat 51.6 as a drafted number, and do
  not propose DSpark measurements against it.
- llama.cpp DSpark work (e.g. PR #32773) was assessed on 2026-12-02 as
  mostly inapplicable (it double-counts the DFlash 2 gains above).
  Do not import it.

### Step 2 — One capture run: drafter verdict + KV residency (PC, no
settings changes)
Run the existing bench/probe set once at 128K, KV fp8, exactly as in
the PC verification prompt (agyプロンプト-PC検証.md, verification 2).
Change nothing. Capture these lines verbatim into SUMMARY.md:
- The drafter verdict line: either "[InkDFlash2] this run has no
  drafter (...)" / "DFlash 2 not loaded: ..." (proves the bench ran
  plain) or the DFlash 2 acceptance summary (proves it drafted).
  This settles the one remaining ambiguity about the 51.6 baseline.
- "[ink-hip] Global KV pools pre-sized: ..." or "[ink-hip] Global KV
  pools left lazy (...)", and the SWA equivalent. If 128K is left
  lazy, also capture the line at the largest context that pre-sizes.
- DFlash 2 acceptance length at 128K, compared with the recorded
  86.49 / 59.07 probe pair.
Report the lines before any further step. No DSpark A/B, no margin
sweep, no new technique trials in this step.

### Step 3 — Conversation prefix-cache miss diagnosis (PC, observation)
The app-level conversation cache exists but was measured at only
5 hits / 16, with miss costs of 20-67 s. In one controlled session:
open the same chat, send the same long message twice, and record
whether the second send reuses the cached prefix (and the exact log
lines / timings for both sends). Observation only — do not build or
tune anything. The result gates any future persistent-prefix work.

### Step 4 — KV below fp8: desk verdict only (no PC needed)
Source says no sub-fp8 KV mode exists on HIP (k8v8 is refused /
converted to fp8; k8v4 is CUDA/CPU-only, KL ~10x fp8). Confirm or
refute this in the engine's KV rule source and report the verdict.
If confirmed, this direction is a new-dtype build project, not a
setting — stop at the verdict, do not prototype it.

## Not in this brief

- Persistent prefix KV cache as new plumbing: gated on Step 3's
  diagnosis and pen's usage pattern. Do not build.
- Any new kernel work. If a step seems to need one, stop and report.
