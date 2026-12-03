# AGY BRIEF — Inkling 2 Mini: DSpark state check + honest headroom

Read this whole file first. Full research: `docs/research/inkling-ceiling.md`
in this repo. Machine: Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101,
16 GB), Windows 11. Model: Abiray Inkling-2-Mini-Unbound v3.1 GSQ-RCO
IQ3_S, current baseline decode ~51.6 tok/s, ctx 128K.

## What the research established

- Single-stream decode ceiling is ~215-250 tok/s at short context
  (~125-135 at 128K); the current 51.6 tok/s is ~22% of DRAM peak, so
  the honest combined headroom is ~2-4x, not 100x.
- The engine already contains DSpark/DFlash2 draft graphs, and the
  Abiray pack ships `dspark-Inkling-2-Mini-Q8_0.gguf`. Speculative
  decoding is therefore an enable-and-measure task, not a build task.
- KV quantization below fp8 is the only lever that REDUCES VRAM
  (~1.1-1.2 GiB at 128K) and pen's priority is VRAM/RAM reduction
  over raw tok/s.

## Rules (non-negotiable)

- Two-failure stop per step; PROGRESS.md as you go; SUMMARY.md at the
  end with every measured number verbatim.
- Baseline first, one variable at a time, no releases/tags.
- Quality gate: any change that alters output must pass the existing
  KLD / greedy-id checks before it counts as a result. A faster
  setting that changes answers is a failure.

## Steps

### Step 1 — Was the 51.6 tok/s baseline DSpark ON or OFF? (desk only)
Read the three sources the research names (engine DSpark/DFlash2
flags, the pack's file list, the launch settings actually used) and
state definitively whether the baseline ran with the drafter.
This single fact re-ranks everything below. Report it before Step 2.

### Step 2 — DSpark A/B (only the state Step 1 says is missing)
- Fixed prompt set: Japanese chat, Japanese long summary (>200 tokens
  input), code generation. Record acceptance rate per prompt class,
  decode tok/s, VRAM delta vs baseline.
- Japanese acceptance is the known risk: report it separately, do not
  average it away into an English-heavy mean.

### Step 3 — KV below fp8, scoped (only if Step 1-2 are reported)
- Scope to the global-visit classes only (~96% of KV bytes).
- Pre-register the KLD gate before measuring speed. If the dtype is
  hard-wired in the engine, stop at the desk stage and report that.

### Step 4 — gfx1101 hipBLASLt table (prefill only)
- Enumerate the prefill GEMM shapes this model actually uses and
  compare with the existing gfx1103 calibration cases before tuning.
- Expected: prefill 1.2-2.0x, decode ~1.0x. Do not report it as a
  decode improvement.

## Not in this brief

- Persistent prefix KV cache: promising (10-100x on a reused fixed
  prefix's TTFT) but gated on pen's real usage pattern. Do not build.
- Any new kernel work. If a step seems to need one, stop and report.
