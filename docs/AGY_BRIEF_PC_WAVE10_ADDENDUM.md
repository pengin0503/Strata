# AGY Brief — Wave 10 Addendum: resident-experts A/B + Step X upstream comparison

Position in the flow: run this **after** PR #3 → #4 → #5 → #6 are merged into
`rx7800xt-opt` and the V7 runbook's **Stage 0** (w9_final baseline fixation) is
complete, **before** runbook Stage 1. These are the two measurement-only items
from `docs/AGY_BRIEF_PC_WAVE10.md` that the V7 runbook does not cover. They do
not conflict with the runbook; they complete its baseline picture.

Standing rules (same as every wave): run through without stopping between
items; two-failure stop per item (record and move on); `ink_*` diff must be
0 lines; full measurement suites only at the checkpoints named below;
per-item results appended incrementally to
`docs/research/qwen4-wave10-addendum-results.md`; finish with `TASK_DONE`
(or `TASK_BLOCKED` with the reason).

Baseline for all comparisons: `w9_final` as fixed in runbook Stage 0
(32K decode JA 112.49 / code 139.40 tok/s class; record the Stage 0 actuals
and use those).

## Item A — `--resident-experts` zero-code A/B (RAM / SSD)

No code changes. Launch-configuration A/B only, measured with
`tools/bench/strata_wave_bench.py` (working set, peak system RAM, SSD read
bytes during decode, tok/s). Configurations, in order:

1. `w9_final` as-is (Stage 0 numbers may be reused if measured with the
   same tool; otherwise re-measure).
2. `w9_final` + `--resident-experts`.
3. Config 2 + PLE probe / SSD keepalive OFF (per Wave 10 brief Phase 0:
   `STRATA_PLE_PROBE` unset, SSD keepalive disabled).
4. Config 3 + PLE row-cache expansion (per Wave 10 brief Phase 0 values).

Per config record: Working Set, Peak System RAM, decode SSD read bytes,
32K JA / code tok/s, ΔKLD vs baseline.

Gates:
- Decode regression > 1% vs baseline → that config is rejected.
- Decode SSD read bytes must not increase vs baseline.
- Adopt the best passing config as the default in the desktop run config
  (keep a backup of the previous JSON) and state the adopted config in the
  results doc. The Neon audit estimates (Working Set ~14.9 → ~6.5–7.0 GiB)
  are estimates — report measured values only.

## Item B — Step X: upstream q4-lite same-machine comparison (record only)

Purpose: establish where the official engine (Strata app v0.2.27,
`strata-q4-lite`) actually wins or loses against the fork on THIS machine
(RX 7800 XT, 32 GB RAM), with the SAME weights (Unsloth UD-IQ3_S GGUF).

1. Back up `%LOCALAPPDATA%\Strata\install\strata-qwen4-35b-a3b-ud-iq3_s.json`.
2. Update the Strata app to v0.2.27 and install the official Qwen4 GGUF
   model entry pointing at the existing UD-IQ3_S files.
3. Measure with the official engine: 32K JA / code decode tok/s, 16K
   prefill tok/s, RAM / VRAM at load, and a 512K-context load check
   (loads or fails — record which).
4. Record everything in `docs/research/qwen4-wave10-stepx-upstream.md`,
   side by side with the fork's w9_final numbers.
5. Restore / verify the fork run config (checkRunConfig ok) so the desktop
   app still launches the fork build.

No fork code changes may result from this item in this wave; findings are
input to later waves only.

## Completion

Commit the two results docs (and the run-config change if Item A adopts a
new default) on `rx7800xt-opt`, then report `TASK_DONE` with: Item A adopted
config + measured RAM/SSD/speed deltas, Item B headline comparison lines.
