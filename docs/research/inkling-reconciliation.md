# Reconciliation — inkling-ceiling.md vs settled DFlash 2 work (2026-12-02)

Read-only reconciliation, 2026-12-03. No code changed, no builds.
Sources: `~/workspace/strata-fork-work4` (Strata 0.2.24 / engine 0.1.70),
`~/workspace/goals/inkling-2-mini-uncensored-model-for-strata/files/`
(cited as PLAN = `RX7800XT最適化計画.md`, REC = `Inkling2Mini-Strata推奨モデル.md`,
PCV = `agyプロンプト-PC検証.md`), `~/memory/2026-12-03.md`, and the ceiling
report itself (`~/workspace/llm-100x/inkling-ceiling.md`, cited as CEIL).

**Headline: the ceiling report's #1 recommendation (CEIL §2.1, §4 #1 —
"DSpark enable-and-measure") is a rediscovery of settled work and must be
withdrawn. Speculative decoding on this stack is DFlash 2, it is already
placed, enabled by design, and measured. The same applies to the report's
#3 (hipBLASLt table for Inkling), which prior verification already closed
as inapplicable. What genuinely remains open is much smaller — see §3.**

---

## 1. Claim-by-claim verdicts

### Claim 1 — The Abiray dspark GGUF is NOT used by Strata 0.2.23; the
speculative drafter is DFlash 2 (`dflash2.safetensors`; single-file source
`strata-engine/Inkling-2-Mini-DFlash2-mix.safetensors`, ~0.55 GB)

**VERDICT: CONFIRMED**, with one loader-level nuance that does not change
the conclusion.

Engine source (0.1.70 tree, work4):

- `engine/src/inkling2/ink_backend.h:18-20` — "DFlash 2 is the only drafter
  of Inkling 2 Mini on every GPU backend (owner, 2026-11-26): a model
  file's embedded DSpark is not used there… `STRATA_INK_DRAFTER=dspark`
  asks for the dormant DSpark code by name on the others (measurements)."
- `engine/src/inkling2/cuda/ink_dflash2_path.cuh:19-21` — "The drafter when
  STRATA_INK_DRAFTER is not set: DFlash 2, the only drafter of Inkling 2
  Mini (owner decision 2026-11-26)… Without its sidecar file
  (dflash2.safetensors beside the model, or STRATA_INK_DFLASH2) the run
  has no drafter, and the engine says so; it does not fall back to DSpark.
  The DSpark code is dormant: only STRATA_INK_DRAFTER=dspark selects it."
- Same file, `df2_resolve_path()` — the sidecar names actually searched:
  `/dflash2.safetensors`, `/Inkling-2-Mini-DFlash2.safetensors`,
  `/Inkling-2-Mini-DFlash2/model.safetensors`,
  `/Inkling-2-Mini-DFlash2/dflash2.safetensors`.
- `engine/src/inkling2/cuda/ink_dspark.cuh:1266-1267` — at runtime the
  engine prints `[InkDFlash2] this run has no drafter (DFlash 2 is the
  only drafter and it is not used here: …; STRATA_INK_DRAFTER=dspark
  selects the dormant DSpark)` rather than falling back.
- `engine/src/inkling2/cuda/ink_runner.cuh:594` and `:1544` — DSpark
  weights are mapped only when `df2_dspark_selected()` (i.e.
  `STRATA_INK_DRAFTER=dspark`); otherwise "DFlash 2 is the drafter".

Nuance: the GGUF loader *can* discover and parse a companion file —
`engine/src/inkling2/ink_gguf_loader.h:863-879` auto-discovers
`dspark-*.gguf` / `mtp.safetensors` in the model directory and loads its
tensors into the manifest. Parsing is not use: per the runner lines above,
those weights stay off the card unless DSpark is explicitly selected.
CEIL §2.1's statement that "the Abiray pack ships a drafter file… so this
is an enable-and-measure item" mistakes a parsed-but-dormant file for an
available feature.

Settled docs agree: REC:72 — "ドラフターなし（DSpark は 0.2.23 で不使用、
DFlash 2 未導入）" (about the pre-DFlash baseline); PLAN:111 — "旧 DSpark
は 0.2.23 で不使用。DFlash 2 は RDNA 系で自動有効化される設計で、必要
ファイルは 0.55 GB の1個のみ"; PLAN:112 — the source file is
`strata-engine/Inkling-2-Mini-DFlash2`'s
`Inkling-2-Mini-DFlash2-mix.safetensors`, 551,600,700 bytes (HF-verified);
PLAN:115 — that mix file is Strata's official converted copy, SHA-256
pinned. PLAN:114 records pen's PC confirming the app recognised it as
`dflash2.safetensors` beside the model.

Version note: the settled docs describe pen's installed app 0.2.23; the
source verified here is the 0.1.70-engine tree (app 0.2.24 checkout). The
owner decision in the code is dated 2026-11-26, i.e. it predates both.

### Claim 2 — DFlash 2 was already measured on pen's fork:
code ~79.9 tok/s, chat ~56.5 tok/s

**VERDICT: CONFIRMED.**

PLAN:175-184, final score table (final build `85b1bacb`, IQ3_S / KV fp8 /
DFlash 2): "probe DFlash 2（code / chat） | 72.8 / 45.7 | **79.91 / 56.47**".
An earlier stage shows the same series mid-optimisation (PLAN:26:
DFlash 2 decode 72.8・45.7 → 75.9・51.7, KV fp8 + 64K, selfcheck PASS),
and a 128K probe pair exists too (PLAN:52: 128K probe DFlash 2 86.49 /
59.07). CEIL never mentions any of these numbers; its §2.1 forecast of
"1.3–1.9× if DSpark is not already active" is forecasting a gain whose
local equivalent (DFlash 2 over plain probe, 49.8/49.7 → 79.91/56.47 at
the same build's probe row, PLAN:183-184) is already banked.

### Claim 3 — A3 sweep: STRATA_INK_DFLASH2_MARGIN 1.00–1.20, default 1.0
was best — settled negative, do not re-sweep without new evidence

**VERDICT: CONFIRMED.**

PLAN:51 — "A3（DFlash 2 の `STRATA_INK_DFLASH2_MARGIN` スイープ
1.00〜1.20）: **既定 1.0 が最良**で変更不要（否定結果として確定）"
(recorded under "PC 側 Phase 2 の結果（2026-12-02、agy 実測）").
Corroborated by `memory/2026-12-03.md:12`: the one usable idea from the
external DSpark report (adaptive pausing) "already exists in the DFlash 2
control logic and was swept in A3".

### Claim 4 — External llama.cpp DSpark PR #32773 was assessed mostly
inapplicable on 2026-12-02 (double-counts DFlash 2 gains)

**VERDICT: CONFIRMED as a recorded assessment; nothing in the local
sources contradicts it.**

`memory/2026-12-03.md:12` (the 2026-12-02 assessment, recorded verbatim):
PR #32773 ("Inkling2 DSpark: measured fixes for 16 GB cards") is real but
an unmerged draft targeting the `pwilkin/inkling2-dspark` branch — not
mainline, not Strata. Its implied +68% on pen's plain ~52.7 tok/s
double-counts gains already held via DFlash 2 (code ~79.9 / chat ~56.5).
llama.cpp's own merged Inkling path (#32694) measured only ~35 tok/s
tg128 on Vulkan, below the current fork. The "switch to IQ2_S" element is
impossible for pen's model (GSQ-RCO mixed quant; no Abiray IQ2_S build),
and its "99.2% quality" / "105 tok/s theoretical" figures were unsourced.
Conclusion recorded there: "No DSpark work to start on the basis of that
report." The PR is not in the local tree (it is a llama.cpp PR), so this
verdict rests on that record plus the DFlash 2 measurements in Claim 2,
which independently establish the double-counting.

---

## 2. What was the 51.6 tok/s baseline?

**Most plausible reading: PLAIN (non-speculative) decode from the
engine's built-in bench at 4096 prompt — not a DFlash 2 number, and
DSpark cannot be in it at all in any default configuration.**

Evidence:

- 51.6 appears exactly once in the settled record: PLAN:181, final score
  table — "bench 4096 Prefill / Decode | 1,391.9 / 42.5 | 2,144.9 /
  **51.6**". The same table lists DFlash 2 separately as a *probe* row
  (PLAN:184: 79.91 / 56.47). If 51.6 were a drafted number, the table
  would be double-listing the same quantity at two very different values.
- The earlier stage table uses the same separation explicitly:
  PLAN:25 "デコード（プレーン）: 42.5 → 50.8" vs PLAN:26 "DFlash 2
  デコード: 72.8・45.7 → 75.9・51.7". The bench decode row is the plain
  series throughout.
- The 2026-12-02 DSpark assessment independently calls pen's baseline
  "plain 52.7 tok/s" (`memory/2026-12-03.md:12`) — a nearby variant of
  the same plain bench series.
- The pre-optimisation app baseline was also drafter-free by
  construction: 44.2 tok/s with "ドラフターなし" (PLAN:4; REC:72).

Caveat (why this is "most plausible", not proven): the final table's
header describes the run configuration as "IQ3_S / KV fp8 / DFlash 2"
(PLAN:175) — the sidecar was present in the configuration — and no local
source documents whether the built-in `--bench-tg` path itself engages
the drafter. The table structure says no; a log line would prove it.

**The single PC-side log line that resolves it:** the engine's load-time
drafter verdict in the `--bench-tg 32` run's log — either the negative
form printed by the engine itself, `[InkDFlash2] this run has no
drafter (…)` (`ink_dspark.cuh:1267`; the related residency form is
"DFlash 2 not loaded: it would move part of the model off the card",
PLAN:116), which proves the bench was plain — or a DFlash 2
acceptance/length summary for the same run, which proves it was drafted.
One run, one line, no settings changed.

Note what this does to CEIL: its §1.4/§3 framing ("51.6, DSpark state
unknown, honest stack 51.6 → ~79 tok/s with DSpark") accidentally
re-derives the already-measured DFlash 2 probe numbers (~79.9 code) as a
hypothetical future gain. The 2–4× headroom arithmetic in CEIL §1 is
about the *plain* series and is not itself invalidated — but the
speculative row of its stack is already spent.

---

## 3. Corrected shortlist

### Removed (settled / refuted — do not reopen without new evidence)

| Item (as in CEIL) | Why removed | Evidence |
|---|---|---|
| DSpark enable-and-measure (CEIL §2.1, §4 #1) | DSpark is dormant by owner decision; the drafter is DFlash 2, already placed and measured (79.91 / 56.47) | §1 Claims 1–2 above |
| Any DFlash 2 margin re-tune | A3 sweep settled: default 1.0 best | PLAN:51 |
| llama.cpp DSpark PR #32773 transfer | Assessed inapplicable 2026-12-02; double-counts DFlash 2 | `memory/2026-12-03.md:12` |
| gfx1101 hipBLASLt table for Inkling (CEIL §2.5, §4 #3) | **Inapplicable to the Inkling binary**: `STRATA_HIPBLASLT_TUNING` is read only by the Qwen `strata.exe`; `strata-inkling.exe` does not reference it, and forcing `STRATA_HIPBLASLT=1` measured **−28%**. The Phase 1 brief for it was discarded (kept for Qwen only). In the HIP backend source the hipBLASLt runner is default-OFF on RDNA3 and ON only on RDNA4 (`engine/src/inkling2/hip/ink_hip_blaslt.hpp:58-62`). CEIL's gfx1103/rocBLAS evidence is from other paths and does not transfer. | PLAN:43; `ink_hip_blaslt.hpp:58-62` |

### Still genuinely open, re-ranked

**#1 — Graph / KV-pool residency at 128K (the "pre-sized vs left lazy"
question).** The last unconfirmed item from the `c093f0d3` KV pre-sizing
change: at 128K the pre-size needs ~3.8 GiB free and may be refused, in
which case the graph re-capture hitches remain (PLAN:60). CEIL §2.4's
"graph residency" caveat is the same item. A full PC verification prompt
already exists (PCV:43,48,59).
*Cheapest next step:* one PC run capturing two log lines verbatim —
`[ink-hip] Global KV pools pre-sized: …` or `[ink-hip] Global KV pools
left lazy (…)` (and the SWA equivalent). **Needs pen's PC: yes** (a
single run; no build, no settings search).

**#2 — Conversation prefix-cache miss diagnosis.** CEIL §2.2 assumed
"KV pools are per-session today, new plumbing needed" — but the app
already has a conversation cache with prefix reuse, and it was measured
missing often: 5 hits / 16, 11 consecutive zero-reuse, miss cost 20–67 s
vs 2.2–4.8 s on hit (PLAN:154). The open question is *why* it misses
(new chat / history edit / system-prompt change / restart), which the
plan already ranked as the highest-value zero-cost item (PLAN:157-162).
Its answer also decides whether any persistent-prefix work (CEIL §2.2)
is worth anything at all.
*Cheapest next step:* one controlled PC observation — same chat, two
consecutive sends, no settings change; record whether the second send's
reuse is non-zero. **Needs pen's PC: yes** (observation only).

**#3 — KV below fp8 on HIP: desk verdict first, likely closed.**
Sharper than CEIL §2.3/§4 #2 framed it: on HIP there is currently **no
sub-fp8 KV mode to scope**. `docs/INKLING_KV.md:18-19` — `k8v8` (int8,
same bytes as fp8) is refused on HIP and the launcher converts it to
fp8; `k8v4` (int8 K + 4-bit V) exists on CUDA/CPU only, is opt-in only,
and its KL is ten times fp8's. So the ~1.1–1.2 GiB VRAM saving CEIL
projects would require a *new HIP KV dtype implementation* plus the KLD
gate — a build project, not a configuration/scoping task, and it sits
against the training-determined-KV caution CEIL itself raised.
*Cheapest next step:* desk-only confirmation in
`engine/include/strata/core/ink_kv_rule.hpp` and the HIP backend's KV
dtype handling that no hidden 4-bit path exists on HIP; then stop
unless pen explicitly commissions the kernel project. **Needs pen's
PC: no.**

Already briefed elsewhere (not part of this shortlist): A2 loop-controller
fusion and the remaining quant-type fast paths remain in the fork roadmap
(PLAN:59, `docs/RX7800XT_NEXT_ROADMAP.md` §5) with their own briefs; the
ceiling report adds nothing new there.

---

## 4. Draft replacement text for the brief's Step 1 and Step 2

For `docs/AGY_BRIEF_DSPARK_KV.md` (local copy
`~/workspace/llm-100x/AGY_BRIEF_INKLING.md`). Draft only — the brief
itself has NOT been edited. The brief's title and "What the research
established" section also need a matching fix (DSpark bullet out,
DFlash 2 settled facts in); that is outside the requested Step 1/2 scope
but should ride along with any edit.

```markdown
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
```

---

## 5. What survives of the ceiling report

- §1 ceiling arithmetic (215–250 tok/s short-context bound, ~22% of peak
  for the plain series, 100× decode physically impossible): unaffected —
  it was always about plain decode, and §2 above confirms 51.6 is the
  plain series.
- §2.4 fusion/graph seams (1.01–1.03×, A2 0.15–0.4 ms): consistent with
  the fork roadmap's corrected A2 estimate (PLAN:59); already briefed.
- §2.2 persistent prefix KV: the *idea* survives only as the question
  behind shortlist #2 — the app-level cache exists and its miss rate,
  not new plumbing, is the open problem.
- §2.1, §2.5, §4 #1 and #3, and the §3 "honest stack" (which spends the
  speculative gain a second time): superseded by this reconciliation.

TASK_DONE
