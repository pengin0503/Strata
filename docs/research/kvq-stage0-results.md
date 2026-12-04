# Two-tier KV (kvq) — Stage 0 offline codec tooling and capture path

Date: 2026-12-04
Branch: `ink-opt/twotier-kv` (base `8cc7f6630` + programme brief `8bb4bed10`)
Programme brief: `docs/AGY_BRIEF_TWOTIER_KV.md` (Stage 0)

**VERDICT: PENDING-PC-CAPTURE**

Stage 0 delivered the offline codec tool, a documented capture format, a
default-OFF CPU-backend capture seam, and a ready-to-run PC measurement
protocol.  It did **not** produce a real K/V capture and it did **not** evaluate
the programme quality gate.  This VM has no GPU and no Inkling model pack; the
unmodified engine cannot emit K/V at all, so no gate measurement was possible
here.  No number in this document is gate evidence.  The synthetic numbers are
labelled SYNTHETIC and exist only to show that the tool runs and that the ported
codec reconstructs and scores data as intended.

## 1. What is and is not done

| Item | State |
| --- | --- |
| Standalone codec tool (`tools/kvq-codec-eval/`) | done: builds with system `g++` only, no engine build |
| Codec port: chunk fit, whitening, reverse water-filling, mid-rise steps, encode/decode, code-domain attention | done |
| Capture format (`tools/kvq-codec-eval/CAPTURE_FORMAT.md`) | done |
| Engine capture seam (`engine/src/inkling2/ink_kvq_dump.h` + CPU backend call site) | implemented, default OFF, reviewed by code inspection only (no engine build was run, per the brief) |
| Eval mode: exact vs two-tier proxy attention | done, smoke-tested on synthetic captures |
| Real 32K/128K capture from the inkling model | **not done — no model pack here** |
| Binding next-token marginal KLD gate | **not evaluated — needs the PC capture and, for the true gate, a Stage 2 in-engine emulation** |
| `implementation.patch`, `PROGRESS.md`, `SUMMARY.md` | done |

## 2. Tool description

`tools/kvq-codec-eval/` is a self-contained CPU program with its own Makefile.
It does not include or link the engine, and it does not need a model file.

### 2.1 Codec port (MIT notice kept)

`src/kvq_codec.{h,cpp}` is a port, not a vendored copy, of the MIT-licensed
JetBrains-Hardware/llama.cpp `erokhins/inkling` design
(`src/llama-kvq-codec.{h,cpp}`, `tests/kvq-ref.h`,
`docs/development/kvq-algorithm.md`).  It implements:

1. per-chunk centered moments and a metric-weighted fit:
   - K metric: `M_K = Σ q_t q_t^T` over the chunk's queries (the captured
     `qacc`);
   - V metric: `M_V = W_o^T diag(gbar^2) W_o`, with `gbar` the chunk's mean
     `sigmoid(gate)` (the captured `gacc`);
2. whitening from `M = L L^T` and `L^T Σ L = U Λ U^T`, forward `F = L U`,
   inverse `F^{-1} = U^T L^{-1}`;
3. reverse water-filling integer bit allocation (0..8 bits/coordinate,
   target average 2 bit/dim K and 1 bit/dim V);
4. Gaussian-optimal uniform mid-rise steps and encode/decode in the whitened
   domain;
5. code-domain attention: the inverse transform is pushed onto the query
   (`qt = step ⊙ F^{-T} q`, offset `0.5 Σ qt`, `q·μ`), so a coarse logit is a
   dot product of the stored codes with `qt` plus two scalars, and a coarse
   value block is accumulated in code space and inverse-transformed once per
   chunk.  This is the algorithm-doc §3/§6 path.

The reference's `GGML_KVQ_NO_VGAIN` (RMSNorm-V) path is the default
(`v_gain=false`); the per-token V-gain split is available with `--v-gain` but
Inkling-2 Mini does not use it.

### 2.2 Self-test mode (synthetic only)

`kvq-codec-eval selftest` generates seeded, correlated data at `kv_dim=1024`,
`rows=8192`, fits K at 2 bit/dim and V at 1 bit/dim, encodes/decodes, and reports
reconstruction error, code-domain K score error, attention KL, attention-output
relative L2 and top-1 agreement.  Every line is prefixed `SYNTHETIC` and the
output file is `tools/kvq-codec-eval/selftest-output.txt`.

The synthetic V rows are zero-mean and the attention average is close to
cancellation (output rms / softmax-averaged V rms = 0.015), so the *relative*
attention-output error is large even when the codec is correct.  The self-test
therefore reports that ratio beside the relative error; the meaningful codec
checks in this mode are the K score error, the KL and the top-1 agreement.

### 2.3 Eval mode (proxy, not the gate)

`kvq-codec-eval eval --capture FILE` reads a capture and, for each global visit:

- fits K/V chunk tables from the captured rows and the captured `qacc`/`gacc`
  (falls back to sampled-Q statistics when a capture omits them);
- scores a sampled set of query positions against exact K rows and against the
  code domain;
- emulates the two-tier split: 4 pinned sinks, up to `--resident 4096` exact
  rows per `(visit, kv_head)` chosen by code-domain score, the last
  `--tail 8192` rows exact, and the remaining coarse chunks in code space;
- reports per-visit and aggregate **proxy** metrics: attention-distribution
  KL(exact‖emulated) mean/max and attention-output relative L2 mean/max, plus
  attention-argmax top-1 agreement (not the binding gate's next-token top-1).

Output starts with `PROXY METRICS ONLY - not the programme next-token KLD
gate`.  This is not the binding gate and must not be reported as one.

## 3. Capture format and engine seam

`CAPTURE_FORMAT.md` documents the `STRKVQ01` binary format: magic/version,
self-describing records with a 16-byte header and 8-byte alignment, meta
(model/prompt/build/geometry), one visit record (o_proj and rel-proj tables),
one row per global-visit position (raw engine K/V bytes + scales, sampled Q/rb/
sink), per-chunk `qacc` (K metric) and `gacc` (V metric), and an end record.
K/V are the bytes the engine's `SlotKvPages` actually holds (FP16, FP8 E4M3,
K8V8; K8V4 V is documented as not yet implemented in the tool).  The engine's
current exact tier in this branch is FP8 E4M3 (`--kv fp8`), 2,056 B/visit/token
(16,448 B/token over the 8 global visits); the programme's Q8 exact-tier
decision is a Stage 2 change, and Stage 0 fits against the rows the engine
actually holds.

The seam is the CPU backend only (`engine/src/inkling2/ink_cpu_backend.cpp`),
at the global-visit K/V store and attention query loop:

- `STRATA_INK_KVQ_DUMP=<path>` creates the writer in `CpuBackend::init`; when it
  is unset the member is `nullptr` and there is no allocation, copy or file I/O
  on any path.  `STRATA_INK_KVQ_DUMP_QSTRIDE` (default 1024) controls Q
  sampling; Q is always written at `max_ctx-1` so at least one full-context
  query exists.
- `begin_visit` runs once per global visit and writes the o_proj matrix and
  relative-position projection.
- `on_token` runs after `store_global`, reads the raw page row and its scales,
  and records Q (post-L2-clip/post-tau), the relative vector, the learned sink
  and the pre-sigmoid gate.  It accumulates the per-chunk `qacc`/`gacc`.
- It captures only a batch whose tokens all belong to one slot (the format has
  no slot id); multi-slot batches are skipped rather than mixed.
- The CPU backend was chosen because it exposes host-resident K/V with a few
  lines at the existing store/attention loop; the HIP writer/attention path
  would require touching device buffers and a copy-back, a much larger
  invasion.  Captures are therefore produced from a CPU-backend run; that is
  the same K/V geometry and the same codec inputs, at CPU speed.

The seam was reviewed by code inspection only.  No engine build or run was
performed in this run, as the brief forbids it.

## 4. Synthetic validation numbers (NOT gate evidence)

### 4.1 Self-test (`selftest-output.txt`, SYNTHETIC)

`kvq-codec-eval selftest --dim 1024 --rows 8192 --seed 12345 --threads 8`
(system `g++`, OpenMP, ~52 s on this VM):

| Metric | Value |
| --- | --- |
| K bit allocation | 2.0000 bit/dim (target 2.0) |
| V bit allocation | 1.0000 bit/dim (target 1.0) |
| K reconstruction rel-L2 / M-weighted | 0.101150 / 0.010658 |
| V reconstruction rel-L2 / M-weighted | 0.317407 / 0.199490 |
| Packed code size / roundtrip | K 256 B/row (vs 1024 unpacked), V 128 B/row (vs 1024), both roundtrip ok |
| Code-domain K score vs exact dot rel-L2 | 0.011466 (raw dot; attention uses `1/√d`) |
| Attention KL(exact‖codec), mean / max | 0.00004630 / 0.00008415 |
| Attention-output rel-L2, mean / max | 0.26578570 / 0.34064128 |
| Output rms / softmax-averaged V rms | 0.015101 (synthetic cancellation) |
| Attention top-1 agreement | 16/16 = 1.0000 |

The high V reconstruction error and the high relative output error are expected
for a zero-mean 1-bit V at this synthetic distribution; the attention
distribution itself is reconstructed to 4.6e-5 mean KL and the top-1 is exact.
This is tool validation, not a quality prediction for the model.

### 4.2 Eval smoke test (`eval-smoke-output.txt`, SYNTHETIC)

A synthetic FP8 capture (8,192 positions, 2 visits, chunk 2,048, tail 2,048,
resident 512, Q stride 512, 8 scored queries) produced:

| Metric | Value |
| --- | --- |
| K reconstruction rel-L2 / M-weighted | 0.165102 / 0.075872 (exact tier is synthetic FP8) |
| V reconstruction rel-L2 / M-weighted | 0.218584 / 0.211373 |
| Attention KL mean / max | 0.002693 / 0.129532 |
| Attention-output rel-L2 mean / max | 0.002699 / 0.133253 |
| Top-1 agreement | 384/384 |
| Tool's proxy band (heuristic) | proxy-PASS |

This only shows that the eval driver reads the format, fits, scores, emulates
the resident/tail split and writes the metrics.  It is not a result about
Inkling-2 Mini.  The synthetic capture is generated by
`tests/make_synthetic_capture.py`, which labels its meta
`SYNTHETIC-tool-validation-only`.

## 5. No real capture, no gate

There is no Inkling model pack and no GPU on this VM.  The engine's
`--dump-ref` dumps teacher-forced FP32 **logits only**; it does not dump K/V.
Therefore:

- no real K/V rows exist in this worktree;
- no 32K/128K capture was produced;
- the Stage 0 gate (next-token marginal KLD) was **not evaluated**;
- the proxy bands were **not** applied to real data.

The next section is the protocol that produces those numbers on the PC.

## 6. PC measurement protocol

### 6.1 Prerequisites

- A checkout of this branch on the PC, with the Inkling-2 Mini pack and its
  tokenizer.
- CPU build of the engine (`strata-inkling`) and a CPU large enough for the
  context.  The capture path is CPU-only by design.
- Python 3 with `numpy` (for the synthetic helper only) and the tokenizer
  library used to produce ids (`tokenizers` for the exported
  `tokenizer.hf.json`; use the model's normal tokenizer/chat template).

### 6.2 Build the standalone tool

```sh
cd tools/kvq-codec-eval
make -j"$(nproc)"
./build/kvq-codec-eval selftest --dim 1024 --rows 8192 --seed 12345 --threads 8
```

Expected: about 40 s on a modern x86 CPU; the output is SYNTHETIC.

Build the engine with the CPU preset (this is the PC step; not run here):

```sh
cd engine
cmake --preset cpu-check
cmake --build build/cpu-check --target strata-inkling -j"$(nproc)"
```

### 6.3 Build the prompts from this repo

The engine takes token ids (`--prompt-ids`), not text, so tokenize first.  The
character counts below are approximate; token counts depend on the model
tokenizer (roughly 4 chars/token for prose, 3.5 for code).  Trim or pad to
exactly `--ctx` ids with the tokenizer and record the exact count.

**Prose, 32K.** Use the first ~128 KB of `docs/DETAILS.md` (207 KB total), or
concatenate `docs/DETAILS.md` with `docs/BATCHING.md` and take the first
~128 KB.

**Prose, 128K.** Concatenate (about 508 KB):

```sh
cat docs/DETAILS.md docs/BATCHING.md docs/TERMINAL.md docs/SETTINGS.md \
    docs/AMD_HIP.md docs/DEVELOPER_INTEGRATION_HANDOFF.md > /data/kvq/prose.txt
```

**Code, 32K.** Concatenate and take the first ~128 KB:

```sh
cat engine/src/inkling2/ink_cpu_backend.cpp engine/src/inkling2/ink_main.cpp \
    engine/src/inkling2/ink_batch.h > /data/kvq/code.txt
```

**Code, 128K.** Concatenate (about 550 KB) and take the first ~512 KB:

```sh
cat engine/src/inkling2/ink_cpu_backend.cpp engine/src/inkling2/ink_main.cpp \
    engine/src/inkling2/ink_serve.h engine/src/inkling2/ink_batch.h \
    engine/src/inkling2/ink_manifest.h tools/check_cuda_spills.py \
    engine/include/strata/quant/strata-quant-common.h \
    engine/include/strata/core/expert_source.hpp > /data/kvq/code.txt
```

Tokenize (example; adjust to the tokenizer available on the PC):

```sh
./engine/build/cpu-check/strata-inkling --export-tokenizer /models/inkling2-mini.strata /data/kvq/tok
python3 - <<'PY'
from tokenizers import Tokenizer
t = Tokenizer.from_file("/data/kvq/tok/tokenizer.hf.json")
ids = t.encode(open("/data/kvq/prose.txt").read()).ids
ids = ids[:32768]                      # or 131072
open("/data/kvq/prose-32k.ids", "w").write(" ".join(map(str, ids)))
print(len(ids))
PY
```

If a corpus is shorter than the target after tokenization, append another file
from the list and retokenize.  Use the **same token ids** for the reference and
the capture run; the prompt id list is the unit of comparison.

### 6.4 Capture at 32K (one prose and one code prompt)

```sh
mkdir -p /data/kvq
export STRATA_INK_KVQ_DUMP_QSTRIDE=1024
export STRATA_INK_KVQ_DUMP_TAG=inkling2-mini
export STRATA_INK_KVQ_DUMP_PROMPT=repo-prose-32k
export STRATA_INK_KVQ_DUMP=/data/kvq/prose-32k.kvqcap
export STRATA_INK_KVQ_DUMP_ONLY=1
INK_DUMP_CHUNK=2048 ./engine/build/cpu-check/strata-inkling \
  --native /models/inkling2-mini.strata --cpu --kv fp8 --ctx 32768 \
  --dump-ref /data/kvq/unused.ref \
  --prompt-ids @/data/kvq/prose-32k.ids
unset STRATA_INK_KVQ_DUMP_ONLY STRATA_INK_KVQ_DUMP
```

`STRATA_INK_KVQ_DUMP_ONLY=1` is a default-OFF capture-only prefill mode in
`cmd_dump_ref`: it keeps no `n_tok x vocab` logits buffer (26 GiB at 32K,
~105 GiB at 128K) and does not write the reference file.  Omit it when the same
run should also produce the binding gate's `--dump-ref` reference.

Repeat with `STRATA_INK_KVQ_DUMP_PROMPT=repo-code-32k`,
`STRATA_INK_KVQ_DUMP=/data/kvq/code-32k.kvqcap`, `--prompt-ids
@/data/kvq/code-32k.ids`.

### 6.5 Capture at 128K

Same commands with `--ctx 131072`, the 128K id files and `/data/kvq/*-128k.*`
paths.  `INK_DUMP_CHUNK=2048` keeps prefill memory bounded and
`STRATA_INK_KVQ_DUMP_ONLY=1` keeps the logits buffer out of the run.  The
capture is about 2.5 GB per 128K prompt (rows dominate) and about 0.8 GB at
32K (the 8 o_proj tables alone are ~226 MB); make sure `/data` has room for
both plus any reference logits.

### 6.6 Evaluate

```sh
cd tools/kvq-codec-eval
./build/kvq-codec-eval eval --capture /data/kvq/prose-32k.kvqcap \
  --resident 4096 --sinks 4 --tail 8192 --chunk 8192 \
  --max-queries 32 --threads "$(nproc)" | tee /data/kvq/prose-32k.eval.txt
```

Repeat for the code-32K, prose-128K and code-128K captures.  The tool prints
per-visit and aggregate proxy metrics and a `VERDICT: PENDING-PC-CAPTURE` line.
The output is a proxy; keep it separate from the gate result.

**Expected runtimes (estimates, not measured).**  Capture is dominated by the
CPU prefill: roughly 10–30 min per 32K prompt and 1–3 h per 128K prompt on a
many-core x86 CPU, plus 0.8/2.5 GB of writes.  Eval is roughly 5–15 min for a
32K capture and 30–90 min for 128K with 16+ threads, dominated by exact and
code-domain scoring over 8 visits and the resident-set search; `--max-queries`
and `--limit-pos` are the knobs if it is too slow.  These are estimates to
plan the PC session, not benchmark results.

### 6.7 Proxy bands (heuristic, NOT the gate)

Use these only to triage before the binding gate:

- **proxy-PASS**: mean attention KL ≤ 0.005 **and** mean attention-output
  relative L2 ≤ 3%.
- **proxy-KILL**: mean attention KL > 0.020 **or** mean output relative L2 >
  10%.
- between: **proxy-MARGINAL**.

These are coordinator-set heuristics.  They are not the programme gate and
must be labelled as such in any report.

### 6.8 Binding gate procedure

The binding gate is the **next-token marginal KLD** of the emulated two-tier
path against the exact path, same weights, at 32K and 128K: ≤ 0.006 PASS,
> 0.010 KILL, between MARGINAL; top-1 ≥ 98%.

Stage 0 cannot produce it, because the engine has no kvq emulation yet.  The
procedure for Stage 2 planning:

1. Produce a gate-OFF reference with the unmodified engine:
   `--dump-ref /data/kvq/<prompt>.ref` on the same token ids, `--kv fp8`.
   (This is the logits-only reference described in the coordinator findings.)
   `cmd_dump_ref` holds the whole `n_tok x vocab_unpadded` logits array while it
   runs: 26 GiB at 32K and ~105 GiB at 128K, on top of the model.  If the PC
   cannot hold that, the 32K gate can still run; the 128K reference needs a
   streaming/windowed dump (a Stage 2 item), not a bigger swap file.
2. Build the Stage 2 in-engine emulation of the two-tier path (or an offline
   logits reconstruction that can be run through the same `--kld-eval`).
3. Run the emulated path with the same prompt and `--kld-eval
   /data/kvq/<prompt>.ref`; the engine's `--kld-eval` compares the live run's
   logits against the reference and prints mean KLD and top-1.
4. Report mean KLD and top-1 for each prompt/length; apply the ≤0.006 / >0.010
   bands exactly.  Do not substitute the Stage 0 proxy metrics for this.

The Stage 0 proxy metrics are useful to catch a broken codec before spending
Stage 2 engineering time, but they do not measure next-token distribution
shift and cannot pass or kill the programme.

## 7. Limits and risks

- The exact tier in the capture is the engine's FP8 KV, not the programme's
  chosen Q8 exact tier.  The codec is fitted to FP8-dequantised rows; the Q8
  decision will change the exact-row error and the memory budget slightly
  (16,448 vs 16,384 B/token global) and should be re-measured in Stage 2.
- The capture is CPU-backend only.  K/V statistics are the same geometry, but
  CPU and GPU numerics differ in rounding; the gate run must use the backend
  the deployment targets.
- The capture format has no slot id, so the protocol is one prompt per capture.
- The eval's resident-set selection and tail boundary are an emulation of the
  reference policy, not the reference's exact LRU/prefetch schedule.  The
  metrics are a proxy by construction.
- K8V4 V rows are not decoded by the tool; use `--kv fp8` or `--kv fp16` for
  Stage 0 captures.
- The synthetic self-test's V distribution is deliberately not model-like; its
  relative output error is not a prediction.

## 8. Verdict

No real capture exists yet; the Stage 0 gate is not evaluated.  The tooling,
format, capture seam and PC protocol are ready for the PC run.

**VERDICT: PENDING-PC-CAPTURE**
