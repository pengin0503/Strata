# Stage 0 kvq capture format (`STRKVQ01`)

This is the binary exchange format between the default-OFF engine capture
(`engine/src/inkling2/ink_kvq_dump.h`, wired at the CPU backend's global-visit
K/V seam) and the standalone offline codec tool
(`tools/kvq-codec-eval`, reader in `src/capture.cpp`).

**Status in this run:** the writer and the reader are implemented and reviewed
by code inspection.  No engine binary was built and no real capture exists on
this machine (no GPU, no Inkling model pack).  Every file produced by
`tools/kvq-codec-eval/tests/make_synthetic_capture.py` is labelled
`SYNTHETIC — tool validation only, NOT gate evidence` in its meta record.

## File layout

All integers, `float` and `double` are little-endian IEEE values.  There is no
compression.  A reader must reject a version it does not know; this document is
version 1.

```
magic            8 bytes   "STRKVQ01"
version          u32       1
reserved         u32       0

repeat records:
  type           u32       REC_* below
  flags          u32       0 (reserved, readers ignore)
  bytes          u64       payload size, excluding this 16-byte header
  payload        bytes
  padding        0..7      zero bytes so the next header is 8-byte aligned
```

`bytes` is the payload size only.  Writers pad *after* the payload; readers
must seek to the next 8-byte boundary before the next header.  An unknown
record type is skipped by `bytes` (+ padding), so a newer writer can add
records that an older reader ignores.

### `REC_META = 1`

```
u32 n
repeat n:
  u16 key_len
  u16 val_len
  key bytes (UTF-8)
  val bytes (UTF-8)
```

Required keys written by the engine writer: `format`, `format_version`,
`model`, `prompt`, `build`, `backend`, `n_kv`, `head_dim`, `n_head`,
`n_global_visits`, `chunk_rows`, `max_ctx`, `kv_dtype`, `q_stride`, `kv_dim`,
`q_dim`, `endian`, `note`.  `model` is the pack identifier/tag (or model path
tag); `prompt` is the prompt identifier/tag.  `kv_dtype` is the `KvDtype`
number below (the *actual* engine row format).

### `REC_VISIT = 2`

One record per global visit, written once on the first forward pass that
touches the visit.  There are 8 such visits in Inkling-2 Mini (the other 40
are SWA visits and are not captured).

```
u32 visit              global visit id, 0..47
u32 layer              physical layer index
u32 n_kv               = 8
u32 head_dim           = 128
u32 n_head             = 24
u32 hidden             = 2304 (rows of the o_proj matrix)
u32 wo_rows            = hidden (duplicated field; readers use field 6 if non-zero)
u32 wo_cols            = n_head * head_dim = 3072
u32 d_rel              = 16
u32 rel_extent         = 1024
u32 has_rel            1 when the rel_proj payload follows
u32 reserved           0
u32 reserved           0
u32 reserved           0
f32 wo[wo_rows][wo_cols]        row-major o_proj ("wo_ud") matrix
f32 rel[d_rel][rel_extent]      only when has_rel; row-major rel_logits_proj
```

`wo` is the exact o_proj weight the engine uses (`model.llm.layers.<ip>.attn.wo_ud.weight`,
shape `[hidden][n_head*head_dim]`).  `rel` is the relative-position logit
projection (`...attn.rel_logits_proj.proj`, shape `[d_rel][rel_extent]`).  The
tool needs both to build the V metric and the exact/emulated relative bias.

### `REC_ROW = 3`

One record per (global visit, position).  This is the large record: 8 visits
times the context length.  At context 32K with FP8 rows this is about 512 MiB
(8 × 32768 × (1024 + 1024 + 16) bytes) plus sampled Q rows and about 216 MiB (226 MB) of
o_proj/rel tables; at 128K about 2.1 GiB of rows plus the same tables.

```
u32 visit
u32 pos
u8  dtype                KvDtype: 0 FP16, 1 FP8_E4M3, 2 K8V8, 3 K8V4
u8  flags                bit0 Q present, bit1 rb present, bit2 sink present
u16 reserved             0
u32 kv_dim               n_kv * head_dim = 1024
u32 k_bytes              length of k_raw
u32 v_bytes              length of v_raw
u32 n_ks                 number of K scale floats
u32 n_vs                 number of V scale floats
u32 n_q                  number of Q floats (0 or n_head*head_dim)
u32 n_rb                 number of rb floats (0 or n_head*d_rel)
u32 n_s                  number of sink floats (0 or n_head)

k_raw     k_bytes        engine row bytes (format in dtype below)
v_raw     v_bytes
k_scale   f32[n_ks]
v_scale   f32[n_vs]
q         f32[n_q]       post-l2-clip/post-tau Q, head-major
rb        f32[n_rb]      post-l2-clip/post-tau relative query, head-major
sink      f32[n_s]       learned per-query-head sink logit (pre-softmax)
```

`dtype` and the raw row layout are what the engine's `SlotKvPages` holds; the
tool dequantises it:

| dtype | K bytes | V bytes | K scales | V scales | notes |
| --- | --- | --- | --- | --- | --- |
| 0 FP16 | `kv_dim*2` | `kv_dim*2` | 0 | 0 | raw IEEE half, one row |
| 1 FP8_E4M3 | `kv_dim` | `kv_dim` | 1 | 1 | one FP8 scale per token per K/V |
| 2 K8V8 | `kv_dim` | `kv_dim` | `ceil(kv_dim/64)` | same | int8 rows, per-64 scale |
| 3 K8V4 | `kv_dim` | `kv_dim/2` | `ceil(kv_dim/64)` | `2*ceil(kv_dim/64)` | int8 K, packed u4 V (scale,min per 64); **the tool does not yet implement the K8V4 V branch** and rejects it |

The engine's current exact tier in this branch is `FP8_E4M3` (`--kv fp8`):
K and V are 1 byte/dim plus one 4-byte scale per token, i.e. 2,056 B per visit
per token (16,448 B/token over the 8 global visits).  The programme's Q8 exact
tier is a Stage 2 decision; Stage 0 fits the codec against the rows the engine
actually holds and documents that difference in the results MD.

**Row semantics.**  Rows are the engine's post-processing values, not the
projection outputs: K is after the per-token causal ShortConv and L2 clip; V is
after ShortConv and the per-head RMSNorm; Q is after the per-head L2 clip and
the per-token log-position `tau` scaling (global layers only); `rb` is after the
relative L2 clip and `tau`.  This matters because those are the values the
attention actually sees and the values the codec must reconstruct.  Inkling-2
Mini global attention uses the relative-position bias built from `rb` and
`rel`, not RoPE; “post-RoPE Q” in the brief is read as “the Q the attention
uses”.

**Q sampling.**  The engine writes Q/rb/sink only every `q_stride` positions
(default 1024, env `STRATA_INK_KVQ_DUMP_QSTRIDE`) and always at
`max_ctx - 1`, so the capture contains at least one full-context query.  K/V
are written for every position.  The tool scores the sampled Q rows only.

**Single sequence.**  The format has no slot id.  The backend call site only
captures a forward batch whose tokens all belong to the same slot; the PC
protocol runs one prompt per capture.  A multi-slot batch is skipped rather
than mixed.

### `REC_QACC = 4`

Per (global visit, chunk): the K-metric query second moment, accumulated by
the engine while the chunk fills.

```
u32 visit
u32 chunk                 chunk index = first_pos / chunk_rows
u32 n                     tokens accumulated in this chunk
u32 n_kv                  = 8
u32 head_dim              = 128
f64 qacc[n_kv][head_dim][head_dim]
```

`qacc[kh]` is `sum_t q_t q_t^T` over the query heads that map to KV head `kh`
(`n_rep = n_head/n_kv` heads), using the same post-clip/post-tau Q rows.  The
engine accumulates the lower triangle and mirrors it before writing; the
stored matrix is symmetric and row-major.  The tool uses it directly as
`M_K` for the chunk.  If a capture omits `REC_QACC`, the tool derives an
approximate metric from the sampled Q rows in the chunk and says so in the
results.

### `REC_GACC = 5`

Per (global visit, chunk): the V-metric gate statistic.

```
u32 visit
u32 chunk
u32 n
u32 q_dim                  = n_head * head_dim = 3072
f64 gsum[q_dim]            sum of sigmoid(gate) over the chunk's tokens
```

The tool computes `gbar[j] = gsum[j]/n` and then
`M_V = W_o^T diag(gbar^2) W_o` for each KV head (the `wo` columns of that
head's query heads), matching the reference design.  `gate` is the pre-sigmoid
attention gate the engine stores per query head and dimension.

### `REC_END = 6`

```
u64 rows_written          number of REC_ROW records written
u64 token_visits          sum over visits of positions captured
```

Readers may accept a truncated stream at this point; a capture without
`REC_END` is still usable if the row records are complete.

## Producing a capture on the PC (engine side)

Default OFF.  The gate is one environment variable; when it is unset the
backend holds a null pointer and no allocation, copy or file I/O happens.

```sh
export STRATA_INK_KVQ_DUMP=/data/kvq/prose-32k.kvqcap
export STRATA_INK_KVQ_DUMP_QSTRIDE=1024
export STRATA_INK_KVQ_DUMP_TAG=inkling2-mini
export STRATA_INK_KVQ_DUMP_PROMPT=repo-prose-32k
# reuse the chunked --dump-ref prefill, but keep no logits buffer
export STRATA_INK_KVQ_DUMP_ONLY=1
INK_DUMP_CHUNK=2048 ./strata-inkling --native /models/inkling2-mini.strata \
  --cpu --kv fp8 --ctx 32768 --dump-ref /data/kvq/unused.ref \
  --prompt-ids @/data/kvq/prose-32k.ids
unset STRATA_INK_KVQ_DUMP_ONLY STRATA_INK_KVQ_DUMP
```

`--dump-ref` is used because it already feeds the prompt in `INK_DUMP_CHUNK`
pieces; `STRATA_INK_KVQ_DUMP_ONLY=1` (default OFF) makes it a capture-only
prefill and does not allocate the `n_tok x vocab` logits buffer, which would be
26 GiB at 32K and ~105 GiB at 128K.  Without that variable `--dump-ref` writes
the teacher-forced FP32 logits reference the binding next-token gate needs; the
capture rides on the same forward pass in either mode.  The capture is written
by the CPU backend only.  See the results MD for the exact PC protocol and the
prompt construction.

## Reading a capture (tool side)

```sh
cd tools/kvq-codec-eval
make
./build/kvq-codec-eval eval --capture /data/kvq/prose-32k.kvqcap \
  --resident 4096 --sinks 4 --tail 8192 --chunk 8192 \
  --max-queries 32 --threads 16
```

Output is a **proxy**: attention-distribution KL(exact‖emulated) and
attention-output relative L2, per visit and aggregate, plus attention-argmax
top-1 agreement (not the binding gate's next-token top-1).  It is not the
programme's next-token marginal KLD gate.
