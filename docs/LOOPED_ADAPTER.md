# Looped Qwen3.8-Flash-Next Adapter (`--loop-adapter`) — pen's Sync engine

Opt-in support for running **Looped `Qwen3.8-Flash-Next`** adapters inside pen's Sync
engine (the `sync-engine-gfx1101` / Sync-M fork). The semantic reference is
`alesha-pro/Strata` branch `feat/looped-qwen4exp` @ `aebf1cf`, file
`docs/LOOPED_ADAPTER.md`. This file states the **pen-side scope** and every deviation.

When `--loop-adapter` is omitted the engine runs exactly its stock 48-layer path:
same schedule (0..47), same state allocations, same outputs. The feature is
**default-OFF** and only these three flags can enable it. No environment variable
turns it on.

## CLI options

- `--loop-adapter FILE` — the adapter `.safetensors` checkpoint. An optional sibling
  `<stem>.json` (from the same directory) supplies `core_start`, `core_end`,
  `coda_lora_layers`, `t_max`, `lora_alpha`, `per_pass_conditioning`, `mode`.
- `--loop-passes N` — recurrent passes `T` over the core layers `[core_start, core_end)`
  (default `2` when `--loop-adapter` is set; range `2..8`). Out-of-range values are refused
  at startup with a message. `--loop-passes` **without** `--loop-adapter` is a startup
  error here (the reference silently ignores it; the brief requires an error or a warning,
  and an error is clearer). `--loop-cd-omega` without the adapter is an inert no-op with a
  one-line note.
- `--loop-cd-omega F` — optional ratio-preserving LoopCD-Hidden weight applied after the
  final recurrent pass (default `0.0`).

## Architecture & memory (single GPU, fixed T)

- **Zero base-weight edits, zero duplication.** Extra core passes (`p = 1 .. T-1` over
  layers `[16, 32)` for the published checkpoint) reuse the exact same quantized dense
  weights, VRAM expert cache and RAM-offloaded Sync v6 experts as pass 0. The loop wraps
  pen's existing per-layer execution (including the native-pack expert path); it does not
  replace it.
- **Per-pass isolated state.** `SessionState` carries distinct GDN recurrent/conv rows
  (`+(T-1) * 12`) and QSA KV/indexer rows (`+(T-1) * 4`) for the extra core passes.
  Each pass reads and writes only its own rows. Chunked prompt prefill fills **every**
  pass's rows (a pass prefill skipped would read empty state at decode).
- **Bit-faithful FP32 recurrence and LoRA math** (copied from the reference, no summation
  reordering, no precision "optimisation"):
  - `HCWorkspaceEntry` — 4-stream grouped RMSNorm (`eps = 1e-6`), RMS-matched anchor
    interpolation, pre-folded `(pass, remainder)` low-rank entry gate. It runs at the
    first core layer of every extra pass `p >= 1` (the reference calls this entry index
    `pass - 1`, i.e. 0-based among the extra passes).
  - `HCCrossPassMixer` — per-step 4-stream grouped RMSNorm plus a low-rank cross-pass
    delta with pre-folded `gamma` / `delta_kappa`; runs before every step of every extra
    pass.
  - Pre-folded per-pass LoRAs on all core projections: GDN `qkv/z/a/b/out`, QSA
    `q/k/v/o`, MoE router `gate`, shared-expert `gate/up/down`.
  - Coda LoRAs on layers `[core_end, core_end + coda_lora_layers)` (`32..39` for the
    published checkpoint).
  - `LoopCD-Hidden` after the final pass only when `--loop-cd-omega != 0`.
  - Adapter VRAM footprint: ~268 MiB FP32 for `T = 2`.
- **Both paths covered:** chunked prompt prefill and graph-captured decode.
- **Fixed T only.** There is no dynamic / adaptive pass-count switching.

## Interactions

- While the adapter is loaded, `STRATA_SIDE_MIXER` is forced off (the reference does the
  same): the per-pass LoRAs read the side branches' inputs and the extra passes must keep
  one deterministic order.
- `--batch > 0` is refused at startup (the reference stops there too). The adapter requires the
  **native Sync pack** decode path (`--native` + `--pack`, `expert_layout().native`): the legacy
  non-native token loop in `generate.cpp` is a different decode path with no loop hooks, so it is
  refused at startup rather than silently running the stock 48-layer forward.
- A layer split / multi-GPU run is refused at startup. The reference supports a cyclic
  layer-split itinerary (cuts inside the core, visits hopping between GPUs); that is **out
  of scope** for this single-GPU fork. `--pipeline-windows` needs a layer split, so it is
  already inert for the supported path.
- The per-pass GDN/QSA rows make the batched commit (`STRATA_COMMIT_BATCH`) path wrong
  (it assumes one contiguous base range); while the adapter is loaded, the commit runs the
  per-step form for every schedule step. This is a performance-only choice; the arithmetic
  is the same.
- The QuantLab per-layer read-ahead (`STRATA_QL_GPU_AHEAD`, `STRATA_QL_PREFETCH`,
  `STRATA_QL_PREDICT_STATS`) is disabled while the adapter is loaded: it predicts the
  *next physical layer's* routing, and the looped schedule repeats layers (and changes
  their router output with a LoRA).
- KV streaming's prompt prefetch (`--kv-resident`) is disabled under the adapter for the
  same reason: one staging pool, repeated layers. Each extra pass still has its own
  host/pinned KV pages and appends/writes its own rows.

## DFlash bridges

The checkpoint also carries 9 `dflash_bridges` tensors. The reference engine does not
apply them (the reference's `verify` / `prefill` / `loop_adapter.hpp` contain no
application site; they belong to the vLLM/training side). This loader accepts the file and
ignores those tensors with a load-time note; no engine path reads them.

## Example (single GPU, Sync-M native pack)

```bash
./strata generate \
  --pack /path/to/Sync-M \
  --native /path/to/Sync-shared/Qwen3.8-Flash-Next-Sync-common.gguf \
  --ple-gguf /path/to/Sync-shared/Qwen3.8-Flash-Next-Sync-common.gguf \
  --prefill auto --max-context 32768 --max-new 512 \
  --loop-adapter /path/to/ckpt_final.safetensors \
  --loop-passes 2 \
  --tokens-file prompt_tokens.txt
```

## Deviations from the reference (summary)

| Area | Reference | pen (this port) | Why |
|---|---|---|---|
| Multi-GPU cyclic layer split | `build_loop_itinerary`, `loop_split_cyclic`, `loop_adapter_replicate`, cuts inside the core | not wired; a split with the adapter is a startup error | pen is single-GPU; the brief puts cyclic itineraries out of scope |
| `dflash_bridges` | ignored (no application site) | ignored with a load-time note | same semantics; the brief asks for the note |
| `--loop-passes` without adapter | silently ignored | startup error | the reference has no defined behaviour; the brief requires error or explicit warning |
| Batched commit | per-step commit while loaded (`commit_batch_eff`) | same | the batched form assumes a contiguous base range |
| QuantLab read-ahead | newer upstream no longer has it | disabled while loaded | per-layer prediction is wrong across repeated layers |
| Side mixer | forced off while loaded | forced off (even if `STRATA_SIDE_MIXER` is set) | same |
| `--batch` | stops at start | refused at startup | same |
| Decode loop | one engine path | native-pack (`ver.run`) only | pen's legacy non-native `session_loop` has no loop hooks; refusing beats a silent stock forward |
| Layer-major prefill | disabled while loaded | disabled while loaded | the loop hooks live in the chunk-major path |
| Compute | CUDA | CUDA + HIP (via pen's `hip_compat` BLAS shim; `cublasSgemm` maps to hipBLAS/rocBLAS) | pen's verified target is gfx1101 |

## Credits

- Adapter architecture and reference implementation: `alesha-pro/Strata`
  (`feat/looped-qwen4exp`, MIT), recurrent core inspired by `jasontitus/loopedqwen` (MIT).
- Engine: `pengin0503/Strata` Sync fork (MIT), based on `Niko1221/Strata`.
