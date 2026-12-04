# kvq Stage 3 — Lookahead prefetch + LRU async

Branch `ink-opt/all`, base `ebc8c72d6` (Stages 0–2 landed). Programme brief
`docs/AGY_BRIEF_TWOTIER_KV.md` as amended 2026-12-04 09:38.

**Status: code complete; compile and PC A/B measurements run in the PC A/B session (`docs/research/kvq-ab-results.md`).**

---

## 1. Step 3.1 — design survey

1. **Stage 2 synchronous sequence** (`kvq2_decode_visit` in `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`):
   `k_kvq_prep_q` -> `k_kvq_candidates` -> candidate D2H + `hipStreamSynchronize(stream_)` -> deterministic host LRU plan -> fetch-plan H2D + `k_kvq_gather_resident` -> `kvq2_resmap_rebuild` -> `k_kvq_coarse` -> `k_kvq_precise` -> `k_kvq_merge`. All on the main stream, once per global visit.
2. **Lookahead source**: Strata has no trained N−2 lookahead projection and none is invented. At global visit `v − 2`, the final post-L2-clip Q (`k2_qrkv_norm_clip_fused` output) is scored against visit `v`'s fitted code tables using the unchanged `k_kvq_prep_q` + `k_kvq_candidates` kernels (`kvq2_launch_prep_candidates`). The first two global visits (`v = 0, 1`) have no `v − 2` and use Stage 2 synchronous selection.
3. **Determinism & fail-closed**:
   - `ink2::kvq2::ResidentSet` now tracks `step` per `(visit, kv_head)` set instead of a shared counter so snapshots and stamps are independent of head planning order.
   - `ink2::kvq3::plan_prefetch` is a pure function of `(CandidateSet, ResidentSet)` with tie-breaking `(score desc, row asc)`.
   - `STRATA_INK_KVQ_PF_FORCE_MISS=1` runs the exact same plan and skips staging, forcing synchronous `k_kvq_gather_resident` at the join so output equivalence between staged scatter and synchronous gather can be verified bit-for-bit.
   - If a plan is not ready at the join within `STRATA_INK_KVQ_PF_JOIN_MS` (default 25 ms) or the worker fails, the visit drops its host LRU view (`reset()`) and falls back to Stage 2 synchronous selection.
4. **Memory discipline**: All pinned host buffers (`cand_host`, `rows_host`, `slots_host`, `counts_host`, `stage_host`) and device buffers (`stage_dev`, `rows_dev`, `slots_dev`, `counts_dev`, `kvq3_trash_`, `kvq3_trash_pos_`) are allocated once at `kvq3_enable()` and freed at `kvq3_release()`. Zero pinned allocations occur on the decode thread.

---

## 2. Step 3.2 — lookahead + async prefetch implementation

Files modified:
- `engine/src/inkling2/ink_kvq_two_tier.h`: added `namespace ink2::kvq3` (`kLead = 2`, `kPlanSlots = 2`, env/selector parsers, `CandidateSet`, `PrefetchPlan`, `plan_prefetch`, `stage_resident_row`, `PrefetchCounters`) and made `ResidentSet::step` per-head.
- `engine/src/inkling2/hip/ink_hip_kvq_ops.hip.h`: added `k_kvq_scatter_prefetch` (branchless 1,024-entry scatter with per-head trash slot, writing the exact 264-byte resident row image).
- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`:
  - Shared `Kvq2VisitGeom`, `kvq2_launch_prep_candidates`, `kvq2_sync_plan_and_gather`, `kvq2_attend_visit`.
  - `kvq3_enable`, `kvq3_release`, `kvq3_reset_request`, `kvq3_worker_main`, `kvq3_plan_and_stage`, `kvq3_issue_lookahead`, `kvq3_try_decode_visit`, `kvq3_log_stats`.
  - Fixed two bugs found in the VM-side partial patch (`docs/research/kvq-stage3-partial.patch`):
    1. Per-head H2D upload of `sl.stage_host -> sl.stage_dev` at offset `kh * kCandidateCap * kRowBytes` for `plan.count[kh] * kRowBytes` bytes (the partial patch copied `staged_rows * kRowBytes` from offset 0, missing heads 1..7).
    2. Freed `kvq3_trash_`, `kvq3_trash_pos_`, and destroyed `kvq3_src_ev_` in `kvq3_release()`.

Gate behaviour:
- `STRATA_INK_KVQ` OFF: zero allocations, zero worker, bit-identical to branch base.
- `STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=2`: Stage 2 synchronous selection, no Stage 3 worker.
- `STRATA_INK_KVQ=1 STRATA_INK_KVQ_STAGE=3`: `STRATA_INK_KVQ_PREFETCH=async` (default) or `sync` (exact Stage 2).

---

## 3. Step 3.3 — HIP graph capture resolution

`forward_batch` in `engine/src/inkling2/hip/ink_hip_backend.hip.cpp` captures the entire B=1 decode step as a single `hipStreamBeginCapture` -> `hipStreamEndCapture` region into one cached `graph_exec_`.

Graph segmentation around the 8 global visits is **not** implemented because:
1. It would require ~16 separate `hipGraphExec_t` segments per token and a new capture/launch state machine.
2. Each global visit performs host-side LRU planning / cross-stream worker event joins (`hipStreamWaitEvent` on an event recorded outside the capture).
3. Every kvq kernel currently takes token-varying host scalars (`cur_pos`, `kvq2_fitted_rows_`) rather than reading positions from device memory.

Resolution (permitted by brief Step 3.3):
- Selector `STRATA_INK_KVQ_GRAPH=auto|segment|uncaptured` is wired.
- `kvq3_graph_segmentation_available()` returns `false` by construction; `segment` logs one explanatory line and degrades to `uncaptured`.
- Gate-OFF and all non-kvq batches keep HIP graph capture completely untouched.

---

## 4. PC A/B protocol (NOT MEASURED HERE — executed in PC A/B session)

Record raw numbers in `docs/research/kvq-ab-results.md`:
1. Short-context (~32K) decode tok/s: gate OFF vs `STAGE=3 GRAPH=uncaptured` vs `STAGE=3 GRAPH=segment` (adoption gate: ≤ 5% regression vs OFF).
2. 128K decode tok/s: `STAGE=2` (sync) vs `STAGE=3 PREFETCH=async` (adoption gate: ≥ Stage 2 + 15%).
3. ~153K decode tok/s: `STAGE=3 PREFETCH=async` (adoption gate: ≥ 50 tok/s).
4. Prefetch traffic log (`[ink-kvq] Stage 3 prefetch traffic`): staged MiB, B/token, sync-fetched-rows, abandoned.
5. Output equivalence: `STAGE=3 PREFETCH=async` vs `STAGE=3 PREFETCH=async STRATA_INK_KVQ_PF_FORCE_MISS=1` (must be bit-identical).
