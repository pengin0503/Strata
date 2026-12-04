# kvq Stage 4 — Speculative integration + prefix sharing safety

Branch `ink-opt/all`, base `4c150e48d` (Stages 0–3 landed). Programme brief
`docs/AGY_BRIEF_TWOTIER_KV.md` as amended 2026-12-04 09:38.

**Status: code complete; compile and PC A/B measurements run in the PC A/B session (`docs/research/kvq-ab-results.md`).**

---

## 1. Implementation summary

Gate: `STRATA_INK_KVQ=1` and `STRATA_INK_KVQ_STAGE=4` (`ink2::kvq4::stage4_gate()`). With `STRATA_INK_KVQ` OFF, zero code paths change (bit-identical to branch base).

1. **Packed two-tier verify for DSpark / DFlash2 ubatches** (`kvq4_verify_visit` in `engine/src/inkling2/hip/ink_hip_backend.hip.cpp`):
   - Serves contiguous single-slot non-prefill verify batches (`B in [2, 64]`) when `kvq4_live_` and `kvq2_can_decode(slot)` are true.
   - Scores each position `b = 0..B-1` with `kvq2_launch_prep_candidates`, merges per-position candidate sets per `(kv_head)` by taking `max(score)` per row, sorts by `(score desc, row asc)`, and truncates to `kCandidateCap` (1,024) while counting and logging `pf_cut` and `pf_lost`.
   - Performs a single deterministic LRU admission + `k_kvq_gather_resident` for the union, then runs `kvq2_attend_visit` per position `b` with `cur_pos = batch.pos[b]`.
   - Fails closed to `kvq2_fail_closed_decode` (exact fp8 split-KV) on any error.
2. **Speculative rollback** (`kvq4_rollback_slot` called from `rollback_slot`):
   - Drains/resets any in-flight Stage 3 lookahead plans (`kvq3_reset_request()`).
   - When `keep_len >= kvq2_fitted_rows_`, the fitted chunks `[0, kvq2_fitted_rows_)` are untouched and only the exact tail rolls back — zero re-hydration needed.
   - When `keep_len < kvq2_fitted_rows_`, invalidates chunks `>= fitted_rows_for(keep_len)`, resets `kvq2_res_`, and hydrates the newly unfitted tail `[new_fit, min(old_fit, keep_len))` from the pinned store.
3. **Prefix-cache safety (hard rule)** (`engine/src/inkling2/ink_serve.h`):
   - Whenever `STRATA_INK_KVQ` is enabled, prefix cache reuse (`cached_prefix`, `prompt_ckpt_prefix`, `shared_prefix`) is disabled and logged once (`[ink-kvq] prefix cache reuse disabled while STRATA_INK_KVQ=1 (safety rule)`), guaranteeing that entries are never served across different kvq modes or un-hydrated slots.

Files modified:
- `engine/src/inkling2/ink_kvq_two_tier.h` (`namespace ink2::kvq4`)
- `engine/src/inkling2/hip/ink_hip_backend.hip.cpp` (`kvq4_log_stats`, `kvq4_rollback_slot`, `kvq4_verify_visit`, `rollback_slot` hook, `forward_batch` verify dispatch)
- `engine/src/inkling2/ink_serve.h` (prefix-cache safety guard)

---

## 2. PC A/B protocol (NOT MEASURED HERE — executed in PC A/B session)

Record raw numbers in `docs/research/kvq-ab-results.md`:
1. Speculative acceptance rate (DSpark / DFlash2): gate OFF vs `STAGE=4` on the standard probe set (adoption gate: no regression beyond run-to-run variance).
2. `pf_cut` / `pf_lost` / `rollbacks` counters from `[ink-kvq] Stage 4 verify stats`.
3. Prefix-cache safety check: verify `RESUME` is never emitted while `STRATA_INK_KVQ=1` and repeated prompts produce identical outputs to cold prompts.
