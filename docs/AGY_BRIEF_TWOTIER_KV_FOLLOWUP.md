# Two-tier KV (kvq) follow-up — RDNA3 coexistence + adoption measurements

Repo: pengin0503/Strata, branch `ink-opt/all` (check it out; do not create branches). Machine: Windows 11, Ryzen 7 9700X, 32 GB DDR5, RX 7800 XT (gfx1101). Model: Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf. Previous session's build: `build-inkling-9700x-gfx1101`; its results are in `docs/research/kvq-ab-results.md`, `docs/research/kvq-stage3-results.md`, `docs/research/kvq-stage4-results.md`.

State: kvq Stages 0–4 are implemented on this branch, all behind `STRATA_INK_KVQ*` gates, default OFF. At 32K `--kv fp8` the previous session measured: RDNA3 fast path (kvq unusable) prefill 1940 ppts / decode 53.4 tps; with `STRATA_INK_RDNA3=0` (kvq usable) 1235 ppts / 42.9 tps; Stage 1 cut Global KV pre-sizing 515 MiB → 128 MiB at −0.4% prefill.

## Task 1 — kvq must coexist with STRATA_INK_RDNA3=1

Today `kvq_enable()` refuses while the RDNA3/Halo path (`halo_`) is active, so enabling kvq forfeits the fast path. Find the exact invariant that forces the refusal and remove the conflict so kvq runs with `STRATA_INK_RDNA3=1`. Hard requirements: kvq OFF ⇒ bit-identical to current behaviour (fast path untouched); if coexistence cannot be made safe, fail closed (keep the refusal) and write up why. Success: the 32K suite with RDNA3=1 + kvq Stages 1–2 ON runs cleanly, keeps fast-path-class prefill/decode, and retains the KV memory savings.

## Task 2 — wire the measurement path and take the adoption measurements

Per the previous session's recommendation, make `--serve` (or `--bench`) drive `kvq2_prepare_decode` via `kvq_prompt_hint_`, then measure and record raw numbers:

- Marginal KLD per stage (Stage 0 capture verdict, Stages 2, 3, 4) against the exact fp8 reference.
- Decode tok/s at 128K and 153K with kvq ON (Stages 1–4) vs OFF. The current engine collapses to ~13.2 tps at 153K; recovering that is the point of this programme.
- Needle recall at 128K and 153K.

Append results to `docs/research/kvq-ab-results.md` and write `docs/research/kvq-followup-results.md` with a recommendation against these bands: marginal KLD ≤0.006 adoptable / 0.006–0.010 pen decides / >0.010 stays OFF permanently.

## Rules

- The kvq default stays OFF no matter the outcome; adoption is pen's call. Do not change any default, and do not touch branch `rx7800xt-opt`. Commits on `ink-opt/all` only.
- Two-failure stop per step: on the second failure of the same step, stop, record it, and move on or end with TASK_BLOCKED.
- Keep PROGRESS.md / SUMMARY.md updated incrementally; end with TASK_DONE.
