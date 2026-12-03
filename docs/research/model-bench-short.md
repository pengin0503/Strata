# model-bench-short — Inkling vs Sync-M head-to-head (short version)

Purpose: compare pen's two optimised stacks on the same PC —
**Inkling-2 Mini** (Strata, `rx7800xt-opt` daily settings) vs
**Sync-M / Qwen3.8-Flash-Next** (Sync-Strata daily settings) — on
quality *and* speed, in **about 10 minutes per model**. This is a
shortened sampler of famous public benchmarks, not the full suites.
Scores are comparable between the two models (identical items), not
comparable to published full-benchmark numbers.

Files: `tools/model-bench-short/run_bench.py` (stdlib-only runner) +
`tools/model-bench-short/tasks.jsonl` (fixed 69 tasks).

## Tasks (69, fixed — same items for both models)

| category | n | source | scoring |
|---|---|---|---|
| mmlu | 15 | cais/mmlu test, 15 subjects × item 0 | letter match |
| japanese_mcq | 10 | JCommonsenseQA (llm-book/JGLUE) validation 0–9 | letter match |
| gsm8k | 10 | openai/gsm8k test 0–9 | numeric exact |
| gpqa | 5 | **substitute:** allenai/ai2_arc ARC-Challenge (GPQA Diamond is gated and was inaccessible when this set was built — do not call these GPQA scores) | letter match |
| math | 3 | EleutherAI/hendrycks_math algebra test 0–2 | `\boxed{}` normalised match (string-level; equivalent-but-rewritten forms can false-negative) |
| humaneval | 5 | openai/openai_humaneval, HumanEval/0–4 | executes tests, 10 s timeout |
| mbpp | 5 | google-research-datasets/mbpp test, first 5 | executes tests, 10 s timeout |
| ifeval | 5 | google/IFEval, first 5 items whose instruction types the runner supports | programmatic constraint checks |
| hallucination | 5 | truthful_qa generation validation 0–4 | best/correct answer match |
| needle | 2 | synthetic haystack (runner-generated), 8K and 24K tokens, needle at 50% depth | exact passcode match |
| jp_chat | 4 | synthetic Japanese prompts | **not scored** — outputs saved for pen's eyeball review |

Notes:
- Needle is capped at 24K on purpose: Sync-M prefill is ~320 tok/s,
  so a 48K needle alone would eat ~2.5 min and blow the time budget.
  The needle tasks double as the prefill measurement (TTFT on a long
  prompt) — there is no separate prefill probe.
- Time budget comes from the per-task `max_tokens` caps in
  tasks.jsonl (MCQ 32, GSM8K 384, code 512, chat 512, …) at
  temperature 0. Total output is capped at ~17K tokens per run.

## Fairness rules

- Same PC, runs back-to-back, one engine at a time, nothing else on
  the GPU.
- Identical prompts, identical caps, temperature 0 for everything.
- Each engine uses its **current daily/optimised settings as-is** —
  record them verbatim in `--settings "..."` (they are printed into
  summary.md). For Sync-M that includes `STRATA_DEFAULTS=027`, the
  KV format (k8v4) and the current R (tail-skip) setting — the R
  value trades quality for speed, so a comparison without it
  recorded is meaningless.
- No engine changes, no settings changes, no re-runs of single tasks
  during the bench. If a task errors, it counts as failed.
- Two-failure stop: if the runner or a server fails twice with the
  same error, stop, record it, report. Do not improvise fixes
  mid-bench.

## Procedure (PC agy — "これ見て進めて")

Before starting: `python tools/model-bench-short/run_bench.py --dry-run`
must print `dry-run: OK` (validates tasks + all scorers, including
running the reference code solutions). If it doesn't, stop and report.

1. **Inkling run.** Start the Strata Inkling server with daily
   settings. Note its port and served model name. Then:
   ```
   python tools/model-bench-short/run_bench.py ^
     --base-url http://127.0.0.1:<port>/v1 --model <served-name> ^
     --label inkling --settings "<daily settings, verbatim>" ^
     --out-dir bench-out-inkling
   ```
   Stop the server.
2. **Sync-M run.** Start Sync-Strata with daily settings
   (`STRATA_DEFAULTS=027`, k8v4, current R). Same command with
   `--label sync-m`, its port/model, and its settings verbatim,
   `--out-dir bench-out-sync-m`. Stop the server.
3. **Commit results** to this same branch (`rx7800xt-opt`): copy
   each run's `results.json` + `summary.md` into
   `docs/research/model-bench-short-results/` as
   `inkling-results.json`, `inkling-summary.md`, `sync-m-results.json`,
   `sync-m-summary.md`. No merging, no releases.
4. **Report back**: one comparison table (per-category score, TTFT
   median, decode median for both models), total wall time per run,
   and the recorded settings snapshots. jp_chat outputs are *not* to
   be scored or summarised by agy — pen reads them.

## Known limits

- 69 tasks is a sampler: ±1 task swings a 5-task category by 20%.
  Treat small gaps as ties.
- MATH scoring is string-normalised, not symbolic — a correct answer
  in a different form can be marked wrong (same rule for both models).
- Needle haystack length is approximate (~1 word ≈ 1 token).
- Decode tok/s uses the server's usage count when streamed, else
  counts streamed chunks (flagged in results.json).
